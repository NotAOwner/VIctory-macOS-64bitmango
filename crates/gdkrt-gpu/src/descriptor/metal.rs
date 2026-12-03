//! mac: a shader-visible title heap's Metal twin (`GPU=metal`): an
//! array of Apple's shader-converter descriptor entries (24 bytes: GPU
//! address, texture view id, metadata) in the title's slot order, in memory
//! of ours wrapped for the GPU. Translated shaders index it at the title's
//! slot positions, as they index the D3D12 path's host heap.
//!
//! Entries come from the views the title's records name (`view_at`): a
//! buffer or constant buffer is its range's GPU address (through the wraps
//! of title memory, `crate::metal::memory`) and size; a sampler, a Metal
//! sampler state (one per distinct description); a texture, its Metal
//! view's id.
//!
//! A view heap's twin also serves shaders that read title memory at
//! addresses they compute: after the title's slots, a pair of entries per
//! wrap and a page table naming them (`crate::metal::pages`), and the view
//! addresses (`gdkrt_shader::emit`, "View addresses"), four dwords per
//! slot as the D3D12 path's host heap keeps them. Draws and dispatches with
//! no view heap bound use a twin of our own with no title slots ([`own`]).
//!
//! As translated shaders expect of the host's heaps (`gdkrt_shader::emit`,
//! "Heap indices" and "Buffer views at computed heap indices"): a view
//! heap's twin has at least `HEAP_VIEWS` entries and a sampler heap's
//! `HEAP_SAMPLERS`, those past the title's slots and the pairs null (the
//! null raw views at `NULL_BUFFER_VIEW` and the index below among them), and
//! a view heap's twin keeps the view-stride table (root SRV `t255`), a dword
//! per index: the stride and integer kind of the buffer view there, 0 for
//! none. Without them shaders indexing the heap read past its end (wild
//! descriptors) and found no buffer view at computed indices.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::{VIEW_TAG, View, view_at};
// mac: every map of this file is hashed by `crate::fast_hash`, not by the
// standard hasher (made with `default()`: `new()` is the standard one's).
// Their keys are ours (slot indices, wrap ids, heap addresses, handles,
// sampler words), and the recording threads look into them for the slots of
// every draw (a slot's texture, its depth twin, the chunks that use a wrap,
// a wrap's typed views).
use crate::fast_hash::FastMap as HashMap;
use crate::metal::pages::{self, Ours, Table};
use crate::metal::{Handle, SamplerArgs};
use crate::object::This;

/// One entry, as the converter's runtime lays it out.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) gpu: u64,
    pub(crate) view: u64,
    pub(crate) metadata: u64,
}

/// Writes a 24-byte converter descriptor entry without exposing a torn
/// `(gpu, metadata)` pair to a concurrently executing GPU shader: zeroes
/// `metadata` first (bounds = 0), updates `view` and `gpu`, then publishes
/// the new `metadata`.
///
/// # Safety
/// `dst` must point to a valid, 8-byte-aligned `Entry` in writable memory.
pub(crate) unsafe fn write_entry(dst: *mut Entry, entry: Entry) {
    // SAFETY: `Entry` is `#[repr(C)]` of three `u64`s (8-byte aligned).
    let words = unsafe { &*(dst.cast::<[AtomicU64; 3]>()) };
    words[2].store(0, Ordering::Release);
    // From macbox 60c3ac4c: the two between need no order of their own; the stores of
    // `metadata` around them keep theirs.
    words[1].store(entry.view, Ordering::Relaxed);
    words[0].store(entry.gpu, Ordering::Relaxed);
    words[2].store(entry.metadata, Ordering::Release);
}

/// Sentinel stored in `MetalHeap::keys` by [`forget_uses`] so `mirror` still
/// re-syncs a forgotten slot if the title later writes or clears it, while
/// clean unwritten null slots (`0`) can be skipped without locking.
const FORGOTTEN_KEY: u64 = u64::MAX;

/// Stripes of per-slot locks on [`MetalHeap`]: concurrent `mirror` calls
/// cannot tear `entries[index]` against `keys[index]`.
const SLOT_LOCKS: usize = 256;
/// Chunk size (`1 << WRAP_CHUNK_SHIFT` = 1,024 slots) used by [`USES`] so
/// per-slot buffer rewrites stay lock-free once their wrap is registered in the
/// chunk, while `forget_uses` only scans chunks that touched the gone wrap.
const WRAP_CHUNK_SHIFT: usize = 10;

/// Metadata collected while building one Metal heap entry (avoids TLS traffic).
#[derive(Clone, Default)]
struct SlotMeta {
    wrap_id: u64,
    null_view: u64,
    missed_va: u64,
    texture: Option<Arc<crate::metal::texture::MetalTexture>>,
    depth: Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
    texback: Option<usize>,
}

/// mac: what a slot's entry is made of, from its view alone and nothing of the slot
/// ([`MetalHeap::make`]): the entry, what was noted while it was built, the view's address
/// words and stride, and the wrap epoch from before it was built.
#[derive(Clone)]
struct Made {
    entry: Entry,
    meta: SlotMeta,
    words: [u32; 4],
    stride: u32,
    epoch: u64,
}

/// Entries one batch of changed slots keeps to use again (`METAL_HEAP_MEMO`), a
/// power of two: a record takes the place the top bits of its key's hash name.
const MEMO: usize = 256;
const _: () = assert!(MEMO.is_power_of_two() && MEMO > 1);

/// `METAL_HEAP_MEMO=1` (off by default), read once: in a batch of changed slots, a
/// record met again takes the entry made for it earlier in the batch.
///
/// The title fills a table of records for every draw, and many tables name the same views
/// (a pass's shared textures and buffers, a material's textures in each of its draws); each
/// slot's entry was made from scratch: the texture found by its memory, its view, the wrap
/// of a buffer's range, the address words. With the switch a batch (one stretch of changed
/// slots made under one hold of the wraps' lock, a share of a sync) keeps the last [`MEMO`]
/// entries it made by record; what belongs to the slot (its lock, what it held before, the
/// texture's count of slots, the wrap's uses, the missed page) is done for each slot as
/// before. The meter's line gives the slots that took a kept entry.
///
/// What changes: within one batch (a millisecond or two) a record's entry is the one made at
/// its first slot, where each slot looked again: a wrap or texture that arrives in between
/// reaches the later slots as it reaches the first, by the retry of slots whose memory was
/// missing (the kept entry carries its wrap epoch, so the retry's test is the first slot's)
/// and, for textures, not before the record is written again, as for the first slot.
fn sync_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_HEAP_MEMO");
        if on {
            tracing::info!(
                "METAL_HEAP_MEMO=1: in a batch of changed heap slots, a record met again takes the entry \
                 made for it earlier in the batch"
            );
        }
        on
    })
}

/// mac: `METAL_HEAP_INLINE=1` (off by default; from macbox 68188b2a), read once: in
/// a batch of changed slots, a record that names a constant buffer view or a placed buffer
/// view that is not typed whole (`VIEW_INLINE`, `super::inline`) has its entry made
/// from the record's own words ([`inline_buffer`],
/// [`MetalHeap::write_inline_buffer_in_stripe`]).
///
/// Such a slot went the way of every other: its view rebuilt from the record (29 words of
/// shape copied for a placed one), pinned, its description read field by field for the range,
/// the address words, the stride and the stand-in, each time. With the switch what does not
/// depend on the address is kept by shape on each thread ([`PlacedBufMeta`]), and nothing is
/// allocated or pinned (these views hold no resource). The entry, the address words, the
/// stride and what the slot notes (its wrap, its stand-in, a missed page and its retry) are
/// the ones [`MetalHeap::write_view_in_stripe`] writes for the same record: `entry`'s
/// `View::Constant` and `View::Placed` buffer arms, written out. Textures and typed buffers
/// placed, and records of the view table, go the old way, as do a batch of one slot and
/// [`MetalHeap::mirror`].
///
/// Behind a switch: the two ways are held equal by reading and by the tests of this file
/// (`a_placed_buffer_shape_makes_what_its_view_makes`), which only run under Wine; a mistake
/// is a wrong descriptor.
fn sync_inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_HEAP_INLINE");
        if on {
            tracing::info!(
                "METAL_HEAP_INLINE=1: changed heap slots whose records name a constant or untyped placed \
                 buffer view whole are made from the record's words"
            );
        }
        on
    })
}

/// From macbox 68188b2a: what the entries of the untyped placed buffer views of one shape
/// (`super::inline::Shape`, `resource[0] == 1`) share, whatever their address: the view's
/// range in its memory, the stand-in for typed accesses, where the view-address words point
/// (if they do) and their record count, and the stride table's dword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlacedBufMeta {
    buf_offset: u64,
    buf_size: u64,
    stand_in: u64,
    has_host_range: bool,
    host_offset: u64,
    records_word: u32,
    stride_val: u32,
}

/// Shapes a thread keeps the [`PlacedBufMeta`] of, a power of two.
const PLACED_META_CACHE_LEN: usize = 256;
const _: () = assert!(PLACED_META_CACHE_LEN.is_power_of_two());

/// A place of [`PLACED_META_CACHE`]: a shape's number and its [`PlacedBufMeta`] (`None`: a
/// texture or a typed buffer, made the old way); none: nothing kept there yet.
type PlacedMetaKept = Option<(u32, Option<PlacedBufMeta>)>;

thread_local! {
    /// By shape number modulo [`PLACED_META_CACHE_LEN`]. A shape never changes once it has
    /// its number, so what is kept stays true.
    static PLACED_META_CACHE: std::cell::RefCell<Box<[PlacedMetaKept; PLACED_META_CACHE_LEN]>> =
        std::cell::RefCell::new(Box::new([None; PLACED_META_CACHE_LEN]));
}

/// The [`PlacedBufMeta`] of `shape`; `None` for a texture's, or a typed buffer's
/// ([`buffer_view`]'s test: a format, neither raw nor structured), which need a texture or a
/// texture buffer of their own.
fn placed_buf_meta_from_shape(shape: super::inline::Shape) -> Option<PlacedBufMeta> {
    let (unordered, resource, rest) = shape;
    if resource[0] != 1 {
        return None;
    }
    let desc10: [u32; 10] = rest[..10].try_into().ok()?;
    let words_at = if unordered { 2 } else { 4 };
    let typed = desc10[1] == 1 && desc10[0] != 0 && desc10[8] & 1 == 0 && desc10[words_at + 3] == 0;
    if typed {
        return None;
    }
    let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let (buf_offset, buf_size) = buffer_range(&desc10, unordered, len);
    // The view at address 0: what `host`'s functions say of it, but for the address, is
    // what they say of the view at any address.
    let mut desc16 = [0u32; 16];
    desc16[..10].copy_from_slice(&desc10);
    desc16[12..].copy_from_slice(&rest[10..]);
    let at_zero = View::Placed(unordered, resource, desc16);
    let (has_host_range, host_offset) = match super::host::buffer_range(&at_zero) {
        Some((offset, _)) => (true, offset),
        None => (false, 0),
    };
    let records_word = super::host::address_words(Some(&at_zero), crate::shader_cache::descriptor_as_data())[2];
    let stride_val = super::host::view_stride(&at_zero) | super::host::view_kind(&at_zero);
    Some(PlacedBufMeta {
        buf_offset,
        buf_size,
        stand_in: stand_in(desc10[0]).unwrap_or(0),
        has_host_range,
        host_offset,
        records_word,
        stride_val,
    })
}

/// [`placed_buf_meta_from_shape`] of shape number `shape_id`, from what this thread keeps
/// where it does; `None` also for a shape the list does not hold (not kept: it may come).
#[inline]
fn placed_buf_meta(shape_id: u32) -> Option<PlacedBufMeta> {
    let place = shape_id as usize & (PLACED_META_CACHE_LEN - 1);
    let kept = PLACED_META_CACHE.with(|c| match c.borrow()[place] {
        Some((of, meta)) if of == shape_id => Some(meta),
        _ => None,
    });
    if let Some(meta) = kept {
        return meta;
    }
    let meta = placed_buf_meta_from_shape(super::inline::shape_by_id(shape_id)?);
    PLACED_META_CACHE.with(|c| c.borrow_mut()[place] = Some((shape_id, meta)));
    meta
}

/// What the entry of a buffer view named whole in its record is made of
/// ([`sync_inline`]): its title range, the stand-in for typed accesses, whether a slot whose
/// memory no wrap holds still notes the stand-in as what it takes when its wrap goes (a
/// placed view's does, a constant view's does not: [`buffer_view`] and [`buffer`]), the
/// view-address words and the stride table's dword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InlineBuffer {
    va: u64,
    size: u64,
    stand: u64,
    null_stand: bool,
    words: [u32; 4],
    stride: u32,
}

/// The [`InlineBuffer`] of the record words `i` and `generation`; `None` for a record of
/// the view table, a placed texture or typed buffer, or a shape not there: made the old way.
#[inline]
fn inline_buffer(i: u32, generation: u32) -> Option<InlineBuffer> {
    if let Some((address, size)) = super::inline::constant_parts(i, generation) {
        // `buffer`: read as a raw buffer, with no address words (`host::address_words`
        // and `host::view_stride` of a `View::Constant`).
        return Some(InlineBuffer {
            va: address,
            size: u64::from(size),
            stand: stand_in(0).unwrap_or(0),
            null_stand: false,
            words: [0; 4],
            stride: 4,
        });
    }
    let (shape_id, address) = super::inline::placed_parts(i, generation)?;
    let meta = placed_buf_meta(shape_id)?;
    Some(placed_buffer(&meta, address))
}

/// The [`InlineBuffer`] of the placed buffer view of `meta`'s shape at `address`.
fn placed_buffer(meta: &PlacedBufMeta, address: u64) -> InlineBuffer {
    let words = if meta.has_host_range {
        let at = address.wrapping_add(meta.host_offset);
        [at as u32, (at >> 32) as u32 & 0xFFFF, meta.records_word, 0]
    } else {
        [0, 0, meta.records_word, 0]
    };
    InlineBuffer {
        va: address.wrapping_add(meta.buf_offset),
        size: meta.buf_size,
        stand: meta.stand_in,
        null_stand: true,
        words,
        stride: meta.stride_val,
    }
}

/// What a slot hands back to be dropped after the locks ([`MetalHeap::sync_changed`]): the
/// view it was made from if that holds a resource, and the textures it held before.
type Dropped = (
    Option<super::ViewPin>,
    Option<Arc<crate::metal::texture::MetalTexture>>,
    Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
);

/// mac: the lists a batch of changed slots fills ([`MetalHeap::sync_changed`]), kept by each
/// thread from one batch to its next, empty in between.
///
/// A draw's changed slots are a batch (`Recording::arguments_into`), a few slots each, and
/// every batch made these lists anew and freed them: five recording threads at once, in a
/// heap whose lock under Wine wakes the next thread through the kernel (the profile of
/// 1 December: the wakes from `RtlAllocateHeap` and `RtlFreeHeap` under `sync_changed`, the
/// `memcpy` of `drops` growing). The lists hold nothing between batches, only their memory;
/// a list that grew past [`BatchLists::MOST`] entries is not kept.
#[derive(Default)]
struct BatchLists {
    drops: Vec<Dropped>,
    noted: Vec<(u64, u32)>,
    stripe_live: Vec<(u32, u64)>,
    batch_keys: Vec<(u32, u32)>,
    pins: Vec<Option<super::ViewPin>>,
}

impl BatchLists {
    /// The longest list kept (of `pins`, 600 KiB).
    const MOST: usize = 4096;

    /// Whether the lists are worth keeping: none of them grew past [`Self::MOST`].
    fn kept(&self) -> bool {
        self.drops.capacity() <= Self::MOST
            && self.noted.capacity() <= Self::MOST
            && self.stripe_live.capacity() <= Self::MOST
            && self.batch_keys.capacity() <= Self::MOST
            && self.pins.capacity() <= Self::MOST
    }
}

thread_local! {
    /// This thread's [`BatchLists`], while no batch of its own has them.
    static BATCH_LISTS: std::cell::Cell<Option<Box<BatchLists>>> = const { std::cell::Cell::new(None) };
}

/// A slot stripe's CPU-fed textures, by slot.
type SlotTextures = HashMap<u32, Arc<crate::metal::texture::MetalTexture>>;

/// A title heap's Metal twin.
pub(crate) struct MetalHeap {
    sampler: bool,
    count: u32,
    entries: *mut Entry,
    bytes: usize,
    handle: Handle,
    /// The record key each slot was made from (generation << 32 | index;
    /// 0: null or never made).
    keys: Box<[AtomicU64]>,
    /// The wrap instance id currently referenced by each slot (0 if none),
    /// and the stand-in texture buffer id used if that wrap is forgotten.
    slot_wraps: Box<[AtomicU64]>,
    slot_nulls: Box<[AtomicU64]>,
    /// Per-chunk 8-entry lock-free cache of `wrap_id`s already registered in
    /// [`USES`] for `(self, chunk)` (`Release`-stored only after `USES` insert).
    chunk_seen: Box<[[AtomicU64; 8]]>,
    /// Per-slot stripe locks guarding `entries`/`addresses`/`strides`/`keys`
    /// and the currently-bound CPU-fed texture per slot (for `live_slots`).
    slot_locks: Box<[Mutex<SlotTextures>]>,
    /// Lock-free bitset mirroring keys in `slot_locks` so non-texture slots skip HashMap lookup.
    tex_bits: Box<[AtomicU64]>,
    /// The frame of the last whole scan.
    scanned: AtomicU64,
    /// Slots made null by [`forget_uses`] waiting to be re-mirrored once new
    /// wraps arrive, and the wrap epoch when we last checked them.
    forgotten: Mutex<Vec<u32>>,
    forgotten_epoch: AtomicU64,
    /// A view heap's page table, view addresses and shared read-only view marks.
    memory: Option<(Arc<Table>, Ours, Arc<Ours>)>,
    /// A view heap's view-stride table.
    strides: Option<Ours>,
    /// Slots currently viewing a depth/stencil texture: `(texture, unordered)`.
    depth_slots: RwLock<HashMap<u32, (Arc<crate::metal::texture::MetalTexture>, bool)>>,
    /// Lock-free bitset mirroring keys in `depth_slots` so non-depth slots skip locking.
    depth_bits: Box<[AtomicU64]>,
    /// Slots holding an unordered view of a texture kind named by `crate::texback`.
    texback_slots: RwLock<HashMap<u32, usize>>,
    /// Lock-free bitset mirroring keys in `texback_slots`.
    texback_bits: Box<[AtomicU64]>,
}

// SAFETY: the entries are plain memory written slot by slot; the handle is a
// retained Metal object.
unsafe impl Send for MetalHeap {}
// SAFETY: as above.
unsafe impl Sync for MetalHeap {}

impl MetalHeap {
    /// A twin of `count` slots, all null. Returned in `Arc` so its address is
    /// fixed in memory before any slot registers itself in [`USES`].
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Arc<MetalHeap>> {
        let m = crate::metal::metal()?;
        // A view heap's pairs after its slots (`crate::metal::pages`), below
        // the null views; at least as many entries as shaders may index.
        let (views, samplers) = (gdkrt_shader::emit::HEAP_VIEWS as usize, gdkrt_shader::emit::HEAP_SAMPLERS as usize);
        let entries_count = if sampler {
            (count as usize).max(samplers)
        } else {
            let pairs_end = count as usize + pages::PAIR_ENTRIES as usize;
            if pairs_end > gdkrt_shader::emit::NULL_BUFFER_VIEW as usize - 1 {
                tracing::warn!(count, "metal: a view heap too large for its pairs below the null views");
            }
            pairs_end.max(views)
        };
        let bytes = (entries_count * size_of::<Entry>()).next_multiple_of(1 << 16);
        // SAFETY: a fresh, zeroed allocation of ours.
        let entries = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<Entry>();
        if entries.is_null() {
            return None;
        }
        let Some(w) = m.wrap(entries.cast(), bytes) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(entries.cast(), 0, MEM_RELEASE) };
            return None;
        };
        let keys = (0..count).map(|_| AtomicU64::new(0)).collect();
        let slot_wraps = (0..count).map(|_| AtomicU64::new(0)).collect();
        let slot_nulls = (0..count).map(|_| AtomicU64::new(0)).collect();
        let chunks = (count as usize).div_ceil(1 << WRAP_CHUNK_SHIFT);
        let chunk_seen = (0..chunks).map(|_| [const { AtomicU64::new(0) }; 8]).collect();
        // Every entry a null one to begin with: the title's unwritten slots
        // and indices past them read as the console reads zeroed
        // descriptors (nothing, of any type), where an entry of zeros names
        // texture or sampler id 0, which faults the GPU.
        let null = unwritten(sampler);
        for i in 0..entries_count {
            // SAFETY: inside the entries.
            unsafe { entries.add(i).write(null) };
        }
        let mut heap = MetalHeap {
            sampler,
            count,
            entries,
            bytes,
            handle: w.handle,
            keys,
            slot_wraps,
            slot_nulls,
            chunk_seen,
            slot_locks: (0..SLOT_LOCKS).map(|_| Mutex::new(HashMap::default())).collect(),
            tex_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            scanned: AtomicU64::new(u64::MAX),
            forgotten: Mutex::new(Vec::new()),
            forgotten_epoch: AtomicU64::new(0),
            memory: None,
            strides: None,
            depth_slots: RwLock::new(HashMap::default()),
            depth_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            texback_slots: RwLock::new(HashMap::default()),
            texback_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        };
        if !sampler {
            // The null views shaders read where a slot holds no buffer view:
            // null raw views with a stand-in for typed accesses (a texture
            // buffer id 0 faults the GPU).
            let null = Entry { gpu: 0, view: stand_in(0).unwrap_or(0), metadata: 0 };
            for i in [gdkrt_shader::emit::NULL_BUFFER_VIEW - 1, gdkrt_shader::emit::NULL_BUFFER_VIEW] {
                if (i as usize) < entries_count {
                    // SAFETY: inside the entries.
                    unsafe { entries.add(i as usize).write(null) };
                }
            }
            // Pairs are raw buffer views: stride 4.
            heap.strides = Ours::new((entries_count * 4).next_multiple_of(1 << 16));
            if let Some(strides) = &heap.strides {
                for i in count as usize..(count as usize + pages::PAIR_ENTRIES as usize).min(entries_count) {
                    // SAFETY: inside the table, a dword per entry.
                    unsafe { strides.at.cast::<u32>().add(i).write(4) };
                }
            }
            let addresses = Ours::new((entries_count * 16).next_multiple_of(1 << 16));
            let marks = pages::shared_unmarked(entries_count);
            heap.memory = pages::table(entries, count).zip(addresses).zip(marks).map(|((t, a), m)| (t, a, m));
            if heap.memory.is_none() {
                tracing::warn!(count, "metal: no page table for a view heap: its title memory reads read 0");
            }
        }
        let heap = Arc::new(heap);
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::default)
            .insert(Arc::as_ptr(&heap) as usize, Arc::downgrade(&heap));
        Some(heap)
    }

    /// A view heap's page table and view addresses (GPU addresses, the
    /// root SRVs `t0` and `t1` in the memory space).
    pub(crate) fn memory(&self) -> Option<(u64, u64)> {
        self.memory.as_ref().map(|(t, a, _)| (t.gpu(), a.gpu))
    }

    /// A view heap's view-stride table (GPU address, the root SRV `t255`).
    pub(crate) fn strides(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.gpu)
    }

    /// A view heap's view marks (GPU address, the root SRV `VIEW_MARKS` in
    /// the memory space): none marks anything on Metal.
    pub(crate) fn marks(&self) -> Option<u64> {
        self.memory.as_ref().map(|(_, _, m)| m.gpu)
    }

    /// A view heap's index of wrap `id`'s raw SRV (its UAV is next), else
    /// of the null pair (`crate::metal::pages`).
    pub(crate) fn pair_index(&self, id: Option<u32>) -> Option<u32> {
        self.memory.as_ref().map(|(t, _, _)| t.pair_index(id))
    }

    /// Where a view heap's pairs start among its entries.
    pub(crate) fn pair_first(&self) -> Option<u32> {
        self.memory.as_ref().map(|(t, _, _)| t.first())
    }

    /// The Metal buffer of its entries, to bind at buffer 0 or 1.
    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }

    /// If slot `index` views a depth/stencil texture, returns `(texture, unordered)`.
    pub(crate) fn depth_at(&self, index: u32) -> Option<(Arc<crate::metal::texture::MetalTexture>, bool)> {
        let idx = index as usize;
        if idx >= self.count as usize || (self.depth_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        self.depth_slots.read().unwrap_or_else(|e| e.into_inner()).get(&index).cloned()
    }

    /// If slot `index` holds an unordered view of a `crate::texback` texture, returns its title resource.
    pub(crate) fn texback_at(&self, index: u32) -> Option<This> {
        let idx = index as usize;
        if idx >= self.count as usize || (self.texback_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        self.texback_slots.read().unwrap_or_else(|e| e.into_inner()).get(&index).map(|&r| r as This)
    }

    /// Makes every slot's entry again where its record changed: slot `i`'s
    /// record at `start + i * step`.
    pub(crate) fn scan(&self, start: u64, step: u64) {
        // Check region readability with `source_region` (one `VirtualQuery` per
        // committed region instead of a `ReadProcessMemory` syscall per 64 KiB page).
        let mut reg_end = 0u64;
        let mut reg_ok = false;
        for i in 0..self.count {
            let at = start + u64::from(i) * step;
            if at >= reg_end {
                let (end, ok) = crate::host::source_region(at as usize);
                reg_end = end as u64;
                reg_ok = ok;
            }
            if reg_ok {
                self.mirror(i, at);
            }
        }
    }

    /// Re-mirrors any slots forgotten by [`forget_uses`] once new wraps have
    /// arrived since the last check.
    pub(crate) fn sync_forgotten(&self, start: u64, step: u64) {
        let epoch = crate::metal::memory::wrap_epoch();
        if self.forgotten_epoch.load(Ordering::Acquire) == epoch {
            return;
        }
        let mut slots = {
            let mut list = self.forgotten.lock().unwrap_or_else(|e| e.into_inner());
            if list.is_empty() {
                self.forgotten_epoch.store(epoch, Ordering::Release);
                return;
            }
            self.forgotten_epoch.store(epoch, Ordering::Release);
            std::mem::take(&mut *list)
        };
        slots.sort_unstable();
        slots.dedup();
        let mut reg_end = 0u64;
        let mut reg_ok = false;
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for i in slots {
            if i >= self.count {
                continue;
            }
            let at = start + u64::from(i) * step;
            if at >= reg_end {
                let (end, ok) = crate::host::source_region(at as usize);
                reg_end = end as u64;
                reg_ok = ok;
            }
            if reg_ok {
                match ranges.last_mut() {
                    Some((_, last)) if *last == i => *last = i + 1,
                    _ => ranges.push((i, i + 1)),
                }
            }
        }
        if !ranges.is_empty() {
            self.sync_ranges(&ranges, start, step);
        }
    }

    /// Whether frame `frame` has not had its whole scan yet (and takes it).
    pub(crate) fn scan_due(&self, frame: u64) -> bool {
        self.scanned.swap(frame, Ordering::Relaxed) != frame
    }

    /// Lock-free check whether slot `index` at `handle` differs from its mirrored key.
    #[inline]
    pub(crate) fn needs_mirror(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the caller passes a mapped descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let cur = self.keys[index as usize].load(Ordering::Acquire);
        !((tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0))
    }

    /// Mirrors a batch of changed `(index, handle)` slots, sorting by slot index
    /// so adjacent slots in the same stripe share one stripe lock, one `VIEWS`
    /// read lock, one `WrapCacheGuard`, and one sharded `USES` update.
    pub(crate) fn sync_indices(&self, slots: &mut [(u32, u64)]) {
        if slots.is_empty() {
            return;
        }
        if slots.len() > 1 {
            slots.sort_unstable_by_key(|&(idx, _)| idx);
            let mut w = 1usize;
            for r in 1..slots.len() {
                if slots[r].0 != slots[w - 1].0 {
                    slots[w] = slots[r];
                    w += 1;
                }
            }
            self.sync_changed(&slots[..w]);
            return;
        }
        self.sync_changed(slots);
    }

    /// Mirrors changed slots across mapped slot ranges `ranges` (each `[first, last)`
    /// in ascending order), fast-skipping unchanged/clean-null slots inline and
    /// hoisting `BUILDING.read()`, `WrapCacheGuard`, per-stripe locks, `VIEWS.read()`,
    /// and sharded `USES` updates across all ranges.
    ///
    /// mac: in two halves, the look ([`MetalHeap::look_ranges`]) and the making
    /// ([`MetalHeap::make_changed`]), each counted for [`log_sync`]. The slots found changed.
    pub(crate) fn sync_ranges(&self, ranges: &[(u32, u32)], start: u64, step: u64) -> usize {
        let mut changed = Vec::new();
        self.look_ranges(ranges, start, step, &mut changed);
        self.make_changed(&changed);
        changed.len()
    }

    /// The look of [`MetalHeap::sync_ranges`]: the slots of `ranges` whose records are not the
    /// ones they were made from, added to `changed` as `(slot, its record's address)`, in order.
    pub(crate) fn look_ranges(&self, ranges: &[(u32, u32)], start: u64, step: u64, changed: &mut Vec<(u32, u64)>) {
        let looking = sync_clock();
        let before = changed.len();
        let mut looked = 0u64;
        let step_u = step as usize;
        for &(first, last) in ranges {
            let end = last.min(self.count);
            if first >= end {
                continue;
            }
            looked += u64::from(end - first);
            let keys = &self.keys[first as usize..end as usize];
            let mut ptr = (start + u64::from(first) * step) as *const u8;
            for (off, slot_key) in keys.iter().enumerate() {
                // From macbox 68188b2a: the record in one load of sixteen bytes (it was the
                // tag, then the entry and generation of a view record: a branch a slot).
                // SAFETY: caller verified the region containing `[first, end)` is mapped,
                // and every descriptor slot is at least 16 bytes (tag at +0, [i, gen] at
                // +4..+12; slots are 16 or 32 bytes apart). Little-endian: the tag is the low
                // dword, and bits 32 to 95 are `u64::from(gen) << 32 | u64::from(i)`.
                let raw = unsafe { ptr.cast::<u128>().read_unaligned() };
                let expected = if raw as u32 == VIEW_TAG { (raw >> 32) as u64 } else { 0 };
                if slot_key.load(Ordering::Relaxed) != expected {
                    changed.push((first + off as u32, ptr as u64));
                }
                // The next slot. (macbox 25076a81 has `ptr.add` here; `wrapping_add` asks for
                // no promise about the address one step past the last slot, which is not read.)
                ptr = ptr.wrapping_add(step_u);
            }
        }
        sync_meter(LOOKED, looked);
        sync_meter(CHANGED, (changed.len() - before) as u64);
        sync_clocked(LOOK_NS, looking);
    }

    /// The making of [`MetalHeap::sync_ranges`]: the slots a look found changed, each read
    /// again under its lock.
    pub(crate) fn make_changed(&self, changed: &[(u32, u64)]) {
        if changed.is_empty() {
            return;
        }
        let making = sync_clock();
        self.sync_changed(changed);
        sync_clocked(MAKE_NS, making);
    }

    /// From macbox 68188b2a (its `sync_ranges_parallel`; `METAL_HEAP_STRIPES=1`,
    /// [`SyncShares::Stripes`]): [`MetalHeap::sync_ranges`] of `slots_n` slots in `ranges`,
    /// with the work shared out by what there is to make, not by the ranges.
    ///
    /// The look is the calling thread's (the workers' from [`STRIPED_LOOK_SLOTS`] slots in
    /// eight ranges or more, their finds joined in the ranges' order). What it found changed
    /// is made here, or, from 256 changed slots, on up to six workers in shares of about as
    /// many slots each, cut where the slots' stripe changes ([`stripe_shares`]): two workers
    /// then wait for one stripe's lock only where the ranges were not in rising order. Each
    /// slot is read again under its lock by whichever thread makes it, as before. The slots
    /// found changed.
    pub(crate) fn sync_ranges_striped(&self, ranges: &[(u32, u32)], slots_n: u64, start: u64, step: u64) -> usize {
        use rayon::prelude::*;
        if ranges.is_empty() {
            return 0;
        }
        let workers = rayon::current_num_threads().clamp(1, 6);
        let mut wide = false;
        let mut changed: Vec<(u32, u64)> = Vec::new();
        if slots_n >= STRIPED_LOOK_SLOTS && ranges.len() >= 8 {
            let parts: Vec<Vec<(u32, u64)>> = ranges
                .par_chunks(ranges.len().div_ceil(workers))
                .map(|share| {
                    let mut part = Vec::new();
                    self.look_ranges(share, start, step, &mut part);
                    part
                })
                .collect();
            changed.reserve(parts.iter().map(Vec::len).sum());
            for part in parts {
                changed.extend(part);
            }
            wide = true;
        } else {
            self.look_ranges(ranges, start, step, &mut changed);
        }
        if changed.len() >= 256 {
            let shares = stripe_shares(&changed, workers);
            if shares.len() >= 2 {
                wide = true;
                shares.par_iter().for_each(|share| self.make_changed(share));
            } else {
                self.make_changed(&changed);
            }
        } else {
            self.make_changed(&changed);
        }
        if wide {
            sync_meter(WIDE, 1);
        }
        changed.len()
    }

    fn sync_changed(&self, changed: &[(u32, u64)]) {
        if changed.len() == 1 {
            let (idx, handle) = changed[0];
            let mut drop_item = None;
            {
                let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
                let _wrap_cache = crate::metal::memory::WrapCacheGuard::enter();
                let sid = (idx as usize >> 8) & (SLOT_LOCKS - 1);
                let mut stripe = self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: the caller verified the page containing `handle` is mapped.
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let key = u64::from(generation) << 32 | u64::from(i);
                let cur = self.keys[idx as usize].load(Ordering::Acquire);
                let noted = if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                    None
                } else if tag != VIEW_TAG || key == 0 {
                    drop_item = self.clear_in_stripe(&mut stripe, idx);
                    None
                } else {
                    let mut view = view_at(i, generation);
                    let (d, n) = self.write_view_in_stripe(&mut stripe, idx, key, &mut view, None);
                    drop_item = d;
                    n
                };
                drop(stripe);
                if let Some((wrap_id, chunk)) = noted {
                    self.note_use_chunk(wrap_id, chunk);
                }
            }
            drop(drop_item);
            return;
        }
        // mac: the batch's lists are the thread's own, kept from batch to batch ([`BatchLists`]).
        let mut lists = BATCH_LISTS.take().unwrap_or_default();
        let BatchLists { drops, noted, stripe_live, batch_keys, pins } = &mut *lists;
        // mac (`METAL_HEAP_MEMO`): the entries this batch made, by record (not for a
        // few slots: the places cost more to set up than they save); empty without the
        // switch. Those entries, and the ones that lost their place, are dropped after the
        // locks, as `drops` is: they hold textures.
        let memo_on = changed.len() >= 64 && sync_memo();
        let mut memo: Vec<Option<(u64, Made)>> = Vec::new();
        let mut memo_out: Vec<(u64, Made)> = Vec::new();
        if memo_on {
            memo.resize_with(MEMO, || None);
        }
        let mut memo_hits = 0u64;
        // mac (`METAL_HEAP_INLINE`, from macbox 68188b2a): buffer views named whole
        // in their records are made from the record's words (not in a sampler heap, where
        // such a record is made as a buffer all the same: the old way).
        let inline_on = !self.sampler && sync_inline();
        // Counted for the meter's line: the changed slots whose records name a view whole,
        // and those of them made from the record's words.
        let (mut inline_kind, mut inline_made) = (0u64, 0u64);
        {
            let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
            let _wrap_cache = crate::metal::memory::WrapCacheGuard::enter();
            // For the retry of a slot whose memory was missing: a wrap that arrived since
            // here is seen (`write_view_in_stripe` takes the count before each entry it
            // makes, later than this).
            let epoch_before = crate::metal::memory::wrap_epoch();
            let mut pos = 0usize;
            while pos < changed.len() {
                let sid = (changed[pos].0 as usize >> 8) & (SLOT_LOCKS - 1);
                let mut end_pos = pos + 1;
                while end_pos < changed.len() && ((changed[end_pos].0 as usize >> 8) & (SLOT_LOCKS - 1)) == sid {
                    end_pos += 1;
                }
                let mut stripe = self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner());
                stripe_live.clear();
                batch_keys.clear();
                for &(idx, handle) in &changed[pos..end_pos] {
                    // Re-read under the stripe lock so a slower thread cannot overwrite a newer record.
                    // SAFETY: the caller verified the page containing `handle` is mapped.
                    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    let key = u64::from(generation) << 32 | u64::from(i);
                    let cur = self.keys[idx as usize].load(Ordering::Acquire);
                    if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                        continue;
                    }
                    if tag != VIEW_TAG || key == 0 {
                        if let Some(d) = self.clear_in_stripe(&mut stripe, idx) {
                            drops.push(d);
                        }
                    } else if let Some(buffer) = inline_on.then(|| inline_buffer(i, generation)).flatten() {
                        inline_kind += 1;
                        inline_made += 1;
                        let (drop_item, use_item) =
                            self.write_inline_buffer_in_stripe(&mut stripe, idx, key, buffer, epoch_before);
                        if let Some(d) = drop_item {
                            drops.push(d);
                        }
                        if let Some(u) = use_item {
                            noted.push(u);
                        }
                    } else {
                        inline_kind += u64::from(super::inline::kind(generation) != 0);
                        stripe_live.push((idx, key));
                        batch_keys.push((i, generation));
                    }
                }
                if !batch_keys.is_empty() {
                    super::views_at_batch(batch_keys, pins);
                    for ((idx, key), pin) in stripe_live.iter().copied().zip(pins.iter_mut()) {
                        let made = match &*pin {
                            Some(view) if memo_on => {
                                let at = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - MEMO.trailing_zeros())) as usize;
                                let kept = match &memo[at] {
                                    Some((of, made)) if *of == key => Some(made.clone()),
                                    _ => None,
                                };
                                Some(match kept {
                                    Some(made) => {
                                        memo_hits += 1;
                                        made
                                    }
                                    None => {
                                        let made = self.make(Some(&**view));
                                        if let Some(out) = memo[at].replace((key, made.clone())) {
                                            memo_out.push(out);
                                        }
                                        made
                                    }
                                })
                            }
                            _ => None,
                        };
                        let (drop_item, use_item) = self.write_view_in_stripe(&mut stripe, idx, key, pin, made);
                        if let Some(d) = drop_item {
                            drops.push(d);
                        }
                        if let Some(u) = use_item {
                            noted.push(u);
                        }
                    }
                    // What is left of them holds no resource: `write_view_in_stripe` took
                    // the ones that do (into `drops`, for after the locks).
                    pins.clear();
                }
                pos = end_pos;
            }
            if !noted.is_empty() {
                self.note_uses_batch(noted);
                noted.clear();
            }
        }
        // As `drop(drops)` was: here, after the locks, in order.
        drops.clear();
        stripe_live.clear();
        batch_keys.clear();
        if lists.kept() {
            BATCH_LISTS.set(Some(lists));
        }
        drop(memo);
        drop(memo_out);
        if memo_hits != 0 {
            sync_meter(MEMO_HITS, memo_hits);
        }
        if inline_kind != 0 {
            sync_meter(INLINE_KIND, inline_kind);
            sync_meter(INLINE_MADE, inline_made);
        }
    }

    /// mac: what slot entries of `view` are made of ([`Made`]; none: an unwritten slot's).
    /// Nothing of a slot is read or written here.
    fn make(&self, view: Option<&View>) -> Made {
        let mut meta = SlotMeta::default();
        let epoch = crate::metal::memory::wrap_epoch();
        let entry = match view {
            Some(v) => entry(v, self.sampler, &mut meta),
            None => unwritten(self.sampler),
        };
        let words = if self.memory.is_some() {
            super::host::address_words(view, crate::shader_cache::descriptor_as_data())
        } else {
            [0; 4]
        };
        let stride = if self.strides.is_some() {
            view.map_or(0, |v| super::host::view_stride(v) | super::host::view_kind(v))
        } else {
            0
        };
        Made { entry, meta, words, stride, epoch }
    }

    #[inline]
    fn chunk_has_wrap(&self, chunk: u32, wrap_id: u64) -> bool {
        for s in &self.chunk_seen[chunk as usize] {
            if s.load(Ordering::Acquire) == wrap_id {
                return true;
            }
        }
        false
    }

    #[inline]
    fn chunk_mark_wrap(&self, chunk: u32, wrap_id: u64) {
        let row = &self.chunk_seen[chunk as usize];
        for s in row {
            let cur = s.load(Ordering::Relaxed);
            if cur == wrap_id {
                return;
            }
            if cur == 0 && s.compare_exchange(0, wrap_id, Ordering::Release, Ordering::Relaxed).is_ok() {
                return;
            }
        }
        let slot = ((wrap_id ^ (wrap_id >> 17)) as usize) & 7;
        row[slot].store(wrap_id, Ordering::Release);
    }

    /// Clears slot `index` to unwritten while holding `BUILDING.read()` and its stripe lock.
    #[allow(clippy::type_complexity)]
    fn clear_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
    ) -> Option<(
        Option<super::ViewPin>,
        Option<Arc<crate::metal::texture::MetalTexture>>,
        Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
    )> {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let mut old_tex = None;
        let mut old_depth = None;
        if (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
            old_tex = stripe.remove(&index);
            if let Some(old) = &old_tex {
                crate::metal::texture::remove_slot(old);
            }
        }
        if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        self.slot_wraps[idx_u].store(0, Ordering::Relaxed);
        self.slot_nulls[idx_u].store(0, Ordering::Relaxed);
        // SAFETY: inside our entries.
        unsafe { write_entry(self.entries.add(idx_u), unwritten(self.sampler)) };
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write([0; 4]) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write(0) };
        }
        self.keys[idx_u].store(0, Ordering::Release);
        (old_tex.is_some() || old_depth.is_some()).then_some((None, old_tex, old_depth))
    }

    /// From macbox 68188b2a (`METAL_HEAP_INLINE`): writes the entry of `buffer`, the
    /// buffer view the record `key` names whole, into slot `index` while holding
    /// `BUILDING.read()` and its stripe lock, as [`MetalHeap::write_view_in_stripe`] does for
    /// the view built from that record: `entry`'s `View::Constant` arm ([`buffer`]) and the
    /// buffer arm of `View::Placed` ([`buffer_view`], not typed), with what follows them
    /// there. `epoch_before`: the wrap epoch from before the batch.
    fn write_inline_buffer_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
        key: u64,
        buffer: InlineBuffer,
        epoch_before: u64,
    ) -> (Option<Dropped>, Option<(u64, u32)>) {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let InlineBuffer { va, size, stand, null_stand, words, stride } = buffer;
        // Shaders may reach it at computed addresses too (`crate::metal::pages`).
        pages::name_holding(va, size);
        let (entry, wrap_id, null_view, missed_va) = match crate::metal::memory::translate(va, size) {
            Some(p) => (
                Entry { gpu: p.gpu, view: stand, metadata: size.min(p.left as u64).min(u64::from(u32::MAX)) },
                p.wrap_id,
                stand,
                0u64,
            ),
            None => (Entry { gpu: 0, view: stand, metadata: 0 }, 0u64, if null_stand { stand } else { 0 }, va),
        };
        // The slot views no texture now: what it held goes, as where a view with none is
        // written over one with one.
        let mut old_tex = None;
        let mut old_depth = None;
        if (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
            old_tex = stripe.remove(&index);
            if let Some(old) = &old_tex {
                crate::metal::texture::remove_slot(old);
            }
        }
        if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        self.slot_nulls[idx_u].store(null_view, Ordering::Relaxed);
        self.slot_wraps[idx_u].store(wrap_id, Ordering::Relaxed);
        let chunk = index >> WRAP_CHUNK_SHIFT;
        let wrap_noted = (wrap_id != 0 && !self.chunk_has_wrap(chunk, wrap_id)).then_some((wrap_id, chunk));
        // SAFETY: inside our entries.
        unsafe { write_entry(self.entries.add(idx_u), entry) };
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write(words) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write(stride) };
        }
        if missed_va != 0 {
            let heap_addr = self as *const MetalHeap as usize;
            let page = missed_va >> 16;
            let retry_now = {
                note_missed_slot(page, heap_addr, index);
                crate::metal::memory::wrap_epoch() != epoch_before
                    && crate::metal::memory::translate(missed_va, 1).is_some()
            };
            if retry_now {
                self.keys[idx_u].store(FORGOTTEN_KEY, Ordering::Release);
                self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).push(index);
                self.forgotten_epoch.store(u64::MAX, Ordering::Release);
            } else {
                self.keys[idx_u].store(key, Ordering::Release);
            }
        } else {
            self.keys[idx_u].store(key, Ordering::Release);
        }
        ((old_tex.is_some() || old_depth.is_some()).then_some((None, old_tex, old_depth)), wrap_noted)
    }

    /// Writes resolved `view` for `key` into slot `index` while holding
    /// `BUILDING.read()` and its stripe lock. mac: `made` is what [`MetalHeap::make`] gave
    /// for this view earlier under the same hold (`METAL_HEAP_MEMO`); none: made here.
    ///
    /// mac: `view` is the caller's, taken out of it only where it is handed back to be
    /// dropped after the locks (it holds a resource). It was passed, moved into the result
    /// and moved again by value, 144 bytes a time through `memcpy`, for every slot; what is
    /// left in the caller's holds no resource, and dropping it does nothing.
    #[allow(clippy::type_complexity)]
    fn write_view_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
        key: u64,
        view: &mut Option<super::ViewPin>,
        made: Option<Made>,
    ) -> (
        Option<(
            Option<super::ViewPin>,
            Option<Arc<crate::metal::texture::MetalTexture>>,
            Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
        )>,
        Option<(u64, u32)>,
    ) {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let had_tex = (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0;
        let mut old_tex = None;
        let mut old_depth = None;
        let Made { entry, meta, words, stride: stride_val, epoch: epoch_before } =
            made.unwrap_or_else(|| self.make(view.as_deref()));
        let new_tex = meta.texture;
        let new_depth = meta.depth;
        let new_texback = meta.texback;
        let wrap_id = meta.wrap_id;
        let null_view = meta.null_view;
        let has_view = view.is_some();
        let defer_view = view.as_ref().is_some_and(|v| v.has_held());
        self.slot_nulls[idx_u].store(null_view, Ordering::Relaxed);
        self.slot_wraps[idx_u].store(wrap_id, Ordering::Relaxed);
        let chunk = index >> WRAP_CHUNK_SHIFT;
        let wrap_noted = (wrap_id != 0 && !self.chunk_has_wrap(chunk, wrap_id)).then_some((wrap_id, chunk));
        if new_tex.is_some() || had_tex {
            let same_tex = match (if had_tex { stripe.get(&index) } else { None }, new_tex.as_ref()) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            if !same_tex {
                old_tex = match new_tex {
                    Some(t) => {
                        crate::metal::texture::add_slot(&t);
                        self.tex_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
                        stripe.insert(index, t)
                    }
                    None => {
                        self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
                        stripe.remove(&index)
                    }
                };
                if let Some(old) = &old_tex {
                    crate::metal::texture::remove_slot(old);
                }
            }
        }
        if let Some(dt) = new_depth {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, dt);
            self.depth_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if let Some(tb) = new_texback {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, tb);
            self.texback_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        // SAFETY: inside our entries.
        unsafe { write_entry(self.entries.add(idx_u), entry) };
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write(words) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write(stride_val) };
        }
        if meta.missed_va != 0 {
            let heap_addr = self as *const MetalHeap as usize;
            let page = meta.missed_va >> 16;
            let retry_now = {
                note_missed_slot(page, heap_addr, index);
                crate::metal::memory::wrap_epoch() != epoch_before
                    && crate::metal::memory::translate(meta.missed_va, 1).is_some()
            };
            if retry_now {
                self.keys[idx_u].store(FORGOTTEN_KEY, Ordering::Release);
                self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).push(index);
                self.forgotten_epoch.store(u64::MAX, Ordering::Release);
            } else {
                self.keys[idx_u].store(if has_view { key } else { 0 }, Ordering::Release);
            }
        } else {
            self.keys[idx_u].store(if has_view { key } else { 0 }, Ordering::Release);
        }
        let drop_item = if defer_view || old_tex.is_some() || old_depth.is_some() {
            Some((if defer_view { view.take() } else { None }, old_tex, old_depth))
        } else {
            None
        };
        (drop_item, wrap_noted)
    }

    /// Makes slot `index`'s entry from the title's record at `handle`.
    pub(crate) fn mirror(&self, index: u32, handle: u64) {
        if index >= self.count {
            return;
        }
        // SAFETY: the caller passes a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let slot = &self.keys[index as usize];
        let cur = slot.load(Ordering::Acquire);
        if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
            return;
        }
        let drop_item = {
            let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
            let mut stripe = self.slot_locks[(index as usize >> 8) & (SLOT_LOCKS - 1)].lock().unwrap_or_else(|e| e.into_inner());
            // Re-read under the stripe lock so a slower thread cannot overwrite a newer record.
            // SAFETY: the caller passes a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            let cur = slot.load(Ordering::Acquire);
            let (drop_item, noted) = if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                (None, None)
            } else if tag != VIEW_TAG || key == 0 {
                (self.clear_in_stripe(&mut stripe, index), None)
            } else {
                let mut view = view_at(i, generation);
                self.write_view_in_stripe(&mut stripe, index, key, &mut view, None)
            };
            drop(stripe);
            if let Some((wrap, chunk)) = noted {
                self.note_use_chunk(wrap, chunk);
            }
            drop_item
        };
        drop(drop_item);
    }

    /// Records that chunk `chunk` of this heap references wrap `wrap_id`, then
    /// publishes `wrap_id` in `chunk_seen[chunk]` so subsequent slots in this
    /// chunk referencing the same wrap skip `USES` completely.
    fn note_use_chunk(&self, wrap_id: u64, chunk: u32) {
        let me = self as *const MetalHeap as usize;
        {
            let mut uses = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner());
            uses.get_or_insert_with(HashMap::default).entry(wrap_id).or_default().insert((me, chunk));
        }
        self.chunk_mark_wrap(chunk, wrap_id);
    }

    /// Records a batch of `(wrap_id, chunk)` uses grouped by shard so each
    /// shard lock is acquired at most once per batch.
    fn note_uses_batch(&self, items: &mut [(u64, u32)]) {
        let me = self as *const MetalHeap as usize;
        if items.len() == 1 {
            let (wrap_id, chunk) = items[0];
            self.note_use_chunk(wrap_id, chunk);
            return;
        }
        items.sort_unstable_by_key(|&(wrap_id, chunk)| ((wrap_id as usize) & (USE_SHARDS - 1), wrap_id, chunk));
        let mut i = 0;
        while i < items.len() {
            let shard = (items[i].0 as usize) & (USE_SHARDS - 1);
            let mut j = i + 1;
            while j < items.len() && ((items[j].0 as usize) & (USE_SHARDS - 1)) == shard {
                j += 1;
            }
            {
                let mut uses = USES[shard].lock().unwrap_or_else(|e| e.into_inner());
                let map = uses.get_or_insert_with(HashMap::default);
                let mut prev = (0u64, u32::MAX);
                for &(wrap_id, chunk) in &items[i..j] {
                    if (wrap_id, chunk) == prev {
                        continue;
                    }
                    prev = (wrap_id, chunk);
                    map.entry(wrap_id).or_default().insert((me, chunk));
                }
            }
            let mut prev = (0u64, u32::MAX);
            for &(wrap_id, chunk) in &items[i..j] {
                if (wrap_id, chunk) == prev {
                    continue;
                }
                prev = (wrap_id, chunk);
                self.chunk_mark_wrap(chunk, wrap_id);
            }
            i = j;
        }
    }
}

/// mac: how a Metal heap sync shares its slots out to worker threads
/// (`METAL_HEAP_STRIPES`, [`sync_shares`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SyncShares {
    /// As before: the ranges in up to six shares by their number, each looked at and made
    /// on a worker, from 4,096 told slots or 8,192 slots of written pages (those cut into
    /// ranges of 2,048 slots) in four ranges or more.
    Runs,
    /// From macbox 60c3ac4c (`=chunks`): as [`SyncShares::Runs`], but the written pages cut
    /// into ranges of 512 slots and handed to workers from 2,048 slots; told slots as before.
    Chunks,
    /// From macbox 68188b2a (`=1`): [`MetalHeap::sync_ranges_striped`], for told slots and
    /// written pages alike (the written pages cut into ranges of 512 slots).
    Stripes,
}

impl SyncShares {
    /// For a heap's written pages: the slots a range of them holds at most, and the slots
    /// from which [`SyncShares::Runs`] and [`SyncShares::Chunks`] hand the ranges to workers.
    pub(crate) fn written(self) -> (u32, u64) {
        match self {
            SyncShares::Runs => (2048, 8192),
            SyncShares::Chunks | SyncShares::Stripes => (512, 2048),
        }
    }
}

/// Slots from which [`MetalHeap::sync_ranges_striped`] has the workers look (in eight
/// ranges or more): below that the look is the calling thread's.
const STRIPED_LOOK_SLOTS: u64 = 32_768;

/// `METAL_HEAP_STRIPES`, read once: unset, empty, `0` or `off`, as before
/// ([`SyncShares::Runs`]); `chunks`, [`SyncShares::Chunks`]; anything else,
/// [`SyncShares::Stripes`].
///
/// The slots looked at and the entries made are the same in every form: each changed slot
/// is made from its record under its stripe's lock, on whichever thread. What changes is
/// which threads do it and in what order. Off by default: a sync that goes to rayon's
/// workers wakes them and sleeps until they are done, which under Wine costs the calling
/// thread tens of microseconds or more whatever the work, and `METAL_HEAP_PAR`
/// (2 December, removed), which made the changed slots on workers in equal shares, showed no
/// gain here.
pub(crate) fn sync_shares() -> SyncShares {
    static MODE: std::sync::OnceLock<SyncShares> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = sync_shares_of(std::env::var("METAL_HEAP_STRIPES").ok().as_deref());
        if mode != SyncShares::Runs {
            tracing::info!(
                ?mode,
                "METAL_HEAP_STRIPES: how a Metal heap sync shares its slots out to worker threads \
                 (unset: by ranges, from 4096 told slots)"
            );
        }
        mode
    })
}

/// [`sync_shares`]'s rule.
fn sync_shares_of(value: Option<&str>) -> SyncShares {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => SyncShares::Runs,
        Some("chunks") => SyncShares::Chunks,
        Some(_) => SyncShares::Stripes,
    }
}

/// The shares [`MetalHeap::sync_ranges_striped`] hands to `workers` threads: `changed` cut
/// after every `changed.len() / workers` slots or so (64 at least), each cut moved on to
/// where the stripe of the slots changes (256 slots in a row share a lock,
/// [`SLOT_LOCKS`]), so that no stripe of slots in rising order is in two shares.
fn stripe_shares(changed: &[(u32, u64)], workers: usize) -> Vec<&[(u32, u64)]> {
    let target = changed.len().div_ceil(workers.max(1)).max(64);
    let mut shares = Vec::with_capacity(workers);
    let mut pos = 0usize;
    while pos < changed.len() {
        let mut end = (pos + target).min(changed.len());
        if end < changed.len() {
            let stripe = changed[end - 1].0 >> 8;
            while end < changed.len() && changed[end].0 >> 8 == stripe {
                end += 1;
            }
        }
        shares.push(&changed[pos..end]);
        pos = end;
    }
    shares
}

/// mac: the Metal path's heap syncs since the last frame line ([`log_sync`]), log only. The
/// counts are always kept (a relaxed add each); the times only with `METAL_TIMELINE`
/// ([`sync_clock`]), whose `x_heaps_us` marks they split.
static SYNC_METER: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
/// Heap syncs that had slots to look at.
pub(crate) const SYNCS: usize = 0;
/// Of them, handed to worker threads.
pub(crate) const WIDE: usize = 1;
/// Slots looked at, and slots found changed.
const LOOKED: usize = 2;
const CHANGED: usize = 3;
/// Questions about a region of title memory ([`sync_region`]).
const REGIONS: usize = 4;
const REGION_NS: usize = 5;
/// Taking the told slots (`super::reports::take`), or the written pages of a heap whose
/// slots are not told (the write watch's `take`).
pub(crate) const TAKE_NS: usize = 6;
/// The looks and the makings, summed over the threads that ran them.
const LOOK_NS: usize = 7;
const MAKE_NS: usize = 8;
/// The calling thread's time in a heap's sync, all of it.
pub(crate) const WALL_NS: usize = 9;
/// Changed slots that took an entry made earlier in their batch (`METAL_HEAP_MEMO`).
const MEMO_HITS: usize = 10;
/// The calling thread's time making again the slots whose wrap had gone
/// ([`MetalHeap::sync_forgotten`]; macbox 60c3ac4c's `forgot`).
pub(crate) const FORGOT_NS: usize = 11;
/// Questions about title memory that the wraps or a direct reservation answered
/// (`METAL_HEAP_REGION_WRAPS`), their time in `REGION_NS` with the others'.
const REGION_WRAPS: usize = 12;
/// Changed slots, in batches of two or more, whose records name a view whole
/// (`super::inline`), and those of them made from the record's words
/// (`METAL_HEAP_INLINE`).
const INLINE_KIND: usize = 13;
const INLINE_MADE: usize = 14;

pub(crate) fn sync_meter(at: usize, n: u64) {
    SYNC_METER[at].fetch_add(n, Ordering::Relaxed);
}

/// Now, where the heap syncs' steps are timed (`METAL_TIMELINE`); else none, and
/// nothing is timed.
pub(crate) fn sync_clock() -> Option<std::time::Instant> {
    crate::timeline::on().then(std::time::Instant::now)
}

/// The time since `since` ([`sync_clock`]) added to the meter's `at`.
pub(crate) fn sync_clocked(at: usize, since: Option<std::time::Instant>) {
    if let Some(since) = since {
        sync_meter(at, since.elapsed().as_nanos() as u64);
    }
}

/// [`crate::host::source_region`] for a heap sync: the end and readability of the region of
/// title memory holding `at`, counted (under Wine the question walks the region's pages to
/// its end with the lock every page fault takes).
pub(crate) fn sync_region(at: usize) -> (usize, bool) {
    let asking = sync_clock();
    let found = crate::host::source_region(at);
    sync_meter(REGIONS, 1);
    sync_clocked(REGION_NS, asking);
    found
}

/// mac: `METAL_HEAP_REGION_WRAPS=1` (off by default; from macbox 60c3ac4c), read
/// once: a heap sync asks the runtime's own tables whether the title memory holding a heap's
/// slots can be read, before it asks `VirtualQuery` ([`sync_region`]): a heap that lies whole
/// in a direct-mapped Metal reservation is read with no question ([`sync_heap_direct`]), and
/// memory the wraps hold as far as the sync needs it is taken as readable
/// ([`sync_region_of`]).
///
/// Why: the write watch gives the 64 KiB pages of title memory different protections as the
/// title writes them, and `VirtualQuery` answers for one run of pages of one protection, so
/// a sync over written pages asked once a page, each question a walk under the lock every
/// page fault takes. The slots looked at are the ones looked at before, and those a region's
/// end cut off besides (a slot that straddled two regions was passed by).
///
/// Behind a switch: where a wrap is over memory that cannot be read, the sync faults. The
/// tables say so only by what this file and `watch` keep to (a wrap is over committed
/// memory, the watch guards with read-only, a wrap goes before its memory does); nothing
/// has run it in the game.
pub(crate) fn sync_region_wraps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_HEAP_REGION_WRAPS");
        if on {
            tracing::info!(
                "METAL_HEAP_REGION_WRAPS=1: a Metal heap sync asks the wraps and the direct reservations \
                 whether a heap's memory can be read, before VirtualQuery"
            );
        }
        on
    })
}

/// Whether a heap sync may read all of the heap at `start`, `bytes` long, with no question
/// ([`sync_region_wraps`]): it lies whole in one direct-mapped Metal reservation, which is
/// committed read-write from its start to its release, pages no view is mapped at reading as
/// zeros (`gdkrt-hle`'s `xmem`).
///
/// macbox holds the reservations' lock shared while it reads (`with_metal_physical_read`,
/// so a release waits for the sync). Here the test alone: between a region question and the
/// read nothing held the memory either.
pub(crate) fn sync_heap_direct(start: u64, bytes: u64) -> bool {
    if !sync_region_wraps() {
        return false;
    }
    let asking = sync_clock();
    let direct = crate::watch::in_metal_physical_reservation(start as usize, bytes as usize);
    if direct {
        sync_meter(REGION_WRAPS, 1);
    }
    sync_clocked(REGION_NS, asking);
    direct
}

/// [`sync_region`] for a sync that reads `[at, upto)` next: with `wraps`
/// ([`sync_region_wraps`]), where the wraps hold all of it, the end of what they hold from
/// `at` on, readable, with no `VirtualQuery`; else [`sync_region`]'s answer, as before (so a
/// range the wraps hold only a part of is cut where it was cut before).
pub(crate) fn sync_region_of(at: usize, upto: usize, wraps: bool) -> (usize, bool) {
    if wraps && upto > at {
        let asking = sync_clock();
        if let Some(end) = crate::metal::memory::wrapped_run_end(at, upto).filter(|&end| end >= upto) {
            sync_meter(REGION_WRAPS, 1);
            sync_clocked(REGION_NS, asking);
            return (end, true);
        }
    }
    sync_region(at)
}

/// With the frame line (`frames` since the last one) and `METAL_TIMELINE`: what the
/// Metal path's heap syncs looked at and made, and where their time went. Log only.
///
/// The line ends with the segments the submissions handed on, how many of them had their
/// title addresses resolved again, and the time of deciding that and resolving them
/// (`crate::metal::queue::take_resolves`; macbox 60c3ac4c's `resolve`): the other step of a
/// submission whose cost the wraps decide.
pub(crate) fn log_sync(frames: f64) {
    let n: [f64; 15] = std::array::from_fn(|i| SYNC_METER[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let [segments, resolved, resolve_ns] = crate::metal::queue::take_resolves().map(|count| count as f64 / frames);
    if !crate::timeline::on() || n[SYNCS] <= 0.0 {
        return;
    }
    tracing::info!(
        "metal heap syncs (timed with METAL_TIMELINE): {:.1}/frame had slots to look at, {:.1} of them \
         on worker threads; {:.0} slots/frame looked at, {:.0} of them changed and made again ({:.0} with an \
         entry kept from the same batch, METAL_HEAP_MEMO; {:.0} whose records name a view whole, \
         {:.0} of those made from the record's words, METAL_HEAP_INLINE); {:.2} ms/frame of \
         the calling thread in all: {:.2} ms taking the told slots or written pages, {:.1} region questions \
         and {:.1} answered by the wraps (METAL_HEAP_REGION_WRAPS) in {:.2} ms, {:.2} ms making \
         forgotten slots again; summed over the threads that ran them, the looks \
         {:.2} ms and the makings {:.2} ms; segments: {:.1}/frame submitted with commands, {:.1} of them \
         resolved again, {:.2} ms deciding that and resolving them",
        n[SYNCS],
        n[WIDE],
        n[LOOKED],
        n[CHANGED],
        n[MEMO_HITS],
        n[INLINE_KIND],
        n[INLINE_MADE],
        n[WALL_NS] / 1e6,
        n[TAKE_NS] / 1e6,
        n[REGIONS],
        n[REGION_WRAPS],
        n[REGION_NS] / 1e6,
        n[FORGOT_NS] / 1e6,
        n[LOOK_NS] / 1e6,
        n[MAKE_NS] / 1e6,
        segments,
        resolved,
        resolve_ns / 1e6,
    );
}

/// A view heap twin of our own with no title slots, for draws and
/// dispatches that bind none (title memory through its page table only).
pub(crate) fn own() -> Option<&'static MetalHeap> {
    static OWN: std::sync::OnceLock<Option<Arc<MetalHeap>>> = std::sync::OnceLock::new();
    OWN.get_or_init(|| MetalHeap::new(false, 0)).as_deref()
}

/// Live heap twins by pinned `Arc::as_ptr` address (`Weak` so upgrading is
/// memory-safe and a moved stack value can never be registered).
static LIVE: Mutex<Option<HashMap<usize, Weak<MetalHeap>>>> = Mutex::new(None);
/// Sharded by wrap instance id: the `(twin, chunk)` 1,024-slot chunks that
/// contain slots made from that wrap (`forget_uses` scans each chunk's
/// `slot_wraps` under `BUILDING.write()`).
const USE_SHARDS: usize = 64;
type UseMap = HashMap<u64, crate::fast_hash::FastSet<(usize, u32)>>;
static USES: [Mutex<Option<UseMap>>; USE_SHARDS] = [const { Mutex::new(None) }; USE_SHARDS];

#[inline]
fn use_shard(wrap_id: u64) -> &'static Mutex<Option<UseMap>> {
    &USES[(wrap_id as usize) & (USE_SHARDS - 1)]
}

/// Slots forgotten because the wrap they named went.
static FORGOTTEN: AtomicU64 = AtomicU64::new(0);

/// Slots made null because their wrap went, so far.
#[cfg(test)]
pub(crate) fn forgotten() -> u64 {
    FORGOTTEN.load(Ordering::Relaxed)
}

/// From macbox 7a267fdc: whether any live descriptor-heap slot currently references
/// `wrap_id`. Caller must hold `crate::metal::memory::BUILDING.write()` so no concurrent
/// `sync_ranges` / `mirror` can install a new reference while checking.
pub(crate) fn has_live_uses(wrap_id: u64) -> bool {
    let chunks: Vec<(usize, u32)> = {
        let guard = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner());
        let Some(list) = guard.as_ref().and_then(|u| u.get(&wrap_id)) else {
            return false;
        };
        list.iter().copied().collect()
    };
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    for (heap, chunk) in chunks {
        let Some(h) = heaps.get(&heap) else {
            continue;
        };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.count as usize);
        for slot in first..last {
            if h.slot_wraps[slot].load(Ordering::Relaxed) == wrap_id {
                return true;
            }
        }
    }
    if let Some(map) = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        map.remove(&wrap_id);
    }
    false
}

/// Wrap instance `wrap_id` is gone: every slot still made from it is null
/// until made again (a typed view's texture buffer and the wrap's GPU
/// addresses are gone).
fn forget_uses(wrap_id: u64) {
    let Some(list) = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|u| u.remove(&wrap_id)) else {
        return;
    };
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    let default_stand = stand_in(0).unwrap_or(0);
    for (heap, chunk) in list {
        let Some(h) = heaps.get(&heap) else {
            continue;
        };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.count as usize);
        let mut added = Vec::new();
        for slot in first..last {
            if h.slot_wraps[slot].load(Ordering::Relaxed) == wrap_id {
                h.slot_wraps[slot].store(0, Ordering::Relaxed);
                h.keys[slot].store(FORGOTTEN_KEY, Ordering::Release);
                let null_view = h.slot_nulls[slot].load(Ordering::Relaxed);
                let view = if null_view != 0 { null_view } else { default_stand };
                // SAFETY: inside its entries.
                unsafe { write_entry(h.entries.add(slot), Entry { view, ..Entry::default() }) };
                added.push(slot as u32);
            }
        }
        if !added.is_empty() {
            FORGOTTEN.fetch_add(added.len() as u64, Ordering::Relaxed);
            h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&added);
            // From macbox 7a267fdc (there always; here with the span switches, which make
            // spans go while the wraps under them stay): made again at the next sync, not
            // only once a new wrap has arrived.
            if crate::metal::memory::span_switches() {
                h.forgotten_epoch.store(u64::MAX, Ordering::Release);
            }
        }
    }
}

/// Slots waiting for a wrap, by 64 KiB page.
type MissedWaits = HashMap<u64, Vec<(usize, u32)>>;

/// Slots whose buffer lookup missed a wrap, keyed by 64 KiB page (`va >> 16`),
/// so only newly arriving wraps covering that exact page re-queue those slots.
static MISSED_WAITS: Mutex<Option<MissedWaits>> = Mutex::new(None);
static MISSED_WAITS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_missed_slot(page: u64, heap: usize, slot: u32) {
    let mut map = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let list = map.get_or_insert_with(HashMap::default).entry(page).or_default();
    if !list.contains(&(heap, slot)) {
        list.push((heap, slot));
        MISSED_WAITS_COUNT.fetch_add(1, Ordering::Release);
    }
}

/// Wakes any descriptor slots waiting on pages inside `[at .. at + len)`.
pub(crate) fn wraps_arrived(at: u64, len: u64) {
    if len == 0 || MISSED_WAITS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let first_page = at >> 16;
    let last_page = at.saturating_add(len - 1) >> 16;
    let woken: Vec<(usize, u32)> = {
        let mut guard = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_mut() else { return };
        let pages: Vec<u64> = if (last_page - first_page) < map.len() as u64 {
            (first_page..=last_page).filter(|p| map.contains_key(p)).collect()
        } else {
            map.keys().copied().filter(|&p| p >= first_page && p <= last_page).collect()
        };
        if pages.is_empty() {
            return;
        }
        let mut out = Vec::new();
        for p in pages {
            if let Some(list) = map.remove(&p) {
                MISSED_WAITS_COUNT.fetch_sub(list.len(), Ordering::Release);
                out.extend(list);
            }
        }
        out
    };
    if woken.is_empty() {
        return;
    }
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    let mut by_heap: HashMap<usize, Vec<u32>> = HashMap::default();
    for (heap, slot) in woken {
        by_heap.entry(heap).or_default().push(slot);
    }
    for (heap, slots) in by_heap {
        let Some(h) = heaps.get(&heap) else { continue };
        for &slot in &slots {
            if (slot as usize) < h.keys.len() {
                h.keys[slot as usize].store(FORGOTTEN_KEY, Ordering::Release);
            }
        }
        h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&slots);
        h.forgotten_epoch.store(u64::MAX, Ordering::Release);
    }
}

fn forget_missed_heap(heap: usize) {
    if MISSED_WAITS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else { return };
    let mut removed = 0usize;
    map.retain(|_, list| {
        let before = list.len();
        list.retain(|&(h, _)| h != heap);
        removed += before - list.len();
        !list.is_empty()
    });
    if removed > 0 {
        MISSED_WAITS_COUNT.fetch_sub(removed, Ordering::Release);
    }
}

impl Drop for MetalHeap {
    fn drop(&mut self) {
        let self_addr = self as *const MetalHeap as usize;
        forget_missed_heap(self_addr);
        for stripe in self.slot_locks.iter() {
            let textures = std::mem::take(&mut *stripe.lock().unwrap_or_else(|e| e.into_inner()));
            for (_, t) in textures {
                crate::metal::texture::remove_slot(&t);
            }
        }
        if let Some(live) = LIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            live.remove(&self_addr);
        }
        // The page table writes pairs into the entries: no longer.
        if let Some((table, _, _)) = &self.memory {
            pages::forget(table);
        }
        // Lists recorded or running may still read it: released and freed
        // frames on (`metal::memory::bury`).
        crate::metal::memory::bury(self.handle);
        crate::metal::memory::bury_memory(self.entries.cast());
        let _ = self.bytes;
    }
}

/// A buffer view's range from its description words: (offset, size) in
/// bytes, given the buffer's size. SRV and UAV descriptions differ in where
/// the buffer fields are.
pub(crate) fn buffer_range(desc: &[u32; 10], unordered: bool, len: u64) -> (u64, u64) {
    let (format, dimension) = (desc[0], desc[1]);
    const BUFFER: u32 = 1;
    const RAW: u32 = 1;
    if dimension != BUFFER {
        return (0, len);
    }
    // SRV: union at word 4; UAV: at word 2 (no component mapping).
    let at = if unordered { 2 } else { 4 };
    let first = u64::from(desc[at]) | u64::from(desc[at + 1]) << 32;
    let (elements, stride) = (u64::from(desc[at + 2]), u64::from(desc[at + 3]));
    // The flags are word 8 in both.
    let flags = desc[8];
    let size = if flags & RAW != 0 {
        4
    } else if stride != 0 {
        stride
    } else {
        crate::resource::element(format).map_or(4, |(bytes, _)| bytes)
    };
    let offset = (first * size).min(len);
    (offset, (elements * size).min(len - offset))
}

fn entry(view: &View, sampler: bool, meta: &mut SlotMeta) -> Entry {
    match view {
        View::Constant(address, size) => {
            pages::name_holding(*address, u64::from(*size));
            buffer(*address, u64::from(*size), meta)
        }
        View::Shader(resource, desc) | View::Unordered(resource, _, desc) => {
            let unordered = matches!(view, View::Unordered(..));
            match crate::resource::buffer_bytes(*resource as This) {
                Some((at, len)) => buffer_view(at as u64, len, desc.as_ref(), unordered, meta),
                None => match texture_entry(*resource as This, desc.as_ref(), unordered, meta) {
                    Some(e) => e,
                    None => {
                        meta.depth = None;
                        meta.texback = None;
                        null_view(desc.as_ref(), unordered)
                    }
                },
            }
        }
        // Views of memory the title placed itself, as the D3D12 path makes
        // them: a texture's as a view of the title texture made at that
        // memory, a buffer's as a view of the memory's range.
        View::Placed(unordered, resource, desc) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            if resource[0] == 1 {
                let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                let words: Option<[u32; 10]> = desc[..10].try_into().ok();
                buffer_view(address, len, words.as_ref(), *unordered, meta)
            } else if address == 0 {
                null_view(desc[..10].try_into().ok(), *unordered)
            } else {
                match super::host::placed_texture(view) {
                    Some(v) => entry(&v, sampler, meta),
                    None => {
                        note_placed_miss(resource, desc);
                        null_view(desc[..10].try_into().ok(), *unordered)
                    }
                }
            }
        }
        View::Sampler(words) if sampler => sampler_entry(*words),
        View::ConsoleSampler(words) if sampler => {
            let d = crate::sampler::console(words, true);
            let b = d.BorderColor;
            sampler_entry([
                d.Filter.0 as u32,
                d.AddressU.0 as u32,
                d.AddressV.0 as u32,
                d.AddressW.0 as u32,
                d.MipLODBias.to_bits(),
                d.MaxAnisotropy,
                d.ComparisonFunc.0 as u32,
                b[0].to_bits(),
                b[1].to_bits(),
                b[2].to_bits(),
                b[3].to_bits(),
                d.MinLOD.to_bits(),
                d.MaxLOD.to_bits(),
            ])
        }
        _ => unwritten(sampler),
    }
}

/// The entry of a slot the title has not written (or holds no view of
/// ours): for views, a 2D null texture over zeros (its type unknown; a
/// mismatch reads nothing, id 0 faults); for samplers, a linear, clamped
/// sampler.
fn unwritten(sampler: bool) -> Entry {
    static ENTRIES: std::sync::OnceLock<[Entry; 2]> = std::sync::OnceLock::new();
    let e = ENTRIES.get_or_init(|| {
        let view = Entry { gpu: 0, view: null_texture(2, 0, false).unwrap_or(0), metadata: 0 };
        // D3D12_SAMPLER_DESC: linear, clamp, no bias, anisotropy 1, never,
        // border 0, LOD 0 to max.
        let sampler = sampler_entry([0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, f32::MAX.to_bits()]);
        [view, sampler]
    });
    e[usize::from(sampler)]
}

/// The entry of a view Metal has nothing for (D3D12's null views, made
/// with no resource, and views of textures not made): reads give 0 and
/// writes are dropped, as through D3D12's null view of that dimension, the
/// D3D12 path's `null_like`. A typed access must still find a texture of
/// the view's type and kind: through id 0 it faults or hangs the GPU.
fn null_view(desc: Option<&[u32; 10]>, unordered: bool) -> Entry {
    let (dxgi, dimension) = desc.map_or((0, 4), |d| (d[0], d[1]));
    // A buffer: no range, and a texture buffer for typed accesses.
    if dimension == 1 {
        return Entry { view: stand_in(dxgi).unwrap_or(0), ..Entry::default() };
    }
    // Metal texture types by D3D12 view dimension, as `texture_entry`, but
    // 1D as 2D: the title fills empty slots with null 1D views its shaders
    // read as 2D textures; D3D12's null views (and the console's) have no
    // type, Metal's textures do (shader validation: "Invalid texture type
    // MTLTextureType1D bound to shader, expected MTLTextureType2D").
    let kind = match dimension {
        2 => 2,
        3 => 3,
        5 => 3,
        6 => 4,
        7 => 8,
        8 => 7,
        9 => 5,
        10 => 6,
        _ => 2,
    };
    Entry { view: null_texture(kind, dxgi, unordered).unwrap_or(0), ..Entry::default() }
}

/// A 1×1 texture of Metal type `kind` over zeros of ours, of DXGI format
/// `dxgi`'s kind (float, unsigned or signed): what null views of that type
/// name. Made once per type and kind; shaders may write the ones not
/// multisampled.
fn null_texture(kind: u64, dxgi: u32, _unordered: bool) -> Option<u64> {
    use crate::metal::format::mtl;
    static FAST_NULLS: [[AtomicU64; 3]; 9] = [const { [const { AtomicU64::new(0) }; 3] }; 9];
    static MADE_NULLS: Mutex<Option<HashMap<(u64, u64), u64>>> = Mutex::new(None);
    let (fk, format) = match super::host::integer_format(crate::resource::pc_format(dxgi)) {
        Some(false) => (1usize, mtl::RGBA32_UINT),
        Some(true) => (2usize, mtl::RGBA32_SINT),
        None => (0usize, mtl::RGBA32_FLOAT),
    };
    if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
        let id = cell.load(Ordering::Acquire);
        if id != 0 {
            return Some(id);
        }
    }
    let mut made = MADE_NULLS.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::default);
    if let Some(&id) = made.get(&(kind, format)) {
        if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
            cell.store(id, Ordering::Release);
        }
        return Some(id);
    }
    let multisampled = kind == 4 || kind == 8;
    let t = crate::metal::metal()?.texture(crate::metal::TextureArgs {
        kind,
        format,
        width: 1,
        height: 1,
        depth: 1,
        layers: 1,
        levels: 1,
        samples: if multisampled { 4 } else { 1 },
        // Shader read and write (not multisampled), pixel-format views.
        usage: 1 | 0x10 | if multisampled { 0 } else { 2 },
        // Shared: fresh pages of zeros.
        storage: 0,
        ..Default::default()
    })?;
    made.insert((kind, format), t.resource_id);
    if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
        cell.store(t.resource_id, Ordering::Release);
    }
    Some(t.resource_id)
}

/// Views of memory the title placed itself with no title texture there
/// (`host::placed_texture`): counted, the first few logged.
static PLACED_MISSES: AtomicU64 = AtomicU64::new(0);

fn note_placed_miss(resource: &[u32; 14], desc: &[u32; 16]) {
    if PLACED_MISSES.fetch_add(1, Ordering::Relaxed) < 6 {
        tracing::warn!(?resource, ?desc, "metal: a placed texture view with no title texture at its memory");
    }
}

/// D3D12 `Shader4ComponentMapping` plus format channel-order differences as
/// Metal's packed `ViewArgs.swizzle` (0 for identity; bit 32 marks a non-identity
/// swizzle so an all-zero channel map is not mistaken for identity).
fn srv_swizzle(format: u64, mapping: u32) -> u64 {
    use crate::metal::format::mtl;
    // MTLTextureSwizzle: Zero=0, One=1, Red=2, Green=3, Blue=4, Alpha=5.
    let base: [u8; 4] = match format {
        // D3D12 X32_TYPELESS_G8X24_UINT / X24_TYPELESS_G8_UINT places stencil in G;
        // Metal X32_Stencil8 places stencil in R.
        mtl::X32_STENCIL8 => [0, 2, 0, 1],
        // D3D12 B4G4R4A4_UNORM [B,G,R,A] vs Metal ABGR4Unorm [A,B,G,R].
        mtl::ABGR4_UNORM => [3, 4, 5, 2],
        _ => [2, 3, 4, 5],
    };
    let m = if mapping == 0 { 0x1688 } else { mapping };
    let mut ch = [0u8; 4];
    for (c, out) in ch.iter_mut().enumerate() {
        *out = match (m >> (3 * c)) & 7 {
            s @ 0..=3 => base[s as usize],
            4 => 0,
            5 => 1,
            _ => base[c],
        };
    }
    if ch == [2, 3, 4, 5] {
        0
    } else {
        u64::from(ch[0])
            | (u64::from(ch[1]) << 8)
            | (u64::from(ch[2]) << 16)
            | (u64::from(ch[3]) << 24)
            | (1u64 << 32)
    }
}

/// A texture entry for a shader-resource (or unordered-access) view of title
/// texture `resource` with D3D12 view description `desc` (none: all of it
/// in its own format): its Metal view's id. The texture is listed for the
/// uploads before submissions (`crate::metal::texture::refresh_viewed`).
fn texture_entry(resource: This, desc: Option<&[u32; 10]>, unordered: bool, meta: &mut SlotMeta) -> Option<Entry> {
    use crate::metal::format;
    // In the view's format where Metal views the texture's so, else the
    // memory's texture in that format.
    let t = match desc.map(|d| d[0]) {
        Some(dxgi) if dxgi != 0 => crate::metal::texture::texture_as(resource, dxgi)?,
        _ => crate::metal::texture::texture(resource)?,
    };
    if !t.target {
        meta.texture = Some(t.clone());
    }
    if format::has_depth(t.format) || format::has_stencil(t.format) {
        meta.depth = Some((t.clone(), unordered));
    }
    let all = |n: u32, of: u32| if n == u32::MAX || n == 0 { of } else { n };
    if unordered {
        crate::metal::texture::note_unordered(&t);
        if crate::texback::wanted(resource) {
            meta.texback = Some(resource as usize);
        }
        // Depth/stencil textures written via compute UAV route to their writable
        // colour twin (matching `crate::twin` on D3D12, e.g. 16-bit material depth
        // and shadow-map copies).
        if format::has_depth(t.format) || format::has_stencil(t.format) {
            let twin = t.depth_twin()?;
            let (dxgi, dimension, level, slice, slices, plane) = match desc {
                Some(d) => {
                    let w = &d[2..];
                    let plane = match d[1] {
                        4 => w[1] as usize,
                        5 => w[3] as usize,
                        _ => 0,
                    };
                    let (lvl, sl, sls) = match d[1] {
                        3 | 5 => (w[0], w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
                        _ => (w[0], 0, 1),
                    };
                    (d[0], d[1], lvl, sl, sls, plane)
                }
                None => (0, 4, 0, 0, 1, 0),
            };
            let pt = twin.planes.get(plane)?;
            let kind = match dimension {
                2 => 2,
                3 => 3,
                4 => 2,
                5 => 3,
                _ => pt.kind,
            };
            let level = level.min(pt.mips.saturating_sub(1));
            let max_slices = pt.depth_or_layers.max(1);
            let slice = slice.min(max_slices.saturating_sub(1));
            let slices = if matches!(kind, 0 | 2) { 1 } else { slices.min(max_slices.saturating_sub(slice)).max(1) };
            let pc = if dxgi == 0 { 0 } else { crate::resource::pc_format(dxgi) };
            let is_int = super::host::integer_format(pc).is_some() || matches!(pc, 22 | 47);
            let view_format = if plane == 1 {
                format::mtl::R8_UINT
            } else if twin.is_u16 {
                if pc == 0 || is_int { format::mtl::R16_UINT } else { format::mtl::R16_UNORM }
            } else if pc == 0 || is_int {
                format::mtl::R32_UINT
            } else {
                format::mtl::R32_FLOAT
            };
            let view = pt.view((view_format, kind, level, 1, slice, slices, 0))?;
            return Some(Entry { gpu: 0, view: view.resource_id, metadata: 0 });
        }
    }
    // Single-sample RGB9E5_FLOAT textures are backed by R32_UINT so aliased
    // UAVs can write them without remaking; default/format-0 SRVs view as RGB9E5.
    let rgb9e5_default = |res: This| -> bool {
        !unordered
            && t.format == format::mtl::R32_UINT
            && crate::resource::texture_memory(res).is_some_and(|(_, rd)| crate::resource::pc_format(rd.format) == 67)
    };
    let Some(d) = desc else {
        crate::metal::texture::note_viewed_mip(&t, 0);
        let format = if rgb9e5_default(resource) { format::mtl::RGB9E5_FLOAT } else { t.format };
        let swizzle = if unordered { 0 } else { srv_swizzle(format, 0x1688) };
        if format != t.format || swizzle != 0 {
            let slices = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
            let view = t.view((format, t.kind, 0, t.mips, 0, slices, swizzle))?;
            return Some(Entry { gpu: 0, view: view.resource_id, metadata: 0 });
        }
        return Some(Entry { gpu: 0, view: t.resource_id, metadata: 0 });
    };
    let (dxgi, dimension) = (d[0], d[1]);
    // Metal texture types by D3D12 view dimension (SRV and UAV numbering
    // agree for these): 1D/1D array are backed by 2D/2D array of height 1
    // because Apple's Metal Shader Converter lowers DXIL Texture1D/1DArray
    // accesses to texture2d / texture2d_array; 2D, 2D array, 2D MS, 2D MS
    // array, 3D, cube, cube array.
    let raw_kind = match dimension {
        2 => 2,
        3 => 3,
        4 => 2,
        5 => 3,
        6 => 4,
        7 => 8,
        8 => 7,
        9 => 5,
        10 => 6,
        _ => t.kind,
    };
    let kind = if t.kind == 7 { 7 } else { raw_kind };
    // The view's mips and slices: SRVs (most detailed mip, mip count, then
    // first slice and count for arrays) from word 4; UAVs (one mip, then
    // first slice and count) from word 2.
    let (level, levels, slice, slices) = if unordered {
        let w = &d[2..];
        match dimension {
            3 | 5 => (w[0], 1, w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
            _ => (w[0], 1, 0, 1),
        }
    } else {
        let w = &d[4..];
        let levels = |first: u32, n: u32| all(n, t.mips.saturating_sub(first)).min(t.mips.saturating_sub(first)).max(1);
        match dimension {
            3 | 5 => (w[0], levels(w[0], w[1]), w[2], all(w[3], t.depth_or_layers.saturating_sub(w[2]))),
            7 => (0, 1, w[0], all(w[1], t.depth_or_layers.saturating_sub(w[0]))),
            6 => (0, 1, 0, 1),
            10 => (w[0], levels(w[0], w[1]), w[2], all(w[3].saturating_mul(6), t.depth_or_layers.saturating_sub(w[2]))),
            9 => (w[0], levels(w[0], w[1]), 0, 6.min(t.depth_or_layers)),
            _ => (w[0], levels(w[0], w[1]), 0, 1),
        }
    };
    // Clamp level/levels and slice/slices to the texture's actual extents:
    // console/D3D12 descriptors frequently pass 15 / 4095 for "all remaining".
    let level = level.min(t.mips.saturating_sub(1));
    let levels = levels.min(t.mips.saturating_sub(level)).max(1);
    crate::metal::texture::note_viewed_mip(&t, level);
    let max_slices = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
    let slice = if t.kind == 7 { 0 } else { slice.min(max_slices.saturating_sub(1)) };
    let avail = max_slices.saturating_sub(slice).max(1);
    let mut slices = if t.kind == 7 || matches!(kind, 0 | 2 | 4) { 1 } else { slices.min(avail).max(1) };
    if kind == 5 {
        if avail < 6 {
            return None;
        }
        slices = 6;
    } else if kind == 6 {
        if avail < 6 {
            return None;
        }
        slices = (slices / 6).max(1) * 6;
    }
    let requested = if dxgi == 0 { format::mtl::INVALID } else { format::pixel(crate::resource::pc_format(dxgi)) };
    let srv_plane = if unordered {
        0
    } else {
        let w = &d[4..];
        match dimension {
            4 => w[2],
            5 => w[4],
            _ => 0,
        }
    };
    let format = if t.format == format::mtl::DEPTH32_FLOAT_STENCIL8
        && (requested == format::mtl::X32_STENCIL8 || (dxgi == 0 && srv_plane == 1))
    {
        format::mtl::X32_STENCIL8
    } else if dxgi == 0 {
        if rgb9e5_default(resource) { format::mtl::RGB9E5_FLOAT } else { t.format }
    } else if format::has_depth(t.format) || format::has_stencil(t.format) || requested == format::mtl::INVALID {
        t.format
    } else {
        requested
    };
    let swizzle = if unordered { 0 } else { srv_swizzle(format, d[2]) };
    let Some(view) = t.view((format, kind, level, levels, slice, slices, swizzle)) else {
        static VIEW_FAILS: AtomicU64 = AtomicU64::new(0);
        if VIEW_FAILS.fetch_add(1, Ordering::Relaxed) < 12 {
            tracing::warn!(
                t_fmt = t.format, t_kind = t.kind, t_mips = t.mips, t_layers = t.depth_or_layers,
                format, kind, level, levels, slice, slices, swizzle = format_args!("{swizzle:#x}"),
                unordered, ?d, "metal: texture_entry view failed"
            );
        }
        return None;
    };
    let min_lod_bits = if unordered {
        0u32
    } else {
        let w = &d[4..];
        let raw = match dimension {
            2 | 8 | 9 => w[2],
            4 => w[3],
            3 | 10 => w[4],
            5 => w[5],
            _ => 0,
        };
        let clamp = f32::from_bits(raw);
        if clamp.is_finite() && clamp > 0.0 {
            (clamp - level as f32).max(0.0).to_bits()
        } else {
            0
        }
    };
    Some(Entry { gpu: 0, view: view.resource_id, metadata: u64::from(min_lod_bits) })
}

/// A buffer view's entry: `len` bytes of title memory at `at`, as view
/// description `desc` (none: all of it) of a shader-resource or unordered
/// view says. Typed views are counted: made as raw ones for now.
fn buffer_view(at: u64, len: u64, desc: Option<&[u32; 10]>, unordered: bool, meta: &mut SlotMeta) -> Entry {
    let (offset, size) = desc.map_or((0, len), |d| buffer_range(d, unordered, len));
    // Shaders may reach it at computed addresses too (`crate::metal::pages`).
    pages::name_holding(at + offset, size);
    // A typed view (a format, neither raw nor structured): a texture buffer
    // in its format, starting where the view does.
    let typed = desc.filter(|d| {
        let words = if unordered { 2 } else { 4 };
        d[1] == 1 && d[0] != 0 && d[8] & 1 == 0 && d[words + 3] == 0
    });
    let place = crate::metal::memory::translate(at + offset, size);
    let entry = match place {
        Some(p) => {
            meta.wrap_id = p.wrap_id;
            Entry { gpu: p.gpu, view: 0, metadata: size.min(p.left as u64).min(u64::from(u32::MAX)) }
        }
        None => {
            if at + offset != 0 {
                meta.missed_va = at + offset;
            }
            Entry::default()
        }
    };
    // What the slot takes when its wrap goes: a stand-in, typed or not.
    let stand = stand_in(desc.map_or(0, |d| d[0])).unwrap_or(0);
    meta.null_view = stand;
    if let Some(d) = typed {
        match typed_view(place, at + offset, size, d[0], unordered, meta) {
            Ok(id) => return Entry { view: id, ..entry },
            // A typed access must find a texture buffer: id 0 faults the GPU
            // where D3D12's null view takes it. A stand-in of the format's
            // kind reads 0 and takes the writes.
            Err(why) => {
                if why == 3 && at + offset != 0 {
                    meta.missed_va = at + offset;
                }
                return Entry { view: stand, ..entry };
            }
        }
    }
    // A raw or structured view: the console keeps a format in every buffer
    // descriptor, and shaders may issue typed accesses through views described
    // as raw or structured. A stand-in texture buffer prevents a GPU fault.
    Entry { view: stand, ..entry }
}

/// The default float stand-in texture buffer resource id (0 if unavailable).
pub(crate) fn stand_in_default() -> u64 {
    stand_in(0).unwrap_or(0)
}

/// A texture buffer typed accesses may go through where a view has none of
/// its own, for DXGI format `dxgi`'s kind (float, unsigned or signed
/// integer): 64K texels of four 32-bit channels over zeros of ours, made
/// once per kind.
fn stand_in(dxgi: u32) -> Option<u64> {
    use crate::metal::format::mtl;
    static STAND_INS: [std::sync::OnceLock<Option<(crate::metal::pages::Ours, u64)>>; 3] =
        [const { std::sync::OnceLock::new() }; 3];
    let (kind, format) = match super::host::integer_format(crate::resource::pc_format(dxgi)) {
        Some(false) => (1, mtl::RGBA32_UINT),
        Some(true) => (2, mtl::RGBA32_SINT),
        None => (0, mtl::RGBA32_FLOAT),
    };
    STAND_INS[kind]
        .get_or_init(|| {
            const TEXELS: u64 = 1 << 16;
            let zeros = crate::metal::pages::Ours::new((TEXELS * 16) as usize)?;
            let v = crate::metal::metal()?.buffer_view(zeros.handle(), 0, TEXELS, format, 16)?;
            Some((zeros, v.resource_id))
        })
        .as_ref()
        .map(|(_, id)| *id)
}

/// Sharded by wrap instance id: typed buffer views keyed by `wrap_id` ->
/// `(buffer handle, offset in it, texels, Metal format) -> (view handle, resource id)`.
/// Keying by `wrap_id` makes [`wrap_gone`] O(1) instead of scanning the shard.
const TYPED_SHARDS: usize = 16;
type TypedKey = (Handle, u64, u64, u64);
type TypedMap = HashMap<u64, HashMap<TypedKey, (Handle, u64)>>;
static TYPED: [RwLock<Option<TypedMap>>; TYPED_SHARDS] = [const { RwLock::new(None) }; TYPED_SHARDS];

#[inline]
fn typed_shard(wrap_id: u64) -> &'static RwLock<Option<TypedMap>> {
    &TYPED[(wrap_id as usize) & (TYPED_SHARDS - 1)]
}

/// Shadow typed SRV buffers for formats Metal lacks natively (`RGB32` `dxgi=6/7/8`,
/// widened 12->16 B/element to `RGBA32`) and for unaligned (`offset % 16 != 0`)
/// typed SRVs. Keyed by `wrap_id` so [`wrap_gone`] releases them in O(1).
struct ShadowTyped {
    view_handle: Handle,
    buf_handle: Handle,
    resource_id: u64,
}

type ShadowKey = (u64, u64, u32);
type ShadowMap = HashMap<u64, HashMap<ShadowKey, ShadowTyped>>;
static SHADOW_TYPED: RwLock<Option<ShadowMap>> = RwLock::new(None);
static SHADOW_TYPED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Copies (or widens 12->16 B/element when `widen_w` is `Some`) `src_bytes`
/// from title memory `address` into shared Metal buffer memory `dst_cpu`.
fn fill_shadow_typed(address: u64, src_bytes: usize, dst_cpu: usize, widen_w: Option<u32>, tmp: &mut Vec<u8>) -> bool {
    tmp.resize(src_bytes, 0);
    if !crate::host::read_into(address as *const u8, &mut tmp[..src_bytes]) {
        return false;
    }
    if let Some(w) = widen_w {
        let count = src_bytes / 12;
        // SAFETY: `dst_cpu` is a live Metal shared buffer of at least `count * 16` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_cpu as *mut u32, count * 4) };
        for i in 0..count {
            let s = i * 12;
            dst[i * 4] = u32::from_le_bytes(tmp[s..s + 4].try_into().unwrap());
            dst[i * 4 + 1] = u32::from_le_bytes(tmp[s + 4..s + 8].try_into().unwrap());
            dst[i * 4 + 2] = u32::from_le_bytes(tmp[s + 8..s + 12].try_into().unwrap());
            dst[i * 4 + 3] = w;
        }
    } else {
        // SAFETY: `dst_cpu` is a live Metal shared buffer of at least `src_bytes` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_cpu as *mut u8, src_bytes) };
        dst.copy_from_slice(&tmp[..src_bytes]);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn shadow_typed_view(
    wrap_id: u64,
    address: u64,
    src_bytes: u64,
    dxgi: u32,
    mtl_format: u64,
    texels: u64,
    dst_elem_bytes: u64,
    widen_w: Option<u32>,
) -> Result<u64, usize> {
    const MAX_SHADOW_BYTES: u64 = 16 << 20;
    let dst_bytes = texels.checked_mul(dst_elem_bytes).ok_or(0usize)?;
    if src_bytes == 0 || dst_bytes == 0 || dst_bytes > MAX_SHADOW_BYTES {
        return Err(0);
    }
    let key = (address, src_bytes, dxgi);
    if let Some(id) = SHADOW_TYPED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&wrap_id))
        .and_then(|w| w.get(&key))
        .map(|s| s.resource_id)
    {
        return Ok(id);
    }
    let m = crate::metal::metal().ok_or(4usize)?;
    // 64 KiB multiple so `make_buffer` suballocates from `buf_heaps` with no residency churn.
    let alloc_len = (dst_bytes as usize).next_multiple_of(65536);
    let buf = m.new_buffer(alloc_len).ok_or(4usize)?;
    let mut tmp = Vec::new();
    let _ = fill_shadow_typed(address, src_bytes as usize, buf.cpu, widen_w, &mut tmp);
    let Some(v) = m.buffer_view(buf.handle, 0, texels, mtl_format, dst_elem_bytes) else {
        crate::metal::memory::bury(buf.handle);
        return Err(4);
    };
    let mut guard = SHADOW_TYPED.write().unwrap_or_else(|e| e.into_inner());
    let entry = guard.get_or_insert_with(HashMap::default).entry(wrap_id).or_default();
    if let Some(existing) = entry.get(&key) {
        crate::metal::memory::bury_view(v.handle);
        crate::metal::memory::bury(buf.handle);
        return Ok(existing.resource_id);
    }
    let id = v.resource_id;
    entry.insert(
        key,
        ShadowTyped {
            view_handle: v.handle,
            buf_handle: buf.handle,
            resource_id: id,
        },
    );
    SHADOW_TYPED_COUNT.fetch_add(1, Ordering::Relaxed);
    Ok(id)
}

/// A texture buffer for a typed view of `size` bytes of title memory at
/// `address` in DXGI format `dxgi`: its resource id. Widens `RGB32` SRVs
/// (`dxgi=6/7/8`) to `RGBA32`, clamps to the available contiguous wrap prefix,
/// and shadows unaligned (`offset % 16 != 0`) typed SRVs so shaders read real
/// data instead of zeros.
fn typed_view(
    place: Option<crate::metal::memory::Place>,
    address: u64,
    size: u64,
    dxgi: u32,
    unordered: bool,
    meta: &mut SlotMeta,
) -> Result<u64, usize> {
    use crate::metal::format;
    let pc = crate::resource::pc_format(dxgi);
    let (bytes, block) = crate::resource::element(dxgi).ok_or(0usize)?;
    if bytes == 0 || size < bytes {
        return Err(0);
    }
    if block != 1 {
        return Err(1);
    }
    let Some(place) = place else {
        if address >= 0x10000 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                tracing::warn!(address = format_args!("{address:#x}"), size, dxgi, "metal: a typed view outside any wrap");
            }
        }
        return Err(3);
    };
    let avail = place.left as u64;
    if avail < size {
        // Re-mirror this slot if tail pages arrive later, while reading the valid prefix now.
        if address != 0 {
            meta.missed_va = address.saturating_add(avail);
        }
        if avail < bytes {
            return Err(3);
        }
    }
    let effective = size.min(avail);
    // 3-channel 32-bit typed SRVs (`R32G32B32_FLOAT/UINT/SINT`, dxgi=6/7/8):
    // Metal has no 96-bit texture buffer format, so widen to RGBA32 (matching D3D12).
    if matches!(pc, 6..=8) {
        if unordered {
            return Err(0);
        }
        let (mtl_fmt, w) = match pc {
            6 => (format::mtl::RGBA32_FLOAT, 1.0f32.to_bits()),
            7 => (format::mtl::RGBA32_UINT, 1u32),
            _ => (format::mtl::RGBA32_SINT, 1u32),
        };
        let texels = effective / 12;
        return shadow_typed_view(place.wrap_id, address, texels * 12, dxgi, mtl_fmt, texels, 16, Some(w));
    }
    let format = format::pixel(pc);
    if format == format::mtl::INVALID {
        return Err(0);
    }
    let width = effective / bytes;
    if place.offset % 16 != 0 {
        if unordered {
            return Err(2);
        }
        return shadow_typed_view(place.wrap_id, address, width * bytes, dxgi, format, width, bytes, None);
    }
    let key = (place.handle, place.offset, width, format);
    let shard = typed_shard(place.wrap_id);
    if let Some(&(_, id)) = shard
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&place.wrap_id))
        .and_then(|w| w.get(&key))
    {
        return Ok(id);
    }
    let mut typed = shard.write().unwrap_or_else(|e| e.into_inner());
    let by_wrap = typed.get_or_insert_with(HashMap::default).entry(place.wrap_id).or_default();
    if let Some(&(_, id)) = by_wrap.get(&key) {
        return Ok(id);
    }
    let v = crate::metal::metal().and_then(|m| m.buffer_view(place.handle, place.offset, width, format, bytes)).ok_or(4usize)?;
    by_wrap.insert(key, (v.handle, v.resource_id));
    Ok(v.resource_id)
}

/// Wrap instance `wrap_id` is released (`crate::metal::memory`): the slots
/// made from it are made null, and its typed views are removed in O(1) and
/// returned to be buried once in-flight GPU work finishes.
pub(crate) fn wrap_gone(wrap_id: u64) -> Vec<Handle> {
    forget_uses(wrap_id);
    let mut views = Vec::new();
    if let Some(removed) = typed_shard(wrap_id)
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|m| m.remove(&wrap_id))
    {
        views.extend(removed.into_values().map(|(view, _)| view));
    }
    if SHADOW_TYPED_COUNT.load(Ordering::Relaxed) != 0
        && let Some(removed) = SHADOW_TYPED
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|m| m.remove(&wrap_id))
    {
        SHADOW_TYPED_COUNT.fetch_sub(removed.len(), Ordering::Relaxed);
        for s in removed.into_values() {
            views.push(s.view_handle);
            views.push(s.buf_handle);
        }
    }
    views
}

/// A buffer entry for `size` bytes of title memory at `address`: its GPU
/// address and size, or null where no wrap holds it.
fn buffer(address: u64, size: u64, meta: &mut SlotMeta) -> Entry {
    let view = stand_in(0).unwrap_or(0);
    match crate::metal::memory::translate(address, size) {
        Some(p) => {
            meta.wrap_id = p.wrap_id;
            meta.null_view = view;
            Entry { gpu: p.gpu, view, metadata: size.min(p.left as u64).min(u64::from(u32::MAX)) }
        }
        None => {
            if address != 0 {
                meta.missed_va = address;
            }
            Entry { gpu: 0, view, metadata: 0 }
        }
    }
}

/// Sampler states by D3D12 description.
type SamplerStates = HashMap<[u32; 13], (Handle, u64)>;

/// Metal sampler states by D3D12 description, made once each. From macbox 68188b2a: read
/// shared (the title has a few dozen descriptions and writes sampler slots for every
/// material: the threads making them took turns at one lock to find a state made long ago).
static SAMPLERS: RwLock<Option<SamplerStates>> = RwLock::new(None);

/// A sampler entry for a D3D12 sampler description (as 13 words: filter,
/// address U V W, LOD bias, anisotropy, compare, border RGBA, LOD min and
/// max): the Metal sampler's id, and its LOD bias in the metadata.
fn sampler_entry(words: [u32; 13]) -> Entry {
    let made = SAMPLERS.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&words)).map(|&(_, id)| id);
    if let Some(id) = made {
        return Entry { gpu: id, view: 0, metadata: u64::from(words[4]) };
    }
    // Not made yet: looked for again under the lock taken alone (another thread may have
    // made it since), then made.
    let mut map = SAMPLERS.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::default);
    let id = match map.get(&words) {
        Some(&(_, id)) => id,
        None => {
            let Some(m) = crate::metal::metal() else { return Entry::default() };
            let Some(s) = m.sampler(sampler_args(&words)) else { return Entry::default() };
            map.insert(words, (s.handle, s.resource_id));
            s.resource_id
        }
    };
    Entry { gpu: id, view: 0, metadata: u64::from(words[4]) }
}

/// The table Apple's converter adds after a root signature's parameters
/// when it has static samplers (its reflection: a `Table` of slot and space
/// −1 at the end of the top-level argument buffer): a sampler entry per
/// static sampler, in the root signature's order, as heap entries are. The
/// shaders read it for the samplers they do not make constant; without it
/// they read a pointer from past the arguments (shader validation: a load
/// at offset 32 of a 32-byte argument buffer). Tables are shared by every
/// pipeline with the same samplers; their GPU address.
pub(crate) fn static_sampler_table(samplers: &[gdkrt_shader::emit::root::RootSampler]) -> Option<u64> {
    if samplers.is_empty() {
        return None;
    }
    // D3D12_SAMPLER_DESC words: the filter the host takes, address modes,
    // LOD bias, anisotropy, comparison, border colour, LOD range.
    let words: Vec<[u32; 13]> = samplers
        .iter()
        .map(|r| {
            let s = &r.sampler;
            // D3D12_STATIC_BORDER_COLOR: transparent black, opaque black,
            // opaque white (and their integer forms).
            let border = match s.border {
                1 | 3 => [0.0, 0.0, 0.0, 1.0],
                2 | 4 => [1.0, 1.0, 1.0, 1.0],
                _ => [0.0f32; 4],
            };
            [
                r.filter,
                s.address[0],
                s.address[1],
                s.address[2],
                s.mip_lod_bias.to_bits(),
                s.max_anisotropy,
                s.comparison,
                border[0].to_bits(),
                border[1].to_bits(),
                border[2].to_bits(),
                border[3].to_bits(),
                s.min_lod.to_bits(),
                s.max_lod.to_bits(),
            ]
        })
        .collect();
    struct Tables {
        made: HashMap<Vec<[u32; 13]>, u64>,
        blocks: Vec<pages::Ours>,
        used: usize,
    }
    static TABLES: Mutex<Option<Tables>> = Mutex::new(None);
    const BLOCK: usize = 1 << 20;
    let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let t = tables.get_or_insert_with(|| Tables { made: HashMap::default(), blocks: Vec::new(), used: BLOCK });
    if let Some(&gpu) = t.made.get(&words) {
        return Some(gpu);
    }
    let bytes = words.len() * size_of::<Entry>();
    if bytes > BLOCK {
        return None;
    }
    if t.used + bytes > BLOCK {
        t.blocks.push(pages::Ours::new(BLOCK)?);
        t.used = 0;
    }
    let block = t.blocks.last()?;
    for (i, w) in words.iter().enumerate() {
        let e = sampler_entry(*w);
        // SAFETY: inside the block: `used + bytes` fits.
        unsafe { block.at.add(t.used).cast::<Entry>().add(i).write(e) };
    }
    let gpu = block.gpu + t.used as u64;
    t.used += bytes;
    t.made.insert(words, gpu);
    Some(gpu)
}

/// A D3D12 sampler description as Metal's.
fn sampler_args(w: &[u32; 13]) -> SamplerArgs {
    let filter = w[0];
    let linear = |bit: u32| u64::from(filter >> bit & 1);
    let anisotropic = filter & 0x40 != 0;
    let comparison = filter & 0x180 == 0x80;
    // D3D12 address modes (wrap 1, mirror 2, clamp 3, border 4, mirror
    // once 5) as Metal's.
    let address = |m: u32| match m {
        1 => 2,
        2 => 3,
        4 => 5,
        5 => 1,
        _ => 0,
    };
    // Metal's border colours: transparent black 0, opaque black 1, opaque
    // white 2. Depth/shadow samplers often specify (1, 0, 0, 0) for far-plane
    // white in R; map both (1, 1, 1, 1) and (1, 0, 0, 0) to opaque white.
    let (r, g, b, a) = (f32::from_bits(w[7]), f32::from_bits(w[8]), f32::from_bits(w[9]), f32::from_bits(w[10]));
    let border = if r >= 0.5 && (a >= 0.5 || (g < 0.5 && b < 0.5)) {
        2
    } else if a >= 0.5 {
        1
    } else {
        0
    };
    let lod_min_f = f32::from_bits(w[11]);
    let lod_min = if lod_min_f.is_finite() { lod_min_f.max(0.0) } else { 0.0 };
    let lod_max_f = f32::from_bits(w[12]);
    let lod_max = if lod_max_f.is_finite() { lod_max_f.max(lod_min) } else { f32::MAX };
    SamplerArgs {
        min: if anisotropic { 1 } else { linear(4) },
        mag: if anisotropic { 1 } else { linear(2) },
        // Metal: not mipmapped 0, nearest 1, linear 2.
        mip: 1 + linear(0),
        u: address(w[1]),
        v: address(w[2]),
        w: address(w[3]),
        compare: if comparison { crate::pipeline::metal::compare(windows::Win32::Graphics::Direct3D12::D3D12_COMPARISON_FUNC(w[6] as i32)) } else { 0 },
        anisotropy: if anisotropic { u64::from(w[5].clamp(1, 16)) } else { 1 },
        lod_min: u64::from(lod_min.to_bits()),
        lod_max: u64::from(lod_max.to_bits()),
        border,
        normalized: 1,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(gdkrt_dxc_metal)]
    const TYPED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-typed.dxil"));

    /// Typed buffer views as texture buffers (`typed_view`): typed-test.hlsl
    /// reads 16 RGBA8 unorm texels through a typed SRV made from a view
    /// description and writes 3i + 1 through an R32 uint typed UAV, every
    /// value checked.
    #[cfg(gdkrt_dxc_metal)]
    #[test]
    fn typed_buffer_views_read_and_write_in_their_format() {
        use gdkrt_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "typed_buffer_views_read_and_write_in_their_format";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(TYPED, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, uav, out, heap) = (alloc(), alloc(), alloc(), alloc());
        for at in [data, uav, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            // Title buffers, so naming them leaves no window over memory
            // other tests take after (`pages::name_holding`).
            pages::name_buffer(at, 1 << 16);
        }
        // Texel k (from element 4, so 16 bytes in): bytes (k, 2k, 3k, 255).
        for k in 0..64u64 {
            // SAFETY: inside `data`.
            unsafe { ((data + (4 + k) * 4) as *mut [u8; 4]).write([k as u8, 2 * k as u8, 3 * k as u8, 255]) };
        }
        // An RGBA8_UNORM SRV of 64 elements from element 4; an R32_UINT UAV of 64.
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[4], srv[6]) = (28, 1, 4, 64);
        let mut uav_desc = [0u32; 10];
        (uav_desc[0], uav_desc[1], uav_desc[4]) = (42, 1, 64);
        let entries = [
            Entry::default(),
            buffer_view(data, 1 << 16, Some(&srv), false, &mut SlotMeta::default()),
            buffer_view(uav, 1 << 16, Some(&uav_desc), true, &mut SlotMeta::default()),
            buffer(out, 1 << 16, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "texture buffers made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0);
        // SAFETY: the outputs' first words; the GPU is done.
        let (floats, words) = unsafe { (std::slice::from_raw_parts(out as *const f32, 64), std::slice::from_raw_parts(uav as *const u32, 16)) };
        for k in 0..16 {
            let want = [k as f32 / 255.0, 2.0 * k as f32 / 255.0, 3.0 * k as f32 / 255.0, 1.0];
            for (j, w) in want.iter().enumerate() {
                assert!((floats[k * 4 + j] - w).abs() < 1e-3, "texel {k} channel {j}: {} for {w}", floats[k * 4 + j]);
            }
            assert_eq!(words[k], 3 * k as u32 + 1, "element {k} written in its format");
        }
        for at in [data, uav, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, uav, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_placed_buffer_view_is_the_range_of_its_memory() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED a_placed_buffer_view_is_the_range_of_its_memory: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        // A buffer of 64 KiB; a raw SRV of 0x20 elements from element 0x10.
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 1 << 16;
        let mut desc = [0u32; 16];
        desc[0] = 39;
        desc[1] = 1;
        desc[4] = 0x10;
        desc[6] = 0x20;
        desc[8] = 1;
        desc[10] = at as u32;
        desc[11] = (at >> 32) as u32;
        let e = entry(&View::Placed(false, resource, desc), false, &mut SlotMeta::default());
        let base = crate::metal::memory::translate(at, 1).expect("wrapped").gpu;
        assert_eq!((e.gpu, e.metadata), (base + 0x40, 0x80));
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[cfg(gdkrt_dxc_metal)]
    const BOUNDS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-bounds.dxil"));

    /// D3D12 reads 0 past a view's end and drops writes there, and titles
    /// count on it; through Metal, where the entry's length is all that
    /// bounds a raw view, such accesses must not fault the GPU either:
    /// bounds-test.hlsl, reading and writing 16 MiB past 256-byte views.
    #[cfg(gdkrt_dxc_metal)]
    #[test]
    fn accesses_past_a_views_end_read_zero_and_do_not_fault() {
        use gdkrt_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "accesses_past_a_views_end_read_zero_and_do_not_fault";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(BOUNDS, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, out, heap) = (alloc(), alloc(), alloc());
        for at in [data, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            // As title buffers (see the typed test).
            pages::name_buffer(at, 1 << 16);
        }
        // SAFETY: inside `data`.
        unsafe { std::slice::from_raw_parts_mut(data as *mut u32, 1 << 14) }.fill(0x1234_5678);
        // An R32_UINT typed SRV of 64 elements.
        let mut typed = [0u32; 10];
        (typed[0], typed[1], typed[6]) = (42, 1, 64);
        let entries = [
            Entry::default(),
            buffer(data, 256, &mut SlotMeta::default()),
            buffer_view(data, 256, Some(&typed), false, &mut SlotMeta::default()),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[2].view != 0, "a texture buffer: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let past = 16u32 << 20;
        let arguments: Vec<u8> = [1u32, 2, 3, past].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        let errors = m.errors();
        // SAFETY: the output's first words; the GPU is done.
        let got = unsafe { std::slice::from_raw_parts(out as *const u32, 32) }.to_vec();
        for at in [data, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert_eq!(errors, 0, "an access past a view's end faulted the GPU");
        assert!(got.iter().all(|&w| w == 0), "reads past the end give 0: {got:x?}");
    }

    #[test]
    fn null_views_name_a_texture_of_their_type_and_kind() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED null_views_name_a_texture_of_their_type_and_kind: no Metal bridge");
            return;
        }
        // A null 2D R32_UINT SRV, a 3D RGBA16F one, a cube, a 2D array UAV.
        let srv = |dxgi: u32, dimension: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1]) = (dxgi, dimension);
            d
        };
        let views = [srv(42, 4), srv(10, 8), srv(28, 9), srv(28, 5)];
        assert_eq!(null_view(Some(&srv(42, 2)), false).view, null_view(Some(&srv(42, 4)), false).view, "a null 1D view is a 2D one");
        let ids: Vec<u64> = views.iter().map(|d| null_view(Some(d), false).view).collect();
        assert!(ids.iter().all(|&id| id != 0), "every null view names a texture: {ids:x?}");
        let mut distinct = ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), ids.len(), "one per type and kind");
        assert_eq!(null_view(Some(&srv(42, 4)), true).view, ids[0], "made once");
        // A null typed buffer view: no range, a texture buffer.
        let b = null_view(Some(&srv(42, 1)), false);
        assert_eq!((b.gpu, b.metadata), (0, 0));
        assert_ne!(b.view, 0);
    }

    #[cfg(gdkrt_dxc_metal)]
    const OOB_WRITE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-oob-write.dxil"));

    /// D3D12 drops writes past a view's end; through Metal they must not
    /// fault or hang the GPU either: oob-write-test.hlsl stores 64K
    /// elements past a typed buffer view of 64 and a null 3D texture.
    #[cfg(gdkrt_dxc_metal)]
    #[test]
    fn writes_past_a_views_end_do_not_fault() {
        use gdkrt_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "writes_past_a_views_end_do_not_fault";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(OOB_WRITE, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, out, heap) = (alloc(), alloc(), alloc());
        for at in [data, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            pages::name_buffer(at, 1 << 16);
        }
        // An R32_UINT typed UAV of 64 elements; a null 3D UAV.
        let mut typed = [0u32; 10];
        (typed[0], typed[1], typed[4]) = (42, 1, 64);
        let mut volume = [0u32; 10];
        (volume[0], volume[1]) = (2, 8);
        let entries = [
            Entry::default(),
            buffer_view(data, 256, Some(&typed), true, &mut SlotMeta::default()),
            null_view(Some(&volume), true),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "views made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 1 << 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        let finished = m.wait(serial, std::time::Duration::from_secs(10)) >= serial;
        let errors = m.errors();
        // SAFETY: the output's first words, once the GPU is done.
        let done = unsafe { std::slice::from_raw_parts(out as *const u32, 16) }.to_vec();
        for at in [data, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(finished, "the GPU did not finish");
        assert_eq!(errors, 0, "writes past a view's end faulted the GPU");
        assert!(done.iter().all(|&w| w == 1), "the shader ran to its end: {done:?}");
    }

    #[cfg(gdkrt_dxc_metal)]
    const KIND: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-kind.dxil"));

    /// The title's shaders read integer-format typed views as floats (a
    /// typed multiply over R16G16B16A16_UINT views hung the GPU in the
    /// world): kind-test.hlsl must run to its end through Metal.
    #[cfg(gdkrt_dxc_metal)]
    #[test]
    fn typed_views_read_in_another_kind_do_not_hang() {
        use gdkrt_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "typed_views_read_in_another_kind_do_not_hang";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(KIND, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (a, b, out, heap) = (alloc(), alloc(), alloc(), alloc());
        for at in [a, b, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            pages::name_buffer(at, 1 << 16);
        }
        // R16G16B16A16_UINT UAVs of 64 elements.
        let mut d = [0u32; 10];
        (d[0], d[1], d[4]) = (12, 1, 64);
        let entries = [
            Entry::default(),
            buffer_view(a, 512, Some(&d), true, &mut SlotMeta::default()),
            buffer_view(b, 512, Some(&d), true, &mut SlotMeta::default()),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "views made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        let finished = m.wait(serial, std::time::Duration::from_secs(10)) >= serial;
        let errors = m.errors();
        // SAFETY: the output's first words, once the GPU is done.
        let done = unsafe { std::slice::from_raw_parts(out as *const u32, 16) }.to_vec();
        for at in [a, b, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [a, b, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(finished, "the GPU did not finish");
        assert_eq!(errors, 0, "a typed view read in another kind faulted the GPU");
        assert!(done.iter().all(|&w| w == 1), "the shader ran to its end: {done:?}");
    }

    #[test]
    fn slots_made_from_a_wrap_are_null_once_it_goes() {
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED slots_made_from_a_wrap_are_null_once_it_goes: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let mut meta = SlotMeta::default();
        let e = buffer(at + 256, 4096, &mut meta);
        assert_ne!(e.gpu, 0, "a buffer entry");
        assert_ne!(meta.wrap_id, 0, "the wrap it came from");
        // SAFETY: inside the entries.
        unsafe { h.entries.add(3).write(e) };
        h.keys[3].store(77, Ordering::Release);
        h.slot_nulls[3].store(5, Ordering::Relaxed);
        h.slot_wraps[3].store(meta.wrap_id, Ordering::Relaxed);
        h.note_use_chunk(meta.wrap_id, 3 >> WRAP_CHUNK_SHIFT);
        let before = forgotten();
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: inside the entries.
        let after = unsafe { h.entries.add(3).read() };
        assert_eq!((after.gpu, after.view, after.metadata), (0, 5, 0), "the slot is null, with its stand-in");
        assert_eq!(h.keys[3].load(Ordering::Acquire), FORGOTTEN_KEY, "marked forgotten and made again when next named");
        assert!(forgotten() > before);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn slots_noted_before_moving_a_twin_are_still_forgotten_when_its_wrap_goes() {
        // Simulates `Heap::metal()` calling `scan()` on a freshly created twin
        // before moving it into a `OnceLock`.
        if crate::metal::metal().is_none() {
            println!("SKIPPED slots_noted_before_moving_a_twin_are_still_forgotten_when_its_wrap_goes: no Metal bridge");
            return;
        }
        let cell: std::sync::OnceLock<Arc<MetalHeap>> = std::sync::OnceLock::new();
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let placed = cell.get_or_init(|| {
            let Some(h) = MetalHeap::new(false, 8) else {
                panic!("Metal bridge required");
            };
            let mut meta = SlotMeta::default();
            let e = buffer(at + 128, 1024, &mut meta);
            assert_ne!(e.gpu, 0);
            assert_ne!(meta.wrap_id, 0);
            // SAFETY: inside the entries.
            unsafe { h.entries.add(2).write(e) };
            h.keys[2].store(99, Ordering::Release);
            h.slot_nulls[2].store(7, Ordering::Relaxed);
            h.slot_wraps[2].store(meta.wrap_id, Ordering::Relaxed);
            h.note_use_chunk(meta.wrap_id, 2 >> WRAP_CHUNK_SHIFT);
            h
        });
        // SAFETY: slot 2 of the heap's 8 entries, written above.
        let before = unsafe { placed.entries.add(2).read() };
        assert_ne!(before.gpu, 0, "live entry found before unwrap");
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: as above; the heap is still alive.
        let after = unsafe { placed.entries.add(2).read() };
        assert_eq!((after.gpu, after.view, after.metadata), (0, 7, 0), "slot forgotten after moving twin");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn unwritten_slots_name_a_null_texture_or_sampler_not_id_0() {
        let Some(views) = MetalHeap::new(false, 16) else {
            println!("SKIPPED unwritten_slots_name_a_null_texture_or_sampler_not_id_0: no Metal bridge");
            return;
        };
        let samplers = MetalHeap::new(true, 16).expect("a sampler heap twin");
        // A title slot never written, and an index past the title's slots.
        for i in [3usize, 100_000] {
            // SAFETY: inside the entries.
            let (v, s) = unsafe { (views.entries.add(i).read(), samplers.entries.add(i.min(1000)).read()) };
            assert_ne!(v.view, 0, "view slot {i}: a null texture");
            assert_ne!(s.gpu, 0, "sampler slot {i}: a sampler");
        }
    }

    #[test]
    fn a_view_heap_twin_covers_every_index_shaders_may_take() {
        use gdkrt_shader::emit::{HEAP_SAMPLERS, HEAP_VIEWS, NULL_BUFFER_VIEW};
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED a_view_heap_twin_covers_every_index_shaders_may_take: no Metal bridge");
            return;
        };
        assert!(h.bytes >= HEAP_VIEWS as usize * size_of::<Entry>(), "{} bytes", h.bytes);
        let strides = h.strides.as_ref().expect("the view-stride table");
        // SAFETY: inside the table, a dword per entry.
        let stride = |i: usize| unsafe { strides.at.cast::<u32>().add(i).read() };
        assert_eq!(stride(0), 0, "an empty title slot");
        assert_eq!(stride(8), 4, "the first pair: a raw view");
        assert_eq!(stride(NULL_BUFFER_VIEW as usize), 0);
        for i in [NULL_BUFFER_VIEW - 1, NULL_BUFFER_VIEW] {
            // SAFETY: inside the entries.
            let e = unsafe { h.entries.add(i as usize).read() };
            assert_eq!((e.gpu, e.metadata), (0, 0), "the null raw views");
            assert_ne!(e.view, 0, "a stand-in texture buffer for typed accesses");
        }
        let samplers = MetalHeap::new(true, 4).expect("a sampler heap twin");
        assert!(samplers.bytes >= HEAP_SAMPLERS as usize * size_of::<Entry>());
    }

    /// `METAL_HEAP_STRIPES`: off unless asked for, `chunks` for the first form, and
    /// the written pages' ranges and threshold that go with each.
    #[test]
    fn heap_sync_shares_are_as_before_unless_asked_for() {
        for off in [None, Some(""), Some("0"), Some(" off ")] {
            assert_eq!(sync_shares_of(off), SyncShares::Runs, "{off:?}");
        }
        assert_eq!(sync_shares_of(Some("chunks")), SyncShares::Chunks);
        assert_eq!(sync_shares_of(Some("1")), SyncShares::Stripes);
        assert_eq!(SyncShares::Runs.written(), (2048, 8192), "as before");
        assert_eq!(SyncShares::Chunks.written(), (512, 2048));
        assert_eq!(SyncShares::Stripes.written(), (512, 2048));
    }

    /// The changed slots go to the workers in shares that hold every slot once, in order,
    /// and no stripe of 256 slots is in two shares.
    #[test]
    fn changed_slots_are_shared_out_by_stripes() {
        let slots = |from: u32, to: u32| (from..to).map(|i| (i, u64::from(i) * 32)).collect::<Vec<_>>();
        // 1,000 slots in a row for four workers: cut near every 250th, at the stripe's end.
        let changed = slots(0, 1000);
        let shares = stripe_shares(&changed, 4);
        let ends: Vec<u32> = shares.iter().map(|s| s.last().unwrap().0).collect();
        assert_eq!(ends, [255, 511, 767, 999]);
        assert_eq!(shares.concat(), changed, "every slot once, in order");
        // One stripe only: one share, whatever its length.
        let changed = slots(256, 512);
        assert_eq!(stripe_shares(&changed, 6).len(), 1);
        // Few slots in many stripes: shares of 64 slots or more.
        let changed: Vec<(u32, u64)> = (0..300u32).map(|i| (i * 256, 0)).collect();
        let shares = stripe_shares(&changed, 6);
        assert!(shares.iter().rev().skip(1).all(|s| s.len() >= 64));
        assert_eq!(shares.concat(), changed);
        for pair in shares.windows(2) {
            assert_ne!(pair[0].last().unwrap().0 >> 8, pair[1][0].0 >> 8, "a stripe in two shares");
        }
        assert!(stripe_shares(&[], 6).is_empty());
    }

    /// From macbox 68188b2a (`METAL_HEAP_INLINE`; its
    /// `placed_buf_meta_matches_full_view_resolution`): what a shape keeps for its untyped
    /// placed buffer views (a raw SRV, a structured SRV, a structured UAV) gives, at any
    /// address, the range, the address words and the stride the view itself gives the old
    /// way; a typed buffer and a texture keep nothing (they are made the old way).
    #[test]
    fn a_placed_buffer_shape_makes_what_its_view_makes() {
        let mut resource = [0u32; 14];
        resource[0] = 1; // a buffer
        resource[4] = 65536; // its width, low dword
        let cases: &[(bool, [u32; 10], bool)] = &[
            (false, [39, 1, 0x1688, 0, 16, 0, 64, 0, 1, 0], true), // raw SRV
            (false, [0, 1, 0x1688, 0, 4, 0, 32, 48, 0, 0], true),  // structured SRV
            (true, [0, 1, 2, 0, 10, 48, 0, 0, 0, 0], true),        // structured UAV
            (false, [2, 1, 0x1688, 0, 4, 0, 100, 0, 0, 0], false), // typed SRV: the old way
        ];
        let records = crate::shader_cache::descriptor_as_data();
        for &(unordered, desc10, fast) in cases {
            let mut rest = [0u32; 14];
            rest[..10].copy_from_slice(&desc10);
            let meta = placed_buf_meta_from_shape((unordered, resource, rest));
            assert_eq!(meta.is_some(), fast, "{desc10:?}");
            let Some(meta) = meta else { continue };
            assert_eq!((meta.buf_offset, meta.buf_size), buffer_range(&desc10, unordered, 65536));
            for address in [0x1_2345_0000u64, 0x10_0000, 0xff_fffe_0000] {
                let mut desc16 = [0u32; 16];
                desc16[..10].copy_from_slice(&desc10);
                (desc16[10], desc16[11]) = (address as u32, (address >> 32) as u32);
                let view = View::Placed(unordered, resource, desc16);
                let made = placed_buffer(&meta, address);
                assert_eq!(made.words, super::super::host::address_words(Some(&view), records), "{desc10:?}");
                assert_eq!(made.stride, super::super::host::view_stride(&view) | super::super::host::view_kind(&view));
                assert_eq!((made.va, made.size), (address + meta.buf_offset, meta.buf_size));
                assert!(made.null_stand);
            }
        }
        let mut texture = resource;
        texture[0] = 3; // a 2D texture
        assert_eq!(placed_buf_meta_from_shape((false, texture, [0; 14])), None);
    }

    /// `METAL_HEAP_INLINE`: a constant buffer view's record gives the range its view
    /// has, no address words and the raw stride, as the view gives the old way.
    #[test]
    fn a_constant_record_makes_what_its_view_makes() {
        let (address, size) = (0x7ffd_a34f_0100u64, 4096u32);
        let view = View::Constant(address, size);
        let Some([i, generation]) = super::super::inline::words(&view, false) else {
            panic!("a constant view fits its record");
        };
        let made = inline_buffer(i, generation).expect("a constant record");
        assert_eq!((made.va, made.size, made.null_stand), (address, u64::from(size), false));
        let records = crate::shader_cache::descriptor_as_data();
        assert_eq!(made.words, super::super::host::address_words(Some(&view), records));
        assert_eq!(made.stride, super::super::host::view_stride(&view) | super::super::host::view_kind(&view));
        // A record of the view table is none of it.
        assert_eq!(inline_buffer(5, 1), None);
    }

    #[test]
    fn buffer_views_take_their_ranges_from_their_descriptions() {
        // A raw SRV: R32_TYPELESS, buffer, mapping, pad, first 16, 64 elements, stride 0, flags RAW.
        let raw = [39, 1, 0x1688, 0, 16, 0, 64, 0, 1, 0];
        assert_eq!(buffer_range(&raw, false, 4096), (64, 256));
        // A structured UAV: unknown format, buffer, first 2, 10 elements of 48 bytes.
        let structured = [0, 1, 2, 0, 10, 48, 0, 0, 0, 0];
        assert_eq!(buffer_range(&structured, true, 4096), (96, 480));
        // A typed SRV of RGBA32F: 16 bytes an element; clipped to the buffer.
        let typed = [2, 1, 0x1688, 0, 4, 0, 1000, 0, 0, 0];
        assert_eq!(buffer_range(&typed, false, 1024), (64, 960));
    }

    #[test]
    fn d3d12_samplers_become_metal_samplers() {
        // Linear everything, wrap, LOD 0..13.
        let s = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 13.0f32.to_bits()]);
        assert_eq!((s.min, s.mag, s.mip, s.u), (1, 1, 2, 2));
        // Point, clamp; comparison less-equal; opaque white border.
        let c = sampler_args(&[0x80, 3, 4, 3, 0, 1, 4, 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0]);
        assert_eq!((c.min, c.mag, c.mip, c.u, c.v, c.compare, c.border), (0, 0, 1, 0, 5, 3, 2));
        // Anisotropic.
        let a = sampler_args(&[0x55, 1, 1, 1, 0, 8, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!((a.min, a.mag, a.anisotropy), (1, 1, 8));
        // Negative MinLOD and inverted MaxLOD clamp to Metal's valid range.
        let clamped = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, (-10.0f32).to_bits(), (-5.0f32).to_bits()]);
        assert_eq!(f32::from_bits(clamped.lod_min as u32), 0.0);
        assert_eq!(f32::from_bits(clamped.lod_max as u32), 0.0);
        let inverted = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 4.0f32.to_bits(), 2.0f32.to_bits()]);
        assert_eq!(f32::from_bits(inverted.lod_min as u32), 4.0);
        assert_eq!(f32::from_bits(inverted.lod_max as u32), 4.0);
    }

    #[test]
    fn read_only_typed_buffer_views_succeed_on_metal() {
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED read_only_typed_buffer_views_succeed_on_metal: no Metal bridge");
            return;
        };
        let b = m.new_buffer(65536).expect("shared buffer");
        for (fmt, bpp) in [(crate::metal::format::mtl::RGBA8_UNORM_SRGB, 4u64), (crate::metal::format::mtl::RGB9E5_FLOAT, 4u64)] {
            let v = m.buffer_view(b.handle, 0, 16, fmt, bpp).expect("read-only typed buffer view");
            assert_ne!(v.resource_id, 0);
            m.release(v.handle);
        }
        m.release(b.handle);
    }
}
