//! mac: title memory as Metal buffers, with no copy (`GPU=metal`).
//!
//! Each committed range of GPU-visible title memory is wrapped once as a
//! shared, untracked Metal buffer over the same pages
//! (`newBufferWithBytesNoCopy`), and stays resident. Metal refuses a wrap
//! over pages that are not committed (Wine maps them with no access), so a
//! wrap covers one commit: the title's `XMemVirtualAlloc` commits, our own
//! allocations the GPU reads, and mapped physical-page views. A wrap goes
//! before its memory is released or unmapped.
//!
//! The GPU address of title address `va` is its wrap's GPU address plus its
//! offset there ([`translate`]); a range that runs past its wrap's end has
//! no single GPU address, and is counted ([`crossings`]). Shaders that read
//! memory at addresses they compute find its wrap through the page table
//! (`super::pages`), which wraps enter as they come and go.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use super::Handle;

/// One wrapped range.
#[derive(Debug)]
pub(crate) struct Wrap {
    pub(crate) len: usize,
    pub(crate) handle: Handle,
    /// Byte offset of this wrap's start within `handle` (0 for standalone
    /// wraps, non-zero for mapped views backed by a physical-section buffer).
    pub(crate) base_offset: usize,
    pub(crate) gpu: u64,
    /// Its id in the page tables (none: they had no room).
    pub(crate) id: Option<u32>,
    /// Unique wrap instance id (used by `descriptor::metal::USES` and `TYPED`
    /// so unmapping one mapped view of a shared section invalidates only that
    /// view's heap slots and typed views).
    pub(crate) wrap_id: u64,
    /// True if this wrap owns `handle` and must bury it on unwrap; false for
    /// views/virtual spans sharing a `PhysicalHeap` backing buffer.
    pub(crate) owned: bool,
    /// True once `translate` or `span` handed out this wrap to GPU work.
    pub(crate) touched: AtomicBool,
    /// Frame when this wrap or span was last returned to GPU work (for cold span eviction).
    pub(crate) last_used: AtomicU64,
}

/// Monotonic unique id for every wrap and span instance.
static NEXT_WRAP_ID: AtomicU64 = AtomicU64::new(1);

fn next_wrap_id() -> u64 {
    NEXT_WRAP_ID.fetch_add(1, Ordering::Relaxed)
}

/// Wraps by their start.
static WRAPS: RwLock<BTreeMap<usize, Wrap>> = RwLock::new(BTreeMap::new());
/// Ranges asked for that ran past their wrap, and lookups that found none.
static CROSSINGS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Bytes wrapped now, wraps Metal refused, and wrap-addition epoch (for
/// descriptor heaps to retry forgotten slots only after new memory arrives).
static WRAPPED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WRAP_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Incremented whenever any touched wrap or span is removed/replaced, or a new
/// wrap lands immediately adjacent to a touched wrap (so an existing segment's
/// resolved addresses or root-view spans could change).
static MOVE_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Incremented each time a new wrap is added.
pub(crate) fn wrap_epoch() -> u64 {
    WRAP_EPOCH.load(Ordering::Acquire)
}

/// mac: `METAL_WRAP_EPOCHS=1` (off by default; from macbox 60c3ac4c), read once:
/// what makes `queue::pump` resolve a recorded segment's title addresses again is said per
/// wrap and per address, not by the one count [`MOVE_EPOCH`].
///
/// Without the switch any touched wrap or span that goes, and any wrap that lands next to a
/// touched one, counts `MOVE_EPOCH` up, and every segment recorded before that has every
/// address it names looked up again when it is submitted, although the title maps and
/// unmaps streamed pages all the time and nearly never under a list it has recorded. With
/// the switch:
///
/// - A wrap or span that goes is noted by its instance id ([`note_removed_wraps`],
///   [`UNMAP_EPOCH`], the last [`RING`] of them in [`REMOVED_RING`]). A segment keeps the ids
///   of the wraps and spans its lookups found (`Pins::wrap_ids`) and is resolved again only
///   if one of those went since its first command, or more went since than the ring holds.
/// - A wrap that lands next to a touched one is noted by its address ([`note_grown_wrap`],
///   [`GROW_EPOCH`], [`GROW_RING`]). Only a root view whose memory ended at a gap below the
///   range it may span can gain from it ([`translate_root_view`]): a segment keeps those
///   ends (`Pins::short_root_ends`) and is resolved again only if a wrap landed at one of
///   them. (A range that ran past its wrap with no span is a miss, as before, and a segment
///   with a miss is always resolved again.)
/// - A list's own caches of lookups (`list::metal::Recording`) are emptied when anything
///   went, as before, and only the root views' when something grew.
///
/// The events are the ones that counted `MOVE_EPOCH`, and every span given up by
/// `METAL_SPAN_EVICT` besides (only those with a page-table pair counted).
///
/// Behind a switch: a segment not resolved again that should have been names a buffer that
/// is gone (kept alive by the segment's pins, so a wrong buffer, not a freed one) or a
/// page-table pair given to other memory.
fn wrap_epochs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_WRAP_EPOCHS");
        if on {
            tracing::info!(
                "METAL_WRAP_EPOCHS=1: a recorded segment's addresses are resolved again only when one of \
                 its own wraps went or one of its short root views can grow"
            );
        }
        on
    })
}

/// Counted up with each wrap or span noted as gone ([`note_removed_wraps`]): the number of
/// the newest entry of [`REMOVED_RING`]. With [`wrap_epochs`] only.
static UNMAP_EPOCH: AtomicU64 = AtomicU64::new(1);
/// Counted up with each wrap noted as landed next to a touched one ([`note_grown_wrap`]):
/// the number of the newest entry of [`GROW_RING`]. With [`wrap_epochs`] only.
static GROW_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Entries a [`Ring`] keeps, a power of two.
const RING: usize = 512;
const _: () = assert!(RING.is_power_of_two());

/// The last [`RING`] things noted, each with its number: entry `n` is at place `n % RING`
/// until entry `n + RING` is written over it.
struct Ring<T> {
    /// The number of the newest entry (1: none yet).
    epoch: u64,
    entries: [(u64, T); RING],
}

impl<T: Copy> Ring<T> {
    /// Notes `what`: its number.
    fn note(&mut self, what: T) -> u64 {
        self.epoch = self.epoch.wrapping_add(1);
        self.entries[self.epoch as usize & (RING - 1)] = (self.epoch, what);
        self.epoch
    }

    /// Whether anything noted after entry `since` is something `hit` says yes to; also
    /// true where an entry since then is no longer kept.
    fn any_since(&self, since: u64, hit: impl Fn(T) -> bool) -> bool {
        if self.epoch.saturating_sub(since) > RING as u64 {
            return true;
        }
        (since.saturating_add(1)..=self.epoch).any(|n| {
            let (of, what) = self.entries[n as usize & (RING - 1)];
            of != n || hit(what)
        })
    }
}

/// The instance ids of the wraps and spans that went ([`wrap_epochs`]).
static REMOVED_RING: RwLock<Ring<u64>> = RwLock::new(Ring { epoch: 1, entries: [(0, 0); RING] });
/// The addresses of the wraps that landed next to a touched one ([`wrap_epochs`]).
static GROW_RING: RwLock<Ring<usize>> = RwLock::new(Ring { epoch: 1, entries: [(0, 0); RING] });

/// The wraps and spans of instance ids `wrap_ids` went (or may have been handed out and
/// went): noted for [`segment_valid`], with [`wrap_epochs`]. Called where `MOVE_EPOCH` is
/// counted for a removal, under `BUILDING` taken for writing.
fn note_removed_wraps(wrap_ids: &[u64]) {
    if !wrap_ids.is_empty() && wrap_epochs() {
        removed_noted(wrap_ids);
    }
}

/// [`note_removed_wraps`], whatever the switch says.
fn removed_noted(wrap_ids: &[u64]) {
    let mut ring = REMOVED_RING.write().unwrap_or_else(|e| e.into_inner());
    for &id in wrap_ids {
        ring.note(id);
    }
    UNMAP_EPOCH.store(ring.epoch, Ordering::Release);
}

/// A wrap landed at `at`, next to a touched wrap: noted for [`segment_valid`], with
/// [`wrap_epochs`]. Called where `MOVE_EPOCH` is counted for it, under `WRAPS`' lock.
fn note_grown_wrap(at: usize) {
    if wrap_epochs() {
        grown_noted(at);
    }
}

/// [`note_grown_wrap`], whatever the switch says.
fn grown_noted(at: usize) {
    let mut ring = GROW_RING.write().unwrap_or_else(|e| e.into_inner());
    let epoch = ring.note(at);
    GROW_EPOCH.store(epoch, Ordering::Release);
}

/// The counts a segment keeps from before its first command, to be asked about at its
/// submission ([`segment_valid`]), and a list's caches of lookups are emptied by: with
/// [`wrap_epochs`] [`UNMAP_EPOCH`] and [`GROW_EPOCH`], else `MOVE_EPOCH` and 0 (so the second
/// never changes, and the first is the count it always was). Never 0 in the first place.
pub(crate) fn epochs() -> (u64, u64) {
    if wrap_epochs() {
        (UNMAP_EPOCH.load(Ordering::Acquire), GROW_EPOCH.load(Ordering::Acquire))
    } else {
        (MOVE_EPOCH.load(Ordering::Acquire), 0)
    }
}

/// Whether a segment that kept `(unmap_epoch, grow_epoch)` ([`epochs`]) before its first
/// command and found the wraps of `pins` has every title address where its stream says, so
/// that `queue::pump` need not resolve them again (`stream::Stream::resolved`). Never for a
/// segment with no command (`unmap_epoch` 0) or with a miss. Else, without [`wrap_epochs`],
/// while `MOVE_EPOCH` is the one it kept, as before; with it, [`segment_stands`]. Asked under
/// `BUILDING` held shared, which the removals' notes are made outside of.
pub(crate) fn segment_valid(pins: &Pins, unmap_epoch: u64, grow_epoch: u64) -> bool {
    if unmap_epoch == 0 || pins.had_miss {
        return false;
    }
    if !wrap_epochs() {
        return unmap_epoch == MOVE_EPOCH.load(Ordering::Acquire);
    }
    segment_stands(pins, unmap_epoch, grow_epoch)
}

/// [`segment_valid`]'s rule with [`wrap_epochs`]: no wrap landed where one of the segment's
/// root views ended short, and none of its wraps or spans went, since the counts it kept.
fn segment_stands(pins: &Pins, unmap_epoch: u64, grow_epoch: u64) -> bool {
    if !pins.short_root_ends.is_empty() && GROW_EPOCH.load(Ordering::Acquire) != grow_epoch {
        let ring = GROW_RING.read().unwrap_or_else(|e| e.into_inner());
        if ring.any_since(grow_epoch, |at| pins.short_root_ends.contains(&at)) {
            return false;
        }
    }
    if UNMAP_EPOCH.load(Ordering::Acquire) == unmap_epoch {
        return true;
    }
    let ring = REMOVED_RING.read().unwrap_or_else(|e| e.into_inner());
    !ring.any_since(unmap_epoch, |id| pins.wrap_ids.contains(&id))
}

/// Where `va` is: its wrap's handle, its offset in that buffer (`offset`), its
/// offset from the wrap's start (`wrap_offset`, matching `pages::Table` pairs),
/// its GPU address, and the bytes left in the wrap from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) handle: Handle,
    pub(crate) offset: u64,
    pub(crate) wrap_offset: u64,
    pub(crate) gpu: u64,
    pub(crate) left: usize,
    /// The wrap's page-table id (`super::pages`).
    pub(crate) id: Option<u32>,
    /// Unique instance id of the wrap or span that produced this place.
    pub(crate) wrap_id: u64,
}

/// From macbox 7a267fdc: `w` is handed to GPU work in this frame.
#[inline]
fn touch_used(w: &Wrap) {
    let f = crate::frame::current();
    if w.last_used.load(Ordering::Relaxed) != f {
        w.last_used.store(f, Ordering::Relaxed);
    }
}

/// mac: `METAL_SPAN_COALESCE=1` (off by default; from macbox 7a267fdc): a span that
/// must be a Metal wrap of its own, because the views under it are slices of different
/// physical sections, takes in the adjacent slices of its aligned 4 MiB chunk (8 MiB for a
/// root view's), stopping at gaps and at wraps that are not slices, so that the buffers
/// next to it find the same span and the residency set gets one allocation where each
/// small buffer made one. Where Metal refuses the larger range the span is made as before.
fn span_coalesce() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_SPAN_COALESCE");
        if on {
            tracing::info!("METAL_SPAN_COALESCE=1: spans over slices of different sections take in their 4 MiB chunk (8 MiB for root views)");
        }
        on
    })
}

/// mac: `METAL_SPAN_EVICT=1` (off by default; from macbox 7a267fdc): every 30 frames
/// spans lying inside another span, and owned spans not handed out for 90 to 180 frames
/// once there are more than 32 of them or 64 MiB, are given up if no heap slot is made
/// from them ([`evict_cold_spans`]).
fn span_evict() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_SPAN_EVICT");
        if on {
            tracing::info!("METAL_SPAN_EVICT=1: spans inside other spans and cold spans no heap slot uses are given up every 30 frames");
        }
        on
    })
}

/// mac: whether a switch changes when spans come and go (`METAL_SPAN_COALESCE`,
/// `METAL_SPAN_EVICT`): `descriptor::metal` then makes the slots of a span that
/// went again at the next sync, not only once a new wrap arrives (macbox 7a267fdc does so
/// always).
pub(crate) fn span_switches() -> bool {
    span_coalesce() || span_evict()
}

/// mac: spans made over more than the run asked for, and spans [`evict_cold_spans`] gave
/// up, since the last [`log_wraps`].
static SPANS_COALESCED: AtomicU64 = AtomicU64::new(0);
static SPANS_EVICTED: AtomicU64 = AtomicU64::new(0);

fn find(map: &BTreeMap<usize, Wrap>, va: usize) -> Option<Place> {
    let (&start, w) = map.range(..=va).next_back()?;
    let offset = va - start;
    (offset < w.len).then(|| {
        if !w.touched.load(Ordering::Relaxed) {
            w.touched.store(true, Ordering::Release);
        }
        touch_used(w);
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        }
    })
}

/// From macbox 60c3ac4c (`wrapped_run_end`; `METAL_HEAP_REGION_WRAPS`): the end of
/// the wrapped memory from `at` on, if a wrap holds `at`: the end of that wrap, or, while
/// that is below `upto`, of the wraps that follow it with no gap (macbox gives the first
/// wrap's end alone; a heap's told slots would then be cut at every 64 KiB view's end where
/// one `VirtualQuery` region held them all).
///
/// A heap sync asks this before `VirtualQuery` (`descriptor::metal::sync_region_of`): a wrap
/// is over committed memory, the write watch leaves it readable, and it goes before its
/// memory is released or unmapped, so what the wraps hold can be read as far as a region
/// found readable can (in both cases the memory may go between the question and the read).
pub(crate) fn wrapped_run_end(at: usize, upto: usize) -> Option<usize> {
    run_end_in(&WRAPS.read().unwrap_or_else(|e| e.into_inner()), at, upto)
}

/// [`wrapped_run_end`] in `map`.
fn run_end_in(map: &BTreeMap<usize, Wrap>, at: usize, upto: usize) -> Option<usize> {
    let (&start, w) = map.range(..=at).next_back()?;
    let mut end = start.saturating_add(w.len);
    if end <= at {
        return None;
    }
    while end < upto {
        match map.get(&end) {
            Some(next) if next.len != 0 => end = end.saturating_add(next.len),
            _ => break,
        }
    }
    Some(end)
}

/// Where title address `va` (`len` bytes from it) is now, for a recorded
/// command submitted again (`stream::Stream::resolved`): its buffer, the
/// offset in it, the GPU address, and its page-table id; memory no wrap
/// holds, our scratch. Pins the wrap if called inside [`collecting`].
pub(crate) fn resolve(va: u64, len: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate(va, len) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Resolves a root SRV/UAV read through a heap pair slot (`ROOT_SRV_VIEW` /
/// `ROOT_UAV_VIEW` / `ROOT_VIEW_OFFSET`), spanning contiguous mapped wraps so
/// shaders reading past a single 64 KiB physical-page view stay in bounds.
pub(crate) fn resolve_root_view(va: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate_root_view(va) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Translates `va` for a root SRV/UAV bound through a descriptor-heap pair:
/// if adjacent mapped wraps continue past `va`'s wrap (e.g. 64 KiB XMem
/// physical-page views of a larger vertex/compute buffer), spans the
/// contiguous mapped run (up to the enclosing title buffer or a 16–32 MiB
/// aligned window, stopping at any unmapped gap) and ensures the span has a
/// heap pair slot (`Place::id`).
pub(crate) fn translate_root_view(va: u64) -> Option<Place> {
    const CHUNK: u64 = 16 << 20;
    const MAX_BUF: u64 = 32 << 20;
    let buf = crate::shadow::buffer_holding(va, 1);
    let (lo_limit, hi_limit) = match buf {
        Some((start, len)) if len <= MAX_BUF => (start as usize, start.saturating_add(len) as usize),
        Some((start, len)) => {
            let end = start.saturating_add(len);
            let lo = (va & !(CHUNK - 1)).max(start);
            let hi = lo.saturating_add(2 * CHUNK).min(end);
            (lo as usize, hi as usize)
        }
        None => {
            let lo = va & !(CHUNK - 1);
            (lo as usize, lo.saturating_add(2 * CHUNK) as usize)
        }
    };
    let va_u = va as usize;
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (&first, w) = match map.range(..=va_u).next_back() {
        Some((s, w)) if va_u - *s < w.len => (s, w),
        _ => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            return None;
        }
    };
    let first_end = first + w.len;
    // mac (`METAL_WRAP_EPOCHS`, from macbox 60c3ac4c's `short_root_ends`): where the
    // memory found for the view ends at a gap below `hi_limit`, that end: a wrap landing
    // there is what could give the view more.
    let short_end: Option<usize>;
    // Fast path: this single wrap already reaches `hi_limit`, or no adjacent
    // wrap follows it. Use its existing wrap + page-table pair directly.
    let found = if first_end >= hi_limit || !map.contains_key(&first_end) {
        short_end = (first_end < hi_limit).then_some(first_end);
        find(&map, va_u)
    } else {
        // Fast path for multi-wrap root views: if an existing span with a pair
        // id already covers `va` and reaches `hi_limit` (or ends at a gap),
        // use it directly without walking hundreds of 64 KiB wraps.
        let fast_span = {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
            let lowest = va_u.saturating_sub(max_len);
            spans
                .range((lowest, 0)..=(va_u, usize::MAX))
                .rev()
                .find(|&(&(s, l), w)| {
                    s + l > va_u && w.id.is_some() && (s + l >= hi_limit || !map.contains_key(&(s + l)))
                })
                .map(|(&(s, l), w)| {
                    touch_used(w);
                    let offset = va_u - s;
                    let place = Place {
                        handle: w.handle,
                        offset: (w.base_offset + offset) as u64,
                        wrap_offset: offset as u64,
                        gpu: w.gpu + offset as u64,
                        left: w.len - offset,
                        id: w.id,
                        wrap_id: w.wrap_id,
                    };
                    (place, s + l)
                })
        };
        if let Some((p, span_end)) = fast_span {
            short_end = (span_end < hi_limit).then_some(span_end);
            Some(p)
        } else {
            // Walk forward over contiguous mapped wraps up to `hi_limit`, stopping
            // cleanly at the first unmapped gap rather than failing.
            let mut run_end = first_end;
            while run_end < hi_limit {
                let Some(next) = map.get(&run_end) else { break };
                run_end += next.len;
            }
            short_end = (run_end < hi_limit).then_some(run_end);
            let spanned = span_for_root_view(&map, va_u, first, run_end, lo_limit);
            if spanned.is_none() && wrap_epochs() {
                // No span could be made over the run: the view gets its first wrap alone,
                // which another try may better whatever comes or goes. A miss, so the
                // segment is resolved again at every submission (macbox leaves it be).
                note_miss();
            }
            spanned.or_else(|| find(&map, va_u))
        }
    };
    if let Some(end) = short_end {
        note_short_root(end);
    }
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
    }
    found
}

/// Finds or builds a span covering `[va, run_end)` with an allocated heap pair
/// id, extending backward to contiguous wraps down to `lo_limit` so all root
/// views in the same chunk share one span. Under `WRAPS`' read lock (`map`).
fn span_for_root_view(map: &BTreeMap<usize, Wrap>, va: usize, first: usize, run_end: usize, lo_limit: usize) -> Option<Place> {
    /// `METAL_SPAN_COALESCE`: the aligned chunk a root view's owned span takes in.
    const ROOT_COALESCE: usize = 8 << 20;
    let place_of = |start: usize, w: &Wrap| {
        touch_used(w);
        let offset = va - start;
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        }
    };
    let find_key = |spans: &BTreeMap<(usize, usize), Wrap>, end: usize| -> Option<(usize, usize)> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if end.saturating_sub(va) > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end).map(|(&k, _)| k)
    };
    // Read fast path: existing span already covers `[va, run_end)`.
    let need_pair_upgrade = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = &spans[&key];
            if w.id.is_some() {
                return Some(place_of(key.0, w));
            }
            true
        } else {
            false
        }
    };
    if need_pair_upgrade {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            return Some(place_of(key.0, w));
        }
    }
    // Extend backward to contiguous wraps down to `lo_limit` so nearby meshes
    // share one span.
    let mut run_start = first;
    while run_start > lo_limit {
        let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
        if prev_start + prev.len != run_start || prev_start < lo_limit {
            break;
        }
        run_start = prev_start;
    }
    let first_wrap = map.get(&run_start)?;
    if !first_wrap.touched.load(Ordering::Relaxed) {
        first_wrap.touched.store(true, Ordering::Release);
    }
    let (first_handle, first_base, first_gpu) = (first_wrap.handle, first_wrap.base_offset, first_wrap.gpu);
    let mut same_section = true;
    let mut all_slices = !first_wrap.owned;
    let mut next_base = first_base + first_wrap.len;
    let mut cur = run_start + first_wrap.len;
    while cur < run_end {
        let Some(next) = map.get(&cur) else { break };
        if !next.touched.load(Ordering::Relaxed) {
            next.touched.store(true, Ordering::Release);
        }
        if next.owned {
            all_slices = false;
        }
        if next.handle != first_handle || next.base_offset != next_base {
            same_section = false;
        }
        next_base = next.base_offset + next.len;
        cur += next.len;
    }
    let orig_start = run_start;
    let orig_end = cur;
    // `METAL_SPAN_COALESCE` (from macbox 7a267fdc): if we already must make an owned
    // `MTLBuffer` wrap across physical-page slices, coalesce across the aligned 8 MiB chunk
    // (stopping at gaps or non-slice wraps) so adjacent buffers share one residency allocation.
    if span_coalesce() && !same_section && all_slices && cur.saturating_sub(run_start) < ROOT_COALESCE {
        let chunk_lo = run_start & !(ROOT_COALESCE - 1);
        let chunk_hi = chunk_lo.saturating_add(ROOT_COALESCE).max(cur);
        while run_start > chunk_lo {
            let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
            if prev.owned || prev_start + prev.len != run_start || prev_start < chunk_lo {
                break;
            }
            if !prev.touched.load(Ordering::Relaxed) {
                prev.touched.store(true, Ordering::Release);
            }
            run_start = prev_start;
        }
        while cur < chunk_hi {
            let Some(next) = map.get(&cur) else { break };
            if next.owned || cur.saturating_add(next.len) > chunk_hi {
                break;
            }
            if !next.touched.load(Ordering::Relaxed) {
                next.touched.store(true, Ordering::Release);
            }
            cur += next.len;
        }
    }
    let mut run_len = cur - run_start;
    if cur <= va {
        return None;
    }
    let now = crate::frame::current();
    let (mut wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        let made = match wrap_writable(m, run_start, run_len) {
            Some(made) => made,
            None if (run_start, cur) != (orig_start, orig_end) => {
                // Coalescing crossed an incompatible VM region boundary; fall
                // back to the exact un-extended range `[orig_start, orig_end)`.
                run_start = orig_start;
                cur = orig_end;
                run_len = cur - run_start;
                wrap_writable(m, run_start, run_len)?
            }
            None => return None,
        };
        if (run_start, cur) != (orig_start, orig_end) {
            SPANS_COALESCED.fetch_add(1, Ordering::Relaxed);
        }
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            Some((m, made.handle)),
        )
    };
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, cur) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(key.0, w))
        } else if let Some(w) = spans.get_mut(&(run_start, run_len)) {
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(run_start, w))
        } else {
            wrap.id = super::pages::add_pair(wrap.gpu, run_len as u64);
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            let p = place_of(run_start, &wrap);
            spans.insert((run_start, run_len), wrap);
            return Some(p);
        }
    };
    if let Some((m, handle)) = new_handle {
        m.release(handle);
    }
    existing
}

/// From macbox 7a267fdc: selects spans eligible for background eviction
/// (`entries`: start, length, owned, frame last used):
/// 1. Any span strictly contained inside another span in `entries` once unused
///    for at least 4 frames (owned) or 30 frames (virtual).
/// 2. Cold owned spans unused for at least `min_age` frames when total
///    remaining owned spans exceed `owned_bytes_limit` or `owned_count_limit`.
fn select_evictable_spans(
    entries: &[(usize, usize, bool, u64)],
    frame: u64,
    min_age: u64,
    owned_bytes_limit: u64,
    owned_count_limit: usize,
    max_evict: usize,
) -> Vec<(usize, usize)> {
    if entries.is_empty() || max_evict == 0 {
        return Vec::new();
    }
    let mut sorted: Vec<(usize, usize, bool, u64)> = entries.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut live_owned: Vec<(u64, usize, usize)> = Vec::new();
    let mut owned_bytes = 0u64;
    let mut max_end = 0usize;
    for &(s, l, owned, last_used) in &sorted {
        let end = s.saturating_add(l);
        let age = frame.saturating_sub(last_used);
        if end <= max_end && age >= if owned { 4 } else { 30 } {
            if out.len() < max_evict {
                out.push((s, l));
                continue;
            }
        } else if end > max_end {
            max_end = end;
        }
        if owned {
            owned_bytes = owned_bytes.saturating_add(l as u64);
            live_owned.push((last_used, s, l));
        }
    }
    if out.len() < max_evict && (owned_bytes > owned_bytes_limit || live_owned.len() > owned_count_limit) {
        live_owned.sort_unstable_by_key(|&(lu, _, _)| lu);
        let mut rem_count = live_owned.len();
        for (lu, s, l) in live_owned {
            if out.len() >= max_evict || (owned_bytes <= owned_bytes_limit && rem_count <= owned_count_limit) {
                break;
            }
            if frame.saturating_sub(lu) >= min_age {
                out.push((s, l));
                owned_bytes = owned_bytes.saturating_sub(l as u64);
                rem_count -= 1;
            }
        }
    }
    out
}

/// From macbox 7a267fdc (`METAL_SPAN_EVICT`): evicts subsumed and cold owned spans
/// that have no live descriptor-heap uses, keeping `MTLResidencySet` bounded during long
/// streaming / driving sessions without ever invalidating active descriptor slots.
fn evict_cold_spans(frame: u64) {
    const OWNED_BYTES_LIMIT: u64 = 64 << 20;
    const OWNED_COUNT_LIMIT: usize = 32;
    const MAX_EVICT: usize = 256;
    let candidates = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if spans.is_empty() {
            return;
        }
        let snap: Vec<(usize, usize, bool, u64)> = spans
            .iter()
            .map(|(&(s, l), w)| (s, l, w.owned, w.last_used.load(Ordering::Relaxed)))
            .collect();
        let owned_cnt = snap.iter().filter(|x| x.2).count();
        let min_age = if owned_cnt > 256 { 90 } else { 180 };
        select_evictable_spans(&snap, frame, min_age, OWNED_BYTES_LIMIT, OWNED_COUNT_LIMIT, MAX_EVICT)
    };
    if candidates.is_empty() {
        return;
    }
    let mut retired: Vec<Wrap> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut views: Vec<Handle> = Vec::new();
    let mut bumped_move = false;
    let mut gone = 0u64;
    // mac (`METAL_WRAP_EPOCHS`): every span given up, by its instance id.
    let mut gone_ids: Vec<u64> = Vec::new();
    {
        // Lock order: `BUILDING.write` -> `SPANS.write` -> `descriptor::metal`.
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        for key in candidates {
            let Some(w) = spans.get(&key) else { continue };
            let min_age = if w.owned { 4 } else { 30 };
            if frame.saturating_sub(w.last_used.load(Ordering::Relaxed)) < min_age {
                continue;
            }
            if crate::descriptor::metal::has_live_uses(w.wrap_id) {
                continue;
            }
            if let Some(w) = spans.remove(&key) {
                gone += 1;
                views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if let Some(id) = w.id {
                    ids.push(id);
                    bumped_move = true;
                }
                gone_ids.push(w.wrap_id);
                if w.owned {
                    retired.push(w);
                }
            }
        }
        if !retired.is_empty() || !ids.is_empty() {
            let new_max = spans.keys().map(|&(_, l)| l as u64).max().unwrap_or(0);
            SPAN_MAX.store(new_max, Ordering::Relaxed);
        }
        // Under `BUILDING` still, so that no submission falls between the spans' going and
        // the note of it (macbox notes it after the locks, where `MOVE_EPOCH` is counted).
        note_removed_wraps(&gone_ids);
    }
    SPANS_EVICTED.fetch_add(gone, Ordering::Relaxed);
    if bumped_move {
        MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    for v in views {
        bury_view(v);
    }
    for w in &retired {
        bury_wrap(w);
    }
    if !ids.is_empty() {
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            let live: Vec<u32> = ids.into_iter().filter(|&id| super::pages::unmap_pair(id)).collect();
            super::pages::free_ids(&live);
        } else {
            DEFERRED_UNMAP_PAIRS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, ids));
        }
    }
}

/// Spans: one wrap over a run of adjacent wraps, made for ranges that cross
/// wraps (the title's GPU heaps are physical pages the runtime maps one
/// 64 KiB view at a time, each its own wrap, so a buffer there spans many;
/// Metal takes one wrap over adjacent mapped views). Keyed by `(start, len)`
/// so a longer span from the same start never orphans a shorter one;
/// released with the first of their wraps that goes. Changed under `WRAPS`'
/// lock.
static SPANS: RwLock<BTreeMap<(usize, usize), Wrap>> = RwLock::new(BTreeMap::new());
/// The longest span made: one starting further below an address cannot hold it.
static SPAN_MAX: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Default)]
struct CachedWrap {
    start: u64,
    end: u64,
    base_offset: u64,
    base_gpu: u64,
    handle: Handle,
    id: Option<u32>,
    wrap_id: u64,
    /// mac (`METAL_SPAN_CACHE`, from macbox 68188b2a): whether the range is one
    /// wrap; else a span over a run of them (kept for one guard only).
    is_single: bool,
}

impl CachedWrap {
    /// The place of `va` in what the entry holds, if that is all of `[va, end_need)`, and
    /// whether the entry is one wrap (macbox's `lookup`).
    #[inline]
    fn place(&self, va: u64, end_need: u64) -> Option<(Place, bool)> {
        if self.end == 0 || va < self.start || end_need > self.end {
            return None;
        }
        let d = va - self.start;
        Some((
            Place {
                handle: self.handle,
                offset: self.base_offset + d,
                wrap_offset: d,
                gpu: self.base_gpu + d,
                left: (self.end - va) as usize,
                id: self.id,
                wrap_id: self.wrap_id,
            },
            self.is_single,
        ))
    }
}

/// mac: `METAL_SPAN_CACHE=1` (off by default; from macbox 68188b2a), read once: a
/// thread's wrap cache ([`WrapCacheGuard`]) also keeps the spans its lookups found, for the
/// guard they were found under.
///
/// A range that crosses wraps is looked up in the wraps' tree and then in the spans' (both
/// under their locks), each time: a submission resolving its segments and a heap sync making
/// a draw's buffer views meet the same few spans over and over (the title's buffers lie in
/// 64 KiB views, so most buffers larger than that are spans). With the switch the span found
/// is kept like a wrap, and a later range inside it takes its place from the cache.
///
/// What changes, and why it is behind a switch: a range inside a kept span is given the
/// span's buffer and address even where it lies in one wrap, which the tree would have
/// given as that wrap's. Both are the same memory (a span is a Metal buffer over the same
/// pages, or the same section buffer), but they are different buffers with different GPU
/// addresses: a heap slot made so is noted as made from the span (it goes with it, as it
/// goes with any wrap under it), and a segment recorded against the wrap is patched to the
/// span when it is resolved again. The page-table id of such a place is the span's as it
/// was when found; nothing takes that id from [`translate`] (root views are looked up in
/// [`translate_root_view`], which keeps nothing).
///
/// A kept span is true while the span is in `SPANS`: spans go under `BUILDING` taken for
/// writing ([`remove_in`], [`remove_intervals_in`], [`evict_cold_spans`]), which a guard's
/// holder holds shared. They are not kept from guard to guard, even with
/// `METAL_WRAP_CACHE_KEEP`: a hit does not mark its span as used
/// (`METAL_SPAN_EVICT` would give up a span only ever found in the cache).
fn span_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_SPAN_CACHE");
        if on {
            tracing::info!("METAL_SPAN_CACHE=1: a thread's wrap cache also keeps the spans found under a guard");
        }
        on
    })
}

struct WrapCache {
    active: u32,
    next: usize,
    /// mac: [`WRAPS_REMOVED`] as it was when the entries were last emptied.
    removed: u64,
    entries: [CachedWrap; 8],
}

/// mac: counted up, under [`BUILDING`] taken for writing, each time wraps may leave `WRAPS`
/// ([`remove_in`], [`remove_intervals_in`]): what a thread's [`WrapCache`] holds is true
/// while this stands (`METAL_WRAP_CACHE_KEEP`).
static WRAPS_REMOVED: AtomicU64 = AtomicU64::new(1);

/// mac: `METAL_WRAP_CACHE_KEEP=1` (off by default), read once: a thread's wrap
/// cache ([`WrapCacheGuard`]) keeps its entries from one guard to the next while no wrap
/// has been removed.
///
/// The cache was emptied when its guard was entered and again when it was dropped, because
/// an entry is only known to be true while `BUILDING` is held shared. A heap sync of a
/// draw's changed slots is one guard (`MetalHeap::sync_changed`), a few slots each, so
/// nearly every buffer view's address was looked up in the wraps' tree under their lock (the
/// profile of 1 December: 2.1 ms a frame of the tree's search from `buffer_view`, on five
/// recording threads at once), although draw after draw reads the same few wraps.
///
/// Why what a kept entry says is what the tree would say: an entry is a range inside one
/// wrap, and that wrap's handle, GPU address, page-table id and instance id, none of which
/// change while the wrap is in the tree (nothing takes a wrap of `WRAPS` to change it;
/// `touched` only ever becomes true, and it is true of a cached wrap). Wraps do not overlap
/// (an insert removes what it overlaps first), so a wrap added later never holds an address
/// inside a cached range, and the lookup of a range inside one wrap asks nothing about its
/// neighbours. So an entry is true until its wrap is removed, which happens only in
/// [`remove_in`] and [`remove_intervals_in`], both under `BUILDING` taken for writing: they
/// count [`WRAPS_REMOVED`] up there, and a guard, entered under `BUILDING` held shared,
/// empties the cache if the count is not the one its entries are from. No removal can fall
/// between that test and the guard's end. As before, a hit does not mark the wrap as used
/// this frame (`last_used`, which is read of spans only) and pins it as a lookup does.
///
/// Behind a switch all the same: a wrong address here is a GPU fault, and the Wine tests
/// of this module have not run with it.
fn wrap_cache_keep() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_WRAP_CACHE_KEEP");
        if on {
            tracing::info!("METAL_WRAP_CACHE_KEEP=1: a thread's wrap cache keeps its entries between heap syncs while no wrap has been removed");
        }
        on
    })
}

/// Whether a guard entered now starts from the cache's entries ([`wrap_cache_keep`]'s rule):
/// with the switch, and only if no wrap was removed since they were last emptied.
fn wrap_cache_stands(keep: bool, entries_from: u64, removed: u64) -> bool {
    keep && entries_from == removed
}

impl WrapCache {
    const fn new() -> Self {
        Self {
            active: 0,
            next: 0,
            removed: 0,
            entries: [CachedWrap {
                start: 0,
                end: 0,
                base_offset: 0,
                base_gpu: 0,
                handle: 0,
                id: None,
                wrap_id: 0,
                is_single: false,
            }; 8],
        }
    }
}

thread_local! {
    static WRAP_CACHE: std::cell::RefCell<WrapCache> = const { std::cell::RefCell::new(WrapCache::new()) };
}

/// Scoped guard activating the thread-local 8-entry wrap translation cache.
/// Caller MUST hold `BUILDING.read()` for the entire lifetime of this guard
/// (drop this guard before dropping `BUILDING.read()`).
pub(crate) struct WrapCacheGuard;

impl WrapCacheGuard {
    pub(crate) fn enter() -> Self {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.active == 0 {
                // mac: read under `BUILDING` held shared (the caller's), so no removal is
                // under way or can begin before this guard is dropped.
                let removed = WRAPS_REMOVED.load(Ordering::Acquire);
                if !wrap_cache_stands(wrap_cache_keep(), c.removed, removed) {
                    c.next = 0;
                    for e in &mut c.entries {
                        e.end = 0;
                    }
                    c.removed = removed;
                } else if span_cache() {
                    // mac (`METAL_SPAN_CACHE`): the kept entries stand, but for the
                    // spans among them, which are kept for one guard only.
                    for e in &mut c.entries {
                        if !e.is_single {
                            e.end = 0;
                        }
                    }
                }
            }
            c.active += 1;
        });
        Self
    }
}

impl Drop for WrapCacheGuard {
    fn drop(&mut self) {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            c.active = c.active.saturating_sub(1);
            if c.active == 0 && !wrap_cache_keep() {
                for e in &mut c.entries {
                    e.end = 0;
                }
            }
        });
    }
}

/// The place of `va`, if it is in a wrap; `len` bytes from it lie in one
/// wrap, or in a span made over the run of adjacent wraps holding them
/// (else counted in [`crossings`], and the place in the first wrap given).
/// When called inside [`collecting`], pins the returned wrap while holding
/// `WRAPS`' read lock so a concurrent `unwrap` cannot bury it first.
pub(crate) fn translate(va: u64, len: u64) -> Option<Place> {
    translate_checked(va, len).map(|(p, _)| p)
}

/// Like [`translate`], also reporting whether the returned `Place` is a single
/// contiguous wrap (safe to range-cache for smaller sub-ranges while
/// the first of [`epochs`] is unchanged) rather than a multi-wrap span.
pub(crate) fn translate_checked(va: u64, len: u64) -> Option<(Place, bool)> {
    if va == 0 {
        // From macbox 60c3ac4c: counted, but no miss of the segment's (`Pins::had_miss`). A
        // segment with a miss has all its addresses resolved again at every submission, for
        // the memory that may have come since; nothing is ever mapped at address 0, so a
        // null address resolves to the scratch buffer each time, as it did when recorded.
        MISSES.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if let Some((hit, is_single)) = WRAP_CACHE.with(|c| {
        let c = c.borrow();
        if c.active == 0 {
            return None;
        }
        let end_need = va.checked_add(len.max(1))?;
        c.entries.iter().find_map(|e| e.place(va, end_need))
    }) {
        collect(hit.handle, hit.wrap_id);
        // mac: a span's place says so (`METAL_SPAN_CACHE`; one wrap's without it).
        return Some((hit, is_single));
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let place = find(&map, va as usize);
    let mut is_single = true;
    let found = match place {
        Some(p) if (p.left as u64) < len => match span(&map, va as usize, len as usize) {
            Some(span) => {
                is_single = false;
                Some(span)
            }
            None => {
                CROSSINGS.fetch_add(1, Ordering::Relaxed);
                note_miss();
                place
            }
        },
        None => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            None
        }
        other => other,
    };
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
        // mac (`METAL_SPAN_CACHE`, from macbox 68188b2a): a span is kept too.
        if (is_single || span_cache())
            && (p.left as u64) >= len
            && p.wrap_offset <= va
            && p.wrap_offset <= p.offset
            && p.wrap_offset <= p.gpu
        {
            WRAP_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.active > 0 {
                    let start = va - p.wrap_offset;
                    let end = va.saturating_add(p.left as u64);
                    let idx = c.next;
                    c.entries[idx] = CachedWrap {
                        start,
                        end,
                        base_offset: p.offset - p.wrap_offset,
                        base_gpu: p.gpu - p.wrap_offset,
                        handle: p.handle,
                        id: p.id,
                        wrap_id: p.wrap_id,
                        is_single,
                    };
                    c.next = (idx + 1) & 7;
                }
            });
        }
    }
    found.map(|p| (p, is_single))
}

/// A span holding `[va, va + len)`: one made already, else one made now
/// over the run of adjacent wraps from the one holding `va` (`None` where a
/// gap breaks the run, or Metal refuses it). Under `WRAPS`' lock (`map`).
fn span(map: &BTreeMap<usize, Wrap>, va: usize, len: usize) -> Option<Place> {
    let end = va.checked_add(len)?;
    let find_span = |spans: &BTreeMap<(usize, usize), Wrap>| -> Option<Place> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if len > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        let (&(start, _), w) = spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end)?;
        touch_used(w);
        let offset = va - start;
        Some(Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        })
    };
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            return Some(p);
        }
    }
    // The run: wraps each starting where the last ended, up to `end`.
    let (&first, w) = map.range(..=va).next_back()?;
    if !w.touched.load(Ordering::Relaxed) {
        w.touched.store(true, Ordering::Release);
    }
    let first_handle = w.handle;
    let first_base = w.base_offset;
    let first_gpu = w.gpu;
    let mut same_section = true;
    let mut all_slices = !w.owned;
    let mut next_base = w.base_offset + w.len;
    let mut run_end = first + w.len;
    while run_end < end {
        match map.get(&run_end) {
            Some(next) => {
                if !next.touched.load(Ordering::Relaxed) {
                    next.touched.store(true, Ordering::Release);
                }
                if next.owned {
                    all_slices = false;
                }
                if next.handle != first_handle || next.base_offset != next_base {
                    same_section = false;
                }
                next_base = next.base_offset + next.len;
                run_end += next.len;
            }
            None => return None,
        }
    }
    let mut run_start = first;
    let orig_start = first;
    let orig_end = run_end;
    // `METAL_SPAN_COALESCE` (from macbox 7a267fdc): when a range crosses
    // physical-page sections (`!same_section` on `!owned` slices), coalesce across an
    // aligned 4 MiB chunk so adjacent buffers in the same streaming heap share one
    // `MTLBuffer` instead of creating one residency allocation per small buffer.
    const BUF_COALESCE: usize = 4 << 20;
    if span_coalesce() && !same_section && all_slices && run_end.saturating_sub(run_start) < BUF_COALESCE {
        let chunk_lo = run_start & !(BUF_COALESCE - 1);
        let chunk_hi = chunk_lo.saturating_add(BUF_COALESCE).max(run_end);
        while run_start > chunk_lo {
            let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
            if prev.owned || prev_start + prev.len != run_start || prev_start < chunk_lo {
                break;
            }
            if !prev.touched.load(Ordering::Relaxed) {
                prev.touched.store(true, Ordering::Release);
            }
            run_start = prev_start;
        }
        while run_end < chunk_hi {
            let Some(next) = map.get(&run_end) else { break };
            if next.owned || run_end.saturating_add(next.len) > chunk_hi {
                break;
            }
            if !next.touched.load(Ordering::Relaxed) {
                next.touched.store(true, Ordering::Release);
            }
            run_end += next.len;
        }
    }
    let mut run_len = run_end - run_start;
    let now = crate::frame::current();
    // Fast path: all views in the run are consecutive slices of the same
    // physical-section MTLBuffer. Record a virtual span (zero Metal wrap, zero
    // residency churn) so unmapping any constituent view still invalidates
    // slots/typed views made from it.
    let (wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        let made = match wrap_writable(m, run_start, run_len) {
            Some(made) => made,
            None if (run_start, run_end) != (orig_start, orig_end) => {
                // Coalescing crossed an incompatible VM region boundary; fall
                // back to the exact un-extended range `[orig_start, orig_end)`.
                run_start = orig_start;
                run_end = orig_end;
                run_len = run_end - run_start;
                wrap_writable(m, run_start, run_len)?
            }
            None => return None,
        };
        if (run_start, run_end) != (orig_start, orig_end) {
            SPANS_COALESCED.fetch_add(1, Ordering::Relaxed);
        }
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            Some((m, made.handle)),
        )
    };
    let (w_handle, w_base, w_gpu, w_len, w_wrap_id) = (wrap.handle, wrap.base_offset, wrap.gpu, wrap.len, wrap.wrap_id);
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            Some(p)
        } else if let Some(w) = spans.get(&(run_start, run_len)) {
            touch_used(w);
            let offset = va - run_start;
            Some(Place {
                handle: w.handle,
                offset: (w.base_offset + offset) as u64,
                wrap_offset: offset as u64,
                gpu: w.gpu + offset as u64,
                left: w.len - offset,
                id: None,
                wrap_id: w.wrap_id,
            })
        } else {
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            spans.insert((run_start, run_len), wrap);
            None
        }
    };
    if let Some(p) = existing {
        // Another thread raced and inserted a covering span first; nobody
        // has seen `made.handle` yet, so release it immediately.
        if let Some((m, handle)) = new_handle {
            m.release(handle);
        }
        return Some(p);
    }
    let offset = va - run_start;
    Some(Place {
        handle: w_handle,
        offset: (w_base + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w_gpu + offset as u64,
        left: w_len - offset,
        id: None,
        wrap_id: w_wrap_id,
    })
}

/// From macbox 7a267fdc: whether any wrap in `map` overlaps `[at, at + len)`.
/// Wraps in `map` are disjoint, so only the last wrap starting before `at + len`
/// can overlap `[at, at + len)`.
fn has_overlap(map: &BTreeMap<usize, Wrap>, at: usize, len: usize) -> bool {
    let end = at.saturating_add(len);
    map.range(..end).next_back().is_some_and(|(&start, w)| start.saturating_add(w.len) > at)
}

/// mac: `METAL_WRAP_FAST=1` (off by default; from macbox 7a267fdc): [`wrap`] and
/// [`wrap_slice`] of a range no wrap overlaps enter it under `WRAPS`' lock alone. Such an
/// insert releases and changes no wrap, which is what [`BUILDING`] is taken for writing
/// for; taking it made every mapped view wait for the heap syncs and `queue::pump` batches
/// that hold it shared, and them for it, while a scene streams in.
fn wrap_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_WRAP_FAST");
        if on {
            tracing::info!("METAL_WRAP_FAST=1: title memory no wrap overlaps is wrapped without the heap-building lock");
        }
        on
    })
}

/// mac: `METAL_UNMAP_BATCH=1` (off by default; from macbox 7a267fdc): the
/// Metal-backed views of one `XMemUnmap` lose their wraps together
/// ([`unwrap_deferred_batch`]), in one hold of `BUILDING`, `WRAPS` and `SPANS`, where each
/// view took them in turn.
pub(crate) fn unmap_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_UNMAP_BATCH");
        if on {
            tracing::info!("METAL_UNMAP_BATCH=1: the views of one unmapping lose their Metal wraps in one hold of the locks");
        }
        on
    })
}

/// Registers a mapped physical-page view `[at, at + len)` backed by slice
/// `base_offset..base_offset + len` of an already-resident shared Metal buffer
/// `handle` (`gpu` is the slice's GPU address). No `newBufferWithBytesNoCopy`
/// call and no residency-set mutation occur.
pub(crate) fn wrap_slice(at: usize, len: usize, handle: Handle, base_offset: usize, gpu: u64) {
    if super::metal().is_none() || len == 0 || handle == 0 {
        return;
    }
    // Fast path (`METAL_WRAP_FAST`): pure non-overlapping insert does not release
    // or modify any existing wrap, so it never needs `BUILDING.write()` (avoiding stalling
    // descriptor-heap sync and `queue::pump` during streaming bursts).
    if wrap_fast() {
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        if !has_overlap(&map, at, len) {
            let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
                || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
            let id = super::pages::added(at as u64, len as u64, gpu);
            map.insert(
                at,
                Wrap {
                    len,
                    handle,
                    base_offset,
                    gpu,
                    id,
                    wrap_id: next_wrap_id(),
                    owned: false,
                    touched: AtomicBool::new(false),
                    last_used: AtomicU64::new(crate::frame::current()),
                },
            );
            WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
            WRAP_EPOCH.fetch_add(1, Ordering::Release);
            if adj_touched {
                MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
                note_grown_wrap(at);
            }
            drop(map);
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
            return;
        }
    }
    loop {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
            || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
        let id = super::pages::added(at as u64, len as u64, gpu);
        map.insert(
            at,
            Wrap {
                len,
                handle,
                base_offset,
                gpu,
                id,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(false),
                last_used: AtomicU64::new(crate::frame::current()),
            },
        );
        WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
        WRAP_EPOCH.fetch_add(1, Ordering::Release);
        if adj_touched {
            MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
            note_grown_wrap(at);
        }
        drop(map);
        drop(_building);
        crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        return;
    }
}

/// Wraps `len` bytes of committed memory at `at` (page-aligned), unless a
/// wrap already starts there with that length. Ranges overlapping older
/// wraps replace them (the memory was released and committed again).
pub(crate) fn wrap(at: usize, len: usize) {
    let Some(m) = super::metal() else { return };
    if len == 0 {
        return;
    }
    // Fast path (`METAL_WRAP_FAST`): non-overlapping commit never invalidates
    // existing wraps, so skip `BUILDING.write()`.
    if wrap_fast() {
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        if !has_overlap(&map, at, len) {
            let wrapped = match wrap_writable(m, at, len) {
                Some(w) => {
                    let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
                        || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
                    let id = super::pages::added(at as u64, len as u64, w.gpu);
                    map.insert(
                        at,
                        Wrap {
                            len,
                            handle: w.handle,
                            base_offset: 0,
                            gpu: w.gpu,
                            id,
                            wrap_id: next_wrap_id(),
                            owned: true,
                            touched: AtomicBool::new(false),
                            last_used: AtomicU64::new(crate::frame::current()),
                        },
                    );
                    WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
                    WRAP_EPOCH.fetch_add(1, Ordering::Release);
                    if adj_touched {
                        MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
                        note_grown_wrap(at);
                    }
                    true
                }
                None => {
                    if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
                        tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
                    }
                    false
                }
            };
            drop(map);
            if wrapped {
                crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
            }
            return;
        }
    }
    loop {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        // Remove any overlapping wraps before waiting for the GPU so no new
        // submission or heap mirror can pick them up while we drain.
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let wrapped = match wrap_writable(m, at, len) {
            Some(w) => {
                let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
                    || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
                let id = super::pages::added(at as u64, len as u64, w.gpu);
                map.insert(
                    at,
                    Wrap {
                        len,
                        handle: w.handle,
                        base_offset: 0,
                        gpu: w.gpu,
                        id,
                        wrap_id: next_wrap_id(),
                        owned: true,
                        touched: AtomicBool::new(false),
                        last_used: AtomicU64::new(crate::frame::current()),
                    },
                );
                WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
                WRAP_EPOCH.fetch_add(1, Ordering::Release);
                if adj_touched {
                    MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
                    note_grown_wrap(at);
                }
                true
            }
            None => {
                if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
                }
                false
            }
        };
        drop(map);
        drop(_building);
        if wrapped {
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        }
        return;
    }
}

/// Releases every wrap that overlaps `[at, at + len)` (`len` 0: the wrap
/// starting at `at`). Before the memory is released or unmapped.
///
/// The GPU runs behind the title: work submitted before the title unmaps
/// memory may not have run yet, and it reaches the memory's physical pages
/// through the wrap, which the title may map elsewhere next for its own
/// data. So everything submitted runs first. On the D3D12 path such writes
/// land in copies of title memory instead.
/// Wraps `[at, at + len)` of title memory for the GPU with every page
/// temporarily writable so Metal maps the pages read-write in the GPU MMU
/// even when the write watch currently guards them read-only.
fn wrap_writable(m: &super::Metal, at: usize, len: usize) -> Option<super::Wrapped> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualProtect, VirtualQuery,
    };
    let end = at.saturating_add(len);
    let mut changed = Vec::new();
    let mut here = at;
    while here < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(here as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        if info.State == MEM_COMMIT && info.Protect != PAGE_READWRITE && info.Protect != PAGE_EXECUTE_READWRITE {
            let mut old = 0;
            // SAFETY: committed title memory, given its protection back below.
            if unsafe { VirtualProtect(here as *const _, region_end - here, PAGE_READWRITE, &mut old) } != 0 {
                changed.push((here, region_end - here, old));
            }
        }
        here = region_end.max(here + 1);
    }
    let made = m.wrap(at as *const u8, len);
    for (from, bytes, old) in changed {
        let mut was = 0;
        // SAFETY: as above.
        unsafe { VirtualProtect(from as *const _, bytes, old, &mut was) };
        // Any CPU write that landed while the page was temporarily read-write
        // did not fault into `watch`; mark trackers over the range dirty.
        crate::watch::notify_written(from, bytes);
    }
    made
}

/// Taken shared while a heap slot is built from title memory (the wrap
/// found, its texture buffer made or reused, the slot noted as made from
/// it: `descriptor::metal`), and exclusively before wraps are released, so
/// that a release cannot fall between those steps. One did: it left a slot
/// with a texture buffer whose buffer had left the residency set, and the
/// GPU faulted on it (deterministic per run, never alone in a test).
pub(crate) static BUILDING: RwLock<()> = RwLock::new(());

/// Metal objects over title memory that went (wraps, spans, their texture
/// buffers), with the frame they went in: lists the title recorded before
/// and submits after may still name them (copies, root views, vertex and
/// index buffers, indirect arguments take their GPU addresses when
/// recorded), so they are released only a few frames on, once the GPU has
/// run everything submitted by then.
static GRAVE: Mutex<VecDeque<(u64, Gone)>> = Mutex::new(VecDeque::new());

/// What [`GRAVE`] keeps: a Metal object, or memory of ours to free.
enum Gone {
    Object(super::Handle),
    Memory(usize),
}

/// Frames a gone object waits before its release.
const GRAVE_FRAMES: u64 = 4;

/// Releases `handle` once no list may still name it ([`GRAVE`]).
pub(crate) fn bury(handle: super::Handle) {
    // Named by a recorded segment or in-flight submission: released once none does.
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        if state.counts.contains_key(&handle) {
            state.buried.insert(handle);
            return;
        }
    }
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Object(handle)));
}

/// Releases a texture buffer view over title memory once no list may still name it.
pub(crate) fn bury_view(handle: super::Handle) {
    bury(handle);
}

/// Releases a wrap or span once no list may still name it.
fn bury_wrap(w: &Wrap) {
    bury(w.handle);
}

/// Frees memory of ours at `at` (a `VirtualAlloc`) once no list may still
/// read it, as [`bury`] releases objects.
pub(crate) fn bury_memory(at: *mut u8) {
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Memory(at as usize)));
}

/// Objects lists or in-flight submissions still name, under one lock so
/// `bury`, `Pins::drop` and `reap` cannot race between pin counts and the
/// buried set.
///
/// mac: hashed by `crate::fast_hash` (as [`Pins`]): the recording threads
/// enter every wrap a draw's addresses resolve to (`collect`), and the
/// standard hasher's cost was the larger part of that.
#[derive(Default)]
struct PinState {
    counts: crate::fast_hash::FastMap<super::Handle, u32>,
    buried: crate::fast_hash::FastSet<super::Handle>,
}

static PIN_STATE: Mutex<Option<PinState>> = Mutex::new(None);

/// The objects one recorded segment or in-flight submission names (wraps
/// and spans), each pinned once until dropped.
#[derive(Default)]
pub(crate) struct Pins {
    handles: crate::fast_hash::FastSet<super::Handle>,
    /// True if any `translate` / `translate_root_view` missed or crossed a gap
    /// during this `collecting` scope.
    pub(crate) had_miss: bool,
    /// mac (`METAL_WRAP_EPOCHS`, from macbox 60c3ac4c; empty without it): the
    /// instance ids of the wraps and spans found during this `collecting` scope (several
    /// wraps may share a handle: the views of one section), for [`segment_valid`].
    wrap_ids: crate::fast_hash::FastSet<u64>,
    /// mac (the same): where a `translate_root_view` found its memory to end at a gap
    /// below the range it may span; a wrap landing at one of these addresses is the only
    /// one that could give a root view of this scope more.
    short_root_ends: crate::fast_hash::FastSet<usize>,
}

impl Pins {
    /// Merges pins already acquired in `other` into `self`, releasing
    /// duplicate pin counts.
    pub(crate) fn extend_from(&mut self, mut other: Pins) {
        self.had_miss |= other.had_miss;
        self.wrap_ids.extend(other.wrap_ids.drain());
        self.short_root_ends.extend(other.short_root_ends.drain());
        if other.handles.is_empty() {
            return;
        }
        let mut duplicates = Vec::new();
        for h in other.handles.drain() {
            if !self.handles.insert(h) {
                duplicates.push(h);
            }
        }
        if !duplicates.is_empty() {
            unpin_handles(duplicates);
        }
    }
}

fn unpin_handles(handles: impl IntoIterator<Item = super::Handle>) {
    let mut to_grave = Vec::new();
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        for h in handles {
            if let Some(n) = state.counts.get_mut(&h) {
                *n -= 1;
                if *n == 0 {
                    state.counts.remove(&h);
                    if state.buried.remove(&h) {
                        to_grave.push(h);
                    }
                }
            }
        }
    }
    if to_grave.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
    for h in to_grave {
        grave.push_back((frame, Gone::Object(h)));
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            unpin_handles(self.handles.drain());
        }
    }
}

thread_local! {
    /// Wraps `translate` pinned while a list records or resolves (`collecting`).
    static SINK: std::cell::RefCell<Option<Pins>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, returning with its result the wraps and spans `translate`
/// found and pinned meanwhile on this thread.
pub(crate) fn collecting<R>(f: impl FnOnce() -> R) -> (R, Pins) {
    let mut pins = Pins::default();
    let r = collecting_into(&mut pins, f);
    (r, pins)
}

/// Runs `f`, pinning wraps and spans `translate` finds directly into `pins`
/// so handles already pinned by the current segment skip `PIN_STATE` entirely.
pub(crate) fn collecting_into<R>(pins: &mut Pins, f: impl FnOnce() -> R) -> R {
    struct Guard<'a> {
        dst: &'a mut Pins,
        outer: Option<Pins>,
    }
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if let Some(p) = SINK.with(|s| std::mem::replace(&mut *s.borrow_mut(), self.outer.take())) {
                *self.dst = p;
            }
        }
    }
    let taken = std::mem::take(pins);
    let outer = SINK.with(|s| s.borrow_mut().replace(taken));
    let _guard = Guard { dst: pins, outer };
    f()
}

fn note_miss() {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.had_miss = true;
        }
    });
}

/// mac (`METAL_WRAP_EPOCHS`): a root view of this `collecting` scope found its
/// memory to end at `end`, below the range it may span (`Pins::short_root_ends`).
fn note_short_root(end: usize) {
    if !wrap_epochs() {
        return;
    }
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.short_root_ends.insert(end);
        }
    });
}

/// Pins `handle` for this `collecting` scope; `wrap_id`: the instance id of the wrap or
/// span it was found as (`Pins::wrap_ids`, with `METAL_WRAP_EPOCHS`).
fn collect(handle: super::Handle, wrap_id: u64) {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            if wrap_id != 0 && wrap_epochs() {
                pins.wrap_ids.insert(wrap_id);
            }
            if pins.handles.insert(handle) {
                let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
                let state = state.get_or_insert_with(PinState::default);
                *state.counts.entry(handle).or_default() += 1;
            }
        }
    });
}

/// Each present's frame and the serial submitted by then, oldest first.
static PRESENTS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

/// Page-table ids removed from unmapped wraps whose GPU work has not yet
/// completed: freed once their submission token has finished on the GPU so no
/// in-flight shader can read a reused pair slot.
static DEFERRED_IDS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

/// From macbox 7a267fdc: page-table pair ids from evicted spans whose GPU work has not yet
/// finished: kept live in the GPU page table until their token completes, then unmapped
/// and freed together so in-flight draws never read a zeroed pair slot.
static DEFERRED_UNMAP_PAIRS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

fn drain_deferred_ids() {
    super::queue::advance_finished_tokens();
    let mut ready = Vec::new();
    {
        let mut q = DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                ready.extend(ids);
            }
        }
    }
    let mut unmap_ready = Vec::new();
    {
        let mut q = DEFERRED_UNMAP_PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                unmap_ready.extend(ids);
            }
        }
    }
    for id in unmap_ready {
        if super::pages::unmap_pair(id) {
            ready.push(id);
        }
    }
    if !ready.is_empty() {
        super::pages::free_ids(&ready);
    }
}

/// Once a frame: releases what went [`GRAVE_FRAMES`] frames or more before
/// a frame whose submitted work the GPU has run (it runs frames behind:
/// waiting for all of it to be done, the grave never emptied).
pub(crate) fn reap(frame: u64, last_serial: u64) {
    // mac: every 15 frames as before, every 30 with `METAL_EVICT` (macbox 25076a81).
    if frame > 0 && frame.is_multiple_of(super::texture::evict_every()) {
        super::texture::evict_unused(frame);
    }
    let Some(m) = super::metal() else { return };
    let done = m.completed();
    drain_deferred_ids();
    // mac (`METAL_SPAN_EVICT`, from macbox 7a267fdc): every 30 frames.
    if frame > 0 && frame.is_multiple_of(30) && span_evict() {
        evict_cold_spans(frame);
    }
    // The newest present whose work has all run.
    let mut finished = None;
    {
        let mut presents = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        presents.push_back((frame, last_serial));
        while presents.front().is_some_and(|&(_, serial)| serial <= done) {
            finished = presents.pop_front().map(|(f, _)| f);
        }
    }
    let Some(finished) = finished else { return };
    let mut popped = Vec::new();
    {
        let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
        while grave.front().is_some_and(|&(at, _)| at + GRAVE_FRAMES <= finished) {
            if let Some((_, item)) = grave.pop_front() {
                popped.push(item);
            }
        }
    }
    if popped.is_empty() {
        return;
    }
    let mut objects = Vec::new();
    let mut memories = Vec::new();
    for item in popped {
        match item {
            Gone::Object(h) => objects.push(h),
            Gone::Memory(at) => memories.push(at),
        }
    }
    // Never release a handle that is still pinned; move it to `buried` so
    // it returns to the grave once its last pin drops.
    if !objects.is_empty() {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        objects.retain(|&h| {
            if state.counts.contains_key(&h) {
                state.buried.insert(h);
                false
            } else {
                true
            }
        });
    }
    for handle in objects {
        m.release(handle);
    }
    for at in memories {
        // SAFETY: memory of ours, no longer read.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(at as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    }
}

/// Waits for the GPU to finish the work submitted so far, however long it
/// takes: the title reuses unmapped pages for its own data, so work still
/// to run there would write over it. Stops early only once the GPU has failed
/// a command buffer since it began (a queue in an error state may not move).
fn wait_for_gpu() {
    wait_for_serial(super::queue::pending_token());
}

/// Waits until the GPU has finished submission token `token` (with the same
/// error-state bailout as [`wait_for_gpu`]).
pub(crate) fn wait_for_serial(token: u64) {
    let Some(serial) = super::queue::serial_for_token(token) else { return };
    let Some(m) = super::metal() else { return };
    if m.completed() >= serial {
        super::queue::advance_finished_tokens();
        return;
    }
    let (started, errors) = (std::time::Instant::now(), m.errors());
    while m.completed() < serial {
        if m.errors() > 0 {
            // Once Metal enters an error state, encodeSignalEvent does not fire
            // on ignored command buffers even though completion handlers still
            // advance `m.completed()`. Avoid stalling 2 s per unmap.
            std::thread::sleep(std::time::Duration::from_millis(1));
            if m.errors() != errors || started.elapsed() > std::time::Duration::from_millis(200) {
                break;
            }
            continue;
        }
        if m.wait(serial, std::time::Duration::from_secs(2)) >= serial {
            break;
        }
        if m.errors() != errors {
            break;
        }
    }
    super::queue::advance_finished_tokens();
    let waited = started.elapsed();
    if waited > std::time::Duration::from_secs(2) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 10 {
            tracing::warn!(ms = waited.as_secs_f64() * 1e3, "metal: an unmapping waited over 2 s for the GPU");
        }
    }
}

#[derive(Default)]
struct Removed {
    any_unmapped: bool,
    /// True if any removed wrap or span was ever handed out via `translate`
    /// or exposed in a page table, so in-flight GPU work may still access its
    /// physical pages or page-table id.
    needs_wait: bool,
    wraps: Vec<Wrap>,
    ids: Vec<u32>,
    views: Vec<Handle>,
}

impl Removed {
    fn is_empty(&self) -> bool {
        !self.any_unmapped && self.wraps.is_empty() && self.ids.is_empty() && self.views.is_empty()
    }
}

fn finish_removed(removed: Removed) {
    // Wait for every command buffer submitted before removal only when a
    // removed wrap/span was ever exposed to GPU work (`translate` or page table).
    // Wraps that were never referenced by the GPU (e.g. CPU-detiled textures
    // and unused streaming pages) cannot be touched by in-flight commands.
    if removed.needs_wait {
        wait_for_gpu();
    }
    super::pages::free_ids(&removed.ids);
    for v in removed.views {
        bury_view(v);
    }
    for w in &removed.wraps {
        bury_wrap(w);
    }
}

pub(crate) fn unwrap(at: usize, len: usize) {
    if super::metal().is_none() {
        return;
    }
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        remove_in(&mut map, at, len)
    };
    if !removed.is_empty() {
        // The title gives the pages to other data once its unmapping returns:
        // remove first so no newly submitted work can resolve them, then drain
        // everything already submitted before returning.
        finish_removed(removed);
    }
}

/// Unmaps a physical-section-backed view without draining the GPU pipeline:
/// its backing `MetalPhysicalHeap` buffer stays live and resident until freed,
/// page-table ids are deferred until in-flight work finishes, and the caller
/// records the returned serial so any later reuse of the same physical page
/// waits only if that serial is still running.
pub(crate) fn unwrap_deferred(at: usize, len: usize) -> Option<u64> {
    super::metal()?;
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        remove_in(&mut map, at, len)
    };
    finish_deferred_removed(removed)
}

/// What [`unwrap_deferred`] does with what it removed (for [`unwrap_deferred_batch`] too):
/// the token later work must wait for, if any of it was exposed to the GPU.
fn finish_deferred_removed(removed: Removed) -> Option<u64> {
    if removed.is_empty() {
        return None;
    }
    let wait_token = if removed.needs_wait {
        // Lock-free FIFO token: never stalls the streaming thread on `flush_submits()`.
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            super::pages::free_ids(&removed.ids);
            None
        } else {
            if !removed.ids.is_empty() {
                DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, removed.ids));
            }
            Some(token)
        }
    } else {
        super::pages::free_ids(&removed.ids);
        None
    };
    for v in removed.views {
        bury_view(v);
    }
    for w in &removed.wraps {
        bury_wrap(w);
    }
    wait_token
}

/// From macbox 7a267fdc: sorts and coalesces overlapping or adjacent `(start, len)` ranges
/// into minimal disjoint `[start, end)` intervals.
fn coalesce_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut intervals: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|&(at, len)| {
            let end = at.saturating_add(len.max(1));
            (end > at).then_some((at, end))
        })
        .collect();
    if intervals.len() <= 1 {
        return intervals;
    }
    intervals.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        match merged.last_mut() {
            Some((_, last_e)) if s <= *last_e => *last_e = (*last_e).max(e),
            _ => merged.push((s, e)),
        }
    }
    merged
}

/// From macbox 7a267fdc (`METAL_UNMAP_BATCH`): [`unwrap_deferred`] for an
/// `XMemUnmap` spanning many physical-page views (`ranges`: start and length of each):
/// acquires `BUILDING.write`, `WRAPS.write`, and `SPANS.write` once across all coalesced
/// intervals instead of once per view. The token covers every view.
pub(crate) fn unwrap_deferred_batch(ranges: &[(usize, usize)]) -> Option<u64> {
    if ranges.is_empty() {
        return None;
    }
    if ranges.len() == 1 {
        let (at, len) = ranges[0];
        return unwrap_deferred(at, len);
    }
    super::metal()?;
    let intervals = coalesce_ranges(ranges);
    if intervals.is_empty() {
        return None;
    }
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        remove_intervals_in(&mut map, &intervals)
    };
    finish_deferred_removed(removed)
}

/// From macbox 7a267fdc: [`remove_in`] for several disjoint `[start, end)` intervals at
/// once, sorted (there `remove_in` is this with one interval; here it stays as it was, and
/// this serves [`unwrap_deferred_batch`] alone). Wraps go in rising order of address.
fn remove_intervals_in(map: &mut BTreeMap<usize, Wrap>, intervals: &[(usize, usize)]) -> Removed {
    // mac: the callers hold `BUILDING` for writing (`wrap_cache_keep`).
    WRAPS_REMOVED.fetch_add(1, Ordering::Release);
    let mut removed = Removed::default();
    // mac (`METAL_WRAP_EPOCHS`): what goes and counts `MOVE_EPOCH`, by instance id.
    let noting = wrap_epochs();
    let mut gone_ids: Vec<u64> = Vec::new();
    // Spans over any of the intervals go first (with their typed views).
    {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        let mut gone: Vec<(usize, usize)> = Vec::new();
        for &(at, end) in intervals {
            let lo = at.saturating_sub(max_len);
            gone.extend(spans.range((lo, 0)..(end, 0)).filter(|&(&(s, l), _)| s + l > at).map(|(&k, _)| k));
        }
        gone.sort_unstable();
        gone.dedup();
        for key in gone {
            if let Some(w) = spans.remove(&key) {
                removed.any_unmapped = true;
                removed.needs_wait = true;
                if noting {
                    gone_ids.push(w.wrap_id);
                }
                if let Some(id) = w.id
                    && super::pages::unmap_pair(id)
                {
                    removed.ids.push(id);
                }
                removed.views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if w.owned {
                    removed.wraps.push(w);
                }
            }
        }
    }
    // Wraps never overlap: collect all wraps overlapping any interval.
    let mut overlapping: Vec<usize> = Vec::new();
    for &(at, end) in intervals {
        overlapping.extend(
            map.range(..end)
                .rev()
                .take_while(|&(&start, w)| start + w.len > at)
                .map(|(&start, _)| start),
        );
    }
    overlapping.sort_unstable();
    overlapping.dedup();
    for start in overlapping {
        if let Some(w) = map.remove(&start) {
            removed.any_unmapped = true;
            let mut exposed = false;
            if let Some(id) = w.id {
                let left = &*map;
                let (live, was_exposed) =
                    super::pages::unmap(id, start as u64, w.len as u64, |lo, hi| most_of(left, lo as usize, hi as usize));
                if live {
                    removed.ids.push(id);
                }
                exposed = was_exposed;
            }
            let views = crate::descriptor::metal::wrap_gone(w.wrap_id);
            let touched = w.touched.load(Ordering::Acquire);
            if touched || exposed || !views.is_empty() {
                removed.needs_wait = true;
                if noting {
                    gone_ids.push(w.wrap_id);
                }
            }
            removed.views.extend(views);
            let w_len = w.len;
            if w.owned {
                removed.wraps.push(w);
            }
            WRAPPED.fetch_sub(w_len as u64, Ordering::Relaxed);
        }
    }
    if removed.needs_wait {
        MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    note_removed_wraps(&gone_ids);
    removed
}

fn remove_in(map: &mut BTreeMap<usize, Wrap>, at: usize, len: usize) -> Removed {
    // mac: the callers hold `BUILDING` for writing (`wrap_cache_keep`).
    WRAPS_REMOVED.fetch_add(1, Ordering::Release);
    let mut removed = Removed::default();
    // mac (`METAL_WRAP_EPOCHS`): what goes and counts `MOVE_EPOCH`, by instance id.
    let noting = wrap_epochs();
    let mut gone_ids: Vec<u64> = Vec::new();
    // Spans over any of it go first (with their typed views).
    {
        let end = at.saturating_add(len.max(1));
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        let lo = at.saturating_sub(max_len);
        let gone: Vec<(usize, usize)> = spans.range((lo, 0)..(end, 0)).filter(|&(&(s, l), _)| s + l > at).map(|(&k, _)| k).collect();
        for key in gone {
            if let Some(w) = spans.remove(&key) {
                removed.any_unmapped = true;
                removed.needs_wait = true;
                if noting {
                    gone_ids.push(w.wrap_id);
                }
                if let Some(id) = w.id
                    && super::pages::unmap_pair(id)
                {
                    removed.ids.push(id);
                }
                removed.views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if w.owned {
                    removed.wraps.push(w);
                }
            }
        }
    }
    // Wraps never overlap: walking back from the end, the ones that reach
    // past `at` come first, and the first that ends before it ends the run.
    let end = at.saturating_add(len);
    let overlapping: Vec<usize> =
        map.range(..end).rev().take_while(|&(&start, w)| start + w.len > at).map(|(&start, _)| start).collect();
    for start in overlapping {
        if let Some(w) = map.remove(&start) {
            removed.any_unmapped = true;
            let mut exposed = false;
            if let Some(id) = w.id {
                let left = &*map;
                let (live, was_exposed) =
                    super::pages::unmap(id, start as u64, w.len as u64, |lo, hi| most_of(left, lo as usize, hi as usize));
                if live {
                    removed.ids.push(id);
                }
                exposed = was_exposed;
            }
            let views = crate::descriptor::metal::wrap_gone(w.wrap_id);
            let touched = w.touched.load(Ordering::Acquire);
            if touched || exposed || !views.is_empty() {
                removed.needs_wait = true;
                if noting {
                    gone_ids.push(w.wrap_id);
                }
            }
            removed.views.extend(views);
            let w_len = w.len;
            if w.owned {
                removed.wraps.push(w);
            }
            WRAPPED.fetch_sub(w_len as u64, Ordering::Relaxed);
        }
    }
    if removed.needs_wait {
        MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    note_removed_wraps(&gone_ids);
    removed
}

/// The wrap holding most of `[lo, hi)`: its page-table id and the bytes it
/// holds there.
fn most_of(map: &BTreeMap<usize, Wrap>, lo: usize, hi: usize) -> Option<(u32, u32)> {
    map.range(..hi)
        .rev()
        .take_while(|&(&start, w)| start + w.len > lo)
        .filter_map(|(&start, w)| Some((w.id?, ((start + w.len).min(hi) - start.max(lo)) as u32)))
        .max_by_key(|&(_, bytes)| bytes)
}

/// (bytes wrapped now, wraps, wraps refused, ranges past their wrap,
/// lookups outside every wrap) so far.
pub(crate) fn counts() -> (u64, usize, u64, u64, u64) {
    let wraps = WRAPS.read().unwrap_or_else(|e| e.into_inner()).len();
    (
        WRAPPED.load(Ordering::Relaxed),
        wraps,
        REFUSED.load(Ordering::Relaxed),
        CROSSINGS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed),
    )
}

/// From macbox 7a267fdc: whether no wrap in `WRAPS` overlaps `[lo, hi)`.
pub(crate) fn range_unwrapped(lo: usize, hi: usize) -> bool {
    if lo >= hi {
        return true;
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    !has_overlap(&map, lo, hi - lo)
}

/// From macbox 68188b2a: the parts of `[lo, hi)` wraps in `WRAPS` cover, in order and
/// joined where they touch, from one look under the lock: a texture refresh asks about
/// every written page and every subresource of a texture (`METAL_ZERO_COPY`),
/// which took the lock once each ([`range_unwrapped`]).
pub(crate) fn wrapped_spans_in(lo: usize, hi: usize) -> Vec<(usize, usize)> {
    if lo >= hi {
        return Vec::new();
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    wrapped_spans_of(&map, lo, hi)
}

/// [`wrapped_spans_in`] for the wraps in `map` (disjoint, as `WRAPS` holds them).
fn wrapped_spans_of(map: &BTreeMap<usize, Wrap>, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    if lo >= hi {
        return out;
    }
    // The wrap that starts before `lo` and reaches into the range, if any, comes first.
    let start_key = map
        .range(..=lo)
        .next_back()
        .filter(|&(s, w)| s.saturating_add(w.len) > lo)
        .map_or(lo, |(&s, _)| s);
    for (&s, w) in map.range(start_key..hi) {
        let (a, b) = (s.max(lo), s.saturating_add(w.len).min(hi));
        if a >= b {
            continue;
        }
        match out.last_mut() {
            Some((_, end)) if a <= *end => *end = (*end).max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// From macbox 7a267fdc (its `debug_stats`): `WRAPS` and `SPANS` by kind: wraps that own
/// their Metal buffer and wraps that are slices of a section's; spans with a wrap of their
/// own that root views use (how many of them in the last 10 frames) and that buffers use,
/// and virtual spans (a run of slices of one section).
fn wrap_stats() -> String {
    let (mut wo_c, mut wo_b, mut ws_c, mut ws_b) = (0u64, 0u64, 0u64, 0u64);
    {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        for w in map.values() {
            if w.owned {
                wo_c += 1;
                wo_b += w.len as u64;
            } else {
                ws_c += 1;
                ws_b += w.len as u64;
            }
        }
    }
    let (mut sr_c, mut sr_b, mut sr_hot, mut sb_c, mut sb_b, mut sv_c) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let now = crate::frame::current();
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        for w in spans.values() {
            if !w.owned {
                sv_c += 1;
            } else if w.id.is_some() {
                sr_c += 1;
                sr_b += w.len as u64;
                if now.saturating_sub(w.last_used.load(Ordering::Relaxed)) <= 10 {
                    sr_hot += 1;
                }
            } else {
                sb_c += 1;
                sb_b += w.len as u64;
            }
        }
    }
    format!(
        "wraps_own={wo_c}({}M) wraps_slice={ws_c}({}M) spans_root={sr_c}({}M hot10={sr_hot}) spans_buf={sb_c}({}M) spans_virt={sv_c}",
        wo_b >> 20,
        ws_b >> 20,
        sr_b >> 20,
        sb_b >> 20
    )
}

/// mac: `METAL_WRAP_STATS=1`, a log only: with each Metal frame summary one line of
/// the wraps and spans by kind ([`wrap_stats`]; it walks every wrap), the spans made over
/// more than the run asked for (`METAL_SPAN_COALESCE`) and the spans given up
/// (`METAL_SPAN_EVICT`) since the last line.
pub(crate) fn log_wraps() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::switch::on("METAL_WRAP_STATS")) {
        return;
    }
    tracing::info!(
        "metal wraps: {}; since the last line {} spans coalesced, {} spans given up",
        wrap_stats(),
        SPANS_COALESCED.swap(0, Ordering::Relaxed),
        SPANS_EVICTED.swap(0, Ordering::Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// mac (`METAL_WRAP_CACHE_KEEP`): a guard starts from the cache's entries only
    /// with the switch and while no wrap was removed since they were emptied; a new cache
    /// never stands (the count of removals starts above a new cache's 0 and only rises).
    #[test]
    fn a_kept_wrap_cache_stands_until_a_wrap_is_removed() {
        assert!(!wrap_cache_stands(false, 5, 5), "without the switch: emptied at every guard");
        assert!(wrap_cache_stands(true, 5, 5));
        assert!(!wrap_cache_stands(true, 5, 6), "a wrap was removed since");
        let now = WRAPS_REMOVED.load(Ordering::Acquire);
        assert!(now >= 1);
        assert!(!wrap_cache_stands(true, WrapCache::new().removed, now), "a new cache");
    }

    fn map(wraps: &[(usize, usize, u64)]) -> BTreeMap<usize, Wrap> {
        wraps
            .iter()
            .map(|&(at, len, gpu)| {
                (
                    at,
                    Wrap {
                        len,
                        handle: at as u64,
                        base_offset: 0,
                        gpu,
                        id: Some(at as u32 >> 16),
                        wrap_id: at as u64,
                        owned: true,
                        touched: AtomicBool::new(false),
                        last_used: AtomicU64::new(0),
                    },
                )
            })
            .collect()
    }

    #[test]
    fn an_address_finds_its_wrap_its_offset_and_what_is_left() {
        let m = map(&[(0x1_0000, 0x2_0000, 0x9000_0000), (0x5_0000, 0x1_0000, 0x7000_0000)]);
        assert_eq!(
            find(&m, 0x1_8000),
            Some(Place {
                handle: 0x1_0000,
                offset: 0x8000,
                wrap_offset: 0x8000,
                gpu: 0x9000_8000,
                left: 0x1_8000,
                id: Some(1),
                wrap_id: 0x1_0000,
            })
        );
        assert_eq!(find(&m, 0x5_0000).map(|p| p.gpu), Some(0x7000_0000));
        assert_eq!(find(&m, 0x3_0000), None, "past the first wrap's end");
        assert_eq!(find(&m, 0x8000), None, "before every wrap");
    }

    /// `METAL_HEAP_REGION_WRAPS`: the wrapped memory from an address ends with its
    /// wrap, or as far as asked with the wraps that follow it with no gap; no wrap, no answer.
    #[test]
    fn wrapped_memory_runs_to_the_first_gap_or_as_far_as_asked() {
        let m = map(&[(0x1_0000, 0x1_0000, 0), (0x2_0000, 0x1_0000, 0), (0x3_0000, 0x2_0000, 0), (0x6_0000, 0x1_0000, 0)]);
        assert_eq!(run_end_in(&m, 0x1_8000, 0x1_9000), Some(0x2_0000), "its own wrap holds what is asked");
        assert_eq!(run_end_in(&m, 0x1_8000, 0x2_0000), Some(0x2_0000), "asked to the wrap's end");
        assert_eq!(run_end_in(&m, 0x1_8000, 0x2_0001), Some(0x3_0000), "one wrap on");
        assert_eq!(run_end_in(&m, 0x1_8000, 0x7_0000), Some(0x5_0000), "to the gap, not past it");
        assert_eq!(run_end_in(&m, 0x1_0000, 0), Some(0x2_0000), "nothing asked past it");
        assert_eq!(run_end_in(&m, 0x5_0000, 0x6_0000), None, "in the gap");
        assert_eq!(run_end_in(&m, 0x8000, 0x1_0000), None, "before every wrap");
        assert_eq!(run_end_in(&m, 0x6_ffff, 0x9_0000), Some(0x7_0000), "the last wrap");
    }

    /// `METAL_WRAP_EPOCHS`: a ring answers for what was noted since an entry it
    /// still keeps, and says yes once an entry since then was written over.
    #[test]
    fn a_ring_keeps_its_last_entries_by_number() {
        let mut ring = Ring { epoch: 1, entries: [(0, 0u64); RING] };
        assert!(!ring.any_since(1, |_| true), "nothing noted yet");
        let first = ring.note(7);
        assert_eq!(first, 2);
        assert!(ring.any_since(1, |what| what == 7));
        assert!(!ring.any_since(1, |what| what == 8));
        assert!(!ring.any_since(first, |_| true), "nothing since its own entry");
        for what in 100..100 + RING as u64 - 1 {
            ring.note(what);
        }
        // `RING` entries since entry 1: all kept still.
        assert!(!ring.any_since(1, |what| what == 8));
        assert!(ring.any_since(1, |what| what == 100 + RING as u64 - 2), "the newest");
        ring.note(9);
        assert!(ring.any_since(1, |_| false), "entry 2 was written over: no answer but yes");
        assert!(!ring.any_since(first, |what| what == 7), "entry 2 is not among those since it");
        assert!(ring.any_since(first, |what| what == 9));
    }

    /// From macbox 60c3ac4c (its test of `segment_valid`), the rule with
    /// `METAL_WRAP_EPOCHS`: other wraps
    /// going, and wraps landing where none of its root views ended, leave a segment as it
    /// is; one of its own wraps going, or a wrap landing at the end of one of its short
    /// root views, does not. (The ids and addresses are none a real wrap has.)
    #[test]
    fn a_segment_stands_until_a_wrap_of_its_own_goes_or_a_short_root_view_can_grow() {
        let ours = [u64::MAX - 101, u64::MAX - 202];
        let counts = || (UNMAP_EPOCH.load(Ordering::Acquire), GROW_EPOCH.load(Ordering::Acquire));
        let (unmap, grow) = counts();
        let mut pins = Pins::default();
        pins.wrap_ids.extend(ours);
        assert!(segment_stands(&pins, unmap, grow), "nothing went");

        removed_noted(&[u64::MAX - 1, u64::MAX - 2]);
        assert!(segment_stands(&pins, unmap, grow), "wraps of others went");

        pins.short_root_ends.insert(usize::MAX - 0x4000_0000);
        grown_noted(usize::MAX - 0x8000_0000);
        assert!(segment_stands(&pins, unmap, grow), "a wrap landed elsewhere");
        grown_noted(usize::MAX - 0x4000_0000);
        assert!(!segment_stands(&pins, unmap, grow), "a wrap landed where a root view of its ended");
        pins.short_root_ends.clear();
        assert!(segment_stands(&pins, unmap, grow), "with no short root view, what lands is nothing to it");

        let (unmap, grow) = counts();
        assert!(segment_stands(&pins, unmap, grow));
        removed_noted(&[ours[1]]);
        assert!(!segment_stands(&pins, unmap, grow), "a wrap of its own went");
        // A segment recorded after that has none of it against it.
        let (unmap, grow) = counts();
        assert!(segment_stands(&pins, unmap, grow));
        // A segment with no command, or with a miss, is never taken as it is.
        assert!(!segment_valid(&pins, 0, grow));
        pins.had_miss = true;
        assert!(!segment_valid(&pins, unmap, grow));
    }

    /// `METAL_SPAN_CACHE` (macbox 68188b2a's cache test, for this cache): a kept
    /// range gives the place of any range inside it, with whether it is one wrap or a span;
    /// an empty entry and a range that runs past it give none.
    #[test]
    fn a_kept_range_places_what_lies_inside_it_and_says_what_it_is() {
        let wrap = CachedWrap {
            start: 0x1000_0000,
            end: 0x1001_0000,
            base_offset: 0x40,
            base_gpu: 0x9000_0000,
            handle: 1,
            id: Some(1),
            wrap_id: 11,
            is_single: true,
        };
        let span = CachedWrap { start: 0x1020_0000, end: 0x1024_0000, base_gpu: 0x2000, handle: 2, id: None, wrap_id: 22, ..CachedWrap::default() };
        let (place, single) = wrap.place(0x1000_0400, 0x1000_0500).expect("inside");
        assert!(single);
        assert_eq!(
            place,
            Place { handle: 1, offset: 0x440, wrap_offset: 0x400, gpu: 0x9000_0400, left: 0xfc00, id: Some(1), wrap_id: 11 }
        );
        assert_eq!(span.place(0x1021_0800, 0x1023_0000).map(|(p, single)| (p.gpu, p.left, p.wrap_id, single)), Some((0x1_2800, 0x2_f800, 22, false)));
        assert_eq!(wrap.place(0x1000_ff00, 0x1001_0001), None, "runs past it");
        assert_eq!(wrap.place(0x0fff_ffff, 0x1000_0010), None, "starts before it");
        assert_eq!(CachedWrap::default().place(0, 0), None, "an empty entry");
    }

    #[test]
    fn a_page_goes_to_the_wrap_holding_most_of_it() {
        let m = map(&[(0x1_0000, 0x1_8000, 0), (0x2_c000, 0x4000, 0), (0x3_0000, 0x1_0000, 0)]);
        assert_eq!(most_of(&m, 0x2_0000, 0x3_0000), Some((0x1, 0x8000)), "32 KiB of the page beats 16 KiB");
        assert_eq!(most_of(&m, 0x3_0000, 0x4_0000), Some((0x3, 0x1_0000)));
        assert_eq!(most_of(&m, 0x5_0000, 0x6_0000), None);
    }

    #[test]
    fn a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one() {
        let name = "a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: three contiguous 64 KiB pages we wrap separately.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        for k in 0..3 {
            wrap(base + (k << 16), 1 << 16);
        }
        let short = translate(base as u64, 2 << 16).expect("2-page span");
        let long = translate(base as u64, 3 << 16).expect("3-page span");
        assert_ne!(short.handle, long.handle, "longer range made a second span");
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(spans.contains_key(&(base, 2 << 16)), "shorter span stays tracked");
            assert!(spans.contains_key(&(base, 3 << 16)), "longer span is tracked");
        }
        unwrap(base, 3 << 16);
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(!spans.contains_key(&(base, 2 << 16)), "shorter span removed on unwrap");
            assert!(!spans.contains_key(&(base, 3 << 16)), "longer span removed on unwrap");
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps() {
        let name = "metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        if !crate::watch::rosetta() {
            println!("SKIPPED {name}: requires Rosetta mach_vm_remap");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        let heap = crate::alias::MetalPhysicalHeap::new(4 * PAGE).expect("MetalPhysicalHeap");
        // SAFETY: fresh 4-page VA range to remap onto `heap`.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: fresh output buffer to receive GPU blit.
        let dst = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(dst, 0);
        wrap(dst, 4 * PAGE);

        for k in 0..4 {
            // SAFETY: `base + k * PAGE` is our committed view, `heap` outlives it.
            assert!(unsafe { heap.alias_view(base + k * PAGE, k * PAGE, PAGE) }, "alias_view page {k}");
            let (handle, off, gpu) = heap.slice(k * PAGE);
            wrap_slice(base + k * PAGE, PAGE, handle, off, gpu);
            // Write distinct sentinel into each page through title VA.
            // SAFETY: inside `base`.
            unsafe { ((base + k * PAGE) as *mut u32).write_volatile(0xa500_0000 | k as u32) };
        }

        // Translating across all 4 contiguous slices of one section must coalesce
        // into a virtual span without creating a new Metal buffer wrap.
        let whole = translate(base as u64, (4 * PAGE) as u64).expect("coalesced virtual span");
        assert!(
            SPANS.read().unwrap().get(&(base, 4 * PAGE)).is_some_and(|w| !w.owned),
            "virtual span must not create an owned Metal span"
        );
        let (sec_handle, _, sec_gpu) = heap.slice(0);
        assert_eq!(whole.handle, sec_handle);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.gpu, sec_gpu);
        assert_eq!(whole.left, 4 * PAGE);

        // GPU blit from the coalesced virtual span must see CPU writes across all 4 pages.
        let dst_place = translate(dst as u64, (4 * PAGE) as u64).expect("dst wrap");
        let mut s = super::super::Stream::default();
        s.copy((whole.handle, whole.offset), (dst_place.handle, dst_place.offset), (4 * PAGE) as u64);
        let serial = m.submit(&mut s).expect("submit blit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for k in 0..4 {
            // SAFETY: inside `dst`, GPU finished.
            let got = unsafe { ((dst + k * PAGE) as *const u32).read_volatile() };
            assert_eq!(got, 0xa500_0000 | k as u32, "page {k} GPU readback mismatch");
        }

        // Unmapping page 0 must remove page 0 and the virtual span, while leaving
        // page 1..3 intact and still readable on the GPU.
        let p1_before = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 before");
        unwrap(base, PAGE);
        assert!(translate(base as u64, PAGE as u64).is_none(), "page 0 unmapped");
        let p1_after = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 stays mapped");
        assert_eq!(p1_after.wrap_id, p1_before.wrap_id, "page 1 wrap_id preserved");
        assert_eq!(p1_after.offset, PAGE as u64);
        assert_eq!(p1_after.wrap_offset, 0, "slice wrap_offset is relative to slice start, not section");

        // Detaching page 0 via `metal_detach_view` replaces it with zeroed private
        // pages without disturbing the backing Metal heap or sibling page 1.
        // SAFETY: `base..base + PAGE` is inside our committed allocation.
        assert!(unsafe { crate::alias::metal_detach_view(base, PAGE) }, "metal_detach_view");
        // SAFETY: `base`, `base + PAGE`, and `heap.cpu_address()` are live readable memory.
        unsafe {
            assert_eq!((base as *const u32).read_volatile(), 0, "detached page is zeroed");
            (base as *mut u32).write_volatile(0xdead_beef);
            assert_eq!((heap.cpu_address() as *const u32).read_volatile(), 0xa500_0000, "heap isolated after detach");
            assert_eq!(((base + PAGE) as *const u32).read_volatile(), 0xa500_0001, "sibling page still aliased");
        }

        unwrap(base + PAGE, 3 * PAGE);
        unwrap(dst, 4 * PAGE);
        drop(heap);
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            VirtualFree(dst as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn has_overlap_detects_partial_and_exact_overlaps_but_not_adjacent() {
        let m = map(&[(0x2_0000, 0x2_0000, 0), (0x6_0000, 0x1_0000, 0)]);
        assert!(!has_overlap(&m, 0x1_0000, 0x1_0000), "adjacent before");
        assert!(!has_overlap(&m, 0x4_0000, 0x2_0000), "exact gap between wraps");
        assert!(!has_overlap(&m, 0x7_0000, 0x1_0000), "adjacent after");
        assert!(has_overlap(&m, 0x1_0000, 0x2_0000), "overlaps start");
        assert!(has_overlap(&m, 0x3_0000, 0x2_0000), "overlaps end");
        assert!(has_overlap(&m, 0x2_0000, 0x1_0000), "inside wrap");
        assert!(has_overlap(&m, 0x1_0000, 0x8_0000), "covers all wraps");
    }

    #[test]
    fn wrapped_spans_are_cut_to_the_range_and_joined_where_wraps_touch() {
        let m = map(&[(0x2_0000, 0x2_0000, 0), (0x4_0000, 0x1_0000, 0), (0x8_0000, 0x1_0000, 0)]);
        assert_eq!(wrapped_spans_of(&m, 0x1_0000, 0xa_0000), vec![(0x2_0000, 0x5_0000), (0x8_0000, 0x9_0000)]);
        assert_eq!(wrapped_spans_of(&m, 0x3_0000, 0x8_8000), vec![(0x3_0000, 0x5_0000), (0x8_0000, 0x8_8000)], "cut at both ends");
        assert_eq!(wrapped_spans_of(&m, 0x5_0000, 0x8_0000), vec![], "the gap between wraps");
        assert_eq!(wrapped_spans_of(&m, 0x9_0000, 0xa_0000), vec![], "past the last wrap");
        assert_eq!(wrapped_spans_of(&m, 0x4_0000, 0x4_0000), vec![], "an empty range");
        // As `has_overlap` answers, for every range of whole pages around the wraps.
        for lo in (0..0xb).map(|p| p << 16) {
            for hi in ((lo >> 16) + 1..0xc).map(|p| p << 16) {
                assert_eq!(wrapped_spans_of(&m, lo, hi).is_empty(), !has_overlap(&m, lo, hi - lo), "{lo:#x}..{hi:#x}");
            }
        }
    }

    #[test]
    fn coalesce_ranges_merges_adjacent_and_overlapping_views() {
        let out = coalesce_ranges(&[
            (0x3_0000, 0x1_0000),
            (0x1_0000, 0x1_0000),
            (0x2_0000, 0x1_0000),
            (0x8_0000, 0x2_0000),
            (0x9_0000, 0x2_0000),
        ]);
        assert_eq!(out, vec![(0x1_0000, 0x4_0000), (0x8_0000, 0xb_0000)]);
    }

    #[test]
    fn select_evictable_spans_picks_subsumed_and_oldest_cold_owned_spans() {
        let entries = [
            // Subsumed owned span (covered by 0x1000..+0x4000), age 10 >= 4 -> evict.
            (0x1000, 0x2000, true, 190),
            // Enclosing owned span (fresh), age 1 -> keep.
            (0x1000, 0x4000, true, 199),
            // Subsumed virtual span, age 10 < 30 -> keep; age 40 >= 30 -> evict.
            (0x2000, 0x1000, false, 190),
            (0x3000, 0x1000, false, 160),
            // Cold standalone owned spans exceeding byte limit (0x1000 each, limit 0x5000).
            (0x10_0000, 0x2000, true, 10),
            (0x20_0000, 0x2000, true, 15),
            (0x30_0000, 0x2000, true, 195), // fresh (< min_age 180) -> keep
        ];
        let picked = select_evictable_spans(&entries, 200, 180, 0x5000, 10, 64);
        assert_eq!(picked, vec![(0x1000, 0x2000), (0x3000, 0x1000), (0x10_0000, 0x2000), (0x20_0000, 0x2000)]);
    }
}
