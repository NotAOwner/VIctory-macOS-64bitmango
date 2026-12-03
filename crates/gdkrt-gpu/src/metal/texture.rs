//! mac: title textures as Metal textures (`GPU=metal`).
//!
//! One Metal texture per texture memory (`crate::resource::memory_key`), as
//! the D3D12 path has one host texture per memory: title textures at the
//! same memory with the same shape share it, each viewing it in its own
//! format. Render targets, depth targets and textures shaders write live
//! on the GPU only. What the title writes into a texture's memory itself
//! (streamed pages, glyph atlases) is detiled from its console layout into
//! staging memory of ours, wrapped for the GPU, and copied in by a blit:
//! at first use, and again when the memory changed ([`MetalTexture::refresh`],
//! looked at once a frame): as the write watch says (`crate::watch`, as the
//! D3D12 path's staging asks it), which costs nothing while nobody writes,
//! else, for memory it does not track, as a sampled checksum says.
//!
//! shortcut: textures are kept for the run; a change the sampled checksum
//! misses (untracked memory) is not uploaded.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use rayon::prelude::*;

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::format::{self, mtl};
use super::{Handle, Object, Stream, TextureArgs, ViewArgs};
use crate::object::This;
use crate::resource::{MemoryKey, ResourceDesc};

/// `D3D12_RESOURCE_FLAGS` the texture's uses come from.
const RENDER_TARGET: u32 = 1;
const DEPTH_FLAG: u32 = 2;
const UNORDERED: u32 = 4;

/// D3D12 resource dimensions.
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// `MTLTextureType` values.
#[allow(dead_code)]
pub(crate) mod kind {
    pub(crate) const ONE: u64 = 0;
    pub(crate) const ONE_ARRAY: u64 = 1;
    pub(crate) const TWO: u64 = 2;
    pub(crate) const TWO_ARRAY: u64 = 3;
    pub(crate) const TWO_MULTISAMPLE: u64 = 4;
    pub(crate) const CUBE: u64 = 5;
    pub(crate) const CUBE_ARRAY: u64 = 6;
    pub(crate) const THREE: u64 = 7;
    pub(crate) const TWO_MULTISAMPLE_ARRAY: u64 = 8;
}

/// A view's place in its texture: format, `MTLTextureType`, first level,
/// levels, first slice, slices, and packed `ViewArgs.swizzle` (0: identity).
pub(crate) type ViewKey = (u64, u64, u32, u32, u32, u32, u64);

/// Which side of a depth/stencil texture and its compute twin is newer.
pub(crate) const BOTH: u8 = 0;
pub(crate) const DEPTH: u8 = 1;
pub(crate) const TWIN: u8 = 2;

/// Compute-writable colour planes for a depth/stencil texture that shaders
/// write via UAV (matching `crate::twin` on D3D12): plane 0 holds 16-bit or
/// 32-bit raw depth bits (`R16_UINT` / `R32_UINT`), and plane 1 (when stencil
/// is present) holds 8-bit stencil (`R8_UINT`).
pub(crate) struct DepthTwin {
    pub(crate) planes: Vec<Arc<MetalTexture>>,
    pub(crate) is_u16: bool,
    pub(crate) newer: AtomicU8,
}

/// A title texture memory on Metal.
pub(crate) struct MetalTexture {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
    pub(crate) format: u64,
    pub(crate) console_format: u32,
    pub(crate) kind: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Depth of a 3D texture, else array slices.
    pub(crate) depth_or_layers: u32,
    pub(crate) mips: u32,
    pub(crate) samples: u32,
    /// The GPU writes it (render target, depth, unordered access): never
    /// uploaded from title memory.
    pub(crate) target: bool,
    /// Set if an aliased resource later uses this texture as a GPU target/UAV.
    gpu_written: AtomicBool,
    /// Its `MTLTextureUsage`: render targets and shader writes need theirs.
    pub(crate) usage: u64,
    pub(crate) memory: usize,
    layout: Option<gdkrt_formats::texture::Layout>,
    /// Per-subresource byte spans `(start, end)` in tiled memory (`slice * mips + mip`).
    spans: Vec<(usize, usize)>,
    /// Per-subresource content hash last uploaded (0: never, 1: all zeros) and
    /// 64 KiB page numbers known unmapped from `take_split`.
    state: Mutex<RefreshState>,
    /// Frame of the last change check, and the checksum of the memory last
    /// uploaded (0: not yet).
    checked: AtomicU64,
    sum: AtomicU64,
    uploading: AtomicBool,
    /// In [`VIEWED`], and how many live descriptor-heap slots currently name it.
    listed: AtomicBool,
    live_slots: AtomicUsize,
    /// Last frame this texture was looked up or bound (`evict_unused` LRU).
    last_used: AtomicU64,
    /// Estimated GPU memory footprint in bytes (for cache budgeting).
    est_bytes: u64,
    /// The write watch on its memory, attached lazily while viewed (detached
    /// when `live_slots == 0` or `gpu_written` so dead textures leave `GUARDS`).
    tracked: Mutex<Option<crate::watch::Tracked>>,
    /// `0` = unattached, `1` = attached to write watch, `2` = untracked memory.
    tracked_state: AtomicU8,
    /// Dense dirty bit in `crate::watch` (`u32::MAX` if none).
    tracked_bit: AtomicU32,
    /// An upload was tried (made, or failed: not tried again until the
    /// memory changes).
    tried: AtomicBool,
    /// Lowest mip level viewed by any SRV (or 0 once copied/default-viewed;
    /// `u8::MAX` before any view). Mips finer than this are skipped until viewed.
    min_viewed_mip: AtomicU8,
    /// Set when a new SRV lowers `min_viewed_mip` after initial upload so the
    /// newly exposed finer mips upload without waiting for a memory write.
    needs_mip_upload: AtomicBool,
    views: RwLock<HashMap<ViewKey, Object>>,
    /// Compute-writable twin for depth/stencil textures written through UAVs.
    twin: OnceLock<Option<DepthTwin>>,
    /// The frame the GPU last wrote it in, as a target or a copy's
    /// destination (`u64::MAX`: never).
    pub(crate) written: AtomicU64,
    /// mac: what the refresh notes of it for its log lines and switches.
    marks: RefreshMarks,
}

/// mac: what the refresh notes of one texture, for its log lines and switches.
#[derive(Default)]
struct RefreshMarks {
    /// The title released every resource at its memory ([`forget_at`]): only heap slots it
    /// has not written since still hold the texture.
    forgotten: AtomicBool,
    /// (`METAL_REFRESH_WHO`) since the last line: the refreshes that found pages of
    /// it written, those of them that found bytes of its own changed (or uploaded it for
    /// the first time), those that recorded an upload, and the KiB they staged.
    who: [AtomicU32; 4],
    /// (`METAL_HOT_PEEK`) the refresh pass ([`PASS`]) that last found pages of it
    /// written, and how many passes in a row up to that one found pages of it written and
    /// no byte of its own changed.
    hot_pass: AtomicU64,
    hot_streak: AtomicU32,
}

#[derive(Default)]
struct RefreshState {
    hashes: Vec<u64>,
    /// Per-64 KiB page content hash within `[memory, memory + len)` (0: unknown,
    /// 1: all zeros / unmapped, >= 4: non-zero `hash_bytes`).
    page_hashes: Vec<u64>,
    unmapped: BTreeSet<usize>,
}

// SAFETY: the texture's memory address is only read; the handles are
// retained Metal objects.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl Drop for MetalTexture {
    fn drop(&mut self) {
        if let Ok(mut views) = self.views.write() {
            for (_, v) in views.drain() {
                if v.handle != 0 {
                    super::memory::bury(v.handle);
                }
            }
        }
        if self.handle != 0 {
            super::memory::bury(self.handle);
        }
    }
}

/// Textures by memory key and, for compressed ones, the format class: the
/// title reads one memory in block formats Metal makes no views between.
/// From macbox 68188b2a: in [`TEXTURE_SHARDS`] maps, a texture in the one its memory's
/// 64 KiB page number picks ([`texture_shard`]), so that the threads syncing descriptor
/// heaps in parallel do not all go through one lock; in the first one alone without
/// `METAL_TEXTURE_SHARDS`.
static TEXTURES: [RwLock<Option<TextureShardMap>>; TEXTURE_SHARDS] = [const { RwLock::new(None) }; TEXTURE_SHARDS];
const TEXTURE_SHARDS: usize = 64;
type TextureShardMap = HashMap<(MemoryKey, u64), Arc<MetalTexture>>;
type ByMemoryMap = HashMap<usize, Vec<(MemoryKey, u64)>>;
/// Secondary index from base memory address to `TEXTURES` keys for O(1) eviction.
static BY_MEMORY: Mutex<Option<ByMemoryMap>> = Mutex::new(None);

/// mac: `METAL_TEXTURE_SHARDS=1` (off by default; from macbox 68188b2a): the
/// textures by memory are kept in 64 maps with a lock each, by the 64 KiB page their
/// memory starts in, and so are the resources of textures placed in title memory
/// (`crate::resource::texture_at`): the lookups of the threads syncing descriptor heaps in
/// parallel, and the texture a streamed page makes, wait for each other only within a
/// shard. The same textures are found and evicted; an eviction pass takes the locks one
/// texture at a time either way.
pub(crate) fn texture_shards() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_TEXTURE_SHARDS");
        if on {
            tracing::info!("METAL_TEXTURE_SHARDS=1: Metal textures and placed textures are looked up in 64 maps by address, a lock each");
        }
        on
    })
}

/// The map of [`TEXTURES`] that holds the textures at `memory`.
#[inline]
fn texture_shard(memory: usize) -> &'static RwLock<Option<TextureShardMap>> {
    &TEXTURES[if texture_shards() { (memory >> 16) & (TEXTURE_SHARDS - 1) } else { 0 }]
}

/// Evicts non-target `MetalTexture`s at `memory` from `TEXTURES` when no live
/// title `Resource` or placed texture remains at that address. Any live
/// descriptor heap slot or in-flight command buffer keeps its `Arc<MetalTexture>`
/// alive until overwritten or finished, and `Drop` defers Metal handle release
/// via `memory::bury`.
pub(crate) fn forget_at(memory: u64) {
    let keys = {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.as_mut().and_then(|m| m.remove(&(memory as usize)))
    };
    let Some(keys) = keys else {
        return;
    };
    let mut kept = Vec::new();
    let mut evicted = Vec::new();
    {
        let mut map = texture_shard(memory as usize).write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            for k in keys {
                if m.get(&k).is_some_and(|t| t.target) {
                    kept.push(k);
                } else if let Some(t) = m.remove(&k) {
                    evicted.push(t);
                }
            }
        }
    }
    if !kept.is_empty() {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory as usize).or_default().extend(kept);
    }
    // mac: said in `METAL_REFRESH_WHO`'s line (heap slots may hold them on).
    for t in &evicted {
        t.marks.forgotten.store(true, Ordering::Relaxed);
    }
    drop(evicted);
}

/// Evicts cold, unreferenced non-target `MetalTexture`s (`live_slots == 0`) from
/// `TEXTURES`, releasing their backing slots in `tex_heaps` back to Metal.
pub(crate) fn evict_unused(frame: u64) {
    let rule = evict_rule();
    if rule != EvictRule::Fixed {
        let series_x = crate::console::current() == crate::console::Console::SeriesX;
        evict_sized(frame, evict_limits(rule, super::working_set(), series_x));
        return;
    }
    const UNUSED_HIGH: u64 = 256 << 20;
    const UNUSED_LOW: u64 = 64 << 20;
    const TOTAL_HIGH: u64 = 3 << 30;
    const MIN_AGE: u64 = 30;
    let (live_b, unused_b, mut cands) = {
        let (mut lb, mut ub) = (0u64, 0u64);
        let mut cands: Vec<(u64, (MemoryKey, u64), usize, u64)> = Vec::new();
        let mut any = false;
        for shard in &TEXTURES {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { continue };
            any = true;
            for (&k, t) in m {
                if t.target {
                    continue;
                }
                if t.live_slots.load(Ordering::Acquire) > 0 {
                    lb += t.est_bytes;
                } else {
                    ub += t.est_bytes;
                    let lu = t.last_used.load(Ordering::Relaxed);
                    if frame.saturating_sub(lu) >= MIN_AGE {
                        cands.push((lu, k, t.memory, t.est_bytes));
                    }
                }
            }
        }
        if !any {
            return;
        }
        (lb, ub, cands)
    };
    note_evict_pass(live_b, unused_b);
    if (unused_b > UNUSED_HIGH || live_b + unused_b > TOTAL_HIGH) && !cands.is_empty() {
        cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_unused = unused_b;
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        // The oldest first, as before; the lock of its shard taken for each (the map was
        // locked once for all of them: a lookup waits less, and the order stays).
        for (_, k, mem, sz) in cands {
            if rem_unused <= UNUSED_LOW && live_b + rem_unused <= TOTAL_HIGH {
                break;
            }
            let mut map = texture_shard(mem).write().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_mut() else { continue };
            let ok = m.get(&k).is_some_and(|t| {
                !t.target
                    && t.live_slots.load(Ordering::Acquire) == 0
                    && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= MIN_AGE
            });
            if ok && let Some(t) = m.remove(&k) {
                rem_unused = rem_unused.saturating_sub(sz);
                by_remove.push((mem, k));
                evicted.push(t);
            }
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        note_evicted(evicted.len(), unused_b.saturating_sub(rem_unused));
        drop(evicted);
    }
}

/// mac: how [`evict_unused`] sizes what it keeps (`METAL_EVICT`, off by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvictRule {
    /// As before: at most 256 MiB of textures no heap slot views, or 3 GiB of textures in
    /// all; looked at every 15 frames, and everything over 30 frames old goes at once.
    Fixed,
    /// From macbox 25076a81 (`=ws`): from the device's recommended working set.
    WorkingSet,
    /// From macbox 7a267fdc (`=1` or `=console`): from the console's memory and the working
    /// set, whichever is lower.
    Console,
}

/// mac: what a value of `METAL_EVICT` asks for; `None` for a value it does not know.
fn parse_evict(value: &str) -> Option<EvictRule> {
    match value.trim() {
        "" | "0" | "off" => Some(EvictRule::Fixed),
        "1" | "console" => Some(EvictRule::Console),
        "ws" => Some(EvictRule::WorkingSet),
        _ => None,
    }
}

/// mac: `METAL_EVICT=1` (or `console`), `=ws`; off by default. The pass that gives up
/// textures no heap slot views kept 256 MiB of them, and none over 30 frames old once the
/// textures in all passed 3 GiB: where the live ones alone are more than that, every texture
/// the title stops viewing for half a second went, and was made and uploaded again when it
/// came back into view. With the switch the limits come from the console's memory and the
/// device's recommended working set (`console`, macbox 7a267fdc) or from the working set
/// alone (`ws`, macbox 25076a81, which keeps more), a pass gives up at most 256 textures
/// unless the hard limit is passed, and it runs every 30 frames.
fn evict_rule() -> EvictRule {
    static RULE: OnceLock<EvictRule> = OnceLock::new();
    *RULE.get_or_init(|| {
        let value = std::env::var("METAL_EVICT").unwrap_or_default();
        match parse_evict(&value) {
            Some(EvictRule::Fixed) => EvictRule::Fixed,
            Some(rule) => {
                let series_x = crate::console::current() == crate::console::Console::SeriesX;
                let l = evict_limits(rule, super::working_set(), series_x);
                tracing::info!(
                    rule = ?rule,
                    working_set_mib = super::working_set() >> 20,
                    unused_high_mib = l.unused_high >> 20,
                    unused_low_mib = l.unused_low >> 20,
                    total_high_mib = l.total_high >> 20,
                    hard_high_mib = l.hard_high >> 20,
                    "METAL_EVICT: textures no heap slot views are kept up to these limits"
                );
                rule
            }
            None => {
                tracing::warn!(%value, "METAL_EVICT is not 1, console or ws: off");
                EvictRule::Fixed
            }
        }
    })
}

/// mac: the frames between two passes of [`evict_unused`] (`super::memory::reap`).
pub(crate) fn evict_every() -> u64 {
    if evict_rule() == EvictRule::Fixed { 15 } else { 30 }
}

/// mac: the limits of a sized pass, in bytes: unused textures are given up, oldest first,
/// when they pass `unused_high` or all textures pass `total_high`, until the unused ones
/// are down to `unused_low` and all of them to `total_high`; past `hard_high` every
/// candidate goes. `ages`: the frames a texture must have gone unviewed, with all textures
/// above `total_high` and below it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EvictLimits {
    unused_high: u64,
    unused_low: u64,
    total_high: u64,
    hard_high: u64,
    ages: (u64, u64),
}

/// mac: [`EvictLimits`] of `rule` for a device whose recommended working set is `ws` bytes
/// (0: unknown) and the console the title runs as. The numbers are the two commits' own.
fn evict_limits(rule: EvictRule, ws: u64, series_x: bool) -> EvictLimits {
    const GIB: u64 = 1 << 30;
    match rule {
        // Not used by the old pass, which has its constants; here for the log.
        EvictRule::Fixed => EvictLimits {
            unused_high: 256 << 20,
            unused_low: 64 << 20,
            total_high: 3 * GIB,
            hard_high: 3 * GIB,
            ages: (30, 30),
        },
        EvictRule::WorkingSet => {
            let (unused_high, unused_low, total_high, hard_high) = if ws > 0 {
                let uh = (ws / 6).clamp(GIB, 8 * GIB);
                let th = (ws * 3 / 8).clamp(4 * GIB, 20 * GIB);
                (uh, uh / 2, th, (ws * 5 / 8).max(th))
            } else {
                let th = if series_x { 12 * GIB } else { 8 * GIB };
                (2 * GIB, GIB, th, th.saturating_add(4 * GIB))
            };
            EvictLimits { unused_high, unused_low, total_high, hard_high, ages: (120, 600) }
        }
        EvictRule::Console => {
            let console_ram = if series_x { 14 * GIB } else { 8 * GIB };
            let (unused_high, unused_low, total_high, hard_high) = if ws > 0 {
                let uh = (console_ram / 4).min(ws / 8).clamp(GIB, 3 * GIB);
                let th = (console_ram * 3 / 4).min(ws / 4).clamp(4 * GIB, 10 * GIB);
                (uh, uh / 2, th, th.saturating_add(2 * GIB).min(ws * 3 / 8).max(th))
            } else {
                let uh = (console_ram / 4).clamp(GIB, 3 * GIB);
                let th = (console_ram * 3 / 4).clamp(4 * GIB, 10 * GIB);
                (uh, uh / 2, th, th.saturating_add(2 * GIB))
            };
            EvictLimits { unused_high, unused_low, total_high, hard_high, ages: (60, 300) }
        }
    }
}

/// mac: since the last [`log_evictions`]: passes of [`evict_unused`], the textures and bytes
/// they gave up and the most textures one gave up; then the bytes of textures a heap slot
/// views and of those none does, as the last pass found them.
static EVICT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn note_evict_pass(live: u64, unused: u64) {
    EVICT[0].fetch_add(1, Ordering::Relaxed);
    EVICT[4].store(live, Ordering::Relaxed);
    EVICT[5].store(unused, Ordering::Relaxed);
}

fn note_evicted(textures: usize, bytes: u64) {
    EVICT[1].fetch_add(textures as u64, Ordering::Relaxed);
    EVICT[2].fetch_add(bytes, Ordering::Relaxed);
    EVICT[3].fetch_max(textures as u64, Ordering::Relaxed);
}

/// mac: one line with the Metal frame summary, a log only: what [`evict_unused`] gave up
/// since the last one. Nothing while the switch is off and nothing was given up.
fn log_evictions() {
    let [passes, textures, bytes, most] = [0usize, 1, 2, 3].map(|i| EVICT[i].swap(0, Ordering::Relaxed));
    let rule = evict_rule();
    if rule == EvictRule::Fixed && textures == 0 {
        return;
    }
    const MIB: f64 = 1048576.0;
    tracing::info!(
        "texture eviction: {textures} textures ({:.0} MiB) given up in {passes} passes, {most} at most in one; the last pass found {:.0} MiB of textures a heap slot views and {:.0} MiB none does (METAL_EVICT: {rule:?})",
        bytes as f64 / MIB,
        EVICT[4].load(Ordering::Relaxed) as f64 / MIB,
        EVICT[5].load(Ordering::Relaxed) as f64 / MIB,
    );
}

/// mac (`METAL_EVICT`): [`evict_unused`] with `limits`, as macbox 25076a81 and
/// 7a267fdc have it: nothing goes while the unused textures and all of them are under their
/// limits; else the oldest unused ones go, at most 256 a pass (so that releasing thousands
/// of textures does not stall a frame) unless all textures are past the hard limit.
fn evict_sized(frame: u64, limits: EvictLimits) {
    let EvictLimits { unused_high, unused_low, total_high, hard_high, ages } = limits;
    let (live_b, unused_b, mut cands) = {
        let (mut lb, mut ub) = (0u64, 0u64);
        let mut any = false;
        for shard in &TEXTURES {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { continue };
            any = true;
            for t in m.values() {
                if t.target {
                    continue;
                }
                if t.live_slots.load(Ordering::Acquire) > 0 {
                    lb += t.est_bytes;
                } else {
                    ub += t.est_bytes;
                }
            }
        }
        if !any {
            return;
        }
        note_evict_pass(lb, ub);
        let unused_floor = if lb + ub > hard_high { 0 } else { (unused_low / 2).min(256 << 20) };
        if ub <= unused_floor || (ub <= unused_high && lb + ub <= total_high) {
            return;
        }
        let min_age: u64 = if lb + ub > total_high { ages.0 } else { ages.1 };
        let mut cands: Vec<(u64, (MemoryKey, u64), usize, u64)> = Vec::new();
        for shard in &TEXTURES {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { continue };
            for (&k, t) in m {
                if t.target || t.live_slots.load(Ordering::Acquire) > 0 {
                    continue;
                }
                let lu = t.last_used.load(Ordering::Relaxed);
                if frame.saturating_sub(lu) >= min_age {
                    cands.push((lu, k, t.memory, t.est_bytes));
                }
            }
        }
        (lb, ub, cands)
    };
    let over_hard = live_b + unused_b > hard_high;
    let unused_floor = if over_hard { 0 } else { (unused_low / 2).min(256 << 20) };
    let min_age: u64 = if live_b + unused_b > total_high { ages.0 } else { ages.1 };
    // Spread normal LRU trimming across calls so releasing thousands of cold
    // Metal textures never stalls a gameplay frame; allow full drain above hard_high.
    let max_evict = if over_hard { usize::MAX } else { 256 };
    if !cands.is_empty() {
        cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_unused = unused_b;
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        // The oldest first, as before; the lock of its shard taken for each.
        for (_, k, mem, sz) in cands {
            if evicted.len() >= max_evict
                || rem_unused <= unused_floor
                || (rem_unused <= unused_low && live_b + rem_unused <= total_high)
            {
                break;
            }
            let mut map = texture_shard(mem).write().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_mut() else { continue };
            let ok = m.get(&k).is_some_and(|t| {
                !t.target
                    && t.live_slots.load(Ordering::Acquire) == 0
                    && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= min_age
            });
            if ok && let Some(t) = m.remove(&k) {
                rem_unused = rem_unused.saturating_sub(sz);
                by_remove.push((mem, k));
                evicted.push(t);
            }
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        note_evicted(evicted.len(), unused_b.saturating_sub(rem_unused));
        drop(evicted);
    }
}

/// Textures a heap views: brought up to date before the frame's first
/// submission ([`refresh_viewed`]).
static VIEWED: RwLock<Vec<Arc<MetalTexture>>> = RwLock::new(Vec::new());
/// Newly bound CPU-fed textures that have not been uploaded yet, so a mid-frame
/// `sync_heaps` uploads them before the submission that first references them.
static HAS_UNTRIED: AtomicBool = AtomicBool::new(false);
static UNTRIED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Whether newly bound CPU-fed textures are waiting for their first upload.
pub(crate) fn has_untried() -> bool {
    HAS_UNTRIED.load(Ordering::Acquire)
}

/// Records that an SRV (or copy/default view, `level = 0`) views mip `level`
/// and coarser on `t`. If a previously uploaded texture gains a finer viewed
/// mip, queues it for immediate upload before the next submission.
pub(crate) fn note_viewed_mip(t: &Arc<MetalTexture>, level: u32) {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let lvl = level.min(255) as u8;
    // From macbox 68188b2a: nothing to lower (it only ever falls), and no write to a line
    // every thread syncing heaps reads.
    if t.min_viewed_mip.load(Ordering::Relaxed) <= lvl {
        return;
    }
    let prev = t.min_viewed_mip.fetch_min(lvl, Ordering::AcqRel);
    if prev != u8::MAX && lvl < prev && t.tried.load(Ordering::Acquire) {
        t.needs_mip_upload.store(true, Ordering::Release);
        t.checked.store(u64::MAX, Ordering::Relaxed);
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        HAS_UNTRIED.store(true, Ordering::Release);
    }
}

/// Records that a live descriptor-heap slot now views `t` (and lists `t` in
/// [`VIEWED`] once if it is CPU-fed).
pub(crate) fn add_slot(t: &Arc<MetalTexture>) {
    if !t.target {
        let f = crate::frame::current();
        if t.last_used.load(Ordering::Relaxed) != f {
            t.last_used.store(f, Ordering::Relaxed);
        }
        t.live_slots.fetch_add(1, Ordering::Relaxed);
        // From macbox 68188b2a: read first, so that a slot of a texture listed already
        // (nearly all of them) does not write the flag's cache line.
        if !t.listed.load(Ordering::Relaxed) && !t.listed.swap(true, Ordering::Relaxed) {
            VIEWED.write().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        }
        if !t.tried.load(Ordering::Relaxed) && !t.gpu_written.load(Ordering::Relaxed) {
            UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
            HAS_UNTRIED.store(true, Ordering::Release);
        }
    }
}

/// Records that a live descriptor-heap slot stopped viewing `t`.
pub(crate) fn remove_slot(t: &MetalTexture) {
    if !t.target {
        let f = crate::frame::current();
        if t.last_used.load(Ordering::Relaxed) != f {
            t.last_used.store(f, Ordering::Relaxed);
        }
        t.live_slots.fetch_sub(1, Ordering::Relaxed);
    }
}

struct UploadCmd {
    buf: Handle,
    offset: u64,
    row: u64,
    image: u64,
    tex: Handle,
    mip: u32,
    slice: u32,
    origin: [u32; 3],
    size: [u32; 3],
}

/// Dirty pages/checksum taken for one texture in Phase 1 before parallel detiling.
struct DirtyWork {
    tex: Arc<MetalTexture>,
    tracked: bool,
    tried: bool,
    copy: Vec<(usize, usize)>,
    zero: Vec<(usize, usize)>,
    sum: u64,
}

/// Viewed textures of untracked memory whose checksum is taken in one
/// frame, in turn.
const CHECKS_PER_FRAME: usize = 64;
static NEXT_CHECK: AtomicU64 = AtomicU64::new(0);

/// Records into `stream` the uploads viewed textures need in frame `frame`:
/// every currently-bound texture never tried, every one the write watch saw
/// written, and of the rest (untracked memory) the next [`CHECKS_PER_FRAME`]
/// in turn whose checksum changed; the staging memory to keep until the GPU
/// has run it.
/// Uploads any newly bound CPU-fed textures queued by mid-frame `sync_heaps`
/// that have not been tried yet in `frame`.
pub(crate) fn refresh_untried(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    if !HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        return Vec::new();
    }
    let todo: Vec<Arc<MetalTexture>> = {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    let mut work: Vec<DirtyWork> = Vec::new();
    let wanted = |t: &Arc<MetalTexture>| {
        (!t.tried.load(Ordering::Relaxed) || t.needs_mip_upload.load(Ordering::Acquire)) && !t.gpu_written.load(Ordering::Relaxed)
    };
    if refresh_batch() && take_many_on() && crate::watch::take_many_allowed() {
        // mac (`METAL_REFRESH_BATCH`, from macbox 60c3ac4c): their pages taken
        // together, as `refresh_viewed` takes its textures' (none of them is looked at
        // without a take: `METAL_HOT_PEEK` is for textures uploaded before with no
        // mip wanted).
        let todo: Vec<Arc<MetalTexture>> = todo.into_iter().filter(|t| wanted(t)).collect();
        if todo.len() >= 2 {
            take_dirty_together(todo, frame, &mut work);
        } else {
            for t in todo {
                if let Some(dw) = t.take_dirty(frame) {
                    work.push(dw);
                }
            }
        }
    } else {
        for t in todo {
            if wanted(&t)
                && let Some(dw) = t.take_dirty(frame)
            {
                work.push(dw);
            }
        }
    }
    if work.is_empty() {
        return Vec::new();
    }
    if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, dw) in work.iter().enumerate() {
            buckets[i % workers].push(dw);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                for dw in slice {
                    dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
                }
                (cmds, batch.finish())
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        for dw in &work {
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    }
}

/// mac: the limits of `METAL_UPLOAD_BUDGET=1`: the MiB of written pages one refresh
/// takes, and the ms it runs, before it leaves textures for the next frame.
const BUDGET_MIB: u64 = 24;
const BUDGET_MS: u64 = 6;
/// mac: textures left for later in one frame above which the next frame's limits are tripled.
const BUDGET_BACKLOG: u64 = 512;

/// mac: what a value of `METAL_UPLOAD_BUDGET` asks for, as (MiB, ms): nothing when it
/// is empty, `0` or `off`; the limits above for `1`; else `<MiB>` (1 to 4096) and, after a
/// comma, `<ms>` (1 to 100, [`BUDGET_MS`] without it). An error for anything else.
fn parse_upload_budget(value: &str) -> Result<Option<(u64, u64)>, ()> {
    let value = value.trim();
    if value.is_empty() || value == "0" || value.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    if value == "1" {
        return Ok(Some((BUDGET_MIB, BUDGET_MS)));
    }
    let (mib, ms) = match value.split_once(',') {
        Some((mib, ms)) => (mib.trim().parse::<u64>(), ms.trim().parse::<u64>()),
        None => (value.parse::<u64>(), Ok(BUDGET_MS)),
    };
    match (mib, ms) {
        (Ok(mib @ 1..=4096), Ok(ms @ 1..=100)) => Ok(Some((mib, ms))),
        _ => Err(()),
    }
}

/// mac: `METAL_UPLOAD_BUDGET=<MiB>[,<ms>]` (off by default; `1` for 24 MiB and 6 ms):
/// the bytes of written pages and the time [`refresh_viewed`] takes in one frame before it
/// leaves the rest of the rewritten textures for the next frame. The refresh runs in the
/// title's first submission of a frame, on its thread, and where a scene streams in 200 to
/// 780 textures a frame come through it, single calls taking 60 ms or more, which makes the
/// frame late. gdkrt-NVIDIA caps the same work a frame and carries the rest over
/// (`TEXSPK_PASS_MS`, `TEXTURE_STAGE_MB`). A texture left for later shows
/// what was uploaded to it before until its turn comes; one never uploaded is not left.
fn upload_budget() -> Option<(u64, std::time::Duration)> {
    static BUDGET: OnceLock<Option<(u64, std::time::Duration)>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let value = std::env::var("METAL_UPLOAD_BUDGET").unwrap_or_default();
        match parse_upload_budget(&value) {
            Ok(Some((mib, ms))) => {
                tracing::info!(mib, ms, "METAL_UPLOAD_BUDGET: a frame's texture refresh leaves rewritten textures for the next frame once it took this much or ran this long");
                Some((mib << 20, std::time::Duration::from_millis(ms)))
            }
            Ok(None) => None,
            Err(()) => {
                tracing::warn!(%value, "METAL_UPLOAD_BUDGET is not <MiB>[,<ms>] (1 to 4096 MiB, 1 to 100 ms): off");
                None
            }
        }
    })
}

/// mac: the limits of one refresh under [`upload_budget`]: three times `budget` when the
/// frame before left more than [`BUDGET_BACKLOG`] textures, so that what is left cannot grow
/// without bound.
fn budget_limits(budget: (u64, std::time::Duration), left_before: u64) -> (u64, std::time::Duration) {
    let times = if left_before > BUDGET_BACKLOG { 3 } else { 1 };
    (budget.0.saturating_mul(u64::from(times)), budget.1 * times)
}

/// mac: one pass of [`refresh_viewed`] over `todo` under [`upload_budget`]. `take` takes a
/// texture's written pages and says how many bytes they were; `spent` is asked before each
/// texture with the bytes taken so far, and once it says yes the budget stays spent: from
/// then on a texture that `can_wait` is passed over, untouched, and the others are taken as
/// before. Returns how many were passed over and where the first of them is in `todo`.
///
/// The pass starts at `cursor` (modulo the length) and wraps round to the texture before it,
/// and the caller starts the next frame's pass at the first texture passed over. Started at
/// the front every time, the textures at the end would never be reached while the earlier
/// ones are written every frame; this way the ones left this frame come first in the next
/// and the ones taken this frame last. The list is made anew each frame, so the place is
/// only near the same textures: a rotation, not a queue.
fn budgeted_pass<T>(
    todo: &[T],
    cursor: usize,
    mut spent: impl FnMut(u64) -> bool,
    can_wait: impl Fn(&T) -> bool,
    mut take: impl FnMut(&T) -> u64,
) -> (u64, Option<usize>) {
    let start = if todo.is_empty() { 0 } else { cursor % todo.len() };
    let (mut bytes, mut over) = (0u64, false);
    let (mut left, mut first_left) = (0u64, None);
    for i in (start..todo.len()).chain(0..start) {
        over = over || spent(bytes);
        if over && can_wait(&todo[i]) {
            left += 1;
            first_left.get_or_insert(i);
        } else {
            bytes = bytes.saturating_add(take(&todo[i]));
        }
    }
    (left, first_left)
}

/// mac: where the next [`budgeted_pass`] starts, and how many textures the last one left.
static BUDGET_CURSOR: AtomicUsize = AtomicUsize::new(0);
static BUDGET_LEFT: AtomicU64 = AtomicU64::new(0);

/// mac: where [`refresh_viewed`]'s time goes, since the last [`log_refresh`]: calls, ns
/// looking through the viewed textures, ns taking dirty pages (and attaching trackers), ns
/// detiling; textures viewed, with work, and uploads recorded; the longest call's three
/// parts; under [`upload_budget`], textures left for a later frame, and the most one call
/// left.
static REFRESH: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// mac: one line with the Metal frame summary for `frames` frames, a log only: the refresh
/// runs in the title's first submission of a frame, on its thread, so what it takes is added
/// to the frame (where a scene streams in, 20 ms in the frames over 45 ms, 1 December).
/// With it the guard lock's waits and the protection calls of every thread
/// (`crate::watch::frame_line`). Nothing while no call had work.
pub(crate) fn log_refresh(frames: f64) {
    log_evictions();
    let v = REFRESH.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let staged = STAGED_BYTES.swap(0, Ordering::Relaxed);
    let guards = crate::watch::frame_line(frames);
    if v[5] == 0 {
        return;
    }
    let (f, ms) = (frames.max(1.0), 1e6);
    let left = if upload_budget().is_some() {
        format!(
            "; {:.1} textures a frame left for later, {} at most (METAL_UPLOAD_BUDGET)",
            v[10] as f64 / f,
            v[11]
        )
    } else {
        String::new()
    };
    let settled = if quiet_list() {
        let calls = v[0].max(1) as f64;
        let [listed, looked] = QUIET_SEEN.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / calls);
        format!(
            "; {listed:.0} of the viewed textures settled, {looked:.0} of them looked at themselves a refresh (METAL_QUIET_LIST)"
        )
    } else {
        String::new()
    };
    let peeked = if hot_peek().is_some() {
        let [textures, pages] = PEEKS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / f);
        format!(
            "; {textures:.1} textures a frame looked at without a take, {pages:.1} pages of theirs (METAL_HOT_PEEK)"
        )
    } else {
        String::new()
    };
    tracing::info!(
        "texture refresh: a frame {:.2} ms looking through {:.0} viewed textures, {:.2} ms taking dirty pages, {:.2} ms detiling {:.1} textures into {:.1} uploads ({:.2} MiB); the longest call {:.1} + {:.1} + {:.1} ms{guards}{left}{peeked}{settled}",
        v[1] as f64 / ms / f,
        v[4] as f64 / v[0].max(1) as f64,
        v[2] as f64 / ms / f,
        v[3] as f64 / ms / f,
        v[5] as f64 / f,
        v[6] as f64 / f,
        staged as f64 / f / 1048576.0,
        v[7] as f64 / ms,
        v[8] as f64 / ms,
        v[9] as f64 / ms,
    );
    if refresh_who() {
        log_who(frames, v[0]);
    }
}

/// mac: the passes of [`refresh_viewed`] so far. `METAL_HOT_PEEK` counts a
/// texture's streak in them, not in frames: a frame may pass with no refresh.
static PASS: AtomicU64 = AtomicU64::new(0);

/// mac (`METAL_HOT_PEEK`): the streak `=1` asks for, and the passes between two
/// takes of the pages of a texture that is looked at without one: the pass whose number
/// this divides takes them (and so guards them) again, for every such texture at once, so
/// that a page whose writer stopped is found clean within that many passes, and one still
/// written faults once in them.
const PEEK_STREAK: u32 = 3;
const PEEK_RETAKE: u64 = 32;

/// mac (`METAL_HOT_PEEK`): since the last line, the textures looked at without a
/// take and the pages of theirs read so.
static PEEKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// mac: what a value of `METAL_HOT_PEEK` asks for: nothing when it is empty, `0`
/// or `off`; [`PEEK_STREAK`] for `1`; else a streak from 2 to 64. An error for anything
/// else.
fn parse_hot_peek(value: &str) -> Result<Option<u32>, ()> {
    let value = value.trim();
    if value.is_empty() || value == "0" || value.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    match value.parse::<u32>() {
        Ok(1) => Ok(Some(PEEK_STREAK)),
        Ok(k @ 2..=64) => Ok(Some(k)),
        _ => Err(()),
    }
}

/// mac: `METAL_HOT_PEEK=<k>` (off by default; `1` for a streak of 3, else 2 to
/// 64): a viewed texture that `k` refreshes in a row found written with no byte of its own
/// changed (its 64 KiB pages are written every frame by something else that lies in them,
/// or by a writer that leaves the same bytes) is from then on looked at without a take:
/// the refresh reads the pages its tracker holds changed ([`crate::watch::Tracked::peek`])
/// and hashes its part of them as after a take, but takes none, so they are not made
/// read-only again, the title's next write to them takes no fault, and the refresh takes
/// neither the guard lock nor a protection call for them. Standing still, 250 to 440
/// textures a frame came through the refresh so, with 120 to 290 write faults and as many
/// pages guarded again (2 December).
///
/// Nothing a take would have found is lost: a page stays in the tracker's changed set
/// until a take guards it, so every refresh reads it again, with whatever was written
/// since, and uploads the texture as soon as its hash differs; that ends the streak, and
/// the next refresh takes the pages as before. So does a page that reads as zeros because
/// nothing is mapped there (a take sets such pages apart without reading them). Every
/// [`PEEK_RETAKE`] passes the pages are taken once, to find the writers that stopped.
fn hot_peek() -> Option<u32> {
    static K: OnceLock<Option<u32>> = OnceLock::new();
    *K.get_or_init(|| {
        let value = std::env::var("METAL_HOT_PEEK").unwrap_or_default();
        match parse_hot_peek(&value) {
            Ok(Some(k)) => {
                tracing::info!(
                    k,
                    "METAL_HOT_PEEK: a texture found written with its own bytes unchanged at k refreshes in a row is looked at without taking its pages, which stay unguarded"
                );
                Some(k)
            }
            Ok(None) => None,
            Err(()) => {
                tracing::warn!(%value, "METAL_HOT_PEEK is not 1 or a streak from 2 to 64: off");
                None
            }
        }
    })
}

/// mac: `METAL_REFRESH_WHO=1` (off by default; a log only): after each `texture
/// refresh:` line a second one that says what the refresh worked on and why. Of the
/// textures it found written: how many were uploaded for the first time, were found with
/// every written page of theirs unchanged (hashed, not detiled), or were uploaded again;
/// what marked their trackers' pages (a write fault of the title's, a write of ours or the
/// kernel's, shaders); how their memory lies (sharing a 64 KiB page with other memory,
/// shown at a second address, released by the title); and the textures found written most
/// often, by size, format and address. Nothing acts on it. It costs a few counters a
/// refreshed texture and, at each line, one pass over the viewed textures.
fn refresh_who() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_REFRESH_WHO");
        if on {
            crate::watch::count_texture_marks();
            tracing::info!(
                "METAL_REFRESH_WHO=1: the textures a refresh finds written are counted by what became of them, what marked them and how their memory lies (texture refresh, who lines)"
            );
        }
        on
    })
}

/// mac (`METAL_REFRESH_WHO`): since the last line, the refreshed textures that were
/// uploaded for the first time, found with every written page unchanged, found changed with
/// nothing to upload, and uploaded again; the written pages hashed and those found changed;
/// the textures whose memory the title had released, those of them uploaded and the KiB
/// they staged; the textures sharing a 64 KiB page with other memory; those in untracked
/// memory; the KiB all of them staged.
static WHO: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

thread_local! {
    /// mac (`METAL_REFRESH_WHO`): the written pages the detiling under way on this
    /// thread hashed, and those of them it found changed.
    static WHO_PAGES: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// mac (`METAL_REFRESH_WHO`): the line, a frame's worth each over `frames` frames
/// in which the viewed textures were refreshed `calls` times.
fn log_who(frames: f64, calls: u64) {
    let f = frames.max(1.0);
    let n = WHO.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / f);
    let marks = crate::watch::texture_mark_counts().map(|c| c as f64 / f);
    // The viewed textures found written since the last line, with their counts.
    let mut seen: Vec<([u32; 4], Arc<MetalTexture>)> = Vec::new();
    {
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        for t in viewed.iter() {
            if t.marks.who[0].load(Ordering::Relaxed) != 0 {
                seen.push((t.marks.who.each_ref().map(|c| c.swap(0, Ordering::Relaxed)), t.clone()));
            }
        }
    }
    // mac (`METAL_QUIET_LIST`): and the settled ones (one lock after the other).
    if quiet_list() {
        let quiet = QUIET.lock().unwrap_or_else(|e| e.into_inner());
        for (_, t) in quiet.iter() {
            if t.marks.who[0].load(Ordering::Relaxed) != 0 {
                seen.push((t.marks.who.each_ref().map(|c| c.swap(0, Ordering::Relaxed)), t.clone()));
            }
        }
    }
    let often = |w: &[u32; 4]| u64::from(w[0]) * 10 >= calls.max(1) * 9;
    let regulars = seen.iter().filter(|(w, _)| often(w)).count();
    let never_uploaded = seen.iter().filter(|(w, _)| often(w) && w[2] == 0).count();
    let bytes = |t: &MetalTexture| t.layout.as_ref().map_or(0, |l| l.size);
    let small = seen.iter().filter(|(_, t)| bytes(t) < crate::watch::PAGE as u64).count();
    let big = seen.iter().filter(|(_, t)| bytes(t) >= 1 << 20).count();
    let mut formats: Vec<(u32, usize)> = Vec::new();
    for (_, t) in &seen {
        match formats.iter_mut().find(|(format, _)| *format == t.console_format) {
            Some((_, count)) => *count += 1,
            None => formats.push((t.console_format, 1)),
        }
    }
    formats.sort_unstable_by_key(|&(_, count)| std::cmp::Reverse(count));
    let formats: Vec<String> = formats.iter().take(6).map(|(format, count)| format!("f{format} {count}")).collect();
    seen.sort_unstable_by_key(|(w, _)| std::cmp::Reverse((w[0], w[3])));
    let most: Vec<String> = seen
        .iter()
        .take(12)
        .map(|(w, t)| {
            format!(
                "{}x{}x{} m{} f{} at {:#x} {} KiB{}{}{}: written {}, changed {}, uploaded {} ({} KiB)",
                t.width,
                t.height,
                t.depth_or_layers,
                t.mips,
                t.console_format,
                t.memory,
                bytes(t) >> 10,
                if t.shares_a_page() { " sharing a page" } else { "" },
                if t.tracked_state.load(Ordering::Relaxed) == 1 { "" } else { " untracked" },
                if t.marks.forgotten.load(Ordering::Relaxed) { " released" } else { "" },
                w[0],
                w[1],
                w[2],
                w[3]
            )
        })
        .collect();
    tracing::info!(
        "texture refresh, who (METAL_REFRESH_WHO): a frame {:.1} textures uploaded for the first time, {:.1} found with every written page unchanged (no upload), {:.1} changed with nothing to upload, {:.1} uploaded again, {:.2} MiB staged by all; {:.0} written pages hashed, {:.0} of them changed; {:.1} of these textures share a 64 KiB page with other memory, {:.1} are in untracked memory, {:.1} are of memory the title released ({:.1} of those uploaded, {:.2} MiB); pages of textures' trackers marked a frame: {:.0} by title write faults, {:.0} by writes of ours or the kernel's (copy-back, DirectStorage, file reads), {:.0} by remaps, {:.0} by new mappings, {:.0} by shaders, {:.0} else; their takes took {:.0} whole pages, {:.0} shown at another address too, {:.0} still guarded (marked with no fault); since the last line {} textures were found written, {regulars} of them in 9 refreshes of 10 or more ({never_uploaded} of those never uploaded), {small} smaller than a page, {big} of 1 MiB or more; by console format: {}; found written most often: {}",
        n[0],
        n[1],
        n[2],
        n[3],
        n[11] / 1024.0,
        n[4],
        n[5],
        n[9],
        n[10],
        n[6],
        n[7],
        n[8] / 1024.0,
        marks[0],
        marks[1],
        marks[2],
        marks[3],
        marks[4],
        marks[5],
        marks[6],
        marks[7],
        marks[8],
        seen.len(),
        formats.join(", "),
        most.join("; "),
    );
}

/// mac: `METAL_TAKE_MANY=1` (off by default; from macbox 25076a81): the dirty pages
/// of the textures a refresh looks at are taken together ([`take_dirty_together`]) where
/// the write watch allows it (`crate::watch::take_many_allowed`), in place of one take a
/// texture, each of which takes the guard lock the title's write faults wait for.
///
/// `=ab:<seconds>` (a measurement): off and on by turns of that many seconds, each turn
/// logged, so that one run shows both in the same scene (the `texture refresh:` lines
/// between two turn lines are one side's).
fn take_many_on() -> bool {
    static ON: OnceLock<(bool, u64)> = OnceLock::new();
    let &(on, turn) = ON.get_or_init(|| {
        let value = std::env::var("METAL_TAKE_MANY").unwrap_or_default();
        let turn = value.strip_prefix("ab:").and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0);
        let on = crate::switch::on("METAL_TAKE_MANY") && turn == 0;
        if on || turn != 0 {
            tracing::info!(
                allowed = crate::watch::take_many_allowed(),
                hold_pages = take_hold(),
                "METAL_TAKE_MANY={value}: a texture refresh takes the dirty pages of its textures together, hold_pages pages a hold of the guard lock (METAL_TAKE_HOLD)"
            );
        }
        (on, turn)
    });
    if turn == 0 {
        return on;
    }
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static SIDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let b = (START.get_or_init(std::time::Instant::now).elapsed().as_secs() / turn) % 2 == 1;
    if SIDE.swap(b, std::sync::atomic::Ordering::Relaxed) != b {
        tracing::info!("METAL_TAKE_MANY=ab: {} from now", if b { "on" } else { "off" });
    }
    b
}

/// mac: `METAL_UPLOAD_WEIGHT=1` (off by default; from macbox 68188b2a): the
/// textures a refresh found written are shared out among its worker threads by the bytes
/// the title wrote of each (for one never uploaded, or in memory the write watch does not
/// track, by its size), where they were shared out by their pixel counts: a big texture
/// with one page written, or found written with nothing of its own changed, counted as
/// much as a big texture streamed in whole, and the threads' shares came out uneven. What
/// each texture gets is the same; only the thread that does it and the order of the
/// uploads in the stream change.
fn upload_weight() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_UPLOAD_WEIGHT");
        if on {
            tracing::info!("METAL_UPLOAD_WEIGHT=1: a texture refresh shares its textures out among its threads by the bytes written of each");
        }
        on
    })
}

/// mac: the pages [`take_dirty_together`] guards in one hold of the guard lock unless
/// `METAL_TAKE_HOLD` says otherwise (as before the switch).
const TAKE_HOLD_PAGES: usize = 128;

/// mac: what a value of `METAL_TAKE_HOLD` asks for: a number of pages from 8 to
/// 4096, else nothing.
fn parse_take_hold(value: &str) -> Option<usize> {
    value.trim().parse::<usize>().ok().filter(|pages| (8..=4096).contains(pages))
}

/// mac: `METAL_TAKE_HOLD=<pages>` (128 by default; 8 to 4096): the pages a texture
/// refresh that takes its textures' pages together (`METAL_TAKE_MANY`) guards in one
/// hold of the guard lock. A title thread's write fault waits for the hold, so shorter holds
/// make each fault wait less, and the refresh takes the lock more often and joins fewer
/// neighbouring pages into one protection call (macbox 60c3ac4c holds 32). The pages taken
/// are the same at any size.
fn take_hold() -> usize {
    static PAGES: OnceLock<usize> = OnceLock::new();
    *PAGES.get_or_init(|| {
        let value = std::env::var("METAL_TAKE_HOLD").unwrap_or_default();
        match parse_take_hold(&value) {
            Some(pages) => {
                tracing::info!(
                    pages,
                    "METAL_TAKE_HOLD: a texture refresh guards this many pages in one hold of the guard lock"
                );
                pages
            }
            None => {
                if !value.trim().is_empty() {
                    tracing::warn!(
                        "METAL_TAKE_HOLD={value}: not a number of pages from 8 to 4096; {TAKE_HOLD_PAGES} as without it"
                    );
                }
                TAKE_HOLD_PAGES
            }
        }
    })
}

/// mac: `METAL_REFRESH_BATCH=1` (off by default; from macbox 60c3ac4c): two more
/// parts of a texture refresh go through the guard lock once instead of once a texture.
/// The textures first bound mid-frame ([`refresh_untried`]) have their pages taken together
/// where [`refresh_viewed`]'s are (`METAL_TAKE_MANY`, and the write watch allowing
/// it), and the trackers of textures no slot views any more are given up in one hold
/// (`crate::watch::Tracked::drop_many`), their pages opened by runs. Each tracker takes and
/// gives up the pages it would by itself. And where a refresh takes its textures' pages
/// together, the trackers of the textures it sees for the first time are made in one hold
/// too ([`attach_together`], from macbox 68188b2a).
fn refresh_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_REFRESH_BATCH");
        if on {
            tracing::info!(
                "METAL_REFRESH_BATCH=1: textures first bound mid-frame have their pages taken together, and trackers are made and given up several in one hold of the guard lock"
            );
        }
        on
    })
}

/// mac (`METAL_REFRESH_BATCH`; from macbox 68188b2a): what
/// [`MetalTexture::ensure_tracked`] does for each texture of `eligible` (texture, memory,
/// length, ..) that has no tracker yet, with their trackers registered in one hold of the
/// guard lock (`crate::watch::track_many`) where each took it by itself. Nothing for fewer
/// than two. A tracker that turns out not to be needed (its memory is partly untracked, or
/// another thread attached one meanwhile) is given up with the others of its kind, in one
/// hold too.
fn attach_together(eligible: &[(Arc<MetalTexture>, usize, usize, bool, bool)]) {
    let need: Vec<usize> = eligible
        .iter()
        .enumerate()
        .filter(|(_, e)| e.0.tracked_state.load(Ordering::Acquire) == 0)
        .map(|(i, _)| i)
        .collect();
    if need.len() < 2 {
        return;
    }
    let reqs: Vec<(usize, usize, bool)> = need.iter().map(|&i| (eligible[i].1, eligible[i].2, true)).collect();
    let made_list = crate::watch::track_many(&reqs);
    let mut surplus: Vec<crate::watch::Tracked> = Vec::new();
    for (i, made) in need.into_iter().zip(made_list) {
        let (t, memory, len) = (&eligible[i].0, eligible[i].1, eligible[i].2);
        let made = match made {
            Some(tr) if tr.untracked(memory, memory + len).is_empty() => Some(tr),
            Some(tr) => {
                surplus.push(tr);
                None
            }
            None => None,
        };
        let mut g = t.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if t.tracked_state.load(Ordering::Relaxed) != 0 {
            drop(g);
            surplus.extend(made);
            continue;
        }
        match made {
            Some(tr) => {
                t.tracked_bit.store(tr.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                *g = Some(tr);
                t.tracked_state.store(1, Ordering::Release);
            }
            None => {
                t.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                t.tracked_state.store(2, Ordering::Release);
            }
        }
    }
    if !surplus.is_empty() {
        crate::watch::Tracked::drop_many(surplus);
    }
}

/// mac (`METAL_TAKE_MANY`; from macbox 25076a81): phase 1 of [`refresh_viewed`] for
/// all of `todo` at once, into `work`: what [`MetalTexture::take_dirty`] does for each, with
/// the tracked textures' pages taken in one `Tracked::take_many_held`, so that hundreds of
/// dirty textures sharing pages do not take the guard lock one by one. A tracked texture is
/// marked as uploading before its pages are taken (a texture another thread uploads now is
/// passed over with its pages still marked, where `take_dirty` took them and gave them back).
fn take_dirty_together(todo: Vec<Arc<MetalTexture>>, frame: u64, work: &mut Vec<DirtyWork>) {
    // Pages guarded in one hold of the guard lock at most (`take_many` itself holds 1024).
    let hold_pages = take_hold();
    struct PendingTracked {
        tex: Arc<MetalTexture>,
        memory: usize,
        len: usize,
        tried: bool,
        mip_needed: bool,
    }
    let mut pending: Vec<PendingTracked> = Vec::with_capacity(todo.len());
    // The textures to look at: texture, memory, length, uploaded before, mip wanted.
    let mut eligible: Vec<(Arc<MetalTexture>, usize, usize, bool, bool)> = Vec::with_capacity(todo.len());
    for t in todo {
        if t.target || t.gpu_written.load(Ordering::Relaxed) {
            continue;
        }
        let prev_frame = t.checked.swap(frame, Ordering::Relaxed);
        if prev_frame == frame {
            continue;
        }
        let Some(layout) = t.layout.as_ref() else { continue };
        let (memory, len) = (t.memory, layout.size as usize);
        if len == 0 {
            continue;
        }
        let slices = if layout.desc.dimension == gdkrt_formats::texture::Dimension::Tex3d { 1 } else { t.depth_or_layers };
        let mips = t.mips.min(layout.mips.len() as u32);
        if slices.saturating_mul(mips) == 0 {
            continue;
        }
        let tried = t.tried.load(Ordering::Relaxed);
        let mip_needed = t.needs_mip_upload.swap(false, Ordering::AcqRel);
        eligible.push((t, memory, len, tried, mip_needed));
    }
    // mac (`METAL_REFRESH_BATCH`, from macbox 68188b2a): the trackers of those seen
    // for the first time are made in one hold of the guard lock; `ensure_tracked` below
    // then finds them attached.
    if refresh_batch() {
        attach_together(&eligible);
    }
    for (t, memory, len, tried, mip_needed) in eligible {
        if t.ensure_tracked() {
            if t.uploading.swap(true, Ordering::Acquire) {
                if mip_needed {
                    t.needs_mip_upload.store(true, Ordering::Release);
                    // mac (`METAL_QUIET_LIST`): found again by the next pass.
                    QUIET_ALL.store(true, Ordering::Release);
                }
                continue;
            }
            pending.push(PendingTracked { tex: t, memory, len, tried, mip_needed });
        } else {
            let sum = sampled_sum(memory, len);
            if tried && !mip_needed && t.sum.load(Ordering::Relaxed) == sum {
                continue;
            }
            if t.uploading.swap(true, Ordering::Acquire) {
                if mip_needed {
                    t.needs_mip_upload.store(true, Ordering::Release);
                    // mac (`METAL_QUIET_LIST`): found again by the next pass.
                    QUIET_ALL.store(true, Ordering::Release);
                }
                continue;
            }
            work.push(DirtyWork { tex: t, tracked: false, tried, copy: Vec::new(), zero: Vec::new(), sum });
        }
    }
    if pending.is_empty() {
        return;
    }
    let mut active: Vec<(usize, std::sync::MutexGuard<'_, Option<crate::watch::Tracked>>)> =
        Vec::with_capacity(pending.len());
    for (idx, item) in pending.iter().enumerate() {
        let g = item.tex.tracked.lock().unwrap_or_else(|e| e.into_inner());
        let keep = match g.as_ref() {
            Some(tr) => !(item.tried && !item.mip_needed && tr.clean()),
            None => false,
        };
        if keep {
            active.push((idx, g));
        } else {
            drop(g);
            item.tex.uploading.store(false, Ordering::Release);
        }
    }
    let taken = if !active.is_empty() {
        let reqs: Vec<(&crate::watch::Tracked, usize, usize)> = active
            .iter()
            .map(|(idx, g)| {
                let item = &pending[*idx];
                (g.as_ref().unwrap(), item.memory, item.memory + item.len)
            })
            .collect();
        crate::watch::Tracked::take_many_held(&reqs, hold_pages)
    } else {
        Vec::new()
    };
    let active_indices: Vec<usize> = active.into_iter().map(|(idx, _)| idx).collect();
    let mut slots: Vec<Option<PendingTracked>> = pending.into_iter().map(Some).collect();
    for (idx, (copy, zero)) in active_indices.into_iter().zip(taken) {
        let item = slots[idx].take().unwrap();
        if item.tried && !item.mip_needed && copy.is_empty() && zero.is_empty() {
            item.tex.uploading.store(false, Ordering::Release);
            continue;
        }
        // mac (`METAL_HOT_PEEK`): a pass that found it written, as
        // `take_dirty_inner` counts them.
        if item.tried && !item.mip_needed {
            item.tex.note_written(PASS.load(Ordering::Relaxed));
        }
        work.push(DirtyWork { tex: item.tex, tracked: true, tried: item.tried, copy, zero, sum: 0 });
    }
}

/// mac (`METAL_QUIET_LIST`): the viewed textures that are settled, out of
/// [`VIEWED`]: uploaded before, no finer mip of theirs wanted, and either tracked by the
/// write watch, with their tracker's dirty bit, or in untracked memory (`u32::MAX`).
/// Only [`look_settled`] moves textures in and out, and they stay `listed`.
static QUIET: Mutex<Vec<(u32, Arc<MetalTexture>)>> = Mutex::new(Vec::new());
/// mac (`METAL_QUIET_LIST`): a settled texture is itself looked at every so many
/// passes (whether a slot still views it), in turns by its place in [`QUIET`].
const QUIET_TURNS: usize = 32;
static QUIET_TURN: AtomicUsize = AtomicUsize::new(0);
/// mac (`METAL_QUIET_LIST`): the next pass looks at every settled texture itself:
/// set where a texture's wish for a finer mip is put back with nothing else to tell of it.
static QUIET_ALL: AtomicBool = AtomicBool::new(false);
/// mac (`METAL_QUIET_LIST`): since the last line, the settled textures the passes
/// went through by their bits, and those of them they looked at themselves.
static QUIET_SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// mac: `METAL_QUIET_LIST=1` (off by default): [`refresh_viewed`] no longer reads
/// the flags of every viewed texture at every pass (32,000 of them standing still, 0.8 to
/// 1.2 ms a frame on the title's thread, each a cache line of its own). A texture that was
/// uploaded, wants no finer mip and is tracked by the write watch moves to a second list
/// with its tracker's dirty bit, and from then on a pass reads only that bit, in the dense
/// bitmap the write watch keeps ([`crate::watch::clean_bit`], the same bit the pass over
/// all of them reads): the work is the list's 16 bytes a texture, and a look at the
/// textures the title wrote. See [`look_settled`] for what else can ask for a refresh and
/// how each still does.
fn quiet_list() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_QUIET_LIST");
        if on {
            tracing::info!(
                "METAL_QUIET_LIST=1: a texture refresh finds the settled viewed textures the title wrote by their trackers' dirty bits, and looks at each of them itself once in 32 passes"
            );
        }
        on
    })
}

/// Two lists of textures, as [`look_settled`] gives them.
type TexturePair = (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>);

/// mac (`METAL_QUIET_LIST`): what the pass of [`refresh_viewed`] over [`VIEWED`]
/// gives, the textures to take and those to detach (`None` with no texture viewed), with
/// the settled ones in [`QUIET`] found by their dirty bits. `asked`: the textures a finer
/// mip was wanted of since the last pass ([`UNTRIED`]).
///
/// A settled texture needs a refresh when the title wrote its memory, when a finer mip of
/// it is wanted, and, in untracked memory, when its turn to be compared comes. Each still
/// gets it:
/// - written memory sets the tracker's dirty bit (under the tracker's lock, by every way a
///   write is told), which is read here at every pass for every settled texture; the bit
///   is the tracker's for as long as the texture is here, since only a texture this pass
///   takes off both lists is detached;
/// - a wanted mip puts the texture in [`UNTRIED`] ([`note_viewed_mip`]), which is taken
///   whole into `asked`, not cleared; where a refresh puts such a wish back because the
///   texture was being uploaded elsewhere, [`QUIET_ALL`] makes the next pass look at
///   every texture itself, as the pass over all of them does;
/// - the untracked ones are compared [`CHECKS_PER_FRAME`] a pass in turn, as before.
///
/// What waits for a texture's own turn ([`QUIET_TURNS`] passes at most, unless it is
/// written first) is only giving it up: one no heap slot views any more, or one the GPU
/// writes now, keeps its place and its tracker until then. Neither is uploaded meanwhile
/// unless written (the takes pass over a texture the GPU writes).
fn look_settled(asked: Vec<Arc<MetalTexture>>) -> Option<TexturePair> {
    let mut quiet = QUIET.lock().unwrap_or_else(|e| e.into_inner());
    let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
    if viewed.is_empty() && quiet.is_empty() {
        return None;
    }
    REFRESH[4].fetch_add((viewed.len() + quiet.len()) as u64, Ordering::Relaxed);
    QUIET_SEEN[0].fetch_add(quiet.len() as u64, Ordering::Relaxed);
    let mut out: Vec<Arc<MetalTexture>> = Vec::new();
    let mut detach = Vec::new();
    // The settled ones: by their bits, and each itself in its turn.
    let all = QUIET_ALL.swap(false, Ordering::AcqRel);
    let turn = QUIET_TURN.fetch_add(1, Ordering::Relaxed) % QUIET_TURNS;
    let mut untracked: Vec<usize> = Vec::new();
    let mut looked = 0u64;
    let mut i = 0usize;
    while i < quiet.len() {
        let bit = quiet[i].0;
        let written = bit != u32::MAX && !crate::watch::clean_bit(Some(bit));
        if !(written || all || i % QUIET_TURNS == turn) {
            if bit == u32::MAX {
                untracked.push(i);
            }
            i += 1;
            continue;
        }
        looked += 1;
        let settled = {
            let t = &quiet[i].1;
            t.live_slots.load(Ordering::Relaxed) != 0
                && !t.gpu_written.load(Ordering::Relaxed)
                && t.tried.load(Ordering::Relaxed)
                && !t.needs_mip_upload.load(Ordering::Acquire)
                && match t.tracked_state.load(Ordering::Relaxed) {
                    1 => bit != u32::MAX && t.tracked_bit.load(Ordering::Relaxed) == bit,
                    2 => bit == u32::MAX,
                    _ => false,
                }
        };
        if !settled {
            // Back to the full list: the pass over it below decides as it always did
            // (the texture moved here from the end has not been looked at yet).
            let (_, t) = quiet.swap_remove(i);
            viewed.push(t);
            continue;
        }
        if written {
            out.push(quiet[i].1.clone());
        } else if bit == u32::MAX {
            untracked.push(i);
        }
        i += 1;
    }
    QUIET_SEEN[1].fetch_add(looked, Ordering::Relaxed);
    if !untracked.is_empty() {
        let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
        for k in 0..CHECKS_PER_FRAME.min(untracked.len()) {
            let t = &quiet[untracked[(start + k) % untracked.len()]].1;
            // One no slot views any more waits for its own turn above.
            if t.live_slots.load(Ordering::Relaxed) != 0 && !t.gpu_written.load(Ordering::Relaxed) {
                out.push(t.clone());
            }
        }
    }
    // The others, as the pass over all of them goes; those found settled move over.
    let mut i = 0usize;
    while i < viewed.len() {
        let dead = viewed[i].live_slots.load(Ordering::Relaxed) == 0
            || viewed[i].gpu_written.load(Ordering::Relaxed);
        if dead {
            let t = viewed.swap_remove(i);
            t.listed.store(false, Ordering::Release);
            // Re-check in case `add_slot` raced before `listed` cleared.
            if t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                if !t.listed.swap(true, Ordering::AcqRel) {
                    viewed.push(t);
                }
            } else if t.tracked_state.load(Ordering::Relaxed) == 1 {
                detach.push(t);
            }
            continue;
        }
        let (tried, state, bit) = {
            let t = &viewed[i];
            (
                t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire),
                t.tracked_state.load(Ordering::Relaxed),
                t.tracked_bit.load(Ordering::Relaxed),
            )
        };
        let clean = state == 1 && bit != u32::MAX && crate::watch::clean_bit(Some(bit));
        // Never attached, never uploaded or a mip wanted, or tracked and written.
        if state == 0 || !tried || (state == 1 && !clean) {
            out.push(viewed[i].clone());
        }
        // Settled from here on: found by its bit, or compared in the untracked ones' turn.
        if tried && (state == 2 || (state == 1 && bit != u32::MAX)) {
            let t = viewed.swap_remove(i);
            quiet.push((if state == 1 { bit } else { u32::MAX }, t));
            continue;
        }
        i += 1;
    }
    // Those a finer mip was wanted of: a settled one's own flag is not read above.
    for t in asked {
        if t.needs_mip_upload.load(Ordering::Acquire)
            && t.listed.load(Ordering::Relaxed)
            && t.live_slots.load(Ordering::Relaxed) != 0
            && !t.gpu_written.load(Ordering::Relaxed)
            && !out.iter().any(|o| Arc::ptr_eq(o, &t))
        {
            out.push(t);
        }
    }
    Some((out, detach))
}

pub(crate) fn refresh_viewed(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    let started = std::time::Instant::now();
    let pass = PASS.fetch_add(1, Ordering::Relaxed) + 1;
    let quiet = quiet_list();
    // mac (`METAL_QUIET_LIST`): the textures a finer mip is wanted of are kept for
    // the pass (`look_settled`); without the switch it reads every texture's own flag.
    let asked: Vec<Arc<MetalTexture>> = if HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        let mut untried = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        if quiet {
            std::mem::take(&mut *untried)
        } else {
            untried.clear();
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let (todo, to_detach): (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>) = if quiet {
        let Some(found) = look_settled(asked) else {
            return Vec::new();
        };
        found
    } else {
        let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() {
            return Vec::new();
        }
        REFRESH[4].fetch_add(viewed.len() as u64, Ordering::Relaxed);
        let mut out = Vec::new();
        let mut detach = Vec::new();
        let mut untracked_indices = Vec::new();
        let mut i = 0usize;
        while i < viewed.len() {
            let dead = viewed[i].live_slots.load(Ordering::Relaxed) == 0
                || viewed[i].gpu_written.load(Ordering::Relaxed);
            if dead {
                let t = viewed.swap_remove(i);
                t.listed.store(false, Ordering::Release);
                // Re-check in case `add_slot` raced before `listed` cleared.
                if t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    if !t.listed.swap(true, Ordering::AcqRel) {
                        viewed.push(t);
                    }
                } else if t.tracked_state.load(Ordering::Relaxed) == 1 {
                    detach.push(t);
                }
                continue;
            }
            let t = &viewed[i];
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
            i += 1;
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            for k in 0..CHECKS_PER_FRAME.min(untracked_indices.len()) {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].clone());
            }
        }
        (out, detach)
    };
    // Drop write-watch trackers for textures no longer viewed or now GPU-written
    // outside all descriptor/VIEWED locks so dead textures leave `GUARDS`.
    if refresh_batch() && to_detach.len() >= 2 {
        // mac (`METAL_REFRESH_BATCH`, from macbox 60c3ac4c): in one hold of the
        // guard lock.
        let trackers: Vec<crate::watch::Tracked> = to_detach.iter().filter_map(|t| t.take_tracked()).collect();
        crate::watch::Tracked::drop_many(trackers);
    } else {
        for t in to_detach {
            t.detach_tracked();
        }
    }
    let scanned = started.elapsed();
    // Phase 1 (single-threaded): attach trackers and take dirty pages without
    // spawning a multi-thread convoy on `watch::PROTECT_SYSCALL`.
    let mut work: Vec<DirtyWork> = Vec::with_capacity(todo.len());
    if let Some(budget) = upload_budget() {
        // mac: under a budget the pass goes round from where the last one stopped taking,
        // and once the bytes or the time are spent it leaves the textures that can wait.
        // One can wait only if it shows something already and loses nothing by it: it was
        // uploaded before, no finer mip of it is wanted, and the write watch tracks its
        // memory, which keeps its pages marked until they are taken (untracked memory is
        // compared in its turn, and that turn would be lost). The choice is made before
        // `take_dirty`, which marks the texture checked and takes its mip request.
        let (bytes, time) = budget_limits(budget, BUDGET_LEFT.load(Ordering::Relaxed));
        let (left, first_left) = budgeted_pass(
            &todo,
            BUDGET_CURSOR.load(Ordering::Relaxed),
            |taken| taken > bytes || started.elapsed() > time,
            |t| {
                t.tried.load(Ordering::Relaxed)
                    && !t.needs_mip_upload.load(Ordering::Acquire)
                    && t.tracked_state.load(Ordering::Relaxed) == 1
                    && !t.target
                    && !t.gpu_written.load(Ordering::Relaxed)
            },
            |t| {
                let Some(dw) = t.take_dirty(frame) else { return 0 };
                let taken = dw.copy.iter().map(|&(from, to)| to.saturating_sub(from) as u64).sum::<u64>();
                work.push(dw);
                taken
            },
        );
        if let Some(i) = first_left {
            BUDGET_CURSOR.store(i, Ordering::Relaxed);
        }
        BUDGET_LEFT.store(left, Ordering::Relaxed);
        REFRESH[10].fetch_add(left, Ordering::Relaxed);
        REFRESH[11].fetch_max(left, Ordering::Relaxed);
    } else if take_many_on() && crate::watch::take_many_allowed() && todo.len() >= 2 {
        // mac (`METAL_HOT_PEEK`): the textures looked at without a take go one by
        // one (`take_dirty` decides again, and takes no guard lock for them), the rest
        // together.
        let (peeked, todo): (Vec<_>, Vec<_>) = if hot_peek().is_some() {
            todo.into_iter().partition(|t| t.peeking(pass))
        } else {
            (Vec::new(), todo)
        };
        for t in peeked {
            if let Some(dw) = t.take_dirty(frame) {
                work.push(dw);
            }
        }
        take_dirty_together(todo, frame, &mut work);
    } else {
        for t in todo {
            if let Some(dw) = t.take_dirty(frame) {
                work.push(dw);
            }
        }
    }
    let taken = started.elapsed();
    let commands_before = stream.words().len();
    // Phase 2 (parallel): read memory, hash/detile dirty subresources/rows with
    // zero `watch` locks held.
    let stagings: Vec<Staging> = if work.is_empty() {
        Vec::new()
    } else if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        // LPT greedy bin-packing by estimated pixel count so large streamed
        // textures balance across workers instead of stacking on one core.
        // mac (`METAL_UPLOAD_WEIGHT`, from macbox 68188b2a): or by the bytes the
        // title wrote of a texture uploaded before (what the refresh hashes, and at most
        // detiles), and the size of one never uploaded.
        let by_written = upload_weight();
        let mut order: Vec<(usize, u64)> = work
            .iter()
            .enumerate()
            .map(|(i, dw)| {
                let w = if !by_written {
                    u64::from(dw.tex.width.max(1))
                        * u64::from(dw.tex.height.max(1))
                        * u64::from(dw.tex.depth_or_layers.max(1))
                } else if dw.tried && dw.tracked {
                    dw.copy.iter().map(|&(a, b)| b.saturating_sub(a) as u64).sum::<u64>().max(4096)
                } else {
                    dw.tex.est_bytes.max(4096)
                };
                (i, w)
            })
            .collect();
        order.sort_unstable_by_key(|&(_, w)| std::cmp::Reverse(w));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        let mut loads = vec![0u64; workers];
        for (idx, weight) in order {
            let best = loads
                .iter()
                .enumerate()
                .min_by_key(|&(_, &l)| l)
                .map_or(0, |(b, _)| b);
            buckets[best].push(&work[idx]);
            loads[best] = loads[best].saturating_add(weight);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                for dw in slice {
                    dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
                }
                (cmds, batch.finish())
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        for dw in &work {
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    };
    let done = started.elapsed();
    let parts = [scanned.as_nanos() as u64, (taken - scanned).as_nanos() as u64, (done - taken).as_nanos() as u64];
    REFRESH[0].fetch_add(1, Ordering::Relaxed);
    for (i, ns) in parts.into_iter().enumerate() {
        REFRESH[1 + i].fetch_add(ns, Ordering::Relaxed);
    }
    REFRESH[5].fetch_add(work.len() as u64, Ordering::Relaxed);
    // An upload is 14 words.
    REFRESH[6].fetch_add((stream.words().len().saturating_sub(commands_before) / 14) as u64, Ordering::Relaxed);
    if done.as_nanos() as u64 > REFRESH[7].load(Ordering::Relaxed) + REFRESH[8].load(Ordering::Relaxed) + REFRESH[9].load(Ordering::Relaxed) {
        for (i, ns) in parts.into_iter().enumerate() {
            REFRESH[7 + i].store(ns, Ordering::Relaxed);
        }
    }
    stagings
}

#[cfg(test)]
static TEST_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_DETILE_FAILS: AtomicU64 = AtomicU64::new(0);

/// The Metal pixel format a texture of `desc` is made in: its host format's,
/// with a depth target's typeless family as Metal's depth format.
fn pixel(desc: &ResourceDesc) -> u64 {
    let host = crate::resource::pc_format(desc.format);
    if desc.flags & DEPTH_FLAG != 0 {
        return match host {
            39..=41 => mtl::DEPTH32_FLOAT,
            53 | 55 | 56 => mtl::DEPTH16_UNORM,
            19..=22 | 44..=47 => mtl::DEPTH32_FLOAT_STENCIL8,
            f => format::pixel(f),
        };
    }
    format::pixel(host)
}

/// The Metal texture for title texture `resource`, made on first use.
pub(crate) fn texture(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    texture_of(memory as usize, &desc)
}

/// The Metal texture of title texture `resource` read in DXGI format
/// `dxgi`: its own where Metal views it so, else one of its memory in that
/// format (block formats of another class), made on first use.
pub(crate) fn texture_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let own = texture_of(memory as usize, &desc)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    if dxgi == 0 || wanted == mtl::INVALID || format::view_compatible(own.format, wanted) {
        return Some(own);
    }
    desc.format = dxgi;
    texture_of(memory as usize, &desc)
}

fn texture_of(memory: usize, desc: &ResourceDesc) -> Option<Arc<MetalTexture>> {
    let class = match pixel(desc) {
        f if format::compressed(f) => format::view_class(f),
        _ => 0,
    };
    let key = (crate::resource::memory_key(memory as u64, desc)?, class);
    let needed = usage_for(desc);
    let shard = texture_shard(memory);
    // Read-only fast path: parallel heap-sync threads avoid serializing on TEXTURES.
    {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = map.as_ref().and_then(|m| m.get(&key))
            && needed & !t.usage == 0
        {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
    }
    let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let mut more = 0;
    if let Some(t) = map.get(&key) {
        // Resources at the same memory share its texture, but Metal fixes
        // a texture's usage when it is made: a resource rendering into it
        // or writing it in shaders where an earlier one did not needs one
        // made with that usage too (rendering into one without faulted the
        // GPU). Its contents are the title's to set first, as for any
        // resource placed over others' memory.
        if needed & !t.usage == 0 {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
        more = t.usage;
    }
    let t = Arc::new(make(memory, desc, more)?);
    let inserted_new = map.insert(key, t.clone());
    if let Some(old) = inserted_new {
        static LOG_REMAKE: AtomicU64 = AtomicU64::new(0);
        if LOG_REMAKE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::warn!(
                memory = format_args!("{memory:#x}"),
                old_format = old.format,
                new_format = t.format,
                w = t.width,
                h = t.height,
                d = t.depth_or_layers,
                old_samples = old.samples,
                new_samples = t.samples,
                old_usage = old.usage,
                new_usage = t.usage,
                flags = desc.flags,
                "metal: texture remade"
            );
        }
        // Target heap slots do not hold `Arc<MetalTexture>`, so keep remade
        // targets alive; non-target textures are already pinned per slot in
        // `MetalHeap::slot_locks` and can be dropped safely.
        if old.target {
            REMADE.lock().unwrap_or_else(|e| e.into_inner()).push(old);
        }
    } else if !t.target {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory).or_default().push(key);
    }
    Some(t)
}

/// Textures replaced by one with more usage (heap slots may still name them).
static REMADE: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// `MTLTextureUsage` for a resource: shader read and pixel-format views,
/// render target for render targets and depth, shader write for unordered
/// access.
fn usage_for(desc: &ResourceDesc) -> u64 {
    let raw = pixel(desc);
    let writable = format::shader_writable(raw) || (raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1);
    1 | 0x10
        | if desc.flags & (RENDER_TARGET | DEPTH_FLAG) != 0 { 4 } else { 0 }
        | if desc.flags & UNORDERED != 0 && writable { 2 } else { 0 }
        | if desc.flags & UNORDERED != 0 && atomic_usage() && matches!(raw, mtl::R32_UINT | mtl::R32_SINT | mtl::RG32_UINT) {
            0x20
        } else {
            0
        }
}

/// mac: `METAL_TEXTURE_ATOMIC=1` (off by default; after BareMetalVI 9258ab3a4): unordered
/// textures of the formats Metal has atomics for (R32Uint, R32Sint, RG32Uint) are made with
/// `MTLTextureUsageShaderAtomic` (0x20). Translated programs do atomic operations on such
/// textures (`atomicBinOp` on a texture, `gdkrt-shader` `emit/lower.rs`), and Metal asks for
/// that usage: without it BareMetalVI's test saw every atomic OR on a 3D R32Uint texture land
/// in depth slice 0, which leaves the title's 27x15x192 grid of lights filled in one slice.
fn atomic_usage() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_TEXTURE_ATOMIC");
        if on {
            tracing::info!("METAL_TEXTURE_ATOMIC=1: unordered R32Uint, R32Sint and RG32Uint textures are made with the shader-atomic usage");
        }
        on
    })
}

/// A texture for `desc` at `memory`, with `more` usage than it needs.
fn make(memory: usize, desc: &ResourceDesc, more: u64) -> Option<MetalTexture> {
    let m = super::metal()?;
    let raw_format = pixel(desc);
    if raw_format == mtl::INVALID {
        return None;
    }
    let samples = desc.sample_count.max(1);
    // Apple GPUs do not allow `MTLTextureUsageShaderWrite` on RGB9E5Float,
    // so titles alias RGB9E5 textures as R32_UINT UAVs. Allocate single-sample
    // RGB9E5 textures as R32_UINT upfront so UAVs work without remaking the
    // backing texture; SRVs view them as RGB9E5Float.
    let format = if raw_format == mtl::RGB9E5_FLOAT && samples == 1 { mtl::R32_UINT } else { raw_format };
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    // Apple's Metal Shader Converter lowers DXIL Texture1D / Texture1DArray to
    // texture2d / texture2d_array (matching D3DMetal), and Apple GPUs silently
    // return zeros when reading MTLTextureType1D / 1DArray through a 2D view.
    // Back 1D textures with 2D / 2DArray of height 1 (which also supports mips
    // > 1 and shader writes).
    let kind = match desc.dimension {
        TEXTURE_1D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_1D => kind::TWO,
        TEXTURE_2D if samples > 1 && layers > 1 => kind::TWO_MULTISAMPLE_ARRAY,
        TEXTURE_2D if samples > 1 => kind::TWO_MULTISAMPLE,
        TEXTURE_2D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_2D => kind::TWO,
        TEXTURE_3D => kind::THREE,
        _ => return None,
    };
    // Shader read, pixel-format views; render target; shader write.
    // Give single-sample render/UAV/RGB9E5 textures `MTLTextureUsageShaderWrite`
    // upfront so aliased UAVs never force a remake, while leaving depth/stencil
    // and read-only sampled textures without ShaderWrite so Apple Silicon keeps
    // lossless compression (and never requests invalid depth ShaderWrite).
    let target = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 || more & 4 != 0;
    let upfront_write = if samples == 1
        && (target || raw_format == mtl::RGB9E5_FLOAT)
        && format::shader_writable(format)
    {
        2
    } else {
        0
    };
    let mut usage = usage_for(desc) | more | upfront_write;
    if !format::shader_writable(format) {
        usage &= !2;
    }
    let layout = if target { None } else { crate::resource::texture_layout(desc).map(|t| t.planes[0].layout.clone()) };
    let mips = crate::resource::mip_count(desc);
    let depth = if desc.dimension == TEXTURE_3D { u32::from(desc.depth_or_array_size) } else { 1 };
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { layers };
    let spans = layout.as_ref().map(|l| subresource_spans(l, slices, mips)).unwrap_or_default();
    let est_bytes = spans
        .iter()
        .map(|&(_, e)| e as u64)
        .max()
        .unwrap_or_else(|| {
            desc.width
                .saturating_mul(u64::from(desc.height.max(1)))
                .saturating_mul(u64::from(depth))
                .saturating_mul(u64::from(layers))
                .saturating_mul(u64::from(samples))
                .saturating_mul(4)
        })
        .max(4096);
    let made = m.texture(TextureArgs {
        kind,
        format,
        width: desc.width,
        height: u64::from(desc.height.max(1)),
        depth: u64::from(depth),
        layers: u64::from(layers),
        levels: u64::from(mips),
        samples: u64::from(samples),
        usage,
        // Private: the GPU's memory only; uploads come by blit.
        storage: 2,
        ..Default::default()
    })?;
    Some(MetalTexture {
        handle: made.handle,
        resource_id: made.resource_id,
        format,
        console_format: desc.format,
        kind,
        width: desc.width as u32,
        height: desc.height.max(1),
        depth_or_layers: if desc.dimension == TEXTURE_3D { depth } else { layers },
        mips,
        samples,
        target,
        gpu_written: AtomicBool::new(target),
        usage,
        memory,
        layout,
        spans,
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tried: AtomicBool::new(false),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        needs_mip_upload: AtomicBool::new(false),
        checked: AtomicU64::new(u64::MAX),
        sum: AtomicU64::new(0),
        uploading: AtomicBool::new(false),
        listed: AtomicBool::new(false),
        live_slots: AtomicUsize::new(0),
        last_used: AtomicU64::new(crate::frame::current()),
        est_bytes,
        views: RwLock::new(HashMap::new()),
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
        marks: RefreshMarks::default(),
    })
}

/// Marks `t` as GPU-written when an unordered-access view is created for it.
pub(crate) fn note_unordered(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
}

/// Marks `t` as GPU-written when a render pass targets it.
pub(crate) fn note_target(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
}

/// Standard pooled staging chunk size (8 MiB) and maximum chunks retained
/// in the free pool (64 MiB across parallel detile workers). Chunks are
/// suballocated from Metal's shared `buf_heaps` (`make_buffer`), avoiding
/// per-upload `VirtualAlloc` / `newBufferWithBytesNoCopy` / residency-set churn.
const CHUNK_BYTES: usize = 8 << 20;
const MAX_POOLED_CHUNKS: usize = 8;

/// `METAL_STAGING_POOL=<MiB>` (unset: 64, and nothing ahead): how much staging memory
/// the free pool keeps, in standard chunks, half of it made ahead on a thread of its own at
/// the first upload; with it set, chunks of 16 and 32 MiB (a 4096x4096 texture's first mip)
/// are kept as well, a sixteenth as many of each.
///
/// Every worker of a refresh takes a chunk and holds it until the GPU has copied from it, a
/// frame or two later, so even a quiet frame took more than 8 could give back: 13 new buffers
/// a frame in the opening, 20 where a scene streams in (1 December). A new buffer is cut from
/// one of the bridge's 256 MiB heaps under one lock, with the title's own allocations; when
/// that needs a new heap every worker waits for it: 10 to 28 ms for a 13x1 texture, 78 % of
/// the time of the textures a refresh spent over 6 ms on (7.9 s of 10.2 s in the 45 s after
/// the opening's chapter card), and the refresh keeps the title's frame waiting.
fn staging_pool() -> (usize, bool) {
    static POOL: OnceLock<(usize, bool)> = OnceLock::new();
    *POOL.get_or_init(|| {
        let mib = std::env::var("METAL_STAGING_POOL").ok().and_then(|v| v.trim().parse::<usize>().ok());
        match mib {
            Some(mib) if mib >= 64 => {
                let chunks = (mib.min(4096) << 20) / CHUNK_BYTES;
                tracing::info!(chunks, "METAL_STAGING_POOL: staging chunks of 8 MiB kept for the texture uploads, half of them made ahead");
                (chunks, true)
            }
            _ => (MAX_POOLED_CHUNKS, false),
        }
    })
}

/// The bigger chunks kept with [`staging_pool`] set, and the free ones by size.
const BIG_CHUNKS: [usize; 2] = [16 << 20, 32 << 20];
static FREE_BIG_CHUNKS: [Mutex<Vec<RawChunk>>; 2] = [const { Mutex::new(Vec::new()) }; 2];

/// Makes half of [`staging_pool`]'s chunks on a thread of its own, once, so that the first
/// scene to stream in finds them.
fn stage_ahead() {
    static STARTED: OnceLock<()> = OnceLock::new();
    let (chunks, ahead) = staging_pool();
    if !ahead {
        return;
    }
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("gdkrt metal staging".into()).spawn(move || {
            let Some(m) = super::metal() else { return };
            for _ in 0..chunks / 2 {
                let Some(b) = m.new_buffer(CHUNK_BYTES) else { return };
                let raw = RawChunk { at: b.cpu as *mut u8, len: CHUNK_BYTES, handle: b.handle, virtual_alloc: false };
                let mut pool = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
                if pool.len() >= chunks {
                    drop(pool);
                    m.release(raw.handle);
                    return;
                }
                pool.push(raw);
            }
        });
    });
}

struct RawChunk {
    at: *mut u8,
    len: usize,
    handle: Handle,
    /// True if `at` came from `VirtualAlloc` (must be freed on drop); false
    /// when backed by `m.make_buffer` (owned by the Metal buffer).
    virtual_alloc: bool,
}

// SAFETY: plain memory of ours and a retained Metal buffer.
unsafe impl Send for RawChunk {}
// SAFETY: as above.
unsafe impl Sync for RawChunk {}

static FREE_CHUNKS: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());

struct StagingChunk {
    raw: Option<RawChunk>,
}

impl StagingChunk {
    fn acquire(min_bytes: usize) -> Option<Self> {
        stage_ahead();
        let size = if min_bytes <= CHUNK_BYTES {
            if let Some(raw) = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner()).pop() {
                return Some(Self { raw: Some(raw) });
            }
            CHUNK_BYTES
        } else if let Some(class) = BIG_CHUNKS.iter().position(|&big| staging_pool().1 && min_bytes <= big) {
            if let Some(raw) = FREE_BIG_CHUNKS[class].lock().unwrap_or_else(|e| e.into_inner()).pop() {
                return Some(Self { raw: Some(raw) });
            }
            BIG_CHUNKS[class]
        } else {
            min_bytes.next_multiple_of(1 << 16)
        };
        let m = super::metal()?;
        if let Some(b) = m.new_buffer(size) {
            return Some(Self {
                raw: Some(RawChunk { at: b.cpu as *mut u8, len: size, handle: b.handle, virtual_alloc: false }),
            });
        }
        // SAFETY: fallback allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        let Some(w) = m.wrap(at, size) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            return None;
        };
        Some(Self { raw: Some(RawChunk { at, len: size, handle: w.handle, virtual_alloc: true }) })
    }

    fn raw(&self) -> &RawChunk {
        self.raw.as_ref().expect("live staging chunk")
    }
}

impl Drop for StagingChunk {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else { return };
        let (kept, bigger) = staging_pool();
        if raw.len == CHUNK_BYTES {
            let mut pool = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < kept {
                pool.push(raw);
                return;
            }
        } else if let Some(class) = BIG_CHUNKS.iter().position(|&big| bigger && raw.len == big) {
            let mut pool = FREE_BIG_CHUNKS[class].lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < (kept / 16).max(1) {
                pool.push(raw);
                return;
            }
        }
        if let Some(m) = super::metal() {
            m.release(raw.handle);
        }
        if raw.virtual_alloc {
            // SAFETY: ours, no longer read by the GPU.
            unsafe { VirtualFree(raw.at.cast(), 0, MEM_RELEASE) };
        }
    }
}

/// mac: `METAL_SKIP_DETACHED=1` (off by default; from macbox 7a267fdc): in a texture
/// whose memory lies in a direct Metal physical reservation, pages no wrap covers are views
/// the title unmapped, detached and zeroed: a refresh takes them as zeros without copying
/// them from title memory to hash them, and a subresource wholly on such pages as empty
/// without reading it. `gdkrt-hle`'s `xmem::map` then enters a view's wrap before the
/// write watch hears of the mapping, so that a refresh never takes a newly mapped page for
/// a detached one. A page whose wrap Metal refused would be taken for zeros too.
pub(crate) fn skip_detached() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_SKIP_DETACHED");
        if on {
            tracing::info!("METAL_SKIP_DETACHED=1: a texture refresh takes unwrapped pages in direct Metal reservations as zeros, uncopied and unhashed");
        }
        on
    })
}

/// mac: `METAL_TEXTURE_TRIMS=1` (off by default): two savings in a texture's refresh
/// that leave what is uploaded as it is. A page the title wrote is copied from its memory to
/// be hashed against what was uploaded, and the subresources on it were then copied again to
/// be detiled (63 MiB copied for 37 MiB staged a frame where a scene streams in, 1 December,
/// and the copies are over half of the time of the textures a refresh spends long on): a
/// span the page check copied whole is not read a second time. And the small mips of a
/// texture, which share one span of its memory, are hashed once instead of once each (from
/// pragyaangaur d0495ab2).
fn texture_trims() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_TEXTURE_TRIMS");
        if on {
            tracing::info!("METAL_TEXTURE_TRIMS=1: a refreshed texture's pages are copied once, and mips sharing a span hashed once");
        }
        on
    })
}

/// mac: `METAL_DIRECT_READS=1` (off by default; from macbox 60c3ac4c): a texture
/// whose memory lies in a live direct Metal physical reservation (one region committed for
/// the run of the reservation, whose pages the runtime swaps in place) has its pages read
/// for hashing and detiling with a plain copy, where every 64 KiB page and every span went
/// through the kernel's checked copy (`crate::host::copy_mapped`, a `ReadProcessMemory`
/// call each, which takes Wine's virtual-memory lock as every protection call does). The
/// reservation cannot be released meanwhile: the copy is made under the write watch's
/// shared lock on the reservations (`crate::watch::with_metal_physical_read`), which the
/// release takes for writing before the memory goes; the lock is held for one texture's
/// page check or its reads at a time, never across a detile. Textures elsewhere are read
/// as before. With it, and without `METAL_TEXTURE_TRIMS` (which keeps the page
/// check's copies for the detile), a written page is hashed from one 64 KiB scratch page
/// instead of from its place in the texture-sized buffer, and the spans read for one
/// texture are joined where they overlap or touch.
fn direct_reads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_DIRECT_READS");
        if on {
            tracing::info!(
                "METAL_DIRECT_READS=1: a texture refresh reads textures in live direct Metal reservations with plain copies, under the reservations' shared lock"
            );
        }
        on
    })
}

/// mac: `METAL_ZERO_COPY=1` (off by default; from macbox 68188b2a): four more
/// savings in a texture's refresh. Written pages that lie wholly in mips no view shows yet
/// are not hashed (those mips are uploaded whole when first viewed). A subresource with a
/// changed page wholly inside it is detiled without being hashed whole first (it is then
/// uploaded whenever a page of it changes again, without the whole-subresource comparison).
/// With `METAL_SKIP_DETACHED`, the wraps over the texture are looked up once a
/// refresh instead of once a page and subresource. And with `METAL_DIRECT_READS`, a
/// texture in a live direct Metal physical reservation has its written pages hashed where
/// they lie, and is detiled from its memory with no copy in between, under the
/// reservations' shared lock; not a texture with a subresource big enough to be detiled on
/// several threads (512 KiB and 128 rows), which is copied and detiled as without the
/// switch, because the lock must not be held while waiting for other threads.
fn zero_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("METAL_ZERO_COPY");
        if on {
            tracing::info!(
                direct_reads = direct_reads(),
                skip_detached = skip_detached(),
                "METAL_ZERO_COPY=1: a texture refresh hashes only pages of viewed mips, trusts a changed page for its subresource, and (with direct_reads) hashes and detiles textures in live direct Metal reservations in place"
            );
        }
        on
    })
}

/// mac (`METAL_DIRECT_READS`): runs `f` with whether `[at, at + len)` may be read
/// with plain loads while `f` runs: true only with the switch, inside a live direct Metal
/// physical reservation, which the write watch then keeps from being released until `f`
/// returns (its shared lock on the reservations is held). With true, `f` must not wait
/// for other threads' work (a parallel detile or copy: a thread that waits so runs other
/// work meanwhile) nor ask the write watch about reservations: a release waiting for the
/// lock would hang a second shared hold of the same thread. With false no lock is held.
fn with_direct_read<R>(at: usize, len: usize, f: impl FnOnce(bool) -> R) -> R {
    if !direct_reads() || !crate::watch::in_metal_physical_reservation(at, len) {
        return f(false);
    }
    // Asked again under the lock: only that answer holds while `f` runs.
    let mut f = Some(f);
    let done = crate::watch::with_metal_physical_read(at, len, |live| {
        if !live {
            return None;
        }
        f.take().map(|f| f(true))
    });
    match (done, f) {
        (Some(done), _) => done,
        (None, Some(f)) => f(false),
        (None, None) => unreachable!("run under the lock or not at all"),
    }
}

/// mac: bytes detiled into staging since the last [`log_refresh`].
static STAGED_BYTES: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct StagingBatch {
    done: Vec<StagingChunk>,
    current: Option<(StagingChunk, usize)>,
}

impl StagingBatch {
    fn alloc(&mut self, bytes: usize) -> Option<(Handle, u64, *mut u8, usize)> {
        STAGED_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
        let aligned = bytes.next_multiple_of(256).max(256);
        let need_new = match &self.current {
            Some((chunk, used)) => used.checked_add(aligned).is_none_or(|end| end > chunk.raw().len),
            None => true,
        };
        if need_new {
            if let Some((old, _)) = self.current.take() {
                self.done.push(old);
            }
            let chunk = StagingChunk::acquire(aligned)?;
            self.current = Some((chunk, 0));
        }
        let (chunk, used) = self.current.as_mut()?;
        let offset = *used;
        *used += aligned;
        let raw = chunk.raw();
        // SAFETY: `offset + bytes <= offset + aligned <= raw.len`.
        let ptr = unsafe { raw.at.add(offset) };
        Some((raw.handle, offset as u64, ptr, offset))
    }

    fn rewind(&mut self, prev_used: usize) {
        if let Some((_, used)) = self.current.as_mut() {
            *used = prev_used;
        }
    }

    fn finish(mut self) -> Option<Staging> {
        if let Some((chunk, used)) = self.current.take()
            && used > 0
        {
            self.done.push(chunk);
        }
        (!self.done.is_empty()).then_some(Staging { _chunks: self.done })
    }
}

/// Staging memory of ours holding detiled texels, wrapped for the GPU;
/// returned to the pool (or freed) when dropped, which must come after the
/// GPU copied from it.
pub(crate) struct Staging {
    _chunks: Vec<StagingChunk>,
}

// SAFETY: plain memory of ours and retained Metal buffers.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

thread_local! {
    /// Reusable tiled-read scratch buffer to avoid allocating/zeroing per texture.
    static TILED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// mac (`METAL_DIRECT_READS`, from macbox 60c3ac4c): one 64 KiB page a written
    /// page is copied to for its hash, so that textures found written but unchanged touch
    /// the same cache lines each time and none of [`TILED`].
    static PAGE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Per subresource of `layout` (`mips` per array slice; 3D textures have 1
/// slice), the byte span `[from, to)` in tiled memory rounded out to tile
/// alignment.
fn subresource_spans(layout: &gdkrt_formats::texture::Layout, slices: u32, mips: u32) -> Vec<(usize, usize)> {
    use gdkrt_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    let count = slices.saturating_mul(mips);
    (0..count)
        .map(|i| {
            let (slice, mip) = (i / mips, i % mips);
            let m = layout.mips.get(mip as usize)?;
            let (z0, z1) = if d.dimension == Dimension::Tex3d { (0, m.depth.max(1) - 1) } else { (slice, slice) };
            let first = layout.offset(mip, 0, 0, z0).ok()?;
            let last = layout.offset(mip, m.width.max(1) - 1, m.height.max(1) - 1, z1).ok()? + u64::from(d.element_bytes);
            let (from, to) = (first / block * block, last.div_ceil(block) * block);
            Some((from as usize, (to.min(layout.size)) as usize))
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

/// Fast content hash of a subresource's tiled bytes: `1` if every byte is 0,
/// else `(hash | 2)` (never 0 or 1).
fn hash_bytes(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut h0 = 0xcbf2_9ce4_8422_2325u64;
    let mut h1 = 0xaf63_dc4c_8601_ec8cu64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    let mut h3 = 0x517c_c1b7_2722_0a95u64;
    let mut nz = 0u64;
    let (blocks, rest) = bytes.as_chunks::<32>();
    for b in blocks {
        let w0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(b[24..32].try_into().unwrap());
        nz |= w0 | w1 | w2 | w3;
        h0 = (h0 ^ w0).wrapping_mul(PRIME);
        h1 = (h1 ^ w1).wrapping_mul(PRIME);
        h2 = (h2 ^ w2).wrapping_mul(PRIME);
        h3 = (h3 ^ w3).wrapping_mul(PRIME);
    }
    let mut h = ((h0 ^ h1.rotate_left(17)).wrapping_mul(PRIME) ^ h2.rotate_left(31)).wrapping_mul(PRIME) ^ h3.rotate_left(47);
    let (tail, last) = rest.as_chunks::<8>();
    for c in tail {
        let w = u64::from_le_bytes(*c);
        nz |= w;
        h = (h ^ w).wrapping_mul(PRIME);
    }
    for &b in last {
        nz |= u64::from(b);
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    if nz == 0 { 1 } else { h | 4 }
}

fn all_pages_unmapped(unmapped: &BTreeSet<usize>, a0: usize, b0: usize) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    (a0 / page..b0.div_ceil(page)).all(|p| unmapped.contains(&p))
}

/// From macbox 60c3ac4c: copies `len` bytes of title memory at `src` to `dst`. With
/// `direct_res` the caller holds `crate::watch::with_metal_physical_read`, which said that
/// `[src, src + len)` lies in a live direct Metal physical reservation: committed memory
/// that stays so while the caller holds on, read with a plain copy. Else through the
/// kernel, which stops at a page that is not there instead of faulting.
#[inline]
fn copy_title_bytes(dst: *mut u8, src: *const u8, len: usize, direct_res: bool) {
    if len == 0 {
        return;
    }
    if direct_res {
        // SAFETY: the caller holds the reservations' shared lock over a live direct Metal
        // physical reservation that holds `[src, src + len)`: committed for as long as it
        // is reserved, and not released while the lock is held; `dst` is `len` bytes of
        // ours.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    } else {
        crate::host::copy_mapped(dst, src, len, false);
    }
}

fn read_span(dst: &mut [u8], start: usize, a: usize, b: usize, unmapped: &BTreeSet<usize>, direct_res: bool) {
    if a >= b {
        return;
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() || unmapped.range(a0 / page..b0.div_ceil(page)).next().is_none() {
        copy_title_bytes(dst[a..b].as_mut_ptr(), a0 as *const u8, b - a, direct_res);
        return;
    }
    let mut cursor = a0;
    while cursor < b0 {
        if unmapped.contains(&(cursor / page)) {
            let end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            dst[cursor - start..end - start].fill(0);
            cursor = end;
        } else {
            let mut end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            while end < b0 && !unmapped.contains(&(end / page)) {
                end = ((end / page) + 1).saturating_mul(page).min(b0);
            }
            copy_title_bytes(dst[cursor - start..end - start].as_mut_ptr(), cursor as *const u8, end - cursor, direct_res);
            cursor = end;
        }
    }
}

/// A checksum of `len` bytes at `at`: a word every 256 bytes of a kernel
/// copy of them (the title may unmap the memory meanwhile; the copy fails
/// instead of faulting; reading word by word through the kernel cost tens
/// of ms per texture); 1 for memory not all there. Only for memory the
/// write watch does not track.
fn sampled_sum(at: usize, len: usize) -> u64 {
    TILED.with(|buf| {
        let mut bytes = buf.borrow_mut();
        if bytes.len() < len {
            bytes.resize(len, 0);
        }
        let slice = &mut bytes[..len];
        if !crate::host::read_into(at as *const u8, slice) {
            return 1;
        }
        let mut sum = 0x9e37_79b9_7f4a_7c15u64;
        for offset in (0..len.saturating_sub(8)).step_by(256) {
            let word = u64::from_le_bytes(slice[offset..offset + 8].try_into().unwrap());
            sum = (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
        }
        sum | 1
    })
}

/// A take's parts, as [`DirtyWork`] keeps them: tracked, tried, copy, zero, sum.
type DirtyParts = (bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64);

impl MetalTexture {
    /// A view of it in `format` (a Metal pixel format) as `kind`, over
    /// levels `[level, level + levels)` and slices `[slice, slice + slices)`,
    /// with optional channel `swizzle` (0: identity); the texture itself when
    /// that is all of it in its own format with identity swizzle.
    pub(crate) fn view(&self, key: ViewKey) -> Option<Object> {
        let (format, kind, level, levels, slice, slices, swizzle) = key;
        // Metal stops the process on a view it does not make.
        if !format::view_compatible(self.format, format) {
            return None;
        }
        let full_slices = if self.kind == kind::THREE { 1 } else { self.depth_or_layers };
        if format == self.format
            && kind == self.kind
            && level == 0
            && levels == self.mips
            && slice == 0
            && slices == full_slices
            && swizzle == 0
        {
            return Some(Object { handle: self.handle, resource_id: self.resource_id });
        }
        if let Some(v) = self.views.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Some(*v);
        }
        let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = views.get(&key) {
            return Some(*v);
        }
        let v = super::metal()?.texture_view(ViewArgs {
            texture: self.handle,
            format,
            kind,
            level: u64::from(level),
            levels: u64::from(levels),
            slice: u64::from(slice),
            slices: u64::from(slices),
            swizzle,
            ..Default::default()
        })?;
        views.insert(key, v);
        Some(v)
    }

    /// Lazily creates a compute-writable twin (colour textures for the depth
    /// and optional stencil planes) so compute UAV writes of 16-bit/32-bit
    /// depth and 8-bit stencil can be converted cleanly into this depth texture.
    pub(crate) fn depth_twin(&self) -> Option<&DepthTwin> {
        self.twin
            .get_or_init(|| {
                if self.samples != 1 || !format::has_depth(self.format) || self.kind == kind::THREE {
                    return None;
                }
                let (formats, is_u16): (&[u64], bool) = match self.console_format {
                    53 | 55 => (&[mtl::R16_UINT], true),
                    39..=41 => (&[mtl::R32_UINT], false),
                    118..=120 => (&[mtl::R16_UINT, mtl::R8_UINT], true),
                    19..=22 | 44..=47 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ if self.format == mtl::DEPTH16_UNORM => (&[mtl::R16_UINT], true),
                    _ if self.format == mtl::DEPTH32_FLOAT => (&[mtl::R32_UINT], false),
                    _ if self.format == mtl::DEPTH32_FLOAT_STENCIL8 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ => return None,
                };
                let m = super::metal()?;
                let mut planes = Vec::with_capacity(formats.len());
                for &fmt in formats {
                    let made = m.texture(TextureArgs {
                        kind: self.kind,
                        format: fmt,
                        width: u64::from(self.width),
                        height: u64::from(self.height),
                        depth: 1,
                        layers: u64::from(self.depth_or_layers.max(1)),
                        levels: u64::from(self.mips.max(1)),
                        samples: 1,
                        usage: 1 | 2 | 0x10,
                        storage: 2,
                        ..Default::default()
                    })?;
                    planes.push(Arc::new(MetalTexture {
                        handle: made.handle,
                        resource_id: made.resource_id,
                        format: fmt,
                        console_format: 0,
                        kind: self.kind,
                        width: self.width,
                        height: self.height,
                        depth_or_layers: self.depth_or_layers,
                        mips: self.mips,
                        samples: 1,
                        target: true,
                        gpu_written: AtomicBool::new(true),
                        usage: 1 | 2 | 0x10,
                        memory: 0,
                        layout: None,
                        spans: Vec::new(),
                        state: Mutex::new(RefreshState::default()),
                        tracked: Mutex::new(None),
                        tracked_state: AtomicU8::new(2),
                        tracked_bit: AtomicU32::new(u32::MAX),
                        tried: AtomicBool::new(true),
                        min_viewed_mip: AtomicU8::new(0),
                        needs_mip_upload: AtomicBool::new(false),
                        checked: AtomicU64::new(u64::MAX),
                        sum: AtomicU64::new(0),
                        uploading: AtomicBool::new(false),
                        listed: AtomicBool::new(false),
                        live_slots: AtomicUsize::new(0),
                        last_used: AtomicU64::new(0),
                        est_bytes: 0,
                        views: RwLock::new(HashMap::new()),
                        twin: OnceLock::new(),
                        written: AtomicU64::new(u64::MAX),
                        marks: RefreshMarks::default(),
                    }));
                }
                tracing::info!(
                    console = self.console_format,
                    format = self.format,
                    w = self.width,
                    h = self.height,
                    layers = self.depth_or_layers,
                    mips = self.mips,
                    is_u16,
                    planes = planes.len(),
                    "metal: created writable depth twin"
                );
                Some(DepthTwin { planes, is_u16, newer: AtomicU8::new(DEPTH) })
            })
            .as_ref()
    }

    pub(crate) fn twin_newer(&self) -> Option<&AtomicU8> {
        self.twin.get().and_then(Option::as_ref).map(|t| &t.newer)
    }

    /// Records compute conversions between this depth/stencil texture and its
    /// writable twin (`to_depth`: twin -> depth/stencil, else depth/stencil -> twin).
    pub(crate) fn record_twin_sync(&self, to_depth: bool, stream: &mut Stream) -> bool {
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return false;
        };
        let layers = self.depth_or_layers.max(1);
        let mips = self.mips.max(1);
        let depth_mode = match (twin.is_u16, to_depth) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        let twin_fmt = if twin.is_u16 { mtl::R16_UINT } else { mtl::R32_UINT };
        let mut any = false;
        for slice in 0..layers {
            for level in 0..mips {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                if let (Some(tv), Some(dv)) = (
                    twin.planes[0].view((twin_fmt, kind::TWO, level, 1, slice, 1, 0)),
                    self.view((self.format, kind::TWO, level, 1, slice, 1, 0)),
                ) {
                    let (src, dst) = if to_depth { (tv.handle, dv.handle) } else { (dv.handle, tv.handle) };
                    stream.sync_depth(depth_mode, src, dst, w, h);
                    any = true;
                }
                if let Some(st_plane) = twin.planes.get(1)
                    && format::has_stencil(self.format)
                    && let (Some(tv), Some(sv)) = (
                        st_plane.view((mtl::R8_UINT, kind::TWO, level, 1, slice, 1, 0)),
                        self.view((mtl::X32_STENCIL8, kind::TWO, level, 1, slice, 1, 0)),
                    )
                {
                    let (src, dst) = if to_depth { (tv.handle, sv.handle) } else { (sv.handle, tv.handle) };
                    stream.sync_depth(if to_depth { 4 } else { 5 }, src, dst, w, h);
                    any = true;
                }
            }
        }
        any
    }

    /// Attaches a write-watch tracker for this texture if eligible (`tracked_state == 0`).
    fn ensure_tracked(&self) -> bool {
        match self.tracked_state.load(Ordering::Acquire) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        let Some(layout) = self.layout.as_ref() else {
            self.tracked_state.store(2, Ordering::Release);
            return false;
        };
        let end = self.memory + layout.size as usize;
        let made = crate::watch::track(self.memory, layout.size as usize, true)
            .filter(|t| t.untracked(self.memory, end).is_empty());
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if self.tracked_state.load(Ordering::Relaxed) != 0 {
            let st = self.tracked_state.load(Ordering::Relaxed);
            drop(g);
            drop(made);
            return st == 1;
        }
        match made {
            Some(t) => {
                self.tracked_bit.store(t.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                *g = Some(t);
                self.tracked_state.store(1, Ordering::Release);
                true
            }
            None => {
                self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                self.tracked_state.store(2, Ordering::Release);
                false
            }
        }
    }

    /// Drops this texture's write-watch tracker (called outside `VIEWED` / descriptor locks).
    fn detach_tracked(&self) {
        let old = self.take_tracked();
        drop(old);
    }

    /// Detaches this texture's write-watch tracker and returns it (called outside `VIEWED` /
    /// descriptor locks), for the caller to drop: several at once through
    /// `crate::watch::Tracked::drop_many` (`METAL_REFRESH_BATCH`).
    fn take_tracked(&self) -> Option<crate::watch::Tracked> {
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
        if self.tracked_state.load(Ordering::Relaxed) == 1 {
            self.tracked_state.store(0, Ordering::Release);
        }
        g.take()
    }

    /// The GPU wrote the texture (a copy into it): mark it GPU-written so
    /// stale CPU memory is never uploaded over it (matching D3D12's `host_written`).
    pub(crate) fn gpu_wrote(&self) {
        self.written.store(crate::frame::current(), Ordering::Relaxed);
        self.gpu_written.store(true, Ordering::Relaxed);
        self.tried.store(true, Ordering::Relaxed);
    }

    /// Records into `stream` the upload of what the title wrote into the
    /// memory, if it was never uploaded or changed since (looked at once in
    /// frame `frame`); the staging memory to keep until the GPU has run the
    /// stream.
    #[cfg(test)]
    pub(crate) fn refresh(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    /// Like [`refresh`], without the once-per-frame `checked` short-circuit,
    /// for copy sources (`CopyTextureRegion`) whose memory may have been
    /// written again later in the same frame.
    pub(crate) fn refresh_now(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let prev = self.min_viewed_mip.swap(0, Ordering::AcqRel);
        if prev != 0 {
            self.needs_mip_upload.store(true, Ordering::Release);
        }
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, true)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    /// mac (`METAL_HOT_PEEK`): whether refresh pass `pass` looks at the texture's
    /// written pages without taking them: its streak is long enough, the pass before found
    /// it written too, and this is not a pass that takes every such texture's pages again
    /// ([`PEEK_RETAKE`]).
    fn peeking(&self, pass: u64) -> bool {
        let Some(k) = hot_peek() else { return false };
        !pass.is_multiple_of(PEEK_RETAKE)
            && self.marks.hot_streak.load(Ordering::Relaxed) >= k
            && self.marks.hot_pass.load(Ordering::Relaxed).wrapping_add(1) == pass
    }

    /// mac (`METAL_HOT_PEEK`): refresh pass `pass` found pages of the texture
    /// written (it was uploaded before, and no mip of it is wanted): its streak grows if
    /// the pass before did too, else starts again. [`MetalTexture::detile_dirty_inner`]
    /// ends it when bytes of the texture's own changed.
    fn note_written(&self, pass: u64) {
        if hot_peek().is_none() {
            return;
        }
        let last = self.marks.hot_pass.swap(pass, Ordering::Relaxed);
        if last.wrapping_add(1) == pass {
            let n = self.marks.hot_streak.load(Ordering::Relaxed);
            self.marks.hot_streak.store(n.saturating_add(1), Ordering::Relaxed);
        } else if last != pass {
            self.marks.hot_streak.store(1, Ordering::Relaxed);
        }
    }

    fn take_dirty(self: &Arc<Self>, frame: u64) -> Option<DirtyWork> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        Some(DirtyWork { tex: self.clone(), tracked, tried, copy, zero, sum })
    }

    fn take_dirty_inner(&self, frame: u64, force_check: bool) -> Option<DirtyParts> {
        if self.target || self.gpu_written.load(Ordering::Relaxed) {
            return None;
        }
        let prev_frame = self.checked.swap(frame, Ordering::Relaxed);
        if !force_check && prev_frame == frame {
            return None;
        }
        let layout = self.layout.as_ref()?;
        let (memory, len) = (self.memory, layout.size as usize);
        if len == 0 {
            return None;
        }
        let tried = self.tried.load(Ordering::Relaxed);
        let mip_needed = self.needs_mip_upload.swap(false, Ordering::AcqRel);
        let slices = if layout.desc.dimension == gdkrt_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        if slices.saturating_mul(mips) == 0 {
            return None;
        }
        let is_tracked = self.ensure_tracked();
        let (copy, zero, sum) = if is_tracked {
            let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            let t = g.as_ref()?;
            if tried && !mip_needed && t.clean() {
                return None;
            }
            // mac (`METAL_HOT_PEEK`): a texture on its streak is looked at
            // without a take: its changed pages stay changed and unguarded, and are
            // read and hashed below as taken ones are. Not for a copy's source
            // (`force_check`), a first upload or a wanted mip.
            let settled = tried && !mip_needed && !force_check;
            let pass = PASS.load(Ordering::Relaxed);
            let peek = settled && self.peeking(pass);
            let (copy, zero) =
                if peek { (t.peek(memory, memory + len), Vec::new()) } else { t.take_split(memory, memory + len) };
            if tried && !mip_needed && copy.is_empty() && zero.is_empty() {
                return None;
            }
            if settled {
                self.note_written(pass);
            }
            if peek {
                let page = crate::watch::PAGE;
                PEEKS[0].fetch_add(1, Ordering::Relaxed);
                PEEKS[1].fetch_add(
                    copy.iter().map(|&(from, to)| (to.div_ceil(page) - from / page) as u64).sum::<u64>(),
                    Ordering::Relaxed,
                );
            }
            (copy, zero, 0)
        } else {
            let sum = sampled_sum(memory, len);
            if tried && !mip_needed && self.sum.load(Ordering::Relaxed) == sum {
                return None;
            }
            (Vec::new(), Vec::new(), sum)
        };
        if self.uploading.swap(true, Ordering::Acquire) {
            if mip_needed {
                self.needs_mip_upload.store(true, Ordering::Release);
                // mac (`METAL_QUIET_LIST`): found again by the next pass.
                QUIET_ALL.store(true, Ordering::Release);
            }
            if is_tracked {
                let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_ref() {
                    t.retry(&copy);
                    t.retry(&zero);
                }
            }
            return None;
        }
        Some((is_tracked, tried, copy, zero, sum))
    }

    fn detile_dirty(&self, dw: &DirtyWork, cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) {
        if !refresh_who() {
            self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch);
            return;
        }
        // mac (`METAL_REFRESH_WHO`): the same, and what became of the texture counted.
        let before = cmds.len();
        WHO_PAGES.with(|p| p.set((0, 0)));
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch);
        let (written, changed) = WHO_PAGES.with(std::cell::Cell::get);
        self.note_who(dw, written, changed, &cmds[before..]);
    }

    /// mac (`METAL_REFRESH_WHO`): whether its memory starts or ends inside a 64 KiB
    /// page, which it then shares with other memory: a write there marks the texture too.
    fn shares_a_page(&self) -> bool {
        let page = crate::watch::PAGE;
        let len = self.layout.as_ref().map_or(0, |l| l.size as usize);
        !self.memory.is_multiple_of(page) || !(self.memory + len).is_multiple_of(page)
    }

    /// mac (`METAL_REFRESH_WHO`): one refresh that found the texture written (`dw`)
    /// hashed `written` pages of it, found `changed` of them changed and recorded
    /// `uploads`: counted for the line ([`WHO`]) and for the texture.
    fn note_who(&self, dw: &DirtyWork, written: u32, changed: u32, uploads: &[UploadCmd]) {
        let add = |i: usize, n: u64| {
            WHO[i].fetch_add(n, Ordering::Relaxed);
        };
        let kib = uploads.iter().map(|c| c.image.saturating_mul(u64::from(c.size[2].max(1)))).sum::<u64>() >> 10;
        let uploaded = !uploads.is_empty();
        add(
            match (dw.tried, uploaded, changed != 0) {
                (false, ..) => 0,
                (true, true, _) => 3,
                (true, false, true) => 2,
                (true, false, false) => 1,
            },
            1,
        );
        add(4, u64::from(written));
        add(5, u64::from(changed));
        if self.marks.forgotten.load(Ordering::Relaxed) {
            add(6, 1);
            add(7, u64::from(uploaded));
            add(8, kib);
        }
        add(9, u64::from(self.shares_a_page()));
        add(10, u64::from(!dw.tracked));
        add(11, kib);
        let mine = &self.marks.who;
        mine[0].fetch_add(1, Ordering::Relaxed);
        mine[1].fetch_add(u32::from(changed != 0 || !dw.tried), Ordering::Relaxed);
        mine[2].fetch_add(u32::from(uploaded), Ordering::Relaxed);
        mine[3].fetch_add(kib.min(u64::from(u32::MAX)) as u32, Ordering::Relaxed);
    }

    #[allow(clippy::too_many_arguments)]
    fn detile_dirty_inner(
        &self,
        is_tracked: bool,
        tried: bool,
        copy: &[(usize, usize)],
        zero: &[(usize, usize)],
        sum: u64,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
    ) {
        let Some(layout) = self.layout.as_ref() else {
            self.uploading.store(false, Ordering::Release);
            return;
        };
        let (memory, len) = (self.memory, layout.size as usize);
        let slices = if layout.desc.dimension == gdkrt_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        let sub_count = slices.saturating_mul(mips) as usize;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.hashes.len() != sub_count {
            st.hashes.resize(sub_count, 0);
        }
        let span = |sub: usize| self.spans.get(sub).copied().unwrap_or((0, len));
        let page = crate::watch::PAGE;
        let first_page = memory / page;
        let num_pages = (memory + len).div_ceil(page).saturating_sub(first_page);
        if is_tracked && st.page_hashes.len() != num_pages {
            st.page_hashes.resize(num_pages, 0);
        }
        let page_range = |pi: usize| -> (usize, usize) {
            let p = first_page + pi;
            ((p * page).max(memory) - memory, ((p + 1) * page).min(memory + len) - memory)
        };
        let mut tiled_vec = TILED.with(|buf| buf.take());
        let ensure_tiled = |v: &mut Vec<u8>| {
            if v.len() < len {
                v.resize(len, 0);
            }
        };
        type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
        let mut changed_pages: Vec<(usize, usize, usize, u64)> = Vec::new();
        // mac (`METAL_TEXTURE_TRIMS`): the byte runs of `tiled` the page check below
        // has copied from the title's memory already, in order and joined.
        let trims = texture_trims();
        // mac (`METAL_ZERO_COPY`).
        let zc = zero_copy();
        let mut copied: Vec<(usize, usize)> = Vec::new();
        let mut plan: Vec<(usize, Band)> = Vec::new();
        let mut first_upload_subs: Vec<usize> = Vec::new();
        if is_tracked {
            for &(f, e) in copy {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.remove(&p);
                }
            }
            for &(f, e) in zero {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.insert(p);
                }
            }
            if !tried && copy.is_empty() {
                st.hashes.fill(1);
                st.page_hashes.fill(1);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            let min_mip = {
                let v = self.min_viewed_mip.load(Ordering::Acquire);
                if v == u8::MAX || u32::from(v) >= mips { 0 } else { u32::from(v) }
            };
            // mac (`METAL_SKIP_DETACHED`, from macbox 7a267fdc): inside direct Metal
            // physical-page reservations, unwrapped pages are detached zeroed pages: skip
            // copying and hashing them.
            let in_direct_res = skip_detached() && crate::watch::in_metal_physical_reservation(memory, len);
            // mac (`METAL_ZERO_COPY`, from macbox 68188b2a): the wraps over the
            // texture from one look under their lock, instead of one a page and one a
            // subresource. `unwrapped` answers as `range_unwrapped` does (a wrap entered
            // since the look is missed as one entered just after a later look would be:
            // the mapping that enters it marks the pages written for the next refresh).
            let wrapped_spans: Option<Vec<(usize, usize)>> =
                (zc && in_direct_res).then(|| super::memory::wrapped_spans_in(memory, memory + len));
            let unwrapped = |lo: usize, hi: usize| -> bool {
                if !in_direct_res {
                    return false;
                }
                match &wrapped_spans {
                    Some(spans) => {
                        let i = spans.partition_point(|&(_, end)| end <= lo);
                        lo >= hi || !spans.get(i).is_some_and(|&(start, _)| start < hi)
                    }
                    None => super::memory::range_unwrapped(lo, hi),
                }
            };
            // mac (`METAL_ZERO_COPY`, from macbox 68188b2a): the bytes of the mips a
            // view shows (`min_mip` and coarser): written pages outside them are not hashed.
            // Their mips were never uploaded and are uploaded whole when first viewed.
            let (clamp_lo, clamp_hi) = if zc {
                let (mut lo, mut hi) = (usize::MAX, 0usize);
                for sub in 0..sub_count {
                    if (sub as u32 % mips) >= min_mip {
                        let (a, b) = span(sub);
                        if a < b {
                            lo = lo.min(a);
                            hi = hi.max(b);
                        }
                    }
                }
                if lo < hi { (memory + lo, memory + hi) } else { (memory, memory) }
            } else {
                (memory, memory + len)
            };
            // On re-uploads, hash each touched 64 KiB page slice belonging to this
            // texture first so false-dirty, shared-page and unchanged re-faults
            // skip detiling and GPU blits altogether.
            let real_changed: Vec<(usize, usize)> = if tried {
                let mut dirty_pis: Vec<usize> = Vec::new();
                for &(f, e) in copy.iter().chain(zero) {
                    let (f, e) = (f.max(clamp_lo), e.min(clamp_hi));
                    if f >= e {
                        continue;
                    }
                    let lo = f / page;
                    let hi = e.div_ceil(page);
                    for p in lo..hi {
                        if p >= first_page && p - first_page < num_pages {
                            dirty_pis.push(p - first_page);
                        }
                    }
                }
                dirty_pis.sort_unstable();
                dirty_pis.dedup();
                let written_pages = dirty_pis.len();
                if !dirty_pis.is_empty() {
                    // mac (`METAL_DIRECT_READS`): the pages are hashed from a
                    // scratch page (unless `METAL_TEXTURE_TRIMS` keeps their copies
                    // for the detile), and `direct` says whether a plain copy reads them.
                    let use_scratch = direct_reads() && !trims;
                    let mut scratch = if use_scratch { PAGE_SCRATCH.with(|buf| buf.take()) } else { Vec::new() };
                    if use_scratch && scratch.len() < page {
                        scratch.resize(page, 0);
                    }
                    with_direct_read(memory, len, |direct| {
                    for pi in dirty_pis {
                        let p = first_page + pi;
                        let (off_lo, off_hi) = page_range(pi);
                        if off_lo >= off_hi {
                            continue;
                        }
                        let new_hash = if st.unmapped.contains(&p) || unwrapped(memory + off_lo, memory + off_hi) {
                            1
                        } else if zc && direct {
                            // mac (`METAL_ZERO_COPY`, from macbox 68188b2a): hashed
                            // where it lies.
                            // SAFETY: `direct`: the reservations' shared lock is held over a
                            // live direct Metal physical reservation that holds the texture's
                            // memory, committed for as long as it is reserved.
                            let bytes =
                                unsafe { std::slice::from_raw_parts((memory + off_lo) as *const u8, off_hi - off_lo) };
                            hash_bytes(bytes)
                        } else if use_scratch {
                            let n = off_hi - off_lo;
                            copy_title_bytes(scratch.as_mut_ptr(), (memory + off_lo) as *const u8, n, direct);
                            hash_bytes(&scratch[..n])
                        } else {
                            ensure_tiled(&mut tiled_vec);
                            let tiled = &mut tiled_vec[..len];
                            copy_title_bytes(
                                tiled[off_lo..off_hi].as_mut_ptr(),
                                (memory + off_lo) as *const u8,
                                off_hi - off_lo,
                                direct,
                            );
                            match copied.last_mut() {
                                Some((_, end)) if *end == off_lo => *end = off_hi,
                                _ => copied.push((off_lo, off_hi)),
                            }
                            hash_bytes(&tiled[off_lo..off_hi])
                        };
                        // mac (`METAL_HOT_PEEK`): a page looked at without a take
                        // was not asked about. One that reads as zeros because nothing is
                        // mapped there ends the streak: the next refresh takes the pages,
                        // which sets such a page apart without reading it.
                        if new_hash == 1
                            && hot_peek().is_some()
                            && !st.unmapped.contains(&p)
                            && !crate::texture::committed((memory + off_lo) as *const u8, off_hi - off_lo)
                        {
                            self.marks.hot_streak.store(0, Ordering::Relaxed);
                        }
                        if st.page_hashes[pi] == new_hash {
                            continue;
                        }
                        changed_pages.push((pi, off_lo, off_hi, new_hash));
                    }
                    });
                    if use_scratch {
                        PAGE_SCRATCH.with(|buf| *buf.borrow_mut() = scratch);
                    }
                }
                // mac (`METAL_HOT_PEEK`): bytes of the texture's own changed: its
                // streak ends, and its next refresh takes its pages as before.
                if !changed_pages.is_empty() && hot_peek().is_some() {
                    self.marks.hot_streak.store(0, Ordering::Relaxed);
                }
                // mac (`METAL_REFRESH_WHO`): for `detile_dirty`'s counts.
                if refresh_who() {
                    WHO_PAGES.with(|p| p.set((written_pages as u32, changed_pages.len() as u32)));
                }
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(changed_pages.len());
                for &(_, a, b, _) in &changed_pages {
                    match merged.last_mut() {
                        Some((_, end)) if *end >= a => *end = (*end).max(b),
                        _ => merged.push((a, b)),
                    }
                }
                merged
            } else {
                Vec::new()
            };
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f < b && a < e)
            };
            for sub in 0..sub_count {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                if mip < min_mip {
                    continue;
                }
                let (a, b) = span(sub);
                let unmapped_all =
                    all_pages_unmapped(&st.unmapped, memory + a, memory + b) || unwrapped(memory + a, memory + b);
                if !tried || st.hashes[sub] == 0 {
                    if unmapped_all {
                        st.hashes[sub] = 1;
                        let p0 = (memory + a) / page;
                        let p1 = (memory + b).div_ceil(page);
                        for p in p0..p1 {
                            if p >= first_page && p - first_page < num_pages {
                                let (olo, ohi) = page_range(p - first_page);
                                if olo >= a && ohi <= b {
                                    st.page_hashes[p - first_page] = 1;
                                }
                            }
                        }
                        continue;
                    }
                    first_upload_subs.push(sub);
                    plan.push((sub, None));
                    continue;
                }
                if real_changed.is_empty() || !overlaps(&real_changed, a, b) {
                    continue;
                }
                if st.hashes[sub] == 1 && unmapped_all {
                    continue;
                }
                let depth = layout.subresource_depth(mip);
                let info = &layout.mips[mip as usize];
                if depth == 1
                    && let Some(bands) = layout.touched_row_bands(mip, slice, &real_changed, 16)
                {
                    if bands.is_empty() {
                        continue;
                    }
                    let band_rows_total: usize = bands.iter().map(|(r, _)| r.len()).sum();
                    if band_rows_total < info.height as usize {
                        for (rows, tiled_range) in bands {
                            plan.push((sub, Some((rows, tiled_range))));
                        }
                        continue;
                    }
                }
                plan.push((sub, None));
            }
        } else {
            if sum == 1 && !crate::texture::committed(memory as *const u8, len) {
                self.sum.store(1, Ordering::Relaxed);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            for sub in 0..sub_count {
                plan.push((sub, None));
            }
        }
        if plan.is_empty() {
            if is_tracked && tried {
                for &(pi, _, _, h) in &changed_pages {
                    st.page_hashes[pi] = h;
                }
            }
            self.tried.store(true, Ordering::Relaxed);
            self.sum.store(sum, Ordering::Relaxed);
            self.uploading.store(false, Ordering::Release);
            TILED.with(|buf| {
                let mut slot = buf.borrow_mut();
                if tiled_vec.capacity() > slot.capacity() {
                    *slot = tiled_vec;
                }
            });
            return;
        }
        // mac (`METAL_ZERO_COPY`, from macbox 68188b2a): whether subresource `sub`
        // is detiled on several threads below (the same test).
        let split = |sub: usize| -> bool {
            let mip = sub as u32 % mips;
            let info = &layout.mips[mip as usize];
            let row = u64::from(info.width) * u64::from(layout.desc.element_bytes);
            let depth = layout.subresource_depth(mip);
            let sub_bytes = (row * u64::from(info.height) * u64::from(depth)) as usize;
            depth == 1 && sub_bytes >= (512 << 10) && info.height >= 128 && row > 0
        };
        // mac (`METAL_ZERO_COPY`): the reads and the detile below run under the
        // reservations' shared lock, to detile from the texture's memory itself, only where
        // no subresource is split: a thread waiting for its bands runs other work, and
        // must not hold that lock then.
        let hold = zc && direct_reads() && !plan.iter().any(|&(sub, _)| split(sub));
        // `held`: the lock is held for all of it, over a live direct Metal physical
        // reservation that holds the texture's memory.
        let detile_all = |held: bool| {
            // Read only the tiled bytes actually needed by the plan.
            // mac (`METAL_DIRECT_READS`): with plain copies where `direct` says so,
            // and (from macbox 60c3ac4c) spans that overlap or touch joined into one read,
            // unless `METAL_TEXTURE_TRIMS` leaves out what the page check copied.
            let join_spans = direct_reads() && !trims;
            let mut merged_spans: Vec<(usize, usize)> = Vec::new();
            if join_spans || held {
                let mut raw_spans: Vec<(usize, usize)> = Vec::with_capacity(plan.len());
                for &(sub, ref band) in &plan {
                    let (a, b) = match band {
                        Some((_, tr)) => (tr.start.min(len), tr.end.min(len)),
                        None => span(sub),
                    };
                    if a < b {
                        raw_spans.push((a, b));
                    }
                }
                raw_spans.sort_unstable();
                for (a, b) in raw_spans {
                    match merged_spans.last_mut() {
                        Some((_, end)) if a <= *end => *end = (*end).max(b),
                        _ => merged_spans.push((a, b)),
                    }
                }
            }
            // mac (`METAL_ZERO_COPY`): detiled from its memory itself: in a live
            // direct reservation, with the lock held, and no page of what is read known
            // to have nothing mapped (those read as zeros from the copy).
            let in_place = held
                && merged_spans.iter().all(|&(a, b)| {
                    st.unmapped.range((memory + a) / page..(memory + b).div_ceil(page)).next().is_none()
                });
            if !in_place {
                ensure_tiled(&mut tiled_vec);
                let dst = &mut tiled_vec[..len];
                let mut read_all = |direct: bool| {
                    if join_spans {
                        for &(a, b) in &merged_spans {
                            read_span(dst, memory, a, b, &st.unmapped, direct);
                        }
                        return;
                    }
                    let mut read_spans: Vec<(usize, usize)> = Vec::new();
                    for &(sub, ref band) in &plan {
                        let (a, b) = match band {
                            Some((_, tr)) => (tr.start.min(len), tr.end.min(len)),
                            None => span(sub),
                        };
                        if a < b && !read_spans.contains(&(a, b)) {
                            // Bytes the page check copied are the ones it hashed: they are not read
                            // again (a write since then marked its page for the next refresh).
                            if !(trims && copied.iter().any(|&(lo, hi)| lo <= a && b <= hi)) {
                                read_span(dst, memory, a, b, &st.unmapped, direct);
                            }
                            read_spans.push((a, b));
                        }
                    }
                };
                if held {
                    read_all(true);
                } else {
                    with_direct_read(memory, len, read_all);
                }
            }
            let tiled: &[u8] = if in_place {
                // SAFETY: `held`: the caller holds the reservations' shared
                // lock over a live direct Metal physical reservation that holds
                // `[memory, memory + len)`: committed for as long as it is reserved, and
                // not released before this closure returns.
                unsafe { std::slice::from_raw_parts(memory as *const u8, len) }
            } else {
                &tiled_vec[..len]
            };
            let element = layout.desc.element_bytes;
            let block_h = if format::compressed(self.format) { 4u32 } else { 1u32 };
            let level = |n: u32, mip: u32| (n >> mip).max(1);
            // mac (`NMT_TEX=micro`): read before the first detile here (the
            // switch tells the detiler when it is first asked about).
            let micro = crate::nmt_tex::micro();
            let mut uploaded_any = false;
            let mut failed_subs: Vec<usize> = Vec::new();
            let mut span_hashes: Vec<((usize, usize), u64)> = Vec::new();
            for (sub, band) in plan {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let info = &layout.mips[mip as usize];
                let row = u64::from(info.width) * u64::from(element);
                let rows_total = u64::from(info.height);
                let depth = layout.subresource_depth(mip);
                let image = row * rows_total;
                let sub_bytes = (image * u64::from(depth)) as usize;
                let mip_w = level(self.width, mip);
                let mip_h = level(self.height, mip);
                if let Some((rows, _)) = band {
                    let y_px = rows.start.saturating_mul(block_h);
                    let h_px = rows.end.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
                    let band_rows = rows.len();
                    let band_bytes = band_rows * row as usize;
                    if h_px > 0 && band_bytes > 0 {
                        let Some((handle, offset, ptr, saved)) = batch.alloc(band_bytes) else {
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        };
                        // SAFETY: `batch.alloc(band_bytes)` returned a unique slice of at least `band_bytes`.
                        let band_lin = unsafe { std::slice::from_raw_parts_mut(ptr, band_bytes) };
                        if let Err(e) = layout.detile_rows_band(tiled, mip, slice, band_lin, row as usize, rows.clone()) {
                            batch.rewind(saved);
                            tracing::debug!(?e, mip, slice, "metal: texture rows not detiled");
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        }
                        cmds.push(UploadCmd {
                            buf: handle,
                            offset,
                            row,
                            image: band_bytes as u64,
                            tex: self.handle,
                            mip,
                            slice,
                            origin: [0, y_px, 0],
                            size: [mip_w, h_px, 1],
                        });
                        // Sentinel 2: uploaded via partial rows, so `st.hashes[sub] == 0`
                        // ("never uploaded") does not re-upload clean subresources, while
                        // a later full-subresource touch still re-uploads rather than hash-skipping.
                        st.hashes[sub] = 2;
                        uploaded_any = true;
                        continue;
                    }
                }
                let (a, b) = span(sub);
                // The small mips of a texture share one span: hashed once (from pragyaangaur
                // d0495ab2).
                // mac (`METAL_ZERO_COPY`, from macbox 68188b2a): a page wholly
                // inside the subresource was found changed by the page check: it is
                // uploaded without being hashed whole first, and keeps the mark of a
                // partial upload (2), so that its next change is uploaded too.
                let confirmed_by_page = zc
                    && tried
                    && is_tracked
                    && st.hashes[sub] != 0
                    && changed_pages.iter().any(|&(_, olo, ohi, _)| olo >= a && ohi <= b);
                let hash = if confirmed_by_page {
                    2
                } else {
                    let hash = match span_hashes.iter().find(|h| trims && h.0 == (a, b)) {
                        Some(&(_, hash)) => hash,
                        None => {
                            let hash = hash_bytes(&tiled[a..b]);
                            span_hashes.push(((a, b), hash));
                            hash
                        }
                    };
                    if tried && st.hashes[sub] != 2 && st.hashes[sub] == hash {
                        continue;
                    }
                    if !tried && hash == 1 {
                        // Fresh Metal private textures already contain zeros.
                        st.hashes[sub] = 1;
                        continue;
                    }
                    hash
                };
                let Some((handle, offset, ptr, saved)) = batch.alloc(sub_bytes) else {
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    break;
                };
                // SAFETY: `batch.alloc(sub_bytes)` returned a unique slice of at least `sub_bytes`.
                let linear = unsafe { std::slice::from_raw_parts_mut(ptr, sub_bytes) };
                let detile_res = if !held && depth == 1 && sub_bytes >= (512 << 10) && info.height >= 128 && row > 0 {
                    // Split large 2D frames (e.g. 1920x1088 video textures) across rayon workers.
                    // (Never with the reservations' lock held: `hold` above leaves such a
                    // texture out.)
                    // mac (`NMT_TEX=micro`, from macbox 68188b2a): in bands of a
                    // multiple of 16 rows, so that each is made of whole micro tiles.
                    let band_rows = if micro {
                        (info.height.div_ceil(4) + 15) & !15
                    } else {
                        (info.height.div_ceil(4) + 1) & !1
                    };
                    let chunk_bytes = band_rows as usize * row as usize;
                    linear
                        .par_chunks_mut(chunk_bytes)
                        .enumerate()
                        .try_for_each(|(bi, dst)| {
                            let r0 = bi as u32 * band_rows;
                            let r1 = (r0 + band_rows).min(info.height);
                            layout.detile_rows_band(tiled, mip, slice, dst, row as usize, r0..r1)
                        })
                } else {
                    layout.detile(tiled, mip, slice, linear, row as usize, image as usize)
                };
                if let Err(e) = detile_res {
                    batch.rewind(saved);
                    tracing::debug!(?e, mip, slice, "metal: texture not detiled");
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    continue;
                }
                cmds.push(UploadCmd {
                    buf: handle,
                    offset,
                    row,
                    image,
                    tex: self.handle,
                    mip,
                    slice,
                    origin: [0; 3],
                    size: [mip_w, mip_h, depth],
                });
                st.hashes[sub] = hash;
                uploaded_any = true;
            }
            if is_tracked {
                // Record page hashes for newly uploaded full subresources (only pages
                // wholly contained inside that subresource's span).
                for sub in first_upload_subs {
                    if failed_subs.contains(&sub) {
                        continue;
                    }
                    let (a, b) = span(sub);
                    let p0 = (memory + a) / page;
                    let p1 = (memory + b).div_ceil(page);
                    for p in p0..p1 {
                        if p >= first_page && p - first_page < num_pages {
                            let pi = p - first_page;
                            let (olo, ohi) = page_range(pi);
                            if olo >= a && ohi <= b {
                                st.page_hashes[pi] = if st.unmapped.contains(&p) {
                                    1
                                } else {
                                    hash_bytes(&tiled[olo..ohi])
                                };
                            }
                        }
                    }
                }
                // Commit changed page hashes unless an overlapping subresource failed.
                for &(pi, olo, ohi, h) in &changed_pages {
                    let failed = failed_subs.iter().any(|&sub| {
                        let (a, b) = span(sub);
                        olo < b && a < ohi
                    });
                    st.page_hashes[pi] = if failed { 0 } else { h };
                }
            }
            #[cfg(test)]
            if uploaded_any {
                TEST_UPLOADS.fetch_add(1, Ordering::Relaxed);
            }
            let _ = uploaded_any;
        };
        if hold {
            with_direct_read(memory, len, detile_all);
        } else {
            detile_all(false);
        }
        TILED.with(|buf| {
            let mut slot = buf.borrow_mut();
            if tiled_vec.capacity() > slot.capacity() {
                *slot = tiled_vec;
            }
        });
        self.tried.store(true, Ordering::Relaxed);
        self.sum.store(sum, Ordering::Relaxed);
        self.uploading.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_evict_switch_is_off_unless_it_names_a_rule_and_its_limits_are_the_two_commits() {
        const GIB: u64 = 1 << 30;
        for off in ["", " ", "0", "off"] {
            assert_eq!(parse_evict(off), Some(EvictRule::Fixed), "{off:?}");
        }
        assert_eq!(parse_evict("1"), Some(EvictRule::Console));
        assert_eq!(parse_evict("console"), Some(EvictRule::Console));
        assert_eq!(parse_evict("ws"), Some(EvictRule::WorkingSet));
        assert_eq!(parse_evict("on"), None);
        // A 48 GB Mac reports about 36 GiB; Series S.
        let l = evict_limits(EvictRule::Console, 36 * GIB, false);
        assert_eq!((l.unused_high, l.unused_low, l.total_high, l.hard_high), (2 * GIB, GIB, 6 * GIB, 8 * GIB));
        assert_eq!(l.ages, (60, 300));
        let l = evict_limits(EvictRule::WorkingSet, 36 * GIB, false);
        assert_eq!((l.unused_high, l.unused_low, l.total_high), (6 * GIB, 3 * GIB, 36 * GIB * 3 / 8));
        assert_eq!((l.hard_high, l.ages), (36 * GIB * 5 / 8, (120, 600)));
        // No working set known: the console alone.
        let l = evict_limits(EvictRule::Console, 0, true);
        assert_eq!((l.unused_high, l.total_high, l.hard_high), (3 * GIB, 10 * GIB, 12 * GIB));
    }

    #[test]
    fn the_take_hold_switch_takes_8_to_4096_pages() {
        assert_eq!(parse_take_hold("32"), Some(32));
        assert_eq!(parse_take_hold(" 4096 "), Some(4096));
        for other in ["", "0", "7", "4097", "many", "-1"] {
            assert_eq!(parse_take_hold(other), None, "{other:?}");
        }
    }

    #[test]
    fn the_upload_budget_switch_is_off_unless_it_names_limits() {
        for off in ["", " ", "0", "off", "OFF", " off "] {
            assert_eq!(parse_upload_budget(off), Ok(None), "{off:?}");
        }
        assert_eq!(parse_upload_budget("1"), Ok(Some((24, 6))));
        assert_eq!(parse_upload_budget("1,6"), Ok(Some((1, 6))));
        assert_eq!(parse_upload_budget("48"), Ok(Some((48, 6))));
        assert_eq!(parse_upload_budget(" 16 , 4 "), Ok(Some((16, 4))));
        assert_eq!(parse_upload_budget("4096,100"), Ok(Some((4096, 100))));
        for bad in ["4097", "0,6", "24,0", "24,101", "24,", ",6", "24,6,1", "on", "-1", "1.5"] {
            assert_eq!(parse_upload_budget(bad), Err(()), "{bad:?}");
        }
    }

    #[test]
    fn a_backlog_over_the_mark_triples_the_budget_of_the_next_frame() {
        let budget = (24 << 20, std::time::Duration::from_millis(6));
        assert_eq!(budget_limits(budget, 0), budget);
        assert_eq!(budget_limits(budget, BUDGET_BACKLOG), budget);
        assert_eq!(budget_limits(budget, BUDGET_BACKLOG + 1), (72 << 20, std::time::Duration::from_millis(18)));
    }

    /// One [`budgeted_pass`] over `n` textures of 1 byte each with a budget of `limit` bytes,
    /// where `can_wait[i]` says whether texture `i` may be left: those taken, in order, the
    /// number left and the first left.
    fn pass(can_wait: &[bool], cursor: usize, limit: u64) -> (Vec<usize>, u64, Option<usize>) {
        let todo: Vec<usize> = (0..can_wait.len()).collect();
        let mut taken = Vec::new();
        let (left, first_left) = budgeted_pass(
            &todo,
            cursor,
            |bytes| bytes > limit,
            |&i| can_wait[i],
            |&i| {
                taken.push(i);
                1
            },
        );
        (taken, left, first_left)
    }

    #[test]
    fn a_budgeted_pass_starts_at_the_cursor_and_leaves_only_what_can_wait() {
        // Nothing to do, and a budget never spent: everything in turn from the cursor.
        assert_eq!(pass(&[], 3, 0), (vec![], 0, None));
        assert_eq!(pass(&[true; 5], 7, 100), (vec![2, 3, 4, 0, 1], 0, None));
        // Spent after the texture that goes over it: the rest waits, the first of it named.
        assert_eq!(pass(&[true; 5], 3, 1), (vec![3, 4], 3, Some(0)));
        // What cannot wait (never uploaded, a finer mip wanted, untracked) is taken all the same.
        assert_eq!(pass(&[true, false, true, false, true], 0, 0), (vec![0, 1, 3], 2, Some(2)));
    }

    #[test]
    fn budgeted_passes_reach_every_texture_written_every_frame() {
        // 10 textures all written every frame, 3 taken a frame: started where the last pass
        // first left one, four frames take each of them, and none twice before all once.
        let (can_wait, mut cursor, mut seen) = ([true; 10], 0usize, Vec::new());
        for _ in 0..4 {
            let (taken, left, first_left) = pass(&can_wait, cursor, 2);
            assert_eq!((taken.len(), left), (3, 7));
            seen.extend(taken);
            cursor = first_left.expect("some were left");
        }
        assert_eq!(seen, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1]);
    }

    #[test]
    fn the_sampled_checksum_sees_a_changed_sample_and_is_never_zero() {
        let mut bytes = vec![0u8; 8192];
        let a = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        bytes[256] = 1;
        let b = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
    }

    #[test]
    fn bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails() {
        let name = "bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (METAL_DLL, WINEDLLPATH)");
            return;
        };
        // BC7_UNORM (98), BC1_UNORM (71), BC3_UNORM (77) including non-power-of-two and 1x1/2x2 mips.
        for &(dxgi, width, height, mips) in &[(98u32, 32u64, 32u32, 6u16), (71, 20, 12, 5), (77, 16, 16, 5)] {
            let res = crate::resource::test_texture(width, height, dxgi, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.mip_levels = mips;
            let layout = crate::resource::texture_layout(&desc).expect("BC layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: a fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // Fill with non-zero pattern so every mip uploads.
            // SAFETY: inside `mem`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            let tex = make(mem as usize, &desc, 0).expect("Metal BC texture");
            let mut stream = Stream::default();
            let before_fail = TEST_DETILE_FAILS.load(Ordering::Relaxed);
            let before_ok = TEST_UPLOADS.load(Ordering::Relaxed);
            let staging = tex.refresh(1, &mut stream);
            assert!(staging.is_some(), "dxgi={dxgi} {width}x{height} mips={mips} should produce staging");
            assert_eq!(TEST_DETILE_FAILS.load(Ordering::Relaxed), before_fail, "dxgi={dxgi} had detile failures");
            assert!(TEST_UPLOADS.load(Ordering::Relaxed) > before_ok, "dxgi={dxgi} should record upload");
            let errors_before = m.errors();
            let serial = m.submit(&mut stream).expect("submit BC upload");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "BC upload timed out");
            assert_eq!(m.errors(), errors_before, "Metal rejected BC upload for dxgi={dxgi}");
            drop(staging);
            drop(tex);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }
    }
}
