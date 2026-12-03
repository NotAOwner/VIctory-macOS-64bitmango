//! mac: frame generation on the native Metal backend (`FRAME_GEN=1`,
//! off by default): between two frames of the title the Metal library shows
//! one that MetalFX's frame interpolator makes from them
//! (`tools/macos/metal-bridge.sh`, `present`).
//!
//! The interpolator needs, beside the two pictures, the scene's depth and
//! motion vectors. The other ports take them from the title's FidelityFX
//! dispatch (renderer 7); on Metal the title runs its own renderer 6, whose
//! temporal resolve is the compute program `CS_TAA2_Resolve`. Its views are
//! where the depth and the motion vectors of a frame are bound together
//! (1 December, Series S profile: the depth is a 1280x720 depth-stencil
//! texture viewed as R32_FLOAT_X8X24, the motion vectors a 1280x720
//! R16G16_FLOAT one), so each dispatch of it names them
//! (`crate::list::metal`, `note_resolve_views`), and a present passes the
//! latest pair on with its plane.
//!
//! `FRAME_GEN_LOG=1` (off by default; a log, it changes nothing) logs
//! what the resolve's tables hold: the register, the table offset, the
//! texture's size, format and whether the GPU writes it. `=2` also logs its
//! constant buffers as words, eight dispatches in a row out of 300.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::metal::texture::MetalTexture;

/// Whether frames are generated; read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("FRAME_GEN");
        if on {
            tracing::info!("FRAME_GEN=1: a frame made by MetalFX's frame interpolator is shown between two of the title's");
        }
        on
    })
}

/// The depth and motion vector textures of the resolve recorded last.
static LATEST: Mutex<Option<(Arc<MetalTexture>, Arc<MetalTexture>)>> = Mutex::new(None);
/// Whether a resolve was recorded since the last present took its textures.
static FRESH: AtomicBool = AtomicBool::new(false);

/// A dispatch of the resolve was recorded with these depth and motion vector textures.
pub(crate) fn resolved(depth: Arc<MetalTexture>, motion: Arc<MetalTexture>) {
    let mut latest = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    let new = latest.as_ref().is_none_or(|(d, m)| d.handle != depth.handle || m.handle != motion.handle);
    if new {
        tracing::info!(
            depth = format_args!("{}x{} format {}", depth.width, depth.height, depth.format),
            motion = format_args!("{}x{} format {}", motion.width, motion.height, motion.format),
            "frame generation: the temporal resolve's depth and motion vectors"
        );
        *latest = Some((depth, motion));
    }
    FRESH.store(true, Ordering::Release);
}

/// The textures a present passes to the interpolator: those of the resolve recorded since
/// the present before it (the title's own targets, the same ones from frame to frame). None
/// for a frame without a resolve (a menu, a loading screen): its depth and motion vectors
/// would be an older frame's, so no frame is made for it.
pub(crate) fn latest() -> Option<(Arc<MetalTexture>, Arc<MetalTexture>)> {
    if !on() || !FRESH.swap(false, Ordering::AcqRel) {
        return None;
    }
    LATEST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Whether the log is on; read once.
pub(crate) fn logging() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("FRAME_GEN_LOG");
        if on {
            tracing::info!("FRAME_GEN_LOG=1: the views of the title's temporal resolve are logged");
        }
        on
    })
}

/// The temporal resolve's programs by shader hash as logged, and whether any is known.
static RESOLVES: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static ANY: AtomicBool = AtomicBool::new(false);

/// The title passed the shader container `container` of `stage` for the first time.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    if stage != "compute" || !(logging() || on()) {
        return;
    }
    const NAME: &[u8] = b"CS_TAA2_Resolve";
    if container.windows(NAME.len()).any(|w| w == NAME) {
        tracing::info!(hash, "frame generation: the temporal resolve's program");
        RESOLVES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashSet::new).insert(hash.to_owned());
        ANY.store(true, Ordering::Release);
    }
}

/// Whether the program `hash` is the temporal resolve.
pub(crate) fn is_resolve(hash: &str) -> bool {
    ANY.load(Ordering::Acquire) && RESOLVES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|r| r.contains(hash))
}

/// `FRAME_GEN_LOG=2`: whether this dispatch of the resolve is one whose constants
/// are logged as words: eight in a row out of 300, so that what changes from frame to
/// frame (the jitter, the matrices at a cut) can be read off.
pub(crate) fn log_constants() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    static SEEN: AtomicU64 = AtomicU64::new(0);
    *ON.get_or_init(|| std::env::var("FRAME_GEN_LOG").is_ok_and(|v| v.trim() == "2")) && SEEN.fetch_add(1, Ordering::Relaxed) % 300 < 8
}

/// Whether this dispatch of the resolve is one to log: the first few, then one in 600.
pub(crate) fn log_this() -> bool {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed);
    n < 4 || n.is_multiple_of(600)
}
