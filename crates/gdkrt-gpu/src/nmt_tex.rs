//! Texture refreshes and the eviction pass the way notmytempo (ryriiiigh's
//! Mac line on VItoriaBr) makes them cheaper (`NMT_TEX`, off by
//! default; `notes/prep-nmt-tex.md`), and a line beside the `serial path`
//! one that splits their time.
//!
//! `NMT_TEX`, a comma list of these words (any of them counts too):
//!
//! - unset, `0` or `off`: as before, no line.
//! - `count`: as before, and the line every five seconds: the texture
//!   refreshes' thread time split into reading title memory, hashing,
//!   comparing with kept bytes and detiling; the upload list's gathering and
//!   recording on the submitting thread; the eviction pass's parts. The
//!   baseline to compare the others with.
//! - `1` or `all`: all of them.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The line's counters and clocks.
const COUNT: u8 = 1;
const ALL: u8 = COUNT;

/// `NMT_TEX`'s rule: the parts it switches on. Words it does not
/// know are left out.
fn rule(value: Option<&str>) -> u8 {
    let mut mode = 0;
    for word in value.unwrap_or("").split(',').map(str::trim) {
        mode |= match word {
            "count" => COUNT,
            "1" | "all" => ALL,
            _ => 0,
        };
    }
    mode
}

fn name(mode: u8) -> String {
    if mode == 0 { "off".into() } else { "count".into() }
}

fn mode() -> u8 {
    #[cfg(test)]
    if let Some(m) = tests::MODE.with(std::cell::Cell::get) {
        return m;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = rule(std::env::var("NMT_TEX").ok().as_deref());
        if mode != 0 {
            tracing::info!(
                mode = %name(mode),
                "NMT_TEX: texture refreshes and the eviction pass split on a line every 5 s (count: counted only)"
            );
        }
        mode
    })
}

/// Reads the switch once, before the first texture is detiled.
pub(crate) fn init() {
    let _ = mode();
}

/// Whether the line's clocks run.
pub(crate) fn counting() -> bool {
    mode() & COUNT != 0
}

/// What is counted between two lines: nanoseconds and bytes in pairs for
/// the work, counts for the rest.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum C {
    /// Title memory read into a refresh's buffer (tracked textures), ns.
    ReadNs,
    ReadBytes,
    /// Subresources hashed (BLAKE3), ns.
    HashNs,
    HashBytes,
    /// Subresources compared with kept bytes (`compare`), ns.
    CompareNs,
    CompareBytes,
    /// Untracked textures read and compared with their kept bytes, ns.
    UntrackedNs,
    UntrackedBytes,
    /// Detiled into staging, ns, and the subresources' bytes.
    DetileNs,
    DetileBytes,
    /// Compares that found the bytes equal, different, and subresources
    /// that found no room to keep theirs (hashed).
    KeptEqual,
    KeptChanged,
    KeptNoRoom,
    /// The upload list on the submitting thread: gathering what to bring up
    /// (the heaps' textures), and recording the copies after the refreshes, ns.
    GatherNs,
    RecordNs,
    /// The eviction pass: the card's and the computer's memory asked, the
    /// heaps' read marks, the walk of the title textures, choosing and
    /// giving up, idle host copies of title memory, ns.
    EvictVideoNs,
    EvictRamNs,
    EvictReadsNs,
    EvictWalkNs,
    EvictGiveNs,
    EvictIdleNs,
    /// Full passes, passes that only stamped (`evict`), stamp-only passes
    /// that met a read texture not in the table and walked.
    EvictFull,
    EvictStamped,
    EvictMissed,
}

const N: usize = C::EvictMissed as usize + 1;

static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Relaxed);
}

/// Runs `f`, timed into `ns` with `bytes` into the next counter, when
/// counting; else just runs it.
pub(crate) fn timed<R>(ns: C, bytes: usize, f: impl FnOnce() -> R) -> R {
    if !counting() {
        return f();
    }
    let started = std::time::Instant::now();
    let out = f();
    add(ns, started.elapsed().as_nanos() as u64);
    COUNTS[ns as usize + 1].fetch_add(bytes as u64, Relaxed);
    out
}

/// A clock started when counting, for [`since`].
pub(crate) fn clock() -> Option<std::time::Instant> {
    counting().then(std::time::Instant::now)
}

/// Adds the time since `from` ([`clock`]) to `c`, and returns now.
pub(crate) fn since(c: C, from: Option<std::time::Instant>) -> Option<std::time::Instant> {
    let from = from?;
    let now = std::time::Instant::now();
    add(c, (now - from).as_nanos() as u64);
    Some(now)
}

/// The line: `texture_ms` and `texture_mb` are the frame line's textures
/// (thread time and bytes read per frame), `n` the counts since the last
/// line over `frames` frames, `kept` the bytes kept now, `micro` the
/// subresources detiled by whole micro tiles.
fn line(mode: u8, texture_ms: f64, texture_mb: f64, n: &[u64; N], kept: usize, micro: u64, frames: f64) -> String {
    let frames = frames.max(1.0);
    let f = |c: C| n[c as usize] as f64 / frames;
    let ms = |c: C| f(c) / 1e6;
    let mb = |c: C| f(c) / 1e6;
    let mut out = format!(
        "textures (NMT_TEX={}): refreshes {texture_ms:.1} ms of thread time for {texture_mb:.1} MB read a \
         frame ({:.2} ms/MB; notmytempo pic1: 14 ms for 92 MB); of it, by the clock on the threads that refresh: read \
         {:.1} ms ({:.1} MB), hashed {:.1} ms ({:.1} MB), compared with kept bytes {:.1} ms ({:.1} MB: {:.0} equal, \
         {:.0} changed, {:.0} without room, hashed), untracked read and compared {:.1} ms ({:.1} MB), detiled {:.1} ms \
         ({:.1} MB, {:.0} subresources by whole micro tiles); kept bytes now {:.0} MB",
        name(mode),
        if texture_mb > 0.0 { texture_ms / texture_mb } else { 0.0 },
        ms(C::ReadNs),
        mb(C::ReadBytes),
        ms(C::HashNs),
        mb(C::HashBytes),
        ms(C::CompareNs),
        mb(C::CompareBytes),
        f(C::KeptEqual),
        f(C::KeptChanged),
        f(C::KeptNoRoom),
        ms(C::UntrackedNs),
        mb(C::UntrackedBytes),
        ms(C::DetileNs),
        mb(C::DetileBytes),
        micro as f64 / frames,
        kept as f64 / 1e6,
    );
    out += &format!(
        "; the upload list on the submitting thread: gathering {:.1} ms, recording after the refreshes {:.1} ms",
        ms(C::GatherNs),
        ms(C::RecordNs),
    );
    out += &format!(
        "; the eviction pass: {:.2} full and {:.2} stamping only a frame ({:.2} of those walked for a texture not \
         in the table), the card's memory asked {:.1} ms, the computer's {:.1} ms, read marks {:.1} ms, walk of the \
         title textures {:.1} ms, choosing and giving up {:.1} ms, idle host copies {:.1} ms",
        f(C::EvictFull),
        f(C::EvictStamped),
        f(C::EvictMissed),
        ms(C::EvictVideoNs),
        ms(C::EvictRamNs),
        ms(C::EvictReadsNs),
        ms(C::EvictWalkNs),
        ms(C::EvictGiveNs),
        ms(C::EvictIdleNs),
    );
    out
}

/// The line, every five seconds beside the `serial path` one; nothing
/// with the switch off.
pub(crate) fn log(frames: f64, texture_ms: f64, texture_mb: f64) {
    let mode = mode();
    if mode == 0 {
        return;
    }
    let n: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    tracing::info!("{}", line(mode, texture_ms, texture_mb, &n, 0, 0, frames));
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        pub(crate) static MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    }

    #[test]
    fn the_switch_reads_its_words() {
        assert_eq!(rule(None), 0);
        assert_eq!(rule(Some("")), 0);
        assert_eq!(rule(Some("0")), 0);
        assert_eq!(rule(Some("off")), 0);
        assert_eq!(rule(Some("count")), COUNT);
        assert_eq!(rule(Some("1")), ALL);
        assert_eq!(rule(Some("all")), ALL);
        assert_eq!(rule(Some("nonsense")), 0);
        assert_eq!(name(rule(Some("count"))), "count");
        assert_eq!(name(0), "off");
    }

    #[test]
    fn the_line_splits_the_refreshes() {
        let mut n = [0u64; N];
        n[C::ReadNs as usize] = 50_000_000;
        n[C::ReadBytes as usize] = 250_000_000;
        n[C::HashNs as usize] = 100_000_000;
        n[C::KeptEqual as usize] = 25;
        n[C::GatherNs as usize] = 185_000_000;
        n[C::EvictFull as usize] = 1;
        n[C::EvictStamped as usize] = 4;
        let l = line(COUNT, 52.0, 54.0, &n, 3_000_000, 10, 5.0);
        assert!(l.starts_with("textures (NMT_TEX=count): refreshes 52.0 ms of thread time for 54.0 MB"), "{l}");
        assert!(l.contains("read 10.0 ms (50.0 MB), hashed 20.0 ms"), "{l}");
        assert!(l.contains("5 equal"), "{l}");
        assert!(l.contains("2 subresources by whole micro tiles"), "{l}");
        assert!(l.contains("kept bytes now 3 MB"), "{l}");
        assert!(l.contains("gathering 37.0 ms"), "{l}");
        assert!(l.contains("0.20 full and 0.80 stamping only a frame"), "{l}");
        // No frames, no bytes: no division by zero.
        assert!(line(COUNT, 0.0, 0.0, &[0; N], 0, 0, 0.0).contains("(0.00 ms/MB;"));
    }
}
