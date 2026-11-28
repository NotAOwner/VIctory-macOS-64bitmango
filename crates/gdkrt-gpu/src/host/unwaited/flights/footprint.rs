//! mac: the clocks of the parts of a footprint of the submission left
//! ([`Footprint::of`]) on the flights line, in every flights arm (log only;
//! `notes/flights-footprints.md`).
//!
//! The walk: for every entry of the heaps its lists ran with (one per list
//! per heap, so the same heap many times), every hull of that census under
//! its lock, a set insert for each unordered one; the join of those copies'
//! whole ranges with its declared and bottom-of-pipe ranges; under the guard
//! lock, the other addresses of every page of them; the kept memory.

use super::*;

/// Laps of a clock, in nanoseconds.
pub(super) struct Clock(Instant);

impl Clock {
    pub(super) fn start() -> Clock {
        Clock(Instant::now())
    }

    /// Since the last lap (or the start).
    pub(super) fn lap(&mut self) -> u64 {
        let now = Instant::now();
        let ns = (now - self.0).as_nanos() as u64;
        self.0 = now;
        ns
    }
}

/// Parts of the walk, as indices of [`Walked::ns`].
pub(super) const HEAPS: usize = 0;
pub(super) const JOIN: usize = 1;
pub(super) const OTHERS: usize = 2;
pub(super) const KEPT: usize = 3;
pub(super) const UPLOAD: usize = 4;
const PARTS: usize = 5;

/// What a walk ([`Footprint::of`]) did: the heaps' entries walked, and of
/// how many heaps; the hulls looked at, the unordered ones among them
/// (repeats too), the copies they named (once each); the spans after the
/// join, the pages of other addresses found; whether it runs title-memory
/// programs; the nanoseconds of each part.
#[derive(Default)]
pub(super) struct Walked {
    pub(super) heaps: usize,
    pub(super) distinct: usize,
    pub(super) hulls: usize,
    pub(super) unordered: usize,
    pub(super) copies: usize,
    pub(super) spans: usize,
    pub(super) pages: usize,
    pub(super) every: bool,
    pub(super) ns: [u64; PARTS],
}

/// Since the last frame line: walks, then [`Walked`]'s counts in its order,
/// then its nanoseconds.
static WALKS: [AtomicU64; 9 + PARTS] = [const { AtomicU64::new(0) }; 9 + PARTS];

/// A walk was made (`Footprint::of`).
pub(super) fn walked(w: &Walked) {
    let counts = [1, w.heaps, w.distinct, w.hulls, w.unordered, w.copies, w.spans, w.pages, usize::from(w.every)];
    for (k, n) in counts.into_iter().enumerate() {
        WALKS[k].fetch_add(n as u64, Relaxed);
    }
    for (k, ns) in w.ns.iter().enumerate() {
        WALKS[9 + k].fetch_add(*ns, Relaxed);
    }
}

/// Since the last frame line: nanoseconds waiting for [`LEFT`]'s lock
/// before a footprint.
static LEFT_NS: AtomicU64 = AtomicU64::new(0);

pub(super) fn left_locked(took: Duration) {
    LEFT_NS.fetch_add(took.as_nanos() as u64, Relaxed);
}

/// `heaps` once each (by address), in address order.
pub(super) fn distinct(heaps: &[std::sync::Arc<crate::bindless::Viewed>]) -> Vec<&std::sync::Arc<crate::bindless::Viewed>> {
    let mut once: Vec<_> = heaps.iter().collect();
    once.sort_unstable_by_key(|h| std::sync::Arc::as_ptr(h) as usize);
    once.dedup_by_key(|h| std::sync::Arc::as_ptr(h) as usize);
    once
}

/// The title memory whose copies hold shader writes kept from it, joined
/// (as the walk takes it).
pub(super) fn kept() -> crate::flights::Spans {
    let mut kept = crate::flights::Spans::default();
    for (at, n) in crate::memory::kept() {
        kept.add(at, at + n);
    }
    kept.join();
    kept
}

/// The flights line's parts of the footprints (`frames` since the last
/// one), after "footprints worked out n/frame in m ms": the walk's clocks.
pub(super) fn line(frames: f64) -> String {
    let w: [u64; 9 + PARTS] = std::array::from_fn(|i| WALKS[i].swap(0, Relaxed));
    let left_ms = LEFT_NS.swap(0, Relaxed) as f64 / 1e6 / frames;
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let per = |n: u64, of: u64| if of == 0 { 0.0 } else { n as f64 / of as f64 };
    let mut out = format!(" (waiting for the one left's lock {left_ms:.2} ms");
    if w[0] > 0 {
        out += &format!(
            "; walked {walks:.1}/frame: the heaps {heaps_ms:.2} ms, {heaps:.1} heaps' entries a footprint of \
             {distinct:.1} heaps, {hulls:.0} hulls an entry, {unordered:.0} of them unordered, {copies:.0} copies; the \
             join {join_ms:.2} ms, {spans:.0} spans; their other addresses {others_ms:.2} ms, {pages:.0} pages; kept \
             memory {kept_ms:.2} ms; E2b's reach {upload_ms:.2} ms; {every:.1}/frame with title-memory programs",
            walks = w[0] as f64 / frames,
            heaps_ms = ms(w[9 + HEAPS]),
            heaps = per(w[1], w[0]),
            distinct = per(w[2], w[0]),
            hulls = per(w[3], w[1]),
            unordered = per(w[4], w[1]),
            copies = per(w[5], w[0]),
            join_ms = ms(w[9 + JOIN]),
            spans = per(w[6], w[0]),
            others_ms = ms(w[9 + OTHERS]),
            pages = per(w[7], w[0]),
            kept_ms = ms(w[9 + KEPT]),
            upload_ms = ms(w[9 + UPLOAD]),
            every = w[8] as f64 / frames,
        );
    }
    out + ")"
}
