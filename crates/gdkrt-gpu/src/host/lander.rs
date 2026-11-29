//! mac: the lander, R1 of `notes/notmytempo-for-serial-path.md` section 8
//! (`LANDER=1`, or `=verify`; off by default, and nothing changes
//! without it). After hyphennn 368967f8f (`relay_worker`, `relay_land`,
//! `relay_wait`, `blocked_by` in `host.rs`): a thread of its own lands a
//! submission the GPU has run, in the order its finish always had, while
//! the submitting thread prepares the next; who could see what it owes
//! waits for the landing. Our own code: still one submission in the air
//! (no line of flights, no card copies, no merge of title bytes under
//! shader writes).
//!
//! A submission N left to the host GPU (`crate::host::unwaited`) is
//! finished in two halves:
//!
//! 1. the look, under the submission lock, by whoever finishes it today
//!    (the next submission, a settle, our idle thread), once the GPU has run
//!    it (`Host::finish_look`): the device check, the withheld checks, the
//!    marked pages taken from the bitmaps (`crate::shadow::take_marks`), the
//!    views shaders read made, the retired objects released. It ends with
//!    N's write set handed here ([`hand`]);
//! 2. the landing, on the lander's thread (`Host::finish_land`): the
//!    marked pages' copy-back, the declared ranges', the textures the title
//!    reads, the lists' work for after, then the bottom-of-pipe writes, then
//!    The title's fence signals behind N ([`tell`]), then N's lists given
//!    back and its count (`unwaited::finished`).
//!
//! The title is never told of N's completion (fence, bottom-of-pipe word)
//! before what N's shaders wrote is in title memory: both come after the
//! copy-back, on the lander's thread, in that order. While N is not landed
//! (its write set is published from the end of the look to the end of the
//! landing):
//!
//! - a refresh of a range N wrote leaves the copy alone where the copy is
//!   the one N wrote, its memory is tracked and the title wrote no page of
//!   the range since; else it waits for the landing ([`refresh`], counted);
//! - a title copy, move or fill, a texture upload, or a step of ours that
//!   reads title memory there waits ([`range`], [`textures`], counted);
//! - a write declared on a copy N writes waits: snapshots, pending ranges
//!   and armed pages are per copy, not per submission ([`declare`]);
//! - N+1 is not given to the GPU before N has landed ([`Why::Give`]);
//! - a settle (a synchronous submission of ours, a read-back, a Signal or
//!   wait that settles, a present, a page mapping) waits.
//!
//! N's write set: its declared ranges (also those withheld, whose copies'
//! state the landing changes), its marked pages (known exactly, as the
//! bitmaps are read in the look, after the GPU ran), what its work for
//! after and its texture copy-backs land in. No walk of heaps or hulls.

use std::collections::HashMap;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::shadow::Shadow;

/// What the switch asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    /// On, and each landing's written pages compared with title memory at
    /// the next hand-over ([`verify_at_give`]).
    Verify,
}

/// Tests: 0 the environment, 1 off, 2 on, 3 verify.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `LANDER`: `1` or `verify`; only with `ASYNC_SUBMIT=1`
/// and not with `FLIGHTS` (which finishes beside the next one its
/// own way).
pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    match FORCED.load(Relaxed) {
        1 => return Mode::Off,
        2 => return Mode::On,
        3 => return Mode::Verify,
        // A test that forces flights on (asked each time: the switch below
        // is read once, with whatever test came first).
        _ if super::unwaited::flights::on() => return Mode::Off,
        _ => {}
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = match std::env::var("LANDER").as_deref() {
            Ok("1") => Mode::On,
            Ok("verify") => Mode::Verify,
            _ => Mode::Off,
        };
        if asked == Mode::Off {
            return Mode::Off;
        }
        if !super::unwaited::on() || super::unwaited::flights::on() {
            tracing::warn!("LANDER: needs ASYNC_SUBMIT=1 and no FLIGHTS; off");
            return Mode::Off;
        }
        tracing::info!(
            verify = asked == Mode::Verify,
            "LANDER: what a submission's shaders wrote is copied back by a thread of its own \
             while the next is prepared; the title is told after it"
        );
        asked
    })
}

pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Why the submitting thread (or another) waited for a landing.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Why {
    Refresh,
    Copy,
    Texture,
    Give,
    Sync,
    Signal,
    Present,
    Declare,
    Other,
}

const WHYS: usize = 9;
const NAMES: [&str; WHYS] = [
    "refresh",
    "title copy or fill",
    "texture",
    "the next hand-over",
    "a synchronous submission or read-back",
    "a Signal or wait that settles",
    "a present",
    "a write declared on a copy it writes",
    "other",
];

/// Since the last line: waits and their nanoseconds, by [`Why`].
static WAITS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
static WAITED_NS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
/// Since the last line: landings, their nanoseconds on the lander's
/// thread, the looks' nanoseconds (on the finishing thread), refreshes cut
/// around a landing, verify's pages compared and pages differing, and
/// landings done inline (no thread), pages landed outside the write set.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const LANDINGS: usize = 0;
const LANDING_NS: usize = 1;
const LOOK_NS: usize = 2;
const CUT: usize = 3;
const COMPARED: usize = 4;
const DIFFERING: usize = 5;
const INLINE: usize = 6;
const OUTSIDE: usize = 7;
/// Verify's differing pages over the run (tests and the warning).
static DIFFERING_ALL: AtomicU64 = AtomicU64::new(0);

/// Copies with their ranges (from, to) at title addresses.
type ByCopy = Vec<(Arc<Shadow>, Vec<(usize, usize)>)>;

/// A submission's write set while it lands (title addresses, joined).
struct Landing {
    /// By copy (its `Arc` pointer): its index in `copies`.
    index: HashMap<usize, usize>,
    /// Each copy with its ranges (from, to), joined; marked pages whole.
    copies: ByCopy,
    /// All of them and what the work for after lands in, joined.
    written: Vec<(usize, usize)>,
    /// The title's Signals put behind it while it lands: fence, value,
    /// since when; `None` once they are told ([`tell`]).
    signals: Option<Vec<(usize, u64, Instant)>>,
    /// Verify: the ranges to compare at the next hand-over (copies whose
    /// bytes go back, not aliased).
    check: ByCopy,
}

struct State {
    landing: Option<Landing>,
    job: Option<Box<dyn FnOnce() + Send>>,
    /// Verify: the last landing's ranges, for the hand-over after it.
    landed: ByCopy,
}

static STATE: Mutex<State> = Mutex::new(State { landing: None, job: None, landed: Vec::new() });
/// Told when a job is handed over.
static HANDED: Condvar = Condvar::new();
/// Told when a landing ends.
static LANDED: Condvar = Condvar::new();
/// Whether a landing is in progress (asked without the lock).
static LANDING: AtomicBool = AtomicBool::new(false);

thread_local! {
    static IS_LANDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
/// From hyphennn 368967f8f `touches`.
pub(crate) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
/// From hyphennn 368967f8f `join_ranges`.
pub(crate) fn join(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Whether `ranges` (in order, joined) cover all of `[from, to)`.
fn covers(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 <= from && to <= r.1)
}

/// A write set being made in the look.
#[derive(Default)]
pub(crate) struct WriteSet {
    copies: ByCopy,
    extra: Vec<(usize, usize)>,
    check: ByCopy,
}

impl WriteSet {
    /// `[at, at + len)` of `copy` (a declared range, or a marked page);
    /// `back`: its bytes go back to title memory (checked by verify).
    pub(crate) fn copy(&mut self, copy: &Arc<Shadow>, at: usize, len: usize, back: bool) {
        let list = match self.copies.iter_mut().find(|(c, _)| Arc::ptr_eq(c, copy)) {
            Some((_, list)) => list,
            None => {
                self.copies.push((copy.clone(), Vec::new()));
                &mut self.copies.last_mut().expect("just pushed").1
            }
        };
        list.push((at, at + len));
        if back && !copy.is_aliased() && mode() == Mode::Verify {
            match self.check.iter_mut().find(|(c, _)| Arc::ptr_eq(c, copy)) {
                Some((_, list)) => list.push((at, at + len)),
                None => self.check.push((copy.clone(), vec![(at, at + len)])),
            }
        }
    }

    /// Title memory `[from, to)` the landing writes outside any copy.
    pub(crate) fn lands(&mut self, from: usize, to: usize) {
        self.extra.push((from, to));
    }
}

/// From the look: N's write set, published until `work` (the landing) has
/// run on the lander's thread. R1: the landing before was waited for when
/// N was given to the GPU.
pub(crate) fn hand(set: WriteSet, work: Box<dyn FnOnce() + Send>) {
    let WriteSet { mut copies, extra, mut check } = set;
    let mut written = extra;
    for (_, list) in copies.iter_mut().chain(check.iter_mut()) {
        join(list, std::iter::empty());
    }
    join(&mut written, copies.iter().flat_map(|(_, l)| l.iter().copied()));
    let index = copies.iter().enumerate().map(|(i, (c, _))| (Arc::as_ptr(c) as usize, i)).collect();
    let landing = Landing { index, copies, written, signals: Some(Vec::new()), check };
    let thread = lander_thread();
    {
        let mut s = state();
        debug_assert!(s.landing.is_none(), "R1: one landing at a time");
        s.landing = Some(landing);
        LANDING.store(true, Release);
        if thread {
            s.job = Some(work);
            drop(s);
            HANDED.notify_all();
            return;
        }
    }
    // No thread: landed here, as before.
    STATS[INLINE].fetch_add(1, Relaxed);
    land(work);
}

/// Whether the lander's thread runs (made at the first landing).
fn lander_thread() -> bool {
    static MADE: OnceLock<bool> = OnceLock::new();
    *MADE.get_or_init(|| {
        std::thread::Builder::new()
            .name("gdkrt lander".into())
            .spawn(|| {
                IS_LANDER.with(|l| l.set(true));
                loop {
                    let work = {
                        let mut s = state();
                        loop {
                            if let Some(work) = s.job.take() {
                                break work;
                            }
                            s = HANDED.wait(s).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    land(work);
                }
            })
            .inspect_err(|e| tracing::warn!(error = %e, "LANDER: no thread to land on; landed inline"))
            .is_ok()
    })
}

/// Runs a landing and ends it.
fn land(work: Box<dyn FnOnce() + Send>) {
    let started = Instant::now();
    work();
    STATS[LANDINGS].fetch_add(1, Relaxed);
    STATS[LANDING_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    let mut s = state();
    let landing = s.landing.take();
    s.landed = landing.map(|l| l.check).unwrap_or_default();
    LANDING.store(false, Release);
    drop(s);
    LANDED.notify_all();
}

/// Pages written back on the lander's thread by the title-memory page-table
/// path (`crate::memory::bind`'s work for after): known only there, from
/// the list's page bitmap, so not in the write set and not waited for.
/// Counted: the write set is whole only while this stays 0.
pub(crate) fn landed_outside(pages: u64) {
    if pages > 0 && IS_LANDER.with(std::cell::Cell::get) {
        STATS[OUTSIDE].fetch_add(pages, Relaxed);
    }
}

/// The look's time, on the finishing thread.
pub(crate) fn looked(started: Instant) {
    STATS[LOOK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// On the lander's thread, after the copy-back and the bottom-of-pipe
/// writes: the Signals that stood behind N (`behind`) and those put behind
/// it while it landed ([`signal_behind`]) are set, in order.
pub(crate) fn tell(behind: Vec<(usize, u64, Instant)>, mut set: impl FnMut(usize, u64, Instant)) {
    for (fence, value, since) in behind {
        set(fence, value, since);
    }
    loop {
        let more = {
            let mut s = state();
            let Some(landing) = s.landing.as_mut() else { return };
            match landing.signals.as_mut().map(std::mem::take) {
                Some(more) if !more.is_empty() => more,
                // None more: from now on a Signal is set at once.
                _ => {
                    landing.signals = None;
                    return;
                }
            }
        };
        for (fence, value, since) in more {
            set(fence, value, since);
        }
    }
}

/// A title Signal while N lands and its Signals are not told yet: put
/// behind it (true), the fence held by the caller. False: set it at once.
pub(crate) fn signal_behind(fence: usize, value: u64) -> bool {
    if !LANDING.load(Acquire) {
        return false;
    }
    let mut s = state();
    match s.landing.as_mut().and_then(|l| l.signals.as_mut()) {
        Some(signals) => {
            signals.push((fence, value, Instant::now()));
            true
        }
        None => false,
    }
}

/// Whether a landing is in progress.
pub(crate) fn landing() -> bool {
    LANDING.load(Acquire)
}

/// Waits until no landing is in progress, counted for `why`. Whether it
/// waited. Never on the lander's thread.
pub(crate) fn wait(why: Why) -> bool {
    if !LANDING.load(Acquire) || IS_LANDER.with(std::cell::Cell::get) {
        return false;
    }
    let started = Instant::now();
    {
        let mut s = state();
        if s.landing.is_none() {
            return false;
        }
        while s.landing.is_some() {
            s = LANDED.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
    WAITS[why as usize].fetch_add(1, Relaxed);
    WAITED_NS[why as usize].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    true
}

/// Title memory `[from, from + len)` read or written on the CPU (for
/// `why`): waits if N's write set touches it.
pub(crate) fn range(why: Why, from: usize, len: usize) {
    if len == 0 || !LANDING.load(Acquire) {
        return;
    }
    let hit = state().landing.as_ref().is_some_and(|l| touches(&l.written, from, from.saturating_add(len)));
    if hit {
        wait(why);
    }
}

/// Textures about to be brought up to date (title memory start, bytes):
/// waits if N's write set touches any of them.
pub(crate) fn textures(mut ranges: impl Iterator<Item = (usize, usize)>) {
    if !LANDING.load(Acquire) {
        return;
    }
    let hit = state()
        .landing
        .as_ref()
        .is_some_and(|l| ranges.any(|(at, n)| touches(&l.written, at, at.saturating_add(n))));
    if hit {
        wait(Why::Texture);
    }
}

/// A write declared on `copy` (`Shadow::writing`): waits if N writes it.
pub(crate) fn declare(copy: &Arc<Shadow>) {
    if !LANDING.load(Acquire) {
        return;
    }
    let hit = state().landing.as_ref().is_some_and(|l| l.index.contains_key(&(Arc::as_ptr(copy) as usize)));
    if hit {
        wait(Why::Declare);
    }
}

/// What a refresh of `[address, address + len)` of `copy` may do while N
/// lands.
pub(crate) enum Refresh {
    /// As asked (no landing, or nothing of N's there).
    All,
    /// Only these parts (address, bytes): the rest is N's, left alone.
    Parts(Vec<(usize, usize)>),
    /// After the landing ([`wait`] with [`Why::Refresh`]).
    Later,
}

/// [`Refresh`] for a refresh while N lands. Left alone: what lies in N's
/// ranges of this very copy, if it is tracked, not aliased, and the title
/// wrote no page of it since the copy took it (the copy holds what N
/// wrote, title memory not yet). Anything else of N's there: later.
pub(crate) fn refresh(copy: &Arc<Shadow>, address: usize, len: usize) -> Refresh {
    if !LANDING.load(Acquire) {
        return Refresh::All;
    }
    let s = state();
    let Some(l) = s.landing.as_ref() else {
        return Refresh::All;
    };
    let (from, to) = (address, address.saturating_add(len));
    if !touches(&l.written, from, to) {
        return Refresh::All;
    }
    let own = l.index.get(&(Arc::as_ptr(copy) as usize)).map(|&i| &l.copies[i].1[..]);
    let (Some(own), Some(t)) = (own, copy.tracker().filter(|_| !copy.is_aliased())) else {
        return Refresh::Later;
    };
    let mut parts = Vec::new();
    let mut at = from;
    let first = l.written.partition_point(|r| r.1 <= from);
    for &(a, b) in l.written[first..].iter().take_while(|r| r.0 < to) {
        let (a, b) = (a.max(from), b.min(to));
        if !covers(own, a, b) || !t.unchanged(a, b) || !t.untracked(a, b).is_empty() {
            return Refresh::Later;
        }
        if at < a {
            parts.push((at, a - at));
        }
        at = b;
    }
    if at < to {
        parts.push((at, to - at));
    }
    STATS[CUT].fetch_add(1, Relaxed);
    Refresh::Parts(parts)
}

/// Verify, at a hand-over after a landing: on the pages of the landing's
/// ranges that go back, where the title has not written since, the copy
/// must equal title memory (both paths leave them so). Counts the pages
/// that differ.
pub(crate) fn verify_at_give() {
    if mode() != Mode::Verify {
        return;
    }
    let check = std::mem::take(&mut state().landed);
    let page = crate::watch::PAGE;
    let mut title = vec![0u8; page];
    let (mut compared, mut differing) = (0u64, 0u64);
    for (copy, ranges) in &check {
        let Some(t) = copy.tracker() else { continue };
        for &(from, to) in ranges {
            let mut at = from;
            while at < to {
                let end = ((at / page + 1) * page).min(to);
                let host = copy.host_bytes(at, end);
                let title = &mut title[..host.len()];
                if !host.is_empty() && t.unchanged(at, end) && crate::host::read_into(at as *const u8, title) {
                    compared += 1;
                    // Still unchanged after the read: no title write raced it.
                    if *host != *title && t.unchanged(at, end) {
                        differing += 1;
                    }
                }
                at = end;
            }
        }
    }
    STATS[COMPARED].fetch_add(compared, Relaxed);
    STATS[DIFFERING].fetch_add(differing, Relaxed);
    if differing > 0 && DIFFERING_ALL.fetch_add(differing, Relaxed) == 0 {
        tracing::warn!(differing, compared, "LANDER=verify: pages a landing wrote differ from their copy");
    }
}

/// Waits for `why` so far, not taken by the line (tests).
#[cfg(test)]
pub(crate) fn waits(why: Why) -> u64 {
    WAITS[why as usize].load(Relaxed)
}

/// Verify's differing pages so far (tests).
#[cfg(test)]
pub(crate) fn differing() -> u64 {
    DIFFERING_ALL.load(Relaxed)
}

/// The `lander:` line (ms a frame), with the switch on; else nothing.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    tracing::info!("{}", line(frames));
}

fn line(frames: f64) -> String {
    let f = frames.max(1.0);
    let ms = |ns: u64| ns as f64 / 1e6 / f;
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let stats: Vec<u64> = STATS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let mut waits = String::new();
    let (mut n_all, mut ns_all) = (0, 0);
    for (i, name) in NAMES.iter().enumerate() {
        let (n, ns) = (take(&WAITS[i]), take(&WAITED_NS[i]));
        n_all += n;
        ns_all += ns;
        waits.push_str(&format!("{}{name} {:.1} in {:.1} ms", if i == 0 { "" } else { ", " }, n as f64 / f, ms(ns)));
    }
    let verify = if mode() == Mode::Verify {
        format!(
            "; verify: {:.0} pages compared, {:.0} differing (must be 0)",
            stats[COMPARED] as f64 / f,
            stats[DIFFERING] as f64 / f
        )
    } else {
        String::new()
    };
    format!(
        "lander (LANDER) per frame: {:.1} landings, landing {:.1} ms on its thread, the look {:.1} ms \
         on the finishing thread, {:.1} refreshes cut around a landing, {:.1} landed inline, {:.1} pages landed \
         outside the write set (title memory by page table, must be 0); waits for a landing {:.1} in {:.1} ms: \
         {waits}{verify}",
        stats[LANDINGS] as f64 / f,
        ms(stats[LANDING_NS]),
        ms(stats[LOOK_NS]),
        stats[CUT] as f64 / f,
        stats[INLINE] as f64 / f,
        stats[OUTSIDE] as f64 / f,
        n_all as f64 / f,
        ms(ns_all),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_touch_join_and_cover() {
        let mut r = vec![(10, 20), (30, 40)];
        join(&mut r, [(18, 25), (40, 45), (50, 50)]);
        assert_eq!(r, vec![(10, 25), (30, 45)]);
        assert!(touches(&r, 24, 26));
        assert!(!touches(&r, 25, 30));
        assert!(covers(&r, 31, 45));
        assert!(!covers(&r, 20, 31));
    }

    #[test]
    fn the_line_names_every_reason() {
        let line = line(1.0);
        for name in NAMES {
            assert!(line.contains(name), "{line}");
        }
    }
}
