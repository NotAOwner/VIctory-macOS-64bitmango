//! mac: the relay, R2 of `notes/notmytempo-for-serial-path.md` section 8
//! (`LANDER=2`; off by default, and `=1` or unset behave as
//! before). After the relay of notmytempo (ryriiiigh; base `host.rs`
//! `Flight`, `Line`, `late_blocked`, `blocked_by`, `relay_worker`,
//! `relay_wait`, `late_most`) and hyphennn 368967f8f (`relay_worker`,
//! `relay_land`): several title submissions are on the host GPU at once.
//!
//! - [`crate::host::Host::run`] gives submission N+1 to the GPU without
//!   waiting for N. Each submission given joins a line of flights in send
//!   order ([`fly`]), with what it may write (its declared ranges, whole
//!   copies where its writes are marked, what its work for after and its
//!   texture copy-backs land in; every copy if it runs title-memory
//!   programs), what it reads through copies, and the Signals put behind
//!   it.
//! - Once the GPU has run a flight, its look is done under the submission
//!   lock (by whoever holds it at a gate or the hand-over, or by our
//!   thread when the lock is free, `Host::relay_looks`): its write set
//!   becomes exact (the marked pages) and its landing goes to our thread.
//! - Our thread ([`thread`]) lands flights in send order: copy-back, work
//!   for after, bottom-of-pipe words, then the title's Signals behind the
//!   flight ([`tell`]). The title is never told of a flight before its
//!   copy-back is in title memory.
//! - Settle points ([`wait_upto`], counted by [`Why`] on the `lander:`
//!   line): what could see or change what a flight owes waits until the
//!   flights concerned have landed. No speculation: a title copy or fill
//!   that only reads a range a flight may write waits too, and a refresh
//!   where the title wrote under a flight's writes waits (no byte merge).
//!
//! Per copy, at most one flight in the air has declared writes: a
//! declaration on a copy a flight writes waits for it
//! ([`Why::Declare`]), as snapshots and pending ranges are per copy
//! (`crate::shadow::Shadow::writing`).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use super::lander::{self, Why, join, touches};
use crate::shadow::Shadow;

/// Whether the relay is on (`LANDER=2`, [`lander::mode`]).
pub(crate) fn on() -> bool {
    lander::mode() == lander::Mode::Relay
}

/// The cap on host lists in the air (`RELAY_LISTS`, 64): their
/// upload memory, scratch and dynamic slots are held until they land.
/// From notmytempo `late_most` (256 there).
fn cap() -> usize {
    #[cfg(test)]
    if let n @ 1.. = FORCED_CAP.load(Relaxed) {
        return n as usize;
    }
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("RELAY_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64).max(1)
    })
}

/// Tests: the cap, if not 0.
#[cfg(test)]
pub(crate) static FORCED_CAP: AtomicU64 = AtomicU64::new(0);

/// Copies with their ranges (from, to) at title addresses.
pub(crate) type ByCopy = Vec<(Arc<Shadow>, Vec<(usize, usize)>)>;

/// What is known of a submission when it is given (from its lists' steps).
#[derive(Default)]
pub(crate) struct Plan {
    /// Its title lists (addresses): one given again waits for it.
    pub(crate) lists: Vec<usize>,
    /// Host lists it holds (the cap).
    pub(crate) host_lists: usize,
    /// It runs an upload list of ours (one per submission, reset by the next).
    pub(crate) uploads: bool,
    /// It runs title-memory programs: they write copies at addresses they
    /// compute, so until its look it may write every copy, and their tables
    /// are rewritten in place by the next one's `Step::Memory`.
    pub(crate) memory: bool,
    /// It may set marks in the shared written-pages bitmaps (taken whole
    /// by a look, `crate::shadow::take_marks`).
    pub(crate) marks: bool,
    /// Per copy, what its shaders may write (declared; whole copies where
    /// marked).
    pub(crate) copies: ByCopy,
    /// Title memory its landing writes outside the copies.
    pub(crate) lands: Vec<(usize, usize)>,
    /// What its shaders read through copies (made current in its
    /// preparation, also in-place memory): a CPU title copy into it waits
    /// for its GPU run.
    pub(crate) reads: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, the value if known, bytes.
    pub(crate) values: Vec<(usize, Option<u64>, usize)>,
}

struct Flight {
    seq: u64,
    /// Its value on the host fence.
    value: u64,
    plan: Plan,
    /// By copy (its `Arc` pointer): its index in `plan.copies`.
    index: HashMap<usize, usize>,
    /// All it may write and what its landing lands in, joined.
    written: Vec<(usize, usize)>,
    /// Until its look: it may write any copy ([`Plan::memory`]).
    everywhere: bool,
    /// Its look is done (its landing handed to our thread).
    looked: bool,
    /// The title's Signals behind it; `None` once they are told.
    signals: Option<Vec<(usize, u64, Instant)>>,
}

struct Line {
    flights: VecDeque<Flight>,
    /// The number of the last flight given, and of the last landed.
    given: u64,
    landed: u64,
    /// Landings to run, in order.
    jobs: VecDeque<(u64, Box<dyn FnOnce() + Send>)>,
    /// Host lists in the air.
    lists: usize,
    /// A look found a flight that did not run to its mark: told at the
    /// next hand-over (`Host::relay_lost`).
    lost: bool,
}

static LINE: Mutex<Line> =
    Mutex::new(Line { flights: VecDeque::new(), given: 0, landed: 0, jobs: VecDeque::new(), lists: 0, lost: false });
/// Told when a flight joins, a landing is handed, or a look is done.
static MOVED: Condvar = Condvar::new();
/// Told when a flight lands.
static LANDED: Condvar = Condvar::new();
/// Whether anything is in the air (asked without the lock).
static AIR: AtomicBool = AtomicBool::new(false);

thread_local! {
    static IS_RELAY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn line() -> MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last line: flights given, the flights and host lists in the
/// air at each hand-over (summed) and their peaks, landings, landing ns,
/// looks, look ns; title copies and fills that only read what a flight may
/// write (speculation candidates); refreshes where the title wrote under a
/// flight's writes (byte-merge candidates); value waits met by a flight's
/// bottom-of-pipe write.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
const GIVEN: usize = 0;
const AIR_SUM: usize = 1;
const LISTS_SUM: usize = 2;
const AIR_PEAK: usize = 3;
const LISTS_PEAK: usize = 4;
const LANDINGS: usize = 5;
const LANDING_NS: usize = 6;
const LOOKS: usize = 7;
const LOOK_NS: usize = 8;
const READ_ONLY: usize = 9;
const MERGE: usize = 10;
const MET: usize = 11;
const GIVEN_AHEAD: usize = 12;

/// Whether a flight is in the air (given and not landed).
pub(crate) fn in_air() -> bool {
    AIR.load(Acquire)
}

/// The host fence value of the last flight in the air, if any (the GPU
/// alone: `Host::quiet`).
pub(crate) fn last_value() -> Option<u64> {
    line().flights.back().map(|f| f.value)
}

/// A submission given to the host GPU (under the submission lock, in send
/// order): it joins the line. Its number.
pub(crate) fn fly(value: u64, mut plan: Plan) -> u64 {
    for (_, list) in plan.copies.iter_mut() {
        join(list, std::iter::empty());
    }
    join(&mut plan.reads, std::iter::empty());
    let mut written = std::mem::take(&mut plan.lands);
    join(&mut written, plan.copies.iter().flat_map(|(_, l)| l.iter().copied()));
    let index = plan.copies.iter().enumerate().map(|(i, (c, _))| (Arc::as_ptr(c) as usize, i)).collect();
    let everywhere = plan.memory;
    let mut l = line();
    l.given += 1;
    let seq = l.given;
    let ahead = !l.flights.is_empty();
    l.lists += plan.host_lists;
    l.flights.push_back(Flight {
        seq,
        value,
        plan,
        index,
        written,
        everywhere,
        looked: false,
        signals: Some(Vec::new()),
    });
    let (n, lists) = (l.flights.len() as u64, l.lists as u64);
    AIR.store(true, Release);
    drop(l);
    STATS[GIVEN].fetch_add(1, Relaxed);
    STATS[GIVEN_AHEAD].fetch_add(u64::from(ahead), Relaxed);
    AHEAD_ALL.fetch_add(u64::from(ahead), Relaxed);
    STATS[AIR_SUM].fetch_add(n, Relaxed);
    STATS[LISTS_SUM].fetch_add(lists, Relaxed);
    STATS[AIR_PEAK].fetch_max(n, Relaxed);
    STATS[LISTS_PEAK].fetch_max(lists, Relaxed);
    thread();
    MOVED.notify_all();
    seq
}

/// The first flight whose look is not done: its number and fence value.
pub(crate) fn next_unlooked() -> Option<(u64, u64)> {
    line().flights.iter().find(|f| !f.looked).map(|f| (f.seq, f.value))
}

/// Whether a flight after `seq` is in the air.
pub(crate) fn any_after(seq: u64) -> bool {
    line().flights.back().is_some_and(|f| f.seq > seq)
}

/// Flight `seq`'s look is done: its exact write set (`set`), its landing
/// (`work`) handed to our thread. `lost`: it did not run to its mark.
pub(crate) fn looked(seq: u64, set: lander::WriteSet, work: Box<dyn FnOnce() + Send>, lost: bool, started: Instant) {
    let (mut copies, extra) = set.into_parts();
    for (_, list) in copies.iter_mut() {
        join(list, std::iter::empty());
    }
    let mut written = extra;
    join(&mut written, copies.iter().flat_map(|(_, l)| l.iter().copied()));
    let mut l = line();
    l.lost |= lost;
    if let Some(f) = l.flights.iter_mut().find(|f| f.seq == seq) {
        f.index = copies.iter().enumerate().map(|(i, (c, _))| (Arc::as_ptr(c) as usize, i)).collect();
        f.plan.copies = copies;
        f.written = written;
        f.everywhere = false;
        // The GPU has run it: it reads nothing any more.
        f.plan.reads.clear();
        f.looked = true;
    }
    l.jobs.push_back((seq, work));
    drop(l);
    STATS[LOOKS].fetch_add(1, Relaxed);
    STATS[LOOK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    MOVED.notify_all();
}

/// Whether a look found a flight that did not run to its mark (cleared).
pub(crate) fn take_lost() -> bool {
    std::mem::take(&mut line().lost)
}

/// Our thread: runs the landings in order; between them, once the GPU has
/// run the first flight not looked at, its look if the submission lock is
/// free (`Host::relay_looks`); else waits.
fn thread() {
    static MADE: OnceLock<()> = OnceLock::new();
    MADE.get_or_init(|| {
        let made = std::thread::Builder::new().name("gdkrt relay".into()).spawn(|| {
            IS_RELAY.with(|r| r.set(true));
            loop {
                let job = {
                    let mut l = line();
                    loop {
                        if let Some(job) = l.jobs.pop_front() {
                            break Some(job);
                        }
                        if l.flights.iter().any(|f| !f.looked) {
                            break None;
                        }
                        l = MOVED.wait(l).unwrap_or_else(|e| e.into_inner());
                    }
                };
                match job {
                    Some((seq, work)) => land(seq, work),
                    None => {
                        // Once the GPU has run it: its look if the lock is
                        // free, else the lock's holder looks at its next gate
                        // or hand-over (and this thread asks again in 1 ms).
                        let Some(host) = crate::host::host() else {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            continue;
                        };
                        let Some((_, value)) = next_unlooked() else { continue };
                        if !host.relay_wait_gpu(value) {
                            continue;
                        }
                        if !host.relay_looks_if_free() {
                            let l = line();
                            if l.jobs.is_empty() {
                                let _ = MOVED.wait_timeout(l, std::time::Duration::from_millis(1));
                            }
                        }
                    }
                }
            }
        });
        if let Err(e) = made {
            tracing::error!(error = %e, "LANDER=2: no thread to land on");
        }
    });
}

/// Runs flight `seq`'s landing; then it leaves the line.
fn land(seq: u64, work: Box<dyn FnOnce() + Send>) {
    let started = Instant::now();
    work();
    STATS[LANDINGS].fetch_add(1, Relaxed);
    STATS[LANDING_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    let mut l = line();
    if let Some(at) = l.flights.iter().position(|f| f.seq == seq) {
        debug_assert_eq!(at, 0, "flights land in send order");
        let f = l.flights.remove(at).expect("found");
        l.lists = l.lists.saturating_sub(f.plan.host_lists);
    }
    l.landed = l.landed.max(seq);
    AIR.store(!l.flights.is_empty(), Release);
    drop(l);
    LANDED.notify_all();
}

/// On our thread, after flight `seq`'s copy-back and bottom-of-pipe
/// writes: the Signals that stood behind it are set, in order, also those
/// put behind it meanwhile; from then on a Signal goes behind a later
/// flight or is set at once.
pub(crate) fn tell(seq: u64, mut set: impl FnMut(usize, u64, Instant)) {
    loop {
        let more = {
            let mut l = line();
            let Some(f) = l.flights.iter_mut().find(|f| f.seq == seq) else { return };
            match f.signals.as_mut().map(std::mem::take) {
                Some(more) if !more.is_empty() => more,
                _ => {
                    f.signals = None;
                    return;
                }
            }
        };
        for (fence, value, since) in more {
            set(fence, value, since);
        }
    }
}

/// A title Signal: put behind the last flight in the air whose Signals are
/// not told yet (true; the caller holds the fence), else false (set it at
/// once).
pub(crate) fn signal_behind(fence: usize, value: u64) -> bool {
    if !in_air() {
        return false;
    }
    let mut l = line();
    let Some(f) = l.flights.back_mut() else { return false };
    let Some(signals) = f.signals.as_mut() else { return false };
    signals.push((fence, value, Instant::now()));
    // A queue's wait may read the fence's value in memory.
    f.plan.values.push((crate::fence::address(fence as crate::object::This) as usize, Some(value), 8));
    true
}

/// For a queue's held value wait: whether a flight in the air has a
/// bottom-of-pipe write where it reads (`[address, address + bytes)`).
pub(crate) fn writes_at(address: usize, bytes: usize) -> bool {
    let l = line();
    l.flights.iter().any(|f| f.plan.values.iter().any(|&(at, _, n)| at < address + bytes && address < at + n))
}

/// A value wait met by a flight's write: counted (the wait is held until
/// that flight lands; the queues look again when it has).
pub(crate) fn met() {
    STATS[MET].fetch_add(1, Relaxed);
}

/// The last flight in the air for which `hit` holds.
fn last(hit: impl Fn(&Flight) -> bool) -> Option<u64> {
    line().flights.iter().rev().find(|f| hit(f)).map(|f| f.seq)
}

/// Waits until every flight up to `seq` has landed, counted for `why`.
/// On the thread that holds the submission lock their looks are done here
/// first (waiting for the GPU); never on our thread. Whether it waited.
pub(crate) fn wait_upto(why: Why, seq: u64) -> bool {
    if seq == 0 || IS_RELAY.with(std::cell::Cell::get) || line().landed >= seq {
        return false;
    }
    let started = Instant::now();
    if crate::host::holds_submissions()
        && let Some(host) = crate::host::host()
    {
        host.relay_looks(seq);
    }
    {
        let mut l = line();
        while l.landed < seq {
            l = LANDED.wait(l).unwrap_or_else(|e| e.into_inner());
        }
    }
    lander::count(why, started);
    true
}

/// Waits until everything in the air has landed (a settle), for `why`.
pub(crate) fn settle(why: Why) -> bool {
    if !in_air() {
        return false;
    }
    let seq = line().given;
    wait_upto(why, seq)
}

/// Waits for the last flight in the air for which `hit` holds.
fn wait_for(why: Why, hit: impl Fn(&Flight) -> bool) -> bool {
    if !in_air() {
        return false;
    }
    last(hit).is_some_and(|seq| wait_upto(why, seq))
}

/// Waits until the GPU has run the last flight in the air for which `hit`
/// holds (its look done), not for its landing: on the submission lock's
/// holder; elsewhere for its landing. Whether it waited.
fn wait_ran(why: Why, hit: impl Fn(&Flight) -> bool) -> bool {
    if !in_air() || IS_RELAY.with(std::cell::Cell::get) {
        return false;
    }
    let Some(seq) = last(hit) else { return false };
    if crate::host::holds_submissions()
        && let Some(host) = crate::host::host()
    {
        let started = Instant::now();
        host.relay_looks(seq);
        lander::count(why, started);
        return true;
    }
    wait_upto(why, seq)
}

/// Title memory `[from, from + len)` read or written on the CPU: waits for
/// the flights that may write it.
pub(crate) fn range(why: Why, from: usize, len: usize) {
    if len == 0 || !in_air() {
        return;
    }
    let to = from.saturating_add(len);
    wait_for(why, |f| f.everywhere || touches(&f.written, from, to));
}

/// A CPU title copy or fill (destination `dst`, source `src`, `len`
/// bytes; `fill`: into the list's own upload memory). Its destination: the
/// flights that may write it, and those whose shaders read it through
/// copies (a title copy is ordered after them on the console; ours runs
/// now). Its source: the flights that may write it (no reading ahead; the
/// read-only case counted).
pub(crate) fn title_copy(dst: usize, src: usize, len: usize, fill: bool) {
    if len == 0 || !in_air() {
        return;
    }
    let (d, s) = ((dst, dst.saturating_add(len)), (src, src.saturating_add(len)));
    let writes = |f: &Flight, (a, b): (usize, usize)| f.everywhere || touches(&f.written, a, b);
    if !fill {
        wait_for(Why::Copy, |f| writes(f, d));
        // Only the GPU run: a look clears the flight's reads.
        wait_ran(Why::CopyRead, |f| touches(&f.plan.reads, d.0, d.1));
    }
    if last(|f| writes(f, s)).is_some() {
        STATS[READ_ONLY].fetch_add(1, Relaxed);
        wait_for(Why::ReadOnly, |f| writes(f, s));
    }
}

/// Textures about to be brought up to date (title memory start, bytes):
/// waits for the flights that may write any of them.
pub(crate) fn textures(ranges: impl Iterator<Item = (usize, usize)>) {
    if !in_air() {
        return;
    }
    let ranges: Vec<(usize, usize)> = ranges.collect();
    wait_for(Why::Texture, |f| {
        f.everywhere || ranges.iter().any(|&(at, n)| touches(&f.written, at, at.saturating_add(n)))
    });
}

/// A write declared on `copy` (`Shadow::writing`): waits for a flight
/// that writes it (snapshots and pending ranges are per copy).
pub(crate) fn declare(copy: &Arc<Shadow>) {
    if !in_air() {
        return;
    }
    let key = Arc::as_ptr(copy) as usize;
    wait_for(Why::Declare, |f| f.everywhere || f.index.contains_key(&key));
}

/// A title-memory program's tables about to be rewritten in place
/// (`Step::Memory`): waits for the flights that run such programs (they
/// read the tables, and their landing reads the layout).
pub(crate) fn memory_tables() {
    if in_air() {
        wait_for(Why::Memory, |f| f.plan.memory);
    }
}

/// Texture uploads about to be recorded: the upload list and staging
/// memory are reset per submission, so the flights that run one wait.
pub(crate) fn uploads() {
    if in_air() {
        wait_for(Why::Uploads, |f| f.plan.uploads);
    }
}

/// The flight a refresh asked for waits for (at the batch's next flush).
static REFRESH_UPTO: AtomicU64 = AtomicU64::new(0);

/// [`lander::refresh`] with flights in the air: what lies in a flight's
/// ranges of this very copy, tracked, not aliased, the title having
/// written no page of it since, is left alone (the copy holds the GPU's
/// newer bytes); anything else a flight may write there waits for it.
pub(crate) fn refresh(copy: &Arc<Shadow>, address: usize, len: usize) -> lander::Refresh {
    if !in_air() {
        return lander::Refresh::All;
    }
    let (from, to) = (address, address.saturating_add(len));
    let key = Arc::as_ptr(copy) as usize;
    let l = line();
    let mut written: Vec<(usize, usize)> = Vec::new();
    let mut own: Vec<(usize, usize)> = Vec::new();
    let (mut upto, mut anywhere) = (0, false);
    for f in l.flights.iter() {
        if f.everywhere {
            (upto, anywhere) = (f.seq, true);
            continue;
        }
        if touches(&f.written, from, to) {
            join(&mut written, f.written.iter().copied().filter(|r| r.0 < to && r.1 > from));
            if let Some(&i) = f.index.get(&key) {
                join(&mut own, f.plan.copies[i].1.iter().copied());
            }
            upto = f.seq;
        }
    }
    drop(l);
    if upto == 0 {
        return lander::Refresh::All;
    }
    let later = |merge: bool| {
        if merge {
            STATS[MERGE].fetch_add(1, Relaxed);
        }
        REFRESH_UPTO.fetch_max(upto, Relaxed);
        lander::Refresh::Later
    };
    let Some(t) = copy.tracker().filter(|_| !copy.is_aliased() && !anywhere) else {
        return later(false);
    };
    let mut parts = Vec::new();
    let mut at = from;
    for &(a, b) in written.iter() {
        let (a, b) = (a.max(from), b.min(to));
        if a >= b {
            continue;
        }
        if !lander::covers(&own, a, b) || !t.untracked(a, b).is_empty() {
            return later(false);
        }
        if !t.unchanged(a, b) {
            return later(true);
        }
        if at < a {
            parts.push((at, a - at));
        }
        at = b;
    }
    if at < to {
        parts.push((at, to - at));
    }
    lander::count_cut();
    lander::Refresh::Parts(parts)
}

/// The flight the batch's refreshes wait for, taken (0: none).
pub(crate) fn take_refresh_upto() -> u64 {
    REFRESH_UPTO.swap(0, Relaxed)
}

/// Before submission `plan` is given: the cap on lists in the air, and
/// the shared bitmaps (a flight that may mark is not given while another
/// that may mark has not been looked at: its look takes all marks).
/// Under the submission lock.
pub(crate) fn before_give(plan: &Plan) {
    if !in_air() {
        return;
    }
    // The oldest flights until this one's lists fit.
    let most = cap();
    let upto = {
        let l = line();
        let mut lists = l.lists + plan.host_lists;
        let mut upto = 0;
        for f in l.flights.iter() {
            if lists <= most {
                break;
            }
            lists -= f.plan.host_lists;
            upto = f.seq;
        }
        upto
    };
    wait_upto(Why::Cap, upto);
    if plan.marks
        && let Some(seq) = last(|f| f.plan.marks && !f.looked)
        && let Some(host) = crate::host::host()
    {
        let started = Instant::now();
        host.relay_looks(seq);
        lander::count(Why::Marks, started);
    }
}

/// Before a submission's lists are prepared: a title list still in the
/// air (its preludes, scratch and arguments are rewritten) waits for it.
pub(crate) fn before_prepare(lists: &[usize]) {
    if !in_air() {
        return;
    }
    wait_for(Why::List, |f| f.plan.lists.iter().any(|l| lists.contains(l)));
}

/// The `relay:` part of the `lander:` line (per frame).
pub(crate) fn line_part(frames: f64) -> String {
    let f = frames.max(1.0);
    let s: Vec<u64> = STATS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let given = s[GIVEN].max(1) as f64;
    // Peaks are kept until the next line.
    let l = line();
    STATS[AIR_PEAK].store(l.flights.len() as u64, Relaxed);
    STATS[LISTS_PEAK].store(l.lists as u64, Relaxed);
    drop(l);
    format!(
        "; relay (LANDER=2): {:.1} flights given ({:.1} with others in the air), in the air at a hand-over \
         {:.2} (peak {}), host lists held {:.1} (peak {}, cap {}), {:.1} looks in {:.1} ms, {:.1} landings in {:.1} ms \
         on its thread; not done (counted): {:.1} title copies or fills that only read what a flight may write, {:.1} \
         refreshes under a flight's writes where the title wrote (byte merge); {:.1} value waits met by a flight's \
         write",
        s[GIVEN] as f64 / f,
        s[GIVEN_AHEAD] as f64 / f,
        s[AIR_SUM] as f64 / given,
        s[AIR_PEAK],
        s[LISTS_SUM] as f64 / given,
        s[LISTS_PEAK],
        cap(),
        s[LOOKS] as f64 / f,
        s[LOOK_NS] as f64 / 1e6 / f,
        s[LANDINGS] as f64 / f,
        s[LANDING_NS] as f64 / 1e6 / f,
        s[READ_ONLY] as f64 / f,
        s[MERGE] as f64 / f,
        s[MET] as f64 / f,
    )
}

/// Tests: flight `seq` lands without a landing (a flight made by hand,
/// whose fence value the GPU never reaches).
#[cfg(test)]
pub(crate) fn land_by_hand(seq: u64) {
    let mut l = line();
    if let Some(at) = l.flights.iter().position(|f| f.seq == seq) {
        let f = l.flights.remove(at).expect("found");
        l.lists = l.lists.saturating_sub(f.plan.host_lists);
    }
    l.landed = l.landed.max(seq);
    AIR.store(!l.flights.is_empty(), Release);
    drop(l);
    LANDED.notify_all();
}

/// Flights given while another was in the air, over the run (tests).
static AHEAD_ALL: AtomicU64 = AtomicU64::new(0);

/// Flights given while another was in the air so far (tests).
#[cfg(test)]
pub(crate) fn ahead() -> u64 {
    AHEAD_ALL.load(Relaxed)
}

// mac (`LANDER=verify2`): the plain finish, with the relay's
// bookkeeping beside it. Each submission left is planned as the relay plans
// it ([`verify_give`]: the plan the relay's gates use until its look); at
// its plain finish ([`verify_landed`]) what it wrote (the look's exact write
// set) is checked against that plan, and the pages that go back are watched
// until the next hand-over: with the relay the next submission is prepared
// while this one lands, so a title write to them meanwhile would come
// before its landing. Nothing waits and nothing lands differently: this
// only counts.

/// Whether `LANDER=verify2` is on.
pub(crate) fn verifying() -> bool {
    lander::mode() == lander::Mode::VerifyRelay
}

/// A submission given, as the relay would have planned it.
struct Planned {
    /// Its value on the host fence.
    value: u64,
    /// What it may write (joined).
    written: Vec<(usize, usize)>,
    /// It may write every copy until its look.
    everywhere: bool,
    /// It may set marks.
    marks: bool,
}

/// Pages watched until the next hand-over: copy, from, to.
type Watched = Vec<(Arc<Shadow>, usize, usize)>;

struct Verify {
    /// Given, not finished yet, in send order.
    given: VecDeque<Planned>,
    /// The pages that went back since the last hand-over.
    watched: Watched,
}

static VERIFY: Mutex<Verify> = Mutex::new(Verify { given: VecDeque::new(), watched: Vec::new() });

fn verify() -> MutexGuard<'static, Verify> {
    VERIFY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last line (`verify2`).
static VSTATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const V_GIVEN: usize = 0;
/// Pages watched, and those the title wrote before the next hand-over.
const V_WATCHED: usize = 1;
const V_WRITTEN: usize = 2;
/// Submissions that wrote outside their plan, their pages, those that
/// marked with no marks planned.
const V_MISSED: usize = 3;
const V_MISSED_PAGES: usize = 4;
const V_MISSED_MARKS: usize = 5;
/// The plain landing's ns, and finishes with no plan (not paired).
const V_LANDING_NS: usize = 6;
const V_UNPAIRED: usize = 7;
/// Over the run (tests and the warnings).
static V_WRITTEN_ALL: AtomicU64 = AtomicU64::new(0);
static V_MISSED_ALL: AtomicU64 = AtomicU64::new(0);

/// `verify2`: submission `value` is given with `plan` (under the submission
/// lock, before it is left). First, the pages watched since the last
/// hand-over that the title wrote meanwhile (a).
pub(crate) fn verify_give(value: u64, plan: &Plan) {
    let watched = std::mem::take(&mut verify().watched);
    verify_watched(&watched);
    let mut written = plan.lands.clone();
    join(&mut written, plan.copies.iter().flat_map(|(_, l)| l.iter().copied()));
    verify().given.push_back(Planned { value, written, everywhere: plan.memory, marks: plan.marks });
    VSTATS[V_GIVEN].fetch_add(1, Relaxed);
}

/// The pages of `watched` the title wrote since they went back.
fn verify_watched(watched: &Watched) {
    let written = watched.iter().filter(|(copy, x, y)| copy.tracker().is_some_and(|t| !t.unchanged(*x, *y))).count() as u64;
    VSTATS[V_WATCHED].fetch_add(watched.len() as u64, Relaxed);
    VSTATS[V_WRITTEN].fetch_add(written, Relaxed);
    if written > 0 && V_WRITTEN_ALL.fetch_add(written, Relaxed) == 0 {
        tracing::warn!(
            written,
            watched = watched.len(),
            "LANDER=verify2: the title wrote pages a submission wrote back before the next hand-over \
             (with the relay, before that submission's landing)"
        );
    }
}

/// 64 KiB pages of `[from, to)`, each cut to it.
fn pages(from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> {
    let page = crate::watch::PAGE;
    (from / page * page..to).step_by(page).map(move |p| (p.max(from), (p + page).min(to)))
}

/// `verify2`: submission `value` was finished plainly (its landing took
/// `landing`); `set`: what it wrote (the look's write set). Counted: (b)
/// what it wrote outside the relay's plan of it (pages; marks with none
/// planned), which the relay's gates before its look would have missed;
/// and the pages that go back are watched until the next hand-over (a).
pub(crate) fn verify_landed(value: u64, set: lander::WriteSet, landing: std::time::Duration) {
    let (copies, extra, check, marked) = set.into_verify();
    VSTATS[V_LANDING_NS].fetch_add(landing.as_nanos() as u64, Relaxed);
    let planned = {
        let mut v = verify();
        while v.given.front().is_some_and(|p| p.value < value) {
            v.given.pop_front();
            VSTATS[V_UNPAIRED].fetch_add(1, Relaxed);
        }
        if v.given.front().is_some_and(|p| p.value == value) { v.given.pop_front() } else { None }
    };
    let Some(planned) = planned else {
        VSTATS[V_UNPAIRED].fetch_add(1, Relaxed);
        return;
    };
    if !planned.everywhere {
        let mut outside = 0u64;
        let own = copies.iter().flat_map(|(copy, list)| {
            let (start, len) = copy.range();
            let (start, end) = (start as usize, (start + len) as usize);
            list.iter().map(move |&(a, b)| (a.max(start), b.min(end)))
        });
        for (a, b) in own.chain(extra.iter().copied()).filter(|r| r.0 < r.1) {
            outside += pages(a, b).filter(|&(x, y)| !lander::covers(&planned.written, x, y)).count() as u64;
        }
        let marks = marked && !planned.marks;
        if outside > 0 || marks {
            VSTATS[V_MISSED].fetch_add(1, Relaxed);
            VSTATS[V_MISSED_PAGES].fetch_add(outside, Relaxed);
            VSTATS[V_MISSED_MARKS].fetch_add(u64::from(marks), Relaxed);
            if V_MISSED_ALL.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    value,
                    outside,
                    marks,
                    "LANDER=verify2: a submission wrote outside what the relay planned for it"
                );
            }
        }
    }
    // The pages that went back, the title having written none since the
    // copy took them (the copy-back included).
    let mut watched = Watched::new();
    for (copy, ranges) in check {
        let Some(t) = copy.tracker().filter(|_| !copy.is_aliased()) else { continue };
        let (start, len) = copy.range();
        let (start, end) = (start as usize, (start + len) as usize);
        for &(a, b) in &ranges {
            for (x, y) in pages(a.max(start), b.min(end)) {
                if x < y && t.untracked(x, y).is_empty() && t.unchanged(x, y) {
                    watched.push((copy.clone(), x, y));
                }
            }
        }
    }
    verify().watched.extend(watched);
}

/// `verify2`: watched pages the title wrote, and submissions that wrote
/// outside their plan, over the run (tests); the pages still watched are
/// looked at first.
#[cfg(test)]
pub(crate) fn verify_found() -> (u64, u64) {
    let watched = std::mem::take(&mut verify().watched);
    verify_watched(&watched);
    (V_WRITTEN_ALL.load(Relaxed), V_MISSED_ALL.load(Relaxed))
}

/// The `lander:` line with `verify2` (per frame); `outside`: pages landed
/// outside the write set (the title-memory page-table path).
pub(crate) fn verify_line(frames: f64, outside: f64) -> String {
    let f = frames.max(1.0);
    let s: Vec<u64> = VSTATS.iter().map(|a| a.swap(0, Relaxed)).collect();
    format!(
        "lander (LANDER=verify2: the plain finish, the relay's bookkeeping beside it): {:.1} submissions \
         left a frame, plain landing {:.1} ms; (a) pages written back that the title wrote before the next \
         hand-over {:.2} (of {:.0} watched; must be 0); (b) submissions that wrote outside what the relay planned \
         {:.2} ({:.1} pages; {:.2} marked with no marks planned; must be 0), pages landed outside the write set \
         {:.1} (must be 0); finishes not paired with a plan {:.2}",
        s[V_GIVEN] as f64 / f,
        s[V_LANDING_NS] as f64 / 1e6 / f,
        s[V_WRITTEN] as f64 / f,
        s[V_WATCHED] as f64 / f,
        s[V_MISSED] as f64 / f,
        s[V_MISSED_PAGES] as f64 / f,
        s[V_MISSED_MARKS] as f64 / f,
        outside,
        s[V_UNPAIRED] as f64 / f,
    )
}
