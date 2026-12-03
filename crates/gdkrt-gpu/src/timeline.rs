//! mac: `METAL_TIMELINE=<ms>` (off by default; a log, it changes
//! nothing else): what happened, and when, in the frames that took longer
//! than `<ms>` on the Metal backend.
//!
//! The frame summary's times are means; they do not say what a late frame
//! waited for. Here the title's calls and our workers' steps leave a mark
//! each ([`note`]): a submission (`exec` with its lists, then each step's
//! microseconds as `x_..._us`: work paid, shader writes, descriptor heaps,
//! the wait for the upload lock and the texture uploads, with `refreshed_us`
//! for a frame's full refresh, segments, what could run; `exec.` at its end),
//! a queue's `signal`, a fence the title asked to be told about and a fence
//! moving, a frame wait with the microseconds it slept, a present asked for
//! (`present`) and shown (`SHOWN`), and on our threads a stream handed to
//! Metal (`commit`, with its words, to `commit.`, with its serial) and the
//! serial the GPU has finished (`gpu_done`, once a serial), and on any thread
//! a call into the library that took 0.5 ms or more (`lib_<entry>_us`, but for
//! the waits for the GPU). On the title's recording threads a list's `Reset`
//! and `Close` (`list_reset`, and `list_close` with the words recorded): the
//! render thread's gaps between submissions are waits for them if each gap
//! ends at the last `list_close` before it. With each `present`, the
//! `GetCompletedValue` calls since the one before (`fence_polls`). When a
//! present comes later than
//! `<ms>` after the one before, the marks since a little before that one are
//! logged as one line, `ms thread mark value`, times from that present; at
//! most [`LINES`] lines between two frame summaries.
//!
//! Read on 1 December (the opening's intro, a scene streaming in): the title
//! has its whole frame recorded when it submits the first list (20 lists in
//! 4 ms), then waits for the GPU; in the frames over 45 ms it spent 21 ms in
//! the frame's texture refresh, 5 ms in the uploads of textures first bound
//! mid-frame, 4 ms in the heaps, 13 ms between its own submissions and 23 ms
//! waiting for the GPU. No call into the library of 0.5 ms or more falls in
//! those 13 ms on the title's thread: they are the title's own.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Lines between two frame summaries.
const LINES: u32 = 40;
/// Marks kept.
const KEPT: usize = 4096;
/// Marks from this long before the frame's start are logged with it (ns).
const BEFORE: u64 = 45_000_000;

fn limit_ns() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let ms = std::env::var("METAL_TIMELINE").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|ms| *ms >= 1.0);
        match ms {
            Some(ms) => {
                tracing::info!(ms, "METAL_TIMELINE: frames longer than this are logged mark by mark");
                (ms * 1e6) as u64
            }
            None => 0,
        }
    })
}

/// Whether marks are kept; read once.
pub(crate) fn on() -> bool {
    limit_ns() != 0
}

fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn thread() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    thread_local!(static ID: u32 = NEXT.fetch_add(1, Ordering::Relaxed));
    ID.with(|id| *id)
}

static MARKS: Mutex<VecDeque<(u64, u32, &'static str, u64)>> = Mutex::new(VecDeque::new());
static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU32 = AtomicU32::new(0);

/// Leaves the mark `what` with `value`, now, for the calling thread.
pub(crate) fn note(what: &'static str, value: u64) {
    if !on() {
        return;
    }
    let mark = (now(), thread(), what, value);
    let mut marks = MARKS.lock().unwrap_or_else(|e| e.into_inner());
    if marks.len() == KEPT {
        marks.pop_front();
    }
    marks.push_back(mark);
}

/// A frame was shown: logs the marks of the frame it ends if it was late.
pub(crate) fn presented(frame: u64) {
    if !on() {
        return;
    }
    note("SHOWN", frame);
    let at = now();
    let last = LAST_PRESENT.swap(at, Ordering::Relaxed);
    if last == 0 || at - last < limit_ns() || LOGGED.fetch_add(1, Ordering::Relaxed) >= LINES {
        return;
    }
    let from = last.saturating_sub(BEFORE);
    let marks = MARKS.lock().unwrap_or_else(|e| e.into_inner());
    let text: Vec<String> = marks
        .iter()
        .filter(|m| m.0 >= from)
        .map(|&(ns, thread, what, value)| format!("{:.1} t{thread} {what} {value}", (ns as f64 - last as f64) / 1e6))
        .collect();
    drop(marks);
    tracing::info!("late frame (METAL_TIMELINE) frame={frame} ms={:.1}: {}", (at - last) as f64 / 1e6, text.join(" | "));
}

/// A frame summary was logged: the next ones may log [`LINES`] frames again.
pub(crate) fn summarized() {
    LOGGED.store(0, Ordering::Relaxed);
}
