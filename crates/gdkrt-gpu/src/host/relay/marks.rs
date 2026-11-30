//! mac (`LANDER=2`, 30 November): the shared written-pages marks
//! at flights' looks (`notes/relay.md` "Marks per flight").
//!
//! Shaders of every submission set bits in one bitmap per kind
//! (`crate::shadow::take_marks`), and a look takes all bits set so far and
//! clears them. A flight that may mark is not given while an earlier one
//! that may mark is not looked at (`relay::before_give`), but a flight that
//! plans no marks was looked at like any other: if a later flight that may
//! mark was in the air then, its look took that flight's marks set so far
//! (pages copied back at the wrong landing, maybe with bytes the GPU had
//! not finished; the later flight's look and landing without them). Now
//! such a look leaves the shared marks set for the later flight's look.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Since the last line: looks that left the shared marks to a later
/// flight that may mark; pages found at the look of a flight that planned
/// no marks and took them (must be 0).
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
const LEFT: usize = 0;
const STRAY: usize = 1;
static STRAY_ALL: AtomicU64 = AtomicU64::new(0);

/// Tests: the take before 30 November (every look takes the marks).
#[cfg(test)]
pub(crate) static OLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests: the pages each look took, in order.
#[cfg(test)]
pub(crate) static LOOKS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// What a look is to take, from [`before_look`].
pub(crate) struct Taking {
    planned: bool,
    left: bool,
}

/// Before flight `seq`'s look (`finish_look`): it leaves the shared marks
/// set if a later flight in the air may mark (that one's look takes them;
/// marks this flight set, if its plan missed them, go back at that later
/// landing). Under the submission lock.
pub(crate) fn before_look(seq: u64) -> Taking {
    let (planned, later) = {
        let l = super::line();
        let mut from = l.flights.iter().skip_while(|f| f.seq != seq);
        let planned = from.next().is_some_and(|f| f.plan.marks);
        (planned, from.any(|f| f.plan.marks))
    };
    #[cfg(test)]
    let later = later && !OLD.load(Relaxed);
    if later {
        COUNTS[LEFT].fetch_add(1, Relaxed);
    }
    crate::shadow::leave_marks(later);
    Taking { planned, left: later }
}

impl Taking {
    /// After the look: what it took (`Look::marked`).
    pub(crate) fn after(self, marked: &crate::shadow::Marked) {
        crate::shadow::leave_marks(false);
        let pages: usize = marked.iter().map(|(_, p)| p.len()).sum();
        #[cfg(test)]
        LOOKS.lock().unwrap_or_else(|e| e.into_inner()).push(pages);
        if !self.planned && !self.left && pages > 0 {
            COUNTS[STRAY].fetch_add(pages as u64, Relaxed);
            STRAY_ALL.fetch_add(pages as u64, Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(pages, "LANDER=2: marks found at the look of a flight that planned none"));
        }
    }
}

/// Tests: (looks that left the marks, pages found at the look of a flight
/// that planned none since the start), not taken.
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64) {
    (COUNTS[LEFT].load(Relaxed), STRAY_ALL.load(Relaxed))
}

/// The `=2` relay line's part (appended after the others), per frame.
pub(crate) fn line_part(frames: f64) -> String {
    let f = frames.max(1.0);
    let c = COUNTS.each_ref().map(|n| n.swap(0, Relaxed));
    format!(
        "; shared marks: {:.1} looks of a flight that plans no marks left them to a later flight that may mark (taken \
         there before 30 November), {:.2} pages found at the look of a flight that planned none (must be 0; since the \
         start {})",
        c[LEFT] as f64 / f,
        c[STRAY] as f64 / f,
        STRAY_ALL.load(Relaxed),
    )
}
