//! A budget of waiting per pipeline over all frames
//! (`PIPELINE_WAIT_EACH_MS`; unset or 0: none, as before). From
//! 64bitMango e969acb2 (part), after SlaktarnVI / avatarmanz e823263
//! (`PIPELINE_WAIT_EACH_MS`, 500 ms by default there).
//!
//! Draws wait for a pipeline that is not made yet within the frame's budget
//! (`make::wait`): one whose build outlasts that budget, or that is never
//! made, takes the whole of it again in every frame that binds it. With a
//! budget of its own, once it has used that up a draw with it is dropped at
//! once, as one past the frame's budget is, until a worker has made it. A
//! stall guard.
//!
//! The wait is the D3D12 path's and the Metal path's alike
//! (`make::ready`, `make::ready_metal`), so the budget holds on both. Screen
//! passes' own long wait (`screen`) is not counted and not cut.
//!
//! Plain std, so its tests run everywhere.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The budget per pipeline, `None` for none. Read once.
fn each() -> Option<Duration> {
    static EACH: OnceLock<Option<Duration>> = OnceLock::new();
    *EACH.get_or_init(|| {
        let each = parse(std::env::var("PIPELINE_WAIT_EACH_MS").ok().as_deref());
        if let Some(each) = each {
            tracing::info!(
                ms = each.as_millis() as u64,
                "PIPELINE_WAIT_EACH_MS: a draw waits no longer than this for one pipeline over all frames"
            );
        }
        each
    })
}

/// `PIPELINE_WAIT_EACH_MS`'s value: milliseconds, `None` when it
/// is unset, unreadable or 0. Pure, for testing.
fn parse(value: Option<&str>) -> Option<Duration> {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms != 0)
        .map(Duration::from_millis)
}

/// What is left of a pipeline's own budget once `waited_us` was waited for
/// it: `Duration::MAX` without one.
pub(super) fn left(waited_us: &AtomicU64) -> Duration {
    left_of(each(), waited_us.load(Ordering::Relaxed))
}

fn left_of(each: Option<Duration>, waited_us: u64) -> Duration {
    each.map_or(Duration::MAX, |each| {
        each.saturating_sub(Duration::from_micros(waited_us))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_budget_unless_set() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("x")), None);
        assert_eq!(parse(Some("-5")), None);
        assert_eq!(parse(Some(" 500 ")), Some(Duration::from_millis(500)));
        assert_eq!(left_of(None, 10_000_000), Duration::MAX, "none: as before");
    }

    #[test]
    fn a_pipeline_uses_its_budget_up_over_frames() {
        let each = Some(Duration::from_millis(500));
        assert_eq!(left_of(each, 0), Duration::from_millis(500));
        assert_eq!(left_of(each, 200_000), Duration::from_millis(300));
        assert_eq!(left_of(each, 500_000), Duration::ZERO);
        assert_eq!(left_of(each, 900_000), Duration::ZERO);
    }

    /// The frame's budget and the pipeline's own bound a wait together: the
    /// lesser is what is left, as `make::wait` takes it.
    #[test]
    fn the_lesser_of_the_frames_and_the_pipelines_budget_is_left() {
        let frame = Duration::from_millis(500);
        let each = Some(Duration::from_millis(800));
        assert_eq!(frame.min(left_of(each, 0)), frame);
        assert_eq!(
            frame.min(left_of(each, 600_000)),
            Duration::from_millis(200)
        );
        assert_eq!(frame.min(left_of(each, 800_000)), Duration::ZERO);
        assert_eq!(frame.min(left_of(None, 800_000)), frame);
    }
}
