//! mac (`GPU=metal`): indirect records the title has not filled run
//! empty and cost nothing, with `INDIRECT_UNFILLED=1` (off unless
//! set). From 64bitMango 2ddf33f3 (after avatarmanz a9c2e991 and 8d6b1a6c),
//! which does it in the D3D12 path's clamp (`crate::indirect`); here it is
//! the Metal path's clamp (`tools/macos/metal-bridge.sh`, `clamp_batch`).
//! Plain std, so its tests run everywhere.
//!
//! The title leaves all ones in a slot of an indirect buffer it has not
//! filled. Such a record was clamped like any other: a draw to 2^24
//! vertices and 2^26 vertex instances, so two of them took a command
//! buffer's whole budget (2^27) and every record after them ran empty, on
//! top of the 2^26 garbage vertex instances each one drew; a mesh dispatch
//! to 65,535 groups of whatever lay beside it.
//!
//! With the switch a record is taken for unfilled, runs empty and is
//! charged nothing ([`unfilled`]): a draw of 2^23 vertices or indices an
//! instance or more, a mesh dispatch of more than 65,535 groups. Indirect
//! dispatches are clamped as before (their wide records are real:
//! `crate::indirect::widest`).
//!
//! The switch reaches the bridge with each indirect command, in the upper
//! half of the operand that names the widest dispatch ([`operand`]); the
//! bridge's ABI went up with it (15).
//!
//! shortcut: the D3D12 path's clamps (`indirect-clamp.hlsl` and their
//! batched and hoisted forms) are left as they are; the switch does nothing
//! there. Not counted in the frame line, as the source counts them.

// Its callers are the Metal path's, built for Windows only.
#![cfg_attr(not(windows), allow(dead_code))]

/// The vertices or indices an instance from which a draw record is none of
/// the title's.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const MOST_DRAW: u32 = 1 << 23;

/// The groups past which a mesh dispatch record is none of the title's
/// (the console's are one-dimensional and D3D12's limit is 65,535).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const MOST_GROUPS: u32 = 65_535;

/// The bit of [`operand`]'s upper half that asks the bridge's clamp to run
/// unfilled records empty (`ClampJob.flags` there).
pub(crate) const RUN_EMPTY: u32 = 1;

/// Whether a record whose first word is `first` is a slot the title has not
/// filled. `kind` as the bridge numbers them (`metal::stream::Indirect`): 0
/// a draw, 1 an indexed draw, 2 a dispatch, 3 a mesh dispatch, 4 and 5 a
/// draw and an indexed draw through a geometry program. The bridge's clamp
/// has the same rule (in its shader, which nothing here can call); this is
/// its statement in one place, for the tests below.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn unfilled(kind: u32, first: u32) -> bool {
    match kind {
        2 => false,
        3 => first > MOST_GROUPS,
        _ => first >= MOST_DRAW,
    }
}

/// Whether `INDIRECT_UNFILLED`'s value turns it on: `1` only.
fn wanted(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether unfilled records run empty. Read once, and said once.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::FORCED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = wanted(std::env::var("INDIRECT_UNFILLED").ok().as_deref());
        if on {
            tracing::info!(
                "INDIRECT_UNFILLED=1: indirect draw and mesh records the title has not filled run empty and are charged nothing (GPU=metal)"
            );
        }
        on
    })
}

/// The operand of an indirect command that names the widest dispatch
/// (`widest`, its lower half) and the clamp's flags (its upper half).
pub(crate) fn operand(widest: u32, run_empty: bool) -> u64 {
    let flags = if run_empty { RUN_EMPTY } else { 0 } | if mesh_first_count() { MESH_FIRST_COUNT } else { 0 };
    u64::from(widest) | u64::from(flags) << 32
}

/// The Metal clamp's flag for [`mesh_first_count`].
const MESH_FIRST_COUNT: u32 = 2;

/// mac: `MESH_FIRST_COUNT=1` (off by default; native Metal backend): an indirect mesh
/// record runs its first count alone, as `(x, 1, 1)`, whatever its other two hold, as a
/// direct mesh dispatch does. From pragyaangaur 118f5594 (which has it from gdkrt AMD
/// 803a301 and Regdkrt f165475): the console's mesh dispatches are one-dimensional and the
/// title's terrain tessellation stores its records as `(n, 0, 0)`, which the clamp's
/// `(x, min(y, 1), min(z, 1))` ran as no groups, so the ground was not drawn and was shaded
/// black. Upstream changed its D3D12 clamps (`indirect-clamp.hlsl`); this is the same rule
/// in the Metal library's clamp (`tools/macos/metal-bridge.sh`, `clamped`). A record of no
/// groups, or an unfilled one over 65,535 groups, stays empty.
pub(crate) fn mesh_first_count() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MESH_FIRST_COUNT");
        if on {
            tracing::info!("MESH_FIRST_COUNT=1: an indirect mesh record runs its first count alone, as (x, 1, 1)");
        }
        on
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        /// This thread's [`super::on`], where a test sets it.
        pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    /// The bridge's clamp of one tile of draw records (kinds 0 and 1; up
    /// to 64, which one thread group charges in order), as `metal-bridge.sh`
    /// has it: the clamped (count, instances) of each record and what the
    /// tile adds to the budget word, records past the budget run empty.
    /// `flags`: [`RUN_EMPTY`] or 0.
    fn clamp_draws(records: &[[u32; 2]], flags: u32) -> (Vec<[u32; 2]>, u32) {
        const BUDGET: u32 = 1 << 27;
        assert!(records.len() <= 64, "one tile");
        let (mut left, mut spent) = (BUDGET, 0);
        let clamped = records
            .iter()
            .map(|&[first, second]| {
                let mut count = first.min(1 << 24);
                let mut instances = second.min((1 << 26) / count.max(1));
                if flags & RUN_EMPTY != 0 && unfilled(0, first) {
                    (count, instances) = (0, 0);
                }
                let cost = count * instances;
                if cost > left {
                    // The first record that does not fit takes what is
                    // left, so those after it in the tile run empty too.
                    left = 0;
                    [0, instances]
                } else {
                    left -= cost;
                    spent += cost;
                    [count, instances]
                }
            })
            .collect();
        (clamped, spent)
    }

    #[test]
    fn only_one_turns_it_on() {
        assert!(!wanted(None));
        assert!(!wanted(Some("")));
        assert!(!wanted(Some("0")));
        assert!(wanted(Some("1")));
        assert!(wanted(Some(" 1 ")));
    }

    /// The flags ride in the operand's upper half; a bridge that reads its
    /// lower half alone finds the widest dispatch as before.
    #[test]
    fn the_flags_are_the_upper_half_of_the_widest_operand() {
        for widest in [65_535u32, 1 << 20, u32::MAX] {
            assert_eq!(operand(widest, false), u64::from(widest));
            let on = operand(widest, true);
            assert_eq!(on as u32, widest);
            assert_eq!((on >> 32) as u32, RUN_EMPTY);
        }
    }

    /// What counts as unfilled: all ones, and any draw from 2^23 vertices
    /// an instance; a mesh dispatch past 65,535 groups; never a dispatch.
    #[test]
    fn unfilled_is_all_ones_and_what_no_title_draws() {
        for kind in [0, 1, 4, 5] {
            assert!(unfilled(kind, u32::MAX), "kind {kind}");
            assert!(unfilled(kind, MOST_DRAW), "kind {kind}");
            assert!(!unfilled(kind, MOST_DRAW - 1), "kind {kind}");
            assert!(!unfilled(kind, 0) && !unfilled(kind, 100), "kind {kind}");
        }
        assert!(unfilled(3, u32::MAX) && unfilled(3, MOST_GROUPS + 1));
        assert!(!unfilled(3, MOST_GROUPS) && !unfilled(3, 0));
        assert!(!unfilled(2, u32::MAX) && !unfilled(2, 67_440));
    }

    /// Unfilled records between draws leave the draws running; clamped (as
    /// before, and without the switch) the first takes half the budget and
    /// the second what is left, so the draws after them run empty.
    #[test]
    fn unfilled_records_run_empty_and_cost_nothing() {
        // In turn: a draw of 100, all ones, 2^23 vertices (the least that
        // is no draw), a draw of 7, the largest record that is still a
        // draw, a draw of 9.
        let most = MOST_DRAW - 1;
        let records = [
            [100, 1],
            [u32::MAX, u32::MAX],
            [MOST_DRAW, 1 << 20],
            [7, 2],
            [most, 1],
            [9, 1],
        ];
        let (with, spent) = clamp_draws(&records, RUN_EMPTY);
        assert_eq!(with, [[100, 1], [0, 0], [0, 0], [7, 2], [most, 1], [9, 1]]);
        assert_eq!(spent, 100 + 14 + most + 9);
        // As before: all ones is 2^24 by 4 (2^26), 2^23 by 8 the same, and
        // the two with the first draw are past 2^27.
        let (without, spent) = clamp_draws(&records, 0);
        assert_eq!(
            without,
            [[100, 1], [1 << 24, 4], [0, 8], [0, 2], [0, 1], [0, 1]]
        );
        assert_eq!(spent, 100 + (1 << 26));
    }
}
