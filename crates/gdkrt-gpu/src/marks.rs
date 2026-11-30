//! mac (prep115): the switches of the marks translated shaders set
//! (`gdkrt_shader::emit`, "Read marks" and "Write marks"), each its own
//! part of the shader cache's key (`crate::shader_cache::translation_build`).
//!
//! * `READ_MARKS`: `1` or unset, as before: every image read of a
//!   texture view a program takes from the heap itself marks the view's
//!   heap index in the bitmap (`crate::shadow::take_reads`), so that views
//!   left null until read are made, and the eviction pass sees what is
//!   used. `0`: none, for measurements only (views left null stay null).
//!   `host`: a read whose heap index is made of the program's user data
//!   and constants alone (`gdkrt_shader::emit::Options::host_read_marks`)
//!   has no mark in the shader; the host works the index out at the draw
//!   from the user data it binds (`crate::host::HostList::note_host_reads`)
//!   and hands it over when the list is submitted, after that submission's
//!   eviction pass ([`submitted`]), where both [`take_for_reads`] (made for
//!   what follows, before or right after the submission runs) and
//!   [`take_since`] (the eviction pass's use stamps) find it. That is every
//!   slot the shader's mark would set, or more (a read on a path the draw
//!   does not take, a select's other side), and never later: exact by
//!   construction. A program left with no mark binds no bitmap, so a pixel
//!   program has no side effects. The other reads keep their marks.
//!   `verify`: as `host`, and the shader also marks those reads, in their
//!   own bits (`gdkrt_shader::emit::VIEW_READS_VERIFY`): after each
//!   submission the host counts the slots shaders marked there that it did
//!   not work out within the last two frames ([`check`]; must be 0), and
//!   takes them as read marks, so the picture is `host`'s.
//! * `WRITE_MARKS`: `1` or unset, as before: stores and atomics
//!   through heap buffer views mark the pages they write, which go back
//!   into title memory (`crate::shadow::take_marks`; the lander's and the
//!   relay's write sets read them). `0`: none, for measurements only
//!   (shaders' writes through views then go back only where a list
//!   declared them).
//!
//! Plain std, so its tests run on any host.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// How image reads of heap texture views are marked (`READ_MARKS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadMarks {
    /// In the shader, as before.
    Gpu,
    /// Not at all (a measurement: views left null stay null).
    Off,
    /// By the host where the index is made of user data and constants.
    Host,
    /// As [`ReadMarks::Host`], checked against the shaders' own marks.
    Verify,
}

/// `READ_MARKS`'s rule: `0` is [`ReadMarks::Off`], `host` and
/// `verify` theirs, anything else (unset, `1`) [`ReadMarks::Gpu`].
pub(crate) fn read_rule(value: Option<&str>) -> ReadMarks {
    match value.map(str::trim) {
        Some("0") => ReadMarks::Off,
        Some("host") => ReadMarks::Host,
        Some("verify") => ReadMarks::Verify,
        _ => ReadMarks::Gpu,
    }
}

/// Whether translations leave the read marks of user-data indices to the
/// host (`READ_MARKS=host` or `verify`).
pub(crate) fn host_on() -> bool {
    matches!(read_marks(), ReadMarks::Host | ReadMarks::Verify)
}

/// `READ_MARKS`, read once; says so in the log when it changes
/// anything.
pub(crate) fn read_marks() -> ReadMarks {
    static MODE: OnceLock<ReadMarks> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = read_rule(std::env::var("READ_MARKS").ok().as_deref());
        match mode {
            ReadMarks::Off => tracing::warn!(
                "READ_MARKS=0: shaders set no read marks (a measurement): texture views left null until a \
                 shader reads them stay null, and the eviction pass sees no heap reads"
            ),
            ReadMarks::Host => tracing::info!(
                "READ_MARKS=host: reads of heap texture views at indices made of user data and constants \
                 are marked by the host at each draw, not in the shader (the line \"read marks by the host\")"
            ),
            ReadMarks::Verify => tracing::info!(
                "READ_MARKS=verify: as host, and those reads are marked in the shader too, in bits of \
                 their own, against which the host's are checked (the line \"read marks by the host\": \
                 not worked out must be 0)"
            ),
            ReadMarks::Gpu => {}
        }
        mode
    })
}

/// `WRITE_MARKS`'s rule: on unless `0`.
pub(crate) fn write_rule(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// `WRITE_MARKS`, read once; says so in the log when it is off.
pub(crate) fn write_marks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = write_rule(std::env::var("WRITE_MARKS").ok().as_deref());
        if !on {
            tracing::warn!(
                "WRITE_MARKS=0: shaders set no write marks (a measurement): their writes through heap buffer \
                 views go back into title memory only where a list declared them"
            );
        }
        on
    })
}

/// The heap slots `programs` (`gdkrt_shader::emit::host_slot`) give over
/// a draw's user-data dwords `user`, those below the heap's size.
pub(crate) fn host_slots(programs: &[Vec<u32>], user: &[u32]) -> Vec<u32> {
    let mut slots: Vec<u32> = programs
        .iter()
        .filter_map(|p| gdkrt_shader::emit::host_slot::run(p, user))
        .filter(|&slot| slot < gdkrt_shader::emit::HEAP_VIEWS)
        .collect();
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// The slots the host marked as read for submissions since the last
/// [`take_for_reads`] and since the last [`take_since`].
static HANDED: Mutex<(Vec<u32>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));

/// Counts for the line since the last one: lists handed over, slots
/// handed over, verify checks (submissions), slots shaders marked in the
/// verify bits, of them not worked out by the host.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const LISTS: usize = 0;
const SLOTS: usize = 1;
const CHECKS: usize = 2;
const VERIFY_MARKED: usize = 3;
const MISSED: usize = 4;

/// Per heap slot, under `verify`: the presented frame plus one of the last
/// submission whose lists the host marked it for (0: never).
fn worked_out() -> &'static [AtomicU32] {
    static AT: OnceLock<Box<[AtomicU32]>> = OnceLock::new();
    AT.get_or_init(|| (0..gdkrt_shader::emit::HEAP_VIEWS).map(|_| AtomicU32::new(0)).collect())
}

/// A submission's list marked `slots` as read by the host
/// (`crate::host::HostList::host_reads`): after the submission's eviction
/// pass, before it runs.
pub(crate) fn submitted(slots: &[u32]) {
    COUNTS[LISTS].fetch_add(1, Relaxed);
    if slots.is_empty() {
        return;
    }
    COUNTS[SLOTS].fetch_add(slots.len() as u64, Relaxed);
    if read_marks() == ReadMarks::Verify {
        let at = stored(frame());
        let table = worked_out();
        for &s in slots {
            table[s as usize].store(at, Relaxed);
        }
    }
    let mut handed = HANDED.lock().unwrap_or_else(|e| e.into_inner());
    handed.0.extend_from_slice(slots);
    handed.1.extend_from_slice(slots);
}

/// The slots handed over since the last call, for `crate::shadow::take_reads`.
pub(crate) fn take_for_reads() -> Vec<u32> {
    std::mem::take(&mut HANDED.lock().unwrap_or_else(|e| e.into_inner()).0)
}

/// The slots handed over since the last call, for `crate::shadow::reads_since`.
pub(crate) fn take_since() -> Vec<u32> {
    std::mem::take(&mut HANDED.lock().unwrap_or_else(|e| e.into_inner()).1)
}

/// The presented frame.
fn frame() -> u64 {
    crate::queue::presented()
}

/// A frame as [`worked_out`] keeps it: plus one, so 0 is "never".
fn stored(frame: u64) -> u32 {
    frame.saturating_add(1).min(u64::from(u32::MAX)) as u32
}

/// Under `verify`, after a submission: `bits`, the verify read marks
/// (`gdkrt_shader::emit::VIEW_READS_VERIFY`, one bit a heap slot), are
/// checked against the slots the host worked out within the last two
/// presented frames, counted, and cleared; returns the slots they name,
/// which are then taken as read marks.
pub(crate) fn check(bits: &mut [u32]) -> Vec<u32> {
    let now = frame();
    let table = worked_out();
    let mut marked = Vec::new();
    let mut missed: Vec<u32> = Vec::new();
    for (w, word) in bits.iter_mut().enumerate() {
        let mut x = std::mem::take(word);
        while x != 0 {
            let slot = w as u32 * 32 + x.trailing_zeros();
            x &= x - 1;
            marked.push(slot);
            let at = table.get(slot as usize).map_or(0, |a| a.load(Relaxed));
            if !recent(at, now) {
                missed.push(slot);
            }
        }
    }
    COUNTS[CHECKS].fetch_add(1, Relaxed);
    COUNTS[VERIFY_MARKED].fetch_add(marked.len() as u64, Relaxed);
    if !missed.is_empty() {
        let before = COUNTS[MISSED].fetch_add(missed.len() as u64, Relaxed);
        if before == 0 {
            tracing::warn!(
                missed = missed.len(),
                first = ?&missed[..missed.len().min(8)],
                "READ_MARKS=verify: shaders read heap texture views the host did not work out (must be 0)"
            );
        }
    }
    marked
}

/// Whether a slot worked out at stored frame `at` (0: never) counts for a
/// read checked at presented frame `now`: within the last two frames, or
/// noted at a later one (another thread's).
fn recent(at: u32, now: u64) -> bool {
    at != 0 && u64::from(at - 1) + 2 >= now
}

/// The line since the last one (every 5 s or so, from
/// `crate::shadow::take_reads`), when the host sets read marks.
pub(crate) fn maybe_line() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static FRAME: AtomicU64 = AtomicU64::new(0);
    if !host_on() {
        return;
    }
    let now = std::time::Instant::now();
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        match *last {
            Some(at) if now.duration_since(at).as_secs() < 5 => return,
            None => {
                *last = Some(now);
                FRAME.store(frame(), Relaxed);
                return;
            }
            _ => *last = Some(now),
        }
    }
    let f = frame();
    let frames = f.saturating_sub(FRAME.swap(f, Relaxed)).max(1) as f64;
    let [lists, slots, checks, marked, missed] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let total = MISSED_TOTAL.fetch_add(missed, Relaxed) + missed;
    tracing::info!("{}", line(frames, [lists, slots, checks, marked, missed], total, read_marks() == ReadMarks::Verify));
}

/// Of `verify`'s slots not worked out, since the start.
static MISSED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// The line's text: per frame over `frames` frames.
fn line(frames: f64, [lists, slots, checks, marked, missed]: [u64; 5], total: u64, verify: bool) -> String {
    let mut text = format!(
        "read marks by the host (READ_MARKS={}): {:.1} slots/frame in {:.1} lists/frame",
        if verify { "verify" } else { "host" },
        slots as f64 / frames,
        lists as f64 / frames
    );
    if verify {
        text += &format!(
            "; verify: {:.1} slots/frame marked by shaders in {:.1} checks/frame, {missed} not worked out (since \
             the start {total}, must be 0)",
            marked as f64 / frames,
            checks as f64 / frames
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_marks_stay_in_the_shader_unless_turned_off() {
        assert_eq!(read_rule(None), ReadMarks::Gpu);
        assert_eq!(read_rule(Some("1")), ReadMarks::Gpu);
        assert_eq!(read_rule(Some(" 0 ")), ReadMarks::Off);
        assert_eq!(read_rule(Some("host")), ReadMarks::Host);
        assert_eq!(read_rule(Some("verify")), ReadMarks::Verify);
        assert_eq!(read_rule(Some("garbage")), ReadMarks::Gpu, "an unknown value changes nothing");
    }

    /// The host's slots are the programs' values over the draw's user
    /// data, each once, and only those inside the heap.
    #[test]
    fn host_slots_run_the_programs_over_the_user_data() {
        use gdkrt_shader::emit::host_slot::{ADD, CONST, LSHR, USER};
        // (user[1] + 64) >> 5, the constant 7, again 7, and one past the heap.
        let programs = vec![
            vec![USER, 1, CONST, 64, ADD, CONST, 5, LSHR],
            vec![CONST, 7],
            vec![CONST, 3, CONST, 4, ADD],
            vec![CONST, gdkrt_shader::emit::HEAP_VIEWS],
        ];
        assert_eq!(host_slots(&programs, &[0, 32 * 100 - 64]), vec![7, 100]);
        // A dword past the user data reads 0, as the host binds it.
        assert_eq!(host_slots(&[vec![USER, 9]], &[5]), vec![0]);
    }

    /// Verify counts a shader's mark as worked out within two frames of
    /// the host's, and never otherwise.
    #[test]
    fn verify_takes_recent_work_as_worked_out() {
        assert!(!recent(0, 0), "never worked out");
        assert!(recent(stored(10), 10) && recent(stored(10), 12));
        assert!(!recent(stored(10), 13), "too long ago");
        assert!(recent(stored(12), 10), "a later frame's (another thread)");
    }

    #[test]
    fn the_line_names_its_mode_and_the_misses() {
        let host = line(2.0, [4, 10, 0, 0, 0], 0, false);
        assert!(host.contains("READ_MARKS=host") && host.contains("5.0 slots/frame in 2.0 lists"), "{host}");
        assert!(!host.contains("verify:"), "{host}");
        let verify = line(1.0, [1, 3, 2, 3, 1], 4, true);
        assert!(verify.contains("1 not worked out (since the start 4, must be 0)"), "{verify}");
    }

    #[test]
    fn write_marks_stay_on_unless_turned_off() {
        assert!(write_rule(None));
        assert!(write_rule(Some("1")));
        assert!(!write_rule(Some("0")));
        assert!(write_rule(Some("off")), "only 0 turns them off");
    }
}
