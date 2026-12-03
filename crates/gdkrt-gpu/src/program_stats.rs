//! mac: `PROGRAM_STATS=1` (off by default; a log, it changes nothing
//! else): which compute programs the title dispatches on the Metal backend,
//! and how often.
//!
//! The bridge's own profiler (`METAL_STATS`) counts a frame's
//! dispatches (about 3,300 in the prison's common room on 1 December, 1,500
//! in a lighter view of it, with the frame's GPU time following the count)
//! but not whose they are. Here every dispatch recorded for Metal is counted
//! under its program: direct ones with their groups, indirect ones by call
//! (their counts are the GPU's). Programs are known by name, the bytes
//! `CS_...` in their shader container, as `crate::ray_skip` knows its own.
//!
//! With each `metal frame summary` one line gives the programs with the most
//! dispatches a frame since the last line: name, hash as logged, direct
//! dispatches a frame with their mean group count, indirect calls a frame.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Programs listed in a line.
const LISTED: usize = 14;

/// `PROGRAM_STATS_ONLY=<text>`: only the programs whose name holds the text are
/// listed, up to 40 of them (`Alpha`: the alpha light's programs, however few their dispatches).
fn only() -> Option<&'static str> {
    static ONLY: OnceLock<Option<String>> = OnceLock::new();
    ONLY.get_or_init(|| std::env::var("PROGRAM_STATS_ONLY").ok().filter(|v| !v.trim().is_empty())).as_deref()
}

/// Whether the counting is on; read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("PROGRAM_STATS");
        if on {
            tracing::info!(
                "PROGRAM_STATS=1: the compute programs with the most dispatches a frame are logged with each metal frame summary"
            );
        }
        on
    })
}

#[derive(Default)]
struct Counts {
    direct: u64,
    groups: u64,
    indirect: u64,
    /// Dispatch calls recorded while a render pass was open, which they ended.
    ended_pass: u64,
}

#[derive(Default)]
struct Stats {
    /// Program names by shader hash as logged.
    names: HashMap<String, String>,
    /// Dispatches since the last line, by shader hash as logged.
    counts: HashMap<String, Counts>,
    /// Pipelines' handles already logged (the bridge's `METAL_STATS=2`
    /// names pipelines by handle).
    handles: std::collections::HashSet<u64>,
}

static STATS: Mutex<Option<Stats>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Stats) -> R) -> R {
    let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
    f(stats.get_or_insert_with(Stats::default))
}

/// The program's name in a shader container: the first run of name
/// characters that starts with `CS_`, if it is more than the prefix.
pub(crate) fn name_in(container: &[u8]) -> Option<String> {
    let is_name = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_';
    let mut from = 0;
    while let Some(at) = container[from..].windows(3).position(|w| w == b"CS_") {
        let start = from + at;
        // Whatever comes before it: the bytes ahead of a name are the
        // container's own and can be anything.
        let len = container[start..].iter().take_while(|b| is_name(b)).count();
        if len > 5 {
            return Some(String::from_utf8_lossy(&container[start..start + len]).into_owned());
        }
        from = start + 3;
    }
    None
}

/// The title passed the shader container `container` of `stage` for the
/// first time, `hash` as logged. Nothing while the switch is off.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    if stage != "compute" || !on() {
        return;
    }
    if let Some(name) = name_in(container) {
        with(|s| s.names.insert(hash.to_owned(), name));
    }
}

fn count(hash: &str, f: impl FnOnce(&mut Counts)) {
    with(|s| match s.counts.get_mut(hash) {
        Some(c) => f(c),
        None => f(s.counts.entry(hash.to_owned()).or_default()),
    });
}

/// The pipeline `handle` runs the program `hash`: logged once, so that the
/// bridge's times by handle (`METAL_STATS=2`) can be read by name.
pub(crate) fn pipeline(hash: &str, handle: u64) {
    if !on() {
        return;
    }
    let name = with(|s| s.handles.insert(handle).then(|| s.names.get(hash).cloned().unwrap_or_else(|| "?".into())));
    if let Some(name) = name {
        tracing::info!("compute program pipeline (PROGRAM_STATS): handle={handle:x} hash={hash} name={name}");
    }
}

/// A dispatch of the program `hash` in `groups` groups was recorded.
pub(crate) fn dispatched(hash: &str, groups: [u32; 3]) {
    if on() {
        let all = groups.iter().map(|&g| u64::from(g.max(1))).product::<u64>();
        count(hash, |c| {
            c.direct += 1;
            c.groups += all;
        });
    }
}

/// A dispatch call of the program `hash` ended an open render pass.
pub(crate) fn ended_pass(hash: &str) {
    if on() {
        count(hash, |c| c.ended_pass += 1);
    }
}

/// An indirect dispatch call of the program `hash` was recorded.
pub(crate) fn dispatched_indirect(hash: &str) {
    if on() {
        count(hash, |c| c.indirect += 1);
    }
}

/// The line for `frames` frames of `counts`, busiest programs first; `None`
/// with nothing counted.
fn line(names: &HashMap<String, String>, counts: &HashMap<String, Counts>, frames: f64) -> Option<String> {
    if counts.is_empty() {
        return None;
    }
    let frames = frames.max(1.0);
    let mut all: Vec<(&String, &Counts)> = counts.iter().collect();
    all.sort_by(|a, b| (b.1.direct + b.1.indirect, a.0).cmp(&(a.1.direct + a.1.indirect, b.0)));
    let total: u64 = all.iter().map(|(_, c)| c.direct + c.indirect).sum();
    let listed: Vec<String> = all
        .iter()
        .filter(|(hash, _)| only().is_none_or(|text| names.get(*hash).is_some_and(|n| n.contains(text))))
        .take(if only().is_some() { 40 } else { LISTED })
        .map(|(hash, c)| {
            let name = names.get(*hash).map_or("?", String::as_str);
            let mut text = format!("{name} {hash}");
            if c.direct > 0 {
                text += &format!(
                    " {:.2} direct ({:.0} groups each)",
                    c.direct as f64 / frames,
                    c.groups as f64 / c.direct as f64
                );
            }
            if c.indirect > 0 {
                text += &format!(" {:.2} indirect", c.indirect as f64 / frames);
            }
            text
        })
        .collect();
    // The programs whose dispatches end the most open render passes.
    let mut enders: Vec<(&String, &Counts)> = counts.iter().filter(|(_, c)| c.ended_pass > 0).collect();
    enders.sort_by(|a, b| (b.1.ended_pass, a.0).cmp(&(a.1.ended_pass, b.0)));
    let ended: u64 = enders.iter().map(|(_, c)| c.ended_pass).sum();
    let ending: Vec<String> = enders
        .iter()
        .take(LISTED)
        .map(|(hash, c)| format!("{} {hash} {:.1}", names.get(*hash).map_or("?", String::as_str), c.ended_pass as f64 / frames))
        .collect();
    let tail = if ended == 0 {
        String::new()
    } else {
        format!("; render passes ended by a dispatch: {:.1} a frame, by {} programs: {}", ended as f64 / frames, enders.len(), ending.join("; "))
    };
    Some(format!(
        "{:.1} dispatch calls a frame over {} programs; the busiest: {}{tail}",
        total as f64 / frames,
        all.len(),
        listed.join("; ")
    ))
}

/// Logs the line for the `frames` frames since the last one and starts over.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let text = with(|s| {
        let text = line(&s.names, &s.counts, frames);
        s.counts.clear();
        text
    });
    if let Some(text) = text {
        tracing::info!("compute programs (PROGRAM_STATS): {text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_is_named_by_its_containers_bytes() {
        assert_eq!(name_in(b"\0\x01xxCS_VisHair\0more"), Some("CS_VisHair".into()));
        // The prefix alone, or with too little after it, is no name.
        assert_eq!(name_in(b"..CS_\0.."), None);
        assert_eq!(name_in(b"..CS_ab\0CS_Real_1\0"), Some("CS_Real_1".into()));
        assert_eq!(name_in(b"no name here"), None);
    }

    #[test]
    fn the_line_lists_the_busiest_programs_first() {
        let names = HashMap::from([("aa".to_owned(), "CS_Hair".to_owned())]);
        let counts = HashMap::from([
            ("aa".to_owned(), Counts { direct: 20, groups: 200, indirect: 0, ended_pass: 0 }),
            ("bb".to_owned(), Counts { direct: 0, groups: 0, indirect: 60, ended_pass: 4 }),
            ("cc".to_owned(), Counts { direct: 2, groups: 2, indirect: 0, ended_pass: 0 }),
        ]);
        let text = line(&names, &counts, 2.0).unwrap();
        assert_eq!(
            text,
            "41.0 dispatch calls a frame over 3 programs; the busiest: ? bb 30.00 indirect; \
             CS_Hair aa 10.00 direct (10 groups each); ? cc 1.00 direct (1 groups each); \
             render passes ended by a dispatch: 2.0 a frame, by 1 programs: ? bb 2.0"
        );
        assert_eq!(line(&names, &HashMap::new(), 2.0), None);
    }
}
