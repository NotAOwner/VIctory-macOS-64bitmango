//! mac, diagnostics only (`LIVE_SKIP=<file>`, off by default): compute programs
//! left out while the title runs, named in a file that is read again when it changes.
//!
//! The file holds program names or parts of names (`CS_ShadeAlpha`, `Alpha`) or shader
//! hashes as logged, separated by commas, spaces or lines; `#` starts a comment. A
//! dispatch (direct or indirect) of a program one of them names is not recorded, as if
//! the title had not asked for it. The file is looked at twice a second at most. Each
//! time it changes, a line says what is left out now, and the programs dispatched so far
//! are written beside it as `<file>.seen` (hash, name, dispatches), so that the names to
//! put in the file can be read from a running title.
//!
//! A name written with `~` before it leaves only the program's own dispatch out: gdkrt's
//! passes that follow that program (the ambient stand-in after the probes' resolve, the
//! clear of the alpha light) still run, to see what a program adds to a picture that a
//! stand-in then replaces.
//!
//! For finding which program a wrong picture comes from without a restart for each try:
//! a program left out leaves its outputs as they were, so the picture with it left out is
//! not a right one either.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime};

fn file() -> Option<&'static str> {
    static FILE: OnceLock<Option<String>> = OnceLock::new();
    FILE.get_or_init(|| {
        let file = std::env::var("LIVE_SKIP").ok().filter(|v| !v.trim().is_empty());
        if let Some(file) = &file {
            tracing::info!("LIVE_SKIP={file}: compute programs named in that file are left out (diagnostics)");
        }
        file
    })
    .as_deref()
}

pub(crate) fn on() -> bool {
    file().is_some()
}

#[derive(Default)]
struct State {
    /// Names by hash, and dispatches asked for so far.
    programs: HashMap<String, (String, u64)>,
    terms: Vec<String>,
    /// Whether each hash seen since the last read is left out.
    left_out: HashMap<String, u8>,
    looked: Option<Instant>,
    changed: Option<SystemTime>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The title passed the compute shader container `container`, `hash` as logged.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    if stage != "compute" || !on() {
        return;
    }
    let name = crate::program_stats::name_in(container).unwrap_or_else(|| "?".into());
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.get_or_insert_with(State::default).programs.insert(hash.to_owned(), (name, 0));
}

fn read(state: &mut State, file: &str) {
    let changed = std::fs::metadata(file).and_then(|m| m.modified()).ok();
    if changed == state.changed {
        return;
    }
    state.changed = changed;
    let text = std::fs::read_to_string(file).unwrap_or_default();
    state.terms = text
        .lines()
        .map(|l| l.split('#').next().unwrap_or_default())
        .flat_map(|l| l.split(|c: char| c == ',' || c.is_whitespace()))
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect();
    state.left_out.clear();
    let mut seen: Vec<_> = state.programs.iter().filter(|(_, (_, n))| *n != 0).collect();
    seen.sort_by(|a, b| a.1.0.cmp(&b.1.0));
    let list: String = seen.iter().map(|(hash, (name, n))| format!("{hash} {name} {n}\n")).collect();
    let _ = std::fs::write(format!("{file}.seen"), list);
    let named: Vec<&str> = seen
        .iter()
        .filter(|(hash, (name, _))| state.terms.iter().any(|t| name.contains(t.trim_start_matches('~')) || *hash == t.trim_start_matches('~')))
        .map(|(_, (name, _))| name.as_str())
        .collect();
    tracing::info!("LIVE_SKIP: now left out: {:?} (of the programs dispatched so far: {named:?})", state.terms);
}

/// Whether a dispatch of the program `hash` is left out now, stand-ins and all. Counts the
/// dispatch.
pub(crate) fn left_out(hash: &str) -> bool {
    how(hash) == 1
}

/// Whether only the dispatch itself of the program `hash` is left out now (a name written
/// with `~` before it): gdkrt's own passes that follow the program still run.
pub(crate) fn quiet(hash: &str) -> bool {
    file().is_some() && how_now(hash, false) == 2
}

fn how(hash: &str) -> u8 {
    how_now(hash, true)
}

/// 0: runs; 1: left out; 2: only its dispatch is left out.
fn how_now(hash: &str, count: bool) -> u8 {
    let Some(file) = file() else { return 0 };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    if state.looked.is_none_or(|t| t.elapsed().as_millis() >= 500) {
        state.looked = Some(Instant::now());
        read(state, file);
    }
    let name = match state.programs.get_mut(hash) {
        Some((name, n)) => {
            *n += u64::from(count);
            name.as_str()
        }
        None => "",
    };
    if let Some(&out) = state.left_out.get(hash) {
        return out;
    }
    let names = |t: &str| (!name.is_empty() && name.contains(t)) || hash == t;
    let out = state.terms.iter().fold(0, |out, t| match t.strip_prefix('~') {
        Some(t) if names(t) => out.max(2),
        None if names(t) => 1,
        _ => out,
    });
    state.left_out.insert(hash.to_owned(), out);
    out
}
