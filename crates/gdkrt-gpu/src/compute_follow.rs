//! mac: with `METAL_SERIAL_COMPUTE=pipeline` (docs/macos.md) the bridge lets
//! consecutive dispatches of one program overlap. That is the mode's whole gain (the
//! title's batches of one program per object: imposters, sprites, particles, skinning),
//! but it is wrong for a program whose dispatch reads what its own dispatch before wrote.
//!
//! The title's tensor programs are such: a small network run as hundreds of dispatches
//! through one buffer, a layer's output the next one's input, and the same operation
//! often twice in a row. They are known by name (`...Operation`, `...Technique`: Zero,
//! VecMatMul, Gather, Concat, Clamp, Formula, Place, SliceCopy and the like) and their
//! dispatches are marked, so the bridge orders each after the one before it.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

/// Whether the bridge runs in the mode that needs the marks; read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("METAL_SERIAL_COMPUTE").is_ok_and(|v| v.trim() == "pipeline"))
}

static CHAINED: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// Whether a program of this name chains its own dispatches.
fn chains(name: &str) -> bool {
    name.contains("Operation") || name.contains("Technique")
}

/// The title passed the compute shader container `container`, `hash` as logged.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    if stage != "compute" || !on() {
        return;
    }
    if crate::program_stats::name_in(container).is_some_and(|name| chains(&name)) {
        let mut chained = CHAINED.lock().unwrap_or_else(|e| e.into_inner());
        if chained.get_or_insert_with(HashSet::new).insert(hash.to_owned()) && chained.as_ref().is_some_and(|c| c.len() == 1) {
            tracing::info!("METAL_SERIAL_COMPUTE=pipeline: dispatches of the tensor programs (named ...Operation or ...Technique) stay in order");
        }
    }
}

/// Whether a dispatch of the program `hash` must run after the dispatch before it.
pub(crate) fn chained(hash: &str) -> bool {
    on() && CHAINED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|c| c.contains(hash))
}

#[cfg(test)]
mod tests {
    #[test]
    fn tensor_programs_chain_and_batches_do_not() {
        for name in ["CS_ZeroOperation_63bfc116_Wrapped", "CS_VecMatMulAlignedOperation_5ccdaacf_Wrapped", "CS_SliceCopyTechnique_1_Wrapped"] {
            assert!(super::chains(name), "{name}");
        }
        for name in ["CS_ComputeImposterTransform_15082ab2_Wrapped", "CS_UpdateParticles_cbe24474_Wrapped", "CS_PedStandardSkinning_8_15f19d85_Wrapped"] {
            assert!(!super::chains(name), "{name}");
        }
    }
}
