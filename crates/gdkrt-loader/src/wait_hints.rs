//! The title's AMD-only wait hints, `monitorx` and `mwaitx`, replaced in its
//! code where they first fault (`PATCH_WAITS=1`; off unless set).
//! From 64bitMango 52dfc9b8 (the wait-hint part of its `amd_only.rs`; the
//! `clzero` loops of that commit have their own translation here,
//! `crate::clzero`, and the `clwb` loops `crash::nop_clwb_loops`).
//!
//! Console CPUs are Zen 2 and titles wait in spin loops with these two
//! instructions. Neither exists on Intel CPUs or under Rosetta, so each one
//! raises an illegal-instruction exception that `crash::emulate_amd_only`
//! steps over: `monitorx` does nothing, `mwaitx` yields. An exception that
//! reaches a vectored handler under Wine and Rosetta costs tens of
//! microseconds, and a spin loop raises two a pass.
//!
//! With the switch, the handler also replaces the instruction it has just
//! stepped over by a jump over itself: `0f 01 fa` becomes `eb 01 fa` (and
//! `fb` likewise), three bytes that do nothing. Found by the exception and
//! not by their three bytes, which other instructions' operands hold too.
//!
//! What the handler does for these two is nothing to registers, flags or
//! memory, and neither does the jump. The difference is in time: no
//! exception, and for `mwaitx` no yield to another ready thread, so a loop
//! waiting with it turns faster and its thread stays on its core. That is
//! why this is off until it is measured in the game.
//!
//! Safe with other threads running the same bytes: one byte changes, in one
//! store, so a thread fetches either the old instruction (it faults and is
//! emulated, as ever) or the jump, never a mix, and no thread can be inside
//! the instruction. A thread whose exception was raised by the old bytes
//! and handled after the change is known by the new bytes at its
//! instruction pointer ([`decode`]) and stepped over as before.
//!
//! mac differences from the source: off by default (there: on unless `=0`);
//! the handler takes no lock (a second thread that finds another one
//! changing code leaves its instruction for its next exception, and the
//! title's images are those the handler already knows without a lock,
//! `crash::in_noted_image`); the first replacement is logged.

// (Used on Windows; its tests of what it knows run anywhere.)
#![cfg_attr(not(windows), allow(dead_code))]

/// The switch.
pub const SWITCH: &str = "PATCH_WAITS";

/// Whether [`SWITCH`]'s value asks for the replacement: `1` only.
pub fn wanted(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// What three bytes at a faulting instruction pointer are to this module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// `monitorx` (`0f 01 fa`).
    Monitorx,
    /// `mwaitx` (`0f 01 fb`).
    Mwaitx,
    /// One of the two, replaced by another thread after this thread's
    /// exception was raised (a jump raises none): `mwaitx` or not.
    Replaced { mwaitx: bool },
}

impl Wait {
    /// Whether it is `mwaitx`, which the handler emulates as a yield
    /// (replaced or not: the thread's exception was raised by `mwaitx`).
    pub(crate) fn yields(self) -> bool {
        matches!(self, Wait::Mwaitx | Wait::Replaced { mwaitx: true })
    }

    /// Whether it is the jump that replaced one of the two.
    pub(crate) fn replaced(self) -> bool {
        matches!(self, Wait::Replaced { .. })
    }
}

/// The first two bytes of what replaces a wait instruction: `jmp` over one
/// byte, which with the instruction's last byte left behind it is three
/// bytes that do nothing.
pub(crate) const JUMP_OVER: [u8; 2] = [0xeb, 0x01];

/// The wait instruction, or the jump that replaced one, that `bytes` are.
pub(crate) fn decode(bytes: [u8; 3]) -> Option<Wait> {
    match bytes {
        [0x0f, 0x01, 0xfa] => Some(Wait::Monitorx),
        [0x0f, 0x01, 0xfb] => Some(Wait::Mwaitx),
        [0xeb, 0x01, last @ (0xfa | 0xfb)] => Some(Wait::Replaced {
            mwaitx: last == 0xfb,
        }),
        _ => None,
    }
}

/// What the replacement makes of a wait instruction's bytes: its first byte
/// alone changes (the second is the same in both).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn jump_for(bytes: [u8; 3]) -> [u8; 3] {
    [JUMP_OVER[0], bytes[1], bytes[2]]
}

#[cfg(windows)]
pub use on_windows::*;

#[cfg(windows)]
mod on_windows {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// Whether the replacement is on ([`turn_on`]).
    static ON: AtomicBool = AtomicBool::new(false);

    /// Exceptions the handler stepped over: `monitorx`, `mwaitx`, and jumps
    /// that had replaced one of them meanwhile.
    static EMULATED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    /// Wait instructions replaced so far.
    static REPLACED: AtomicU64 = AtomicU64::new(0);

    /// Held by the one thread that changes code: a second one would take
    /// the first one's loosened protection for the page's own. Tried, never
    /// waited for: this is an exception handler.
    static PATCHING: AtomicBool = AtomicBool::new(false);

    /// Turns the replacement on if `value` ([`SWITCH`]'s) asks for it, and
    /// says so. Before any title thread runs.
    pub fn at_start(value: Option<&str>) -> Option<&'static str> {
        if !wanted(value) {
            return None;
        }
        turn_on();
        Some(
            "monitorx and mwaitx replaced by a jump over themselves at their first exception (PATCH_WAITS=1)",
        )
    }

    pub(crate) fn turn_on() {
        ON.store(true, Relaxed);
    }

    /// Whether wait instructions are replaced at their first exception.
    pub(crate) fn on() -> bool {
        ON.load(Relaxed)
    }

    /// The exceptions stepped over so far (`monitorx`, `mwaitx`, jumps that
    /// had replaced one meanwhile) and the instructions replaced.
    pub fn counts() -> [u64; 4] {
        [
            EMULATED[0].load(Relaxed),
            EMULATED[1].load(Relaxed),
            EMULATED[2].load(Relaxed),
            REPLACED.load(Relaxed),
        ]
    }

    /// The handler stepped over `wait` at `at`, where it has just raised an
    /// illegal-instruction exception: counted, and with the switch replaced
    /// so that it raises none the next time.
    ///
    /// # Safety
    /// `at` is where the exception was raised and its three bytes were read
    /// as `wait`.
    pub(crate) unsafe fn stepped_over(wait: Wait, at: usize) {
        let kind = match wait {
            Wait::Monitorx => 0,
            Wait::Mwaitx => 1,
            Wait::Replaced { .. } => 2,
        };
        EMULATED[kind].fetch_add(1, Relaxed);
        if !wait.replaced() && on() {
            // SAFETY: the caller's.
            unsafe { replace(at) };
        }
    }

    /// Replaces the `monitorx` or `mwaitx` at `at` by a jump over itself:
    /// whether this call did. Only in a title's own code: never the host's,
    /// or memory that merely holds the bytes.
    ///
    /// # Safety
    /// `at` is where an illegal-instruction exception was just raised, and
    /// its three bytes were read as one of the two instructions.
    pub(crate) unsafe fn replace(at: usize) -> bool {
        if !crate::crash::in_noted_image(at, 3) {
            return false;
        }
        if PATCHING
            .compare_exchange(false, true, SeqCst, Relaxed)
            .is_err()
        {
            // Another thread is changing code: this one's instruction waits
            // for its next exception.
            return false;
        }
        let mut old = 0;
        // SAFETY: mapped code (it just ran), writable for the one store and
        // put back; the store is of one byte, whole to every other thread.
        let done = unsafe {
            if VirtualProtect(at as *const _, 1, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                PATCHING.store(false, SeqCst);
                return false;
            }
            let done = AtomicU8::from_ptr(at as *mut u8)
                .compare_exchange(0x0f, JUMP_OVER[0], SeqCst, SeqCst)
                .is_ok();
            VirtualProtect(at as *const _, 1, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, 3);
            done
        };
        PATCHING.store(false, SeqCst);
        if done && REPLACED.fetch_add(1, Relaxed) == 0 {
            tracing::info!(
                at = format_args!("{at:#x}"),
                "the title's first wait hint (monitorx or mwaitx) replaced by a jump over itself (PATCH_WAITS=1)"
            );
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_turns_it_on() {
        assert!(!wanted(None));
        assert!(!wanted(Some("")));
        assert!(!wanted(Some("0")));
        assert!(!wanted(Some("all")));
        assert!(wanted(Some("1")));
        assert!(wanted(Some(" 1 ")));
    }

    #[test]
    fn the_two_wait_hints_and_their_replacements_are_known() {
        assert_eq!(decode([0x0f, 0x01, 0xfa]), Some(Wait::Monitorx));
        assert_eq!(decode([0x0f, 0x01, 0xfb]), Some(Wait::Mwaitx));
        assert_eq!(
            decode([0xeb, 0x01, 0xfa]),
            Some(Wait::Replaced { mwaitx: false })
        );
        assert_eq!(
            decode([0xeb, 0x01, 0xfb]),
            Some(Wait::Replaced { mwaitx: true })
        );
        // `mwaitx` yields, also once replaced; only the jumps are replaced ones.
        let yields = [Wait::Mwaitx, Wait::Replaced { mwaitx: true }];
        let replaced = [
            Wait::Replaced { mwaitx: false },
            Wait::Replaced { mwaitx: true },
        ];
        for wait in [Wait::Monitorx, Wait::Mwaitx, replaced[0], replaced[1]] {
            assert_eq!(wait.yields(), yields.contains(&wait), "{wait:?}");
            assert_eq!(wait.replaced(), replaced.contains(&wait), "{wait:?}");
        }
        // clzero and rdpru, the handler's other `0f 01` instructions, and
        // jumps that are not ours.
        assert_eq!(decode([0x0f, 0x01, 0xfc]), None);
        assert_eq!(decode([0x0f, 0x01, 0xfd]), None);
        assert_eq!(decode([0xeb, 0x01, 0xfc]), None);
        assert_eq!(decode([0xeb, 0x02, 0xfa]), None);
    }

    /// The replacement changes the first byte alone, and what it leaves is
    /// known as a replaced wait of the same kind: a jump over one byte,
    /// three bytes in all, as long as the instruction it replaces.
    #[test]
    fn a_replaced_wait_is_a_jump_over_its_last_byte() {
        for (bytes, mwaitx) in [([0x0f, 0x01, 0xfa], false), ([0x0f, 0x01, 0xfb], true)] {
            let now = jump_for(bytes);
            assert_eq!(now[..2], JUMP_OVER);
            assert_eq!(now[1..], bytes[1..], "one byte changes");
            assert_eq!(decode(now), Some(Wait::Replaced { mwaitx }));
            // `jmp rel8` is two bytes; its offset lands behind the third.
            assert_eq!(2 + usize::from(now[1]), bytes.len());
        }
    }
}
