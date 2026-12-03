//! mac: `EXCEPTION_CENSUS=1` (off by default; a log, it changes
//! nothing else): the exceptions the process takes, by kind, by thread and
//! by the instruction that raised them.
//!
//! Under Wine on Rosetta an exception that reaches the vectored handlers
//! costs tens of microseconds, and the title's threads take thousands a
//! second: writes to pages the change tracking guards (`crate::watch`),
//! and the AMD-only instructions the loader's handler does the work of
//! (`monitorx`, `mwaitx`, `clzero`, `rdpru`, `clwb`, SSE4a's `extrq` and
//! `insertq`). The texture refresh line counts them for the whole process
//! in five kinds (`exceptions N: write faults ...`); the sampling profile
//! (`PROFILE`) cannot look at a thread that takes them, and counts
//! each one that is not a write fault twice (two handlers mark it). Neither
//! says which thread or which instruction.
//!
//! With the switch a vectored handler that only counts is put ahead of the
//! others (at the first frame summary, and again at each: a handler added
//! later, as the change tracking's is at its first guard, would otherwise
//! take the write faults before this one sees them). Every exception is
//! counted by kind, by thread and by the address of its instruction, in
//! fixed tables without a lock or an allocation, and passed on. With each
//! `metal frame summary`, one line: exceptions a second by kind; the
//! threads that took the most, each with where it started (a title thread
//! starts in the title's image, a Bink thread in the video DLL's),
//! its write faults and illegal instructions, and its CPU time so far
//! where Wine tells it; and the instructions that raised the most, as
//! `module+offset` with their first bytes (title images show as
//! `gdkrt-image-<hash>.dll`: the `title dll` and `image mapped` lines at
//! start-up name them).
//!
//! The instruction's bytes are read only where the CPU fetched them: at an
//! instruction it refused, and at one whose data access faulted (not at a
//! jump into memory that is not there).

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// Whether the census runs; read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("EXCEPTION_CENSUS");
        if on {
            tracing::info!(
                "EXCEPTION_CENSUS=1: exceptions are counted by kind, thread and instruction (exception census lines)"
            );
        }
        on
    })
}

/// The kinds told apart.
const N_KINDS: usize = 13;
const KINDS: [&str; N_KINDS] = [
    "write faults",
    "read faults",
    "other access violations",
    "monitorx",
    "mwaitx",
    "clzero",
    "rdpru",
    "clwb",
    "extrq/insertq",
    "other illegal instructions",
    "breakpoints",
    "C++ throws",
    "others",
];
const WRITE: usize = 0;
const READ: usize = 1;
const OTHER_ACCESS: usize = 2;
const MONITORX: usize = 3;
const MWAITX: usize = 4;
const CLZERO: usize = 5;
const RDPRU: usize = 6;
const CLWB: usize = 7;
const SSE4A: usize = 8;
const OTHER_ILLEGAL: usize = 9;
const BREAKPOINT_KIND: usize = 10;
const THROW: usize = 11;
const OTHER: usize = 12;

const ACCESS_VIOLATION: u32 = 0xC000_0005;
const ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
const PRIV_INSTRUCTION: u32 = 0xC000_0096;
const BREAKPOINT: u32 = 0x8000_0003;
/// MSVC's code for a C++ `throw`.
const CPP_EXCEPTION: u32 = 0xE06D_7363;

/// The kind of an exception: its code, for an access violation what the
/// access was (0 a read, 1 a write), and the bytes at its instruction
/// (empty where they were not read).
fn kind_of(code: u32, access: Option<usize>, bytes: &[u8]) -> usize {
    match code {
        ACCESS_VIOLATION => match access {
            Some(1) => WRITE,
            Some(0) => READ,
            _ => OTHER_ACCESS,
        },
        ILLEGAL_INSTRUCTION | PRIV_INSTRUCTION => instruction(bytes),
        BREAKPOINT => BREAKPOINT_KIND,
        CPP_EXCEPTION => THROW,
        _ => OTHER,
    }
}

/// Which of the instructions the loader's handler knows
/// (`gdkrt_loader::crash::emulate_amd_only`) starts `b`.
fn instruction(b: &[u8]) -> usize {
    let byte = |i: usize| b.get(i).copied().unwrap_or(0);
    match [byte(0), byte(1), byte(2)] {
        // The wait hints, also as the jump `PATCH_WAITS=1` makes of them.
        [0x0f, 0x01, 0xfa] | [0xeb, 0x01, 0xfa] => return MONITORX,
        [0x0f, 0x01, 0xfb] | [0xeb, 0x01, 0xfb] => return MWAITX,
        [0x0f, 0x01, 0xfc] => return CLZERO,
        [0x0f, 0x01, 0xfd] => return RDPRU,
        _ => {}
    }
    // A prefix, perhaps a REX, then a two-byte opcode and its ModRM.
    let at = if byte(1) & 0xf0 == 0x40 { 2 } else { 1 };
    if byte(at) != 0x0f {
        return OTHER_ILLEGAL;
    }
    let (prefix, modrm) = (byte(0), byte(at + 2));
    match byte(at + 1) {
        // `clwb m8`: 66 0f ae /6 with a memory operand.
        0xae if prefix == 0x66 && modrm >> 6 != 3 && (modrm >> 3) & 7 == 6 => CLWB,
        // `extrq` (66) and `insertq` (f2): 0f 78 and 0f 79, registers only.
        0x78 | 0x79 if matches!(prefix, 0x66 | 0xf2) && modrm >> 6 == 3 => SSE4A,
        _ => OTHER_ILLEGAL,
    }
}

/// Instructions and threads told apart (powers of two).
const SITES: usize = 1 << 11;
const THREADS: usize = 1 << 9;
/// Instructions and threads listed in a line.
const LISTED_SITES: usize = 12;
const LISTED_THREADS: usize = 16;

/// By instruction: its address with its kind plus one in the top byte (one
/// instruction may raise two kinds; 0 is an empty place), its first bytes
/// (low byte first; 0 where they were not read), and its exceptions since
/// the last line.
static SITE: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static SITE_CODE: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static SITE_N: [AtomicU32; SITES] = [const { AtomicU32::new(0) }; SITES];
/// By thread: its id (0 is an empty place), and since the last line its
/// write faults, its illegal instructions and its other exceptions.
static THREAD: [AtomicU64; THREADS] = [const { AtomicU64::new(0) }; THREADS];
static THREAD_N: [[AtomicU32; 3]; THREADS] =
    [const { [const { AtomicU32::new(0) }; 3] }; THREADS];
/// By kind, since the last line.
static KIND_N: [AtomicU64; N_KINDS] = [const { AtomicU64::new(0) }; N_KINDS];
/// Counts that found no place in [`SITE`] or [`THREAD`], since the last line.
static NO_ROOM: AtomicU64 = AtomicU64::new(0);

/// The low 56 bits of a [`SITE`] key: the address.
const ADDRESS: u64 = 0x00ff_ffff_ffff_ffff;

/// Finds or takes the place of `key` (never 0) in `keys` (a power of two
/// of them), among the 16 places from where its hash points; `None` when
/// other keys hold them all. No lock and no allocation: an exception
/// handler calls it.
fn slot(keys: &[AtomicU64], key: u64) -> Option<usize> {
    let mask = keys.len() - 1;
    let mut i = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & mask;
    for _ in 0..16 {
        let held = keys[i].load(Relaxed);
        if held == key {
            return Some(i);
        }
        if held == 0 {
            match keys[i].compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => return Some(i),
                Err(now) if now == key => return Some(i),
                Err(_) => {}
            }
        }
        i = (i + 1) & mask;
    }
    None
}

/// Counts one exception of `kind` that thread `thread` took at the
/// instruction at `at`, whose first bytes are `code` (0: not read). For an
/// exception handler: no lock, no allocation.
fn count(kind: usize, thread: u32, at: u64, code: u64) {
    KIND_N[kind].fetch_add(1, Relaxed);
    let class = match kind {
        WRITE => 0,
        MONITORX..=OTHER_ILLEGAL => 1,
        _ => 2,
    };
    match slot(&THREAD, u64::from(thread).max(1)) {
        Some(i) => {
            THREAD_N[i][class].fetch_add(1, Relaxed);
        }
        None => {
            NO_ROOM.fetch_add(1, Relaxed);
        }
    }
    match slot(&SITE, (at & ADDRESS) | ((kind as u64 + 1) << 56)) {
        Some(i) => {
            SITE_N[i].fetch_add(1, Relaxed);
            if code != 0 {
                SITE_CODE[i].store(code, Relaxed);
            }
        }
        None => {
            NO_ROOM.fetch_add(1, Relaxed);
        }
    }
}

/// The bytes of `code`, low byte first, as hex; `-` for none.
fn hex(code: u64) -> String {
    if code == 0 {
        return "-".into();
    }
    let bytes: Vec<String> = code.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect();
    bytes.join(" ")
}

/// Up to eight bytes at `at`, low byte first, none past the end of its
/// page: the next page may not be mapped.
///
/// # Safety
/// `at`'s page is readable.
#[cfg(windows)]
unsafe fn code_at(at: usize) -> u64 {
    let n = (0x1000 - (at & 0xfff)).min(8);
    let mut bytes = [0u8; 8];
    // SAFETY: `n` bytes from `at` stay inside its page, which the caller
    // says is readable.
    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, bytes.as_mut_ptr(), n) };
    u64::from_le_bytes(bytes)
}

/// Counts the exception and passes it on.
#[cfg(windows)]
unsafe extern "system" fn on_exception(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    let code = r.ExceptionCode as u32;
    let at = r.ExceptionAddress as usize;
    let access = (code == ACCESS_VIOLATION && r.NumberParameters >= 2)
        .then(|| (r.ExceptionInformation[0], r.ExceptionInformation[1]));
    // Whether the CPU fetched the instruction at `at`: it refused it, or its
    // data access faulted (a fault at the instruction's own bytes is a jump
    // into memory that is not there).
    let fetched = match (code, access) {
        (ILLEGAL_INSTRUCTION | PRIV_INSTRUCTION, _) => true,
        (ACCESS_VIOLATION, Some((0 | 1, target))) => {
            !(at..at.saturating_add(16)).contains(&target)
        }
        _ => false,
    };
    // SAFETY: the thread just ran the instruction at `at`: its page is readable.
    let bytes = if fetched && at != 0 { unsafe { code_at(at) } } else { 0 };
    let kind = kind_of(code, access.map(|a| a.0), &bytes.to_le_bytes());
    // SAFETY: a plain query (it reads the thread's own block).
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    count(kind, thread, at as u64, bytes);
    // EXCEPTION_CONTINUE_SEARCH: the next handler decides.
    0
}

/// Puts the handler ahead of every other vectored handler (again).
#[cfg(windows)]
fn put_first() {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, RemoveVectoredExceptionHandler,
    };
    static HANDLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    // SAFETY: registers a handler that only counts in our own tables, and
    // takes away the registration made here before (an exception that
    // comes between the two calls is counted twice).
    unsafe {
        let new = AddVectoredExceptionHandler(1, Some(on_exception));
        let old = HANDLE.swap(new as usize, Relaxed);
        if old != 0 {
            RemoveVectoredExceptionHandler(old as *const std::ffi::c_void);
        }
    }
}

/// `address` as `module+offset`, or as it is outside every module.
#[cfg(windows)]
fn locate(address: usize) -> String {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 || module.is_null() {
        return format!("{address:#x}");
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is a loaded module; the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..(len as usize).min(path.len())]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    format!("{name}+{:#x}", address.wrapping_sub(module as usize))
}

/// Where thread `id` started, and its kernel and user CPU time so far in
/// seconds (0 where the system does not tell).
#[cfg(windows)]
fn thread_facts(id: u32) -> (String, f64, f64) {
    use windows_sys::Wdk::System::Threading::{
        NtQueryInformationThread, ThreadQuerySetWin32StartAddress,
    };
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME};
    use windows_sys::Win32::System::Threading::{
        GetThreadTimes, OpenThread, THREAD_QUERY_INFORMATION,
    };
    // SAFETY: opens a thread of this process, for queries.
    let handle = unsafe { OpenThread(THREAD_QUERY_INFORMATION, 0, id) };
    if handle.is_null() {
        return ("(ended)".into(), 0.0, 0.0);
    }
    let mut start = 0usize;
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut made, mut ended, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: both calls write records of the system's layout and size; the
    // handle is ours to close.
    unsafe {
        NtQueryInformationThread(
            handle,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        );
        GetThreadTimes(handle, &mut made, &mut ended, &mut kernel, &mut user);
        CloseHandle(handle);
    }
    // A FILETIME counts 100 ns.
    let seconds = |t: FILETIME| {
        ((u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)) as f64 / 1e7
    };
    (locate(start), seconds(kernel), seconds(user))
}

/// The line, with each frame summary (`seconds` since the one before);
/// nothing without the switch. The first call only starts the count.
#[cfg(windows)]
pub(crate) fn log(seconds: f64) {
    if !on() {
        return;
    }
    static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    put_first();
    if !STARTED.swap(true, Relaxed) {
        return;
    }
    let s = seconds.max(0.001);
    let counts: [u64; N_KINDS] = std::array::from_fn(|i| KIND_N[i].swap(0, Relaxed));
    let total: u64 = counts.iter().sum();
    let kinds: Vec<String> = KINDS
        .iter()
        .zip(counts)
        .filter(|&(_, n)| n > 0)
        .map(|(name, n)| format!("{name} {:.0}", n as f64 / s))
        .collect();
    let mut threads: Vec<(u32, [u32; 3])> = THREAD
        .iter()
        .zip(&THREAD_N)
        .filter_map(|(id, n)| {
            let n = [n[0].swap(0, Relaxed), n[1].swap(0, Relaxed), n[2].swap(0, Relaxed)];
            (n != [0; 3]).then(|| (id.load(Relaxed) as u32, n))
        })
        .collect();
    let all = |n: [u32; 3]| u64::from(n[0]) + u64::from(n[1]) + u64::from(n[2]);
    threads.sort_by_key(|&(_, n)| std::cmp::Reverse(all(n)));
    let by_thread: Vec<String> = threads
        .iter()
        .take(LISTED_THREADS)
        .map(|&(id, n)| {
            let (start, kernel, user) = thread_facts(id);
            format!(
                "{id} {start}: {:.0} ({:.0} write faults, {:.0} illegal instructions; cpu {kernel:.1} + {user:.1} s)",
                all(n) as f64 / s,
                f64::from(n[0]) / s,
                f64::from(n[1]) / s
            )
        })
        .collect();
    let mut sites: Vec<(u64, u32, u64)> = SITE
        .iter()
        .zip(&SITE_N)
        .zip(&SITE_CODE)
        .filter_map(|((key, n), code)| {
            let n = n.swap(0, Relaxed);
            (n > 0).then(|| (key.load(Relaxed), n, code.load(Relaxed)))
        })
        .collect();
    sites.sort_by_key(|&(_, n, _)| std::cmp::Reverse(n));
    let by_site: Vec<String> = sites
        .iter()
        .take(LISTED_SITES)
        .map(|&(key, n, code)| {
            let kind = ((key >> 56) as usize).saturating_sub(1).min(N_KINDS - 1);
            format!(
                "{} [{}] {} {:.0}",
                locate((key & ADDRESS) as usize),
                hex(code),
                KINDS[kind],
                f64::from(n) / s
            )
        })
        .collect();
    tracing::info!(
        "exception census (EXCEPTION_CENSUS): {:.0} a second over {s:.1} s: {}; by thread (id, where it \
         started: a second, of them write faults and illegal instructions; its CPU time so far, kernel + user): \
         {}; by instruction (its first bytes, kind, a second): {}; {} more threads, {} more instructions, {} \
         counts the tables had no room for",
        total as f64 / s,
        kinds.join(", "),
        by_thread.join("; "),
        by_site.join("; "),
        threads.len().saturating_sub(LISTED_THREADS),
        sites.len().saturating_sub(LISTED_SITES),
        NO_ROOM.swap(0, Relaxed)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_emulated_instructions_are_told_apart() {
        assert_eq!(instruction(&[0x0f, 0x01, 0xfa]), MONITORX);
        assert_eq!(instruction(&[0x0f, 0x01, 0xfb, 0x90]), MWAITX);
        assert_eq!(instruction(&[0xeb, 0x01, 0xfb]), MWAITX, "the jump that replaced one");
        assert_eq!(instruction(&[0x0f, 0x01, 0xfc]), CLZERO);
        assert_eq!(instruction(&[0x0f, 0x01, 0xfd]), RDPRU);
        // clwb [rax]; clwb [r9].
        assert_eq!(instruction(&[0x66, 0x0f, 0xae, 0x30]), CLWB);
        assert_eq!(instruction(&[0x66, 0x41, 0x0f, 0xae, 0x31]), CLWB);
        // insertq xmm0, xmm1, 8, 0; extrq xmm0, 8, 0.
        assert_eq!(instruction(&[0xf2, 0x0f, 0x78, 0xc1, 8, 0]), SSE4A);
        assert_eq!(instruction(&[0x66, 0x0f, 0x78, 0xc0, 8, 0]), SSE4A);
        // ud2, and nothing read.
        assert_eq!(instruction(&[0x0f, 0x0b]), OTHER_ILLEGAL);
        assert_eq!(instruction(&[]), OTHER_ILLEGAL);
    }

    #[test]
    fn exceptions_are_sorted_into_kinds() {
        assert_eq!(kind_of(ACCESS_VIOLATION, Some(1), &[]), WRITE);
        assert_eq!(kind_of(ACCESS_VIOLATION, Some(0), &[]), READ);
        assert_eq!(kind_of(ACCESS_VIOLATION, Some(8), &[]), OTHER_ACCESS);
        assert_eq!(kind_of(ACCESS_VIOLATION, None, &[]), OTHER_ACCESS);
        assert_eq!(kind_of(ILLEGAL_INSTRUCTION, None, &[0x0f, 0x01, 0xfc]), CLZERO);
        assert_eq!(kind_of(BREAKPOINT, None, &[]), BREAKPOINT_KIND);
        assert_eq!(kind_of(CPP_EXCEPTION, None, &[]), THROW);
        assert_eq!(kind_of(0xC000_0094, None, &[]), OTHER);
        assert_eq!(KINDS[SSE4A], "extrq/insertq");
        assert_eq!(KINDS[OTHER], "others");
    }

    #[test]
    fn a_key_keeps_its_place_and_a_full_table_says_so() {
        let keys = [const { AtomicU64::new(0) }; 16];
        let a = slot(&keys, 7).expect("room");
        assert_eq!(slot(&keys, 7), Some(a));
        let b = slot(&keys, 9).expect("room");
        assert_ne!(a, b);
        for key in 100..114 {
            assert!(slot(&keys, key).is_some());
        }
        assert_eq!(slot(&keys, 500), None, "sixteen keys hold sixteen places");
        assert_eq!(slot(&keys, 9), Some(b));
        assert_eq!(hex(0), "-");
        assert_eq!(hex(0x00fb_010f), "0f 01 fb 00 00 00 00 00");
    }
}
