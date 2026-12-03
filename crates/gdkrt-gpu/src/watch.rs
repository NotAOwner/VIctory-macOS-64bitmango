//! Which title memory changed since a host copy took it (decision 0007,
//! "Copies of title memory" and "Change tracking"). Each host copy of title
//! memory (`crate::shadow`) and each texture's staging (`crate::texture`)
//! tracks its memory ([`Tracked`]): the 64 KiB pages it has not taken since
//! they last changed. Taking pages makes their blocks read-only (guards);
//! the first write to a guarded block faults into our vectored handler,
//! which gives write access back and marks the block changed in every copy
//! holding it. Writers that do not fault say so: our own and the kernel's
//! writes into title memory ([`writing`], before they write), and the
//! runtime mapping or unmapping memory ([`title_memory_remapped`]). So
//! bringing a copy up to date costs what changed since, not how much memory
//! it covers: no system call for memory nobody wrote.
//!
//! Only the runtime's GPU memory is tracked: its write-watched pools, its
//! physical-page views and their placeholders. Other memory a copy takes
//! (the C heap, where the kernel writes system call results into buffers a
//! guard would make fail) is copied whole every time.
//!
//! Blocks that cannot be made read-only (placeholders, nothing mapped)
//! read as zeros and count as taken: only a mapping changes them, which the
//! runtime reports.
//!
//! Physical pages may be mapped at several addresses (the title fills
//! pages through a pool view and maps them into its heaps), so a write at
//! one is a change at all of them: the runtime says where else memory is
//! mapped whenever it maps it ([`title_memory_aliased`]); taking a page
//! guards every address showing it, and a write at any of them marks the
//! trackers at all. (Asking the runtime at each take instead waited for
//! its lock, which the title's page mappings hold: 4 s per world frame.)
//! DirectStorage writing pages through views of the runtime's own reports
//! the addresses showing them as written.
//!
//! shortcut: a system call writing into a guarded block fails; the known
//! ones (file reads, DirectStorage) open their blocks first. Memory freed
//! and allocated again while a tracker holds it is not seen.
//!
//! Under Rosetta (Wine on macOS) memory is tracked only when asked for, with
//! the stores Rosetta cannot resume rewritten at load time: see
//! [`fault_tracking`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

/// Whether title writes may fault into a tracker: the guards here and the
/// write watch of the runtime's pools (`gdkrt_hle`'s `XMemVirtualAlloc`,
/// which Wine emulates with page protection). Every store that hits a
/// tracked page must be resumed after the fault. Rosetta cannot resume
/// some: it prints `unexpectedly need to EmulateForward on a synchronous
/// exception` and the process hangs (gdkrt-macOS issue #1). On macOS 27
/// those are AVX masked stores that start in writable memory and end in a
/// protected page, and `vcvtps2ph` stores anywhere in one; the loader
/// rewrites both as plain stores whenever tracking runs under Rosetta
/// ([`stores_need_patching`]). Earlier Rosetta also stops on a plain 32-byte
/// `vmovups` across pages (macOS 26.6, #1), and #144 hung on an M1 with
/// both switches on, so under Rosetta tracking stays off unless
/// `FAULT_TRACKING=1` asks for it. Without tracking, copies take
/// their memory whole every time, as they do for memory that is not the
/// runtime's (tens of GB per world frame, #50). `0` turns tracking off
/// anywhere. Tests keep it on: their stores do not cross pages.
pub fn fault_tracking() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        decide(
            std::env::var("FAULT_TRACKING").ok().as_deref(),
            cfg!(test) || !rosetta(),
        )
    });
    *ON
}

/// Whether tracking runs under Rosetta, so the stores Rosetta cannot resume
/// after a fault must be rewritten at load time (`gdkrt_loader::masked`).
pub fn stores_need_patching() -> bool {
    fault_tracking() && rosetta()
}

/// `fault_tracking` from the variable's value and the default.
fn decide(var: Option<&str>, default: bool) -> bool {
    match var {
        Some("1") => true,
        Some("0") => false,
        _ => default,
    }
}

/// Whether x86-64 code here runs under Rosetta: Wine on macOS, whose
/// x86-64 Wine only runs that way on the Apple silicon Macs D3DMetal needs.
pub fn rosetta() -> bool {
    use std::ffi::{CStr, c_char};
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type HostVersion = unsafe extern "C" fn(*mut *const c_char, *mut *const c_char);
    // SAFETY: ntdll is always loaded and both names end with a NUL. Wine's
    // `wine_get_host_version` (cdecl, two out pointers) sets them to static
    // strings: the host's `uname` system name and release.
    unsafe {
        let Some(f) = GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_host_version".as_ptr().cast(),
        ) else {
            return false;
        };
        let f: HostVersion = std::mem::transmute(f);
        let (mut sysname, mut release) = (std::ptr::null(), std::ptr::null());
        f(&mut sysname, &mut release);
        !sysname.is_null() && CStr::from_ptr(sysname) == c"Darwin"
    }
}

/// The unit tracked and copied: 64 KiB, the console's page. Finer units
/// made the checks of the world's big buffers cost more than the copies
/// they saved.
pub(crate) const PAGE: usize = 64 << 10;

/// The pages a tracker has not taken since they changed, what it saves of
/// pages it armed, its bit in [`DIRTY`] (none: always taken as dirty),
/// whether it is a host buffer copy's (the only trackers [`retake`] marks),
/// and (mac, `HOT_OPEN`) how many of its takes in a row found each
/// page changed, with the frame of the last of them (from macbox 60c3ac4c:
/// takes made together count frames in a row, [`Tracked::streak_recent_at`]);
/// and (mac, `NMT_PAGES`) what kind of tracker it is.
struct Changed(
    Mutex<BTreeSet<usize>>,
    Mutex<Saved>,
    Option<u32>,
    bool,
    Mutex<BTreeMap<usize, (u64, u32)>>,
    crate::nmt_pages::Kind,
);

/// A bit per tracker, set while it holds changed pages: set and cleared
/// under the tracker's lock, read without one ([`Tracked::clean`]). Dense,
/// so that a submission asking about every copy its heaps reach (~14,000)
/// reads a few KB instead of a cache line per copy.
static DIRTY: [AtomicU64; DIRTY_WORDS] = [const { AtomicU64::new(0) }; DIRTY_WORDS];
const DIRTY_WORDS: usize = 1 << 14;

/// Bits of [`DIRTY`] given back, and the first never handed out.
static FREE_BITS: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));

fn dirty_bit() -> Option<u32> {
    let mut free = FREE_BITS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bit) = free.0.pop() {
        return Some(bit);
    }
    let bit = free.1;
    (bit < (DIRTY_WORDS * 64) as u32).then(|| {
        free.1 += 1;
        bit
    })
}

fn set_dirty(bit: Option<u32>, dirty: bool) {
    if let Some(bit) = bit {
        let (word, mask) = (&DIRTY[bit as usize / 64], 1u64 << (bit % 64));
        if dirty {
            word.fetch_or(mask, Ordering::Release);
        } else {
            word.fetch_and(!mask, Ordering::Release);
        }
    }
}

/// Whether the tracker with bit `bit` holds no changed page (see
/// [`Tracked::clean`]).
pub(crate) fn clean_bit(bit: Option<u32>) -> bool {
    bit.is_some_and(|bit| DIRTY[bit as usize / 64].load(Ordering::Acquire) & 1 << (bit % 64) == 0)
}

impl Drop for Changed {
    fn drop(&mut self) {
        if let Some(bit) = self.2 {
            set_dirty(Some(bit), false);
            FREE_BITS.lock().unwrap_or_else(|e| e.into_inner()).0.push(bit);
        }
    }
}

/// Pages (page numbers) whose bytes a tracker keeps when they are first
/// written after it took them, and those bytes: while shaders may be
/// writing its copy of them, what it held before (`crate::shadow`'s
/// copy-back of marked pages), with what the copy took of the page since
/// laid over them ([`Tracked::refreshed`]).
#[derive(Default)]
struct Saved {
    /// The armed pages as runs `[first, last)`, sorted, apart and not
    /// touching (runs armed that meet merge): a root view declares its
    /// copy from its address to the end, the world's 174 MB heap many
    /// times a submission, and a set entry per page cost 30 microseconds a
    /// declaration; descriptor tables arm many sub-ranges end to end, and
    /// the write handler checks a page under the guards' lock.
    armed: Vec<(usize, usize)>,
    /// Pages of those runs that are not armed any more.
    unarmed: BTreeSet<usize>,
    bytes: std::collections::HashMap<usize, Box<[u8]>>,
}

impl Saved {
    /// Whether page `page` is armed.
    fn armed(&self, page: usize) -> bool {
        // The first run ending after `page` is the only one that can hold it.
        let i = self.armed.partition_point(|&(_, last)| last <= page);
        self.armed.get(i).is_some_and(|&(first, _)| first <= page) && !self.unarmed.contains(&page)
    }

    /// Arms pages `[first, last)`.
    fn arm(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        if !self.unarmed.is_empty() {
            let pages: Vec<usize> = self.unarmed.range(first..last).copied().collect();
            for page in pages {
                self.unarmed.remove(&page);
            }
        }
        // Runs `[lo, hi)` overlap or touch the new one: it replaces them.
        let lo = self.armed.partition_point(|&(_, b)| b < first);
        let hi = self.armed.partition_point(|&(a, _)| a <= last);
        if lo + 1 == hi && self.armed[lo].0 <= first && last <= self.armed[lo].1 {
            return;
        }
        let run = if lo < hi {
            (self.armed[lo].0.min(first), self.armed[hi - 1].1.max(last))
        } else {
            (first, last)
        };
        self.armed.splice(lo..hi, [run]);
    }
}

impl Changed {
    /// Page `page` was taken: what it saved of it is stale.
    fn taken(&self, page: usize) {
        self.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page);
    }

    /// Page `page` is about to change for the first time since it was
    /// taken: its bytes now, if armed for it.
    fn save(&self, page: usize) {
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if !saved.armed(page) || saved.bytes.contains_key(&page) {
            return;
        }
        let mut bytes = vec![0u8; PAGE].into_boxed_slice();
        if crate::host::read_into((page * PAGE) as *const u8, &mut bytes) {
            saved.bytes.insert(page, bytes);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SavedPages, 1);
        }
    }
}

/// Byte runs `[start, end)` in order.
pub(crate) type Runs = Vec<(usize, usize)>;

/// Title memory a host copy or texture staging takes: bytes `[start, end)`.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    changed: Arc<Changed>,
    /// Parts of the range on pages that are not the runtime's memory (in
    /// order): not tracked, copied whole at each use ([`Tracked::untracked`]).
    untracked: Vec<(usize, usize)>,
}

struct Guards {
    /// Blocks (pages) we made read-only.
    protected: BTreeSet<usize>,
    /// The trackers holding each page.
    holders: BTreeMap<usize, Vec<Arc<Changed>>>,
    /// Pages `[first, last)` of writes the guards do not see that are under
    /// way ([`Writing`]): not guarded until they end, or the write fails.
    busy: Vec<(usize, usize)>,
    /// Pages showing the same physical pages elsewhere, both ways, as the
    /// runtime told when it mapped them: a write at one marks the others,
    /// with no question to the runtime (whose lock its page mappings hold
    /// for long).
    alias_of: BTreeMap<usize, Vec<usize>>,
    /// From 64bitMango 131721b7 (`VETTED_PAGES=1`): pages found to be
    /// the runtime's GPU memory when they were last guarded, with the page
    /// their region was known to end before: guarded again after a write
    /// opened them, they are not asked about again. Forgotten when the
    /// runtime maps or unmaps them and when no tracker holds them any more.
    vetted: BTreeMap<usize, usize>,
    /// mac (`HOT_OPEN`): pages left unguarded because the title
    /// writes them at every take, with the takes since; every tracker
    /// holding one keeps it changed, so it is copied at each take. From
    /// macbox 60c3ac4c: the count is atomic, so that a take under the lock's
    /// shared side counts it too.
    open: BTreeMap<usize, AtomicU32>,
    /// Tracked pages written this frame and the frame before (diagnostics).
    #[cfg(feature = "diagnostics")]
    written: BTreeSet<usize>,
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet<usize>,
}

/// From notmytempo gdkrt-recording-and-guards.patch: a reader-writer
/// lock, taken shared by lookups that change nothing where
/// `NMT_COPIES` asks for it ([`guards_read`]); everything else, and
/// everything without the switch, takes it for writing ([`guards`]).
static GUARDS: std::sync::RwLock<Guards> = std::sync::RwLock::new(Guards {
    protected: BTreeSet::new(),
    holders: BTreeMap::new(),
    busy: Vec::new(),
    alias_of: BTreeMap::new(),
    vetted: BTreeMap::new(),
    open: BTreeMap::new(),
    #[cfg(feature = "diagnostics")]
    written: BTreeSet::new(),
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet::new(),
});

/// mac: since the last frame line, microseconds threads waited for the
/// guard lock (in the title's write faults, elsewhere), microseconds in
/// protection calls and their number ([`frame_line`]). A lock taken at once
/// is not timed; a clock read costs a Wine call.
static TIMES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Whether pages guarded before are guarded again without asking what memory
/// they are (`VETTED_PAGES=1`, from 64bitMango 131721b7; off by default).
fn vetted_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VETTED_PAGES"))
}

/// mac: since the last frame line, the exceptions the write-fault handler
/// (the first vectored handler) saw: write faults that opened a guarded
/// block, that found it writable already (another thread's fault opened it),
/// that were not ours, and every other exception.
static FAULTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn fault(kind: usize) {
    FAULTS[kind].fetch_add(1, Ordering::Relaxed);
}

thread_local! {
    /// mac: whether this thread is in the write-fault handler ([`TIMES`]).
    static IN_FAULT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A protection call `f`, timed and counted ([`TIMES`]).
fn timed_protect(f: impl FnOnce() -> bool) -> bool {
    let started = std::time::Instant::now();
    let done = f();
    TIMES[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    TIMES[3].fetch_add(1, Ordering::Relaxed);
    done
}

/// From 64bitMango e4444060 (`OPENED_FAULTS=1`, off by default):
/// blocks a title write fault opened that nothing has guarded since, by a
/// slot their number picks (0: none). Set under the guard lock by the fault
/// that opened the block, after every tracker holding it was marked;
/// cleared before the block is guarded again (and when it is remapped or
/// no tracker holds it); read without the lock by a fault on a block
/// another thread's fault opened meanwhile, which then has nothing to do.
/// One block's entry may push out another's: that one's next fault takes
/// the lock, as before. Fixed and never allocated: the handler writes it.
static OPENED_BLOCKS: [AtomicU64; 1 << 12] = [const { AtomicU64::new(0) }; 1 << 12];

/// Whether faults on blocks found open skip the lock (`OPENED_FAULTS`).
fn opened_faults() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("OPENED_FAULTS"))
}

fn opened_slot(page: usize) -> &'static AtomicU64 {
    &OPENED_BLOCKS[((page as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) as usize % OPENED_BLOCKS.len()]
}

/// A title write fault opened `page` (under the guard lock).
fn note_opened(page: usize) {
    if opened_faults() {
        opened_slot(page).store(page as u64 + 1, Ordering::Release);
    }
}

/// `[first, last)` is about to be guarded, or shows something new: not
/// open from a fault any more.
fn forget_opened(first: usize, last: usize) {
    if opened_faults() {
        for page in first..last {
            let _ = opened_slot(page).compare_exchange(page as u64 + 1, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

/// Whether a fault opened `page` and nothing guarded it since.
fn opened(page: usize) -> bool {
    opened_faults() && opened_slot(page).load(Ordering::Acquire) == page as u64 + 1
}

thread_local! {
    /// The last block this thread found open, and how many faults in a row
    /// it has had there: past three it takes the lock, should the block be
    /// read-only for another reason.
    static FOUND_OPEN: std::cell::Cell<(usize, u8)> = const { std::cell::Cell::new((0, 0)) };
}

/// mac: the end of the frame line, per frame over `frames` frames: the
/// guard lock's waits and the protection calls.
pub(crate) fn frame_line(frames: f64) -> String {
    let [faults, others, protect, calls, vetted] =
        TIMES.each_ref().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    let [opened, writable, foreign, other, found] =
        FAULTS.each_ref().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    format!(
        "; guard lock waits {:.1} ms ({:.1} ms of it in write faults), protection calls {:.1} ms ({calls:.0}), {vetted:.0} pages guarded again unasked (VETTED_PAGES); \
         exceptions {:.0}: write faults {opened:.0} opened a guarded block, {writable:.0} found it writable, \
         {foreign:.0} not ours, {found:.0} found it open (no lock, OPENED_FAULTS), {other:.0} others{}",
        (faults + others) / 1e3,
        faults / 1e3,
        protect / 1e3,
        opened + writable + foreign + other + found,
        open_line(frames)
    )
}

thread_local! {
    /// How many of the watch's locks this thread holds: the guard lock, and
    /// with `WATCH_STRIPES` a stripe's ([`PAGE_LOCKS`]) around it
    /// (from macbox 68188b2a; a flag before, which the inner lock let go of
    /// would have cleared). A guarded block the thread faults on while it
    /// holds one is one the lock's own work touched (#50: an allocation made
    /// under the lock landed in a guarded block of the host heap, which
    /// title XMem blocks share), and taking a lock of the watch again would
    /// hang it.
    static HOLDING_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// From macbox 68188b2a (`WATCH_STRIPES=1`, off by default): whether
/// protection calls are made outside the guard lock, under a lock of their
/// 4 MiB stripe of the address space ([`PAGE_LOCKS`]). Without it every
/// protection call is made under the guard lock, as before: a title thread's
/// write fault and a take's guarding of some other memory waited for each
/// other's calls into Wine.
///
/// Read once, before the write-fault handler is registered ([`install`]):
/// the two ways never run in one process.
fn stripes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("WATCH_STRIPES");
        if on {
            tracing::info!(
                "WATCH_STRIPES: protection calls are made outside the guard lock, under one of 64 locks \
                 by 4 MiB stripe of the address space"
            );
        }
        on
    })
}

/// `WATCH_STRIPES`: a lock per 4 MiB stripe of the address space
/// (64 blocks of 64 KiB), 64 of them shared out by the stripe's number. A
/// block's protection is changed, and its entry in [`Guards::protected`]
/// put in or taken out, only by the holder of its stripe's lock (but for
/// [`open_under_lock`], which the next holder of the guard lock tidies up
/// after, and [`OPENED_SEQ`]): what `protected` says and what the block's
/// protection is agree whenever the stripe's lock is free.
///
/// Order: a stripe's lock first, the guard lock inside it, a tracker's own
/// locks inside that. Never two stripes' locks at once, and never a stripe's
/// lock while the guard lock is held.
const PAGE_STRIPES: usize = 64;
const PAGE_STRIPE_SHIFT: usize = 6;
static PAGE_LOCKS: [Mutex<()>; PAGE_STRIPES] = [const { Mutex::new(()) }; PAGE_STRIPES];

/// The stripe lock of block `page` (a page number).
#[inline]
fn page_stripe(page: usize) -> usize {
    (page >> PAGE_STRIPE_SHIFT) & (PAGE_STRIPES - 1)
}

/// A stripe's lock, held while this lives ([`page_lock`]).
struct StripeLock {
    guard: Option<std::sync::MutexGuard<'static, ()>>,
}

impl Drop for StripeLock {
    fn drop(&mut self) {
        drop(self.guard.take());
        HOLDING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Takes stripe `stripe`'s lock; a wait for it counts as a wait for the
/// guard lock ([`TIMES`]). No allocation: the write-fault handler takes it.
fn page_lock(stripe: usize) -> StripeLock {
    let guard = match PAGE_LOCKS[stripe].try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let guard = PAGE_LOCKS[stripe].lock().unwrap_or_else(|e| e.into_inner());
            waited_for_guards(started);
            guard
        }
    };
    HOLDING_DEPTH.with(|d| d.set(d.get() + 1));
    StripeLock { guard: Some(guard) }
}

/// Blocks opened by faults taken under the guard lock, for its next holder
/// to mark changed (0: free slot). Fixed: the handler must not allocate.
static OPENED_UNDER_LOCK: [std::sync::atomic::AtomicUsize; 64] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 64];

/// Whether any block waits in them: the next holder of the lock scans
/// [`OPENED_UNDER_LOCK`] only when one was opened, not on every take. Only
/// touched while the lock is held, so a clear scan leaves no block behind.
static OPENED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `WATCH_STRIPES` (from macbox 68188b2a): how many times
/// [`open_under_lock`] gave write access back. A take that made blocks
/// read-only outside the guard lock reads it before and after: if it moved,
/// one of them may be open again, and each is asked about before it is put
/// in `protected` ([`protect_pages_by_stripe`]).
static OPENED_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fault on the block `page` by the thread holding the guard lock: write
/// access back now, marked changed by the lock's next holder.
// shortcut: assumes a read-only block this thread writes while
// holding the lock is one of ours; with all 64 slots taken the block stays
// open without being marked (counted); a bigger table if that shows up.
fn open_under_lock(page: usize) {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed, Release};
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    // SAFETY: a block of this process; fails harmlessly if it is gone.
    unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
    OPENED_SEQ.fetch_add(1, Release);
    if OPENED_UNDER_LOCK.iter().any(|s| s.compare_exchange(0, page, AcqRel, Relaxed).is_ok()) {
        OPENED.store(true, Release);
    } else {
        static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        LOST.fetch_add(1, Relaxed);
    }
}

/// The guard lock, held while this lives. With diagnostics, timed for the
/// line that took it ([`held_times`]).
struct Held {
    guard: Option<std::sync::RwLockWriteGuard<'static, Guards>>,
    #[cfg(feature = "diagnostics")]
    since: std::time::Instant,
    #[cfg(feature = "diagnostics")]
    line: u32,
}

/// A contended wait for the guard lock that began at `started`, timed
/// ([`TIMES`]) and by thread (`crate::serial_clocks`).
fn waited_for_guards(started: std::time::Instant) {
    let k = usize::from(!IN_FAULT.with(|f| f.get()));
    let waited = started.elapsed().as_micros() as u64;
    TIMES[k].fetch_add(waited, std::sync::atomic::Ordering::Relaxed);
    // mac: and by thread (`crate::serial_clocks`), log only.
    use crate::serial_clocks::Role;
    let role = if k == 0 {
        Role::Fault
    } else if rayon::current_thread_index().is_some() {
        Role::Worker
    } else if crate::host::holds_submissions() {
        Role::Holder
    } else {
        Role::Other
    };
    crate::serial_clocks::guard_wait(role, waited);
}

#[track_caller]
fn guards() -> Held {
    use std::sync::atomic::Ordering::AcqRel;
    // mac: a wait for the lock is timed ([`TIMES`]).
    let guard = match GUARDS.try_write() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let guard = GUARDS.write().unwrap_or_else(|e| e.into_inner());
            waited_for_guards(started);
            guard
        }
    };
    HOLDING_DEPTH.with(|d| d.set(d.get() + 1));
    let mut held = Held {
        guard: Some(guard),
        #[cfg(feature = "diagnostics")]
        since: std::time::Instant::now(),
        #[cfg(feature = "diagnostics")]
        line: std::panic::Location::caller().line(),
    };
    if OPENED.swap(false, AcqRel) {
        for slot in &OPENED_UNDER_LOCK {
            let page = slot.swap(0, AcqRel);
            if page != 0 {
                if stripes() {
                    // `open_under_lock` gave write access back already: no
                    // protection call under this lock.
                    held.protected.remove(&page);
                    mark_changed_with_aliases(&mut held, page, page + 1, false);
                } else {
                    changed(&mut held, page, page + 1, false);
                }
            }
        }
    }
    held
}

/// The guard lock held shared ([`guards_read`]).
struct Shared(Option<std::sync::RwLockReadGuard<'static, Guards>>);

impl Drop for Shared {
    fn drop(&mut self) {
        drop(self.0.take());
        HOLDING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// The guard lock held for a lookup: shared, or for writing without
/// `NMT_COPIES=locks` (as before).
enum Look {
    Shared(Shared),
    Sole(Held),
}

impl std::ops::Deref for Look {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        match self {
            Look::Shared(s) => s.0.as_ref().expect("held until dropped"),
            Look::Sole(h) => h,
        }
    }
}

/// From notmytempo gdkrt-recording-and-guards.patch (`guards_read`): the
/// guard lock for a lookup that changes nothing in it, shared with other
/// lookups where `NMT_COPIES` asks for it (`crate::nmt_copies::
/// locks`), else taken for writing as before. The trackers' own sets have
/// their own locks, which are taken after this one either way.
///
/// Ours: a holder counts as holding the lock ([`HOLDING_DEPTH`]), so a fault of
/// its own on a guarded block is opened and left for the next writer to
/// mark ([`open_under_lock`]), as under the lock for writing; the blocks
/// opened so that wait there ([`OPENED`]) until then. A shared holder takes
/// only the trackers' locks after it, which no thread holds while it waits
/// for the guard lock, so writers waiting cannot hang it; and it never takes
/// the guard lock again before letting go (a writer waiting in between
/// would hang them both).
#[track_caller]
fn guards_read() -> Look {
    if !crate::nmt_copies::locks() {
        return Look::Sole(guards());
    }
    let guard = match GUARDS.try_read() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let guard = GUARDS.read().unwrap_or_else(|e| e.into_inner());
            waited_for_guards(started);
            guard
        }
    };
    HOLDING_DEPTH.with(|d| d.set(d.get() + 1));
    Look::Shared(Shared(Some(guard)))
}

impl std::ops::Deref for Held {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        self.guard.as_ref().expect("held until dropped")
    }
}

impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Guards {
        self.guard.as_mut().expect("held until dropped")
    }
}

/// Per line taking the guard lock: the line, microseconds held in all, the
/// longest hold (no allocation: the fault handler takes the lock).
#[cfg(feature = "diagnostics")]
static HELD: [[std::sync::atomic::AtomicU64; 3]; 16] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 16];

impl Drop for Held {
    fn drop(&mut self) {
        drop(self.guard.take());
        HOLDING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let us = self.since.elapsed().as_micros() as u64;
            let line = u64::from(self.line);
            if let Some(slot) = HELD
                .iter()
                .find(|s| s[0].load(Relaxed) == line || s[0].compare_exchange(0, line, Relaxed, Relaxed).is_ok())
            {
                slot[1].fetch_add(us, Relaxed);
                slot[2].fetch_max(us, Relaxed);
            }
        }
    }
}

/// Since the last call, per line of this file taking the guard lock: (line,
/// milliseconds held, longest hold in milliseconds), most held first.
#[cfg(feature = "diagnostics")]
pub(crate) fn held_times() -> Vec<(u64, f64, f64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out: Vec<(u64, f64, f64)> = HELD
        .iter()
        .filter(|s| s[0].load(Relaxed) != 0)
        .map(|s| (s[0].load(Relaxed), s[1].swap(0, Relaxed) as f64 / 1e3, s[2].swap(0, Relaxed) as f64 / 1e3))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// (page, other page) for the pages (page numbers) showing the same memory
/// as `pages` elsewhere.
fn aliases(g: &Guards, pages: &[usize]) -> Vec<(usize, usize)> {
    pages
        .iter()
        .flat_map(|&p| g.alias_of.get(&p).into_iter().flatten().map(move |&a| (p, a)))
        .collect()
}

/// Guards the other mappings of taken pages, returning those that still
/// have an unguarded mapping (cannot be taken yet).
///
/// `asked`: what Windows said of pages before the lock was taken
/// ([`protect_asked`]).
fn guard_aliases(g: &mut Guards, pairs: &[(usize, usize)], asked: &[(usize, Option<usize>)]) -> BTreeSet<usize> {
    if pairs.is_empty() {
        return BTreeSet::new();
    }
    let others: Vec<usize> = pairs.iter().map(|&(_, a)| a).collect();
    let guarded: BTreeSet<usize> = protect_asked(g, &others, &mut Vec::new(), asked).into_iter().collect();
    pairs
        .iter()
        .filter(|(_, a)| !guarded.contains(a))
        .map(|&(p, _)| p)
        .collect()
}

/// Tracks `[start, start + len)` if it is the runtime's GPU memory (every
/// page changed at first); `None` for other memory, and with `views` false
/// for anything but its write-watched pools (physical-page views are
/// written through other views showing the same pages: the title fills
/// streamed textures and video planes through a pool view and maps the
/// pages into its tiled heap, where a guard sees none of it).
///
/// Only the pages of the range that are such memory are tracked; the rest is
/// never guarded and is copied whole at each use, as memory with no tracker.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, crate::nmt_pages::Kind::Texture)
}

/// [`track`] for a host buffer copy: what shaders write lands in it, so a
/// [`retake`] of its memory marks it.
pub(crate) fn track_copy(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, crate::nmt_pages::Kind::Copy)
}

/// mac: [`track`] for a shader-visible descriptor heap in title memory, the
/// same but for its kind (counted, `NMT_PAGES`).
pub(crate) fn track_heap(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, crate::nmt_pages::Kind::Heap)
}

/// From macbox 68188b2a: [`track`] of many ranges (`reqs`: start, length,
/// `views`) at once, each answered as `track` answers it: what memory each
/// range is is asked with no lock held, as ever, and the trackers' pages are
/// then entered in one hold of the guard lock, where each `track` took it by
/// itself (a title thread's write fault waits for every hold).
#[allow(dead_code)]
pub(crate) fn track_many(reqs: &[(usize, usize, bool)]) -> Vec<Option<Tracked>> {
    track_as_many(reqs, crate::nmt_pages::Kind::Texture)
}

/// [`track_many`] for trackers of kind `kind` ([`track_as`], many at once).
fn track_as_many(reqs: &[(usize, usize, bool)], kind: crate::nmt_pages::Kind) -> Vec<Option<Tracked>> {
    if reqs.is_empty() || !fault_tracking() {
        return reqs.iter().map(|_| None).collect();
    }
    let copy = kind == crate::nmt_pages::Kind::Copy;
    // Per request, as `track_as` makes them: its range, its pages, the rest
    // of the range as byte runs, and its changed set.
    type Made = (usize, usize, Vec<usize>, Vec<(usize, usize)>, Arc<Changed>);
    let mut made: Vec<Option<Made>> =
        Vec::with_capacity(reqs.len());
    for &(start, len, views) in reqs {
        if len == 0 {
            made.push(None);
            continue;
        }
        let end = start + len;
        let pages = runtime_pages(start, end, views);
        if pages.is_empty() {
            made.push(None);
            continue;
        }
        let mut untracked: Vec<(usize, usize)> = Vec::new();
        let mut at = start;
        for &page in pages.iter().chain([&usize::MAX]) {
            let (a, b) =
                ((page.saturating_mul(PAGE)).max(start).min(end), (page.saturating_add(1).saturating_mul(PAGE)).min(end));
            if at < a {
                untracked.push((at, a));
            }
            at = at.max(b);
        }
        // A tracker with untracked parts is never clean: no bit.
        let bit = if untracked.is_empty() { dirty_bit() } else { None };
        set_dirty(bit, true);
        let changed =
            Arc::new(Changed(Mutex::new(pages.iter().copied().collect()), Mutex::default(), bit, copy, Mutex::default(), kind));
        made.push(Some((start, end, pages, untracked, changed)));
    }
    if made.iter().all(Option::is_none) {
        return made.into_iter().map(|_| None).collect();
    }
    install();
    let mut g = guards();
    let check_open = OPEN_PAGES.load(Ordering::Relaxed) > 0;
    let mut to_close = Vec::new();
    for (_, _, pages, _, changed) in made.iter().flatten() {
        for &page in pages {
            g.holders.entry(page).or_default().push(changed.clone());
            // mac (`HOT_OPEN`): as in `track_as`.
            if check_open {
                if g.open.contains_key(&page)
                    && (kind == crate::nmt_pages::Kind::Heap || g.holders.get(&page).map_or(0, Vec::len) > OPEN_HOLDERS)
                {
                    to_close.push(page);
                }
                if let Some(others) = g.alias_of.get(&page) {
                    for &a in others {
                        if g.open.contains_key(&a) {
                            to_close.push(a);
                        }
                    }
                }
            }
        }
    }
    for a in to_close {
        close(&mut g, a);
    }
    drop(g);
    made.into_iter()
        .map(|one| {
            one.map(|(start, end, _, untracked, changed)| Tracked {
                start,
                end,
                changed,
                untracked,
            })
        })
        .collect()
}

fn track_as(start: usize, len: usize, views: bool, kind: crate::nmt_pages::Kind) -> Option<Tracked> {
    let copy = kind == crate::nmt_pages::Kind::Copy;
    if len == 0 || !fault_tracking() {
        return None;
    }
    let end = start + len;
    let pages = runtime_pages(start, end, views);
    if pages.is_empty() {
        return None;
    }
    install();
    // The rest of the range, as byte runs.
    let mut untracked: Vec<(usize, usize)> = Vec::new();
    let mut at = start;
    for &page in pages.iter().chain([&usize::MAX]) {
        let (a, b) = ((page.saturating_mul(PAGE)).max(start).min(end), (page.saturating_add(1).saturating_mul(PAGE)).min(end));
        if at < a {
            untracked.push((at, a));
        }
        at = at.max(b);
    }
    // A tracker with untracked parts is never clean: no bit.
    let bit = if untracked.is_empty() { dirty_bit() } else { None };
    set_dirty(bit, true);
    let changed = Arc::new(Changed(Mutex::new(pages.iter().copied().collect()), Mutex::default(), bit, copy, Mutex::default(), kind));
    let mut g = guards();
    for &page in &pages {
        g.holders.entry(page).or_default().push(changed.clone());
    }
    // mac (`HOT_OPEN`, from macbox 60c3ac4c and 68188b2a): a page left
    // open that this tracker may not keep open (a descriptor heap's, or one
    // more than `OPEN_HOLDERS` trackers hold now) and open pages showing the
    // same memory as one of this tracker's are guarded again at their next
    // take ([`keep_open`]'s rule, which this tracker's pages did not pass).
    if OPEN_PAGES.load(Ordering::Relaxed) > 0 {
        let mut to_close = Vec::new();
        for &page in &pages {
            if g.open.contains_key(&page)
                && (kind == crate::nmt_pages::Kind::Heap || g.holders.get(&page).map_or(0, Vec::len) > OPEN_HOLDERS)
            {
                to_close.push(page);
            }
            if let Some(others) = g.alias_of.get(&page) {
                for &a in others {
                    if g.open.contains_key(&a) {
                        to_close.push(a);
                    }
                }
            }
        }
        for a in to_close {
            close(&mut g, a);
        }
    }
    drop(g);
    Some(Tracked {
        start,
        end,
        changed,
        untracked,
    })
}

/// Whether `protect_noting` asks about runs of pages at once
/// (`WATCH_RUNS=1`, off by default).
fn watch_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("WATCH_RUNS"))
}

/// Whether all of `[at, at + len)` lies in one write-watched pool (one
/// lookup: the watch answers for a range only when one watched allocation
/// holds all of it).
fn write_watched_range(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
    // SAFETY: room for one answer; no reset, so nothing changes.
    unsafe { GetWriteWatch(0, at as *const _, len, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
}

/// Whether the page holding `at` is in a write-watched pool (one lookup).
fn write_watched(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let page = at & !(4096 - 1);
    let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
    // SAFETY: room for one answer; no reset, so nothing changes.
    unsafe { GetWriteWatch(0, page as *const _, 4096, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
}

/// The pages of `[start, end)` that are the runtime's GPU memory: a
/// write-watched pool, or (with `views`) anything but plain committed memory
/// and images (views, placeholders, nothing mapped yet). Decided for every
/// region the range covers, and a page touching any other memory is left
/// out: a range can run past its allocation (a 4 MiB window of memory
/// outside buffers, `crate::shadow`), and when the first page alone decided,
/// a window starting in free memory had the process heap's pages after it
/// guarded; the heap's own code then faulted while holding its lock, and the
/// guard handler waited for the guard lock, whose holder waited for the heap
/// lock (the crate's tests hung).
///
/// shortcut: memory free or reserved when the range is tracked counts as the
/// runtime's; another allocator committing it before the first take would
/// have it guarded.
/// Direct-mapped Metal physical-page reservations (`start -> end`) that do not
/// go through per-page `MapViewOfFile3` views in Wine.
static METAL_PHYSICAL_RESERVATIONS: std::sync::RwLock<std::collections::BTreeMap<usize, usize>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());

/// Registers `[base, base + len)` as a direct-mapped Metal physical reservation
/// so write-watch vetting treats it as runtime physical memory without `VirtualQuery`.
pub(crate) fn metal_physical_reserved(base: usize, len: usize) {
    if base != 0 && len != 0 {
        METAL_PHYSICAL_RESERVATIONS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(base, base.saturating_add(len));
    }
}

/// Removes the direct-mapped Metal physical reservation starting at `base`.
pub(crate) fn metal_physical_released(base: usize) {
    METAL_PHYSICAL_RESERVATIONS.write().unwrap_or_else(|e| e.into_inner()).remove(&base);
}

fn metal_physical_reservation_end(at: usize) -> Option<usize> {
    let map = METAL_PHYSICAL_RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    map.range(..=at).next_back().and_then(|(_, &end)| (at < end).then_some(end))
}

/// From macbox 7a267fdc: whether `[at, at + len)` lies wholly inside a direct-mapped Metal
/// physical-page reservation (where unwrapped pages are zeroed detached pages).
pub(crate) fn in_metal_physical_reservation(at: usize, len: usize) -> bool {
    len > 0 && metal_physical_reservation_end(at).is_some_and(|end| at.saturating_add(len) <= end)
}

/// From macbox 60c3ac4c: runs `f` while holding the reservations' lock shared,
/// passing `true` when `[at, at + len)` lies wholly inside a live direct-mapped
/// Metal physical-page reservation: it cannot be released
/// ([`metal_physical_released`] takes the lock for writing) until `f` returns.
/// `f` must not register or release a reservation (it would wait for itself).
pub(crate) fn with_metal_physical_read<R>(at: usize, len: usize, f: impl FnOnce(bool) -> R) -> R {
    let map = METAL_PHYSICAL_RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    let in_res = len > 0
        && map
            .range(..=at)
            .next_back()
            .is_some_and(|(_, &end)| at < end && at.saturating_add(len) <= end);
    f(in_res)
}

fn runtime_pages(start: usize, end: usize, views: bool) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_IMAGE, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let watched = |at: usize, len: usize| {
        let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
        // SAFETY: room for one answer; no reset, so nothing changes.
        unsafe { GetWriteWatch(0, at as *const _, len, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
    };
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if views && metal_physical_reservation_end(start).is_some_and(|res_end| res_end >= end) {
        return (first..last).collect();
    }
    // One pool holds it all (the common case; asking `VirtualQuery` costs
    // milliseconds in the runtime's big pools).
    if watched(start & !(4096 - 1), end - (start & !(4096 - 1))) {
        return (first..last).collect();
    }
    let (mut runtime, mut other) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut at = start & !(4096 - 1);
    while at < end {
        if views && let Some(res_end) = metal_physical_reservation_end(at) {
            let next = res_end.min(end);
            runtime.extend(at / PAGE..next.div_ceil(PAGE));
            at = next;
            continue;
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let next = (info.BaseAddress as usize + info.RegionSize).max(at + 1).min(end);
        let ours = watched(at, next - at)
            || views && info.Type != MEM_IMAGE && !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        (if ours { &mut runtime } else { &mut other }).extend(at / PAGE..next.div_ceil(PAGE));
        at = next;
    }
    runtime.difference(&other).copied().collect()
}

/// From macbox 60c3ac4c: gives write access back to the pages of `free`
/// (sorted page numbers no tracker holds any more) that no held page shows
/// elsewhere, as [`Tracked`]'s drop always did page by page, with one
/// protection call for each run of consecutive guarded pages ([`open_run`]).
fn open_free_pages(g: &mut Guards, free: &[usize]) {
    let mut run: Option<(usize, usize)> = None;
    for &page in free {
        let watched_elsewhere = g.alias_of.get(&page).is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
        if !watched_elsewhere {
            g.vetted.remove(&page);
            // Nobody's any more: what is there next is not known open.
            forget_opened(page, page + 1);
            if g.protected.contains(&page) {
                match run {
                    Some((first, last)) if last == page => run = Some((first, page + 1)),
                    Some((first, last)) => {
                        open_run(g, first, last);
                        run = Some((page, page + 1));
                    }
                    None => run = Some((page, page + 1)),
                }
                continue;
            }
        }
        if let Some((first, last)) = run.take() {
            open_run(g, first, last);
        }
    }
    if let Some((first, last)) = run.take() {
        open_run(g, first, last);
    }
}

impl Tracked {
    /// From macbox 60c3ac4c: drops many trackers in one hold of the guard
    /// lock, as dropping each would (the same pages get write access back),
    /// with the protection calls joined across pages next to each other that
    /// different trackers held ([`open_free_pages`]).
    #[allow(dead_code)]
    pub(crate) fn drop_many(mut trackers: Vec<Tracked>) {
        if trackers.is_empty() {
            return;
        }
        let mut g = guards();
        let mut free = Vec::new();
        for t in &mut trackers {
            if t.start >= t.end {
                continue;
            }
            for page in t.start / PAGE..t.end.div_ceil(PAGE) {
                if let Some(holders) = g.holders.get_mut(&page) {
                    holders.retain(|c| !Arc::ptr_eq(c, &t.changed));
                    if holders.is_empty() {
                        g.holders.remove(&page);
                        free.push(page);
                    }
                }
            }
            // Its own drop, below, finds nothing left to do (and takes no lock).
            t.start = 0;
            t.end = 0;
        }
        if !free.is_empty() {
            free.sort_unstable();
            free.dedup();
            for &page in &free {
                if g.open.remove(&page).is_some() {
                    OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
                }
            }
            if !stripes() {
                open_free_pages(&mut g, &free);
            }
        }
        drop(g);
        if stripes() {
            // `WATCH_STRIPES`: the protection calls outside the guard lock.
            open_free_pages_by_stripe(&free);
        }
        drop(trackers);
    }
}

impl Drop for Tracked {
    /// Pages no tracker holds any more get write access back, so that the
    /// guard set never names memory freed and allocated again; unless another
    /// mapping of the page is held: the guard here is that tracker's too (it
    /// was set when that tracker took its page), and with it opened a write
    /// here went unseen there.
    fn drop(&mut self) {
        // Emptied by [`Tracked::drop_many`] (a tracker's range is never empty
        // otherwise: `track_as` makes none for no pages).
        if self.start >= self.end {
            return;
        }
        let mut g = guards();
        let mut free = Vec::new();
        for page in self.start / PAGE..self.end.div_ceil(PAGE) {
            if let Some(holders) = g.holders.get_mut(&page) {
                holders.retain(|c| !Arc::ptr_eq(c, &self.changed));
                if holders.is_empty() {
                    g.holders.remove(&page);
                    free.push(page);
                }
            }
        }
        for &page in &free {
            if g.open.remove(&page).is_some() {
                OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
            }
        }
        if stripes() {
            // `WATCH_STRIPES`: the protection calls outside the guard lock.
            drop(g);
            open_free_pages_by_stripe(&free);
        } else {
            open_free_pages(&mut g, &free);
        }
    }
}

/// mac: `HOT_OPEN=<k>` (off by default; `k` from 2 to 64): a page
/// a tracker found changed at `k` takes in a row (the title writes it every
/// time) is left unguarded at the take, and every tracker holding it keeps
/// it changed: copied at each take, with no protection call and no write
/// fault (`crate::hot_pages` counted what that saves and costs). Not a page
/// shaders may write (armed) or one with a write under way; after
/// [`RECHECK`] takes it is guarded again, to see whether the title still
/// writes it.
///
/// From macbox 60c3ac4c and 68188b2a (which turn it on at 4 on native Metal;
/// here it stays off unless asked for): takes made together
/// ([`Tracked::take_many_held`], the Metal texture refresh among them) count
/// frames in a row, not takes ([`Tracked::streak_recent_at`]), and are no
/// longer ruled out by the switch ([`take_many_allowed`]); a page shown at
/// other addresses is opened with them (none of them armed or busy), where it
/// was never opened; a descriptor heap's page and one more than
/// [`OPEN_HOLDERS`] trackers hold are never opened; the count of takes since
/// is kept under the lock's shared side too.
fn hot_open() -> Option<u32> {
    #[cfg(test)]
    if let k @ 2.. = tests::HOT_OPEN.with(std::cell::Cell::get) {
        return Some(k);
    }
    static K: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        let k = hot_open_rule(std::env::var("HOT_OPEN").ok().as_deref());
        if let Some(k) = k {
            tracing::info!(
                k,
                "HOT_OPEN: pages found changed at k takes in a row are left unguarded and copied at each take"
            );
        }
        k
    })
}

/// `HOT_OPEN`'s rule: a streak from 2 to 64, else off.
fn hot_open_rule(value: Option<&str>) -> Option<u32> {
    value?.trim().parse().ok().filter(|k| (2..=64).contains(k))
}

/// Takes of an open page after which it is guarded again (64 before macbox
/// 60c3ac4c).
const RECHECK: u32 = 128;

/// mac (`HOT_OPEN`, from macbox 68188b2a): a page more trackers than
/// this hold is never left open: every one of them would copy it at each take.
const OPEN_HOLDERS: usize = 64;

/// Pages open now, and since the last frame line pages opened and closed
/// and takes of open pages.
static OPEN_PAGES: AtomicU64 = AtomicU64::new(0);
static OPEN_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Tracked {
    /// The tracker's streaks for a take of pages `[first, last)` that found
    /// `changed` (sorted) changed: those not found changed end, the others
    /// grow. The pages whose streak reached `k`.
    fn streak(&self, first: usize, last: usize, changed: &[usize], k: u32) -> Vec<usize> {
        let frame = crate::frame::current();
        let mut streaks = self.changed.4.lock().unwrap_or_else(|e| e.into_inner());
        let ended: Vec<usize> = streaks
            .range(first..last)
            .map(|(&p, _)| p)
            .filter(|p| changed.binary_search(p).is_err())
            .collect();
        for p in ended {
            streaks.remove(&p);
        }
        let mut hot = Vec::new();
        for &p in changed {
            let entry = streaks.entry(p).or_insert((frame, 0));
            entry.0 = frame;
            entry.1 = entry.1.saturating_add(1);
            if entry.1 >= k {
                hot.push(p);
            }
        }
        hot
    }

    /// From macbox 60c3ac4c: the streaks for takes made together
    /// ([`Tracked::take_many_held`]: the texture refresh, once a frame) at
    /// frame `frame` that found `changed` (sorted) changed, counted in frames:
    /// a page found changed in the frame after the one it was last found
    /// changed in grows its streak, one found changed again in the same
    /// frame keeps it (a streaming burst written several times in a frame is
    /// not a page written every frame), and after a frame without it the
    /// streak starts again. The pages whose streak reached `k`.
    fn streak_recent_at(&self, changed: &[usize], k: u32, frame: u64) -> Vec<usize> {
        if changed.is_empty() {
            return Vec::new();
        }
        let mut streaks = self.changed.4.lock().unwrap_or_else(|e| e.into_inner());
        if streaks.len() > 16 {
            streaks.retain(|_, (last, _)| frame <= last.saturating_add(1));
        }
        let mut hot = Vec::new();
        for &p in changed {
            let entry = streaks.entry(p).or_insert((u64::MAX, 0));
            if entry.0 == u64::MAX || frame > entry.0.saturating_add(1) {
                *entry = (frame, 1);
            } else if frame == entry.0.saturating_add(1) {
                entry.0 = frame;
                entry.1 = entry.1.saturating_add(1);
            }
            if entry.1 >= k {
                hot.push(p);
            }
        }
        hot
    }
}

/// Of the pages `whole` a take is about to guard, those left open are
/// taken out: pages open already (until [`RECHECK`] takes), and the
/// tracker's `hot` ones that may be, which open now: returned, for the
/// caller to mark changed in every tracker holding them once it lets go of
/// its own tracker's lock.
///
/// From macbox 60c3ac4c: a hot page shown at other addresses opens with
/// them (each given write access back, and each one a tracker holds open in
/// its own right, returned too), if none of them is armed or busy; before,
/// such a page was never opened, and guarded and faulted at every take. From
/// 68188b2a: not a page of a descriptor heap (synced many times a frame: open,
/// its slots would be read again at every submission) nor one more than
/// [`OPEN_HOLDERS`] trackers hold.
///
/// `later` (`WATCH_STRIPES`): no protection call is made here; the
/// guarded pages among those that open are listed in it instead, for the
/// caller to give write access back to outside the guard lock
/// ([`open_pages_by_stripe`]).
fn keep_open(
    g: &mut Guards,
    whole: &mut Vec<usize>,
    hot: &[usize],
    mut later: Option<&mut Vec<usize>>,
) -> Vec<usize> {
    let mut opening = Vec::new();
    let mut closing = Vec::new();
    let mut alias_pages_to_open = Vec::new();
    whole.retain(|&p| {
        if let Some(takes) = g.open.get(&p) {
            let next = takes.fetch_add(1, Ordering::Relaxed).saturating_add(1);
            OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            if next >= RECHECK {
                closing.push(p);
                return true;
            }
            return false;
        }
        let page_ok = |q: usize| {
            !g.busy.iter().any(|&(a, b)| (a..b).contains(&q))
                && g.holders.get(&q).is_none_or(|hs| {
                    hs.len() <= OPEN_HOLDERS
                        && hs.iter().all(|c| {
                            c.5 != crate::nmt_pages::Kind::Heap
                                && !c.1.lock().unwrap_or_else(|e| e.into_inner()).armed(q)
                        })
                })
        };
        let eligible = hot.binary_search(&p).is_ok()
            && g.holders.contains_key(&p)
            && page_ok(p)
            && g.alias_of.get(&p).is_none_or(|others| others.iter().all(|&a| page_ok(a)));
        if eligible {
            opening.push(p);
            if let Some(others) = g.alias_of.get(&p) {
                alias_pages_to_open.extend(others.iter().copied());
            }
        }
        !eligible
    });
    for p in closing {
        close(g, p);
    }
    let mut extra_open = Vec::new();
    for a in alias_pages_to_open {
        match later.as_deref_mut() {
            Some(list) => {
                if g.protected.contains(&a) {
                    list.push(a);
                }
            }
            None => {
                open(g, a);
            }
        }
        if g.holders.contains_key(&a) && !g.open.contains_key(&a) {
            extra_open.push(a);
        }
    }
    for &p in &opening {
        match later.as_deref_mut() {
            Some(list) => {
                if g.protected.contains(&p) {
                    list.push(p);
                }
            }
            None => {
                open(g, p);
            }
        }
        if g.open.insert(p, AtomicU32::new(0)).is_none() {
            OPEN_PAGES.fetch_add(1, Ordering::Relaxed);
            OPEN_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    for a in extra_open {
        if g.open.insert(a, AtomicU32::new(0)).is_none() {
            OPEN_PAGES.fetch_add(1, Ordering::Relaxed);
            OPEN_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
        opening.push(a);
    }
    opening
}

/// An open page is guarded again at its next take: no longer open, and its
/// streaks start again (it stays changed in every tracker holding it). From
/// macbox 60c3ac4c: and so are the open pages showing the same memory, which
/// opened with it ([`keep_open`]).
fn close(g: &mut Guards, page: usize) {
    if g.open.remove(&page).is_none() {
        return;
    }
    OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
    OPEN_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    for c in g.holders.get(&page).into_iter().flatten() {
        c.4.lock().unwrap_or_else(|e| e.into_inner()).remove(&page);
    }
    let open_aliases: Vec<usize> = g
        .alias_of
        .get(&page)
        .into_iter()
        .flatten()
        .copied()
        .filter(|a| g.open.contains_key(a))
        .collect();
    for a in open_aliases {
        if g.open.remove(&a).is_some() {
            OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
            OPEN_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            for c in g.holders.get(&a).into_iter().flatten() {
                c.4.lock().unwrap_or_else(|e| e.into_inner()).remove(&a);
            }
        }
    }
}

/// The frame line's part for `HOT_OPEN` (`frames` since the last
/// one), empty without it.
fn open_line(frames: f64) -> String {
    if hot_open().is_none() {
        return String::new();
    }
    let [opened, closed, takes] = OPEN_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    format!(
        "; hot pages left open (HOT_OPEN): {} now, {opened:.0} opened, {closed:.0} guarded again, {takes:.0} takes of open pages a frame",
        OPEN_PAGES.load(Ordering::Relaxed)
    )
}

/// Gives write access back to page `page` if we guarded it.
fn open(g: &mut Guards, page: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !g.protected.remove(&page) {
        return false;
    }
    let mut old = 0;
    // SAFETY: a block we made read-only (failing harmlessly if it is gone).
    timed_protect(|| unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) } != 0);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, 1);
    true
}

/// [`open`] of the guarded pages `[first, last)`, all in `protected`.
fn open_run(g: &mut Guards, first: usize, last: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if last - first == 1 {
        open(g, first);
        return;
    }
    let mut old = 0;
    // SAFETY: blocks we made read-only.
    if !timed_protect(|| unsafe { VirtualProtect((first * PAGE) as *const _, (last - first) * PAGE, PAGE_READWRITE, &mut old) } != 0) {
        for page in first..last {
            open(g, page);
        }
        return;
    }
    for page in first..last {
        g.protected.remove(&page);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, (last - first) as u64);
}

/// mac (`PREP_FLUSH`): whether takes may be made together
/// ([`Tracked::take_many`]): not while a switch decides something per take
/// (`NMT_PAGES`; from macbox 60c3ac4c no longer `HOT_OPEN`,
/// whose streaks takes made together count by frame).
pub(crate) fn take_many_allowed() -> bool {
    !crate::nmt_pages::copies()
        && !crate::nmt_pages::views()
        && !crate::nmt_pages::counting()
}

/// From macbox 25076a81: asks Windows for the runtime region ends of `unknown`
/// (sorted, deduped page numbers) outside `GUARDS`, so that `protect_asked` and
/// `guard_aliases` do not stall write faults on `VirtualQuery` / `GetWriteWatch`
/// calls ([`Tracked::take_guarded`]'s questions, for [`Tracked::take_many_held`] too).
fn ask_outside(unknown: &[usize]) -> Vec<(usize, Option<usize>)> {
    if unknown.is_empty() {
        return Vec::new();
    }
    // Where the run of consecutive pages each page starts ends, as
    // [`protect_asked`] works it out.
    let mut run_ends = vec![0; unknown.len()];
    for i in (0..unknown.len()).rev() {
        run_ends[i] = match unknown.get(i + 1) {
            Some(&next) if next == unknown[i] + 1 => run_ends[i + 1],
            _ => unknown[i] + 1,
        };
    }
    let mut regions = RuntimeRegions::default();
    unknown.iter().zip(run_ends).map(|(&p, end)| (p, regions.region(p, end))).collect()
}

/// The byte runs of `pages` (sorted page numbers) cut to `[from, to)`:
/// those to copy, and those on `unmapped` pages (nothing mapped: zeros).
fn split_runs(pages: &[usize], from: usize, to: usize, unmapped: &[usize]) -> (Runs, Runs) {
    let (mut copy, mut zero): (Runs, Runs) = (Vec::new(), Vec::new());
    for &p in pages {
        let (a, b) = ((p * PAGE).max(from), ((p + 1) * PAGE).min(to));
        let runs = if unmapped.contains(&p) { &mut zero } else { &mut copy };
        match runs.last_mut() {
            Some((_, end)) if *end == a => *end = b,
            _ => runs.push((a, b)),
        }
    }
    (copy, zero)
}

/// mac (`NMT_COPIES=count`): of the pages a take guarded (page
/// numbers, in order), those in aliased memory, counted by runs of
/// consecutive pages (asked outside the guard lock: the aliased copies'
/// registry has a lock of its own).
fn count_aliased(taken: &[usize]) {
    let mut i = 0;
    while i < taken.len() {
        let mut j = i + 1;
        while j < taken.len() && taken[j] == taken[j - 1] + 1 {
            j += 1;
        }
        let (first, last) = (taken[i], taken[j - 1] + 1);
        if crate::shadow::has_aliased_overlap((first * PAGE) as u64, (last * PAGE) as u64) {
            let n = (first..last)
                .filter(|&p| crate::shadow::has_aliased_overlap((p * PAGE) as u64, ((p + 1) * PAGE) as u64))
                .count();
            crate::nmt_copies::add(crate::nmt_copies::C::AliasedPages, n as u64);
        }
        i = j;
    }
}

/// mac (`NMT_PAGES`): of `pages` (page numbers, in order), how many
/// are in zero-copy memory ([`zero_copy_pages`]).
fn aliased_pages(pages: &[usize]) -> u64 {
    zero_copy_pages(pages).len() as u64
}

/// mac (`NMT_PAGES`): those of `pages` (page numbers, in order) in
/// zero-copy memory, in order, asked by runs of consecutive pages outside
/// the guard lock (the aliased copies' registry has a lock of its own).
fn zero_copy_pages(pages: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 1 {
            j += 1;
        }
        let (first, last) = (pages[i], pages[j - 1] + 1);
        if crate::shadow::has_aliased_overlap((first * PAGE) as u64, (last * PAGE) as u64) {
            out.extend(
                (first..last).filter(|&p| crate::shadow::has_aliased_overlap((p * PAGE) as u64, ((p + 1) * PAGE) as u64)),
            );
        }
        i = j;
    }
    out
}

/// mac (`NMT_PAGES`): a write fault opened the guarded page `page`
/// (under the guard lock): counted by the kinds of tracker holding it at
/// that address, whether it is zero-copy memory (asked without waiting: the
/// handler never waits for another lock) and whether it is shown at more
/// than `MANY_VIEWS` addresses. No allocation.
fn count_fault(g: &Guards, page: usize) {
    if !crate::nmt_pages::counting() {
        return;
    }
    let kinds = g.holders.get(&page).into_iter().flatten().fold(0u8, |k, c| k | (1 << c.5 as u8));
    let many = g.alias_of.get(&page).is_some_and(|o| o.len() > crate::nmt_pages::MANY_VIEWS);
    let aliased = crate::shadow::try_aliased_overlap((page * PAGE) as u64, ((page + 1) * PAGE) as u64);
    crate::nmt_pages::faulted(kinds, aliased, many);
}

/// mac (`NMT_PAGES`'s line): pages guarded now and pages held by a
/// tracker, if the guard lock is free (never waited for).
pub(crate) fn guarded_now() -> crate::nmt_pages::Now {
    let g = GUARDS.try_read().ok()?;
    Some((g.protected.len(), g.holders.len()))
}

impl Tracked {
    /// Takes the changed pages of `[from, to)`: guards them (writes from
    /// now on mark them again) and returns the byte ranges to copy, cut to
    /// `[from, to)`, in order. A page whose part in the tracked memory lies
    /// only partly in `[from, to)` is copied in part and stays changed.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (copy, zero) = self.take_split(from, to);
        let mut runs: Vec<(usize, usize)> = copy.into_iter().chain(zero).collect();
        runs.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        for (a, b) in runs {
            match merged.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => merged.push((a, b)),
            }
        }
        merged
    }

    /// Requeues the tracked pages returned by `take` when their copy could
    /// not be staged. Writes since the take stay in the set too.
    pub(crate) fn retry(&self, taken: &[(usize, usize)]) {
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        for &(from, to) in taken {
            changed.extend(from / PAGE..to.div_ceil(PAGE));
        }
        set_dirty(self.changed.2, !changed.is_empty());
    }

    /// mac (`METAL_HOT_PEEK`, `crate::metal::texture`): the byte
    /// runs of the changed pages of `[from, to)`, cut to it and in order, as
    /// [`Tracked::take_split`] gives its runs to copy, with nothing taken:
    /// no page leaves the changed set and none is guarded, so the next
    /// asking finds every one of them again, and with them every page
    /// written since. Pages with nothing mapped are not told apart (nothing
    /// asks about them). Only the tracker's own lock is taken.
    pub(crate) fn peek(&self, from: usize, to: usize) -> Runs {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let pages: Vec<usize> = {
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
        };
        split_runs(&pages, from, to, &[]).0
    }

    /// [`Tracked::take`], the runs on pages with nothing mapped apart: they
    /// read as zeros, with no copy to try (each such page cost a dozen
    /// failing kernel reads, 7-30 ms a frame in run perf4).
    pub(crate) fn take_split(&self, from: usize, to: usize) -> (Runs, Runs) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return (Vec::new(), Vec::new());
        }
        let pages: Vec<usize> = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            drop(waited);
            changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
        };
        // mac: `HOT_PAGES` (one load without it).
        crate::hot_pages::taken(from / PAGE, to.div_ceil(PAGE), &pages);
        // mac: `HOT_OPEN`: the pages this tracker found changed at
        // its last `k` takes and this one (from macbox 68188b2a: never a
        // descriptor heap's, which is synced many times a frame).
        let hot_k = hot_open();
        let hot = match hot_k {
            Some(k) if self.changed.5 != crate::nmt_pages::Kind::Heap => {
                self.streak(from / PAGE, to.div_ceil(PAGE), &pages, k)
            }
            _ => Vec::new(),
        };
        if pages.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut whole: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|&p| (p * PAGE).max(self.start) >= from && ((p + 1) * PAGE).min(self.end) <= to)
            .collect();
        // From notmytempo (`NMT_PAGES=copies`): a host copy's pages
        // in zero-copy memory that shaders may not write stay changed,
        // unguarded, and are copied at every take.
        if self.changed.3 && crate::nmt_pages::copies() {
            self.keep_zero_copy_open(&mut whole);
        }
        // From notmytempo (`NMT_COPIES=locks`): taken with the guard
        // lock shared if nothing is to be guarded (from macbox 60c3ac4c: every
        // page guarded already or left open, `HOT_OPEN`), else what
        // Windows says of the pages to guard, asked before the lock is taken
        // for writing.
        let asked = if crate::nmt_copies::locks() {
            match self.take_guarded(&whole, hot_k.is_some()) {
                Ok(()) => return split_runs(&pages, from, to, &[]),
                Err(asked) => asked,
            }
        } else {
            Vec::new()
        };
        // `WATCH_STRIPES`: the same, the protection calls outside the
        // guard lock.
        if stripes() {
            return self.take_split_striped(&pages, whole, &hot, hot_k.is_some(), &asked, from, to);
        }
        // Every address showing the same pages is guarded too. A write in
        // between marks them changed again; the copy, made after, has it.
        #[cfg(feature = "diagnostics")]
        let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
        // mac: counted, and with `NMT_COPIES` timed (`crate::nmt_copies`).
        let counting = crate::nmt_copies::counting();
        crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
        let asked_at = counting.then(std::time::Instant::now);
        let mut g = guards();
        let held_at = asked_at.map(|at| {
            crate::nmt_copies::add(crate::nmt_copies::C::WaitedUs, at.elapsed().as_micros() as u64);
            std::time::Instant::now()
        });
        // (Before this tracker's own lock: the armed check takes its
        // saved bytes' lock.) From notmytempo (`NMT_PAGES=views`): pages shown at many
        // addresses stay changed, unguarded, and so do their other mappings.
        if crate::nmt_pages::views() {
            let (rest, kept) = self.split_many_views(&g, &whole);
            whole = rest;
            crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept);
        }
        // mac: `HOT_OPEN`: pages kept open stay changed, unguarded
        // (from macbox 60c3ac4c before the other mappings are guarded: a page
        // that opens is given write access back with its other mappings, which
        // guarding them first would only undo).
        let opening = if hot_k.is_some() { keep_open(&mut g, &mut whole, &hot, None) } else { Vec::new() };
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        drop(waited);
        #[cfg(feature = "diagnostics")]
        let aliasing = Timed(std::time::Instant::now(), crate::copystat::C::AliasUs);
        let others = aliases(&g, &whole);
        let unguarded = guard_aliases(&mut g, &others, &asked);
        #[cfg(feature = "diagnostics")]
        drop(aliasing);
        whole.retain(|p| !unguarded.contains(p));
        let mut unmapped = Vec::new();
        // mac: the pages not guarded yet, for the count of those this take
        // guards (`NMT_PAGES`).
        let pages_counting = crate::nmt_pages::counting();
        let open_before: Vec<usize> =
            if pages_counting { whole.iter().copied().filter(|p| !g.protected.contains(p)).collect() } else { Vec::new() };
        // mac: counted (`METAL_REFRESH_WHO`; two loads without it).
        count_texture_take(&g, self.changed.5, &whole);
        let taken = protect_asked(&mut g, &whole, &mut unmapped, &asked);
        let newly: Vec<usize> = open_before.into_iter().filter(|p| g.protected.contains(p)).collect();
        for &page in &taken {
            changed.remove(&page);
            self.changed.taken(page);
        }
        set_dirty(self.changed.2, !changed.is_empty());
        drop(changed);
        // Pages opened now are changed in every tracker holding them (this
        // one's lock is free again), until they are closed: none of them
        // would see a write now.
        for p in opening {
            mark_changed(&mut g, p, p + 1, false);
        }
        drop(g);
        if let Some(at) = held_at {
            crate::nmt_copies::add(crate::nmt_copies::C::HeldUs, at.elapsed().as_micros() as u64);
            count_aliased(&taken);
        }
        if pages_counting && !newly.is_empty() {
            crate::nmt_pages::guarded(self.changed.5, newly.len() as u64, aliased_pages(&newly));
        }
        split_runs(&pages, from, to, &unmapped)
    }

    /// mac (`PREP_FLUSH`, `crate::prep_cut`): [`Tracked::take_split`]
    /// of many ranges of many trackers at once (`reqs`: tracker, from, to),
    /// in that order: the whole pages all of them take are guarded in one
    /// hold of the guard lock (every `HOLD_PAGES` pages at most), joined
    /// into runs across trackers, so that a page several copies hold is
    /// guarded once and pages next to each other of different copies in one
    /// protection call; each tracker then lets go of the pages that were
    /// guarded, as its own take would. The copies are made after, outside
    /// the lock: a write in between faults and marks them again, as one
    /// between a take and its copy always did.
    ///
    /// Only where nothing else decides per take ([`take_many_allowed`]).
    pub(crate) fn take_many(reqs: &[(&Tracked, usize, usize)]) -> Vec<(Runs, Runs)> {
        /// Pages guarded in one hold at most: a title thread's write fault
        /// waits for the hold.
        const HOLD_PAGES: usize = 1024;
        Self::take_many_held(reqs, HOLD_PAGES)
    }

    /// mac: [`Tracked::take_many`] with at most `hold_pages` pages guarded in one
    /// hold (macbox 25076a81 holds 128, for the Metal texture refresh:
    /// `crate::metal::texture`). From the same commit, with
    /// `NMT_COPIES=locks` each hold first looks under the guard lock's
    /// shared side: where every page and every page showing the same memory is
    /// guarded already the pages leave their trackers' changed sets there and
    /// the lock is not taken for writing, as in [`Tracked::take_guarded`]; else
    /// what Windows says of the pages not guarded yet is asked before the lock
    /// is taken for writing ([`ask_outside`]).
    pub(crate) fn take_many_held(reqs: &[(&Tracked, usize, usize)], hold_pages: usize) -> Vec<(Runs, Runs)> {
        // `WATCH_STRIPES`: the same pages taken, with no hold to size.
        if stripes() {
            return Self::take_many_striped(reqs);
        }
        let mut out: Vec<(Runs, Runs)> = Vec::with_capacity(reqs.len());
        // mac (`HOT_OPEN`, from macbox 60c3ac4c): the streaks of takes
        // made together count frames.
        let hot_k = hot_open();
        let frame = crate::frame::current();
        // Per request: its range in its tracker, its changed pages, the whole
        // pages of them to guard, and (`HOT_OPEN`) those found changed
        // in `k` frames in a row ([`Tracked::streak_recent_at`]).
        type Asked = (usize, usize, Vec<usize>, Vec<usize>, Vec<usize>);
        let mut asked: Vec<Asked> = Vec::with_capacity(reqs.len());
        for &(t, from, to) in reqs {
            let (from, to) = (from.max(t.start), to.min(t.end));
            if from >= to {
                asked.push((from, to, Vec::new(), Vec::new(), Vec::new()));
                continue;
            }
            let pages: Vec<usize> = {
                let changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
            };
            crate::hot_pages::taken(from / PAGE, to.div_ceil(PAGE), &pages);
            // From macbox 68188b2a: never a descriptor heap's pages.
            let hot = match hot_k {
                Some(k) if t.changed.5 != crate::nmt_pages::Kind::Heap => t.streak_recent_at(&pages, k, frame),
                _ => Vec::new(),
            };
            let whole: Vec<usize> = pages
                .iter()
                .copied()
                .filter(|&p| (p * PAGE).max(t.start) >= from && ((p + 1) * PAGE).min(t.end) <= to)
                .collect();
            asked.push((from, to, pages, whole, hot));
        }
        let mut unmapped: Vec<usize> = Vec::new();
        let use_locks = crate::nmt_copies::locks();
        let vetted = vetted_pages();
        let mut i = 0;
        while i < reqs.len() {
            // The requests of this hold.
            let first = i;
            let mut pages = 0;
            while i < reqs.len() && (i == first || pages + asked[i].3.len() <= hold_pages) {
                pages += asked[i].3.len();
                i += 1;
            }
            let mut all: Vec<usize> = asked[first..i].iter().flat_map(|a| a.3.iter().copied()).collect();
            if all.is_empty() {
                continue;
            }
            crate::prep_cut::add(crate::prep_cut::C::PagesAsked, all.len() as u64);
            all.sort_unstable();
            all.dedup();
            crate::prep_cut::add(crate::prep_cut::C::PagesJoined, all.len() as u64);
            let all_hot: Vec<usize> = if hot_k.is_some() {
                let mut h: Vec<usize> = asked[first..i].iter().flat_map(|a| a.4.iter().copied()).collect();
                h.sort_unstable();
                h.dedup();
                h
            } else {
                Vec::new()
            };
            let pre_asked = if use_locks {
                let mut unknown: Vec<usize> = {
                    let g = guards_read();
                    let guarded = |p: &usize| g.protected.contains(p);
                    let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
                    // mac (`HOT_OPEN`): a page left open stays so, and
                    // changed, until its `RECHECK`th take, which goes on to
                    // the lock for writing ([`keep_open`] guards it again).
                    let stays_open = |p: &usize| {
                        hot_k.is_some() && g.open.get(p).is_some_and(|t| t.load(Ordering::Relaxed) + 1 < RECHECK)
                    };
                    // From macbox 60c3ac4c: page by page, where the hold as a
                    // whole went on to the lock for writing before as soon as
                    // one page of it was not guarded: the pages guarded
                    // already (with every page showing the same memory, none
                    // of them with a write under way) leave their trackers'
                    // changed sets here, under the shared side, and only the
                    // rest goes on. A write fault on one of them waits for
                    // the lock for writing, so it lands after and marks it
                    // again, as for the whole hold before.
                    let mut read_taken: Vec<usize> = Vec::new();
                    let mut need_write: Vec<usize> = Vec::new();
                    if !OPENED.load(Ordering::Acquire) {
                        for &p in &all {
                            if stays_open(&p) {
                                if let Some(takes) = g.open.get(&p) {
                                    takes.fetch_add(1, Ordering::Relaxed);
                                    OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                                }
                            } else if all_hot.binary_search(&p).is_err()
                                && guarded(&p)
                                && !busy(&p)
                                && g.alias_of.get(&p).is_none_or(|o| o.iter().all(|a| guarded(a) && !busy(a)))
                            {
                                read_taken.push(p);
                            } else {
                                need_write.push(p);
                            }
                        }
                    } else {
                        need_write.extend_from_slice(&all);
                    }
                    if !read_taken.is_empty() {
                        // `all` is sorted, and so is what was picked from it.
                        debug_assert!(read_taken.is_sorted());
                        // mac: counted (`METAL_REFRESH_WHO`; two loads without it).
                        count_texture_take(&g, reqs[first].0.changed.5, &read_taken);
                        for (k, (_, _, _, whole, _)) in asked.iter().enumerate().take(i).skip(first) {
                            if whole.is_empty() || !whole.iter().any(|p| read_taken.binary_search(p).is_ok()) {
                                continue;
                            }
                            let t = reqs[k].0;
                            let mut changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                            for &page in whole {
                                if read_taken.binary_search(&page).is_ok() {
                                    changed.remove(&page);
                                    t.changed.taken(page);
                                }
                            }
                            set_dirty(t.changed.2, !changed.is_empty());
                        }
                    }
                    if need_write.is_empty() {
                        crate::nmt_copies::add(crate::nmt_copies::C::ReadTakes, 1);
                        continue;
                    }
                    all = need_write;
                    let need_ask = |p: &usize| !guarded(p) && !stays_open(p) && !(vetted && g.vetted.contains_key(p));
                    all.iter()
                        .copied()
                        .filter(|p| !stays_open(p))
                        .flat_map(|p| std::iter::once(p).chain(g.alias_of.get(&p).into_iter().flatten().copied()))
                        .filter(need_ask)
                        .collect()
                };
                crate::nmt_copies::add(crate::nmt_copies::C::SentOn, 1);
                unknown.sort_unstable();
                unknown.dedup();
                crate::nmt_copies::add(crate::nmt_copies::C::AskedOutside, unknown.len() as u64);
                ask_outside(&unknown)
            } else {
                Vec::new()
            };
            crate::prep_cut::add(crate::prep_cut::C::Holds, 1);
            crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
            let mut g = guards();
            // mac (`HOT_OPEN`): pages kept open stay changed, unguarded.
            let opening = if hot_k.is_some() { keep_open(&mut g, &mut all, &all_hot, None) } else { Vec::new() };
            let others = aliases(&g, &all);
            let unguarded = guard_aliases(&mut g, &others, &pre_asked);
            all.retain(|p| !unguarded.contains(p));
            // mac: counted (`METAL_REFRESH_WHO`; two loads without it).
            count_texture_take(&g, reqs[first].0.changed.5, &all);
            let taken = protect_asked(&mut g, &all, &mut unmapped, &pre_asked);
            // `protect_asked` goes through the pages in order.
            debug_assert!(taken.is_sorted());
            for (k, (_, _, _, whole, _)) in asked.iter().enumerate().take(i).skip(first) {
                if whole.is_empty() {
                    continue;
                }
                let t = reqs[k].0;
                let mut changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for page in whole.iter().copied().filter(|p| taken.binary_search(p).is_ok()) {
                    changed.remove(&page);
                    t.changed.taken(page);
                }
                set_dirty(t.changed.2, !changed.is_empty());
            }
            // Pages opened now are changed in every tracker holding them
            // (their trackers' locks are free again), until they are closed.
            for p in opening {
                mark_changed(&mut g, p, p + 1, false);
            }
            drop(g);
            if crate::nmt_copies::counting() {
                count_aliased(&taken);
            }
        }
        unmapped.sort_unstable();
        for (from, to, pages, whole, _) in asked {
            let mine: Vec<usize> = whole.into_iter().filter(|p| unmapped.binary_search(p).is_ok()).collect();
            out.push(split_runs(&pages, from, to, &mine));
        }
        out
    }

    /// From notmytempo gdkrt-fault-tracking.patch (`exclude_in_place`,
    /// `protect`: "untracked or in-place blocks stay dirty";
    /// `NMT_PAGES=copies`): of the whole pages `whole` (sorted) a
    /// host copy's take is about to guard, those in zero-copy memory are
    /// taken out: they stay in the changed set, so this take and every one
    /// after copies them, and no guard is set for this copy's sake (another
    /// tracker holding them guards them as before, and its faults mark this
    /// copy as ever).
    ///
    /// Theirs leaves memory the GPU reads in place unguarded; ours is the
    /// aliased regions (`crate::alias`), where a lookup gets the zero-copy
    /// buffer and a host copy is the exception, so the copies' bytes stay
    /// small (the `copies` line shows them).
    ///
    /// Ours: not a page shaders may write (armed). The copy-back keeps the
    /// title's bytes of a page found changed with nothing saved, so a page
    /// left open there would lose the shaders' writes; armed before the
    /// submission's take, such a page is guarded at it, as before
    /// (`HOT_OPEN` keeps the same rule).
    fn keep_zero_copy_open(&self, whole: &mut Vec<usize>) {
        let zero_copy = zero_copy_pages(whole);
        if zero_copy.is_empty() {
            return;
        }
        let kept: Vec<usize> = {
            let saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            zero_copy.into_iter().filter(|&p| !saved.armed(p)).collect()
        };
        if kept.is_empty() {
            return;
        }
        crate::nmt_pages::add(crate::nmt_pages::C::KeptCopies, kept.len() as u64);
        whole.retain(|p| kept.binary_search(p).is_err());
    }

    /// From notmytempo gdkrt-fault-tracking.patch (`MANY_VIEWS` in
    /// `protect`: a block shown at more than 64 addresses is not guarded;
    /// `NMT_PAGES=views`): of the whole pages `whole` (sorted) a
    /// take is about to guard, those shown at more than `MANY_VIEWS`
    /// addresses (the runtime's links, under the guard lock `g`) are taken
    /// out, with how many: they stay changed, so this take and every one
    /// after copies them, and neither they nor their other mappings are
    /// guarded for this tracker (a take of a page with many links guarded
    /// every one of them, and a write at any marked them all).
    ///
    /// Ours: not a page shaders may write (armed), as in
    /// [`Tracked::keep_zero_copy_open`].
    fn split_many_views(&self, g: &Guards, whole: &[usize]) -> (Vec<usize>, u64) {
        let many = |p: &usize| g.alias_of.get(p).is_some_and(|o| o.len() > crate::nmt_pages::MANY_VIEWS);
        if !whole.iter().any(many) {
            return (whole.to_vec(), 0);
        }
        let saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        let (kept, rest): (Vec<usize>, Vec<usize>) = whole.iter().partition(|&p| many(p) && !saved.armed(*p));
        (rest, kept.len() as u64)
    }

    /// From notmytempo gdkrt-recording-and-guards.patch (`guard`'s read
    /// side: a range its sets show settled needs no write lock, and what
    /// memory a range is is asked with no lock held): [`Tracked::take_split`]
    /// of the whole pages `whole` (sorted) under the guard lock shared,
    /// where every one of them and every page showing the same memory
    /// elsewhere is guarded already (marked through another address, by
    /// shaders or by a retake, never opened) and none has a write the
    /// guards do not see under way: they leave the changed set and no
    /// protection changes. A write fault on one waits for the lock for
    /// writing, so it lands after they left, and marks them again.
    ///
    /// Otherwise `Err` with what Windows says of the pages that would be
    /// guarded ([`RuntimeRegions::region`], by page), asked now with no lock
    /// held: under it every fault and every other take waited for those
    /// questions. Their answers change only when the runtime maps or unmaps
    /// the memory, which marks the pages changed again (as for
    /// `VETTED_PAGES`).
    ///
    /// Ours: no blocks opened by a fault under the lock may wait to be
    /// marked ([`OPENED`]): the next writer marks them, and until then a
    /// block can look guarded that is not.
    ///
    /// From macbox 60c3ac4c (`hot_on`: `HOT_OPEN` is set): a page left
    /// open counts as settled too, until its [`RECHECK`]th take: it stays
    /// changed and its take is counted here.
    fn take_guarded(&self, whole: &[usize], hot_on: bool) -> Result<(), Vec<(usize, Option<usize>)>> {
        use crate::nmt_copies::{C, add};
        if whole.is_empty() {
            // Only parts of pages: nothing to guard, nothing leaves the set.
            add(C::ReadTakes, 1);
            return Ok(());
        }
        let vetted = vetted_pages();
        let mut unknown: Vec<usize> = {
            let g = guards_read();
            // From notmytempo (`NMT_PAGES=views`): pages shown at
            // many addresses stay changed, unguarded.
            let kept;
            let whole = if crate::nmt_pages::views() {
                let (rest, many) = self.split_many_views(&g, whole);
                kept = many;
                rest
            } else {
                kept = 0;
                whole.to_vec()
            };
            let whole = &whole[..];
            let guarded = |p: &usize| g.protected.contains(p);
            let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
            let stays_open =
                |p: &usize| hot_on && g.open.get(p).is_some_and(|t| t.load(Ordering::Relaxed) + 1 < RECHECK);
            let all = !OPENED.load(Ordering::Acquire)
                && whole.iter().all(|p| {
                    stays_open(p)
                        || (guarded(p)
                            && !busy(p)
                            && g.alias_of.get(p).is_none_or(|o| o.iter().all(|a| guarded(a) && !busy(a))))
                });
            if all {
                // mac: counted (`METAL_REFRESH_WHO`; two loads without it).
                count_texture_take(&g, self.changed.5, whole);
                let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in whole {
                    if let Some(takes) = hot_on.then(|| g.open.get(&page)).flatten() {
                        takes.fetch_add(1, Ordering::Relaxed);
                        OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                    } else {
                        changed.remove(&page);
                        self.changed.taken(page);
                    }
                }
                set_dirty(self.changed.2, !changed.is_empty());
                add(C::ReadTakes, 1);
                crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept);
                return Ok(());
            }
            let unknown = |p: &usize| !guarded(p) && !stays_open(p) && !(vetted && g.vetted.contains_key(p));
            whole
                .iter()
                .copied()
                .filter(|p| !stays_open(p))
                .flat_map(|p| std::iter::once(p).chain(g.alias_of.get(&p).into_iter().flatten().copied()))
                .filter(unknown)
                .collect()
        };
        add(C::SentOn, 1);
        unknown.sort_unstable();
        unknown.dedup();
        add(C::AskedOutside, unknown.len() as u64);
        Err(ask_outside(&unknown))
    }

    /// Whether page `page` (a page number) changed since it was taken.
    pub(crate) fn changed(&self, page: usize) -> bool {
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&page)
    }

    /// The caller made pages (page numbers) of its copy equal to title
    /// memory itself (what shaders wrote went back): taken and guarded.
    pub(crate) fn taken(&self, pages: &[usize]) {
        if stripes() {
            self.taken_striped(pages);
            return;
        }
        let mut g = guards();
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        let others = aliases(&g, pages);
        let unguarded = guard_aliases(&mut g, &others, &[]);
        let pages: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|p| !unguarded.contains(p) && !g.open.contains_key(p))
            .collect();
        for page in protect(&mut g, &pages) {
            changed.remove(&page);
            self.changed.taken(page);
        }
        set_dirty(self.changed.2, !changed.is_empty());
    }

    /// Whether no page changed since it was taken: then [`Tracked::take`]
    /// finds nothing, and asking costs no lock. A write racing this answer
    /// is found by the next asking, as one racing a take.
    pub(crate) fn clean(&self) -> bool {
        clean_bit(self.changed.2)
    }

    /// The tracker's bit for [`clean_bit`], for callers that ask about
    /// many trackers at once without touching each (none: never clean).
    pub(crate) fn bit(&self) -> Option<u32> {
        self.changed.2
    }

    /// From ScarlettMac 4921b7e6: whether no page of `[from, to)` is in the
    /// changed set, so that [`Tracked::take`] of the range would find
    /// nothing (`SYNC_EPOCH`, `crate::shadow::Shadow::synced`). A
    /// page leaves the set only as a take guards it (or finds nothing
    /// mapped) or [`Tracked::taken`] guards it after a copy-back, and comes
    /// back at a fault, a [`writing`] (at its start and its end), a remap, a
    /// shader write to aliased memory ([`notify_written`]) or a [`retake`].
    /// One look at the set under its lock, as `take` looks; a write racing
    /// the answer is found by the next asking, as one racing a take.
    pub(crate) fn unchanged(&self, from: usize, to: usize) -> bool {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to || self.clean() {
            return true;
        }
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .range(from / PAGE..to.div_ceil(PAGE))
            .next()
            .is_none()
    }

    /// The parts of `[from, to)` that are not tracked (see
    /// [`Tracked::untracked`] field): to be copied whole at each use.
    pub(crate) fn untracked(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.untracked
            .iter()
            .map(|&(a, b)| (a.max(from), b.min(to)))
            .filter(|&(a, b)| a < b)
            .collect()
    }

    /// Shaders may write the copy's bytes `[from, to)` until [`Tracked::disarm`]:
    /// pages there written next after they were taken have their bytes kept
    /// first ([`Tracked::saved`]).
    pub(crate) fn arm(&self, from: usize, to: usize) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        // mac: pages shaders may write are guarded again (`HOT_OPEN`).
        if from < to && OPEN_PAGES.load(Ordering::Relaxed) > 0 {
            let mut g = guards();
            let (p0, p1) = (from / PAGE, to.div_ceil(PAGE));
            let mut open: Vec<usize> = g.open.range(p0..p1).map(|(&p, _)| p).collect();
            // From macbox 60c3ac4c: and the open pages showing the same memory.
            for (_, others) in g.alias_of.range(p0..p1) {
                for &a in others {
                    if g.open.contains_key(&a) {
                        open.push(a);
                    }
                }
            }
            for page in open {
                close(&mut g, page);
            }
        }
        if from < to {
            self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).arm(from / PAGE, to.div_ceil(PAGE));
        }
    }

    /// Page `page` (a page number) needs no saving any more: its copy-back
    /// is under way.
    pub(crate) fn unarm(&self, page: usize) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.armed(page) {
            saved.unarmed.insert(page);
        }
    }

    /// mac (`RELAY_DECLARE_ALL`): whether page `page` (a page
    /// number) has bytes saved ([`Tracked::saved`] without taking them).
    pub(crate) fn has_saved(&self, page: usize) -> bool {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.contains_key(&page)
    }

    /// No shader writes the copy any more: nothing is armed or kept.
    pub(crate) fn disarm(&self) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        saved.armed.clear();
        saved.unarmed.clear();
        saved.bytes.clear();
    }

    /// The bytes page `page` (a page number) held when it was first written
    /// since it was taken, if it was armed then (and so changed), with what
    /// the copy took of it since: the copy's bytes before the submission.
    pub(crate) fn saved(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page)
    }

    /// The copy took `bytes` at title address `from`: any saved bytes of pages
    /// it covers take them too, so marked copy-back neither takes a partial
    /// refresh for the GPU's nor drops a shader write back to the pre-fault byte.
    pub(crate) fn refreshed(&self, from: usize, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.bytes.is_empty() {
            return;
        }
        let to = from + bytes.len();
        for page in from / PAGE..to.div_ceil(PAGE) {
            if let Some(before) = saved.bytes.get_mut(&page) {
                let (a, b) = (from.max(page * PAGE), to.min((page + 1) * PAGE));
                before[a - page * PAGE..b - page * PAGE]
                    .copy_from_slice(&bytes[a - from..b - from]);
            }
        }
    }
}

/// Makes `pages` read-only where not already (in runs), and returns those
/// now guarded or with nothing mapped (taken either way); a page that is
/// mapped but cannot be guarded is left out (it stays changed).
fn protect(g: &mut Guards, pages: &[usize]) -> Vec<usize> {
    protect_noting(g, pages, &mut Vec::new())
}

/// [`protect`], also listing in `unmapped` the pages taken because nothing
/// is mapped there.
fn protect_noting(g: &mut Guards, pages: &[usize], unmapped_pages: &mut Vec<usize>) -> Vec<usize> {
    protect_asked(g, pages, unmapped_pages, &[])
}

/// [`protect_noting`], with `asked` (sorted by page): what Windows said of
/// some of the pages before the lock was taken (from notmytempo,
/// `NMT_COPIES=locks`, [`Tracked::take_guarded`]), not asked again.
fn protect_asked(
    g: &mut Guards,
    pages: &[usize],
    unmapped_pages: &mut Vec<usize>,
    asked: &[(usize, Option<usize>)],
) -> Vec<usize> {
    #[cfg(feature = "diagnostics")]
    let counted = |calls: u64, pages: u64| {
        crate::copystat::add(crate::copystat::C::ProtectCalls, calls);
        crate::copystat::add(crate::copystat::C::ProtectPages, pages);
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), crate::copystat::C::ProtectUs);
    let set = |from: usize, to: usize| {
        #[cfg(feature = "diagnostics")]
        counted(1, (to - from) as u64);
        #[cfg(test)]
        tests::PROTECTS.with(|n| n.set(n.get() + 1));
        let mut old = 0;
        // Before it is read-only: a fault that still finds it open writes
        // while it is open, ahead of the caller's copy.
        forget_opened(from, to);
        crate::memory_kinds::guarded(from * PAGE, to - from);
        // SAFETY: title memory; only its protection changes.
        timed_protect(|| unsafe { VirtualProtect((from * PAGE) as *const _, (to - from) * PAGE, PAGE_READONLY, &mut old) != 0 })
    };
    let unmapped = |page: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        n == 0 || info.State != MEM_COMMIT
    };
    let mut taken = Vec::with_capacity(pages.len());
    let busy = |page: usize| g.busy.iter().any(|&(a, b)| (a..b).contains(&page));
    let pages: Vec<usize> = pages.iter().copied().filter(|&p| !busy(p)).collect();
    // Only the runtime's GPU memory is guarded. A tracked range can start
    // in free or reserved memory and run on into the host's own pages: in
    // #50 that guarded the process heap's header, and a thread holding the
    // heap lock then faulted while another held `Guards` and allocated,
    // a deadlock. Pages left out stay changed, so they are copied whole.
    // Pages guarded already passed this check when they were guarded.
    // With each page, where its region is known to end: `VirtualProtect`
    // takes one view at a time under Wine, so a run that crossed two views
    // (the runtime's page mappings make one per page) failed and was then
    // guarded page by page, one call more than needed.
    let mut allowed = RuntimeRegions::default();
    // From 64bitMango 131721b7: asking costs up to three calls into Wine per
    // page of a physical-page view (one view a page) under this lock, which
    // the title's write faults wait for; what the answer depends on changes
    // only when the runtime maps or unmaps the memory (`VETTED_PAGES`).
    let vetted = vetted_pages();
    // Where the run of consecutive pages each page starts ends: a pool is
    // asked about once for the run (`WATCH_RUNS`).
    let mut run_ends = vec![0; pages.len()];
    for i in (0..pages.len()).rev() {
        run_ends[i] = match pages.get(i + 1) {
            Some(&next) if next == pages[i] + 1 => run_ends[i + 1],
            _ => pages[i] + 1,
        };
    }
    let (pages, ends): (Vec<usize>, Vec<usize>) = pages
        .into_iter()
        .zip(run_ends)
        .filter_map(|(p, run_end)| {
            if g.protected.contains(&p) {
                return Some((p, usize::MAX));
            }
            if vetted && let Some(&end) = g.vetted.get(&p) {
                TIMES[4].fetch_add(1, Ordering::Relaxed);
                return Some((p, end));
            }
            if let Ok(i) = asked.binary_search_by_key(&p, |&(q, _)| q) {
                return asked[i].1.map(|end| (p, end));
            }
            allowed.region(p, run_end).map(|end| (p, end))
        })
        .unzip();
    let mut i = 0;
    while i < pages.len() {
        if g.protected.contains(&pages[i]) {
            taken.push(pages[i]);
            i += 1;
            continue;
        }
        // A run of consecutive pages not guarded yet, in one region.
        let first = i;
        while i + 1 < pages.len()
            && pages[i + 1] == pages[i] + 1
            && pages[i + 1] < ends[first]
            && !g.protected.contains(&pages[i + 1])
        {
            i += 1;
        }
        let run = &pages[first..=i];
        let run_ends = &ends[first..=i];
        i += 1;
        if set(run[0], run[run.len() - 1] + 1) {
            g.protected.extend(run);
            taken.extend(run);
            if vetted {
                g.vetted.extend(run.iter().copied().zip(run_ends.iter().copied()));
            }
            continue;
        }
        for (&page, &end) in run.iter().zip(run_ends) {
            if set(page, page + 1) {
                g.protected.insert(page);
                taken.push(page);
                if vetted {
                    g.vetted.insert(page, end);
                }
            } else if unmapped(page) {
                taken.push(page);
                unmapped_pages.push(page);
            }
        }
    }
    taken
}

impl Tracked {
    /// `WATCH_STRIPES`: the rest of [`Tracked::take_split`] once the
    /// changed pages (`pages`), the whole pages of them to guard (`whole`,
    /// sorted) and what Windows said of some (`asked`) are known, with every
    /// protection call outside the guard lock: what stays open and which
    /// other mappings are not guarded yet is decided in one short hold of
    /// it, then those mappings and the pages are guarded stripe by stripe
    /// ([`protect_and_clear_by_stripe`]).
    #[allow(clippy::too_many_arguments)]
    fn take_split_striped(
        &self,
        pages: &[usize],
        mut whole: Vec<usize>,
        hot: &[usize],
        hot_on: bool,
        asked: &[(usize, Option<usize>)],
        from: usize,
        to: usize,
    ) -> (Runs, Runs) {
        // mac: counted, and with `NMT_COPIES` timed (`crate::nmt_copies`).
        let counting = crate::nmt_copies::counting();
        crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
        let asked_at = counting.then(std::time::Instant::now);
        let (opening, to_open, alias_pages) = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let mut g = guards();
            #[cfg(feature = "diagnostics")]
            drop(waited);
            if crate::nmt_pages::views() {
                let (rest, kept) = self.split_many_views(&g, &whole);
                whole = rest;
                crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept);
            }
            // mac: `HOT_OPEN`: pages kept open stay changed, unguarded.
            let mut to_open = Vec::new();
            let opening =
                if hot_on { keep_open(&mut g, &mut whole, hot, Some(&mut to_open)) } else { Vec::new() };
            to_open.sort_unstable();
            to_open.dedup();
            let mut alias_pages: Vec<usize> = whole
                .iter()
                .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                .filter(|a| !g.protected.contains(a))
                .collect();
            alias_pages.sort_unstable();
            alias_pages.dedup();
            // mac: counted (`METAL_REFRESH_WHO`; two loads without it).
            count_texture_take(&g, self.changed.5, &whole);
            (opening, to_open, alias_pages)
        };
        let held_at = asked_at.map(|at| {
            crate::nmt_copies::add(crate::nmt_copies::C::WaitedUs, at.elapsed().as_micros() as u64);
            std::time::Instant::now()
        });
        open_pages_by_stripe(&to_open, false, false);
        if !opening.is_empty() {
            // Pages opened now are changed in every tracker holding them,
            // until they are closed: none of them would see a write now.
            let mut g = guards();
            for p in opening {
                mark_changed(&mut g, p, p + 1, false);
            }
        }
        // Every address showing the same pages is guarded too, first.
        let mut alias_unmapped = Vec::new();
        if !alias_pages.is_empty() {
            #[cfg(feature = "diagnostics")]
            let aliasing = Timed(std::time::Instant::now(), crate::copystat::C::AliasUs);
            let _ = protect_pages_by_stripe(&alias_pages, asked, &mut alias_unmapped);
            alias_unmapped.sort_unstable();
            #[cfg(feature = "diagnostics")]
            drop(aliasing);
        }
        let mut unmapped = Vec::new();
        // mac: the pages this take guards (`NMT_PAGES`).
        let pages_counting = crate::nmt_pages::counting();
        let mut newly = Vec::new();
        let taken = protect_and_clear_by_stripe(
            &whole,
            asked,
            &alias_unmapped,
            &mut unmapped,
            if pages_counting { Some(&mut newly) } else { None },
            |taken| {
                let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in taken {
                    changed.remove(&page);
                    self.changed.taken(page);
                }
                set_dirty(self.changed.2, !changed.is_empty());
            },
        );
        if let Some(at) = held_at {
            crate::nmt_copies::add(crate::nmt_copies::C::HeldUs, at.elapsed().as_micros() as u64);
            count_aliased(&taken);
        }
        if pages_counting && !newly.is_empty() {
            crate::nmt_pages::guarded(self.changed.5, newly.len() as u64, aliased_pages(&newly));
        }
        split_runs(pages, from, to, &unmapped)
    }

    /// `WATCH_STRIPES` (from macbox 68188b2a): [`Tracked::take_many_held`]
    /// with every protection call outside the guard lock. The whole pages all
    /// the requests take are put in order once, each once, and guarded stripe
    /// by stripe ([`protect_and_clear_by_stripe`]), pages next to each other
    /// of different trackers in one protection call; each tracker lets go of
    /// its pages as their stripe is done. There is no hold of the guard lock
    /// to size: it is held for a stripe's bookkeeping only, twice a stripe.
    fn take_many_striped(reqs: &[(&Tracked, usize, usize)]) -> Vec<(Runs, Runs)> {
        let mut out: Vec<(Runs, Runs)> = Vec::with_capacity(reqs.len());
        let hot_k = hot_open();
        let frame = crate::frame::current();
        // Per request: its range in its tracker, its changed pages, and the
        // whole pages of them to guard.
        let mut asked: Vec<(usize, usize, Vec<usize>, Vec<usize>)> = Vec::with_capacity(reqs.len());
        // (page, request) for every whole page a request takes.
        let mut page_reqs: Vec<(usize, usize)> = Vec::new();
        let mut all_hot: Vec<usize> = Vec::new();
        for (req, &(t, from, to)) in reqs.iter().enumerate() {
            let (from, to) = (from.max(t.start), to.min(t.end));
            if from >= to {
                asked.push((from, to, Vec::new(), Vec::new()));
                continue;
            }
            let pages: Vec<usize> = {
                let changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
            };
            crate::hot_pages::taken(from / PAGE, to.div_ceil(PAGE), &pages);
            if let Some(k) = hot_k
                && t.changed.5 != crate::nmt_pages::Kind::Heap
            {
                all_hot.extend(t.streak_recent_at(&pages, k, frame));
            }
            let whole: Vec<usize> = pages
                .iter()
                .copied()
                .filter(|&p| (p * PAGE).max(t.start) >= from && ((p + 1) * PAGE).min(t.end) <= to)
                .collect();
            page_reqs.extend(whole.iter().map(|&p| (p, req)));
            asked.push((from, to, pages, whole));
        }
        let mut unmapped: Vec<usize> = Vec::new();
        if !page_reqs.is_empty() {
            crate::prep_cut::add(crate::prep_cut::C::PagesAsked, page_reqs.len() as u64);
            page_reqs.sort_unstable();
            let mut all_pages: Vec<usize> = Vec::with_capacity(page_reqs.len());
            for &(p, _) in &page_reqs {
                if all_pages.last().copied() != Some(p) {
                    all_pages.push(p);
                }
            }
            crate::prep_cut::add(crate::prep_cut::C::PagesJoined, all_pages.len() as u64);
            all_hot.sort_unstable();
            all_hot.dedup();
            // The kind counted for (`METAL_REFRESH_WHO`): the first request's.
            let kind = reqs[0].0.changed.5;
            // The pages `taken` (sorted) leave the changed sets of the
            // trackers whose requests asked for them, each tracker's lock
            // taken once a request.
            let mut per_req: Vec<(usize, usize)> = Vec::new();
            let mut clear_taken = |taken: &[usize]| {
                per_req.clear();
                for &p in taken {
                    let mut at = page_reqs.partition_point(|&(q, _)| q < p);
                    while at < page_reqs.len() && page_reqs[at].0 == p {
                        per_req.push((page_reqs[at].1, p));
                        at += 1;
                    }
                }
                per_req.sort_unstable();
                let mut a = 0usize;
                while a < per_req.len() {
                    let req = per_req[a].0;
                    let mut b = a + 1;
                    while b < per_req.len() && per_req[b].0 == req {
                        b += 1;
                    }
                    let t = reqs[req].0;
                    let mut changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                    for &(_, page) in &per_req[a..b] {
                        changed.remove(&page);
                        t.changed.taken(page);
                    }
                    set_dirty(t.changed.2, !changed.is_empty());
                    drop(changed);
                    a = b;
                }
            };
            let use_locks = crate::nmt_copies::locks();
            let vetted = vetted_pages();
            // With `NMT_COPIES=locks`, first under the guard lock's
            // shared side, as in `take_many_held`: the pages guarded already
            // leave their trackers there, and what Windows says of the rest
            // is asked with no lock held.
            let (mut need_write, pre_asked): (Vec<usize>, Vec<(usize, Option<usize>)>) = if use_locks {
                let (need_write, mut unknown): (Vec<usize>, Vec<usize>) = {
                    let g = guards_read();
                    let guarded = |p: &usize| g.protected.contains(p);
                    let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
                    let stays_open = |p: &usize| {
                        hot_k.is_some() && g.open.get(p).is_some_and(|t| t.load(Ordering::Relaxed) + 1 < RECHECK)
                    };
                    let mut read_taken: Vec<usize> = Vec::new();
                    let mut need_write: Vec<usize> = Vec::new();
                    if !OPENED.load(Ordering::Acquire) {
                        for &p in &all_pages {
                            if stays_open(&p) {
                                if let Some(takes) = g.open.get(&p) {
                                    takes.fetch_add(1, Ordering::Relaxed);
                                    OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                                }
                            } else if all_hot.binary_search(&p).is_err()
                                && guarded(&p)
                                && !busy(&p)
                                && g.alias_of.get(&p).is_none_or(|o| o.iter().all(|a| guarded(a) && !busy(a)))
                            {
                                read_taken.push(p);
                            } else {
                                need_write.push(p);
                            }
                        }
                    } else {
                        need_write.extend_from_slice(&all_pages);
                    }
                    if !read_taken.is_empty() {
                        // mac: counted (`METAL_REFRESH_WHO`; two loads without it).
                        count_texture_take(&g, kind, &read_taken);
                        clear_taken(&read_taken);
                    }
                    if need_write.is_empty() {
                        crate::nmt_copies::add(crate::nmt_copies::C::ReadTakes, 1);
                        (Vec::new(), Vec::new())
                    } else {
                        let need_ask =
                            |p: &usize| !guarded(p) && !stays_open(p) && !(vetted && g.vetted.contains_key(p));
                        let unknown: Vec<usize> = need_write
                            .iter()
                            .copied()
                            .filter(|p| !stays_open(p))
                            .flat_map(|p| std::iter::once(p).chain(g.alias_of.get(&p).into_iter().flatten().copied()))
                            .filter(need_ask)
                            .collect();
                        (need_write, unknown)
                    }
                };
                if need_write.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    crate::nmt_copies::add(crate::nmt_copies::C::SentOn, 1);
                    unknown.sort_unstable();
                    unknown.dedup();
                    crate::nmt_copies::add(crate::nmt_copies::C::AskedOutside, unknown.len() as u64);
                    (need_write, ask_outside(&unknown))
                }
            } else {
                (all_pages, Vec::new())
            };
            if !need_write.is_empty() {
                // One short hold of the guard lock: what stays open
                // (`HOT_OPEN`) and the other mappings not guarded yet.
                let (opening, to_open, alias_pages) = {
                    let mut g = guards();
                    let mut to_open = Vec::new();
                    let opening = if hot_k.is_some() {
                        keep_open(&mut g, &mut need_write, &all_hot, Some(&mut to_open))
                    } else {
                        Vec::new()
                    };
                    to_open.sort_unstable();
                    to_open.dedup();
                    let mut alias_pages: Vec<usize> = need_write
                        .iter()
                        .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                        .filter(|a| !g.protected.contains(a))
                        .collect();
                    alias_pages.sort_unstable();
                    alias_pages.dedup();
                    // mac: counted (`METAL_REFRESH_WHO`; two loads without it).
                    count_texture_take(&g, kind, &need_write);
                    (opening, to_open, alias_pages)
                };
                open_pages_by_stripe(&to_open, false, false);
                if !opening.is_empty() {
                    let mut g = guards();
                    for p in opening {
                        mark_changed(&mut g, p, p + 1, false);
                    }
                }
                let mut alias_unmapped = Vec::new();
                if !alias_pages.is_empty() {
                    let _ = protect_pages_by_stripe(&alias_pages, &pre_asked, &mut alias_unmapped);
                    alias_unmapped.sort_unstable();
                }
                let taken = protect_and_clear_by_stripe(
                    &need_write,
                    &pre_asked,
                    &alias_unmapped,
                    &mut unmapped,
                    None,
                    |taken| {
                        crate::prep_cut::add(crate::prep_cut::C::Holds, 1);
                        crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
                        clear_taken(taken);
                    },
                );
                if crate::nmt_copies::counting() {
                    count_aliased(&taken);
                }
            }
        }
        unmapped.sort_unstable();
        unmapped.dedup();
        for (from, to, pages, whole) in asked {
            let mine: Vec<usize> = whole.into_iter().filter(|p| unmapped.binary_search(p).is_ok()).collect();
            out.push(split_runs(&pages, from, to, &mine));
        }
        out
    }

    /// `WATCH_STRIPES`: [`Tracked::taken`] with the protection calls
    /// outside the guard lock.
    fn taken_striped(&self, pages: &[usize]) {
        if pages.is_empty() {
            return;
        }
        let mut sorted: Vec<usize> = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let (target, alias_pages) = {
            let g = guards_read();
            let target: Vec<usize> = sorted.into_iter().filter(|p| !g.open.contains_key(p)).collect();
            let mut alias_pages: Vec<usize> = target
                .iter()
                .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                .filter(|a| !g.protected.contains(a))
                .collect();
            alias_pages.sort_unstable();
            alias_pages.dedup();
            (target, alias_pages)
        };
        let mut alias_unmapped = Vec::new();
        if !alias_pages.is_empty() {
            let _ = protect_pages_by_stripe(&alias_pages, &[], &mut alias_unmapped);
            alias_unmapped.sort_unstable();
        }
        let _ = protect_and_clear_by_stripe(&target, &[], &alias_unmapped, &mut Vec::new(), None, |taken| {
            let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            for &page in taken {
                changed.remove(&page);
                self.changed.taken(page);
            }
            set_dirty(self.changed.2, !changed.is_empty());
        });
    }
}

/// `WATCH_STRIPES`: [`title_memory_aliased`] with the protection
/// calls outside the guard lock: the links are made under it, then the new
/// mapping is guarded under its stripe's lock if the page is guarded
/// elsewhere.
fn title_memory_aliased_striped(at: usize, others: &[usize]) {
    let page = at / PAGE;
    let need_protect = {
        let mut g = guards();
        // mac: a page shown twice is guarded again (`HOT_OPEN`).
        for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
            if g.open.contains_key(&p) {
                close(&mut g, p);
            }
        }
        for &other in others {
            for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
                let links = g.alias_of.entry(x).or_default();
                if !links.contains(&y) {
                    links.push(y);
                    // mac: under the guard lock, so that a reader of the links
                    // that saw this count saw the links before it.
                    LINKS_MADE.fetch_add(1, std::sync::atomic::Ordering::Release);
                }
            }
        }
        others.iter().any(|&o| g.protected.contains(&(o / PAGE)))
    };
    // If the new mapping cannot be guarded (a write the guards do not see is
    // under way through it), the page is changed; its bytes now may hold that
    // write already, so nothing is saved of them.
    if need_protect && protect_pages_by_stripe(&[page], &[], &mut Vec::new()).is_empty() {
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
        {
            let mut g = guards();
            mark_changed_with_aliases(&mut g, page, page + 1, false);
        }
        open_pages_by_stripe(&[page], true, false);
    }
}

/// `WATCH_STRIPES`: write access back to the blocks `[first, last)`,
/// with no lock of ours taken here: the caller holds the stripe lock of
/// every one of them and took them out of `protected` already.
fn protect_rw_raw(first: usize, last: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if first >= last {
        return;
    }
    let mut old = 0;
    if last - first == 1 {
        // SAFETY: a block we made read-only (failing harmlessly if it is gone).
        timed_protect(|| unsafe { VirtualProtect((first * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) } != 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::OpenPages, 1);
        return;
    }
    // SAFETY: blocks we made read-only.
    let whole = timed_protect(|| unsafe {
        VirtualProtect((first * PAGE) as *const _, (last - first) * PAGE, PAGE_READWRITE, &mut old)
    } != 0);
    if !whole {
        // A run across two views fails, and goes block by block.
        for page in first..last {
            // SAFETY: a block we made read-only (failing harmlessly if it is gone).
            timed_protect(|| unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) } != 0);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, (last - first) as u64);
}

/// `WATCH_STRIPES`: [`protect_rw_raw`] of `pages` (sorted, of one
/// stripe), a call for each run of consecutive blocks.
fn protect_rw_runs(pages: &[usize]) {
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 1 {
            j += 1;
        }
        protect_rw_raw(pages[i], pages[j - 1] + 1);
        i = j;
    }
}

/// `WATCH_STRIPES`: `pages` (sorted, each once) by stripe lock
/// ([`page_stripe`]), in order within each.
fn group_by_stripe(pages: &[usize]) -> Vec<(usize, Vec<usize>)> {
    let mut by: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let s = page_stripe(pages[i]);
        let mut j = i + 1;
        while j < pages.len() && page_stripe(pages[j]) == s {
            j += 1;
        }
        if let Some(slot) = by.iter_mut().find(|(k, _)| *k == s) {
            slot.1.extend_from_slice(&pages[i..j]);
        } else {
            by.push((s, pages[i..j].to_vec()));
        }
        i = j;
    }
    by
}

/// `WATCH_STRIPES`: [`open_free_pages`] with the protection calls
/// outside the guard lock. Called with no lock held, after the trackers let
/// go of `free` (sorted, each once): a page a new tracker holds since is
/// left alone.
fn open_free_pages_by_stripe(free: &[usize]) {
    for (stripe, spages) in group_by_stripe(free) {
        let _stripe = page_lock(stripe);
        let to_open: Vec<usize> = {
            let mut g = guards();
            let mut out = Vec::new();
            for &page in &spages {
                if g.holders.contains_key(&page) {
                    continue;
                }
                let watched_elsewhere =
                    g.alias_of.get(&page).is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
                if !watched_elsewhere {
                    g.vetted.remove(&page);
                    // Nobody's any more: what is there next is not known open.
                    forget_opened(page, page + 1);
                    if g.protected.remove(&page) {
                        out.push(page);
                    }
                }
            }
            out
        };
        protect_rw_runs(&to_open);
    }
}

/// `WATCH_STRIPES`: write access back to those of `pages` (sorted,
/// each once) that are guarded, the protection calls outside the guard lock.
/// Called with no lock held. With `remark`, a page found guarded is marked
/// changed (with the pages showing the same memory) as it leaves
/// `protected`: a take that guarded it since the caller marked it took it
/// out of its trackers' sets.
fn open_pages_by_stripe(pages: &[usize], remark: bool, save: bool) {
    for (stripe, spages) in group_by_stripe(pages) {
        let _stripe = page_lock(stripe);
        let to_open: Vec<usize> = {
            let mut g = guards();
            let mut out = Vec::new();
            for &page in &spages {
                if g.protected.remove(&page) {
                    if remark {
                        mark_changed_with_aliases(&mut g, page, page + 1, save);
                    }
                    out.push(page);
                }
            }
            out
        };
        protect_rw_runs(&to_open);
    }
}

/// `WATCH_STRIPES`: write access back to every guarded block of
/// `ranges` (pages `[first, last)` each), the protection calls outside the
/// guard lock. Called with no lock held, after the caller marked the ranges
/// changed under the guard lock: each stripe the ranges touch is locked in
/// turn, so that a fault's or a take's protection call under way there is
/// over, and what is (still, or again) guarded of the ranges in it is marked
/// changed once more as it leaves `protected` (a take that began before the
/// caller's mark may have taken it since). With `clear_vetted` (a remap),
/// what such a take noted of the memory since is forgotten too.
fn open_ranges_by_stripe(ranges: &[(usize, usize)], save: bool, clear_vetted: bool) {
    let mut stripe_mask = 0u64;
    for &(first, last) in ranges {
        if first >= last {
            continue;
        }
        let s0 = first >> PAGE_STRIPE_SHIFT;
        let s1 = (last - 1) >> PAGE_STRIPE_SHIFT;
        if s1 - s0 >= PAGE_STRIPES {
            stripe_mask = u64::MAX;
            break;
        }
        for s in s0..=s1 {
            stripe_mask |= 1u64 << (s & (PAGE_STRIPES - 1));
        }
    }
    while stripe_mask != 0 {
        let s = stripe_mask.trailing_zeros() as usize;
        stripe_mask &= stripe_mask - 1;
        let _stripe = page_lock(s);
        let to_open: Vec<usize> = {
            let mut g = guards();
            let mut out = Vec::new();
            for &(first, last) in ranges {
                if first >= last {
                    continue;
                }
                out.extend(g.protected.range(first..last).copied().filter(|&p| page_stripe(p) == s));
                if clear_vetted {
                    let stale: Vec<usize> =
                        g.vetted.range(first..last).map(|(&p, _)| p).filter(|&p| page_stripe(p) == s).collect();
                    for p in stale {
                        g.vetted.remove(&p);
                        forget_opened(p, p + 1);
                    }
                }
            }
            out.sort_unstable();
            out.dedup();
            for &p in &out {
                g.protected.remove(&p);
                mark_changed_with_aliases(&mut g, p, p + 1, save);
            }
            out
        };
        protect_rw_runs(&to_open);
    }
}

/// `WATCH_STRIPES`: makes the blocks of `to_guard` (sorted, of one
/// stripe whose lock the caller holds; each with the page its region is
/// known to end before) read-only, with no lock of ours taken here: a call
/// for each run of consecutive blocks in one region, then block by block
/// where that fails, as [`protect_asked`]. Those made read-only, and those
/// with nothing mapped.
fn protect_ro_runs(to_guard: &[(usize, usize)]) -> (Vec<(usize, usize)>, Vec<usize>) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    let counted = |calls: u64, pages: u64| {
        crate::copystat::add(crate::copystat::C::ProtectCalls, calls);
        crate::copystat::add(crate::copystat::C::ProtectPages, pages);
    };
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), crate::copystat::C::ProtectUs);
    let set = |from: usize, to: usize| {
        #[cfg(feature = "diagnostics")]
        counted(1, (to - from) as u64);
        #[cfg(test)]
        tests::PROTECTS.with(|n| n.set(n.get() + 1));
        let mut old = 0;
        // Before it is read-only, as in `protect_asked`.
        forget_opened(from, to);
        crate::memory_kinds::guarded(from * PAGE, to - from);
        // SAFETY: title memory; only its protection changes.
        timed_protect(|| unsafe {
            VirtualProtect((from * PAGE) as *const _, (to - from) * PAGE, PAGE_READONLY, &mut old) != 0
        })
    };
    let is_unmapped = |page: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        n == 0 || info.State != MEM_COMMIT
    };
    let mut succeeded = Vec::with_capacity(to_guard.len());
    let mut unmapped = Vec::new();
    let mut i = 0usize;
    while i < to_guard.len() {
        let first = i;
        let end_bound = to_guard[first].1;
        while i + 1 < to_guard.len() && to_guard[i + 1].0 == to_guard[i].0 + 1 && to_guard[i + 1].0 < end_bound {
            i += 1;
        }
        let run = &to_guard[first..=i];
        i += 1;
        if set(run[0].0, run[run.len() - 1].0 + 1) {
            succeeded.extend_from_slice(run);
            continue;
        }
        for &(page, end) in run {
            if set(page, page + 1) {
                succeeded.push((page, end));
            } else if is_unmapped(page) {
                unmapped.push(page);
            }
        }
    }
    (succeeded, unmapped)
}

/// `WATCH_STRIPES`: of `spages` (sorted, of one stripe whose lock the
/// caller holds), under the guard lock `g`: those guarded already, and those
/// to make read-only, each with the page its region is known to end before
/// (what [`protect_asked`] decides before its protection calls: not a page
/// with a write under way, not memory that is not the runtime's). With
/// `check_aliases`, not a page with another mapping that is neither guarded
/// nor known to have nothing mapped (`alias_unmapped`, sorted), or busy.
/// Nothing is put in `protected` here: only once the block is read-only
/// may a take under the lock's shared side find it there.
fn plan_stripe_protect(
    g: &Guards,
    spages: &[usize],
    asked: &[(usize, Option<usize>)],
    check_aliases: bool,
    alias_unmapped: &[usize],
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let vetted = vetted_pages();
    let mut allowed = RuntimeRegions::default();
    let busy = |page: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(page));
    let mut eligible = Vec::with_capacity(spages.len());
    for &p in spages {
        if busy(&p) {
            continue;
        }
        if check_aliases
            && g.alias_of.get(&p).is_some_and(|o| {
                o.iter().any(|a| (!g.protected.contains(a) && alias_unmapped.binary_search(a).is_err()) || busy(a))
            })
        {
            continue;
        }
        eligible.push(p);
    }
    // Where the run of consecutive pages each page starts ends
    // (`WATCH_RUNS`), as in `protect_asked`.
    let mut run_ends = vec![0; eligible.len()];
    for i in (0..eligible.len()).rev() {
        run_ends[i] = match eligible.get(i + 1) {
            Some(&next) if next == eligible[i] + 1 => run_ends[i + 1],
            _ => eligible[i] + 1,
        };
    }
    let mut already = Vec::new();
    let mut to_guard = Vec::new();
    for (p, run_end) in eligible.into_iter().zip(run_ends) {
        if g.protected.contains(&p) {
            already.push(p);
            continue;
        }
        let region_end = if vetted && let Some(&end) = g.vetted.get(&p) {
            TIMES[4].fetch_add(1, Ordering::Relaxed);
            Some(end)
        } else if let Ok(i) = asked.binary_search_by_key(&p, |&(q, _)| q) {
            asked[i].1
        } else {
            allowed.region(p, run_end)
        };
        if let Some(end) = region_end {
            to_guard.push((p, end));
        }
    }
    (already, to_guard)
}

/// `WATCH_STRIPES`: [`protect_asked`] of `pages` (sorted, each once)
/// with the protection calls outside the guard lock, a stripe at a time.
/// Called with no lock held. Those now guarded or with nothing mapped, in
/// order; the latter listed in `unmapped_pages` too.
fn protect_pages_by_stripe(
    pages: &[usize],
    asked: &[(usize, Option<usize>)],
    unmapped_pages: &mut Vec<usize>,
) -> Vec<usize> {
    if pages.is_empty() {
        return Vec::new();
    }
    let vetted = vetted_pages();
    let mut taken = Vec::with_capacity(pages.len());
    for (stripe, spages) in group_by_stripe(pages) {
        let _stripe = page_lock(stripe);
        let (already, to_guard) = {
            let g = guards();
            plan_stripe_protect(&g, &spages, asked, false, &[])
        };
        taken.extend(already);
        if to_guard.is_empty() {
            continue;
        }
        let seq = OPENED_SEQ.load(Ordering::Acquire);
        let (succeeded, unmapped_local) = protect_ro_runs(&to_guard);
        if !succeeded.is_empty() {
            let mut g = guards();
            // A fault under a lock of the watch gave write access back to
            // some block meanwhile: only blocks still read-only are guarded.
            let opened_raced = OPENED_SEQ.load(Ordering::Acquire) != seq;
            for &(p, end) in &succeeded {
                if !opened_raced || read_only(p * PAGE) {
                    g.protected.insert(p);
                    if vetted {
                        g.vetted.insert(p, end);
                    }
                    taken.push(p);
                }
            }
        }
        taken.extend(unmapped_local.iter().copied());
        unmapped_pages.extend(unmapped_local);
    }
    taken.sort_unstable();
    taken
}

/// `WATCH_STRIPES`: a take's guarding of `pages` (sorted, each once)
/// with the protection calls outside the guard lock, a stripe at a time.
/// Called with no lock held, after the pages' other mappings were guarded
/// ([`protect_pages_by_stripe`]; `alias_unmapped`, sorted: those of them
/// with nothing mapped). Per stripe, under its lock: what to guard is
/// decided under the guard lock ([`plan_stripe_protect`]), the blocks are
/// made read-only with the guard lock free, and under it again they are put
/// in `protected` and `on_taken` is told the stripe's pages taken (sorted:
/// guarded, or nothing mapped), to take them out of the trackers' sets: only
/// those still guarded then, with no write under way and every other
/// mapping guarded (a fault or a kernel write that came in between leaves
/// its page changed). A write to a block once it is read-only faults and
/// waits for the stripe's lock, so it marks the page after `on_taken`; one
/// that landed before is in the bytes the caller copies after. Returns all
/// the pages taken, in order; `newly_out` gets those this call guarded.
fn protect_and_clear_by_stripe(
    pages: &[usize],
    asked: &[(usize, Option<usize>)],
    alias_unmapped: &[usize],
    unmapped_pages: &mut Vec<usize>,
    mut newly_out: Option<&mut Vec<usize>>,
    mut on_taken: impl FnMut(&[usize]),
) -> Vec<usize> {
    if pages.is_empty() {
        return Vec::new();
    }
    let vetted = vetted_pages();
    let mut all_taken = Vec::with_capacity(pages.len());
    for (stripe, spages) in group_by_stripe(pages) {
        let _stripe = page_lock(stripe);
        let (already, to_guard) = {
            let g = guards();
            let (already, to_guard) = plan_stripe_protect(&g, &spages, asked, true, alias_unmapped);
            if to_guard.is_empty() {
                // Nothing to make read-only: taken in this one hold.
                if !already.is_empty() {
                    on_taken(&already);
                }
                all_taken.extend(already);
                continue;
            }
            (already, to_guard)
        };
        let seq = OPENED_SEQ.load(Ordering::Acquire);
        let (succeeded, unmapped_local) = protect_ro_runs(&to_guard);
        let mut stripe_taken: Vec<usize> = Vec::with_capacity(already.len() + succeeded.len() + unmapped_local.len());
        stripe_taken.extend(already);
        stripe_taken.extend(unmapped_local.iter().copied());
        {
            let mut g = guards();
            let opened_raced = OPENED_SEQ.load(Ordering::Acquire) != seq;
            for &(p, end) in &succeeded {
                if !opened_raced || read_only(p * PAGE) {
                    g.protected.insert(p);
                    if vetted {
                        g.vetted.insert(p, end);
                    }
                    stripe_taken.push(p);
                }
            }
            stripe_taken.sort_unstable();
            let busy = |page: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(page));
            stripe_taken.retain(|p| {
                (g.protected.contains(p) || unmapped_local.binary_search(p).is_ok())
                    && !busy(p)
                    && g.alias_of.get(p).is_none_or(|o| {
                        o.iter()
                            .all(|a| (g.protected.contains(a) || alias_unmapped.binary_search(a).is_ok()) && !busy(a))
                    })
            });
            if !stripe_taken.is_empty() {
                on_taken(&stripe_taken);
            }
        }
        if let Some(newly) = newly_out.as_deref_mut() {
            newly.extend(succeeded.iter().map(|&(p, _)| p).filter(|p| stripe_taken.binary_search(p).is_ok()));
        }
        all_taken.extend(stripe_taken);
        unmapped_pages.extend(unmapped_local);
    }
    all_taken.sort_unstable();
    all_taken
}

/// `WATCH_STRIPES`: [`changed`] without its protection calls: marks
/// `[first, last)` and the pages showing the same memory elsewhere changed
/// in every tracker holding them, under the guard lock `g`. The caller gives
/// write access back outside it (a stripe's holder took the page out of
/// `protected` first, or [`open_ranges_by_stripe`] follows).
fn mark_changed_with_aliases(g: &mut Guards, first: usize, last: usize, save: bool) {
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    #[cfg(feature = "diagnostics")]
    {
        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
    }
    mark_changed(g, first, last, save);
    for page in others {
        mark_changed(g, page, page + 1, save);
    }
}

/// Which pages are the runtime's GPU memory ([`runtime_memory`]), asked
/// once per memory region: a region shares its state, type and write watch.
#[derive(Default)]
struct RuntimeRegions {
    /// The last region asked about: its pages and whether it is runtime
    /// memory.
    last: Option<(usize, usize, bool)>,
}

impl RuntimeRegions {
    /// If `page` is the runtime's GPU memory, the page its region is known
    /// to end before (`usize::MAX` for a pool, whose end is not asked).
    /// `run_end`: where the run of consecutive pages asked about from `page`
    /// on ends.
    fn region(&mut self, page: usize, run_end: usize) -> Option<usize> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        if let Some((a, b, yes)) = self.last
            && (a..b).contains(&page)
        {
            return yes.then_some(b);
        }
        if let Some(res_end) = metal_physical_reservation_end(page * PAGE) {
            let b = (res_end / PAGE).max(page + 1);
            self.last = Some((page, b, true));
            return Some(b);
        }
        // mac: one lookup for the whole run when one pool holds all of it
        // (`WATCH_RUNS=1`): the profile of 27 November counted 9.7 ms
        // a frame of `NtGetWriteWatch`, 94 % of it here, page by page, under
        // the guard lock. The range question answers as the page ones do
        // (`runtime_pages` asks it so).
        if watch_runs() && run_end > page + 1 && write_watched_range(page * PAGE, (run_end - page) * PAGE) {
            self.last = Some((page, run_end, true));
            return Some(usize::MAX);
        }
        // A pool's write watch answers with one lookup. `VirtualQuery` walks
        // Wine's page table to the region's end, under the guard lock that
        // every fault waits for.
        if write_watched(page * PAGE) {
            return Some(usize::MAX);
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return None;
        }
        // Not watched: what `runtime_memory` asks of views, from this query.
        let yes = !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        let (base, size) = (info.BaseAddress as usize, info.RegionSize);
        // In our pages, rounded inward so the region never claims a page it
        // only shares.
        let (a, b) = (base.div_ceil(PAGE).min(page), ((base + size) / PAGE).max(page + 1));
        self.last = Some((a, b, yes));
        yes.then_some(b)
    }
}

/// Pages `[first, last)` changed, and so the pages showing the same memory
/// elsewhere: gives write access back where we guarded them and marks them
/// in every tracker holding them. True if one of `[first, last)` was
/// guarded.
fn changed(g: &mut Guards, first: usize, last: usize, save: bool) -> bool {
    let guarded = g.protected.range(first..last).next().is_some();
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    #[cfg(feature = "diagnostics")]
    {
        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
    }
    // Every page's bytes are saved before any is opened: once a page is
    // open, a write by another thread lands without a fault, and a save
    // after it would keep that write as the page's old bytes.
    mark_changed(g, first, last, save);
    // The pages showing the same memory elsewhere are marked, not opened:
    // nothing writes through them now, and opening them only made the next
    // take guard them again, one Wine call each (two thirds of all
    // protection changes in #50's world).
    for page in others {
        mark_changed(g, page, page + 1, save);
    }
    open_guarded(g, first, last);
    guarded
}

/// Gives write access back to the pages of `[first, last)` we guarded.
fn open_guarded(g: &mut Guards, first: usize, last: usize) {
    let guarded: Vec<usize> = g.protected.range(first..last).copied().collect();
    // In runs: one protection change for consecutive pages (a run across
    // two views fails, and goes page by page).
    let mut i = 0;
    while i < guarded.len() {
        let mut j = i + 1;
        while j < guarded.len() && guarded[j] == guarded[j - 1] + 1 {
            j += 1;
        }
        open_run(g, guarded[i], guarded[j - 1] + 1);
        i = j;
    }
}

/// Marks `[first, last)` changed in the trackers holding its pages,
/// leaving their protection as it is. With `save`, before the write lands:
/// trackers armed for a page they had taken keep its bytes.
fn mark_changed(g: &mut Guards, first: usize, last: usize, save: bool) {
    // mac (E2c of flights): whether a tracker other than a buffer copy's
    // (a texture's staging) was marked ([`texture_marks`]).
    let mut texture = false;
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders {
            let first_write = {
                let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
                set_dirty(c.2, true);
                set.insert(page)
            };
            // mac: by what and the kind of memory (`MEMORY_KINDS`).
            if first_write {
                crate::memory_kinds::marked(page * PAGE);
                // mac (`METAL_REFRESH_WHO`): a texture's, by what marked it.
                if c.5 == crate::nmt_pages::Kind::Texture && WHO_ON.load(Ordering::Relaxed) {
                    WHO[crate::memory_kinds::why_now() as usize].fetch_add(1, Ordering::Relaxed);
                }
            }
            texture |= !c.3;
            if first_write && save {
                c.save(page);
            }
        }
        #[cfg(feature = "diagnostics")]
        g.written.insert(page);
    }
    if texture {
        // After the dirty bits: a reader that sees this count sees them.
        TEXTURE_MARKS.fetch_add(1, Ordering::Release);
    }
}

/// mac: how many times a tracker other than a buffer copy's was marked
/// changed so far ([`mark_changed`], every way a write is told: faults,
/// writes we make, a landing's copy-back and tells, remaps).
static TEXTURE_MARKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mac (E2c of flights, `FLIGHTS_WITH=alias,uploads2`):
/// [`TEXTURE_MARKS`] now. Read at an upload check and again once the
/// submission left is finished: the same count means no texture's tracker
/// was marked in between, so none of the check's textures was told of a
/// change (a texture's tracker is marked only here; a refresh of ours that
/// could not stage what it took puts it back, `Tracked::retry`, for the
/// next check, as without flights).
pub(crate) fn texture_marks() -> u64 {
    TEXTURE_MARKS.load(Ordering::Acquire)
}

/// mac (`METAL_REFRESH_WHO`, a log only; `crate::metal::texture`):
/// whether the marks and takes of textures' trackers are counted.
static WHO_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// mac (`METAL_REFRESH_WHO`): since the last line, the pages of
/// textures' trackers first marked changed since they were taken, by what
/// marked them (one count a `crate::memory_kinds::Why`, in its order: a
/// title write fault, a write of ours or the kernel's, a remap, a new
/// mapping, shaders, else); then the whole pages their takes were about to
/// guard, those of them shown at another address too, and those of them
/// still guarded (marked with no write fault opening them). Fixed and never
/// allocated: the write-fault handler counts here.
static WHO: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// mac (`METAL_REFRESH_WHO`): [`WHO`] is counted from now on.
pub(crate) fn count_texture_marks() {
    WHO_ON.store(true, Ordering::Relaxed);
}

/// mac (`METAL_REFRESH_WHO`): [`WHO`] since the last call.
pub(crate) fn texture_mark_counts() -> [u64; 9] {
    WHO.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

/// mac (`METAL_REFRESH_WHO`): a take of a tracker of kind `kind` is
/// about to guard the whole pages `whole` (under the guard lock, `g`):
/// counted for a texture's ([`WHO`]). Nothing acts on it.
fn count_texture_take(g: &Guards, kind: crate::nmt_pages::Kind, whole: &[usize]) {
    if kind != crate::nmt_pages::Kind::Texture || !WHO_ON.load(Ordering::Relaxed) {
        return;
    }
    let shown_twice = whole.iter().filter(|&p| g.alias_of.contains_key(p)).count();
    let guarded = whole.iter().filter(|&p| g.protected.contains(p)).count();
    WHO[6].fetch_add(whole.len() as u64, Ordering::Relaxed);
    WHO[7].fetch_add(shown_twice as u64, Ordering::Relaxed);
    WHO[8].fetch_add(guarded as u64, Ordering::Relaxed);
}

/// At each presented frame (diagnostics): counts the tracked pages written
/// in it, and those written the frame before too.
#[cfg(feature = "diagnostics")]
pub(crate) fn frame_done() {
    let mut g = guards();
    let written = std::mem::take(&mut g.written);
    let again = written.intersection(&g.written_before).count();
    crate::copystat::add(crate::copystat::C::WrittenPages, written.len() as u64);
    crate::copystat::add(crate::copystat::C::WrittenAgain, again as u64);
    g.written_before = written;
}

/// A write into title memory the guards do not see, under way: its pages
/// stay open (a tracker taking them meanwhile would guard them, and the
/// kernel's write would fail) until it is dropped, which marks them changed
/// once more.
#[must_use = "the write must happen while this lives"]
pub struct Writing {
    first: usize,
    last: usize,
}

impl Drop for Writing {
    fn drop(&mut self) {
        if stripes() {
            // `WATCH_STRIPES`: marked under the guard lock, opened
            // outside it.
            let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
            {
                let mut g = guards();
                if let Some(i) = g.busy.iter().position(|&r| r == (self.first, self.last)) {
                    g.busy.swap_remove(i);
                }
                mark_changed_with_aliases(&mut g, self.first, self.last, false);
            }
            open_ranges_by_stripe(&[(self.first, self.last)], false, false);
            return;
        }
        let mut g = guards();
        if let Some(i) = g.busy.iter().position(|&r| r == (self.first, self.last)) {
            g.busy.swap_remove(i);
        }
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
        changed(&mut g, self.first, self.last, false);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler) or another write the
/// guards do not see: opens its guarded blocks, marks them changed and
/// keeps them open while the result lives. The runtime calls it (as
/// `kernel_will_write`) around the title's kernel reads into its own
/// memory and DirectStorage's writes to addresses.
pub fn writing(at: usize, len: usize) -> Writing {
    // The length is the title's (`fread`'s size times count, saturated).
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    if stripes() {
        // `WATCH_STRIPES`: busy and marked under the guard lock (no
        // take guards the pages from here on), then every stripe of the range
        // is locked in turn: a fault's or a take's protection call under way
        // there is over, and what it left guarded is opened, before the
        // kernel writes.
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
        {
            let mut g = guards();
            g.busy.push((first, last));
            mark_changed_with_aliases(&mut g, first, last, true);
        }
        open_ranges_by_stripe(&[(first, last)], true, false);
        return Writing { first, last };
    }
    let mut g = guards();
    g.busy.push((first, last));
    let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
    changed(&mut g, first, last, true);
    Writing { first, last }
}

/// mac (`LANDER=verify`'s detail lines, `crate::host::lander`): what
/// the guards hold of page `page` (a page number): read-only, a write the
/// guards do not see under way, left open (`HOT_OPEN`), the trackers
/// holding it, the pages known to show the same memory.
pub(crate) fn page_state(page: usize) -> (bool, bool, bool, usize, usize) {
    let g = guards_read();
    (
        g.protected.contains(&page),
        g.busy.iter().any(|&(a, b)| (a..b).contains(&page)),
        g.open.contains_key(&page),
        g.holders.get(&page).map_or(0, Vec::len),
        g.alias_of.get(&page).map_or(0, Vec::len),
    )
}

/// From macbox 68188b2a (`WATCH_BATCH=1`, off by default): whether
/// the runtime's tellings of many pages at once ([`title_memory_written_pages`],
/// [`title_memory_aliased_many`]) are taken in one hold of the guard lock,
/// where each page took it by itself (twice, for a write). The same pages
/// are marked, linked and guarded either way.
pub fn batch() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::BATCH.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("WATCH_BATCH");
        if on {
            tracing::info!(
                "WATCH_BATCH: writes into physical pages and new mappings of pages shown elsewhere are told \
                 to the write watch together, in one hold of its lock"
            );
        }
        on
    })
}

/// Writes the guards did not see were made into the 64 KiB pages at
/// `addresses` (the runtime's writes into physical pages through views of
/// its own, told at every title address showing them: DirectStorage's page
/// destinations): as a [`writing`] of each page that ended at once.
///
/// From macbox 68188b2a, with `WATCH_BATCH=1`: the pages are joined
/// into runs, nothing is done where no tracker holds, guards or links any of
/// them (found with the lock shared where `NMT_COPIES` shares it),
/// and the rest is marked and opened in one hold of the guard lock, where
/// each page took it twice. Marked as a `writing` marks (a page armed for
/// its bytes keeps them as they are now), which the source no longer does.
pub fn title_memory_written_pages(addresses: &[usize]) {
    if !batch() {
        for &at in addresses {
            drop(writing(at, PAGE));
        }
        return;
    }
    if addresses.is_empty() {
        return;
    }
    let mut pages: Vec<usize> =
        addresses.iter().flat_map(|&at| at / PAGE..at.saturating_add(PAGE).div_ceil(PAGE)).collect();
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for p in pages {
        match runs.last_mut() {
            Some((_, last)) if *last == p => *last = p + 1,
            _ => runs.push((p, p + 1)),
        }
    }
    let touches = |g: &Guards| {
        runs.iter().any(|&(first, last)| {
            g.protected.range(first..last).next().is_some()
                || g.holders.range(first..last).next().is_some()
                || g.alias_of.range(first..last).next().is_some()
        })
    };
    if crate::nmt_copies::locks() && !touches(&guards_read()) {
        return;
    }
    let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
    if stripes() {
        {
            let mut g = guards();
            if !touches(&g) {
                return;
            }
            for &(first, last) in &runs {
                mark_changed_with_aliases(&mut g, first, last, true);
            }
        }
        open_ranges_by_stripe(&runs, true, false);
        return;
    }
    let mut g = guards();
    if !touches(&g) {
        return;
    }
    for &(first, last) in &runs {
        changed(&mut g, first, last, true);
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new, and read-write.
pub fn title_memory_remapped(at: usize, len: usize) {
    forget_opened(at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    // First (before the guard lock): a texture copy-back landing there now
    // is let finish, and none pending lands after (`crate::texback`).
    crate::texback::remapped(at, len);
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    // From macbox 60c3ac4c: memory no tracker holds, nothing guards and
    // nothing links (most of what the runtime maps) has nothing to mark,
    // open or forget below: found with the lock shared where
    // `NMT_COPIES` shares it, and looked at again once it is held
    // for writing.
    let touches = |g: &Guards| {
        g.protected.range(first..last).next().is_some()
            || g.holders.range(first..last).next().is_some()
            || g.alias_of.range(first..last).next().is_some()
            || g.vetted.range(first..last).next().is_some()
            || (OPEN_PAGES.load(Ordering::Relaxed) > 0 && g.open.range(first..last).next().is_some())
    };
    if crate::nmt_copies::locks() && !touches(&guards_read()) {
        return;
    }
    let mut g = guards();
    if !touches(&g) {
        return;
    }
    // What it showed is gone already: nothing to keep.
    let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Remap);
    // `WATCH_STRIPES`: marked here, opened once the lock is let go of.
    let striped = stripes();
    if striped {
        mark_changed_with_aliases(&mut g, first, last, false);
    } else {
        changed(&mut g, first, last, false);
    }
    // mac (`HOT_OPEN`, from macbox 60c3ac4c): what was left open there
    // is another mapping's now, guarded at its next take.
    if OPEN_PAGES.load(Ordering::Relaxed) > 0 {
        let open: Vec<usize> = g.open.range(first..last).map(|(&p, _)| p).collect();
        for page in open {
            close(&mut g, page);
        }
    }
    // Nor what it was: asked about again when next guarded.
    let gone: Vec<usize> = g.vetted.range(first..last).map(|(&p, _)| p).collect();
    for page in gone {
        g.vetted.remove(&page);
    }
    // What it showed is not what it shows now: its links go, both ways.
    let stale: Vec<usize> = g.alias_of.range(first..last).map(|(&p, _)| p).collect();
    // mac: under the guard lock, as [`LINKS_MADE`] (`FLIGHTS_FOOTPRINT`).
    if !stale.is_empty() {
        LINKS_GONE.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    for page in stale {
        for other in g.alias_of.remove(&page).unwrap_or_default() {
            if let Some(links) = g.alias_of.get_mut(&other) {
                links.retain(|&p| p != page);
                if links.is_empty() {
                    g.alias_of.remove(&other);
                }
            }
        }
    }
    if striped {
        // Every stripe of the range in turn: what a take under way there
        // guarded or noted of the memory since is opened and forgotten too.
        drop(g);
        open_ranges_by_stripe(&[(first, last)], false, true);
    }
}

/// Shaders wrote aliased title memory `[at, at + len)` (`crate::alias`):
/// every tracker holding its pages (textures' staging, heaps, other host
/// copies), and the pages showing the same memory elsewhere, sees them
/// changed. Nothing is saved (the write happened; there is no "before" to
/// keep) and no guard is opened: a GPU write does not go through the CPU's
/// page protection, so the title's own writes stay seen. Opened, as through
/// [`changed`] in gdkrt-macOS #207, each run of pages cost two protection
/// calls a submission and the title's next write there a fault. The idea is
/// Marvisak/gdkrt 29decb3's `watch::gpu_wrote` (derz92's good pair on
/// gdkrt-macOS #322 ran with a marking patch of their own). Returns the
/// tracked pages marked.
pub(crate) fn notify_written(at: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    // From notmytempo (`NMT_COPIES=locks`): nothing held there is
    // found with the lock shared; held is marked with it held for writing.
    let held = |g: &Guards| {
        g.holders.range(first..last).next().is_some() || g.alias_of.range(first..last).next().is_some()
    };
    if crate::nmt_copies::locks() && !held(&guards_read()) {
        return 0;
    }
    let mut g = guards();
    if !held(&g) {
        return 0;
    }
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    let marked = g.holders.range(first..last).count() + others.iter().filter(|p| g.holders.contains_key(p)).count();
    let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Gpu);
    mark_changed(&mut g, first, last, false);
    for page in others {
        mark_changed(&mut g, page, page + 1, false);
    }
    marked
}

/// What shaders wrote into host copies of `[at, at + len)` is dropped:
/// every host buffer copy holding the memory takes it from title memory
/// again at its next refresh (the pages count as changed in each, aliases
/// too). Title memory itself did not change, so its guards stay (opened page
/// by page, they cost ~15 % of the submitting thread at each frame end, run
/// perf15), and other trackers (textures' staging, heaps) are left alone:
/// shaders' writes never reach them (marked, textures over withheld ranges
/// were uploaded again for nothing: 19 % of the uploads, run evict3).
pub(crate) fn retake(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    // Marks only the trackers' own sets, under their own locks.
    let g = guards_read();
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    mark_copies(&g, first, last);
    for page in others {
        mark_copies(&g, page, page + 1);
    }
}

/// Pages `[first, last)` count as changed in every host buffer copy's
/// tracker holding them.
fn mark_copies(g: &Guards, first: usize, last: usize) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders.iter().filter(|c| c.3) {
            let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
            set_dirty(c.2, true);
            set.insert(page);
        }
    }
}

/// [`title_memory_aliased`] for the pages of one mapping (`items`: the page's
/// new address, and where it is shown already), in their order.
///
/// From macbox 68188b2a, with `WATCH_BATCH=1`: every link is made in
/// one hold of the guard lock, where each page took it by itself, and the
/// new mappings to guard are guarded together after the links (in runs; with
/// `WATCH_STRIPES` outside the lock). A page that cannot be guarded
/// is marked changed, as one told by itself.
pub fn title_memory_aliased_many(items: &[(usize, Vec<usize>)]) {
    if !batch() {
        for (at, others) in items {
            title_memory_aliased(*at, others);
        }
        return;
    }
    if items.iter().all(|(_, others)| others.is_empty()) {
        return;
    }
    let striped = stripes();
    let mut to_protect: Vec<usize> = Vec::new();
    {
        let mut g = guards();
        let open_any = OPEN_PAGES.load(Ordering::Relaxed) > 0;
        for (at, others) in items {
            if others.is_empty() {
                continue;
            }
            let page = at / PAGE;
            // mac: a page shown twice is guarded again (`HOT_OPEN`).
            if open_any {
                for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
                    if g.open.contains_key(&p) {
                        close(&mut g, p);
                    }
                }
            }
            for &other in others {
                for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
                    let links = g.alias_of.entry(x).or_default();
                    if !links.contains(&y) {
                        links.push(y);
                        // mac: under the guard lock, as in `title_memory_aliased`.
                        LINKS_MADE.fetch_add(1, std::sync::atomic::Ordering::Release);
                    }
                }
            }
            if others.iter().any(|&o| g.protected.contains(&(o / PAGE))) {
                to_protect.push(page);
            }
        }
        to_protect.sort_unstable();
        to_protect.dedup();
        if !striped {
            // Guarded in this hold; what cannot be is changed, with nothing
            // saved of it (see `title_memory_aliased`).
            let guarded = protect(&mut g, &to_protect);
            let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
            for &page in &to_protect {
                if !guarded.contains(&page) {
                    changed(&mut g, page, page + 1, false);
                }
            }
            return;
        }
    }
    if to_protect.is_empty() {
        return;
    }
    let guarded = protect_pages_by_stripe(&to_protect, &[], &mut Vec::new());
    let failed: Vec<usize> = to_protect.into_iter().filter(|p| guarded.binary_search(p).is_err()).collect();
    if !failed.is_empty() {
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
        {
            let mut g = guards();
            for &page in &failed {
                mark_changed_with_aliases(&mut g, page, page + 1, false);
            }
        }
        open_pages_by_stripe(&failed, true, false);
    }
}

/// The runtime mapped the page at `at` where `others` show it already: the
/// pages are linked both ways, and if we guard it there, it is guarded here
/// too (a write through the new mapping must not go unseen by the trackers
/// there).
pub fn title_memory_aliased(at: usize, others: &[usize]) {
    // From macbox 60c3ac4c: shown nowhere else, there is nothing to link or
    // guard (the runtime tells of every page it maps, most of them the first
    // showing of theirs), and the guard lock is not taken.
    if others.is_empty() {
        return;
    }
    if stripes() {
        title_memory_aliased_striped(at, others);
        return;
    }
    let mut g = guards();
    let page = at / PAGE;
    // mac: a page shown twice is guarded again (`HOT_OPEN`).
    for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
        if g.open.contains_key(&p) {
            close(&mut g, p);
        }
    }
    for &other in others {
        for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
            let links = g.alias_of.entry(x).or_default();
            if !links.contains(&y) {
                links.push(y);
                // mac: under the guard lock, so that a reader of the links
                // that saw this count saw the links before it.
                LINKS_MADE.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
    }
    // If the new mapping cannot be guarded (a write the guards do not see is
    // under way through it), the page is changed; its bytes now may hold that
    // write already, so nothing is saved of them.
    if others.iter().any(|&o| g.protected.contains(&(o / PAGE)))
        && protect(&mut g, &[page]).is_empty()
    {
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
        changed(&mut g, page, page + 1, false);
    }
}

/// Whether a page of `[at, at + len)` is shown elsewhere too, as the
/// runtime told when it mapped it (tracked or not): a write here changes
/// the bytes there. Asked at submission, by a batch of refreshes that
/// keeps what a copy into title memory cannot have changed; it takes the
/// guard lock for one lookup and allocates nothing under it.
pub(crate) fn aliased(at: usize, len: usize) -> bool {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    guards_read().alias_of.range(first..last).next().is_some()
}

/// mac: links between addresses made so far ([`title_memory_aliased`]):
/// what [`shown_elsewhere`] found is still all there is while this has not
/// moved (links that go only make it find more than there is).
static LINKS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mac: [`LINKS_MADE`] now: read before [`shown_elsewhere`], it tells
/// whether a link was made after that look.
pub(crate) fn links_made() -> u64 {
    LINKS_MADE.load(std::sync::atomic::Ordering::Acquire)
}

/// mac: remappings that took links away so far ([`title_memory_remapped`]):
/// with [`LINKS_MADE`], what [`shown_elsewhere`] finds is the same while
/// neither has moved (`FLIGHTS_FOOTPRINT=fast` keeps it).
static LINKS_GONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mac: [`LINKS_GONE`] now (read as [`links_made`]).
pub(crate) fn links_gone() -> u64 {
    LINKS_GONE.load(std::sync::atomic::Ordering::Acquire)
}

/// mac: the title addresses of the pages that show a page of `ranges`
/// elsewhere, as the runtime told when it mapped them (a write there marks
/// the trackers here too, [`notify_written`]): pushed to `out`, once per
/// page of a range. One take of the guard lock (`crate::host::unwaited::
/// flights`, for the submission left to the GPU).
pub(crate) fn shown_elsewhere(ranges: impl Iterator<Item = (usize, usize)>, out: &mut Vec<usize>) {
    let g = guards_read();
    if g.alias_of.is_empty() {
        return;
    }
    for (from, to) in ranges {
        for (_, others) in g.alias_of.range(from / PAGE..to.div_ceil(PAGE)) {
            out.extend(others.iter().map(|&o| o * PAGE));
        }
    }
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // mac: the sampler leaves a thread alone while it takes exceptions
        // (`crate::profile::excepted`; one load without `PROFILE`).
        crate::profile::excepted();
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            fault(3);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        #[cfg(feature = "diagnostics")]
        let _timed = Timed(std::time::Instant::now(), crate::copystat::C::HandlerUs);
        // From 64bitMango e4444060: another thread's fault opened the block
        // while this one was on its way here; every tracker is marked and
        // write access is back, so there is nothing to do and no lock to
        // wait for (`OPENED_FAULTS`).
        if opened(at / PAGE) {
            let again = FOUND_OPEN.with(|f| {
                let (last, n) = f.get();
                let n = if last == at { n.saturating_add(1) } else { 1 };
                f.set((at, n));
                n
            });
            if again <= 3 {
                fault(4);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        FOUND_OPEN.with(|f| f.set((0, 0)));
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        if HOLDING_DEPTH.with(|d| d.get() > 0) {
            if read_only(at) {
                let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Fault);
                open_under_lock(at / PAGE);
                fault(0);
                crate::memory_kinds::faulted(at);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // From macbox 68188b2a: another holder of the lock's shared side
            // (`NMT_COPIES=locks`) opened the block since this thread
            // faulted on it ([`open_under_lock`]): the write is tried again,
            // as below, where it was passed on as not ours.
            if writable(at) {
                fault(1);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            fault(2);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if stripes() {
            return on_write_striped(at, r.ExceptionAddress as usize);
        }
        IN_FAULT.with(|f| f.set(true));
        let mut g = guards();
        IN_FAULT.with(|f| f.set(false));
        let why = crate::memory_kinds::marking(crate::memory_kinds::Why::Fault);
        let opened = changed(&mut g, at / PAGE, at / PAGE + 1, true);
        drop(why);
        if opened {
            fault(0);
            crate::hot_pages::faulted(at / PAGE);
            // mac: by the kind of memory (`MEMORY_KINDS`; one load without it).
            crate::memory_kinds::faulted(at);
            // mac: by what holds the page (`NMT_PAGES`; one load without it).
            count_fault(&g, at / PAGE);
            // Every tracker holding it is marked: other threads' faults on
            // it need no lock.
            note_opened(at / PAGE);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            // mac: who wrote a block of the title's view heap last
            // (`HEAP_REPORTS`; one load without it).
            crate::descriptor::reports::faulted(at, r.ExceptionAddress as usize);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            fault(1);
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            fault(2);
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    /// `WATCH_STRIPES` (from macbox 68188b2a): the rest of
    /// [`on_write`] for a write at `at` (by the code at `from`) with the
    /// protection call outside the guard lock. Under the block's stripe
    /// lock: a guarded block leaves `protected` and its trackers are marked
    /// under the guard lock, then write access comes back with only the
    /// stripe's lock held (a fault in another stripe, and every take's
    /// bookkeeping, goes on meanwhile). A block not guarded is asked about
    /// under the stripe's lock still: no take can make it read-only between
    /// the look at `protected` and the question. No allocation but what
    /// [`mark_changed_with_aliases`] makes for a block shown elsewhere, as
    /// [`changed`] does.
    fn on_write_striped(at: usize, from: usize) -> i32 {
        let page = at / PAGE;
        IN_FAULT.with(|f| f.set(true));
        let stripe = page_lock(page_stripe(page));
        let was_guarded = {
            let mut g = guards();
            IN_FAULT.with(|f| f.set(false));
            if g.protected.remove(&page) {
                let why = crate::memory_kinds::marking(crate::memory_kinds::Why::Fault);
                // Its bytes are saved before it is opened, below.
                mark_changed_with_aliases(&mut g, page, page + 1, true);
                drop(why);
                // mac: by what holds the page (`NMT_PAGES`; one load without it).
                count_fault(&g, page);
                true
            } else {
                false
            }
        };
        if was_guarded {
            protect_rw_raw(page, page + 1);
            // Every tracker holding it is marked: other threads' faults on
            // it need no lock.
            note_opened(page);
            drop(stripe);
            fault(0);
            crate::hot_pages::faulted(page);
            // mac: by the kind of memory (`MEMORY_KINDS`; one load without it).
            crate::memory_kinds::faulted(at);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            // mac: who wrote a block of the title's view heap last
            // (`HEAP_REPORTS`; one load without it).
            crate::descriptor::reports::faulted(at, from);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        let open_now = writable(at);
        drop(stripe);
        if open_now {
            fault(1);
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            fault(2);
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        // mac: read before any fault: the handler must not allocate.
        crate::nmt_pages::mode();
        stripes();
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed memory that is read-only, as our guards make
/// it.
fn read_only(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READONLY
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// Adds the time since it was made to a counter when dropped (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) struct Timed(pub(crate) std::time::Instant, pub(crate) crate::copystat::C);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        let c = std::mem::replace(&mut self.1, crate::copystat::C::Submissions);
        crate::copystat::add(c, self.0.elapsed().as_micros() as u64);
    }
}

/// One marked page prepared for `COPY_BACK_SPANS`: its base address,
/// clamped byte range `[from, to)`, and any pre-fault bytes saved while armed.
pub(crate) struct MarkedPage {
    pub(crate) page: usize,
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) saved: Option<Box<[u8]>>,
}

impl Tracked {
    /// Removes saved pre-fault bytes for `pages` and omits pages the title
    /// wrote while unarmed (`MarkedKept`) under one hold of `changed` and
    /// `saved`, keeping `pages` armed until [`Tracked::unarm_marked`] right
    /// before writeback so a title fault racing the scan still saves pre-fault
    /// bytes. A page omitted so is unarmed here, as the default path
    /// (`Shadow::marked_pages`) unarms every page before it looks at it.
    pub(crate) fn prepare_marked(
        &self,
        pages: &[usize],
        start: usize,
        end: usize,
    ) -> Vec<MarkedPage> {
        if pages.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(pages.len());
        #[cfg(feature = "diagnostics")]
        let mut kept = 0u64;
        {
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            for &page in pages {
                let (from, to) = (page.max(start), (page + PAGE).min(end));
                if from >= to {
                    continue;
                }
                let idx = page / PAGE;
                let before = saved.bytes.remove(&idx);
                if before.is_none() && changed.contains(&idx) {
                    if saved.armed(idx) {
                        saved.unarmed.insert(idx);
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        kept += 1;
                    }
                    continue;
                }
                out.push(MarkedPage {
                    page,
                    from,
                    to,
                    saved: before,
                });
            }
        }
        #[cfg(feature = "diagnostics")]
        if kept > 0 {
            crate::copystat::add(crate::copystat::C::MarkedKept, kept);
        }
        out
    }

    /// Unarms `planned` right before writeback so our own writes do not save
    /// them again, and omits from `taken` any page that took a title fault
    /// after [`Tracked::prepare_marked`] (its bytes saved since; the scan
    /// reads them without taking them, [`Tracked::saved_now`]) so it stays
    /// changed for the next refresh.
    pub(crate) fn unarm_marked(&self, planned: &[MarkedPage], taken: &mut Vec<usize>) {
        if planned.is_empty() {
            return;
        }
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        let mut late_faulted = BTreeSet::new();
        for item in planned {
            let idx = item.page / PAGE;
            if saved.armed(idx) {
                saved.unarmed.insert(idx);
            }
            if saved.bytes.remove(&idx).is_some() {
                late_faulted.insert(idx);
            }
        }
        if !late_faulted.is_empty() {
            taken.retain(|p| !late_faulted.contains(p));
        }
    }
}

impl Tracked {
    /// [`Tracked::saved`] without taking them: the bytes stay for
    /// [`Tracked::unarm_marked`], which keeps such a page changed.
    pub(crate) fn saved_now(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.get(&page).cloned()
    }

    /// Whether page `page` (a page number) is armed (tests).
    #[cfg(test)]
    pub(crate) fn armed_now(&self, page: usize) -> bool {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).armed(page)
    }
}

/// Batched [`Writing`] guard over sorted page-number intervals `[first, last)`.
#[must_use = "the writes must happen while this lives"]
pub(crate) struct WritingRuns {
    runs: Vec<(usize, usize)>,
}

/// Opens all guarded pages in `runs` (`[first_page, last_page)`), marks them
/// changed (saving pre-write bytes on any armed alias pages, including inside
/// the same copy), and keeps them busy under a single hold of the guard lock.
pub(crate) fn writing_runs(runs: &[(usize, usize)]) -> WritingRuns {
    if runs.is_empty() {
        return WritingRuns { runs: Vec::new() };
    }
    if stripes() {
        // `WATCH_STRIPES`: as [`writing`].
        {
            let mut g = guards();
            for &(first, last) in runs {
                g.busy.push((first, last));
                mark_changed_with_aliases(&mut g, first, last, true);
            }
        }
        open_ranges_by_stripe(runs, true, false);
        return WritingRuns {
            runs: runs.to_vec(),
        };
    }
    let mut g = guards();
    for &(first, last) in runs {
        g.busy.push((first, last));
        changed(&mut g, first, last, true);
    }
    WritingRuns {
        runs: runs.to_vec(),
    }
}

impl WritingRuns {
    /// Ends the busy intervals and re-guards `taken` (page numbers) in one
    /// hold of the guard lock, using [`protect`] so default region and view
    /// boundary checks stay active when `VETTED_PAGES` is off (with
    /// `WATCH_STRIPES` stripe by stripe outside it, with the same
    /// checks: [`plan_stripe_protect`]).
    pub(crate) fn finish_and_take(mut self, tracked: &Tracked, taken: &[usize]) {
        let runs = std::mem::take(&mut self.runs);
        if runs.is_empty() && taken.is_empty() {
            return;
        }
        if stripes() {
            // `WATCH_STRIPES`: the busy runs end and are marked under
            // the guard lock, then they are opened and `taken` guarded stripe
            // by stripe outside it.
            let mut sorted: Vec<usize> = taken.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            let mut alias_pages: Vec<usize> = {
                let mut g = guards();
                for &(first, last) in &runs {
                    if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                        g.busy.swap_remove(i);
                    }
                    mark_changed_with_aliases(&mut g, first, last, false);
                }
                sorted
                    .iter()
                    .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                    .filter(|a| !g.protected.contains(a))
                    .collect()
            };
            alias_pages.sort_unstable();
            alias_pages.dedup();
            open_ranges_by_stripe(&runs, false, false);
            let mut alias_unmapped = Vec::new();
            if !alias_pages.is_empty() {
                let _ = protect_pages_by_stripe(&alias_pages, &[], &mut alias_unmapped);
                alias_unmapped.sort_unstable();
            }
            let _ = protect_and_clear_by_stripe(&sorted, &[], &alias_unmapped, &mut Vec::new(), None, |pages| {
                let mut changed_set = tracked.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in pages {
                    changed_set.remove(&page);
                    tracked.changed.taken(page);
                }
                set_dirty(tracked.changed.2, !changed_set.is_empty());
            });
            return;
        }
        let mut g = guards();
        for (first, last) in runs {
            if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                g.busy.swap_remove(i);
            }
            changed(&mut g, first, last, false);
        }
        if !taken.is_empty() {
            let mut changed_set = tracked.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            let others = aliases(&g, taken);
            let unguarded = guard_aliases(&mut g, &others, &[]);
            let pages: Vec<usize> = taken
                .iter()
                .copied()
                .filter(|p| !unguarded.contains(p))
                .collect();
            for page in protect(&mut g, &pages) {
                changed_set.remove(&page);
                tracked.changed.taken(page);
            }
            set_dirty(tracked.changed.2, !changed_set.is_empty());
        }
    }
}

impl Drop for WritingRuns {
    fn drop(&mut self) {
        if self.runs.is_empty() {
            return;
        }
        if stripes() {
            // `WATCH_STRIPES`: as [`Writing`]'s drop.
            let runs = std::mem::take(&mut self.runs);
            {
                let mut g = guards();
                for &(first, last) in &runs {
                    if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                        g.busy.swap_remove(i);
                    }
                    mark_changed_with_aliases(&mut g, first, last, false);
                }
            }
            open_ranges_by_stripe(&runs, false, false);
            return;
        }
        let mut g = guards();
        for (first, last) in self.runs.drain(..) {
            if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                g.busy.swap_remove(i);
            }
            changed(&mut g, first, last, false);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_fault_under_the_guard_lock_does_not_hang() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        install();
        // SAFETY: a fresh block of our own.
        let block = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!block.is_null());
        let mut old = 0;
        // SAFETY: as above.
        assert_ne!(unsafe { VirtualProtect(block.cast(), PAGE, PAGE_READONLY, &mut old) }, 0);
        {
            let _g = guards();
            // SAFETY: inside the block; the handler gives write access back.
            unsafe { block.add(100).write_volatile(7) };
        }
        // SAFETY: as above.
        assert_eq!(unsafe { block.add(100).read_volatile() }, 7);
        assert!(writable(block as usize));
        drop(guards());
        assert!(OPENED_UNDER_LOCK.iter().all(|s| s.load(std::sync::atomic::Ordering::Relaxed) != block as usize / PAGE));
        // SAFETY: allocated above.
        assert_ne!(unsafe { VirtualFree(block.cast(), 0, MEM_RELEASE) }, 0);
    }

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    pub(crate) const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn fault_tracking_follows_the_variable() {
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("yes"), false));
        // Tests keep tracking on, under Rosetta too.
        assert!(fault_tracking() || std::env::var("FAULT_TRACKING").as_deref() == Ok("0"));
    }

    #[test]
    fn tracking_is_opt_in_under_rosetta() {
        // The variable decides when it is set; otherwise tracking is on
        // except under Rosetta (`fault_tracking`'s default is `!rosetta()`).
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("2"), false));
        // Stores are patched exactly when tracking runs under Rosetta.
        assert_eq!(stores_need_patching(), fault_tracking() && rosetta());
    }

    /// A write-watched allocation of `pages` pages (as the runtime's pools),
    /// on a 64 KiB boundary (the allocation granularity).
    pub(crate) fn pool(pages: usize) -> usize {
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(p != 0 && p.is_multiple_of(PAGE));
        p
    }

    /// Frees a test's allocation at `p`, unless the guards still guard or
    /// hold a page of it: then it stays allocated, as the other tests'
    /// pools do.
    ///
    /// A copy that a batch, a page table or a widened view still holds
    /// keeps its tracker after the test drops its own handle. Freed under
    /// it, the pages stayed in `protected`, and a test running at the same
    /// time that was given the same address got them unguarded:
    /// [`protect`] skips a page it has guarded already, so the new
    /// allocation stayed writable and its writes went unseen (#31: a guard
    /// test failed in 7 of 150 full runs on an M5 Pro, whichever drew the
    /// address; 2 of 300 with this). The title's own memory does not go
    /// this way: the runtime tells the guards when it unmaps it
    /// ([`title_memory_remapped`]).
    pub(crate) fn free(p: usize) {
        if still_watched(p) {
            return;
        }
        // SAFETY: an allocation of ours.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Whether the guards guard or hold a page of the allocation at `p`.
    pub(crate) fn still_watched(p: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // The allocation's length: its regions, while they start from `p`
        // (guarded and open pages are regions of their own).
        let mut len = 0;
        loop {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n = unsafe { VirtualQuery((p + len) as *const _, &mut info, size_of_val(&info)) };
            if n == 0 || info.AllocationBase as usize != p || info.RegionSize == 0 {
                break;
            }
            len += info.RegionSize;
        }
        let (first, last) = (p / PAGE, (p + len).div_ceil(PAGE));
        let g = guards();
        g.protected.range(first..last).next().is_some()
            || g.holders.range(first..last).next().is_some()
    }

    /// Everything is changed at first; after taking, only what is written
    /// (by faults, or reported) is, and every tracker of a page sees it.
    /// A tracked range that starts in reserved memory and runs into plain
    /// committed memory (the host's, as the process heap was in #50) never
    /// makes that memory read-only; it is left out of the tracker instead
    /// (copied whole at each use, so the tracker is never clean).
    #[test]
    fn plain_committed_memory_is_never_guarded() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualQuery,
        };
        // SAFETY: plain reservation and commit of our own memory.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // The last two blocks committed as plain private memory.
        // SAFETY: inside our reservation.
        assert!(!unsafe { VirtualAlloc((base + 2 * PAGE) as *const _, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        let t = track(base, 4 * PAGE, true).expect("reserved memory counts as runtime memory");
        let _ = t.take(base, base + 4 * PAGE);
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery((base + 2 * PAGE) as *const _, &mut info, size_of_val(&info)) };
        assert_eq!(info.Protect, PAGE_READWRITE, "still writable");
        assert!(!t.changed(base / PAGE + 2) && !t.changed(base / PAGE + 3), "not tracked");
        assert_eq!(t.untracked(base, base + 4 * PAGE), [(base + 2 * PAGE, base + 4 * PAGE)], "copied whole");
        assert!(!t.clean(), "never clean");
        // SAFETY: writable, so no fault.
        unsafe { ((base + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    thread_local! {
        /// `HOT_OPEN` for this test thread's takes (0: as the variable).
        pub(super) static HOT_OPEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// `WATCH_BATCH` for this test thread's tellings (`None`: as the variable).
        pub(super) static BATCH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    #[test]
    fn hot_open_takes_a_streak_from_2_to_64() {
        assert_eq!(hot_open_rule(Some("4")), Some(4));
        assert_eq!(hot_open_rule(Some(" 64 ")), Some(64));
        for off in [None, Some(""), Some("0"), Some("1"), Some("65"), Some("yes")] {
            assert_eq!(hot_open_rule(off), None, "{off:?}");
        }
    }

    #[test]
    fn a_page_written_at_every_take_is_left_open_and_still_copied() {
        HOT_OPEN.with(|k| k.set(2));
        let p = pool(2);
        let a = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        let b = track(p, PAGE, true).expect("tracked");
        let first = p / PAGE;
        // Changed at first: a streak of one, guarded.
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert!(read_only(p) && read_only(p + PAGE));
        // SAFETY: committed pages of ours; the handler opens the block.
        unsafe { (p as *mut u8).write_volatile(1) };
        // Changed at a second take in a row: left open, and changed in
        // every tracker holding it.
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(writable(p), "left open");
        assert!(read_only(p + PAGE), "the page not written stays guarded");
        assert!(a.changed(first) && b.changed(first));
        // A write now faults nowhere, and every take still copies the page.
        // SAFETY: as above.
        unsafe { (p as *mut u8).write_volatile(2) };
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert_eq!(b.take(p, p + PAGE), [(p, p + PAGE)]);
        assert!(!a.clean() && !b.clean());
        // Shaders may write it: guarded again at its next take.
        a.arm(p, p + PAGE);
        a.disarm();
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(read_only(p), "guarded again");
        assert!(a.clean());
        drop((a, b));
        HOT_OPEN.with(|k| k.set(0));
        // SAFETY: allocated above, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// From notmytempo (`NMT_PAGES=views`): a page shown at more
    /// than 64 addresses is left unguarded and copied at every take; armed,
    /// it is guarded at its take as before.
    #[test]
    fn a_page_shown_at_many_addresses_is_left_open_with_views() {
        crate::nmt_pages::tests::set(Some("views"));
        let p = pool(2);
        let t = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        // Links to 65 addresses with nothing mapped (only the links count).
        let far: Vec<usize> = (0..65).map(|k| 0x7e00_0000_0000 + k * PAGE).collect();
        title_memory_aliased(p, &far);
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert!(writable(p), "shown at many addresses: left open");
        assert!(read_only(p + PAGE), "the other page is guarded");
        assert!(t.changed(p / PAGE) && !t.clean());
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)], "copied at every take");
        // Shaders may write it: guarded at its take.
        t.arm(p, p + PAGE);
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(read_only(p), "armed: guarded");
        assert!(!t.changed(p / PAGE));
        t.disarm();
        title_memory_remapped(p, PAGE);
        drop(t);
        crate::nmt_pages::tests::set(None);
        free(p);
    }

    #[test]
    fn writes_mark_every_tracker_of_their_page() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        assert!(!a.clean() && !b.clean(), "changed at first");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)]);
        assert!(a.clean() && !b.clean());
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 3 * PAGE)]);
        assert!(a.take(p, p + 4 * PAGE).is_empty() && b.take(p, p + 4 * PAGE).is_empty());
        assert!(a.clean() && b.clean());
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block; the second write needs no fault.
        unsafe {
            ((p + PAGE + 8) as *mut u8).write_volatile(1);
            ((p + PAGE + 9) as *mut u8).write_volatile(2);
        }
        assert!(!a.clean() && !b.clean(), "a write is seen by every tracker");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(a.clean());
        // `a` guarded it again; `b` still has it changed.
        assert!(b.changed(p / PAGE + 1));
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: as above: a fault again, for both.
        unsafe { ((p + PAGE + 10) as *mut u8).write_volatile(3) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        drop(writing(p + 3 * PAGE + 5, 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + 3 * PAGE, p + 4 * PAGE)]);
        title_memory_remapped(p, PAGE);
        assert!(a.changed(p / PAGE) && !a.changed(p / PAGE + 1));
        drop((a, b));
        free(p);
    }

    /// mac (`PREP_FLUSH`): takes made together take what each take
    /// would on its own: the same runs, the pages guarded (a write faults and
    /// marks every tracker again), a page two trackers hold guarded once.
    #[test]
    fn takes_made_together_take_what_each_would() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        let runs = Tracked::take_many(&[(&a, p, p + 4 * PAGE), (&b, p, p + 4 * PAGE), (&a, p, p + PAGE)]);
        assert_eq!(runs[0], (vec![(p, p + 4 * PAGE)], Vec::new()));
        assert_eq!(runs[1], (vec![(p + PAGE, p + 3 * PAGE)], Vec::new()));
        // Taken by the first request already.
        assert_eq!(runs[2], (vec![(p, p + PAGE)], Vec::new()), "pages asked once each, as seen before the hold");
        assert!(a.clean() && b.clean());
        assert!(read_only(p) && read_only(p + 3 * PAGE));
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block and marks both trackers.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        // Part of a page: copied, and it stays changed.
        let runs = Tracked::take_many(&[(&a, p + PAGE + 16, p + PAGE + 32)]);
        assert_eq!(runs[0].0, [(p + PAGE + 16, p + PAGE + 32)]);
        assert!(a.changed(p / PAGE + 1));
        let runs = Tracked::take_many(&[(&b, p, p + 4 * PAGE), (&a, p, p + 4 * PAGE)]);
        assert_eq!(runs[0].0, [(p + PAGE, p + 2 * PAGE)]);
        assert_eq!(runs[1].0, [(p + PAGE, p + 2 * PAGE)]);
        assert!(a.clean() && b.clean() && read_only(p + PAGE));
        drop((a, b));
        free(p);
    }

    /// A range running from free memory over another allocation into a pool
    /// (a 4 MiB window of memory outside buffers) tracks the pool's pages
    /// and leaves the other allocation alone: taking guards the pool only.
    #[test]
    fn a_range_over_foreign_memory_guards_only_the_runtimes() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        // This test tracks a mostly free address range. In the parallel suite,
        // other tests can map their views in its holes even after both of our
        // allocations succeed. Keep those views out of this address space.
        const CHILD: &str = "TEST_FOREIGN_WINDOW_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = "watch::tests::a_range_over_foreign_memory_guards_only_the_runtimes";
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("run foreign-window test in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "foreign-window child {}: {stdout}{}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        const WINDOW: usize = 4 << 20;
        // In a free 4 MiB-aligned window: plain committed memory (as the
        // process heap's) 1 MiB in, a pool 2 MiB in.
        let (base, foreign, pool) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations in the window it left free, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * WINDOW, MEM_RESERVE, PAGE_READWRITE) as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let base = p.next_multiple_of(WINDOW);
                    let at = |offset: usize, kind: u32| {
                        VirtualAlloc((base + offset) as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) as usize
                    };
                    let (foreign, pool) = (at(1 << 20, 0), at(2 << 20, MEM_WRITE_WATCH));
                    if p != 0 && foreign == base + (1 << 20) && pool == base + (2 << 20) {
                        return Some((base, foreign, pool));
                    }
                    [foreign, pool].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("a free window");
        let t = track(base, WINDOW, true).expect("the pool is tracked");
        let taken = t.take(base, base + WINDOW);
        assert!(taken.iter().any(|&(a, b)| a <= pool && pool + PAGE <= b), "{taken:x?}");
        assert!(!taken.iter().any(|&(a, b)| a < foreign + PAGE && foreign < b), "{taken:x?}");
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(protection(foreign), PAGE_READWRITE, "the other allocation is not");
        drop(t);
        free(foreign);
        free(pool);
    }

    /// A tracker's dirty bit goes back when it goes, and the next tracker
    /// starts dirty on it (everything changed at first).
    #[test]
    fn a_new_tracker_starts_dirty_on_a_bit_given_back() {
        let p = pool(1);
        let a = track(p, PAGE, true).expect("tracked");
        assert_eq!(a.take(p, p + PAGE).len(), 1);
        assert!(a.clean() && clean_bit(a.bit()));
        drop(a);
        let b = track(p, PAGE, true).expect("tracked");
        assert!(!b.clean() && !clean_bit(b.bit()));
        assert!(!clean_bit(None), "no bit: never clean");
        drop(b);
        free(p);
    }

    /// A page with nothing mapped is taken as zeros: `take_split` lists it
    /// apart from the pages to copy.
    #[test]
    fn unmapped_pages_are_taken_apart() {
        // SAFETY: a fresh write-watched reservation of two pages, the first
        // committed; freed below.
        let p = unsafe {
            let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            assert_ne!(VirtualAlloc(p as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
            p
        };
        let t = track(p, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take_split(p, p + 2 * PAGE), (vec![(p, p + PAGE)], vec![(p + PAGE, p + 2 * PAGE)]));
        assert!(t.take(p, p + 2 * PAGE).is_empty(), "both taken");
        drop(t);
        free(p);
    }

    /// A page only partly in the range asked is copied in part and stays
    /// changed; edge pages count whole when the tracked part is covered.
    #[test]
    fn partial_pages_stay_changed() {
        let p = pool(3);
        let t = track(p + 100, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p + 100, p + PAGE + 10), [(p + 100, p + PAGE + 10)]);
        assert!(!t.changed(p / PAGE) && t.changed(p / PAGE + 1));
        assert!(!t.clean(), "a page taken in part stays changed");
        assert_eq!(t.take(p, p + 3 * PAGE), [(p + PAGE, p + 2 * PAGE + 100)]);
        assert!(t.take(p, p + 3 * PAGE).is_empty());
        assert!(t.clean());
        drop(t);
        free(p);
    }

    /// Pages of the ranges armed keep their bytes from before the first
    /// write after they were taken, whichever overlapping ranges armed
    /// them; a page unarmed keeps none until it is armed again, and none
    /// does once the tracker is disarmed.
    #[test]
    fn armed_ranges_keep_their_pages_bytes_from_before_the_first_write() {
        let p = pool(4);
        let t = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let all = || t.take(p, p + 4 * PAGE);
        // SAFETY: (every write below) a byte of our pool; a guarded page
        // faults into the handler, which saves it first where it is armed.
        let write = |page: usize, value: u8| unsafe { ((p + page * PAGE + 8) as *mut u8).write_volatile(value) };
        let saved = |page: usize| t.saved(p / PAGE + page).map(|bytes| bytes[8]);
        all();
        write(0, 1);
        assert_eq!(saved(0), None, "nothing armed yet");
        all();
        // Bytes 100 of page 0 to 1 of page 2: pages 0 to 2, page 3 not.
        t.arm(p + 100, p + 2 * PAGE + 1);
        t.arm(p + PAGE, p + 2 * PAGE);
        t.arm(p + PAGE + 5, p + 2 * PAGE + 1);
        t.unarm(p / PAGE + 1);
        for page in 0..4 {
            write(page, 2);
        }
        assert_eq!([saved(0), saved(1), saved(2), saved(3)], [Some(1), None, Some(0), None]);
        assert_eq!(saved(0), None, "handed out once");
        all();
        // Armed again by a range holding it.
        t.arm(p + PAGE, p + 2 * PAGE);
        write(1, 3);
        write(1, 4);
        assert_eq!(saved(1), Some(2), "from before the first write");
        t.disarm();
        all();
        write(2, 5);
        assert_eq!(saved(2), None, "disarmed");
        drop(t);
        free(p);
    }

    /// Runs armed that touch or overlap merge into one, so a page's check
    /// stays a search however many sub-ranges are armed; pages unarmed in
    /// them stay unarmed until a range holding them is armed again.
    #[test]
    fn adjacent_and_overlapping_armed_runs_coalesce() {
        let mut s = Saved::default();
        // Adjacent: [2k, 2k + 2) end to end, in order and out of it.
        for k in 0..200 {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        let mut s = Saved::default();
        for k in (0..200).rev() {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        // Overlapping, nested and disjoint.
        let mut s = Saved::default();
        s.arm(10, 20);
        s.arm(15, 25);
        assert_eq!(s.armed, [(10, 25)]);
        s.arm(12, 14);
        assert_eq!(s.armed, [(10, 25)], "nested");
        s.arm(40, 50);
        s.arm(0, 5);
        assert_eq!(s.armed, [(0, 5), (10, 25), (40, 50)], "disjoint, sorted");
        s.arm(5, 10);
        assert_eq!(s.armed, [(0, 25), (40, 50)], "touching both sides");
        s.arm(30, 35);
        s.arm(20, 45);
        assert_eq!(s.armed, [(0, 50)], "spanning several");
        s.arm(60, 70);
        s.arm(55, 55);
        assert_eq!(s.armed, [(0, 50), (60, 70)], "an empty run arms nothing");
        assert!(s.armed(0) && s.armed(49) && !s.armed(50) && !s.armed(59));
        assert!(s.armed(60) && s.armed(69) && !s.armed(70) && !s.armed(1000));
        // Unarmed pages stay out of a merged run until armed again.
        s.unarmed.insert(45);
        s.unarmed.insert(65);
        s.arm(50, 60);
        assert_eq!(s.armed, [(0, 70)]);
        assert!(!s.armed(45) && !s.armed(65) && s.armed(55));
        s.arm(44, 46);
        assert!(s.armed(45) && !s.armed(65));
        s.arm(0, 70);
        assert!(s.armed(65) && s.unarmed.is_empty());
    }

    /// Plain committed memory (the C heap) is not tracked; reserved memory
    /// is, reads as taken, and changes when the runtime maps it.
    #[test]
    fn heap_memory_is_not_tracked_and_placeholders_wait_for_mappings() {
        let plain = vec![0u8; 2 * PAGE];
        assert!(track(plain.as_ptr() as usize, plain.len(), true).is_none());
        // SAFETY: a reservation of ours, freed below.
        let r = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(r, 0);
        let t = track(r, 2 * PAGE, true).expect("reserved memory is tracked");
        assert_eq!(t.take(r, r + 2 * PAGE).len(), 1, "copied once (as zeros)");
        assert!(t.take(r, r + 2 * PAGE).is_empty());
        title_memory_remapped(r, PAGE);
        assert_eq!(t.take(r, r + 2 * PAGE), [(r, r + PAGE)]);
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as changed.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        assert_ne!(view, 0);
        assert!(track(view, 2 * PAGE, false).is_none(), "views only where asked");
        let t = track(view, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + 2 * PAGE)]); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(!read(&mut file), "the kernel does not fault into our handler");
        let write = writing(view + 100, 13);
        // A tracker taking the page meanwhile leaves it open.
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        assert!(read(&mut file));
        drop(write);
        // SAFETY: the bytes just read.
        assert_eq!(unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) }, b"from the disk");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        drop(t);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    }

    /// `pages` pages of a fresh pagefile section mapped twice (as the
    /// title's pool view and tiled heap show the same physical pages),
    /// reported as the runtime does when it maps them.
    pub(crate) fn twin_views(pages: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        let len = pages * PAGE;
        // SAFETY: a pagefile section mapped read-write twice; the test
        // keeps both views.
        let (a, b) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
            )
        };
        assert!(a != 0 && b != 0);
        for k in (0..len).step_by(PAGE) {
            title_memory_aliased(b + k, &[a + k]);
        }
        (a, b)
    }

    thread_local! {
        /// `VirtualProtect` calls this thread made in `protect`.
        pub(crate) static PROTECTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// `single` views of one page each side by side, as the runtime's page
    /// mappings make them, then one view of `single` pages: the address of
    /// the first, and of the long one.
    fn views_side_by_side(single: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let len = 2 * single * PAGE;
        // SAFETY: a pagefile section and a placeholder of our own, split
        // and filled with views of the section; the test keeps them.
        unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let base = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(base, 0);
            let map = |at: usize, offset: usize, n: usize| {
                VirtualFree(at as *mut _, n * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    at as *const _,
                    offset as u64,
                    n * PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, at);
            };
            for k in 0..single {
                map(base + k * PAGE, k * PAGE, 1);
            }
            let long = base + single * PAGE;
            map(long, single * PAGE, single);
            (base, long)
        }
    }

    /// Guarding pages of separate views takes one call per view, not a
    /// call over all of them that fails first and then one per page.
    #[test]
    fn takes_guard_one_view_per_call() {
        let calls = || PROTECTS.with(std::cell::Cell::get);
        // Four one-page views and a four-page view, taken together.
        let (base, _) = views_side_by_side(4);
        let t = track(base, 8 * PAGE, true).expect("views are tracked");
        let before = calls();
        assert_eq!(t.take(base, base + 8 * PAGE), [(base, base + 8 * PAGE)]);
        assert_eq!(calls() - before, 5);
        assert!((0..8).all(|k| read_only(base + k * PAGE)));
        drop(t);
        // Each kind alone, written after: the guards catch it.
        let (base, long) = views_side_by_side(4);
        for (at, want) in [(base, 4), (long, 1)] {
            let t = track(at, 4 * PAGE, true).expect("views are tracked");
            let before = calls();
            assert_eq!(t.take(at, at + 4 * PAGE), [(at, at + 4 * PAGE)]);
            assert_eq!(calls() - before, want, "calls for the views at {at:#x}");
            for k in 0..4 {
                assert!(read_only(at + k * PAGE), "page {k} at {at:#x} guarded");
            }
            // Guarded, they mark the tracker when written.
            // SAFETY: a page of the views; the handler opens it.
            unsafe { ((at + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
            assert!(t.changed(at / PAGE + 2));
            assert!(!t.changed(at / PAGE + 1));
        }
    }

    /// A write through another mapping of the same pages marks the tracker
    /// (the guard there faults, the runtime says where else it is mapped);
    /// so does a write the runtime reports at the other mapping.
    #[test]
    fn writes_through_another_mapping_mark_the_tracker() {
        let (a, b) = twin_views(2);
        let t = track(a, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        // SAFETY: the second view of the pages, guarded by the take.
        unsafe { ((b + PAGE + 4) as *mut u32).write_volatile(7) };
        assert!(read_only(a + PAGE), "marked, still guarded: no call to guard it again");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        // SAFETY: the tracked view, which shows the write.
        assert_eq!(unsafe { ((a + PAGE + 4) as *const u32).read_volatile() }, 7);
        drop(writing(b, 8));
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + 2 * PAGE).is_empty());
        // A third mapping made later starts guarded, so its writes count.
        let (c, _) = twin_views(1);
        title_memory_aliased(c, &[a]);
        // SAFETY: a view of ours (another section: only the tracking
        // takes it for `a`'s pages here).
        unsafe { (c as *mut u32).write_volatile(1) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
    }

    /// Pages are reported aliased while the runtime says they are shown
    /// twice, and not after either mapping changes.
    #[test]
    fn aliased_pages_are_found_by_range() {
        let (a, b) = twin_views(3);
        assert!(
            aliased(a, 1) && aliased(b + 2 * PAGE + 5, 10),
            "either view, any byte"
        );
        assert!(aliased(a + PAGE - 1, 2), "a range that reaches a page");
        assert!(!aliased(a, 0), "no bytes");
        let plain = pool(1);
        assert!(!aliased(plain, PAGE));
        free(plain);
        // One page shown once only again: its link goes, the others stay.
        title_memory_remapped(b + PAGE, PAGE);
        assert!(!aliased(a + PAGE, PAGE) && !aliased(b + PAGE, PAGE));
        assert!(aliased(a, PAGE) && aliased(b + 2 * PAGE, PAGE));
        assert!(aliased(a, usize::MAX), "no overflow");
    }

    /// A tracker of one mapping going away leaves the guard its page shares
    /// with a tracker of another mapping, so a write there still counts (it
    /// was opened, and the pages it went unseen in stayed clean).
    #[test]
    fn a_tracker_dropped_on_one_mapping_leaves_the_other_guarded() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        let u = track(b, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert_eq!(u.take(b, b + PAGE), [(b, b + PAGE)]);
        drop(u);
        // SAFETY: the second view, guarded for `t`'s page too.
        unsafe { ((b + 4) as *mut u32).write_volatile(7) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
    }

    /// A retake has every copy of the memory, and of its other mappings,
    /// take it again, and leaves it guarded: a later write still counts.
    #[test]
    fn a_retake_marks_the_copies_and_keeps_the_guard() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        retake(a + PAGE + 16, 32);
        // Marked in both copies, the second mapping's too, still guarded.
        assert!(!t.clean() && !u.clean());
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE));
        assert!(!t.changed(a / PAGE));
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        assert_eq!(protection(b + PAGE), PAGE_READONLY);
        // Taken again (the copies re-copy that page), then guarded and clean.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        // SAFETY: the second view, guarded all along.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        // A retake while marked and guarded, then a drop: nothing breaks.
        retake(a, 2 * PAGE);
        drop(u);
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert!(t.clean());
    }

    /// From notmytempo (`NMT_COPIES=locks`): a take of pages that
    /// are still guarded, with every other mapping of them (a retake marked
    /// them), is made with the lock shared and no protection call; a title
    /// write after it still faults and is seen through both mappings, and
    /// the take after that guards the page that write opened.
    #[test]
    fn a_take_of_guarded_pages_needs_no_protection_call() {
        crate::nmt_copies::tests::set(Some("locks"));
        let calls = || PROTECTS.with(std::cell::Cell::get);
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        retake(a + PAGE + 16, 32);
        assert!(!t.clean() && !u.clean());
        let before = calls();
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert_eq!(calls(), before, "taken with the lock shared");
        assert!(t.clean() && u.clean());
        // SAFETY: the second view, guarded all along: the handler opens it.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE), "the write is seen");
        // The other mapping is open now: guarded again under the lock for writing.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert!(calls() > before);
        let after = calls();
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert_eq!(calls(), after, "both mappings guarded: shared again");
        assert!(t.clean() && u.clean());
        drop((t, u));
        crate::nmt_copies::tests::set(None);
    }

    /// A retake marks host buffer copies holding the memory, not other
    /// trackers of it (a texture's staging): shaders' writes reach only the
    /// copies. A title write still marks both.
    #[test]
    fn a_retake_marks_buffer_copies_alone() {
        let p = pool(2);
        let copy = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let texture = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert_eq!(texture.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        retake(p + PAGE, 16);
        assert!(copy.changed(p / PAGE + 1), "the copy takes it again");
        assert!(!texture.changed(p / PAGE + 1) && texture.clean(), "the texture's tracker is left alone");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: a page of our pool, guarded: the handler opens it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(copy.changed(p / PAGE + 1) && texture.changed(p / PAGE + 1), "a title write marks both");
    }

    /// A write under way on another mapping of a page keeps the page open
    /// there, so taking the page (or marking it taken) through its tracked
    /// mapping must leave it changed and keep what was saved of it; aliasing
    /// a busy mapping to a guarded one must mark the guarded page changed.
    #[test]
    fn a_busy_alias_leaves_the_page_changed_and_keeps_saved_bytes() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        t.arm(a, a + PAGE);
        let write = writing(b, 16);
        assert!(t.changed(a / PAGE));
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.changed(a / PAGE), "take must leave the page changed");
        t.taken(&[a / PAGE]);
        assert!(t.changed(a / PAGE), "taken must leave the page changed");
        // SAFETY: the second view of the page, kept open by `write`.
        unsafe { (b as *mut u32).write_volatile(0x1234) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        drop(write);
        let saved = t.saved(a / PAGE).expect("saved bytes survive");
        assert_eq!(&saved[..4], &[0, 0, 0, 0]);
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + PAGE).is_empty(), "taken once the write ended");
        let (c, _) = twin_views(1);
        let busy_c = writing(c, 16);
        title_memory_aliased(c, &[a]);
        assert!(
            t.changed(a / PAGE),
            "aliasing a busy page marks the tracked one"
        );
        drop(busy_c);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        drop(writing(top, PAGE));
        title_memory_remapped(top, usize::MAX);
    }

    /// From macbox 60c3ac4c: trackers dropped together give write access
    /// back to every page none of them holds any more, as dropped one by one.
    #[test]
    fn trackers_dropped_together_open_their_pages() {
        let p = pool(3);
        let a = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        let c = track(p, PAGE, true).expect("tracked");
        let runs = Tracked::take_many(&[(&a, p, p + 2 * PAGE), (&b, p + PAGE, p + 3 * PAGE)]);
        assert_eq!(runs[0].0, [(p, p + 2 * PAGE)]);
        assert_eq!(runs[1].0, [(p + PAGE, p + 3 * PAGE)]);
        assert!(read_only(p) && read_only(p + PAGE) && read_only(p + 2 * PAGE));
        Tracked::drop_many(vec![a, b]);
        assert!(read_only(p), "still held by the third tracker: stays guarded");
        assert!(writable(p + PAGE) && writable(p + 2 * PAGE), "held by none: open");
        // SAFETY: a committed page of ours, guarded: the handler opens it.
        unsafe { (p as *mut u8).write_volatile(1) };
        assert!(c.changed(p / PAGE));
        Tracked::drop_many(vec![c]);
        assert!(writable(p));
        Tracked::drop_many(Vec::new());
        free(p);
    }

    /// From macbox 60c3ac4c (`NMT_COPIES=locks`): of the pages takes
    /// made together ask for, those guarded already leave their trackers
    /// under the lock's shared side, and only the page a write opened is
    /// guarded again, in one protection call.
    #[test]
    fn takes_made_together_guard_only_the_pages_a_write_opened() {
        crate::nmt_copies::tests::set(Some("locks"));
        let calls = || PROTECTS.with(std::cell::Cell::get);
        let p = pool(3);
        let a = track_copy(p, 3 * PAGE, true).expect("pool memory is tracked");
        let b = track_copy(p + PAGE, 2 * PAGE, true).expect("tracked");
        let reqs = [(&a, p, p + 3 * PAGE), (&b, p + PAGE, p + 3 * PAGE)];
        let runs = Tracked::take_many(&reqs);
        assert_eq!(runs[0].0, [(p, p + 3 * PAGE)]);
        assert_eq!(runs[1].0, [(p + PAGE, p + 3 * PAGE)]);
        assert!(a.clean() && b.clean());
        // Marked, not opened: the copies take all three pages again.
        retake(p, 3 * PAGE);
        // SAFETY: a committed page of ours, guarded: the handler opens it.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        assert!(writable(p + PAGE) && read_only(p) && read_only(p + 2 * PAGE));
        let before = calls();
        let runs = Tracked::take_many(&reqs);
        assert_eq!(runs[0].0, [(p, p + 3 * PAGE)]);
        assert_eq!(runs[1].0, [(p + PAGE, p + 3 * PAGE)]);
        assert_eq!(calls(), before + 1, "only the opened page is guarded again");
        assert!(a.clean() && b.clean());
        assert!(read_only(p) && read_only(p + PAGE) && read_only(p + 2 * PAGE));
        // A write after it is seen by both.
        // SAFETY: as above.
        unsafe { ((p + 2 * PAGE) as *mut u8).write_volatile(2) };
        assert!(a.changed(p / PAGE + 2) && b.changed(p / PAGE + 2));
        drop((a, b));
        crate::nmt_copies::tests::set(None);
        free(p);
    }

    /// From macbox 60c3ac4c: a mapping told of where nothing is tracked,
    /// guarded or linked changes nothing, and a page shown nowhere else
    /// makes no link.
    #[test]
    fn remaps_and_first_showings_of_untracked_memory_change_nothing() {
        let p = pool(2);
        let t = track(p, PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p, p + PAGE), [(p, p + PAGE)]);
        title_memory_remapped(p + PAGE, PAGE);
        title_memory_aliased(p + PAGE, &[]);
        assert!(t.clean() && read_only(p));
        assert!(!aliased(p, 2 * PAGE));
        title_memory_remapped(p, 2 * PAGE);
        assert!(!t.clean() && writable(p), "a remap of tracked memory is told as before");
        drop(t);
        free(p);
    }

    /// From macbox 60c3ac4c (`HOT_OPEN`; run with `--test-threads=1`:
    /// the frame count is the process's): takes made together count frames in
    /// a row. A page written twice in one frame stays guarded, one written in
    /// the next frame too is left open, and after [`RECHECK`] takes it is
    /// guarded again.
    #[test]
    fn takes_made_together_leave_open_what_is_written_frame_after_frame() {
        HOT_OPEN.with(|k| k.set(2));
        let p = pool(3);
        let a = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        let reqs = [(&a, p, p + 2 * PAGE), (&b, p + PAGE, p + 3 * PAGE)];
        let r1 = Tracked::take_many(&reqs);
        assert_eq!(r1[0].0, [(p, p + 2 * PAGE)]);
        assert_eq!(r1[1].0, [(p + PAGE, p + 3 * PAGE)]);
        assert!(read_only(p) && read_only(p + PAGE) && read_only(p + 2 * PAGE));
        // Written again in the same frame: no streak (a streaming burst).
        // SAFETY: committed pool pages; the handler opens the block.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        let r2 = Tracked::take_many(&reqs);
        assert_eq!(r2[0].0, [(p + PAGE, p + 2 * PAGE)]);
        assert_eq!(r2[1].0, [(p + PAGE, p + 2 * PAGE)]);
        assert!(read_only(p + PAGE), "written twice in one frame: stays guarded");
        // The streaks themselves, at frames no test's count has reached: a
        // frame without the page starts its streak again, the frame after
        // the last grows it.
        let (page, far) = ((p + 2 * PAGE) / PAGE, crate::frame::current() + 1000);
        assert!(b.streak_recent_at(&[page], 2, far).is_empty(), "first frame");
        assert!(b.streak_recent_at(&[page], 2, far).is_empty(), "the same frame again");
        assert!(b.streak_recent_at(&[page], 2, far + 3).is_empty(), "after frames without it");
        assert_eq!(b.streak_recent_at(&[page], 2, far + 4), vec![page], "two frames in a row");
        // The next frame, written again: left open by the takes made together.
        crate::frame::advance_for_test();
        // SAFETY: as above.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(2) };
        let _ = Tracked::take_many(&reqs);
        assert!(writable(p + PAGE), "written frame after frame: left open");
        assert!(read_only(p) && read_only(p + 2 * PAGE), "its neighbours stay guarded");
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        for _ in 0..RECHECK {
            let r = Tracked::take_many(&reqs);
            assert_eq!(r[0].0, [(p + PAGE, p + 2 * PAGE)]);
            assert_eq!(r[1].0, [(p + PAGE, p + 2 * PAGE)]);
        }
        assert!(read_only(p + PAGE), "guarded again after RECHECK takes");
        assert!(a.clean() && b.clean());
        Tracked::drop_many(vec![a, b]);
        assert!(writable(p) && writable(p + PAGE) && writable(p + 2 * PAGE));
        HOT_OPEN.with(|k| k.set(0));
        free(p);
    }

    /// From macbox 68188b2a (`HOT_OPEN`; run with `--test-threads=1`):
    /// a descriptor heap's page and a page more than [`OPEN_HOLDERS`] trackers
    /// hold are never left open; one a few textures hold is.
    #[test]
    fn heaps_and_pages_of_many_trackers_are_never_left_open() {
        HOT_OPEN.with(|k| k.set(2));
        let ph = pool(2);
        let heap = track_heap(ph, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(heap.take(ph, ph + 2 * PAGE), [(ph, ph + 2 * PAGE)]);
        assert!(read_only(ph));
        for v in 1u8..=4 {
            // SAFETY: a committed pool page; the handler opens the block.
            unsafe { (ph as *mut u8).write_volatile(v) };
            assert_eq!(heap.take(ph, ph + 2 * PAGE), [(ph, ph + PAGE)]);
            assert!(read_only(ph), "a heap's page stays guarded (take {v})");
            assert!(heap.clean());
        }
        drop(heap);

        let pm = pool(1);
        let few: Vec<Tracked> = (0..3).map(|_| track(pm, PAGE, true).expect("tracked")).collect();
        let few_reqs: Vec<(&Tracked, usize, usize)> = few.iter().map(|t| (t, pm, pm + PAGE)).collect();
        let _ = Tracked::take_many(&few_reqs);
        assert!(read_only(pm));
        for v in 1u8..=3 {
            crate::frame::advance_for_test();
            // SAFETY: as above.
            unsafe { (pm as *mut u8).write_volatile(v) };
            let _ = Tracked::take_many(&few_reqs);
        }
        assert!(writable(pm), "a page three textures hold, written every frame, is left open");
        drop(few_reqs);
        Tracked::drop_many(few);

        let ps = pool(1);
        let many: Vec<Tracked> = (0..=OPEN_HOLDERS).map(|_| track(ps, PAGE, true).expect("tracked")).collect();
        let many_reqs: Vec<(&Tracked, usize, usize)> = many.iter().map(|t| (t, ps, ps + PAGE)).collect();
        let _ = Tracked::take_many(&many_reqs);
        assert!(read_only(ps));
        for v in 1u8..=3 {
            crate::frame::advance_for_test();
            // SAFETY: as above.
            unsafe { (ps as *mut u8).write_volatile(v) };
            let _ = Tracked::take_many(&many_reqs);
            assert!(read_only(ps), "a page 65 trackers hold stays guarded (frame {v})");
        }
        drop(many_reqs);
        Tracked::drop_many(many);
        HOT_OPEN.with(|k| k.set(0));
        free(ph);
        free(pm);
        free(ps);
    }

    /// `WATCH_STRIPES` (from macbox 68188b2a): a stripe is 64 blocks,
    /// 64 locks are shared out by its number, and the pages of a call are
    /// grouped by lock in their order.
    #[test]
    fn pages_are_grouped_by_their_stripe_lock() {
        assert_eq!((page_stripe(0), page_stripe(63), page_stripe(64)), (0, 0, 1));
        assert_eq!(page_stripe(64 * 64), 0, "the 65th stripe shares the first lock");
        let by = group_by_stripe(&[1, 2, 64, 65, 64 * 64 + 3, 64 * 65]);
        assert_eq!(by, vec![(0, vec![1, 2, 64 * 64 + 3]), (1, vec![64, 65, 64 * 65])]);
        assert!(group_by_stripe(&[]).is_empty());
    }

    /// From macbox 68188b2a (either way of locking; run the whole module once
    /// with `WATCH_STRIPES=1` too): while one thread faults on a
    /// page and another keeps taking it, a write of ours announced by
    /// [`writing`] finds its pages writable for as long as it lasts.
    #[test]
    fn a_write_of_ours_finds_its_pages_open_among_faults_and_takes() {
        let p = pool(2);
        let t = Arc::new(track(p, 2 * PAGE, true).expect("pool memory is tracked"));
        let _ = t.take(p, p + 2 * PAGE);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let taker = {
            let (t, stop) = (t.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    let _ = Tracked::take_many(&[(&*t, p, p + 2 * PAGE)]);
                }
            })
        };
        let writer = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut v = 1u8;
                while !stop.load(Ordering::Acquire) {
                    // SAFETY: a committed pool page of this test; the handler opens the block.
                    unsafe { (p as *mut u8).write_volatile(v) };
                    v = v.wrapping_add(1);
                }
            })
        };
        for _ in 0..80 {
            let _w = writing(p, 2 * PAGE);
            assert!(writable(p) && writable(p + PAGE), "open while the write lasts");
        }
        stop.store(true, Ordering::Release);
        taker.join().expect("the taking thread");
        writer.join().expect("the writing thread");
        drop(t);
        free(p);
    }

    /// From macbox 68188b2a (either way of locking): threads writing pages
    /// of several pools while they are taken together lose no write: one made
    /// after the last take is found by the next.
    #[test]
    fn faults_and_takes_made_together_lose_no_write() {
        let bases: Vec<usize> = (0..4).map(|_| pool(2)).collect();
        let trackers: Vec<Arc<Tracked>> =
            bases.iter().map(|&b| Arc::new(track(b, 2 * PAGE, true).expect("pool memory is tracked"))).collect();
        let take_all = || {
            let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (&**t, t.start, t.end)).collect();
            Tracked::take_many(&reqs)
        };
        let _ = take_all();
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut threads = Vec::new();
        for (k, &base) in bases.iter().enumerate() {
            let done = done.clone();
            threads.push(std::thread::spawn(move || {
                for step in 1u8..=40 {
                    // SAFETY: committed pool pages of this test; the handler opens the blocks.
                    unsafe {
                        (base as *mut u8).write_volatile(step.wrapping_add(k as u8));
                        ((base + PAGE) as *mut u8).write_volatile(step);
                    }
                    std::thread::yield_now();
                }
                done.store(true, Ordering::Release);
            }));
        }
        for _ in 0..80 {
            let _ = take_all();
            if done.load(Ordering::Acquire) {
                break;
            }
        }
        for thread in threads {
            thread.join().expect("a writing thread");
        }
        let _ = take_all();
        for (k, &base) in bases.iter().enumerate() {
            // SAFETY: as above.
            unsafe { (base as *mut u8).write_volatile(0xa0 + k as u8) };
        }
        for (k, (copy, zero)) in take_all().iter().enumerate() {
            assert!(zero.is_empty());
            assert!(copy.iter().any(|&(a, b)| a <= bases[k] && bases[k] < b), "the last write to pool {k} is seen");
        }
        let owned: Vec<Tracked> =
            trackers.into_iter().map(|t| Arc::try_unwrap(t).unwrap_or_else(|_| panic!("the only owner"))).collect();
        Tracked::drop_many(owned);
        for base in bases {
            free(base);
        }
    }

    /// From macbox 68188b2a (either way of locking): several threads faulting
    /// on one page while another thread guards it again and again are each
    /// given write access back (none is passed on as not ours), and a write
    /// after it all is seen.
    #[test]
    fn faults_on_one_page_guarded_again_and_again_are_all_ours() {
        use std::sync::atomic::AtomicUsize;
        let base = pool(2);
        let t = Arc::new(track_heap(base, 2 * PAGE, false).expect("pool memory is tracked"));
        assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + 2 * PAGE)]);
        let writing_threads = Arc::new(AtomicUsize::new(4));
        let mut writers = Vec::new();
        for w in 0..4usize {
            let left = writing_threads.clone();
            writers.push(std::thread::spawn(move || {
                for step in 0..400u32 {
                    let off = ((w * 64 + (step as usize % 8) * 8) % PAGE) & !3;
                    // SAFETY: inside this test's pool; the handler opens the blocks.
                    unsafe {
                        ((base + off) as *mut u32).write_volatile(step.wrapping_add(1));
                        ((base + PAGE + off) as *mut u32).write_volatile(step.wrapping_add(1));
                    }
                    if step % 4 == 0 {
                        std::thread::yield_now();
                    }
                }
                left.fetch_sub(1, Ordering::Release);
            }));
        }
        let taker = {
            let (t, left) = (t.clone(), writing_threads.clone());
            std::thread::spawn(move || {
                let mut takes = 0usize;
                while left.load(Ordering::Acquire) > 0 || takes < 40 {
                    let _ = t.take(base, base + 2 * PAGE);
                    takes += 1;
                }
            })
        };
        for writer in writers {
            writer.join().expect("a writing thread, every fault of which was ours");
        }
        taker.join().expect("the taking thread");
        let _ = t.take(base, base + 2 * PAGE);
        // SAFETY: a guarded pool page.
        unsafe { (base as *mut u32).write_volatile(0xcafe_babe) };
        assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + PAGE)]);
        drop(t);
        free(base);
    }

    /// From macbox 68188b2a: trackers made together are the trackers `track`
    /// makes one by one, and writes told together (`WATCH_BATCH`, and
    /// without it) open and mark every page told, as told one by one.
    #[test]
    fn trackers_made_together_and_writes_told_together_are_as_one_by_one() {
        let p = pool(4);
        let made = track_many(&[
            (p + 3 * PAGE, PAGE, true),
            (p + PAGE, PAGE, true),
            (p, PAGE, true),
            (p + 2 * PAGE, PAGE, true),
            (p, 0, true),
        ]);
        assert!(made[4].is_none(), "no length: no tracker");
        let trackers: Vec<Tracked> = made.into_iter().take(4).map(|t| t.expect("pool memory is tracked")).collect();
        assert!(trackers.iter().all(|t| !t.clean()), "changed at first");
        let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (t, t.start, t.end)).collect();
        for told_together in [false, true] {
            let runs = Tracked::take_many(&reqs);
            for (run, t) in runs.iter().zip(&trackers) {
                assert_eq!(*run, (vec![(t.start, t.end)], Vec::new()));
            }
            assert!(trackers.iter().all(Tracked::clean));
            assert!((0..4).all(|k| read_only(p + k * PAGE)));
            BATCH.with(|b| b.set(Some(told_together)));
            title_memory_written_pages(&[p + 2 * PAGE, p, p + 3 * PAGE, p + PAGE]);
            BATCH.with(|b| b.set(None));
            assert!((0..4).all(|k| writable(p + k * PAGE)), "told together: {told_together}");
            assert!(trackers.iter().all(|t| !t.clean()), "told together: {told_together}");
        }
        // Nothing tracked there: nothing done.
        BATCH.with(|b| b.set(Some(true)));
        title_memory_written_pages(&[]);
        BATCH.with(|b| b.set(None));
        drop(reqs);
        Tracked::drop_many(trackers);
        free(p);
    }

    /// From macbox 68188b2a (`WATCH_BATCH`): the pages of a mapping
    /// told together are linked and, where the page is guarded elsewhere,
    /// guarded, as told one by one: a write through the new mapping marks the
    /// tracker at the other.
    #[test]
    fn mappings_told_together_are_linked_and_guarded() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        let len = 2 * PAGE;
        // SAFETY: a pagefile section mapped read-write twice; the test keeps
        // both views.
        let (a, b) = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
            assert!(!section.is_null());
            (
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
            )
        };
        assert!(a != 0 && b != 0);
        let t = track(a, len, true).expect("views are tracked");
        assert_eq!(t.take(a, a + len), [(a, a + len)]);
        assert!(writable(b) && writable(b + PAGE), "not linked yet");
        BATCH.with(|x| x.set(Some(true)));
        title_memory_aliased_many(&[(b, vec![a]), (b + PAGE, vec![a + PAGE]), (b, Vec::new())]);
        BATCH.with(|x| x.set(None));
        assert!(aliased(a, len) && aliased(b, len));
        assert!(read_only(b) && read_only(b + PAGE), "guarded at the new mapping too");
        assert!(t.clean());
        // SAFETY: the second view, guarded: the handler opens it.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert!(t.changed((a + PAGE) / PAGE) && !t.changed(a / PAGE), "the write is seen at the other mapping");
        title_memory_remapped(b, len);
        drop(t);
    }
}
