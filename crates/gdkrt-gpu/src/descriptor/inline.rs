//! mac: views named whole in their records, after fxceless's work
//! (`VIEW_INLINE`, 578d459c there; `crate::mac_switches::view_inline`,
//! off by default).
//!
//! A record is the tag and two words, `i` and `generation`. Without the
//! switch both name an entry of the view table (`super::VIEWS`). The title
//! writes some 14,000 constant buffer views a frame, each at the address its
//! constants have that frame, and nothing releases a view without a
//! resource object, so the table and its index grow for the run (the port:
//! 2.45 million entries, 1 GB after four minutes; 64bitMango: ~0.28 GB a
//! minute, and ~40 ms a frame of waits for the table's lock, which every
//! new view takes alone). With the switch the top two bits of `generation`
//! say what the other 62 bits are: [`CONSTANT`], a constant buffer view,
//! whole; [`PLACED`] (`=all` only), a view of placed memory: its address and
//! the number of its shape (the view without its address: as many as the
//! title has kinds of textures and buffers, however often it moves them).
//! Table generations stay below those bits ([`GENERATIONS`]). Records of
//! either kind never go stale: they name no resource object.

// The readers are Windows and test code (`super::view_at`, the heap sync).
#![cfg_attr(not(any(windows, test)), allow(dead_code))]

use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::View;
use crate::fast_hash::{FastBuild, FastMap};

/// Where the kind sits in a record's `generation` word.
pub(super) const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
pub(super) const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
/// A constant buffer view, whole.
pub(super) const CONSTANT: u32 = 1;
/// A view of placed memory: its address and shape number.
pub(super) const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
pub(super) type Shape = (bool, [u32; 14], [u32; 14]);

/// Where each shape of a placed view named whole is in the list: its number.
/// A lock of its own, apart from the table's; taken alone to add a shape.
///
/// mac: a hash map (it was a `BTreeMap`, never walked in order: found in and
/// added to only), and asked only for a shape the asking thread has not just
/// asked for ([`NUMBERS`]). The profile of 1 December (five recording threads
/// writing placed views for their draws) had 6.1 ms a frame in the tree's
/// search, which compares up to 29 words a key at each step, and the lock's
/// count going from thread to thread at every record written and read.
static SHAPE_INDEX: std::sync::RwLock<FastMap<Shape, u32>> =
    std::sync::RwLock::new(FastMap::with_hasher(FastBuild));

/// The list's shapes by number, in blocks of [`BLOCK`] made as the list
/// grows and never freed or moved, so that a shape is read with no lock
/// ([`shape_at`]): every slot a draw binds reads one. A shape is written
/// once, under [`SHAPE_INDEX`] taken alone, before [`SHAPE_COUNT`] counts
/// it, and never changes after.
static SHAPE_BLOCKS: [AtomicPtr<Shape>; BLOCKS] = [const { AtomicPtr::new(std::ptr::null_mut()) }; BLOCKS];
/// The shapes in the list.
static SHAPE_COUNT: AtomicU32 = AtomicU32::new(0);
const BLOCK_SHIFT: u32 = 10;
/// Shapes in a block (119 KiB of them).
const BLOCK: usize = 1 << BLOCK_SHIFT;
/// Blocks the list can have.
const BLOCKS: usize = SHAPES >> BLOCK_SHIFT;

/// Shapes a thread remembers the numbers of ([`NUMBERS`]), a power of two.
const REMEMBERED: usize = 1024;
const _: () = assert!(REMEMBERED.is_power_of_two() && BLOCKS << BLOCK_SHIFT == SHAPES);

thread_local! {
    /// The numbers of the shapes this thread asked for last, each at the
    /// place its hash names (number + 1 and the shape; 0: none). Empty
    /// until the thread writes a placed view, then [`REMEMBERED`] places. A
    /// shape's number never changes, so what is remembered stays true.
    static NUMBERS: std::cell::RefCell<Vec<(u32, Shape)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Shape `number` of the list, if it has that many.
fn shape_at(number: usize) -> Option<Shape> {
    if number >= SHAPE_COUNT.load(Ordering::Acquire) as usize {
        return None;
    }
    let block = SHAPE_BLOCKS[number >> BLOCK_SHIFT].load(Ordering::Acquire);
    // SAFETY: the count holds `number`, and it is stored after the shape's
    // block is made and stored and the shape written in it
    // (`shape_number_shared`); a block is never freed, and a counted shape
    // never written again.
    Some(unsafe { block.add(number & (BLOCK - 1)).read() })
}

/// The kind a record's `generation` word says (0: a table entry).
pub(super) fn kind(generation: u32) -> u32 {
    generation >> KIND_SHIFT
}

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    ((unordered, *resource, rest), u64::from(desc[10]) | u64::from(desc[11]) << 32)
}

/// The number of `shape`, a new one if it is not there yet; `None` when the
/// shapes are full (the view is then a table entry).
///
/// mac: from what this thread remembers ([`NUMBERS`]) where it does, with no
/// lock; else from the index ([`shape_number_shared`]), and remembered.
fn shape_number(shape: Shape) -> Option<u32> {
    use std::hash::BuildHasher;
    let place = FastBuild.hash_one(shape) as usize & (REMEMBERED - 1);
    let remembered = NUMBERS.with(|numbers| match numbers.borrow().get(place) {
        Some((number, of)) if *number != 0 && *of == shape => Some(*number - 1),
        _ => None,
    });
    if remembered.is_some() {
        return remembered;
    }
    let at = shape_number_shared(shape)?;
    NUMBERS.with(|numbers| {
        let mut numbers = numbers.borrow_mut();
        if numbers.is_empty() {
            numbers.resize(REMEMBERED, (0, (false, [0; 14], [0; 14])));
        }
        numbers[place] = (at + 1, shape);
    });
    Some(at)
}

/// [`shape_number`] from the index all threads share.
fn shape_number_shared(shape: Shape) -> Option<u32> {
    if let Some(&at) = SHAPE_INDEX.read().unwrap_or_else(|e| e.into_inner()).get(&shape) {
        return Some(at);
    }
    let mut index = SHAPE_INDEX.write().unwrap_or_else(|e| e.into_inner());
    if let Some(&at) = index.get(&shape) {
        return Some(at);
    }
    // Changed under the index's lock taken alone, as here.
    let at = SHAPE_COUNT.load(Ordering::Relaxed) as usize;
    if at >= SHAPES {
        return None;
    }
    let block = &SHAPE_BLOCKS[at >> BLOCK_SHIFT];
    let mut start = block.load(Ordering::Relaxed);
    if start.is_null() {
        // Kept for the run, as the list's memory was.
        start = Box::leak(vec![(false, [0u32; 14], [0u32; 14]); BLOCK].into_boxed_slice()).as_mut_ptr();
        block.store(start, Ordering::Release);
    }
    // SAFETY: inside the block (`BLOCK` shapes); the count does not hold
    // shape `at` yet, so no thread reads it (`shape_at`), and the lock
    // keeps other writers out.
    unsafe { start.add(at & (BLOCK - 1)).write(shape) };
    SHAPE_COUNT.store(at as u32 + 1, Ordering::Release);
    index.insert(shape, at as u32);
    Some(at as u32)
}

/// The record words that name `view` whole, if `placed` (`=all`) allows its
/// kind and it fits; `None`: the view is a table entry, as without the
/// switch.
pub(super) fn words(view: &View, placed: bool) -> Option<[u32; 2]> {
    match view {
        View::Constant(address, size) => constant_words(*address, *size),
        View::Placed(unordered, resource, desc) if placed => {
            let (shape, address) = shape_of(*unordered, resource, desc);
            if address >> PLACED_ADDRESS_BITS != 0 {
                return None;
            }
            let shape = shape_number(shape)?;
            Some(kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address))
        }
        _ => None,
    }
}

/// The view the record words `i` and `generation` of kind [`CONSTANT`] or
/// [`PLACED`] name; `None` for another kind, or a shape not made here.
pub(super) fn view_of(i: u32, generation: u32) -> Option<View> {
    match kind(generation) {
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => {
            let payload = payload(i, generation);
            let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
            let (unordered, resource, rest) = shape_at((payload >> PLACED_ADDRESS_BITS) as usize)?;
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&rest[..10]);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            desc[12..].copy_from_slice(&rest[10..]);
            Some(View::Placed(unordered, resource, desc))
        }
        _ => None,
    }
}

/// From macbox 68188b2a: the address and size of the constant buffer view the record words
/// name ([`view_of`]'s `View::Constant`, without the view); `None` for another kind.
#[inline]
pub(super) fn constant_parts(i: u32, generation: u32) -> Option<(u64, u32)> {
    if kind(generation) != CONSTANT {
        return None;
    }
    match constant_of(i, generation) {
        View::Constant(address, size) => Some((address, size)),
        _ => None,
    }
}

/// From macbox 68188b2a: the shape number and the address of the placed view the record
/// words name; `None` for another kind. The shape may not be there ([`shape_by_id`]).
#[inline]
pub(super) fn placed_parts(i: u32, generation: u32) -> Option<(u32, u64)> {
    if kind(generation) != PLACED {
        return None;
    }
    let payload = payload(i, generation);
    Some(((payload >> PLACED_ADDRESS_BITS) as u32, payload & ((1 << PLACED_ADDRESS_BITS) - 1)))
}

/// From macbox 68188b2a: shape `id` of the list, if it has that many (there through a
/// thread's cache of the locked list; here the list is read with no lock, [`shape_at`]).
#[inline]
pub(super) fn shape_by_id(id: u32) -> Option<Shape> {
    shape_at(id as usize)
}

/// Whether the record words of an inline kind name a view (what
/// [`view_of`] would find): constant views always, placed views when their
/// shape is there.
pub(super) fn current(i: u32, generation: u32) -> bool {
    match kind(generation) {
        CONSTANT => true,
        PLACED => {
            let shape = (payload(i, generation) >> PLACED_ADDRESS_BITS) as usize;
            shape < SHAPE_COUNT.load(Ordering::Acquire) as usize
        }
        _ => false,
    }
}

/// The shapes of placed views kept (for the views line).
#[cfg(windows)]
pub(super) fn shapes() -> usize {
    SHAPE_COUNT.load(Ordering::Acquire) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes up
    /// to 4 MiB; what does not fit says so (the port's test).
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(kind(generation), CONSTANT);
                assert!(current(i, generation));
                assert_eq!(view_of(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// Placed views are named whole only with `=all`; one shape stands for
    /// the views alike at any address below 1 TiB, unordered ones are
    /// another; memory past 1 TiB is a table entry.
    #[test]
    fn placed_views_share_a_shape() {
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee1_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a71_0000 + k as u32);
        let view = |unordered, desc: [u32; 16]| View::Placed(unordered, resource, desc);
        assert_eq!(words(&view(false, desc), false), None, "not without =all");
        let mut seen = None;
        for n in 0..1000u64 {
            let address = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            let [i, generation] = words(&view(false, desc), true).expect("fits");
            assert_eq!(kind(generation), PLACED);
            assert!(current(i, generation));
            assert_eq!(view_of(i, generation), Some(view(false, desc)));
            let shape = payload(i, generation) >> PLACED_ADDRESS_BITS;
            assert_eq!(*seen.get_or_insert(shape), shape, "one shape");
        }
        let [i, generation] = words(&view(true, desc), true).expect("fits");
        assert_ne!(payload(i, generation) >> PLACED_ADDRESS_BITS, seen.unwrap(), "unordered: another shape");
        assert_eq!(view_of(i, generation), Some(view(true, desc)));
        (desc[10], desc[11]) = (0, 0x100);
        assert_eq!(words(&view(false, desc), true), None, "past 1 TiB");
    }

    /// mac: a shape has one number whichever thread asks and however often
    /// (from what the thread remembers, from the index, or new), its views
    /// read back alike on every thread, and both hold past what a thread
    /// remembers ([`REMEMBERED`]) and past a block of the list ([`BLOCK`]).
    #[test]
    fn shapes_keep_their_numbers_across_threads() {
        const EACH: u32 = 3 * REMEMBERED as u32 + 100;
        let view = |thread: u32, n: u32| {
            let resource: [u32; 14] = std::array::from_fn(|k| 0xacc0_0000 + thread * 0x1_0000 + n + k as u32);
            let mut desc: [u32; 16] = std::array::from_fn(|k| 0x5a5a_0000 + n * 3 + k as u32);
            let address = 0x1_c525_0000 + u64::from(n) * 0x1_0000;
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(n.is_multiple_of(5), resource, desc)
        };
        let number = |words: [u32; 2]| payload(words[0], words[1]) >> PLACED_ADDRESS_BITS;
        // Thread 0's shapes are asked for by every thread at once; the
        // others are a thread's own.
        let asked: Vec<Vec<(u32, [u32; 2])>> = std::thread::scope(|scope| {
            let threads: Vec<_> = (1..=4u32)
                .map(|thread| {
                    scope.spawn(move || {
                        let mut got = Vec::new();
                        for n in 0..EACH {
                            for of in [0, thread] {
                                let words = words(&view(of, n), true).expect("fits");
                                assert_eq!(view_of(words[0], words[1]), Some(view(of, n)));
                                assert!(current(words[0], words[1]));
                                if of == 0 {
                                    got.push((n, words));
                                }
                            }
                        }
                        // Again: mostly not remembered any more (there are
                        // more shapes than places), some remembered.
                        for n in 0..EACH {
                            for of in [0, thread] {
                                let again = words(&view(of, n), true).expect("fits");
                                assert_eq!(view_of(again[0], again[1]), Some(view(of, n)));
                            }
                            assert_eq!(words(&view(0, n), true), Some(got[n as usize].1));
                        }
                        got
                    })
                })
                .collect();
            threads.into_iter().map(|t| t.join().expect("no panic")).collect()
        });
        let mut numbers = std::collections::BTreeSet::new();
        for (n, words) in &asked[0] {
            for other in &asked[1..] {
                assert_eq!(other[*n as usize], (*n, *words), "one number on every thread");
            }
            // Read on a thread that never asked for it.
            assert_eq!(view_of(words[0], words[1]), Some(view(0, *n)));
            assert!(numbers.insert(number(*words)), "a number of its own");
        }
        assert!(numbers.len() > BLOCK, "past a block");
        // The same shape at another address: its number, from memory or not.
        let View::Placed(unordered, resource, mut desc) = view(0, 7) else { unreachable!() };
        (desc[10], desc[11]) = (0x2000_0000, 0x3);
        let moved = words(&View::Placed(unordered, resource, desc), true).expect("fits");
        assert_eq!(number(moved), number(asked[0][7].1));
        assert_eq!(view_of(moved[0], moved[1]), Some(View::Placed(unordered, resource, desc)));
    }

    /// From macbox 68188b2a (`METAL_HEAP_INLINE`): the parts of a record are those
    /// of the view it names: a constant view's address and size, a placed view's address
    /// and the shape that with it makes the view; a record of another kind has neither,
    /// and a shape not in the list is none.
    #[test]
    fn the_parts_of_a_record_are_those_of_its_view() {
        let constants = [(0u64, 0u32), (0x2602_0000, 256), (0x7ffd_a34f_0000, 65536), (0x1000, (1 << 14) - 1)];
        for (address, size) in constants {
            let [i, generation] = constant_words(address, size).expect("fits");
            assert_eq!(constant_parts(i, generation), Some((address, size)));
            assert_eq!(view_of(i, generation), Some(View::Constant(address, size)));
            assert_eq!(placed_parts(i, generation), None, "a constant view is no placed one");
        }
        let resource: [u32; 14] = std::array::from_fn(|k| 0x9a27_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x9a57_0000 + k as u32);
        let placed = [(false, 0xd_4940_0000u64), (true, 0xd_4940_0000), (false, 0x1_0000), (true, 0xff_ffff_0000)];
        for (unordered, address) in placed {
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            let view = View::Placed(unordered, resource, desc);
            let [i, generation] = words(&view, true).expect("fits");
            let (id, at) = placed_parts(i, generation).expect("a placed view");
            assert_eq!(at, address);
            assert_eq!(constant_parts(i, generation), None, "a placed view is no constant one");
            let (shape_unordered, shape_resource, rest) = shape_by_id(id).expect("its shape is there");
            let mut again = [0u32; 16];
            again[..10].copy_from_slice(&rest[..10]);
            (again[10], again[11]) = (at as u32, (at >> 32) as u32);
            again[12..].copy_from_slice(&rest[10..]);
            assert_eq!(View::Placed(shape_unordered, shape_resource, again), view);
            assert_eq!(view_of(i, generation), Some(view));
        }
        // A table record, and a placed record of a shape the list does not hold.
        assert_eq!(constant_parts(5, 1), None);
        assert_eq!(placed_parts(5, 1), None);
        let last = SHAPES as u64 - 1;
        let [i, generation] = kind_words(PLACED, (last << PLACED_ADDRESS_BITS) | 0x1_0000);
        assert_eq!(placed_parts(i, generation), Some((last as u32, 0x1_0000)));
        assert_eq!(shape_by_id(last as u32), None, "no such shape");
        assert_eq!(view_of(i, generation), None);
    }

    /// Other views are never named whole, and a table record's words read
    /// as no inline kind.
    #[test]
    fn other_views_stay_entries() {
        assert_eq!(words(&View::Shader(0x1000, None), true), None);
        assert_eq!(words(&View::Sampler([1; 13]), true), None);
        assert_eq!(kind(GENERATIONS), 0);
        assert!(!current(5, 1));
        assert_eq!(view_of(5, 1), None);
    }
}
