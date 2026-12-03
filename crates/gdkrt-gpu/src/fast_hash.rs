//! mac: a fast hasher for the maps the title's recording threads look into
//! for every draw.
//!
//! `std`'s maps hash with SipHash-1-3 under a random key, made to resist
//! keys someone chooses. The keys here are ours (Metal handles, wrap ids,
//! slot indices, heap addresses, view shapes), and the profile of
//! 1 December (the Metal path, five recording threads, under Rosetta) put
//! 7.5 ms a frame in it: `sip::Hasher::write` 3.1, `hash_one::<&u64>` 2.7,
//! `hash_one::<&(usize, u32)>` 1.8. This one is one widening multiply a
//! word, its two halves folded together (written here: no dependency).
//!
//! A map hashed this way holds what the same map hashed by `std` holds:
//! only the order of iteration differs, and that order was already a
//! different one in every map and every run (`RandomState`), so nothing can
//! have relied on it.
//!
//! Plain std, so its tests run everywhere.

// The users are Windows and test code, and each came in a change of its own:
// a part none of them uses yet is no warning.
#![allow(dead_code)]

use std::hash::{BuildHasher, Hasher};

/// The multiplier: odd, with its bits spread.
const K: u64 = 0xf135_7aea_2e62_a9c5;
/// The state before the first word (not 0: a first word of 0 would leave 0).
const START: u64 = 0x9e37_79b9_7f4a_7c15;

/// The hasher: each word is mixed into the state by a 64 by 64 bit multiply
/// whose 128-bit product's halves are folded together.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastHasher(u64);

impl FastHasher {
    #[inline]
    fn word(&mut self, word: u64) {
        // Two numbers below 2^64: the product fits.
        let product = u128::from(self.0 ^ word) * u128::from(K);
        self.0 = product as u64 ^ (product >> 64) as u64;
    }
}

impl Hasher for FastHasher {
    /// The folded product as it is: the map takes a place from its low bits
    /// and a tag from its top seven, and the fold leaves every bit of the
    /// words in both (the low half of a product alone holds, in its low
    /// bits, the low bits of the words only: a table of handles, all
    /// multiples of 16, would use a sixteenth of its places).
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    /// Bytes eight at a time, the last ones filled up with zeros. (`Hash`
    /// for slices and strings writes their length or an end mark itself.)
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut eights = bytes.chunks_exact(8);
        for eight in &mut eights {
            let mut word = [0u8; 8];
            word.copy_from_slice(eight);
            self.word(u64::from_le_bytes(word));
        }
        let rest = eights.remainder();
        if !rest.is_empty() {
            let mut word = [0u8; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.word(u64::from_le_bytes(word));
        }
    }

    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.word(u64::from(n));
    }

    #[inline]
    fn write_u16(&mut self, n: u16) {
        self.word(u64::from(n));
    }

    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.word(u64::from(n));
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.word(n);
    }

    #[inline]
    fn write_u128(&mut self, n: u128) {
        self.word(n as u64);
        self.word((n >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.word(n as u64);
    }
}

/// Makes [`FastHasher`]s: no key, so two maps hash alike.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FastBuild;

impl BuildHasher for FastBuild {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> FastHasher {
        FastHasher(START)
    }
}

/// A `HashMap` hashed by [`FastHasher`]: made with `FastMap::default()`, or
/// in a `static` with `FastMap::with_hasher(FastBuild)`.
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastBuild>;
/// A `HashSet` hashed by [`FastHasher`].
pub(crate) type FastSet<T> = std::collections::HashSet<T, FastBuild>;

#[cfg(test)]
mod tests {
    use super::*;

    /// A map made where a `static` is: `with_hasher` in a constant.
    static IN_A_STATIC: std::sync::Mutex<FastMap<u64, u32>> =
        std::sync::Mutex::new(FastMap::with_hasher(FastBuild));

    /// The maps hold what `std`'s hold, for the kinds of keys they are used
    /// with: handles, pairs of an address and a number, a placed view's
    /// shape.
    #[test]
    fn maps_hold_what_std_maps_hold() {
        let mut fast: FastMap<u64, u64> = FastMap::default();
        let mut std_map = std::collections::HashMap::new();
        for n in 0..10_000u64 {
            let key = 0x7f82_0000_0000 + n * 16;
            assert_eq!(fast.insert(key, n), std_map.insert(key, n));
        }
        for n in (0..10_000u64).step_by(3) {
            let key = 0x7f82_0000_0000 + n * 16;
            assert_eq!(fast.remove(&key), std_map.remove(&key));
        }
        assert_eq!(fast.len(), std_map.len());
        for n in 0..10_001u64 {
            let key = 0x7f82_0000_0000 + n * 16;
            assert_eq!(fast.get(&key), std_map.get(&key), "{key:#x}");
        }

        let mut pairs: FastSet<(usize, u32)> = FastSet::default();
        for heap in [0x1_4000_0000usize, 0x1_4000_0040, 0x2_0000_0000] {
            for chunk in 0..1200u32 {
                assert!(pairs.insert((heap, chunk)));
            }
        }
        assert_eq!(pairs.len(), 3600);
        assert!(pairs.contains(&(0x1_4000_0040, 1199)));
        assert!(!pairs.contains(&(0x1_4000_0040, 1200)));
        assert!(!pairs.insert((0x2_0000_0000, 7)));

        type Shape = (bool, [u32; 14], [u32; 14]);
        let shape = |n: u32| -> Shape { (n % 2 == 1, std::array::from_fn(|k| n / 2 + k as u32), [n; 14]) };
        let mut shapes: FastMap<Shape, u32> = FastMap::default();
        for n in 0..5000u32 {
            assert_eq!(shapes.insert(shape(n), n), None);
        }
        for n in 0..5000u32 {
            assert_eq!(shapes.get(&shape(n)), Some(&n));
        }
        assert_eq!(shapes.get(&shape(5000)), None);

        let mut map = IN_A_STATIC.lock().unwrap();
        map.insert(5, 6);
        assert_eq!(map.get(&5), Some(&6));
    }

    /// A key hashes to the same word every time and in every map, and the
    /// integer writes agree with one another (a `u32` key and the same
    /// number as a `u64` are one word each).
    #[test]
    fn a_key_hashes_alike_every_time() {
        for key in [0u64, 1, 0x10, 0x7f82_6491_e910, u64::MAX] {
            assert_eq!(FastBuild.hash_one(key), FastBuild.hash_one(key));
        }
        assert_eq!(FastBuild.hash_one(7u32), FastBuild.hash_one(7u64));
        assert_eq!(FastBuild.hash_one(7usize), FastBuild.hash_one(7u64));
        assert_ne!(FastBuild.hash_one((1usize, 2u32)), FastBuild.hash_one((2usize, 1u32)));
    }

    /// The low bits of the hashes of handles (multiples of 16 from one
    /// allocator), of small numbers (slot indices) and of numbers that
    /// differ in their upper half take as many of a table's places as keys
    /// thrown at random would, and so do the top seven (the map's tag).
    #[test]
    fn nearby_keys_spread_over_a_table() {
        let places = |keys: &mut dyn Iterator<Item = u64>, of: fn(u64) -> usize, table: usize| {
            let mut taken = vec![false; table];
            for key in keys {
                taken[of(FastBuild.hash_one(key))] = true;
            }
            taken.iter().filter(|&&t| t).count()
        };
        let low: fn(u64) -> usize = |hash| (hash & 1023) as usize;
        let top: fn(u64) -> usize = |hash| (hash >> 57) as usize;
        // 1024 keys thrown at 1024 places at random take about 647.
        assert!(places(&mut (0..1024u64).map(|n| 0x7f82_6491_0000 + n * 16), low, 1024) > 500);
        assert!(places(&mut (0..1024u64), low, 1024) > 500);
        assert!(places(&mut (0..1024u64).map(|n| n << 32 | 3), low, 1024) > 500);
        assert!(places(&mut (0..1024u64).map(|n| 0x7f82_6491_0000 + n * 16), top, 128) > 100);
        assert!(places(&mut (0..1024u64), top, 128) > 100);
    }

    /// Bytes are taken eight at a time whatever their number; texts that
    /// differ hash apart, and a text is not its start.
    #[test]
    fn bytes_of_any_length_are_hashed() {
        let text = b"metal: a placed texture view";
        let mut seen = std::collections::HashSet::new();
        for len in 0..=text.len() {
            assert!(seen.insert(FastBuild.hash_one(&text[..len])), "the first {len} bytes");
        }
        let mut one = FastBuild.build_hasher();
        one.write(&0x0123_4567_89ab_cdefu64.to_le_bytes());
        let mut other = FastBuild.build_hasher();
        other.write_u64(0x0123_4567_89ab_cdef);
        assert_eq!(one.finish(), other.finish(), "eight bytes are one word");
    }
}
