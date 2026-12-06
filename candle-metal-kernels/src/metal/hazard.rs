//! Hazard tracking of the shared concurrent compute encoder, and the small hash tables it needs.
//!
//! The compute encoder of a command buffer is *concurrent*: consecutive dispatches may overlap on
//! the GPU unless a barrier orders them, and the buffers candle creates are untracked by Metal, so
//! the encoder has to find out by itself when a dispatch uses a buffer that an earlier dispatch
//! of the same *segment* (the dispatches since the last barrier) still may be using. [`EncoderState`]
//! does that bookkeeping:
//!
//! * a dispatch that **reads** a buffer written by a dispatch of the segment (read after write),
//! * a dispatch that **writes** a buffer written (write after write) or read (write after read)
//!   by a dispatch of the segment
//!
//! needs a barrier before it. The barrier ends the segment: the dispatch that needed it starts
//! the next one. Everything is keyed by the address of the `MTLBuffer` object, not by byte
//! ranges, so two views of one buffer are conservatively treated as the same buffer.
//!
//! This runs for every buffer of every dispatch, a few times per microsecond of encoding time,
//! so it avoids what costs more than the work itself: no locks, no hashing with SipHash, no
//! allocation once the (reused) tables have grown to the size of the biggest segment.

use std::hash::{BuildHasherDefault, Hasher};

/// Multiplier of the multiplicative hashes (2^64 divided by the golden ratio, odd).
const MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// A fast, non-cryptographic [`Hasher`] for the small internal tables (buffer addresses, kernel
/// names). The standard library's `RandomState` hashes with SipHash, which protects against
/// adversarial keys and costs 20 to 40 ns per key; the keys here are never attacker controlled.
#[derive(Clone, Copy, Default)]
pub struct FastHasher(u64);

impl FastHasher {
    #[inline(always)]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(MULTIPLIER);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while let Some((head, rest)) = bytes.split_first_chunk::<8>() {
            self.add(u64::from_le_bytes(*head));
            bytes = rest;
        }
        if !bytes.is_empty() {
            // The length goes into the top byte so that the tails "a" and "a\0" differ.
            let mut tail = [0u8; 8];
            tail[..bytes.len()].copy_from_slice(bytes);
            self.add(u64::from_le_bytes(tail) ^ ((bytes.len() as u64) << 56));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        // The low bits pick the bucket and the product has few of them that depend on the high
        // bits of the key: fold the high half in.
        self.0 ^ (self.0 >> 32)
    }
}

/// `BuildHasher` of [`FastHasher`], for `HashMap`/`HashSet`.
pub type FastBuildHasher = BuildHasherDefault<FastHasher>;

#[derive(Clone, Copy)]
struct Slot {
    addr: usize,
    /// The slot holds `addr` when this equals the generation of the set, it is empty otherwise.
    generation: u64,
}

/// A set of addresses that is cleared in constant time.
///
/// Open addressing with linear probing over a power-of-two table that is at most half full.
/// `clear` only bumps the generation that marks live slots, so ending a segment costs nothing
/// and the table never has to be zeroed or reallocated again.
pub(crate) struct AddrSet {
    slots: Vec<Slot>,
    generation: u64,
    len: usize,
    /// `64 - log2(slots.len())`: the table index is the top bits of the multiplicative hash.
    shift: u32,
}

impl AddrSet {
    /// 64 slots (1 KiB): more than the buffers of a typical segment.
    const INITIAL_BITS: u32 = 6;

    pub(crate) fn new() -> Self {
        Self::with_bits(Self::INITIAL_BITS)
    }

    fn with_bits(bits: u32) -> Self {
        AddrSet {
            slots: vec![
                Slot {
                    addr: 0,
                    generation: 0
                };
                1 << bits
            ],
            // Slots start with generation 0: nothing is live.
            generation: 1,
            len: 0,
            shift: 64 - bits,
        }
    }

    #[inline(always)]
    fn start(&self, addr: usize) -> usize {
        ((addr as u64).wrapping_mul(MULTIPLIER) >> self.shift) as usize
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        // 2^64 generations are never used up.
        self.generation += 1;
        self.len = 0;
    }

    #[inline]
    pub(crate) fn contains(&self, addr: usize) -> bool {
        let mask = self.slots.len() - 1;
        let mut i = self.start(addr);
        loop {
            let slot = self.slots[i];
            if slot.generation != self.generation {
                return false;
            }
            if slot.addr == addr {
                return true;
            }
            i = (i + 1) & mask;
        }
    }

    /// Adds `addr`; returns whether it was not in the set yet.
    #[inline]
    pub(crate) fn insert(&mut self, addr: usize) -> bool {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut i = self.start(addr);
        loop {
            let slot = &mut self.slots[i];
            if slot.generation != self.generation {
                *slot = Slot {
                    addr,
                    generation: self.generation,
                };
                self.len += 1;
                return true;
            }
            if slot.addr == addr {
                return false;
            }
            i = (i + 1) & mask;
        }
    }

    /// Doubles the table, keeping the live entries.
    #[cold]
    fn grow(&mut self) {
        let mut bigger = Self::with_bits(64 - self.shift + 1);
        for slot in &self.slots {
            if slot.generation == self.generation {
                bigger.insert(slot.addr);
            }
        }
        *self = bigger;
    }
}

/// The hazard tracking state of one compute encoder (see the module documentation).
///
/// The encoder reports the buffers a dispatch uses with `read` and `write` while it binds
/// them, then calls `dispatch` right before encoding the dispatch, which says whether a barrier
/// has to precede it.
pub struct EncoderState {
    /// Buffers written by the dispatches of the current segment.
    outputs: AddrSet,
    /// Buffers read by the dispatches of the current segment.
    inputs: AddrSet,
    /// Buffers bound to the dispatch that is being encoded.
    next_outputs: Vec<usize>,
    next_inputs: Vec<usize>,
    /// The dispatch being encoded needs a barrier before it.
    needs_barrier: bool,
    /// Every buffer that was reported since `clear_seen`, whatever the segment: what a test asks
    /// to know whether a kernel told the encoder about all the buffers that it binds.
    #[cfg(test)]
    seen: std::collections::HashSet<usize>,
}

impl Default for EncoderState {
    fn default() -> Self {
        Self::new()
    }
}

impl EncoderState {
    pub fn new() -> Self {
        EncoderState {
            outputs: AddrSet::new(),
            inputs: AddrSet::new(),
            next_outputs: Vec::with_capacity(8),
            next_inputs: Vec::with_capacity(8),
            needs_barrier: false,
            #[cfg(test)]
            seen: Default::default(),
        }
    }

    /// Forgets which buffers were reported (tests).
    #[cfg(test)]
    pub(crate) fn clear_seen(&mut self) {
        self.seen.clear();
    }

    /// Whether a dispatch of the current segment wrote the buffer at `addr` (tests): a kernel that writes
    /// a buffer but binds it as an input leaves the dispatches that read it after without a barrier.
    #[cfg(test)]
    pub(crate) fn writes(&self, addr: usize) -> bool {
        self.outputs.contains(addr)
    }

    /// Whether a dispatch reported the buffer at `addr` since `clear_seen` (tests): every buffer
    /// that a kernel binds has to be, or a read of what an earlier dispatch writes goes unordered.
    #[cfg(test)]
    pub(crate) fn knows(&self, addr: usize) -> bool {
        self.seen.contains(&addr)
    }

    /// The dispatch that is being encoded reads the buffer at `addr`.
    #[inline]
    pub(crate) fn read(&mut self, addr: usize) {
        if self.outputs.contains(addr) {
            self.needs_barrier = true;
        }
        self.next_inputs.push(addr);
        #[cfg(test)]
        self.seen.insert(addr);
    }

    /// The dispatch that is being encoded writes the buffer at `addr`.
    #[inline]
    pub(crate) fn write(&mut self, addr: usize) {
        if self.outputs.contains(addr) || self.inputs.contains(addr) {
            self.needs_barrier = true;
        }
        self.next_outputs.push(addr);
        #[cfg(test)]
        self.seen.insert(addr);
    }

    /// To be called right before a dispatch is encoded: returns whether a barrier has to be
    /// encoded first, and makes the buffers of the dispatch part of the current segment (of a
    /// new one if there is a barrier).
    #[inline]
    pub(crate) fn dispatch(&mut self) -> bool {
        let barrier = self.needs_barrier;
        if barrier {
            self.outputs.clear();
            self.inputs.clear();
            self.needs_barrier = false;
        }
        for addr in self.next_outputs.drain(..) {
            self.outputs.insert(addr);
        }
        for addr in self.next_inputs.drain(..) {
            self.inputs.insert(addr);
        }
        barrier
    }

    /// Forgets everything, for the next encoder. The tables keep their size.
    pub(crate) fn reset(&mut self) {
        self.outputs.clear();
        self.inputs.clear();
        self.next_outputs.clear();
        self.next_inputs.clear();
        self.needs_barrier = false;
        #[cfg(test)]
        self.seen.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;
    use std::collections::HashSet;

    #[test]
    fn addr_set_behaves_like_a_hash_set() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut set = AddrSet::new();
        let mut reference = HashSet::new();
        for round in 0..300 {
            // up to 700 distinct addresses in a round forces the table to grow
            let n = if round % 50 == 0 {
                700
            } else {
                rng.random_range(0..40)
            };
            let pool = rng.random_range(1..2000usize);
            for _ in 0..n {
                // heap-like addresses: 16 byte aligned, clustered
                let addr = 0x6000_0000_0000 + 16 * rng.random_range(0..pool);
                assert_eq!(set.insert(addr), reference.insert(addr));
                let probe = 0x6000_0000_0000 + 16 * rng.random_range(0..pool);
                assert_eq!(set.contains(probe), reference.contains(&probe));
            }
            set.clear();
            reference.clear();
            assert!(!set.contains(0x6000_0000_0000));
        }
    }

    #[test]
    fn addr_set_keeps_every_entry_across_growth() {
        let mut set = AddrSet::new();
        for i in 0..5000usize {
            assert!(set.insert(0x1000 + 16 * i));
        }
        for i in 0..5000usize {
            assert!(set.contains(0x1000 + 16 * i));
            assert!(!set.insert(0x1000 + 16 * i));
        }
        assert!(!set.contains(0x1000 + 16 * 5000));
        set.clear();
        assert!((0..5000usize).all(|i| !set.contains(0x1000 + 16 * i)));
    }

    #[test]
    fn fast_hasher_separates_what_the_standard_derives_separate() {
        use std::hash::BuildHasher;
        let build = FastBuildHasher::default();
        let hash = |s: &str| build.hash_one(s);
        let names = [
            "",
            "a",
            "a\0",
            "aa",
            "silu_f16",
            "silu_f32",
            "badd_f16",
            "badd_f32",
            "affine_qmv_fast",
            "affine_qmv_wide_2",
            "affine_qmv_wide_3",
        ];
        let hashes: HashSet<u64> = names.iter().map(|n| hash(n)).collect();
        assert_eq!(hashes.len(), names.len());
    }

    /// The tracker as it was written before it became allocation free: `HashSet`s, a swap of the
    /// "next" sets into the "previous" ones at a barrier, an `extend` otherwise.
    #[derive(Default)]
    struct Reference {
        prev_outputs: HashSet<usize>,
        next_outputs: HashSet<usize>,
        prev_inputs: HashSet<usize>,
        next_inputs: HashSet<usize>,
        needs_barrier: bool,
    }

    impl Reference {
        fn read(&mut self, ptr: usize) {
            if self.prev_outputs.contains(&ptr) {
                self.needs_barrier = true;
            }
            self.next_inputs.insert(ptr);
        }

        fn write(&mut self, ptr: usize) {
            if self.prev_outputs.contains(&ptr) || self.prev_inputs.contains(&ptr) {
                self.needs_barrier = true;
            }
            self.next_outputs.insert(ptr);
        }

        fn dispatch(&mut self) -> bool {
            let barrier = self.needs_barrier;
            if barrier {
                self.needs_barrier = false;
                self.prev_outputs = std::mem::take(&mut self.next_outputs);
                self.prev_inputs = std::mem::take(&mut self.next_inputs);
            } else {
                let next_out = std::mem::take(&mut self.next_outputs);
                self.prev_outputs.extend(next_out);
                let next_in = std::mem::take(&mut self.next_inputs);
                self.prev_inputs.extend(next_in);
            }
            barrier
        }
    }

    /// Random programs of dispatches (0 to 5 buffers read, 0 to 3 written, drawn from a pool of
    /// 2 to 60 buffers so that all three kinds of hazard are common) must get a barrier in
    /// exactly the same places as with the original tracker.
    #[test]
    fn tracker_decides_like_the_hash_set_tracker() {
        let mut rng = StdRng::seed_from_u64(42);
        let (mut total_barriers, mut total_dispatches) = (0, 0);
        for trial in 0..400 {
            let pool = rng.random_range(2..60usize);
            let mut tracker = EncoderState::new();
            let mut reference = Reference::default();
            // some trials have long barrier-free runs, to grow the tables of a segment
            let reads_max = if trial % 10 == 0 { 2 } else { 5 };
            for _ in 0..rng.random_range(1..400) {
                for _ in 0..rng.random_range(0..=reads_max) {
                    let ptr = 0x7000_0000 + 256 * rng.random_range(0..pool);
                    tracker.read(ptr);
                    reference.read(ptr);
                }
                for _ in 0..rng.random_range(0..=3) {
                    let ptr = 0x7000_0000 + 256 * rng.random_range(0..pool);
                    tracker.write(ptr);
                    reference.write(ptr);
                }
                let (got, want) = (tracker.dispatch(), reference.dispatch());
                assert_eq!(got, want, "trial {trial}");
                total_barriers += got as usize;
                total_dispatches += 1;
            }
        }
        // the programs exercise both outcomes
        assert!(
            total_barriers * 10 > total_dispatches,
            "{total_barriers} of {total_dispatches}"
        );
        assert!(
            total_barriers * 10 < total_dispatches * 9,
            "{total_barriers} of {total_dispatches}"
        );
    }

    #[test]
    fn read_after_write_needs_a_barrier() {
        let (a, b, c, d, x) = (0x1000, 0x2000, 0x3000, 0x4000, 0x5000);
        let mut t = EncoderState::new();
        // x -> a and x -> b: independent, no barrier
        t.read(x);
        t.write(a);
        assert!(!t.dispatch());
        t.read(x);
        t.write(b);
        assert!(!t.dispatch());
        // a, b -> c reads what the segment wrote
        t.read(a);
        t.read(b);
        t.write(c);
        assert!(t.dispatch());
        // the barrier started a new segment (c written, a and b read): reading a buffer that
        // was only read, and writing a new one, needs no barrier
        t.read(a);
        t.write(d);
        assert!(!t.dispatch());
        // reading c, which the segment wrote, does
        t.read(c);
        t.write(x);
        assert!(t.dispatch());
    }

    #[test]
    fn write_after_read_and_write_after_write_need_a_barrier() {
        let (a, b, c) = (0x1000, 0x2000, 0x3000);
        let mut t = EncoderState::new();
        t.read(a);
        t.write(b);
        assert!(!t.dispatch());
        // write after read
        t.write(a);
        assert!(t.dispatch());
        // the segment is now {a written}: write after write
        t.write(a);
        assert!(t.dispatch());
        // a dispatch that reads and writes one buffer does not conflict with itself, and
        // neither with the earlier dispatches of the segment when the buffer is new
        t.read(c);
        t.write(c);
        assert!(!t.dispatch());
        // the next reader of c waits for it
        t.read(c);
        t.write(b);
        assert!(t.dispatch());
    }

    #[test]
    fn a_reset_state_starts_a_new_encoder() {
        let mut t = EncoderState::new();
        for i in 0..100usize {
            // a chain: every dispatch reads what the previous one wrote
            t.read(0x1000 + 16 * i);
            t.write(0x1000 + 16 * (i + 1));
            assert_eq!(t.dispatch(), i > 0);
        }
        t.reset();
        // no segment: the buffer written before the reset is not a hazard
        t.read(0x1000 + 16 * 100);
        t.write(0x1000 + 16 * 101);
        assert!(!t.dispatch());
        t.read(0x1000 + 16 * 101);
        t.write(0x1000 + 16 * 102);
        assert!(t.dispatch());
    }
}
