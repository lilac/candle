//! Parallel loops of the CPU kernels of this crate, on the persistent barrier pool of candle-core
//! (`candle::utils::barrier_pool`): its workers spin for a while after a job (the products and
//! activations of a model step are microseconds long, a fork/join through rayon pays more than that
//! to wake its sleeping workers), then park.
//!
//! The pool runs one job at a time and runs a job started from one of its workers on that worker;
//! the number of threads is `CANDLE_NUM_THREADS` or `RAYON_NUM_THREADS` when set, the number of
//! performance cores otherwise (see `candle::utils::get_num_threads`).
//!
//! The jobs that take many milliseconds (the products of a prefill, of a long tagged text or of an
//! audio encoder) are better run on every core: [`wide_threads`] and [`rayon_ranges`] are for them.
//! A fork/join of rayon with sleeping workers costs a few hundred microseconds more than a job of
//! the pool (the workers wake one after the other), which is small next to such a job, and its
//! work stealing hands the share of a core that the system took away, or that is slower than the
//! others, to the other cores.
//!
//! "Every core" is the rayon pool that the calling thread is in: the global pool for a plain call
//! (every logical core, unless `RAYON_NUM_THREADS` says otherwise), but candle's private pool of
//! the performance cores inside `Device::with_context` (which installs it), or the pool of the
//! caller's own inside its `ThreadPool::install`. Where that pool is not bigger than the barrier
//! pool, as inside `with_context`, as with `CANDLE_NUM_THREADS` or with `RAYON_NUM_THREADS` of the
//! size of the barrier pool, no job goes wide and the big ones run on the barrier pool: the six
//! threads of an Apple M5 Max instead of its 18 cores. (The code that these kernels replaced took
//! the threads of the rayon pool of the caller as well, so the big products of a model wrapped in
//! `with_context` ran on the six threads of the private pool before too.) A caller that wants the
//! big products on more cores there installs a bigger pool around them.

use std::ops::Range;
use std::sync::OnceLock;

/// The number of threads of a parallel loop, the calling thread included.
pub(crate) fn threads() -> usize {
    candle::utils::barrier_pool().n_workers() + 1
}

/// The number of threads that a job of many milliseconds may use: the threads of the rayon pool
/// that the caller is in (the global pool, every core unless `RAYON_NUM_THREADS` says otherwise,
/// for a plain call; see the module documentation for the pools of `Device::with_context` and of
/// a `ThreadPool::install`), or those of the barrier pool when `CANDLE_NUM_THREADS` fixes the
/// number of threads of the CPU kernels. Reading the size of the global pool starts it.
pub(crate) fn wide_threads() -> usize {
    static FIXED: OnceLock<bool> = OnceLock::new();
    let fixed = *FIXED.get_or_init(|| {
        std::env::var("CANDLE_NUM_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .is_some_and(|n| n > 0)
    });
    if fixed {
        threads()
    } else {
        rayon::current_num_threads().max(threads())
    }
}

/// Time of a job for one core, in nanoseconds (as the kernel that runs it takes it), from which it
/// runs on every core (the rayon pool of the caller, see [`wide_threads`]) instead of the barrier
/// pool, when there are more cores than the pool has threads (the performance cores of a CPU that
/// has other cores too). The pool is for the jobs of a model step, a few hundred microseconds: its
/// threads spin and answer within microseconds, but there are only a few of them. A job of
/// milliseconds (a prefill, a long text, an audio encoder) is worth waking all the cores for: a
/// fork/join of rayon with sleeping workers costs a few hundred microseconds (the workers wake one
/// after the other), the work of the job spread over three times as many threads (of which two
/// thirds are the slower cores) saves the more the longer it is, and the work stealing of rayon
/// hands what a slower core or a core taken by the system leaves undone to the others. Measured
/// on an Apple M5 Max (6 + 12 cores) for the quantized products: the 3 ms are about where a
/// product of the f32 kernel starts to be faster on every core than on the pool in a model that
/// runs many other operations in between, a product of 2 ms is not.
/// `CANDLE_AFFINE_WIDE_NS` changes the limit (`0`: every job that is big enough for the barrier
/// pool, a huge number: none).
pub(crate) const WIDE_LIMIT_NS: f64 = 3_000_000.0;

/// [`WIDE_LIMIT_NS`], or the value of `CANDLE_AFFINE_WIDE_NS`: the same limit for every CPU kernel
/// of this crate that can go wide.
pub(crate) fn wide_limit_ns() -> f64 {
    static LIMIT: OnceLock<f64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("CANDLE_AFFINE_WIDE_NS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| *v >= 0.0)
            .unwrap_or(WIDE_LIMIT_NS)
    })
}

/// Calls `f(range)` for ranges that partition `0..total`, on all the threads of the pool (about
/// eight ranges per thread, claimed from one counter), and returns when all the calls have
/// returned. A job that is too small for that is better run with a plain loop by the caller.
pub(crate) fn parallel_ranges<F: Fn(Range<usize>) + Sync>(total: usize, f: F) {
    candle::utils::barrier_pool().execute_chunked(total, f);
}

/// Calls `f(range)` for ranges of `chunk` items that partition `0..total`, on the global rayon
/// pool (see [`wide_threads`]), and returns when all the calls have returned. For the jobs of many
/// milliseconds: the threads of that pool sleep when they have nothing to do, which costs a few
/// tens of microseconds to undo.
pub(crate) fn rayon_ranges<F: Fn(Range<usize>) + Sync + Send>(total: usize, chunk: usize, f: F) {
    use rayon::prelude::*;
    let chunk = chunk.max(1);
    (0..total.div_ceil(chunk))
        .into_par_iter()
        .for_each(|c| f(c * chunk..((c + 1) * chunk).min(total)));
}

/// Calls `f(i)` for every `i` in `0..chunks` on all the threads of the pool.
pub(crate) fn parallel_for<F: Fn(usize) + Sync>(chunks: usize, f: F) {
    candle::utils::barrier_pool().execute_chunked(chunks, |range| range.for_each(&f));
}

/// A raw pointer that may be shared between the chunks of a parallel loop that write disjoint
/// parts of one buffer.
pub(crate) struct SharedMut<T>(*mut T);

// SAFETY: the users write disjoint ranges only (each use site states why).
unsafe impl<T: Send> Send for SharedMut<T> {}
unsafe impl<T: Send> Sync for SharedMut<T> {}

impl<T> SharedMut<T> {
    pub(crate) fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr())
    }

    /// Wraps a raw pointer (a buffer that is not initialized yet).
    pub(crate) fn from_ptr(ptr: *mut T) -> Self {
        Self(ptr)
    }

    /// The pointer to the start of the buffer.
    pub(crate) fn ptr(&self) -> *mut T {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn every_item_is_visited_once() {
        for total in [0usize, 1, 2, 7, 64, 1000, 12345] {
            let hits: Vec<AtomicU32> = (0..total).map(|_| AtomicU32::new(0)).collect();
            parallel_ranges(total, |r| {
                for i in r {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "{total}"
            );
            let hits: Vec<AtomicU32> = (0..total).map(|_| AtomicU32::new(0)).collect();
            parallel_for(total, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "{total}"
            );
        }
    }

    /// The ranges of `rayon_ranges` tile `0..total` exactly: no gap, no overlap, none empty, none
    /// longer than the chunk (a chunk of 0 counts as 1), `total.div_ceil(chunk)` of them.
    #[test]
    fn rayon_ranges_partition_the_items() {
        use std::sync::Mutex;
        for total in [0usize, 1, 2, 7, 64, 1000, 12345] {
            for chunk in [0usize, 1, 3, 4, 7, 256, 1000, 100_000] {
                let seen = Mutex::new(Vec::new());
                rayon_ranges(total, chunk, |r| seen.lock().unwrap().push(r));
                let mut ranges = seen.into_inner().unwrap();
                ranges.sort_by_key(|r| r.start);
                let chunk = chunk.max(1);
                let mut next = 0;
                for r in &ranges {
                    assert_eq!(r.start, next, "total {total}, chunk {chunk}: {ranges:?}");
                    assert!(
                        r.end > r.start && r.end - r.start <= chunk,
                        "total {total}, chunk {chunk}: {r:?}"
                    );
                    next = r.end;
                }
                assert_eq!(next, total, "total {total}, chunk {chunk}");
                assert_eq!(ranges.len(), total.div_ceil(chunk));
            }
        }
    }

    /// The wide plan runs on the rayon pool that the calling thread is in: `wide_threads` is the
    /// size of that pool (never less than the barrier pool, and the barrier pool's when
    /// `CANDLE_NUM_THREADS` fixes the number of threads). Inside `Device::with_context`, which
    /// installs candle's private pool of the performance cores, that is the size of the private
    /// pool, so a product there does not go wide unless it is given a bigger pool to run on.
    #[test]
    fn the_wide_threads_are_those_of_the_pool_the_caller_is_in() {
        let fixed = std::env::var("CANDLE_NUM_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .is_some_and(|n| n > 0);
        let bigger = rayon::ThreadPoolBuilder::new()
            .num_threads(threads() + 3)
            .build()
            .unwrap();
        let inside = bigger.install(|| (rayon::current_num_threads(), wide_threads()));
        assert_eq!(inside.0, threads() + 3);
        assert_eq!(inside.1, if fixed { threads() } else { threads() + 3 });
        // candle's private pool: what `Device::with_context` runs the closure in
        let private =
            candle::utils::with_threadpool(|| (rayon::current_num_threads(), wide_threads()));
        assert_eq!(
            private.1,
            if fixed {
                threads()
            } else {
                private.0.max(threads())
            }
        );
        // a range that runs in a pool runs on it: every call sees the pool's own thread count
        let counts = std::sync::Mutex::new(Vec::new());
        bigger.install(|| {
            rayon_ranges(64, 1, |_| {
                counts.lock().unwrap().push(rayon::current_num_threads());
            })
        });
        let counts = counts.into_inner().unwrap();
        assert_eq!(counts.len(), 64);
        assert!(counts.iter().all(|&c| c == threads() + 3));
    }

    #[test]
    fn disjoint_writes_are_visible_to_the_caller() {
        let mut out = vec![0u64; 4096];
        let ptr = SharedMut::new(&mut out);
        parallel_for(64, |c| {
            for j in c * 64..(c + 1) * 64 {
                // SAFETY: chunk `c` writes only the range `c * 64..(c + 1) * 64`.
                unsafe { *ptr.ptr().add(j) = (j * j) as u64 };
            }
        });
        assert!(out.iter().enumerate().all(|(j, &v)| v == (j * j) as u64));
    }
}
