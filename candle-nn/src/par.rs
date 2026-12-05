//! Parallel loops of the CPU kernels of this crate, on the persistent barrier pool of candle-core
//! (`candle::utils::barrier_pool`): its workers spin for a while after a job (the products and
//! activations of a model step are microseconds long, a fork/join through rayon pays more than that
//! to wake its sleeping workers), then park.
//!
//! The pool runs one job at a time and runs a job started from one of its workers on that worker;
//! the number of threads is `CANDLE_NUM_THREADS` or `RAYON_NUM_THREADS` when set, the number of
//! performance cores otherwise (see `candle::utils::get_num_threads`).

use std::ops::Range;

/// The number of threads of a parallel loop, the calling thread included.
pub(crate) fn threads() -> usize {
    candle::utils::barrier_pool().n_workers() + 1
}

/// Calls `f(range)` for ranges that partition `0..total`, on all the threads of the pool (about
/// eight ranges per thread, claimed from one counter), and returns when all the calls have
/// returned. A job that is too small for that is better run with a plain loop by the caller.
pub(crate) fn parallel_ranges<F: Fn(Range<usize>) + Sync>(total: usize, f: F) {
    candle::utils::barrier_pool().execute_chunked(total, f);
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
