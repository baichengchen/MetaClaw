//! The only threading entry point of the crate.
//!
//! Chunk sizes are caller constants, never derived from the thread count, and
//! `map_chunks` returns results in chunk order, so reductions written on top of
//! these helpers are identical for every thread count. Packages must not use
//! rayon or `std::thread` directly.
use crate::{FemError, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

/// Default chunk length for element loops.
pub const DEFAULT_CHUNK: usize = 4096;

static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

/// Run `f` inside a pool of exactly `threads` workers (pools are cached per count).
pub fn with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> Result<R> {
    if threads == 0 {
        return Err(FemError::Invalid("thread count must be positive".into()));
    }
    let pool = {
        let mut pools = POOLS
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .map_err(|_| FemError::Numerical("thread pool registry poisoned".into()))?;
        match pools.get(&threads) {
            Some(p) => p.clone(),
            None => {
                let p = Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .map_err(|e| FemError::Refused(format!("thread pool: {e}")))?,
                );
                pools.insert(threads, p.clone());
                p
            }
        }
    };
    Ok(pool.install(f))
}

/// Number of workers of the pool the caller runs in (global pool outside `with_threads`).
pub fn current_threads() -> usize {
    rayon::current_num_threads()
}

/// Call `f` on consecutive ranges of length `chunk` (last one shorter), in parallel.
pub fn for_each_chunk(n: usize, chunk: usize, f: impl Fn(Range<usize>) + Sync + Send) {
    let chunk = chunk.max(1);
    let count = n.div_ceil(chunk);
    (0..count)
        .into_par_iter()
        .for_each(|c| f(c * chunk..((c + 1) * chunk).min(n)));
}

/// Like `for_each_chunk` but collects one result per chunk, in chunk order.
pub fn map_chunks<T: Send>(
    n: usize,
    chunk: usize,
    f: impl Fn(Range<usize>) -> T + Sync + Send,
) -> Vec<T> {
    let chunk = chunk.max(1);
    let count = n.div_ceil(chunk);
    (0..count)
        .into_par_iter()
        .map(|c| f(c * chunk..((c + 1) * chunk).min(n)))
        .collect()
}

/// Mutable chunks of `items`; `f` receives the index of the chunk's first element.
pub fn for_each_mut<T: Send>(
    items: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    let chunk = chunk.max(1);
    items
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(c, s)| f(c * chunk, s));
}
