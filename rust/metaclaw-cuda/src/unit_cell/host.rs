//! CPU executor of the unit-cell kernels: the same cell functions as the
//! NVPTX kernels, run over host memory. Arithmetic reference for tests; HARP
//! solves used as evidence run on the GPU.
use metaclaw_harp::unit_cell::abi::{PARTIAL_RING, POINTERS, SERIES_WORDS, ptr};
use metaclaw_harp::unit_cell::request::Polarization;
use metaclaw_harp::unit_cell::run::{
    CellExecutor, Decay, Progress, RunOutput, RunSpec, buffers, check_due, descriptor, validate,
};
use metaclaw_harp_device::unit_cell::{e_cell, energy_column, h_cell, rows, series};
use std::time::Instant;

/// Runs cells on host threads.
pub struct HostCellExecutor {
    pub threads: usize,
}

impl HostCellExecutor {
    pub fn new(threads: usize) -> Self {
        Self {
            threads: threads.max(1),
        }
    }
}

/// Smallest stage worth splitting across threads.
const PARALLEL_FLOOR: usize = 1 << 15;

fn for_each(threads: usize, count: usize, stage: impl Fn(u64) + Sync) {
    let threads = threads.min(count / PARALLEL_FLOOR).max(1);
    if threads == 1 {
        for index in 0..count {
            stage(index as u64);
        }
        return;
    }
    std::thread::scope(|scope| {
        for t in 0..threads {
            let stage = &stage;
            let (lo, hi) = (t * count / threads, (t + 1) * count / threads);
            scope.spawn(move || {
                for index in lo..hi {
                    stage(index as u64);
                }
            });
        }
    });
}

impl CellExecutor for HostCellExecutor {
    fn engine(&self) -> &'static str {
        "cpu-fp64"
    }

    fn memory_limit(&self) -> Option<u64> {
        None
    }

    fn run(
        &mut self,
        spec: &RunSpec<'_>,
        polarizations: &[Polarization],
        progress: &mut Progress<'_>,
    ) -> Result<Vec<RunOutput>, String> {
        validate(spec)?;
        let g = spec.grid;
        let mut storage: Vec<Vec<f64>> = (0..POINTERS).map(|_| Vec::new()).collect();
        let list = buffers(spec);
        let mut outputs = Vec::with_capacity(polarizations.len());
        for (index, &pol) in polarizations.iter().enumerate() {
            for buffer in &list {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(buffer.words)
                    .map_err(|e| format!("allocation of {} words failed: {e}", buffer.words))?;
                match &buffer.data {
                    Some(data) => values.extend_from_slice(data),
                    None => values.resize(buffer.words, 0.0),
                }
                storage[buffer.slot] = values;
            }
            let mut pointers = [0u64; POINTERS];
            for (slot, values) in storage.iter_mut().enumerate() {
                pointers[slot] = values.as_mut_ptr() as u64;
            }
            let d = descriptor(spec, &pointers, pol);
            let field = g.field_words();
            let columns = g.columns();
            let threads = self.threads;
            let stop = spec.stop;
            let started = Instant::now();
            let mut decay = Decay::new();
            let mut decayed = false;
            let mut steps = 0;
            // Contract of every stage below: `storage` owns every array named
            // by the descriptor for the whole run and is not touched through
            // any other path until the stage has returned; `buffers` sizes
            // every array for the validated grid; each index writes only its
            // own words and reads only arrays no index of the same stage
            // writes (kernel module), so disjoint ranges do not race.
            let fold = |first: usize, count: usize| {
                for t in 0..(count * SERIES_WORDS) as u64 {
                    // SAFETY: stage contract above; rows first..first+count were written.
                    unsafe { series(&d, first as u64, count as u64, t) }
                }
            };
            for n in 1..=stop.max_steps {
                let row = (n - 1) as u64;
                for_each(threads, field, |i| {
                    // SAFETY: stage contract above; `row` is inside the pulse table.
                    unsafe { e_cell(&d, row, i) }
                });
                for i in 0..g.nx as u64 {
                    // SAFETY: stage contract above.
                    unsafe { rows(&d, row, i) }
                }
                for_each(threads, field, |i| {
                    // SAFETY: stage contract above.
                    unsafe { h_cell(&d, i) }
                });
                steps = n;
                if n.is_multiple_of(PARTIAL_RING) {
                    fold(n - PARTIAL_RING, PARTIAL_RING);
                }
                if check_due(&stop, n) {
                    for_each(threads, columns, |c| {
                        // SAFETY: stage contract above.
                        unsafe { energy_column(&d, c) }
                    });
                    let energy: f64 = storage[ptr::ENERGY][..columns].iter().sum();
                    let done = decay.check(&stop, n, energy)?;
                    progress(index, n, decay.ratio);
                    if done {
                        decayed = true;
                        break;
                    }
                    if started.elapsed().as_secs_f64() > stop.max_wall_seconds {
                        return Err(format!(
                            "The run exceeded time.max_wall_seconds = {} s at step {n}.",
                            stop.max_wall_seconds
                        ));
                    }
                }
            }
            let rest = steps % PARTIAL_RING;
            if rest > 0 {
                fold(steps - rest, rest);
            }
            let mut out = std::mem::take(&mut storage[ptr::SERIES]);
            out.truncate(steps * SERIES_WORDS);
            if out.iter().any(|v| !v.is_finite()) {
                return Err("The observation series is not finite; the run diverged.".into());
            }
            outputs.push(RunOutput {
                polarization: pol,
                steps,
                decayed,
                energy_ratio: decay.ratio,
                series: out,
                stepping_seconds: started.elapsed().as_secs_f64(),
            });
        }
        Ok(outputs)
    }
}
