//! CPU executor of the aperture-tile kernels: the same cell functions as the
//! NVPTX kernels, run over host memory. Reference for tests and for the
//! one-column vacuum reference; large tiles belong on the GPU.
use metaclaw_harp::aperture_tiles::abi::{POINTERS, TileDescriptor, ptr};
use metaclaw_harp::aperture_tiles::exec::{
    Decay, TileExecutor, TileRun, TileRunOutput, buffers, descriptor, stage_counts, validate,
};
use metaclaw_harp_device::aperture_tile::{
    e_cell, energy_column, gather_column, h_cell, material_cell,
};
use std::time::Instant;

/// Runs tiles on host threads.
pub struct HostTileExecutor {
    pub threads: usize,
}

impl HostTileExecutor {
    pub fn new(threads: usize) -> Self {
        Self {
            threads: threads.max(1),
        }
    }
}

/// Smallest stage worth splitting across threads.
const PARALLEL_FLOOR: usize = 1 << 15;

/// Call `stage(index)` for every index in `0..count` on up to `threads`
/// threads, each owning one contiguous index range.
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

impl TileExecutor for HostTileExecutor {
    fn name(&self) -> &'static str {
        "rust-harp-aperture-tiles-f64-cpu"
    }

    fn run(&mut self, run: &TileRun<'_>) -> Result<TileRunOutput, String> {
        validate(run)?;
        let started = Instant::now();
        let mut storage: Vec<Vec<f64>> = (0..POINTERS).map(|_| Vec::new()).collect();
        for buffer in buffers(run) {
            let mut values = Vec::new();
            values
                .try_reserve_exact(buffer.words)
                .map_err(|e| format!("allocation of {} words failed: {e}", buffer.words))?;
            match buffer.data {
                Some(data) => values.extend_from_slice(&data),
                None => values.resize(buffer.words, 0.0),
            }
            storage[buffer.slot] = values;
        }
        let mut pointers = [0u64; POINTERS];
        for (slot, values) in storage.iter_mut().enumerate() {
            pointers[slot] = values.as_mut_ptr() as u64;
        }
        let d: TileDescriptor = descriptor(run, &pointers);
        let (material, field, columns) = stage_counts(run);
        let threads = self.threads;
        // Contract of every stage below: `storage` owns every array named by
        // the descriptor for the whole run and is not touched through any
        // other path until the stage has returned; `buffers` sizes every
        // array for the validated grid; each index writes only its own words
        // and each stage reads only arrays no index of that stage writes
        // (kernel module), so disjoint index ranges on different threads do
        // not race.
        for_each(threads, material, |i| {
            // SAFETY: stage contract above.
            unsafe { material_cell(&d, i) }
        });
        let setup_seconds = started.elapsed().as_secs_f64();
        let stepping = Instant::now();
        let stride = run.steps.gather_stride.max(1);
        let mut decay = Decay::new();
        let mut decayed = false;
        let mut steps = 0;
        for n in 1..=run.steps.steps {
            let row = (n - 1) as u64;
            for_each(threads, field, |i| {
                // SAFETY: stage contract above; `row` is inside the step table.
                unsafe { e_cell(&d, row, i) }
            });
            if run.gather.is_some() && n.is_multiple_of(stride) {
                for_each(threads, columns, |c| {
                    // SAFETY: stage contract above; the gather table was validated.
                    unsafe { gather_column(&d, row, c) }
                });
            }
            for_each(threads, field, |i| {
                // SAFETY: stage contract above; `row` is inside the step table.
                unsafe { h_cell(&d, row, i) }
            });
            steps = n;
            if let Some(rule) = &run.stop
                && (n.is_multiple_of(rule.check_interval) || n == run.steps.steps)
            {
                for_each(threads, columns, |c| {
                    // SAFETY: stage contract above.
                    unsafe { energy_column(&d, c) }
                });
                // SAFETY: ENERGY holds `columns` words and the stage has returned.
                let energy: f64 = (0..columns)
                    .map(|c| unsafe { *(pointers[ptr::ENERGY] as *const f64).add(c) })
                    .sum();
                if decay.check(rule, n, energy)? {
                    decayed = true;
                    break;
                }
            }
        }
        let stepping_seconds = stepping.elapsed().as_secs_f64();
        let acc_e = std::mem::take(&mut storage[ptr::ACC_E]);
        let acc_h = std::mem::take(&mut storage[ptr::ACC_H]);
        let acc_g = if run.gather.is_some() {
            std::mem::take(&mut storage[ptr::ACC_G])
        } else {
            Vec::new()
        };
        if acc_e
            .iter()
            .chain(&acc_h)
            .chain(&acc_g)
            .any(|v| !v.is_finite())
        {
            return Err("run: a DFT accumulator is non-finite".into());
        }
        Ok(TileRunOutput {
            steps,
            decayed,
            energy_ratio: decay.ratio,
            acc_e,
            acc_h,
            acc_g,
            setup_seconds,
            stepping_seconds,
            readback_seconds: 0.0,
        })
    }
}
