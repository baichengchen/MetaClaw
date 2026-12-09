//! CUDA executor of the unit-cell kernels (binary64, one device).
//!
//! One private context, stream and loaded PTX module per executor, kept for
//! its lifetime: consecutive runs (polarisations, the incident reference and
//! later requests of the same worker process) reuse them. A run family
//! allocates its buffers once, re-zeroes the mutable ones between
//! polarisations, steps entirely on the ordered stream (no per-step host
//! transfer), reads the energy every check interval and the series at the
//! end, and retires its allocations with an explicit fence.
use crate::driver::KernelArena;
use metaclaw_contracts::ApiError;
use metaclaw_harp::unit_cell::abi::{DESCRIPTOR_WORDS, PARTIAL_RING, POINTERS, SERIES_WORDS, ptr};
use metaclaw_harp::unit_cell::request::Polarization;
use metaclaw_harp::unit_cell::run::{
    CellExecutor, Decay, Progress, RunOutput, RunSpec, buffers, check_due, descriptor, validate,
};
use std::time::Instant;

/// Threads per block of every launch.
const BLOCK: u32 = 256;
/// Steps submitted between two fences (the fence has a fixed deadline).
const FENCE_INTERVAL: usize = 64;
/// Device memory kept free beyond a run's own arrays.
const RESERVE_BYTES: u64 = 512 << 20;

/// Kernel names of the module.
pub const KERNELS: [&str; 9] = [
    "harp_unit_cell_e",
    "harp_unit_cell_h",
    "harp_unit_cell_rows",
    "harp_unit_cell_series",
    "harp_unit_cell_energy",
    "harp_unit_cell_e_counted",
    "harp_unit_cell_rows_counted",
    "harp_unit_cell_advance",
    "harp_unit_cell_series_counted",
];

/// Runs cells on one CUDA device.
pub struct CudaCellExecutor {
    arena: Option<KernelArena>,
    module: usize,
    pub device: i32,
    pub device_name: String,
    /// Kernel launches of the last run family.
    pub launches: u64,
}

fn bytes_of(values: &[f64]) -> &[u8] {
    // SAFETY: f64 has no padding and every bit pattern of u8 is valid; the
    // slice covers exactly the bytes of `values` and borrows it.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

fn fail(what: &'static str) -> impl Fn(ApiError) -> String {
    move |e| format!("{what}: {e}")
}

fn decode(bytes: &[u8], words: usize, what: &str) -> Result<Vec<f64>, String> {
    let (chunks, _) = bytes.as_chunks::<8>();
    if chunks.len() < words {
        return Err(format!("{what}: read-back is shorter than expected"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(words)
        .map_err(|e| format!("{what}: host allocation failed: {e}"))?;
    out.extend(chunks[..words].iter().map(|b| f64::from_ne_bytes(*b)));
    Ok(out)
}

impl CudaCellExecutor {
    /// Create the context on `device` and load `ptx` (the text of
    /// `metaclaw_unit_cell.ptx`).
    pub fn new(device: i32, ptx: &str) -> Result<Self, String> {
        if !(0..=255).contains(&device) {
            return Err("The CUDA device ordinal is out of range.".into());
        }
        for kernel in KERNELS {
            if !ptx.contains(kernel) {
                return Err(format!("The PTX module does not define {kernel}."));
            }
        }
        let mut arena = KernelArena::create(device).map_err(fail("CUDA context"))?;
        let module = arena.load_ptx(ptx).map_err(fail("PTX module"))?;
        let device_name = arena
            .resource_snapshot()
            .map(|r| r.device_name)
            .unwrap_or_default();
        Ok(Self {
            arena: Some(arena),
            module,
            device,
            device_name,
            launches: 0,
        })
    }

    /// Fence and release the context.
    pub fn close(mut self) -> Result<(), String> {
        match self.arena.take() {
            Some(arena) => arena.close().map_err(fail("CUDA close")),
            None => Ok(()),
        }
    }

    fn arena(&mut self) -> Result<&mut KernelArena, String> {
        self.arena
            .as_mut()
            .ok_or_else(|| "The CUDA executor is no longer usable after a failed fence.".into())
    }
}

struct Launcher<'a> {
    arena: &'a KernelArena,
    module: usize,
    descriptor: u64,
    launches: u64,
}

fn launch(
    arena: &KernelArena,
    module: usize,
    descriptor: u64,
    name: &str,
    args: &[u64],
    count: usize,
) -> Result<(), String> {
    let mut image = [0u64; 3];
    image[0] = descriptor;
    image[1..1 + args.len()].copy_from_slice(args);
    // SAFETY: `image` is the kernel's parameter list (the descriptor address,
    // then its u64 scalars). The descriptor was built by `descriptor` from
    // this arena's live allocations, sized by `buffers` for the validated
    // grid; `count` is the stage's thread count; each thread writes only its
    // own words (kernel module contract) and the stages are ordered on one
    // stream (also inside a captured graph).
    unsafe { arena.launch_value(module, name, &image[..1 + args.len()], count, BLOCK) }
        .map_err(|e| format!("{name}: {e}"))
}

impl Launcher<'_> {
    fn launch(&mut self, name: &str, args: &[u64], count: usize) -> Result<(), String> {
        self.launches += 1;
        launch(self.arena, self.module, self.descriptor, name, args, count)
    }
}

/// Launches of one graph block: `PARTIAL_RING` steps (E, row sums, H and
/// the step counter), then the fold of their rows into the series.
fn capture_block(
    arena: &KernelArena,
    module: usize,
    descriptor: u64,
    field: usize,
    nx: usize,
) -> Result<(), String> {
    for _ in 0..PARTIAL_RING {
        launch(
            arena,
            module,
            descriptor,
            "harp_unit_cell_e_counted",
            &[],
            field,
        )?;
        launch(
            arena,
            module,
            descriptor,
            "harp_unit_cell_rows_counted",
            &[],
            nx,
        )?;
        launch(arena, module, descriptor, "harp_unit_cell_h", &[], field)?;
        launch(arena, module, descriptor, "harp_unit_cell_advance", &[], 1)?;
    }
    launch(
        arena,
        module,
        descriptor,
        "harp_unit_cell_series_counted",
        &[],
        PARTIAL_RING * SERIES_WORDS,
    )
}

impl CudaCellExecutor {
    fn run_family(
        &mut self,
        spec: &RunSpec<'_>,
        polarizations: &[Polarization],
        progress: &mut Progress<'_>,
        index: &mut [usize; POINTERS],
    ) -> Result<Vec<RunOutput>, String> {
        let module = self.module;
        let arena = self.arena()?;
        let list = buffers(spec);
        let mut pointers = [0u64; POINTERS];
        for buffer in &list {
            let slot = buffer.slot;
            index[slot] = match &buffer.data {
                Some(data) => arena.upload(bytes_of(data)),
                None => arena.allocate_zeroed(buffer.words * 8),
            }
            .map_err(|e| {
                format!(
                    "device allocation of {} words (slot {slot}): {e}",
                    buffer.words
                )
            })?;
            pointers[slot] = arena.pointer(index[slot]).map_err(fail("device pointer"))?;
        }
        let first = descriptor(spec, &pointers, polarizations[0]).words();
        let descriptor_index = arena
            .upload(
                &first
                    .iter()
                    .flat_map(|w| w.to_ne_bytes())
                    .collect::<Vec<u8>>(),
            )
            .map_err(fail("descriptor"))?;
        let descriptor_address = arena
            .pointer(descriptor_index)
            .map_err(fail("descriptor"))?;
        let g = spec.grid;
        let field = g.field_words();
        let columns = g.columns();
        // One captured graph advances PARTIAL_RING steps; the step row comes
        // from the device STEP word, so the same graph serves every block
        // and every polarisation of this run family.
        arena.begin_capture().map_err(fail("graph capture"))?;
        let captured = capture_block(arena, module, descriptor_address, field, g.nx);
        let ended = arena.end_capture().map_err(fail("graph capture"));
        captured?;
        let graph = ended?;
        let arena: &KernelArena = arena;
        let stop = spec.stop;
        let mut launcher = Launcher {
            arena,
            module,
            descriptor: descriptor_address,
            launches: 0,
        };
        let mut outputs = Vec::with_capacity(polarizations.len());
        for (pol_index, &pol) in polarizations.iter().enumerate() {
            if pol_index > 0 {
                for buffer in list.iter().filter(|b| b.mutable) {
                    arena.zero(index[buffer.slot]).map_err(fail("reset"))?;
                }
                let words = descriptor(spec, &pointers, pol).words();
                debug_assert_eq!(words.len(), DESCRIPTOR_WORDS);
                arena
                    .write(
                        descriptor_index,
                        &words
                            .iter()
                            .flat_map(|w| w.to_ne_bytes())
                            .collect::<Vec<u8>>(),
                    )
                    .map_err(fail("descriptor"))?;
            }
            arena.synchronize().map_err(fail("setup fence"))?;
            let started = Instant::now();
            let mut decay = Decay::new();
            let mut decayed = false;
            let mut steps = 0;
            let mut n = 0;
            while n < stop.max_steps {
                if n + PARTIAL_RING <= stop.max_steps {
                    arena.replay(graph).map_err(fail("graph replay"))?;
                    launcher.launches += 1;
                    n += PARTIAL_RING;
                    arena.synchronize().map_err(|e| format!("step {n}: {e}"))?;
                } else {
                    // Tail shorter than one block: explicit step rows.
                    let row = n as u64;
                    launcher.launch("harp_unit_cell_e", &[row], field)?;
                    launcher.launch("harp_unit_cell_rows", &[row], g.nx)?;
                    launcher.launch("harp_unit_cell_h", &[], field)?;
                    n += 1;
                    if n.is_multiple_of(FENCE_INTERVAL) {
                        arena.synchronize().map_err(|e| format!("step {n}: {e}"))?;
                    }
                }
                steps = n;
                if check_due(&stop, n) {
                    launcher.launch("harp_unit_cell_energy", &[], columns)?;
                    let energy: f64 = decode(
                        &arena
                            .read(index[ptr::ENERGY])
                            .map_err(fail("energy read-back"))?,
                        columns,
                        "energy",
                    )?
                    .iter()
                    .sum();
                    let done = decay.check(&stop, n, energy)?;
                    progress(pol_index, n, decay.ratio);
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
                let first = (steps - rest) as u64;
                launcher.launch(
                    "harp_unit_cell_series",
                    &[first, rest as u64],
                    rest * SERIES_WORDS,
                )?;
            }
            arena.synchronize().map_err(fail("final fence"))?;
            let stepping_seconds = started.elapsed().as_secs_f64();
            let series = decode(
                &arena
                    .read(index[ptr::SERIES])
                    .map_err(fail("series read-back"))?,
                steps * SERIES_WORDS,
                "series",
            )?;
            if series.iter().any(|v| !v.is_finite()) {
                return Err("The observation series is not finite; the run diverged.".into());
            }
            outputs.push(RunOutput {
                polarization: pol,
                steps,
                decayed,
                energy_ratio: decay.ratio,
                series,
                stepping_seconds,
            });
        }
        let launches = launcher.launches;
        self.launches = launches;
        Ok(outputs)
    }
}

impl CellExecutor for CudaCellExecutor {
    fn engine(&self) -> &'static str {
        "cuda-fp64"
    }

    fn memory_limit(&self) -> Option<u64> {
        let free = self.arena.as_ref()?.resource_snapshot().ok()?.free_bytes as u64;
        Some(free.saturating_sub(RESERVE_BYTES))
    }

    fn run(
        &mut self,
        spec: &RunSpec<'_>,
        polarizations: &[Polarization],
        progress: &mut Progress<'_>,
    ) -> Result<Vec<RunOutput>, String> {
        validate(spec)?;
        if polarizations.is_empty() {
            return Err("run: no polarisation".into());
        }
        let keep = self.arena()?.allocation_count();
        let mut index = [usize::MAX; POINTERS];
        let result = self.run_family(spec, polarizations, progress, &mut index);
        let released = self.arena()?.release_transient(keep);
        if let Err(e) = released {
            // A failed fence keeps every resource owned; the executor retires.
            if let Some(arena) = self.arena.take() {
                std::mem::forget(arena);
            }
            return Err(format!("CUDA release after the run failed: {e}"));
        }
        result
    }
}

impl Drop for CudaCellExecutor {
    fn drop(&mut self) {
        if let Some(arena) = self.arena.take() {
            let _ = arena.close();
        }
    }
}
