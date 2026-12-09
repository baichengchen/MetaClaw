//! CUDA executor of the aperture-tile kernels (binary64, one device).
//!
//! One private context and stream per executor; the Rust-authored PTX module
//! `metaclaw_aperture_tile.ptx` is loaded once. Every run allocates its
//! buffers, launches the material stage and then the E, gather and H stages
//! per step on the ordered stream, fences, reads the accumulators back and
//! frees its buffers by closing the run's arena.
use crate::driver::KernelArena;
use metaclaw_contracts::ApiError;
use metaclaw_harp::aperture_tiles::abi::{DESCRIPTOR_WORDS, POINTERS, ptr};
use metaclaw_harp::aperture_tiles::exec::{
    Decay, TileExecutor, TileRun, TileRunOutput, buffers, descriptor, stage_counts, validate,
};
use std::time::Instant;

/// Threads per block of every launch.
const BLOCK: u32 = 256;
/// Steps submitted between two fences. The fence has a fixed deadline, so
/// the queue between fences must stay far below it.
const FENCE_INTERVAL: usize = 64;

/// Runs tiles on one CUDA device.
pub struct CudaTileExecutor {
    device: i32,
    ptx: String,
    /// Kernel launches of the last run.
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

fn decode(bytes: &[u8], what: &str) -> Result<Vec<f64>, String> {
    let (chunks, rest) = bytes.as_chunks::<8>();
    if !rest.is_empty() {
        return Err(format!("{what}: read-back length is not a multiple of 8"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(chunks.len())
        .map_err(|e| format!("{what}: host allocation failed: {e}"))?;
    out.extend(chunks.iter().map(|b| f64::from_ne_bytes(*b)));
    Ok(out)
}

impl CudaTileExecutor {
    /// `ptx` is the text of `metaclaw_aperture_tile.ptx`.
    pub fn new(device: i32, ptx: String) -> Result<Self, String> {
        if !(0..=255).contains(&device) {
            return Err("device: CUDA ordinal out of range".into());
        }
        for kernel in [
            "harp_aperture_tile_material",
            "harp_aperture_tile_e",
            "harp_aperture_tile_h",
            "harp_aperture_tile_gather",
            "harp_aperture_tile_energy",
        ] {
            if !ptx.contains(kernel) {
                return Err(format!("PTX module does not define {kernel}"));
            }
        }
        Ok(Self {
            device,
            ptx,
            launches: 0,
        })
    }
}

struct Run<'a> {
    arena: &'a KernelArena,
    module: usize,
    descriptor: u64,
    launches: u64,
}

impl Run<'_> {
    fn stage(&mut self, name: &str, row: Option<u64>, count: usize) -> Result<(), String> {
        let image = [self.descriptor, row.unwrap_or(0)];
        let image = if row.is_some() {
            &image[..]
        } else {
            &image[..1]
        };
        self.launches += 1;
        // SAFETY: `image` is the kernel's parameter list (the descriptor
        // address, then the step row for the stepped kernels). The descriptor
        // was built by `descriptor` from this arena's live allocations, sized
        // by `buffers` for the validated grid, and `count` is the stage's
        // thread count from `stage_counts`; each thread writes only its own
        // words (kernel module contract) and stages are ordered on one stream.
        unsafe {
            self.arena
                .launch_value(self.module, name, image, count, BLOCK)
        }
        .map_err(|e| format!("{name}: {e}"))
    }
}

impl TileExecutor for CudaTileExecutor {
    fn name(&self) -> &'static str {
        "rust-harp-aperture-tiles-f64-cuda"
    }

    fn run(&mut self, run: &TileRun<'_>) -> Result<TileRunOutput, String> {
        validate(run)?;
        let started = Instant::now();
        let mut arena = KernelArena::create(self.device).map_err(fail("CUDA context"))?;
        let module = arena.load_ptx(&self.ptx).map_err(fail("PTX module"))?;
        let mut index = [usize::MAX; POINTERS];
        let mut pointers = [0u64; POINTERS];
        for buffer in buffers(run) {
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
        let words = descriptor(run, &pointers).words();
        debug_assert_eq!(words.len(), DESCRIPTOR_WORDS);
        let descriptor_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        let descriptor_index = arena
            .upload(&descriptor_bytes)
            .map_err(fail("descriptor"))?;
        let mut state = Run {
            arena: &arena,
            module,
            descriptor: arena
                .pointer(descriptor_index)
                .map_err(fail("descriptor"))?,
            launches: 0,
        };
        let (material, field, columns) = stage_counts(run);
        state.stage("harp_aperture_tile_material", None, material)?;
        arena.synchronize().map_err(fail("material stage"))?;
        let setup_seconds = started.elapsed().as_secs_f64();

        let stepping = Instant::now();
        let stride = run.steps.gather_stride.max(1);
        let mut decay = Decay::new();
        let mut decayed = false;
        let mut steps = 0;
        for n in 1..=run.steps.steps {
            let row = Some((n - 1) as u64);
            state.stage("harp_aperture_tile_e", row, field)?;
            if run.gather.is_some() && n.is_multiple_of(stride) {
                state.stage("harp_aperture_tile_gather", row, columns)?;
            }
            state.stage("harp_aperture_tile_h", row, field)?;
            steps = n;
            if n.is_multiple_of(FENCE_INTERVAL) {
                arena.synchronize().map_err(|e| format!("step {n}: {e}"))?;
            }
            if let Some(rule) = &run.stop
                && (n.is_multiple_of(rule.check_interval) || n == run.steps.steps)
            {
                state.stage("harp_aperture_tile_energy", None, columns)?;
                let energy: f64 = decode(
                    &arena
                        .read(index[ptr::ENERGY])
                        .map_err(fail("energy read-back"))?,
                    "energy",
                )?
                .iter()
                .sum();
                if decay.check(rule, n, energy)? {
                    decayed = true;
                    break;
                }
            }
        }
        arena.synchronize().map_err(fail("final fence"))?;
        let stepping_seconds = stepping.elapsed().as_secs_f64();

        let readback = Instant::now();
        let read = |slot: usize, what: &'static str| -> Result<Vec<f64>, String> {
            decode(&arena.read(index[slot]).map_err(fail(what))?, what)
        };
        let acc_e = read(ptr::ACC_E, "exit-plane E read-back")?;
        let acc_h = read(ptr::ACC_H, "exit-plane H read-back")?;
        let acc_g = if run.gather.is_some() {
            read(ptr::ACC_G, "gather read-back")?
        } else {
            Vec::new()
        };
        let readback_seconds = readback.elapsed().as_secs_f64();
        self.launches = state.launches;
        arena.close().map_err(fail("CUDA close"))?;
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
            readback_seconds,
        })
    }
}
