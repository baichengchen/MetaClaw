//! Shared resident allocation, field descriptors, clocks, outputs and cleanup.
use super::{
    Outputs,
    stages::{self, FieldStages, Stage},
};
use crate::driver::{KernelArena, PinnedUploadBuffer};
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::{
    automatic_duration::Readback,
    direct::{Config, Direct, Observer, Port, State},
    observe::{self, Complex64},
    prepare::PackedCpml,
    scene::SceneDeviceForward,
};
use std::time::Instant;
#[path = "reuse.rs"]
mod reuse;
use reuse::CoefficientBinding;

pub(super) fn invalid(text: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, text)
}

/// Exact field-frequency positions in the already prepared RF phase table.
/// The legacy full-roster path needs no map or additional allocation.
fn sparse_observer_map(config: &Config<'_>) -> Result<Option<Vec<usize>>, ApiError> {
    let Some(observer) = config.observer else { return Ok(None); };
    if observer.frequencies == config.frequencies { return Ok(None); }
    if observer.frequencies.is_empty()
        || observer.frequencies.windows(2).any(|w| w[0] >= w[1]) {
        return Err(invalid("observer frequencies must be an ordered nonempty RF subset"));
    }
    observer.frequencies.iter().map(|frequency| {
        config.frequencies.iter().position(|f| f.to_bits() == frequency.to_bits())
            .ok_or_else(|| invalid("observer frequency is outside the RF roster"))
    }).collect::<Result<Vec<_>, _>>().map(Some)
}
pub(super) fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
pub(super) fn f64s(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
pub(super) fn usize_bytes(v: &[usize]) -> Vec<u8> {
    v.iter().flat_map(|x| (*x as u64).to_ne_bytes()).collect()
}
pub(super) fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

pub(super) fn packed_descriptor_words(
    l: &metaclaw_harp::Layout,
    p: &PackedCpml,
) -> Result<[i32; 24], ApiError> {
    l.validate()
        .map_err(|e| invalid(format!("packed layout {e:?}")))?;
    if p.rank.len() != l.profile_rows() {
        return Err(invalid("packed rank length"));
    }
    let mut words = [0; 24];
    for (kind, electric) in [true, false].into_iter().enumerate() {
        let length = if electric {
            p.electric_len
        } else {
            p.magnetic_len
        };
        i32::try_from(length).map_err(|_| invalid("packed history exceeds int32"))?;
        let mut end = 0usize;
        for c in 0..3 {
            let dims = l.dims(electric, c);
            for term in 0..2 {
                let k = 6 * kind + 2 * c + term;
                let [base, extent] = p.descriptors[k];
                let axis = metaclaw_harp::grid::derivative_axis(electric, c, term);
                if base != end || extent > dims[axis] {
                    return Err(invalid("packed descriptor extent/order"));
                }
                let count = (0..3)
                    .filter(|&a| a != axis)
                    .try_fold(extent, |n, a| n.checked_mul(dims[a]))
                    .ok_or_else(|| invalid("packed descriptor overflow"))?;
                end = base
                    .checked_add(count)
                    .ok_or_else(|| invalid("packed descriptor overflow"))?;
                if end > length {
                    return Err(invalid("packed descriptor exceeds allocation"));
                }
                words[2 * k] =
                    i32::try_from(base).map_err(|_| invalid("packed base exceeds int32"))?;
                words[2 * k + 1] =
                    i32::try_from(extent).map_err(|_| invalid("packed extent exceeds int32"))?;
            }
        }
        if end != length {
            return Err(invalid("packed descriptor incomplete allocation"));
        }
    }
    Ok(words)
}
pub(super) fn complex_bytes(v: &[Complex64]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| x.re.to_ne_bytes().into_iter().chain(x.im.to_ne_bytes()))
        .collect()
}
pub(super) fn decode32(v: Vec<u8>) -> Vec<f32> {
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect()
}
pub(super) fn decode64(v: Vec<u8>) -> Vec<f64> {
    v.as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_ne_bytes(*b))
        .collect()
}
pub(super) fn decode_complex(v: Vec<u8>) -> Vec<Complex64> {
    decode64(v)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| Complex64 { re: x[0], im: x[1] })
        .collect()
}

/// Distributed-port rate, drive, voltage, loop indices and loop weights.
type DistributedArrays<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [usize], &'a [f64]);

/// Device address as a never-dereferenced host pointer value.
fn device_ptr<T>(address: u64) -> *const T {
    std::ptr::without_provenance(address as usize)
}
fn device_ptr_mut<T>(address: u64) -> *mut T {
    std::ptr::without_provenance_mut(address as usize)
}

/// Native-endian words of one by-value kernel parameter image.
fn image_words<T: Copy>(value: &T) -> Result<Vec<u64>, ApiError> {
    let bytes = std::mem::size_of::<T>();
    if bytes == 0 || !bytes.is_multiple_of(8) || std::mem::align_of::<T>() > 8 {
        return Err(invalid("by-value parameter image ABI"));
    }
    let mut words = vec![0u64; bytes / 8];
    // SAFETY: `T` is one of the padding-free repr(C) images of
    // `metaclaw_harp_device::stage` (offsets fixed by its layout test), so all
    // bytes are initialized; the destination holds exactly `bytes` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (value as *const T).cast::<u8>(),
            words.as_mut_ptr().cast::<u8>(),
            bytes,
        );
    }
    Ok(words)
}

/// Steps per replay of a propagation batch graph (HARP-034): one graph launch
/// runs this many identical, ordered steps, so per-launch gaps amortize.
/// Remainders replay the single-step graph; the resident clock is unchanged.
pub(super) const GRAPH_STEPS: usize = 128;

pub(super) struct ResidentStorage {
    dispersion: Option<super::dispersive::GpuDispersion>,
    sparse_observer: Option<(usize, usize)>,
    pub(super) arena: KernelArena,
    pub(super) layout: metaclaw_harp::Layout,
    pub(super) packed: Option<PackedCpml>,
    pub(super) total_steps: usize,
    pub(super) copper_states: usize,
    pub(super) graph: Option<usize>,
    /// The same stage list captured `GRAPH_STEPS` times in order.
    repeated: Option<usize>,
    /// Exact total-clock remainder as (steps, graph); other partial advances
    /// retain single-step replay, so arbitrary caller boundaries stay valid.
    tail: Option<(usize, usize)>,
    pub(super) ids: [usize; 14],
    pub(super) module: usize,
    pub(super) step_descriptor: usize,
    pub(super) snapshot_count: usize,
    pub(super) dynamic: Vec<usize>,
    pub(super) steps: usize,
    pub(super) solve_counter: u64,
    pub(super) propagation_wall_s: f64,
    pub(super) propagation_gpu_s: f64,
    pub(super) finite_flag: usize,
    pub(super) finite_descriptors: Vec<(usize, usize)>,
    pub(super) field_stages: FieldStages,
    pub(super) pointers: CommonPointers,
    /// Host copies of the by-value parameter images, keyed by allocation.
    images: Vec<(usize, Vec<u64>)>,
    budget: AllocationBudget,
    rebind: Rebind,
    common: CommonPrefix,
    loaded_modules: Vec<(String, usize)>,
    common_preparation_s: f64,
    /// Read-only sampling allocations, absent for ordinary fixed horizons.
    /// These are outside every propagation graph and retire with its transient
    /// suffix on a mode transition; a resident Direct update retains them.
    duration_sampling: Option<DurationSampling>,
    /// Present only when immutable coefficients were assembled in this arena.
    setup_timings: Option<serde_json::Value>,
    device_binding: Option<DeviceBinding>,
    preparation_timings: serde_json::Value,
    lumped: Option<super::lumped::Allocation>,
    /// Rank-one port image, dense observer image and that image's observer base.
    lumped_images: Option<(usize, usize, usize)>,
    field_source: String,
    setup_module: Option<(Vec<u8>, Option<String>, usize)>,
}

/// A fenced arena with no live graph. Its retired buffer pool, native modules,
/// stream, events and context remain owned until rebuilt or explicitly closed.
pub(super) struct RecycledArena {
    arena: KernelArena,
    field_source: String,
    field_module: usize,
    setup_module: Option<(Vec<u8>, Option<String>, usize)>,
    loaded_modules: Vec<(String, usize)>,
    retired_bytes: usize,
}

#[derive(Clone, Copy)]
struct DurationSampling {
    partials: usize,
    descriptors: [usize; 2],
    pole_descriptor: Option<usize>,
}

struct DeviceBinding {
    structure: Vec<u8>,
    coefficient_ids: [usize; 8],
    module: usize,
    mutable: Vec<u8>,
}

/// Common arrays survive mode transitions; dependent mode graphs, images and
/// arrays are explicitly retired back to this prefix before rebuilding.
struct CommonPrefix {
    allocations: usize,
    dynamic: usize,
    finite: usize,
    images: usize,
    bytes: usize,
}

/// Resident update binding (HARP-030 equivalent): the allocations a new
/// candidate or material forward may rewrite in place, plus every structural
/// input that must be identical for the captured graph to remain valid.
struct Rebind {
    ca: usize,
    cb: usize,
    pec: usize,
    phases: [usize; 2],
    frequency_bits: Vec<u64>,
    /// Distributed-port integer-clock voltage phase table, if any.
    phase_v: Option<usize>,
    structure: Vec<u8>,
    mode_structure: Vec<u8>,
    pulse: usize,
    pulse_bits: Vec<u64>,
    coefficients: CoefficientBinding,
}

/// Every Config input except loss coefficients, PEC states and the DFT
/// frequencies. Equality is exact; any difference requires a fresh build.
fn structure_bytes(config: &Config<'_>) -> Vec<u8> {
    binding_bytes(config, true)
}

fn resident_source_matches(bits: &[u64], pulse: &[f64], allow_source_retarget: bool) -> bool {
    bits.len() == pulse.len()
        && (allow_source_retarget || bits.iter().copied().eq(pulse.iter().map(|v| v.to_bits())))
}

fn validate_gpu_metadata(config: &Config<'_>) -> Result<Option<Vec<usize>>, ApiError> {
    if config.frequencies.is_empty() || config.pulse.is_empty() {
        return Err(invalid("empty clock/frequency contract"));
    }
    let observer_map = sparse_observer_map(config)?;
    if let Port::Uniform { reduction, .. } = config.port
        && reduction != metaclaw_harp::direct::ModalReduction::Cuda256
    {
        return Err(invalid("GPU modal source requires Cuda256 reduction"));
    }
    Ok(observer_map)
}

fn binding_bytes(config: &Config<'_>, include_source_values: bool) -> Vec<u8> {
    let c = &config.coefficients;
    let mut out = i32s(&config.layout.v);
    macro_rules! part {
        ($bytes:expr) => {{
            let bytes = $bytes;
            out.extend((bytes.len() as u64).to_ne_bytes());
            out.extend(bytes);
        }};
    }
    for part in [c.widths, c.sh, c.ie, c.profiles] {
        part!(f32s(part));
    }
    out.extend((config.pulse.len() as u64).to_ne_bytes());
    if include_source_values {
        out.extend(f64s(config.pulse));
    }
    out.extend((config.frequencies.len() as u64).to_ne_bytes());
    for value in [config.dt, config.resistance] {
        out.extend(value.to_bits().to_ne_bytes());
    }
    out.push(u8::from(config.packed_cpml));
    match config.port {
        Port::RankOne { indices, g } => {
            out.push(0);
            part!(usize_bytes(indices));
            part!(f32s(g));
        }
        Port::Uniform {
            indices,
            u,
            metric,
            zero_indices,
            ..
        } => {
            out.push(1);
            part!(usize_bytes(indices));
            part!(f64s(u));
            out.extend(metric.to_bits().to_ne_bytes());
            part!(usize_bytes(zero_indices));
        }
        Port::Distributed {
            indices,
            rate,
            drive,
            voltage,
            loop_indices,
            loop_weights,
        } => {
            out.push(2);
            part!(usize_bytes(indices));
            for part in [rate, drive, voltage] {
                part!(f64s(part));
            }
            part!(usize_bytes(loop_indices));
            part!(f64s(loop_weights));
        }
    }
    if let Some(v) = config.copper {
        out.push(1);
        part!(usize_bytes(v.indices));
        for part in [v.alpha, v.beta, v.coupling] {
            part!(f64s(part));
        }
    } else {
        out.push(0);
    }
    if let Some(v) = config.observer {
        out.push(1);
        part!(usize_bytes(v.offsets));
        part!(usize_bytes(v.indices));
        part!(f64s(v.coefficients));
        out.extend((v.magnetic.len() as u64).to_ne_bytes());
        out.extend(v.magnetic.iter().map(|m| u8::from(*m)));
        if v.frequencies != config.frequencies {
            out.extend(b"sparse_observer");
            out.extend((v.frequencies.len() as u64).to_ne_bytes());
            for frequency in v.frequencies {
                let index = config.frequencies.iter()
                    .position(|f| f.to_bits() == frequency.to_bits()).unwrap_or(usize::MAX);
                out.extend((index as u64).to_ne_bytes());
            }
        }
    } else {
        out.push(0);
    }
    if let Some(v) = config.surface {
        out.push(1);
        part!(usize_bytes(v.indices));
        out.extend((v.magnetic.len() as u64).to_ne_bytes());
        out.extend(v.magnetic.iter().map(|m| u8::from(*m)));
        part!(f64s(v.scales));
    } else {
        out.push(0);
    }
    if !config.lumped_elements.is_empty() {
        out.extend(super::lumped::binding(config.lumped_elements));
    }
    out
}

#[derive(Clone, Copy)]
enum PhaseKind {
    Electric,
    Magnetic,
    DistributedVoltage,
}
impl PhaseKind {
    fn name(self) -> &'static str {
        match self {
            Self::Electric => "electric",
            Self::Magnetic => "magnetic",
            Self::DistributedVoltage => "distributed_voltage",
        }
    }
}

fn phase_workers() -> Result<usize, ApiError> {
    const MAX_WORKERS: usize = 32;
    let available = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(MAX_WORKERS);
    match std::env::var("METACLAW_HARP_PHASE_THREADS") {
        Ok(value) => value
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=MAX_WORKERS).contains(n))
            .map(|n| n.min(available))
            .ok_or_else(|| invalid("METACLAW_HARP_PHASE_THREADS requires 1..=32")),
        Err(std::env::VarError::NotPresent) => Ok(available),
        Err(_) => Err(invalid("METACLAW_HARP_PHASE_THREADS requires UTF-8 1..=32")),
    }
}

fn fill_phase_rows(bytes: &mut [u8], first_step: usize, config: &Config<'_>, kind: PhaseKind) {
    let row_bytes = config.frequencies.len() * 16;
    for (local_step, row) in bytes.chunks_exact_mut(row_bytes).enumerate() {
        let step = first_step + local_step;
        for (&frequency, cell) in config.frequencies.iter().zip(row.as_chunks_mut::<16>().0) {
            let value = match kind {
                PhaseKind::Electric => observe::phase(frequency, step, config.dt, false),
                PhaseKind::Magnetic => observe::phase(frequency, step, config.dt, true),
                PhaseKind::DistributedVoltage => {
                    let angle = observe::phase_angle(frequency, step, config.dt, true)
                        - core::f64::consts::PI * frequency * config.dt;
                    Complex64 {
                        re: angle.cos(),
                        im: angle.sin(),
                    }
                }
            };
            cell[..8].copy_from_slice(&value.re.to_ne_bytes());
            cell[8..].copy_from_slice(&value.im.to_ne_bytes());
        }
    }
}

/// Each worker evaluates exactly the original scalar expression, with disjoint
/// output rows and no reduction. The final byte image is filled directly, so
/// there is neither a second complex table nor a tiny allocation per entry.
fn phase_table_bytes(
    config: &Config<'_>,
    kind: PhaseKind,
    max_workers: usize,
) -> Result<Vec<u8>, ApiError> {
    let nf = config.frequencies.len();
    let items = config
        .pulse
        .len()
        .checked_mul(nf)
        .ok_or_else(|| invalid("phase table size overflow"))?;
    let bytes = items
        .checked_mul(16)
        .ok_or_else(|| invalid("phase table byte overflow"))?;
    let mut out = vec![0u8; bytes];
    fill_phase_table_bytes(config, kind, max_workers, &mut out)?;
    Ok(out)
}

fn fill_phase_table_bytes(
    config: &Config<'_>,
    kind: PhaseKind,
    max_workers: usize,
    out: &mut [u8],
) -> Result<(), ApiError> {
    let nf = config.frequencies.len();
    let items = config
        .pulse
        .len()
        .checked_mul(nf)
        .ok_or_else(|| invalid("phase table size overflow"))?;
    let bytes = items
        .checked_mul(16)
        .ok_or_else(|| invalid("phase table byte overflow"))?;
    if out.len() != bytes {
        return Err(invalid("phase output length mismatch"));
    }
    fill_phase_chunk_bytes(config, kind, max_workers, 0, out)
}

fn fill_phase_chunk_bytes(
    config: &Config<'_>,
    kind: PhaseKind,
    max_workers: usize,
    first_step: usize,
    out: &mut [u8],
) -> Result<(), ApiError> {
    const MIN_ITEMS_PER_WORKER: usize = 65_536;
    let nf = config.frequencies.len();
    let row_bytes = nf
        .checked_mul(16)
        .ok_or_else(|| invalid("phase row overflow"))?;
    if row_bytes == 0 {
        return if out.is_empty() {
            Ok(())
        } else {
            Err(invalid("nonempty phase chunk without frequencies"))
        };
    }
    if !out.len().is_multiple_of(row_bytes) {
        return Err(invalid("partial phase row"));
    }
    let row_count = out.len() / row_bytes;
    if first_step
        .checked_add(row_count)
        .is_none_or(|n| n > config.pulse.len())
    {
        return Err(invalid("phase chunk outside clock"));
    }
    let items = out.len() / 16;
    if items == 0 {
        return Ok(());
    }
    let workers = (items / MIN_ITEMS_PER_WORKER)
        .clamp(1, max_workers.max(1))
        .min(row_count);
    if workers == 1 {
        fill_phase_rows(out, first_step, config, kind);
    } else {
        let rows = row_count.div_ceil(workers);
        let chunk = rows
            .checked_mul(nf)
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(|| invalid("phase chunk overflow"))?;
        std::thread::scope(|scope| -> Result<(), ApiError> {
            for (worker, bytes) in out.chunks_mut(chunk).enumerate() {
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        fill_phase_rows(bytes, first_step + worker * rows, config, kind)
                    })
                    .map_err(|e| invalid(format!("phase worker creation: {e}")))?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn upload_phase_table(
    config: &Config<'_>,
    kind: PhaseKind,
    workers: usize,
    arena: &mut KernelArena,
    budget: &mut AllocationBudget,
    pinned: Option<&mut PinnedUploadBuffer>,
) -> Result<(usize, serde_json::Value), ApiError> {
    let bytes = config
        .pulse
        .len()
        .checked_mul(config.frequencies.len())
        .and_then(|n| n.checked_mul(16))
        .ok_or_else(|| invalid("phase table byte overflow"))?;
    budget.next(bytes)?;
    let started = Instant::now();
    let (id, compute_s, upload_s, pinned_source, chunks) = if let Some(buffer) = pinned {
        let id = budget.zeroed(arena, bytes)?;
        let row_bytes = config.frequencies.len() * 16;
        let rows = buffer.byte_len() / row_bytes;
        let (mut compute_s, mut upload_s, mut chunks) = (0., 0., 0usize);
        for first_step in (0..config.pulse.len()).step_by(rows) {
            let row_count = rows.min(config.pulse.len() - first_step);
            let used = row_count * row_bytes;
            let computed = Instant::now();
            fill_phase_chunk_bytes(
                config,
                kind,
                workers,
                first_step,
                &mut buffer.bytes_mut()?[..used],
            )?;
            compute_s += computed.elapsed().as_secs_f64();
            let uploaded = Instant::now();
            arena.write_pinned(id, first_step * row_bytes, buffer, used)?;
            upload_s += uploaded.elapsed().as_secs_f64();
            chunks += 1;
        }
        (id, compute_s, upload_s, true, chunks)
    } else {
        let phase = phase_table_bytes(config, kind, workers)?;
        let compute_s = started.elapsed().as_secs_f64();
        let uploaded = Instant::now();
        let id = budget.upload(arena, &phase)?;
        (id, compute_s, uploaded.elapsed().as_secs_f64(), false, 1)
    };
    Ok((
        id,
        serde_json::json!({"kind":kind.name(),"compute_s":compute_s,"upload_s":upload_s,"bytes":bytes,"pinned_source":pinned_source,"chunks":chunks}),
    ))
}

fn phase_bytes(config: &Config<'_>, magnetic: bool) -> Result<Vec<u8>, ApiError> {
    phase_table_bytes(
        config,
        if magnetic {
            PhaseKind::Magnetic
        } else {
            PhaseKind::Electric
        },
        phase_workers()?,
    )
}

/// Unscaled `(cos, sin)` of the distributed voltage angle, exactly as
/// `port_models::distributed::accumulate_dft` evaluates it on the host.
fn voltage_phase_bytes(config: &Config<'_>) -> Result<Vec<u8>, ApiError> {
    phase_table_bytes(config, PhaseKind::DistributedVoltage, phase_workers()?)
}

fn same_phase_frequencies(bits: &[u64], frequencies: &[f64]) -> bool {
    bits.iter()
        .copied()
        .eq(frequencies.iter().map(|f| f.to_bits()))
}

/// Metadata-only private view: full-grid slices are never dereferenced on
/// this route; setup supplies and audits their device allocations separately.
fn device_config<'a>(prepared: &'a SceneDeviceForward, widths: &'a [f32]) -> Config<'a> {
    Config {
        layout: prepared.physical.layout,
        coefficients: metaclaw_harp::YeeCoefficients {
            widths,
            sh: &[],
            ie: &[],
            ca: &[],
            cb: &[],
            profiles: &prepared.profiles,
            pec: &[],
        },
        dt: prepared.dt,
        pulse: &prepared.pulse,
        frequencies: &prepared.frequencies,
        resistance: prepared.resistance,
        port: match &prepared.distributed {
            Some(port) => Port::distributed(port),
            None => Port::RankOne {
                indices: &prepared.indices,
                g: &prepared.g,
            },
        },
        copper: None,
        observer: prepared.observer.as_ref().map(|o| Observer {
            offsets: &o.offsets,
            indices: &o.indices,
            coefficients: &o.coefficients,
            magnetic: &o.magnetic,
            frequencies: &prepared.observer_frequencies,
        }),
        surface: prepared.radiation.as_ref().map(|r| r.surface_monitor()),
        packed_cpml: true,
        lumped_elements: &prepared.lumped_elements,
    }
}

/// Admission of the small host contract on the device route. Full-grid metric
/// admission is performed by the setup kernels and their fenced audit before
/// any propagation descriptor is built.
fn validate_device_metadata(
    prepared: &SceneDeviceForward,
    config: &Config<'_>,
) -> Result<(), ApiError> {
    config
        .layout
        .validate()
        .map_err(|e| invalid(format!("device setup layout: {e:?}")))?;
    let ne = config.layout.count(true);
    let nh = config.layout.count(false);
    if prepared.widths.len() != prepared.physical.widths.len()
        || prepared.widths.iter().zip(&prepared.physical.widths)
            .any(|(&width, &physical)| width.to_bits() != (physical as f32).to_bits())
    {
        return Err(invalid("setup width cast mismatch"));
    }
    let mut source = prepared.indices.clone();
    source.sort_unstable();
    let mut actual = config.port.indices().to_vec();
    actual.sort_unstable();
    if !config.dt.is_finite()
        || config.dt <= 0.
        || !(config.dt as f32).is_finite()
        || config.dt as f32 <= 0.
        || !config.resistance.is_finite()
        || config.resistance <= 0.
        || config.pulse.is_empty()
        || config.pulse.iter().any(|x| !x.is_finite())
        || config.frequencies.is_empty()
        || config
            .frequencies
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.)
        || config.frequencies.windows(2).any(|w| w[0] >= w[1])
        || config.coefficients.widths.len()
            != config.layout.v[..3]
                .iter()
                .map(|&n| n as usize)
                .sum::<usize>()
        || config
            .coefficients
            .widths
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.)
        || config.coefficients.profiles.len() != 3 * config.layout.profile_rows()
        || config.coefficients.profiles.iter().any(|x| !x.is_finite())
        || prepared.pec_indices.iter().any(|&i| i >= ne)
        || prepared.magnetic_wall_indices.iter().any(|&i| i >= config.layout.count(false))
        || !prepared.magnetic_wall_indices.windows(2).all(|w| w[0] < w[1])
        || !prepared.pec_indices.windows(2).all(|w| w[0] < w[1])
        || prepared.indices.len() != prepared.g.len()
        || prepared.indices.len() != prepared.g_geometry.len()
        || prepared.g.iter().any(|x| !x.is_finite())
        || prepared.g_geometry.iter().any(|x| !x.is_finite())
        || source.windows(2).any(|w| w[0] == w[1])
        || actual.windows(2).any(|w| w[0] == w[1])
        || config.port.indices() != prepared.indices.as_slice()
        || actual
            .iter()
            .any(|&i| i >= ne || prepared.pec_indices.binary_search(&i).is_ok())
        || config.copper.is_some()
        || prepared
            .indices
            .iter()
            .any(|&i| i >= ne || prepared.pec_indices.binary_search(&i).is_ok())
    {
        return Err(invalid("invalid device setup metadata"));
    }
    match config.port {
        Port::RankOne { indices, g } => {
            if indices.len() != g.len() || g.iter().any(|x| !x.is_finite()) {
                return Err(invalid("invalid device rank-one port metadata"));
            }
        }
        Port::Distributed {
            indices,
            rate,
            drive,
            voltage,
            loop_indices,
            loop_weights,
        } => {
            if indices.is_empty()
                || [rate, drive, voltage]
                    .iter()
                    .any(|v| v.len() != indices.len())
                || rate.iter().any(|x| !x.is_finite() || *x <= 0.)
                || drive
                    .iter()
                    .chain(voltage)
                    .chain(loop_weights)
                    .any(|x| !x.is_finite())
                || loop_indices.is_empty()
                || loop_indices.len() != loop_weights.len()
                || loop_indices.iter().any(|&i| i >= nh)
            {
                return Err(invalid("invalid device distributed port metadata"));
            }
        }
        Port::Uniform { .. } => return Err(invalid("uniform port requires host preparation")),
    }
    if let Some(o) = config.observer {
        let no = o.magnetic.len();
        if o.offsets.len() != no + 1
            || o.offsets[0] != 0
            || o.offsets[no] != o.indices.len()
            || o.indices.len() != o.coefficients.len()
            || o.offsets.windows(2).any(|w| w[0] > w[1])
            || o.coefficients.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("invalid device observer metadata"));
        }
        sparse_observer_map(config)?;
        for m in 0..no {
            if o.indices[o.offsets[m]..o.offsets[m + 1]]
                .iter()
                .any(|&i| i >= if o.magnetic[m] { nh } else { ne })
            {
                return Err(invalid("device observer index outside field"));
            }
        }
    }
    if let Some(s) = config.surface
        && (s.magnetic.len() != s.indices.len()
            || s.scales.len() != s.indices.len()
            || s.scales.iter().any(|x| !x.is_finite())
            || (0..s.indices.len()).any(|m| s.indices[m] >= if s.magnetic[m] { nh } else { ne }))
    {
        return Err(invalid("invalid device surface metadata"));
    }
    if !prepared.lumped_elements.is_empty() {
        validate_device_lumped(prepared, config)?;
    }
    Ok(())
}

fn validate_device_lumped(prepared: &SceneDeviceForward, config: &Config<'_>) -> Result<(), ApiError> {
    use std::collections::BTreeSet;
    let reject = || invalid("Lumped elements require valid disjoint passive non-CPML device supports.");
    prepared.physical.validate().map_err(|_| reject())?;
    if prepared.lumped_elements.len() > 1024 { return Err(reject()); }
    let mut occupied: BTreeSet<_> = config.port.indices().iter().copied().collect();
    let mut identifiers = BTreeSet::new();
    for element in &prepared.lumped_elements {
        if element.id.is_empty() || !identifiers.insert(&element.id)
            || element.indices.is_empty() || element.indices.len()!=element.weights.len()
            || element.indices.len()!=element.response.len() {
            return Err(reject());
        }
        let c = &element.coefficients;
        if c.topology>1 || c.has_inductor>1 || c.has_capacitor>1
            || !c.conductance_s.is_finite() || c.conductance_s<=0.
            || [c.history_i,c.history_v,c.inductor_step,c.capacitor_step,c.r_ohm]
                .iter().any(|v|!v.is_finite()) || c.r_ohm<0. {
            return Err(reject());
        }
        let mut beta = 0.;
        for ((&index,&weight),&response) in element.indices.iter().zip(&element.weights).zip(&element.response) {
            if index>=config.layout.count(true) || !occupied.insert(index)
                || prepared.pec_indices.binary_search(&index).is_ok()
                || !weight.is_finite() || weight==0. || !response.is_finite() {
                return Err(reject());
            }
            let metric = prepared.physical.electric_at(index).ok_or_else(reject)?;
            if metric.copper_loss!=0. || !metric.loss.is_finite() || metric.loss<0.
                || response!=f64::from((config.dt/(1.+config.dt*metric.loss/2.)) as f32)*weight {
                return Err(reject());
            }
            beta += weight*response;
            let (component,mut node) = config.layout.decode(index,true);
            for (axis,value) in node.iter_mut().enumerate() { if axis!=component { *value+=1; } }
            for axis in 0..3 {
                let rows = if axis==component {
                    [config.layout.profile_row(axis,node[axis],true),
                        config.layout.profile_row(axis,node[axis]+1,true),
                        config.layout.profile_row(axis,node[axis],false)]
                } else {
                    [config.layout.profile_row(axis,node[axis],true);3]
                };
                for row in rows {
                    if config.coefficients.profiles[3*row]!=1. || config.coefficients.profiles[3*row+1]!=0. {
                        return Err(reject());
                    }
                }
            }
        }
        if element.beta!=beta || c.inverse_denominator(beta).map_err(|_|reject())?!=element.inverse_denominator {
            return Err(reject());
        }
    }
    Ok(())
}

/// Exact immutable inputs for a compact propagation graph. Pulse samples
/// have their own bit binding and can be rewritten by the HTTP reuse path.
fn device_structure(prepared: &SceneDeviceForward, config: &Config<'_>) -> Vec<u8> {
    fn part(out: &mut Vec<u8>, bytes: Vec<u8>) {
        out.extend((bytes.len() as u64).to_ne_bytes());
        out.extend(bytes);
    }
    let p = &prepared.physical;
    let mut out = binding_bytes(config, false);
    if !prepared.magnetic_wall_indices.is_empty() {
        part(&mut out, usize_bytes(&prepared.magnetic_wall_indices));
    }
    for axis in &p.axes {
        out.extend((axis.len() as u64).to_ne_bytes());
        out.extend(f64s(axis));
    }
    part(&mut out, f64s(&p.widths));
    part(&mut out, f64s(&p.factors));
    part(&mut out, i32s(&p.electric_offsets));
    part(&mut out, i32s(&p.magnetic_offsets));
    // Electric scalar pairs are (epsilon step, conductivity). Only the first
    // term contributes to mass/ie or graph structure.
    out.extend((p.electric_scalars.len() as u64).to_ne_bytes());
    for pair in p.electric_scalars.as_chunks::<2>().0 {
        out.extend(pair[0].to_bits().to_ne_bytes());
    }
    part(&mut out, f64s(&p.magnetic_scalars));
    part(&mut out, i32s(&p.copper_flags));
    out.extend((p.electric_boxes as u64).to_ne_bytes());
    out.extend((p.magnetic_boxes as u64).to_ne_bytes());
    part(&mut out, f64s(&prepared.g_geometry));
    match prepared.thin_edges {
        Some(radius) => {
            out.push(1);
            out.extend(radius.to_bits().to_ne_bytes());
        }
        None => out.push(0),
    }
    match &prepared.correction {
        Some(c) => {
            out.push(1);
            part(&mut out, usize_bytes(&c.electric_index));
            part(&mut out, f64s(&c.electric_gamma));
            part(&mut out, usize_bytes(&c.magnetic_index));
            part(&mut out, f64s(&c.magnetic_gamma));
        }
        None => out.push(0),
    }
    out
}

/// Only conductivity and PEC membership vary outside the immutable compact
/// binding. Exact bytes avoid assigning an unchanged material a new generation.
fn device_mutable_bytes(prepared: &SceneDeviceForward) -> Vec<u8> {
    let mut out = Vec::with_capacity(prepared.physical.electric_scalars.len() * 4
        + prepared.pec_indices.len() * 8);
    for pair in prepared.physical.electric_scalars.as_chunks::<2>().0 {
        out.extend(pair[1].to_bits().to_ne_bytes());
    }
    out.extend(usize_bytes(&prepared.pec_indices));
    out
}

impl ResidentStorage {
    pub(super) fn prepare(
        config: Config<'_>,
        ptx: &str,
        device: i32,
        allocation_cap: Option<usize>,
    ) -> Result<Self, ApiError> {
        Self::prepare_core(config, ptx, device, allocation_cap, None, None, None)
    }

    pub(super) fn prepare_dispersive(
        config: Config<'_>,
        dispersion: &metaclaw_harp::dispersive_scene::PreparedDispersion,
        ptx: &str,
        device: i32,
        allocation_cap: Option<usize>,
    ) -> Result<Self, ApiError> {
        super::dispersive::validate_lumped_combination(
            !dispersion.indices.is_empty(), !config.lumped_elements.is_empty())?;
        Direct::validate_config(&config).map_err(|e| invalid(format!("Direct admission: {e:?}")))?;
        super::dispersive::validate_support(dispersion, &config.layout,
            config.coefficients.pec, config.coefficients.profiles, config.copper.is_some())?;
        if dispersion.indices.is_empty() {
            return Self::prepare(config, ptx, device, allocation_cap);
        }
        Self::prepare_core(config, ptx, device, allocation_cap, None, Some(dispersion), None)
    }

    pub(super) fn prepare_device(
        prepared: &SceneDeviceForward,
        ptx: &str,
        setup_ptx: &[u8],
        setup_fallback: Option<&str>,
        device: i32,
        allocation_cap: Option<usize>,
    ) -> Result<Self, ApiError> {
        let widths: Vec<_> = prepared.physical.widths.iter().map(|&x| x as f32).collect();
        let config = device_config(prepared, &widths);
        validate_device_metadata(prepared, &config)?;
        Self::prepare_core(
            config,
            ptx,
            device,
            allocation_cap,
            Some((prepared, setup_ptx, setup_fallback)),
            None,
            None,
        )
    }

    pub(super) fn recycle(mut self) -> Result<RecycledArena, ApiError> {
        // The native arena proves completion before destroying descriptors,
        // graphs or buffers. Modules, stream/events and context are retained.
        self.arena.configure_reuse_pool(self.budget.cap.unwrap_or(usize::MAX))?;
        self.arena.release_transient(0)?;
        Ok(RecycledArena {
            arena: self.arena,
            field_source: self.field_source,
            field_module: self.module,
            setup_module: self.setup_module,
            loaded_modules: self.loaded_modules,
            retired_bytes: self.budget.used,
        })
    }

    pub(super) fn prepare_recycled(
        config: Config<'_>,
        dispersion: Option<&metaclaw_harp::dispersive_scene::PreparedDispersion>,
        ptx: &str,
        device: i32,
        cap: usize,
        recycled: RecycledArena,
    ) -> Result<Self, ApiError> {
        if let Some(d) = dispersion {
            super::dispersive::validate_support(d, &config.layout, config.coefficients.pec,
                config.coefficients.profiles, config.copper.is_some())?;
        }
        let dispersion = dispersion.filter(|d| !d.indices.is_empty());
        Self::prepare_core(config, ptx, device, Some(cap), None, dispersion, Some(recycled))
    }

    pub(super) fn prepare_device_recycled(
        prepared: &SceneDeviceForward,
        ptx: &str,
        setup: &[u8],
        fallback: Option<&str>,
        device: i32,
        cap: usize,
        recycled: RecycledArena,
    ) -> Result<Self, ApiError> {
        let config = device_config(prepared, &prepared.widths);
        validate_device_metadata(prepared, &config)?;
        Self::prepare_core(config, ptx, device, Some(cap),
            Some((prepared, setup, fallback)), None, Some(recycled))
    }

    fn prepare_core(
        config: Config<'_>,
        ptx: &str,
        device: i32,
        allocation_cap: Option<usize>,
        device_setup: Option<(&SceneDeviceForward, &[u8], Option<&str>)>,
        dispersion: Option<&metaclaw_harp::dispersive_scene::PreparedDispersion>,
        recycled: Option<RecycledArena>,
    ) -> Result<Self, ApiError> {
        super::dispersive::validate_lumped_combination(
            dispersion.is_some_and(|d| !d.indices.is_empty()), !config.lumped_elements.is_empty())?;
        let prepared_at = Instant::now();
        if device_setup.is_none() {
            Direct::validate_config(&config)
                .map_err(|e| invalid(format!("Direct admission: {e:?}")))?;
        }
        let observer_map = validate_gpu_metadata(&config)?;
        let l = &config.layout;
        let c = &config.coefficients;
        let ne = l.count(true);
        let nh = l.count(false);
        let nf = config.frequencies.len();
        let packed = if config.packed_cpml {
            Some(PackedCpml::new(l, c.profiles).map_err(|e| invalid(format!("CPML: {e:?}")))?)
        } else {
            None
        };
        let compact_words = packed
            .as_ref()
            .map(|p| packed_descriptor_words(l, p))
            .transpose()?;
        let phase_worker_limit = phase_workers()?;
        let admission_s = prepared_at.elapsed().as_secs_f64();
        let mut budget = AllocationBudget::new(allocation_cap);
        let context_started = Instant::now();
        let context_reused = recycled.is_some();
        let (mut arena, field_module, mut setup_module, loaded_modules, retired_bytes) =
            match recycled {
                Some(recycled) => {
                    if recycled.field_source != ptx {
                        // This worker never changes kernel identity. Refuse an
                        // accidental cross-image reuse instead of aliasing code.
                        recycled.arena.close()?;
                        return Err(invalid("resident field image changed"));
                    }
                    (recycled.arena, Some(recycled.field_module), recycled.setup_module,
                        recycled.loaded_modules, recycled.retired_bytes)
                }
                None => (KernelArena::create(device)?, None, None, Vec::new(), 0),
            };
        let context_s = if context_reused { 0. } else { context_started.elapsed().as_secs_f64() };
        if context_reused {
            arena.configure_reuse_pool(allocation_cap.unwrap_or(usize::MAX))?;
        }
        let coefficient_started = Instant::now();
        let mut pointers = Vec::new();
        let mut ids = [0; 14];
        let mut dynamic = Vec::new();
        let mut coefficient_ids = [0; 8];
        let mut device_binding = None;
        let setup_timings = if let Some((prepared, setup_ptx, setup_fallback)) = device_setup {
            let cached_module = setup_module.as_ref().and_then(|(image, fallback, module)| {
                (image.as_slice() == setup_ptx && fallback.as_deref() == setup_fallback)
                    .then_some(*module)
            });
            let setup = if let Some(module) = cached_module {
                super::setup::prepare_with_loaded_module(
                    &mut arena, prepared, module, allocation_cap)?
            } else {
                super::setup::prepare_in_arena_with_ptx_fallback(
                    &mut arena, prepared, setup_ptx, setup_fallback, allocation_cap)?
            };
            setup_module = Some((setup_ptx.to_vec(), setup_fallback.map(str::to_owned), setup.module));
            coefficient_ids = setup.coefficient_ids;
            budget.used = setup.retained_bytes;
            device_binding = Some(DeviceBinding {
                structure: device_structure(prepared, &config),
                coefficient_ids,
                module: setup.module,
                mutable: device_mutable_bytes(prepared),
            });
            Some(setup.timings)
        } else {
            // Serialize and release one coefficient at a time; retaining all
            // eight images needlessly doubled peak host preparation memory.
            for (k, id) in coefficient_ids.iter_mut().enumerate() {
                let bytes = match k {
                    0 => i32s(&l.v),
                    1 => f32s(c.widths),
                    2 => f32s(c.sh),
                    3 => f32s(c.ie),
                    4 => f32s(c.ca),
                    5 => f32s(c.cb),
                    6 => f32s(c.profiles),
                    7 => c.pec.to_vec(),
                    _ => unreachable!(),
                };
                *id = budget.upload(&mut arena, &bytes)?;
            }
            None
        };
        for id in coefficient_ids {
            pointers.push(arena.pointer(id)?);
        }
        let coefficients_s = coefficient_started.elapsed().as_secs_f64();
        let module_started = Instant::now();
        let module = match field_module {
            Some(module) => module,
            None => arena.load_ptx(ptx)?,
        };
        let propagation_module_s = if context_reused { 0. } else { module_started.elapsed().as_secs_f64() };
        let dynamic_started = Instant::now();
        for (out, bytes) in [(0, 4 * ne), (1, 4 * nh)] {
            let i = budget.zeroed(&mut arena, bytes)?;
            ids[out] = i;
            dynamic.push(i);
            pointers.push(arena.pointer(i)?);
        }
        if packed.is_some() {
            // Packed kernels address histories through their explicit wrapper;
            // no complete E/H map is constructed on the host or uploaded.
            pointers.extend([0, 0]);
        } else {
            for n in [ne, nh] {
                let map = (0..n)
                    .flat_map(|t| [t, n + t])
                    .map(|i| {
                        i32::try_from(i).map_err(|_| invalid("dense history index exceeds int32"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let i = budget.upload(&mut arena, &i32s(&map))?;
                pointers.push(arena.pointer(i)?);
            }
        }
        for (out, n) in [
            (2, packed.as_ref().map_or(2 * ne, |p| p.electric_len)),
            (3, packed.as_ref().map_or(2 * nh, |p| p.magnetic_len)),
        ] {
            let i = budget.zeroed(&mut arena, 4 * n)?;
            ids[out] = i;
            dynamic.push(i);
            pointers.push(arena.pointer(i)?);
        }
        let mut yee = pointers
            .iter()
            .flat_map(|x| x.to_ne_bytes())
            .collect::<Vec<u8>>();
        yee.extend((config.dt as f32).to_ne_bytes());
        yee.extend([0u8; 4]);
        if yee.len() != std::mem::size_of::<metaclaw_harp_device::YeeDeviceView>() {
            return Err(invalid("unsupported device descriptor ABI"));
        }
        let yee = budget.upload(&mut arena, &yee)?;
        // Compact CPML: the by-value kernels read the canonical rank table and
        // carry the 24 validated descriptor words in their parameter image.
        let mut rank_pointer = 0;
        if let Some(p) = &packed {
            let rank = budget.upload(&mut arena, &i32s(&p.rank))?;
            rank_pointer = arena.pointer(rank)?;
        }
        let fields_and_cpml_s = dynamic_started.elapsed().as_secs_f64();
        let mut words = vec![arena.pointer(yee)?];
        // Phase tables are allocated before the step-descriptor closure so a
        // resident update can rewrite them in place for a new frequency.
        let mut phase_ids = [0; 2];
        let mut phase_pointers = [0; 2];
        let mut phase_timings = Vec::new();
        let distributed = matches!(config.port, Port::Distributed { .. });
        let phase_bytes = config
            .pulse
            .len()
            .checked_mul(nf)
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(|| invalid("phase table byte overflow"))?;
        budget.next(
            phase_bytes
                .checked_mul(if distributed { 3 } else { 2 })
                .ok_or_else(|| invalid("phase allocation overflow"))?,
        )?;
        // One bounded host buffer is reused only after each owned-stream DMA
        // completion fence. Smaller tables retain the ordinary byte Vec path.
        let pinned_started = Instant::now();
        let row_bytes = nf * 16;
        let chunk_cap = 128 * 1024 * 1024;
        let pinned_bytes = (phase_bytes.min(chunk_cap) / row_bytes) * row_bytes;
        let mut pinned = if phase_bytes >= 4 * 1024 * 1024 && pinned_bytes != 0 {
            Some(arena.pinned_upload_buffer(pinned_bytes)?)
        } else {
            None
        };
        let pinned_upload_bytes = pinned.as_ref().map_or(0, PinnedUploadBuffer::byte_len);
        let pinned_allocation_s = pinned_started.elapsed().as_secs_f64();
        for (k, kind) in [PhaseKind::Electric, PhaseKind::Magnetic]
            .into_iter()
            .enumerate()
        {
            let (id, timing) = upload_phase_table(
                &config,
                kind,
                phase_worker_limit,
                &mut arena,
                &mut budget,
                pinned.as_mut(),
            )?;
            phase_ids[k] = id;
            phase_timings.push(timing);
            phase_pointers[k] = arena.pointer(id)?;
        }
        let phase_v = if distributed {
            let (id, timing) = upload_phase_table(
                &config,
                PhaseKind::DistributedVoltage,
                phase_worker_limit,
                &mut arena,
                &mut budget,
                pinned.as_mut(),
            )?;
            phase_timings.push(timing);
            Some(id)
        } else {
            None
        };
        let released = Instant::now();
        if let Some(buffer) = pinned {
            buffer.close()?;
        }
        let pinned_release_s = released.elapsed().as_secs_f64();
        let descriptors_started = Instant::now();
        let phase_v_pointer = match phase_v {
            Some(id) => arena.pointer(id)?,
            None => 0,
        };
        let pulse_id = budget.upload(&mut arena, &f64s(config.pulse))?;
        let pulse_pointer = arena.pointer(pulse_id)?;
        let mut put = |bytes: Vec<u8>, state: bool, out: Option<usize>| -> Result<u64, ApiError> {
            let id = budget.upload(&mut arena, &bytes)?;
            if state {
                dynamic.push(id);
            }
            if let Some(out) = out {
                ids[out] = id;
            }
            arena.pointer(id)
        };
        let copper = config.copper;
        let nc = copper.map_or(0, |v| v.indices.len());
        let nk = copper.map_or(0, |v| v.alpha.len());
        words.push(put(
            usize_bytes(copper.map_or(&[], |v| v.indices)),
            false,
            None,
        )?);
        words.push(put(f64s(copper.map_or(&[], |v| v.alpha)), false, None)?);
        words.push(put(f64s(copper.map_or(&[], |v| v.beta)), false, None)?);
        words.push(put(f64s(copper.map_or(&[], |v| v.coupling)), false, None)?);
        words.push(put(vec![0; 8 * nc * nk], true, Some(4))?);
        words.push(put(vec![0; 8 * nc], true, Some(11))?);
        words.extend([nc as u64, nk as u64]);
        let none: DistributedArrays<'_> = (&[], &[], &[], &[], &[]);
        let (pi, pu, pg, zi, metric, kind, edges) = match config.port {
            Port::RankOne { indices, g } => (indices, &[][..], g, &[][..], 0., 0u64, none),
            Port::Uniform {
                indices,
                u,
                metric,
                zero_indices,
                ..
            } => (indices, u, &[][..], zero_indices, metric, 1u64, none),
            Port::Distributed {
                indices,
                rate,
                drive,
                voltage,
                loop_indices,
                loop_weights,
            } => (
                indices,
                &[][..],
                &[][..],
                &[][..],
                0.,
                2u64,
                (rate, drive, voltage, loop_indices, loop_weights),
            ),
        };
        words.push(put(usize_bytes(pi), false, None)?);
        words.push(put(f64s(pu), false, None)?);
        words.push(put(f32s(pg), false, None)?);
        words.push(put(usize_bytes(zi), false, None)?);
        words.push(put(vec![0; 8 * pi.len()], true, Some(12))?);
        words.push(put(vec![0; 8 * zi.len()], true, Some(13))?);
        // Modal reduction lanes, or the by-value rank-one product scratch.
        words.push(put(vec![0; 8 * 256.max(2 * pi.len())], true, None)?);
        words.push(put(vec![0; 8 * 5], true, Some(5))?);
        words.push(pulse_pointer);
        words.push(put(vec![0; 16 * 3 * nf], true, Some(6))?);
        words.push(put(vec![0; 8 * 3 * config.pulse.len()], true, Some(7))?);
        words.extend([
            pi.len() as u64,
            zi.len() as u64,
            config.pulse.len() as u64,
            nf as u64,
            kind,
            config.resistance.to_bits(),
            metric.to_bits(),
            config.dt.to_bits(),
        ]);
        words.extend(phase_pointers);
        let o = config.observer;
        let no = o.map_or(0, |v| v.magnetic.len());
        let observer_frequencies = o.map_or(0, |v| v.frequencies.len());
        words.push(put(usize_bytes(o.map_or(&[], |v| v.offsets)), false, None)?);
        words.push(put(usize_bytes(o.map_or(&[], |v| v.indices)), false, None)?);
        words.push(put(f64s(o.map_or(&[], |v| v.coefficients)), false, None)?);
        words.push(put(
            o.map_or_else(Vec::new, |v| {
                v.magnetic.iter().map(|m| u8::from(*m)).collect()
            }),
            false,
            None,
        )?);
        words.push(put(vec![0; 16 * no * observer_frequencies], true, Some(8))?);
        words.push(put(vec![0; 8 * no], true, Some(9))?);
        words.push(no as u64);
        let s = config.surface;
        let ns = s.map_or(0, |v| v.indices.len());
        words.push(put(usize_bytes(s.map_or(&[], |v| v.indices)), false, None)?);
        words.push(put(
            s.map_or_else(Vec::new, |v| {
                v.magnetic.iter().map(|m| u8::from(*m)).collect()
            }),
            false,
            None,
        )?);
        words.push(put(f64s(s.map_or(&[], |v| v.scales)), false, None)?);
        words.push(put(vec![0; 16 * ns * nf], true, Some(10))?);
        words.push(ns as u64);
        let (rate, drive, voltage, loop_indices, loop_weights) = edges;
        for part in [rate, drive, voltage] {
            words.push(put(f64s(part), false, None)?);
        }
        words.push(put(usize_bytes(loop_indices), false, None)?);
        words.push(put(f64s(loop_weights), false, None)?);
        words.push(phase_v_pointer);
        words.push(loop_indices.len() as u64);
        let stepbytes = words
            .iter()
            .flat_map(|x| x.to_ne_bytes())
            .collect::<Vec<_>>();
        if stepbytes.len() != std::mem::size_of::<metaclaw_harp_device::StepDeviceView>() {
            return Err(invalid("step descriptor ABI"));
        }
        let step = budget.upload(&mut arena, &stepbytes)?;
        let sparse_observer = observer_map.map(|indices| -> Result<_, ApiError> {
            let map = budget.upload(&mut arena, &usize_bytes(&indices))?;
            let words = usize_bytes(&[
                arena.pointer(step)? as usize, arena.pointer(map)? as usize, indices.len(),
            ]);
            let descriptor = budget.upload(&mut arena, &words)?;
            let count = nf.max(no * indices.len()).max(ns * nf);
            Ok((descriptor, count))
        }).transpose()?;
        // HARP-034 by-value parameter images over exactly the same allocations.
        macro_rules! at {
            ($field:ident) => {
                words[std::mem::offset_of!(metaclaw_harp_device::StepDeviceView, $field) / 8]
            };
        }
        use metaclaw_harp_device::stage::{MagneticParams, PortParams, SnapshotParams, YeeParams};
        let yee_values = YeeParams {
            layout: config.layout,
            dt: config.dt as f32,
            widths: device_ptr(pointers[1]),
            sh: device_ptr(pointers[2]),
            ie: device_ptr(pointers[3]),
            ca: device_ptr(pointers[4]),
            cb: device_ptr(pointers[5]),
            profiles: device_ptr(pointers[6]),
            pec: device_ptr(pointers[7]),
            e: device_ptr_mut(pointers[8]),
            h: device_ptr_mut(pointers[9]),
            e_history: device_ptr_mut(pointers[12]),
            h_history: device_ptr_mut(pointers[13]),
            rank: device_ptr(rank_pointer),
            descriptors: compact_words.unwrap_or([0; 24]),
            coordinate_divisors: YeeParams::coordinate_divisors(&config.layout)
                .ok_or_else(|| invalid("coordinate divider admission"))?,
        };
        let gather = SnapshotParams {
            e: device_ptr(pointers[8]),
            copper_indices: device_ptr(at!(copper_indices)),
            port_indices: device_ptr(at!(port_indices)),
            zero_indices: device_ptr(at!(zero_indices)),
            old_copper: device_ptr_mut(at!(old_copper)),
            old_port: device_ptr_mut(at!(old_port)),
            old_zero: device_ptr_mut(at!(old_zero)),
            copper_count: nc,
            port_count: pi.len(),
            zero_count: zi.len(),
        };
        let port_values = PortParams {
            e: device_ptr_mut(pointers[8]),
            cb: device_ptr(pointers[5]),
            indices: device_ptr(at!(port_indices)),
            g: device_ptr(at!(port_g)),
            u: device_ptr(at!(port_u)),
            zero_indices: device_ptr(at!(zero_indices)),
            old_port: device_ptr(at!(old_port)),
            old_zero: device_ptr(at!(old_zero)),
            partial: device_ptr_mut(at!(partial)),
            state: device_ptr_mut(at!(port_state)),
            pulse: device_ptr(at!(pulse)),
            count: pi.len(),
            zero_count: zi.len(),
            steps: config.pulse.len(),
            kind: kind as usize,
            resistance: config.resistance,
            metric,
        };
        let images = [
            image_words(&yee_values)?,
            image_words(&MagneticParams {
                yee: yee_values,
                snapshot: SnapshotParams {
                    copper_count: 0,
                    port_count: 0,
                    zero_count: 0,
                    ..gather
                },
            })?,
            image_words(&MagneticParams {
                yee: yee_values,
                snapshot: gather,
            })?,
            image_words(&gather)?,
            image_words(&port_values)?,
        ];
        let mut image_ids = [0; 5];
        let mut owned_images = Vec::new();
        for (k, image) in images.into_iter().enumerate() {
            let bytes = image
                .iter()
                .flat_map(|w| w.to_ne_bytes())
                .collect::<Vec<_>>();
            image_ids[k] = budget.upload(&mut arena, &bytes)?;
            owned_images.push((image_ids[k], image));
        }
        let field_stages = FieldStages {
            module,
            packed: packed.is_some(),
            electric: image_ids[0],
            magnetic: image_ids[1],
            magnetic_snapshot: image_ids[2],
            snapshot: image_ids[3],
            port_values: image_ids[4],
            step,
            ne,
            nh,
            copper: nc,
            poles: nk,
            port: pi.len(),
            zero_port: zi.len(),
            distributed,
            observers: no,
            surface: ns,
            frequencies: nf,
        };
        let lumped_e_pointer = pointers[8];
        let pointers = CommonPointers::from_step_words(&words)?;
        let finite_flag = budget.upload(&mut arena, &[0; 4])?;
        let mut finite_descriptors = Vec::new();
        for (index, allocation) in ids.iter().enumerate() {
            // Observer sample counts are integers, all other retained dynamic
            // allocations are float fields, histories or spectral accumulators.
            if index == 9 {
                continue;
            }
            let width = if index < 4 { 4 } else { 8 };
            let count = arena.bytes(*allocation)? / width;
            if count == 0 {
                continue;
            }
            let words = [
                arena.pointer(*allocation)?,
                count as u64,
                width as u64,
                arena.pointer(finite_flag)?,
            ];
            let descriptor = budget.upload(
                &mut arena,
                &words
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect::<Vec<_>>(),
            )?;
            finite_descriptors.push((descriptor, count));
        }
        let electric_pointer = arena.pointer(ids[0])?;
        let dispersion = dispersion.map(|d| super::dispersive::GpuDispersion::upload(
            &mut arena, &mut budget, d, ne, electric_pointer,
        )).transpose()?;
        if let Some(d) = &dispersion {
            dynamic.extend([d.state, d.old_e]);
            for allocation in [d.state, d.old_e] {
                let count = arena.bytes(allocation)? / 4;
                let data = [arena.pointer(allocation)?, count as u64, 4, arena.pointer(finite_flag)?];
                let descriptor = budget.upload(&mut arena, &data.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<_>>())?;
                finite_descriptors.push((descriptor, count));
            }
        }
        let common = CommonPrefix {
            allocations: arena.allocation_count(),
            dynamic: dynamic.len(),
            finite: finite_descriptors.len(),
            images: owned_images.len(),
            bytes: budget.used,
        };
        let preparation_timings = serde_json::json!({"admission_s":admission_s,"context_s":context_s,"coefficients_s":coefficients_s,"propagation_module_s":propagation_module_s,"fields_and_cpml_s":fields_and_cpml_s,"phase_tables":phase_timings,"descriptors_and_outputs_s":descriptors_started.elapsed().as_secs_f64(),"common_wall_s":prepared_at.elapsed().as_secs_f64(),"phase_worker_limit":phase_worker_limit,"pinned_upload_buffer_bytes":pinned_upload_bytes,"pinned_allocation_s":pinned_allocation_s,"pinned_release_s":pinned_release_s});
        let mut preparation_timings = preparation_timings;
        preparation_timings["context_reused"] = serde_json::json!(context_reused);
        preparation_timings["propagation_module_reused"] = serde_json::json!(context_reused);
        preparation_timings["retired_allocation_bytes"] = serde_json::json!(retired_bytes);
        preparation_timings["retirement_fence_verified"] = serde_json::json!(context_reused);
        preparation_timings["allocation_reuse_pool"] = serde_json::json!(arena.reuse_pool_snapshot());
        let mut result = Self {
            dispersion,
            sparse_observer,
            arena,
            layout: config.layout,
            packed,
            total_steps: config.pulse.len(),
            copper_states: nc * nk,
            graph: None,
            repeated: None,
            tail: None,
            field_stages,
            pointers,
            images: owned_images,
            budget,
            module,
            step_descriptor: step,
            snapshot_count: nc.max(pi.len()).max(zi.len()).max(1),
            ids,
            dynamic,
            steps: 0,
            solve_counter: 0,
            propagation_wall_s: 0.,
            propagation_gpu_s: 0.,
            finite_flag,
            finite_descriptors,
            rebind: Rebind {
                ca: coefficient_ids[4],
                cb: coefficient_ids[5],
                pec: coefficient_ids[7],
                phases: phase_ids,
                frequency_bits: config.frequencies.iter().map(|f| f.to_bits()).collect(),
                phase_v,
                structure: structure_bytes(&config),
                mode_structure: binding_bytes(&config, false),
                pulse: pulse_id,
                pulse_bits: config.pulse.iter().map(|v| v.to_bits()).collect(),
                coefficients: CoefficientBinding::new(c.ca, c.cb, c.pec),
            },
            common,
            loaded_modules,
            common_preparation_s: prepared_at.elapsed().as_secs_f64(),
            duration_sampling: None,
            setup_timings,
            device_binding,
            preparation_timings,
            field_source: ptx.to_owned(),
            setup_module,
            lumped: None,
            lumped_images: None,
        };
        if !config.lumped_elements.is_empty() {
            if let Err(error) = result.prepare_lumped(config.lumped_elements, lumped_e_pointer,
                at!(port_state), phase_pointers[1], config.dt, nf,
                matches!(config.port, Port::RankOne { .. })) {
                return match result.close() {
                    Ok(()) => Err(error),
                    Err(cleanup) => Err(ApiError::new(ErrorCode::CleanupFailed,
                        format!("lumped setup {error}; cleanup {cleanup}"))),
                };
            }
            result.common = CommonPrefix {
                allocations: result.arena.allocation_count(),
                dynamic: result.dynamic.len(),
                finite: result.finite_descriptors.len(),
                images: result.images.len(),
                bytes: result.budget.used,
            };
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_lumped(&mut self, elements: &[metaclaw_harp::lumped_scene::PreparedElement],
        e: u64, clock: u64, phase: u64, dt: f64, nf: usize, fuse_source: bool) -> Result<(), ApiError> {
        super::dispersive::validate_lumped_combination(
            self.dispersion.is_some(), !elements.is_empty())?;
        let mut words = vec![e];
        for bytes in super::lumped::encode(elements) {
            let id = self.upload(&bytes, None)?;
            words.push(self.arena.pointer(id)?);
        }
        let state_bytes = elements.len().checked_mul(16).ok_or_else(|| invalid("lumped state overflow"))?;
        let dft_bytes = elements.len().checked_mul(nf).and_then(|n| n.checked_mul(64))
            .ok_or_else(|| invalid("lumped DFT overflow"))?;
        let mut state_ids = Vec::with_capacity(2);
        for bytes in [state_bytes, elements.len() * 8] {
            let id = self.upload(&vec![0; bytes], Some(8))?;
            state_ids.push(id);
            words.push(self.arena.pointer(id)?);
        }
        let dft = self.upload(&vec![0; dft_bytes], Some(8))?;
        let sample = self.upload(&vec![0; 32 * elements.len()], Some(8))?;
        words.extend([self.arena.pointer(dft)?, clock, phase,
            elements.len() as u64, nf as u64, dt.to_bits(), self.arena.pointer(sample)?]);
        if words.len() * 8 != std::mem::size_of::<metaclaw_harp_device::lumped::View>() {
            return Err(invalid("lumped descriptor ABI"));
        }
        let bytes: Vec<_> = words.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let descriptor = self.upload(&bytes, None)?;
        // A sparse observer keeps the unfused element stage before it.
        if fuse_source && self.sparse_observer.is_none() {
            let mut port = self.parameter_image(self.field_stages.port_values)?.to_vec();
            port.extend_from_slice(&words);
            let port_image = self.upload_image(port)?;
            let observer_count = self.field_stages.observers.max(self.field_stages.surface).max(1) * nf;
            let observe = super::lumped::observe_image(
                self.arena.pointer(self.step_descriptor)?, observer_count, &words,
            );
            let observe_image = self.upload_image(observe)?;
            let base = super::lumped::observe_base(observer_count);
            self.lumped_images = Some((port_image, observe_image, base));
        }
        self.lumped = Some(super::lumped::Allocation { descriptor, dft,
            state: state_ids[0], old_voltage: state_ids[1], count: elements.len(), frequencies: nf });
        Ok(())
    }

    pub(super) fn append_lumped_stage(&self, stages: &mut Vec<Stage>) -> Result<(), ApiError> {
        if let Some(lumped) = &self.lumped {
            super::lumped::append_stage(stages, self.module, lumped, self.lumped_images)?;
        }
        Ok(())
    }

    fn lumped_runtime(&self) -> Result<metaclaw_harp::lumped_runtime::Runtime, ApiError> {
        let Some(v) = &self.lumped else { return Ok(Default::default()); };
        Ok(metaclaw_harp::lumped_runtime::Runtime {
            states: decode64(self.arena.read(v.state)?).as_chunks::<2>().0.iter().map(|s|
                metaclaw_harp::lumped::State { inductor_current_a: s[0], capacitor_voltage_v: s[1] }).collect(),
            old_voltage: decode64(self.arena.read(v.old_voltage)?),
            dft: decode_complex(self.arena.read(v.dft)?),
        })
    }

    pub(super) fn can_update_device(&self, prepared: &SceneDeviceForward) -> Result<bool, ApiError> {
        super::dispersive::validate_lumped_combination(
            self.dispersion.is_some(), !prepared.lumped_elements.is_empty())?;
        let config = device_config(prepared, &prepared.widths);
        validate_device_metadata(prepared, &config)?;
        Ok(self.device_binding.as_ref().is_some_and(|binding|
            device_structure(prepared, &config) == binding.structure))
    }

    pub(super) fn can_update_with_dispersion(
        &self,
        config: Config<'_>,
        dispersion: Option<&metaclaw_harp::dispersive_scene::PreparedDispersion>,
    ) -> Result<bool, ApiError> {
        super::dispersive::validate_lumped_combination(
            self.dispersion.is_some() || dispersion.is_some_and(|d| !d.indices.is_empty()),
            !config.lumped_elements.is_empty())?;
        Direct::validate_config(&config).map_err(|e| invalid(format!("Direct admission: {e:?}")))?;
        validate_gpu_metadata(&config)?;
        if let Some(d) = dispersion {
            super::dispersive::validate_support(d, &config.layout, config.coefficients.pec,
                config.coefficients.profiles, config.copper.is_some())?;
        }
        let expected = dispersion.filter(|d| !d.indices.is_empty()).map(super::dispersive::binding);
        Ok(self.dispersion.as_ref().map(|d| &d.binding) == expected.as_ref()
            && self.device_binding.is_none()
            && binding_bytes(&config, false) == self.rebind.mode_structure)
    }

    pub(super) fn update_device(&mut self, prepared: &SceneDeviceForward) -> Result<(), ApiError> {
        self.retarget_device(prepared, false)
    }

    pub(super) fn update_scene_device(&mut self, prepared: &SceneDeviceForward) -> Result<(), ApiError> {
        self.retarget_device(prepared, true)
    }

    fn retarget_device(
        &mut self, prepared: &SceneDeviceForward, allow_source_retarget: bool,
    ) -> Result<(), ApiError> {
        super::dispersive::validate_lumped_combination(
            self.dispersion.is_some(), !prepared.lumped_elements.is_empty())?;
        let widths: Vec<_> = prepared.physical.widths.iter().map(|&x| x as f32).collect();
        let config = device_config(prepared, &widths);
        validate_device_metadata(prepared, &config)?;
        let binding = self
            .device_binding
            .as_ref()
            .ok_or_else(|| invalid("host binding requires a fresh device setup"))?;
        if device_structure(prepared, &config) != binding.structure
            || !resident_source_matches(&self.rebind.pulse_bits, config.pulse, allow_source_retarget)
        {
            return Err(invalid(
                "resident device update requires identical structure; rebuild required",
            ));
        }
        let started = Instant::now();
        let mutable = device_mutable_bytes(prepared);
        let coefficients_reused = allow_source_retarget && mutable == binding.mutable;
        if !coefficients_reused {
            let setup = super::setup::rewrite_in_arena(
                &mut self.arena,
                prepared,
                binding.module,
                binding.coefficient_ids,
                self.budget.cap,
            )?;
            self.setup_timings = Some(setup.timings);
            self.device_binding.as_mut().unwrap().mutable = mutable;
        }
        self.rewrite_phases(&config)?;
        let pulse_reused = self.rewrite_pulse(&config)?;
        self.solve_counter = 0;
        self.reset()?;
        self.preparation_timings["resident_update"] = serde_json::json!({
            "wall_s": started.elapsed().as_secs_f64(),
            "coefficients_reused": coefficients_reused,
            "pulse_reused": pulse_reused,
            "context_reused": true, "module_reused": true,
            "graphs_reused": true, "allocations_reused": true
        });
        Ok(())
    }

    /// Rewrite loss coefficients, PEC states and DFT phase tables in place for
    /// a new candidate or material forward, then reset all dynamic state.
    /// Changing the source is reserved for the HTTP reuse path.
    pub(super) fn update(&mut self, config: Config<'_>) -> Result<(), ApiError> {
        self.update_with_dispersion(config, None)
    }

    pub(super) fn update_with_dispersion(
        &mut self,
        config: Config<'_>,
        dispersion: Option<&metaclaw_harp::dispersive_scene::PreparedDispersion>,
    ) -> Result<(), ApiError> {
        self.retarget_with_dispersion(config, dispersion, false)
    }

    pub(super) fn update_scene_with_dispersion(
        &mut self,
        config: Config<'_>,
        dispersion: Option<&metaclaw_harp::dispersive_scene::PreparedDispersion>,
    ) -> Result<(), ApiError> {
        self.retarget_with_dispersion(config, dispersion, true)
    }

    fn retarget_with_dispersion(
        &mut self,
        config: Config<'_>,
        dispersion: Option<&metaclaw_harp::dispersive_scene::PreparedDispersion>,
        allow_source_retarget: bool,
    ) -> Result<(), ApiError> {
        super::dispersive::validate_lumped_combination(
            self.dispersion.is_some() || dispersion.is_some_and(|d| !d.indices.is_empty()),
            !config.lumped_elements.is_empty())?;
        validate_gpu_metadata(&config)?;
        if let Some(d) = dispersion {
            Direct::validate_config(&config).map_err(|e| invalid(format!("Direct admission: {e:?}")))?;
            super::dispersive::validate_support(d, &config.layout, config.coefficients.pec,
                config.coefficients.profiles, config.copper.is_some())?;
        }
        let expected = dispersion.filter(|d| !d.indices.is_empty()).map(super::dispersive::binding);
        if self.dispersion.as_ref().map(|d| &d.binding) != expected.as_ref() {
            return Err(invalid("resident dispersive material changed; rebuild required"));
        }
        let same_structure = if allow_source_retarget {
            binding_bytes(&config, false) == self.rebind.mode_structure
                && resident_source_matches(&self.rebind.pulse_bits, config.pulse, true)
        } else {
            structure_bytes(&config) == self.rebind.structure
        };
        if self.setup_timings.is_some() || !same_structure {
            return Err(invalid(
                "resident update requires identical structure; rebuild required",
            ));
        }
        self.rewrite(config)
    }

    /// Mode switches replace the integer/half-step source at the same length;
    /// all other immutable inputs retain their exact structural binding.
    pub(super) fn can_rebind_mode(&self, config: Config<'_>) -> bool {
        self.dispersion.is_none() && self.sparse_observer.is_none() && self.setup_timings.is_none() && binding_bytes(&config, false) == self.rebind.mode_structure
    }

    pub(super) fn direct_stages(&self) -> Vec<Stage> {
        let mut stages = self.field_stages.direct();
        if let Some((descriptor, count)) = self.sparse_observer {
            *stages.last_mut().expect("Direct observation stage") = Stage {
                module: self.module, entry: "harp_rust_observe_sparse", descriptor, count,
            };
        }
        if let Some(d) = &self.dispersion {
            stages.insert(0, d.stage(self.module, "harp_dispersion_snapshot32"));
            stages.insert(3, d.stage(self.module, "harp_dispersion_correct32"));
            let observe = stages.len() - 1;
            stages.insert(observe, d.stage(self.module, "harp_dispersion_update32"));
        }
        stages
    }

    pub(super) fn update_mode(&mut self, config: Config<'_>) -> Result<(), ApiError> {
        super::dispersive::validate_lumped_combination(
            self.dispersion.is_some(), !config.lumped_elements.is_empty())?;
        if !self.can_rebind_mode(config) || self.graph.is_some() {
            return Err(invalid(
                "mode rebind requires retired graphs and identical structure",
            ));
        }
        self.rewrite(config)
    }

    fn rewrite(&mut self, config: Config<'_>) -> Result<(), ApiError> {
        super::dispersive::validate_lumped_combination(
            self.dispersion.is_some(), !config.lumped_elements.is_empty())?;
        // Same structural admission as construction.
        Direct::validate_config(&config)
            .map_err(|e| invalid(format!("Direct admission: {e:?}")))?;
        validate_gpu_metadata(&config)?;
        let started = Instant::now();
        let c = &config.coefficients;
        let reused = self.rebind.coefficients.reused(c.ca, c.cb, c.pec);
        if !reused[0] {
            self.arena.write(self.rebind.ca, &f32s(c.ca))?;
        }
        if !reused[1] {
            self.arena.write(self.rebind.cb, &f32s(c.cb))?;
        }
        if !reused[2] {
            self.arena.write(self.rebind.pec, c.pec)?;
        }
        self.rewrite_phases(&config)?;
        let pulse_reused = self.rewrite_pulse(&config)?;
        // Commit the host binding only after all required writes succeeded.
        // Any native write failure remains an error and the caller closes it.
        self.rebind.coefficients.replace(c.ca, c.cb, c.pec);
        self.rebind.structure = structure_bytes(&config);
        self.solve_counter = 0;
        self.reset()?;
        self.preparation_timings["resident_update"] = serde_json::json!({
            "wall_s": started.elapsed().as_secs_f64(),
            "coefficient_arrays_reused": reused,
            "coefficient_upload_bytes": (if reused[0] { 0 } else { c.ca.len() * 4 })
                + (if reused[1] { 0 } else { c.cb.len() * 4 })
                + (if reused[2] { 0 } else { c.pec.len() }),
            "pulse_reused": pulse_reused,
            "context_reused": true, "module_reused": true,
            "graphs_reused": self.graph.is_some(), "allocations_reused": true
        });
        Ok(())
    }

    fn rewrite_pulse(&mut self, config: &Config<'_>) -> Result<bool, ApiError> {
        let same = self.rebind.pulse_bits.iter().copied()
            .eq(config.pulse.iter().map(|v| v.to_bits()));
        if !same {
            self.arena.write(self.rebind.pulse, &f64s(config.pulse))?;
            self.rebind.pulse_bits.clear();
            self.rebind.pulse_bits.extend(config.pulse.iter().map(|v| v.to_bits()));
        }
        Ok(same)
    }

    fn rewrite_phases(&mut self, config: &Config<'_>) -> Result<(), ApiError> {
        let same = same_phase_frequencies(&self.rebind.frequency_bits, config.frequencies);
        self.preparation_timings["phase_tables_reused_on_last_update"] = serde_json::json!(same);
        if same {
            return Ok(());
        }
        for (k, magnetic) in [false, true].into_iter().enumerate() {
            self.arena
                .write(self.rebind.phases[k], &phase_bytes(config, magnetic)?)?;
        }
        if let Some(id) = self.rebind.phase_v {
            self.arena.write(id, &voltage_phase_bytes(config)?)?;
        }
        self.rebind.frequency_bits = config.frequencies.iter().map(|f| f.to_bits()).collect();
        Ok(())
    }

    /// Fence and retire dependent graphs before releasing local arrays. The
    /// context, loaded modules and common arrays remain owned by the request.
    pub(super) fn retire_stages(&mut self) -> Result<(), ApiError> {
        self.arena.release_transient(self.common.allocations)?;
        self.duration_sampling = None;
        self.graph = None;
        self.repeated = None;
        self.tail = None;
        self.dynamic.truncate(self.common.dynamic);
        self.finite_descriptors.truncate(self.common.finite);
        self.images.truncate(self.common.images);
        self.budget.used = self.common.bytes;
        self.steps = 0;
        Ok(())
    }

    /// Exact PTX text and native module remain bound to this request's arena.
    /// Newly loaded modules are common sunk preparation for mode selection.
    pub(super) fn load_module(&mut self, ptx: &str) -> Result<usize, ApiError> {
        if let Some((_, module)) = self.loaded_modules.iter().find(|(text, _)| text == ptx) {
            return Ok(*module);
        }
        let started = Instant::now();
        let module = self.arena.load_ptx(ptx)?;
        self.loaded_modules.push((ptx.to_owned(), module));
        self.common_preparation_s += started.elapsed().as_secs_f64();
        Ok(module)
    }

    pub(super) fn take_common_preparation_s(&mut self) -> f64 {
        std::mem::take(&mut self.common_preparation_s)
    }

    pub(super) fn setup_timings(&self) -> Option<&serde_json::Value> {
        self.setup_timings.as_ref()
    }

    pub(super) fn preparation_timings(&self) -> &serde_json::Value {
        &self.preparation_timings
    }

    pub(super) fn upload_image(&mut self, words: Vec<u64>) -> Result<usize, ApiError> {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
        let id = self.upload(&bytes, None)?;
        self.images.push((id, words));
        Ok(id)
    }

    pub(super) fn parameter_image(&self, id: usize) -> Result<&[u64], ApiError> {
        self.images
            .iter()
            .find(|(key, _)| *key == id)
            .map(|(_, words)| words.as_slice())
            .ok_or_else(|| invalid("missing by-value parameter image"))
    }

    /// Internal safe entry requires a constructor-validated typed stage list.
    pub(super) unsafe fn install_stages(&mut self, stages: &[Stage]) -> Result<(), ApiError> {
        if self.graph.is_some() || self.steps != 0 {
            return Err(invalid("graph already installed"));
        }
        // SAFETY: Only reviewed sibling constructors call this internal method.
        self.graph = Some(unsafe { stages::capture(&mut self.arena, stages, &self.images)? });
        Ok(())
    }

    /// Single-step, `GRAPH_STEPS` batch, and exact total-clock tail graphs on
    /// the same stream. Every capture preserves complete ordered steps.
    ///
    /// # Safety
    /// As [`Self::install_stages`].
    pub(super) unsafe fn install_direct_stages(
        &mut self,
        stages: &[Stage],
    ) -> Result<(), ApiError> {
        let captured = Instant::now();
        // SAFETY: Forwarded contract. Repeating an ordered step list keeps every
        // write ordered, and each step reads the resident clock its
        // predecessor advanced; images and allocations are unchanged.
        unsafe {
            self.install_stages(stages)?;
            let repeated: Vec<Stage> = (0..GRAPH_STEPS)
                .flat_map(|_| stages.iter().cloned())
                .collect();
            self.repeated = Some(stages::capture(&mut self.arena, &repeated, &self.images)?);
            let tail_steps = self.total_steps % GRAPH_STEPS;
            if tail_steps > 1 {
                let tail: Vec<Stage> = (0..tail_steps)
                    .flat_map(|_| stages.iter().cloned())
                    .collect();
                let graph = stages::capture(&mut self.arena, &tail, &self.images)?;
                self.tail = Some((tail_steps, graph));
            }
        }
        self.preparation_timings["graph_capture_s"] =
            serde_json::json!(captured.elapsed().as_secs_f64());
        Ok(())
    }
    /// Capture a split Direct graph using the same parameter images.
    pub(super) fn capture_stages(&mut self, list: &[Stage]) -> Result<usize, ApiError> {
        // SAFETY: The slab owner binds existing Direct stages and validated
        // transport descriptors, with disjoint outputs on the owned stream.
        unsafe { stages::capture(&mut self.arena, list, &self.images) }
    }
    pub(super) fn upload(
        &mut self,
        bytes: &[u8],
        dynamic_width: Option<usize>,
    ) -> Result<usize, ApiError> {
        if self.graph.is_some() {
            return Err(invalid(
                "resident allocations frozen after graph installation",
            ));
        }
        if dynamic_width.is_some_and(|width| {
            ![0, 4, 8].contains(&width) || (width != 0 && !bytes.len().is_multiple_of(width))
        }) {
            return Err(invalid("dynamic element width"));
        }
        let id = self.budget.upload(&mut self.arena, bytes)?;
        if let Some(width) = dynamic_width {
            self.dynamic.push(id);
            if width != 0 && !bytes.is_empty() {
                let count = bytes.len() / width;
                let words = [
                    self.arena.pointer(id)?,
                    count as u64,
                    width as u64,
                    self.arena.pointer(self.finite_flag)?,
                ];
                let descriptor = self.budget.upload(
                    &mut self.arena,
                    &words
                        .iter()
                        .flat_map(|v| v.to_ne_bytes())
                        .collect::<Vec<_>>(),
                )?;
                self.finite_descriptors.push((descriptor, count));
            }
        }
        Ok(id)
    }
    pub(super) fn allocated_bytes(&self) -> usize {
        self.arena.reuse_pool_snapshot().map_or(self.budget.used, |v| v.capacity_bytes)
    }

    pub(super) fn limit_retained_allocation(&mut self, cap: usize) -> Result<(), ApiError> {
        if self.arena.reuse_pool_snapshot().is_some() {
            self.arena.configure_reuse_pool(cap)?;
            self.preparation_timings["allocation_reuse_pool"] =
                serde_json::json!(self.arena.reuse_pool_snapshot());
        } else if self.budget.used > cap {
            return Err(invalid("live resident capacity exceeds device cap"));
        }
        self.budget.cap = Some(cap);
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), ApiError> {
        self.arena.synchronize()?;
        for id in &self.dynamic {
            self.arena.zero(*id)?;
        }
        self.arena.synchronize()?;
        self.steps = 0;
        self.propagation_wall_s = 0.;
        self.propagation_gpu_s = 0.;
        Ok(())
    }

    /// Full E/H, CPML, copper and accumulator finite check without copying full
    /// volumes to the host. Validation is separate from propagation timing.
    pub fn verify_finite(&self) -> Result<(), ApiError> {
        self.arena.synchronize()?;
        self.arena.zero(self.finite_flag)?;
        for (descriptor, count) in &self.finite_descriptors {
            // SAFETY: Descriptor extents and widths were bound to owned
            // allocations at construction; only the atomic flag is written.
            unsafe {
                self.arena.launch_descriptor(
                    self.module,
                    "harp_rust_finite",
                    *descriptor,
                    *count,
                )?;
            }
        }
        let flag = self.arena.read(self.finite_flag)?;
        if flag != [0; 4] {
            return Err(invalid("nonfinite native dynamic state"));
        }
        Ok(())
    }

    pub fn initialize_fields(
        &mut self,
        e: &[f32],
        h: &[f32],
        he: &[f32],
        hh: &[f32],
        copper: &[f64],
    ) -> Result<(), ApiError> {
        if self.steps != 0 {
            return Err(invalid("cannot initialize advanced evaluator"));
        }
        if e.len() != self.layout.count(true)
            || h.len() != self.layout.count(false)
            || he.len() != 2 * e.len()
            || hh.len() != 2 * h.len()
            || copper.len() != self.copper_states
            || [e, h, he, hh]
                .iter()
                .any(|a| a.iter().any(|x| !x.is_finite()))
            || copper.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("initial state shape or finite-value admission"));
        }
        let pack = |values: &[f32], electric: bool| -> Result<Vec<f32>, ApiError> {
            match &self.packed {
                Some(p) => p
                    .pack(&self.layout, values, electric)
                    .map_err(|e| invalid(format!("state CPML {e:?}"))),
                None => Ok(values.to_vec()),
            }
        };
        let he = pack(he, true)?;
        let hh = pack(hh, false)?;
        for (out, data) in [
            (0, f32s(e)),
            (1, f32s(h)),
            (2, f32s(&he)),
            (3, f32s(&hh)),
            (4, f64s(copper)),
        ] {
            self.arena.write(self.ids[out], &data)?;
        }
        if let Some(lumped) = &self.lumped {
            // SAFETY: Initialization writes only the admitted element state.
            unsafe { self.arena.launch_descriptor(self.module,
                "harp_lumped_initialize_f32", lumped.descriptor, lumped.count)?; }
            self.arena.synchronize()?;
        }
        Ok(())
    }

    pub fn advance(&mut self, count: usize) -> Result<(), ApiError> {
        if count == 0
            || self
                .steps
                .checked_add(count)
                .is_none_or(|n| n > self.total_steps)
        {
            return Err(invalid("step range"));
        }
        self.arena.begin_timing()?;
        let start = Instant::now();
        let single = self.graph.ok_or_else(|| invalid("graph not installed"))?;
        let mut remaining = count;
        if let Some(batch) = self.repeated {
            for _ in 0..count / GRAPH_STEPS {
                self.arena.replay(batch)?;
            }
            remaining = count % GRAPH_STEPS;
        }
        if let Some((tail_steps, graph)) = self.tail
            && remaining == tail_steps
        {
            self.arena.replay(graph)?;
            remaining = 0;
        }
        for _ in 0..remaining {
            self.arena.replay(single)?;
        }
        self.propagation_gpu_s += self.arena.finish_timing()?;
        self.propagation_wall_s += start.elapsed().as_secs_f64();
        if self.steps == 0 {
            self.solve_counter += 1;
        }
        self.steps += count;
        Ok(())
    }

    /// Synchronized port spectra and whole-grid E/H energies for one completed
    /// automatic-duration target. No full field/history or observer readback.
    /// Sampling allocations are created only on the first opted-in observation.
    pub fn duration_readback(&mut self) -> Result<Readback, ApiError> {
        use metaclaw_harp_device::energy::LANES;
        let buffers = match self.duration_sampling {
            Some(buffers) => buffers,
            None => {
                // These allocations are never referenced by a propagation
                // graph. Creating the sampling-only suffix after capture does
                // not relax `upload`'s freeze on graph-owned dynamic arrays.
                self.arena.synchronize()?;
                let pole_count = self.dispersion.as_ref().map_or(0, |d| d.energy_weights.len());
                let lanes = if pole_count > 0 { 3 } else { 2 };
                self.budget.next(lanes * LANES * 8 + lanes * 32 + pole_count * 8)?;
                let partials = self
                    .budget
                    .upload(&mut self.arena, &vec![0; lanes * LANES * 8])?;
                let mut descriptors = [0; 2];
                for (field, descriptor) in descriptors.iter_mut().enumerate() {
                    let count = self.layout.count(field == 0);
                    if self.arena.bytes(self.ids[field])? != count * 4 {
                        return Err(invalid("automatic-duration field extent"));
                    }
                    let words = [
                        self.arena.pointer(self.ids[field])?,
                        count as u64,
                        4,
                        self.arena.pointer(partials)? + (field * LANES * 8) as u64,
                    ];
                    *descriptor = self.budget.upload(
                        &mut self.arena,
                        &words
                            .iter()
                            .flat_map(|word| word.to_ne_bytes())
                            .collect::<Vec<_>>(),
                    )?;
                }
                let pole_descriptor = if let Some(d) = &self.dispersion {
                    let weights = self.budget.upload(&mut self.arena, &f64s(&d.energy_weights))?;
                    let words = [self.arena.pointer(d.state)?, self.arena.pointer(weights)?,
                        pole_count as u64, self.arena.pointer(partials)? + (2 * LANES * 8) as u64];
                    Some(self.budget.upload(&mut self.arena, &words.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>())?)
                } else { None };
                let buffers = DurationSampling {
                    partials,
                    descriptors,
                    pole_descriptor,
                };
                self.duration_sampling = Some(buffers);
                buffers
            }
        };
        for descriptor in buffers.descriptors {
            // SAFETY: Each descriptor binds the exact admitted f32 E/H
            // allocation and 256 distinct f64 partial slots. The two launches
            // read fields only and write disjoint halves of sampling scratch.
            unsafe {
                self.arena
                    .launch_descriptor(self.module, "harp_rust_energy", descriptor, LANES)?;
            }
        }
        if let Some(descriptor) = buffers.pole_descriptor {
            // SAFETY: The descriptor binds resident FP32 pole state, immutable
            // FP64 storage weights, and the third distinct 256-lane slice.
            unsafe { self.arena.launch_descriptor(self.module, "harp_rust_pole_energy", descriptor, LANES)?; }
        }
        let partials = decode64(self.arena.read(buffers.partials)?);
        let port = decode64(self.arena.read(self.ids[5])?);
        let lanes = if buffers.pole_descriptor.is_some() { 3 } else { 2 };
        if partials.len() != lanes * LANES || port.len() != 5 || port[4] != self.steps as f64 {
            return Err(invalid(
                "automatic-duration native step counter or energy shape",
            ));
        }
        let dft = decode_complex(self.arena.read(self.ids[6])?);
        if dft.is_empty() || !dft.len().is_multiple_of(3) {
            return Err(invalid("automatic-duration port DFT shape"));
        }
        Ok(Readback::from_parts(
            self.steps,
            &dft,
            0.5 * (partials[..LANES].iter().sum::<f64>() + partials[2 * LANES..].iter().sum::<f64>()),
            0.5 * partials[LANES..2 * LANES].iter().sum::<f64>(),
        ))
    }

    pub fn outputs(&self) -> Result<Outputs, ApiError> {
        // SAFETY: Same validated snapshot descriptor as the graph; gather only
        // required endpoints, without transferring full-volume E/H arrays.
        unsafe {
            self.arena.launch_descriptor(
                self.module,
                "harp_rust_snapshot",
                self.step_descriptor,
                self.snapshot_count,
            )?;
        }
        let port: Vec<_> = decode64(self.arena.read(self.ids[5])?);
        let history = decode64(self.arena.read(self.ids[7])?)
            .as_chunks::<3>()
            .0
            .iter()
            .map(|x| [x[0], x[1], x[2]])
            .collect();
        let samples = self
            .arena
            .read(self.ids[9])?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|x| u64::from_ne_bytes(*x))
            .collect();
        Ok(Outputs {
            port: port.try_into().map_err(|_| invalid("port shape"))?,
            port_dft: decode_complex(self.arena.read(self.ids[6])?),
            history,
            observer_dft: decode_complex(self.arena.read(self.ids[8])?),
            observer_samples: samples,
            surface_dft: decode_complex(self.arena.read(self.ids[10])?),
            lumped_dft: match &self.lumped {
                Some(v) => decode_complex(self.arena.read(v.dft)?),
                None => Vec::new(),
            },
            copper_state: decode64(self.arena.read(self.ids[4])?),
            copper_electric_endpoint: decode64(self.arena.read(self.ids[11])?),
            port_electric_endpoint: decode64(self.arena.read(self.ids[12])?),
            zero_electric_endpoint: decode64(self.arena.read(self.ids[13])?),
            completed_steps: self.steps,
            solve_counter: self.solve_counter,
            propagation_wall_s: self.propagation_wall_s,
            propagation_gpu_s: self.propagation_gpu_s,
        })
    }

    pub fn diagnostic_state(&self) -> Result<State, ApiError> {
        let o = self.outputs()?;
        Ok(State {
            e: decode32(self.arena.read(self.ids[0])?),
            h: decode32(self.arena.read(self.ids[1])?),
            he: decode32(self.arena.read(self.ids[2])?),
            hh: decode32(self.arena.read(self.ids[3])?),
            copper: o.copper_state,
            port: o.port,
            port_dft: o.port_dft,
            history: o.history,
            observer_dft: o.observer_dft,
            observer_samples: o.observer_samples,
            surface_dft: o.surface_dft,
            completed_steps: o.completed_steps,
            lumped: self.lumped_runtime()?,
        })
    }

    pub fn close(self) -> Result<(), ApiError> {
        self.arena.close()
    }
}

#[derive(Clone, Copy)]
pub(super) struct CommonPointers {
    pub pulse: u64,
    pub port: u64,
    pub port_dft: u64,
    pub history: u64,
    pub phase_e: u64,
    pub phase_h: u64,
    pub offsets: u64,
    pub indices: u64,
    pub coefficients: u64,
    pub magnetic: u64,
    pub observer_dft: u64,
    pub samples: u64,
    pub surface_indices: u64,
    pub surface_magnetic: u64,
    pub surface_scales: u64,
    pub surface_dft: u64,
}
impl CommonPointers {
    fn from_step_words(words: &[u64]) -> Result<Self, ApiError> {
        use metaclaw_harp_device::StepDeviceView;
        if std::mem::size_of_val(words) != std::mem::size_of::<StepDeviceView>() {
            return Err(invalid("step descriptor ABI"));
        }
        macro_rules! at {
            ($field:ident) => {
                words[std::mem::offset_of!(StepDeviceView, $field) / 8]
            };
        }
        Ok(Self {
            pulse: at!(pulse),
            port: at!(port_state),
            port_dft: at!(port_dft),
            history: at!(history),
            phase_e: at!(phase_e),
            phase_h: at!(phase_h),
            offsets: at!(observer_offsets),
            indices: at!(observer_indices),
            coefficients: at!(observer_coefficients),
            magnetic: at!(observer_magnetic),
            observer_dft: at!(observer_dft),
            samples: at!(observer_samples),
            surface_indices: at!(surface_indices),
            surface_magnetic: at!(surface_magnetic),
            surface_scales: at!(surface_scales),
            surface_dft: at!(surface_dft),
        })
    }
}

pub(super) struct AllocationBudget {
    used: usize,
    cap: Option<usize>,
}
impl AllocationBudget {
    fn new(cap: Option<usize>) -> Self {
        Self { used: 0, cap }
    }
    fn next(&self, bytes: usize) -> Result<usize, ApiError> {
        let next = self
            .used
            .checked_add(bytes.max(1))
            .ok_or_else(|| invalid("allocation byte overflow"))?;
        if self.cap.is_some_and(|cap| next > cap) {
            return Err(invalid("explicit device allocation cap"));
        }
        Ok(next)
    }
    pub(super) fn upload(&mut self, arena: &mut KernelArena, bytes: &[u8]) -> Result<usize, ApiError> {
        let next = self.next(bytes.len())?;
        let id = arena.upload(bytes)?;
        self.used = next;
        Ok(id)
    }
    pub(super) fn zeroed(&mut self, arena: &mut KernelArena, bytes: usize) -> Result<usize, ApiError> {
        let next = self.next(bytes)?;
        let id = arena.allocate_zeroed(bytes)?;
        self.used = next;
        Ok(id)
    }
}
#[cfg(test)]
mod shared_tests {
    use super::*;

    #[test]
    fn sparse_observer_maps_exact_bins_and_binds_their_positions() {
        let prepared = device_fixture();
        let rf = [1e9, 2e9, 3e9];
        let subset = [1e9, 3e9];
        let mut config = device_config(&prepared, &prepared.widths);
        config.frequencies = &rf;
        config.observer = Some(Observer { offsets: &[0, 1], indices: &[0],
            coefficients: &[1.], magnetic: &[false], frequencies: &subset });
        assert_eq!(sparse_observer_map(&config).unwrap(), Some(vec![0, 2]));
        assert_eq!(validate_gpu_metadata(&config).unwrap(), Some(vec![0, 2]));
        let first = structure_bytes(&config);
        config.observer.as_mut().unwrap().frequencies = &[2e9, 3e9];
        assert_ne!(first, structure_bytes(&config));
        for bad in [&[1e9, 1e9][..], &[3e9, 1e9][..], &[1.5e9][..], &[][..]] {
            config.observer.as_mut().unwrap().frequencies = bad;
            assert!(sparse_observer_map(&config).is_err());
        }
        config.observer.as_mut().unwrap().frequencies = &rf;
        assert_eq!(sparse_observer_map(&config).unwrap(), None);
        // The old equal-roster route retains its pre-existing low-level
        // contract, even when the caller did not use the scene's sorted schema.
        config.frequencies = &[3e9, 1e9];
        config.observer.as_mut().unwrap().frequencies = &[3e9, 1e9];
        assert_eq!(sparse_observer_map(&config).unwrap(), None);
    }

    fn device_fixture() -> SceneDeviceForward {
        use metaclaw_harp::{
            compiled::GaussianSource,
            physical::{Material, PhysicalAssemblyPlan, Solid},
        };
        let axes = core::array::from_fn(|_| (0..=4).map(|n| n as f64 * 0.001).collect());
        let physical = PhysicalAssemblyPlan::new(
            axes,
            &[Material {
                id: "test".into(),
                epsilon_r: [2.2; 3],
                mu_r: [1.; 3],
                sigma_s_m: 0.01,
            }],
            &[Solid {
                id: "test".into(),
                material: 0,
                bounds: [0.001, 0.003, 0.001, 0.003, 0.001, 0.003],
            }],
            &[],
            false,
        )
        .unwrap();
        let profiles = (0..physical.layout.profile_rows())
            .flat_map(|_| [1., 0., 0.])
            .collect();
        SceneDeviceForward {
            magnetic_wall_indices: vec![],
            resistance: 50.,
            widths: physical.widths.iter().map(|&v| v as f32).collect(),
            physical,
            pec_indices: vec![2],
            indices: vec![1],
            g: vec![1.],
            g_geometry: vec![1.],
            source: GaussianSource {
                amplitude: 1.,
                phase: 0.,
                frequency_hz: 1e9,
                width_hz: 1e8,
            },
            profiles,
            pulse: vec![0., 1., 0.],
            frequencies: vec![1e9],
            dt: 1e-13,
            forward_index: 0,
            material_conductivities: serde_json::json!({"test":0.01}),
            thin_edges: None,
            correction: None,
            distributed: None,
            observer: None,
            observer_frequencies: vec![],
            radiation: None,
            copper_loss_samples: vec![],
            dielectric_loss_samples: vec![],
            dielectric_material_rates: None,
            lumped_elements: vec![],
        }
    }

    #[test]
    fn compact_reuse_separates_pulse_loss_and_immutable_inputs() {
        let mut prepared = device_fixture();
        let structure = device_structure(&prepared, &device_config(&prepared, &prepared.widths));
        let mutable = device_mutable_bytes(&prepared);
        let original_pulse: Vec<_> = prepared.pulse.iter().map(|v| v.to_bits()).collect();
        assert!(resident_source_matches(&original_pulse, &prepared.pulse, false));
        prepared.pulse[1] = 0.25;
        assert!(!resident_source_matches(&original_pulse, &prepared.pulse, false));
        assert!(resident_source_matches(&original_pulse, &prepared.pulse, true));
        assert!(!resident_source_matches(&original_pulse, &prepared.pulse[..2], true));
        assert_eq!(structure, device_structure(&prepared, &device_config(&prepared, &prepared.widths)));
        assert_eq!(mutable, device_mutable_bytes(&prepared));
        prepared.physical.electric_scalars[1] = 0.02;
        assert_eq!(structure, device_structure(&prepared, &device_config(&prepared, &prepared.widths)));
        assert_ne!(mutable, device_mutable_bytes(&prepared));
        let changed_loss = device_mutable_bytes(&prepared);
        prepared.pec_indices.push(3);
        assert_ne!(changed_loss, device_mutable_bytes(&prepared));
        prepared.physical.electric_scalars[0] = 2.4;
        assert_ne!(structure, device_structure(&prepared, &device_config(&prepared, &prepared.widths)));
        let new_structure = device_structure(&prepared, &device_config(&prepared, &prepared.widths));
        prepared.magnetic_wall_indices.push(0);
        assert_ne!(new_structure, device_structure(&prepared, &device_config(&prepared, &prepared.widths)));
    }

    #[test]
    fn resident_updates_keep_constructor_gpu_metadata_refusals() {
        let prepared = device_fixture();
        let mut config = device_config(&prepared, &prepared.widths);
        assert!(validate_gpu_metadata(&config).is_ok());
        let u = [1.];
        config.port = Port::Uniform {
            indices: &prepared.indices, u: &u, metric: 1., zero_indices: &[],
            reduction: metaclaw_harp::direct::ModalReduction::Sequential,
        };
        assert!(validate_gpu_metadata(&config).is_err());
        config.port = Port::Uniform {
            indices: &prepared.indices, u: &u, metric: 1., zero_indices: &[],
            reduction: metaclaw_harp::direct::ModalReduction::Cuda256,
        };
        assert!(validate_gpu_metadata(&config).is_ok());
        let other_frequency = [1.1e9];
        config.observer = Some(Observer {
            offsets: &[0], indices: &[], coefficients: &[], magnetic: &[],
            frequencies: &other_frequency,
        });
        assert!(validate_gpu_metadata(&config).is_err());
    }

    #[test]
    fn compact_metadata_rejects_duplicate_sources_and_invalid_frequency_rosters() {
        let mut prepared = device_fixture();
        assert!(
            validate_device_metadata(&prepared, &device_config(&prepared, &prepared.widths))
                .is_ok()
        );
        prepared.indices.push(1);
        prepared.g.push(1.);
        prepared.g_geometry.push(1.);
        assert!(
            validate_device_metadata(&prepared, &device_config(&prepared, &prepared.widths))
                .is_err()
        );
        let mut prepared = device_fixture();
        for frequencies in [vec![2e9, 1e9], vec![1e9, 1e9], vec![f64::NAN], vec![]] {
            prepared.frequencies = frequencies;
            assert!(
                validate_device_metadata(&prepared, &device_config(&prepared, &prepared.widths))
                    .is_err()
            );
        }
    }

    #[test]
    fn compact_lumped_metadata_refuses_stale_response_and_unsafe_support() {
        use metaclaw_harp::{lumped::{Coefficients,Topology},lumped_scene::PreparedElement};
        let mut prepared = device_fixture();
        let index = 3;
        let metric = prepared.physical.electric_at(index).unwrap();
        let cb = f64::from((prepared.dt/(1.+prepared.dt*metric.loss/2.)) as f32);
        let c = Coefficients::new(Topology::Series,Some(50.),None,None,prepared.dt).unwrap();
        prepared.lumped_elements.push(PreparedElement::from_pattern(
            "load",vec![index],vec![1.],c,&[cb]).unwrap());
        assert!(validate_device_metadata(&prepared,&device_config(&prepared,&prepared.widths)).is_ok());
        let baseline = prepared.lumped_elements.clone();
        prepared.lumped_elements[0].response[0]*=2.;
        assert!(validate_device_metadata(&prepared,&device_config(&prepared,&prepared.widths)).is_err());
        for unsafe_index in [1,2,prepared.physical.layout.count(true)] {
            prepared.lumped_elements=baseline.clone();
            prepared.lumped_elements[0].indices[0]=unsafe_index;
            assert!(validate_device_metadata(&prepared,&device_config(&prepared,&prepared.widths)).is_err());
        }
        prepared.lumped_elements=baseline.clone();
        prepared.lumped_elements.push(baseline[0].clone());
        assert!(validate_device_metadata(&prepared,&device_config(&prepared,&prepared.widths)).is_err());
        prepared.lumped_elements=baseline;
        let (component,node)=prepared.physical.layout.decode(index,true);
        let row=prepared.physical.layout.profile_row(component,node[component],false);
        prepared.profiles[3*row]=2.;
        assert!(validate_device_metadata(&prepared,&device_config(&prepared,&prepared.widths)).is_err());
    }

    #[test]
    fn compact_metadata_admits_only_in_bounds_nonpec_unique_actual_port_support() {
        let prepared = device_fixture();
        let mut config = device_config(&prepared, &prepared.widths);
        let rate = [1.];
        let drive = [0.5];
        let voltage = [0.25];
        let h = [0];
        let weight = [1.];
        fn port<'a>(
            indices: &'a [usize],
            rate: &'a [f64],
            drive: &'a [f64],
            voltage: &'a [f64],
            loop_indices: &'a [usize],
            loop_weights: &'a [f64],
        ) -> Port<'a> {
            Port::Distributed {
                indices,
                rate,
                drive,
                voltage,
                loop_indices,
                loop_weights,
            }
        }
        config.port = port(&prepared.indices, &rate, &drive, &voltage, &h, &weight);
        assert!(validate_device_metadata(&prepared, &config).is_ok());
        let ne = prepared.physical.layout.count(true);
        for source in [vec![ne], vec![2], vec![1, 1]] {
            let mut invalid = config;
            invalid.port = port(&source, &rate, &drive, &voltage, &h, &weight);
            assert!(validate_device_metadata(&prepared, &invalid).is_err());
        }
        let invalid_h = [prepared.physical.layout.count(false)];
        config.port = port(
            &prepared.indices,
            &rate,
            &drive,
            &voltage,
            &invalid_h,
            &weight,
        );
        assert!(validate_device_metadata(&prepared, &config).is_err());
        let negative_rate = [-1.];
        config.port = port(
            &prepared.indices,
            &negative_rate,
            &drive,
            &voltage,
            &h,
            &weight,
        );
        assert!(validate_device_metadata(&prepared, &config).is_err());
        config.port = port(&prepared.indices, &rate, &drive, &[], &h, &weight);
        assert!(validate_device_metadata(&prepared, &config).is_err());
    }

    #[test]
    fn compact_metadata_rejects_malformed_observer_and_surface_support() {
        let prepared = device_fixture();
        let mut config = device_config(&prepared, &prepared.widths);
        let outside = [prepared.physical.layout.count(true)];
        let coefficients = [1.];
        let magnetic = [false];
        let offsets = [0, 1];
        config.observer = Some(Observer {
            offsets: &offsets,
            indices: &prepared.indices,
            coefficients: &coefficients,
            magnetic: &magnetic,
            frequencies: &prepared.frequencies,
        });
        assert!(validate_device_metadata(&prepared, &config).is_ok());
        config.observer.as_mut().unwrap().indices = &outside;
        assert!(validate_device_metadata(&prepared, &config).is_err());
        let malformed_offsets = [0, 2];
        config.observer.as_mut().unwrap().offsets = &malformed_offsets;
        assert!(validate_device_metadata(&prepared, &config).is_err());
        config.observer = None;
        config.surface = Some(metaclaw_harp::direct::SurfaceMonitor {
            indices: &outside,
            magnetic: &magnetic,
            scales: &coefficients,
        });
        assert!(validate_device_metadata(&prepared, &config).is_err());
        config.surface.as_mut().unwrap().indices = &prepared.indices;
        assert!(validate_device_metadata(&prepared, &config).is_ok());
        config.surface.as_mut().unwrap().magnetic = &[];
        assert!(validate_device_metadata(&prepared, &config).is_err());
    }

    #[test]
    fn compact_binding_allows_loss_and_frequency_updates_but_refuses_metric_changes() {
        let mut prepared = device_fixture();
        let before = device_structure(&prepared, &device_config(&prepared, &prepared.widths));
        prepared.frequencies[0] = 2e9;
        for pair in prepared.physical.electric_scalars.as_chunks_mut::<2>().0 {
            pair[1] = 0.03;
        }
        assert_eq!(
            before,
            device_structure(&prepared, &device_config(&prepared, &prepared.widths))
        );
        prepared.physical.electric_scalars[0] = 2.4;
        assert_ne!(
            before,
            device_structure(&prepared, &device_config(&prepared, &prepared.widths))
        );
    }

    #[test]
    fn threaded_phase_tables_match_scalar_reference_bytes_with_uneven_row_chunks() {
        let mut prepared = device_fixture();
        prepared.pulse = vec![0.; 2049];
        prepared.frequencies = (0..67)
            .map(|n| 1.123456789e9 + n as f64 * 12_345.678_9)
            .collect();
        let config = device_config(&prepared, &prepared.widths);
        for (kind, magnetic) in [(PhaseKind::Electric, false), (PhaseKind::Magnetic, true)] {
            let reference: Vec<_> = (0..config.pulse.len())
                .flat_map(|step| {
                    config
                        .frequencies
                        .iter()
                        .map(move |&f| observe::phase(f, step, config.dt, magnetic))
                })
                .collect();
            let expected = complex_bytes(&reference);
            assert_eq!(phase_table_bytes(&config, kind, 1).unwrap(), expected);
            assert_eq!(phase_table_bytes(&config, kind, 4).unwrap(), expected);
        }
        assert_eq!(
            phase_table_bytes(&config, PhaseKind::DistributedVoltage, 1).unwrap(),
            phase_table_bytes(&config, PhaseKind::DistributedVoltage, 4).unwrap()
        );
    }

    #[test]
    fn resident_phase_frequency_binding_compares_every_bit_and_length() {
        let frequencies = [1.123456789e9, 2.5e9];
        let bits: Vec<_> = frequencies.iter().map(|f: &f64| f.to_bits()).collect();
        assert!(same_phase_frequencies(&bits, &frequencies));
        assert!(!same_phase_frequencies(
            &bits,
            &[frequencies[0].next_up(), frequencies[1]]
        ));
        assert!(!same_phase_frequencies(&bits, &frequencies[..1]));
        assert!(!same_phase_frequencies(&[0f64.to_bits()], &[-0f64]));
    }

    #[test]
    fn bounded_phase_chunks_preserve_global_clocks_and_reuse_every_output_byte() {
        let mut prepared = device_fixture();
        prepared.pulse = vec![0.; 3057];
        prepared.frequencies = (0..131)
            .map(|n| 1.123456789e9 + n as f64 * 1_234_567.125)
            .collect();
        let config = device_config(&prepared, &prepared.widths);
        let row_bytes = config.frequencies.len() * 16;
        let mut actual = vec![0xa5; config.pulse.len() * row_bytes];
        for kind in [
            PhaseKind::Electric,
            PhaseKind::Magnetic,
            PhaseKind::DistributedVoltage,
        ] {
            let expected = phase_table_bytes(&config, kind, 1).unwrap();
            for first in (0..config.pulse.len()).step_by(1101) {
                let count = 1101.min(config.pulse.len() - first);
                fill_phase_chunk_bytes(
                    &config,
                    kind,
                    4,
                    first,
                    &mut actual[first * row_bytes..(first + count) * row_bytes],
                )
                .unwrap();
            }
            assert_eq!(actual, expected);
        }
        assert!(
            fill_phase_chunk_bytes(
                &config,
                PhaseKind::Electric,
                4,
                usize::MAX,
                &mut actual[..row_bytes]
            )
            .is_err()
        );
        assert!(
            fill_phase_chunk_bytes(
                &config,
                PhaseKind::Electric,
                4,
                0,
                &mut actual[..row_bytes - 1]
            )
            .is_err()
        );
    }

    #[test]
    fn mode_rebind_changes_source_samples_without_relaxing_storage_shape() {
        let pulse = [0., 0.25, -0.5];
        let source = [0.125, 0.5, -0.25];
        let config = Config {
            layout: metaclaw_harp::Layout::new([2, 3, 4]).unwrap(),
            coefficients: metaclaw_harp::YeeCoefficients {
                widths: &[],
                sh: &[],
                ie: &[],
                ca: &[],
                cb: &[],
                profiles: &[],
                pec: &[],
            },
            dt: 1e-12,
            pulse: &pulse,
            frequencies: &[1e9],
            resistance: 50.,
            port: Port::RankOne {
                indices: &[],
                g: &[],
            },
            copper: None,
            observer: None,
            surface: None,
            packed_cpml: true,
            lumped_elements: &[],
        };
        let mut changed = config;
        changed.pulse = &source;
        assert_ne!(structure_bytes(&config), structure_bytes(&changed));
        assert_eq!(
            binding_bytes(&config, false),
            binding_bytes(&changed, false)
        );
        changed.pulse = &source[..2];
        assert_ne!(
            binding_bytes(&config, false),
            binding_bytes(&changed, false)
        );
        changed = config;
        changed.dt *= 2.;
        assert_ne!(
            binding_bytes(&config, false),
            binding_bytes(&changed, false)
        );
        changed = config;
        changed.packed_cpml = false;
        assert_ne!(
            binding_bytes(&config, false),
            binding_bytes(&changed, false)
        );
    }
    #[test]
    fn allocation_limits_refuse_before_allocator_and_count_empty_sentinel() {
        let mut b = AllocationBudget::new(Some(8));
        assert_eq!(b.next(0).unwrap(), 1);
        b.used = 4;
        assert_eq!(b.next(4).unwrap(), 8);
        assert!(b.next(5).is_err());
        assert_eq!(b.used, 4);
        b.used = usize::MAX;
        assert!(b.next(0).is_err());
    }
    #[test]
    fn common_pointer_roles_follow_exact_device_descriptor_layout() {
        let words: Vec<u64> = (0..49).collect();
        let p = CommonPointers::from_step_words(&words).unwrap();
        assert_eq!(
            [p.pulse, p.port, p.port_dft, p.history, p.phase_e, p.phase_h],
            [17, 16, 18, 19, 28, 29]
        );
        assert_eq!(
            [
                p.offsets,
                p.indices,
                p.coefficients,
                p.magnetic,
                p.observer_dft,
                p.samples
            ],
            [30, 31, 32, 33, 34, 35]
        );
        assert!(CommonPointers::from_step_words(&words[..48]).is_err());
    }
    #[test]
    fn distributed_descriptor_words_follow_the_original_layout() {
        use metaclaw_harp_device::StepDeviceView;
        let at = |offset: usize| offset / 8;
        assert_eq!(std::mem::size_of::<StepDeviceView>(), 49 * 8);
        assert_eq!(
            [
                at(std::mem::offset_of!(StepDeviceView, surfaces)),
                at(std::mem::offset_of!(StepDeviceView, port_rate)),
                at(std::mem::offset_of!(StepDeviceView, port_drive)),
                at(std::mem::offset_of!(StepDeviceView, port_voltage)),
                at(std::mem::offset_of!(StepDeviceView, loop_indices)),
                at(std::mem::offset_of!(StepDeviceView, loop_weights)),
                at(std::mem::offset_of!(StepDeviceView, phase_v)),
                at(std::mem::offset_of!(StepDeviceView, loop_count)),
            ],
            [41, 42, 43, 44, 45, 46, 47, 48]
        );
    }
    /// The device helpers are the `port_models::distributed` arithmetic, and the
    /// host voltage phase table reproduces `accumulate_dft` bit for bit.
    #[test]
    fn device_distributed_arithmetic_matches_port_models_bits() {
        use metaclaw_harp::port_models::distributed as reference;
        use metaclaw_harp_device::distributed as device;
        let ids = [3usize, 0, 5];
        let loops = [1usize, 4, 2, 0];
        let weights = [0.37, -1.25e-3, 2.5, -0.75];
        let voltage = [0.0, 1.75e2, 0.0];
        let rate = [3.1e14, 7.7e13, 1.9e15];
        let drive = [2.2e8, -4.4e7, 9.9e9];
        let cb = [1e-14f32, 2.3e-14, 9.99e-15, 1e-14, 3e-15, 1.7e-14];
        for seed in 0..64u32 {
            let value = |k: u32| (((seed * 97 + k * 31) % 199) as f32 - 99.) * 1.3e-3;
            let e: Vec<f32> = (0..6).map(value).collect();
            let h: Vec<f32> = (0..5).map(|k| value(k + 11)).collect();
            let old: Vec<f64> = (0..3).map(|k| f64::from(value(k + 23))).collect();
            let source = f64::from(value(41)) * 17.;
            let mut expected = e.clone();
            for j in 0..ids.len() {
                reference::port_edge_one(j, &ids, &rate, &drive, &old, &cb, &mut expected, source);
            }
            let mut actual = e.clone();
            for j in 0..ids.len() {
                let i = ids[j];
                actual[i] = device::edge(actual[i], cb[i], rate[j], drive[j], old[j], source);
            }
            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            let (mut a, mut b) = ([0., 0., 0., 0., seed as f64], [0., 0., 0., 0., seed as f64]);
            reference::port_edge_observe(
                &ids, &voltage, &actual, &loops, &weights, &h, source, &mut a,
            );
            device::observe(
                &ids, &voltage, &actual, &loops, &weights, &h, source, &mut b,
            );
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        }
        let frequencies = [1e9, 37.5e9, 60e9, 112e9];
        let dt = 4.7e-13;
        let steps = 9;
        let pulse = vec![0.; steps];
        let layout = metaclaw_harp::Layout::new([2, 2, 2]).unwrap();
        let config = Config {
            layout,
            coefficients: metaclaw_harp::YeeCoefficients {
                widths: &[],
                sh: &[],
                ie: &[],
                ca: &[],
                cb: &[],
                profiles: &[],
                pec: &[],
            },
            dt,
            pulse: &pulse,
            frequencies: &frequencies,
            resistance: 50.,
            port: Port::RankOne {
                indices: &[],
                g: &[],
            },
            copper: None,
            observer: None,
            surface: None,
            packed_cpml: false,
            lumped_elements: &[],
        };
        let table = decode_complex(voltage_phase_bytes(&config).unwrap());
        assert_eq!(table.len(), steps * frequencies.len());
        for step in 0..steps {
            let port = [0., -3.25 + step as f64, 0.5, 0.25, 0.];
            let mut expected = vec![Complex64::default(); 3 * frequencies.len()];
            reference::accumulate_dft(&mut expected, &port, &frequencies, step, dt);
            for f in 0..frequencies.len() {
                let mut actual = Complex64::default();
                observe::accumulate_surface(
                    &mut actual,
                    port[1],
                    table[step * frequencies.len() + f],
                    dt,
                );
                assert_eq!(actual.re.to_bits(), expected[3 * f].re.to_bits());
                assert_eq!(actual.im.to_bits(), expected[3 * f].im.to_bits());
            }
        }
    }
}
