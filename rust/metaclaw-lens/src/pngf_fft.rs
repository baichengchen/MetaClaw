//! Uniform-lattice matrix-free dielectric discrete-dipole PNGF path.
//!
//! Port of the numerical owner of python/metaclaw_solvers/lens/pngf_fft.py:
//! `_kernel_scalars`, `streamed_dyadic`, `GreenSpectrum`/`apply`,
//! `_engine_residual`, `bicgstab`, `polarizability` and `solve_uniform`, plus
//! the per-goal adjoint column of `evaluate_fields_fft`. The discretized
//! equations are those of the dense route: radiatively corrected
//! Clausius--Mossotti cells, zero self block, `(G - diag(1/alpha)) p = -E_inc`
//! for p/epsilon0, SI, exp(+j omega t), outgoing exp(-j k r).
//!
//! On one uniform lattice G is block-Toeplitz. Six unique dyadic components
//! are sampled on the `2n` padded grid (index `n` is the invalid zero row,
//! offsets are `i < n ? i : i - 2n`, world displacement = rotation * local)
//! and transformed once; `G x` then uses the original 9 forward and 3 inverse
//! three-axis FFTs with the inverse normalization `1/N` applied once. BiCGSTAB
//! solves `(I - diag(alpha) G) x = diag(alpha) E_inc` in the original operation
//! order (500 iterations, 1e-10 dense-engine residual), keeps inactive cells as
//! identity rows and recomputes the true residual from a fresh matvec.
//! Breakdown, nonfinite values or nonconvergence return an error and no
//! partial solution. Exterior fields stream by direct summation in the
//! original 1024-source chunks; no probe-by-cell operator is stored.
//!
//! Fidelity: dot products, norms and FFT butterflies are sequential/rustfft,
//! not OpenBLAS/pocketfft, so rounding agrees within the differential
//! tolerance rather than bitwise; complex division and square root follow
//! NumPy's formulas. The optional complex64 spectrum is computed in f64,
//! rounded to `Complex32` and transformed with an f32 FFT exactly like the
//! original `complex64` option; application stays complex128.
//!
//! This is the experimental passive dielectric dipole model: no Yee/FDFD,
//! HARP, conductor or Maxwell qualification. Budgets are honest byte estimates
//! of this Rust implementation (no Python interpreter overhead term).
use crate::pngf_dense::{Cancel, FieldColumns, wavenumber};
use crate::pngf_lattice::{
    MAX_MATERIAL_CELL_PHASE, MAX_PROBES, Permittivity, RESIDENT_BYTES_PER_CELL, UniformLattice,
    numpy_divide, numpy_sqrt, padded_points, padded_shape, python_e, python_g,
};
use metaclaw_contracts::{ApiError, ErrorCode};
use num_complex::{Complex, Complex32, Complex64};
use rustfft::{Fft, FftNum, FftPlanner};
use serde::Serialize;
use std::f64::consts::PI;
use std::sync::Arc;

type Result<T> = std::result::Result<T, ApiError>;

pub const METHOD_FFT: &str = "experimental_pngf_dielectric_discrete_dipole_uniform_fft";
pub const ENGINE_FFT: &str =
    "metaclaw_lens::pngf_fft (BiCGSTAB, FFT block-Toeplitz free-space dyadic, rustfft)";
pub const ORIGINAL_ENGINE_FFT: &str =
    "metaclaw_solvers.lens.pngf_fft (BiCGSTAB, FFT block-Toeplitz free-space dyadic)";
/// Engine definition `||Ax-b|| / (||Ax|| + ||b||)`, same as the dense route.
pub const RESIDUAL_TOLERANCE: f64 = 1e-10;
/// Declared before qualification; failure to converge fails closed.
pub const MAX_ITERATIONS: usize = 500;
/// Observers per streamed observation block (cancellation granularity).
pub const PROBE_CHUNK: usize = 128;
/// Sources per streamed observation block (summation grouping).
pub const CELL_CHUNK: usize = 1024;
/// Largest padded axis planned; checked before any FFT plan or allocation.
pub const MAX_FFT_AXIS: usize = 1 << 20;
/// Largest padded grid accepted before byte admission.
pub const MAX_PADDED_POINTS: usize = 1 << 30;
const MAX_ID_BYTES: usize = 128;
const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
const PAIR_INDEX: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];
const RESIDUAL_DEFINITION: &str = "||A x - b|| / (||A x|| + ||b||) on the dense-engine scaled equation, recomputed from a true matvec";
const LIMITATIONS: [&str; 5] = [
    "Clausius-Mossotti volume discretization requires mesh convergence for each design",
    "No conductor, substrate, wave port, anisotropic or magnetic material support",
    "No native Yee/FDFD or measured lens correlation; E probes only, no H probes",
    "Source model and uncalibrated normalization remain those of the submitted aperture",
    "Iterative solve: equation residual is the declared Krylov tolerance, not a direct factorization",
];

fn admission(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}
fn numerical(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::NativeFailure, message)
}
fn ownership(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::OwnershipMismatch, message)
}
fn resource(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::ResourceUnavailable, message)
}
fn check_cancel(cancel: Cancel, stage: &str) -> Result<()> {
    if cancel() {
        Err(ApiError::new(
            ErrorCode::Cancelled,
            format!("Lens evaluation cancelled {stage}"),
        ))
    } else {
        Ok(())
    }
}
fn zero() -> Complex64 {
    Complex64::new(0.0, 0.0)
}
fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn identity(id: &str, name: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > MAX_ID_BYTES
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
    {
        return Err(admission(format!(
            "{name} must be 1-{MAX_ID_BYTES} ASCII identifier characters"
        )));
    }
    Ok(())
}
fn frequency_value(frequency_hz: f64) -> Result<f64> {
    if frequency_hz.is_finite() && frequency_hz > 0.0 && frequency_hz <= 1e12 {
        Ok(frequency_hz)
    } else {
        Err(admission("Frequency must be finite and in (0, 1 THz]"))
    }
}
fn finite_points(points: &[[f64; 3]]) -> Result<()> {
    if points.iter().flatten().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(admission("All solver inputs must be finite"))
    }
}

// --------------------------------------------------------------------------- dyadic kernel

/// `_kernel_scalars` for one displacement: G(r) = A I + B n n^T.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelScalars {
    pub a: Complex64,
    pub b: Complex64,
    pub n: [f64; 3],
    pub distance: f64,
}

/// Original operation order: n = r/|r|, kr = |r| k, phase = exp(-j kr)
/// divided by (|r|^3 4 pi) through NumPy's complex-by-real division (multiply
/// by the reciprocal), A = phase (kr^2 - 1 - j kr), B = phase (3 - kr^2 + 3j kr).
/// Zero displacement (self term) yields A = B = 0.
pub fn kernel_scalars(displacement: [f64; 3], k: f64) -> KernelScalars {
    let d = displacement;
    let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let safe = if distance == 0.0 { 1.0 } else { distance };
    let n = [d[0] / safe, d[1] / safe, d[2] / safe];
    if distance == 0.0 {
        return KernelScalars {
            a: zero(),
            b: zero(),
            n,
            distance,
        };
    }
    let kr = safe * k;
    let phase = Complex64::new(0.0, -kr).exp();
    let f = safe * safe * safe * (4.0 * PI);
    let scl = 1.0 / f;
    let phase = Complex64::new(phase.re * scl, phase.im * scl);
    let kr2 = kr * kr;
    let a = phase * Complex64::new(kr2 - 1.0, -kr);
    let b = phase * Complex64::new(-kr2 + 3.0, 3.0 * kr);
    KernelScalars { a, b, n, distance }
}

/// Original `streamed_dyadic`: E[obs] = sum_src G(obs - src) m[src] in the
/// original source chunks; `moments` is `[sources, 3]` row-major. With an
/// intersection radius every pair closer than it is refused.
pub fn streamed_dyadic(
    observers_m: &[[f64; 3]],
    sources_m: &[[f64; 3]],
    moments: &[Complex64],
    frequency_hz: f64,
    intersection_radius: Option<f64>,
    cancel: Cancel,
    stage: &str,
) -> Result<Vec<[Complex64; 3]>> {
    finite_points(observers_m)?;
    finite_points(sources_m)?;
    if moments.len() != sources_m.len().saturating_mul(3) || !moments.iter().all(|z| finite(*z)) {
        return Err(admission(
            "Dipole moments must be finite with three components per source",
        ));
    }
    let k = wavenumber(frequency_value(frequency_hz)?);
    let mut out = vec![[zero(); 3]; observers_m.len()];
    let source_chunk = CELL_CHUNK.min(sources_m.len()).max(1);
    let observer_chunk = PROBE_CHUNK.max((PROBE_CHUNK * CELL_CHUNK) / source_chunk);
    for (block, observers) in observers_m.chunks(observer_chunk).enumerate() {
        check_cancel(cancel, stage)?;
        for (offset, observer) in observers.iter().enumerate() {
            let field = &mut out[block * observer_chunk + offset];
            for (chunk, sources) in sources_m.chunks(source_chunk).enumerate() {
                let mut direct = [zero(); 3];
                let mut radial = [zero(); 3];
                for (index, source) in sources.iter().enumerate() {
                    let c = chunk * source_chunk + index;
                    let ks = kernel_scalars(
                        [
                            observer[0] - source[0],
                            observer[1] - source[1],
                            observer[2] - source[2],
                        ],
                        k,
                    );
                    if intersection_radius.is_some_and(|radius| ks.distance < radius) {
                        return Err(admission(
                            "Exterior observations intersect volume cells; move the plane outside the physical lens",
                        ));
                    }
                    let m = &moments[3 * c..3 * c + 3];
                    let mut dot = zero();
                    for j in 0..3 {
                        direct[j] += ks.a * m[j];
                        dot += m[j] * ks.n[j];
                    }
                    let dot = dot * ks.b;
                    for (j, value) in radial.iter_mut().enumerate() {
                        *value += dot * ks.n[j];
                    }
                }
                for j in 0..3 {
                    field[j] += direct[j];
                    field[j] += radial[j];
                }
            }
        }
    }
    Ok(out)
}

/// Fixed exterior intersection radius `sqrt(3)/2 * cbrt(V)`.
pub fn observation_radius(lattice: &UniformLattice) -> f64 {
    3f64.sqrt() / 2.0 * lattice.cell_volume_m3().cbrt()
}

// --------------------------------------------------------------------------- three-axis FFT

fn plan_axes<T: FftNum>(
    planner: &mut FftPlanner<T>,
    padded: [usize; 3],
    inverse: bool,
) -> [Arc<dyn Fft<T>>; 3] {
    std::array::from_fn(|a| {
        if inverse {
            planner.plan_fft_inverse(padded[a])
        } else {
            planner.plan_fft_forward(padded[a])
        }
    })
}

fn scratch_len<T: FftNum>(plans: &[Arc<dyn Fft<T>>]) -> usize {
    plans
        .iter()
        .map(|p| p.get_inplace_scratch_len())
        .max()
        .unwrap_or(0)
}

fn line_len(padded: [usize; 3]) -> usize {
    padded[0].max(padded[1]) * padded[2]
}

/// In-place unnormalized three-axis transform of a C-order `[px, py, pz]`
/// grid, axes in pocketfft order 0, 1, 2. `scale` (the inverse `1/N`) is
/// applied once, to every line of the first axis pass, as pocketfft does.
/// `line` holds `max(px, py) * pz` values; `scratch` the plans' scratch.
#[allow(clippy::too_many_arguments)]
fn fft3<T: FftNum>(
    data: &mut [Complex<T>],
    padded: [usize; 3],
    plans: &[Arc<dyn Fft<T>>; 3],
    line: &mut [Complex<T>],
    scratch: &mut [Complex<T>],
    scale: Option<T>,
    cancel: Cancel,
    stage: &str,
) -> Result<()> {
    let [px, py, pz] = padded;
    let plane = py * pz;
    if data.len() != px * plane
        || line.len() < line_len(padded)
        || scratch.len() < scratch_len(plans)
    {
        return Err(admission("FFT workspace does not match the padded lattice"));
    }
    for iy in 0..py {
        check_cancel(cancel, stage)?;
        let buf = &mut line[..px * pz];
        for ix in 0..px {
            let row = ix * plane + iy * pz;
            for iz in 0..pz {
                buf[iz * px + ix] = data[row + iz];
            }
        }
        plans[0].process_with_scratch(buf, scratch);
        if let Some(s) = scale {
            for v in buf.iter_mut() {
                *v = Complex::new(v.re * s, v.im * s);
            }
        }
        for ix in 0..px {
            let row = ix * plane + iy * pz;
            for iz in 0..pz {
                data[row + iz] = buf[iz * px + ix];
            }
        }
    }
    for ix in 0..px {
        check_cancel(cancel, stage)?;
        let block = &mut data[ix * plane..(ix + 1) * plane];
        let buf = &mut line[..plane];
        for iy in 0..py {
            for iz in 0..pz {
                buf[iz * py + iy] = block[iy * pz + iz];
            }
        }
        plans[1].process_with_scratch(buf, scratch);
        for iy in 0..py {
            for iz in 0..pz {
                block[iy * pz + iz] = buf[iz * py + iy];
            }
        }
    }
    for ix in 0..px {
        check_cancel(cancel, stage)?;
        plans[2].process_with_scratch(&mut data[ix * plane..(ix + 1) * plane], scratch);
    }
    Ok(())
}

// --------------------------------------------------------------------------- budget

/// Spectrum storage and FFT precision of the original `dtype` option.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SpectrumPrecision {
    /// complex128 storage and FFT (original default).
    Complex128,
    /// Actual complex64 (`Complex32`) storage and f32 FFT; reported alternative.
    Complex64,
}
impl SpectrumPrecision {
    pub fn item_bytes(self) -> usize {
        match self {
            Self::Complex128 => 16,
            Self::Complex64 => 8,
        }
    }
    pub fn dtype(self) -> &'static str {
        match self {
            Self::Complex128 => "complex128",
            Self::Complex64 => "complex64",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RequirementTerm {
    pub name: &'static str,
    pub bytes: usize,
}

/// Byte requirement of this Rust implementation for one solve call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FftRequirement {
    pub terms: Vec<RequirementTerm>,
    pub preparation_phase_bytes: usize,
    pub solve_phase_bytes: usize,
    pub peak_bytes: usize,
    pub padded_points: usize,
    pub estimate_kind: &'static str,
}
impl FftRequirement {
    pub fn term(&self, name: &str) -> Option<usize> {
        self.terms.iter().find(|t| t.name == name).map(|t| t.bytes)
    }
    /// Refuse before allocation when the peak exceeds the caller's budget.
    pub fn admit(&self, max_working_bytes: usize) -> Result<()> {
        if self.peak_bytes > max_working_bytes {
            return Err(resource(format!(
                "Uniform-grid FFT path not admitted: whole-job requirement {} bytes ({:.1} MiB; Green spectrum {} bytes, solve phase {} bytes) exceeds the working budget of {} bytes. No lens, band, range, resolution or budget was changed.",
                self.peak_bytes,
                self.peak_bytes as f64 / 1024f64.powi(2),
                self.term("green_spectrum").unwrap_or(0),
                self.solve_phase_bytes,
                max_working_bytes
            )));
        }
        Ok(())
    }
}

fn checked_padded(shape: [usize; 3]) -> Result<([usize; 3], usize)> {
    let padded = padded_shape(shape)?;
    let points = padded_points(padded)?;
    if padded.iter().any(|&n| n > MAX_FFT_AXIS) || points > MAX_PADDED_POINTS {
        return Err(resource(format!(
            "Padded FFT grid {padded:?} exceeds the {MAX_FFT_AXIS}-point axis or {MAX_PADDED_POINTS}-point grid bound; the occupied bounding lattice is too sparse for this path"
        )));
    }
    Ok((padded, points))
}

/// Exact byte terms of preparation, operator workspace, Krylov vectors and
/// outputs for `cells` occupied cells on `shape`, `observation_count` probes
/// and `columns` source columns. FFT plan tables are an estimate. Planning
/// happens only after the axis/grid bounds pass; nothing large is allocated.
pub fn uniform_requirement(
    cells: usize,
    shape: [usize; 3],
    observation_count: usize,
    columns: usize,
    precision: SpectrumPrecision,
) -> Result<FftRequirement> {
    let (padded, points) = checked_padded(shape)?;
    let prep_scratch = match precision {
        SpectrumPrecision::Complex128 => {
            scratch_len(&plan_axes(&mut FftPlanner::<f64>::new(), padded, false))
        }
        SpectrumPrecision::Complex64 => {
            scratch_len(&plan_axes(&mut FftPlanner::<f32>::new(), padded, false))
        }
    };
    let mut planner = FftPlanner::<f64>::new();
    let apply_scratch = scratch_len(&plan_axes(&mut planner, padded, false))
        .max(scratch_len(&plan_axes(&mut planner, padded, true)));
    let (c, pts, item) = (
        cells as u128,
        points as u128,
        precision.item_bytes() as u128,
    );
    let (probes, s, line) = (
        observation_count as u128,
        columns as u128,
        line_len(padded) as u128,
    );
    let axes = padded.iter().map(|&n| n as u128).sum::<u128>();
    let raw: [(&'static str, u128); 11] = [
        ("lattice_arrays", c * RESIDENT_BYTES_PER_CELL as u128),
        ("green_spectrum", 6 * pts * item),
        ("spectrum_cell_index", c * 8),
        ("fft_plan_tables_estimate", 4 * axes * 16),
        (
            "preparation_line_and_scratch",
            (line + prep_scratch as u128) * item,
        ),
        (
            "operator_workspace",
            (2 * pts + line + apply_scratch as u128) * 16,
        ),
        ("krylov_vectors", 8 * 3 * c * 16),
        ("polarizability_arrays", 2 * c * 16),
        ("source_column", 3 * c * 16),
        ("solution_outputs", (3 * probes * 3 * s + c * 3 * s) * 16),
        ("scattered_column", probes * 3 * 48),
    ];
    let value = |name: &str| {
        raw.iter()
            .find(|(n, _)| *n == name)
            .map(|(_, b)| *b)
            .unwrap_or(0)
    };
    let resident = value("lattice_arrays")
        + value("green_spectrum")
        + value("spectrum_cell_index")
        + value("fft_plan_tables_estimate");
    let preparation = resident + value("preparation_line_and_scratch");
    let solve = resident
        + value("operator_workspace")
        + value("krylov_vectors")
        + value("polarizability_arrays")
        + value("source_column")
        + value("solution_outputs")
        + value("scattered_column");
    let convert = |v: u128| {
        usize::try_from(v).map_err(|_| resource("Uniform-grid byte requirement overflows"))
    };
    let mut terms = Vec::with_capacity(raw.len());
    for (name, bytes) in raw {
        terms.push(RequirementTerm {
            name,
            bytes: convert(bytes)?,
        });
    }
    Ok(FftRequirement {
        terms,
        preparation_phase_bytes: convert(preparation)?,
        solve_phase_bytes: convert(solve)?,
        peak_bytes: convert(preparation.max(solve))?,
        padded_points: points,
        estimate_kind: "Rust allocation classes of this implementation; FFT plan tables estimated; no interpreter overhead",
    })
}

// --------------------------------------------------------------------------- Green spectrum

#[derive(Debug, Clone)]
enum Storage {
    Double([Vec<Complex64>; 6]),
    Single([Vec<Complex32>; 6]),
}

/// FFT of the six unique free-space dyadic components on the padded lattice,
/// bound to one lattice (identity, shape, pitch, rotation, origin and cell
/// index bits) and one frequency. Identity is supplied by the caller.
#[derive(Debug, Clone)]
pub struct GreenSpectrum {
    preparation_id: String,
    lattice_id: String,
    shape: [usize; 3],
    count: usize,
    geometry_bits: [u64; 15],
    padded_flat: Vec<usize>,
    frequency_hz: f64,
    padded: [usize; 3],
    points: usize,
    precision: SpectrumPrecision,
    storage: Storage,
}

fn geometry_bits(lattice: &UniformLattice) -> [u64; 15] {
    let mut bits = [0u64; 15];
    let r = lattice.rotation();
    for (i, v) in lattice
        .pitch_m()
        .iter()
        .chain(lattice.origin_m().iter())
        .chain(r.iter().flatten())
        .enumerate()
    {
        bits[i] = v.to_bits();
    }
    bits
}

impl GreenSpectrum {
    /// Prepare the spectrum after cancellation and byte admission
    /// (`preparation_phase_bytes <= max_working_bytes`).
    pub fn prepare(
        lattice: &UniformLattice,
        frequency_hz: f64,
        precision: SpectrumPrecision,
        preparation_id: &str,
        max_working_bytes: usize,
        cancel: Cancel,
    ) -> Result<Self> {
        identity(preparation_id, "preparation_id")?;
        if preparation_id == lattice.lattice_id() {
            return Err(admission(
                "preparation_id must differ from the lattice identity",
            ));
        }
        let frequency_hz = frequency_value(frequency_hz)?;
        check_cancel(cancel, "before Green spectrum preparation")?;
        let requirement = uniform_requirement(lattice.count(), lattice.shape(), 0, 0, precision)?;
        if requirement.preparation_phase_bytes > max_working_bytes {
            return Err(resource(format!(
                "Green spectrum preparation requires {} bytes, above the working budget of {} bytes",
                requirement.preparation_phase_bytes, max_working_bytes
            )));
        }
        let padded = lattice.padded_shape();
        let points = requirement.padded_points;
        let k = wavenumber(frequency_hz);
        let [nx, ny, nz] = lattice.shape();
        let [px, py, pz] = padded;
        let pitch = lattice.pitch_m();
        let r = *lattice.rotation();
        let offset = |i: usize, n: usize| -> f64 {
            if i < n {
                i as f64
            } else {
                (i as i64 - 2 * n as i64) as f64
            }
        };
        let mut double: [Vec<Complex64>; 6] = std::array::from_fn(|_| Vec::new());
        let mut single: [Vec<Complex32>; 6] = std::array::from_fn(|_| Vec::new());
        match precision {
            SpectrumPrecision::Complex128 => double = std::array::from_fn(|_| vec![zero(); points]),
            SpectrumPrecision::Complex64 => {
                single = std::array::from_fn(|_| vec![Complex32::new(0.0, 0.0); points])
            }
        }
        for ix in 0..px {
            check_cancel(cancel, "during Green spectrum preparation")?;
            if ix == nx {
                continue;
            }
            let lx = offset(ix, nx) * pitch[0];
            for iy in 0..py {
                if iy == ny {
                    continue;
                }
                let ly = offset(iy, ny) * pitch[1];
                for iz in 0..pz {
                    if iz == nz {
                        continue;
                    }
                    let lz = offset(iz, nz) * pitch[2];
                    let world: [f64; 3] =
                        std::array::from_fn(|i| lx * r[i][0] + ly * r[i][1] + lz * r[i][2]);
                    let ks = kernel_scalars(world, k);
                    let flat = (ix * py + iy) * pz + iz;
                    for (index, &(a, b)) in PAIRS.iter().enumerate() {
                        let mut component = ks.b * ks.n[a] * ks.n[b];
                        if a == b {
                            component += ks.a;
                        }
                        match precision {
                            SpectrumPrecision::Complex128 => double[index][flat] = component,
                            SpectrumPrecision::Complex64 => {
                                single[index][flat] =
                                    Complex32::new(component.re as f32, component.im as f32)
                            }
                        }
                    }
                }
            }
        }
        let storage = match precision {
            SpectrumPrecision::Complex128 => {
                let plans = plan_axes(&mut FftPlanner::<f64>::new(), padded, false);
                let mut line = vec![zero(); line_len(padded)];
                let mut scratch = vec![zero(); scratch_len(&plans)];
                for component in double.iter_mut() {
                    check_cancel(cancel, "during Green spectrum FFT")?;
                    fft3(
                        component,
                        padded,
                        &plans,
                        &mut line,
                        &mut scratch,
                        None,
                        cancel,
                        "during Green spectrum FFT",
                    )?;
                }
                Storage::Double(double)
            }
            SpectrumPrecision::Complex64 => {
                let plans = plan_axes(&mut FftPlanner::<f32>::new(), padded, false);
                let mut line = vec![Complex32::new(0.0, 0.0); line_len(padded)];
                let mut scratch = vec![Complex32::new(0.0, 0.0); scratch_len(&plans)];
                for component in single.iter_mut() {
                    check_cancel(cancel, "during Green spectrum FFT")?;
                    fft3(
                        component,
                        padded,
                        &plans,
                        &mut line,
                        &mut scratch,
                        None,
                        cancel,
                        "during Green spectrum FFT",
                    )?;
                }
                Storage::Single(single)
            }
        };
        let spectrum_finite = match &storage {
            Storage::Double(s) => s.iter().flatten().all(|z| finite(*z)),
            Storage::Single(s) => s
                .iter()
                .flatten()
                .all(|z| z.re.is_finite() && z.im.is_finite()),
        };
        if !spectrum_finite {
            return Err(numerical(
                "Green spectrum preparation produced nonfinite values",
            ));
        }
        Ok(Self {
            preparation_id: preparation_id.to_string(),
            lattice_id: lattice.lattice_id().to_string(),
            shape: lattice.shape(),
            count: lattice.count(),
            geometry_bits: geometry_bits(lattice),
            padded_flat: lattice.padded_flat().to_vec(),
            frequency_hz,
            padded,
            points,
            precision,
            storage,
        })
    }
    pub fn preparation_id(&self) -> &str {
        &self.preparation_id
    }
    pub fn lattice_id(&self) -> &str {
        &self.lattice_id
    }
    pub fn frequency_hz(&self) -> f64 {
        self.frequency_hz
    }
    pub fn padded_shape(&self) -> [usize; 3] {
        self.padded
    }
    pub fn precision(&self) -> SpectrumPrecision {
        self.precision
    }
    /// Original `nbytes`: six spectra.
    pub fn nbytes(&self) -> usize {
        6 * self.points * self.precision.item_bytes()
    }
    /// Refuse a prepared operator built for another lattice or geometry.
    pub fn check_binding(&self, lattice: &UniformLattice) -> Result<()> {
        if self.lattice_id != lattice.lattice_id()
            || self.shape != lattice.shape()
            || self.count != lattice.count()
            || self.geometry_bits != geometry_bits(lattice)
            || self.padded_flat != lattice.padded_flat()
        {
            return Err(ownership(
                "Prepared Green spectrum was built for a different lattice; prepare it for this candidate",
            ));
        }
        Ok(())
    }
    /// Original `apply`: G x for x `[N, 3]` row-major on occupied cells, via
    /// 9 forward and 3 inverse FFTs in the caller's reusable workspace.
    pub fn apply(
        &self,
        x: &[Complex64],
        out: &mut [Complex64],
        workspace: &mut GreenWorkspace,
        cancel: Cancel,
    ) -> Result<()> {
        workspace.check(self)?;
        let unknowns = 3 * self.count;
        if x.len() != unknowns || out.len() != unknowns {
            return Err(admission(
                "Green operator vectors must have three values per lattice cell",
            ));
        }
        let scale = 1.0 / self.points as f64;
        let GreenWorkspace {
            pad,
            acc,
            line,
            scratch,
            forward,
            inverse,
            ..
        } = workspace;
        for a in 0..3 {
            acc.fill(zero());
            for b in 0..3 {
                pad.fill(zero());
                for (cell, &flat) in self.padded_flat.iter().enumerate() {
                    pad[flat] = x[3 * cell + b];
                }
                fft3(
                    pad,
                    self.padded,
                    forward,
                    line,
                    scratch,
                    None,
                    cancel,
                    "during the Green operator FFT",
                )?;
                let pair = PAIR_INDEX[a][b];
                match &self.storage {
                    Storage::Double(s) => {
                        for ((sum, value), g) in acc.iter_mut().zip(pad.iter()).zip(&s[pair]) {
                            *sum += *value * *g;
                        }
                    }
                    Storage::Single(s) => {
                        for ((sum, value), g) in acc.iter_mut().zip(pad.iter()).zip(&s[pair]) {
                            *sum += *value * Complex64::new(g.re as f64, g.im as f64);
                        }
                    }
                }
            }
            fft3(
                acc,
                self.padded,
                inverse,
                line,
                scratch,
                Some(scale),
                cancel,
                "during the Green operator FFT",
            )?;
            for (cell, &flat) in self.padded_flat.iter().enumerate() {
                out[3 * cell + a] = acc[flat];
            }
        }
        Ok(())
    }
}

/// Reusable complex128 operator workspace: two padded arrays, one line
/// buffer, FFT scratch and the forward/inverse plans of one preparation.
pub struct GreenWorkspace {
    preparation_id: String,
    padded: [usize; 3],
    pad: Vec<Complex64>,
    acc: Vec<Complex64>,
    line: Vec<Complex64>,
    scratch: Vec<Complex64>,
    forward: [Arc<dyn Fft<f64>>; 3],
    inverse: [Arc<dyn Fft<f64>>; 3],
}
impl GreenWorkspace {
    /// Allocate after admission: spectrum plus workspace must fit the budget.
    pub fn new(spectrum: &GreenSpectrum, max_working_bytes: usize) -> Result<Self> {
        let mut planner = FftPlanner::<f64>::new();
        let forward = plan_axes(&mut planner, spectrum.padded, false);
        let inverse = plan_axes(&mut planner, spectrum.padded, true);
        let scratch = scratch_len(&forward).max(scratch_len(&inverse));
        let line = line_len(spectrum.padded);
        let bytes = (2 * spectrum.points as u128 + line as u128 + scratch as u128) * 16;
        if bytes + spectrum.nbytes() as u128 > max_working_bytes as u128 {
            return Err(resource(format!(
                "Green operator workspace requires {bytes} bytes beside the {}-byte spectrum, above the working budget of {max_working_bytes} bytes",
                spectrum.nbytes()
            )));
        }
        Ok(Self {
            preparation_id: spectrum.preparation_id.clone(),
            padded: spectrum.padded,
            pad: vec![zero(); spectrum.points],
            acc: vec![zero(); spectrum.points],
            line: vec![zero(); line],
            scratch: vec![zero(); scratch],
            forward,
            inverse,
        })
    }
    pub fn bytes(&self) -> usize {
        (self.pad.len() + self.acc.len() + self.line.len() + self.scratch.len()) * 16
    }
    fn check(&self, spectrum: &GreenSpectrum) -> Result<()> {
        if self.preparation_id != spectrum.preparation_id || self.padded != spectrum.padded {
            return Err(ownership(
                "Green operator workspace belongs to another preparation",
            ));
        }
        Ok(())
    }
}

/// A linear `G x` operator on `3N` unknowns for the Krylov core.
pub trait GreenOperator {
    fn unknowns(&self) -> usize;
    fn apply(&mut self, x: &[Complex64], out: &mut [Complex64], cancel: Cancel) -> Result<()>;
}

/// A prepared spectrum bound to its lattice and workspace.
pub struct BoundGreen<'a> {
    spectrum: &'a GreenSpectrum,
    workspace: &'a mut GreenWorkspace,
}
impl<'a> BoundGreen<'a> {
    pub fn new(
        spectrum: &'a GreenSpectrum,
        lattice: &UniformLattice,
        workspace: &'a mut GreenWorkspace,
    ) -> Result<Self> {
        spectrum.check_binding(lattice)?;
        workspace.check(spectrum)?;
        Ok(Self {
            spectrum,
            workspace,
        })
    }
}
impl GreenOperator for BoundGreen<'_> {
    fn unknowns(&self) -> usize {
        3 * self.spectrum.count
    }
    fn apply(&mut self, x: &[Complex64], out: &mut [Complex64], cancel: Cancel) -> Result<()> {
        self.spectrum.apply(x, out, self.workspace, cancel)
    }
}

// --------------------------------------------------------------------------- material

/// Original `polarizability`: radiatively corrected CM polarizability per cell
/// (alpha = 0 where eps == 1), the engine scale and the maximum cell phase.
#[derive(Debug, Clone, PartialEq)]
pub struct Polarizability {
    pub alpha: Vec<Complex64>,
    pub permittivity: Vec<Complex64>,
    pub equation_scale: f64,
    pub maximum_material_cell_phase: f64,
    pub active_count: usize,
}

pub fn polarizability(
    lattice: &UniformLattice,
    permittivity: &Permittivity,
    frequency_hz: f64,
) -> Result<Polarizability> {
    let frequency_hz = frequency_value(frequency_hz)?;
    let eps = permittivity.cells(lattice.count())?;
    if eps.iter().any(|e| {
        e.re < 1.0
            || e.re > 4.0
            || e.im > 0.0
            || e.im < -1.0
            || Complex64::new(e.re - 1.0, e.im).norm() > 3.0
    }) {
        return Err(admission(
            "PNGF volume path supports passive nonmagnetic dielectrics: 1<=Re(epsilon)<=4, -1<=Im(epsilon)<=0; no metal/PEC",
        ));
    }
    let k = wavenumber(frequency_hz);
    let volume = lattice.cell_volume_m3();
    let base = k * volume.cbrt();
    let mut max_phase = f64::NEG_INFINITY;
    for e in &eps {
        let phase = base * numpy_sqrt(*e).norm();
        if phase > max_phase {
            max_phase = phase;
        }
    }
    if max_phase > MAX_MATERIAL_CELL_PHASE * (1.0 + 1e-12) {
        return Err(admission(format!(
            "Material cell phase {} exceeds 0.5; explicitly refine the volume mesh",
            python_g(max_phase, 4)
        )));
    }
    let radiative = k.powf(3.0) / (6.0 * PI);
    let three_v = 3.0 * volume;
    let one = Complex64::new(1.0, 0.0);
    let mut alpha = vec![zero(); eps.len()];
    let mut scale = f64::NEG_INFINITY;
    let mut active_count = 0;
    for (slot, e) in alpha.iter_mut().zip(&eps) {
        if *e == one {
            continue;
        }
        active_count += 1;
        let numerator = Complex64::new(three_v * (e.re - 1.0), three_v * e.im);
        let alpha_cm = numpy_divide(numerator, Complex64::new(e.re + 2.0, e.im));
        let inverse = numpy_divide(one, alpha_cm);
        let inverse_alpha = Complex64::new(inverse.re + 0.0, inverse.im + radiative);
        scale = scale.max(inverse_alpha.norm());
        *slot = numpy_divide(one, inverse_alpha);
    }
    let equation_scale = if active_count > 0 {
        scale.max(1.0)
    } else {
        1.0
    };
    if !alpha.iter().all(|z| finite(*z)) || !equation_scale.is_finite() {
        return Err(numerical("Polarizability is not finite"));
    }
    Ok(Polarizability {
        alpha,
        permittivity: eps,
        equation_scale,
        maximum_material_cell_phase: max_phase,
        active_count,
    })
}

// --------------------------------------------------------------------------- Krylov solve

/// Convergence evidence of one BiCGSTAB column.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KrylovEvidence {
    pub solver: &'static str,
    pub iterations: usize,
    pub recursive_residual: f64,
    pub true_residual: f64,
    pub tolerance: f64,
    pub max_iterations: usize,
    pub residual_definition: &'static str,
}

fn vdot(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    let mut sum = zero();
    for (x, y) in a.iter().zip(b) {
        sum += x.conj() * y;
    }
    sum
}

fn norm(values: impl Iterator<Item = Complex64> + Clone) -> f64 {
    let real: f64 = values.clone().fold(0.0, |s, z| s + z.re * z.re);
    let imag: f64 = values.fold(0.0, |s, z| s + z.im * z.im);
    (real + imag).sqrt()
}

/// Original `_engine_residual`: with r_k = alpha (A x - b), A = G - diag(1/alpha)
/// and b = -E_inc, returns ||Ax-b|| / (||Ax|| + ||b||) (inactive rows zero).
pub fn engine_residual(
    residual_k: &[Complex64],
    alpha: &[Complex64],
    incident: &[Complex64],
) -> f64 {
    let dense = |i: usize| -> Complex64 {
        let a = alpha[i / 3];
        if a != zero() {
            numpy_divide(residual_k[i], a)
        } else {
            zero()
        }
    };
    let n = residual_k.len();
    let error = norm((0..n).map(dense));
    let ax = norm((0..n).map(|i| dense(i) - incident[i]));
    let b = norm(incident.iter().copied());
    let scale = ax + b;
    if scale > 0.0 { error / scale } else { error }
}

fn apply_operator(
    green: &mut dyn GreenOperator,
    alpha: &[Complex64],
    v: &[Complex64],
    out: &mut [Complex64],
    cancel: Cancel,
) -> Result<()> {
    green.apply(v, out, cancel)?;
    for (i, slot) in out.iter_mut().enumerate() {
        let a = alpha[i / 3];
        *slot = if a != zero() { v[i] - a * *slot } else { v[i] };
    }
    Ok(())
}

/// Original `bicgstab`: solve (I - diag(alpha) G) x = diag(alpha) E_inc with
/// the original update order, breakdown checks and residual definition.
/// Inactive cells (alpha == 0) stay zero as masked identity rows. The final
/// residual is recomputed from a true matvec; anything but convergence within
/// `tolerance` (at most the declared 1e-10) is an error with no solution.
pub fn bicgstab(
    green: &mut dyn GreenOperator,
    alpha: &[Complex64],
    incident: &[Complex64],
    tolerance: f64,
    max_iterations: usize,
    cancel: Cancel,
) -> Result<(Vec<Complex64>, KrylovEvidence)> {
    let unknowns = green.unknowns();
    if alpha.len() * 3 != unknowns || incident.len() != unknowns || unknowns == 0 {
        return Err(admission(
            "Krylov vectors must have three values per lattice cell",
        ));
    }
    if !(tolerance.is_finite() && tolerance > 0.0 && tolerance <= RESIDUAL_TOLERANCE)
        || max_iterations > MAX_ITERATIONS
    {
        return Err(admission(format!(
            "Krylov tolerance must be in (0, {RESIDUAL_TOLERANCE:e}] and iterations at most {MAX_ITERATIONS}; no tolerance relaxation"
        )));
    }
    if !incident.iter().chain(alpha).all(|z| finite(*z)) {
        return Err(admission("All solver inputs must be finite"));
    }
    let b: Vec<Complex64> = incident
        .iter()
        .enumerate()
        .map(|(i, e)| alpha[i / 3] * e)
        .collect();
    let mut x = vec![zero(); unknowns];
    let mut r = b.clone();
    let r0 = r.clone();
    let one = Complex64::new(1.0, 0.0);
    let (mut rho_old, mut alpha_k, mut omega) = (one, one, one);
    let mut v = vec![zero(); unknowns];
    let mut p = vec![zero(); unknowns];
    let mut s = vec![zero(); unknowns];
    let mut t = vec![zero(); unknowns];
    let mut iterations = 0;
    let mut last = None;
    let mut converged = false;
    while iterations < max_iterations {
        check_cancel(cancel, "during the iterative volume solve")?;
        let rho = vdot(&r0, &r);
        if rho == zero() {
            break;
        }
        let beta = numpy_divide(rho, rho_old) * numpy_divide(alpha_k, omega);
        for ((pi, ri), vi) in p.iter_mut().zip(&r).zip(&v) {
            *pi = *ri + beta * (*pi - omega * vi);
        }
        apply_operator(green, alpha, &p, &mut v, cancel)?;
        let denominator = vdot(&r0, &v);
        if denominator == zero() {
            break;
        }
        alpha_k = numpy_divide(rho, denominator);
        for ((si, ri), vi) in s.iter_mut().zip(&r).zip(&v) {
            *si = *ri - alpha_k * vi;
        }
        for (xi, pi) in x.iter_mut().zip(&p) {
            *xi += alpha_k * pi;
        }
        iterations += 1;
        let residual = engine_residual(&s, alpha, incident);
        last = Some(residual);
        if residual <= tolerance {
            std::mem::swap(&mut r, &mut s);
            converged = true;
            break;
        }
        apply_operator(green, alpha, &s, &mut t, cancel)?;
        let tt = vdot(&t, &t);
        if tt == zero() {
            break;
        }
        omega = numpy_divide(vdot(&t, &s), tt);
        for (xi, si) in x.iter_mut().zip(&s) {
            *xi += omega * si;
        }
        for ((ri, si), ti) in r.iter_mut().zip(&s).zip(&t) {
            *ri = *si - omega * ti;
        }
        rho_old = rho;
        let residual = engine_residual(&r, alpha, incident);
        last = Some(residual);
        if residual <= tolerance {
            converged = true;
            break;
        }
        if omega == zero() {
            break;
        }
    }
    apply_operator(green, alpha, &x, &mut t, cancel)?;
    for ((si, bi), ti) in s.iter_mut().zip(&b).zip(&t) {
        *si = *bi - *ti;
    }
    let true_residual = engine_residual(&s, alpha, incident);
    if !true_residual.is_finite()
        || !converged
        || true_residual > tolerance
        || !x.iter().all(|z| finite(*z))
    {
        return Err(numerical(format!(
            "Uniform-grid PNGF solve reached residual {} after {iterations} BiCGSTAB iterations; the declared tolerance is {}. No result is returned.",
            python_e(true_residual, 3),
            python_e(tolerance, 1)
        )));
    }
    Ok((
        x,
        KrylovEvidence {
            solver: "BiCGSTAB",
            iterations,
            recursive_residual: last.unwrap_or(0.0),
            true_residual,
            tolerance,
            max_iterations,
            residual_definition: RESIDUAL_DEFINITION,
        },
    ))
}

/// Original adjoint goal column of `evaluate_fields_fft`: g = streamed G from a
/// unit `component` dipole at `probe` to every cell (intersection refused),
/// then y solving (I - alpha G) y = -alpha g, i.e. (G - D) y = g.
pub fn adjoint_goal_solve(
    lattice: &UniformLattice,
    green: &mut dyn GreenOperator,
    polar: &Polarizability,
    frequency_hz: f64,
    probe: [f64; 3],
    component: usize,
    cancel: Cancel,
) -> Result<(Vec<Complex64>, KrylovEvidence)> {
    if component > 2 {
        return Err(admission("Adjoint goal component must be 0, 1 or 2"));
    }
    let mut unit = [zero(); 3];
    unit[component] = Complex64::new(1.0, 0.0);
    let g = streamed_dyadic(
        lattice.positions_m(),
        &[probe],
        &unit,
        frequency_hz,
        Some(observation_radius(lattice)),
        cancel,
        "during adjoint goal preparation",
    )?;
    let negative: Vec<Complex64> = g.iter().flatten().map(|z| -z).collect();
    bicgstab(
        green,
        &polar.alpha,
        &negative,
        RESIDUAL_TOLERANCE,
        MAX_ITERATIONS,
        cancel,
    )
}

// --------------------------------------------------------------------------- solve_uniform

/// One `solve_uniform` request; the candidate identity belongs to it only.
#[derive(Debug, Clone, Copy)]
pub struct UniformRequest<'a> {
    pub permittivity: &'a Permittivity,
    /// `E_design[N, 3, S]`.
    pub incident: &'a FieldColumns,
    pub observation_points_m: &'a [[f64; 3]],
    /// `E_background[P, 3, S]`.
    pub background: &'a FieldColumns,
    pub candidate_id: &'a str,
    /// When present it must equal the prepared frequency exactly.
    pub frequency_hz: Option<f64>,
    pub residual_tolerance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UniformEvidence {
    pub method: &'static str,
    pub candidate_id: String,
    pub preparation_id: String,
    pub lattice_id: String,
    pub phase_convention: &'static str,
    pub engine: &'static str,
    pub original_engine: &'static str,
    pub preparation: &'static str,
    pub boundary: &'static str,
    pub voxel_count: usize,
    pub active_voxel_count: usize,
    pub source_columns: usize,
    #[serde(rename = "frequency_Hz")]
    pub frequency_hz: f64,
    pub equation_residual: f64,
    pub equation_scale: f64,
    pub krylov: Vec<KrylovEvidence>,
    pub green_spectrum_dtype: &'static str,
    pub green_spectrum_bytes: usize,
    pub maximum_material_cell_phase: f64,
    pub lattice_shape: [usize; 3],
    pub padded_fft_shape: [usize; 3],
    pub observation_operator_reused: bool,
    pub observation_operator_streamed: bool,
    pub native_yee_preparation: bool,
    pub source_basis_solution_reused: bool,
    pub physical_geometry_evaluated: bool,
    pub continuum_validated: bool,
    pub limitations: [&'static str; 5],
    pub working_requirement: FftRequirement,
}

#[derive(Debug, Clone)]
pub struct UniformSolution {
    pub total_fields: FieldColumns,
    pub background_fields: FieldColumns,
    pub scattered_fields: FieldColumns,
    pub reduced_dipoles: FieldColumns,
    pub evidence: UniformEvidence,
}

/// Matrix-free counterpart of `pngf.solve_volume` on an explicitly prepared,
/// lattice-bound spectrum: every source column is solved fresh, observed by
/// streamed direct summation and added to its background.
pub fn solve_uniform(
    lattice: &UniformLattice,
    spectrum: &GreenSpectrum,
    workspace: &mut GreenWorkspace,
    request: &UniformRequest,
    max_working_bytes: usize,
    cancel: Cancel,
) -> Result<UniformSolution> {
    spectrum.check_binding(lattice)?;
    workspace.check(spectrum)?;
    if request
        .frequency_hz
        .is_some_and(|f| f.to_bits() != spectrum.frequency_hz.to_bits())
    {
        return Err(ownership(
            "Prepared Green spectrum was built for a different frequency",
        ));
    }
    identity(request.candidate_id, "candidate_id")?;
    if request.candidate_id == spectrum.preparation_id
        || request.candidate_id == lattice.lattice_id()
    {
        return Err(admission(
            "candidate_id must be the submitted candidate, distinct from preparation and lattice identities",
        ));
    }
    let frequency = spectrum.frequency_hz;
    let polar = polarizability(lattice, request.permittivity, frequency)?;
    let probes = request.observation_points_m;
    finite_points(probes)?;
    if !(1..=MAX_PROBES).contains(&probes.len()) {
        return Err(admission(format!(
            "PNGF observations require 1-{MAX_PROBES} points"
        )));
    }
    let columns = request.incident.columns();
    if request.incident.points() != lattice.count()
        || request.background.points() != probes.len()
        || request.background.columns() != columns
    {
        return Err(admission(
            "Incident and background fields must contain the same independent complex vector source columns",
        ));
    }
    let requirement = uniform_requirement(
        lattice.count(),
        lattice.shape(),
        probes.len(),
        columns,
        spectrum.precision,
    )?;
    requirement.admit(max_working_bytes)?;
    check_cancel(cancel, "before the iterative volume solve")?;
    let radius = observation_radius(lattice);
    let count = lattice.count();
    let incident = request.incident.values();
    let mut reduced = vec![zero(); count * 3 * columns];
    let mut scatter = vec![zero(); probes.len() * 3 * columns];
    let mut krylov = Vec::with_capacity(columns);
    let mut green = BoundGreen::new(spectrum, lattice, workspace)?;
    for column in 0..columns {
        let source: Vec<Complex64> = (0..3 * count)
            .map(|i| incident[i * columns + column])
            .collect();
        let (x, info) = bicgstab(
            &mut green,
            &polar.alpha,
            &source,
            request.residual_tolerance,
            MAX_ITERATIONS,
            cancel,
        )?;
        for (i, value) in x.iter().enumerate() {
            reduced[i * columns + column] = *value;
        }
        let field = streamed_dyadic(
            probes,
            lattice.positions_m(),
            &x,
            frequency,
            Some(radius),
            cancel,
            "during exterior observations",
        )?;
        for (p, vector) in field.iter().enumerate() {
            for (j, value) in vector.iter().enumerate() {
                scatter[(3 * p + j) * columns + column] = *value;
            }
        }
        krylov.push(info);
    }
    let background = request.background.values();
    let total: Vec<Complex64> = background
        .iter()
        .zip(&scatter)
        .map(|(b, s)| b + s)
        .collect();
    let equation_residual = krylov
        .iter()
        .map(|k| k.true_residual)
        .fold(f64::NEG_INFINITY, f64::max);
    let evidence = UniformEvidence {
        method: METHOD_FFT,
        candidate_id: request.candidate_id.to_string(),
        preparation_id: spectrum.preparation_id.clone(),
        lattice_id: lattice.lattice_id().to_string(),
        phase_convention: "exp(+j omega t)",
        engine: ENGINE_FFT,
        original_engine: ORIGINAL_ENGINE_FFT,
        preparation: "lens-specific vacuum electric dyadic on a uniform lattice, six FFT components; no antenna-bank reuse",
        boundary: "outgoing vacuum Green function, no truncated exterior mesh",
        voxel_count: count,
        active_voxel_count: polar.active_count,
        source_columns: columns,
        frequency_hz: frequency,
        equation_residual,
        equation_scale: polar.equation_scale,
        krylov,
        green_spectrum_dtype: spectrum.precision.dtype(),
        green_spectrum_bytes: spectrum.nbytes(),
        maximum_material_cell_phase: polar.maximum_material_cell_phase,
        lattice_shape: lattice.shape(),
        padded_fft_shape: spectrum.padded,
        observation_operator_reused: false,
        observation_operator_streamed: true,
        native_yee_preparation: false,
        source_basis_solution_reused: false,
        physical_geometry_evaluated: true,
        continuum_validated: false,
        limitations: LIMITATIONS,
        working_requirement: requirement,
    };
    Ok(UniformSolution {
        total_fields: FieldColumns::new(probes.len(), columns, total)?,
        background_fields: request.background.clone(),
        scattered_fields: FieldColumns::new(probes.len(), columns, scatter)?,
        reduced_dipoles: FieldColumns::new(count, columns, reduced)?,
        evidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pngf_dense::electric_dyadic;
    use crate::pngf_lattice::lattice_from_mask;
    use std::cell::Cell;

    const EPS: Complex64 = Complex64::new(2.57, -0.03855);
    const FREQ: f64 = 63e9;
    const BUDGET: usize = 512 * 1024 * 1024;

    fn never() -> bool {
        false
    }
    fn rel(a: &[Complex64], b: &[Complex64]) -> f64 {
        let d = norm(
            a.iter()
                .zip(b)
                .map(|(x, y)| x - y)
                .collect::<Vec<_>>()
                .into_iter(),
        );
        d / norm(b.iter().copied())
    }
    fn values(n: usize, seed: u64) -> Vec<Complex64> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        (0..n).map(|_| Complex64::new(next(), next())).collect()
    }
    fn cube(n: usize, mask: Option<Vec<bool>>, eps: Permittivity, id: &str) -> UniformLattice {
        let side = 3e-4;
        let pitch = side / n as f64;
        let mask = mask.unwrap_or_else(|| vec![true; n * n * n]);
        let o = -side / 2.0 + pitch / 2.0;
        lattice_from_mask(id, &mask, [n, n, n], [pitch; 3], [o; 3], &eps, None).unwrap()
    }
    fn plane(points: &[[f64; 3]]) -> Vec<Complex64> {
        let k = wavenumber(FREQ);
        points
            .iter()
            .flat_map(|p| [Complex64::new(0.0, -k * p[2]).exp(), zero(), zero()])
            .collect()
    }
    fn dense_apply(lattice: &UniformLattice, x: &[Complex64]) -> Vec<Complex64> {
        let p = lattice.positions_m();
        let m = electric_dyadic(p, p, FREQ, true, &never).unwrap();
        let n3 = 3 * p.len();
        (0..n3)
            .map(|r| (0..n3).map(|c| m[r * n3 + c] * x[c]).sum())
            .collect()
    }
    fn prepared(
        lattice: &UniformLattice,
        precision: SpectrumPrecision,
        id: &str,
    ) -> (GreenSpectrum, GreenWorkspace) {
        let spectrum =
            GreenSpectrum::prepare(lattice, FREQ, precision, id, BUDGET, &never).unwrap();
        let workspace = GreenWorkspace::new(&spectrum, BUDGET).unwrap();
        (spectrum, workspace)
    }
    /// Independent dense reference: Gaussian elimination with partial pivoting.
    fn direct_solve(
        lattice: &UniformLattice,
        alpha: &[Complex64],
        e: &[Complex64],
    ) -> Vec<Complex64> {
        let p = lattice.positions_m();
        let g = electric_dyadic(p, p, FREQ, true, &never).unwrap();
        let n = 3 * p.len();
        let mut a: Vec<Complex64> = (0..n * n)
            .map(|i| {
                let unit = if i / n == i % n {
                    Complex64::new(1.0, 0.0)
                } else {
                    zero()
                };
                unit - alpha[i / n / 3] * g[i]
            })
            .collect();
        let mut b: Vec<Complex64> = (0..n).map(|i| alpha[i / 3] * e[i]).collect();
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&i, &j| a[i * n + col].norm().total_cmp(&a[j * n + col].norm()))
                .unwrap();
            for c in 0..n {
                a.swap(col * n + c, pivot * n + c);
            }
            b.swap(col, pivot);
            for row in col + 1..n {
                let f = a[row * n + col] / a[col * n + col];
                for c in col..n {
                    let v = a[col * n + c];
                    a[row * n + c] -= f * v;
                }
                let v = b[col];
                b[row] -= f * v;
            }
        }
        for row in (0..n).rev() {
            let mut sum = b[row];
            for c in row + 1..n {
                sum -= a[row * n + c] * b[c];
            }
            b[row] = sum / a[row * n + row];
        }
        b
    }

    #[test]
    fn three_axis_fft_matches_naive_dft_and_round_trips() {
        let padded = [2, 4, 6];
        let data = values(48, 3);
        let mut work = data.clone();
        let mut planner = FftPlanner::<f64>::new();
        let forward = plan_axes(&mut planner, padded, false);
        let inverse = plan_axes(&mut planner, padded, true);
        let mut line = vec![zero(); line_len(padded)];
        let mut scratch = vec![zero(); scratch_len(&forward).max(scratch_len(&inverse))];
        fft3(
            &mut work,
            padded,
            &forward,
            &mut line,
            &mut scratch,
            None,
            &never,
            "test",
        )
        .unwrap();
        let naive: Vec<Complex64> = (0..48)
            .map(|o| {
                let (u, v, w) = (o / 24, (o / 6) % 4, o % 6);
                (0..48)
                    .map(|i| {
                        let (x, y, z) = (i / 24, (i / 6) % 4, i % 6);
                        let angle = -2.0
                            * PI
                            * ((u * x) as f64 / 2.0 + (v * y) as f64 / 4.0 + (w * z) as f64 / 6.0);
                        data[i] * Complex64::new(0.0, angle).exp()
                    })
                    .sum()
            })
            .collect();
        assert!(rel(&work, &naive) < 1e-14);
        fft3(
            &mut work,
            padded,
            &inverse,
            &mut line,
            &mut scratch,
            Some(1.0 / 48.0),
            &never,
            "test",
        )
        .unwrap();
        assert!(rel(&work, &data) < 1e-14);
    }

    #[test]
    fn one_two_and_rotated_cell_operators_equal_explicit_dyadic_sums() {
        let eps = Permittivity::Uniform(EPS);
        let single =
            lattice_from_mask("one", &[true], [1, 1, 1], [1e-4; 3], [0.0; 3], &eps, None).unwrap();
        let (spectrum, mut ws) = prepared(&single, SpectrumPrecision::Complex128, "prep-one");
        let mut out = vec![zero(); 3];
        spectrum
            .apply(&values(3, 1), &mut out, &mut ws, &never)
            .unwrap();
        assert!(out.iter().all(|z| z.norm() == 0.0), "zero self block");
        let pair = lattice_from_mask(
            "two",
            &[true, true],
            [2, 1, 1],
            [1e-4; 3],
            [0.0; 3],
            &eps,
            None,
        )
        .unwrap();
        let (spectrum, mut ws) = prepared(&pair, SpectrumPrecision::Complex128, "prep-two");
        let x = values(6, 2);
        let mut out = vec![zero(); 6];
        spectrum.apply(&x, &mut out, &mut ws, &never).unwrap();
        // Explicit dyadic: k^2/r (I - nn) + (1/r^3 + jk/r^2)(3nn - I), exp(-jkr)/(4 pi).
        let k = wavenumber(FREQ);
        let r: f64 = 1e-4;
        let phase = Complex64::new(0.0, -k * r).exp() / (4.0 * PI);
        let along = phase * Complex64::new(2.0 / r.powi(3), 2.0 * k / r.powi(2));
        let across = phase
            * (Complex64::new(k * k / r, 0.0) - Complex64::new(1.0 / r.powi(3), k / r.powi(2)));
        let explicit = [
            along * x[3],
            across * x[4],
            across * x[5],
            along * x[0],
            across * x[1],
            across * x[2],
        ];
        assert!(rel(&out, &explicit) < 1e-13);
        let cube3 = cube(3, None, eps.clone(), "cube-3");
        let (spectrum, mut ws) = prepared(&cube3, SpectrumPrecision::Complex128, "prep-cube");
        let x = values(81, 7);
        let mut out = vec![zero(); 81];
        spectrum.apply(&x, &mut out, &mut ws, &never).unwrap();
        assert!(rel(&out, &dense_apply(&cube3, &x)) < 1e-13);
        let (single32, mut ws32) = prepared(&cube3, SpectrumPrecision::Complex64, "prep-cube-32");
        single32.apply(&x, &mut out, &mut ws32, &never).unwrap();
        let error = rel(&out, &dense_apply(&cube3, &x));
        assert!(
            error < 1e-5 && error > 1e-12,
            "complex64 storage is actually single precision: {error}"
        );
        let rotation = crate::planar_weights::rotation_matrix([10.0, -20.0, 35.0]).unwrap();
        let rotated = lattice_from_mask(
            "rot",
            &[true; 12],
            [2, 3, 2],
            [1e-4; 3],
            [1e-4, -2e-4, 3e-4],
            &eps,
            Some(rotation),
        )
        .unwrap();
        let (spectrum, mut ws) = prepared(&rotated, SpectrumPrecision::Complex128, "prep-rot");
        let y = values(36, 9);
        let mut out = vec![zero(); 36];
        spectrum.apply(&y, &mut out, &mut ws, &never).unwrap();
        assert!(rel(&out, &dense_apply(&rotated, &y)) < 1e-13);
    }

    #[test]
    fn mixed_transparent_solve_matches_direct_reference_and_streams_fields() {
        let mut mask = vec![true; 27];
        mask[4] = false;
        mask[22] = false;
        let mut eps_cells = vec![EPS; 25];
        eps_cells[3] = Complex64::new(1.0, 0.0);
        eps_cells[17] = Complex64::new(1.8, -0.2);
        let eps = Permittivity::PerCell(eps_cells);
        let lattice = cube(3, Some(mask), eps.clone(), "mixed");
        let (spectrum, mut ws) = prepared(&lattice, SpectrumPrecision::Complex128, "prep-mixed");
        let probes = [
            [0.0, 0.0, 0.002],
            [0.001, 0.0, 0.003],
            [-0.0005, 0.0007, 0.0025],
        ];
        let first = plane(lattice.positions_m());
        let second: Vec<Complex64> = first
            .iter()
            .map(|z| z * Complex64::new(0.3, -0.8))
            .collect();
        let incident: Vec<Complex64> = first
            .iter()
            .zip(&second)
            .flat_map(|(a, b)| [*a, *b])
            .collect();
        let bare = plane(&probes);
        let background: Vec<Complex64> = bare
            .iter()
            .flat_map(|a| [*a, a * Complex64::new(0.3, -0.8)])
            .collect();
        let incident = FieldColumns::new(25, 2, incident).unwrap();
        let background = FieldColumns::new(3, 2, background).unwrap();
        let request = UniformRequest {
            permittivity: &eps,
            incident: &incident,
            observation_points_m: &probes,
            background: &background,
            candidate_id: "fft-mixed",
            frequency_hz: Some(FREQ),
            residual_tolerance: RESIDUAL_TOLERANCE,
        };
        let solution =
            solve_uniform(&lattice, &spectrum, &mut ws, &request, BUDGET, &never).unwrap();
        let polar = polarizability(&lattice, &eps, FREQ).unwrap();
        assert_eq!(polar.active_count, 24);
        let reference = direct_solve(&lattice, &polar.alpha, &first);
        let solved: Vec<Complex64> = (0..75)
            .map(|i| solution.reduced_dipoles.values()[2 * i])
            .collect();
        assert!(rel(&solved, &reference) < 1e-8);
        assert!(
            (0..3).all(|j| solution.reduced_dipoles.get(3, j, 0) == Some(zero())),
            "inactive identity row"
        );
        let scattered = streamed_dyadic(
            &probes,
            lattice.positions_m(),
            &reference,
            FREQ,
            None,
            &never,
            "test",
        )
        .unwrap();
        let expected: Vec<Complex64> = scattered
            .iter()
            .flatten()
            .zip(&bare)
            .map(|(s, b)| s + b)
            .collect();
        let total: Vec<Complex64> = (0..9)
            .map(|i| solution.total_fields.values()[2 * i])
            .collect();
        assert!(rel(&total, &expected) < 1e-9);
        for ((t, b), s) in solution
            .total_fields
            .values()
            .iter()
            .zip(solution.background_fields.values())
            .zip(solution.scattered_fields.values())
        {
            assert_eq!(*t, b + s);
        }
        let evidence = &solution.evidence;
        assert!(evidence.equation_residual <= 1e-10 && evidence.krylov.len() == 2);
        assert_eq!(
            (
                evidence.voxel_count,
                evidence.active_voxel_count,
                evidence.source_columns
            ),
            (25, 24, 2)
        );
        assert_eq!(evidence.candidate_id, "fft-mixed");
        assert!(
            !evidence.native_yee_preparation
                && !evidence.continuum_validated
                && !evidence.source_basis_solution_reused
        );
        assert!(
            evidence
                .krylov
                .iter()
                .all(|k| k.true_residual <= 1e-10 && k.iterations > 0)
        );
    }

    #[test]
    fn nonconvergence_all_transparent_and_breakdown_fail_closed() {
        let lattice = cube(3, None, Permittivity::Uniform(EPS), "cube-nc");
        let (spectrum, mut ws) = prepared(&lattice, SpectrumPrecision::Complex128, "prep-nc");
        let polar = polarizability(&lattice, &Permittivity::Uniform(EPS), FREQ).unwrap();
        let mut green = BoundGreen::new(&spectrum, &lattice, &mut ws).unwrap();
        let error = bicgstab(
            &mut green,
            &polar.alpha,
            &plane(lattice.positions_m()),
            1e-14,
            1,
            &never,
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::NativeFailure);
        assert!(
            error.message.contains("declared tolerance is 1.0e-14"),
            "{}",
            error.message
        );
        // Original behavior: all-transparent cells give rho == 0 at once, no
        // convergence flag, and therefore a numerical failure (not a success).
        let air = polarizability(
            &lattice,
            &Permittivity::Uniform(Complex64::new(1.0, 0.0)),
            FREQ,
        )
        .unwrap();
        assert_eq!(air.active_count, 0);
        let error = bicgstab(
            &mut green,
            &air.alpha,
            &plane(lattice.positions_m()),
            RESIDUAL_TOLERANCE,
            MAX_ITERATIONS,
            &never,
        )
        .unwrap_err();
        assert!(
            error.message.contains("after 0 BiCGSTAB iterations"),
            "{}",
            error.message
        );
        // A zero incident field breaks down the same way.
        let error = bicgstab(
            &mut green,
            &polar.alpha,
            &vec![zero(); 81],
            RESIDUAL_TOLERANCE,
            MAX_ITERATIONS,
            &never,
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::NativeFailure);
        assert!(
            bicgstab(
                &mut green,
                &polar.alpha,
                &plane(lattice.positions_m()),
                1e-9,
                10,
                &never
            )
            .is_err(),
            "no relaxation"
        );
    }

    #[test]
    fn stale_preparation_frequency_identity_material_and_observation_refusals() {
        let eps = Permittivity::Uniform(EPS);
        let a = cube(2, None, eps.clone(), "lattice-a");
        let b = cube(2, None, eps.clone(), "lattice-b");
        let (spectrum, mut ws) = prepared(&a, SpectrumPrecision::Complex128, "prep-a");
        let incident = FieldColumns::new(8, 1, plane(a.positions_m())).unwrap();
        let probes = [[0.0, 0.0, 0.002]];
        let background = FieldColumns::new(1, 1, plane(&probes)).unwrap();
        let mut request = UniformRequest {
            permittivity: &eps,
            incident: &incident,
            observation_points_m: &probes,
            background: &background,
            candidate_id: "candidate-a",
            frequency_hz: Some(FREQ),
            residual_tolerance: RESIDUAL_TOLERANCE,
        };
        let stale = solve_uniform(&b, &spectrum, &mut ws, &request, BUDGET, &never).unwrap_err();
        assert_eq!(stale.code, ErrorCode::OwnershipMismatch);
        request.frequency_hz = Some(FREQ + 1.0);
        assert_eq!(
            solve_uniform(&a, &spectrum, &mut ws, &request, BUDGET, &never)
                .unwrap_err()
                .code,
            ErrorCode::OwnershipMismatch
        );
        request.frequency_hz = None;
        request.candidate_id = "prep-a";
        assert!(solve_uniform(&a, &spectrum, &mut ws, &request, BUDGET, &never).is_err());
        request.candidate_id = "candidate-a";
        let (other, _) = prepared(&a, SpectrumPrecision::Complex128, "prep-other");
        let mut foreign = GreenWorkspace::new(&other, BUDGET).unwrap();
        assert_eq!(
            solve_uniform(&a, &spectrum, &mut foreign, &request, BUDGET, &never)
                .unwrap_err()
                .code,
            ErrorCode::OwnershipMismatch
        );
        let inside = [[
            a.positions_m()[0][0],
            a.positions_m()[0][1],
            a.positions_m()[0][2] + 1e-6,
        ]];
        let inside_request = UniformRequest {
            observation_points_m: &inside,
            ..request
        };
        let error =
            solve_uniform(&a, &spectrum, &mut ws, &inside_request, BUDGET, &never).unwrap_err();
        assert!(error.message.contains("intersect volume cells"));
        let metal = Permittivity::Uniform(Complex64::new(4.5, 0.0));
        assert!(polarizability(&a, &metal, FREQ).is_err());
        let coarse = lattice_from_mask(
            "coarse",
            &[true],
            [1, 1, 1],
            [2e-3; 3],
            [0.0; 3],
            &eps,
            None,
        )
        .unwrap();
        let error = polarizability(&coarse, &eps, FREQ).unwrap_err();
        assert!(error.message.contains("exceeds 0.5"), "{}", error.message);
        assert!(solve_uniform(&a, &spectrum, &mut ws, &request, BUDGET, &never).is_ok());
    }

    #[test]
    fn finite_budget_and_cancellation_refuse_before_or_during_work() {
        let eps = Permittivity::Uniform(EPS);
        let lattice = cube(3, None, eps.clone(), "cube-budget");
        let requirement =
            uniform_requirement(27, [3, 3, 3], 1, 1, SpectrumPrecision::Complex128).unwrap();
        assert_eq!(requirement.term("green_spectrum"), Some(6 * 216 * 16));
        assert_eq!(requirement.padded_points, 216);
        let small = GreenSpectrum::prepare(
            &lattice,
            FREQ,
            SpectrumPrecision::Complex128,
            "prep-small",
            1024,
            &never,
        )
        .unwrap_err();
        assert_eq!(small.code, ErrorCode::ResourceUnavailable);
        assert!(requirement.admit(requirement.peak_bytes).is_ok());
        assert_eq!(
            requirement
                .admit(requirement.peak_bytes - 1)
                .unwrap_err()
                .code,
            ErrorCode::ResourceUnavailable
        );
        assert!(
            uniform_requirement(1, [1 << 21, 1, 1], 1, 1, SpectrumPrecision::Complex128).is_err()
        );
        let cancelled = GreenSpectrum::prepare(
            &lattice,
            FREQ,
            SpectrumPrecision::Complex128,
            "prep-c",
            BUDGET,
            &|| true,
        )
        .unwrap_err();
        assert_eq!(cancelled.code, ErrorCode::Cancelled);
        let (spectrum, mut ws) = prepared(&lattice, SpectrumPrecision::Complex128, "prep-c2");
        let calls = Cell::new(0usize);
        let later = || {
            calls.set(calls.get() + 1);
            calls.get() > 40
        };
        let incident = FieldColumns::new(27, 1, plane(lattice.positions_m())).unwrap();
        let probes = [[0.0, 0.0, 0.002]];
        let background = FieldColumns::new(1, 1, plane(&probes)).unwrap();
        let request = UniformRequest {
            permittivity: &eps,
            incident: &incident,
            observation_points_m: &probes,
            background: &background,
            candidate_id: "candidate-c",
            frequency_hz: None,
            residual_tolerance: RESIDUAL_TOLERANCE,
        };
        let error =
            solve_uniform(&lattice, &spectrum, &mut ws, &request, BUDGET, &later).unwrap_err();
        assert_eq!(error.code, ErrorCode::Cancelled);
        let tight =
            solve_uniform(&lattice, &spectrum, &mut ws, &request, 4096, &never).unwrap_err();
        assert_eq!(tight.code, ErrorCode::ResourceUnavailable);
    }
}
