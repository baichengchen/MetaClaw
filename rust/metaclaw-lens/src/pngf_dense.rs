//! Dense dielectric discrete-dipole PNGF path.
//!
//! Port of `electric_dyadic`, `prepare_bank` and `solve_volume` from
//! python/metaclaw_solvers/lens/pngf.py, plus the active-block algebra of
//! python/metaclaw_solvers/pngf_gpu/engine.py that this path actually uses.
//! SI units, exp(+j omega t), outgoing exp(-j k r), passive Im(eps) <= 0.
//! Unknowns are p/epsilon0 [V m^2]; radiatively corrected Clausius--Mossotti
//! cells solve (G - diag(1/alpha)) p = -E_incident on active cells only.
//!
//! This is the existing experimental dielectric volume model: no conductor,
//! PEC, anisotropic or magnetic material, no H probes, no Yee/FDFD
//! preparation and no continuum qualification. It is neither the Yee antenna
//! PNGF nor finite-copper HARP. The uniform-lattice FFT fallback and the
//! shared `evaluate_fields` caller are separate follow-on owners.
//!
//! Boundaries stay visible: [`DielectricBank::prepare`] assembles the vacuum
//! dyadic, [`assemble_active_block`] forms the scaled active equation,
//! [`DirectFactor`] owns the pivoted LU, [`ActiveFactor::solve`] applies it to
//! every source column with the original residual gate, and [`observe`]
//! streams exterior observations in 128-point blocks.
//!
//! Reuse is explicit and fresh-only by default. No cache owner exists here:
//! [`solve_volume`] always factors; [`solve_volume_with_factor`] reuses one
//! caller-held factor only for the identical bank and exact permittivity and
//! refuses a fresh-solution request. Solved dipoles are never reused, and a
//! candidate identity is never stored in a bank or factor.
use metaclaw_contracts::{ApiError, ErrorCode};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::f64::consts::PI;

type Result<T> = std::result::Result<T, ApiError>;
/// Cooperative cancellation; checked inside assembly, factor and observation loops.
pub type Cancel<'a> = &'a dyn Fn() -> bool;

pub const C0: f64 = 299_792_458.0;
pub const EPS0: f64 = 8.854_187_812_8e-12;
pub const MAX_VOXELS: usize = 384;
pub const MAX_PROBES: usize = 16_384;
pub const MAX_MATERIAL_CELL_PHASE: f64 = 0.5;
pub const MAX_BANK_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_CACHE_BYTES: u64 = 64 * 1024 * 1024;
pub const METHOD: &str = "experimental_pngf_dielectric_discrete_dipole";
/// Engine relative residual for complex128, `||Ax-b|| / (||Ax|| + ||b||)`.
pub const RESIDUAL_TOLERANCE: f64 = 1e-10;
/// Observers per streamed exterior observation block (original 128).
pub const OBSERVATION_BLOCK: usize = 128;
pub const ENGINE: &str =
    "metaclaw_lens::pngf_dense::DirectFactor (safe Rust partial-pivot LU, complex128)";
pub const ORIGINAL_ENGINE: &str = "metaclaw_solvers.pngf_gpu.engine.PngfEngine";
const IMPLEMENTATION_OWNER: &str = "rust/metaclaw-lens/src/pngf_dense.rs";
const MAX_UPDATE_RANK: u64 = 128;
const MAX_IDENTITY_CHARS: usize = 256;
const LIMITATIONS: [&str; 4] = [
    "Clausius-Mossotti volume discretization requires mesh convergence for each design",
    "No conductor, substrate, wave port, anisotropic or magnetic material support",
    "No native Yee/FDFD or measured lens correlation; E probes only, no H probes",
    "Source model and uncalibrated normalization remain those of the submitted aperture",
];

fn admission(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}
fn numerical(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::NativeFailure, message)
}
fn cancelled(message: &str) -> ApiError {
    ApiError::new(ErrorCode::Cancelled, message)
}
fn ownership(message: &str) -> ApiError {
    ApiError::new(ErrorCode::OwnershipMismatch, message)
}
fn check_cancel(cancel: Cancel, message: &str) -> Result<()> {
    if cancel() { Err(cancelled(message)) } else { Ok(()) }
}

fn zero() -> Complex64 {
    Complex64::new(0.0, 0.0)
}
fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
/// LAPACK `izamax` pivot magnitude, |re| + |im|.
fn cabs1(z: Complex64) -> f64 {
    z.re.abs() + z.im.abs()
}
fn difference(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn norm3(r: [f64; 3]) -> f64 {
    (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt()
}
fn finite_points(points: &[[f64; 3]]) -> Result<()> {
    if points.iter().flatten().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(admission("All solver inputs must be finite"))
    }
}
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
fn same_point_bits(a: &[[f64; 3]], b: &[[f64; 3]]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_bits(x, y))
}
fn same_complex_bits(a: &[Complex64], b: &[Complex64]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()
        })
}
fn broadcast<T: Copy>(values: &[T], count: usize, name: &str) -> Result<Vec<T>> {
    match values {
        [single] => Ok(vec![*single; count]),
        _ if values.len() == count => Ok(values.to_vec()),
        _ => Err(admission(format!(
            "{name} must contain one value or one value per volume cell"
        ))),
    }
}
fn identity<'a>(value: &'a str, name: &str) -> Result<&'a str> {
    if value.is_empty()
        || value.chars().count() > MAX_IDENTITY_CHARS
        || value.chars().any(char::is_control)
    {
        return Err(admission(format!(
            "{name} must be a nonempty identity of at most {MAX_IDENTITY_CHARS} characters without control characters"
        )));
    }
    Ok(value)
}

/// NumPy 1.26 complex128 `true_divide` (Smith's algorithm). The original
/// divides complex arrays this way, including complex-by-real scaling.
pub(crate) fn numpy_divide(a: Complex64, b: Complex64) -> Complex64 {
    let (real_abs, imag_abs) = (b.re.abs(), b.im.abs());
    if real_abs >= imag_abs {
        if real_abs == 0.0 && imag_abs == 0.0 {
            return Complex64::new(a.re / real_abs, a.im / real_abs);
        }
        let ratio = b.im / b.re;
        let scale = 1.0 / (b.re + b.im * ratio);
        Complex64::new((a.re + a.im * ratio) * scale, (a.im - a.re * ratio) * scale)
    } else {
        let ratio = b.re / b.im;
        let scale = 1.0 / (b.im + b.re * ratio);
        Complex64::new((a.re * ratio + a.im) * scale, (a.im * ratio - a.re) * scale)
    }
}

/// Python `format(value, ".{digits}g")` for finite values, used in messages.
pub(crate) fn general_format(value: f64, digits: usize) -> String {
    if value == 0.0 || !value.is_finite() {
        return format!("{value}");
    }
    let digits = digits.max(1);
    let scientific = format!("{:.*e}", digits - 1, value);
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let Ok(exponent) = exponent.parse::<i32>() else {
        return scientific;
    };
    let strip = |text: &str| -> String {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text.to_string()
        }
    };
    let precision = i32::try_from(digits).unwrap_or(i32::MAX);
    if exponent < -4 || exponent >= precision {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa), exponent.unsigned_abs())
    } else {
        let decimals = usize::try_from(precision - 1 - exponent).unwrap_or(0);
        strip(&format!("{:.*}", decimals, value))
    }
}

/// Free-space wavenumber `2 pi f / c0` in the original evaluation order.
pub fn wavenumber(frequency_hz: f64) -> f64 {
    2.0 * PI * frequency_hz / C0
}

/// Original preparation estimate `16 (12 (3N)^2 + 12 (3N))` bytes.
pub fn dense_estimate_bytes(count: usize) -> Option<u64> {
    let unknowns = u64::try_from(count).ok()?.checked_mul(3)?;
    let square = unknowns.checked_mul(unknowns)?.checked_mul(12)?;
    square.checked_add(unknowns.checked_mul(12)?)?.checked_mul(16)
}

/// `PngfEngine.estimated_peak_bytes(1, n, 16, 3, min(128, n))`.
fn engine_peak_bytes(dofs: u64) -> Option<u64> {
    let rank = dofs.min(MAX_UPDATE_RANK);
    let terms = dofs
        .checked_mul(dofs)?
        .checked_mul(8)?
        .checked_add(dofs.checked_mul(rank)?.checked_mul(5)?)?
        .checked_add(dofs.checked_mul(15)?)?
        .checked_add(dofs.checked_mul(8)?)?;
    terms.checked_mul(16)
}

/// One 3x3 vacuum dyadic block mapping p/epsilon0 at `source` to E at `observer`.
fn dyadic_block(observer: &[f64; 3], source: &[f64; 3], k: f64) -> [[Complex64; 3]; 3] {
    let r = difference(observer, source);
    let distance = norm3(r);
    let normal = [r[0] / distance, r[1] / distance, r[2] / distance];
    let kr = k * distance;
    let factor = Complex64::new(0.0, -kr).exp() / (4.0 * PI * distance.powf(3.0));
    let near = Complex64::new(kr * kr - 1.0, -kr);
    let radiative = Complex64::new(-(kr * kr) + 3.0, 3.0 * kr);
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let identity = if a == b { near } else { zero() };
            factor * (identity + radiative * normal[a] * normal[b])
        })
    })
}

/// Original `electric_dyadic`: row-major `[3 O, 3 S]`, row `3o+a`, column `3s+b`.
///
/// Includes radiative, induction and electrostatic terms; no far-field fit.
/// `self_diagonal` requires the identical catalogue and zeroes only its
/// diagonal blocks; every other coincident pair is rejected as singular.
pub fn electric_dyadic(
    observers_m: &[[f64; 3]],
    sources_m: &[[f64; 3]],
    frequency_hz: f64,
    self_diagonal: bool,
    cancel: Cancel,
) -> Result<Vec<Complex64>> {
    finite_points(observers_m)?;
    finite_points(sources_m)?;
    if !frequency_hz.is_finite() {
        return Err(admission("All solver inputs must be finite"));
    }
    if self_diagonal && observers_m != sources_m {
        return Err(admission(
            "Self-term treatment requires the same physical catalogue",
        ));
    }
    let rows = observers_m.len().checked_mul(3);
    let columns = sources_m.len().checked_mul(3);
    let entries = rows.zip(columns).and_then(|(r, c)| r.checked_mul(c));
    let bytes = entries
        .and_then(|n| u64::try_from(n).ok())
        .and_then(|n| n.checked_mul(16));
    let (Some(columns), Some(entries), Some(bytes)) = (columns, entries, bytes) else {
        return Err(admission("Dense dyadic block size overflows"));
    };
    if bytes > MAX_BANK_BYTES {
        return Err(admission(format!(
            "Dense dyadic block requires {bytes} bytes, above the {MAX_BANK_BYTES}-byte dense solver cap"
        )));
    }
    for (o, observer) in observers_m.iter().enumerate() {
        for (s, source) in sources_m.iter().enumerate() {
            if !(self_diagonal && o == s) && norm3(difference(observer, source)) <= 0.0 {
                return Err(admission(
                    "Coincident source and field locations are singular",
                ));
            }
        }
    }
    let k = wavenumber(frequency_hz);
    let mut out = vec![zero(); entries];
    for (o, observer) in observers_m.iter().enumerate() {
        check_cancel(cancel, "Lens evaluation cancelled during dyadic assembly")?;
        for (s, source) in sources_m.iter().enumerate() {
            if self_diagonal && o == s {
                continue;
            }
            let block = dyadic_block(observer, source, k);
            for (a, row) in block.iter().enumerate() {
                let start = (3 * o + a) * columns + 3 * s;
                out[start..start + 3].copy_from_slice(row);
            }
        }
    }
    Ok(out)
}

/// Complex vector field columns, row-major `[points, 3, columns]`.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldColumns {
    points: usize,
    columns: usize,
    values: Vec<Complex64>,
}

impl FieldColumns {
    /// Every value must be finite; at least one independent column is required.
    pub fn new(points: usize, columns: usize, values: Vec<Complex64>) -> Result<Self> {
        let expected = points.checked_mul(3).and_then(|n| n.checked_mul(columns));
        if columns < 1 || expected != Some(values.len()) {
            return Err(admission(
                "Field columns must have shape [points, 3, columns] with at least one column",
            ));
        }
        if !values.iter().all(|z| finite(*z)) {
            return Err(admission("All solver inputs must be finite"));
        }
        Ok(Self { points, columns, values })
    }
    /// One column from `[points, 3]` vectors, like the original 2-D input.
    pub fn from_vectors(vectors: &[[Complex64; 3]]) -> Result<Self> {
        Self::new(vectors.len(), 1, vectors.iter().flatten().copied().collect())
    }
    fn zeros(points: usize, columns: usize) -> Result<Self> {
        let length = points
            .checked_mul(3)
            .and_then(|n| n.checked_mul(columns))
            .ok_or_else(|| admission("Field column size overflows"))?;
        Ok(Self { points, columns, values: vec![zero(); length] })
    }
    pub fn points(&self) -> usize {
        self.points
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn values(&self) -> &[Complex64] {
        &self.values
    }
    pub fn into_values(self) -> Vec<Complex64> {
        self.values
    }
    pub fn get(&self, point: usize, component: usize, column: usize) -> Option<Complex64> {
        if point >= self.points || component >= 3 || column >= self.columns {
            return None;
        }
        self.values.get((point * 3 + component) * self.columns + column).copied()
    }
}

/// Lens-specific vacuum bank: positions, volumes, frequency and the full
/// mutual `3N x 3N` dyadic with zero self blocks. Only [`Self::prepare`]
/// constructs it, from physical cells; no driven-response or external matrix.
#[derive(Debug, Clone)]
pub struct DielectricBank {
    preparation_id: String,
    positions_m: Vec<[f64; 3]>,
    volumes_m3: Vec<f64>,
    frequency_hz: f64,
    green: Vec<Complex64>,
    estimate_bytes: u64,
}

impl DielectricBank {
    /// Original `prepare_bank` admission and assembly. The caller supplies a
    /// unique preparation identity; this crate never invents or reuses one.
    /// `volumes_m3` holds one value (broadcast) or one value per cell.
    pub fn prepare(
        preparation_id: &str,
        positions_m: &[[f64; 3]],
        volumes_m3: &[f64],
        frequency_hz: f64,
        memory_budget_bytes: u64,
        cancel: Cancel,
    ) -> Result<Self> {
        let preparation_id = identity(preparation_id, "preparation_id")?.to_string();
        finite_points(positions_m)?;
        if !volumes_m3.iter().all(|v| v.is_finite()) {
            return Err(admission("All solver inputs must be finite"));
        }
        let count = positions_m.len();
        let volumes = broadcast(volumes_m3, count, "volumes_m3")?;
        if !(frequency_hz.is_finite() && frequency_hz > 0.0 && frequency_hz <= 1e12) {
            return Err(admission("Frequency must be finite and in (0, 1 THz]"));
        }
        if !(1..=MAX_VOXELS).contains(&count) {
            return Err(admission(format!(
                "PNGF dielectric budget admits 1–{MAX_VOXELS} voxels; requested {count}. No geometry was reduced."
            )));
        }
        if volumes.iter().any(|v| *v <= 0.0) {
            return Err(admission("All volume cells must have positive physical volume"));
        }
        let estimate = dense_estimate_bytes(count)
            .ok_or_else(|| admission("PNGF preparation size overflows"))?;
        if estimate > MAX_BANK_BYTES
            || estimate.saturating_add(MAX_CACHE_BYTES) > memory_budget_bytes
        {
            return Err(admission(format!(
                "PNGF preparation requires approximately {estimate} bytes, above the supplied memory budget"
            )));
        }
        let roots: Vec<f64> = volumes.iter().map(|v| v.cbrt()).collect();
        for index in 0..count.saturating_sub(1) {
            check_cancel(cancel, "Lens evaluation cancelled during bank preparation")?;
            let center = &positions_m[index];
            for other in index + 1..count {
                let distance = norm3(difference(&positions_m[other], center));
                if distance < 0.999_999 * 0.5 * (roots[other] + roots[index]) {
                    return Err(admission(
                        "Volume cells overlap; refine or separate physical lenses",
                    ));
                }
            }
        }
        let green = electric_dyadic(positions_m, positions_m, frequency_hz, true, cancel)?;
        Ok(Self {
            preparation_id,
            positions_m: positions_m.to_vec(),
            volumes_m3: volumes,
            frequency_hz,
            green,
            estimate_bytes: estimate,
        })
    }
    pub fn preparation_id(&self) -> &str {
        &self.preparation_id
    }
    pub fn positions_m(&self) -> &[[f64; 3]] {
        &self.positions_m
    }
    pub fn volumes_m3(&self) -> &[f64] {
        &self.volumes_m3
    }
    pub fn frequency_hz(&self) -> f64 {
        self.frequency_hz
    }
    pub fn count(&self) -> usize {
        self.positions_m.len()
    }
    /// Row-major `[3N, 3N]` vacuum dyadic with zero self blocks.
    pub fn green(&self) -> &[Complex64] {
        &self.green
    }
    pub fn estimate_bytes(&self) -> u64 {
        self.estimate_bytes
    }
    /// Original cache accounting: dyadic, position and volume bytes.
    pub fn resident_bytes(&self) -> u64 {
        let green = self.green.len().saturating_mul(16);
        let cells = self.positions_m.len().saturating_mul(24 + 8);
        u64::try_from(green.saturating_add(cells)).unwrap_or(u64::MAX)
    }
    /// Exact-value physical key (bitwise, no hash): same cells and frequency.
    pub fn matches(&self, positions_m: &[[f64; 3]], volumes_m3: &[f64], frequency_hz: f64) -> bool {
        self.frequency_hz.to_bits() == frequency_hz.to_bits()
            && same_point_bits(&self.positions_m, positions_m)
            && same_bits(&self.volumes_m3, volumes_m3)
    }
}

/// Original `solve_volume` material admission: per-cell permittivity and the
/// maximum material cell phase `k cbrt(V) |sqrt(eps)|`.
pub fn admit_material(bank: &DielectricBank, permittivity: &[Complex64]) -> Result<(Vec<Complex64>, f64)> {
    if !permittivity.iter().all(|z| finite(*z)) {
        return Err(admission("All solver inputs must be finite"));
    }
    let eps = broadcast(permittivity, bank.count(), "relative_permittivity")?;
    if eps.iter().any(|e| {
        e.re < 1.0 || e.re > 4.0 || e.im > 0.0 || e.im < -1.0 || (*e - 1.0).norm() > 3.0
    }) {
        return Err(admission(
            "PNGF volume path supports passive nonmagnetic dielectrics: 1<=Re(epsilon)<=4, -1<=Im(epsilon)<=0; no metal/PEC",
        ));
    }
    let k = wavenumber(bank.frequency_hz);
    let phase = bank
        .volumes_m3
        .iter()
        .zip(&eps)
        .map(|(v, e)| k * v.cbrt() * e.sqrt().norm())
        .fold(f64::NEG_INFINITY, f64::max);
    if phase > MAX_MATERIAL_CELL_PHASE * (1.0 + 1e-12) {
        return Err(admission(format!(
            "Material cell phase {} exceeds 0.5; explicitly refine the volume mesh",
            general_format(phase, 4)
        )));
    }
    Ok((eps, phase))
}

/// Partial-pivot LU `P A = L U` of a dense row-major complex matrix.
/// `row_permutation[i]` is the original row at factor row `i`. Pivots use the
/// LAPACK |re|+|im| rule; an exactly zero pivot is singular. No condition
/// threshold is invented: ill-conditioning fails through nonfinite values or
/// the caller's original equation residual gate.
#[derive(Debug, Clone)]
pub struct DirectFactor {
    order: usize,
    lu: Vec<Complex64>,
    row_permutation: Vec<usize>,
    minimum_pivot: f64,
    maximum_pivot: f64,
}

impl DirectFactor {
    pub fn factor(matrix: Vec<Complex64>, order: usize, cancel: Cancel) -> Result<Self> {
        let entries = order.checked_mul(order);
        let bytes = entries
            .and_then(|n| u64::try_from(n).ok())
            .and_then(|n| n.checked_mul(16));
        if entries != Some(matrix.len()) || !matches!(bytes, Some(b) if b <= MAX_BANK_BYTES) {
            return Err(admission(
                "Direct factor requires a bounded square row-major matrix",
            ));
        }
        if !matrix.iter().all(|z| finite(*z)) {
            return Err(admission("Direct factor input must be finite"));
        }
        let mut lu = matrix;
        let mut row_permutation: Vec<usize> = (0..order).collect();
        let (mut minimum_pivot, mut maximum_pivot) = (f64::INFINITY, 0.0f64);
        for k in 0..order {
            check_cancel(cancel, "Lens evaluation cancelled during factorization")?;
            let mut pivot_row = k;
            let mut best = cabs1(lu[k * order + k]);
            for row in k + 1..order {
                let candidate = cabs1(lu[row * order + k]);
                if candidate > best {
                    best = candidate;
                    pivot_row = row;
                }
            }
            if !best.is_finite() {
                return Err(numerical("nonfinite PNGF factorization"));
            }
            if best <= 0.0 {
                return Err(numerical("singular PNGF system"));
            }
            if pivot_row != k {
                let (upper, lower) = lu.split_at_mut(pivot_row * order);
                upper[k * order..(k + 1) * order].swap_with_slice(&mut lower[..order]);
                row_permutation.swap(k, pivot_row);
            }
            let pivot = lu[k * order + k];
            minimum_pivot = minimum_pivot.min(pivot.norm());
            maximum_pivot = maximum_pivot.max(pivot.norm());
            let (head, tail) = lu.split_at_mut((k + 1) * order);
            let pivot_values = &head[k * order + k + 1..(k + 1) * order];
            for row in tail.chunks_exact_mut(order) {
                let multiplier = row[k] / pivot;
                row[k] = multiplier;
                if multiplier != zero() {
                    for (value, &upper) in row[k + 1..].iter_mut().zip(pivot_values) {
                        *value -= multiplier * upper;
                    }
                }
            }
        }
        if order == 0 {
            minimum_pivot = 0.0;
        }
        Ok(Self { order, lu, row_permutation, minimum_pivot, maximum_pivot })
    }

    /// Solves every row-major `[order, columns]` right-hand side column.
    pub fn solve(&self, rhs: &[Complex64], columns: usize, cancel: Cancel) -> Result<Vec<Complex64>> {
        let n = self.order;
        if columns < 1 || n.checked_mul(columns) != Some(rhs.len()) {
            return Err(admission(
                "Right-hand side must be row-major [order, columns] with at least one column",
            ));
        }
        let mut x = vec![zero(); rhs.len()];
        for (row, &original) in self.row_permutation.iter().enumerate() {
            x[row * columns..(row + 1) * columns]
                .copy_from_slice(&rhs[original * columns..(original + 1) * columns]);
        }
        for i in 0..n {
            if i % 64 == 0 {
                check_cancel(cancel, "Lens evaluation cancelled during direct solve")?;
            }
            let (done, rest) = x.split_at_mut(i * columns);
            let target = &mut rest[..columns];
            for j in 0..i {
                let lower = self.lu[i * n + j];
                if lower != zero() {
                    for (t, &s) in target.iter_mut().zip(&done[j * columns..(j + 1) * columns]) {
                        *t -= lower * s;
                    }
                }
            }
        }
        for i in (0..n).rev() {
            if i % 64 == 0 {
                check_cancel(cancel, "Lens evaluation cancelled during direct solve")?;
            }
            let (head, rest) = x.split_at_mut((i + 1) * columns);
            let target = &mut head[i * columns..];
            for j in i + 1..n {
                let upper = self.lu[i * n + j];
                if upper != zero() {
                    let source = &rest[(j - i - 1) * columns..(j - i) * columns];
                    for (t, &s) in target.iter_mut().zip(source) {
                        *t -= upper * s;
                    }
                }
            }
            let pivot = self.lu[i * n + i];
            for t in target.iter_mut() {
                *t /= pivot;
            }
        }
        if !x.iter().all(|z| finite(*z)) {
            return Err(numerical("nonfinite PNGF solution"));
        }
        Ok(x)
    }
    pub fn order(&self) -> usize {
        self.order
    }
    pub fn row_permutation(&self) -> &[usize] {
        &self.row_permutation
    }
    pub fn pivot_magnitude_range(&self) -> (f64, f64) {
        (self.minimum_pivot, self.maximum_pivot)
    }
}

/// Scaled active equation `A = (G - diag(1/alpha)) / s` restricted to active
/// rows/columns. `s = max(max|1/alpha|, 1)` normalizes without changing the
/// solution, exactly as the original.
#[derive(Debug, Clone)]
pub struct ActiveBlock {
    /// Active component indices `3 cell + axis`, ascending.
    pub components: Vec<usize>,
    /// `1/alpha_CM + j k^3/(6 pi)` for each active component.
    pub inverse_alpha: Vec<Complex64>,
    pub equation_scale: f64,
    /// Row-major `[m, m]` scaled active block.
    pub matrix: Vec<Complex64>,
}

fn scaled_entry(
    bank: &DielectricBank,
    row: usize,
    column: usize,
    diagonal: Option<Complex64>,
    scale: f64,
) -> Complex64 {
    let mut value = bank.green[row * 3 * bank.count() + column];
    if let Some(inverse_alpha) = diagonal {
        value -= inverse_alpha;
    }
    numpy_divide(value, Complex64::new(scale, 0.0))
}

/// Matrix assembly boundary: radiation-reaction CM polarizabilities of active
/// cells (`eps != 1`), then the scaled active block. The original engine's
/// finite and peak-byte checks are applied before factorization.
pub fn assemble_active_block(bank: &DielectricBank, permittivity: &[Complex64], cancel: Cancel) -> Result<ActiveBlock> {
    if permittivity.len() != bank.count() {
        return Err(admission("relative_permittivity must contain one value per volume cell"));
    }
    let k = wavenumber(bank.frequency_hz);
    let reaction = Complex64::new(0.0, k.powf(3.0) / (6.0 * PI));
    let mut components = Vec::new();
    let mut inverse_alpha = Vec::new();
    for (cell, (eps, volume)) in permittivity.iter().zip(&bank.volumes_m3).enumerate() {
        if *eps == Complex64::new(1.0, 0.0) {
            continue;
        }
        let alpha = numpy_divide((*eps - 1.0) * (3.0 * volume), *eps + 2.0);
        let inverse = numpy_divide(Complex64::new(1.0, 0.0), alpha) + reaction;
        for axis in 0..3 {
            components.push(3 * cell + axis);
            inverse_alpha.push(inverse);
        }
    }
    let equation_scale = inverse_alpha.iter().map(|z| z.norm()).fold(1.0f64, f64::max);
    let m = components.len();
    let dofs = u64::try_from(3 * bank.count()).unwrap_or(u64::MAX);
    let peak = engine_peak_bytes(dofs).unwrap_or(u64::MAX);
    let mut matrix = Vec::with_capacity(m * m);
    for (r, &row) in components.iter().enumerate() {
        check_cancel(cancel, "Lens evaluation cancelled during active-block assembly")?;
        for (c, &column) in components.iter().enumerate() {
            let diagonal = (r == c).then(|| inverse_alpha[r]);
            matrix.push(scaled_entry(bank, row, column, diagonal, equation_scale));
        }
    }
    if !equation_scale.is_finite() || !matrix.iter().all(|z| finite(*z)) {
        return Err(admission("green contains nonfinite entries"));
    }
    if peak > MAX_BANK_BYTES {
        return Err(admission(format!(
            "estimated internal peak {peak} bytes exceeds memory budget {MAX_BANK_BYTES}"
        )));
    }
    Ok(ActiveBlock { components, inverse_alpha, equation_scale, matrix })
}

/// Solved source columns: dipoles `[N, 3, S]` (inactive cells exactly zero)
/// and per-column original residuals.
#[derive(Debug, Clone)]
pub struct DipoleColumns {
    pub dipoles: FieldColumns,
    pub column_residuals: Vec<f64>,
    pub equation_residual: f64,
}

/// Reusable factor for one bank preparation and one exact permittivity vector.
/// It never stores a candidate identity or solved columns.
#[derive(Debug, Clone)]
pub struct ActiveFactor {
    preparation_id: String,
    positions_m: Vec<[f64; 3]>,
    volumes_m3: Vec<f64>,
    frequency_hz: f64,
    permittivity: Vec<Complex64>,
    maximum_phase: f64,
    block: ActiveBlock,
    factor: DirectFactor,
}

impl ActiveFactor {
    /// Material admission, active-block assembly and pivoted LU.
    pub fn prepare(bank: &DielectricBank, permittivity: &[Complex64], cancel: Cancel) -> Result<Self> {
        let (eps, phase) = admit_material(bank, permittivity)?;
        check_cancel(cancel, "Lens evaluation cancelled before factorization")?;
        Self::from_admitted(bank, eps, phase, cancel)
    }
    fn from_admitted(bank: &DielectricBank, eps: Vec<Complex64>, phase: f64, cancel: Cancel) -> Result<Self> {
        let mut block = assemble_active_block(bank, &eps, cancel)?;
        let order = block.components.len();
        let factor = DirectFactor::factor(std::mem::take(&mut block.matrix), order, cancel)?;
        Ok(Self {
            preparation_id: bank.preparation_id.clone(),
            positions_m: bank.positions_m.clone(),
            volumes_m3: bank.volumes_m3.clone(),
            frequency_hz: bank.frequency_hz,
            permittivity: eps,
            maximum_phase: phase,
            block,
            factor,
        })
    }
    fn check_binding(&self, bank: &DielectricBank) -> Result<()> {
        if self.preparation_id != bank.preparation_id
            || !bank.matches(&self.positions_m, &self.volumes_m3, self.frequency_hz)
        {
            return Err(ownership(
                "Prepared factor belongs to another dielectric bank preparation",
            ));
        }
        Ok(())
    }
    pub fn preparation_id(&self) -> &str {
        &self.preparation_id
    }
    pub fn permittivity(&self) -> &[Complex64] {
        &self.permittivity
    }
    pub fn maximum_material_cell_phase(&self) -> f64 {
        self.maximum_phase
    }
    pub fn active_voxel_count(&self) -> usize {
        self.block.components.len() / 3
    }
    pub fn direct_factor(&self) -> &DirectFactor {
        &self.factor
    }

    /// Solve boundary for incident fields `[N, 3, S]`. The original engine
    /// multiplied its active-row inverse `B^-1 [-G_A,: | I]` by the masked
    /// right-hand side; inactive entries are zero, so that equals `B^-1 b_A`,
    /// applied here directly. Residuals use the original definition on the
    /// scaled full equation: applied = A x on active rows, x elsewhere.
    pub fn solve(&self, bank: &DielectricBank, incident: &FieldColumns, cancel: Cancel) -> Result<DipoleColumns> {
        self.check_binding(bank)?;
        if incident.points != bank.count() {
            return Err(admission(
                "Incident and background fields must contain the same independent complex vector source columns",
            ));
        }
        let columns = incident.columns;
        let scale = Complex64::new(self.block.equation_scale, 0.0);
        let scaled: Vec<Complex64> = incident.values.iter().map(|z| numpy_divide(*z, scale)).collect();
        if !scaled.iter().step_by(columns).all(|z| finite(*z)) {
            return Err(admission("incident contains nonfinite entries"));
        }
        if !scaled.iter().all(|z| finite(*z)) {
            return Err(admission(
                "source columns must be finite [frequencies,dofs,sources] matching the bank",
            ));
        }
        let components = &self.block.components;
        let m = components.len();
        let mut rhs = Vec::with_capacity(m * columns);
        for &component in components {
            rhs.extend(scaled[component * columns..(component + 1) * columns].iter().map(|z| -*z));
        }
        let solution = if m == 0 { Vec::new() } else { self.factor.solve(&rhs, columns, cancel)? };
        let mut error = vec![0.0f64; columns];
        let mut applied_norm = vec![0.0f64; columns];
        let mut rhs_norm = vec![0.0f64; columns];
        let mut row_values = vec![zero(); m];
        for (r, &row) in components.iter().enumerate() {
            if r % 64 == 0 {
                check_cancel(cancel, "Lens evaluation cancelled during residual check")?;
            }
            for (c, &column) in components.iter().enumerate() {
                let diagonal = (r == c).then(|| self.block.inverse_alpha[r]);
                row_values[c] = scaled_entry(bank, row, column, diagonal, self.block.equation_scale);
            }
            for s in 0..columns {
                let mut applied = zero();
                for (c, value) in row_values.iter().enumerate() {
                    applied += value * solution[c * columns + s];
                }
                let target = rhs[r * columns + s];
                error[s] += (applied - target).norm_sqr();
                applied_norm[s] += applied.norm_sqr();
                rhs_norm[s] += target.norm_sqr();
            }
        }
        let column_residuals: Vec<f64> = (0..columns)
            .map(|s| {
                let (e, d) = (error[s].sqrt(), applied_norm[s].sqrt() + rhs_norm[s].sqrt());
                if d > 0.0 { e / d } else { e }
            })
            .collect();
        let fails = |r: &f64| !r.is_finite() || *r > RESIDUAL_TOLERANCE;
        if column_residuals.first().is_some_and(fails) {
            return Err(numerical("PNGF equation residual exceeds tolerance"));
        }
        if column_residuals.iter().any(fails) {
            return Err(numerical("PNGF independent-source equation check failed"));
        }
        let mut dipoles = FieldColumns::zeros(bank.count(), columns)?;
        for (r, &component) in components.iter().enumerate() {
            dipoles.values[component * columns..(component + 1) * columns]
                .copy_from_slice(&solution[r * columns..(r + 1) * columns]);
        }
        let equation_residual = column_residuals.iter().copied().fold(0.0f64, f64::max);
        Ok(DipoleColumns { dipoles, column_residuals, equation_residual })
    }
}

/// Observation boundary: streams exterior points in 128-point blocks, rejects
/// physical-cell intersection and returns scattered fields `[P, 3, S]` plus
/// the number of fresh observation operators built.
pub fn observe(
    bank: &DielectricBank,
    dipoles: &FieldColumns,
    observation_points_m: &[[f64; 3]],
    cancel: Cancel,
) -> Result<(FieldColumns, usize)> {
    finite_points(observation_points_m)?;
    if dipoles.points != bank.count() {
        return Err(admission("Dipole columns must match the dielectric bank"));
    }
    let columns = dipoles.columns;
    let unknowns = 3 * bank.count();
    let mut scatter = FieldColumns::zeros(observation_points_m.len(), columns)?;
    let half_diagonal: Vec<f64> = bank.volumes_m3.iter().map(|v| 3f64.sqrt() / 2.0 * v.cbrt()).collect();
    let mut blocks = 0usize;
    for (block, points) in observation_points_m.chunks(OBSERVATION_BLOCK).enumerate() {
        check_cancel(cancel, "Lens evaluation cancelled during exterior observations")?;
        for point in points {
            for (cell, limit) in bank.positions_m.iter().zip(&half_diagonal) {
                if norm3(difference(point, cell)) < *limit {
                    return Err(admission(
                        "Exterior observations intersect volume cells; move the plane outside the physical lens",
                    ));
                }
            }
        }
        let operator = electric_dyadic(points, &bank.positions_m, bank.frequency_hz, false, cancel)?;
        blocks += 1;
        let offset = block * OBSERVATION_BLOCK * 3 * columns;
        for (row, coefficients) in operator.chunks_exact(unknowns).enumerate() {
            let out = &mut scatter.values[offset + row * columns..offset + (row + 1) * columns];
            for (c, coefficient) in coefficients.iter().enumerate() {
                let source = &dipoles.values[c * columns..(c + 1) * columns];
                for (o, s) in out.iter_mut().zip(source) {
                    *o += coefficient * s;
                }
            }
        }
    }
    Ok((scatter, blocks))
}

/// One `solve_volume` request. The candidate identity belongs to this request
/// only; banks and factors never carry it.
#[derive(Debug, Clone, Copy)]
pub struct VolumeRequest<'a> {
    /// One value (broadcast) or one per cell.
    pub permittivity: &'a [Complex64],
    /// `E_design[N, 3, S]`.
    pub incident: &'a FieldColumns,
    pub observation_points_m: &'a [[f64; 3]],
    /// `E_background[P, 3, S]`.
    pub background: &'a FieldColumns,
    pub candidate_id: &'a str,
    pub fresh_solution_requested: bool,
}

#[derive(Debug, Clone)]
pub struct VolumeSolution {
    pub total_fields: FieldColumns,
    pub background_fields: FieldColumns,
    pub scattered_fields: FieldColumns,
    pub reduced_dipoles: FieldColumns,
    pub column_residuals: Vec<f64>,
    pub equation_residual: f64,
    pub evidence: Value,
}

fn validate_request(bank: &DielectricBank, request: &VolumeRequest) -> Result<()> {
    identity(request.candidate_id, "candidate_id")?;
    finite_points(request.observation_points_m)?;
    let probes = request.observation_points_m.len();
    if !(1..=MAX_PROBES).contains(&probes) {
        return Err(admission(format!(
            "PNGF observations require 1–{MAX_PROBES} points"
        )));
    }
    if request.incident.points != bank.count()
        || request.background.points != probes
        || request.background.columns != request.incident.columns
    {
        return Err(admission(
            "Incident and background fields must contain the same independent complex vector source columns",
        ));
    }
    Ok(())
}

/// Fresh original `solve_volume`: admission, assembly, factor, every source
/// column, exterior observations and background addition.
pub fn solve_volume(bank: &DielectricBank, request: &VolumeRequest, cancel: Cancel) -> Result<VolumeSolution> {
    let (eps, phase) = admit_material(bank, request.permittivity)?;
    validate_request(bank, request)?;
    check_cancel(cancel, "Lens evaluation cancelled before factorization")?;
    let factor = ActiveFactor::from_admitted(bank, eps, phase, cancel)?;
    finish(bank, &factor, request, cancel, false)
}

/// Declared factor reuse: same bank preparation (exact cells/frequency) and
/// bitwise-identical permittivity. Source columns are solved fresh; a
/// fresh-solution request is refused here and must call [`solve_volume`].
pub fn solve_volume_with_factor(
    bank: &DielectricBank,
    factor: &ActiveFactor,
    request: &VolumeRequest,
    cancel: Cancel,
) -> Result<VolumeSolution> {
    if request.fresh_solution_requested {
        return Err(admission(
            "A fresh_solution request cannot reuse a prepared factor; solve_volume refactors",
        ));
    }
    factor.check_binding(bank)?;
    let (eps, _) = admit_material(bank, request.permittivity)?;
    if !same_complex_bits(&eps, &factor.permittivity) {
        return Err(ownership(
            "Prepared factor was built for different material permittivity; refactor for this candidate",
        ));
    }
    validate_request(bank, request)?;
    check_cancel(cancel, "Lens evaluation cancelled before source solve")?;
    finish(bank, factor, request, cancel, true)
}

fn finish(
    bank: &DielectricBank,
    factor: &ActiveFactor,
    request: &VolumeRequest,
    cancel: Cancel,
    factor_reused: bool,
) -> Result<VolumeSolution> {
    let solved = factor.solve(bank, request.incident, cancel)?;
    let (scatter, blocks) = observe(bank, &solved.dipoles, request.observation_points_m, cancel)?;
    let total_values: Vec<Complex64> = request
        .background
        .values
        .iter()
        .zip(&scatter.values)
        .map(|(b, s)| b + s)
        .collect();
    let total = FieldColumns::new(scatter.points, scatter.columns, total_values)
        .map_err(|_| numerical("nonfinite current or objective in PNGF state"))?;
    let (minimum_pivot, maximum_pivot) = factor.factor.pivot_magnitude_range();
    let evidence = json!({
        "method": METHOD,
        "candidate_id": request.candidate_id,
        "preparation_id": bank.preparation_id,
        "phase_convention": "exp(+j omega t)",
        "engine": ENGINE,
        "original_engine": ORIGINAL_ENGINE,
        "implementation_owner": IMPLEMENTATION_OWNER,
        "preparation": "lens-specific vacuum electric dyadic; no antenna-bank reuse",
        "boundary": "outgoing vacuum Green function, no truncated exterior mesh",
        "voxel_count": bank.count(),
        "active_voxel_count": factor.active_voxel_count(),
        "source_columns": request.incident.columns,
        "frequency_Hz": bank.frequency_hz,
        "equation_residual": solved.equation_residual,
        "maximum_material_cell_phase": factor.maximum_phase,
        "estimated_dense_bytes": bank.estimate_bytes,
        "observation_operator_reused": false,
        "native_yee_preparation": false,
        "source_basis_solution_reused": false,
        "fresh_solution_requested": request.fresh_solution_requested,
        "physical_geometry_evaluated": true,
        "continuum_validated": false,
        "limitations": LIMITATIONS,
        "cache": {
            "owner": Value::Null,
            "scope": "this call only; fresh-only Rust API without cumulative cache counters",
            "operator_builds": 0,
            "background_builds": 0,
            "observation_builds": blocks,
            "factorizations": usize::from(!factor_reused),
        },
        "rust_direct_factor": {
            "factor_reused": factor_reused,
            "active_unknowns": factor.factor.order(),
            "pivoting": "partial row pivoting, maximum |re|+|im|, explicit row permutation",
            "minimum_pivot_magnitude": minimum_pivot,
            "maximum_pivot_magnitude": maximum_pivot,
            "residual_definition": "||Ax-b||/(||Ax||+||b||) per column on the scaled masked equation",
            "residual_tolerance": RESIDUAL_TOLERANCE,
            "column_residuals": solved.column_residuals,
        },
    });
    Ok(VolumeSolution {
        total_fields: total,
        background_fields: request.background.clone(),
        scattered_fields: scatter,
        reduced_dipoles: solved.dipoles,
        column_residuals: solved.column_residuals,
        equation_residual: solved.equation_residual,
        evidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const F: f64 = 63e9;
    fn never() -> bool {
        false
    }
    fn eps() -> Complex64 {
        Complex64::new(2.57, -0.03855)
    }
    fn cube(side: f64, n: usize) -> (Vec<[f64; 3]>, f64) {
        let pitch = side / n as f64;
        let axis: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) * pitch - side / 2.0).collect();
        let mut points = Vec::new();
        for x in &axis {
            for y in &axis {
                for z in &axis {
                    points.push([*x, *y, *z]);
                }
            }
        }
        (points, pitch.powi(3))
    }
    fn plane(points: &[[f64; 3]], columns: &[Complex64]) -> FieldColumns {
        let mut values = Vec::new();
        for p in points {
            let wave = Complex64::new(0.0, -wavenumber(F) * p[2]).exp();
            for axis in 0..3 {
                for weight in columns {
                    values.push(if axis == 0 { wave * weight } else { zero() });
                }
            }
        }
        FieldColumns::new(points.len(), columns.len(), values).unwrap()
    }
    fn bank(id: &str, points: &[[f64; 3]], volume: f64) -> DielectricBank {
        DielectricBank::prepare(id, points, &[volume], F, MAX_BANK_BYTES, &never).unwrap()
    }
    fn solve(bank: &DielectricBank, material: Complex64, probes: &[[f64; 3]], columns: &[Complex64], id: &str) -> Result<VolumeSolution> {
        let incident = plane(bank.positions_m(), columns);
        let background = plane(probes, columns);
        let request = VolumeRequest {
            permittivity: &[material],
            incident: &incident,
            observation_points_m: probes,
            background: &background,
            candidate_id: id,
            fresh_solution_requested: false,
        };
        solve_volume(bank, &request, &never)
    }
    fn close(a: Complex64, b: Complex64, tolerance: f64) -> bool {
        (a - b).norm() <= tolerance * b.norm().max(1e-300)
    }

    #[test]
    fn one_cell_matches_closed_form_radiation_reaction_polarizability() {
        let volume = 1e-12;
        let bank = bank("one", &[[0.0; 3]], volume);
        let probe = [[0.0, 0.0, 0.002]];
        let result = solve(&bank, eps(), &probe, &[Complex64::new(1.0, 0.0)], "one-cell").unwrap();
        let k = wavenumber(F);
        let alpha = 3.0 * volume * (eps() - 1.0) / (eps() + 2.0);
        let expected = 1.0 / (1.0 / alpha + Complex64::new(0.0, k.powi(3) / (6.0 * PI)));
        assert!(close(result.reduced_dipoles.get(0, 0, 0).unwrap(), expected, 1e-13));
        assert_eq!(result.reduced_dipoles.get(0, 1, 0), Some(zero()));
        let green = electric_dyadic(&probe, &[[0.0; 3]], F, false, &never).unwrap();
        for axis in 0..3 {
            let scattered = green[axis * 3] * result.reduced_dipoles.get(0, 0, 0).unwrap();
            assert!(close(result.scattered_fields.get(0, axis, 0).unwrap(), scattered, 1e-13));
        }
        assert!(result.equation_residual <= RESIDUAL_TOLERANCE);
        assert_eq!(result.evidence["candidate_id"], "one-cell");
        assert_eq!(result.evidence["native_yee_preparation"], false);
    }

    #[test]
    fn two_cells_satisfy_the_coupled_dielectric_equation() {
        let points = [[0.0, 0.0, 0.0], [2e-4, 0.0, 5e-5]];
        let bank = bank("two", &points, 1e-12);
        let n = 6;
        for r in 0..n {
            for c in 0..n {
                assert_eq!(bank.green()[r * n + c], bank.green()[c * n + r]);
            }
        }
        let result = solve(&bank, eps(), &[[0.0, 0.0, 0.003]], &[Complex64::new(1.0, 0.0)], "two").unwrap();
        let block = assemble_active_block(&bank, &[eps(), eps()], &never).unwrap();
        let incident = plane(&points, &[Complex64::new(1.0, 0.0)]);
        for r in 0..n {
            let mut field = incident.values()[r];
            for c in 0..n {
                field += bank.green()[r * n + c] * result.reduced_dipoles.values()[c];
            }
            let local = result.reduced_dipoles.values()[r] * block.inverse_alpha[r];
            assert!((field - local).norm() <= 1e-9 * local.norm().max(1.0));
        }
    }

    #[test]
    fn inactive_cells_are_transparent_and_dipoles_zero() {
        let (points, volume) = cube(3e-4, 2);
        let bank = bank("vacuum", &points, volume);
        let result = solve(&bank, Complex64::new(1.0, 0.0), &[[0.0, 0.0, 0.002]], &[Complex64::new(1.0, 0.0)], "vacuum").unwrap();
        assert!(result.reduced_dipoles.values().iter().all(|z| *z == zero()));
        assert_eq!(result.total_fields.values(), result.background_fields.values());
        assert_eq!(result.evidence["active_voxel_count"], 0);
    }

    #[test]
    fn multiple_source_columns_are_linear() {
        let (points, volume) = cube(3e-4, 2);
        let bank = bank("linear", &points, volume);
        let probes = [[0.0, 0.0, 0.002], [0.001, 0.0, 0.003]];
        let both = solve(&bank, eps(), &probes, &[Complex64::new(1.0, 0.0), Complex64::new(0.0, 2.0)], "both").unwrap();
        let weight = Complex64::new(0.3, -0.1);
        let combined = solve(&bank, eps(), &probes, &[Complex64::new(1.0, 0.0) + weight * Complex64::new(0.0, 2.0)], "combined").unwrap();
        for p in 0..2 {
            for axis in 0..3 {
                let first = both.total_fields.get(p, axis, 0).unwrap();
                let second = both.total_fields.get(p, axis, 1).unwrap();
                assert!((second - Complex64::new(0.0, 2.0) * first).norm() <= 1e-12);
                let expected = first + weight * second;
                assert!((combined.total_fields.get(p, axis, 0).unwrap() - expected).norm() <= 1e-12);
            }
        }
        assert_eq!(both.evidence["source_columns"], 2);
    }

    #[test]
    fn passive_phase_overlap_domain_and_budget_rejections() {
        let (points, volume) = cube(3e-4, 2);
        let bank = bank("reject", &points, volume);
        let probe = [[0.0, 0.0, 0.002]];
        for material in [Complex64::new(2.0, 0.02), Complex64::new(1000.0, -1000.0)] {
            let error = solve(&bank, material, &probe, &[Complex64::new(1.0, 0.0)], "x").unwrap_err();
            assert!(error.message.contains("passive"));
        }
        let (large, large_volume) = cube(0.004, 2);
        let coarse = DielectricBank::prepare("coarse", &large, &[large_volume], F, MAX_BANK_BYTES, &never).unwrap();
        let error = solve(&coarse, eps(), &[[0.0, 0.0, 0.01]], &[Complex64::new(1.0, 0.0)], "x").unwrap_err();
        assert!(error.message.contains("Material cell phase"));
        let overlap = DielectricBank::prepare("overlap", &[[0.0; 3], [5e-5, 0.0, 0.0]], &[1e-12], F, MAX_BANK_BYTES, &never);
        assert!(overlap.unwrap_err().message.contains("overlap"));
        let inside = solve(&bank, eps(), &points[..1], &[Complex64::new(1.0, 0.0)], "x").unwrap_err();
        assert!(inside.message.contains("intersect"));
        let many = vec![[0.0; 3]; 385];
        let budget = DielectricBank::prepare("many", &many, &[1e-12], F, MAX_BANK_BYTES, &never);
        assert!(budget.unwrap_err().message.contains("No geometry was reduced"));
        let tight = DielectricBank::prepare("tight", &points, &[volume], F, MAX_CACHE_BYTES, &never);
        assert!(tight.unwrap_err().message.contains("memory budget"));
        let coincident = electric_dyadic(&[[0.0; 3]], &[[0.0; 3]], F, false, &never);
        assert!(coincident.unwrap_err().message.contains("singular"));
    }

    #[test]
    fn singular_and_small_direct_factors() {
        let one = Complex64::new(1.0, 0.0);
        let singular = DirectFactor::factor(vec![one, one * 2.0, one * 2.0, one * 4.0], 2, &never);
        let error = singular.unwrap_err();
        assert_eq!(error.code, ErrorCode::NativeFailure);
        assert!(error.message.contains("singular"));
        let matrix = vec![Complex64::new(0.0, 1.0), one * 3.0, one * 2.0, Complex64::new(1.0, -1.0)];
        let factor = DirectFactor::factor(matrix.clone(), 2, &never).unwrap();
        assert_eq!(factor.row_permutation(), &[1, 0]);
        let rhs = vec![one, Complex64::new(0.0, 2.0), Complex64::new(-1.0, 0.5), one * 3.0];
        let x = factor.solve(&rhs, 2, &never).unwrap();
        for row in 0..2 {
            for column in 0..2 {
                let product = matrix[row * 2] * x[column] + matrix[row * 2 + 1] * x[2 + column];
                assert!((product - rhs[row * 2 + column]).norm() <= 1e-14);
            }
        }
    }

    #[test]
    fn cancellation_is_checked_in_construction_factor_and_observation() {
        let (points, volume) = cube(3e-4, 2);
        let always = || true;
        let error = DielectricBank::prepare("cancel", &points, &[volume], F, MAX_BANK_BYTES, &always).unwrap_err();
        assert_eq!(error.code, ErrorCode::Cancelled);
        let bank = bank("cancel", &points, volume);
        let incident = plane(&points, &[Complex64::new(1.0, 0.0)]);
        let probes = [[0.0, 0.0, 0.002]];
        let background = plane(&probes, &[Complex64::new(1.0, 0.0)]);
        let request = VolumeRequest {
            permittivity: &[eps()],
            incident: &incident,
            observation_points_m: &probes,
            background: &background,
            candidate_id: "cancelled",
            fresh_solution_requested: false,
        };
        assert_eq!(solve_volume(&bank, &request, &always).unwrap_err().code, ErrorCode::Cancelled);
        // Checks: 1 before factorization, 24 assembly rows, 24 factor columns,
        // forward/backward solve and residual (one each), then observations.
        for (after, stage) in [(1, "assembly"), (25, "during factorization"), (52, "exterior observations")] {
            let calls = Cell::new(0usize);
            let late = || {
                calls.set(calls.get() + 1);
                calls.get() > after
            };
            let error = solve_volume(&bank, &request, &late).unwrap_err();
            assert_eq!(error.code, ErrorCode::Cancelled);
            assert!(error.message.contains(stage), "{}", error.message);
        }
    }

    #[test]
    fn prepared_factor_never_crosses_material_bank_or_fresh_request() {
        let (points, volume) = cube(3e-4, 2);
        let bank = bank("bound", &points, volume);
        let other = bank_other(&points, volume);
        let factor = ActiveFactor::prepare(&bank, &[eps()], &never).unwrap();
        let incident = plane(&points, &[Complex64::new(1.0, 0.0)]);
        let probes = [[0.0, 0.0, 0.002]];
        let background = plane(&probes, &[Complex64::new(1.0, 0.0)]);
        let mut request = VolumeRequest {
            permittivity: &[eps()],
            incident: &incident,
            observation_points_m: &probes,
            background: &background,
            candidate_id: "candidate-a",
            fresh_solution_requested: false,
        };
        let reused = solve_volume_with_factor(&bank, &factor, &request, &never).unwrap();
        let fresh = solve_volume(&bank, &request, &never).unwrap();
        assert_eq!(reused.evidence["rust_direct_factor"]["factor_reused"], true);
        assert_eq!(reused.evidence["source_basis_solution_reused"], false);
        for (a, b) in reused.total_fields.values().iter().zip(fresh.total_fields.values()) {
            assert_eq!(a, b);
        }
        request.candidate_id = "candidate-b";
        let changed = [Complex64::new(1.5, -0.015)];
        request.permittivity = &changed;
        let stale = solve_volume_with_factor(&bank, &factor, &request, &never).unwrap_err();
        assert_eq!(stale.code, ErrorCode::OwnershipMismatch);
        let own = solve_volume(&bank, &request, &never).unwrap();
        assert_eq!(own.evidence["candidate_id"], "candidate-b");
        assert!(own.total_fields.values().iter().zip(fresh.total_fields.values()).any(|(a, b)| (a - b).norm() > 1e-6));
        request.permittivity = &[];
        let wrong_bank = solve_volume_with_factor(&other, &factor, &request, &never).unwrap_err();
        assert_eq!(wrong_bank.code, ErrorCode::OwnershipMismatch);
        let restored = [eps()];
        request.permittivity = &restored;
        request.fresh_solution_requested = true;
        assert!(solve_volume_with_factor(&bank, &factor, &request, &never).is_err());
        assert_eq!(solve_volume(&bank, &request, &never).unwrap().evidence["fresh_solution_requested"], true);
    }
    fn bank_other(points: &[[f64; 3]], volume: f64) -> DielectricBank {
        bank("other", points, volume)
    }

    #[test]
    fn dyadic_is_reciprocal_and_messages_use_python_general_format() {
        let left = [[0.0, 0.002, 0.0], [0.003, 0.002, 0.001]];
        let right = [[0.0, 0.0, 0.001]];
        let forward = electric_dyadic(&left, &right, F, false, &never).unwrap();
        let backward = electric_dyadic(&right, &left, F, false, &never).unwrap();
        for r in 0..6 {
            for c in 0..3 {
                assert!(close(forward[r * 3 + c], backward[c * 6 + r], 1e-13));
            }
        }
        assert_eq!(general_format(0.512_345_6, 4), "0.5123");
        assert_eq!(general_format(1.234e-5, 4), "1.234e-05");
        assert_eq!(general_format(123_456.0, 4), "1.235e+05");
        assert_eq!(general_format(2.0, 4), "2");
        assert_eq!(general_format(0.0001, 6), "0.0001");
    }
}
