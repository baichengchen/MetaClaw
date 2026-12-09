//! Uniform occupied lattice of the original uniform-grid dielectric PNGF path.
//!
//! Port of `UniformLattice`, `_materialize`, `lattice_from_mask`,
//! `_phase_bound_pitch`, `_divide_exactly` and `uniform_voxelize_candidate`
//! from python/metaclaw_solvers/lens/pngf_fft.py. Conventions are unchanged:
//! world = rotation * (index * pitch) + origin, rotation R = Rz Ry Rx in
//! degrees, cells are enumerated per lens, then tile row `iy`, then tile column
//! `ix`, each tile in `np.meshgrid(x, y, z, indexing="ij")` order. Admission
//! uses the original half-pitch integer arithmetic only; no geometry is rounded,
//! coarsened or substituted. A thickness that is not an exact multiple of the
//! vertical pitch, a rotation or pitch mismatch, a half-pitch offset, an overlap
//! or a cell outside the declared domain is refused with the original reason.
//!
//! These cells are passive dielectric electric dipoles of the experimental
//! discrete-dipole method. Nothing here is a Yee, HARP, conductor or Maxwell
//! qualification. Admission summaries carry no cell arrays; a lattice is only
//! materialized after the caller's count admission, and the bounding grid is
//! never allocated (only occupied cells are stored).
use crate::planar_weights::{C0, rotation_matrix};
use metaclaw_contracts::ApiError;
use num_complex::Complex64;
use serde::Serialize;
use serde_json::Value;
use std::f64::consts::PI;

type Result<T> = std::result::Result<T, ApiError>;
/// Row-major 3x3 local-to-world rotation.
pub type Matrix = [[f64; 3]; 3];

/// Original material cell-phase bound `MAX_MATERIAL_CELL_PHASE` (radians).
pub const MAX_MATERIAL_CELL_PHASE: f64 = 0.5;
/// Original lattice aspect-ratio bound `MAX_ASPECT_RATIO`.
pub const MAX_ASPECT_RATIO: f64 = 1.5;
/// Original dense-route default `solver.max_voxels` (`pngf.MAX_VOXELS`).
pub const DEFAULT_SCENE_MAX_VOXELS: usize = 384;
/// Contract ceiling of `solver.max_voxels` (lens contract range 1-2000).
pub const MAX_SCENE_VOXELS: usize = 2000;
/// Original exterior observation bound `pngf.MAX_PROBES`.
pub const MAX_PROBES: usize = 16_384;
/// Bounding grid points accepted by [`lattice_from_mask`] (the mask itself is
/// caller-owned; this bounds the scan, not an allocation).
pub const MAX_MASK_POINTS: usize = 1 << 24;
/// Occupied cells accepted by [`lattice_from_mask`] (72 resident bytes each).
pub const MAX_MASK_CELLS: usize = 1 << 20;
/// Largest exact integer subdivision/offset admitted by the checked arithmetic.
const MAX_LATTICE_UNITS: f64 = (1u64 << 40) as f64;
/// Resident bytes per materialized cell: indices 24, positions 24,
/// permittivity 16 and padded flat index 8.
pub const RESIDENT_BYTES_PER_CELL: usize = 72;
const MAX_ID_BYTES: usize = 128;
const REPRESENTATION: &str = "Exact stepped-solid cell volumes on one uniform lattice; equivalent-volume isotropic dipole quadrature; per-cell lists omitted (reconstructible from lattice + layers)";

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(ApiError::invalid(message))
}

// ----------------------------------------------------------------- numpy arithmetic

/// NumPy complex division (Smith's algorithm of the `complex128` divide loop,
/// also used by NumPy complex scalars). `num_complex`'s `/` uses another
/// formula with different rounding and overflow behavior.
pub fn numpy_divide(a: Complex64, b: Complex64) -> Complex64 {
    let (in1r, in1i, in2r, in2i) = (a.re, a.im, b.re, b.im);
    let (in2r_abs, in2i_abs) = (in2r.abs(), in2i.abs());
    if in2r_abs >= in2i_abs {
        if in2r_abs == 0.0 && in2i_abs == 0.0 {
            Complex64::new(in1r / in2r_abs, in1i / in2r_abs)
        } else {
            let rat = in2i / in2r;
            let scl = 1.0 / (in2r + in2i * rat);
            Complex64::new((in1r + in1i * rat) * scl, (in1i - in1r * rat) * scl)
        }
    } else {
        let rat = in2r / in2i;
        let scl = 1.0 / (in2i + in2r * rat);
        Complex64::new((in1r * rat + in1i) * scl, (in1i * rat - in1r) * scl)
    }
}

/// NumPy (npymath, CACM algorithm 312) complex square root for finite input.
pub fn numpy_sqrt(z: Complex64) -> Complex64 {
    const THRESH: f64 = 7.446_288_774_449_766e307;
    let (mut a, mut b) = (z.re, z.im);
    if a == 0.0 && b == 0.0 {
        return Complex64::new(0.0, b);
    }
    let scale = a.abs() >= THRESH || b.abs() >= THRESH;
    if scale {
        a *= 0.25;
        b *= 0.25;
    }
    let result = if a >= 0.0 {
        let t = ((a + a.hypot(b)) * 0.5).sqrt();
        Complex64::new(t, b / (2.0 * t))
    } else {
        let t = ((-a + a.hypot(b)) * 0.5).sqrt();
        Complex64::new(b.abs() / (2.0 * t), t.copysign(b))
    };
    if scale {
        Complex64::new(result.re * 2.0, result.im * 2.0)
    } else {
        result
    }
}

/// Python `format(value, ".{precision}g")` for finite values (messages only).
pub fn python_g(value: f64, precision: usize) -> String {
    if !value.is_finite() {
        return if value.is_nan() { "nan".into() } else if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let p = precision.max(1);
    let scientific = format!("{:.*e}", p - 1, value);
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let strip = |s: String| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if exponent < -4 || exponent >= p as i32 {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip(mantissa.to_string()), sign, exponent.unsigned_abs())
    } else {
        let decimals = (p as i32 - 1 - exponent).max(0) as usize;
        strip(format!("{:.*}", decimals, value))
    }
}

/// Python `format(value, ".{digits}e")` (messages only).
pub fn python_e(value: f64, digits: usize) -> String {
    if !value.is_finite() {
        return if value.is_nan() { "nan".into() } else if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let text = format!("{:.*e}", digits, value);
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
}

fn round_ties_even_i64(value: f64, name: &str) -> Result<i64> {
    let r = value.round_ties_even();
    if !r.is_finite() || r.abs() > MAX_LATTICE_UNITS {
        return invalid(format!("{name} exceeds the checked uniform-lattice integer range"));
    }
    Ok(r as i64)
}

/// Original `_phase_bound_pitch`: 0.5 C0 / (2 pi f |sqrt(eps)|).
pub fn phase_bound_pitch(frequency_hz: f64, eps: Complex64) -> f64 {
    MAX_MATERIAL_CELL_PHASE * C0 / (2.0 * PI * frequency_hz * numpy_sqrt(eps).norm())
}

/// Original `_divide_exactly`: smallest m with extent/m <= target, as
/// `max(1, ceil(extent/target - 1e-10))`; returns (m, extent/m).
pub fn divide_exactly(extent: f64, target: f64) -> Result<(u64, f64)> {
    let q = (extent / target - 1e-10).ceil();
    if !q.is_finite() || q > MAX_LATTICE_UNITS {
        return invalid("Uniform-grid subdivision exceeds the checked integer range");
    }
    let m = if q < 1.0 { 1 } else { q as u64 };
    Ok((m, extent / m as f64))
}

/// Original material `epsilon_r * (1 - 1j * loss_tangent)` with Python's exact
/// complex operation order: (er, -(er * tan)).
pub fn material_permittivity(epsilon_r: f64, loss_tangent: f64) -> Complex64 {
    Complex64::new(epsilon_r, epsilon_r * -loss_tangent + 0.0)
}

fn passive_low_contrast(eps: Complex64) -> bool {
    (1.0..=4.0).contains(&eps.re)
        && (-1.0..=0.0).contains(&eps.im)
        && Complex64::new(eps.re - 1.0, eps.im).norm() <= 3.0
}

fn check_id(id: &str, name: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > MAX_ID_BYTES
        || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
    {
        return invalid(format!("{name} must be 1-{MAX_ID_BYTES} ASCII identifier characters"));
    }
    Ok(())
}

fn rotate(rotation: &Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| rotation[i][0] * v[0] + rotation[i][1] * v[1] + rotation[i][2] * v[2])
}

fn rotate_transpose(rotation: &Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| rotation[0][i] * v[0] + rotation[1][i] * v[1] + rotation[2][i] * v[2])
}

// ----------------------------------------------------------------- lattice types

/// Uniform or per-cell relative permittivity (`np.broadcast_to` semantics).
#[derive(Debug, Clone, PartialEq)]
pub enum Permittivity {
    Uniform(Complex64),
    PerCell(Vec<Complex64>),
}
impl Permittivity {
    /// Broadcast to `count` finite cells; a per-cell list must match exactly.
    pub fn cells(&self, count: usize) -> Result<Vec<Complex64>> {
        let values = match self {
            Self::Uniform(value) => vec![*value; count],
            Self::PerCell(values) if values.len() == count => values.clone(),
            Self::PerCell(values) if values.len() == 1 => vec![values[0]; count],
            Self::PerCell(_) => return invalid("Permittivity must be a scalar or one value per lattice cell"),
        };
        if values.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return invalid("All solver inputs must be finite");
        }
        Ok(values)
    }
}

/// Admission summary of a uniform lattice: no cell arrays.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LatticeSummary {
    pub origin_m: [f64; 3],
    pub rotation: Matrix,
    pub pitch_m: [f64; 3],
    pub shape: [usize; 3],
    pub count: usize,
    pub tile_count: usize,
}
impl LatticeSummary {
    /// `np.prod(pitch)` in NumPy's reduction order.
    pub fn cell_volume_m3(&self) -> f64 {
        self.pitch_m[0] * self.pitch_m[1] * self.pitch_m[2]
    }
    /// The `2n` padded FFT shape, with checked arithmetic.
    pub fn padded_shape(&self) -> Result<[usize; 3]> {
        padded_shape(self.shape)
    }
}

/// Checked `2n` padded FFT shape.
pub fn padded_shape(shape: [usize; 3]) -> Result<[usize; 3]> {
    let mut out = [0; 3];
    for (slot, n) in out.iter_mut().zip(shape) {
        *slot = n
            .checked_mul(2)
            .filter(|&v| v > 0)
            .ok_or_else(|| ApiError::invalid("Uniform lattice dimensions exceed the checked range"))?;
    }
    Ok(out)
}

/// Checked number of points of a padded grid.
pub fn padded_points(padded: [usize; 3]) -> Result<usize> {
    padded[0]
        .checked_mul(padded[1])
        .and_then(|v| v.checked_mul(padded[2]))
        .ok_or_else(|| ApiError::invalid("Padded FFT grid exceeds the checked range"))
}

/// Materialized occupied cells of one uniform Cartesian lattice. Construction
/// verifies exact bounds, uniqueness, finite positions and the padded index.
#[derive(Debug, Clone, PartialEq)]
pub struct UniformLattice {
    lattice_id: String,
    summary: LatticeSummary,
    indices: Vec<[usize; 3]>,
    positions_m: Vec<[f64; 3]>,
    permittivity: Vec<Complex64>,
    padded_flat: Vec<usize>,
}
impl UniformLattice {
    pub fn lattice_id(&self) -> &str {
        &self.lattice_id
    }
    pub fn summary(&self) -> &LatticeSummary {
        &self.summary
    }
    pub fn count(&self) -> usize {
        self.summary.count
    }
    pub fn shape(&self) -> [usize; 3] {
        self.summary.shape
    }
    pub fn pitch_m(&self) -> [f64; 3] {
        self.summary.pitch_m
    }
    pub fn rotation(&self) -> &Matrix {
        &self.summary.rotation
    }
    pub fn origin_m(&self) -> [f64; 3] {
        self.summary.origin_m
    }
    pub fn cell_volume_m3(&self) -> f64 {
        self.summary.cell_volume_m3()
    }
    pub fn padded_shape(&self) -> [usize; 3] {
        // Verified at construction.
        self.summary.shape.map(|n| 2 * n)
    }
    pub fn indices(&self) -> &[[usize; 3]] {
        &self.indices
    }
    pub fn positions_m(&self) -> &[[f64; 3]] {
        &self.positions_m
    }
    pub fn permittivity(&self) -> &[Complex64] {
        &self.permittivity
    }
    pub fn padded_flat(&self) -> &[usize] {
        &self.padded_flat
    }
    /// Resident bytes of the cell arrays.
    pub fn resident_bytes(&self) -> usize {
        self.summary.count * RESIDENT_BYTES_PER_CELL
    }
}

/// Original `_materialize`: positions = (indices * pitch) @ R^T + origin, and
/// the C-order flat index inside the padded grid.
pub fn materialize(
    lattice_id: &str,
    summary: LatticeSummary,
    indices: Vec<[usize; 3]>,
    permittivity: Vec<Complex64>,
) -> Result<UniformLattice> {
    check_id(lattice_id, "lattice_id")?;
    let count = indices.len();
    if count == 0 || count != summary.count || permittivity.len() != count {
        return invalid("Lattice cell arrays must match the admitted occupied count");
    }
    if summary.pitch_m.iter().any(|p| !p.is_finite() || *p <= 0.0)
        || summary.origin_m.iter().any(|v| !v.is_finite())
        || summary.rotation.iter().flatten().any(|v| !v.is_finite())
    {
        return invalid("Lattice pitch, origin and rotation must be finite with positive pitches");
    }
    let padded = summary.padded_shape()?;
    let points = padded_points(padded)?;
    let mut padded_flat = Vec::with_capacity(count);
    let mut positions_m = Vec::with_capacity(count);
    for idx in &indices {
        if (0..3).any(|a| idx[a] >= summary.shape[a]) {
            return invalid("Occupied lattice index lies outside the declared lattice shape");
        }
        padded_flat.push((idx[0] * padded[1] + idx[1]) * padded[2] + idx[2]);
        let q: [f64; 3] = std::array::from_fn(|a| idx[a] as f64 * summary.pitch_m[a]);
        let world = rotate(&summary.rotation, q);
        let p: [f64; 3] = std::array::from_fn(|a| world[a] + summary.origin_m[a]);
        if p.iter().any(|v| !v.is_finite()) {
            return invalid("Lattice cell positions must be finite");
        }
        positions_m.push(p);
    }
    // Unique occupancy: the padded flat index is injective over the lattice.
    let mut sorted = padded_flat.clone();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) || sorted.last().is_some_and(|&v| v >= points) {
        return invalid("Occupied lattice cells must be unique");
    }
    if permittivity.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return invalid("All solver inputs must be finite");
    }
    Ok(UniformLattice {
        lattice_id: lattice_id.to_string(),
        summary,
        indices,
        positions_m,
        permittivity,
        padded_flat,
    })
}

/// Original `lattice_from_mask`: a materialized lattice from a C-order boolean
/// occupancy array (tests and qualification). Positive finite pitches, the
/// original 1.5 aspect bound, a finite rotation (identity when absent) and a
/// nonempty mask are required. Only occupied cells are stored.
pub fn lattice_from_mask(
    lattice_id: &str,
    mask: &[bool],
    shape: [usize; 3],
    pitch_m: [f64; 3],
    origin_m: [f64; 3],
    permittivity: &Permittivity,
    rotation: Option<Matrix>,
) -> Result<UniformLattice> {
    let points = shape[0]
        .checked_mul(shape[1])
        .and_then(|v| v.checked_mul(shape[2]))
        .filter(|&v| v > 0 && v <= MAX_MASK_POINTS);
    if shape.contains(&0) || points != Some(mask.len()) || !mask.iter().any(|&m| m) {
        return invalid("A uniform lattice needs a nonempty 3-D occupancy mask");
    }
    if pitch_m.iter().any(|p| !p.is_finite() || *p <= 0.0) {
        return invalid("Lattice pitches must be positive");
    }
    let (max, min) = pitch_m.iter().fold((f64::MIN, f64::MAX), |(a, b), &p| (a.max(p), b.min(p)));
    if max / min > MAX_ASPECT_RATIO + 1e-10 {
        return invalid("Volume cells have aspect ratio above 1.5; select a finer isotropic mesh compatible with the physical thickness");
    }
    let rotation = rotation.unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    if rotation.iter().flatten().chain(&origin_m).any(|v| !v.is_finite()) {
        return invalid("All solver inputs must be finite");
    }
    let count = mask.iter().filter(|&&m| m).count();
    if count > MAX_MASK_CELLS {
        return invalid(format!("Occupancy mask has {count} cells, above the {MAX_MASK_CELLS}-cell bound"));
    }
    let mut indices = Vec::with_capacity(count);
    for (flat, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
        indices.push([flat / (shape[1] * shape[2]), (flat / shape[2]) % shape[1], flat % shape[2]]);
    }
    let eps = permittivity.cells(count)?;
    let summary = LatticeSummary { origin_m, rotation, pitch_m, shape, count, tile_count: 1 };
    materialize(lattice_id, summary, indices, eps)
}

// ----------------------------------------------------------------- candidate voxelization

/// One admitted stepped-solid tile in half-pitch integer units.
#[derive(Debug, Clone, PartialEq)]
pub struct LatticeTile {
    pub lens_index: usize,
    pub start2: [i64; 3],
    pub extent: [i64; 3],
    pub permittivity: Complex64,
}

/// Lens id to its flattened (iy-major) layer counts, in Python dict order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OrderedLayers(pub Vec<(String, Vec<i64>)>);
impl OrderedLayers {
    fn insert(&mut self, key: String, value: Vec<i64>) {
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => self.0.push((key, value)),
        }
    }
}
impl Serialize for OrderedLayers {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in &self.0 {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

/// Original geometry evidence; the lattice is reconstructible from it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GeometryEvidence {
    pub voxel_count: usize,
    pub requested_voxel_size_m: f64,
    pub phase_bound_pitch_m: f64,
    pub selected_pitch_m: [f64; 3],
    pub pitch_refined_below_request: bool,
    pub lattice_shape: [usize; 3],
    pub padded_fft_shape: [usize; 3],
    pub maximum_cell_aspect_ratio: f64,
    pub cell_volume_m3: f64,
    pub lattice_origin_m: [f64; 3],
    pub rotation_deg: [f64; 3],
    pub thickness_layers_per_tile: OrderedLayers,
    pub voxel_representation: &'static str,
    pub material_epsilon_real: Vec<f64>,
    pub material_epsilon_imag: Vec<f64>,
}

/// Admitted uniform representation of one candidate, before materialization.
#[derive(Debug, Clone, PartialEq)]
pub struct UniformCandidate {
    pub summary: LatticeSummary,
    pub tiles: Vec<LatticeTile>,
    pub low2: [i64; 3],
    pub geometry: GeometryEvidence,
}
impl UniformCandidate {
    /// Build the occupied cell arrays after count admission. `max_cells` is the
    /// scene's admitted `solver.max_voxels` (at most the 2000-cell contract).
    pub fn materialize(
        &self,
        lattice_id: &str,
        max_cells: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<UniformLattice> {
        check()?;
        if max_cells > MAX_SCENE_VOXELS || self.summary.count > max_cells {
            return invalid(format!(
                "{} uniform lattice voxels exceed the scene's declared solver.max_voxels {} (contract range 1-{MAX_SCENE_VOXELS})",
                self.summary.count, max_cells
            ));
        }
        let mut indices = Vec::with_capacity(self.summary.count);
        let mut eps = Vec::with_capacity(self.summary.count);
        for tile in &self.tiles {
            check()?;
            let base: [i64; 3] = std::array::from_fn(|a| (tile.start2[a] - self.low2[a]).div_euclid(2));
            for x in 0..tile.extent[0] {
                for y in 0..tile.extent[1] {
                    for z in 0..tile.extent[2] {
                        let idx = [base[0] + x, base[1] + y, base[2] + z];
                        if idx.iter().any(|&v| v < 0) {
                            return invalid("Tile index lies below the lattice origin");
                        }
                        indices.push(idx.map(|v| v as usize));
                        eps.push(tile.permittivity);
                    }
                }
            }
        }
        materialize(lattice_id, self.summary.clone(), indices, eps)
    }
}

fn get<'a>(value: &'a Value, key: &str, name: &str) -> Result<&'a Value> {
    value.get(key).ok_or_else(|| ApiError::invalid(format!("{name} is required")))
}

fn finite(value: Option<&Value>, name: &str) -> Result<f64> {
    match value.and_then(Value::as_f64) {
        Some(x) if x.is_finite() => Ok(x),
        _ => invalid(format!("{name} must be a finite number")),
    }
}

fn vector3(value: Option<&Value>, name: &str) -> Result<[f64; 3]> {
    match value.and_then(Value::as_array) {
        Some(items) if items.len() == 3 => {
            let mut out = [0.0; 3];
            for (slot, item) in out.iter_mut().zip(items) {
                *slot = finite(Some(item), name)?;
            }
            Ok(out)
        }
        _ => invalid(format!("{name} must have 3 numbers")),
    }
}

fn lens_id(lens: &Value) -> Result<String> {
    match lens.get("id") {
        None | Some(Value::Null) => Ok("None".into()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Number(n)) if n.is_i64() || n.is_u64() => Ok(n.to_string()),
        Some(_) => invalid("Lens id must be a string"),
    }
}

fn grid_shape(lens: &Value) -> Result<[i64; 2]> {
    match lens.get("grid_shape").and_then(Value::as_array) {
        Some(items) if items.len() == 2 => {
            let mut out = [0; 2];
            for (slot, item) in out.iter_mut().zip(items) {
                *slot = item
                    .as_i64()
                    .filter(|&v| (1..=1 << 20).contains(&v))
                    .ok_or_else(|| ApiError::invalid("grid_shape must contain two positive integers"))?;
            }
            Ok(out)
        }
        _ => invalid("grid_shape must contain two positive integers"),
    }
}

fn size2(lens: &Value) -> Result<[f64; 2]> {
    match lens.get("size_m").and_then(Value::as_array) {
        Some(items) if items.len() == 2 => {
            let w = finite(items.first(), "size_m")?;
            let h = finite(items.get(1), "size_m")?;
            if w <= 0.0 || h <= 0.0 {
                return invalid("size_m must be positive");
            }
            Ok([w, h])
        }
        _ => invalid("size_m must have 2 numbers"),
    }
}

fn rotation_deg(lens: &Value) -> Result<[f64; 3]> {
    let transform = get(lens, "transform", "lens transform")?;
    match transform.get("rotation_deg") {
        None => Ok([0.0; 3]),
        value => vector3(value, "rotation_deg"),
    }
}

/// The scene's admitted `solver.max_voxels` (original default 384, contract 1-2000).
pub fn scene_max_voxels(spec: &Value) -> Result<usize> {
    let solver = get(spec, "solver", "spec.solver")?;
    match solver.get("max_voxels") {
        None => Ok(DEFAULT_SCENE_MAX_VOXELS),
        Some(value) => value
            .as_u64()
            .filter(|&v| (1..=MAX_SCENE_VOXELS as u64).contains(&v))
            .map(|v| v as usize)
            .ok_or_else(|| ApiError::invalid("solver.max_voxels must be an integer from 1 to 2000")),
    }
}

/// Original `uniform_voxelize_candidate(spec, candidate)` admission summary:
/// exact uniform representation of the stepped solid or the original refusal.
/// Uses per-tile integer arithmetic only; call [`UniformCandidate::materialize`]
/// for an admitted solve.
pub fn uniform_voxelize_candidate(
    spec: &Value,
    candidate: &Value,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<UniformCandidate> {
    check()?;
    let solver = get(spec, "solver", "spec.solver")?;
    let requested = solver.get("voxel_size_m").and_then(Value::as_f64).unwrap_or(f64::NAN);
    if !requested.is_finite() || requested <= 0.0 {
        return invalid("voxel_size_m must be positive");
    }
    let lower = vector3(solver.get("domain_min_m"), "domain_min_m")?;
    let upper = vector3(solver.get("domain_max_m"), "domain_max_m")?;
    let lenses = candidate.get("lenses").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
    if lenses.is_empty() {
        return invalid("Uniform-grid path needs at least one physical lens");
    }
    let frequencies = spec
        .get("frequencies_Hz")
        .and_then(Value::as_array)
        .filter(|f| !f.is_empty())
        .ok_or_else(|| ApiError::invalid("frequencies_Hz must be a nonempty list"))?;
    let mut frequency = f64::NEG_INFINITY;
    for f in frequencies {
        let f = finite(Some(f), "frequencies_Hz")?;
        if f <= 0.0 {
            return invalid("frequencies_Hz must be positive");
        }
        if f > frequency {
            frequency = f;
        }
    }
    // Pass 1: common rotation, pitches and material admission.
    let mut rotation_deg_common: Option<[f64; 3]> = None;
    let mut bound = f64::INFINITY;
    let mut materials = Vec::with_capacity(lenses.len());
    for lens in lenses {
        if lens.get("family").and_then(Value::as_str) != Some("dielectric_thickness")
            || lens.get("interaction").and_then(Value::as_str) != Some("transmissive")
        {
            return invalid("PNGF dielectric evaluation requires a realized transmissive thickness lens; no phase sheet or metal-backed substitution");
        }
        let material = get(lens, "material", "lens material")?;
        let eps = material_permittivity(
            finite(material.get("epsilon_r"), "epsilon_r")?,
            finite(material.get("loss_tangent"), "loss_tangent")?,
        );
        if !passive_low_contrast(eps) {
            return invalid("Volume PNGF only admits passive low-contrast dielectrics, Re(epsilon) from 1 to 4 and -1<=Im(epsilon)<=0");
        }
        materials.push(eps);
        let pitch = phase_bound_pitch(frequency, eps);
        if pitch < bound {
            bound = pitch;
        }
        let rotation = rotation_deg(lens)?;
        match rotation_deg_common {
            None => rotation_deg_common = Some(rotation),
            Some(common) if common != rotation => {
                return invalid("Uniform-grid path requires every physical lens to share one rotation; lenses with different rotations are not representable on one lattice");
            }
            Some(_) => {}
        }
    }
    let rotation_deg_common = rotation_deg_common.unwrap_or([0.0; 3]);
    let target = if bound < requested { bound } else { requested };
    let mut pitches: Option<[f64; 3]> = None;
    for lens in lenses {
        let [nx, ny] = grid_shape(lens)?;
        let [width, height] = size2(lens)?;
        let step = lens.get("thickness_step_m").and_then(Value::as_f64).unwrap_or(f64::NAN);
        if step <= 0.0 || !step.is_finite() {
            return invalid("thickness_step_m must be positive for the uniform-grid path");
        }
        let (_, px) = divide_exactly(width / nx as f64, target)?;
        let (_, py) = divide_exactly(height / ny as f64, target)?;
        let (_, pz) = divide_exactly(step, target)?;
        let candidate_pitch = [px, py, pz];
        match pitches {
            None => pitches = Some(candidate_pitch),
            Some(p) => {
                // np.allclose(pitches, candidate, rtol=1e-12, atol=0)
                if (0..3).any(|a| (p[a] - candidate_pitch[a]).abs() > 1e-12 * candidate_pitch[a].abs()) {
                    return invalid("Uniform-grid path requires every physical lens to share one lattice pitch; tile sizes or thickness steps differ");
                }
            }
        }
    }
    let pitches = pitches.unwrap_or([f64::NAN; 3]);
    let max_pitch = pitches[0].max(pitches[1]).max(pitches[2]);
    let min_pitch = pitches[0].min(pitches[1]).min(pitches[2]);
    if max_pitch / min_pitch > MAX_ASPECT_RATIO + 1e-10 {
        return invalid("Volume cells have aspect ratio above 1.5; select a finer isotropic mesh compatible with the physical thickness");
    }
    let rotation = rotation_matrix(rotation_deg_common)?;
    // Pass 2: per-tile integer lattice arithmetic in half-pitch units of the first
    // lens' frame (cell centres sit at half-integers, so doubling keeps exact integers).
    let origin0 = vector3(get(&lenses[0], "transform", "lens transform")?.get("position_m"), "position_m")?;
    let mut tiles: Vec<LatticeTile> = Vec::new();
    let mut layers_per_tile = OrderedLayers::default();
    for (lens_index, (lens, &eps)) in lenses.iter().zip(&materials).enumerate() {
        check()?;
        let [nx, ny] = grid_shape(lens)?;
        let [width, height] = size2(lens)?;
        let thickness = lens
            .get("thickness_m")
            .and_then(Value::as_array)
            .ok_or_else(|| ApiError::invalid("thickness_m must be a list"))?;
        if thickness.len() as u64 != (nx as u64) * (ny as u64) {
            return invalid("thickness_m must contain one value per grid tile");
        }
        let position = vector3(get(lens, "transform", "lens transform")?.get("position_m"), "position_m")?;
        let delta: [f64; 3] = std::array::from_fn(|a| position[a] - origin0[a]);
        let offset = rotate_transpose(&rotation, delta);
        let mut shift2 = [0i64; 3];
        for a in 0..3 {
            let ratio = offset[a] / pitches[a];
            let rounded = ratio.round_ties_even();
            if !ratio.is_finite() || (ratio - rounded).abs() > 1e-9 {
                return invalid("Physical lenses are not commensurate with one uniform lattice (positions differ by non-integer pitch multiples); not representable without changing geometry");
            }
            shift2[a] = 2 * round_ties_even_i64(ratio, "lens offset")?;
        }
        let mx = round_ties_even_i64(width / nx as f64 / pitches[0], "tile subdivision")?;
        let my = round_ties_even_i64(height / ny as f64 / pitches[1], "tile subdivision")?;
        let is_circle = lens.get("shape").and_then(Value::as_str) == Some("circle");
        let id = lens_id(lens)?;
        let mut layers = vec![0i64; thickness.len()];
        for iy in 0..ny {
            for ix in 0..nx {
                let flat = (iy * nx + ix) as usize;
                let h = finite(thickness.get(flat), "thickness_m")?;
                if h <= 0.0 {
                    continue;
                }
                let cx = (ix as f64 + 0.5) * width / nx as f64 - width / 2.0;
                let cy = (iy as f64 + 0.5) * height / ny as f64 - height / 2.0;
                let (u, v) = (cx / (width / 2.0), cy / (height / 2.0));
                if is_circle && u * u + v * v > 1.0 {
                    continue;
                }
                let units = h / pitches[2];
                if (units - units.round_ties_even()).abs() * pitches[2] > 1e-12 {
                    let step = lens.get("thickness_step_m").and_then(Value::as_f64).unwrap_or(f64::NAN);
                    return invalid(format!(
                        "Tile thickness {} m of lens {} is not an exact multiple of the vertical pitch {} m (thickness_step_m/{}); the uniform-grid path does not round geometry",
                        python_g(h, 9),
                        id,
                        python_g(pitches[2], 9),
                        (step / pitches[2]).round_ties_even()
                    ));
                }
                let layer = round_ties_even_i64(units, "tile layers")?;
                layers[flat] = layer;
                // First cell centre of this tile in half-pitch units: 2*shift + 2*ix*mx - nx*mx + 1.
                let start2 = [
                    checked3(shift2[0], 2 * ix, mx, nx)?,
                    checked3(shift2[1], 2 * iy, my, ny)?,
                    shift2[2] + 1,
                ];
                tiles.push(LatticeTile { lens_index, start2, extent: [mx, my, layer], permittivity: eps });
            }
        }
        layers_per_tile.insert(id, layers);
    }
    if tiles.is_empty() {
        return invalid("Uniform-grid path found no material cells (zero thickness everywhere)");
    }
    let parity = tiles[0].start2.map(|v| v.rem_euclid(2));
    if tiles.iter().any(|t| t.start2.map(|v| v.rem_euclid(2)) != parity) {
        return invalid("Physical lenses are offset by half a lattice pitch from each other; not representable on one uniform lattice");
    }
    let mut low2 = [i64::MAX; 3];
    let mut high2 = [i64::MIN; 3];
    let mut count: u128 = 0;
    for tile in &tiles {
        for a in 0..3 {
            low2[a] = low2[a].min(tile.start2[a]);
            high2[a] = high2[a].max(tile.start2[a] + 2 * (tile.extent[a] - 1));
        }
        let cells = tile.extent.iter().try_fold(1u128, |v, &e| v.checked_mul(e.max(0) as u128))
            .ok_or_else(|| ApiError::invalid("Uniform lattice cell count exceeds the checked range"))?;
        count = count.checked_add(cells)
            .ok_or_else(|| ApiError::invalid("Uniform lattice cell count exceeds the checked range"))?;
    }
    let mut shape = [0usize; 3];
    for a in 0..3 {
        let n = (high2[a] - low2[a]).div_euclid(2) + 1;
        if n < 1 {
            return invalid("Uniform-grid path found no material cells (zero thickness everywhere)");
        }
        shape[a] = usize::try_from(n).map_err(|_| ApiError::invalid("Lattice shape exceeds the checked range"))?;
    }
    let count = usize::try_from(count)
        .ok()
        .filter(|&c| c > 0)
        .ok_or_else(|| ApiError::invalid("Uniform-grid path found no material cells (zero thickness everywhere)"))?;
    // Tiles of one lens are disjoint by construction; tiles of different lenses must not overlap.
    for a in 0..tiles.len() {
        if a % 256 == 0 {
            check()?;
        }
        for b in a + 1..tiles.len() {
            if tiles[a].lens_index == tiles[b].lens_index {
                continue;
            }
            let (sa, ea, sb, eb) = (tiles[a].start2, tiles[a].extent, tiles[b].start2, tiles[b].extent);
            if (0..3).all(|i| sa[i] <= sb[i] + 2 * (eb[i] - 1) && sb[i] <= sa[i] + 2 * (ea[i] - 1)) {
                return invalid("Physical lenses overlap on the lattice; separate the lenses");
            }
        }
    }
    let low_m: [f64; 3] = std::array::from_fn(|a| low2[a] as f64 * pitches[a] / 2.0);
    let rotated = rotate(&rotation, low_m);
    let origin: [f64; 3] = std::array::from_fn(|a| rotated[a] + origin0[a]);
    // Domain check on every tile's world bounding box (the exact union of its cells).
    for (index, tile) in tiles.iter().enumerate() {
        if index % 1024 == 0 {
            check()?;
        }
        let lo: [f64; 3] = std::array::from_fn(|a| (tile.start2[a] - low2[a]) as f64 / 2.0 * pitches[a] - pitches[a] / 2.0);
        let hi: [f64; 3] = std::array::from_fn(|a| lo[a] + tile.extent[a] as f64 * pitches[a]);
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for corner in 0..8 {
            let c = [
                if corner & 4 == 0 { lo[0] } else { hi[0] },
                if corner & 2 == 0 { lo[1] } else { hi[1] },
                if corner & 1 == 0 { lo[2] } else { hi[2] },
            ];
            let w = rotate(&rotation, c);
            for a in 0..3 {
                let v = w[a] + origin[a];
                min[a] = min[a].min(v);
                max[a] = max[a].max(v);
            }
        }
        if (0..3).any(|a| min[a] < lower[a] - 1e-12 || max[a] > upper[a] + 1e-12) {
            return invalid("Physical lens extends outside the explicitly bounded full-wave domain; update domain bounds");
        }
    }
    let summary = LatticeSummary { origin_m: origin, rotation, pitch_m: pitches, shape, count, tile_count: tiles.len() };
    let padded = summary.padded_shape()?;
    let geometry = GeometryEvidence {
        voxel_count: count,
        requested_voxel_size_m: requested,
        phase_bound_pitch_m: bound,
        selected_pitch_m: pitches,
        pitch_refined_below_request: max_pitch < requested * (1.0 - 1e-12),
        lattice_shape: shape,
        padded_fft_shape: padded,
        maximum_cell_aspect_ratio: max_pitch / min_pitch,
        cell_volume_m3: summary.cell_volume_m3(),
        lattice_origin_m: origin,
        rotation_deg: rotation_deg_common,
        thickness_layers_per_tile: layers_per_tile,
        voxel_representation: REPRESENTATION,
        material_epsilon_real: materials.iter().map(|e| e.re).collect(),
        material_epsilon_imag: materials.iter().map(|e| e.im).collect(),
    };
    Ok(UniformCandidate { summary, tiles, low2, geometry })
}

/// `shift2 + 2*i*m - n*m + 1` with checked arithmetic.
fn checked3(shift2: i64, two_i: i64, m: i64, n: i64) -> Result<i64> {
    two_i
        .checked_mul(m)
        .and_then(|a| n.checked_mul(m).and_then(|b| a.checked_sub(b)))
        .and_then(|v| v.checked_add(shift2))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| ApiError::invalid("Lattice tile offset exceeds the checked integer range"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ok() -> impl FnMut() -> Result<()> {
        || Ok(())
    }

    /// Mirrors test_pngf_fft.fft_scene: a 1.4 mm square, two 0.1 mm layers.
    fn scene(thickness: f64) -> (Value, Value) {
        let spec = json!({
            "frequencies_Hz": [63e9],
            "solver": {"voxel_size_m": 1e-4, "max_voxels": 2000,
                       "domain_min_m": [-0.004, -0.004, 0.009], "domain_max_m": [0.004, 0.004, 0.012]}
        });
        let candidate = json!({"id": "physical-fft", "lenses": [{
            "id": "lens-a", "family": "dielectric_thickness", "interaction": "transmissive",
            "material": {"epsilon_r": 2.57, "loss_tangent": 0.015},
            "transform": {"position_m": [0.0, 0.0, 0.01], "rotation_deg": [0.0, 0.0, 0.0]},
            "grid_shape": [1, 1], "size_m": [1.4e-3, 1.4e-3], "thickness_m": [thickness],
            "thickness_step_m": 1e-4
        }]});
        (spec, candidate)
    }

    #[test]
    fn exact_scene_lattice_matches_original_counts_and_order() {
        let (spec, candidate) = scene(2e-4);
        let admitted = uniform_voxelize_candidate(&spec, &candidate, &mut ok()).unwrap();
        assert_eq!(admitted.summary.count, 392);
        assert_eq!(admitted.summary.shape, [14, 14, 2]);
        assert_eq!(admitted.geometry.padded_fft_shape, [28, 28, 4]);
        for (p, e) in admitted.geometry.selected_pitch_m.iter().zip([1e-4; 3]) {
            assert!((p - e).abs() <= 1e-12 * e);
        }
        assert_eq!(admitted.geometry.thickness_layers_per_tile.0, vec![("lens-a".to_string(), vec![2])]);
        let lattice = admitted.materialize("lattice-test", 2000, &mut ok()).unwrap();
        assert_eq!(lattice.count(), 392);
        // meshgrid ij order: z fastest, then y, then x.
        assert_eq!(&lattice.indices()[..3], &[[0, 0, 0], [0, 0, 1], [0, 1, 0]]);
        let first = lattice.positions_m()[0];
        assert!((first[0] + 6.5e-4).abs() < 1e-15 && (first[2] - 0.01005).abs() < 1e-15);
        assert_eq!(lattice.padded_flat()[1], 1);
        assert_eq!(lattice.padded_flat()[2], 4);
        // Count admission precedes materialization.
        assert!(admitted.materialize("lattice-test", 390, &mut ok()).is_err());
    }

    #[test]
    fn non_multiple_thickness_rotation_material_overlap_domain_and_parity_refuse() {
        let (spec, candidate) = scene(2.5e-4);
        let error = uniform_voxelize_candidate(&spec, &candidate, &mut ok()).unwrap_err();
        assert!(error.message.contains("not an exact multiple"), "{}", error.message);
        assert!(error.message.contains("Tile thickness 0.00025 m"), "{}", error.message);
        let (spec, mut candidate) = scene(2e-4);
        let mut second = candidate["lenses"][0].clone();
        second["transform"] = json!({"position_m": [0.0, 0.0, 0.011], "rotation_deg": [0.0, 0.0, 30.0]});
        candidate["lenses"].as_array_mut().unwrap().push(second.clone());
        let error = uniform_voxelize_candidate(&spec, &candidate, &mut ok()).unwrap_err();
        assert!(error.message.contains("share one rotation"));
        // Overlap: the same lens twice at the same position.
        second["transform"] = json!({"position_m": [0.0, 0.0, 0.01], "rotation_deg": [0.0, 0.0, 0.0]});
        candidate["lenses"][1] = second.clone();
        let error = uniform_voxelize_candidate(&spec, &candidate, &mut ok()).unwrap_err();
        assert!(error.message.contains("overlap"));
        // Half-pitch offset: commensurate integer check fails at 0.5 pitch.
        second["transform"]["position_m"] = json!([0.0, 0.0, 0.01105]);
        candidate["lenses"][1] = second.clone();
        let error = uniform_voxelize_candidate(&spec, &candidate, &mut ok()).unwrap_err();
        assert!(error.message.contains("not commensurate"));
        // Disjoint commensurate stack is admitted with exact count.
        second["transform"]["position_m"] = json!([0.0, 0.0, 0.0105]);
        candidate["lenses"][1] = second.clone();
        let both = uniform_voxelize_candidate(&spec, &candidate, &mut ok()).unwrap();
        assert_eq!(both.summary.count, 784);
        assert_eq!(both.summary.shape, [14, 14, 7]);
        // Domain refusal.
        let (mut spec, candidate) = scene(2e-4);
        spec["solver"]["domain_max_m"] = json!([0.004, 0.004, 0.0101]);
        let error = uniform_voxelize_candidate(&spec, &candidate, &mut ok()).unwrap_err();
        assert!(error.message.contains("outside the explicitly bounded"));
        // Material outside the passive low-contrast bounds.
        let (spec, mut candidate) = scene(2e-4);
        candidate["lenses"][0]["material"]["epsilon_r"] = json!(4.5);
        let error = uniform_voxelize_candidate(&spec, &candidate, &mut ok()).unwrap_err();
        assert!(error.message.contains("passive low-contrast"));
        candidate["lenses"][0]["material"]["epsilon_r"] = json!(2.57);
        candidate["lenses"][0]["interaction"] = json!("reflective");
        assert!(uniform_voxelize_candidate(&spec, &candidate, &mut ok()).is_err());
    }

    #[test]
    fn circle_mask_uses_original_tile_centres_and_layers() {
        let (spec, mut candidate) = scene(2e-4);
        let lens = &mut candidate["lenses"][0];
        lens["grid_shape"] = json!([3, 3]);
        lens["shape"] = json!("circle");
        lens["size_m"] = json!([1.5e-3, 1.5e-3]);
        lens["thickness_m"] = json!([1e-4, 2e-4, 1e-4, 2e-4, 3e-4, 2e-4, 1e-4, 2e-4, 0.0]);
        let admitted = uniform_voxelize_candidate(&spec, &candidate, &mut ok()).unwrap();
        // Corner centres lie at normalized radius sqrt(2)*2/3 < 1, so they are kept.
        assert_eq!(admitted.geometry.thickness_layers_per_tile.0[0].1, vec![1, 2, 1, 2, 3, 2, 1, 2, 0]);
        assert_eq!(admitted.summary.count, 25 * 14);
        assert_eq!(admitted.tiles.len(), 8);
    }

    #[test]
    fn mask_lattice_requires_finite_positive_bounded_input() {
        let eps = Permittivity::Uniform(Complex64::new(2.57, -0.03855));
        assert!(lattice_from_mask("m", &[false; 8], [2, 2, 2], [1e-4; 3], [0.0; 3], &eps, None).is_err());
        assert!(lattice_from_mask("m", &[true; 8], [2, 2, 2], [1e-4, 1e-4, 2e-4], [0.0; 3], &eps, None).is_err());
        assert!(lattice_from_mask("m", &[true; 8], [2, 2, 2], [1e-4, 1e-4, -1e-4], [0.0; 3], &eps, None).is_err());
        let mut bad = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        bad[1][2] = f64::NAN;
        assert!(lattice_from_mask("m", &[true; 8], [2, 2, 2], [1e-4; 3], [0.0; 3], &eps, Some(bad)).is_err());
        assert!(lattice_from_mask("", &[true; 8], [2, 2, 2], [1e-4; 3], [0.0; 3], &eps, None).is_err());
        let mut mask = [true; 8];
        mask[3] = false;
        let lattice = lattice_from_mask("m", &mask, [2, 2, 2], [1e-4; 3], [0.0; 3], &eps, None).unwrap();
        assert_eq!(lattice.count(), 7);
        assert_eq!(lattice.indices()[3], [1, 0, 0]);
        assert_eq!(lattice.padded_flat()[3], 16);
    }

    #[test]
    fn numpy_helpers_follow_original_formulas() {
        let q = numpy_divide(Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0));
        assert!((q - Complex64::new(-0.2, 0.4)).norm() < 1e-16);
        let r = numpy_sqrt(Complex64::new(2.57, -0.03855));
        assert!((r * r - Complex64::new(2.57, -0.03855)).norm() < 1e-15);
        assert_eq!(python_g(2.5e-4, 9), "0.00025");
        assert_eq!(python_g(1.5e-7, 4), "1.5e-07");
        assert_eq!(python_e(3.2e-11, 3), "3.200e-11");
        assert_eq!(divide_exactly(1.4e-3, 1e-4).unwrap().0, 14);
    }
}
