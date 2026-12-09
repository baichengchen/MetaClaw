//! Radiative element fields of the planar lens source model.
//!
//! Numerical port of `_response`, `source_fields` and `source_basis` from
//! python/metaclaw_solvers/lens/analytical.py (lines 112-167). Conventions are
//! unchanged: SI units, phases use exp(+j omega t), every physical element
//! radiates the outgoing spherical wave `exp(-j k R) / R` in relative units,
//! the element polarization and broadside normal are rotated by
//! `R_world @ R_element` (pose rotation times the optional custom element
//! rotation), `isotropic_scalar` carries the rotated polarization vector
//! unchanged, `dipole_radiative` projects it onto the plane transverse to the
//! propagation direction, and `cosine` additionally multiplies by
//! `max(direction . normal, 0)`, i.e. radiates into the front half-space only.
//! The common complex element response is the linear interpolation of
//! `frequency_response` rows (real and imaginary parts separately, like
//! `np.interp`; no extrapolation, duplicate frequencies refused) or, when no
//! rows are given, the scalar `response`; custom elements multiply by their own
//! `response`. Observation points closer than `1e-4` wavelengths to an element
//! are refused as singular, exactly like the reference.
//!
//! [`source_fields`] contracts the element fields with the unit-L2 excitation
//! weights of [`crate::planar_weights::excitation_weights`] (explicit receive
//! weights conjugated for `rx`), summing elements in ascending index order. It
//! streams one element at a time, so the complete `[points, 3, elements]` basis
//! is never allocated; the explicit [`source_basis`] is bounded by
//! [`MAX_BASIS_BYTES`]. Polarization vectors are used as declared and must be
//! unit vectors within the contract tolerance; nothing is renormalized.
//!
//! This is the analytical radiative approximation only: no mutual coupling,
//! no reactive fields, no H field, no power normalization and no Maxwell or
//! full-wave qualification. Every invalid, nonfinite, out-of-bound, unknown
//! model or oversize input is an `Err(ApiError)`; nothing here panics on data.
use crate::planar_weights::{C0, aperture_elements, excitation_weights, rotation_matrix};
use metaclaw_contracts::{ApiError, ScalarType, checked_array_bytes};
use num_complex::Complex64;
use serde_json::Value;
use std::f64::consts::PI;

type Result<T> = std::result::Result<T, ApiError>;
type Matrix = [[f64; 3]; 3];

/// Largest explicit basis accepted by [`source_basis`]: 128 MiB of complex
/// entries, i.e. `points * 3 * elements * 16` bytes (8 388 608 entries).
pub const MAX_BASIS_BYTES: usize = 128 << 20;
/// Observation points closer than this many wavelengths to an element are
/// refused as singular (`C0 / frequency * 1e-4` in the reference).
pub const SINGULAR_RADIUS_WAVELENGTHS: f64 = 1e-4;
/// Magnitude bound of every generic contract number (`lens_contract._number`).
const MAX_MAGNITUDE: f64 = 1e6;
/// Frequency bounds in hertz (`lens_contract` scene and response validation).
const FREQUENCY_RANGE: (f64, f64) = (1e6, 1e12);
/// Unit-vector tolerance on |v|^2 - 1 (`lens_contract._unit`).
const UNIT_TOLERANCE: f64 = 1e-6;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(ApiError::invalid(message))
}

fn number(value: Option<&Value>, name: &str, low: f64, high: f64) -> Result<f64> {
    match value.and_then(Value::as_f64) {
        Some(x) if x.is_finite() && (low..=high).contains(&x) => Ok(x),
        _ => invalid(format!(
            "{name} must be a finite number between {low:e} and {high:e}"
        )),
    }
}

fn string<'a>(value: Option<&'a Value>, name: &str) -> Result<&'a str> {
    value
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid(format!("{name} must be a string")))
}

fn vector3(value: Option<&Value>, name: &str) -> Result<[f64; 3]> {
    let Some(items) = value.and_then(Value::as_array) else {
        return invalid(format!("{name} must have 3 numbers"));
    };
    if items.len() != 3 {
        return invalid(format!("{name} must have 3 numbers"));
    }
    let mut out = [0.0; 3];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = number(Some(item), name, -MAX_MAGNITUDE, MAX_MAGNITUDE)?;
    }
    Ok(out)
}

/// Declared unit vector; refused (never renormalized) outside the contract tolerance.
fn unit3(value: Option<&Value>, name: &str) -> Result<[f64; 3]> {
    let v = vector3(value, name)?;
    if (dot(v, v) - 1.0).abs() > UNIT_TOLERANCE {
        return invalid(format!("{name} must be a unit vector"));
    }
    Ok(v)
}

/// `[re, im]` pair with each part finite and within the contract magnitude bound.
fn complex_pair(value: Option<&Value>, name: &str) -> Result<Complex64> {
    let Some(items) = value.and_then(Value::as_array) else {
        return invalid(format!("{name} must have 2 numbers"));
    };
    if items.len() != 2 {
        return invalid(format!("{name} must have 2 numbers"));
    }
    Ok(Complex64::new(
        number(items.first(), name, -MAX_MAGNITUDE, MAX_MAGNITUDE)?,
        number(items.get(1), name, -MAX_MAGNITUDE, MAX_MAGNITUDE)?,
    ))
}

fn frequency_value(value: f64, name: &str) -> Result<f64> {
    if value.is_finite() && (FREQUENCY_RANGE.0..=FREQUENCY_RANGE.1).contains(&value) {
        Ok(value)
    } else {
        invalid(format!(
            "{name} must be a finite number between {:e} and {:e}",
            FREQUENCY_RANGE.0, FREQUENCY_RANGE.1
        ))
    }
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

/// Left-to-right `a0 b0 + a1 b1 + a2 b2`, the order of a NumPy 3-vector product.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn matmul(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    })
}

fn apply(m: Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

fn validate_points(points: &[[f64; 3]]) -> Result<()> {
    if points
        .iter()
        .all(|p| p.iter().all(|x| x.is_finite() && x.abs() <= MAX_MAGNITUDE))
    {
        Ok(())
    } else {
        invalid(format!(
            "observation points must contain finite numbers within +/-{MAX_MAGNITUDE:e}"
        ))
    }
}

fn check_weights(weights: &[Complex64], elements: usize) -> Result<()> {
    if weights.len() != elements {
        return invalid(format!(
            "Field contraction requires {elements} complex weights"
        ));
    }
    if weights.iter().all(|w| w.re.is_finite() && w.im.is_finite()) {
        Ok(())
    } else {
        invalid("Excitation weights must be finite")
    }
}

/// Physical element radiation model named by `aperture.element_model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementModel {
    /// The rotated polarization vector times the scalar spherical wave.
    IsotropicScalar,
    /// The polarization projected onto the transverse plane of each propagation direction.
    DipoleRadiative,
    /// The transverse projection times `max(direction . normal, 0)`: front half-space only.
    Cosine,
}

impl ElementModel {
    /// Parse the contract name. Any other name is refused: there is no
    /// fallback model for an unknown physical element description.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "isotropic_scalar" => Ok(Self::IsotropicScalar),
            "dipole_radiative" => Ok(Self::DipoleRadiative),
            "cosine" => Ok(Self::Cosine),
            _ => invalid(format!(
                "element_model {name:?} is not an implemented source model (isotropic_scalar, dipole_radiative, cosine)"
            )),
        }
    }

    /// Contract name of the model.
    pub fn name(self) -> &'static str {
        match self {
            Self::IsotropicScalar => "isotropic_scalar",
            Self::DipoleRadiative => "dipole_radiative",
            Self::Cosine => "cosine",
        }
    }
}

/// Unweighted physical element fields with explicit shape `[points, 3, elements]`.
///
/// The data is contiguous in C order like the NumPy `[P, 3, N]` array: entry
/// `(point, component, element)` sits at `(point * 3 + component) * elements + element`.
/// Values are complex E-field components in relative units; the basis is
/// reusable across beam weights through [`SourceBasis::apply_weights`].
#[derive(Debug, Clone, PartialEq)]
pub struct SourceBasis {
    points: usize,
    elements: usize,
    data: Vec<Complex64>,
}

impl SourceBasis {
    /// `[points, 3, elements]`.
    pub fn shape(&self) -> [usize; 3] {
        [self.points, 3, self.elements]
    }

    /// Number of observation points (first axis).
    pub fn points(&self) -> usize {
        self.points
    }

    /// Number of physical elements (last axis).
    pub fn elements(&self) -> usize {
        self.elements
    }

    /// Contiguous C-order data of length `points * 3 * elements`.
    pub fn data(&self) -> &[Complex64] {
        &self.data
    }

    /// Take the contiguous data, giving up the shape bookkeeping.
    pub fn into_data(self) -> Vec<Complex64> {
        self.data
    }

    /// Flat index of `(point, component, element)`, `None` when out of range.
    pub fn index(&self, point: usize, component: usize, element: usize) -> Option<usize> {
        if point < self.points && component < 3 && element < self.elements {
            Some((point * 3 + component) * self.elements + element)
        } else {
            None
        }
    }

    /// Entry `(point, component, element)`, `None` when out of range.
    pub fn get(&self, point: usize, component: usize, element: usize) -> Option<Complex64> {
        self.index(point, component, element).map(|i| self.data[i])
    }

    /// `basis @ weights`: for every point and component, the sum over elements
    /// of `basis * weight` in ascending element order, starting from zero.
    /// Weights are used exactly as given (receive conjugation, if any, is the
    /// caller's or `excitation_weights`' responsibility); each must be finite.
    pub fn apply_weights(&self, weights: &[Complex64]) -> Result<Vec<[Complex64; 3]>> {
        check_weights(weights, self.elements)?;
        let zero = Complex64::new(0.0, 0.0);
        let mut out = vec![[zero; 3]; self.points];
        for (point, slot) in out.iter_mut().enumerate() {
            for (component, value) in slot.iter_mut().enumerate() {
                let start = (point * 3 + component) * self.elements;
                let row = &self.data[start..start + self.elements];
                let mut acc = zero;
                for (&basis, &weight) in row.iter().zip(weights) {
                    acc += basis * weight;
                }
                *value = acc;
            }
        }
        Ok(out)
    }
}

/// Common complex element response at `frequency` (port of `_response`).
///
/// With one or more `frequency_response` rows (`{"frequency_Hz", "response": [re, im]}`)
/// the rows are sorted by frequency, duplicate frequencies and any requested
/// frequency outside the covered interval are refused, and the real and
/// imaginary parts are interpolated linearly like `np.interp`. In that case the
/// scalar `response` is ignored, exactly as in the reference. Without rows the
/// scalar `response` (default `[1, 0]`) is returned.
pub fn element_response(aperture: &Value, frequency: f64) -> Result<Complex64> {
    if !aperture.is_object() {
        return invalid("aperture must be an object");
    }
    let frequency = frequency_value(frequency, "frequency_Hz")?;
    let rows: &[Value] = match aperture.get("frequency_response") {
        None | Some(Value::Null) => &[],
        Some(Value::Array(rows)) => rows.as_slice(),
        Some(_) => {
            return invalid("frequency_response must be a list of {frequency_Hz, response} rows");
        }
    };
    if rows.is_empty() {
        return match aperture.get("response") {
            None => Ok(Complex64::new(1.0, 0.0)),
            value => complex_pair(value, "response"),
        };
    }
    let mut table = Vec::with_capacity(rows.len());
    for row in rows {
        if !row.is_object() {
            return invalid(
                "frequency_response rows must be objects with frequency_Hz and response",
            );
        }
        table.push((
            number(
                row.get("frequency_Hz"),
                "response frequency",
                FREQUENCY_RANGE.0,
                FREQUENCY_RANGE.1,
            )?,
            complex_pair(row.get("response"), "frequency response")?,
        ));
    }
    // Stable sort by frequency, like `sorted(rows, key=frequency_Hz)`; all finite.
    table.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (first, last) = (table[0].0, table[table.len() - 1].0);
    let duplicated = table.windows(2).any(|pair| pair[0].0 == pair[1].0);
    if frequency < first || frequency > last || duplicated {
        return invalid(
            "Complex element response must cover every requested frequency without extrapolation",
        );
    }
    Ok(interpolate(frequency, &table))
}

/// `np.interp` on the real and imaginary parts of a sorted, duplicate-free
/// table whose interval contains `frequency`: `slope * (x - x_j) + y_j`, with
/// exact knots returned as stored.
fn interpolate(frequency: f64, table: &[(f64, Complex64)]) -> Complex64 {
    let last = table.len() - 1;
    if frequency >= table[last].0 {
        return table[last].1;
    }
    // Count of knots at or below `frequency` is at least one because
    // `frequency >= table[0].0` was established by the caller.
    let j = table.partition_point(|knot| knot.0 <= frequency).max(1) - 1;
    let (x0, y0) = table[j];
    let (x1, y1) = table[j + 1];
    if frequency == x0 {
        return y0;
    }
    let slope_re = (y1.re - y0.re) / (x1 - x0);
    let slope_im = (y1.im - y0.im) / (x1 - x0);
    Complex64::new(
        slope_re * (frequency - x0) + y0.re,
        slope_im * (frequency - x0) + y0.im,
    )
}

/// One physical element after rotation: world position, rotated polarization,
/// rotated broadside normal and the combined complex response.
struct Element {
    position: [f64; 3],
    polarization: [f64; 3],
    normal: [f64; 3],
    scale: Complex64,
}

/// Validated aperture at one frequency, ready for per-point evaluation.
struct Source {
    elements: Vec<Element>,
    model: ElementModel,
    wavenumber: f64,
    singular_radius: f64,
}

impl Source {
    fn prepare(aperture: &Value, frequency: f64) -> Result<Self> {
        if !aperture.is_object() {
            return invalid("aperture must be an object");
        }
        let frequency = frequency_value(frequency, "frequency_Hz")?;
        let positions = aperture_elements(aperture)?;
        let model = ElementModel::parse(string(aperture.get("element_model"), "element_model")?)?;
        let transform = aperture
            .get("transform")
            .ok_or_else(|| ApiError::invalid("aperture must contain an explicit transform"))?;
        let world = rotation_matrix(vector3(
            transform.get("rotation_deg"),
            "transform.rotation_deg",
        )?)?;
        let common = element_response(aperture, frequency)?;
        // The aperture polarization is always required, like `aperture["polarization"]`.
        let polarization = unit3(aperture.get("polarization"), "aperture.polarization")?;
        let custom: &[Value] = if string(aperture.get("kind"), "aperture.kind")? == "custom" {
            aperture
                .get("elements")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[])
        } else {
            &[]
        };
        let mut elements = Vec::with_capacity(positions.len());
        for (index, &position) in positions.iter().enumerate() {
            let element = custom.get(index);
            let angles = match element.and_then(|e| e.get("rotation_deg")) {
                None => [0.0; 3],
                value => vector3(value, "element.rotation_deg")?,
            };
            let local_polarization = match element.and_then(|e| e.get("polarization")) {
                None => polarization,
                value => unit3(value, "element.polarization")?,
            };
            let response = match element.and_then(|e| e.get("response")) {
                None => Complex64::new(1.0, 0.0),
                value => complex_pair(value, "element.response")?,
            };
            let rotation = matmul(world, rotation_matrix(angles)?);
            elements.push(Element {
                position,
                polarization: apply(rotation, local_polarization),
                normal: [rotation[0][2], rotation[1][2], rotation[2][2]],
                scale: common * response,
            });
        }
        Ok(Self {
            elements,
            model,
            wavenumber: 2.0 * PI * frequency / C0,
            singular_radius: C0 / frequency * SINGULAR_RADIUS_WAVELENGTHS,
        })
    }

    /// Field of one element at one point in the reference operand order:
    /// `((common * element) * exp(-j k R)) / R`, then the model projection.
    fn field(&self, element: &Element, point: [f64; 3]) -> Result<[Complex64; 3]> {
        let delta = minus(point, element.position);
        let radius = norm3(delta);
        if radius < self.singular_radius {
            return invalid(
                "An observation/lens point coincides with a source; radiative model is singular",
            );
        }
        let kr = self.wavenumber * radius;
        let wave = element.scale * Complex64::new(kr.cos(), -kr.sin());
        // NumPy divides a complex array by a real array as a multiply by 1/R.
        let inverse = 1.0 / radius;
        let mut response = Complex64::new(wave.re * inverse, wave.im * inverse);
        let out: [Complex64; 3] = match self.model {
            ElementModel::IsotropicScalar => element.polarization.map(|p| response * p),
            model => {
                let direction = delta.map(|d| d / radius);
                let radial = dot(direction, element.polarization);
                let transverse: [f64; 3] =
                    std::array::from_fn(|i| element.polarization[i] - direction[i] * radial);
                if model == ElementModel::Cosine {
                    let cosine = dot(direction, element.normal);
                    let front = if cosine > 0.0 { cosine } else { 0.0 };
                    response = Complex64::new(response.re * front, response.im * front);
                }
                transverse.map(|t| response * t)
            }
        };
        if out.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            Ok(out)
        } else {
            invalid("Radiative field evaluation produced a nonfinite value")
        }
    }
}

/// Number of basis entries for `points x 3 x elements`, refused above
/// [`MAX_BASIS_BYTES`] before anything is allocated; zero points is an empty basis.
fn basis_entries(points: usize, elements: usize) -> Result<usize> {
    if points == 0 {
        return Ok(0);
    }
    let bytes = checked_array_bytes(&[points, 3, elements], ScalarType::Complex64)?;
    if bytes > MAX_BASIS_BYTES {
        return invalid(format!(
            "Explicit source basis of {points} points x 3 x {elements} elements needs {bytes} bytes, above the {MAX_BASIS_BYTES}-byte bound; use source_fields, which streams elements"
        ));
    }
    Ok(points * 3 * elements)
}

/// Unweighted physical element fields `[points, 3, elements]` at `frequency`,
/// reusable across beam weights (port of `source_basis`).
///
/// `aperture` is the lens-scene aperture object (`kind`, `counts`, `pitch_m`,
/// `elements`, `transform`, `polarization`, `element_model`, `response`,
/// `frequency_response`). Points must be finite and within the contract
/// magnitude bound; a point within `1e-4` wavelengths of any element is
/// refused as singular; a basis larger than [`MAX_BASIS_BYTES`] is refused
/// before allocation.
pub fn source_basis(aperture: &Value, points: &[[f64; 3]], frequency: f64) -> Result<SourceBasis> {
    let count = aperture_elements(aperture)?.len();
    source_basis_range_with(aperture, points, frequency, 0..count, &mut || Ok(()))
}

/// Exact contiguous element slice for memory-bounded channel reconstruction.
/// Only storage is blocked: every requested source element is still evaluated.
pub fn source_basis_range_with(
    aperture: &Value,
    points: &[[f64; 3]],
    frequency: f64,
    columns: std::ops::Range<usize>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<SourceBasis> {
    check()?;
    let source = Source::prepare(aperture, frequency)?;
    validate_points(points)?;
    if columns.start >= columns.end || columns.end > source.elements.len() {
        return invalid("Source basis element range is empty or outside the aperture");
    }
    let elements = columns.len();
    let entries = basis_entries(points.len(), elements)?;
    let mut data = vec![Complex64::new(0.0, 0.0); entries];
    for (point_index, &point) in points.iter().enumerate() {
        if point_index % 256 == 0 {
            check()?;
        }
        for (element_index, element) in source.elements[columns.clone()].iter().enumerate() {
            let field = source.field(element, point)?;
            for (component, value) in field.into_iter().enumerate() {
                data[(point_index * 3 + component) * elements + element_index] = value;
            }
        }
    }
    Ok(SourceBasis {
        points: points.len(),
        elements,
        data,
    })
}

/// Complex `[points][3]` radiative E in relative units for explicit element
/// weights, streaming one element at a time so the `[points, 3, elements]`
/// basis is never allocated. Elements are summed in ascending index order from
/// zero, bit-for-bit the same arithmetic as [`SourceBasis::apply_weights`].
/// Weights are used as given and must be finite, one per physical element.
pub fn weighted_source_fields(
    aperture: &Value,
    points: &[[f64; 3]],
    frequency: f64,
    weights: &[Complex64],
) -> Result<Vec<[Complex64; 3]>> {
    weighted_source_fields_with(aperture, points, frequency, weights, &mut || Ok(()))
}

/// The same contraction with caller-owned cancellation/deadline checks.
pub fn weighted_source_fields_with(
    aperture: &Value,
    points: &[[f64; 3]],
    frequency: f64,
    weights: &[Complex64],
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<[Complex64; 3]>> {
    check()?;
    let source = Source::prepare(aperture, frequency)?;
    validate_points(points)?;
    check_weights(weights, source.elements.len())?;
    let zero = Complex64::new(0.0, 0.0);
    let mut out = vec![[zero; 3]; points.len()];
    for (element, &weight) in source.elements.iter().zip(weights) {
        for (index, (slot, &point)) in out.iter_mut().zip(points).enumerate() {
            if index % 2048 == 0 {
                check()?;
            }
            let field = source.field(element, point)?;
            for (acc, value) in slot.iter_mut().zip(field) {
                *acc += value * weight;
            }
        }
    }
    Ok(out)
}

/// Complex `[points][3]` radiative E in relative units of the `tx` or `rx`
/// aperture of `spec`, excited by `beam[aperture_key]` (port of `source_fields`).
///
/// Weights come from [`excitation_weights`] with `spec.reference_frequency_Hz`
/// as the fixed-phase reference (a JSON `null` means "use `frequency`", like the
/// reference's `None`) and `receive = (aperture_key == "rx")`, so explicit
/// receive weights are conjugated as `c` in `c^H v`. No reactive or coupled
/// fields; no power qualification.
pub fn source_fields(
    spec: &Value,
    aperture_key: &str,
    beam: &Value,
    points: &[[f64; 3]],
    frequency: f64,
) -> Result<Vec<[Complex64; 3]>> {
    source_fields_with(spec, aperture_key, beam, points, frequency, &mut || Ok(()))
}

/// Source field with the same numerical order and bounded lifecycle checks.
pub fn source_fields_with(
    spec: &Value,
    aperture_key: &str,
    beam: &Value,
    points: &[[f64; 3]],
    frequency: f64,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<[Complex64; 3]>> {
    check()?;
    let receive = match aperture_key {
        "tx" => false,
        "rx" => true,
        _ => return invalid("aperture_key must be tx or rx"),
    };
    if !spec.is_object() {
        return invalid("spec must be a lens scene object");
    }
    if !beam.is_object() {
        return invalid("beam must be a lens beam object");
    }
    let aperture = spec
        .get(aperture_key)
        .filter(|a| a.is_object())
        .ok_or_else(|| {
            ApiError::invalid(format!("spec.{aperture_key} must be an aperture object"))
        })?;
    let state = beam
        .get(aperture_key)
        .filter(|s| s.is_object())
        .ok_or_else(|| {
            ApiError::invalid(format!(
                "beam.{aperture_key} must be an excitation state object"
            ))
        })?;
    let reference = match spec.get("reference_frequency_Hz") {
        Some(Value::Null) => None,
        Some(value) => Some(number(
            Some(value),
            "reference_frequency_Hz",
            FREQUENCY_RANGE.0,
            FREQUENCY_RANGE.1,
        )?),
        None => return invalid("spec.reference_frequency_Hz is required"),
    };
    let weights = excitation_weights(aperture, state, frequency, reference, receive)?;
    weighted_source_fields_with(aperture, points, frequency, &weights, check)
}
