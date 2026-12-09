//! Lens aperture element positions and excitation weights.
//!
//! Numerical port of `rotation_matrix`, `transform_points`, `_local_elements`,
//! `aperture_elements` and `excitation_weights` from
//! python/metaclaw_solvers/lens/analytical.py (lines 39-111). Conventions are
//! unchanged: SI units, phases use exp(+j omega t), the pose rotation is
//! R = Rz(z) Ry(y) Rx(x) with angles in degrees, planar arrays enumerate
//! y-major / x-minor like `np.meshgrid(x, y)` followed by `ravel()`, explicit
//! receive weights are `c` in `c^H v` and are therefore conjugated, the Hann
//! taper keeps the original period of `extent + 2 * pitch`, phase quantization
//! rounds ties to even like `np.round`, and the final normalization is the L2
//! norm of the weight vector.
//!
//! Inputs are `serde_json::Value` objects shaped like the lens-scene aperture
//! and excitation-state contracts (python/metaclaw_core/lens_contract.py).
//! Every invalid, nonfinite, out-of-bound or oversize input is an
//! `Err(ApiError)`; nothing here panics on data. Array sizes are bounded per
//! axis before the element count is multiplied out, so no allocation can be
//! driven by an unchecked product.
//!
//! This module does not implement the radiated fields, the lens models or the
//! full lens migration; it owns only positions and weights.
use metaclaw_contracts::ApiError;
use num_complex::Complex64;
use serde_json::Value;
use std::f64::consts::PI;

type Result<T> = std::result::Result<T, ApiError>;
type Matrix = [[f64; 3]; 3];

/// Vacuum speed of light in m/s, identical to `metaclaw_core.lens_contract.C0`.
pub const C0: f64 = 299_792_458.0;
/// Execution limit of the lens contract: at most 256 physical elements.
pub const MAX_ELEMENTS: usize = 256;
/// Largest per-axis array count accepted by the lens contract.
pub const MAX_AXIS_COUNT: usize = 64;
/// Largest phase quantizer resolution accepted by the lens contract.
pub const MAX_PHASE_BITS: u32 = 16;
/// Magnitude bound of every generic contract number (`lens_contract._number`).
const MAX_MAGNITUDE: f64 = 1e6;
/// Element pitch bounds in metres (`lens_contract` aperture validation).
const PITCH_RANGE: (f64, f64) = (1e-8, 10.0);
/// Frequency bounds in hertz (`lens_contract` scene validation).
const FREQUENCY_RANGE: (f64, f64) = (1e6, 1e12);
/// Smallest accepted L2 norm of the weight vector before normalization.
const MIN_POWER_NORM: f64 = 1e-15;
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

fn integer(value: Option<&Value>, name: &str, low: i64, high: i64) -> Result<i64> {
    match value.and_then(Value::as_i64) {
        Some(x) if (low..=high).contains(&x) => Ok(x),
        _ => invalid(format!(
            "{name} must be an integer between {low} and {high}"
        )),
    }
}

fn string<'a>(value: Option<&'a Value>, name: &str) -> Result<&'a str> {
    value
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid(format!("{name} must be a string")))
}

fn fixed_vector<const N: usize>(value: Option<&Value>, name: &str) -> Result<[f64; N]> {
    let Some(items) = value.and_then(Value::as_array) else {
        return invalid(format!("{name} must have {} numbers", N));
    };
    if items.len() != N {
        return invalid(format!("{name} must have {} numbers", N));
    }
    let mut out = [0.0; N];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = number(Some(item), name, -MAX_MAGNITUDE, MAX_MAGNITUDE)?;
    }
    Ok(out)
}

fn vector3(value: Option<&Value>, name: &str) -> Result<[f64; 3]> {
    fixed_vector::<3>(value, name)
}

fn unit3(value: Option<&Value>, name: &str) -> Result<[f64; 3]> {
    let v = vector3(value, name)?;
    if (dot(v, v) - 1.0).abs() > UNIT_TOLERANCE {
        return invalid(format!("{name} must be a unit vector"));
    }
    Ok(v)
}

fn bounded(v: [f64; 3], name: &str) -> Result<[f64; 3]> {
    if v.iter().all(|x| x.is_finite() && x.abs() <= MAX_MAGNITUDE) {
        Ok(v)
    } else {
        invalid(format!(
            "{name} must contain finite numbers within +/-{MAX_MAGNITUDE:e}"
        ))
    }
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

/// `p @ R.T + t`, i.e. `R p + t` for one point.
fn place(rotation: Matrix, point: [f64; 3], position: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        rotation[i][0] * point[0]
            + rotation[i][1] * point[1]
            + rotation[i][2] * point[2]
            + position[i]
    })
}

/// Pose rotation matrix `Rz(z) @ Ry(y) @ Rx(x)` for angles `[x, y, z]` in degrees.
///
/// Column 2 of the result is the local +z (broadside) normal in world
/// coordinates. Angles must be finite and within the contract magnitude bound.
pub fn rotation_matrix(angles_deg: [f64; 3]) -> Result<Matrix> {
    let [x, y, z] = bounded(angles_deg, "rotation_deg")?.map(f64::to_radians);
    let (cx, cy, cz) = (x.cos(), y.cos(), z.cos());
    let (sx, sy, sz) = (x.sin(), y.sin(), z.sin());
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    Ok(matmul(matmul(rz, ry), rx))
}

fn pose(transform: &Value) -> Result<(Matrix, [f64; 3])> {
    if !transform.is_object() {
        return invalid("transform must be an object with position_m and rotation_deg");
    }
    let position = vector3(transform.get("position_m"), "transform.position_m")?;
    let angles = vector3(transform.get("rotation_deg"), "transform.rotation_deg")?;
    Ok((rotation_matrix(angles)?, position))
}

/// World positions `points @ R.T + position_m` for a pose object
/// `{"position_m": [3], "rotation_deg": [3]}`.
///
/// Every point must be finite and within the contract magnitude bound. The
/// output has exactly one entry per input point, so no size amplification occurs.
pub fn transform_points(points: &[[f64; 3]], transform: &Value) -> Result<Vec<[f64; 3]>> {
    let (rotation, position) = pose(transform)?;
    let mut out = Vec::with_capacity(points.len());
    for &point in points {
        out.push(place(rotation, bounded(point, "point")?, position));
    }
    Ok(out)
}

fn pitch(aperture: &Value) -> Result<[f64; 2]> {
    let Some(items) = aperture.get("pitch_m").and_then(Value::as_array) else {
        return invalid("pitch_m must have 2 numbers");
    };
    if items.len() != 2 {
        return invalid("pitch_m must have 2 numbers");
    }
    Ok([
        number(items.first(), "pitch_m", PITCH_RANGE.0, PITCH_RANGE.1)?,
        number(items.get(1), "pitch_m", PITCH_RANGE.0, PITCH_RANGE.1)?,
    ])
}

/// Validated `[nx, ny]` after the kind override (`single` -> 1x1, `ula` -> nx x 1).
/// Each declared count is bounded on its own before the product is formed.
fn array_counts(aperture: &Value, kind: &str) -> Result<(usize, usize)> {
    let Some(counts) = aperture.get("counts").and_then(Value::as_array) else {
        return invalid("counts must have two integers");
    };
    if counts.len() != 2 {
        return invalid("counts must have two integers");
    }
    let limit = MAX_AXIS_COUNT as i64;
    let declared_x = integer(counts.first(), "array count", 1, limit)? as usize;
    let declared_y = integer(counts.get(1), "array count", 1, limit)? as usize;
    match declared_x.checked_mul(declared_y) {
        Some(total) if total <= MAX_ELEMENTS => {}
        _ => return invalid("Aperture exceeds the 256-element execution limit"),
    }
    match kind {
        "single" => Ok((1, 1)),
        "ula" => Ok((declared_x, 1)),
        "planar" => Ok((declared_x, declared_y)),
        _ => invalid("aperture.kind is unsupported"),
    }
}

/// Element positions in the aperture's local frame (z = 0 for lattices).
///
/// `custom` returns the declared `elements[].position_m` in order (1 to 256
/// entries). `single` is one element at the origin, `ula` is `counts[0]`
/// elements along x and `planar` is `counts[0] x counts[1]`, all centred on the
/// origin with the declared `pitch_m` and enumerated y-major / x-minor.
pub fn local_elements(aperture: &Value) -> Result<Vec<[f64; 3]>> {
    if !aperture.is_object() {
        return invalid("aperture must be an object");
    }
    let kind = string(aperture.get("kind"), "aperture.kind")?;
    if kind == "custom" {
        let Some(elements) = aperture.get("elements").and_then(Value::as_array) else {
            return invalid("custom aperture requires 1–256 elements");
        };
        if elements.is_empty() || elements.len() > MAX_ELEMENTS {
            return invalid("custom aperture requires 1–256 elements");
        }
        return elements
            .iter()
            .map(|e| vector3(e.get("position_m"), "element.position_m"))
            .collect();
    }
    let (nx, ny) = array_counts(aperture, kind)?;
    let [px, py] = pitch(aperture)?;
    let half_x = (nx as f64 - 1.0) / 2.0;
    let half_y = (ny as f64 - 1.0) / 2.0;
    let mut out = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        let y = (j as f64 - half_y) * py;
        for i in 0..nx {
            let x = (i as f64 - half_x) * px;
            out.push([x, y, 0.0]);
        }
    }
    Ok(out)
}

fn transform_of(aperture: &Value) -> Result<&Value> {
    aperture
        .get("transform")
        .filter(|t| t.is_object())
        .ok_or_else(|| ApiError::invalid("aperture must contain an explicit transform"))
}

/// Physical element world positions; `single` is the one-element case.
pub fn aperture_elements(aperture: &Value) -> Result<Vec<[f64; 3]>> {
    let local = local_elements(aperture)?;
    transform_points(&local, transform_of(aperture)?)
}

/// `exp(j * phase)` with `phase_i = -k (p_i - p_0) . axis`, evaluated in the
/// original operand order `(-k * diff) @ axis`.
fn progressive(positions: &[[f64; 3]], k: f64, axis: [f64; 3]) -> Result<Vec<Complex64>> {
    let Some(&origin) = positions.first() else {
        return invalid("aperture must contain at least one element");
    };
    Ok(positions
        .iter()
        .map(|&p| {
            let d = minus(p, origin);
            let phase = (-k * d[0]) * axis[0] + (-k * d[1]) * axis[1] + (-k * d[2]) * axis[2];
            Complex64::from_polar(1.0, phase)
        })
        .collect())
}

/// Unit-L2 excitation weights for one aperture and one excitation state.
///
/// * `kind`: `broadside` (local +z normal), `steer` (unit `direction`),
///   `focus` (`focus_m`, phase `k (d_i - d_0)`) or `explicit` (`weights` as
///   `n` `[re, im]` pairs; conjugated when `receive` because explicit weights
///   are `c` in `c^H v`).
/// * `phase_model`: `fixed_phase` evaluates the phase wavenumber at
///   `reference_frequency` (default: `frequency`), so weights do not move with
///   frequency; `true_time_delay` evaluates it at `frequency`. Explicit phasors
///   with `true_time_delay` are refused because they do not define delays.
/// * `taper`: `hann` with more than two elements multiplies by the original
///   per-axis window `0.5 (1 + cos(2 pi (x - mean) / (extent + 2 pitch)))`
///   over axes with nonzero extent; `uniform` leaves the magnitudes alone.
/// * `phase_bits`: 0 disables quantization; otherwise phases are rounded to
///   `2 pi / 2^bits` with ties to even, magnitudes preserved.
///
/// The result is divided by its L2 norm; a norm at or below `1e-15` is an error.
pub fn excitation_weights(
    aperture: &Value,
    state: &Value,
    frequency: f64,
    reference_frequency: Option<f64>,
    receive: bool,
) -> Result<Vec<Complex64>> {
    let frequency = frequency_value(frequency, "frequency_Hz")?;
    let reference = match reference_frequency {
        Some(value) => frequency_value(value, "reference_frequency_Hz")?,
        None => frequency,
    };
    if !state.is_object() {
        return invalid("excitation state must be an object");
    }
    let kind = string(state.get("kind"), "excitation.kind")?;
    let true_time_delay = match string(state.get("phase_model"), "phase_model")? {
        "true_time_delay" => true,
        "fixed_phase" => false,
        _ => return invalid("phase_model must be fixed_phase or true_time_delay"),
    };
    let hann = match string(state.get("taper"), "taper")? {
        "hann" => true,
        "uniform" => false,
        _ => return invalid("taper must be uniform or hann"),
    };
    let bits = integer(
        state.get("phase_bits"),
        "phase_bits",
        0,
        i64::from(MAX_PHASE_BITS),
    )? as u32;

    let local = local_elements(aperture)?;
    let (rotation, position) = pose(transform_of(aperture)?)?;
    let positions: Vec<[f64; 3]> = local
        .iter()
        .map(|&p| place(rotation, p, position))
        .collect();
    let n = positions.len();

    let fphase = if true_time_delay {
        frequency
    } else {
        reference
    };
    let k = 2.0 * PI * fphase / C0;

    let mut weights: Vec<Complex64> = match kind {
        "explicit" => {
            let message = format!("Explicit excitation requires {n} complex weight pairs");
            let Some(pairs) = state.get("weights").and_then(Value::as_array) else {
                return invalid(message);
            };
            if pairs.len() != n {
                return invalid(message);
            }
            let mut out = Vec::with_capacity(n);
            for item in pairs {
                let [re, im] = fixed_vector::<2>(Some(item), "complex weight")?;
                out.push(Complex64::new(re, im));
            }
            if receive {
                for w in &mut out {
                    *w = w.conj();
                }
            }
            if true_time_delay {
                return invalid(
                    "Explicit complex phasors do not uniquely define time delays; use focus/steer TTD",
                );
            }
            out
        }
        "focus" => {
            let focus = vector3(state.get("focus_m"), "excitation.focus_m")?;
            let distances: Vec<f64> = positions.iter().map(|&p| norm3(minus(p, focus))).collect();
            let Some(&first) = distances.first() else {
                return invalid("aperture must contain at least one element");
            };
            distances
                .iter()
                .map(|&d| Complex64::from_polar(1.0, k * (d - first)))
                .collect()
        }
        "steer" => {
            let direction = unit3(state.get("direction"), "excitation.direction")?;
            progressive(&positions, k, direction)?
        }
        "broadside" => {
            let local_normal = [rotation[0][2], rotation[1][2], rotation[2][2]];
            progressive(&positions, k, local_normal)?
        }
        _ => return invalid("Excitation kind is unsupported"),
    };

    if hann && n > 2 {
        let mut taper = vec![1.0_f64; n];
        for axis in 0..2 {
            let column = local.iter().map(|p| p[axis]);
            let max = column.clone().fold(f64::NEG_INFINITY, f64::max);
            let min = column.clone().fold(f64::INFINITY, f64::min);
            let extent = max - min;
            if extent > 0.0 {
                let period = extent + pitch(aperture)?[axis] * 2.0;
                let mean = column.sum::<f64>() / n as f64;
                for (t, p) in taper.iter_mut().zip(&local) {
                    *t *= 0.5 * (1.0 + (2.0 * PI * (p[axis] - mean) / period).cos());
                }
            }
        }
        for (w, &t) in weights.iter_mut().zip(&taper) {
            *w *= t;
        }
    }

    if bits > 0 {
        let step = 2.0 * PI / f64::from(1u32 << bits);
        for w in &mut weights {
            let quantized = (w.arg() / step).round_ties_even() * step;
            *w = Complex64::from_polar(w.norm(), quantized);
        }
    }

    let power = weights.iter().map(|w| w.re * w.re).sum::<f64>()
        + weights.iter().map(|w| w.im * w.im).sum::<f64>();
    let norm = power.sqrt();
    if norm.is_nan() || norm <= MIN_POWER_NORM {
        return invalid("Excitation weights must contain nonzero power");
    }
    // NumPy divides a complex array by a real scalar as a multiply by the
    // reciprocal; keep that operand order so results track the reference.
    let scale = 1.0 / norm;
    for w in &mut weights {
        *w *= scale;
    }
    Ok(weights)
}
