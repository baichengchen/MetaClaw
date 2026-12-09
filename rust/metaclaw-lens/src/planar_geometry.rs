//! Planar lens geometry: lens sample grids, goal samples, the conjugate-phase
//! seed and the observation sampling of the analytical planar lens solver.
//!
//! Numerical port of `lens_grid`, `goal_points`, `_goal_direction` and
//! `phase_seed` (python/metaclaw_solvers/lens/analytical.py lines 170-263) and
//! `observation_points` (lines 612-627). Conventions are unchanged: SI units,
//! exp(+j omega t) phasors with outgoing exp(-j k R), the pose rotation
//! `Rz(z) Ry(y) Rx(x)` in degrees through [`crate::planar_weights::rotation_matrix`],
//! and every lattice enumerates y-major / x-minor like `np.meshgrid(x, y)`
//! followed by `ravel()`.
//!
//! * [`lens_grid`] places `order x order` midpoint samples in every exact
//!   rectangular cell (no padded opaque stop), maps each sample to its parent
//!   cell `cell_y * nx + cell_x`, decides circle membership from the parent
//!   cell centre so every sample of one cell shares the mask, and reports the
//!   per-sample area `sx sy / (nx ny order^2)`.
//! * [`goal_points`] returns world goal samples with normalized weights.
//!   Directional goals (`collimation`, `scan_coverage`) are one finite-range
//!   probe `origin + direction * range_max` with unit weight; `region` goals
//!   expand every point into the original nine equal-area offsets
//!   `{-2r/3, 0, 2r/3}^2` (y outer, x inner) with the weight split nine ways;
//!   a named `reference` lens transforms points, origin and direction from that
//!   lens frame; weights are divided by their sum.
//! * [`phase_seed`] is the conjugate-phase seed at the reference frequency:
//!   the co-polar tangential incident component (lens local x, falling back to
//!   local y when the local-x component is null everywhere), null cells left
//!   at zero phase, sqrt-weighted multi-goal spherical targets or the
//!   collimation plane-wave target, reflective-side refusals, beam weights and
//!   the per-lens phase offset, exactly as in the reference.
//! * [`observation_points`] is either the explicit `points_m` list with shape
//!   `[n, 1]` or the `grid_shape` plane (`xy`, `xz` or `yz`) spanned by
//!   `np.linspace` over `lateral_m` and `range_m`, placed at `offset_m` and
//!   shifted by `origin_m`, with shape `[nx, ny]`.
//!
//! Inputs are `serde_json::Value` objects shaped like the lens-scene contract
//! (python/metaclaw_core/lens_contract.py). The contract bounds are enforced
//! before any allocation: 1..64 lens cells per axis, quadrature order 1..8,
//! 1..32 goal samples, 1..16 beams, 2..401 observation samples per axis and at
//! most 50 000 observation points. Unknown reference ids, kinds, shapes or
//! planes, missing fields and nonfinite or out-of-bound numbers are
//! `Err(ApiError)`; nothing here panics on data.
//!
//! This is the geometry of the analytical thin-mask approximation only. It is
//! not a Maxwell solve and carries no new physical qualification.
use crate::planar_weights::{C0, rotation_matrix, transform_points};
use metaclaw_contracts::ApiError;
use num_complex::Complex64;
use serde_json::Value;
use std::f64::consts::PI;

type Result<T> = std::result::Result<T, ApiError>;
type Matrix = [[f64; 3]; 3];

/// Largest lens cell count per axis accepted by the lens contract.
pub const MAX_LENS_AXIS: usize = 64;
/// Largest midpoint quadrature order per axis accepted by the lens contract.
pub const MAX_QUADRATURE_ORDER: usize = 8;
/// Largest number of observation points (grid product or explicit list).
pub const MAX_OBSERVERS: usize = 50_000;
/// Accepted observation grid samples per axis.
pub const OBSERVATION_AXIS_RANGE: (usize, usize) = (2, 401);
/// Largest number of declared goal samples per beam.
pub const MAX_GOAL_POINTS: usize = 32;
/// Largest number of beam states per scene.
pub const MAX_BEAMS: usize = 16;
/// Equal-area quadrature samples generated per `region` goal point.
pub const REGION_SAMPLES: usize = 9;
/// Below this peak |co-polar tangential field| the local-x tangent is
/// considered null and the local-y tangent is used instead.
pub const NULL_TANGENT_THRESHOLD: f64 = 1e-12;
/// A sample is active when |scalar| exceeds `peak * ACTIVE_RELATIVE_THRESHOLD`.
pub const ACTIVE_RELATIVE_THRESHOLD: f64 = 1e-10;
/// Reflective goals/directions need a normal component below `-REFLECTIVE_SIDE_MARGIN`.
pub const REFLECTIVE_SIDE_MARGIN: f64 = 1e-9;
/// A goal closer than this to a lens synthesis sample is refused.
pub const MIN_FOCUS_DISTANCE: f64 = 1e-9;
/// Magnitude bound of every generic contract number (`lens_contract._number`).
const MAX_MAGNITUDE: f64 = 1e6;
/// Frequency bounds in hertz (`lens_contract` scene validation).
const FREQUENCY_RANGE: (f64, f64) = (1e6, 1e12);
/// Unit-vector tolerance on |v|^2 - 1 (`lens_contract._unit`).
const UNIT_TOLERANCE: f64 = 1e-6;
/// Region radius bounds in metres (`lens_contract` goal validation).
const RADIUS_RANGE: (f64, f64) = (1e-6, 100.0);
/// Goal and beam weight bounds (`lens_contract` validation).
const WEIGHT_RANGE: (f64, f64) = (0.0, 1e6);

/// Midpoint lens samples of the active cells (output of [`lens_grid`]).
#[derive(Debug, Clone, PartialEq)]
pub struct LensGrid {
    /// World positions of the active samples, y-major / x-minor.
    pub points: Vec<[f64; 3]>,
    /// Parent cell index `cell_y * nx + cell_x` of every active sample.
    pub cells: Vec<usize>,
    /// Full mask over all `nx order x ny order` samples in enumeration order.
    pub active: Vec<bool>,
    /// Area of one sample, `sx sy / (nx ny order^2)`.
    pub area: f64,
}

/// World goal samples and their normalized weights (output of [`goal_points`]).
#[derive(Debug, Clone, PartialEq)]
pub struct GoalPoints {
    /// World goal positions.
    pub points: Vec<[f64; 3]>,
    /// One weight per point; they sum to one.
    pub weights: Vec<f64>,
}

/// Observation sampling (output of [`observation_points`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationPoints {
    /// World positions, y-major / x-minor for grids, declared order for explicit lists.
    pub points: Vec<[f64; 3]>,
    /// `[nx, ny]` for grids, `[n, 1]` for explicit lists.
    pub shape: [usize; 2],
}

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
        return invalid(format!("{name} must have {N} numbers"));
    };
    if items.len() != N {
        return invalid(format!("{name} must have {N} numbers"));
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

/// Declared unit vector; refused (never renormalized) outside the contract tolerance.
fn unit3(value: Option<&Value>, name: &str) -> Result<[f64; 3]> {
    let v = vector3(value, name)?;
    if (dot(v, v) - 1.0).abs() > UNIT_TOLERANCE {
        return invalid(format!("{name} must be a unit vector"));
    }
    Ok(v)
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

/// Left-to-right `a0 b0 + a1 b1 + a2 b2`, the order of a NumPy 3-vector product.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `np.linalg.norm` of a 3-vector: `sqrt((d0 d0 + d1 d1) + d2 d2)`.
fn norm3(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn apply(m: Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

fn column(m: Matrix, j: usize) -> [f64; 3] {
    [m[0][j], m[1][j], m[2][j]]
}

/// `field @ tangent` for one point: complex times real, summed left to right.
fn contract(field: &[Complex64; 3], tangent: [f64; 3]) -> Complex64 {
    field[0] * tangent[0] + field[1] * tangent[1] + field[2] * tangent[2]
}

/// `np.add.reduce` of a contiguous float64 vector: NumPy's pairwise summation
/// (sequential below 8 entries, eight interleaved accumulators up to 128
/// entries, recursive halving above), so the weight normalization divisor is
/// the reference's.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        return values.iter().fold(0.0, |acc, &v| acc + v);
    }
    if n <= 128 {
        let mut lanes = [0.0; 8];
        lanes.copy_from_slice(&values[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for (lane, &value) in lanes.iter_mut().zip(&values[i..i + 8]) {
                *lane += value;
            }
            i += 8;
        }
        let mut total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for &value in &values[i..] {
            total += value;
        }
        return total;
    }
    let mut half = n / 2;
    half -= half % 8;
    pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
}

/// `np.linspace(start, stop, num)` for `num >= 2`: `i * step + start` with the
/// last entry set to `stop` exactly (and the denormal-step branch of NumPy).
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let div = (num - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut out: Vec<f64> = (0..num)
        .map(|i| {
            if step == 0.0 {
                (i as f64 / div) * delta + start
            } else {
                i as f64 * step + start
            }
        })
        .collect();
    if let Some(last) = out.last_mut() {
        *last = stop;
    }
    out
}

// ------------------------------------------------------------------ lens grid

/// Validated `[nx, ny]` of `lens.grid_shape`, each within 1..=64.
fn grid_shape(lens: &Value) -> Result<[usize; 2]> {
    let Some(shape) = lens.get("grid_shape").and_then(Value::as_array) else {
        return invalid("lens.grid_shape must contain nx and ny");
    };
    if shape.len() != 2 {
        return invalid("lens.grid_shape must contain nx and ny");
    }
    let limit = MAX_LENS_AXIS as i64;
    Ok([
        integer(shape.first(), "lens grid", 1, limit)? as usize,
        integer(shape.get(1), "lens grid", 1, limit)? as usize,
    ])
}

/// Validated positive `[sx, sy]` of `lens.size_m`.
fn lens_size(lens: &Value) -> Result<[f64; 2]> {
    let size = fixed_vector::<2>(lens.get("size_m"), "lens.size_m")?;
    if size.iter().any(|&s| s <= 0.0) {
        return invalid("lens.size_m must be positive");
    }
    Ok(size)
}

fn lens_transform(lens: &Value) -> Result<&Value> {
    lens.get("transform")
        .filter(|t| t.is_object())
        .ok_or_else(|| ApiError::invalid("lens must contain an explicit transform"))
}

fn lens_rotation(lens: &Value) -> Result<Matrix> {
    let transform = lens_transform(lens)?;
    rotation_matrix(vector3(
        transform.get("rotation_deg"),
        "lens transform.rotation_deg",
    )?)
}

fn lens_position(lens: &Value) -> Result<[f64; 3]> {
    vector3(
        lens_transform(lens)?.get("position_m"),
        "lens transform.position_m",
    )
}

/// Midpoint samples in each exact rectangular cell; no padded opaque stop
/// (port of `lens_grid`).
///
/// `lens` carries `grid_shape` (`[nx, ny]`, 1..=64 each), `size_m`
/// (`[sx, sy]`, positive), `shape` (`rectangle` or `circle`) and `transform`.
/// `order` (1..=8) is the per-axis midpoint quadrature order. Samples are
/// enumerated y-major / x-minor over the `nx order x ny order` lattice at
/// `((i + 0.5) sx) / (nx order) - sx / 2`; sample `(i, j)` belongs to cell
/// `(j / order) nx + i / order`. For a circle the parent cell centre
/// `((cell + 0.5) s) / n - s / 2` must satisfy `(cx / (sx/2))^2 + (cy / (sy/2))^2 <= 1`.
/// Only active samples are transformed and returned; the mask covers every sample.
pub fn lens_grid(lens: &Value, order: usize) -> Result<LensGrid> {
    if !lens.is_object() {
        return invalid("lens must be an object");
    }
    if !(1..=MAX_QUADRATURE_ORDER).contains(&order) {
        return invalid(format!(
            "quadrature_order must be an integer between 1 and {MAX_QUADRATURE_ORDER}"
        ));
    }
    let [nx, ny] = grid_shape(lens)?;
    let [sx, sy] = lens_size(lens)?;
    let circle = match string(lens.get("shape"), "lens.shape")? {
        "circle" => true,
        "rectangle" => false,
        _ => return invalid("shape must be rectangle or circle"),
    };
    let transform = lens_transform(lens)?;
    // Each axis is bounded (<= 512) before the product (<= 262 144) is formed.
    let (mx, my) = (nx * order, ny * order);
    let total = mx * my;
    let (half_x, half_y) = (sx / 2.0, sy / 2.0);
    let mut local = Vec::with_capacity(total);
    let mut cells = Vec::with_capacity(total);
    let mut active = Vec::with_capacity(total);
    for j in 0..my {
        let y = ((j as f64 + 0.5) * sy) / (my as f64) - half_y;
        let cell_y = j / order;
        let centre_y = ((cell_y as f64 + 0.5) * sy) / (ny as f64) - half_y;
        for i in 0..mx {
            let x = ((i as f64 + 0.5) * sx) / (mx as f64) - half_x;
            let cell_x = i / order;
            let inside = if circle {
                let centre_x = ((cell_x as f64 + 0.5) * sx) / (nx as f64) - half_x;
                let (ax, ay) = (centre_x / half_x, centre_y / half_y);
                ax * ax + ay * ay <= 1.0
            } else {
                true
            };
            active.push(inside);
            if inside {
                local.push([x, y, 0.0]);
                cells.push(cell_y * nx + cell_x);
            }
        }
    }
    let points = transform_points(&local, transform)?;
    let area = (sx * sy) / ((nx * ny * order * order) as f64);
    Ok(LensGrid {
        points,
        cells,
        active,
        area,
    })
}

// ---------------------------------------------------------------------- goals

fn goal_of(beam: &Value) -> Result<&Value> {
    if !beam.is_object() {
        return invalid("beam must be a lens beam object");
    }
    beam.get("goal")
        .filter(|g| g.is_object())
        .ok_or_else(|| ApiError::invalid("beam.goal must be an object"))
}

fn observation_of(spec: &Value) -> Result<&Value> {
    if !spec.is_object() {
        return invalid("spec must be a lens scene object");
    }
    spec.get("observation")
        .filter(|o| o.is_object())
        .ok_or_else(|| ApiError::invalid("spec.observation must be an object"))
}

/// `None` for the world frame (missing or `"world"`), otherwise the declared
/// lens whose `id` equals `goal.reference`; an unknown id is an error.
fn reference_lens<'a>(spec: &'a Value, goal: &Value) -> Result<Option<&'a Value>> {
    let reference = match goal.get("reference") {
        None => return Ok(None),
        Some(Value::String(name)) => name.as_str(),
        Some(_) => return invalid("Goal reference must be world or a named lens"),
    };
    if reference == "world" {
        return Ok(None);
    }
    let Some(lenses) = spec.get("lenses").and_then(Value::as_array) else {
        return invalid("spec.lenses must be a list of lens objects");
    };
    lenses
        .iter()
        .find(|l| l.get("id").and_then(Value::as_str) == Some(reference))
        .map(Some)
        .ok_or_else(|| {
            ApiError::invalid(format!(
                "Goal reference {reference:?} does not name a declared lens"
            ))
        })
}

/// Validated `(range_m, lateral_m)` with the contract ordering.
fn observation_bounds(observation: &Value) -> Result<([f64; 2], [f64; 2])> {
    let range = fixed_vector::<2>(observation.get("range_m"), "range_m")?;
    let lateral = fixed_vector::<2>(observation.get("lateral_m"), "lateral_m")?;
    if !(0.0 < range[0] && range[0] < range[1]) || lateral[0] >= lateral[1] {
        return invalid("Observation bounds must be increasing; range must be positive");
    }
    Ok((range, lateral))
}

/// Declared `points_m` (1..=32 points) and `weights` (one nonnegative weight
/// per point with a positive sum), unnormalized.
fn goal_samples(goal: &Value) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
    let count_message = "A goal requires 1–32 focus/region samples";
    let Some(points) = goal.get("points_m").and_then(Value::as_array) else {
        return invalid(count_message);
    };
    if points.is_empty() || points.len() > MAX_GOAL_POINTS {
        return invalid(count_message);
    }
    let points = points
        .iter()
        .map(|p| vector3(Some(p), "goal point"))
        .collect::<Result<Vec<_>>>()?;
    let weight_message = "Each goal point requires a nonnegative power weight";
    let Some(weights) = goal.get("weights").and_then(Value::as_array) else {
        return invalid(weight_message);
    };
    if weights.len() != points.len() {
        return invalid(weight_message);
    }
    let weights = weights
        .iter()
        .map(|w| number(Some(w), "focus weight", WEIGHT_RANGE.0, WEIGHT_RANGE.1))
        .collect::<Result<Vec<_>>>()?;
    if weights.iter().sum::<f64>() <= 0.0 {
        return invalid(weight_message);
    }
    Ok((points, weights))
}

/// World goal direction (port of `_goal_direction`): the declared unit
/// `goal.direction`, rotated by the reference lens pose when `goal.reference`
/// names a lens.
pub fn goal_direction(spec: &Value, beam: &Value) -> Result<[f64; 3]> {
    if !spec.is_object() {
        return invalid("spec must be a lens scene object");
    }
    let goal = goal_of(beam)?;
    let direction = unit3(goal.get("direction"), "goal.direction")?;
    match reference_lens(spec, goal)? {
        None => Ok(direction),
        Some(lens) => Ok(apply(lens_rotation(lens)?, direction)),
    }
}

/// World goal samples and normalized weights (port of `goal_points`).
///
/// * `collimation` / `scan_coverage`: one explicit finite-range probe
///   `origin + direction * observation.range_m[1]` with weight `[1]`, where
///   `origin` is `observation.origin_m` or the reference lens position.
/// * `region`: every declared point becomes nine samples at offsets
///   `{-2r/3, 0, 2r/3}` in x and y (y outer, x inner) of the declared frame,
///   each carrying one ninth of the point's weight.
/// * `finite_focus` / `multi_focus`: the declared points.
///
/// Non-directional points are transformed from the reference lens frame when
/// `goal.reference` names a lens, and the weights are divided by their sum
/// (NumPy pairwise summation order). Unknown kinds or reference ids are errors.
pub fn goal_points(spec: &Value, beam: &Value) -> Result<GoalPoints> {
    if !spec.is_object() {
        return invalid("spec must be a lens scene object");
    }
    let goal = goal_of(beam)?;
    let kind = string(goal.get("kind"), "goal.kind")?;
    let directional = match kind {
        "collimation" | "scan_coverage" => true,
        "finite_focus" | "region" | "multi_focus" => false,
        _ => return invalid("Goal kind is unsupported"),
    };
    let (mut points, mut weights) = goal_samples(goal)?;
    let reference = reference_lens(spec, goal)?;
    if directional {
        let observation = observation_of(spec)?;
        let origin = match reference {
            None => vector3(observation.get("origin_m"), "observation.origin_m")?,
            Some(lens) => lens_position(lens)?,
        };
        let direction = goal_direction(spec, beam)?;
        let (range, _) = observation_bounds(observation)?;
        let probe = std::array::from_fn(|i| origin[i] + direction[i] * range[1]);
        return Ok(GoalPoints {
            points: vec![probe],
            weights: vec![1.0],
        });
    }
    if kind == "region" {
        let radius = number(
            goal.get("radius_m"),
            "radius_m",
            RADIUS_RANGE.0,
            RADIUS_RANGE.1,
        )?;
        let step = radius * 2.0 / 3.0;
        let offsets = [-step, 0.0, step];
        let mut expanded = Vec::with_capacity(points.len() * REGION_SAMPLES);
        let mut split = Vec::with_capacity(weights.len() * REGION_SAMPLES);
        for (&p, &w) in points.iter().zip(&weights) {
            for &y in &offsets {
                for &x in &offsets {
                    expanded.push([p[0] + x, p[1] + y, p[2] + 0.0]);
                }
            }
            split.extend(std::iter::repeat_n(
                w / REGION_SAMPLES as f64,
                REGION_SAMPLES,
            ));
        }
        points = expanded;
        weights = split;
    }
    if let Some(lens) = reference {
        points = transform_points(&points, lens_transform(lens)?)?;
    }
    let total = pairwise_sum(&weights);
    for w in &mut weights {
        *w /= total;
    }
    Ok(GoalPoints { points, weights })
}

// ----------------------------------------------------------------- phase seed

/// Conjugate-phase seed per lens cell at the reference frequency; identical
/// form for transmission and for reflection back to the source side (port of
/// `phase_seed`).
///
/// For every beam and every side (`tx`, `rx`) the lens applies to, the
/// incident field of [`crate::planar_fields::source_fields`] at the order-1 cell centres is reduced
/// to the co-polar tangential scalar along lens local x; when its peak
/// magnitude is below [`NULL_TANGENT_THRESHOLD`] the local-y tangent is used
/// instead. Samples whose |scalar| is at most `peak * 1e-10` stay inactive.
/// Directional goals use `exp(-j (angle(scalar) + k p . direction))`; other
/// goals sum `sqrt(w_g) exp(j (k |g - p| - angle(scalar)))` over the goal
/// samples in order. A reflective lens refuses a direction with
/// `direction . normal >= -1e-9` and any goal with `(g - position) . normal >= -1e-9`;
/// a goal within [`MIN_FOCUS_DISTANCE`] of a sample is refused. Active targets
/// are scaled by `beam.weight` (default 1) and accumulated; the result is
/// `angle(phasor) + phase_offset_rad` (default 0) in every active cell and
/// zero elsewhere, `nx * ny` values in cell order.
pub fn phase_seed(spec: &Value, lens: &Value) -> Result<Vec<f64>> {
    phase_seed_with(spec, lens, &mut || Ok(()))
}

/// Same phase seed with cooperative cancellation/deadline checks. No sampling
/// or numerical settings change when a caller supplies a lifecycle check.
pub fn phase_seed_with(
    spec: &Value,
    lens: &Value,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    check()?;
    if !spec.is_object() {
        return invalid("spec must be a lens scene object");
    }
    if !lens.is_object() {
        return invalid("lens must be an object");
    }
    let grid = lens_grid(lens, 1)?;
    let [nx, ny] = grid_shape(lens)?;
    let count = nx * ny;
    let reference = number(
        spec.get("reference_frequency_Hz"),
        "reference_frequency_Hz",
        FREQUENCY_RANGE.0,
        FREQUENCY_RANGE.1,
    )?;
    let k = 2.0 * PI * reference / C0;
    let reflective = match string(lens.get("interaction"), "lens.interaction")? {
        "reflective" => true,
        "transmissive" => false,
        _ => return invalid("interaction must be transmissive or reflective"),
    };
    let applies_to = match string(lens.get("applies_to"), "lens.applies_to")? {
        side @ ("tx" | "rx" | "both") => side,
        _ => return invalid("applies_to must be tx, rx or both"),
    };
    let rotation = lens_rotation(lens)?;
    let normal = column(rotation, 2);
    let position = lens_position(lens)?;
    let offset = match lens.get("phase_offset_rad") {
        None | Some(Value::Null) => 0.0,
        value => number(value, "phase_offset_rad", -MAX_MAGNITUDE, MAX_MAGNITUDE)?,
    };
    let lens_id = lens
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("<unnamed>");
    let Some(beams) = spec.get("beams").and_then(Value::as_array) else {
        return invalid("beams must contain 1–16 states");
    };
    if beams.is_empty() || beams.len() > MAX_BEAMS {
        return invalid("beams must contain 1–16 states");
    }
    let zero = Complex64::new(0.0, 0.0);
    let mut phasors = vec![zero; grid.points.len()];
    for beam in beams {
        check()?;
        if !beam.is_object() {
            return invalid("beam must be a lens beam object");
        }
        let weight = match beam.get("weight") {
            None | Some(Value::Null) => 1.0,
            value => number(value, "beam.weight", WEIGHT_RANGE.0, WEIGHT_RANGE.1)?,
        };
        for side in ["tx", "rx"] {
            if applies_to != side && applies_to != "both" {
                continue;
            }
            let incident = crate::planar_fields::source_fields_with(
                spec,
                side,
                beam,
                &grid.points,
                reference,
                check,
            )?;
            // Co-polar tangential component; null cells do not select an unstable phase.
            let mut scalar: Vec<Complex64> = incident
                .iter()
                .map(|field| contract(field, column(rotation, 0)))
                .collect();
            let mut peak = scalar.iter().map(|value| value.norm()).fold(0.0, f64::max);
            if peak < NULL_TANGENT_THRESHOLD {
                scalar = incident
                    .iter()
                    .map(|field| contract(field, column(rotation, 1)))
                    .collect();
                peak = scalar.iter().map(|value| value.norm()).fold(0.0, f64::max);
            }
            let threshold = peak * ACTIVE_RELATIVE_THRESHOLD;
            let goals = goal_points(spec, beam)?;
            let kind = string(goal_of(beam)?.get("kind"), "goal.kind")?;
            if matches!(kind, "collimation" | "scan_coverage") {
                let direction = goal_direction(spec, beam)?;
                if reflective && dot(direction, normal) >= -REFLECTIVE_SIDE_MARGIN {
                    return invalid(format!(
                        "Reflective lens '{lens_id}' can only collimate back toward the source side; the requested direction has a non-negative component along the lens normal (transmission side)"
                    ));
                }
                for (index, ((phasor, &point), &s)) in phasors
                    .iter_mut()
                    .zip(&grid.points)
                    .zip(&scalar)
                    .enumerate()
                {
                    if index % 256 == 0 {
                        check()?;
                    }
                    if s.norm() > threshold {
                        let kernel_phase = k * dot(point, direction);
                        let target = Complex64::from_polar(1.0, -(s.arg() + kernel_phase));
                        *phasor += target * weight;
                    }
                }
            } else {
                if reflective
                    && goals
                        .points
                        .iter()
                        .any(|&g| dot(minus(g, position), normal) >= -REFLECTIVE_SIDE_MARGIN)
                {
                    return invalid(format!(
                        "Reflective lens '{lens_id}' focus/region points must lie on the source side of the lens plane (lens local z < 0); a metal-backed lens redirects power back toward its illumination"
                    ));
                }
                for (index, ((phasor, &point), &s)) in phasors
                    .iter_mut()
                    .zip(&grid.points)
                    .zip(&scalar)
                    .enumerate()
                {
                    if index % 256 == 0 {
                        check()?;
                    }
                    let angle = s.arg();
                    let mut target = zero;
                    for (&goal, &w) in goals.points.iter().zip(&goals.weights) {
                        let radius = norm3(minus(goal, point));
                        if radius < MIN_FOCUS_DISTANCE {
                            return invalid("Focus may not lie on the lens synthesis sample");
                        }
                        let amplitude = w.sqrt();
                        let phase = k * radius - angle;
                        target += Complex64::new(amplitude * phase.cos(), amplitude * phase.sin());
                    }
                    if s.norm() > threshold {
                        *phasor += target * weight;
                    }
                }
            }
        }
    }
    let mut phase = vec![0.0; count];
    for (&cell, phasor) in grid.cells.iter().zip(&phasors) {
        phase[cell] = phasor.arg() + offset;
    }
    Ok(phase)
}

// ---------------------------------------------------------------- observation

/// Validated `[nx, ny]` of `observation.grid_shape` (2..=401 each, product <= 50 000).
fn observation_grid(observation: &Value) -> Result<[usize; 2]> {
    let Some(shape) = observation.get("grid_shape").and_then(Value::as_array) else {
        return invalid("observation.grid_shape must have two integers");
    };
    if shape.len() != 2 {
        return invalid("observation.grid_shape must have two integers");
    }
    let (low, high) = (
        OBSERVATION_AXIS_RANGE.0 as i64,
        OBSERVATION_AXIS_RANGE.1 as i64,
    );
    let nx = integer(shape.first(), "observation grid", low, high)? as usize;
    let ny = integer(shape.get(1), "observation grid", low, high)? as usize;
    if nx * ny > MAX_OBSERVERS {
        return invalid("Observation exceeds 50,000 points; use explicit smaller range slices");
    }
    Ok([nx, ny])
}

/// Observation sample positions and shape (port of `observation_points`).
///
/// A non-empty `observation.points_m` (at most 50 000 3-vectors) is returned
/// as declared, untouched by `origin_m`, with shape `[n, 1]`. Otherwise the
/// `grid_shape = [nx, ny]` plane is sampled with `np.linspace(lateral_m, nx)`
/// along the first axis and `np.linspace(lateral_m or range_m, ny)` along the
/// second (`lateral_m` for `xy`, `range_m` for `xz` and `yz`), enumerated
/// y-major / x-minor. The plane's fixed coordinate is `offset_m`; `origin_m` is
/// added to every point. Shape is `[nx, ny]`.
pub fn observation_points(spec: &Value) -> Result<ObservationPoints> {
    let observation = observation_of(spec)?;
    match observation.get("points_m") {
        Some(Value::Array(items)) if !items.is_empty() => {
            if items.len() > MAX_OBSERVERS {
                return invalid("Observation exceeds 50,000 explicit points");
            }
            let points = items
                .iter()
                .map(|p| vector3(Some(p), "observation point"))
                .collect::<Result<Vec<_>>>()?;
            return Ok(ObservationPoints {
                shape: [points.len(), 1],
                points,
            });
        }
        None | Some(Value::Null) | Some(Value::Array(_)) => {}
        Some(_) => return invalid("observation.points_m must be a list of points"),
    }
    let origin = vector3(observation.get("origin_m"), "observation.origin_m")?;
    let plane = string(observation.get("plane"), "observation.plane")?;
    if !matches!(plane, "xy" | "xz" | "yz") {
        return invalid("observation.plane must be xy, xz or yz");
    }
    let (range, lateral) = observation_bounds(observation)?;
    let [nx, ny] = observation_grid(observation)?;
    let offset = number(
        observation.get("offset_m"),
        "observation.offset_m",
        -MAX_MAGNITUDE,
        MAX_MAGNITUDE,
    )?;
    let first = linspace(lateral[0], lateral[1], nx);
    let second = if plane == "xy" { lateral } else { range };
    let second = linspace(second[0], second[1], ny);
    let mut points = Vec::with_capacity(nx * ny);
    for &v in &second {
        for &u in &first {
            let local = match plane {
                "xy" => [u, v, offset],
                "xz" => [u, offset, v],
                _ => [offset, u, v],
            };
            points.push(std::array::from_fn(|i| local[i] + origin[i]));
        }
    }
    Ok(ObservationPoints {
        points,
        shape: [nx, ny],
    })
}
