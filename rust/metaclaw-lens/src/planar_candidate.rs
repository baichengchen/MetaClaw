//! Planar lens candidate synthesis: the compiled physical candidate record of
//! the analytical planar lens solver.
//!
//! Numerical port of `check_transmitarray_domain`, `uniform_control` and
//! `compile_candidate` (python/metaclaw_solvers/lens/analytical.py lines
//! 478-604) and of `family_model` and `validate_candidate`
//! (python/metaclaw_core/lens_contract.py lines 46-84 and 381-460). The
//! conventions of the sibling modules are unchanged: SI units, exp(+j omega t)
//! phasors, the pose rotation `Rz Ry Rx` in degrees, cells enumerated
//! y-major / x-minor as `cell_y * nx + cell_x`.
//!
//! * [`compile_candidate`] builds the candidate exactly like the reference:
//!   the conjugate-phase seed of [`crate::planar_geometry::phase_seed_with`]
//!   per lens, the closed-form `(sqrt(eps_r) - 1) k h` phase-to-height map
//!   (`np.mod` then `np.round` ties-to-even, clipped to the fabrication
//!   bounds) for transmissive dielectric lenses, and the realization lane
//!   ([`crate::planar_realization`]) for reflective thickness, GRIN infill,
//!   transmitarray states and the binary zone plate. Metadata strings are the
//!   original ones. The candidate id is supplied by the caller: there is no
//!   random generator here.
//! * A supplied explicit candidate is adopted exactly (deep copy, identity
//!   and cell maps untouched). A retained `spec.initial_candidate` is adopted
//!   as a seed: validated, copied with `seed_candidate_id`, given the new id
//!   and the currently declared lens transforms, and never resynthesized.
//! * [`validate_candidate`] is the dependency-free exact-array validation of
//!   the contract; it never compiles geometry. [`family_model`] reports the
//!   approximation, realization and fabrication class strings that travel
//!   into candidates, results and exports.
//! * [`check_transmitarray_domain`] refuses illumination outside a cell
//!   table's incidence/polarization validity across the actual array beams;
//!   no extrapolation.
//!
//! Full scene admission belongs to the service boundary. This module still
//! refuses unsafe dimensions (1..64 cells per lens axis, at most 4096 cells,
//! at most two lenses, 1..16 beams), nonfinite or oversize candidate trees and
//! non-binding explicit/retained candidates before any field evaluation.
//! Every failure is an `Err(ApiError)`; nothing here panics on data. No
//! scalar here is a Maxwell or independently qualified focusing result.
use crate::planar_fields::source_fields_with;
use crate::planar_geometry::{lens_grid, phase_seed_with};
use crate::planar_realization::{
    realize_grin_infill, realize_reflective_thickness, realize_transmitarray_states,
    zone_plate_mask,
};
use crate::planar_weights::{C0, aperture_elements, rotation_matrix};
use metaclaw_contracts::ApiError;
use num_complex::Complex64;
use serde_json::{Map, Value, json};
use std::f64::consts::PI;

type Result<T> = std::result::Result<T, ApiError>;
type Matrix = [[f64; 3]; 3];
type Check<'a> = &'a mut dyn FnMut() -> Result<()>;

/// Candidate schema of the lens contract (`lens_contract.CANDIDATE_SCHEMA`).
pub const CANDIDATE_SCHEMA: &str = "metahz.lens-candidate/v1";
/// Lens families of the contract (`lens_contract.FAMILIES`).
pub const FAMILIES: [&str; 5] = [
    "dielectric_thickness",
    "ideal_phase_sheet",
    "dielectric_grin",
    "transmitarray",
    "metal_zone_plate",
];
/// Largest number of physical lenses per scene.
pub const MAX_LENSES: usize = 2;
/// Largest lens cell count per axis accepted by the lens contract.
pub const MAX_LENS_AXIS: usize = 64;
/// Largest number of cells per lens (`MAX_LENS_AXIS^2`), checked before allocation.
pub const MAX_CELLS: usize = 4096;
/// Largest number of beam states per scene.
pub const MAX_BEAMS: usize = 16;
/// Nesting limit of `_finite_tree`.
pub const MAX_TREE_DEPTH: usize = 30;
/// Array length limit of `_finite_tree`.
pub const MAX_ARRAY_LENGTH: usize = 100_000;
/// Magnitude bound of every generic contract number (`lens_contract._number`).
const MAX_MAGNITUDE: f64 = 1e6;
/// Frequency bounds in hertz (`lens_contract` scene validation).
const FREQUENCY_RANGE: (f64, f64) = (1e6, 1e12);
/// Incidence tolerance in degrees above the table validity.
const INCIDENCE_TOLERANCE_DEG: f64 = 1e-9;
/// Co-polar fraction tolerance below the table minimum.
const COPOLAR_TOLERANCE: f64 = 1e-12;
/// Absolute tolerance of exact per-cell thickness/infill comparisons.
const EXACT_TOLERANCE: f64 = 1e-12;
/// Relative tolerance of the fabrication step rule.
const STEP_TOLERANCE: f64 = 1e-7;
/// Below this `sqrt(eps_r) - 1` the closed-form map collapses to the minimum thickness.
const NULL_INDEX_CONTRAST: f64 = 1e-12;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(ApiError::invalid(message))
}

fn trim_zeros(text: &str) -> String {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text.to_string()
    }
}

/// Python `%g` rendering (six significant digits) used by the reference
/// error messages; the decimal exponent is taken after rounding, like Python.
fn fmt_g(x: f64) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    if !x.is_finite() {
        return format!("{x}");
    }
    let scientific = format!("{x:.5e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .unwrap_or((scientific.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..6).contains(&exponent) {
        let decimals = usize::try_from(5 - exponent).unwrap_or(0);
        trim_zeros(&format!("{:.*}", decimals, x))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!(
            "{}e{sign}{:02}",
            trim_zeros(mantissa),
            exponent.unsigned_abs()
        )
    }
}

fn number(value: Option<&Value>, name: &str, low: f64, high: f64) -> Result<f64> {
    match value.and_then(Value::as_f64) {
        Some(x) if x.is_finite() && x >= low && x <= high => Ok(x),
        _ => invalid(format!(
            "{name} must be a finite number between {} and {}",
            fmt_g(low),
            fmt_g(high)
        )),
    }
}

fn is_int(value: &Value) -> bool {
    value.is_i64() || value.is_u64()
}

fn integer(value: Option<&Value>, name: &str, low: i64, high: i64) -> Result<i64> {
    match value.filter(|v| is_int(v)).and_then(Value::as_i64) {
        Some(x) if (low..=high).contains(&x) => Ok(x),
        _ => invalid(format!(
            "{name} must be an integer between {low} and {high}"
        )),
    }
}

fn vector(value: Option<&Value>, name: &str, length: usize) -> Result<Vec<f64>> {
    let Some(items) = value
        .and_then(Value::as_array)
        .filter(|items| items.len() == length)
    else {
        return invalid(format!("{name} must have {length} numbers"));
    };
    items
        .iter()
        .map(|item| number(Some(item), name, -MAX_MAGNITUDE, MAX_MAGNITUDE))
        .collect()
}

fn pose(transform: Option<&Value>, name: &str) -> Result<()> {
    let Some(pose) = transform.filter(|value| value.is_object()) else {
        return invalid(format!("{name} must contain an explicit transform"));
    };
    vector(pose.get("position_m"), &format!("{name}.position_m"), 3)?;
    vector(pose.get("rotation_deg"), &format!("{name}.rotation_deg"), 3)?;
    Ok(())
}

fn string<'a>(value: Option<&'a Value>, name: &str) -> Result<&'a str> {
    value
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid(format!("{name} must be a string")))
}

/// Validated `[nx, ny]` of `lens.grid_shape` (1..=64 each, product <= 4096).
fn grid_shape(lens: &Value) -> Result<[usize; 2]> {
    let Some(shape) = lens
        .get("grid_shape")
        .and_then(Value::as_array)
        .filter(|s| s.len() == 2)
    else {
        return invalid("lens.grid_shape must contain nx and ny");
    };
    let limit = MAX_LENS_AXIS as i64;
    let nx = integer(shape.first(), "lens grid", 1, limit)? as usize;
    let ny = integer(shape.get(1), "lens grid", 1, limit)? as usize;
    if nx * ny > MAX_CELLS {
        return invalid(format!("lens grid exceeds {MAX_CELLS} cells"));
    }
    Ok([nx, ny])
}

/// `_finite_tree`: bounded nesting, bounded arrays, finite numbers.
fn finite_tree(value: &Value, depth: usize) -> Result<()> {
    if depth > MAX_TREE_DEPTH {
        return invalid("scene nesting exceeds limit");
    }
    match value {
        Value::Object(map) => map
            .values()
            .try_for_each(|item| finite_tree(item, depth + 1)),
        Value::Array(items) => {
            if items.len() > MAX_ARRAY_LENGTH {
                return invalid("scene array exceeds limit");
            }
            items
                .iter()
                .try_for_each(|item| finite_tree(item, depth + 1))
        }
        Value::Number(n) => {
            if n.as_f64().is_some_and(f64::is_finite) {
                Ok(())
            } else {
                invalid("scene numbers must be finite")
            }
        }
        _ => Ok(()),
    }
}

/// Python `==` on JSON trees: numbers compare by value (`1 == 1.0`), bools as 0/1.
fn py_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Bool(x), Value::Number(n)) | (Value::Number(n), Value::Bool(x)) => {
            n.as_f64() == Some(f64::from(u8::from(*x)))
        }
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(p), Some(q)) => p == q,
            _ => x.as_f64() == y.as_f64(),
        },
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(key, p)| y.get(key).is_some_and(|q| py_eq(p, q)))
        }
        _ => false,
    }
}

fn floats(values: &[f64]) -> Result<Value> {
    if values.iter().any(|v| !v.is_finite()) {
        return invalid("realized cell values must be finite");
    }
    Ok(Value::Array(values.iter().map(|&v| json!(v)).collect()))
}

/// `dict.update` of realization metadata into the synthesis record.
fn merge(target: &mut Map<String, Value>, info: Value) -> Result<()> {
    match info {
        Value::Object(map) => {
            for (key, value) in map {
                target.insert(key, value);
            }
            Ok(())
        }
        _ => invalid("realization metadata must be an object"),
    }
}

fn column(m: Matrix, index: usize) -> [f64; 3] {
    [m[0][index], m[1][index], m[2][index]]
}

fn apply(m: Matrix, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

// ------------------------------------------------------------- family model

/// Reason a family x interaction combination has no implemented model
/// (`lens_contract.UNSUPPORTED_COMBINATIONS`); the evaluator never substitutes
/// another family for it.
pub fn unsupported_reason(family: &str, interaction: &str) -> Option<&'static str> {
    match (family, interaction) {
        ("dielectric_grin", "reflective") => Some(
            "A reflective GRIN/infill lens (graded slab over a ground plane) is not implemented; use dielectric_thickness with the reflective interaction.",
        ),
        ("transmitarray", "reflective") => Some(
            "A reflectarray needs reflection-characterized cell states over a metal-backed stackup and a reflection state-selection model; not implemented.",
        ),
        ("metal_zone_plate", "reflective") => Some(
            "Reflective metal zone plates (metal rings over a ground plane) are not modeled; only dielectric_thickness and ideal_phase_sheet support the reflective interaction.",
        ),
        _ => None,
    }
}

/// Approximation class, realization class and fabrication scope of one
/// supported combination (port of `lens_contract.family_model`). These
/// strings travel into candidates, results and exports so that a displayed
/// number always carries the model that produced it.
pub fn family_model(family: &str, interaction: &str) -> Value {
    if let Some(reason) = unsupported_reason(family, interaction) {
        return json!({"supported": false, "reason": reason});
    }
    match family {
        "dielectric_thickness" if interaction == "transmissive" => json!({
            "supported": true, "fabrication": "stepped dielectric solid (STL/indexed mesh)",
            "approximation_class": "local normal-incidence coherent lossy air/slab/air transmission; scalar Rayleigh-Sommerfeld propagation of (t-1)E_inc plus the bare field",
            "realization_class": "physical_passive_geometry", "qualification": "analytical_approximation"
        }),
        "dielectric_thickness" => json!({
            "supported": true, "fabrication": "stepped dielectric solid facing the source plus a flat PEC backing record",
            "approximation_class": "local normal-incidence reflection from a lossy dielectric slab on a PEC backing (Z_in = j eta_d tan(k_d h), Gamma = (Z_in-eta0)/(Z_in+eta0), referenced to the PEC plane through the same air path); tangential E only; scalar Rayleigh-Sommerfeld propagation back to the source side plus the direct bare field",
            "realization_class": "physical_passive_geometry", "qualification": "analytical_approximation",
            "omitted": "oblique/polarization-dependent reflection, edge diffraction of the finite backing, multiple interaction with the source, finite metal conductivity"
        }),
        "ideal_phase_sheet" => {
            let approximation = if interaction == "transmissive" {
                "ideal lossless transmission phase specification t = exp(j phase)"
            } else {
                "ideal lossless reflection phase specification Gamma = exp(j phase) (|Gamma| = 1) on the source side"
            };
            json!({
                "supported": true, "fabrication": null, "approximation_class": approximation,
                "realization_class": "ideal_phase_prescription", "qualification": "optical_specification_not_fabricable"
            })
        }
        "dielectric_grin" => json!({
            "supported": true, "fabrication": "uniform-thickness slab solid plus per-cell infill/effective-permittivity map",
            "approximation_class": "user-declared effective permittivity per cell (table or named mixing law) at fixed declared slab thickness through the local lossy air/slab/air transmission; scalar Rayleigh-Sommerfeld propagation",
            "realization_class": "physical_passive_geometry", "qualification": "analytical_approximation_with_user_assumed_mixing_model",
            "omitted": "lateral coupling between infill cells, anisotropy of printed infill, frequency dispersion of the mixing law, measured infill permittivity"
        }),
        "transmitarray" => json!({
            "supported": true, "fabrication": "per-cell unit-cell state map (no solid export)",
            "approximation_class": "characterized unit-cell complex transmission per state, linearly interpolated inside the declared frequency grid only; local (cell-by-cell) response; scalar Rayleigh-Sommerfeld propagation",
            "realization_class": "characterized_cell_table", "qualification": "declared_by_table_status_not_verified_here",
            "omitted": "mutual coupling between dissimilar neighbouring cells, incidence beyond the declared validity, cross-polar conversion, reflection toward the source"
        }),
        "metal_zone_plate" => json!({
            "supported": true, "fabrication": "binary opaque-ring pixel pattern (polylines/mask; no solid export)",
            "approximation_class": "thin-screen binary amplitude mask (Kirchhoff approximation): zero-thickness PEC pixels opaque (t=0), open pixels t=1; scalar Rayleigh-Sommerfeld propagation of (t-1)E_inc plus the bare field",
            "realization_class": "physical_passive_geometry", "qualification": "analytical_approximation",
            "omitted": "edge/induced currents on the rings, finite ring thickness and conductivity, polarization dependence, reflection toward the source, ring-to-ring coupling"
        }),
        _ => json!({"supported": false, "reason": "Unknown lens family"}),
    }
}

// --------------------------------------------------------- candidate checks

fn cell_numbers(value: Option<&Value>, key: &str, count: usize) -> Result<Vec<f64>> {
    let Some(values) = value
        .and_then(Value::as_array)
        .filter(|values| values.len() == count)
    else {
        return invalid(format!(
            "Candidate {key} must contain {count} finite values"
        ));
    };
    let name = format!("Candidate {key}");
    values
        .iter()
        .map(|value| number(Some(value), &name, -MAX_MAGNITUDE, MAX_MAGNITUDE))
        .collect()
}

/// Validate exact physical arrays against an already admitted scene (port of
/// `lens_contract.validate_candidate`).
///
/// Never compiles or synthesizes geometry and never validates the scene. The
/// candidate pose may differ from the scene (numerical search);
/// [`compile_candidate`] makes the scene pose authoritative when adopting a
/// seed. Declared lens grids are bounded (1..=64 per axis) before any array
/// is walked.
pub fn validate_candidate(spec: &Value, candidate: &Value) -> Result<()> {
    let Some(record) = candidate.as_object() else {
        return invalid("Candidate schema/id are required");
    };
    if record.get("schema").and_then(Value::as_str) != Some(CANDIDATE_SCHEMA)
        || record
            .get("id")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
    {
        return invalid("Candidate schema/id are required");
    }
    finite_tree(candidate, 0)?;
    let Some(declared_lenses) = spec.get("lenses").and_then(Value::as_array) else {
        return invalid("spec.lenses must list the declared physical lenses");
    };
    let Some(lenses) = record
        .get("lenses")
        .and_then(Value::as_array)
        .filter(|lenses| lenses.len() == declared_lenses.len())
    else {
        return invalid(
            "Candidate must preserve every declared physical lens; clear the retained seed explicitly to resynthesize",
        );
    };
    for (declared, realized) in declared_lenses.iter().zip(lenses) {
        let Some(realized) = realized.as_object() else {
            return invalid("Candidate lenses must contain explicit physical records");
        };
        let family = string(declared.get("family"), "lens.family")?;
        let mut keys = vec![
            "id",
            "family",
            "interaction",
            "material",
            "grid_shape",
            "size_m",
            "shape",
            "applies_to",
        ];
        if family == "dielectric_grin" {
            keys.push("slab_thickness_m");
        }
        if family == "transmitarray" {
            keys.push("cell_table");
        }
        for key in keys {
            let Some(expected) = declared.get(key) else {
                return invalid(format!("scene lens is missing {key}"));
            };
            if !py_eq(realized.get(key).unwrap_or(&Value::Null), expected) {
                return invalid(format!(
                    "Candidate {key} does not match the scene; clear the retained seed explicitly before incompatible resynthesis"
                ));
            }
        }
        pose(realized.get("transform"), "Candidate transform")?;
        let [nx, ny] = grid_shape(declared)?;
        let count = nx * ny;
        cell_numbers(realized.get("phase_rad"), "phase_rad", count)?;
        let thickness = cell_numbers(realized.get("thickness_m"), "thickness_m", count)?;
        match family {
            "ideal_phase_sheet" => {
                if thickness.iter().any(|&h| h != 0.0) {
                    return invalid("An ideal phase sheet cannot contain physical thickness");
                }
            }
            "metal_zone_plate" => {
                if thickness.iter().any(|&h| h != 0.0) {
                    return invalid(
                        "A metal zone plate is a zero-thickness screen; it cannot contain dielectric thickness",
                    );
                }
                let binary = realized
                    .get("mask")
                    .and_then(Value::as_array)
                    .is_some_and(|mask| {
                        mask.len() == count
                            && mask
                                .iter()
                                .all(|m| is_int(m) && matches!(m.as_i64(), Some(0 | 1)))
                    });
                if !binary {
                    return invalid(format!(
                        "Candidate mask must contain {count} binary integers (1 open, 0 opaque PEC)"
                    ));
                }
            }
            "dielectric_grin" => {
                let slab = number(
                    declared.get("slab_thickness_m"),
                    "slab_thickness_m",
                    0.0,
                    1.0,
                )?;
                if thickness
                    .iter()
                    .any(|&h| (h - slab).abs() > EXACT_TOLERANCE)
                {
                    return invalid(
                        "A GRIN/infill lens keeps the declared uniform slab_thickness_m in every cell",
                    );
                }
                let Some(model) = declared
                    .pointer("/material/effective_permittivity")
                    .filter(|model| model.is_object())
                else {
                    return invalid("dielectric_grin requires material.effective_permittivity");
                };
                let range = vector(
                    model.get("infill_fraction_range"),
                    "infill_fraction_range",
                    2,
                )?;
                let (lo_f, hi_f) = (range[0], range[1]);
                let step_f = number(model.get("infill_step"), "infill_step", 1e-6, 1.0)?;
                let Some(infill) = realized
                    .get("infill_fraction")
                    .and_then(Value::as_array)
                    .filter(|infill| infill.len() == count)
                else {
                    return invalid(format!(
                        "Candidate infill_fraction must contain {count} values"
                    ));
                };
                for value in infill {
                    let value = number(Some(value), "Candidate infill_fraction", 0.0, 1.0)?;
                    if value < lo_f - EXACT_TOLERANCE || value > hi_f + EXACT_TOLERANCE {
                        return invalid(
                            "Candidate infill_fraction violates the declared printable infill range",
                        );
                    }
                    let steps = (value - lo_f) / step_f;
                    if (steps - steps.round_ties_even()).abs() >= STEP_TOLERANCE
                        && (value - hi_f).abs() > EXACT_TOLERANCE
                    {
                        return invalid(
                            "Candidate infill_fraction violates the declared infill step",
                        );
                    }
                }
            }
            "transmitarray" => {
                let Some(table) = declared.get("cell_table").filter(|table| table.is_object())
                else {
                    return invalid(
                        "transmitarray requires a characterized unit-cell table embedded as lens.cell_table",
                    );
                };
                let total = number(
                    table.pointer("/stackup/total_thickness_m"),
                    "stackup.total_thickness_m",
                    0.0,
                    0.1,
                )?;
                if thickness
                    .iter()
                    .any(|&h| (h - total).abs() > EXACT_TOLERANCE)
                {
                    return invalid(
                        "A transmitarray candidate carries the characterized stackup thickness in every cell",
                    );
                }
                let Some(states) = table.get("states").and_then(Value::as_array) else {
                    return invalid("cell_table.states must list the characterized states");
                };
                let n = states.len();
                let indexed = realized
                    .get("state_index")
                    .and_then(Value::as_array)
                    .is_some_and(|indices| {
                        indices.len() == count
                            && indices.iter().all(|index| {
                                is_int(index)
                                    && index
                                        .as_i64()
                                        .is_some_and(|i| usize::try_from(i).is_ok_and(|i| i < n))
                            })
                    });
                if !indexed {
                    return invalid(format!(
                        "Candidate state_index must contain {count} integers indexing the {n} characterized states"
                    ));
                }
            }
            _ => {
                let lo = number(declared.get("min_thickness_m"), "min_thickness_m", 0.0, 1.0)?;
                let hi = number(declared.get("max_thickness_m"), "max_thickness_m", lo, 1.0)?;
                let step = number(
                    declared.get("thickness_step_m"),
                    "thickness_step_m",
                    1e-7,
                    0.1,
                )?;
                for &h in &thickness {
                    if h < lo - EXACT_TOLERANCE || h > hi + EXACT_TOLERANCE {
                        return invalid("Candidate thickness violates fabrication bounds");
                    }
                    let steps = h / step;
                    if (steps - steps.round_ties_even()).abs() >= STEP_TOLERANCE
                        && (h - lo).abs() > EXACT_TOLERANCE
                        && (h - hi).abs() > EXACT_TOLERANCE
                    {
                        return invalid("Candidate thickness violates the fabrication layer step");
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------- domain checks

/// Reject illumination outside the table's incidence/polarization validity;
/// no extrapolation (port of `check_transmitarray_domain`).
///
/// Incidence is the angle between the lens normal and the ray from each
/// aperture's mean element position (phase-centre approximation) to each
/// cell centre, over every side the lens applies to. The co-polar fraction
/// is `sum |E_t . axis|^2 / sum |E_t|^2` of the tangential incident field of
/// every beam at the reference frequency, with `axis = R axis_local`. The
/// report carries the maximum incidence and minimum fraction found.
pub fn check_transmitarray_domain(
    spec: &Value,
    lens: &Value,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Value> {
    check()?;
    if !spec.is_object() {
        return invalid("spec must be a lens scene object");
    }
    if !lens.is_object() {
        return invalid("lens must be an object");
    }
    let lens_id = lens
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("<unnamed>");
    let applies_to = match string(lens.get("applies_to"), "lens.applies_to")? {
        side @ ("tx" | "rx" | "both") => side,
        _ => return invalid("applies_to must be tx, rx or both"),
    };
    let Some(table) = lens.get("cell_table").filter(|table| table.is_object()) else {
        return invalid(
            "transmitarray requires a characterized unit-cell table embedded as lens.cell_table (schema metahz.lens-unit-cell-table/v1)",
        );
    };
    let Some(validity) = table
        .get("validity")
        .filter(|validity| validity.is_object())
    else {
        return invalid("cell_table.validity must declare incidence_theta_deg and polarization");
    };
    let theta_max = vector(
        validity.get("incidence_theta_deg"),
        "validity.incidence_theta_deg",
        2,
    )?[1];
    let Some(polarization) = validity.get("polarization").filter(|p| p.is_object()) else {
        return invalid(
            "cell_table.validity.polarization must declare axis_local and minimum_copolar_fraction",
        );
    };
    let axis_local = vector(
        polarization.get("axis_local"),
        "validity.polarization.axis_local",
        3,
    )?;
    let minimum = number(
        polarization.get("minimum_copolar_fraction"),
        "validity.polarization.minimum_copolar_fraction",
        0.0,
        1.0,
    )?;
    let reference = number(
        spec.get("reference_frequency_Hz"),
        "reference_frequency_Hz",
        FREQUENCY_RANGE.0,
        FREQUENCY_RANGE.1,
    )?;
    let Some(beams) = spec
        .get("beams")
        .and_then(Value::as_array)
        .filter(|beams| !beams.is_empty() && beams.len() <= MAX_BEAMS)
    else {
        return invalid("beams must contain 1–16 states");
    };
    pose(lens.get("transform"), "lens transform")?;
    let angles = vector(
        lens.pointer("/transform/rotation_deg"),
        "lens transform.rotation_deg",
        3,
    )?;
    let rotation = rotation_matrix([angles[0], angles[1], angles[2]])?;
    let normal = column(rotation, 2);
    let axis = apply(rotation, [axis_local[0], axis_local[1], axis_local[2]]);
    grid_shape(lens)?;
    let grid = lens_grid(lens, 1)?;
    if grid.points.is_empty() {
        return invalid(format!("transmitarray '{lens_id}' has no active cells"));
    }
    let mut maximum_incidence = 0.0_f64;
    let mut minimum_fraction = 1.0_f64;
    for side in ["tx", "rx"] {
        if applies_to != side && applies_to != "both" {
            continue;
        }
        check()?;
        let aperture = spec
            .get(side)
            .filter(|aperture| aperture.is_object())
            .ok_or_else(|| ApiError::invalid(format!("spec.{side} must be an aperture object")))?;
        let elements = aperture_elements(aperture)?;
        if elements.is_empty() {
            return invalid(format!("spec.{side} must contain at least one element"));
        }
        let mut centre = [0.0_f64; 3];
        for element in &elements {
            for (sum, &coordinate) in centre.iter_mut().zip(element) {
                *sum += coordinate;
            }
        }
        let count = elements.len() as f64;
        for sum in &mut centre {
            *sum /= count;
        }
        let mut theta = f64::NEG_INFINITY;
        for &point in &grid.points {
            let direction = minus(point, centre);
            let cosine = dot(direction, normal) / dot(direction, direction).sqrt();
            if !cosine.is_finite() {
                return invalid(format!(
                    "A cell of transmitarray '{lens_id}' coincides with the {side} aperture phase centre; the incidence angle is undefined"
                ));
            }
            theta = theta.max(cosine.abs().clamp(0.0, 1.0).acos().to_degrees());
        }
        maximum_incidence = maximum_incidence.max(theta);
        if theta > theta_max + INCIDENCE_TOLERANCE_DEG {
            return invalid(format!(
                "Incidence angle {theta:.2} deg from the {side} aperture phase centre onto transmitarray '{lens_id}' exceeds the characterized validity {} deg; no extrapolation (move the lens or supply a table characterized at this incidence)",
                fmt_g(theta_max)
            ));
        }
        for beam in beams {
            check()?;
            let beam_id = beam
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("<unnamed>");
            let incident = source_fields_with(spec, side, beam, &grid.points, reference, check)?;
            let mut total = 0.0_f64;
            let mut copolar = 0.0_f64;
            for field in &incident {
                let along: Complex64 =
                    field[0] * normal[0] + field[1] * normal[1] + field[2] * normal[2];
                let tangential = [
                    field[0] - along * normal[0],
                    field[1] - along * normal[1],
                    field[2] - along * normal[2],
                ];
                total += tangential.iter().map(|t| t.norm().powi(2)).sum::<f64>();
                let projected =
                    tangential[0] * axis[0] + tangential[1] * axis[1] + tangential[2] * axis[2];
                copolar += projected.norm().powi(2);
            }
            let fraction = if total > 0.0 { copolar / total } else { 0.0 };
            minimum_fraction = minimum_fraction.min(fraction);
            if fraction < minimum - COPOLAR_TOLERANCE {
                return invalid(format!(
                    "Co-polar fraction {fraction:.3} of the {side} illumination along the characterized cell axis of '{lens_id}' (beam {beam_id}) is below the table's declared minimum {}; polarization validity is not met",
                    fmt_g(minimum)
                ));
            }
        }
    }
    Ok(json!({
        "incidence_model": "angle between the lens normal and the ray from each aperture's mean element position (phase-centre approximation) to each cell",
        "maximum_incidence_deg": maximum_incidence,
        "minimum_copolar_fraction": minimum_fraction
    }))
}

// -------------------------------------------------------------- controls

/// Uniform-material / fully open / single-state control at the same pose; a
/// baseline, not a proposal (port of `uniform_control`).
///
/// The id becomes `uniform-control`; every lens keeps its record, pose and
/// cell count with zero phase, minimum thickness (`dielectric_thickness`),
/// an all-open mask (`metal_zone_plate`), the top of the declared infill
/// range (`dielectric_grin`) or state 0 (`transmitarray`), and a
/// `uniform_control` synthesis note. Cell counts are bounded by [`MAX_CELLS`].
pub fn uniform_control(candidate: &Value) -> Result<Value> {
    let mut uniform = candidate.clone();
    let Some(record) = uniform.as_object_mut() else {
        return invalid("candidate must be an object");
    };
    record.insert("id".to_string(), json!("uniform-control"));
    let Some(lenses) = record.get_mut("lenses").and_then(Value::as_array_mut) else {
        return invalid("candidate.lenses must list the realized lenses");
    };
    for lens in lenses.iter_mut() {
        let Some(item) = lens.as_object_mut() else {
            return invalid("candidate lenses must be objects");
        };
        let Some(count) = item
            .get("phase_rad")
            .and_then(Value::as_array)
            .map(Vec::len)
            .filter(|&count| count <= MAX_CELLS)
        else {
            return invalid(format!(
                "candidate lens phase_rad must list at most {MAX_CELLS} cells"
            ));
        };
        item.insert(
            "phase_rad".to_string(),
            Value::Array(vec![json!(0.0); count]),
        );
        let family = string(item.get("family"), "candidate lens family")?.to_string();
        match family.as_str() {
            "dielectric_thickness" => {
                let Some(lo) = item.get("min_thickness_m").cloned() else {
                    return invalid("candidate lens min_thickness_m is required");
                };
                item.insert("thickness_m".to_string(), Value::Array(vec![lo; count]));
            }
            "metal_zone_plate" => {
                item.insert("mask".to_string(), Value::Array(vec![json!(1); count]));
            }
            "dielectric_grin" => {
                let Some(hi) = item
                    .get("material")
                    .and_then(|material| {
                        material.pointer("/effective_permittivity/infill_fraction_range/1")
                    })
                    .cloned()
                else {
                    return invalid(
                        "candidate lens material.effective_permittivity.infill_fraction_range is required",
                    );
                };
                item.insert("infill_fraction".to_string(), Value::Array(vec![hi; count]));
            }
            "transmitarray" => {
                item.insert(
                    "state_index".to_string(),
                    Value::Array(vec![json!(0); count]),
                );
            }
            _ => {}
        }
        item.insert(
            "synthesis".to_string(),
            json!({"kind": "uniform_control", "note": "uniform-material / open-screen / single-state control at the candidate pose"}),
        );
    }
    Ok(uniform)
}

// -------------------------------------------------------------- compile

/// Cheap structural admission of the scene parts this module reads, before
/// any field evaluation. Full scene validation is the service boundary's.
fn admit_scene(spec: &Value) -> Result<Vec<&Value>> {
    let Some(scene) = spec.as_object() else {
        return invalid("spec must be a lens scene object");
    };
    finite_tree(spec, 0)?;
    number(
        scene.get("reference_frequency_Hz"),
        "reference_frequency_Hz",
        FREQUENCY_RANGE.0,
        FREQUENCY_RANGE.1,
    )?;
    let Some(lenses) = scene
        .get("lenses")
        .and_then(Value::as_array)
        .filter(|lenses| lenses.len() <= MAX_LENSES)
    else {
        return invalid("lenses must contain at most two physical lenses");
    };
    let mut ids: Vec<&str> = Vec::with_capacity(lenses.len());
    for lens in lenses {
        if !lens.is_object() {
            return invalid("lenses must contain lens objects");
        }
        let Some(id) = lens
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !ids.contains(id))
        else {
            return invalid("Lens IDs must be unique strings");
        };
        ids.push(id);
        let Some(family) = lens
            .get("family")
            .and_then(Value::as_str)
            .filter(|f| FAMILIES.contains(f))
        else {
            return invalid("Lens family lacks a characterized physical transmission model");
        };
        let interaction = match lens.get("interaction").and_then(Value::as_str) {
            Some(interaction @ ("transmissive" | "reflective")) => interaction,
            _ => return invalid("interaction must be transmissive or reflective"),
        };
        if let Some(reason) = unsupported_reason(family, interaction) {
            return invalid(reason);
        }
        if !matches!(
            lens.get("shape").and_then(Value::as_str),
            Some("rectangle" | "circle")
        ) {
            return invalid("shape must be rectangle or circle");
        }
        if !matches!(
            lens.get("applies_to").and_then(Value::as_str),
            Some("tx" | "rx" | "both")
        ) {
            return invalid("applies_to must be tx, rx or both");
        }
        pose(lens.get("transform"), "lens transform")?;
        grid_shape(lens)?;
    }
    for side in ["tx", "rx"] {
        let legs = lenses
            .iter()
            .filter(|lens| {
                matches!(lens.get("applies_to").and_then(Value::as_str), Some(a) if a == side || a == "both")
            })
            .count();
        if legs > 1 {
            return invalid(
                "Cascaded interacting lenses on one propagation leg are not implemented",
            );
        }
    }
    if !scene
        .get("beams")
        .and_then(Value::as_array)
        .is_some_and(|beams| !beams.is_empty() && beams.len() <= MAX_BEAMS)
    {
        return invalid("beams must contain 1–16 states");
    }
    Ok(lenses.iter().collect())
}

/// A retained physical design is a seed: copied, re-identified and given the
/// currently declared lens poses, never resynthesized.
fn adopt_seed(seed: &Value, lenses: &[&Value], new_id: &str) -> Result<Value> {
    let mut candidate = seed.clone();
    let Some(record) = candidate.as_object_mut() else {
        return invalid("Candidate schema/id are required");
    };
    let seed_id = record.get("id").cloned().unwrap_or(Value::Null);
    record.insert("seed_candidate_id".to_string(), seed_id);
    record.insert("id".to_string(), Value::String(new_id.to_string()));
    if let Some(realized) = record.get_mut("lenses").and_then(Value::as_array_mut) {
        for (declared, item) in lenses.iter().zip(realized.iter_mut()) {
            if let Some(record) = item.as_object_mut() {
                record.insert(
                    "transform".to_string(),
                    declared.get("transform").cloned().unwrap_or(Value::Null),
                );
            }
        }
    }
    record.insert(
        "initialization".to_string(),
        Value::String(
            "retained physical cell map; scene lens poses applied without resynthesis".to_string(),
        ),
    );
    Ok(candidate)
}

fn synthesize_lens(
    spec: &Value,
    lens: &Value,
    reference_value: &Value,
    reference: f64,
    check: Check<'_>,
) -> Result<Value> {
    let [nx, ny] = grid_shape(lens)?;
    let count = nx * ny;
    let family = string(lens.get("family"), "lens.family")?;
    let interaction = string(lens.get("interaction"), "lens.interaction")?;
    let Some(mut item) = lens.as_object().cloned() else {
        return invalid("lens must be an object");
    };
    let phase = phase_seed_with(spec, lens, check)?;
    if phase.len() != count {
        return invalid("phase seed length differs from the lens cell count");
    }
    let grid = lens_grid(lens, 1)?;
    let mut active = vec![false; count];
    for &cell in &grid.cells {
        let Some(flag) = active.get_mut(cell) else {
            return invalid("lens grid cell index outside the lens");
        };
        *flag = true;
    }
    item.insert("phase_rad".to_string(), floats(&phase)?);
    let mut synthesis = Map::new();
    synthesis.insert("family".to_string(), json!(family));
    synthesis.insert("interaction".to_string(), json!(interaction));
    synthesis.insert(
        "reference_frequency_Hz".to_string(),
        reference_value.clone(),
    );
    synthesis.insert(
        "seed".to_string(),
        json!("conjugate incident/target phase at the reference frequency"),
    );
    match family {
        "dielectric_thickness" if interaction == "transmissive" => {
            let Some(material) = lens.get("material").filter(|material| material.is_object())
            else {
                return invalid("lens.material must be an object");
            };
            let eps = number(material.get("epsilon_r"), "epsilon_r", 1.0, 100.0)?;
            let lo = number(lens.get("min_thickness_m"), "min_thickness_m", 0.0, 1.0)?;
            let hi = number(lens.get("max_thickness_m"), "max_thickness_m", lo, 1.0)?;
            let step = number(lens.get("thickness_step_m"), "thickness_step_m", 1e-7, 0.1)?;
            let delta = eps.sqrt() - 1.0;
            let height: Vec<f64> = if delta <= NULL_INDEX_CONTRAST {
                vec![lo; count]
            } else {
                let slope = 2.0 * PI * reference / C0 * delta;
                phase
                    .iter()
                    .map(|&p| (-p - slope * lo).rem_euclid(2.0 * PI) / slope + lo)
                    .collect()
            };
            let height: Vec<f64> = height
                .iter()
                .map(|&h| ((h / step).round_ties_even() * step).max(lo).min(hi))
                .collect();
            item.insert("thickness_m".to_string(), floats(&height)?);
            synthesis.insert(
                "method".to_string(),
                json!("closed-form (sqrt(eps_r)-1) k h phase-to-height map, quantized to thickness_step_m"),
            );
        }
        "dielectric_thickness" => {
            let (height, info) = realize_reflective_thickness(&phase, lens, reference, &active)?;
            item.insert("thickness_m".to_string(), floats(&height)?);
            merge(&mut synthesis, info)?;
        }
        "metal_zone_plate" => {
            item.insert("thickness_m".to_string(), floats(&vec![0.0; count])?);
            let mask = zone_plate_mask(&phase, lens, &active)?;
            if mask.len() != count {
                return invalid("zone-plate mask length differs from the lens cell count");
            }
            let open = active
                .iter()
                .zip(&mask)
                .filter(|&(&a, &m)| a && m != 0)
                .count();
            let active_count = active.iter().filter(|&&a| a).count();
            item.insert(
                "mask".to_string(),
                Value::Array(mask.iter().map(|&m| json!(m)).collect()),
            );
            synthesis.insert(
                "method".to_string(),
                json!("classic binary Fresnel zones from the actual incident phase and target: open where sin(phase - phase(reference cell) + phase_offset_rad) >= 0, i.e. even half-wavelength path zones open"),
            );
            synthesis.insert("reference_cell".to_string(), json!((ny / 2) * nx + nx / 2));
            synthesis.insert("open_cells".to_string(), json!(open));
            synthesis.insert("opaque_cells".to_string(), json!(active_count - open));
        }
        "dielectric_grin" => {
            let slab = number(lens.get("slab_thickness_m"), "slab_thickness_m", 0.0, 1.0)?;
            item.insert("thickness_m".to_string(), floats(&vec![slab; count])?);
            let (infill, info) = realize_grin_infill(&phase, lens, reference, &active)?;
            item.insert("infill_fraction".to_string(), floats(&infill)?);
            merge(&mut synthesis, info)?;
        }
        "transmitarray" => {
            let total = number(
                lens.pointer("/cell_table/stackup/total_thickness_m"),
                "stackup.total_thickness_m",
                0.0,
                0.1,
            )?;
            item.insert("thickness_m".to_string(), floats(&vec![total; count])?);
            let (states, info) = realize_transmitarray_states(&phase, lens, reference, &active)?;
            item.insert(
                "state_index".to_string(),
                Value::Array(states.iter().map(|&s| json!(s)).collect()),
            );
            merge(&mut synthesis, info)?;
        }
        _ => {
            item.insert("thickness_m".to_string(), floats(&vec![0.0; count])?);
            synthesis.insert(
                "method".to_string(),
                json!("ideal phase specification; no physical realization"),
            );
        }
    }
    item.insert("synthesis".to_string(), Value::Object(synthesis));
    item.insert("model".to_string(), family_model(family, interaction));
    Ok(Value::Object(item))
}

/// Compile the physical candidate of a scene (port of `compile_candidate`).
///
/// * `candidate = Some(explicit)`: the explicit record is validated against
///   the scene and adopted exactly (identity, pose and cell maps untouched;
///   its model class is reported from provenance, not written in).
/// * `candidate = None` with a non-null `spec.initial_candidate`: the retained
///   design is validated and adopted as a seed with `seed_candidate_id`, the
///   supplied `new_id`, the currently declared lens transforms and the
///   original `initialization` note; it is never resynthesized from an edited
///   goal, array or frequency selection.
/// * otherwise a fresh candidate `{schema, id: new_id, optimized_variables:
///   [], locked_variables: [frequencies_Hz, material], lenses}` is synthesized
///   per lens from the conjugate-phase seed at `reference_frequency_Hz`.
///
/// Transmitarray lenses pass [`check_transmitarray_domain`] first. Scene
/// dimensions and supplied candidates are rejected before any field
/// evaluation; `check` is polled before every expensive stage and forwarded
/// to the seed and source-field evaluations.
pub fn compile_candidate(
    spec: &Value,
    candidate: Option<&Value>,
    new_id: &str,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Value> {
    check()?;
    if candidate.is_none() && new_id.is_empty() {
        return invalid("Candidate schema/id are required");
    }
    let lenses = admit_scene(spec)?;
    let reference_value = spec
        .get("reference_frequency_Hz")
        .cloned()
        .unwrap_or(Value::Null);
    let reference = number(
        Some(&reference_value),
        "reference_frequency_Hz",
        FREQUENCY_RANGE.0,
        FREQUENCY_RANGE.1,
    )?;
    // Explicit or retained records must bind to the scene before any field evaluation.
    let supplied = match candidate {
        Some(explicit) => {
            validate_candidate(spec, explicit)?;
            Some(explicit.clone())
        }
        None => match spec.get("initial_candidate") {
            None | Some(Value::Null) => None,
            Some(seed) => {
                validate_candidate(spec, seed)?;
                Some(adopt_seed(seed, &lenses, new_id)?)
            }
        },
    };
    for lens in &lenses {
        if lens.get("family").and_then(Value::as_str) == Some("transmitarray") {
            check_transmitarray_domain(spec, lens, check)?;
        }
    }
    let candidate = match supplied {
        Some(record) => record,
        None => {
            let mut records = Vec::with_capacity(lenses.len());
            for lens in &lenses {
                check()?;
                records.push(synthesize_lens(
                    spec,
                    lens,
                    &reference_value,
                    reference,
                    check,
                )?);
            }
            json!({
                "schema": CANDIDATE_SCHEMA, "id": new_id,
                "optimized_variables": [], "locked_variables": ["frequencies_Hz", "material"],
                "lenses": records
            })
        }
    };
    validate_candidate(spec, &candidate)?;
    Ok(candidate)
}
