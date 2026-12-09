//! Port of metaclaw_core/radome_contract.py: compact, dependency-free contract
//! for a procedurally defined square spherical lens cap.
//! Logical fabrication cells are distinct from full-wave volume discretization.
//! The numerical evaluator owns a scalar approximation, never a Maxwell guarantee.
use metaclaw_contracts::ApiError;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, ApiError>;

pub const C0: f64 = 299_792_458.0;
pub const SCHEMA: &str = "metahz.lens-procedural-radome/v1";
pub const CANDIDATE_SCHEMA: &str = "metahz.lens-procedural-radome-candidate/v1";
pub const RESULT_SCHEMA: &str = "metahz.lens-procedural-radome-result/v1";
pub const MAX_CELLS: u64 = 100_000_000;
pub const SCHEMA_V2: &str = "metahz.lens-procedural-radome/v2";
pub const CANDIDATE_SCHEMA_V2: &str = "metahz.lens-procedural-radome-candidate/v2";
pub const RESULT_SCHEMA_V2: &str = "metahz.lens-procedural-radome-result/v2";
pub const PROFILES_V2: [&str; 2] = ["coupling_compensated", "focal_formula"];
pub const CELL_RESPONSES_V2: [&str; 2] = ["harp_coupled_strip", "harp_unit_cell"];
pub const COEFFICIENT_NAMES: [&str; 4] = [
    "piston",
    "radial_quadratic",
    "radial_quartic",
    "astigmatism",
];
const SCENE_KEYS: [&str; 16] = [
    "schema",
    "id",
    "revision",
    "name",
    "frequency_Hz",
    "source_m",
    "target_m",
    "grid_shape",
    "pitch_m",
    "cap_radius_m",
    "material",
    "realization",
    "design",
    "solver",
    "observation",
    "optimization",
];

/// The original 100-million-cell preset; material and physics belong to this
/// analytical cap model only.
pub fn default_scene() -> Value {
    let pitch = C0 / 60e9 / 8.;
    json!({"schema":SCHEMA,"id":"radome-60ghz-10000x10000-3km","revision":1,
        "name":"3 km lens cap — 60 GHz — 10,000 × 10,000 cells","frequency_Hz":60e9,
        "source_m":[0.,0.,0.],"target_m":[0.,0.,3000.],
        "grid_shape":[10000,10000],"pitch_m":pitch,"cap_radius_m":0.75*10000.*pitch,
        "material":{"name":"Bambu PLA (assumed)","epsilon_r":2.57,"loss_tangent":0.015,
            "status":"user_assumed","reference_frequency_Hz":60e9},
        "realization":{"min_thickness_m":0.0004,"max_thickness_m":0.009,"thickness_step_m":0.0001},
        "design":{"coefficients_rad":[0.,0.,0.,0.],
            "bounds_rad":[[-3.2,3.2],[-1.6,1.6],[-1.6,1.6],[-1.6,1.6]],
            "coefficient_step_rad":0.1},
        "solver":{"fidelity":"analytical","cell_chunk_size":65536},
        "observation":{"offsets_m":[[0.,0.,0.],[3.,0.,0.],[-3.,0.,0.],[0.,3.,0.],[0.,-3.,0.],[0.,0.,-1000.],[0.,0.,1000.]]},
        "optimization":{"mode":"ado","seed":19,"max_evaluations":6,"max_seconds":900.,"max_memory_mb":512}})
}

fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(ApiError::invalid(message))
}
fn keys(value: &Value, expected: &[&str], name: &str) -> Result<()> {
    match value.as_object() {
        Some(o) if o.len() == expected.len() && expected.iter().all(|k| o.contains_key(*k)) => {
            Ok(())
        }
        _ => fail(format!("{name} requires exactly: {}", expected.join(", "))),
    }
}
/// Python `type(v) in (int, float)`: JSON booleans and strings are not numbers.
fn number(value: &Value, name: &str, lo: f64, hi: f64) -> Result<f64> {
    value
        .as_f64()
        .filter(|v| v.is_finite() && lo <= *v && *v <= hi)
        .ok_or_else(|| ApiError::invalid(format!("{name} must be finite in [{lo}, {hi}]")))
}
/// Range first, then strict integer type; an integral JSON float is rejected.
fn integer(value: &Value, name: &str, lo: u64, hi: u64) -> Result<u64> {
    number(value, name, lo as f64, hi as f64)?;
    value
        .as_u64()
        .ok_or_else(|| ApiError::invalid(format!("{name} must be an integer")))
}
fn vector(value: &Value, name: &str) -> Result<[f64; 3]> {
    let a = value
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| ApiError::invalid(format!("{name} requires three SI coordinates")))?;
    Ok([
        number(&a[0], name, -1e6, 1e6)?,
        number(&a[1], name, -1e6, 1e6)?,
        number(&a[2], name, -1e6, 1e6)?,
    ])
}
fn bounded_text(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|s| (1..=200).contains(&s.chars().count()))
}

fn lattice(scene: &Value) -> Result<(f64, Vec<(f64, f64)>)> {
    let design = &scene["design"];
    let step = design["coefficient_step_rad"]
        .as_f64()
        .filter(|s| s.is_finite() && *s > 0.);
    let bounds = design["bounds_rad"].as_array().and_then(|b| {
        b.iter()
            .map(|pair| match pair.as_array().map(Vec::as_slice) {
                Some([lo, hi]) => lo.as_f64().zip(hi.as_f64()),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
    });
    match (step, bounds) {
        (Some(step), Some(bounds)) if bounds.len() == 4 => Ok((step, bounds)),
        _ => fail("Procedural radome design lattice is invalid"),
    }
}
fn on_lattice(value: Option<f64>, (lo, hi): (f64, f64), step: f64) -> Result<f64> {
    let value = value
        .filter(|v| v.is_finite() && lo <= *v && *v <= hi)
        .ok_or_else(|| {
            ApiError::invalid(format!("phase coefficient must be finite in [{lo}, {hi}]"))
        })?;
    // Python round() on a float is ties-to-even.
    let units = (value - lo) / step;
    if (units - units.round_ties_even()).abs() > 1e-6 {
        return fail("Phase coefficient is outside the declared step lattice; no repair");
    }
    Ok(value)
}
/// Four phase-basis coefficients on the declared lattice; no repair.
pub fn validate_coefficients(scene: &Value, values: &[f64]) -> Result<Vec<f64>> {
    if values.len() != 4 {
        return fail("Exactly four phase-basis coefficients are required");
    }
    let (step, bounds) = lattice(scene)?;
    values
        .iter()
        .zip(bounds)
        .map(|(v, b)| on_lattice(Some(*v), b, step))
        .collect()
}
/// JSON form of `validate_coefficients`, for scene and candidate arrays.
pub fn validate_coefficient_values(scene: &Value, values: &Value) -> Result<Vec<f64>> {
    let values = values
        .as_array()
        .filter(|v| v.len() == 4)
        .ok_or_else(|| ApiError::invalid("Exactly four phase-basis coefficients are required"))?;
    let (step, bounds) = lattice(scene)?;
    values
        .iter()
        .zip(bounds)
        .map(|(v, b)| on_lattice(v.as_f64(), b, step))
        .collect()
}

/// True for a `metahz.lens-procedural-radome/v2` scene (or result scene).
pub fn is_v2(scene: &Value) -> bool {
    scene["schema"] == SCHEMA_V2
}

/// Returns a copy of an admitted scene. A v2 schema selects the HARP cell-table
/// contract; every other value keeps the original v1 checks in their order.
pub fn validate_scene(value: &Value) -> Result<Value> {
    if is_v2(value) {
        validate_scene_v2(value)
    } else {
        validate_scene_v1(value)
    }
}

fn validate_scene_v1(value: &Value) -> Result<Value> {
    keys(value, &SCENE_KEYS, "Procedural radome scene")?;
    if value["schema"] != SCHEMA {
        return fail("Unsupported procedural radome schema");
    }
    for key in ["id", "name"] {
        if !bounded_text(&value[key]) {
            return fail(format!("{key} must be a bounded nonempty string"));
        }
    }
    integer(&value["revision"], "revision", 0, i32::MAX as u64)?;
    let frequency = number(&value["frequency_Hz"], "frequency_Hz", 1e9, 300e9)?;
    let source = vector(&value["source_m"], "source_m")?;
    let target = vector(&value["target_m"], "target_m")?;
    let shape = value["grid_shape"]
        .as_array()
        .filter(|s| s.len() == 2)
        .ok_or_else(|| ApiError::invalid("grid_shape requires nx, ny"))?;
    let nx = integer(&shape[0], "logical cell count", 2, 10000)?;
    let ny = integer(&shape[1], "logical cell count", 2, 10000)?;
    if nx * ny > MAX_CELLS {
        return fail("Procedural lens exceeds 100 million logical cells");
    }
    let pitch = number(&value["pitch_m"], "pitch_m", 1e-6, 0.1)?;
    let radius = number(&value["cap_radius_m"], "cap_radius_m", 1e-3, 1e4)?;
    let corner = (nx as f64 * pitch / 2.).hypot(ny as f64 * pitch / 2.);
    if radius <= corner * 1.01 {
        return fail("Cap radius must exceed the full square corner radius by at least 1%");
    }
    if target[2] - source[2] <= radius + 1. {
        return fail("Target must lie beyond the complete cap along world +z");
    }
    let material = &value["material"];
    keys(
        material,
        &[
            "name",
            "epsilon_r",
            "loss_tangent",
            "status",
            "reference_frequency_Hz",
        ],
        "material",
    )?;
    if !bounded_text(&material["name"]) || material["status"] != "user_assumed" {
        return fail("This preset requires explicitly user-assumed material data");
    }
    number(&material["epsilon_r"], "epsilon_r", 1.01, 20.)?;
    number(&material["loss_tangent"], "loss_tangent", 0., 0.2)?;
    if material["reference_frequency_Hz"].as_f64() != Some(frequency) {
        return fail("No material frequency extrapolation is supported in this preset");
    }
    let realization = &value["realization"];
    keys(
        realization,
        &["min_thickness_m", "max_thickness_m", "thickness_step_m"],
        "realization",
    )?;
    let lo = number(&realization["min_thickness_m"], "min_thickness_m", 0., 0.1)?;
    let hi = number(
        &realization["max_thickness_m"],
        "max_thickness_m",
        lo + 1e-6,
        0.1,
    )?;
    number(
        &realization["thickness_step_m"],
        "thickness_step_m",
        1e-6,
        hi - lo,
    )?;
    let design = &value["design"];
    keys(
        design,
        &["coefficients_rad", "bounds_rad", "coefficient_step_rad"],
        "design",
    )?;
    design_lattice(value, design)?;
    let solver = &value["solver"];
    keys(solver, &["fidelity", "cell_chunk_size"], "solver")?;
    if solver["fidelity"] != "analytical" {
        return fail("Procedural cap supports only its declared scalar approximation");
    }
    integer(&solver["cell_chunk_size"], "cell_chunk_size", 256, 65536)?;
    observation_and_optimization(value, source, target, radius)?;
    Ok(value.clone())
}

/// Step, bounds and on-lattice coefficients (shared by v1 and v2, v1 order).
fn design_lattice(value: &Value, design: &Value) -> Result<()> {
    number(
        &design["coefficient_step_rad"],
        "coefficient_step_rad",
        0.001,
        1.,
    )?;
    let bounds = design["bounds_rad"]
        .as_array()
        .filter(|b| b.len() == 4)
        .ok_or_else(|| ApiError::invalid("Exactly four coefficient bounds are required"))?;
    for bound in bounds {
        let pair = bound
            .as_array()
            .filter(|b| b.len() == 2)
            .ok_or_else(|| ApiError::invalid("Each phase bound requires lower and upper"))?;
        let lower = number(&pair[0], "phase lower bound", -10., 10.)?;
        number(&pair[1], "phase upper bound", lower + 0.001, 10.)?;
    }
    validate_coefficient_values(value, &design["coefficients_rad"])?;
    Ok(())
}

/// Observation probes and ADO budget (shared by v1 and v2, v1 order).
fn observation_and_optimization(
    value: &Value,
    source: [f64; 3],
    target: [f64; 3],
    radius: f64,
) -> Result<()> {
    keys(&value["observation"], &["offsets_m"], "observation")?;
    let offsets = value["observation"]["offsets_m"]
        .as_array()
        .filter(|o| {
            (1..=9).contains(&o.len())
                && o[0]
                    .as_array()
                    .is_some_and(|z| z.len() == 3 && z.iter().all(|v| v.as_f64() == Some(0.)))
        })
        .ok_or_else(|| {
            ApiError::invalid("One to nine probes required; first offset must be the exact target")
        })?;
    for offset in offsets {
        let o = vector(offset, "observation offset")?;
        if o[0].abs() > 100.
            || o[1].abs() > 100.
            || o[2].abs() > 1000.
            || target[2] + o[2] - source[2] <= radius + 1.
        {
            return fail(
                "Diagnostic offsets must remain within 100 m laterally / 1000 m axially and beyond the cap",
            );
        }
    }
    let opt = &value["optimization"];
    keys(
        opt,
        &[
            "mode",
            "seed",
            "max_evaluations",
            "max_seconds",
            "max_memory_mb",
        ],
        "optimization",
    )?;
    if opt["mode"] != "ado" {
        return fail("Procedural cap optimization uses the configured ADO model");
    }
    integer(&opt["seed"], "seed", 0, i32::MAX as u64)?;
    integer(&opt["max_evaluations"], "max_evaluations", 5, 24)?;
    number(&opt["max_seconds"], "max_seconds", 10., 3600.)?;
    number(&opt["max_memory_mb"], "max_memory_mb", 256., 2048.)?;
    Ok(())
}

const SCENE_KEYS_V2: [&str; 16] = [
    "schema",
    "id",
    "revision",
    "name",
    "frequency_Hz",
    "source_m",
    "target_m",
    "tessellation",
    "cap_radius_m",
    "material",
    "realization",
    "unit_cell",
    "design",
    "solver",
    "observation",
    "optimization",
];

/// The current 1,188,973-cell HARP cell-table preset. `default_scene()` stays v1
/// for saved jobs and their tests. Source, target, material and realization are
/// the constants `radome_design::parse_design` pins the asset to, so this preset
/// passes `validate_scene` for every asset that validates.
pub fn current_default_scene() -> Value {
    use crate::radome_design as d;
    json!({"schema":SCHEMA_V2,"id":"radome-60ghz-1m-harp-3km","revision":1,
        "name":"3 km lens cap — 60 GHz — 1,188,973 cells","frequency_Hz":d::FREQUENCY_HZ,
        "source_m":d::SOURCE_M,"target_m":d::TARGET_M,
        "tessellation":{"rule":d::TESSELLATION_RULE,"cell_arc_m":d::cell_arc_m(),
            "footprint_cells":[d::FOOTPRINT_CELLS,d::FOOTPRINT_CELLS],"ring_count":d::RING_COUNT,"cell_count":d::CELL_COUNT},
        "cap_radius_m":d::CAP_RADIUS_M,
        "material":{"name":"Bambu PLA (assumed)","epsilon_r":d::EPSILON_R,"loss_tangent":d::LOSS_TANGENT,
            "status":"user_assumed","reference_frequency_Hz":d::FREQUENCY_HZ},
        "realization":{"min_thickness_m":d::MIN_THICKNESS_M,"max_thickness_m":d::MAX_THICKNESS_M,"thickness_step_m":d::THICKNESS_STEP_M},
        "unit_cell":{"model":"harp_periodic_cell_table","design_id":d::DESIGN_ID},
        "design":{"profile":"coupling_compensated","coefficients_rad":[0.,0.,0.,0.],
            "bounds_rad":[[-3.2,3.2],[-1.6,1.6],[-1.6,1.6],[-1.6,1.6]],
            "coefficient_step_rad":0.1},
        "solver":{"fidelity":"analytical","cell_response":"harp_coupled_strip","cell_chunk_size":65536},
        "observation":{"offsets_m":[[0.,0.,0.],[3.,0.,0.],[-3.,0.,0.],[0.,3.,0.],[0.,-3.,0.],[0.,0.,-1000.],[0.,0.,1000.]]},
        "optimization":{"mode":"ado","seed":19,"max_evaluations":6,"max_seconds":900.,"max_memory_mb":512}})
}

/// v2 scene admission (contract section 4). The embedded HARP design asset must
/// validate; material and realization must equal the asset exactly.
fn validate_scene_v2(value: &Value) -> Result<Value> {
    use crate::radome_design as d;
    keys(value, &SCENE_KEYS_V2, "Procedural radome v2 scene")?;
    if value["schema"] != SCHEMA_V2 {
        return fail("Unsupported procedural radome schema");
    }
    let asset = d::design()?;
    for key in ["id", "name"] {
        if !bounded_text(&value[key]) {
            return fail(format!("{key} must be a bounded nonempty string"));
        }
    }
    integer(&value["revision"], "revision", 0, i32::MAX as u64)?;
    let frequency = number(&value["frequency_Hz"], "frequency_Hz", 1e9, 300e9)?;
    if frequency != d::FREQUENCY_HZ {
        return fail("The HARP cell-table radome is defined only at 60 GHz");
    }
    let source = vector(&value["source_m"], "source_m")?;
    let target = vector(&value["target_m"], "target_m")?;
    let tessellation = &value["tessellation"];
    keys(
        tessellation,
        &[
            "rule",
            "cell_arc_m",
            "footprint_cells",
            "ring_count",
            "cell_count",
        ],
        "tessellation",
    )?;
    let footprint = tessellation["footprint_cells"].as_array();
    if tessellation["rule"] != d::TESSELLATION_RULE
        || tessellation["cell_arc_m"].as_f64() != Some(d::cell_arc_m())
        || !footprint.is_some_and(|f| {
            f.len() == 2 && f.iter().all(|n| n.as_u64() == Some(d::FOOTPRINT_CELLS))
        })
        || tessellation["ring_count"].as_u64() != Some(d::RING_COUNT as u64)
        || tessellation["cell_count"].as_u64() != Some(d::CELL_COUNT)
    {
        return fail(format!(
            "Tessellation must be {} with lambda/8 arc, 1000 x 1000 footprint, {} rings and {} cells",
            d::TESSELLATION_RULE,
            d::RING_COUNT,
            d::CELL_COUNT
        ));
    }
    let radius = number(&value["cap_radius_m"], "cap_radius_m", 1e-3, 1e4)?;
    if radius != d::CAP_RADIUS_M {
        return fail("The HARP cell-table radome has a fixed 0.5 m cap radius");
    }
    if target[2] - source[2] <= radius + 1. {
        return fail("Target must lie beyond the complete cap along world +z");
    }
    let material = &value["material"];
    keys(
        material,
        &[
            "name",
            "epsilon_r",
            "loss_tangent",
            "status",
            "reference_frequency_Hz",
        ],
        "material",
    )?;
    if !bounded_text(&material["name"]) || material["status"] != "user_assumed" {
        return fail("This preset requires explicitly user-assumed material data");
    }
    let epsilon = number(&material["epsilon_r"], "epsilon_r", 1.01, 20.)?;
    let loss = number(&material["loss_tangent"], "loss_tangent", 0., 0.2)?;
    if epsilon != asset.epsilon_r || loss != asset.loss_tangent {
        return fail(format!(
            "The HARP cell table is valid only for epsilon_r {} and loss tangent {}",
            asset.epsilon_r, asset.loss_tangent
        ));
    }
    if material["reference_frequency_Hz"].as_f64() != Some(frequency) {
        return fail("No material frequency extrapolation is supported in this preset");
    }
    let realization = &value["realization"];
    keys(
        realization,
        &["min_thickness_m", "max_thickness_m", "thickness_step_m"],
        "realization",
    )?;
    if realization["min_thickness_m"].as_f64() != Some(asset.min_thickness)
        || realization["max_thickness_m"].as_f64() != Some(asset.max_thickness)
        || realization["thickness_step_m"].as_f64() != Some(asset.thickness_step)
    {
        return fail(format!(
            "The HARP cell table is valid only for thickness {} m to {} m in {} m steps",
            asset.min_thickness, asset.max_thickness, asset.thickness_step
        ));
    }
    keys(&value["unit_cell"], &["model", "design_id"], "unit_cell")?;
    if value["unit_cell"]["model"] != "harp_periodic_cell_table"
        || value["unit_cell"]["design_id"] != d::DESIGN_ID
    {
        return fail(format!(
            "unit_cell must be the harp_periodic_cell_table of design {}",
            d::DESIGN_ID
        ));
    }
    let design = &value["design"];
    keys(
        design,
        &[
            "profile",
            "coefficients_rad",
            "bounds_rad",
            "coefficient_step_rad",
        ],
        "design",
    )?;
    let profile = design["profile"].as_str().unwrap_or("");
    if !PROFILES_V2.contains(&profile) {
        return fail("design.profile must be coupling_compensated or focal_formula");
    }
    design_lattice(value, design)?;
    let solver = &value["solver"];
    keys(
        solver,
        &["fidelity", "cell_response", "cell_chunk_size"],
        "solver",
    )?;
    if solver["fidelity"] != "analytical" {
        return fail("Procedural cap supports only its declared scalar approximation");
    }
    let response = solver["cell_response"].as_str().unwrap_or("");
    if !CELL_RESPONSES_V2.contains(&response) {
        return fail("solver.cell_response must be harp_coupled_strip or harp_unit_cell");
    }
    integer(&solver["cell_chunk_size"], "cell_chunk_size", 256, 65536)?;
    observation_and_optimization(value, source, target, radius)?;
    if (profile == "coupling_compensated" || response == "harp_coupled_strip")
        && (source != asset.source || target != asset.target)
    {
        return fail(format!(
            "The coupling_compensated profile and harp_coupled_strip response are retained only for source_m {:?} and target_m {:?}; another source or target requires design.profile \"focal_formula\" with solver.cell_response \"harp_unit_cell\"",
            asset.source, asset.target
        ));
    }
    Ok(value.clone())
}
