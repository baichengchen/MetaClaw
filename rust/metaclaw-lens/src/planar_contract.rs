//! SI input admission for the original five-family planar Lens Designer.
//! Validation preserves declared geometry, frequency, sampling and provenance.
use metaclaw_contracts::ApiError;
use serde_json::{Value, json};
use std::collections::BTreeSet;
type Result<T> = std::result::Result<T, ApiError>;
pub const SCHEMA: &str = "metahz.lens-scene/v1";
pub const RESULT_SCHEMA: &str = "metahz.lens-result/v1";
/// Original production example scenes, retained as source assets; no runtime Python.
pub fn presets() -> Result<Value> {
    let presets: Value = serde_json::from_str(include_str!("../assets/planar-scenes.json"))
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    for value in presets
        .as_object()
        .ok_or_else(|| ApiError::invalid("Preset mapping required"))?
        .values()
    {
        validate_scene(value)?;
    }
    Ok(presets)
}
pub fn validate_finite_tree(value: &Value) -> Result<()> {
    tree(value, 0, &mut 4_500_000)
}
fn require(test: bool, message: &str) -> Result<()> {
    if test {
        Ok(())
    } else {
        Err(ApiError::invalid(message))
    }
}
fn num(v: &Value, lo: f64, hi: f64) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite() && *x >= lo && *x <= hi)
        .ok_or_else(|| ApiError::invalid(format!("Finite number in [{lo},{hi}] required")))
}
fn integer(v: &Value, lo: u64, hi: u64) -> Result<u64> {
    v.as_u64()
        .filter(|n| *n >= lo && *n <= hi)
        .ok_or_else(|| ApiError::invalid(format!("Integer in [{lo},{hi}] required")))
}
fn list(v: &Value, lo: usize, hi: usize) -> Result<&[Value]> {
    v.as_array()
        .filter(|a| a.len() >= lo && a.len() <= hi)
        .map(Vec::as_slice)
        .ok_or_else(|| ApiError::invalid(format!("Array length {lo}–{hi} required")))
}
fn vector(v: &Value, n: usize) -> Result<Vec<f64>> {
    list(v, n, n)?.iter().map(|v| num(v, -1e6, 1e6)).collect()
}
fn unit(v: &Value) -> Result<()> {
    let a = vector(v, 3)?;
    require(
        (a.iter().map(|x| x * x).sum::<f64>() - 1.).abs() <= 1e-6,
        "Unit vector required",
    )
}
fn pose(v: &Value) -> Result<()> {
    vector(&v["position_m"], 3)?;
    vector(&v["rotation_deg"], 3)?;
    Ok(())
}
fn choice(v: &Value, options: &[&str]) -> Result<()> {
    require(
        v.as_str().is_some_and(|s| options.contains(&s)),
        "Unsupported named option",
    )
}
fn text(v: &Value, nonempty: bool) -> Result<&str> {
    v.as_str()
        .filter(|s| !nonempty || !s.is_empty())
        .ok_or_else(|| ApiError::invalid("String required"))
}
fn optional_list<'a>(v: &'a Value, key: &str) -> Result<&'a [Value]> {
    match v.get(key) {
        None => Ok(&[]),
        Some(v) => list(v, 0, 100000),
    }
}
fn tree(v: &Value, depth: usize, remaining: &mut usize) -> Result<()> {
    require(
        depth <= 30 && *remaining > 0,
        "Scene tree exceeds depth/node admission",
    )?;
    *remaining -= 1;
    match v {
        Value::Array(a) => {
            require(a.len() <= 100000, "Scene array exceeds limit")?;
            for v in a {
                tree(v, depth + 1, remaining)?;
            }
        }
        Value::Object(m) => {
            for v in m.values() {
                tree(v, depth + 1, remaining)?;
            }
        }
        Value::Number(n) => {
            require(
                n.as_f64().is_some_and(f64::is_finite),
                "Scene number is not finite",
            )?;
        }
        _ => {}
    }
    Ok(())
}
fn physics_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| physics_equal(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, a)| b.get(k).is_some_and(|b| physics_equal(a, b)))
        }
        _ => a == b,
    }
}

/// Version 2 of the unit-cell table (docs/unit-cell/CONTRACTS.md section 3).
pub const UNIT_CELL_TABLE_SCHEMA_V2: &str = "metahz.lens-unit-cell-table/v2";
/// Lens Studio consumes transmissive tables only.
pub const REFLECTIVE_UNIT_CELL_TABLE_REASON: &str = "A reflective unit-cell profile is for the Metasurface Designer; Lens Studio accepts transmissive profiles only.";
pub fn validate_unit_cell_table(table: &Value) -> Result<Value> {
    tree(table, 0, &mut 4_500_000)?;
    let v2 = table["schema"] == UNIT_CELL_TABLE_SCHEMA_V2;
    require(
        v2 || table["schema"] == "metahz.lens-unit-cell-table/v1",
        "Unit-cell table schema required",
    )?;
    if v2 {
        require(
            table["kind"] == "transmissive" || table["kind"] == "reflective",
            "Unit-cell table v2 kind must be transmissive or reflective",
        )?;
        require(
            table["kind"] == "transmissive",
            REFLECTIVE_UNIT_CELL_TABLE_REASON,
        )?;
    }
    let mut value = table.clone();
    text(&value["id"], true)?;
    choice(
        &value["status"],
        &[
            "development_fixture_not_qualified",
            "characterized_unqualified",
            "qualified",
        ],
    )?;
    text(&value["provenance"]["source"], true)?;
    let synthetic = value["provenance"]["synthetic"]
        .as_bool()
        .ok_or_else(|| ApiError::invalid("Explicit synthetic provenance flag required"))?;
    require(
        !synthetic || value["status"] == "development_fixture_not_qualified",
        "Synthetic table cannot be qualified",
    )?;
    if value["status"] == "qualified" {
        for key in ["campaign_id", "solver", "evidence"] {
            text(&value["qualification"][key], true)?;
        }
    }
    num(&value["cell_pitch_m"], 1e-6, 0.1)?;
    num(&value["stackup"]["total_thickness_m"], 0., 0.1)?;
    for layer in list(&value["stackup"]["layers"], 1, 64)? {
        text(&layer["name"], false)?;
        text(&layer["material"], false)?;
        num(&layer["thickness_m"], 0., 0.1)?;
    }
    for key in ["input", "output"] {
        text(&value["stackup"]["reference_planes"][key], true)?;
    }
    list(&value["materials"], 0, 100000)?;
    let frequencies = list(&value["frequency_grid_Hz"], 1, 64)?
        .iter()
        .map(|f| num(f, 1e6, 1e12))
        .collect::<Result<Vec<_>>>()?;
    require(
        frequencies.windows(2).all(|w| w[1] > w[0]),
        "Table frequencies must increase",
    )?;
    let span = json!([frequencies[0], frequencies[frequencies.len() - 1]]);
    require(value["validity"].is_object(), "Table validity required")?;
    if let Some(declared) = value["validity"].get("frequency_Hz") {
        require(
            physics_equal(declared, &span),
            "Validity differs from characterized frequency span",
        )?;
    }
    value["validity"]["frequency_Hz"] = span;
    let theta = vector(&value["validity"]["incidence_theta_deg"], 2)?;
    require(
        theta[0] == 0. && theta[1] > 0. && theta[1] <= 89.,
        "Incidence domain must be [0,maximum] up to89degrees",
    )?;
    let polarization = &value["validity"]["polarization"];
    require(
        polarization["basis"] == "linear",
        "Linear cell basis required",
    )?;
    unit(&polarization["axis_local"])?;
    require(
        num(&polarization["axis_local"][2], -1e6, 1e6)?.abs() <= 1e-9,
        "Cell axis must be tangential",
    )?;
    num(&polarization["minimum_copolar_fraction"], 1e-6, 1.)?;
    let mut ids = BTreeSet::new();
    for state in list(&value["states"], 2, 256)? {
        require(
            ids.insert(text(&state["id"], true)?),
            "Duplicate cell state",
        )?;
        let trans = list(&state["transmission"], frequencies.len(), frequencies.len())?;
        let refl = list(&state["reflection"], frequencies.len(), frequencies.len())?;
        for (t, r) in trans.iter().zip(refl) {
            let mut components = vector(t, 2)?;
            components.extend(vector(r, 2)?);
            require(
                components.iter().map(|x| x * x).sum::<f64>() <= 1. + 1e-9,
                "Cell state violates passivity",
            )?;
        }
    }
    if v2 {
        unit_cell_table_v2(&value, synthetic)?;
    }
    Ok(value)
}
/// The v2 blocks of a transmissive table; they never change how it is consumed.
fn unit_cell_table_v2(value: &Value, synthetic: bool) -> Result<()> {
    let provenance = &value["provenance"];
    require(
        ["harp", "hfss_touchstone", "analytical_tlm"]
            .iter()
            .any(|s| provenance["solver"] == *s)
            || (synthetic && provenance["solver"].is_null()),
        "Unit-cell table v2 provenance.solver must be harp, hfss_touchstone or analytical_tlm",
    )?;
    if let Some(engine) = provenance.get("engine").filter(|e| !e.is_null()) {
        require(
            engine.as_str().is_some_and(|e| e.len() <= 200),
            "Unit-cell table v2 provenance.engine must be a short string",
        )?;
    }
    require(
        provenance["source"] != "Unit Cell Designer" || value["status"] != "qualified",
        "A table computed by the Unit Cell Designer is never qualified",
    )?;
    let swept = &value["swept_variable"];
    require(
        swept["name"]
            .as_str()
            .is_some_and(|n| !n.is_empty() && n.len() <= 64)
            && swept["unit"].as_str().is_some_and(|u| u.len() <= 32),
        "Unit-cell table v2 swept_variable needs a name and a unit",
    )?;
    let states = value["states"].as_array().map_or(0, Vec::len);
    let values = list(&swept["values"], states, states).map_err(|_| {
        ApiError::invalid("Unit-cell table v2 swept_variable.values must give one value per state")
    })?;
    for item in values {
        num(item, -1e12, 1e12)?;
    }
    let project = &value["project"];
    require(
        project.is_object(),
        "Unit-cell table v2 requires the project block it was computed from",
    )?;
    if let Some(template) = project.get("template").filter(|t| !t.is_null()) {
        require(
            template.as_str().is_some_and(|t| t.len() <= 64),
            "Unit-cell table v2 project.template must be a short string",
        )?;
    }
    for key in ["variables", "materials", "parts"] {
        require(
            project[key].as_array().is_some_and(|rows| {
                rows.len() <= 256
                    && rows
                        .iter()
                        .all(|row| row.as_object().is_some_and(|row| row.len() <= 64))
            }),
            &format!("Unit-cell table v2 project.{key} must be a list of at most 256 mappings"),
        )?;
    }
    let planes = &value["reference_planes_m"];
    require(
        planes.is_object(),
        "Unit-cell table v2 requires reference_planes_m",
    )?;
    for key in ["reflection", "transmission"] {
        num(&planes[key], -1., 1.)?;
    }
    Ok(())
}
fn grin(lens: &Value, lo: f64, hi: f64) -> Result<()> {
    let model = &lens["material"]["effective_permittivity"];
    choice(
        &model["model"],
        &["linear_volume_average", "maxwell_garnett", "table"],
    )?;
    choice(
        &model["status"],
        &["user_assumed", "measured", "literature"],
    )?;
    let range = vector(&model["infill_fraction_range"], 2)?;
    require(
        range[0] >= 0. && range[0] < range[1] && range[1] <= 1.,
        "Invalid infill range",
    )?;
    let step = num(&model["infill_step"], 1e-6, 1.)?;
    require(
        step <= range[1] - range[0] + 1e-12,
        "Infill step exceeds domain",
    )?;
    if model["model"] == "table" {
        let rows = list(&model["table"], 2, 100000)?;
        let mut previous = -1.;
        for row in rows {
            let f = num(&row["infill_fraction"], 0., 1.)?;
            require(f > previous, "Infill table must increase")?;
            previous = f;
            num(&row["epsilon_r"], 1., 100.)?;
            num(&row["loss_tangent"], 0., 2.)?;
        }
        require(
            range[0] >= num(&rows[0]["infill_fraction"], 0., 1.)? - 1e-12
                && range[1] <= previous + 1e-12,
            "Infill extrapolation refused",
        )?;
    }
    require(
        num(&lens["slab_thickness_m"], lo, hi)? > 0.,
        "Positive GRIN slab required",
    )
}

pub fn validate_scene(scene: &Value) -> Result<Value> {
    tree(scene, 0, &mut 4_500_000)?;
    require(
        scene["schema"] == "metahz.lens-scene/v1",
        "Lens scene schema required",
    )?;
    integer(&scene["revision"], 1, i32::MAX as u64)?;
    choice(&scene["mode"], &["colocated", "bistatic"])?;
    let shared = scene["shared_aperture"]
        .as_bool()
        .ok_or_else(|| ApiError::invalid("Explicit shared-aperture flag required"))?;
    require(
        !(shared && scene["mode"] == "bistatic"),
        "Bistatic requires independent apertures",
    )?;
    require(
        scene["environment"]["kind"] == "air"
            && scene["environment"]["epsilon_r"].as_f64() == Some(1.),
        "Only homogeneous air is implemented",
    )?;
    let fs = list(&scene["frequencies_Hz"], 1, 21)?
        .iter()
        .map(|f| num(f, 1e6, 1e12))
        .collect::<Result<Vec<_>>>()?;
    for (i, f) in fs.iter().enumerate() {
        require(!fs[..i].contains(f), "Duplicate scene frequencies")?;
    }
    num(
        &scene["reference_frequency_Hz"],
        fs.iter().copied().fold(f64::INFINITY, f64::min),
        fs.iter().copied().fold(0., f64::max),
    )?;
    for side in ["tx", "rx"] {
        let a = &scene[side];
        choice(&a["kind"], &["single", "ula", "planar", "custom"])?;
        pose(&a["transform"])?;
        unit(&a["polarization"])?;
        choice(
            &a["element_model"],
            &["cosine", "dipole_radiative", "isotropic_scalar"],
        )?;
        require(
            a["power_normalization"] == "sum_abs_weights_squared_one",
            "Only relative unit excitation normalization is implemented",
        )?;
        if let Some(v) = a.get("response") {
            vector(v, 2)?;
        }
        for row in optional_list(a, "frequency_response")? {
            num(&row["frequency_Hz"], 1e6, 1e12)?;
            vector(&row["response"], 2)?;
        }
        if a["kind"] == "custom" {
            for e in list(&a["elements"], 1, 256)? {
                vector(&e["position_m"], 3)?;
                if let Some(v) = e.get("rotation_deg") {
                    vector(v, 3)?;
                }
                if let Some(v) = e.get("polarization") {
                    unit(v)?;
                }
                if let Some(v) = e.get("response") {
                    vector(v, 2)?;
                }
            }
        } else {
            let counts = list(&a["counts"], 2, 2)?;
            let n = integer(&counts[0], 1, 64)? * integer(&counts[1], 1, 64)?;
            require(n <= 256, "Aperture exceeds256elements")?;
            for p in list(&a["pitch_m"], 2, 2)? {
                num(p, 1e-8, 10.)?;
            }
        }
    }
    require(
        !shared || physics_equal(&scene["tx"], &scene["rx"]),
        "Shared Tx/Rx physical apertures differ",
    )?;
    let lenses = list(&scene["lenses"], 0, 2)?;
    let mut ids = BTreeSet::new();
    for lens in lenses {
        require(
            ids.insert(text(&lens["id"], false)?),
            "Duplicate lens identity",
        )?;
        let family = text(&lens["family"], true)?;
        let interaction = text(&lens["interaction"], true)?;
        require(
            crate::planar_candidate::family_model(family, interaction)["supported"] == true,
            "Unsupported lens family/interaction",
        )?;
        choice(&lens["interaction"], &["transmissive", "reflective"])?;
        choice(&lens["shape"], &["rectangle", "circle"])?;
        choice(&lens["applies_to"], &["tx", "rx", "both"])?;
        pose(&lens["transform"])?;
        let grid = list(&lens["grid_shape"], 2, 2)?;
        let shape = [integer(&grid[0], 1, 64)?, integer(&grid[1], 1, 64)?];
        let size = vector(&lens["size_m"], 2)?;
        let feature = num(&lens["min_feature_m"], 1e-7, 1.)?;
        for i in 0..2 {
            require(
                size[i] > 0. && size[i] / shape[i] as f64 >= feature - 1e-12,
                "Lens pitch below declared minimum feature",
            )?;
        }
        let lo = num(&lens["min_thickness_m"], 0., 1.)?;
        let hi = num(&lens["max_thickness_m"], lo, 1.)?;
        num(&lens["thickness_step_m"], 1e-7, 0.1)?;
        require(
            num(&lens["nozzle_m"], 1e-6, 0.02)? <= feature,
            "Nozzle exceeds minimum feature",
        )?;
        num(&lens["material"]["epsilon_r"], 1., 100.)?;
        num(&lens["material"]["loss_tangent"], 0., 2.)?;
        choice(
            &lens["material"]["status"],
            &["user_assumed", "measured", "literature"],
        )?;
        if interaction == "reflective"
            && let Some(backing) = lens.get("backing")
        {
            require(
                backing.is_object() && backing["kind"] == "pec",
                "Existing analytical reflection supports only declared PEC backing",
            )?;
        }
        if family == "dielectric_grin" {
            grin(lens, lo, hi)?;
        }
        if family == "transmitarray" {
            let table = validate_unit_cell_table(&lens["cell_table"])?;
            let grid = list(&table["frequency_grid_Hz"], 1, 64)?;
            let lo = num(&grid[0], 1e6, 1e12)?;
            let hi = num(&grid[grid.len() - 1], lo, 1e12)?;
            require(
                fs.iter().all(|f| *f >= lo - 1e-6 && *f <= hi + 1e-6),
                "Unit-cell frequency extrapolation refused",
            )?;
            let pitch = num(&table["cell_pitch_m"], 1e-6, 0.1)?;
            require(
                (0..2).all(|i| (size[i] / shape[i] as f64 - pitch).abs() <= 1e-9),
                "Lens pitch differs from characterized cell pitch",
            )?;
        }
    }
    for side in ["tx", "rx"] {
        require(
            lenses
                .iter()
                .filter(|l| l["applies_to"] == side || l["applies_to"] == "both")
                .count()
                <= 1,
            "Cascaded interacting lenses unsupported",
        )?;
    }
    for beam in list(&scene["beams"], 1, 16)? {
        if let Some(w) = beam.get("weight") {
            num(w, 0., 1e6)?;
        }
        for side in ["tx", "rx"] {
            let w = &beam[side];
            choice(&w["kind"], &["broadside", "steer", "focus", "explicit"])?;
            require(
                w.get("coherence").is_none_or(|c| c == "coherent"),
                "Independent MIMO channels cannot be coherently summed",
            )?;
            choice(&w["phase_model"], &["fixed_phase", "true_time_delay"])?;
            integer(&w["phase_bits"], 0, 16)?;
            choice(&w["taper"], &["uniform", "hann"])?;
            unit(&w["direction"])?;
            vector(&w["focus_m"], 3)?;
            for w in optional_list(w, "weights")? {
                vector(w, 2)?;
            }
        }
        let g = &beam["goal"];
        choice(
            &g["kind"],
            &[
                "finite_focus",
                "multi_focus",
                "region",
                "collimation",
                "scan_coverage",
            ],
        )?;
        let reference = g
            .get("reference")
            .map(|v| text(v, false))
            .transpose()?
            .unwrap_or("world");
        require(
            reference == "world" || ids.contains(reference),
            "Unknown goal frame",
        )?;
        let pts = list(&g["points_m"], 1, 32)?;
        for pt in pts {
            vector(pt, 3)?;
        }
        let weights = list(&g["weights"], pts.len(), pts.len())?
            .iter()
            .map(|w| num(w, 0., 1e6))
            .collect::<Result<Vec<_>>>()?;
        require(
            weights.iter().sum::<f64>() > 0.,
            "Positive goal weight required",
        )?;
        unit(&g["direction"])?;
        num(&g["radius_m"], 1e-6, 100.)?;
    }
    let obs = &scene["observation"];
    vector(&obs["origin_m"], 3)?;
    choice(&obs["plane"], &["xy", "xz", "yz"])?;
    let range = vector(&obs["range_m"], 2)?;
    let lateral = vector(&obs["lateral_m"], 2)?;
    require(
        range[0] > 0. && range[0] < range[1] && lateral[0] < lateral[1],
        "Observation bounds must increase",
    )?;
    let shape = list(&obs["grid_shape"], 2, 2)?;
    require(
        integer(&shape[0], 2, 401)? * integer(&shape[1], 2, 401)? <= 50000,
        "Observation exceeds50000points",
    )?;
    let points = optional_list(obs, "points_m")?;
    require(
        points.len() <= 50000,
        "Explicit observation exceeds50000points",
    )?;
    for p in points {
        vector(p, 3)?;
    }
    let solver = &scene["solver"];
    integer(&solver["quadrature_order"], 1, 8)?;
    let lo = vector(&solver["domain_min_m"], 3)?;
    let hi = vector(&solver["domain_max_m"], 3)?;
    require(
        (0..3).all(|i| lo[i] < hi[i]),
        "Full-wave bounds must increase",
    )?;
    num(&solver["voxel_size_m"], 1e-7, 1.)?;
    integer(&solver["max_voxels"], 1, 1000000)?;
    let opt = &scene["optimization"];
    integer(&opt["max_evaluations"], 1, 10000)?;
    num(&opt["max_seconds"], 0.1, 86400.)?;
    num(&opt["max_memory_mb"], 16., 32768.)?;
    choice(&opt["aggregation"], &["weighted", "worst_case"])?;
    for objective in optional_list(opt, "objectives")? {
        let object = objective
            .as_object()
            .ok_or_else(|| ApiError::invalid("Objective mapping required"))?;
        require(
            object
                .keys()
                .all(|k| ["metric", "weight", "target", "sense", "scale"].contains(&k.as_str())),
            "Unknown objective fields",
        )?;
        require(
            objective["metric"]
                .as_str()
                .is_some_and(|s| crate::planar_metrics::metric_binding(s).is_some()),
            "Unsupported objective metric",
        )?;
        num(&objective["weight"], 0., 1e6)?;
        if !objective["target"].is_null() {
            num(&objective["target"], -1e300, 1e300)?;
        }
        if let Some(v) = objective.get("sense") {
            choice(v, &["maximize", "minimize"])?;
        }
        if let Some(v) = objective.get("scale") {
            num(v, 1e-300, 1e300)?;
        }
    }
    if let Some(v) = opt.get("tolerances") {
        require(
            matches!(v, Value::Null | Value::Bool(false))
                || v.as_array().is_some_and(Vec::is_empty)
                || v.as_object().is_some_and(|m| m.is_empty())
                || v.as_f64() == Some(0.),
            "Tolerance cases are not implemented",
        )?;
    }
    if !scene["initial_candidate"].is_null() {
        crate::planar_candidate::validate_candidate(scene, &scene["initial_candidate"])?;
    }
    if scene.get("distant_focus").is_some() {
        validate_distant_focus(scene)?;
    }
    Ok(scene.clone())
}

pub fn validate_distant_focus(scene: &Value) -> Result<()> {
    let v = &scene["distant_focus"];
    let keys = [
        "schema",
        "operation",
        "requested_target_m",
        "phase_design_target_m",
        "surface_samples",
        "reference_surface_samples",
        "xy_extent_m",
        "xy_step_m",
        "axial_step_m",
        "observation_plane_z_m",
        "array_control",
        "robustness_cases",
        "seed",
    ];
    require(
        v.as_object()
            .is_some_and(|m| m.len() == keys.len() && m.keys().all(|k| keys.contains(&k.as_str())))
            && v["schema"] == "metahz.lens-distant-focus-request/v1",
        "Complete distant-focus request required",
    )?;
    choice(
        &v["operation"],
        &["qualification", "observe", "array_control", "collimation"],
    )?;
    choice(
        &v["array_control"],
        &["reset", "phase_perturbation", "matched_target", "uniform"],
    )?;
    for k in ["requested_target_m", "phase_design_target_m"] {
        require(
            vector(&v[k], 3)?[2] >= 0.1,
            "Distant target must be beyond reference plane",
        )?;
    }
    let n = integer(&v["surface_samples"], 32, 640)?;
    let reference = integer(&v["reference_surface_samples"], 32, 640)?;
    require(reference >= n, "Reference surface cannot be coarser")?;
    let extent = num(&v["xy_extent_m"], 0.01, 1.)?;
    let step = num(&v["xy_step_m"], 0.00025, 0.01)?;
    require(
        ((2. * extent / step).ceil() + 1.).powi(2) <= 100000.,
        "Dense XY plane exceeds100000points",
    )?;
    num(&v["axial_step_m"], 0.001, 0.05)?;
    num(
        &v["observation_plane_z_m"],
        0.1,
        num(&scene["observation"]["range_m"][1], 0.1, 1e6)?,
    )?;
    integer(&v["robustness_cases"], 0, 20)?;
    integer(&v["seed"], 0, i32::MAX as u64)?;
    let opt = &scene["optimization"];
    require(
        num(&opt["max_evaluations"], 1., 10000.)? <= 48.
            && num(&opt["max_seconds"], 0.1, 86400.)? <= 1200.
            && num(&opt["max_memory_mb"], 16., 32768.)? <= 512.,
        "Distant-focus demonstration exceeds48design/1200s/512MiB allowance",
    )?;
    let lenses = list(&scene["lenses"], 1, 1)?;
    let lens = &lenses[0];
    require(
        lens["family"] == "dielectric_thickness"
            && lens["shape"] == "rectangle"
            && physics_equal(&lens["transform"]["rotation_deg"], &json!([0, 0, 0])),
        "Distant focus requires axis-aligned rectangular dielectric lens",
    )?;
    list(&scene["beams"], 1, 1)?;
    require(
        scene["solver"]["fidelity"] == "analytical",
        "Distant-focus analytical fidelity required",
    )?;
    require(
        !matches!(v["operation"].as_str(), Some("observe" | "array_control"))
            || !scene["initial_candidate"].is_null(),
        "Observe/control requires retained physical candidate",
    )
}
