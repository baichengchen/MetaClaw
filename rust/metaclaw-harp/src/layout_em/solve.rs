use super::*;
use crate::{observe::Complex64, two_port};
use serde_json::json;
use std::time::Instant;

/// Legacy /1 limits remain frozen. The /2 passivity amendment is versioned separately.
pub const LIMITS: &str = "layout-em-convergence/2: mesh ratio 0.5; complex-S mesh <=0.03, boundary <=0.02, time-window <=0.01; field-energy tail <=1e-5; reciprocity <=0.01; max singular value <=1.0000000001";
/// Board limits for `/2` and `/4` inputs. The owner accepted complex-S mesh
/// <=0.05 on 2026-11-14; every other board limit is the `/1` value.
pub const BOARD_LIMITS: &str = "layout-em-board-limits/2: mesh ratio 0.5; complex-S mesh <=0.05, boundary <=0.02, time-window <=0.01; field-energy tail <=1e-5; reciprocity <=0.01; incident condition <=1e8; max singular value <=1.001";
/// Board limits of 2026-11-12 (mesh <=0.03). New results are never judged by
/// this set; it names what earlier stored board records were judged by.
pub const BOARD_LIMITS_V1: &str = "layout-em-board-limits/1: mesh ratio 0.5; complex-S mesh <=0.03, boundary <=0.02, time-window <=0.01; field-energy tail <=1e-5; reciprocity <=0.01; incident condition <=1e8; max singular value <=1.001";
/// Complex-S mesh limit of `LIMITS` (`/1` inputs). Not shared with the board set.
const MESH_LIMIT: f64 = 0.03;
/// Complex-S mesh limit of `BOARD_LIMITS` (`/2` and `/4` inputs).
const BOARD_MESH_LIMIT: f64 = 0.05;
const WINDOW_LIMIT: f64 = 0.01;
const PASSIVITY_LIMIT: f64 = 1.0000000001;
const BOARD_PASSIVITY_LIMIT: f64 = 1.001;

/// The passivity limit a new result of this input schema is judged by.
pub(super) fn passivity_limit(input: &Value) -> Result<f64> {
    match input["schema"].as_str() {
        Some(INPUT_SCHEMA) => Ok(PASSIVITY_LIMIT),
        Some(BOARD_INPUT_SCHEMA | STACK_INPUT_SCHEMA) => Ok(BOARD_PASSIVITY_LIMIT),
        _ => Err("Unsupported layout input schema".into()),
    }
}

/// Apply the current schema-specific limits without changing any measurements.
fn apply_limits(dataset: &mut Value) -> Result<()> {
    let (limit_set, mesh_limit, passivity_limit) = match dataset["source_input"]["schema"].as_str()
    {
        Some(INPUT_SCHEMA) => (LIMITS, MESH_LIMIT, PASSIVITY_LIMIT),
        Some(BOARD_INPUT_SCHEMA | STACK_INPUT_SCHEMA) => {
            (BOARD_LIMITS, BOARD_MESH_LIMIT, BOARD_PASSIVITY_LIMIT)
        }
        _ => return Err("Unsupported stored layout input schema".into()),
    };
    let multiport = dataset["schema"] == "metahz.layout-em-dataset/3";
    if (dataset["schema"] != "metahz.layout-em-dataset/2" && !multiport)
        || dataset["convergence"]["schema"] != "metahz.layout-em-convergence/2"
        || dataset["s"].as_array().is_none_or(Vec::is_empty)
        || !dataset["passivity"].is_object()
    {
        return Err("Completed layout dataset required".into());
    }
    if multiport {
        validate_multiport_dataset(dataset)?;
    } else if dataset["source_input"]["ports"]
        .as_array()
        .is_some_and(|ports| ports.len() > 2)
    {
        return Err("More than two ports require layout dataset schema /3".into());
    }
    let gates = [
        ("mesh_max_complex_s_delta", "mesh_limit", mesh_limit),
        (
            "time_window_max_complex_s_delta",
            "time_window_limit",
            WINDOW_LIMIT,
        ),
        ("boundary_max_complex_s_delta", "boundary_limit", 0.02),
        ("field_energy_tail_ratio", "field_energy_tail_limit", 1e-5),
        ("reciprocity_max_complex_s_delta", "reciprocity_limit", 0.01),
        ("incident_condition_max", "incident_condition_limit", 1e8),
    ];
    // Read and validate every measurement before changing any verdict field.
    let mut converged = true;
    for (measurement, _, limit) in gates {
        converged &= number(&dataset["convergence"][measurement], 0., f64::MAX)? <= limit;
    }
    let passive =
        number(&dataset["passivity"]["max_singular_value"], 0., f64::MAX)? <= passivity_limit;
    for (_, name, limit) in gates {
        dataset["convergence"][name] = json!(limit);
    }
    dataset["limit_set"] = json!(limit_set);
    dataset["convergence"]["passed"] = json!(converged);
    dataset["passivity"]["limit"] = json!(passivity_limit);
    dataset["passivity"]["passed"] = json!(passive);
    let has_mode = dataset["source_input"]["ports"]
        .as_array()
        .is_some_and(|ports| ports.iter().any(|p| p.get("line_mode").is_some()));
    dataset["circuit_export_ready"] = json!(converged && passive && !has_mode);
    if multiport {
        let reciprocity = number(
            &dataset["convergence"]["reciprocity_max_complex_s_delta"],
            0.,
            f64::MAX,
        )?;
        dataset["reciprocity"] =
            json!({"max_complex_s_delta":reciprocity,"limit":0.01,"passed":reciprocity <= 0.01});
    }
    Ok(())
}

/// Re-evaluate a completed worker result using stored measurements only.
/// Source input, S matrices, native records and physical qualification are retained.
pub fn reevaluate_result(result: &Value) -> Result<Value> {
    if result["schema"] != "metaclaw.layout-em-result/1" || result["status"] != "completed" {
        return Err("Completed layout worker result required".into());
    }
    if result["dataset"]["discretization"] == "base_only" {
        return Err("Base-only mesh results have no convergence verdict to reevaluate.".into());
    }
    let mut updated = result.clone();
    apply_limits(&mut updated["dataset"])?;
    Ok(updated)
}

fn validate_multiport_dataset(dataset: &Value) -> Result<()> {
    if !is_board_schema(&dataset["source_input"]) {
        return Err("N-port dataset requires a board input schema".into());
    }
    let names = dataset["port_names"]
        .as_array()
        .filter(|v| v.len() > 2)
        .ok_or("N-port dataset requires more than two named ports")?;
    let n = names.len();
    let refs = dataset["reference_ohms"]
        .as_array()
        .filter(|v| v.len() == n)
        .ok_or("N-port reference impedance count mismatch")?;
    let layers = dataset["reference_layer_ids"]
        .as_array()
        .filter(|v| v.len() == n)
        .ok_or("N-port reference conductor count mismatch")?;
    if dataset["source_input"]["ports"].as_array().map(Vec::len) != Some(n) {
        return Err("N-port source port count mismatch".into());
    }
    for (i, ((name, reference), layer)) in names.iter().zip(refs).zip(layers).enumerate() {
        let source_port = &dataset["source_input"]["ports"][i];
        let source_reference = match source_port.get("reference_ohms") {
            None => 50.,
            Some(value) => value.as_f64().ok_or("Invalid source reference impedance")?,
        };
        let source_layer = if dataset["source_input"]["schema"] == STACK_INPUT_SCHEMA {
            source_port["reference_layer_id"].as_str()
        } else {
            Some("ground")
        };
        if name != &json!(format!("P{}", i + 1))
            || name != &source_port["id"]
            || reference.as_f64() != Some(source_reference)
            || layer.as_str() != source_layer
            || reference.as_f64().is_none_or(|r| !r.is_finite() || r <= 0.)
            || layer.as_str().is_none_or(str::is_empty)
        {
            return Err("Invalid N-port name, reference impedance or reference conductor".into());
        }
    }
    let matrices = dataset["s"]
        .as_array()
        .ok_or("N-port scattering array required")?;
    if dataset["frequencies_hz"].as_array().map(Vec::len) != Some(matrices.len()) {
        return Err("N-port scattering frequency count mismatch".into());
    }
    for matrix in matrices {
        let rows = matrix
            .as_array()
            .filter(|v| v.len() == n)
            .ok_or("N-port scattering row count mismatch")?;
        for row in rows {
            let entries = row
                .as_array()
                .filter(|v| v.len() == n)
                .ok_or("N-port scattering column count mismatch")?;
            if entries.iter().any(|z| {
                ["re", "im"]
                    .into_iter()
                    .any(|k| z[k].as_f64().is_none_or(|v| !v.is_finite()))
            }) {
                return Err("N-port scattering entries must be finite complex values".into());
            }
        }
    }
    Ok(())
}

pub(super) fn difference(a: &[Vec<Vec<Complex64>>], b: &[Vec<Vec<Complex64>>]) -> f64 {
    if a.len() != b.len()
        || a.iter()
            .zip(b)
            .any(|(a, b)| a.len() != b.len() || a.iter().zip(b).any(|(a, b)| a.len() != b.len()))
    {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| a.iter().zip(b))
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0., f64::max)
}
fn matrix_json(s: &[Vec<Vec<Complex64>>]) -> Value {
    json!(
        s.iter()
            .map(|m| m
                .iter()
                .map(|r| r
                    .iter()
                    .map(|z| json!({"re":z.re,"im":z.im}))
                    .collect::<Vec<_>>())
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    )
}
pub(super) fn window_delta(run: &two_port::TwoPortRun) -> Result<f64> {
    let n = run.reference_ohms.len();
    let mut voltage = vec![vec![vec![Complex64::default(); n]; n]; run.frequencies.len()];
    let mut source = voltage.clone();
    for excitation in &run.excitations {
        let count = excitation.history.len() * 3 / 4;
        let (v, i) = two_port::spectra_n(
            &excitation.history[..count],
            excitation.driven,
            &run.frequencies,
            run.dt,
            run.reference_ohms[excitation.driven],
        );
        for f in 0..v.len() {
            for p in 0..n {
                voltage[f][p][excitation.driven] = v[f][p];
            }
            source[f][excitation.driven][excitation.driven] = i[f];
        }
    }
    let shorter = two_port::extract_scattering_n(&voltage, &source, &run.reference_ohms, 1e12)
        .map_err(|e| format!("Window extraction: {e:?}"))?;
    Ok(difference(
        &run.scattering
            .as_ref()
            .ok_or("Missing native scattering matrix")?
            .s,
        &shorter.s,
    ))
}

/// Run three independent mesh levels, each with all port excitations. Lossy
/// dielectrics use one constant conductivity per target frequency and retain
/// only that target; this does not claim a causal broadband tangent model.
pub fn run(
    input: &Value,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(&str, f64),
) -> Result<Value> {
    if input.get("field_capture").is_some() {
        return Err(
            "Field capture requires Compiled::run_with_capture and a file-output owner".into(),
        );
    }
    run_scattering(input, cancel, progress, Instant::now())
}

fn run_scattering(
    input: &Value,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(&str, f64),
    start: Instant,
) -> Result<Value> {
    let base_only = base_mesh_only(input)?;
    // Admitted before any propagation; `None` for a request without the block.
    let deembed_plan = super::deembed_request::plan(input)?;
    let level_count = if base_only { 1 } else { 3 };
    let frequencies: Vec<f64> = input["frequencies_hz"]
        .as_array()
        .filter(|values| !values.is_empty() && values.len() <= 41)
        .ok_or("One to 41 frequencies required")?
        .iter()
        .map(|v| number(v, 1e6, 100e9))
        .collect::<Result<_>>()?;
    if p1_column_only(input)? {
        return run_p1_column(input, &frequencies, cancel, progress, start);
    }
    let single = has_loss(input);
    let groups: Vec<Vec<f64>> = if single {
        frequencies.iter().map(|f| vec![*f]).collect()
    } else {
        vec![frequencies.clone()]
    };
    let max_wall = number(
        &input["settings"]["max_wall_s"],
        1.,
        if is_board_schema(input) {
            604800.
        } else {
            3600.
        },
    )?;
    let mut prepared = Vec::new();
    let mut cylinders = None;
    for group in &groups {
        let coarse = geometry::compile_reusing_cylinders(input, 1., group, cylinders.as_ref())?;
        if cylinders.is_none() {
            cylinders = coarse.native["cases"][0]["scene"]["conductor_edges"]
                .get("exclude_cylinders_m").cloned();
        }
        if base_only {
            two_port::admit(&coarse.native).map_err(|e| e.to_string())?;
            prepared.push(vec![coarse]);
            continue;
        }
        let fine = geometry::compile_reusing_cylinders(input, 0.5, group, cylinders.as_ref())?;
        let mut outer = input.clone();
        outer["settings"]["air_padding_mm"] =
            json!(number(&input["settings"]["air_padding_mm"], 0.5, 60.)? * 1.5);
        outer["settings"]["pml_cells"] =
            json!(integer(&input["settings"]["pml_cells"], 4, 14)? + 2);
        let boundary = geometry::compile_reusing_cylinders(&outer, 0.5, group, cylinders.as_ref())?;
        for value in [&coarse, &fine, &boundary] {
            two_port::admit(&value.native).map_err(|e| e.to_string())?;
        }
        prepared.push(vec![coarse, fine, boundary]);
    }
    // Keep the caller hooks on this coordinator thread. /1 keeps its original
    // sequential two-port execution; /2 and /4 queue individual port excitations.
    if cancel() {
        return Err("Layout EM cancelled before native propagation".into());
    }
    let parallel = if is_board_schema(input) {
        Some(super::parallel::run(
            &prepared, start, max_wall, cancel, progress,
        )?)
    } else {
        None
    };
    let (mut parallel_levels, parallel_report) = match parallel {
        Some(value) => (Some(value.levels.into_iter()), value.report),
        None => (None, Value::Null),
    };
    let cases = prepared[0][0].native["cases"]
        .as_array()
        .ok_or("Missing native port cases")?;
    let port_names: Vec<Value> = cases
        .iter()
        .map(|case| case["scene"]["ports"][0]["id"].clone())
        .collect();
    let reference_ohms: Vec<f64> = cases
        .iter()
        .map(|case| {
            case["scene"]["ports"][0]["reference_ohm"]
                .as_f64()
                .ok_or("Missing native port reference impedance".to_string())
        })
        .collect::<Result<_>>()?;
    let n = cases.len();
    let mut results = Vec::new();
    let mut lumped_results = Vec::new();
    let mut port_basis_levels = Vec::new();
    let has_modes = prepared[0][0].native.get("line_mode_probes").is_some();
    let mut meshes = Vec::new();
    let mut native_records = Vec::new();
    let mut threads_used = Vec::new();
    let mut mesh_delta: f64 = 0.;
    let mut boundary_delta: f64 = 0.;
    let mut time_delta: f64 = 0.;
    let mut passivity: f64 = 0.;
    let mut decay: f64 = 0.;
    let mut reciprocity: f64 = 0.;
    let mut condition: f64 = 0.;
    for (group_index, prepared_group) in prepared.iter_mut().enumerate() {
        let mut levels = Vec::new();
        let mut measured_levels = Vec::new();
        for (level, compiled) in prepared_group.iter_mut().enumerate() {
            if cancel() {
                return Err("Layout EM cancelled before native propagation".into());
            }
            let remaining = max_wall - start.elapsed().as_secs_f64();
            if remaining <= 0. {
                return Err("Layout EM wall deadline exceeded".into());
            }
            let (native, native_window_delta) = if let Some(levels) = &mut parallel_levels {
                levels.next().ok_or("Missing parallel mesh result")?
            } else {
                compiled.native["settings"]["max_wall_s"] = json!(remaining);
                let base = (group_index * level_count + level) as f64
                    / (groups.len() * level_count) as f64;
                let span = 1. / (groups.len() * level_count) as f64;
                let mut update = |phase: &str, f: f64| progress(phase, base + span * f);
                let native = two_port::run(
                    &compiled.native,
                    two_port::Control {
                        progress: Some(&mut update),
                        cancel: Some(cancel),
                    },
                )
                .map_err(|e| e.to_string())?;
                let delta = window_delta(&native)?;
                (native, delta)
            };
            let (measured, measured_conditions, measured_time) = if has_modes {
                let (mixed, condition, basis) =
                    super::mode::extract(&compiled.native, &native, 1.)?;
                let (short, _, _) = super::mode::extract(&compiled.native, &native, 0.75)?;
                let delta = difference(&mixed, &short);
                port_basis_levels.push(json!({"frequency_group_index":group_index,"discretization":(["base","half_step","boundary"][level]),"frequencies_hz":native.frequencies,"port_basis":basis}));
                (mixed, condition, delta)
            } else {
                let value = native
                    .scattering
                    .as_ref()
                    .ok_or("Native scattering absent")?;
                (
                    value.s.clone(),
                    value.incident_condition.clone(),
                    native_window_delta,
                )
            };
            time_delta = time_delta.max(measured_time);
            let (measured_reciprocity, measured_passivity) =
                two_port::TwoPortRun::scattering_statistics(&measured);
            passivity = passivity.max(measured_passivity);
            reciprocity = reciprocity.max(measured_reciprocity);
            condition = condition.max(measured_conditions.iter().copied().fold(0., f64::max));
            measured_levels.push(measured);
            for excitation in &native.excitations {
                let peak = excitation.peak_sampled_field_energy_j;
                if peak <= 0. || !peak.is_finite() {
                    return Err("Native field-energy peak is absent".into());
                }
                decay =
                    decay.max((excitation.electric_energy_j + excitation.magnetic_energy_j) / peak);
            }
            meshes.push(compiled.mesh.clone());
            threads_used.push(json!({"frequency_group_index":group_index,
                "discretization":(["base","half_step","boundary"][level]),
                "cpu_threads_used":native.threads_used}));
            // Full native summaries, including actual clock and source admission;
            // terminal histories remain within the worker, not inflated HTTP JSON.
            native_records.push(native.to_json());
            levels.push(native);
        }
        if base_only {
            results.extend(
                levels[0].scattering.as_ref().ok_or("Coarse scattering missing")?
                    .s.iter().cloned(),
            );
        } else {
            mesh_delta = mesh_delta.max(difference(&measured_levels[0], &measured_levels[1]));
            boundary_delta = boundary_delta.max(difference(&measured_levels[1], &measured_levels[2]));
            results.extend(measured_levels[2].iter().cloned());
        }
        if has_modes && !base_only {
            lumped_results.extend(
                levels[2]
                    .scattering
                    .as_ref()
                    .ok_or("Lumped diagnostic scattering missing")?
                    .s
                    .iter()
                    .cloned(),
            );
        }
    }
    let mut limitations = if input["schema"] == STACK_INPUT_SCHEMA {
        [
            "Orthogonal PEC zero-thickness copper sheets on an explicit multilayer isotropic dielectric stack; square equal-area PEC barrels, no plating or drill detail.",
            "Two 50-ohm uniform current-profile lumped ports between named copper layers; feed and port discontinuity included, no modal calibration or de-embedding.",
            "Mesh and observation-window checks do not establish physical validation against measurement or ADS Momentum.",
            "A nonzero loss tangent is represented by a separate constant-conductivity solve at each requested frequency, using each layer's own tangent; no broadband causal material model.",
        ]
    } else if input["schema"] == BOARD_INPUT_SCHEMA {
        [
            "Orthogonal PEC artwork with explicit signal and ground outlines and holes, over one rectangular isotropic dielectric; square PEC vias connect the two layers.",
            "Two 50-ohm uniform current-profile edge-gap or pad ports referenced to ground-layer artwork; no modal calibration or de-embedding.",
            "Mesh and observation-window checks do not establish physical validation against measurement or ADS Momentum.",
            "A nonzero loss tangent is represented by a separate constant-conductivity solve at each requested frequency; no broadband causal material model.",
        ]
    } else {
        [
            "Planar PEC sheets over one isotropic dielectric and an explicit finite ground plane.",
            "Two 50-ohm uniform current-profile gap ports; no modal calibration or de-embedding.",
            "Mesh and observation-window checks do not establish physical validation against measurement or ADS Momentum.",
            "A nonzero loss tangent is represented by a separate constant-conductivity solve at each requested frequency; no broadband causal material model.",
        ]
    };
    if n > 2 || reference_ohms.iter().any(|r| *r != 50.) {
        limitations[1] = if input["schema"] == STACK_INPUT_SCHEMA {
            "Uniform current-profile lumped ports between named copper layers, each terminated in its own real reference impedance; feed and port discontinuity included, no modal calibration or de-embedding."
        } else {
            "Uniform current-profile edge-gap or pad ports referenced to ground-layer artwork, each terminated in its own real reference impedance; no modal calibration or de-embedding."
        };
    }
    let mut dataset = json!({"schema":if n > 2 {"metahz.layout-em-dataset/3"} else {"metahz.layout-em-dataset/2"},"engine":"harp_fdtd","compiler":COMPILER,"source_input":input,
        "frequencies_hz":frequencies,"reference_ohms":reference_ohms,"wave_convention":"power-rms:+jwt","s":matrix_json(&results),
        "convergence":{"schema":"metahz.layout-em-convergence/2","mesh_max_complex_s_delta":mesh_delta,"time_window_max_complex_s_delta":time_delta,"refinement_factor":0.5,"window_fraction":0.75,"boundary_max_complex_s_delta":boundary_delta,"field_energy_tail_ratio":decay,"reciprocity_max_complex_s_delta":reciprocity,"incident_condition_max":condition},
        "passivity":{"max_singular_value":passivity},
        "physical_qualified":false,"mesh_levels":meshes,"native_records":native_records,"elapsed_seconds":start.elapsed().as_secs_f64(),
        "limitations":limitations});
    if n > 2 {
        dataset["port_names"] = json!(port_names);
        dataset["reference_layer_ids"] = json!(
            input["ports"]
                .as_array()
                .ok_or("Missing source ports")?
                .iter()
                .map(|port| {
                    if input["schema"] == STACK_INPUT_SCHEMA {
                        port["reference_layer_id"].clone()
                    } else {
                        json!("ground")
                    }
                })
                .collect::<Vec<_>>()
        );
    }
    if has_modes {
        let mut basis = Vec::new();
        for port in 0..n {
            let boundaries: Vec<_> = port_basis_levels
                .iter()
                .filter(|r| r["discretization"] == "boundary")
                .collect();
            let mut value = boundaries[0]["port_basis"][port].clone();
            if value["kind"] == "line_mode" {
                for key in [
                    "gamma_per_m",
                    "zc_ohm",
                    "gamma_residual",
                    "impedance_residual",
                    "voltage_condition",
                    "wave_condition",
                    "telegraph_residual",
                    "extraction_method",
                ] {
                    value[key] = json!(
                        boundaries
                            .iter()
                            .flat_map(|r| r["port_basis"][port][key]
                                .as_array()
                                .unwrap()
                                .iter()
                                .cloned())
                            .collect::<Vec<_>>()
                    );
                }
                value["mesh_levels"]=json!(port_basis_levels.iter().map(|r|json!({"frequency_group_index":r["frequency_group_index"],"discretization":r["discretization"],"frequencies_hz":r["frequencies_hz"],"values":r["port_basis"][port]})).collect::<Vec<_>>());
            }
            basis.push(value);
        }
        dataset["port_basis"] = json!(basis);
        dataset["plain_lumped_s"] = matrix_json(&lumped_results);
        dataset["wave_convention"] = json!("mixed-voltage-rms:+jwt");
        dataset["limitations"][1] = json!(
            "Observed single quasi-TEM line modes at declared interior planes with unchanged lumped launches and terminations; no multi-mode or matched modal injection; complex mode references prohibit circuit export."
        );
    }
    if base_only {
        dataset.as_object_mut().unwrap().remove("convergence");
        dataset["discretization"] = json!("base_only");
        dataset["field_energy_tail_ratio"] = json!(decay);
        dataset["circuit_export_ready"] = json!(false);
        dataset["limitations"][2] = json!("One base mesh was solved without a convergence assessment.");
        if prepared[0][0].mesh.get("via_models").is_some() {
            dataset["limitations"][0] = json!(
                "Orthogonal PEC artwork on an explicit multilayer dielectric stack; opt-in round barrels use a calibrated opaque PEC approximation."
            );
        }
    } else {
        apply_limits(&mut dataset)?;
    }
    if let Some(plan) = &deembed_plan {
        // `s` stays at the gap ports; the block holds the reference-plane result or its refusal.
        dataset[super::deembed_request::KEY] = plan.apply(&frequencies, &results);
        dataset["limitations"]
            .as_array_mut()
            .ok_or("Missing limitations")?
            .push(json!(super::deembed_request::LIMITATION));
    }
    if let Some((compiler, limitation)) = super::stack::edge_result_metadata(&prepared[0][0].mesh) {
        dataset["compiler"] = json!(compiler);
        dataset["limitations"].as_array_mut().unwrap()
            .push(json!(limitation));
    }
    if prepared[0][0].mesh.get("port_representation").is_some() {
        dataset["compiler"] = json!(super::stack::PORT_COMPILER);
        dataset["limitations"].as_array_mut().unwrap().push(json!(super::stack::PORT_LIMITATION));
    }
    if is_board_schema(input) {
        let mut resources = prepared[0][0].mesh["resource_resolution"].clone();
        resources["executor_threads_used"] = json!(threads_used);
        resources
            .as_object_mut()
            .ok_or("Missing resource report")?
            .extend(
                parallel_report
                    .as_object()
                    .ok_or("Missing parallel report")?
                    .clone(),
            );
        dataset["resources"] = resources;
    }
    if cancel() {
        return Err("Layout EM cancelled during result assembly".into());
    }
    if start.elapsed().as_secs_f64() >= max_wall {
        return Err("Layout EM wall deadline exceeded".into());
    }
    Ok(dataset)
}

fn run_p1_column(
    input: &Value,
    frequencies: &[f64],
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(&str, f64),
    start: Instant,
) -> Result<Value> {
    let mut compiled = compile(input, 1., frequencies)?;
    let wall = number(&input["settings"]["max_wall_s"], 1., 604800.)?;
    let remaining = wall - start.elapsed().as_secs_f64();
    if remaining <= 0. {
        return Err("Layout EM wall deadline exceeded".into());
    }
    compiled.native["settings"]["max_wall_s"] = json!(remaining);
    let native = two_port::run(&compiled.native, two_port::Control {
        cancel: Some(cancel), progress: Some(progress),
    }).map_err(|error| error.to_string())?;
    let excitation = &native.excitations[0];
    let peak = excitation.peak_sampled_field_energy_j;
    if peak <= 0. || !peak.is_finite() {
        return Err("Native field-energy peak is absent".into());
    }
    let tail = (excitation.electric_energy_j + excitation.magnetic_energy_j) / peak;
    let native_record = native.to_json();
    let s = native_record.get("S_column").ok_or("Native P1 column missing")?;
    let elapsed = start.elapsed().as_secs_f64();
    if cancel() || elapsed >= wall {
        return Err("Layout EM stopped before result finalization.".into());
    }
    let mut column = json!({
        "schema":"metahz.layout-em-column/1","engine":"harp_fdtd","compiler":COMPILER,
        "source_input":input,"frequencies_hz":frequencies,"reference_ohms":[50,50],
        "wave_convention":"power-rms:+jwt","driven_port":"P1","observed_ports":["P1","P2"],
        "s_column":s,"discretization":"base_only","mesh_levels":[compiled.mesh],
        "native_records":[native_record],"elapsed_seconds":elapsed,"field_energy_tail_ratio":tail,
        "physical_qualified":false,"circuit_export_ready":false
    });
    if let Some((compiler, limitation)) = super::stack::edge_result_metadata(&column["mesh_levels"][0]) {
        column["compiler"] = json!(compiler);
        column["limitations"] = json!([limitation]);
    }
    if column["mesh_levels"][0].get("port_representation").is_some() {
        column["compiler"] = json!(super::stack::PORT_COMPILER);
        if let Some(limitations) = column["limitations"].as_array_mut() {
            limitations.push(json!(super::stack::PORT_LIMITATION));
        } else {
            column["limitations"] = json!([super::stack::PORT_LIMITATION]);
        }
    }
    Ok(column)
}

impl Compiled {
    /// File-output route: admit a separate CW capture before any propagation,
    /// run the unchanged scattering experiment, then run one captured field.
    /// The caller must write the returned capture beside its result using
    /// `CaptureOutput::write`; no frame values are serialized in the dataset.
    pub fn run_with_capture(
        input: &Value,
        cancel: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(&str, f64),
    ) -> Result<(Value, Option<two_port::capture::CaptureOutput>)> {
        let Some(request) = input.get("field_capture") else {
            return run(input, cancel, progress).map(|dataset| (dataset, None));
        };
        base_mesh_only(input)?;
        if !is_board_schema(input) {
            return Err("Field capture requires metahz.layout-em-input/2".into());
        }
        let started = Instant::now();
        let max_wall = number(&input["settings"]["max_wall_s"], 1., 604800.)?;
        let height = if input["schema"] == STACK_INPUT_SCHEMA {
            // Full stack validation follows in compile before native preflight.
            input["stackup"]
                .as_array()
                .ok_or("Stackup array required")?
                .iter()
                .filter(|layer| layer["kind"] == "dielectric")
                .map(|layer| number(&layer["thickness_mm"], 0.05, 20.))
                .collect::<Result<Vec<_>>>()?
                .iter()
                .sum()
        } else {
            number(&input["substrate"]["thickness_mm"], 0.05, 20.)?
        };
        let spec = two_port::capture::CaptureSpec::from_json(request, height / 2.)
            .map_err(|error| error.to_string())?;
        let declared: Vec<f64> = input["frequencies_hz"]
            .as_array()
            .ok_or("One to 41 frequencies required")?
            .iter()
            .map(|value| number(value, 1e6, 100e9))
            .collect::<Result<_>>()?;
        let lossy = if input["schema"] == STACK_INPUT_SCHEMA {
            has_loss(input)
        } else {
            number(&input["substrate"]["loss_tangent"], 0., 0.2)? > 0.
        };
        if lossy && !declared.contains(&spec.frequency_hz) {
            return Err("Lossy field capture frequency must be in frequencies_hz so its harmonic conductivity uses the authored mesh".into());
        }
        let native_frequencies = if lossy {
            vec![spec.frequency_hz]
        } else {
            declared
        };
        let mut capture_input = input.clone();
        let factor = match spec.mesh_level.as_str() {
            "base" => 1.,
            "half_step" => 0.5,
            "boundary" => {
                capture_input["settings"]["air_padding_mm"] =
                    json!(number(&input["settings"]["air_padding_mm"], 0.5, 60.)? * 1.5);
                capture_input["settings"]["pml_cells"] =
                    json!(integer(&input["settings"]["pml_cells"], 4, 14)? + 2);
                0.5
            }
            _ => return Err("Unknown capture mesh level".into()),
        };
        let mut compiled = compile(&capture_input, factor, &native_frequencies)?;
        let plan = two_port::capture::preflight(&compiled.native, &spec)
            .map_err(|error| error.to_string())?;
        if cancel() {
            return Err("Layout EM cancelled before native propagation".into());
        }
        // The source and the three meshes pass through their original path.
        // The optional block never enters a native S-parameter request.
        let mut scattering_input = input.clone();
        scattering_input
            .as_object_mut()
            .unwrap()
            .remove("field_capture");
        let mut scattering_progress = |phase: &str, fraction: f64| progress(phase, fraction * 0.9);
        let mut dataset =
            run_scattering(&scattering_input, cancel, &mut scattering_progress, started)?;
        dataset["source_input"] = input.clone();
        let remaining = max_wall - started.elapsed().as_secs_f64();
        if remaining <= 0. {
            return Err("Layout EM wall deadline exceeded before capture".into());
        }
        compiled.native["settings"]["max_wall_s"] = json!(remaining);
        let mut capture_progress =
            |phase: &str, fraction: f64| progress(phase, 0.9 + fraction * 0.1);
        let capture = two_port::capture::run_capture(
            &compiled.native,
            &plan,
            two_port::Control {
                progress: Some(&mut capture_progress),
                cancel: Some(cancel),
            },
        )
        .map_err(|error| error.to_string())?;
        if cancel() {
            return Err("Layout EM cancelled during capture result assembly".into());
        }
        if started.elapsed().as_secs_f64() >= max_wall {
            return Err("Layout EM wall deadline exceeded".into());
        }
        dataset["elapsed_seconds"] = json!(started.elapsed().as_secs_f64());
        Ok((dataset, Some(capture)))
    }
}

#[cfg(test)]
mod limit_tests {
    use super::*;

    fn stated_mesh(limit_set: &str) -> f64 {
        let rest = limit_set.split("complex-S mesh <=").nth(1).unwrap();
        rest.split(',').next().unwrap().parse().unwrap()
    }

    #[test]
    fn mesh_constants_match_their_stated_limit_sets() {
        assert_eq!(MESH_LIMIT, 0.03);
        assert_eq!(stated_mesh(LIMITS), MESH_LIMIT);
        assert_eq!(BOARD_MESH_LIMIT, 0.05);
        assert_eq!(stated_mesh(BOARD_LIMITS), BOARD_MESH_LIMIT);
        assert_eq!(stated_mesh(BOARD_LIMITS_V1), 0.03);
        assert!(BOARD_LIMITS.starts_with("layout-em-board-limits/2:"));
        assert!(BOARD_LIMITS.ends_with(&format!("<={BOARD_PASSIVITY_LIMIT}")));
        assert!(LIMITS.ends_with(&format!("<={PASSIVITY_LIMIT}")));
    }

    #[test]
    fn apply_limits_selects_mesh_limit_by_input_schema() {
        for (schema, limit_set, mesh_limit) in [
            (INPUT_SCHEMA, LIMITS, 0.03),
            (BOARD_INPUT_SCHEMA, BOARD_LIMITS, 0.05),
            (STACK_INPUT_SCHEMA, BOARD_LIMITS, 0.05),
        ] {
            let mut dataset = json!({"schema":"metahz.layout-em-dataset/2",
                "source_input":{"schema":schema},"s":[[[{"re":0.,"im":0.}]]],
                "convergence":{"schema":"metahz.layout-em-convergence/2",
                    "mesh_max_complex_s_delta":0.0445,"time_window_max_complex_s_delta":0.,
                    "boundary_max_complex_s_delta":0.,"field_energy_tail_ratio":0.,
                    "reciprocity_max_complex_s_delta":0.,"incident_condition_max":1.},
                "passivity":{"max_singular_value":1.}});
            apply_limits(&mut dataset).unwrap();
            assert_eq!(dataset["limit_set"], limit_set);
            assert_eq!(dataset["convergence"]["mesh_limit"], mesh_limit);
            assert_eq!(dataset["convergence"]["passed"], mesh_limit == 0.05);
            assert_eq!(dataset["convergence"]["mesh_max_complex_s_delta"], 0.0445);
        }
    }
}
