//! Operator contexts from scene requests through the Rust scene route
//! (`copper_edit_operator.context_from_case` / `context_from_evaluator` and
//! the shared preparation of `pec_toggle_bank.operator_context`).
//!
//! Python compiles a case with `compile_scene`, `cpml_profiles`,
//! `compile_mode` and the production surface/observer builders. Here the same
//! request is planned by [`ScenePlan`] and prepared once in FP64
//! ([`ScenePlan::prepare_forward_f64`]): its physical mesh, FP64 port weights,
//! CPML profiles, `ca/cb`, compiled distributed port and observer support are
//! exactly what the Rust FP64 Direct executor runs. The port mode is
//! [`crate::port_models::mode::compile_mode`] on those arrays and the closed
//! power monitor is [`RadiationMonitors::from_case`] with the modal tail, as
//! Python's `_prepare_surface` builds it. No propagation runs.
//!
//! A "case" here is the request the Rust route consumes: an object with
//! `scene`, `settings` and optional `candidate`. The compiled-case keys Python
//! reads are honoured when present (`finite_conductor`, `power_outputs`,
//! `qualification_surface_flux`, `auxiliary_fixture`, and `resource.dt_seconds`,
//! which must equal the planned clock).
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::EditError;
use super::operator::{
    CompiledMesh, CopperSurface, DistributedPort, FREQUENCY_HZ, FieldObserverPlan, OperatorContext,
    PortMode, SurfaceMonitorPlan, material_law_record,
};
use crate::near_to_far::{MonitorTail, RadiationMonitors};
use crate::port_models::PortMesh;
use crate::scene::ScenePlan;
use crate::scene::float64::PreparedScene64;

/// Implementation tag of the Rust physical field observer plan.
pub const OBSERVER_IMPLEMENTATION: &str =
    "metaclaw-harp scene route PhysicalObserver (harp_v1 native direct field observer)";

fn family(message: impl Into<String>) -> EditError {
    EditError::family(message)
}

/// The settings a request is planned with: `observer_request` replaces any
/// declared field observer (none when absent, as Python builds the plan only on request).
fn planned_settings(case: &Value, observer_request: Option<&Value>) -> Value {
    let mut settings = case["settings"].clone();
    if let Some(object) = settings.as_object_mut() {
        match observer_request {
            Some(request) => {
                object.insert("field_observer".into(), request.clone());
            }
            None => {
                object.remove("field_observer");
            }
        }
    }
    settings
}

/// Plan one request through the Rust scene route.
pub fn plan_case(
    case: &Value,
    observer_request: Option<&Value>,
    allow_unaligned_materials: bool,
) -> Result<ScenePlan, String> {
    let settings = planned_settings(case, observer_request);
    let candidate = case.get("candidate").filter(|c| !c.is_null());
    if allow_unaligned_materials {
        ScenePlan::from_request_unaligned(&case["scene"], candidate, &settings)
    } else {
        ScenePlan::from_request(&case["scene"], candidate, &settings)
    }
}

/// `case[key]` or `case['settings'][key]` (compile_case copies these keys).
fn case_flag<'a>(case: &'a Value, key: &str) -> Option<&'a Value> {
    case.get(key)
        .filter(|v| !v.is_null())
        .or_else(|| case["settings"].get(key).filter(|v| !v.is_null()))
}

fn truthy(value: Option<&Value>) -> bool {
    value.is_some_and(crate::metamaterial::py_truthy)
}

/// The compiled-mesh view of one FP64 preparation (port edges and FP64 g).
pub fn compiled_mesh(prepared: &PreparedScene64) -> CompiledMesh {
    let mut mesh =
        CompiledMesh::from_physical(&prepared.mesh, prepared.indices.clone(), prepared.g.clone());
    mesh.dispersive = prepared.dispersive.clone();
    mesh
}

/// `port_mode.compile_mode` on the prepared FP64 arrays (None for the legacy and distributed ports).
pub fn port_mode(
    scene: &Value,
    prepared: &PreparedScene64,
    skin_indices: &[usize],
) -> Result<Option<PortMode>, String> {
    let mode = crate::port_models::mode::compile_mode::<f64>(
        &scene["ports"][0],
        &PortMesh::from_physical(&prepared.mesh, &prepared.indices),
        &prepared.cb,
        &prepared.g,
        &prepared.ca,
        prepared.dt,
        skin_indices,
        &[],
    )
    .map_err(|e| format!("{e:?}"))?;
    Ok(mode.map(|m| PortMode {
        u: m.u,
        zero_indices: m.zero_indices,
    }))
}

/// The compiled distributed_edges plan in the operator's array form.
pub fn distributed_port(prepared: &PreparedScene64) -> Option<DistributedPort> {
    prepared.distributed.as_ref().map(|d| DistributedPort {
        port_edge_rate: d.rate.clone(),
        port_edge_drive: d.drive.clone(),
        port_edge_voltage: d.voltage.clone(),
        port_loop_indices: d.loop_indices.clone(),
        port_loop_weights: d.loop_weights.clone(),
    })
}

/// The closed-box power monitor of `Evaluator._prepare_surface` on the prepared mesh.
pub fn surface_plan(
    case: &Value,
    prepared: &PreparedScene64,
    mode: Option<&PortMode>,
    skin_indices: &[usize],
) -> Result<SurfaceMonitorPlan, String> {
    let request = json!({"scene": case["scene"], "settings": case["settings"],
        "radiation_flux_box_m": case.get("radiation_flux_box_m").cloned().unwrap_or(Value::Null),
        "radiation_flux_boxes_m": case.get("radiation_flux_boxes_m").cloned().unwrap_or(Value::Null)});
    let request = match request {
        Value::Object(mut map) => {
            map.retain(|_, v| !v.is_null());
            Value::Object(map)
        }
        other => other,
    };
    let (port, zero): (&[usize], &[usize]) = match mode {
        Some(m) => (&prepared.indices, &m.zero_indices),
        None => (&[], &[]),
    };
    let monitors = RadiationMonitors::from_case(
        &prepared.mesh,
        &request,
        MonitorTail {
            skin: skin_indices,
            mode: port,
            zero,
        },
        1,
    )
    .map_err(|e| e.to_string())?;
    let primary = monitors.primary();
    Ok(SurfaceMonitorPlan {
        indices: monitors.indices.clone(),
        magnetic: monitors.magnetic.clone(),
        scales: monitors.scales.clone(),
        terms: primary
            .terms
            .iter()
            .map(|t| [t.e as f64, t.h0 as f64, t.h1 as f64, t.w0, t.w1, t.area])
            .collect(),
        loss_start: monitors.loss_start,
        bounds_m: primary
            .selection
            .bounds_m
            .iter()
            .flatten()
            .copied()
            .collect(),
        monitors: monitors.boxes.len(),
    })
}

/// The prepared observer support as the operator's field plan.
pub fn field_plan(prepared: &PreparedScene64, request: &Value) -> Option<FieldObserverPlan> {
    prepared.observer.as_ref().map(|o| FieldObserverPlan {
        scalar_count: o.magnetic.len(),
        offsets: o.offsets.clone(),
        indices: o.indices.clone(),
        coefficients: o.coefficients.clone(),
        magnetic: o.magnetic.clone(),
        request: request.clone(),
        implementation: OBSERVER_IMPLEMENTATION.into(),
    })
}

fn require_single_frequency(case: &Value, frequency: f64) -> Result<(), EditError> {
    if frequency != FREQUENCY_HZ {
        return Err(family("the copper edit family is frozen at exactly 60 GHz"));
    }
    let declared: Vec<f64> = case["scene"]["frequencies_hz"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default();
    if declared != [frequency] {
        return Err(family(format!(
            "scene frequencies {declared:?} must be exactly [{frequency}]"
        )));
    }
    Ok(())
}

/// The planned clock, checked against a compiled case's `resource.dt_seconds`.
pub fn checked_dt(case: &Value, plan: &ScenePlan) -> Result<f64, String> {
    let dt = plan.dt();
    if !(dt.is_finite() && dt > 0.) {
        return Err("finite positive dt required".into());
    }
    if let Some(declared) = case["resource"]["dt_seconds"].as_f64()
        && declared != dt
    {
        return Err(format!(
            "compiled case dt {declared:e} differs from the planned scene clock {dt:e}"
        ));
    }
    Ok(dt)
}

fn seconds(started: Instant) -> Value {
    json!(started.elapsed().as_secs_f64())
}

/// Lightweight operator-only context of one finite-copper request
/// (`context_from_case`): FP64 scene preparation and the native port lift.
///
/// Guards (60 GHz single frequency, no surface-admittance copper, the frozen
/// copper/PLA law, no compiled PEC) and their order follow Python.
/// `with_surface` defaults to the case's `power_outputs` or
/// `qualification_surface_flux`.
pub fn context_from_case(
    case: &Value,
    frequency: f64,
    observer_request: Option<&Value>,
    with_surface: Option<bool>,
    allow_unaligned_materials: bool,
) -> Result<OperatorContext, EditError> {
    let started = Instant::now();
    if !case.is_object() || case.get("scene").is_none() || case.get("settings").is_none() {
        return Err(family(
            "a scene request with scene and settings is required",
        ));
    }
    require_single_frequency(case, frequency)?;
    if case_flag(case, "finite_conductor").is_some() {
        return Err(family(
            "surface-admittance copper (finite_conductor) is not a volume edit family; the lightweight route does not build it",
        ));
    }
    let law = material_law_record(&case["scene"], frequency)?;
    let mut timings = Map::new();
    let plan = plan_case(case, observer_request, allow_unaligned_materials)
        .map_err(|e| family(format!("scene route rejected the case: {e}")))?;
    let prepared = plan
        .prepare_forward_f64(0)
        .map_err(|e| family(format!("scene preparation failed: {e}")))?;
    timings.insert("compile_scene_s".into(), seconds(started));
    if prepared.mesh.pec.iter().any(|&p| p != 0) {
        return Err(family(
            "compiled PEC electric constraints are present; the finite-copper family admits none",
        ));
    }
    let dt = checked_dt(case, &plan).map_err(family)?;
    let began = Instant::now();
    let portless = !case["auxiliary_fixture"].is_null();
    let mode = if portless {
        None
    } else {
        port_mode(&case["scene"], &prepared, &[]).map_err(family)?
    };
    timings.insert("coefficients_and_port_mode_s".into(), seconds(began));
    let with_surface = with_surface.unwrap_or_else(|| {
        truthy(case_flag(case, "power_outputs"))
            || truthy(case_flag(case, "qualification_surface_flux"))
    });
    let surface = if with_surface {
        let began = Instant::now();
        let plan = surface_plan(case, &prepared, mode.as_ref(), &[]).map_err(family)?;
        timings.insert("surface_quadrature_s".into(), seconds(began));
        Some(plan)
    } else {
        None
    };
    let field = match observer_request {
        Some(request) => Some(
            field_plan(&prepared, request)
                .ok_or_else(|| family("the field observer request produced no plan"))?,
        ),
        None => None,
    };
    if field.is_some() {
        // The observer support is built inside the scene preparation.
        timings.insert("field_observer_plan_s".into(), json!(0.));
    }
    timings.insert("context_total_s".into(), seconds(started));
    Ok(OperatorContext {
        case: case.clone(),
        mesh: compiled_mesh(&prepared),
        dt,
        frequency,
        profiles: prepared.profiles.clone(),
        g: prepared.g.clone(),
        port_mode: mode,
        copper_surface: None,
        distributed_port: None,
        cpml: plan.cpml_effective().clone(),
        source: "case_lightweight: Rust scene route (ScenePlan::prepare_forward_f64) + compile_mode; no propagation".into(),
        material_law: law,
        surface,
        field_plan: field,
        timings,
    })
}

/// Production integration seam (`context_from_evaluator`): the prepared CPU
/// FP64 Direct binding of one forward. Its coefficients, copper surface, power
/// monitor and observer plan are read, not rebuilt; the caller adds the
/// preparation cost it already paid to the bank preparation cost.
pub fn context_from_prepared(
    case: &Value,
    plan: &ScenePlan,
    prepared: &PreparedScene64,
    frequency: f64,
) -> Result<OperatorContext, EditError> {
    require_single_frequency(case, frequency)?;
    let portless = !case["auxiliary_fixture"].is_null();
    let law = if portless {
        json!({"auxiliary": true})
    } else {
        material_law_record(&case["scene"], frequency)?
    };
    if prepared.mesh.pec.iter().any(|&p| p != 0) {
        return Err(family(
            "evaluator carries PEC constraints; the finite-copper family admits none",
        ));
    }
    let skin: Vec<usize> = prepared
        .copper
        .as_ref()
        .map(|c| c.surface.indices.clone())
        .unwrap_or_default();
    let mode = if portless || prepared.distributed.is_some() {
        None
    } else {
        port_mode(&case["scene"], prepared, &skin).map_err(family)?
    };
    let copper_surface = prepared.copper.as_ref().map(|c| CopperSurface {
        indices: c.surface.indices.clone(),
        poles_per_s: c.surface.poles().to_vec(),
        skin_coupling: c.coefficients.coupling.clone(),
    });
    let surface = match &prepared.radiation {
        Some(_) => Some(surface_plan(case, prepared, mode.as_ref(), &skin).map_err(family)?),
        None => None,
    };
    let field = prepared.observer.as_ref().and_then(|_| {
        plan.field_request()
            .and_then(|request| field_plan(prepared, request))
    });
    let mut timings = Map::new();
    timings.insert(
        "evaluator_preparation_timings_s".into(),
        json!({"note": "the FP64 scene preparation was paid by the caller"}),
    );
    Ok(OperatorContext {
        case: case.clone(),
        mesh: compiled_mesh(prepared),
        dt: prepared.dt,
        frequency,
        profiles: prepared.profiles.clone(),
        g: prepared.g.clone(),
        port_mode: mode,
        copper_surface,
        distributed_port: distributed_port(prepared),
        cpml: plan.cpml_effective().clone(),
        source: "prepared_evaluator: coefficients, port mode, surface monitor and field plan read from a prepared Rust FP64 Direct forward".into(),
        material_law: law,
        surface,
        field_plan: field,
        timings,
    })
}
