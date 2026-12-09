//! Case clock and grid admission for external-comparator requests, ported from
//! the archived Python case compiler (`antenna_evaluation.contract.compile_case`,
//! `antenna_evaluation.frequency_sweep.forward_scene`, HARP-033 item 2c).
//!
//! The input scene must already satisfy the shared scene contract
//! (`metaclaw_core.antenna_scene.validate_scene`); this module does not repeat
//! that schema validation. It compiles the solver physics a comparator request
//! consumes: the single-frequency lowering of a constant loss tangent, the
//! settings defaults and checks, the route, the mode guards, the grid cell
//! count and minimum spacing, the WiTwin extrapolated-PML admission, the time
//! step, the step count and its limit, the default source spectrum and the
//! numerical boundary. It does not lower geometry to native edges: the native
//! mask, candidate/aperture admission, the direct allocation inventory, the
//! field observer and every byte estimate that depends on lowered edges are
//! reported in [`NOT_COMPILED`] and must come from the solver route that
//! executes the case.
use serde_json::{Map, Value, json};

pub const REQUEST_SCHEMA: &str = "metaclaw.harp-case-compile-request/1";
pub const RESULT_SCHEMA: &str = "metaclaw.harp-case-compile/1";
pub const EPSILON_0: f64 = 8.8541878128e-12;
pub const LIGHT_SPEED: f64 = 299792458.;
const SOLVERS: [&str; 3] = ["harp_v1", "witwin_maxwell", "pngf"];
const MODES: [&str; 6] = [
    "direct",
    "hybrid",
    "reduced",
    "hybrid_response",
    "adaptive",
    "whole_device_rom",
];
/// Parts of the Python case this port does not produce.
pub const NOT_COMPILED: [&str; 6] = [
    "candidate",
    "native_mask",
    "protected_aperture_and_galvanic_admission",
    "direct_allocation_inventory",
    "field_observer",
    "edge_dependent_resource_estimates",
];

/// Python exception classes of the oracle, kept so callers can map refusals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaseError {
    /// `ValueError`.
    Value(String),
    /// `MemoryError`.
    Memory(String),
    /// `AdmissionError` with its stable code.
    Admission(String, String),
    /// A valid request that needs a part of the compiler not ported here.
    NotCompiled(String),
}

impl CaseError {
    pub fn class(&self) -> &'static str {
        match self {
            Self::Value(_) => "ValueError",
            Self::Memory(_) => "MemoryError",
            Self::Admission(..) => "AdmissionError",
            Self::NotCompiled(_) => "NotCompiled",
        }
    }
    pub fn message(&self) -> &str {
        match self {
            Self::Value(m) | Self::Memory(m) | Self::Admission(_, m) | Self::NotCompiled(m) => m,
        }
    }
    pub fn code(&self) -> Option<&str> {
        match self {
            Self::Admission(code, _) => Some(code),
            _ => None,
        }
    }
    pub fn to_json(&self) -> Value {
        json!({"type": self.class(), "code": self.code(), "message": self.message()})
    }
}

fn value_error(message: impl Into<String>) -> CaseError {
    CaseError::Value(message.into())
}

/// Python `type(x) in (int, float)`: JSON numbers only, never booleans.
fn number(value: &Value) -> Option<f64> {
    value.as_f64().filter(|_| value.is_number())
}

fn finite_positive(value: &Value) -> bool {
    number(value).is_some_and(|v| v.is_finite() && v > 0.)
}

fn defaults() -> Map<String, Value> {
    let Value::Object(map) = json!({
        "seconds": 600,
        "host_memory_bytes": 34359738368u64,
        "device_memory_bytes": 17179869184u64,
        "storage_bytes": 68719476736u64,
        "time_steps": 500000,
        "duration_ns": 20.0,
        "dt_scale": 1.0,
        "source_amplitude": 1.0,
        "source_phase_rad": 0.0,
        "use_graph": true,
        "pml_profile": {"grading_order": 3.0, "kappa_max": 1.0, "alpha_max": 0.0, "reflection": 1e-6},
        "frequency_domain_pml": {"model": "uniaxial_dimensionless_stretch", "exponent": 3.5,
            "strength": 100.0, "convention": "exp(+i omega t); s=1-i*strength*u**exponent"},
    }) else {
        unreachable!()
    };
    map
}

/// `contract.settings`: defaults, then the caller's values, then the checks.
pub fn settings(value: Option<&Value>) -> Result<Map<String, Value>, CaseError> {
    let empty = Map::new();
    let given = match value {
        None | Some(Value::Null) => &empty,
        Some(Value::Object(map)) => map,
        Some(_) => {
            return Err(value_error(
                "Unknown evaluation settings; devices, paths and builders are deployment configuration",
            ));
        }
    };
    let mut result = defaults();
    const EXTRA: [&str; 10] = [
        "harp_mode",
        "source_frequency_hz",
        "source_width_hz",
        "field_observer",
        "finite_conductor",
        "power_outputs",
        "reference_windows_ns",
        "radiation_flux_box_m",
        "radiation_flux_boxes_m",
        "thin_conductor_edges",
    ];
    if given
        .keys()
        .any(|k| !result.contains_key(k) && !EXTRA.contains(&k.as_str()))
    {
        return Err(value_error(
            "Unknown evaluation settings; devices, paths and builders are deployment configuration",
        ));
    }
    for (key, value) in given {
        result.insert(key.clone(), value.clone());
    }
    if result.get("power_outputs").is_some_and(|v| !v.is_boolean()) {
        return Err(value_error("power_outputs must be boolean"));
    }
    for key in [
        "radiation_flux_box_m",
        "radiation_flux_boxes_m",
        "field_observer",
        "reference_windows_ns",
    ] {
        if result.contains_key(key) {
            return Err(CaseError::NotCompiled(format!(
                "{key} is compiled by the executing solver route, not by this case compiler"
            )));
        }
    }
    if let Some(edges) = result.get("thin_conductor_edges") {
        let ok = edges.as_object().is_some_and(|e| {
            e.len() == 2
                && e.get("method").and_then(Value::as_str) == Some("singular_hodge_v1")
                && e.get("radius_m").is_some_and(finite_positive)
        });
        if !ok {
            return Err(value_error(
                "thin_conductor_edges requires method singular_hodge_v1 and a positive finite radius_m",
            ));
        }
    }
    if let Some(copper) = result.get("finite_conductor") {
        let ok = copper.as_object().is_some_and(|c| {
            c.get("method").and_then(Value::as_str) == Some("surface_admittance")
                && c.keys().all(|k| {
                    ["method", "fit_order", "fit_band_hz", "pole_extension"].contains(&k.as_str())
                })
        });
        if !ok {
            return Err(value_error(
                "Explicit supported finite conductor numerical method required",
            ));
        }
    }
    for key in [
        "seconds",
        "host_memory_bytes",
        "device_memory_bytes",
        "storage_bytes",
        "time_steps",
        "duration_ns",
        "dt_scale",
    ] {
        let value = &result[key];
        if !finite_positive(value) {
            return Err(value_error(format!(
                "{key}: positive finite value required"
            )));
        }
        if (key.ends_with("_bytes") || key == "time_steps") && !(value.is_i64() || value.is_u64()) {
            return Err(value_error(format!("{key}: integer required")));
        }
    }
    if number(&result["dt_scale"]).unwrap() > 1. {
        return Err(value_error("dt_scale must be <=1"));
    }
    for key in ["source_amplitude", "source_frequency_hz", "source_width_hz"] {
        if let Some(value) = result.get(key)
            && !finite_positive(value)
        {
            return Err(value_error(format!(
                "{key}: positive finite value required"
            )));
        }
    }
    if !number(&result["source_phase_rad"])
        .is_some_and(|p| p.is_finite() && p.abs() <= std::f64::consts::PI)
    {
        return Err(value_error(
            "source_phase_rad: finite value in -pi..pi required",
        ));
    }
    if !result["use_graph"].is_boolean() {
        return Err(value_error("use_graph must be boolean"));
    }
    if let Some(mode) = result.get("harp_mode")
        && !mode.as_str().is_some_and(|m| MODES.contains(&m))
    {
        return Err(value_error("Unknown HARP mode"));
    }
    let profile = result["pml_profile"].as_object();
    let expected = ["grading_order", "kappa_max", "alpha_max", "reflection"];
    if !profile.is_some_and(|p| p.len() == 4 && expected.iter().all(|k| p.contains_key(*k))) {
        return Err(value_error("Complete explicit PML profile required"));
    }
    let profile = profile.unwrap();
    if profile
        .values()
        .any(|v| !number(v).is_some_and(f64::is_finite))
    {
        return Err(value_error("Finite PML values required"));
    }
    let p = |k: &str| number(&profile[k]).unwrap();
    if !(p("grading_order") > 0.
        && p("kappa_max") >= 1.
        && p("alpha_max") >= 0.
        && 0. < p("reflection")
        && p("reflection") < 1.)
    {
        return Err(value_error("Invalid PML profile"));
    }
    let fd = result["frequency_domain_pml"].as_object();
    let reference = defaults()["frequency_domain_pml"].clone();
    let ok = fd.is_some_and(|fd| {
        fd.len() == 4
            && ["model", "exponent", "strength", "convention"]
                .iter()
                .all(|k| fd.contains_key(*k))
            && fd["model"] == "uniaxial_dimensionless_stretch"
            && fd["convention"] == reference["convention"]
            && ["strength", "exponent"]
                .iter()
                .all(|k| finite_positive(&fd[*k]))
    });
    if !ok {
        return Err(value_error(
            "Explicit supported frequency-domain PML profile required",
        ));
    }
    Ok(result)
}

/// `contract.route`.
pub fn route(solver: &str, mode: &str, device: &str, precision: &str) -> Result<Value, CaseError> {
    if !SOLVERS.contains(&solver) {
        return Err(value_error("Unknown antenna solver"));
    }
    let valid_device = device == "cpu"
        || device == "cuda"
        || device
            .strip_prefix("cuda:")
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
    if !valid_device {
        return Err(value_error("Device must be cpu or cuda:index"));
    }
    let device = if device == "cuda" { "cuda:0" } else { device };
    if solver == "harp_v1" && !MODES.contains(&mode) {
        return Err(value_error("Unknown HARP mode"));
    }
    if solver != "harp_v1" && mode != "direct" {
        return Err(value_error("Only HARP has selectable modes"));
    }
    if precision != "float32" && precision != "float64" {
        return Err(value_error("Precision must be float32 or float64"));
    }
    if (mode == "whole_device_rom" || mode == "reduced") && precision != "float64" {
        return Err(value_error(
            "Whole-device reduced response requires float64/complex128",
        ));
    }
    if solver == "witwin_maxwell" && (device == "cpu" || precision != "float32") {
        return Err(value_error(
            "Installed WiTwin antenna propagation supports CUDA FP32 only; the vendor FDTD runtime has no CPU propagation backend to adapt",
        ));
    }
    Ok(json!({"solver": solver, "mode": mode, "device": device, "precision": precision}))
}

/// `contract.physical_route_rejections`, first reason only.
fn physical_route_rejection(
    scene: &Value,
    limits: &Map<String, Value>,
    solver: &str,
    mode: &str,
) -> Option<&'static str> {
    let direct = solver == "harp_v1" && mode == "direct";
    if direct {
        return None;
    }
    let representation = scene["ports"][0]["representation"].as_str();
    if matches!(
        representation,
        Some("uniform_tangential_electric_mode_v1" | "single_mode_tangential_trace_v1")
    ) {
        return Some(
            "Uniform tangential electric port is implemented only for HARP Direct in this evaluation route",
        );
    }
    if conductors(scene).any(|c| c["constitutive_model"] == "finite_conductivity") {
        return Some(
            "Finite-conductivity scene currently requires HARP Direct on this evaluation route",
        );
    }
    if [
        "finite_conductor",
        "power_outputs",
        "reference_windows_ns",
        "radiation_flux_box_m",
        "radiation_flux_boxes_m",
    ]
    .iter()
    .any(|k| limits.contains_key(*k))
    {
        return Some(
            "Copper and physical power settings require the implemented HARP Direct route",
        );
    }
    None
}

fn conductors(scene: &Value) -> impl Iterator<Item = &Value> {
    scene["conductors"].as_array().into_iter().flatten()
}

fn materials(scene: &Value) -> impl Iterator<Item = &Value> {
    scene["materials"].as_array().into_iter().flatten()
}

/// `frequency_sweep._conductivities`: sigma = 2 pi f eps0 eps_r tan(delta).
pub fn conductivities(scene: &Value, frequency: f64) -> Result<Vec<(String, f64)>, CaseError> {
    let mut values = Vec::new();
    for material in materials(scene) {
        if material["loss"]["kind"] != "loss_tangent" {
            continue;
        }
        if material.get("epsilon_r_diagonal").is_some() {
            return Err(CaseError::Admission(
                "LOSS_TANGENT_TENSOR".into(),
                "Frequency-specific HARP loss requires scalar epsilon_r; diagonal loss conductivity is not implemented".into(),
            ));
        }
        let epsilon = number(&material["epsilon_r"])
            .ok_or_else(|| value_error("Numeric epsilon_r required"))?;
        let tangent = number(&material["loss"]["tan_delta"])
            .ok_or_else(|| value_error("Numeric tan_delta required"))?;
        let sigma = 2. * std::f64::consts::PI * frequency * EPSILON_0 * epsilon * tangent;
        if !sigma.is_finite() || sigma > 1e8 {
            return Err(value_error(
                "Frequency-specific conductivity exceeds the scene material range",
            ));
        }
        let id = material["id"]
            .as_str()
            .ok_or_else(|| value_error("Material id required"))?;
        values.push((id.to_string(), sigma));
    }
    Ok(values)
}

/// `frequency_sweep.forward_scene`: keep geometry and source, lower this
/// frequency's loss law, and replace the roster by the one frequency.
pub fn forward_scene(scene: &Value, frequency: f64) -> Result<Value, CaseError> {
    if !(frequency.is_finite() && frequency > 0.) {
        return Err(value_error("Positive finite forward frequency required"));
    }
    let values = conductivities(scene, frequency)?;
    let mut lowered = scene.clone();
    if let Some(list) = lowered["materials"].as_array_mut() {
        for material in list {
            if let Some((_, sigma)) = values
                .iter()
                .find(|(id, _)| material["id"].as_str() == Some(id))
            {
                material["loss"] = json!({"kind": "conductivity", "sigma_s_m": sigma});
            }
        }
    }
    lowered["frequencies_hz"] = json!([frequency]);
    lowered["targets"] = json!([{"id": "frequency-probe", "start_hz": frequency,
        "stop_hz": frequency, "max_s11_db": 0, "weight": 1}]);
    Ok(lowered)
}

/// `antenna_scene.boundary_faces`.
fn boundary_faces(scene: &Value) -> Value {
    let boundary = &scene["boundary"];
    if boundary["type"] == "open" {
        let mut faces = Map::new();
        for axis in ["x", "y", "z"] {
            for side in ["_low", "_high"] {
                faces.insert(format!("{axis}{side}"), json!("pml"));
            }
        }
        Value::Object(faces)
    } else {
        boundary["faces"].clone()
    }
}

fn axes(scene: &Value) -> Result<[Vec<f64>; 3], CaseError> {
    let axis = |name: &str| -> Result<Vec<f64>, CaseError> {
        let values = scene["mesh"]["axes_m"][name]
            .as_array()
            .ok_or_else(|| value_error("Mesh axes required"))?
            .iter()
            .map(|v| number(v).ok_or_else(|| value_error("Numeric mesh axes required")))
            .collect::<Result<Vec<_>, _>>()?;
        let increasing = values
            .windows(2)
            .all(|w| w[1].partial_cmp(&w[0]) == Some(std::cmp::Ordering::Greater));
        if values.len() < 2 || !increasing {
            return Err(value_error("Strictly increasing mesh axes required"));
        }
        Ok(values)
    };
    Ok([axis("x")?, axis("y")?, axis("z")?])
}

fn minimum_spacing(axis: &[f64]) -> f64 {
    axis.windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min)
}

/// The compiled comparator case (the clock/grid part of `compile_case`).
pub fn compile_case(
    scene: &Value,
    value: Option<&Value>,
    solver: &str,
    mode: &str,
    device: &str,
    precision: &str,
) -> Result<Value, CaseError> {
    let harp_mode = value
        .and_then(|v| v.get("harp_mode"))
        .and_then(Value::as_str);
    if mode == "whole_device_rom" || harp_mode == Some("whole_device_rom") {
        return Err(value_error(
            "whole_device_rom requires the compact prepared-family query, not full-grid scene compilation",
        ));
    }
    if mode == "reduced" || harp_mode == Some("reduced") {
        return Err(value_error(
            "Reduced requires an admitted compact finite-window family query; legacy local reduction remains hybrid_response",
        ));
    }
    let mut limits = settings(value)?;
    let mode = if solver == "harp_v1" {
        limits
            .get("harp_mode")
            .and_then(Value::as_str)
            .unwrap_or(mode)
            .to_string()
    } else {
        mode.to_string()
    };
    let selected = route(solver, &mode, device, precision)?;
    if let Some(reason) = physical_route_rejection(scene, &limits, solver, &mode) {
        return Err(value_error(reason));
    }
    if let Some(drive) = scene["excitations"].as_array().and_then(|e| e.first()) {
        if value.is_some_and(|v| {
            v.get("source_amplitude").is_some() || v.get("source_phase_rad").is_some()
        }) {
            return Err(value_error(
                "Source amplitude and phase must be declared in the scene or settings, not both",
            ));
        }
        let amplitude = if drive["kind"] == "lumped_voltage" {
            drive["amplitude_v"].clone()
        } else {
            let current = number(&drive["amplitude_a"])
                .ok_or_else(|| value_error("Numeric amplitude_a required"))?;
            let ohms = number(&scene["ports"][0]["reference_ohm"])
                .ok_or_else(|| value_error("Numeric reference_ohm required"))?;
            json!(current * ohms)
        };
        limits.insert("source_amplitude".into(), amplitude);
        limits.insert("source_phase_rad".into(), drive["phase_rad"].clone());
    }
    if solver == "harp_v1" && materials(scene).any(|m| m["loss"]["kind"] == "loss_tangent") {
        return Err(CaseError::NotCompiled(
            "Loss-tangent scenes compile one forward per frequency; lower each with forward_scene first".into(),
        ));
    }
    for material in materials(scene) {
        if solver != "pngf" && material["loss"]["kind"] != "conductivity" {
            return Err(value_error(
                "Shared broadband antenna route requires nondispersive conductivity; loss-tangent frequency splitting is a separate adapter",
            ));
        }
        if solver == "pngf"
            && (material.get("epsilon_r_diagonal").is_some()
                || material.get("mu_r_diagonal").is_some()
                || material.get("mu_r").and_then(number) != Some(1.))
        {
            return Err(value_error(
                "PNGF bank supports scalar relative permittivity and mu_r=1 only",
            ));
        }
    }
    let axes = axes(scene)?;
    let cells = axes
        .iter()
        .try_fold(1u64, |n, a| n.checked_mul(a.len() as u64 - 1))
        .ok_or_else(|| CaseError::Memory("Grid cell count overflow".into()))?;
    let estimated_host = cells as f64 * 600. + 256. * 1048576.;
    if estimated_host > number(&limits["host_memory_bytes"]).unwrap() {
        return Err(CaseError::Memory(
            "Estimated grid preparation exceeds declared host memory before edge allocation".into(),
        ));
    }
    let pml = scene["mesh"]["pml_cells"]
        .as_u64()
        .ok_or_else(|| value_error("Integer pml_cells required"))? as usize;
    if solver == "witwin_maxwell" {
        for axis in &axes {
            if axis.len() < 2 * pml + 2 {
                return Err(value_error(
                    "WiTwin requires outer PML cells extrapolated from adjacent interior spacing",
                ));
            }
            let inside = &axis[pml..axis.len() - pml];
            let low = inside[1] - inside[0];
            let high = inside[inside.len() - 1] - inside[inside.len() - 2];
            let expected = (0..pml)
                .map(|i| inside[0] + (i as f64 - pml as f64) * low)
                .chain(inside.iter().copied())
                .chain((1..=pml).map(|i| inside[inside.len() - 1] + i as f64 * high));
            if axis
                .iter()
                .zip(expected)
                .any(|(a, b)| (a - b).abs() > 1e-12)
            {
                return Err(value_error(
                    "WiTwin requires outer PML cells extrapolated from adjacent interior spacing",
                ));
            }
        }
    }
    let dt_scale = number(&limits["dt_scale"]).unwrap();
    let mut inverse = 0.;
    for axis in &axes {
        let spacing = minimum_spacing(axis);
        inverse += 1. / (spacing * spacing);
    }
    let dt = 0.8 * dt_scale / (LIGHT_SPEED * inverse.sqrt());
    let duration_ns = number(&limits["duration_ns"]).unwrap();
    let steps_float = (duration_ns * 1e-9 / dt).ceil();
    if !steps_float.is_finite() || steps_float > 9.007_199_254_740_992e15 {
        return Err(value_error("Required step count is not representable"));
    }
    let steps = steps_float as u64;
    let limit = number(&limits["time_steps"]).unwrap();
    if solver != "pngf" && steps as f64 > limit {
        return Err(value_error(format!(
            "Requested duration requires {steps} steps, above the declared {}; horizon was not shortened",
            limits["time_steps"]
        )));
    }
    let frequencies = scene["frequencies_hz"]
        .as_array()
        .filter(|f| !f.is_empty())
        .ok_or_else(|| value_error("Frequency roster required"))?
        .iter()
        .map(|f| number(f).ok_or_else(|| value_error("Numeric frequencies required")))
        .collect::<Result<Vec<_>, _>>()?;
    let (first, last) = (frequencies[0], frequencies[frequencies.len() - 1]);
    let center = (first + last) / 2.;
    limits
        .entry("source_frequency_hz")
        .or_insert_with(|| json!(center));
    limits
        .entry("source_width_hz")
        .or_insert_with(|| json!((center * 0.2).max(last - first)));
    limits.insert("device".into(), selected["device"].clone());
    limits.insert("material_rule".into(), json!("exact_box_dual_volume"));
    limits.insert("radiation_qualification".into(), json!(false));
    let minimum = axes
        .iter()
        .map(|a| minimum_spacing(a))
        .fold(f64::INFINITY, f64::min);
    let numerical_boundary = json!({
        "faces": boundary_faces(scene),
        "pml_cells": scene["mesh"]["pml_cells"],
        "pml_profile": limits["pml_profile"],
        "frequency_domain_pml": limits["frequency_domain_pml"],
    });
    Ok(json!({
        "schema": RESULT_SCHEMA,
        "scene": scene,
        "settings": limits,
        "route": selected,
        "numerical_boundary": numerical_boundary,
        "resource": {
            "grid_cells": cells,
            "dt_seconds": dt,
            "required_time_steps_per_forward": steps,
            "duration_ns": limits["duration_ns"],
            "minimum_spacing_m": minimum,
            "axis_lengths": axes.iter().map(Vec::len).collect::<Vec<_>>(),
            "estimated_preparation_host_bytes": estimated_host,
            "estimates_are_measurements": false,
        },
        "not_compiled": NOT_COMPILED,
    }))
}

/// Worker entry: `{schema, scene, forward_frequency_hz?, settings, solver, mode, device, precision}`.
pub fn compile_request(request: &Value) -> Result<Value, CaseError> {
    let object = request
        .as_object()
        .ok_or_else(|| value_error("Request object required"))?;
    const KEYS: [&str; 8] = [
        "schema",
        "scene",
        "forward_frequency_hz",
        "settings",
        "solver",
        "mode",
        "device",
        "precision",
    ];
    if object.keys().any(|k| !KEYS.contains(&k.as_str())) || request["schema"] != REQUEST_SCHEMA {
        return Err(value_error(format!(
            "Expected a {REQUEST_SCHEMA} request with keys {KEYS:?}"
        )));
    }
    let text = |key: &str, default: &str| -> Result<String, CaseError> {
        match request.get(key) {
            None => Ok(default.to_string()),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(_) => Err(value_error(format!("{key} must be a string"))),
        }
    };
    let solver = text("solver", "")?;
    let mode = text("mode", "direct")?;
    let device = text("device", "cpu")?;
    let precision = text("precision", "float32")?;
    let scene = request
        .get("scene")
        .filter(|s| s.is_object())
        .ok_or_else(|| value_error("Validated scene object required"))?;
    let lowered = match request.get("forward_frequency_hz") {
        None | Some(Value::Null) => None,
        Some(f) => Some(forward_scene(
            scene,
            number(f).ok_or_else(|| value_error("Numeric forward_frequency_hz required"))?,
        )?),
    };
    let mut case = compile_case(
        lowered.as_ref().unwrap_or(scene),
        request.get("settings"),
        &solver,
        &mode,
        &device,
        &precision,
    )?;
    if let Some(lowered) = lowered {
        case["forward_scene"] = lowered;
    }
    Ok(case)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_normalizes_cuda_and_refuses_unknown_values() {
        assert_eq!(
            route("harp_v1", "direct", "cuda", "float64").unwrap()["device"],
            "cuda:0"
        );
        assert!(route("harp_v1", "direct", "gpu", "float64").is_err());
        assert!(route("harp_v1", "direct", "cuda:", "float64").is_err());
        assert!(route("harp_v1", "direct", "cpu", "float16").is_err());
        assert!(route("witwin_maxwell", "direct", "cpu", "float32").is_err());
        assert!(route("pngf", "hybrid", "cpu", "float32").is_err());
    }

    #[test]
    fn settings_merge_defaults_and_refuse_invalid_values() {
        let merged = settings(Some(&json!({"duration_ns": 0.6, "power_outputs": true}))).unwrap();
        assert_eq!(merged["duration_ns"], json!(0.6));
        assert_eq!(merged["seconds"], json!(600));
        assert!(settings(Some(&json!({"dt_scale": 1.5}))).is_err());
        assert!(settings(Some(&json!({"bogus": 1}))).is_err());
        assert!(settings(Some(&json!({"time_steps": 10.5}))).is_err());
        assert!(settings(Some(&json!({"use_graph": 1}))).is_err());
        assert!(settings(Some(&json!({"seconds": true}))).is_err());
        assert!(matches!(
            settings(Some(&json!({"field_observer": {}}))),
            Err(CaseError::NotCompiled(_))
        ));
    }

    #[test]
    fn loss_tangent_lowering_uses_the_oracle_product_order() {
        let scene = json!({"materials": [
            {"id": "pla", "epsilon_r": 2.57, "mu_r": 1.0, "loss": {"kind": "loss_tangent", "tan_delta": 0.015}},
            {"id": "cu", "epsilon_r": 1.0, "mu_r": 1.0, "loss": {"kind": "conductivity", "sigma_s_m": 5.8e7}}],
            "frequencies_hz": [5.9e10, 6.1e10], "targets": []});
        let lowered = forward_scene(&scene, 60e9).unwrap();
        // Retained archived value for PLA at 60 GHz (reference table, lane harp033d).
        assert_eq!(
            lowered["materials"][0]["loss"]["sigma_s_m"]
                .as_f64()
                .unwrap(),
            0.1286779789125462
        );
        assert_eq!(lowered["materials"][1], scene["materials"][1]);
        assert_eq!(lowered["frequencies_hz"], json!([60e9]));
        assert_eq!(lowered["targets"][0]["max_s11_db"], json!(0));
        let mut tensor = scene.clone();
        tensor["materials"][0]["epsilon_r_diagonal"] = json!([1, 2, 3]);
        assert_eq!(
            forward_scene(&tensor, 60e9).unwrap_err().code(),
            Some("LOSS_TANGENT_TENSOR")
        );
    }
}
