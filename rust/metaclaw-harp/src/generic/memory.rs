//! Conservative phase-live memory admission before mesh construction
//! (`memory_admission.py`). A storage upper-bound model, not a measurement;
//! integer arithmetic reproduces the Python plan exactly, including the CUDA
//! terms (planning only; no GPU stepper is ported here).
use super::contract::{index_list, source_count, state_counts};
use super::error::{GenericError, GenericResult};
use serde_json::{Map, Value, json};

pub const HOST_CAP: u64 = 8 * 1024 * 1024 * 1024;
pub const DEVICE_CAP: u64 = HOST_CAP;
pub const STORAGE_CAP: u64 = 4 * 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn ex<'a>(case: &'a Value, key: &str) -> Option<&'a Value> {
    case.get("execution").and_then(|e| e.get(key))
}
fn ex_str<'a>(case: &'a Value, key: &str, default: &'a str) -> &'a str {
    ex(case, key).and_then(Value::as_str).unwrap_or(default)
}
fn ex_bool(case: &Value, key: &str, default: bool) -> bool {
    ex(case, key).and_then(Value::as_bool).unwrap_or(default)
}
fn ex_u64(case: &Value, key: &str, default: u64) -> u64 {
    ex(case, key).and_then(Value::as_u64).unwrap_or(default)
}

#[allow(clippy::too_many_arguments)]
fn stencil_device_plan(
    case: &Value,
    ne: u64,
    nh: u64,
    lanes: u64,
    scalar: u64,
    complex: u64,
) -> GenericResult<(Map<String, Value>, Value)> {
    let chunk = ex_u64(case, "chunk_size", 64);
    if !(1..=256).contains(&chunk) {
        return Err(GenericError::value("Stencil chunk size outside 1..256"));
    }
    let nm = index_list(case, "monitor_e_indices").len() as u64;
    let nf = case
        .get("frequencies_hz")
        .and_then(Value::as_array)
        .map_or(0, Vec::len) as u64;
    let steps = case["steps"].as_u64().unwrap_or(0);
    let shape_sum: u64 = case["mesh"]["shape"]
        .as_array()
        .map_or(0, |s| s.iter().filter_map(Value::as_u64).sum());
    let state = (ne + nh) * lanes * scalar;
    let operator = (3 * ne + nh + shape_sum) * scalar + 31 * 4;
    let workspace = (3 * ne + nh) * lanes * scalar + chunk * lanes * scalar;
    let uploaded = (ne + steps) * lanes * scalar;
    let dft = nm * nf * lanes * complex;
    let history = if ex_bool(case, "record_history", false) {
        steps * nm * lanes * scalar
    } else {
        0
    };
    let mut monitors = nm * 8 + nm * scalar + nm * lanes * scalar + dft + chunk * nf * complex;
    if history > 0 {
        monitors += history + chunk * nm * lanes * scalar;
    }
    let finite =
        (ne.max(nh).max(steps) * lanes * (scalar + 3)).max(nm * nf * lanes * (2 * scalar + 5)) + 16;
    let live = operator + state + workspace + uploaded + monitors;
    let capture_backup = if ex_bool(case, "cuda_graph", true) && chunk.min(steps) > 1 {
        state + dft
    } else {
        0
    };
    let mut array_phases = Map::new();
    array_phases.insert("prepare".into(), json!(operator + 4 * ne * scalar));
    array_phases.insert("capture".into(), json!(live + capture_backup));
    array_phases.insert("execute".into(), json!(live + finite));
    array_phases.insert("download".into(), json!(live));
    let phases: Map<String, Value> = array_phases
        .iter()
        .map(|(k, v)| {
            let v = v.as_u64().unwrap_or(0);
            (k.clone(), json!(v + v.div_ceil(20) + 64 * 1024))
        })
        .collect();
    let breakdown = json!({
        "operator_bytes": operator, "field_bytes": state,
        "chunk_workspace_bytes": workspace, "uploaded_source_bytes": uploaded,
        "monitor_bytes": monitors, "history_bytes": history, "capture_backup_bytes": capture_backup,
        "finite_check_scratch_bytes": finite, "allocator_margin_fraction": 0.05,
        "allocator_fixed_margin_bytes": 64 * 1024, "array_phase_bytes": array_phases
    });
    Ok((phases, breakdown))
}

/// The plan and its admission failures (empty when admitted).
pub fn memory_plan(
    case: &Value,
    mode: &str,
    cuda_route: &str,
) -> GenericResult<(Value, Vec<String>)> {
    if !["direct", "hybrid", "hybrid_response", "adaptive"].contains(&mode) {
        return Err(GenericError::value("Unknown memory-planned representation"));
    }
    if cuda_route != "csr" && cuda_route != "stencil" {
        return Err(GenericError::value("Unknown memory-planned CUDA route"));
    }
    let precision = ex_str(case, "precision", "float32");
    if cuda_route == "stencil" {
        let spectral = ex_str(
            case,
            "spectral_precision",
            if precision == "float32" {
                "complex64"
            } else {
                "complex128"
            },
        );
        let boundary = case["mesh"]
            .get("boundary")
            .and_then(Value::as_str)
            .unwrap_or("pec");
        if ex_str(case, "device", "cpu") != "cuda"
            || mode != "direct"
            || !["pec", "periodic"].contains(&boundary)
            || !matches!(
                (precision, spectral),
                ("float32", "complex64") | ("float64", "complex128")
            )
        {
            return Err(GenericError::value(
                "Stencil memory plan requires Direct CUDA, PEC/periodic and matching field/spectral precision",
            ));
        }
    }
    let limit = |key: &str, cap: u64| {
        ex(case, "memory_limits")
            .and_then(|l| l.get(key))
            .and_then(Value::as_u64)
            .map_or(cap, |v| v.min(cap))
    };
    let host_limit = limit("host_bytes", HOST_CAP);
    let device_limit = limit("device_bytes", DEVICE_CAP);
    let storage_limit = limit("storage_bytes", STORAGE_CAP);
    let shape: Vec<usize> = case["mesh"]["shape"]
        .as_array()
        .map(|s| {
            s.iter()
                .filter_map(Value::as_u64)
                .map(|x| x as usize)
                .collect()
        })
        .unwrap_or_default();
    if shape.len() != 3 {
        return Err(GenericError::value(
            "Mesh shape requires three integers >=2",
        ));
    }
    let periodic = case["mesh"].get("boundary").and_then(Value::as_str) == Some("periodic");
    let (ne, nh) = state_counts([shape[0], shape[1], shape[2]], periodic);
    let (ne, nh) = (ne as u64, nh as u64);
    let lanes = source_count(case).max(1) as u64;
    let monitors = index_list(case, "monitor_e_indices").len() as u64;
    let frequencies = case
        .get("frequencies_hz")
        .and_then(Value::as_array)
        .map_or(0, Vec::len) as u64;
    let steps = case["steps"].as_u64().unwrap_or(0);
    let scalar: u64 = if precision == "float32" { 4 } else { 8 };
    let spectral_default = if scalar == 4 {
        "complex64"
    } else {
        "complex128"
    };
    let complex_bytes: u64 = if ex_str(case, "spectral_precision", spectral_default) == "complex64"
    {
        8
    } else {
        16
    };
    let nnz = 4 * ne;
    let csr = nnz * (8 + 8) + (ne + nh + 2) * 8;
    let mesh_arrays = (ne + nh) * 64 + ne * 24;
    let state = (ne + nh) * lanes * scalar;
    let source = ne * lanes * scalar;
    let pulses = steps * lanes * scalar * 2;
    let dft = monitors * frequencies * lanes * complex_bytes;
    let record_history = ex_bool(case, "record_history", false);
    let history = if record_history {
        steps * monitors * lanes * scalar
    } else {
        0
    };
    let observation_scratch = monitors * lanes * scalar * 2 + frequencies * 16 + monitors * 24;
    let implicit = index_list(case, "implicit_e_indices").len() as u64;
    let local = if mode != "direct" {
        (ne - 1).min(if implicit > 0 { implicit } else { 512 })
    } else {
        0
    };
    let touched_h = nh.min(4 * local);
    let rank = local;
    let local_dense = (10 * local * local + touched_h * rank * 2) * scalar;
    let reduction = if mode == "hybrid_response" || mode == "adaptive" {
        (local * 512 * lanes.min(8) * 3 + local * local * 4) * 8
    } else {
        0
    };
    let alternatives: u64 = if mode == "adaptive" { 3 } else { 1 };
    let mut retained_operators =
        csr + mesh_arrays + alternatives * (csr * 2 + ne * scalar * 2 + local_dense);
    retained_operators += alternatives * (csr + mesh_arrays + state + source + pulses);
    let mut qualification = 4 * csr + mesh_arrays + state * 8 + source * 4 + dft * 4;
    if mode == "hybrid_response" || mode == "adaptive" {
        qualification += local_dense + csr * 2;
    }
    let mut input_objects = (monitors + frequencies) * 40
        + case
            .get("sources")
            .and_then(Value::as_array)
            .map_or(0, |s| {
                s.iter()
                    .map(|x| {
                        x.get("electric_indices")
                            .and_then(Value::as_array)
                            .map_or(1, Vec::len) as u64
                            * 80
                    })
                    .sum()
            });
    if case
        .get("initialization")
        .and_then(|i| i.get("kind"))
        .and_then(Value::as_str)
        == Some("arrays")
    {
        input_objects += (ne + nh) * lanes * 40 + (ne + nh) * 64;
    }
    let output_format = ex_str(case, "output_format", "arrays");
    let mut output = if output_format == "arrays" { state } else { 0 };
    if output_format == "json" {
        output = (ne + nh) * lanes * 40 + (ne + nh) * 64;
    }
    output += dft * 2 + history;
    let checkpoint = state * 2 + dft * 2 + history;
    let cuda = ex_str(case, "device", "cpu") == "cuda";
    let host_overhead = 512 * MIB + if cuda { 768 * MIB } else { 0 };
    let host_base = host_overhead
        + input_objects * (3 + alternatives)
        + retained_operators
        + state
        + source
        + pulses;
    let mesh_build =
        host_overhead + input_objects * 2 + (ne + nh) * 384 + nnz * 144 + csr * 3 + mesh_arrays;
    let mut host_phases = Map::new();
    host_phases.insert("mesh_build".into(), json!(mesh_build));
    let mut prepare_and_qualify =
        host_base + reduction + qualification + state * 3 + dft * 4 + observation_scratch;
    let execute = host_base + state * 4 + dft + history + observation_scratch;
    let mut checkpoint_and_export = host_base + state * 3 + dft + history + checkpoint + output;
    let mut device_phases = Map::new();
    for k in ["prepare", "capture", "execute", "download"] {
        device_phases.insert(k.into(), json!(0));
    }
    let mut device_overhead = 0;
    let mut module_allowance = 0;
    let mut stencil_breakdown = Value::Null;
    let mut graph = 0;
    if cuda {
        device_overhead = 512 * MIB;
        let gpu_csr = 2 * (nnz * (8 + scalar) + (ne.max(nh) + 1) * 8);
        let shape_sum: u64 = shape.iter().map(|&x| x as u64).sum();
        let gpu_stencil_operator = (3 * ne + nh + shape_sum) * scalar + 31 * 4;
        let live = gpu_csr
            + state * 2
            + source
            + pulses
            + ne * scalar * 4
            + dft
            + history
            + observation_scratch;
        if ex_bool(case, "cuda_graph", true) {
            graph = 2 * (live + ex_u64(case, "chunk_size", 64) * 256 * 1024 + 16 * MIB);
        }
        device_phases.insert(
            "prepare".into(),
            json!(device_overhead + live + state * 2 + gpu_csr),
        );
        device_phases.insert(
            "capture".into(),
            json!(device_overhead + live + graph + state * 4 + dft),
        );
        device_phases.insert(
            "execute".into(),
            json!(device_overhead + live + graph + state * 3),
        );
        device_phases.insert(
            "download".into(),
            json!(device_overhead + live + graph + state),
        );
        prepare_and_qualify += gpu_csr + state * 2 + dft;
        checkpoint_and_export += state + dft + history;
        if cuda_route == "stencil" {
            let (array_phases, breakdown) =
                stencil_device_plan(case, ne, nh, lanes, scalar, complex_bytes)?;
            stencil_breakdown = breakdown;
            module_allowance = 16 * MIB;
            device_phases = array_phases
                .iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        json!(v.as_u64().unwrap_or(0) + device_overhead + module_allowance),
                    )
                })
                .collect();
            graph = 0;
        }
        device_phases.insert("stencil_operator_bytes".into(), json!(gpu_stencil_operator));
        device_phases.insert("sparse_operator_bytes".into(), json!(gpu_csr));
    }
    host_phases.insert("prepare_and_qualify".into(), json!(prepare_and_qualify));
    host_phases.insert("execute".into(), json!(execute));
    host_phases.insert("checkpoint_and_export".into(), json!(checkpoint_and_export));
    let storage = state + dft + history + checkpoint;
    let host_peak = host_phases
        .values()
        .filter_map(Value::as_u64)
        .max()
        .unwrap_or(0);
    let device_peak = device_phases
        .iter()
        .filter(|(k, _)| !k.ends_with("_operator_bytes"))
        .filter_map(|(_, v)| v.as_u64())
        .max()
        .unwrap_or(0);
    let plan = json!({
        "schema": "metahz.harp-memory-plan/1", "mode": mode, "cuda_route": cuda_route,
        "electric_states": ne, "magnetic_states": nh, "source_lanes": lanes,
        "field_precision": precision, "field_scalar_bytes": scalar,
        "spectral_scalar_bytes": complex_bytes, "spectral_accumulator_bytes": dft,
        "local_dense_workspace_bytes": local_dense, "local_touched_h_upper_bound": touched_h,
        "retained_alternative_count": alternatives, "graph_private_allowance_bytes": graph,
        "host_phase_bytes": host_phases, "device_phase_bytes": device_phases,
        "host_peak_bytes": host_peak, "device_peak_bytes": device_peak,
        "device_allocator_peak_estimate_bytes": device_peak - device_overhead - module_allowance,
        "storage_bytes": storage, "host_limit_bytes": host_limit, "device_limit_bytes": device_limit,
        "storage_limit_bytes": storage_limit, "host_process_allowance_bytes": host_overhead,
        "device_context_allowance_bytes": device_overhead,
        "device_module_allowance_bytes": module_allowance, "stencil_allocation_breakdown": stencil_breakdown,
        "scope": "Conservative phase-live preallocation estimate; context/process allowances are separate from array storage; observed peaks required",
        "output_format": output_format, "observation_broadcast_allowed": false
    });
    let mut failures = Vec::new();
    for (name, peak, cap) in [
        ("host", host_peak, host_limit),
        ("device", device_peak, device_limit),
    ] {
        if peak > cap {
            failures.push(format!("{name} estimated peak {peak} exceeds cap {cap}"));
        }
    }
    if storage > storage_limit {
        failures.push(format!(
            "output/checkpoint storage {storage} exceeds cap {storage_limit}"
        ));
    }
    Ok((plan, failures))
}

/// `plan_case_memory`: the plan, or a `MemoryError` before allocation.
pub fn plan_case_memory(case: &Value, mode: &str, cuda_route: &str) -> GenericResult<Value> {
    let (plan, failures) = memory_plan(case, mode, cuda_route)?;
    if !failures.is_empty() {
        return Err(GenericError::memory(format!(
            "Whole-job memory admission rejected before mesh allocation: {}",
            failures.join("; ")
        )));
    }
    Ok(plan)
}
