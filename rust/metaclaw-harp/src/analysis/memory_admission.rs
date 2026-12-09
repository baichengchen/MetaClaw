//! Conservative phase-live memory admission before constructing a Yee mesh.
//!
//! Port of `python/metaclaw_solvers/harp/memory_admission.py`. This is a
//! storage upper-bound model, not a measurement. Arrays that share a backing
//! store are counted once; phase totals are maxima, never summed. Process and
//! CUDA context allowances are explicitly separate from array/allocator
//! storage. Observed worker/allocator peaks remain authoritative.
//!
//! Inputs are the HARP case JSON. Byte counts use exact 128-bit integers (the
//! reference uses Python integers); a value beyond the 64-bit JSON integer
//! range is reported as a float in the plan record. Deviation: mesh shape,
//! step count and the CSR-route `chunk_size` must be JSON integers (the
//! reference would carry float arithmetic through), and the memory limits
//! must be numbers; other types are refused with a `TypeError`.

use serde_json::{Map, Value, json};

use super::pyfmt::{PyNum, int_value, truthy};
use super::{AnalysisError, ErrorKind};

pub const HOST_CAP: i128 = 8 * 1024 * 1024 * 1024;
pub const DEVICE_CAP: i128 = 8 * 1024 * 1024 * 1024;
pub const STORAGE_CAP: i128 = 4 * 1024 * 1024 * 1024;
pub const SCHEMA: &str = "metahz.harp-memory-plan/1";
const SCOPE: &str = "Conservative phase-live preallocation estimate; context/process allowances are separate from array storage; observed peaks required";
const MIB: i128 = 1024 * 1024;

fn value_error(message: impl Into<String>) -> AnalysisError {
    AnalysisError::new(ErrorKind::Value, message)
}

fn type_error(message: impl Into<String>) -> AnalysisError {
    AnalysisError::new(ErrorKind::Type, message)
}

fn dict<'a>(value: &'a Value, what: &str) -> Result<&'a Map<String, Value>, AnalysisError> {
    value
        .as_object()
        .ok_or_else(|| type_error(format!("{what} must be an object")))
}

/// Python `d.get(name, {})` for a nested dictionary.
fn sub_dict<'a>(
    map: &'a Map<String, Value>,
    name: &str,
) -> Result<Option<&'a Map<String, Value>>, AnalysisError> {
    match map.get(name) {
        None => Ok(None),
        Some(v) => dict(v, name).map(Some),
    }
}

fn key<'a>(map: &'a Map<String, Value>, name: &str) -> Result<&'a Value, AnalysisError> {
    map.get(name)
        .ok_or_else(|| AnalysisError::new(ErrorKind::Key, format!("'{name}'")))
}

fn is_str(value: Option<&Value>, text: &str) -> bool {
    value.and_then(Value::as_str) == Some(text)
}

/// Python `len(value)`; a missing key with an empty-list default has length 0.
fn length(value: Option<&Value>) -> Result<i128, AnalysisError> {
    match value {
        None => Ok(0),
        Some(Value::Array(a)) => Ok(a.len() as i128),
        Some(Value::String(s)) => Ok(s.chars().count() as i128),
        Some(Value::Object(o)) => Ok(o.len() as i128),
        Some(_) => Err(type_error("object has no len()")),
    }
}

fn integer(value: &Value, what: &str) -> Result<i128, AnalysisError> {
    match PyNum::from_value(value) {
        Some(PyNum::Int(i)) if !value.is_boolean() => Ok(i),
        _ => Err(type_error(format!("{what} must be an integer"))),
    }
}

fn limit(
    limits: Option<&Map<String, Value>>,
    name: &str,
    cap: i128,
) -> Result<PyNum, AnalysisError> {
    let requested = match limits.and_then(|l| l.get(name)) {
        None => PyNum::Int(cap),
        Some(v) => PyNum::from_value(v)
            .ok_or_else(|| type_error(format!("memory_limits.{name} must be a number")))?,
    };
    // Python min(cap, requested): the requested value only when strictly smaller.
    Ok(if requested.lt(PyNum::Int(cap)) {
        requested
    } else {
        PyNum::Int(cap)
    })
}

/// Electric and magnetic state counts for a cell shape.
pub fn state_counts(shape: [i128; 3], boundary: &str) -> (i128, i128) {
    let [x, y, z] = shape;
    if boundary == "periodic" {
        return (3 * x * y * z, 3 * x * y * z);
    }
    (
        x * (y - 1) * (z - 1) + (x - 1) * y * (z - 1) + (x - 1) * (y - 1) * z,
        (x + 1) * y * z + x * (y + 1) * z + x * y * (z + 1),
    )
}

fn shape_of(mesh: &Map<String, Value>) -> Result<[i128; 3], AnalysisError> {
    let shape = key(mesh, "shape")?;
    let items = shape
        .as_array()
        .ok_or_else(|| type_error("mesh shape must be a list of three integers"))?;
    match items.len() {
        n if n < 3 => Err(value_error(format!(
            "not enough values to unpack (expected 3, got {n})"
        ))),
        3 => Ok([
            integer(&items[0], "mesh shape")?,
            integer(&items[1], "mesh shape")?,
            integer(&items[2], "mesh shape")?,
        ]),
        _ => Err(value_error("too many values to unpack (expected 3)")),
    }
}

fn object(pairs: &[(&str, i128)]) -> Map<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), int_value(*v)))
        .collect()
}

struct Counts {
    ne: i128,
    nh: i128,
    lanes: i128,
    scalar: i128,
    complex_bytes: i128,
    steps: i128,
    shape_sum: i128,
}

/// YeeCudaStencil plus inherited YeeCuda buffers for one committed Direct
/// route: phase totals (with a 5% plus 64 KiB allocator margin) and breakdown.
/// Named phase byte totals in reference order.
type Phases = Vec<(&'static str, i128)>;

fn stencil_device_plan(
    case: &Map<String, Value>,
    ex: Option<&Map<String, Value>>,
    c: &Counts,
) -> Result<(Phases, Value), AnalysisError> {
    let chunk = match ex.and_then(|e| e.get("chunk_size")) {
        None => 64,
        Some(v) => match PyNum::from_value(v) {
            Some(PyNum::Int(i)) if !v.is_boolean() && (1..=256).contains(&i) => i,
            _ => return Err(value_error("Stencil chunk size outside 1..256")),
        },
    };
    let nm = length(case.get("monitor_e_indices"))?;
    let nf = length(case.get("frequencies_hz"))?;
    let (ne, nh, lanes, scalar, cb, steps) =
        (c.ne, c.nh, c.lanes, c.scalar, c.complex_bytes, c.steps);
    let state = (ne + nh) * lanes * scalar;
    let operator = (3 * ne + nh + c.shape_sum) * scalar + 31 * 4;
    let workspace = (3 * ne + nh) * lanes * scalar + chunk * lanes * scalar;
    let uploaded = (ne + steps) * lanes * scalar;
    let dft = nm * nf * lanes * cb;
    let record_history = truthy(ex.and_then(|e| e.get("record_history")));
    let history = if record_history {
        steps * nm * lanes * scalar
    } else {
        0
    };
    let mut monitors = nm * 8 + nm * scalar + nm * lanes * scalar + dft + chunk * nf * cb;
    if history != 0 {
        monitors += history + chunk * nm * lanes * scalar;
    }
    let largest = [ne, nh, steps]
        .into_iter()
        .reduce(|a, b| if b > a { b } else { a })
        .unwrap_or(0);
    let first = largest * lanes * (scalar + 3);
    let second = nm * nf * lanes * (2 * scalar + 5);
    let finite = (if second > first { second } else { first }) + 16;
    let live = operator + state + workspace + uploaded + monitors;
    let graph = ex
        .and_then(|e| e.get("cuda_graph"))
        .is_none_or(|v| truthy(Some(v)));
    let capture_backup = if graph && chunk.min(steps) > 1 {
        state + dft
    } else {
        0
    };
    let arrays = [
        ("prepare", operator + 4 * ne * scalar),
        ("capture", live + capture_backup),
        ("execute", live + finite),
        ("download", live),
    ];
    let phases = arrays
        .iter()
        .map(|&(name, v)| (name, v + (v + 19).div_euclid(20) + 64 * 1024))
        .collect();
    let mut breakdown = object(&[
        ("operator_bytes", operator),
        ("field_bytes", state),
        ("chunk_workspace_bytes", workspace),
        ("uploaded_source_bytes", uploaded),
        ("monitor_bytes", monitors),
        ("history_bytes", history),
        ("capture_backup_bytes", capture_backup),
        ("finite_check_scratch_bytes", finite),
    ]);
    breakdown.insert("allocator_margin_fraction".into(), json!(0.05));
    breakdown.insert("allocator_fixed_margin_bytes".into(), int_value(64 * 1024));
    breakdown.insert("array_phase_bytes".into(), Value::Object(object(&arrays)));
    Ok((phases, Value::Object(breakdown)))
}

/// Plan before allocation; the default CSR route includes a possible sparse
/// fallback. `cuda_route = "stencil"` is an explicit commitment to
/// YeeCudaStencil Direct, with no fallback. Returns the plan record, or a
/// `MemoryError` carrying the plan when a host, device or storage cap is
/// exceeded.
pub fn plan_case_memory(
    case: &Value,
    mode: &str,
    cuda_route: &str,
) -> Result<Value, AnalysisError> {
    if !matches!(mode, "direct" | "hybrid" | "hybrid_response" | "adaptive") {
        return Err(value_error("Unknown memory-planned representation"));
    }
    if !matches!(cuda_route, "csr" | "stencil") {
        return Err(value_error("Unknown memory-planned CUDA route"));
    }
    let case = dict(case, "case")?;
    let ex = sub_dict(case, "execution")?;
    let ex_get = |name: &str| ex.and_then(|e| e.get(name));
    let device_is_cuda = match ex_get("device") {
        None => false,
        v => is_str(v, "cuda"),
    };
    if cuda_route == "stencil" {
        let precision = ex_get("precision");
        let float32 = precision.is_none() || is_str(precision, "float32");
        let spectral = ex_get("spectral_precision");
        let spectral_is = |text: &str| match spectral {
            None => (float32 && text == "complex64") || (!float32 && text == "complex128"),
            s => is_str(s, text),
        };
        let unsupported = !device_is_cuda
            || mode != "direct"
            || {
                let mesh = dict(key(case, "mesh")?, "mesh")?;
                let boundary = mesh.get("boundary");
                !(boundary.is_none() || is_str(boundary, "pec") || is_str(boundary, "periodic"))
            }
            || !((float32 && spectral_is("complex64"))
                || (is_str(precision, "float64") && spectral_is("complex128")));
        if unsupported {
            return Err(value_error(
                "Stencil memory plan requires Direct CUDA, PEC/periodic and matching field/spectral precision",
            ));
        }
    }
    let limits = match ex_get("memory_limits") {
        None => None,
        Some(v) => Some(dict(v, "memory_limits")?),
    };
    let host_limit = limit(limits, "host_bytes", HOST_CAP)?;
    let device_limit = limit(limits, "device_bytes", DEVICE_CAP)?;
    let storage_limit = limit(limits, "storage_bytes", STORAGE_CAP)?;
    let mesh = dict(key(case, "mesh")?, "mesh")?;
    let shape = shape_of(mesh)?;
    let boundary = if is_str(mesh.get("boundary"), "periodic") {
        "periodic"
    } else {
        "pec"
    };
    let (ne, nh) = state_counts(shape, boundary);
    let source_count = length(case.get("sources"))?;
    let lanes = if source_count > 1 { source_count } else { 1 };
    let monitors = length(case.get("monitor_e_indices"))?;
    let frequencies = length(case.get("frequencies_hz"))?;
    let precision_value = ex_get("precision")
        .cloned()
        .unwrap_or_else(|| json!("float32"));
    let scalar: i128 = if precision_value.as_str() == Some("float32") {
        4
    } else {
        8
    };
    let complex64 = match ex_get("spectral_precision") {
        None => scalar == 4,
        v => is_str(v, "complex64"),
    };
    let complex_bytes: i128 = if complex64 { 8 } else { 16 };
    let nnz = 4 * ne; // each independent Yee E edge touches at most four H faces
    let csr = nnz * (8 + 8) + (ne + nh + 2) * 8; // FP64 geometry operator and indexing
    let mesh_arrays = (ne + nh) * 64 + ne * 24; // metrics, coordinates, component maps, loss
    let state = (ne + nh) * lanes * scalar;
    let source = ne * lanes * scalar;
    let steps = integer(key(case, "steps")?, "steps")?;
    let pulses = steps * lanes * scalar * 2;
    let dft = monitors * frequencies * lanes * complex_bytes;
    let record_history = truthy(ex_get("record_history"));
    let history = if record_history {
        steps * monitors * lanes * scalar
    } else {
        0
    };
    let observation_scratch = monitors * lanes * scalar * 2 + frequencies * 16 + monitors * 24;
    let local = if mode != "direct" {
        let implicit = length(case.get("implicit_e_indices"))?;
        let requested = if implicit != 0 { implicit } else { 512 };
        if requested < ne - 1 {
            requested
        } else {
            ne - 1
        }
    } else {
        0
    };
    let touched_h = if 4 * local < nh { 4 * local } else { nh };
    let rank = local;
    let local_dense = (10 * local * local + touched_h * rank * 2) * scalar;
    let response = matches!(mode, "hybrid_response" | "adaptive");
    let reduction = if response {
        (local * 512 * lanes.min(8) * 3 + local * local * 4) * 8
    } else {
        0
    };
    let alternatives: i128 = if mode == "adaptive" { 3 } else { 1 };
    let mut retained_operators =
        csr + mesh_arrays + alternatives * (csr * 2 + ne * scalar * 2 + local_dense);
    retained_operators += alternatives * (csr + mesh_arrays + state + source + pulses);
    let mut qualification = 4 * csr + mesh_arrays + state * 8 + source * 4 + dft * 4;
    if response {
        qualification += local_dense + csr * 2;
    }
    let mut electric_inputs = 0;
    for s in case
        .get("sources")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice)
    {
        let s = dict(s, "source")?;
        let count = match s.get("electric_indices") {
            None => 1,
            v => length(v)?,
        };
        electric_inputs += count * 80;
    }
    let mut input_objects = (monitors + frequencies) * 40 + electric_inputs;
    let initialization = sub_dict(case, "initialization")?;
    if is_str(initialization.and_then(|i| i.get("kind")), "arrays") {
        input_objects += (ne + nh) * lanes * 40 + (ne + nh) * 64;
    }
    let output_format = ex_get("output_format")
        .cloned()
        .unwrap_or_else(|| json!("arrays"));
    let mut output = if output_format.as_str() == Some("arrays") {
        state
    } else {
        0
    };
    if output_format.as_str() == Some("json") {
        output = (ne + nh) * lanes * 40 + (ne + nh) * 64;
    }
    output += dft * 2 + history; // binary serialization/download staging
    let checkpoint = state * 2 + dft * 2 + history;
    // Process baseline plus, on CUDA, the Torch runtime and driver-context host mirror.
    let host_overhead = 512 * MIB + if device_is_cuda { 768 * MIB } else { 0 };
    let host_base = host_overhead
        + input_objects * (3 + alternatives)
        + retained_operators
        + state
        + source
        + pulses;
    let mesh_build =
        host_overhead + input_objects * 2 + (ne + nh) * 384 + nnz * 144 + csr * 3 + mesh_arrays;
    let mut host_phases = vec![
        ("mesh_build", mesh_build),
        (
            "prepare_and_qualify",
            host_base + reduction + qualification + state * 3 + dft * 4 + observation_scratch,
        ),
        (
            "execute",
            host_base + state * 4 + dft + history + observation_scratch,
        ),
        (
            "checkpoint_and_export",
            host_base + state * 3 + dft + history + checkpoint + output,
        ),
    ];
    let mut device_phases: Vec<(&str, i128)> = vec![
        ("prepare", 0),
        ("capture", 0),
        ("execute", 0),
        ("download", 0),
    ];
    let mut device_operator: Vec<(&str, i128)> = Vec::new();
    let mut device_overhead = 0;
    let mut module_allowance = 0;
    let mut stencil_breakdown = Value::Null;
    let mut graph = 0;
    if device_is_cuda {
        device_overhead = 512 * MIB;
        let gpu_csr = 2 * (nnz * (8 + scalar) + ((if nh > ne { nh } else { ne }) + 1) * 8);
        let shape_sum: i128 = shape.iter().sum();
        let gpu_stencil_operator = (3 * ne + nh + shape_sum) * scalar + 31 * 4;
        let live = gpu_csr
            + state * 2
            + source
            + pulses
            + ne * scalar * 4
            + dft
            + history
            + observation_scratch;
        if ex_get("cuda_graph").is_none_or(|v| truthy(Some(v))) {
            let chunk = match ex_get("chunk_size") {
                None => 64,
                Some(v) => match PyNum::from_value(v) {
                    Some(PyNum::Int(i)) if !v.is_boolean() => i,
                    // The stencil plan refuses every non-integer chunk below.
                    _ if cuda_route == "stencil" => {
                        return Err(value_error("Stencil chunk size outside 1..256"));
                    }
                    _ => return Err(type_error("execution.chunk_size must be an integer")),
                },
            };
            graph = 2 * (live + chunk * 256 * 1024 + 16 * MIB);
        }
        device_phases = vec![
            ("prepare", device_overhead + live + state * 2 + gpu_csr),
            ("capture", device_overhead + live + graph + state * 4 + dft),
            ("execute", device_overhead + live + graph + state * 3),
            ("download", device_overhead + live + graph + state),
        ];
        host_phases[1].1 += gpu_csr + state * 2 + dft;
        host_phases[3].1 += state + dft + history;
        if cuda_route == "stencil" {
            let counts = Counts {
                ne,
                nh,
                lanes,
                scalar,
                complex_bytes,
                steps,
                shape_sum,
            };
            let (array_phases, breakdown) = stencil_device_plan(case, ex, &counts)?;
            stencil_breakdown = breakdown;
            // NVRTC kernels and graph metadata use driver-owned memory.
            module_allowance = 16 * MIB;
            device_phases = array_phases
                .into_iter()
                .map(|(name, v)| (name, v + device_overhead + module_allowance))
                .collect();
            graph = 0;
        }
        device_operator = vec![
            ("stencil_operator_bytes", gpu_stencil_operator),
            ("sparse_operator_bytes", gpu_csr),
        ];
    }
    let storage = state + dft + history + checkpoint;
    let host_peak = host_phases.iter().map(|p| p.1).max().unwrap_or(0);
    let device_peak = device_phases.iter().map(|p| p.1).max().unwrap_or(0);
    let mut device_record = object(&device_phases);
    device_record.extend(object(&device_operator));
    let mut plan = object(&[
        ("electric_states", ne),
        ("magnetic_states", nh),
        ("source_lanes", lanes),
        ("field_scalar_bytes", scalar),
        ("spectral_scalar_bytes", complex_bytes),
        ("spectral_accumulator_bytes", dft),
        ("local_dense_workspace_bytes", local_dense),
        ("local_touched_h_upper_bound", touched_h),
        ("retained_alternative_count", alternatives),
        ("graph_private_allowance_bytes", graph),
        ("host_peak_bytes", host_peak),
        ("device_peak_bytes", device_peak),
        (
            "device_allocator_peak_estimate_bytes",
            device_peak - device_overhead - module_allowance,
        ),
        ("storage_bytes", storage),
        ("host_process_allowance_bytes", host_overhead),
        ("device_context_allowance_bytes", device_overhead),
        ("device_module_allowance_bytes", module_allowance),
    ]);
    plan.insert("schema".into(), json!(SCHEMA));
    plan.insert("mode".into(), json!(mode));
    plan.insert("cuda_route".into(), json!(cuda_route));
    plan.insert("field_precision".into(), precision_value);
    plan.insert(
        "host_phase_bytes".into(),
        Value::Object(object(&host_phases)),
    );
    plan.insert("device_phase_bytes".into(), Value::Object(device_record));
    plan.insert("host_limit_bytes".into(), host_limit.to_value());
    plan.insert("device_limit_bytes".into(), device_limit.to_value());
    plan.insert("storage_limit_bytes".into(), storage_limit.to_value());
    plan.insert("stencil_allocation_breakdown".into(), stencil_breakdown);
    plan.insert("scope".into(), json!(SCOPE));
    plan.insert("output_format".into(), output_format);
    plan.insert("observation_broadcast_allowed".into(), json!(false));
    let mut failures = Vec::new();
    for (name, peak, cap) in [
        ("host", host_peak, host_limit),
        ("device", device_peak, device_limit),
    ] {
        if cap.lt(PyNum::Int(peak)) {
            failures.push(format!(
                "{name} estimated peak {peak} exceeds cap {}",
                cap.repr()
            ));
        }
    }
    if storage_limit.lt(PyNum::Int(storage)) {
        failures.push(format!(
            "output/checkpoint storage {storage} exceeds cap {}",
            storage_limit.repr()
        ));
    }
    let plan = Value::Object(plan);
    if !failures.is_empty() {
        let mut error = AnalysisError::new(
            ErrorKind::Memory,
            format!(
                "Whole-job memory admission rejected before mesh allocation: {}",
                failures.join("; ")
            ),
        );
        error.memory_plan = Some(Box::new(plan));
        return Err(error);
    }
    Ok(plan)
}
