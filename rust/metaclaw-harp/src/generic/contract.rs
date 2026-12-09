//! Dependency-free admission of separately identified HARP passive jobs
//! (`metaclaw_core/harp_contract.py`). This validates a discrete experiment;
//! it does not qualify an arbitrary die, material, port or partition.
//! Checks run in the Python order so the first refusal reason matches.
use super::error::{GenericError, GenericResult};
use serde_json::{Map, Value, json};

pub const BACKEND_ID: &str = "harp_v1";
pub const DISPLAY_NAME: &str = "MetaHz HARP";
pub const TECHNICAL_NAME: &str = "Hybrid Adaptive Response Propagation";
pub const MODES: [&str; 4] = ["direct", "hybrid", "hybrid_response", "adaptive"];
pub const CASE_SCHEMA: &str = "metahz.harp-case/1";
pub const RESULT_SCHEMA: &str = "metahz.harp-passive-result/1";
pub const CHECKPOINT_SCHEMA: &str = "metahz.harp-checkpoint/1";
pub const IMPLEMENTATION_REVISION: &str = "harp-production-correction-20260922-v1";

const GIB: u64 = 1024 * 1024 * 1024;

fn err(message: impl Into<String>) -> GenericError {
    GenericError::value(message)
}

/// Python `type(x) in (int, float)` and finite (JSON numbers are finite).
fn finite(value: &Value, name: &str, positive: bool) -> GenericResult<f64> {
    let x = value.as_f64().filter(|_| value.is_number());
    match x {
        Some(x) if x.is_finite() && (!positive || x > 0.) => Ok(x),
        _ => Err(err(format!(
            "{name} requires a finite{} number",
            if positive { " positive" } else { "" }
        ))),
    }
}

/// Python `type(x) is int`.
pub fn integer(value: &Value) -> Option<i64> {
    if value.is_i64() || value.is_u64() {
        value.as_i64()
    } else {
        None
    }
}

fn keys<'a>(
    value: &'a Value,
    required: &[&str],
    optional: &[&str],
    name: &str,
) -> GenericResult<&'a Map<String, Value>> {
    let object = value
        .as_object()
        .ok_or_else(|| err(format!("{name} has missing or unknown fields")))?;
    if required.iter().any(|k| !object.contains_key(*k))
        || object
            .keys()
            .any(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
    {
        return Err(err(format!("{name} has missing or unknown fields")));
    }
    Ok(object)
}

fn waveform(value: &Value) -> GenericResult<()> {
    let w = keys(value, &["kind", "center_s", "width_s"], &[], "Waveform")?;
    if w["kind"] != json!("gaussian") {
        return Err(err("Unsupported source waveform"));
    }
    finite(&w["center_s"], "Pulse center", false)?;
    finite(&w["width_s"], "Pulse width", true)?;
    Ok(())
}

fn valid_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 128
        && bytes[0].is_ascii_alphabetic()
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// Independent staggered state counts for a validated shape.
pub fn state_counts(shape: [usize; 3], periodic: bool) -> (usize, usize) {
    let [x, y, z] = shape;
    if periodic {
        (3 * x * y * z, 3 * x * y * z)
    } else {
        (
            x * (y - 1) * (z - 1) + (x - 1) * y * (z - 1) + (x - 1) * (y - 1) * z,
            (x + 1) * y * z + x * (y + 1) * z + x * y * (z + 1),
        )
    }
}

/// `validate_case`: returns the case with execution defaults filled.
pub fn validate_case(value: &Value) -> GenericResult<Value> {
    let optional = [
        "family",
        "revision",
        "physical_scope",
        "qualification_scope",
        "accuracy",
        "frequencies_hz",
        "sources",
        "waveform",
        "implicit_e_indices",
        "monitor_e_indices",
        "initialization",
        "expected_reuses",
        "observations",
        "status",
        "reason",
        "calibration",
        "reference",
        "legal_edits",
        "materials",
        "admission",
        "notes",
        "comparison",
        "execution",
    ];
    let case = keys(
        value,
        &["schema", "id", "mesh", "dt_s", "steps"],
        &optional,
        "HARP case",
    )?;
    for key in ["materials", "observations"] {
        if let Some(v) = case.get(key) {
            let empty = v.is_null()
                || v.as_object().is_some_and(Map::is_empty)
                || v.as_array().is_some_and(Vec::is_empty);
            if !empty {
                return Err(err(format!(
                    "{key} is not implemented in this discrete case schema; use mesh coefficients and monitor_e_indices"
                )));
            }
        }
    }
    if case["schema"] != json!(CASE_SCHEMA) {
        return Err(err("Unsupported HARP case schema"));
    }
    if !case["id"].as_str().is_some_and(valid_id) {
        return Err(err("Invalid case identifier"));
    }
    let mesh = keys(
        &case["mesh"],
        &["shape", "spacing_m"],
        &["epsilon_r", "mu_r", "conductivity_s_m", "boundary"],
        "Mesh",
    )?;
    let shape_values = mesh["shape"].as_array().filter(|s| s.len() == 3);
    let mut shape = [0usize; 3];
    match shape_values {
        Some(s) if s.iter().all(|x| integer(x).is_some_and(|v| v >= 2)) => {
            for (a, x) in s.iter().enumerate() {
                shape[a] = integer(x).unwrap_or(0) as usize;
            }
        }
        _ => return Err(err("Mesh shape requires three integers >=2")),
    }
    if shape
        .iter()
        .try_fold(1usize, |p, &n| p.checked_mul(n))
        .is_none_or(|p| p > 250_000)
    {
        return Err(err("Mesh exceeds admitted bounded HARP cell count"));
    }
    let spacing = mesh["spacing_m"]
        .as_array()
        .filter(|s| s.len() == 3)
        .ok_or_else(|| err("Three metric axes required"))?;
    for (n, axis) in shape.iter().zip(spacing) {
        if let Some(widths) = axis.as_array() {
            if widths.len() != *n {
                return Err(err("Metric axis must contain one width per cell"));
            }
            for v in widths {
                finite(v, "Cell width", true)?;
            }
        } else {
            finite(axis, "Cell width", true)?;
        }
    }
    let boundary = mesh.get("boundary").cloned().unwrap_or(json!("pec"));
    if boundary != json!("pec") && boundary != json!("periodic") {
        return Err(err(
            "This revision admits PEC and periodic boundaries only; absorbing boundary unqualified",
        ));
    }
    let (ne, nh) = state_counts(shape, boundary == json!("periodic"));
    for key in ["epsilon_r", "mu_r", "conductivity_s_m"] {
        if let Some(item) = mesh.get(key) {
            let values: Vec<&Value> = match item.as_array() {
                Some(list) => {
                    if list.len() != if key == "mu_r" { nh } else { ne } {
                        return Err(err(format!(
                            "{key} array must match the independent staggered states"
                        )));
                    }
                    list.iter().collect()
                }
                None => vec![item],
            };
            for v in values {
                let x = finite(v, key, key != "conductivity_s_m")?;
                if key == "conductivity_s_m" && x < 0. {
                    return Err(err("Negative conductivity is not passive"));
                }
            }
        }
    }
    finite(&case["dt_s"], "dt_s", true)?;
    if !integer(&case["steps"]).is_some_and(|s| (1..=200_000).contains(&s)) {
        return Err(err("Steps outside finite admitted range 1..200000"));
    }
    for key in ["implicit_e_indices", "monitor_e_indices"] {
        if let Some(v) = case.get(key) {
            let list = v.as_array().filter(|l| l.len() <= ne).ok_or_else(|| {
                err(format!(
                    "{key} requires bounded independent electric indices"
                ))
            })?;
            let mut seen = std::collections::BTreeSet::new();
            let mut duplicate = false;
            for i in list {
                match integer(i) {
                    Some(x) if x >= 0 && (x as usize) < ne => duplicate |= !seen.insert(x),
                    _ => {
                        return Err(err(format!(
                            "{key} requires bounded independent electric indices"
                        )));
                    }
                }
            }
            if duplicate {
                return Err(err("Duplicate state index"));
            }
        }
    }
    let empty = Vec::new();
    let sources = match case.get("sources") {
        None => &empty,
        Some(v) => v
            .as_array()
            .filter(|s| s.len() <= 32)
            .ok_or_else(|| err("Sources require a list of at most 32 independent directions"))?,
    };
    for source in sources {
        if source
            .as_object()
            .is_some_and(|o| o.contains_key("electric_indices"))
        {
            let s = keys(
                source,
                &["electric_indices", "amplitudes"],
                &["waveform"],
                "Distributed source",
            )?;
            let indices = s["electric_indices"].as_array();
            let amplitudes = s["amplitudes"].as_array();
            let ok = match (indices, amplitudes) {
                (Some(ii), Some(aa)) => {
                    let parsed: Option<Vec<i64>> = ii.iter().map(integer).collect();
                    match parsed {
                        Some(p) => {
                            !p.is_empty()
                                && p.len() <= ne
                                && p.iter().all(|&x| x >= 0 && (x as usize) < ne)
                                && p.windows(2).all(|w| w[0] < w[1])
                                && aa.len() == p.len()
                        }
                        None => false,
                    }
                }
                _ => false,
            };
            if !ok {
                return Err(err(
                    "Distributed source needs ordered indices and matched amplitudes",
                ));
            }
            for a in amplitudes.unwrap_or(&empty) {
                finite(a, "Source amplitude", false)?;
            }
        } else {
            let s = keys(
                source,
                &["electric_index", "amplitude"],
                &["waveform"],
                "Source",
            )?;
            if !integer(&s["electric_index"]).is_some_and(|x| x >= 0 && (x as usize) < ne) {
                return Err(err("Invalid source index"));
            }
            finite(&s["amplitude"], "Source amplitude", false)?;
        }
        if let Some(w) = source.get("waveform") {
            waveform(w)?;
        }
    }
    let frequencies = match case.get("frequencies_hz") {
        None => &empty,
        Some(v) => v
            .as_array()
            .filter(|f| f.len() <= 256)
            .ok_or_else(|| err("Bounded frequency list required"))?,
    };
    let mut parsed = Vec::new();
    for x in frequencies {
        parsed.push(finite(x, "Frequency", true)?);
    }
    if parsed.windows(2).any(|w| w[0] >= w[1]) {
        return Err(err("Unique ordered frequencies required"));
    }
    let zero_init = json!({"kind": "zero"});
    let init_value = case.get("initialization").unwrap_or(&zero_init);
    let init = keys(
        init_value,
        &["kind"],
        &["amplitude_v_m", "e", "h", "magnetic"],
        "Initialization",
    )?;
    let magnetic = init
        .get("magnetic")
        .cloned()
        .unwrap_or(json!("staggered_zero"));
    let kind = init["kind"].clone();
    if (magnetic != json!("staggered_zero") && magnetic != json!("staggered_arrays"))
        || (magnetic == json!("staggered_arrays") && kind != json!("arrays"))
    {
        return Err(err(
            "Explicit staggered H arrays require arrays initialization; other initializers require staggered_zero",
        ));
    }
    if !["zero", "pec_tm110", "arrays"]
        .iter()
        .any(|k| kind == json!(k))
    {
        return Err(err("Unsupported initialization"));
    }
    if let Some(a) = init.get("amplitude_v_m") {
        finite(a, "Initial amplitude", false)?;
    }
    if kind == json!("arrays") {
        let lanes = sources.len().max(1);
        if (ne + nh) * lanes > 8 * 1024 * 1024 {
            return Err(err(
                "Initial arrays exceed the bounded 8-million-value admission",
            ));
        }
        for (field, count) in [("e", ne), ("h", nh)] {
            let rows = init.get(field).and_then(Value::as_array);
            let ok = rows.is_some_and(|r| {
                r.len() == count
                    && r.iter()
                        .all(|row| row.as_array().is_some_and(|x| x.len() == lanes))
            });
            if !ok {
                return Err(err(
                    "Initial arrays must match independent staggered state and source dimensions",
                ));
            }
            for row in rows.unwrap_or(&empty) {
                for item in row.as_array().unwrap_or(&empty) {
                    finite(item, "Initial array value", false)?;
                }
            }
        }
        if magnetic == json!("staggered_zero")
            && init["h"]
                .as_array()
                .unwrap_or(&empty)
                .iter()
                .flat_map(|row| row.as_array().unwrap_or(&empty).iter())
                .any(|x| x.as_f64() != Some(0.))
        {
            return Err(err(
                "Nonzero H at -dt/2 requires explicit magnetic=staggered_arrays",
            ));
        }
    } else if init.contains_key("e") || init.contains_key("h") {
        return Err(err("Explicit state arrays require arrays initialization"));
    }
    if let Some(w) = case.get("waveform") {
        waveform(w)?;
    }
    if sources.iter().any(|s| s.get("waveform").is_none()) && case.get("waveform").is_none() {
        return Err(err(
            "Driven case requires explicit waveform for every source",
        ));
    }
    if let Some(r) = case.get("expected_reuses")
        && !integer(r).is_some_and(|x| x >= 1)
    {
        return Err(err("Positive integral expected reuse count required"));
    }
    let default_execution = json!({"device": "cpu", "precision": "float32"});
    let execution_value = case.get("execution").unwrap_or(&default_execution);
    let execution = keys(
        execution_value,
        &["device", "precision"],
        &[
            "chunk_size",
            "cuda_graph",
            "spectral_precision",
            "output_format",
            "record_history",
            "memory_limits",
            "evidence_reuse",
            "evidence_store",
            "cuda_kernel",
        ],
        "Execution",
    )?;
    if execution
        .get("evidence_reuse")
        .is_some_and(|v| !v.is_boolean())
    {
        return Err(err("evidence_reuse must be boolean"));
    }
    if execution
        .get("evidence_store")
        .is_some_and(|v| !v.as_str().is_some_and(|s| !s.trim().is_empty()))
    {
        return Err(err("evidence_store must be a non-empty directory path"));
    }
    let cuda_kernel = execution
        .get("cuda_kernel")
        .cloned()
        .unwrap_or(json!("stencil"));
    if cuda_kernel != json!("stencil") && cuda_kernel != json!("sparse") {
        return Err(err(
            "cuda_kernel must be the owned stencil or the sparse composition",
        ));
    }
    let device = &execution["device"];
    let precision = &execution["precision"];
    if (device != &json!("cpu") && device != &json!("cuda"))
        || (precision != &json!("float32") && precision != &json!("float64"))
    {
        return Err(err("Unsupported execution device or precision"));
    }
    if let Some(c) = execution.get("chunk_size")
        && !integer(c).is_some_and(|x| (1..=256).contains(&x))
    {
        return Err(err("Bounded execution chunk size must be in 1..256"));
    }
    for name in ["cuda_graph", "record_history"] {
        if execution.get(name).is_some_and(|v| !v.is_boolean()) {
            return Err(err(format!("{name} must be boolean")));
        }
    }
    if let Some(s) = execution.get("spectral_precision")
        && s != &json!("complex64")
        && s != &json!("complex128")
    {
        return Err(err(
            "Spectral precision must be explicitly complex64 or complex128",
        ));
    }
    if let Some(f) = execution.get("output_format")
        && !["arrays", "json", "none"].iter().any(|k| f == &json!(k))
    {
        return Err(err("Unknown requested field output format"));
    }
    let empty_limits = json!({});
    let limits = keys(
        execution.get("memory_limits").unwrap_or(&empty_limits),
        &[],
        &["host_bytes", "device_bytes", "storage_bytes"],
        "Memory limits",
    )?;
    for (name, amount) in limits {
        let cap = if name == "storage_bytes" {
            4 * GIB
        } else {
            8 * GIB
        } as i64;
        if !integer(amount).is_some_and(|x| x > 0 && x <= cap) {
            return Err(err("Memory limit exceeds whole-job admission cap"));
        }
    }
    let mut result = value.clone();
    let mut exec = execution.clone();
    let default_spectral = if precision == &json!("float32") {
        "complex64"
    } else {
        "complex128"
    };
    for (k, v) in [
        ("spectral_precision", json!(default_spectral)),
        ("chunk_size", json!(64)),
        ("cuda_graph", json!(true)),
        ("output_format", json!("arrays")),
        ("record_history", json!(false)),
        ("evidence_reuse", json!(true)),
        ("cuda_kernel", json!("stencil")),
    ] {
        exec.entry(k).or_insert(v);
    }
    result["execution"] = Value::Object(exec);
    Ok(result)
}

/// Electric indices of a validated case list (empty when absent).
pub fn index_list(case: &Value, key: &str) -> Vec<usize> {
    case.get(key)
        .and_then(Value::as_array)
        .map(|l| {
            l.iter()
                .filter_map(Value::as_u64)
                .map(|x| x as usize)
                .collect()
        })
        .unwrap_or_default()
}

/// FP64 list of a validated case (empty when absent).
pub fn f64_list(case: &Value, key: &str) -> Vec<f64> {
    case.get(key)
        .and_then(Value::as_array)
        .map(|l| l.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default()
}

/// Source count of a validated case.
pub fn source_count(case: &Value) -> usize {
    case.get("sources")
        .and_then(Value::as_array)
        .map_or(0, Vec::len)
}

/// `case['execution'][key]` of a validated case.
pub fn execution<'a>(case: &'a Value, key: &str) -> &'a Value {
    &case["execution"][key]
}
