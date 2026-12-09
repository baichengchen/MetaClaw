//! Original finite-window family admission and output replay. No propagation,
//! qualification solve, or fallback occurs in the HTTP process.
use super::{Result, checked, keys};
use metaclaw_harp::whole_device::{
    original, preparation, protocol::size, window_evaluator, window_evidence, window_payload,
};
use serde_json::{Value, json};
use std::path::Path;
pub(super) fn configured(c: &Value) -> bool {
    c["schema"] == "metaclaw.finite-window-worker-config/1"
}
pub(super) fn catalogue(c: &Value) -> Result<Value> {
    if !configured(c)
        || c["mode"] != "reduced"
        || c["implementation"] != "whole_device_window"
        || c["device"] != "cpu"
        || c["precision"] != "float64"
    {
        return Err("unsupported original finite-window deployment route".into());
    }
    let l = &c["limits"];
    let path = |key: &str| -> Result<std::path::PathBuf> {
        let p = Path::new(c[key].as_str().ok_or("finite-window input path")?);
        if !p.is_absolute() {
            return Err("absolute finite-window deployment path required".into());
        }
        let p = p.canonicalize().map_err(|e| e.to_string())?;
        checked(&p)?;
        Ok(p)
    };
    let model = original::OriginalFamily::load(
        &path("model_path")?,
        c["family_id"].as_str().ok_or("family")?,
        original::Limits {
            maximum_file_bytes: size(l, "artifact_bytes", 1 << 20, 512 << 20)?,
            maximum_array_bytes: size(l, "array_bytes", 1 << 20, 512 << 20)?,
            model: preparation::Limits {
                maximum_owned_bytes: size(l, "model_workspace_bytes", 1 << 20, 512 << 20)?,
                ..preparation::Limits::default()
            },
        },
    )?;
    if model.coefficients().rank() > size(l, "maximum_rank", 1, 1024)? {
        return Err("catalogue model rank budget".into());
    }
    let evidence = window_evidence::WindowEvidence::load(&path("bundle_path")?, &model)?;
    if evidence.source().len() > size(l, "maximum_samples", 1, 1_000_000)? {
        return Err("catalogue finite-window sample budget".into());
    }
    Ok(window_evaluator::describe(&model, &evidence))
}
pub(super) fn settings(request: &Value, c: &Value) -> Result<f64> {
    let s = request
        .get("settings")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if !keys(
        &s,
        &[
            "seconds",
            "host_memory_bytes",
            "device_memory_bytes",
            "storage_bytes",
            "harp_mode",
            "reduction_implementation",
        ],
    ) || s["harp_mode"] != "reduced"
        || s["reduction_implementation"] != "whole_device_window"
    {
        return Err("finite-window supports only explicit reduced/whole_device_window; native/auto alternatives remain unavailable".into());
    }
    let maximum = c["limits"]["query_seconds"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0. && *v <= 3600.)
        .ok_or("configured query deadline")?;
    let seconds = s
        .get("seconds")
        .map_or(Some(maximum), Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0. && *v <= 3600.)
        .ok_or("finite-window request deadline")?;
    let workspace = [
        "array_bytes",
        "model_workspace_bytes",
        "window_workspace_bytes",
    ]
    .iter()
    .try_fold(0u64, |n, k| n.checked_add(c["limits"][k].as_u64()?))
    .ok_or("finite-window workspace bounds")?;
    for (key, minimum) in [
        ("host_memory_bytes", workspace),
        ("device_memory_bytes", 0),
        (
            "storage_bytes",
            c["limits"]["output_bytes"]
                .as_u64()
                .ok_or("output budget")?,
        ),
    ] {
        if s.get(key)
            .is_some_and(|v| v.as_u64().is_none_or(|n| n < minimum))
        {
            return Err(format!(
                "{key} smaller than configured finite-window allowance"
            ));
        }
    }
    Ok(seconds.min(maximum))
}
pub(super) fn verify_payload(
    output: &Path,
    query: &Value,
    result: &Value,
    delivery: &Value,
    c: &Value,
    description: &Value,
) -> Result<()> {
    window_evaluator::validate_admitted_result(query, result, description)?;
    let bytes = window_payload::verify(
        &output.join("payload.npz"),
        query,
        result,
        size(&c["limits"], "output_bytes", 16384, 1 << 30)?,
    )?;
    if delivery["schema"] != "metaclaw.finite-window-worker-delivery/1"
        || delivery["payload_file"] != "payload.npz"
        || delivery["payload_bytes"].as_u64() != Some(bytes as u64)
        || delivery["required_array_count"] != 8
        || delivery["full_grid_update_calls"] != 0
        || delivery["native_fallback_calls"] != 0
    {
        return Err("finite-window payload/delivery roster or size differs".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_auto_or_underbudget_requests_are_not_silently_reduced() {
        let config = json!({"limits":{"query_seconds":30.,"array_bytes":1<<20,"model_workspace_bytes":1<<20,"window_workspace_bytes":1<<20,"output_bytes":1<<20}});
        let request = json!({"settings":{"harp_mode":"reduced","reduction_implementation":"whole_device_window","seconds":20.}});
        assert_eq!(settings(&request, &config).unwrap(), 20.);
        for (key, v) in [
            ("harp_mode", json!("adaptive")),
            ("reduction_implementation", json!("auto")),
            ("device_memory_bytes", json!(-1)),
            ("host_memory_bytes", json!(1)),
        ] {
            let mut bad = request.clone();
            bad["settings"][key] = v;
            assert!(settings(&bad, &config).is_err());
        }
    }
}
