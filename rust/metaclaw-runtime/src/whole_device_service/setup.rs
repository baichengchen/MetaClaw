//! Read-only deployment admission used by saved setup. It never opens a service,
//! creates a namespace, starts a worker, trains a basis or performs a solve.
use super::*;

pub(crate) fn family_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id.as_bytes()[0].is_ascii_alphanumeric()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
}

pub fn validate_configuration(config: &Config) -> Result<Value> {
    if !config.root.is_absolute() || config.families.is_empty() || config.families.len() > 8 {
        return Err("Explicit absolute root and 1..8 families required".into());
    }
    before_create(&config.root)?;
    for path in [&config.worker]
        .into_iter()
        .chain(config.finite_window_worker.iter())
        .chain(config.finite_window_family_worker.iter())
    {
        checked(path)?;
        if !path.is_absolute() || !path.is_file() {
            return Err("Packaged worker is unavailable".into());
        }
    }
    if let Some(cuda) = &config.finite_window_family_cuda {
        cuda.validate()?;
    }
    let mut rows = Vec::new();
    for (id, path) in &config.families {
        if !family_id(id) || !path.is_absolute() {
            return Err("Bounded family identity and absolute deployment path required".into());
        }
        let c = worker::read_configuration(path)?;
        let limits = c["limits"]
            .as_object()
            .ok_or("Explicit resource limits required")?;
        let mut bytes = 0u64;
        for (key, value) in limits {
            if key.ends_with("_bytes") {
                let n = value
                    .as_u64()
                    .filter(|n| *n > 0 && *n <= 4u64 << 30)
                    .ok_or("Invalid deployment byte limit")?;
                bytes = bytes.checked_add(n).ok_or("Deployment budget overflow")?;
            }
        }
        if bytes == 0 || bytes > 16u64 << 30 {
            return Err("Deployment resource limits exceed setup admission".into());
        }
        for key in ["query_seconds", "session_seconds"] {
            metaclaw_harp::whole_device::protocol::seconds(&c["limits"], key)?;
        }
        for key in ["model_path", "bundle_path", "artifact_directory"] {
            if let Some(value) = c.get(key) {
                let p = Path::new(value.as_str().ok_or("Family artifact path must be text")?);
                if !p.is_absolute() {
                    return Err("Absolute family artifacts required".into());
                }
                checked(p)?;
            }
        }
        let description = if family::configured(&c) {
            if c["family_id"] != *id
                || (if c["device"] == "cuda" {
                    config.finite_window_family_cuda.is_none()
                } else {
                    config.finite_window_family_worker.is_none()
                })
            {
                return Err("Family identity or selected worker differs".into());
            }
            let d = family::catalogue(&c)?;
            family::settings(
                &json!({"query":c["query"],"settings":{
                "harp_mode":c["mode"],"reduction_implementation":c["reduction_implementation"]}}),
                &c,
            )?;
            d
        } else if window::configured(&c) {
            if c["family_id"] != *id || config.finite_window_worker.is_none() {
                return Err("Finite-window identity or selected worker differs".into());
            }
            let d = window::catalogue(&c)?;
            window::settings(
                &json!({"settings":{"harp_mode":"reduced","reduction_implementation":"whole_device_window"}}),
                &c,
            )?;
            d
        } else {
            if c["schema"] != "metaclaw.whole-device-worker-config/1"
                || c["artifact_binding"]["family_id"] != *id
            {
                return Err("Unknown family deployment or identity mismatch".into());
            }
            let d = catalog_entry(&c)?;
            settings(&json!({"settings":{}}), &c)?;
            d
        };
        rows.push(json!({"id":id,"deployment_path":path,"structurally_valid":true,"error":null,
            "kind":c["schema"],"resources":c["limits"],"description":description,
            "qualification_scope":"Original family data and declared bounds checked. Worker identity, complete operator admission, calibration/fallback and scientific qualification remain separate."}));
    }
    Ok(json!(rows))
}
