//! Read-only reopening of completed jobs in explicitly installed session storage.
//! An archive never becomes a live worker, active request or fresh evaluation.
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub(crate) const DURABLE_TIMING_ENDPOINT: &str = "all worker outputs and complete application job durably saved; timing receipt written afterward";

/// Written after the durable job save. Nullable phases have an explicit null
/// when the worker did not supply a measurement.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SceneTiming<'a> {
    pub accepted_to_verified_durable_s: f64,
    pub verified_durable_unix_ns: String,
    pub dispatch: Value,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    pub dispatch_to_terminal_received_s: Option<f64>,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    pub worker_through_delivery_readback_s: Option<f64>,
    pub result_verification_and_update_s: f64,
    pub durable_job_write_s: f64,
    // The original scene receipt predates the early verification phase.
    // Readback attaches the original JSON, preserving that absence.
    #[serde(default)]
    pub early_result_verification_s: f64,
    pub verification_scene_plan_s: f64,
    pub verification_prepare_forward_s: f64,
    pub verification_array_checks_s: f64,
    pub verification_validate_job_s: f64,
    pub endpoint: &'a str,
    pub scope: &'a str,
}

pub fn valid_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|c| c.is_ascii_hexdigit())
}

fn valid_timing(timing: &Value, job: &Value) -> bool {
    use serde::Deserialize;
    let seconds = |s: f64| s.is_finite() && s >= 0.;
    if timing["endpoint"] != DURABLE_TIMING_ENDPOINT
        || !timing["accepted_to_verified_durable_s"]
            .as_f64()
            .is_some_and(seconds)
    {
        return false;
    }
    // Bank and historical receipts contain only the endpoint and its total.
    if timing.as_object().is_some_and(|fields| fields.len() == 2) {
        return true;
    }
    let Ok(scene) = SceneTiming::deserialize(timing) else {
        return false;
    };
    scene.dispatch == job["application_dispatch_timing"]
        && !scene.scope.is_empty()
        && scene
            .verified_durable_unix_ns
            .bytes()
            .all(|b| b.is_ascii_digit())
        && scene.verified_durable_unix_ns.parse::<u128>().is_ok()
        && scene.dispatch_to_terminal_received_s.is_none_or(seconds)
        && scene.worker_through_delivery_readback_s.is_none_or(seconds)
        && [
            scene.result_verification_and_update_s,
            scene.durable_job_write_s,
            scene.early_result_verification_s,
            scene.verification_scene_plan_s,
            scene.verification_prepare_forward_s,
            scene.verification_array_checks_s,
            scene.verification_validate_job_s,
        ]
        .into_iter()
        .all(seconds)
}

/// Reattach the separately durable endpoint timing to its exact archived job.
/// Historical jobs without a timing receipt remain unavailable, never zero.
pub fn attach_timing(jobs: &Path, id: &str, job: &mut Value) -> Result<()> {
    if !valid_id(id) || job["id"] != id {
        return Err("timing owner mismatch".into());
    }
    let path = jobs.join(format!("{id}.timing.json"));
    let metadata = match fs::symlink_metadata(&path) {
        Ok(value) => value,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.len() > 4096 {
        return Err("timing receipt is not a bounded regular file".into());
    }
    let parent = fs::canonicalize(jobs)?;
    let path = fs::canonicalize(path)?;
    if path.parent() != Some(parent.as_path()) {
        return Err("timing path escaped its job owner".into());
    }
    let timing: Value = serde_json::from_slice(&fs::read(path)?)?;
    if !valid_timing(&timing, job)
        || job
            .get("application_timing")
            .is_some_and(|old| old != &timing)
    {
        return Err("timing receipt is invalid or conflicts with the archived job".into());
    }
    job["application_timing"] = timing;
    Ok(())
}
pub fn reopen(
    root: &Path,
    id: &str,
    models: &BTreeMap<String, Value>,
) -> Result<Option<(Value, PathBuf)>> {
    if !valid_id(id) {
        return Err("invalid archived job identity".into());
    }
    let root = fs::canonicalize(root)?;
    let mut found = None;
    let mut count = 0;
    for entry in fs::read_dir(&root)? {
        count += 1;
        if count > 4096 {
            return Err("session inventory exceeds bounded archive policy".into());
        }
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.strip_prefix("session-").is_some_and(valid_id) {
            continue;
        }
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let file = entry.path().join("jobs").join(format!("{id}.json"));
        if !file.is_file() {
            continue;
        }
        let file = fs::canonicalize(file)?;
        if !file.starts_with(&root) || fs::metadata(&file)?.len() > 2 * 1024 * 1024 {
            return Err("archive path or size refused".into());
        }
        let mut job: Value = serde_json::from_slice(&fs::read(&file)?)?;
        if job["id"] != id || job["status"] != "succeeded" {
            continue;
        }
        if !models
            .values()
            .any(|m| metaclaw_studio::model::same_data(&m["scene"], &job["scene"]))
        {
            return Err("archived scene is outside installed profile".into());
        }
        metaclaw_studio::model::validate_job(&job, None, Some(id))?;
        let output = fs::canonicalize(
            file.parent()
                .ok_or("archive parent absent")?
                .join("outputs")
                .join(id),
        )?;
        if !output.starts_with(&root) {
            return Err("archive output escaped installed storage".into());
        }
        let receipt_path = fs::canonicalize(output.join("RESULT.json"))?;
        if !receipt_path.starts_with(&output) || fs::metadata(&receipt_path)?.len() > 1024 * 1024 {
            return Err("archive receipt path or size refused".into());
        }
        let receipt: Value = serde_json::from_slice(&fs::read(receipt_path)?)?;
        if receipt["native_run_id"] != id
            || receipt["gpu_fence_verified"] != true
            || receipt["fresh_solve_performed"] != true
        {
            return Err("archive native ownership unavailable".into());
        }
        if found.is_some() {
            return Err("duplicate archived owner".into());
        }
        attach_timing(file.parent().ok_or("archive parent absent")?, id, &mut job)?;
        found = Some((job, output));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const ID: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn rejects_paths_before_any_file_access() {
        for id in ["../result", "", "1234567890123456789012345678901g"] {
            assert!(reopen(Path::new("missing"), id, &BTreeMap::new()).is_err());
        }
        assert!(valid_id("0123456789abcdef0123456789abcdef"));
    }
    fn timing_dir(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "metaclaw-timing-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        root
    }

    #[test]
    fn timing_reopens_exactly_and_invalid_receipts_are_not_silently_ignored() {
        let root = timing_dir("legacy");
        let id = ID;
        let mut job = json!({"id":id,"status":"succeeded"});
        attach_timing(&root, id, &mut job).unwrap();
        assert!(job.get("application_timing").is_none());
        let path = root.join(format!("{id}.timing.json"));
        let timing = json!({"accepted_to_verified_durable_s":2.5577077,"endpoint":"all worker outputs and complete application job durably saved; timing receipt written afterward"});
        fs::write(&path, timing.to_string()).unwrap();
        job["application_dispatch_timing"] = json!({"accepted_to_dispatch_s":0.19});
        attach_timing(&root, id, &mut job).unwrap();
        assert_eq!(job["application_timing"], timing);
        attach_timing(&root, id, &mut job).unwrap();
        for invalid in [
            json!({"accepted_to_verified_durable_s":-1,"endpoint":timing["endpoint"]}),
            json!({"accepted_to_verified_durable_s":4,"endpoint":timing["endpoint"]}),
            json!({"accepted_to_verified_durable_s":2.5577077,"endpoint":"kernel-only"}),
        ] {
            fs::write(&path, invalid.to_string()).unwrap();
            assert!(attach_timing(&root, id, &mut job).is_err());
        }
        fs::write(&path, vec![b' '; 4097]).unwrap();
        assert!(attach_timing(&root, id, &mut job).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn scene_timing_reopens_with_all_phases_and_exact_dispatch() {
        let root = timing_dir("scene");
        let id = ID;
        let path = root.join(format!("{id}.timing.json"));
        let dispatch = json!({"accepted_to_dispatch_s":0.195,"accepted_unix_ns":"1796544398745889500",
            "admission_s":0.0006,"dispatch_prepare_s":0.01,"worker_pid":87060,
            "worker_process_reused":false,"worker_send_s":0.0005,"worker_start_s":0.18,
            "scope":"host monotonic wall clock; worker_start includes handshake only when first started"});
        let saved = json!({"id":id,"status":"succeeded","application_dispatch_timing":dispatch});
        let scene_timing = json!({"accepted_to_verified_durable_s":2.3080997,"dispatch":dispatch,
            "dispatch_to_terminal_received_s":2.0965383,"durable_job_write_s":0.0089696,
            "early_result_verification_s":0.0,"endpoint":DURABLE_TIMING_ENDPOINT,
            "result_verification_and_update_s":0.0073573,"scope":"host monotonic wall clock",
            "verification_array_checks_s":0.0,"verification_prepare_forward_s":0.0,
            "verification_scene_plan_s":0.0,"verification_validate_job_s":0.000297,
            "verified_durable_unix_ns":"1796544401053968100","worker_through_delivery_readback_s":2.0948418});
        let mut before_early_verification = scene_timing.clone();
        before_early_verification
            .as_object_mut()
            .unwrap()
            .remove("early_result_verification_s");
        fs::write(&path, before_early_verification.to_string()).unwrap();
        let mut reopened = saved.clone();
        attach_timing(&root, id, &mut reopened).unwrap();
        assert_eq!(reopened["application_timing"], before_early_verification);
        for readback in [
            scene_timing["worker_through_delivery_readback_s"].clone(),
            Value::Null,
        ] {
            let mut receipt = scene_timing.clone();
            receipt["worker_through_delivery_readback_s"] = readback;
            fs::write(&path, receipt.to_string()).unwrap();
            let mut reopened = saved.clone();
            attach_timing(&root, id, &mut reopened).unwrap();
            assert_eq!(reopened["application_timing"], receipt);
            attach_timing(&root, id, &mut reopened).unwrap();
        }
        for (key, bad) in [
            ("dispatch", json!({"worker_pid":999})),
            ("verified_durable_unix_ns", json!("invalid")),
            ("early_result_verification_s", json!(-0.1)),
            ("worker_through_delivery_readback_s", json!("unknown")),
            ("accepted_to_verified_durable_s", Value::Null),
        ] {
            let mut receipt = scene_timing.clone();
            receipt[key] = bad;
            fs::write(&path, receipt.to_string()).unwrap();
            let mut reopened = saved.clone();
            assert!(attach_timing(&root, id, &mut reopened).is_err(), "{key}");
            assert_eq!(reopened, saved);
        }
        for required in [
            "dispatch",
            "worker_through_delivery_readback_s",
            "durable_job_write_s",
        ] {
            let mut truncated = scene_timing.clone();
            truncated.as_object_mut().unwrap().remove(required);
            fs::write(&path, truncated.to_string()).unwrap();
            let mut reopened = saved.clone();
            assert!(
                attach_timing(&root, id, &mut reopened).is_err(),
                "{required}"
            );
            assert_eq!(reopened, saved);
        }
        fs::remove_dir_all(root).unwrap();
    }
}
