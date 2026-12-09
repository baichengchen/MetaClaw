//! Reuse only a successful, closed calibration owned by this exact journal.
//! The deployment is immutable; the child receives a derived configuration.
use super::{DOCUMENT, Result, Service, checked, family, read, valid_id};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const SCHEMA: &str = "metaclaw.finite-window-owned-plan-origin/1";
fn eligible(base: &Value) -> bool {
    family::configured(base)
        && base["saved_plan"].is_null()
        && (base["mode"] == "adaptive"
            || base["mode"] == "hybrid"
            || (base["mode"] == "reduced" && base["reduction_implementation"] == "local_response"))
}
fn derived(base: &Value, plan: &Path) -> Result<Value> {
    if !eligible(base) {
        return Err("deployment cannot use an owned calibration".into());
    }
    let mut c = base.clone();
    c["saved_plan"] = json!(plan);
    Ok(c)
}
fn metadata(
    namespace: &str,
    job: &Value,
    owner_id: &str,
    owner: &Value,
    close: &Value,
    ready: &Value,
) -> Result<()> {
    if !valid_id(owner_id)
        || job["namespace_id"] != namespace
        || job["status"] != "succeeded"
        || job["worker_owner"] != owner_id
        || owner["namespace_id"] != namespace
        || owner["pid"].as_u64().is_none_or(|v| v == 0)
        || ready["pid"] != owner["pid"]
        || close["pid"] != owner["pid"]
        || close["cleanup_verified"] != true
        || close["exit_code"] != 0
        || close["process_exited"] != true
        || close["reader_closed"] != true
        || close["forced_owned_leaf_termination"] != false
        || close["errors"] != json!([])
    {
        return Err("calibration origin is foreign, unsuccessful or not explicitly closed".into());
    }
    Ok(())
}
fn origin(s: &Service, base: &Value, job_id: &str, owner_id: &str) -> Result<PathBuf> {
    let job = s.jobs.get(job_id).ok_or("calibration origin job absent")?;
    if !valid_id(job_id) || !valid_id(owner_id) {
        return Err("calibration origin ID".into());
    }
    let directory = s.root.join("owners").join(owner_id);
    checked(&directory)?;
    let config = read(&directory.join("CONFIG.json"), DOCUMENT)?;
    if &config != base || !eligible(base) {
        return Err("calibration origin differs from immutable deployment".into());
    }
    let ready = read(&directory.join("READY.json"), DOCUMENT)?;
    let owner = read(&directory.join("OWNER.json"), DOCUMENT)?;
    let close = read(&directory.join("CLOSE.json"), DOCUMENT)?;
    metadata(&s.namespace, job, owner_id, &owner, &close, &ready)?;
    if !super::numerical_close(base, &close["native"])
        || read(&directory.join("session/worker/CLOSED.json"), DOCUMENT)? != close["native"]
    {
        return Err("calibration origin numerical close differs".into());
    }
    let worker = if base["device"] == "cuda" {
        &s.config
            .finite_window_family_cuda
            .as_ref()
            .ok_or("CUDA deployment absent")?
            .worker
    } else {
        s.config
            .finite_window_family_worker
            .as_ref()
            .ok_or("CPU deployment absent")?
    };
    let recorded_worker = Path::new(owner["executable"].as_str().ok_or("origin executable")?);
    checked(recorded_worker)?;
    if recorded_worker.canonicalize().map_err(|e| e.to_string())?
        != worker.canonicalize().map_err(|e| e.to_string())?
    {
        return Err("calibration executable differs from installed deployment".into());
    }
    let family_id = base["family_id"].as_str().ok_or("family")?;
    family::ready(
        &ready,
        base,
        &directory.join("session"),
        s.window_catalogue
            .get(family_id)
            .ok_or("family descriptor")?,
    )?;
    // This is an original calibration config, so verify_saved takes its exact
    // deployment branch and cannot recursively follow a derived origin.
    s.verify_saved(job_id)?;
    let plan = directory.join("session/prepared-plan");
    checked(&plan)?;
    plan.canonicalize().map_err(|e| e.to_string())
}

pub(super) fn choose(s: &Service, base: &Value) -> Result<(Value, Option<Value>)> {
    if !eligible(base) {
        return Ok((base.clone(), None));
    }
    for (job_id, job) in &s.jobs {
        if job["status"] != "succeeded" || job["request"]["query"]["family_id"] != base["family_id"]
        {
            continue;
        }
        let owner = job["worker_owner"]
            .as_str()
            .filter(|v| valid_id(v))
            .ok_or("calibration owner")?;
        let prior = read(
            &s.root.join("owners").join(owner).join("CONFIG.json"),
            DOCUMENT,
        )?;
        // Derived owners reuse the original calibration; never create chains.
        if prior != *base {
            continue;
        }
        let plan = origin(s, base, job_id, owner)?;
        let receipt = json!({"schema":SCHEMA,"namespace_id":s.namespace,"origin_job":job_id,
            "origin_owner":owner,"plan_directory":plan,"saved_output_is_fresh":false});
        return Ok((derived(base, &plan)?, Some(receipt)));
    }
    Ok((base.clone(), None))
}

pub(super) fn verify(s: &Service, base: &Value, config: &Value, directory: &Path) -> Result<()> {
    let receipt = read(&directory.join("PLAN_ORIGIN.json"), 8192)?;
    if receipt["schema"] != SCHEMA
        || receipt["namespace_id"] != s.namespace
        || receipt["saved_output_is_fresh"] != false
    {
        return Err("owned calibration origin receipt".into());
    }
    let plan = origin(
        s,
        base,
        receipt["origin_job"].as_str().ok_or("origin job")?,
        receipt["origin_owner"].as_str().ok_or("origin owner")?,
    )?;
    if receipt["plan_directory"] != json!(plan) || *config != derived(base, &plan)? {
        return Err("derived configuration changed more than its proven owned plan path".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_plan_path_may_differ_from_original_deployment() {
        let base = json!({"schema":"metaclaw.finite-window-family-worker-config/1","mode":"adaptive","saved_plan":null,"query":{"width":10},"limits":{"bytes":100}});
        let plan = Path::new("owned-plan");
        let result = derived(&base, plan).unwrap();
        let mut restored = result.clone();
        restored["saved_plan"] = Value::Null;
        assert_eq!(restored, base);
        let mut changed = base.clone();
        changed["mode"] = json!("direct");
        assert!(derived(&changed, plan).is_err());
        changed = base.clone();
        changed["saved_plan"] = json!("foreign");
        assert!(derived(&changed, plan).is_err());
        assert_ne!(result, base);
    }
    #[test]
    fn closed_origin_requires_namespace_owner_success_and_explicit_cleanup() {
        let id = "a".repeat(32);
        let job = json!({"namespace_id":"n","status":"succeeded","worker_owner":id});
        let owner = json!({"namespace_id":"n","pid":5});
        let close = json!({"pid":5,"cleanup_verified":true,"exit_code":0,"process_exited":true,"reader_closed":true,"forced_owned_leaf_termination":false,"errors":[]});
        let ready = json!({"pid":5});
        metadata("n", &job, &id, &owner, &close, &ready).unwrap();
        for (key, value) in [
            ("cleanup_verified", json!(false)),
            ("exit_code", json!(1)),
            ("reader_closed", json!(false)),
            ("forced_owned_leaf_termination", json!(true)),
            ("pid", json!(6)),
            ("errors", json!(["fence failed"])),
        ] {
            let mut bad = close.clone();
            bad[key] = value;
            assert!(
                metadata("n", &job, &id, &owner, &bad, &ready).is_err(),
                "{key}"
            );
        }
        assert!(metadata("foreign", &job, &id, &owner, &close, &ready).is_err());
        let mut failed = job.clone();
        failed["status"] = json!("cancelled");
        assert!(metadata("n", &failed, &id, &owner, &close, &ready).is_err());
        assert!(metadata("n", &job, "../escape", &owner, &close, &ready).is_err());
    }
}
