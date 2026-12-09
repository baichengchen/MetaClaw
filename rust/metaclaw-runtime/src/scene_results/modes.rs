//! Read-only replay of the worker's closed qualification. A persisted boolean
//! cannot admit a mode: every reference array and the shared gate are replayed.
use super::{Result, no_links, read, verify_arrays};
use metaclaw_harp::{
    local_coupling::qualification::Mode,
    scene::{
        ScenePlan,
        comparison::{Comparison, Difference, admitted_outputs},
        modes::{Policy, Request, mode_name, qualification_binding, select_mode},
    },
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn owner_directory(parent: &Path, name: &str) -> Result<PathBuf> {
    if !crate::studio_history::valid_id(name) {
        return Err("invalid qualification owner/path".into());
    }
    child_directory(parent, name)
}
fn reference_directory(parent: &Path, mode: Mode) -> Result<PathBuf> {
    child_directory(parent, &format!("qualification-{}", mode_name(mode)))
}
fn child_directory(parent: &Path, name: &str) -> Result<PathBuf> {
    let path = parent.join(name);
    no_links(&path)?;
    let path = fs::canonicalize(path)?;
    if path.parent() != Some(parent) || !path.is_dir() {
        return Err("qualification path escaped its owner".into());
    }
    Ok(path)
}
fn immutable(result: &Value, event: &Value) -> Result<()> {
    if result
        .as_object()
        .is_none_or(|m| m.iter().any(|(k, v)| event.get(k) != Some(v)))
    {
        return Err("qualification origin result changed after its first write".into());
    }
    Ok(())
}
fn cost(root: &Path, event: &Value) -> Result<()> {
    let saved = read(root, "MODE_COST.json")?;
    let seconds = saved["production_complete_evaluation_s"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.)
        .ok_or("positive mode cost required")?;
    if event["production_complete_evaluation"]
        != json!({"seconds":seconds,"receipt":"MODE_COST.json","scope":saved["scope"]})
        || !saved["scope"].is_string()
    {
        return Err("mode cost differs from its durable receipt".into());
    }
    Ok(())
}
fn difference_matches(value: &Value, expected: &Difference) -> bool {
    // Linux/Windows libm norms may differ by a few final bits. This allowance
    // verifies a serialized metric only; admission uses freshly computed values.
    [
        ("complex_s11_max", expected.complex_s11_max),
        (
            "field_group_relative_max",
            expected.field_group_relative_max,
        ),
    ]
    .into_iter()
    .all(|(key, want)| {
        value[key]
            .as_f64()
            .is_some_and(|got| super::residual_matches(got, want))
    })
}

pub(super) fn verify(
    root: &Path,
    job: &Value,
    event: &Value,
    result: &Value,
    plan: &ScenePlan,
) -> Result<()> {
    let policy = Policy::parse(&job["settings"])?;
    if policy.request() == Request::Direct {
        if result.get("mode_plan").is_some() {
            return Err("Direct request cannot claim local qualification".into());
        }
        return Ok(());
    }
    let metadata = &result["mode_plan"];
    let origin_id = metadata["qualification_origin"]["native_run_id"]
        .as_str()
        .filter(|v| crate::studio_history::valid_id(v))
        .ok_or("qualification origin required")?;
    let current_id = job["id"].as_str().ok_or("current identity")?;
    if metadata["requested"] != policy.request().name()
        || metadata["fresh_production_state"] != true
        || metadata["production_complete_cost_receipt"] != "MODE_COST.json"
        || metadata["qualification_origin"]["qualification_receipt"] != "QUALIFICATION.json"
        || metadata["qualification_reused"] != json!(origin_id != current_id)
    {
        return Err("mode provenance or cache-origin attribution differs".into());
    }
    let parent = root.parent().ok_or("output owner")?;
    let origin = owner_directory(parent, origin_id)?;
    if origin_id == current_id && origin != root {
        return Err("qualification origin owner mismatch".into());
    }
    let origin_request = read(&origin, "case.json")?;
    let origin_job = json!({"id":origin_id,"scene":origin_request["scene"],"solver":origin_request["solver"],"requested_candidate":origin_request["candidate"],"settings":origin_request["settings"]});
    let (origin_plan, origin_policy) = ScenePlan::from_mode_request(
        &origin_job["scene"],
        Some(&origin_job["requested_candidate"]),
        &origin_job["settings"],
    )?;
    let binding = qualification_binding(plan);
    if qualification_binding(&origin_plan) != binding || origin_policy != policy {
        return Err("qualification belongs to a different physical/source/output model".into());
    }
    let qualification = read(&origin, "QUALIFICATION.json")?;
    if metadata["qualification"] != qualification
        || qualification["schema"] != "metaclaw.scene-local-qualification/1"
        || qualification["source"] != "fresh_owned_complete_application_runs"
        || qualification["native_run_id"] != origin_id
        || qualification["input_binding"] != binding
        || qualification["requested_mode"] != policy.request().name()
        || qualification["selected_mode"] != metadata["executed"]
        || qualification["complex_s11_limit"] != policy.trajectory_limit()
        || qualification["exterior_field_group_relative_limit"] != 0.05
        || qualification["physical_accuracy_qualified"] != false
        || qualification["whole_device_family_admitted"] != false
    {
        return Err("qualification receipt binding or fixed gate differs".into());
    }
    // A reused proof must originate in a completed owner, not a cancelled first
    // request, a chain of claimed cache entries, or an uncommitted RESULT file.
    let origin_result = read(&origin, "RESULT.json")?;
    let origin_event = read(&origin, "DELIVERY.json")?;
    immutable(&origin_result, &origin_event)?;
    let origin_counter = origin_event["session_solve_counter"]
        .as_u64()
        .filter(|c| *c > 0)
        .ok_or("origin fresh request counter")?;
    let current_counter = event["session_solve_counter"]
        .as_u64()
        .filter(|c| *c > 0)
        .ok_or("current fresh request counter")?;
    if (origin_id == current_id && origin_counter != current_counter)
        || (origin_id != current_id && origin_counter >= current_counter)
    {
        return Err("reused proof is not from an earlier completed request".into());
    }
    if origin_result["mode_plan"]["qualification_reused"] != false
        || origin_result["mode_plan"]["qualification_origin"]["native_run_id"] != origin_id
        || origin_result["mode_plan"]["qualification"] != qualification
        || origin_result["mode_plan"]["executed"] != metadata["executed"]
    {
        return Err("qualification origin is not the original completed proof owner".into());
    }
    let actual = metadata["executed"].as_str().ok_or("executed mode")?;
    if origin_id != current_id {
        verify_arrays(
            &origin,
            &origin_job,
            &origin_result,
            &origin_plan,
            origin_id,
            actual,
        )?;
    }
    cost(&origin, &origin_event)?;
    cost(root, event)?;
    let rows = qualification["complete_reference_trials"]
        .as_array()
        .ok_or("qualification trials required")?;
    if qualification["fallback_reason"].is_string() {
        if actual != "direct" || !rows.is_empty() || qualification["reference_physical_steps"] != 0
        {
            return Err("pre-reference fallback must execute Direct only".into());
        }
        return Ok(());
    }
    if !qualification["fallback_reason"].is_null() {
        return Err("invalid fallback state".into());
    }
    let modes = if policy.request() == Request::Hybrid {
        vec![Mode::Direct, Mode::Hybrid]
    } else {
        vec![Mode::Direct, Mode::Hybrid, Mode::Reduced]
    };
    let steps = origin_plan
        .steps_per_forward()
        .checked_mul(origin_plan.forward_count())
        .ok_or("reference clock overflow")?;
    if rows.len() != modes.len() || qualification["reference_physical_steps"] != steps * modes.len()
    {
        return Err("reference trial roster/clock differs".into());
    }
    let mut references = Vec::with_capacity(rows.len());
    let mut costs = Vec::with_capacity(rows.len());
    for (row, &mode) in rows.iter().zip(&modes) {
        let token = mode_name(mode);
        let prefix = format!("qualification-{token}");
        let id = format!("{origin_id}-q-{token}");
        if row["mode"] != token
            || row["native_run_id"] != id
            || row["native_forward_count"] != origin_plan.forward_count()
            || row["physical_steps"] != steps
            || row["artifacts"]
                != json!({"native":format!("{prefix}/native.npz"),"payload":format!("{prefix}/payload.npz"),"receipt":format!("{prefix}/RESULT.json")})
        {
            return Err("reference native owner/artifact roster differs".into());
        }
        let path = reference_directory(&origin, mode)?;
        let reference = read(&path, "RESULT.json")?;
        if reference.get("mode_plan").is_some() {
            return Err("reference cannot import another qualification".into());
        }
        verify_arrays(&path, &origin_job, &reference, &origin_plan, &id, token)?;
        references.push(Comparison::from_completed(&reference)?);
        costs.push((
            mode,
            row["complete_evaluation_s"]
                .as_f64()
                .filter(|v| v.is_finite() && *v > 0.)
                .ok_or("positive complete reference cost")?,
        ));
    }
    let mut admitted = Vec::with_capacity(rows.len());
    for (index, reference) in references.iter().enumerate() {
        let d = reference.versus(&references[0])?;
        let h = reference.versus(&references[1])?;
        let ok = index == 0 || admitted_outputs(&d, &h, &policy);
        if rows[index]["admitted"] != ok
            || !difference_matches(&rows[index]["versus_direct"], &d)
            || !difference_matches(&rows[index]["versus_hybrid"], &h)
        {
            return Err("serialized mode gate differs from native array replay".into());
        }
        admitted.push(ok);
    }
    let selected = select_mode(
        policy.request(),
        admitted[1],
        admitted.get(2).copied().unwrap_or(false),
        &costs,
    )?;
    if actual != mode_name(selected) {
        return Err("selected mode differs from admitted complete costs".into());
    }
    if selected != Mode::Direct {
        let production = Comparison::from_completed(result)?;
        if !admitted_outputs(
            &production.versus(&references[0])?,
            &production.versus(&references[1])?,
            &policy,
        ) {
            return Err("fresh production output fails original complete-trajectory gate".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_names_and_owner_ids_have_distinct_closed_path_contracts() {
        let path = std::env::temp_dir().join(format!("metaclaw-mode-paths-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        let root = fs::canonicalize(&path).unwrap();
        let id = "a".repeat(32);
        fs::create_dir(root.join(&id)).unwrap();
        assert!(owner_directory(&root, &id).is_ok());
        for mode in [Mode::Direct, Mode::Hybrid, Mode::Reduced] {
            let name = format!("qualification-{}", mode_name(mode));
            fs::create_dir(root.join(&name)).unwrap();
            assert!(reference_directory(&root, mode).is_ok());
            assert!(owner_directory(&root, &name).is_err());
        }
        for name in ["../outside", "first", "qualification-other", ""] {
            assert!(owner_directory(&root, name).is_err());
        }
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn immutable_subset_and_metric_checks_fail_closed() {
        let saved = json!({"mode_plan":{"executed":"hybrid"}});
        assert!(
            immutable(
                &saved,
                &json!({"mode_plan":{"executed":"hybrid"},"cost":1.})
            )
            .is_ok()
        );
        assert!(
            immutable(
                &saved,
                &json!({"mode_plan":{"executed":"hybrid","cost":1.}})
            )
            .is_err()
        );
        let d = Difference {
            complex_s11_max: 0.01,
            field_group_relative_max: 0.02,
        };
        assert!(difference_matches(
            &json!({"complex_s11_max":0.01,"field_group_relative_max":0.02}),
            &d
        ));
        assert!(!difference_matches(&json!({"complex_s11_max":0.01}), &d));
        assert!(!difference_matches(
            &json!({"complex_s11_max":0.01,"field_group_relative_max":0.021}),
            &d
        ));
    }
}
