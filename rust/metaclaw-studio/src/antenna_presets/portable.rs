//! Explicit portable recorded results. Import never submits work or replaces the
//! selected preset's physical draft; exact input and native owners must match.
use super::*;

pub const SCHEMA: &str = "metaclaw.named-antenna-workspace/1";
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Package {
    schema: String,
    preset_id: String,
    slot: Slot,
}

fn validate(id: &str, slot: &Slot) -> Result<()> {
    if !named(id) || slot.workspace.scene["provenance"]["preset"] != id {
        return Err("Portable workspace belongs to another named preset".into());
    }
    slot.validate()?;
    if slot.discovery.is_some() && id != METAMATERIAL {
        return Err("Discovery cannot occupy a different preset".into());
    }
    if let Some(saved) = &slot.discovery {
        if !same_data(&slot.workspace.request()?, &saved.command.input) {
            return Err("Portable discovery input differs from its physical draft".into());
        }
        if let Some(job) = &slot.workspace.job {
            saved.attach(&mut slot.workspace.clone(), job.clone())?;
        }
    }
    if let Some(job) = &slot.workspace.job {
        if slot.discovery.is_none() {
            crate::model::validate_job(job, Some(&slot.workspace.request()?), None)?;
        }
        if job["status"] == "succeeded" && slot.workspace.settings.get("field_observer").is_some() {
            crate::antenna_fields::embedded(job)?;
        }
    }
    Ok(())
}
pub fn export(id: &str, slot: &Slot) -> Result<String> {
    validate(id, slot)?;
    let raw = serde_json::to_string(&Package {
        schema: SCHEMA.into(),
        preset_id: id.into(),
        slot: slot.clone(),
    })
    .map_err(|e| e.to_string())?;
    if raw.len() > MAX_SESSION {
        return Err("Portable workspace exceeds the complete 4 MiB bound".into());
    }
    Ok(raw)
}
fn read(raw: &str) -> Result<Package> {
    if raw.len() > MAX_SESSION {
        return Err("Portable workspace exceeds the complete 4 MiB bound".into());
    }
    let package: Package =
        serde_json::from_str(raw).map_err(|e| format!("Invalid portable workspace: {e}"))?;
    if package.schema != SCHEMA {
        return Err("Unsupported portable workspace schema".into());
    }
    validate(&package.preset_id, &package.slot)?;
    Ok(package)
}
/// Avoid nesting the entire export inside itself on subsequent auto-saves.
pub fn editor_document(raw: &str) -> Option<String> {
    read(raw).ok().map(|p| p.slot.document)
}
pub fn import(id: &str, current: &Slot, raw: &str) -> Result<Slot> {
    let package = read(raw)?;
    if package.preset_id != id {
        return Err(
            "Select the portable workspace's exact named preset first; current draft retained"
                .into(),
        );
    }
    current.workspace.editable()?;
    package.slot.workspace.editable()?;
    if current.discovery.as_ref().is_some_and(|s| s.active())
        || package.slot.discovery.as_ref().is_some_and(|s| s.active())
    {
        return Err(
            "Active or uncertain discoveries cannot be replaced or imported as saved results"
                .into(),
        );
    }
    if !same_data(
        &current.workspace.request()?,
        &package.slot.workspace.request()?,
    ) {
        return Err("Portable scene, candidate or settings differ from the current draft. Select its exact observer/settings first; current work retained".into());
    }
    let mut next = current.clone();
    let job = package
        .slot
        .workspace
        .job
        .clone()
        .ok_or("Portable package has no recorded native result")?;
    if job["status"] != "succeeded" {
        return Err("A completed recorded native result is required".into());
    }
    if let Some(mut discovery) = package.slot.discovery {
        // The generation belongs to this browser slot. Runtime/run/candidate
        // identity and the exact command remain unchanged.
        discovery.generation = current.generation;
        discovery.validate(current.generation)?;
        discovery.attach(&mut next.workspace, job)?;
        next.discovery = Some(discovery);
    } else {
        next.workspace.job = Some(job);
        next.workspace.submitted = Some(next.workspace.request()?);
        next.discovery = None;
    }
    next.workspace.pane = "results".into();
    next.workspace.pending_evaluation_request_id = None;
    next.workspace.pending_evaluation_input = None;
    next.workspace.unknown_submission = false;
    validate(id, &next)?;
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn recorded() -> Slot {
        let mut slot = Slot::from_workspace(seed(METARAYBAN).unwrap());
        let r = slot.workspace.request().unwrap();
        let count = r["scene"]["frequencies_hz"].as_array().unwrap().len();
        let result = json!({"scene_ref":{"id":r["scene"]["id"],"revision":r["scene"]["revision"]},"candidate":r["candidate"],"solver":"harp_v1","frequencies_hz":r["scene"]["frequencies_hz"],"s11":vec![[0.5,0.0];count],"impedance_ohm":vec![[150.0,0.0];count],"reference_ohm":50.0,"resources":{"software_fixture":true},"evidence":{"execution":"completed","native_run_id":"fixture-original-native","software_fixture":true}});
        slot.workspace.job = Some(
            json!({"id":"b".repeat(32),"status":"succeeded","algorithm":"evaluate","solver":"harp_v1","scene":r["scene"],"requested_candidate":r["candidate"],"settings":r["settings"],"best_candidate_id":r["candidate"]["id"],"candidates":[{"candidate":r["candidate"],"result":result,"score":{"value":2.0}}]}),
        );
        slot.workspace.submitted = Some(r);
        slot
    }
    #[test]
    fn portable_preserves_complete_result_and_current_editable_drafts() {
        let saved = recorded();
        let raw = export(METARAYBAN, &saved).unwrap();
        let mut current = Slot::from_workspace(seed(METARAYBAN).unwrap());
        current.generation = 17;
        current.document = "separate unfinished editor draft".into();
        current.drafts.insert(
            "__preset__".into(),
            [("name".into(), "unsaved design name".into())].into(),
        );
        let next = import(METARAYBAN, &current, &raw).unwrap();
        assert_eq!(next.workspace.job, saved.workspace.job);
        assert_eq!(
            next.workspace.request().unwrap(),
            current.workspace.request().unwrap()
        );
        assert_eq!(next.drafts, current.drafts);
        assert_eq!(next.document, current.document);
        assert_eq!(next.generation, 17);
        assert!(!next.workspace.unknown_submission);
        assert_eq!(editor_document(&raw), Some(saved.document));
    }
    #[test]
    fn portable_refuses_other_preset_changed_input_and_detached_native_owner() {
        let saved = recorded();
        let raw = export(METARAYBAN, &saved).unwrap();
        assert!(
            import(
                METAMATERIAL,
                &Slot::from_workspace(seed(METAMATERIAL).unwrap()),
                &raw
            )
            .is_err()
        );
        let mut current = saved.clone();
        current.workspace.settings["duration_s"] = json!(9.0);
        assert!(import(METARAYBAN, &current, &raw).is_err());
        let mut wrong: Value = serde_json::from_str(&raw).unwrap();
        wrong["slot"]["workspace"]["job"]["requested_candidate"]["id"] = json!("foreign");
        assert!(import(METARAYBAN, &saved, &wrong.to_string()).is_err());
    }
}
