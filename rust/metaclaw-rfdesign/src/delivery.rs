//! Reopening proves transaction replay and exact regenerated geometry, without a solver.
use crate::{project, records::*};
use serde_json::{Value, json};
pub fn replay_project(p: &Value) -> Result<Value> {
    let issues = project::validate_project(p);
    if has_errors(&issues) {
        return Err(Error::new(
            "INVALID_PROJECT",
            "valid canonical project required",
            "project",
        ));
    }
    let mut regenerated =
        project::create_project(s(&p["architecture"]), Some(s(&p["project_id"])))?;
    let journal = p["idempotency"].as_object().unwrap();
    let mut entries = vec![];
    for (key, v) in journal {
        let revision = s(&v["result_revision_id"]);
        let revision = revision
            .strip_prefix("rev_")
            .filter(|s| s.len() >= 4)
            .and_then(|s| s.parse::<u64>().ok());
        let state = v["result_state_revision"].as_u64();
        if revision.is_none()
            || state.is_none()
            || !["design", "operating_state"].contains(&s(&v["scope"]))
            || !v["operations"].is_array()
        {
            return Err(Error::new(
                "INVALID_HISTORY",
                "malformed transaction journal entry",
                format!("project.idempotency.{key}"),
            ));
        }
        entries.push((
            revision.unwrap(),
            state.unwrap(),
            v["scope"] != "design",
            key,
            v,
        ));
    }
    entries.sort_by(|a, b| (&a.0, &a.1, &a.2, &a.3).cmp(&(&b.0, &b.1, &b.2, &b.3)));
    for (_, _, _, key, entry) in entries {
        let mut request = json!({"expected_revision_id":regenerated["revision"]["design_revision_id"],"idempotency_key":key,"operations":entry["operations"]});
        if entry["scope"] == "operating_state" {
            request["expected_state_revision"] =
                regenerated["operating_state"]["state_revision"].clone();
        }
        let r = project::apply_transaction(&regenerated, &request)?;
        if r["status"] != "applied" {
            return Err(Error::new(
                "HISTORY_REPLAY_FAILED",
                "saved transaction does not replay",
                format!("project.idempotency.{key}"),
            ));
        }
        regenerated = r["project"].clone();
    }
    if regenerated != *p {
        return Err(Error::new(
            "HISTORY_REPLAY_MISMATCH",
            "document differs from its replayed transactions",
            "project",
        ));
    }
    Ok(regenerated)
}
pub fn export_bundle(p: &Value) -> Result<Value> {
    let physical = project::generate_physical(p)?;
    let manifest = crate::physical::geometry_manifest(&physical)?;
    Ok(
        json!({"schema":"metahz.rfdesign-bundle/v1","project":p,"physical_model":physical,"geometry_manifest":manifest,"evaluations":[],"delivery":{"kind":"portable_development_snapshot","process_models_embedded":false,"solver_required_to_reopen":false,"fabrication_ready":false,"evaluation_verification":"retained records; not independently recalculated"}}),
    )
}
/// The canonical mutation service currently accepts source-only bundles. Opaque
/// historical evidence remains portable in Studio, but cannot enter this service
/// until each original attachment validator has been ported.
pub fn reopen_source_bundle(b: &Value) -> Result<Value> {
    closed(
        b,
        "bundle",
        &[
            "schema",
            "project",
            "physical_model",
            "geometry_manifest",
            "evaluations",
            "delivery",
        ],
        &[],
    )?;
    if b["schema"] != "metahz.rfdesign-bundle/v1" {
        return Err(Error::new(
            "UNSUPPORTED_SCHEMA",
            "unsupported bundle schema",
            "bundle.schema",
        ));
    }
    if b["evaluations"] != json!([]) {
        return Err(Error::new(
            "EVIDENCE_ADMISSION_UNAVAILABLE",
            "source transaction service cannot admit retained evaluations yet",
            "bundle.evaluations",
        ));
    }
    let p = replay_project(&b["project"])?;
    let expected = export_bundle(&p)?;
    if b["physical_model"] != expected["physical_model"]
        || b["geometry_manifest"] != expected["geometry_manifest"]
    {
        return Err(Error::new(
            "REGENERATION_MISMATCH",
            "saved geometry differs from canonical project regeneration",
            "bundle.physical_model",
        ));
    }
    if b["delivery"] != expected["delivery"] {
        return Err(Error::new(
            "INVALID_BUNDLE",
            "source delivery claims differ",
            "bundle.delivery",
        ));
    }
    Ok(expected)
}
