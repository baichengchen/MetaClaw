//! Explicit original pending-operation reconciliation. Closed retained trials
//! may be admitted, but this function never launches or changes execution rows.
use super::{
    Result,
    domain::{Boundary, CONTROLLER_KIND},
    journal::Journal,
    ledger,
    store::Store,
};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::t1::{campaign, protocol::*};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};
pub fn reconcile(
    root: &Path,
    campaign: &Value,
    store: &mut Store,
    boundary: &mut impl Boundary,
    reason: &str,
    expected_revision: Option<u64>,
) -> Result<Value> {
    campaign::validate(campaign)?;
    if reason.trim().is_empty() || reason.len() > 4000 || reason.contains('\0') {
        return Err("An explicit bounded reconciliation reason is required".into());
    }
    for name in ["arm-terminal.yaml", "deadline-reached.yaml"] {
        let p = root.join(name);
        if p.exists() {
            files::safe(&p)?;
            return Err(
                "Terminal or expired arm cannot be reconciled; start a new campaign".into(),
            );
        }
    }
    boundary.source_identity()?;
    let usage = ledger::snapshot(store)?;
    if !usage["unresolved_execution_ids"]
        .as_array()
        .ok_or("Missing unresolved executions")?
        .is_empty()
    {
        return Err(
            "native_running_unclosed: establish exact stopped ownership; ledger remains unchanged"
                .into(),
        );
    }
    let Some(mut state) = store.get(text(&campaign["id"])?, None)? else {
        return Ok(
            json!({"campaign_id":campaign["id"],"resolved_trials":[],"retry_operation":null,"message":"No controller state exists; nothing to reconcile"}),
        );
    };
    if state["campaign"] != *campaign || expected_revision.is_some_and(|r| state["revision"] != r) {
        return Err("Reconciliation differs from exact frozen controller revision".into());
    }
    let trials = Journal::new(store, text(&campaign["id"])?, text(&campaign["arm"])?)?.trials()?;
    let mut resolved = vec![];
    for trial in trials.iter().filter(|t| t["status"] == "reserved") {
        let closed = match boundary.resolve(store, trial) {
            Ok(v) => v,
            Err(e) => {
                boundary.terminal("blocked", "reservation_unreconcilable", &e)?;
                return Err(e);
            }
        };
        resolved.push(
            json!({"trial_id":closed["id"],"status":closed["status"],"charged":closed["charged"]}),
        );
    }
    let mut retry = Value::Null;
    if !state["pending"].is_null() {
        let receipt = json!({"schema":"metahz.rfic-inverse-reconciliation/1","campaign_id":campaign["id"],"state_revision":state["revision"],"operation":state["pending"],"action":"retry_failed_operation","reason":reason});
        if state.get("reconciliations").is_none() {
            state["reconciliations"] = json!([]);
        }
        let entries = state["reconciliations"]
            .as_array_mut()
            .ok_or("Invalid reconciliation history")?;
        if entries.len() >= 100 {
            return Err("Reconciliation history exceeds bounded owner record".into());
        }
        entries.push(receipt.clone());
        retry = state["pending"].clone();
        state["retry_operation"] = retry.clone();
        state["pending"] = Value::Null;
        state["status"] = json!("interrupted");
        state["error"] = Value::Null;
        let revision = positive(&state["revision"], u64::MAX)?;
        let name = format!("reconciliation_{}.yaml", revision + 1);
        let artifacts = BTreeMap::from([(name.clone(), receipt.clone())]);
        store.save(
            CONTROLLER_KIND,
            &state,
            Some(revision),
            "explicit_failed_operation_reconciled",
            &files::now()?,
            &artifacts,
        )?;
        // The transaction already retains the complete receipt alongside its exact
        // state revision. Export failure is explicit and cannot erase that decision.
        files::save_yaml(&root.join(name), &receipt, false)?;
    }
    if ledger::snapshot(store)? != usage {
        return Err("Reconciliation unexpectedly changed execution accounting".into());
    }
    Ok(
        json!({"campaign_id":campaign["id"],"resolved_trials":resolved,"retry_operation":retry,"receipt_schema_note":"Reuses the generic rfic_inverse reconciliation receipt schema","ledger_mutated":false,"native_launched":false}),
    )
}
