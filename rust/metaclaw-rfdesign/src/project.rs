//! Atomic original project transactions. Numerical solvers are outside this crate.
use crate::{
    operations,
    products::{self, PRODUCTS},
    records::*,
};
use serde_json::{Value, json};
pub const PROJECT_SCHEMA: &str = "metahz.rfdesign-project/v1";
pub fn create_project(architecture: &str, project_id: Option<&str>) -> Result<Value> {
    let raw = match architecture {
        "monolithic_on_die" => include_str!("assets/monolithic_on_die.json"),
        "single_die_aip" => include_str!("assets/single_die_aip.json"),
        _ => {
            return Err(Error::new(
                "ARCHITECTURE_MISMATCH",
                "architecture must be monolithic_on_die or single_die_aip",
                "architecture",
            ));
        }
    };
    let mut p: Value = serde_json::from_str(raw).expect("original default project");
    if let Some(id) = project_id.filter(|id| !id.is_empty()) {
        identifier(&json!(id), "project_id")?;
        p["project_id"] = json!(id);
    }
    Ok(p)
}
pub fn revision_id(number: u64) -> String {
    format!("rev_{number:04}")
}
fn revision_string(v: &Value) -> bool {
    v.as_str().is_some_and(|v| {
        v.starts_with("rev_") && v.len() >= 8 && v[4..].bytes().all(|b| b.is_ascii_digit())
    })
}
pub fn validate_project(p: &Value) -> Vec<Value> {
    if let Err(e) = closed(
        p,
        "project",
        &[
            "schema",
            "project_id",
            "design_id",
            "architecture",
            "development_label",
            "revision",
            "system_spec",
            "technology",
            "design",
            "operating_state",
            "product_inputs",
            "history",
            "idempotency",
        ],
        &["process_geometry_binding"],
    ) {
        return vec![e.issue()];
    }
    let mut issues = vec![];
    if p.get("process_geometry_binding").is_some() {
        issues.push(
            Error::new(
                "PROCESS_BINDING_UNAVAILABLE",
                "Rust process-geometry binding replay is not yet admitted",
                "project.process_geometry_binding",
            )
            .issue(),
        );
    }
    if p["schema"] != PROJECT_SCHEMA {
        issues.push(
            Error::new(
                "UNSUPPORTED_SCHEMA",
                "unsupported project schema",
                "project.schema",
            )
            .issue(),
        );
    }
    let a = s(&p["architecture"]);
    if !["monolithic_on_die", "single_die_aip"].contains(&a) {
        issues.push(
            Error::new(
                "ARCHITECTURE_MISMATCH",
                "unknown architecture",
                "project.architecture",
            )
            .issue(),
        );
        return issues;
    }
    if p["design_id"] != format!("design_{a}") {
        issues.push(Error::new("ARCHITECTURE_MISMATCH","design identity belongs to another architecture; the two architectures are separate designs","project.design_id").issue());
    }
    issues.extend(crate::system::validate_spec(&p["system_spec"]));
    if p["system_spec"]["architecture"] != a {
        issues.push(
            Error::new(
                "ARCHITECTURE_MISMATCH",
                "system spec and project architecture differ",
                "project.system_spec.architecture",
            )
            .issue(),
        );
    }
    for check in [
        crate::technology::validate_technology(&p["technology"], a, "technology"),
        crate::design::validate_design(&p["design"], a, "design"),
    ] {
        if let Err(e) = check {
            issues.push(e.issue());
        }
    }
    if has_errors(&issues) {
        return sorted_issues(issues);
    }
    if p["development_label"]["process_qualified"] != false
        || p["development_label"]["fabrication_claim_allowed"] != false
    {
        issues.push(
            Error::new(
                "DEVELOPMENT_LABEL_REMOVED",
                "the development preset cannot be relabelled process-qualified",
                "project.development_label",
            )
            .issue(),
        );
    }
    let array = &p["design"]["masters"]["master_array"]["parameters"];
    if p["system_spec"]["array"]["spacing_m"] != json!([array["dx"]["value"], array["dy"]["value"]])
    {
        issues.push(Error::new("SPEC_DESIGN_SPACING_MISMATCH","system spec spacing and the array master disagree; spacing has one authority (master_array)","project.system_spec.array.spacing_m").issue());
    }
    let structural = (|| -> Result<()> {
        identifier(&p["project_id"], "project.project_id")?;
        let state = &p["operating_state"];
        closed(
            state,
            "project.operating_state",
            &["phase_bits", "register_word", "state_revision", "meaning"],
            &[],
        )?;
        let bits =
            operations::validate_bits(&state["phase_bits"], "project.operating_state.phase_bits")?;
        if state["register_word"].as_u64() != Some(operations::word(&bits)) {
            return Err(Error::new(
                "INVALID_PHASE_WORD",
                "register word must equal sum(bits[i] << i)",
                "project.operating_state.register_word",
            ));
        }
        if state["state_revision"].as_u64().is_none() {
            return Err(Error::new(
                "INVALID_REVISION",
                "state revision is a non-negative integer",
                "project.operating_state.state_revision",
            ));
        }
        let rev = &p["revision"];
        closed(
            rev,
            "project.revision",
            &["design_revision_id", "number", "parent_revision_id"],
            &[],
        )?;
        let n = rev["number"]
            .as_u64()
            .filter(|n| *n >= 1 && *n <= 10001)
            .ok_or_else(|| {
                Error::new(
                    "INVALID_REVISION",
                    "revision id and number disagree or exceed bounded journal",
                    "project.revision",
                )
            })?;
        if rev["design_revision_id"] != revision_id(n) {
            return Err(Error::new(
                "INVALID_REVISION",
                "revision id and number disagree",
                "project.revision",
            ));
        }
        let h = rows(&p["history"]);
        if h.len() != n as usize
            || h.iter()
                .enumerate()
                .any(|(i, h)| h["design_revision_id"] != revision_id(i as u64 + 1))
        {
            return Err(Error::new(
                "INVALID_REVISION",
                "history must list every revision in order",
                "project.history",
            ));
        }
        let inputs = p["product_inputs"].as_object().ok_or_else(|| {
            Error::new(
                "INVALID_TYPE",
                "product_inputs must cover every product",
                "project.product_inputs",
            )
        })?;
        if inputs.len() != PRODUCTS.len()
            || PRODUCTS.iter().any(|(n, _, _, _)| !inputs.contains_key(*n))
        {
            return Err(Error::new(
                "INVALID_TYPE",
                "product_inputs must cover every product",
                "project.product_inputs",
            ));
        }
        for (name, input) in inputs {
            closed(
                input,
                &format!("project.product_inputs.{name}"),
                &["design_revision_id", "state_revision"],
                &[],
            )?;
            if !h
                .iter()
                .any(|r| r["design_revision_id"] == input["design_revision_id"])
            {
                return Err(Error::new(
                    "INVALID_REVISION",
                    "product input names an unknown revision",
                    format!("project.product_inputs.{name}"),
                ));
            }
        }
        if !p["idempotency"].is_object() || p["idempotency"].as_object().unwrap().len() > 10000 {
            return Err(Error::new(
                "INVALID_TYPE",
                "idempotency is a bounded object",
                "project.idempotency",
            ));
        }
        Ok(())
    })();
    if let Err(e) = structural {
        issues.push(e.issue());
    }
    sorted_issues(issues)
}
pub fn generate_physical(p: &Value) -> Result<Value> {
    let issues = validate_project(p);
    if let Some(i) = issues.iter().find(|v| v["severity"] == "error") {
        return Err(Error::new(
            s(&i["code"]),
            s(&i["message"]),
            s(&i["field_path"]),
        ));
    }
    let provenance = products::provenance_for(
        p,
        &[
            "physical_model",
            "port_map",
            "connectivity_report",
            "ownership_ledger",
        ],
    )?;
    let mut physical = crate::physical::build_physical(
        s(&p["architecture"]),
        &p["technology"],
        &p["design"],
        number(
            &p["system_spec"]["ports"]["canonical_reference_ohm"],
            "canonical_reference_ohm",
        )?,
        &p["development_label"],
        &provenance,
    )?;
    physical["design_id"] = p["design_id"].clone();
    physical["design_revision_id"] = p["revision"]["design_revision_id"].clone();
    physical["derived"]["analytical_budget"] = crate::system::derived_budget(&p["system_spec"])?;
    Ok(physical)
}
fn result(status: &str, p: &Value, request: &Value) -> Value {
    json!({"schema":"metahz.rfdesign-transaction-result/v1","status":status,"scope":null,"expected_revision_id":request.get("expected_revision_id"),"current_revision_id":p["revision"]["design_revision_id"],"new_revision_id":null,"state_revision":p["operating_state"]["state_revision"],"changed_entity_ids":[],"affected_channel_ids":[],"invalidation":{"stale_products":[],"reusable_products":[]},"conflict":null,"issues":[],"project":null})
}
fn reject(p: &Value, request: &Value, e: Error, scope: Option<&str>) -> Value {
    let mut out = result("rejected", p, request);
    let mut issue = e.issue();
    issue["affected_commands"] = json!(["03"]);
    issue["repair_action"] = json!("correct the operation named in field_path");
    out["issues"] = json!([issue]);
    out["scope"] = json!(scope);
    out
}
fn request_scope(r: &Value) -> Result<&'static str> {
    closed(
        r,
        "request",
        &["expected_revision_id", "idempotency_key", "operations"],
        &["expected_state_revision"],
    )?;
    if s(&r["idempotency_key"]).is_empty() || s(&r["idempotency_key"]).chars().count() > 120 {
        return Err(Error::new(
            "INVALID_TYPE",
            "idempotency_key is a string of 1..120 characters",
            "request.idempotency_key",
        ));
    }
    if !revision_string(&r["expected_revision_id"]) {
        return Err(Error::new(
            "INVALID_REVISION",
            "expected_revision_id looks like rev_0001",
            "request.expected_revision_id",
        ));
    }
    let ops = r["operations"]
        .as_array()
        .filter(|v| !v.is_empty() && v.len() <= 256)
        .ok_or_else(|| {
            Error::new(
                "INVALID_TYPE",
                "operations is a list of 1..256 typed operations",
                "request.operations",
            )
        })?;
    let mut design = false;
    let mut state = false;
    for (i, op) in ops.iter().enumerate() {
        if !op.is_object() || !op["op"].is_string() {
            return Err(Error::new(
                "INVALID_TYPE",
                "each operation is an object with an op string",
                format!("request.operations[{i}]"),
            ));
        }
        let k = s(&op["op"]);
        if operations::DESIGN_OPS.contains(&k) {
            design = true;
        } else if operations::STATE_OPS.contains(&k) {
            state = true;
        } else {
            return Err(Error::new(
                "UNKNOWN_OPERATION",
                format!("unknown operation {k:?}"),
                format!("request.operations[{i}].op"),
            ));
        }
    }
    if design && state {
        return Err(Error::new(
            "MIXED_TRANSACTION_SCOPE",
            "a transaction is either a design edit or an operating-state edit; a phase word is not fabricated geometry",
            "request.operations",
        ));
    }
    if state && r["expected_state_revision"].as_u64().is_none() {
        return Err(Error::new(
            "MISSING_FIELD",
            "operating-state edits need expected_state_revision",
            "request.expected_state_revision",
        ));
    }
    Ok(if state { "operating_state" } else { "design" })
}
pub fn apply_transaction(p: &Value, r: &Value) -> Result<Value> {
    let base = validate_project(p);
    if let Some(e) = base.iter().find(|v| v["severity"] == "error") {
        return Err(Error::new(
            "INVALID_PROJECT",
            format!("the base document is invalid: {}", s(&e["message"])),
            "project",
        ));
    }
    let scope = match request_scope(r) {
        Ok(s) => s,
        Err(e) => return Ok(reject(p, r, e, None)),
    };
    let key = s(&r["idempotency_key"]);
    let ops = rows(&r["operations"]);
    if let Some(previous) = p["idempotency"].get(key) {
        if previous["scope"] == scope && previous["operations"] == r["operations"] {
            let mut out = result("replayed", p, r);
            out["scope"] = json!(scope);
            out["new_revision_id"] = previous["result_revision_id"].clone();
            out["changed_entity_ids"] = previous["changed_entity_ids"].clone();
            out["project"] = p.clone();
            return Ok(out);
        }
        return Ok(reject(
            p,
            r,
            Error::new(
                "IDEMPOTENCY_KEY_REUSED",
                "this idempotency key was already used for different operations",
                "request.idempotency_key",
            ),
            Some(scope),
        ));
    }
    let current = s(&p["revision"]["design_revision_id"]);
    let expected = s(&r["expected_revision_id"]);
    let state = p["operating_state"]["state_revision"].as_u64().unwrap();
    if expected != current {
        let history = rows(&p["history"]);
        let found = history
            .iter()
            .position(|h| h["design_revision_id"] == expected);
        let mut since = vec![];
        if let Some(i) = found {
            for h in &history[i + 1..] {
                for e in rows(&h["changed_entity_ids"]) {
                    let e = s(e).to_string();
                    if !since.contains(&e) {
                        since.push(e);
                    }
                }
            }
        }
        let mine = operations::entities(ops);
        let conflicts: Vec<_> = mine.into_iter().filter(|e| since.contains(e)).collect();
        let mut out = result("conflict", p, r);
        out["scope"] = json!(scope);
        out["conflict"] = json!({"expected_revision_id":expected,"current_revision_id":current,"expected_revision_known":found.is_some(),"changed_since_expected_entity_ids":since,"conflicting_entity_ids":conflicts,"resolution":"reload the current revision and reapply; nothing was overwritten"});
        return Ok(out);
    }
    if scope == "operating_state" && r["expected_state_revision"].as_u64() != Some(state) {
        let mut out = result("conflict", p, r);
        out["scope"] = json!(scope);
        out["conflict"] = json!({"expected_revision_id":expected,"current_revision_id":current,"expected_state_revision":r["expected_state_revision"],"current_state_revision":state,"changed_since_expected_entity_ids":["operating_state"],"conflicting_entity_ids":["operating_state"],"resolution":"reload the current operating state and reapply; nothing was overwritten"});
        return Ok(out);
    }
    let mut doc = p.clone();
    let mut changed: Vec<String> = vec![];
    let mut channels: Vec<String> = vec![];
    for (i, op) in ops.iter().enumerate() {
        let path = format!("request.operations[{i}]");
        let applied = if scope == "operating_state" {
            operations::state(&mut doc, op, &path).map(|c| Some((String::new(), c)))
        } else {
            operations::apply(&mut doc, op, &path)
        };
        match applied {
            Err(e) => return Ok(reject(p, r, e, Some(scope))),
            Ok(Some((e, affected))) => {
                if !e.is_empty() && !changed.contains(&e) {
                    changed.push(e);
                }
                for c in affected {
                    if !channels.contains(&c) {
                        channels.push(c);
                    }
                }
            }
            Ok(None) => {}
        }
    }
    let new_revision;
    if scope == "operating_state" {
        if doc["operating_state"]["phase_bits"] == p["operating_state"]["phase_bits"] {
            return Ok(reject(
                p,
                r,
                Error::new(
                    "NO_CHANGE",
                    "the requested word equals the current word",
                    "request.operations",
                ),
                Some(scope),
            ));
        }
        let next = state.checked_add(1).ok_or_else(|| {
            Error::new(
                "INVALID_REVISION",
                "state revision exhausted",
                "operating_state.state_revision",
            )
        })?;
        doc["operating_state"]["state_revision"] = json!(next);
        changed = vec!["operating_state".into()];
        new_revision = current.to_string();
    } else {
        if changed.is_empty() {
            return Ok(reject(
                p,
                r,
                Error::new(
                    "NO_CHANGE",
                    "the operations do not change the design",
                    "request.operations",
                ),
                Some(scope),
            ));
        }
        let number = p["revision"]["number"].as_u64().unwrap() + 1;
        new_revision = revision_id(number);
        doc["revision"] =
            json!({"design_revision_id":new_revision,"number":number,"parent_revision_id":current});
        doc["history"].as_array_mut().unwrap().push(json!({"design_revision_id":new_revision,"parent_revision_id":current,"operations":ops,"changed_entity_ids":changed,"idempotency_key":key}));
    }
    let stale = products::changed(p, &doc);
    for n in &stale {
        if scope == "design" {
            doc["product_inputs"][n]["design_revision_id"] = json!(new_revision);
        } else if PRODUCTS
            .iter()
            .any(|(name, _, phase, _)| *name == n && *phase)
        {
            doc["product_inputs"][n]["state_revision"] =
                doc["operating_state"]["state_revision"].clone();
        }
    }
    doc["idempotency"][key] = json!({"scope":scope,"operations":ops,"result_revision_id":new_revision,"result_state_revision":doc["operating_state"]["state_revision"],"changed_entity_ids":changed});
    let mut issues = validate_project(&doc);
    if !has_errors(&issues) && stale.iter().any(|n| n == "physical_model") {
        match generate_physical(&doc) {
            Ok(physical) => issues.extend(
                rows(&physical["diagnostics"])
                    .iter()
                    .filter(|i| i["severity"] == "error")
                    .cloned(),
            ),
            Err(e) => {
                let mut issue = e.issue();
                issue["affected_commands"] = json!(["05"]);
                issue["repair_action"] = json!(
                    "the proposed geometry cannot be built; the previous revision is unchanged"
                );
                issues.push(issue);
            }
        }
    }
    channels.sort();
    if has_errors(&issues) {
        let mut out = result("rejected", p, r);
        out["scope"] = json!(scope);
        out["issues"] = json!(sorted_issues(
            issues
                .into_iter()
                .filter(|i| i["severity"] == "error")
                .collect()
        ));
        out["changed_entity_ids"] = json!(changed);
        out["affected_channel_ids"] = json!(channels);
        return Ok(out);
    }
    let mut out = result("applied", &doc, r);
    out["scope"] = json!(scope);
    out["new_revision_id"] = json!(new_revision);
    out["changed_entity_ids"] = json!(changed);
    out["affected_channel_ids"] = json!(channels);
    out["invalidation"] = json!({"stale_products":stale,"reusable_products":PRODUCTS.iter().filter(|(n,_,_,_)|!stale.iter().any(|s|s==n)).map(|(n,_,_,_)|*n).collect::<Vec<_>>()});
    out["issues"] = json!(issues);
    out["project"] = doc;
    Ok(out)
}
