use metaclaw_rfdesign::{delivery, project::*, records::*};
use serde_json::{Value, json};
fn request(id: &str, ops: Value) -> Value {
    json!({"expected_revision_id":"rev_0001","idempotency_key":id,"operations":ops})
}
#[test]
fn transaction_is_atomic_revision_bound_and_idempotent() {
    let p = create_project("monolithic_on_die", None).unwrap();
    let saved = p.clone();
    let r = request(
        "patch",
        json!([{"op":"set_parameter","scope":"instance","entity_id":"ant_ch_00","parameter":"patch_length","value":{"value":1.2,"unit":"mm"}}]),
    );
    let result = apply_transaction(&p, &r).unwrap();
    assert_eq!(result["status"], "applied", "{result}");
    assert_eq!(p, saved);
    let q = &result["project"];
    assert_eq!(q["revision"]["design_revision_id"], "rev_0002");
    assert_eq!(apply_transaction(q, &r).unwrap()["status"], "replayed");
    let mut changed = r.clone();
    changed["operations"][0]["value"]["value"] = json!(1.3);
    assert_eq!(
        apply_transaction(q, &changed).unwrap()["issues"][0]["code"],
        "IDEMPOTENCY_KEY_REUSED"
    );
    changed["idempotency_key"] = json!("other");
    let conflict = apply_transaction(q, &changed).unwrap();
    assert_eq!(conflict["status"], "conflict");
    assert_eq!(
        conflict["conflict"]["conflicting_entity_ids"],
        json!(["ant_ch_00"])
    );
    let bad = request(
        "bad",
        json!([{"op":"rename_entity","entity_id":"ant_ch_00","name":"Temporary"},{"op":"set_parameter","scope":"master","entity_id":"master_array","parameter":"dx","value":{"value":0.00001,"unit":"m"}}]),
    );
    assert_eq!(apply_transaction(&p, &bad).unwrap()["status"], "rejected");
    assert_eq!(p, saved);
    let bundle = delivery::export_bundle(q).unwrap();
    assert_eq!(delivery::reopen_source_bundle(&bundle).unwrap(), bundle);
    let mut corrupt = bundle;
    corrupt["physical_model"]["shapes"][0]["net_id"] = json!("wrong");
    assert!(delivery::reopen_source_bundle(&corrupt).is_err());
}
#[test]
fn operating_state_leaves_geometry_and_design_revision_identical() {
    let p = create_project("single_die_aip", None).unwrap();
    let before = generate_physical(&p).unwrap();
    let mut r = request("bits", json!([{"op":"set_phase_word","word":16385}]));
    r["expected_state_revision"] = json!(0);
    let out = apply_transaction(&p, &r).unwrap();
    assert_eq!(out["status"], "applied");
    let q = &out["project"];
    assert_eq!(q["revision"], p["revision"]);
    assert_eq!(q["operating_state"]["state_revision"], 1);
    let after = generate_physical(q).unwrap();
    assert_eq!(before["shapes"], after["shapes"]);
    assert_eq!(before["port_map"], after["port_map"]);
    r["idempotency_key"] = json!("next");
    assert_eq!(apply_transaction(q, &r).unwrap()["status"], "conflict");
}
fn diff(a: &Value, b: &Value, path: &str) -> Option<String> {
    if a == b {
        return None;
    }
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            if a.keys().collect::<Vec<_>>() != b.keys().collect::<Vec<_>>() {
                return Some(format!(
                    "{path}: object keys differ {:?} {:?}",
                    a.keys(),
                    b.keys()
                ));
            }
            for (k, v) in a {
                if let Some(d) = diff(v, &b[k], &format!("{path}.{k}")) {
                    return Some(d);
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!("{path}: array lengths {} != {}", a.len(), b.len()));
            }
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                if let Some(d) = diff(a, b, &format!("{path}[{i}]")) {
                    return Some(d);
                }
            }
        }
        _ => return Some(format!("{path}: {a} != {b}")),
    }
    None
}
#[test]
#[ignore = "reads retained original Python oracle files; no native execution"]
fn original_python_project_and_geometry_differential() {
    let root =
        std::path::PathBuf::from(std::env::var("METACLAW_RFDESIGN_ORACLE").expect("oracle root"));
    let index: Value =
        serde_json::from_slice(&std::fs::read(root.join("INDEX.json")).unwrap()).unwrap();
    let mut failures = vec![];
    let mut count = 0;
    for name in ["die-default", "aip-default"] {
        let v: Value =
            serde_json::from_slice(&std::fs::read(root.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let actual = delivery::export_bundle(&v["project"]).unwrap();
        if let Some(d) = diff(&actual, &v["bundle"], "bundle") {
            failures.push(format!("{name}: {d}"));
        }
        count += 1;
    }
    for row in rows(&index["cases"]) {
        let name = s(&row["name"]);
        let v: Value =
            serde_json::from_slice(&std::fs::read(root.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let out = apply_transaction(&v["project"], &v["request"]).unwrap();
        if out["status"] != v["result"]["status"] {
            failures.push(format!(
                "{name}: status {} != {}: {}",
                out["status"], v["result"]["status"], out["issues"]
            ));
        } else if out["status"] == "applied" {
            if let Some(d) = diff(&out, &v["result"], "result") {
                failures.push(format!("{name}: {d}"));
            }
            match delivery::export_bundle(&out["project"]) {
                Ok(actual) => {
                    if let Some(d) = diff(&actual, &v["bundle"], "bundle") {
                        failures.push(format!("{name}: {d}"));
                    }
                }
                Err(e) => failures.push(format!("{name}: export: {e}")),
            }
        } else {
            let codes = |r: &Value| {
                rows(&r["issues"])
                    .iter()
                    .map(|i| s(&i["code"]).to_string())
                    .collect::<Vec<_>>()
            };
            if codes(&out) != codes(&v["result"]) {
                failures.push(format!("{name}: refusal code differs"));
            }
        }
        count += 1;
    }
    std::fs::write(root.join("RUST_DIFFERENTIAL.json"),serde_json::to_vec_pretty(&json!({"passed":failures.is_empty(),"cases":count,"failures":failures,"native_jobs":0})).unwrap()).unwrap();
    assert!(
        failures.is_empty(),
        "{} failures; first: {:?}",
        failures.len(),
        failures.first()
    );
}
