use metaclaw_runtime::rfic_service::{Config, Service};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
struct Fixture(PathBuf);
impl Fixture {
    fn new(name: &str) -> Self {
        let mut bytes = [0u8; 8];
        getrandom::fill(&mut bytes).unwrap();
        let id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/rfic-service-tests")
            .join(format!("{name}-{id}"));
        fs::create_dir_all(&root).unwrap();
        Self(fs::canonicalize(root).unwrap())
    }
    fn config(&self) -> Config {
        Config {
            root: self.0.join("service"),
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let canonical = fs::canonicalize(&self.0).unwrap();
            let parent = fs::canonicalize(
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/rfic-service-tests"),
            )
            .unwrap();
            assert_eq!(canonical.parent(), Some(parent.as_path()));
            fs::remove_dir_all(canonical).unwrap();
        }
    }
}
fn edit(id: &str, revision: &str) -> Value {
    json!({"expected_revision_id":revision,"idempotency_key":id,"operations":[{"op":"set_parameter","scope":"instance","entity_id":"ant_ch_00","parameter":"patch_length","value":{"value":1.2,"unit":"mm"}}]})
}
#[test]
fn exclusive_root_exact_durable_replay_and_original_bundle() {
    let f = Fixture::new("replay");
    let mut a = Service::open(f.config()).unwrap();
    assert!(Service::open(f.config()).is_err());
    let id = "owner:array";
    a.create("monolithic_on_die", id).unwrap();
    let r = edit("edit01", "rev_0001");
    assert_eq!(a.transact(id, &r).unwrap()["status"], "applied");
    let bundle = a.bundle(id).unwrap();
    assert_eq!(
        bundle["project"]["revision"]["design_revision_id"],
        "rev_0002"
    );
    assert_eq!(a.transact(id, &r).unwrap()["status"], "replayed");
    let mut other = r.clone();
    other["idempotency_key"] = json!("other");
    assert_eq!(a.transact(id, &other).unwrap()["status"], "conflict");
    assert_eq!(a.close().unwrap()["lease_released"], true);
    let mut b = Service::open(f.config()).unwrap();
    assert_eq!(b.bundle(id).unwrap(), bundle);
    assert_eq!(b.transact(id, &r).unwrap()["status"], "replayed");
    assert_eq!(
        b.create("monolithic_on_die", id).unwrap(),
        bundle["project"]
    );
    assert!(b.create("single_die_aip", id).is_err());
    b.close().unwrap();
}
#[test]
fn unacknowledged_partial_write_retains_old_project_and_blocks_mutation() {
    let f = Fixture::new("partial");
    let mut a = Service::open(f.config()).unwrap();
    a.create("monolithic_on_die", "array").unwrap();
    let old = a.get("array").unwrap();
    let partial = f.config().root.join("p0000/00000001.json.partial");
    fs::write(&partial, b"retained interrupted write").unwrap();
    assert!(a.transact("array", &edit("new", "rev_0001")).is_err());
    assert_eq!(a.get("array").unwrap(), old);
    assert_eq!(a.capabilities()["available"], false);
    assert_eq!(a.close().unwrap()["unresolved_write"], true);
    let mut b = Service::open(f.config()).unwrap();
    assert_eq!(b.get("array").unwrap(), old);
    assert_eq!(b.capabilities()["available"], false);
    assert!(b.transact("array", &edit("new", "rev_0001")).is_err());
    b.close().unwrap();
}
#[test]
fn altered_saved_project_refuses_restart_without_overwrite() {
    let f = Fixture::new("corrupt");
    let mut a = Service::open(f.config()).unwrap();
    a.create("monolithic_on_die", "array").unwrap();
    a.transact("array", &edit("edit01", "rev_0001")).unwrap();
    a.close().unwrap();
    let path = f.config().root.join("p0000/00000001.json");
    let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    v["project"]["design"]["masters"]["master_radiator"]["parameters"]["patch_length"]["value"] =
        json!(0.001);
    fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
    let before = fs::read(&path).unwrap();
    assert!(Service::open(f.config()).is_err());
    assert_eq!(fs::read(path).unwrap(), before);
}
#[test]
fn source_import_checks_original_history_geometry_and_owned_identity() {
    let f = Fixture::new("import");
    let mut a = Service::open(f.config()).unwrap();
    a.create("single_die_aip", "aip").unwrap();
    let bundle = a.bundle("aip").unwrap();
    assert_eq!(a.import_source_bundle(&bundle).unwrap(), bundle["project"]);
    let mut bad = bundle.clone();
    bad["physical_model"]["shapes"][0]["id"] = json!("renamed");
    assert!(a.import_source_bundle(&bad).is_err());
    assert_eq!(a.bundle("aip").unwrap(), bundle);
    a.close().unwrap();
}
#[test]
fn refused_atomic_transaction_leaves_no_journal_or_revision() {
    let f = Fixture::new("refusal");
    let mut a = Service::open(f.config()).unwrap();
    a.create("monolithic_on_die", "array").unwrap();
    let before = a.get("array").unwrap();
    let r = json!({"expected_revision_id":"rev_0001","idempotency_key":"invalid","operations":[{"op":"rename_entity","entity_id":"ant_ch_00","name":"Changed"},{"op":"set_layer_thickness","layer_id":"die_ild","thickness_m":12.001e-6}]});
    let result = a.transact("array", &r).unwrap();
    assert_eq!(result["status"], "rejected");
    assert_eq!(a.get("array").unwrap(), before);
    assert!(!f.config().root.join("p0000/00000001.json").exists());
    a.close().unwrap();
}

#[test]
fn historical_design_keeps_first_snapshot_before_phase_changes() {
    let f = Fixture::new("history");
    let mut a = Service::open(f.config()).unwrap();
    let id =
        metaclaw_runtime::rfic_service::canonical_project_id("design_monolithic_on_die").unwrap();
    a.create("monolithic_on_die", id).unwrap();
    assert!(metaclaw_runtime::rfic_service::canonical_project_id("../other").is_err());
    let word = json!({"expected_revision_id":"rev_0001","expected_state_revision":0,"idempotency_key":"bits","operations":[{"op":"set_phase_word","word":1}]});
    a.transact(id, &word).unwrap();
    assert_eq!(
        a.design(id, None).unwrap()["project"]["operating_state"]["register_word"],
        1
    );
    assert_eq!(
        a.design(id, Some("rev_0001")).unwrap()["project"]["operating_state"]["register_word"],
        0
    );
    assert_eq!(a.readiness()["physical_rf_qualified"], false);
    assert_eq!(
        a.readiness()["capabilities"]["beam_evaluate"]["ready"],
        true
    );
    a.close().unwrap();
}

#[test]
fn live_historical_read_refuses_valid_replaced_journal() {
    let f = Fixture::new("live-history");
    let mut a = Service::open(f.config()).unwrap();
    let seed = a.create("monolithic_on_die", "array").unwrap();
    let request = edit("edit01", "rev_0001");
    a.transact("array", &request).unwrap();
    let owned = a.get("array").unwrap();
    let mut alternative = request.clone();
    alternative["operations"][0]["value"]["value"] = json!(1.3);
    let replacement = metaclaw_rfdesign::project::apply_transaction(&seed, &alternative).unwrap();
    assert_eq!(replacement["status"], "applied");
    metaclaw_rfdesign::delivery::replay_project(&replacement["project"]).unwrap();
    let path = f.config().root.join("p0000/00000001.json");
    let mut entry: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    entry["request"] = alternative;
    entry["project"] = replacement["project"].clone();
    fs::write(&path, serde_json::to_vec(&entry).unwrap()).unwrap();
    assert!(
        a.design("array", Some("rev_0002"))
            .unwrap_err()
            .contains("owned current project")
    );
    assert!(a.design("array", Some("rev_0001")).is_err());
    assert_eq!(a.get("array").unwrap(), owned);
    a.close().unwrap();
}

#[test]
fn namespace_survives_restart_and_corrupt_root_cannot_acquire_a_new_owner() {
    let f = Fixture::new("namespace");
    let mut a = Service::open(f.config()).unwrap();
    a.create("monolithic_on_die", "array").unwrap();
    let owner = a.capabilities()["namespace_id"].clone();
    assert_eq!(owner.as_str().unwrap().len(), 32);
    a.close().unwrap();
    let b = Service::open(f.config()).unwrap();
    assert_eq!(b.capabilities()["namespace_id"], owner);
    b.close().unwrap();
    let other = Service::open(Config {
        root: f.0.join("separate"),
    })
    .unwrap();
    assert_ne!(other.capabilities()["namespace_id"], owner);
    other.close().unwrap();
    // Simulate a pre-identity historical tree with an inconsistent journal.
    fs::remove_file(f.config().root.join("namespace.json")).unwrap();
    fs::write(
        f.config().root.join("p0000/00000000.json"),
        b"invalid journal",
    )
    .unwrap();
    assert!(Service::open(f.config()).is_err());
    assert!(!f.config().root.join("namespace.json").exists());
}

#[test]
fn malformed_namespace_is_retained_and_refused() {
    let f = Fixture::new("namespace-corrupt");
    Service::open(f.config()).unwrap().close().unwrap();
    let path = f.config().root.join("namespace.json");
    let raw = br#"{"schema":"metaclaw.rust-rfic-source-namespace/1","namespace_id":"wrong"}"#;
    fs::write(&path, raw).unwrap();
    assert!(Service::open(f.config()).is_err());
    assert_eq!(fs::read(path).unwrap(), raw);
}
