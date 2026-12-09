//! Synthetic protocol fixtures only; no vendor execution or physics evidence.
use metaclaw_hfss::{
    Command, HfssClient, Operation,
    native::{self, extract, network_export, retained, session},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "hfss-network-extract-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&p).unwrap();
        fs::create_dir(p.join("exports")).unwrap();
        Self(p)
    }
    fn save(&self, name: &str, v: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn request(&self) -> extract::Request {
        let f: Value =
            serde_json::from_str(include_str!("fixtures/network_export_original.json")).unwrap();
        extract::Request {
            schema: extract::NETWORK_SCHEMA.into(),
            inspection: retained::Inspection {
                schema: retained::SCHEMA.into(),
                run_root: self.0.clone(),
                source_project: self.0.join("original.aedt"),
                design_name: "Design1".into(),
                expected_solution_type: "HFSS Modal Network".into(),
                expected_units: "mm".into(),
                detailed_readback: false,
                saved_outputs: None,
                expected_scene: None,
                grid_outputs: None,
                far_field_outputs: None,
                power_outputs: None,
                canonical_outputs: None,
                network_outputs: Some(
                    serde_json::from_value(f["cases"][1]["request"].clone()).unwrap(),
                ),
            },
        }
    }
    fn native(&self, r: &extract::Request, c: &Command) -> Value {
        fs::write(self.0.join("exports/network.s2p"),"! Synthetic protocol fixture\n! Port[1] = port1\n! Port[2] = port2\n# GHz S MA R 50\n60 .1 30 .8 90 .7 -45 .2 120\n! Gamma 0 1 0 2\n! Port Impedance 48 1 52 -1\n").unwrap();
        let source = json!({"sources":["port1","port2"],"modes":["1","1"],"magnitudes":["1W","0W"],"phases":["0deg","0deg"],"port_post_processing":false});
        let output = r
            .inspection
            .network_outputs
            .as_ref()
            .unwrap()
            .capture(&self.0, &source, &source)
            .unwrap();
        self.save("exports/NETWORK_EXPORT.json", &output);
        self.save("exports/SOURCE_BEFORE.json", &source);
        self.save("exports/SOURCE_AFTER.json", &source);
        json!({"success":true,"command":c,"python_calls":0,"pyaedt_calls":0,"analyze_calls":0,"cleanup":{"cleanup_verified":true,"vendor_quit_acknowledged":true,"owned_process_tree":{"active_job_processes":0,"forced_owned_job_termination":false}},"readback":{"source_project":r.inspection.source_project,"source_byte_identical_after_readback":true,"design":r.inspection.design_name,"setups":["study_design"],"saved_solution_fields_extracted":false,"saved_outputs":null,"network_outputs":output}})
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
fn command(r: &extract::Request) -> Command {
    let mut c = Command::new(Operation::Extract, "request1", "extract1", "session1");
    c.payload_ref = Some("payload.json".into());
    r.bind(&mut c).unwrap();
    c
}
#[test]
fn schema_two_is_network_only_and_old_complete_output_scope_is_preserved() {
    let f = Fixture::new();
    let r = f.request();
    r.validate().unwrap();
    let input: native::Request = serde_json::from_value(json!(r)).unwrap();
    extract::require_scope(&input, true).unwrap();
    assert!(extract::require_scope(&input, false).is_err());
    let mut old = r.clone();
    old.schema = extract::SCHEMA.into();
    assert!(old.validate().is_err());
    let mut missing = r.clone();
    missing.inspection.network_outputs = None;
    assert!(missing.validate().is_err());
    let mut wrong = r;
    wrong.schema = "metaclaw.hfss.native-extraction/3".into();
    assert!(wrong.validate().is_err());
}
#[test]
fn canonical_network_reply_has_exact_original_owner_and_only_declared_artifacts() {
    let f = Fixture::new();
    let r = f.request();
    let c = command(&r);
    let n = f.native(&r, &c);
    let reply = extract::reply(&r, &c, n).unwrap();
    reply.validate().unwrap();
    assert_eq!(reply.operation, Operation::Extract);
    assert!(reply.solve_id.is_none());
    assert_eq!(
        reply.original_solve_id.as_deref(),
        Some(r.original_solve_id().unwrap())
    );
    assert_eq!(
        reply.production_export_role.as_deref(),
        Some(extract::NETWORK_ROLE)
    );
    assert_eq!(
        reply
            .artifacts
            .iter()
            .map(|a| a.role.as_str())
            .collect::<Vec<_>>(),
        vec![
            extract::NETWORK_ROLE,
            "native_s",
            "source_before",
            "source_after"
        ]
    );
    let p = reply.payload.unwrap();
    assert_eq!(p["output_admission"]["output_scope"], "network_only");
    assert_eq!(p["output_admission"]["complete_physical_outputs"], false);
    assert_eq!(p["fresh_solve"], false);
    assert_eq!(p["independent_reference_qualification"], false);
}
#[test]
fn recovery_has_no_export_and_keeps_old_solve_and_operation_identity() {
    let f = Fixture::new();
    let r = f.request();
    let c = command(&r);
    let n = f.native(&r, &c);
    let reply = extract::reply(
        &r,
        &c,
        json!({"retained_operation":n,"recovery_native_calls":0,"recovery_did_not_launch":true}),
    )
    .unwrap();
    assert_eq!(
        reply.original_solve_id.as_deref(),
        Some(r.original_solve_id().unwrap())
    );
    let payload = reply.payload.unwrap();
    assert_eq!(payload["recovery_did_not_launch"], true);
    assert_eq!(payload["extraction_performed_in_this_request"], false);
    assert_eq!(payload["output_admission"]["operation"], "recover_extract");
}
#[test]
fn owner_scope_cleanup_and_output_changes_refuse_instead_of_reusing_wrong_answer() {
    let f = Fixture::new();
    let r = f.request();
    let c = command(&r);
    let n = f.native(&r, &c);
    for (pointer, value) in [
        ("/cleanup/cleanup_verified", json!(false)),
        ("/cleanup/owned_process_tree/active_job_processes", json!(1)),
        ("/command/session_id", json!("foreign")),
        ("/readback/design", json!("foreign")),
        ("/analyze_calls", json!(1)),
    ] {
        let mut bad = n.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(extract::reply(&r, &c, bad).is_err(), "{pointer}");
    }
    let mut changed = r.clone();
    changed
        .inspection
        .network_outputs
        .as_mut()
        .unwrap()
        .original_solve_id = "foreign_solve".into();
    assert!(changed.check_command(&c).is_err());
    let mut changed = r.clone();
    changed
        .inspection
        .network_outputs
        .as_mut()
        .unwrap()
        .include_port_post_processing = Some(true);
    assert!(changed.check_command(&c).is_err());
    assert!(
        extract::reply(
            &r,
            &c,
            json!({"retained_operation":n,"recovery_native_calls":1,"recovery_did_not_launch":true})
        )
        .is_err()
    );
    fs::write(f.0.join("exports/network.s2p"), "corrupt").unwrap();
    assert!(extract::reply(&r, &c, n).is_err());
}
#[test]
fn shared_extraction_admits_new_schema_but_requires_permission_and_fresh_owned_root() {
    let f = Fixture::new();
    let r = f.request();
    f.save("payload.json", &json!(r));
    let session_root = f.0.join("session");
    let mut client = HfssClient::open_native(session::Config {
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: session_root.clone(),
    })
    .unwrap();
    let operation = || session::SavedOperation::Extract {
        payload_file: f.0.join("payload.json"),
    };
    let e = client.execute("network", operation(), false).unwrap_err();
    assert!(e.message.contains("Explicit no-Analyze"));
    assert!(!session_root.join("operations/network").exists());
    let e = client.execute("network", operation(), true).unwrap_err();
    assert!(e.message.contains("already exists"));
    assert!(!session_root.join("operations/network").exists());
    let e = client
        .execute(
            "legacy",
            session::SavedOperation::ExtractSaved {
                payload_file: f.0.join("payload.json"),
            },
            true,
        )
        .unwrap_err();
    assert!(e.message.contains("API and typed payload differ"));
    assert!(client.close().unwrap().cleanup_verified);
}
#[test]
fn canonical_output_request_retains_generic_network_validation() {
    let f = Fixture::new();
    let mut r = f.request();
    r.inspection.network_outputs.as_mut().unwrap().schema = "wrong".into();
    assert!(r.validate().is_err());
    let r = f.request();
    assert_eq!(
        r.inspection.network_outputs.as_ref().unwrap().schema,
        network_export::SCHEMA
    );
}
