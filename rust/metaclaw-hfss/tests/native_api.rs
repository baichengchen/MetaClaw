use metaclaw_hfss::native::client::{ApiOperation, ApiRequest, execute};
use std::path::PathBuf;
fn root(label: &str) -> PathBuf {
    let path = std::env::current_dir()
        .unwrap()
        .join("../../tmp")
        .canonicalize()
        .unwrap()
        .join(format!(
            "rust-native-api-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    assert!(path.is_absolute());
    path
}
#[test]
fn actual_native_worker_capabilities_use_no_python_or_aedt() {
    let root = root("capabilities");
    let r = execute(ApiRequest {
        schema: "metaclaw.hfss.cli-request/2".into(),
        backend: "rust_native".into(),
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: root.clone(),
        operation: ApiOperation::Capabilities,
        permit_native_prepare: false,
    })
    .unwrap();
    assert!(r.succeeded);
    assert!(r.native_cleanup_verified);
    assert_eq!(r.python_calls, 0);
    assert!(!r.native_analysis_requested);
    assert!(!r.fallback_performed);
    assert!(r.worker.cleanup.worker_reaped);
    assert_eq!(
        r.reply.payload.unwrap()["native_worker_result"]["backend"],
        "rust-v242-scripting-grpc"
    );
    std::fs::remove_dir_all(root).unwrap();
}
#[test]
fn explicit_backend_and_native_admission_fail_before_spawn() {
    let root = root("refusal");
    let mut r = ApiRequest {
        schema: "metaclaw.hfss.cli-request/2".into(),
        backend: "rust_native".into(),
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: root.clone(),
        operation: ApiOperation::Inspect {
            payload_file: root.join("not-opened.json"),
        },
        permit_native_prepare: false,
    };
    assert!(r.validate().is_err());
    assert!(!root.exists());
    r.operation = ApiOperation::ExtractSaved {
        payload_file: root.join("not-opened.json"),
    };
    assert!(r.validate().is_err());
    assert!(!root.exists());
    r.operation = ApiOperation::Capabilities;
    r.backend = "auto".into();
    assert!(r.validate().is_err());
    assert!(!root.exists());
}
#[test]
fn unsupported_operations_and_mixed_python_configuration_are_not_fallback() {
    for operation in ["solve_fresh", "cancel_all", "shell", "extract"] {
        let value = serde_json::json!({"schema":"metaclaw.hfss.cli-request/2","backend":"rust_native","native_worker":"C:/worker.exe","session_root":"C:/new","operation":{"kind":operation}});
        assert!(serde_json::from_value::<ApiRequest>(value).is_err());
    }
    let value = serde_json::json!({"schema":"metaclaw.hfss.cli-request/2","backend":"rust_native","native_worker":"C:/worker.exe","python":"C:/python.exe","session_root":"C:/new","operation":{"kind":"capabilities"}});
    assert!(serde_json::from_value::<ApiRequest>(value).is_err());
}

#[test]
fn pure_plan_never_adopts_an_existing_native_result() {
    let fixture = root("plan");
    std::fs::create_dir(&fixture).unwrap();
    let native = fixture.join("native");
    std::fs::create_dir(&native).unwrap();
    std::fs::write(
        native.join("native-result.json"),
        r#"{"command":"foreign","success":true}"#,
    )
    .unwrap();
    let payload = fixture.join("payload.json");
    std::fs::write(&payload,serde_json::to_vec(&serde_json::json!({"schema":"metaclaw.hfss.rust-retained-inspection/1","run_root":native,"source_project":fixture.join("read-only.aedt"),"design_name":"HFSSDesign1","expected_solution_type":"Modal","expected_units":"mm"})).unwrap()).unwrap();
    let r = execute(ApiRequest {
        schema: "metaclaw.hfss.cli-request/2".into(),
        backend: "rust_native".into(),
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: fixture.join("session"),
        operation: ApiOperation::Plan {
            payload_file: payload,
        },
        permit_native_prepare: false,
    })
    .unwrap();
    assert!(r.succeeded);
    assert!(r.native_result.is_none());
    assert!(!r.native_analysis_requested);
    assert_eq!(
        std::fs::read_to_string(native.join("native-result.json")).unwrap(),
        r#"{"command":"foreign","success":true}"#
    );
    std::fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn full_patch_plan_retains_input_without_oversized_reply() {
    let fixture = root("patch-plan");
    std::fs::create_dir(&fixture).unwrap();
    let simir: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/frozen_patch_c03.json")).unwrap();
    let preparation = serde_json::json!({"schema":"metaclaw.hfss.rust-native-patch-preparation/1","run_root":fixture.join("native"),"project_name":"Patch","design_name":"HFSSDesign1","simir":simir});
    let payload = fixture.join("payload.json");
    std::fs::write(&payload, serde_json::to_vec(&preparation).unwrap()).unwrap();
    let r = execute(ApiRequest {
        schema: "metaclaw.hfss.cli-request/2".into(),
        backend: "rust_native".into(),
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: fixture.join("session"),
        operation: ApiOperation::Plan {
            payload_file: payload,
        },
        permit_native_prepare: false,
    })
    .unwrap();
    assert!(r.succeeded);
    assert!(r.native_result.is_none());
    assert_eq!(r.python_calls, 0);
    let result = &r.reply.payload.as_ref().unwrap()["native_worker_result"];
    assert_eq!(result["vendor_launched"], false);
    assert_eq!(result["field_output_point_count"], 5038);
    let retained: serde_json::Value = serde_json::from_slice(
        &std::fs::read(result["complete_input_retained_at"].as_str().unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(retained["simir"], simir);
    assert!(serde_json::to_vec(&r.reply).unwrap().len() < 65536);
    std::fs::remove_dir_all(fixture).unwrap();
}
