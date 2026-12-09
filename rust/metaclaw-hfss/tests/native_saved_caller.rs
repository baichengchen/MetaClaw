use metaclaw_hfss::native::{
    retained::Inspection,
    saved_caller,
    saved_outputs::{Request, Scope},
};
use serde_json::{Value, json};
use std::path::PathBuf;

fn fixture() -> (Inspection, Value, PathBuf) {
    static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .join(format!(
            "saved-caller-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
    std::fs::create_dir_all(root.join("exports")).unwrap();
    let root = root.canonicalize().unwrap();
    let r = Request {
        scope: Scope::Complete,
        original_run_id: "fixture-only".into(),
        solution: "study_design : DesignSweep".into(),
        frequency_hz: 60e9,
        points_m: vec![[0.; 3]; 5038],
        flux_bounds_m: [-0.01, 0.01, -0.01, 0.01, -0.01, 0.01],
        flux_samples_per_axis: vec![64, 128],
        copper_objects: vec!["metal".into()],
        dielectric_objects: vec!["slab".into()],
    };
    let input = Inspection {
        schema: metaclaw_hfss::native::retained::SCHEMA.into(),
        run_root: root.clone(),
        source_project: root.join("source.aedt"),
        design_name: "HFSSDesign1".into(),
        expected_solution_type: "Modal".into(),
        expected_units: "mm".into(),
        detailed_readback: false,
        saved_outputs: Some(r),
        network_outputs: None,
        expected_scene: None,
        grid_outputs: None,
        far_field_outputs: None,
        power_outputs: None,
        canonical_outputs: None,
    };
    let source = json!({"magnitudes":["1W"],"phases":["0deg"],"port_post_processing":false,"sources":["P1"],"modes":["1"]});
    let result = json!({"schema":"metaclaw.hfss.rust-saved-output/1","output_scope":"complete","original_run_id":"fixture-only","solution":"study_design : DesignSweep","frequency_hz":60e9,"point_count":5038,"E_H_path":root.join("exports/field-samples.json"),"fresh_solve":false,"analyze_calls":0,"native_z_consistency_verified":true,"source_unchanged":true,"independent_reference_qualification":false,"source":source,"s11":[0.,0.],"zin_ohm":[50.,0.],"native_zin_ohm":[50.,0.],"copper_loss_w":0.1,"dielectric_loss_w":0.1,"radiated_power_w":0.8,"closure_over_incident":0.});
    let native = json!({"success":true,"analyze_calls":0,"readback":{"source_project":input.source_project,"source_byte_identical_after_readback":true,"saved_solution_fields_extracted":true,"saved_outputs":result}});
    save(&root.join("exports/SAVED_OUTPUTS.json"), &result);
    save(
        &root.join("exports/field-samples.json"),
        &json!({"points_m":vec![[0.;3];5038],"fields":{"E":vec![[[1.,0.];3];5038],"H":vec![[[2.,0.];3];5038]},"frequency_hz":60e9,"original_run_id":"fixture-only","fresh_solve":false}),
    );
    std::fs::write(
        root.join("exports/network.s1p"),
        "# GHz S RI R 50\n60 0 0\n",
    )
    .unwrap();
    std::fs::write(
        root.join("exports/native-impedance.tab"),
        "Freq [GHz]\tRe(Z(P1,P1)) [ohm]\tIm(Z(P1,P1)) [ohm]\n60\t50\t0\n",
    )
    .unwrap();
    (input, native, root)
}
fn save(path: &std::path::Path, value: &Value) {
    std::fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

#[test]
fn complete_file_admission_keeps_original_owner_and_extraction_only_scope() {
    let (input, native, root) = fixture();
    let r = saved_caller::admit(&input, &native).unwrap();
    assert_eq!(r["original_run_id"], "fixture-only");
    assert_eq!(r["fresh_solve"], false);
    assert_eq!(r["wire_operation"], "inspect");
    assert_eq!(r["independent_reference_qualification"], false);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn subset_wrong_owner_missing_fields_and_corrupt_network_fail_closed() {
    let (input, native, root) = fixture();
    let mut subset = input.clone();
    subset.saved_outputs.as_mut().unwrap().scope = Scope::NetworkOnly;
    assert!(saved_caller::require_complete(&subset).is_err());
    subset.saved_outputs = None;
    assert!(saved_caller::require_complete(&subset).is_err());
    let mut wrong = native.clone();
    wrong["readback"]["saved_outputs"]["original_run_id"] = json!("foreign");
    assert!(saved_caller::admit(&input, &wrong).is_err());
    let fields = root.join("exports/field-samples.json");
    let original = std::fs::read(&fields).unwrap();
    let mut bad: Value = serde_json::from_slice(&original).unwrap();
    bad["fields"]["H"][0] = json!([[1., 0.], [1., 0.]]);
    save(&fields, &bad);
    assert!(saved_caller::admit(&input, &native).is_err());
    std::fs::write(&fields, &original).unwrap();
    bad = serde_json::from_slice(&original).unwrap();
    bad["points_m"][0][0] = json!(0.01);
    save(&fields, &bad);
    assert!(saved_caller::admit(&input, &native).is_err());
    std::fs::write(&fields, &original).unwrap();
    std::fs::write(
        root.join("exports/native-impedance.tab"),
        "Freq [GHz]\tRe(Z(P1,P1)) [ohm]\tIm(Z(P1,P1)) [ohm]\n60\t51\t0\n",
    )
    .unwrap();
    assert!(saved_caller::admit(&input, &native).is_err());
    std::fs::remove_file(&fields).unwrap();
    assert!(saved_caller::admit(&input, &native).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "Explicit retained-file caller admission only; no native launch"]
fn admit_retained_native_extraction_without_rerunning_aedt() {
    let input: Inspection = serde_json::from_slice(
        &std::fs::read(std::env::var_os("METACLAW_HFSS_RETAINED_INPUT").expect("explicit input"))
            .unwrap(),
    )
    .unwrap();
    let native: Value =
        serde_json::from_slice(&std::fs::read(input.run_root.join("native-result.json")).unwrap())
            .unwrap();
    let admitted = saved_caller::admit(&input, &native).unwrap();
    let out =
        PathBuf::from(std::env::var_os("METACLAW_HFSS_ADMISSION_OUTPUT").expect("explicit output"));
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(out)
        .unwrap();
    use std::io::Write;
    file.write_all(serde_json::to_string_pretty(&admitted).unwrap().as_bytes())
        .unwrap();
    file.sync_all().unwrap();
}

#[test]
fn caller_refuses_subset_and_existing_native_owner_before_worker_spawn() {
    use metaclaw_hfss::native::client::{ApiOperation, ApiRequest, execute};
    let (mut input, _, root) = fixture();
    let payload = root.join("input.json");
    let session = root.join("session");
    let request = || ApiRequest {
        schema: "metaclaw.hfss.cli-request/2".into(),
        backend: "rust_native".into(),
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: session.clone(),
        operation: ApiOperation::ExtractSaved {
            payload_file: payload.clone(),
        },
        permit_native_prepare: true,
    };
    input.saved_outputs.as_mut().unwrap().scope = Scope::NetworkOnly;
    save(&payload, &serde_json::to_value(&input).unwrap());
    let error = execute(request()).unwrap_err();
    assert!(error.message.contains("complete saved-output contract"));
    assert!(!session.exists());
    input.saved_outputs.as_mut().unwrap().scope = Scope::Complete;
    save(&payload, &serde_json::to_value(&input).unwrap());
    let error = execute(request()).unwrap_err();
    assert!(error.message.contains("output root already exists"));
    assert!(!session.exists());
    assert!(root.join("exports/SAVED_OUTPUTS.json").exists());
    std::fs::remove_dir_all(root).unwrap();
}

fn canonical_fixture() -> (
    metaclaw_hfss::native::extract::Request,
    metaclaw_hfss::Command,
    Value,
    PathBuf,
) {
    use metaclaw_hfss::{Command, Operation, native::extract};
    let (input, mut native, root) = fixture();
    let request = extract::Request {
        schema: extract::SCHEMA.into(),
        inspection: input,
    };
    let mut command = Command::new(
        Operation::Extract,
        "request-1",
        "export-1",
        "fixture-session",
    );
    command.payload_ref = Some("payload.json".into());
    request.bind(&mut command).unwrap();
    native["command"] = serde_json::to_value(&command).unwrap();
    native["python_calls"] = json!(0);
    native["pyaedt_calls"] = json!(0);
    native["cleanup"] = json!({"cleanup_verified":true,"vendor_quit_acknowledged":true,
        "owned_process_tree":{"active_job_processes":0,"forced_owned_job_termination":false}});
    (request, command, native, root)
}

#[test]
fn canonical_extraction_preserves_original_solve_and_explicit_output_schema() {
    use metaclaw_hfss::{NativeStatus, Operation, native::extract};
    let (request, command, native, root) = canonical_fixture();
    let result = extract::reply(&request, &command, native.clone()).unwrap();
    assert_eq!(result.operation, Operation::Extract);
    assert_eq!(result.native_status, NativeStatus::Completed);
    assert_eq!(result.original_solve_id.as_deref(), Some("fixture-only"));
    assert!(result.solve_id.is_none());
    assert_eq!(result.artifacts.len(), 4);
    assert_eq!(
        result.production_export_role.as_deref(),
        Some(extract::ROLE)
    );
    assert!(result.cleanup_assessment().cleanup_verified);
    assert_eq!(
        result.payload.as_ref().unwrap()["output_admission"]["wire_operation"],
        "extract"
    );
    assert_eq!(
        result.payload.as_ref().unwrap()["independent_reference_qualification"],
        false
    );
    let recovery = extract::reply(
        &request,
        &command,
        json!({"retained_operation":native,
        "recovery_native_calls":0,"recovery_did_not_launch":true}),
    )
    .unwrap();
    assert_eq!(result.artifacts, recovery.artifacts);
    assert_eq!(result.run_id, recovery.run_id);
    assert_eq!(
        recovery.payload.unwrap()["extraction_performed_in_this_request"],
        false
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn canonical_extraction_rejects_source_output_owner_and_cleanup_changes() {
    use metaclaw_hfss::native::extract;
    let (request, command, native, root) = canonical_fixture();
    let mut changed = request.clone();
    changed.inspection.saved_outputs.as_mut().unwrap().points_m[0][0] = 1e-3;
    assert!(changed.check_command(&command).is_err());
    changed = request.clone();
    changed
        .inspection
        .saved_outputs
        .as_mut()
        .unwrap()
        .original_run_id = "another-solve".into();
    assert!(changed.check_command(&command).is_err());
    let mut wrong = native.clone();
    wrong["command"]["request_id"] = json!("foreign");
    assert!(extract::reply(&request, &command, wrong).is_err());
    wrong = native.clone();
    wrong["cleanup"]["owned_process_tree"]["active_job_processes"] = json!(1);
    assert!(extract::reply(&request, &command, wrong).is_err());
    assert!(
        extract::reply(
            &request,
            &command,
            json!({"retained_operation":native,
        "recovery_native_calls":1,"recovery_did_not_launch":false})
        )
        .is_err()
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn canonical_shared_client_recovers_and_replays_without_native_launch() {
    use metaclaw_hfss::{
        HfssClient, Operation,
        native::{
            Request,
            session::{Config, SavedOperation},
        },
    };
    let (request, command, native, root) = canonical_fixture();
    let payload = Request::Extract(Box::new(request));
    save(
        &root.join("command.json"),
        &serde_json::to_value(&command).unwrap(),
    );
    save(
        &root.join("payload.json"),
        &serde_json::to_value(&payload).unwrap(),
    );
    save(
        &root.join("intent.json"),
        &json!({"command":command,"preparation":payload}),
    );
    save(&root.join("native-result.json"), &native);
    let config = Config {
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: root.join("session"),
    };
    let mut client = HfssClient::open_native(config.clone()).unwrap();
    let operation = || SavedOperation::RecoverExtract {
        command_file: root.join("command.json"),
    };
    let completed = client.execute("recover", operation(), false).unwrap();
    assert!(completed.receipt.succeeded);
    assert_eq!(completed.receipt.reply.operation, Operation::Extract);
    assert_eq!(
        completed.receipt.reply.payload.as_ref().unwrap()["recovery_did_not_launch"],
        true
    );
    assert!(client.close().unwrap().cleanup_verified);
    let mut client = HfssClient::resume_native(config).unwrap();
    let replay = client.execute("recover", operation(), false).unwrap();
    assert!(replay.replayed);
    assert_eq!(
        completed.receipt.worker.process.pid,
        replay.receipt.worker.process.pid
    );
    assert!(client.close().unwrap().cleanup_verified);
    std::fs::remove_dir_all(root).unwrap();
}
