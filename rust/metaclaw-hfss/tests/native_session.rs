//! Actual Rust worker IPC plus synthetic ownership/failure tests; zero AEDT.
use metaclaw_contracts::ErrorCode;
use metaclaw_hfss::{
    HfssClient,
    native::session::{Config, SavedOperation, SavedStarted},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "ns-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn config(&self) -> Config {
        Config {
            native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
            session_root: self.0.join("session"),
        }
    }
    fn operation(&self, key: &str) -> PathBuf {
        self.0.join("session/operations").join(key)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn resource_profile_readback_replays_exact_bytes_and_refuses_changed_metadata() {
    use metaclaw_hfss::native::resources::{
        DISCRETE_SCHEMA, Discrete, Expected, PROFILE_SCHEMA, ReadRequest,
    };
    let f = Fixture::new();
    let original = include_str!(
        "../../../python/simulation/tests/fixtures/canonical-design/v242-manual-discrete9.prof"
    );
    let path = f.0.join("retained.prof");
    fs::write(&path, original).unwrap();
    let request = ReadRequest {
        schema: PROFILE_SCHEMA.into(),
        source_run_id: "original-native-profile".into(),
        owner_root: f.0.clone(),
        profile_file: path.clone(),
        expected: Expected {
            project: "CanonicalDesign".into(),
            design: "HFSSDesign1".into(),
            setup: "study_design".into(),
            frequency: "77GHz".into(),
            minimum_adaptive_passes: 2,
            discrete_profile_contract: Some(Discrete {
                schema: DISCRETE_SCHEMA.into(),
                sweep: "DesignSweep".into(),
                excitation_count: 2,
                frequency_hz: (0..9).map(|i| 69.3e9 + 1.925e9 * i as f64).collect(),
            }),
        },
    };
    let mut c = HfssClient::open_native(f.config()).unwrap();
    let first = c
        .read_resource_profile("resources", request.clone())
        .unwrap();
    assert_eq!(first["replayed"], false);
    assert_eq!(first["receipt"]["result"]["native_launches"], 0);
    assert_eq!(
        first["receipt"]["result"]["resource_configuration_applied"],
        false
    );
    let close = c.close().unwrap();
    assert_eq!(close.operation_count, 0);
    assert!(close.cleanup_verified);
    let mut c = HfssClient::resume_native(f.config()).unwrap();
    assert_eq!(
        c.read_resource_profile("resources", request.clone())
            .unwrap()["replayed"],
        true
    );
    fs::write(&path, original.replace("09/08/2026", "09/09/2026")).unwrap();
    assert_eq!(
        c.read_resource_profile("resources", request.clone())
            .unwrap_err()
            .code,
        ErrorCode::OwnershipMismatch
    );
    fs::write(&path, original).unwrap();
    let mut other = request.clone();
    other.source_run_id = "another-run".into();
    assert_eq!(
        c.read_resource_profile("resources", other)
            .unwrap_err()
            .code,
        ErrorCode::OwnershipMismatch
    );
    fs::remove_file(f.0.join("session/resource-reads/resources/RESULT.json")).unwrap();
    assert!(c.read_resource_profile("resources", request).is_err());
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn rfic_source_plan_is_bound_durable_replay_and_never_spawns_solver() {
    let f = Fixture::new();
    let cases: Value =
        serde_json::from_str(include_str!("fixtures/rfic_sources_original.json")).unwrap();
    let request: metaclaw_hfss::native::rfic_sources::Request =
        serde_json::from_value(cases["cases"][0]["request"].clone()).unwrap();
    let mut session = HfssClient::open_native(f.config()).unwrap();
    let first = session
        .plan_rfic_sources("source", request.clone())
        .unwrap();
    assert_eq!(first["replayed"], false);
    assert_eq!(first["receipt"]["native_calls"], 0);
    assert_eq!(
        session
            .plan_rfic_sources("source", request.clone())
            .unwrap()["replayed"],
        true
    );
    assert!(session.close().unwrap().cleanup_verified);
    assert!(
        session
            .plan_rfic_sources("source", request.clone())
            .is_err()
    );
    let mut session = HfssClient::resume_native(f.config()).unwrap();
    assert_eq!(
        session
            .plan_rfic_sources("source", request.clone())
            .unwrap()["replayed"],
        true
    );
    let mut changed = request;
    changed.simir["metadata"]["unrelated_retained_source_note"] = json!("changed");
    assert_eq!(
        session
            .plan_rfic_sources("source", changed)
            .unwrap_err()
            .code,
        ErrorCode::OwnershipMismatch
    );
    let closed = session.close().unwrap();
    assert!(closed.cleanup_verified);
    assert_eq!(closed.operation_count, 0);
}

#[test]
fn saved_network_reader_replays_resumes_and_refuses_stale_bytes_without_worker() {
    let f = Fixture::new();
    let exports = f.0.join("exports");
    fs::create_dir(&exports).unwrap();
    let original = "# GHz S RI R 50\n60 .25 -.5\n";
    fs::write(exports.join("network.s1p"), original).unwrap();
    let request = metaclaw_hfss::native::touchstone::ReadRequest {
        exports_root: exports.clone(),
        relative_file: "network.s1p".into(),
        expected_port_count: 1,
        expected_port_names: None,
        expected_frequencies_hz: vec![60e9],
        require_native_medium_rows: false,
        declared_original_solve_id: "original-native-result".into(),
        declared_solution: "Setup : Sweep".into(),
    };
    let mut c = HfssClient::open_native(f.config()).unwrap();
    let first = c.read_network("read", request.clone()).unwrap();
    assert_eq!(first["replayed"], false);
    for flag in [
        "fresh_solve",
        "new_export",
        "source_owner_independently_verified",
        "production_designation",
    ] {
        assert_eq!(first["receipt"][flag], false);
    }
    assert_eq!(first["receipt"]["native_calls"], 0);
    assert_eq!(
        fs::read_dir(f.0.join("session/operations"))
            .unwrap()
            .count(),
        0
    );
    assert_eq!(
        c.read_network("read", request.clone()).unwrap()["replayed"],
        true
    );
    let close = c.close().unwrap();
    assert!(close.cleanup_verified && close.workers_reaped);
    assert_eq!(close.operation_count, 0);
    assert!(c.read_network("closed", request.clone()).is_err());
    let mut c = HfssClient::resume_native(f.config()).unwrap();
    assert_eq!(
        c.read_network("read", request.clone()).unwrap()["replayed"],
        true
    );
    let mut altered = request.clone();
    altered.declared_original_solve_id = "another-result".into();
    assert!(c.read_network("read", altered).is_err());
    fs::write(exports.join("network.s1p"), "# GHz S RI R 50\n60 .3 -.5\n").unwrap();
    assert_eq!(
        c.read_network("read", request.clone()).unwrap_err().code,
        ErrorCode::OwnershipMismatch
    );
    fs::write(exports.join("network.s1p"), original).unwrap();
    let result = f.0.join("session/network-reads/read/RESULT.json");
    fs::remove_file(result).unwrap();
    assert!(c.read_network("read", request).is_err());
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn shared_client_constructs_a_source_bound_microstrip_plan_without_aedt() {
    let f = Fixture::new();
    let payload = f.0.join("payload.json");
    let native = f.0.join("native");
    let p = metaclaw_hfss::native::scene::Preparation {
        schema: metaclaw_hfss::native::scene::SCHEMA.into(),
        run_root: native.clone(),
        project_name: "Microstrip".into(),
        design_name: "Design1".into(),
        simir: serde_json::from_str(include_str!("fixtures/microstrip_scene.json")).unwrap(),
    };
    write(&payload, &serde_json::to_value(&p).unwrap());
    let mut c = HfssClient::open_native(f.config()).unwrap();
    let first = c
        .execute(
            "microstrip",
            SavedOperation::Plan {
                payload_file: payload.clone(),
            },
            false,
        )
        .unwrap();
    assert!(first.receipt.succeeded);
    assert_eq!(
        first.receipt.reply.operation,
        metaclaw_hfss::Operation::Plan
    );
    assert!(!native.exists());
    let replay = c
        .execute(
            "microstrip",
            SavedOperation::Plan {
                payload_file: payload.clone(),
            },
            false,
        )
        .unwrap();
    assert!(replay.replayed);
    assert!(
        c.execute(
            "construction",
            SavedOperation::Prepare {
                payload_file: payload
            },
            false
        )
        .is_err()
    );
    assert!(!f.operation("construction").exists());
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn canonical_simir_caller_uses_the_same_bound_plan_and_refuses_changed_sources() {
    let f = Fixture::new();
    let simir_file = f.0.join("source.json");
    let original: Value =
        serde_json::from_str(include_str!("fixtures/microstrip_scene.json")).unwrap();
    write(&simir_file, &original);
    let native = f.0.join("native");
    let mut c = HfssClient::open_native(f.config()).unwrap();
    let operation = || SavedOperation::PlanSimir {
        simir_file: simir_file.clone(),
        run_root: native.clone(),
        project_name: "Microstrip".into(),
        design_name: "Design1".into(),
    };
    let first = c.execute("canonical", operation(), false).unwrap();
    assert!(first.receipt.succeeded);
    let payload = f.operation("canonical").join("payload.json");
    assert_eq!(read(&payload)["simir"], original);
    assert_eq!(
        read(&payload)["schema"],
        metaclaw_hfss::native::scene::SCHEMA
    );
    let replay = c
        .execute(
            "canonical",
            SavedOperation::Plan {
                payload_file: payload,
            },
            false,
        )
        .unwrap();
    assert!(replay.replayed);
    assert_eq!(
        first.receipt.worker.process.pid,
        replay.receipt.worker.process.pid
    );
    assert!(!native.exists());
    let prepare = SavedOperation::PrepareSimir {
        simir_file: simir_file.clone(),
        run_root: native.clone(),
        project_name: "Microstrip".into(),
        design_name: "Design1".into(),
    };
    assert!(c.execute("requires_permission", prepare, false).is_err());
    assert!(!f.operation("requires_permission").exists());
    let mut changed = original.clone();
    changed["excitations"][0]["power"]["value"] = json!(0.5);
    write(&simir_file, &changed);
    assert!(c.execute("canonical", operation(), false).is_err());
    changed["excitations"][0]["kind"] = json!("wave_port");
    write(&simir_file, &changed);
    assert!(c.execute("unsupported", operation(), false).is_err());
    assert!(!f.operation("unsupported").exists());
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn original_rfic_plan_simir_keeps_projection_and_prepare_requires_explicit_permission() {
    let data: Value =
        serde_json::from_str(include_str!("fixtures/rfic_geometry_original.json")).unwrap();
    for index in [2, 4, 6] {
        let f = Fixture::new();
        let source = f.0.join("simir.json");
        let original = data["cases"][index]["simir"].clone();
        write(&source, &original);
        let mut c = HfssClient::open_native(f.config()).unwrap();
        let operation = || SavedOperation::PlanSimir {
            simir_file: source.clone(),
            run_root: f.0.join("never_native"),
            project_name: "RFIC".into(),
            design_name: "Design1".into(),
        };
        let first = c.execute("rfic_geometry", operation(), false).unwrap();
        assert!(first.receipt.succeeded);
        let reply = serde_json::to_value(&first.receipt.reply).unwrap();
        let result = &reply["payload"]["native_worker_result"];
        assert_eq!(result["vendor_launched"], false);
        assert_eq!(result["plan"]["source_geometry_lowered"], true);
        assert_eq!(result["plan"]["native_construction_admitted"], false);
        assert_eq!(
            read(&f.operation("rfic_geometry").join("payload.json"))["schema"],
            metaclaw_hfss::native::rfic_geometry::PAYLOAD_SCHEMA
        );
        assert!(
            c.execute("rfic_geometry", operation(), false)
                .unwrap()
                .replayed
        );
        let prepare = SavedOperation::PrepareSimir {
            simir_file: source.clone(),
            run_root: f.0.join("never_native"),
            project_name: "RFIC".into(),
            design_name: "Design1".into(),
        };
        let failure = c.execute("not_admitted", prepare, index != 2).unwrap_err();
        if index == 2 {
            assert_eq!(failure.code, ErrorCode::InvalidInput);
            assert!(failure.message.contains("Explicit no-Analyze"));
        }

        assert!(!f.operation("not_admitted").exists());
        assert!(!f.0.join("never_native").exists());
        let mut changed = original;
        changed["metadata"]["note"] = json!("changed");
        write(&source, &changed);
        assert!(c.execute("rfic_geometry", operation(), false).is_err());
        assert!(c.close().unwrap().cleanup_verified);
    }
}

#[test]
fn canonical_connected_pcb_callers_preserve_source_replay_and_prepare_admission() {
    for (family, source, contact_count) in [
        (
            "stepped_impedance_line",
            include_str!("fixtures/stepped_impedance_line_scene.json"),
            2,
        ),
        (
            "open_stub_line",
            include_str!("fixtures/open_stub_line_scene.json"),
            1,
        ),
    ] {
        let f = Fixture::new();
        let simir_file = f.0.join("source.json");
        let original: Value = serde_json::from_str(source).unwrap();
        write(&simir_file, &original);
        let native = f.0.join("never_launched");
        let mut c = HfssClient::open_native(f.config()).unwrap();
        let operation = || SavedOperation::PlanSimir {
            simir_file: simir_file.clone(),
            run_root: native.clone(),
            project_name: "ConnectedPCB".into(),
            design_name: "Design1".into(),
        };
        let first = c.execute(family, operation(), false).unwrap();
        assert!(first.receipt.succeeded);
        assert_eq!(
            first.receipt.reply.native_status,
            metaclaw_hfss::NativeStatus::NotRun
        );
        let reply = serde_json::to_value(&first.receipt.reply).unwrap();
        let plan = &reply["payload"]["native_worker_result"]["plan"];
        assert_eq!(plan["family"], family);
        assert_eq!(
            plan["conductor_contacts"].as_array().unwrap().len(),
            contact_count
        );
        assert_eq!(plan["requested_outputs"], original["studies"][0]["outputs"]);
        assert_eq!(
            read(&f.operation(family).join("payload.json"))["simir"],
            original
        );
        let replay = c.execute(family, operation(), false).unwrap();
        assert!(replay.replayed);
        assert_eq!(
            first.receipt.worker.process.pid,
            replay.receipt.worker.process.pid
        );
        assert!(
            c.execute(
                "prepare",
                SavedOperation::PrepareSimir {
                    simir_file: simir_file.clone(),
                    run_root: native.clone(),
                    project_name: "ConnectedPCB".into(),
                    design_name: "Design1".into(),
                },
                false
            )
            .is_err()
        );
        assert!(!f.operation("prepare").exists());
        let mut changed = original;
        changed["excitations"][0]["power"]["value"] = json!(0.5);
        write(&simir_file, &changed);
        assert!(c.execute(family, operation(), false).is_err());
        assert!(!native.exists());
        assert!(c.close().unwrap().cleanup_verified);
    }
}

#[test]
fn shared_client_general_preparation_plan_replays_without_aedt() {
    use metaclaw_hfss::native::{BoxSpec, PREPARATION_SCHEMA, Preparation};
    let f = Fixture::new();
    let payload = f.0.join("payload.json");
    let native = f.0.join("native");
    let p = Preparation {
        schema: PREPARATION_SCHEMA.into(),
        run_root: native.clone(),
        project_name: "PlanOnly".into(),
        design_name: "Design1".into(),
        solution_type: "DrivenModal".into(),
        objects: vec![BoxSpec {
            name: "Box1".into(),
            origin_m: [0.; 3],
            size_m: [0.001; 3],
            material: "copper".into(),
            solve_inside: true,
        }],
    };
    write(&payload, &serde_json::to_value(&p).unwrap());
    let mut c = HfssClient::open_native(f.config()).unwrap();
    let operation = || SavedOperation::Plan {
        payload_file: payload.clone(),
    };
    let first = c.execute("plan", operation(), false).unwrap();
    assert!(first.receipt.succeeded);
    assert_eq!(
        first.receipt.reply.operation,
        metaclaw_hfss::Operation::Plan
    );
    assert!(!native.exists());
    let second = c.execute("plan", operation(), false).unwrap();
    assert!(second.replayed);
    assert_eq!(
        first.receipt.worker.process.pid,
        second.receipt.worker.process.pid
    );
    assert!(
        c.execute(
            "construct",
            SavedOperation::Prepare {
                payload_file: payload.clone()
            },
            false
        )
        .is_err()
    );
    assert!(!f.operation("construct").exists());
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn shared_client_wrong_preparation_and_inspection_shapes_refuse_before_reservation() {
    let f = Fixture::new();
    let payload = f.0.join("payload.json");
    write(
        &payload,
        &serde_json::json!({"schema":"metaclaw.hfss.rust-retained-inspection/1",
        "run_root":f.0.join("native"),"source_project":f.0.join("source.aedt"),
        "design_name":"Design1","expected_solution_type":"Modal","expected_units":"mm"}),
    );
    let mut c = HfssClient::open_native(f.config()).unwrap();
    assert!(
        c.execute(
            "wrong",
            SavedOperation::Prepare {
                payload_file: payload
            },
            true
        )
        .is_err()
    );
    assert!(!f.operation("wrong").exists());
    assert!(c.close().unwrap().cleanup_verified);
}
fn write(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

#[test]
fn actual_shared_client_replays_and_resumes_without_second_worker() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    let id = c.session_id().to_string();
    let first = c
        .execute("caps", SavedOperation::Capabilities, false)
        .unwrap();
    assert!(first.receipt.succeeded && !first.replayed);
    assert_eq!(first.receipt.python_calls, 0);
    let pid = first.receipt.worker.process.pid;
    let replay = c
        .execute("caps", SavedOperation::Capabilities, false)
        .unwrap();
    assert!(replay.replayed);
    assert_eq!(pid, replay.receipt.worker.process.pid);
    let close = c.close().unwrap();
    assert!(close.cleanup_verified && close.workers_reaped);
    assert_eq!(close.operation_count, 1);
    assert!(close.unknown_operations.is_empty());
    let mut c = HfssClient::resume_native(f.config()).unwrap();
    assert_eq!(c.session_id(), id);
    let replay = c
        .execute("caps", SavedOperation::Capabilities, false)
        .unwrap();
    assert!(replay.replayed);
    assert_eq!(pid, replay.receipt.worker.process.pid);
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn unknown_completion_never_retries_and_reconciles_existing_receipt() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    let first = c
        .execute("caps", SavedOperation::Capabilities, false)
        .unwrap();
    c.close().unwrap();
    fs::rename(
        f.operation("caps").join("DONE.json"),
        f.operation("caps").join("lost-terminal-retained.json"),
    )
    .unwrap();
    let mut c = HfssClient::resume_native(f.config()).unwrap();
    assert_eq!(
        c.execute("caps", SavedOperation::Capabilities, false)
            .unwrap_err()
            .code,
        ErrorCode::UnknownCompletion
    );
    let recovered = c.reconcile("caps").unwrap();
    assert!(recovered.reconciled);
    assert_eq!(
        first.receipt.worker.process.pid,
        recovered.receipt.worker.process.pid
    );
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn exclusive_session_lease_and_closed_client_are_enforced() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    assert_eq!(
        HfssClient::resume_native(f.config()).unwrap_err().code,
        ErrorCode::ResourceUnavailable
    );
    c.close().unwrap();
    assert_eq!(
        c.execute("caps", SavedOperation::Capabilities, false)
            .unwrap_err()
            .code,
        ErrorCode::ResourceUnavailable
    );
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn changed_reservation_and_worker_receipt_are_rejected() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    c.execute("caps", SavedOperation::Capabilities, false)
        .unwrap();
    let intent = f.operation("caps").join("INTENT.json");
    let original = read(&intent);
    let mut wrong = original.clone();
    wrong["command"]["session_id"] = "foreign".into();
    write(&intent, &wrong);
    assert_eq!(
        c.execute("caps", SavedOperation::Capabilities, false)
            .unwrap_err()
            .code,
        ErrorCode::OwnershipMismatch
    );
    write(&intent, &original);
    let done = f.operation("caps").join("DONE.json");
    let original = read(&done);
    let mut wrong = original.clone();
    wrong["worker"]["exit_code"] = 1.into();
    write(&done, &wrong);
    assert!(
        c.execute("caps", SavedOperation::Capabilities, false)
            .is_err()
    );
    write(&done, &original);
    c.close().unwrap();
}

#[test]
fn inherited_worker_without_reaping_evidence_blocks_resume() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    c.execute("caps", SavedOperation::Capabilities, false)
        .unwrap();
    c.close().unwrap();
    let worker = f.operation("caps").join("attempt/worker/receipt.json");
    fs::rename(&worker, worker.with_file_name("retained-receipt.json")).unwrap();
    assert_eq!(
        HfssClient::resume_native(f.config()).unwrap_err().code,
        ErrorCode::ResourceUnavailable
    );
}

#[test]
fn inherited_recovery_worker_is_not_hidden_by_completed_original_attempt() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    c.execute("caps", SavedOperation::Capabilities, false)
        .unwrap();
    c.close().unwrap();
    let recovery = f.operation("caps").join("recovery-interrupted/worker");
    fs::create_dir_all(&recovery).unwrap();
    fs::copy(
        f.operation("caps").join("attempt/worker/request.json"),
        recovery.join("request.json"),
    )
    .unwrap();
    assert_eq!(
        HfssClient::resume_native(f.config()).unwrap_err().code,
        ErrorCode::ResourceUnavailable
    );
}

#[test]
fn inherited_reaping_must_match_the_actual_started_process() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    c.execute("caps", SavedOperation::Capabilities, false)
        .unwrap();
    c.close().unwrap();
    let started = f
        .operation("caps")
        .join("attempt/worker/process-started.json");
    let mut identity = read(&started);
    identity["pid"] = 1.into();
    write(&started, &identity);
    assert_eq!(
        HfssClient::resume_native(f.config()).unwrap_err().code,
        ErrorCode::ResourceUnavailable
    );
}

fn extraction_input(f: &Fixture) -> metaclaw_hfss::native::retained::Inspection {
    use metaclaw_hfss::native::{retained, saved_outputs};
    retained::Inspection {
        schema: retained::SCHEMA.into(),
        run_root: f.0.join("native"),
        source_project: f.0.join("source.aedt"),
        design_name: "HFSSDesign1".into(),
        expected_solution_type: "Modal".into(),
        expected_units: "mm".into(),
        detailed_readback: false,
        network_outputs: None,
        expected_scene: None,
        grid_outputs: None,
        far_field_outputs: None,
        power_outputs: None,
        canonical_outputs: None,
        saved_outputs: Some(saved_outputs::Request {
            scope: saved_outputs::Scope::Complete,
            original_run_id: "fixture-only".into(),
            solution: "study_design : DesignSweep".into(),
            frequency_hz: 60e9,
            points_m: vec![[0.; 3]; 5038],
            flux_bounds_m: [-0.01, 0.01, -0.01, 0.01, -0.01, 0.01],
            flux_samples_per_axis: vec![64, 128],
            copper_objects: vec!["metal".into()],
            dielectric_objects: vec!["slab".into()],
        }),
    }
}

#[test]
fn saved_extraction_requires_permission_and_fresh_root_before_reservation() {
    let f = Fixture::new();
    let input = extraction_input(&f);
    let payload = f.0.join("payload.json");
    write(&payload, &serde_json::to_value(&input).unwrap());
    let mut c = HfssClient::open_native(f.config()).unwrap();
    assert!(
        c.execute(
            "extract",
            SavedOperation::ExtractSaved {
                payload_file: payload.clone()
            },
            false
        )
        .is_err()
    );
    assert!(!f.operation("extract").exists());
    fs::create_dir(&input.run_root).unwrap();
    assert!(
        c.execute(
            "extract",
            SavedOperation::ExtractSaved {
                payload_file: payload
            },
            true
        )
        .is_err()
    );
    assert!(!f.operation("extract").exists());
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn saved_recovery_requires_standard_payload_before_reserving_or_spawning() {
    let f = Fixture::new();
    let input = extraction_input(&f);
    write(
        &f.0.join("different.json"),
        &serde_json::to_value(&input).unwrap(),
    );
    let mut command = metaclaw_hfss::Command::new(
        metaclaw_hfss::Operation::Inspect,
        "old-request",
        "old-operation",
        "old-session",
    );
    command.payload_ref = Some("different.json".into());
    let path = f.0.join("command.json");
    write(&path, &serde_json::to_value(&command).unwrap());
    let mut c = HfssClient::open_native(f.config()).unwrap();
    assert!(
        c.execute(
            "recovery",
            SavedOperation::RecoverSaved { command_file: path },
            false
        )
        .is_err()
    );
    assert!(!f.operation("recovery").exists());
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn moved_session_and_changed_worker_binding_cannot_be_adopted() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    c.close().unwrap();
    let manifest = f.0.join("session/session.json");
    let original = read(&manifest);
    let mut wrong = original.clone();
    wrong["worker"]["bytes"] = 1.into();
    write(&manifest, &wrong);
    assert_eq!(
        HfssClient::resume_native(f.config()).unwrap_err().code,
        ErrorCode::OwnershipMismatch
    );
    write(&manifest, &original);
    let moved = f.0.join("moved");
    fs::rename(f.config().session_root, &moved).unwrap();
    let mut config = f.config();
    config.session_root = moved;
    assert_eq!(
        HfssClient::resume_native(config).unwrap_err().code,
        ErrorCode::OwnershipMismatch
    );
}

#[test]
fn cancellation_uses_actual_owned_rust_worker_and_explicit_wait() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    let flight = match c
        .start("cancel-caps", SavedOperation::Capabilities, false)
        .unwrap()
    {
        SavedStarted::Running(flight) => flight,
        SavedStarted::Replayed(_) => panic!("fresh key replayed"),
    };
    assert!(flight.identity().is_some());
    let outcome = flight.cancel_and_wait();
    // The tiny no-AEDT capabilities operation may complete before observing
    // cancellation. Either outcome is retained; this is not vendor cancellation.
    if let Ok(outcome) = outcome {
        assert!(outcome.receipt.worker.cleanup.worker_reaped);
    }
    let close = c.close().unwrap();
    assert!(close.workers_reaped);
}

#[test]
fn traversal_and_unknown_operations_refuse_before_worker_dispatch() {
    let f = Fixture::new();
    let mut c = HfssClient::open_native(f.config()).unwrap();
    assert!(
        c.execute("../foreign", SavedOperation::Capabilities, false)
            .is_err()
    );
    let unsupported = serde_json::json!({"kind":"solve_fresh"});
    assert!(serde_json::from_value::<SavedOperation>(unsupported).is_err());
    assert_eq!(
        fs::read_dir(f.0.join("session/operations"))
            .unwrap()
            .count(),
        0
    );
    assert!(c.close().unwrap().cleanup_verified);
}

#[test]
fn canonical_finite_patch_routes_to_unchanged_constructor_without_vendor_launch() {
    let f = Fixture::new();
    let original: Value =
        serde_json::from_str(include_str!("fixtures/frozen_patch_c03.json")).unwrap();
    let simir_file = f.0.join("patch.json");
    write(&simir_file, &original);
    let manual = metaclaw_hfss::native::patch::Preparation {
        schema: metaclaw_hfss::native::patch::SCHEMA.into(),
        run_root: f.0.join("native"),
        project_name: "CanonicalDesign".into(),
        design_name: "HFSSDesign1".into(),
        simir: original.clone(),
    };
    let mut c = HfssClient::open_native(f.config()).unwrap();
    let operation = || SavedOperation::PlanSimir {
        simir_file: simir_file.clone(),
        run_root: manual.run_root.clone(),
        project_name: manual.project_name.clone(),
        design_name: manual.design_name.clone(),
    };
    let result = c.execute("patch", operation(), false).unwrap();
    assert!(result.receipt.succeeded && !result.receipt.native_analysis_requested);
    let native = &result.receipt.reply.payload.as_ref().unwrap()["native_worker_result"];
    assert_eq!(
        native["preparation_schema"],
        metaclaw_hfss::native::patch::SCHEMA
    );
    assert_eq!(
        native["plan"],
        serde_json::to_value(manual.plan().unwrap()).unwrap()
    );
    assert_eq!(native["field_output_point_count"], 5038);
    assert_eq!(native["vendor_launched"], false);
    assert_eq!(
        read(&f.operation("patch").join("payload.json")),
        serde_json::to_value(&manual).unwrap()
    );
    let worker = result.receipt.worker.process.pid;
    assert_eq!(
        c.execute("patch", operation(), false)
            .unwrap()
            .receipt
            .worker
            .process
            .pid,
        worker
    );
    assert!(
        c.execute(
            "no-permit",
            SavedOperation::PrepareSimir {
                simir_file: simir_file.clone(),
                run_root: manual.run_root.clone(),
                project_name: manual.project_name.clone(),
                design_name: manual.design_name.clone(),
            },
            false
        )
        .is_err()
    );
    assert!(!f.operation("no-permit").exists());
    assert!(!manual.run_root.exists());
    for (index, (pointer, value)) in [
        (
            "/materials/0/domains/em/relative_permittivity/value",
            json!(2.56),
        ),
        (
            "/metadata/canonical_design/request/candidate/id",
            json!("Unfrozen"),
        ),
        (
            "/metadata/canonical_design/request/hfss_numerics/conductor_model",
            json!("pec"),
        ),
        (
            "/metadata/canonical_design/request/hfss_numerics/field_samples/normalization",
            json!("arbitrary"),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut bad = original.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        write(&simir_file, &bad);
        let key = format!("refuse{index}");
        assert!(c.execute(&key, operation(), false).is_err());
        assert!(!f.operation(&key).exists());
    }
    assert!(c.close().unwrap().cleanup_verified);
}
