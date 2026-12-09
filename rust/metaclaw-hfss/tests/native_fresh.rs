//! Synthetic lifecycle/output tests. None launches AEDT or calls Analyze.
use metaclaw_hfss::{
    Command, HfssClient, Operation,
    native::{self, client, fresh, scene, session},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "h26_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn request(&self) -> fresh::Request {
        fresh::Request {
            schema: fresh::SCHEMA.into(),
            scene: scene::Preparation {
                schema: scene::SCHEMA.into(),
                run_root: self.0.join("native"),
                project_name: "Fresh".into(),
                design_name: "Design1".into(),
                simir: serde_json::from_str(include_str!("fixtures/printed_patch_scene.json"))
                    .unwrap(),
            },
            solve_id: "fresh-design1".into(),
            output_scope: "all_declared_procedural_outputs".into(),
            grid_budget: native::grid_fields::Budget {
                max_points: 100000,
                max_working_bytes: 32 * 1024 * 1024,
                max_file_bytes: 16 * 1024 * 1024,
            },
            analysis_timeout_s: 600,
            cancellation_fence_s: 30,
            canonical_resources: None,
        }
    }
    fn save(&self, path: impl AsRef<std::path::Path>, v: &Value) {
        fs::write(path, serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn network_request(&self) -> fresh::Request {
        let mut r = self.request();
        r.scene.simir =
            serde_json::from_str(include_str!("fixtures/microstrip_scene.json")).unwrap();
        r.scene.simir["studies"][0]["outputs"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
        r
    }
    fn canonical_request(&self, hollow: bool) -> fresh::Request {
        let mut r = self.request();
        r.scene.simir = serde_json::from_str(if hollow {
            include_str!("fixtures/canonical_hollow_scene.json")
        } else {
            include_str!("fixtures/canonical_filter_scene.json")
        })
        .unwrap();
        r.output_scope = "all_declared_canonical_network_outputs".into();
        r.canonical_resources=Some(fresh::CanonicalResources{
            journal_root:self.0.join("host-journal"),user_config:self.0.join("user.XML"),selected_config:"p0sweep_fixture".into(),
            acf:"$begin 'DSOConfig'\nConfigName='p0sweep_fixture'\nDesignType='HFSS'\n$begin 'DSOMachineInfo'\nMachineName='localhost'\nNumEngines=1\nNumCores=4\nIsEnabled=true\nRAMPercent=90\nNumJobCores=0\nNumGPUs=0\nUseAutoSettings=false\nNumVariationsToDistribute=1\n$end 'DSOMachineInfo'\n$end 'DSOConfig'\n".into(),
            expected_source:if hollow{json!({"sources":["P1"],"modes":["2"],"magnitudes":["1W","0W"],"phases":["0deg","0deg"],"port_post_processing":false})}else{json!({"sources":["P1","P2"],"modes":["1","1"],"magnitudes":["1W","0W"],"phases":["0deg","0deg"],"port_post_processing":false})},
            matrix_port_names:if hollow{vec!["P1:1".into(),"P1:2".into()]}else{vec!["P1".into(),"P2".into()]},
        });
        r
    }
    fn network_native(&self, r: &fresh::Request, c: &Command) -> Value {
        fs::create_dir(r.root()).unwrap();
        let plan = r.plan().unwrap();
        assert_eq!(plan.outputs.len(), 1);
        let fresh::Output::Network { request } = &plan.outputs[0] else {
            panic!("network fixture")
        };
        let root = r.root().join("required-output-000");
        fs::create_dir(&root).unwrap();
        let out = root.join("exports");
        fs::create_dir(&out).unwrap();
        let mut text = "! Synthetic protocol fixture\n".to_string();
        for (i, p) in request.port_names.iter().enumerate() {
            text.push_str(&format!("! Port[{}] = {p}\n", i + 1));
        }
        text.push_str("# Hz S MA R 50\n");
        for f in &request.frequencies_hz {
            text.push_str(&format!(
                "{f}{}\n! Gamma{}\n! Port Impedance{}\n",
                " .2 20".repeat(request.port_names.len().pow(2)),
                " 0 1".repeat(request.port_names.len()),
                " 50 0".repeat(request.port_names.len())
            ));
        }
        fs::write(out.join(&request.output_file), text).unwrap();
        let source = json!({"sources":request.port_names,"modes":vec!["1";request.port_names.len()],"magnitudes":request.sources.iter().map(|p|format!("{}W",p.power_w)).collect::<Vec<_>>(),"phases":request.sources.iter().map(|p|format!("{}deg",p.phase_deg)).collect::<Vec<_>>(),"port_post_processing":false});
        let result = request.capture(&root, &source, &source).unwrap();
        for (file, value) in [
            ("NETWORK_EXPORT.json", &result),
            ("SOURCE_BEFORE.json", &source),
            ("SOURCE_AFTER.json", &source),
        ] {
            self.save(out.join(file), value);
        }
        let manifest = json!({"schema":"metaclaw.hfss.fresh-outputs/1","request":r,"plan":plan,"analysis":outcome(),"outputs":[{"output_index":0,"request":plan.outputs[0],"result":result}],"all_declared_outputs_verified":true,"scientific_qualification":false});
        self.save(r.root().join("FRESH_OUTPUTS.json"), &manifest);
        fs::write(r.scene.project_path(), "synthetic project only").unwrap();
        let saved = native::fresh::capture_project(r).unwrap();
        json!({"synthetic_protocol_fixture":true,"command":c,"success":true,"analyze_calls":1,"native_analysis_performed":true,"python_calls":0,"pyaedt_calls":0,"cleanup":{"cleanup_verified":true,"vendor_quit_acknowledged":true,"owned_process_tree":{"active_job_processes":0,"forced_owned_job_termination":false}},"readback":{"plan":r.scene.plan().unwrap(),"verification":{"native_materials_ports_boundaries_setup_mesh_verified":true},"fresh_outputs":manifest,"solved_project_saved":true,"saved_project":saved}})
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
fn command(r: &fresh::Request) -> Command {
    let mut c = Command::new(Operation::SolveFresh, "request1", "fresh1", "session1");
    c.payload_ref = Some("payload.json".into());
    r.bind(&mut c).unwrap();
    c
}
fn outcome() -> Value {
    json!({"terminal":"stopped_unqualified","analyze_calls":1,"stop_calls":0,"native_busy_observed":true,"no_simulation_running_observed":true,"required_output_qualification":false,"elapsed_s":1.0})
}
#[test]
fn all_original_declared_outputs_are_preserved_and_no_unknown_output_is_skipped() {
    let f = Fixture::new();
    let r = f.request();
    let plan = r.plan().unwrap();
    assert_eq!(plan.outputs.len(), 3);
    assert!(matches!(plan.outputs[0], fresh::Output::Network { .. }));
    assert!(matches!(plan.outputs[1], fresh::Output::ComplexGrid { .. }));
    assert!(matches!(plan.outputs[2], fresh::Output::Directivity { .. }));
    assert!(!plan.scientific_qualification);
    assert!(!plan.finite_copper_power_outputs);
    let mut unknown = r.clone();
    unknown.scene.simir["studies"][0]["outputs"][2]["kind"] = json!("copper_power");
    assert!(unknown.plan().is_err());
    let mut small = r.clone();
    small.grid_budget.max_points = 1;
    assert!(small.plan().is_err());
    let mut scoped = r;
    scoped.output_scope = "network_only".into();
    assert!(scoped.plan().is_err());
}
#[test]
fn source_output_and_model_bindings_are_exact() {
    let f = Fixture::new();
    let r = f.request();
    let c = command(&r);
    r.check_command(&c).unwrap();
    for key in [
        "expected_model_sha256",
        "expected_source_sha256",
        "output_scope_sha256",
    ] {
        let mut v = json!(c);
        v[key] = json!("0".repeat(64));
        let other = serde_json::from_value(v).unwrap();
        assert!(r.check_command(&other).is_err());
    }
    let mut changed = r;
    changed.solve_id = "different-solve".into();
    assert!(changed.check_command(&c).is_err());
}
#[test]
fn analysis_status_without_output_admission_is_never_a_solved_result() {
    fresh::qualify_analysis(&outcome()).unwrap();
    for (key, value) in [
        ("terminal", json!("cancelled")),
        ("terminal", json!("timed_out")),
        ("analyze_calls", json!(0)),
        ("analyze_calls", json!(2)),
        ("stop_calls", json!(1)),
        ("no_simulation_running_observed", json!(false)),
        ("required_output_qualification", json!(true)),
        ("elapsed_s", json!(-1)),
    ] {
        let mut v = outcome();
        v[key] = value;
        assert!(fresh::qualify_analysis(&v).is_err());
    }
}
#[test]
fn completed_reply_requires_output_bytes_closed_owner_and_durable_project() {
    let f = Fixture::new();
    let r = f.network_request();
    let c = command(&r);
    let n = f.network_native(&r, &c);
    let reply = fresh::reply(&r, &c, n.clone()).unwrap();
    assert_eq!(reply.solve_id.as_deref(), Some("fresh-design1"));
    assert_eq!(reply.run_id, reply.solve_id);
    assert!(reply.original_solve_id.is_none());
    assert_eq!(reply.artifacts.len(), 5);
    for (pointer, value) in [
        ("/analyze_calls", json!(0)),
        ("/analyze_calls", json!(2)),
        ("/cleanup/cleanup_verified", json!(false)),
        ("/cleanup/owned_process_tree/active_job_processes", json!(1)),
        ("/readback/solved_project_saved", json!(false)),
        (
            "/readback/verification/native_materials_ports_boundaries_setup_mesh_verified",
            json!(false),
        ),
        ("/command/session_id", json!("foreign")),
    ] {
        let mut bad = n.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(fresh::reply(&r, &c, bad).is_err());
    }
    fs::write(r.scene.project_path(), "synthetic project other").unwrap();
    assert!(fresh::reply(&r, &c, n).is_err());
}
#[test]
fn output_loss_corruption_and_order_refuse_without_a_new_solve() {
    let f = Fixture::new();
    let r = f.network_request();
    let c = command(&r);
    let mut n = f.network_native(&r, &c);
    let v = &mut n["readback"]["fresh_outputs"];
    v["outputs"][0]["output_index"] = json!(1);
    f.save(r.root().join("FRESH_OUTPUTS.json"), v);
    assert!(fresh::reply(&r, &c, n).is_err());
}
#[test]
fn read_only_recovery_preserves_original_fresh_identity_without_claiming_another_solve() {
    let f = Fixture::new();
    let r = f.network_request();
    let c = command(&r);
    let n = f.network_native(&r, &c);
    let reply = fresh::reply(
        &r,
        &c,
        json!({"retained_operation":n,"recovery_native_calls":0,"recovery_did_not_launch":true}),
    )
    .unwrap();
    assert_eq!(reply.solve_id.as_deref(), Some("fresh-design1"));
    assert_eq!(
        reply.payload.as_ref().unwrap()["fresh_solve_performed_in_this_request"],
        false
    );
    assert_eq!(
        reply.payload.as_ref().unwrap()["recovery_did_not_launch"],
        true
    );
}
#[test]
fn real_packaged_plan_and_authorization_refusals_run_outside_checkout_without_vendor() {
    let f = Fixture::new();
    let r = f.request();
    let payload = f.0.join("payload.json");
    f.save(&payload, &json!(r));
    let mut session = HfssClient::open_native(session::Config {
        native_worker: PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-hfss-native")),
        session_root: f.0.join("session"),
    })
    .unwrap();
    let got = session
        .execute(
            "plan",
            session::SavedOperation::Plan {
                payload_file: payload.clone(),
            },
            false,
        )
        .unwrap();
    assert!(got.receipt.succeeded);
    assert!(!got.receipt.native_analysis_requested);
    assert_eq!(
        got.receipt.reply.payload.as_ref().unwrap()["native_worker_result"]["fresh_plan"]
            ["outputs"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert!(!r.root().exists());
    assert!(
        session
            .execute(
                "unauthorized",
                session::SavedOperation::SolveFresh {
                    request: r.clone(),
                    authorize_analyze: false
                },
                true
            )
            .is_err()
    );
    assert!(
        session
            .execute(
                "unprepared",
                session::SavedOperation::SolveFresh {
                    request: r,
                    authorize_analyze: true
                },
                false
            )
            .is_err()
    );
    assert!(!f.0.join("session/operations/unauthorized").exists());
    assert!(session.close().unwrap().cleanup_verified);
    let request = client::ApiRequest {
        schema: "metaclaw.hfss.cli-request/2".into(),
        backend: "rust_native".into(),
        native_worker: PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-hfss-native")),
        session_root: f.0.join("denied"),
        operation: client::ApiOperation::SolveFresh {
            payload_file: payload,
            authorize_analyze: false,
        },
        permit_native_prepare: true,
    };
    assert!(request.validate().is_err());
    assert!(!request.session_root.exists());
}
#[test]
fn missing_analyze_flag_is_refused_by_native_worker_before_resource_or_license_work() {
    let f = Fixture::new();
    let r = f.request();
    let c = command(&r);
    f.save(f.0.join("command.json"), &json!(c));
    f.save(f.0.join("payload.json"), &json!(r));
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_metaclaw-hfss-native"))
        .args(["run"])
        .arg(f.0.join("command.json"))
        .arg(f.0.join("reply.json"))
        .arg("--permit-native-prepare")
        .current_dir(&f.0)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!r.root().exists());
    let reply: Value = serde_json::from_slice(&fs::read(f.0.join("reply.json")).unwrap()).unwrap();
    assert_eq!(reply["native_status"], "not_run");
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Analyze permission")
    );
}
#[test]
fn canonical_fresh_preserves_full_network_csv_and_original_resources_without_host_access() {
    let f = Fixture::new();
    for hollow in [false, true] {
        let r = f.canonical_request(hollow);
        let plan = r.plan().unwrap();
        assert_eq!(plan.outputs.len(), 1);
        let fresh::Output::Canonical { request } = &plan.outputs[0] else {
            panic!("canonical output")
        };
        let p = request.plan().unwrap();
        assert_eq!(p.csv_file, "Design_S11.csv");
        assert!(p.network_file.ends_with("_full_network_0.s2p"));
        let resource = r.profile_request().unwrap();
        assert_eq!(
            resource
                .expected
                .discrete_profile_contract
                .unwrap()
                .excitation_count,
            2
        );
        assert!(!r.root().exists());
        assert!(!r.canonical_resources.as_ref().unwrap().user_config.exists());
        for modification in ["missing", "auto", "scope", "ports", "family"] {
            let mut bad = r.clone();
            match modification {
                "missing" => bad.canonical_resources = None,
                "auto" => {
                    let v = bad.canonical_resources.as_mut().unwrap();
                    v.acf = v
                        .acf
                        .replace("UseAutoSettings=false", "UseAutoSettings=true");
                }
                "scope" => bad.output_scope = "all_declared_procedural_outputs".into(),
                "ports" => bad
                    .canonical_resources
                    .as_mut()
                    .unwrap()
                    .matrix_port_names
                    .reverse(),
                "family" => bad.scene.simir = f.request().scene.simir,
                _ => unreachable!(),
            }
            assert!(bad.plan().is_err(), "{modification}");
        }
    }
}
#[test]
fn canonical_real_client_plan_and_missing_analyze_refusal_preserve_no_host_mutation() {
    let f = Fixture::new();
    let r = f.canonical_request(false);
    let file = f.0.join("canonical.json");
    f.save(&file, &json!(r));
    let mut client = HfssClient::open_native(session::Config {
        native_worker: PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-hfss-native")),
        session_root: f.0.join("canonical-client"),
    })
    .unwrap();
    let result = client
        .execute(
            "plan",
            session::SavedOperation::Plan { payload_file: file },
            false,
        )
        .unwrap();
    assert!(result.receipt.succeeded);
    assert_eq!(
        result.receipt.reply.payload.as_ref().unwrap()["native_worker_result"]["fresh_plan"]["outputs"]
            [0]["kind"],
        "canonical"
    );
    assert!(
        client
            .execute(
                "no-analyze",
                session::SavedOperation::SolveFresh {
                    request: r.clone(),
                    authorize_analyze: false
                },
                true
            )
            .is_err()
    );
    assert!(!r.root().exists());
    assert!(
        !r.canonical_resources
            .as_ref()
            .unwrap()
            .journal_root
            .exists()
    );
    assert!(client.close().unwrap().cleanup_verified);
}

#[test]
fn canonical_request_command_binds_configuration_and_complete_output_policy() {
    let f = Fixture::new();
    let r = f.canonical_request(false);
    let c = command(&r);
    let mut changed = r.clone();
    let resources = changed.canonical_resources.as_mut().unwrap();
    resources.selected_config = "p0sweep_changed".into();
    resources.acf = resources.acf.replace("p0sweep_fixture", "p0sweep_changed");
    assert!(changed.plan().is_ok());
    assert!(changed.check_command(&c).is_err());
    let mut changed = r;
    changed.analysis_timeout_s += 1;
    assert!(changed.check_command(&c).is_err());
}
