//! Synthetic extraction lifecycle; no AEDT or Analyze calls.
#[path = "common/power_fixture.rs"]
mod power_fixture;
use metaclaw_hfss::{
    Command, HfssClient, Operation,
    native::{self, extract, power_extract, session},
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
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "hf28_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn request(&self) -> extract::Request {
        extract::Request {
            schema: extract::POWER_SCHEMA.into(),
            inspection: native::retained::Inspection {
                schema: native::retained::SCHEMA.into(),
                run_root: self.0.join("native"),
                source_project: self.0.join("original.aedt"),
                design_name: "HFSSDesign1".into(),
                expected_solution_type: native::V242_MODAL_SOLUTION.into(),
                expected_units: "mm".into(),
                detailed_readback: true,
                saved_outputs: None,
                network_outputs: None,
                grid_outputs: None,
                far_field_outputs: None,
                power_outputs: Some(power_fixture::request()),
                canonical_outputs: None,
                expected_scene: None,
            },
        }
    }
    fn native(&self, r: &extract::Request, c: &Command) -> Value {
        let i = &r.inspection;
        let p = i.power_outputs.as_ref().unwrap();
        fs::create_dir(&i.run_root).unwrap();
        fs::write(
            &i.source_project,
            "Synthetic retained native project - no solve",
        )
        .unwrap();
        fs::copy(&i.source_project, i.copy_path()).unwrap();
        let (result, _) =
            power_fixture::write_fixture(&i.run_root, &i.run_root.join("finite-power"), p);
        let objects = p
            .copper
            .iter()
            .chain(&p.dielectrics)
            .chain(std::iter::once(&p.exterior))
            .map(|o| json!({"name":o.object,"group":"Solids","material":o.material.name}))
            .collect::<Vec<_>>();
        json!({"synthetic_protocol_fixture":true,"success":true,"command":c,"python_calls":0,"pyaedt_calls":0,"analyze_calls":0,"cleanup":{"cleanup_verified":true,"vendor_quit_acknowledged":true,"owned_process_tree":{"active_job_processes":0,"forced_owned_job_termination":false}},"readback":{"source_project":i.source_project,"copy_project":i.copy_path(),"source_byte_identical_after_readback":true,"construction_calls":0,"design":i.design_name,"units":"mm","setups":[p.network.setup_name],"objects":objects,"boundaries":["rad","Radiation"],"excitations":["port1:1","Lumped Port"],"detailed_readback":{"synthetic_only":true},"saved_solution_fields_extracted":false,"saved_finite_power_extracted":true,"saved_outputs":null,"network_outputs":result["network_receipt"],"power_outputs":result}})
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let p = self.0.canonicalize().unwrap();
            assert!(
                p.starts_with(
                    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                        .join("../../tmp")
                        .canonicalize()
                        .unwrap()
                )
            );
            fs::remove_dir_all(p).unwrap();
        }
    }
}
fn command(r: &extract::Request) -> Command {
    let mut c = Command::new(Operation::Extract, "request1", "power1", "session1");
    c.payload_ref = Some("payload.json".into());
    r.bind(&mut c).unwrap();
    c
}
fn save_command(f: &Fixture, r: &extract::Request, c: &Command, n: &Value) -> PathBuf {
    let command = f.0.join("command");
    fs::create_dir(&command).unwrap();
    power_fixture::save(&command.join("command.json"), &json!(c));
    power_fixture::save(&command.join("payload.json"), &json!(r));
    power_fixture::save(
        &r.inspection.run_root.join("intent.json"),
        &json!({"synthetic_protocol_fixture":true,"command":c,"preparation":r}),
    );
    power_fixture::save(&r.inspection.run_root.join("native-result.json"), n);
    command.join("command.json")
}

#[test]
fn real_rust_client_recovers_synthetic_power_artifacts_without_vendor_calls() {
    let f = Fixture::new();
    let r = f.request();
    let c = command(&r);
    let n = f.native(&r, &c);
    let command = save_command(&f, &r, &c, &n);
    let mut client = HfssClient::open_native(session::Config {
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: f.0.join("recovery-session"),
    })
    .unwrap();
    let op = session::SavedOperation::RecoverExtract {
        command_file: command,
    };
    let value = client.execute("recover1", op.clone(), false).unwrap();
    assert!(value.receipt.succeeded);
    assert_eq!(value.receipt.reply.artifacts.len(), 37);
    assert!(!value.receipt.native_analysis_requested);
    assert!(client.execute("recover1", op, false).unwrap().replayed);
    assert!(client.close().unwrap().cleanup_verified);
}

#[test]
#[ignore = "Creates an explicit synthetic protocol fixture for external HTTP acceptance"]
fn emit_synthetic_power_protocol_fixture() {
    let root = PathBuf::from(
        std::env::var_os("METACLAW_SYNTHETIC_POWER_FIXTURE").expect("explicit fixture root"),
    );
    assert!(root.is_absolute() && !root.exists());
    fs::create_dir(&root).unwrap();
    let f = Fixture(root);
    let r = f.request();
    let c = command(&r);
    let n = f.native(&r, &c);
    let command = save_command(&f, &r, &c, &n);
    extract::reply(&r, &c, n).unwrap();
    println!(
        "SYNTHETIC_POWER_FIXTURE={}",
        json!({"command_file":command,"artifacts":37,"native_launches":0,"synthetic_only":true})
    );
    std::mem::forget(f);
}

#[test]
fn schema_five_preserves_isolated_required_outputs_and_original_identity() {
    let f = Fixture::new();
    let r = f.request();
    r.validate().unwrap();
    assert!(r.power_bundle());
    assert_eq!(r.role(), extract::POWER_ROLE);
    let input: native::Request = serde_json::from_value(json!(r)).unwrap();
    extract::require_scope(&input, true).unwrap();
    assert!(extract::require_scope(&input, false).is_err());
    for s in [
        extract::SCHEMA,
        extract::NETWORK_SCHEMA,
        extract::GRID_SCHEMA,
        extract::FAR_FIELD_SCHEMA,
    ] {
        let mut bad = r.clone();
        bad.schema = s.into();
        assert!(bad.validate().is_err());
    }
    for key in [
        "expected_scene",
        "network_outputs",
        "saved_outputs",
        "grid_outputs",
        "far_field_outputs",
    ] {
        let mut v = json!(r);
        v["inspection"][key] = json!({"unadmitted":true});
        assert!(serde_json::from_value::<extract::Request>(v).is_err() || key == "expected_scene");
    }
    let mut bad = r.clone();
    bad.inspection.expected_scene = Some(json!({}));
    assert!(bad.validate().is_err());
    let mut bad = r.clone();
    let powers = bad.inspection.power_outputs.as_mut().unwrap();
    powers.network.frequencies_hz = (0..9).map(|i| 60e9 + i as f64 * 1e8).collect();
    powers.power_frequencies_hz = None;
    assert!(bad.validate().unwrap_err().contains("128-file"));
}
#[test]
fn complete_power_extraction_and_recovery_recompute_all_raw_outputs() {
    let f = Fixture::new();
    let r = f.request();
    let c = command(&r);
    let native = f.native(&r, &c);
    let reply = extract::reply(&r, &c, native.clone()).unwrap();
    assert_eq!(
        reply.original_solve_id.as_deref(),
        Some("retained-original1")
    );
    assert!(reply.solve_id.is_none());
    assert_eq!(reply.artifacts.len(), 37);
    assert_eq!(
        reply.production_export_role.as_deref(),
        Some(extract::POWER_ROLE)
    );
    let recovered=extract::reply(&r,&c,json!({"retained_operation":native.clone(),"recovery_native_calls":0,"recovery_did_not_launch":true})).unwrap();
    assert_eq!(reply.run_id, recovered.run_id);
    assert_eq!(reply.artifacts, recovered.artifacts);
    for pointer in [
        "/cleanup/cleanup_verified",
        "/readback/saved_finite_power_extracted",
        "/readback/source_byte_identical_after_readback",
    ] {
        let mut bad = native.clone();
        *bad.pointer_mut(pointer).unwrap() = json!(false);
        assert!(extract::reply(&r, &c, bad).is_err());
    }
    let raw = r
        .inspection
        .run_root
        .join("finite-power/000-copper_loss_w-000.fld");
    let bytes = fs::read(&raw).unwrap();
    fs::write(&raw, "0.123\n").unwrap();
    assert!(extract::reply(&r, &c, native.clone()).is_err());
    fs::write(raw, bytes).unwrap();
    fs::write(&r.inspection.source_project, "changed").unwrap();
    assert!(extract::reply(&r, &c, native).is_err());
}
#[test]
fn material_conductor_roster_and_native_boundaries_are_not_silently_omitted() {
    let f = Fixture::new();
    let r = f.request();
    let c = command(&r);
    let native = f.native(&r, &c);
    let p = r.inspection.power_outputs.as_ref().unwrap();
    let before = &native["readback"];
    power_extract::verify_model(p, before).unwrap();
    for change in 0..6 {
        let mut bad = before.clone();
        match change {
            0 => {
                bad["objects"].as_array_mut().unwrap().pop();
            }
            1 => {
                bad["objects"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"name":"unaccounted","group":"Solids","material":"matCu"}));
            }
            2 => {
                bad["objects"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"name":"sheetCu","group":"Sheets","material":"copper"}));
            }
            3 => {
                bad["boundaries"] = json!(["rad", "Radiation", "ideal", "Perfect E"]);
            }
            4 => {
                bad["excitations"] = json!(["port1:2", "Lumped Port"]);
            }
            _ => {
                bad["detailed_readback"] = Value::Null;
            }
        }
        assert!(
            power_extract::verify_model(p, &bad).is_err(),
            "mutation {change}"
        );
    }
}
#[test]
fn real_rust_client_power_plan_replay_and_permission_refusal_never_launch_aedt() {
    let f = Fixture::new();
    let r = f.request();
    let path = f.0.join("power.json");
    power_fixture::save(&path, &json!(r));
    let mut client = HfssClient::open_native(session::Config {
        native_worker: PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-hfss-native")),
        session_root: f.0.join("session"),
    })
    .unwrap();
    let op = session::SavedOperation::Plan {
        payload_file: path.clone(),
    };
    let out = client.execute("plan1", op.clone(), false).unwrap();
    assert!(out.receipt.succeeded && !out.replayed);
    assert!(client.execute("plan1", op, false).unwrap().replayed);
    assert!(
        client
            .execute(
                "extract1",
                session::SavedOperation::Extract { payload_file: path },
                false
            )
            .is_err()
    );
    let close = client.close().unwrap();
    assert!(close.cleanup_verified && close.workers_reaped);
}

#[test]
fn corrupt_scientific_output_refuses_replay_but_preserves_independent_cleanup() {
    let f = Fixture::new();
    let r = f.request();
    let c = command(&r);
    let n = f.native(&r, &c);
    let command = save_command(&f, &r, &c, &n);
    let config = session::Config {
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: f.0.join("corruption-session"),
    };
    let mut client = HfssClient::open_native(config.clone()).unwrap();
    client
        .execute(
            "recover",
            session::SavedOperation::RecoverExtract {
                command_file: command,
            },
            false,
        )
        .unwrap();
    let started = config
        .session_root
        .join("operations/recover/attempt/worker/process-started.json");
    let worker_before = fs::read(&started).unwrap();
    let raw = r
        .inspection
        .run_root
        .join("finite-power/000-copper_loss_w-000.fld");
    fs::write(raw, "Corrupt scalar\n0.123\n").unwrap();
    assert!(client.replay("recover").is_err());
    let close = client.close().unwrap();
    assert!(close.workers_reaped && close.cleanup_verified);
    assert!(close.unknown_operations.is_empty());
    let mut client = HfssClient::resume_native(config.clone()).unwrap();
    assert!(client.replay("recover").is_err());
    assert_eq!(fs::read(started).unwrap(), worker_before);
    let retained = r.inspection.run_root.join("native-result.json");
    let mut altered = n.clone();
    altered["cleanup"]["cleanup_verified"] = json!(false);
    power_fixture::save(&retained, &altered);
    assert!(
        client.close().is_err(),
        "corrupt native owner evidence must still block attestation"
    );
    power_fixture::save(&retained, &n);
    let worker = config
        .session_root
        .join("operations/recover/attempt/worker/receipt.json");
    let worker_bytes = fs::read(&worker).unwrap();
    let mut altered: Value = serde_json::from_slice(&worker_bytes).unwrap();
    altered["cleanup"]["worker_reaped"] = json!(false);
    power_fixture::save(&worker, &altered);
    assert!(
        client.close().is_err(),
        "corrupt process ownership must still block attestation"
    );
    fs::write(worker, worker_bytes).unwrap();
    assert!(client.close().unwrap().cleanup_verified);
}
