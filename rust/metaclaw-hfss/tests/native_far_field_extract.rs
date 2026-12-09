//! Synthetic protocol checks and real no-vendor Rust client execution.
use metaclaw_hfss::{
    Command, HfssClient, Operation,
    native::{self, extract, far_field as f, session, simir_far_field},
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
                "hf25_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn request(&self) -> simir_far_field::Request {
        let mut s: Value =
            serde_json::from_str(include_str!("fixtures/printed_patch_scene.json")).unwrap();
        let sphere = &mut s["studies"][0]["outputs"][2]["properties"]["sphere"];
        sphere["theta"]["step"]["value"] = json!(90.);
        sphere["phi"]["step"]["value"] = json!(180.);
        fs::write(self.0.join("simir.json"), serde_json::to_vec(&s).unwrap()).unwrap();
        simir_far_field::Request {
            simir_file: self.0.join("simir.json"),
            run_root: self.0.join("native"),
            source_project: self.0.join("original.aedt"),
            design_name: "Design1".into(),
            original_solve_id: "original-solve1".into(),
            output_index: 2,
            output_scope: "far_field_directivity_only".into(),
        }
    }
    fn native(&self, r: &extract::Request, c: &Command) -> Value {
        let root = &r.inspection.run_root;
        fs::create_dir(root).unwrap();
        let ex = root.join("exports");
        fs::create_dir(&ex).unwrap();
        let o = r.inspection.far_field_outputs.as_ref().unwrap();
        let plan = o.plan().unwrap();
        let scene = o.scene.plan().unwrap();
        let source = json!({"sources":["port1"],"modes":["1"],"magnitudes":[format!("{}W",scene.ports[0].power_w)],"phases":[format!("{}deg",scene.ports[0].phase_deg)],"port_post_processing":false});
        let mut csv = "Freq [GHz],Theta [deg],Phi [deg],dB(DirectivityTotal) []\n".to_string();
        for (p, phi) in plan.phi_deg.iter().enumerate() {
            for (t, theta) in plan.theta_deg.iter().enumerate() {
                csv.push_str(&format!("60,{theta},{phi},{}\n", p * 10 + t));
            }
        }
        fs::write(ex.join("Directivity.csv"), &csv).unwrap();
        let result = json!({"schema":"metaclaw.hfss.native-directivity-export/1","plan":plan,"pattern":f::parse_csv(&csv,&plan).unwrap(),"source_before":source,"source_after":source,"csv_path":ex.join("Directivity.csv"),"report_cleanup_verified":true,"owned_report_name":f::OWNED_REPORT,"fresh_solve":false,"analyze_calls":0,"full_power_outputs":false,"independent_reference_qualification":false});
        f::capture(root, o, &result).unwrap();
        let setup = &scene.setup;
        let mut saved = format!(
            "$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$begin 'AnalysisSetup'\n$begin 'SolveSetups'\n$begin '{}'\nMinimumPasses={}\nMinimumConvergedPasses={}\nMaximumPasses={}\n",
            setup.id, setup.minimum_passes, setup.minimum_converged_passes, setup.maximum_passes
        );
        for sw in &setup.sweeps {
            saved.push_str(&format!(
                "$begin '{}'\nRangeCount={}\nSaveFields={}\nSaveRadFields={}\n$end '{}'\n",
                sw.name, sw.points, sw.save_fields, sw.save_rad_fields, sw.name
            ));
        }
        saved.push_str(&format!("$end '{}'\n$end 'SolveSetups'\n$end 'AnalysisSetup'\n$begin 'RadField'\n$begin 'FarFieldSetups'\n",setup.id));
        for sphere in &scene.far_field_spheres {
            saved.push_str(&format!("$begin '{}'\n", sphere.name));
            let args = sphere.arguments();
            for kv in args.as_array().unwrap()[1..].as_chunks::<2>().0 {
                let key = kv[0].as_str().unwrap().strip_suffix(":=").unwrap();
                let v = kv[1]
                    .as_str()
                    .map(|s| format!("'{s}'"))
                    .unwrap_or_else(|| kv[1].to_string());
                saved.push_str(&format!("{key}={v}\n"));
            }
            saved.push_str(&format!("$end '{}'\n", sphere.name));
        }
        saved.push_str(
            "$end 'FarFieldSetups'\n$end 'RadField'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n",
        );
        fs::write(&r.inspection.source_project, &saved).unwrap();
        fs::write(r.inspection.copy_path(), saved).unwrap();
        json!({"synthetic_protocol_fixture":true,"success":true,"command":c,"python_calls":0,"pyaedt_calls":0,"analyze_calls":0,"cleanup":{"cleanup_verified":true,"vendor_quit_acknowledged":true,"owned_process_tree":{"active_job_processes":0,"forced_owned_job_termination":false}},"readback":{"source_project":r.inspection.source_project,"copy_project":r.inspection.copy_path(),"source_byte_identical_after_readback":true,"construction_calls":0,"design":r.inspection.design_name,"scene_readback":{"plan":scene,"verification":{"native_materials_ports_boundaries_setup_mesh_verified":true}},"saved_solution_fields_extracted":false,"saved_far_field_extracted":true,"saved_outputs":null,"network_outputs":null,"grid_outputs":null,"far_field_outputs":result}})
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
    let mut c = Command::new(Operation::Extract, "request1", "far1", "session1");
    c.payload_ref = Some("payload.json".into());
    r.bind(&mut c).unwrap();
    c
}
#[test]
fn schema_four_isolated_scope_preserves_legacy_extraction_schemas() {
    let fixture = Fixture::new();
    let r = fixture.request().lower().unwrap();
    assert!(r.far_field_only());
    assert_eq!(r.role(), extract::FAR_FIELD_ROLE);
    let request: native::Request = serde_json::from_value(json!(r)).unwrap();
    extract::require_scope(&request, true).unwrap();
    assert!(extract::require_scope(&request, false).is_err());
    for schema in [
        extract::SCHEMA,
        extract::NETWORK_SCHEMA,
        extract::GRID_SCHEMA,
    ] {
        let mut bad = r.clone();
        bad.schema = schema.into();
        assert!(bad.validate().is_err());
    }
    let mut bad = r.clone();
    bad.inspection.expected_scene = None;
    assert!(bad.validate().is_err());
    let mut bad = r.clone();
    bad.inspection
        .far_field_outputs
        .as_mut()
        .unwrap()
        .original_solve_id = "../foreign".into();
    assert!(bad.validate().is_err());
    let mut bad = r;
    bad.inspection.far_field_outputs = None;
    assert!(bad.validate().is_err());
}
#[test]
fn four_artifacts_and_zero_launch_recovery_keep_original_solve_distinct() {
    let fixture = Fixture::new();
    let r = fixture.request().lower().unwrap();
    let c = command(&r);
    let n = fixture.native(&r, &c);
    let reply = extract::reply(&r, &c, n.clone()).unwrap();
    assert_eq!(reply.artifacts.len(), 4);
    assert!(reply.solve_id.is_none());
    assert_eq!(reply.original_solve_id.as_deref(), Some("original-solve1"));
    assert_eq!(
        reply.production_export_role.as_deref(),
        Some(extract::FAR_FIELD_ROLE)
    );
    assert_eq!(
        reply.payload.as_ref().unwrap()["output_admission"]["power_outputs"],
        false
    );
    let recovered = extract::reply(
        &r,
        &c,
        json!({"retained_operation":n,"recovery_native_calls":0,"recovery_did_not_launch":true}),
    )
    .unwrap();
    assert_eq!(reply.artifacts, recovered.artifacts);
    assert_eq!(
        recovered.payload.unwrap()["extraction_performed_in_this_request"],
        false
    );
}
#[test]
fn corrupt_csv_source_scene_cleanup_and_output_owner_refuse() {
    let fixture = Fixture::new();
    let r = fixture.request().lower().unwrap();
    let c = command(&r);
    let n = fixture.native(&r, &c);
    for (pointer, value) in [
        ("/cleanup/cleanup_verified", json!(false)),
        ("/command/session_id", json!("foreign")),
        ("/readback/design", json!("foreign")),
        ("/readback/saved_far_field_extracted", json!(false)),
        (
            "/readback/far_field_outputs/report_cleanup_verified",
            json!(false),
        ),
        (
            "/readback/scene_readback/verification/native_materials_ports_boundaries_setup_mesh_verified",
            json!(false),
        ),
    ] {
        let mut bad = n.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(extract::reply(&r, &c, bad).is_err(), "{pointer}");
    }
    let path = r.inspection.run_root.join("exports/Directivity.csv");
    let raw = fs::read_to_string(&path).unwrap();
    fs::write(&path, raw.replacen("60,0,-180,0", "60,0,-180,1", 1)).unwrap();
    assert!(extract::reply(&r, &c, n.clone()).is_err());
    fs::write(&path, raw).unwrap();
    extract::reply(&r, &c, n.clone()).unwrap();
    fs::write(
        r.inspection.run_root.join("exports/SOURCE_AFTER.json"),
        b"{}",
    )
    .unwrap();
    assert!(extract::reply(&r, &c, n).is_err());
}
#[test]
fn real_client_plan_replay_and_closed_session_never_grant_native_permission() {
    let fixture = Fixture::new();
    let request = fixture.request();
    let cfg = session::Config {
        native_worker: PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-hfss-native")),
        session_root: fixture.0.join("session"),
    };
    let mut client = HfssClient::open_native(cfg).unwrap();
    let out = client
        .execute(
            "plan1",
            session::SavedOperation::PlanSimirFarField {
                request: request.clone(),
            },
            false,
        )
        .unwrap();
    assert!(out.receipt.succeeded && !out.replayed);
    assert!(
        client
            .execute(
                "plan1",
                session::SavedOperation::PlanSimirFarField {
                    request: request.clone()
                },
                false
            )
            .unwrap()
            .replayed
    );
    assert!(
        client
            .execute(
                "export1",
                session::SavedOperation::ExtractSimirFarField { request },
                false
            )
            .is_err()
    );
    let closed = client.close().unwrap();
    assert!(closed.cleanup_verified && closed.workers_reaped);
}
