//! Synthetic protocol/native-dialect fixtures. No vendor execution.
use metaclaw_hfss::{
    Command, HfssClient, Operation,
    native::{self, extract, grid_fields as g, session, simir_grid},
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
                "hg21_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn request(&self) -> simir_grid::Request {
        let mut source: Value =
            serde_json::from_str(include_str!("fixtures/microstrip_scene.json")).unwrap();
        source["studies"][0]["outputs"][1]["properties"]["canonical_grid"] =
            json!({"origin":[-1,0,1],"spacing":[0.25,0.5,0.75],"counts":[2,2,2],"unit":"mm"});
        fs::write(
            self.0.join("simir.json"),
            serde_json::to_vec(&source).unwrap(),
        )
        .unwrap();
        simir_grid::Request {
            simir_file: self.0.join("simir.json"),
            run_root: self.0.join("native"),
            source_project: self.0.join("original.aedt"),
            design_name: "Design1".into(),
            original_solve_id: "original-solve1".into(),
            output_index: 1,
            output_scope: "complex_eh_grid_only".into(),
            expression_namespace: "fixture01".into(),
            budget: g::Budget {
                max_points: 100_000,
                max_working_bytes: 32 * 1024 * 1024,
                max_file_bytes: 16 * 1024 * 1024,
            },
        }
    }
    fn native(&self, r: &extract::Request, c: &Command) -> Value {
        let root = &r.inspection.run_root;
        fs::create_dir(root).unwrap();
        let ex = root.join("exports");
        fs::create_dir(&ex).unwrap();
        let o = r.inspection.grid_outputs.as_ref().unwrap();
        let plan = o.validate().unwrap();
        let scene = o.request.scene.plan().unwrap();
        let source = json!({"sources":scene.ports.iter().map(|p|&p.id).collect::<Vec<_>>(),"modes":scene.ports.iter().map(|_|"1").collect::<Vec<_>>(),"magnitudes":scene.ports.iter().map(|p|format!("{}W",p.power_w)).collect::<Vec<_>>(),"phases":scene.ports.iter().map(|p|format!("{}deg",p.phase_deg)).collect::<Vec<_>>(),"port_post_processing":false});
        for (channel, name) in g::CHANNELS.iter().enumerate() {
            let tri = |v: [f64; 3]| v.map(|n| format!("{:.17e}meter", n / 1000.)).join(" ");
            let mut text = format!(
                "Grid Output Min: [{}] Max: [{}] Grid Size: [{}]\nX, Y, Z, Scalar data \"{}\"\n",
                tri(plan.grid.origin),
                tri(plan.grid.stop()),
                tri(plan.grid.spacing),
                plan.quantity_names[channel]
            );
            for i in 0..8 {
                let p = plan.grid.point_m(i).unwrap();
                text.push_str(&format!(
                    "{:.17e} {:.17e} {:.17e} {}\n",
                    p[0],
                    p[1],
                    p[2],
                    channel * 100 + i
                ));
            }
            fs::write(
                ex.join(format!("{}_{}.fld", plan.output_prefix, name)),
                text,
            )
            .unwrap();
        }
        let bundle = g::read_bundle(&ex, &plan, &o.budget).unwrap();
        let result = g::capture(root, o, &bundle, &source, &source).unwrap();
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
        saved.push_str(&format!("$end '{}'\n$end 'SolveSetups'\n$end 'AnalysisSetup'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n",setup.id));
        fs::write(&r.inspection.source_project, &saved).unwrap();
        fs::write(r.inspection.copy_path(), saved).unwrap();
        json!({"synthetic_protocol_fixture":true,"success":true,"command":c,"python_calls":0,"pyaedt_calls":0,"analyze_calls":0,"cleanup":{"cleanup_verified":true,"vendor_quit_acknowledged":true,"owned_process_tree":{"active_job_processes":0,"forced_owned_job_termination":false}},"readback":{"source_project":r.inspection.source_project,"copy_project":r.inspection.copy_path(),"source_byte_identical_after_readback":true,"construction_calls":0,"design":r.inspection.design_name,"scene_readback":{"plan":scene,"verification":{"native_materials_ports_boundaries_setup_mesh_verified":true}},"saved_solution_fields_extracted":true,"saved_outputs":null,"network_outputs":null,"grid_outputs":result}})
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
    let mut c = Command::new(Operation::Extract, "request1", "grid1", "session1");
    c.payload_ref = Some("payload.json".into());
    r.bind(&mut c).unwrap();
    c
}
#[test]
fn schema_three_requires_exact_scene_selected_grid_without_complete_output_claim() {
    let f = Fixture::new();
    let r = f.request().lower().unwrap();
    assert!(r.grid_only());
    assert_eq!(r.role(), extract::GRID_ROLE);
    assert_eq!(r.original_solve_id().unwrap(), "original-solve1");
    let v: native::Request = serde_json::from_value(json!(r)).unwrap();
    extract::require_scope(&v, true).unwrap();
    assert!(extract::require_scope(&v, false).is_err());
    for schema in [extract::SCHEMA, extract::NETWORK_SCHEMA] {
        let mut b = r.clone();
        b.schema = schema.into();
        assert!(b.validate().is_err());
    }
    let mut b = r.clone();
    b.inspection.expected_scene = None;
    assert!(b.validate().is_err());
    let mut b = r.clone();
    b.inspection
        .grid_outputs
        .as_mut()
        .unwrap()
        .request
        .scene
        .simir["studies"][0]["outputs"][1]["properties"]["canonical_grid"]["counts"] =
        json!([3, 2, 2]);
    assert!(b.validate().is_err());
    let mut b = r.clone();
    b.inspection
        .grid_outputs
        .as_mut()
        .unwrap()
        .budget
        .max_file_bytes = 32 * 1024 * 1024;
    assert!(b.validate().is_err());
    let mut b = r;
    b.inspection.grid_outputs = None;
    assert!(b.validate().is_err());
}
#[test]
fn canonical_grid_reply_and_recovery_bind_all_sixteen_artifacts_without_solve() {
    let f = Fixture::new();
    let r = f.request().lower().unwrap();
    let c = command(&r);
    let n = f.native(&r, &c);
    let reply = extract::reply(&r, &c, n.clone()).unwrap();
    assert_eq!(reply.artifacts.len(), 16);
    assert!(reply.solve_id.is_none());
    assert_eq!(reply.original_solve_id.as_deref(), Some("original-solve1"));
    assert_eq!(
        reply.production_export_role.as_deref(),
        Some(extract::GRID_ROLE)
    );
    let payload = reply.payload.unwrap();
    assert_eq!(
        payload["output_admission"]["complete_physical_outputs"],
        false
    );
    assert_eq!(payload["output_admission"]["power_outputs"], false);
    let recovered = extract::reply(
        &r,
        &c,
        json!({"retained_operation":n,"recovery_native_calls":0,"recovery_did_not_launch":true}),
    )
    .unwrap();
    assert_eq!(recovered.artifacts, reply.artifacts);
    assert_eq!(
        recovered.payload.unwrap()["extraction_performed_in_this_request"],
        false
    );
}
#[test]
fn binary_raw_source_and_owner_corruption_cannot_be_recovered() {
    let f = Fixture::new();
    let r = f.request().lower().unwrap();
    let c = command(&r);
    let n = f.native(&r, &c);
    for (pointer, value) in [
        ("/cleanup/cleanup_verified", json!(false)),
        ("/command/session_id", json!("foreign")),
        ("/readback/design", json!("foreign")),
        ("/readback/saved_solution_fields_extracted", json!(false)),
        (
            "/readback/scene_readback/verification/native_materials_ports_boundaries_setup_mesh_verified",
            json!(false),
        ),
    ] {
        let mut bad = n.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(extract::reply(&r, &c, bad).is_err(), "{pointer}");
    }
    let binary = r.inspection.run_root.join("exports/field-values.f64le");
    let mut bytes = fs::read(&binary).unwrap();
    bytes[0] ^= 1;
    fs::write(&binary, &bytes).unwrap();
    assert!(extract::reply(&r, &c, n.clone()).is_err());
    bytes[0] ^= 1;
    fs::write(&binary, &bytes).unwrap();
    extract::reply(&r, &c, n.clone()).unwrap();
    let path = r.inspection.run_root.join("exports/SOURCE_AFTER.json");
    fs::write(path, b"{}").unwrap();
    assert!(extract::reply(&r, &c, n).is_err());
}
#[test]
fn real_client_plan_replays_but_native_dispatch_requires_permission() {
    let f = Fixture::new();
    let request = f.request();
    let worker = PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-hfss-native"));
    let config = session::Config {
        native_worker: worker,
        session_root: f.0.join("session"),
    };
    let mut client = HfssClient::open_native(config).unwrap();
    let p = client
        .execute(
            "plan1",
            session::SavedOperation::PlanSimirGrid {
                request: request.clone(),
            },
            false,
        )
        .unwrap();
    assert!(p.receipt.succeeded);
    assert!(!p.replayed);
    let replay = client
        .execute(
            "plan1",
            session::SavedOperation::PlanSimirGrid {
                request: request.clone(),
            },
            false,
        )
        .unwrap();
    assert!(replay.replayed);
    assert!(
        client
            .execute(
                "extract1",
                session::SavedOperation::ExtractSimirGrid { request },
                false
            )
            .is_err()
    );
    let closed = client.close().unwrap();
    assert!(closed.cleanup_verified);
    assert!(closed.workers_reaped);
}
