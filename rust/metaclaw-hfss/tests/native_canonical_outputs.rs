//! Synthetic outputs prove transport/admission, never a native HFSS solve.
use metaclaw_hfss::{
    native::{self, canonical_outputs as c, extract, scene, session},
    Command, HfssClient, Operation,
};
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
fn save(path: impl AsRef<std::path::Path>, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}
impl Fixture {
    fn new() -> Self {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "hc32_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn output(&self, hollow: bool) -> c::Request {
        let simir: Value = serde_json::from_str(if hollow {
            include_str!("fixtures/canonical_hollow_scene.json")
        } else {
            include_str!("fixtures/canonical_filter_scene.json")
        })
        .unwrap();
        c::Request {
            schema: c::SCHEMA.into(),
            scene: scene::Preparation {
                schema: scene::SCHEMA.into(),
                run_root: self.0.join("native"),
                project_name: "RetainedCopy".into(),
                design_name: "Design1".into(),
                simir,
            },
            original_solve_id: "original1".into(),
            output_scope: "all_declared_canonical_network_outputs".into(),
            expected_source: if hollow {
                json!({"sources":["P1"],"modes":["2"],"magnitudes":["1W","0W"],"phases":["0deg","0deg"],"port_post_processing":false})
            } else {
                json!({"sources":["P1","P2"],"modes":["1","1"],"magnitudes":["1W","0W"],"phases":["0deg","0deg"],"port_post_processing":false})
            },
            matrix_port_names: if hollow {
                vec!["P1:1".into(), "P1:2".into()]
            } else {
                vec!["P1".into(), "P2".into()]
            },
        }
    }
    fn outputs(&self, r: &c::Request) -> Value {
        let p = r.plan().unwrap();
        let dir = r.scene.run_root.join("exports");
        fs::create_dir_all(&dir).unwrap();
        let mut network = format!(
            "! Port[1] = {}\n! Port[2] = {}\n# Hz S MA R 50\n",
            p.port_names[0], p.port_names[1]
        );
        let mut csv = format!("Freq [GHz],\"{} []\"\n", p.expression);
        for f in &p.frequencies_hz {
            network.push_str(&format!(
                "{f} 0.1 0 0.9 0 0.9 0 0.1 0\n! Gamma 1 2 3 4\n! Port Impedance 50 0 50 0\n"
            ));
            csv.push_str(&format!("{},-20\n", f / 1e9));
        }
        fs::write(dir.join(p.network_file), network).unwrap();
        fs::write(dir.join(p.csv_file), csv).unwrap();
        for name in ["SOURCE_BEFORE.json", "SOURCE_AFTER.json"] {
            save(dir.join(name), &r.expected_source);
        }
        let result =
            c::capture(&r.scene.run_root, r, &r.expected_source, &r.expected_source).unwrap();
        save(dir.join("CANONICAL_OUTPUTS.json"), &result);
        result
    }
    fn request(&self) -> extract::Request {
        let output = self.output(false);
        extract::Request {
            schema: extract::CANONICAL_SCHEMA.into(),
            inspection: native::retained::Inspection {
                schema: native::retained::SCHEMA.into(),
                run_root: output.scene.run_root.clone(),
                source_project: self.0.join("original.aedt"),
                design_name: "Design1".into(),
                expected_solution_type: native::V242_MODAL_SOLUTION.into(),
                expected_units: "mm".into(),
                detailed_readback: true,
                saved_outputs: None,
                network_outputs: None,
                grid_outputs: None,
                far_field_outputs: None,
                power_outputs: None,
                canonical_outputs: Some(output.clone()),
                expected_scene: Some(output.scene.simir),
            },
        }
    }
    fn native(&self, r: &extract::Request, command: &Command) -> Value {
        let o = r.inspection.canonical_outputs.as_ref().unwrap();
        let output = self.outputs(o);
        let plan = o.scene.plan().unwrap();
        let s = &plan.setup;
        let mut bytes = format!(
            "$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$begin 'AnalysisSetup'\n$begin 'SolveSetups'\n$begin '{}'\nMinimumPasses={}\nMinimumConvergedPasses={}\nMaximumPasses={}\n",
            s.id, s.minimum_passes, s.minimum_converged_passes, s.maximum_passes
        );
        for sw in &s.sweeps {
            bytes.push_str(&format!(
                "$begin '{}'\nRangeCount={}\nSaveFields={}\nSaveRadFields={}\n$end '{}'\n",
                sw.name, sw.points, sw.save_fields, sw.save_rad_fields, sw.name
            ));
        }
        bytes.push_str(&format!("$end '{}'\n$end 'SolveSetups'\n$end 'AnalysisSetup'\n$begin 'BoundarySetup'\n$begin 'Boundaries'\n",s.id));
        for sheet in &plan.canonical.as_ref().unwrap().perfect_sheets {
            bytes.push_str(&format!(
                "$begin '{}'\nBoundType='Perfect E'\nInfGroundPlane=false\n$end '{}'\n",
                sheet.boundary, sheet.boundary
            ));
        }
        bytes.push_str(
            "$end 'Boundaries'\n$end 'BoundarySetup'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n",
        );
        fs::write(&r.inspection.source_project, &bytes).unwrap();
        fs::write(r.inspection.copy_path(), bytes).unwrap();
        json!({"synthetic_protocol_fixture":true,"success":true,"command":command,"python_calls":0,"pyaedt_calls":0,"analyze_calls":0,"cleanup":{"cleanup_verified":true,"vendor_quit_acknowledged":true,"owned_process_tree":{"active_job_processes":0,"forced_owned_job_termination":false}},"readback":{"source_project":r.inspection.source_project,"copy_project":r.inspection.copy_path(),"source_byte_identical_after_readback":true,"construction_calls":0,"design":r.inspection.design_name,"scene_readback":{"plan":plan,"verification":{"native_materials_ports_boundaries_setup_mesh_verified":true}},"canonical_outputs":output}})
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let p = self.0.canonicalize().unwrap();
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp")
                .canonicalize()
                .unwrap();
            assert!(p.starts_with(root));
            fs::remove_dir_all(p).unwrap();
        }
    }
}
fn command(r: &extract::Request) -> Command {
    let mut c = Command::new(Operation::Extract, "request1", "canonical1", "session1");
    c.payload_ref = Some("payload.json".into());
    r.bind(&mut c).unwrap();
    c
}
fn persisted(f: &Fixture, r: &extract::Request, c: &Command, n: &Value) -> PathBuf {
    let dir = f.0.join("command");
    fs::create_dir(&dir).unwrap();
    save(dir.join("command.json"), &json!(c));
    save(dir.join("payload.json"), &json!(r));
    save(
        r.inspection.run_root.join("intent.json"),
        &json!({"synthetic_protocol_fixture":true,"command":c,"preparation":r}),
    );
    save(r.inspection.run_root.join("native-result.json"), n);
    dir.join("command.json")
}

#[test]
fn unit_cell_sampled_trace_reopens_exact_outputs_and_refuses_corruption() {
    let f = Fixture::new();
    let request = f.output(true);
    let result = f.outputs(&request);
    let path = request.scene.run_root.join("exports/Design_S11.csv");
    let artifact = metaclaw_hfss::ArtifactRecord {
        role: "native_s11_db".into(),
        path: path.to_str().unwrap().into(),
        sha256: "a".repeat(64),
        size_bytes: fs::metadata(&path).unwrap().len(),
    };
    let trace = native::design_trace::saved_canonical_trace(
        &request.scene.run_root,
        &request,
        &result,
        &artifact,
        &"b".repeat(64),
    )
    .unwrap();
    assert_eq!(trace["samples"].as_array().unwrap().len(), 21);
    assert_eq!(trace["samples"][0]["frequencyHz"], 54e9);
    assert_eq!(trace["samples"][0]["s11Db"], -20.);
    assert_eq!(trace["fresh_solve_count"], 0);
    assert_eq!(trace["scientificSpecificationValidated"], false);
    let mut wrong = artifact.clone();
    wrong.path = f.0.join("elsewhere.csv").to_str().unwrap().into();
    assert!(native::design_trace::saved_canonical_trace(
        &request.scene.run_root,
        &request,
        &result,
        &wrong,
        &"b".repeat(64)
    )
    .is_err());
    fs::write(&path, "Freq [GHz],wrong\n54,-20\n").unwrap();
    assert!(native::design_trace::saved_canonical_trace(
        &request.scene.run_root,
        &request,
        &result,
        &artifact,
        &"b".repeat(64)
    )
    .is_err());
}
#[test]
fn both_original_families_preserve_every_declared_network_output() {
    for hollow in [false, true] {
        let f = Fixture::new();
        let r = f.output(hollow);
        let result = f.outputs(&r);
        c::verify_saved(&r.scene.run_root, &r, &result).unwrap();
        assert_eq!(result["network"]["s_pairs"].as_array().unwrap().len(), 21);
        assert_eq!(result["s11_db"], json!(vec![-20.; 21]));
        assert_eq!(result["network"]["port_names"], json!(r.matrix_port_names));
        assert!(result["all_declared_outputs"].as_bool().unwrap());
        assert_eq!(c::files(&r).unwrap().len(), 5);
    }
}
#[test]
fn csv_requires_exact_expression_frequency_order_and_complete_rows() {
    let f = Fixture::new();
    let r = f.output(false);
    let v = f.outputs(&r);
    let p = r.plan().unwrap();
    let csv = v["raw_s11_csv"].as_str().unwrap();
    for bad in [
        csv.replace("P1,P1", "P2,P2"),
        csv.replacen("2,-20", "2.1,-20", 1),
        csv.lines().take(21).collect::<Vec<_>>().join("\n"),
        csv.replace("-20", "NaN"),
    ] {
        assert!(c::parse_s11(&bad, &p).is_err());
    }
}
#[test]
fn complete_scope_matrix_and_observed_default_source_are_bound() {
    let f = Fixture::new();
    let r = f.output(true);
    for key in ["scope", "matrix", "source"] {
        let mut bad = r.clone();
        match key {
            "scope" => bad.output_scope = "network_only".into(),
            "matrix" => bad.matrix_port_names.reverse(),
            _ => bad.expected_source["modes"] = json!(["1"]),
        }
        assert!(bad.plan().is_err());
    }
    let mut source = r.expected_source.clone();
    source["magnitudes"] = json!(["0W", "1W"]);
    assert!(r.validate_source(&source).is_err());
    let p = r.plan().unwrap();
    let args = serde_json::to_value(r.report_arguments().unwrap().0).unwrap();
    assert!(args.to_string().contains("P1:1,P1:1"));
    assert_ne!(p.report_name, "Design_S11");
}
#[test]
fn corruption_or_missing_logical_artifact_is_not_saved_success() {
    let f = Fixture::new();
    let r = f.output(false);
    let value = f.outputs(&r);
    let csv = r.scene.run_root.join("exports/Design_S11.csv");
    let original = fs::read(&csv).unwrap();
    fs::write(&csv, "corrupt").unwrap();
    assert!(c::verify_saved(&r.scene.run_root, &r, &value).is_err());
    fs::write(&csv, original).unwrap();
    fs::remove_file(r.scene.run_root.join("exports/SOURCE_AFTER.json")).unwrap();
    assert!(c::verify_saved(&r.scene.run_root, &r, &value).is_err());
}
#[test]
fn schema_six_isolated_scope_and_real_client_recovery_are_no_vendor() {
    let f = Fixture::new();
    let r = f.request();
    r.validate().unwrap();
    for schema in [
        extract::SCHEMA,
        extract::NETWORK_SCHEMA,
        extract::GRID_SCHEMA,
        extract::FAR_FIELD_SCHEMA,
        extract::POWER_SCHEMA,
    ] {
        let mut bad = r.clone();
        bad.schema = schema.into();
        assert!(bad.validate().is_err());
    }
    let c = command(&r);
    let native = f.native(&r, &c);
    let command_file = persisted(&f, &r, &c, &native);
    let reply = extract::reply(&r, &c, native).unwrap();
    assert_eq!(reply.artifacts.len(), 5);
    let mut client = HfssClient::open_native(session::Config {
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: f.0.join("session"),
    })
    .unwrap();
    let op = session::SavedOperation::RecoverExtract { command_file };
    let result = client.execute("recovery1", op.clone(), false).unwrap();
    assert!(result.receipt.succeeded, "{:?}", result.receipt);
    assert_eq!(result.receipt.reply.artifacts.len(), 5);
    assert!(client.execute("recovery1", op, false).unwrap().replayed);
    assert!(client.close().unwrap().cleanup_verified);
}
#[test]
#[ignore = "Explicit synthetic no-vendor HTTP fixture"]
fn emit_synthetic_canonical_protocol_fixture() {
    let path = PathBuf::from(std::env::var_os("METACLAW_SYNTHETIC_CANONICAL_FIXTURE").unwrap());
    assert!(path.is_absolute() && !path.exists());
    fs::create_dir(&path).unwrap();
    let f = Fixture(path);
    let r = f.request();
    let c = command(&r);
    let n = f.native(&r, &c);
    let command_file = persisted(&f, &r, &c, &n);
    extract::reply(&r, &c, n).unwrap();
    println!(
        "SYNTHETIC_CANONICAL_FIXTURE={}",
        json!({"command_file":command_file,"synthetic_only":true,"native_launches":0})
    );
    std::mem::forget(f);
}
