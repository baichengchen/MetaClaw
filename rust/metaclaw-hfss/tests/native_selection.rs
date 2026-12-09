//! Differential canonical source contracts/selection. Synthetic export values.
use metaclaw_hfss::{
    HfssClient,
    native::{
        selection::{self, FileRecord, RetainedRequest},
        session::Config,
    },
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
const RUN: &str = "design-55555555555555555555555555555555";
struct Fixture {
    root: PathBuf,
    case: Value,
    source: Value,
    report: Value,
    manifest: Value,
}
fn cases() -> Vec<Value> {
    serde_json::from_str(include_str!("fixtures/selection_original.json")).unwrap()
}
fn reroot(value: &mut Value, old: &str, new: &str) {
    match value {
        Value::String(s) => *s = s.replace(old, new),
        Value::Array(a) => {
            for v in a {
                reroot(v, old, new)
            }
        }
        Value::Object(m) => {
            for v in m.values_mut() {
                reroot(v, old, new)
            }
        }
        _ => (),
    }
}
impl Fixture {
    fn new(name: &str) -> Self {
        let case = cases().into_iter().find(|v| v["name"] == name).unwrap();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "select-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("exports")).unwrap();
        let old = case["root"].as_str().unwrap();
        let new = root.to_str().unwrap();
        let mut files = vec![];
        for f in case["files"].as_array().unwrap() {
            let path = root.join("exports").join(f["relative"].as_str().unwrap());
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let text = f["text"].as_str().unwrap();
            let bytes = if let Ok(mut value) = serde_json::from_str::<Value>(text) {
                reroot(&mut value, old, new);
                serde_json::to_vec(&value).unwrap()
            } else {
                text.as_bytes().to_vec()
            };
            fs::write(&path, bytes).unwrap();
            files.push(FileRecord::capture(&path).unwrap());
        }
        let source = case["source"].clone();
        let c = selection::expected_output_contract(&source)
            .unwrap()
            .unwrap();
        let mut report = case["report"].clone();
        report["exported_files"] = json!(files);
        report["production_exports"] =
            json!([selection::designate(&c, &files, &root.join("exports"), RUN).unwrap()]);
        let manifest = json!({"run_id":RUN,"exports":files});
        Self {
            root,
            case,
            source,
            report,
            manifest,
        }
    }
    fn select(&self) -> Result<Value, metaclaw_contracts::ApiError> {
        let p = selection::plan(&self.source, &self.report, &self.manifest, &self.root, RUN)?;
        let values = selection::bind(&p, &self.source)?;
        Ok(p.receipt(&values))
    }
    fn write_run(&self) {
        for (relative, value) in [
            ("runtime/hfss/simir_input.yaml", &self.source),
            ("evidence/hfss-run-report.yaml", &self.report),
            ("evidence/hfss-output-manifest.yaml", &self.manifest),
        ] {
            let p = self.root.join(relative);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, serde_json::to_vec(value).unwrap()).unwrap();
        }
    }
    fn mutate_payload(&mut self, edit: impl FnOnce(&mut Value)) {
        let c = selection::expected_output_contract(&self.source)
            .unwrap()
            .unwrap();
        let path = self
            .root
            .join("exports")
            .join(c.relative_path.as_deref().unwrap());
        let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        edit(&mut v);
        fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
        let fresh = FileRecord::capture(&path).unwrap();
        for rows in [
            &mut self.report["exported_files"],
            &mut self.manifest["exports"],
        ] {
            for row in rows.as_array_mut().unwrap() {
                if row["path"] == json!(fresh.path) {
                    *row = json!(fresh);
                }
            }
        }
        self.report["production_exports"][0]["file"] = json!(fresh);
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.root).unwrap();
        }
    }
}

#[test]
fn eleven_original_source_variant_contracts_are_unchanged() {
    for case in cases() {
        let actual = selection::expected_output_contract(&case["source"])
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value(actual).unwrap(),
            case["contract"],
            "{}",
            case["name"]
        );
    }
}

#[test]
fn original_execution_classification_never_promotes_retained_work_to_new_solve() {
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "fixtures/selection_classification_original.json"
    ))
    .unwrap();
    for c in cases {
        assert_eq!(
            selection::classify_execution(&c["report"], c["host_accepted"].as_bool().unwrap())
                .unwrap(),
            c["expected"]
        );
    }
    assert!(
        selection::classify_execution(
            &json!({"algebraic_diagnostic":{"status":"completed"}}),
            true
        )
        .is_err()
    );
}

#[test]
fn eight_original_family_variants_select_the_same_roles_and_bindings() {
    for name in [
        "filter",
        "cell",
        "array",
        "standard",
        "modal_coherent",
        "modal_two_admission",
        "current",
        "composite",
    ] {
        let f = Fixture::new(name);
        let actual = f.select().unwrap();
        let expected = &f.case["expected_selection"];
        for field in [
            "schema",
            "family",
            "run_id",
            "required_roles",
            "status",
            "output_contract",
        ] {
            assert_eq!(actual[field], expected[field], "{name}/{field}");
        }
        let role = actual["required_roles"][0].as_str().unwrap();
        assert_eq!(
            actual["designations"][role]["binding"], expected["designations"][role]["binding"],
            "{name}"
        );
        assert_eq!(actual["designations"][role]["scientific_qualified"], false);
        assert_eq!(actual["selected"].as_object().unwrap().len(), 1);
    }
}

#[test]
fn ownership_duplicates_missing_scope_and_roster_fail_closed() {
    for change in 0..10 {
        let mut f = Fixture::new("cell");
        match change {
            0 => f.report["production_exports"] = json!([]),
            1 => {
                let d = f.report["production_exports"][0].clone();
                f.report["production_exports"]
                    .as_array_mut()
                    .unwrap()
                    .push(d);
            }
            2 => {
                let d = f.report["production_exports"][0]["file"].clone();
                f.report["exported_files"].as_array_mut().unwrap().push(d);
            }
            3 => f.report["production_exports"][0]["binding"]["run_id"] = json!("foreign"),
            4 => {
                f.report["production_exports"][0]["binding"]["variant"] =
                    json!("planar_filter_full_network")
            }
            5 => f.manifest["exports"] = json!([]),
            6 => f.report["s11_source_binding"]["native_source_order"] = json!(["P1", "P2"]),
            7 => f.report["production_exports"][0]["file"] = f.report["exported_files"][0].clone(),
            8 => f.report["run_id"] = json!("foreign"),
            _ => {
                f.report["diagnostic_extraction"] =
                    json!({"subtype":"retained_auxiliary_terminals"})
            }
        }
        assert!(f.select().is_err(), "change {change}");
    }
}

#[test]
fn rfic_payloads_cannot_change_source_or_claim_qualification() {
    for (name, change) in [
        ("array", 0),
        ("array", 1),
        ("standard", 2),
        ("standard", 3),
        ("modal_coherent", 4),
        ("modal_two_admission", 5),
        ("current", 6),
        ("composite", 7),
    ] {
        let mut f = Fixture::new(name);
        f.mutate_payload(|v| match change {
            0 => v["network"]["native_context"]["run_id"] = json!("foreign"),
            1 => v["columns"] = json!([]),
            2 => v["candidate_id"] = json!("foreign"),
            3 => v["scientific_validation_verified"] = json!(true),
            4 => v["numerical_profile"] = json!("different"),
            5 => v["actual_simultaneous_source_exported"] = json!(true),
            6 => v["frequency_hz"] = json!(61e9),
            _ => v["source_basis_id"] = json!("foreign"),
        });
        assert!(f.select().is_err(), "{name}/{change}");
    }
}

#[test]
fn all_referenced_and_auxiliary_bytes_are_verified() {
    let mut f = Fixture::new("standard");
    let foreign = f.root.join("exports/calibration/foreign.npz");
    fs::create_dir_all(foreign.parent().unwrap()).unwrap();
    fs::write(&foreign, b"foreign").unwrap();
    let record = FileRecord::capture(&foreign).unwrap();
    f.report["exported_files"]
        .as_array_mut()
        .unwrap()
        .push(json!(record));
    f.manifest["exports"]
        .as_array_mut()
        .unwrap()
        .push(json!(record));
    f.mutate_payload(|v| v["files"].as_array_mut().unwrap().push(json!(foreign)));
    assert!(f.select().is_err());
    let f = Fixture::new("cell");
    let auxiliary = Path::new(f.report["exported_files"][0]["path"].as_str().unwrap());
    fs::write(auxiliary, b"stale historical bytes").unwrap();
    assert!(f.select().is_err());
}

#[test]
fn shared_client_retained_selection_replay_and_stale_source_refusal() {
    let f = Fixture::new("cell");
    f.write_run();
    let config = Config {
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: f.root.join("client"),
    };
    let request = RetainedRequest {
        run_root: f.root.clone(),
        run_id: RUN.into(),
    };
    let mut c = HfssClient::open_native(config.clone()).unwrap();
    let first = c.select_production("select", request.clone()).unwrap();
    assert_eq!(first["replayed"], false);
    assert_eq!(first["receipt"]["result"]["fresh_solve"], false);
    assert_eq!(first["receipt"]["result"]["native_calls"], 0);
    assert_eq!(
        first["receipt"]["result"]["upstream_process_owner_independently_verified"],
        false
    );
    assert!(c.close().unwrap().cleanup_verified);
    let mut c = HfssClient::resume_native(config).unwrap();
    assert_eq!(
        c.select_production("select", request.clone()).unwrap()["replayed"],
        true
    );
    let mut altered = f.source.clone();
    altered["metadata"]["changed_geometry_marker"] = json!(true);
    fs::write(
        f.root.join("runtime/hfss/simir_input.yaml"),
        serde_json::to_vec(&altered).unwrap(),
    )
    .unwrap();
    assert!(c.select_production("select", request).is_err());
    assert_eq!(c.close().unwrap().operation_count, 0);
}
