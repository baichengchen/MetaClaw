use super::*;
use std::path::Path;

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "suite-circuits-{}",
                metaclaw_remote::preset::store::identifier().unwrap()
            ));
        fs::create_dir_all(&root).unwrap();
        let root = root.canonicalize().unwrap();
        for name in [
            "bin/t1.exe",
            "bin/amplifier.exe",
            "ngspice.exe",
            "source/core.rs",
            "models/ngspice/cornerHBT.lib",
            "models/ngspice/sg13g2_hbt_mod.lib",
            "models/ngspice/sg13g2_hbt_mod_mismatch.lib",
            "models/ngspice/sg13g2_hbt_stat.lib",
            "models/LICENSE",
            "models/academy/input_matching.sch",
            "models/academy/LICENSE",
        ] {
            let path = root.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(
                path,
                b"inert fixture\n.subckt npn13G2 c b e bn\nlevel = 9\n",
            )
            .unwrap();
        }
        fs::create_dir(root.join("qualification")).unwrap();
        fs::create_dir(root.join("ledger")).unwrap();
        let family = json!({"maximum_runs":1,"timeout_seconds":30,"memory_bytes":33554432,
            "artifact_bytes":1048576,"threads":2});
        let plan = json!({"schema":"metahz.rfic-amplifier-run-plan/v1",
            "project_id":metaclaw_amplifier::source::reference()["project"]["project_id"],
            "ownership":"inert structural test","recorded_at":"2026-10-14T00:00:00.000Z",
            "limits":{"aggregate_native_runs":1,"aggregate_native_seconds":30,
                "circuit":family,"nonlinear":family,"em":family}});
        fs::write(
            root.join("plan.yaml"),
            serde_yaml_ng::to_string(&plan).unwrap(),
        )
        .unwrap();
        Self(root)
    }
    fn owner(&self) -> Circuits {
        Circuits::open(Config {
            root: self.0.join("settings"),
            t1_worker: self.0.join("bin/t1.exe"),
            amplifier_worker: self.0.join("bin/amplifier.exe"),
            t1_source_root: self.0.join("source"),
            t1_source_files: vec!["core.rs".into()],
        })
        .unwrap()
    }
    fn request(&self) -> Value {
        json!({"revision":0,"t1":{"ngspice_executable":self.0.join("ngspice.exe"),
            "expected_version":"ngspice-inert","model_root":self.0.join("models"),
            "model_endpoint":"http://127.0.0.1:1","default_model":"inert:1"},
            "amplifier":{"ngspice_executable":self.0.join("ngspice.exe"),
            "model_root":self.0.join("models"),"qualification_root":self.0.join("qualification"),
            "allocation_plan":self.0.join("plan.yaml"),"allocation_ledger":self.0.join("ledger")}})
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn absent_configuration_is_read_only_and_unavailable() {
    let f = Fixture::new();
    let owner = f.owner();
    let value = owner.payload().unwrap();
    assert_eq!(value["revision"], 0);
    assert_eq!(value["services"]["t1"]["configured"], false);
    assert_eq!(value["services"]["amplifier"]["ready"], false);
    assert!(!owner.config.root.exists());
    assert!(owner.resolve().errors.is_empty());
}
#[test]
fn validate_and_save_do_not_execute_inert_dependencies_or_promote_readiness() {
    let f = Fixture::new();
    let owner = f.owner();
    let request = f.request();
    let result = owner.validate(&request).unwrap();
    assert_eq!(result["valid"], true);
    assert_eq!(result["execution_started"], false);
    assert!(!owner.config.root.exists());
    let saved = owner.save(&request).unwrap();
    assert_eq!(saved["revision"], 1);
    assert_eq!(saved["restart_required"], true);
    assert_eq!(saved["services"]["amplifier"]["ready"], false);
    assert!(owner.save(&request).is_err());
    let reloaded = f.owner();
    let resolved = reloaded.resolve();
    assert_eq!(reloaded.payload().unwrap()["restart_required"], false);
    assert_eq!(
        resolved.t1.as_ref().unwrap().root,
        owner.config.root.join("t1")
    );
    assert_eq!(
        resolved.amplifier.as_ref().unwrap().root,
        owner.config.root.join("amplifier")
    );
    assert!(!owner.config.root.join("t1").exists());
    assert!(!owner.config.root.join("amplifier").exists());
}
#[test]
fn unavailable_one_service_does_not_remove_the_other_or_rewrite_saved_data() {
    let f = Fixture::new();
    let owner = f.owner();
    owner.save(&f.request()).unwrap();
    let before = fs::read(owner.path()).unwrap();
    fs::remove_file(f.0.join("plan.yaml")).unwrap();
    let resolved = owner.resolve();
    assert!(resolved.t1.is_some());
    assert!(resolved.amplifier.is_none());
    assert!(resolved.errors.contains_key("amplifier"));
    assert_eq!(
        owner.payload().unwrap()["services"]["amplifier"]["structurally_valid"],
        false
    );
    assert_eq!(fs::read(owner.path()).unwrap(), before);
}
#[test]
fn request_cannot_override_installed_worker_source_or_journal_and_reset_is_explicit() {
    let f = Fixture::new();
    let owner = f.owner();
    let mut value = f.request();
    value["t1"]["worker_executable"] = json!(f.0.join("foreign.exe"));
    assert!(owner.validate(&value).is_err());
    value = f.request();
    value.as_object_mut().unwrap().remove("amplifier");
    assert!(owner.save(&value).is_err());
    owner.save(&f.request()).unwrap();
    value = f.request();
    value["revision"] = json!(1);
    value["t1"] = Value::Null;
    owner.save(&value).unwrap();
    assert!(owner.resolve().t1.is_none());
    assert!(owner.resolve().amplifier.is_some());
}
#[test]
fn unsafe_or_unavailable_dependencies_refuse_before_save() {
    let f = Fixture::new();
    let owner = f.owner();
    let mut value = f.request();
    value["t1"]["model_endpoint"] = json!("http://example.invalid:11434");
    assert_eq!(owner.validate(&value).unwrap()["valid"], false);
    assert!(owner.save(&value).is_err());
    assert!(!owner.path().exists());
    value = f.request();
    value["amplifier"]["allocation_plan"] = json!("relative.yaml");
    assert_eq!(owner.validate(&value).unwrap()["valid"], false);
    assert!(owner.save(&value).is_err());
}
#[test]
fn malformed_saved_state_and_writer_conflict_fail_closed_without_repair() {
    let f = Fixture::new();
    let owner = f.owner();
    fs::create_dir_all(&owner.config.root).unwrap();
    fs::write(owner.path(), b"revision: 5\n").unwrap();
    let bad = fs::read(owner.path()).unwrap();
    assert_eq!(owner.payload().unwrap()["valid"], false);
    assert!(owner.resolve().errors.contains_key("settings"));
    assert!(owner.save(&f.request()).is_err());
    assert_eq!(fs::read(owner.path()).unwrap(), bad);
    fs::remove_file(owner.path()).unwrap();
    let lock = File::create(owner.config.root.join("settings.lock")).unwrap();
    lock.lock().unwrap();
    assert!(owner.save(&f.request()).is_err());
    assert!(!owner.path().exists());
}
