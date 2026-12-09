use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
static SEQUENCE: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "prepared-setup-{}-{}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&root).unwrap();
        fs::write(root.join("worker.exe"), b"inert test file").unwrap();
        Self(root)
    }
    fn owner(&self) -> PreparedFamilies {
        PreparedFamilies::open(Config {
            root: self.0.join("settings"),
            worker: self.0.join("worker.exe"),
            finite_window_worker: None,
            finite_window_native_worker: None,
            finite_window_family_worker: None,
            finite_window_family_cuda: None,
        })
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
#[test]
fn prepared_setup_empty_is_available_without_a_family_or_process() {
    let f = Fixture::new();
    let o = f.owner();
    let p = o.payload().unwrap();
    assert_eq!(p["package_present"], true);
    assert_eq!(p["configured"], false);
    assert_eq!(p["admitted"], false);
    assert_eq!(p["execution_started"], false);
    assert!(o.resolve().profile.is_none());
    assert!(!o.config.root.exists());
}
#[test]
fn prepared_setup_cas_clear_restart_and_failed_input_preserve_saved_settings() {
    let f = Fixture::new();
    let o = f.owner();
    let r = json!({"revision":0,"families":{}});
    assert_eq!(o.validate(&r).unwrap()["revision"], 0);
    assert!(!o.config.root.exists());
    let p = o.save(&r).unwrap();
    assert_eq!(p["revision"], 1);
    assert_eq!(p["restart_required"], true);
    let old = fs::read(o.path()).unwrap();
    assert!(o.save(&r).is_err());
    assert_eq!(fs::read(o.path()).unwrap(), old);
    let missing = json!({"revision":1,"families":{"original":f.0.join("missing.json")}});
    assert_eq!(o.validate(&missing).unwrap()["valid"], false);
    assert!(o.save(&missing).is_err());
    assert_eq!(fs::read(o.path()).unwrap(), old);
    assert_eq!(f.owner().payload().unwrap()["restart_required"], false);
    assert!(
        o.save(&json!({"revision":1,"families":{},"worker":"foreign.exe"}))
            .is_err()
    );
    assert!(
        o.validate(&json!({"revision":1,"families":{"../escape":"relative"}}))
            .is_err()
    );
}
#[test]
fn prepared_setup_corruption_and_concurrent_save_fail_closed() {
    let f = Fixture::new();
    let o = f.owner();
    o.save(&json!({"revision":0,"families":{}})).unwrap();
    let lock = File::open(o.config.root.join("settings.lock")).unwrap();
    lock.lock().unwrap();
    assert!(o.save(&json!({"revision":1,"families":{}})).is_err());
    drop(lock);
    fs::write(o.path(), b"corrupted").unwrap();
    let p = o.payload().unwrap();
    assert_eq!(p["valid"], false);
    assert!(o.resolve().error.is_some());
    assert!(o.save(&json!({"revision":0,"families":{}})).is_err());
    assert_eq!(fs::read(o.path()).unwrap(), b"corrupted");
}
#[test]
fn prepared_setup_incomplete_family_is_not_a_valid_selection() {
    let f = Fixture::new();
    let o = f.owner();
    let path = f.0.join("deployment.json");
    fs::write(&path,serde_json::to_vec(&json!({"schema":"metaclaw.whole-device-worker-config/1","artifact_binding":{"family_id":"family"},"limits":{}})).unwrap()).unwrap();
    let r = json!({"revision":0,"families":{"family":path}});
    assert_eq!(o.validate(&r).unwrap()["valid"], false);
    assert!(o.save(&r).is_err());
    assert!(!o.path().exists());
    assert!(!o.config.root.join("service").exists());
}

#[test]
#[ignore = "Explicit retained original family setup; no worker, propagation or training"]
fn prepared_setup_retained_original_deployment_loads_without_execution() {
    let path = PathBuf::from(
        std::env::var_os("METACLAW_PREPARED_DEPLOYMENT").expect("Explicit deployment fixture"),
    );
    let original = metaclaw_harp::whole_device::worker::read_configuration(&path).unwrap();
    let family = original["family_id"].as_str().unwrap();
    let f = Fixture::new();
    let mut config = f.owner().config;
    config.finite_window_worker = Some(config.worker.clone());
    let o = PreparedFamilies::open(config).unwrap();
    let input = json!({"revision":0,"families":{family:path}});
    let v = o.validate(&input).unwrap();
    assert_eq!(v["valid"], true, "{v}");
    assert_eq!(v["settings"]["families"], input["families"]);
    assert_eq!(v["admitted"], false);
    assert!(!o.config.root.exists());
    let s = o.save(&input).unwrap();
    assert_eq!(s["revision"], 1);
    assert_eq!(s["restart_required"], true);
    assert!(o.resolve().profile.is_some());
    assert!(!o.config.root.join("service").exists());
    println!(
        "Retained original deployment validated and saved with exact family identity; zero process, propagation, training and service namespace creation"
    );
}
