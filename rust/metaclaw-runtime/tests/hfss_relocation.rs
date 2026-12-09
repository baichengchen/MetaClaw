//! No worker or vendor process is launched. Files model installed identities.
use metaclaw_runtime::hfss_service::{Config, Service};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture {
    root: PathBuf,
    old: PathBuf,
    new: PathBuf,
    service: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        let parent =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/hfss-relocation-tests");
        fs::create_dir_all(&parent).unwrap();
        let root = parent.join(format!(
            "{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let old = root.join("old/bin/metaclaw-hfss-native.exe");
        let new = root.join("copy/bin/metaclaw-hfss-native.exe");
        for p in [&old, &new] {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, vec![42u8; 100_003]).unwrap();
        }
        let service = root.join("data/hfss/package1");
        Self {
            root,
            old,
            new,
            service,
        }
    }
    fn config(&self, worker: PathBuf) -> Config {
        Config {
            worker,
            root: self.service.clone(),
            archive_roots: vec![],
            source_binding: json!({"schema":"metaclaw.hfss.installed-source/1","package_id":"package1","source_id":"source1","python_fallback":false}),
            allow_native_prepare: false,
            allow_native_analyze: false,
            manual_resource_policy: None,
            unit_cell_sources: None,
            unit_cell_retained_root: None,
        }
    }
    fn initialize(&self) -> Vec<u8> {
        let mut service = Service::new(self.config(self.old.clone())).unwrap();
        assert!(!service.busy());
        assert_eq!(service.close().unwrap()["cleanup_verified"], true);
        fs::read(self.service.join("SERVICE.json")).unwrap()
    }
    fn unchanged(&self, original: &[u8]) {
        assert_eq!(
            fs::read(self.service.join("SERVICE.json")).unwrap(),
            original
        );
        assert!(!self.service.join("SERVICE_LEASE.json").exists());
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let root = self.root.canonicalize().unwrap();
        let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/hfss-relocation-tests")
            .canonicalize()
            .unwrap();
        assert!(root.starts_with(parent));
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn relocation_identical_installed_copy_reopens_empty_namespace_and_preserves_journal() {
    let f = Fixture::new();
    let original = f.initialize();
    let mut service = Service::new(f.config(f.new.clone())).unwrap();
    assert_eq!(
        service.capabilities()["worker"]["path"],
        json!(f.new.canonicalize().unwrap())
    );
    assert_eq!(service.capabilities()["native_operations_enabled"], false);
    assert!(!service.busy());
    assert_eq!(service.list().unwrap()["jobs"], json!([]));
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
    let rows = fs::read_dir(f.service.join("relocations"))
        .unwrap()
        .collect::<std::io::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(rows.len(), 1);
    let receipt: Value = serde_json::from_slice(&fs::read(rows[0].path()).unwrap()).unwrap();
    assert_eq!(
        receipt["previous"],
        serde_json::from_slice::<Value>(&original).unwrap()
    );
    assert_eq!(
        receipt["target"],
        serde_json::from_slice::<Value>(&fs::read(f.service.join("SERVICE.json")).unwrap())
            .unwrap()
    );
    assert_eq!(receipt["comparison_bytes"], 100_003);
    assert_eq!(receipt["native_dispatches"], 0);
    let mut reopened = Service::new(f.config(f.new.clone())).unwrap();
    assert_eq!(reopened.close().unwrap()["cleanup_verified"], true);
    assert_eq!(
        fs::read_dir(f.service.join("relocations")).unwrap().count(),
        1
    );
}

#[test]
fn relocation_changed_source_or_bytes_refuses_without_mutating_prior_evidence() {
    let f = Fixture::new();
    let original = f.initialize();
    let mut config = f.config(f.new.clone());
    config.source_binding["source_id"] = json!("different");
    assert!(Service::new(config).is_err());
    f.unchanged(&original);
    fs::write(&f.new, vec![41u8; 100_003]).unwrap();
    assert!(Service::new(f.config(f.new.clone())).is_err());
    f.unchanged(&original);
}

#[test]
fn relocation_nonempty_jobs_or_sessions_preserves_owner_and_refuses() {
    let f = Fixture::new();
    let original = f.initialize();
    for name in ["jobs", "sessions"] {
        let retained = f.service.join(name).join("retained-evidence");
        fs::write(&retained, b"original owner, including unresolved evidence").unwrap();
        assert!(Service::new(f.config(f.new.clone())).is_err());
        f.unchanged(&original);
        assert_eq!(
            fs::read(&retained).unwrap(),
            b"original owner, including unresolved evidence"
        );
        fs::remove_file(retained).unwrap();
    }
}

#[test]
fn relocation_live_lease_is_not_removed_or_taken_over() {
    let f = Fixture::new();
    let mut original = Service::new(f.config(f.old.clone())).unwrap();
    let lease = fs::read(f.service.join("SERVICE_LEASE.json")).unwrap();
    assert!(Service::new(f.config(f.new.clone())).is_err());
    assert_eq!(
        fs::read(f.service.join("SERVICE_LEASE.json")).unwrap(),
        lease
    );
    assert_eq!(original.close().unwrap()["cleanup_verified"], true);
    assert!(!f.service.join("SERVICE_LEASE.json.partial").exists());
    let mut reopened = Service::new(f.config(f.old.clone())).unwrap();
    assert_eq!(reopened.close().unwrap()["cleanup_verified"], true);
}

#[test]
fn relocation_missing_or_changed_original_refuses() {
    let f = Fixture::new();
    let original = f.initialize();
    let backup = f.old.with_extension("retained");
    fs::rename(&f.old, &backup).unwrap();
    assert!(Service::new(f.config(f.new.clone())).is_err());
    f.unchanged(&original);
    fs::rename(backup, &f.old).unwrap();
    let file = fs::OpenOptions::new().write(true).open(&f.old).unwrap();
    file.set_modified(UNIX_EPOCH + std::time::Duration::from_secs(1_000_000))
        .unwrap();
    drop(file);
    assert!(Service::new(f.config(f.new.clone())).is_err());
    f.unchanged(&original);
}

#[test]
fn relocation_worker_replaced_in_place_reopens_empty_namespace_with_journal() {
    let f = Fixture::new();
    let original = f.initialize();
    // An upgrade writes a different worker at the recorded path.
    fs::write(&f.old, vec![7u8; 100_500]).unwrap();
    let mut service = Service::new(f.config(f.old.clone())).unwrap();
    assert_eq!(service.capabilities()["worker"]["bytes"], 100_500);
    assert_eq!(service.close().unwrap()["cleanup_verified"], true);
    let rows = fs::read_dir(f.service.join("relocations"))
        .unwrap()
        .collect::<std::io::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(rows.len(), 1);
    let receipt: Value = serde_json::from_slice(&fs::read(rows[0].path()).unwrap()).unwrap();
    assert_eq!(receipt["schema"], "metaclaw.hfss-empty-upgrade/1");
    assert_eq!(
        receipt["previous"],
        serde_json::from_slice::<Value>(&original).unwrap()
    );
    assert_eq!(receipt["target"]["worker"]["bytes"], 100_500);
    assert_eq!(receipt["worker_bytes"], 100_500);
    let mut reopened = Service::new(f.config(f.old.clone())).unwrap();
    assert_eq!(reopened.close().unwrap()["cleanup_verified"], true);
    assert_eq!(
        fs::read_dir(f.service.join("relocations")).unwrap().count(),
        1
    );
}

#[test]
fn relocation_worker_replaced_in_place_refuses_retained_work_or_other_source() {
    let f = Fixture::new();
    let original = f.initialize();
    fs::write(&f.old, vec![7u8; 100_500]).unwrap();
    for name in ["jobs", "sessions"] {
        let retained = f.service.join(name).join("retained-evidence");
        fs::write(&retained, b"original owner").unwrap();
        assert!(Service::new(f.config(f.old.clone())).is_err());
        f.unchanged(&original);
        fs::remove_file(retained).unwrap();
    }
    let mut config = f.config(f.old.clone());
    config.source_binding["source_id"] = json!("different");
    assert!(Service::new(config).is_err());
    f.unchanged(&original);
    fs::write(f.service.join("orphaned-project.aedt"), b"unrelated work").unwrap();
    assert!(Service::new(f.config(f.old.clone())).is_err());
    f.unchanged(&original);
}

#[test]
fn relocation_unknown_namespace_content_fails_closed() {
    let f = Fixture::new();
    let original = f.initialize();
    fs::write(f.service.join("orphaned-project.aedt"), b"unrelated work").unwrap();
    assert!(Service::new(f.config(f.new.clone())).is_err());
    f.unchanged(&original);
    assert_eq!(
        fs::read(f.service.join("orphaned-project.aedt")).unwrap(),
        b"unrelated work"
    );
}
