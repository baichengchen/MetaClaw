#![cfg(windows)]
use metaclaw_runtime::lens_process::LensProcess;
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
}
impl Fixture {
    fn new(mode: &str) -> Self {
        let base =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/lens-process-fixtures");
        fs::create_dir_all(&base).unwrap();
        let root = base.join(format!(
            "{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        fs::write(root.join("fixture-mode.txt"), mode).unwrap();
        let compiler = PathBuf::from(env!("CARGO")).with_file_name("rustc.exe");
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lens_resource_probe.rs");
        let output = std::process::Command::new(compiler)
            .arg(source)
            .arg("--edition=2024")
            .arg("-O")
            .arg("-o")
            .arg(root.join("probe.exe"))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Self {
            root: root.canonicalize().unwrap(),
        }
    }
    fn launch(&self) -> LensProcess {
        LensProcess::spawn(
            &self.root.join("probe.exe"),
            &[],
            &self.root,
            256 * 1024 * 1024,
        )
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !thread::panicking() {
            let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/lens-process-fixtures")
                .canonicalize()
                .unwrap();
            assert!(self.root.canonicalize().unwrap().starts_with(base));
            fs::remove_dir_all(&self.root).unwrap();
        }
    }
}

fn wait_finished(owner: &mut LensProcess) -> Value {
    let started = Instant::now();
    loop {
        if owner.exited().unwrap() && owner.resources().unwrap()["active_job_processes"] == 0 {
            return owner.finish().unwrap();
        }
        assert!(started.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(5));
    }
}
#[test]
fn actual_job_commit_limit_refuses_oversized_allocation() {
    let fixture = Fixture::new("memory");
    let mut owner = fixture.launch();
    assert_eq!(
        owner.identity()["job_memory_limit_assigned_before_resume"],
        true
    );
    let receipt = wait_finished(&mut owner);
    fs::write(
        fixture.root.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    assert_eq!(receipt["exit_code"], 0);
    assert_eq!(receipt["active_job_processes"], 0);
    let result: Value =
        serde_json::from_slice(&fs::read(fixture.root.join("result.json")).unwrap()).unwrap();
    eprintln!("actual Job memory enforcement: result={result}; receipt={receipt}");
    assert_eq!(result["allocation_denied"], true);
    assert_eq!(result["small_allocation_bytes"], 8 * 1024 * 1024);
    assert_eq!(
        receipt["resources"]["job_memory_limit_bytes"],
        256 * 1024 * 1024
    );
    assert!(
        receipt["resources"]["peak_job_committed_bytes"]
            .as_u64()
            .unwrap()
            >= 8 * 1024 * 1024
    );
}
#[test]
fn explicit_force_drains_only_its_owned_job_and_preserves_another_worker() {
    let first = Fixture::new("wait");
    let other = Fixture::new("wait");
    let mut a = first.launch();
    let mut b = other.launch();
    assert_ne!(a.identity()["pid"], b.identity()["pid"]);
    let started = Instant::now();
    while !first.root.join("running").exists() || !other.root.join("running").exists() {
        assert!(started.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(5));
    }
    let receipt = a.terminate_and_wait(Duration::from_secs(2)).unwrap();
    assert_eq!(receipt["forced_owned_job_termination"], true);
    assert_eq!(receipt["active_job_processes"], 0);
    assert!(!b.exited().unwrap());
    fs::write(other.root.join("cancel"), b"cancel").unwrap();
    assert_eq!(wait_finished(&mut b)["exit_code"], 0);
}
