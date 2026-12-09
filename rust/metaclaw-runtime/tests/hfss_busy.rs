use metaclaw_runtime::hfss_service::{Config, Service};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn ownership_exclusion_uses_fences_not_historical_status_labels() {
    let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/hfss-busy-tests");
    fs::create_dir_all(&parent).unwrap();
    let root = parent.join(format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut service = Service::new(Config {
        worker: std::env::current_exe().unwrap(),
        root: root.clone(),
        archive_roots: vec![],
        source_binding: json!({"fixture":"pure-ownership-no-worker-launch"}),
        allow_native_prepare: false,
        allow_native_analyze: false,
        manual_resource_policy: None,
        unit_cell_sources: None,
        unit_cell_retained_root: None,
    })
    .unwrap();
    assert!(!service.busy());
    let id = "0123456789abcdef0123456789abcdef";
    let job = root.join("jobs").join(id);
    fs::create_dir(&job).unwrap();
    assert!(service.busy(), "missing ownership evidence must exclude");
    let manifest: Value =
        serde_json::from_slice(&fs::read(root.join("SERVICE.json")).unwrap()).unwrap();
    let input = json!({"schema":"metaclaw.hfss-service-input/1","job_id":id,"source_binding":manifest["source_binding"],"worker":manifest["worker"]});
    fs::write(job.join("INPUT.json"), serde_json::to_vec(&input).unwrap()).unwrap();
    let mut terminal = json!({"schema":"metaclaw.hfss-service-terminal/1","job_id":id,"status":"completed","worker_reaped":true,"native_cleanup_verified":false});
    fs::write(
        job.join("TERMINAL.json"),
        serde_json::to_vec(&terminal).unwrap(),
    )
    .unwrap();
    assert!(service.busy(), "completed is not a cleanup fence");
    terminal["status"] = json!("failed");
    terminal["native_cleanup_verified"] = json!(true);
    fs::write(
        job.join("TERMINAL.json"),
        serde_json::to_vec(&terminal).unwrap(),
    )
    .unwrap();
    assert!(
        !service.busy(),
        "failed but explicitly reaped operation releases compute"
    );
    terminal["worker_reaped"] = json!(false);
    fs::write(
        job.join("TERMINAL.json"),
        serde_json::to_vec(&terminal).unwrap(),
    )
    .unwrap();
    assert!(service.busy());
    terminal["worker_reaped"] = json!(true);
    terminal["job_id"] = json!("ffffffffffffffffffffffffffffffff");
    fs::write(
        job.join("TERMINAL.json"),
        serde_json::to_vec(&terminal).unwrap(),
    )
    .unwrap();
    assert!(service.busy(), "foreign owner cannot fence this operation");
    terminal["job_id"] = json!(id);
    fs::write(
        job.join("TERMINAL.json"),
        serde_json::to_vec(&terminal).unwrap(),
    )
    .unwrap();
    assert!(service.close().unwrap()["cleanup_verified"] == true);
    assert!(!service.busy());
    let absolute = root.canonicalize().unwrap();
    assert!(absolute.starts_with(parent.canonicalize().unwrap()));
    fs::remove_dir_all(absolute).unwrap();
}
