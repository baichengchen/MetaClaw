use super::*;
#[test]
fn circuit_owner_preserves_same_origin_shared_busy_and_old_configuration() {
    let parent=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp").canonicalize().unwrap();
    let root = parent.join(format!("circuit-host-{}", id().unwrap()));
    fs::create_dir_all(&root).unwrap();
    let root = root.canonicalize().unwrap();
    let mut state = tests::lifecycle_fixture(root.clone());
    let origin = "http://127.0.0.1:18071";
    assert_eq!(
        state
            .circuit_api("capabilities", false, None, origin, origin, None)
            .unwrap()["available"],
        false
    );
    assert!(
        state
            .circuit_api("capabilities", false, None, "https://other.invalid", origin, None)
            .is_err()
    );
    let hosted = "https://metahz.ai";
    assert_eq!(
        state
            .circuit_api("capabilities", false, None, hosted, origin, Some(hosted))
            .unwrap()["available"],
        false
    );
    assert!(state
        .circuit_api("capabilities", false, None, "https://other.invalid", origin, Some(hosted))
        .is_err());
    let worker = std::env::var_os("METACLAW_CIRCUIT_TEST_WORKER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/rust-target/debug/metaclaw-circuit.exe").canonicalize().unwrap()
        });
    state.circuit = Some(
        crate::circuit_service::Service::open(crate::circuit_service::Config {
            root: root.join("circuits"),
            worker_executable: worker,
            max_wall_seconds: 5,
            max_artifact_bytes: 32 << 20,
        })
        .unwrap(),
    );
    let request = json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":1000.}]},"state_scales":[1.],"equation_scales":[0.001],"em":null,"analysis":{"kind":"dc","source":[0.001],"initial":[0.]}});
    state.unknown = true;
    assert!(
        state
            .circuit_api(
                "jobs",
                true,
                Some(json!({"client_request_id":"blocked","request":request})),
                origin,
                origin,
                None
            )
            .is_err()
    );
    assert!(state.circuit.as_ref().unwrap().capabilities()["ready"] == true);
    state.unknown = false;
    state
        .circuit_api(
            "jobs",
            true,
            Some(json!({"client_request_id":"actual","request":request})),
            origin,
            origin,
            None,
        )
        .unwrap();
    assert!(state.external_compute_busy("antenna"));
    assert!(!state.external_compute_busy("circuit"));
    let receipt = state.circuit.as_mut().unwrap().close().unwrap();
    assert_eq!(receipt["cleanup_verified"], true);
    drop(state);
    assert_eq!(
        root.parent(),
        Some(parent.as_path())
    );
    fs::remove_dir_all(root).unwrap();
}
