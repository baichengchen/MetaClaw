//! Process-lifetime regression. The child is a software protocol fixture and
//! makes no CUDA or numerical calls.
use super::*;

#[test]
fn readiness_memo_requires_bit_exact_settings() {
    use crate::studio_service::tests::lifecycle_fixture;
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../metaclaw-cuda/tests/fixtures/automatic_duration/small-cpu-early.json"
    ))
    .unwrap();
    let mut request = fixture["model"].clone();
    request["solver"] = json!("harp_v1");
    let root = std::env::current_dir().unwrap().join("tmp");
    let service = || {
        let mut state = lifecycle_fixture(root.clone());
        let config: Config = serde_json::from_value(json!({
            "port":8999,"static_root":root,"jobs_root":root,"token_env":"TEST",
            "worker":std::env::current_exe().unwrap(),"defer_antenna_start":true,
            "antenna_profile":"general_pec_direct"
        })).unwrap();
        state.worker = Slot::new(&config);
        state.antenna_profile = AntennaProfile::GeneralPecDirect;
        state
    };
    let state = service();
    let readiness = state.readiness(&request);
    assert_eq!(readiness["ready"], true, "{readiness}");
    assert_eq!(readiness, state.readiness(&request));
    let hits = || state.plan_memo_hits.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(hits(), 1);

    let duration = request["settings"]["duration_ns"].as_f64().unwrap();
    request["settings"]["duration_ns"] = json!(f64::from_bits(duration.to_bits() + 1));
    let updated = state.readiness(&request);
    assert_eq!(hits(), 1);
    assert_eq!(updated["ready"], true, "{updated}");
    assert_eq!(updated, service().readiness(&request));

    request.as_object_mut().unwrap().remove("candidate");
    assert_eq!(state.readiness(&request)["ready"], true);
    request["candidate"] = Value::Null;
    assert_eq!(state.readiness(&request)["ready"], false);
    assert_eq!(hits(), 1);
}

#[test]
fn persistent_process_survives_results_cancellation_and_fenced_failure() {
    let root = std::env::current_dir()
        .unwrap()
        .join("tmp")
        .join(format!("worker-reuse-{}", id().unwrap()));
    fs::create_dir_all(&root).unwrap();
    let shell = PathBuf::from(std::env::var_os("SystemRoot").unwrap())
        .join("System32/WindowsPowerShell/v1.0/powershell.exe");
    let script = r#"
$ErrorActionPreference = 'Stop'
if ($env:METACLAW_HARP_HTTP_SETUP_REUSE -ne '1') { exit 2 }
[Console]::Out.WriteLine('{"event":"ready","schema":"metaclaw.rust-scene-worker/1","numerical_runtime":"rust"}')
while ($null -ne ($line = [Console]::ReadLine())) {
    $request = ConvertFrom-Json -InputObject $line
    if ($request.command -eq 'close') {
        [Console]::Out.WriteLine('{"event":"closed","gpu_fence_verified":true,"owned_resources_released":true}')
        exit 0
    }
    $event = @{event='result';request_id=$request.request_id;result=@{status=$request.outcome}}
    if ($request.outcome -eq 'failed') {
        $event = @{event='failed';request_id=$request.request_id;gpu_cleanup_verified=$true}
    }
    [Console]::Out.WriteLine(($event | ConvertTo-Json -Compress -Depth 4))
}
exit 1
"#;
    let c: Config = serde_json::from_value(json!({
        "port":8999,"static_root":root,"jobs_root":root,"token_env":"TEST",
        "worker":shell,"defer_antenna_start":true,"antenna_profile":"general_pec_direct",
        "worker_arguments":["-NoLogo","-NoProfile","-NonInteractive","-Command",script]
    }))
    .unwrap();
    let mut slot = Slot::new(&c);
    slot.start().unwrap();
    let original_pid = slot.pid().unwrap();
    for (index, outcome) in ["completed", "cancelled", "failed", "completed"]
        .iter()
        .enumerate()
    {
        slot.start().unwrap();
        assert_eq!(slot.pid(), Some(original_pid));
        slot.send(&json!({"command":"solve","request_id":index.to_string(),"outcome":outcome}))
            .unwrap();
        let event = slot
            .owner
            .current()
            .unwrap()
            .rx
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        assert_eq!(event["request_id"], index.to_string());
        if *outcome == "failed" {
            assert_eq!(event["event"], "failed");
            assert_eq!(event["gpu_cleanup_verified"], true);
        } else {
            assert_eq!(event["result"]["status"], *outcome);
        }
        assert!(slot.running().unwrap());
        assert!(slot.can_dispatch());
        assert_eq!(slot.phase(), Phase::Running);
    }
    let receipt = slot.close().unwrap();
    assert_eq!(receipt["owned_resources_released"], true);
    assert_eq!(slot.phase(), Phase::Closed);
    assert!(
        slot.owner
            .current_mut()
            .unwrap()
            .child
            .try_wait()
            .unwrap()
            .is_some()
    );
    assert!(slot.start().is_err());
    assert!(!slot.can_dispatch());
    drop(slot);
    fs::remove_dir_all(root).unwrap();
}
