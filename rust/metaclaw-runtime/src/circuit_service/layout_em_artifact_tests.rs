//! Stub-worker tests for /2 and /4 admission, artifacts, progress and device
//! facts. No numerical solve runs; every byte is written by the stub.
use super::*;
use crate::filter_designer_service::Reply;
use std::path::Path;

const ALL: [&str; 3] = [
    "metahz.layout-em-input/1",
    "metahz.layout-em-input/2",
    "metahz.layout-em-input/4",
];
const WINDOWS_PROCESS_SCHEDULING_CEILING: Duration = Duration::from_secs(30);
const WEEK_LONG_JOB: Duration = Duration::from_secs(7 * 24 * 60 * 60);

fn assert_finishes_without_waiting_for_week_long_job(started: Instant, operation: &str) {
    let elapsed = started.elapsed();
    assert!(
        elapsed < WINDOWS_PROCESS_SCHEDULING_CEILING,
        "{operation} exceeded the Windows process scheduling ceiling: {elapsed:?}"
    );
    assert!(
        elapsed.saturating_mul(1_000) < WEEK_LONG_JOB,
        "{operation} did not finish at least 1000x faster than the simulated week-long job: {elapsed:?}"
    );
}

fn wait_for_stub_pid(root: &Path) -> u32 {
    let started = Instant::now();
    loop {
        if let Ok(text) = fs::read_to_string(root.join("pid")) {
            if let Ok(pid) = text.trim().parse() {
                return pid;
            }
        }
        assert!(
            started.elapsed() < WINDOWS_PROCESS_SCHEDULING_CEILING,
            "the CUDA stub did not publish its pid within the Windows process scheduling ceiling"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn config(fixture: &Fixture, bytes: u64) -> Config {
    let mut config = fixture.config();
    config.max_artifact_bytes = bytes;
    config
}

fn gpu_resources() -> Value {
    json!({"device_ordinal":0,"device_name":"Stub CUDA device",
        "device_memory_total_bytes":8589934592u64,
        "device_memory_free_bytes_at_admission":7516192768u64,
        "peak_estimated_device_bytes_in_flight":3221225472u64,
        "device_memory_peak_scope":"Conservative allocation reservations in flight; not process GPU memory sampling",
        "device_runs":[
            {"frequency_group_index":0,"discretization":"base","excitation":"P1",
             "device_ordinal":0,"device_name":"Stub CUDA device","device_peak_bytes":1000,
             "reserved_device_bytes":2000},
            {"frequency_group_index":0,"discretization":"base","excitation":"P2",
             "device_ordinal":0,"device_name":"Stub CUDA device","device_peak_bytes":1500,
             "reserved_device_bytes":2500,"unrelated":{"nested":true}}]})
}

fn download(service: &mut Service, id: &str, name: &str, range: &[&str]) -> Reply {
    let ranges: Vec<String> = range.iter().map(|s| (*s).to_string()).collect();
    service.artifact_download(id, name, &ranges)
}

#[test]
fn layout_stack_and_board_schemas_get_week_walls_and_raised_artifact_limits() {
    let fixture = Fixture::new();
    fixture.schemas(&ALL);
    let service = Service::open_layout_em(config(&fixture, 1 << 30)).unwrap();
    let caps = service.capabilities();
    assert_eq!(caps["ready"], true);
    let walls = &caps["maximum_wall_seconds_by_input_schema"];
    assert_eq!(walls["metahz.layout-em-input/1"], 3600);
    assert_eq!(walls["metahz.layout-em-input/2"], 604800);
    assert_eq!(walls["metahz.layout-em-input/4"], 604800);
    let bytes = &caps["maximum_artifact_bytes_by_input_schema"];
    assert_eq!(bytes["metahz.layout-em-input/1"], 128 << 20);
    assert_eq!(bytes["metahz.layout-em-input/2"], 1 << 30);
    assert_eq!(bytes["metahz.layout-em-input/4"], 1 << 30);
    let capture = &caps["maximum_field_capture_bytes_by_input_schema"];
    assert!(capture.get("metahz.layout-em-input/1").is_none());
    assert!(capture["metahz.layout-em-input/4"].as_u64().unwrap() >= 536_870_912);
    assert_eq!(
        caps["input_limits"]["metahz.layout-em-input/4"]["maximum_artifact_bytes"],
        1 << 30
    );
    assert_eq!(caps["maximum_artifact_bytes"], 1 << 30);
    assert_eq!(
        caps["result_dataset_schemas"],
        json!(["metahz.layout-em-dataset/2", "metahz.layout-em-dataset/3"])
    );
    assert_eq!(caps["artifact_routes"]["maximum_response_bytes"], 64 << 20);
    assert_eq!(caps["progress"]["worker_reports_progress"], false);
    assert_eq!(
        service.request_wall_limit(&stack_request(604800.)).unwrap(),
        Duration::from_secs(604800)
    );
    assert!(service.request_wall_limit(&stack_request(604801.)).is_err());
    assert_eq!(service.artifact_limit(&stack_request(1.)), 1 << 30);
    let mut legacy = request(1.);
    legacy["input"]["schema"] = json!("metahz.layout-em-input/1");
    assert_eq!(service.artifact_limit(&legacy), 128 << 20);
    drop(service);
    // The operator bound still clamps every schema, and the host ceiling is 1 GiB.
    let service = Service::open_layout_em(config(&fixture, 64 << 20)).unwrap();
    let caps = service.capabilities();
    assert_eq!(
        caps["maximum_artifact_bytes_by_input_schema"]["metahz.layout-em-input/4"],
        64 << 20
    );
    assert_eq!(
        caps["maximum_field_capture_bytes_by_input_schema"]["metahz.layout-em-input/4"],
        0
    );
    drop(service);
    assert!(Service::open_layout_em(config(&fixture, (1 << 30) + 1)).is_err());
    assert!(Service::open_layout_em(config(&fixture, (1 << 20) - 1)).is_err());
    let mut circuit = config(&fixture, 256 << 20);
    circuit.root = fixture.root.join("circuit");
    circuit.max_wall_seconds = 1800;
    assert!(Service::open(circuit).is_err());
}

#[test]
fn layout_capture_ceiling_is_admitted_against_the_job_artifact_budget() {
    let fixture = Fixture::new();
    fixture.schemas(&ALL);
    fixture.sleep();
    let mut capture = stack_request(604800.);
    capture["input"]["field_capture"] = json!({"component":"ez","frames":120});
    let mut service = Service::open_layout_em(config(&fixture, 256 << 20)).unwrap();
    // Default 512 MiB ceiling does not fit 256 MiB less the record reserve.
    let refused = submit(&mut service, "capture-default", capture.clone()).unwrap_err();
    assert!(refused.contains("capture allowance"), "{refused}");
    assert!(refused.contains("max_capture_bytes"), "{refused}");
    assert!(!service.busy());
    let mut small = capture.clone();
    small["input"]["field_capture"]["max_capture_bytes"] = json!(160 << 20);
    let row = submit(&mut service, "capture-small", small).unwrap();
    assert_eq!(row["artifact_limit_bytes"], 256 << 20);
    let id = row["id"].as_str().unwrap().to_owned();
    service
        .request(&format!("jobs/{id}/cancel"), true, Some(json!({})))
        .unwrap();
    service.close().unwrap();
    drop(service);
    // With the 1 GiB host ceiling the worker default 512 MiB capture is kept.
    let mut service = Service::open_layout_em(config(&fixture, 1 << 30)).unwrap();
    let row = submit(&mut service, "capture-512", capture.clone()).unwrap();
    assert_eq!(row["artifact_limit_bytes"], 1 << 30);
    assert_eq!(service.active.as_ref().unwrap().artifact_limit, 1 << 30);
    let mut board = request(604800.);
    board["input"]["field_capture"] = json!({"max_capture_bytes":536870912});
    service
        .request(
            &format!("jobs/{}/cancel", row["id"].as_str().unwrap()),
            true,
            Some(json!({})),
        )
        .unwrap();
    let board_row = submit(&mut service, "board-capture-512", board).unwrap();
    assert_eq!(board_row["status"], "running");
    service.close().unwrap();
}

#[test]
fn layout_results_admit_two_and_three_port_datasets_and_refuse_other_names() {
    let fixture = Fixture::new();
    fixture.schemas(&ALL);
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    for (index, (schema, expected)) in [
        ("metahz.layout-em-dataset/2", "completed"),
        ("metahz.layout-em-dataset/3", "completed"),
        ("metahz.layout-em-dataset/9", "failed"),
    ]
    .into_iter()
    .enumerate()
    {
        let input = stack_request(10.);
        fixture.result_dataset(&input, json!({"schema":schema,"resources":{}}));
        let row = submit(&mut service, &format!("dataset-{index}"), input).unwrap();
        let settled = settle(&mut service, row["id"].as_str().unwrap());
        assert_eq!(settled["status"], expected, "{schema}");
        if expected == "failed" {
            assert!(
                settled["error"]
                    .as_str()
                    .unwrap()
                    .contains("dataset schema metahz.layout-em-dataset/9")
            );
            assert_eq!(settled["cleanup_verified"], true);
        }
    }
    assert!(!service.busy(), "a refused dataset name is not a fence");
    service.close().unwrap();
}

#[test]
fn layout_artifacts_are_listed_ranged_bounded_and_restored_with_the_job() {
    let fixture = Fixture::new();
    fixture.schemas(&ALL);
    let total = (64 << 20) + 4096 + 7;
    let data: Vec<u8> = (0..total).map(|i| (i % 251) as u8).collect();
    let header = b"{\"schema\":\"metahz.field-capture/1\"}\n".to_vec();
    fixture.extra("field_capture.bin", &data);
    fixture.extra("field_capture.json", &header);
    fixture.extra("network.s3p", b"! stub\n");
    fixture.extra("bad name.bin", b"not served");
    fixture.extra_directory("native-scratch");
    let input = stack_request(3600.);
    fixture.result_dataset(
        &input,
        json!({"schema":"metahz.layout-em-dataset/3","resources":gpu_resources(),
            "field_capture":{"schema":"metahz.field-capture-reference/1",
                "file":"field_capture.bin","header_file":"field_capture.json",
                "data_bytes":total,"header_bytes":header.len()}}),
    );
    let config = config(&fixture, 1 << 30);
    let mut service = Service::open_layout_em(config.clone()).unwrap();
    let row = submit(&mut service, "artifacts", input).unwrap();
    let id = row["id"].as_str().unwrap().to_owned();
    let settled = settle(&mut service, &id);
    assert_eq!(settled["status"], "completed", "{settled}");
    let names: Vec<_> = settled["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["name"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        names,
        ["field_capture.bin", "field_capture.json", "network.s3p"]
    );
    let list = service
        .request(&format!("jobs/{id}/artifacts"), false, None)
        .unwrap();
    assert_eq!(list["artifacts"][0]["bytes"], total);
    assert_eq!(
        list["artifacts"][0]["media_type"],
        "application/octet-stream"
    );
    assert_eq!(list["artifacts"][1]["media_type"], "application/json");
    assert_eq!(
        list["artifacts"][2]["media_type"],
        "text/plain; charset=utf-8"
    );
    assert_eq!(list["artifact_limit_bytes"], 1 << 30);
    assert_eq!(list["maximum_response_bytes"], 64 << 20);
    // Device facts come only from the completed dataset's resources block.
    let device = &settled["device"];
    assert_eq!(device["kind"], "cuda");
    assert_eq!(device["device"], "cuda:0");
    assert_eq!(device["name"], "Stub CUDA device");
    assert_eq!(device["max_run_device_peak_bytes"], 1500);
    assert_eq!(
        device["peak_estimated_device_bytes_in_flight"],
        3221225472u64
    );
    assert_eq!(device["runs_on_device"], 2);
    assert_eq!(device["runs"][1]["excitation"], "P2");
    assert!(device["runs"][1].get("unrelated").is_none());
    // Whole small file, bounded ranges, suffix and open-ended reads.
    let reply = download(&mut service, &id, "field_capture.json", &[]);
    assert_eq!(reply.status, 200);
    assert_eq!(reply.body, header);
    assert_eq!(reply.content_type, "application/json");
    assert_eq!(reply.headers["Accept-Ranges"], "bytes");
    let whole = download(&mut service, &id, "field_capture.bin", &[]);
    assert_eq!(whole.status, 413);
    assert_eq!(
        whole.headers["X-MetaClaw-Artifact-Bytes"],
        total.to_string()
    );
    let part = download(&mut service, &id, "field_capture.bin", &["bytes=1000-1015"]);
    assert_eq!(part.status, 206);
    assert_eq!(part.body, data[1000..1016]);
    assert_eq!(
        part.headers["Content-Range"],
        format!("bytes 1000-1015/{total}")
    );
    let suffix = download(&mut service, &id, "field_capture.bin", &["bytes=-4"]);
    assert_eq!(suffix.body, data[total - 4..]);
    assert_eq!(
        suffix.headers["Content-Range"],
        format!("bytes {}-{}/{total}", total - 4, total - 1)
    );
    let open = download(&mut service, &id, "field_capture.bin", &["bytes=0-"]);
    assert_eq!(open.status, 206);
    assert_eq!(open.body.len(), 64 << 20);
    assert_eq!(
        open.headers["Content-Range"],
        format!("bytes 0-{}/{total}", (64 << 20) - 1)
    );
    let rest = download(
        &mut service,
        &id,
        "field_capture.bin",
        &[&format!("bytes={}-", 64 << 20)],
    );
    assert_eq!(rest.body, data[64 << 20..]);
    let past = download(
        &mut service,
        &id,
        "field_capture.bin",
        &[&format!("bytes={total}-")],
    );
    assert_eq!(past.status, 416);
    assert_eq!(past.headers["Content-Range"], format!("bytes */{total}"));
    for bad in [
        "bytes=0-1,4-5",
        "items=0-1",
        "bytes=9-3",
        "bytes=a-b",
        "bytes=-",
    ] {
        assert_eq!(
            download(&mut service, &id, "field_capture.bin", &[bad]).status,
            400,
            "{bad}"
        );
    }
    assert_eq!(
        download(
            &mut service,
            &id,
            "field_capture.bin",
            &["bytes=0-1", "bytes=2-3"]
        )
        .status,
        400
    );
    for name in [
        "../input.json",
        "result.json",
        "input.json",
        "bad name.bin",
        "native-scratch",
        "absent.bin",
        ".hidden",
        "a/b",
    ] {
        assert_eq!(download(&mut service, &id, name, &[]).status, 404, "{name}");
    }
    assert_eq!(
        download(
            &mut service,
            "000000000000000000000000",
            "field_capture.bin",
            &[]
        )
        .status,
        404
    );
    // Stored and restored with the job.
    service.close().unwrap();
    drop(service);
    let mut reopened = Service::open_layout_em(config.clone()).unwrap();
    assert_eq!(reopened.capabilities()["ready"], true);
    let again = download(&mut reopened, &id, "field_capture.bin", &["bytes=-4"]);
    assert_eq!(again.body, data[total - 4..]);
    assert_eq!(
        reopened
            .request(&format!("jobs/{id}/artifacts"), false, None)
            .unwrap()["artifacts"],
        list["artifacts"]
    );
    reopened.close().unwrap();
    drop(reopened);
    // A changed stored artifact fences the namespace on reopen.
    let path = fixture
        .root
        .join("state/jobs")
        .join(&id)
        .join("process/output/field_capture.bin");
    fs::write(&path, &data[..16]).unwrap();
    let mut changed = Service::open_layout_em(config).unwrap();
    assert_eq!(changed.capabilities()["ready"], false);
    assert!(
        changed
            .request(&format!("jobs/{id}/artifacts"), false, None)
            .is_err()
    );
    assert_eq!(
        download(&mut changed, &id, "field_capture.bin", &[]).status,
        409
    );
    // The fixture removes its own tree; release the fenced record first.
    drop(changed);
}

#[test]
fn layout_artifacts_outside_the_job_limit_or_reference_fail_without_a_fence() {
    let fixture = Fixture::new();
    fixture.schemas(&ALL);
    let input = request(60.);
    fixture.extra("field_capture.bin", &vec![7u8; 2 << 20]);
    fixture.result_dataset(&input, json!({"schema":"metahz.layout-em-dataset/2"}));
    let mut service = Service::open_layout_em(config(&fixture, 2 << 20)).unwrap();
    let row = submit(&mut service, "over-limit", input.clone()).unwrap();
    let settled = settle(&mut service, row["id"].as_str().unwrap());
    assert!(["failed"].contains(&settled["status"].as_str().unwrap()));
    assert!(settled["error"].as_str().unwrap().contains("artifact"));
    assert!(
        service
            .request(
                &format!("jobs/{}/artifacts", row["id"].as_str().unwrap()),
                false,
                None
            )
            .unwrap_err()
            .contains("completed job")
    );
    assert!(!service.busy());
    service.close().unwrap();
    drop(service);
    // A capture reference that does not match the written files is refused.
    fixture.clear_extra();
    fixture.extra("field_capture.bin", b"12345678");
    fixture.extra("field_capture.json", b"{}\n");
    let input = request(61.);
    fixture.result_dataset(
        &input,
        json!({"schema":"metahz.layout-em-dataset/2","field_capture":{
            "file":"field_capture.bin","header_file":"field_capture.json",
            "data_bytes":9,"header_bytes":3}}),
    );
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    let row = submit(&mut service, "reference", input).unwrap();
    let settled = settle(&mut service, row["id"].as_str().unwrap());
    assert_eq!(settled["status"], "failed");
    assert!(
        settled["error"]
            .as_str()
            .unwrap()
            .contains("Field capture reference")
    );
    assert!(!service.busy());
    service.close().unwrap();
}

#[test]
fn layout_status_echoes_bounded_estimate_and_reports_only_host_clock_progress() {
    let fixture = Fixture::new();
    fixture.schemas(&ALL);
    fixture.sleep();
    let input = stack_request(604800.);
    fixture.result_dataset(
        &input,
        json!({"schema":"metahz.layout-em-dataset/2","resources":{}}),
    );
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    for estimate in [
        json!([1, 2]),
        json!("1 h"),
        json!({"padding":"x".repeat(4096)}),
    ] {
        let refused = service
            .request(
                "jobs",
                true,
                Some(
                    json!({"client_request_id":"bad-estimate","request":input,"estimate":estimate}),
                ),
            )
            .unwrap_err();
        assert!(refused.contains("estimate"), "{refused}");
    }
    assert!(
        service
            .request(
                "jobs",
                true,
                Some(json!({"client_request_id":"unknown-field","request":input,"progress":0.5})),
            )
            .is_err()
    );
    let estimate = json!({"schema":"metaclaw.board-harp-cost/1","wall_seconds":5400.0,
        "cell_steps":7.9e11,"device":"cuda:0"});
    let row = service
        .request(
            "jobs",
            true,
            Some(json!({"client_request_id":"estimated","request":input,"estimate":estimate})),
        )
        .unwrap();
    assert_eq!(row["estimate"]["source"], "client_supplied");
    assert_eq!(row["estimate"]["value"], estimate);
    let id = row["id"].as_str().unwrap().to_owned();
    std::thread::sleep(Duration::from_millis(30));
    let running = service.request(&format!("jobs/{id}"), false, None).unwrap();
    assert_eq!(running["status"], "running");
    assert_eq!(running["progress"]["source"], "host_clock");
    assert_eq!(running["progress"]["fraction"], Value::Null);
    assert_eq!(running["progress"]["phase"], Value::Null);
    assert_eq!(running["progress"]["worker_reports_progress"], false);
    assert!(running["progress"]["elapsed_seconds"].as_f64().unwrap() > 0.0);
    assert_eq!(running["progress"]["wall_limit_seconds"], 604800.0);
    assert_eq!(running["device"], Value::Null);
    let listed = service.request("jobs", false, None).unwrap();
    assert_eq!(listed["jobs"][0]["estimate"]["value"], estimate);
    fixture.wake();
    let done = settle(&mut service, &id);
    assert_eq!(done["status"], "completed");
    assert_eq!(done["progress"]["source"], "host_receipt");
    assert!(done["progress"]["elapsed_seconds"].as_f64().unwrap() > 0.0);
    assert_eq!(done["progress"]["fraction"], Value::Null);
    assert_eq!(done["device"]["kind"], "not_recorded");
    assert_eq!(done["device"]["requested_device"], "cuda:0");
    assert_eq!(done["estimate"]["value"], estimate);
    service.close().unwrap();
    drop(service);
    let mut reopened = Service::open_layout_em(fixture.config()).unwrap();
    assert_eq!(
        reopened
            .request(&format!("jobs/{id}"), false, None)
            .unwrap()["estimate"]["value"],
        estimate
    );
    reopened.close().unwrap();
}

#[test]
fn layout_cancelled_cuda_stack_job_reaps_its_child_and_restart_reconciles_without_waiting() {
    let fixture = Fixture::new();
    fixture.schemas(&ALL);
    fixture.sleep();
    let config = fixture.config();
    let mut service = Service::open_layout_em(config.clone()).unwrap();
    let row = submit(&mut service, "week-cuda", stack_request(604800.)).unwrap();
    let id = row["id"].as_str().unwrap().to_owned();
    assert_eq!(
        service.active.as_ref().unwrap().wall_limit,
        Duration::from_secs(604800)
    );
    let pid = wait_for_stub_pid(&fixture.root);
    let child = StubProcess::open(pid);
    assert!(
        child.is_alive(),
        "layout stub {pid} exited before cancellation"
    );
    let running_record = fs::read(
        fixture
            .root
            .join("state/jobs")
            .join(&id)
            .join("record.json"),
    )
    .unwrap();
    let cancel_started = Instant::now();
    let cancelled = service
        .request(&format!("jobs/{id}/cancel"), true, Some(json!({})))
        .unwrap();
    assert_finishes_without_waiting_for_week_long_job(
        cancel_started,
        "layout cancellation and child reap",
    );
    assert_eq!(cancelled["status"], "cancelled");
    assert_eq!(cancelled["cleanup_verified"], true);
    let receipt = service.jobs[&id].receipt.as_ref().unwrap();
    assert!(receipt.cleanup.worker_reaped);
    assert_eq!(receipt.process.pid, pid);
    assert!(!child.is_alive(), "cancelled CUDA stub {pid} still exists");
    assert!(!service.busy());
    service.close().unwrap();
    drop(service);
    // Simulate a host that died while the week-long job was running: its
    // record still says running. Reopen marks it unknown at once and fences
    // new work; it never waits for the wall limit or attaches by PID.
    fs::write(
        fixture
            .root
            .join("state/jobs")
            .join(&id)
            .join("record.json"),
        running_record,
    )
    .unwrap();
    let reopened_at = Instant::now();
    let mut reopened = Service::open_layout_em(config).unwrap();
    let caps = reopened.capabilities();
    assert_eq!(caps["ready"], false);
    assert!(
        caps["reason"]
            .as_str()
            .unwrap()
            .contains("operator reconciliation")
    );
    let status = reopened
        .request(&format!("jobs/{id}"), false, None)
        .unwrap();
    assert_eq!(status["status"], "unknown");
    assert_eq!(status["cleanup_verified"], false);
    assert_eq!(status["progress"]["source"], "none");
    assert!(
        submit(&mut reopened, "after-restart", stack_request(10.))
            .unwrap_err()
            .contains("unfenced")
    );
    assert_finishes_without_waiting_for_week_long_job(
        reopened_at,
        "restart reconciliation and unfenced-work refusal",
    );
    let close_started = Instant::now();
    let closed = reopened.close().unwrap();
    assert_eq!(closed["worker_reaped"], true);
    assert_finishes_without_waiting_for_week_long_job(close_started, "reconciled service close");
}
