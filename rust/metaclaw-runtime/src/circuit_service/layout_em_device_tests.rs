//! The capability route's live device inventory, with a stub in place of nvidia-smi.
use super::*;

/// Prints `devices.txt` from its own folder; `device-fail` makes it print that file's bytes
/// (the existing cases leave it empty) and exit 9, and `device-sleep` makes it outlast the
/// host's bound. It records its arguments.
/// A call that names `compute_cap` is the capability query and touches none of those: it
/// records its arguments in `capability-args` and prints `capability.txt`;
/// `capability-fail` makes it print that file's bytes and exit 2, as an nvidia-smi that
/// does not know the field prints its sentence and exits 2, and `capability-sleep` makes it
/// outlast the host's bound.
const DEVICE_STUB: &str = r#"
use std::{env,fs,io::Write,thread,time::Duration};
fn main() {
    let dir=env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let args=env::args().skip(1).collect::<Vec<_>>();
    let fail=|name:&str,code:i32| {
        let mut out=std::io::stdout();
        let _=out.write_all(&fs::read(dir.join(name)).unwrap());
        let _=out.flush();
        std::process::exit(code);
    };
    if args.iter().any(|a| a.contains("compute_cap")) {
        fs::write(dir.join("capability-args"),args.join("\n")).unwrap();
        if dir.join("capability-sleep").exists() { thread::sleep(Duration::from_secs(60)); }
        if dir.join("capability-fail").exists() { fail("capability-fail",2); }
        print!("{}",fs::read_to_string(dir.join("capability.txt")).unwrap());
        return;
    }
    fs::write(dir.join("device-args"),env::args().skip(1).collect::<Vec<_>>().join("\n")).unwrap();
    if dir.join("device-sleep").exists() { thread::sleep(Duration::from_secs(60)); }
    if dir.join("device-fail").exists() { fail("device-fail",9); }
    print!("{}",fs::read_to_string(dir.join("devices.txt")).unwrap());
}
"#;

/// What this host's nvidia-smi 610.88 prints on standard output for a field it does not know
/// (observed with another unknown field name; exit 2, nothing on standard error).
const UNKNOWN_FIELD: &str = "Field \"compute_cap\" is not a valid field to query.\r\n\r\n";

fn device_stub(fixture: &Fixture) -> PathBuf {
    let source = fixture.root.join("device_stub.rs");
    let program = fixture.root.join(if cfg!(windows) {
        "device_stub.exe"
    } else {
        "device_stub"
    });
    fs::write(&source, DEVICE_STUB).unwrap();
    let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let output = Command::new(compiler)
        .args(["--edition=2021", "--crate-name", "layout_device_stub"])
        .arg(&source)
        .arg("-o")
        .arg(&program)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "device stub compilation: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    program
}
fn route(service: &mut Service) -> Value {
    service.request("capabilities", false, None).unwrap()
}

#[test]
fn capability_route_adds_the_live_inventory_and_the_plain_report_stays_process_free() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(
        fixture.root.join("devices.txt"),
        "0, Stub CUDA device, 31459, 32607\n",
    )
    .unwrap();
    fs::write(fixture.root.join("capability.txt"), "0, 8.6\n").unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    service.device_probe = devices::Probe::with_program(program);
    // Every other reader of the report (hello, readiness) starts no process.
    assert!(service.capabilities().get("devices").is_none());
    assert!(!fixture.root.join("device-args").exists());
    let value = route(&mut service);
    // GC-1 (GPU-CLOSURE B1): the row gains its compute capability; the four memory values
    // are compared as before.
    assert_eq!(
        value["devices"],
        json!([{"ordinal":0,"name":"Stub CUDA device",
            "free_bytes":31459u64<<20,"total_bytes":32607u64<<20,
            "compute_capability":"8.6"}])
    );
    assert_eq!(value["device_probe"]["source"], "nvidia-smi");
    assert_eq!(value["device_probe"]["error"], Value::Null);
    assert!(value["device_probe"]["observed_at"].is_string());
    assert!(
        value["device_probe"]["scope"]
            .as_str()
            .unwrap()
            .contains("no CPU fallback")
    );
    assert_eq!(
        fs::read_to_string(fixture.root.join("device-args")).unwrap(),
        "--query-gpu=index,name,memory.free,memory.total\n--format=csv,noheader,nounits"
    );
    // Live rows are not completed-job history and do not set the history flag.
    assert_eq!(value["gpu"], false);
    assert_eq!(value["observed_devices"], json!([]));
    assert_eq!(value["ready"], true);
    service.close().unwrap();
}

#[test]
fn a_failed_or_malformed_device_query_gives_no_rows_and_its_reason() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    for (text, fail, reason) in [
        ("0, Stub CUDA device, 1, 2\n", true, "reported a failure"),
        ("0, Stub CUDA device, 3, 2\n", false, "malformed"),
        ("", false, "no device"),
        (
            "0, A, 1, 2\n1, B, 1, 2\n",
            false,
            "CUDA_DEVICE_ORDER is not PCI_BUS_ID",
        ),
    ] {
        fs::write(fixture.root.join("devices.txt"), text).unwrap();
        if fail {
            fs::write(fixture.root.join("device-fail"), b"").unwrap();
        } else {
            let _ = fs::remove_file(fixture.root.join("device-fail"));
        }
        service.device_probe = devices::Probe::with_program(program.clone());
        let value = route(&mut service);
        assert_eq!(value["devices"], json!([]), "{text:?}");
        assert!(
            value["device_probe"]["error"]
                .as_str()
                .unwrap()
                .contains(reason),
            "{text:?}: {}",
            value["device_probe"]["error"]
        );
        assert_eq!(value["ready"], true);
    }
    service.device_probe = devices::Probe::with_program(fixture.root.join("absent-device-program"));
    let value = route(&mut service);
    assert_eq!(value["devices"], json!([]));
    assert!(
        value["device_probe"]["error"]
            .as_str()
            .unwrap()
            .contains("could not be started")
    );
    service.close().unwrap();
}

#[test]
fn a_silent_device_query_is_ended_at_its_bound() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(fixture.root.join("devices.txt"), "0, Stub, 1, 2\n").unwrap();
    fs::write(fixture.root.join("device-sleep"), b"").unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    service.device_probe = devices::Probe::with_program(program);
    let started = Instant::now();
    let value = route(&mut service);
    // The reply needs the child's output to end, so the 60 s child was ended.
    assert!(started.elapsed() < Duration::from_secs(30));
    assert_eq!(value["devices"], json!([]));
    assert!(
        value["device_probe"]["error"]
            .as_str()
            .unwrap()
            .contains("did not answer within 3 s")
    );
    service.close().unwrap();
}

#[test]
fn a_cpu_only_worker_gets_no_device_query() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(fixture.root.join("devices.txt"), "0, Stub, 1, 2\n").unwrap();
    let mut caps: Value =
        serde_json::from_slice(&fs::read(fixture.root.join("capabilities.json")).unwrap()).unwrap();
    caps["gpu"] = json!(false);
    fixture.capabilities(caps);
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    service.device_probe = devices::Probe::with_program(program);
    let value = route(&mut service);
    assert_eq!(value["ready"], true);
    assert!(value.get("devices").is_none());
    assert!(value.get("device_probe").is_none());
    assert!(!fixture.root.join("device-args").exists());
    service.close().unwrap();
}

// GC-1 (GPU-CLOSURE B1 d): the compute capability comes from a second, separate query.

#[test]
fn both_device_queries_answer_and_the_row_carries_the_compute_capability() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(
        fixture.root.join("devices.txt"),
        "0, Stub CUDA device, 31459, 32607\n",
    )
    .unwrap();
    fs::write(fixture.root.join("capability.txt"), "0, 12.0\n").unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    service.device_probe = devices::Probe::with_program(program);
    let value = route(&mut service);
    assert_eq!(
        value["devices"],
        json!([{"ordinal":0,"name":"Stub CUDA device",
            "free_bytes":31459u64<<20,"total_bytes":32607u64<<20,
            "compute_capability":"12.0"}])
    );
    assert_eq!(value["device_probe"]["error"], Value::Null);
    assert_eq!(value["device_probe"]["capability_error"], Value::Null);
    // Two calls: the memory query as it always was, and the capability alone by index.
    assert_eq!(
        fs::read_to_string(fixture.root.join("device-args")).unwrap(),
        "--query-gpu=index,name,memory.free,memory.total\n--format=csv,noheader,nounits"
    );
    assert_eq!(
        fs::read_to_string(fixture.root.join("capability-args")).unwrap(),
        "--query-gpu=index,compute_cap\n--format=csv,noheader,nounits"
    );
    // A burst of requests reuses the one reply: neither query runs again.
    fs::remove_file(fixture.root.join("device-args")).unwrap();
    fs::remove_file(fixture.root.join("capability-args")).unwrap();
    assert_eq!(route(&mut service)["devices"], value["devices"]);
    assert!(!fixture.root.join("device-args").exists());
    assert!(!fixture.root.join("capability-args").exists());
    service.close().unwrap();
}

#[test]
fn a_refused_capability_query_keeps_the_memory_rows_and_gives_its_own_reason() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(
        fixture.root.join("devices.txt"),
        "0, Stub CUDA device, 31459, 32607\n",
    )
    .unwrap();
    // An nvidia-smi that does not know the field: its sentence and exit 2 for any call naming it.
    fs::write(fixture.root.join("capability-fail"), UNKNOWN_FIELD).unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    service.device_probe = devices::Probe::with_program(program);
    let value = route(&mut service);
    // GC-1 repair (review finding 2): the reason repeats the tool's own first line, so a tool
    // older than the field does not read like a broken tool.
    let reason = "compute capability query: nvidia-smi reported a failure: \"Field \\\"compute_cap\\\" is not a valid field to query.\"";
    assert_eq!(
        value["devices"],
        json!([{"ordinal":0,"name":"Stub CUDA device",
            "free_bytes":31459u64<<20,"total_bytes":32607u64<<20,
            "compute_capability":null,"compute_capability_error":reason}])
    );
    // It is not the memory query's error; it stands beside it.
    assert_eq!(value["device_probe"]["error"], Value::Null);
    assert_eq!(value["device_probe"]["capability_error"], reason);
    assert!(fixture.root.join("capability-args").exists());
    assert_eq!(value["ready"], true);
    service.close().unwrap();
}

#[test]
fn a_failed_capability_query_says_what_the_tool_printed_and_never_uses_it_as_a_value() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(
        fixture.root.join("devices.txt"),
        "0, Stub CUDA device, 31459, 32607\n",
    )
    .unwrap();
    // Read only if the stand-in did not fail: none of the cases below may give it.
    fs::write(fixture.root.join("capability.txt"), "0, 12.0\n").unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    let plain = "compute capability query: nvidia-smi reported a failure";
    let long = format!("{}\r\n", "y".repeat(200));
    let over_the_bound = "y".repeat(70000);
    let cases: [(&[u8], String); 8] = [
        // A tool that ends with a failure status and prints nothing: the fixed reason alone.
        (b"", plain.into()),
        (b"\r\n \r\n", plain.into()),
        // The first non-empty line only, without its line end.
        (
            b"\r\nUnable to determine the device handle for GPU0: Unknown Error\r\nsecond line\r\n",
            format!("{plain}: \"Unable to determine the device handle for GPU0: Unknown Error\""),
        ),
        // A well-formed row from a call that failed is repeated, never read as the capability.
        (b"0, 12.0\n", format!("{plain}: \"0, 12.0\"")),
        // The repeated piece is bounded (64 characters) and escaped.
        (long.as_bytes(), format!("{plain}: \"{}\"", "y".repeat(64))),
        (
            b"a\x07\x1b[31m\"quoted\"\n",
            format!("{plain}: \"a\\u{{7}}\\u{{1b}}[31m\\\"quoted\\\"\""),
        ),
        // Output that cannot be read as text or within its bound is not repeated.
        (b"\xff\xfe is not text\n", plain.into()),
        (over_the_bound.as_bytes(), plain.into()),
    ];
    for (printed, reason) in cases {
        fs::write(fixture.root.join("capability-fail"), printed).unwrap();
        service.device_probe = devices::Probe::with_program(program.clone());
        let value = route(&mut service);
        let shown = String::from_utf8_lossy(&printed[..printed.len().min(80)]).into_owned();
        assert_eq!(
            value["devices"],
            json!([{"ordinal":0,"name":"Stub CUDA device",
                "free_bytes":31459u64<<20,"total_bytes":32607u64<<20,
                "compute_capability":null,"compute_capability_error":reason}]),
            "{shown:?}"
        );
        assert_eq!(value["device_probe"]["error"], Value::Null, "{shown:?}");
        assert_eq!(
            value["device_probe"]["capability_error"],
            reason.as_str(),
            "{shown:?}"
        );
    }
    // Without the failure the same stand-in gives the capability: the refusals are the call's.
    fs::remove_file(fixture.root.join("capability-fail")).unwrap();
    service.device_probe = devices::Probe::with_program(program);
    let value = route(&mut service);
    assert_eq!(value["devices"][0]["compute_capability"], "12.0");
    assert_eq!(value["device_probe"]["capability_error"], Value::Null);
    service.close().unwrap();
}

#[test]
fn a_failed_memory_query_keeps_its_fixed_reason_whatever_the_tool_printed() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(fixture.root.join("devices.txt"), "0, Stub, 1, 2\n").unwrap();
    fs::write(fixture.root.join("capability.txt"), "0, 12.0\n").unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    // The memory query's reason is not changed by the capability query's repeated line.
    for printed in [
        "",
        "Field \"memory.free\" is not a valid field to query.\r\n\r\n",
        "0, Stub, 1, 2\n",
    ] {
        fs::write(fixture.root.join("device-fail"), printed).unwrap();
        service.device_probe = devices::Probe::with_program(program.clone());
        let value = route(&mut service);
        assert_eq!(value["devices"], json!([]), "{printed:?}");
        assert_eq!(
            value["device_probe"]["error"], "nvidia-smi reported a failure",
            "{printed:?}"
        );
        assert_eq!(
            value["device_probe"]["capability_error"],
            Value::Null,
            "{printed:?}"
        );
        assert!(
            !fixture.root.join("capability-args").exists(),
            "{printed:?}"
        );
    }
    service.close().unwrap();
}

#[test]
fn malformed_capability_values_are_unknown_with_a_reason() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(
        fixture.root.join("devices.txt"),
        "0, Stub CUDA device, 31459, 32607\n",
    )
    .unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    let memory = |value: &Value| {
        assert_eq!(value["devices"].as_array().unwrap().len(), 1);
        let row = &value["devices"][0];
        assert_eq!(row["ordinal"], 0);
        assert_eq!(row["name"], "Stub CUDA device");
        assert_eq!(row["free_bytes"], 31459u64 << 20);
        assert_eq!(row["total_bytes"], 32607u64 << 20);
        assert_eq!(value["device_probe"]["error"], Value::Null);
    };
    // The call answers and names the device; its value is not <major>.<minor>.
    for text in [
        "0, [N/A]\n",
        "0,\n",
        "0, 12\n",
        "0, twelve\n",
        "0, 8.6.1\n",
        "0, -8.6\n",
        "0, +8.6\n",
        "0, 8.06\n",
        "0, 8,6\n",
        "0, 8. 6\n",
        "0, 0x8.6\n",
    ] {
        fs::write(fixture.root.join("capability.txt"), text).unwrap();
        service.device_probe = devices::Probe::with_program(program.clone());
        let value = route(&mut service);
        memory(&value);
        let row = &value["devices"][0];
        assert_eq!(row["compute_capability"], Value::Null, "{text:?}");
        let reason = row["compute_capability_error"].as_str().unwrap();
        assert!(
            reason.contains("as the compute capability of device 0")
                && reason.ends_with("which is not <major>.<minor>"),
            "{text:?}: {reason}"
        );
        assert_eq!(
            value["device_probe"]["capability_error"],
            Value::Null,
            "{text:?}"
        );
    }
    // A reply that cannot be read by index is the call's failure and every row's reason.
    for (text, reason) in [
        ("", "nvidia-smi listed no device"),
        ("12.0\n", "nvidia-smi row is malformed"),
        ("x, 12.0\n", "nvidia-smi row is malformed"),
        ("0, 12.0\n0, 8.6\n", "nvidia-smi row is malformed"),
    ] {
        fs::write(fixture.root.join("capability.txt"), text).unwrap();
        service.device_probe = devices::Probe::with_program(program.clone());
        let value = route(&mut service);
        memory(&value);
        let row = &value["devices"][0];
        assert_eq!(row["compute_capability"], Value::Null, "{text:?}");
        let failure = value["device_probe"]["capability_error"].as_str().unwrap();
        assert!(
            failure.starts_with("compute capability query: ") && failure.contains(reason),
            "{text:?}: {failure}"
        );
        assert_eq!(row["compute_capability_error"], failure, "{text:?}");
    }
    // The same stand-in with a well-formed value gives it, so the refusals above are the values'.
    fs::write(fixture.root.join("capability.txt"), "0, 8.10\n").unwrap();
    service.device_probe = devices::Probe::with_program(program);
    let value = route(&mut service);
    memory(&value);
    assert_eq!(value["devices"][0]["compute_capability"], "8.10");
    assert!(
        value["devices"][0]
            .get("compute_capability_error")
            .is_none()
    );
    service.close().unwrap();
}

#[test]
fn a_memory_row_without_a_capability_row_is_unknown() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(
        fixture.root.join("devices.txt"),
        "0, Stub A, 1000, 2000\n1, Stub B, 3000, 4000\n",
    )
    .unwrap();
    // The capability call lists devices 1 and 2; the memory call listed 0 and 1.
    fs::write(fixture.root.join("capability.txt"), "1, 8.6\n2, 12.0\n").unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    service.device_probe = devices::Probe::with_program(program).ordered_by_bus();
    let value = route(&mut service);
    assert_eq!(
        value["devices"],
        json!([
            {"ordinal":0,"name":"Stub A","free_bytes":1000u64<<20,"total_bytes":2000u64<<20,
                "compute_capability":null,
                "compute_capability_error":"nvidia-smi listed no compute capability for device 0"},
            {"ordinal":1,"name":"Stub B","free_bytes":3000u64<<20,"total_bytes":4000u64<<20,
                "compute_capability":"8.6"},
        ])
    );
    // The call itself answered: the unmatched row carries its reason, no memory row was
    // made for device 2, and neither query failed.
    assert_eq!(value["device_probe"]["error"], Value::Null);
    assert_eq!(value["device_probe"]["capability_error"], Value::Null);
    service.close().unwrap();
}

#[test]
fn a_silent_capability_query_is_ended_at_its_bound_and_keeps_the_rows() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(
        fixture.root.join("devices.txt"),
        "0, Stub CUDA device, 31459, 32607\n",
    )
    .unwrap();
    fs::write(fixture.root.join("capability.txt"), "0, 12.0\n").unwrap();
    fs::write(fixture.root.join("capability-sleep"), b"").unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    service.device_probe = devices::Probe::with_program(program);
    let started = Instant::now();
    let value = route(&mut service);
    // The reply needs the child's output to end, so the 60 s child was ended.
    assert!(started.elapsed() < Duration::from_secs(30));
    let reason = "compute capability query: nvidia-smi did not answer within 3 s";
    assert_eq!(
        value["devices"],
        json!([{"ordinal":0,"name":"Stub CUDA device",
            "free_bytes":31459u64<<20,"total_bytes":32607u64<<20,
            "compute_capability":null,"compute_capability_error":reason}])
    );
    assert_eq!(value["device_probe"]["error"], Value::Null);
    assert_eq!(value["device_probe"]["capability_error"], reason);
    service.close().unwrap();
}

#[test]
fn no_capability_query_is_started_without_memory_rows() {
    let fixture = Fixture::new();
    let program = device_stub(&fixture);
    fs::write(fixture.root.join("devices.txt"), "0, Stub, 1, 2\n").unwrap();
    fs::write(fixture.root.join("capability.txt"), "0, 12.0\n").unwrap();
    fs::write(fixture.root.join("device-fail"), b"").unwrap();
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    service.device_probe = devices::Probe::with_program(program);
    let value = route(&mut service);
    assert_eq!(value["devices"], json!([]));
    assert!(
        value["device_probe"]["error"]
            .as_str()
            .unwrap()
            .contains("reported a failure")
    );
    // Nothing to join a capability to: the second call was not made and has no failure.
    assert!(fixture.root.join("device-args").exists());
    assert!(!fixture.root.join("capability-args").exists());
    assert_eq!(value["device_probe"]["capability_error"], Value::Null);
    service.close().unwrap();
}
