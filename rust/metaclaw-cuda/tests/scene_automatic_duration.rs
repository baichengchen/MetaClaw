//! Actual CPU worker protocol against the frozen Python Evaluator trajectory.
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
};

fn compare(expected: &Value, actual: &Value, path: &str) {
    match expected {
        Value::Object(expected) => {
            let actual = actual
                .as_object()
                .unwrap_or_else(|| panic!("{path}: object"));
            assert_eq!(expected.len(), actual.len(), "{path}: keys");
            for (key, value) in expected {
                let found = actual
                    .get(key)
                    .unwrap_or_else(|| panic!("{path}.{key}: missing"));
                if ["observation_wall_s", "sampling_wall_s"].contains(&key.as_str()) {
                    assert!(found.as_f64().is_some_and(|v| v.is_finite() && v >= 0.));
                } else {
                    compare(value, found, &format!("{path}.{key}"));
                }
            }
        }
        Value::Array(expected) => {
            let actual = actual.as_array().unwrap_or_else(|| panic!("{path}: array"));
            assert_eq!(expected.len(), actual.len(), "{path}: length");
            for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
                compare(a, b, &format!("{path}[{i}]"));
            }
        }
        Value::Number(n) if n.is_f64() => {
            let (a, b) = (n.as_f64().unwrap(), actual.as_f64().unwrap());
            assert!(
                b.is_finite() && (a - b).abs() <= 1e-6 * a.abs(),
                "{path}: {a:e} vs {b:e}"
            );
        }
        _ => assert_eq!(expected, actual, "{path}"),
    }
}

fn fixture(name: &str) -> Value {
    serde_json::from_slice(
        &fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/automatic_duration")
                .join(format!("{name}.json")),
        )
        .unwrap(),
    )
    .unwrap()
}

#[test]
fn cpu_devices_match_python_decisions_and_stop_steps() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let packaged_worker = env!("CARGO_BIN_EXE_metaclaw-scene-worker");
    let modes_worker = env!("CARGO_BIN_EXE_metaclaw-scene-modes-worker");
    for (device, name, binary, modes) in [
        ("cpu", "small-cpu-default", packaged_worker, false),
        ("cpu:1", "small-cpu-early", packaged_worker, false),
        ("cpu:2", "small-cpu-exhausted", packaged_worker, false),
        ("cpu:1", "small-cpu-early", modes_worker, true),
        ("cpu:1", "small-cpu-early", packaged_worker, true),
    ] {
        let fixture = fixture(name);
        let session = workspace.join("tmp").join(format!(
            "c9-test-{}-{}-{}",
            std::process::id(),
            device.replace(':', "-"),
            modes
        ));
        fs::create_dir_all(session.parent().unwrap()).unwrap();
        assert!(!session.exists());
        let mut command = Command::new(binary);
        command.arg("unused-cpu-ptx").arg(&session).arg(device);
        if modes {
            command.args(["unused-local-ptx", "unused-hybrid-ptx"]);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let mut input = child.stdin.take().unwrap();
        let mut output = BufReader::new(child.stdout.take().unwrap());
        let event = |output: &mut BufReader<_>| -> Value {
            let mut line = String::new();
            assert!(output.read_line(&mut line).unwrap() > 0, "worker EOF");
            serde_json::from_str(&line).unwrap()
        };
        let ready = event(&mut output);
        assert_eq!(ready["event"], "ready");
        assert_eq!(
            ready["worker_profile"],
            if modes {
                "general_pec_modes"
            } else {
                "general_pec_direct"
            }
        );
        writeln!(
            input,
            "{}",
            json!({"command":"solve","request_id":"fixture","model":fixture["model"]})
        )
        .unwrap();
        input.flush().unwrap();
        let terminal = loop {
            let row = event(&mut output);
            if [Some("result"), Some("failed")].contains(&row["event"].as_str()) {
                break row;
            }
        };
        // Explicitly close/reap even when a comparison below fails.
        writeln!(input, "{}", json!({"command":"close"})).unwrap();
        input.flush().unwrap();
        assert_eq!(event(&mut output)["event"], "closed");
        assert!(child.wait().unwrap().success());
        assert_eq!(terminal["event"], "result", "{terminal}");
        let result = &terminal["result"];
        let expected = &fixture["expected"];
        assert_eq!(
            result["native_forwards"][0]["completed_steps"],
            expected["steps"]
        );
        compare(
            &expected["automatic_duration"],
            &result["automatic_duration"],
            name,
        );
        assert_eq!(
            result["automatic_duration"],
            result["native_forwards"][0]["automatic_duration"]
        );
        assert_eq!(
            result["s11"].as_array().unwrap().len(),
            expected["s11"].as_array().unwrap().len()
        );
        assert_eq!(
            result["frequencies_hz"],
            fixture["model"]["scene"]["frequencies_hz"]
        );
        for (a, b) in expected["s11"]
            .as_array()
            .unwrap()
            .iter()
            .zip(result["s11"].as_array().unwrap())
        {
            let re = a[0].as_f64().unwrap() - b[0].as_f64().unwrap();
            let im = a[1].as_f64().unwrap() - b[1].as_f64().unwrap();
            assert!(re.hypot(im) <= 8.5e-8, "{name}: dS11");
        }
        fs::remove_dir_all(session).unwrap();
    }
}
