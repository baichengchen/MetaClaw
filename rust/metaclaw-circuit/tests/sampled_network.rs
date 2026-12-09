use metaclaw_circuit::job::{Request, execute};
use num_complex::Complex64 as Z;
use serde_json::{Value, json};

fn block(frequencies: &[f64], impedances: &[Z], reference: f64) -> Value {
    json!({"id":"antenna","source":{"kind":"em_simulation","job_id":"fixture_job","native_run_id":"fixture_native","candidate_id":"fixture_candidate","scene_id":"fixture_scene","scene_revision":1,"solver":"independent_analytic_test_fixture","geometry_artifact":"test_fixture_geometry","network_artifact":"test_fixture_samples","limitations":["Test fixture, not a native EM run"]},
        "port_names":["feed"],"terminals":[{"positive":0,"negative":null}],"reference_ohms":[reference],"wave_convention":"power-rms:+jwt",
        "samples":frequencies.iter().zip(impedances).map(|(f,z)| { let s=(*z-reference)/(*z+reference); json!({"frequency_hz":f,"s":[{"re":s.re,"im":s.im}]}) }).collect::<Vec<_>>()})
}
fn request() -> Value {
    let fs = [1e9, 1.5e9, 2e9];
    json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[]},"state_scales":[1.],"equation_scales":[0.001],"em":null,
        "analysis":{"kind":"sampled_scattering","ports":[{"id":"input","positive":0,"negative":null,"reference_ohms":50.}],"frequencies_hz":fs,
        "sampled_networks":[block(&fs,&[Z::new(35.,20.),Z::new(60.,-10.),Z::new(80.,15.)],75.)]}})
}
fn run(value: Value) -> metaclaw_circuit::Result<Value> {
    execute(serde_json::from_value::<Request>(value).unwrap())
}
fn responses(value: &Value) -> &Vec<Value> {
    value["result"]["scattering"]["responses"]
        .as_array()
        .unwrap()
}
fn s(row: &Value, i: usize, j: usize) -> Z {
    Z::new(
        row["s"][i][j]["re"].as_f64().unwrap(),
        row["s"][i][j]["im"].as_f64().unwrap(),
    )
}
fn close(a: Z, b: Z) {
    assert!((a - b).norm() <= 1e-10, "actual={a:?} expected={b:?}");
}

#[test]
fn direct_one_port_preserves_load_and_unequal_references() {
    let output = run(request()).unwrap();
    for (row, z) in
        responses(&output)
            .iter()
            .zip([Z::new(35., 20.), Z::new(60., -10.), Z::new(80., 15.)])
    {
        close(s(row, 0, 0), (z - 50.) / (z + 50.));
    }
    assert_eq!(output["result"]["scope"], "linear_frequency_only");
    assert_eq!(output["result"]["sample_admission"]["dc_inferred"], false);
    assert!(output["result"].get("physical_operating_point").is_none());
    assert_eq!(
        output["result"]["sampled_networks"][0]["source"]["native_run_id"],
        "fixture_native"
    );
}

#[test]
fn series_rlc_and_shunt_capacitor_match_independent_impedance() {
    for part in ["resistor", "inductor", "capacitor"] {
        let mut input = request();
        input["network"]["node_count"] = json!(2);
        input["state_scales"] = if part == "inductor" {
            json!([0.25, 2., 0.005])
        } else {
            json!([0.25, 2.])
        };
        input["equation_scales"] = if part == "inductor" {
            json!([0.003, 0.01, 2.])
        } else {
            json!([0.003, 0.01])
        };
        input["analysis"]["sampled_networks"][0]["terminals"][0]["positive"] = json!(1);
        input["network"]["elements"] = match part {
            "resistor" => json!([{"kind":"resistor","positive":0,"negative":1,"ohms":12.}]),
            "inductor" => {
                json!([{"kind":"inductor","positive":0,"negative":1,"henries":2e-9,"series_ohms":3.}])
            }
            _ => json!([{"kind":"capacitor","positive":0,"negative":1,"farads":1e-12}]),
        };
        let output = run(input).unwrap();
        for (row, z) in
            responses(&output)
                .iter()
                .zip([Z::new(35., 20.), Z::new(60., -10.), Z::new(80., 15.)])
        {
            let omega = std::f64::consts::TAU * row["frequency_hz"].as_f64().unwrap();
            let series = match part {
                "resistor" => Z::new(12., 0.),
                "inductor" => Z::new(3., omega * 2e-9),
                _ => Z::new(0., -1. / (omega * 1e-12)),
            };
            close(s(row, 0, 0), (z + series - 50.) / (z + series + 50.));
        }
    }
    let mut input = request();
    input["network"]["elements"] =
        json!([{"kind":"capacitor","positive":0,"negative":null,"farads":2e-12}]);
    let output = run(input).unwrap();
    for (row, z) in
        responses(&output)
            .iter()
            .zip([Z::new(35., 20.), Z::new(60., -10.), Z::new(80., 15.)])
    {
        let omega = std::f64::consts::TAU * row["frequency_hz"].as_f64().unwrap();
        let load = 1. / (1. / z + Z::new(0., omega * 2e-12));
        close(s(row, 0, 0), (load - 50.) / (load + 50.));
        let residual = row["normalized_mna_residuals"][0].as_f64().unwrap();
        let limit = row["normalized_mna_residual_limits"][0].as_f64().unwrap();
        assert!(residual <= limit);
    }
}

#[test]
fn nonreciprocal_two_port_and_multiple_blocks_preserve_order() {
    let mut input = request();
    input["network"]["node_count"] = json!(2);
    input["state_scales"] = json!([0.2, 3.]);
    input["equation_scales"] = json!([0.01, 0.002]);
    input["analysis"]["ports"] = json!([{"id":"p1","positive":0,"negative":null,"reference_ohms":50.},{"id":"p2","positive":1,"negative":null,"reference_ohms":75.}]);
    let b = &mut input["analysis"]["sampled_networks"][0];
    b["port_names"] = json!(["one", "two"]);
    b["terminals"] = json!([{"positive":0,"negative":null},{"positive":1,"negative":null}]);
    b["reference_ohms"] = json!([50., 75.]);
    let matrix = [
        Z::new(0.1, 0.05),
        Z::new(0.2, -0.05),
        Z::new(0.4, 0.1),
        Z::new(-0.15, 0.02),
    ];
    for row in b["samples"].as_array_mut().unwrap() {
        row["s"] = json!(matrix.map(|v| json!({"re":v.re,"im":v.im})));
    }
    let output = run(input).unwrap();
    for row in responses(&output) {
        for i in 0..2 {
            for j in 0..2 {
                close(s(row, i, j), matrix[i * 2 + j]);
            }
        }
    }
    let mut input = request();
    let first = input["analysis"]["sampled_networks"][0].clone();
    let mut second = first.clone();
    second["id"] = json!("second_antenna");
    input["analysis"]["sampled_networks"] = json!([first, second]);
    let output = run(input).unwrap();
    for (row, z) in
        responses(&output)
            .iter()
            .zip([Z::new(35., 20.), Z::new(60., -10.), Z::new(80., 15.)])
    {
        close(s(row, 0, 0), (z / 2. - 50.) / (z / 2. + 50.));
    }
}

#[test]
fn refuses_missing_frequency_active_singular_and_invalid_bindings() {
    let mut cases = Vec::new();
    let mut v = request();
    v["analysis"]["frequencies_hz"][0] = json!(1.1e9);
    cases.push(v);
    let mut v = request();
    v["analysis"]["sampled_networks"][0]["samples"][0]["s"][0] = json!({"re":1.01,"im":0.});
    cases.push(v);
    let mut v = request();
    v["analysis"]["sampled_networks"][0]["samples"][0]["s"][0] = json!({"re":-1.,"im":0.});
    cases.push(v);
    let mut v = request();
    v["analysis"]["sampled_networks"][0]["terminals"][0]["negative"] = json!(0);
    cases.push(v);
    let mut v = request();
    v["analysis"]["sampled_networks"][0]["source"]["native_run_id"] = json!("");
    cases.push(v);
    let mut v = request();
    v["analysis"]["sampled_networks"][0]["wave_convention"] = json!("-jwt");
    cases.push(v);
    let mut v = request();
    v["network"]["elements"] = json!([{"kind":"voltage_source","positive":0,"negative":null}]);
    v["state_scales"] = json!([1., 1.]);
    v["equation_scales"] = json!([1., 1.]);
    cases.push(v);
    let mut v = request();
    v["require_operating_limits"] = json!(true);
    cases.push(v);
    for case in cases {
        assert!(run(case).is_err());
    }
}

#[test]
fn rejects_negative_admittance_collective_gain_and_nonlinear_core() {
    let mut negative = request();
    negative["analysis"]["sampled_networks"][0]["samples"][0]["s"][0] =
        json!({"re":1.0000000005,"im":0.});
    let error = run(negative).unwrap_err().to_string();
    assert!(error.contains("negative sampled network loss"), "{error}");
    let mut nonlinear = request();
    nonlinear["network"]["elements"] = json!([{"kind":"cubic_resistor","positive":0,"negative":null,"linear_s":0.01,"cubic_a_v3":1.}]);
    assert!(run(nonlinear).unwrap_err().to_string().contains("RLC core"));
    let mut duplicate = request();
    let first = duplicate["analysis"]["sampled_networks"][0].clone();
    duplicate["analysis"]["sampled_networks"] = json!([first.clone(), first]);
    assert!(run(duplicate).is_err());
    let mut bad_matrix = request();
    bad_matrix["network"]["node_count"] = json!(2);
    bad_matrix["state_scales"] = json!([1., 1.]);
    bad_matrix["equation_scales"] = json!([0.001, 0.001]);
    let block = &mut bad_matrix["analysis"]["sampled_networks"][0];
    block["port_names"] = json!(["one", "two"]);
    block["terminals"] = json!([{"positive":0,"negative":null},{"positive":1,"negative":null}]);
    block["reference_ohms"] = json!([50., 50.]);
    for sample in block["samples"].as_array_mut().unwrap() {
        sample["s"] =
            json!([{"re":0.8,"im":0.},{"re":0.8,"im":0.},{"re":0.8,"im":0.},{"re":0.8,"im":0.}]);
    }
    assert!(
        run(bad_matrix)
            .unwrap_err()
            .to_string()
            .contains("active sampled S-parameter block")
    );
}

#[test]
fn refuses_nonfinite_at_typed_boundary_and_preserves_legacy_scattering() {
    let mut typed: Request = serde_json::from_value(request()).unwrap();
    if let metaclaw_circuit::job::Analysis::SampledScattering {
        sampled_networks, ..
    } = &mut typed.analysis
    {
        sampled_networks[0].samples[0].s[0].re = f64::NAN;
    }
    assert!(execute(typed).is_err());
    let legacy = json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":100.}]},"state_scales":[1.],"equation_scales":[0.001],"em":null,"analysis":{"kind":"scattering","ports":[{"id":"p","positive":0,"negative":null,"reference_ohms":50.}],"dc_source":[0.],"initial":[0.],"frequencies_hz":[1e9]}});
    let output = run(legacy).unwrap();
    close(s(&responses(&output)[0], 0, 0), Z::new(1. / 3., 0.));
    assert_eq!(output["result"]["analysis"], "scattering");
}

#[test]
fn worker_advertises_and_executes_new_json_contract() {
    use std::{fs, process::Command};
    let binary = env!("CARGO_BIN_EXE_metaclaw-circuit");
    let capabilities = Command::new(binary).arg("--capabilities").output().unwrap();
    assert!(capabilities.status.success());
    let c: Value = serde_json::from_slice(&capabilities.stdout).unwrap();
    assert_eq!(c["features"]["sampled_scattering_v1"], true);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/em-rfic-pipeline")
        .join(format!("worker-test-{stamp}"));
    fs::create_dir_all(&root).unwrap();
    let input = root.join("request.json");
    fs::write(&input, serde_json::to_vec(&request()).unwrap()).unwrap();
    let output = root.join("output");
    let execution = Command::new(binary)
        .arg(&input)
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        execution.status.success(),
        "{}",
        String::from_utf8_lossy(&execution.stderr)
    );
    let v: Value = serde_json::from_slice(&fs::read(output.join("result.json")).unwrap()).unwrap();
    assert_eq!(v["result"]["analysis"], "sampled_scattering");
    fs::remove_dir_all(root).unwrap();
}
