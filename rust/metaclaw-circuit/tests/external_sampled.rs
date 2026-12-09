//! Mathematical fixtures for file-sample composition; not native EM evidence.
use metaclaw_circuit::job::{Request, execute};
use num_complex::Complex64 as Z;
use serde_json::{Value, json};

fn request() -> Value {
    let samples: Vec<_> = [1e9,2e9,3e9].into_iter().map(|f| json!({"frequency_hz":f,"s":[{"re":0.,"im":0.},{"re":0.5,"im":0.},{"re":0.5,"im":0.},{"re":0.,"im":0.}]})).collect();
    json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":2,"elements":[]},"state_scales":[1.,1.],"equation_scales":[0.001,0.001],"em":null,
      "analysis":{"kind":"sampled_scattering","ports":[{"id":"P1","positive":0,"negative":null,"reference_ohms":50.},{"id":"P2","positive":1,"negative":null,"reference_ohms":50.}],"frequencies_hz":[1e9,2e9,3e9],
      "sampled_networks":[{"id":"file_fixture","source":{"kind":"touchstone_file","source_name":"mathematical-attenuator.s2p","source_format":"1.0","port_count":2,"frequency_samples":3,"wave_convention_declaration":"user-declared:power-rms:+jwt","limitations":["Mathematical fixture; source provenance and physical accuracy are unverified"]},"port_names":["P1","P2"],"terminals":[{"positive":0,"negative":null},{"positive":1,"negative":null}],"reference_ohms":[50.,50.],"wave_convention":"power-rms:+jwt","samples":samples}]}})
}
fn run(input: Value) -> metaclaw_circuit::Result<Value> { execute(serde_json::from_value::<Request>(input).unwrap()) }
fn check(value: &Value, expected: [[f64;2];2]) {
    for row in value["result"]["scattering"]["responses"].as_array().unwrap() {
        for (i, line) in expected.iter().enumerate() { for (j, target) in line.iter().enumerate() {
            let x = &row["s"][i][j];
            assert!((Z::new(x["re"].as_f64().unwrap(), x["im"].as_f64().unwrap()) - target).norm() <= 1e-10);
        }}
        for (actual, limit) in row["normalized_mna_residuals"].as_array().unwrap().iter().zip(row["normalized_mna_residual_limits"].as_array().unwrap()) { assert!(actual.as_f64().unwrap() <= limit.as_f64().unwrap()); }
    }
}
#[test]
fn original_file_samples_and_source_identity_are_preserved() {
    let input = request(); let output = run(input.clone()).unwrap();
    check(&output, [[0.,0.5],[0.5,0.]]);
    assert_eq!(output["result"]["sampled_networks"], input["analysis"]["sampled_networks"]);
    assert!(output["result"]["sampled_networks"][0]["source"].get("native_run_id").is_none());
    assert_eq!(output["physical_qualified"], false);
}
#[test]
fn series_matching_agrees_with_frozen_independent_abcd_cascade() {
    let mut input = request();
    input["network"] = json!({"node_count":3,"elements":[{"kind":"resistor","positive":0,"negative":2,"ohms":10.}]});
    input["state_scales"] = json!([1.,1.,1.]); input["equation_scales"] = json!([0.001,0.001,0.001]);
    input["analysis"]["sampled_networks"][0]["terminals"][0]["positive"] = json!(2);
    check(&run(input).unwrap(), [[1./11.,5./11.],[5./11.,1./44.]]);
}
#[test]
fn full_matrix_activity_and_wrong_external_metadata_are_refused() {
    let mut active = request();
    for row in active["analysis"]["sampled_networks"][0]["samples"].as_array_mut().unwrap() { row["s"] = json!([{"re":0.8,"im":0.},{"re":0.8,"im":0.},{"re":0.8,"im":0.},{"re":0.8,"im":0.}]); }
    assert!(run(active).is_err());
    for (field, bad) in [("source_format",json!("unknown")),("port_count",json!(1)),("frequency_samples",json!(2)),("wave_convention_declaration",json!("guessed"))] {
        let mut input = request(); input["analysis"]["sampled_networks"][0]["source"][field] = bad;
        assert!(run(input).is_err(), "accepted invalid {field}");
    }
    let mut forged = request(); forged["analysis"]["sampled_networks"][0]["source"]["job_id"] = json!("forged_em_job");
    assert!(serde_json::from_value::<Request>(forged).is_err());
}

#[test]
fn bounded_near_through_and_refused_ill_conditioned_file() {
    for transmission in [0.99999, 0.9999999, 1.] {
        let mut input = request();
        for row in input["analysis"]["sampled_networks"][0]["samples"].as_array_mut().unwrap() {
            row["s"][1]["re"] = json!(transmission);
            row["s"][2]["re"] = json!(transmission);
        }
        let output = run(input);
        if transmission == 0.99999 {
            let output = output.unwrap();
            check(&output, [[0., transmission], [transmission, 0.]]);
            assert_eq!(output["result"]["sample_admission"]["external_maximum_i_plus_s_condition"], 1e6);
        } else {
            assert!(output.is_err(), "ill-conditioned source was not refused");
        }
    }
}

#[test]
fn one_port_file_reference_and_fractional_frequency_survive_roundtrip() {
    let z = Z::new(35., 20.);
    let source = (z - 75.) / (z + 75.);
    let expected = (z - 50.) / (z + 50.);
    let mut input = request();
    input["network"]["node_count"] = json!(1);
    input["state_scales"] = json!([1.]); input["equation_scales"] = json!([0.001]);
    input["analysis"]["ports"] = json!([{"id":"P1","positive":0,"negative":null,"reference_ohms":50.}]);
    input["analysis"]["frequencies_hz"] = json!([1234567890.123, 2345678901.234, 3456789012.345]);
    let block = &mut input["analysis"]["sampled_networks"][0];
    block["source"]["port_count"] = json!(1); block["source"]["source_name"] = json!("reference75.s1p");
    block["port_names"] = json!(["P1"]); block["terminals"] = json!([{"positive":0,"negative":null}]); block["reference_ohms"] = json!([75.]);
    for (row, frequency) in block["samples"].as_array_mut().unwrap().iter_mut().zip([1234567890.123, 2345678901.234, 3456789012.345]) {
        row["frequency_hz"] = json!(frequency); row["s"] = json!([{"re":source.re,"im":source.im}]);
    }
    let serialized = serde_json::to_string(&input).unwrap();
    let output = execute(serde_json::from_str::<Request>(&serialized).unwrap()).unwrap();
    for (row, frequency) in output["result"]["scattering"]["responses"].as_array().unwrap().iter().zip([1234567890.123,2345678901.234,3456789012.345]) {
        assert_eq!(row["frequency_hz"].as_f64().unwrap(), frequency);
        let value = &row["s"][0][0];
        assert!((Z::new(value["re"].as_f64().unwrap(), value["im"].as_f64().unwrap()) - expected).norm() <= 1e-10);
    }
}
