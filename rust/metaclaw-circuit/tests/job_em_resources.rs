use metaclaw_circuit::{Error, coupling::*, job};
use num_complex::Complex64 as C;
use serde_json::{Value, json};

fn request(states: usize, explicit: bool) -> Value {
    let mut a = vec![0.; states * states];
    let mut storage = a.clone();
    for i in 0..states {
        a[i * states + i] = -1.;
        storage[i * states + i] = 1.;
    }
    // Independent identical positive RL branches: their summed terminal Y is
    // 1/(1+jw), independent of the declared internal-state count.
    let gain = 1. / (states as f64).sqrt();
    let block = PassiveStateSpace {
        ports: 1,
        states,
        a,
        b: vec![gain; states],
        c: vec![gain; states],
        d: vec![0.],
        e: vec![0.],
        storage,
        state_units: vec!["sqrt(J)".into(); states],
        minimum_hz: 0.,
        maximum_hz: 2.,
        dc_valid: true,
    };
    let binding = Binding {
        geometry_id: "independent-parallel-RL-bank".into(),
        extraction_id: "analytic-positive-RL-branches".into(),
        circuit_id: "one-ohm-loaded-RL-bank".into(),
        port_names: vec!["P".into()],
        reference_planes: vec!["resistor-node-to-ground".into()],
        reference_ohms: vec![50.],
        wave_convention: "power-rms:+jwt".into(),
    };
    let mut dc = vec![0.; states + 1];
    dc[0] = 1.;
    let mut excitation = vec![json!({"re":0.,"im":0.}); states + 1];
    excitation[0] = json!({"re":1.,"im":0.});
    let mut value = json!({
        "schema":"metaclaw.circuit-request/1",
        "network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":1.}]},
        "state_scales":vec![1.;states+1],"equation_scales":vec![1.;states+1],
        "em":{"realization":block,"terminals":[{"positive":0,"negative":null}],"binding":binding},
        "analysis":{"kind":"ac","dc_source":dc,"initial":vec![0.;states+1],"frequencies_hz":[1.],"excitation":excitation}
    });
    if explicit {
        value["em"]["resources"] =
            json!({"maximum_passive_states":256,"maximum_noise_channels":256});
    }
    value
}

#[test]
fn typed_explicit_capacity_preserves_full_rl_response_and_legacy_shape() {
    let legacy: job::Request = serde_json::from_value(request(1, false)).unwrap();
    assert!(
        serde_json::to_value(&legacy).unwrap()["em"]
            .get("resources")
            .is_none()
    );
    let old = job::execute(legacy).unwrap();
    assert_eq!(old["status"], "numerical_converged");
    let legacy_linear: job::Request = serde_json::from_value(request(128, false)).unwrap();
    assert!(matches!(job::execute(legacy_linear), Err(Error::Dimension)));

    let without: job::Request = serde_json::from_value(request(129, false)).unwrap();
    assert!(matches!(job::execute(without), Err(Error::Budget)));
    let large: job::Request = serde_json::from_value(request(129, true)).unwrap();
    let roundtrip = serde_json::to_value(&large).unwrap();
    assert_eq!(roundtrip["em"]["resources"]["maximum_passive_states"], 256);
    let output = job::execute(large).unwrap();
    let result = &output["result"];
    let dc = result["physical_operating_point"].as_array().unwrap();
    let ac = result["responses"][0]["physical_state"].as_array().unwrap();
    assert_eq!(dc.len(), 130);
    assert_eq!(ac.len(), 130);
    assert!((dc[0].as_f64().unwrap() - 0.5).abs() < 1e-12);
    let expected = C::new(1., std::f64::consts::TAU) / C::new(2., std::f64::consts::TAU);
    let actual = C::new(ac[0]["re"].as_f64().unwrap(), ac[0]["im"].as_f64().unwrap());
    assert!((actual - expected).norm() < 1e-12);
    for i in 1..130 {
        assert!((dc[i].as_f64().unwrap() - 0.5 / 129_f64.sqrt()).abs() < 1e-12);
        let actual = C::new(ac[i]["re"].as_f64().unwrap(), ac[i]["im"].as_f64().unwrap());
        assert!(
            (actual - expected / C::new(1., std::f64::consts::TAU) / 129_f64.sqrt()).norm() < 1e-12
        );
    }
    let mut sparse = roundtrip;
    sparse["analysis"]["backend"] = json!("sparse");
    let output = job::execute(serde_json::from_value(sparse).unwrap()).unwrap();
    let states = output["result"]["responses"][0]["physical_state"]
        .as_array()
        .unwrap();
    assert_eq!(states.len(), 130);
    let actual = C::new(
        states[0]["re"].as_f64().unwrap(),
        states[0]["im"].as_f64().unwrap(),
    );
    assert!((actual - expected).norm() < 1e-12);
}

#[test]
fn typed_capacity_refuses_invalid_bounds_unknown_fields_and_uncovered_frequency() {
    for (key, invalid) in [
        ("maximum_passive_states", 257),
        ("maximum_noise_channels", 0),
    ] {
        let mut value = request(1, true);
        value["em"]["resources"][key] = json!(invalid);
        assert!(job::execute(serde_json::from_value(value).unwrap()).is_err());
    }
    let mut value = request(1, true);
    value["em"]["resources"]["ignore_this"] = json!(true);
    assert!(serde_json::from_value::<job::Request>(value).is_err());
    let mut value = request(129, true);
    value["analysis"]["frequencies_hz"] = json!([3.]);
    assert!(matches!(
        job::execute(serde_json::from_value(value).unwrap()),
        Err(Error::Unsupported(_))
    ));
}
