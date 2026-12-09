use metaclaw_circuit::{
    Error,
    job::{self, Request},
};
use serde_json::{Value, json};

fn rc(kind: &str) -> Value {
    let mut analysis = json!({"kind":kind,"source":[0.001],"initial":[0.]});
    if kind == "ac" {
        analysis = json!({"kind":"ac","dc_source":[0.001],"initial":[0.],"frequencies_hz":[1000.],"excitation":[{"re":0.0001,"im":0.}]});
    }
    if kind == "hb_accelerated" {
        analysis = json!({"kind":kind,"lattice":{"fundamentals_hz":[1000.],"orders":[3],"oversample":4},"source":[{"equation":0,"mode":[0],"re":0.001,"im":0.},{"equation":0,"mode":[1],"re":0.00005,"im":0.}]});
    }
    json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":1000.},{"kind":"capacitor","positive":0,"negative":null,"farads":1e-6}]},"state_scales":[0.2],"equation_scales":[0.001],"em":null,"analysis":analysis})
}
fn execute(value: Value) -> metaclaw_circuit::Result<Value> {
    job::execute(serde_json::from_value(value).unwrap())
}
fn math(mut v: Value) -> Value {
    fn visit(v: &mut Value) {
        match v {
            Value::Object(o) => {
                o.retain(|k, _| !k.ends_with("_wall_s") && !k.ends_with("_seconds"));
                for x in o.values_mut() {
                    visit(x);
                }
            }
            Value::Array(a) => {
                for x in a {
                    visit(x);
                }
            }
            _ => {}
        }
    }
    visit(&mut v);
    v
}
#[test]
fn legacy_optional_serde_and_actual_results_are_unchanged() {
    for kind in ["dc", "ac", "hb_accelerated"] {
        let raw = rc(kind);
        let a: Request = serde_json::from_value(raw.clone()).unwrap();
        let encoded = serde_json::to_value(&a).unwrap();
        assert!(encoded.get("require_operating_limits").is_none());
        assert!(encoded["analysis"].get("initial_physical_state").is_none());
        assert!(encoded["analysis"].get("maximum_states").is_none());
        let mut explicit = raw.clone();
        explicit["require_operating_limits"] = json!(false);
        if kind == "hb_accelerated" {
            explicit["analysis"]["initial_physical_state"] = Value::Null;
        }
        let b: Request = serde_json::from_value(explicit).unwrap();
        assert_eq!(serde_json::to_value(b).unwrap(), encoded);
        let result = execute(raw).unwrap();
        assert_eq!(math(result.clone()), math(job::execute(a).unwrap()));
        assert!(result["result"].get("operating_limits").is_none());
        assert!(result["result"].get("initialization").is_none());
    }
}
#[test]
fn physical_hb_seed_is_consumed_by_real_dc_then_fourier_dc() {
    let mut raw = rc("hb_accelerated");
    raw["analysis"]["initial_physical_state"] = json!([5.]);
    let result = execute(raw.clone()).unwrap();
    let data = &result["result"];
    assert_eq!(
        data["initialization"]["schema"],
        "metaclaw.hb-dc-initialization/1"
    );
    assert_eq!(
        data["initialization"]["initial_physical_state_consumed"],
        true
    );
    assert!(data["initialization"]["dc_iterations"].as_u64().unwrap() > 0);
    let coefficients = data["physical_state_spectrum"]["coefficients"]
        .as_array()
        .unwrap();
    assert!((coefficients[3]["re"].as_f64().unwrap() - 1.).abs() < 1e-12);
    let expected = num_complex::Complex64::new(0.00005, 0.)
        / num_complex::Complex64::new(0.001, std::f64::consts::TAU * 1000. * 1e-6);
    let actual = num_complex::Complex64::new(
        coefficients[4]["re"].as_f64().unwrap(),
        coefficients[4]["im"].as_f64().unwrap(),
    );
    assert!((actual - expected).norm() <= 1e-12 + 1e-9 * expected.norm());
    raw["analysis"]["initial_physical_state"] = json!([]);
    assert!(matches!(execute(raw), Err(Error::Dimension)));
    let mut request: Request = serde_json::from_value(rc("hb_accelerated")).unwrap();
    let job::Analysis::HbAccelerated {
        initial_physical_state,
        ..
    } = &mut request.analysis
    else {
        unreachable!()
    };
    *initial_physical_state = Some(vec![f64::NAN]);
    assert!(matches!(job::execute(request), Err(Error::NonFinite)));
}
#[test]
fn passive_guard_is_explicitly_not_applicable() {
    for kind in ["dc", "ac", "hb_accelerated"] {
        let mut raw = rc(kind);
        raw["require_operating_limits"] = json!(true);
        let result = execute(raw).unwrap();
        let evidence = &result["result"]["operating_limits"];
        assert_eq!(evidence["status"], "not_applicable_ideal_elements");
        assert_eq!(evidence["checked_samples"], 0);
        assert_eq!(evidence["declared_semiconductor_count"], 0);
        assert_eq!(evidence["physical_qualified"], false);
    }
}
#[test]
fn elementary_diode_reports_actual_bias_not_initial_voltage() {
    let raw = json!({"schema":"metaclaw.circuit-request/1","require_operating_limits":true,"network":{"node_count":1,"elements":[{"kind":"voltage_source","positive":0,"negative":null},{"kind":"diode","positive":0,"negative":null,"saturation_a":1e-12,"ideality":1.,"temperature_k":300.15,"junction_farads":0.,"transit_s":0.,"admitted_voltage_v":[-1.,0.6]}]},"state_scales":[1.,0.001],"equation_scales":[0.001,1.],"em":null,"analysis":{"kind":"dc","source":[0.,0.5],"initial":[0.1,0.]}});
    let result = execute(raw).unwrap();
    let e = &result["result"]["operating_limits"];
    assert_eq!(e["scope"], "dc_operating_point");
    assert_eq!(e["declared_semiconductor_count"], 1);
    assert_eq!(e["checked_samples"], 1);
    assert!(
        (e["evidence"]["state_limits"][0]["observations"]["junction_voltage_v"]
            .as_f64()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-12
    );
}
#[test]
fn elementary_bjt_reuses_declared_builtin_contract() {
    let raw = json!({"schema":"metaclaw.circuit-request/1","require_operating_limits":true,"network":{"node_count":2,"elements":[{"kind":"voltage_source","positive":0,"negative":null},{"kind":"voltage_source","positive":1,"negative":null},{"kind":"bjt","terminals":[0,1,null],"parameters":metaclaw_circuit::devices::bjt::BjtParameters::default(),"temperature_k":300.15}]},"state_scales":vec![1.;4],"equation_scales":vec![1.;4],"em":null,"analysis":{"kind":"dc","source":[0.,0.,1.2,0.6],"initial":[1.2,0.6,0.,0.]}});
    let result = execute(raw).unwrap();
    let e = &result["result"]["operating_limits"];
    assert_eq!(e["declared_semiconductor_count"], 1);
    assert_eq!(e["status"], "sampled_model_limits_passed");
    assert_eq!(
        e["evidence"]["state_limits"][0]["device_id"],
        "element:2:elementary-bjt"
    );
}
#[test]
fn guarded_ihp_actual_out_of_card_zero_bias_refuses() {
    use metaclaw_circuit::{
        DaeModel,
        devices::vbic::IhpRecipe,
        network::{Element, Network},
    };
    let parameters = IhpRecipe::default().resolve().unwrap();
    let network = Network {
        node_count: 4,
        elements: vec![Element::Vbic {
            terminals: [Some(0), Some(1), Some(2), Some(3)],
            parameters: Box::new(parameters),
            ambient_temperature_k: 300.15,
        }],
    };
    let n = network.dimension();
    let request = json!({"schema":"metaclaw.circuit-request/1","network":network,"state_scales":vec![1.;n],"equation_scales":vec![1.;n],"em":null,"analysis":{"kind":"dc","source":vec![0.;n],"initial":vec![0.;n]}});
    assert!(execute(request.clone()).is_ok());
    let mut guarded = request;
    guarded["require_operating_limits"] = json!(true);
    assert!(matches!(
        execute(guarded),
        Err(Error::AnalysisFailure { .. })
    ));
}
#[test]
fn missing_standard_region_refuses_and_new_direct_hb_guard_is_admitted() {
    use metaclaw_circuit::{
        DaeModel,
        devices::vbic::{StandardVbicParameters, ThermalProfile},
        network::{Element, Network},
    };
    let network = Network {
        node_count: 4,
        elements: vec![Element::StandardVbic {
            terminals: [Some(0), Some(1), Some(2), Some(3)],
            parameters: Box::new(StandardVbicParameters::bfq790_2015(
                ThermalProfile::Isothermal,
            )),
            ambient_temperature_k: 298.15,
        }],
    };
    let n = network.dimension();
    let raw = json!({"schema":"metaclaw.circuit-request/1","require_operating_limits":true,"network":network,"state_scales":vec![1.;n],"equation_scales":vec![1.;n],"em":null,"analysis":{"kind":"dc","source":vec![0.;n],"initial":vec![0.;n]}});
    assert!(matches!(execute(raw), Err(Error::Unsupported(_))));
    let mut raw = rc("hb_accelerated");
    raw["analysis"]["kind"] = json!("hb");
    raw["require_operating_limits"] = json!(true);
    let result = execute(raw).unwrap();
    let evidence = &result["result"]["operating_limits"];
    assert_eq!(evidence["all_passed"], true);
    assert_eq!(evidence["status"], "not_applicable_ideal_elements");
    assert_eq!(evidence["checked_samples"], 0);
    assert_eq!(
        evidence["evidence"]["members"][0]["evidence"]["samples"],
        28
    );
}
fn large_linear(kind: &str) -> Value {
    let mut elements = (0..64)
        .map(|i| json!({"kind":"resistor","positive":i,"negative":null,"ohms":1000.}))
        .collect::<Vec<_>>();
    elements.extend((0..96).map(|i|json!({"kind":"inductor","positive":i%64,"negative":null,"henries":1e-9,"series_ohms":10.})));
    let mut dc = vec![0.; 160];
    dc[0] = 0.001;
    let mut analysis = json!({"kind":"dc","source":dc,"initial":vec![0.;160]});
    if kind == "ac" {
        let mut e = vec![json!({"re":0.,"im":0.}); 160];
        e[0] = json!({"re":0.001,"im":0.});
        analysis = json!({"kind":"ac","dc_source":dc,"initial":vec![0.;160],"frequencies_hz":[1e6],"excitation":e});
    }
    json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":64,"elements":elements},"state_scales":vec![1.;160],"equation_scales":vec![1.;160],"em":null,"analysis":analysis})
}
#[test]
fn explicit160_state_dc_ac_and_legacy_refusal() {
    for kind in ["dc", "ac"] {
        let mut raw = large_linear(kind);
        assert!(matches!(execute(raw.clone()), Err(Error::Unsupported(_))));
        raw["analysis"]["maximum_states"] = json!(256);
        let result = execute(raw.clone()).unwrap();
        if kind == "dc" {
            assert!(
                (result["result"]["physical_state"][0].as_f64().unwrap() - 0.001 / 0.201).abs()
                    < 1e-12
            );
        } else {
            let r = &result["result"]["responses"][0]["physical_state"][0];
            let actual =
                num_complex::Complex64::new(r["re"].as_f64().unwrap(), r["im"].as_f64().unwrap());
            let y = num_complex::Complex64::new(0.001, 0.)
                + num_complex::Complex64::new(2., 0.)
                    / num_complex::Complex64::new(10., std::f64::consts::TAU * 1e6 * 1e-9);
            assert!((actual - num_complex::Complex64::new(0.001, 0.) / y).norm() < 1e-12);
        }
        raw["analysis"]["maximum_states"] = json!(257);
        assert!(matches!(execute(raw), Err(Error::InvalidInput(_))));
    }
}
#[test]
fn actual_typed_scattering_job_is_bound_to_declared_port() {
    let mut raw = rc("dc");
    raw["network"]["elements"] =
        json!([{"kind":"resistor","positive":0,"negative":null,"ohms":50.}]);
    raw["require_operating_limits"] = json!(true);
    raw["analysis"] = json!({"kind":"scattering","ports":[{"id":"P1","positive":0,"negative":null,"reference_ohms":50.}],"dc_source":[0.],"initial":[0.],"frequencies_hz":[1e6]});
    let result = execute(raw).unwrap();
    assert_eq!(result["result"]["analysis"], "scattering");
    assert!(
        result["result"]["scattering"]["responses"][0]["s"][0][0]["re"]
            .as_f64()
            .unwrap()
            .abs()
            < 1e-12
    );
    assert_eq!(
        result["result"]["operating_limits"]["scope"],
        "scattering_dc_operating_point"
    );
}
fn em_job(kind: &str) -> Value {
    let mut raw = json!({"schema":"metaclaw.circuit-request/1","require_operating_limits":true,
        "network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":1.}]},
        "state_scales":[1.,1.],"equation_scales":[1.,1.],
        "em":{"realization":{"ports":1,"states":1,"a":[-1.],"b":[1.],"c":[1.],"d":[0.],"e":[0.],"storage":[1.],"state_units":["sqrt(J)"],"minimum_hz":0.,"maximum_hz":10.,"dc_valid":true},
            "terminals":[{"positive":0,"negative":null}],"binding":{"geometry_id":"analytic-positive-RL","extraction_id":"independent-closed-form","circuit_id":"one-ohm-loaded-RL","port_names":["P1"],"reference_planes":["node0-ground"],"reference_ohms":[1.],"wave_convention":"power-rms:+jwt"}},
        "analysis":{"kind":"dc","source":[1.,0.],"initial":[0.,0.]}});
    match kind {
        "ac" => {
            raw["analysis"] = json!({"kind":"ac","dc_source":[1.,0.],"initial":[0.,0.],"frequencies_hz":[1.],"excitation":[{"re":1.,"im":0.},{"re":0.,"im":0.}]})
        }
        "scattering" => {
            raw["analysis"] = json!({"kind":"scattering","dc_source":[1.,0.],"initial":[0.,0.],"frequencies_hz":[1.],"ports":[{"id":"P1","positive":0,"negative":null,"reference_ohms":1.}]})
        }
        "hb_accelerated" => {
            raw["analysis"] = json!({"kind":"hb_accelerated","lattice":{"fundamentals_hz":[1.],"orders":[3],"oversample":4},"source":[{"equation":0,"mode":[0],"re":1.,"im":0.},{"equation":0,"mode":[1],"re":0.1,"im":0.}],"initial_physical_state":[2.,2.]})
        }
        _ => {}
    }
    raw
}
#[test]
fn dc_ac_scattering_and_seeded_hb_preserve_full_causal_em_states() {
    use num_complex::Complex64 as C;
    let y = C::new(1., 0.) / C::new(1., std::f64::consts::TAU);
    for kind in ["dc", "ac", "scattering", "hb_accelerated"] {
        let output = execute(em_job(kind)).unwrap();
        let r = &output["result"];
        assert_eq!(
            r["operating_limits"]["status"],
            "not_applicable_ideal_elements"
        );
        if kind == "dc" {
            for x in r["physical_state"].as_array().unwrap() {
                assert!((x.as_f64().unwrap() - 0.5).abs() < 1e-12);
            }
        } else {
            let (wire, expected) = if kind == "ac" {
                (
                    &r["responses"][0]["physical_state"][0],
                    C::new(1., 0.) / (C::new(1., 0.) + y),
                )
            } else if kind == "scattering" {
                (
                    &r["scattering"]["responses"][0]["s"][0][0],
                    -y / (C::new(2., 0.) + y),
                )
            } else {
                assert_eq!(r["physical_state_spectrum"]["dimension"], 2);
                (
                    &r["physical_state_spectrum"]["coefficients"][4],
                    C::new(0.1, 0.) / (C::new(1., 0.) + y),
                )
            };
            let actual = C::new(wire["re"].as_f64().unwrap(), wire["im"].as_f64().unwrap());
            assert!((actual - expected).norm() <= 1e-12 + 1e-9 * expected.norm());
        }
    }
    let mut raw = em_job("dc");
    raw["em"]["realization"]["dc_valid"] = json!(false);
    assert!(matches!(execute(raw), Err(Error::Unsupported(_))));
    let mut raw = em_job("ac");
    raw["analysis"]["frequencies_hz"] = json!([11.]);
    assert!(matches!(execute(raw), Err(Error::Unsupported(_))));
}
