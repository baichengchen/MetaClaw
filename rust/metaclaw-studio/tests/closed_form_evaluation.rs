//! Rust closed-form numerical evaluators against the advertised schema, the
//! original Python test expectations and, when generated, the original oracle:
//!   node scripts/run-python311.js rust/metaclaw-studio/tests/closed-form-evaluation-original.py NEW_OUTPUT_DIR
//!   METACLAW_CLOSED_FORM_EVALUATION_ORACLE=NEW_OUTPUT_DIR/ORACLE.json cargo test -p metaclaw-studio --test closed_form_evaluation -- --ignored
use metaclaw_studio::closed_form::{self as cf, evaluation as ev};
use serde_json::{Value, json};

#[derive(Clone, Copy)]
struct Rule {
    /// Python int/float distinction (normalized inputs, schema bounds).
    number_kind: bool,
    ulps: f64,
}
/// The YAML projection stores integral floats as integers.
const PUBLISHED: Rule = Rule { number_kind: false, ulps: 0.0 };
const EXACT: Rule = Rule { number_kind: true, ulps: 0.0 };
/// Platform libm `hypot`/`log1p`/`pow` may differ from CPython by about one ulp,
/// which a few dependent operations can amplify. Cutoff-adjacent oracle cases
/// use exact-hypot inputs, so this tolerance never decides a branch.
const NUMERIC: Rule = Rule { number_kind: true, ulps: 16.0 };

fn same(got: &Value, want: &Value, path: &str, rule: Rule) {
    match (got, want) {
        (Value::Number(g), Value::Number(w)) => {
            if rule.number_kind {
                assert_eq!(g.is_f64(), w.is_f64(), "{path}: integer/float kind");
            }
            let (g, w) = (g.as_f64().unwrap(), w.as_f64().unwrap());
            // Normalized residuals are rounding noise near zero; use their unit scale.
            let scale = if path.ends_with("_residual") { 1.0 } else { g.abs().max(w.abs()) };
            assert!(g == w || (g - w).abs() <= rule.ulps * f64::EPSILON * scale, "{path}: Rust {g:e}, original {w:e}");
        }
        (Value::Object(g), Value::Object(w)) => {
            assert_eq!(g.keys().collect::<Vec<_>>(), w.keys().collect::<Vec<_>>(), "{path}");
            for (key, value) in g {
                same(value, &w[key], &format!("{path}.{key}"), rule);
            }
        }
        (Value::Array(g), Value::Array(w)) => {
            assert_eq!(g.len(), w.len(), "{path}");
            for (index, (a, b)) in g.iter().zip(w).enumerate() {
                same(a, b, &format!("{path}[{index}]"), rule);
            }
        }
        _ => assert_eq!(got, want, "{path}"),
    }
}

fn run(evaluator: &str, inputs: Value) -> Result<Value, String> {
    ev::evaluate(&json!({"evaluator": evaluator, "inputs": inputs}))
}
fn output(evaluator: &str, inputs: Value) -> Value {
    run(evaluator, inputs).unwrap()["outputs"].clone()
}
fn near(got: &Value, want: f64, relative: f64) {
    let got = got.as_f64().unwrap();
    assert!((got - want).abs() <= relative * want.abs(), "{got:e} vs {want:e}");
}

#[test]
fn published_schema_matches_and_examples_execute() {
    let published = cf::evaluators().unwrap();
    let published = published["evaluators"].as_array().unwrap();
    let listed = ev::list_evaluators();
    let listed = listed.as_array().unwrap();
    assert_eq!(listed.len(), 7);
    assert_eq!(listed.len(), published.len());
    for (item, advertised) in listed.iter().zip(published) {
        let id = item["id"].as_str().unwrap();
        let detail = ev::describe(id).unwrap();
        same(&detail, advertised, id, PUBLISHED);
        assert_eq!(item["name"], detail["name"]);
        let request = detail["example_request"].clone();
        let result = ev::evaluate(&request).unwrap();
        assert_eq!(request, detail["example_request"], "caller data is unchanged");
        assert_eq!(result["schema"], ev::SCHEMA);
        assert_eq!(result["evaluator"], id);
        assert_eq!(result["assumptions"], detail["assumptions"]);
        let required = detail["input_schema"]["required"].as_array().unwrap();
        let properties = detail["input_schema"]["properties"].as_object().unwrap();
        assert_eq!(result["inputs"].as_object().unwrap().len(), properties.len(), "{id}: defaults are echoed");
        for name in required {
            assert!(result["inputs"].get(name.as_str().unwrap()).is_some(), "{id}: {name}");
        }
    }
    assert_eq!(ev::describe("unknown").unwrap_err(), "Unknown evaluator; call list_evaluators() for the closed supported set");
}

#[test]
fn formulas_meet_the_original_physical_expectations() {
    near(&output("coulomb_point", json!({"charge_c": 1e-9, "distance_m": 0.1}))["potential_v"], 89.87551786, 1e-8);
    let gauss = run("coulomb_point", json!({"charge_c": -3e-9, "distance_m": 0.2, "epsilon_r": 4})).unwrap();
    near(&gauss["checks"]["enclosed_charge_from_gauss_c"], -3e-9, 1e-14);
    assert_eq!(output("coulomb_point", json!({"charge_c": 0, "distance_m": 0.2}))["field_radial_v_m"], 0.0);

    let fresnel = output("fresnel_normal", json!({"eta1_ohm": ev::ETA0, "eta2_ohm": ev::ETA0 / 1.5}));
    near(&fresnel["power_reflectance"], 0.04, 1e-12);
    near(&fresnel["power_transmittance"], 0.96, 1e-12);
    let matched = output("fresnel_normal", json!({"eta1_ohm": 100, "eta2_ohm": 100}));
    assert_eq!((matched["electric_reflection"].as_f64(), matched["electric_transmission"].as_f64()), (Some(0.0), Some(1.0)));

    let coax = output("coax_tem", json!({"inner_radius_m": 0.001, "outer_radius_m": 0.003, "epsilon_r": 2.1}));
    let product = coax["inductance_h_m"].as_f64().unwrap() * coax["capacitance_f_m"].as_f64().unwrap();
    assert!((product - ev::MU0 * ev::EPS0 * 2.1).abs() <= 1e-12 * product);

    let guide = json!({"width_m": 0.02286, "height_m": 0.01016, "frequency_hz": 1e10, "mode": "TE", "m": 1, "n": 0});
    let result = output("rectangular_waveguide", guide.clone());
    near(&result["cutoff_hz"], 6.557140376202975e9, 1e-12);
    assert_eq!(result["state"], "propagating");
    assert!(result["wave_impedance_ohm"]["real"].as_f64().unwrap() > ev::ETA0);
    let mut at_cutoff = guide.clone();
    at_cutoff["frequency_hz"] = result["cutoff_hz"].clone();
    let cutoff = output("rectangular_waveguide", at_cutoff);
    assert_eq!((cutoff["state"].as_str(), &cutoff["wave_impedance_ohm"], &cutoff["group_velocity_m_s"]), (Some("cutoff"), &Value::Null, &Value::Null));
    for (mode, m, n, sign) in [("TE", 1, 0, 1.0), ("TM", 1, 1, -1.0)] {
        let mut below = guide.clone();
        below["frequency_hz"] = json!(1e9);
        below["mode"] = json!(mode);
        below["m"] = json!(m);
        below["n"] = json!(n);
        let evanescent = run("rectangular_waveguide", below).unwrap();
        let values = &evanescent["outputs"];
        assert_eq!(values["state"], "evanescent");
        assert!(values["attenuation_np_m"].as_f64().unwrap() > 0.0 && values["beta_rad_m"] == 0.0);
        assert!(values["wave_impedance_ohm"]["imag"].as_f64().unwrap() * sign > 0.0);
        assert!(evanescent["checks"]["dispersion_relative_residual"].as_f64().unwrap().abs() < 1e-14);
    }

    let skin = output("skin_depth", json!({"frequency_hz": 1e6, "conductivity_s_m": 5.8e7}));
    near(&skin["skin_depth_m"], 66.085493e-6, 1e-6);
    assert_eq!(skin["surface_impedance_ohm"]["real"], skin["surface_impedance_ohm"]["imag"]);

    let dipole = output("hertzian_dipole", json!({"frequency_hz": 1e8, "current_peak_a": 2, "length_m": 0.01}));
    let resistance = dipole["radiation_resistance_ohm"].as_f64().unwrap();
    near(&dipole["radiated_power_w"], 2.0 * resistance, 1e-15);
    assert_eq!(dipole["directivity"], 1.5);
    assert_eq!(output("hertzian_dipole", json!({"frequency_hz": 1e8, "current_peak_a": 0, "length_m": 0.01}))["radiated_power_w"], 0.0);

    let frequency = ev::C0 * 0.03 / (2.0 * std::f64::consts::PI * 1e-3);
    let sphere = |f: f64, epsilon: f64| output("rayleigh_sphere", json!({"frequency_hz": f, "radius_m": 1e-3, "sphere_epsilon_r": epsilon}));
    let base = sphere(frequency, 2.25)["scattering_cross_section_m2"].as_f64().unwrap();
    near(&sphere(2.0 * frequency, 2.25)["scattering_cross_section_m2"], 16.0 * base, 1e-12);
    assert_eq!(sphere(frequency, 1.0)["scattering_cross_section_m2"], 0.0);
}

#[test]
fn admission_and_refusals_follow_the_original_contract() {
    let q = |distance: Value| run("coulomb_point", json!({"charge_c": 1e-9, "distance_m": distance}));
    for bad in [json!(true), json!(false), json!("1"), Value::Null, json!({}), json!([])] {
        assert_eq!(q(bad).unwrap_err(), "distance_m must be a finite number; booleans and numeric strings reject");
    }
    for bad in [json!(0), json!(1e300), json!(1_000_000_000_001_u64)] {
        assert_eq!(q(bad).unwrap_err(), "distance_m must be finite and within [1e-12, 1e+12] m");
    }
    let integral = run("coulomb_point", json!({"charge_c": 1, "distance_m": 1_000_000_000_000_u64})).unwrap();
    assert!(integral["inputs"]["distance_m"].is_f64() && integral["inputs"]["epsilon_r"] == 1.0);
    let failures = [
        (json!({"evaluator": "coulomb_point"}), "Request must contain exactly evaluator and inputs"),
        (json!([]), "Request must contain exactly evaluator and inputs"),
        (json!({"evaluator": 5, "inputs": {}}), "Unknown evaluator; call list_evaluators() for the closed supported set"),
        (json!({"evaluator": "coulomb_point", "inputs": []}), "inputs must be an object with string keys"),
        (json!({"evaluator": "coulomb_point", "inputs": {"charge_c": 1, "distance_m": 1, "zeta": 1, "expression": "1+1"}}), "Unsupported input fields: expression, zeta"),
        (json!({"evaluator": "coulomb_point", "inputs": {"charge_c": 1}}), "Missing required input: distance_m"),
        (json!({"evaluator": "coulomb_point", "inputs": {"charge_c": -1001, "distance_m": 1}}), "charge_c must be finite and within [-1000, 1000] C"),
        (json!({"evaluator": "coax_tem", "inputs": {"inner_radius_m": 1, "outer_radius_m": 1}}), "outer_radius_m must exceed inner_radius_m"),
        (json!({"evaluator": "coax_tem", "inputs": {"inner_radius_m": 2, "outer_radius_m": 1, "mu_r": 0}}), "mu_r must be finite and within [1e-06, 1e+06] 1"),
        (json!({"evaluator": "skin_depth", "inputs": {"frequency_hz": 1e9, "conductivity_s_m": 1e-3}}), "skin_depth requires sigma/(omega*epsilon) >= 1000 for the admitted MQS reduction"),
        (json!({"evaluator": "skin_depth", "inputs": {"frequency_hz": 0, "conductivity_s_m": 1}}), "frequency_hz must be finite and within [1e-06, 1e+18] Hz"),
        (json!({"evaluator": "hertzian_dipole", "inputs": {"frequency_hz": 1e9, "current_peak_a": 1, "length_m": 1}}), "hertzian_dipole requires k0*length_m <= 0.1 for the prescribed short-current model"),
        (json!({"evaluator": "hertzian_dipole", "inputs": {"frequency_hz": 1e8, "current_peak_a": -1, "length_m": 0.01}}), "current_peak_a must be finite and within [0, 1e+06] A"),
        (json!({"evaluator": "rayleigh_sphere", "inputs": {"frequency_hz": 1e9, "radius_m": 0.003, "sphere_epsilon_r": 100}}), "rayleigh_sphere requires both k0*a <= 0.1 and sqrt(epsilon_r)*k0*a <= 0.1"),
        (json!({"evaluator": "fresnel_normal", "inputs": {"eta1_ohm": 0, "eta2_ohm": 1}}), "eta1_ohm must be finite and within [1e-09, 1e+09] ohm"),
    ];
    for (request, message) in failures {
        assert_eq!(ev::evaluate(&request).unwrap_err(), message, "{request}");
    }
    let guide = json!({"width_m": 0.02286, "height_m": 0.01016, "frequency_hz": 1e10, "mode": "TE", "m": 1, "n": 0});
    for (key, value, message) in [
        ("m", json!(0), "TE requires at least one nonzero index; TM requires m and n both positive"),
        ("mode", json!("TM"), "TE requires at least one nonzero index; TM requires m and n both positive"),
        ("m", json!(1.0), "m must be a finite integer; booleans and numeric strings reject"),
        ("m", json!(10001), "m must be finite and within [0, 10000] 1"),
        ("mode", json!("te"), "mode must be one of TE, TM"),
    ] {
        let mut inputs = guide.clone();
        inputs[key] = value;
        assert_eq!(run("rectangular_waveguide", inputs).unwrap_err(), message, "{key}");
    }
}

#[test]
#[ignore = "requires the original Python oracle"]
fn original_python_oracle_parity() {
    let path = std::env::var("METACLAW_CLOSED_FORM_EVALUATION_ORACLE").expect("original oracle path");
    let oracle: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(oracle["schema"], "metaclaw.closed-form-evaluation-original-oracle/1");
    same(&ev::list_evaluators(), &oracle["list"], "list", EXACT);
    for (id, want) in oracle["describe"].as_object().unwrap() {
        same(&ev::describe(id).unwrap(), want, id, EXACT);
    }
    let cases = oracle["cases"].as_array().unwrap();
    let (mut results, mut refusals) = (std::collections::BTreeMap::new(), std::collections::BTreeMap::new());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let evaluator = case["request"]["evaluator"].as_str().unwrap_or("").to_string();
        match (ev::evaluate(&case["request"]), case.get("error")) {
            (Err(got), Some(want)) => {
                assert_eq!(Some(got.as_str()), want.as_str(), "{name}");
                *refusals.entry(evaluator).or_insert(0) += 1;
            }
            (Ok(got), None) => {
                same(&got, &case["result"], name, NUMERIC);
                *results.entry(evaluator).or_insert(0) += 1;
            }
            (got, want) => panic!("{name}: Rust {got:?}, original {want:?}"),
        }
    }
    for item in ev::list_evaluators().as_array().unwrap() {
        let id = item["id"].as_str().unwrap();
        assert!(results.get(id).copied().unwrap_or(0) >= 3, "{id}: original results");
        assert!(refusals.get(id).copied().unwrap_or(0) >= 2, "{id}: original refusals");
    }
    assert!(cases.len() >= 120, "{} cases", cases.len());
}
