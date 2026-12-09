//! Original default inputs, independent closed forms and invalid-domain refusals.
use super::*;
use serde_json::{Value, json};
use std::f64::consts::{FRAC_1_SQRT_2, LN_10, PI};

fn calc(method: &str, input: Value) -> Value {
    calculate(method, &input).unwrap_or_else(|e| panic!("{method} {input}: {e}"))
}
fn refuse(method: &str, input: Value) -> String {
    match calculate(method, &input) {
        Ok(v) => panic!("{method} {input} must refuse, got {v}"),
        Err(e) => e,
    }
}
fn n(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("number expected, got {v}"))
}
fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs())
}
macro_rules! assert_close {
    ($a:expr, $b:expr, $rel:expr) => {{
        let (a, b): (f64, f64) = ($a, $b);
        assert!(close(a, b, $rel), "{} = {a:e}, expected {b:e}", stringify!($a));
    }};
}
fn mag(c: &Value) -> f64 {
    n(&c["re"]).hypot(n(&c["im"]))
}
#[derive(Clone, Copy)]
struct Z(f64, f64);
fn zmul(a: Z, b: Z) -> Z {
    Z(a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn zdiv(a: Z, b: Z) -> Z {
    let d = b.0 * b.0 + b.1 * b.1;
    Z((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

#[test]
fn registry_retains_all_original_methods_and_units() {
    let m = methods();
    let ids: Vec<&str> = m.as_array().unwrap().iter().map(|v| v["id"].as_str().unwrap()).collect();
    assert_eq!(ids, [
        "filter.ladder", "filter.lowpass-mask", "matching.l-network", "line.lossless", "resonator.lc",
        "attenuator.matched-resistive", "active.two-port-sample", "phase.two-state-sample",
        "matching.pi-t-reactive", "matching.single-shunt-stub", "active.power-accounting", "divider.equal-wilkinson",
    ]);
    let versions: Vec<&str> = m.as_array().unwrap().iter().map(|v| v["version"].as_str().unwrap()).collect();
    assert_eq!(versions, ["6.0.0", "6.0.0", "6.0.0", "6.0.0", "6.0.0", "6.0.0", "6.0.0", "6.1.0", "6.2.0", "6.3.0", "6.4.0", "6.5.0"]);
    let ladder = &m[0];
    assert_eq!(ladder["inputs"][4], json!({"key":"f1Hz","label":"Cutoff / lower band edge","unit":"Hz","dimension":"frequency","initial":1000000000u64,"displayScale":1000000000u64,"displayUnit":"GHz"}));
    assert_eq!(ladder["inputs"][7]["nullable"], true);
    assert!(ladder["inputs"][7]["initial"].is_null());
    assert_eq!(ladder["equations"].as_array().unwrap().len(), 8);
    assert_eq!(m[1]["equations"][0]["id"], "mask.order");
    let power = &m[10]["inputs"][1];
    assert_eq!((power["unit"].as_str(), power["displayUnit"].as_str(), n(&power["displayScale"])), (Some("W"), Some("mW"), 0.001));
    for method in m.as_array().unwrap() {
        assert_eq!(method["physical_qualified"], false);
        assert_eq!(method["implementation_level"], "EXECUTABLE_ANALYTICAL");
        assert!(!method["domain"].as_array().unwrap().is_empty());
    }
}

#[test]
fn butterworth_ladder_defaults_match_closed_form() {
    let c = calc("filter.ladder", json!({}));
    let w = 2.0 * PI * 1e9;
    let g = |k: f64| 2.0 * ((2.0 * k + 1.0) * PI / 10.0).sin();
    let parts = c["circuit"]["parts"].as_array().unwrap();
    let ids: Vec<&str> = parts.iter().map(|p| p["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["L1", "C1", "L2", "C2", "L3"]);
    assert_close!(n(&parts[0]["value"]), 50.0 * g(0.0) / w, 1e-12);
    assert_close!(n(&parts[1]["value"]), g(1.0) / (50.0 * w), 1e-12);
    assert_close!(n(&parts[2]["value"]), 50.0 * 2.0 / w, 1e-12);
    let r = &c["result"]["reference_response"];
    assert_close!(n(&r["transmissionDb"]), -10.0 * 2f64.log10(), 1e-9);
    assert_close!(n(&r["lossFraction"]).abs() + 1.0, 1.0, 1e-12);
    assert_eq!(c["evidence_class"], "IDEAL_LUMPED_ANALYSIS");
    assert_eq!(c["schema"], "metahz.learning-calculation/1");
    assert_eq!((n(&c["intermediates"]["prototype_order"]), n(&c["intermediates"]["load_ratio"])), (5.0, 1.0));
    assert_eq!(c["circuit"]["sections"][1]["placement"], "shunt");
    assert_eq!(c["physical_qualified"], false);
}

#[test]
fn chebyshev_even_order_keeps_unequal_load_and_ripple() {
    let c = calc("filter.ladder", json!({"family": "chebyshev1", "order": 4}));
    let (rs, rl) = (n(&c["circuit"]["rs"]), n(&c["circuit"]["rl"]));
    assert!(rl > rs);
    let eps = (0.5 * LN_10 / 10.0).exp_m1().sqrt();
    let eta = (1.0 / eps).asinh();
    assert_close!(rl / rs, 1.0 / (eta / 2.0).tanh().powi(2), 1e-12);
    assert_close!(n(&c["result"]["reference_response"]["transmissionDb"]), -0.5, 1e-9);
    assert!(c["circuit"]["prototype"]["epsilon"].is_number());
}

#[test]
fn band_stop_center_is_exact_analytic_limit() {
    let c = calc("filter.ladder", json!({"type": "bs"}));
    let r = &c["result"]["reference_response"];
    assert_eq!(r["s21"], json!({"re": 0, "im": 0}));
    assert!(r["transmissionDb"].is_null() && r["phaseRad"].is_null());
    assert_eq!(r["analyticLimit"], true);
    let fixed = calc("filter.ladder", json!({"type": "bp", "q": 50}));
    assert_eq!(fixed["evidence_class"], "FIXED_ESR_LESSON_ANALYSIS");
    assert!(n(&fixed["result"]["reference_response"]["lossFraction"]) > 0.0);
}

#[test]
fn lowpass_mask_selects_order_and_checks_two_points() {
    let c = calc("filter.lowpass-mask", json!({}));
    let s = &c["intermediates"]["order_selection"];
    assert_eq!((n(&s["order"]), s["supported"].as_bool()), (3.0, Some(true)));
    let ratio = (25.0 * LN_10 / 10.0).exp_m1() / (LN_10 / 10.0).exp_m1();
    assert_eq!(n(&s["order"]), (ratio.ln() / (2.0 * (2e9f64 / 0.6e9).ln())).ceil());
    let mask = &c["result"]["mask"];
    assert_eq!(mask["verdict"], "PASS_AT_TWO_CHECK_POINTS");
    assert!((n(&mask["passEdgeDb"]) + 1.0).abs() < 1e-9);
    assert!(n(&mask["stopEdgeDb"]) < -25.0);
    let e = refuse("filter.lowpass-mask", json!({"fsHz": 0.62e9}));
    assert!(e.starts_with("Mask requires order ") && e.ends_with("; implemented range is 1–9"), "{e}");
    assert_eq!(refuse("filter.lowpass-mask", json!({"fsHz": 0.5e9})), "Low-pass mask requires fs > fp and As > Ap");
}

#[test]
fn l_match_defaults_are_matched_and_ordered() {
    let c = calc("matching.l-network", json!({}));
    let w = 2.0 * PI * 1e9;
    let q = 3f64.sqrt();
    let parts = &c["circuit"]["parts"];
    assert_eq!((parts[0]["id"].as_str(), parts[1]["id"].as_str()), (Some("L1"), Some("C1")));
    assert_close!(n(&parts[0]["value"]), q * 50.0 / w, 1e-12);
    assert_close!(n(&parts[1]["value"]), q / 200.0 / w, 1e-12);
    assert_eq!(c["circuit"]["sections"][0]["id"], "series");
    assert_close!(n(&c["intermediates"]["matching_q"]), q, 1e-15);
    assert!(mag(&c["result"]["reference_response"]["s11"]) < 1e-12);
    assert_eq!(c["evidence_class"], "IDEAL_RESISTIVE_L_MATCH");
    let reversed = calc("matching.l-network", json!({"sourceR": 200, "loadR": 50, "kind": "highpass"}));
    assert_eq!(reversed["circuit"]["sections"][0]["id"], "shunt");
    assert!(mag(&reversed["result"]["reference_response"]["s11"]) < 1e-12);
    let through = calc("matching.l-network", json!({"loadR": 50}));
    assert!(through["circuit"]["parts"].as_array().unwrap().is_empty());
    assert_eq!(through["evidence_class"], "IDEAL_CIRCUIT_ANALYSIS");
    assert_eq!(n(&through["result"]["reference_response"]["transmissionDb"]), 0.0);
    assert!(through["result"]["reference_response"]["reflectionDb"].is_null());
}

#[test]
fn reactive_pi_and_t_join_two_l_sections() {
    let c = calc("matching.pi-t-reactive", json!({}));
    let w = 2.0 * PI * 1e9;
    let parts = &c["circuit"]["parts"];
    assert_close!(n(&parts[0]["value"]), 0.02 / w, 1e-12);
    assert_close!(n(&parts[1]["value"]), 25.0 / w + 25.0 * 7f64.sqrt() / w, 1e-12);
    assert_close!(n(&parts[2]["value"]), 7f64.sqrt() / 200.0 / w, 1e-12);
    assert_eq!(n(&c["intermediates"]["synthesis"]["virtual_resistance_ohm"]), 25.0);
    assert!(mag(&c["result"]["reference_response"]["s11"]) < 1e-9);
    let t = calc("matching.pi-t-reactive", json!({"topology": "t", "virtualRatio": 3}));
    assert_eq!(t["circuit"]["kind"], "reactive_t_match");
    assert!(mag(&t["result"]["reference_response"]["s11"]) < 1e-9);
    assert_eq!(
        refuse("matching.pi-t-reactive", json!({"virtualRatio": 1})),
        "Virtual resistance ratio must be strictly greater than 1; the degenerate boundary belongs to the L-network method"
    );
    let seed = physical_seed(&c).expect_err("pi/T has no physical seed");
    assert_eq!(seed, "This method has no implemented physical circuit seed");
}

#[test]
fn attenuator_matches_ratio_identities() {
    let c = calc("attenuator.matched-resistive", json!({}));
    let k = 10f64.sqrt();
    let parts = &c["circuit"]["parts"];
    assert_close!(n(&parts[0]["value"]), 50.0 * (k - 1.0) / (k + 1.0), 1e-12);
    assert_close!(n(&parts[1]["value"]), 2.0 * 50.0 * k / (k * k - 1.0), 1e-12);
    let r = &c["result"]["reference_response"];
    assert_close!(n(&r["transmissionDb"]), -10.0, 1e-9);
    assert!(mag(&r["s11"]) < 1e-12);
    assert_close!(n(&c["intermediates"]["nominal_matched_power_fraction"]), 0.1, 1e-12);
    let pi = calc("attenuator.matched-resistive", json!({"topology": "pi", "attenuationDb": 3}));
    assert_close!(n(&pi["result"]["reference_response"]["transmissionDb"]), -3.0, 1e-9);
    let through = calc("attenuator.matched-resistive", json!({"attenuationDb": 0}));
    assert!(through["circuit"]["parts"].as_array().unwrap().is_empty());
    for bad in [121.0, -1.0] {
        assert_eq!(refuse("attenuator.matched-resistive", json!({"attenuationDb": bad})), "Attenuator lesson domain is 0–120 dB");
    }
}

#[test]
fn lossless_line_matches_tangent_form() {
    let c = calc("line.lossless", json!({}));
    let r = &c["result"];
    let theta = 2.0 * PI * 60e9 * 2.0 * 1e-3 / 299_792_458.0;
    let t = theta.tan();
    let zin = zdiv(zmul(Z(50.0, 0.0), Z(75.0, 20.0 + 50.0 * t)), Z(50.0 - 20.0 * t, 75.0 * t));
    assert_close!(n(&r["inputZ"]["re"]), zin.0, 1e-9);
    assert_close!(n(&r["inputZ"]["im"]), zin.1, 1e-9);
    assert_close!(n(&r["phaseDeg"]), 360.0 * 60e9 * 2.0 * 1e-3 / 299_792_458.0, 1e-12);
    assert_close!(n(&r["delaySeconds"]), 2e-3 / 299_792_458.0, 1e-12);
    assert_close!(n(&r["guidedWavelengthM"]), 299_792_458.0 / 120e9, 1e-12);
    assert_eq!(c["evidence_class"], "LOSSLESS_ASSUMED_EFFECTIVE_PERMITTIVITY");
    assert_eq!(refuse("line.lossless", json!({"lengthM": -0.001})), "Length cannot be negative");
    assert_eq!(refuse("line.lossless", json!({"loadRe": 0})), "load resistance must be positive");
}

#[test]
fn lc_resonance_defaults() {
    let c = calc("resonator.lc", json!({}));
    assert_close!(n(&c["result"]["fHz"]), 10f64.powf(10.5) / (2.0 * PI), 1e-12);
    assert_close!(n(&c["intermediates"]["lc_product_s2"]), 1e-21, 1e-15);
    assert_eq!(refuse("resonator.lc", json!({"inductanceH": 0})), "inductance must be positive");
}

#[test]
fn two_port_defaults_rollett_mu_and_gain() {
    let c = calc("active.two-port-sample", json!({}));
    let r = &c["result"];
    assert_close!(n(&r["k"]["value"]), 2.6, 1e-12);
    assert_close!(n(&r["mu"]["value"]), 5.0, 1e-12);
    assert_close!(n(&r["mu_prime"]["value"]), 5.0, 1e-12);
    assert_close!(n(&r["delta_magnitude"]), 0.2, 1e-12);
    assert_close!(n(&r["gain"]["linear"]), 4.0, 1e-12);
    assert_close!(n(&r["gain"]["db"]), 10.0 * 4f64.log10(), 1e-12);
    assert_eq!(r["stability"]["classification"], "UNCONDITIONALLY_STABLE_AT_SAMPLE");
    assert_eq!(r["source_impedance_ohm"], json!({"re": 50, "im": 0}));
    assert!(c["intermediates"]["gain_denominator"].is_object());
    let unstable = calc("active.two-port-sample", json!({"s11Re": 0.9, "s22Re": 0.9, "s12Re": 0.5}));
    assert_eq!(unstable["result"]["stability"]["classification"], "POTENTIALLY_UNSTABLE_AT_SAMPLE");
    let unilateral = calc("active.two-port-sample", json!({"s12Re": 0}));
    assert_eq!(unilateral["result"]["stability"]["criterion"], "ZERO_COUPLING_PORT_REFLECTION_LIMIT");
    assert!(unilateral["result"]["k"]["value"].is_null());
    assert_eq!(
        refuse("active.two-port-sample", json!({"gammaSourceRe": 1})),
        "Source and load reflections must have magnitude < 1 (strictly passive finite terminations)"
    );
}

#[test]
fn phase_defaults_and_transmission_null() {
    let c = calc("phase.two-state-sample", json!({}));
    let r = &c["result"];
    assert_close!(n(&r["relative_phase_rad"]), PI, 1e-15);
    assert_eq!(n(&r["phase_error_rad"]), 0.0);
    assert_eq!(n(&r["amplitude_imbalance_db"]), 0.0);
    assert_close!(n(&r["states"][0]["insertion_loss_db"]), -20.0 * 0.5f64.log10(), 1e-12);
    let null = calc("phase.two-state-sample", json!({"h0Re": 0}));
    assert_eq!(null["result"]["paired_status"], "TRANSMISSION_NULL");
    assert!(null["result"]["relative_phase_rad"].is_null() && null["result"]["phase_error_rad"].is_null());
    assert_eq!(
        refuse("phase.two-state-sample", json!({"referencePlanes": "different_or_unknown"})),
        "Both states require the same declared reference planes, frequency and power-wave normalization"
    );
}

#[test]
fn power_accounting_defaults_and_inconsistency() {
    let c = calc("active.power-accounting", json!({}));
    let r = &c["result"];
    assert_close!(n(&r["gain"]["linear"]), 10.0, 1e-12);
    assert_close!(n(&r["gain"]["db"]), 10.0, 1e-12);
    assert_close!(n(&r["dc_efficiency"]["ratio"]), 0.5, 1e-12);
    assert_close!(n(&r["pae"]["ratio"]), 0.45, 1e-12);
    assert_eq!(r["energy_accounting"]["status"], "NECESSARY_ENERGY_INEQUALITY_SATISFIED_ONLY");
    assert!(r["diagnostics"].as_array().unwrap().is_empty());
    let bad = calc("active.power-accounting", json!({"poutW": 0.05}));
    let codes: Vec<&str> = bad["result"]["diagnostics"].as_array().unwrap().iter().map(|d| d["code"].as_str().unwrap()).collect();
    assert_eq!(codes, ["OUTPUT_EXCEEDS_DC_ONLY", "OUTPUT_EXCEEDS_DECLARED_TOTAL_INPUT"]);
    assert_eq!(bad["result"]["energy_accounting"]["status"], "INCONSISTENT_WITH_DECLARED_ENERGY_BOUNDARY");
    let zero = calc("active.power-accounting", json!({"pinW": 0}));
    assert!(zero["result"]["gain"]["linear"].is_null());
    assert_eq!(refuse("active.power-accounting", json!({"pinW": -0.001})), "Fundamental RF powers must be nonnegative watts");
    assert_eq!(refuse("active.power-accounting", json!({"pdcW": 0})), "Total absorbed DC power must be positive");
    assert!(refuse("active.power-accounting", json!({"powerConvention": "unresolved"})).starts_with("Declare accepted fundamental input"));
}

#[test]
fn single_stub_branches_match_through_tangent_forms() {
    let c = calc("matching.single-shunt-stub", json!({}));
    let r = &c["result"];
    assert_eq!(r["status"], "TWO_SOLUTIONS");
    let solutions = r["solutions"].as_array().unwrap();
    assert_eq!((n(&solutions[0]["branch"]), n(&solutions[1]["branch"])), (1.0, 2.0));
    assert!(n(&solutions[0]["line_electrical_length_rad"]) < n(&solutions[1]["line_electrical_length_rad"]));
    for s in solutions {
        let (theta, stub) = (n(&s["line_electrical_length_rad"]), n(&s["stub_electrical_length_rad"]));
        assert!((0.0..PI).contains(&theta) && (0.0..PI).contains(&stub));
        // Independent impedance-domain check: tangent line transform plus shorted stub.
        let t = theta.tan();
        let zline = zdiv(zmul(Z(50.0, 0.0), Z(100.0, 25.0 + 50.0 * t)), Z(50.0 - 25.0 * t, 100.0 * t));
        let yline = zdiv(Z(1.0, 0.0), zline);
        let ystub = Z(0.0, -1.0 / (stub.tan() * 50.0));
        let yin = Z(yline.0 + ystub.0, yline.1 + ystub.1);
        assert!((yin.0 * 50.0 - 1.0).abs() < 1e-9 && (yin.1 * 50.0).abs() < 1e-9, "{yin:?}", yin = (yin.0, yin.1));
    }
    let matched = calc("matching.single-shunt-stub", json!({"loadReOhm": 50, "loadImOhm": 0}));
    assert_eq!(matched["result"]["status"], "ALREADY_MATCHED_NO_STUB");
    let reactive = calc("matching.single-shunt-stub", json!({"loadReOhm": 0}));
    assert_eq!(reactive["result"]["status"], "NO_FINITE_LOSSLESS_MATCH");
    let open = calc("matching.single-shunt-stub", json!({"termination": "open"}));
    assert_eq!(open["result"]["solutions"][0]["network_parameters"]["shunt_stub_termination"], "open");
    assert_eq!(refuse("matching.single-shunt-stub", json!({"loadReOhm": -1})), "Passive load resistance must be nonnegative");
}

#[test]
fn wilkinson_design_frequency_split_and_isolation() {
    let c = calc("divider.equal-wilkinson", json!({}));
    let s = &c["result"]["s_matrix"];
    assert!(n(&s[0][1]["re"]).abs() < 1e-12);
    assert_close!(n(&s[0][1]["im"]), -FRAC_1_SQRT_2, 1e-12);
    assert!(mag(&s[0][0]) < 1e-12 && mag(&s[1][2]) < 1e-12 && mag(&s[1][1]) < 1e-12);
    assert!(n(&c["result"]["passivity"]["maximum_power_balance_residual_W"]) <= 1e-12);
    assert_eq!(c["result"]["excitation_cases"].as_array().unwrap().len(), 5);
    let off = calc("divider.equal-wilkinson", json!({"fHz": 90e9}));
    assert!(mag(&off["result"]["s_matrix"][0][0]) > 1e-3);
    assert_eq!(refuse("divider.equal-wilkinson", json!({"fHz": 300e9})), "Wilkinson lesson requires 0 < f/f0 <= 4");
    assert_eq!(refuse("divider.equal-wilkinson", json!({"referencePlanes": "unresolved"})), "Unsupported reference planes");
}

#[test]
fn invalid_domains_refuse_with_original_messages() {
    let cases = [
        (json!({"order": 10}), "order must be an integer 1–9"),
        (json!({"order": 2.5}), "order must be an integer 1–9"),
        (json!({"family": "chebyshev1", "rippleDb": 7}), "Lesson ripple domain is (0,6] dB"),
        (json!({"q": 0.5}), "Fixed-Q lesson requires Q >= 1"),
        (json!({"type": "bp", "f2Hz": 1e9}), "Upper edge must exceed lower edge"),
        (json!({"rOhm": "abc"}), "Source resistance must be finite in ohm"),
        (json!({"rOhm": null}), "Source resistance must be finite in ohm"),
        (json!({"bogus": 1}), "inputs: unsupported field bogus"),
        (json!({"type": "notch"}), "Unsupported Transformation"),
        (json!({"rOhm": -50}), "source resistance must be positive"),
        (json!({"rOhm": 1e308}), "component value must be positive"),
    ];
    for (input, message) in cases {
        assert_eq!(refuse("filter.ladder", input), message);
    }
    assert_eq!(refuse("filter.ladder", json!([1])), "inputs must be an object");
    assert_eq!(refuse("matching.l-network", json!({"loadR": 0})), "load must be positive");
    assert_eq!(refuse("unknown.method", json!({})), "Unknown registered method");
    let request = |values: Value| json!({"method_id":"filter.ladder","method_version":"6.0.0","inputs":{},"component_values":values});
    assert_eq!(invoke(&request(json!({"L9": 1e-9}))).unwrap_err(), "Unknown circuit component L9");
    assert_eq!(invoke(&request(json!({"L1": -1}))).unwrap_err(), "L1 must be positive and finite in H");
    assert_eq!(invoke(&request(json!({"C1": "x"}))).unwrap_err(), "C1 must be positive and finite in F");
    let mut wrong = request(json!({}));
    wrong["method_version"] = json!("6.1.0");
    assert_eq!(invoke(&wrong).unwrap_err(), "Unsupported method version");
}

#[test]
fn component_edits_change_the_actual_circuit_and_seed() {
    let base = calc("filter.ladder", json!({}));
    let edited = invoke(&json!({"method_id":"filter.ladder","method_version":"6.0.0","inputs":{},"component_values":{"L1":17e-9}})).unwrap();
    assert_eq!(n(&edited["circuit"]["parts"][0]["value"]), 17e-9);
    assert_eq!(n(&edited["circuit"]["sections"][0]["parts"][0]["value"]), 17e-9);
    assert_eq!(edited["component_values"], json!({"L1": 17e-9}));
    assert_ne!(edited["result"]["reference_response"]["s21"], base["result"]["reference_response"]["s21"]);
    let seed = physical_seed(&edited).unwrap();
    assert_eq!(seed["physical_status"], "BLOCKED_MISSING_PROCESS_BINDING");
    assert_eq!(seed["targets"][0], json!({"component_id":"L1","kind":"L","requested_value":17e-9,"unit":"H"}));
    let rows = sweep(&edited, 1e8, 1e10, 3.0).unwrap();
    assert_close!(n(&rows[1]["fHz"]), 1e9, 1e-12);
    assert_close!(n(&rows[1]["transmissionDb"]), n(&edited["result"]["reference_response"]["transmissionDb"]), 1e-9);
}

#[test]
fn parameter_editor_text_converts_to_si_or_retains_invalid_draft() {
    assert_eq!(n(&parameter("filter.ladder", "f1Hz", "1.5").unwrap()), 1.5e9);
    assert_eq!(parameter("filter.ladder", "q", " ").unwrap(), Value::Null);
    assert_eq!(parameter("filter.ladder", "type", "bp").unwrap(), json!("bp"));
    let draft = parameter("filter.ladder", "rOhm", "").unwrap();
    assert_eq!(draft, json!(""));
    assert_eq!(refuse("filter.ladder", json!({"rOhm": draft})), "Source resistance must be finite in ohm");
    assert_eq!(n(&parameter("active.power-accounting", "pinW", "2").unwrap()), 0.002);
    assert!(parameter("filter.ladder", "nope", "1").is_err());
    assert_eq!(defaults("resonator.lc").unwrap(), json!({"inductanceH": 1e-9, "capacitanceF": 1e-12}));
}

#[test]
fn render_structured_editors_values_formulas_and_limits() {
    let input = defaults("filter.ladder").unwrap();
    let c = calc("filter.ladder", input.clone());
    let html = render("filter.ladder", &input, Some(&c), None);
    for needle in [
        "id=\"learning-method\"",
        "<option value=\"filter.ladder\" selected>",
        "data-learning-parameter=\"order\"",
        "data-learning-parameter=\"f1Hz\" data-learning-kind=\"number\" data-learning-scale=\"1000000000\" data-learning-unit=\"Hz\" value=\"1\"",
        "data-learning-parameter=\"q\" data-learning-kind=\"number\" data-learning-scale=\"1\" data-learning-unit=\"1\" data-learning-nullable=\"true\" value=\"\"",
        "data-action=\"learning-calculate\"",
        "data-learning-equation=\"prototype.butterworth\"",
        "Orders 1–9; Butterworth or Chebyshev I.",
        "data-learning-component=\"L1\"",
        "class=\"rf-response\"",
        "data-learning-values",
    ] {
        assert!(html.contains(needle), "missing {needle}");
    }
    let refused = render("filter.ladder", &json!({"rOhm": "<b>x</b>"}), None, Some("<script>alert(1)</script>"));
    assert!(refused.contains("&lt;script&gt;alert(1)&lt;/script&gt;") && !refused.contains("<script>"));
    assert!(refused.contains("value=\"&lt;b&gt;x&lt;/b&gt;\""));
    assert!(refused.contains("data-learning-error"));
    let stale = render("resonator.lc", &json!({}), Some(&c), None);
    assert!(!stale.contains("data-learning-result") && stale.contains("data-learning-pending"));
    let sample = calc("active.two-port-sample", json!({}));
    let html = render("active.two-port-sample", &json!({}), Some(&sample), None);
    assert!(html.contains("UNCONDITIONALLY_STABLE_AT_SAMPLE") && html.contains("50 + j0"));
}

#[test]
fn ecmascript_number_text() {
    use super::view::js_number;
    for (x, text) in [(1e21, "1e+21"), (1e-7, "1e-7"), (0.000001, "0.000001"), (123.456, "123.456"), (100.0, "100"), (-0.0, "0"), (0.6, "0.6"), (-2.5e-12, "-2.5e-12")] {
        assert_eq!(js_number(x), text);
    }
}
