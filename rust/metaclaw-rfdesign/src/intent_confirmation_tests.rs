//! RT-009 free-text intent confirmation: unit-rich prompts and every failure class.
use super::*;
use serde_json::json;

fn decl(
    name: &str,
    unit: &str,
    aliases: &[&str],
    min: Option<f64>,
    max: Option<f64>,
) -> Declaration {
    Declaration {
        name: name.into(),
        unit: unit.into(),
        aliases: aliases.iter().map(|a| a.to_string()).collect(),
        min,
        max,
    }
}

fn patch_tool() -> Vec<Declaration> {
    vec![
        decl(
            "frequency_ghz",
            "GHz",
            &["center frequency", "f0"],
            Some(1.),
            Some(300.),
        ),
        decl(
            "substrate_thickness_mm",
            "mm",
            &["substrate height"],
            Some(0.01),
            Some(10.),
        ),
        decl(
            "wall_mm",
            "mm",
            &["wall", "wall thickness"],
            Some(0.1),
            Some(5.),
        ),
        decl("gain_dbi", "dBi", &["gain"], None, None),
        decl(
            "reference_impedance_ohm",
            "ohm",
            &["impedance", "port impedance"],
            Some(1.),
            Some(1000.),
        ),
        decl("tilt_deg", "deg", &["beam tilt"], Some(-90.), Some(90.)),
        decl(
            "substrate_eps_r",
            "1",
            &["permittivity", "dielectric constant"],
            Some(1.),
            Some(20.),
        ),
        decl("return_loss_db", "dB", &["return loss"], None, None),
        decl(
            "input_power_dbm",
            "dBm",
            &["input power", "drive power"],
            None,
            None,
        ),
    ]
}

fn request(prompt: &str, decls: Vec<Declaration>, model: &[(&str, f64)]) -> ConfirmationRequest {
    ConfirmationRequest {
        schema: REQUEST_SCHEMA.into(),
        prompt: prompt.into(),
        declarations: decls,
        model_values: model.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
    }
}

fn run(prompt: &str, model: &[(&str, f64)]) -> Confirmation {
    confirm(&request(prompt, patch_tool(), model)).unwrap()
}

fn codes(c: &Confirmation) -> Vec<&str> {
    c.refusals.iter().map(|r| r.code.as_str()).collect()
}

fn requested(c: &Confirmation) -> Vec<(&str, f64)> {
    c.requested
        .iter()
        .map(|r| (r.parameter.as_str(), r.value))
        .collect()
}

fn ack(c: &Confirmation) -> Acknowledgement {
    Acknowledgement {
        schema: ACK_SCHEMA.into(),
        prompt_bytes: c.prompt_bytes,
        confirmed_requested: c
            .requested
            .iter()
            .map(|r| (r.parameter.clone(), r.value))
            .collect(),
        accepted_model_supplied: c.model_supplied.clone(),
    }
}

/// Refused with exactly this first refusal code (and nothing executable).
fn refused(prompt: &str, model: &[(&str, f64)], code: &str) -> Confirmation {
    let c = run(prompt, model);
    assert_eq!(c.status, Status::Refused, "{prompt}: {:?}", c.refusals);
    assert!(!c.executable);
    assert!(
        codes(&c).contains(&code),
        "{prompt}: expected {code}, got {:?}",
        codes(&c)
    );
    assert_eq!(
        admit(&c, &ack(&c)).unwrap_err().code,
        "CONFIRMATION_REFUSED"
    );
    c
}

#[test]
fn unit_rich_prompt_binds_every_value_and_requires_explicit_acknowledgement() {
    let prompt = "Set frequency 60 GHz, substrate thickness 0.1 mm, wall 1.15 mm, gain 8.5 dBi, \
                  reference impedance 50 \u{03A9}, beam tilt -15\u{00B0}, return loss -10 dB, \
                  input power 10 dBm and permittivity 3.";
    let model = [
        ("frequency_ghz", 60.),
        ("substrate_thickness_mm", 0.1),
        ("wall_mm", 1.15),
        ("gain_dbi", 8.5),
        ("reference_impedance_ohm", 50.),
        ("tilt_deg", -15.),
        ("return_loss_db", -10.),
        ("input_power_dbm", 10.),
        ("substrate_eps_r", 3.),
    ];
    let c = run(prompt, &model);
    assert_eq!(c.status, Status::AwaitingConfirmation, "{:?}", c.refusals);
    assert!(
        !c.executable,
        "A confirmation payload is never executable by itself."
    );
    let mut got = requested(&c);
    got.sort_by(|a, b| a.0.cmp(b.0));
    let mut want = model.to_vec();
    want.sort_by(|a, b| a.0.cmp(b.0));
    assert_eq!(got, want);
    assert!(c.comparisons.iter().all(|x| x.outcome == Outcome::Match));
    assert!(c.model_supplied.is_empty());
    let wall = c
        .requested
        .iter()
        .find(|r| r.parameter == "wall_mm")
        .unwrap();
    assert_eq!(wall.literal, "1.15 mm");
    assert_eq!(&prompt[wall.span[0]..wall.span[1]], "1.15 mm");
    assert_eq!(wall.basis, BindingBasis::Alias);
    let tilt = c
        .requested
        .iter()
        .find(|r| r.parameter == "tilt_deg")
        .unwrap();
    assert_eq!(tilt.literal, "-15\u{00B0}");
    let admitted = admit(&c, &ack(&c)).unwrap();
    assert_eq!(admitted.len(), 9);
    assert_eq!(admitted["wall_mm"], 1.15);
}

#[test]
fn exact_decimal_unit_ratios_cover_every_admitted_family() {
    for (prompt, name, value) in [
        ("frequency 60000 MHz", "frequency_ghz", 60.),
        ("frequency 6e10 Hz", "frequency_ghz", 60.),
        ("frequency 60000000 kHz", "frequency_ghz", 60.),
        ("frequency 0.06 THz", "frequency_ghz", 60.),
        ("frequency 60 ghz", "frequency_ghz", 60.),
        ("wall 0.115 cm", "wall_mm", 1.15),
        ("wall 1150 um", "wall_mm", 1.15),
        ("wall 1150 \u{00B5}m", "wall_mm", 1.15),
        ("wall 1150 \u{03BC}m", "wall_mm", 1.15),
        ("wall 1150000 nm", "wall_mm", 1.15),
        ("wall 0.00115 m", "wall_mm", 1.15),
        ("wall 1.15mm", "wall_mm", 1.15),
        (
            "substrate thickness 4 mil",
            "substrate_thickness_mm",
            0.1016,
        ),
        (
            "substrate thickness 4 mils",
            "substrate_thickness_mm",
            0.1016,
        ),
        ("impedance 0.05 kOhm", "reference_impedance_ohm", 50.),
        ("impedance 50000 mOhm", "reference_impedance_ohm", 50.),
        ("impedance 50 ohms", "reference_impedance_ohm", 50.),
        ("impedance 50 \u{2126}", "reference_impedance_ohm", 50.),
        ("beam tilt 30 degrees", "tilt_deg", 30.),
        ("gain 7 dbi", "gain_dbi", 7.),
        ("drive power -3 dBm", "input_power_dbm", -3.),
        ("return loss -15 dB", "return_loss_db", -15.),
    ] {
        let c = run(prompt, &[(name, value)]);
        assert_eq!(
            c.status,
            Status::AwaitingConfirmation,
            "{prompt}: {:?}",
            c.refusals
        );
        assert_eq!(requested(&c), vec![(name, value)], "{prompt}");
    }
    // An exact upper bound is not exceeded by a converted spelling (RT-008 lesson).
    let c = run(
        "substrate thickness 10000 um",
        &[("substrate_thickness_mm", 10.)],
    );
    assert_eq!(c.status, Status::AwaitingConfirmation, "{:?}", c.refusals);
    let um = vec![decl("gap_um", "um", &["gap"], None, Some(8000.))];
    let c = confirm(&request("gap 8 mm", um, &[("gap_um", 8000.)])).unwrap();
    assert_eq!(requested(&c), vec![("gap_um", 8000.)]);
}

#[test]
fn irrational_or_non_terminating_conversions_refuse() {
    refused(
        "beam tilt 0.1 rad",
        &[("tilt_deg", 5.)],
        "INEXACT_UNIT_CONVERSION",
    );
    refused(
        "beam tilt 100 mrad",
        &[("tilt_deg", 5.)],
        "INEXACT_UNIT_CONVERSION",
    );
    let mil = vec![decl("trace_mil", "mil", &["trace"], None, None)];
    let c = confirm(&request("trace 0.1 mm", mil.clone(), &[("trace_mil", 4.)])).unwrap();
    assert_eq!(codes(&c), vec!["INEXACT_UNIT_CONVERSION"]);
    let c = confirm(&request("trace 4 mil", mil, &[("trace_mil", 4.)])).unwrap();
    assert_eq!(requested(&c), vec![("trace_mil", 4.)]);
}

#[test]
fn rt009_regression_model_changed_explicit_wall_value_is_refused() {
    // Actual RT-009 failure: explicit 1.15 mm request, model proposed 1 mm.
    let prompt = "Change the wall from 1 mm to 1.15 mm.";
    let c = refused(prompt, &[("wall_mm", 1.)], "CHANGED_REQUESTED_VALUE");
    assert_eq!(c.references.len(), 1);
    assert_eq!(c.references[0].literal, "1 mm");
    assert_eq!(c.comparisons[0].outcome, Outcome::Changed);
    assert_eq!(c.comparisons[0].requested, 1.15);
    assert_eq!(c.comparisons[0].model, Some(1.));
    // The model output is reported, never silently overwritten.
    assert!(c.model_supplied.is_empty());
    let ok = run(prompt, &[("wall_mm", 1.15)]);
    assert_eq!(ok.status, Status::AwaitingConfirmation);
    assert_eq!(requested(&ok), vec![("wall_mm", 1.15)]);
    // Equivalent model spellings of the same binary64 value match; a 1-ulp change does not.
    let next = f64::from_bits(1.15f64.to_bits() + 1);
    refused(prompt, &[("wall_mm", next)], "CHANGED_REQUESTED_VALUE");
    let c = run(
        "Set the wall to 1.15 mm instead of 1 mm.",
        &[("wall_mm", 1.15)],
    );
    assert_eq!(c.status, Status::AwaitingConfirmation, "{:?}", c.refusals);
    assert_eq!(c.references[0].literal, "1 mm");
}

#[test]
fn omitted_requested_value_and_model_supplied_defaults_are_distinct() {
    refused(
        "wall 1.15 mm",
        &[("frequency_ghz", 60.)],
        "OMITTED_REQUESTED_VALUE",
    );
    let c = run("wall 1.15 mm", &[("wall_mm", 1.15), ("frequency_ghz", 60.)]);
    assert_eq!(c.status, Status::AwaitingConfirmation);
    assert_eq!(
        c.model_supplied,
        BTreeMap::from([("frequency_ghz".to_string(), 60.)])
    );
    let mut partial = ack(&c);
    partial.accepted_model_supplied.clear();
    assert_eq!(
        admit(&c, &partial).unwrap_err().code,
        "ACKNOWLEDGEMENT_MISMATCH"
    );
    assert_eq!(admit(&c, &ack(&c)).unwrap().len(), 2);
}

#[test]
fn frozen_named_literal_prompt_and_sentence_punctuation_remain_admitted() {
    let prompt = "Synthesize an edge-fed rectangular patch. frequency_ghz=60, substrate_eps_r=3, \
                  substrate_thickness_mm=0.1. Use the declared patch defaults for remaining inputs. Preview only.";
    let model = [
        ("frequency_ghz", 60.),
        ("substrate_eps_r", 3.),
        ("substrate_thickness_mm", 0.1),
        ("wall_mm", 1.),
    ];
    let c = run(prompt, &model);
    assert_eq!(c.status, Status::AwaitingConfirmation, "{:?}", c.refusals);
    assert_eq!(c.requested.len(), 3);
    assert!(
        c.requested
            .iter()
            .all(|r| r.basis == BindingBasis::NamedKey)
    );
    assert_eq!(
        c.model_supplied,
        BTreeMap::from([("wall_mm".to_string(), 1.)])
    );
    refused(
        prompt,
        &[
            ("frequency_ghz", 60.),
            ("substrate_eps_r", 3.),
            ("substrate_thickness_mm", 1.),
        ],
        "CHANGED_REQUESTED_VALUE",
    );
    for prompt in [
        "wall_mm=1.15.",
        "wall_mm = 1.15 mm,",
        "wall_mm=1150 um;",
        "wall_mm=5.",
        "Wall 1.15 mm!",
    ] {
        let value = if prompt.contains("=5.") { 5. } else { 1.15 };
        let c = run(prompt, &[("wall_mm", value)]);
        assert_eq!(
            c.status,
            Status::AwaitingConfirmation,
            "{prompt}: {:?}",
            c.refusals
        );
    }
    refused(
        "wall=1.15 mm",
        &[("wall_mm", 1.15)],
        "UNDECLARED_NAMED_PARAMETER",
    );
    let bare = vec![decl("wall", "mm", &[], None, None)];
    let c = confirm(&request("wall=1.15", bare.clone(), &[("wall", 1.15)])).unwrap();
    assert_eq!(codes(&c), vec!["MISSING_UNIT"]);
    let c = confirm(&request("wall=1.15 mm", bare, &[("wall", 1.15)])).unwrap();
    assert_eq!(c.status, Status::AwaitingConfirmation);
}

#[test]
fn missing_unknown_ambiguous_and_mismatched_units_refuse() {
    refused("wall 1.15", &[("wall_mm", 1.15)], "MISSING_UNIT");
    refused("frequency 60", &[("frequency_ghz", 60.)], "MISSING_UNIT");
    refused("wall 1.15 inches", &[("wall_mm", 1.15)], "MISSING_UNIT");
    refused(
        "frequency 60 mHz",
        &[("frequency_ghz", 60.)],
        "AMBIGUOUS_UNIT",
    );
    refused(
        "frequency 60 mhz",
        &[("frequency_ghz", 60.)],
        "AMBIGUOUS_UNIT",
    );
    refused(
        "impedance 50 MOhm",
        &[("reference_impedance_ohm", 50.)],
        "AMBIGUOUS_UNIT",
    );
    refused(
        "frequency 60GHzz",
        &[("frequency_ghz", 60.)],
        "UNKNOWN_UNIT",
    );
    refused(
        "frequency 60 GHzz",
        &[("frequency_ghz", 60.)],
        "UNKNOWN_UNIT",
    );
    refused("wall 1.15 mmm", &[("wall_mm", 1.15)], "UNKNOWN_UNIT");
    refused("gain 8 dB", &[("gain_dbi", 8.)], "UNIT_DIMENSION_MISMATCH");
    refused(
        "frequency 60 mm",
        &[("frequency_ghz", 60.)],
        "UNIT_DIMENSION_MISMATCH",
    );
    refused("conductivity 58e6S/m", &[], "UNKNOWN_UNIT");
}

#[test]
fn bindings_are_unique_or_refused() {
    // Only one frequency declaration: an unnamed GHz value binds to it.
    let c = run("Make a 60 GHz patch.", &[("frequency_ghz", 60.)]);
    assert_eq!(
        c.requested[0].basis,
        BindingBasis::SoleDeclarationOfDimension
    );
    // Several length declarations: an unnamed length is ambiguous.
    refused("Make it 2 mm.", &[("wall_mm", 2.)], "AMBIGUOUS_BINDING");
    refused(
        "wall and substrate thickness 0.2 mm",
        &[("wall_mm", 0.2)],
        "AMBIGUOUS_BINDING",
    );
    // A post-positioned name is used when nothing before the value names one.
    let c = run(
        "Use a 0.1 mm substrate thickness.",
        &[("substrate_thickness_mm", 0.1)],
    );
    assert_eq!(requested(&c), vec![("substrate_thickness_mm", 0.1)]);
    // The longest matching phrase wins over a contained shorter alias.
    let decls = vec![
        decl(
            "substrate_thickness_mm",
            "mm",
            &["substrate thickness"],
            None,
            None,
        ),
        decl("metal_thickness_mm", "mm", &["thickness"], None, None),
    ];
    let c = confirm(&request(
        "substrate thickness 0.1 mm",
        decls.clone(),
        &[("substrate_thickness_mm", 0.1)],
    ))
    .unwrap();
    assert_eq!(requested(&c), vec![("substrate_thickness_mm", 0.1)]);
    let c = confirm(&request(
        "thickness 0.018 mm",
        decls,
        &[("metal_thickness_mm", 0.018)],
    ))
    .unwrap();
    assert_eq!(requested(&c), vec![("metal_thickness_mm", 0.018)]);
    let decls = vec![decl("frequency_ghz", "GHz", &[], None, None)];
    let c = confirm(&request("wall 1 mm", decls, &[])).unwrap();
    assert_eq!(codes(&c), vec!["UNBOUND_QUANTITY"]);
}

#[test]
fn conflicting_and_equivalent_repeated_requests() {
    refused(
        "frequency 60 GHz and later frequency 61 GHz",
        &[("frequency_ghz", 60.)],
        "CONFLICTING_REQUEST",
    );
    let c = run(
        "frequency 60 GHz; frequency 60000 MHz",
        &[("frequency_ghz", 60.)],
    );
    assert_eq!(c.status, Status::AwaitingConfirmation, "{:?}", c.refusals);
    assert_eq!(c.requested.len(), 1);
}

#[test]
fn out_of_range_requests_and_model_values_refuse() {
    refused("wall 6 mm", &[("wall_mm", 6.)], "OUT_OF_RANGE");
    refused("beam tilt -91 deg", &[("tilt_deg", -91.)], "OUT_OF_RANGE");
    refused(
        "wall 1 mm",
        &[("wall_mm", 1.), ("frequency_ghz", 400.)],
        "MODEL_OUT_OF_RANGE",
    );
}

#[test]
fn approximate_bounding_relative_range_and_product_wording_refuse() {
    for prompt in [
        "frequency about 60 GHz",
        "frequency ~60 GHz",
        "frequency \u{2248}60 GHz",
        "wall at least 1 mm",
        "wall at most 2 mm",
        "wall < 2 mm",
        "wall up to 2 mm",
        "wall less than 2 mm",
        "do not exceed 2 mm wall",
        "wall roughly 1.2 mm",
    ] {
        refused(
            prompt,
            &[("wall_mm", 1.), ("frequency_ghz", 60.)],
            "NON_EXACT_REQUEST",
        );
    }
    refused(
        "increase the wall by 0.15 mm",
        &[("wall_mm", 1.15)],
        "RELATIVE_REQUEST",
    );
    refused("+0.15 mm wall", &[("wall_mm", 0.15)], "RELATIVE_REQUEST");
    refused("wall 10 %", &[("wall_mm", 1.)], "PERCENT_UNSUPPORTED");
    refused("wall 10%", &[("wall_mm", 1.)], "PERCENT_UNSUPPORTED");
    refused(
        "sweep 55 to 65 GHz",
        &[("frequency_ghz", 65.)],
        "RANGE_UNSUPPORTED",
    );
    refused(
        "sweep 55-65 GHz",
        &[("frequency_ghz", 65.)],
        "RANGE_UNSUPPORTED",
    );
    refused(
        "sweep 55 \u{2013} 65 GHz",
        &[("frequency_ghz", 65.)],
        "RANGE_UNSUPPORTED",
    );
    refused(
        "Sweep frequency from 55 GHz to 65 GHz.",
        &[("frequency_ghz", 65.)],
        "FROM_TO_AMBIGUOUS",
    );
    refused(
        "a 2 x 3 mm wall",
        &[("wall_mm", 3.)],
        "DIMENSION_PRODUCT_UNSUPPORTED",
    );
    refused(
        "a 2 by 3 mm wall",
        &[("wall_mm", 3.)],
        "DIMENSION_PRODUCT_UNSUPPORTED",
    );
}

#[test]
fn malformed_nonfinite_underflow_and_precision_literals_refuse() {
    refused("wall 1.2.3 mm", &[("wall_mm", 1.2)], "MALFORMED_NUMBER");
    refused("wall 1..5 mm", &[("wall_mm", 1.5)], "MALFORMED_NUMBER");
    refused("wall 1e+ mm", &[("wall_mm", 1.)], "MALFORMED_NUMBER");
    refused(
        "wall 1,5 mm",
        &[("wall_mm", 1.5)],
        "AMBIGUOUS_NUMBER_FORMAT",
    );
    refused(
        "frequency 1,000 MHz",
        &[("frequency_ghz", 1.)],
        "AMBIGUOUS_NUMBER_FORMAT",
    );
    refused("wall 1e-999 mm", &[("wall_mm", 1.)], "NUMERIC_UNDERFLOW");
    refused(
        "frequency 1e999 GHz",
        &[("frequency_ghz", 60.)],
        "INVALID_NUMBER",
    );
    refused(
        "frequency 1e999999 GHz",
        &[("frequency_ghz", 60.)],
        "INVALID_NUMBER",
    );
    refused(
        "wall 1.15000000000000000001 mm",
        &[("wall_mm", 1.15)],
        "PRECISION_EXCEEDS_BINARY64",
    );
}

#[test]
fn identifiers_counts_and_admitted_suffixes_are_not_parameter_values() {
    let c = run(
        "Use RO4003C on a 4x4 array, 3D view, 2nd revision, keep S11 and ESP32 notes.",
        &[],
    );
    assert_eq!(c.status, Status::AwaitingConfirmation, "{:?}", c.refusals);
    assert!(c.requested.is_empty());
    let unbound: Vec<_> = c
        .unbound_numbers
        .iter()
        .map(|n| n.literal.as_str())
        .collect();
    assert_eq!(unbound, vec!["4", "3", "2"]);
}

#[test]
fn model_and_declaration_faults_fail_closed() {
    refused(
        "wall 1 mm",
        &[("wall_mm", 1.), ("unknown_mm", 2.)],
        "UNDECLARED_MODEL_VALUE",
    );
    refused(
        "wall 1 mm",
        &[("wall_mm", 1.), ("gain_dbi", f64::NAN)],
        "INVALID_MODEL_VALUE",
    );
    let error =
        |decls: Vec<Declaration>| confirm(&request("wall 1 mm", decls, &[])).unwrap_err().code;
    assert_eq!(error(vec![]), "INVALID_DECLARATION");
    assert_eq!(
        error(vec![decl("f", "GHZ", &[], None, None)]),
        "INVALID_DECLARATION"
    );
    assert_eq!(
        error(vec![decl("f", "furlong", &[], None, None)]),
        "INVALID_DECLARATION"
    );
    assert_eq!(
        error(vec![decl("1f", "GHz", &[], None, None)]),
        "INVALID_DECLARATION"
    );
    assert_eq!(
        error(vec![decl("f", "GHz", &[], Some(2.), Some(1.))]),
        "INVALID_DECLARATION"
    );
    assert_eq!(
        error(vec![decl("f", "GHz", &["  "], None, None)]),
        "INVALID_DECLARATION"
    );
    assert_eq!(
        error(vec![
            decl("f", "GHz", &[], None, None),
            decl("f", "mm", &[], None, None)
        ]),
        "INVALID_DECLARATION"
    );
    let mut wrong = request("wall 1 mm", patch_tool(), &[]);
    wrong.schema = "metaclaw.intent-confirmation-request/2".into();
    assert_eq!(confirm(&wrong).unwrap_err().code, "UNSUPPORTED_SCHEMA");
    let extra = json!({"schema":REQUEST_SCHEMA,"prompt":"x","declarations":[],"model_values":{},"auto_fix":true});
    assert!(serde_json::from_value::<ConfirmationRequest>(extra).is_err());
    let long = "a".repeat(16 * 1024 + 1);
    let c = run(&long, &[]);
    assert_eq!(codes(&c), vec!["PROMPT_BOUND"]);
}

#[test]
fn admission_requires_the_exact_unaltered_payload_and_acknowledgement() {
    let c = run("wall 1.15 mm", &[("wall_mm", 1.15)]);
    let good = ack(&c);
    assert!(admit(&c, &good).is_ok());
    let mut forged = c.clone();
    forged.executable = true;
    assert_eq!(
        admit(&forged, &good).unwrap_err().code,
        "CONFIRMATION_REFUSED"
    );
    let mut forged = c.clone();
    forged.comparisons[0].model = Some(1.);
    assert_eq!(
        admit(&forged, &good).unwrap_err().code,
        "CONFIRMATION_REFUSED"
    );
    let mut forged = c.clone();
    forged.comparisons.clear();
    assert_eq!(
        admit(&forged, &good).unwrap_err().code,
        "CONFIRMATION_REFUSED"
    );
    let mut other = good.clone();
    other.prompt_bytes += 1;
    assert_eq!(
        admit(&c, &other).unwrap_err().code,
        "ACKNOWLEDGEMENT_MISMATCH"
    );
    let mut other = good.clone();
    other
        .confirmed_requested
        .insert("wall_mm".into(), f64::from_bits(1.15f64.to_bits() + 1));
    assert_eq!(
        admit(&c, &other).unwrap_err().code,
        "ACKNOWLEDGEMENT_MISMATCH"
    );
    let mut other = good.clone();
    other.confirmed_requested.clear();
    assert_eq!(
        admit(&c, &other).unwrap_err().code,
        "ACKNOWLEDGEMENT_MISMATCH"
    );
    let mut other = good;
    other.schema = "ack/0".into();
    assert_eq!(admit(&c, &other).unwrap_err().code, "UNSUPPORTED_SCHEMA");
}

#[test]
fn confirmation_is_deterministic_and_round_trips_through_its_closed_schema() {
    let prompt = "Change the wall from 1 mm to 1.15 mm at 60 GHz with 50 ohm ports.";
    let model = [
        ("wall_mm", 1.15),
        ("frequency_ghz", 60.),
        ("reference_impedance_ohm", 50.),
    ];
    let a = run(prompt, &model);
    let b = run(prompt, &model);
    assert_eq!(a, b);
    assert_eq!(a.status, Status::AwaitingConfirmation, "{:?}", a.refusals);
    let wire = serde_json::to_value(&a).unwrap();
    assert_eq!(wire["schema"], SCHEMA);
    assert_eq!(
        serde_json::from_value::<Confirmation>(wire.clone()).unwrap(),
        a
    );
    let mut extra = wire;
    extra["auto_repaired"] = json!(true);
    assert!(serde_json::from_value::<Confirmation>(extra).is_err());
}
