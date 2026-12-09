//! Synthetic source-consumer contracts; no native completion is inferred.
use super::*;
fn fixture() -> Value {
    let floor = 2. * f64::from(f32::EPSILON).powi(2) * 0.15;
    let design = balanced_loss_sources(0.1, 0.2, floor).unwrap();
    let middle = (0.1 + design.beta * design.beta * 0.2) / (1. + design.beta * design.beta);
    let m = BalancedLossMeasurements {
        common_w: 0.1,
        differential_w: 0.2,
        real_plus_w: middle,
        real_minus_w: middle,
        imaginary_plus_w: middle,
        imaginary_minus_w: middle,
    };
    let controls = FieldLossControls {
        reference_ohms: [50., 50.],
        temperature_k: 300.,
        minimum_resolved_direct_loss_w: floor,
        maximum_voltage_basis_condition: 1e8,
        maximum_relative_solve_residual: 1e-10,
    };
    let basis = vec![
        Fourier {
            re: 50_f64.sqrt(),
            im: 0.,
        },
        Fourier::default(),
        Fourier::default(),
        Fourier {
            re: 50_f64.sqrt(),
            im: 0.,
        },
    ];
    let mut historical =
        serde_json::to_value(field_loss_thermal_reference(&m, &basis, &controls).unwrap()).unwrap();
    historical
        .as_object_mut()
        .unwrap()
        .remove("six_power_consistency");
    let powers = [
        0.15,
        0.15,
        m.common_w,
        m.differential_w,
        m.real_plus_w,
        m.real_minus_w,
        m.imaginary_plus_w,
        m.imaginary_minus_w,
    ];
    let roles = [
        "P1_only",
        "P2_only",
        "common",
        "differential",
        "real_plus",
        "real_minus",
        "imaginary_plus",
        "imaginary_minus",
    ];
    let mut patterns = serde_json::Map::new();
    for (index, role) in roles.into_iter().enumerate() {
        let p = powers[index];
        let drive = design
            .drives
            .iter()
            .find(|v| v.role == role)
            .map(|v| serde_json::to_value(v).unwrap())
            .unwrap_or(Value::Null);
        patterns.insert(role.into(),json!({"raw":{"source":{"verified":true,"rust_drive":drive},"conductor_losses":[
            {"node":"inner_conductor","raw_scalar":format!("{}W",p/2.)},
            {"node":"outer_conductor","raw_scalar":format!("{}W",p/2.)}]},"loss":{"total_loss_w":p},
            "calibration":{"numerical_calibration_accepted":true,"voltage_rms_fine_v":if role=="differential"{vec![basis[1],basis[3]]}else{vec![basis[0],basis[2]]}}}));
    }
    let rows = [1e8,2e9,4e9,6e9,8e9,10e9,12e9,14e9].map(|f|json!({"frequency_hz":f,
        "all_source_calibrations_accepted":true,"measurements":patterns,"thermal_reference":historical}));
    json!({"schema":"metaclaw.coax-native-field-loss-reference/1","all_eight_frequencies_complete":true,
        "native_analysis_performed":false,"source_restored_before_save":{"verified":true},"forbidden_operation_attempts":[],
        "rows":rows})
}
#[test]
fn new_proof_preserves_every_old_field_without_modifying_original_json() {
    let input = fixture();
    let before = serde_json::to_vec(&input).unwrap();
    let result = requalify_closed_reference(input.clone()).unwrap();
    assert_eq!(
        result["schema"],
        "metaclaw.closed-coax-loss-reference-requalification/2"
    );
    assert_eq!(result["accepted"], true);
    assert_eq!(result["rows"].as_array().unwrap().len(), 8);
    for row in result["rows"].as_array().unwrap() {
        assert_eq!(row["all_historical_fields_unchanged"], true);
        assert_eq!(row["six_power_consistency"]["relative_limit"], 0.001);
        assert_eq!(row["six_power_consistency"]["native_null_authority"], false);
    }
    assert_eq!(serde_json::to_vec(&input).unwrap(), before);
    assert!(replay_closed_reference(input).is_err()); // Legacy exact-object contract remains strict.
}
#[test]
fn old_operator_extra_key_wrong_actual_phase_and_bad_power_are_retained_row_refusals() {
    let mut input = fixture();
    input["rows"][0]["thermal_reference"]["q_common_differential"][0]["re"] = json!(0.101);
    input["rows"][1]["thermal_reference"]["foreign_field"] = json!(true);
    input["rows"][2]["measurements"]["real_plus"]["raw"]["source"]["rust_drive"]["port_phases_deg"]
        [0] = json!(90.);
    for role in [
        "real_plus",
        "real_minus",
        "imaginary_plus",
        "imaginary_minus",
    ] {
        input["rows"][3]["thermal_reference"]["measurements"][format!("{role}_w")] = json!(0.01);
        let p = &mut input["rows"][3]["measurements"][role];
        p["loss"]["total_loss_w"] = json!(0.01);
        for part in [0, 1] {
            p["raw"]["conductor_losses"][part]["raw_scalar"] = json!("0.005W");
        }
    }
    let result = requalify_closed_reference(input).unwrap();
    assert_eq!(result["accepted"], false);
    assert_eq!(result["all_eight_rows_processed"], true);
    for index in 0..4 {
        assert_eq!(result["rows"][index]["new_coherent_gate_accepted"], false);
        assert!(result["rows"][index]["refusal"].is_string());
    }
    for index in 4..8 {
        assert_eq!(result["rows"][index]["new_coherent_gate_accepted"], true);
    }
    assert!(
        result["rows"][3]["refusal"]
            .as_str()
            .unwrap()
            .contains("six-power")
    );
}
