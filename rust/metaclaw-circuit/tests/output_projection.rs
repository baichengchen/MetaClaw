//! Public-job coverage of display-only envelope projection and its preflight.
use metaclaw_circuit::{Error, envelope, hb, job};
use num_complex::Complex64;
use serde_json::{Value, json};

const OUTPUT_LIMIT: usize = 12 * 1024 * 1024;

fn request(magnitude: f64) -> Value {
    let lattice = hb::Lattice::new(vec![1.], vec![1], 2).unwrap();
    let mut options = envelope::BandlimitedOptions::for_dimension(2);
    options.state_scales = vec![0.2 * magnitude, 3. * magnitude];
    // These are physical, deliberately nonzero guesses, not the DC solution.
    options.initial_state = Some(vec![0.21 * magnitude, 1.1 * magnitude]);
    options.relative_tolerance = 0.01;
    options.absolute_tolerance = 1e-7;
    options.tail_relative_tolerance = 0.01;
    options.aft_relative_tolerance = 0.01;
    options.harmonic_relative_tolerance = 0.01;
    json!({
        "schema":"metaclaw.circuit-request/1",
        "network":{"node_count":2,"elements":[
            {"kind":"resistor","positive":0,"negative":null,"ohms":1.},
            {"kind":"capacitor","positive":0,"negative":null,"farads":0.01},
            {"kind":"resistor","positive":1,"negative":null,"ohms":2.},
            {"kind":"capacitor","positive":1,"negative":null,"farads":0.02}
        ]},
        "em":null,
        "state_scales":options.state_scales,
        "equation_scales":[0.1 * magnitude,0.007 * magnitude],
        "analysis":{
            "kind":"bandlimited_envelope","lattice":lattice,
            "drive":{"dimension":2,"slow_fundamental_hz":0.02,"terms":[
                {"equation":0,"carrier_mode":[0],"slow_order":0,"value":{"re":0.37 * magnitude,"im":0.}},
                {"equation":1,"carrier_mode":[0],"slow_order":0,"value":{"re":0.64 * magnitude,"im":0.}},
                {"equation":0,"carrier_mode":[1],"slow_order":0,"value":{"re":0.05 * magnitude,"im":0.}},
                {"equation":0,"carrier_mode":[1],"slow_order":1,"value":{"re":0.005 * magnitude,"im":0.}},
                {"equation":1,"carrier_mode":[1],"slow_order":0,"value":{"re":0.02 * magnitude,"im":0.}},
                {"equation":1,"carrier_mode":[1],"slow_order":-1,"value":{"re":0.0015 * magnitude,"im":0.}}
            ]},
            "options":options,
            "output":{"state_indices":[1,0],"maximum_saved_intervals":17}
        }
    })
}

fn execute(request: Value) -> Result<Value, Error> {
    job::execute(serde_json::from_value(request).unwrap())
}

fn coefficient(sample: &Value, preview_row: usize, mode: usize, magnitude: f64) -> Complex64 {
    let value = &sample["physical_coefficient_rows"][preview_row][mode];
    Complex64::new(value["re"].as_f64().unwrap(), value["im"].as_f64().unwrap()) / magnitude
}

#[test]
fn projected_envelope_preserves_physical_rows_seed_and_all_four_numerical_runs() {
    // Both exponent extremes have ordinary normalized equations. They exercise
    // real JSON exponent formatting and physical-unit conversion, not a toy
    // serializer detached from a computed numerical result.
    for magnitude in [1., 1e-250, 1e250] {
        let result = execute(request(magnitude)).unwrap();
        let projected = &result["result"]["output_projection"];
        assert_eq!(projected["schema"], "metaclaw.envelope-period-preview/1");
        assert_eq!(projected["completed"], true);
        assert_eq!(projected["selected_state_indices"], json!([1, 0]));
        for flag in [
            "full_history_in_response",
            "preview_is_full_analysis_state",
            "interpolation_error_bounded",
            "scientific_reconstruction_admitted",
        ] {
            assert_eq!(projected[flag], false, "{flag}");
        }
        assert_eq!(
            projected["all_state_numerical_gates_completed_before_projection"],
            true
        );
        assert!(result["result"].get("numerical").is_none());
        assert!(result["result"].get("physical_points").is_none());
        let runs = projected["runs"].as_array().unwrap();
        assert_eq!(runs.len(), 4);
        for run in runs {
            assert_eq!(run["executed"], true);
            assert_eq!(run["completed"], true);
            assert_eq!(run["initial_hb"]["completed"], true);
            assert_eq!(run["initial_hb"]["spectrum_values_in_response"], false);
            assert!(run["saved_slow_points_in_analysis"].as_u64().unwrap() > 18);
        }
        let preview = &projected["accepted_period_preview"];
        assert_eq!(
            preview["row_map"],
            json!([
                {"preview_row":0,"full_state_index":1},
                {"preview_row":1,"full_state_index":0}
            ])
        );
        assert_eq!(preview["full_period_intervals"], 128);
        assert_eq!(preview["saved_intervals"], 17);
        assert_eq!(preview["decimated"], true);
        let modes = preview["fast_modes"].as_array().unwrap();
        let dc = modes.iter().position(|m| *m == json!([0])).unwrap();
        let carrier = modes.iter().position(|m| *m == json!([1])).unwrap();
        let samples = preview["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 18);
        let start = preview["period_start_time_s"].as_f64().unwrap();
        let period = preview["period_duration_s"].as_f64().unwrap();
        for (index, sample) in samples.iter().enumerate() {
            let phase = index * 128 / 17;
            assert_eq!(sample["interval_index_within_full_period"], phase);
            let time = sample["time_s"].as_f64().unwrap();
            assert!((time - start - phase as f64 * period / 128.).abs() < 1e-12);
            for (preview_row, dc_voltage, conductance, capacitance, main, side, order) in [
                (0, 1.28, 0.5, 0.02, 0.02, 0.0015, -1.),
                (1, 0.37, 1., 0.01, 0.05, 0.005, 1.),
            ] {
                assert!(
                    (coefficient(sample, preview_row, dc, magnitude).re - dc_voltage).abs() < 1e-10
                );
                let expected = Complex64::new(main, 0.)
                    / Complex64::new(conductance, std::f64::consts::TAU * capacitance)
                    + Complex64::from_polar(side, std::f64::consts::TAU * 0.02 * order * time)
                        / Complex64::new(
                            conductance,
                            std::f64::consts::TAU * (1. + 0.02 * order) * capacitance,
                        );
                assert!(
                    (coefficient(sample, preview_row, carrier, magnitude) - expected).norm() < 1e-4
                );
            }
        }
        let bytes = serde_json::to_vec_pretty(&result).unwrap();
        assert!(bytes.len() < OUTPUT_LIMIT);
        let replay: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(replay, result);
    }
}

#[test]
fn projection_budget_is_checked_before_any_initial_bias_or_envelope_computation() {
    let mut admitted = request(1.);
    // At 2 rows, 211 accepted modes and 129 points this is immediately below
    // the conservative 12 MiB limit. An invalid seed proves admission reached
    // the following validation without doing any large-grid physics.
    admitted["analysis"]["lattice"]["orders"] = json!([52]);
    admitted["analysis"]["output"]["maximum_saved_intervals"] = json!(128);
    admitted["analysis"]["options"]["initial_state"] = json!([]);
    assert!(matches!(execute(admitted.clone()), Err(Error::Dimension)));
    // The next independent harmonic-refinement grid has 215 modes. Refusal
    // must precede that same malformed seed and avoid the expensive solve.
    admitted["analysis"]["lattice"]["orders"] = json!([53]);
    assert!(matches!(execute(admitted), Err(Error::Budget)));
    for projection in [
        json!({"state_indices":[0,0]}),
        json!({"state_indices":[2]}),
        json!({"maximum_saved_intervals":0}),
        json!({"maximum_saved_intervals":65537}),
    ] {
        let mut invalid = request(1.);
        invalid["analysis"]["output"] = projection;
        assert!(execute(invalid).is_err());
    }
    assert_eq!(job::EnvelopeOutput::default().maximum_saved_intervals, 128);
    let defaults: job::EnvelopeOutput = serde_json::from_value(json!({})).unwrap();
    assert!(defaults.state_indices.is_empty());
    assert_eq!(defaults.maximum_saved_intervals, 128);
}

#[test]
fn failed_envelope_gates_return_compact_four_run_work_without_an_accepted_preview() {
    let mut invalid = request(1.);
    invalid["analysis"]["options"]["relative_tolerance"] = json!(1e-12);
    invalid["analysis"]["options"]["absolute_tolerance"] = json!(1e-14);
    let Error::AnalysisFailure { receipt, .. } = execute(invalid).unwrap_err() else {
        panic!("missing failed numerical gate receipt")
    };
    assert_eq!(receipt["completed"], false);
    assert_eq!(receipt["full_history_in_response"], false);
    assert!(receipt["accepted_period_preview"].is_null());
    assert_eq!(receipt["runs"].as_array().unwrap().len(), 4);
    assert!(
        receipt["runs"][0]["saved_slow_points_in_analysis"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(serde_json::to_vec_pretty(&receipt).unwrap().len() < OUTPUT_LIMIT);
}

#[test]
fn physical_initial_seed_is_applied_once_before_a_bounded_nonlinear_device_dc_solve() {
    let lattice = hb::Lattice::new(vec![1.], vec![1], 2).unwrap();
    let mut options = envelope::BandlimitedOptions::for_dimension(1);
    options.state_scales = vec![0.2];
    options.initial_state = Some(vec![0.4]);
    options.relative_tolerance = 0.01;
    options.tail_relative_tolerance = 0.01;
    options.aft_relative_tolerance = 0.01;
    options.harmonic_relative_tolerance = 0.01;
    let mut input = json!({
        "schema":"metaclaw.circuit-request/1",
        "network":{"node_count":1,"elements":[
            {"kind":"resistor","positive":0,"negative":null,"ohms":1000.},
            {"kind":"diode","positive":0,"negative":null,"saturation_a":1e-12,
             "ideality":1.,"temperature_k":300.15,"junction_farads":1e-6,"transit_s":1e-9,
             "admitted_voltage_v":[0.1,0.8]}
        ]},
        "em":null,"state_scales":[0.2],"equation_scales":[0.001],
        "analysis":{"kind":"bandlimited_envelope","lattice":lattice,
            "drive":{"dimension":1,"slow_fundamental_hz":0.02,"terms":[
                {"equation":0,"carrier_mode":[0],"slow_order":0,"value":{"re":0.00041,"im":0.}},
                {"equation":0,"carrier_mode":[1],"slow_order":0,"value":{"re":1e-7,"im":0.}},
                {"equation":0,"carrier_mode":[1],"slow_order":1,"value":{"re":1e-8,"im":0.}}
            ]},"options":options,"output":{"maximum_saved_intervals":1}}
    });
    // A zero/ignored guess, an unscaled .4 model-coordinate guess (.08V),
    // or a twice-scaled guess (2V) all violate the original .1.. .8V domain.
    // Only the once-converted physical .4V seed reaches the actual DC solve.
    let result = execute(input.clone()).unwrap();
    let preview = &result["result"]["output_projection"]["accepted_period_preview"];
    let dc = preview["fast_modes"]
        .as_array()
        .unwrap()
        .iter()
        .position(|m| *m == json!([0]))
        .unwrap();
    let voltage = preview["samples"][0]["physical_coefficient_rows"][0][dc]["re"]
        .as_f64()
        .unwrap();
    assert!((0.39..0.42).contains(&voltage));
    input["analysis"]["options"]["initial_state"] = json!([0.]);
    assert!(execute(input).is_err());
}
