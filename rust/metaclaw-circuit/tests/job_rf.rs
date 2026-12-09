use metaclaw_circuit::TimeSource;
use metaclaw_circuit::{hb, job, periodic};
use num_complex::Complex64;

#[test]
fn physical_c2_rf_turn_on_preserves_dc_lands_breakpoints_and_matches_independent_convolution() {
    let waveform = job::Waveform {
        dc: vec![0.001],
        cosines: vec![job::Cosine {
            equation: 0,
            frequency_hz: 1000.,
            peak: 0.0002,
            phase_rad: 0.3,
        }],
        rf_turn_on: Some(job::RfTurnOn {
            start_s: 0.00025,
            duration_s: 0.001,
        }),
    };
    let ramp = waveform.rf_turn_on.as_ref().unwrap();
    for (s, expected) in [
        (0., 0.),
        (0.25, 0.103515625),
        (0.5, 0.5),
        (0.75, 0.896484375),
        (1., 1.),
    ] {
        assert!(
            (ramp.amplitude(ramp.start_s + s * ramp.duration_s).unwrap() - expected).abs() < 1e-14
        );
    }
    let mut initial = [0.];
    waveform.value(0., &mut initial).unwrap();
    assert_eq!(initial[0], 0.001);
    let mut options = metaclaw_circuit::adaptive::Options::for_dimension(1);
    options.absolute_state_tolerances = vec![1e-8];
    options.relative_tolerance = 1e-7;
    options.initial_step_s = 1e-6;
    options.maximum_step_s = 1e-5;
    options.minimum_step_s = 1e-12;
    let request = json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":1000.},{"kind":"capacitor","positive":0,"negative":null,"farads":1e-6}]},"state_scales":[0.2],"equation_scales":[0.001],"em":null,"analysis":{"kind":"adaptive_transient","source":waveform,"initial":[1.],"duration_s":0.003,"options":options}});
    let result = job::execute(serde_json::from_value(request).unwrap()).unwrap();
    let points = result["result"]["physical_points"].as_array().unwrap();
    for boundary in [ramp.start_s, ramp.start_s + ramp.duration_s] {
        assert!(
            points
                .iter()
                .any(|p| p["time_s"].as_f64().unwrap() == boundary)
        );
    }
    // Independent Simpson quadrature of the exact scalar RC convolution.
    let end = 0.003;
    let n = 65536;
    let h = end / n as f64;
    let mut integral = 0.;
    for i in 0..=n {
        let time = i as f64 * h;
        let mut source = [0.];
        waveform.value(time, &mut source).unwrap();
        let weight = if i == 0 || i == n {
            1.
        } else if i % 2 == 0 {
            2.
        } else {
            4.
        };
        integral += weight * ((-(end - time) / 0.001).exp() * source[0] / 1e-6);
    }
    let exact = (-end / 0.001f64).exp() + integral * h / 3.;
    let actual = points.last().unwrap()["state"][0].as_f64().unwrap();
    assert!((actual - exact).abs() < 2e-6);
    let mut p = periodic_request(1.);
    p["analysis"]["request"]["source"] = serde_json::to_value(waveform).unwrap();
    assert!(job::execute(serde_json::from_value(p).unwrap()).is_err());
}
use serde_json::json;

fn periodic_request(scale: f64) -> serde_json::Value {
    let mut options = periodic::ShootingOptions::with_scales(vec![scale]);
    options.time.equation_scales = vec![0.001];
    options.time.newton.absolute_tolerance = 1e-11;
    options.time.newton.relative_tolerance = 1e-10;
    options.closure_tolerance = 1e-8;
    options.continuation_tolerance = 1e-7;
    json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":1000.},{"kind":"capacitor","positive":0,"negative":null,"farads":1e-6}]},"em":null,"state_scales":[scale],"equation_scales":[0.001],"analysis":{"kind":"periodic_rf","request":{
        "source":{"dc":[0.001],"cosines":[{"equation":0,"frequency_hz":1000.,"peak":0.0002,"phase_rad":0.3}]},"initial":[1.],"period_s":0.001,"steps_per_period":128,"options":options,
        "probes":[{"offset_hz":133.,"excitation":[{"re":0.001,"im":0.}],"output_orders":[-1,0,1]}],
        "noise":{"passive_temperature_k":300.,"em_temperature_k":300.,"offsets_hz":[133.],"input_orders":[0],"refined_input_orders":[-1,0,1],"output_orders":[0],"absolute_scaled_psd_floor":1e-30},
        "state_refinement_tolerance":0.01,"response_refinement_tolerance":0.01,"noise_refinement_tolerance":0.01,"absolute_scaled_response_floor":1e-7
    }}})
}
#[test]
fn refined_mixing_job_observes_real_im3_against_independent_cubic_perturbation() {
    let options = hb::AcceleratedOptions {
        newton: metaclaw_circuit::numerics::NewtonOptions {
            absolute_tolerance: 1e-13,
            relative_tolerance: 0.,
            ..Default::default()
        },
        ..Default::default()
    };
    let lattice =
        hb::Lattice::new_accelerated(vec![1., 15. / 14.], vec![3, 3], 3, &options.limits).unwrap();
    let request = json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":2,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":50.},{"kind":"resistor","positive":0,"negative":1,"ohms":25.},{"kind":"resistor","positive":1,"negative":null,"ohms":50.},{"kind":"cubic_resistor","positive":1,"negative":null,"linear_s":0.01,"cubic_a_v3":0.1},{"kind":"capacitor","positive":0,"negative":null,"farads":0.001},{"kind":"capacitor","positive":1,"negative":null,"farads":0.001}]},"state_scales":[1.,1.],"equation_scales":[0.01,0.01],"em":null,"analysis":{"kind":"hb_refined","lattice":lattice,"source":[{"equation":0,"mode":[1,0],"re":0.0001,"im":0.},{"equation":0,"mode":[0,1],"re":0.0001,"im":0.}],"initial_physical_state":[0.,0.],"options":options,"aft_tolerance":1e-7,"harmonic_tolerance":1e-6,"require_model_limits":false,"observations":[{"port":{"positive":1,"negative":null},"modes":[[1,0],[0,1],[2,-1],[-1,2]],"relative_tolerance":0.001,"absolute_tolerance_v":1e-12}]}});
    let result = job::execute(serde_json::from_value(request).unwrap()).unwrap();
    let lattice: hb::Lattice =
        serde_json::from_value(result["result"]["numerical"]["lattice"].clone()).unwrap();
    let spectrum: hb::Spectrum =
        serde_json::from_value(result["result"]["physical_state_spectrum"].clone()).unwrap();
    let admittance = |f: f64| {
        let y00 = Complex64::new(0.06, std::f64::consts::TAU * f * 0.001);
        let y11 = Complex64::new(0.07, std::f64::consts::TAU * f * 0.001);
        (y00, y00 * y11 - 0.04 * 0.04)
    };
    let out = |f: f64| Complex64::new(0.04 * 0.0001, 0.) / admittance(f).1;
    for (mode, f1, f2) in [(vec![2, -1], 1., 15. / 14.), (vec![-1, 2], 15. / 14., 1.)] {
        let f = 2. * f1 - f2;
        let (y00, det) = admittance(f);
        let expected = -3. * 0.1 * out(f1) * out(f1) * out(f2).conj() * y00 / det;
        let actual = Complex64::from(
            spectrum
                .get_accelerated(&lattice, &hb::AcceleratedLimits::default(), 1, &mode)
                .unwrap(),
        );
        assert!(actual.norm() > 1e-10);
        assert!((actual / expected - 1.).norm() < 0.001);
    }
    assert_eq!(result["result"]["observations"]["accepted"], true);
}
#[test]
fn real_json_periodic_rf_preserves_physical_pac_and_two_sided_noise_under_scaling() {
    for scale in [1., 0.1] {
        let result =
            job::execute(serde_json::from_value(periodic_request(scale)).unwrap()).unwrap();
        let result = &result["result"];
        assert_eq!(result["orbits"].as_array().unwrap().len(), 3);
        let actual = &result["probes"][0]["responses"][2]["physical_sideband_states"][1][0];
        let actual = Complex64::new(
            actual["re"].as_f64().unwrap(),
            actual["im"].as_f64().unwrap(),
        );
        let expected =
            Complex64::new(0.001, 0.) / Complex64::new(0.001, std::f64::consts::TAU * 133. * 1e-6);
        assert!((actual / expected - 1.).norm() < 2e-5);
        let psd = result["noise"]["records"][2]["covariance"][0][0]["re"]
            .as_f64()
            .unwrap();
        let expected = 2. * 1.380649e-23 * 300. * 0.001
            / Complex64::new(0.001, std::f64::consts::TAU * 133. * 1e-6).norm_sqr();
        assert!((psd / expected - 1.).abs() < 4e-5);
        assert_eq!(result["noise"]["omitted_sideband_error_bounded"], false);
    }
}
#[test]
fn periodic_worker_refuses_misbound_scales_unexpanded_noise_and_unresolved_grid() {
    let mut request = periodic_request(1.);
    request["analysis"]["request"]["options"]["state_scales"] = json!([2.]);
    assert!(job::execute(serde_json::from_value(request).unwrap()).is_err());
    let mut request = periodic_request(1.);
    request["analysis"]["request"]["noise"]["refined_input_orders"] = json!([0]);
    assert!(job::execute(serde_json::from_value(request).unwrap()).is_err());
    let mut request = periodic_request(1.);
    request["analysis"]["request"]["steps_per_period"] = json!(8);
    request["analysis"]["request"]["state_refinement_tolerance"] = json!(1e-10);
    let failure = job::execute(serde_json::from_value(request).unwrap()).unwrap_err();
    let metaclaw_circuit::Error::AnalysisFailure { receipt, .. } = failure else {
        panic!("missing numerical failure receipt")
    };
    assert_eq!(receipt["partial"]["orbits"].as_array().unwrap().len(), 3);
}
#[test]
fn projected_periodic_worker_keeps_full_numerical_gates_and_labels_display_samples() {
    let full = job::execute(serde_json::from_value(periodic_request(0.1)).unwrap()).unwrap();
    let mut request = periodic_request(0.1);
    request["analysis"]["request"]["output"] =
        json!({"state_indices":[0],"maximum_saved_intervals":16});
    let projected = job::execute(serde_json::from_value(request.clone()).unwrap()).unwrap();
    let result = &projected["result"];
    let preview = &result["output_projection"];
    assert!(result.get("orbits").is_none());
    assert_eq!(preview["preview_is_full_periodic_orbit"], false);
    assert_eq!(preview["full_history_in_response"], false);
    assert_eq!(preview["orbit_summaries"].as_array().unwrap().len(), 3);
    assert_eq!(preview["finest_grid_preview"]["full_period_intervals"], 512);
    assert_eq!(
        preview["finest_grid_preview"]["samples"]
            .as_array()
            .unwrap()
            .len(),
        17
    );
    assert_eq!(
        result["state_refinement_indicators"],
        full["result"]["state_refinement_indicators"]
    );
    assert_eq!(result["noise"], full["result"]["noise"]);
    request["analysis"]["request"]["state_refinement_tolerance"] = json!(1e-14);
    let failure = job::execute(serde_json::from_value(request).unwrap()).unwrap_err();
    let metaclaw_circuit::Error::AnalysisFailure { receipt, .. } = failure else {
        panic!("missing complete failed-gate receipt")
    };
    assert_eq!(
        receipt["partial"]["output_projection"]["orbit_summaries"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert!(receipt["partial"].get("orbits").is_none());
}
#[test]
fn real_json_bandlimited_envelope_retains_four_actual_runs_and_physical_spectra() {
    let lattice = hb::Lattice::new(vec![1.], vec![1], 2).unwrap();
    let mut options = metaclaw_circuit::envelope::BandlimitedOptions::for_dimension(1);
    options.state_scales = vec![0.2];
    options.relative_tolerance = 0.01;
    options.absolute_tolerance = 1e-7;
    options.tail_relative_tolerance = 0.01;
    options.aft_relative_tolerance = 0.01;
    options.harmonic_relative_tolerance = 0.01;
    let request = json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":1.},{"kind":"capacitor","positive":0,"negative":null,"farads":0.01}]},"em":null,"state_scales":[0.2],"equation_scales":[0.1],"analysis":{"kind":"bandlimited_envelope","lattice":lattice,"drive":{"dimension":1,"slow_fundamental_hz":0.02,"terms":[{"equation":0,"carrier_mode":[1],"slow_order":0,"value":{"re":0.05,"im":0.}},{"equation":0,"carrier_mode":[1],"slow_order":1,"value":{"re":0.005,"im":0.}}]},"options":options}});
    let result = job::execute(serde_json::from_value(request).unwrap()).unwrap();
    let numerical = &result["result"]["numerical"];
    assert_eq!(numerical["completed"], true);
    for key in ["coarse", "refined", "aft_refined", "order_refined"] {
        assert_eq!(numerical[key]["completed"], true);
    }
    let points = result["result"]["physical_points"].as_array().unwrap();
    let point = points.last().unwrap();
    let time = point["time_s"].as_f64().unwrap();
    let accepted: hb::Lattice =
        serde_json::from_value(result["result"]["accepted_lattice"].clone()).unwrap();
    let spectrum: hb::Spectrum = serde_json::from_value(point["spectrum"].clone()).unwrap();
    let value = Complex64::from(spectrum.get(&accepted, 0, &[1]).unwrap());
    // Analytic response to the two distinct physical sideband frequencies.
    let expected = Complex64::new(0.05, 0.) / Complex64::new(1., std::f64::consts::TAU * 1. * 0.01)
        + Complex64::from_polar(0.005, std::f64::consts::TAU * 0.02 * time)
            / Complex64::new(1., std::f64::consts::TAU * 1.02 * 0.01);
    assert!((value - expected).norm() < 1e-4);
}
