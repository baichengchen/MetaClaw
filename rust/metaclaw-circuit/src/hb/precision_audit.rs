//! Explicit ignored fixed-iterate audit. Private fixture paths are environment
//! inputs, never production defaults. No Newton or rootfinding is called.
use super::*;
use crate::{
    devices::vbic::standard::irbp_precision_observer as observe,
    job::{Analysis, Request},
    network::{Element, ScaledModel},
};
use serde_json::{Value, json};

fn compensated(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0_f64, 0_f64);
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}
fn complex_wire(value: Complex64) -> Value {
    json!({"re":value.re,"im":value.im})
}
fn selected_direct(values: &[f64], mode: i32) -> Complex64 {
    let angle = -std::f64::consts::TAU * f64::from(mode) / values.len() as f64;
    Complex64::new(
        compensated(
            values
                .iter()
                .enumerate()
                .map(|(t, v)| v * (angle * t as f64).cos()),
        ),
        compensated(
            values
                .iter()
                .enumerate()
                .map(|(t, v)| v * (angle * t as f64).sin()),
        ),
    ) / values.len() as f64
}
fn row_norm(values: &[f64], row: usize, h: usize) -> f64 {
    norm(&values[row * h..(row + 1) * h])
}

#[test]
#[ignore = "explicit private saved-iterate fixture and output paths required; no solver"]
fn fixed_state_irbp_audit() {
    let input = std::env::var("METACLAW_IRBP_AUDIT_INPUT").expect("explicit input fixture");
    let failure = std::env::var("METACLAW_IRBP_AUDIT_FAILURE").expect("explicit failure fixture");
    let output = std::env::var("METACLAW_IRBP_AUDIT_OUTPUT").expect("explicit audit output");
    let request: Request = serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    let failed: Value = serde_json::from_slice(&std::fs::read(&failure).unwrap()).unwrap();
    let last = failed["numerical_receipt"]["reports"]
        .as_array()
        .unwrap()
        .last()
        .unwrap();
    let capture: super::super::LineSearchFailureSnapshot =
        serde_json::from_value(last["line_search_failure"]["snapshot"].clone()).unwrap();
    assert!(!capture.qualification_claim);
    assert!(capture.true_residual_norm > capture.required_residual_norm);
    assert_eq!(capture.required_residual_norm, 1e-11);
    assert_eq!(capture.lattice.orders, [511]);
    assert_eq!(capture.lattice.oversample, 4);
    assert_eq!(capture.lattice.fundamentals_hz, [2e6]);
    assert!(request.em.is_none());
    let Analysis::HbRefined {
        options, source, ..
    } = &request.analysis
    else {
        panic!("HbRefined fixture required")
    };
    let network = request.network.clone();
    let cores: Vec<_> = network
        .elements
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            if let Element::StandardVbic { parameters, .. } = e {
                Some((i, parameters))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(cores.len(), 1);
    assert_eq!(network.internal_state_range(cores[0].0).unwrap(), 19..29);
    let audit = cores[0].1.parameter_audit().unwrap();
    let parameter = |name: &str| audit.iter().find(|p| p.name == name).unwrap().resolved;
    assert_eq!(parameter("RBP"), 0.001);
    assert_eq!(parameter("XRBP"), 0.);
    let n = network.dimension();
    assert_eq!(n, 33);
    let engine = Engine::new(&capture.lattice, options, n).unwrap();
    let (h, samples, cx, bp) = (engine.layout.modes.len(), engine.layout.samples, 19, 24);
    assert_eq!((h, samples), (1023, 4092));
    assert_eq!(request.state_scales[cx], 1.);
    assert_eq!(request.state_scales[bp], 1.);
    assert_eq!(request.equation_scales[cx], 0.05);
    assert_eq!(request.equation_scales[bp], 0.05);
    let model = ScaledModel {
        model: network.clone(),
        state_scales: request.state_scales.clone(),
        equation_scales: request.equation_scales.clone(),
    };
    model.validate().unwrap();
    let packed = engine.pack(&capture.state_spectrum);
    let mut forcing = Spectrum::zeros_accelerated(n, &capture.lattice, &options.limits).unwrap();
    for term in source {
        forcing
            .set_accelerated(
                &capture.lattice,
                &options.limits,
                term.equation,
                &term.mode,
                Fourier {
                    re: term.re / request.equation_scales[term.equation],
                    im: term.im / request.equation_scales[term.equation],
                },
            )
            .unwrap();
    }
    // These are evaluations at one fixed iterate, not nonlinear solve attempts.
    let residual = engine
        .residual(&model, &forcing, &packed, capture.source_amplitude, None)
        .unwrap();
    let repeated = engine
        .residual(&model, &forcing, &packed, capture.source_amplitude, None)
        .unwrap();
    assert_eq!(
        residual, repeated,
        "same fixed-state evaluation must be deterministic"
    );
    let captured_delta = residual
        .iter()
        .zip(&capture.packed_equation_residual)
        .map(|(a, b)| (a - b).abs())
        .fold(0_f64, f64::max);
    let waveform = engine.waveform(n, &packed).unwrap();
    let coefficients: Vec<_> = (0..h)
        .map(|k| {
            Complex64::from(capture.state_spectrum.coefficients[bp * h + k])
                - Complex64::from(capture.state_spectrum.coefficients[cx * h + k])
        })
        .collect();
    let difference = engine.synthesize(&coefficients, 1).unwrap();
    let mut physical = vec![0.; n];
    let mut current = vec![0.; n];
    let mut actual_current_rows = vec![0.; 2 * samples];
    observe::begin();
    for t in 0..samples {
        for s in 0..n {
            physical[s] = waveform[s * samples + t] * request.state_scales[s];
        }
        network.current(&physical, &mut current).unwrap();
        actual_current_rows[t] = current[cx];
        actual_current_rows[samples + t] = current[bp];
    }
    let primitives = observe::take();
    assert_eq!(primitives.len(), samples);
    let mut actual = Vec::with_capacity(samples);
    let mut stable_sample = Vec::with_capacity(samples);
    let mut remainder = Vec::with_capacity(samples);
    let mut sample_rows = Vec::with_capacity(samples);
    for (t, p) in primitives.iter().enumerate() {
        assert_eq!(p.rbp_ohm, 0.001);
        assert_eq!(p.irbp_a, (p.bp_v - p.cx_v) * p.qbp / p.rbp_ohm);
        let nonlinear = difference[t] * (p.qbp - 1.) / p.rbp_ohm;
        let sample_current = difference[t] * p.qbp / p.rbp_ohm;
        actual.push(p.irbp_a);
        stable_sample.push(sample_current);
        remainder.push(nonlinear);
        sample_rows.push(
            json!({"index":t,"primitive":p,"direct_difference_v":difference[t],
            "separate_synthesis_difference_v":p.bp_v-p.cx_v,
            "difference_error_v":p.bp_v-p.cx_v-difference[t],
            "direct_difference_current_a":sample_current,"direct_nonlinear_remainder_a":nonlinear,
            "actual_full_network_CX_current_a":actual_current_rows[t],
            "actual_full_network_BP_current_a":actual_current_rows[samples+t]}),
        );
    }
    let actual_projected = engine.project(&actual, 1).unwrap();
    let stable_projected = engine.project(&stable_sample, 1).unwrap();
    let remainder_projected = engine.project(&remainder, 1).unwrap();
    let split: Vec<_> = coefficients
        .iter()
        .zip(&remainder_projected)
        .map(|(v, r)| *v / 0.001 + r)
        .collect();
    let mut correction = vec![Complex64::default(); n * h];
    for k in 0..h {
        let delta = split[k] - actual_projected[k];
        correction[cx * h + k] = -delta / request.equation_scales[cx];
        correction[bp * h + k] = delta / request.equation_scales[bp];
    }
    let packed_correction = engine.pack_complex(n, &correction).unwrap();
    let counterfactual: Vec<_> = residual
        .iter()
        .zip(&packed_correction)
        .map(|(r, d)| r + d)
        .collect();
    let modes = [0, 1, 2, 3, 19, 63, 127, 255, 511];
    let mut mode_rows = Vec::new();
    for mode in modes {
        let k = engine
            .layout
            .modes
            .iter()
            .position(|v| v == &[mode])
            .unwrap();
        let direct_actual = selected_direct(&actual, mode);
        let direct_remainder = selected_direct(&remainder, mode);
        mode_rows.push(json!({"mode":mode,"actual_IRBP_FFT_a":complex_wire(actual_projected[k]),
            "actual_IRBP_compensated_direct_a":complex_wire(direct_actual),
            "actual_FFT_vs_compensated_error_a":(actual_projected[k]-direct_actual).norm(),
            "nonlinear_remainder_FFT_vs_compensated_error_a":(remainder_projected[k]-direct_remainder).norm(),
            "direct_difference_current_FFT_a":complex_wire(stable_projected[k]),
            "constant_branch_plus_remainder_a":complex_wire(split[k]),
            "IRBP_spectral_change_a":complex_wire(split[k]-actual_projected[k])}));
    }
    let relative_squared_rows = (row_norm(&residual, cx, h).powi(2)
        + row_norm(&residual, bp, h).powi(2))
        / norm(&residual).powi(2);
    let output = std::path::Path::new(&output);
    assert!(!output.exists(), "create-only audit output");
    std::fs::create_dir_all(output).unwrap();
    std::fs::write(
        output.join("SAMPLES.json"),
        serde_json::to_vec(&sample_rows).unwrap(),
    )
    .unwrap();
    let report = json!({"schema":"metaclaw.fixed-iterate-irbp-precision-audit/1","qualified":false,
        "input":input,"failure":failure,"method":"one exact captured spectrum; two fixed residual evaluations; no Newton/rootfinding",
        "samples":samples,"modes":h,"lattice":capture.lattice,"parameter_audit":audit,
        "actual_captured_norm":capture.true_residual_norm,"recomputed_norm":norm(&residual),
        "capture_reproduction_max_abs_normalized_component_error":captured_delta,"fixed_residual_repeat_exact":true,
        "CX_row_norm":row_norm(&residual,cx,h),"BP_row_norm":row_norm(&residual,bp,h),
        "CX_BP_fraction_of_squared_norm":relative_squared_rows,
        "max_absolute_branch_voltage_synthesis_difference_v":sample_rows.iter().map(|v|v["difference_error_v"].as_f64().unwrap().abs()).fold(0_f64,f64::max),
        "qbp_range":[primitives.iter().map(|p|p.qbp).fold(f64::INFINITY,f64::min),primitives.iter().map(|p|p.qbp).fold(f64::NEG_INFINITY,f64::max)],
        "temperature_k_range":[primitives.iter().map(|p|p.temperature_k).fold(f64::INFINITY,f64::min),primitives.iter().map(|p|p.temperature_k).fold(f64::NEG_INFINITY,f64::max)],
        "maximum_IRBP_spectral_change_a":split.iter().zip(&actual_projected).map(|(a,b)|(a-b).norm()).fold(0_f64,f64::max),
        "counterfactual_only_not_a_qualified_residual":{"norm":norm(&counterfactual),"CX_row_norm":row_norm(&counterfactual,cx,h),"BP_row_norm":row_norm(&counterfactual,bp,h)},
        "selected_modes":mode_rows,"all_sample_data":"SAMPLES.json",
        "no_physics_or_solver_acceptance_change":true,"no_qualification_claim":true});
    std::fs::write(
        output.join("AUDIT.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    println!(
        "fixed-state IRBP audit retained; captured norm={} recomputed={} counterfactual={} (UNQUALIFIED)",
        capture.true_residual_norm,
        norm(&residual),
        norm(&counterfactual)
    );
}

#[test]
#[ignore = "explicit immutable saved-iterate and original primitive-audit fixtures required; no solver"]
fn stable_probe_at_captured_iterate_matches_direct_branch_audit() {
    let input = std::env::var("METACLAW_IRBP_AUDIT_INPUT").unwrap();
    let failure = std::env::var("METACLAW_IRBP_AUDIT_FAILURE").unwrap();
    let samples_file = std::env::var("METACLAW_IRBP_ORIGINAL_SAMPLES").unwrap();
    let output = std::env::var("METACLAW_STABLE_PROBE_PROOF").unwrap();
    let request: Request = serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    let failed: Value = serde_json::from_slice(&std::fs::read(&failure).unwrap()).unwrap();
    let records: Vec<Value> =
        serde_json::from_slice(&std::fs::read(&samples_file).unwrap()).unwrap();
    let capture: super::super::LineSearchFailureSnapshot = serde_json::from_value(
        failed["numerical_receipt"]["reports"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["line_search_failure"]["snapshot"]
            .clone(),
    )
    .unwrap();
    let Analysis::HbRefined {
        options, source, ..
    } = &request.analysis
    else {
        panic!("HbRefined fixture")
    };
    let model = ScaledModel {
        model: request.network.clone(),
        state_scales: request.state_scales.clone(),
        equation_scales: request.equation_scales.clone(),
    };
    let old = Engine::new(&capture.lattice, options, 33).unwrap();
    let stable = Engine::new(&capture.lattice, options, 33)
        .unwrap()
        .bind_probes(&model)
        .unwrap();
    assert_eq!(stable.probes.len(), 1);
    let packed = old.pack(&capture.state_spectrum);
    let (old_q, _) = old.nonlinear(&model, &packed).unwrap();
    let (new_q, new_f) = stable.nonlinear(&model, &packed).unwrap();
    assert_eq!(old_q, new_q, "no charge expression or projection changed");
    assert_eq!(records.len(), 4092);
    let mut expected = vec![0.; 2 * 4092];
    for (t, row) in records.iter().enumerate() {
        let delta = row["direct_difference_current_a"].as_f64().unwrap()
            - row["primitive"]["irbp_a"].as_f64().unwrap();
        expected[t] = (row["actual_full_network_CX_current_a"].as_f64().unwrap() - delta) / 0.05;
        expected[4092 + t] =
            (row["actual_full_network_BP_current_a"].as_f64().unwrap() + delta) / 0.05;
    }
    let expected = stable.project(&expected, 2).unwrap();
    let mut maximum = 0_f64;
    for (local, physical_row) in [19, 24].into_iter().enumerate() {
        for k in 0..1023 {
            maximum =
                maximum.max((new_f[physical_row * 1023 + k] - expected[local * 1023 + k]).norm());
        }
    }
    assert!(
        maximum <= 1e-16,
        "stable full-current projection must agree with immutable primitive audit: {maximum}"
    );
    let mut forcing = Spectrum::zeros_accelerated(33, &capture.lattice, &options.limits).unwrap();
    for term in source {
        forcing
            .set_accelerated(
                &capture.lattice,
                &options.limits,
                term.equation,
                &term.mode,
                Fourier {
                    re: term.re / model.equation_scales[term.equation],
                    im: term.im / model.equation_scales[term.equation],
                },
            )
            .unwrap();
    }
    let residual = stable
        .residual(&model, &forcing, &packed, capture.source_amplitude, None)
        .unwrap();
    let report = json!({"scope":"fixed captured state; no Newton/rootfinding or qualification","old_captured_norm":capture.true_residual_norm,"stable_operator_fixed_state_norm":norm(&residual),"maximum_normalized_current_coefficient_error_vs_immutable_audit":maximum,"charge_spectra_bit_exact":true,"actual_probe_count":stable.probes.len(),"workspace_bytes":stable.base_workspace_bytes,"qualified":false});
    assert!(!std::path::Path::new(&output).exists());
    std::fs::write(output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
}
