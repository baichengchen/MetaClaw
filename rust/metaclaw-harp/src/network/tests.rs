//! Analytic post-processing gates; these never invoke a field solver.
use super::*;
use nalgebra::DMatrix;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn network(s: DMatrix<Complex64>, references: Vec<Complex64>) -> Network {
    Network {
        ports: s.nrows(),
        frequencies_hz: vec![1e9],
        reference_impedances: references,
        convention: WaveConvention::Power,
        s: vec![s],
    }
}

fn relative(actual: &DMatrix<Complex64>, expected: &DMatrix<Complex64>) -> f64 {
    (actual - expected).norm() / expected.norm().max(1e-30)
}

fn sample_impedance() -> DMatrix<Complex64> {
    DMatrix::from_row_slice(
        3,
        3,
        &[
            c(65., 12.),
            c(5., -2.),
            c(3., 1.),
            c(5., -2.),
            c(83., -7.),
            c(6., 3.),
            c(3., 1.),
            c(6., 3.),
            c(44., 15.),
        ],
    )
}

#[test]
fn complex_reference_renormalization_there_and_back() {
    let old = vec![c(50., 8.), c(75., -12.), c(30., 20.)];
    let new = vec![c(92., -19.), c(22., 7.), c(41., -11.)];
    let z = sample_impedance();
    let mut maximum: f64 = 0.;
    for original_convention in [WaveConvention::Power, WaveConvention::Pseudo] {
        for target_convention in [WaveConvention::Power, WaveConvention::Pseudo] {
            let s = impedance_to_scattering(&z, &old, original_convention).unwrap();
            let mut original = network(s, old.clone());
            original.convention = original_convention;
            let changed = original.renormalize(&new, target_convention).unwrap();
            let recovered = changed.renormalize(&old, original_convention).unwrap();
            maximum = maximum.max(relative(&recovered.s[0], &original.s[0]));
        }
    }
    println!("renormalization_relative_error={maximum:.17e}");
    assert!(maximum <= 1e-10);
}

#[test]
fn real_reference_renormalization_there_and_back() {
    let old = vec![c(50., 0.), c(75., 0.), c(30., 0.)];
    let new = vec![c(92., 0.), c(22., 0.), c(41., 0.)];
    let z = sample_impedance();
    let mut maximum: f64 = 0.;
    for original_convention in [WaveConvention::Power, WaveConvention::Pseudo] {
        for target_convention in [WaveConvention::Power, WaveConvention::Pseudo] {
            let s = impedance_to_scattering(&z, &old, original_convention).unwrap();
            let mut original = network(s, old.clone());
            original.convention = original_convention;
            let changed = original.renormalize(&new, target_convention).unwrap();
            let recovered = changed.renormalize(&old, original_convention).unwrap();
            maximum = maximum.max(relative(&recovered.s[0], &original.s[0]));
        }
    }
    println!("real_renormalization_relative_error={maximum:.17e}");
    assert!(maximum <= 1e-10);
}

#[test]
fn prepared_source_total_power_matches_terminal_power_both_conventions() {
    let references = vec![c(50., 8.), c(75., -12.), c(30., 20.)];
    let impedances = [sample_impedance(), sample_impedance() * c(1.1, 0.07)];
    let mut maximum: f64 = 0.;
    for convention in [WaveConvention::Power, WaveConvention::Pseudo] {
        let metadata = sources::OperatorMetadata {
            operator_id: "analytic-three-port".into(),
            geometry_id: "analytic-impedance".into(),
            material_id: "linear-passive".into(),
            grid_id: "no-grid".into(),
            time_id: "steady-rms:+jwt".into(),
            boundary_id: "terminal".into(),
            solver_id: "analytic".into(),
            source_normalization: "unit-terminal-current".into(),
            port_ids: vec!["p0".into(), "p1".into(), "p2".into()],
            frequencies_hz: vec![1e9, 2e9],
            reference_impedances: references.clone(),
            convention,
            observable_ids: vec![],
            observable_normalization: String::new(),
            zero_initial_state: true,
        };
        let responses: Vec<_> = (0..3)
            .map(|drive| {
                let mut incident = Vec::new();
                let mut reflected = Vec::new();
                for z in &impedances {
                    let mut a = Vec::new();
                    let mut b = Vec::new();
                    for p in 0..3 {
                        // Unit terminal currents give V_p = Z_p,drive directly.
                        let voltage = z[(p, drive)];
                        let current = c(if p == drive { 1. } else { 0. }, 0.);
                        let reference = references[p];
                        match convention {
                            WaveConvention::Power => {
                                let scale = 2. * reference.re.sqrt();
                                a.push((voltage + reference * current) / scale);
                                b.push((voltage - reference.conj() * current) / scale);
                            }
                            WaveConvention::Pseudo => {
                                let scale = reference.re.sqrt() / (2. * reference.norm());
                                a.push((voltage + reference * current) * scale);
                                b.push((voltage - reference * current) * scale);
                            }
                        }
                    }
                    incident.push(a);
                    reflected.push(b);
                }
                sources::ExcitationResponse {
                    metadata: metadata.clone(),
                    excited_port: drive,
                    incident,
                    reflected,
                    observables: None,
                }
            })
            .collect();
        let prepared = sources::PreparedResponses::new(&responses).unwrap();
        for coefficients in [
            [c(0.3, 0.8), c(-0.5, 0.2), c(0.1, -0.4)],
            [c(-0.4, 0.3), c(0.7, -0.2), c(0.2, 0.5)],
        ] {
            let result = prepared.reweight(&coefficients).unwrap();
            for (f, z) in impedances.iter().enumerate() {
                let expected_total: f64 = (0..3)
                    .map(|p| {
                        let voltage: Complex64 = (0..3)
                            .map(|drive| z[(p, drive)] * coefficients[drive])
                            .sum();
                        (voltage * coefficients[p].conj()).re
                    })
                    .sum();
                maximum = maximum.max(
                    (result.total_accepted_power[f] - expected_total).abs()
                        / expected_total.abs().max(1e-30),
                );
            }
        }
    }
    println!("total_accepted_power_relative_error={maximum:.17e}");
    assert!(maximum <= 1e-10);
}

#[test]
fn one_port_complex_wave_conventions_match_closed_form() {
    let load = c(73., 19.);
    let reference = c(41., -12.);
    let z = DMatrix::from_element(1, 1, load);
    for convention in [WaveConvention::Power, WaveConvention::Pseudo] {
        let expected = match convention {
            WaveConvention::Power => (load - reference.conj()) / (load + reference),
            WaveConvention::Pseudo => (load - reference) / (load + reference),
        };
        let actual = impedance_to_scattering(&z, &[reference], convention).unwrap();
        assert!((actual[(0, 0)] - expected).norm() / expected.norm() <= 1e-10);
    }
}

#[test]
fn s_z_y_round_trips_and_condition_refusals() {
    let references = [c(50., 8.), c(75., -12.), c(30., 20.)];
    let z = sample_impedance();
    let mut maximum: f64 = 0.;
    for convention in [WaveConvention::Power, WaveConvention::Pseudo] {
        let s = impedance_to_scattering(&z, &references, convention).unwrap();
        let z_recovered = scattering_to_impedance(&s, &references, convention).unwrap();
        let y = scattering_to_admittance(&s, &references, convention).unwrap();
        let s_recovered = admittance_to_scattering(&y, &references, convention).unwrap();
        let z_from_y = invert_matrix(&y, "test admittance").unwrap();
        maximum = maximum.max(relative(&z_recovered, &z));
        maximum = maximum.max(relative(&s_recovered, &s));
        maximum = maximum.max(relative(&z_from_y, &z));
    }
    println!("s_z_y_relative_error={maximum:.17e}");
    assert!(maximum <= 1e-10);
    let identity = DMatrix::identity(2, 2);
    let error = scattering_to_impedance(&identity, &[c(50., 0.); 2], WaveConvention::Power)
        .unwrap_err()
        .to_string();
    assert!(error.contains("condition number"), "{error}");
    let mut near_open = DMatrix::zeros(2, 2);
    near_open[(0, 0)] = c(1. - 1e-14, 0.);
    let error = scattering_to_impedance(&near_open, &[c(50., 0.); 2], WaveConvention::Power)
        .unwrap_err()
        .to_string();
    println!("near_singular_refusal={error}");
    assert!(
        error.contains("condition number") && error.contains("exceeds"),
        "{error}"
    );
    let minus_identity = identity * c(-1., 0.);
    let error = scattering_to_admittance(&minus_identity, &[c(50., 0.); 2], WaveConvention::Power)
        .unwrap_err()
        .to_string();
    assert!(error.contains("condition number"), "{error}");
}

#[test]
fn uniform_line_and_ideal_delay_match_closed_forms() {
    let thru = DMatrix::from_row_slice(2, 2, &[c(0., 0.), c(1., 0.), c(1., 0.), c(0., 0.)]);
    let original = network(thru, vec![c(50., 0.); 2]);
    let gamma = c(0.7, 37.);
    let length = 0.031;
    let zc = c(68., -4.);
    let line = PortLine {
        port: 0,
        length_m: length,
        gamma_per_m: vec![gamma],
        zc_ohm: vec![zc],
    };
    let embedded = original
        .shift_reference_planes(&[line], PlaneShift::Embed)
        .unwrap();
    let gl = gamma * length;
    let denominator = gl.cosh() * 2. + (zc / 50. + c(50., 0.) / zc) * gl.sinh();
    let reflection = (zc / 50. - c(50., 0.) / zc) * gl.sinh() / denominator;
    let transmission = c(2., 0.) / denominator;
    let expected =
        DMatrix::from_row_slice(2, 2, &[reflection, transmission, transmission, reflection]);
    let line_error = relative(&embedded.s[0], &expected);
    let delay = 1.3e-9;
    let line = PortLine::ideal_delay(0, delay, &original.frequencies_hz, c(50., 0.)).unwrap();
    let delayed = original
        .shift_reference_planes(&[line], PlaneShift::Embed)
        .unwrap();
    let phase = c(0., -std::f64::consts::TAU * 1e9 * delay).exp();
    let expected = DMatrix::from_row_slice(2, 2, &[c(0., 0.), phase, phase, c(0., 0.)]);
    let delay_error = relative(&delayed.s[0], &expected);
    println!("uniform_line_relative_error={line_error:.17e}");
    println!("ideal_delay_relative_error={delay_error:.17e}");
    assert!(line_error <= 1e-10);
    assert!(delay_error <= 1e-10);
}

#[test]
fn deembed_after_embed_is_identity_for_complex_references() {
    let references = vec![c(50., 8.), c(75., -12.), c(30., 20.)];
    let z = sample_impedance();
    let mut maximum: f64 = 0.;
    for convention in [WaveConvention::Power, WaveConvention::Pseudo] {
        let s = impedance_to_scattering(&z, &references, convention).unwrap();
        let mut original = network(s, references.clone());
        original.convention = convention;
        let lines = [
            PortLine {
                port: 0,
                length_m: 0.013,
                gamma_per_m: vec![c(0.2, 37.)],
                zc_ohm: vec![c(61., -3.)],
            },
            PortLine {
                port: 2,
                length_m: 0.021,
                gamma_per_m: vec![c(0.4, 29.)],
                zc_ohm: vec![c(42., 7.)],
            },
        ];
        let embedded = original
            .shift_reference_planes(&lines, PlaneShift::Embed)
            .unwrap();
        let recovered = embedded
            .shift_reference_planes(&lines, PlaneShift::Deembed)
            .unwrap();
        maximum = maximum.max(relative(&recovered.s[0], &original.s[0]));
    }
    println!("embed_deembed_relative_error={maximum:.17e}");
    assert!(maximum <= 1e-10);
}

#[test]
fn mixed_mode_symmetric_coupled_pair_has_zero_conversion_any_references() {
    let r = c(0.10, 0.03);
    let coupled = c(0.02, -0.01);
    let t = c(0.40, -0.20);
    let cross = c(0.07, 0.05);
    let single = DMatrix::from_row_slice(
        4,
        4,
        &[
            r, coupled, t, cross, coupled, r, cross, t, t, cross, r, coupled, cross, t, coupled, r,
        ],
    );
    let physical_z =
        scattering_to_impedance(&single, &[c(50., 0.); 4], WaveConvention::Power).unwrap();
    let original_references = vec![c(31., 8.), c(72., -9.), c(42., 4.), c(64., -7.)];
    let output_references = [c(105., 9.), c(94., -4.), c(22., 3.), c(28., -2.)];
    let mut maximum: f64 = 0.;
    for convention in [WaveConvention::Power, WaveConvention::Pseudo] {
        let s = impedance_to_scattering(&physical_z, &original_references, convention).unwrap();
        let mut original = network(s, original_references.clone());
        original.convention = convention;
        let mixed = original
            .mixed_mode(&[(0, 1), (2, 3)], &output_references, convention)
            .unwrap();
        for i in 0..2 {
            for j in 2..4 {
                maximum = maximum
                    .max(mixed.s[0][(i, j)].norm())
                    .max(mixed.s[0][(j, i)].norm());
            }
        }
    }
    println!("mixed_mode_conversion_absolute_error={maximum:.17e}");
    assert!(maximum <= 1e-10);
    let original = network(single, vec![c(50., 0.); 4]);
    let mixed = original
        .mixed_mode(
            &[(0, 1), (2, 3)],
            &[c(100., 0.), c(100., 0.), c(25., 0.), c(25., 0.)],
            WaveConvention::Power,
        )
        .unwrap();
    let expected = DMatrix::from_row_slice(
        4,
        4,
        &[
            r - coupled,
            t - cross,
            c(0., 0.),
            c(0., 0.),
            t - cross,
            r - coupled,
            c(0., 0.),
            c(0., 0.),
            c(0., 0.),
            c(0., 0.),
            r + coupled,
            t + cross,
            c(0., 0.),
            c(0., 0.),
            t + cross,
            r + coupled,
        ],
    );
    assert!(relative(&mixed.s[0], &expected) <= 1e-10);
    assert!(
        original
            .mixed_mode(&[(0, 1), (1, 2)], &[c(50., 0.); 4], WaveConvention::Power)
            .is_err()
    );
}

#[test]
fn six_port_random_passive_reciprocal_network_stays_passive() {
    let mut state: u64 = 0x5a17_901c_437e_d20b;
    let mut random = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / ((1u64 << 53) as f64)) - 0.5
    };
    let mut s = DMatrix::zeros(6, 6);
    for i in 0..6 {
        for j in i..6 {
            let value = c(random(), random());
            s[(i, j)] = value;
            s[(j, i)] = value;
        }
    }
    s *= c(0.7 / s.norm(), 0.);
    let original = network(s, vec![c(50., 0.); 6]);
    let references: Vec<_> = [17., 31., 44., 68., 93., 121.]
        .into_iter()
        .map(|r| c(r, 0.))
        .collect();
    let result = original
        .renormalize(&references, WaveConvention::Power)
        .unwrap();
    let max_singular = result.s[0].clone().svd(false, false).singular_values.max();
    let reciprocity_error = (&result.s[0] - result.s[0].transpose()).norm();
    println!("six_port_max_singular_value={max_singular:.17e}");
    println!("six_port_reciprocity_error={reciprocity_error:.17e}");
    assert!(max_singular <= 1. + 1e-10);
    assert!(reciprocity_error <= 1e-10);
}

#[test]
fn unchanged_references_preserve_signed_zero_bits() {
    let original = network(
        DMatrix::from_row_slice(2, 2, &[c(-0., 0.), c(0.3, -0.), c(0.3, 0.), c(0., -0.)]),
        vec![c(50., 0.); 2],
    );
    let unchanged = original
        .renormalize(&original.reference_impedances, original.convention)
        .unwrap();
    for (before, after) in original.s[0].iter().zip(unchanged.s[0].iter()) {
        assert_eq!(before.re.to_bits(), after.re.to_bits());
        assert_eq!(before.im.to_bits(), after.im.to_bits());
    }
}

#[test]
fn singular_values_handle_extreme_finite_scales_without_panics() {
    for magnitude in [1e308, f64::from_bits(1)] {
        let matrix = DMatrix::from_diagonal_element(2, 2, c(magnitude, magnitude));
        let condition = std::panic::catch_unwind(|| condition_number(&matrix))
            .expect("finite component scaling must not panic")
            .unwrap();
        assert!((condition - 1.).abs() <= 1e-10);
        let original = network(matrix, vec![c(50., 0.); 2]);
        let diagnostic = std::panic::catch_unwind(|| original.diagnostics(1e-10))
            .expect("finite singular-value diagnostics must not panic")
            .unwrap()[0];
        let expected = magnitude * 2_f64.sqrt();
        assert!(diagnostic.max_singular_value.is_finite());
        assert!((diagnostic.max_singular_value - expected).abs() / expected.max(1e-30) <= 1e-10);
        assert!(diagnostic.reciprocal);
    }
    let zero = DMatrix::zeros(2, 2);
    assert_eq!(condition_number(&zero).unwrap(), f64::INFINITY);
    let diagnostic = network(zero, vec![c(50., 0.); 2])
        .diagnostics(1e-10)
        .unwrap()[0];
    assert_eq!(diagnostic.max_singular_value, 0.);
    assert!(diagnostic.passive && diagnostic.reciprocal);
    let overflow = DMatrix::from_diagonal_element(2, 2, c(f64::MAX, f64::MAX));
    assert!((condition_number(&overflow).unwrap() - 1.).abs() <= 1e-10);
    assert!(
        std::panic::catch_unwind(|| network(overflow, vec![c(50., 0.); 2]).diagnostics(1e-10))
            .expect("overflowing physical singular values must be refused without panic")
            .is_err()
    );
}

#[test]
fn invalid_inputs_and_phase_overflow_are_refused_without_panics() {
    assert!(invert_matrix(&DMatrix::zeros(MAX_PORTS + 1, 1), "oversized input").is_err());
    assert!(invert_matrix(&DMatrix::zeros(2, 1), "non-square input").is_err());
    let original = network(DMatrix::zeros(2, 2), vec![c(50., 0.); 2]);
    assert!(
        original
            .renormalize(&[c(-1., 0.); 2], WaveConvention::Power)
            .is_err()
    );
    assert!(
        original
            .mixed_mode(&[(0, 1), (0, 1)], &[c(50., 0.); 2], WaveConvention::Power)
            .is_err()
    );
    let line = PortLine {
        port: 0,
        length_m: 1.,
        gamma_per_m: vec![c(0., 1.)],
        zc_ohm: vec![c(50., 0.)],
    };
    assert!(
        original
            .shift_reference_planes(&[line.clone(), line.clone()], PlaneShift::Embed)
            .is_err()
    );
    let mut wrong = line.clone();
    wrong.gamma_per_m = vec![c(0., 1.); 3];
    assert!(
        original
            .shift_reference_planes(&[wrong], PlaneShift::Embed)
            .is_err()
    );
    let mut overflow = line;
    overflow.gamma_per_m = vec![c(1000., 0.)];
    assert!(
        original
            .shift_reference_planes(&[overflow], PlaneShift::Embed)
            .is_err()
    );
    assert!(PortLine::ideal_delay(0, f64::MAX, &[f64::MAX], c(50., 0.)).is_err());
    assert!(PortLine::ideal_delay(0, 0., &[f64::MAX], c(50., 0.)).is_ok());
    assert!(original.diagnostics(f64::NAN).is_err());
    let mut nonfinite = original;
    nonfinite.s[0][(0, 0)] = c(f64::NAN, 0.);
    assert!(nonfinite.validate().is_err());
}

#[test]
fn frequency_dependent_line_samples_and_through_inverse() {
    let thru = DMatrix::from_row_slice(2, 2, &[c(0., 0.), c(1., 0.), c(1., 0.), c(0., 0.)]);
    let original = Network {
        ports: 2,
        frequencies_hz: vec![1e9, 2e9, 3e9],
        reference_impedances: vec![c(50., 0.); 2],
        convention: WaveConvention::Power,
        s: vec![thru; 3],
    };
    let line = PortLine {
        port: 1,
        length_m: 0.1,
        gamma_per_m: vec![c(0.1, 1.), c(0.2, 2.), c(0.3, 3.)],
        zc_ohm: vec![c(50., 0.); 3],
    };
    let embedded = original
        .shift_reference_planes(std::slice::from_ref(&line), PlaneShift::Embed)
        .unwrap();
    let restored = embedded
        .shift_reference_planes(std::slice::from_ref(&line), PlaneShift::Deembed)
        .unwrap();
    let mut maximum: f64 = 0.;
    for f in 0..3 {
        let expected = (-line.gamma_per_m[f] * line.length_m).exp();
        maximum = maximum.max((embedded.s[f][(0, 1)] - expected).norm() / expected.norm());
        maximum = maximum.max(relative(&restored.s[f], &original.s[f]));
    }
    println!("frequency_dependent_through_inverse_error={maximum:.17e}");
    assert!(maximum <= 1e-10);
}
