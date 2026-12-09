//! Analytic recorded-spectrum regressions, not original-device qualification.
use super::*;

pub(super) fn controls() -> Controls {
    Controls {
        refinement_ladder: None,
        harmonic_balance: hb::AcceleratedOptions::default(),
        aft_tolerance: 1e-3,
        harmonic_tolerance: 1e-3,
        orbit: OrbitControls {
            finite_spectral_reference: None,
            period_s: 1.,
            base_steps: 128,
            time: periodic::TimeOptions::default(),
            closure_tolerance: 1e-8,
            full_state_refinement_tolerance: 1e-3,
            output_waveform_tolerance: 1e-3,
            stability_margin: 0.,
            shooting_newton: None,
        },
        maximum_points: 16,
        compression_drop_db: 1.,
        require_compression_crossing: false,
        ip3_low_drive_points: 3,
        ip3_slope_tolerance: 0.1,
        require_ip3: false,
        gain_convention: GainConvention::Transducer,
        require_model_limits: false,
        saturation: Some(SaturationControls {
            maximum_absolute_slope_db_per_db: 0.1,
            minimum_consecutive_intervals: 2,
            require_plateau: true,
        }),
    }
}

fn load() -> Termination {
    Termination {
        port: Port {
            positive: 0,
            negative: Some(1),
        },
        branches: vec![
            Branch::Resistor { ohms: 100. },
            Branch::Capacitor { farads: 0.02 },
        ],
    }
}

fn recorded(powers: [f64; 4]) -> refinement::RefinedSolution {
    let base = hb::Lattice::new(vec![1.], vec![2], 2).unwrap();
    let high = hb::Lattice::new(vec![1.], vec![5], 4).unwrap();
    let mut reports = Vec::new();
    for (index, lattice) in [
        base.clone(),
        hb::Lattice::new(vec![1.], vec![2], 4).unwrap(),
        hb::Lattice::new(vec![1.], vec![5], 2).unwrap(),
        high.clone(),
    ]
    .iter()
    .enumerate()
    {
        let mut spectrum = hb::Spectrum::zeros(2, lattice).unwrap();
        // Floating voltage, unequal physical state scales, reactive load and
        // nonzero common-mode make an index/scale/port shortcut incorrect.
        let amplitude = (powers[index] / 0.02).sqrt();
        let common = Complex64::new(0.17, -0.23);
        let difference = Complex64::new(0.6 * amplitude, 0.8 * amplitude);
        spectrum
            .set(lattice, 0, &[1], ((common + difference) / 2.).into())
            .unwrap();
        spectrum
            .set(lattice, 1, &[1], (common / 4.).into())
            .unwrap();
        if lattice.orders[0] > 2 {
            spectrum
                .set(lattice, 0, &[3], hb::Fourier { re: 10., im: 0. })
                .unwrap();
        }
        reports.push(hb::AcceleratedReport {
            line_search_failure: None,
            solution: Some(hb::Solution {
                spectrum,
                residual_norm: 0.,
                newton_iterations: 0,
                continuation_steps: 0,
                nonlinear_samples: 0,
                retained_modes: lattice.mode_count().unwrap(),
            }),
            failure: None,
            transform: hb::TransformBackend::Fft,
            block_preconditioner: true,
            statistics: Default::default(),
        });
    }
    refinement::RefinedSolution {
        continuation_history: Vec::new(),
        base_lattice: Some(base),
        lattice: high,
        spectrum: reports[3].solution.as_ref().unwrap().spectrum.clone(),
        low_order_aft_indicator: 0.,
        high_order_aft_indicator: 0.,
        harmonic_indicator: 0.,
        reports,
    }
}

fn analytic_trajectory(
    count: usize,
    start: f64,
    signals: &[(f64, Complex64)],
) -> periodic::Trajectory {
    let step = 1. / count as f64;
    let states = (0..=count)
        .map(|index| {
            let time = start + index as f64 * step;
            let common = 2. + 0.5 * (std::f64::consts::TAU * 7. * time).cos();
            let voltage = 0.3
                + signals
                    .iter()
                    .map(|(f, coefficient)| {
                        2. * (coefficient
                            * Complex64::from_polar(1., std::f64::consts::TAU * f * time))
                        .re
                    })
                    .sum::<f64>()
                + 1.4 * (std::f64::consts::TAU * 11. * time + 0.2).cos();
            vec![(common + voltage) / 2., common / 4.]
        })
        .collect();
    periodic::Trajectory {
        periodic_reference: None,
        method: periodic::IntegrationMethod::Trapezoidal,
        start_time_s: start,
        step_s: step,
        states,
        maximum_step_equation_residual: 0.,
        nonlinear_iterations: 0,
        initial_projection: None,
        roundoff: None,
        stage_states: Vec::new(),
    }
}

fn periodic_proof(powers: [f64; 3]) -> PeriodicSaturationEvidence {
    let trajectories: Vec<_> = powers
        .iter()
        .zip([128, 256, 512])
        .map(|(power, count)| {
            let amplitude = (power / 0.02).sqrt();
            analytic_trajectory(
                count,
                0.137,
                &[(1., Complex64::new(0.6 * amplitude, 0.8 * amplitude))],
            )
        })
        .collect();
    spectral::periodic_saturation_output(
        [&trajectories[0], &trajectories[1], &trajectories[2]],
        &recorded([0.001; 4]).lattice,
        &load(),
        &[Tone {
            mode: vec![1],
            phase_rad: 0.3,
        }],
        &[2., 4.],
        &controls(),
    )
    .unwrap()
}

fn point(input: f64, nominal_dbm: f64, offsets: [f64; 4]) -> Point {
    let powers = offsets.map(|offset| 10f64.powf((nominal_dbm + offset) / 10.) / 1000.);
    let refined = recorded(powers);
    let evidence = spectral::saturation_refinement(
        &refined,
        &load(),
        &[Tone {
            mode: vec![1],
            phase_rad: 0.3,
        }],
        &[2., 4.],
        &controls(),
    )
    .unwrap();
    Point {
        input_per_tone_dbm: input,
        available_input_w: 10f64.powf(input / 10.) / 1000.,
        net_input_w: 1e-4,
        output_fundamental_w: 10f64.powf(nominal_dbm / 10.) / 1000.,
        dc_supply_w: None,
        dc_power_breakdown: None,
        gain_db: nominal_dbm - input,
        efficiency: None,
        pae: None,
        harmonic_powers: Vec::new(),
        source_impedance_ohms: Vec::new(),
        load_impedance_ohms: Vec::new(),
        orbit: OrbitEvidence {
            finite_spectral_reference: None,
            periodic_numerical_reference: None,
            period_s: 1.,
            steps: [128, 256, 512],
            closure_norm: 0.,
            state_refinement: [0.; 2],
            output_refinement: [0.; 2],
            hb_output_waveform_error: 0.,
            maximum_floquet_magnitude: 0.,
            floquet_radius_change: 0.,
            multipliers: Vec::new(),
            saturation_output: Some(periodic_proof([10f64.powf(nominal_dbm / 10.) / 1000.; 3])),
            sampled_operating_domain: None,
        },
        refined,
        model_domain: DomainEvidence {
            samples: 0,
            device_extrema: BTreeMap::new(),
        },
        output_spectral_refinement: SpectralRefinementEvidence {
            significant_floor_dbc: -60.,
            maximum_magnitude_change_db: [0.; 3],
            maximum_complex_relative_change: [0.; 3],
            compared_modes: [1; 3],
            magnitude_tolerance_db: 0.1,
            complex_relative_tolerance: 0.01,
        },
        saturation_refinement: Some(evidence),
    }
}

#[test]
fn matched_refinement_slopes_can_all_pass_while_endpoint_envelope_refuses() {
    let offsets = [-0.002, 0., 0.002, 0.];
    assert!(10f64.powf(0.004 / 10.) - 1. < 0.001);
    let points: Vec<_> = (0..3)
        .map(|i| point(i as f64, 0.099 * i as f64, offsets))
        .collect();
    for run in 0..4 {
        for pair in points.windows(2) {
            let a = pair[0]
                .saturation_refinement
                .as_ref()
                .unwrap()
                .output_fundamental_powers_w[run];
            let b = pair[1]
                .saturation_refinement
                .as_ref()
                .unwrap()
                .output_fundamental_powers_w[run];
            assert!((10. * (b / a).log10() - 0.099).abs() < 1e-12);
        }
    }
    let nominal: Vec<_> = (0..3)
        .map(|i| point(i as f64, 0.099 * i as f64, [0.; 4]))
        .collect();
    assert!(
        spectral::saturation(&nominal, controls().saturation.as_ref().unwrap())
            .unwrap()
            .is_some()
    );
    assert!(
        spectral::saturation(&points, controls().saturation.as_ref().unwrap())
            .unwrap()
            .is_none()
    );
    let a = &points[0]
        .saturation_refinement
        .as_ref()
        .unwrap()
        .output_fundamental_powers_w;
    let b = &points[1]
        .saturation_refinement
        .as_ref()
        .unwrap()
        .output_fundamental_powers_w;
    assert!((10. * (b[2] / a[0]).log10() - 0.103).abs() < 1e-12);
}

#[test]
fn physical_floating_scaled_tone_power_excludes_undriven_harmonics() {
    let expected = [0.001, 0.0010001, 0.0009999, 0.00100005];
    let observed = spectral::saturation_refinement(
        &recorded(expected),
        &load(),
        &[Tone {
            mode: vec![1],
            phase_rad: 0.,
        }],
        &[2., 4.],
        &controls(),
    )
    .unwrap();
    for (actual, expected) in observed.output_fundamental_powers_w.iter().zip(expected) {
        assert!((actual / expected - 1.).abs() < 1e-12);
    }
    let with_zero_tone = spectral::saturation_refinement(
        &recorded(expected),
        &load(),
        &[
            Tone {
                mode: vec![1],
                phase_rad: 0.,
            },
            Tone {
                mode: vec![2],
                phase_rad: 0.,
            },
        ],
        &[2., 4.],
        &controls(),
    )
    .unwrap();
    assert_eq!(
        with_zero_tone.output_fundamental_powers_w,
        observed.output_fundamental_powers_w
    );
    assert!(
        spectral::saturation_refinement(
            &recorded(expected),
            &load(),
            &[Tone {
                mode: vec![3],
                phase_rad: 0.
            }],
            &[2., 4.],
            &controls()
        )
        .is_err()
    );
    let mut wrong = recorded(expected);
    wrong.base_lattice.as_mut().unwrap().fundamentals_hz[0] = 2.;
    assert!(
        spectral::saturation_refinement(
            &wrong,
            &load(),
            &[Tone {
                mode: vec![1],
                phase_rad: 0.
            }],
            &[2., 4.],
            &controls()
        )
        .is_err()
    );
}

#[test]
fn robust_observed_plateau_records_empirical_scope_and_legacy_json_compatibility() {
    let points: Vec<_> = (0..3)
        .map(|i| point(i as f64, 0.02 * i as f64, [-0.002, 0., 0.002, 0.]))
        .collect();
    let plateau = spectral::saturation(&points, controls().saturation.as_ref().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(plateau.local_slopes_db_per_db.len(), 2);
    let empirical = plateau.empirical_refinement.as_ref().unwrap();
    assert!(!empirical.total_accuracy_bound);
    assert!(
        empirical
            .worst_absolute_slopes_db_per_db
            .iter()
            .all(|s| (*s - 0.024).abs() < 1e-12)
    );
    let mut legacy = serde_json::to_value(&plateau).unwrap();
    legacy
        .as_object_mut()
        .unwrap()
        .remove("empirical_periodic_refinement");
    legacy
        .as_object_mut()
        .unwrap()
        .remove("empirical_refinement");
    assert!(
        serde_json::from_value::<SaturationPlateau>(legacy)
            .unwrap()
            .empirical_refinement
            .is_none()
    );
    let mut ordinary = points[0].clone();
    ordinary.saturation_refinement = None;
    ordinary.orbit.saturation_output = None;
    let json = serde_json::to_value(&ordinary).unwrap();
    assert!(json.get("saturation_refinement").is_none());
    assert!(json["orbit"].get("saturation_output").is_none());
    let restored = serde_json::from_value::<Point>(json.clone()).unwrap();
    assert!(restored.saturation_refinement.is_none());
    assert_eq!(serde_json::to_value(restored).unwrap(), json);
    let mut wrong_count = serde_json::to_value(&points[0]).unwrap();
    wrong_count["saturation_refinement"]["output_fundamental_powers_w"] =
        serde_json::json!([1., 1., 1.]);
    assert!(serde_json::from_value::<Point>(wrong_count).is_err());
}

#[test]
fn missing_or_invalid_recorded_power_refuses_and_cannot_bridge_a_point() {
    let good: Vec<_> = (0..3).map(|i| point(i as f64, 0., [0.; 4])).collect();
    let mut missing = good.clone();
    missing[1].saturation_refinement = None;
    assert!(spectral::saturation(&missing, controls().saturation.as_ref().unwrap()).is_err());
    for value in [0., -1., f64::NAN, f64::INFINITY] {
        let mut bad = good.clone();
        bad[1]
            .saturation_refinement
            .as_mut()
            .unwrap()
            .output_fundamental_powers_w[2] = value;
        assert!(spectral::saturation(&bad, controls().saturation.as_ref().unwrap()).is_err());
    }
    let mut missing_run = recorded([0.001; 4]);
    missing_run.reports.pop();
    assert!(
        spectral::saturation_refinement(
            &missing_run,
            &load(),
            &[Tone {
                mode: vec![1],
                phase_rad: 0.
            }],
            &[2., 4.],
            &controls()
        )
        .is_err()
    );
    let discontinuous = [
        point(0., 0., [0.; 4]),
        point(1., 0.01, [0.; 4]),
        point(2., 1., [0.; 4]),
        point(3., 1.01, [0.; 4]),
    ];
    assert!(
        spectral::saturation(&discontinuous, controls().saturation.as_ref().unwrap())
            .unwrap()
            .is_none()
    );
}

#[test]
fn periodic_projection_preserves_complex_phase_rms_load_and_all_three_actual_grids() {
    let coefficients = [
        (2., Complex64::new(0.12, -0.07)),
        (3., Complex64::new(-0.035, 0.11)),
    ];
    let trajectories: Vec<_> = [128, 256, 512]
        .into_iter()
        .map(|count| analytic_trajectory(count, 0.137, &coefficients))
        .collect();
    let termination = Termination {
        port: load().port,
        branches: vec![
            Branch::Resistor { ohms: 100. },
            Branch::SeriesRl {
                ohms: 10.,
                henries: 1.,
            },
        ],
    };
    let lattice = hb::Lattice::new(vec![2., 3.], vec![1, 1], 4).unwrap();
    let proof = spectral::periodic_saturation_output(
        [&trajectories[0], &trajectories[1], &trajectories[2]],
        &lattice,
        &termination,
        &[
            Tone {
                mode: vec![1, 0],
                phase_rad: 0.2,
            },
            Tone {
                mode: vec![0, 1],
                phase_rad: -0.5,
            },
        ],
        &[2., 4.],
        &controls(),
    )
    .unwrap();
    assert!(!proof.total_accuracy_bound);
    for grid in &proof.grids {
        assert_eq!(grid.start_time_s, 0.137);
        let mut expected_total = 0.;
        for (observed, (frequency, coefficient)) in grid.tones.iter().zip(coefficients) {
            let voltage: Complex64 = observed.positive_fourier_voltage.into();
            assert!((voltage - coefficient).norm() < 1e-12);
            // Independent parallel R + series-RL real admittance, not |Y|.
            let conductance = 0.01 + 10. / (100. + (std::f64::consts::TAU * frequency).powi(2));
            let expected = 2. * coefficient.norm_sqr() * conductance;
            assert!((observed.load_conductance_s - conductance).abs() < 1e-14);
            assert!((observed.output_w / expected - 1.).abs() < 1e-11);
            expected_total += expected;
        }
        assert!((grid.output_fundamental_w / expected_total - 1.).abs() < 1e-11);
    }
    let distinct = periodic_proof([0.001, 0.0011, 0.0009]);
    for (grid, expected) in distinct.grids.iter().zip([0.001, 0.0011, 0.0009]) {
        assert!((grid.output_fundamental_w / expected - 1.).abs() < 1e-11);
    }
}

#[test]
fn periodic_nine_endpoint_gate_refuses_matched_grid_slopes_and_stays_separate_from_hb() {
    let mut points: Vec<_> = (0..3)
        .map(|i| point(i as f64, 0.099 * i as f64, [0.; 4]))
        .collect();
    assert!(
        spectral::saturation(&points, controls().saturation.as_ref().unwrap())
            .unwrap()
            .is_some()
    );
    for point in &mut points {
        point.orbit.saturation_output = Some(periodic_proof([-0.002, 0., 0.002].map(|offset| {
            10f64.powf((10. * (point.output_fundamental_w * 1000.).log10() + offset) / 10.) / 1000.
        })));
    }
    for grid in 0..3 {
        for pair in points.windows(2) {
            let a =
                pair[0].orbit.saturation_output.as_ref().unwrap().grids[grid].output_fundamental_w;
            let b =
                pair[1].orbit.saturation_output.as_ref().unwrap().grids[grid].output_fundamental_w;
            assert!((10. * (b / a).log10() - 0.099).abs() < 1e-11);
        }
    }
    assert!(
        spectral::saturation(&points, controls().saturation.as_ref().unwrap())
            .unwrap()
            .is_none()
    );
    // A fixed cross-method offset is not silently a49-combination gate.
    let mut separated: Vec<_> = (0..3)
        .map(|i| point(0.02 * i as f64, 0., [0.; 4]))
        .collect();
    for point in &mut separated {
        point.orbit.saturation_output = Some(periodic_proof([10f64.powf(0.004 / 10.) / 1000.; 3]));
    }
    let accepted = spectral::saturation(&separated, controls().saturation.as_ref().unwrap())
        .unwrap()
        .unwrap();
    let proof = accepted.empirical_periodic_refinement.unwrap();
    assert!(!proof.total_accuracy_bound);
    assert!(
        proof
            .worst_absolute_slopes_db_per_db
            .iter()
            .all(|s| *s < 1e-10)
    );
}

#[test]
fn periodic_observation_rejects_grid_units_modes_nonfinite_and_source_readback_changes() {
    let good = [128, 256, 512]
        .map(|count| analytic_trajectory(count, 0.137, &[(1., Complex64::new(0.2, 0.1))]));
    let lattice = recorded([0.001; 4]).lattice;
    let tones = [Tone {
        mode: vec![1],
        phase_rad: 0.,
    }];
    for change in 0..4 {
        let mut bad = good.clone();
        match change {
            0 => {
                bad[0].states.pop();
            }
            1 => bad[1].step_s *= 2.,
            2 => bad[2].states[7][1] = f64::NAN,
            _ => bad[0].start_time_s = f64::INFINITY,
        }
        assert!(
            spectral::periodic_saturation_output(
                [&bad[0], &bad[1], &bad[2]],
                &lattice,
                &load(),
                &tones,
                &[2., 4.],
                &controls(),
            )
            .is_err()
        );
    }
    for scales in [[0., 4.], [f64::NAN, 4.]] {
        assert!(
            spectral::periodic_saturation_output(
                [&good[0], &good[1], &good[2]],
                &lattice,
                &load(),
                &tones,
                &scales,
                &controls(),
            )
            .is_err()
        );
    }
    assert!(
        spectral::periodic_saturation_output(
            [&good[0], &good[1], &good[2]],
            &lattice,
            &load(),
            &[Tone {
                mode: vec![6],
                phase_rad: 0.
            }],
            &[2., 4.],
            &controls(),
        )
        .is_err()
    );
    let mut noncommon = controls();
    noncommon.orbit.period_s = 1.25;
    assert!(
        spectral::periodic_saturation_output(
            [&good[0], &good[1], &good[2]],
            &lattice,
            &load(),
            &tones,
            &[2., 4.],
            &noncommon,
        )
        .is_err()
    );
    let baseline: Vec<_> = (0..3).map(|i| point(i as f64, 0., [0.; 4])).collect();
    for change in 0..4 {
        let mut points = baseline.clone();
        if change == 0 {
            points[1].orbit.saturation_output = None;
        } else {
            let grid = &mut points[1].orbit.saturation_output.as_mut().unwrap().grids[1];
            match change {
                1 => grid.tones[0].positive_fourier_voltage.im = f64::NAN,
                2 => grid.output_fundamental_w = 0.,
                _ => grid.tones[0].frequency_hz = 2.,
            }
        }
        assert!(spectral::saturation(&points, controls().saturation.as_ref().unwrap()).is_err());
    }
}

#[test]
fn periodic_power_mapping_preserves_signed_dc_and_named_rf_metadata_without_lifting_limits() {
    let limits = hb::AcceleratedLimits {
        maximum_modes: 16383,
        maximum_samples: 262144,
        ..Default::default()
    };
    let one = hb::Lattice::new(vec![2e9], vec![79], 2).unwrap();
    spectral::check_periodic_power_mapping(
        &one,
        &[Tone {
            mode: vec![1],
            phase_rad: 0.,
        }],
        0.5e-9,
        &limits,
    )
    .unwrap();
    // Metadata only: full rectangular K79 has25281 modes, above the unchanged
    // runtime16383-mode ceiling. Prove its integer injectivity independently;
    // exercise the actual gate on admitted rectangular subsets including K79.
    let mut ids = BTreeMap::new();
    for a in -79..=79 {
        for b in -79..=79 {
            assert!(ids.insert(200 * a + 201 * b, (a, b)).is_none());
        }
    }
    assert_eq!(ids.len(), 25281);
    assert_eq!(ids.get(&0), Some(&(0, 0)));
    for orders in [vec![63, 63], vec![79, 3]] {
        let lattice = hb::Lattice::new_accelerated(vec![2e9, 2.01e9], orders, 2, &limits).unwrap();
        spectral::check_periodic_power_mapping(
            &lattice,
            &[
                Tone {
                    mode: vec![1, 0],
                    phase_rad: 0.,
                },
                Tone {
                    mode: vec![0, 1],
                    phase_rad: 0.,
                },
            ],
            100e-9,
            &limits,
        )
        .unwrap();
    }
}

#[test]
fn periodic_power_mapping_refuses_duplicate_drives_and_retained_dc_aliases_with_raw_pairs() {
    let limits = hb::AcceleratedLimits::default();
    let tones = [
        Tone {
            mode: vec![1, 0],
            phase_rad: 0.,
        },
        Tone {
            mode: vec![0, 1],
            phase_rad: 0.,
        },
    ];
    assert!(hb::Lattice::new_accelerated(vec![1., 1.], vec![1, 1], 2, &limits).is_err());
    let duplicate =
        hb::Lattice::new_accelerated(vec![1., 1. + 1e-12], vec![1, 1], 2, &limits).unwrap();
    let error =
        spectral::check_periodic_power_mapping(&duplicate, &tones, 1., &limits).unwrap_err();
    let Error::AnalysisFailure { receipt, .. } = error else {
        panic!("missing collision receipt")
    };
    assert_eq!(receipt["kind"], "duplicate_driven_harmonic");
    assert_eq!(receipt["first_frequency_hz"], 1.);
    assert_eq!(receipt["second_frequency_hz"], 1. + 1e-12);
    let aliases =
        hb::Lattice::new_accelerated(vec![1., 15. / 14. + 1e-13], vec![16, 14], 2, &limits)
            .unwrap();
    let error = spectral::check_periodic_power_mapping(&aliases, &tones, 14., &limits).unwrap_err();
    let Error::AnalysisFailure { receipt, .. } = error else {
        panic!("missing DC collision receipt")
    };
    assert_eq!(receipt["kind"], "retained_lattice_collision");
    assert_eq!(receipt["harmonic_id"], 0);
    assert!(
        receipt["first_mode"] == serde_json::json!([0, 0])
            || receipt["second_mode"] == serde_json::json!([0, 0])
    );
    let mut invalid = duplicate.clone();
    invalid.fundamentals_hz[0] = f64::NAN;
    assert!(spectral::check_periodic_power_mapping(&invalid, &tones, 1., &limits).is_err());
    assert!(spectral::check_periodic_power_mapping(&duplicate, &tones, 1.25, &limits).is_err());
    assert!(
        spectral::check_periodic_power_mapping(&duplicate, &tones, f64::INFINITY, &limits).is_err()
    );
}
