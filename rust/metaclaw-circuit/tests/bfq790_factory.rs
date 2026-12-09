//! Manufactured source/operator fixtures, never transistor-circuit qualification.
use metaclaw_circuit::{
    characterization::{Branch, Termination, terminations::TerminatedModel},
    devices::vbic::standard::*,
    periodic::NoiseModel,
    *,
};
fn recipe(emitter: EmitterConnection, thermal_profile: ThermalProfile) -> Bfq790AmplifierRecipe {
    Bfq790AmplifierRecipe {
        compatibility_profile: Bfq790CompatibilityProfile::LiteralCommittee12,
        thermal_profile,
        numerical_region: ProspectiveNumericalRegion {
            name: "source-unit fixture, not campaign".into(),
            provenance:
                "FACTORY_SOURCE_TEST_PLAN.json manufactured algebraic source/operator fixture"
                    .into(),
            external_vbe_v: [-1., 1.2],
            external_vce_v: [-1., 3.],
            junction_temperature_k: [290., 350.],
            signed_total_collector_current_a: [-1., 1.],
            maximum_frequency_hz: 6e9,
        },
        ambient_temperature_k: 298.15,
        vcc_v: 2.5,
        vbb_v: 0.7,
        emitter,
        base_bias_choke: BiasChoke {
            henries: 2.5e-5,
            winding_ohms: 0.25,
        },
        collector_bias_choke: BiasChoke {
            henries: 5e-5,
            winding_ohms: 0.5,
        },
        input_coupling_farads: 1e-6,
        output_coupling_farads: 0.47e-6,
        source_ohms: 50.,
        load_ohms: 68.,
        scales: AmplifierScales {
            voltage_state_v: 1.,
            branch_current_a: 0.1,
            excess_phase_current_equivalent_a: 0.1,
            temperature_rise_k: 10.,
            electrical_equation_a: 0.1,
            voltage_equation_v: 1.,
            thermal_equation: if thermal_profile == ThermalProfile::Isothermal {
                ThermalEquationScale::IsothermalConstraint { kelvin: 1. }
            } else {
                ThermalEquationScale::SelfHeatingPower { watts: 0.1 }
            },
        },
    }
}
#[test]
fn all_explicit_factory_topologies_states_scales_currents_and_noise_are_bound() {
    for emitter in [
        EmitterConnection::Grounded,
        EmitterConnection::Resistor { ohms: 0.1 },
    ] {
        for profile in [
            ThermalProfile::Isothermal,
            ThermalProfile::SelfHeatingCard2015,
        ] {
            let base = recipe(emitter, profile).build().unwrap();
            let grounded = matches!(emitter, EmitterConnection::Grounded);
            assert_eq!(base.network.dimension(), if grounded { 33 } else { 34 });
            assert_eq!(base.network.elements.len(), if grounded { 20 } else { 21 });
            base.validate().unwrap();
            let voltage = base.voltage_form().unwrap();
            assert_eq!(voltage.network.dimension(), if grounded { 35 } else { 36 });
            voltage.validate().unwrap();
            assert_eq!(voltage.package.formal_cbe_to_physical_pins, [3, 1, 2]);
            assert_eq!(
                voltage.package.branch_names.len(),
                voltage.network.elements.len()
            );
            let directions = voltage.symbolic_charge_directions().unwrap();
            assert_eq!(directions.len(), 22);
            assert!(
                directions
                    .iter()
                    .all(|d| d.len() == voltage.network.dimension())
            );
            assert!(
                directions
                    .iter()
                    .all(|d| d[voltage.package.thermal_state] == 0.)
            );
            let matrix = nalgebra::DMatrix::from_fn(
                voltage.network.dimension(),
                directions.len(),
                |r, c| directions[c][r],
            );
            assert!(
                matrix
                    .svd(false, false)
                    .singular_values
                    .iter()
                    .all(|v| *v > 1e-9)
            );
            let k = voltage.package.core_internal_range[0];
            assert_eq!(voltage.state_scales[k + 7], 0.1);
            assert_eq!(voltage.state_scales[k + 8], 0.1);
            assert_eq!(voltage.state_scales[k + 9], 10.);
            assert_eq!(
                voltage.equation_scales[k + 9],
                if profile == ThermalProfile::Isothermal {
                    1.
                } else {
                    0.1
                }
            );
            let mut state = voltage.initial_state.clone();
            for (i, amp) in [0.02, 0.001, -0.021].into_iter().enumerate() {
                state[voltage.package.external_cbe_current_into_package[i].state] = -amp;
            }
            assert_eq!(
                voltage.package_terminal_currents_a(&state).unwrap(),
                [0.02, 0.001, -0.021]
            );
            let noise = voltage
                .noise_model(298.15, devices::bjt::BjtThermalConvention::Xyce710Legacy)
                .unwrap();
            assert_eq!(noise.channel_names().len(), if grounded { 22 } else { 23 });
            let encoded = serde_json::to_value(&voltage).unwrap();
            let restored: Bfq790VoltageForm = serde_json::from_value(encoded.clone()).unwrap();
            restored.validate().unwrap();
            assert_eq!(serde_json::to_value(restored).unwrap(), encoded);
            let mut bad = voltage.clone();
            bad.package.external_cbe_current_into_package[0].factor = 1.;
            assert!(bad.validate().is_err());
        }
    }
}
#[test]
fn thevenin_and_norton_full_operators_and_branch_power_match_without_solving() {
    let base = recipe(
        EmitterConnection::Resistor { ohms: 0.1 },
        ThermalProfile::Isothermal,
    )
    .build()
    .unwrap();
    let voltage = base.voltage_form().unwrap();
    let source = Termination {
        port: base.source_port.clone(),
        branches: vec![Branch::Resistor {
            ohms: base.recipe.source_ohms,
        }],
    };
    let load = Termination {
        port: base.load_port.clone(),
        branches: vec![Branch::Resistor {
            ohms: base.recipe.load_ohms,
        }],
    };
    let norton = TerminatedModel {
        circuit: &base.network,
        source: &source,
        load: &load,
    };
    let mut state = base.initial_state.clone();
    state[base.source_port.positive] = 0.02;
    state[base.load_port.positive] = 0.3;
    let derivative = (0..state.len())
        .map(|i| (i as f64 + 1.) * 1e3)
        .collect::<Vec<_>>();
    let (_, embedding) = base.network.with_added_nodes(1).unwrap();
    let mut full = embedding.extend(&state, &[0.12]).unwrap();
    full.push(-(0.12 - 0.02) / 50.);
    let mut dfull = embedding.extend(&derivative, &[1e4]).unwrap();
    dfull.push(0.);
    let mut qn = vec![0.; state.len()];
    let mut fnorton = qn.clone();
    norton.charge(&state, &mut qn).unwrap();
    norton.current(&state, &mut fnorton).unwrap();
    fnorton[base.source_port.positive] -= 0.12 / 50.;
    let mut qv = vec![0.; full.len()];
    let mut fv = qv.clone();
    voltage.network.charge(&full, &mut qv).unwrap();
    voltage.network.current(&full, &mut fv).unwrap();
    fv[voltage.rf_source_equation] -= 0.12;
    for i in 0..state.len() {
        let j = embedding.map_state(i).unwrap();
        assert!((qn[i] - qv[j]).abs() < 1e-25 + 1e-12 * qn[i].abs());
        assert!((fnorton[i] - fv[j]).abs() < 1e-14 + 1e-12 * fnorton[i].abs());
    }
    assert!(fv[voltage.rf_source_voltage_node].abs() < 1e-14);
    assert!(fv[voltage.rf_source_equation].abs() < 1e-14);
    let readback = voltage.branch_power_readback(&full, &dfull).unwrap();
    assert_eq!(readback.len(), voltage.network.elements.len() - 1);
    let r = readback.iter().find(|r| r.name == "Rsource").unwrap();
    assert_eq!(r.voltage_v, 0.12 - 0.02);
    assert_eq!(r.current_into_positive_a, (0.12 - 0.02) / 50.);
    assert_eq!(r.absorbed_power_w, r.voltage_v * r.current_into_positive_a);
    assert!(
        readback
            .iter()
            .find(|r| r.name == "Cin")
            .unwrap()
            .current_into_positive_a
            != 0.
    );
}
#[test]
fn public_dc_ac_and_hb_requests_preserve_physical_peak_and_half_coefficient() {
    let voltage = recipe(EmitterConnection::Grounded, ThermalProfile::Isothermal)
        .build()
        .unwrap()
        .voltage_form()
        .unwrap();
    let dc = voltage
        .dc_job(Default::default(), Default::default())
        .unwrap();
    let job::Analysis::Dc { source, .. } = dc.analysis else {
        panic!()
    };
    assert_eq!(source[voltage.rf_source_equation], 0.);
    let ac = voltage
        .ac_job(
            vec![2e6],
            hb::Fourier { re: 0.12, im: 0. },
            Default::default(),
            Default::default(),
        )
        .unwrap();
    let job::Analysis::Ac { excitation, .. } = ac.analysis else {
        panic!()
    };
    assert_eq!(excitation[voltage.rf_source_equation].re, 0.12);
    let request = voltage
        .refined_hb_job(RefinedVoltageDrive {
            lattice: hb::Lattice::new(vec![2e6], vec![3], 2).unwrap(),
            physical_source_peak_v: 0.12,
            phase_rad: 0.,
            options: Default::default(),
            aft_tolerance: 1e-6,
            harmonic_tolerance: 1e-6,
            higher_orders: Some(vec![7]),
            observations: Vec::new(),
        })
        .unwrap();
    let job::Analysis::HbRefined {
        source,
        require_model_limits,
        ..
    } = &request.analysis
    else {
        panic!()
    };
    assert!(*require_model_limits);
    let tone = source
        .iter()
        .find(|s| s.equation == voltage.rf_source_equation && s.mode == [1])
        .unwrap();
    assert_eq!(tone.re, 0.06);
    assert_eq!(tone.im, 0.);
    let json = serde_json::to_value(&request).unwrap();
    let restored: job::Request = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(serde_json::to_value(restored).unwrap(), json);
}
#[test]
fn mismatched_thermal_scale_and_nonfinite_components_refuse() {
    let mut r = recipe(EmitterConnection::Grounded, ThermalProfile::Isothermal);
    r.scales.thermal_equation = ThermalEquationScale::SelfHeatingPower { watts: 0.1 };
    assert!(r.build().is_err());
    let mut r = recipe(EmitterConnection::Grounded, ThermalProfile::Isothermal);
    r.base_bias_choke.henries = f64::NAN;
    assert!(r.build().is_err());
}
#[test]
fn public_power_request_retains_all_explicit_bindings_and_can_prepare_without_solves() {
    let r = recipe(EmitterConnection::Grounded, ThermalProfile::Isothermal);
    let base = r.build().unwrap();
    let controls = characterization::Controls {
        refinement_ladder: None,
        harmonic_balance: Default::default(),
        aft_tolerance: 1e-6,
        harmonic_tolerance: 1e-6,
        orbit: characterization::OrbitControls {
            finite_spectral_reference: None,
            period_s: 0.5e-6,
            base_steps: 512,
            time: periodic::TimeOptions {
                method: periodic::IntegrationMethod::ConstrainedTrBdf2,
                state_scales: base.state_scales.clone(),
                equation_scales: base.equation_scales.clone(),
                charge_rank: Some(22),
                charge_row_basis: base.symbolic_charge_directions().unwrap(),
                ..Default::default()
            },
            closure_tolerance: 1e-9,
            full_state_refinement_tolerance: 1e-6,
            output_waveform_tolerance: 1e-6,
            stability_margin: 1e-6,
            shooting_newton: None,
        },
        maximum_points: 16,
        compression_drop_db: 1.,
        require_compression_crossing: true,
        ip3_low_drive_points: 3,
        ip3_slope_tolerance: 0.1,
        require_ip3: false,
        gain_convention: characterization::GainConvention::Transducer,
        require_model_limits: true,
        saturation: Some(characterization::SaturationControls {
            maximum_absolute_slope_db_per_db: 0.1,
            minimum_consecutive_intervals: 2,
            require_plateau: true,
        }),
    };
    let request = base
        .power_job(
            hb::Lattice::new(vec![2e6], vec![3], 2).unwrap(),
            vec![characterization::Tone {
                mode: vec![1],
                phase_rad: 0.,
            }],
            vec![-50., -40., -30., -20.],
            controls,
        )
        .unwrap();
    let job::Analysis::PowerCharacterization { request: power } = &request.analysis else {
        panic!()
    };
    assert_eq!(power.supplies.len(), 2);
    assert_eq!(power.terminations.len(), 1);
    assert_eq!(power.terminations[0].source.port, base.source_port);
    assert_eq!(power.terminations[0].load.port, base.load_port);
    assert_eq!(request.network.dimension(), 33);
    let json = serde_json::to_value(&request).unwrap();
    let restored: job::Request = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(serde_json::to_value(restored).unwrap(), json);
    if let Ok(path) = std::env::var("BFQ_FACTORY_PREPARATION_SPEC") {
        use std::io::Write;
        let spec = serde_json::json!({"recipe":r,"analysis":{"kind":"dc","options":numerics::NewtonOptions::default(),"backend":linear::LinearBackend::default()}});
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap()
            .write_all(&serde_json::to_vec_pretty(&spec).unwrap())
            .unwrap();
    }
    // No job::execute call: this is request preparation and binding only.
}
#[test]
fn compatibility_selection_is_orthogonal_and_keeps_literal_json_and_noise() {
    for thermal in [
        ThermalProfile::Isothermal,
        ThermalProfile::SelfHeatingCard2015,
    ] {
        let mut r = recipe(EmitterConnection::Grounded, thermal);
        assert!(
            serde_json::to_value(&r)
                .unwrap()
                .get("compatibility_profile")
                .is_none()
        );
        r.compatibility_profile = Bfq790CompatibilityProfile::Ngspice44EffectiveV1;
        let base = r.build().unwrap();
        let voltage = base.voltage_form().unwrap();
        assert_eq!(voltage.network.dimension(), 35);
        assert_eq!(
            voltage.symbolic_charge_directions().unwrap().len(),
            if thermal == ThermalProfile::Isothermal {
                22
            } else {
                23
            }
        );
        let network::Element::StandardVbic { parameters, .. } =
            &base.network.elements[base.package.device_element]
        else {
            panic!()
        };
        assert_eq!(
            parameters.compatibility_profile(),
            Some(Bfq790CompatibilityProfile::Ngspice44EffectiveV1)
        );
        assert_eq!(parameters.compatibility_audit().unwrap().overrides.len(), 2);
        assert!(
            voltage
                .noise_model(298.15, devices::bjt::BjtThermalConvention::Si2019)
                .is_err()
        );
        let json = serde_json::to_value(&r).unwrap();
        assert_eq!(json["compatibility_profile"], "ngspice44_effective_v1");
        let restored: Bfq790AmplifierRecipe = serde_json::from_value(json).unwrap();
        restored.build().unwrap();
        let literal = recipe(EmitterConnection::Grounded, thermal)
            .build()
            .unwrap()
            .voltage_form()
            .unwrap();
        assert!(
            literal
                .noise_model(298.15, devices::bjt::BjtThermalConvention::Si2019)
                .is_ok()
        );
    }
}
