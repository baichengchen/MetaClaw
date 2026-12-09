//! Actual unchanged IHP transistor plus causal coax model, finite-harmonic only.
use metaclaw_circuit::{
    DaeModel,
    coupling::{
        Binding, CoupledModel, CouplingResourceLimits, TerminalPair,
        coax::{CoaxReduction, PlanarCoaxReduction},
        fit::FitReport,
    },
    devices::vbic::{AmplifierCircuit, IhpRecipe},
    hb, linear,
    network::{Element, ScaledModel},
    numerics::NewtonOptions,
};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 && args.len() != 3 {
        return Err("usage: coax-transistor-hb PASSIVE_MODEL.json NEW_OUTPUT_DIRECTORY [EXPLICIT_RESOURCE_LIMITS.json]".into());
    }
    let resource_limits: CouplingResourceLimits = if args.len() == 3 {
        serde_json::from_slice(&fs::read(&args[2])?)?
    } else {
        Default::default()
    };
    resource_limits.validate()?;
    let input: Value = serde_json::from_slice(&fs::read(&args[0])?)?;
    let (model, mut binding, producer) = if input["schema"]
        == "metaclaw.uniform-coax-passive-reduction/1"
        || input["schema"] == "metaclaw.uniform-coax-planar-completion/1"
    {
        let (model, geometry, controls, kind) =
            if input["schema"] == "metaclaw.uniform-coax-planar-completion/1" {
                let r: PlanarCoaxReduction = serde_json::from_value(input)?;
                (
                    r.model,
                    r.geometry,
                    serde_json::to_value(r.controls)?,
                    "dc_completed_planar_surface_diffusion",
                )
            } else {
                let r: CoaxReduction = serde_json::from_value(input)?;
                (
                    r.model,
                    r.geometry,
                    serde_json::to_value(r.controls)?,
                    "analytical_geometry_diffusion_reduction",
                )
            };
        geometry.validate()?;
        let binding = Binding {
            geometry_id: "uniform-coax-explicit-SI-geometry-retained-in-producer".into(),
            extraction_id: controls["plan_identity"]
                .as_str()
                .ok_or("explicit source-law plan identity")?
                .into(),
            circuit_id: "actual-IHP-composition".into(),
            port_names: vec!["P1".into(), "P2".into()],
            reference_planes: vec![
                "z=0m:annular-endplane".into(),
                format!("z={}m:annular-endplane", geometry.length_m),
            ],
            reference_ohms: vec![geometry.reference_ohms; 2],
            wave_convention: "power-rms:+jwt".into(),
        };
        let producer = json!({"kind":kind, "geometry":geometry,"controls":controls,
            "minimum_admitted_rf_hz":model.minimum_hz,"dc_valid":model.dc_valid,"native_calibrated":false});
        (model, binding, producer)
    } else {
        let fit: FitReport = serde_json::from_value(input)?;
        if !fit.accepted {
            return Err("accepted passive fit required".into());
        }
        (
            fit.model,
            fit.extraction.binding,
            json!({"kind":"sampled_admittance_fit", "physical_qualified":false}),
        )
    };
    model.validate_with_limits(&resource_limits)?;
    if !model.dc_valid {
        return Err("independent DC model required".into());
    }
    let output = PathBuf::from(&args[1]);
    fs::create_dir(&output)?;
    let amplifier =
        AmplifierCircuit::ihp_emitter_degenerated(&IhpRecipe::default(), 1.16, 1.4, 100.)?;
    let (mut network, map) = amplifier.network.with_added_nodes(1)?;
    let load = amplifier.network.node_count;
    network.elements.extend([
        Element::Resistor {
            positive: Some(2),
            negative: None,
            ohms: 50.,
        },
        Element::Resistor {
            positive: Some(load),
            negative: None,
            ohms: 50.,
        },
    ]);
    network.validate()?;
    let core = network.dimension();
    let n = core + model.states;
    let mut dc = map.extend(&amplifier.dc_source, &[0.])?;
    dc.resize(n, 0.);
    let mut initial = map.extend(&amplifier.initial_state, &[0.])?;
    initial.resize(n, 0.);
    let mut state_scales = map.extend(&amplifier.state_scales, &[1.])?;
    state_scales.resize(n, 1e-8);
    let mut equation_scales = map.extend(&amplifier.equation_scales, &[0.001])?;
    equation_scales.resize(n, 1e4);
    binding.circuit_id = "unchanged-IHP-nx4-vbb1.16-vcc1.4-Re100-source50-coax-load50".into();
    let coupled = CoupledModel::new_with_limits(
        network.clone(),
        model.clone(),
        vec![
            TerminalPair {
                positive: 5,
                negative: None,
            },
            TerminalPair {
                positive: load,
                negative: None,
            },
        ],
        binding.clone(),
        &[0., 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14e9],
        resource_limits,
    )?;
    let scaled = ScaledModel {
        model: coupled,
        state_scales: state_scales.clone(),
        equation_scales,
    };
    let newton = NewtonOptions {
        absolute_tolerance: 1e-9,
        relative_tolerance: 1e-10,
        max_iterations: 100,
        ..Default::default()
    };
    let scaled_dc = scaled.scale_source(&dc)?;
    let initial: Vec<_> = initial
        .iter()
        .zip(&state_scales)
        .map(|(a, b)| a / b)
        .collect();
    let point = linear::operating_point(&scaled, &scaled_dc, &initial, &newton)?;
    let mut reports = Vec::new();
    let mut results = Vec::new();
    for (order, oversample) in [(3, 4), (5, 4), (7, 4), (7, 8)] {
        let mut options = hb::AcceleratedOptions {
            newton: newton.clone(),
            ..Default::default()
        };
        if resource_limits.maximum_passive_states > 128 {
            options.limits.maximum_states = 256;
        }
        options.krylov.relative_tolerance = 1e-11;
        options.krylov.absolute_tolerance = 1e-13;
        let lattice =
            hb::Lattice::new_accelerated(vec![2e9], vec![order], oversample, &options.limits)?;
        let mut source = hb::Spectrum::zeros_accelerated(n, &lattice, &options.limits)?;
        let mut seed = hb::Spectrum::zeros_accelerated(n, &lattice, &options.limits)?;
        for (i, &source_dc) in scaled_dc.iter().enumerate() {
            source.set_accelerated(
                &lattice,
                &options.limits,
                i,
                &[0],
                hb::Fourier {
                    re: source_dc,
                    im: 0.,
                },
            )?;
            seed.set_accelerated(
                &lattice,
                &options.limits,
                i,
                &[0],
                hb::Fourier {
                    re: point.state[i],
                    im: 0.,
                },
            )?;
        }
        // -30dBm available at a physical50ohm Thevenin source:0.02V peak.
        let physical_source_coefficient = 0.02 / (2. * 50.);
        source.set_accelerated(
            &lattice,
            &options.limits,
            2,
            &[1],
            hb::Fourier {
                re: physical_source_coefficient / scaled.equation_scales[2],
                im: 0.,
            },
        )?;
        let report = hb::solve_accelerated(&scaled, &lattice, &source, &options, Some(&seed))?;
        fs::write(
            output.join(format!("hb-h{order}-os{oversample}.json")),
            serde_json::to_vec_pretty(&report)?,
        )?;
        let solution = report
            .solution
            .as_ref()
            .ok_or("HB failed; original report retained")?;
        let modes = lattice.modes_accelerated(&options.limits)?;
        let frequencies = lattice.frequencies_accelerated(&options.limits)?;
        let h = modes.len();
        let phasor = |state: usize, k: usize| {
            C::from(solution.spectrum.coefficients[state * h + k]) * state_scales[state]
        };
        let mut harmonics = Vec::new();
        let mut em_power = 0.;
        for harmonic in 0..=order {
            let index = modes
                .iter()
                .position(|m| m == &vec![harmonic as i32])
                .ok_or("mode")?;
            let factor = if harmonic == 0 { 1. } else { 2_f64.sqrt() };
            let em = model.port_power_with_limits(
                2e9 * harmonic as f64,
                &[phasor(5, index) * factor, phasor(load, index) * factor],
                &resource_limits,
            )?;
            em_power += em.entering_w;
            harmonics.push(json!({"harmonic":harmonic,"frequency_hz":2e9*harmonic as f64,
                "load_power_w":factor.powi(2)*phasor(load,index).norm_sqr()/50.,"em_net_entering_w":em.entering_w}));
        }
        let samples = solution.nonlinear_samples;
        let mut resistor_power = 0.;
        let mut transistor_power = 0.;
        let mut supply_power = 0.;
        let mut rf_generator_power = 0.;
        let mut all_domain = true;
        for sample in 0..samples {
            let time = sample as f64 / (samples as f64 * 2e9);
            let mut state = vec![0.; n];
            let mut derivative = vec![0.; n];
            for i in 0..n {
                for (k, &frequency) in frequencies.iter().enumerate() {
                    let phase = C::from_polar(1., std::f64::consts::TAU * frequency * time);
                    let value = phasor(i, k) * phase;
                    state[i] += value.re;
                    derivative[i] += (C::new(0., std::f64::consts::TAU * frequency) * value).re;
                }
            }
            all_domain &= scaled
                .model
                .operating_limits(&state, &derivative)?
                .iter()
                .all(|p| p.within_model_domain);
            rf_generator_power += state[2] * 0.0004 * (std::f64::consts::TAU * 2e9 * time).cos();
            for supply in &amplifier.supplies {
                let branch = map.map_state(supply.branch_current_state)?;
                supply_power -= supply.voltage.voltage(&state)?
                    * state[branch]
                    * supply.current_into_positive_factor;
            }
            for (index, element) in network.elements.iter().enumerate() {
                match element {
                    Element::Resistor {
                        positive,
                        negative,
                        ohms,
                    } => {
                        let v =
                            positive.map_or(0., |i| state[i]) - negative.map_or(0., |i| state[i]);
                        resistor_power += v * v / ohms;
                    }
                    Element::Inductor { series_ohms, .. } => {
                        resistor_power +=
                            state[network.branch_equation(index)?].powi(2) * series_ohms
                    }
                    Element::Vbic {
                        terminals,
                        parameters,
                        ambient_temperature_k,
                    } => {
                        let map: Vec<_> = terminals
                            .iter()
                            .copied()
                            .chain(network.internal_state_range(index)?.map(Some))
                            .collect();
                        let x: Vec<_> = map.iter().map(|p| p.map_or(0., |i| state[i])).collect();
                        let dx: Vec<_> = map
                            .iter()
                            .map(|p| p.map_or(0., |i| derivative[i]))
                            .collect();
                        let e = parameters.evaluate(&x, *ambient_temperature_k)?;
                        for (pin, &voltage) in x.iter().enumerate().take(4) {
                            let current = e.current[pin]
                                + e.charge_jacobian[pin]
                                    .iter()
                                    .zip(&dx)
                                    .map(|(q, v)| q * v)
                                    .sum::<f64>();
                            transistor_power += voltage * current;
                        }
                    }
                    _ => {}
                }
            }
        }
        let div = samples as f64;
        resistor_power /= div;
        transistor_power /= div;
        supply_power /= div;
        rf_generator_power /= div;
        let delivered = supply_power + rf_generator_power;
        let closure = (delivered - resistor_power - transistor_power - em_power).abs()
            / delivered.abs().max(1e-30);
        let fundamental = harmonics[1]["load_power_w"].as_f64().ok_or("power")?;
        results.push(fundamental);
        reports.push(json!({"order":order,"oversample":oversample,"aft_samples":samples,"residual_norm":solution.residual_norm,
            "device_model_domain_all_aft_samples":all_domain,"harmonics":harmonics,
            "power_w":{"dc_sources_delivered":supply_power,"rf_current_source_delivered":rf_generator_power,
                "all_resistors_including_source_load_emitter_choke":resistor_power,"actual_transistor_external_terminal_power":transistor_power,
                "em_network_entering":em_power},"power_closure_relative":closure,
            "numerical_point_accepted":all_domain && closure<=1e-6}));
    }
    let relative = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-30);
    let harmonic_changes = [
        relative(results[0], results[1]),
        relative(results[1], results[2]),
    ];
    let aft_change = relative(results[2], results[3]);
    let accepted = reports
        .iter()
        .all(|p| p["numerical_point_accepted"] == true)
        && harmonic_changes.iter().all(|v| *v <= 0.005)
        && aft_change <= 0.0001;
    fs::write(
        output.join("result.json"),
        serde_json::to_vec_pretty(&json!({
        "schema":"metaclaw.coax-actual-ihp-harmonic-composition/1","binding":binding,"producer":producer,"network":network,
        "node_insertion_rebased_by_identity":true,"total_states":n,"dc_operating_point":point,
        "available_input_dbm":-30.,"harmonic_output_refinement":harmonic_changes,"aft_output_refinement":aft_change,
        "reports":reports,"numerical_composition_accepted":accepted,"explicit_resource_limits":resource_limits,
        "physical_qualified":false,"limitation":"Source of attached model remains its explicit extraction provenance; actual native EM calibration is a separate gate. No time-domain/PSS/stability admission inferred."}))?,
    )?;
    if accepted {
        let mut options = hb::AcceleratedOptions {
            newton: newton.clone(),
            ..Default::default()
        };
        if resource_limits.maximum_passive_states > 128 {
            options.limits.maximum_states = 256;
        }
        options.krylov.relative_tolerance = 1e-11;
        options.krylov.absolute_tolerance = 1e-13;
        let lattice = hb::Lattice::new_accelerated(vec![2e9], vec![3], 4, &options.limits)?;
        let mut source: Vec<_> = dc
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.)
            .map(|(equation, &re)| metaclaw_circuit::job::Coefficient {
                equation,
                mode: vec![0],
                re,
                im: 0.,
            })
            .collect();
        source.push(metaclaw_circuit::job::Coefficient {
            equation: 2,
            mode: vec![1],
            re: 0.02 / (2. * 50.),
            im: 0.,
        });
        let request = metaclaw_circuit::job::Request {
            schema: "metaclaw.circuit-request/1".into(),
            require_operating_limits: false,
            network: network.clone(),
            state_scales: state_scales.clone(),
            equation_scales: scaled.equation_scales.clone(),
            em: Some(metaclaw_circuit::job::EmBlock {
                realization: model.clone(),
                terminals: vec![
                    TerminalPair {
                        positive: 5,
                        negative: None,
                    },
                    TerminalPair {
                        positive: load,
                        negative: None,
                    },
                ],
                binding: binding.clone(),
                resources: resource_limits,
            }),
            analysis: metaclaw_circuit::job::Analysis::HbRefined {
                lattice,
                source,
                initial_physical_state: point
                    .state
                    .iter()
                    .zip(&state_scales)
                    .map(|(v, s)| v * s)
                    .collect(),
                initial_fourier_guess: None,
                options,
                aft_tolerance: 0.0001,
                harmonic_tolerance: 0.005,
                refinement_ladder: None,
                higher_orders: Some(vec![7]),
                require_model_limits: true,
                observations: vec![metaclaw_circuit::job::HarmonicObservation {
                    port: metaclaw_circuit::characterization::Port {
                        positive: load,
                        negative: None,
                    },
                    modes: vec![vec![1], vec![2], vec![3]],
                    relative_tolerance: 0.005,
                    absolute_tolerance_v: 1e-12,
                }],
            },
        };
        fs::write(
            output.join("job-request-hb-refined.json"),
            serde_json::to_vec_pretty(&request)?,
        )?;
    }
    println!(
        "composition accepted {accepted}, harmonic changes {harmonic_changes:?}, AFT change {aft_change}"
    );
    if !accepted {
        return Err("frozen coupled numerical-composition gate failed; report retained".into());
    }
    Ok(())
}
