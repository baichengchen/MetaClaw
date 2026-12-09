//! Real public JSON jobs: target-transistor mixing or a declared passive coax.
use metaclaw_circuit::{
    DaeModel,
    devices::vbic::{AmplifierCircuit, IhpRecipe},
    hb,
    job::{self, Analysis, Coefficient, HarmonicObservation},
    network::Element,
    numerics::NewtonOptions,
};
use serde_json::json;
use std::{fs, path::PathBuf, time::Instant};
fn mixing_metrics(root: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let summary: serde_json::Value = serde_json::from_slice(&fs::read(root.join("RESULT.json"))?)?;
    let jobs = summary["jobs"].as_array().ok_or("actual job roster")?;
    if jobs.len() != 3 {
        return Err("three original mixing power levels required".into());
    }
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut measurements = Vec::new();
    for job in jobs {
        let result: serde_json::Value = serde_json::from_slice(&fs::read(
            root.join(job["result_file"].as_str().ok_or("result path")?),
        )?)?;
        let lattice: hb::Lattice =
            serde_json::from_value(result["result"]["numerical"]["lattice"].clone())?;
        let state: hb::Spectrum =
            serde_json::from_value(result["result"]["physical_state_spectrum"].clone())?;
        if lattice.fundamentals_hz != vec![2e9, 2.01e9]
            || result["result"]["observations"]["accepted"] != true
        {
            return Err("mixing source/refinement binding".into());
        }
        let dbm = |mode: &[i32]| -> Result<f64, Box<dyn std::error::Error>> {
            let v = num_complex::Complex64::from(state.get_accelerated(
                &lattice,
                &hb::AcceleratedLimits::default(),
                5,
                mode,
            )?);
            let p = 2. * v.norm_sqr() / 50.;
            if p <= 0. || !p.is_finite() {
                return Err("resolved positive mixing power".into());
            }
            Ok(10. * (p * 1000.).log10())
        };
        let input = job["input_dbm"].as_f64().ok_or("input power")?;
        let f1 = dbm(&[1, 0])?;
        let f2 = dbm(&[0, 1])?;
        let imlow = dbm(&[2, -1])?;
        let imhigh = dbm(&[-1, 2])?;
        lower.push(metaclaw_circuit::rf::IntermodPoint {
            input_per_tone_dbm: input,
            fundamental_dbm: f1,
            im3_dbm: imlow,
        });
        upper.push(metaclaw_circuit::rf::IntermodPoint {
            input_per_tone_dbm: input,
            fundamental_dbm: f2,
            im3_dbm: imhigh,
        });
        measurements.push(json!({"input_per_tone_dbm":input,"fundamental_output_dbm":[f1,f2],"im3_output_dbm":[imlow,imhigh]}));
    }
    let value = json!({"schema":"metaclaw.actual-ihp-mixing-characterization/1","measurements":measurements,"lower":metaclaw_circuit::rf::third_order_intercept(&lower,0.1)?,"upper":metaclaw_circuit::rf::third_order_intercept(&upper,0.1)?,"physical_qualified":false,"time_stability_admitted":false,"independent_native_mixing_qualified":false});
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(root.join("IP3.json"))?;
    file.write_all(&serde_json::to_vec_pretty(&value)?)?;
    file.sync_all()?;
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() == 2 && args[0] == "--postprocess" {
        return mixing_metrics(&PathBuf::from(&args[1]));
    }
    if !(1..=2).contains(&args.len()) {
        return Err("usage: vbic-rf-jobs NEW_OUTPUT_DIRECTORY [COAX_FIT.json]".into());
    }
    let root = PathBuf::from(&args[0]);
    fs::create_dir(&root)?;
    let started = Instant::now();
    let mut circuit =
        AmplifierCircuit::ihp_emitter_degenerated(&IhpRecipe::default(), 1.16, 1.4, 100.)?;
    let em = if args.len() == 2 {
        let fit: metaclaw_circuit::coupling::fit::FitReport =
            serde_json::from_slice(&fs::read(&args[1])?)?;
        if !fit.accepted || fit.model.state_units.iter().any(|u| u != "sqrt(J)") {
            return Err("expected accepted energy-normalized passive reference realization".into());
        }
        let (network, embedding) = circuit.network.with_added_nodes(1)?;
        circuit.network = network;
        circuit.initial_state = embedding.extend(&circuit.initial_state, &[0.])?;
        circuit.dc_source = embedding.extend(&circuit.dc_source, &[0.])?;
        circuit.state_scales = embedding.extend(&circuit.state_scales, &[1.])?;
        circuit.equation_scales = embedding.extend(&circuit.equation_scales, &[0.001])?;
        for supply in &mut circuit.supplies {
            supply.branch_current_state = embedding.map_state(supply.branch_current_state)?;
        }
        let output = circuit.load_port.positive;
        circuit.load_port.positive = 7;
        let mut binding = fit.extraction.binding.clone();
        binding.circuit_id =
            "original-IHP-Nx4-100ohm-emitter-VBB1.16-VCC1.4-Cout1nF-source50-load50".into();
        let n = fit.model.states;
        circuit
            .initial_state
            .resize(circuit.network.dimension() + n, 0.);
        circuit
            .dc_source
            .resize(circuit.network.dimension() + n, 0.);
        // Energy coordinate sqrt(J), explicit1pJ scale. Its equation is sqrt(J)/s.
        circuit
            .state_scales
            .resize(circuit.network.dimension() + n, 1e-6);
        circuit
            .equation_scales
            .resize(circuit.network.dimension() + n, 1e3);
        Some(job::EmBlock {
            realization: fit.model,
            resources: Default::default(),
            terminals: vec![
                metaclaw_circuit::coupling::TerminalPair {
                    positive: output,
                    negative: None,
                },
                metaclaw_circuit::coupling::TerminalPair {
                    positive: 7,
                    negative: None,
                },
            ],
            binding,
        })
    } else {
        None
    };
    for port in [&circuit.source_port, &circuit.load_port] {
        circuit.network.elements.push(Element::Resistor {
            positive: Some(port.positive),
            negative: port.negative,
            ohms: 50.,
        });
    }
    let options = hb::AcceleratedOptions {
        newton: NewtonOptions {
            absolute_tolerance: 1e-12,
            relative_tolerance: 0.,
            max_iterations: 100,
            ..Default::default()
        },
        ..Default::default()
    };
    let frequencies = if em.is_some() {
        vec![2e9]
    } else {
        vec![2e9, 2.01e9]
    };
    let base_order = if em.is_some() { 5 } else { 3 };
    let lattice = hb::Lattice::new_accelerated(
        frequencies.clone(),
        vec![base_order; frequencies.len()],
        3,
        &options.limits,
    )?;
    let levels = if em.is_some() {
        vec![-10.]
    } else {
        vec![-40., -35., -30.]
    };
    fs::write(
        root.join("plan.json"),
        serde_json::to_vec_pretty(
            &json!({"model":"unchanged originalIHP Nx4 typical27C","topology":"100ohm emitter,VBB1.16,VCC1.4,50ohm source/load,1nFcouplers,100nH1mOhmchokes","frequencies_hz":frequencies,"input_per_tone_dbm":levels,"retained_orders":[base_order,7],"aft_density":"3→6 independently at each order","newton_absolute_scaled":options.newton.absolute_tolerance,"newton_relative":0.,"full_scaled_state_aft":1e-7,"full_scaled_state_order":1e-6,"observed_complex_relative":0.001,"observed_complex_absolute_v":1e-13,"full_torus_card_stress_required":true,"physical_qualified":false,"em_reference_only":em.is_some(),"time_stability_admitted":false}),
        )?,
    )?;
    let mut results = Vec::new();
    for level in levels {
        let peak = (8. * 50. * 10f64.powf(level / 10.) / 1000.).sqrt();
        let zero = vec![0; frequencies.len()];
        let mut source = circuit
            .dc_source
            .iter()
            .enumerate()
            .map(|(equation, re)| Coefficient {
                equation,
                mode: zero.clone(),
                re: *re,
                im: 0.,
            })
            .collect::<Vec<_>>();
        for axis in 0..frequencies.len() {
            let mut mode = zero.clone();
            mode[axis] = 1;
            source.push(Coefficient {
                equation: circuit.source_port.positive,
                mode,
                re: peak / (2. * 50.),
                im: 0.,
            });
        }
        let modes = if em.is_some() {
            vec![vec![1], vec![2], vec![3]]
        } else {
            vec![vec![1, 0], vec![0, 1], vec![2, -1], vec![-1, 2]]
        };
        let mut observations = vec![HarmonicObservation {
            port: circuit.load_port.clone(),
            modes: modes.clone(),
            relative_tolerance: 0.001,
            absolute_tolerance_v: 1e-13,
        }];
        if em.is_some() {
            observations.push(HarmonicObservation {
                port: metaclaw_circuit::characterization::Port {
                    positive: 5,
                    negative: None,
                },
                modes,
                relative_tolerance: 0.001,
                absolute_tolerance_v: 1e-13,
            });
        }
        let request = job::Request {
            schema: "metaclaw.circuit-request/1".into(),
            require_operating_limits: false,
            network: circuit.network.clone(),
            state_scales: circuit.state_scales.clone(),
            equation_scales: circuit.equation_scales.clone(),
            em: em.clone(),
            analysis: Analysis::HbRefined {
                lattice: lattice.clone(),
                source,
                initial_physical_state: circuit.initial_state.clone(),
                initial_fourier_guess: None,
                options: options.clone(),
                aft_tolerance: 1e-7,
                harmonic_tolerance: 1e-6,
                refinement_ladder: None,
                higher_orders: if em.is_some() { Some(vec![7]) } else { None },
                require_model_limits: true,
                observations,
            },
        };
        let name = format!("input{level:+.0}dBm");
        fs::write(
            root.join(format!("{name}-request.json")),
            serde_json::to_vec_pretty(&request)?,
        )?;
        match job::execute(request) {
            Ok(result) => {
                fs::write(
                    root.join(format!("{name}-result.json")),
                    serde_json::to_vec_pretty(&result)?,
                )?;
                println!(
                    "RF_JOB {}",
                    json!({"input_dbm":level,"status":result["status"],"wall_s":started.elapsed().as_secs_f64(),"states":circuit.state_scales.len()})
                );
                results.push(json!({"input_dbm":level,"status":result["status"],"result_file":format!("{name}-result.json")}));
            }
            Err(error) => {
                fs::write(
                    root.join(format!("{name}-failure.json")),
                    serde_json::to_vec_pretty(
                        &json!({"error":error.to_string(),"numerical_receipt":match &error{metaclaw_circuit::Error::AnalysisFailure{receipt,..}=>receipt.clone(),_=>serde_json::Value::Null}}),
                    )?,
                )?;
                return Err(error.into());
            }
        }
    }
    fs::write(
        root.join("RESULT.json"),
        serde_json::to_vec_pretty(
            &json!({"completed":true,"jobs":results,"wall_s":started.elapsed().as_secs_f64(),"physical_qualified":false,"time_stability_admitted":false}),
        )?,
    )?;
    if em.is_none() {
        mixing_metrics(&root)?;
    }
    Ok(())
}
