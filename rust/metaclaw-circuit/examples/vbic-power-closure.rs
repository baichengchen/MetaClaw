//! Actual RF transistor power sweep with model-domain and independent time gates.
use metaclaw_circuit::{
    characterization::*,
    devices::vbic::{AmplifierCircuit, IhpRecipe},
    hb, job,
    numerics::NewtonOptions,
    periodic,
};
use serde_json::json;
use std::{fs, path::PathBuf};
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 2 {
        return Err(
            "usage: vbic-power-closure NEW_OUTPUT_DIRECTORY QUALIFIED_PERIODIC_CONTROLS.json"
                .into(),
        );
    }
    let root = PathBuf::from(&args[0]);
    fs::create_dir(&root)?;
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let shooting: periodic::ShootingOptions = serde_json::from_value(raw["shooting"].clone())?;
    if shooting.time.method != periodic::IntegrationMethod::ConstrainedTrBdf2
        || shooting.time.charge_rank != Some(15)
    {
        return Err("qualified full15-direction Lstable control contract required".into());
    }
    let circuit = AmplifierCircuit::ihp_emitter_degenerated(&IhpRecipe::default(), 0.91, 1.2, 20.)?;
    let open_peaks = [0.02f64, 0.05, 0.10, 0.15, 0.18, 0.20];
    let options = hb::AcceleratedOptions {
        newton: NewtonOptions {
            absolute_tolerance: 1e-11,
            relative_tolerance: 0.,
            max_iterations: 100,
            ..Default::default()
        },
        ..Default::default()
    };
    let request = Request {
        lattice: hb::Lattice::new_accelerated(vec![2e9], vec![19], 2, &options.limits)?,
        dc_source: circuit.dc_source.clone(),
        initial_state: circuit.initial_state.clone(),
        state_scales: circuit.state_scales.clone(),
        equation_scales: circuit.equation_scales.clone(),
        termination_current_scale_a: 0.001,
        termination_voltage_scale_v: 1.,
        supplies: circuit.supplies.clone(),
        tones: vec![Tone {
            mode: vec![1],
            phase_rad: 0.,
        }],
        input_per_tone_dbm: open_peaks
            .iter()
            .map(|v| 10. * (v * v / (8. * 50.) * 1000.).log10())
            .collect(),
        terminations: vec![TerminationCase {
            id: "physical-source50-load10".into(),
            source: Termination {
                port: circuit.source_port,
                branches: vec![Branch::Resistor { ohms: 50. }],
            },
            load: Termination {
                port: circuit.load_port,
                branches: vec![Branch::Resistor { ohms: 10. }],
            },
        }],
        controls: Controls {
            refinement_ladder: None,
            harmonic_balance: options,
            aft_tolerance: 1e-6,
            harmonic_tolerance: 1e-6,
            orbit: OrbitControls {
                finite_spectral_reference: None,
                period_s: 0.5e-9,
                base_steps: 128,
                time: shooting.time,
                closure_tolerance: 1e-7,
                full_state_refinement_tolerance: 1e-3,
                output_waveform_tolerance: 1e-3,
                stability_margin: 1e-5,
                shooting_newton: Some(shooting.newton),
            },
            maximum_points: 16,
            compression_drop_db: 1.,
            require_compression_crossing: true,
            ip3_low_drive_points: 3,
            ip3_slope_tolerance: 0.1,
            require_ip3: false,
            gain_convention: GainConvention::Transducer,
            require_model_limits: true,
            saturation: None,
        },
    };
    let job = job::Request {
        schema: "metaclaw.circuit-request/1".into(),
        require_operating_limits: false,
        network: circuit.network,
        state_scales: circuit.state_scales,
        equation_scales: circuit.equation_scales,
        em: None,
        analysis: job::Analysis::PowerCharacterization { request },
    };
    fs::write(
        root.join("plan.json"),
        serde_json::to_vec_pretty(
            &json!({"purpose":"Distinct PA target for an admitted compression crossing; earlier100ohm family remains uncrossed","model":"unchangedoriginalIHP Nx4 typical27C","vbb_v":0.91,"vcc_v":1.2,"emitter_ohms":20.,"source_ohms":50.,"load_ohms":10.,"carrier_hz":2e9,"open_peaks_v":open_peaks,"new_physics_or_model_fitting":false,"require_all_torus_stress_points":true,"physical_qualified":false,"native_correlation_pending":true}),
        )?,
    )?;
    fs::write(root.join("request.json"), serde_json::to_vec_pretty(&job)?)?;
    match job::execute(job) {
        Ok(result) => {
            fs::write(
                root.join("result.json"),
                serde_json::to_vec_pretty(&result)?,
            )?;
            println!(
                "{}",
                json!({"status":result["status"],"complete_wall_s":result["result"]["numerical"]["complete_wall_s"],"compression":result["result"]["numerical"]["cases"][0]["compression"]})
            );
            Ok(())
        }
        Err(error) => {
            let receipt = match &error {
                metaclaw_circuit::Error::AnalysisFailure { receipt, .. } => receipt.clone(),
                _ => serde_json::Value::Null,
            };
            fs::write(
                root.join("failure.json"),
                serde_json::to_vec_pretty(
                    &json!({"error":error.to_string(),"numerical_receipt":receipt}),
                )?,
            )?;
            Err(error.into())
        }
    }
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
