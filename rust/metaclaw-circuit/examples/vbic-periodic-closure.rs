//! Actual IHP/VBIC full-state periodic, conversion and intrinsic-noise checks.
use metaclaw_circuit::{
    DaeModel, Result,
    devices::{
        bjt::BjtThermalConvention,
        vbic::{AmplifierCircuit, IhpRecipe},
    },
    linear,
    network::{Element, ScaledModel},
    numerics::NewtonOptions,
    periodic::*,
};
use num_complex::Complex64;
use serde_json::json;
use std::{
    f64::consts::TAU,
    io::{BufReader, BufWriter, Write},
    path::PathBuf,
    time::Instant,
};
fn checkpoint(
    directory: &std::path::Path,
    name: &str,
    value: &impl serde::Serialize,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut writer = BufWriter::new(std::fs::File::create(directory.join(name))?);
    serde_json::to_writer(&mut writer, value)?;
    writer.flush()?;
    Ok(())
}
fn phasor(orbit: &PeriodicOrbit, node: usize, frequency: f64) -> Complex64 {
    let count = orbit.trajectory.states.len() - 1;
    orbit
        .trajectory
        .states
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let weight = if i == 0 || i == count { 0.5 } else { 1. };
            Complex64::from_polar(
                2. * weight * x[node] / count as f64,
                -TAU * frequency * i as f64 * orbit.trajectory.step_s,
            )
        })
        .sum()
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let evidence = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("tmp/nonlinear-rf-closure-20261104/periodic/actual-trbdf2-checkpoints")
        });
    std::fs::create_dir_all(&evidence)?;
    let recipe = IhpRecipe::default();
    let mut circuit = AmplifierCircuit::ihp_emitter_degenerated(&recipe, 1.16, 1.4, 100.)?;
    for (port, resistance) in [(&circuit.source_port, 50.), (&circuit.load_port, 50.)] {
        circuit.network.elements.push(Element::Resistor {
            positive: Some(port.positive),
            negative: port.negative,
            ohms: resistance,
        });
    }
    let scaled = ScaledModel {
        model: circuit.network.clone(),
        state_scales: circuit.state_scales.clone(),
        equation_scales: circuit.equation_scales.clone(),
    };
    let n = scaled.dimension();
    let source = scaled.scale_source(&circuit.dc_source)?;
    let initial = circuit
        .initial_state
        .iter()
        .zip(&scaled.state_scales)
        .map(|(x, s)| x / s)
        .collect::<Vec<_>>();
    let dc_options = NewtonOptions {
        absolute_tolerance: 1e-12,
        relative_tolerance: 0.,
        max_iterations: 150,
        ..Default::default()
    };
    let point = linear::operating_point(&scaled, &source, &initial, &dc_options)?;
    checkpoint(
        &evidence,
        "model-dc-input.json",
        &json!({"recipe":recipe,"network":circuit.network,"state_scales":scaled.state_scales,"equation_scales":scaled.equation_scales,"physical_source":circuit.dc_source,"scaled_source":source,"scaled_initial":initial,"dc_state":point.state,"dc_residual":point.residual_norm,"dc_options":dc_options}),
    )?;
    let c = linear::linearize(&scaled, &point, &dc_options)?.capacitance;
    println!(
        "DC_AND_DECLARED_RANK {}",
        json!({"recipe":recipe,"dimensions":n,"declared_charge_rank":15,"scaled_dc_residual":point.residual_norm,"charge_singular_values":c.svd(false,false).singular_values.as_slice(),"physical_state":scaled.physical_state(&point.state)?})
    );
    let carrier = 2e9;
    let peak = 0.0004;
    let input = circuit.source_port.positive;
    let output = circuit.load_port.positive;
    let forcing = |t: f64, out: &mut [f64]| -> Result<()> {
        out.copy_from_slice(&source);
        out[input] += peak / scaled.equation_scales[input] * (TAU * carrier * t).cos();
        Ok(())
    };
    let mut options = ShootingOptions::with_scales(vec![1.; n]);
    options.time.method = IntegrationMethod::ConstrainedTrBdf2;
    options.time.charge_rank = Some(15);
    options.time.maximum_certified_roundoff = None;
    options.time.maximum_linear_workspace_bytes = 128 * 1024 * 1024;
    let device = circuit.network.internal_state_range(0)?;
    let map = |local: usize| match local {
        0 => Some(1),
        1 => Some(0),
        2 => Some(6),
        3 => None,
        _ => Some(device.start + local - 4),
    };
    for (positive, negative) in [
        (7, 8),
        (7, 5),
        (7, 4),
        (6, 9),
        (10, 9),
        (1, 2),
        (1, 0),
        (14, 3),
    ] {
        let mut direction = vec![0.; n];
        if let Some(row) = map(positive) {
            direction[row] += 1. / scaled.equation_scales[row];
        }
        if let Some(row) = map(negative) {
            direction[row] -= 1. / scaled.equation_scales[row];
        }
        options.time.charge_row_basis.push(direction);
    }
    for (a, b) in [(2, 0), (1, 5)] {
        let mut direction = vec![0.; n];
        direction[a] += 1. / scaled.equation_scales[a];
        direction[b] -= 1. / scaled.equation_scales[b];
        options.time.charge_row_basis.push(direction);
    }
    for row in [
        map(11).unwrap(),
        map(12).unwrap(),
        map(13).unwrap(),
        circuit.network.branch_equation(3)?,
        circuit.network.branch_equation(4)?,
    ] {
        let mut direction = vec![0.; n];
        direction[row] = 1. / scaled.equation_scales[row];
        options.time.charge_row_basis.push(direction);
    }
    options.time.newton.absolute_tolerance = 1e-9;
    options.time.newton.relative_tolerance = 0.;
    options.newton.absolute_tolerance = 1e-11;
    options.newton.relative_tolerance = 1e-9;
    options.newton.max_iterations = 60;
    options.closure_tolerance = 1e-7;
    options.continuation_tolerance = 1e-6;
    checkpoint(
        &evidence,
        "controls.json",
        &json!({"shooting":options,"carrier_hz":carrier,"norton_peak_a":peak,"probe_hz":0.25*carrier,"probe_peak_a":1e-6,"source_node":input,"output_node":output,"noise_constants":"xyce710legacy_passive/original_vbic_committee_intrinsic","native_periodic_correlated":false,"physical_qualified":false}),
    )?;
    let mut orbits = Vec::new();
    let mut initial = point.state.clone();
    let mut refinement = Vec::new();
    for steps in [128, 256, 512] {
        let orbit = driven_pss(&scaled, &forcing, &initial, 1. / carrier, steps, &options)?;
        let name = format!("orbit-{steps}.json");
        checkpoint(&evidence, &name, &orbit)?;
        let orbit: PeriodicOrbit =
            serde_json::from_reader(BufReader::new(std::fs::File::open(evidence.join(name))?))?;
        validate_periodic_orbit(&scaled, &orbit, &options.time)?;
        initial = orbit.trajectory.states[0].clone();
        println!(
            "PERIODIC_STAGE {}",
            json!({"steps":steps,"closure":orbit.closure_norm,"continuation":orbit.continuation_norm,"roundoff":orbit.trajectory.roundoff,"output_fundamental":phasor(&orbit,output,carrier).norm(),"wall_s":started.elapsed().as_secs_f64()})
        );
        orbits.push(orbit);
    }
    for pair in orbits.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let mut difference = 0_f64;
        let mut reference = 0_f64;
        for (x, y) in a
            .trajectory
            .states
            .iter()
            .zip(b.trajectory.states.iter().step_by(2))
        {
            for (x, y) in x.iter().zip(y) {
                difference = difference.hypot(x - y);
                reference = reference.hypot(*y);
            }
        }
        let full = difference / reference.max(1e-30);
        let pa = phasor(a, output, carrier);
        let pb = phasor(b, output, carrier);
        let signal = (pa - pb).norm() / pb.norm();
        println!(
            "TIME_REFINEMENT {}",
            json!({"full_state_relative":full,"output_complex_relative":signal})
        );
        assert!(
            full < 0.005 && signal < 0.005,
            "actual device grid gate: full={full}, output={signal}"
        );
        refinement.push(json!({"full":full,"output":signal}));
    }
    let orbit = orbits.last().unwrap();
    let offset = 0.25 * carrier;
    let mut excitation = vec![Complex64::default(); n];
    excitation[input] = Complex64::new(1. / scaled.equation_scales[input], 0.);
    let pac = periodic_small_signal(
        &scaled,
        orbit,
        &excitation,
        offset,
        &[-1, 0, 1],
        &options.time,
    )?;
    checkpoint(
        &evidence,
        "pac.json",
        &json!({"orders":pac.sideband_orders,"sidebands":pac.sideband_states.iter().map(|row|row.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>()).collect::<Vec<_>>(),"maximum_original_equation_relative_residual":pac.maximum_equation_relative_residual,"bloch_closure":pac.bloch_closure_norm}),
    )?;
    let epsilon = 1e-6;
    let mut perturbed = Vec::new();
    for sign in [-1., 1.] {
        let probe = |t: f64, out: &mut [f64]| -> Result<()> {
            forcing(t, out)?;
            out[input] += sign * epsilon / scaled.equation_scales[input] * (TAU * offset * t).cos();
            Ok(())
        };
        let actual = driven_pss(
            &scaled,
            &probe,
            &orbit.trajectory.states[0],
            4. / carrier,
            2048,
            &options,
        )?;
        checkpoint(
            &evidence,
            if sign < 0. {
                "probe-negative-orbit.json"
            } else {
                "probe-positive-orbit.json"
            },
            &actual,
        )?;
        validate_periodic_orbit(&scaled, &actual, &options.time)?;
        perturbed.push(actual);
    }
    let mut comparisons = Vec::new();
    for (index, order) in [-1, 0, 1].iter().enumerate() {
        let frequency = offset + *order as f64 * carrier;
        let measured = (phasor(&perturbed[1], output, frequency)
            - phasor(&perturbed[0], output, frequency))
            / (2. * epsilon)
            * scaled.state_scales[output];
        let predicted = pac.sideband_states[index][output] * scaled.state_scales[output];
        let error = (measured - predicted).norm() / predicted.norm().max(1e-6);
        println!(
            "PAC_CORRELATION {}",
            json!({"order":order,"predicted":{"re":predicted.re,"im":predicted.im},"measured":{"re":measured.re,"im":measured.im},"relative_error":error})
        );
        assert!(
            error < 0.005,
            "actual transistor conversion gate {order} error={error}"
        );
        comparisons.push(error);
    }
    let noise = NetworkNoise::with_thermal_convention(
        &circuit.network,
        recipe.ambient_temperature_k,
        BjtThermalConvention::Xyce710Legacy,
    )?;
    let normalized_noise = ScaledNoise {
        noise: &noise,
        state_scales: &scaled.state_scales,
        equation_scales: &scaled.equation_scales,
    };
    let pnoise = cyclostationary_noise(
        &scaled,
        orbit,
        &normalized_noise,
        offset,
        &[-1, 0, 1],
        &[0],
        &options.time,
    )?;
    let stability = floquet(&scaled, orbit, &options.time)?;
    checkpoint(
        &evidence,
        "noise-floquet.json",
        &json!({"noise_orders":pnoise.input_orders,"noise_frequencies_hz":pnoise.input_frequencies_hz,"channel_names":pnoise.channel_names,"covariance":pnoise.covariance.iter().map(|row|row.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>()).collect::<Vec<_>>(),"statistics":pnoise.statistics,"floquet":stability.multipliers.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>(),"maximum_floquet_magnitude":stability.maximum_multiplier_magnitude}),
    )?;
    let quiet = |_: f64, out: &mut [f64]| -> Result<()> {
        out.copy_from_slice(&source);
        Ok(())
    };
    let quiet_orbit = driven_pss(&scaled, &quiet, &point.state, 1. / carrier, 512, &options)?;
    checkpoint(&evidence, "zero-lo-orbit.json", &quiet_orbit)?;
    validate_periodic_orbit(&scaled, &quiet_orbit, &options.time)?;
    let quiet_noise = cyclostationary_noise(
        &scaled,
        &quiet_orbit,
        &normalized_noise,
        offset,
        &[0],
        &[0],
        &options.time,
    )?;
    let injection = normalized_noise.coupling(0., &point.state, offset)?;
    let primitive_covariance = normalized_noise.stationary_covariance(offset)?;
    let mut ac = linear::PreparedLinearSession::new(&scaled, &point, &dc_options)?;
    let mut transfers = Vec::new();
    for channel in 0..noise.channel_names().len() {
        let source = injection.iter().map(|row| row[channel]).collect::<Vec<_>>();
        transfers.push(ac.response(offset, &source)?[output]);
    }
    let mut ac_psd = Complex64::default();
    for (i, transfer) in transfers.iter().enumerate() {
        for (j, other) in transfers.iter().enumerate() {
            ac_psd += transfer * primitive_covariance[i][j] * other.conj();
        }
    }
    let zero_lo_error = (quiet_noise.covariance[output][output] - ac_psd).norm() / ac_psd.norm();
    println!(
        "STATIONARY_NOISE_LIMIT {}",
        json!({"periodic_two_sided_psd":quiet_noise.covariance[output][output].re,"independent_ac_psd":ac_psd.re,"relative_error":zero_lo_error})
    );
    assert!(
        zero_lo_error < 1e-4,
        "actual VBIC zero-LO noise/independentAC {zero_lo_error}"
    );
    println!(
        "ACTUAL_VBIC_PERIODIC_RESULT {}",
        json!({"actual_ihp_model":true,"dimension":n,"time_refinements":refinement,"pac_actual_perturbation_relative_errors":comparisons,"stationary_noise_limit_ac_relative_error":zero_lo_error,"periodic_noise_output_two_sided_v2_hz":pnoise.covariance[output][output].re*scaled.state_scales[output].powi(2),"noise_channels":pnoise.channel_names,"noise_bands":pnoise.input_frequencies_hz,"noise_variational_builds":pnoise.statistics.variational_builds,"omitted_noise_bands_bounded":false,"maximum_floquet_magnitude":stability.maximum_multiplier_magnitude,"complete_wall_s":started.elapsed().as_secs_f64(),"native_periodic_correlated":false,"physical_qualified":false})
    );
    Ok(())
}
