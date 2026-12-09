//! Complete physically biased IHP circuit stationary-noise reference command.
use metaclaw_circuit::{
    DaeModel,
    devices::{
        bjt::BjtThermalConvention,
        vbic::{AmplifierCircuit, IhpRecipe},
    },
    linear::{self, PreparedLinearSession},
    network::{Element, ScaledModel},
    numerics::NewtonOptions,
    periodic::{NetworkNoise, NoiseModel, ScaledNoise},
};
use num_complex::Complex64;
use serde::Deserialize;
use serde_json::json;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    recipe: IhpRecipe,
    vbb_v: f64,
    vcc_v: f64,
    source_ohms: f64,
    load_ohms: f64,
    emitter_ohms: Option<f64>,
    passive_thermal_convention: BjtThermalConvention,
    frequencies_hz: Vec<f64>,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filename = std::env::args_os()
        .nth(1)
        .ok_or("usage: vbic-amplifier-noise REQUEST.json")?;
    let request: Request = serde_json::from_slice(&std::fs::read(filename)?)?;
    let mut circuit = match request.emitter_ohms {
        Some(ohms) => AmplifierCircuit::ihp_emitter_degenerated(
            &request.recipe,
            request.vbb_v,
            request.vcc_v,
            ohms,
        )?,
        None => AmplifierCircuit::ihp(&request.recipe, request.vbb_v, request.vcc_v)?,
    };
    circuit.network.elements.extend([
        Element::Resistor {
            positive: Some(circuit.source_port.positive),
            negative: circuit.source_port.negative,
            ohms: request.source_ohms,
        },
        Element::Resistor {
            positive: Some(circuit.load_port.positive),
            negative: circuit.load_port.negative,
            ohms: request.load_ohms,
        },
    ]);
    circuit.network.validate()?;
    let scaled = ScaledModel {
        model: circuit.network.clone(),
        state_scales: circuit.state_scales.clone(),
        equation_scales: circuit.equation_scales.clone(),
    };
    let options = NewtonOptions {
        absolute_tolerance: 1e-12,
        relative_tolerance: 0.,
        max_iterations: 150,
        ..Default::default()
    };
    let initial: Vec<_> = circuit
        .initial_state
        .iter()
        .zip(&scaled.state_scales)
        .map(|(x, s)| x / s)
        .collect();
    let point = linear::operating_point(
        &scaled,
        &scaled.scale_source(&circuit.dc_source)?,
        &initial,
        &options,
    )?;
    let physical_state = scaled.physical_state(&point.state)?;
    let noise = NetworkNoise::with_thermal_convention(
        &circuit.network,
        request.recipe.ambient_temperature_k,
        request.passive_thermal_convention,
    )?;
    let scaled_noise = ScaledNoise {
        noise: &noise,
        state_scales: &scaled.state_scales,
        equation_scales: &scaled.equation_scales,
    };
    let channels = noise.channel_names();
    let mut prepared = PreparedLinearSession::new(&scaled, &point, &options)?;
    let mut responses = Vec::new();
    for frequency in request.frequencies_hz {
        let b = scaled_noise.coupling(0., &point.state, frequency)?;
        let mut contributions = Vec::new();
        for (channel, origin) in channels.iter().enumerate() {
            let drive: Vec<_> = b.iter().map(|row| row[channel]).collect();
            let response = prepared.response(frequency, &drive)?;
            let output = circuit.load_port.phasor(&response)?;
            contributions
                .push(json!({"origin":origin,"one_sided_output_v2_hz":2.*output.norm_sqr()}));
        }
        let output_noise: f64 = contributions
            .iter()
            .map(|v| v["one_sided_output_v2_hz"].as_f64().unwrap())
            .sum();
        let mut excitation = vec![0.; scaled.dimension()];
        circuit
            .source_port
            .inject(1. / request.source_ohms, &mut excitation)?;
        let drive: Vec<_> = scaled
            .scale_source(&excitation)?
            .into_iter()
            .map(|v| Complex64::new(v, 0.))
            .collect();
        let response = prepared.response(frequency, &drive)?;
        let gain = circuit.load_port.phasor(&response)?;
        responses.push(json!({"frequency_hz":frequency,"output_noise_one_sided_v2_hz":output_noise,"input_referred_noise_one_sided_v2_hz":output_noise/gain.norm_sqr(),"open_voltage_gain":{"re":gain.re,"im":gain.im},"contributions":contributions}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"physical_bias_state":physical_state,"numerical_bias":point,"responses":responses,"statistics":prepared.statistics(),"physical_qualified":false})
        )?
    );
    Ok(())
}
