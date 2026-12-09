//! Fresh full-model replay of retained target orbits; no shooting rerun.
use metaclaw_circuit::devices::vbic::NOISE_SEMANTICS_ID;
use metaclaw_circuit::{
    DaeModel,
    devices::bjt::BjtThermalConvention,
    network::{Network, ScaledModel},
    periodic::*,
};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::PathBuf,
    time::Instant,
};
fn error(a: &[Vec<Complex64>], b: &[Vec<Complex64>], floor: f64) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(a, b)| (*a - *b).norm() / floor.max(a.norm()).max(b.norm()))
        .fold(0_f64, f64::max)
}
fn save(path: &std::path::Path, value: &Value) -> Result<(), Box<dyn std::error::Error>> {
    let mut output = BufWriter::new(File::create(path)?);
    serde_json::to_writer(&mut output, value)?;
    output.flush()?;
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let directory = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("raw-orbit directory argument required")?,
    );
    let output = directory.join("noise-independent-v3");
    std::fs::create_dir_all(&output)?;
    let input: Value = serde_json::from_reader(BufReader::new(File::open(
        directory.join("model-dc-input.json"),
    )?))?;
    let controls: Value =
        serde_json::from_reader(BufReader::new(File::open(directory.join("controls.json"))?))?;
    let network: Network = serde_json::from_value(input["network"].clone())?;
    let model = ScaledModel {
        model: network.clone(),
        state_scales: serde_json::from_value(input["state_scales"].clone())?,
        equation_scales: serde_json::from_value(input["equation_scales"].clone())?,
    };
    let options: ShootingOptions = serde_json::from_value(controls["shooting"].clone())?;
    let temperature = input["recipe"]["ambient_temperature_k"]
        .as_f64()
        .ok_or("ambient temperature")?;
    let noise = NetworkNoise::with_thermal_convention(
        &network,
        temperature,
        BjtThermalConvention::Xyce710Legacy,
    )?;
    if noise.channel_names().len() != 21 {
        return Err("unexpected independent shot/flicker target roster".into());
    }
    let scaled_noise = ScaledNoise {
        noise: &noise,
        state_scales: &model.state_scales,
        equation_scales: &model.equation_scales,
    };
    let offset = controls["probe_hz"].as_f64().ok_or("probe frequency")?;
    let grids = [128, 256, 512];
    let rosters = [
        vec![-1, 0, 1],
        vec![-2, -1, 0, 1, 2],
        vec![-3, -2, -1, 0, 1, 2, 3],
    ];
    let floor = 1e-28;
    let tolerance = 0.005;
    let mut covariances = Vec::new();
    let mut costs = Vec::new();
    for count in grids {
        let orbit: PeriodicOrbit = serde_json::from_reader(BufReader::new(File::open(
            directory.join(format!("orbit-{count}.json")),
        )?))?;
        validate_periodic_orbit(&model, &orbit, &options.time)?;
        let mut values = Vec::new();
        for orders in &rosters {
            let result = cyclostationary_noise(
                &model,
                &orbit,
                &scaled_noise,
                offset,
                orders,
                &[0],
                &options.time,
            )?;
            save(
                &output.join(format!("noise-{count}-{}bands.json", orders.len())),
                &json!({"noise_semantics_id":NOISE_SEMANTICS_ID,"steps":count,"input_orders":orders,"frequencies_hz":result.input_frequencies_hz,"channels":result.channel_names,"normalized_state_covariance":result.covariance.iter().map(|row|row.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>()).collect::<Vec<_>>(),"statistics":result.statistics,"omitted_infinite_tail_bounded":false}),
            )?;
            costs.push(result.statistics);
            values.push(result.covariance);
            println!(
                "NOISE_REPLAY_STAGE {}",
                json!({"steps":count,"input_bands":orders.len(),"wall_s":started.elapsed().as_secs_f64(),"states":model.dimension()})
            );
        }
        covariances.push(values);
    }
    let time_errors = (0..2)
        .map(|grid| error(&covariances[grid][2], &covariances[grid + 1][2], floor))
        .collect::<Vec<_>>();
    let sideband_errors = (0..3)
        .map(|grid| {
            (0..2)
                .map(|band| {
                    error(
                        &covariances[grid][band],
                        &covariances[grid][band + 1],
                        floor,
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let completed = time_errors
        .iter()
        .chain(sideband_errors.iter().flatten())
        .all(|e| e.is_finite() && *e <= tolerance);
    let result = json!({"noise_semantics_id":NOISE_SEMANTICS_ID,"channel_count":21,"completed":completed,"all22state_full_covariance":true,"normalized_psd_floor":floor,"tolerance":tolerance,"grids":grids,"input_orders":rosters,"time_refinement_errors":time_errors,"sideband_refinement_errors":sideband_errors,"statistics":costs,"complete_wall_s":started.elapsed().as_secs_f64(),"repeated_shooting":false,"native_periodic_correlated":false,"omitted_infinite_tail_bounded":false,"physical_qualified":false});
    save(&output.join("noise-refinement-result.json"), &result)?;
    println!("PNOISE_REFINEMENT_RESULT {result}");
    if !completed {
        return Err("frozen actual full covariance refinement gate failed".into());
    }
    Ok(())
}
