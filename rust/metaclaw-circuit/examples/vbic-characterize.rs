//! Real exposed-state IHP/VBIC device DC, terminalY and intrinsic noise output.
use metaclaw_circuit::{
    devices::vbic::{ClampedDevice, IhpRecipe},
    numerics::NewtonOptions,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    recipe: IhpRecipe,
    pins: [f64; 4],
    frequencies_hz: Vec<f64>,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filename = std::env::args_os()
        .nth(1)
        .ok_or("usage: vbic-characterize REQUEST.json")?;
    let request: Request = serde_json::from_slice(&std::fs::read(filename)?)?;
    let parameters = request.recipe.resolve()?;
    let device = ClampedDevice {
        parameters: &parameters,
        terminal_voltages: request.pins,
        ambient_temperature_k: request.recipe.ambient_temperature_k,
    };
    let options = NewtonOptions {
        absolute_tolerance: 1e-14,
        relative_tolerance: 0.,
        max_iterations: 150,
        ..Default::default()
    };
    let point = device.operating_point(&options, None)?;
    let evaluation =
        parameters.evaluate(&point.full_state, request.recipe.ambient_temperature_k)?;
    let mut responses = Vec::new();
    for frequency in &request.frequencies_hz {
        let y = device.terminal_admittance(&point, *frequency)?;
        let noise = device.terminal_noise(&point, *frequency)?;
        let encode = |matrix: &nalgebra::DMatrix<num_complex::Complex64>| {
            (0..4)
                .map(|r| {
                    (0..4)
                        .map(|c| json!({"re":matrix[(r,c)].re,"im":matrix[(r,c)].im}))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        responses.push(json!({"frequency_hz":frequency,"admittance_s":encode(&y),"short_circuit_current_cross_psd_one_sided_a2_hz":encode(&noise)}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"model":parameters.identity,"request":request,"operating_point":point,"evaluation":evaluation,"responses":responses,"native_correlated":false,"physical_qualified":false})
        )?
    );
    Ok(())
}
