//! Independent low-loss admission; complex-S/Y accuracy alone is insufficient.
use metaclaw_circuit::coupling::PassiveStateSpace;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    if a.len() != 3 {
        return Err("usage: coax-model-loss REFERENCE.json FIT.json NEW_OUTPUT.json".into());
    }
    let reference: Value = serde_json::from_slice(&fs::read(&a[0])?)?;
    let document: Value = serde_json::from_slice(&fs::read(&a[1])?)?;
    let model: PassiveStateSpace = serde_json::from_value(document["model"].clone())?;
    let prepared = model.prepare_admittance()?;
    let mut rows = Vec::new();
    let mut maximum_rf: f64 = 0.;
    let mut maximum_slow: f64 = 0.;
    for row in reference["responses"].as_array().ok_or("reference rows")? {
        let frequency = row["response"]["frequency_hz"]
            .as_f64()
            .ok_or("frequency")?;
        let expected = row["reference_copper_loss_w_by_simpson"]
            .as_f64()
            .ok_or("loss")?;
        if expected <= 0. {
            return Err("strict positive independent copper loss required".into());
        }
        let y = prepared.admittance(frequency)?;
        let mut matrix = DMatrix::from_row_slice(2, 2, &y);
        for j in 0..2 {
            matrix[(j, j)] += 1. / 50.;
        }
        let source = DVector::from_vec(vec![C::new(2. / 50_f64.sqrt(), 0.), C::new(0., 0.)]);
        let voltage = matrix.lu().solve(&source).ok_or("matched-port solve")?;
        let observed = model.port_power(frequency, voltage.as_slice())?.entering_w;
        let relative = (observed - expected).abs() / expected;
        if frequency >= 1e8 {
            maximum_rf = maximum_rf.max(relative);
        } else {
            maximum_slow = maximum_slow.max(relative);
        }
        rows.push(
            json!({"frequency_hz":frequency,"reference_copper_loss_w":expected,
            "model_net_entering_w":observed,"relative_error":relative}),
        );
    }
    let accepted = maximum_rf <= 0.03 && maximum_slow <= 0.03;
    let output = PathBuf::from(&a[2]);
    if output.exists() {
        return Err("new output required".into());
    }
    fs::write(
        output,
        serde_json::to_vec_pretty(&json!({"schema":"metaclaw.coax-independent-model-loss/1",
        "accepted":accepted,"physical_qualified":false,"relative_loss_gate":0.03,
        "maximum_rf_relative_error":maximum_rf,"maximum_slow_and_dc_relative_error":maximum_slow,
        "rows":rows,"gate":"Existing frozen3percent copper loss applied independently to model, not inferred from complex-Y fit or net power conservation"}))?,
    )?;
    println!("loss accepted {accepted}, RF max {maximum_rf}, slow/DC max {maximum_slow}");
    if !accepted {
        return Err("independent copper-loss gate failed; original report retained".into());
    }
    Ok(())
}
