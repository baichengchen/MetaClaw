use metaclaw_circuit::coupling::coax::{CoaxReductionControls, UniformCoax, reduce_uniform_coax};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    if a.len() != 3 {
        return Err("usage: reduce-coax REFERENCE.json CONTROLS.json NEW_OUTPUT_DIRECTORY".into());
    }
    let reference: Value = serde_json::from_slice(&fs::read(&a[0])?)?;
    let geometry: UniformCoax = serde_json::from_value(reference["geometry"].clone())?;
    let controls: CoaxReductionControls = serde_json::from_slice(&fs::read(&a[1])?)?;
    let output = PathBuf::from(&a[2]);
    fs::create_dir(&output)?;
    let reduction = reduce_uniform_coax(&geometry, &controls)?;
    fs::write(
        output.join("model.json"),
        serde_json::to_vec_pretty(&reduction)?,
    )?;
    let prepared = reduction.model.prepare_admittance()?;
    let mut skin_error: f64 = 0.;
    let mut maximum_y: f64 = 0.;
    let mut rows = Vec::new();
    for row in reference["responses"].as_array().ok_or("reference rows")? {
        let f = row["response"]["frequency_hz"]
            .as_f64()
            .ok_or("frequency")?;
        let to_c = |v: &Value| -> Result<C, Box<dyn std::error::Error>> {
            Ok(C::new(
                v["re"].as_f64().ok_or("real")?,
                v["im"].as_f64().ok_or("imag")?,
            ))
        };
        for (skin, key) in [
            (&reduction.inner, "inner_impedance_ohm_m"),
            (&reduction.outer, "outer_impedance_ohm_m"),
        ] {
            let expected = to_c(&row["response"][key])?;
            let actual = skin.value(f);
            skin_error = skin_error.max((actual - expected).norm() / expected.norm());
            skin_error = skin_error.max((actual.re - expected.re).abs() / expected.re);
        }
        let y = prepared.admittance(f)?;
        let mut max: f64 = 0.;
        for (actual, expected) in y
            .iter()
            .zip(row["response"]["admittance_s"].as_array().ok_or("Y")?)
        {
            max = max.max((*actual - to_c(expected)?).norm());
        }
        maximum_y = maximum_y.max(max);
        rows.push(json!({"frequency_hz":f,"maximum_absolute_y_error_s":max}));
    }
    let accepted = skin_error <= 0.01 && maximum_y <= 0.001;
    fs::write(
        output.join("comparison.json"),
        serde_json::to_vec_pretty(&json!({
        "accepted":accepted,"physical_qualified":false,"states":reduction.model.states,
        "maximum_skin_complex_and_real_relative_error":skin_error,"maximum_absolute_y_error_s":maximum_y,
        "skin_relative_gate":0.01,"absolute_y_gate_s":0.001,"rows":rows}))?,
    )?;
    println!(
        "skin/Y accepted {accepted}, states {}, skin max {skin_error}, Y max {maximum_y}",
        reduction.model.states
    );
    if !accepted {
        return Err("original frozen skin/Y gates failed; report retained".into());
    }
    Ok(())
}
