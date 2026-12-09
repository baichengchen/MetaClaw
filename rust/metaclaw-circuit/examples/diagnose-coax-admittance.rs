//! No-fit diagnosis: untouched native data, frozen model, cylinder and IBC laws.
use metaclaw_circuit::coupling::{
    PassiveStateSpace, coax::UniformCoax, extraction::ExtractionSamples,
};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{fs, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    if a.len() != 4 {
        return Err("usage: diagnose-coax-admittance REFERENCE.json MODEL.json NATIVE_INPUT.json NEW_OUTPUT.json".into());
    }
    let reference: Value = serde_json::from_slice(&fs::read(&a[0])?)?;
    let geometry: UniformCoax = serde_json::from_value(reference["geometry"].clone())?;
    let model: Value = serde_json::from_slice(&fs::read(&a[1])?)?;
    let model: PassiveStateSpace = serde_json::from_value(model["model"].clone())?;
    let native: Value = serde_json::from_slice(&fs::read(&a[2])?)?;
    let native: ExtractionSamples = serde_json::from_value(native["network"].clone())?;
    native.validate()?;
    let prepared = model.prepare_admittance()?;
    let mut rows = Vec::new();
    let mut worst = (0_f64, 0_usize);
    let mut max_half_space_cylinder = 0_f64;
    for sample in &native.samples {
        let cylinder = geometry.response(sample.frequency_hz, 256)?;
        let half_space = geometry.half_space_response(sample.frequency_hz)?;
        let reduced = prepared.admittance(sample.frequency_hz)?;
        for (index, &m) in reduced.iter().enumerate() {
            let n = C::from(sample.admittance_s[index]);
            let c = C::from(cylinder.admittance_s[index]);
            let h = C::from(half_space.admittance_s[index]);
            let entry = json!({"frequency_hz":sample.frequency_hz,"row":index/2+1,"column":index%2+1,
                "native_y_s":{"re":n.re,"im":n.im},"finite_cylinder_y_s":{"re":c.re,"im":c.im},
                "half_space_y_s":{"re":h.re,"im":h.im},"frozen_model_y_s":{"re":m.re,"im":m.im},
                "model_native_absolute_s":(m-n).norm(),"model_native_relative":(m-n).norm()/n.norm(),
                "cylinder_native_absolute_s":(c-n).norm(),"cylinder_native_relative":(c-n).norm()/n.norm(),
                "model_cylinder_absolute_s":(m-c).norm(),"half_space_cylinder_absolute_s":(h-c).norm(),
                "half_space_native_absolute_s":(h-n).norm(),"half_space_native_relative":(h-n).norm()/n.norm()});
            if (m - n).norm() > worst.0 {
                worst = ((m - n).norm(), rows.len());
            }
            max_half_space_cylinder = max_half_space_cylinder.max((h - c).norm());
            rows.push(entry);
        }
    }
    let output = Path::new(&a[3]);
    if output.exists() {
        return Err("new output path required".into());
    }
    fs::write(
        output,
        serde_json::to_vec_pretty(
            &json!({"schema":"metaclaw.coax-admittance-no-fit-diagnosis/1",
        "native_run_id":native.provenance.native_run_id,"geometry":geometry,"coefficients_fitted_to_native":false,
        "maximum_model_native_absolute_s":worst.0,"worst_entry":rows[worst.1],
        "maximum_half_space_cylinder_absolute_s":max_half_space_cylinder,
        "half_space_cylinder_exceeds_frozen_absolute_y_gate":max_half_space_cylinder>0.001,
        "physical_qualified":false,"rows":rows}),
        )?,
    )?;
    println!(
        "model/native maxY {} S; source-law half-space/cylinder maxY {} S; no coefficients fitted",
        worst.0, max_half_space_cylinder
    );
    Ok(())
}
