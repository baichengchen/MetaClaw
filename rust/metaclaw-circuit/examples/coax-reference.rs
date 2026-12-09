//! Retain independent finite-copper reference data before native comparison.
use metaclaw_circuit::coupling::coax::UniformCoax;
use num_complex::Complex64;
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: coax-reference PROTOCOL.json NEW_OUTPUT_DIRECTORY".into());
    }
    let protocol: serde_json::Value = serde_json::from_slice(&std::fs::read(&args[0])?)?;
    let mut frequencies: Vec<f64> = serde_json::from_value(protocol["frequency_hz"].clone())?;
    frequencies.extend([0., 1e6, 2e6, 3e6, 4e6, 5e6, 6e6, 7e6]);
    frequencies.extend((0..=64).map(|i| 1e6 * (100_f64).powf(i as f64 / 64.)));
    frequencies.sort_by(f64::total_cmp);
    frequencies.dedup();
    if frequencies.len() > 1024
        || frequencies
            .iter()
            .any(|f| !f.is_finite() || *f < 0. || *f > 14.01e9)
    {
        return Err("bounded frozen reference frequency roster required".into());
    }
    let directory = std::path::PathBuf::from(&args[1]);
    std::fs::create_dir(&directory)?;
    let geometry = UniformCoax {
        inner_radius_m: 0.0002,
        outer_bore_radius_m: 0.0006980685914923684,
        outer_radius_m: 0.0008980685914923685,
        length_m: 0.001,
        conductivity_s_m: 58e6,
        dielectric_relative_permittivity: 2.25,
        reference_ohms: 50.,
    };
    let mut maximum_refinement: f64 = 0.;
    let mut responses = Vec::new();
    for f in frequencies {
        let coarse = geometry.response(f, 128)?;
        let fine = geometry.response(f, 256)?;
        for (a, b) in [
            (coarse.inner_impedance_ohm_m, fine.inner_impedance_ohm_m),
            (coarse.outer_impedance_ohm_m, fine.outer_impedance_ohm_m),
        ] {
            let a = Complex64::from(a);
            let b = Complex64::from(b);
            maximum_refinement = maximum_refinement.max((a - b).norm() / b.norm());
        }
        let rows: [_; 3] = [0.00025, 0.0005, 0.00075].map(|z| {
            let (v, i) = geometry
                .rms_voltage_current(&fine, z)
                .expect("inside fixed reference line");
            json!({"z_m":z,"voltage_rms_ri_v":[v.re,v.im],"current_rms_ri_a":[i.re,i.im]})
        });
        let mut copper_loss = 0.;
        let n = 256;
        let resistance_per_m = Complex64::from(fine.inner_impedance_ohm_m).re
            + Complex64::from(fine.outer_impedance_ohm_m).re;
        for j in 0..=n {
            let (_, current) =
                geometry.rms_voltage_current(&fine, geometry.length_m * j as f64 / n as f64)?;
            let weight = if j == 0 || j == n {
                1.
            } else if j % 2 == 0 {
                2.
            } else {
                4.
            };
            copper_loss += weight * current.norm_sqr();
        }
        copper_loss *= geometry.length_m / (3. * n as f64) * resistance_per_m;
        responses.push(json!({"response":fine,"stations":rows,"reference_copper_loss_w_by_simpson":copper_loss}));
    }
    let accepted = maximum_refinement <= 0.001;
    std::fs::write(
        directory.join("reference.json"),
        serde_json::to_vec_pretty(&json!({
        "schema":"metaclaw.coax-finite-copper-reference/1","geometry":geometry,
        "reference_equations":"Uniform homogeneous TEM L/C plus consistent radial finite-element conductor magnetic diffusion; exact uniform DC null mode",
        "native_output_substitution":false,"physical_qualified":false,
        "dc_series_resistance_ohm":geometry.dc_series_resistance_ohm()?,
        "radial_cells":[128,256],"radial_relative_gate":0.001,
        "maximum_radial_relative_change":maximum_refinement,"numerical_reference_accepted":accepted,
        "responses":responses}))?,
    )?;
    println!(
        "reference frequencies {}, radial max relative change {}, accepted {}",
        responses.len(),
        maximum_refinement,
        accepted
    );
    if !accepted {
        return Err("frozen radial-reference refinement failed".into());
    }
    Ok(())
}
