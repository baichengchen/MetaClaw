//! GPU arithmetic check of the sampled passive Debye storage monitor.
//! Run only under the lane's GPU lock after freezing its acceptance gate.
//! Usage: dispersive_energy_check PTX NEW_OUTPUT_JSON
use metaclaw_cuda::harp::CudaDirect;
use metaclaw_harp::{
    Layout, YeeCoefficients,
    direct::{Config, Port},
    dispersive::DebyePole,
    dispersive_scene::PreparedDispersion,
};
use serde_json::json;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("usage: dispersive_energy_check PTX NEW_OUTPUT_JSON".into());
    }
    let ptx = std::fs::read_to_string(&args[1])?;
    let l = Layout::new([2, 2, 2]).map_err(|e| format!("{e:?}"))?;
    let (ne, nh) = (l.count(true), l.count(false));
    let dt = 0.02;
    let pole = DebyePole {
        delta_epsilon: 0.7,
        tau_seconds: 0.13,
    }
    .coefficients(dt)?;
    let inv = 1. / (1. + pole.b);
    let d = PreparedDispersion {
        indices: vec![0],
        offsets: vec![0, 1],
        a: vec![pole.a],
        b: vec![pole.b],
        inverse_denominator: vec![inv],
    };
    let widths = vec![1.; 6];
    let sh = vec![0.; nh];
    let ie = vec![1.; ne];
    let mut ca = vec![1f32; ne];
    let mut cb = vec![dt as f32; ne];
    ca[0] = ((1. - pole.b) * inv) as f32;
    cb[0] = (dt * inv) as f32;
    let profiles: Vec<f32> = (0..l.profile_rows()).flat_map(|_| [1., 0., 1.]).collect();
    let pec = vec![0; ne];
    let pulse = [0.3, 0.7, -0.2, 0.0, 0.1, 0.0, 0.0, 0.0];
    let f = [1.];
    let config = Config {
        layout: l,
        coefficients: YeeCoefficients {
            widths: &widths,
            sh: &sh,
            ie: &ie,
            ca: &ca,
            cb: &cb,
            profiles: &profiles,
            pec: &pec,
        },
        dt,
        pulse: &pulse,
        frequencies: &f,
        resistance: 1.5,
        port: Port::RankOne {
            indices: &[0],
            g: &[1.],
        },
        copper: None,
        observer: None,
        surface: None,
        packed_cpml: false,
        lumped_elements: &[],
    };
    let mut solver = CudaDirect::new_with_dispersion(config, &d, &ptx, 0, Some(32 << 20))?;
    let result = (|| -> Result<_, Box<dyn std::error::Error>> {
        let (mut e, mut p) = (0., 0.);
        let mut maximum: f64 = 0.;
        let initial_bytes = solver.allocated_bytes();
        let mut rows = vec![];
        for (step, source) in pulse.iter().enumerate() {
            let next = ((1. - pole.b - dt / 3.) * e + (1. - pole.a) * p + dt * source / 1.5)
                / (1. + pole.b + dt / 3.);
            p = pole.a * p + pole.b * (next + e);
            e = next;
            solver.advance(1)?;
            let sample = solver.duration_readback()?;
            let expected = 0.5 * (e * e + p * p / 0.7);
            let relative = (sample.electric_energy - expected).abs() / expected.max(1e-30);
            maximum = maximum.max(relative);
            rows.push(json!({"step":step+1,"expected":expected,"actual":sample.electric_energy,"relative_error":relative}));
        }
        let sampled_bytes = solver.allocated_bytes();
        solver.reset()?;
        let reset = solver.duration_readback()?;
        Ok(
            json!({"gate":"synthetic scalar Debye stored energy, not physical qualification",
          "maximum_relative_error":maximum,"limit":2e-6,"passed":maximum<=2e-6,
          "initial_device_bytes":initial_bytes,"sampled_device_bytes":sampled_bytes,
          "reset_electric_energy":reset.electric_energy,"rows":rows}),
        )
    })();
    solver.close()?;
    let output = result?;
    if std::path::Path::new(&args[2]).exists() {
        return Err("output exists".into());
    }
    std::fs::write(&args[2], serde_json::to_vec_pretty(&output)?)?;
    println!("{}", output);
    Ok(())
}
