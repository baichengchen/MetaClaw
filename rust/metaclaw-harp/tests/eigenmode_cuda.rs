//! Explicitly admitted native checks; never invoked by ordinary CPU test runs.
#![cfg(feature = "canonical-cuda")]

#[path = "../src/eigenmode/cuda_owner.rs"]
mod cuda_owner;

use metaclaw_harp::{
    eigenmode::cuda::{self, Config, Drive},
    float64::Coefficients,
    observe::{Complex64, phase},
    physical::PhysicalMesh,
};

#[test]
#[ignore = "requires exclusive programme GPU lock"]
fn native_probe_dft_clock_and_reset() -> Result<(), String> {
    cuda_owner::register()?;
    let axes = [4, 5, 6].map(|n| (0..=n).map(|i| i as f64 * 0.002).collect());
    let mesh = PhysicalMesh::compile(axes, &[], &[], &[]).map_err(|e| format!("{e:?}"))?;
    let dt = mesh.cfl_limit() * 0.8;
    let ne = mesh.layout.count(true);
    let ca = vec![1.; ne];
    let cb = vec![dt; ne];
    let profiles = [1., 0., 0.].repeat(mesh.layout.profile_rows());
    let sources = [0, ne / 2, ne - 1];
    let probes = [0, ne / 3, ne / 2, ne - 1];
    let steps = 273; // Exercises both 64-step and single-step graphs.
    let mut owner = cuda::create(Config {
        layout: mesh.layout,
        coefficients: Coefficients {
            widths: &mesh.widths,
            sh: &mesh.sh,
            ie: &mesh.ie,
            ca: &ca,
            cb: &cb,
            profiles: &profiles,
            pec: &mesh.pec,
        },
        dt_s: dt,
        steps,
        source_indices: &sources,
        probe_indices: &probes,
        sample_stride: 1,
        device: 0,
        memory_limit_bytes: 2 * 1024 * 1024 * 1024,
    })?;
    let mut pulse = vec![0.; steps];
    pulse[0] = 1.;
    let frequency = 8e9;
    let outcome = (|| {
        let drive = || Drive {
            steps,
            pulse: &pulse,
            weights: &[0.3, -0.8, 0.5],
            capture_frequency_hz: Some(frequency),
            capture_start_step: 0,
        };
        let first = owner.run(drive())?;
        let second = owner.run(drive())?;
        let short_steps = steps - 9;
        let short = owner.run(Drive {
            steps: short_steps,
            pulse: &pulse[..short_steps],
            ..drive()
        })?;
        Ok::<_, String>((first, second, short))
    })();
    let close = owner.close();
    let (first, second, short) = outcome?;
    let close = close?;
    assert_eq!(close["context_closed"], true);
    assert_eq!(first.steps, steps);
    assert_eq!(short.steps, steps - 9);
    for (short, full) in short.probes.iter().zip(&first.probes) {
        assert_eq!(short, &full[..steps - 9]);
    }
    assert_eq!(first.probes, second.probes, "reset replay probes differ");
    assert_eq!(
        first.electric_dft, second.electric_dft,
        "reset replay E DFT differs"
    );
    assert_eq!(
        first.magnetic_dft, second.magnetic_dft,
        "reset replay H DFT differs"
    );
    assert!(first.probes.iter().flatten().any(|&x| x != 0.));
    for (probe, &index) in first.probes.iter().zip(&probes) {
        let mut expected = Complex64::default();
        for (n, &value) in probe.iter().enumerate() {
            let p = phase(frequency, n, dt, false);
            expected.re += value * (p.re * dt);
            expected.im += value * (p.im * dt);
        }
        let actual = first.electric_dft[index];
        let scale = expected.re.abs().max(expected.im.abs()).max(1e-30);
        assert!((actual.re - expected.re).abs() / scale <= 2e-14);
        assert!((actual.im - expected.im).abs() / scale <= 2e-14);
    }
    Ok(())
}
