//! CPU arithmetic fixture for the free-decay port estimator.
use metaclaw_harp::{
    float64::{
        Coefficients,
        executor::{Config, Direct},
    },
    frequency_sweep::{
        tail::{TailEstimate, TailStopMonitor, TailStopPolicy},
        time_record::PortTimeRecord,
    },
    physical::{EPS0, Material, PhysicalMesh, Solid},
    prepare::gaussian_source,
};

fn scattering_history(history: &[[f64; 3]], dt: f64, frequencies: &[f64]) -> Vec<[f64; 2]> {
    let waves: Vec<_> = history
        .iter()
        .map(|v| [v[0] + 50. * v[1], v[0] - 50. * v[1]])
        .collect();
    let mut result = vec![[0.; 2]; frequencies.len()];
    let chunk = frequencies.len().div_ceil(8);
    std::thread::scope(|scope| {
        for (part, fs) in result.chunks_mut(chunk).zip(frequencies.chunks(chunk)) {
            let waves = &waves;
            scope.spawn(move || {
                for (out, &f) in part.iter_mut().zip(fs) {
                    let theta = -std::f64::consts::TAU * f * dt;
                    let (step_im, step_re) = theta.sin_cos();
                    let (mut re, mut im) = (1., 0.);
                    let (mut ar, mut ai, mut br, mut bi) = (0., 0., 0., 0.);
                    for v in waves {
                        ar += v[0] * re;
                        ai += v[0] * im;
                        br += v[1] * re;
                        bi += v[1] * im;
                        (re, im) = (re * step_re - im * step_im, im * step_re + re * step_im);
                    }
                    let den = ar * ar + ai * ai;
                    *out = [(br * ar + bi * ai) / den, (bi * ar - br * ai) / den];
                }
            });
        }
    });
    result
}

#[test]
fn cpu_cavity_tail_matches_decayed_direct_record() {
    let steps = 360_000;
    let coupling = 0.1;
    let counts = [16usize, 12, 10];
    let lengths: [f64; 3] = [0.030, 0.024, 0.020];
    let axes: [Vec<f64>; 3] = std::array::from_fn(|a| {
        (0..=counts[a])
            .map(|i| lengths[a] * i as f64 / counts[a] as f64)
            .collect()
    });
    let c = 299_792_458.0;
    let empty = PhysicalMesh::compile(axes.clone(), &[], &[], &[]).unwrap();
    let dt = 0.8 * empty.cfl_limit();
    let angular_discrete = 2.0 / dt
        * (c * dt
            * (((std::f64::consts::PI / (2.0 * counts[0] as f64)).sin()
                / (lengths[0] / counts[0] as f64))
                .powi(2)
                + ((std::f64::consts::PI / (2.0 * counts[1] as f64)).sin()
                    / (lengths[1] / counts[1] as f64))
                    .powi(2))
            .sqrt())
        .asin();
    let center = angular_discrete / std::f64::consts::TAU;
    let materials = [Material {
        id: "uniform-Q10000-loss".into(),
        epsilon_r: [1.0; 3],
        mu_r: [1.0; 3],
        sigma_s_m: angular_discrete * EPS0 / 10_000.0,
    }];
    let box_volume = [Solid {
        id: "cavity-fill".into(),
        material: 0,
        bounds: [0., lengths[0], 0., lengths[1], 0., lengths[2]],
    }];
    let mesh = PhysicalMesh::compile(axes, &materials, &box_volume, &[]).unwrap();
    let band = [center * 0.997, center * 1.003];
    let frequencies: Vec<_> = (0..4097)
        .map(|i| band[0] + (band[1] - band[0]) * i as f64 / 4096.)
        .collect();
    let native_frequencies = [band[0], center, band[1]];
    let pulse = gaussian_source(steps, dt, 1., center, center * 0.005, 0.).unwrap();
    let port_index = mesh
        .layout
        .electric_index(
            2,
            [
                counts[0] as i32 / 2,
                counts[1] as i32 / 2,
                counts[2] as i32 / 2,
            ],
        )
        .unwrap();
    let indices = [port_index];
    let g = [coupling * lengths[2] / counts[2] as f64 * mesh.ie[port_index]];
    let ca: Vec<_> = mesh
        .loss
        .iter()
        .map(|r| (1.0 - 0.5 * dt * r) / (1.0 + 0.5 * dt * r))
        .collect();
    let cb: Vec<_> = mesh
        .loss
        .iter()
        .map(|r| dt / (1.0 + 0.5 * dt * r))
        .collect();
    let profiles: Vec<_> = (0..mesh.layout.profile_rows())
        .flat_map(|_| [1., 0., 0.])
        .collect();
    let config = Config {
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
        dt,
        pulse: &pulse,
        frequencies: &native_frequencies,
        resistance: 50.,
        indices: &indices,
        g: &g,
        observer: None,
    };
    let policy = TailStopPolicy {
        band_hz: band,
        checkpoint_growth: 1.1,
        pulse_end_samples: (12.0 / (std::f64::consts::TAU * 0.005 * center * dt)).ceil() as usize,
        minimum_samples: 5001,
        checkpoint_every_samples: 5000,
        consecutive_agreements: 2,
        target_complex_error: 0.005,
        passivity_points: 8193,
        minimum_incident_spectrum_fraction: 1e-4,
    };
    let reference_steps = 355_873;
    let mut direct = Direct::new(config, 1 << 30).unwrap();
    assert_eq!(
        direct.advance(reference_steps, || false).unwrap(),
        reference_steps
    );
    let history = &direct.state().history[..reference_steps];
    let mut monitor = TailStopMonitor::new(policy.clone()).unwrap();
    let mut record = PortTimeRecord::new(dt, reference_steps + 1).unwrap();
    record.push_waves(0, 0.0, 0.0).unwrap();
    let mut previous = 0;
    let (stop, tail) = loop {
        let next = policy.next_checkpoint(previous, dt);
        assert!(next <= 41_746, "early stop did not arrive on schedule");
        for &[v, i, s] in &history[previous..next] {
            record.push_waves(record.len(), s, v - 50.0 * i).unwrap();
        }
        let check = monitor.checkpoint(&record).unwrap().unwrap();
        assert_eq!(check.refusal, None);
        if check.stop {
            break (next, check.tail.unwrap());
        }
        previous = next;
    };
    assert_eq!(stop, 41_746);
    let estimate = TailEstimate {
        dt_s: dt,
        band_hz: band,
        incident: record.incident(),
        reflected: record.reflected(),
        tail: &tail,
    };
    let reference = scattering_history(history, dt, &frequencies);
    let maximum = frequencies
        .iter()
        .zip(reference)
        .map(|(&f, [re, im])| {
            let s = estimate.evaluate(f).unwrap();
            (s.re - re).hypot(s.im - im)
        })
        .fold(0.0, f64::max);
    let resonance = estimate.resonances().into_iter().next().unwrap();
    let sigma = estimate
        .passivity_report(8193, 1e-6)
        .unwrap()
        .maximum_singular_value;
    eprintln!(
        "CPU arithmetic cavity at {stop} steps: max error {maximum:e}, Q {}, f {}, sigma {sigma}",
        resonance.q, resonance.frequency_hz
    );
    assert!(maximum <= 1e-6, "maximum complex error {maximum:e}");
    assert!((1673.6..=1673.85).contains(&resonance.q));
    assert!((resonance.frequency_hz - 7_986_902_708.0).abs() <= 1e3);
    assert!(sigma <= 0.99728);
}
