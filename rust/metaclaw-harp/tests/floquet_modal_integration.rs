//! A propagation-based observer test, independent of analytic field synthesis.
//!
//! This periodic 1D air trajectory checks leapfrog clocks and directional modal
//! extraction. It is a software diagnostic, not a mixed-boundary screen control.
use metaclaw_harp::floquet::{
    modal::{C, EPS0, Extracted, MU0, Mode},
    observe::PlaneDft,
};
use std::f64::consts::TAU;

#[test]
fn propagated_yee_line_preserves_directional_modal_phase_and_power() {
    let f = 81e9;
    let nx = 4;
    let ny = 6;
    let nz = 64;
    let steps = 128;
    let dt = 1.0 / (f * steps as f64);
    // Choose an exactly periodic spatial eigenmode and exactly integer-period
    // temporal DFT while satisfying the actual Yee dispersion relation.
    let c = (EPS0 * MU0).sqrt().recip();
    let dz = c * dt * (std::f64::consts::PI / nz as f64).sin()
        / (std::f64::consts::PI / steps as f64).sin();
    let dx = 0.001;
    let dy = 0.0013;
    let kz = TAU / (nz as f64 * dz);
    let y0 = (EPS0 / MU0).sqrt();
    let mode = Mode::yee(f, 0.0, 0.0, dx, dy, dz, dt).unwrap();
    assert!((mode.kz_discrete.re - kz).abs() / kz < 1e-12);
    let plus = [C::new(0.7, -0.3), C::new(-0.12, 0.25)];
    let minus = [C::new(0.05, 0.09), C::new(-0.15, -0.04)];
    let mut line_e = [vec![0.0; nz], vec![0.0; nz]];
    let mut line_h = line_e.clone();
    // E initially at t=0, H initially at t=-dt/2. The time step updates H
    // first, then E, so their sampled clocks are (n+.5)dt and (n+1)dt.
    for k in 0..nz {
        let z_e = k as f64 * dz;
        let z_h = (k as f64 + 0.5) * dz;
        for p in 0..2 {
            line_e[p][k] = (plus[p] * C::from_polar(1.0, -kz * z_e)
                + minus[p] * C::from_polar(1.0, kz * z_e))
            .re;
            line_h[p][k] = (y0
                * (plus[p] * C::from_polar(1.0, -kz * z_h)
                    - minus[p] * C::from_polar(1.0, kz * z_h))
                * C::from_polar(1.0, -TAU * f * dt * 0.5))
            .re;
        }
    }
    let monitors = [17, 43];
    let nxy = nx * ny;
    let mut e = std::array::from_fn(|_| vec![0.0; nxy * nz]);
    let mut h = e.clone();
    let mut planes = PlaneDft::new(vec![f], nx, ny, monitors, 0, steps, 1_000_000).unwrap();
    for step in 0..steps {
        for p in 0..2 {
            for k in 0..nz {
                line_h[p][k] -= dt / MU0 / dz * (line_e[p][(k + 1) % nz] - line_e[p][k]);
            }
            for k in 0..nz {
                line_e[p][k] -= dt / EPS0 / dz * (line_h[p][k] - line_h[p][(k + nz - 1) % nz]);
            }
        }
        for k in 0..nz {
            for q in k * nxy..(k + 1) * nxy {
                e[0][q] = line_e[0][k];
                e[1][q] = line_e[1][k];
                h[1][q] = line_h[0][k];
                h[0][q] = -line_h[1][k];
            }
        }
        planes
            .accumulate(&e, &h, nx, ny, nz, monitors, step, dt)
            .unwrap();
    }
    let spectra = planes.finalize(dx, dy).unwrap();
    let area = nx as f64 * dx * ny as f64 * dy;
    let expected_flux = plus
        .iter()
        .zip(minus)
        .map(|(a, b)| 0.5 * area * y0 * (a.norm_sqr() - b.norm_sqr()))
        .sum::<f64>();
    for (port, k) in monitors.iter().enumerate() {
        let ze = *k as f64 * dz;
        let got: Extracted = mode
            .extract(spectra.coefficients(0, port, 0, 0), ze, ze + 0.5 * dz, 0.0)
            .unwrap();
        for p in 0..2 {
            assert!((got.plus[p] - plus[p]).norm() < 1e-12);
            assert!((got.minus[p] - minus[p]).norm() < 1e-12);
        }
        let spatial_interpolation = (kz * dz * 0.5).cos();
        assert!(
            (spectra.independent_flux[0][port] - expected_flux * spatial_interpolation).abs()
                < 1e-17
        );
    }
}
