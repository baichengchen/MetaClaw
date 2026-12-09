//! Timing and projection for an isolated free-decay mode capture.
use super::{Prepared, pulse::Pulse};
use crate::{
    filter_observers::{
        C64,
        modal_energy::{Clock, clock_times, modal_kernel, project_modes},
    },
    observe::Complex64,
};

pub(super) struct Plan {
    pub pulse: Pulse,
    pub start: usize,
    pub steps: usize,
    pub gap: f64,
}

impl Plan {
    pub fn new(f: f64, decay: f64, gap: f64, dt: f64, expansion: f64) -> Self {
        let sigma = expansion * 5.26 / (std::f64::consts::TAU * gap);
        let pulse = Pulse {
            frequency: f,
            sigma,
        };
        let start = pulse.first_free(dt);
        let cycles = (4. / (f * dt)).ceil() as usize;
        let width = (expansion * 2. / (gap * dt)).ceil() as usize;
        let decay_limit = if decay > 0. {
            (7. / (decay * dt)).ceil() as usize
        } else {
            usize::MAX
        };
        let length = width.min(decay_limit).max(cycles);
        Self {
            pulse,
            start,
            steps: start.saturating_add(length),
            gap,
        }
    }
}

pub(super) fn phasors(
    dft: &[Complex64],
    f: f64,
    decay: f64,
    start: usize,
    steps: usize,
    dt: f64,
    clock: Clock,
) -> Result<Vec<C64>, String> {
    let times = clock_times(&(start..steps).collect::<Vec<_>>(), dt, clock);
    if decay == 0. {
        // The finite conjugate term biases the E and H clocks differently.
        // Remove it with the same modal kernel used for decaying poles.
        let a = (steps - start) as f64 * dt;
        let b = modal_kernel(C64::new(0., -std::f64::consts::TAU * f), f, &times, dt);
        let scale = 2. / (a * a - b.norm_sqr());
        return Ok(dft
            .iter()
            .map(|z| {
                let x = C64::new(z.re, z.im);
                (a * x - b * x.conj()) * scale
            })
            .collect());
    }
    // Projection for one complex observation is a fixed real-linear map.
    // Apply the existing solver to its two basis vectors once per E/H clock.
    let basis = project_modes(
        &[vec![C64::new(1., 0.)], vec![C64::new(0., 1.)]],
        &[f],
        &[C64::new(-decay, std::f64::consts::TAU * f)],
        &times,
        dt,
    )
    .map_err(|e| format!("Mode phasor projection failed: {e}."))?;
    let a = basis.phasors[0][0];
    let b = basis.phasors[1][0];
    let values = dft.iter().map(|z| a * z.re + b * z.im).collect::<Vec<_>>();
    if values
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("Mode phasor projection produced a nonfinite field.".into());
    }
    Ok(values)
}

pub(super) fn restrict(p: &Prepared, e: &mut [C64], h: &mut [C64]) -> Result<(), String> {
    if p.layers.iter().flatten().all(|&n| n == 0) {
        return Ok(());
    }
    for (magnetic, field) in [(false, e), (true, h)] {
        let coordinates = crate::filter_observers::native_coordinates(&p.mesh, magnetic)
            .map_err(|e| format!("Mode coordinate preparation failed: {e}."))?;
        for (z, xyz) in field.iter_mut().zip(coordinates) {
            if (0..3).any(|a| {
                let axis = &p.mesh.axes[a];
                let left = p.layers[a][0] + 2;
                let right = axis.len() - 3 - p.layers[a][1];
                xyz[a] < axis[left] - 1e-15 || xyz[a] > axis[right] + 1e-15
            }) {
                *z = C64::default();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn capture_phasor_recovery() {
        let (f, decay, dt, start, steps) = (2e9, 3e7, 1e-11, 200, 3200);
        let a = C64::new(0.3, -0.7);
        for (clock, magnetic) in [(Clock::E, false), (Clock::H, true)] {
            let mut dft = Complex64::default();
            for n in start..steps {
                let t = (n as f64 + if magnetic { 0.5 } else { 1. }) * dt;
                let x = (a * C64::new(-decay * t, std::f64::consts::TAU * f * t).exp()).re;
                let mut w = crate::observe::phase(f, n, dt, magnetic);
                w.re *= dt;
                w.im *= dt;
                crate::observe::accumulate(&mut dft, x, w);
            }
            let found = phasors(&[dft], f, decay, start, steps, dt, clock).unwrap()[0];
            assert!((found - a).norm() < 1e-12, "{found:?}");
        }
    }
}
