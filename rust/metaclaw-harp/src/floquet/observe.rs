//! Bounded plane DFTs on actual staggered Yee clocks, followed by exact-period
//! spatial Fourier projection. No full-volume field history is retained.

use super::modal::{C, PlaneCoefficients};
use rustfft::FftPlanner;
use std::f64::consts::TAU;

const FIELD_COUNT: usize = 6;

#[derive(Debug)]
struct PortAccumulator {
    // Ex, Ey, Hx(k+.5), Hy(k+.5), Hx(k-.5), Hy(k-.5).
    fields: [Vec<C>; FIELD_COUNT],
}

impl PortAccumulator {
    fn new(nxy: usize) -> Result<Self, String> {
        let mut fields = Vec::with_capacity(FIELD_COUNT);
        for _ in 0..FIELD_COUNT {
            let mut v = Vec::new();
            v.try_reserve_exact(nxy)
                .map_err(|e| format!("plane DFT allocation refused: {e}"))?;
            v.resize(nxy, C::new(0.0, 0.0));
            fields.push(v);
        }
        Ok(Self {
            fields: fields
                .try_into()
                .map_err(|_| "plane field count".to_string())?,
        })
    }
}

#[derive(Debug)]
pub struct PlaneDft {
    frequencies_hz: Vec<f64>,
    nx: usize,
    ny: usize,
    monitor_k: [usize; 2],
    start_step: usize,
    end_step: usize,
    sample_count: usize,
    last_step: Option<usize>,
    dt: Option<f64>,
    data: Vec<[PortAccumulator; 2]>,
    pub estimated_peak_bytes: usize,
}

impl PlaneDft {
    /// Admit completed GPU streaming integrals into the same CPU Fourier and
    /// flux pipeline. Each vector is one complete plane, in frequency-major,
    /// port-major, then field order Ex,Ey,Hx+,Hy+,Hx-,Hy-. Values are the actual
    /// timestamp DFT integrals (including dt), without 2/T normalization.
    #[allow(clippy::too_many_arguments)]
    pub fn from_integrals(
        frequencies_hz: Vec<f64>,
        nx: usize,
        ny: usize,
        monitor_k: [usize; 2],
        start_step: usize,
        end_step: usize,
        dt: f64,
        completed_steps: usize,
        integrals: Vec<Vec<C>>,
        max_bytes: u64,
    ) -> Result<Self, String> {
        let count = nx
            .checked_mul(ny)
            .ok_or("plane integral dimensions overflow")?;
        let fields = frequencies_hz
            .len()
            .checked_mul(12)
            .ok_or("plane integral roster overflow")?;
        if !dt.is_finite()
            || dt <= 0.0
            || completed_steps != end_step
            || end_step <= start_step
            || integrals.len() != fields
            || integrals.iter().any(|v| {
                v.len() != count || v.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
            })
            || nx == 0
            || ny == 0
            || frequencies_hz.is_empty()
            || frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.0)
            || frequencies_hz.windows(2).any(|v| v[0] >= v[1])
        {
            return Err("incomplete, malformed, or nonfinite GPU plane integrals".into());
        }
        let bytes = count
            .checked_mul(fields)
            .and_then(|n| n.checked_mul(16))
            .and_then(|n| n.checked_add(nx.max(ny).checked_mul(128)?))
            .ok_or("plane integral memory estimate overflow")?;
        if bytes as u64 > max_bytes {
            return Err("GPU plane readback exceeds admitted host spectral memory".into());
        }
        let mut incoming = integrals.into_iter();
        let mut data = Vec::with_capacity(frequencies_hz.len());
        for _ in &frequencies_hz {
            data.push(std::array::from_fn(|_| PortAccumulator {
                fields: std::array::from_fn(|_| incoming.next().expect("validated field roster")),
            }));
        }
        Ok(Self {
            frequencies_hz,
            nx,
            ny,
            monitor_k,
            start_step,
            end_step,
            sample_count: end_step - start_step,
            last_step: Some(end_step - 1),
            dt: Some(dt),
            data,
            estimated_peak_bytes: bytes,
        })
    }

    /// Spectral storage is 12*Nx*Ny*Nf complex64 values. The peak estimate also
    /// includes FFT row/column scratch and scalar metadata. Refusal never trims
    /// a frequency/mode or changes the propagation experiment.
    pub fn new(
        frequencies_hz: Vec<f64>,
        nx: usize,
        ny: usize,
        monitor_k: [usize; 2],
        start_step: usize,
        end_step: usize,
        max_bytes: u64,
    ) -> Result<Self, String> {
        if nx == 0 || ny == 0 || end_step <= start_step || frequencies_hz.is_empty() {
            return Err("empty plane DFT dimensions, frequencies, or time window".into());
        }
        if frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.0) {
            return Err("plane DFT frequencies must be positive and finite".into());
        }
        if frequencies_hz.windows(2).any(|v| v[0] >= v[1]) {
            return Err("plane DFT frequencies must be unique and increasing".into());
        }
        let nxy = nx.checked_mul(ny).ok_or("plane DFT dimensions overflow")?;
        let bytes = nxy
            .checked_mul(frequencies_hz.len())
            .and_then(|n| n.checked_mul(FIELD_COUNT * 2 * std::mem::size_of::<C>()))
            .and_then(|n| n.checked_add(nx.max(ny).checked_mul(128)?))
            .ok_or("plane DFT spectral memory estimate overflow")?;
        if bytes as u64 > max_bytes {
            return Err(format!(
                "plane DFT needs {bytes} bytes, exceeds admitted {max_bytes}"
            ));
        }
        let mut data = Vec::new();
        data.try_reserve_exact(frequencies_hz.len())
            .map_err(|e| format!("plane frequency allocation refused: {e}"))?;
        for _ in &frequencies_hz {
            data.push([PortAccumulator::new(nxy)?, PortAccumulator::new(nxy)?]);
        }
        Ok(Self {
            frequencies_hz,
            nx,
            ny,
            monitor_k,
            start_step,
            end_step,
            sample_count: 0,
            last_step: None,
            dt: None,
            data,
            estimated_peak_bytes: bytes,
        })
    }

    /// Call after updating H at (n+.5)dt and E at (n+1)dt. E/H volumes are
    /// x-fast with index i+Nx*(j+Ny*k), and physical SI field values.
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate(
        &mut self,
        e: &[Vec<f64>; 3],
        h: &[Vec<f64>; 3],
        nx: usize,
        ny: usize,
        nz: usize,
        monitor_k: [usize; 2],
        step: usize,
        dt: f64,
    ) -> Result<(), String> {
        if (nx, ny, monitor_k) != (self.nx, self.ny, self.monitor_k)
            || nz < 3
            || monitor_k.iter().any(|k| *k == 0 || *k >= nz - 1)
            || !dt.is_finite()
            || dt <= 0.0
        {
            return Err("plane DFT geometry or clock changed/invalid".into());
        }
        let nxy = nx.checked_mul(ny).ok_or("plane size overflow")?;
        let nxyz = nxy.checked_mul(nz).ok_or("field volume size overflow")?;
        if e.iter().chain(h.iter()).any(|v| v.len() != nxyz) {
            return Err("plane DFT field-volume dimensions do not match".into());
        }
        if step < self.start_step || step >= self.end_step {
            return Ok(());
        }
        if self
            .last_step
            .map_or(step != self.start_step, |n| step != n + 1)
        {
            return Err("plane DFT trajectory omitted, repeated, or reordered a sample".into());
        }
        if self.dt.is_some_and(|old| old != dt) {
            return Err("plane DFT dt changed during a trajectory".into());
        }
        self.dt = Some(dt);
        self.last_step = Some(step);
        self.sample_count += 1;
        // One frequency-independent plane check catches nonfinite samples
        // before they enter any spectral accumulator.
        for k in monitor_k {
            for q in 0..nxy {
                if ![
                    e[0][k * nxy + q],
                    e[1][k * nxy + q],
                    h[0][k * nxy + q],
                    h[1][k * nxy + q],
                    h[0][(k - 1) * nxy + q],
                    h[1][(k - 1) * nxy + q],
                ]
                .iter()
                .all(|v| v.is_finite())
                {
                    return Err("nonfinite plane sample during native propagation".into());
                }
            }
        }
        for (fi, f) in self.frequencies_hz.iter().enumerate() {
            let pe = crate::observe::phase(*f, step, dt, false);
            let ph = crate::observe::phase(*f, step, dt, true);
            let pe = C::new(pe.re * dt, pe.im * dt);
            let ph = C::new(ph.re * dt, ph.im * dt);
            for (port, k) in monitor_k.iter().enumerate() {
                let a = &mut self.data[fi][port].fields;
                let upper = k * nxy;
                let lower = (k - 1) * nxy;
                for q in 0..nxy {
                    a[0][q] += e[0][upper + q] * pe;
                    a[1][q] += e[1][upper + q] * pe;
                    a[2][q] += h[0][upper + q] * ph;
                    a[3][q] += h[1][upper + q] * ph;
                    a[4][q] += h[0][lower + q] * ph;
                    a[5][q] += h[1][lower + q] * ph;
                }
            }
        }
        Ok(())
    }

    pub fn finalize(mut self, dx: f64, dy: f64) -> Result<PlaneSpectra, String> {
        if !dx.is_finite() || !dy.is_finite() || dx <= 0.0 || dy <= 0.0 {
            return Err("invalid plane DFT finalization spacings".into());
        }
        if self.sample_count != self.end_step - self.start_step {
            return Err("incomplete native trajectory cannot finalize plane DFT".into());
        }
        let dt = self.dt.ok_or("plane DFT contains no samples")?;
        let duration_s = self.sample_count as f64 * dt;
        let normalization_factor = 2.0 / duration_s;
        let nxy = self.nx * self.ny;
        let mut independent_flux = Vec::with_capacity(self.data.len());
        let mut planner = FftPlanner::<f64>::new();
        let fft_x = planner.plan_fft_inverse(self.nx);
        let fft_y = planner.plan_fft_inverse(self.ny);
        let scratch_len = fft_x
            .get_inplace_scratch_len()
            .max(fft_y.get_inplace_scratch_len());
        let mut scratch = vec![C::new(0.0, 0.0); scratch_len];
        let mut column = vec![C::new(0.0, 0.0); self.ny];
        for frequency in &mut self.data {
            let mut flux = [0.0; 2];
            for (port, a) in frequency.iter_mut().enumerate() {
                let mut value = 0.0;
                // Ex and Hy share xy; Ey and Hx share xy. Separate shifted
                // area quadratures integrate each product over one period.
                // H is independently linearly aligned in z, with O(dz^2)
                // error exposed by comparison to modal exact phase alignment.
                for q in 0..nxy {
                    let hy = (a.fields[3][q] + a.fields[5][q]) * 0.5;
                    let hx = (a.fields[2][q] + a.fields[4][q]) * 0.5;
                    value += (a.fields[0][q] * hy.conj() - a.fields[1][q] * hx.conj()).re;
                }
                flux[port] = 0.5 * dx * dy * value * normalization_factor.powi(2);
                // No need to keep the lower H plane after independent flux.
                a.fields[4].clear();
                a.fields[4].shrink_to_fit();
                a.fields[5].clear();
                a.fields[5].shrink_to_fit();
                for field in &mut a.fields[..4] {
                    for row in field.chunks_exact_mut(self.nx) {
                        fft_x.process_with_scratch(row, &mut scratch);
                    }
                    for i in 0..self.nx {
                        for j in 0..self.ny {
                            column[j] = field[j * self.nx + i];
                        }
                        fft_y.process_with_scratch(&mut column, &mut scratch);
                        for j in 0..self.ny {
                            field[j * self.nx + i] =
                                column[j] * (normalization_factor / nxy as f64);
                        }
                    }
                }
            }
            independent_flux.push(flux);
        }
        Ok(PlaneSpectra {
            frequencies_hz: self.frequencies_hz,
            independent_flux,
            normalization_factor,
            duration_s,
            sample_count: self.sample_count,
            e_window_s: [
                (self.start_step as f64 + 1.0) * dt,
                self.end_step as f64 * dt,
            ],
            h_window_s: [
                (self.start_step as f64 + 0.5) * dt,
                (self.end_step as f64 - 0.5) * dt,
            ],
            nx: self.nx,
            ny: self.ny,
            dx,
            dy,
            data: self.data,
        })
    }
}

#[derive(Debug)]
pub struct PlaneSpectra {
    pub frequencies_hz: Vec<f64>,
    pub independent_flux: Vec<[f64; 2]>,
    pub normalization_factor: f64,
    pub duration_s: f64,
    pub sample_count: usize,
    pub e_window_s: [f64; 2],
    pub h_window_s: [f64; 2],
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    data: Vec<[PortAccumulator; 2]>,
}

impl PlaneSpectra {
    /// Caller has already admitted roster and indices. The fallible accessor
    /// is available to callers that do not possess that invariant.
    pub fn coefficients(&self, fi: usize, port: usize, m: i32, n: i32) -> PlaneCoefficients {
        self.try_coefficients(fi, port, m, n)
            .expect("admitted plane spectrum indices")
    }

    pub fn try_coefficients(
        &self,
        fi: usize,
        port: usize,
        m: i32,
        n: i32,
    ) -> Result<PlaneCoefficients, String> {
        if fi >= self.data.len()
            || port >= 2
            || (m as i64).abs() * 2 >= self.nx as i64
            || (n as i64).abs() * 2 >= self.ny as i64
        {
            return Err("plane spectrum index outside admitted Fourier roster".into());
        }
        let ix = m.rem_euclid(self.nx as i32) as usize;
        let iy = n.rem_euclid(self.ny as i32) as usize;
        let at = iy * self.nx + ix;
        let kx = TAU * m as f64 / (self.nx as f64 * self.dx);
        let ky = TAU * n as f64 / (self.ny as f64 * self.dy);
        let origin = -0.5 * (kx * self.nx as f64 * self.dx + ky * self.ny as f64 * self.dy);
        let px = C::from_polar(1.0, origin + kx * self.dx * 0.5);
        let py = C::from_polar(1.0, origin + ky * self.dy * 0.5);
        let a = &self.data[fi][port].fields;
        Ok(PlaneCoefficients {
            ex: a[0][at] * px,
            ey: a[1][at] * py,
            hx: a[2][at] * py,
            hy: a[3][at] * px,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::floquet::modal::{C0, Mode};

    #[test]
    fn plane_dft_actual_clocks_staggered_xy_fft_and_independent_flux() {
        let nx = 8;
        let ny = 10;
        let nz = 7;
        let monitors = [2, 4];
        let dx = 0.0047 / nx as f64;
        let dy = 0.008140638795573723 / ny as f64;
        let dz = 0.00001;
        let f = 81e9;
        let count = 1024;
        let dt = 1.0 / f / count as f64;
        assert!(dt * C0 / dz < 1.0);
        let mode = Mode::yee(f, TAU / 0.0047, 0.0, dx, dy, dz, dt).unwrap();
        let wave = crate::floquet::modal::Extracted {
            plus: [C::new(0.31, -0.2), C::new(0.17, 0.19)],
            minus: [C::new(0.07, 0.11), C::new(-0.03, 0.01)],
        };
        let mut dft = PlaneDft::new(vec![f], nx, ny, monitors, 0, count, 2_000_000).unwrap();
        let mut e = std::array::from_fn(|_| vec![0.0; nx * ny * nz]);
        let mut h = e.clone();
        for step in 0..count {
            let te = (step as f64 + 1.0) * dt;
            let th = (step as f64 + 0.5) * dt;
            for k in 0..nz {
                let ef = mode.fields_at(wave, k as f64 * dz);
                let hf = mode.fields_at(wave, (k as f64 + 0.5) * dz);
                for j in 0..ny {
                    for i in 0..nx {
                        let idx = i + nx * (j + ny * k);
                        let x = -0.0047 / 2.0 + i as f64 * dx;
                        let px = C::from_polar(1.0, -mode.kx * (x + dx / 2.0));
                        let py = C::from_polar(1.0, -mode.kx * x);
                        let et = C::from_polar(1.0, TAU * f * te);
                        let ht = C::from_polar(1.0, TAU * f * th);
                        e[0][idx] = (ef.ex * px * et).re;
                        e[1][idx] = (ef.ey * py * et).re;
                        h[0][idx] = (hf.hx * py * ht).re;
                        h[1][idx] = (hf.hy * px * ht).re;
                    }
                }
            }
            dft.accumulate(&e, &h, nx, ny, nz, monitors, step, dt)
                .unwrap();
        }
        let result = dft.finalize(dx, dy).unwrap();
        for (port, k) in monitors.iter().enumerate() {
            let got = result.coefficients(0, port, 1, 0);
            let extracted = mode
                .extract(got, *k as f64 * dz, (*k as f64 + 0.5) * dz, 0.0)
                .unwrap();
            for p in 0..2 {
                assert!((extracted.plus[p] - wave.plus[p]).norm() < 1e-12);
                assert!((extracted.minus[p] - wave.minus[p]).norm() < 1e-12);
            }
            let exact = mode
                .fields_at(wave, *k as f64 * dz)
                .signed_flux(nx as f64 * dx * ny as f64 * dy);
            let interpolation = (mode.kz_discrete.re * dz / 2.0).cos();
            assert!((result.independent_flux[0][port] - exact * interpolation).abs() < 1e-17);
            assert!(result.coefficients(0, port, 0, 0).ex.norm() < 1e-14);
        }
        assert_eq!(result.sample_count, count);
        assert_eq!(result.e_window_s, [dt, count as f64 * dt]);
        assert_eq!(result.h_window_s, [0.5 * dt, (count as f64 - 0.5) * dt]);
    }

    #[test]
    fn plane_dft_refuses_resource_incomplete_and_repeated_samples() {
        assert!(PlaneDft::new(vec![81e9], 1000, 1000, [1, 2], 0, 10, 100).is_err());
        let mut dft = PlaneDft::new(vec![81e9], 4, 4, [1, 2], 0, 2, 100_000).unwrap();
        let e = std::array::from_fn(|_| vec![0.0; 4 * 4 * 4]);
        let h = e.clone();
        dft.accumulate(&e, &h, 4, 4, 4, [1, 2], 0, 1e-14).unwrap();
        assert!(dft.accumulate(&e, &h, 4, 4, 4, [1, 2], 0, 1e-14).is_err());
        assert!(dft.finalize(1e-4, 1e-4).is_err());
    }
}
