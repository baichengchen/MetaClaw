//! Request to result: plan, structure runs, incident reference run, S-parameter
//! extraction and `metaclaw.harp-unit-cell-result/1`.
//!
//! Extraction (fundamental (0,0) order, `exp(+j omega t)`): the (0,0)
//! amplitude of a periodic Yee field is its plane mean. With `E_r`, `E_t` the
//! DFTs of the mean tangential E on the reflection plane `z_kr` and on z = 0,
//! and `I_r`, `I_t` those of the incident reference run on the same planes,
//! `S11 = (E_r - I_r)/I_r * exp(-2 j k0 (z_ref - z_kr))` and
//! `S21 = E_t / I_t * exp(-j k0 z_ref)`: the free-space path from the
//! reference plane to z = 0 is applied analytically, the sub-cell offset of
//! the reflection plane likewise. Cross-polar terms use the other component
//! over the same co-polar reference.
use super::abi::{PARTIAL_RING, SERIES_WORDS};
use super::mesh::{Plan, plan};
use super::request::{Polarization, Request, ZMin};
use super::run::{CellExecutor, RunOutput, RunSpec, Stop, device_bytes};
use crate::aperture_tiles::Complex64;
use crate::periodic_cell::layout::C0;
use serde_json::{Value, json};
use std::f64::consts::PI;
use std::time::Instant;

/// Result schema identifier.
pub const RESULT_SCHEMA: &str = "metaclaw.harp-unit-cell-result/1";
/// Most steps of one run.
pub const MAX_STEPS: usize = 4_000_000;
/// Throughput assumed by the wall-time admission estimate (Yee cell-steps/s).
pub const ADMISSION_THROUGHPUT: f64 = 5.0e9;
/// A run whose power balance exceeds 1 by more than this is not passive.
pub const PASSIVITY_MARGIN: f64 = 1.0e-3;

/// Broadband source pulse `exp(-(t-t0)^2/(2 s^2)) sin(2 pi fc (t-t0))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    pub carrier_hz: f64,
    pub sigma_s: f64,
    pub delay_s: f64,
}

impl Pulse {
    /// Pulse covering `f_lo..f_hi`: the spectrum at `fc +- B` is `exp(-2)`
    /// of its peak, `B = max(1.25 (f_hi - f_lo)/2, 0.1 fc)` capped at
    /// `fc / 2.5` (DC content below `exp(-12.5)`); delay five sigma.
    pub fn for_band(f_lo: f64, f_hi: f64) -> Self {
        let fc = 0.5 * (f_lo + f_hi);
        let b = (0.625 * (f_hi - f_lo)).max(0.1 * fc).min(fc / 2.5);
        let sigma = 1.0 / (PI * b);
        Self {
            carrier_hz: fc,
            sigma_s: sigma,
            delay_s: 5.0 * sigma,
        }
    }

    pub fn at(&self, t: f64) -> f64 {
        let u = t - self.delay_s;
        (-(u * u) / (2.0 * self.sigma_s * self.sigma_s)).exp()
            * (2.0 * PI * self.carrier_hz * u).sin()
    }

    /// Spectrum magnitude relative to its value at the carrier.
    pub fn relative_spectrum(&self, f: f64) -> f64 {
        let a = 2.0 * PI * PI * self.sigma_s * self.sigma_s;
        let s = |f: f64| {
            ((-a * (f - self.carrier_hz).powi(2)).exp()
                - (-a * (f + self.carrier_hz).powi(2)).exp())
            .abs()
        };
        s(f) / s(self.carrier_hz)
    }
}

/// DFTs `dt sum_n s[n-1] exp(-j w n dt)`, `n = 1..=steps`, of series column
/// `word` at every frequency.
pub fn dft(series: &[f64], word: usize, dt: f64, frequencies: &[f64]) -> Vec<Complex64> {
    let steps = series.len() / SERIES_WORDS;
    frequencies
        .iter()
        .map(|&f| {
            let w = 2.0 * PI * f * dt;
            let rot = Complex64::from_polar(1.0, -w);
            let mut z = rot;
            let mut acc = Complex64::new(0.0, 0.0);
            for n in 1..=steps {
                if n % 1024 == 0 {
                    z = Complex64::from_polar(1.0, -w * n as f64);
                }
                acc += z * series[(n - 1) * SERIES_WORDS + word];
                z *= rot;
            }
            acc * dt
        })
        .collect()
}

/// S-parameters of one polarisation.
#[derive(Clone, Debug, PartialEq)]
pub struct Sparams {
    pub polarization: Polarization,
    pub s11: Vec<Complex64>,
    pub cross_s11: Vec<Complex64>,
    pub s21: Option<Vec<Complex64>>,
    pub cross_s21: Option<Vec<Complex64>>,
    pub power_balance: Vec<f64>,
}

/// Extract S-parameters from a structure run and the incident reference.
pub fn extract(
    r: &Request,
    p: &Plan,
    structure: &RunOutput,
    reference: &RunOutput,
) -> Result<Sparams, String> {
    let fs = &r.frequencies_hz;
    let dt = p.grid.dt;
    let (co, cross) = match structure.polarization {
        Polarization::X => (0, 1),
        Polarization::Y => (1, 0),
    };
    let ref_co = match reference.polarization {
        Polarization::X => 0,
        Polarization::Y => 1,
    };
    let er = dft(&structure.series, co, dt, fs);
    let ex = dft(&structure.series, cross, dt, fs);
    let ir = dft(&reference.series, ref_co, dt, fs);
    let open = r.z_min == ZMin::Open;
    let (et, etx, it) = if open {
        (
            dft(&structure.series, 2 + co, dt, fs),
            dft(&structure.series, 2 + cross, dt, fs),
            dft(&reference.series, 2 + ref_co, dt, fs),
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let mut s11 = Vec::with_capacity(fs.len());
    let mut cross_s11 = Vec::with_capacity(fs.len());
    let mut s21 = Vec::new();
    let mut cross_s21 = Vec::new();
    let mut power = Vec::with_capacity(fs.len());
    for (n, &f) in fs.iter().enumerate() {
        let k0 = 2.0 * PI * f / C0;
        if !ir[n].norm_sqr().is_normal() || (open && !it[n].norm_sqr().is_normal()) {
            return Err(format!(
                "The incident reference has no usable amplitude at {:.6} GHz.",
                f * 1e-9
            ));
        }
        let shift = Complex64::from_polar(1.0, -2.0 * k0 * (r.reference_plane_z - p.z_refl));
        let a = (er[n] - ir[n]) / ir[n] * shift;
        let b = ex[n] / ir[n] * shift;
        let mut pb = a.norm_sqr() + b.norm_sqr();
        s11.push(a);
        cross_s11.push(b);
        if open {
            let path = Complex64::from_polar(1.0, -k0 * r.reference_plane_z);
            let t = et[n] / it[n] * path;
            let tx = etx[n] / it[n] * path;
            pb += t.norm_sqr() + tx.norm_sqr();
            s21.push(t);
            cross_s21.push(tx);
        }
        power.push(pb);
    }
    let finite = s11
        .iter()
        .chain(&cross_s11)
        .chain(&s21)
        .chain(&cross_s21)
        .all(|z| z.re.is_finite() && z.im.is_finite());
    if !finite {
        return Err("The extracted S-parameters are not finite; the run diverged.".into());
    }
    Ok(Sparams {
        polarization: structure.polarization,
        s11,
        cross_s11,
        s21: open.then_some(s21),
        cross_s21: open.then_some(cross_s21),
        power_balance: power,
    })
}

fn c2(v: &[Complex64]) -> Value {
    Value::Array(v.iter().map(|z| json!([z.re, z.im])).collect())
}

/// Time horizon and pulse of a planned request.
pub fn horizon(r: &Request, p: &Plan) -> Result<(Pulse, Stop), String> {
    let f_lo = r.frequencies_hz[0];
    let f_hi = *r.frequencies_hz.last().unwrap();
    let pulse = Pulse::for_band(f_lo, f_hi);
    for &f in &r.frequencies_hz {
        let s = pulse.relative_spectrum(f);
        if s.is_nan() || s < 1e-3 {
            return Err(format!(
                "The band is too wide for one pulse: {:.4} GHz is at {s:.1e} of the source spectrum.",
                f * 1e-9
            ));
        }
    }
    let g = &p.grid;
    let dt = g.dt;
    let span = g.z.nz as f64 * g.dz;
    let min_steps = ((2.0 * pulse.delay_s + 2.0 * span / C0) / dt).ceil() as usize;
    // A multiple of the series ring, so graph-driven runs check on a graph boundary.
    let check_interval = ((2.0 / (f_lo * dt)).round() as usize)
        .max(1)
        .div_ceil(PARTIAL_RING)
        * PARTIAL_RING;
    let cap = (r.time.max_time_s / dt).ceil();
    let max_steps = if cap >= MAX_STEPS as f64 {
        MAX_STEPS
    } else {
        cap as usize
    };
    if max_steps < min_steps + check_interval {
        return Err(format!(
            "time.max_time_s = {:e} s is shorter than the pulse and one round trip ({:e} s).",
            r.time.max_time_s,
            (min_steps + check_interval) as f64 * dt
        ));
    }
    Ok((
        pulse,
        Stop {
            min_steps,
            check_interval,
            decay_ratio: 10f64.powf(r.time.decay_db / 10.0),
            max_steps,
            fixed: false,
            max_wall_seconds: r.time.max_wall_seconds,
        },
    ))
}

/// Solve one request on `exec`. `progress(fraction, text)` reports stages.
pub fn solve(
    r: &Request,
    exec: &mut dyn CellExecutor,
    progress: &mut dyn FnMut(f64, &str),
) -> Result<Value, String> {
    let started = Instant::now();
    let p = plan(r)?;
    let (pulse, stop) = horizon(r, &p)?;
    let dt = p.grid.dt;
    let table: Vec<f64> = (0..stop.max_steps)
        .map(|n| pulse.at((n as f64 + 0.5) * dt))
        .collect();
    let spec = RunSpec {
        grid: &p.grid,
        coefficients: &p.coefficients,
        pulse: &table,
        stop,
    };
    let bytes = device_bytes(&spec);
    if let Some(limit) = exec.memory_limit()
        && bytes > limit
    {
        return Err(format!(
            "The grid needs {:.2} GiB of device memory, above the {:.2} GiB available.",
            bytes as f64 / (1u64 << 30) as f64,
            limit as f64 / (1u64 << 30) as f64
        ));
    }
    let npol = r.polarizations.len();
    let estimate =
        npol as f64 * stop.min_steps as f64 * p.grid.yee_cells() as f64 / ADMISSION_THROUGHPUT;
    if estimate > r.time.max_wall_seconds {
        return Err(format!(
            "The estimated solve time of {estimate:.0} s exceeds time.max_wall_seconds = {:.0} s.",
            r.time.max_wall_seconds
        ));
    }
    progress(
        0.02,
        &format!(
            "grid {} x {} x {}, dt {:.3e} s, {} PEC edges",
            p.grid.nx, p.grid.ny, p.grid.z.nz, dt, p.pec_edges
        ),
    );
    let setup_seconds = started.elapsed().as_secs_f64();
    let log_floor = stop.decay_ratio.ln();
    let solve_started = Instant::now();
    let structure = {
        let mut report = |pol: usize, step: usize, ratio: f64| {
            let phase = if step < stop.min_steps {
                0.5 * step as f64 / stop.min_steps as f64
            } else {
                0.5 + 0.5 * (ratio.max(1e-300).ln() / log_floor).clamp(0.0, 1.0)
            };
            let fraction = 0.05 + 0.85 * (pol as f64 + phase) / npol as f64;
            progress(
                fraction,
                &format!(
                    "polarisation {}: step {step}, energy {:.1} dB",
                    r.polarizations[pol].name(),
                    10.0 * ratio.max(1e-300).log10()
                ),
            );
        };
        exec.run(&spec, &r.polarizations, &mut report)?
    };
    let steps = structure.iter().map(|o| o.steps).max().unwrap_or(0);
    let reference_stop = Stop {
        fixed: true,
        max_steps: steps,
        ..stop
    };
    let reference_spec = RunSpec {
        grid: &p.reference,
        coefficients: &Default::default(),
        pulse: &table,
        stop: reference_stop,
    };
    progress(0.92, "incident reference");
    let reference = exec.run(&reference_spec, &[Polarization::X], &mut |_, _, _| {})?;
    let solve_seconds = solve_started.elapsed().as_secs_f64();
    let mut pols = serde_json::Map::new();
    let mut passive = true;
    let mut worst_decay: f64 = f64::NEG_INFINITY;
    let mut decayed = true;
    let mut steps_by = serde_json::Map::new();
    for out in &structure {
        let s = extract(r, &p, out, &reference[0])?;
        passive &= s.power_balance.iter().all(|&b| b <= 1.0 + PASSIVITY_MARGIN);
        worst_decay = worst_decay.max(10.0 * out.energy_ratio.max(1e-300).log10());
        decayed &= out.decayed;
        steps_by.insert(out.polarization.name().into(), json!(out.steps));
        pols.insert(
            out.polarization.name().into(),
            json!({
                "s11": c2(&s.s11),
                "s21": s.s21.as_deref().map_or(Value::Null, c2),
                "cross_s11": c2(&s.cross_s11),
                "cross_s21": s.cross_s21.as_deref().map_or(Value::Null, c2),
                "power_balance": s.power_balance,
            }),
        );
    }
    let g = &p.grid;
    let loss_note = if p.models.loss == "lossless" {
        "no dielectric loss in the request".to_string()
    } else {
        format!(
            "sigma = 2 pi f_c eps0 eps_r tan(delta) at f_c = {:.6} GHz",
            p.models.band_centre_hz * 1e-9
        )
    };
    progress(1.0, "completed");
    Ok(json!({
        "schema": RESULT_SCHEMA,
        "status": "completed_unvalidated",
        "label": r.label,
        "convention": "exp(+j omega t); S11 referred to reference_plane_z_m; S21 from reference_plane_z_m to z = 0",
        "grid": {
            "nx": g.nx, "ny": g.ny, "nz": g.z.nz,
            "dx_m": g.dx, "dy_m": g.dy, "dz_m": g.dz,
            "steps": steps, "dt_s": g.dt,
            "steps_by_polarization": steps_by,
            "cpml_cells": g.z.pz_hi,
            "k_zero": g.z.k0, "k_reflection": g.z.k_refl, "k_source": g.z.k_src,
            "reflection_plane_z_m": p.z_refl,
            "cells_per_wavelength_effective": p.cells_per_wavelength_effective,
            "pec_edges": p.pec_edges,
        },
        "engine": exec.engine(),
        "frequencies_hz": r.frequencies_hz,
        "reference_plane_z_m": r.reference_plane_z,
        "z_min": match r.z_min { ZMin::Pec => "pec", ZMin::Open => "open" },
        "polarizations": pols,
        "models": {
            "loss": p.models.loss,
            "loss_detail": loss_note,
            "thin_metal": p.models.thin_metal,
            "thick_metal": p.models.thick_metal,
            "metal_surface_loss": "not modelled (PEC)",
            "resistive_conductor": if p.models.resistive_conductor { "volume_conductivity" } else { "none" },
            "rasterisation": "volume-averaged cells (8x8 lateral samples, exact z overlap), four-cell edge mean; metal by edge midpoint; sheets on the nearest node plane",
            "incident_normalisation": "one-column vacuum run on the same z grid and time step; free-space path from the reference plane to z = 0 applied analytically",
        },
        "pulse": {
            "carrier_hz": pulse.carrier_hz, "sigma_s": pulse.sigma_s, "delay_s": pulse.delay_s,
        },
        "checks": {
            "passive": passive,
            "late_field_decay_db": worst_decay,
            "decay_target_db": r.time.decay_db,
            "decayed": decayed,
            "higher_orders_propagating": false,
        },
        "seconds": { "setup": setup_seconds, "solve": solve_seconds },
        "performance": {
            "device_bytes": bytes,
            "yee_cells": g.yee_cells(),
            "cell_steps": g.yee_cells() as f64 * structure.iter().map(|o| o.steps as f64).sum::<f64>(),
            "stepping_seconds": structure.iter().map(|o| o.stepping_seconds).sum::<f64>(),
            "reference_stepping_seconds": reference[0].stepping_seconds,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pulse_covers_the_band_without_dc() {
        let p = Pulse::for_band(57e9, 71e9);
        for f in [57e9, 64e9, 71e9] {
            assert!(p.relative_spectrum(f) > 0.25, "{f}");
        }
        assert!(p.relative_spectrum(1e6) < 1e-5);
        assert!((p.at(0.0)).abs() < 1e-5);
    }

    #[test]
    fn dft_of_a_delayed_impulse_is_a_phase() {
        let dt = 1e-12;
        let mut series = vec![0.0; 100 * SERIES_WORDS];
        series[9 * SERIES_WORDS] = 1.0;
        let z = dft(&series, 0, dt, &[5e10]);
        let expect = Complex64::from_polar(dt, -2.0 * PI * 5e10 * 10.0 * dt);
        assert!((z[0] - expect).norm() < 1e-25);
    }
}
