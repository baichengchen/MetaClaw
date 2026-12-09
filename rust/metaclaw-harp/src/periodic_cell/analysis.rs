//! Reference normalisation, plane powers, unit-cell means, Floquet orders and
//! the binary plane/volume dumps. All reductions run in fixed column order.
use super::diagnostics::{
    self, INTEGER_WAVELENGTH_BAND, NEAR_CUTOFF_BAND, NONPROPAGATING_POWER_WARNING,
    SOURCE_BAND_SIGMAS,
};
use super::layout::{C0, Layout, Materials, try_with_capacity};
use super::request::{Polarization, Request};
use super::solver::{PLANE_E, PLANES, RunOutput, Termination};
use rustfft::num_complex::Complex64;
use serde_json::{Value, json};

/// Result schema identifier.
pub const RESULT_SCHEMA: &str = "metaclaw.harp-periodic-cell-result/1";
/// Backend identifier.
pub const BACKEND: &str = "rust-harp-periodic-cell-yee-f64-cpu";

const EXIT: usize = 0;
const REFLECTION: usize = 1;
const BASE: usize = 2;

/// Staggering of each plane component in half cells: (x offset, y offset).
/// Ex (i+1/2, j), Ey (i, j+1/2), Hx (i, j+1/2), Hy (i+1/2, j).
const OFFSETS: [(usize, usize); 4] = [(1, 0), (0, 1), (0, 1), (1, 0)];

/// Result keys whose value may legitimately be `null`; a `null` anywhere else
/// means a non-finite number reached `json!` and fails the run.
const NULLABLE: [&str; 7] = [
    "label",
    "absorbed_volume",
    "absorbed_volume_uncorrected",
    "closure",
    "exit_plane_file",
    "volume_file",
    "nearest_cutoff_order",
];

fn c2(z: Complex64) -> Value {
    json!([z.re, z.im])
}

/// Analysed output of one request.
pub struct Analysis {
    pub result: Value,
    pub exit_plane: Option<Vec<u8>>,
    pub volume: Option<Vec<u8>>,
}

struct Plane<'a> {
    e: &'a [Complex64],
    h: &'a [Complex64],
    nf: usize,
}

impl Plane<'_> {
    /// Component 0..4 = Ex, Ey, Hx, Hy.
    fn get(&self, col: usize, plane: usize, f: usize, comp: usize) -> Complex64 {
        let n = ((col * PLANES + plane) * self.nf + f) * PLANE_E + comp % 2;
        if comp < 2 { self.e[n] } else { self.h[n] }
    }
}

fn sz(e: [Complex64; 4]) -> f64 {
    0.5 * (e[0] * e[3].conj() - e[1] * e[2].conj()).re
}

/// Weighted cell index pairs of a node at half-cell coordinate `x2` along an
/// axis of `cells` unit cells of `per` mesh cells each.
fn cell_weights(x2: usize, per: usize, cells: usize) -> [(usize, f64); 2] {
    let span = 2 * per;
    let c = (x2 / span) % cells;
    if x2.is_multiple_of(span) {
        [(c, 0.5), ((c + cells - 1) % cells, 0.5)]
    } else {
        [(c, 1.0), (c, 0.0)]
    }
}

/// Floquet amplitude of `field` (one value per column `i*ny + j`).
fn order_amplitude(
    field: &[Complex64],
    nx: usize,
    ny: usize,
    off: (usize, usize),
    m: i64,
    n: i64,
) -> Complex64 {
    let tau = 2.0 * std::f64::consts::PI;
    let phase = |q: i64, x2: usize, n2: usize| -> Complex64 {
        let r = (q * x2 as i64).rem_euclid(2 * n2 as i64);
        Complex64::from_polar(1.0, tau * r as f64 / (2 * n2) as f64)
    };
    let px: Vec<Complex64> = (0..nx).map(|i| phase(m, 2 * i + off.0, nx)).collect();
    let mut total = Complex64::new(0.0, 0.0);
    for j in 0..ny {
        let mut row = Complex64::new(0.0, 0.0);
        for i in 0..nx {
            row += field[i * ny + j] * px[i];
        }
        total += row * phase(n, 2 * j + off.1, ny);
    }
    total / (nx * ny) as f64
}

fn push_complex(out: &mut Vec<u8>, z: Complex64) {
    out.extend_from_slice(&z.re.to_le_bytes());
    out.extend_from_slice(&z.im.to_le_bytes());
}

/// Bytes of `values` complex numbers, refusing an overflowing size.
fn dump_len(values: [usize; 3]) -> Result<usize, String> {
    values
        .iter()
        .try_fold(16usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| "dump size overflows the platform's index range".to_string())
}

/// Power bookkeeping of one side's listed orders. Orders beyond the lateral
/// mesh Nyquist limit (`aliased`) repeat a lower order and are left out.
#[derive(Default)]
struct OrderSums {
    propagating: f64,
    nonpropagating: f64,
    /// Non-aliased, non-propagating orders above the warning level.
    loud: Vec<(i64, i64, f64)>,
}

fn order_label(m: i64, n: i64) -> String {
    format!("({m},{n})")
}

/// Assemble `result.json` content and the optional binary dumps.
#[allow(clippy::too_many_arguments)]
pub fn analyse(
    r: &Request,
    l: &Layout,
    materials: &Materials,
    spectrum: &[f64],
    structure: &RunOutput,
    reference: &RunOutput,
    volume_stride: usize,
    wall_seconds: f64,
) -> Result<Analysis, String> {
    let (nx, ny) = (l.nx, l.ny);
    let ncol = nx * ny;
    let finite = |v: &[Complex64]| v.iter().all(|z| z.re.is_finite() && z.im.is_finite());
    if ![
        &structure.planes_e,
        &structure.planes_h,
        &structure.volume,
        &reference.planes_e,
        &reference.planes_h,
    ]
    .iter()
    .all(|v| finite(v))
    {
        return Err("a DFT accumulator is non-finite (solution diverged)".into());
    }
    let nf = r.frequencies_hz.len();
    let co = match r.polarization {
        Polarization::X => 0,
        Polarization::Y => 1,
    };
    let partner = if co == 0 { 3 } else { 2 };
    let sp = Plane {
        e: &structure.planes_e,
        h: &structure.planes_h,
        nf,
    };
    let rp = Plane {
        e: &reference.planes_e,
        h: &reference.planes_h,
        nf,
    };
    let lx = nx as f64 * l.dx;
    let ly = ny as f64 * l.dy;
    let mx = r.max_order_x as i64;
    let my = r.max_order_y as i64;
    let sz_cells = l.structure_cells_z;
    let vs = structure.volume_slots;
    let mut warnings: Vec<String> = Vec::new();
    let mut freq_out = Vec::with_capacity(nf);
    let exit_len = dump_len([nf, 4, ncol])?;
    let volume_len = dump_len([nf, 3 * sz_cells + 2, ncol])?;
    let mut exit_bytes = if r.write_exit_plane {
        Some(try_with_capacity::<u8>(exit_len, "exit-plane dump")?)
    } else {
        None
    };
    let mut volume_bytes = if r.write_volume_fields {
        Some(try_with_capacity::<u8>(volume_len, "volume dump")?)
    } else {
        None
    };
    for f in 0..nf {
        let freq = r.frequencies_hz[f];
        let ghz = format!("{:.6}", freq * 1e-9);
        let lambda = C0 / freq;
        let refs =
            |plane: usize| -> [Complex64; 4] { [0, 1, 2, 3].map(|c| rp.get(0, plane, f, c)) };
        let ref_exit = refs(EXIT);
        let ref_refl = refs(REFLECTION);
        let ref_base = refs(BASE);
        let inc = sz(ref_exit);
        if !(inc.is_finite() && inc > 0.0) {
            return Err(format!(
                "reference incident power density {inc:e} at {freq:e} Hz is not positive"
            ));
        }
        let norm_e = |plane: &[Complex64; 4]| plane[co];
        let norm_h = |plane: &[Complex64; 4]| plane[partner];
        let (e_exit, h_exit) = (norm_e(&ref_exit), norm_h(&ref_exit));
        let (e_refl, h_refl) = (norm_e(&ref_refl), norm_h(&ref_refl));
        let e_base = norm_e(&ref_base);
        // Every reported value is divided by one of these phasors.
        for (name, z) in [
            ("e_exit", e_exit),
            ("h_exit", h_exit),
            ("e_reflection", e_refl),
            ("h_reflection", h_refl),
            ("e_base", e_base),
        ] {
            if !z.norm_sqr().is_normal() {
                return Err(format!(
                    "reference {name} phasor ({:e}, {:e}) at {freq:e} Hz has a zero, subnormal or non-finite magnitude; the reference run did not resolve the incident wave",
                    z.re, z.im
                ));
            }
        }
        let scale = |plane: &[Complex64; 4], comp: usize| -> Complex64 {
            if comp < 2 {
                norm_e(plane)
            } else {
                norm_h(plane)
            }
        };

        // Plane fields per component, column order.
        let mut exit: [Vec<Complex64>; 4] = Default::default();
        let mut scat: [Vec<Complex64>; 4] = Default::default();
        for comp in 0..4 {
            let mut e = try_with_capacity(ncol, "exit-plane fields")?;
            e.extend((0..ncol).map(|c| sp.get(c, EXIT, f, comp)));
            exit[comp] = e;
            let mut s = try_with_capacity(ncol, "scattered reflection-plane fields")?;
            s.extend((0..ncol).map(|c| sp.get(c, REFLECTION, f, comp) - ref_refl[comp]));
            scat[comp] = s;
        }
        let mut t_sum = 0.0;
        let mut r_sum = 0.0;
        for c in 0..ncol {
            t_sum += sz([exit[0][c], exit[1][c], exit[2][c], exit[3][c]]);
            r_sum += sz([scat[0][c], scat[1][c], scat[2][c], scat[3][c]]);
        }
        let transmitted = t_sum / ncol as f64 / inc;
        let reflected = -(r_sum / ncol as f64) / inc;

        let absorbed_uncorrected = if r.volume_loss {
            let mut total = 0.0;
            for col in 0..ncol {
                let base = (col * nf + f) * vs;
                let v = &structure.volume[base..base + vs];
                for comp in 0..3 {
                    let p = &materials.profiles[comp][materials.index[comp][col] as usize];
                    let (start, count) = match comp {
                        0 => (0, sz_cells + 1),
                        1 => (sz_cells + 1, sz_cells + 1),
                        _ => (2 * sz_cells + 2, sz_cells),
                    };
                    for s in 0..count {
                        let sigma = p.sigma[l.k_base + s];
                        if sigma > 0.0 {
                            total += 0.5 * sigma * v[start + s].norm_sqr();
                        }
                    }
                }
            }
            Some(total * l.dx * l.dy * l.dz / (inc * lx * ly))
        } else {
            None
        };
        // The semi-implicit conduction update dissipates
        // sigma ((E^n + E^{n+1})/2)^2, i.e. 0.5 sigma |E|^2 cos^2(w dt/2), while
        // the conserved discrete flux carries one factor cos(w dt/2) that cancels
        // in T and R: A = A_uncorrected * cos(w dt/2) (see README).
        let stagger = (2.0 * std::f64::consts::PI * freq * l.dt * 0.5).cos();
        let absorbed = absorbed_uncorrected.map(|a| a * stagger);
        let closure = absorbed.map(|a| 1.0 - transmitted - reflected - a);

        // Unit-cell means of the normalised tangential E on the exit plane.
        let ncells = r.cells_x * r.cells_y;
        let cross = 1 - co;
        let mut cell_sum = [
            vec![Complex64::new(0.0, 0.0); ncells],
            vec![Complex64::new(0.0, 0.0); ncells],
        ];
        let mut cell_w = [vec![0.0; ncells], vec![0.0; ncells]];
        for (slot, comp) in [co, cross].into_iter().enumerate() {
            let off = OFFSETS[comp];
            for i in 0..nx {
                let wx = cell_weights(2 * i + off.0, r.per_pitch_x, r.cells_x);
                for j in 0..ny {
                    let wy = cell_weights(2 * j + off.1, r.per_pitch_y, r.cells_y);
                    let value = exit[comp][i * ny + j] / e_exit;
                    for &(cx, ax) in &wx {
                        for &(cy, ay) in &wy {
                            let w = ax * ay;
                            if w > 0.0 {
                                cell_sum[slot][cx + r.cells_x * cy] += value * w;
                                cell_w[slot][cx + r.cells_x * cy] += w;
                            }
                        }
                    }
                }
            }
        }
        let cell_mean = |slot: usize| -> Vec<Value> {
            (0..ncells)
                .map(|n| c2(cell_sum[slot][n] / cell_w[slot][n]))
                .collect()
        };

        // Floquet orders. `propagating` is the brief's analytic test q < 1;
        // `q`, `near_cutoff` and `aliased` are diagnostics beside it.
        let orders = |fields: &[Vec<Complex64>; 4],
                      plane: &[Complex64; 4],
                      sign: f64|
         -> (Vec<Value>, OrderSums) {
            let mut out = Vec::new();
            let mut sums = OrderSums::default();
            for m in -mx..=mx {
                for n in -my..=my {
                    let a: [Complex64; 4] =
                        [0, 1, 2, 3].map(|c| order_amplitude(&fields[c], nx, ny, OFFSETS[c], m, n));
                    let q = diagnostics::cutoff_ratio(m, n, lambda, lx, ly);
                    let propagating = q < 1.0;
                    let aliased = diagnostics::aliased(m, nx) || diagnostics::aliased(n, ny);
                    let power = sign * sz(a) / inc;
                    if !aliased {
                        if propagating {
                            sums.propagating += power;
                        } else {
                            sums.nonpropagating += power;
                            if power.abs() > NONPROPAGATING_POWER_WARNING {
                                sums.loud.push((m, n, power));
                            }
                        }
                    }
                    out.push(json!({
                        "m": m, "n": n, "propagating": propagating,
                        "q": q, "near_cutoff": diagnostics::near_cutoff(q), "aliased": aliased,
                        "ex": c2(a[0] / scale(plane, 0)), "ey": c2(a[1] / scale(plane, 1)),
                        "hx": c2(a[2] / scale(plane, 2)), "hy": c2(a[3] / scale(plane, 3)),
                        "power": power,
                    }));
                }
            }
            (out, sums)
        };
        let (transmitted_orders, t_orders) = orders(&exit, &ref_exit, 1.0);
        let (reflected_orders, r_orders) = orders(&scat, &ref_refl, -1.0);

        // Hazard diagnostics (analytic; they never change a field value).
        let mut near: Vec<(i64, i64, f64)> = Vec::new();
        for m in -mx..=mx {
            for n in -my..=my {
                let q = diagnostics::cutoff_ratio(m, n, lambda, lx, ly);
                if diagnostics::near_cutoff(q)
                    && !diagnostics::aliased(m, nx)
                    && !diagnostics::aliased(n, ny)
                {
                    near.push((m, n, q));
                }
            }
        }
        if !near.is_empty() {
            let list: Vec<String> = near
                .iter()
                .map(|&(m, n, q)| format!("{} q={q:.5}", order_label(m, n)))
                .collect();
            warnings.push(format!(
                "{ghz} GHz: reported orders near cutoff (|q - 1| < {NEAR_CUTOFF_BAND}): {}; their powers, cell_transmission and the exit-plane dump depend on cpml_cells, the air gaps and the run length and may not be time-converged",
                list.join(", ")
            ));
        }
        let period_x = diagnostics::axis_period(lx, lambda);
        let period_y = diagnostics::axis_period(ly, lambda);
        for (axis, p) in [("x", period_x), ("y", period_y)] {
            if p.near_integer {
                warnings.push(format!(
                    "{ghz} GHz: the lattice period along {axis} is {:.5} wavelengths, within {}% of {} wavelengths (order {} at grazing, q = {:.5}, reported or not); results are not time-converged and depend on cpml_cells and the air gaps",
                    p.wavelengths,
                    INTEGER_WAVELENGTH_BAND * 100.0,
                    p.nearest_order,
                    p.nearest_order,
                    p.order_ratio * p.order_ratio
                ));
            }
        }
        let nearest = diagnostics::nearest_cutoff_order(lambda, lx, ly, nx, ny);
        if let Some((m, n, q)) = nearest {
            let reported = m <= mx && n <= my;
            let axis_warned =
                (n == 0 && period_x.near_integer) || (m == 0 && period_y.near_integer);
            if diagnostics::near_cutoff(q) && !reported && !axis_warned {
                warnings.push(format!(
                    "{ghz} GHz: order (+-{m},+-{n}) outside the reported range is near cutoff (q = {q:.5}); results may not be time-converged and depend on cpml_cells and the air gaps"
                ));
            }
        }
        for (side, sums) in [("transmitted", &t_orders), ("reflected", &r_orders)] {
            if !sums.loud.is_empty() {
                let list: Vec<String> = sums
                    .loud
                    .iter()
                    .map(|&(m, n, p)| format!("{} {p:.3e}", order_label(m, n)))
                    .collect();
                warnings.push(format!(
                    "{ghz} GHz: non-propagating {side} orders carry more than {NONPROPAGATING_POWER_WARNING:e} of the incident power: {}",
                    list.join(", ")
                ));
            }
        }
        let side = |sums: &OrderSums, plane_total: f64| {
            json!({
                "propagating_power": sums.propagating,
                "power_fraction_in_nonpropagating_orders": sums.nonpropagating,
                "unlisted_power": plane_total - sums.propagating - sums.nonpropagating,
            })
        };
        let period = |p: diagnostics::AxisPeriod| {
            json!({
                "wavelengths": p.wavelengths,
                "nearest_order": p.nearest_order,
                "order_ratio": p.order_ratio,
                "q": p.order_ratio * p.order_ratio,
                "near_integer": p.near_integer,
            })
        };
        let diag = json!({
            "period_x": period(period_x),
            "period_y": period(period_y),
            "nearest_cutoff_order": match nearest {
                Some((m, n, q)) => json!({"m": m, "n": n, "q": q,
                                          "near_cutoff": diagnostics::near_cutoff(q)}),
                None => Value::Null,
            },
            "reported_near_cutoff_orders": near
                .iter()
                .map(|&(m, n, q)| json!({"m": m, "n": n, "q": q}))
                .collect::<Vec<_>>(),
            "transmitted": side(&t_orders, transmitted),
            "reflected": side(&r_orders, reflected),
        });

        if let Some(bytes) = exit_bytes.as_mut() {
            for comp in 0..4 {
                let s = scale(&ref_exit, comp);
                for j in 0..ny {
                    for i in 0..nx {
                        push_complex(bytes, exit[comp][i * ny + j] / s);
                    }
                }
            }
        }
        if let Some(bytes) = volume_bytes.as_mut() {
            let blocks = [
                (0, sz_cells + 1),
                (sz_cells + 1, sz_cells + 1),
                (2 * sz_cells + 2, sz_cells),
            ];
            for (start, count) in blocks {
                for s in 0..count {
                    for j in 0..ny {
                        for i in 0..nx {
                            let col = i * ny + j;
                            push_complex(
                                bytes,
                                structure.volume[(col * nf + f) * vs + start + s] / e_base,
                            );
                        }
                    }
                }
            }
        }

        freq_out.push(json!({
            "frequency_hz": freq,
            "source_spectrum_relative": spectrum[f],
            "reference": {
                "e_exit": c2(e_exit), "h_exit": c2(h_exit),
                "e_reflection": c2(e_refl), "h_reflection": c2(h_refl),
                "e_base": c2(e_base),
                "incident_power_density_w_per_m2": inc,
            },
            "power": {
                "transmitted": transmitted, "reflected": reflected,
                "absorbed_volume": absorbed, "closure": closure,
                "absorbed_volume_uncorrected": absorbed_uncorrected,
                "absorbed_time_stagger_factor": stagger,
            },
            "cell_transmission_co": cell_mean(0),
            "cell_transmission_cross": cell_mean(1),
            "transmitted_orders": transmitted_orders,
            "reflected_orders": reflected_orders,
            "diagnostics": diag,
        }));
    }
    for (name, bytes) in [
        ("exit_plane.f64", &exit_bytes),
        ("volume_e.f64", &volume_bytes),
    ] {
        if let Some(b) = bytes
            && !b
                .as_chunks::<8>()
                .0
                .iter()
                .all(|x| f64::from_le_bytes(*x).is_finite())
        {
            return Err(format!(
                "{name} contains a non-finite value (solution diverged)"
            ));
        }
    }

    let band = diagnostics::source_band(r.carrier_hz, r.sigma_s, lx, ly, nx, ny);
    if let Some((m, n, fc)) = band.nearest {
        warnings.push(format!(
            "source band: {} order cut-on frequencies c*|G| lie within carrier +- {SOURCE_BAND_SIGMAS} spectral sigmas ({:.4} GHz +- {:.4} GHz), nearest {:.4} GHz for (+-{m},+-{n}); energy near cut-on decays slowly, so the run may end on max_time and the DFT carries truncation leakage (x polarisation and 2-D lattices especially)",
            band.cutoffs_in_band,
            r.carrier_hz * 1e-9,
            SOURCE_BAND_SIGMAS * band.spectral_sigma_hz * 1e-9,
            fc * 1e-9
        ));
    }
    let truncation = structure.energy_ratio.sqrt();
    if structure.termination == Termination::MaxTime {
        warnings.push(format!(
            "termination: the run reached time.max_time_s before the field energy fell to decay_threshold (final energy ratio {:.3e}, truncation amplitude estimate {truncation:.3e}); the outputs are not time-converged and volume_e.f64 / absorbed_volume additionally carry decimation error; rerun with a larger max_time_s or a narrower source",
            structure.energy_ratio
        ));
    }

    let z_base = l.k_base as f64 * l.dz;
    let z_exit = l.k_exit as f64 * l.dz;
    let k_top = l.k_base + sz_cells;
    let k_upper = l.k_upper_cpml();
    let cell_steps = l.yee_cells() as f64 * structure.steps as f64;
    let speed = cell_steps / structure.stepping_seconds.max(1e-12);
    let dump_bytes =
        exit_bytes.as_ref().map_or(0, Vec::len) + volume_bytes.as_ref().map_or(0, Vec::len);
    let result = json!({
        "schema": RESULT_SCHEMA,
        "backend": BACKEND,
        "label": r.label,
        "grid": {
            "nx": nx, "ny": ny, "nz": l.nz, "dx_m": l.dx, "dy_m": l.dy, "dz_m": l.dz,
            "dt_s": l.dt, "steps": structure.steps, "cpml_cells": l.cpml,
            "k_source": l.k_source, "k_reflection": l.k_reflection, "k_base": l.k_base,
            "k_exit": l.k_exit, "z_base_m": z_base, "z_exit_m": z_exit,
            "z_reflection_m": l.k_reflection as f64 * l.dz,
            "exit_height_m": z_exit - z_base,
            "structure_cells_z": sz_cells,
            "volume_dft_stride": volume_stride,
            "volume_planes": sz_cells + 1,
            "k_upper_cpml": k_upper,
            "top_to_cpml_m": (k_upper - k_top) as f64 * l.dz,
            "exit_to_cpml_m": (k_upper - l.k_exit) as f64 * l.dz,
        },
        "material": {
            "epsilon_r": r.epsilon_r, "loss_tangent": r.loss_tangent,
            "loss_reference_hz": r.loss_reference_hz,
            "conductivity_s_per_m": materials.conductivity,
        },
        "termination": {
            "reason": match structure.termination {
                Termination::Decayed => "decayed",
                Termination::MaxTime => "max_time",
                Termination::Fixed => "fixed",
            },
            "energy_ratio": structure.energy_ratio,
            "simulated_time_s": structure.steps as f64 * l.dt,
            "truncation_amplitude_estimate": truncation,
        },
        "warnings": warnings,
        "diagnostics": {
            "near_cutoff_band": NEAR_CUTOFF_BAND,
            "integer_wavelength_band": INTEGER_WAVELENGTH_BAND,
            "nonpropagating_power_warning": NONPROPAGATING_POWER_WARNING,
            "source_band": {
                "spectral_sigma_hz": band.spectral_sigma_hz,
                "half_width_sigmas": SOURCE_BAND_SIGMAS,
                "cutoffs_in_band": band.cutoffs_in_band,
                "nearest_cut_on_hz": band.nearest.map_or(0.0, |(_, _, fc)| fc),
            },
        },
        "frequencies": freq_out,
        "exit_plane_file": if r.write_exit_plane { Value::from("exit_plane.f64") } else { Value::Null },
        "volume_file": if r.write_volume_fields { Value::from("volume_e.f64") } else { Value::Null },
        "performance": {
            "wall_seconds": wall_seconds,
            "stepping_seconds": structure.stepping_seconds,
            "reference_stepping_seconds": reference.stepping_seconds,
            "yee_cell_steps_per_second": speed,
            "yee_cell_steps_per_second_per_thread": speed / structure.threads as f64,
            "threads": structure.threads,
            "requested_threads": structure.requested_threads,
            "field_bytes": structure.state_bytes,
            "coefficient_bytes": structure.coefficient_bytes,
            "dump_bytes": dump_bytes,
            "peak_bytes_estimate": structure.state_bytes + structure.coefficient_bytes + dump_bytes,
        },
    });
    if !all_finite(&result, None) {
        return Err("result contains a non-finite value (solution diverged)".into());
    }
    Ok(Analysis {
        result,
        exit_plane: exit_bytes,
        volume: volume_bytes,
    })
}

/// Every number finite and `null` only under a [`NULLABLE`] key (`json!`
/// turns a non-finite f64 into `null`, so a stray `null` is a failure).
fn all_finite(v: &Value, key: Option<&str>) -> bool {
    match v {
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        Value::Null => key.is_some_and(|k| NULLABLE.contains(&k)),
        Value::Array(a) => a.iter().all(|x| all_finite(x, None)),
        Value::Object(o) => o.iter().all(|(k, x)| all_finite(x, Some(k))),
        _ => true,
    }
}
