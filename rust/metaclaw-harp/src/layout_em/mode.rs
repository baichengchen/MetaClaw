//! Observed quasi-TEM line planes. No source or termination is changed.
use super::*;
use crate::{observe::Complex64, physical::PhysicalMesh, two_port};
use serde_json::json;

/// Sparse physical measurements: 3 voltages, then 2 H loops at each section.
pub type ProbeChannels = Vec<Vec<(bool, usize, f64)>>;

/// Physical attenuation allowance length, independent of the qualification gate.
pub(super) fn loss_length(plans: &[Value], bounds_mm: [f64; 4]) -> f64 {
    if plans.len() < 2 {
        return (bounds_mm[1] - bounds_mm[0]).hypot(bounds_mm[3] - bounds_mm[2]) * 1e-3;
    }
    plans
        .iter()
        .flat_map(|a| {
            plans.iter().map(move |b| {
                (0..3)
                    .map(|k| {
                        let d = a["plane_position_mm"][k].as_f64().unwrap()
                            - b["plane_position_mm"][k].as_f64().unwrap();
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt()
                    * 1e-3
            })
        })
        .fold(0., f64::max)
}

pub(super) fn declaration(
    port: &Value,
    signal: &[[f64; 4]],
    ground: &[[f64; 4]],
    height: f64,
    step: f64,
    er: f64,
) -> Result<Option<Value>> {
    let Some(v) = port.get("line_mode") else {
        return Ok(None);
    };
    object(v, &["plane_offset_mm", "probe_spacing_mm"])?;
    let d = number(&v["plane_offset_mm"], 0.01, 1000.)?;
    let s = number(&v["probe_spacing_mm"], 0.01, 1000.)?;
    if d <= s {
        return Err("Line-mode plane offset must exceed its probe spacing".into());
    }
    let axis = if port["axis"] == "x" { 0 } else { 1 };
    let transverse = 1 - axis;
    let at: [f64; 2] = numbers(&port["at_mm"])?;
    let width = number(&port["width_mm"], 0.05, 100.)?;
    let lo = at[transverse] - width / 2.;
    let hi = at[transverse] + width / 2.;
    let reach = d + s + 2. * step;
    let candidates: Vec<f64> = [-1., 1.]
        .into_iter()
        .filter(|sign| {
            let end = at[axis] + sign * reach;
            let mut b = [0.; 4];
            b[2 * axis] = at[axis].min(end);
            b[2 * axis + 1] = at[axis].max(end);
            b[2 * transverse] = lo;
            b[2 * transverse + 1] = hi;
            if !board::covers_box(signal, b) || !board::covers_box(ground, b) {
                return false;
            }
            // A width change or branch anywhere on the sampled run refuses.
            !signal.iter().any(|r| {
                r[2 * axis] <= b[2 * axis + 1] + 1e-9
                    && r[2 * axis + 1] >= b[2 * axis] - 1e-9
                    && r[2 * transverse] <= hi + 1e-9
                    && r[2 * transverse + 1] >= lo - 1e-9
                    && (r[2 * transverse] < lo - 1e-9 || r[2 * transverse + 1] > hi + 1e-9)
            })
        })
        .collect();
    if candidates.len() != 1 {
        return Err("Line-mode port needs exactly one straight constant-width inward trace over continuous reference copper through its three probes and margin".into());
    }
    let sign = candidates[0];
    let mut plane = [at[0], at[1], height];
    plane[axis] += sign * d;
    Ok(Some(
        json!({"port":port["id"],"axis":axis,"sign":sign,"at_mm":at,"width_mm":width,
        "plane_offset_mm":d,"probe_spacing_mm":s,"plane_position_mm":plane,"reference_z_mm":0.,"signal_z_mm":height,
        "epsilon_effective_hint":(er+1.)/2.,"margin_mm":2.*step}),
    ))
}

pub(super) fn add_mesh_points(value: &Value, xp: &mut Vec<f64>, yp: &mut Vec<f64>) {
    let a = value["axis"].as_u64().unwrap() as usize;
    let p = value["plane_position_mm"][a].as_f64().unwrap();
    let s = value["probe_spacing_mm"].as_f64().unwrap();
    let t = value["plane_position_mm"][1 - a].as_f64().unwrap();
    let points = if a == 0 { xp } else { yp };
    points.extend([p - s, p, p + s]);
    // The transverse centre is already present as a port integration line.
    let _ = t;
}

fn node(axis: &[f64], value: f64) -> Result<usize> {
    axis.iter()
        .position(|x| (*x - value).abs() < 1e-11)
        .ok_or("Line-mode probe must lie on an authored Yee plane".into())
}

pub fn channels(native: &Value, mesh: &PhysicalMesh) -> Result<ProbeChannels> {
    let Some(plans) = native.get("line_mode_probes").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for p in plans {
        let a = p["axis"].as_u64().ok_or("Missing line axis")? as usize;
        if a > 1 {
            return Err("Line-mode axis must be 0 (x) or 1 (y)".into());
        }
        let t = 1 - a;
        let sign = p["sign"].as_f64().ok_or("Missing line direction")?;
        let center = p["plane_position_mm"][a].as_f64().ok_or("Missing line plane position")? * 1e-3;
        let transverse = p["plane_position_mm"][t].as_f64().ok_or("Missing line transverse position")? * 1e-3;
        let spacing = p["probe_spacing_mm"].as_f64().ok_or("Missing line probe spacing")? * 1e-3;
        let z0 = p["reference_z_mm"].as_f64().ok_or("Missing line reference z")? * 1e-3;
        let z1 = p["signal_z_mm"].as_f64().ok_or("Missing line signal z")? * 1e-3;
        let iz0 = node(&mesh.axes[2], z0)?;
        let iz1 = node(&mesh.axes[2], z1)?;
        let it = node(&mesh.axes[t], transverse)?;
        let ic = node(&mesh.axes[a], center)?;
        if ic == 0 || ic + 1 >= mesh.axes[a].len() || iz1 == 0 || iz1 + 1 >= mesh.axes[2].len() {
            return Err("Line-mode probes lack a surrounding Yee cell".into());
        }
        for offset in [-1., 0., 1.] {
            let ia = node(&mesh.axes[a], center + sign * offset * spacing)?;
            let mut row = Vec::new();
            for k in iz0.min(iz1)..iz0.max(iz1) {
                let mut g = [0i32; 3];
                g[a] = ia as i32;
                g[t] = it as i32;
                g[2] = k as i32;
                let index = mesh
                    .layout
                    .electric_index(2, g)
                    .ok_or("Line-mode voltage exceeds electric field")?;
                row.push((
                    true,
                    index,
                    -(z1 - z0).signum() * (mesh.axes[2][k + 1] - mesh.axes[2][k]) * mesh.ie[index],
                ));
            }
            out.push(row);
        }
        let half = p["width_mm"].as_f64().ok_or("Missing line width_mm")? * 0.5e-3;
        let lower = mesh.axes[t]
            .partition_point(|x| *x < transverse - half - 1e-12)
            .saturating_sub(1);
        let upper = mesh.axes[t]
            .partition_point(|x| *x <= transverse + half + 1e-12)
            .saturating_sub(1);
        if lower >= upper || upper + 1 >= mesh.axes[t].len() {
            return Err("Line-mode current loop lacks lateral clearance".into());
        }
        // H_t is at t nodes, z midpoints; H_z at t midpoints, z nodes.
        // Every voltage section gets two loops for low-frequency V/I extraction.
        // Counterclockwise as viewed in +axis yields positive axial current.
        for offset in [-1., 0., 1.] {
            let section = node(&mesh.axes[a], center + sign * offset * spacing)?;
            if section == 0 || section + 1 >= mesh.axes[a].len() {
                return Err("Line-mode current section lacks a surrounding Yee cell".into());
            }
            for axial_cell in [section - 1, section] {
                let mut row = Vec::new();
                let orientation = if a == 0 { sign } else { -sign };
                for (zcell, polarity) in [(iz1 - 1, 1.), (iz1, -1.)] {
                    for jt in lower + 1..=upper {
                        let mut g = [0i32; 3];
                        g[a] = axial_cell as i32;
                        g[t] = jt as i32;
                        g[2] = zcell as i32;
                        let idx = mesh
                            .layout
                            .magnetic_index(t, g)
                            .ok_or("Line-mode H loop exceeds magnetic field")?;
                        let length = (mesh.axes[t][jt + 1] - mesh.axes[t][jt - 1]) / 2.;
                        row.push((
                            false,
                            idx,
                            orientation * polarity * length * magnetic_scale(mesh, idx),
                        ));
                    }
                }
                for (jt, polarity) in [(lower, -1.), (upper, 1.)] {
                    let mut g = [0i32; 3];
                    g[a] = axial_cell as i32;
                    g[t] = jt as i32;
                    g[2] = iz1 as i32;
                    let idx = mesh
                        .layout
                        .magnetic_index(2, g)
                        .ok_or("Line-mode H loop exceeds magnetic field")?;
                    let length = (mesh.axes[2][iz1 + 1] - mesh.axes[2][iz1 - 1]) / 2.;
                    row.push((
                        false,
                        idx,
                        orientation * polarity * length * magnetic_scale(mesh, idx),
                    ));
                }
                out.push(row);
            }
        }
    }
    Ok(out)
}
fn magnetic_scale(mesh: &PhysicalMesh, index: usize) -> f64 {
    let b = mesh.control(index, true);
    mesh.sh[index] / ((b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]))
}

fn scalar_spectrum(
    rows: &[Vec<f64>],
    channel: usize,
    f: f64,
    dt: f64,
    time_offset: f64,
) -> Complex64 {
    let mut z = Complex64::default();
    for (i, row) in rows.iter().enumerate() {
        let phase = -2. * std::f64::consts::PI * f * (i as f64 + time_offset) * dt;
        z.re += row[channel] * phase.cos() * dt;
        z.im += row[channel] * phase.sin() * dt;
    }
    z
}

fn spectrum(
    e: &two_port::Excitation,
    channel: usize,
    f: usize,
    run: &two_port::TwoPortRun,
    fraction: f64,
) -> Result<Complex64> {
    if let Some(spectra) = &e.line_mode_spectra {
        if spectra.frequencies_hz != run.frequencies {
            return Err("Line-mode DFT frequency identity mismatch".into());
        }
        let values = if fraction == 1. {
            &spectra.full
        } else if fraction == 0.75 {
            &spectra.short
        } else {
            return Err("Line-mode device DFT supports full and three-quarter windows".into());
        };
        return values
            .get(f)
            .and_then(|row| row.get(channel))
            .copied()
            .ok_or("Incomplete line-mode device DFT".into());
    }
    let rows = e
        .line_mode_history
        .as_ref()
        .ok_or("Missing line-mode observation")?;
    let rows = &rows[..((rows.len() as f64 * fraction).floor() as usize)];
    if rows.iter().any(|row| channel >= row.len()) {
        return Err("Incomplete line-mode history".into());
    }
    Ok(scalar_spectrum(
        rows,
        channel,
        run.frequencies[f],
        run.dt,
        1.,
    ))
}
fn cscale(z: Complex64, s: f64) -> Complex64 {
    Complex64 {
        re: z.re * s,
        im: z.im * s,
    }
}
fn csub(a: Complex64, b: Complex64) -> Complex64 {
    Complex64 {
        re: a.re - b.re,
        im: a.im - b.im,
    }
}

/// Per-frequency modal scattering matrices, their incident conditions and the
/// mixed-basis record of one line-mode extraction.
pub type ModalExtraction = (Vec<Vec<Vec<Complex64>>>, Vec<f64>, Value);

/// Full or truncated-window extraction with identical mixed bases.
/// Reads the device DFT when present, otherwise the per-step history of the
/// CPU observer (any window fraction). Public so a compiled request run on an
/// explicit CPU device through `two_port::run` can be referred to its line
/// mode; the layout compiler still refuses line-mode requests on `cpu`.
pub fn extract(
    native: &Value,
    run: &two_port::TwoPortRun,
    fraction: f64,
) -> Result<ModalExtraction> {
    extract_inner(native,run,fraction).map_err(|error| {
        let mut used=0usize;
        let mut truncated=false;
        let records:Vec<_>=run.excitations.iter().map(|excitation| {
            let channels=native["line_mode_probes"].as_array().map_or(0,Vec::len)*9;
            let samples=excitation.line_mode_spectra.as_ref().map(|s|if fraction==1. {s.samples}else{s.short_samples})
                .unwrap_or_else(||(excitation.line_mode_history.as_ref().map_or(0,Vec::len) as f64*fraction).floor() as usize);
            let spectra:Vec<_>=run.frequencies.iter().enumerate().map(|(f,_)| {
                let values:Vec<_>=(0..channels).map(|channel| {
                    if used>=262144 {truncated=true;return Value::Null;}
                    used+=1;
                    match spectrum(excitation,channel,f,run,fraction) {
                        Ok(z)=>json!({"re":z.re,"im":z.im}), Err(_)=>Value::Null
                    }
                }).collect();json!(values)
            }).collect();
            json!({"port":excitation.port,"samples":samples,"electric_energy_j":excitation.electric_energy_j,"magnetic_energy_j":excitation.magnetic_energy_j,"peak_sampled_field_energy_j":excitation.peak_sampled_field_energy_j,"field_energy_tail_ratio":if excitation.peak_sampled_field_energy_j>0. {Some((excitation.electric_energy_j+excitation.magnetic_energy_j)/excitation.peak_sampled_field_energy_j)} else {None},"channels_per_mode":["Vminus","Vcenter","Vplus","Hminus_left","Hminus_right","Hcenter_left","Hcenter_right","Hplus_left","Hplus_right"],"dft":spectra})
        }).collect();
        let lumped=run.scattering.as_ref().map(|s|s.s.iter().map(|m|m.iter().map(|row|row.iter().map(|z|json!({"re":z.re,"im":z.im})).collect::<Vec<_>>()).collect::<Vec<_>>()).collect::<Vec<_>>());
        let decay=run.excitations.iter().filter(|e|e.peak_sampled_field_energy_j>0.).map(|e|(e.electric_energy_j+e.magnetic_energy_j)/e.peak_sampled_field_energy_j).fold(0.,f64::max);
        let diagnostic=json!({"schema":"metahz.line-mode-failure/1","status":"not_converged","extraction_error":error,"duration_retry_eligible":true,"convergence":{"passed":false,"time_window_max_complex_s_delta":null,"time_window_limit":0.01,"time_window_status":"not passed: mixed-basis window extraction unavailable","field_energy_tail_ratio":decay,"field_energy_tail_limit":1e-5},"plain_lumped_time_window_max_complex_s_delta":super::solve::window_delta(run).ok(),"fraction":fraction,"dt_s":run.dt,"cells_xyz":run.cells,"cells":run.cells.iter().product::<usize>(),"steps":run.steps,"frequencies_hz":run.frequencies,"line_mode_probes":native["line_mode_probes"],"raw_dft_clock":"all channels tagged E at (n+1)dt; H requires exact half-step correction","excitations":records,"plain_lumped_s":lumped,"plain_lumped_diagnostics":{"incident_condition":run.scattering.as_ref().map(|s|&s.incident_condition),"reciprocity_max_complex_s_delta":run.reciprocity_observed,"max_singular_value":run.passivity_max_singular_value,"source_valid":run.source_valid},"native_record":run.to_json(),"cuda_close_receipts":run.native_preparation.iter().filter_map(|p|p.get("cuda")).collect::<Vec<_>>(),"truncated":truncated});
        format!("{error}; modal_diagnostic_json={diagnostic}")
    })
}

fn extract_inner(
    native: &Value,
    run: &two_port::TwoPortRun,
    fraction: f64,
) -> Result<ModalExtraction> {
    let plans = native["line_mode_probes"]
        .as_array()
        .ok_or("Missing line-mode probes")?;
    let n = run.reference_ohms.len();
    let nf = run.frequencies.len();
    let mut aa = vec![vec![vec![Complex64::default(); n]; n]; nf];
    let mut bb = aa.clone();
    // Reconstruct unchanged real-reference waves for every ordinary port.
    for e in &run.excitations {
        let count = ((e.history.len() as f64) * fraction).floor() as usize;
        let (v, source) = two_port::spectra_n(
            &e.history[..count],
            e.driven,
            &run.frequencies,
            run.dt,
            run.reference_ohms[e.driven],
        );
        for f in 0..nf {
            for p in 0..n {
                let current = csub(
                    if p == e.driven {
                        source[f]
                    } else {
                        Complex64::default()
                    },
                    cscale(v[f][p], 1. / run.reference_ohms[p]),
                );
                aa[f][p][e.driven] = cscale(
                    Complex64 {
                        re: v[f][p].re + run.reference_ohms[p] * current.re,
                        im: v[f][p].im + run.reference_ohms[p] * current.im,
                    },
                    0.5 / run.reference_ohms[p].sqrt(),
                );
                bb[f][p][e.driven] = cscale(
                    csub(v[f][p], cscale(current, run.reference_ohms[p])),
                    0.5 / run.reference_ohms[p].sqrt(),
                );
            }
        }
    }
    let axes = &native["cases"][0]["scene"]["mesh"]["axes_m"];
    let mut bases = Vec::new();
    for (p, reference) in run.reference_ohms.iter().enumerate() {
        bases.push(json!({"kind":"lumped","port":format!("P{}",p+1),"reference_ohms":reference}));
    }
    for (mode_index, plan) in plans.iter().enumerate() {
        let port_str = plan["port"].as_str().ok_or("Missing line port")?;
        let port_num = port_str
            .strip_prefix('P')
            .ok_or("Invalid line port")?
            .parse::<usize>()
            .map_err(|_| "Invalid line port")?;
        let port = port_num.checked_sub(1).ok_or("Invalid line port")?;
        let spacing = plan["probe_spacing_mm"].as_f64().ok_or("Missing line probe spacing")? * 1e-3;
        let axis = plan["axis"].as_u64().ok_or("Missing line axis")? as usize;
        if axis > 1 {
            return Err("Line-mode axis must be 0 (x) or 1 (y)".into());
        }
        let name = ["x", "y"][axis];
        let lines: Vec<f64> = axes[name]
            .as_array()
            .ok_or("Missing mesh axis array")?
            .iter()
            .map(|v| v.as_f64().ok_or("Non-numeric mesh axis coordinate"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let center = plan["plane_position_mm"][axis].as_f64().ok_or("Missing line plane position")? * 1e-3;
        let sign = plan["sign"].as_f64().ok_or("Missing line direction")?;
        let mut offsets = Vec::new();
        for section in [-1., 0., 1.] {
            let i = node(&lines, center + sign * section * spacing)?;
            if i == 0 || i + 1 >= lines.len() {
                return Err("Line-mode probe section lies on mesh boundary".into());
            }
            offsets.push((
                (lines[i] - lines[i - 1]) / 2.,
                (lines[i + 1] - lines[i]) / 2.,
            ));
        }
        let loss_length = plan["loss_length_m"]
            .as_f64()
            .ok_or("Missing line-mode attenuation length")?;
        let eps_eff = plan["epsilon_effective_hint"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or("Missing or invalid epsilon_effective_hint")?;
        let mut hint = Complex64 {
            re: 0.,
            im: 2.
                * std::f64::consts::PI
                * run.frequencies[0]
                * eps_eff.sqrt()
                / 299792458.,
        };
        let mut gammas = Vec::new();
        let mut zcs = Vec::new();
        let mut gr = Vec::new();
        let mut zr = Vec::new();
        let mut voltage_conditions = Vec::new();
        let mut wave_conditions = Vec::new();
        let mut telegraph_residuals = Vec::new();
        let mut extraction_methods = Vec::new();
        for f in 0..nf {
            if f > 0 {
                hint = cscale(hint, run.frequencies[f] / run.frequencies[f - 1]);
            }
            let frequency = run.frequencies[f];
            let mut raw = Vec::new();
            for e in &run.excitations {
                let values: Vec<_> = (0..9)
                    .map(|k| spectrum(e, mode_index * 9 + k, f, run, fraction))
                    .collect::<Result<_>>()?;
                let mut h = Vec::new();
                for value in &values[3..] {
                    h.push(line_mode::align_time_sample(
                        *value,
                        frequency,
                        -run.dt / 2.,
                    )?);
                }
                raw.push(([values[0], values[1], values[2]], h));
            }
            let mut estimate = hint;
            let mut selected = None;
            for _ in 0..8 {
                let mut observations = Vec::new();
                for (voltages, h) in &raw {
                    let mut currents = [Complex64::default(); 3];
                    for k in 0..3 {
                        currents[k] = line_mode::centered_offset_current(
                            h[2 * k],
                            h[2 * k + 1],
                            estimate,
                            offsets[k].0,
                            offsets[k].1,
                        )?;
                    }
                    observations.push(line_mode::TelegraphObservation {
                        voltages: *voltages,
                        currents,
                    });
                }
                let mode = line_mode::extract_frequency_with_currents(
                    &observations,
                    spacing,
                    hint,
                    loss_length,
                )?;
                let delta =
                    (mode.gamma_per_m.re - estimate.re).hypot(mode.gamma_per_m.im - estimate.im);
                let scale = mode.gamma_per_m.re.hypot(mode.gamma_per_m.im).max(1.);
                estimate = mode.gamma_per_m;
                if delta <= 1e-10 * scale {
                    selected = Some(mode);
                    break;
                }
            }
            let mode = selected.ok_or(
                "Line-mode measured-gamma current centering did not converge in eight iterations",
            )?;
            hint = mode.gamma_per_m;
            for (j, e) in run.excitations.iter().enumerate() {
                aa[f][port][e.driven] = mode.incident[j];
                bb[f][port][e.driven] = mode.reflected[j];
            }
            gammas.push(json!({"re":mode.gamma_per_m.re,"im":mode.gamma_per_m.im}));
            zcs.push(json!({"re":mode.zc_ohm.re,"im":mode.zc_ohm.im}));
            gr.push(mode.gamma_residual);
            zr.push(mode.impedance_residual);
            voltage_conditions.push(if mode.voltage_condition.is_finite() {
                json!(mode.voltage_condition)
            } else {
                json!("Infinity")
            });
            wave_conditions.push(if mode.wave_condition.is_finite() {
                json!(mode.wave_condition)
            } else {
                json!("Infinity")
            });
            telegraph_residuals.push(mode.telegraph_residual);
            extraction_methods.push(mode.extraction_method);
        }
        bases[port] = json!({"kind":"line_mode","port":format!("P{}",port+1),"gamma_per_m":gammas,"zc_ohm":zcs,"plane_position_mm":plan["plane_position_mm"],"plane_offset_mm":plan["plane_offset_mm"],"probe_spacing_mm":plan["probe_spacing_mm"],"loss_length_m":loss_length,"gamma_residual":gr,"impedance_residual":zr,"voltage_condition":voltage_conditions,"wave_condition":wave_conditions,"telegraph_residual":telegraph_residuals,"extraction_method":extraction_methods,"time_sampling":"E at (n+1)dt, H at (n+1/2)dt; exact Fourier phase correction","space_sampling":"two neighboring H loops at each of three sections; measured-gamma interpolation to each E plane"});
    }
    let mut scattering = Vec::new();
    let mut conditions = Vec::new();
    for f in 0..nf {
        let (s, c) = line_mode::mixed_scattering(&aa[f], &bb[f], 1e8)?;
        scattering.push(s);
        conditions.push(c);
    }
    Ok((scattering, conditions, json!(bases)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_probe() -> Value {
        json!({
            "axis": 0,
            "sign": 1.0,
            "plane_position_mm": [1.0, 1.0, 1.0],
            "probe_spacing_mm": 0.5,
            "reference_z_mm": 0.0,
            "signal_z_mm": 1.0,
            "width_mm": 1.0
        })
    }

    fn assert_rejected_without_panic(case: &str, probe: Value) {
        let outcome = std::panic::catch_unwind(move || {
            let axis: Vec<f64> = (0..=4).map(|i| i as f64 * 0.5e-3).collect();
            let mesh = PhysicalMesh::compile(
                [axis.clone(), axis.clone(), axis],
                &[],
                &[],
                &[],
            )
            .expect("test mesh must compile");
            channels(&json!({"line_mode_probes": [probe]}), &mesh)
        });
        let result = outcome.unwrap_or_else(|_| {
            panic!("{case} panicked instead of returning a clean error")
        });
        assert!(result.is_err(), "{case} must return an error");
    }

    #[test]
    fn missing_required_probe_fields_return_errors_without_panicking() {
        for field in [
            "axis",
            "sign",
            "plane_position_mm",
            "probe_spacing_mm",
            "reference_z_mm",
            "signal_z_mm",
            "width_mm",
        ] {
            let mut probe = valid_probe();
            probe.as_object_mut().unwrap().remove(field);
            assert_rejected_without_panic(&format!("missing {field}"), probe);
        }
    }

    #[test]
    fn wrong_probe_field_types_return_errors_without_panicking() {
        for (field, wrong_type) in [
            ("axis", json!("x")),
            ("sign", json!("positive")),
            ("plane_position_mm", json!("center")),
            ("probe_spacing_mm", json!([])),
            ("reference_z_mm", json!({})),
            ("signal_z_mm", Value::Null),
            ("width_mm", json!(true)),
        ] {
            let mut probe = valid_probe();
            probe[field] = wrong_type;
            assert_rejected_without_panic(&format!("wrong type for {field}"), probe);
        }
    }

    #[test]
    fn out_of_range_probe_axis_returns_error_without_panicking() {
        let mut probe = valid_probe();
        probe["axis"] = json!(2);
        assert_rejected_without_panic("axis greater than one", probe);
    }

    /// CPU observer convention end to end on an analytic lossless line:
    /// E-type rows are sampled at (n+1)dt, H-type rows at (n+1/2)dt, both are
    /// tagged (n+1)dt by the history DFT, and the exact half-step Fourier
    /// phase puts the current on the voltage clock. No field solve is run.
    #[test]
    fn cpu_history_clock_convention_recovers_an_analytic_line_mode() {
        let (z0, velocity, spacing) = (62.5, 1.5e8, 1e-3);
        let (frequency, dt, steps) = (10e9, 0.4e-12, 4000usize);
        let (sigma, delay) = (40e-12, 6. * 40e-12);
        let pulse = |t: f64| {
            let u = (t - delay) / sigma;
            (-u * u).exp() * (std::f64::consts::TAU * frequency * (t - delay)).cos()
        };
        // Excitation k: forward pulse plus a delayed, scaled backward pulse.
        let cases = [(0.3, 17e-12), (-0.55, 5e-12)];
        let omega = std::f64::consts::TAU * frequency;
        let mut observations = Vec::new();
        for (reflection, lag) in cases {
            let voltage =
                |x: f64, t: f64| pulse(t - x / velocity) + reflection * pulse(t + x / velocity - lag);
            let current = |x: f64, t: f64| {
                (pulse(t - x / velocity) - reflection * pulse(t + x / velocity - lag)) / z0
            };
            let rows: Vec<Vec<f64>> = (0..steps)
                .map(|n| {
                    let (te, th) = ((n as f64 + 1.) * dt, (n as f64 + 0.5) * dt);
                    let mut row: Vec<f64> =
                        [-spacing, 0., spacing].iter().map(|x| voltage(*x, te)).collect();
                    row.extend([-spacing, 0., spacing].iter().map(|x| current(*x, th)));
                    row
                })
                .collect();
            let voltages = [0, 1, 2].map(|k| scalar_spectrum(&rows, k, frequency, dt, 1.));
            let currents = [3, 4, 5].map(|k| {
                line_mode::align_time_sample(
                    scalar_spectrum(&rows, k, frequency, dt, 1.),
                    frequency,
                    -dt / 2.,
                )
                .unwrap()
            });
            observations.push(line_mode::TelegraphObservation { voltages, currents });
        }
        let hint = Complex64 { re: 0., im: 0.9 * omega / velocity };
        let mode =
            line_mode::extract_frequency_with_currents(&observations, spacing, hint, 0.01).unwrap();
        assert_eq!(mode.extraction_method, "three_voltage");
        assert!((mode.gamma_per_m.im - omega / velocity).abs() <= 1e-6 * omega / velocity);
        assert!(mode.gamma_per_m.re.abs() <= 1e-6 * omega / velocity);
        assert!((mode.zc_ohm.re - z0).abs() <= 1e-6 * z0, "zc={:?}", mode.zc_ohm);
        assert!(mode.zc_ohm.im.abs() <= 1e-6 * z0, "zc={:?}", mode.zc_ohm);
        assert!(mode.gamma_residual <= 1e-8 && mode.impedance_residual <= 1e-6);
        for (k, (reflection, lag)) in cases.into_iter().enumerate() {
            // reflected/incident = r exp(-i omega lag) at the centre plane.
            let (a, b) = (mode.incident[k], mode.reflected[k]);
            let scale = a.re * a.re + a.im * a.im;
            let ratio = Complex64 {
                re: (b.re * a.re + b.im * a.im) / scale,
                im: (b.im * a.re - b.re * a.im) / scale,
            };
            let expected = Complex64 {
                re: reflection * (omega * lag).cos(),
                im: -reflection * (omega * lag).sin(),
            };
            assert!(
                (ratio.re - expected.re).hypot(ratio.im - expected.im) <= 1e-6,
                "ratio={ratio:?}, expected={expected:?}"
            );
        }
        // Without the half-step correction the impedance acquires the phase
        // exp(-i omega dt/2); the convention is therefore observable here.
        let uncorrected: Vec<_> = observations
            .iter()
            .map(|o| line_mode::TelegraphObservation {
                voltages: o.voltages,
                currents: o
                    .currents
                    .map(|z| line_mode::align_time_sample(z, frequency, dt / 2.).unwrap()),
            })
            .collect();
        let wrong =
            line_mode::extract_frequency_with_currents(&uncorrected, spacing, hint, 0.01).unwrap();
        assert!((wrong.zc_ohm.im / wrong.zc_ohm.re - (omega * dt / 2.).tan()).abs() <= 1e-6);
    }

    #[test]
    fn empty_probe_object_returns_error_without_panicking() {
        assert_rejected_without_panic("empty probe object", json!({}));
    }
}
