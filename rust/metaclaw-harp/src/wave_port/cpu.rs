//! Single-thread arithmetic oracle for the broadband CUDA stage order.
use super::broadband::{BroadbandSource, RecordPlan, Result};
use crate::{
    float64::{Coefficients, update_e_cell, update_h_cell},
    physical::PhysicalMesh,
};

pub struct CpuFields {
    pub electric: Vec<f64>,
    pub magnetic: Vec<f64>,
    pub record: Vec<f64>,
}

pub fn conduction(mesh: &PhysicalMesh, dt: f64) -> (Vec<f64>, Vec<f64>) {
    mesh.loss
        .iter()
        .map(|r| {
            let x = 0.5 * dt * r;
            ((1. - x) / (1. + x), dt / (1. + x))
        })
        .unzip()
}

pub fn run(
    mesh: &PhysicalMesh,
    dt: f64,
    profiles: &[f64],
    source: &BroadbandSource,
    record: &RecordPlan,
) -> Result<CpuFields> {
    run_observed(mesh, dt, profiles, source, record, |_, _, _| {})
}

pub fn run_observed(
    mesh: &PhysicalMesh,
    dt: f64,
    profiles: &[f64],
    source: &BroadbandSource,
    record: &RecordPlan,
    mut visit: impl FnMut(usize, &[f64], &[f64]),
) -> Result<CpuFields> {
    let ne = mesh.layout.count(true);
    let nh = mesh.layout.count(false);
    let steps = source.aux.vinc.len();
    if dt.to_bits() != source.aux.dt.to_bits()
        || steps == 0
        || source.aux.iinc.len() != steps
        || source
            .e
            .iter()
            .any(|(i, v)| *i >= ne as u64 || !v.is_finite())
        || source
            .h
            .iter()
            .any(|(i, v)| *i >= nh as u64 || !v.is_finite())
    {
        return Err("Broadband CPU source is inconsistent with the native clock or fields.".into());
    }
    record.validate(ne, nh)?;
    let (ca, cb) = conduction(mesh, dt);
    let c = Coefficients {
        widths: &mesh.widths,
        sh: &mesh.sh,
        ie: &mesh.ie,
        ca: &ca,
        cb: &cb,
        profiles,
        pec: &mesh.pec,
    };
    c.validate(&mesh.layout)
        .map_err(|e| format!("Broadband CPU native coefficient error {e:?}."))?;
    let mut e = vec![0.; ne];
    let mut he = vec![[0.; 2]; ne];
    let mut h = vec![0.; nh];
    let mut hh = vec![[0.; 2]; nh];
    let mut records = vec![0.; record.record_words(steps)?];
    let row_width = 2 * record.channels.len();
    for s in 0..steps {
        for j in 0..nh {
            let a = update_h_cell(j, &mesh.layout, dt, &c, &e, h[j], hh[j]);
            h[j] = a.value;
            hh[j] = a.history;
        }
        for &(i, w) in &source.h {
            h[i as usize] += w * source.aux.vinc[s];
        }
        for j in 0..ne {
            let a = update_e_cell(j, &mesh.layout, &c, &h, e[j], he[j]);
            e[j] = a.value;
            he[j] = a.history;
        }
        for &(i, w) in &source.e {
            e[i as usize] += w * source.aux.iinc[s];
        }
        record.record(&e, &h, &mut records[s * row_width..(s + 1) * row_width]);
        visit(s, &e, &h);
    }
    Ok(CpuFields {
        electric: e,
        magnetic: h,
        record: records,
    })
}

/// Small mode fixture shared by the arithmetic oracle and the device example.
pub fn arithmetic_fixture(
    family: super::full_wave::ModeFamily,
    direction: i8,
) -> Result<(PhysicalMesh, Vec<f64>, BroadbandSource, RecordPlan)> {
    use super::{
        aux_line::AuxLine,
        broadband::{self, ChannelKind},
        full_wave::{ModeFamily, solve_rectangular},
        native, post, quasi_tem,
    };
    use crate::physical::{CpmlSettings, EPS0, MU0, cpml_profiles};
    let tem = family == ModeFamily::Tem;
    let axes = [if tem { 9 } else { 8 }, if tem { 9 } else { 4 }, 96]
        .map(|n| (0..=n).map(|i| i as f64 * 0.001).collect());
    let mut mesh =
        PhysicalMesh::compile(axes, &[], &[], &[]).map_err(|e| format!("Fixture grid: {e:?}"))?;
    let dt = 0.95 * mesh.cfl_limit();
    let k = if direction > 0 { 21 } else { 75 };
    let layers = [[0, 0], [0, 0], [12, 12]];
    let profiles = cpml_profiles(
        &mesh,
        dt,
        layers,
        CpmlSettings {
            reflection: 1e-12,
            kappa: 1.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .map_err(|e| format!("Fixture CPML: {e:?}"))?;
    let (lo, hi) = match family {
        ModeFamily::Te => (62e9, 82e9),
        ModeFamily::Tm => (81e9, 101e9),
        ModeFamily::Tem => (12e9, 90e9),
    };
    let f = (lo + hi) / 2.;
    let mut mode = if tem {
        for z in 0..96 {
            let id = mesh.layout.electric_index(2, [4, 4, z]).unwrap();
            mesh.pec[id] = 1;
        }
        let section =
            quasi_tem::from_native(&mesh, 2, k, [[0, 9], [0, 9]], &[[0, 0], [4, 4]], true)?;
        let stat = quasi_tem::solve(&section)?;
        quasi_tem::to_wave_mode(&mesh, &section, &stat.modes[0], f, dt, 0.001)?
    } else {
        solve_rectangular(
            &native::sample_rectangular(&mesh, 2, k, dt)?,
            family,
            1,
            usize::from(family == ModeFamily::Tm),
            f,
        )?
    };
    broadband::real_mode(&mut mode)?;
    let kc2 = mode.cutoff_eigenvalue_per_m2;
    let fc = (dt * (kc2 / (EPS0 * MU0)).sqrt() / 2.).asin() / (std::f64::consts::PI * dt);
    let aux = AuxLine::build(family, EPS0, MU0, kc2, 0.001, dt, lo, hi, fc, 400)?;
    let src = broadband::compile(&mesh, layers, 2, k, direction, &mode, aux, 0, 0)?;
    let mut record = RecordPlan::default();
    post::append_modal_plane(
        &mut record,
        &mesh,
        2,
        k,
        direction,
        0,
        ChannelKind::Mode,
        &[vec![mode]],
    )?;
    Ok((mesh, profiles, src, record))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wave_port::full_wave::ModeFamily;

    #[test]
    #[ignore = "12800-cell CPU arithmetic reference; run explicitly in release"]
    fn end_to_end() {
        use crate::wave_port::{
            broadband::ChannelKind,
            full_wave::WaveComplex as C,
            post,
            scene::{WaveScenePlan, tests::guide},
        };
        use serde_json::json;
        let (mut s, settings) = guide();
        let dx = 0.02286 / 16.;
        s["materials"] = json!([{"id":"slab","epsilon_r":2.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.}}]);
        s["dielectrics"] = json!([{"id":"slab","material_id":"slab","bounds_m":[0.,16.*dx,0.,8.*dx,48.*dx,52.*dx]}]);
        let plan = WaveScenePlan::from_request(&s, None, &settings).unwrap();
        let mut columns = vec![vec![vec![]; 2]; plan.frequencies_hz.len()];
        for (x, src) in plan.sources.iter().enumerate() {
            let cpu = run(&plan.mesh, plan.dt_s, &plan.profiles, src, &plan.record).unwrap();
            let values =
                post::transform(&plan.record, &cpu.record, &plan.frequencies_hz, plan.dt_s)
                    .unwrap();
            for (j, channel) in plan
                .record
                .channels
                .iter()
                .enumerate()
                .filter(|(_, c)| c.kind == ChannelKind::Mode)
            {
                for (f, fits) in columns.iter_mut().enumerate() {
                    let mode = &plan.modes[channel.port][f][channel.mode];
                    fits[x].push(
                        post::split(values[j * plan.frequencies_hz.len() + f])
                            .shifted(
                                C::new(0., 1.) * mode.beta_per_m,
                                plan.ports[channel.port].deembed_m,
                            )
                            .unwrap(),
                    );
                }
            }
        }
        let mut max_error: f64 = 0.;
        for (j, &f) in plan.frequencies_hz.iter().enumerate() {
            let modal = post::solve_scattering(&columns[j]).unwrap();
            let omega = 2. * (std::f64::consts::PI * f * plan.dt_s).sin() / plan.dt_s;
            let kc2 = (2. / dx * (std::f64::consts::PI / 32.).sin()).powi(2);
            let k2 = omega.powi(2) * crate::physical::EPS0 * crate::physical::MU0;
            let wave = C::from_polar(1., -2. * (dx / 2. * (k2 - kc2).sqrt()).asin());
            let forward = |mut here: C, mut previous: C| {
                for k in 0..=4 {
                    let er = if k == 0 || k == 4 { 1.6 } else { 2.2 };
                    let next = (2. - dx * dx * (er * k2 - kc2)) * here - previous;
                    previous = here;
                    here = next;
                }
                (here, previous)
            };
            let a = forward(C::new(1., 0.), C::new(1., 0.) / wave);
            let b = forward(C::new(1., 0.), wave);
            let r = (wave * a.1 - a.0) / (b.0 - wave * b.1);
            let t = a.1 + r * b.1;
            max_error = max_error
                .max((modal[(0, 0)] - r).norm())
                .max((modal[(1, 0)] - t).norm());
        }
        println!("CPU discrete slab maximum absolute S error {max_error:.17e}");
        assert!(max_error <= 1e-6, "{max_error:.17e}");
    }

    #[test]
    fn tfsf_matches_auxiliary_line_in_both_directions() {
        for (family, direction) in [
            (ModeFamily::Te, 1),
            (ModeFamily::Te, -1),
            (ModeFamily::Tm, 1),
            (ModeFamily::Tm, -1),
            (ModeFamily::Tem, 1),
        ] {
            let (mesh, profiles, mut source, plan) = arithmetic_fixture(family, direction).unwrap();
            const STEPS: usize = 400;
            const DELAY: usize = 304;
            const PROBES: usize = 21;
            let mut reference = source.aux.clone();
            reference.vinc.clear();
            reference.iinc.clear();
            let mut expected = vec![[0.; PROBES]; STEPS];
            reference.propagate(STEPS, PROBES, &mut |n, v, origin| {
                if n + DELAY < STEPS {
                    expected[n + DELAY].copy_from_slice(&v[origin..origin + PROBES]);
                }
            });
            // The latest of the 21 probes is 44 cells from the opposite
            // absorber. Delaying the pulse leaves 96 steps. No reflection from
            // that absorber can have returned within the recorded trajectory.
            for waveform in [&mut source.aux.vinc, &mut source.aux.iinc] {
                waveform.copy_within(..STEPS - DELAY, DELAY);
                waveform[..DELAY].fill(0.);
            }
            let source_plane = plan.channels[0]
                .plane
                .checked_add_signed(-direction as isize)
                .unwrap();
            let probes: Vec<Vec<(usize, f64)>> = (0..PROBES)
                .map(|j| {
                    let p = source_plane
                        .checked_add_signed(direction as isize * j as isize)
                        .unwrap();
                    plan.e_indices
                        .iter()
                        .zip(&plan.e_weights)
                        .map(|(&id, &weight)| {
                            let (c, q) = mesh.layout.decode(id as usize, true);
                            let mut g =
                                core::array::from_fn(|a| (q[a] + usize::from(a != c)) as i32);
                            g[2] = p as i32;
                            let j = mesh.layout.electric_index(c, g).unwrap();
                            (j, weight * (mesh.mass[id as usize] / mesh.mass[j]).sqrt())
                        })
                        .collect()
                })
                .collect();
            let outboard = |electric: bool| {
                (0..mesh.layout.count(electric))
                    .filter(|&id| {
                        let (c, q) = mesh.layout.decode(id, electric);
                        let p = if electric {
                            2 * q[2] + if c == 2 { 1 } else { 2 }
                        } else {
                            2 * q[2] + usize::from(c != 2)
                        };
                        (24..=168).contains(&p)
                            && (p as isize - 2 * source_plane as isize) * (direction as isize) < 0
                    })
                    .collect::<Vec<_>>()
            };
            let (e_scattered, h_scattered) = (outboard(true), outboard(false));
            let mut leakage = [0f64; 2];
            let mut peak = [0f64; 2];
            let mut error: f64 = 0.;
            run_observed(
                &mesh,
                source.aux.dt,
                &profiles,
                &source,
                &plan,
                |step, e, h| {
                    for (row, &target) in probes.iter().zip(&expected[step]) {
                        let projection: f64 = row.iter().map(|&(id, w)| w * e[id]).sum();
                        error = error.max((projection - target).abs());
                    }
                    for (j, (field, scattered)) in [(e, &e_scattered), (h, &h_scattered)]
                        .into_iter()
                        .enumerate()
                    {
                        peak[j] = field.iter().map(|v| v.abs()).fold(peak[j], f64::max);
                        leakage[j] = scattered
                            .iter()
                            .map(|&i| field[i].abs())
                            .fold(leakage[j], f64::max);
                    }
                },
            )
            .unwrap();
            let scale = expected
                .iter()
                .flatten()
                .map(|x| x.abs())
                .fold(0., f64::max);
            let leak = (leakage[0] / peak[0]).max(leakage[1] / peak[1]);
            println!(
                "U5 {family:?} normal {direction}: projection error {:.17e}, outboard field ratio {leak:.17e}",
                error / scale
            );
            assert!(
                scale > 0. && error / scale < 1e-12,
                "{family:?} {direction}: {}",
                error / scale
            );
            assert!(leak < 1e-13, "{family:?} {direction}: {leak}");
        }
    }
}
