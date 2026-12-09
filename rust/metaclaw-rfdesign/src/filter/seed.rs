//! Seed design of `branched_studio`: `_invert_modal`, `_sections_from_inverters`, `_seed_rows`,
//! `_fit_cross_lines`. Complete seed ranking and fitness live in `search`.
use super::context::{decode, guided_wavelength_mm, tap_limit, Ctx, Row, SECTION_LENGTH_SCALE, TAP_SEGMENT_MIN_MM};
use super::layout::best_placement;
use super::network::{coupled_microstrip_modal, microstrip_static, microstrip_width_for_impedance, open_end_extension_m, C0};
use super::pyfmt::round;
use super::spec::{R, GAP_MAX_MM, GAP_MIN_MM, WIDTH_MAX_MM, WIDTH_MIN_MM};
use super::synthesis::{chebyshev_g, generalized_chebyshev, transversal_matrix};
use std::f64::consts::PI;

/// `branched_studio.SEED_BANDWIDTH_SCALES`.
pub(crate) const SEED_BANDWIDTH_SCALES: [f64; 3] = [1.15, 1.35, 1.55];

/// `np.clip` (NaN passes through).
pub(crate) fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() {
        x
    } else {
        x.max(lo).min(hi)
    }
}

/// Damped Newton inversion of (Ze, Zo) -> (width, gap) in log coordinates within bounds.
fn invert_modal(ctx: &Ctx, ze: f64, zo: f64) -> (f64, f64) {
    let sub = &ctx.sub;
    let mut lw = ctx.w_ref.max(WIDTH_MIN_MM).ln();
    let mut lg = 0.5f64.ln();
    let lo = [WIDTH_MIN_MM.ln(), GAP_MIN_MM.ln()];
    let hi = [WIDTH_MAX_MM.ln(), GAP_MAX_MM.min(10.0 * sub.h_mm).ln()];
    let fun = |a: f64, b: f64| {
        let m = coupled_microstrip_modal(a.exp() * 1e-3, b.exp() * 1e-3, sub.h_m(), sub.er);
        ((m.ze / ze).ln(), (m.zo / zo).ln())
    };
    for _ in 0..40 {
        let (r1, r2) = fun(lw, lg);
        let h = 1e-5;
        let (a1, a2) = fun(lw + h, lg);
        let (b1, b2) = fun(lw, lg + h);
        let (j11, j21) = ((a1 - r1) / h, (a2 - r2) / h);
        let (j12, j22) = ((b1 - r1) / h, (b2 - r2) / h);
        let mut det = j11 * j22 - j12 * j21;
        if det.abs() < 1e-12 {
            det = 1e-12;
        }
        let dw = -(j22 * r1 - j12 * r2) / det;
        let dg = -(-j21 * r1 + j11 * r2) / det;
        let step = 1f64.max(npmax(dw.abs(), dg.abs()) / 0.5);
        lw = clip(lw + dw / step, lo[0], hi[0]);
        lg = clip(lg + dg / step, lo[1], hi[1]);
    }
    (lw.exp(), lg.exp())
}

fn npmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// `_sections_from_inverters`: J-inverters -> even/odd impedances -> width, gap and quarter-wave length.
pub(crate) fn sections_from_inverters(ctx: &Ctx, jz: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (lmin, lmax) = (SECTION_LENGTH_SCALE.0 * ctx.lam_q, SECTION_LENGTH_SCALE.1 * ctx.lam_q);
    let (mut w, mut g, mut l) = (Vec::new(), Vec::new(), Vec::new());
    for &j in jz {
        let ze = ctx.z0 * (1.0 + j + j * j);
        let zo = ctx.z0 * (1.0 - j + j * j);
        let (wi, gi) = invert_modal(ctx, ze, zo);
        let m = coupled_microstrip_modal(wi * 1e-3, gi * 1e-3, ctx.sub.h_m(), ctx.sub.er);
        let ee = (m.eps_even + m.eps_odd) / 2.0;
        let length = C0 / (4.0 * ctx.f_center * ee.sqrt()) * 1e3
            - open_end_extension_m(wi * 1e-3, ctx.sub.h_m(), ctx.sub.er) * 1e3 / 2.0;
        w.push(wi);
        g.push(gi);
        l.push(clip(length, lmin, lmax));
    }
    (w, g, l)
}

fn widest_passband(ctx: &Ctx) -> (f64, f64) {
    let mut best = (0.0, 0.0);
    let mut width = f64::NEG_INFINITY;
    for b in ctx.spec["mask"]["passbands"].as_array().into_iter().flatten() {
        let (s, e) = (b["start_hz"].as_f64().unwrap_or(0.0), b["stop_hz"].as_f64().unwrap_or(0.0));
        if e - s > width {
            width = e - s;
            best = (s, e);
        }
    }
    best
}

fn passband_fbw(ctx: &Ctx) -> f64 {
    let (s, e) = widest_passband(ctx);
    (e - s) / ctx.f_center
}

fn nearest_stop_omega(ctx: &Ctx, bw_scale: f64) -> f64 {
    let fbw = passband_fbw(ctx) * bw_scale;
    let mut omegas = Vec::new();
    for band in ctx.spec["mask"]["stopbands"].as_array().into_iter().flatten() {
        for key in ["start_hz", "stop_hz"] {
            let edge = band[key].as_f64().unwrap_or(0.0);
            let omega = ((edge / ctx.f_center - ctx.f_center / edge) / fbw).abs();
            if omega > 1.02 {
                omegas.push(omega);
            }
        }
    }
    if omegas.is_empty() {
        1.6
    } else {
        omegas.into_iter().fold(f64::INFINITY, f64::min)
    }
}

fn set(ctx: &Ctx, x: &mut [f64], name: &str, value: f64) {
    x[ctx.index[name]] = value;
}

fn get(ctx: &Ctx, x: &[f64], name: &str) -> f64 {
    x[ctx.index[name]]
}

/// One prototype seed: per path (k, qe), then the per-path signs.
type PrototypeSeed = (Vec<(f64, f64)>, Vec<f64>);

/// `_seed_rows`: deterministic physical seed rows from coupling-matrix design equations and their
/// bandwidth-scale group labels.
pub(crate) fn seed_rows(ctx: &Ctx) -> R<(Vec<Vec<f64>>, Vec<usize>)> {
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut groups: Vec<usize> = Vec::new();
    let fbw0 = passband_fbw(ctx);
    let (lmin, lmax) = (SECTION_LENGTH_SCALE.0 * ctx.lam_q, SECTION_LENGTH_SCALE.1 * ctx.lam_q);
    let clip_rows = |rows: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
        rows.into_iter()
            .map(|x| x.iter().zip(&ctx.params).map(|(&v, p)| clip(v, p.lower, p.upper)).collect())
            .collect()
    };
    if ctx.cascade {
        let n = ctx.n[0];
        let mut values = Vec::new();
        for rl in [10.0, 15.0, 20.0, 25.0] {
            let ripple = -10.0 * (1.0 - 10f64.powf(-rl / 10.0)).log10();
            let g = chebyshev_g(n, ripple)?;
            for (scale_index, scale) in [1.0, 1.15, 1.3, 1.45].into_iter().enumerate() {
                let fbw = fbw0 * scale;
                groups.push(scale_index);
                values.push((PI * fbw / (2.0 * g[0] * g[1])).sqrt());
                for i in 1..n {
                    values.push(PI * fbw / (2.0 * (g[i] * g[i + 1]).sqrt()));
                }
                values.push((PI * fbw / (2.0 * g[n] * g[n + 1])).sqrt());
            }
        }
        let (w, gap, length) = sections_from_inverters(ctx, &values);
        for start in (0..values.len()).step_by(n + 1) {
            let mut x = vec![0.0; ctx.params.len()];
            for k in 0..=n {
                set(ctx, &mut x, &format!("section{k}.width_mm"), w[start + k]);
                set(ctx, &mut x, &format!("section{k}.gap_mm"), gap[start + k]);
                set(ctx, &mut x, &format!("section{k}.length_mm"), length[start + k]);
            }
            for &((p, r), _) in &ctx.taps {
                set(ctx, &mut x, &format!("path{p}.resonator{r}.tap_segment_mm"), 2.0);
                set(ctx, &mut x, &format!("path{p}.resonator{r}.tap_fraction"), 0.0);
                for kk in [r, r + 1] {
                    let name = format!("section{kk}.length_mm");
                    let old = get(ctx, &x, &name);
                    set(ctx, &mut x, &name, (old - 1.0).max(lmin));
                }
            }
            for c in 0..ctx.cross.len() {
                set(ctx, &mut x, &format!("cross{c}.line_width_mm"), 0.3);
                set(ctx, &mut x, &format!("cross{c}.line_length_mm"), ctx.lam_g);
            }
            rows.push(x);
        }
        let mut rows = clip_rows(rows);
        fit_cross_lines(ctx, &mut rows);
        return Ok((rows, groups));
    }
    let (p_count, nres) = (ctx.paths, &ctx.n);
    let mut prototypes: Vec<(f64, Vec<f64>, f64)> = Vec::new();
    if nres.iter().all(|&n| n == 2) && (p_count == 2 || p_count == 3) {
        for scale in SEED_BANDWIDTH_SCALES {
            let edge = nearest_stop_omega(ctx, scale);
            let mut z_candidates: Vec<f64> = [1.2, 1.35, 1.5, 1.05 * edge].iter().map(|&z| round(z, 3)).collect();
            z_candidates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            z_candidates.dedup();
            for rl in [15.0, 20.0] {
                for &z1 in &z_candidates {
                    if p_count == 3 {
                        for z2 in [1.5, 1.8, 2.3, 1.3 * edge] {
                            if z2 > z1 + 0.05 {
                                prototypes.push((rl, vec![z1, -z1, z2, -z2], scale));
                            }
                        }
                    } else {
                        prototypes.push((rl, vec![z1, -z1], scale));
                    }
                }
            }
        }
    }
    // Per prototype: per path (k, qe) and sign.
    let mut per_path: Vec<PrototypeSeed> = Vec::new();
    let mut proto_groups: Vec<usize> = Vec::new();
    for (rl, zeros, scale) in &prototypes {
        let m = match generalized_chebyshev(2 * p_count, *rl, zeros).and_then(|s| transversal_matrix(&s)) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let size = m.len();
        let lam: Vec<f64> = (1..size - 1).map(|i| -m[i][i]).collect();
        let r21: Vec<f64> = (1..size - 1).map(|i| m[0][i] * m[i][size - 1]).collect();
        let mut order: Vec<usize> = (0..lam.len()).collect();
        order.sort_by(|&a, &b| (-lam[a]).partial_cmp(&(-lam[b])).unwrap_or(std::cmp::Ordering::Equal));
        let fbw = fbw0 * scale;
        let mut paths = Vec::new();
        let mut signs = Vec::new();
        for &k in order.iter().take(p_count) {
            let rho = r21[k].abs();
            paths.push((fbw * lam[k].abs(), 1.0 / (fbw * 2.0 * rho)));
            signs.push(if r21[k] > 0.0 { 1.0 } else if r21[k] < 0.0 { -1.0 } else { 0.0 });
        }
        per_path.push((paths, signs));
        proto_groups.push(SEED_BANDWIDTH_SCALES.iter().position(|s| s == scale).unwrap_or(0));
    }
    if per_path.is_empty() {
        for (scale_index, scale) in [1.0, 1.3].into_iter().enumerate() {
            proto_groups.push(scale_index);
            let mut paths = Vec::new();
            let mut signs = Vec::new();
            for (p, &order) in nres[..p_count].iter().enumerate() {
                let g = chebyshev_g(order, 0.5)?;
                let k = if order > 1 { fbw0 * scale / (g[1] * g[2]).sqrt() } else { 0.0 };
                paths.push((k, g[0] * g[1] / (fbw0 * scale) * p_count as f64));
                signs.push(if p % 2 == 0 { 1.0 } else { -1.0 });
            }
            per_path.push((paths, signs));
        }
    }
    let branch: Vec<(f64, f64, f64)> = if ctx.dmode == "free" {
        let z_equal = ctx.z0 * (p_count as f64).sqrt();
        let w_equal = clip(microstrip_width_for_impedance(z_equal, ctx.sub.h_m(), ctx.sub.er)? * 1e3, WIDTH_MIN_MM, WIDTH_MAX_MM);
        let len = clip(guided_wavelength_mm(&ctx.sub, w_equal, ctx.f_center) / 4.0, lmin, lmax);
        vec![(w_equal, len, z_equal); p_count]
    } else {
        let fw = ctx.fixed_branch_w.clone().unwrap_or_default();
        let fl = ctx.fixed_branch_len.clone().unwrap_or_default();
        (0..p_count).map(|p| (fw[p], fl[p], microstrip_static(fw[p] * 1e-3, ctx.sub.h_m(), ctx.sub.er).0)).collect()
    };
    let mut inverter_values: Vec<f64> = Vec::new();
    let mut layout: Vec<Vec<(usize, usize)>> = Vec::new();
    for (paths, _) in &per_path {
        let mut spans = Vec::new();
        for p in 0..p_count {
            let n = nres[p];
            let (k12, qe) = paths[p];
            let j_ext = ((PI / 2.0) * (branch[p].2 / ctx.z0).powi(2) / qe).sqrt();
            let inner: Vec<f64> = if n == 2 {
                vec![(PI / 2.0) * k12]
            } else {
                let gp = chebyshev_g(n, 0.5)?;
                (1..n).map(|i| PI * fbw0 / (2.0 * (gp[i] * gp[i + 1]).sqrt())).collect()
            };
            let start = inverter_values.len();
            inverter_values.push(j_ext);
            inverter_values.extend(inner);
            inverter_values.push(j_ext);
            spans.push((start, n + 1));
        }
        layout.push(spans);
    }
    let (w_all, g_all, l_all) = sections_from_inverters(ctx, &inverter_values);
    for ((_, signs), spans) in per_path.iter().zip(&layout) {
        let mut x = vec![0.0; ctx.params.len()];
        for p in 0..p_count {
            if ctx.dmode == "free" {
                set(ctx, &mut x, &format!("path{p}.branch_width_mm"), branch[p].0);
                set(ctx, &mut x, &format!("path{p}.branch_length_mm"), branch[p].1);
            }
            if ctx.pmode == "free" {
                set(ctx, &mut x, &format!("path{p}.phase_deg"), if signs[p] < 0.0 { 180.0 } else { 0.0 });
            }
            let (start, count) = spans[p];
            for k in 0..count {
                set(ctx, &mut x, &format!("path{p}.section{k}.width_mm"), w_all[start + k]);
                set(ctx, &mut x, &format!("path{p}.section{k}.gap_mm"), g_all[start + k]);
                set(ctx, &mut x, &format!("path{p}.section{k}.length_mm"), l_all[start + k]);
            }
            for r in 0..nres[p] {
                if ctx.tap_of(p, r).is_some() {
                    set(ctx, &mut x, &format!("path{p}.resonator{r}.tap_segment_mm"), TAP_SEGMENT_MIN_MM);
                    set(ctx, &mut x, &format!("path{p}.resonator{r}.tap_fraction"), 0.0);
                    for kk in [r, r + 1] {
                        let name = format!("path{p}.section{kk}.length_mm");
                        let v = (get(ctx, &x, &name) - TAP_SEGMENT_MIN_MM / 2.0).max(lmin);
                        set(ctx, &mut x, &name, v);
                    }
                }
            }
        }
        for c in 0..ctx.cross.len() {
            set(ctx, &mut x, &format!("cross{c}.line_width_mm"), 0.3);
            set(ctx, &mut x, &format!("cross{c}.line_length_mm"), 5.0);
        }
        rows.push(x);
    }
    if ctx.spec.get("seed").is_some_and(|s| !s.is_null()) {
        return Err("Prototype seed rows require an unhinted context; use the complete search seed owner for Hydra hints".into());
    }
    let mut xs = clip_rows(rows);
    fit_cross_lines(ctx, &mut xs);
    Ok((xs, proto_groups))
}

/// `_fit_cross_lines`: each cross line an odd multiple of a quarter wave no shorter than its route.
pub(crate) fn fit_cross_lines(ctx: &Ctx, xs: &mut [Vec<f64>]) {
    if ctx.cross.is_empty() {
        return;
    }
    let quarter = guided_wavelength_mm(&ctx.sub, 0.3, ctx.f_center) / 4.0;
    for x in xs.iter_mut() {
        let row = decode(ctx, x);
        if ctx.cascade {
            let st = super::layout::staircase(&row, 0, 1.0, ctx.w_ref, ctx.w_ref);
            let (_, routes) = super::layout::cascade_cross_routes(ctx, &row, &st);
            for (c, route) in routes.iter().enumerate() {
                let length: f64 = route.windows(2).map(|p| (p[1].0 - p[0].0).abs() + (p[1].1 - p[0].1).abs()).sum();
                let odd = (npmax(length / quarter - 1.0, 0.0) / 2.0).ceil() * 2.0 + 1.0;
                set(ctx, x, &format!("cross{c}.line_length_mm"), clip(odd * quarter + 0.8, 5.0, 2.0 * ctx.lam_g));
            }
            continue;
        }
        let (_, placement) = best_placement(ctx, &row);
        let Some(placement) = placement else { continue };
        for c in 0..ctx.cross.len() {
            let route = placement.routes[c].route_min;
            let odd = (npmax(route / quarter - 1.0, 0.0) / 2.0).ceil() * 2.0 + 1.0;
            let value = clip(odd * quarter + 2.0 * (0.3 + GAP_MIN_MM), 5.0, ctx.lam_g);
            set(ctx, x, &format!("cross{c}.line_length_mm"), value);
        }
    }
}

/// Decode a batch with the source's batch-level phase-line rule (`np.any` per path over the rows).
pub(crate) fn decode_batch(ctx: &Ctx, xs: &[Vec<f64>]) -> Vec<Row> {
    let mut rows: Vec<Row> = xs.iter().map(|x| decode(ctx, x)).collect();
    if !ctx.cascade {
        let flags: Vec<bool> = (0..ctx.paths)
            .map(|p| rows.iter().any(|r| r.phase_deg[p].max(0.0) / 360.0 * ctx.lam_g > 0.0))
            .collect();
        for r in rows.iter_mut() {
            r.phase_lines = Some(flags.clone());
        }
    }
    rows
}

#[allow(dead_code)]
pub(crate) fn tap_limit_mm(segment_mm: f64, line_width_mm: f64) -> f64 {
    tap_limit(segment_mm, line_width_mm)
}
