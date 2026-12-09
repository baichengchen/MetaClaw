//! Report-only operations on one drawn design: `cross_coupling_ablation`, `condition_diagnostics`
//! and `tolerance_monte_carlo`, plus the terminated nodal two-port solve shared with the
//! Touchstone export (`_build_network` + `NodalNetwork.solve`).
use super::super::candidate::{db, margins};
use super::super::complex::{solve, C64, ONE, ZERO};
use super::super::context::{context, decode, perturbed, row_from_design, Corner, Ctx, Row, RowKind};
use super::super::model::{corner_s, path_pieces, path_power_shares_at, FEED_MM};
use super::super::network::{abcd_to_y, check_length, check_line_domain, line_y, Nodal};
use super::super::pyfmt::{fmt_g, int, num, nums, obj, round, rounded};
use super::super::seed::{clip, decode_batch};
use super::super::spec::{TOLERANCE_ER, TOLERANCE_ETCH_MM, TOLERANCE_H_FRACTION};
use super::py::{argmin, py_min, R};
use serde_json::{json, Map, Value};

// The workspace's NumPy `default_rng(seed)` stream (SeedSequence -> PCG64 -> `next_double`),
// compiled from the same source file as `filter::search::rng`; notices in
// rust/third-party/NUMPY_RNG_NOTICES.txt.  Only the 64-bit `next_double` path is drawn here.
#[path = "../../../../metaclaw-lens/src/numpy_rng.rs"]
#[allow(dead_code, clippy::all)]
mod numpy_rng;

use numpy_rng::NumpyRng;

pub(super) const MONTE_CARLO_SEED: u64 = 20260915;
pub(super) const MONTE_CARLO_SAMPLES: i64 = 300;
pub(super) const MONTE_CARLO_LENGTH_ERRORS_MM: [f64; 2] = [0.05, 0.10];
pub(super) const LOSS_CONDUCTOR_FACTORS: [f64; 3] = [1.1, 1.2, 1.5];
pub(super) const LOSS_TAN_D_FACTOR: f64 = 1.1;
/// `MAX_STACKED_ROWS`: `_rows_s` decodes (and so decides phase lines for) this many boards at once.
const MAX_STACKED_ROWS: usize = 64;

const MONTE_CARLO_BASIS: &str = "pass = every mask row met at every sample of the nominal-grid response of that random board; \
layout and path power floor not re-checked; not a yield estimate";
const LOSS_BASIS: &str = "tolerance corners hold conductor and dielectric loss nominal and model copper as smooth; \
this re-solves nominal plus every corner with sigma / K^2 (surface roughness factor K) and with tan_d scaled; report only";

/// `_build_network(ctx, bt, f, include_cross_lines=...)` at one frequency, with the
/// `NodalNetwork.add_line` admission of both feeds and of every drawn cross line.
fn build_network(ctx: &Ctx, row: &Row, f: f64, f_min: f64, include_cross: bool) -> R<Nodal> {
    let sub = &ctx.sub;
    let mut net = Nodal::new();
    for (name, a, b) in [("feed_in", "P1", "J1"), ("feed_out", "J2", "P2")] {
        check_line_domain(ctx.w_ref * 1e-3, sub, f_min)?;
        check_length(FEED_MM * 1e-3)?;
        net.add2(name, a, b, &line_y(f, ctx.w_ref * 1e-3, FEED_MM * 1e-3, sub));
    }
    for pc in path_pieces(ctx, row, sub, f)? {
        net.add2(&pc.name, &pc.a, &pc.b, &abcd_to_y(&pc.abcd));
    }
    if include_cross {
        for (c, &(pa, ra, pb, rb)) in ctx.cross.iter().enumerate() {
            check_line_domain(row.cross_w[c] * 1e-3, sub, f_min)?;
            check_length(row.cross_len[c] * 1e-3)?;
            net.add2(
                &format!("cross{c}"),
                &format!("X{pa}_{ra}"),
                &format!("X{pb}_{rb}"),
                &line_y(f, row.cross_w[c] * 1e-3, row.cross_len[c] * 1e-3, sub),
            );
        }
    }
    Ok(net)
}

/// S-parameter columns of `NodalNetwork.solve(excite=(0,))` or `(0, 1)` over the context grid.
pub(super) struct TwoPort {
    pub s11: Vec<C64>,
    pub s21: Vec<C64>,
    pub s12: Vec<C64>,
    pub s22: Vec<C64>,
}

/// Terminated nodal solve of the drawn design: unit source at port 1 (and, with `both`, port 2),
/// one joint elimination with one right-hand side per excited port as `solve_batched` does.
pub(super) fn nodal_two_port(ctx: &Ctx, row: &Row, include_cross: bool, both: bool) -> R<TwoPort> {
    let f_min = ctx.f.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut out = TwoPort { s11: Vec::new(), s21: Vec::new(), s12: Vec::new(), s22: Vec::new() };
    for &f in &ctx.f {
        let net = build_network(ctx, row, f, f_min, include_cross)?;
        let (p1, p2) = (net.index("P1"), net.index("P2"));
        let n = net.nodes.len();
        let mut y = vec![vec![ZERO; n]; n];
        for (_, idx, block) in &net.elements {
            for (i, &ni) in idx.iter().enumerate() {
                for (j, &nj) in idx.iter().enumerate() {
                    y[ni][nj] = y[ni][nj] + block[i][j];
                }
            }
        }
        let mut system: Vec<Vec<C64>> = y.iter().map(|r| r.iter().map(|v| C64::real(ctx.z0) * *v).collect()).collect();
        system[p1][p1] = system[p1][p1] + ONE;
        system[p2][p2] = system[p2][p2] + ONE;
        let cols = if both { 2 } else { 1 };
        let mut rhs = vec![vec![ZERO; cols]; n];
        rhs[p1][0] = ONE;
        if both {
            rhs[p2][1] = ONE;
        }
        let v = solve(system, rhs);
        out.s11.push(v[p1][0].scale(2.0) - 1.0);
        out.s21.push(v[p2][0].scale(2.0) - 0.0);
        if both {
            out.s12.push(v[p1][1].scale(2.0) - 0.0);
            out.s22.push(v[p2][1].scale(2.0) - 1.0);
        }
    }
    Ok(out)
}

/// `np.min` of a margin vector (margins are finite: non-finite samples count as -200 dB).
fn min_of(xs: &[f64]) -> f64 {
    xs.iter().cloned().fold(f64::INFINITY, f64::min)
}

/// Python `min(list)` (first-wins).
fn list_min(xs: &[f64]) -> f64 {
    xs.iter().skip(1).fold(xs[0], |a, &b| py_min(a, b))
}

/// `cross_coupling_ablation(spec, design)`.
pub(super) fn cross_coupling_ablation(spec: &Value, design: &Value) -> R<Value> {
    let ctx = context(spec)?;
    let x = row_from_design(&ctx, design)?;
    let row = decode(&ctx, &x);
    let mut out = Map::new();
    out.insert("frequencies_hz".into(), nums(&ctx.f));
    let mut names = vec![json!("nominal")];
    names.extend(ctx.corners.iter().map(|c| json!(c.label)));
    out.insert("conditions".into(), Value::Array(names));
    let mut curves: Vec<Vec<f64>> = Vec::new();
    for (key, include) in [("with_cross", true), ("without_cross", false)] {
        let s = nodal_two_port(&ctx, &row, include, false)?;
        let nominal = min_of(&margins(&ctx, &s.s11, &s.s21));
        // Removing the lines while keeping every tap segment is the same context without cross couplings.
        let mut cctx = ctx.clone();
        if !include {
            cctx.cross.clear();
        }
        let mut corner_responses = Vec::new();
        for corner in &ctx.corners {
            corner_responses.push(corner_s(&cctx, &row, corner, &ctx.f)?);
        }
        let mut conditions = vec![nominal];
        conditions.extend(corner_responses.iter().map(|(c11, c21)| min_of(&margins(&ctx, c11, c21))));
        let s21_db: Vec<f64> = s.s21.iter().map(|&v| round(db(v), 6)).collect();
        out.insert(
            key.into(),
            obj(vec![
                ("s21_db", nums(&s21_db)),
                ("mask_margin_db", num(conditions[0])),
                ("worst_corner_margin_db", num(list_min(&conditions))),
                ("condition_margins_db", rounded(&conditions, 6)),
            ]),
        );
        curves.push(s21_db);
    }
    let mut change = f64::NEG_INFINITY;
    for (a, b) in curves[0].iter().zip(&curves[1]) {
        let d = (a - b).abs();
        if d.is_nan() || change.is_nan() {
            change = f64::NAN;
        } else {
            change = change.max(d);
        }
    }
    out.insert("max_abs_s21_change_db".into(), num(change));
    Ok(Value::Object(out))
}

/// `_binding_row`: the mask row and sample that set the margin of one response.
fn binding_row(ctx: &Ctx, s11: &[C64], s21: &[C64]) -> Value {
    let all = margins(ctx, s11, s21);
    let mut offset = 0;
    let mut best: Option<(f64, Value)> = None;
    for row in &ctx.mask_rows {
        let len = if row.kind == RowKind::PassGroupDelay { 1 } else { row.sel.len() };
        let m = &all[offset..offset + len];
        offset += len;
        if m.is_empty() {
            continue;
        }
        let j = argmin(m);
        let stored = best.as_ref().map(|(r, _)| *r);
        if stored.is_none_or(|r| m[j] < r) {
            let f_hz = if row.kind == RowKind::PassGroupDelay { Value::Null } else { num(ctx.f[row.sel[j]]) };
            let r = round(m[j], 4);
            best = Some((
                r,
                obj(vec![
                    ("row", json!(row.kind.name())),
                    ("band_index", int(row.index)),
                    ("frequency_hz", f_hz),
                    ("margin_db", num(r)),
                ]),
            ));
        }
    }
    best.map_or_else(|| json!({}), |(_, v)| v)
}

struct Solved {
    worst_margin: f64,
    worst_condition: String,
    binding_nominal: Value,
    binding_worst: Value,
}

/// `solve(c)` of `condition_diagnostics`: every condition by the stacked corner evaluation.
fn solve_conditions(c: &Ctx, row: &Row, conditions: &[Corner]) -> R<Solved> {
    let mut responses = Vec::new();
    for cond in conditions {
        responses.push(corner_s(c, row, cond, &c.f)?);
    }
    let worst: Vec<f64> = responses.iter().map(|(a, b)| min_of(&margins(c, a, b))).collect();
    let k = argmin(&worst);
    Ok(Solved {
        worst_margin: round(worst[k], 4),
        worst_condition: conditions[k].label.clone(),
        binding_nominal: binding_row(c, &responses[0].0, &responses[0].1),
        binding_worst: binding_row(c, &responses[k].0, &responses[k].1),
    })
}

/// `bn._finite(name, value, zero_ok=...)` of `Substrate.__post_init__` for one changed loss field.
fn finite(name: &str, value: f64, zero_ok: bool) -> R<f64> {
    if !value.is_finite() {
        return Err(format!("{name} must be a finite real number"));
    }
    if if zero_ok { value < 0.0 } else { value <= 0.0 } {
        return Err(format!("{name} must be {}", if zero_ok { "nonnegative" } else { "positive" }));
    }
    Ok(value)
}

/// `float(k) ** 2` (C `pow`), with the source's float-power overflow error.
fn square(k: f64) -> R<f64> {
    let s = k.powf(2.0);
    if s.is_infinite() && k.is_finite() {
        return Err("OverflowError: (34, 'Result too large')".into());
    }
    Ok(s)
}

/// `condition_diagnostics(spec, design, conductor_factors=..., tan_d_factor=...)`.
pub(super) fn condition_diagnostics(spec: &Value, design: &Value, conductor_factors: &[f64], tan_d_factor: f64) -> R<Value> {
    let ctx = context(spec)?;
    let x = row_from_design(&ctx, design)?;
    let row = decode(&ctx, &x);
    let mut conditions = vec![Corner { label: "nominal".into(), er_delta: 0.0, h_fraction: 0.0, etch_mm: 0.0 }];
    conditions.extend(ctx.corners.iter().cloned());
    let base = solve_conditions(&ctx, &row, &conditions)?;
    let mut lowest = Value::Null;
    if !ctx.cascade {
        let pb = passband_samples(&ctx);
        let fs: Vec<f64> = pb.iter().map(|&i| ctx.f[i]).collect();
        let mut stored: Option<f64> = None;
        for c in &conditions {
            let (prow, sub) = perturbed(&ctx, &row, c);
            let shares = path_power_shares_at(&ctx, &prow, &sub, &fs)?;
            let flat: Vec<f64> = shares.iter().flatten().copied().collect();
            let k = argmin(&flat);
            let (i_f, i_p) = (k / ctx.paths, k % ctx.paths);
            let value = shares[i_f][i_p];
            if stored.is_none_or(|s| value < s) {
                let share = round(value, 6);
                stored = Some(share);
                lowest = obj(vec![
                    ("share", num(share)),
                    ("frequency_hz", num(fs[i_f])),
                    ("path", int(i_p)),
                    ("condition", json!(c.label)),
                ]);
            }
        }
    }
    // Case labels, changes and factors are all formed before the first lossy solve, as in the source.
    // (label, conductivity override, loss-tangent override, conductor factor, tan_d factor)
    type LossCase = (String, Option<f64>, Option<f64>, f64, f64);
    let mut cases: Vec<LossCase> = Vec::new();
    for &k in conductor_factors {
        let label = format!("conductor loss K={}", fmt_g(k, 6, false));
        let k2 = square(k)?;
        if k2 == 0.0 {
            return Err("ZeroDivisionError: float division by zero".into());
        }
        cases.push((label, Some(ctx.sub.sigma / k2), None, k, 1.0));
    }
    cases.push((format!("tan_d x{}", fmt_g(tan_d_factor, 6, false)), None, Some(ctx.sub.tan_d * tan_d_factor), 1.0, tan_d_factor));
    let mut loss = Vec::new();
    for (label, sigma, tan_d, k, t) in cases {
        let mut lossy = ctx.clone();
        if let Some(sigma) = sigma {
            lossy.sub.sigma = finite("sigma_s_per_m", sigma, false)?;
        }
        if let Some(tan_d) = tan_d {
            lossy.sub.tan_d = finite("tan_d", tan_d, true)?;
        }
        lossy.sub.check()?;
        let solved = solve_conditions(&lossy, &row, &conditions)?;
        loss.push(obj(vec![
            ("case", json!(label)),
            ("conductor_factor", num(k)),
            ("tan_d_factor", num(t)),
            ("worst_margin_db", num(solved.worst_margin)),
            ("worst_condition", json!(solved.worst_condition)),
            ("binding_worst", solved.binding_worst),
        ]));
    }
    Ok(obj(vec![
        ("conditions", int(conditions.len())),
        ("worst_margin_db", num(base.worst_margin)),
        ("worst_condition", json!(base.worst_condition)),
        ("binding", obj(vec![("nominal", base.binding_nominal), ("worst", base.binding_worst)])),
        ("passband_min_path_share_all_conditions", lowest),
        ("loss_basis", json!(LOSS_BASIS)),
        ("loss", Value::Array(loss)),
    ]))
}

/// Grid indices inside any passband (`(f >= start) & (f <= stop)`, no tolerance).
fn passband_samples(ctx: &Ctx) -> Vec<usize> {
    let bands: Vec<(f64, f64)> = ctx.spec["mask"]["passbands"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|b| (b["start_hz"].as_f64().unwrap_or(0.0), b["stop_hz"].as_f64().unwrap_or(0.0)))
        .collect();
    (0..ctx.f.len()).filter(|&i| bands.iter().any(|&(s, e)| ctx.f[i] >= s && ctx.f[i] <= e)).collect()
}

/// `Generator.uniform(low, high)`: `random_uniform(low, high - low)` on the PCG64 double stream.
fn uniform(rng: &mut NumpyRng, low: f64, high: f64) -> f64 {
    let range = high - low;
    low + range * rng.next_double()
}

/// `np.percentile(a, q)` with the default `linear` method (NumPy 1.26 `_quantile` / `_lerp`).
fn percentile(values: &[f64], q: f64) -> f64 {
    let mut a = values.to_vec();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let n = a.len();
    let quantile = q / 100.0;
    let virtual_index = (n as f64 - 1.0) * quantile;
    let (prev, next) = if virtual_index >= n as f64 - 1.0 {
        (n - 1, n - 1)
    } else if virtual_index < 0.0 {
        (0, 0)
    } else {
        let p = virtual_index.floor() as usize;
        (p, p + 1)
    };
    let gamma = if virtual_index >= n as f64 - 1.0 { virtual_index + 1.0 } else { virtual_index - prev as f64 };
    let (lo, hi) = (a[prev], a[next]);
    let diff = hi - lo;
    if gamma >= 0.5 {
        hi - diff * (1.0 - gamma)
    } else {
        lo + diff * gamma
    }
}

/// `_length_columns`: parameter columns of drawn lengths and their units per millimetre.
fn length_columns(ctx: &Ctx) -> (Vec<usize>, Vec<f64>) {
    let (mut cols, mut scale) = (Vec::new(), Vec::new());
    for (i, p) in ctx.params.iter().enumerate() {
        if p.name.ends_with("length_mm") || p.name.ends_with("tap_segment_mm") {
            cols.push(i);
            scale.push(1.0);
        } else if p.name.ends_with("phase_deg") {
            cols.push(i);
            scale.push(360.0 / ctx.lam_g);
        }
    }
    (cols, scale)
}

/// `summary(X)` of `tolerance_monte_carlo`: every board re-solved at its own substrate/etch draw.
fn summary(ctx: &Ctx, xs: &[Vec<f64>], er: &[f64], h: &[f64], etch: &[f64]) -> R<Value> {
    let n = xs.len();
    let mut worst = Vec::with_capacity(n);
    for start in (0..n).step_by(MAX_STACKED_ROWS) {
        let end = (start + MAX_STACKED_ROWS).min(n);
        // `_rows_s` decodes each block as one batch: a phase line is drawn for every row of the
        // block when any row has one (`_path_pieces`).
        let rows = decode_batch(ctx, &xs[start..end]);
        for (k, row) in rows.iter().enumerate() {
            let i = start + k;
            let board = Corner { label: String::new(), er_delta: er[i], h_fraction: h[i], etch_mm: etch[i] };
            let (s11, s21) = corner_s(ctx, row, &board, &ctx.f)?;
            worst.push(min_of(&margins(ctx, &s11, &s21)));
        }
    }
    let pass = worst.iter().filter(|&&w| w >= 0.0).count();
    Ok(obj(vec![
        ("pass_fraction", num(round(pass as f64 / n as f64, 6))),
        ("margin_db_p10", num(round(percentile(&worst, 10.0), 4))),
        ("margin_db_p50", num(round(percentile(&worst, 50.0), 4))),
    ]))
}

/// `_num(amplitude, "length_errors_mm", lo=0.0, hi=1.0)`.
fn amplitude_of(a: f64) -> R<f64> {
    let name = "length_errors_mm";
    if !a.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    if a < 0.0 {
        return Err(format!("{name} must be at least 0"));
    }
    if a > 1.0 {
        return Err(format!("{name} must be at most 1"));
    }
    Ok(a)
}

/// `tolerance_monte_carlo(spec, design, samples=..., length_errors_mm=..., seed=...)`.
pub(super) fn tolerance_monte_carlo(spec: &Value, design: &Value, samples: i64, length_errors_mm: &[f64], seed: u64) -> R<Value> {
    let ctx = context(spec)?;
    let x = row_from_design(&ctx, design)?;
    if !(1..=20000).contains(&samples) {
        return Err("samples must be between 1 and 20000".into());
    }
    let n = samples as usize;
    let mut rng = NumpyRng::new(seed);
    let er: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -TOLERANCE_ER, TOLERANCE_ER)).collect();
    let h: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -TOLERANCE_H_FRACTION, TOLERANCE_H_FRACTION)).collect();
    let etch: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -TOLERANCE_ETCH_MM, TOLERANCE_ETCH_MM)).collect();
    let base = summary(&ctx, &vec![x.clone(); n], &er, &h, &etch)?;
    let (cols, scale) = length_columns(&ctx);
    let mut with = Vec::new();
    for &amplitude in length_errors_mm {
        let amplitude = amplitude_of(amplitude)?;
        let mut dx = vec![vec![0.0; x.len()]; n];
        for row in dx.iter_mut() {
            for (j, &c) in cols.iter().enumerate() {
                row[c] = uniform(&mut rng, -amplitude, amplitude) * scale[j];
            }
        }
        let xs: Vec<Vec<f64>> = dx
            .iter()
            .map(|d| {
                x.iter()
                    .zip(d)
                    .zip(&ctx.params)
                    .map(|((&v, &dv), p)| clip(v + dv, p.lower, p.upper))
                    .collect()
            })
            .collect();
        let mut entry = obj(vec![("length_error_mm", num(amplitude))]);
        if let (Some(map), Value::Object(stats)) = (entry.as_object_mut(), summary(&ctx, &xs, &er, &h, &etch)?) {
            map.extend(stats);
        }
        with.push(entry);
    }
    Ok(obj(vec![
        ("samples", Value::from(samples)),
        ("seed", Value::from(seed)),
        ("distribution", json!("independent uniform")),
        (
            "box",
            obj(vec![
                ("er_delta", num(TOLERANCE_ER)),
                ("h_fraction", num(TOLERANCE_H_FRACTION)),
                ("etch_mm", num(TOLERANCE_ETCH_MM)),
            ]),
        ),
        ("substrate_and_etch", base),
        ("with_length_errors", Value::Array(with)),
        ("basis", json!(MONTE_CARLO_BASIS)),
    ]))
}
