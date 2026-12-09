//! Population fitness of `branched_studio`: `_to_physical`, `_to_unit`, `_coarse_context`,
//! `_mask_rows`, `_objective_corners`, `_partial_rank` and `_score` including the exact
//! `rank <= bound` pruning used by the differential-evolution selection.
use crate::filter::candidate::{margins, pairwise_sum, GEOMETRY_PENALTY_WEIGHT, PATH_POWER_PENALTY_WEIGHT, PATH_SHARE_CLIP};
use crate::filter::complex::C64;
use crate::filter::context::{Corner, Ctx, MaskRow, RowKind};
use crate::filter::layout::best_placement;
use crate::filter::model::{corner_s, fast_s, path_power_shares_at};
use crate::filter::seed::decode_batch;
use crate::filter::spec::R;
use serde_json::Value;

fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() {
        x
    } else {
        x.max(lo).min(hi)
    }
}

/// `np.maximum` / `np.minimum` (NaN-propagating).
pub(crate) fn npmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

pub(crate) fn npmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

/// `_to_physical`: unit cube -> physical design row (log-spaced parameters exponentiated).
pub(crate) fn to_physical(ctx: &Ctx, u: &[f64]) -> Vec<f64> {
    ctx.params
        .iter()
        .zip(u)
        .map(|(p, &ui)| {
            let ui = clip(ui, 0.0, 1.0);
            if p.log {
                (p.lower.ln() + (p.upper.ln() - p.lower.ln()) * ui).exp()
            } else {
                p.lower + (p.upper - p.lower) * ui
            }
        })
        .collect()
}

/// `_to_unit`: physical design row -> unit cube.
pub(crate) fn to_unit(ctx: &Ctx, x: &[f64]) -> Vec<f64> {
    ctx.params
        .iter()
        .zip(x)
        .map(|(p, &xi)| {
            let xi = clip(xi, p.lower, p.upper);
            if p.log {
                (xi.ln() - p.lower.ln()) / (p.upper.ln() - p.lower.ln())
            } else {
                (xi - p.lower) / (p.upper - p.lower)
            }
        })
        .collect()
}

/// `_rank_key`: fitness when infeasible, otherwise minus the worst margin.
pub(crate) fn rank_key(fitness: f64, margin: f64) -> f64 {
    if fitness > 0.0 {
        fitness
    } else {
        -margin
    }
}

/// `_objective_corners`.
pub(crate) fn objective_corners(ctx: &Ctx) -> Vec<Corner> {
    if ctx.robust_mode == "worst_case" {
        ctx.corners.clone()
    } else {
        Vec::new()
    }
}

/// `_mask_rows(spec, f)`.
pub(crate) fn mask_rows(spec: &Value, f: &[f64]) -> Vec<MaskRow> {
    let fmax = f.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let tol = 1e-6 * fmax;
    let select = |band: &Value| -> Vec<usize> {
        let (s, e) = (band["start_hz"].as_f64().unwrap_or(0.0), band["stop_hz"].as_f64().unwrap_or(0.0));
        (0..f.len()).filter(|&i| f[i] >= s - tol && f[i] <= e + tol).collect()
    };
    let mut rows = Vec::new();
    for (i, band) in spec["mask"]["passbands"].as_array().into_iter().flatten().enumerate() {
        let sel = select(band);
        let limit = |k: &str| band[k].as_f64().unwrap_or(0.0);
        rows.push(MaskRow { group: "passband", index: i, kind: RowKind::PassS21, sel: sel.clone(), limit: limit("min_s21_db") });
        rows.push(MaskRow { group: "passband", index: i, kind: RowKind::PassS11, sel: sel.clone(), limit: limit("max_s11_db") });
        if let Some(d) = band.get("max_dissipated_fraction").and_then(Value::as_f64) {
            rows.push(MaskRow { group: "passband", index: i, kind: RowKind::PassDissipation, sel: sel.clone(), limit: d });
        }
        if let Some(d) = band.get("max_group_delay_ripple_ns").and_then(Value::as_f64) {
            rows.push(MaskRow { group: "passband", index: i, kind: RowKind::PassGroupDelay, sel: sel.clone(), limit: d });
        }
    }
    for (i, band) in spec["mask"]["stopbands"].as_array().into_iter().flatten().enumerate() {
        rows.push(MaskRow {
            group: "stopband",
            index: i,
            kind: RowKind::StopS21,
            sel: select(band),
            limit: band["max_s21_db"].as_f64().unwrap_or(0.0),
        });
    }
    rows
}

/// `_coarse_context`: every other grid point plus the last point, all mask band edges and, for a
/// group-delay-ripple band, every full-grid sample from one point before to one point after it.
pub(crate) fn coarse_context(ctx: &Ctx) -> Ctx {
    let mut keep: Vec<f64> = ctx.f.iter().step_by(2).copied().collect();
    if let Some(&last) = ctx.f.last() {
        keep.push(last);
    }
    for key in ["passbands", "stopbands"] {
        for band in ctx.spec["mask"][key].as_array().into_iter().flatten() {
            for k in ["start_hz", "stop_hz"] {
                keep.push(band[k].as_f64().unwrap_or(0.0));
            }
        }
    }
    for band in ctx.spec["mask"]["passbands"].as_array().into_iter().flatten() {
        if band.get("max_group_delay_ripple_ns").is_some_and(|v| !v.is_null()) {
            let (s, e) = (band["start_hz"].as_f64().unwrap_or(0.0), band["stop_hz"].as_f64().unwrap_or(0.0));
            let inside: Vec<usize> = (0..ctx.f.len()).filter(|&i| ctx.f[i] >= s && ctx.f[i] <= e).collect();
            if let (Some(&first), Some(&last)) = (inside.first(), inside.last()) {
                let lo = first.saturating_sub(1);
                let hi = (last + 2).min(ctx.f.len());
                keep.extend_from_slice(&ctx.f[lo..hi]);
            }
        }
    }
    keep.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    keep.dedup();
    let mut coarse = ctx.clone();
    coarse.mask_rows = mask_rows(&ctx.spec, &keep);
    coarse.f = keep;
    coarse
}

/// Result of `_score` for a batch of physical rows.
#[derive(Clone, Debug)]
pub(crate) struct Batch {
    pub fitness: Vec<f64>,
    pub margin: Vec<f64>,
    pub shortfall: Vec<f64>,
    /// Per row: every condition's constrained samples concatenated (NaN for an unsolved condition).
    pub margins: Vec<Vec<f64>>,
    #[allow(dead_code)]
    pub power_deficit: Vec<f64>,
    /// Smallest clipped band-centre path share (NaN when no path floor applies).
    pub min_path_share: Vec<f64>,
    /// Per row, per condition (nominal first): worst margin, NaN where unsolved.
    pub condition_margins: Vec<Vec<f64>>,
    pub solves: usize,
}

fn fit_of(m: &[f64]) -> f64 {
    let sq: Vec<f64> = m
        .iter()
        .map(|&v| {
            let x = npmin(v, 0.0);
            x * x
        })
        .collect();
    0.0 + pairwise_sum(&sq)
}

fn min_all(m: &[f64]) -> f64 {
    m.iter().fold(f64::INFINITY, |a, &b| npmin(a, b))
}

/// Margins of the given rows at one corner, with the batch-level phase-line rule taken over
/// exactly those rows (the source solves only the still-active subset).
fn corner_margins(ctx: &Ctx, xs: &[Vec<f64>], corner: &Corner) -> R<Vec<Vec<f64>>> {
    let rows = decode_batch(ctx, xs);
    rows.iter()
        .map(|row| {
            let (s11, s21) = corner_s(ctx, row, corner, &ctx.f)?;
            Ok(margins(ctx, &s11, &s21))
        })
        .collect()
}

/// `_score(ctx, X, bound=None|..., corner_order=None|...)`.
pub(crate) fn score(ctx: &Ctx, xs: &[Vec<f64>], bound: Option<&[f64]>, corner_order: Option<&[usize]>) -> R<Batch> {
    let rows = decode_batch(ctx, xs);
    let b = rows.len();
    let shortfall: Vec<f64> = rows.iter().map(|r| best_placement(ctx, r).0).collect();
    let mut nominal: Vec<Vec<f64>> = Vec::with_capacity(b);
    for row in &rows {
        let (mut s11, mut s21) = (Vec::<C64>::with_capacity(ctx.f.len()), Vec::<C64>::with_capacity(ctx.f.len()));
        for &f in &ctx.f {
            let (a, c) = fast_s(ctx, row, &ctx.sub, f)?;
            s11.push(a);
            s21.push(c);
        }
        nominal.push(margins(ctx, &s11, &s21));
    }
    let floor = if ctx.cascade { None } else { ctx.min_path_fraction };
    let mut low_share = vec![f64::NAN; b];
    if floor.is_some() {
        for (i, row) in rows.iter().enumerate() {
            let shares = path_power_shares_at(ctx, row, &ctx.sub, &[ctx.f_center])?.remove(0);
            low_share[i] = shares.iter().fold(f64::INFINITY, |a, &s| npmin(a, clip(s, PATH_SHARE_CLIP.0, PATH_SHARE_CLIP.1)));
        }
    }
    let deficit: Vec<f64> = (0..b).map(|i| floor.map_or(0.0, |frac| npmax(100.0 * (frac - low_share[i]), 0.0))).collect();
    let penalty: Vec<f64> = (0..b)
        .map(|i| {
            let mut p = GEOMETRY_PENALTY_WEIGHT * (shortfall[i] * shortfall[i]);
            if ctx.min_path_fraction.is_some() {
                p += PATH_POWER_PENALTY_WEIGHT * (deficit[i] * deficit[i]);
            }
            p
        })
        .collect();
    let corners = objective_corners(ctx);
    let c_count = 1 + corners.len();
    let samples = nominal.first().map_or(0, Vec::len);
    // margins[c][i]; None = not solved (NaN-filled in the outputs).
    let mut cond: Vec<Vec<Option<Vec<f64>>>> = vec![vec![None; b]; c_count];
    let mut fits = vec![vec![0.0; b]; c_count];
    for i in 0..b {
        fits[0][i] = fit_of(&nominal[i]);
        cond[0][i] = Some(nominal[i].clone());
    }
    let mut active = vec![true; b];
    let mut solves = b;
    let order: Vec<usize> = corner_order.map_or_else(|| (0..corners.len()).collect(), |o| o.to_vec());
    if !corners.is_empty() && bound.is_none() {
        for &k in &order {
            let m = corner_margins(ctx, xs, &corners[k])?;
            for (i, mi) in m.into_iter().enumerate() {
                fits[1 + k][i] = fit_of(&mi);
                cond[1 + k][i] = Some(mi);
            }
        }
        solves += corners.len() * b;
    } else if let Some(bound) = bound.filter(|_| !corners.is_empty()) {
        for &k in &order {
            for i in 0..b {
                if !active[i] {
                    continue;
                }
                let fitness = (0..c_count).fold(f64::NEG_INFINITY, |a, c| npmax(a, if cond[c][i].is_some() { fits[c][i] } else { 0.0 })) + penalty[i];
                let margin = (0..c_count).fold(f64::INFINITY, |a, c| match &cond[c][i] {
                    Some(m) => npmin(a, min_all(m)),
                    None => a,
                });
                if rank_key(fitness, margin) > bound[i] {
                    active[i] = false;
                }
            }
            let idx: Vec<usize> = (0..b).filter(|&i| active[i]).collect();
            if idx.is_empty() {
                break;
            }
            let subset: Vec<Vec<f64>> = idx.iter().map(|&i| xs[i].clone()).collect();
            let m = corner_margins(ctx, &subset, &corners[k])?;
            for (&i, mi) in idx.iter().zip(m) {
                fits[1 + k][i] = fit_of(&mi);
                cond[1 + k][i] = Some(mi);
            }
            solves += idx.len();
        }
        for i in 0..b {
            if (0..c_count).any(|c| cond[c][i].is_none()) {
                active[i] = false;
            }
        }
    }
    let mut out = Batch {
        fitness: Vec::with_capacity(b),
        margin: Vec::with_capacity(b),
        shortfall: shortfall.clone(),
        margins: Vec::with_capacity(b),
        power_deficit: deficit,
        min_path_share: low_share,
        condition_margins: Vec::with_capacity(b),
        solves,
    };
    for i in 0..b {
        let aggregate = (0..c_count).fold(f64::NEG_INFINITY, |a, c| npmax(a, fits[c][i]));
        let worst = (0..c_count).fold(f64::INFINITY, |a, c| match &cond[c][i] {
            Some(m) => npmin(a, min_all(m)),
            None => a,
        });
        out.fitness.push(if active[i] { aggregate + penalty[i] } else { f64::INFINITY });
        out.margin.push(if active[i] { worst } else { f64::NEG_INFINITY });
        let mut concat = Vec::with_capacity(c_count * samples);
        let mut per_condition = Vec::with_capacity(c_count);
        for row in &cond[..c_count] {
            match &row[i] {
                Some(m) => {
                    concat.extend_from_slice(m);
                    per_condition.push(min_all(m));
                }
                None => {
                    concat.extend(std::iter::repeat_n(f64::NAN, samples));
                    per_condition.push(f64::NAN);
                }
            }
        }
        out.margins.push(concat);
        out.condition_margins.push(per_condition);
    }
    Ok(out)
}
