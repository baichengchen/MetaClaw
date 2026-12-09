//! `_candidate` of `branched_studio`: margins, violations, metrics, tolerance report, divider
//! power split, path contributions, geometry and the fidelity record of one drawn design.
use super::complex::C64;
use super::context::{decode, design_from_row, guided_wavelength_mm, Ctx, MaskRow, Row, RowKind};
use super::layout::geometry;
use super::model::{corner_responses, junction_power_split, nodal_solve, path_power_shares_at};
use super::network::{microstrip_static, ENGINE_VERSION};
use super::pyfmt::{int, num, obj, opt, round, rounded};
use super::spec::R;
use serde_json::{json, Map, Value};
use std::f64::consts::PI;

pub(crate) const MODEL_ID: &str = "quasi_static_microstrip_network_from_dimensions";
pub(crate) const STUDIO_VERSION: &str = "filter-studio-engine-3";
pub(crate) const GEOMETRY_PENALTY_WEIGHT: f64 = 400.0;
pub(crate) const GROUP_DELAY_DB_PER_DECADE: f64 = 20.0;
pub(crate) const PATH_POWER_PENALTY_WEIGHT: f64 = 1.0;
pub(crate) const PATH_SHARE_CLIP: (f64, f64) = (-1.0, 2.0);
pub(crate) const FIDELITY_NEGLECTED: [&str; 6] = [
    "T-junction, cross-junction, bend and width-step discontinuities",
    "radiation and surface waves",
    "parasitic coupling between separate drawn elements (meander legs, adjacent paths, feed lines); only coupled sections and drawn cross-coupling lines couple",
    "frequency dispersion of microstrip impedance and effective permittivity",
    "finite copper thickness in quasi-static impedances (zero-thickness Hammerstad-Jensen and Kirschning-Jansen equations)",
    "surface roughness, solder mask, connector launches and fabrication tolerances",
];
pub(crate) const CLAIM_LIMITS: [&str; 3] = [
    "computed from a quasi-static circuit model of the drawn dimensions; not built, measured or full-wave simulated",
    "tolerance corners move laminate permittivity, thickness and etch only; length, placement and discontinuity errors are not in the corners, and a corner check is not a yield estimate",
    "a failed negative control shows that alternative failed under this optimizer and budget, not that no expert design of that topology could meet the mask",
];

/// `np.maximum` (NaN-propagating).
fn npmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

fn nan_max(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut out = f64::NEG_INFINITY;
    for x in xs {
        if x.is_nan() {
            return f64::NAN;
        }
        out = out.max(x);
    }
    out
}

fn nan_min(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut out = f64::INFINITY;
    for x in xs {
        if x.is_nan() {
            return f64::NAN;
        }
        out = out.min(x);
    }
    out
}

/// First index of the maximum (`np.argmax`; the first NaN wins).
fn argmax(xs: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if xs[best].is_nan() {
            return best;
        }
        if x.is_nan() || x > xs[best] {
            best = i;
        }
    }
    best
}

fn argmin(xs: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if xs[best].is_nan() {
            return best;
        }
        if x.is_nan() || x < xs[best] {
            best = i;
        }
    }
    best
}

/// NumPy pairwise float summation (`add.reduce` of a contiguous run, identity start).
pub(crate) fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for (k, slot) in r.iter_mut().enumerate() {
                *slot += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

fn np_sum(a: &[f64]) -> f64 {
    0.0 + pairwise_sum(a)
}

pub(crate) fn db(x: C64) -> f64 {
    20.0 * npmax(x.abs(), 1e-15).log10()
}

/// `np.mod` for floats (result takes the divisor's sign).
fn np_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m + b
        } else {
            m
        }
    } else {
        0.0f64.copysign(b)
    }
}

/// `np.unwrap` with the default period 2 pi.
fn unwrap(p: &[f64]) -> Vec<f64> {
    let period = 2.0 * PI;
    let high = period / 2.0;
    let low = -high;
    let mut up = p.to_vec();
    let mut cum = 0.0;
    for i in 0..p.len().saturating_sub(1) {
        let dd = p[i + 1] - p[i];
        let mut ddmod = np_mod(dd - low, period) + low;
        if ddmod == low && dd > 0.0 {
            ddmod = high;
        }
        let mut correct = ddmod - dd;
        if dd.abs() < high {
            correct = 0.0;
        }
        cum += correct;
        up[i + 1] = p[i + 1] + cum;
    }
    up
}

/// `np.gradient(y, x)` with first-order edges (uniform spacing detected exactly as NumPy does).
fn gradient(y: &[f64], x: &[f64]) -> Vec<f64> {
    let n = y.len();
    let dx: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let uniform = dx.iter().all(|&d| d == dx[0]);
    let mut out = vec![0.0; n];
    for i in 1..n - 1 {
        out[i] = if uniform {
            (y[i + 1] - y[i - 1]) / (2.0 * dx[0])
        } else {
            let (dx1, dx2) = (dx[i - 1], dx[i]);
            let a = -(dx2) / (dx1 * (dx1 + dx2));
            let b = (dx2 - dx1) / (dx1 * dx2);
            let c = dx1 / (dx2 * (dx1 + dx2));
            a * y[i - 1] + b * y[i] + c * y[i + 1]
        };
    }
    out[0] = (y[1] - y[0]) / dx[0];
    out[n - 1] = (y[n - 1] - y[n - 2]) / dx[n - 2];
    out
}

/// `_group_delay_ns`: -d(unwrapped arg S21)/d(omega) in ns.
pub(crate) fn group_delay_ns(s21: &[C64], f: &[f64]) -> Vec<f64> {
    let phase = unwrap(&s21.iter().map(|s| s.arg()).collect::<Vec<_>>());
    let omega: Vec<f64> = f.iter().map(|&v| 2.0 * PI * v).collect();
    gradient(&phase, &omega).into_iter().map(|g| -g * 1e9).collect()
}

/// `_constraint_levels`: per mask row, the dB-comparable values and signed margins.
fn constraint_levels(ctx: &Ctx, s11: &[C64], s21: &[C64]) -> Vec<(Vec<f64>, Vec<f64>)> {
    let d21: Vec<f64> = s21.iter().map(|&s| db(s)).collect();
    let d11: Vec<f64> = s11.iter().map(|&s| db(s)).collect();
    let need_delay = ctx.mask_rows.iter().any(|r| r.kind == RowKind::PassGroupDelay);
    let delay = if need_delay { group_delay_ns(s21, &ctx.f) } else { Vec::new() };
    let mut out = Vec::new();
    for row in &ctx.mask_rows {
        let pick = |v: &[f64]| row.sel.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        match row.kind {
            RowKind::PassS21 => {
                let value = pick(&d21);
                let margin = value.iter().map(|v| v - row.limit).collect();
                out.push((value, margin));
            }
            RowKind::PassS11 => {
                let value = pick(&d11);
                let margin = value.iter().map(|v| row.limit - v).collect();
                out.push((value, margin));
            }
            RowKind::PassDissipation => {
                let value: Vec<f64> = row
                    .sel
                    .iter()
                    .map(|&i| {
                        let (a, b) = (s11[i].abs(), s21[i].abs());
                        10.0 * npmax(a * a + b * b, 1e-15).log10()
                    })
                    .collect();
                let floor = 10.0 * (1.0 - row.limit).log10();
                let margin = value.iter().map(|v| v - floor).collect();
                out.push((value, margin));
            }
            RowKind::PassGroupDelay => {
                let band = pick(&delay);
                let ripple = npmax(nan_max(band.iter().copied()) - nan_min(band.iter().copied()), 1e-9);
                let value = GROUP_DELAY_DB_PER_DECADE * ripple.log10();
                out.push((vec![value], vec![GROUP_DELAY_DB_PER_DECADE * row.limit.log10() - value]));
            }
            RowKind::StopS21 => {
                let value = pick(&d21);
                let margin = value.iter().map(|v| row.limit - v).collect();
                out.push((value, margin));
            }
        }
    }
    out
}

/// `_margins`: every constrained sample's signed margin; non-finite margins count as -200 dB.
pub(crate) fn margins(ctx: &Ctx, s11: &[C64], s21: &[C64]) -> Vec<f64> {
    constraint_levels(ctx, s11, s21)
        .into_iter()
        .flat_map(|(_, m)| m)
        .map(|m| if m.is_finite() { m } else { -200.0 })
        .collect()
}

fn violations(ctx: &Ctx, s11: &[C64], s21: &[C64], corner: Option<&str>) -> Vec<Value> {
    let mut out = Vec::new();
    let levels = constraint_levels(ctx, s11, s21);
    let mut delay: Option<Vec<f64>> = None;
    for (row, (values, margin)) in ctx.mask_rows.iter().zip(levels) {
        let MaskRow { group, index, kind, sel, limit } = row;
        if sel.is_empty() {
            continue;
        }
        let margin: Vec<f64> = margin.iter().map(|&m| if m.is_finite() { m } else { -200.0 }).collect();
        let worst = argmin(&margin);
        if margin[worst] >= 0.0 {
            continue;
        }
        let mut item = Map::new();
        item.insert("band".into(), json!(format!("{group} {}", index + 1)));
        item.insert("kind".into(), json!(kind.name()));
        item.insert("frequency_hz".into(), num(ctx.f[sel[worst]]));
        item.insert("value_db".into(), num(values[worst]));
        item.insert("limit_db".into(), num(*limit));
        match kind {
            RowKind::PassDissipation => {
                let (a, b) = (s11[sel[worst]].abs(), s21[sel[worst]].abs());
                let delivered = a * a + b * b;
                item.insert("limit_db".into(), num(10.0 * (1.0 - limit).log10()));
                item.insert("value".into(), num(1.0 - delivered));
                item.insert("limit".into(), num(*limit));
                item.insert("unit".into(), json!("fraction"));
                item.insert("margin_db".into(), num(margin[worst]));
            }
            RowKind::PassGroupDelay => {
                let d = delay.get_or_insert_with(|| group_delay_ns(s21, &ctx.f));
                let band: Vec<f64> = sel.iter().map(|&i| d[i]).collect();
                item.insert("frequency_hz".into(), num(ctx.f[sel[argmax(&band)]]));
                item.insert("limit_db".into(), num(GROUP_DELAY_DB_PER_DECADE * limit.log10()));
                item.insert("value".into(), num(nan_max(band.iter().copied()) - nan_min(band.iter().copied())));
                item.insert("limit".into(), num(*limit));
                item.insert("unit".into(), json!("ns"));
                item.insert("margin_db".into(), num(margin[worst]));
            }
            _ => {}
        }
        if let Some(c) = corner {
            item.insert("corner".into(), json!(c));
        }
        out.push(Value::Object(item));
    }
    out
}

fn band_mask(ctx: &Ctx, key: &str) -> Vec<bool> {
    let mut mask = vec![false; ctx.f.len()];
    for band in ctx.spec["mask"][key].as_array().into_iter().flatten() {
        let (s, e) = (band["start_hz"].as_f64().unwrap_or(0.0), band["stop_hz"].as_f64().unwrap_or(0.0));
        for (i, &f) in ctx.f.iter().enumerate() {
            if f >= s && f <= e {
                mask[i] = true;
            }
        }
    }
    mask
}

fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (r - x).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        np_sum(&[xs[n / 2 - 1], xs[n / 2]]) / 2.0
    }
}

/// `_metrics`: -3 dB band, passband/stopband extremes and sampled transmission-zero estimates.
fn metrics(ctx: &Ctx, s11: &[C64], s21: &[C64]) -> Map<String, Value> {
    let f = &ctx.f;
    let n = f.len();
    let d21: Vec<f64> = s21.iter().map(|&s| db(s)).collect();
    let d11: Vec<f64> = s11.iter().map(|&s| db(s)).collect();
    let peak = argmax(&d21);
    let level = d21[peak] - 3.0;
    let mut lo = peak;
    while lo > 0 && d21[lo - 1] >= level {
        lo -= 1;
    }
    let mut hi = peak;
    while hi < n - 1 && d21[hi + 1] >= level {
        hi += 1;
    }
    let cross = |i0: usize, i1: usize| {
        if d21[i1] == d21[i0] {
            return f[i0];
        }
        let t = (level - d21[i0]) / (d21[i1] - d21[i0]);
        f[i0] + t * (f[i1] - f[i0])
    };
    let f_lo = if lo > 0 { cross(lo - 1, lo) } else { f[0] };
    let f_hi = if hi < n - 1 { cross(hi, hi + 1) } else { f[n - 1] };
    let pb = band_mask(ctx, "passbands");
    let sb = band_mask(ctx, "stopbands");
    let mut zeros = Vec::new();
    let diffs: Vec<f64> = (0..n - 1).map(|i| f[i + 1] - f[i]).collect();
    let window = (round_half_even(20e6 / median(diffs).max(1.0)) as i64).max(1) as usize;
    for i in 1..n - 1 {
        if !(d21[i] <= d21[i - 1] && d21[i] < d21[i + 1] && d21[i] < d21[peak] - 30.0) {
            continue;
        }
        let left = nan_max(d21[i.saturating_sub(window)..i].iter().copied());
        let right = nan_max(d21[i + 1..(i + 1 + window).min(n)].iter().copied());
        if left - d21[i] >= 3.0 && right - d21[i] >= 3.0 {
            let (a, b, c) = (d21[i - 1], d21[i], d21[i + 1]);
            let den = a - 2.0 * b + c;
            let shift = if den != 0.0 { 0.5 * (a - c) / den } else { 0.0 };
            // A non-finite parabola vertex stays on the lower bound.
            let shift = if shift.is_nan() { -1.0 } else { shift.clamp(-1.0, 1.0) };
            zeros.push(num(f[i] + shift * (f[i + 1] - f[i - 1]) / 2.0));
        }
    }
    let pick = |v: &[f64], m: &[bool]| v.iter().zip(m).filter(|&(_, &k)| k).map(|(&x, _)| x).collect::<Vec<f64>>();
    let any = |m: &[bool]| m.iter().any(|&k| k);
    let mut out = Map::new();
    out.insert("center_hz".into(), num((f_lo * f_hi).sqrt()));
    out.insert("bw_3db_hz".into(), num(f_hi - f_lo));
    out.insert("min_passband_s21_db".into(), if any(&pb) { num(nan_min(pick(&d21, &pb))) } else { Value::Null });
    out.insert("worst_passband_s11_db".into(), if any(&pb) { num(nan_max(pick(&d11, &pb))) } else { Value::Null });
    out.insert("worst_stopband_s21_db".into(), if any(&sb) { num(nan_max(pick(&d21, &sb))) } else { Value::Null });
    out.insert("transmission_zeros_hz".into(), Value::Array(zeros));
    out
}

type Responses = (Vec<Vec<C64>>, Vec<Vec<C64>>, Vec<Option<String>>);

/// `_tolerance_report`: margin of the same drawn design at every context corner.
fn tolerance_report(ctx: &Ctx, responses: &Responses) -> Value {
    let (s11, s21, notes) = responses;
    let mut rows = Vec::new();
    let mut margins = Vec::new();
    let mut worst: Option<(f64, usize)> = None;
    for (k, corner) in ctx.corners.iter().enumerate() {
        let mut row = Map::new();
        row.insert("corner".into(), json!(corner.label));
        if let Some(note) = &notes[k] {
            row.insert("mask_margin_db".into(), Value::Null);
            row.insert("meets_mask".into(), Value::Null);
            row.insert("note".into(), json!(note));
        } else {
            let m = margins_min(&margins_for(ctx, &s11[k], &s21[k]));
            let r = round(m, 4);
            row.insert("mask_margin_db".into(), num(r));
            row.insert("meets_mask".into(), json!(m >= 0.0));
            margins.push(r);
            if worst.is_none_or_lt(r) {
                worst = Some((r, k));
            }
        }
        row.insert("er_delta".into(), num(corner.er_delta));
        row.insert("h_fraction".into(), num(corner.h_fraction));
        row.insert("etch_mm".into(), num(corner.etch_mm));
        rows.push(Value::Object(row));
    }
    let single = ctx
        .corners
        .iter()
        .all(|c| [c.er_delta, c.h_fraction, c.etch_mm].iter().filter(|v| **v != 0.0).count() <= 1);
    let largest = |g: fn(&super::context::Corner) -> f64| ctx.corners.iter().map(|c| g(c).abs()).fold(0.0, f64::max);
    let min_margin = margins.iter().cloned().fold(f64::INFINITY, f64::min);
    let basis = format!(
        "same drawn lengths re-solved with {} (lengths, including phase-line millimetres, held fixed); not a yield estimate",
        if single { "one parameter moved per corner" } else { "the listed substrate and etch changes per corner" }
    );
    obj(vec![
        ("basis", json!(basis)),
        (
            "tolerances",
            obj(vec![
                ("er", num(largest(|c| c.er_delta))),
                ("h_fraction", num(largest(|c| c.h_fraction))),
                ("etch_mm", num(largest(|c| c.etch_mm))),
            ]),
        ),
        ("corners", Value::Array(rows)),
        ("worst_margin_db", if margins.is_empty() { Value::Null } else { num(round(min_margin, 4)) }),
        ("worst_corner", worst.map_or(Value::Null, |(_, k)| json!(ctx.corners[k].label))),
        (
            "worst_corner_deltas",
            worst.map_or(Value::Null, |(_, k)| {
                let c = &ctx.corners[k];
                obj(vec![("er_delta", num(c.er_delta)), ("h_fraction", num(c.h_fraction)), ("etch_mm", num(c.etch_mm))])
            }),
        ),
        (
            "all_corners_meet_mask",
            json!(!margins.is_empty() && margins.len() == ctx.corners.len() && min_margin >= 0.0),
        ),
        ("in_objective", json!(ctx.robust_mode == "worst_case")),
    ])
}

trait WorstSlot {
    fn is_none_or_lt(&self, r: f64) -> bool;
}
impl WorstSlot for Option<(f64, usize)> {
    /// Python `min(rows, key=margin)`: the first strictly smaller margin replaces the incumbent.
    fn is_none_or_lt(&self, r: f64) -> bool {
        match self {
            None => true,
            Some((m, _)) => r < *m,
        }
    }
}

fn margins_for(ctx: &Ctx, s11: &[C64], s21: &[C64]) -> Vec<f64> {
    margins(ctx, s11, s21)
}

fn margins_min(m: &[f64]) -> f64 {
    m.iter().cloned().fold(f64::INFINITY, f64::min)
}

fn fit_of(m: &[f64]) -> f64 {
    let sq: Vec<f64> = m.iter().map(|&v| {
        let x = if v.is_nan() { f64::NAN } else { v.min(0.0) };
        x * x
    }).collect();
    np_sum(&sq)
}

/// `_path_power_shares` at band centre and the clipped-minimum deficit (percentage points).
fn path_power(ctx: &Ctx, row: &Row) -> R<(Vec<f64>, f64)> {
    let shares = path_power_shares_at(ctx, row, &ctx.sub, &[ctx.f_center])?.remove(0);
    let deficit = match ctx.min_path_fraction {
        Some(frac) if !ctx.cascade => {
            let low = nan_min(shares.iter().map(|&s| s.max(PATH_SHARE_CLIP.0).min(PATH_SHARE_CLIP.1)));
            npmax(100.0 * (frac - low), 0.0)
        }
        _ => 0.0,
    };
    Ok((shares, deficit))
}

/// `_candidate(ctx, x, cid, source, label)`.
pub(crate) fn candidate(ctx: &Ctx, x: &[f64], cid: &str, source: &str, label: &str) -> R<Value> {
    let x: Vec<f64> = x.iter().zip(&ctx.params).map(|(&v, p)| v.max(p.lower).min(p.upper)).collect();
    let row = decode(ctx, &x);
    let nodal = nodal_solve(ctx, &row)?;
    let (s11, s21) = (&nodal.s11, &nodal.s21);
    let nominal_margins = margins(ctx, s11, s21);
    let geometry = geometry(ctx, &row);
    let shortfall = geometry["layout_shortfall_mm"].as_f64().unwrap_or(0.0);
    let responses = corner_responses(ctx, &row);
    let (corner_s11, corner_s21, _) = &responses;
    let in_objective: Vec<usize> = if ctx.robust_mode == "worst_case" { (0..ctx.corners.len()).collect() } else { vec![] };
    let mut condition_labels = vec!["nominal".to_string()];
    condition_labels.extend(in_objective.iter().map(|&k| ctx.corners[k].label.clone()));
    let mut condition_margins = vec![nominal_margins.clone()];
    condition_margins.extend(in_objective.iter().map(|&k| margins(ctx, &corner_s11[k], &corner_s21[k])));
    let fits: Vec<f64> = condition_margins.iter().map(|m| fit_of(m)).collect();
    let mask_fit = nan_max(fits.iter().copied());
    let mut fitness = mask_fit + GEOMETRY_PENALTY_WEIGHT * (shortfall * shortfall);
    let mut violations_out = violations(ctx, s11, s21, None);
    for &k in &in_objective {
        violations_out.extend(violations(ctx, &corner_s11[k], &corner_s21[k], Some(&ctx.corners[k].label)));
    }
    if shortfall > 1e-9 {
        violations_out.push(json!({"band": "layout", "kind": "geometry", "frequency_hz": 0.0, "value_db": num(shortfall),
                                   "limit_db": 0.0, "unit": "mm"}));
    }
    let mut deficit = 0.0;
    let mut shares: Option<Vec<f64>> = None;
    if let Some(frac) = ctx.min_path_fraction {
        let (sh, d) = path_power(ctx, &row)?;
        deficit = d;
        fitness += PATH_POWER_PENALTY_WEIGHT * (deficit * deficit);
        if deficit > 0.0 {
            let weakest = argmin(&sh);
            violations_out.push(json!({"band": "topology", "kind": "path_power", "frequency_hz": num(ctx.f_center),
                                       "value_db": num(100.0 * sh[weakest]), "limit_db": num(100.0 * frac),
                                       "unit": "percent", "path": weakest}));
        }
        shares = Some(sh);
    }
    let condition_worst: Vec<f64> = condition_margins.iter().map(|m| margins_min(m)).collect();
    let worst_index = argmin(&condition_worst);
    let worst_corner = if worst_index == 0 { None } else { Some(&ctx.corners[in_objective[worst_index - 1]]) };
    let mut objective = obj(vec![
        ("mode", json!(ctx.robust_mode)),
        ("corners_evaluated", json!(condition_labels)),
        ("nominal_margin_db", num(round(condition_worst[0], 6))),
        ("worst_corner_margin_db", num(round(condition_worst[worst_index], 6))),
        ("worst_corner", json!(condition_labels[worst_index])),
        (
            "worst_corner_deltas",
            worst_corner.map_or(Value::Null, |c| {
                obj(vec![("er_delta", num(c.er_delta)), ("h_fraction", num(c.h_fraction)), ("etch_mm", num(c.etch_mm))])
            }),
        ),
        ("condition_margins_db", rounded(&condition_worst, 6)),
        ("aggregate", json!("maximum over the listed conditions of sum(min(margin_db, 0)^2)")),
    ]);
    if let Some(sh) = &shares {
        objective["min_path_power_fraction"] = opt(ctx.min_path_fraction);
        objective["min_path_power_share"] = num(round(nan_min(sh.iter().copied()), 9));
        objective["path_power_deficit_percent"] = num(round(deficit, 9));
    }
    let group_delay = group_delay_ns(s21, &ctx.f);
    let contributions: Vec<Value> = nodal
        .contributions
        .iter()
        .enumerate()
        .map(|(p, v)| {
            obj(vec![
                ("path", int(p)),
                ("magnitude", rounded(&v.iter().map(|c| c.abs()).collect::<Vec<_>>(), 9)),
                ("phase_deg", rounded(&v.iter().map(|c| c.arg() * (180.0 / PI)).collect::<Vec<_>>(), 6)),
            ])
        })
        .collect();
    let (mut split, mut nominal_split, mut z_branch) = (vec![], vec![], vec![]);
    if !ctx.cascade {
        z_branch = (0..ctx.paths).map(|p| microstrip_static(row.branch_w[p] * 1e-3, ctx.sub.h_m(), ctx.sub.er).0).collect();
        let conductance: Vec<f64> = z_branch.iter().map(|z| 1.0 / (z * z)).collect();
        let total = np_sum(&conductance);
        nominal_split = conductance.iter().map(|c| 100.0 * c / total).collect();
        split = junction_power_split(ctx, &row)?;
    }
    let divider = obj(vec![
        ("split_percent", if split.is_empty() { json!([100.0]) } else { rounded(&split, 4) }),
        (
            "split_basis",
            json!(format!(
                "net real power entering each path at the divider junction at band centre ({:.4} GHz), percent of the power delivered to the junction, from the nodal solve; a negative share means that path returns power to the junction",
                ctx.f_center / 1e9
            )),
        ),
        ("split_frequency_hz", num(ctx.f_center)),
        (
            "nominal_split_percent_from_impedance",
            if nominal_split.is_empty() { json!([100.0]) } else { rounded(&nominal_split, 4) },
        ),
        ("branch_impedance_ohm", rounded(&z_branch, 4)),
        ("branch_length_mm", rounded(&row.branch_len, 6)),
    ]);
    let mut paths_out = Vec::new();
    for p in 0..row.sec_w.len() {
        let n = row.sec_w[p].len();
        let sections: Vec<Value> = (0..n)
            .map(|k| {
                obj(vec![
                    ("gap_mm", num(round(row.sec_g[p][k], 6))),
                    ("width_mm", num(round(row.sec_w[p][k], 6))),
                    ("length_mm", num(round(row.sec_len[p][k], 6))),
                ])
            })
            .collect();
        let mut resonators = Vec::new();
        for r in 0..n - 1 {
            let seg = row.tap_seg.get(&(p, r)).copied().unwrap_or(0.0);
            let (w1, w2) = (row.sec_w[p][r], row.sec_w[p][r + 1]);
            let mut item = obj(vec![
                ("length_mm", num(round(row.sec_len[p][r] + seg + row.sec_len[p][r + 1], 6))),
                ("width_mm", num(round((w1 + w2) / 2.0, 6))),
                ("half_widths_mm", json!([num(round(w1, 6)), num(round(w2, 6))])),
                ("tap_segment_mm", num(round(seg, 6))),
            ]);
            if let Some(&off) = row.tap_offset.get(&(p, r)) {
                item["tap_offset_mm"] = num(round(off, 6));
            }
            resonators.push(item);
        }
        let (deg, phase_len) = if ctx.cascade { (0.0, 0.0) } else { (row.phase_deg[p], row.phase_deg[p] / 360.0 * ctx.lam_g) };
        paths_out.push(obj(vec![
            ("index", int(p)),
            ("phase_line_deg_at_center", num(round(deg, 6))),
            ("phase_line_length_mm", num(round(phase_len, 6))),
            ("line_width_mm", num(round(ctx.w_ref, 6))),
            ("resonators", Value::Array(resonators)),
            ("sections", Value::Array(sections)),
        ]));
    }
    let mut cross_out = Vec::new();
    for (c, &(pa, ra, pb, rb)) in ctx.cross.iter().enumerate() {
        let (wc, lc) = (row.cross_w[c], row.cross_len[c]);
        let lam_c = guided_wavelength_mm(&ctx.sub, wc, ctx.f_center);
        cross_out.push(json!({
            "a": {"path": pa, "resonator": ra}, "b": {"path": pb, "resonator": rb},
            "line_length_mm": num(round(lc, 6)), "line_width_mm": num(round(wc, 6)),
            "electrical_deg_at_center": num(round(360.0 * lc / lam_c, 6)),
            "line_impedance_ohm": num(round(microstrip_static(wc * 1e-3, ctx.sub.h_m(), ctx.sub.er).0, 4)),
        }));
    }
    let margin = condition_worst[worst_index];
    let mut m = metrics(ctx, s11, s21);
    let dissipated: Vec<f64> = s11
        .iter()
        .zip(s21)
        .map(|(a, b)| {
            let (x, y) = (a.abs(), b.abs());
            1.0 - (x * x + y * y)
        })
        .collect();
    let pb = band_mask(ctx, "passbands");
    let sb = band_mask(ctx, "stopbands");
    let i0 = argmin(&ctx.f.iter().map(|f| (f - ctx.f_center).abs()).collect::<Vec<_>>());
    let pb_any = pb.iter().any(|&k| k);
    m.insert(
        "passband_max_dissipated_fraction".into(),
        if pb_any { num(nan_max(dissipated.iter().zip(&pb).filter(|&(_, &k)| k).map(|(&d, _)| d))) } else { Value::Null },
    );
    let mut ripples = Vec::new();
    for band in ctx.spec["mask"]["passbands"].as_array().into_iter().flatten() {
        let (s, e) = (band["start_hz"].as_f64().unwrap_or(0.0), band["stop_hz"].as_f64().unwrap_or(0.0));
        let inside: Vec<f64> = ctx.f.iter().zip(&group_delay).filter(|(f, _)| **f >= s && **f <= e).map(|(_, g)| *g).collect();
        if !inside.is_empty() {
            ripples.push(nan_max(inside.iter().copied()) - nan_min(inside.iter().copied()));
        }
    }
    m.insert(
        "passband_group_delay_ripple_ns".into(),
        if ripples.is_empty() { Value::Null } else { num(ripples.iter().cloned().fold(f64::NEG_INFINITY, f64::max)) },
    );
    m.insert("center_dissipated_fraction".into(), num(dissipated[i0]));
    m.insert("center_frequency_for_dissipation_hz".into(), num(ctx.f[i0]));
    let (mut cancellation, mut over_limit) = (None, None);
    if sb.iter().any(|&k| k) && nodal.contributions.len() > 1 {
        let largest: Vec<f64> = (0..ctx.f.len())
            .map(|i| nan_max(nodal.contributions.iter().map(|v| v[i].abs())))
            .collect();
        let mut limit = vec![f64::INFINITY; ctx.f.len()];
        for band in ctx.spec["mask"]["stopbands"].as_array().into_iter().flatten() {
            let (s, e) = (band["start_hz"].as_f64().unwrap_or(0.0), band["stop_hz"].as_f64().unwrap_or(0.0));
            let lim = band["max_s21_db"].as_f64().unwrap_or(0.0);
            for (i, &f) in ctx.f.iter().enumerate() {
                if f >= s && f <= e {
                    limit[i] = limit[i].min(lim);
                }
            }
        }
        let idx: Vec<usize> = (0..ctx.f.len()).filter(|&i| sb[i]).collect();
        cancellation = Some(nan_max(
            idx.iter().map(|&i| 20.0 * (npmax(largest[i], 1e-15) / npmax(s21[i].abs(), 1e-15)).log10()),
        ));
        over_limit = Some(nan_max(idx.iter().map(|&i| 20.0 * npmax(largest[i], 1e-15).log10() - limit[i])));
    }
    m.insert("stopband_cancellation_depth_db".into(), opt(cancellation));
    m.insert("stopband_strongest_path_over_limit_db".into(), opt(over_limit));
    m.insert("passband_min_path_power_share".into(), Value::Null);
    m.insert("passband_min_path_power_share_hz".into(), Value::Null);
    m.insert("passband_min_path_power_path".into(), Value::Null);
    if !ctx.cascade && pb_any {
        let fs: Vec<f64> = ctx.f.iter().zip(&pb).filter(|&(_, &k)| k).map(|(&f, _)| f).collect();
        let band_shares = path_power_shares_at(ctx, &row, &ctx.sub, &fs)?;
        let flat: Vec<f64> = band_shares.iter().flatten().copied().collect();
        let k = argmin(&flat);
        let (i_f, i_p) = (k / ctx.paths, k % ctx.paths);
        m.insert("passband_min_path_power_share".into(), num(band_shares[i_f][i_p]));
        m.insert("passband_min_path_power_share_hz".into(), num(fs[i_f]));
        m.insert("passband_min_path_power_path".into(), int(i_p));
    }
    let verdict_scope = if in_objective.is_empty() {
        format!(
            "mask verdicts are for the nominal quasi-static model of the drawn dimensions only; the {} substrate and etch corners in robustness are reported, not scored",
            ctx.corners.len()
        )
    } else {
        format!(
            "mask verdicts cover the nominal quasi-static model of the drawn dimensions and all {} listed substrate/etch corners (worst case); discontinuities, length errors and other fabrication effects are not in the corners",
            in_objective.len()
        )
    };
    let feasible = mask_fit == 0.0 && shortfall <= 1e-9 && deficit == 0.0;
    Ok(obj(vec![
        ("id", json!(cid)),
        ("source", json!(source)),
        ("label", json!(label)),
        ("fitness", num(round(fitness, 9))),
        ("feasible", json!(feasible)),
        ("mask_margin_db", num(round(margin, 6))),
        ("violations", Value::Array(violations_out)),
        ("objective", objective),
        ("divider", divider),
        ("paths", Value::Array(paths_out)),
        ("cross_couplings", Value::Array(cross_out)),
        ("design", design_from_row(ctx, &x)),
        ("frequencies_hz", Value::Array(ctx.f.iter().map(|&v| num(v)).collect())),
        ("s11_db", rounded(&s11.iter().map(|&s| db(s)).collect::<Vec<_>>(), 6)),
        ("s21_db", rounded(&s21.iter().map(|&s| db(s)).collect::<Vec<_>>(), 6)),
        ("s21_phase_deg", rounded(&s21.iter().map(|s| s.arg() * (180.0 / PI)).collect::<Vec<_>>(), 6)),
        ("group_delay_ns", rounded(&group_delay, 6)),
        ("path_contributions", Value::Array(contributions)),
        ("contribution_closure_max_abs", num(nodal.max_abs_residual)),
        ("metrics", Value::Object(m)),
        ("robustness", tolerance_report(ctx, &responses)),
        ("geometry", geometry),
        ("topology_kind", json!(if ctx.cascade { "cascade" } else { "parallel_paths" })),
        (
            "fidelity",
            obj(vec![
                ("model", json!(MODEL_ID)),
                ("full_wave_validation", json!("not_run")),
                ("neglected", json!(FIDELITY_NEGLECTED)),
                ("verdict_scope", json!(verdict_scope)),
                ("claim_limits", json!(CLAIM_LIMITS)),
                ("engine", json!(ENGINE_VERSION)),
                ("studio", json!(STUDIO_VERSION)),
                ("response_source", json!("nodal admittance solve of the drawn widths, gaps and lengths")),
            ]),
        ),
    ]))
}
