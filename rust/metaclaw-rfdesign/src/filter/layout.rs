//! Placement and drawing of one design: `_staircase`, `_placement`, `_best_placement`,
//! serpentine folding and `_geometry`.  Drawing details only; the circuit uses the same widths,
//! gaps and lengths and neglects the step, bend and junction discontinuities, as the source declares.
use super::context::{Ctx, Row, CLEARANCE_MM};
use super::model::FEED_MM;
use super::pyfmt::{num, obj, round};
use super::spec::GAP_MIN_MM;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(crate) const GEOMETRY_SCHEMA: &str = "metaclaw.filter-geometry/1.0";
const BOARD_MARGIN_MM: f64 = 2.0;
const SERPENTINE_INNER_AMPLITUDE_MM: f64 = 2.5;
const SERPENTINE_OUTER_AMPLITUDE_MM: f64 = 10.0;

#[derive(Clone, Debug)]
pub(crate) struct Stair {
    pub x: Vec<f64>,
    pub y_in: Vec<f64>,
    pub y_out: Vec<f64>,
    pub hi: f64,
    pub lo: f64,
    pub length: f64,
    pub seg_x: BTreeMap<usize, f64>,
    pub seg_y: BTreeMap<usize, f64>,
    pub y_end: f64,
    pub delta_in: f64,
    pub delta_out: f64,
    pub corner_shortfall: f64,
}

fn max3(a: f64, b: f64, c: f64) -> f64 {
    a.max(b).max(c)
}
fn min3(a: f64, b: f64, c: f64) -> f64 {
    a.min(b).min(c)
}

/// Rising staircase of coupled sections laid out without sub-gap corners.
pub(crate) fn staircase(row: &Row, p: usize, sign: f64, w_in: f64, w_out: f64) -> Stair {
    let n = row.sec_w[p].len();
    let mut x = vec![0.0];
    let mut y_in = vec![0.0];
    let mut y_out = Vec::new();
    let mut hi = f64::NEG_INFINITY;
    let mut lo = f64::INFINITY;
    let mut seg_x = BTreeMap::new();
    let mut seg_y = BTreeMap::new();
    for k in 0..n {
        let (w, g, l) = (row.sec_w[p][k], row.sec_g[p][k], row.sec_len[p][k]);
        let yo = y_in[k] + sign * (w + g);
        y_out.push(yo);
        hi = hi.max(y_in[k].max(yo) + w / 2.0);
        lo = lo.min(y_in[k].min(yo) - w / 2.0);
        let mut end = x[k] + l;
        if k < n - 1 {
            let (w_next, g_next) = (row.sec_w[p][k + 1], row.sec_g[p][k + 1]);
            let nxt = match row.tap_seg.get(&(p, k)) {
                None => {
                    let jog = max3(0.0, (w_next - w) / 2.0 - g + GAP_MIN_MM, (w - w_next) / 2.0 - g_next + GAP_MIN_MM);
                    yo + sign * jog
                }
                Some(&e) => {
                    let w_seg = (w + w_next) / 2.0;
                    let level = yo + sign * ((w_seg - w) / 2.0 - g + GAP_MIN_MM).max(0.0);
                    seg_x.insert(k, end);
                    seg_y.insert(k, level);
                    hi = hi.max(level + w_seg / 2.0);
                    lo = lo.min(level - w_seg / 2.0);
                    end += e;
                    level + sign * ((w_seg - w_next) / 2.0 - g_next + GAP_MIN_MM).max(0.0)
                }
            };
            x.push(end);
            y_in.push(nxt);
        }
    }
    let length = x[x.len() - 1] + row.sec_len[p][n - 1];
    let delta_in = -sign * ((w_in - row.sec_w[p][0]) / 2.0).max(0.0);
    let delta_out = sign * ((w_out - row.sec_w[p][n - 1]) / 2.0).max(0.0);
    let y_end = y_out[n - 1];
    let hi = max3(hi, delta_in + w_in / 2.0, y_end + delta_out + w_out / 2.0);
    let lo = min3(lo, delta_in - w_in / 2.0, y_end + delta_out - w_out / 2.0);
    Stair { x, y_in, y_out, hi, lo, length, seg_x, seg_y, y_end, delta_in, delta_out, corner_shortfall: 0.0 }
}

fn min_leg(width_mm: f64) -> f64 {
    width_mm + GAP_MIN_MM
}

/// Smallest span realizing `length` with U-legs of height in [min_leg, amplitude] at `pitch`.
fn serpentine_min_width(length: f64, pitch: f64, amplitude: f64, lead: f64, min_leg: f64) -> f64 {
    let mut folded = f64::INFINITY;
    for n in 1..=40 {
        let n2 = (2 * n) as f64;
        let cand = (lead + pitch * (2 * n + 1) as f64).max(length - n2 * amplitude.max(1e-9));
        let cand = if cand <= length - n2 * min_leg { cand } else { f64::INFINITY };
        folded = folded.min(cand);
    }
    if folded.is_finite() {
        folded.min(length)
    } else {
        length
    }
}

#[allow(clippy::too_many_arguments)]
fn take(slack: f64, lo: f64, hi: f64, leg: f64, amp: f64, pitch: f64, lead: f64) -> f64 {
    let room = hi - lo;
    let add = slack.min(room);
    let e_t = hi - (lo + add);
    let mut e_best = f64::INFINITY;
    for n in 1..=40 {
        let n2 = (2 * n) as f64;
        let e = e_t.max(n2 * leg);
        let ok = e <= n2 * amp + 1e-9 && hi - e - lead >= pitch * (2 * n + 1) as f64 - 1e-9;
        if ok {
            e_best = e_best.min(e);
        }
    }
    if e_t <= 1e-9 {
        e_best = 0.0;
    }
    let chosen = if e_best.is_finite() { (hi - e_best - lo).max(0.0).min(room) } else { 0.0 };
    if room <= 1e-12 {
        0.0
    } else {
        chosen
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Route {
    pub xa: f64,
    pub ya: f64,
    pub xb: f64,
    pub yb: f64,
    pub t1: f64,
    pub t2: f64,
    pub extra: f64,
    pub sigma: f64,
    pub toward: bool,
    #[allow(dead_code)]
    pub route_min: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct Placement {
    pub signs: Vec<i32>,
    pub shortfall: f64,
    pub rows: Vec<usize>,
    pub kind_of_row: Vec<&'static str>,
    pub stairs: Vec<Stair>,
    pub y: Vec<f64>,
    pub in_levels: Vec<f64>,
    pub y_end: Vec<f64>,
    pub yj1: f64,
    pub yj2: f64,
    pub x_j1: f64,
    pub x_j2: f64,
    pub h_in: Vec<f64>,
    pub h_out: Vec<f64>,
    pub w: Vec<f64>,
    pub serp_amp: Vec<f64>,
    pub serp_dir: Vec<i32>,
    pub s_ph: f64,
    pub jog_amp_in: Vec<f64>,
    pub jog_amp_out: Vec<f64>,
    pub c0: Vec<f64>,
    pub routes: Vec<Route>,
    pub phase_len: Vec<f64>,
}

pub(crate) fn placement(ctx: &Ctx, row: &Row, order: &[usize], signs: &[i32]) -> Placement {
    let p_count = ctx.paths;
    let clr = CLEARANCE_MM;
    let w_ref = ctx.w_ref;
    let s_ph = (2.0 * w_ref + clr).max(w_ref + clr);
    let phase_len: Vec<f64> = (0..p_count).map(|p| row.phase_deg[p].max(0.0) / 360.0 * ctx.lam_g).collect();
    let stairs: Vec<Stair> = (0..p_count)
        .map(|p| {
            let w_in = if phase_len[p] > 1e-6 { w_ref } else { row.branch_w[p] };
            staircase(row, p, f64::from(signs[p]), w_in, row.branch_w[p])
        })
        .collect();
    let rows: Vec<usize> = order.to_vec();
    let row_of = |path: usize| rows.iter().position(|&q| q == path).unwrap_or(0);
    let kind_of_row: Vec<&'static str> = (0..p_count)
        .map(|r| {
            if p_count == 1 {
                "single"
            } else if r == 0 {
                "bottom"
            } else if r == p_count - 1 {
                "top"
            } else {
                "middle"
            }
        })
        .collect();
    let mut serp_amp = Vec::new();
    let mut serp_dir = Vec::new();
    for kind in &kind_of_row {
        if *kind == "middle" {
            serp_amp.push(SERPENTINE_INNER_AMPLITUDE_MM);
            serp_dir.push(0);
        } else {
            serp_amp.push(SERPENTINE_OUTER_AMPLITUDE_MM);
            serp_dir.push(match *kind {
                "bottom" => -1,
                "top" => 1,
                _ => 0,
            });
        }
    }
    let (mut lane_up, mut lane_dn) = (Vec::new(), Vec::new());
    for r in 0..p_count {
        let st = &stairs[rows[r]];
        let in_level = st.delta_in;
        let has_phase = phase_len[rows[r]] > 1e-6;
        let mut up = in_level + if has_phase && serp_dir[r] >= 0 { serp_amp[r] + w_ref / 2.0 } else { w_ref / 2.0 };
        let mut dn = -in_level + if has_phase && serp_dir[r] <= 0 { serp_amp[r] + w_ref / 2.0 } else { w_ref / 2.0 };
        if kind_of_row[r] == "bottom" {
            up = in_level + w_ref / 2.0;
        }
        if kind_of_row[r] == "top" {
            dn = -in_level + w_ref / 2.0;
        }
        lane_up.push(st.hi.max(up) + clr);
        lane_dn.push((-st.lo).max(dn) + clr);
    }
    let mut channel = vec![0.0; p_count.saturating_sub(1)];
    for (c, &(pa, _, pb, _)) in ctx.cross.iter().enumerate() {
        let low = row_of(pa).min(row_of(pb));
        channel[low] = 2.0 * row.cross_w[c] + clr;
    }
    let mut y = vec![0.0];
    for r in 1..p_count {
        y.push(y[r - 1] + lane_up[r - 1] + channel[r - 1] + lane_dn[r]);
    }
    let in_levels: Vec<f64> = (0..p_count).map(|r| y[r] + stairs[rows[r]].delta_in).collect();
    let y_end: Vec<f64> = (0..p_count).map(|r| y[r] + stairs[rows[r]].y_end + stairs[rows[r]].delta_out).collect();
    let (yj1, yj2) = if p_count == 3 {
        (in_levels[1], y_end[1])
    } else if p_count == 2 {
        ((in_levels[0] + in_levels[1]) / 2.0, (y_end[0] + y_end[1]) / 2.0)
    } else {
        (in_levels[0], y_end[0])
    };
    let mut shortfall = 0.0;
    for stair in &stairs[..p_count] {
        shortfall += stair.corner_shortfall;
    }
    let (mut h_lo_in, mut h_hi_in, mut h_lo_out, mut h_hi_out, mut w_lo, mut w_hi) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut jog_in, mut jog_out, mut c0s) = (vec![], vec![], vec![]);
    for r in 0..p_count {
        let p = rows[r];
        let wt = row.branch_w[p];
        let s_t = (2.0 * wt + clr).max(wt + clr);
        let dy_in = (in_levels[r] - yj1).abs();
        let dy_out = (y_end[r] - yj2).abs();
        let (c0, amp_in, amp_out) = if kind_of_row[r] == "middle" {
            let other = (0..p_count).filter(|&q| q != r).map(|q| row.branch_w[rows[q]]).fold(f64::NEG_INFINITY, f64::max);
            (
                other / 2.0 + clr + wt / 2.0,
                (y[r + 1] - lane_dn[r + 1] - in_levels[r]).min(in_levels[r] - (y[r - 1] + lane_up[r - 1])) - wt / 2.0,
                (y[r + 1] - lane_dn[r + 1] - y_end[r]).min(y_end[r] - (y[r - 1] + lane_up[r - 1])) - wt / 2.0,
            )
        } else {
            (0.0, SERPENTINE_OUTER_AMPLITUDE_MM, SERPENTINE_OUTER_AMPLITUDE_MM)
        };
        let amp_in = amp_in.max(0.0);
        let amp_out = amp_out.max(0.0);
        let mut hi_in = row.branch_len[p] - dy_in;
        let mut hi_out = row.branch_len[p] - dy_out;
        shortfall += (c0 - hi_in).max(0.0) + (c0 - hi_out).max(0.0);
        hi_in = hi_in.max(c0);
        hi_out = hi_out.max(c0);
        let leg_t = min_leg(wt);
        let lo_in = if amp_in > 0.2 { serpentine_min_width(hi_in - c0, s_t, amp_in, 0.0, leg_t) + c0 } else { hi_in };
        let lo_out = if amp_out > 0.2 { serpentine_min_width(hi_out - c0, s_t, amp_out, 0.0, leg_t) + c0 } else { hi_out };
        h_lo_in.push(lo_in);
        h_hi_in.push(hi_in);
        h_lo_out.push(lo_out);
        h_hi_out.push(hi_out);
        jog_in.push(amp_in);
        jog_out.push(amp_out);
        c0s.push(c0);
        let lph = phase_len[p];
        w_lo.push(if lph > 1e-6 { serpentine_min_width(lph, s_ph, serp_amp[r], 0.0, min_leg(w_ref)) } else { 0.0 });
        w_hi.push(if lph > 1e-6 { lph } else { 0.0 });
    }
    let lo_tot: Vec<f64> = (0..p_count).map(|r| h_lo_in[r] + w_lo[r] + stairs[rows[r]].length + h_lo_out[r]).collect();
    let hi_tot: Vec<f64> = (0..p_count).map(|r| h_hi_in[r] + w_hi[r] + stairs[rows[r]].length + h_hi_out[r]).collect();
    let t = lo_tot.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    shortfall += (t - hi_tot.iter().cloned().fold(f64::INFINITY, f64::min)).max(0.0);
    let (mut h_in, mut h_out, mut w) = (vec![], vec![], vec![]);
    for r in 0..p_count {
        let p = rows[r];
        let mut slack = (t - lo_tot[r]).max(0.0);
        let add_w = take(slack, w_lo[r], w_hi[r], min_leg(w_ref), serp_amp[r], s_ph, 0.0);
        slack -= add_w;
        let leg_t = min_leg(row.branch_w[p]);
        let s_t = (2.0 * row.branch_w[p] + clr).max(row.branch_w[p] + clr);
        let add_in = take(slack, h_lo_in[r], h_hi_in[r], leg_t, jog_in[r], s_t, c0s[r]);
        slack -= add_in;
        let add_out = take(slack, h_lo_out[r], h_hi_out[r], leg_t, jog_out[r], s_t, c0s[r]);
        slack -= add_out;
        shortfall += (slack - (t - hi_tot[r]).max(0.0)).max(0.0);
        w.push(w_lo[r] + add_w);
        h_in.push(h_lo_in[r] + add_in);
        h_out.push(h_lo_out[r] + add_out);
    }
    let x_j1 = FEED_MM;
    let x_j2 = x_j1 + t;
    let core_start: Vec<f64> = (0..p_count).map(|r| x_j1 + h_in[r]).collect();
    let stair_start: Vec<f64> = (0..p_count).map(|r| core_start[r] + w[r]).collect();
    let mut routes = Vec::new();
    for (c, &(pa, ra, pb, rb)) in ctx.cross.iter().enumerate() {
        let mut ends = Vec::new();
        for (p, r) in [(pa, ra), (pb, rb)] {
            let rr = row_of(p);
            let st = &stairs[p];
            let e = row.tap_seg[&(p, r)];
            let x_tap = stair_start[rr] + st.seg_x[&r] + e / 2.0 + row.tap_offset[&(p, r)];
            let y_tap = y[rr] + st.seg_y[&r];
            ends.push((rr, x_tap, y_tap));
        }
        ends.sort_by_key(|item| item.0);
        let ((row_a, xa, ya), (_, xb, yb)) = (ends[0], ends[1]);
        let wc = row.cross_w[c];
        let t1 = y[row_a] + lane_up[row_a] + wc / 2.0;
        let t2 = t1 + wc + clr;
        let span = (xb - xa).abs();
        let route_min = span + (yb - ya);
        let mut extra = row.cross_len[c] - route_min;
        shortfall += (-extra).max(0.0);
        extra = extra.max(0.0);
        let min_detour = 2.0 * (wc + GAP_MIN_MM);
        shortfall += if extra > 1e-9 && extra < min_detour { extra.min(min_detour - extra) } else { 0.0 };
        let sigma = if xb >= xa { 1.0 } else { -1.0 };
        let (clear_lo, clear_hi) = if p_count == 3 {
            (core_start[1] + clr + wc / 2.0, x_j2 - h_out[1] - clr - wc / 2.0)
        } else {
            let wide = row.branch_w.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            (x_j1 + wide / 2.0 + clr + wc / 2.0, x_j2 - wide / 2.0 - clr - wc / 2.0)
        };
        let away_min = (xa - sigma * extra / 2.0).min(xa.min(xb));
        let away_max = (xa - sigma * extra / 2.0).max(xa.max(xb));
        let toward_turn = xa + sigma * (extra / 2.0 + span);
        let tow_min = toward_turn.min(xa.min(xb));
        let tow_max = toward_turn.max(xa.max(xb));
        let short_away = (clear_lo - away_min).max(0.0) + (away_max - clear_hi).max(0.0);
        let short_toward = (clear_lo - tow_min).max(0.0) + (tow_max - clear_hi).max(0.0);
        let toward = short_toward < short_away;
        shortfall += short_away.min(short_toward);
        routes.push(Route { xa, ya, xb, yb, t1, t2, extra, sigma, toward, route_min });
    }
    Placement {
        signs: signs.to_vec(),
        shortfall,
        rows,
        kind_of_row,
        stairs,
        y,
        in_levels,
        y_end,
        yj1,
        yj2,
        x_j1,
        x_j2,
        h_in,
        h_out,
        w,
        serp_amp,
        serp_dir,
        s_ph,
        jog_amp_in: jog_in,
        jog_amp_out: jog_out,
        c0: c0s,
        routes,
        phase_len,
    }
}

/// `_best_placement` for one design: every admissible row order, minimum shortfall (ties to the earliest).
pub(crate) fn best_placement(ctx: &Ctx, row: &Row) -> (f64, Option<Placement>) {
    if ctx.cascade {
        let st = staircase(row, 0, 1.0, ctx.w_ref, ctx.w_ref);
        return (st.corner_shortfall + cascade_cross_routes(ctx, row, &st).0, None);
    }
    let mut best: Option<(f64, Placement)> = None;
    for (i, (order, signs)) in ctx.permutations.iter().zip(&ctx.orientations).enumerate() {
        let option = placement(ctx, row, order, signs);
        let key = option.shortfall + 1e-9 * i as f64;
        let better = match &best {
            None => true,
            Some((k, _)) => key < *k,
        };
        if better {
            best = Some((key, option));
        }
    }
    let placement = best.map(|(_, p)| p);
    (placement.as_ref().map_or(0.0, |p| p.shortfall), placement)
}

/// Nested/disjoint bypasses run above the complete monotone cascade. Each endpoint lies in
/// an explicit tap segment, so a vertical tap meets no intervening strip. The requested length
/// fixes the overhead height exactly; a too-short line is rejected by a positive shortfall.
pub(crate) fn cascade_cross_routes(ctx: &Ctx, row: &Row, st: &Stair) -> (f64, Vec<Vec<(f64, f64)>>) {
    let mut order: Vec<usize> = (0..ctx.cross.len()).collect();
    order.sort_by_key(|&c| ctx.cross[c].3 - ctx.cross[c].1);
    let mut routes = vec![Vec::new(); ctx.cross.len()];
    let mut tops = vec![0.0; ctx.cross.len()];
    let mut shortfall = 0.0;
    for c in order {
        let (_, ra, _, rb) = ctx.cross[c];
        let wc = row.cross_w[c];
        let xa = FEED_MM + st.seg_x[&ra] + row.tap_seg[&(0, ra)] / 2.0 + row.tap_offset[&(0, ra)];
        let xb = FEED_MM + st.seg_x[&rb] + row.tap_seg[&(0, rb)] / 2.0 + row.tap_offset[&(0, rb)];
        let (ya, yb) = (st.seg_y[&ra], st.seg_y[&rb]);
        let mut required = st.hi + CLEARANCE_MM + wc / 2.0;
        for (d, &(_, da, _, db)) in ctx.cross.iter().enumerate() {
            if ra < da && db < rb && !routes[d].is_empty() {
                required = required.max(tops[d] + row.cross_w[d] / 2.0 + CLEARANCE_MM + wc / 2.0);
            }
        }
        let requested_top = (row.cross_len[c] - (xb - xa) + ya + yb) / 2.0;
        shortfall += 2.0 * (required - requested_top).max(0.0);
        let top = required.max(requested_top);
        tops[c] = top;
        routes[c] = vec![(xa, ya), (xa, top), (xb, top), (xb, yb)];
    }
    (shortfall, routes)
}

fn clean(points: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for &pt in points {
        if let Some(last) = out.last()
            && (pt.0 - last.0).abs() < 1e-9 && (pt.1 - last.1).abs() < 1e-9 {
                continue;
            }
        out.push(pt);
    }
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for pt in out {
        if merged.len() >= 2 {
            let (x1, y1) = merged[merged.len() - 2];
            let (x2, y2) = merged[merged.len() - 1];
            if ((x1 - x2).abs() < 1e-9 && (x2 - pt.0).abs() < 1e-9) || ((y1 - y2).abs() < 1e-9 && (y2 - pt.1).abs() < 1e-9) {
                let last = merged.len() - 1;
                merged[last] = pt;
                continue;
            }
        }
        merged.push(pt);
    }
    merged
}

/// Orthogonal centerline from (x0, y) advancing `span` with exact `length`; excess folded into U legs.
#[allow(clippy::too_many_arguments)]
fn serpentine_points(
    x0: f64,
    y: f64,
    span: f64,
    length: f64,
    pitch: f64,
    amplitude: f64,
    direction: i32,
    lead: f64,
    lead_end: f64,
    min_leg: f64,
) -> Vec<(f64, f64)> {
    let sgn = if span >= 0.0 { 1.0 } else { -1.0 };
    let span_abs = span.abs();
    let extra = length - span_abs;
    if extra <= 1e-9 {
        return vec![(x0, y), (x0 + span, y)];
    }
    let usable = span_abs - lead - lead_end;
    let mut n = ((extra / (2.0 * amplitude.max(1e-9)) - 1e-9).ceil() as i64).max(1);
    if min_leg > 0.0 {
        n = n.min(((extra / (2.0 * min_leg) + 1e-9).floor() as i64).max(1));
    }
    while pitch * (2 * n + 1) as f64 > usable + 1e-9 && n > 1 {
        n -= 1;
    }
    let a = extra / (2 * n) as f64;
    let side = (usable - (2 * n - 1) as f64 * pitch) / 2.0;
    let mut pts = vec![(x0, y)];
    let mut x = x0 + sgn * (lead + side);
    for i in 0..n {
        let d = if direction != 0 { f64::from(direction) } else if i % 2 == 0 { 1.0 } else { -1.0 };
        pts.push((x, y));
        pts.push((x, y + d * a));
        pts.push((x + sgn * pitch, y + d * a));
        pts.push((x + sgn * pitch, y));
        x += sgn * 2.0 * pitch;
    }
    pts.push((x0 + span, y));
    clean(&pts)
}

fn rect(x0: f64, x1: f64, y0: f64, y1: f64) -> Vec<[f64; 2]> {
    let (xa, xb) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    let (ya, yb) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
    vec![[xa, ya], [xb, ya], [xb, yb], [xa, yb]]
}

pub(crate) fn polyline_rects(points: &[[f64; 2]], width: f64) -> Vec<Vec<[f64; 2]>> {
    let h = width / 2.0;
    let count = points.len() - 1;
    let mut rects = Vec::new();
    for i in 0..count {
        let (a, b) = (points[i], points[i + 1]);
        let ext0 = if i > 0 { h } else { 0.0 };
        let ext1 = if i < count - 1 { h } else { 0.0 };
        if (a[1] - b[1]).abs() < 1e-12 {
            let (lo_x, hi_x) = if a[0] <= b[0] { (a[0], b[0]) } else { (b[0], a[0]) };
            let (e_lo, e_hi) = if a[0] <= b[0] { (ext0, ext1) } else { (ext1, ext0) };
            rects.push(rect(lo_x - e_lo, hi_x + e_hi, a[1] - h, a[1] + h));
        } else {
            let (lo_y, hi_y) = if a[1] <= b[1] { (a[1], b[1]) } else { (b[1], a[1]) };
            let (e_lo, e_hi) = if a[1] <= b[1] { (ext0, ext1) } else { (ext1, ext0) };
            rects.push(rect(a[0] - h, a[0] + h, lo_y - e_lo, hi_y + e_hi));
        }
    }
    rects
}

struct Element {
    id: String,
    role: &'static str,
    path: Option<usize>,
    kind: &'static str,
    width: f64,
    length: f64,
    centerline: Vec<[f64; 2]>,
}

/// `_geometry`: draw every element of one design; returns the geometry object.
pub(crate) fn geometry(ctx: &Ctx, row: &Row) -> Value {
    let mut elements: Vec<Element> = Vec::new();
    let line = |els: &mut Vec<Element>, id: String, role, path, pts: &[(f64, f64)], width: f64, length: f64| {
        els.push(Element { id, role, path, kind: "line", width, length, centerline: pts.iter().map(|&(a, b)| [a, b]).collect() });
    };
    let strip = |els: &mut Vec<Element>, id: String, path, x0: f64, x1: f64, yc: f64, width: f64, kind| {
        els.push(Element { id, role: "resonator", path: Some(path), kind, width, length: x1 - x0, centerline: vec![[x0, yc], [x1, yc]] });
    };
    type Drawn = (f64, (f64, f64), (f64, f64), f64, Vec<usize>, Vec<i32>);
    let drawn: Drawn = if ctx.cascade {
        let st = staircase(row, 0, 1.0, ctx.w_ref, ctx.w_ref);
        let xs = FEED_MM;
        let y0 = st.delta_in;
        line(&mut elements, "feed_in".into(), "feed", None, &[(0.0, y0), (xs, y0)], ctx.w_ref, FEED_MM);
        for k in 0..row.sec_w[0].len() {
            let (w, l) = (row.sec_w[0][k], row.sec_len[0][k]);
            let x0 = xs + st.x[k];
            strip(&mut elements, format!("path0.section{k}.input"), 0, x0, x0 + l, st.y_in[k], w, "coupled_strip");
            strip(&mut elements, format!("path0.section{k}.output"), 0, x0, x0 + l, st.y_out[k], w, "coupled_strip");
            if let Some(&seg) = row.tap_seg.get(&(0, k)) {
                let w_seg = (w + row.sec_w[0][k + 1]) / 2.0;
                strip(&mut elements, format!("path0.resonator{k}.tap_segment"), 0, x0 + l, x0 + l + seg, st.seg_y[&k], w_seg, "line_segment");
            }
        }
        let (cross_shortfall, routes) = cascade_cross_routes(ctx, row, &st);
        for (c, pts) in routes.iter().enumerate() {
            line(&mut elements, format!("cross{c}"), "cross_coupling", None, pts, row.cross_w[c], row.cross_len[c]);
        }
        let xe = xs + st.length;
        let ye = st.y_end + st.delta_out;
        line(&mut elements, "feed_out".into(), "feed", None, &[(xe, ye), (xe + FEED_MM, ye)], ctx.w_ref, FEED_MM);
        (st.corner_shortfall + cross_shortfall, (0.0, y0), (xe + FEED_MM, ye), xe + FEED_MM, vec![0usize], vec![1i32])
    } else {
        let (sf, lay) = best_placement(ctx, row);
        let d = lay.expect("parallel paths always have an admissible row order");
        let (xj1, xj2, yj1, yj2) = (d.x_j1, d.x_j2, d.yj1, d.yj2);
        line(&mut elements, "feed_in".into(), "feed", None, &[(0.0, yj1), (xj1, yj1)], ctx.w_ref, FEED_MM);
        line(&mut elements, "feed_out".into(), "feed", None, &[(xj2, yj2), (xj2 + FEED_MM, yj2)], ctx.w_ref, FEED_MM);
        for (r, &p) in d.rows.iter().enumerate() {
            let kind = d.kind_of_row[r];
            let (wt, lt) = (row.branch_w[p], row.branch_len[p]);
            let y_row = d.y[r];
            let y_in = d.in_levels[r];
            let (h_in, h_out, w_span) = (d.h_in[r], d.h_out[r], d.w[r]);
            let c0 = d.c0[r];
            let s_t = (2.0 * wt + CLEARANCE_MM).max(wt + CLEARANCE_MM);
            let jog_dir = match kind {
                "bottom" => -1,
                "top" => 1,
                _ => 0,
            };
            let mut pts = vec![(xj1, yj1)];
            if (y_in - yj1).abs() > 1e-9 {
                pts.push((xj1, y_in));
            }
            let run = serpentine_points(xj1, y_in, h_in, lt - (y_in - yj1).abs(), s_t, d.jog_amp_in[r], jog_dir, c0, 0.0, min_leg(wt));
            pts.extend_from_slice(&run[1..]);
            let pts = clean(&pts);
            line(&mut elements, format!("path{p}.branch_in"), "divider", Some(p), &pts, wt, lt);
            let x_core = xj1 + h_in;
            let lph = d.phase_len[p];
            if lph > 1e-6 {
                let serp = serpentine_points(x_core, y_in, w_span, lph, d.s_ph, d.serp_amp[r], d.serp_dir[r], 0.0, 0.0, min_leg(ctx.w_ref));
                line(&mut elements, format!("path{p}.phase"), "phase_line", Some(p), &serp, ctx.w_ref, lph);
            }
            let xs = x_core + w_span;
            let st = &d.stairs[p];
            let n = row.sec_w[p].len();
            for k in 0..n {
                let (w, l) = (row.sec_w[p][k], row.sec_len[p][k]);
                let x0 = xs + st.x[k];
                strip(&mut elements, format!("path{p}.section{k}.input"), p, x0, x0 + l, y_row + st.y_in[k], w, "coupled_strip");
                strip(&mut elements, format!("path{p}.section{k}.output"), p, x0, x0 + l, y_row + st.y_out[k], w, "coupled_strip");
                if k < n - 1
                    && let Some(&seg) = row.tap_seg.get(&(p, k)) {
                        let w_seg = (w + row.sec_w[p][k + 1]) / 2.0;
                        strip(&mut elements, format!("path{p}.resonator{k}.tap_segment"), p, x0 + l, x0 + l + seg, y_row + st.seg_y[&k], w_seg, "line_segment");
                    }
            }
            let xe = xs + st.length;
            let ye = d.y_end[r];
            let out_run = serpentine_points(xe, ye, h_out, lt - (ye - yj2).abs(), s_t, d.jog_amp_out[r], jog_dir, 0.0, c0, min_leg(wt));
            let mut pts = out_run.clone();
            let last = pts.len() - 1;
            pts[last] = (xe + h_out, ye);
            if (ye - yj2).abs() > 1e-9 {
                pts.push((xj2, yj2));
            }
            line(&mut elements, format!("path{p}.branch_out"), "combiner", Some(p), &clean(&pts), wt, lt);
        }
        for (c, route) in d.routes.iter().enumerate() {
            let (xa, ya, xb, yb) = (route.xa, route.ya, route.xb, route.yb);
            let (t1, t2, extra, sigma) = (route.t1, route.t2, route.extra, route.sigma);
            let pts = if extra <= 1e-9 {
                vec![(xa, ya), (xa, t2), (xb, t2), (xb, yb)]
            } else if route.toward {
                let turn = xa + sigma * (extra / 2.0 + (xb - xa).abs());
                vec![(xa, ya), (xa, t1), (turn, t1), (turn, t2), (xb, t2), (xb, yb)]
            } else {
                let turn = xa - sigma * extra / 2.0;
                vec![(xa, ya), (xa, t1), (turn, t1), (turn, t2), (xb, t2), (xb, yb)]
            };
            line(&mut elements, format!("cross{c}"), "cross_coupling", None, &clean(&pts), row.cross_w[c], row.cross_len[c]);
        }
        (sf, (0.0, yj1), (xj2 + FEED_MM, yj2), xj2 + FEED_MM, d.rows.clone(), d.signs.clone())
    };
    let (shortfall, p1, p2, right_edge, row_order, orientation) = drawn;
    let mut rects_all: Vec<(usize, Vec<[f64; 2]>)> = Vec::new();
    let mut ys = Vec::new();
    for (i, el) in elements.iter().enumerate() {
        let rects = if el.kind == "line" {
            polyline_rects(&el.centerline, el.width)
        } else {
            let (x0, yc, x1) = (el.centerline[0][0], el.centerline[0][1], el.centerline[1][0]);
            vec![rect(x0, x1, yc - el.width / 2.0, yc + el.width / 2.0)]
        };
        for r in rects {
            ys.extend(r.iter().map(|pt| pt[1]));
            rects_all.push((i, r));
        }
    }
    let y_min = ys.iter().cloned().fold(f64::INFINITY, f64::min) - BOARD_MARGIN_MM;
    let y_max = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max) + BOARD_MARGIN_MM;
    let path_value = |p: Option<usize>| p.map_or(Value::Null, |v| json!(v));
    let polygons: Vec<Value> = rects_all
        .iter()
        .map(|(i, r)| {
            let el = &elements[*i];
            obj(vec![
                ("layer", json!("top")),
                ("role", json!(el.role)),
                ("path", path_value(el.path)),
                ("element", json!(el.id)),
                ("points", Value::Array(r.iter().map(|pt| json!([num(round(pt[0], 6)), num(round(pt[1] - y_min, 6))])).collect())),
            ])
        })
        .collect();
    let elements_json: Vec<Value> = elements
        .iter()
        .map(|el| {
            obj(vec![
                ("id", json!(el.id)),
                ("role", json!(el.role)),
                ("path", path_value(el.path)),
                ("kind", json!(el.kind)),
                ("width_mm", num(el.width)),
                ("length_mm", num(el.length)),
                ("centerline", Value::Array(el.centerline.iter().map(|pt| json!([num(pt[0]), num(pt[1] - y_min)])).collect())),
            ])
        })
        .collect();
    obj(vec![
        ("schema", json!(GEOMETRY_SCHEMA)),
        ("units", json!("mm")),
        ("board", obj(vec![("width_mm", num(round(right_edge, 6))), ("height_mm", num(round(y_max - y_min, 6)))])),
        ("polygons", Value::Array(polygons)),
        (
            "ports",
            json!([
                {"name": "P1", "x": 0.0, "y": num(round(p1.1 - y_min, 6)), "width_mm": num(ctx.w_ref), "direction": "-x"},
                {"name": "P2", "x": num(round(p2.0, 6)), "y": num(round(p2.1 - y_min, 6)), "width_mm": num(ctx.w_ref), "direction": "+x"}
            ]),
        ),
        ("elements", Value::Array(elements_json)),
        ("substrate", ctx.spec["substrate"].clone()),
        ("ground", json!("continuous bottom copper under the board outline")),
        ("layout_feasible", json!(shortfall <= 1e-9)),
        ("layout_shortfall_mm", num(round(shortfall, 6))),
        ("row_order", json!(row_order)),
        ("orientation", json!(orientation)),
    ])
}
