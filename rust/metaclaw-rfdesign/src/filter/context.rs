//! `_context`, the design space and design-row decoding of `branched_studio`.
use super::network::{microstrip_static, microstrip_width_for_impedance, Sub, C0};
use super::pyfmt::{fmt_g, num, py_str};
use super::spec::{
    mapping, normalize_spec, number, tolerance_corners, R, GAP_MAX_MM, GAP_MIN_MM, WIDTH_MAX_MM, WIDTH_MIN_MM,
};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};

pub(crate) const CROSS_WIDTH_MAX_MM: f64 = 0.6;
pub(crate) const TAP_SEGMENT_MIN_MM: f64 = 1.0;
pub(crate) const TAP_SEGMENT_MAX_MM: f64 = 8.0;
pub(crate) const SECTION_LENGTH_SCALE: (f64, f64) = (0.75, 1.25);
pub(crate) const CLEARANCE_MM: f64 = 0.3;

#[derive(Clone, Debug)]
pub(crate) struct Param {
    pub name: String,
    pub lower: f64,
    pub upper: f64,
    #[allow(dead_code)]
    pub log: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Corner {
    pub label: String,
    pub er_delta: f64,
    pub h_fraction: f64,
    pub etch_mm: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RowKind {
    PassS21,
    PassS11,
    PassDissipation,
    PassGroupDelay,
    StopS21,
}

impl RowKind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            RowKind::PassS21 => "passband_s21",
            RowKind::PassS11 => "passband_s11",
            RowKind::PassDissipation => "passband_dissipation",
            RowKind::PassGroupDelay => "passband_group_delay_ripple",
            RowKind::StopS21 => "stopband_s21",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MaskRow {
    pub group: &'static str,
    pub index: usize,
    pub kind: RowKind,
    pub sel: Vec<usize>,
    pub limit: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct Ctx {
    pub spec: Value,
    pub sub: Sub,
    pub z0: f64,
    pub f: Vec<f64>,
    pub f_center: f64,
    pub w_ref: f64,
    pub lam_g: f64,
    pub lam_q: f64,
    pub cascade: bool,
    pub paths: usize,
    pub n: Vec<usize>,
    pub cross: Vec<(usize, usize, usize, usize)>,
    /// Tapped resonators in the source's insertion order, with their cross-coupling index.
    pub taps: Vec<((usize, usize), usize)>,
    pub dmode: String,
    pub pmode: String,
    pub fixed_branch_w: Option<Vec<f64>>,
    pub fixed_branch_len: Option<Vec<f64>>,
    pub fixed_phase_deg: Option<Vec<f64>>,
    pub params: Vec<Param>,
    pub index: HashMap<String, usize>,
    pub mask_rows: Vec<MaskRow>,
    pub permutations: Vec<Vec<usize>>,
    pub orientations: Vec<Vec<i32>>,
    pub robust_mode: String,
    pub corners: Vec<Corner>,
    pub min_path_fraction: Option<f64>,
}

impl Ctx {
    pub(crate) fn tap_of(&self, p: usize, r: usize) -> Option<usize> {
        self.taps.iter().find(|(k, _)| *k == (p, r)).map(|(_, c)| *c)
    }
    pub(crate) fn col(&self, x: &[f64], name: &str) -> f64 {
        x[self.index[name]]
    }
}

/// One decoded physical design (`_Batch` with a single row).
#[derive(Clone, Debug)]
pub(crate) struct Row {
    pub branch_w: Vec<f64>,
    pub branch_len: Vec<f64>,
    pub phase_deg: Vec<f64>,
    pub sec_w: Vec<Vec<f64>>,
    pub sec_g: Vec<Vec<f64>>,
    pub sec_len: Vec<Vec<f64>>,
    pub tap_seg: BTreeMap<(usize, usize), f64>,
    pub tap_offset: BTreeMap<(usize, usize), f64>,
    pub cross_w: Vec<f64>,
    pub cross_len: Vec<f64>,
    /// Width (mm) of the reference-impedance feed and phase lines (moves with etch at a corner).
    pub ref_w: f64,
    /// Per path: the source draws a phase line for every row of a batch when any row has one
    /// (`np.any(phase_len > 0)` per path); a single design or its corners decide it from the design itself.
    pub phase_lines: Option<Vec<bool>>,
}

pub(crate) fn guided_wavelength_mm(sub: &Sub, width_mm: f64, f_hz: f64) -> f64 {
    let (_, ee) = microstrip_static(width_mm * 1e-3, sub.h_m(), sub.er);
    C0 / (f_hz * ee.sqrt()) * 1e3
}

/// `np.linspace` endpoints included, then `np.unique` with the mask band edges.
fn grid(spec: &Value) -> Vec<f64> {
    let start = spec["f_start_hz"].as_f64().unwrap_or(0.0);
    let stop = spec["f_stop_hz"].as_f64().unwrap_or(0.0);
    let n = spec["points"].as_u64().unwrap_or(2) as usize;
    let div = (n - 1) as f64;
    let step = (stop - start) / div;
    let mut f: Vec<f64> = (0..n).map(|i| i as f64 * step + start).collect();
    if n > 1 {
        f[n - 1] = stop;
    }
    for key in ["passbands", "stopbands"] {
        for band in spec["mask"][key].as_array().into_iter().flatten() {
            for k in ["start_hz", "stop_hz"] {
                f.push(band[k].as_f64().unwrap_or(0.0));
            }
        }
    }
    f.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    f.dedup();
    f
}

fn mask_rows(spec: &Value, f: &[f64]) -> Vec<MaskRow> {
    let fmax = f.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let tol = 1e-6 * fmax;
    let select = |band: &Value| -> Vec<usize> {
        let (s, e) = (band["start_hz"].as_f64().unwrap_or(0.0), band["stop_hz"].as_f64().unwrap_or(0.0));
        (0..f.len()).filter(|&i| f[i] >= s - tol && f[i] <= e + tol).collect()
    };
    let mut rows = Vec::new();
    for (i, band) in spec["mask"]["passbands"].as_array().into_iter().flatten().enumerate() {
        let sel = select(band);
        let g = "passband";
        rows.push(MaskRow { group: g, index: i, kind: RowKind::PassS21, sel: sel.clone(), limit: band["min_s21_db"].as_f64().unwrap_or(0.0) });
        rows.push(MaskRow { group: g, index: i, kind: RowKind::PassS11, sel: sel.clone(), limit: band["max_s11_db"].as_f64().unwrap_or(0.0) });
        if let Some(d) = band.get("max_dissipated_fraction").and_then(Value::as_f64) {
            rows.push(MaskRow { group: g, index: i, kind: RowKind::PassDissipation, sel: sel.clone(), limit: d });
        }
        if let Some(d) = band.get("max_group_delay_ripple_ns").and_then(Value::as_f64) {
            rows.push(MaskRow { group: g, index: i, kind: RowKind::PassGroupDelay, sel: sel.clone(), limit: d });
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

fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for first in 0..n {
        for rest in permutations(n - 1) {
            let mut perm = vec![first];
            perm.extend(rest.into_iter().map(|v| if v >= first { v + 1 } else { v }));
            out.push(perm);
        }
    }
    out
}

pub(crate) fn corner_label(sub: &Sub, er_delta: f64, h_fraction: f64, etch_mm: f64) -> String {
    let mut parts = Vec::new();
    if er_delta != 0.0 {
        parts.push(format!("er {:.3} ({})", sub.er + er_delta, fmt_g(er_delta, 6, true)));
    }
    if h_fraction != 0.0 {
        parts.push(format!("h {:.4} mm ({}%)", sub.h_mm * (1.0 + h_fraction), fmt_g(100.0 * h_fraction, 3, true)));
    }
    if etch_mm != 0.0 {
        let um = fmt_g(etch_mm.abs() * 1e3, 6, false);
        parts.push(if etch_mm > 0.0 {
            format!("under-etch: widths +{um} um, gaps -{um} um")
        } else {
            format!("over-etch: widths -{um} um, gaps +{um} um")
        });
    }
    if parts.is_empty() {
        "zero-size corner (nominal dimensions)".into()
    } else {
        parts.join(" & ")
    }
}

fn corners_from_spec(spec: &Value, sub: &Sub) -> Vec<Corner> {
    let raw = match spec.get("robustness").and_then(|r| r.get("corners")).and_then(Value::as_array) {
        Some(items) if !items.is_empty() => items.clone(),
        _ => tolerance_corners(false),
    };
    raw.iter()
        .map(|item| {
            let g = |k: &str| item[k].as_f64().unwrap_or(0.0);
            let label = item.get("label").and_then(Value::as_str).filter(|s| !s.is_empty()).map_or_else(
                || corner_label(sub, g("er_delta"), g("h_fraction"), g("etch_mm")),
                str::to_string,
            );
            Corner { label, er_delta: g("er_delta"), h_fraction: g("h_fraction"), etch_mm: g("etch_mm") }
        })
        .collect()
}

pub(crate) fn sub_from_spec(spec: &Value) -> Sub {
    let s = &spec["substrate"];
    let g = |k: &str| s[k].as_f64().unwrap_or(0.0);
    Sub { er: g("er"), h_mm: g("h_mm"), tan_d: g("tan_d"), t_um: g("t_um"), sigma: s["sigma_s_per_m"].as_f64().unwrap_or(5.8e7) }
}

/// `_context(spec)`: normalized spec, reference line, design parameters, grid, mask rows and corners.
pub(crate) fn context(spec: &Value) -> R<Ctx> {
    let spec = normalize_spec(spec)?;
    let sub = sub_from_spec(&spec);
    let z0 = spec["z0_ohm"].as_f64().unwrap_or(50.0);
    let topo = spec["topology"].clone();
    let passbands = spec["mask"]["passbands"].as_array().cloned().unwrap_or_default();
    let width = |b: &Value| b["stop_hz"].as_f64().unwrap_or(0.0) - b["start_hz"].as_f64().unwrap_or(0.0);
    let mut band = &passbands[0];
    for b in &passbands[1..] {
        if width(b) > width(band) {
            band = b;
        }
    }
    let f_center = (band["start_hz"].as_f64().unwrap_or(0.0) * band["stop_hz"].as_f64().unwrap_or(0.0)).sqrt();
    let w_ref = microstrip_width_for_impedance(z0, sub.h_m(), sub.er)
        .map_err(|_| "the reference impedance is not realizable on this substrate".to_string())?
        * 1e3;
    if !(WIDTH_MIN_MM..=WIDTH_MAX_MM).contains(&w_ref) {
        return Err(format!(
            "the {} ohm feed width {:.3} mm is outside the 0.15-3.0 mm bounds",
            fmt_g(z0, 6, false),
            w_ref
        ));
    }
    let lam_g = guided_wavelength_mm(&sub, w_ref, f_center);
    let lam_q = lam_g / 4.0;
    let cascade = topo["kind"] == "cascade";
    let paths = topo["paths"].as_u64().unwrap_or(1) as usize;
    let n: Vec<usize> =
        topo["resonators_per_path"].as_array().into_iter().flatten().map(|v| v.as_u64().unwrap_or(1) as usize).collect();
    let mut cross = Vec::new();
    for c in topo["cross_couplings"].as_array().into_iter().flatten() {
        let g = |e: &str, k: &str| c[e][k].as_u64().unwrap_or(0) as usize;
        cross.push((g("a", "path"), g("a", "resonator"), g("b", "path"), g("b", "resonator")));
    }
    let mut taps: Vec<((usize, usize), usize)> = Vec::new();
    for (i, &(pa, ra, pb, rb)) in cross.iter().enumerate() {
        for key in [(pa, ra), (pb, rb)] {
            if let Some(slot) = taps.iter_mut().find(|(k, _)| *k == key) {
                slot.1 = i;
            } else {
                taps.push((key, i));
            }
        }
    }
    let dmode = topo["divider"]["mode"].as_str().unwrap_or("free").to_string();
    let pmode = topo["phase"]["mode"].as_str().unwrap_or("free").to_string();
    let (mut fixed_w, mut fixed_len, mut fixed_deg) = (None, None, None);
    if !cascade && dmode != "free" {
        let fractions: Vec<f64> = if dmode == "equal" {
            vec![1.0 / paths as f64; paths]
        } else {
            topo["divider"]["split_percent"].as_array().into_iter().flatten().map(|v| v.as_f64().unwrap_or(0.0) / 100.0).collect()
        };
        let mut widths = Vec::new();
        for p in fractions {
            let z = z0 / p.sqrt();
            let w = microstrip_width_for_impedance(z, sub.h_m(), sub.er)
                .map_err(|_| "a fixed branch impedance is outside the realizable width range".to_string())?;
            widths.push(w * 1e3);
        }
        let lo = widths.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = widths.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if lo < WIDTH_MIN_MM || hi > WIDTH_MAX_MM {
            return Err("the fixed/equal split needs branch widths outside 0.15-3.0 mm".into());
        }
        fixed_len = Some(widths.iter().map(|&w| guided_wavelength_mm(&sub, w, f_center) / 4.0).collect());
        fixed_w = Some(widths);
    }
    if !cascade && pmode != "free" {
        fixed_deg = Some(if pmode == "zero" {
            vec![0.0; paths]
        } else {
            topo["phase"]["deg"].as_array().into_iter().flatten().map(|v| v.as_f64().unwrap_or(0.0)).collect()
        });
    }
    let (lmin, lmax) = (SECTION_LENGTH_SCALE.0 * lam_q, SECTION_LENGTH_SCALE.1 * lam_q);
    let gap_max = GAP_MAX_MM.min(10.0 * sub.h_mm);
    let mut params = Vec::new();
    let mut push = |name: String, lower: f64, upper: f64, log: bool| params.push(Param { name, lower, upper, log });
    let tapped = |p: usize, r: usize| taps.iter().any(|(k, _)| *k == (p, r));
    if cascade {
        for k in 0..=n[0] {
            push(format!("section{k}.width_mm"), WIDTH_MIN_MM, WIDTH_MAX_MM, true);
            push(format!("section{k}.gap_mm"), GAP_MIN_MM, gap_max, true);
            push(format!("section{k}.length_mm"), lmin, lmax, false);
        }
        for r in 0..n[0] {
            if tapped(0, r) {
                push(format!("path0.resonator{r}.tap_segment_mm"), TAP_SEGMENT_MIN_MM, TAP_SEGMENT_MAX_MM, false);
                push(format!("path0.resonator{r}.tap_fraction"), -1.0, 1.0, false);
            }
        }
        for c in 0..cross.len() {
            push(format!("cross{c}.line_width_mm"), WIDTH_MIN_MM, CROSS_WIDTH_MAX_MM, true);
            push(format!("cross{c}.line_length_mm"), 5.0, 2.0 * lam_g, false);
        }
    } else {
        for (p, &np) in n[..paths].iter().enumerate() {
            if dmode == "free" {
                push(format!("path{p}.branch_width_mm"), WIDTH_MIN_MM, WIDTH_MAX_MM, true);
                push(format!("path{p}.branch_length_mm"), lmin, lmax, false);
            }
            if pmode == "free" {
                push(format!("path{p}.phase_deg"), 0.0, 360.0, false);
            }
            for k in 0..=np {
                push(format!("path{p}.section{k}.width_mm"), WIDTH_MIN_MM, WIDTH_MAX_MM, true);
                push(format!("path{p}.section{k}.gap_mm"), GAP_MIN_MM, gap_max, true);
                push(format!("path{p}.section{k}.length_mm"), lmin, lmax, false);
            }
            for r in 0..np {
                if tapped(p, r) {
                    push(format!("path{p}.resonator{r}.tap_segment_mm"), TAP_SEGMENT_MIN_MM, TAP_SEGMENT_MAX_MM, false);
                    push(format!("path{p}.resonator{r}.tap_fraction"), -1.0, 1.0, false);
                }
            }
        }
        for c in 0..cross.len() {
            push(format!("cross{c}.line_width_mm"), WIDTH_MIN_MM, CROSS_WIDTH_MAX_MM, true);
            push(format!("cross{c}.line_length_mm"), 5.0, lam_g, false);
        }
    }
    let index = params.iter().enumerate().map(|(i, p)| (p.name.clone(), i)).collect();
    let f = grid(&spec);
    let rows = mask_rows(&spec, &f);
    let (mut perms, mut orients) = (Vec::new(), Vec::new());
    if !cascade {
        for perm in permutations(paths) {
            let row_of = |path: usize| perm.iter().position(|&q| q == path).unwrap_or(0) as i64;
            if cross.iter().any(|&(pa, _, pb, _)| (row_of(pa) - row_of(pb)).abs() != 1) {
                continue;
            }
            perms.push(perm);
            orients.push(vec![1; paths]);
        }
        if perms.is_empty() {
            return Err("the cross couplings cannot all join adjacent rows; couple neighbouring paths only".into());
        }
    }
    let robust_mode = spec
        .get("robustness")
        .filter(|r| r.is_object())
        .and_then(|r| r.get("mode"))
        .and_then(Value::as_str)
        .unwrap_or("nominal")
        .to_string();
    let corners = corners_from_spec(&spec, &sub);
    let min_path_fraction = topo.get("min_path_power_fraction").and_then(Value::as_f64);
    Ok(Ctx {
        spec,
        sub,
        z0,
        f,
        f_center,
        w_ref,
        lam_g,
        lam_q,
        cascade,
        paths,
        n,
        cross,
        taps,
        dmode,
        pmode,
        fixed_branch_w: fixed_w,
        fixed_branch_len: fixed_len,
        fixed_phase_deg: fixed_deg,
        params,
        index,
        mask_rows: rows,
        permutations: perms,
        orientations: orients,
        robust_mode,
        corners,
        min_path_fraction,
    })
}

pub(crate) fn tap_limit(segment_mm: f64, line_width_mm: f64) -> f64 {
    (segment_mm / 2.0 - line_width_mm / 2.0 - CLEARANCE_MM).max(0.0)
}

/// `_design_from_row`: named physical parameters, tap fractions replaced by tap offsets (mm), sorted.
pub(crate) fn design_from_row(ctx: &Ctx, x: &[f64]) -> Value {
    let mut design: BTreeMap<String, f64> = BTreeMap::new();
    for (param, &value) in ctx.params.iter().zip(x) {
        if param.name.ends_with(".tap_fraction") {
            continue;
        }
        design.insert(param.name.clone(), value);
    }
    for &((p, r), c) in &ctx.taps {
        let seg = ctx.col(x, &format!("path{p}.resonator{r}.tap_segment_mm"));
        let frac = ctx.col(x, &format!("path{p}.resonator{r}.tap_fraction"));
        let wc = ctx.col(x, &format!("cross{c}.line_width_mm"));
        design.insert(format!("path{p}.resonator{r}.tap_offset_mm"), frac * tap_limit(seg, wc));
    }
    Value::Object(design.into_iter().map(|(k, v)| (k, num(v))).collect::<Map<String, Value>>())
}

/// `_row_from_design`: validate a named physical design against this topology and its bounds.
pub(crate) fn row_from_design(ctx: &Ctx, design: &Value) -> R<Vec<f64>> {
    let design = mapping(Some(design), "design")?;
    let mut expected: Vec<String> =
        ctx.params.iter().filter(|p| !p.name.ends_with(".tap_fraction")).map(|p| p.name.clone()).collect();
    for &((p, r), _) in &ctx.taps {
        expected.push(format!("path{p}.resonator{r}.tap_offset_mm"));
    }
    expected.sort();
    expected.dedup();
    let missing: Vec<&String> = expected.iter().filter(|k| !design.contains_key(*k)).collect();
    let mut unknown: Vec<&String> = design.keys().filter(|k| !expected.contains(*k)).collect();
    unknown.sort();
    if !missing.is_empty() {
        let shown: Vec<&str> = missing.iter().take(6).map(|s| s.as_str()).collect();
        return Err(format!(
            "design is missing: {}{}",
            shown.join(", "),
            if missing.len() > 6 { " ..." } else { "" }
        ));
    }
    if !unknown.is_empty() {
        let shown: Vec<&str> = unknown.iter().take(6).map(|s| s.as_str()).collect();
        return Err(format!("design has parameters this topology does not use: {}", shown.join(", ")));
    }
    let mut x = vec![0.0; ctx.params.len()];
    for (i, param) in ctx.params.iter().enumerate() {
        if param.name.ends_with(".tap_fraction") {
            continue;
        }
        let value = number(design.get(&param.name), &format!("design.{}", param.name), None, None)?;
        let tol = 1e-9 * 1f64.max(param.upper.abs());
        if value < param.lower - tol || value > param.upper + tol {
            return Err(format!(
                "design.{}={} is outside [{}, {}]",
                param.name,
                fmt_g(value, 6, false),
                fmt_g(param.lower, 6, false),
                fmt_g(param.upper, 6, false)
            ));
        }
        x[i] = value.max(param.lower).min(param.upper);
    }
    for &((p, r), c) in &ctx.taps {
        let seg = ctx.col(&x, &format!("path{p}.resonator{r}.tap_segment_mm"));
        let wc = ctx.col(&x, &format!("cross{c}.line_width_mm"));
        let limit = tap_limit(seg, wc);
        let name = format!("path{p}.resonator{r}.tap_offset_mm");
        let offset = number(design.get(&name), &format!("design.{name}"), None, None)?;
        if offset.abs() > limit + 1e-9 {
            return Err(format!("design.{name} must be within +-{limit:.3} mm"));
        }
        x[ctx.index[&format!("path{p}.resonator{r}.tap_fraction")]] =
            if limit <= 0.0 {
                0.0
            } else {
                // A non-finite fraction stays on the upper bound.
                let fraction = offset / limit;
                if fraction.is_nan() { 1.0 } else { fraction.clamp(-1.0, 1.0) }
            };
    }
    Ok(x)
}

/// `_decode` of one physical row (nominal substrate and widths).
pub(crate) fn decode(ctx: &Ctx, x: &[f64]) -> Row {
    let col = |name: String| x[ctx.index[&name]];
    if ctx.cascade {
        let n = ctx.n[0] + 1;
        let mut row = Row {
            branch_w: vec![],
            branch_len: vec![],
            phase_deg: vec![],
            sec_w: vec![(0..n).map(|k| col(format!("section{k}.width_mm"))).collect()],
            sec_g: vec![(0..n).map(|k| col(format!("section{k}.gap_mm"))).collect()],
            sec_len: vec![(0..n).map(|k| col(format!("section{k}.length_mm"))).collect()],
            tap_seg: BTreeMap::new(),
            tap_offset: BTreeMap::new(),
            cross_w: (0..ctx.cross.len()).map(|c| col(format!("cross{c}.line_width_mm"))).collect(),
            cross_len: (0..ctx.cross.len()).map(|c| col(format!("cross{c}.line_length_mm"))).collect(),
            ref_w: ctx.w_ref,
            phase_lines: None,
        };
        for &((p, r), c) in &ctx.taps {
            let seg = col(format!("path{p}.resonator{r}.tap_segment_mm"));
            row.tap_seg.insert((p, r), seg);
            row.tap_offset.insert((p, r), col(format!("path{p}.resonator{r}.tap_fraction")) * tap_limit(seg, row.cross_w[c]));
        }
        return row;
    }
    let mut row = Row {
        branch_w: vec![],
        branch_len: vec![],
        phase_deg: vec![],
        sec_w: vec![],
        sec_g: vec![],
        sec_len: vec![],
        tap_seg: BTreeMap::new(),
        tap_offset: BTreeMap::new(),
        cross_w: (0..ctx.cross.len()).map(|c| col(format!("cross{c}.line_width_mm"))).collect(),
        cross_len: (0..ctx.cross.len()).map(|c| col(format!("cross{c}.line_length_mm"))).collect(),
        ref_w: ctx.w_ref,
        phase_lines: None,
    };
    for p in 0..ctx.paths {
        if ctx.dmode == "free" {
            row.branch_w.push(col(format!("path{p}.branch_width_mm")));
            row.branch_len.push(col(format!("path{p}.branch_length_mm")));
        } else {
            row.branch_w.push(ctx.fixed_branch_w.as_ref().map_or(0.0, |v| v[p]));
            row.branch_len.push(ctx.fixed_branch_len.as_ref().map_or(0.0, |v| v[p]));
        }
        row.phase_deg.push(if ctx.pmode == "free" {
            col(format!("path{p}.phase_deg"))
        } else {
            ctx.fixed_phase_deg.as_ref().map_or(0.0, |v| v[p])
        });
        let n = ctx.n[p] + 1;
        row.sec_w.push((0..n).map(|k| col(format!("path{p}.section{k}.width_mm"))).collect());
        row.sec_g.push((0..n).map(|k| col(format!("path{p}.section{k}.gap_mm"))).collect());
        row.sec_len.push((0..n).map(|k| col(format!("path{p}.section{k}.length_mm"))).collect());
    }
    for &((p, r), c) in &ctx.taps {
        let seg = col(format!("path{p}.resonator{r}.tap_segment_mm"));
        row.tap_seg.insert((p, r), seg);
        row.tap_offset.insert((p, r), col(format!("path{p}.resonator{r}.tap_fraction")) * tap_limit(seg, row.cross_w[c]));
    }
    row
}

/// `_perturbed_rows` for one corner: widths +etch (feed and phase lines included), gaps -etch,
/// lengths, tap segments and tap offsets held; er and h stepped.
pub(crate) fn perturbed(ctx: &Ctx, row: &Row, corner: &Corner) -> (Row, Sub) {
    let e = corner.etch_mm;
    let mut out = row.clone();
    out.branch_w = row.branch_w.iter().map(|w| w + e).collect();
    out.sec_w = row.sec_w.iter().map(|ws| ws.iter().map(|w| w + e).collect()).collect();
    out.sec_g = row.sec_g.iter().map(|gs| gs.iter().map(|g| g - e).collect()).collect();
    out.cross_w = row.cross_w.iter().map(|w| w + e).collect();
    out.ref_w = row.ref_w + e;
    let sub = Sub { er: ctx.sub.er + corner.er_delta, h_mm: ctx.sub.h_mm * (1.0 + corner.h_fraction), ..ctx.sub };
    (out, sub)
}

#[allow(dead_code)]
pub(crate) fn describe_value(v: &Value) -> String {
    py_str(v)
}
