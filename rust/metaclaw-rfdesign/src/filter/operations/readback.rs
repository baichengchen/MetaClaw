//! `read_candidate_geometry`: the physical design of an exported candidate reconstructed from its
//! CAD copper alone (YAML polygons or DXF polylines), redrawn and checked against the file.  The
//! candidate's stored design, seed data and responses are never used to form the design.
use super::super::context::{
    context, decode, row_from_design, tap_limit, Ctx, CROSS_WIDTH_MAX_MM, SECTION_LENGTH_SCALE, TAP_SEGMENT_MAX_MM,
    TAP_SEGMENT_MIN_MM,
};
use super::super::layout::{geometry, GEOMETRY_SCHEMA};
use super::super::pyfmt::{fmt_g, int, num, obj, round};
use super::super::spec::{normalize_spec, GAP_MAX_MM, GAP_MIN_MM, WIDTH_MAX_MM, WIDTH_MIN_MM};
use super::py::{
    exp, fixed, float_of, get, index, int_of, iterate, length, py_max, py_min, repr, splitlines, strip, truthy, type_name,
    utf8, R,
};
use super::yaml::loads;
use serde_json::{json, Map, Value};
use std::cmp::Ordering;
use std::collections::BTreeMap;

pub(super) const READBACK_SCHEMA: &str = "metaclaw.filter-studio.readback/1";
pub(super) const READBACK_SNAP_MM: f64 = 2e-5;
pub(super) const READBACK_POLYGON_TOL_MM: f64 = 2e-5;
const GEOMETRY_ROLES: [&str; 6] = ["feed", "divider", "phase_line", "resonator", "cross_coupling", "combiner"];
const SOURCE: &str = "copper polygons and the spec's stackup/ports/grid/topology only; the candidate's design record, \
seed data and stored responses were not read (design_record_max_diff_mm is a diagnostic computed afterwards)";
const TOL: f64 = 1e-4;

/// `_Rect`: one axis-aligned copper rectangle.
#[derive(Clone, Debug)]
struct Rect {
    role: String,
    path: Option<i64>,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}

impl Rect {
    fn w(&self) -> f64 {
        self.x1 - self.x0
    }
    fn h(&self) -> f64 {
        self.y1 - self.y0
    }
    fn yc(&self) -> f64 {
        (self.y0 + self.y1) / 2.0
    }
    fn xc(&self) -> f64 {
        (self.x0 + self.x1) / 2.0
    }
    fn overlap(&self, other: &Rect) -> f64 {
        let dx = py_min(self.x1, other.x1) - py_max(self.x0, other.x0);
        let dy = py_min(self.y1, other.y1) - py_max(self.y0, other.y0);
        if dx > 1e-9 && dy > 1e-9 {
            dx * dy
        } else {
            0.0
        }
    }
}

/// One DXF polyline: role, path and float points.
type DxfPolyline = (String, Option<i64>, Vec<(f64, f64)>);

/// Copper polygons as read: decoded YAML values, or DXF polylines (role, path, float points).
enum Polygons {
    Values(Vec<Value>),
    Dxf(Vec<DxfPolyline>),
}

/// `sorted({round(v, 9) for v in values})`.
fn distinct_sorted(values: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for &v in values {
        let v = round(v, 9);
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    out
}

fn rect(i: usize, role: String, path: Option<i64>, xs: &[f64], ys: &[f64]) -> R<Rect> {
    let (xs, ys) = (distinct_sorted(xs), distinct_sorted(ys));
    if xs.len() != 2 || ys.len() != 2 {
        return Err(format!("polygon {i} is not an axis-aligned rectangle"));
    }
    Ok(Rect { role, path, x0: xs[0], x1: xs[1], y0: ys[0], y1: ys[1] })
}

/// `_rects_from_polygons(polygons)`.
fn rects_of(polygons: &Polygons) -> R<Vec<Rect>> {
    let mut rects = Vec::new();
    match polygons {
        Polygons::Values(items) => {
            for (i, poly) in items.iter().enumerate() {
                let role = get(poly, "role")?.cloned().unwrap_or(Value::Null);
                let role = match role {
                    Value::String(s) if GEOMETRY_ROLES.contains(&s.as_str()) => s,
                    other => return Err(format!("polygon {i} has an unknown role {}", repr(&other))),
                };
                let pts = match get(poly, "points")? {
                    Some(v @ (Value::Array(_) | Value::String(_))) if length(v)? == 4 => iterate(v)?,
                    _ => return Err(format!("polygon {i} is not a four-point rectangle")),
                };
                let mut xs = Vec::with_capacity(4);
                for p in &pts {
                    xs.push(float_of(&index(p, 0)?)?);
                }
                let mut ys = Vec::with_capacity(4);
                for p in &pts {
                    ys.push(float_of(&index(p, 1)?)?);
                }
                let (xs_d, ys_d) = (distinct_sorted(&xs), distinct_sorted(&ys));
                if xs_d.len() != 2 || ys_d.len() != 2 {
                    return Err(format!("polygon {i} is not an axis-aligned rectangle"));
                }
                let path = match get(poly, "path")? {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(int_of(v)?),
                };
                rects.push(Rect { role, path, x0: xs_d[0], x1: xs_d[1], y0: ys_d[0], y1: ys_d[1] });
            }
        }
        Polygons::Dxf(items) => {
            for (i, (role, path, points)) in items.iter().enumerate() {
                if points.len() != 4 {
                    return Err(format!("polygon {i} is not a four-point rectangle"));
                }
                let xs: Vec<f64> = points.iter().map(|p| p.0).collect();
                let ys: Vec<f64> = points.iter().map(|p| p.1).collect();
                rects.push(rect(i, role.clone(), *path, &xs, &ys)?);
            }
        }
    }
    Ok(rects)
}

/// `_chains_in_file_order`: consecutive overlapping rectangles form one drawn polyline.
fn chains_in_file_order(rects: &[Rect]) -> Vec<Vec<Rect>> {
    let mut chains: Vec<Vec<Rect>> = Vec::new();
    for r in rects {
        if let Some(chain) = chains.last_mut()
            && chain.last().is_some_and(|last| last.overlap(r) > 0.0) {
                chain.push(r.clone());
                continue;
            }
        chains.push(vec![r.clone()]);
    }
    chains
}

/// `_chain_centerline`: centerline vertices of one orthogonal polyline from its segment rectangles.
fn chain_centerline(rects: &[Rect], expected_width: Option<f64>) -> R<Vec<(f64, f64)>> {
    let n = rects.len();
    if n == 0 {
        return Err("a drawn line has no copper".into());
    }
    if n == 1 {
        let r = &rects[0];
        let horizontal = match expected_width {
            Some(ew) => {
                let (dh, dw) = ((r.h() - ew).abs(), (r.w() - ew).abs());
                if dh <= TOL && dw > TOL {
                    true
                } else if dw <= TOL && dh > TOL {
                    false
                } else if dw <= TOL && dh <= TOL {
                    r.w() >= r.h()
                } else {
                    return Err(format!(
                        "a drawn line has width {} mm instead of {} mm",
                        fixed(py_min(r.w(), r.h()), 4),
                        fixed(ew, 4)
                    ));
                }
            }
            None => r.w() >= r.h(),
        };
        return Ok(if horizontal { vec![(r.x0, r.yc()), (r.x1, r.yc())] } else { vec![(r.xc(), r.y0), (r.xc(), r.y1)] });
    }
    for pair in rects.windows(2) {
        if pair[0].overlap(&pair[1]) <= 0.0 {
            return Err("a drawn line's copper is not a connected chain in file order".into());
        }
    }
    for i in 0..n {
        for j in i + 2..n {
            if rects[i].overlap(&rects[j]) > 0.0 {
                return Err("a drawn line's copper folds onto itself (the signature of a layout-infeasible export)".into());
            }
        }
    }
    let elongation = |r: &Rect| (r.w() - r.h()).abs();
    let mut reference = 0;
    for i in 1..n {
        if elongation(&rects[i]) > elongation(&rects[reference]) {
            reference = i;
        }
    }
    let ref_horizontal = rects[reference].w() > rects[reference].h();
    let width = py_min(rects[reference].w(), rects[reference].h());
    let horizontal: Vec<bool> = (0..n)
        .map(|i| if (i as i64 - reference as i64).rem_euclid(2) == 0 { ref_horizontal } else { !ref_horizontal })
        .collect();
    let corners: Vec<(f64, f64)> = (0..n - 1)
        .map(|i| {
            let (a, b) = (&rects[i], &rects[i + 1]);
            if horizontal[i] {
                (b.xc(), a.yc())
            } else {
                (a.xc(), b.yc())
            }
        })
        .collect();
    // An end rectangle spans from its free end to exactly half a width beyond the corner vertex.
    let free_end = |r: &Rect, corner: (f64, f64), is_horizontal: bool| -> R<(f64, f64)> {
        if is_horizontal {
            if (r.x1 - (corner.0 + width / 2.0)).abs() <= TOL {
                return Ok((r.x0, r.yc()));
            }
            if (r.x0 - (corner.0 - width / 2.0)).abs() <= TOL {
                return Ok((r.x1, r.yc()));
            }
        } else {
            if (r.y1 - (corner.1 + width / 2.0)).abs() <= TOL {
                return Ok((r.xc(), r.y0));
            }
            if (r.y0 - (corner.1 - width / 2.0)).abs() <= TOL {
                return Ok((r.xc(), r.y1));
            }
        }
        Err("a drawn line's end rectangle does not meet its corner with a half-width extension".into())
    };
    let start = free_end(&rects[0], corners[0], horizontal[0])?;
    let end = free_end(&rects[n - 1], corners[n - 2], horizontal[n - 1])?;
    let mut out = vec![start];
    out.extend(corners);
    out.push(end);
    Ok(out)
}

/// `_chain_width_and_length`: strip width and reconstructed centerline length of one polyline.
fn chain_width_and_length(rects: &[Rect], expected_width: Option<f64>) -> R<(f64, f64)> {
    if rects.is_empty() {
        return Err("a drawn line has no copper".into());
    }
    let points = chain_centerline(rects, expected_width)?;
    let width = if rects.len() == 1 {
        let r = &rects[0];
        if (points[0].1 - points[1].1).abs() < 1e-12 {
            r.h()
        } else {
            r.w()
        }
    } else {
        let mut best = &rects[0];
        for r in &rects[1..] {
            if (r.w() - r.h()).abs() > (best.w() - best.h()).abs() {
                best = r;
            }
        }
        py_min(best.w(), best.h())
    };
    let mut length = 0.0;
    for pair in points.windows(2) {
        length += (pair[1].0 - pair[0].0).abs() + (pair[1].1 - pair[0].1).abs();
    }
    Ok((width, length))
}

/// `_snap`: a read-back value onto its design bound when it misses by no more than CAD rounding.
fn snap(value: f64, lo: f64, hi: f64, name: &str) -> R<f64> {
    if value < lo - READBACK_SNAP_MM || value > hi + READBACK_SNAP_MM {
        return Err(format!(
            "read-back {name}={} is outside its design bounds [{}, {}]",
            fixed(value, 6),
            fmt_g(lo, 6, false),
            fmt_g(hi, 6, false)
        ));
    }
    Ok(py_min(py_max(value, lo), hi))
}

type Section = (f64, f64, f64, f64);

/// `strips_and_taps`: coupled sections as `(x0, x1, width, gap)` sorted by x, and the leftover rectangles.
fn strips_and_taps(group: &[&Rect]) -> (Vec<Section>, Vec<Rect>) {
    let mut used = vec![false; group.len()];
    let mut sections: Vec<Section> = Vec::new();
    for i in 0..group.len() {
        if used[i] {
            continue;
        }
        let a = group[i];
        for j in i + 1..group.len() {
            let b = group[j];
            if !used[j] && (a.x0 - b.x0).abs() <= TOL && (a.x1 - b.x1).abs() <= TOL && (a.h() - b.h()).abs() <= TOL {
                used[i] = true;
                used[j] = true;
                sections.push((a.x0, a.x1, (a.h() + b.h()) / 2.0, (a.yc() - b.yc()).abs() - (a.h() + b.h()) / 2.0));
                break;
            }
        }
    }
    let taps = group.iter().zip(&used).filter(|(_, u)| !**u).map(|(r, _)| (*r).clone()).collect();
    sections.sort_by(|a, b| {
        let key = |s: &Section| [s.0, s.1, s.2, s.3];
        let (ka, kb) = (key(a), key(b));
        for k in 0..4 {
            match ka[k].partial_cmp(&kb[k]) {
                Some(Ordering::Equal) | None => continue,
                Some(o) => return o,
            }
        }
        Ordering::Equal
    });
    (sections, taps)
}

/// `_design_from_rects`: physical design parameters of a drawn layout from its copper alone.
fn design_from_rects(ctx: &Ctx, rects: &[Rect]) -> R<BTreeMap<String, f64>> {
    let by_role = |role: &str| -> Vec<&Rect> { rects.iter().filter(|r| r.role == role).collect() };
    let on_path = |role: &str, p: usize| -> Vec<Rect> {
        rects.iter().filter(|r| r.role == role && r.path == Some(p as i64)).cloned().collect()
    };
    let (lmin, lmax) = (SECTION_LENGTH_SCALE.0 * ctx.lam_q, SECTION_LENGTH_SCALE.1 * ctx.lam_q);
    let gap_max = py_min(GAP_MAX_MM, 10.0 * ctx.sub.h_mm);
    let mut design: BTreeMap<String, f64> = BTreeMap::new();
    let put_sections = |design: &mut BTreeMap<String, f64>, prefix: &str, sections: &[Section]| -> R<()> {
        for (k, &(x0, x1, w, g)) in sections.iter().enumerate() {
            for (name, value, lo, hi) in [
                (format!("{prefix}section{k}.width_mm"), w, WIDTH_MIN_MM, WIDTH_MAX_MM),
                (format!("{prefix}section{k}.gap_mm"), g, GAP_MIN_MM, gap_max),
                (format!("{prefix}section{k}.length_mm"), x1 - x0, lmin, lmax),
            ] {
                let v = snap(value, lo, hi, &name)?;
                design.insert(name, v);
            }
        }
        Ok(())
    };
    if ctx.cascade {
        let (sections, taps) = strips_and_taps(&by_role("resonator"));
        if !taps.is_empty() || sections.len() != ctx.n[0] + 1 {
            return Err(format!(
                "expected {} coupled sections for this cascade, found {}",
                ctx.n[0] + 1,
                sections.len()
            ));
        }
        put_sections(&mut design, "", &sections)?;
        return Ok(design);
    }
    let feeds = by_role("feed");
    if feeds.len() != 2 {
        return Err("expected exactly two feed rectangles".into());
    }
    let w_ref = py_max(feeds[0].h(), feeds[1].h());
    if (w_ref - ctx.w_ref).abs() > 1e-4 {
        return Err(format!(
            "feed width {} mm does not match the {} ohm reference width {} mm of this substrate",
            fixed(w_ref, 4),
            fmt_g(ctx.z0, 6, false),
            fixed(ctx.w_ref, 4)
        ));
    }
    let mut tap_rects: Vec<((usize, usize), Rect)> = Vec::new();
    for p in 0..ctx.paths {
        let group = on_path("resonator", p);
        let (sections, taps) = strips_and_taps(&group.iter().collect::<Vec<_>>());
        if sections.len() != ctx.n[p] + 1 {
            return Err(format!("expected {} coupled sections on path {p}, found {}", ctx.n[p] + 1, sections.len()));
        }
        put_sections(&mut design, &format!("path{p}."), &sections)?;
        let mut expected_taps: Vec<usize> = ctx.taps.iter().filter(|((pp, _), _)| *pp == p).map(|((_, r), _)| *r).collect();
        expected_taps.sort_unstable();
        if taps.len() != expected_taps.len() {
            return Err(format!("expected {} tap segment(s) on path {p}, found {}", expected_taps.len(), taps.len()));
        }
        for &r in &expected_taps {
            let (x_end, x_next) = (sections[r].1, sections[r + 1].0);
            let found: Vec<&Rect> =
                taps.iter().filter(|t| (t.x0 - x_end).abs() <= TOL && (t.x1 - x_next).abs() <= TOL).collect();
            if found.len() != 1 {
                return Err(format!("no tap segment joins sections {r} and {} of path {p}", r + 1));
            }
            let segment = found[0].clone();
            let name = format!("path{p}.resonator{r}.tap_segment_mm");
            let value = snap(segment.w(), TAP_SEGMENT_MIN_MM, TAP_SEGMENT_MAX_MM, &name)?;
            tap_rects.push(((p, r), segment));
            design.insert(name, value);
        }
        if ctx.dmode == "free" {
            let (w_in, l_in) = chain_width_and_length(&on_path("divider", p), None)?;
            let (w_out, l_out) = chain_width_and_length(&on_path("combiner", p), None)?;
            if (w_in - w_out).abs() > TOL || (l_in - l_out).abs() > 1e-3 {
                return Err(format!(
                    "path {p}: divider and combiner branches are not mirror images ({}/{} vs {}/{} mm)",
                    fixed(w_in, 4),
                    fixed(l_in, 4),
                    fixed(w_out, 4),
                    fixed(l_out, 4)
                ));
            }
            let name = format!("path{p}.branch_width_mm");
            let value = snap((w_in + w_out) / 2.0, WIDTH_MIN_MM, WIDTH_MAX_MM, &name)?;
            design.insert(name, value);
            let name = format!("path{p}.branch_length_mm");
            let value = snap((l_in + l_out) / 2.0, lmin, lmax, &name)?;
            design.insert(name, value);
        }
        if ctx.pmode == "free" {
            let phase = on_path("phase_line", p);
            let name = format!("path{p}.phase_deg");
            let value = if phase.is_empty() {
                0.0
            } else {
                let (w_ph, l_ph) = chain_width_and_length(&phase, Some(w_ref))?;
                if (w_ph - w_ref).abs() > TOL {
                    return Err(format!("path {p}: the phase line width {} mm is not the feed width", fixed(w_ph, 4)));
                }
                snap(360.0 * l_ph / ctx.lam_g, 0.0, 360.0, &name)?
            };
            design.insert(name, value);
        }
    }
    let cross_rects: Vec<Rect> = by_role("cross_coupling").into_iter().cloned().collect();
    let chains = chains_in_file_order(&cross_rects);
    if chains.len() != ctx.cross.len() {
        return Err(format!("expected {} cross-coupling line(s), found {}", ctx.cross.len(), chains.len()));
    }
    let mut assigned: Vec<usize> = Vec::new();
    for chain in &chains {
        let (wc, lc) = chain_width_and_length(chain, None)?;
        let line = chain_centerline(chain, None)?;
        let mut hits: Vec<((usize, usize), f64)> = Vec::new();
        for (x, y) in [line[0], line[line.len() - 1]] {
            let found: Vec<(usize, usize)> = tap_rects
                .iter()
                .filter(|(_, t)| (t.yc() - y).abs() <= TOL && t.x0 - TOL <= x && x <= t.x1 + TOL)
                .map(|(key, _)| *key)
                .collect();
            if found.len() != 1 {
                return Err(format!("a cross-coupling line end at ({}, {}) is not on a tap segment", fixed(x, 4), fixed(y, 4)));
            }
            hits.push((found[0], x));
        }
        let mut ends_keys: Vec<(usize, usize)> = hits.iter().map(|(key, _)| *key).collect();
        ends_keys.sort_unstable();
        let c = ctx.cross.iter().position(|&(pa, ra, pb, rb)| {
            let mut pair = vec![(pa, ra), (pb, rb)];
            pair.sort_unstable();
            pair == ends_keys
        });
        let Some(c) = c.filter(|c| !assigned.contains(c)) else {
            let shown: Vec<String> = ends_keys.iter().map(|(p, r)| format!("({p}, {r})")).collect();
            return Err(format!("drawn cross-coupling line between [{}] is not in the topology", shown.join(", ")));
        };
        assigned.push(c);
        let name = format!("cross{c}.line_width_mm");
        let value = snap(wc, WIDTH_MIN_MM, CROSS_WIDTH_MAX_MM, &name)?;
        design.insert(name, value);
        let name = format!("cross{c}.line_length_mm");
        let bound = ctx.params.iter().find(|p| p.name == name).map_or((f64::NAN, f64::NAN), |p| (p.lower, p.upper));
        let value = snap(lc, bound.0, bound.1, &name)?;
        design.insert(name, value);
        for ((p, r), x) in hits {
            // Every hit key was taken from `tap_rects`.
            let Some((_, segment)) = tap_rects.iter().find(|(key, _)| *key == (p, r)) else { continue };
            let limit = tap_limit(segment.w(), wc);
            let name = format!("path{p}.resonator{r}.tap_offset_mm");
            let value = snap(x - segment.xc(), -limit, limit, &name)?;
            design.insert(name, value);
        }
    }
    Ok(design)
}

type Polyline = (String, Option<i64>, Vec<(f64, f64)>);

/// `_dxf_polygons(text)`: board size and the top-copper polylines of a Filter Studio DXF.
fn dxf_polygons(text: &str) -> R<((f64, f64), Vec<Polyline>)> {
    let mut tokens: Vec<String> = splitlines(text).iter().map(|line| strip(line).to_string()).collect();
    if tokens.len() % 2 == 1 {
        tokens.push(String::new());
    }
    struct Entity {
        layer: String,
        points: Vec<(f64, f64)>,
    }
    let mut entities: Vec<Entity> = Vec::new();
    let mut current: Option<Entity> = None;
    let mut in_entities = false;
    for pair in tokens.chunks(2) {
        let (code, value) = (pair[0].as_str(), pair[1].as_str());
        if code == "2" && value == "ENTITIES" {
            in_entities = true;
        }
        if code == "0" {
            if let Some(entity) = current.take() {
                entities.push(entity);
            }
            if in_entities && value == "LWPOLYLINE" {
                current = Some(Entity { layer: String::new(), points: Vec::new() });
            }
            continue;
        }
        let Some(entity) = current.as_mut() else { continue };
        match code {
            "8" => entity.layer = value.to_string(),
            "10" => {
                let x = float_of(&Value::String(value.to_string()))?;
                entity.points.push((x, 0.0));
            }
            "20" => {
                let y = float_of(&Value::String(value.to_string()))?;
                match entity.points.last_mut() {
                    Some(point) => point.1 = y,
                    None => return Err("IndexError: list index out of range".into()),
                }
            }
            _ => {}
        }
    }
    if let Some(entity) = current.take() {
        entities.push(entity);
    }
    let board = match entities.iter().find(|e| e.layer == "BOARD") {
        Some(b) if b.points.len() == 4 => b,
        _ => return Err("the DXF has no BOARD outline".into()),
    };
    let mut polygons = Vec::new();
    for e in &entities {
        let Some(rest) = e.layer.strip_prefix("TOP_") else { continue };
        let (mut role, mut path) = (rest.to_string(), None);
        if let Some(pos) = rest.rfind("_PATH") {
            path = Some(int_of(&Value::String(rest[pos + 5..].to_string()))?);
            role = rest[..pos].to_string();
        }
        let role = role.to_lowercase();
        if !GEOMETRY_ROLES.contains(&role.as_str()) {
            return Err(format!("unknown DXF copper layer {}", e.layer));
        }
        polygons.push((role, path, e.points.clone()));
    }
    let span = |values: Vec<f64>| -> f64 {
        let hi = values.iter().skip(1).fold(values[0], |a, &b| py_max(a, b));
        let lo = values.iter().skip(1).fold(values[0], |a, &b| py_min(a, b));
        hi - lo
    };
    let size = (span(board.points.iter().map(|p| p.0).collect()), span(board.points.iter().map(|p| p.1).collect()));
    Ok((size, polygons))
}

/// `dict(value)` of a truthy decoded value (mappings and sequences of pairs).
fn dict_of(v: &Value) -> R<Map<String, Value>> {
    match v {
        Value::Object(map) => Ok(map.clone()),
        Value::Array(_) | Value::String(_) => {
            let mut map = Map::new();
            for (i, element) in iterate(v)?.iter().enumerate() {
                let pair = match element {
                    Value::Array(_) | Value::String(_) | Value::Object(_) => iterate(element)?,
                    _ => {
                        return Err(format!(
                            "TypeError: cannot convert dictionary update sequence element #{i} to a sequence"
                        ))
                    }
                };
                if pair.len() != 2 {
                    return Err(format!(
                        "ValueError: dictionary update sequence element #{i} has length {}; 2 is required",
                        pair.len()
                    ));
                }
                match &pair[0] {
                    Value::String(key) => {
                        map.insert(key.clone(), pair[1].clone());
                    }
                    Value::Array(_) | Value::Object(_) => {
                        return Err(format!("TypeError: unhashable type: '{}'", type_name(&pair[0])))
                    }
                    // A non-string key never matches the board's "width_mm"/"height_mm" lookups.
                    _ => {}
                }
            }
            Ok(map)
        }
        other => Err(format!("TypeError: '{}' object is not iterable", type_name(other))),
    }
}

enum Board {
    Values(Map<String, Value>),
    Dxf(f64, f64),
}

type RectKey = (String, i64, f64, f64, f64, f64);

fn rect_keys(rects: &[Rect]) -> Vec<RectKey> {
    let mut keys: Vec<RectKey> = rects
        .iter()
        .map(|r| (r.role.clone(), r.path.unwrap_or(-1), round(r.x0, 6), round(r.x1, 6), round(r.y0, 6), round(r.y1, 6)))
        .collect();
    keys.sort_by(|a, b| {
        a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then_with(|| {
            for (u, v) in [(a.2, b.2), (a.3, b.3), (a.4, b.4), (a.5, b.5)] {
                match u.partial_cmp(&v) {
                    Some(Ordering::Equal) | None => continue,
                    Some(o) => return o,
                }
            }
            Ordering::Equal
        })
    });
    keys
}

/// `read_candidate_geometry(body, fmt, spec)`.
pub(super) fn read_candidate_geometry(body: &[u8], fmt: &str, spec: Option<&Value>) -> R<Value> {
    let fmt = fmt.to_lowercase();
    let raw = utf8(body)?;
    let (spec_used, board, polygons, stored_design) = match fmt.as_str() {
        "yaml" => {
            let doc = loads(raw)?;
            let mapping = |key: &str| doc.get(key).is_some_and(Value::is_object);
            if !doc.is_object() || !mapping("spec") || !mapping("candidate") {
                return Err("the YAML export must contain spec and candidate mappings".into());
            }
            let exported = normalize_spec(&doc["spec"])?;
            if let Some(spec) = spec
                && normalize_spec(spec)? != exported {
                    return Err("the supplied spec does not match the exported spec".into());
                }
            let candidate = &doc["candidate"];
            let geometry = match candidate.get("geometry") {
                Some(g @ Value::Object(_)) if g.get("schema") == Some(&json!(GEOMETRY_SCHEMA)) => g,
                _ => return Err(format!("the export has no {GEOMETRY_SCHEMA} geometry")),
            };
            if geometry.get("layout_feasible") == Some(&Value::Bool(false)) {
                let shortfall = match geometry.get("layout_shortfall_mm") {
                    Some(v) if truthy(v) => float_of(v)?,
                    _ => 0.0,
                };
                return Err(format!(
                    "the exported layout is not feasible (shortfall {} mm): its drawn branches were stretched to reach the \
junctions, so the copper does not realize the modelled lengths and cannot be read back as the reported design",
                    fmt_g(shortfall, 4, false)
                ));
            }
            let polygons = match geometry.get("polygons") {
                Some(v) if truthy(v) => iterate(v)?,
                _ => Vec::new(),
            };
            let board = match geometry.get("board") {
                Some(v) if truthy(v) => dict_of(v)?,
                _ => Map::new(),
            };
            (exported, Board::Values(board), Polygons::Values(polygons), candidate.get("design").cloned())
        }
        "dxf" => {
            let Some(spec) = spec else {
                return Err("a DXF readback needs the spec (stackup, ports, grid and topology)".into());
            };
            let spec_used = normalize_spec(spec)?;
            let ((w, h), polygons) = dxf_polygons(raw)?;
            (spec_used, Board::Dxf(w, h), Polygons::Dxf(polygons), None)
        }
        _ => return Err("format must be yaml or dxf".into()),
    };
    let ctx = context(&spec_used)?;
    let rects = rects_of(&polygons)?;
    let design = design_from_rects(&ctx, &rects).map_err(|e| {
        if e.contains("mirror images") {
            format!(
                "{e}; a divider/combiner mismatch is the signature of a layout-infeasible export whose drawn branches \
were stretched to the junctions"
            )
        } else {
            e
        }
    })?;
    let design_value = Value::Object(design.iter().map(|(k, &v)| (k.clone(), num(v))).collect());
    let x = row_from_design(&ctx, &design_value)?;
    let redrawn = geometry(&ctx, &decode(&ctx, &x));
    let redrawn_rects = rects_of(&Polygons::Values(redrawn["polygons"].as_array().cloned().unwrap_or_default()))?;
    let (drawn, read) = (rect_keys(&redrawn_rects), rect_keys(&rects));
    if drawn.len() != read.len() {
        return Err(format!(
            "the read-back design draws {} rectangles but the file has {}",
            drawn.len(),
            read.len()
        ));
    }
    let mut worst = 0.0;
    for (a, b) in drawn.iter().zip(&read) {
        if a.0 != b.0 || a.1 != b.1 {
            return Err("the read-back design does not reproduce the file's copper roles".into());
        }
        let d = [(a.2 - b.2).abs(), (a.3 - b.3).abs(), (a.4 - b.4).abs(), (a.5 - b.5).abs()];
        worst = py_max(worst, d[1..].iter().fold(d[0], |m, &v| py_max(m, v)));
    }
    if worst > READBACK_POLYGON_TOL_MM {
        return Err(format!("the read-back design misdraws the file's copper by {} mm", exp(worst, 2)));
    }
    // Diagnostic only: how far the copper-derived design sits from the export's own design record.
    let mut record_diff = Value::Null;
    if let Some(Value::Object(stored)) = &stored_design
        && stored.len() == design.len() && design.keys().all(|k| stored.contains_key(k)) {
            let mut largest: Option<f64> = None;
            let mut readable = true;
            for (k, &v) in &design {
                match float_of(&stored[k]) {
                    Ok(s) => {
                        let d = (s - v).abs();
                        largest = Some(largest.map_or(d, |m| py_max(m, d)));
                    }
                    Err(_) => {
                        readable = false;
                        break;
                    }
                }
            }
            if readable {
                record_diff = largest.map_or(Value::Null, num);
            }
        }
    let (width, height) = match board {
        Board::Values(map) => {
            let zero = json!(0.0);
            (float_of(map.get("width_mm").unwrap_or(&zero))?, float_of(map.get("height_mm").unwrap_or(&zero))?)
        }
        Board::Dxf(w, h) => (w, h),
    };
    Ok(obj(vec![
        ("schema", json!(READBACK_SCHEMA)),
        ("format", json!(fmt)),
        ("spec", spec_used),
        ("design", design_value),
        ("board", obj(vec![("width_mm", num(width)), ("height_mm", num(height))])),
        ("polygons", int(rects.len())),
        ("max_polygon_error_mm", num(worst)),
        ("design_record_max_diff_mm", record_diff),
        ("source", json!(SOURCE)),
    ]))
}
