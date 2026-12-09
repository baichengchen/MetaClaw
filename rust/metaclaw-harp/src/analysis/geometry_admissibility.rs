//! Deterministic geometry admissibility, provenance and reverse-check helpers.
//!
//! Port of `python/metaclaw_solvers/harp/geometry_admissibility.py`:
//! 1. self-intersection of polygon rings;
//! 2. disconnected feeds (port integration line without galvanic contact);
//! 3. zero-width copper;
//! 4. short circuits between port terminals or distinct electrical nets;
//! 5. minimum width and spacing (DRC).
//!
//! It also maps compiled non-background Yee coefficients back to canonical
//! source entity IDs and reverse-checks conductor extents, dielectric volume,
//! port location and PEC constraints against a compiled mesh, within
//! cell-quantization bounds. Scene inputs are the JSON values the Python
//! functions receive; refusals carry the reference exception class (see
//! [`ErrorKind`]) and message text. These are structural/static checks only.

// Negated comparisons keep the reference's NaN behaviour (`not a <= b`).
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use serde_json::{Map, Value};

use super::pyfmt::{PyNum, eq, format_e, isclose, max2, min2, numpy_max, numpy_sum, repr, str_of};
use super::{AnalysisError, ErrorKind};
use crate::physical::{EPS0, PhysicalMesh};

fn fail<T>(kind: ErrorKind, message: impl Into<String>) -> Result<T, AnalysisError> {
    Err(AnalysisError::new(kind, message))
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn as_dict(value: &Value) -> Result<&Map<String, Value>, AnalysisError> {
    value.as_object().ok_or_else(|| {
        AnalysisError::new(
            ErrorKind::Type,
            format!("'{}' object has no attribute 'get'", type_name(value)),
        )
    })
}

/// Python `d[key]`.
fn key<'a>(map: &'a Map<String, Value>, name: &str) -> Result<&'a Value, AnalysisError> {
    map.get(name)
        .ok_or_else(|| AnalysisError::new(ErrorKind::Key, format!("'{name}'")))
}

/// Python `d.get(key, default)` where the default is an empty list.
fn get_list<'a>(map: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    map.get(name)
}

/// Iterate a JSON list (Python `for x in value`); strings iterate characters.
fn items(value: Option<&Value>) -> Result<Vec<Value>, AnalysisError> {
    match value {
        None => Ok(Vec::new()),
        Some(Value::Array(a)) => Ok(a.clone()),
        Some(Value::String(s)) => Ok(s.chars().map(|c| Value::String(c.to_string())).collect()),
        Some(Value::Object(o)) => Ok(o.keys().map(|k| Value::String(k.clone())).collect()),
        Some(other) => fail(
            ErrorKind::Type,
            format!("'{}' object is not iterable", type_name(other)),
        ),
    }
}

fn index(value: &Value, i: usize) -> Result<&Value, AnalysisError> {
    match value {
        Value::Array(a) => a
            .get(i)
            .ok_or_else(|| AnalysisError::new(ErrorKind::Index, "list index out of range")),
        other => fail(
            ErrorKind::Type,
            format!("'{}' object is not subscriptable", type_name(other)),
        ),
    }
}

fn number(value: &Value) -> Result<PyNum, AnalysisError> {
    PyNum::from_value(value).ok_or_else(|| {
        AnalysisError::new(
            ErrorKind::Type,
            format!("must be real number, not {}", type_name(value)),
        )
    })
}

fn float_at(value: &Value, i: usize) -> Result<f64, AnalysisError> {
    Ok(number(index(value, i)?)?.as_f64())
}

fn num_at(value: &Value, i: usize) -> Result<PyNum, AnalysisError> {
    number(index(value, i)?)
}

fn id_or_unknown(map: &Map<String, Value>) -> String {
    map.get("id").map_or_else(|| "unknown".to_string(), str_of)
}

/// A planar point; messages print it as a Python tuple of floats.
pub type Point2 = (f64, f64);

fn point_repr(p: Point2) -> String {
    format!(
        "({}, {})",
        super::pyfmt::float_repr(p.0),
        super::pyfmt::float_repr(p.1)
    )
}

/// Axis-aligned and general 2D segment intersection test (`_segment_intersection`).
pub fn segment_intersection(a: Point2, b: Point2, c: Point2, d: Point2) -> bool {
    if max2(min2(a.0, b.0), min2(c.0, d.0)) > min2(max2(a.0, b.0), max2(c.0, d.0))
        || max2(min2(a.1, b.1), min2(c.1, d.1)) > min2(max2(a.1, b.1), max2(c.1, d.1))
    {
        return false;
    }
    let ccw = |p1: Point2, p2: Point2, p3: Point2| {
        (p3.1 - p1.1) * (p2.0 - p1.0) > (p2.1 - p1.1) * (p3.0 - p1.0)
    };
    let collinear = |p1: Point2, p2: Point2, p3: Point2| {
        isclose(
            (p3.1 - p1.1) * (p2.0 - p1.0),
            (p2.1 - p1.1) * (p3.0 - p1.0),
            1e-9,
            1e-14,
        )
    };
    let (c1, c2, c3, c4) = (ccw(a, b, c), ccw(a, b, d), ccw(c, d, a), ccw(c, d, b));
    if c1 != c2 && c3 != c4 {
        return true;
    }
    let within = |p: Point2| {
        min2(a.0, b.0) <= p.0
            && p.0 <= max2(a.0, b.0)
            && min2(a.1, b.1) <= p.1
            && p.1 <= max2(a.1, b.1)
    };
    (collinear(a, b, c) && within(c)) || (collinear(a, b, d) && within(d))
}

/// Polygon rings must not self-intersect or improperly cross.
pub fn check_self_intersection(rings: &[Vec<Point2>]) -> Result<(), AnalysisError> {
    for (r_idx, ring) in rings.iter().enumerate() {
        let mut pts = ring.clone();
        if pts.len() > 1 && pts[0] == pts[pts.len() - 1] {
            pts.pop();
        }
        let n = pts.len();
        if n < 3 {
            return fail(
                ErrorKind::SelfIntersection,
                format!("Self-intersection: ring {r_idx} has fewer than 3 vertices ({n})"),
            );
        }
        let segments: Vec<(Point2, Point2)> = (0..n).map(|i| (pts[i], pts[(i + 1) % n])).collect();
        for i in 0..n {
            for j in i + 1..n {
                // Consecutive segments share a vertex.
                if j - i == 1 || (i == 0 && j == n - 1) {
                    continue;
                }
                let (a, b) = segments[i];
                let (c, d) = segments[j];
                if segment_intersection(a, b, c, d) {
                    return fail(
                        ErrorKind::SelfIntersection,
                        format!(
                            "Self-intersection: ring {r_idx} segment {i} ({}->{}) crosses or touches segment {j} ({}->{})",
                            point_repr(a),
                            point_repr(b),
                            point_repr(c),
                            point_repr(d)
                        ),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Reject conductor geometry with zero or non-positive width, length or sheet span.
pub fn check_zero_width_copper(conductors: &Value) -> Result<(), AnalysisError> {
    for c in items(Some(conductors))? {
        let c = as_dict(&c)?;
        let cid = id_or_unknown(c);
        match c.get("bounds_m") {
            Some(bounds) if !bounds.is_null() => {
                let list = bounds.as_array().ok_or_else(|| {
                    AnalysisError::new(
                        ErrorKind::Type,
                        format!("object of type '{}' has no len()", type_name(bounds)),
                    )
                })?;
                let invalid = list.len() != 6 || {
                    let mut bad = false;
                    for x in list {
                        if !number(x)?.as_f64().is_finite() {
                            bad = true;
                            break;
                        }
                    }
                    bad
                };
                if invalid {
                    return fail(
                        ErrorKind::ZeroWidthCopper,
                        format!(
                            "Zero-width copper: conductor '{cid}' has invalid bounds {}",
                            repr(bounds)
                        ),
                    );
                }
                let extent = |q: usize| -> Result<PyNum, AnalysisError> {
                    Ok(num_at(bounds, 2 * q + 1)?.sub(num_at(bounds, 2 * q)?))
                };
                let (dx, dy, dz) = (extent(0)?, extent(1)?, extent(2)?);
                let zero = PyNum::Int(0);
                if dx.lt(zero) || dy.lt(zero) || dz.lt(zero) {
                    return fail(
                        ErrorKind::ZeroWidthCopper,
                        format!(
                            "Zero-width copper: conductor '{cid}' has negative extent (dx={}, dy={}, dz={})",
                            dx.repr(),
                            dy.repr(),
                            dz.repr()
                        ),
                    );
                }
                let positive = [dx, dy, dz].iter().filter(|d| d.as_f64() > 1e-14).count();
                let kind = c
                    .get("kind")
                    .cloned()
                    .unwrap_or_else(|| Value::from("sheet"));
                if eq(&kind, &Value::from("sheet")) && positive < 2 {
                    return fail(
                        ErrorKind::ZeroWidthCopper,
                        format!(
                            "Zero-width copper: sheet conductor '{cid}' has fewer than 2 positive dimensions (dx={}, dy={}, dz={})",
                            dx.repr(),
                            dy.repr(),
                            dz.repr()
                        ),
                    );
                }
                if eq(&kind, &Value::from("solid")) && positive < 3 {
                    return fail(
                        ErrorKind::ZeroWidthCopper,
                        format!(
                            "Zero-width copper: solid conductor '{cid}' has non-positive volume (dx={}, dy={}, dz={})",
                            dx.repr(),
                            dy.repr(),
                            dz.repr()
                        ),
                    );
                }
            }
            _ => {
                let Some(outer) = c.get("outer_um") else {
                    continue;
                };
                let points = outer.as_array().ok_or_else(|| {
                    AnalysisError::new(
                        ErrorKind::Type,
                        format!("object of type '{}' has no len()", type_name(outer)),
                    )
                })?;
                if points.len() < 3 {
                    return fail(
                        ErrorKind::ZeroWidthCopper,
                        format!("Zero-width copper: polygon '{cid}' has fewer than 3 vertices"),
                    );
                }
                let mut xs = Vec::with_capacity(points.len());
                let mut ys = Vec::with_capacity(points.len());
                for p in points {
                    xs.push(float_at(p, 0)?);
                }
                for p in points {
                    ys.push(float_at(p, 1)?);
                }
                let span = |v: &[f64]| {
                    let hi = v[1..].iter().fold(v[0], |m, &x| max2(m, x));
                    let lo = v[1..].iter().fold(v[0], |m, &x| min2(m, x));
                    hi <= lo
                };
                if span(&xs) || span(&ys) {
                    return fail(
                        ErrorKind::ZeroWidthCopper,
                        format!("Zero-width copper: polygon '{cid}' has zero span"),
                    );
                }
                let thick = match c.get("thickness_um") {
                    None => PyNum::Float(0.),
                    Some(t) => number(t)?,
                };
                let non_positive = match thick {
                    PyNum::Int(i) => i <= 0,
                    PyNum::Float(x) => x <= 0.,
                };
                if non_positive {
                    return fail(
                        ErrorKind::ZeroWidthCopper,
                        format!(
                            "Zero-width copper: polygon '{cid}' has non-positive thickness {}",
                            thick.repr()
                        ),
                    );
                }
            }
        }
    }
    Ok(())
}

/// `{c['id']: c for c in scene.get('conductors', [])}` with last-wins lookup.
fn conductor_table(scene: &Map<String, Value>) -> Result<Vec<(Value, Value)>, AnalysisError> {
    let mut table = Vec::new();
    for c in items(get_list(scene, "conductors"))? {
        let id = key(as_dict(&c)?, "id")?.clone();
        table.push((id, c));
    }
    Ok(table)
}

fn lookup<'a>(table: &'a [(Value, Value)], id: &Value) -> Option<&'a Value> {
    table.iter().rev().find(|(k, _)| eq(k, id)).map(|(_, c)| c)
}

/// Every port must have galvanic contact to its declared terminal conductors.
pub fn check_disconnected_feed(scene: &Value) -> Result<(), AnalysisError> {
    let scene = as_dict(scene)?;
    let conductors = conductor_table(scene)?;
    let ports = scene.get("ports");
    if !super::pyfmt::truthy(ports) {
        return Ok(());
    }
    for p in items(ports)? {
        let p = as_dict(&p)?;
        let pid = id_or_unknown(p);
        let pos = p.get("positive_conductor_ids");
        let neg = p.get("negative_conductor_ids");
        if !super::pyfmt::truthy(pos) || !super::pyfmt::truthy(neg) {
            return fail(
                ErrorKind::DisconnectedFeed,
                format!(
                    "Disconnected feed: port '{pid}' lacks declared positive or negative conductor IDs"
                ),
            );
        }
        let (pos_ids, neg_ids) = (items(pos)?, items(neg)?);
        for cid in pos_ids.iter().chain(&neg_ids) {
            if lookup(&conductors, cid).is_none() {
                return fail(
                    ErrorKind::DisconnectedFeed,
                    format!(
                        "Disconnected feed: port '{pid}' references undeclared conductor '{}'",
                        str_of(cid)
                    ),
                );
            }
        }
        let sheet = p.get("sheet_bounds_m").filter(|v| !v.is_null());
        let line = p.get("integration_line_m").filter(|v| !v.is_null());
        if let (Some(_), Some(line)) = (sheet, line) {
            let (start, end) = (index(line, 0)?, index(line, 1)?);
            let boxes = |ids: &[Value]| -> Result<Vec<Value>, AnalysisError> {
                ids.iter()
                    .map(|cid| {
                        let c = lookup(&conductors, cid).expect("checked above");
                        Ok(key(as_dict(c)?, "bounds_m")?.clone())
                    })
                    .collect()
            };
            let (pos_boxes, neg_boxes) = (boxes(&pos_ids)?, boxes(&neg_ids)?);
            let touches_any = |point: &Value, boxes: &[Value]| -> Result<bool, AnalysisError> {
                let tol = 1e-12;
                for b in boxes {
                    let mut inside = true;
                    for q in 0..3 {
                        let x = float_at(point, q)?;
                        if !(float_at(b, 2 * q)? - tol <= x && x <= float_at(b, 2 * q + 1)? + tol) {
                            inside = false;
                            break;
                        }
                    }
                    if inside {
                        return Ok(true);
                    }
                }
                Ok(false)
            };
            let contacts_pos = touches_any(start, &pos_boxes)? || touches_any(end, &pos_boxes)?;
            let contacts_neg = touches_any(start, &neg_boxes)? || touches_any(end, &neg_boxes)?;
            if !contacts_pos || !contacts_neg {
                let py = |b: bool| if b { "True" } else { "False" };
                return fail(
                    ErrorKind::DisconnectedFeed,
                    format!(
                        "Disconnected feed: port '{pid}' integration line does not contact declared terminals (contacts_pos={}, contacts_neg={})",
                        py(contacts_pos),
                        py(contacts_neg)
                    ),
                );
            }
        }
    }
    Ok(())
}

/// No port terminals or distinct electrical nets may be shorted together.
///
/// When several IDs are both positive and negative, the reference reports an
/// arbitrary member of a hash-ordered set; this port reports the first in the
/// positive-terminal list.
pub fn check_short_circuit(scene: &Value) -> Result<(), AnalysisError> {
    let scene = as_dict(scene)?;
    conductor_table(scene)?;
    for p in items(scene.get("ports"))? {
        let p = as_dict(&p)?;
        let pid = id_or_unknown(p);
        let pos = items(p.get("positive_conductor_ids"))?;
        let neg = items(p.get("negative_conductor_ids"))?;
        if let Some(shared) = pos.iter().find(|x| neg.iter().any(|y| eq(x, y))) {
            return fail(
                ErrorKind::ShortCircuit,
                format!(
                    "Short circuit: port '{pid}' has identical positive and negative terminal '{}'",
                    str_of(shared)
                ),
            );
        }
    }
    let mut nets = Vec::new();
    for c in items(scene.get("conductors"))? {
        let has_net = as_dict(&c)?.get("net_id").is_some_and(|v| !v.is_null());
        if has_net {
            nets.push(c);
        }
    }
    for (i, c1) in nets.iter().enumerate() {
        let c1 = as_dict(c1)?;
        for c2 in &nets[i + 1..] {
            let c2 = as_dict(c2)?;
            let (n1, n2) = (key(c1, "net_id")?, key(c2, "net_id")?);
            if eq(n1, n2) {
                continue;
            }
            let (b1, b2) = (c1.get("bounds_m"), c2.get("bounds_m"));
            if super::pyfmt::truthy(b1) && super::pyfmt::truthy(b2) {
                let (b1, b2) = (b1.expect("truthy"), b2.expect("truthy"));
                let mut overlap = [0.; 3];
                for (q, slot) in overlap.iter_mut().enumerate() {
                    *slot = min2(float_at(b1, 2 * q + 1)?, float_at(b2, 2 * q + 1)?)
                        - max2(float_at(b1, 2 * q)?, float_at(b2, 2 * q)?);
                }
                if overlap.iter().all(|&x| x > 1e-14) {
                    return fail(
                        ErrorKind::ShortCircuit,
                        format!(
                            "Short circuit: distinct electrical nets '{}' and '{}' overlap in conductors '{}' and '{}'",
                            str_of(n1),
                            str_of(n2),
                            str_of(key(c1, "id")?),
                            str_of(key(c2, "id")?)
                        ),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Deterministic DRC check for minimum conductor width and spacing.
pub fn check_minimum_width_spacing(
    scene: &Value,
    min_width_m: Option<f64>,
    min_spacing_m: Option<f64>,
) -> Result<(), AnalysisError> {
    let scene = as_dict(scene)?;
    let conductors = items(scene.get("conductors"))?;
    if let Some(minimum) = min_width_m.filter(|&w| w > 0.) {
        for c in &conductors {
            let c = as_dict(c)?;
            let cid = id_or_unknown(c);
            let bounds = c.get("bounds_m");
            if super::pyfmt::truthy(bounds) {
                let bounds = bounds.expect("truthy");
                let mut extents = [0.; 3];
                for (q, slot) in extents.iter_mut().enumerate() {
                    *slot = num_at(bounds, 2 * q + 1)?
                        .sub(num_at(bounds, 2 * q)?)
                        .as_f64();
                }
                for d in extents.into_iter().filter(|&d| d > 1e-14) {
                    if d < minimum - 1e-14 {
                        return fail(
                            ErrorKind::BelowMinimumWidthSpacing,
                            format!(
                                "Below-minimum width: conductor '{cid}' dimension {} m < minimum {} m",
                                format_e(d, 6),
                                format_e(minimum, 6)
                            ),
                        );
                    }
                }
            }
        }
    }
    if let Some(minimum) = min_spacing_m.filter(|&s| s > 0.) {
        for (i, c1) in conductors.iter().enumerate() {
            let c1 = as_dict(c1)?;
            for c2 in &conductors[i + 1..] {
                let c2 = as_dict(c2)?;
                let net1 = c1.get("net_id").filter(|v| !v.is_null());
                if let Some(net1) = net1
                    && c2.get("net_id").is_some_and(|net2| eq(net1, net2))
                {
                    continue;
                }
                let (b1, b2) = (c1.get("bounds_m"), c2.get("bounds_m"));
                if super::pyfmt::truthy(b1) && super::pyfmt::truthy(b2) {
                    let (b1, b2) = (b1.expect("truthy"), b2.expect("truthy"));
                    let mut gaps = [0.; 3];
                    for (q, slot) in gaps.iter_mut().enumerate() {
                        *slot = max2(
                            0.,
                            max2(float_at(b1, 2 * q)?, float_at(b2, 2 * q)?)
                                - min2(float_at(b1, 2 * q + 1)?, float_at(b2, 2 * q + 1)?),
                        );
                    }
                    let distance =
                        (0. + gaps[0] * gaps[0] + gaps[1] * gaps[1] + gaps[2] * gaps[2]).sqrt();
                    if 1e-14 < distance && distance < minimum - 1e-14 {
                        return fail(
                            ErrorKind::BelowMinimumWidthSpacing,
                            format!(
                                "Below-minimum spacing: gap {} m between conductors '{}' and '{}' < minimum {} m",
                                format_e(distance, 6),
                                str_of(key(c1, "id")?),
                                str_of(key(c2, "id")?),
                                format_e(minimum, 6)
                            ),
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Run the full suite of deterministic geometry admissibility checks.
pub fn validate_admissibility(
    scene: &Value,
    min_width_m: Option<f64>,
    min_spacing_m: Option<f64>,
) -> Result<(), AnalysisError> {
    let conductors = as_dict(scene)?
        .get("conductors")
        .cloned()
        .unwrap_or(Value::Array(Vec::new()));
    check_zero_width_copper(&conductors)?;
    check_disconnected_feed(scene)?;
    check_short_circuit(scene)?;
    if min_width_m.is_some() || min_spacing_m.is_some() {
        check_minimum_width_spacing(scene, min_width_m, min_spacing_m)?;
    }
    Ok(())
}

/// The compiled-mesh facts the reverse checks read (`mesh.axes`, `mesh.mass`,
/// `mesh.pec`, `mesh.dielectric_loss`, `mesh.port_indices`).
#[derive(Clone, Copy, Debug)]
pub struct CompiledMesh<'a> {
    pub axes: [&'a [f64]; 3],
    pub mass: &'a [f64],
    pub pec: &'a [u8],
    pub dielectric_loss: Option<&'a [f64]>,
    pub port_indices: &'a [usize],
}

impl<'a> CompiledMesh<'a> {
    pub fn from_physical(mesh: &'a PhysicalMesh, port_indices: &'a [usize]) -> Self {
        Self {
            axes: [&mesh.axes[0], &mesh.axes[1], &mesh.axes[2]],
            mass: &mesh.mass,
            pec: &mesh.pec,
            dielectric_loss: Some(&mesh.dielectric_loss),
            port_indices,
        }
    }
}

/// Electric edge dimensions and offsets in C-order native layout.
struct EdgeGrid {
    edims: [[usize; 3]; 3],
    ecounts: [usize; 3],
    eoff: [usize; 3],
    ne: usize,
}

fn edge_grid(axes: &[&[f64]; 3]) -> Result<EdgeGrid, AnalysisError> {
    if axes.iter().any(|a| a.len() < 2) {
        return fail(
            ErrorKind::Value,
            "three node axes with at least two nodes required",
        );
    }
    let n = axes.map(|a| a.len() - 1);
    let edims = [0, 1, 2].map(|k| [0, 1, 2].map(|a| if a == k { n[a] } else { n[a] - 1 }));
    let ecounts = edims.map(|d| d.iter().product::<usize>());
    let eoff = [0, ecounts[0], ecounts[0] + ecounts[1]];
    Ok(EdgeGrid {
        edims,
        ecounts,
        eoff,
        ne: ecounts.iter().sum(),
    })
}

/// Component and start/end coordinates of one native electric edge
/// (`_edge_coordinates`).
fn edge_coordinates(
    axes: &[&[f64]; 3],
    grid: &EdgeGrid,
    edge: usize,
) -> Result<(usize, [f64; 3], [f64; 3]), AnalysisError> {
    if edge >= grid.ne {
        return fail(
            ErrorKind::Value,
            format!(
                "index {} is out of bounds for array with size {}",
                edge - grid.eoff[2],
                grid.ecounts[2]
            ),
        );
    }
    let k = if edge < grid.eoff[1] {
        0
    } else if edge < grid.eoff[2] {
        1
    } else {
        2
    };
    let local = edge - grid.eoff[k];
    let d = grid.edims[k];
    let g = [local / (d[1] * d[2]), local / d[2] % d[1], local % d[2]];
    let v = [0, 1, 2].map(|q| if q == k { g[q] } else { g[q] + 1 });
    let lo = [0, 1, 2].map(|q| axes[q][v[q]]);
    let hi = [0, 1, 2].map(|q| axes[q][v[q] + usize::from(q == k)]);
    Ok((k, lo, hi))
}

/// Per-edge control volumes of component `k`, `(f0[i]*f1[j])*f2[l]` in C order.
fn edge_volumes(axes: &[&[f64]; 3], k: usize) -> Vec<f64> {
    let factors: Vec<Vec<f64>> = (0..3)
        .map(|q| {
            let a = axes[q];
            if q == k {
                a.windows(2).map(|w| w[1] - w[0]).collect()
            } else {
                // Interior dual widths: centre(i, i+1) - centre(i-1, i).
                (1..a.len() - 1)
                    .map(|i| (a[i] + a[i + 1]) / 2. - (a[i - 1] + a[i]) / 2.)
                    .collect()
            }
        })
        .collect();
    let mut out = Vec::with_capacity(factors[0].len() * factors[1].len() * factors[2].len());
    for &x in &factors[0] {
        for &y in &factors[1] {
            let xy = x * y;
            for &z in &factors[2] {
                out.push(xy * z);
            }
        }
    }
    out
}

fn require_len(name: &str, actual: usize, ne: usize) -> Result<(), AnalysisError> {
    if actual != ne {
        return fail(
            ErrorKind::Value,
            format!("mesh.{name} holds {actual} entries for {ne} electric edges"),
        );
    }
    Ok(())
}

fn contains(b: &Value, lo: &[f64; 3], hi: &[f64; 3], slack: f64) -> Result<bool, AnalysisError> {
    for q in 0..3 {
        if !(float_at(b, 2 * q)? - slack <= lo[q] && hi[q] <= float_at(b, 2 * q + 1)? + slack) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoefficientKind {
    Pec,
    Dielectric,
}

impl CoefficientKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pec => "pec",
            Self::Dielectric => "dielectric",
        }
    }
}

/// One `(kind, edge) -> entity id` entry, in reference insertion order.
#[derive(Clone, Debug, PartialEq)]
pub struct ProvenanceEntry {
    pub kind: CoefficientKind,
    pub edge: usize,
    pub entity_id: Value,
}

fn first_match(
    entities: &[Value],
    lo: &[f64; 3],
    hi: &[f64; 3],
) -> Result<Option<Value>, AnalysisError> {
    for entity in entities {
        let entity = as_dict(entity)?;
        if contains(key(entity, "bounds_m")?, lo, hi, 1e-12)? {
            return Ok(Some(key(entity, "id")?.clone()));
        }
    }
    Ok(None)
}

/// Map every compiled non-background Yee coefficient back to its source
/// entity ID: PEC edges to conductors, then (per component) edges whose mass
/// exceeds the vacuum mass to dielectrics. Returns the entries and the
/// unmapped edge indices.
pub fn build_coefficient_provenance_map(
    scene: &Value,
    mesh: &CompiledMesh<'_>,
) -> Result<(Vec<ProvenanceEntry>, Vec<usize>), AnalysisError> {
    let scene = as_dict(scene)?;
    let conductors = items(scene.get("conductors"))?;
    let dielectrics = items(scene.get("dielectrics"))?;
    let grid = edge_grid(&mesh.axes)?;
    require_len("pec", mesh.pec.len(), grid.ne)?;
    require_len("mass", mesh.mass.len(), grid.ne)?;
    let (mut entries, mut unmapped) = (Vec::new(), Vec::new());
    for (idx, _) in mesh.pec.iter().enumerate().filter(|(_, b)| **b != 0) {
        let (_, lo, hi) = edge_coordinates(&mesh.axes, &grid, idx)?;
        match first_match(&conductors, &lo, &hi)? {
            Some(id) => entries.push(ProvenanceEntry {
                kind: CoefficientKind::Pec,
                edge: idx,
                entity_id: id,
            }),
            None => unmapped.push(idx),
        }
    }
    for k in 0..3 {
        let volumes = edge_volumes(&mesh.axes, k);
        let mass = &mesh.mass[grid.eoff[k]..grid.eoff[k] + grid.ecounts[k]];
        for (local, (&m, &v)) in mass.iter().zip(&volumes).enumerate() {
            if !(m > EPS0 * v * (1.0 + 1e-6)) {
                continue;
            }
            let idx = grid.eoff[k] + local;
            let (_, lo, hi) = edge_coordinates(&mesh.axes, &grid, idx)?;
            match first_match(&dielectrics, &lo, &hi)? {
                Some(id) => entries.push(ProvenanceEntry {
                    kind: CoefficientKind::Dielectric,
                    edge: idx,
                    entity_id: id,
                }),
                None => unmapped.push(idx),
            }
        }
    }
    Ok((entries, unmapped))
}

fn half_largest_cell(axes: &[&[f64]; 3]) -> f64 {
    let largest = axes
        .iter()
        .map(|a| {
            numpy_max(&a.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>()).unwrap_or(f64::NAN)
        })
        .reduce(max2)
        .unwrap_or(f64::NAN);
    largest / 2.
}

/// One conductor of [`reverse_check_conductor_extents`].
#[derive(Clone, Debug, PartialEq)]
pub enum ConductorExtent {
    /// No PEC edge lies within the canonical box; `discrepancy_m` is infinite.
    Missing { id: Value },
    Found {
        id: Value,
        canonical_bounds: Value,
        reconstructed_bounds: [f64; 6],
        face_errors_m: [f64; 6],
        max_discrepancy_m: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConductorExtents {
    pub conductors: Vec<ConductorExtent>,
    pub max_discrepancy_m: f64,
    pub all_found: bool,
}

/// Reverse-check compiled conductor extents from `mesh.pec` against canonical
/// bounds within `tolerance_m` (default: half the largest cell).
pub fn reverse_check_conductor_extents(
    mesh: &CompiledMesh<'_>,
    canonical_conductors: &Value,
    tolerance_m: Option<f64>,
) -> Result<ConductorExtents, AnalysisError> {
    let grid = edge_grid(&mesh.axes)?;
    require_len("pec", mesh.pec.len(), grid.ne)?;
    let tolerance = tolerance_m.unwrap_or_else(|| half_largest_cell(&mesh.axes));
    let mut pec_edges = Vec::new();
    for (idx, _) in mesh.pec.iter().enumerate().filter(|(_, b)| **b != 0) {
        pec_edges.push(edge_coordinates(&mesh.axes, &grid, idx)?);
    }
    let mut results = Vec::new();
    let mut max_discrepancy = 0.0_f64;
    for cond in items(Some(canonical_conductors))? {
        let cond = as_dict(&cond)?;
        let cid = key(cond, "id")?.clone();
        let b_can = key(cond, "bounds_m")?;
        let mut edges: Vec<([f64; 3], [f64; 3])> = Vec::new();
        for (_, lo, hi) in &pec_edges {
            let mut within = true;
            for q in 0..3 {
                if !(float_at(b_can, 2 * q)? - tolerance - 1e-12 <= lo[q]
                    && hi[q] <= float_at(b_can, 2 * q + 1)? + tolerance + 1e-12)
                {
                    within = false;
                    break;
                }
            }
            if !within {
                continue;
            }
            // A sheet conductor rejects edges off its plane by more than the tolerance.
            let mut off_plane = false;
            for (q, &start) in lo.iter().enumerate() {
                let low = float_at(b_can, 2 * q)?;
                if low == float_at(b_can, 2 * q + 1)? && (start - low).abs() > tolerance + 1e-12 {
                    off_plane = true;
                    break;
                }
            }
            if !off_plane {
                edges.push((*lo, *hi));
            }
        }
        if edges.is_empty() {
            results.push(ConductorExtent::Missing { id: cid });
            max_discrepancy = f64::INFINITY;
            continue;
        }
        let lo_rec = [0, 1, 2].map(|q| {
            edges[1..]
                .iter()
                .fold(edges[0].0[q], |m, e| min2(m, e.0[q]))
        });
        let hi_rec = [0, 1, 2].map(|q| {
            edges[1..]
                .iter()
                .fold(edges[0].1[q], |m, e| max2(m, e.1[q]))
        });
        let b_rec = [
            lo_rec[0], hi_rec[0], lo_rec[1], hi_rec[1], lo_rec[2], hi_rec[2],
        ];
        let mut face_errors = [0.; 6];
        for (q, slot) in face_errors.iter_mut().enumerate() {
            *slot = (b_rec[q] - float_at(b_can, q)?).abs();
        }
        let worst = face_errors[1..]
            .iter()
            .fold(face_errors[0], |m, &x| max2(m, x));
        max_discrepancy = max2(max_discrepancy, worst);
        results.push(ConductorExtent::Found {
            id: cid,
            canonical_bounds: b_can.clone(),
            reconstructed_bounds: b_rec,
            face_errors_m: face_errors,
            max_discrepancy_m: worst,
        });
    }
    let all_found = !results.is_empty()
        && results
            .iter()
            .all(|r| matches!(r, ConductorExtent::Found { .. }));
    Ok(ConductorExtents {
        conductors: results,
        max_discrepancy_m: max_discrepancy,
        all_found,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DielectricVolume {
    pub compiled_volume_m3: f64,
    pub canonical_volume_m3: f64,
    pub absolute_error_m3: f64,
    pub relative_error: f64,
}

/// Reverse-check dielectric volume by integrating compiled Yee masses: each
/// component's filled fraction `(eps-1)/(eps_r-1)`, clipped at zero, weighted
/// by edge volume and averaged over the three components.
pub fn reverse_check_dielectric_volume(
    mesh: &CompiledMesh<'_>,
    canonical_volume: f64,
    relative_permittivity: f64,
) -> Result<DielectricVolume, AnalysisError> {
    let grid = edge_grid(&mesh.axes)?;
    require_len("mass", mesh.mass.len(), grid.ne)?;
    let mut total = 0.0;
    let contrast = relative_permittivity - 1.0;
    for k in 0..3 {
        let volumes = edge_volumes(&mesh.axes, k);
        let mass = &mesh.mass[grid.eoff[k]..grid.eoff[k] + grid.ecounts[k]];
        let weighted: Vec<f64> = mass
            .iter()
            .zip(&volumes)
            .map(|(&m, &v)| {
                let eps = m / (EPS0 * v);
                let x = (eps - 1.0) / contrast;
                // np.maximum(0.0, x) propagates NaN.
                let fraction = if x.is_nan() || x > 0. { x } else { 0. };
                fraction * v
            })
            .collect();
        total += numpy_sum(&weighted) / 3.0;
    }
    Ok(DielectricVolume {
        compiled_volume_m3: total,
        canonical_volume_m3: canonical_volume,
        absolute_error_m3: (total - canonical_volume).abs(),
        relative_error: (total - canonical_volume).abs() / max2(canonical_volume, 1e-30),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub enum PortLocation {
    /// `mesh.port_indices` is empty; `max_discrepancy_m` is infinite.
    Missing,
    Found {
        canonical_bounds: Value,
        reconstructed_bounds: [f64; 6],
        face_errors_m: [f64; 6],
        max_discrepancy_m: f64,
        within_bound: bool,
        port_edge_count: usize,
    },
}

/// Reverse-check port edge coordinates from `mesh.port_indices` against the
/// canonical port bounds within `tolerance_m` (default: half the largest cell).
pub fn reverse_check_port_location(
    mesh: &CompiledMesh<'_>,
    canonical_sheet_bounds: &Value,
    tolerance_m: Option<f64>,
) -> Result<PortLocation, AnalysisError> {
    if mesh.port_indices.is_empty() {
        return Ok(PortLocation::Missing);
    }
    let grid = edge_grid(&mesh.axes)?;
    let mut coords = Vec::with_capacity(mesh.port_indices.len());
    for &idx in mesh.port_indices {
        coords.push(edge_coordinates(&mesh.axes, &grid, idx)?);
    }
    let lo_rec = [0, 1, 2].map(|q| {
        coords[1..]
            .iter()
            .fold(coords[0].1[q], |m, c| min2(m, c.1[q]))
    });
    let hi_rec = [0, 1, 2].map(|q| {
        coords[1..]
            .iter()
            .fold(coords[0].2[q], |m, c| max2(m, c.2[q]))
    });
    let b_rec = [
        lo_rec[0], hi_rec[0], lo_rec[1], hi_rec[1], lo_rec[2], hi_rec[2],
    ];
    let mut face_errors = [0.; 6];
    for (q, slot) in face_errors.iter_mut().enumerate() {
        *slot = (b_rec[q] - float_at(canonical_sheet_bounds, q)?).abs();
    }
    let max_err = face_errors[1..]
        .iter()
        .fold(face_errors[0], |m, &x| max2(m, x));
    let tol = tolerance_m.unwrap_or_else(|| half_largest_cell(&mesh.axes));
    Ok(PortLocation::Found {
        canonical_bounds: canonical_sheet_bounds.clone(),
        reconstructed_bounds: b_rec,
        face_errors_m: face_errors,
        max_discrepancy_m: max_err,
        within_bound: max_err <= tol + 1e-12,
        port_edge_count: mesh.port_indices.len(),
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PecConstraints {
    pub pec_edge_count: usize,
    pub is_binary_mask: bool,
    pub max_dielectric_loss: f64,
    pub max_relative_permittivity: f64,
    pub pec_valid: bool,
}

/// PEC conductors must be binary constraints, not finite lossy dielectric:
/// a 0/1 mask, at least one PEC edge, zero dielectric loss and relative
/// permittivity below 100 at every PEC edge.
pub fn verify_pec_constraints(mesh: &CompiledMesh<'_>) -> Result<PecConstraints, AnalysisError> {
    let grid = edge_grid(&mesh.axes)?;
    require_len("pec", mesh.pec.len(), grid.ne)?;
    require_len("mass", mesh.mass.len(), grid.ne)?;
    let pec_indices: Vec<usize> = (0..mesh.pec.len()).filter(|&i| mesh.pec[i] != 0).collect();
    let is_binary = mesh.pec.iter().all(|&b| b == 0 || b == 1);
    let mut max_loss = 0.0;
    if let Some(loss) = mesh.dielectric_loss {
        require_len("dielectric_loss", loss.len(), grid.ne)?;
        let at_pec: Vec<f64> = pec_indices.iter().map(|&i| loss[i]).collect();
        max_loss = numpy_max(&at_pec).ok_or_else(|| {
            AnalysisError::new(
                ErrorKind::Value,
                "zero-size array to reduction operation maximum which has no identity",
            )
        })?;
    }
    let volumes: Vec<Vec<f64>> = (0..3).map(|k| edge_volumes(&mesh.axes, k)).collect();
    let mut max_eps = 0.0;
    for &idx in &pec_indices {
        let k = if idx < grid.eoff[1] {
            0
        } else if idx < grid.eoff[2] {
            1
        } else {
            2
        };
        let eps_r = mesh.mass[idx] / (EPS0 * volumes[k][idx - grid.eoff[k]]);
        max_eps = max2(max_eps, eps_r);
    }
    Ok(PecConstraints {
        pec_edge_count: pec_indices.len(),
        is_binary_mask: is_binary,
        max_dielectric_loss: max_loss,
        max_relative_permittivity: max_eps,
        pec_valid: is_binary && !pec_indices.is_empty() && max_loss == 0.0 && max_eps < 100.0,
    })
}
