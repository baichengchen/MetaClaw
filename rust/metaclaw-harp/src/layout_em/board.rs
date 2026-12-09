//! Additive board-artwork compiler. The legacy compiler is deliberately kept
//! separate so its admission order and native lowering remain unchanged.
use super::*;
use geometry::{via_compile,via_round};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const BOUNDS_TOLERANCE_MM: f64 = 1e-9;

/// Arithmetic-derived bounds share the nearest authored line within tolerance.
/// The authored artwork itself is never moved.
pub(super) fn snap_bound(value: f64, authored: &[f64]) -> f64 {
    authored
        .iter()
        .copied()
        .filter(|x| (*x - value).abs() <= BOUNDS_TOLERANCE_MM)
        .min_by(|a, b| (a - value).abs().total_cmp(&(b - value).abs()))
        .unwrap_or(value)
}

#[derive(Clone, Copy, Debug)]
struct Coordinate(f64);
impl PartialEq for Coordinate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Coordinate {}
impl PartialOrd for Coordinate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Coordinate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

pub(super) struct Polygon {
    pub(super) id: String,
    ground: bool,
    pub(super) rings: Vec<Vec<[f64; 2]>>,
    pub(super) rectangles: Vec<[f64; 4]>,
}
struct Port {
    owner: usize,
    at: [f64; 2],
    aperture: [f64; 6],
    reference_ohms: f64,
}

/// A capture may drive any authored port P1..PN, but never one absent from the roster.
pub(super) fn capture_port_in_roster(port: &str, ports: &Value) -> Result<()> {
    let count = ports.as_array().map_or(0, Vec::len);
    match port.strip_prefix('P').and_then(|n| n.parse::<usize>().ok()) {
        Some(n) if n >= 1 && n <= count && port == format!("P{n}") => Ok(()),
        _ => Err("Capture excitation names a port absent from the request".into()),
    }
}

pub(super) fn reference_ohms(port: &Value) -> Result<f64> {
    match port.get("reference_ohms") {
        None => Ok(50.),
        Some(value) => value
            .as_f64()
            .filter(|r| r.is_finite() && *r > 0.)
            .ok_or_else(|| "Port reference_ohms must be positive and finite".into()),
    }
}

pub(super) fn edges(ring: &[[f64; 2]]) -> impl Iterator<Item = (&[f64; 2], &[f64; 2])> {
    ring.iter()
        .zip(ring.iter().cycle().skip(1))
        .take(ring.len())
}
fn touches(a: &[f64; 2], b: &[f64; 2], c: &[f64; 2], d: &[f64; 2]) -> bool {
    (0..2).all(|k| a[k].min(b[k]) <= c[k].max(d[k]) && c[k].min(d[k]) <= a[k].max(b[k]))
}
fn on_boundary(p: [f64; 2], ring: &[[f64; 2]]) -> bool {
    edges(ring).any(|(a, b)| (0..2).all(|k| a[k].min(b[k]) <= p[k] && p[k] <= a[k].max(b[k])))
}
fn ring(v: &Value) -> Result<Vec<[f64; 2]>> {
    let rows = v
        .as_array()
        .filter(|a| (4..=1024).contains(&a.len()))
        .ok_or("An orthogonal board ring needs 4..1024 vertices")?;
    let mut points: Vec<[f64; 2]> = rows.iter().map(numbers).collect::<Result<_>>()?;
    for point in &mut points {
        for coordinate in point {
            if *coordinate == 0. {
                *coordinate = 0.;
            }
        }
    }
    let segments: Vec<_> = edges(&points).collect();
    if segments
        .iter()
        .any(|(a, b)| (a[0] == b[0]) == (a[1] == b[1]))
    {
        return Err("Only nonzero orthogonal board edges are supported".into());
    }
    for (i, (a, b)) in segments.iter().enumerate() {
        let c = points[(i + 2) % points.len()];
        // Consecutive collinear edges may continue but must never backtrack.
        if (a[0] == b[0] && b[0] == c[0] && (b[1] - a[1]) * (c[1] - b[1]) <= 0.)
            || (a[1] == b[1] && b[1] == c[1] && (b[0] - a[0]) * (c[0] - b[0]) <= 0.)
        {
            return Err("Self-intersecting board ring refused".into());
        }
        for (j, (c, d)) in segments.iter().enumerate().skip(i + 1) {
            if j != i + 1 && !(i == 0 && j == segments.len() - 1) && touches(a, b, c, d) {
                return Err("Self-intersecting board ring refused".into());
            }
        }
    }
    let area: f64 = segments
        .iter()
        .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
        .sum();
    if area.abs() < 1e-8 {
        return Err("Zero-area board ring refused".into());
    }
    Ok(points)
}

/// Exact even/odd scan conversion on authored lines, followed by vertical
/// coalescing. Holes remove metal; this never fills a ring's bounding box.
pub(super) fn rectangles(rings: &[Vec<[f64; 2]>]) -> Result<Vec<[f64; 4]>> {
    let mut events = BTreeMap::<Coordinate, Vec<Coordinate>>::new();
    for ring in rings {
        for (a, b) in edges(ring) {
            if a[0] == b[0] {
                events
                    .entry(Coordinate(a[1]))
                    .or_default()
                    .push(Coordinate(a[0]));
                events
                    .entry(Coordinate(b[1]))
                    .or_default()
                    .push(Coordinate(b[0]));
            }
        }
    }
    let levels: Vec<_> = events.into_iter().collect();
    let mut active = BTreeSet::new();
    let mut previous = BTreeMap::<(Coordinate, Coordinate), usize>::new();
    let mut out: Vec<[f64; 4]> = Vec::new();
    for pair in levels.windows(2) {
        let (y, xs) = &pair[0];
        for x in xs {
            if !active.insert(*x) {
                active.remove(x);
            }
        }
        let xs: Vec<_> = active.iter().copied().collect();
        if xs.len() % 2 != 0 {
            return Err("Invalid board ring fill".into());
        }
        let mut next = BTreeMap::new();
        for span in xs.as_chunks::<2>().0 {
            let key = (span[0], span[1]);
            let index = if let Some(&index) = previous.get(&key) {
                out[index][3] = pair[1].0.0;
                index
            } else {
                if out.len() >= 262_144 {
                    return Err("Lowered board exceeds 262144 conductors".into());
                }
                out.push([span[0].0, span[1].0, y.0, pair[1].0.0]);
                out.len() - 1
            };
            next.insert(key, index);
        }
        previous = next;
    }
    Ok(out)
}

pub(super) fn polygon(v: &Value, bounds: [f64; 4]) -> Result<Polygon> {
    object(v, &["id", "layer", "points_mm", "holes_mm"])?;
    let id = identifier(&v["id"])?.to_string();
    let ground = match v["layer"].as_str() {
        Some("ground") => true,
        Some("signal") => false,
        _ => return Err("Board layer must be signal or ground".into()),
    };
    let mut rings = vec![ring(&v["points_mm"])?];
    let holes = v["holes_mm"]
        .as_array()
        .filter(|a| a.len() <= 64)
        .ok_or("A board polygon permits at most 64 holes")?;
    for value in holes {
        let hole = ring(value)?;
        if !super::geometry::inside(hole[0], &rings[0])
            || on_boundary(hole[0], &rings[0])
            || edges(&hole).any(|(a, b)| edges(&rings[0]).any(|(c, d)| touches(a, b, c, d)))
        {
            return Err("Board hole must lie strictly inside its outer ring".into());
        }
        for other in &rings[1..] {
            if super::geometry::inside(hole[0], other)
                || super::geometry::inside(other[0], &hole)
                || edges(&hole).any(|(a, b)| edges(other).any(|(c, d)| touches(a, b, c, d)))
            {
                return Err("Board holes must not overlap or touch".into());
            }
        }
        rings.push(hole);
    }
    if rings
        .iter()
        .flatten()
        .any(|p| p[0] < bounds[0] || p[0] > bounds[1] || p[1] < bounds[2] || p[1] > bounds[3])
    {
        return Err("Board conductor lies outside the explicit substrate".into());
    }
    let rectangles = rectangles(&rings)?;
    Ok(Polygon {
        id,
        ground,
        rings,
        rectangles,
    })
}

pub(super) fn covers_line(rects: &[[f64; 4]], axis: usize, fixed: f64, lo: f64, hi: f64) -> bool {
    let transverse = 1 - axis;
    let mut spans: Vec<_> = rects
        .iter()
        .filter(|r| {
            r[2 * axis] <= fixed + BOUNDS_TOLERANCE_MM
                && fixed <= r[2 * axis + 1] + BOUNDS_TOLERANCE_MM
        })
        .map(|r| [r[2 * transverse], r[2 * transverse + 1]])
        .collect();
    spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut covered = lo;
    for span in spans {
        if span[1] < covered - BOUNDS_TOLERANCE_MM {
            continue;
        }
        if span[0] > covered + BOUNDS_TOLERANCE_MM {
            return false;
        }
        covered = covered.max(span[1]);
        if covered >= hi - BOUNDS_TOLERANCE_MM {
            return true;
        }
    }
    false
}
pub(super) fn covers_box(rects: &[[f64; 4]], b: [f64; 4]) -> bool {
    let mut xs = vec![b[0], b[1]];
    for r in rects {
        xs.extend([r[0], r[1]].into_iter().filter(|x| b[0] < *x && *x < b[1]));
    }
    xs.sort_by(f64::total_cmp);
    xs.dedup_by(|a, b| (*a - *b).abs() < BOUNDS_TOLERANCE_MM);
    // Check the ends too: a midpoint alone can hide an overhang of twice
    // the coordinate tolerance at the edge of a covered rectangle.
    [b[0], b[1]]
        .into_iter()
        .all(|x| covers_line(rects, 0, x, b[2], b[3]))
        && xs
            .windows(2)
            .all(|p| covers_line(rects, 0, (p[0] + p[1]) / 2., b[2], b[3]))
}
pub(super) fn intersects(r: &[f64; 4], b: &[f64; 6]) -> bool {
    (0..2).all(|a| r[2 * a] <= b[2 * a + 1] && b[2 * a] <= r[2 * a + 1])
}

pub(super) fn compile(input: &Value, factor: f64, frequencies: &[f64]) -> Result<Compiled> {
    let mut input_keys = vec![
        "schema",
        "project_id",
        "project_revision",
        "polygons",
        "substrate",
        "ports",
        "conductor_model",
        "frequencies_hz",
        "settings",
        "vias",
    ];
    if input.get("field_capture").is_some() {
        input_keys.push("field_capture");
    }
    if input.get(super::deembed_request::KEY).is_some() {
        input_keys.push(super::deembed_request::KEY);
    }
    object(input, &input_keys)?;
    if input["schema"] != BOARD_INPUT_SCHEMA || input["conductor_model"] != "pec" {
        return Err("This layout EM route requires explicit planar PEC conductors".into());
    }
    let project_id = identifier(&input["project_id"])?;
    let revision = integer(&input["project_revision"], 0, i32::MAX as u64)?;
    if factor != 0.5 && factor != 1. {
        return Err("Refinement is exactly 1 or 0.5".into());
    }
    let declared: Vec<f64> = input["frequencies_hz"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 41)
        .ok_or("One to 41 frequencies required")?
        .iter()
        .map(|v| number(v, 1e6, 100e9))
        .collect::<Result<_>>()?;
    if !declared.windows(2).all(|w| w[0] < w[1])
        || frequencies.is_empty()
        || frequencies.iter().any(|f| !declared.contains(f))
    {
        return Err(
            "Frequencies must be increasing, positive, and drawn from the authored sweep".into(),
        );
    }
    let maximum_frequency = *declared
        .last()
        .ok_or("At least one authored frequency is required")?;
    let substrate = &input["substrate"];
    object(
        substrate,
        &["epsilon_r", "loss_tangent", "thickness_mm", "bounds_mm"],
    )?;
    let er = number(&substrate["epsilon_r"], 1., 30.)?;
    let tand = number(&substrate["loss_tangent"], 0., 0.2)?;
    let height = number(&substrate["thickness_mm"], 0.05, 20.)?;
    if let Some(capture) = input.get("field_capture") {
        let spec = crate::two_port::capture::CaptureSpec::from_json(capture, height / 2.)
            .map_err(|error| error.to_string())?;
        capture_port_in_roster(&spec.port, &input["ports"])?;
    }
    let bounds: [f64; 4] = numbers(&substrate["bounds_mm"])?;
    if bounds[0] >= bounds[1] || bounds[2] >= bounds[3] {
        return Err("Positive substrate/ground dimensions required".into());
    }
    if tand > 0. && frequencies.len() != 1 {
        return Err(
            "Loss tangent is solved separately at each frequency, not used as a broadband material"
                .into(),
        );
    }
    let settings = &input["settings"];
    let mut setting_keys = vec![
        "max_cell_mm",
        "duration_ns",
        "air_padding_mm",
        "pml_cells",
        "cpu_threads",
        "max_wall_s",
        "memory_limit_mb",
    ];
    if settings.get("parallel_runs").is_some() {
        setting_keys.push("parallel_runs");
    }
    if settings.get("device").is_some() {
        setting_keys.push("device");
    }
    object(settings, &setting_keys)?;
    let device = super::resources::device(settings)?;
    let step = number(&settings["max_cell_mm"], 0.025, 5.)?;
    let padding = number(&settings["air_padding_mm"], 0.5, 100.)?;
    let pml = integer(&settings["pml_cells"], 4, 16)? as usize;
    let mut resources = super::resources::resolve(settings)?;
    let threads = resources.threads;
    let duration = number(&settings["duration_ns"], 0.1, 100.)?;
    let wall = number(&settings["max_wall_s"], 1., 604800.)?;
    let memory = resources.memory_bytes;
    let wavelength_mm = 299792458e3 / (maximum_frequency * er.sqrt());
    let step = step.min(height / 3.).min(wavelength_mm / 20.);
    let polys: Vec<_> = input["polygons"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 256)
        .ok_or("One to 256 conductor polygons required")?
        .iter()
        .map(|v| polygon(v, bounds))
        .collect::<Result<_>>()?;
    let mut ids = BTreeSet::new();
    if polys.iter().any(|p| !ids.insert(&p.id)) {
        return Err("Duplicate polygon identifier".into());
    }
    if !polys.iter().any(|p| p.ground) {
        return Err("At least one ground-layer polygon is required".into());
    }
    let ground: Vec<_> = polys
        .iter()
        .filter(|p| p.ground)
        .flat_map(|p| p.rectangles.iter().copied())
        .collect();
    let signal: Vec<_> = polys
        .iter()
        .filter(|p| !p.ground)
        .flat_map(|p| p.rectangles.iter().copied())
        .collect();
    let mut xp = vec![bounds[0], bounds[1]];
    let mut yp = vec![bounds[2], bounds[3]];
    for p in &polys {
        for v in p.rings.iter().flatten() {
            xp.push(v[0]);
            yp.push(v[1]);
        }
    }
    let authored = [xp.clone(), yp.clone()];
    let ports = input["ports"]
        .as_array()
        .filter(|p| p.len() >= 2)
        .ok_or("At least two ordered ports are required")?;
    if device != "cpu" && resources.report["parallel_runs_requested"].as_u64() == Some(0) {
        resources.report["parallel_runs_resolved"] = json!(
            ports
                .len()
                .checked_mul(3)
                .and_then(|n| n.checked_mul(if tand > 0. { declared.len() } else { 1 }))
                .ok_or("Port excitation count exceeds addressable memory")?
        );
    }
    let mut port_values = Vec::new();
    let mut line_modes = Vec::new();
    for (i, p) in ports.iter().enumerate() {
        let mut keys = vec!["id", "polygon_id", "at_mm", "width_mm", "axis", "kind"];
        if p.get("reference_ohms").is_some() {
            keys.push("reference_ohms");
        }
        if p.get("line_mode").is_some() {
            keys.push("line_mode");
        }
        object(p, &keys)?;
        if p["id"] != format!("P{}", i + 1) {
            return Err("Port order must be P1..PN".into());
        }
        let reference_ohms = reference_ohms(p)?;
        let owner = identifier(&p["polygon_id"])?;
        let owner = polys
            .iter()
            .position(|q| q.id == owner && !q.ground)
            .ok_or("Port signal polygon is missing")?;
        let raw_at: [f64; 2] = numbers(&p["at_mm"])?;
        let width = number(&p["width_mm"], 0.05, 100.)?;
        let axis = match p["axis"].as_str() {
            Some("x") => 0,
            Some("y") => 1,
            _ => return Err("Port axis must be x or y".into()),
        };
        let transverse = 1 - axis;
        let raw_lo = raw_at[transverse] - width / 2.;
        let raw_hi = raw_at[transverse] + width / 2.;
        let at = std::array::from_fn(|a| snap_bound(raw_at[a], &authored[a]));
        let lo = snap_bound(raw_lo, &authored[transverse]);
        let hi = snap_bound(raw_hi, &authored[transverse]);
        match p["kind"].as_str() {
            Some("edge_gap") => {
                if !polys[owner].rings.iter().any(|ring| {
                    edges(ring).any(|(v, w)| {
                        (v[axis] - raw_at[axis]).abs() <= BOUNDS_TOLERANCE_MM
                            && (w[axis] - raw_at[axis]).abs() <= BOUNDS_TOLERANCE_MM
                            && v[transverse].min(w[transverse]) <= raw_lo + BOUNDS_TOLERANCE_MM
                            && v[transverse].max(w[transverse]) >= raw_hi - BOUNDS_TOLERANCE_MM
                    })
                }) {
                    return Err("Gap port must span an authored conductor edge".into());
                }
            }
            Some("pad") => {}
            _ => return Err("Board port kind must be edge_gap or pad".into()),
        }
        // Validate the requested bounds too, so snapping to a different polygon's
        // coordinate cannot grant a second tolerance outside the owner's metal.
        if !covers_line(&polys[owner].rectangles, axis, raw_at[axis], raw_lo, raw_hi)
            || !covers_line(&polys[owner].rectangles, axis, at[axis], lo, hi)
        {
            return Err("Port aperture must lie fully on its signal polygon metal".into());
        }
        if !covers_line(&ground, axis, raw_at[axis], raw_lo, raw_hi)
            || !covers_line(&ground, axis, at[axis], lo, hi)
        {
            return Err("Port aperture must have ground-layer metal directly beneath it".into());
        }
        if let Some(mode) = super::mode::declaration(p, &signal, &ground, height, step, er)? {
            super::mode::add_mesh_points(&mode, &mut xp, &mut yp);
            line_modes.push(mode);
        }
        xp.push(at[0]);
        yp.push(at[1]);
        let b = if axis == 0 {
            yp.extend([lo, hi]);
            [at[0], at[0], lo, hi, 0., height]
        } else {
            xp.extend([lo, hi]);
            [lo, hi, at[1], at[1], 0., height]
        };
        port_values.push(Port {
            owner,
            at,
            aperture: b,
            reference_ohms,
        });
    }
    for (i, p) in port_values.iter().enumerate() {
        for q in &port_values[i + 1..] {
            if (0..3).all(|a| {
                p.aperture[2 * a] <= q.aperture[2 * a + 1] + 1e-9
                    && q.aperture[2 * a] <= p.aperture[2 * a + 1] + 1e-9
            }) {
                return Err("Touching or overlapping ports refused".into());
            }
        }
    }
    let vias = input["vias"]
        .as_array()
        .filter(|a| a.len() <= 256)
        .ok_or("At most 256 vias are permitted")?;
    let mut via_ids = BTreeSet::new();
    let mut via_boxes = Vec::new();
    let mut via_reports = Vec::new();
    let mut round_vias = Vec::new();
    let layer_data = [("ground",0.),("signal",height)];
    let snap_lines = if geometry::via_compile::has_snap(vias) {
        Some(geometry::via_compile::snap_lines([xp.clone(), yp.clone()], step)?)
    } else { None };
    for via in vias {
        let model = geometry::via_compile::model(via, &["id", "at_mm", "size_mm"], false, declared[0])?;
        let via_id = identifier(&via["id"])?;
        if !via_ids.insert(via_id) {
            return Err("Duplicate via identifier".into());
        }
        let at: [f64; 2] = numbers(&via["at_mm"])?;
        if let Some(round)=model.round {
            if input.get("field_capture").is_some() {return Err("Round vias with field_capture are not supported".into());}
            round.check_layers(via_id,&layer_data,[0.,height],[0.,height])?;
            round_vias.push((via_id,at,round));
            continue;
        }
        let (raw_bounds, b) = geometry::via_compile::bounds(at, &model, &authored, &snap_lines)?;
        if !covers_box(&signal, raw_bounds)
            || !covers_box(&ground, raw_bounds)
            || !covers_box(&signal, b)
            || !covers_box(&ground, b)
        {
            return Err("Both via ends must land fully on layer metal".into());
        }
        let via_bounds = [b[0], b[1], b[2], b[3], 0., height];
        if let Some(report) = geometry::via_compile::report(via, &model, raw_bounds, via_bounds) {
            via_reports.push(report);
        }
        for (i, port) in port_values.iter().enumerate() {
            if polys[port.owner]
                .rectangles
                .iter()
                .any(|r| intersects(r, &via_bounds))
            {
                return Err(format!(
                    "Via {via_id} shorts port P{} signal polygon {} to ground",
                    i + 1,
                    polys[port.owner].id
                ));
            }
        }
        if port_values.iter().any(|p| intersects(&b, &p.aperture)) {
            return Err("Via must not touch a port aperture".into());
        }
        xp.extend([b[0], b[1]]);
        yp.extend([b[2], b[3]]);
        via_boxes.push(b);
    }
    for mode in &line_modes {
        let axis = mode["axis"]
            .as_u64()
            .ok_or("Line-mode axis must be an integer from 0 to 1")?;
        if axis > 1 {
            return Err("Line-mode axis must be 0 or 1".into());
        }
        let a = axis as usize;
        let transverse = 1 - a;
        let at: [f64; 2] = numbers(&mode["at_mm"])?;
        let sign = mode["sign"]
            .as_f64()
            .ok_or("Line-mode sign must be numeric")?;
        let reach = mode["plane_offset_mm"]
            .as_f64()
            .ok_or("Line-mode plane_offset_mm must be numeric")?
            + mode["probe_spacing_mm"]
                .as_f64()
                .ok_or("Line-mode probe_spacing_mm must be numeric")?
            + mode["margin_mm"]
                .as_f64()
                .ok_or("Line-mode margin_mm must be numeric")?;
        let half = mode["width_mm"]
            .as_f64()
            .ok_or("Line-mode width_mm must be numeric")?
            / 2.;
        for via in &via_boxes {
            if via[2 * a] <= at[a].max(at[a] + sign * reach) + BOUNDS_TOLERANCE_MM
                && via[2 * a + 1] >= at[a].min(at[a] + sign * reach) - BOUNDS_TOLERANCE_MM
                && via[2 * transverse] <= at[transverse] + half + BOUNDS_TOLERANCE_MM
                && via[2 * transverse + 1] >= at[transverse] - half - BOUNDS_TOLERANCE_MM
            {
                return Err("Line-mode uniform trace must not contain a via".into());
            }
        }
    }
    let minimum_interval = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < BOUNDS_TOLERANCE_MM);
        v.windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min)
    };
    let feature = minimum_interval(&mut xp)
        .min(minimum_interval(&mut yp))
        .min(height);
    if feature < 0.01 {
        return Err("Minimum supported planar feature/gap is 0.01 mm".into());
    }
    let air_cap = 299792458e3 / maximum_frequency / 20. * factor;
    let graded = [
        super::board_mesh::axis(xp, step, padding, pml, factor, air_cap)?,
        super::board_mesh::axis(yp, step, padding, pml, factor, air_cap)?,
        super::board_mesh::axis(vec![0., height], step, padding, pml, factor, air_cap)?,
    ];
    let largest_ratio = graded
        .iter()
        .map(|a| a.largest_interior_neighbor_ratio)
        .fold(1., f64::max);
    let minimum_interior = graded
        .iter()
        .map(|a| a.minimum_interior_cell_mm)
        .fold(f64::INFINITY, f64::min);
    let maximum_interior = graded
        .iter()
        .map(|a| a.maximum_interior_cell_mm)
        .fold(0., f64::max);
    let axes = graded.map(|a| a.lines);
    let counts = axes.each_ref().map(|a| a.len() - 1);
    let cells = counts.iter().product::<usize>();
    if cells as u64 * 800 > memory {
        return Err(format!(
            "Mesh needs {cells} cells; coarsen it or raise the explicit memory budget"
        ));
    }
    let dt = 0.8
        / (299792458.
            * axes
                .iter()
                .map(|a| {
                    1. / a
                        .windows(2)
                        .map(|w| w[1] - w[0])
                        .fold(f64::INFINITY, f64::min)
                        .powi(2)
                })
                .sum::<f64>()
                .sqrt());
    let steps = (duration * 1e-9 / dt).ceil() as usize;
    if steps > 2_000_000 {
        return Err("Requested horizon exceeds 2000000 time steps; no automatic shortening".into());
    }
    let mut windows=[Vec::new(),Vec::new()];
    let mut entries=via_round::Entries::default();
    let overrides=if !round_vias.is_empty() {
        let mm:[Vec<f64>;3]=axes.each_ref().map(|a|a.iter().map(|x|x*1e3).collect());
        let apertures:Vec<_>=port_values.iter().map(|p|p.aperture).collect();
        let mut cuts=[via_round::LayerCuts::default(),via_round::LayerCuts::default()];
        let span=[0.,height];
        let metal=[&ground[..],&signal[..]];
        let planes=[via_compile::layer_node(&mm[2],0.)?,via_compile::layer_node(&mm[2],height)?];
        for (id,at,round) in &round_vias {
            round.add_cuts(id,*at,bounds,&layer_data,&mut cuts)?;
            round.check_windows(id,*at,&mm,&layer_data,&apertures)?;
        }
        for (i,cut) in cuts.iter_mut().enumerate() {
            cut.add_windows(&mm)?;
            windows[i]=cut.windows.iter().map(|&w|via_round::bounds(&mm,w)).collect();
            cut.emit(&mm,planes[i],metal[i],&mut entries)?;
        }
        let mut existing=via_boxes.clone();
        for (id,at,round) in &round_vias {
            let cal=via_compile::bind_round(round,id,*at,span,bounds,&mm,&apertures)?;
            let xy=via_round::bounds(&mm,cal.nodes);
            let b=[xy[0],xy[1],xy[2],xy[3],0.,height];
            for i in 0..2 {
                via_compile::layer_contact(&cal,&mm,&cuts[i],metal[i],true,id,layer_data[i].0)?;
            }
            if existing.iter().any(|r|intersects(r,&b)) {return Err("Overlapping vias require coupled metric calibration".into());}
            existing.push(xy);
            let pad=round.circles(*at).find(|(layer,_,pad)|*layer=="signal"&&*pad).map(|(_,c,_)|c);
            for (i,port) in port_values.iter().enumerate() {
                if polys[port.owner].rectangles.iter().any(|r|intersects(r,&b)||pad.is_some_and(|c|c.touches(*r))) {
                    return Err(format!("Via {id} shorts port P{} signal polygon {} to ground",i+1,polys[port.owner].id));
                }
            }
            cal.emit(planes,|z|planes.contains(&z),&mut entries)?;
            via_reports.push(via_compile::round_report(round,via_compile::RoundPlacement{at:*at,span,connected:&[0,1],planes},&mm,&cal,&entries));
        }
        Some(entries.json()?)
    } else { None };
    let mut conductors = Vec::new();
    let mut positive = vec![Vec::<String>::new(); ports.len()];
    let mut negative = vec![Vec::<String>::new(); ports.len()];
    for (index, poly) in polys.iter().enumerate() {
        let z = if poly.ground { 0. } else { height * 1e-3 };
        let fragments;
        let cuts=&windows[usize::from(!poly.ground)];
        let rectangles=if cuts.is_empty() { &poly.rectangles } else {
            fragments=poly.rectangles.iter().flat_map(|&r|via_round::fragments(r,cuts)).collect();
            &fragments
        };
        for (j, r) in rectangles.iter().enumerate() {
            let id = format!("board_polygon_{index}_{j}");
            for (i, p) in port_values.iter().enumerate() {
                if intersects(r, &p.aperture) {
                    if poly.ground {
                        negative[i].push(id.clone());
                    } else if p.owner == index {
                        positive[i].push(id.clone());
                    }
                }
            }
            conductors.push(json!({"id":id,"kind":"sheet","role":"fixed","bounds_m":[r[0]*1e-3,r[1]*1e-3,r[2]*1e-3,r[3]*1e-3,z,z]}));
        }
    }
    for (i, b) in via_boxes.iter().enumerate() {
        conductors.push(json!({"id":format!("board_via_{i}"),"kind":"solid","role":"fixed","bounds_m":[b[0]*1e-3,b[1]*1e-3,b[2]*1e-3,b[3]*1e-3,0.,height*1e-3]}));
    }
    if conductors.len() > 262_144 {
        return Err("Lowered board exceeds 262144 conductors".into());
    }
    let source_center = (declared[0] + maximum_frequency) / 2.;
    let source_width = (maximum_frequency - declared[0]).max(source_center * 0.5);
    let sigma = 2. * std::f64::consts::PI * frequencies[0] * 8.8541878128e-12 * er * tand;
    let mut cases = Vec::new();
    for (i, p) in port_values.iter().enumerate() {
        if positive[i].is_empty()
            || positive[i].len() > 262_144
            || negative[i].is_empty()
            || negative[i].len() > 262_144
        {
            return Err("Port contact lowering requires 1..262144 conductors per terminal".into());
        }
        let port = json!({"id":format!("P{}",i+1),"type":"lumped","reference_ohm":p.reference_ohms,"positive_conductor_ids":positive[i],"negative_conductor_ids":negative[i],"sheet_bounds_m":p.aperture.map(|x| x*1e-3),"integration_line_m":[[p.at[0]*1e-3,p.at[1]*1e-3,height*1e-3],[p.at[0]*1e-3,p.at[1]*1e-3,0.]],"deembed_m":0.,"representation":"uniform_current_profile_v1"});
        let scene = json!({"schema":"metaclaw.antenna-scene/1","id":project_id,"revision":revision,"name":"Drawn planar layout EM","units":"m","provenance":{"compiler":COMPILER,"source_schema":BOARD_INPUT_SCHEMA},"materials":[{"id":"substrate","epsilon_r":er,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":sigma}}],"dielectrics":[{"id":"substrate","material_id":"substrate","bounds_m":[bounds[0]*1e-3,bounds[1]*1e-3,bounds[2]*1e-3,bounds[3]*1e-3,0.,height*1e-3]}],"conductors":conductors,"initial_conductor_ids":[],"ports":[port],"frequencies_hz":frequencies,"targets":frequencies.iter().enumerate().map(|(k,f)| json!({"id":format!("f{k}"),"start_hz":f,"stop_hz":f,"max_s11_db":-1.,"weight":1.})).collect::<Vec<_>>(),"mesh":{"axes_m":{"x":axes[0],"y":axes[1],"z":axes[2]},"pml_cells":pml},"boundary":{"type":"open","padding_m":padding*1e-3}});
        cases.push(json!({"scene":scene,"candidate":{"id":"drawn","conductor_ids":[]},"settings":{"source_frequency_hz":source_center,"source_width_hz":source_width,"source_amplitude":1.},"resource":{"dt_seconds":dt,"required_time_steps_per_forward":steps}}));
    }
    if let Some(overrides)=&overrides {
        for case in &mut cases {case["scene"]["edge_overrides"]=overrides.clone();}
    }
    let mut native = json!({"cases":cases,"design_revision":format!("{project_id}:{revision}"),"compiler_version":COMPILER,"frequencies_hz":frequencies,"settings":{"device":device,"mode":"direct","precision":"float64","cpu_threads":threads,"chunk_steps":64,"max_wall_s":wall,"memory_limit_bytes":memory,"output_dir":"layout-em-native"}});
    if !line_modes.is_empty() {
        if device == "cpu" {
            return Err("Line-mode observation requires the CUDA worker; no CPU fallback".into());
        }
        let loss_length = super::mode::loss_length(&line_modes, bounds);
        for plan in &mut line_modes {
            plan["loss_length_m"] = json!(loss_length);
        }
        native["line_mode_probes"] = json!(line_modes);
    }
    if device != "cpu" {
        // The actual queue and executor both cap this request by free device
        // memory. Keep the GPU bound independent of small host budgets, and
        // permit larger host-admitted boards beyond the standalone 4-GiB cap.
        native["settings"]["device_memory_limit_bytes"] = json!(memory.max(4 * 1024 * 1024 * 1024));
    }
    let widths: Vec<f64> = axes
        .iter()
        .flat_map(|a| a.windows(2).map(|w| (w[1] - w[0]) * 1e3))
        .collect();
    let mut compiled = Compiled {
        input: input.clone(),
        native,
        mesh: json!({"resource_resolution":resources.report,"cells_xyz":counts,"cells":cells,"interior_target_cell_mm":step*factor,"minimum_cell_mm":widths.iter().copied().fold(f64::INFINITY,f64::min),"maximum_cell_mm":widths.iter().copied().fold(0.,f64::max),"refinement_factor":factor,"minimum_cells_per_feature":if factor==1. {1} else {2},"mesh_rule":"per-interval-graded/1","largest_interior_neighbor_ratio":largest_ratio,"minimum_interior_cell_mm":minimum_interior,"maximum_interior_cell_mm":maximum_interior,"dt_seconds":dt,"time_steps":steps,"metal_rectangles":conductors.len(),"material_conductivity_s_m":sigma}),
    };
    if !via_reports.is_empty() { compiled.mesh["via_models"] = json!(via_reports); }
    Ok(compiled)
}
