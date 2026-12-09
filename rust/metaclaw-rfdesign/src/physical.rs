//! Deterministic physical generation, connectivity, ports and ownership.
//!
//! Pure port of `python/metaclaw_core/rfdesign/physical.py` (Command 05
//! foundation slice). Geometry is axis-aligned boxes on the fabrication grid;
//! integer grid coordinates are authoritative, so contact tests are exact. Three
//! realizations are kept apart in every record:
//!
//! - `generated_geometry`: actual conductors and dielectrics that were built;
//! - `future_device_insertion`: reserved amplifier/phase-cell footprints with
//!   terminals but no device, model or electrical behaviour;
//! - `analysis_object`: port sheets, which are simulation objects, not metal.
//!
//! The contact check is a project geometry check. It is not foundry DRC or LVS.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use serde_json::{Value, json};

use crate::design::effective_parameters;
use crate::records::{Error, Result, issue, number, rows, s, sorted_issues};
use crate::technology::{layer_z_grid, to_grid};

pub const PHYSICAL_SCHEMA: &str = "metahz.rfdesign-physical-model/v1";
pub const REALIZATIONS: [&str; 3] = [
    "generated_geometry",
    "future_device_insertion",
    "analysis_object",
];
pub const CONDUCTOR_KINDS: [&str; 4] = ["conductor_rectangle", "pad", "ground_region", "via"];
pub const WAVE_DEFINITION: &str = "rms_real_reference_power";

const ROWS: usize = 4;
const COLUMNS: usize = 4;
const CHANNEL_COUNT: usize = ROWS * COLUMNS;
const GENERATED: &str = "generated_geometry";
const FUTURE: &str = "future_device_insertion";
const ANALYSIS: &str = "analysis_object";
const UNRESOLVED: &str = "requires_model_boundary_confirmation";
const PREFIXES: [&str; 4] = ["ant_", "feed_", "pa_", "pc_"];

/// Original Python constants (`PLACEHOLDER_STATUS`, `CONVENTION_RECORD`,
/// `COORDINATE_CONVENTION`), exported once as exact JSON.
fn constants() -> &'static Value {
    static CONSTANTS: OnceLock<Value> = OnceLock::new();
    CONSTANTS.get_or_init(|| {
        serde_json::from_str(include_str!("assets/physical_constants.json"))
            .expect("embedded physical constants are valid JSON")
    })
}

fn placeholder_status() -> Value {
    constants()["placeholder_status"].clone()
}

/// Stable scalar channel IDs `ch_00` .. `ch_15`, index `i = 4*r + c`.
fn channel_ids() -> Vec<String> {
    (0..CHANNEL_COUNT)
        .map(|index| format!("ch_{index:02}"))
        .collect()
}

fn fail(message: impl Into<String>, path: &str, related: &[&str]) -> Error {
    Error::new("GEOMETRY_INVALID", message, path)
        .related(related.iter().map(|v| v.to_string()).collect())
}

/// A missing record key; the Python builder raises `KeyError` here, which the
/// project layer reports as a malformed record.
fn key_error(key: &str) -> Error {
    Error::new(
        "INVALID_TYPE",
        format!("malformed record: KeyError('{key}')"),
        "project",
    )
}

fn none_key() -> Error {
    Error::new(
        "INVALID_TYPE",
        "malformed record: KeyError(None)",
        "project",
    )
}

fn empty_sequence() -> Error {
    Error::new(
        "INVALID_TYPE",
        "malformed record: ValueError('max() arg is an empty sequence')",
        "project",
    )
}

fn param(values: &BTreeMap<String, f64>, key: &str) -> Result<f64> {
    values.get(key).copied().ok_or_else(|| key_error(key))
}

fn field(record: &Value, key: &str) -> Result<Value> {
    record.get(key).cloned().ok_or_else(|| key_error(key))
}

/// Python floor division `a // b`.
fn floor_div(a: i64, b: i64) -> i64 {
    let quotient = a / b;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        quotient - 1
    } else {
        quotient
    }
}

/// Python `round(value, 11)`: the exact binary value rounded to eleven decimals
/// (ties to even), then converted back with correct rounding.
fn round11(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{value:.11}").parse().unwrap_or(value)
}

fn pow2(exponent: i32) -> f64 {
    if exponent >= -1022 {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (exponent + 1074))
    }
}

/// Exponent of C `frexp` (mantissa in [0.5, 1)) for a finite positive value.
fn frexp_exponent(value: f64) -> i32 {
    let biased = ((value.to_bits() >> 52) & 0x7ff) as i32;
    if biased == 0 {
        return frexp_exponent(value * pow2(54)) - 54;
    }
    biased - 1022
}

/// CPython 3.11 `vector_norm` behind `math.dist` and `math.hypot`: scaled
/// Veltkamp-Dekker squaring, compensated summation and a differential square
/// root correction.
fn vector_norm(values: &mut [f64], max: f64, found_nan: bool) -> f64 {
    const T27: f64 = 134217729.0;
    if max.is_infinite() {
        return max;
    }
    if found_nan {
        return f64::NAN;
    }
    if max == 0.0 || values.len() <= 1 {
        return max;
    }
    let max_e = frexp_exponent(max);
    if max_e < -1023 {
        for value in values.iter_mut() {
            *value /= f64::MIN_POSITIVE;
        }
        return f64::MIN_POSITIVE * vector_norm(values, max / f64::MIN_POSITIVE, found_nan);
    }
    let scale = pow2(-max_e);
    let (mut csum, mut frac1, mut frac2, mut frac3) = (1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &value in values.iter() {
        let x = value * scale;
        let t = x * T27;
        let hi = t - (t - x);
        let lo = x - hi;
        let x = hi * hi;
        let old = csum;
        csum += x;
        frac1 += (old - csum) + x;
        let x = 2.0 * hi * lo;
        let old = csum;
        csum += x;
        frac2 += (old - csum) + x;
        frac3 += lo * lo;
    }
    let h = (csum - 1.0 + (frac1 + frac2 + frac3)).sqrt();
    let t = h * T27;
    let hi = t - (t - h);
    let lo = h - hi;
    let x = -hi * hi;
    let old = csum;
    csum += x;
    frac1 += (old - csum) + x;
    let x = -2.0 * hi * lo;
    let old = csum;
    csum += x;
    frac2 += (old - csum) + x;
    let x = -lo * lo;
    let old = csum;
    csum += x;
    frac3 += (old - csum) + x;
    let x = csum - 1.0 + (frac1 + frac2 + frac3);
    (h + x / (2.0 * h)) / scale
}

fn norm_of(mut values: Vec<f64>) -> f64 {
    let mut max = 0.0_f64;
    let mut found_nan = false;
    for value in values.iter_mut() {
        *value = value.abs();
        found_nan |= value.is_nan();
        if *value > max {
            max = *value;
        }
    }
    vector_norm(&mut values, max, found_nan)
}

/// Python `math.dist(p, q)`.
fn dist(p: &[f64], q: &[f64]) -> f64 {
    norm_of(p.iter().zip(q).map(|(a, b)| a - b).collect())
}

/// Python `math.hypot(*values)`.
fn hypot(values: &[f64]) -> f64 {
    norm_of(values.to_vec())
}

/// Python truthiness of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(n) => n.as_f64().is_some_and(|v| v != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn floats(value: &Value) -> Vec<f64> {
    rows(value)
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect()
}

/// Python list equality for numeric lists (`1 == 1.0`).
fn same_list(a: &Value, b: &Value) -> bool {
    let (a, b) = (rows(a), rows(b));
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| match (x.as_f64(), y.as_f64()) {
                (Some(x), Some(y)) => x == y,
                _ => x == y,
            })
}

fn grid_box(shape: &Value) -> [f64; 6] {
    let values = floats(&shape["bbox_grid"]);
    std::array::from_fn(|i| values.get(i).copied().unwrap_or(f64::NAN))
}

fn created(master_id: &str, parameters: &[&str]) -> Value {
    json!({"master_id": master_id, "parameters": parameters})
}

fn diag(
    code: &str,
    message: &str,
    path: &str,
    severity: &str,
    commands: &[&str],
    repair: &str,
    related: Vec<String>,
) -> Value {
    let mut record = issue(code, message, path, severity, &related);
    record["affected_commands"] = json!(commands);
    record["repair_action"] = json!(repair);
    record
}

struct Shape {
    id: String,
    kind: &'static str,
    realization: &'static str,
    component_id: String,
    layer_id: String,
    net_id: Option<String>,
    material_ref: Value,
    bbox: [i64; 6],
    created_by: Value,
}

struct Terminal {
    id: String,
    component_id: String,
    net_id: String,
    role: &'static str,
    shape_id: String,
    layer_id: String,
    position: [i64; 3],
    selector: String,
}

struct Builder<'a> {
    grid: f64,
    z: BTreeMap<String, [i64; 2]>,
    layers: HashMap<&'a str, &'a Value>,
    shapes: Vec<Shape>,
    terminals: Vec<Terminal>,
    index: HashMap<String, usize>,
}

impl<'a> Builder<'a> {
    fn new(technology: &'a Value) -> Result<Self> {
        let grid = number(
            technology
                .get("fabrication_grid_m")
                .ok_or_else(|| key_error("fabrication_grid_m"))?,
            "technology.fabrication_grid_m",
        )?;
        let z = layer_z_grid(technology)?;
        let mut layers = HashMap::new();
        for layer in rows(
            technology
                .get("layers")
                .ok_or_else(|| key_error("layers"))?,
        ) {
            layers.insert(s(&layer["layer_id"]), layer);
        }
        Ok(Self {
            grid,
            z,
            layers,
            shapes: vec![],
            terminals: vec![],
            index: HashMap::new(),
        })
    }

    fn g(&self, metres: f64) -> i64 {
        to_grid(metres, self.grid)
    }

    fn m(&self, units: i64) -> f64 {
        round11(units as f64 * self.grid)
    }

    fn layer_z(&self, layer: &str) -> Result<[i64; 2]> {
        self.z.get(layer).copied().ok_or_else(|| key_error(layer))
    }

    fn get(&self, id: &str) -> Result<&Shape> {
        self.index
            .get(id)
            .map(|&i| &self.shapes[i])
            .ok_or_else(|| key_error(id))
    }

    #[allow(clippy::too_many_arguments)]
    fn shape(
        &mut self,
        id: String,
        kind: &'static str,
        realization: &'static str,
        component: &str,
        layer: &str,
        net: Option<&str>,
        xy: [i64; 4],
        made: &Value,
        z: Option<[i64; 2]>,
        positive_area: bool,
    ) -> Result<String> {
        let [x0, y0, x1, y1] = xy;
        if positive_area && (x1 <= x0 || y1 <= y0) {
            return Err(fail(
                format!("{id} has no positive area"),
                "",
                &[id.as_str()],
            ));
        }
        let [z0, z1] = match z {
            Some(z) => z,
            None => self.layer_z(layer)?,
        };
        if z1 <= z0 {
            return Err(fail(
                format!("{id} has no positive thickness"),
                "",
                &[id.as_str()],
            ));
        }
        if self.index.contains_key(&id) {
            return Err(Error::new("DUPLICATE_ID", "shape IDs are unique", id));
        }
        let material_ref = if realization == GENERATED {
            let record = self.layers.get(layer).ok_or_else(|| key_error(layer))?;
            field(record, "material_ref")?
        } else {
            Value::Null
        };
        self.index.insert(id.clone(), self.shapes.len());
        self.shapes.push(Shape {
            id: id.clone(),
            kind,
            realization,
            component_id: component.into(),
            layer_id: layer.into(),
            net_id: net.map(str::to_string),
            material_ref,
            bbox: [x0, y0, z0, x1, y1, z1],
            created_by: made.clone(),
        });
        Ok(id)
    }

    #[allow(clippy::too_many_arguments)]
    fn put(
        &mut self,
        id: String,
        kind: &'static str,
        realization: &'static str,
        component: &str,
        layer: &str,
        net: Option<&str>,
        xy: [i64; 4],
        made: &Value,
    ) -> Result<String> {
        self.shape(
            id,
            kind,
            realization,
            component,
            layer,
            net,
            xy,
            made,
            None,
            true,
        )
    }

    /// Manhattan line segment as a box; ends extend by the half width for corners.
    #[allow(clippy::too_many_arguments)]
    fn segment(
        &mut self,
        id: String,
        component: &str,
        layer: &str,
        net: &str,
        p: (i64, i64),
        q: (i64, i64),
        half_width: i64,
        made: &Value,
    ) -> Result<String> {
        let ((x0, y0), (x1, y1)) = (p, q);
        if x0 != x1 && y0 != y1 {
            return Err(fail(
                format!("{id} is not axis aligned"),
                "",
                &[id.as_str()],
            ));
        }
        let e = half_width;
        let xy = if x0 == x1 {
            let (lo, hi) = (y0.min(y1), y0.max(y1));
            [x0 - half_width, lo - e, x0 + half_width, hi + e]
        } else {
            let (lo, hi) = (x0.min(x1), x0.max(x1));
            [lo - e, y0 - half_width, hi + e, y0 + half_width]
        };
        self.put(
            id,
            "conductor_rectangle",
            GENERATED,
            component,
            layer,
            Some(net),
            xy,
            made,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn terminal(
        &mut self,
        id: String,
        component: &str,
        net: &str,
        role: &'static str,
        shape_id: &str,
        position: [i64; 3],
        selector: String,
    ) -> Result<String> {
        let shape = self.get(shape_id)?;
        if !(0..3).all(|a| shape.bbox[a] <= position[a] && position[a] <= shape.bbox[a + 3]) {
            return Err(fail(
                format!("terminal {id} is not on {shape_id}"),
                "",
                &[id.as_str(), shape_id],
            ));
        }
        let layer_id = shape.layer_id.clone();
        self.terminals.push(Terminal {
            id: id.clone(),
            component_id: component.into(),
            net_id: net.into(),
            role,
            shape_id: shape_id.into(),
            layer_id,
            position,
            selector,
        });
        Ok(id)
    }

    fn shape_values(&self) -> Vec<Value> {
        self.shapes.iter().map(|shape| json!({
            "id": shape.id, "kind": shape.kind, "realization": shape.realization,
            "component_id": shape.component_id, "layer_id": shape.layer_id, "net_id": shape.net_id,
            "material_ref": shape.material_ref, "bbox_grid": shape.bbox,
            "bbox_m": shape.bbox.map(|v| self.m(v)), "created_by": shape.created_by,
            "analysis_included": shape.realization != FUTURE,
        })).collect()
    }

    fn terminal_values(&self) -> Vec<Value> {
        self.terminals.iter().map(|terminal| json!({
            "id": terminal.id, "component_id": terminal.component_id, "net_id": terminal.net_id,
            "role": terminal.role, "shape_id": terminal.shape_id, "layer_id": terminal.layer_id,
            "position_grid": terminal.position, "position_m": terminal.position.map(|v| self.m(v)),
            "semantic_selector": terminal.selector,
        })).collect()
    }
}

/// Tile a rectangle around a regular grid of rectangular holes with abutting boxes.
#[allow(clippy::too_many_arguments)]
fn plate_with_holes(
    b: &mut Builder,
    prefix: &str,
    component: &str,
    layer: &str,
    net: &str,
    outline: [i64; 4],
    columns: &(Vec<i64>, Vec<i64>),
    hole_rows: &(Vec<i64>, Vec<i64>),
    made: &Value,
) -> Result<Vec<String>> {
    let [x0, y0, x1, y1] = outline;
    for ((starts, stops), (lo, hi)) in [(columns, (x0, x1)), (hole_rows, (y0, y1))] {
        let mut previous = lo;
        for (&start, &stop) in starts.iter().zip(stops) {
            if !(previous < start && start < stop) {
                return Err(fail(
                    "antipad holes overlap each other or leave the ground outline",
                    "",
                    &[prefix],
                ));
            }
            previous = stop;
        }
        if previous >= hi {
            return Err(fail(
                "antipad holes leave the ground outline",
                "",
                &[prefix],
            ));
        }
    }
    let edges = |lo: i64, (starts, stops): &(Vec<i64>, Vec<i64>), hi: i64| {
        let mut values = vec![lo];
        for (&start, &stop) in starts.iter().zip(stops) {
            values.push(start);
            values.push(stop);
        }
        values.push(hi);
        values
    };
    let (y_edges, x_edges) = (edges(y0, hole_rows, y1), edges(x0, columns, x1));
    let mut ids = vec![];
    for j in 0..y_edges.len() - 1 {
        if j % 2 == 0 {
            // band between hole rows: one full-width tile
            ids.push(b.put(
                format!("{prefix}.band_{}", j / 2),
                "ground_region",
                GENERATED,
                component,
                layer,
                Some(net),
                [x0, y_edges[j], x1, y_edges[j + 1]],
                made,
            )?);
            continue;
        }
        for i in (0..x_edges.len() - 1).step_by(2) {
            // hole row: tiles between the holes
            ids.push(b.put(
                format!("{prefix}.row_{}_tile_{}", j / 2, i / 2),
                "ground_region",
                GENERATED,
                component,
                layer,
                Some(net),
                [x_edges[i], y_edges[j], x_edges[i + 1], y_edges[j + 1]],
                made,
            )?);
        }
    }
    Ok(ids)
}

fn bbox_xy(boxes: &[[i64; 6]]) -> Result<[i64; 4]> {
    let x0 = boxes
        .iter()
        .map(|v| v[0])
        .min()
        .ok_or_else(empty_sequence)?;
    let y0 = boxes
        .iter()
        .map(|v| v[1])
        .min()
        .ok_or_else(empty_sequence)?;
    let x1 = boxes
        .iter()
        .map(|v| v[3])
        .max()
        .ok_or_else(empty_sequence)?;
    let y1 = boxes
        .iter()
        .map(|v| v[4])
        .max()
        .ok_or_else(empty_sequence)?;
    Ok([x0, y0, x1, y1])
}

/// Boxes conduct when they overlap or share a face; edge/corner contact does not.
fn touch(a: &[f64; 6], b: &[f64; 6]) -> bool {
    let overlaps: [f64; 3] = std::array::from_fn(|i| a[i + 3].min(b[i + 3]) - a[i].max(b[i]));
    overlaps.iter().all(|&o| o >= 0.0) && overlaps.iter().filter(|&&o| o == 0.0).count() <= 1
}

fn area_overlap(a: &[f64; 6], b: &[f64; 6]) -> bool {
    (0..3).all(|i| a[i + 3].min(b[i + 3]) - a[i].max(b[i]) > 0.0)
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Compare extracted conductor clusters with the expected nets.
///
/// Reports shorts between distinct nets, opens inside one net, unassigned
/// conductive islands, terminals off their conductor, and conductors that
/// intrude into reserved device footprints. Intentional gaps (unrouted
/// connections) are listed, never bridged.
pub fn check_connectivity(physical: &Value) -> Value {
    let all_shapes = rows(&physical["shapes"]);
    let conductors: Vec<&Value> = all_shapes
        .iter()
        .filter(|shape| {
            CONDUCTOR_KINDS.contains(&s(&shape["kind"])) && shape["realization"] == GENERATED
        })
        .collect();
    let boxes: Vec<[f64; 6]> = conductors.iter().map(|shape| grid_box(shape)).collect();
    let mut parent: Vec<usize> = (0..conductors.len()).collect();
    for i in 0..conductors.len() {
        for j in i + 1..conductors.len() {
            if touch(&boxes[i], &boxes[j]) {
                let root = find(&mut parent, i);
                let other = find(&mut parent, j);
                parent[other] = root;
            }
        }
    }
    let mut roots: Vec<usize> = vec![];
    let mut clusters: HashMap<usize, Vec<&Value>> = HashMap::new();
    for (i, &shape) in conductors.iter().enumerate() {
        let root = find(&mut parent, i);
        clusters
            .entry(root)
            .or_insert_with(|| {
                roots.push(root);
                vec![]
            })
            .push(shape);
    }
    let mut shorts: Vec<(Vec<String>, Vec<String>)> = vec![];
    let mut islands: Vec<Vec<String>> = vec![];
    let mut by_net: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
    for root in &roots {
        let members = &clusters[root];
        let nets: Vec<String> = members
            .iter()
            .filter_map(|shape| shape["net_id"].as_str().map(str::to_string))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut ids: Vec<String> = members
            .iter()
            .map(|shape| s(&shape["id"]).to_string())
            .collect();
        ids.sort();
        if nets.len() > 1 {
            shorts.push((nets.clone(), ids.clone()));
        }
        if members.iter().any(|shape| shape["net_id"].is_null()) {
            let mut island: Vec<String> = members
                .iter()
                .filter(|shape| shape["net_id"].is_null())
                .map(|shape| s(&shape["id"]).to_string())
                .collect();
            island.sort();
            islands.push(island);
        }
        for net in nets {
            by_net.entry(net).or_default().push(ids.clone());
        }
    }
    let opens: Vec<Value> = by_net
        .iter()
        .filter(|(_, groups)| groups.len() > 1)
        .map(|(net, groups)| {
            let mut sorted_groups = groups.clone();
            sorted_groups.sort();
            json!({"net_id": net, "cluster_count": groups.len(), "clusters": sorted_groups})
        })
        .collect();
    let shapes: HashMap<&str, &Value> = all_shapes
        .iter()
        .map(|shape| (s(&shape["id"]), shape))
        .collect();
    let mut terminal_errors = vec![];
    for terminal in rows(&physical["terminals"]) {
        match shapes.get(s(&terminal["shape_id"])) {
            None => terminal_errors
                .push(json!({"terminal_id": terminal["id"], "reason": "shape_missing"})),
            Some(shape)
                if shape["realization"] == GENERATED && shape["net_id"] != terminal["net_id"] =>
            {
                terminal_errors.push(
                    json!({"terminal_id": terminal["id"], "reason": "net_mismatch",
                                            "shape_net_id": shape["net_id"]}),
                );
            }
            Some(shape) => {
                let (bbox, position) = (grid_box(shape), floats(&terminal["position_grid"]));
                let on = (0..3).all(|a| {
                    position
                        .get(a)
                        .is_some_and(|&p| bbox[a] <= p && p <= bbox[a + 3])
                });
                if !on {
                    terminal_errors
                        .push(json!({"terminal_id": terminal["id"], "reason": "off_shape"}));
                }
            }
        }
    }
    let mut overlaps = vec![];
    for footprint in all_shapes
        .iter()
        .filter(|shape| shape["realization"] == FUTURE)
    {
        let footprint_box = grid_box(footprint);
        for (conductor, conductor_box) in conductors.iter().zip(&boxes) {
            if area_overlap(conductor_box, &footprint_box) {
                overlaps.push(json!({"conductor_shape_id": conductor["id"], "footprint_shape_id": footprint["id"]}));
            }
        }
    }
    let mut unrouted_nets: Vec<String> = rows(&physical["nets"])
        .iter()
        .map(|net| s(&net["id"]))
        .filter(|id| !by_net.contains_key(*id))
        .map(str::to_string)
        .collect();
    unrouted_nets.sort();
    let unresolved: Vec<Value> = rows(&physical["connections"])
        .iter()
        .filter(|connection| connection["route_status"] != "routed")
        .map(|connection| {
            json!({"connection_id": connection["id"], "kind": connection["kind"],
                                 "reason": connection["route_note"]})
        })
        .collect();
    let failed = !(shorts.is_empty()
        && opens.is_empty()
        && islands.is_empty()
        && terminal_errors.is_empty()
        && overlaps.is_empty());
    shorts.sort_by(|a, b| a.0.cmp(&b.0));
    islands.sort();
    let shorts: Vec<Value> = shorts
        .into_iter()
        .map(|(nets, ids)| json!({"net_ids": nets, "shape_ids": ids}))
        .collect();
    json!({
        "method": "project_geometry_contact_check",
        "is_foundry_lvs": false,
        "contact_rule": "boxes conduct when they overlap or share a face on the fabrication grid; projection overlap across a dielectric is not a connection",
        "status": if failed { "fail" } else { "pass" },
        "conductor_shape_count": conductors.len(), "cluster_count": roots.len(),
        "shorts": shorts, "opens": opens,
        "unassigned_islands": islands, "terminal_errors": terminal_errors,
        "footprint_intrusions": overlaps, "unrouted_net_ids": unrouted_nets,
        "unresolved_routes": unresolved,
        "complete": !failed && unresolved.is_empty(),
        "completeness_note": "pass means generated conductors match their nets; \"complete\" also requires every logical connection to have a physical route",
    })
}

/// Every generated or reserved region has exactly one electrical owner.
pub fn check_ownership(physical: &Value) -> Value {
    let mut owners: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for record in rows(&physical["ownership"]) {
        for shape_id in rows(&record["shape_ids"]) {
            owners
                .entry(s(shape_id).to_string())
                .or_default()
                .push(s(&record["ownership_id"]).to_string());
        }
    }
    let shapes = rows(&physical["shapes"]);
    let known: BTreeSet<&str> = shapes.iter().map(|shape| s(&shape["id"])).collect();
    let duplicates: Vec<Value> = owners
        .iter()
        .filter(|(_, ids)| ids.len() > 1)
        .map(|(key, ids)| {
            let mut ids = ids.clone();
            ids.sort();
            json!({"shape_id": key, "ownership_ids": ids})
        })
        .collect();
    let mut gaps: Vec<&str> = shapes
        .iter()
        .filter(|shape| shape["realization"] != ANALYSIS)
        .map(|shape| s(&shape["id"]))
        .filter(|id| !owners.contains_key(*id))
        .collect();
    gaps.sort();
    let unknown: Vec<&String> = owners
        .keys()
        .filter(|id| !known.contains(id.as_str()))
        .collect();
    let mut unresolved: Vec<&str> = rows(&physical["ownership"])
        .iter()
        .filter(|record| record["status"] != "resolved")
        .map(|record| s(&record["ownership_id"]))
        .collect();
    unresolved.sort();
    let failed = !(duplicates.is_empty() && gaps.is_empty() && unknown.is_empty());
    json!({
        "status": if failed { "fail" } else { "pass" },
        "duplicate_owners": duplicates, "unowned_shape_ids": gaps, "unknown_shape_ids": unknown,
        "unresolved_boundary_ids": unresolved,
        "note": "an unresolved boundary blocks integrated physical claims, not layout work",
    })
}

/// Signal/return, polarity and ordering checks for the authoritative port map.
pub fn validate_port_map(physical: &Value) -> Vec<Value> {
    let mut issues = vec![];
    let terminals: HashMap<&str, &Value> = rows(&physical["terminals"])
        .iter()
        .map(|t| (s(&t["id"]), t))
        .collect();
    let shapes: HashMap<&str, &Value> = rows(&physical["shapes"])
        .iter()
        .map(|shape| (s(&shape["id"]), shape))
        .collect();
    let ports = rows(&physical["port_map"]["ports"]);
    let bad = |issues: &mut Vec<Value>, code: &str, message: &str, port_id: &str| {
        issues.push(diag(
            code,
            message,
            &format!("port_map.ports.{port_id}"),
            "error",
            &["05"],
            "",
            vec![port_id.to_string()],
        ));
    };
    let ids: Vec<&str> = ports.iter().map(|port| s(&port["id"])).collect();
    if ids.iter().collect::<BTreeSet<_>>().len() != ids.len() {
        bad(
            &mut issues,
            "DUPLICATE_ID",
            "port IDs are unique",
            "port_map",
        );
    }
    let antenna: Vec<&Value> = ports
        .iter()
        .filter(|port| truthy(&port["channel_id"]))
        .map(|port| &port["channel_id"])
        .collect();
    let expected = channel_ids();
    if antenna.len() != expected.len()
        || antenna
            .iter()
            .zip(&expected)
            .any(|(got, want)| *got != want.as_str())
    {
        bad(
            &mut issues,
            "PORT_BINDING_MISSING",
            "exactly sixteen antenna ports ordered by stable channel ID",
            "port_map",
        );
    }
    let others: Vec<&Value> = ports
        .iter()
        .filter(|port| !truthy(&port["channel_id"]))
        .map(|port| &port["id"])
        .collect();
    if others.len() != 1 || *others[0] != "port_rf_in" {
        bad(
            &mut issues,
            "PORT_BINDING_MISSING",
            "the common RF input is the only non-channel RF port",
            "port_map",
        );
    }
    for port in ports {
        let pid = s(&port["id"]);
        let signal: Vec<&str> = rows(&port["signal_terminal_ids"]).iter().map(s).collect();
        let ret: Vec<&str> = rows(&port["return_terminal_ids"]).iter().map(s).collect();
        if signal.is_empty() {
            bad(
                &mut issues,
                "PORT_BINDING_MISSING",
                "a port needs a signal terminal",
                pid,
            );
        }
        if ret.is_empty() {
            bad(
                &mut issues,
                "PORT_RETURN_MISSING",
                "a port needs an actual local return conductor; an unqualified \
                 global ground label is not a return terminal",
                pid,
            );
        }
        let missing: Vec<&str> = signal
            .iter()
            .chain(&ret)
            .filter(|t| !terminals.contains_key(**t))
            .copied()
            .collect();
        if !missing.is_empty() {
            bad(
                &mut issues,
                "PORT_BINDING_MISSING",
                &format!("unknown terminal(s): {}", missing.join(", ")),
                pid,
            );
            continue;
        }
        if signal.is_empty() || ret.is_empty() {
            continue;
        }
        let signal_nets: Vec<&Value> = signal.iter().map(|t| &terminals[t]["net_id"]).collect();
        let return_nets: Vec<&Value> = ret.iter().map(|t| &terminals[t]["net_id"]).collect();
        if signal_nets.iter().any(|net| return_nets.contains(net)) {
            bad(
                &mut issues,
                "PORT_SHORTED",
                "signal and return terminals are on the same net",
                pid,
            );
        }
        for (role, group) in [("signal", &signal), ("return", &ret)] {
            for terminal_id in group.iter() {
                let terminal = terminals[terminal_id];
                let shape = shapes.get(s(&terminal["shape_id"]));
                if terminal["role"] != role {
                    bad(
                        &mut issues,
                        "PORT_BINDING_MISSING",
                        &format!("{terminal_id} is not a {role} terminal"),
                        pid,
                    );
                }
                let attached = shape.is_some_and(|shape| {
                    CONDUCTOR_KINDS.contains(&s(&shape["kind"]))
                        && shape["realization"] == GENERATED
                });
                if !attached {
                    bad(
                        &mut issues,
                        if role == "return" {
                            "PORT_RETURN_MISSING"
                        } else {
                            "PORT_BINDING_MISSING"
                        },
                        &format!("{terminal_id} is not attached to a generated conductor"),
                        pid,
                    );
                }
            }
        }
        let path = rows(&port["integration_path"]["points_m"]);
        match (path.first(), path.last()) {
            (Some(first), Some(last)) => {
                if !same_list(first, &terminals[ret[0]]["position_m"])
                    || !same_list(last, &terminals[signal[0]]["position_m"])
                {
                    bad(
                        &mut issues,
                        "PORT_REFERENCE_MISMATCH",
                        "integration path must run from the return terminal \
                         to the signal terminal",
                        pid,
                    );
                }
                let (a, b) = (floats(first), floats(last));
                let length = dist(&a, &b);
                if length <= 0.0 {
                    bad(
                        &mut issues,
                        "PORT_REFERENCE_MISMATCH",
                        "integration path has zero length",
                        pid,
                    );
                } else {
                    let unit: Vec<f64> = a.iter().zip(&b).map(|(a, b)| (b - a) / length).collect();
                    let direction = floats(&port["positive_voltage_direction"]);
                    if unit
                        .iter()
                        .zip(&direction)
                        .any(|(u, v)| (u - v).abs() > 1e-9)
                    {
                        bad(
                            &mut issues,
                            "PORT_REFERENCE_MISMATCH",
                            "positive voltage direction disagrees with the \
                             integration path",
                            pid,
                        );
                    }
                }
            }
            _ => bad(
                &mut issues,
                "PORT_REFERENCE_MISMATCH",
                "integration path must run from the return terminal \
                      to the signal terminal",
                pid,
            ),
        }
        if (hypot(&floats(&port["reference_plane"]["normal"])) - 1.0).abs() > 1e-12 {
            bad(
                &mut issues,
                "PORT_REFERENCE_MISMATCH",
                "reference-plane normal must be a unit vector",
                pid,
            );
        }
        if !port["reference_impedance_ohm"]
            .as_f64()
            .is_some_and(|z0| z0.is_finite() && z0 > 0.0)
        {
            bad(
                &mut issues,
                "PORT_REFERENCE_MISMATCH",
                "reference impedance must be real positive",
                pid,
            );
        }
        if port["wave_definition"] != WAVE_DEFINITION
            || port["current_direction"] != "into_component"
        {
            bad(
                &mut issues,
                "PORT_REFERENCE_MISMATCH",
                "canonical ports use RMS real-reference power waves with \
                 current into the component",
                pid,
            );
        }
        if !shapes
            .get(s(&port["geometric_surface_id"]))
            .is_some_and(|shape| shape["realization"] == ANALYSIS)
        {
            bad(
                &mut issues,
                "PORT_BINDING_MISSING",
                "port surface must be a declared analysis object",
                pid,
            );
        }
    }
    sorted_issues(issues)
}

#[allow(clippy::too_many_arguments)]
fn port_record(
    b: &Builder,
    port_id: &str,
    owner: &str,
    channel: Option<&str>,
    signal: &str,
    ret: &str,
    sheet: &str,
    normal: [f64; 3],
    selector: &str,
    frame: &str,
    binding: &[String],
    role: &str,
    reference_ohm: f64,
    kind_note: &str,
) -> Result<Value> {
    let position = |id: &str| -> Result<[f64; 3]> {
        let terminal = b
            .terminals
            .iter()
            .rev()
            .find(|t| t.id == id)
            .ok_or_else(|| key_error(id))?;
        Ok(terminal.position.map(|v| b.m(v)))
    };
    let (start, end) = (position(ret)?, position(signal)?);
    let length = dist(&start, &end);
    if length == 0.0 {
        return Err(Error::new(
            "INVALID_TYPE",
            "malformed record: ZeroDivisionError('float division by zero')",
            "project",
        ));
    }
    let direction: Vec<f64> = start
        .iter()
        .zip(&end)
        .map(|(a, b)| (b - a) / length)
        .collect();
    let origin: Vec<f64> = start
        .iter()
        .zip(&end)
        .map(|(a, b)| round11((a + b) / 2.0))
        .collect();
    let mut record = json!({
        "id": port_id, "owner_component_id": owner, "physical_kind": "lumped_terminal",
        "extraction_role": role,
        "signal_terminal_ids": [signal], "return_terminal_ids": [ret],
        "geometric_surface_id": sheet,
        "anchor": {"frame_id": frame, "semantic_selector": selector},
        "reference_plane": {"origin_m": origin, "normal": normal, "frame_id": frame},
        "reference_plane_id": format!("plane.{port_id}"),
        "integration_path": {"points_m": [start, end], "voltage_polarity": "signal_positive_at_path_end"},
        "positive_voltage_direction": direction,
        "normal": normal,
        "mode_id": "quasi_tem_signal_over_return",
        "modes": [{"id": "quasi_tem_signal_over_return", "field_convention": "exp_positive_jwt"}],
        "reference_impedance_ohm": reference_ohm,
        "reference_ohm": {"kind": "real", "values": [reference_ohm]},
        "wave_definition": WAVE_DEFINITION, "current_direction": "into_component",
        "circuit_terminal_binding": binding,
        "deembedding": null,
        "implementation_status": format!("development_lumped_gap; solver port admission and mode qualification are \
                                          not performed ({kind_note})"),
        "termination_note": "matched reference termination is an analysis boundary condition, not a fabricated resistor",
    });
    if let Some(channel) = channel {
        record["channel_id"] = json!(channel);
    }
    Ok(record)
}

/// Per-channel placement retained for the distribution tree and the records.
struct Layout {
    index: usize,
    row: usize,
    column: usize,
    channel_id: String,
    xa: i64,
    y_in: i64,
    y_entry: i64,
    half_block: i64,
    feed_shapes: Vec<String>,
    inter_id: String,
    return_points: (i64, i64, i64, i64, i64),
    aip_terminals: Option<(String, String)>,
}

struct PendingPort {
    port_id: String,
    owner: String,
    channel: String,
    signal: String,
    point: [i64; 3],
    sheet: String,
    normal: [f64; 3],
    selector: String,
    binding: Vec<String>,
    ground_net: &'static str,
}

/// Keep the existing path when clear; otherwise use the actual free gap.
///
/// Component reservations are obstacles just like their eventual cells. This is
/// geometric routing only, not an electrical-length match.
fn row_corridor(
    b: &Builder,
    ids: &[String],
    tw: i64,
    lower_row: usize,
    upper_row: usize,
    preferred: i64,
) -> Result<i64> {
    let extents = |row: usize| -> Vec<[i64; 6]> {
        let owners: BTreeSet<String> = (0..COLUMNS)
            .flat_map(|column| {
                PREFIXES.map(|prefix| format!("{prefix}{}", ids[COLUMNS * row + column]))
            })
            .collect();
        b.shapes
            .iter()
            .filter(|shape| {
                owners.contains(&shape.component_id)
                    && shape.layer_id == "die_top_metal"
                    && shape.realization != ANALYSIS
            })
            .map(|shape| shape.bbox)
            .collect()
    };
    let (below, above) = (extents(lower_row), extents(upper_row));
    let low = below
        .iter()
        .map(|v| v[4])
        .max()
        .ok_or_else(empty_sequence)?;
    let high = above
        .iter()
        .map(|v| v[1])
        .min()
        .ok_or_else(empty_sequence)?;
    let margin = (2 * tw).max(b.g(10e-6));
    if high - low <= 2 * margin {
        return Err(fail(
            "no clear distribution corridor between physical channel rows; increase row pitch or \
                         reduce component extent",
            "master_array.dy",
            &[],
        ));
    }
    Ok(if low + margin < preferred && preferred < high - margin {
        preferred
    } else {
        floor_div(low + high, 2)
    })
}

#[allow(clippy::too_many_arguments)]
fn line(
    b: &mut Builder,
    tree: &mut Vec<String>,
    name: &str,
    p: (i64, i64),
    q: (i64, i64),
    tw: i64,
    made: &Value,
) -> Result<()> {
    if p == q {
        return Ok(());
    }
    tree.push(b.segment(
        format!("shape.distribution.{name}"),
        "distribution",
        "die_top_metal",
        "net_rf_in",
        p,
        q,
        tw,
        made,
    )?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn component(
    b: &Builder,
    design: &Value,
    cid: &str,
    family: &str,
    name: &str,
    parent: Option<&str>,
    host: Option<&str>,
    realization: &str,
    master: Option<&str>,
    channel: Option<&str>,
    children: Vec<String>,
) -> Result<Value> {
    let shape_ids: Vec<&str> = b
        .shapes
        .iter()
        .filter(|shape| shape.component_id == cid)
        .map(|shape| shape.id.as_str())
        .collect();
    let terminal_ids: Vec<&str> = b
        .terminals
        .iter()
        .filter(|t| t.component_id == cid)
        .map(|t| t.id.as_str())
        .collect();
    let mut record = json!({
        "id": cid, "family_id": family, "name": name, "parent_id": parent, "host_body_id": host,
        "realization": realization, "master_id": master, "child_instance_ids": children,
        "shape_ids": shape_ids, "terminal_ids": terminal_ids,
    });
    if let Some(channel) = channel.filter(|c| !c.is_empty()) {
        record["channel_id"] = json!(channel);
    }
    if realization == "device_placeholder" {
        record["device_status"] = placeholder_status();
    }
    if let Some(master) = master.filter(|m| !m.is_empty()) {
        let master_record = design
            .get("masters")
            .ok_or_else(|| key_error("masters"))?
            .get(master)
            .ok_or_else(|| key_error(master))?;
        record["formulation_version"] = field(master_record, "formulation_version")?;
        let instance = rows(&design["instances"])
            .iter()
            .find(|instance| instance["id"] == cid);
        let mut parameters = master_record
            .get("parameters")
            .and_then(Value::as_object)
            .cloned()
            .ok_or_else(|| key_error("parameters"))?;
        let mut overrides: Vec<String> = vec![];
        if let Some(instance) = instance {
            let values = instance
                .get("overrides")
                .and_then(Value::as_object)
                .ok_or_else(|| key_error("overrides"))?;
            for (key, value) in values {
                parameters.insert(key.clone(), value.clone());
                overrides.push(key.clone());
            }
            overrides.sort();
        }
        record["parameter_values"] = Value::Object(parameters);
        record["instance_overrides"] = json!(overrides);
        record["name"] = match instance {
            Some(instance) => field(instance, "name")?,
            None => field(master_record, "name")?,
        };
    }
    Ok(record)
}

/// Pure builder: returns the PhysicalModel record or a `GEOMETRY_INVALID` error.
pub fn build_physical(
    architecture: &str,
    technology: &Value,
    design: &Value,
    reference_ohm: f64,
    development_label: &Value,
    provenance: &Value,
) -> Result<Value> {
    let mut b = Builder::new(technology)?;
    let aip = architecture == "single_die_aip";
    let ids = channel_ids();
    let array = effective_parameters(design, "master_array", None)?;
    let dist_params = effective_parameters(design, "master_distribution", None)?;
    let die = effective_parameters(design, "master_die", None)?;
    let (dx, dy) = (param(&array, "dx")?, param(&array, "dy")?);
    let xs: Vec<i64> = (0..COLUMNS)
        .map(|c| b.g((c as f64 - (COLUMNS as f64 - 1.0) / 2.0) * dx))
        .collect();
    let ys: Vec<i64> = (0..ROWS)
        .map(|r| b.g((r as f64 - (ROWS as f64 - 1.0) / 2.0) * dy))
        .collect();
    let (xd, yd) = if aip {
        let pitch_x = param(&die, "channel_pitch_x")?;
        let xd: Vec<i64> = (0..COLUMNS)
            .map(|c| b.g((c as f64 - (COLUMNS as f64 - 1.0) / 2.0) * pitch_x))
            .collect();
        let pitch_y = param(&die, "channel_pitch_y")?;
        let yd: Vec<i64> = (0..ROWS)
            .map(|r| b.g((r as f64 - (ROWS as f64 - 1.0) / 2.0) * pitch_y))
            .collect();
        (xd, yd)
    } else {
        (xs.clone(), ys.clone())
    };
    let (die_top, die_ground, _ild) = (
        b.layer_z("die_top_metal")?,
        b.layer_z("die_ground")?,
        b.layer_z("die_ild")?,
    );
    let tw = b.g(param(&dist_params, "line_width")? / 2.0);
    if tw <= 0 {
        return Err(fail(
            "distribution line width is below the fabrication grid",
            "master_distribution.line_width",
            &[],
        ));
    }
    let frame_ant = if aip { "frame_package" } else { "frame_die" };
    let mut layout: Vec<Layout> = vec![];
    let mut ports: Vec<PendingPort> = vec![];
    let mut components: Vec<Value> = vec![];
    let mut connections: Vec<Value> = vec![];
    let mut nets = vec![
        json!({"id": "net_rf_in", "kind": "rf", "role": "common coherent RF input and distribution tree"}),
        json!({"id": "gnd_die", "kind": "ground", "role": "die ground plane; actual return conductor"}),
    ];
    if aip {
        nets.push(json!({"id": "gnd_pkg", "kind": "ground",
                         "role": "package ground plane; actual return conductor of the probe feeds"}));
    }
    nets.push(json!({"id": "net_vdd_pa", "kind": "dc", "role": "amplifier supply (unrouted)"}));

    for (index, channel_id) in ids.iter().enumerate() {
        let (row, column) = (index / COLUMNS, index % COLUMNS);
        let ch = channel_id.as_str();
        let (ant, feed, pa, pc) = (
            format!("ant_{ch}"),
            format!("feed_{ch}"),
            format!("pa_{ch}"),
            format!("pc_{ch}"),
        );
        let rad = effective_parameters(design, "master_radiator", Some(ant.as_str()))?;
        let fd = effective_parameters(design, "master_feed", Some(feed.as_str()))?;
        let amp = effective_parameters(design, "master_amplifier_placeholder", Some(pa.as_str()))?;
        let cell =
            effective_parameters(design, "master_phase_cell_placeholder", Some(pc.as_str()))?;
        let (xc, yc, xa) = (xs[column], ys[row], xd[column]);
        let half_w = b.g(param(&rad, "patch_width")? / 2.0);
        let half_l = b.g(param(&rad, "patch_length")? / 2.0);
        let (feed_net, pc_out) = (format!("net_{ch}_feed"), format!("net_{ch}_pc_out"));
        let radiator_layer = s(technology
            .get("radiator_layer_id")
            .ok_or_else(|| key_error("radiator_layer_id"))?);
        let patch_net = if aip {
            format!("net_{ch}_feed_pkg")
        } else {
            feed_net.clone()
        };
        b.put(
            format!("shape.{ant}.patch"),
            "conductor_rectangle",
            GENERATED,
            &ant,
            radiator_layer,
            Some(patch_net.as_str()),
            [xc - half_w, yc - half_l, xc + half_w, yc + half_l],
            &created("master_radiator", &["patch_length", "patch_width"]),
        )?;
        let (y_top, out_shape, out_net, half_block, feed_shapes, aip_terminals) = if !aip {
            nets.push(json!({"id": feed_net, "kind": "rf", "channel_id": ch,
                             "role": "amplifier output, feed line and radiator"}));
            let fw = b.g(param(&fd, "line_width")? / 2.0);
            if fw <= 0 {
                return Err(fail(
                    "feed line width is below the fabrication grid",
                    &format!("{feed}.line_width"),
                    &[feed.as_str()],
                ));
            }
            let y_edge = yc - half_l;
            let (length, offset) = (
                b.g(param(&fd, "feed_length")?),
                b.g(param(&fd, "port_offset")?),
            );
            if !(0 <= offset && offset <= length) {
                return Err(fail(
                    "the port plane must lie on the feed line (0 <= port_offset <= feed_length)",
                    &format!("{feed}.port_offset"),
                    &[feed.as_str()],
                ));
            }
            let (y_top, y_port) = (y_edge - length, y_edge - offset);
            let made = created("master_feed", &["line_width", "feed_length", "port_offset"]);
            let antenna_side = if offset > 0 {
                Some(b.put(
                    format!("shape.{feed}.trace_antenna_side"),
                    "conductor_rectangle",
                    GENERATED,
                    &feed,
                    "die_top_metal",
                    Some(feed_net.as_str()),
                    [xc - fw, y_port, xc + fw, y_edge],
                    &made,
                )?)
            } else {
                None
            };
            let amplifier_side = if length > offset {
                Some(b.put(
                    format!("shape.{feed}.trace_amplifier_side"),
                    "conductor_rectangle",
                    GENERATED,
                    &feed,
                    "die_top_metal",
                    Some(feed_net.as_str()),
                    [xc - fw, y_top, xc + fw, y_port],
                    &made,
                )?)
            } else {
                None
            };
            let signal_shape = antenna_side.clone().or_else(|| amplifier_side.clone());
            b.shape(
                format!("shape.{feed}.port_sheet"),
                "port_sheet",
                ANALYSIS,
                &feed,
                "die_ild",
                None,
                [xc - fw, y_port, xc + fw, y_port],
                &made,
                Some([die_ground[1], die_top[0]]),
                false,
            )?;
            let signal = b.terminal(
                format!("term.{feed}.port_signal"),
                &feed,
                &feed_net,
                "signal",
                signal_shape.as_deref().ok_or_else(none_key)?,
                [xc, y_port, die_top[0]],
                format!("{feed}.trace.port_plane.signal_face"),
            )?;
            ports.push(PendingPort {
                port_id: format!("port_ant_{ch}"),
                owner: feed.clone(),
                channel: ch.to_string(),
                signal,
                point: [xc, y_port, die_ground[1]],
                sheet: format!("shape.{feed}.port_sheet"),
                normal: [0.0, 1.0, 0.0],
                selector: format!("{feed}.trace.port_plane"),
                binding: vec![format!("{pa}.rf_out"), format!("{ant}.feed")],
                ground_net: "gnd_die",
            });
            let out_shape = amplifier_side.clone().or_else(|| antenna_side.clone());
            let feed_shapes: Vec<String> = antenna_side.into_iter().chain(amplifier_side).collect();
            (
                y_top,
                out_shape,
                feed_net.clone(),
                half_w,
                feed_shapes,
                None,
            )
        } else {
            let (die_net, pkg_net) = (format!("net_{ch}_feed_die"), format!("net_{ch}_feed_pkg"));
            nets.push(json!({"id": die_net, "kind": "rf", "channel_id": ch,
                             "role": "amplifier output, die pad, chip-package transition and landing"}));
            nets.push(json!({"id": pkg_net, "kind": "rf", "channel_id": ch,
                             "role": "probe pad, probe via and radiator"}));
            let pkg = effective_parameters(design, "master_package", None)?;
            let yc_die = yd[row];
            let pad = b.g(param(&die, "output_pad_size")? / 2.0);
            let pillar = b.g(param(&die, "pillar_size")? / 2.0);
            let landing = b.g(param(&pkg, "landing_pad_size")? / 2.0);
            let probe = b.g(param(&fd, "probe_size")? / 2.0);
            let probe_pad = b.g(param(&fd, "probe_pad_size")? / 2.0);
            let antipad = b.g(param(&fd, "antipad_size")? / 2.0);
            if !(0 < pillar && pillar <= pad.min(landing)) {
                return Err(fail(
                    "transition must land inside the die pad and package landing",
                    "master_die.pillar_size",
                    &[],
                ));
            }
            if !(0 < probe && probe <= probe_pad && probe_pad < antipad) {
                return Err(fail(
                    "need probe <= probe pad < antipad",
                    &format!("{feed}.probe_pad_size"),
                    &[feed.as_str()],
                ));
            }
            let y_top = yc_die - b.g(param(&die, "output_stub_length")?);
            let created_die = created(
                "master_die",
                &["output_stub_length", "output_pad_size", "pillar_size"],
            );
            let stub = b.put(
                format!("shape.{feed}.die_output_stub"),
                "conductor_rectangle",
                GENERATED,
                &feed,
                "die_top_metal",
                Some(die_net.as_str()),
                [xa - tw, y_top, xa + tw, yc_die],
                &created_die,
            )?;
            let mut feed_shapes = vec![stub.clone()];
            feed_shapes.push(b.put(
                format!("shape.{feed}.die_output_pad"),
                "pad",
                GENERATED,
                &feed,
                "die_top_metal",
                Some(die_net.as_str()),
                [xa - pad, yc_die - pad, xa + pad, yc_die + pad],
                &created_die,
            )?);
            feed_shapes.push(b.put(
                format!("shape.{feed}.chip_package_transition"),
                "via",
                GENERATED,
                &feed,
                "pkg_transition",
                Some(die_net.as_str()),
                [xa - pillar, yc_die - pillar, xa + pillar, yc_die + pillar],
                &created_die,
            )?);
            feed_shapes.push(b.put(
                format!("shape.{feed}.package_landing"),
                "pad",
                GENERATED,
                &feed,
                "pkg_feed_metal",
                Some(die_net.as_str()),
                [
                    xa - landing,
                    yc_die - landing,
                    xa + landing,
                    yc_die + landing,
                ],
                &created("master_package", &["landing_pad_size"]),
            )?);
            let yp = yc - b.g(param(&fd, "probe_offset")?);
            if !(yc - half_l < yp - probe && yp + probe < yc + half_l) {
                return Err(fail(
                    "probe must land inside the patch",
                    &format!("{feed}.probe_offset"),
                    &[feed.as_str()],
                ));
            }
            let made = created(
                "master_feed",
                &[
                    "probe_size",
                    "probe_pad_size",
                    "antipad_size",
                    "probe_offset",
                ],
            );
            let probe_pad_id = b.put(
                format!("shape.{feed}.probe_pad"),
                "pad",
                GENERATED,
                &feed,
                "pkg_feed_metal",
                Some(pkg_net.as_str()),
                [
                    xc - probe_pad,
                    yp - probe_pad,
                    xc + probe_pad,
                    yp + probe_pad,
                ],
                &made,
            )?;
            let via_z = [
                b.layer_z("pkg_feed_metal")?[1],
                b.layer_z("pkg_antenna_metal")?[0],
            ];
            let probe_id = b.shape(
                format!("shape.{feed}.probe_via"),
                "via",
                GENERATED,
                &feed,
                "pkg_core_1",
                Some(pkg_net.as_str()),
                [xc - probe, yp - probe, xc + probe, yp + probe],
                &made,
                Some(via_z),
                true,
            )?;
            feed_shapes.push(probe_pad_id.clone());
            feed_shapes.push(probe_id);
            let (z_feed, z_ground) = (b.layer_z("pkg_feed_metal")?[1], b.layer_z("pkg_ground")?[0]);
            b.shape(
                format!("shape.{feed}.port_sheet"),
                "port_sheet",
                ANALYSIS,
                &feed,
                "pkg_core_1",
                None,
                [xc - probe_pad, yp - antipad, xc + probe_pad, yp - probe_pad],
                &made,
                Some([z_feed, z_ground]),
                true,
            )?;
            let signal = b.terminal(
                format!("term.{feed}.port_signal"),
                &feed,
                &pkg_net,
                "signal",
                &probe_pad_id,
                [xc, yp - probe_pad, z_feed],
                format!("{feed}.probe_pad.edge_toward_return"),
            )?;
            ports.push(PendingPort {
                port_id: format!("port_ant_{ch}"),
                owner: feed.clone(),
                channel: ch.to_string(),
                signal,
                point: [xc, yp - antipad, z_ground],
                sheet: format!("shape.{feed}.port_sheet"),
                normal: [0.0, 0.0, 1.0],
                selector: format!("{feed}.probe.port_plane"),
                binding: vec![format!("{pa}.rf_out"), format!("{ant}.feed")],
                ground_net: "gnd_pkg",
            });
            let feed_bottom = b.layer_z("pkg_feed_metal")?[0];
            let landing_terminal = b.terminal(
                format!("term.{feed}.package_landing"),
                &feed,
                &die_net,
                "signal",
                &format!("shape.{feed}.package_landing"),
                [xa, yc_die, feed_bottom],
                format!("{feed}.package_landing.centre"),
            )?;
            let probe_terminal = b.terminal(
                format!("term.{feed}.probe_pad"),
                &feed,
                &pkg_net,
                "signal",
                &probe_pad_id,
                [xc, yp, feed_bottom],
                format!("{feed}.probe_pad.centre"),
            )?;
            (
                y_top,
                Some(stub),
                die_net,
                pad,
                feed_shapes,
                Some((landing_terminal, probe_terminal)),
            )
        };
        nets.push(json!({"id": pc_out, "kind": "rf", "channel_id": ch, "role": "phase-cell output to amplifier input"}));
        let ctrl_net = format!("net_ctrl_bit_{index:02}");
        nets.push(json!({"id": ctrl_net, "kind": "digital", "channel_id": ch,
                         "role": format!("phase control bit {index} (unrouted)")}));
        let (aw, ah) = (
            b.g(param(&amp, "footprint_width")? / 2.0),
            b.g(param(&amp, "footprint_height")?),
        );
        let (pw, ph) = (
            b.g(param(&cell, "footprint_width")? / 2.0),
            b.g(param(&cell, "footprint_height")?),
        );
        let inter = b.g(param(&dist_params, "interstage_length")?);
        if aw.min(ah).min(pw).min(ph).min(inter) <= 0 {
            return Err(fail(
                "placeholder footprints and interstage line need positive size",
                &pa,
                &[pa.as_str(), pc.as_str()],
            ));
        }
        let (y_amp, y_mid, y_in) = (y_top - ah, y_top - ah - inter, y_top - ah - inter - ph);
        let y_entry = y_in - tw; // entry line abuts the footprint edge instead of entering it
        b.put(
            format!("shape.{pa}.footprint"),
            "device_placeholder_footprint",
            FUTURE,
            &pa,
            "die_top_metal",
            None,
            [xa - aw, y_amp, xa + aw, y_top],
            &created(
                "master_amplifier_placeholder",
                &["footprint_width", "footprint_height"],
            ),
        )?;
        let inter_id = b.put(
            format!("shape.{pc}.interstage_line"),
            "conductor_rectangle",
            GENERATED,
            &pc,
            "die_top_metal",
            Some(pc_out.as_str()),
            [xa - tw, y_mid, xa + tw, y_amp],
            &created("master_distribution", &["line_width", "interstage_length"]),
        )?;
        b.put(
            format!("shape.{pc}.footprint"),
            "device_placeholder_footprint",
            FUTURE,
            &pc,
            "die_top_metal",
            None,
            [xa - pw, y_in, xa + pw, y_mid],
            &created(
                "master_phase_cell_placeholder",
                &["footprint_width", "footprint_height"],
            ),
        )?;
        let z_t = die_top[0];
        let out_shape = out_shape.ok_or_else(none_key)?;
        b.terminal(
            format!("term.{pa}.rf_out"),
            &pa,
            &out_net,
            "signal",
            &out_shape,
            [xa, y_top, z_t],
            format!("{pa}.footprint.top_centre"),
        )?;
        b.terminal(
            format!("term.{pa}.rf_in"),
            &pa,
            &pc_out,
            "signal",
            &inter_id,
            [xa, y_amp, z_t],
            format!("{pa}.footprint.bottom_centre"),
        )?;
        b.terminal(
            format!("term.{pc}.rf_out"),
            &pc,
            &pc_out,
            "signal",
            &inter_id,
            [xa, y_mid, z_t],
            format!("{pc}.footprint.top_centre"),
        )?;
        b.terminal(
            format!("term.{pa}.supply"),
            &pa,
            "net_vdd_pa",
            "supply",
            &format!("shape.{pa}.footprint"),
            [xa - aw, y_amp + floor_div(ah, 2), z_t],
            format!("{pa}.footprint.left_centre"),
        )?;
        b.terminal(
            format!("term.{pc}.control_bit"),
            &pc,
            &ctrl_net,
            "control",
            &format!("shape.{pc}.footprint"),
            [xa - pw, y_in + floor_div(ph, 2), z_t],
            format!("{pc}.footprint.left_centre"),
        )?;
        layout.push(Layout {
            index,
            row,
            column,
            channel_id: ch.to_string(),
            xa,
            y_in,
            y_entry,
            half_block: half_block.max(aw).max(pw),
            feed_shapes,
            inter_id,
            return_points: (xa, y_top, y_amp, y_mid, y_in),
            aip_terminals,
        });
    }

    // -- corporate 1:16 tree on the die top metal -------------------------------
    let created_tree = created("master_distribution", &["line_width", "leaf_clearance"]);
    let clearance = b.g(param(&dist_params, "leaf_clearance")?);
    let mut tree: Vec<String> = vec![];
    let mut lengths: BTreeMap<String, f64> = BTreeMap::new();
    let x_root = floor_div(xd[1] + xd[2], 2);
    let y_root = row_corridor(&b, &ids, tw, 1, 2, floor_div(yd[1] + yd[2], 2))?;
    let (pad_half, lead) = (
        b.g(param(&dist_params, "input_pad_size")? / 2.0),
        b.g(param(&dist_params, "input_lead_length")?),
    );
    if pad_half <= 0 {
        return Err(fail(
            "RF input pad is below the fabrication grid",
            "master_distribution.input_pad_size",
            &[],
        ));
    }
    let y_pad = layout
        .iter()
        .map(|entry| entry.y_entry)
        .min()
        .ok_or_else(empty_sequence)?
        - tw
        - lead
        - pad_half;
    line(
        &mut b,
        &mut tree,
        "trunk",
        (x_root, y_pad),
        (x_root, y_root),
        tw,
        &created_tree,
    )?;
    for (sx, columns) in [("w", [0usize, 1]), ("e", [2, 3])] {
        let x_group = floor_div(xd[columns[0]] + xd[columns[1]], 2);
        line(
            &mut b,
            &mut tree,
            &format!("level1_{sx}"),
            (x_root, y_root),
            (x_group, y_root),
            tw,
            &created_tree,
        )?;
        for (sy, row_pair) in [("s", [0usize, 1]), ("n", [2, 3])] {
            let y_group = row_corridor(
                &b,
                &ids,
                tw,
                row_pair[0],
                row_pair[1],
                floor_div(yd[row_pair[0]] + yd[row_pair[1]], 2),
            )?;
            line(
                &mut b,
                &mut tree,
                &format!("level2_{sx}{sy}"),
                (x_group, y_root),
                (x_group, y_group),
                tw,
                &created_tree,
            )?;
            let mut leaf_x: HashMap<usize, i64> = HashMap::new();
            for row in row_pair {
                for (position, column) in columns.iter().enumerate() {
                    let entry = &layout[COLUMNS * row + column];
                    let offset = entry.half_block + clearance;
                    let x_leaf = if position == 0 {
                        entry.xa + offset
                    } else {
                        entry.xa - offset
                    };
                    let fits = if position == 0 {
                        entry.xa < x_leaf && x_leaf < x_group - tw
                    } else {
                        x_group + tw < x_leaf && x_leaf < entry.xa
                    };
                    if !fits {
                        return Err(fail(
                            "leaf line does not fit between the channel block and the group trunk; \
                                         reduce block width/clearance or increase pitch",
                            "master_distribution.leaf_clearance",
                            &[entry.channel_id.as_str()],
                        ));
                    }
                    leaf_x.insert(entry.index, x_leaf);
                }
            }
            for (position, column) in columns.iter().enumerate() {
                let reach: Vec<i64> = row_pair
                    .iter()
                    .map(|row| leaf_x[&(COLUMNS * row + column)])
                    .collect();
                let far = (if position == 0 {
                    reach.iter().min()
                } else {
                    reach.iter().max()
                })
                .copied()
                .ok_or_else(empty_sequence)?;
                let side = if position == 0 { "w" } else { "e" };
                line(
                    &mut b,
                    &mut tree,
                    &format!("level3_{sx}{sy}_{side}"),
                    (x_group, y_group),
                    (far, y_group),
                    tw,
                    &created_tree,
                )?;
            }
            for row in row_pair {
                for column in columns {
                    let entry = &layout[COLUMNS * row + column];
                    let (ch, x_leaf) = (entry.channel_id.as_str(), leaf_x[&entry.index]);
                    line(
                        &mut b,
                        &mut tree,
                        &format!("leaf_{ch}"),
                        (x_leaf, y_group),
                        (x_leaf, entry.y_entry),
                        tw,
                        &created_tree,
                    )?;
                    let jog = b.segment(
                        format!("shape.distribution.entry_{ch}"),
                        "distribution",
                        "die_top_metal",
                        "net_rf_in",
                        (x_leaf, entry.y_entry),
                        (entry.xa, entry.y_entry),
                        tw,
                        &created_tree,
                    )?;
                    tree.push(jog.clone());
                    b.terminal(
                        format!("term.pc_{ch}.rf_in"),
                        &format!("pc_{ch}"),
                        "net_rf_in",
                        "signal",
                        &jog,
                        [entry.xa, entry.y_in, die_top[0]],
                        format!("pc_{ch}.footprint.bottom_centre"),
                    )?;
                    let total = (y_root - y_pad)
                        + (x_group - x_root).abs()
                        + (y_group - y_root).abs()
                        + (x_leaf - x_group).abs()
                        + (entry.y_entry - y_group).abs()
                        + (entry.xa - x_leaf).abs();
                    lengths.insert(ch.to_string(), b.m(total));
                }
            }
        }
    }
    let pad_id = b.put(
        "shape.rf_input_launch.pad".into(),
        "pad",
        GENERATED,
        "rf_input_launch",
        "die_top_metal",
        Some("net_rf_in"),
        [
            x_root - pad_half,
            y_pad - pad_half,
            x_root + pad_half,
            y_pad + pad_half,
        ],
        &created(
            "master_distribution",
            &["input_pad_size", "input_lead_length"],
        ),
    )?;

    // -- outlines, ground planes and dielectrics --------------------------------
    let die_metal: Vec<[i64; 6]> = b
        .shapes
        .iter()
        .filter(|shape| shape.layer_id == "die_top_metal")
        .map(|shape| shape.bbox)
        .collect();
    let margin = b.g(param(&die, "edge_margin")?);
    let [x0, y0, x1, y1] = bbox_xy(&die_metal)?;
    let die_outline = [x0 - margin, y0 - margin, x1 + margin, y1 + margin];
    let created_die = created("master_die", &["edge_margin"]);
    b.put(
        "shape.die.substrate".into(),
        "dielectric_solid",
        GENERATED,
        "die",
        "die_substrate",
        None,
        die_outline,
        &created_die,
    )?;
    b.put(
        "shape.die.ground".into(),
        "ground_region",
        GENERATED,
        "die",
        "die_ground",
        Some("gnd_die"),
        die_outline,
        &created_die,
    )?;
    b.put(
        "shape.die.ild".into(),
        "dielectric_solid",
        GENERATED,
        "die",
        "die_ild",
        None,
        die_outline,
        &created_die,
    )?;
    let mut package_outline: Option<[i64; 4]> = None;
    let mut ground_ids = vec!["shape.die.ground".to_string()];
    if aip {
        let pkg = effective_parameters(design, "master_package", None)?;
        let fd = effective_parameters(design, "master_feed", None)?;
        let package_metal: Vec<[i64; 6]> = b
            .shapes
            .iter()
            .filter(|shape| {
                shape.layer_id == "pkg_feed_metal" || shape.layer_id == "pkg_antenna_metal"
            })
            .map(|shape| shape.bbox)
            .collect();
        let [px0, py0, px1, py1] = bbox_xy(&package_metal)?;
        let pm = b.g(param(&pkg, "edge_margin")?);
        let outline = [
            px0.min(die_outline[0]) - pm,
            py0.min(die_outline[1]) - pm,
            px1.max(die_outline[2]) + pm,
            py1.max(die_outline[3]) + pm,
        ];
        package_outline = Some(outline);
        let created_pkg = created("master_package", &["edge_margin"]);
        for layer in ["pkg_transition", "pkg_core_1", "pkg_core_2"] {
            b.put(
                format!("shape.package.{layer}"),
                "dielectric_solid",
                GENERATED,
                "package",
                layer,
                None,
                outline,
                &created_pkg,
            )?;
        }
        let (antipad, offset) = (
            b.g(param(&fd, "antipad_size")? / 2.0),
            b.g(param(&fd, "probe_offset")?),
        );
        let hole_columns = (
            xs.iter().map(|x| x - antipad).collect(),
            xs.iter().map(|x| x + antipad).collect(),
        );
        let hole_rows = (
            ys.iter().map(|y| y - offset - antipad).collect(),
            ys.iter().map(|y| y - offset + antipad).collect(),
        );
        let tiles = plate_with_holes(
            &mut b,
            "shape.package.ground",
            "package",
            "pkg_ground",
            "gnd_pkg",
            outline,
            &hole_columns,
            &hole_rows,
            &created("master_feed", &["antipad_size", "probe_offset"]),
        )?;
        ground_ids.extend(tiles);
    }

    // -- return terminals and ports ----------------------------------------------
    let return_shape = |b: &Builder, point: [i64; 3], net_id: &str| -> Result<String> {
        for shape_id in &ground_ids {
            let shape = b.get(shape_id)?;
            if shape.net_id.as_deref() == Some(net_id)
                && (0..3).all(|a| shape.bbox[a] <= point[a] && point[a] <= shape.bbox[a + 3])
            {
                return Ok(shape_id.clone());
            }
        }
        Err(fail(
            "no ground conductor exists at the port return location",
            "",
            &[net_id],
        ))
    };
    let kind_note = if aip {
        "probe gap to package ground"
    } else {
        "trace to die ground"
    };
    let mut port_records = vec![];
    for port in &ports {
        let shape_id = return_shape(&b, port.point, port.ground_net)?;
        let ret = b.terminal(
            format!("term.{}.port_return", port.owner),
            &port.owner,
            port.ground_net,
            "return",
            &shape_id,
            port.point,
            format!("{}.conductor_at({})", port.ground_net, port.selector),
        )?;
        port_records.push(port_record(
            &b,
            &port.port_id,
            &port.owner,
            Some(port.channel.as_str()),
            &port.signal,
            &ret,
            &port.sheet,
            port.normal,
            &port.selector,
            frame_ant,
            &port.binding,
            "partition_boundary",
            reference_ohm,
            kind_note,
        )?);
    }
    b.shape(
        "shape.rf_input_launch.port_sheet".into(),
        "port_sheet",
        ANALYSIS,
        "rf_input_launch",
        "die_ild",
        None,
        [x_root - pad_half, y_pad, x_root + pad_half, y_pad],
        &created_tree,
        Some([die_ground[1], die_top[0]]),
        false,
    )?;
    let launch_signal = b.terminal(
        "term.rf_input_launch.signal".into(),
        "rf_input_launch",
        "net_rf_in",
        "signal",
        &pad_id,
        [x_root, y_pad, die_top[0]],
        "rf_input_launch.pad.centre".into(),
    )?;
    let launch_return = b.terminal(
        "term.rf_input_launch.return".into(),
        "rf_input_launch",
        "gnd_die",
        "return",
        "shape.die.ground",
        [x_root, y_pad, die_ground[1]],
        "gnd_die.conductor_at(rf_input_launch.pad.centre)".into(),
    )?;
    port_records.push(port_record(
        &b,
        "port_rf_in",
        "rf_input_launch",
        None,
        &launch_signal,
        &launch_return,
        "shape.rf_input_launch.port_sheet",
        [0.0, 1.0, 0.0],
        "rf_input_launch.pad.centre",
        "frame_die",
        &["external_source".to_string(), "distribution.in".to_string()],
        "external",
        reference_ohm,
        "a real probe/bump launch such as GSG is unresolved",
    )?);
    for entry in &layout {
        let ch = entry.channel_id.as_str();
        let (xa, y_top, y_amp, y_mid, y_in) = entry.return_points;
        for (owner, y) in [
            (format!("pa_{ch}"), floor_div(y_top + y_amp, 2)),
            (format!("pc_{ch}"), floor_div(y_mid + y_in, 2)),
        ] {
            b.terminal(
                format!("term.{owner}.return"),
                &owner,
                "gnd_die",
                "return",
                "shape.die.ground",
                [xa, y, die_ground[1]],
                format!("gnd_die.conductor_under({owner}.footprint)"),
            )?;
        }
    }

    // -- hierarchy, connections, ownership, channel map ---------------------------
    let host_ant = if aip { "package" } else { "die" };
    let mut top_children = vec!["die".to_string()];
    if aip {
        top_children.push("package".into());
    }
    top_children.extend(ids.iter().cloned());
    top_children.extend(
        [
            "distribution",
            "rf_input_launch",
            "power_ground",
            "digital_control",
        ]
        .map(String::from),
    );
    components.push(component(
        &b,
        design,
        "tx",
        "tx_array_4x4_binary",
        "4 x 4 binary transmitter",
        None,
        None,
        "assembly",
        None,
        None,
        top_children,
    )?);
    components.push(component(
        &b,
        design,
        "die",
        "die_outline",
        "Active die",
        Some("tx"),
        Some("die"),
        GENERATED,
        Some("master_die"),
        None,
        vec![],
    )?);
    if aip {
        components.push(component(
            &b,
            design,
            "package",
            "package_outline",
            "Antenna package",
            Some("tx"),
            Some("package"),
            GENERATED,
            Some("master_package"),
            None,
            vec![],
        )?);
    }
    components.push(component(
        &b,
        design,
        "distribution",
        "corporate_distribution_1_to_16",
        "RF distribution tree",
        Some("tx"),
        Some("die"),
        GENERATED,
        Some("master_distribution"),
        None,
        vec![],
    )?);
    components.push(component(
        &b,
        design,
        "rf_input_launch",
        "rf_input_launch",
        "Common RF input launch",
        Some("tx"),
        Some("die"),
        GENERATED,
        None,
        None,
        vec![],
    )?);
    components.push(component(
        &b,
        design,
        "power_ground",
        "power_distribution",
        "Power and ground",
        Some("tx"),
        Some("die"),
        "unrouted_interface",
        None,
        None,
        vec![],
    )?);
    components.push(component(
        &b,
        design,
        "digital_control",
        "digital_control",
        "Digital control",
        Some("tx"),
        Some("die"),
        "unrouted_interface",
        None,
        None,
        vec![],
    )?);
    let mut channel_map = vec![];
    for entry in &layout {
        let (index, ch) = (entry.index, entry.channel_id.as_str());
        let (ant, feed, pa, pc) = (
            format!("ant_{ch}"),
            format!("feed_{ch}"),
            format!("pa_{ch}"),
            format!("pc_{ch}"),
        );
        components.push(component(
            &b,
            design,
            ch,
            "channel_assembly",
            &format!("Channel {ch}"),
            Some("tx"),
            None,
            "logical_group",
            None,
            Some(ch),
            vec![ant.clone(), feed.clone(), pa.clone(), pc.clone()],
        )?);
        components.push(component(
            &b,
            design,
            &ant,
            "patch_radiator_seed",
            "",
            Some(ch),
            Some(host_ant),
            GENERATED,
            Some("master_radiator"),
            Some(ch),
            vec![],
        )?);
        let feed_master = design
            .get("masters")
            .and_then(|m| m.get("master_feed"))
            .ok_or_else(|| key_error("master_feed"))?;
        let feed_family = s(feed_master
            .get("family_id")
            .ok_or_else(|| key_error("family_id"))?);
        components.push(component(
            &b,
            design,
            &feed,
            feed_family,
            "",
            Some(ch),
            Some(host_ant),
            GENERATED,
            Some("master_feed"),
            Some(ch),
            vec![],
        )?);
        components.push(component(
            &b,
            design,
            &pa,
            "transistor_pa",
            "",
            Some(ch),
            Some("die"),
            "device_placeholder",
            Some("master_amplifier_placeholder"),
            Some(ch),
            vec![],
        )?);
        components.push(component(
            &b,
            design,
            &pc,
            "switched_binary_phase",
            "",
            Some(ch),
            Some("die"),
            "device_placeholder",
            Some("master_phase_cell_placeholder"),
            Some(ch),
            vec![],
        )?);
        let mut route_ids = entry.feed_shapes.clone();
        route_ids.push(format!("shape.{ant}.patch"));
        let feed_net = if aip {
            format!("net_{ch}_feed_die")
        } else {
            format!("net_{ch}_feed")
        };
        let reference = if aip { "gnd_pkg" } else { "gnd_die" };
        let mut feed_connection = json!({
            "id": format!("conn_pa_ant_{ch}"), "kind": "rf", "channel_id": ch,
            "terminal_ids": [format!("term.{pa}.rf_out"), format!("term.{feed}.port_signal")],
            "net_id": feed_net, "physical_route_ids": route_ids, "intended_reference_id": reference,
            "route_status": "routed", "route_note": "",
        });
        if aip {
            let (landing, probe) = entry.aip_terminals.as_ref().ok_or_else(none_key)?;
            feed_connection["net_ids"] =
                json!([format!("net_{ch}_feed_die"), format!("net_{ch}_feed_pkg")]);
            feed_connection["route_status"] = json!("unrouted");
            feed_connection["unrouted_segment"] = json!({"from_terminal_id": landing, "to_terminal_id": probe,
                                                         "layer_id": "pkg_feed_metal"});
            feed_connection["route_note"] = json!(
                "package redistribution from the transition landing to the probe \
                                                   pad is not generated; the two nets are deliberately left open"
            );
        }
        connections.push(feed_connection);
        connections.push(json!({"id": format!("conn_pc_pa_{ch}"), "kind": "rf", "channel_id": ch,
                                "terminal_ids": [format!("term.{pc}.rf_out"), format!("term.{pa}.rf_in")],
                                "net_id": format!("net_{ch}_pc_out"), "physical_route_ids": [entry.inter_id],
                                "intended_reference_id": "gnd_die", "route_status": "routed", "route_note": ""}));
        connections.push(json!({"id": format!("conn_bias_{ch}"), "kind": "dc", "channel_id": ch,
                                "terminal_ids": [format!("term.{pa}.supply")], "net_id": "net_vdd_pa",
                                "physical_route_ids": [], "intended_reference_id": "gnd_die",
                                "route_status": "unrouted",
                                "route_note": "supply routing, decoupling and pads are not generated"}));
        connections.push(json!({"id": format!("conn_ctrl_{ch}"), "kind": "digital", "channel_id": ch,
                                "terminal_ids": [format!("term.{pc}.control_bit")],
                                "net_id": format!("net_ctrl_bit_{index:02}"),
                                "physical_route_ids": [], "intended_reference_id": "gnd_die",
                                "route_status": "unrouted",
                                "route_note": "control register, level shifting and routing are not generated"}));
        let mut branch_nets = vec!["net_rf_in".to_string(), format!("net_{ch}_pc_out")];
        if aip {
            branch_nets.extend([format!("net_{ch}_feed_die"), format!("net_{ch}_feed_pkg")]);
        } else {
            branch_nets.push(format!("net_{ch}_feed"));
        }
        let patch_top = b.m(b.get(&format!("shape.{ant}.patch"))?.bbox[5]);
        let length = *lengths.get(ch).ok_or_else(|| key_error(ch))?;
        channel_map.push(json!({
            "channel_id": ch, "index": index, "row": entry.row, "column": entry.column,
            "register_bit": index,
            "position_m": [b.m(xs[entry.column]), b.m(ys[entry.row]), patch_top],
            "radiator_id": ant, "feed_id": feed, "amplifier_id": pa, "phase_cell_id": pc,
            "antenna_port_id": format!("port_ant_{ch}"),
            "rf_branch_net_ids": branch_nets,
            "control_bit_terminal_id": format!("term.{pc}.control_bit"),
            "control_net_id": format!("net_ctrl_bit_{index:02}"),
            "bias_connection_id": format!("conn_bias_{ch}"), "control_connection_id": format!("conn_ctrl_{ch}"),
            "distribution_path_length_m": length,
        }));
    }
    let mut distribution_terminals = vec!["term.rf_input_launch.signal".to_string()];
    distribution_terminals.extend(ids.iter().map(|ch| format!("term.pc_{ch}.rf_in")));
    let mut distribution_routes = vec![pad_id.clone()];
    distribution_routes.extend(tree.iter().cloned());
    connections.push(json!({"id": "conn_distribution", "kind": "rf", "terminal_ids": distribution_terminals,
                            "net_id": "net_rf_in", "physical_route_ids": distribution_routes,
                            "intended_reference_id": "gnd_die", "route_status": "routed", "route_note": ""}));
    if aip {
        connections.push(json!({"id": "conn_ground_die_package", "kind": "rf",
                                "terminal_ids": [], "net_id": "gnd_die", "net_ids": ["gnd_die", "gnd_pkg"],
                                "physical_route_ids": [], "intended_reference_id": null,
                                "route_status": "unrouted",
                                "route_note": "no ground transition joins the die ground and the package ground; \
                                               the RF return path across the chip-package transition is unresolved"}));
    }

    let mut aperture_shapes: Vec<String> = vec![];
    let mut channel_owners: Vec<Value> = vec![];
    for entry in &layout {
        let ch = entry.channel_id.as_str();
        let (feed, pa, pc) = (format!("feed_{ch}"), format!("pa_{ch}"), format!("pc_{ch}"));
        let antenna_side: Vec<String> = if aip {
            vec![
                format!("shape.{feed}.probe_pad"),
                format!("shape.{feed}.probe_via"),
            ]
        } else {
            entry
                .feed_shapes
                .iter()
                .filter(|id| id.ends_with("antenna_side"))
                .cloned()
                .collect()
        };
        let amplifier_side: Vec<String> = entry
            .feed_shapes
            .iter()
            .filter(|id| !antenna_side.contains(id))
            .cloned()
            .collect();
        aperture_shapes.push(format!("shape.ant_{ch}.patch"));
        aperture_shapes.extend(antenna_side);
        channel_owners.push(json!({
            "ownership_id": format!("own_pa_output_{ch}"), "owner_kind": "em_extraction",
            "owner_model": "amplifier output route to the antenna port plane (planned, not extracted)",
            "component_ids": [feed], "shape_ids": amplifier_side, "boundary_port_ids": [format!("port_ant_{ch}")],
            "device_model_ref": "unresolved", "terminal_boundary": "unresolved",
            "included_by_device_model": "unresolved_until_model_documentation_read", "status": UNRESOLVED,
            "note": "",
        }));
        channel_owners.push(json!({
            "ownership_id": format!("own_interstage_{ch}"), "owner_kind": "em_extraction",
            "owner_model": "phase-cell to amplifier interstage route (planned, not extracted)",
            "component_ids": [pc], "shape_ids": [entry.inter_id], "boundary_port_ids": [],
            "status": UNRESOLVED, "note": "",
        }));
        for device in [&pa, &pc] {
            channel_owners.push(json!({
                "ownership_id": format!("own_device_{device}"), "owner_kind": "device_model",
                "owner_model": "unresolved", "component_ids": [device],
                "shape_ids": [format!("shape.{device}.footprint")], "boundary_port_ids": [],
                "device_model_ref": "unresolved", "terminal_boundary": "unresolved",
                "included_by_device_model": "unresolved_until_model_documentation_read",
                "status": UNRESOLVED, "note": "reserved footprint; no device is inserted",
            }));
        }
    }
    let antenna_ports: Vec<&Value> = port_records
        .iter()
        .filter(|p| truthy(&p["channel_id"]))
        .map(|p| &p["id"])
        .collect();
    let mut ownership = vec![json!({
        "ownership_id": "own_aperture", "owner_kind": "em_extraction",
        "owner_model": "finite_aperture_16_port (planned, not extracted)",
        "component_ids": ids.iter().map(|ch| format!("ant_{ch}")).collect::<Vec<_>>(),
        "shape_ids": aperture_shapes, "boundary_port_ids": antenna_ports,
        "status": "resolved",
        "note": "conductors on the antenna side of each port plane belong to the aperture extraction",
    })];
    let mut distribution_shapes = vec![pad_id.clone()];
    distribution_shapes.extend(tree.iter().cloned());
    ownership.push(json!({
        "ownership_id": "own_distribution", "owner_kind": "em_extraction",
        "owner_model": "distribution_1_to_16 (planned, not extracted)",
        "component_ids": ["distribution", "rf_input_launch"], "shape_ids": distribution_shapes,
        "boundary_port_ids": ["port_rf_in"], "status": UNRESOLVED,
        "note": "the sixteen phase-cell input boundaries need a device terminal definition",
    }));
    let stack_components: Vec<&str> = if aip {
        vec!["die", "package"]
    } else {
        vec!["die"]
    };
    let stack_shapes: Vec<&str> = b
        .shapes
        .iter()
        .filter(|shape| shape.component_id == "die" || shape.component_id == "package")
        .map(|shape| shape.id.as_str())
        .collect();
    ownership.push(json!({
        "ownership_id": "own_stack_and_ground", "owner_kind": "em_extraction",
        "owner_model": "shared substrate, dielectrics and ground conductors",
        "component_ids": stack_components, "shape_ids": stack_shapes,
        "boundary_port_ids": [], "status": UNRESOLVED, "shared_reference": true,
        "note": "shared ground must stay in one extraction or use a justified multi-terminal partition; it must \
                 not be split and shorted to an ideal circuit ground",
    }));
    ownership.extend(channel_owners);

    let mut values: Vec<f64> = lengths.values().copied().collect();
    values.sort_by(f64::total_cmp);
    let imbalance = match (values.first(), values.last()) {
        (Some(first), Some(last)) => round11(last - first),
        _ => return Err(empty_sequence()),
    };
    let die_size = [
        b.m(die_outline[2] - die_outline[0]),
        b.m(die_outline[3] - die_outline[1]),
    ];
    let centres: Vec<[f64; 2]> = (0..ROWS)
        .flat_map(|r| (0..COLUMNS).map(move |c| (r, c)))
        .map(|(r, c)| [b.m(xs[c]), b.m(ys[r])])
        .collect();
    let derived = json!({
        "die_outline_m": die_outline.map(|v| b.m(v)), "die_size_m": die_size,
        "die_area_m2": die_size[0] * die_size[1],
        "package_outline_m": package_outline.map(|outline| outline.map(|v| b.m(v))),
        "aperture_element_centres_m": centres,
        "aperture_centre_span_m": [b.m(xs[COLUMNS - 1] - xs[0]), b.m(ys[ROWS - 1] - ys[0])],
        "snapping": [{"parameter": "master_array.dx", "requested_m": dx, "realized_m": b.m(xs[1] - xs[0])},
                     {"parameter": "master_array.dy", "requested_m": dy, "realized_m": b.m(ys[1] - ys[0])}],
        "distribution_path_length_m": lengths,
        "distribution_path_length_imbalance_m": imbalance,
        "radiators_host_body": host_ant, "active_die_count": 1,
    });
    let mut frames = vec![
        json!({"id": "frame_die", "parent": null, "origin_m": [0.0, 0.0, 0.0],
                                 "note": "array centre at x=y=0; z=0 at the die substrate bottom"}),
    ];
    if aip {
        frames.push(json!({"id": "frame_package", "parent": "frame_die", "origin_m": [0.0, 0.0, 0.0],
                           "note": "package layers stacked above the die top metal; same xy origin"}));
    }
    let stackup = json!({
        "layers": field(technology, "layers")?, "materials": field(technology, "materials")?,
        "technology_id": field(technology, "technology_id")?,
        "omitted_physical_features": field(technology, "omitted_physical_features")?,
    });
    let integration_kind = field(technology, "integration_kind")?;
    let bodies = field(technology, "bodies")?;
    let statement = development_label
        .get("statement")
        .ok_or_else(|| key_error("statement"))?
        .clone();
    let mut physical = json!({
        "schema": PHYSICAL_SCHEMA, "architecture": architecture,
        "integration_kind": integration_kind,
        "development_label": development_label,
        "coordinate_convention": constants()["coordinate_convention"],
        "conventions": constants()["convention_record"],
        "fabrication_grid_m": b.grid,
        "stackup": stackup,
        "frames": frames,
        "bodies": bodies,
        "components": components, "shapes": b.shape_values(), "terminals": b.terminal_values(), "nets": nets,
        "connections": connections,
        "port_map": {"wave_definition": WAVE_DEFINITION, "antenna_port_order": "stable channel ID",
                     "ports": port_records},
        "channel_map": channel_map, "ownership": ownership, "derived": derived,
        "provenance": provenance,
    });
    physical["connectivity_report"] = check_connectivity(&physical);
    physical["ownership_report"] = check_ownership(&physical);
    physical["diagnostics"] = Value::Array(diagnostics(&physical, aip, &statement));
    Ok(physical)
}

fn diagnostics(physical: &Value, aip: bool, statement: &Value) -> Vec<Value> {
    let mut process = diag(
        "PROCESS_UNQUALIFIED_DEVELOPMENT_STACK",
        s(statement),
        "technology",
        "warning",
        &["02", "05"],
        "bind a real technology manifest; regenerate and re-check",
        vec![],
    );
    process["message"] = statement.clone();
    let mut out = vec![
        process,
        diag(
            "DEVICE_PLACEHOLDERS_PRESENT",
            "Sixteen amplifier and sixteen phase-cell footprints are reserved placeholders without devices, models \
              or electrical behaviour. Phase bits cannot be evaluated as RF states from this model.",
            "components",
            "warning",
            &["07", "08"],
            "insert designed device cells through Commands 07 and 08",
            vec![],
        ),
    ];
    let strings =
        |value: &Value| -> Vec<String> { rows(value).iter().map(|v| s(v).to_string()).collect() };
    let report = &physical["connectivity_report"];
    for short in rows(&report["shorts"]) {
        let nets = strings(&short["net_ids"]);
        out.push(diag(
            "NET_SHORT",
            &format!(
                "distinct nets are physically connected: {}",
                nets.join(", ")
            ),
            "connectivity_report.shorts",
            "error",
            &["05"],
            "increase spacing or pitch; the edit is rejected",
            nets,
        ));
    }
    for gap in rows(&report["opens"]) {
        let net = s(&gap["net_id"]);
        out.push(diag(
            "NET_OPEN",
            &format!("net {net} is split into {} pieces", gap["cluster_count"]),
            "connectivity_report.opens",
            "error",
            &["05"],
            "",
            vec![net.to_string()],
        ));
    }
    for island in rows(&report["unassigned_islands"]) {
        out.push(diag(
            "CONDUCTIVE_ISLAND",
            "conductor without a net",
            "connectivity_report",
            "error",
            &["05"],
            "",
            strings(island),
        ));
    }
    for entry in rows(&report["terminal_errors"]) {
        let terminal = s(&entry["terminal_id"]);
        out.push(diag(
            "PORT_BINDING_MISSING",
            &format!("terminal {terminal}: {}", s(&entry["reason"])),
            "connectivity_report.terminal_errors",
            "error",
            &["05"],
            "",
            vec![terminal.to_string()],
        ));
    }
    for entry in rows(&report["footprint_intrusions"]) {
        out.push(diag(
            "FOOTPRINT_INTRUSION",
            "a conductor overlaps a reserved device footprint",
            "connectivity_report.footprint_intrusions",
            "error",
            &["05"],
            "",
            vec![
                s(&entry["conductor_shape_id"]).to_string(),
                s(&entry["footprint_shape_id"]).to_string(),
            ],
        ));
    }
    let ownership = &physical["ownership_report"];
    for entry in rows(&ownership["duplicate_owners"]) {
        out.push(diag(
            "DUPLICATE_PARASITIC_OWNER",
            "a physical region has two electrical owners",
            "ownership",
            "error",
            &["05", "10"],
            "",
            vec![s(&entry["shape_id"]).to_string()],
        ));
    }
    if !rows(&ownership["unowned_shape_ids"]).is_empty() {
        out.push(diag(
            "OWNERSHIP_GAP",
            "physical regions without an electrical owner",
            "ownership",
            "error",
            &["05", "10"],
            "",
            strings(&ownership["unowned_shape_ids"]),
        ));
    }
    out.extend(validate_port_map(physical));
    let kinds: BTreeSet<&str> = rows(&physical["connections"])
        .iter()
        .filter(|connection| connection["route_status"] != "routed")
        .map(|connection| s(&connection["kind"]))
        .collect();
    let tail = if aip {
        "; package redistribution and the die-to-package ground transition are not generated, so the RF path from \
         each amplifier to its radiator is open."
    } else {
        "."
    };
    out.push(diag("ROUTE_UNRESOLVED",
                  &format!("{} logical connections have no generated route (kinds: {}). Supply and control routing \
                            are not generated{tail}", rows(&report["unresolved_routes"]).len(),
                           kinds.into_iter().collect::<Vec<_>>().join(", ")),
                  "connections", "warning", &["09", "10"],
                  "generate the routes in Command 09/10 before any integrated claim", vec![]));
    let derived = &physical["derived"];
    let imbalance = derived["distribution_path_length_imbalance_m"]
        .as_f64()
        .unwrap_or(f64::NAN);
    out.push(diag("DISTRIBUTION_PATH_IMBALANCE",
                  &format!("Leaf lengths of the single-layer tree differ by {:.4} mm between row pairs; the generated \
                            network is not phase balanced and the ideal analytical beam evaluation does not include \
                            this.", imbalance * 1e3),
                  "derived.distribution_path_length_m", "warning", &["09", "11"],
                  "equalize branch electrical length in the distribution design", vec![]));
    let size = floats(&derived["die_size_m"]);
    let (width, height) = (
        size.first().copied().unwrap_or(f64::NAN),
        size.get(1).copied().unwrap_or(f64::NAN),
    );
    out.push(diag("DIE_AREA_REVIEW",
                  &format!("Generated die outline {:.3} mm x {:.3} mm; feasibility of this die size is not assessed.",
                           width * 1e3, height * 1e3),
                  "derived.die_size_m", "info", &["02"], "", vec![]));
    sorted_issues(out)
}

/// Export view separating built geometry from future device insertions.
pub fn geometry_manifest(physical: &Value) -> Result<Value> {
    let mut groups: BTreeMap<&str, Vec<Value>> =
        REALIZATIONS.iter().map(|name| (*name, vec![])).collect();
    for shape in rows(&physical["shapes"]) {
        let realization = s(&shape["realization"]);
        groups
            .get_mut(realization)
            .ok_or_else(|| key_error(realization))?
            .push(shape["id"].clone());
    }
    let devices: Vec<&Value> = rows(&physical["components"])
        .iter()
        .filter(|record| record["realization"] == "device_placeholder")
        .map(|record| &record["id"])
        .collect();
    let unrouted: Vec<Value> = rows(&physical["connections"])
        .iter()
        .filter(|connection| connection["route_status"] != "routed")
        .map(|connection| {
            json!({"connection_id": connection["id"], "kind": connection["kind"],
                                 "reason": connection["route_note"]})
        })
        .collect();
    let counts: BTreeMap<&str, usize> = groups
        .iter()
        .map(|(name, ids)| (*name, ids.len()))
        .collect();
    Ok(json!({
        "schema": "metahz.rfdesign-geometry-manifest/v1",
        "architecture": physical["architecture"],
        "development_label": physical["development_label"],
        "actual_generated_geometry": {
            "shape_ids": groups[GENERATED],
            "meaning": "conductor and dielectric boxes that exist in the generated model"},
        "future_real_device_insertions": {
            "shape_ids": groups[FUTURE],
            "component_ids": devices,
            "meaning": "reserved footprints; not transistors, switches, phase cells or amplifiers",
            "status": placeholder_status()},
        "analysis_objects": {
            "shape_ids": groups[ANALYSIS],
            "meaning": "port sheets used by a solver; not fabricated"},
        "unrouted_connections": unrouted,
        "counts": counts,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_round_and_norm_parity() {
        assert_eq!(round11(11350.0 * 1e-8), 0.0001135);
        assert_eq!(round11(-1e-13).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(round11(0.000244140625), 0.00024414062); // exact tie rounds to even
        assert_eq!(floor_div(-3, 2), -2);
        assert_eq!(floor_div(3, 2), 1);
        assert_eq!(
            dist(&[0.0, 0.0, 1.0e-4], &[0.0, 0.0, 1.1e-4]),
            (1.1e-4_f64 - 1.0e-4).abs()
        );
        assert_eq!(hypot(&[3.0, 4.0]), 5.0);
        assert_eq!(hypot(&[0.0, 1.0, 0.0]), 1.0);
    }
}
