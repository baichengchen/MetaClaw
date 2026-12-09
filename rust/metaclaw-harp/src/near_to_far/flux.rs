//! Closed radiation monitors on existing Yee planes (`flux_surface.py`) and
//! their preparation/extraction in `antenna.py`.
//!
//! The first declared box is the primary monitor that supplies every legacy
//! output; later boxes are reference-only diagnostics sharing the same probe
//! register and accumulator. Nothing is averaged, reordered, interpolated to a
//! requested plane or redefined from an energy balance.
use super::{Complex64 as C, Result, SurfaceError, cx, invalid, pyjson};
use crate::{
    direct::SurfaceMonitor,
    output::{self, FluxTerm},
    physical::{MU0, MetricSampler, PhysicalMesh},
};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

pub const SINGLE: &str = "radiation_flux_box_m";
pub const MULTIPLE: &str = "radiation_flux_boxes_m";
pub const MAXIMUM_BOXES: usize = 8;
pub const RECORD_SCHEMA: &str = "metaclaw.harp-radiation-monitors/1";
/// One float64 row (e, h0, h1, w0, w1, signed area) per face term.
pub const TERM_BYTES: usize = 48;
/// int64 index, uint8 magnetic flag and float64 scale per probe.
pub const PROBE_METADATA_BYTES: usize = 17;
/// complex128 accumulator per probe per frequency.
pub const ACCUMULATOR_BYTES_PER_FREQUENCY: usize = 16;
/// `max_power_accumulator_bytes` default of `_prepare_surface`.
pub const DEFAULT_ACCUMULATOR_BUDGET_BYTES: u64 = 512 << 20;
/// Reference resistance hard-coded in the original incident-power extraction.
pub const REFERENCE_OHMS: f64 = 50.;
pub const POWER_RESPONSE_SCHEMA: &str = "metaclaw.antenna-power-response/1";
/// The `/1` response plus `dielectric_by_material`; emitted only on request.
pub const POWER_RESPONSE_BY_MATERIAL_SCHEMA: &str = "metaclaw.antenna-power-response/2";
/// Largest admitted `|sum of material dielectric losses - total| / total`.
pub const MATERIAL_SUM_RELATIVE_LIMIT: f64 = 1e-9;

/// Scene setting that raises (or lowers) the power-monitor accumulator budget
/// for one request. Absent, the default guard stands.
pub const POWER_MONITOR_BUDGET_SETTING: &str = "power_monitor_max_bytes";

/// The accumulator budget of one request: the case-level
/// `max_power_accumulator_bytes` of `_prepare_surface` when present, else the
/// opt-in `settings.power_monitor_max_bytes` (an integer, already checked
/// against the memory caps by scene admission), else the default.
pub(crate) fn accumulator_limit(case: &Value) -> Result<u64> {
    match case.get("max_power_accumulator_bytes") {
        None => match case.get("settings").and_then(|s| s.get(POWER_MONITOR_BUDGET_SETTING)) {
            None => Ok(DEFAULT_ACCUMULATOR_BUDGET_BYTES),
            Some(v) => v.as_u64().filter(|n| *n > 0).ok_or_else(|| {
                SurfaceError::Invalid("power_monitor_max_bytes must be a positive integer".into())
            }),
        },
        Some(v) => v.as_u64().or_else(|| {
            v.as_f64().filter(|x| x.is_finite() && *x >= 0.).map(|x| x as u64)
        }).ok_or_else(|| SurfaceError::Invalid("Invalid max_power_accumulator_bytes".into())),
    }
}

fn bounds_message(label: &str) -> SurfaceError {
    SurfaceError::Invalid(format!(
        "{label} requires six finite SI bounds with positive extents"
    ))
}

/// Typed half of `validate_bounds`: finite values and positive extents.
pub fn check_bounds(bounds: &[f64; 6], label: &str) -> Result<[f64; 6]> {
    if bounds.iter().any(|v| !v.is_finite()) || (0..3).any(|a| bounds[2 * a] >= bounds[2 * a + 1]) {
        return Err(bounds_message(label));
    }
    Ok(*bounds)
}

/// `validate_bounds`: six finite numbers (not booleans) with positive extents.
pub fn validate_bounds(value: &Value, label: &str) -> Result<[f64; 6]> {
    let items = value
        .as_array()
        .filter(|a| a.len() == 6)
        .ok_or_else(|| bounds_message(label))?;
    let mut bounds = [0.; 6];
    for (slot, item) in bounds.iter_mut().zip(items) {
        *slot = item.as_f64().ok_or_else(|| bounds_message(label))?;
    }
    check_bounds(&bounds, label)
}

/// `validate_boxes`: one to [`MAXIMUM_BOXES`] distinct boxes in declared order.
pub fn validate_boxes(value: &Value) -> Result<Vec<[f64; 6]>> {
    let items = value.as_array().filter(|a| !a.is_empty()).ok_or_else(|| {
        SurfaceError::Invalid(format!(
            "{MULTIPLE} requires a non-empty ordered list of six-bound boxes"
        ))
    })?;
    if items.len() > MAXIMUM_BOXES {
        return invalid(format!(
            "{MULTIPLE} admits at most {MAXIMUM_BOXES} boxes; {} declared",
            items.len()
        ));
    }
    let mut boxes = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        boxes.push(validate_bounds(item, &format!("{MULTIPLE}[{i}]"))?);
    }
    for i in 0..boxes.len() {
        if boxes[..i].contains(&boxes[i]) {
            return invalid(format!(
                "{MULTIPLE}[{i}] repeats an earlier box; declare each monitor once"
            ));
        }
    }
    Ok(boxes)
}

/// Python `==` for JSON values: numbers compare numerically, booleans as 0/1.
fn py_eq(a: &Value, b: &Value) -> bool {
    fn number(v: &Value) -> Option<f64> {
        match v {
            Value::Bool(b) => Some(f64::from(u8::from(*b))),
            Value::Number(n) => n.as_f64(),
            _ => None,
        }
    }
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(x), Some(y)) => x == y,
            _ => x.as_f64() == y.as_f64(),
        },
        (Value::Null, Value::Null) => true,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| py_eq(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| py_eq(v, w)))
        }
        _ => match (number(a), number(b)) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
    }
}

fn settings_of(case: &Value) -> Map<String, Value> {
    // Python `case.get('settings') or {}`.
    case.get("settings")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

/// Resolved monitor request; both `None` keeps the historical default box.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeclaredRequest {
    pub single: Option<[f64; 6]>,
    pub boxes: Option<Vec<[f64; 6]>>,
}

impl DeclaredRequest {
    pub fn collection_declared(&self) -> bool {
        self.boxes.is_some()
    }
}

/// `declared(case)`: a top-level copy must equal its settings copy, and a
/// single box beside a collection must equal its first (primary) entry.
pub fn declared(case: &Value) -> Result<DeclaredRequest> {
    let settings = settings_of(case);
    let top = case.as_object();
    let mut values = [Value::Null, Value::Null];
    for (slot, key) in values.iter_mut().zip([SINGLE, MULTIPLE]) {
        let in_case = top.and_then(|o| o.get(key));
        if let (Some(a), Some(b)) = (in_case, settings.get(key))
            && !py_eq(a, b)
        {
            return invalid(format!("Conflicting {key} case and settings"));
        }
        *slot = in_case
            .or_else(|| settings.get(key))
            .cloned()
            .unwrap_or(Value::Null);
    }
    let single = if values[0].is_null() {
        None
    } else {
        Some(validate_bounds(&values[0], SINGLE)?)
    };
    let boxes = if values[1].is_null() {
        None
    } else {
        Some(validate_boxes(&values[1])?)
    };
    if let (Some(s), Some(b)) = (&single, &boxes)
        && *s != b[0]
    {
        return invalid(conflict_message());
    }
    Ok(DeclaredRequest { single, boxes })
}

fn conflict_message() -> String {
    format!(
        "Conflicting {SINGLE} and {MULTIPLE} declarations; the single box must equal the first declared box"
    )
}

/// `radiation_request_token(case)`: the exact declared request text that
/// binds preparation (Python `json.dumps(..., sort_keys=True)`).
pub fn radiation_request_token(case: &Value) -> String {
    let settings = settings_of(case);
    let mut token = Map::new();
    for key in [SINGLE, MULTIPLE] {
        let value = case
            .get(key)
            .or_else(|| settings.get(key))
            .cloned()
            .unwrap_or(Value::Null);
        token.insert(key.to_owned(), value);
    }
    pyjson::dumps(&Value::Object(token))
}

/// `energy_box_fractions`: each Yee energy control volume clipped to a box,
/// as per-direction fractions of its control interval.
pub fn energy_box_fractions(
    axes: [&[f64]; 3],
    magnetic: bool,
    component: usize,
    bounds: [[f64; 2]; 3],
) -> [Vec<f64>; 3] {
    core::array::from_fn(|direction| {
        let axis = axes[direction];
        let n = axis.len();
        let mid: Vec<f64> = axis.windows(2).map(|w| (w[0] + w[1]) / 2.).collect();
        let (low, high): (Vec<f64>, Vec<f64>) = if magnetic && direction == component {
            (
                core::iter::once(axis[0])
                    .chain(mid.iter().copied())
                    .collect(),
                mid.iter()
                    .copied()
                    .chain(core::iter::once(axis[n - 1]))
                    .collect(),
            )
        } else if (direction == component) ^ magnetic {
            (axis[..n - 1].to_vec(), axis[1..].to_vec())
        } else {
            (mid[..mid.len() - 1].to_vec(), mid[1..].to_vec())
        };
        let [b0, b1] = bounds[direction];
        low.iter()
            .zip(&high)
            .map(|(&lo, &hi)| {
                let top = if hi <= b1 { hi } else { b1 };
                let bottom = if lo >= b0 { lo } else { b0 };
                let d = top - bottom;
                (if 0. >= d { 0. } else { d }) / (hi - lo)
            })
            .collect()
    })
}

/// Explicit physical facts `select` reads from a scene.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneBounds {
    /// Conductor then dielectric body bounds.
    pub geometry: Vec<[f64; 6]>,
    /// Per port: the source sheet and the integration-line bounding box.
    /// `None` when the ports cannot be read; only explicit boxes need them.
    pub sources: Option<Vec<[f64; 6]>>,
    pub pml_cells: usize,
}

fn six(value: Option<&Value>) -> Option<[f64; 6]> {
    let items = value?.as_array().filter(|a| a.len() == 6)?;
    let mut out = [0.; 6];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = item.as_f64()?;
    }
    Some(out)
}

fn port_sources(scene: &Value) -> Option<Vec<[f64; 6]>> {
    let mut out = Vec::new();
    for port in scene.get("ports")?.as_array()? {
        out.push(six(port.get("sheet_bounds_m"))?);
        let line = port.get("integration_line_m")?.as_array()?;
        let points: Option<Vec<[f64; 3]>> = line
            .iter()
            .map(|p| {
                let p = p.as_array().filter(|p| p.len() == 3)?;
                Some([p[0].as_f64()?, p[1].as_f64()?, p[2].as_f64()?])
            })
            .collect();
        let points = points.filter(|p| !p.is_empty())?;
        let mut b = [0.; 6];
        for a in 0..3 {
            b[2 * a] = points.iter().map(|p| p[a]).fold(f64::INFINITY, f64::min);
            b[2 * a + 1] = points
                .iter()
                .map(|p| p[a])
                .fold(f64::NEG_INFINITY, f64::max);
        }
        out.push(b);
    }
    Some(out)
}

impl SceneBounds {
    pub fn from_scene(scene: &Value) -> Result<Self> {
        let body =
            || SurfaceError::Invalid("Flux surface requires explicit physical body bounds".into());
        let mut geometry = Vec::new();
        for key in ["conductors", "dielectrics"] {
            for record in scene.get(key).and_then(Value::as_array).ok_or_else(body)? {
                geometry.push(six(record.get("bounds_m")).ok_or_else(body)?);
            }
        }
        if let Some(fields) = scene.get("height_fields") {
            for value in fields.as_array().ok_or_else(body)? {
                let origin: [f64; 3] =
                    serde_json::from_value(value.get("origin_m").cloned().ok_or_else(body)?)
                        .map_err(|_| body())?;
                let pitch: [f64; 2] =
                    serde_json::from_value(value.get("pitch_m").cloned().ok_or_else(body)?)
                        .map_err(|_| body())?;
                let shape: [usize; 2] =
                    serde_json::from_value(value.get("shape").cloned().ok_or_else(body)?)
                        .map_err(|_| body())?;
                if let Some(raw) = value.get("heights_m") {
                    let heights: Vec<f64> =
                        serde_json::from_value(raw.clone()).map_err(|_| body())?;
                    let field = crate::physical::HeightField {
                        id: "enclosure".into(),
                        material: 0,
                        origin_m: origin,
                        pitch_m: pitch,
                        shape,
                        heights_m: heights,
                    };
                    field.validate(1).map_err(|_| body())?;
                    geometry.push(field.bounds());
                } else {
                    // Payload bytes are admitted by ScenePlan. Enclosure conservatively
                    // includes every declared level, including unused levels; never omits material.
                    let levels: Vec<f64> = serde_json::from_value(
                        value.get("height_levels_m").cloned().ok_or_else(body)?,
                    )
                    .map_err(|_| body())?;
                    if levels.is_empty()
                        || levels.len() > 256
                        || levels.iter().any(|v| !v.is_finite() || *v < 0.)
                        || shape.iter().any(|v| *v == 0 || *v > 1024)
                        || origin.iter().any(|v| !v.is_finite())
                        || pitch.iter().any(|v| !v.is_finite() || *v <= 0.)
                    {
                        return Err(body());
                    }
                    let bounds = [
                        origin[0],
                        origin[0] + pitch[0] * shape[0] as f64,
                        origin[1],
                        origin[1] + pitch[1] * shape[1] as f64,
                        origin[2],
                        origin[2] + levels.iter().copied().fold(0., f64::max),
                    ];
                    geometry.push(check_bounds(&bounds, "height-field enclosure")?);
                }
            }
        }
        let pml_cells = scene
            .get("mesh")
            .and_then(|m| m.get("pml_cells"))
            .and_then(Value::as_u64)
            .ok_or_else(|| SurfaceError::Invalid("Flux surface requires mesh.pml_cells".into()))?
            as usize;
        Ok(Self {
            geometry,
            sources: port_sources(scene),
            pml_cells,
        })
    }
}

/// `scene['mesh']['axes_m'][q] for q in 'xyz'`.
pub fn scene_axes(scene: &Value) -> Result<[Vec<f64>; 3]> {
    let mut axes: [Vec<f64>; 3] = Default::default();
    for (axis, q) in axes.iter_mut().zip(["x", "y", "z"]) {
        *axis = scene
            .get("mesh")
            .and_then(|m| m.get("axes_m"))
            .and_then(|a| a.get(q))
            .and_then(Value::as_array)
            .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
            .ok_or_else(|| {
                SurfaceError::Invalid(
                    "Flux surface requires three strictly increasing finite Yee axes".into(),
                )
            })?;
    }
    Ok(axes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionKind {
    GeometryTwoPlaneOffset,
    ExactExistingYeePlanes,
}

impl SelectionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GeometryTwoPlaneOffset => "geometry_two_plane_offset",
            Self::ExactExistingYeePlanes => "exact_existing_yee_planes",
        }
    }
}

/// Existing-plane indices, exact compiled bounds and quadrature term count.
#[derive(Clone, Debug, PartialEq)]
pub struct Selection {
    pub plane_indices: [[usize; 2]; 3],
    pub bounds_m: [[f64; 2]; 3],
    pub requested_bounds_m: Option<[f64; 6]>,
    pub selection: SelectionKind,
    pub quadrature_terms: usize,
}

impl Selection {
    pub fn to_json(&self) -> Value {
        json!({
            "plane_indices": self.plane_indices,
            "bounds_m": self.bounds_m,
            "requested_bounds_m": self.requested_bounds_m,
            "selection": self.selection.as_str(),
            "quadrature_terms": self.quadrature_terms,
        })
    }
}

fn bisect_left(axis: &[f64], value: f64) -> usize {
    axis.partition_point(|&x| x < value)
}

/// `select`: explicit boxes must lie on exact existing planes and strictly
/// enclose every body and source; every surrounding H half-plane stays
/// outside CPML. No interpolation, rounding or node insertion.
pub fn select(
    axes: &[Vec<f64>; 3],
    scene: &SceneBounds,
    requested: Option<&[f64; 6]>,
    label: &str,
) -> Result<Selection> {
    if scene.geometry.is_empty() {
        return invalid("Flux surface requires explicit physical body bounds");
    }
    if axes.iter().any(|a| {
        a.len() < 4 || a.iter().any(|v| !v.is_finite()) || a.windows(2).any(|w| w[1] <= w[0])
    }) {
        return invalid("Flux surface requires three strictly increasing finite Yee axes");
    }
    let mut planes = [[0isize; 2]; 3];
    let requested = match requested {
        None => {
            for (a, pair) in planes.iter_mut().enumerate() {
                let low = scene
                    .geometry
                    .iter()
                    .map(|b| b[2 * a])
                    .fold(f64::INFINITY, f64::min);
                let high = scene
                    .geometry
                    .iter()
                    .map(|b| b[2 * a + 1])
                    .fold(f64::NEG_INFINITY, f64::max);
                *pair = [
                    bisect_left(&axes[a], low) as isize - 2,
                    bisect_left(&axes[a], high) as isize + 2,
                ];
            }
            None
        }
        Some(r) => {
            let r = check_bounds(r, label)?;
            for (a, pair) in planes.iter_mut().enumerate() {
                for (side, slot) in pair.iter_mut().enumerate() {
                    let coordinate = r[2 * a + side];
                    let index = bisect_left(&axes[a], coordinate);
                    if axes[a].get(index) != Some(&coordinate) {
                        return invalid(format!(
                            "{label} plane is not an exact existing Yee coordinate"
                        ));
                    }
                    *slot = index as isize;
                }
            }
            let sources = scene.sources.as_ref().ok_or_else(|| {
                SurfaceError::Invalid(
                    "Flux surface requires explicit port sheet bounds and integration lines".into(),
                )
            })?;
            if scene.geometry.iter().chain(sources).any(|b| {
                (0..3).any(|a| {
                    !(r[2 * a] < b[2 * a]
                        && b[2 * a] <= b[2 * a + 1]
                        && b[2 * a + 1] < r[2 * a + 1])
                })
            }) {
                return invalid(format!(
                    "{label} must strictly enclose every body and source in vacuum"
                ));
            }
            Some(r)
        }
    };
    let pml = scene.pml_cells as isize;
    if planes
        .iter()
        .enumerate()
        .any(|(a, &[lo, hi])| lo <= pml || hi >= axes[a].len() as isize - pml - 1)
    {
        return invalid(
            "Flux surface lacks CPML clearance for the complete E/H interpolation stencil",
        );
    }
    let plane_indices = planes.map(|[lo, hi]| [lo as usize, hi as usize]);
    let spans = plane_indices.map(|[lo, hi]| hi - lo);
    let mut terms = 0;
    for normal in 0..3 {
        for c in (0..3).filter(|&c| c != normal) {
            terms += spans[c] * (spans[3 - normal - c] + 1);
        }
    }
    Ok(Selection {
        plane_indices,
        bounds_m: core::array::from_fn(|a| plane_indices[a].map(|i| axes[a][i])),
        requested_bounds_m: requested,
        selection: if requested.is_none() {
            SelectionKind::GeometryTwoPlaneOffset
        } else {
            SelectionKind::ExactExistingYeePlanes
        },
        quadrature_terms: 2 * terms,
    })
}

/// `select_declared`: ordered selections; index 0 is the primary monitor.
pub fn select_declared(
    axes: &[Vec<f64>; 3],
    scene: &SceneBounds,
    request: &DeclaredRequest,
) -> Result<Vec<Selection>> {
    let Some(boxes) = &request.boxes else {
        return Ok(vec![select(axes, scene, request.single.as_ref(), SINGLE)?]);
    };
    if request.single.is_some_and(|s| s != boxes[0]) {
        return invalid(conflict_message());
    }
    boxes
        .iter()
        .enumerate()
        .map(|(i, b)| select(axes, scene, Some(b), &format!("{MULTIPLE}[{i}]")))
        .collect()
}

/// One prepared closed box: original term order, its probe usage and the
/// probes it added to the shared register.
#[derive(Clone)]
pub struct PreparedBox {
    pub ordinal: usize,
    pub selection: Selection,
    pub terms: Vec<FluxTerm>,
    pub field_dofs: usize,
    pub new_field_dofs: usize,
    pub shared_field_dofs: usize,
}

/// Probe sections appended after the flux probes, in the original order.
#[derive(Clone, Copy, Debug, Default)]
pub struct MonitorTail<'a> {
    /// Finite-copper surface electric indices (`copper_surface['indices']`).
    pub skin: &'a [usize],
    /// Modal port electric indices (`mesh.port_indices` with a port mode).
    pub mode: &'a [usize],
    /// Modal port zeroed electric indices.
    pub zero: &'a [usize],
}

/// The complete resident power-monitor gather of `_prepare_surface`.
#[derive(Clone)]
pub struct RadiationMonitors {
    pub indices: Vec<usize>,
    pub magnetic: Vec<bool>,
    pub scales: Vec<f64>,
    pub boxes: Vec<PreparedBox>,
    pub collection_declared: bool,
    pub loss_indices: Vec<usize>,
    pub loss_start: usize,
    pub skin_start: usize,
    pub mode_start: usize,
    pub zero_start: usize,
}

type ProbeKey = (bool, usize, [usize; 3]);

impl RadiationMonitors {
    /// Closed Yee face quadrature: each term pairs `E_c` on its primal edge
    /// with `H_a` linearly placed on the same plane from its two normal half
    /// planes; the area uses the E primal width and the transverse dual width
    /// clipped to the box. Boxes share one probe register in declared order.
    pub fn prepare(
        mesh: &PhysicalMesh,
        selections: &[Selection],
        collection_declared: bool,
        tail: MonitorTail<'_>,
    ) -> Result<Self> {
        Self::prepare_sampled(
            &MetricSampler::Full(mesh),
            selections,
            collection_declared,
            tail,
        )
    }

    pub(crate) fn prepare_sampled(
        mesh: &MetricSampler<'_>,
        selections: &[Selection],
        collection_declared: bool,
        tail: MonitorTail<'_>,
    ) -> Result<Self> {
        Self::prepare_sampled_inner(mesh, selections, collection_declared, tail, None)
    }

    /// Five-face half-domain gather. The symmetry wall is omitted and the
    /// remaining quadrature is clipped to its physical (possibly dual) plane.
    pub(crate) fn prepare_reflected_sampled(
        mesh: &MetricSampler<'_>,
        selections: &[Selection],
        collection_declared: bool,
        tail: MonitorTail<'_>,
        face: usize,
        magnetic: bool,
    ) -> Result<Self> {
        Self::prepare_sampled_inner(mesh, selections, collection_declared, tail, Some((face, magnetic)))
    }

    fn prepare_sampled_inner(
        mesh: &MetricSampler<'_>,
        selections: &[Selection],
        collection_declared: bool,
        tail: MonitorTail<'_>,
        reflected: Option<(usize, bool)>,
    ) -> Result<Self> {
        if selections.is_empty() {
            return invalid("Flux surface requires at least one selected box");
        }
        let mut plan = Self {
            indices: Vec::new(),
            magnetic: Vec::new(),
            scales: Vec::new(),
            boxes: Vec::with_capacity(selections.len()),
            collection_declared,
            loss_indices: Vec::new(),
            loss_start: 0,
            skin_start: 0,
            mode_start: 0,
            zero_start: 0,
        };
        let mut keys: HashMap<ProbeKey, usize> = HashMap::new();
        let axes = mesh.axes();
        for (ordinal, selection) in selections.iter().enumerate() {
            let planes = selection.plane_indices;
            if planes
                .iter()
                .enumerate()
                .any(|(a, &[lo, hi])| lo >= hi
                    || (lo == 0 && reflected.map(|(f, _)| f) != Some(2 * a))
                    || (hi + 1 >= axes[a].len() && reflected.map(|(f, _)| f) != Some(2 * a + 1)))
            {
                return invalid("Flux surface planes leave the Yee lattice");
            }
            let before = plan.indices.len();
            let mut used = HashSet::new();
            let mut terms = Vec::with_capacity(selection.quadrature_terms);
            for normal in 0..3 {
                for (side, &plane) in planes[normal].iter().enumerate() {
                    if reflected.map(|(f, _)| f) == Some(2 * normal + side) {
                        continue;
                    }
                    for ec in (0..3).filter(|&c| c != normal) {
                        let hc = 3 - normal - ec;
                        let sign = (if ec == (normal + 1) % 3 { 1. } else { -1. })
                            * (if side == 0 { -1. } else { 1. });
                        for u in planes[ec][0]..planes[ec][1] {
                            for v in planes[hc][0]..=planes[hc][1] {
                                if let Some((face, magnetic)) = reflected {
                                    let axis = face / 2;
                                    let edge = if face % 2 == 0 { planes[axis][0] } else { planes[axis][1] };
                                    // Wall tangential E is constrained for PEC; the
                                    // PMC guard has no tangential E degree of freedom.
                                    if hc == axis && v == edge {
                                        continue;
                                    }
                                    // Normal E on a dual PMC wall is exactly zero.
                                    if magnetic && ec == axis
                                        && (if face % 2 == 0 { u == edge } else { u + 1 == edge }) {
                                        continue;
                                    }
                                }
                                let mut g = [0; 3];
                                g[normal] = plane;
                                g[ec] = u;
                                g[hc] = v;
                                let e = plan.register(mesh, &mut keys, false, ec, g)?;
                                let mut gm = g;
                                gm[normal] -= 1;
                                let h0 = plan.register(mesh, &mut keys, true, hc, gm)?;
                                let h1 = plan.register(mesh, &mut keys, true, hc, g)?;
                                let left = axes[normal][plane] - axes[normal][plane - 1];
                                let right = axes[normal][plane + 1] - axes[normal][plane];
                                let lo = selection.bounds_m[hc][0];
                                let hi = selection.bounds_m[hc][1];
                                let vlow = py_max((axes[hc][v - 1] + axes[hc][v]) / 2., lo);
                                let vhigh = py_min((axes[hc][v + 1] + axes[hc][v]) / 2., hi);
                                let area = (axes[ec][u + 1] - axes[ec][u]) * (vhigh - vlow);
                                terms.push(FluxTerm {
                                    e,
                                    h0,
                                    h1,
                                    w0: right / (left + right),
                                    w1: left / (left + right),
                                    area: sign * area,
                                });
                                used.extend([e, h0, h1]);
                            }
                        }
                    }
                }
            }
            let fresh = plan.indices.len() - before;
            plan.boxes.push(PreparedBox {
                ordinal,
                selection: selection.clone(),
                terms,
                field_dofs: used.len(),
                new_field_dofs: fresh,
                shared_field_dofs: used.len() - fresh,
            });
        }
        plan.loss_indices = mesh
            .loss_indices()
            .map_err(|e| SurfaceError::Invalid(format!("Power monitor loss support: {e:?}")))?;
        let ne = mesh.layout().count(true);
        if tail
            .skin
            .iter()
            .chain(tail.mode)
            .chain(tail.zero)
            .any(|&i| i >= ne)
        {
            return invalid("Power monitor tail index lies outside the electric Yee state");
        }
        plan.loss_start = plan.indices.len();
        let loss = plan.loss_indices.clone();
        plan.push_electric(&loss);
        plan.skin_start = plan.indices.len();
        plan.push_electric(tail.skin);
        plan.mode_start = plan.indices.len();
        plan.push_electric(tail.mode);
        plan.zero_start = plan.indices.len();
        plan.push_electric(tail.zero);
        Ok(plan)
    }

    /// Declared request, selection and preparation as `_prepare_surface`
    /// performs them, including the explicit accumulator memory budget.
    pub fn from_case(
        mesh: &PhysicalMesh,
        case: &Value,
        tail: MonitorTail<'_>,
        frequencies: usize,
    ) -> Result<Self> {
        Self::from_case_sampled(&MetricSampler::Full(mesh), case, tail, frequencies)
    }

    pub(crate) fn from_case_sampled(
        mesh: &MetricSampler<'_>,
        case: &Value,
        tail: MonitorTail<'_>,
        frequencies: usize,
    ) -> Result<Self> {
        let request = declared(case)?;
        let scene = SceneBounds::from_scene(case.get("scene").unwrap_or(&Value::Null))?;
        let selections = select_declared(mesh.axes(), &scene, &request)?;
        let plan = Self::prepare_sampled(mesh, &selections, request.collection_declared(), tail)?;
        let limit = accumulator_limit(case)?;
        plan.check_accumulator_budget(frequencies, limit)?;
        Ok(plan)
    }

    fn push_electric(&mut self, ids: &[usize]) {
        for &i in ids {
            self.indices.push(i);
            self.scales.push(1.);
            self.magnetic.push(false);
        }
    }

    fn register(
        &mut self,
        mesh: &MetricSampler<'_>,
        keys: &mut HashMap<ProbeKey, usize>,
        magnetic: bool,
        c: usize,
        g: [usize; 3],
    ) -> Result<usize> {
        if let Some(&slot) = keys.get(&(magnetic, c, g)) {
            return Ok(slot);
        }
        let gi = g.map(|x| i32::try_from(x).unwrap_or(i32::MAX));
        let index = if magnetic {
            mesh.layout().magnetic_index(c, gi)
        } else {
            mesh.layout().electric_index(c, gi)
        }
        .ok_or_else(|| {
            SurfaceError::Invalid("Flux surface probe lies outside the Yee lattice".into())
        })?;
        let scale = if magnetic {
            mesh.magnetic(index).map(|sh| 1. / (MU0 * sh))
        } else {
            mesh.electric(index).map(|value| value.ie)
        };
        let scale = scale.filter(|s| s.is_finite() && *s > 0.).ok_or_else(|| {
            SurfaceError::Invalid("Flux surface probe lacks a finite positive state scale".into())
        })?;
        let slot = self.indices.len();
        self.indices.push(index);
        self.scales.push(scale);
        self.magnetic.push(magnetic);
        keys.insert((magnetic, c, g), slot);
        Ok(slot)
    }

    /// `monitored_field_dofs * frequencies * 16 <= limit`.
    pub fn check_accumulator_budget(&self, frequencies: usize, limit_bytes: u64) -> Result<u64> {
        let bytes = (self.indices.len() as u64)
            .saturating_mul(frequencies as u64)
            .saturating_mul(ACCUMULATOR_BYTES_PER_FREQUENCY as u64);
        if bytes > limit_bytes {
            return invalid(
                "Requested physical power monitors exceed their explicit accumulator memory budget",
            );
        }
        Ok(bytes)
    }

    /// The one resident gather consumed by the Direct executor.
    pub fn surface_monitor(&self) -> SurfaceMonitor<'_> {
        SurfaceMonitor {
            indices: &self.indices,
            magnetic: &self.magnetic,
            scales: &self.scales,
        }
    }

    pub fn primary(&self) -> &PreparedBox {
        &self.boxes[0]
    }

    /// Probes owned by the closed flux monitors (before the loss section).
    pub fn flux_field_dofs(&self) -> usize {
        self.loss_start
    }

    /// `preparation['surface_flux_monitor']`.
    pub fn preparation_record(&self, frequencies: usize) -> Value {
        let primary = self.primary();
        let mut record = json!({
            "bounds_m": primary.selection.bounds_m,
            "monitored_field_dofs": self.indices.len(),
            "quadrature_terms": primary.terms.len(),
            "additional_dft_bytes": self.indices.len() * frequencies * ACCUMULATOR_BYTES_PER_FREQUENCY,
            "phase_workspace_bytes": frequencies * 4 * 8,
            "fourier_phase_policy": "one electric and magnetic phase pair per frequency per native step; original component clocks and multiply order retained",
            "loss_dofs": self.loss_indices.len(),
            "scope": "native radiation and separate physical copper/dielectric volume loss",
        });
        if primary.selection.requested_bounds_m.is_some()
            && let (Some(out), Value::Object(extra)) =
                (record.as_object_mut(), primary.selection.to_json())
        {
            out.extend(extra);
        }
        record
    }

    /// `flux_surface.record`: versioned ordered description of every box.
    pub fn monitors_record(&self, frequencies: usize) -> Value {
        let nf = frequencies;
        let rows: Vec<Value> = self
            .boxes
            .iter()
            .map(|m| {
                let s = &m.selection;
                json!({
                    "ordinal": m.ordinal,
                    "role": if m.ordinal == 0 { "primary" } else { "reference" },
                    "selection": s.selection.as_str(),
                    "requested_bounds_m": s.requested_bounds_m,
                    "plane_indices": s.plane_indices,
                    "bounds_m": s.bounds_m,
                    "quadrature_terms": m.terms.len(),
                    "field_dofs": m.field_dofs,
                    "new_field_dofs": m.new_field_dofs,
                    "shared_field_dofs": m.shared_field_dofs,
                    "host_term_bytes": TERM_BYTES * m.terms.len(),
                    "accumulator_bytes": ACCUMULATOR_BYTES_PER_FREQUENCY * nf * m.new_field_dofs,
                    "probe_metadata_bytes": PROBE_METADATA_BYTES * m.new_field_dofs,
                })
            })
            .collect();
        let reference = &self.boxes[1..];
        let sum = |f: &dyn Fn(&PreparedBox) -> usize| reference.iter().map(f).sum::<usize>();
        json!({
            "schema": RECORD_SCHEMA,
            "count": rows.len(),
            "primary_index": 0,
            "collection_declared": self.collection_declared,
            "monitors": rows,
            "monitored_flux_field_dofs": self.loss_start,
            "frequencies": nf,
            "primary_quadrature_terms": self.boxes[0].terms.len(),
            "reference_quadrature_terms": sum(&|m| m.terms.len()),
            "reference_new_field_dofs": sum(&|m| m.new_field_dofs),
            "reference_host_term_bytes": sum(&|m| TERM_BYTES * m.terms.len()),
            "reference_accumulator_bytes": sum(&|m| ACCUMULATOR_BYTES_PER_FREQUENCY * nf * m.new_field_dofs),
            "reference_probe_metadata_bytes": sum(&|m| PROBE_METADATA_BYTES * m.new_field_dofs),
            "host_retention": "each box keeps one float64 host term array (48 bytes per term) for extraction; the primary array is the legacy terms object, not a copy; per-box selection metadata is small Python data outside the array ledger",
            "integration": {
                "flux": "sum over face terms of 0.5*signed_area*Re(E_tangential*conj(H_tangential)) with outward normals over exact existing Yee planes; exp(-i omega t)",
                "magnetic_placement": "H interpolated linearly to the E plane from its two normal half planes using actual widths",
                "clocks": "E phasor at (n+1)dt and H phasor at (n+1/2)dt from the one shared native DFT; no extra resampling",
                "units": "same raw finite-integral normalization as radiated_power_spectral",
                "aggregation": "none; boxes are not averaged and no power is redefined from an energy balance",
                "qualification": "raw numerical outputs; monitor placement and continuum accuracy remain unqualified",
            },
            "primary_policy": "the first declared box supplies radiated_power_spectral, prad_over_pinc, power_balance_fraction_incident, surface_bounds_m and surface_field_dft",
            "workload": "reference boxes add their new face probes to the one resident gather (accumulator and probe rows on the execution device, or on the host for the CPU route) and retain their host term arrays; extraction loops over every box on the host; no volume field copy, extra kernel, graph, host callback or per-step synchronization",
        })
    }

    /// Power part of `collect_observables` over the monitor DFT
    /// (`State::surface_dft`, probe-major `m * nf + f`) and the port DFT
    /// (`State::port_dft`: voltage, current, source per frequency).
    ///
    /// `copper_loss`/`dielectric_loss` are the full electric mesh arrays read
    /// at the loss probes. `copper_surface` replaces the volume copper power
    /// with the finite-copper auxiliary completion when that model is active.
    pub fn power_spectra(
        &self,
        surface_dft: &[C],
        port_dft: &[C],
        copper_loss: &[f64],
        dielectric_loss: &[f64],
        copper_surface: Option<&[f64]>,
    ) -> Result<PowerSpectra> {
        let nf = port_dft.len() / 3;
        if nf == 0 || port_dft.len() != 3 * nf || surface_dft.len() != self.indices.len() * nf {
            return invalid("Power extraction requires complete monitor and port spectra");
        }
        if self
            .loss_indices
            .iter()
            .any(|&i| i >= copper_loss.len() || i >= dielectric_loss.len())
            || copper_surface.is_some_and(|c| c.len() != nf)
        {
            return invalid("Power extraction loss arrays do not match the prepared monitor");
        }
        let copper_samples: Vec<_> = self.loss_indices.iter().map(|&i| copper_loss[i]).collect();
        let dielectric_samples: Vec<_> = self
            .loss_indices
            .iter()
            .map(|&i| dielectric_loss[i])
            .collect();
        self.power_spectra_sampled(
            surface_dft,
            port_dft,
            &copper_samples,
            &dielectric_samples,
            copper_surface,
        )
    }

    /// The same power arithmetic with losses gathered in `loss_indices` order.
    /// Resident setup needs only these samples, never full host loss arrays.
    pub fn power_spectra_sampled(
        &self,
        surface_dft: &[C],
        port_dft: &[C],
        copper_loss_samples: &[f64],
        dielectric_loss_samples: &[f64],
        copper_surface: Option<&[f64]>,
    ) -> Result<PowerSpectra> {
        let nf = port_dft.len() / 3;
        if nf == 0 || port_dft.len() != 3 * nf || surface_dft.len() != self.indices.len() * nf {
            return invalid("Power extraction requires complete monitor and port spectra");
        }
        if copper_loss_samples.len() != self.loss_indices.len()
            || dielectric_loss_samples.len() != self.loss_indices.len()
            || copper_surface.is_some_and(|c| c.len() != nf)
        {
            return invalid("Power extraction loss arrays do not match the prepared monitor");
        }
        let mut column = vec![cx::ZERO; self.indices.len()];
        let mut monitor_radiated = vec![vec![0.; nf]; self.boxes.len()];
        for f in 0..nf {
            for (m, value) in column.iter_mut().enumerate() {
                *value = surface_dft[m * nf + f];
            }
            for (row, b) in monitor_radiated.iter_mut().zip(&self.boxes) {
                row[f] = output::closed_flux(&column, &b.terms).map_err(|e| {
                    SurfaceError::Invalid(format!("Closed flux extraction failed: {e:?}"))
                })?;
            }
        }
        let mut spectra = PowerSpectra {
            radiated: monitor_radiated[0].clone(),
            monitor_radiated,
            accepted: Vec::with_capacity(nf),
            incident: Vec::with_capacity(nf),
            copper: Vec::with_capacity(nf),
            dielectric: Vec::with_capacity(nf),
            prad_over_pinc: Vec::with_capacity(nf),
            pcu_over_pinc: Vec::with_capacity(nf),
            pdiel_over_pinc: Vec::with_capacity(nf),
            power_balance_fraction_incident: Vec::with_capacity(nf),
            surface_bounds_m: self.primary().selection.bounds_m,
        };
        for f in 0..nf {
            let (v, i) = (port_dft[3 * f], port_dft[3 * f + 1]);
            spectra.accepted.push(0.5 * cx::re_mul_conj(v, i));
            spectra
                .incident
                .push(cx::abs2(cx::add(v, cx::scale(i, REFERENCE_OHMS))) / 400.);
        }
        if spectra
            .incident
            .iter()
            .any(|p| !p.is_finite() || *p <= 1e-40)
        {
            return invalid("Physical power extraction has negligible/nonfinite incident spectrum");
        }
        for f in 0..nf {
            let (mut copper, mut dielectric) = (0., 0.);
            for (k, (&copper_rate, &dielectric_rate)) in copper_loss_samples
                .iter()
                .zip(dielectric_loss_samples)
                .enumerate()
            {
                let magnitude = cx::abs2(surface_dft[(self.loss_start + k) * nf + f]);
                copper += copper_rate * magnitude;
                dielectric += dielectric_rate * magnitude;
            }
            spectra.copper.push(0.5 * copper);
            spectra.dielectric.push(0.5 * dielectric);
        }
        if let Some(surface) = copper_surface {
            spectra.copper = surface.to_vec();
        }
        for f in 0..nf {
            let incident = spectra.incident[f];
            let (flux, copper, dielectric) = (
                spectra.radiated[f],
                spectra.copper[f],
                spectra.dielectric[f],
            );
            spectra.prad_over_pinc.push(flux / incident);
            spectra.pcu_over_pinc.push(copper / incident);
            spectra.pdiel_over_pinc.push(dielectric / incident);
            spectra
                .power_balance_fraction_incident
                .push((spectra.accepted[f] - flux - copper - dielectric) / incident);
        }
        Ok(spectra)
    }
}

/// Dielectric loss rate at every loss probe, split by material: row `m` holds
/// material `ids[m]`'s part of the probe's `dielectric_loss` rate, in
/// `RadiationMonitors::loss_indices` order.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialLossRates {
    pub ids: Vec<String>,
    pub rates: Vec<Vec<f64>>,
}

impl MaterialLossRates {
    /// Splits each installed total rate in proportion to the materials'
    /// volume-weighted conductivities at that probe (`sigma[m][k]`). The
    /// total keeps every correction already applied to the mesh; a probe
    /// whose total cannot be attributed to a material is refused.
    pub fn from_conductivities(
        ids: Vec<String>,
        sigma: Vec<Vec<f64>>,
        dielectric_loss_samples: &[f64],
    ) -> Result<Self> {
        let n = dielectric_loss_samples.len();
        if ids.len() != sigma.len()
            || sigma
                .iter()
                .any(|row| row.len() != n || row.iter().any(|v| !v.is_finite() || *v < 0.))
        {
            return invalid("Material dielectric loss split does not match the loss probes");
        }
        let mut rates = sigma;
        for (k, &total) in dielectric_loss_samples.iter().enumerate() {
            let sum: f64 = rates.iter().map(|row| row[k]).sum();
            if sum == 0. && total != 0. {
                return invalid("Dielectric loss at a probe belongs to no declared dielectric material");
            }
            for row in &mut rates {
                row[k] = if sum == 0. { 0. } else { total * (row[k] / sum) };
            }
        }
        Ok(Self { ids, rates })
    }
}

impl RadiationMonitors {
    /// `power_response['dielectric_by_material']`: the dielectric volume-loss
    /// integral of [`Self::power_spectra_sampled`] evaluated per material with
    /// the same probes and spectra. `spectra` must be the unmodified result of
    /// that call. Refused unless the materials sum to its dielectric channel
    /// within [`MATERIAL_SUM_RELATIVE_LIMIT`] at every frequency.
    pub fn dielectric_by_material(
        &self,
        surface_dft: &[C],
        spectra: &PowerSpectra,
        materials: &MaterialLossRates,
    ) -> Result<Value> {
        let nf = spectra.incident.len();
        let n = self.loss_indices.len();
        if nf == 0
            || surface_dft.len() != self.indices.len() * nf
            || spectra.dielectric.len() != nf
            || materials.ids.len() != materials.rates.len()
            || materials.rates.iter().any(|row| row.len() != n)
        {
            return invalid("Material dielectric loss extraction does not match the prepared monitor");
        }
        let mut raw = vec![vec![0.; nf]; materials.ids.len()];
        let mut worst = 0f64;
        for f in 0..nf {
            for k in 0..n {
                let magnitude = cx::abs2(surface_dft[(self.loss_start + k) * nf + f]);
                for (row, rates) in raw.iter_mut().zip(&materials.rates) {
                    row[f] += rates[k] * magnitude;
                }
            }
            let mut sum = 0.;
            for row in &mut raw {
                row[f] *= 0.5;
                sum += row[f];
            }
            let total = spectra.dielectric[f];
            if !sum.is_finite() || !total.is_finite() {
                return invalid("Material dielectric loss is not finite");
            }
            let error = if sum == total { 0. } else { (sum - total).abs() / total.abs() };
            if error.is_nan() || error > MATERIAL_SUM_RELATIVE_LIMIT {
                return invalid(format!(
                    "Material dielectric losses do not sum to the total dielectric loss (relative difference {error:e})"
                ));
            }
            worst = worst.max(error);
        }
        let group = |values: &dyn Fn(usize, usize) -> f64| {
            Value::Object(
                materials
                    .ids
                    .iter()
                    .enumerate()
                    .map(|(m, id)| (id.clone(), json!((0..nf).map(|f| values(m, f)).collect::<Vec<_>>())))
                    .collect(),
            )
        };
        Ok(json!({
            "material_ids": materials.ids,
            "raw_spectral": group(&|m, f| raw[m][f]),
            "normalized_power_w": group(&|m, f| raw[m][f] / spectra.incident[f]),
            "sum_relative_difference_max": worst,
            "sum_relative_limit": MATERIAL_SUM_RELATIVE_LIMIT,
            "definition": "0.5 * sum over loss probes of the material's share of the dielectric loss rate times |E|^2; the share at a probe is the installed rate times the material's volume-weighted conductivity over that of all dielectric materials there",
        }))
    }
}

/// Python `max(a, b)`: the first argument unless the second is larger.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python `min(a, b)`: the first argument unless the second is smaller.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Raw spectral power outputs (W*s^2 for finite-window DFT inputs).
#[derive(Clone, Debug, PartialEq)]
pub struct PowerSpectra {
    /// `radiated_power_spectral`: primary closed-box flux.
    pub radiated: Vec<f64>,
    /// `radiation_monitor_power_spectral`: every box in declared order.
    pub monitor_radiated: Vec<Vec<f64>>,
    pub accepted: Vec<f64>,
    pub incident: Vec<f64>,
    pub copper: Vec<f64>,
    pub dielectric: Vec<f64>,
    pub prad_over_pinc: Vec<f64>,
    pub pcu_over_pinc: Vec<f64>,
    pub pdiel_over_pinc: Vec<f64>,
    pub power_balance_fraction_incident: Vec<f64>,
    pub surface_bounds_m: [[f64; 2]; 3],
}

impl PowerSpectra {
    fn channel(&self, name: &str) -> &[f64] {
        match name {
            "incident" => &self.incident,
            "accepted" => &self.accepted,
            "radiated" => &self.radiated,
            "copper" => &self.copper,
            _ => &self.dielectric,
        }
    }

    /// `metaclaw_core.antenna_power_response.from_arrays` and `validate`:
    /// unit-incident normalization of the raw finite-window spectra.
    pub fn power_response(&self, frequencies: &[f64]) -> Result<Value> {
        const CHANNELS: [&str; 5] = ["incident", "accepted", "radiated", "copper", "dielectric"];
        let n = frequencies.len();
        if self.incident.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return invalid("Invalid incident spectral power");
        }
        let normalized: HashMap<&str, Vec<f64>> = CHANNELS
            .iter()
            .map(|&c| {
                let p = self
                    .channel(c)
                    .iter()
                    .zip(&self.incident)
                    .map(|(v, b)| v / b);
                (c, p.collect())
            })
            .collect();
        let close = |a: f64, b: f64| (a - b).abs() <= (1e-10 * a.abs().max(b.abs())).max(1e-12);
        for (c, measured) in [
            ("radiated", &self.prad_over_pinc),
            ("copper", &self.pcu_over_pinc),
            ("dielectric", &self.pdiel_over_pinc),
        ] {
            let expected = &normalized[c];
            if measured.len() != n
                || measured.len() != expected.len()
                || measured.iter().zip(expected).any(|(a, b)| !close(*a, *b))
            {
                return invalid(format!(
                    "Native power ratio differs from its independent integral: {c}"
                ));
            }
        }
        let complete = |values: &[f64]| values.len() == n && values.iter().all(|v| v.is_finite());
        if CHANNELS
            .iter()
            .any(|c| !complete(self.channel(c)) || !complete(&normalized[c]))
        {
            return invalid("Complete finite power array required");
        }
        if normalized["incident"].iter().any(|v| *v != 1.) {
            return invalid(
                "Positive spectral incident power and exact one-watt normalization required",
            );
        }
        let group = |values: &dyn Fn(&str) -> Value| {
            Value::Object(
                CHANNELS
                    .iter()
                    .map(|&c| (c.to_owned(), values(c)))
                    .collect(),
            )
        };
        Ok(json!({
            "schema": POWER_RESPONSE_SCHEMA,
            "frequencies_hz": frequencies,
            "normalization": "one_watt_incident_at_each_frequency",
            "raw_units": "W*s^2",
            "raw_transform": "finite_dt_weighted_DFT",
            "raw_spectral": group(&|c| json!(self.channel(c))),
            "normalized_power_w": group(&|c| json!(normalized[c])),
            "convergence_qualified": false,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_equality_and_conflicts() {
        assert!(py_eq(&json!([1, 2.0]), &json!([1.0, 2])));
        assert!(py_eq(&json!(true), &json!(1)));
        assert!(!py_eq(&json!(null), &json!([1])));
        let case = json!({"radiation_flux_box_m": [0,1,0,1,0,1],
            "settings": {"radiation_flux_box_m": [0.0,1.0,0.0,1.0,0.0,1.0]}});
        assert_eq!(
            declared(&case).unwrap().single,
            Some([0., 1., 0., 1., 0., 1.])
        );
    }
}
