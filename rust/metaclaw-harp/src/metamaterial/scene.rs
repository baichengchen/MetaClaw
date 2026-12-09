//! Canonical HARP scene of the 5 mm five-face copper cube on a 20 x 20 x 1 mm PCB.
//!
//! Port of `python/metaclaw_solvers/harp/metamaterial/scene.py`. The physical
//! values are the retained `metaclaw.pngf-surface3d-contract/2` written out as
//! explicit constants. Dielectric loss is a declared static conductivity
//! (`lossless` or `conductivity_anchor`), equal to the contract loss tangent at
//! the anchor frequency only. Building the scene is static construction; it is
//! not execution, convergence or accuracy evidence. Admission through the Rust
//! compiler is `crate::scene::ScenePlan::from_request` (the Python route used
//! `validate_scene`); the Python `census` (route-compiler resource estimate)
//! maps to `ScenePlan::resource` and `ScenePlan::catalogue_support`.
use super::{Result, round12};
use crate::physical::EPS0;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

pub const BUILDER: &str = "metaclaw.harp-metamaterial-scene/1";
pub const SOURCE_CONTRACT: &str = "metaclaw.pngf-surface3d-contract/2";
pub const SOURCE_STUDY: &str = "metaclaw.metamaterial-surface-study/4";
pub const SOURCE_FEED_PROFILE: &str = "finite_strip_v1";
pub const SCENE_ID: &str = "metamaterial-antenna";
pub const DEFAULT_NAME: &str = "Compact metamaterial antenna, 5 mm cube, HARP";

pub const SIDE_MM: f64 = 5.;
pub const WALL_MM: f64 = 1.;
pub const TILE_MM: f64 = 0.5;
pub const PCB_MM: [f64; 3] = [20., 20., 1.];
pub const TILES_PER_SIDE: usize = 10;
pub const FACES: [&str; 5] = ["top", "front", "back", "left", "right"];

/// One cube face: normal axis and position, tangential (u, v) axes and origins (mm).
#[derive(Clone, Copy, Debug)]
pub struct FaceDefinition {
    pub face: &'static str,
    pub normal: usize,
    pub position: f64,
    pub u_axis: usize,
    pub v_axis: usize,
    pub u_origin: f64,
    pub v_origin: f64,
}
pub const FACE_DEFINITIONS: [FaceDefinition; 5] = [
    face("top", 2, SIDE_MM, 0, 1, -SIDE_MM / 2., -SIDE_MM / 2.),
    face("front", 1, -SIDE_MM / 2., 0, 2, -SIDE_MM / 2., 0.),
    face("back", 1, SIDE_MM / 2., 0, 2, -SIDE_MM / 2., 0.),
    face("left", 0, -SIDE_MM / 2., 1, 2, -SIDE_MM / 2., 0.),
    face("right", 0, SIDE_MM / 2., 1, 2, -SIDE_MM / 2., 0.),
];
const fn face(
    face: &'static str,
    normal: usize,
    position: f64,
    u_axis: usize,
    v_axis: usize,
    u_origin: f64,
    v_origin: f64,
) -> FaceDefinition {
    FaceDefinition {
        face,
        normal,
        position,
        u_axis,
        v_axis,
        u_origin,
        v_origin,
    }
}
pub const FIXED_SIGNAL_TILE_IDS: [&str; 2] = ["front:4:1", "front:5:1"];
/// Feed-gap tiles whose edges contain the driven source: absent from the scene.
pub const ABSENT_FEED_TILE_IDS: [&str; 4] = ["front:3:0", "front:4:0", "front:5:0", "front:6:0"];
pub const SIGNAL_PAD_MM: [f64; 6] = [-0.5, 0.5, -SIDE_MM / 2., -SIDE_MM / 2., 0.5, 1.];
pub const RETURN_STRIP_MM: [f64; 6] = [-0.5, 0.5, -SIDE_MM / 2., -SIDE_MM / 2., -1., 0.];
pub const GAP_MM: [f64; 6] = [-0.5, 0.5, -SIDE_MM / 2., -SIDE_MM / 2., 0., 0.5];
pub const PORT_LINE_MM: [[f64; 3]; 2] = [[0., -SIDE_MM / 2., 0.5], [0., -SIDE_MM / 2., 0.]];
pub const BOTTOM_GROUND_MM: [f64; 6] = [-10., 10., -10., 10., -1., -1.];
pub const PCB_BOX_MM: [f64; 6] = [-10., 10., -10., 10., -1., 0.];
/// (id, epsilon_r, tan_delta) in the Python dict order (FR4 then PLA).
pub const MATERIALS: [(&str, f64, f64); 2] = [("fr4", 4.3, 0.02), ("pla", 2.65, 0.02)];
pub const TARGETS_HZ: [u64; 3] = [2_450_000_000, 5_500_000_000, 6_500_000_000];
pub const TARGET_MAX_S11_DB: f64 = -10.;
pub const PML_CELLS: usize = 6;
pub const BOUNDARY_PADDING_M: f64 = 0.012;
pub const MESH_LEVELS: [usize; 7] = [0, 1, 2, 3, 4, 5, 6];
pub const CUBE_SLABS_MM: [[f64; 2]; 3] = [[-3., 3.], [-3., 3.], [-1., 5.]];
/// Coarser level whose every node is a node of the key level (index = level).
pub const MESH_PARENT: [Option<usize>; 7] =
    [None, Some(0), Some(1), Some(2), Some(3), Some(2), Some(5)];
/// Levels with static census/admission only: no native session is constructed for them.
pub const STATIC_ONLY_MESH_LEVELS: [usize; 1] = [4];
/// (subdivisions inside the physical box, of the first exterior interval) for levels 0-4.
pub const MESH_SUBDIVISIONS: [(usize, usize); 5] = [(1, 1), (2, 1), (2, 2), (4, 4), (8, 8)];
pub const MESH_REVISION: &str = "metaclaw.harp-metamaterial-mesh-levels/3";
pub const UNIFORM_MESH_REVISION: &str = "metaclaw.harp-metamaterial-mesh-levels/2";
pub const PRIOR_MESH_REVISION: &str = "metaclaw.harp-metamaterial-mesh-levels/1: levels 0, 1, 2 only; the stage-1 and presearch-sensitivity evidence of 2026-10-02 was produced with it. metaclaw.harp-metamaterial-mesh-levels/2: added levels 3 and 4; the refined-sensitivity evidence of 2026-10-02 was produced with it. Levels 0-4 are bitwise unchanged in revision 3, which adds the recipe levels 5 (C4) and 6 (E6)";
pub const MAX_EXTERIOR_EXTRA_CELLS: usize = 8;
pub const EXTERIOR_EXTRA_CELL_MM: f64 = 2.;
const EXTERIOR_WIDTHS_MM: [f64; 13] = [1.5, 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2.];
const PHYSICAL_BOX_MM: [f64; 6] = [-10., 10., -10., 10., -1., SIDE_MM];
pub const LOSS_KINDS: [&str; 2] = ["lossless", "conductivity_anchor"];
pub const SOURCE_PHYSICS: &str = "Ideal PEC copper; dielectric loss is a static conductivity equal to the contract loss tangent 0.02 at the declared anchor frequency only (or omitted when lossless); eps_r and tan_delta are assumed contract values and no material data was added.";
pub const MESH_CORRESPONDENCE: [&str; 7] = [
    "level 0 equals the contract axes exactly",
    "level 1 halves intervals inside the physical box only and is not a contract mesh; the air cell touching the top copper plane stays 1.5 mm",
    "level 2 halves intervals inside the physical box and the first exterior interval beyond every face of the box (0.75 mm air cell above the top copper plane); not a contract mesh",
    "level 3 divides every level-0 interval of the level-2 refinement zone (physical box and first exterior interval beyond each face) into four (0.125 mm on the cube, 0.375 mm on the PCB periphery and adjacent air); nested in level 2; not a contract mesh",
    "level 4 divides every level-0 interval of the level-2 refinement zone into eight (0.0625 mm on the cube); nested in level 3; static census and admission only, no native session; not a contract mesh",
    "level 5 is the tensor-grid recipe C4: cube slabs (x, y in [-3, 3] mm, z in [-1, 5] mm) at 0.125 mm and the top-face air interval in four; PCB periphery, other adjacent air and exterior as level 2; contains level 2 and is contained in level 3; not a contract mesh",
    "level 6 is the tensor-grid recipe E6: cube slabs with tile fractions 0, 1/8, 1/4, 1/2, 3/4, 7/8, 1 on all faces and the top-face air interval in eight (0.1875 mm, against 0.375 mm in C4); elsewhere as level 2; contains level 5 (C4); not a contract mesh",
];

/// Tensor-grid recipe of a mesh revision-3 level (5 = C4, 6 = E6).
#[derive(Clone, Copy, Debug)]
pub struct MeshRecipe {
    pub id: &'static str,
    pub cube_fractions: &'static [f64],
    pub top_air_fractions: &'static [f64],
    pub text: &'static str,
}
const C4: MeshRecipe = MeshRecipe {
    id: "C4",
    cube_fractions: &[0.25, 0.5, 0.75],
    top_air_fractions: &[0.25, 0.5, 0.75],
    text: "cube slabs at 0.125 mm (every 0.5 mm interval in four); top-face air interval in four; elsewhere level 2",
};
const E6: MeshRecipe = MeshRecipe {
    id: "E6",
    cube_fractions: &[0.125, 0.25, 0.5, 0.75, 0.875],
    top_air_fractions: &[0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
    text: "cube slabs with tile fractions 0, 1/8, 1/4, 1/2, 3/4, 7/8, 1 (0.0625, 0.0625, 0.125, 0.125, 0.0625, 0.0625 mm per 0.5 mm interval) on all faces; top-face air interval in eight (0.1875 mm); elsewhere level 2",
};
/// Recipe of a level, or None for the uniform levels 0-4.
pub fn recipe(mesh_level: usize) -> Option<MeshRecipe> {
    match mesh_level {
        5 => Some(C4),
        6 => Some(E6),
        _ => None,
    }
}

/// All 121 sweep samples, 1-7 GHz in 50 MHz steps.
pub fn frequencies_hz() -> Vec<u64> {
    (0..121).map(|i| 1_000_000_000 + 50_000_000 * i).collect()
}

fn check_level(mesh_level: usize) -> Result<()> {
    if !MESH_LEVELS.contains(&mesh_level) {
        return Err(format!(
            "mesh_level must be one of {MESH_LEVELS:?}; no other refinement is defined"
        ));
    }
    Ok(())
}

pub fn level_mesh_revision(mesh_level: usize) -> &'static str {
    if recipe(mesh_level).is_some() {
        MESH_REVISION
    } else {
        UNIFORM_MESH_REVISION
    }
}

/// Millimetres to metres rounded to exactly 1 pm, as the retained contract.
pub fn m(mm: f64) -> f64 {
    round12(mm / 1000.)
}

fn xy_core_mm() -> Vec<f64> {
    let mut values: Vec<f64> = vec![-10., -8.5, -7., -5.5, -4.];
    values.extend((-7..8).map(|i| f64::from(i) / 2.));
    values.extend([4., 5.5, 7., 8.5, 10.]);
    values.sort_by(f64::total_cmp);
    values.dedup();
    values
}
fn z_core_mm() -> Vec<f64> {
    let mut values: Vec<f64> = vec![-5., -4., -3., -2., -1.];
    values.extend((-1..11).map(|i| f64::from(i) / 2.));
    values
}

/// Contract exterior widths plus `k` extra 2 mm air cells before the CPML.
pub fn exterior_widths_mm(exterior_extra_cells: usize) -> Result<Vec<f64>> {
    if exterior_extra_cells > MAX_EXTERIOR_EXTRA_CELLS {
        return Err(format!(
            "exterior_extra_cells must be an integer in 0..{MAX_EXTERIOR_EXTRA_CELLS}"
        ));
    }
    let mut widths = EXTERIOR_WIDTHS_MM.to_vec();
    widths.extend(std::iter::repeat_n(
        EXTERIOR_EXTRA_CELL_MM,
        exterior_extra_cells,
    ));
    Ok(widths)
}

fn axis_mm(core: &[f64], exterior_extra_cells: usize) -> Result<Vec<f64>> {
    let widths = exterior_widths_mm(exterior_extra_cells)?;
    let mut left = vec![core[0]];
    for &w in &widths {
        left.push(left[left.len() - 1] - w);
    }
    let mut right = vec![core[core.len() - 1]];
    for &w in &widths {
        right.push(right[right.len() - 1] + w);
    }
    let mut out: Vec<f64> = left[1..].iter().rev().copied().collect();
    out.extend_from_slice(core);
    out.extend_from_slice(&right[1..]);
    Ok(out)
}

pub fn contract_axes_mm(exterior_extra_cells: usize) -> Result<[Vec<f64>; 3]> {
    let xy = axis_mm(&xy_core_mm(), exterior_extra_cells)?;
    Ok([xy.clone(), xy, axis_mm(&z_core_mm(), exterior_extra_cells)?])
}

/// Air between the physical box and the CPML on every side (planning arithmetic).
pub fn exterior_air_mm(exterior_extra_cells: usize) -> Result<f64> {
    let widths = exterior_widths_mm(exterior_extra_cells)?;
    Ok(widths[..widths.len() - PML_CELLS].iter().sum())
}

/// Level 0: exact contract mesh; 1-4: uniform subdivisions of the refinement
/// zone; 5 and 6: tensor-grid recipes. Coordinates rounded to 1 pm.
pub fn mesh_axes_m(mesh_level: usize, exterior_extra_cells: usize) -> Result<[Vec<f64>; 3]> {
    check_level(mesh_level)?;
    let contract = contract_axes_mm(exterior_extra_cells)?;
    let mut axes: [Vec<f64>; 3] = Default::default();
    for (q, nodes) in contract.iter().enumerate() {
        let (lo, hi) = (PHYSICAL_BOX_MM[2 * q], PHYSICAL_BOX_MM[2 * q + 1]);
        let mut out = vec![nodes[0]];
        for pair in nodes.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let inside = a >= lo - 1e-9 && b <= hi + 1e-9;
            let adjacent = (b - lo).abs() <= 1e-9 || (a - hi).abs() <= 1e-9;
            if let Some(recipe) = recipe(mesh_level) {
                let slab = CUBE_SLABS_MM[q];
                if a >= slab[0] - 1e-9 && b <= slab[1] + 1e-9 {
                    out.extend(recipe.cube_fractions.iter().map(|f| a + (b - a) * f));
                } else if q == 2 && adjacent && a >= hi - 1e-9 {
                    out.extend(recipe.top_air_fractions.iter().map(|f| a + (b - a) * f));
                } else if inside || adjacent {
                    out.push((a + b) / 2.);
                }
            } else {
                let (inside_parts, adjacent_parts) = MESH_SUBDIVISIONS[mesh_level];
                let parts = if inside {
                    inside_parts
                } else if adjacent {
                    adjacent_parts
                } else {
                    1
                };
                if parts == 2 {
                    out.push((a + b) / 2.);
                } else {
                    out.extend((1..parts).map(|k| a + (b - a) * k as f64 / parts as f64));
                }
            }
            out.push(b);
        }
        axes[q] = out.into_iter().map(m).collect();
    }
    Ok(axes)
}

/// Recipe record of a level, or None for the uniform levels 0-4.
pub fn mesh_recipe(mesh_level: usize) -> Option<Value> {
    let recipe = recipe(mesh_level)?;
    let closed = |inner: &[f64]| {
        let mut v = vec![0.];
        v.extend_from_slice(inner);
        v.push(1.);
        v
    };
    Some(
        json!({"id":recipe.id,"text":recipe.text,"cube_slabs_mm":CUBE_SLABS_MM,
        "cube_fractions":closed(recipe.cube_fractions),"top_air_fractions":closed(recipe.top_air_fractions),
        "elsewhere":"level 2 (PCB periphery 0.75 mm, other adjacent air 0.75 mm, exterior 2 mm, six-cell CPML)",
        "depends_on":["mesh_level","exterior_extra_cells"],
        "independent_of":["copper mask","loss model","source","observer"]}),
    )
}

fn spacings(axis: &[f64]) -> impl Iterator<Item = f64> + '_ {
    axis.windows(2).map(|p| p[1] - p[0])
}
fn distinct_spacings(axis: &[f64]) -> Vec<f64> {
    let mut values: Vec<f64> = spacings(axis).map(round12).collect();
    values.sort_by(f64::total_cmp);
    values.dedup();
    values
}
fn py_min(values: impl Iterator<Item = f64>) -> f64 {
    values
        .reduce(|a, b| if b < a { b } else { a })
        .unwrap_or(f64::NAN)
}
fn py_max(values: impl Iterator<Item = f64>) -> f64 {
    values
        .reduce(|a, b| if b > a { b } else { a })
        .unwrap_or(f64::NAN)
}

/// Planning arithmetic for one mesh variant: exact cell counts, spacings, time
/// step and steps. Bytes are the route compiler's estimate rule, not measurements.
pub fn mesh_census(
    mesh_level: usize,
    exterior_extra_cells: usize,
    duration_ns: f64,
    dt_scale: f64,
) -> Result<Value> {
    let axes = mesh_axes_m(mesh_level, exterior_extra_cells)?;
    let cells: Vec<u64> = axes.iter().map(|a| (a.len() - 1) as u64).collect();
    let minimum: Vec<f64> = axes.iter().map(|a| py_min(spacings(a))).collect();
    let inverse: f64 = minimum.iter().map(|m| 1. / (m * m)).sum();
    let dt = 0.8 * dt_scale / (299792458. * inverse.sqrt());
    let steps = (duration_ns * 1e-9 / dt).ceil() as u64;
    let total = cells[0] * cells[1] * cells[2];
    let ratio = py_max(axes.iter().map(|a| {
        let widths: Vec<f64> = spacings(a).collect();
        py_max(widths.windows(2).map(|w| {
            let (up, down) = (w[1] / w[0], w[0] / w[1]);
            if down > up { down } else { up }
        }))
    }));
    let estimate = total * 600 + 256 * (1 << 20);
    let mut out = json!({"mesh_level":mesh_level,"exterior_extra_cells":exterior_extra_cells,
        "mesh_revision":level_mesh_revision(mesh_level),"static_only":STATIC_ONLY_MESH_LEVELS.contains(&mesh_level),
        "cells":cells,"grid_cells":total,"minimum_spacing_m":py_min(minimum.iter().copied()),
        "distinct_spacings_m":axes.iter().map(|a| distinct_spacings(a)).collect::<Vec<_>>(),
        "maximum_adjacent_spacing_ratio":ratio,"dt_seconds":dt,"duration_ns":duration_ns,"dt_scale":dt_scale,
        "required_time_steps_per_forward":steps,"cell_steps":total*steps,
        "estimated_bytes":{"float32":estimate,"float64":2*estimate,
            "rule":"route compiler estimate: 600 bytes per cell + 256 MiB; FP64 doubled; observer adds under 1 MiB",
            "estimates_are_measurements":false},
        "exterior_air_mm":exterior_air_mm(exterior_extra_cells)?,"cpml_cells":PML_CELLS,
        "cpml_thickness_mm":PML_CELLS as f64*EXTERIOR_EXTRA_CELL_MM,
        "outer_extent_m":axes.iter().map(|a| [a[0], a[a.len()-1]]).collect::<Vec<_>>()});
    if recipe(mesh_level).is_some() {
        out["recipe"] = mesh_recipe(mesh_level).unwrap_or(Value::Null);
        out["nested_parent"] = json!(MESH_PARENT[mesh_level]);
        out["subdivisions"] = Value::Null;
    } else {
        let (inside, first) = MESH_SUBDIVISIONS[mesh_level];
        out["subdivisions"] = json!({"inside_physical_box":inside,"first_exterior_interval":first});
    }
    Ok(out)
}

/// Canonical mesh configuration for service-facing callers, which must not keep
/// their own list of levels (port of `campaign_adapter.mesh_configuration`).
pub fn mesh_configuration() -> Result<Value> {
    let mut revisions = Map::new();
    let mut correspondence = Map::new();
    let mut census = Map::new();
    let mut parents = Map::new();
    for level in MESH_LEVELS {
        revisions.insert(level.to_string(), json!(level_mesh_revision(level)));
        correspondence.insert(level.to_string(), json!(MESH_CORRESPONDENCE[level]));
        census.insert(level.to_string(), mesh_census(level, 0, 20., 1.)?);
        if let Some(parent) = MESH_PARENT[level] {
            parents.insert(level.to_string(), json!(parent));
        }
    }
    let mut recipes = Map::new();
    for level in MESH_LEVELS {
        if let Some(recipe) = mesh_recipe(level) {
            recipes.insert(level.to_string(), recipe);
        }
    }
    let native: Vec<usize> = MESH_LEVELS
        .into_iter()
        .filter(|l| !STATIC_ONLY_MESH_LEVELS.contains(l))
        .collect();
    Ok(
        json!({"mesh_revision":MESH_REVISION,"level_mesh_revision":revisions,"mesh_levels":MESH_LEVELS,
        "static_only_mesh_levels":STATIC_ONLY_MESH_LEVELS,"native_mesh_levels":native,
        "max_exterior_extra_cells":MAX_EXTERIOR_EXTRA_CELLS,"correspondence":correspondence,"recipes":recipes,
        "nested_parent":parents,
        "native_meaning":"a native mesh level is one the implementation can dispatch; it is not a scientific admission of that mesh",
        "census":census}),
    )
}

pub fn pla_wall_boxes_mm() -> [[f64; 6]; 6] {
    let h = SIDE_MM / 2.;
    let (a, b) = (-h + WALL_MM, h - WALL_MM);
    [
        [-h, a, -h, h, 0., SIDE_MM],
        [b, h, -h, h, 0., SIDE_MM],
        [a, b, -h, a, 0., SIDE_MM],
        [a, b, b, h, 0., SIDE_MM],
        [a, b, a, b, 0., WALL_MM],
        [a, b, a, b, SIDE_MM - WALL_MM, SIDE_MM],
    ]
}

pub fn tile_bounds_mm(face: &str, u: usize, v: usize) -> Result<[f64; 6]> {
    let row = FACE_DEFINITIONS
        .iter()
        .find(|r| r.face == face)
        .ok_or_else(|| format!("unknown face {face}"))?;
    let mut bounds = [0.; 6];
    bounds[2 * row.normal] = row.position;
    bounds[2 * row.normal + 1] = row.position;
    bounds[2 * row.u_axis] = row.u_origin + TILE_MM * u as f64;
    bounds[2 * row.u_axis + 1] = row.u_origin + TILE_MM * (u + 1) as f64;
    bounds[2 * row.v_axis] = row.v_origin + TILE_MM * v as f64;
    bounds[2 * row.v_axis + 1] = row.v_origin + TILE_MM * (v + 1) as f64;
    Ok(bounds)
}

/// Surface tile present in the scene with its role and bounds (metres).
#[derive(Clone, Debug, PartialEq)]
pub struct Tile {
    pub id: String,
    pub face: &'static str,
    pub u: usize,
    pub v: usize,
    pub fixed: bool,
    pub bounds_m: [f64; 6],
}
impl Tile {
    pub fn role(&self) -> &'static str {
        if self.fixed { "fixed" } else { "design" }
    }
}

/// Every surface tile present in the scene (absent feed tiles omitted).
pub fn tiles() -> Vec<Tile> {
    let mut rows = Vec::new();
    for def in &FACE_DEFINITIONS {
        for v in 0..TILES_PER_SIDE {
            for u in 0..TILES_PER_SIDE {
                let id = format!("{}:{u}:{v}", def.face);
                if ABSENT_FEED_TILE_IDS.contains(&id.as_str()) {
                    continue;
                }
                let bounds = tile_bounds_mm(def.face, u, v).expect("canonical face");
                rows.push(Tile {
                    fixed: FIXED_SIGNAL_TILE_IDS.contains(&id.as_str()),
                    id,
                    face: def.face,
                    u,
                    v,
                    bounds_m: bounds.map(m),
                });
            }
        }
    }
    rows
}

pub fn design_tile_ids() -> Vec<String> {
    tiles()
        .into_iter()
        .filter(|t| !t.fixed)
        .map(|t| t.id)
        .collect()
}

/// Tile with x -> -x; None when the mirror image is an absent feed tile.
pub fn mirror_x_tile_id(id: &str) -> Result<Option<String>> {
    let parts: Vec<&str> = id.split(':').collect();
    let [face, u, v] = parts[..] else {
        return Err(format!("tile id must be face:u:v, got {id}"));
    };
    let parse = |s: &str| {
        s.parse::<i64>()
            .map_err(|_| format!("tile index must be an integer: {id}"))
    };
    let (u, v) = (parse(u)?, parse(v)?);
    let target = if ["top", "front", "back"].contains(&face) {
        format!("{face}:{}:{v}", TILES_PER_SIDE as i64 - 1 - u)
    } else {
        format!("{}:{u}:{v}", if face == "left" { "right" } else { "left" })
    };
    Ok((!ABSENT_FEED_TILE_IDS.contains(&target.as_str())).then_some(target))
}

/// Static conductivity equal to the loss-tangent loss at one frequency only.
pub fn conductivity_s_per_m(epsilon_r: f64, tan_delta: f64, anchor_hz: f64) -> f64 {
    2. * core::f64::consts::PI * anchor_hz * EPS0 * epsilon_r * tan_delta
}

/// Expanded loss record of `{"kind":"lossless"}` or
/// `{"kind":"conductivity_anchor","anchor_hz":f}`; anything else is refused.
pub fn loss_model(value: &Value) -> Result<Value> {
    let refuse = || {
        "loss_model must be {'kind': 'lossless'} or {'kind': 'conductivity_anchor', 'anchor_hz': f}; the contract loss tangent has no exact nondispersive time-domain equivalent".to_owned()
    };
    let object = value.as_object().ok_or_else(refuse)?;
    let kind = object
        .get("kind")
        .and_then(Value::as_str)
        .filter(|k| LOSS_KINDS.contains(k))
        .ok_or_else(refuse)?;
    let mut sigma = Map::new();
    if kind == "lossless" {
        if object.len() != 1 {
            return Err("lossless loss_model takes no other keys".into());
        }
        for (name, _, _) in MATERIALS {
            sigma.insert(name.into(), json!(0.));
        }
        return Ok(
            json!({"kind":"lossless","anchor_hz":null,"conductivity_s_per_m":sigma,
            "correspondence":"contract tan_delta 0.02 for FR4 and PLA is not represented; dielectric loss omitted"}),
        );
    }
    if object.len() != 2 || !object.contains_key("anchor_hz") {
        return Err("conductivity_anchor loss_model requires exactly anchor_hz".into());
    }
    let first = 1e9;
    let last = 7e9;
    let f = object["anchor_hz"]
        .as_f64()
        .filter(|f| f.is_finite() && first <= *f && *f <= last)
        .ok_or("anchor_hz must be a finite frequency inside the 1-7 GHz sweep")?;
    for (name, eps, tan) in MATERIALS {
        sigma.insert(name.into(), json!(conductivity_s_per_m(eps, tan, f)));
    }
    Ok(
        json!({"kind":"conductivity_anchor","anchor_hz":f,"conductivity_s_per_m":sigma,
        "correspondence":"sigma = 2 pi f eps0 eps_r tan_delta at the anchor only; the contract loss grows linearly with frequency and this static sigma does not"}),
    )
}

fn metres(bounds: [f64; 6]) -> Vec<f64> {
    bounds.into_iter().map(m).collect()
}

/// Return the `metaclaw.antenna-scene/1` scene of the canonical builder.
/// `name` None uses the builder's default name.
pub fn build_scene(
    loss: &Value,
    initial_tile_ids: &[String],
    mesh_level: usize,
    exterior_extra_cells: usize,
    revision: u64,
    name: Option<&str>,
) -> Result<Value> {
    let loss = loss_model(loss)?;
    let name = name.unwrap_or(DEFAULT_NAME);
    if revision > i64::MAX as u64 || name.is_empty() || name.chars().count() > 200 {
        return Err("revision must be a nonnegative integer and name bounded text".into());
    }
    let design: BTreeSet<String> = design_tile_ids().into_iter().collect();
    let unknown: Vec<&str> = initial_tile_ids
        .iter()
        .filter(|t| !design.contains(*t))
        .map(String::as_str)
        .collect();
    let distinct: BTreeSet<&String> = initial_tile_ids.iter().collect();
    if !unknown.is_empty() || distinct.len() != initial_tile_ids.len() {
        return Err(format!(
            "initial_tile_ids must be distinct design tiles; fixed, absent or unknown: {}",
            unknown.join(", ")
        ));
    }
    let axes = mesh_axes_m(mesh_level, exterior_extra_cells)?;
    let materials: Vec<Value> = MATERIALS
        .iter()
        .map(|(id, eps, _)| {
            json!({"id":id,"epsilon_r":eps,"mu_r":1,
                "loss":{"kind":"conductivity","sigma_s_m":loss["conductivity_s_per_m"][*id]}})
        })
        .collect();
    let mut boxes = vec![PCB_BOX_MM];
    boxes.extend(pla_wall_boxes_mm());
    let dielectrics: Vec<Value> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            json!({"id":format!("dielectric-{i}"),"material_id":if i == 0 {"fr4"} else {"pla"},"bounds_m":metres(*b)})
        })
        .collect();
    let mut conductors: Vec<Value> = tiles()
        .iter()
        .map(|t| json!({"id":t.id,"kind":"sheet","role":t.role(),"bounds_m":t.bounds_m}))
        .collect();
    conductors.push(json!({"id":"bottom-ground","kind":"sheet","role":"fixed","bounds_m":metres(BOTTOM_GROUND_MM)}));
    conductors.push(json!({"id":"return-strip","kind":"sheet","role":"fixed","bounds_m":metres(RETURN_STRIP_MM)}));
    let mut correspondence = MESH_CORRESPONDENCE[mesh_level].to_owned();
    if exterior_extra_cells > 0 {
        correspondence.push_str(&format!(
            "; {exterior_extra_cells} extra 2 mm exterior air cells per side before the unchanged 6-cell CPML"
        ));
    }
    let mut provenance = json!({
        "preset":"metamaterial-antenna","builder":BUILDER,"solver_route":"harp_v1",
        "source_contract":SOURCE_CONTRACT,"source_study":SOURCE_STUDY,"source_feed_profile":SOURCE_FEED_PROFILE,
        "support":{"kind":"hollow","wall_thickness_mm":WALL_MM},"side_mm":SIDE_MM,"pcb_mm":PCB_MM,
        "coordinate_precision_m":1e-12,"mesh_level":mesh_level,"exterior_extra_cells":exterior_extra_cells,
        "mesh_revision":level_mesh_revision(mesh_level),"mesh_static_only":STATIC_ONLY_MESH_LEVELS.contains(&mesh_level),
        "exterior_air_mm":exterior_air_mm(exterior_extra_cells)?,"cpml_thickness_mm":PML_CELLS as f64*EXTERIOR_EXTRA_CELL_MM,
        "mesh_correspondence":correspondence,"loss_model":loss,"source_physics":SOURCE_PHYSICS,
        "assumptions":["Ideal PEC sheets; physical copper thickness and connector omitted.",
            "PLA and FR4 permittivity are assumed contract values.",
            "Dielectric loss follows the declared loss_model, not the contract constant loss tangent.",
            "A finite lumped aperture replaces the retained distributed Yee source only through this declared common scene."],
        "absent_feed_tile_ids":ABSENT_FEED_TILE_IDS,"fixed_signal_tile_ids":FIXED_SIGNAL_TILE_IDS});
    if let Some(recipe) = mesh_recipe(mesh_level) {
        provenance["mesh_recipe"] = recipe;
    }
    let frequencies = frequencies_hz();
    let targets: Vec<Value> = TARGETS_HZ
        .iter()
        .enumerate()
        .map(|(i, f)| {
            json!({"id":format!("target-{}", i+1),"start_hz":f,"stop_hz":f,"max_s11_db":TARGET_MAX_S11_DB,"weight":1})
        })
        .collect();
    let [x, y, z] = axes;
    Ok(json!({
        "schema":"metaclaw.antenna-scene/1","id":SCENE_ID,"revision":revision,"name":name,"units":"m",
        "provenance":provenance,"materials":materials,"dielectrics":dielectrics,"conductors":conductors,
        "initial_conductor_ids":initial_tile_ids,
        "ports":[{"id":"P1","type":"lumped","reference_ohm":50,
            "positive_conductor_ids":FIXED_SIGNAL_TILE_IDS,"negative_conductor_ids":["return-strip"],
            "sheet_bounds_m":metres(GAP_MM),
            "integration_line_m":PORT_LINE_MM.iter().map(|p| p.map(m)).collect::<Vec<_>>(),"deembed_m":0}],
        "frequencies_hz":frequencies,"targets":targets,
        "mesh":{"axes_m":{"x":x,"y":y,"z":z},"pml_cells":PML_CELLS},
        "boundary":{"type":"open","padding_m":BOUNDARY_PADDING_M}}))
}

/// Explicit candidate record; validation against a scene happens in the lowerer.
pub fn candidate(id: &str, tile_ids: &[String]) -> Value {
    let sorted: BTreeSet<&String> = tile_ids.iter().collect();
    json!({"id":id,"conductor_ids":sorted.into_iter().collect::<Vec<_>>()})
}
