//! Frozen regional field-observer protocol for the 5 mm cube (HARP-011).
//!
//! Port of `observer.py`: 68 fixed air probes, all six components, the three
//! sampled target frequencies. Side probes lie on the planes x or y = +/-3.75 mm
//! (1.25 mm from the copper faces); the four top probes lie on z = 7.5 mm. Each
//! side face is split into 2 x 2 quadrants of four probes; the top face is one
//! coarse region (17 regions). Evidence class: sparse fixed stand-off air
//! probes, not surface current or volumetric field. Source floors are versioned
//! policy inputs and are never widened by code.
//!
//! The Python `static_admission` compiled the observation plan through the
//! Python route. The Rust equivalent is [`static_admission`], which admits the
//! request through `ScenePlan` and prepares (allocates, never propagates) the
//! first forward, where the shared compiler builds every observer stencil.
use super::{Result, scene as S};
use crate::scene::ScenePlan;
use serde_json::{Map, Value, json};

pub const PROTOCOL_VERSION: &str = "metaclaw.harp-metamaterial-regional-observer/1";
pub const EVIDENCE_SCHEMA: &str = "metaclaw.harp-field-evidence/1";
pub const OBSERVER_SCHEMA: &str = "metaclaw.harp-field-observer/1";
pub const NORMALIZATION: &str = "field_peak_per_available_power_1w";
pub const AVAILABLE_POWER_W: f64 = 1.;
pub const MAX_ACCUMULATOR_BYTES: u64 = 32768;
pub const COMPONENTS: [&str; 6] = ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"];
pub const FREQUENCIES_HZ: [u64; 3] = S::TARGETS_HZ;
pub const SIDE_FACES: [&str; 4] = ["front", "back", "left", "right"];
pub const SIDE_PLANE_MM: f64 = 3.75;
pub const REJECTED_SIDE_PLANE_MM: f64 = 3.25;
pub const SIDE_TANGENT_MM: [f64; 4] = [-1.75, -0.75, 0.75, 1.75];
pub const SIDE_HEIGHT_MM: [f64; 4] = [0.75, 1.75, 3.25, 4.25];
pub const TOP_PLANE_MM: f64 = 7.5;
pub const TOP_XY_MM: [f64; 2] = [-1.25, 1.25];
pub const SIDE_STANDOFF_MM: f64 = SIDE_PLANE_MM - S::SIDE_MM / 2.;
pub const TOP_STANDOFF_MM: f64 = TOP_PLANE_MM - S::SIDE_MM;
pub const STANDOFF_STATEMENT: &str = "side probes stand 1.25 mm off the copper faces on the planes +/-3.75 mm; top probes stand 2.5 mm above the top copper plane on z = 7.5 mm and form one coarse region; top levels are never ranked against side levels";
pub const EVIDENCE_CLASS: &str = "sparse fixed stand-off air probes, native direct observer; not surface current, not volumetric field";

/// (normal axis, plane sign, tangential axis) of a side face.
fn side(face: &str) -> Option<(usize, f64, usize)> {
    match face {
        "front" => Some((1, -1., 0)),
        "back" => Some((1, 1., 0)),
        "left" => Some((0, -1., 1)),
        "right" => Some((0, 1., 1)),
        _ => None,
    }
}
const AXIS: [&str; 3] = ["x", "y", "z"];

/// Root's conservative pre-outcome engineering policy (2026-10-02).
pub fn floors_policy() -> Value {
    json!({"version":"metaclaw.harp-metamaterial-source-floors/1",
        "source_floor_abs_v_s":1e-15,"source_floor_relative":0.05,
        "origin":"root's conservative pre-outcome engineering policy (2026-10-02); recorded, not derived from any outcome",
        "rule":"a frequency whose recorded source transform is below either floor is source-invalid: no normalized phasor, no field evidence at that frequency, no automatic widening"})
}
/// Placeholders of the static admission receipt: admission only, never a native policy.
pub fn admission_placeholder_floors() -> Value {
    json!({"source_floor_abs_v_s":1e-20,"source_floor_relative":1e-6})
}

/// One probe: id and position (metres).
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub id: String,
    pub position_m: [f64; 3],
}

/// The 68 probe records in the receipt's exact order (front, back, left, right, top).
pub fn points() -> Vec<Point> {
    let mut rows = Vec::new();
    for face in SIDE_FACES {
        let (normal, sign, tangent_axis) = side(face).expect("side face");
        for (u, &tangent) in SIDE_TANGENT_MM.iter().enumerate() {
            for (v, &z) in SIDE_HEIGHT_MM.iter().enumerate() {
                let mut point = [0., 0., z];
                point[normal] = sign * SIDE_PLANE_MM;
                point[tangent_axis] = tangent;
                rows.push(Point {
                    id: format!("{face}:{u}:{v}"),
                    position_m: point.map(S::m),
                });
            }
        }
    }
    for (u, &x) in TOP_XY_MM.iter().enumerate() {
        for (v, &y) in TOP_XY_MM.iter().enumerate() {
            rows.push(Point {
                id: format!("top:{u}:{v}"),
                position_m: [S::m(x), S::m(y), S::m(TOP_PLANE_MM)],
            });
        }
    }
    rows
}

pub fn region_ids() -> Vec<String> {
    let mut ids = Vec::new();
    for face in SIDE_FACES {
        for a in 0..2 {
            for b in 0..2 {
                ids.push(format!("{face}_q{a}{b}"));
            }
        }
    }
    ids.push("top".into());
    ids
}

fn split3(id: &str) -> Result<(&str, i64, i64)> {
    let parts: Vec<&str> = id.split(':').collect();
    let [face, u, v] = parts[..] else {
        return Err(format!("id must be face:u:v, got {id}"));
    };
    let parse = |s: &str| {
        s.parse::<i64>()
            .map_err(|_| format!("index must be an integer: {id}"))
    };
    Ok((face, parse(u)?, parse(v)?))
}

pub fn region_of_point(point_id: &str) -> Result<String> {
    let (face, u, v) = split3(point_id)?;
    if face == "top" {
        return Ok("top".into());
    }
    Ok(format!("{face}_q{}{}", u8::from(u >= 2), u8::from(v >= 2)))
}

/// Region whose probes face the tile: side tiles by tangential and height half, top tiles -> top.
pub fn region_of_tile(tile_id: &str) -> Result<String> {
    let (face, u, v) = split3(tile_id)?;
    if face == "top" {
        return Ok("top".into());
    }
    if !SIDE_FACES.contains(&face) {
        return Err(format!("unknown tile face: {tile_id}"));
    }
    let half = (S::TILES_PER_SIDE / 2) as i64;
    Ok(format!(
        "{face}_q{}{}",
        u8::from(u >= half),
        u8::from(v >= half)
    ))
}

pub fn regions_for_tiles<T: AsRef<str>>(tile_ids: &[T]) -> Result<Vec<String>> {
    let mut out = std::collections::BTreeSet::new();
    for t in tile_ids {
        out.insert(region_of_tile(t.as_ref())?);
    }
    Ok(out.into_iter().collect())
}

/// Region definition: probes, facing design tiles, stand-off and component names.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub region_id: String,
    pub face: String,
    pub coarse: bool,
    pub standoff_mm: f64,
    pub point_ids: Vec<String>,
    pub tile_ids: Vec<String>,
    pub normal_component: String,
    pub tangential_e: Vec<String>,
    pub tangential_h: Vec<String>,
}
impl Region {
    pub fn to_json(&self) -> Value {
        json!({"region_id":self.region_id,"point_ids":self.point_ids,"tile_ids":self.tile_ids,"face":self.face,
            "coarse":self.coarse,"standoff_mm":self.standoff_mm,"normal_component":self.normal_component,
            "tangential_e":self.tangential_e,"tangential_h":self.tangential_h})
    }
}

/// The 17 regions in protocol order.
pub fn regions() -> Vec<Region> {
    let mut rows: Vec<Region> = region_ids()
        .into_iter()
        .map(|id| {
            let face = id.split('_').next().unwrap_or_default().to_owned();
            let normal = if face == "top" {
                2
            } else {
                side(&face).expect("side face").0
            };
            let tangential: Vec<usize> = (0..3).filter(|&a| a != normal).collect();
            Region {
                coarse: face == "top",
                standoff_mm: if face == "top" {
                    TOP_STANDOFF_MM
                } else {
                    SIDE_STANDOFF_MM
                },
                normal_component: format!("E{}", AXIS[normal]),
                tangential_e: tangential
                    .iter()
                    .map(|a| format!("E{}", AXIS[*a]))
                    .collect(),
                tangential_h: tangential
                    .iter()
                    .map(|a| format!("H{}", AXIS[*a]))
                    .collect(),
                region_id: id,
                face,
                point_ids: Vec::new(),
                tile_ids: Vec::new(),
            }
        })
        .collect();
    let index = |rows: &[Region], id: &str| rows.iter().position(|r| r.region_id == id);
    for point in points() {
        let region = region_of_point(&point.id).expect("protocol point");
        let i = index(&rows, &region).expect("protocol region");
        rows[i].point_ids.push(point.id);
    }
    for tile in S::tiles().into_iter().filter(|t| !t.fixed) {
        let region = region_of_tile(&tile.id).expect("canonical tile");
        let i = index(&rows, &region).expect("protocol region");
        rows[i].tile_ids.push(tile.id);
    }
    rows
}

fn policy(floors: Option<&Value>) -> Value {
    floors.cloned().unwrap_or_else(floors_policy)
}

/// Exact `metaclaw.harp-field-observer/1` request with the declared floors policy.
pub fn request(floors: Option<&Value>) -> Result<Value> {
    let policy = policy(floors);
    let mut values = [0.; 2];
    for (i, key) in ["source_floor_abs_v_s", "source_floor_relative"]
        .iter()
        .enumerate()
    {
        let value = policy
            .get(key)
            .ok_or_else(|| format!("floors policy must declare {key}"))?;
        values[i] = value
            .as_f64()
            .ok_or_else(|| format!("floors policy {key} must be a number"))?;
    }
    let points: Vec<Value> = points()
        .into_iter()
        .map(|p| json!({"id":p.id,"position_m":p.position_m}))
        .collect();
    Ok(
        json!({"schema":OBSERVER_SCHEMA,"points":points,"components":COMPONENTS,"frequencies_hz":FREQUENCIES_HZ,
        "source_floor_abs_v_s":values[0],"source_floor_relative":values[1],
        "available_power_w":AVAILABLE_POWER_W,"max_accumulator_bytes":MAX_ACCUMULATOR_BYTES}),
    )
}

/// The core's `field_evidence` declaration this adapter implements.
pub fn field_declaration() -> Value {
    json!({"schema":EVIDENCE_SCHEMA,"region_ids":region_ids(),"frequencies_hz":FREQUENCIES_HZ,"normalization":NORMALIZATION})
}

pub fn protocol(floors: Option<&Value>) -> Result<Value> {
    let mut regions_json = Map::new();
    for r in regions() {
        regions_json.insert(
            r.region_id.clone(),
            json!({"point_ids":r.point_ids,"tile_ids":r.tile_ids,"standoff_mm":r.standoff_mm,"coarse":r.coarse,
                "normal_component":r.normal_component,"tangential_e":r.tangential_e,"tangential_h":r.tangential_h}),
        );
    }
    Ok(
        json!({"version":PROTOCOL_VERSION,"evidence_class":EVIDENCE_CLASS,
        "request":request(floors)?,"floors_policy":policy(floors),"regions":regions_json,
        "standoff_mm":{"side":SIDE_STANDOFF_MM,"top":TOP_STANDOFF_MM},"standoff_statement":STANDOFF_STATEMENT,
        "normalization":NORMALIZATION,"available_power_w":AVAILABLE_POWER_W,
        "rejected":{"side_plane_mm":REJECTED_SIDE_PLANE_MM,
            "reason":"root static admission rejected 192/408 scalars: control volumes touch selectable copper or dielectric"},
        "operator_invariance":"observer admission rejects any stencil touching a fixed or selectable conductor, so the operator is identical for every candidate and a mask swap cannot change it"}),
    )
}

/// Static observer admission on `scene` through the shared Rust compiler.
///
/// `settings` (without `field_observer`) are the numerical settings; the frozen
/// request with `floors` is added. The first forward is prepared, which builds
/// every observer stencil and refuses any stencil whose control volume touches
/// a fixed or selectable conductor. No propagation is performed.
///
/// The Rust compiler requires a nondispersive scene's observer and RF rosters
/// to match, so admission runs on a copy of the scene whose sweep is the three
/// observer frequencies (as `scene::metamaterial_family::manifest_for_preset`
/// does). Stencil admission is geometric and does not depend on the sweep.
pub fn static_admission(scene: &Value, settings: &Value, floors: Option<&Value>) -> Result<Value> {
    let full = scene;
    let mut scene = scene.clone();
    scene["frequencies_hz"] = json!(FREQUENCIES_HZ);
    let scene = &scene;
    let mut settings = if settings.is_null() {
        json!({})
    } else {
        settings.clone()
    };
    settings
        .as_object_mut()
        .ok_or("settings must be an object")?
        .insert("field_observer".into(), request(floors)?);
    let plan = ScenePlan::from_request(scene, None, &settings)?;
    plan.prepare_forward(0)?;
    let cells: Vec<usize> = ["x", "y", "z"]
        .iter()
        .map(|a| {
            scene["mesh"]["axes_m"][a]
                .as_array()
                .map_or(0, |v| v.len().saturating_sub(1))
        })
        .collect();
    Ok(
        json!({"protocol":PROTOCOL_VERSION,"mesh_level":full["provenance"]["mesh_level"],
        "exterior_extra_cells":full["provenance"].get("exterior_extra_cells").cloned().unwrap_or(json!(0)),
        "admission_sweep_hz":FREQUENCIES_HZ,
        "cells":cells,"admission":"admitted","point_count":points().len(),
        "scalar_observations":points().len()*COMPONENTS.len(),"invariant_across_candidates":true,
        "evidence":"static observer stencil admission only; no native execution"}),
    )
}
