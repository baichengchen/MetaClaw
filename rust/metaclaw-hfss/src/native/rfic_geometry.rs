//! RFIC source geometry lowering, independent of the procedural PCB constructor.
//! Exact original SimIR bodies, rigid sheets, finite materials, ports, current
//! carriers and setup/output requirements are retained. This source projection
//! is not permission to construct or solve an unqualified RFIC application.
pub mod physical;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
pub const SCHEMA: &str = "metaclaw.hfss.rfic-geometry-plan/1";
pub const PAYLOAD_SCHEMA: &str = "metaclaw.hfss.rfic-geometry-projection/1";
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Projection {
    pub schema: String,
    pub run_root: std::path::PathBuf,
    pub project_name: String,
    pub design_name: String,
    pub simir: Value,
}
impl Projection {
    pub fn validate(&self) -> Result<(), String> {
        check(
            self.schema == PAYLOAD_SCHEMA
                && self.run_root.is_absolute()
                && super::name(&self.project_name)
                && super::name(&self.design_name),
            "RFIC projection identity/root invalid",
        )?;
        check(
            !self.run_root.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir | std::path::Component::CurDir
                )
            }),
            "RFIC root path cannot traverse",
        )?;
        self.plan().map(|_| ())
    }
    pub fn plan(&self) -> Result<Plan, String> {
        Request {
            simir: self.simir.clone(),
        }
        .plan()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub simir: Value,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plan {
    pub schema: String,
    pub family: String,
    pub units: String,
    pub objects: Vec<Value>,
    pub materials: Vec<Value>,
    pub ports: Vec<Value>,
    pub current_sheets: Vec<Value>,
    pub boundaries: Value,
    pub study: Value,
    pub source_plan: super::rfic_sources::Plan,
    pub physical_geometry_manifest: Option<Value>,
    pub source_geometry_lowered: bool,
    pub native_construction_admitted: bool,
    pub native_execution_verified: bool,
    pub scientific_qualification: bool,
    pub remaining_native_gates: Vec<String>,
}
pub(super) fn check(ok: bool, message: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(message.into()) }
}
pub(super) fn array(v: &Value) -> Result<&Vec<Value>, String> {
    v.as_array().ok_or("Required RFIC array absent".into())
}
pub(super) fn number(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or("Finite RFIC scalar required".into())
}
pub(super) fn vector<const N: usize>(v: &Value) -> Result<[f64; N], String> {
    let a = array(v)?;
    check(a.len() == N, "RFIC vector length differs")?;
    a.iter()
        .map(number)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "RFIC vector length differs".into())
}
fn id(v: &Value) -> Result<&str, String> {
    let s = v.as_str().ok_or("RFIC identity absent")?;
    check(super::name(s), "Bounded native RFIC identity required")?;
    Ok(s)
}
fn keys(v: &Value, allowed: &[&str]) -> Result<(), String> {
    check(
        v.as_object()
            .is_some_and(|o| o.keys().all(|k| allowed.contains(&k.as_str()))),
        "Unsupported RFIC object property",
    )
}
fn nearly(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-10 * a.abs().max(b.abs()).max(1.)
}
fn axis(orientation: &Value) -> Result<[usize; 2], String> {
    match orientation.as_str() {
        Some("XY") => Ok([0, 1]),
        Some("YZ") => Ok([1, 2]),
        Some("ZX") => Ok([2, 0]),
        _ => Err("Declared Cartesian sheet orientation required".into()),
    }
}
fn rotate(mut p: [f64; 3], angles: [f64; 3]) -> [f64; 3] {
    for (k, a) in angles.into_iter().enumerate() {
        let (s, c) = a.to_radians().sin_cos();
        let (i, j) = match k {
            0 => (1, 2),
            1 => (2, 0),
            _ => (0, 1),
        };
        let x = p[i];
        let y = p[j];
        p[i] = c * x - s * y;
        p[j] = s * x + c * y;
    }
    p
}
fn bounds(vertices: &[[f64; 3]]) -> [f64; 6] {
    std::array::from_fn(|i| {
        vertices.iter().map(|p| p[i % 3]).fold(
            if i < 3 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            },
            if i < 3 { f64::min } else { f64::max },
        )
    })
}
fn laws(v: &Value, array_family: bool) -> Result<Value, String> {
    check(
        v["domains"].as_object().is_some_and(|o| o.len() == 1),
        "Only EM material domain supported",
    )?;
    let em = &v["domains"]["em"];
    keys(
        em,
        &[
            "relative_permittivity",
            "relative_permeability",
            "conductivity",
            "loss_tangent",
        ],
    )?;
    let mut r = serde_json::Map::new();
    for (key, dest, default) in [
        ("relative_permittivity", "relative_permittivity", 1.),
        ("relative_permeability", "relative_permeability", 1.),
        ("conductivity", "conductivity_S_m", 0.),
        ("loss_tangent", "loss_tangent", 0.),
    ] {
        let x = if em[key].is_null() {
            check(array_family, "RFIC finite-volume material scalar absent")?;
            default
        } else {
            check(
                em[key]["kind"] == "constant",
                "Only constant RFIC material law admitted",
            )?;
            if key == "conductivity" {
                check(em[key]["unit"] == "S/m", "Conductivity unit differs")?;
            } else {
                check(
                    em[key]["unit"].is_null() || em[key]["unit"] == "1",
                    "Dimensionless material unit differs",
                )?;
            }
            number(&em[key]["value"])?
        };
        check(
            x >= 0.
                && (!matches!(key, "relative_permittivity" | "relative_permeability") || x > 0.),
            "Passive finite material required",
        )?;
        r.insert(dest.into(), json!(x));
    }
    Ok(Value::Object(r))
}
/// Exact original current_sources.spec; the schema describes a surface current
/// in peak amperes, never a modal power source or a volume-current substitute.
pub fn current_spec(simir: &Value, e: &Value) -> Result<Value, String> {
    check(
        simir["metadata"]["rfic60"]["physics_profile"] == "floating_contact_current_v1"
            && simir["units"]["length"] == "um",
        "Reviewed current fixture in um required",
    )?;
    keys(e, &["id", "kind", "frame", "target_node", "waveform"])?;
    check(
        e.as_object().is_some_and(|v| v.len() == 5) && e["kind"] == "custom",
        "Current excitation fields differ",
    )?;
    let name = id(&e["id"])?;
    let w = &e["waveform"];
    keys(
        w,
        &[
            "schema",
            "direction_um",
            "native_current_A",
            "native_phase_deg",
        ],
    )?;
    check(
        w.as_object().is_some_and(|v| v.len() == 4)
            && w["schema"] == "metaclaw.hfss-rectangular-current-sheet/1",
        "Explicit current sheet waveform required",
    )?;
    let nodes = array(&simir["nodes"])?
        .iter()
        .filter(|n| n["id"] == e["target_node"])
        .collect::<Vec<_>>();
    check(nodes.len() == 1, "Current carrier missing or ambiguous")?;
    let node = nodes[0];
    check(
        node["frame"] == e["frame"]
            && array(&node["material_slots"])?.is_empty()
            && node["geometry"]["kind"] == "plane",
        "Current carrier must be a distinct material-free sheet",
    )?;
    let p = &node["geometry"]["parameters"];
    keys(p, &["size", "orientation"])?;
    let axes = axis(&p["orientation"])?;
    let size = vector::<2>(&p["size"])?;
    check(
        size.iter().all(|x| *x > 0.),
        "Positive current-sheet size required",
    )?;
    let frames = array(&simir["frames"])?
        .iter()
        .filter(|f| f["id"] == node["frame"])
        .collect::<Vec<_>>();
    check(frames.len() == 1, "Current frame missing or ambiguous")?;
    let f = frames[0];
    let t = &f["transform"];
    check(
        f["parent"] == "world"
            && t["rotation"]["kind"] == "euler_xyz"
            && vector::<3>(&t["rotation"]["value"])? == [0.; 3]
            && vector::<3>(&t["scale"])? == [1.; 3],
        "Current carrier must use unrotated unscaled child frame",
    )?;
    keys(t, &["translation", "rotation", "scale"])?;
    let center = vector::<3>(&t["translation"])?;
    let l = array(&w["direction_um"])?;
    check(l.len() == 2, "Two signed current endpoints required")?;
    let line = [vector::<3>(&l[0])?, vector::<3>(&l[1])?];
    let delta: [f64; 3] = std::array::from_fn(|i| line[1][i] - line[0][i]);
    let active = (0..3).filter(|k| delta[*k] != 0.).collect::<Vec<_>>();
    check(
        active.len() == 1 && axes.contains(&active[0]),
        "Current must span exactly one sheet axis",
    )?;
    let a = active[0];
    let position = axes
        .iter()
        .position(|k| *k == a)
        .ok_or("Current axis absent")?;
    let length = size[position];
    check(
        (delta[a].abs() - length).abs() <= 1e-10
            && (0..3).all(|k| ((line[0][k] + line[1][k]) / 2. - center[k]).abs() <= 1e-10),
        "Current line must join exact opposing edge centers",
    )?;
    let amplitude = number(&w["native_current_A"])?;
    let phase = number(&w["native_phase_deg"])?;
    check(amplitude >= 0., "Negative current amplitude requires phase")?;
    Ok(
        json!({"id":name,"target_node":node["id"],"native_name":node["label"].as_str().filter(|s|!s.is_empty()).unwrap_or(node["id"].as_str().ok_or("Node ID absent")?),"direction_um":line,"axis":a,"direction_sign":if delta[a]>0.{1}else{-1},"width_um":size[1-position],"length_um":length,"area_um2":size[0]*size[1],"native_current_A":amplitude,"native_phase_deg":phase}),
    )
}
impl Request {
    pub fn plan(&self) -> Result<Plan, String> {
        let s = &self.simir;
        check(
            s["schema"] == json!({"name":"metaclaw.simir","version":"0.1"}),
            "Canonical SimIR required",
        )?;
        let family = s["metadata"]["canonical_design"]["kind"]
            .as_str()
            .ok_or("Canonical RFIC family absent")?;
        check(
            matches!(family, "rfic60" | "rfic_array"),
            "Explicit canonical RFIC family required",
        )?;
        let array_family = family == "rfic_array";
        let unit = if array_family { "mm" } else { "um" };
        check(
            s["units"]["length"] == unit
                && s["units"]["angle"] == "deg"
                && (s["units"]["coordinate_system"] == "right_handed_z_up"
                    || (!array_family && s["units"]["coordinate_system"].is_null())),
            "Original RFIC length/angle/handedness required",
        )?;
        for key in ["relations", "sensors", "parameters"] {
            if !s[key].is_null() {
                check(
                    array(&s[key])?.is_empty(),
                    "RFIC relations/sensors/expressions need explicit lowering",
                )?;
            }
        }
        let rfic = &s["metadata"]["rfic60"];
        let current = rfic["physics_profile"] == "floating_contact_current_v1";
        check(
            rfic["background_union"].is_null(),
            "Background Boolean union requires its separate topology/readback implementation",
        )?;
        check(
            rfic["physics_profile"].is_null() || current,
            "Calibration/wave-port geometry requires its separate constructor",
        )?;
        let mut frames = BTreeMap::new();
        for f in array(&s["frames"])? {
            keys(f, &["id", "parent", "transform"])?;
            let name = id(&f["id"])?;
            let t = &f["transform"];
            keys(t, &["translation", "rotation", "scale"])?;
            check(
                vector::<3>(&t["scale"])? == [1.; 3] && t["rotation"]["kind"] == "euler_xyz",
                "Rigid XYZ frame required",
            )?;
            let translation = vector::<3>(&t["translation"])?;
            let rotation = vector::<3>(&t["rotation"]["value"])?;
            check(
                if name == "world" {
                    f["parent"].is_null() && translation == [0.; 3] && rotation == [0.; 3]
                } else {
                    f["parent"] == "world"
                },
                "Original direct world frames required",
            )?;
            check(
                translation.iter().all(|v| v.abs() <= 1e7)
                    && frames.insert(name, (translation, rotation)).is_none(),
                "Duplicate/out-of-range frame",
            )?;
        }
        check(frames.contains_key("world"), "World frame absent")?;
        let mut materials = vec![];
        let mut material_map = BTreeMap::new();
        for m in array(&s["materials"])? {
            let name = id(&m["id"])?;
            let law = laws(m, array_family)?;
            check(
                material_map.insert(name, law.clone()).is_none(),
                "Duplicate material",
            )?;
            materials.push(json!({"id":name,"material":law,"source":m}));
        }
        let mut objects = vec![];
        let mut names = BTreeSet::new();
        for node in array(&s["nodes"])? {
            let name = id(&node["id"])?;
            check(names.insert(name), "Duplicate RFIC node")?;
            check(
                node["kind"] == "object",
                "Original RFIC object kind required",
            )?;
            let (translation, rotation) = *frames
                .get(node["frame"].as_str().ok_or("Node frame absent")?)
                .ok_or("Unknown frame")?;
            let g = &node["geometry"];
            keys(g, &["kind", "parameters", "bounds"])?;
            let params = &g["parameters"];
            let slots = array(&node["material_slots"])?;
            let box_kind = g["kind"] == "box";
            let (vertices, material, inside) = if box_kind {
                keys(params, &["size"])?;
                check(
                    rotation == [0.; 3],
                    "Rotated RFIC solids require an exact solid constructor",
                )?;
                let d = vector::<3>(&params["size"])?;
                check(
                    d.iter().all(|x| *x > 0. && *x <= 1e7),
                    "Positive bounded solid dimensions required",
                )?;
                if !g["bounds"].is_null() {
                    check(
                        vector::<3>(&g["bounds"])? == d,
                        "Declared geometry bounds differ",
                    )?;
                }
                check(
                    slots.len() == 1 && slots[0]["slot"] == "body",
                    "Exact body material slot required",
                )?;
                let m = slots[0]["material_id"]
                    .as_str()
                    .ok_or("Body material absent")?;
                let law = material_map.get(m).ok_or("Unknown body material")?;
                let vertices = (0..8)
                    .map(|bits| {
                        std::array::from_fn(|k| {
                            translation[k]
                                + if bits & (1 << k) == 0 {
                                    -d[k] / 2.
                                } else {
                                    d[k] / 2.
                                }
                        })
                    })
                    .collect::<Vec<_>>();
                let inside = !array_family || number(&law["conductivity_S_m"])? < 100000.;
                (vertices, json!(m), Some(inside))
            } else {
                check(
                    g["kind"] == "plane" && slots.is_empty(),
                    "Only exact boxes/material-free rectangles implemented",
                )?;
                keys(params, &["size", "orientation"])?;
                let axes = axis(&params["orientation"])?;
                let d = vector::<2>(&params["size"])?;
                check(
                    d.iter().all(|v| *v > 0. && *v <= 1e7),
                    "Positive bounded sheet dimensions required",
                )?;
                let vertices = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
                    .iter()
                    .map(|sign| {
                        let mut p = [0.; 3];
                        for j in 0..2 {
                            p[axes[j]] = sign[j] * d[j];
                        }
                        let p = rotate(p, rotation);
                        std::array::from_fn(|k| p[k] + translation[k])
                    })
                    .collect();
                (vertices, Value::Null, None)
            };
            let b = bounds(&vertices);
            objects.push(json!({"id":name,"label":node["label"],"kind":g["kind"],"bounds":b,"vertices":if box_kind{Value::Null}else{json!(vertices)},"material_id":material,"solve_inside":inside,"translation":translation,"rotation_xyz_deg":rotation}));
        }
        check(
            !objects.is_empty() && objects.len() <= 65536,
            "Bounded RFIC geometry required",
        )?;
        let by_id = objects
            .iter()
            .map(|v| (v["id"].as_str().expect("validated"), v))
            .collect::<BTreeMap<_, _>>();
        let find = |key: &Value| -> Result<&Value, String> {
            by_id
                .get(key.as_str().ok_or("Object reference absent")?)
                .copied()
                .ok_or("Unknown object reference".into())
        };
        let mut physical = None;
        if !array_family {
            if current {
                // Code-owned original fixture, not a stored solver result. This
                // branch deliberately retains the historical ideal contact sheets
                // and closed PEC enclosure; it is never the finite-copper patch.
                let frozen: Value =
                    serde_json::from_str(include_str!("rfic_geometry/current_fixture.json"))
                        .map_err(|e| format!("Compiled current fixture invalid: {e}"))?;
                check(
                    rfic["current_fixture"] == frozen,
                    "Current fixture physical/source contract differs",
                )?;
                for (index, body) in array(&frozen["conductors"])?.iter().enumerate() {
                    let object = find(&json!(format!("body_{index}_0")))?;
                    check(
                        vector::<6>(&object["bounds"])? == vector::<6>(&body["bounds_um"])?
                            && material_map.get(
                                object["material_id"]
                                    .as_str()
                                    .ok_or("Current body material absent")?,
                            ) == Some(&frozen["copper"]),
                        "Current finite conductor geometry/material differs",
                    )?;
                }
                check(
                    vector::<6>(&find(&json!("physical_domain"))?["bounds"])?
                        == vector::<6>(&frozen["domain"]["bounds_um"])?,
                    "Current domain differs",
                )?;
                for cap in array(&frozen["contacts"])? {
                    let vertices = array(&cap["corners_um"])?
                        .iter()
                        .map(vector::<3>)
                        .collect::<Result<Vec<_>, _>>()?;
                    check(
                        vector::<6>(
                            &find(&json!(format!(
                                "cap_{}",
                                cap["id"].as_str().ok_or("Contact ID absent")?
                            )))?["bounds"],
                        )? == bounds(&vertices),
                        "Original floating contact geometry differs",
                    )?;
                }
                for port in array(&frozen["ports"])? {
                    let vertices = array(&port["corners_um"])?
                        .iter()
                        .map(vector::<3>)
                        .collect::<Result<Vec<_>, _>>()?;
                    check(
                        vector::<6>(
                            &find(&json!(format!(
                                "current_sheet_{}",
                                port["id"].as_str().ok_or("Current ID absent")?
                            )))?["bounds"],
                        )? == bounds(&vertices),
                        "Original current carrier geometry differs",
                    )?;
                }
                check(
                    objects.len() == 17,
                    "Frozen current body/sheet inventory differs",
                )?;
            }
            let policy = &rfic["finite_volume_material_policy"];
            check(
                policy["schema"] == "metaclaw.rfic60-finite-volume-material-policy/1"
                    && policy["solve_inside"] == true,
                "Original finite-volume Solve Inside policy required",
            )?;
            let roster = array(&policy["objects"])?;
            let mut seen = BTreeSet::new();
            for row in roster {
                let object = find(&row["node_id"])?;
                check(
                    object["kind"] == "box"
                        && seen.insert(row["node_id"].as_str().ok_or("Material policy ID absent")?),
                    "Finite-volume roster differs",
                )?;
            }
            check(
                seen.len() == objects.iter().filter(|o| o["kind"] == "box").count(),
                "Finite-volume body inventory incomplete",
            )?;
            let assigned_materials = objects
                .iter()
                .filter(|o| o["kind"] == "box")
                .map(|o| {
                    o["material_id"]
                        .as_str()
                        .ok_or("Finite body material absent")
                })
                .collect::<Result<BTreeSet<_>, _>>()?;
            check(
                assigned_materials.len() == seen.len()
                    && assigned_materials.len() == material_map.len(),
                "Original RFIC bodies require distinct material definitions; sharing is a separate capability",
            )?;
            if !current {
                let manifest = physical::geometry_manifest(&rfic["canonical_scene"])?;
                for body in array(&manifest["objects"])? {
                    let o = find(&body["native_id"])?;
                    let b = vector::<6>(&o["bounds"])?;
                    let wanted = vector::<6>(&body["bounds_um"])?;
                    check(
                        b.iter().zip(wanted).all(|(a, b)| nearly(*a, b)),
                        "Canonical physical solid bounds differ from SimIR",
                    )?;
                    check(
                        material_map.get(o["material_id"].as_str().ok_or("Material absent")?)
                            == Some(&body["material"]),
                        "Canonical finite material differs from SimIR",
                    )?;
                    check(
                        roster.iter().any(|r| {
                            r["node_id"] == body["native_id"]
                                && r["canonical_object_id"] == body["canonical_object_id"]
                                && r["role"] == body["role"]
                        }),
                        "Finite-volume policy differs from canonical object ownership",
                    )?;
                }
                check(
                    array(&manifest["objects"])?.len() + 1 == seen.len(),
                    "Physical geometry has extra or missing solids",
                )?;
                let domain = find(&json!("physical_domain"))?;
                check(
                    vector::<6>(&domain["bounds"])?
                        == vector::<6>(&rfic["canonical_scene"]["domain"]["bounds_um"])?,
                    "Explicit domain bounds differ",
                )?;
                physical = Some(manifest);
            }
        }
        let mut ports = vec![];
        let mut current_sheets = vec![];
        let mut assigned = BTreeSet::new();
        for e in array(&s["excitations"])? {
            check(assigned.insert(id(&e["id"])?), "Duplicate source")?;
            let sheet = find(&e["target_node"])?;
            check(sheet["kind"] == "plane", "Source target is not a sheet")?;
            if current {
                current_sheets.push(current_spec(s, e)?);
                continue;
            }
            check(
                e["kind"] == "lumped_port" && e["frame"] == "world",
                "RFIC modal source type/frame differs",
            )?;
            let w = &e["waveform"];
            keys(
                w,
                &[
                    "integration_line",
                    "signal_node",
                    "reference_node",
                    "impedance",
                    "renormalize",
                    "deembed",
                ],
            )?;
            let line = [
                vector::<3>(&w["integration_line"]["start"])?,
                vector::<3>(&w["integration_line"]["end"])?,
            ];
            let signal = find(&w["signal_node"])?;
            let reference = find(&w["reference_node"])?;
            check(
                signal["id"] != reference["id"]
                    && signal["kind"] == "box"
                    && reference["kind"] == "box",
                "Distinct finite conductor contacts required",
            )?;
            for (body, p) in [
                (reference, line[if array_family { 1 } else { 0 }]),
                (signal, line[if array_family { 0 } else { 1 }]),
            ] {
                let b = vector::<6>(&body["bounds"])?;
                check(
                    (0..3).all(|k| p[k] >= b[k] - 1e-10 && p[k] <= b[k + 3] + 1e-10)
                        && (0..3).any(|k| nearly(p[k], b[k]) || nearly(p[k], b[k + 3])),
                    "Port line endpoint misses conductor contact",
                )?;
                let law = material_map
                    .get(
                        body["material_id"]
                            .as_str()
                            .ok_or("Contact material absent")?,
                    )
                    .ok_or("Contact material absent")?;
                check(
                    number(&law["conductivity_S_m"])? > 0.,
                    "Port contact must be finite conducting volume",
                )?;
            }
            check(
                w["deembed"] == false
                    && w["renormalize"] == !array_family
                    && w["impedance"]["unit"] == "ohm"
                    && number(&w["impedance"]["value"])? > 0.,
                "Original port renormalization/deembed/reference differs",
            )?;
            if !array_family {
                let port = array(&rfic["port_manifest"])?
                    .iter()
                    .find(|p| p["native_excitation"] == e["id"])
                    .ok_or("Canonical port manifest missing")?;
                let original = array(&rfic["canonical_scene"]["ports"])?
                    .iter()
                    .find(|p| p["id"] == port["canonical_port_id"])
                    .ok_or("Canonical physical port missing")?;
                check(
                    port["positive_native_body"] == w["signal_node"]
                        && port["negative_native_body"] == w["reference_node"],
                    "Signed native port owners differ from canonical manifest",
                )?;
                let rectangle = physical::planar_rectangle(
                    &original["aperture_um"],
                    &original["reference_plane"],
                    &original["integration_line_um"],
                )?;
                let original_line = array(&original["integration_line_um"])?;
                check(
                    original_line.len() == 2
                        && vector::<3>(&original_line[0])? == line[0]
                        && vector::<3>(&original_line[1])? == line[1]
                        && number(&original["reference_ohm"])? == number(&w["impedance"]["value"])?,
                    "Canonical port line/reference differs",
                )?;
                let actual = array(&sheet["vertices"])?;
                let wanted = array(&rectangle["vertices_um"])?;
                for p in actual {
                    let p = vector::<3>(p)?;
                    check(
                        wanted.iter().any(|v| {
                            vector::<3>(v)
                                .is_ok_and(|v| p.iter().zip(v).all(|(a, b)| nearly(*a, b)))
                        }),
                        "Native sheet is not exact physical aperture",
                    )?;
                }
            }
            ports.push(json!({"id":e["id"],"sheet":e["target_node"],"line":line,"signal":w["signal_node"],"reference":w["reference_node"],"reference_ohm":w["impedance"]["value"],"renormalize":w["renormalize"],"deembed":false,"canonical_path_reversed":array_family,"mode_count":1}));
        }
        let boundaries = array(&s["boundaries"])?;
        check(
            boundaries.len()
                == if array_family {
                    1
                } else if current {
                    10
                } else {
                    6
                },
            "Complete original boundary inventory required",
        )?;
        let mut boundary_ids = BTreeSet::new();
        let mut boundary_targets = BTreeSet::new();
        for b in boundaries {
            check(
                boundary_ids.insert(id(&b["id"])?),
                "Duplicate boundary name",
            )?;
            check(
                boundary_targets.insert(b["target"].as_str().ok_or("Boundary target absent")?),
                "Duplicate boundary target",
            )?;
            check(
                b["kind"] == if current { "pec" } else { "radiation" },
                "RFIC boundary family differs",
            )?;
            if array_family {
                check(
                    b["target"] == "domain"
                        && b["properties"]["all_sides"] == true
                        && b["properties"]["padding"]["unit"] == "mm"
                        && number(&b["properties"]["padding"]["value"])? > 0.,
                    "Array open-domain padding must remain explicit",
                )?;
            } else {
                check(
                    find(&b["target"])?["kind"] == "plane"
                        && b["properties"]["assignment"] == "object",
                    "Explicit boundary sheet required",
                )?;
            }
        }
        if !array_family {
            let domain = vector::<6>(&find(&json!("physical_domain"))?["bounds"])?;
            let prefix = if current {
                "pec_outer"
            } else {
                "radiation_face"
            };
            for axis in 0..3 {
                for side in 0..2 {
                    let name = format!("{prefix}_{axis}_{side}");
                    check(
                        boundary_targets.contains(name.as_str()),
                        "Domain boundary face missing",
                    )?;
                    let mut wanted = domain;
                    wanted[axis] = domain[axis + 3 * side];
                    wanted[axis + 3] = wanted[axis];
                    check(
                        vector::<6>(&find(&json!(name))?["bounds"])? == wanted,
                        "Domain boundary sheet position differs",
                    )?;
                }
            }
            for o in &objects {
                if o["kind"] == "box" && o["id"] != "physical_domain" {
                    let b = vector::<6>(&o["bounds"])?;
                    check(
                        (0..3).all(|k| b[k] >= domain[k] && b[k + 3] <= domain[k + 3]),
                        "Physical solid escapes domain",
                    )?;
                }
            }
        }
        let studies = array(&s["studies"])?;
        check(studies.len() == 1, "Single original RFIC study required")?;
        let study = &studies[0];
        check(
            study["kind"] == "fem_frequency_domain",
            "RFIC FEM study required",
        )?;
        let targets = array(&study["target_nodes"])?
            .iter()
            .map(|v| v.as_str().ok_or("Study target invalid"))
            .collect::<Result<BTreeSet<_>, _>>()?;
        check(targets == names, "Study geometry coverage differs")?;
        if let Some(refinements) = study["mesh"]["local_refinements"].as_array() {
            let mut mesh_ids = BTreeSet::new();
            for m in refinements {
                check(mesh_ids.insert(id(&m["id"])?), "Duplicate mesh operation")?;
                find(&m["target"])?;
                check(
                    number(&m["max_cell_size"]["value"])? > 0.
                        && m["max_cell_size"]["unit"] == unit,
                    "Positive physical local mesh size required",
                )?;
            }
        }
        let source = super::rfic_sources::Request {
            simir: s.clone(),
            incident_waves: None,
        }
        .plan()?;
        Ok(Plan{schema:SCHEMA.into(),family:family.into(),units:unit.into(),objects,materials,ports,current_sheets,boundaries:s["boundaries"].clone(),study:study.clone(),source_plan:source,physical_geometry_manifest:physical,source_geometry_lowered:true,native_construction_admitted:false,native_execution_verified:false,scientific_qualification:false,remaining_native_gates:vec!["Canonical top-level project/request reconstruction and original resource admission remain separate".into(),"Native material/solid volume, sheet winding/contact, boundary/setup/source readback has not executed for this Rust RFIC route".into(),"Complete RFIC field/power exports, normalization, convergence and authorized Analyze/cancellation remain unqualified".into()]})
    }
}
