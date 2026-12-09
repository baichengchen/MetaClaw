//! Original procedural periodic-cell lowering. No solve or label generation is
//! implied by construction. The original two-mode port basis is preserved.
use super::{
    scene::{a, check, close, hz, id, keys, mm, q, s, Solid},
    scripting::Client,
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
mod saved;
pub use saved::verify as verify_saved;
pub use saved::verify_perfect_sheets;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Port {
    pub id: String,
    pub location: String,
    pub lattice_origin_mm: [f64; 3],
    pub lattice_a_end_mm: [f64; 3],
    pub lattice_b_end_mm: [f64; 3],
    pub modes: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub deembed_mm: f64,
}
fn is_zero(v: &f64) -> bool {
    *v == 0.
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    pub boundary_id: String,
    pub exterior_mm: [f64; 6],
    pub ports: Vec<Port>,
    /// The existing generator requests a four-source unit-power basis for
    /// future exports. This is not four completed solves or saved fields.
    pub required_export_source_basis: Value,
    pub source_policy: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reverse_v: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub additional_boundaries: Vec<String>,
}
impl Plan {
    pub fn from_simir(v: &Value, solids: &[Solid], frequency: f64) -> Result<Self, String> {
        let boundaries = a(&v["boundaries"])?;
        check(
            boundaries.len() == 1,
            "Exactly one periodic XY boundary required",
        )?;
        let b = &boundaries[0];
        keys(b, &["id", "kind", "target", "properties"])?;
        check(
            b["kind"] == "periodic" && b["target"] == "domain",
            "Explicit periodic domain required",
        )?;
        check(
            b["properties"]
                == json!({"axes":["x","y"],"phase_delay":"UseScanAngle","phase_delay_param1":"0deg","phase_delay_param2":"0deg","reverse_v":false}),
            "Only original normal-incidence, ReverseV=false periodic convention admitted",
        )?;
        let boundary_id = id(&b["id"])?;
        let mut exterior_mm: [f64; 6] = std::array::from_fn(|k| {
            if k < 3 {
                solids
                    .iter()
                    .map(|s| s.bounds_mm[k])
                    .fold(f64::INFINITY, f64::min)
            } else {
                solids
                    .iter()
                    .map(|s| s.bounds_mm[k])
                    .fold(f64::NEG_INFINITY, f64::max)
            }
        });
        check(
            exterior_mm.iter().all(|x| x.is_finite()),
            "Unit-cell bounds absent",
        )?;
        let excitation = a(&v["excitations"])?;
        check(
            excitation.len() == 2,
            "Exactly top and bottom Floquet ports required",
        )?;
        let mut seen = BTreeSet::new();
        let mut ports = Vec::new();
        for p in excitation {
            keys(
                p,
                &[
                    "id",
                    "kind",
                    "frame",
                    "frequency",
                    "polarization",
                    "waveform",
                ],
            )?;
            check(
                p["kind"] == "floquet_port"
                    && p["frame"] == "world"
                    && p["polarization"] == "TE"
                    && hz(&p["frequency"])? == frequency,
                "Original world-frame TE Floquet excitation required",
            )?;
            let name = id(&p["id"])?;
            let wf = &p["waveform"];
            keys(
                wf,
                &[
                    "location",
                    "modes",
                    "renormalize",
                    "deembed_distance",
                    "port_offset",
                ],
            )?;
            let loc = s(&wf["location"])?;
            check(
                matches!(loc, "top" | "bottom") && seen.insert(loc),
                "Unique top/bottom Floquet ports required",
            )?;
            check(
                wf["modes"] == 2
                    && wf["renormalize"] == false
                    && q(&wf["deembed_distance"], "mm")? == 0.,
                "Exactly two unrenormalized undeembedded modes required",
            )?;
            let offset = q(&wf["port_offset"], "mm")?;
            check(
                offset > 0. && offset <= 1000.,
                "Explicit positive bounded Floquet offset required",
            )?;
            let side = if loc == "top" { 5 } else { 2 };
            exterior_mm[side] += if loc == "top" { offset } else { -offset };
            let z = exterior_mm[side];
            ports.push(Port {
                id: name,
                location: loc.into(),
                lattice_origin_mm: [exterior_mm[0], exterior_mm[1], z],
                lattice_a_end_mm: [exterior_mm[3], exterior_mm[1], z],
                lattice_b_end_mm: [exterior_mm[0], exterior_mm[4], z],
                modes: 2,
                deembed_mm: 0.,
            });
        }
        check(ports[0].id != ports[1].id, "Duplicate Floquet name")?;
        let expected:Vec<_>=ports.iter().flat_map(|p|(1..=2).map(move |mode|json!({"excitation_id":p.id,"mode":mode,"incident_power_W":1.,"phase_deg":0.,"all_other_incident_mode_powers_W":0.}))).collect();
        check(
            v["metadata"]["label_generation_plan"]["required_unit_incident_mode_basis"]
                == json!(expected),
            "Complete original export source basis differs",
        )?;
        Ok(Self{boundary_id,exterior_mm,ports,required_export_source_basis:json!(expected),source_policy:"Preserve original native constructor source state; record and compare after reopen. Unit-power export basis is requested, not executed.".into(),reverse_v:false,additional_boundaries:vec![]})
    }
    fn pair_name(&self, axis: usize) -> String {
        format!("{}_{}_lattice_pair", self.boundary_id, ["x", "y"][axis])
    }
    pub fn pair_arguments(&self, axis: usize, faces: [i64; 2]) -> Result<Value, String> {
        check(
            axis < 2 && faces.iter().all(|f| *f > 0) && faces[0] != faces[1],
            "Distinct positive ordered periodic faces required",
        )?;
        Ok(json!([
            format!("NAME:{}", self.pair_name(axis)),
            "Faces:=",
            faces,
            "ReverseV:=",
            self.reverse_v,
            "PhaseDelay:=",
            "UseScanAngle",
            "Phi:=",
            "0deg",
            "Theta:=",
            "0deg"
        ]))
    }
    pub fn validate_source_roster(&self, value: &Value) -> Result<(), String> {
        let sources = a(&value["sources"])?;
        let modes = a(&value["modes"])?;
        let mag = a(&value["magnitudes"])?;
        let phases = a(&value["phases"])?;
        // Actual v242 GetAllSources lists each port once. GetAllSourceModes
        // gives its count; magnitudes and phases concatenate those mode blocks.
        check(
            [sources.len(), modes.len(), mag.len(), phases.len()]
                == [
                    self.ports.len(),
                    self.ports.len(),
                    self.ports.len() * 2,
                    self.ports.len() * 2,
                ],
            "Exact native Floquet ports and flattened source modes required",
        )?;
        let expected: BTreeSet<_> = self.ports.iter().map(|p| p.id.as_str()).collect();
        let mut actual = BTreeSet::new();
        for i in 0..self.ports.len() {
            check(
                actual.insert(s(&sources[i])?) && modes[i] == "2",
                "Duplicate native Floquet source or different mode count",
            )?;
        }
        for i in 0..self.ports.len() * 2 {
            for (v, unit, nonnegative) in [(&mag[i], "W", true), (&phases[i], "deg", false)] {
                let x = super::quantity::exact(s(v)?, unit)?;
                check(
                    x.is_finite() && (!nonnegative || x >= 0.),
                    "Invalid native source value",
                )?;
            }
        }
        check(
            actual == expected
                && (value["port_post_processing"].as_f64() == Some(0.)
                    || value["port_post_processing"] == false),
            "Native Floquet source roster/postprocessing differs",
        )
    }
}
impl Port {
    pub fn arguments(&self, face: i64) -> Result<Value, String> {
        check(
            face > 0
                && self.modes == 2
                && self.deembed_mm.is_finite()
                && self.deembed_mm >= 0.
                && self.deembed_mm <= 1000.,
            "Positive Floquet face and two modes required",
        )?;
        Ok(json!([
            format!("NAME:{}", self.id),
            "Faces:=",
            [face],
            "NumModes:=",
            2,
            "DoDeembed:=",
            self.deembed_mm > 0.,
            "DeembedDist:=",
            if self.deembed_mm == 0. {
                "0mm".into()
            } else {
                mm(self.deembed_mm)
            },
            "RenormalizeAllTerminals:=",
            false,
            [
                "NAME:Modes",
                [
                    "NAME:Mode1",
                    "ModeNum:=",
                    1,
                    "UseIntLine:=",
                    false,
                    "CharImp:=",
                    "Zpi"
                ],
                [
                    "NAME:Mode2",
                    "ModeNum:=",
                    2,
                    "UseIntLine:=",
                    false,
                    "CharImp:=",
                    "Zpi"
                ]
            ],
            "ShowReporterFilter:=",
            true,
            "ReporterFilter:=",
            [true, true],
            [
                "NAME:LatticeAVector",
                "Coordinate System:=",
                "Global",
                "Start:=",
                self.lattice_origin_mm.map(mm),
                "End:=",
                self.lattice_a_end_mm.map(mm)
            ],
            [
                "NAME:LatticeBVector",
                "Coordinate System:=",
                "Global",
                "Start:=",
                self.lattice_origin_mm.map(mm),
                "End:=",
                self.lattice_b_end_mm.map(mm)
            ]
        ]))
    }
}

/// Resolve six actual region faces by their centers, with independently checked
/// areas. No assumed stable face numbering or lowest-ID selection is used.
pub fn select_faces(bounds: [f64; 6], faces: &[(i64, [f64; 3], f64)]) -> Result<[i64; 6], String> {
    check(
        faces.len() == 6,
        "A rectangular solver region must have exactly six faces",
    )?;
    let mut selected = [0; 6];
    let mut ids = BTreeSet::new();
    for (id, center, area) in faces {
        check(
            *id > 0
                && ids.insert(*id)
                && center.iter().all(|v| v.is_finite())
                && area.is_finite()
                && *area > 0.,
            "Invalid or duplicate native face",
        )?;
        let matches: Vec<_> = (0..6)
            .filter(|k| {
                let axis = k % 3;
                (0..3).all(|j| {
                    close(
                        center[j],
                        if j == axis {
                            bounds[*k]
                        } else {
                            (bounds[j] + bounds[j + 3]) / 2.
                        },
                    )
                }) && close(
                    *area,
                    (0..3)
                        .filter(|j| *j != axis)
                        .map(|j| bounds[j + 3] - bounds[j])
                        .product(),
                )
            })
            .collect();
        check(
            matches.len() == 1 && selected[matches[0]] == 0,
            "Region face is ambiguous or differs from source",
        )?;
        selected[matches[0]] = *id;
    }
    check(selected.iter().all(|id| *id > 0), "Region face absent")?;
    Ok(selected)
}
fn native_scalar(v: &Value) -> Result<f64, String> {
    super::quantity::value(v, "", false, false)
}
/// v242 scripting GetFaceCenter returns numeric strings, unlike its nominal
/// typed geometry interface. Decode only finite scalars, never unit expressions.
pub fn native_point(v: &Value) -> Result<[f64; 3], String> {
    let v = a(v)?;
    check(v.len() == 3, "Native face center differs")?;
    Ok([
        native_scalar(&v[0])?,
        native_scalar(&v[1])?,
        native_scalar(&v[2])?,
    ])
}
async fn region_faces(
    c: &mut Client,
    editor: &w::Service,
    region: &str,
    bounds: [f64; 6],
) -> Result<[i64; 6], String> {
    use super::scene::call;
    let ids = call(c, editor, w::Method::GetFaceIDs, vec![json!(region)]).await?;
    let mut faces = Vec::new();
    for id in a(&ids)? {
        let id = id
            .as_i64()
            .or_else(|| id.as_str().and_then(|v| v.parse().ok()))
            .ok_or("Native face ID invalid")?;
        let center = call(c, editor, w::Method::GetFaceCenter, vec![json!(id)]).await?;
        let xyz = native_point(&center)?;
        let area = call(c, editor, w::Method::GetFaceArea, vec![json!(id)]).await?;
        faces.push((id, xyz, native_scalar(&area)?));
    }
    select_faces(bounds, &faces)
}
pub async fn construct(
    c: &mut Client,
    editor: &w::Service,
    boundary: &w::Service,
    region: &str,
    plan: &Plan,
) -> Result<(), String> {
    use super::scene::call;
    let faces = region_faces(c, editor, region, plan.exterior_mm).await?;
    for axis in 0..2 {
        call(
            c,
            boundary,
            w::Method::AssignLatticePair,
            vec![plan.pair_arguments(axis, [faces[axis], faces[axis + 3]])?],
        )
        .await?;
    }
    for port in &plan.ports {
        call(
            c,
            boundary,
            w::Method::AssignFloquetPort,
            vec![port.arguments(faces[if port.location == "top" { 5 } else { 2 }])?],
        )
        .await?;
    }
    Ok(())
}
pub async fn readback(
    c: &mut Client,
    editor: &w::Service,
    boundary: &w::Service,
    region: &str,
    plan: &Plan,
) -> Result<Value, String> {
    use super::scene::call;
    let faces = region_faces(c, editor, region, plan.exterior_mm).await?;
    let mut rows = Vec::new();
    let expected: Vec<_> = (0..2)
        .map(|axis| (plan.pair_name(axis), vec![faces[axis], faces[axis + 3]]))
        .chain(plan.ports.iter().map(|p| {
            (
                p.id.clone(),
                vec![faces[if p.location == "top" { 5 } else { 2 }]],
            )
        }))
        .collect();
    for (name, ids) in expected {
        let actual = call(
            c,
            boundary,
            w::Method::GetBoundaryAssignment,
            vec![json!(name)],
        )
        .await?;
        let parsed: Vec<_> = a(&actual)?
            .iter()
            .map(|v| {
                v.as_i64()
                    .or_else(|| v.as_str().and_then(|v| v.parse().ok()))
                    .ok_or("Native boundary assignment invalid")
            })
            .collect::<Result<_, _>>()?;
        // Pair order matters: preserving the set alone can invert its normal.
        check(
            parsed == ids,
            "Native periodic/Floquet face assignment or order differs",
        )?;
        rows.push(json!({"boundary":name,"face_ids":parsed}));
    }
    Ok(json!({"region_faces":faces,"assignments":rows,"analyze_calls":0}))
}

/// Native OO readback covers roster, type, mode count and postprocessing.
/// Lattice vectors/scan flags use the actual v242 saved-file parser below;
/// numbered TE/TM labels are configuration, not solved polarization proof.
pub fn verify_details(plan: &Plan, details: &Value) -> Result<(), String> {
    let nodes = a(&details["nodes"])?;
    let mut expected = BTreeMap::new();
    for axis in 0..2 {
        expected.insert(
            format!("Boundaries/{}", plan.pair_name(axis)),
            "Lattice Pair",
        );
    }
    for p in &plan.ports {
        expected.insert(format!("Excitations/{}", p.id), "Floquet Port");
    }
    for b in &plan.additional_boundaries {
        expected.insert(format!("Boundaries/{b}"), "Perfect E");
    }
    let get = |path: &str, key: &str| -> Result<&Value, String> {
        let node = nodes
            .iter()
            .find(|n| n["path"] == path)
            .ok_or_else(|| format!("Native periodic node {path} absent"))?;
        check(
            node["properties"][key]["status"] == "read",
            &format!("Native periodic property {path}/{key} unavailable"),
        )?;
        Ok(&node["properties"][key]["value"])
    };
    for (path, kind) in &expected {
        check(
            get(path, "Type")? == kind,
            "Native periodic boundary type differs",
        )?;
    }
    for root in ["Boundaries", "Excitations"] {
        let node = nodes
            .iter()
            .find(|v| v["path"] == root)
            .ok_or("Native periodic root absent")?;
        let actual: BTreeSet<_> = a(&node["child_names"])?
            .iter()
            .map(s)
            .collect::<Result<_, _>>()?;
        let expected: BTreeSet<_> = expected
            .keys()
            .filter_map(|p| p.strip_prefix(&format!("{root}/")))
            .collect();
        check(
            actual == expected,
            "Native periodic boundary/excitation roster differs",
        )?;
    }
    for port in &plan.ports {
        let path = format!("Excitations/{}", port.id);
        for (key, val) in [
            ("Num Modes", json!("2")),
            ("Deembed", json!(port.deembed_mm > 0.)),
            ("Renorm All Modes", json!(false)),
        ] {
            let observed = get(&path, key)?;
            check(
                if key == "Num Modes" {
                    super::quantity::count_equal(observed, 2)
                } else {
                    *observed == val
                },
                &format!("Native Floquet {key} differs"),
            )?;
        }
    }
    Ok(())
}
