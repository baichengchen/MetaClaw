//! Six explicit outward Cartesian native surface integrals. These are
//! independent radiation measurements, never conservation remainders. The
//! caller owns a verified vacuum exterior, source and disposable native session.
use super::{
    power,
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::BTreeSet, path::Path};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub region: String,
    /// Native mm order: xmin,ymin,zmin,xmax,ymax,zmax.
    pub bounds_mm: [f64; 6],
    pub solution: String,
    pub frequency_hz: f64,
    pub filename_prefix: String,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub native_id: i32,
    pub vertices_mm: [[f64; 3]; 4],
    pub center_mm: [f64; 3],
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectedFace {
    pub geometry: Face,
    pub axis: usize,
    pub side: usize,
    pub name: String,
}
impl Request {
    pub fn validate(&self) -> Result<(), String> {
        power::Integral {
            kind: power::Kind::NativeNormalFlux,
            object: self.region.clone(),
            solution: self.solution.clone(),
            frequency_hz: self.frequency_hz,
        }
        .validate()?;
        if self.bounds_mm.iter().any(|v| !v.is_finite())
            || (0..3).any(|a| self.bounds_mm[a] >= self.bounds_mm[a + 3])
            || self.filename_prefix.len() > 32
            || !self
                .filename_prefix
                .bytes()
                .all(|v| v.is_ascii_alphanumeric() || matches!(v, b'_' | b'-'))
        {
            return Err(
                "Explicit finite axis-aligned outer bounds and bounded filename prefix required"
                    .into(),
            );
        }
        Ok(())
    }
    pub fn classify(&self, faces: &[Face]) -> Result<Vec<SelectedFace>, String> {
        self.validate()?;
        if faces.len() != 6 {
            return Err("Six actual native faces required".into());
        }
        let mut ids = BTreeSet::new();
        let mut sides = BTreeSet::new();
        let mut out = vec![];
        for face in faces {
            if face.native_id <= 0
                || !ids.insert(face.native_id)
                || face
                    .vertices_mm
                    .iter()
                    .flatten()
                    .chain(&face.center_mm)
                    .any(|v| !v.is_finite())
            {
                return Err("Native face identity/coordinates invalid".into());
            }
            let matches = (0..3)
                .flat_map(|a| (0..2).map(move |s| (a, s)))
                .filter(|&(a, s)| {
                    face.vertices_mm
                        .iter()
                        .all(|p| (p[a] - self.bounds_mm[a + 3 * s]).abs() <= 1e-8)
                })
                .collect::<Vec<_>>();
            if matches.len() != 1 || !sides.insert(matches[0]) {
                return Err("Ambiguous or repeated exterior face".into());
            }
            let (axis, side) = matches[0];
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            let mut corners = BTreeSet::new();
            for p in face.vertices_mm {
                let side_for = |a: usize| -> Result<usize, String> {
                    let sides = (0..2)
                        .filter(|s| (p[a] - self.bounds_mm[a + 3 * s]).abs() <= 1e-8)
                        .collect::<Vec<_>>();
                    if sides.len() != 1 {
                        return Err("Face vertex differs from explicit box corner".into());
                    }
                    Ok(sides[0])
                };
                if !corners.insert((side_for(u)?, side_for(v)?)) {
                    return Err("Repeated exterior vertex".into());
                }
            }
            for a in 0..3 {
                let expected = if a == axis {
                    self.bounds_mm[a + 3 * side]
                } else {
                    (self.bounds_mm[a] + self.bounds_mm[a + 3]) / 2.
                };
                if (face.center_mm[a] - expected).abs() > 1e-8 {
                    return Err("Native face center differs from measured box".into());
                }
            }
            out.push(SelectedFace {
                geometry: face.clone(),
                axis,
                side,
                name: format!("MC_OuterFlux_{axis}_{side}"),
            });
        }
        Ok(out)
    }
}
pub fn create_arguments(face: &SelectedFace) -> Value {
    json!([
        [
            "NAME:GeometryEntityListParameters",
            "EntityType:=",
            "Face",
            "EntityList:=",
            [face.geometry.native_id]
        ],
        ["NAME:Attributes", "Name:=", face.name]
    ])
}
fn scalar(v: &Value) -> Result<f64, String> {
    super::quantity::value(v, "", false, false)
}
fn id(v: &Value) -> Result<i32, String> {
    let n = scalar(v)?;
    if n.fract() != 0. || n <= 0. || n > i32::MAX as f64 {
        return Err("Native face/vertex ID invalid".into());
    }
    Ok(n as i32)
}
async fn array(
    c: &mut Client,
    s: &w::Service,
    m: w::Method,
    args: Vec<Value>,
) -> Result<Value, String> {
    let v: w::Returned = c.call(s, m, Positional(args)).await?;
    v.array()
}
async fn objects(c: &mut Client, editor: &w::Service) -> Result<Vec<String>, String> {
    let mut names = vec![];
    for group in ["Solids", "Sheets", "Lines", "Unclassified"] {
        let v = array(c, editor, w::Method::GetObjectsInGroup, vec![json!(group)]).await?;
        for name in v.as_array().ok_or("Object roster absent")? {
            names.push(
                name.as_str()
                    .ok_or("Native object name invalid")?
                    .to_owned(),
            );
        }
    }
    names.sort();
    if names.windows(2).any(|v| v[0] == v[1]) {
        return Err("Duplicate native object roster".into());
    }
    Ok(names)
}
pub async fn read_faces(
    c: &mut Client,
    editor: &w::Service,
    request: &Request,
) -> Result<Vec<SelectedFace>, String> {
    request.validate()?;
    let ids = array(
        c,
        editor,
        w::Method::GetFaceIDs,
        vec![json!(request.region)],
    )
    .await?;
    let ids = ids.as_array().ok_or("Native face IDs absent")?;
    if ids.len() != 6 {
        return Err("Native exterior is not six-faced".into());
    }
    let mut faces = vec![];
    for raw in ids {
        let face = id(raw)?;
        let vertices = array(
            c,
            editor,
            w::Method::GetVertexIDsFromFace,
            vec![json!(face)],
        )
        .await?;
        let vertices = vertices.as_array().ok_or("Face vertex IDs absent")?;
        if vertices.len() != 4 {
            return Err("Native exterior face must have four vertices".into());
        }
        let mut points = [[0.; 3]; 4];
        for (i, v) in vertices.iter().enumerate() {
            let point = array(c, editor, w::Method::GetVertexPosition, vec![json!(id(v)?)]).await?;
            let point = point.as_array().ok_or("Vertex coordinates absent")?;
            if point.len() != 3 {
                return Err("Native vertex dimension differs".into());
            }
            for a in 0..3 {
                points[i][a] = scalar(&point[a])?;
            }
        }
        let center = array(c, editor, w::Method::GetFaceCenter, vec![json!(face)]).await?;
        let center = center.as_array().ok_or("Face center absent")?;
        if center.len() != 3 {
            return Err("Native face center dimension differs".into());
        }
        faces.push(Face {
            native_id: face,
            vertices_mm: points,
            center_mm: [
                scalar(&center[0])?,
                scalar(&center[1])?,
                scalar(&center[2])?,
            ],
        });
    }
    request.classify(&faces)
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceRecord {
    pub face: SelectedFace,
    pub cartesian: power::Record,
    pub native_normal: power::Record,
    pub selection_removed: bool,
}
pub fn totals(request: &Request, root: &Path, records: &[FaceRecord]) -> Result<Value, String> {
    let geometry = records
        .iter()
        .map(|r| r.face.geometry.clone())
        .collect::<Vec<_>>();
    let expected = request.classify(&geometry)?;
    let mut signed = 0.;
    let mut normal = 0.;
    for (r, face) in records.iter().zip(expected) {
        if json!(r.face) != json!(face) || !r.selection_removed {
            return Err("Face orientation or explicit selection cleanup differs".into());
        }
        for (kind, suffix, record) in [
            (
                power::Kind::CartesianFlux { axis: face.axis },
                "cartesian",
                &r.cartesian,
            ),
            (
                power::Kind::NativeNormalFlux,
                "native-normal",
                &r.native_normal,
            ),
        ] {
            let spec = power::Integral {
                kind,
                object: face.name.clone(),
                solution: request.solution.clone(),
                frequency_hz: request.frequency_hz,
            };
            let path = root.join(format!(
                "{}{}-{suffix}.fld",
                request.filename_prefix, face.name
            ));
            if spec.record(record.value_w, &path)? != *record {
                return Err("Native face integral source/frequency/raw path differs".into());
            }
        }
        signed += (2. * face.side as f64 - 1.) * r.cartesian.value_w;
        normal += r.native_normal.value_w;
    }
    if !signed.is_finite() || !normal.is_finite() {
        return Err("Native face integral overflow".into());
    }
    Ok(
        json!({"signed_cartesian_sum_w":signed,"native_normal_sum_w":normal,"geometry_modified":false,"qualified":false}),
    )
}
pub async fn export(
    c: &mut Client,
    editor: &w::Service,
    calc: &w::Service,
    root: &Path,
    request: &Request,
) -> Result<Value, String> {
    request.validate()?;
    super::reject_links(root)?;
    if !root.is_absolute() || !root.is_dir() {
        return Err("Owned existing face-output directory required".into());
    }
    let faces = read_faces(c, editor, request).await?;
    let before = objects(c, editor).await?;
    // Admit the complete list of fresh output names and list collisions first.
    for face in &faces {
        let found: w::Integer = c
            .call(
                editor,
                w::Method::GetEntityListIDByName,
                w::text(&face.name),
            )
            .await?;
        if found.value >= 0 {
            return Err("Owned face selection name already exists".into());
        }
        for suffix in ["cartesian", "native-normal"] {
            if root
                .join(format!(
                    "{}{}-{suffix}.fld",
                    request.filename_prefix, face.name
                ))
                .exists()
            {
                return Err("Face output already exists; no overwrite".into());
            }
        }
    }
    let mut records = vec![];
    for face in faces {
        let args = create_arguments(&face);
        let created: w::Text = c
            .call(
                editor,
                w::Method::CreateEntityList,
                Positional(args.as_array().expect("created").clone()),
            )
            .await?;
        if created.value != face.name {
            return Err("New face selection name differs; ownership ambiguous".into());
        }
        let operation = async {
            let bound: w::Integer = c
                .call(
                    editor,
                    w::Method::GetEntityListIDByName,
                    w::text(&face.name),
                )
                .await?;
            if bound.value < 0 {
                return Err("Native selection creation readback absent".into());
            }
            let mut results = vec![];
            for (kind, suffix) in [
                (power::Kind::CartesianFlux { axis: face.axis }, "cartesian"),
                (power::Kind::NativeNormalFlux, "native-normal"),
            ] {
                let spec = power::Integral {
                    kind,
                    object: face.name.clone(),
                    solution: request.solution.clone(),
                    frequency_hz: request.frequency_hz,
                };
                results.push(
                    power::export(
                        c,
                        calc,
                        &root.join(format!(
                            "{}{}-{suffix}.fld",
                            request.filename_prefix, face.name
                        )),
                        &spec,
                    )
                    .await?,
                );
            }
            Ok::<Vec<power::Record>, String>(results)
        }
        .await;
        // Always attempt deletion of the exact list this call created, even
        // when export fails. No arbitrary object/name is deleted.
        let cleanup = async {
            c.call::<_, w::Empty>(
                editor,
                w::Method::Delete,
                Positional(vec![json!(["NAME:Selections", "Selections:=", face.name])]),
            )
            .await?;
            let left: w::Integer = c
                .call(
                    editor,
                    w::Method::GetEntityListIDByName,
                    w::text(&face.name),
                )
                .await?;
            if left.value >= 0 {
                return Err("Owned native face selection remains".into());
            }
            Ok::<(), String>(())
        }
        .await;
        let results = match (operation, cleanup) {
            (Ok(v), Ok(())) => v,
            (Err(e), Ok(())) => return Err(e),
            (r, Err(e)) => {
                return Err(format!(
                    "Face result: {}; explicit selection cleanup failed: {e}",
                    r.err().unwrap_or_else(|| "exported".into())
                ));
            }
        };
        records.push(FaceRecord {
            face,
            cartesian: results[0].clone(),
            native_normal: results[1].clone(),
            selection_removed: true,
        });
    }
    let after = objects(c, editor).await?;
    if after != before {
        return Err("Power face export changed native geometry roster".into());
    }
    let totals = totals(request, root, &records)?;
    let result = json!({"schema":"metaclaw.hfss.outer-face-power/1","request":request,"faces":records,"totals":totals,"objects_before":before,"objects_after":after,"all_owned_selections_removed":true,"scientific_qualification":false});
    metaclaw_runtime::atomic_json_new(
        &root.join(format!("{}OUTER_FACE_POWER.json", request.filename_prefix)),
        &result,
    )
    .map_err(|e| e.to_string())?;
    Ok(result)
}
