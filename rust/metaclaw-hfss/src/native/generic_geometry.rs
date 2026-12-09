//! Original generic SimIR primitive and frame lowering. This module preserves
//! geometry; it does not substitute a bounding box for a curved conductor.
//! Complete analysis/settings admission is a separate transaction.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
type Result<T> = std::result::Result<T, String>;
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub simir: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Scalar {
    pub value: f64,
    pub expression: String,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    pub id: String,
    pub name: String,
    pub dimension: String,
    pub value: f64,
    pub expression: String,
}
fn parameter_unit(d: &str) -> Option<(&'static str, &'static str)> {
    Some(match d {
        "dimensionless" => ("1", ""),
        "length" => ("mm", "mm"),
        "frequency" => ("GHz", "GHz"),
        "angle" => ("deg", "deg"),
        "time" => ("ns", "ns"),
        "conductivity" => ("S/m", "S_per_meter"),
        "density" => ("kg/m^3", "kg_per_meter_cubed"),
        "electric_field" => ("V/m", "V_per_meter"),
        "impedance" => ("ohm", "ohm"),
        "power" => ("W", "W"),
        _ => return None,
    })
}
fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}
fn id(s: &str) -> Result<()> {
    if s.is_empty() || s.len() > 128 || s.trim() != s || s.chars().any(char::is_control) {
        Err("Missing or invalid bounded SimIR identifier".into())
    } else {
        Ok(())
    }
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or("Finite scalar required".into())
}
fn array(v: &Value) -> Result<&Vec<Value>> {
    v.as_array().ok_or("Array required".into())
}
fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or("String required".into())
}
fn triple(v: &Value) -> Result<&Vec<Value>> {
    let a = array(v)?;
    if a.len() != 3 {
        return Err("Exactly three coordinates required".into());
    }
    Ok(a)
}

#[derive(Debug, Clone, Default)]
pub struct Parameters(BTreeMap<String, Parameter>);
impl Parameters {
    pub fn from_simir(s: &Value) -> Result<Self> {
        let mut p = Self::default();
        let mut names = BTreeSet::new();
        let absent = json!([]);
        let rows = array(s.get("parameters").unwrap_or(&absent))?;
        if rows.len() > 4096 {
            return Err("Parameter bound exceeded".into());
        }
        for row in rows {
            let key = text(&row["id"])?;
            id(key)?;
            let name = text(&row["backend_names"]["hfss"])?;
            let dimension = text(&row["dimension"])?;
            let (unit, native_unit) =
                parameter_unit(dimension).ok_or("Unsupported parameter dimension")?;
            let value = number(&row["value"])?;
            if row["unit"] != unit || !identifier(name) || !names.insert(name.to_ascii_lowercase())
            {
                return Err("Parameter unit, native name or duplicate binding differs".into());
            }
            let parameter = Parameter {
                id: key.into(),
                name: name.into(),
                dimension: dimension.into(),
                value,
                expression: format!("{value}{native_unit}"),
            };
            if p.0.insert(key.to_lowercase(), parameter).is_some() {
                return Err("Case-insensitive parameter ID collision".into());
            }
        }
        Ok(p)
    }
    pub fn declarations(&self) -> Vec<Parameter> {
        self.0.values().cloned().collect()
    }
    pub fn scalar(&self, v: &Value, dimension: &str, unit: &str) -> Result<Scalar> {
        if let Ok(value) = number(v) {
            return Ok(Scalar {
                value,
                expression: format!("{value}{unit}"),
            });
        }
        let o = v
            .as_object()
            .ok_or("Only finite literals or declared parameter references are accepted")?;
        if o.len() != 1 {
            return Err("Arbitrary parameter expression is forbidden".into());
        }
        let name = text(&o["parameter_id"])?;
        let p = self
            .0
            .get(&name.to_lowercase())
            .ok_or("Unknown parameter reference")?;
        if p.dimension != dimension {
            return Err("Parameter dimension differs".into());
        }
        Ok(Scalar {
            value: p.value,
            expression: p.name.clone(),
        })
    }
    fn triple(&self, v: &Value, d: &str, u: &str) -> Result<[Scalar; 3]> {
        let a = triple(v)?;
        Ok([
            self.scalar(&a[0], d, u)?,
            self.scalar(&a[1], d, u)?,
            self.scalar(&a[2], d, u)?,
        ])
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum Transform {
    Scale {
        frame_id: String,
        factors: [f64; 3],
        factor_expressions: [String; 3],
    },
    Rotate {
        frame_id: String,
        axis: String,
        angle: f64,
        angle_expression: String,
        unit: String,
    },
    Move {
        frame_id: String,
        vector: [f64; 3],
        vector_expressions: [String; 3],
    },
}
impl Transform {
    pub fn apply(&self, mut p: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Scale { factors, .. } => {
                for i in 0..3 {
                    p[i] *= factors[i];
                }
            }
            Self::Move { vector, .. } => {
                for i in 0..3 {
                    p[i] += vector[i];
                }
            }
            Self::Rotate { axis, angle, .. } => {
                let (s, c) = angle.to_radians().sin_cos();
                let [x, y, z] = p;
                p = match axis.as_str() {
                    "X" => [x, y * c - z * s, y * s + z * c],
                    "Y" => [x * c + z * s, y, -x * s + z * c],
                    _ => [x * c - y * s, x * s + y * c, z],
                };
            }
        }
        p
    }
}
pub fn transform_point(mut point: [f64; 3], operations: &[Transform]) -> [f64; 3] {
    for op in operations {
        point = op.apply(point);
    }
    point
}
fn is_ref(v: &Value) -> bool {
    v.get("parameter_id").is_some()
}
pub fn frame_operations(s: &Value, frame: &str, p: &Parameters) -> Result<Vec<Transform>> {
    if s["units"]["length"] != "mm" {
        return Err(
            "Generic primitive native profile currently requires explicit mm coordinates".into(),
        );
    }
    let mut frames = BTreeMap::new();
    for f in array(&s["frames"])? {
        let name = text(&f["id"])?;
        id(name)?;
        if frames.insert(name, f).is_some() {
            return Err("Duplicate frame ID".into());
        }
    }
    if frames.len() > 4096 {
        return Err("Frame bound exceeded".into());
    }
    let mut out = vec![];
    let mut seen = BTreeSet::new();
    let mut current = Some(frame);
    while let Some(name) = current {
        if !seen.insert(name) {
            return Err("Cyclic frame parent chain".into());
        }
        let f = frames.get(name).ok_or("Missing frame")?;
        let t = &f["transform"];
        let scale = p.triple(&t["scale"], "dimensionless", "")?;
        if scale.iter().any(|v| v.value <= 0.) {
            return Err("Scale must be strictly positive".into());
        }
        if triple(&t["scale"])?.iter().any(is_ref)
            || scale.iter().any(|v| (v.value - 1.).abs() > 1e-12)
        {
            out.push(Transform::Scale {
                frame_id: name.into(),
                factors: scale.each_ref().map(|v| v.value),
                factor_expressions: scale.map(|v| v.expression),
            });
        }
        match text(&t["rotation"]["kind"])? {
            "euler_xyz" => {
                let values = p.triple(&t["rotation"]["value"], "angle", "deg")?;
                for (i, v) in values.into_iter().enumerate() {
                    if is_ref(&t["rotation"]["value"][i]) || v.value.abs() > 1e-12 {
                        out.push(Transform::Rotate {
                            frame_id: name.into(),
                            axis: ["X", "Y", "Z"][i].into(),
                            angle: v.value,
                            angle_expression: v.expression,
                            unit: "deg".into(),
                        });
                    }
                }
            }
            "quaternion" => {
                let q = array(&t["rotation"]["value"])?;
                if q.len() != 4 {
                    return Err("Quaternion coordinate count differs".into());
                }
                for (v, e) in q.iter().zip([0., 0., 0., 1.]) {
                    if (number(v)? - e).abs() > 1e-12 {
                        return Err(
                            "Original native contract admits only the identity quaternion".into(),
                        );
                    }
                }
            }
            _ => return Err("Unsupported rotation representation".into()),
        }
        let move_by = p.triple(&t["translation"], "length", "mm")?;
        if triple(&t["translation"])?.iter().any(is_ref)
            || move_by.iter().any(|v| v.value.abs() > 1e-12)
        {
            out.push(Transform::Move {
                frame_id: name.into(),
                vector: move_by.each_ref().map(|v| v.value),
                vector_expressions: move_by.map(|v| v.expression),
            });
        }
        current = match f.get("parent") {
            Some(v) if !v.is_null() => {
                let parent = text(v)?;
                id(parent)?;
                Some(parent)
            }
            _ => None,
        };
    }
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Primitive {
    Box {
        size: [Scalar; 3],
    },
    Sphere {
        radius: Scalar,
    },
    Cylinder {
        axis: String,
        radius: Scalar,
        height: Scalar,
    },
    Plane {
        orientation: String,
        width: Scalar,
        height: Scalar,
    },
}
fn positive(s: Scalar) -> Result<Scalar> {
    if s.value <= 0. {
        Err("Primitive dimension must be positive".into())
    } else {
        Ok(s)
    }
}
fn axis(v: &Value) -> Result<&'static str> {
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "x" | "+x" => Ok("X"),
            "y" | "+y" => Ok("Y"),
            "z" | "+z" => Ok("Z"),
            _ => Err("Noncardinal primitive axis".into()),
        };
    }
    if let Ok(n) = number(v) {
        return match n.trunc() {
            0. => Ok("X"),
            1. => Ok("Y"),
            2. => Ok("Z"),
            _ => Err("Primitive axis index differs".into()),
        };
    }
    let a = triple(v)?;
    let nonzero: Vec<_> = a
        .iter()
        .enumerate()
        .filter(|(_, v)| v.as_f64().unwrap_or(0.).abs() > 1e-9)
        .map(|(i, _)| i)
        .collect();
    if nonzero.len() != 1 {
        return Err("Noncardinal axis vector".into());
    }
    Ok(["X", "Y", "Z"][nonzero[0]])
}
fn divide(s: Scalar, n: f64) -> Scalar {
    Scalar {
        value: s.value / n,
        expression: format!("({})/{n}", s.expression),
    }
}
impl Primitive {
    pub fn from_geometry(g: &Value, p: &Parameters) -> Result<Self> {
        let q = &g["parameters"];
        let length = |v: &Value| positive(p.scalar(v, "length", "mm")?);
        let dims = || -> Result<[Scalar; 3]> {
            let d = p.triple(&g["bounds"], "length", "mm")?;
            for s in &d {
                if s.value <= 0. {
                    return Err("Positive bounds required".into());
                }
            }
            Ok(d)
        };
        match text(&g["kind"])? {
            "box"=>{let raw=q.get("size").filter(|v|!v.is_null()).unwrap_or(&g["bounds"]);let size=p.triple(raw,"length","mm")?;for v in &size{if v.value<=0.{return Err("Positive box lengths required".into());}}Ok(Self::Box{size})},
            "sphere"=>{let radius=length(&q["radius"]).or_else(|_| -> Result<Scalar> {let d=dims()?;let lo=d.iter().map(|v|v.value).fold(f64::INFINITY,f64::min);let hi=d.iter().map(|v|v.value).fold(0.,f64::max);if hi-lo>hi*1e-6{return Err("Sphere bounds must be isotropic".into());}Ok(divide(d[0].clone(),2.))})?;Ok(Self::Sphere{radius})},
            "cylinder"=>{let default=json!("z");let a=axis(q.get("axis").unwrap_or(&default))?;let direct=length(&q["radius"]).and_then(|r|Ok((r,length(&q["height"])?)));
                let (radius,height)=direct.or_else(|_| -> Result<(Scalar, Scalar)> {let d=dims()?;let i=match a{"X"=>0,"Y"=>1,_=>2};let radial:Vec<_>=(0..3).filter(|j|*j!=i).collect();if (d[radial[0]].value-d[radial[1]].value).abs()>d[radial[0]].value.max(d[radial[1]].value)*1e-6{return Err("Cylinder radial bounds differ".into());}Ok((divide(d[radial[0]].clone(),2.),d[i].clone()))})?;
                Ok(Self::Cylinder{axis:a.into(),radius,height})},
            "plane"=>{let orient=if let Some(raw)=q.get("orientation").or_else(||q.get("plane")) {match text(raw)?.trim().to_ascii_lowercase().replace('_',"").as_str(){"xy"|"yx"=>"XY","yz"|"zy"=>"YZ","zx"|"xz"=>"ZX",_=>return Err("Unknown plane orientation".into())}}else{let default=json!("z");match axis(q.get("normal").or_else(||q.get("axis")).unwrap_or(&default))?{"X"=>"YZ","Y"=>"ZX",_=>"XY"}};
                let direct: Result<(Scalar, Scalar)>=q["size"].as_array().filter(|v|v.len()>=2).ok_or("Plane size absent".into()).and_then(|v|Ok((length(&v[0])?,length(&v[1])?)));
                let (width,height)=direct.or_else(|_|{let b=p.triple(&g["bounds"],"length","mm")?;let (i,j)=match orient{"XY"=>(0,1),"YZ"=>(1,2),_=>(2,0)};Ok::<_,String>((positive(b[i].clone())?,positive(b[j].clone())?))})?;
                Ok(Self::Plane{orientation:orient.into(),width,height})},
            _=>Err("Generic primitive must be box, sphere, cylinder or plane; imported/shell/boolean shapes require their own contract".into()),
        }
    }
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Box { .. } => "box",
            Self::Sphere { .. } => "sphere",
            Self::Cylinder { .. } => "cylinder",
            Self::Plane { .. } => "plane",
        }
    }
    pub fn world_bounds(&self, ops: &[Transform]) -> Result<[[f64; 3]; 2]> {
        let center = transform_point([0.; 3], ops);
        let mut basis = [[0.; 3]; 3];
        for col in 0..3 {
            let mut unit = [0.; 3];
            unit[col] = 1.;
            let p = transform_point(unit, ops);
            for row in 0..3 {
                basis[row][col] = p[row] - center[row];
            }
        }
        let extents: Option<[f64; 3]> = match self {
            Self::Sphere { radius } => Some(std::array::from_fn(|r| {
                radius.value * basis[r].iter().map(|v| v * v).sum::<f64>().sqrt()
            })),
            Self::Cylinder {
                axis,
                radius,
                height,
            } => {
                let a = match axis.as_str() {
                    "X" => 0,
                    "Y" => 1,
                    _ => 2,
                };
                Some(std::array::from_fn(|r| {
                    basis[r][a].abs() * height.value / 2.
                        + radius.value
                            * (0..3)
                                .filter(|i| *i != a)
                                .map(|i| basis[r][i].powi(2))
                                .sum::<f64>()
                                .sqrt()
                }))
            }
            _ => None,
        };
        let bounds = if let Some(e) = extents {
            [
                std::array::from_fn(|i| center[i] - e[i]),
                std::array::from_fn(|i| center[i] + e[i]),
            ]
        } else {
            let half = match self {
                Self::Box { size } => size.each_ref().map(|v| v.value / 2.),
                Self::Plane {
                    orientation,
                    width,
                    height,
                } => match orientation.as_str() {
                    "XY" => [width.value / 2., height.value / 2., 0.],
                    "YZ" => [0., width.value / 2., height.value / 2.],
                    _ => [height.value / 2., 0., width.value / 2.],
                },
                _ => unreachable!(),
            };
            let mut b = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
            for bits in 0..8 {
                let p = transform_point(
                    std::array::from_fn(|i| half[i] * if bits & (1 << i) == 0 { -1. } else { 1. }),
                    ops,
                );
                for i in 0..3 {
                    b[0][i] = b[0][i].min(p[i]);
                    b[1][i] = b[1][i].max(p[i]);
                }
            }
            b
        };
        if bounds.iter().flatten().any(|v| !v.is_finite()) {
            return Err("Transformed bounds are nonfinite".into());
        }
        Ok(bounds)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub node_id: String,
    pub frame_id: String,
    pub primitive: Primitive,
    pub transform_operations: Vec<Transform>,
    pub expected_world_bounds: [[f64; 3]; 2],
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub source_simir: Value,
    pub parameters: Vec<Parameter>,
    pub nodes: Vec<Node>,
}
impl Plan {
    pub fn from_simir(s: &Value) -> Result<Self> {
        let p = Parameters::from_simir(s)?;
        let rows = array(&s["nodes"])?;
        if rows.is_empty() || rows.len() > 100_000 {
            return Err("Nonempty bounded primitive roster required".into());
        }
        if s.get("relations")
            .is_some_and(|v| v.as_array().is_none_or(|v| !v.is_empty()))
        {
            return Err("Relations require the separately implemented Boolean transaction".into());
        }
        let mut seen = BTreeSet::new();
        let mut nodes = vec![];
        let mut transforms = BTreeMap::new();
        for row in rows {
            let name = text(&row["id"])?;
            id(name)?;
            if !seen.insert(name) {
                return Err("Duplicate geometry ID".into());
            }
            let frame = row["frame"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or("world");
            if !transforms.contains_key(frame) {
                transforms.insert(frame.to_string(), frame_operations(s, frame, &p)?);
            }
            let transform_operations = transforms[frame].clone();
            let primitive = Primitive::from_geometry(&row["geometry"], &p)?;
            let expected_world_bounds = primitive.world_bounds(&transform_operations)?;
            nodes.push(Node {
                node_id: name.into(),
                frame_id: frame.into(),
                primitive,
                transform_operations,
                expected_world_bounds,
            });
        }
        Ok(Self {
            source_simir: s.clone(),
            parameters: p.declarations(),
            nodes,
        })
    }
    pub fn validate(&self) -> Result<()> {
        if Self::from_simir(&self.source_simir)? != *self {
            return Err("Geometry plan differs from its exact source".into());
        }
        Ok(())
    }
    pub fn original_projection(&self) -> Value {
        json!({"schema":"metaclaw.hfss_no_launch_geometry_contract/1.0","local_transform_order":["scale","rotate_x","rotate_y","rotate_z","move"],"hierarchy_order":"leaf_frame_then_each_parent","nodes":self.nodes.iter().map(|n|json!({"node_id":n.node_id,"geometry_kind":n.primitive.kind(),"creation_command":format!("hfss.modeler.{}",match n.primitive{Primitive::Box{..}=>"create_box",Primitive::Sphere{..}=>"create_sphere",Primitive::Cylinder{..}=>"create_cylinder",Primitive::Plane{..}=>"create_rectangle"}),"local_origin_policy":"primitive_centered_at_local_origin","frame_id":n.frame_id,"transform_operations":n.transform_operations,"expected_world_bounds":n.expected_world_bounds,"imported_cad_body_contract":null,"readback_contract":{"object_name_present":true,"all_imported_bodies_registered":false,"exact_inventory_delta_required":false,"unique_positive_native_ids_required":false,"object_type_and_material_verified":false,"each_transform_return_literal_true":true,"native_bounding_box_matches_expected":true}})).collect::<Vec<_>>(),"boolean_relations":[]})
    }
}

/// Caller binds validated source material definitions before geometry mutation.
/// Native names are explicit and one-to-one; no material or conductor defaults.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NativeBinding {
    pub node_id: String,
    pub name: String,
    pub material: String,
    pub solve_inside: bool,
}
impl Primitive {
    pub fn creation_parameters(&self) -> Value {
        fn half(s: &Scalar) -> String {
            format!("-({})/2", s.expression)
        }
        match self {
            Self::Box { size } => json!([
                "NAME:BoxParameters",
                "XPosition:=",
                half(&size[0]),
                "YPosition:=",
                half(&size[1]),
                "ZPosition:=",
                half(&size[2]),
                "XSize:=",
                size[0].expression,
                "YSize:=",
                size[1].expression,
                "ZSize:=",
                size[2].expression
            ]),
            Self::Sphere { radius } => json!([
                "NAME:SphereParameters",
                "XCenter:=",
                "0mm",
                "YCenter:=",
                "0mm",
                "ZCenter:=",
                "0mm",
                "Radius:=",
                radius.expression
            ]),
            Self::Cylinder {
                axis,
                radius,
                height,
            } => {
                let mut center = ["0mm".to_string(), "0mm".to_string(), "0mm".to_string()];
                center[match axis.as_str() {
                    "X" => 0,
                    "Y" => 1,
                    _ => 2,
                }] = half(height);
                json!([
                    "NAME:CylinderParameters",
                    "XCenter:=",
                    center[0],
                    "YCenter:=",
                    center[1],
                    "ZCenter:=",
                    center[2],
                    "Radius:=",
                    radius.expression,
                    "Height:=",
                    height.expression,
                    "WhichAxis:=",
                    axis,
                    "NumSides:=",
                    "0"
                ])
            }
            Self::Plane {
                orientation,
                width,
                height,
            } => {
                let (center, axis) = match orientation.as_str() {
                    "XY" => ([half(width), half(height), "0mm".into()], "Z"),
                    "YZ" => (["0mm".into(), half(width), half(height)], "X"),
                    _ => ([half(height), "0mm".into(), half(width)], "Y"),
                };
                json!([
                    "NAME:RectangleParameters",
                    "IsCovered:=",
                    true,
                    "XStart:=",
                    center[0],
                    "YStart:=",
                    center[1],
                    "ZStart:=",
                    center[2],
                    "Width:=",
                    width.expression,
                    "Height:=",
                    height.expression,
                    "WhichAxis:=",
                    axis
                ])
            }
        }
    }
}
fn validate_bindings(plan: &Plan, bindings: &[NativeBinding]) -> Result<()> {
    plan.validate()?;
    let expected: BTreeSet<_> = plan.nodes.iter().map(|v| v.node_id.as_str()).collect();
    let mut actual = BTreeSet::new();
    let mut names = BTreeSet::new();
    for b in bindings {
        if !identifier(&b.name)
            || !identifier(&b.material)
            || !actual.insert(b.node_id.as_str())
            || !names.insert(b.name.to_ascii_lowercase())
        {
            return Err(
                "Native geometry/material binding must be safe, unique and explicit".into(),
            );
        }
    }
    if expected != actual {
        return Err("Complete geometry material binding differs".into());
    }
    Ok(())
}
fn expected_by_group<'a>(
    plan: &Plan,
    bindings: &'a [NativeBinding],
    sheet: bool,
) -> BTreeSet<&'a str> {
    plan.nodes
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::Plane { .. }) == sheet)
        .map(|n| {
            bindings
                .iter()
                .find(|b| b.node_id == n.node_id)
                .expect("validated complete binding")
                .name
                .as_str()
        })
        .collect()
}
/// Read the exact geometry roster, assigned conductor/material representation and
/// transformed bounds. Call again after saved-project reopening for persistence.
pub async fn readback(
    c: &mut super::scripting::Client,
    editor: &super::wire::Service,
    plan: &Plan,
    bindings: &[NativeBinding],
) -> Result<Value> {
    use super::wire::{self as w, Method as M};
    validate_bindings(plan, bindings)?;
    let units: w::Text = c.call(editor, M::GetModelUnits, w::Empty {}).await?;
    if units.value != "mm" {
        return Err("Native geometry units differ".into());
    }
    for (group, expected) in [
        ("Solids", expected_by_group(plan, bindings, false)),
        ("Sheets", expected_by_group(plan, bindings, true)),
        ("Lines", BTreeSet::new()),
    ] {
        let raw = super::scene::call(c, editor, M::GetObjectsInGroup, vec![json!(group)]).await?;
        let actual: Result<BTreeSet<_>> = array(&raw)?.iter().map(text).collect();
        if actual? != expected {
            return Err(format!("Native {group} inventory differs"));
        }
    }
    let mut rows = vec![];
    let mut native_ids = BTreeSet::new();
    for n in &plan.nodes {
        let b = bindings
            .iter()
            .find(|b| b.node_id == n.node_id)
            .ok_or("Native binding absent")?;
        let raw =
            super::scene::call(c, editor, M::GetObjectBoundingBox, vec![json!(b.name)]).await?;
        let coords = array(&raw)?;
        if coords.len() != 6 {
            return Err("Native geometry bound count differs".into());
        }
        for (v, e) in coords.iter().zip(n.expected_world_bounds.iter().flatten()) {
            let x = super::quantity::value(v, "", false, false)?;
            if !x.is_finite() || (x - e).abs() > 1e-7_f64.max(e.abs() * 1e-7) {
                return Err(format!("Native geometry bounds differ for {}", n.node_id));
            }
        }
        let get = |key: &str| w::Property {
            tab: "Geometry3DAttributeTab".into(),
            server: b.name.clone(),
            property: key.into(),
        };
        let material: w::Text = c.call(editor, M::GetPropertyValue, get("Material")).await?;
        let inside: w::Text = c
            .call(editor, M::GetPropertyValue, get("Solve Inside"))
            .await?;
        if material.value.trim_matches('"') != b.material
            || inside.value.to_ascii_lowercase() != b.solve_inside.to_string()
        {
            return Err("Native material/solve-inside representation differs".into());
        }
        let native =
            super::scene::call(c, editor, M::GetObjectIDByName, vec![json!(b.name)]).await?;
        let native_id = native
            .as_i64()
            .or_else(|| {
                native
                    .as_f64()
                    .filter(|v| v.fract() == 0.)
                    .map(|v| v as i64)
            })
            .filter(|v| *v > 0)
            .ok_or("Positive native object ID required")?;
        if !native_ids.insert(native_id) {
            return Err("Native object IDs are not unique".into());
        }
        rows.push(json!({"node_id":n.node_id,"name":b.name,"native_id":native_id,"material":material.value,"solve_inside":inside.value,"bounds":raw}));
    }
    Ok(
        json!({"schema":"metaclaw.hfss.generic-primitive-readback/1","objects":rows,"complete_geometry_roster":true,"scientific_qualification":false}),
    )
}

/// Mutate only an explicitly owned, empty, standard-Modal design. The caller
/// owns project creation/save/close; errors are not retried or rolled over onto
/// another session. Existing design objects or variables refuse before mutation.
pub async fn construct_geometry(
    c: &mut super::scripting::Client,
    design: &super::wire::Service,
    editor: &super::wire::Service,
    owned_pid: u32,
    plan: &Plan,
    bindings: &[NativeBinding],
) -> Result<Value> {
    use super::scripting::Positional;
    use super::wire::{self as w, Method as M};
    validate_bindings(plan, bindings)?;
    let pid: w::Integer = c.call(&w::desktop(), M::GetProcessId, w::Empty {}).await?;
    if owned_pid == 0
        || pid.value != i32::try_from(owned_pid).map_err(|_| "PID outside native range")?
    {
        return Err("Geometry endpoint differs from owned desktop".into());
    }
    let busy: w::Boolean = c
        .call(&w::desktop(), M::AreThereSimulationsRunning, w::Empty {})
        .await?;
    if busy.value {
        return Err("Geometry construction requires an idle owned desktop".into());
    }
    super::read_constructed_modal(c, design).await?;
    for group in ["Solids", "Sheets", "Lines"] {
        let v = super::scene::call(c, editor, M::GetObjectsInGroup, vec![json!(group)]).await?;
        if !array(&v)?.is_empty() {
            return Err("Generic constructor requires an empty owned design".into());
        }
    }
    let vars = super::scene::call(c, design, M::GetVariables, vec![]).await?;
    if !array(&vars)?.is_empty() {
        return Err("Generic constructor will not overwrite existing design variables".into());
    }
    let mut parameter_rows = vec![];
    for p in &plan.parameters {
        let args = json!([
            "NAME:AllTabs",
            [
                "NAME:LocalVariableTab",
                ["NAME:PropServers", "LocalVariables"],
                [
                    "NAME:NewProps",
                    [
                        format!("NAME:{}", p.name),
                        "PropType:=",
                        "VariableProp",
                        "UserDef:=",
                        true,
                        "Value:=",
                        p.expression
                    ]
                ]
            ]
        ]);
        let _: w::Returned = c
            .call(design, M::ChangeProperty, Positional(vec![args]))
            .await?;
        let read: w::Text = c
            .call(design, M::GetVariableValue, w::text(&p.name))
            .await?;
        if !super::quantity::literal_equal(&read.value, &p.expression, true) {
            return Err("Native parameter expression differs".into());
        }
        parameter_rows
            .push(json!({"parameter_id":p.id,"native_name":p.name,"expression":read.value}));
    }
    let _: w::Returned = c
        .call(
            editor,
            M::SetModelUnits,
            Positional(vec![json!([
                "NAME:Units Parameter",
                "Units:=",
                "mm",
                "Rescale:=",
                false
            ])]),
        )
        .await?;
    for node in &plan.nodes {
        let b = bindings
            .iter()
            .find(|b| b.node_id == node.node_id)
            .ok_or("Native binding absent")?;
        let method = match node.primitive {
            Primitive::Box { .. } => M::CreateBox,
            Primitive::Sphere { .. } => M::CreateSphere,
            Primitive::Cylinder { .. } => M::CreateCylinder,
            Primitive::Plane { .. } => M::CreateRectangle,
        };
        let attrs = json!([
            "NAME:Attributes",
            "Name:=",
            b.name,
            "Flags:=",
            "",
            "MaterialValue:=",
            format!("\"{}\"", b.material),
            "SolveInside:=",
            b.solve_inside
        ]);
        let actual: w::Text = c
            .call(
                editor,
                method,
                Positional(vec![node.primitive.creation_parameters(), attrs]),
            )
            .await?;
        if actual.value != b.name {
            return Err("Native created object name differs".into());
        }
        for operation in &node.transform_operations {
            let selection = json!([
                "NAME:Selections",
                "Selections:=",
                b.name,
                "NewPartsModelFlag:=",
                "Model"
            ]);
            let (method, params) = match operation {
                Transform::Scale {
                    factor_expressions: f,
                    ..
                } => (
                    M::Scale,
                    json!([
                        "NAME:ScaleParameters",
                        "ScaleX:=",
                        f[0],
                        "ScaleY:=",
                        f[1],
                        "ScaleZ:=",
                        f[2]
                    ]),
                ),
                Transform::Rotate {
                    axis,
                    angle_expression,
                    ..
                } => (
                    M::Rotate,
                    json!([
                        "NAME:RotateParameters",
                        "RotateAxis:=",
                        axis,
                        "RotateAngle:=",
                        angle_expression
                    ]),
                ),
                Transform::Move {
                    vector_expressions: v,
                    ..
                } => (
                    M::Move,
                    json!([
                        "NAME:TranslateParameters",
                        "TranslateVectorX:=",
                        v[0],
                        "TranslateVectorY:=",
                        v[1],
                        "TranslateVectorZ:=",
                        v[2]
                    ]),
                ),
            };
            let ack = super::scene::call(c, editor, method, vec![selection, params]).await?;
            if !ack.is_null() && ack != true {
                return Err(
                    "Native transform acknowledgement differs; uncertain operation is not retried"
                        .into(),
                );
            }
        }
    }
    let mut result = readback(c, editor, plan, bindings).await?;
    result["parameters"] = json!(parameter_rows);
    result["native_analyze_calls"] = json!(0);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source(kind: &str, parameters: Value) -> Value {
        json!({"units":{"length":"mm"},"parameters":[],"relations":[],"frames":[{"id":"world","parent":null,"transform":{"translation":[0,0,0],"scale":[1,1,1],"rotation":{"kind":"quaternion","value":[0,0,0,1]}}}],"nodes":[{"id":"Object1","frame":"world","geometry":{"kind":kind,"parameters":parameters}}]})
    }
    #[test]
    fn curved_shapes_stay_curved_and_axis_plane_order_is_exact() {
        let s = Plan::from_simir(&source("sphere", json!({"radius":2}))).unwrap();
        assert_eq!(s.nodes[0].expected_world_bounds, [[-2.; 3], [2.; 3]]);
        assert!(matches!(s.nodes[0].primitive, Primitive::Sphere { .. }));
        let c = Plan::from_simir(&source(
            "cylinder",
            json!({"axis":"+x","radius":2,"height":6}),
        ))
        .unwrap();
        assert_eq!(
            c.nodes[0].expected_world_bounds,
            [[-3., -2., -2.], [3., 2., 2.]]
        );
        let p =
            Plan::from_simir(&source("plane", json!({"orientation":"zx","size":[4,6]}))).unwrap();
        assert_eq!(
            p.nodes[0].expected_world_bounds,
            [[-3., 0., -2.], [3., 0., 2.]]
        );
        assert_eq!(p.nodes[0].primitive.creation_parameters()[10], "4mm");
    }
    #[test]
    fn hierarchical_scale_rotate_translate_matches_physical_order() {
        let mut s = source("box", json!({"size":[2,4,6]}));
        s["frames"][0]["transform"]["translation"] = json!([10, 0, 0]);
        s["frames"].as_array_mut().unwrap().push(json!({"id":"local","parent":"world","transform":{"translation":[1,2,3],"scale":[2,1,1],"rotation":{"kind":"euler_xyz","value":[0,0,90]}}}));
        s["nodes"][0]["frame"] = json!("local");
        let p = Plan::from_simir(&s).unwrap();
        assert_eq!(p.nodes[0].transform_operations.len(), 4);
        let b = p.nodes[0].expected_world_bounds;
        for (a, e) in b.into_iter().flatten().zip([9., 0., 0., 13., 4., 6.]) {
            assert!((a - e).abs() < 1e-12);
        }
        let mut drift = p.clone();
        drift.nodes[0].expected_world_bounds[0][0] += 1.;
        assert!(drift.validate().is_err());
    }
    #[test]
    fn references_preserve_names_dimensions_and_reject_expressions() {
        let mut s = source("box", json!({"size":[{"parameter_id":"w"},2,3]}));
        s["parameters"] = json!([{"id":"W","backend_names":{"hfss":"Width"},"dimension":"length","unit":"mm","value":4}]);
        let p = Plan::from_simir(&s).unwrap();
        assert_eq!(p.parameters[0].expression, "4mm");
        assert_eq!(p.nodes[0].primitive.creation_parameters()[8], "Width");
        s["parameters"][0]["dimension"] = json!("angle");
        s["parameters"][0]["unit"] = json!("deg");
        assert!(Plan::from_simir(&s).is_err());
        let mut s = source("sphere", json!({"radius":"1+1"}));
        assert!(Plan::from_simir(&s).is_err());
        s["nodes"][0]["geometry"]["parameters"]["radius"] = json!(true);
        assert!(Plan::from_simir(&s).is_err());
    }
    #[test]
    fn ambiguous_geometry_and_transform_inputs_fail_closed() {
        for kind in ["imported_asset", "mesh", "shell", "unknown"] {
            assert!(Plan::from_simir(&source(kind, json!({}))).is_err());
        }
        let s = source("box", json!({"size":[1,2,3]}));
        let mut c = s.clone();
        c["frames"][0]["parent"] = json!("world");
        assert!(Plan::from_simir(&c).is_err());
        c = s.clone();
        c["frames"][0]["transform"]["scale"] = json!([-1, 1, 1]);
        assert!(Plan::from_simir(&c).is_err());
        c = s.clone();
        c["frames"][0]["transform"]["rotation"]["value"] = json!([0, 0, 1, 0]);
        assert!(Plan::from_simir(&c).is_err());
        c = s.clone();
        c["units"]["length"] = json!("m");
        assert!(Plan::from_simir(&c).is_err());
        c = s;
        c["relations"] = json!([{"kind":"union"}]);
        assert!(Plan::from_simir(&c).is_err());
    }
}
