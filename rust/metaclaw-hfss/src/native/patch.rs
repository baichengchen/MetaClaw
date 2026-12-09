//! Native construction of the retained finite-copper patch SimIR subset.
//! All lowering happens before AEDT launch. No Analyze method is exposed.
use super::{
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

pub mod readback;

pub const SCHEMA: &str = "metaclaw.hfss.rust-native-patch-preparation/1";
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preparation {
    pub schema: String,
    pub run_root: PathBuf,
    pub project_name: String,
    pub design_name: String,
    /// Unmodified existing SimIR, including physical request and output roster.
    pub simir: Value,
}
#[derive(Debug, Clone, Serialize)]
pub struct Body {
    pub name: String,
    pub bounds_mm: [f64; 6],
    pub copper: bool,
    pub material: String,
    pub max_length_mm: f64,
}
#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub candidate: String,
    pub bodies: Vec<Body>,
    pub copper_components: Vec<Vec<usize>>,
    pub port_bounds_mm: [f64; 6],
    pub integration_line_mm: [[f64; 3]; 2],
    pub exterior_mm: [f64; 6],
    pub setup_policy: Value,
    pub simir_preserved: bool,
    pub analyze_calls: u32,
}
fn require(ok: bool, msg: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("Patch construction: {msg}"))
    }
}
fn arr(v: &Value) -> Result<&Vec<Value>, String> {
    v.as_array().ok_or("Required array absent".into())
}
fn text(v: &Value) -> Result<&str, String> {
    v.as_str().ok_or("Required string absent".into())
}
fn number(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or("Finite number required".into())
}
fn native_number(v: &Value) -> Result<f64, String> {
    if let Some(s) = v.as_str() {
        s.parse::<f64>()
            .ok()
            .filter(|x| x.is_finite())
            .ok_or("Invalid native numeric string".into())
    } else {
        number(v)
    }
}
pub fn assignment_matches(actual: &Value, object: &Value, faces: &Value) -> Result<bool, String> {
    let mut values = arr(actual)?
        .iter()
        .map(native_number)
        .collect::<Result<Vec<_>, _>>()?;
    let mut native_faces = arr(faces)?
        .iter()
        .map(native_number)
        .collect::<Result<Vec<_>, _>>()?;
    require(
        !values.is_empty() && values.iter().all(|v| *v > 0. && v.fract() == 0.),
        "Invalid native assignment IDs",
    )?;
    values.sort_by(f64::total_cmp);
    native_faces.sort_by(f64::total_cmp);
    require(
        !values.windows(2).any(|pair| pair[0] == pair[1]),
        "Duplicate native assignment IDs",
    )?;
    Ok(values == vec![native_number(object)?] || values == native_faces)
}
fn vector<const N: usize>(v: &Value) -> Result<[f64; N], String> {
    let a = arr(v)?;
    require(a.len() == N, "Coordinate count differs")?;
    let mut r = [0.; N];
    for (i, x) in a.iter().enumerate() {
        r[i] = number(x)?;
    }
    Ok(r)
}
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-10
}
fn size(b: [f64; 6]) -> [f64; 3] {
    [b[1] - b[0], b[3] - b[2], b[5] - b[4]]
}
fn volume(b: [f64; 6]) -> f64 {
    size(b).iter().product()
}
fn face_contact(a: [f64; 6], b: [f64; 6]) -> bool {
    let d: Vec<_> = (0..3)
        .map(|k| a[2 * k + 1].min(b[2 * k + 1]) - a[2 * k].max(b[2 * k]))
        .collect();
    d.iter().all(|x| *x >= -1e-10) && d.iter().filter(|x| x.abs() <= 1e-10).count() == 1
}
fn scalar(material: &Value, key: &str) -> Result<f64, String> {
    require(
        material["domains"]["em"][key]["kind"] == "constant",
        "Only explicit constant materials are supported",
    )?;
    number(&material["domains"]["em"][key]["value"])
}
impl Preparation {
    pub fn validate(&self) -> Result<(), String> {
        self.plan().map(|_| ())
    }
    pub fn project_path(&self) -> PathBuf {
        self.run_root.join(format!("{}.aedt", self.project_name))
    }
    pub fn plan(&self) -> Result<Plan, String> {
        require(self.schema == SCHEMA, "Unsupported schema")?;
        // Reuse common create-only path/name/native Windows budget validation.
        super::Preparation {
            schema: super::PREPARATION_SCHEMA.into(),
            run_root: self.run_root.clone(),
            project_name: self.project_name.clone(),
            design_name: self.design_name.clone(),
            solution_type: "DrivenModal".into(),
            objects: vec![super::BoxSpec {
                name: "Preflight".into(),
                origin_m: [0.; 3],
                size_m: [0.001; 3],
                material: "vacuum".into(),
                solve_inside: true,
            }],
        }
        .validate()?;
        let s = &self.simir;
        require(
            s["schema"] == json!({"name":"metaclaw.simir","version":"0.1"})
                && s["units"]["length"] == "mm",
            "Existing millimetre SimIR required",
        )?;
        require(
            arr(&s["relations"])?.is_empty() && arr(&s["sensors"])?.is_empty(),
            "Relations/sensors outside this construction subset",
        )?;
        let req = &s["metadata"]["canonical_design"]["request"];
        require(
            s["metadata"]["canonical_design"]["kind"] == "antenna_scene",
            "Antenna scene required",
        )?;
        let scene = &req["scene"];
        require(
            scene["schema"] == "metaclaw.antenna-scene/1"
                && scene["units"] == "m"
                && scene["frequencies_hz"] == json!([60e9]),
            "Frozen 60 GHz SI scene required",
        )?;
        let candidate = text(&req["candidate"]["id"])?;
        require(
            matches!(candidate, "D0" | "C01" | "C07" | "C03" | "C12" | "C18"),
            "Only the six retained patch designs are admitted",
        )?;
        let n = &req["hfss_numerics"];
        require(
            n["conductor_model"] == "surface_impedance"
                && n["copper_union"] == "face_connected_v1"
                && n["linear_solver"] == "direct",
            "Finite surface copper, connected union and direct native setup required",
        )?;
        require(
            s["metadata"]["antenna_finite_conductivity"]["representation"] == "surface_impedance",
            "Copper representation mismatch",
        )?;
        let samples = &n["field_samples"];
        require(
            samples["normalization"] == "one_watt_incident_phase_zero"
                && samples["frequencies_hz"] == json!([60e9])
                && arr(&samples["points_m"])?.len() == 5038,
            "Complete frozen 5038-point output contract required",
        )?;
        for key in ["point_ids", "region_ids", "weights_m2"] {
            require(
                arr(&samples[key])?.len() == 5038,
                "Frozen output roster lengths differ",
            )?;
        }
        require(
            samples["phasor"] == "exp(+jwt)",
            "Frozen phasor convention differs",
        )?;
        for point in arr(&samples["points_m"])? {
            let p = vector::<3>(point)?;
            require(
                p.iter().all(|v| v.abs() < 0.02),
                "Invalid physical output coordinate",
            )?;
        }
        for weight in arr(&samples["weights_m2"])? {
            require(number(weight)? > 0., "Invalid physical output weight")?;
        }
        require(
            arr(&samples["region_ids"])?
                .iter()
                .all(|v| matches!(v.as_str(), Some("air_near" | "air_far" | "substrate_mid"))),
            "Unknown physical output region",
        )?;
        let frames: BTreeMap<_, _> = arr(&s["frames"])?
            .iter()
            .map(|v| Ok((text(&v["id"])?, v)))
            .collect::<Result<_, String>>()?;
        require(frames.len() == arr(&s["frames"])?.len(), "Duplicate frames")?;
        require(frames.get("world").is_some_and(|v|v["parent"].is_null()&&v["transform"]==json!({"translation":[0.,0.,0.],"rotation":{"kind":"euler_xyz","value":[0.,0.,0.]},"scale":[1.,1.,1.]})),"World frame must remain identity")?;
        let mats: BTreeMap<_, _> = arr(&s["materials"])?
            .iter()
            .map(|v| Ok((text(&v["id"])?, v)))
            .collect::<Result<_, String>>()?;
        let nodes = arr(&s["nodes"])?;
        require(
            nodes.len() == arr(&scene["conductors"])?.len() + arr(&scene["dielectrics"])?.len() + 1
                && arr(&scene["conductors"])?
                    .iter()
                    .all(|v| v["role"] == "fixed")
                && arr(&req["candidate"]["conductor_ids"])?.is_empty(),
            "Exact explicit retained physical body roster required",
        )?;
        for (key, length) in [
            ("global_length_m", 0.00025),
            ("copper_length_m", 0.0001),
            ("port_length_m", 0.00005),
        ] {
            require(number(&n[key])? == length, "Source numerical mesh differs")?;
        }
        require(
            (4..=512).contains(&nodes.len()),
            "Bounded patch node count required",
        )?;
        let study = arr(&s["studies"])?.first().ok_or("Missing study")?;
        require(
            arr(&s["studies"])?.len() == 1
                && study["id"] == "study_design"
                && study["kind"] == "fem_frequency_domain"
                && study["frequency"] == json!({"unit":"GHz","value":60.0}),
            "One explicit 60 GHz study required",
        )?;
        require(
            study["sweeps"]
                == json!([{"frequencies":[{"unit":"Hz","value":60e9}],"name":"DesignSweep","save_fields":true,"save_rad_fields":true,"sweep_type":"Discrete"}]),
            "Frozen discrete sweep differs",
        )?;
        let mesh: BTreeMap<_, _> = arr(&study["mesh"]["local_refinements"])?
            .iter()
            .map(|v| Ok((text(&v["target"])?, v)))
            .collect::<Result<_, String>>()?;
        require(
            mesh.len() == nodes.len(),
            "Every source node needs one mesh operation",
        )?;
        let setup = &req["hfss_setup"];
        let policy = &study["solver_hints"]["evidence_policy"];
        require(
            setup["adaptive_frequency_hz"] == json!(60e9),
            "Adaptive frequency differs",
        )?;
        for k in [
            "basis_order",
            "max_delta_s",
            "maximum_passes",
            "minimum_passes",
            "minimum_converged_passes",
            "percent_refinement",
        ] {
            require(setup[k] == policy[k], "Lowered and source setup differ")?;
        }
        require(
            setup["basis_order"] == 1
                && number(&setup["max_delta_s"])? == 0.02
                && setup["maximum_passes"] == 5
                && setup["minimum_passes"] == 5
                && setup["minimum_converged_passes"] == 2
                && setup["percent_refinement"] == 30,
            "Retained production setup tuple differs",
        )?;
        let mut bodies = vec![];
        let mut names = BTreeSet::new();
        let mut port_bounds = None;
        for node in nodes {
            let id = text(&node["id"])?;
            require(
                super::name(id) && names.insert(id),
                "Duplicate/invalid node name",
            )?;
            let f = frames.get(text(&node["frame"])?).ok_or("Missing frame")?;
            require(
                f["parent"] == "world"
                    && f["transform"]["rotation"] == json!({"kind":"euler_xyz","value":[0.,0.,0.]})
                    && f["transform"]["scale"] == json!([1., 1., 1.]),
                "Only explicit unrotated patch frames supported",
            )?;
            let center = vector::<3>(&f["transform"]["translation"])?;
            if id == "port_aperture" {
                require(
                    node["geometry"]["kind"] == "plane"
                        && node["geometry"]["parameters"]["orientation"] == "ZX"
                        && arr(&node["material_slots"])?.is_empty(),
                    "Fixed ZX port sheet required",
                )?;
                let z_x = vector::<2>(&node["geometry"]["parameters"]["size"])?;
                port_bounds = Some([
                    center[0] - z_x[1] / 2.,
                    center[0] + z_x[1] / 2.,
                    center[1],
                    center[1],
                    center[2] - z_x[0] / 2.,
                    center[2] + z_x[0] / 2.,
                ]);
                continue;
            }
            require(
                node["geometry"]["kind"] == "box",
                "Only exact rectilinear solids supported",
            )?;
            let dims = vector::<3>(&node["geometry"]["parameters"]["size"])?;
            require(
                dims.iter().all(|d| *d > 0. && *d < 20.),
                "Invalid dimensions",
            )?;
            let b = [
                center[0] - dims[0] / 2.,
                center[0] + dims[0] / 2.,
                center[1] - dims[1] / 2.,
                center[1] + dims[1] / 2.,
                center[2] - dims[2] / 2.,
                center[2] + dims[2] / 2.,
            ];
            let copper = id.starts_with("conductor_");
            let index = id
                .strip_prefix(if copper { "conductor_" } else { "dielectric_" })
                .ok_or("Unknown physical node")?
                .parse::<usize>()
                .map_err(|_| "Invalid body index")?;
            let source = arr(&scene[if copper { "conductors" } else { "dielectrics" }])?
                .get(index)
                .ok_or("Missing corresponding physical body")?;
            let physical_material = arr(&scene["materials"])?
                .iter()
                .find(|m| m["id"] == source["material_id"])
                .ok_or("Physical material absent")?;
            require(
                physical_material["epsilon_r"] == json!(if copper { 1. } else { 2.57 })
                    && physical_material["mu_r"] == json!(1.)
                    && physical_material["loss"]
                        == if copper {
                            json!({"kind":"conductivity","sigma_s_m":58e6})
                        } else {
                            json!({"kind":"loss_tangent","tan_delta":0.015})
                        },
                "Physical material law differs from frozen contract",
            )?;
            let physical = vector::<6>(&source["bounds_m"])?;
            require(
                b.iter().zip(physical).all(|(a, b)| close(*a, b * 1000.)),
                "SimIR geometry differs from physical scene",
            )?;
            if copper {
                require(
                    close(dims[2], 0.018),
                    "Copper must retain 18 micrometre thickness",
                )?;
            }
            let slots = arr(&node["material_slots"])?;
            require(
                slots.len() == 1 && slots[0]["slot"] == "body",
                "One material assignment required",
            )?;
            let material = text(&slots[0]["material_id"])?;
            let m = mats.get(material).ok_or("Missing material")?;
            require(
                scalar(m, "relative_permittivity")? == if copper { 1. } else { 2.57 }
                    && scalar(m, "relative_permeability")? == 1.
                    && scalar(m, "conductivity")? == if copper { 58e6 } else { 0. }
                    && scalar(m, "loss_tangent")? == if copper { 0. } else { 0.015 },
                "Finite copper/PLA material law differs",
            )?;
            let r = mesh.get(id).ok_or("Missing mesh target")?;
            let length = number(&r["max_cell_size"]["value"])?;
            require(
                r["max_cell_size"]["unit"] == "mm"
                    && close(length, if copper { 0.1 } else { 0.25 })
                    && (!copper || r["inside_selection"] == false),
                "Fixed native mesh policy differs",
            )?;
            bodies.push(Body {
                name: id.into(),
                bounds_mm: b,
                copper,
                material: material.into(),
                max_length_mm: length,
            });
        }
        require(
            bodies.iter().filter(|b| !b.copper).count() == 1,
            "Exactly one PLA slab required",
        )?;
        let mut pending: BTreeSet<usize> = bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| b.copper)
            .map(|(i, _)| i)
            .collect();
        let mut groups = vec![];
        for (i, a) in bodies.iter().enumerate().filter(|(_, b)| b.copper) {
            for b in bodies[i + 1..].iter().filter(|b| b.copper) {
                require(
                    !(0..3).all(|k| {
                        a.bounds_mm[2 * k + 1].min(b.bounds_mm[2 * k + 1])
                            - a.bounds_mm[2 * k].max(b.bounds_mm[2 * k])
                            > 1e-10
                    }),
                    "Positive-volume copper overlap refused",
                )?;
            }
        }
        while let Some(first) = pending.pop_first() {
            let mut g = vec![first];
            loop {
                let added: Vec<_> = pending
                    .iter()
                    .copied()
                    .filter(|i| {
                        g.iter()
                            .any(|j| face_contact(bodies[*i].bounds_mm, bodies[*j].bounds_mm))
                    })
                    .collect();
                if added.is_empty() {
                    break;
                }
                for i in added {
                    pending.remove(&i);
                    g.push(i);
                }
            }
            g.sort();
            groups.push(g);
        }
        let port_bounds = port_bounds.ok_or("Port sheet missing")?;
        let ports = arr(&scene["ports"])?;
        require(
            ports.len() == 1
                && ports[0]["id"] == "P1"
                && ports[0]["reference_ohm"] == json!(50.)
                && ports[0]["deembed_m"] == json!(0.),
            "Frozen port differs",
        )?;
        require(
            port_bounds
                .iter()
                .zip(vector::<6>(&ports[0]["sheet_bounds_m"])?)
                .all(|(a, b)| close(*a, 1000. * b)),
            "Lowered port geometry differs",
        )?;
        let line = arr(&ports[0]["integration_line_m"])?;
        require(line.len() == 2, "Two ordered port endpoints required")?;
        let line = [
            vector::<3>(&line[0])?.map(|v| v * 1000.),
            vector::<3>(&line[1])?.map(|v| v * 1000.),
        ];
        require(
            line == [[0., -2.5, 0.2], [0., -2.5, 0.]],
            "Signal-to-ground line must remain fixed",
        )?;
        let ex = arr(&s["excitations"])?;
        require(
            ex.len() == 1
                && ex[0]["id"] == "P1"
                && ex[0]["kind"] == "lumped_port"
                && ex[0]["target_node"] == "port_aperture"
                && ex[0]["power"] == json!({"unit":"W","value":1})
                && ex[0]["modal_contract"]["phase"] == json!({"unit":"deg","value":0}),
            "One-watt zero-phase native excitation required",
        )?;
        let wave = &ex[0]["waveform"];
        require(
            wave["integration_line"]["start"] == json!(line[0])
                && wave["integration_line"]["end"] == json!(line[1])
                && wave["impedance"] == json!({"unit":"ohm","value":50})
                && wave["renormalize"] == true
                && wave["deembed"] == false
                && wave["signal_node"] == "conductor_1"
                && wave["reference_node"] == "conductor_0",
            "Lowered port law differs",
        )?;
        require(
            s["boundaries"]
                == json!([{"id":"open_radiation","kind":"radiation","properties":{"all_sides":true,"padding":{"unit":"mm","value":2.5}},"target":"domain"}])
                && scene["boundary"] == json!({"padding_m":0.0025,"type":"open"})
                && n.get("radiation_padding_m").is_none(),
            "Frozen radiation exterior differs",
        )?;
        let mut exterior = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for b in bodies
            .iter()
            .map(|b| b.bounds_mm)
            .chain(std::iter::once(port_bounds))
        {
            for a in 0..3 {
                exterior[2 * a] = exterior[2 * a].min(b[2 * a]) - 0.;
                exterior[2 * a + 1] = exterior[2 * a + 1].max(b[2 * a + 1]);
            }
        }
        for a in 0..3 {
            exterior[2 * a] -= 2.5;
            exterior[2 * a + 1] += 2.5;
        }
        Ok(Plan {
            candidate: candidate.into(),
            bodies,
            copper_components: groups,
            port_bounds_mm: port_bounds,
            integration_line_mm: line,
            exterior_mm: exterior,
            setup_policy: setup.clone(),
            simir_preserved: true,
            analyze_calls: 0,
        })
    }
}

fn mm(v: f64) -> String {
    format!("{v:.17e}mm")
}
fn attrs(name: &str, material: &str, inside: bool) -> Value {
    json!([
        "NAME:Attributes",
        "Name:=",
        name,
        "Flags:=",
        "",
        "MaterialValue:=",
        format!("\"{material}\""),
        "SolveInside:=",
        inside
    ])
}
async fn invoke(
    c: &mut Client,
    s: &w::Service,
    m: w::Method,
    args: Vec<Value>,
) -> Result<Value, String> {
    let r: w::Returned = c.call(s, m, Positional(args)).await?;
    r.array()
}
async fn module(c: &mut Client, d: &w::Service, n: &str) -> Result<w::Service, String> {
    let r: w::Returned = c.call(d, w::Method::GetModule, w::text(n)).await?;
    r.service("aedt.module.Native")
}
async fn box_create(c: &mut Client, e: &w::Service, b: &Body) -> Result<(), String> {
    let d = size(b.bounds_mm);
    let r = invoke(
        c,
        e,
        w::Method::CreateBox,
        vec![
            json!([
                "NAME:BoxParameters",
                "XPosition:=",
                mm(b.bounds_mm[0]),
                "YPosition:=",
                mm(b.bounds_mm[2]),
                "ZPosition:=",
                mm(b.bounds_mm[4]),
                "XSize:=",
                mm(d[0]),
                "YSize:=",
                mm(d[1]),
                "ZSize:=",
                mm(d[2])
            ]),
            attrs(&b.name, &b.material, !b.copper),
        ],
    )
    .await?;
    require(r == b.name, "Created native box name differs")
}
pub struct Built {
    pub project: w::Service,
    pub design: w::Service,
    pub objects: Vec<Value>,
    pub evidence: Value,
}

/// Read only the exact saved lumped-port line. Missing/extra or unattached
/// endpoints refuse; numerical coordinates are never replaced from inputs.
pub fn saved_port_endpoints(saved: &str) -> Result<Vec<(i64, [f64; 3])>, String> {
    saved_named_port_endpoints(saved, "P1")
}

/// Source-named variant used by the generic construction path. The campaign
/// wrapper above retains the exact P1 behavior.
pub fn saved_named_port_endpoints(saved: &str, port: &str) -> Result<Vec<(i64, [f64; 3])>, String> {
    require(super::name(port), "Invalid saved port name")?;
    let mut path = Vec::<String>::new();
    let mut current = BTreeMap::<String, String>::new();
    let mut rows = vec![];
    for line in saved.lines().map(str::trim) {
        if let Some(name) = line
            .strip_prefix("$begin '")
            .and_then(|v| v.strip_suffix('\''))
        {
            path.push(name.into());
            if name == "GeometryPosition" {
                current.clear();
            }
        } else if let Some(name) = line
            .strip_prefix("$end '")
            .and_then(|v| v.strip_suffix('\''))
        {
            require(
                path.last().map(String::as_str) == Some(name),
                "Malformed saved project block nesting",
            )?;
            if name == "GeometryPosition"
                && path.ends_with(&[
                    port.into(),
                    "Modes".into(),
                    "Mode1".into(),
                    "IntLine".into(),
                    "GeometryPosition".into(),
                ])
            {
                require(
                    current.get("IsAttachedToEntity").map(String::as_str) == Some("true")
                        && current.get("PositionType").map(String::as_str) == Some("'EdgeCenter'"),
                    "Native port endpoint attachment differs",
                )?;
                let id = current
                    .get("EntityID")
                    .ok_or("Missing endpoint entity")?
                    .parse::<i64>()
                    .map_err(|_| "Invalid edge ID")?;
                require(id > 0, "Invalid edge ID")?;
                let mut p = [0.; 3];
                for (i, key) in ["XPosition", "YPosition", "ZPosition"].iter().enumerate() {
                    p[i] = current
                        .get(*key)
                        .ok_or("Missing saved coordinate")?
                        .trim_matches('\'')
                        .parse::<f64>()
                        .map_err(|_| "Invalid saved coordinate")?;
                    require(p[i].is_finite(), "Nonfinite saved coordinate")?;
                }
                rows.push((id, p));
            }
            path.pop();
        } else if path.last().map(String::as_str) == Some("GeometryPosition") {
            if let Some((key, value)) = line.split_once('=') {
                require(
                    current.insert(key.into(), value.into()).is_none(),
                    "Duplicate native endpoint property",
                )?;
            }
        }
    }
    require(
        rows.len() == 2,
        "Exactly two saved ordered port endpoints required",
    )?;
    Ok(rows)
}

/// Native actions are reachable only after the common owned-process admission.
pub async fn construct(c: &mut Client, p: &Preparation) -> Result<Built, String> {
    use w::Method as M;
    let plan = p.plan()?;
    let version: w::Text = c.call(&w::desktop(), M::GetVersion, w::Empty {}).await?;
    require(version.value == "2024.2.0", "Native version differs")?;
    let project: w::Returned = c
        .call(&w::desktop(), M::NewProject, w::text(&p.project_name))
        .await?;
    let project = project.service("aedt.project.ProjectIDL")?;
    let design: w::Returned = c
        .call(
            &project,
            M::InsertDesign,
            w::InsertDesign {
                design_type: "HFSS".into(),
                name: p.design_name.clone(),
                solution_type: super::V242_MODAL_SOLUTION.into(),
                instance: String::new(),
            },
        )
        .await?;
    let design = design.service("aedt.hfss.design.HfssDesignIDL")?;
    super::read_constructed_modal(c, &design).await?;
    let editor: w::Returned = c
        .call(&design, M::SetActiveEditor, w::text("3D Modeler"))
        .await?;
    let editor = editor.service("aedt.geometry3d.Geometry3DIDL")?;
    invoke(
        c,
        &editor,
        M::SetModelUnits,
        vec![json!([
            "NAME:Units Parameter",
            "Units:=",
            "mm",
            "Rescale:=",
            false
        ])],
    )
    .await?;
    let defs: w::Returned = c
        .call(&project, M::GetDefinitionManager, w::Empty {})
        .await?;
    let defs = defs.service("aedt.module.Native")?;
    let mut created = BTreeSet::new();
    for b in &plan.bodies {
        if created.insert(&b.material) {
            invoke(
                c,
                &defs,
                M::AddMaterial,
                vec![json!([
                    format!("NAME:{}", b.material),
                    "CoordinateSystemType:=",
                    "Cartesian",
                    "BulkOrSurfaceType:=",
                    1,
                    ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
                    "permittivity:=",
                    if b.copper { "1" } else { "2.57" },
                    "permeability:=",
                    "1",
                    "conductivity:=",
                    if b.copper { "58000000" } else { "0" },
                    "dielectric_loss_tangent:=",
                    if b.copper { "0" } else { "0.015" }
                ])],
            )
            .await?;
        }
    }
    for b in &plan.bodies {
        box_create(c, &editor, b).await?;
    }
    let mut survivors: Vec<Body> = plan.bodies.iter().filter(|b| !b.copper).cloned().collect();
    let mut unions = vec![];
    for group in &plan.copper_components {
        let names: Vec<_> = group
            .iter()
            .map(|i| plan.bodies[*i].name.as_str())
            .collect();
        if group.len() > 1 {
            invoke(
                c,
                &editor,
                M::Unite,
                vec![
                    json!(["NAME:Selections", "Selections:=", names.join(",")]),
                    json!(["NAME:UniteParameters", "KeepOriginals:=", false]),
                ],
            )
            .await?;
        }
        let (b, evidence) = readback::union(c, &editor, &plan, group).await?;
        unions.push(evidence);
        survivors.push(b);
    }
    let b = plan.port_bounds_mm;
    let port = invoke(
        c,
        &editor,
        M::CreateRectangle,
        vec![
            json!([
                "NAME:RectangleParameters",
                "IsCovered:=",
                true,
                "XStart:=",
                mm(b[0]),
                "YStart:=",
                mm(b[2]),
                "ZStart:=",
                mm(b[4]),
                "Width:=",
                mm(b[5] - b[4]),
                "Height:=",
                mm(b[1] - b[0]),
                "WhichAxis:=",
                "Y"
            ]),
            attrs("port_aperture", "vacuum", true),
        ],
    )
    .await?;
    require(port == "port_aperture", "Port sheet name differs")?;
    let exterior = Body {
        name: "open_radiation_Region".into(),
        bounds_mm: plan.exterior_mm,
        copper: false,
        material: "vacuum".into(),
        max_length_mm: 0.,
    };
    box_create(c, &editor, &exterior).await?;
    let boundary = module(c, &design, "BoundarySetup").await?;
    invoke(
        c,
        &boundary,
        M::AssignRadiation,
        vec![json!([
            "NAME:open_radiation",
            "Objects:=",
            [exterior.name],
            "IsFssReference:=",
            false,
            "IsForPML:=",
            false
        ])],
    )
    .await?;
    invoke(
        c,
        &boundary,
        M::AssignLumpedPort,
        vec![json!([
            "NAME:P1",
            "Objects:=",
            ["port_aperture"],
            "DoDeembed:=",
            false,
            "RenormalizeAllTerminals:=",
            true,
            [
                "NAME:Modes",
                [
                    "NAME:Mode1",
                    "ModeNum:=",
                    1,
                    "UseIntLine:=",
                    true,
                    [
                        "NAME:IntLine",
                        "Start:=",
                        plan.integration_line_mm[0].map(mm),
                        "End:=",
                        plan.integration_line_mm[1].map(mm)
                    ],
                    "AlignmentGroup:=",
                    0,
                    "CharImp:=",
                    "Zpi",
                    "RenormImp:=",
                    "50ohm"
                ]
            ],
            "ShowReporterFilter:=",
            false,
            "ReporterFilter:=",
            [true],
            "Impedance:=",
            "50ohm"
        ])],
    )
    .await?;
    let solutions = module(c, &design, "Solutions").await?;
    invoke(
        c,
        &solutions,
        M::EditSources,
        vec![json!([
            [
                "IncludePortPostProcessing:=",
                false,
                "SpecifySystemPower:=",
                false
            ],
            ["Name:=", "P1:1", "Magnitude:=", "1W", "Phase:=", "0deg"]
        ])],
    )
    .await?;
    let source = super::saved_outputs::source(c, &solutions).await?;
    super::saved_outputs::validate_source(&source)?;
    let analysis = module(c, &design, "AnalysisSetup").await?;
    invoke(
        c,
        &analysis,
        M::InsertSetup,
        vec![
            json!("HfssDriven"),
            json!([
                "NAME:study_design",
                "SolveType:=",
                "Single",
                "Frequency:=",
                "60GHz",
                "MaxDeltaS:=",
                0.02,
                "PortsOnly:=",
                false,
                "UseMatrixConv:=",
                false,
                "MaximumPasses:=",
                5,
                "MinimumPasses:=",
                5,
                "MinimumConvergedPasses:=",
                2,
                "PercentRefinement:=",
                30,
                "IsEnabled:=",
                true,
                ["NAME:MeshLink", "ImportMesh:=", false],
                "BasisOrder:=",
                1,
                "DoLambdaRefine:=",
                true,
                "DoMaterialLambda:=",
                true,
                "SetLambdaTarget:=",
                false,
                "Target:=",
                0.3333,
                "UseMaxTetIncrease:=",
                false,
                "DrivenSolverType:=",
                "Direct Solver",
                "PortAccuracy:=",
                2,
                "UseABCOnPort:=",
                false,
                "SetPortMinMaxTri:=",
                false,
                "UseDomains:=",
                false,
                "UseIterativeSolver:=",
                false,
                "SaveRadFieldsOnly:=",
                false,
                "SaveAnyFields:=",
                true
            ]),
        ],
    )
    .await?;
    invoke(
        c,
        &analysis,
        M::InsertFrequencySweep,
        vec![
            json!("study_design"),
            json!([
                "NAME:DesignSweep",
                "IsEnabled:=",
                true,
                "RangeType:=",
                "SinglePoints",
                "RangeStart:=",
                "60000000000Hz",
                "RangeEnd:=",
                "60000000000Hz",
                "SaveSingleField:=",
                true,
                "Type:=",
                "Discrete",
                "SaveFields:=",
                true,
                "SaveRadFields:=",
                true,
                "ExtrapToDC:=",
                false
            ]),
        ],
    )
    .await?;
    let mesh = module(c, &design, "MeshSetup").await?;
    for (name, length, inside) in survivors
        .iter()
        .map(|b| (b.name.as_str(), b.max_length_mm, !b.copper))
        .chain(std::iter::once(("port_aperture", 0.05, true)))
    {
        invoke(
            c,
            &mesh,
            M::AssignLengthOp,
            vec![json!([
                format!("NAME:mesh_{name}"),
                "Type:=",
                "LengthBased",
                "RefineInside:=",
                inside,
                "Enabled:=",
                true,
                "Objects:=",
                [name],
                "RestrictElem:=",
                false,
                "NumMaxElem:=",
                "1000",
                "RestrictLength:=",
                true,
                "MaxLength:=",
                mm(length)
            ])],
        )
        .await?;
    }
    survivors.push(exterior);
    let geometry = readback::geometry(c, &editor, &boundary, &plan, &survivors).await?;
    let objects = arr(&geometry["objects"])?.clone();
    let port_native = geometry["port_native_bounds_mm"].clone();
    let assignments = geometry["boundary_assignments"].clone();
    invoke(
        c,
        &project,
        M::SaveAs,
        vec![json!(p.project_path()), json!(false)],
    )
    .await?;
    require(
        std::fs::metadata(p.project_path())
            .map_err(|e| e.to_string())?
            .len()
            > 0,
        "Saved native project empty",
    )?;
    let saved =
        String::from_utf8(super::retained::read(&p.project_path())?).map_err(|e| e.to_string())?;
    let (endpoint_readback, port_sheet_edges) =
        readback::endpoints(c, &editor, &plan, &saved).await?;
    // Require the persisted project to reopen before returning construction
    // success. Subsequent detailed OO reads use these fresh native handles.
    invoke(
        c,
        &w::desktop(),
        M::CloseProject,
        vec![json!(p.project_name)],
    )
    .await?;
    let reopened: w::Returned = c
        .call(
            &w::desktop(),
            M::OpenProject,
            w::text(p.project_path().to_str().ok_or("Invalid project path")?),
        )
        .await?;
    let project = reopened.service("aedt.project.ProjectIDL")?;
    let reopened_design: w::Returned = c
        .call(&project, M::SetActiveDesign, w::text(&p.design_name))
        .await?;
    let design = reopened_design.service("aedt.hfss.design.HfssDesignIDL")?;
    super::read_constructed_modal(c, &design).await?;
    Ok(Built {
        project,
        design,
        objects,
        evidence: json!({"scope":"Unsolved native SimIR patch construction","project":p.project_path(),"project_reopened":true,"solution_type":super::V242_MODAL_SOLUTION,"plan":plan,"copper_unions":unions,"source":source,"boundary_assignments":assignments,"port_native_bounds_mm":port_native,"ordered_port_endpoints":endpoint_readback,"port_sheet_edge_ids":port_sheet_edges,"analyze_calls":0,"native_solve_executed":false,"scientific_qualification":false}),
    })
}

/// Check actual native OO properties and definitions, not construction arguments.
pub fn verify_details(p: &Preparation, details: &Value) -> Result<Value, String> {
    let plan = p.plan()?;
    let nodes = arr(&details["nodes"])?;
    let find = |name: &str, key: &str| -> Result<&Value, String> {
        let n = nodes
            .iter()
            .find(|n| n["path"] == name)
            .ok_or_else(|| format!("Missing native tree {name}"))?;
        require(
            n["properties"][key]["status"] == "read",
            "Missing native property",
        )?;
        Ok(&n["properties"][key]["value"])
    };
    for (key, value) in [
        ("Basis Order", json!("First Order")),
        ("Delta S", json!("0.02")),
        ("Passes", json!("5")),
        ("Percent Refinement", json!("30")),
        ("Solution Freq", json!("60GHz")),
        ("Solver Type", json!("Direct Solver")),
        ("Use Max Refinement", json!(false)),
    ] {
        let observed = find("Analysis/study_design", key)?;
        let matches = match key {
            "Passes" => super::quantity::count_equal(observed, 5),
            "Delta S" | "Percent Refinement" | "Solution Freq" => {
                observed.as_str().is_some_and(|actual| {
                    super::quantity::literal_equal(actual, value.as_str().unwrap(), true)
                }) || observed.as_f64().is_some_and(|actual| {
                    super::quantity::scalar(value.as_str().unwrap()).is_ok_and(|expected| {
                        super::quantity::representation_equal(actual, expected)
                    })
                })
            }
            _ => *observed == value,
        };
        require(matches, &format!("Native setup {key} differs"))?;
    }
    for (key, value) in [
        ("Deembed", json!(false)),
        ("Impedance", json!("50ohm")),
        ("Num Modes", json!("1")),
        ("Renorm All Modes", json!(true)),
        ("Renorm Imped", json!("50ohm")),
        ("Type", json!("Lumped Port")),
    ] {
        let observed = find("Excitations/P1", key)?;
        let matches = match key {
            "Num Modes" => super::quantity::count_equal(observed, 1),
            "Impedance" | "Renorm Imped" => super::quantity::value(observed, "ohm", true, false)
                .is_ok_and(|actual| super::quantity::representation_equal(actual, 50.)),
            _ => *observed == value,
        };
        require(matches, &format!("Native port {key} differs"))?;
    }
    require(
        *find("Boundaries/open_radiation", "Type")? == "Radiation",
        "Native exterior differs",
    )?;
    for (key, value) in [
        ("Start", json!("60000000000Hz")),
        ("Stop", json!("60000000000Hz")),
        ("Type", json!("Discrete")),
    ] {
        let observed = find("Analysis/study_design/DesignSweep", key)?;
        let matches = if matches!(key, "Start" | "Stop") {
            super::quantity::value(observed, "Hz", true, false)
                .is_ok_and(|actual| super::quantity::representation_equal(actual, 60e9))
        } else {
            *observed == value
        };
        require(matches, "Native sweep differs")?;
    }
    let survivors: BTreeSet<_> = plan
        .copper_components
        .iter()
        .map(|g| g[0])
        .chain(
            plan.bodies
                .iter()
                .enumerate()
                .filter(|(_, b)| !b.copper)
                .map(|(i, _)| i),
        )
        .collect();
    for (name, length, inside) in survivors
        .iter()
        .map(|i| {
            let b = &plan.bodies[*i];
            (b.name.as_str(), b.max_length_mm, !b.copper)
        })
        .chain(std::iter::once(("port_aperture", 0.05, true)))
    {
        let path = format!("Mesh/mesh_{name}");
        require(
            *find(&path, "Enabled")? == true
                && *find(&path, "Restrict Length")? == true
                && *find(&path, "Restrict Max Elems")? == false
                && *find(&path, "Region")?
                    == if inside {
                        "Inside Selection"
                    } else {
                        "On Selection"
                    },
            "Native mesh flags differ",
        )?;
        let native = super::quantity::converted(text(find(&path, "Max Length")?)?, "mm", false)?;
        require(close(native, length), "Native mesh length differs")?;
    }
    for i in survivors {
        let b = &plan.bodies[i];
        let mat = &details["materials"][&b.material];
        require(mat["status"] == "read", "Native custom material absent")?;
        let raw = arr(&mat["native_definition"])?;
        for (key, expected) in [
            ("permittivity:=", if b.copper { 1. } else { 2.57 }),
            ("permeability:=", 1.),
            ("conductivity:=", if b.copper { 58e6 } else { 0. }),
            (
                "dielectric_loss_tangent:=",
                if b.copper { 0. } else { 0.015 },
            ),
        ] {
            let index = raw
                .iter()
                .position(|v| v == key)
                .ok_or("Native material scalar absent")?;
            let v = raw.get(index + 1).ok_or("Malformed material")?;
            let unit = if key == "conductivity:=" {
                "S_per_meter"
            } else {
                ""
            };
            let value = super::quantity::value(v, unit, false, true)?;
            require(value == expected, "Native material law differs")?;
        }
    }
    let saved =
        String::from_utf8(super::retained::read(&p.project_path())?).map_err(|e| e.to_string())?;
    for token in [
        "MinimumPasses=5",
        "MinimumConvergedPasses=2",
        "UseMaxTetIncrease=false",
        "SaveFields=true",
        "SaveRadFields=true",
        "DoDeembed=false",
        "UseIntLine=true",
    ] {
        require(
            saved.lines().any(|line| line.trim() == token),
            &format!("Native saved property absent: {token}"),
        )?;
    }
    Ok(
        json!({"native_materials_ports_boundaries_setup_mesh_verified":true,"minimum_passes_and_field_save_verified_in_saved_project":true,"solve_performed":false,"independent_reference_qualified":false}),
    )
}
