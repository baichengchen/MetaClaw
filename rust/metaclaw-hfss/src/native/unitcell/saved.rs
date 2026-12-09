//! v242 saved periodic boundary parser, grounded in packet11 native02. It reads
//! only the single model's BoundarySetup/Boundaries block. Creation arguments
//! are not used as a substitute for persisted lattice/phase/mode evidence.
use super::{check, close, Plan};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct Node {
    name: String,
    values: BTreeMap<String, String>,
    faces: Option<Vec<i64>>,
    children: Vec<Node>,
}
impl Node {
    fn child(&self, name: &str) -> Result<&Self, String> {
        let mut nodes = self.children.iter().filter(|n| n.name == name);
        let node = nodes
            .next()
            .ok_or_else(|| format!("Saved periodic child {name} absent"))?;
        check(nodes.next().is_none(), "Duplicate saved periodic child")?;
        Ok(node)
    }
    fn value(&self, name: &str, expected: &str) -> Result<(), String> {
        check(
            self.values.get(name).map(String::as_str) == Some(expected),
            &format!("Saved periodic {}/{name} differs", self.name),
        )
    }
    fn int(&self, name: &str) -> Result<i64, String> {
        self.values
            .get(name)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("Saved periodic integer {name} absent/invalid"))
    }
    fn position(&self) -> Result<[f64; 3], String> {
        self.value("hasXYZ", "true")?;
        self.value("IsAttachedToEntity", "true")?;
        self.value("PositionType", "'OnVertex'")?;
        check(
            self.int("EntityID")? > 0,
            "Saved vector detached from native geometry",
        )?;
        let mut point = [0.; 3];
        for (i, key) in ["XPosition", "YPosition", "ZPosition"].iter().enumerate() {
            let raw = self
                .values
                .get(*key)
                .ok_or("Saved native lattice coordinate absent")?;
            point[i] = super::super::quantity::converted(raw, "mm", true)?;
        }
        Ok(point)
    }
    fn vector(&self) -> Result<[[f64; 3]; 2], String> {
        check(
            self.children.len() == 2 && self.children.iter().all(|n| n.name == "GeometryPosition"),
            "Two ordered saved geometry positions required",
        )?;
        Ok([self.children[0].position()?, self.children[1].position()?])
    }
    fn match_faces(&self, expected: &[i64]) -> Result<(), String> {
        let ids = self
            .faces
            .as_ref()
            .ok_or("Saved periodic face assignment absent")?;
        check(
            ids.len() == expected.len()
                && ids.iter().copied().collect::<BTreeSet<_>>()
                    == expected.iter().copied().collect(),
            "Saved periodic face assignment differs",
        )
    }
}
fn parse(saved: &str) -> Result<Node, String> {
    check(
        saved.len() <= 16 * 1024 * 1024,
        "Saved periodic model exceeds parser bound",
    )?;
    let path = ["AnsoftProject", "HFSSModel", "BoundarySetup", "Boundaries"];
    let mut stack = Vec::new();
    let mut nodes = Vec::<Node>::new();
    let mut result = None;
    let mut projects = 0;
    let mut designs = 0;
    let mut count = 0;
    for line in saved.lines().map(str::trim) {
        if let Some(name) = line
            .strip_prefix("$begin '")
            .and_then(|s| s.strip_suffix('\''))
        {
            count += 1;
            check(
                count <= 32000 && stack.len() < 64,
                "Saved model nesting exceeds bound",
            )?;
            if stack.is_empty() && name == "AnsoftProject" {
                projects += 1;
            }
            if stack == ["AnsoftProject"] && name == "HFSSModel" {
                designs += 1;
            }
            stack.push(name);
            if stack.starts_with(&path) {
                nodes.push(Node {
                    name: name.into(),
                    ..Default::default()
                });
            }
        } else if let Some(name) = line
            .strip_prefix("$end '")
            .and_then(|s| s.strip_suffix('\''))
        {
            check(
                stack.last() == Some(&name),
                "Saved periodic model nesting differs",
            )?;
            if stack.starts_with(&path) {
                let node = nodes.pop().ok_or("Saved periodic node absent")?;
                if let Some(parent) = nodes.last_mut() {
                    parent.children.push(node);
                } else {
                    check(
                        result.replace(node).is_none(),
                        "Duplicate saved boundary root",
                    )?;
                }
            }
            stack.pop();
        } else if let Some(node) = nodes.last_mut() {
            if let Some(ids) = line
                .strip_prefix("Faces(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let ids = ids
                    .split(',')
                    .map(|v| v.trim().parse::<i64>().map_err(|_| "Invalid saved face ID"))
                    .collect::<Result<Vec<_>, _>>()?;
                check(
                    ids.iter().all(|x| *x > 0) && node.faces.replace(ids).is_none(),
                    "Invalid/duplicate saved faces",
                )?;
            } else if let Some((key, value)) = line.split_once('=') {
                check(
                    node.values.insert(key.into(), value.into()).is_none(),
                    "Duplicate saved periodic property",
                )?;
            }
        }
    }
    check(
        stack.is_empty() && nodes.is_empty() && projects == 1 && designs == 1,
        "One complete saved project/design required",
    )?;
    result.ok_or("Saved periodic boundary root absent".into())
}

pub fn verify_perfect_sheets(saved: &str, names: &[String]) -> Result<Value, String> {
    let root = parse(saved)?;
    let mut rows = Vec::new();
    for name in names {
        let n = root.child(name)?;
        n.value("BoundType", "'Perfect E'")?;
        n.value("InfGroundPlane", "false")?;
        rows.push(json!({"name":name,"type":"Perfect E","infinite_ground":false}));
    }
    Ok(json!(rows))
}
pub fn verify(plan: &Plan, saved: &str, faces: [i64; 6]) -> Result<Value, String> {
    check(
        faces.iter().all(|f| *f > 0) && faces.iter().collect::<BTreeSet<_>>().len() == 6,
        "Six unique observed region face IDs required",
    )?;
    let root = parse(saved)?;
    let expected: BTreeSet<_> = (0..2)
        .map(|i| plan.pair_name(i))
        .chain(plan.ports.iter().map(|p| p.id.clone()))
        .chain(plan.additional_boundaries.iter().cloned())
        .collect();
    check(
        root.children.len() == expected.len()
            && root
                .children
                .iter()
                .map(|n| n.name.clone())
                .collect::<BTreeSet<_>>()
                == expected,
        "Saved lattice/Floquet roster differs",
    )?;
    let mut evidence = Vec::new();
    for axis in 0..2 {
        let n = root.child(&plan.pair_name(axis))?;
        n.value("BoundType", "'Lattice Pair'")?;
        n.value("ReverseV", if plan.reverse_v { "true" } else { "false" })?;
        for (key, value) in [
            ("PhaseDelay", "'UseScanAngle'"),
            ("Phi", "'0deg'"),
            ("Theta", "'0deg'"),
        ] {
            if matches!(key, "Phi" | "Theta" | "APhaseDelay" | "BPhaseDelay") {
                let raw = n.values.get(key).ok_or("Saved periodic angle absent")?;
                check(
                    super::super::quantity::literal_equal(raw, value, true),
                    "Saved periodic angle differs",
                )?;
            } else {
                n.value(key, value)?;
            }
        }
        n.match_faces(&[faces[axis], faces[axis + 3]])?;
        // AEDT chooses this automatic vector, as the original PyAEDT call
        // does. Verify its positive Z orientation and attachment to a cell
        // corner; never reinterpret the saved Faces tuple as vector order.
        let vector = n.child("CoordSysVector")?.vector()?;
        for (k, coordinate) in vector[0].iter().take(2).enumerate() {
            check(
                close(*coordinate, vector[1][k])
                    && (close(*coordinate, plan.exterior_mm[k])
                        || close(*coordinate, plan.exterior_mm[k + 3])),
                "Automatic lattice coordinate-system vector leaves the cell corner",
            )?;
        }
        check(
            close(vector[0][2], plan.exterior_mm[2]) && close(vector[1][2], plan.exterior_mm[5]),
            "Automatic lattice coordinate-system vector orientation differs",
        )?;
        evidence.push(json!({"name":n.name,"kind":"Lattice Pair","faces":n.faces,"coordinate_system_vector_mm":vector,"reverse_v":plan.reverse_v,"scan_phi_deg":0.,"scan_theta_deg":0.}));
    }
    for port in &plan.ports {
        let n = root.child(&port.id)?;
        n.value("BoundType", "'Floquet Port'")?;
        check(
            super::super::quantity::count_equal(
                &json!(n.values.get("NumModes").ok_or("Saved mode count absent")?),
                2,
            ),
            "Saved Floquet mode count differs",
        )?;
        n.value(
            "DoDeembed",
            if port.deembed_mm > 0. {
                "true"
            } else {
                "false"
            },
        )?;
        let distance = super::super::quantity::converted(
            n.values
                .get("DeembedDist")
                .ok_or("Saved deembedding distance absent")?,
            "mm",
            false,
        )?;
        check(
            distance.is_finite() && close(distance, port.deembed_mm),
            "Saved deembedding distance differs",
        )?;
        for (key, value) in [
            ("PhaseDelay", "'UseScanAngle'"),
            ("Phi", "'0deg'"),
            ("Theta", "'0deg'"),
            ("APhaseDelay", "'0deg'"),
            ("BPhaseDelay", "'0deg'"),
        ] {
            if matches!(key, "Phi" | "Theta" | "APhaseDelay" | "BPhaseDelay") {
                let raw = n.values.get(key).ok_or("Saved periodic angle absent")?;
                check(
                    super::super::quantity::literal_equal(raw, value, true),
                    "Saved periodic angle differs",
                )?;
            } else {
                n.value(key, value)?;
            }
        }
        n.match_faces(&[faces[if port.location == "top" { 5 } else { 2 }]])?;
        let modes = n.child("Modes")?;
        check(
            modes.children.len() == 2,
            "Saved Floquet mode roster differs",
        )?;
        for i in 1..=2 {
            let m = modes.child(&format!("Mode{i}"))?;
            m.value("ModeNum", &i.to_string())?;
            m.value("UseIntLine", "false")?;
            m.value("CharImp", "'Zpi'")?;
        }
        let configured = n.child("ModesList")?;
        check(
            configured.children.len() == 2,
            "Saved Floquet configured basis differs",
        )?;
        for (i, m) in configured.children.iter().enumerate() {
            check(m.name == "Mode", "Unexpected saved basis node")?;
            m.value("ModeNumber", &(i + 1).to_string())?;
            m.value("IndexM", "0")?;
            m.value("IndexN", "0")?;
            m.value("PolarizationState", if i == 0 { "'TE'" } else { "'TM'" })?;
            m.value("AffectsRefinement", "true")?;
        }
        let mut vectors = Vec::new();
        for (name, end) in [
            ("LatticeAVector", port.lattice_a_end_mm),
            ("LatticeBVector", port.lattice_b_end_mm),
        ] {
            let v = n.child(name)?.vector()?;
            for (actual, expected) in v.iter().zip([port.lattice_origin_mm, end]) {
                check(
                    actual.iter().zip(expected).all(|(a, e)| close(*a, e)),
                    "Saved Floquet ordered lattice vector differs",
                )?;
            }
            vectors.push(v);
        }
        evidence.push(json!({"name":n.name,"kind":"Floquet Port","faces":n.faces,"ordered_lattice_vectors_mm":vectors,"configured_modes":[{"mode":1,"m":0,"n":0,"label":"TE"},{"mode":2,"m":0,"n":0,"label":"TM"}],"solved_polarization_qualification":false}));
    }
    Ok(
        json!({"schema":"metaclaw.hfss.saved-periodic-readback/1","verified":true,"rows":evidence,"coordinate_units":"mm; requires independent model-units readback","renormalization_evidence":"separate native OO property","scientific_qualification":false}),
    )
}
