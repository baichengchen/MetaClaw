//! Bounded saved-v242 semantic readback. Native save bytes can have a binary
//! trailer; only the complete AnsoftProject text prefix is parsed.
use super::{array, check, close, number, s, vector, Plan};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Default)]
struct Node {
    name: String,
    values: BTreeMap<String, Vec<String>>,
    children: Vec<Node>,
}
impl Node {
    fn child(&self, name: &str) -> Result<&Self, String> {
        let v = self
            .children
            .iter()
            .filter(|v| v.name == name)
            .collect::<Vec<_>>();
        check(
            v.len() == 1,
            &format!("Saved RFIC child absent/duplicate: {name}"),
        )?;
        Ok(v[0])
    }
    fn raw(&self, key: &str) -> Result<&str, String> {
        let v = self
            .values
            .get(key)
            .ok_or_else(|| format!("Saved RFIC {}/{key} absent", self.name))?;
        check(v.len() == 1, "Duplicate saved RFIC scalar")?;
        Ok(&v[0])
    }
    fn text(&self, key: &str) -> Result<&str, String> {
        Ok(self.raw(key)?.trim_matches('\''))
    }
    fn eq(&self, key: &str, v: &str) -> Result<(), String> {
        check(
            self.text(key)? == v,
            &format!("Saved RFIC {}/{key} differs", self.name),
        )
    }
    fn n(&self, key: &str, v: f64) -> Result<(), String> {
        let x = super::super::quantity::scalar(self.text(key)?)?;
        check(
            x.is_finite() && close(x, v),
            &format!("Saved RFIC {key} differs"),
        )
    }
    fn position(&self, unit: &str) -> Result<[f64; 3], String> {
        check(
            self.name == "GeometryPosition",
            "Expected saved geometry position",
        )?;
        let mut x = [0.; 3];
        for (i, k) in ["XPosition", "YPosition", "ZPosition"].iter().enumerate() {
            x[i] = super::super::quantity::converted(self.text(k)?, unit, true)?;
            check(x[i].is_finite(), "Nonfinite saved RFIC coordinate")?;
        }
        Ok(x)
    }
}
fn parse(bytes: &[u8]) -> Result<Node, String> {
    check(
        !bytes.is_empty() && bytes.len() <= 64 * 1024 * 1024,
        "Saved RFIC file bound exceeded",
    )?;
    let marker = b"$end 'AnsoftProject'";
    let end = bytes
        .windows(marker.len())
        .position(|b| b == marker)
        .ok_or("Complete saved RFIC project absent")?
        + marker.len();
    let text =
        std::str::from_utf8(&bytes[..end]).map_err(|_| "Saved RFIC text encoding invalid")?;
    let mut stack = Vec::<Node>::new();
    let mut result = None;
    let mut count = 0;
    for line in text.lines().map(str::trim) {
        if let Some(name) = line
            .strip_prefix("$begin '")
            .and_then(|s| s.strip_suffix('\''))
        {
            count += 1;
            check(
                count <= 64000 && stack.len() < 64,
                "Saved RFIC model bound exceeded",
            )?;
            stack.push(Node {
                name: name.into(),
                ..Default::default()
            });
        } else if let Some(name) = line
            .strip_prefix("$end '")
            .and_then(|s| s.strip_suffix('\''))
        {
            let n = stack.pop().ok_or("Unexpected saved RFIC end")?;
            check(n.name == name, "Saved RFIC nesting differs")?;
            if let Some(parent) = stack.last_mut() {
                parent.children.push(n);
            } else {
                check(
                    n.name == "AnsoftProject" && result.replace(n).is_none(),
                    "Unexpected saved RFIC root",
                )?;
            }
        } else if let Some(node) = stack.last_mut() {
            if let Some((key, value)) = line.split_once('=') {
                node.values
                    .entry(key.into())
                    .or_default()
                    .push(value.into());
            }
        }
    }
    check(stack.is_empty(), "Incomplete saved RFIC nesting")?;
    result.ok_or("Saved RFIC root absent".into())
}
fn frequency(node: &Node, key: &str, expected: f64) -> Result<(), String> {
    let value = super::super::quantity::converted(node.text(key)?, "Hz", false)?;
    check(close(value, expected), "Saved RFIC frequency differs")
}

pub fn verify(bytes: &[u8], plan: &Plan) -> Result<Value, String> {
    let root = parse(bytes)?;
    let model = root.child("HFSSModel")?;
    model.eq("SolutionType", super::super::V242_MODAL_SOLUTION)?;
    let bounds = model.child("BoundarySetup")?.child("Boundaries")?;
    let wanted = plan
        .geometry
        .ports
        .iter()
        .map(|p| s(&p["id"]))
        .chain(
            array(&plan.geometry.boundaries)?
                .iter()
                .map(|b| s(&b["id"])),
        )
        .collect::<Result<BTreeSet<_>, _>>()?;
    check(
        bounds.children.len() == wanted.len()
            && bounds
                .children
                .iter()
                .map(|n| n.name.as_str())
                .collect::<BTreeSet<_>>()
                == wanted,
        "Saved RFIC boundary roster differs",
    )?;
    let mut ports = vec![];
    for p in &plan.geometry.ports {
        let n = bounds.child(s(&p["id"])?)?;
        n.eq("BoundType", "Lumped Port")?;
        n.eq("DoDeembed", "false")?;
        let impedance = super::super::quantity::converted(n.text("Impedance")?, "ohm", false)?;
        check(
            close(impedance, number(&p["reference_ohm"])?),
            "Saved RFIC impedance differs",
        )?;
        let modes = n.child("Modes")?;
        check(modes.children.len() == 1, "Saved RFIC mode roster differs")?;
        let mode = modes.child("Mode1")?;
        mode.eq("UseIntLine", "true")?;
        let line = mode.child("IntLine")?;
        check(
            line.children.len() == 2,
            "Saved RFIC ordered integration line length differs",
        )?;
        let actual = [
            line.children[0].position(&plan.geometry.units)?,
            line.children[1].position(&plan.geometry.units)?,
        ];
        let expected = array(&p["line"])?;
        for (a, b) in actual.iter().zip(expected) {
            check(
                a.iter().zip(vector::<3>(b)?).all(|(a, b)| close(*a, b)),
                "Saved RFIC ordered integration line differs",
            )?;
        }
        ports
            .push(json!({"id":p["id"],"integration_line":actual,"source_direction_retained":true}));
    }
    for b in array(&plan.geometry.boundaries)? {
        bounds.child(s(&b["id"])?)?.eq("BoundType", "Radiation")?;
    }
    let setups = model.child("AnalysisSetup")?.child("SolveSetups")?;
    check(
        setups.children.len() == 1,
        "Saved RFIC setup inventory differs",
    )?;
    let n = setups.child(&plan.setup.id)?;
    let x = &plan.setup;
    for (key, value) in [
        ("MaximumPasses", x.maximum_passes as f64),
        ("MinimumPasses", x.minimum_passes as f64),
        ("MinimumConvergedPasses", x.minimum_converged_passes as f64),
        ("MaxDeltaS", x.max_delta_s),
        ("PercentRefinement", x.percent_refinement),
        ("BasisOrder", x.basis_order as f64),
    ] {
        n.n(key, value)?;
    }
    frequency(n, "Frequency", x.frequency_hz)?;
    for (key, value) in [
        ("DoLambdaRefine", "true"),
        ("DoMaterialLambda", "true"),
        ("DrivenSolverType", "Direct Solver"),
    ] {
        n.eq(key, value)?;
    }
    let sweeps = n.child("Sweeps")?;
    check(
        sweeps.children.len() == x.sweeps.len(),
        "Saved RFIC sweep roster differs",
    )?;
    for (i, sw) in x.sweeps.iter().enumerate() {
        let n = sweeps.child(&sw.name)?;
        n.eq("Type", "Discrete")?;
        n.eq("RangeType", "SinglePoints")?;
        n.eq("SaveFields", if sw.save_fields { "true" } else { "false" })?;
        n.eq(
            "SaveRadFields",
            if sw.save_rad_fields { "true" } else { "false" },
        )?;
        n.eq("SaveSingleField", "false")?;
        let frequencies = &plan.frequencies_hz[i];
        frequency(n, "RangeStart", frequencies[0])?;
        frequency(n, "RangeEnd", frequencies[0])?;
        let range = n.child("SweepRanges")?;
        check(
            range.children.len() == frequencies.len() - 1,
            "Saved RFIC frequency count differs",
        )?;
        for (sub, f) in range.children.iter().zip(&frequencies[1..]) {
            check(sub.name == "Subrange", "Unexpected RFIC sweep subrange")?;
            sub.eq("RangeType", "SinglePoints")?;
            sub.eq("SaveSingleField", "false")?;
            frequency(sub, "RangeStart", *f)?;
            frequency(sub, "RangeEnd", *f)?;
        }
    }
    Ok(
        json!({"ordered_ports":ports,"setup_frequency_hz":x.frequency_hz,"sweep_frequencies_hz":plan.frequencies_hz,"boundary_setup_and_frequency_roster_verified":true,"saved_project_not_a_solution":true}),
    )
}
