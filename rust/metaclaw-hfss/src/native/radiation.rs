//! Original procedural antenna far-field sphere configuration. A sphere is a
//! sampling setup, not a computed radiation pattern or field qualification.
use super::{
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sphere {
    pub name: String,
    pub theta_deg: [f64; 3],
    pub phi_deg: [f64; 3],
}
fn keys(value: &Value, expected: &[&str]) -> Result<(), String> {
    if value
        .as_object()
        .is_none_or(|v| v.keys().any(|k| !expected.contains(&k.as_str())))
    {
        return Err("Unsupported far-field configuration key".into());
    }
    Ok(())
}
fn range(value: &Value, lo: f64, hi: f64) -> Result<[f64; 3], String> {
    keys(value, &["start", "stop", "step"])?;
    let mut out = [0.; 3];
    for (i, key) in ["start", "stop", "step"].iter().enumerate() {
        let q = &value[key];
        keys(q, &["value", "unit"])?;
        if q["unit"] != "deg" {
            return Err("Far-field angles require explicit degrees".into());
        }
        out[i] = q["value"]
            .as_f64()
            .filter(|f| f.is_finite())
            .ok_or("Finite far-field angle required")?;
    }
    if out[0] < lo
        || out[1] > hi
        || out[0] >= out[1]
        || out[2] <= 0.
        || (out[1] - out[0]) / out[2] > 10000.
    {
        return Err("Bounded ordered far-field angle range required".into());
    }
    Ok(out)
}
impl Sphere {
    pub fn validate(&self) -> Result<(), String> {
        if !super::name(&self.name) {
            return Err("Invalid native sphere name".into());
        }
        for (r, lo, hi) in [(self.theta_deg, 0., 180.), (self.phi_deg, -180., 180.)] {
            if r.iter().any(|v| !v.is_finite())
                || r[0] < lo
                || r[1] > hi
                || r[0] >= r[1]
                || r[2] <= 0.
                || (r[1] - r[0]) / r[2] > 10000.
            {
                return Err("Invalid bounded sphere angle range".into());
            }
        }
        Ok(())
    }
    pub fn from_output(output: &Value) -> Result<Self, String> {
        keys(output, &["kind", "format", "target", "properties"])?;
        let p = &output["properties"];
        keys(
            p,
            &[
                "expression",
                "report_name",
                "setup_sweep",
                "source_context",
                "sphere",
            ],
        )?;
        let sphere = &p["sphere"];
        keys(
            sphere,
            &["name", "definition", "coordinate_system", "theta", "phi"],
        )?;
        let name = sphere["name"]
            .as_str()
            .ok_or("Named far-field sphere required")?;
        if output["kind"] != "far_field"
            || output["format"] != "csv"
            || output["target"] != "directivity_pattern"
            || p["expression"] != "db(DirectivityTotal)"
            || p["report_name"] != "Directivity"
            || p["setup_sweep"] != "LastAdaptive"
            || p["source_context"] != "port1:1"
            || !super::name(name)
            || sphere["definition"] != "Theta-Phi"
            || sphere["coordinate_system"] != "Global"
        {
            return Err(
                "Only the original single-port procedural antenna sphere is admitted".into(),
            );
        }
        Ok(Self {
            name: name.into(),
            theta_deg: range(&sphere["theta"], 0., 180.)?,
            phi_deg: range(&sphere["phi"], -180., 180.)?,
        })
    }
    /// Installed Hfss.insert_infinite_sphere props in original insertion order.
    pub fn arguments(&self) -> Value {
        let d = |v: f64| {
            if v.fract() == 0. {
                format!("{v:.1}deg")
            } else {
                format!("{v}deg")
            }
        };
        json!([
            format!("NAME:{}", self.name),
            "UseCustomRadiationSurface:=",
            false,
            "CustomRadiationSurface:=",
            "",
            "CSDefinition:=",
            "Theta-Phi",
            "Polarization:=",
            "Linear",
            "SlantAngle:=",
            "45deg",
            "ThetaStart:=",
            d(self.theta_deg[0]),
            "ThetaStop:=",
            d(self.theta_deg[1]),
            "ThetaStep:=",
            d(self.theta_deg[2]),
            "PhiStart:=",
            d(self.phi_deg[0]),
            "PhiStop:=",
            d(self.phi_deg[1]),
            "PhiStep:=",
            d(self.phi_deg[2]),
            "UseLocalCS:=",
            true,
            "CoordSystem:=",
            "Global"
        ])
    }
}

pub async fn construct(
    c: &mut Client,
    design: &w::Service,
    spheres: &[Sphere],
) -> Result<(), String> {
    if spheres.is_empty() {
        return Ok(());
    }
    let module: w::Returned = c
        .call(design, w::Method::GetModule, w::text("RadField"))
        .await?;
    let module = module.service("aedt.module.Native")?;
    for sphere in spheres {
        sphere.validate()?;
        let _: w::Empty = c
            .call(
                &module,
                w::Method::InsertInfiniteSphereSetup,
                Positional(vec![sphere.arguments()]),
            )
            .await?;
    }
    Ok(())
}

/// Saved project structure used by installed FieldSetup.props:
/// RadField/FarFieldSetups/<name>. Unknown/missing properties fail closed.
pub fn verify_saved(saved: &str, spheres: &[Sphere]) -> Result<(), String> {
    if spheres.is_empty() {
        return Ok(());
    }
    let mut stack = Vec::<String>::new();
    let mut records = BTreeMap::<String, BTreeMap<String, String>>::new();
    for line in saved.lines().map(str::trim) {
        if let Some(name) = line
            .strip_prefix("$begin '")
            .and_then(|s| s.strip_suffix('\''))
        {
            if stack == ["AnsoftProject", "HFSSModel", "RadField", "FarFieldSetups"]
                && records.insert(name.into(), BTreeMap::new()).is_some()
            {
                return Err("Duplicate saved radiation sphere".into());
            }
            stack.push(name.into());
        } else if let Some(name) = line
            .strip_prefix("$end '")
            .and_then(|s| s.strip_suffix('\''))
        {
            if stack.pop().as_deref() != Some(name) {
                return Err("Saved sphere nesting differs".into());
            }
        } else if stack.len() == 5
            && stack[..4] == ["AnsoftProject", "HFSSModel", "RadField", "FarFieldSetups"]
        {
            if let Some((k, v)) = line.split_once('=') {
                if records
                    .get_mut(&stack[4])
                    .ok_or("Missing sphere record")?
                    .insert(k.into(), v.into())
                    .is_some()
                {
                    return Err("Duplicate saved sphere property".into());
                }
            }
        }
    }
    if !stack.is_empty()
        || records.keys().collect::<BTreeSet<_>>() != spheres.iter().map(|s| &s.name).collect()
    {
        return Err("Saved sphere roster differs".into());
    }
    for sphere in spheres {
        sphere.validate()?;
        let data = &records[&sphere.name];
        let args = sphere.arguments();
        for kv in args.as_array().ok_or("Sphere arguments absent")?[1..]
            .as_chunks::<2>()
            .0
        {
            let key = kv[0]
                .as_str()
                .ok_or("Sphere key invalid")?
                .strip_suffix(":=")
                .ok_or("Sphere key suffix invalid")?;
            // v242 omits inactive settings from saved projects. A custom
            // surface is inactive only with its explicit false flag; slant
            // angle is inactive only for explicit Linear polarization.
            if !data.contains_key(key)
                && ((key == "CustomRadiationSurface"
                    && data.get("UseCustomRadiationSurface").map(String::as_str) == Some("false"))
                    || (key == "SlantAngle"
                        && data.get("Polarization").map(String::as_str) == Some("'Linear'")))
            {
                continue;
            }
            let value = data
                .get(key)
                .ok_or_else(|| format!("Saved sphere {key} absent"))?;
            if let Some(expected) = kv[1].as_str().filter(|v| v.ends_with("deg")) {
                if !super::quantity::literal_equal(value, expected, true) {
                    return Err(format!("Saved sphere angle {key} differs"));
                }
            } else {
                let expected = if let Some(s) = kv[1].as_str() {
                    format!("'{s}'")
                } else {
                    kv[1].to_string()
                };
                if value != &expected {
                    return Err(format!("Saved sphere {key} differs"));
                }
            }
        }
    }
    Ok(())
}

/// Independently reopened native OO roster/type, matching installed Hfss's
/// field_setups reader. Remaining angular values are bound to the saved file.
pub async fn readback(
    c: &mut Client,
    design: &w::Service,
    spheres: &[Sphere],
) -> Result<Value, String> {
    if spheres.is_empty() {
        return Ok(json!({"required":false}));
    }
    let radiation: w::Returned = c
        .call(design, w::Method::DesignChildObject, w::text("Radiation"))
        .await?;
    let radiation = radiation.service("aedt.module.Native")?;
    let names: w::Returned = c
        .call(&radiation, w::Method::NativeChildNames, w::Empty {})
        .await?;
    let names = names.array()?;
    let expected: BTreeSet<_> = spheres.iter().map(|s| s.name.as_str()).collect();
    let actual: BTreeSet<_> = names
        .as_array()
        .ok_or("Radiation roster absent")?
        .iter()
        .map(|n| n.as_str().ok_or("Radiation name invalid"))
        .collect::<Result<_, _>>()?;
    if actual != expected {
        return Err("Reopened radiation sphere roster differs".into());
    }
    for sphere in spheres {
        let child: w::Returned = c
            .call(
                &radiation,
                w::Method::NativeChildObject,
                w::text(&sphere.name),
            )
            .await?;
        let child = child.service("aedt.module.Native")?;
        let kind: w::Returned = c
            .call(&child, w::Method::NativePropValue, w::text("Type"))
            .await?;
        if kind.array()? != "Infinite Sphere" {
            return Err("Reopened radiation sphere type differs".into());
        }
    }
    Ok(
        json!({"required":true,"names":names,"type":"Infinite Sphere","angular_property_evidence":"persisted RadField/FarFieldSetups values","native_field_export_executed":false}),
    )
}
