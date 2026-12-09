//! Explicit isotropic constant-material construction. This extends the generic
//! unsolved box path; the frozen surface-copper patch path is unchanged.
use super::{
    scripting::{Client, Positional},
    wire as w, BoxSpec,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::BTreeSet, path::PathBuf};
pub const SCHEMA: &str = "metaclaw.hfss.native-material-construction/1";
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub name: String,
    pub relative_permittivity: f64,
    pub relative_permeability: f64,
    pub conductivity_s_m: f64,
    pub dielectric_loss_tangent: f64,
}
impl Material {
    /// Existing canonical SimIR constant EM law; unsupported laws are refused
    /// before any vendor call. Material IDs remain explicit native names.
    pub fn from_simir(value: &Value) -> Result<Self, String> {
        let domains = value["domains"]
            .as_object()
            .ok_or("Source material domains absent")?;
        if domains.len() != 1 || !domains.contains_key("em") {
            return Err(
                "Only electromagnetic material definitions are supported by this path".into(),
            );
        }
        let em = domains["em"].as_object().ok_or("Source EM law absent")?;
        let allowed = [
            "relative_permittivity",
            "relative_permeability",
            "conductivity",
            "loss_tangent",
        ];
        if em.len() != 4 || em.keys().any(|k| !allowed.contains(&k.as_str())) {
            return Err("Exactly four explicit scalar EM laws required".into());
        }
        let scalar = |key: &str| -> Result<f64, String> {
            let v = &em[key];
            if v["kind"] != "constant" {
                return Err(format!("Material {key} law is not constant"));
            }
            v["value"]
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or("Material scalar is not finite".into())
        };
        let result = Self {
            name: value["id"].as_str().ok_or("Material ID absent")?.into(),
            relative_permittivity: scalar("relative_permittivity")?,
            relative_permeability: scalar("relative_permeability")?,
            conductivity_s_m: scalar("conductivity")?,
            dielectric_loss_tangent: scalar("loss_tangent")?,
        };
        result.validate()?;
        Ok(result)
    }
    pub fn validate(&self) -> Result<(), String> {
        if !super::name(&self.name)
            || matches!(
                self.name.to_ascii_lowercase().as_str(),
                "pec" | "vacuum" | "copper"
            )
            || !self.relative_permittivity.is_finite()
            || self.relative_permittivity <= 0.
            || !self.relative_permeability.is_finite()
            || self.relative_permeability <= 0.
            || !self.conductivity_s_m.is_finite()
            || self.conductivity_s_m < 0.
            || !self.dielectric_loss_tangent.is_finite()
            || self.dielectric_loss_tangent < 0.
        {
            return Err("Explicit uniquely named finite passive constant material required; built-ins are not overwritten".into());
        }
        Ok(())
    }
    fn scalars(&self) -> [(&'static str, f64); 4] {
        [
            ("permittivity:=", self.relative_permittivity),
            ("permeability:=", self.relative_permeability),
            ("conductivity:=", self.conductivity_s_m),
            ("dielectric_loss_tangent:=", self.dielectric_loss_tangent),
        ]
    }
    pub fn verify(&self, raw: &Value) -> Result<(), String> {
        self.validate()?;
        let raw = raw
            .as_array()
            .ok_or("Native material definition array absent")?;
        for (key, expected) in self.scalars() {
            let positions: Vec<_> = raw
                .iter()
                .enumerate()
                .filter(|(_, v)| v.as_str() == Some(key))
                .map(|(i, _)| i)
                .collect();
            if positions.len() != 1 {
                return Err(format!("Native material scalar {key} absent or duplicate"));
            }
            let actual = raw
                .get(positions[0] + 1)
                .ok_or("Native scalar missing value")?;
            let unit = if key == "conductivity:=" {
                "S_per_meter"
            } else {
                ""
            };
            let actual = super::quantity::value(actual, unit, false, true)?;
            if key == "conductivity:=" && (actual < 100000.) != (expected < 100000.) {
                return Err(
                    "Native conductivity crosses the declared solve-inside classification".into(),
                );
            }
            if !actual.is_finite() || (actual - expected).abs() > 1e-12 * expected.abs().max(1.) {
                return Err(format!(
                    "Native material scalar {key} differs from its source"
                ));
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preparation {
    pub schema: String,
    pub run_root: PathBuf,
    pub project_name: String,
    pub design_name: String,
    pub materials: Vec<Material>,
    pub objects: Vec<BoxSpec>,
}
impl Preparation {
    pub fn model(&self) -> super::Preparation {
        super::Preparation {
            schema: super::PREPARATION_SCHEMA.into(),
            run_root: self.run_root.clone(),
            project_name: self.project_name.clone(),
            design_name: self.design_name.clone(),
            solution_type: "DrivenModal".into(),
            objects: self.objects.clone(),
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA || self.materials.is_empty() || self.materials.len() > 32 {
            return Err(
                "Explicit native material construction schema and 1..32 materials required".into(),
            );
        }
        let mut names = BTreeSet::new();
        for m in &self.materials {
            m.validate()?;
            if !names.insert(m.name.to_ascii_lowercase()) {
                return Err("Case-insensitive material collision".into());
            }
        }
        let mut shape_validation = self.model();
        for b in &mut shape_validation.objects {
            if !self.materials.iter().any(|m| m.name == b.material) || !b.solve_inside {
                return Err("Each volume needs an exact declared material and solve_inside=true; no implicit surface/PEC substitution".into());
            }
            // Only the existing bounded geometry/name/path validator uses this
            // carrier. The actual native model always receives the source name.
            b.material = "vacuum".into();
        }
        shape_validation.validate()
    }
}

pub async fn define(
    c: &mut Client,
    project: &w::Service,
    materials: &[Material],
) -> Result<Value, String> {
    let defs: w::Returned = c
        .call(project, w::Method::GetDefinitionManager, w::Empty {})
        .await?;
    let defs = defs.service("aedt.module.Native")?;
    let manager: w::Returned = c
        .call(&defs, w::Method::GetManager, w::text("Material"))
        .await?;
    let manager = manager.service("aedt.module.Native")?;
    let mut rows = Vec::new();
    for m in materials {
        m.validate()?;
        let mut args = vec![
            json!(format!("NAME:{}", m.name)),
            json!("CoordinateSystemType:="),
            json!("Cartesian"),
            json!("BulkOrSurfaceType:="),
            json!(1),
            json!(["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]]),
        ];
        for (key, value) in m.scalars() {
            args.push(json!(key));
            args.push(json!(value.to_string()));
        }
        let created: w::Text = c
            .call(
                &defs,
                w::Method::AddMaterial,
                Positional(vec![Value::Array(args)]),
            )
            .await?;
        if created.value != m.name {
            return Err("Native created material name differs from its source".into());
        }
        let raw: w::Returned = c
            .call(&manager, w::Method::MaterialData, w::text(&m.name))
            .await?;
        let raw = raw.array()?;
        m.verify(&raw)?;
        rows.push(json!({"source":m,"native_definition":raw,"verified":true}));
    }
    Ok(
        json!({"schema":"metaclaw.hfss.native-material-readback/1","definitions":rows,
        "constant_isotropic_only":true,"source_assignment_verified_separately":true}),
    )
}
