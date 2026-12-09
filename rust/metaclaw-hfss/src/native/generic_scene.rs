//! Model-only generic SimIR preparation. This shares the actual Prepare worker,
//! process ledger and cleanup path. Any requested analysis, source, boundary,
//! mesh or output is rejected, never silently omitted from a partial model.
use super::{generic_geometry as g, materials::Material, scripting::Client, wire as w};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};
pub const SCHEMA: &str = "metaclaw.hfss.native-generic-model/1";
type Result<T> = std::result::Result<T, String>;
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preparation {
    pub schema: String,
    pub run_root: PathBuf,
    pub project_name: String,
    pub design_name: String,
    pub simir: Value,
}
#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub geometry: g::Plan,
    pub materials: Vec<Material>,
    pub bindings: Vec<g::NativeBinding>,
}
impl Preparation {
    pub fn project_path(&self) -> PathBuf {
        self.run_root
            .join("project")
            .join(format!("{}.aedt", self.project_name))
    }
    pub fn validate(&self) -> Result<()> {
        self.plan().map(|_| ())
    }
    pub fn plan(&self) -> Result<Plan> {
        if self.schema != SCHEMA
            || !self.run_root.is_absolute()
            || !super::name(&self.project_name)
            || !super::name(&self.design_name)
        {
            return Err(
                "Explicit generic model schema, absolute root and bounded native names required"
                    .into(),
            );
        }
        if self.run_root.components().any(|v| {
            matches!(
                v,
                std::path::Component::ParentDir | std::path::Component::CurDir
            )
        }) {
            return Err("Model root traversal is forbidden".into());
        }
        super::reject_links(&self.run_root)?;
        for key in ["studies", "excitations", "boundaries", "mesh", "relations"] {
            if self
                .simir
                .get(key)
                .is_some_and(|v| v.as_array().is_none_or(|v| !v.is_empty()))
            {
                return Err(format!(
                    "Generic model-only preparation cannot omit requested {key}; use a complete admitted physical constructor"
                ));
            }
        }
        let geometry = g::Plan::from_simir(&self.simir)?;
        if geometry.nodes.len() > 4096 {
            return Err("Generic native model is bounded to4096 objects".into());
        }
        let rows = self.simir["materials"]
            .as_array()
            .ok_or("Explicit material definitions required")?;
        if rows.len() > 256 {
            return Err("Material bound exceeded".into());
        }
        let mut materials = vec![];
        let mut ids = BTreeMap::new();
        let mut names = BTreeSet::new();
        for row in rows {
            let source_id = row["id"].as_str().ok_or("Material ID absent")?;
            let native = row["backend_names"]["hfss"]
                .as_str()
                .ok_or("Explicit HFSS material name required")?;
            if row["backend_names"]
                .get("ansys_aedt")
                .is_some_and(|v| v != native)
            {
                return Err("Material backend aliases differ".into());
            }
            if !names.insert(native.to_ascii_lowercase())
                || ids.insert(source_id, materials.len()).is_some()
            {
                return Err("Duplicate material binding".into());
            }
            let mut m = Material::from_simir(row)?;
            m.name = native.into();
            m.validate()?;
            for key in [
                "relative_permittivity",
                "relative_permeability",
                "loss_tangent",
            ] {
                if row["domains"]["em"][key]["unit"] != "1" {
                    return Err("Dimensionless material unit differs".into());
                }
            }
            if row["domains"]["em"]["conductivity"]["unit"] != "S/m" {
                return Err("Conductivity unit differs".into());
            }
            materials.push(m);
        }
        let mut bindings = vec![];
        for row in self.simir["nodes"].as_array().ok_or("Nodes absent")? {
            let name = row["id"].as_str().ok_or("Node ID absent")?;
            if !super::name(name) {
                return Err("Generic native node ID requires a bounded native name".into());
            }
            let slots = row["material_slots"]
                .as_array()
                .ok_or("Explicit body material slot required")?;
            if slots.len() != 1 || slots[0]["slot"] != "body" {
                return Err("Exactly one body material per generic object is required".into());
            }
            let source_id = slots[0]["material_id"]
                .as_str()
                .ok_or("Material assignment absent")?;
            let m = &materials[*ids.get(source_id).ok_or("Unknown source material")?];
            // Matches the original installed PyAEDT Material.is_conductor threshold.
            bindings.push(g::NativeBinding {
                node_id: name.into(),
                name: name.into(),
                material: m.name.clone(),
                solve_inside: m.conductivity_s_m < 100000.,
            });
        }
        Ok(Plan {
            geometry,
            materials,
            bindings,
        })
    }
}
async fn open(c: &mut Client, p: &Preparation) -> Result<(w::Service, w::Service, w::Service)> {
    use w::Method as M;
    let project: w::Returned = c
        .call(
            &w::desktop(),
            M::OpenProject,
            w::text(p.project_path().to_str().ok_or("Project path encoding")?),
        )
        .await?;
    let project = project.service("aedt.project.ProjectIDL")?;
    let design: w::Returned = c
        .call(&project, M::SetActiveDesign, w::text(&p.design_name))
        .await?;
    let design = design.service("aedt.hfss.design.HfssDesignIDL")?;
    super::read_constructed_modal(c, &design).await?;
    let editor: w::Returned = c
        .call(&design, M::SetActiveEditor, w::text("3D Modeler"))
        .await?;
    Ok((
        project,
        design,
        editor.service("aedt.geometry3d.Geometry3DIDL")?,
    ))
}
pub async fn construct(
    c: &mut Client,
    p: &Preparation,
    owned_pid: u32,
) -> Result<super::patch::Built> {
    use w::Method as M;
    let plan = p.plan()?;
    let pid: w::Integer = c.call(&w::desktop(), M::GetProcessId, w::Empty {}).await?;
    let busy: w::Boolean = c
        .call(&w::desktop(), M::AreThereSimulationsRunning, w::Empty {})
        .await?;
    if owned_pid == 0
        || pid.value != i32::try_from(owned_pid).map_err(|_| "Owned PID outside native range")?
        || busy.value
    {
        return Err("Generic preparation requires its exact idle owned desktop".into());
    }
    let version: w::Text = c.call(&w::desktop(), M::GetVersion, w::Empty {}).await?;
    if version.value != "2024.2.0" {
        return Err("Native version differs from installed v242 contract".into());
    }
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
    let materials = super::materials::define(c, &project, &plan.materials).await?;
    let constructed = g::construct_geometry(
        c,
        &design,
        &editor,
        owned_pid,
        &plan.geometry,
        &plan.bindings,
    )
    .await?;
    super::scene::call(
        c,
        &project,
        M::SaveAs,
        vec![json!(p.project_path()), json!(false)],
    )
    .await?;
    super::scene::call(
        c,
        &w::desktop(),
        M::CloseProject,
        vec![json!(p.project_name)],
    )
    .await?;
    let (project, design, editor) = open(c, p).await?;
    let reopened = g::readback(c, &editor, &plan.geometry, &plan.bindings).await?;
    let definitions: w::Returned = c
        .call(&project, M::GetDefinitionManager, w::Empty {})
        .await?;
    let definitions = definitions.service("aedt.module.Native")?;
    let manager: w::Returned = c
        .call(&definitions, M::GetManager, w::text("Material"))
        .await?;
    let manager = manager.service("aedt.module.Native")?;
    let mut saved_materials = vec![];
    for m in &plan.materials {
        let raw = super::scene::call(c, &manager, M::MaterialData, vec![json!(m.name)]).await?;
        m.verify(&raw)?;
        saved_materials.push(json!({"material":m.name,"native_definition":raw,"verified":true}));
    }
    for (module, method) in [
        ("BoundarySetup", M::GetExcitations),
        ("BoundarySetup", M::GetBoundaries),
        ("AnalysisSetup", M::GetSetups),
    ] {
        let service: w::Returned = c.call(&design, M::GetModule, w::text(module)).await?;
        let service = service.service("aedt.module.Native")?;
        let raw = super::scene::call(c, &service, method, vec![]).await?;
        if raw.as_array().is_none_or(|v| !v.is_empty()) {
            return Err("Unexpected native source, boundary or setup in model-only project".into());
        }
    }
    let mut parameters = vec![];
    for parameter in &plan.geometry.parameters {
        let v: w::Text = c
            .call(&design, M::GetVariableValue, w::text(&parameter.name))
            .await?;
        if !super::quantity::literal_equal(&v.value, &parameter.expression, true) {
            return Err("Saved parameter expression differs".into());
        }
        parameters.push(json!({"name":parameter.name,"expression":v.value}));
    }
    let objects = reopened["objects"]
        .as_array()
        .ok_or("Native generic object readback absent")?
        .clone();
    Ok(super::patch::Built {
        project,
        design,
        objects,
        evidence: json!({"schema":"metaclaw.hfss.generic-model-readback/1","scope":"model_only_no_physics_or_outputs_requested","plan":plan,"materials":materials,"saved_materials":saved_materials,"constructed":constructed,"reopened":reopened,"saved_parameters":parameters,"saved_project":p.project_path(),"geometry_readback_verified":true,"analysis_calls":0,"solver_execution_verified":false,"scientific_qualification":false}),
    })
}
