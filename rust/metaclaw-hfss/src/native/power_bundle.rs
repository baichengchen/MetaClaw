//! Explicit finite-conductor power orchestration on an already owned, verified
//! saved solution. This source extension is not an independently qualified
//! reference or a replacement for a requested interior sampling surface.
use super::{
    materials::Material, network_export, power, power_faces, scripting::Client, wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::BTreeSet, io::Read, path::Path};
pub const SCHEMA: &str = "metaclaw.hfss.finite-power-bundle/1";
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Conductor {
    SurfaceImpedance,
    Volume,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub object: String,
    pub material: Material,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub network: network_export::Request,
    pub conductor: Conductor,
    /// Native survivors only. Union/source proofs belong to the scene owner;
    /// duplicate aliases never imply that a conductor may be omitted.
    pub copper: Vec<Owner>,
    pub dielectrics: Vec<Owner>,
    pub exterior: Owner,
    pub exterior_bounds_mm: [f64; 6],
    pub power_frequencies_hz: Option<Vec<f64>>,
    pub physical_incident_power_w: Option<f64>,
    /// Literal scope; an interior closed-box request cannot use this path.
    pub radiation_scope: String,
}
impl Request {
    /// FieldsReporter uses the original spaced setup/sweep spelling, unlike
    /// ExportNetworkData's compact solution token.
    pub fn field_solution(&self) -> String {
        format!("{} : {}", self.network.setup_name, self.network.sweep_name)
    }
    pub fn selected(&self) -> Result<Vec<(usize, f64)>, String> {
        self.network.validate()?;
        if self.schema != SCHEMA
            || self.network.port_names.len() != 1
            || self.network.sources[0].power_w <= 0.
            || self.radiation_scope != "native_exterior_six_cartesian_faces"
            || self.copper.is_empty()
            || self.dielectrics.is_empty()
            || self.copper.len() + self.dielectrics.len() > 64
            || self
                .physical_incident_power_w
                .is_some_and(|v| !v.is_finite() || v <= 0.)
        {
            return Err("Finite-copper/dielectric owners, single incident port and explicit exterior-only radiation scope required".into());
        }
        let mut names = BTreeSet::new();
        for o in self
            .copper
            .iter()
            .chain(&self.dielectrics)
            .chain(std::iter::once(&self.exterior))
        {
            o.material.validate()?;
            if !super::name(&o.object) || !names.insert(&o.object) {
                return Err("Power requires unique native physical owners; union aliases must already be proved by the scene owner".into());
            }
        }
        if self
            .copper
            .iter()
            .any(|o| o.material.conductivity_s_m <= 0.)
        {
            return Err("Zero-conductivity or PEC copper substitution refused".into());
        }
        let vacuum = &self.exterior.material;
        if vacuum.relative_permittivity != 1.
            || vacuum.relative_permeability != 1.
            || vacuum.conductivity_s_m != 0.
            || vacuum.dielectric_loss_tangent != 0.
        {
            return Err("Radiation exterior must be explicitly declared vacuum".into());
        }
        let frequencies = power::selected_frequencies(
            &self.network.frequencies_hz,
            self.power_frequencies_hz.as_deref(),
        )?;
        for &(_, frequency) in &frequencies {
            self.faces(frequency, 0).validate()?;
        }
        Ok(frequencies)
    }
    pub fn losses(&self, copper: bool, index: usize, frequency_hz: f64) -> power::LossBatch {
        let owners = if copper {
            &self.copper
        } else {
            &self.dielectrics
        };
        let label = if copper {
            "copper_loss_w"
        } else {
            "dielectric_loss_w"
        };
        power::LossBatch {
            kind: if copper {
                match self.conductor {
                    Conductor::SurfaceImpedance => power::Kind::CopperSurface,
                    Conductor::Volume => power::Kind::CopperVolume,
                }
            } else {
                power::Kind::DielectricVolume
            },
            owners: owners.iter().map(|o| o.object.clone()).collect(),
            filenames: (0..owners.len())
                .map(|i| format!("{index:03}-{label}-{i:03}.fld"))
                .collect(),
            solution: self.field_solution(),
            frequency_hz,
            require_each_nonnegative: false,
        }
    }
    pub fn faces(&self, frequency_hz: f64, index: usize) -> power_faces::Request {
        power_faces::Request {
            region: self.exterior.object.clone(),
            bounds_mm: self.exterior_bounds_mm,
            solution: self.field_solution(),
            frequency_hz,
            filename_prefix: format!("{index:03}-"),
        }
    }
}
/// Validate raw native material and assignment values, not wrapper caches.
pub fn verify_material(
    owner: &Owner,
    inside: bool,
    material: &Value,
    raw_inside: &Value,
    definition: &Value,
) -> Result<(), String> {
    let name = material
        .as_str()
        .ok_or("Native material assignment absent")?
        .trim_matches('"');
    let observed = raw_inside
        .as_bool()
        .or_else(|| {
            raw_inside
                .as_str()
                .and_then(|v| match v.to_ascii_lowercase().as_str() {
                    "true" => Some(true),
                    "false" => Some(false),
                    _ => None,
                })
        })
        .ok_or("Native Solve Inside absent")?;
    let raw = definition
        .as_array()
        .ok_or("Native material definition absent")?;
    if name != owner.material.name
        || observed != inside
        || raw.first() != Some(&json!(format!("NAME:{}", owner.material.name)))
    {
        return Err(
            "Native finite-material assignment, definition name or Solve Inside differs".into(),
        );
    }
    for child in raw.iter().filter_map(Value::as_array) {
        if child.first().and_then(Value::as_str).is_some_and(|name| {
            [
                "NAME:ModifierData",
                "NAME:permittivity",
                "NAME:permeability",
                "NAME:conductivity",
                "NAME:dielectric_loss_tangent",
            ]
            .contains(&name)
        }) {
            return Err("Power material modifier/tensor cannot be silently ignored".into());
        }
    }
    owner.material.verify(definition)
}
async fn materials(
    c: &mut Client,
    project: &w::Service,
    editor: &w::Service,
    request: &Request,
) -> Result<Value, String> {
    let defs: w::Returned = c
        .call(project, w::Method::GetDefinitionManager, w::Empty {})
        .await?;
    let defs = defs.service("aedt.module.Native")?;
    let manager: w::Returned = c
        .call(&defs, w::Method::GetManager, w::text("Material"))
        .await?;
    let manager = manager.service("aedt.module.Native")?;
    let solids: w::Returned = c
        .call(editor, w::Method::GetObjectsInGroup, w::text("Solids"))
        .await?;
    let solids = solids.array()?;
    let solids = solids.as_array().ok_or("Native solid roster absent")?;
    let mut rows = vec![];
    for (owner, inside) in request
        .copper
        .iter()
        .map(|o| (o, request.conductor == Conductor::Volume))
        .chain(request.dielectrics.iter().map(|o| (o, true)))
        .chain(std::iter::once((&request.exterior, true)))
    {
        if solids.iter().filter(|v| **v == owner.object).count() != 1 {
            return Err("Power owner is not one native solid".into());
        }
        let property = |name: &str| w::Property {
            tab: "Geometry3DAttributeTab".into(),
            server: owner.object.clone(),
            property: name.into(),
        };
        let material: w::Text = c
            .call(editor, w::Method::GetPropertyValue, property("Material"))
            .await?;
        let solve_inside: w::Text = c
            .call(
                editor,
                w::Method::GetPropertyValue,
                property("Solve Inside"),
            )
            .await?;
        let raw: w::Returned = c
            .call(
                &manager,
                w::Method::MaterialData,
                w::text(&owner.material.name),
            )
            .await?;
        let raw = raw.array()?;
        verify_material(
            owner,
            inside,
            &json!(material.value),
            &json!(solve_inside.value),
            &raw,
        )?;
        rows.push(json!({"owner":owner,"expected_solve_inside":inside,"raw_material":material.value,"raw_solve_inside":solve_inside.value,"native_definition":raw}));
    }
    Ok(json!(rows))
}
pub fn aggregate(
    request: &Request,
    s11: &[[f64; 2]],
    root: &Path,
    rows: &[Value],
) -> Result<Value, String> {
    let selected = request.selected()?;
    if rows.len() != selected.len() || s11.len() != request.network.frequencies_hz.len() {
        return Err("Power/RF frequency coverage differs".into());
    }
    let mut channels = vec![];
    let mut physical = vec![];
    for (&(index, frequency), row) in selected.iter().zip(rows) {
        if row["rf_index"] != index || row["frequency_hz"] != frequency {
            return Err("Power RF index/frequency differs".into());
        }
        let copper: Vec<power::Record> =
            serde_json::from_value(row["copper"].clone()).map_err(|e| e.to_string())?;
        let dielectric: Vec<power::Record> =
            serde_json::from_value(row["dielectric"].clone()).map_err(|e| e.to_string())?;
        let copper = request
            .losses(true, index, frequency)
            .total(root, &copper)?;
        let dielectric = request
            .losses(false, index, frequency)
            .total(root, &dielectric)?;
        let faces: Vec<power_faces::FaceRecord> =
            serde_json::from_value(row["faces"]["faces"].clone()).map_err(|e| e.to_string())?;
        let expected_faces = request.faces(frequency, index);
        if row["faces"]["request"] != json!(expected_faces)
            || row["faces"]["objects_before"] != row["faces"]["objects_after"]
        {
            return Err("Power exterior request or geometry roster changed".into());
        }
        let diagnostic: power::Record =
            serde_json::from_value(row["whole_region_normal_diagnostic"].clone())
                .map_err(|e| e.to_string())?;
        let whole = power::Integral {
            kind: power::Kind::NativeNormalFlux,
            object: request.exterior.object.clone(),
            solution: request.field_solution(),
            frequency_hz: frequency,
        };
        if diagnostic
            != whole.record(
                diagnostic.value_w,
                &root.join(format!("{index:03}-radiated_power_w-000.fld")),
            )?
        {
            return Err("Whole-region diagnostic source/raw identity differs".into());
        }
        let totals = power_faces::totals(&request.faces(frequency, index), root, &faces)?;
        if totals != row["faces"]["totals"] || row["faces"]["all_owned_selections_removed"] != true
        {
            return Err("Power face totals or cleanup differ".into());
        }
        let radiation = totals["signed_cartesian_sum_w"]
            .as_f64()
            .ok_or("Radiation absent")?;
        let native = power::channels(
            frequency,
            request.network.sources[0].power_w,
            s11[index],
            radiation,
            copper,
            dielectric,
        )?;
        if let Some(incident) = request.physical_incident_power_w {
            let scale = incident / native.incident_power_w;
            physical.push(json!({"incident_power_w":incident,"accepted_power_w":native.accepted_power_w*scale,"radiated_power_w":radiation*scale,"copper_loss_w":copper*scale,"dielectric_loss_w":dielectric*scale}));
        }
        channels.push(native);
    }
    Ok(
        json!({"channels":channels,"physical_source_powers":if request.physical_incident_power_w.is_some(){Some(physical)}else{None},"radiation_extraction_method":"sum_of_six_outward_cartesian_face_integrals","radiation_from_balance_remainder":false,"scientific_qualification":false}),
    )
}
/// Exact single-port native source and network outputs must already belong to
/// this owned saved design. The scene caller is responsible for matching its
/// geometry/union/source contract before invoking this output primitive.
pub async fn export(
    c: &mut Client,
    project: &w::Service,
    design: &w::Service,
    network_root: &Path,
    root: &Path,
    request: &Request,
    network_receipt: &Value,
) -> Result<Value, String> {
    let selected = request.selected()?;
    network_export::verify_saved(network_root, &request.network, network_receipt)?;
    super::reject_links(root)?;
    if !root.is_absolute() || root.exists() {
        return Err("New owned power bundle directory required".into());
    }
    let editor: w::Returned = c
        .call(design, w::Method::SetActiveEditor, w::text("3D Modeler"))
        .await?;
    let editor = editor.service("aedt.geometry3d.Geometry3DIDL")?;
    let units: w::Text = c
        .call(&editor, w::Method::GetModelUnits, w::Empty {})
        .await?;
    if units.value != "mm" {
        return Err("Power geometry requires exact mm native readback".into());
    }
    let before = materials(c, project, &editor, request).await?;
    let solution: w::Returned = c
        .call(design, w::Method::GetModule, w::text("Solutions"))
        .await?;
    let solution = solution.service("aedt.module.Native")?;
    let source_before = super::saved_outputs::source(c, &solution).await?;
    request.network.validate_source(&source_before)?;
    let calc: w::Returned = c
        .call(design, w::Method::GetModule, w::text("FieldsReporter"))
        .await?;
    let calc = calc.service("aedt.module.Native")?;
    let (network, _) = request.network.read_network(network_root)?;
    let s11 = network.s_pairs.iter().map(|m| m[0][0]).collect::<Vec<_>>();
    std::fs::create_dir(root).map_err(|e| e.to_string())?;
    let mut rows = vec![];
    for (index, frequency) in selected {
        let (_, copper) =
            power::export_losses(c, &calc, root, &request.losses(true, index, frequency)).await?;
        let (_, dielectric) =
            power::export_losses(c, &calc, root, &request.losses(false, index, frequency)).await?;
        let whole = power::Integral {
            kind: power::Kind::NativeNormalFlux,
            object: request.exterior.object.clone(),
            solution: request.field_solution(),
            frequency_hz: frequency,
        };
        let diagnostic = power::export(
            c,
            &calc,
            &root.join(format!("{index:03}-radiated_power_w-000.fld")),
            &whole,
        )
        .await?;
        let faces =
            power_faces::export(c, &editor, &calc, root, &request.faces(frequency, index)).await?;
        rows.push(json!({"rf_index":index,"frequency_hz":frequency,"copper":copper,"dielectric":dielectric,"whole_region_normal_diagnostic":diagnostic,"faces":faces}));
    }
    let after = materials(c, project, &editor, request).await?;
    let source_after = super::saved_outputs::source(c, &solution).await?;
    if !super::saved_outputs::source_readback_equal(&source_after, &source_before)
        || before != after
    {
        return Err("Power source/material assignment changed during extraction".into());
    }
    let result = json!({"schema":"metaclaw.hfss.finite-power-result/1","request":request,"original_solve_id":request.network.original_solve_id,"network_receipt":network_receipt,"materials_before":before,"materials_after":after,"source_before":source_before,"source_after":source_after,"rows":rows,"power":aggregate(request,&s11,root,&rows)?,"analyze_calls":0,"fresh_solve":false,"scientific_qualification":false});
    metaclaw_runtime::atomic_json_new(&root.join("FINITE_POWER.json"), &result)
        .map_err(|e| e.to_string())?;
    verify_saved(network_root, root, request, &result)?;
    Ok(result)
}

pub fn verify_saved(
    network_root: &Path,
    root: &Path,
    request: &Request,
    result: &Value,
) -> Result<(), String> {
    request.selected()?;
    super::reject_links(root)?;
    let file = root.join("FINITE_POWER.json");
    super::reject_links(&file)?;
    let mut bytes = vec![];
    std::fs::File::open(file)
        .map_err(|e| e.to_string())?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err("Power receipt exceeds16MiB".into());
    }
    let saved: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if saved != *result
        || result["schema"] != "metaclaw.hfss.finite-power-result/1"
        || result["request"] != json!(request)
        || result["original_solve_id"] != request.network.original_solve_id
        || result["analyze_calls"] != 0
        || result["fresh_solve"] != false
        || result["scientific_qualification"] != false
        || result["materials_before"] != result["materials_after"]
        || result["source_before"] != result["source_after"]
    {
        return Err("Power retained request, source, material or scope differs".into());
    }
    network_export::verify_saved(network_root, &request.network, &result["network_receipt"])?;
    request.network.validate_source(&result["source_before"])?;
    let owners = request
        .copper
        .iter()
        .map(|o| (o, request.conductor == Conductor::Volume))
        .chain(request.dielectrics.iter().map(|o| (o, true)))
        .chain(std::iter::once((&request.exterior, true)))
        .collect::<Vec<_>>();
    let raw = result["materials_before"]
        .as_array()
        .ok_or("Power material roster absent")?;
    if raw.len() != owners.len() {
        return Err("Power material coverage incomplete".into());
    }
    for ((owner, inside), row) in owners.iter().zip(raw) {
        if row["owner"] != json!(owner) || row["expected_solve_inside"] != *inside {
            return Err("Power material owner order differs".into());
        }
        verify_material(
            owner,
            *inside,
            &row["raw_material"],
            &row["raw_solve_inside"],
            &row["native_definition"],
        )?;
    }
    let rows = result["rows"].as_array().ok_or("Power rows absent")?;
    let (network, _) = request.network.read_network(network_root)?;
    let s11 = network.s_pairs.iter().map(|m| m[0][0]).collect::<Vec<_>>();
    if result["power"] != aggregate(request, &s11, root, rows)? {
        return Err("Power channels differ from independent retained inputs".into());
    }
    for row in rows {
        let mut records: Vec<power::Record> =
            serde_json::from_value(row["copper"].clone()).map_err(|e| e.to_string())?;
        records.extend(
            serde_json::from_value::<Vec<power::Record>>(row["dielectric"].clone())
                .map_err(|e| e.to_string())?,
        );
        records.push(
            serde_json::from_value(row["whole_region_normal_diagnostic"].clone())
                .map_err(|e| e.to_string())?,
        );
        for face in
            serde_json::from_value::<Vec<power_faces::FaceRecord>>(row["faces"]["faces"].clone())
                .map_err(|e| e.to_string())?
        {
            records.push(face.cartesian);
            records.push(face.native_normal);
        }
        for record in records {
            if power::read_scalar(&record.raw_path)?.to_bits() != record.value_w.to_bits() {
                return Err("Power raw native integral differs from recorded scalar".into());
            }
        }
    }
    Ok(())
}
