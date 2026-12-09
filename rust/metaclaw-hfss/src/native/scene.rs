//! Source-driven construction for existing procedural planar PCB and antenna
//! families. This is a bounded SimIR subset, not a new physics IR.
//! All requested outputs remain in the source; preparation never implies solve
//! or export support. The frozen campaign patch constructor is separate.
use super::{
    materials::Material,
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};
pub const SCHEMA: &str = "metaclaw.hfss.native-simir-scene/1";
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preparation {
    pub schema: String,
    pub run_root: PathBuf,
    pub project_name: String,
    pub design_name: String,
    pub simir: Value,
}

pub(super) fn mm(v: f64) -> String {
    format!("{v:.17e}mm")
}
/// Original create_rectangle width/height ordering: YZ -> (Y,Z), ZX ->
/// (Z,X), XY -> (X,Y). The source plane is fixed by its zero-width normal coordinate.
pub fn rectangle_parameters(d: [f64; 6]) -> Result<Value, String> {
    if d.iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite port rectangle".into());
    }
    let (u, v, normal) = if d[0] == d[3] && d[1] < d[4] && d[2] < d[5] {
        (1, 2, "X")
    } else if d[1] == d[4] && d[0] < d[3] && d[2] < d[5] {
        (2, 0, "Y")
    } else if d[2] == d[5] && d[0] < d[3] && d[1] < d[4] {
        (0, 1, "Z")
    } else {
        return Err("Only nondegenerate axis-aligned port rectangles are admitted".into());
    };
    Ok(json!([
        "NAME:RectangleParameters",
        "IsCovered:=",
        true,
        "XStart:=",
        mm(d[0]),
        "YStart:=",
        mm(d[1]),
        "ZStart:=",
        mm(d[2]),
        "Width:=",
        mm(d[u + 3] - d[u]),
        "Height:=",
        mm(d[v + 3] - d[v]),
        "WhichAxis:=",
        normal
    ]))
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
pub(super) async fn call(
    c: &mut Client,
    service: &w::Service,
    method: w::Method,
    args: Vec<Value>,
) -> Result<Value, String> {
    let r: w::Returned = c.call(service, method, Positional(args)).await?;
    r.array()
}
async fn module(c: &mut Client, design: &w::Service, name: &str) -> Result<w::Service, String> {
    let r: w::Returned = c.call(design, w::Method::GetModule, w::text(name)).await?;
    r.service("aedt.module.Native")
}
async fn bounds(
    c: &mut Client,
    editor: &w::Service,
    name: &str,
    expected: [f64; 6],
) -> Result<Value, String> {
    let value = call(
        c,
        editor,
        w::Method::GetObjectBoundingBox,
        vec![json!(name)],
    )
    .await?;
    let actual = a(&value)?;
    check(actual.len() == 6, "Native bound count differs")?;
    for (v, e) in actual.iter().zip(expected) {
        let v = super::quantity::value(v, "", false, false)?;
        check(
            v.is_finite() && close(v, e),
            "Native geometry bounds differ",
        )?;
    }
    Ok(value)
}
pub fn validate_source(plan: &Plan, source: &Value) -> Result<(), String> {
    if let Some(cell) = &plan.unit_cell {
        return cell.validate_source_roster(source);
    }
    let names = a(&source["sources"])?;
    let modes = a(&source["modes"])?;
    let powers = a(&source["magnitudes"])?;
    let phases = a(&source["phases"])?;
    check(
        [names.len(), modes.len(), powers.len(), phases.len()]
            .iter()
            .all(|n| *n == plan.ports.len()),
        "Native source roster length differs",
    )?;
    let mut seen = BTreeSet::new();
    for i in 0..names.len() {
        let name = s(&names[i])?;
        check(seen.insert(name), "Duplicate native source")?;
        let p = plan
            .ports
            .iter()
            .find(|p| p.id == name)
            .ok_or("Undeclared native source")?;
        check(modes[i] == "1", "Native source mode differs")?;
        for (raw, unit, expected) in [
            (&powers[i], "W", p.power_w),
            (&phases[i], "deg", p.phase_deg),
        ] {
            let actual = super::quantity::exact(s(raw)?, unit)?;
            check(
                actual.is_finite()
                    && if plan
                        .canonical
                        .as_ref()
                        .is_some_and(|p| p.preserve_native_source_defaults)
                    {
                        unit != "W" || actual >= 0.
                    } else {
                        close(actual, expected)
                    },
                "Native source amplitude/phase differs",
            )?;
        }
    }
    check(
        (plan.canonical.is_some()
            && (source["port_post_processing"] == true
                || source["port_post_processing"].as_f64() == Some(1.)))
            || source["port_post_processing"] == false
            || source["port_post_processing"].as_f64() == Some(0.),
        "Unexpected source postprocessing",
    )
}

/// Common owned worker invokes this only after license/resource/path admission.
pub async fn construct(c: &mut Client, p: &Preparation) -> Result<super::patch::Built, String> {
    use w::Method as M;
    let plan = p.plan()?;
    let version: w::Text = c.call(&w::desktop(), M::GetVersion, w::Empty {}).await?;
    check(version.value == "2024.2.0", "Native version differs")?;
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
    call(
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
    let materials = super::materials::define(c, &project, &plan.materials).await?;
    let region = Solid {
        id: format!("{}_Region", plan.radiation_id),
        bounds_mm: plan.exterior_mm,
        material: "vacuum".into(),
        solve_inside: true,
    };
    let native_open = plan
        .canonical
        .as_ref()
        .is_some_and(|p| p.native_open_region);
    for solid in plan.solids.iter().chain((!native_open).then_some(&region)) {
        let d = solid.bounds_mm;
        let result = call(
            c,
            &editor,
            M::CreateBox,
            vec![
                json!([
                    "NAME:BoxParameters",
                    "XPosition:=",
                    mm(d[0]),
                    "YPosition:=",
                    mm(d[1]),
                    "ZPosition:=",
                    mm(d[2]),
                    "XSize:=",
                    mm(d[3] - d[0]),
                    "YSize:=",
                    mm(d[4] - d[1]),
                    "ZSize:=",
                    mm(d[5] - d[2])
                ]),
                attrs(&solid.id, &solid.material, solid.solve_inside),
            ],
        )
        .await?;
        check(result == solid.id, "Native box name differs")?;
    }
    let boundary = module(c, &design, "BoundarySetup").await?;
    if let Some(policy) = &plan.canonical {
        for sheet in &policy.perfect_sheets {
            let result = call(
                c,
                &editor,
                M::CreateRectangle,
                vec![
                    rectangle_parameters(sheet.bounds_mm)?,
                    attrs(&sheet.id, "vacuum", true),
                ],
            )
            .await?;
            check(
                result == sheet.id,
                "Native canonical conductor sheet name differs",
            )?;
            call(
                c,
                &boundary,
                M::AssignPerfectE,
                vec![json!([
                    format!("NAME:{}", sheet.boundary),
                    "Objects:=",
                    [sheet.id],
                    "InfGroundPlane:=",
                    false
                ])],
            )
            .await?;
        }
    }
    for port in &plan.ports {
        let result = call(
            c,
            &editor,
            M::CreateRectangle,
            vec![
                rectangle_parameters(port.bounds_mm)?,
                attrs(&port.sheet, "vacuum", true),
            ],
        )
        .await?;
        check(result == port.sheet, "Native port-sheet name differs")?;
        let impedance = format!("{}ohm", port.impedance_ohm);
        call(
            c,
            &boundary,
            M::AssignLumpedPort,
            vec![json!([
                format!("NAME:{}", port.id),
                "Objects:=",
                [port.sheet],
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
                            port.line_mm[0].map(mm),
                            "End:=",
                            port.line_mm[1].map(mm)
                        ],
                        "AlignmentGroup:=",
                        0,
                        "CharImp:=",
                        "Zpi",
                        "RenormImp:=",
                        impedance
                    ]
                ],
                "ShowReporterFilter:=",
                false,
                "ReporterFilter:=",
                [true],
                "Impedance:=",
                impedance
            ])],
        )
        .await?;
    }
    if let Some(cell) = &plan.unit_cell {
        super::unitcell::construct(c, &editor, &boundary, &region.id, cell).await?;
    } else if native_open {
        let model_setup = module(c, &design, "ModelSetup").await?;
        call(
            c,
            &model_setup,
            M::CreateOpenRegion,
            vec![json!([
                "NAME:Settings",
                "OpFreq:=",
                format!("{}Hz", plan.setup.frequency_hz),
                "Boundary:=",
                "Radiation",
                "ApplyInfiniteGP:=",
                false
            ])],
        )
        .await?;
    } else {
        call(
            c,
            &boundary,
            M::AssignRadiation,
            vec![json!([
                format!("NAME:{}", plan.radiation_id),
                "Objects:=",
                [region.id],
                "IsFssReference:=",
                false,
                "IsForPML:=",
                false
            ])],
        )
        .await?;
    }
    let solutions = module(c, &design, "Solutions").await?;
    if plan.unit_cell.is_none() && plan.canonical.is_none() {
        let assignment = super::unit_sources::Assignment {
            sources: plan
                .ports
                .iter()
                .map(|port| super::unit_sources::Source {
                    source_id: port.id.clone(),
                    native_name: port.id.clone(),
                    power_w: port.power_w,
                    phase_deg: port.phase_deg,
                })
                .collect(),
            include_port_post_processing: false,
        };
        super::unit_sources::apply(c, &design, &solutions, &assignment).await?;
    }
    let source = super::saved_outputs::source(c, &solutions).await?;
    if plan.unit_cell.is_some() || plan.canonical.is_some() {
        metaclaw_runtime::atomic_json_new(
            &p.run_root.join("scene-construction-source.json"),
            &source,
        )
        .map_err(|e| e.to_string())?;
    } else {
        validate_source(&plan, &source)?;
    }
    let analysis = module(c, &design, "AnalysisSetup").await?;
    let setup = &plan.setup;
    call(
        c,
        &analysis,
        M::InsertSetup,
        vec![
            json!("HfssDriven"),
            json!([
                format!("NAME:{}", setup.id),
                "SolveType:=",
                "Single",
                "Frequency:=",
                format!("{}Hz", setup.frequency_hz),
                "MaxDeltaS:=",
                setup.max_delta_s,
                "PortsOnly:=",
                false,
                "UseMatrixConv:=",
                false,
                "MaximumPasses:=",
                setup.maximum_passes,
                "MinimumPasses:=",
                setup.minimum_passes,
                "MinimumConvergedPasses:=",
                setup.minimum_converged_passes,
                "PercentRefinement:=",
                setup.percent_refinement,
                "IsEnabled:=",
                true,
                ["NAME:MeshLink", "ImportMesh:=", false],
                "BasisOrder:=",
                setup.basis_order,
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
    for sweep in &setup.sweeps {
        call(
            c,
            &analysis,
            M::InsertFrequencySweep,
            vec![
                json!(setup.id),
                json!([
                    format!("NAME:{}", sweep.name),
                    "IsEnabled:=",
                    true,
                    "RangeType:=",
                    "LinearCount",
                    "RangeStart:=",
                    format!("{}Hz", sweep.start_hz),
                    "RangeEnd:=",
                    format!("{}Hz", sweep.stop_hz),
                    "RangeCount:=",
                    sweep.points,
                    "Type:=",
                    "Discrete",
                    "SaveFields:=",
                    sweep.save_fields,
                    "SaveRadFields:=",
                    sweep.save_rad_fields,
                    "ExtrapToDC:=",
                    false
                ]),
            ],
        )
        .await?;
    }
    let mesh = module(c, &design, "MeshSetup").await?;
    for m in &plan.mesh {
        call(
            c,
            &mesh,
            M::AssignLengthOp,
            vec![json!([
                format!("NAME:{}", m.id),
                "Type:=",
                "LengthBased",
                "RefineInside:=",
                m.inside,
                "Enabled:=",
                true,
                "Objects:=",
                [m.target],
                "RestrictElem:=",
                false,
                "NumMaxElem:=",
                "1000",
                "RestrictLength:=",
                true,
                "MaxLength:=",
                mm(m.max_length_mm)
            ])],
        )
        .await?;
    }
    super::radiation::construct(c, &design, &plan.far_field_spheres).await?;
    // Save then reopen; all final geometry/property evidence is read from the
    // persisted native model, not a construction cache.
    call(
        c,
        &project,
        M::SaveAs,
        vec![json!(p.project_path()), json!(false)],
    )
    .await?;
    call(
        c,
        &w::desktop(),
        M::CloseProject,
        vec![json!(p.project_name)],
    )
    .await?;
    let mut built = open_saved(c, p).await?;
    check(
        super::saved_outputs::source_readback_equal(&built.evidence["reopened_source"], &source),
        "Native source changed across saved project reopening",
    )?;
    built.evidence["scope"] = json!("Unsolved native canonical scene construction");
    built.evidence["materials"] = materials;
    built.evidence["source"] = source;
    Ok(built)
}

/// Open an already saved owned copy and verify the complete admitted scene.
/// Does not create, modify, save or analyze its project.
pub async fn open_saved(c: &mut Client, p: &Preparation) -> Result<super::patch::Built, String> {
    use w::Method as M;
    let plan = p.plan()?;
    let mut region = Solid {
        id: format!("{}_Region", plan.radiation_id),
        bounds_mm: plan.exterior_mm,
        material: "vacuum".into(),
        solve_inside: true,
    };
    let saved = std::fs::read_to_string(p.project_path()).map_err(|e| e.to_string())?;
    super::radiation::verify_saved(&saved, &plan.far_field_spheres)?;
    let mut ordered_endpoints = Vec::new();
    for port in &plan.ports {
        let endpoints = super::patch::saved_named_port_endpoints(&saved, &port.id)?;
        check(
            endpoints
                .iter()
                .zip(port.line_mm)
                .all(|((_, a), b)| a.iter().zip(b).all(|(a, b)| close(*a, b))),
            "Persisted ordered integration line differs",
        )?;
        ordered_endpoints.push(json!({"port":port.id,"endpoints":endpoints}));
    }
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
    let editor = editor.service("aedt.geometry3d.Geometry3DIDL")?;
    let units: w::Text = c.call(&editor, M::GetModelUnits, w::Empty {}).await?;
    check(units.value == "mm", "Saved canonical model units differ")?;
    let boundary = module(c, &design, "BoundarySetup").await?;
    let mut radiation_name = plan.radiation_id.clone();
    if plan
        .canonical
        .as_ref()
        .is_some_and(|p| p.native_open_region)
    {
        (region, radiation_name) =
            super::canonical_design::read_open_region(c, &editor, &boundary, &plan).await?;
    }
    let mut objects = Vec::new();
    for solid in plan.solids.iter().chain(std::iter::once(&region)) {
        let bb = bounds(c, &editor, &solid.id, solid.bounds_mm).await?;
        let get = |key: &str| w::Property {
            tab: "Geometry3DAttributeTab".into(),
            server: solid.id.clone(),
            property: key.into(),
        };
        let material: w::Text = c
            .call(&editor, M::GetPropertyValue, get("Material"))
            .await?;
        let inside: w::Text = c
            .call(&editor, M::GetPropertyValue, get("Solve Inside"))
            .await?;
        check(
            material.value.trim_matches('"') == solid.material
                && inside.value.to_ascii_lowercase() == solid.solve_inside.to_string(),
            "Persisted native material/representation differs",
        )?;
        objects.push(json!({"name":solid.id,"material":material.value,"solve_inside":inside.value,"native_bounds":bb}));
    }
    for (group, expected) in [
        (
            "Solids",
            plan.solids
                .iter()
                .map(|v| v.id.as_str())
                .chain(std::iter::once(region.id.as_str()))
                .collect::<BTreeSet<_>>(),
        ),
        (
            "Sheets",
            plan.ports
                .iter()
                .map(|v| v.sheet.as_str())
                .chain(
                    plan.canonical
                        .iter()
                        .flat_map(|p| p.perfect_sheets.iter().map(|s| s.id.as_str())),
                )
                .collect(),
        ),
    ] {
        let roster = call(c, &editor, M::GetObjectsInGroup, vec![json!(group)]).await?;
        check(
            a(&roster)?
                .iter()
                .map(s)
                .collect::<Result<BTreeSet<_>, _>>()?
                == expected,
            "Persisted native object roster differs",
        )?;
    }
    let mut assignments = Vec::new();
    if let Some(cell) = &plan.unit_cell {
        let mut readback =
            super::unitcell::readback(c, &editor, &boundary, &region.id, cell).await?;
        let faces: [i64; 6] = serde_json::from_value(readback["region_faces"].clone())
            .map_err(|_| "Observed periodic region faces absent")?;
        readback["saved_settings"] = super::unitcell::verify_saved(cell, &saved, faces)?;
        assignments.push(readback);
    } else {
        for (name, object) in plan
            .ports
            .iter()
            .map(|p| (p.id.as_str(), p.sheet.as_str()))
            .chain(std::iter::once((
                radiation_name.as_str(),
                region.id.as_str(),
            )))
        {
            let object_id = call(c, &editor, M::GetObjectIDByName, vec![json!(object)]).await?;
            let faces = call(c, &editor, M::GetFaceIDs, vec![json!(object)]).await?;
            let native = call(c, &boundary, M::GetBoundaryAssignment, vec![json!(name)]).await?;
            check(
                super::patch::assignment_matches(&native, &object_id, &faces)?,
                "Persisted boundary face assignment differs",
            )?;
            assignments
                .push(json!({"boundary":name,"object":object,"assignment":native,"faces":faces}));
        }
    }
    if let Some(policy) = &plan.canonical {
        let saved_flags = super::unitcell::verify_perfect_sheets(
            &saved,
            &policy
                .perfect_sheets
                .iter()
                .map(|s| s.boundary.clone())
                .collect::<Vec<_>>(),
        )?;
        for sheet in &policy.perfect_sheets {
            let bb = bounds(c, &editor, &sheet.id, sheet.bounds_mm).await?;
            let object_id = call(c, &editor, M::GetObjectIDByName, vec![json!(sheet.id)]).await?;
            let faces = call(c, &editor, M::GetFaceIDs, vec![json!(sheet.id)]).await?;
            let native = call(
                c,
                &boundary,
                M::GetBoundaryAssignment,
                vec![json!(sheet.boundary)],
            )
            .await?;
            check(
                super::patch::assignment_matches(&native, &object_id, &faces)?,
                "Native PEC sheet assignment differs",
            )?;
            assignments.push(json!({"boundary":sheet.boundary,"object":sheet.id,"assignment":native,"faces":faces,"bounds":bb,"saved_perfect_e_flags":saved_flags}));
        }
    }
    for port in &plan.ports {
        bounds(c, &editor, &port.sheet, port.bounds_mm).await?;
        let edges = call(c, &editor, M::GetEdgeIDsFromObject, vec![json!(port.sheet)]).await?;
        for (edge, expected) in super::patch::saved_named_port_endpoints(&saved, &port.id)? {
            check(
                a(&edges)?.iter().any(|v| {
                    v.as_str() == Some(edge.to_string().as_str()) || v.as_i64() == Some(edge)
                }),
                "Persisted integration line is detached from source sheet",
            )?;
            let raw = call(
                c,
                &editor,
                M::GetEdgePositionAtNormalizedParameter,
                vec![json!(edge), json!(0.5)],
            )
            .await?;
            let values = a(&raw)?;
            check(values.len() == 3, "Native edge midpoint length differs")?;
            for (v, e) in values.iter().zip(expected) {
                let x = super::quantity::value(v, "", false, false)?;
                check(close(x, e), "Native endpoint edge midpoint differs")?;
            }
        }
    }
    let solutions = module(c, &design, "Solutions").await?;
    let reopened_source = super::saved_outputs::source(c, &solutions).await?;
    validate_source(&plan, &reopened_source)?;
    let contact_readback = verify_conductor_contacts(&plan, &objects)?;
    let radiation_readback =
        super::radiation::readback(c, &design, &plan.far_field_spheres).await?;
    Ok(super::patch::Built {
        project,
        design,
        objects,
        evidence: json!({"scope":"Read-only native canonical scene reopening","project":p.project_path(),"project_reopened":true,"solution_type":super::V242_MODAL_SOLUTION,"plan":plan,"reopened_source":reopened_source,"boundary_assignments":assignments,"ordered_port_endpoints":ordered_endpoints,"conductor_contact_readback":contact_readback,"radiation_readback":radiation_readback,"actual_region":region,"actual_radiation_name":radiation_name,"analyze_calls":0,"native_solve_executed":false,"scientific_qualification":false,"requested_outputs_retained_without_execution":true}),
    })
}

/// Check fresh native property-tree readback after Save/Close/Open.
pub fn verify_details(p: &Preparation, details: &Value) -> Result<Value, String> {
    let plan = p.plan()?;
    let nodes = a(&details["nodes"])?;
    let find = |path: &str, key: &str| -> Result<&Value, String> {
        let node = nodes
            .iter()
            .find(|v| v["path"] == path)
            .ok_or_else(|| format!("Native node {path} absent"))?;
        check(
            node["properties"][key]["status"] == "read",
            &format!("Native property {path}/{key} unavailable"),
        )?;
        Ok(&node["properties"][key]["value"])
    };
    let scalar = |path: &str, key: &str, expected: f64| -> Result<(), String> {
        let v = find(path, key)?;
        let x = super::quantity::value(v, "", false, false)
            .map_err(|_| format!("Native numeric {path}/{key} invalid"))?;
        check(
            x.is_finite() && close(x, expected),
            &format!("Native {path}/{key} differs"),
        )
    };
    let setup = &plan.setup;
    let path = format!("Analysis/{}", setup.id);
    for (key, value) in [
        ("Delta S", setup.max_delta_s),
        ("Passes", setup.maximum_passes as f64),
        ("Percent Refinement", setup.percent_refinement),
    ] {
        scalar(&path, key, value)?;
    }
    check(
        find(&path, "Basis Order")? == "First Order"
            && find(&path, "Solver Type")? == "Direct Solver"
            && find(&path, "Use Max Refinement")? == false,
        "Native modal setup differs",
    )?;
    let frequency = s(find(&path, "Solution Freq")?)?;
    check(
        native_hz(frequency).is_ok_and(|v| close(v, setup.frequency_hz)),
        "Native setup frequency differs",
    )?;
    for port in &plan.ports {
        let path = format!("Excitations/{}", port.id);
        for key in ["Impedance", "Renorm Imped"] {
            let observed = super::quantity::value(find(&path, key)?, "ohm", true, false)?;
            check(
                super::quantity::representation_equal(observed, port.impedance_ohm),
                &format!("Native port {key} differs"),
            )?;
        }
        check(
            super::quantity::count_equal(find(&path, "Num Modes")?, 1),
            "Native port mode count differs",
        )?;
        for (key, value) in [
            ("Deembed", json!(false)),
            ("Renorm All Modes", json!(true)),
            ("Type", json!("Lumped Port")),
        ] {
            check(
                *find(&path, key)? == value,
                &format!("Native port {key} differs"),
            )?;
        }
    }
    if let Some(cell) = &plan.unit_cell {
        super::unitcell::verify_details(cell, details)?;
    } else {
        let radiation_name = if plan
            .canonical
            .as_ref()
            .is_some_and(|p| p.native_open_region)
        {
            let names = nodes
                .iter()
                .filter(|v| {
                    v["path"]
                        .as_str()
                        .is_some_and(|s| s.starts_with("Boundaries/"))
                        && v["properties"]["Type"]["status"] == "read"
                        && v["properties"]["Type"]["value"] == "Radiation"
                })
                .collect::<Vec<_>>();
            check(
                names.len() == 1,
                "One measured native radiation boundary required",
            )?;
            s(&names[0]["path"])?
                .trim_start_matches("Boundaries/")
                .to_string()
        } else {
            plan.radiation_id.clone()
        };
        check(
            find(&format!("Boundaries/{}", radiation_name), "Type")? == "Radiation",
            "Native radiation boundary differs",
        )?;
    }
    if let Some(policy) = &plan.canonical {
        for sheet in &policy.perfect_sheets {
            check(
                find(&format!("Boundaries/{}", sheet.boundary), "Type")? == "Perfect E",
                "Native ideal sheet type differs",
            )?;
        }
    }
    for sw in &setup.sweeps {
        let path = format!("Analysis/{}/{}", setup.id, sw.name);
        check(
            find(&path, "Type")? == "Discrete",
            "Native sweep type differs",
        )?;
        for (key, value) in [("Start", sw.start_hz), ("Stop", sw.stop_hz)] {
            check(
                native_hz(s(find(&path, key)?)?).is_ok_and(|v| close(v, value)),
                "Native sweep frequency differs",
            )?;
        }
    }
    for m in &plan.mesh {
        let path = format!("Mesh/{}", m.id);
        check(
            find(&path, "Enabled")? == true
                && find(&path, "Restrict Length")? == true
                && find(&path, "Restrict Max Elems")? == false
                && *find(&path, "Region")?
                    == if m.inside {
                        "Inside Selection"
                    } else {
                        "On Selection"
                    },
            "Native mesh flags differ",
        )?;
        let len = super::quantity::converted(s(find(&path, "Max Length")?)?, "mm", false)?;
        check(close(len, m.max_length_mm), "Native mesh size differs")?;
    }
    for m in &plan.materials {
        let value = &details["materials"][&m.name];
        check(value["status"] == "read", "Native material absent")?;
        m.verify(&value["native_definition"])?;
    }
    let saved = std::fs::read_to_string(p.project_path()).map_err(|e| e.to_string())?;
    verify_saved_setup(&saved, setup)?;
    Ok(
        json!({"native_materials_ports_boundaries_setup_mesh_verified":true,"saved_setup_verified":true,"analyze_calls":0,"scientific_qualification":false,"output_extraction_performed":false}),
    )
}
fn native_hz(value: &str) -> Result<f64, String> {
    super::quantity::converted(value, "Hz", false)
}

pub fn verify_saved_setup(saved: &str, setup: &Setup) -> Result<(), String> {
    let mut stack = Vec::<String>::new();
    let mut scalar = BTreeMap::<String, String>::new();
    let mut sweeps = BTreeMap::<String, BTreeMap<String, String>>::new();
    let mut project_count = 0;
    let mut design_count = 0;
    let mut setup_count = 0;
    for line in saved.lines().map(str::trim) {
        if let Some(name) = line
            .strip_prefix("$begin '")
            .and_then(|s| s.strip_suffix('\''))
        {
            if stack.is_empty() && name == "AnsoftProject" {
                project_count += 1;
            }
            if stack == ["AnsoftProject"] && name == "HFSSModel" {
                design_count += 1;
            }
            if stack == ["AnsoftProject", "HFSSModel", "AnalysisSetup", "SolveSetups"] {
                check(name == setup.id, "Unexpected saved setup")?;
                setup_count += 1;
            }
            stack.push(name.into());
        } else if let Some(name) = line
            .strip_prefix("$end '")
            .and_then(|s| s.strip_suffix('\''))
        {
            check(
                stack.last().map(String::as_str) == Some(name),
                "Saved model nesting differs",
            )?;
            stack.pop();
        } else if let Some((key, value)) = line.split_once('=') {
            let active = stack.last().map(String::as_str);
            let target = if active == Some(setup.id.as_str()) {
                Some(&mut scalar)
            } else {
                setup
                    .sweeps
                    .iter()
                    .find(|s| {
                        Some(s.name.as_str()) == active && stack.iter().any(|x| x == &setup.id)
                    })
                    .map(|sw| sweeps.entry(sw.name.clone()).or_default())
            };
            if let Some(target) = target {
                check(
                    target.insert(key.into(), value.into()).is_none(),
                    "Duplicate saved setup property",
                )?;
            }
        }
    }
    check(
        stack.is_empty() && project_count == 1 && design_count == 1 && setup_count == 1,
        "One complete saved project/design/setup required",
    )?;
    for (key, expected) in [
        ("MinimumPasses", setup.minimum_passes.to_string()),
        (
            "MinimumConvergedPasses",
            setup.minimum_converged_passes.to_string(),
        ),
        ("MaximumPasses", setup.maximum_passes.to_string()),
    ] {
        check(
            scalar.get(key).is_some_and(|actual| {
                super::quantity::count_equal(
                    &json!(actual),
                    expected.parse().expect("Declared unsigned pass count"),
                )
            }),
            &format!("Saved setup {key} differs"),
        )?;
    }
    for sw in &setup.sweeps {
        let data = sweeps.get(&sw.name).ok_or("Saved sweep absent")?;
        for (key, expected) in [
            ("RangeCount", sw.points.to_string()),
            ("SaveFields", sw.save_fields.to_string()),
            ("SaveRadFields", sw.save_rad_fields.to_string()),
        ] {
            check(
                data.get(key).is_some_and(|actual| {
                    if key == "RangeCount" {
                        super::quantity::count_equal(&json!(actual), sw.points.into())
                    } else {
                        actual == &expected
                    }
                }),
                &format!("Saved sweep {key} differs"),
            )?;
        }
    }
    Ok(())
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Solid {
    pub id: String,
    pub bounds_mm: [f64; 6],
    pub material: String,
    pub solve_inside: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Port {
    pub id: String,
    pub sheet: String,
    pub bounds_mm: [f64; 6],
    pub line_mm: [[f64; 3]; 2],
    pub signal: String,
    pub reference: String,
    pub impedance_ohm: f64,
    pub power_w: f64,
    pub phase_deg: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mesh {
    pub id: String,
    pub target: String,
    pub max_length_mm: f64,
    pub inside: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sweep {
    pub name: String,
    pub start_hz: f64,
    pub stop_hz: f64,
    pub points: u64,
    pub save_fields: bool,
    pub save_rad_fields: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Setup {
    pub id: String,
    pub frequency_hz: f64,
    pub max_delta_s: f64,
    pub maximum_passes: u64,
    pub minimum_passes: u64,
    pub minimum_converged_passes: u64,
    pub percent_refinement: f64,
    pub basis_order: u64,
    pub sweeps: Vec<Sweep>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    pub family: String,
    pub materials: Vec<Material>,
    pub solids: Vec<Solid>,
    pub ports: Vec<Port>,
    pub radiation_id: String,
    pub exterior_mm: [f64; 6],
    pub mesh: Vec<Mesh>,
    pub setup: Setup,
    pub requested_outputs: Value,
    pub material_assignment_policy: String,
    /// Independent source boxes are retained, exactly as in the original
    /// procedural constructor. These contacts do not imply a Boolean union.
    #[serde(default)]
    pub conductor_contacts: Vec<ConductorContact>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub far_field_spheres: Vec<super::radiation::Sphere>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_cell: Option<super::unitcell::Plan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical: Option<super::canonical_design::Policy>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConductorContact {
    pub objects: [String; 2],
    pub axis: usize,
    pub bounds_mm: [f64; 6],
    pub area_mm2: f64,
}

/// Admit the original two connected-box families. A tiny arithmetic tolerance
/// classifies equivalent source interfaces; no source coordinate is changed.
/// Native readback uses the existing bounding-box tolerance, separately stated
/// in its receipt. Neither test proves that HFSS has meshed the interface.
fn connected_contacts(
    family: &str,
    solids: &[Solid],
    relative_tolerance: f64,
) -> Result<Vec<ConductorContact>, String> {
    let (signals, expected): (&[&str], &[(&str, &str)]) = match family {
        "stepped_impedance_line" => (
            &["center_trace", "input_trace", "output_trace"],
            &[
                ("center_trace", "input_trace"),
                ("center_trace", "output_trace"),
            ],
        ),
        "open_stub_line" => (&["open_stub", "trace"], &[("open_stub", "trace")]),
        "printed_patch" => (&["feed", "patch"], &[("feed", "patch")]),
        _ => return Ok(Vec::new()),
    };
    let conductor_names: BTreeSet<_> = solids
        .iter()
        .filter(|s| !s.solve_inside)
        .map(|s| s.id.as_str())
        .collect();
    check(
        conductor_names == signals.iter().copied().chain(["ground"]).collect(),
        "Connected PCB family finite-conductor roster differs",
    )?;
    let copper = solids
        .iter()
        .find(|s| s.id == "ground")
        .ok_or("Ground absent")?;
    let mut conductors: Vec<_> = solids.iter().filter(|s| !s.solve_inside).collect();
    conductors.sort_by_key(|s| &s.id);
    check(
        conductors.iter().all(|s| s.material == copper.material),
        "Connected PCB family conductor laws differ",
    )?;
    let mut contacts = Vec::new();
    for (i, x) in conductors.iter().enumerate() {
        for y in &conductors[i + 1..] {
            let scale = x
                .bounds_mm
                .iter()
                .chain(&y.bounds_mm)
                .fold(1.0_f64, |m, v| m.max(v.abs()));
            let tol = relative_tolerance * scale;
            let overlap: [f64; 3] = std::array::from_fn(|k| {
                x.bounds_mm[k + 3].min(y.bounds_mm[k + 3]) - x.bounds_mm[k].max(y.bounds_mm[k])
            });
            if overlap.iter().any(|v| *v < -tol) {
                continue;
            }
            let flat: Vec<_> = overlap
                .iter()
                .enumerate()
                .filter_map(|(k, v)| (v.abs() <= tol).then_some(k))
                .collect();
            check(
                flat.len() == 1,
                "PCB conductors overlap or have edge/point-only contact",
            )?;
            let axis = flat[0];
            let area_mm2 = overlap
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != axis)
                .map(|(_, v)| *v)
                .product();
            let bounds_mm = std::array::from_fn(|k| {
                if k < 3 {
                    x.bounds_mm[k].max(y.bounds_mm[k])
                } else {
                    x.bounds_mm[k].min(y.bounds_mm[k])
                }
            });
            contacts.push(ConductorContact {
                objects: [x.id.clone(), y.id.clone()],
                axis,
                bounds_mm,
                area_mm2,
            });
        }
    }
    let actual: BTreeSet<_> = contacts
        .iter()
        .map(|c| (c.objects[0].as_str(), c.objects[1].as_str()))
        .collect();
    check(
        actual == expected.iter().copied().collect(),
        "Connected PCB conductor contact topology differs; no geometry repair is applied",
    )?;
    Ok(contacts)
}

/// Validate contacts from the independently reread object bounds/materials.
/// This is geometric readback only, not a solve or contact-mesh qualification.
pub fn verify_conductor_contacts(plan: &Plan, objects: &[Value]) -> Result<Value, String> {
    if plan.conductor_contacts.is_empty() {
        return Ok(json!({"required":false,"contacts":[]}));
    }
    let mut solids = plan.solids.clone();
    for solid in &mut solids {
        let matched: Vec<_> = objects.iter().filter(|o| o["name"] == solid.id).collect();
        check(
            matched.len() == 1,
            "Native contact object missing/duplicated",
        )?;
        let record = matched[0];
        check(
            s(&record["material"])?.trim_matches('"') == solid.material
                && s(&record["solve_inside"])?.to_ascii_lowercase()
                    == solid.solve_inside.to_string(),
            "Native contact material or representation differs",
        )?;
        let raw = a(&record["native_bounds"])?;
        check(raw.len() == 6, "Native contact bounds incomplete")?;
        for (k, v) in raw.iter().enumerate() {
            let actual = super::quantity::value(v, "", false, false)?;
            check(
                actual.is_finite() && close(actual, solid.bounds_mm[k]),
                "Native contact geometry differs",
            )?;
            solid.bounds_mm[k] = actual;
        }
    }
    let contacts = connected_contacts(&plan.family, &solids, 1e-9)?;
    for (actual, expected) in contacts.iter().zip(&plan.conductor_contacts) {
        check(
            actual.objects == expected.objects
                && actual.axis == expected.axis
                && close(actual.area_mm2, expected.area_mm2),
            "Native contact face differs",
        )?;
    }
    Ok(
        json!({"required":true,"contacts":contacts,"geometry_policy":"original independent touching boxes; no union or object remapping","coordinate_relative_tolerance":1e-9,"mesh_interface_verified":false,"native_analysis":false}),
    )
}
pub(super) fn check(v: bool, message: &str) -> Result<(), String> {
    if v {
        Ok(())
    } else {
        Err(message.into())
    }
}
pub(super) fn a(v: &Value) -> Result<&Vec<Value>, String> {
    v.as_array().ok_or("Explicit array required".into())
}
pub(super) fn s(v: &Value) -> Result<&str, String> {
    v.as_str().ok_or("Explicit string required".into())
}
pub(super) fn n(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or("Finite numeric scalar required".into())
}
pub(super) fn id(v: &Value) -> Result<String, String> {
    let v = s(v)?;
    check(super::name(v), "Bounded native identifier required")?;
    Ok(v.into())
}
fn b(v: &Value) -> Result<bool, String> {
    v.as_bool().ok_or("Explicit Boolean required".into())
}
fn u(v: &Value) -> Result<u64, String> {
    v.as_u64().ok_or("Nonnegative integer required".into())
}
fn vec3(v: &Value) -> Result<[f64; 3], String> {
    let v = a(v)?;
    check(v.len() == 3, "Three coordinates required")?;
    Ok([n(&v[0])?, n(&v[1])?, n(&v[2])?])
}
pub(super) fn keys(v: &Value, names: &[&str]) -> Result<(), String> {
    let o = v.as_object().ok_or("Object required")?;
    check(
        o.keys().all(|k| names.contains(&k.as_str())),
        "Unsupported physics property refused",
    )
}
pub(super) fn q(v: &Value, unit: &str) -> Result<f64, String> {
    keys(v, &["value", "unit"])?;
    check(v["unit"] == unit, "Source quantity unit differs")?;
    n(&v["value"])
}
pub(super) fn hz(v: &Value) -> Result<f64, String> {
    let scale = match s(&v["unit"])? {
        "Hz" => 1.,
        "GHz" => 1e9,
        _ => return Err("Only explicit Hz/GHz frequencies are supported".into()),
    };
    keys(v, &["value", "unit"])?;
    let f = n(&v["value"])? * scale;
    check(
        f > 0. && f < 1e15,
        "Physical positive bounded frequency required",
    )?;
    Ok(f)
}
pub(super) fn close(x: f64, y: f64) -> bool {
    (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.)
}
fn inside(p: [f64; 3], bounds: [f64; 6]) -> bool {
    (0..3).all(|i| p[i] >= bounds[i] - 1e-9 && p[i] <= bounds[i + 3] + 1e-9)
}
impl Preparation {
    pub fn project_path(&self) -> PathBuf {
        self.run_root.join(format!("{}.aedt", self.project_name))
    }
    pub fn validate(&self) -> Result<(), String> {
        self.plan().map(|_| ())
    }
    pub fn plan(&self) -> Result<Plan, String> {
        if matches!(
            self.simir["metadata"]["canonical_design"]["kind"].as_str(),
            Some("planar_filter" | "hollow_cube_unit_cell")
        ) {
            return super::canonical_design::lower(self);
        }
        check(
            self.schema == SCHEMA,
            "Native SimIR construction schema differs",
        )?;
        let v = &self.simir;
        keys(
            v,
            &[
                "schema",
                "units",
                "metadata",
                "frames",
                "materials",
                "nodes",
                "relations",
                "boundaries",
                "excitations",
                "sensors",
                "studies",
                "parameters",
                "adapter_policy",
            ],
        )?;
        check(
            v["schema"] == json!({"name":"metaclaw.simir","version":"0.1"}),
            "Canonical SimIR 0.1 required",
        )?;
        check(
            v["units"]["length"] == "mm"
                && v["units"]["angle"] == "deg"
                && v["units"]["coordinate_system"] == "right_handed_z_up",
            "Only mm/right-handed Z-up/degree scenes are implemented",
        )?;
        let category = s(&v["metadata"]["procedural_generation"]["category"])?;
        let family = s(&v["metadata"]["procedural_generation"]["family"])?;
        let periodic = category == "floquet";
        let (solid_count, port_count, material_count, port_plane) = match (category, family) {
            ("pcb-network", "microstrip_line") => (3, 2, 2, "YZ"),
            ("pcb-network", "edge_coupled_lines") => (4, 4, 2, "YZ"),
            ("pcb-network", "stepped_impedance_line") => (5, 2, 2, "YZ"),
            ("pcb-network", "open_stub_line") => (4, 2, 2, "YZ"),
            ("antenna-radiation", "printed_patch") => (4, 1, 2, "ZX"),
            ("antenna-radiation", "ceramic_resonator") => (3, 1, 2, "ZX"),
            ("antenna-radiation", "finite_ground_monopole") => (2, 1, 1, "ZX"),
            ("antenna-radiation", "free_space_dipole") => (2, 1, 1, "XY"),
            ("floquet", "ceramic_post") => (4, 0, 1, ""),
            ("floquet", "ceramic_dimer") => (5, 0, 1, ""),
            ("floquet", "printed_cut_wire") => (4, 0, 2, ""),
            ("floquet", "printed_split_ring") => (8, 0, 2, ""),
            _ => return Err(
                "Only the original planar PCB, antenna and periodic-cell families are implemented"
                    .into(),
            ),
        };
        for k in ["relations", "sensors", "parameters"] {
            if !v[k].is_null() {
                check(
                    a(&v[k])?.is_empty(),
                    "Relations, sensors and parameter expressions require another capability",
                )?;
            }
        }
        for k in [
            "antenna_finite_conductivity",
            "antenna_finite_volume",
            "rfic_finite_volume",
            "rfic60",
            "canonical_design",
        ] {
            check(
                v["metadata"][k].is_null(),
                "An explicit conductor override cannot be ignored",
            )?;
        }
        let mut frames = BTreeMap::new();
        for f in a(&v["frames"])? {
            keys(f, &["id", "parent", "transform"])?;
            let name = id(&f["id"])?;
            let t = &f["transform"];
            keys(t, &["translation", "rotation", "scale"])?;
            check(
                t["rotation"] == json!({"kind":"euler_xyz","value":[0.,0.,0.]})
                    && t["scale"] == json!([1., 1., 1.]),
                "Rotated/scaled frames are outside this native capability",
            )?;
            let p = vec3(&t["translation"])?;
            check(
                p.iter().all(|x| x.abs() <= 1000.),
                "Frame exceeds bounded construction envelope",
            )?;
            check(
                if name == "world" {
                    f["parent"].is_null() && p == [0.; 3]
                } else {
                    f["parent"] == "world"
                },
                "Only identity world and direct translated children are implemented",
            )?;
            check(frames.insert(name, p).is_none(), "Duplicate frame ID")?;
        }
        check(frames.contains_key("world"), "World frame absent")?;
        let mut materials = Vec::new();
        let mut material_ids = BTreeMap::new();
        let mut native_names = BTreeSet::new();
        let mut vacuum_id = None;
        for m in a(&v["materials"])? {
            if periodic && m["id"] == "mat_vacuum" {
                check(
                    vacuum_id.is_none()
                        && m["backend_names"] == json!({"hfss":"vacuum","ansys_aedt":"vacuum"})
                        && m["domains"] == json!({"em":{}}),
                    "Only original explicit built-in vacuum may omit material laws",
                )?;
                vacuum_id = Some("mat_vacuum");
                continue;
            }
            let mut lowered = Material::from_simir(m)?;
            let source_id = id(&m["id"])?;
            lowered.name = id(&m["backend_names"]["hfss"])?;
            check(
                m["backend_names"]["ansys_aedt"] == lowered.name,
                "Native material backend aliases differ",
            )?;
            for key in [
                "relative_permittivity",
                "relative_permeability",
                "loss_tangent",
            ] {
                check(
                    m["domains"]["em"][key]["unit"] == "1",
                    "Dimensionless material law unit differs",
                )?;
            }
            check(
                m["domains"]["em"]["conductivity"]["unit"] == "S/m",
                "Conductivity unit must be S/m",
            )?;
            lowered.validate()?;
            check(
                native_names.insert(lowered.name.to_ascii_lowercase())
                    && material_ids.insert(source_id, materials.len()).is_none(),
                "Duplicate source/native material",
            )?;
            materials.push(lowered);
        }
        check(
            materials.len() == material_count,
            "Declared material count differs from the source family",
        )?;
        check(
            !periodic || vacuum_id.is_some(),
            "Periodic air material absent",
        )?;
        let mut solids = Vec::new();
        let mut sheets = BTreeMap::new();
        let mut names = BTreeSet::new();
        for node in a(&v["nodes"])? {
            keys(
                node,
                &[
                    "id",
                    "label",
                    "kind",
                    "frame",
                    "geometry",
                    "material_slots",
                    "semantic_tags",
                ],
            )?;
            let name = id(&node["id"])?;
            check(
                names.insert(name.to_ascii_lowercase()),
                "Duplicate geometry identifier",
            )?;
            let center = *frames.get(s(&node["frame"])?).ok_or("Unknown node frame")?;
            let g = &node["geometry"];
            keys(g, &["kind", "parameters"])?;
            let mut dimensions = [0.; 3];
            if g["kind"] == "box" && node["kind"] == "object" {
                keys(&g["parameters"], &["size"])?;
                dimensions = vec3(&g["parameters"]["size"])?;
                check(
                    dimensions.iter().all(|x| *x > 0. && *x <= 1000.),
                    "Box dimensions must be positive and bounded",
                )?;
                let slots = a(&node["material_slots"])?;
                check(
                    slots.len() == 1 && slots[0]["slot"] == "body",
                    "One explicit body material required",
                )?;
                keys(&slots[0], &["slot", "material_id"])?;
                let material_id = s(&slots[0]["material_id"])?;
                let (material, solve_inside) = if Some(material_id) == vacuum_id {
                    ("vacuum".into(), true)
                } else {
                    let m = &materials[*material_ids
                        .get(material_id)
                        .ok_or("Unknown material assignment")?];
                    (m.name.clone(), m.conductivity_s_m < 100000.)
                };
                let bounds = std::array::from_fn(|i| {
                    center[i % 3]
                        + if i < 3 {
                            -dimensions[i] / 2.
                        } else {
                            dimensions[i % 3] / 2.
                        }
                });
                solids.push(Solid {
                    id: name,
                    bounds_mm: bounds,
                    material,
                    solve_inside,
                });
            } else if g["kind"] == "plane" && node["kind"] == "fixture" {
                keys(&g["parameters"], &["size", "orientation"])?;
                check(
                    g["parameters"]["orientation"] == port_plane
                        && a(&node["material_slots"])?.is_empty(),
                    "Only the declared material-free family port plane is supported",
                )?;
                let d = a(&g["parameters"]["size"])?;
                check(d.len() == 2, "Rectangle requires two dimensions")?;
                let axes = match port_plane {
                    "ZX" => [2, 0],
                    "XY" => [0, 1],
                    _ => [1, 2],
                };
                dimensions[axes[0]] = n(&d[0])?;
                dimensions[axes[1]] = n(&d[1])?;
                check(
                    axes.iter()
                        .all(|i| dimensions[*i] > 0. && dimensions[*i] <= 1000.),
                    "Rectangle dimensions must be positive and bounded",
                )?;
                sheets.insert(
                    name,
                    std::array::from_fn(|i| {
                        center[i % 3]
                            + if i < 3 {
                                -dimensions[i] / 2.
                            } else {
                                dimensions[i % 3] / 2.
                            }
                    }),
                );
            } else {
                return Err("Geometry primitive outside native planar PCB capability".into());
            }
        }
        check(
            solids.len() == solid_count && sheets.len() == port_count,
            "Physical solid/port-sheet roster differs from its declared PCB family",
        )?;
        for (i, x) in solids.iter().enumerate() {
            for y in &solids[i + 1..] {
                check(
                    !(0..3).all(|k| {
                        x.bounds_mm[k + 3].min(y.bounds_mm[k + 3])
                            - x.bounds_mm[k].max(y.bounds_mm[k])
                            > 1e-9
                    }),
                    "Overlapping volumes require an explicit Boolean construction capability",
                )?;
            }
        }
        let conductor_contacts = connected_contacts(family, &solids, 8. * f64::EPSILON)?;
        let mut ports = Vec::new();
        let mut assigned = BTreeSet::new();
        let mut port_names = BTreeSet::new();
        let studies = a(&v["studies"])?;
        check(
            studies.len() == 1,
            "Exactly one explicit source study required",
        )?;
        let study = &studies[0];
        let frequency_hz = hz(&study["frequency"])?;
        let unit_cell = if periodic {
            Some(super::unitcell::Plan::from_simir(v, &solids, frequency_hz)?)
        } else {
            None
        };
        for p in a(&v["excitations"])?.iter().filter(|_| !periodic) {
            keys(
                p,
                &[
                    "id",
                    "kind",
                    "frame",
                    "target_node",
                    "frequency",
                    "power",
                    "modal_contract",
                    "waveform",
                ],
            )?;
            check(
                p["kind"] == "lumped_port"
                    && p["frame"] == "world"
                    && hz(&p["frequency"])? == frequency_hz,
                "Only same-frequency world-frame lumped ports supported",
            )?;
            let name = id(&p["id"])?;
            check(port_names.insert(name.clone()), "Duplicate port ID")?;
            let sheet = id(&p["target_node"])?;
            let bounds = *sheets.get(&sheet).ok_or("Port sheet absent")?;
            check(
                assigned.insert(sheet.clone()),
                "Port sheet used more than once",
            )?;
            let wf = &p["waveform"];
            keys(
                wf,
                &[
                    "impedance",
                    "renormalize",
                    "deembed",
                    "integration_line",
                    "signal_node",
                    "reference_node",
                ],
            )?;
            check(
                wf["renormalize"] == true && wf["deembed"] == false,
                "This port capability requires explicit renormalization and no deembedding",
            )?;
            keys(&p["modal_contract"], &["phase"])?;
            keys(&wf["integration_line"], &["start", "end"])?;
            let line = [
                vec3(&wf["integration_line"]["start"])?,
                vec3(&wf["integration_line"]["end"])?,
            ];
            check(
                line[0] != line[1] && line.iter().all(|p| inside(*p, bounds)),
                "Port integration line must be nonzero and on its sheet",
            )?;
            let signal = id(&wf["signal_node"])?;
            let reference = id(&wf["reference_node"])?;
            check(signal != reference, "Distinct signal/return required")?;
            for (point, name) in line.iter().zip([&reference, &signal]) {
                let solid = solids
                    .iter()
                    .find(|v| &v.id == name)
                    .ok_or("Port conductor absent")?;
                check(
                    !solid.solve_inside && inside(*point, solid.bounds_mm),
                    "Port endpoint must contact its declared finite conductor",
                )?;
            }
            let impedance = q(&wf["impedance"], "ohm")?;
            let power = q(&p["power"], "W")?;
            let phase = q(&p["modal_contract"]["phase"], "deg")?;
            check(
                impedance > 0. && impedance <= 10000. && (0. ..=1000.).contains(&power),
                "Port impedance/power out of supported range",
            )?;
            ports.push(Port {
                id: name,
                sheet,
                bounds_mm: bounds,
                line_mm: line,
                signal,
                reference,
                impedance_ohm: impedance,
                power_w: power,
                phase_deg: phase,
            });
        }
        check(
            ports.len() == port_count
                && assigned.len() == port_count
                && (periodic || ports.iter().any(|p| p.power_w > 0.)),
            "Complete declared port roster and a nonzero source required",
        )?;
        let (radiation_id, exterior_mm) = if let Some(cell) = &unit_cell {
            (cell.boundary_id.clone(), cell.exterior_mm)
        } else {
            let boundaries = a(&v["boundaries"])?;
            check(
                boundaries.len() == 1,
                "Exactly one explicit radiation boundary required",
            )?;
            let rad = &boundaries[0];
            keys(rad, &["id", "kind", "target", "properties"])?;
            check(
                rad["kind"] == "radiation" && rad["target"] == "domain",
                "Only surrounding radiation domain supported",
            )?;
            keys(
                &rad["properties"],
                &["all_sides", "quarter_wavelength_padding_requested"],
            )?;
            check(
                rad["properties"]["all_sides"] == true
                    && rad["properties"]["quarter_wavelength_padding_requested"] == true,
                "Explicit all-side quarter-wavelength padding required",
            )?;
            let radiation_id = id(&rad["id"])?;
            check(
                !names.contains(&format!("{}_Region", radiation_id).to_ascii_lowercase()),
                "Radiation region name collides",
            )?;
            let padding = 299792458e3 / frequency_hz / 4.;
            let exterior_mm = std::array::from_fn(|i| {
                if i < 3 {
                    solids
                        .iter()
                        .map(|s| s.bounds_mm[i])
                        .fold(f64::INFINITY, f64::min)
                        - padding
                } else {
                    solids
                        .iter()
                        .map(|s| s.bounds_mm[i])
                        .fold(f64::NEG_INFINITY, f64::max)
                        + padding
                }
            });
            (radiation_id, exterior_mm)
        };
        check(
            !names.contains(&format!("{}_Region", radiation_id).to_ascii_lowercase()),
            "Solver region name collides",
        )?;
        keys(
            study,
            &[
                "id",
                "kind",
                "frequency",
                "target_nodes",
                "mesh",
                "sweeps",
                "outputs",
                "solver_hints",
            ],
        )?;
        check(
            study["kind"] == "fem_frequency_domain",
            "Only FEM frequency-domain setup supported",
        )?;
        let targets: BTreeSet<_> = a(&study["target_nodes"])?
            .iter()
            .map(s)
            .collect::<Result<_, _>>()?;
        check(
            targets == solids.iter().map(|s| s.id.as_str()).collect(),
            "Study target roster differs from physical solids",
        )?;
        keys(&study["mesh"], &["resolution", "local_refinements"])?;
        check(
            study["mesh"]["resolution"] == "adaptive",
            "Explicit adaptive mesh required",
        )?;
        let mut mesh = Vec::new();
        let mut mesh_names = BTreeSet::new();
        for m in a(&study["mesh"]["local_refinements"])? {
            keys(m, &["id", "target", "inside_selection", "max_cell_size"])?;
            let name = id(&m["id"])?;
            check(mesh_names.insert(name.clone()), "Duplicate mesh operation")?;
            let target = id(&m["target"])?;
            check(solids.iter().any(|s| s.id == target), "Unknown mesh target")?;
            let max_length_mm = q(&m["max_cell_size"], "mm")?;
            check(
                max_length_mm > 0. && max_length_mm <= 1000.,
                "Mesh size invalid",
            )?;
            mesh.push(Mesh {
                id: name,
                target,
                max_length_mm,
                inside: b(&m["inside_selection"])?,
            });
        }
        check(
            mesh.len() == solids.iter().filter(|s| s.material != "vacuum").count()
                && mesh
                    .iter()
                    .map(|m| &m.target)
                    .collect::<BTreeSet<_>>()
                    .len()
                    == solids.iter().filter(|s| s.material != "vacuum").count()
                && mesh.iter().all(|m| {
                    solids
                        .iter()
                        .any(|s| s.id == m.target && s.material != "vacuum")
                }),
            "Explicit mesh operation per solid required",
        )?;
        keys(
            &study["solver_hints"],
            &["hfss_solution_type", "evidence_policy"],
        )?;
        check(
            study["solver_hints"]["hfss_solution_type"] == "modal",
            "Only modal solution supported",
        )?;
        let policy = &study["solver_hints"]["evidence_policy"];
        keys(
            policy,
            &[
                "max_delta_s",
                "maximum_passes",
                "minimum_passes",
                "minimum_converged_passes",
                "percent_refinement",
                "basis_order",
                "current_adapter_applies_setup_policy",
            ],
        )?;
        check(
            policy["current_adapter_applies_setup_policy"] == true,
            "Explicit setup policy application required",
        )?;
        let mut setup = Setup {
            id: id(&study["id"])?,
            frequency_hz,
            max_delta_s: n(&policy["max_delta_s"])?,
            maximum_passes: u(&policy["maximum_passes"])?,
            minimum_passes: u(&policy["minimum_passes"])?,
            minimum_converged_passes: u(&policy["minimum_converged_passes"])?,
            percent_refinement: n(&policy["percent_refinement"])?,
            basis_order: u(&policy["basis_order"])?,
            sweeps: Vec::new(),
        };
        check(
            setup.max_delta_s > 0.
                && setup.max_delta_s <= 1.
                && setup.minimum_passes > 0
                && setup.maximum_passes >= setup.minimum_passes
                && setup.maximum_passes <= 100
                && setup.minimum_converged_passes > 0
                && setup.minimum_converged_passes <= setup.maximum_passes
                && setup.percent_refinement > 0.
                && setup.percent_refinement <= 100.
                && setup.basis_order == 1,
            "Unsupported/invalid source adaptive setup",
        )?;
        let mut sweep_names = BTreeSet::new();
        for sw in a(&study["sweeps"])? {
            keys(
                sw,
                &[
                    "name",
                    "start",
                    "stop",
                    "points",
                    "sweep_type",
                    "save_fields",
                    "save_rad_fields",
                ],
            )?;
            check(
                sw["sweep_type"] == "Discrete",
                "Only discrete frequency sweep supported",
            )?;
            let name = id(&sw["name"])?;
            check(sweep_names.insert(name.clone()), "Duplicate sweep")?;
            let start_hz = hz(&sw["start"])?;
            let stop_hz = hz(&sw["stop"])?;
            let points = u(&sw["points"])?;
            check(
                start_hz < stop_hz && (2..=1001).contains(&points),
                "Ordered bounded discrete sweep required",
            )?;
            setup.sweeps.push(Sweep {
                name,
                start_hz,
                stop_hz,
                points,
                save_fields: b(&sw["save_fields"])?,
                save_rad_fields: b(&sw["save_rad_fields"])?,
            });
        }
        check(setup.sweeps.len() <= 4, "Too many sweeps")?;
        let outputs = a(&study["outputs"])?;
        check(
            !outputs.is_empty(),
            "Requested outputs must remain explicit",
        )?;
        let far_outputs: Vec<_> = outputs
            .iter()
            .filter(|o| o["kind"] == "far_field")
            .collect();
        check(
            far_outputs.len() == usize::from(category == "antenna-radiation"),
            "Far-field setup roster differs from declared family",
        )?;
        let far_field_spheres = far_outputs
            .into_iter()
            .map(super::radiation::Sphere::from_output)
            .collect::<Result<Vec<_>, _>>()?;
        // Reuse the existing ownership/path/name/envelope validator. This carrier
        // is never a production geometry or material substitution.
        super::Preparation {
            schema: super::PREPARATION_SCHEMA.into(),
            run_root: self.run_root.clone(),
            project_name: self.project_name.clone(),
            design_name: self.design_name.clone(),
            solution_type: "DrivenModal".into(),
            objects: solids
                .iter()
                .map(|x| super::BoxSpec {
                    name: x.id.clone(),
                    origin_m: std::array::from_fn(|i| x.bounds_mm[i] / 1000.),
                    size_m: std::array::from_fn(|i| (x.bounds_mm[i + 3] - x.bounds_mm[i]) / 1000.),
                    material: "vacuum".into(),
                    solve_inside: true,
                })
                .collect(),
        }
        .validate()?;
        Ok(Plan{family:family.into(),materials,solids,ports,radiation_id,exterior_mm,mesh,setup,requested_outputs:study["outputs"].clone(),material_assignment_policy:"pyaedt_1_0_1_is_conductor_sigma_greater_than_or_equal_100000; finite material retained".into(),conductor_contacts,far_field_spheres,unit_cell,canonical:None})
    }
}
