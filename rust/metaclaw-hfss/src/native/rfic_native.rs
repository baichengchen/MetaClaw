//! Native construction of the original finite-volume physical60 RFIC family.
//! Preparation creates and independently reopens an unsolved model. It never
//! changes the source or grants Analyze, field normalization or convergence.
pub mod saved;
use super::{
    materials::Material,
    rfic_geometry::{self, array, check, number, vector},
    scene::call,
    scripting::Client,
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::BTreeSet, path::PathBuf};
pub const SCHEMA: &str = "metaclaw.hfss.native-rfic-construction/1";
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
    pub geometry: rfic_geometry::Plan,
    pub materials: Vec<Material>,
    pub setup: super::scene::Setup,
    pub frequencies_hz: Vec<Vec<f64>>,
    pub mesh: Vec<Value>,
    pub native_construction_admitted: bool,
    pub native_execution_verified: bool,
}
fn s(v: &Value) -> Result<&str, String> {
    v.as_str().ok_or("Required RFIC string absent".into())
}
fn id(v: &Value) -> Result<&str, String> {
    let x = s(v)?;
    check(super::name(x), "Invalid RFIC native name")?;
    Ok(x)
}
fn b(v: &Value) -> Result<bool, String> {
    v.as_bool().ok_or("Required RFIC boolean absent".into())
}
fn u(v: &Value) -> Result<u64, String> {
    v.as_u64()
        .ok_or("Required positive RFIC integer absent".into())
}
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.)
}
fn q(v: &Value, unit: &str) -> Result<f64, String> {
    check(v["unit"] == unit, "RFIC quantity unit differs")?;
    number(&v["value"])
}
fn hz(v: &Value) -> Result<f64, String> {
    let scale = match s(&v["unit"])? {
        "Hz" => 1.,
        "GHz" => 1e9,
        "MHz" => 1e6,
        "kHz" => 1e3,
        _ => return Err("Frequency unit unavailable".into()),
    };
    let n = number(&v["value"])? * scale;
    check(n > 0. && n.is_finite(), "Frequency invalid")?;
    Ok(n)
}
fn length(v: f64, unit: &str) -> String {
    format!("{v:.17e}{unit}")
}
impl Preparation {
    /// Bind the existing generic saved-network operation to the exact RFIC
    /// source, port order and complete declared sweep. It does not claim a
    /// solved or converged design, and cannot authorize Analyze.
    pub fn saved_network_request(
        &self,
        original_solve_id: &str,
        sweep_name: &str,
        output_file: &str,
    ) -> Result<super::network_export::Request, String> {
        let plan = self.plan()?;
        let index = plan
            .setup
            .sweeps
            .iter()
            .position(|s| s.name == sweep_name)
            .ok_or("RFIC network sweep absent from canonical source")?;
        let sources = array(&self.simir["excitations"])?
            .iter()
            .map(|e| {
                Ok(super::network_export::Source {
                    name: s(&e["id"])?.into(),
                    power_w: q(&e["power"], "W")?,
                    phase_deg: q(&e["modal_contract"]["phase"], "deg")?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let request = super::network_export::Request {
            schema: super::network_export::SCHEMA.into(),
            original_solve_id: original_solve_id.into(),
            setup_name: plan.setup.id,
            sweep_name: sweep_name.into(),
            nominal_variations: vec![],
            output_file: output_file.into(),
            port_names: sources.iter().map(|e| format!("{}:1", e.name)).collect(),
            frequencies_hz: plan.frequencies_hz[index].clone(),
            sources,
            include_port_post_processing: Some(true),
        };
        request.validate()?;
        Ok(request)
    }
    pub fn verify_network_request(
        &self,
        request: &super::network_export::Request,
    ) -> Result<(), String> {
        check(
            *request
                == self.saved_network_request(
                    &request.original_solve_id,
                    &request.sweep_name,
                    &request.output_file,
                )?,
            "Saved RFIC network differs from exact canonical setup/frequencies/ports/source",
        )
    }
    /// Preserve the original RFIC reader's exact frequency check; the legacy
    /// generic Touchstone caller retains its older representation tolerance.
    pub fn verify_network_output(
        &self,
        request: &super::network_export::Request,
        output: &Value,
    ) -> Result<(), String> {
        self.verify_network_request(request)?;
        let (parsed, frequencies) = super::touchstone::parse_with_si_frequencies(
            s(&output["raw_export_text"])?,
            request.port_names.len(),
        )?;
        check(
            frequencies == request.frequencies_hz
                && json!(parsed.frequencies_ghz) == output["network"]["frequencies_ghz"],
            "Native RFIC network frequencies differ; no interpolation or numerical tolerance",
        )
    }
    pub fn project_path(&self) -> PathBuf {
        self.run_root.join(format!("{}.aedt", self.project_name))
    }
    pub fn validate(&self) -> Result<(), String> {
        check(self.schema == SCHEMA, "RFIC construction schema differs")?;
        rfic_geometry::Projection {
            schema: rfic_geometry::PAYLOAD_SCHEMA.into(),
            run_root: self.run_root.clone(),
            project_name: self.project_name.clone(),
            design_name: self.design_name.clone(),
            simir: self.simir.clone(),
        }
        .validate()?;
        super::reject_links(&self.run_root)?;
        check(
            self.project_path().to_string_lossy().encode_utf16().count()
                + self.design_name.len()
                + 100
                <= 240,
            "RFIC native path budget exceeded",
        )?;
        self.plan().map(|_| ())
    }
    pub fn plan(&self) -> Result<Plan, String> {
        let geometry = rfic_geometry::Request {
            simir: self.simir.clone(),
        }
        .plan()?;
        check(
            geometry.family == "rfic60"
                && geometry.current_sheets.is_empty()
                && geometry.physical_geometry_manifest.is_some()
                && geometry.source_plan.required_solution_type == super::V242_MODAL_SOLUTION,
            "Native RFIC preparation currently admits ordinary finite-volume modal physical60 only; array/current/calibration have separate readback/export gates",
        )?;
        let materials = array(&self.simir["materials"])?
            .iter()
            .map(Material::from_simir)
            .collect::<Result<Vec<_>, _>>()?;
        let study = &geometry.study;
        let policy = &study["solver_hints"]["evidence_policy"];
        check(
            study["kind"] == "fem_frequency_domain"
                && study["mesh"]["resolution"] == "adaptive"
                && policy["current_adapter_applies_setup_policy"] == true,
            "Explicit RFIC adaptive policy required",
        )?;
        let mut setup = super::scene::Setup {
            id: id(&study["id"])?.into(),
            frequency_hz: hz(&study["frequency"])?,
            max_delta_s: number(&policy["max_delta_s"])?,
            maximum_passes: u(&policy["maximum_passes"])?,
            minimum_passes: u(&policy["minimum_passes"])?,
            minimum_converged_passes: u(&policy["minimum_converged_passes"])?,
            percent_refinement: number(&policy["percent_refinement"])?,
            basis_order: u(&policy["basis_order"])?,
            sweeps: vec![],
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
            "RFIC adaptive settings invalid/unsupported",
        )?;
        check(
            policy["max_delta_energy"].is_null(),
            "Energy convergence belongs to the distinct current-source route",
        )?;
        let mut frequencies_hz = vec![];
        let mut names = BTreeSet::new();
        for sw in array(&study["sweeps"])? {
            let name = id(&sw["name"])?;
            check(
                names.insert(name) && sw["sweep_type"] == "Discrete",
                "Distinct discrete RFIC sweeps required",
            )?;
            let f = array(&sw["frequencies"])?
                .iter()
                .map(hz)
                .collect::<Result<Vec<_>, _>>()?;
            check(
                !f.is_empty() && f.len() <= 1001 && f.windows(2).all(|v| v[1] > v[0]),
                "RFIC frequency roster must be bounded and increasing",
            )?;
            setup.sweeps.push(super::scene::Sweep {
                name: name.into(),
                start_hz: f[0],
                stop_hz: f[f.len() - 1],
                points: f.len() as u64,
                save_fields: b(&sw["save_fields"])?,
                save_rad_fields: b(&sw["save_rad_fields"])?,
            });
            frequencies_hz.push(f);
        }
        check(
            !setup.sweeps.is_empty() && setup.sweeps.len() <= 4,
            "One to four explicit RFIC sweeps required",
        )?;
        let mut mesh = vec![];
        let mut mesh_names = BTreeSet::new();
        for m in array(&study["mesh"]["local_refinements"])? {
            check(
                mesh_names.insert(id(&m["id"])?),
                "Duplicate RFIC mesh operation",
            )?;
            check(
                geometry.objects.iter().any(|o| o["id"] == m["target"]),
                "RFIC mesh target absent",
            )?;
            let n = q(&m["max_cell_size"], &geometry.units)?;
            check(n > 0., "RFIC mesh size invalid")?;
            let inside = if m["inside_selection"].is_null() {
                true
            } else {
                b(&m["inside_selection"])?
            };
            mesh.push(json!({"id":m["id"],"target":m["target"],"size":n,"inside":inside}));
        }
        for e in array(&self.simir["excitations"])? {
            check(
                hz(&e["frequency"])? == setup.frequency_hz,
                "Source/study RFIC frequency differs",
            )?;
            check(q(&e["power"], "W")? >= 0., "Source power invalid")?;
            q(&e["modal_contract"]["phase"], "deg")?;
        }
        Ok(Plan {
            geometry,
            materials,
            setup,
            frequencies_hz,
            mesh,
            native_construction_admitted: true,
            native_execution_verified: false,
        })
    }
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
/// Ordered original native geometry commands; exposed for original-caller
/// differential tests. No vendor calls are performed here.
pub fn geometry_commands(p: &Preparation) -> Result<Vec<(String, Vec<Value>)>, String> {
    let plan = p.plan()?;
    let mut out = vec![];
    let unit = &plan.geometry.units;
    for o in &plan.geometry.objects {
        let name = s(&o["id"])?;
        if o["kind"] == "box" {
            let d = vector::<6>(&o["bounds"])?;
            out.push((
                "CreateBox".into(),
                vec![
                    json!([
                        "NAME:BoxParameters",
                        "XPosition:=",
                        length(d[0], unit),
                        "YPosition:=",
                        length(d[1], unit),
                        "ZPosition:=",
                        length(d[2], unit),
                        "XSize:=",
                        length(d[3] - d[0], unit),
                        "YSize:=",
                        length(d[4] - d[1], unit),
                        "ZSize:=",
                        length(d[5] - d[2], unit)
                    ]),
                    attrs(name, s(&o["material_id"])?, b(&o["solve_inside"])?),
                ],
            ));
        } else {
            let node = array(&p.simir["nodes"])?
                .iter()
                .find(|n| n["id"] == o["id"])
                .ok_or("RFIC node absent")?;
            let g = &node["geometry"]["parameters"];
            let size = vector::<2>(&g["size"])?;
            let (u, v, normal) = match s(&g["orientation"])? {
                "XY" => (0, 1, "Z"),
                "YZ" => (1, 2, "X"),
                "ZX" => (2, 0, "Y"),
                _ => return Err("Sheet plane unsupported".into()),
            };
            let mut origin = [0.; 3];
            origin[u] = -size[0] / 2.;
            origin[v] = -size[1] / 2.;
            out.push((
                "CreateRectangle".into(),
                vec![
                    json!([
                        "NAME:RectangleParameters",
                        "IsCovered:=",
                        true,
                        "XStart:=",
                        length(origin[0], unit),
                        "YStart:=",
                        length(origin[1], unit),
                        "ZStart:=",
                        length(origin[2], unit),
                        "Width:=",
                        length(size[0], unit),
                        "Height:=",
                        length(size[1], unit),
                        "WhichAxis:=",
                        normal
                    ]),
                    attrs(name, "vacuum", true),
                ],
            ));
            let select = json!([
                "NAME:Selections",
                "Selections:=",
                name,
                "NewPartsModelFlag:=",
                "Model"
            ]);
            for (i, a) in vector::<3>(&o["rotation_xyz_deg"])?.into_iter().enumerate() {
                if a != 0. {
                    out.push((
                        "Rotate".into(),
                        vec![
                            select.clone(),
                            json!([
                                "NAME:RotateParameters",
                                "RotateAxis:=",
                                (["X", "Y", "Z"][i]),
                                "RotateAngle:=",
                                length(a, "deg")
                            ]),
                        ],
                    ));
                }
            }
            let t = vector::<3>(&o["translation"])?;
            if t != [0.; 3] {
                out.push((
                    "Move".into(),
                    vec![
                        select,
                        json!([
                            "NAME:TranslateParameters",
                            "TranslateVectorX:=",
                            length(t[0], unit),
                            "TranslateVectorY:=",
                            length(t[1], unit),
                            "TranslateVectorZ:=",
                            length(t[2], unit)
                        ]),
                    ],
                ));
            }
        }
    }
    Ok(out)
}
pub fn setup_arguments(plan: &Plan) -> Value {
    let x = &plan.setup;
    json!([
        format!("NAME:{}", x.id),
        "SolveType:=",
        "Single",
        "Frequency:=",
        length(x.frequency_hz, "Hz"),
        "MaxDeltaS:=",
        x.max_delta_s,
        "PortsOnly:=",
        false,
        "UseMatrixConv:=",
        false,
        "MaximumPasses:=",
        x.maximum_passes,
        "MinimumPasses:=",
        x.minimum_passes,
        "MinimumConvergedPasses:=",
        x.minimum_converged_passes,
        "PercentRefinement:=",
        x.percent_refinement,
        "IsEnabled:=",
        true,
        ["NAME:MeshLink", "ImportMesh:=", false],
        "BasisOrder:=",
        x.basis_order,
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
    ])
}
pub fn sweep_arguments(plan: &Plan, index: usize) -> Result<Value, String> {
    let sw = plan.setup.sweeps.get(index).ok_or("Sweep index absent")?;
    let f = &plan.frequencies_hz[index];
    let mut ranges = vec![json!("NAME:SweepRanges")];
    for freq in &f[1..] {
        ranges.push(json!([
            "NAME:Subrange",
            "RangeType:=",
            "SinglePoints",
            "RangeStart:=",
            length(*freq, "Hz"),
            "RangeEnd:=",
            length(*freq, "Hz"),
            "SaveSingleField:=",
            false
        ]));
    }
    Ok(json!([
        format!("NAME:{}", sw.name),
        "IsEnabled:=",
        true,
        "RangeType:=",
        "SinglePoints",
        "RangeStart:=",
        length(f[0], "Hz"),
        "RangeEnd:=",
        length(f[0], "Hz"),
        "SaveSingleField:=",
        false,
        "Type:=",
        "Discrete",
        "SaveFields:=",
        sw.save_fields,
        "SaveRadFields:=",
        sw.save_rad_fields,
        "ExtrapToDC:=",
        false,
        "SMatrixOnlySolveMode:=",
        "Auto",
        ranges
    ]))
}
async fn module(c: &mut Client, d: &w::Service, name: &str) -> Result<w::Service, String> {
    let r: w::Returned = c.call(d, w::Method::GetModule, w::text(name)).await?;
    r.service("aedt.module.Native")
}
pub async fn construct(c: &mut Client, p: &Preparation) -> Result<super::patch::Built, String> {
    use w::Method as M;
    let plan = p.plan()?;
    let v: w::Text = c.call(&w::desktop(), M::GetVersion, w::Empty {}).await?;
    check(v.value == "2024.2.0", "RFIC AEDT version differs")?;
    let project: w::Returned = c
        .call(&w::desktop(), M::NewProject, w::text(&p.project_name))
        .await?;
    let project = project.service("aedt.project.ProjectIDL")?;
    let d: w::Returned = c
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
    let d = d.service("aedt.hfss.design.HfssDesignIDL")?;
    super::read_constructed_modal(c, &d).await?;
    let ed: w::Returned = c
        .call(&d, M::SetActiveEditor, w::text("3D Modeler"))
        .await?;
    let ed = ed.service("aedt.geometry3d.Geometry3DIDL")?;
    call(
        c,
        &ed,
        M::SetModelUnits,
        vec![json!([
            "NAME:Units Parameter",
            "Units:=",
            plan.geometry.units,
            "Rescale:=",
            false
        ])],
    )
    .await?;
    let materials = super::materials::define(c, &project, &plan.materials).await?;
    for (method, args) in geometry_commands(p)? {
        let m = match method.as_str() {
            "CreateBox" => M::CreateBox,
            "CreateRectangle" => M::CreateRectangle,
            "Rotate" => M::Rotate,
            "Move" => M::Move,
            _ => return Err("Unexpected geometry command".into()),
        };
        let value = call(c, &ed, m, args.clone()).await?;
        if matches!(m, M::CreateBox | M::CreateRectangle) {
            check(value == args[1][2], "Native RFIC object name differs")?;
        }
    }
    let boundary = module(c, &d, "BoundarySetup").await?;
    for port in &plan.geometry.ports {
        let line: [[f64; 3]; 2] =
            serde_json::from_value(port["line"].clone()).map_err(|e| e.to_string())?;
        let unit = &plan.geometry.units;
        let z = length(number(&port["reference_ohm"])?, "ohm");
        call(
            c,
            &boundary,
            M::AssignLumpedPort,
            vec![json!([
                format!("NAME:{}", s(&port["id"])?),
                "Objects:=",
                [port["sheet"]],
                "DoDeembed:=",
                false,
                "RenormalizeAllTerminals:=",
                port["renormalize"],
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
                            line[0].map(|x| length(x, unit)),
                            "End:=",
                            line[1].map(|x| length(x, unit))
                        ],
                        "AlignmentGroup:=",
                        0,
                        "CharImp:=",
                        "Zpi",
                        "RenormImp:=",
                        z
                    ]
                ],
                "ShowReporterFilter:=",
                false,
                "ReporterFilter:=",
                [true],
                "Impedance:=",
                z
            ])],
        )
        .await?;
    }
    for bd in array(&plan.geometry.boundaries)? {
        call(
            c,
            &boundary,
            M::AssignRadiation,
            vec![json!([
                format!("NAME:{}", s(&bd["id"])?),
                "Objects:=",
                [bd["target"]],
                "IsFssReference:=",
                false,
                "IsForPML:=",
                false
            ])],
        )
        .await?;
    }
    let sol = module(c, &d, "Solutions").await?;
    let sources = array(&p.simir["excitations"])?
        .iter()
        .map(|e| {
            Ok(super::unit_sources::Source {
                source_id: s(&e["id"])?.into(),
                native_name: s(&e["id"])?.into(),
                power_w: q(&e["power"], "W")?,
                phase_deg: q(&e["modal_contract"]["phase"], "deg")?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    super::unit_sources::apply(
        c,
        &d,
        &sol,
        &super::unit_sources::Assignment {
            sources,
            include_port_post_processing: true,
        },
    )
    .await?;
    let source = super::saved_outputs::source(c, &sol).await?;
    verify_source(p, &source)?;
    let analysis = module(c, &d, "AnalysisSetup").await?;
    call(
        c,
        &analysis,
        M::InsertSetup,
        vec![json!("HfssDriven"), setup_arguments(&plan)],
    )
    .await?;
    for i in 0..plan.setup.sweeps.len() {
        call(
            c,
            &analysis,
            M::InsertFrequencySweep,
            vec![json!(plan.setup.id), sweep_arguments(&plan, i)?],
        )
        .await?;
    }
    let mesh = module(c, &d, "MeshSetup").await?;
    for m in &plan.mesh {
        call(
            c,
            &mesh,
            M::AssignLengthOp,
            vec![json!([
                format!("NAME:{}", s(&m["id"])?),
                "Type:=",
                "LengthBased",
                "RefineInside:=",
                m["inside"],
                "Enabled:=",
                true,
                "Objects:=",
                [m["target"]],
                "RestrictElem:=",
                false,
                "NumMaxElem:=",
                "1000",
                "RestrictLength:=",
                true,
                "MaxLength:=",
                length(number(&m["size"])?, &plan.geometry.units)
            ])],
        )
        .await?;
    }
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
        "Source changed across RFIC reopening",
    )?;
    built.evidence["construction_materials"] = materials;
    built.evidence["scope"] =
        json!("Unsolved native finite-volume RFIC construction and saved-model readback");
    Ok(built)
}
fn native_number(v: &Value) -> Result<f64, String> {
    super::quantity::value(v, "", false, false)
}
pub fn verify_source(p: &Preparation, source: &Value) -> Result<(), String> {
    let e = array(&p.simir["excitations"])?;
    let names = array(&source["sources"])?;
    let modes = array(&source["modes"])?;
    let powers = array(&source["magnitudes"])?;
    let phases = array(&source["phases"])?;
    check(
        [names.len(), modes.len(), powers.len(), phases.len()]
            .iter()
            .all(|n| *n == e.len()),
        "Native RFIC source roster differs",
    )?;
    let mut seen = BTreeSet::new();
    for i in 0..names.len() {
        let name = s(&names[i])?;
        check(
            seen.insert(name) && modes[i] == "1",
            "Native RFIC source repeated/mode changed",
        )?;
        let source = e
            .iter()
            .find(|v| v["id"] == name)
            .ok_or("Native RFIC source unknown")?;
        for (raw, unit, expected) in [
            (&powers[i], "W", q(&source["power"], "W")?),
            (
                &phases[i],
                "deg",
                q(&source["modal_contract"]["phase"], "deg")?,
            ),
        ] {
            let v = super::quantity::exact(s(raw)?, unit)?;
            check(
                v.is_finite() && close(v, expected),
                "Native RFIC source value differs",
            )?;
        }
    }
    check(
        source["port_post_processing"] == true
            || source["port_post_processing"].as_f64() == Some(1.),
        "Native ordinary RFIC port postprocessing differs",
    )
}
/// The v242 modal excitation registry names modes (P1:1), while boundary
/// assignment and the source roster use the boundary identity (P1).
pub fn verify_excitation_registry(p: &Preparation, actual: &Value) -> Result<(), String> {
    let expected = p
        .plan()?
        .geometry
        .ports
        .iter()
        .map(|port| {
            Ok([
                json!(format!("{}:1", s(&port["id"])?)),
                json!("Lumped Port"),
            ])
        })
        .collect::<Result<Vec<_>, String>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    check(
        *actual == json!(expected),
        "RFIC native excitation registry differs",
    )
}
pub async fn open_saved(c: &mut Client, p: &Preparation) -> Result<super::patch::Built, String> {
    use w::Method as M;
    let plan = p.plan()?;
    let bytes = std::fs::read(p.project_path()).map_err(|e| e.to_string())?;
    let persisted = saved::verify(&bytes, &plan)?;
    let proj: w::Returned = c
        .call(
            &w::desktop(),
            M::OpenProject,
            w::text(p.project_path().to_str().ok_or("Project path encoding")?),
        )
        .await?;
    let proj = proj.service("aedt.project.ProjectIDL")?;
    let d: w::Returned = c
        .call(&proj, M::SetActiveDesign, w::text(&p.design_name))
        .await?;
    let d = d.service("aedt.hfss.design.HfssDesignIDL")?;
    super::read_constructed_modal(c, &d).await?;
    let ed: w::Returned = c
        .call(&d, M::SetActiveEditor, w::text("3D Modeler"))
        .await?;
    let ed = ed.service("aedt.geometry3d.Geometry3DIDL")?;
    let units: w::Text = c.call(&ed, M::GetModelUnits, w::Empty {}).await?;
    check(
        units.value == plan.geometry.units,
        "RFIC persisted units differ",
    )?;
    let mut objects = vec![];
    for o in &plan.geometry.objects {
        let name = s(&o["id"])?;
        let bb = call(c, &ed, M::GetObjectBoundingBox, vec![json!(name)]).await?;
        let expected = vector::<6>(&o["bounds"])?;
        let actual = array(&bb)?;
        check(
            actual.len() == 6
                && actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| native_number(a).is_ok_and(|a| close(a, b))),
            "RFIC observed bounding box differs",
        )?;
        let mut observed = json!({"name":name,"native_bounds":bb});
        if o["kind"] == "box" {
            let property = |key: &str| w::Property {
                tab: "Geometry3DAttributeTab".into(),
                server: name.into(),
                property: key.into(),
            };
            let mat: w::Text = c
                .call(&ed, M::GetPropertyValue, property("Material"))
                .await?;
            let inside: w::Text = c
                .call(&ed, M::GetPropertyValue, property("Solve Inside"))
                .await?;
            check(
                mat.value.trim_matches('"') == s(&o["material_id"])?
                    && inside.value.eq_ignore_ascii_case("true"),
                "RFIC finite volume material/Solve Inside differs",
            )?;
            let volume = call(c, &ed, M::GetObjectVolume, vec![json!(name)]).await?;
            let expected_volume = (0..3)
                .map(|k| expected[k + 3] - expected[k])
                .product::<f64>();
            check(
                close(native_number(&volume)?, expected_volume),
                "RFIC native volume differs",
            )?;
            observed["material"] = json!(mat.value);
            observed["solve_inside"] = json!(inside.value);
            observed["volume"] = volume;
        } else {
            let ids = call(c, &ed, M::GetVertexIDsFromObject, vec![json!(name)]).await?;
            let ids = array(&ids)?;
            check(ids.len() == 4, "RFIC sheet vertex count differs")?;
            let mut vertices = vec![];
            for vertex in ids {
                let n = native_number(vertex)?;
                check(n > 0. && n.fract() == 0., "Native vertex identity invalid")?;
                let pos = call(c, &ed, M::GetVertexPosition, vec![json!(n as i64)]).await?;
                let v = array(&pos)?
                    .iter()
                    .map(native_number)
                    .collect::<Result<Vec<_>, _>>()?;
                check(v.len() == 3, "Native vertex shape differs")?;
                vertices.push(v);
            }
            let expected = array(&o["vertices"])?;
            let mut matched = BTreeSet::new();
            for point in &vertices {
                let i = expected
                    .iter()
                    .position(|q| {
                        vector::<3>(q)
                            .is_ok_and(|v| v.into_iter().zip(point).all(|(a, b)| close(a, *b)))
                    })
                    .ok_or("Native RFIC sheet vertex differs")?;
                check(matched.insert(i), "Native sheet has duplicate vertex")?;
            }
            observed["vertices"] = json!(vertices);
        }
        objects.push(observed);
    }
    for (group, kind) in [("Solids", "box"), ("Sheets", "plane")] {
        let actual = call(c, &ed, M::GetObjectsInGroup, vec![json!(group)]).await?;
        let names = array(&actual)?
            .iter()
            .map(s)
            .collect::<Result<BTreeSet<_>, _>>()?;
        let expected = plan
            .geometry
            .objects
            .iter()
            .filter(|o| o["kind"] == kind)
            .map(|o| s(&o["id"]))
            .collect::<Result<BTreeSet<_>, _>>()?;
        check(names == expected, "RFIC native object inventory differs")?;
    }
    let bd = module(c, &d, "BoundarySetup").await?;
    let ex = call(c, &bd, M::GetExcitations, vec![]).await?;
    verify_excitation_registry(p, &ex)?;
    let mut assignments = vec![];
    for (name, target) in plan
        .geometry
        .ports
        .iter()
        .map(|p| (&p["id"], &p["sheet"]))
        .chain(
            array(&plan.geometry.boundaries)?
                .iter()
                .map(|b| (&b["id"], &b["target"])),
        )
    {
        let oid = call(c, &ed, M::GetObjectIDByName, vec![target.clone()]).await?;
        let faces = call(c, &ed, M::GetFaceIDs, vec![target.clone()]).await?;
        let actual = call(c, &bd, M::GetBoundaryAssignment, vec![name.clone()]).await?;
        check(
            super::patch::assignment_matches(&actual, &oid, &faces)?,
            "RFIC native boundary assignment differs",
        )?;
        assignments.push(json!({"name":name,"object":target,"faces":faces,"assignment":actual}));
    }
    let sol = module(c, &d, "Solutions").await?;
    let source = super::saved_outputs::source(c, &sol).await?;
    verify_source(p, &source)?;
    Ok(super::patch::Built {
        project: proj,
        design: d,
        objects,
        evidence: json!({"scope":"Read-only native RFIC saved-model reopening","project":p.project_path(),"project_reopened":true,"solution_type":super::V242_MODAL_SOLUTION,"plan":plan,"persisted_settings":persisted,"reopened_source":source,"boundary_assignments":assignments,"analyze_calls":0,"output_extraction_performed":false,"native_solve_executed":false,"scientific_qualification":false}),
    })
}
pub fn verify_details(p: &Preparation, details: &Value) -> Result<Value, String> {
    let plan = p.plan()?;
    let nodes = array(&details["nodes"])?;
    let find = |path: &str, key: &str| -> Result<&Value, String> {
        let matches = nodes
            .iter()
            .filter(|n| n["path"] == path)
            .collect::<Vec<_>>();
        check(
            matches.len() == 1,
            "RFIC native property path absent/duplicate",
        )?;
        check(
            matches[0]["properties"][key]["status"] == "read",
            &format!("RFIC native property unavailable {path}/{key}"),
        )?;
        Ok(&matches[0]["properties"][key]["value"])
    };
    for m in &plan.materials {
        let value = &details["materials"][&m.name];
        check(value["status"] == "read", "Native RFIC material absent")?;
        m.verify(&value["native_definition"])?;
    }
    for port in &plan.geometry.ports {
        let path = format!("Excitations/{}", s(&port["id"])?);
        for (key, value) in [
            ("Type", json!("Lumped Port")),
            ("Num Modes", json!("1")),
            ("Deembed", json!(false)),
            ("Renorm All Modes", json!(true)),
        ] {
            let observed = find(&path, key)?;
            check(
                if key == "Num Modes" {
                    super::quantity::count_equal(observed, 1)
                } else {
                    *observed == value
                },
                &format!("RFIC native port {key} differs"),
            )?;
        }
        for key in ["Impedance", "Renorm Imped"] {
            let value = super::quantity::converted(s(find(&path, key)?)?, "ohm", false)?;
            check(
                close(value, number(&port["reference_ohm"])?),
                "Native port impedance differs",
            )?;
        }
    }
    for boundary in array(&plan.geometry.boundaries)? {
        check(
            find(&format!("Boundaries/{}", s(&boundary["id"])?), "Type")? == "Radiation",
            "RFIC native radiation differs",
        )?;
    }
    let path = format!("Analysis/{}", plan.setup.id);
    for (key, value) in [
        ("Delta S", plan.setup.max_delta_s),
        ("Passes", plan.setup.maximum_passes as f64),
        ("Percent Refinement", plan.setup.percent_refinement),
    ] {
        check(
            close(native_number(find(&path, key)?)?, value),
            "RFIC native setup differs",
        )?;
    }
    check(
        find(&path, "Basis Order")? == "First Order"
            && find(&path, "Solver Type")? == "Direct Solver",
        "RFIC native basis/solver differs",
    )?;
    for m in &plan.mesh {
        let path = format!("Mesh/{}", s(&m["id"])?);
        for (key, value) in [
            ("Enabled", json!(true)),
            ("Restrict Length", json!(true)),
            ("Restrict Max Elems", json!(false)),
            (
                "Region",
                json!(if b(&m["inside"])? {
                    "Inside Selection"
                } else {
                    "On Selection"
                }),
            ),
        ] {
            check(*find(&path, key)? == value, "RFIC native mesh flags differ")?;
        }
        let unit = &plan.geometry.units;
        let x = super::quantity::converted(s(find(&path, "Max Length")?)?, unit, false)?;
        check(
            close(x, number(&m["size"])?),
            "RFIC native mesh size differs",
        )?;
    }
    saved::verify(
        &std::fs::read(p.project_path()).map_err(|e| e.to_string())?,
        &plan,
    )?;
    Ok(
        json!({"native_materials_ports_boundaries_setup_mesh_verified":true,"persisted_frequency_roster_verified":true,"native_execution_verified":true,"analyze_calls":0,"scientific_qualification":false,"output_extraction_performed":false}),
    )
}
