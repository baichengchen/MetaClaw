//! Shared constructor and copy-only patch model readback. No creation or solve APIs.
use super::*;
use w::Method as M;

struct UnionExpected {
    body: Body,
    members: Vec<String>,
    volume: f64,
    area: f64,
}
fn expected_union(plan: &Plan, group: &[usize]) -> Result<UnionExpected, String> {
    require(
        !group.is_empty() && group.iter().all(|i| *i < plan.bodies.len()),
        "Invalid union members",
    )?;
    require(
        group.iter().copied().collect::<BTreeSet<_>>().len() == group.len(),
        "Duplicate union member",
    )?;
    let mut body = plan.bodies[group[0]].clone();
    let mut volume_sum = 0.;
    let mut area = 0.;
    let mut members = vec![];
    for i in group {
        let b = &plan.bodies[*i];
        require(b.copper, "Non-copper union member")?;
        members.push(b.name.clone());
        volume_sum += volume(b.bounds_mm);
        let d = size(b.bounds_mm);
        area += 2. * (d[0] * d[1] + d[0] * d[2] + d[1] * d[2]);
        for a in 0..3 {
            body.bounds_mm[2 * a] = body.bounds_mm[2 * a].min(b.bounds_mm[2 * a]);
            body.bounds_mm[2 * a + 1] = body.bounds_mm[2 * a + 1].max(b.bounds_mm[2 * a + 1]);
        }
    }
    for (j, a) in group.iter().enumerate() {
        for other in &group[j + 1..] {
            let aa = plan.bodies[*a].bounds_mm;
            let bb = plan.bodies[*other].bounds_mm;
            if face_contact(aa, bb) {
                let d: Vec<_> = (0..3)
                    .map(|k| aa[2 * k + 1].min(bb[2 * k + 1]) - aa[2 * k].max(bb[2 * k]))
                    .filter(|v| *v > 1e-10)
                    .collect();
                area -= 2. * d.iter().product::<f64>();
            }
        }
    }
    Ok(UnionExpected {
        body,
        members,
        volume: volume_sum,
        area,
    })
}
fn ids(value: &Value) -> Result<Vec<f64>, String> {
    let values = arr(value)?
        .iter()
        .map(native_number)
        .collect::<Result<Vec<_>, _>>()?;
    require(
        !values.is_empty()
            && values.len() <= 10000
            && values.iter().all(|v| *v > 0. && v.fract() == 0.),
        "Invalid native face/edge identifiers",
    )?;
    let mut distinct = values.clone();
    distinct.sort_by(f64::total_cmp);
    require(
        !distinct.windows(2).any(|v| v[0] == v[1]),
        "Duplicate native identifier",
    )?;
    Ok(values)
}
pub(super) async fn union(
    c: &mut Client,
    editor: &w::Service,
    plan: &Plan,
    group: &[usize],
) -> Result<(Body, Value), String> {
    let expected = expected_union(plan, group)?;
    let observed = number(
        &invoke(
            c,
            editor,
            M::GetObjectVolume,
            vec![json!(expected.body.name)],
        )
        .await?,
    )?;
    require(
        (observed - expected.volume).abs() <= 1e-8 * expected.volume.max(1.),
        "Union native volume differs",
    )?;
    let faces = invoke(c, editor, M::GetFaceIDs, vec![json!(expected.body.name)]).await?;
    ids(&faces)?;
    let mut area = 0.;
    let mut areas = vec![];
    for id in arr(&faces)? {
        let value = number(&invoke(c, editor, M::GetFaceArea, vec![id.clone()]).await?)?;
        require(value > 0., "Nonpositive native face area")?;
        area += value;
        areas.push(value);
    }
    require(
        (area - expected.area).abs() <= 1e-8 * expected.area.max(1.),
        "Union external surface area differs; internal faces may remain",
    )?;
    let evidence = json!({"survivor":expected.body.name,"members":expected.members,"expected_volume_mm3":expected.volume,"native_volume_mm3":observed,"expected_external_area_mm2":expected.area,"native_face_area_mm2":area,"native_face_ids":faces,"native_face_areas_mm2":areas,"shared_internal_faces_removed":true});
    Ok((expected.body, evidence))
}

pub(super) async fn geometry(
    c: &mut Client,
    editor: &w::Service,
    boundary: &w::Service,
    plan: &Plan,
    survivors: &[Body],
) -> Result<Value, String> {
    let b = plan.port_bounds_mm;
    let mut objects = vec![];
    for b in survivors {
        let actual = invoke(c, editor, M::GetObjectBoundingBox, vec![json!(b.name)]).await?;
        let v = arr(&actual)?;
        let expected = [
            b.bounds_mm[0],
            b.bounds_mm[2],
            b.bounds_mm[4],
            b.bounds_mm[1],
            b.bounds_mm[3],
            b.bounds_mm[5],
        ];
        require(v.len() == 6, "Native bounds length differs")?;
        for (v, e) in v.iter().zip(expected) {
            let a = super::super::quantity::value(v, "", false, false)?;
            require(close(a, e), "Native bounds differ")?;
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
        require(
            material.value.trim_matches('"') == b.material
                && inside.value.to_ascii_lowercase() == (!b.copper).to_string(),
            "Native material/solve inside differs",
        )?;
        objects.push(json!({"name":b.name,"material":material.value,"solve_inside":inside.value,"native_bounds":actual}));
    }
    let roster = invoke(c, editor, M::GetObjectsInGroup, vec![json!("Solids")]).await?;
    let actual: BTreeSet<_> = arr(&roster)?.iter().map(text).collect::<Result<_, _>>()?;
    let expected: BTreeSet<_> = survivors.iter().map(|b| b.name.as_str()).collect();
    require(actual == expected, "Native union roster differs")?;
    let sheets = invoke(c, editor, M::GetObjectsInGroup, vec![json!("Sheets")]).await?;
    require(
        sheets == json!(["port_aperture"]),
        "Native sheet roster differs",
    )?;
    let port_native = invoke(
        c,
        editor,
        M::GetObjectBoundingBox,
        vec![json!("port_aperture")],
    )
    .await?;
    let expected = [b[0], b[2], b[4], b[1], b[3], b[5]];
    let vals = arr(&port_native)?;
    require(vals.len() == 6, "Port bounds count differs")?;
    for (v, e) in vals.iter().zip(expected) {
        let a = super::super::quantity::value(v, "", false, false)?;
        require(close(a, e), "Native port geometry differs")?;
    }
    let mut assignments = vec![];
    for (boundary_name, object) in [
        ("P1", "port_aperture"),
        ("open_radiation", "open_radiation_Region"),
    ] {
        let id = invoke(c, editor, M::GetObjectIDByName, vec![json!(object)]).await?;
        let actual = invoke(
            c,
            boundary,
            M::GetBoundaryAssignment,
            vec![json!(boundary_name)],
        )
        .await?;
        let faces = invoke(c, editor, M::GetFaceIDs, vec![json!(object)]).await?;
        require(
            assignment_matches(&actual, &id, &faces)?,
            "Native boundary assignment differs",
        )?;
        assignments.push(json!({"boundary":boundary_name,"object":object,"object_id":id,"object_face_ids":faces,"native_assignment":actual}));
    }
    Ok(
        json!({"objects":objects,"port_native_bounds_mm":port_native,"boundary_assignments":assignments,"native_solid_roster":roster,"native_sheet_roster":sheets}),
    )
}

pub(super) async fn endpoints(
    c: &mut Client,
    editor: &w::Service,
    plan: &Plan,
    saved: &str,
) -> Result<(Value, Value), String> {
    let endpoints = saved_port_endpoints(saved)?;
    let mut endpoint_readback = vec![];
    let sheet_edges = invoke(
        c,
        editor,
        M::GetEdgeIDsFromObject,
        vec![json!("port_aperture")],
    )
    .await?;
    for ((id, point), expected) in endpoints.iter().zip(plan.integration_line_mm) {
        require(
            point.iter().zip(expected).all(|(a, b)| close(*a, b)),
            "Saved ordered port coordinates differ",
        )?;
        require(
            arr(&sheet_edges)?
                .iter()
                .any(|v| v.as_str() == Some(id.to_string().as_str()) || v.as_i64() == Some(*id)),
            "Port endpoint is not attached to its sheet",
        )?;
        let native = invoke(
            c,
            editor,
            M::GetEdgePositionAtNormalizedParameter,
            vec![json!(id), json!(0.5)],
        )
        .await?;
        let actual = arr(&native)?
            .iter()
            .map(native_number)
            .collect::<Result<Vec<_>, _>>()?;
        require(
            actual.len() == 3 && actual.iter().zip(expected).all(|(a, b)| close(*a, b)),
            "Native ordered port edge midpoint differs",
        )?;
        endpoint_readback
            .push(json!({"edge_id":id,"saved_point_mm":point,"native_midpoint_mm":actual}));
    }
    ids(&sheet_edges)?;
    Ok((json!(endpoint_readback), sheet_edges))
}

fn exterior(plan: &Plan) -> Body {
    Body {
        name: "open_radiation_Region".into(),
        bounds_mm: plan.exterior_mm,
        copper: false,
        material: "vacuum".into(),
        max_length_mm: 0.,
    }
}

/// Opens only the owned staged copy. No geometry/material/source setter, save,
/// analysis or export is reachable through this function.
pub async fn open_saved(c: &mut Client, p: &Preparation) -> Result<Built, String> {
    let plan = p.plan()?;
    let saved = String::from_utf8(super::super::retained::read(&p.project_path())?)
        .map_err(|e| e.to_string())?;
    verify_saved_scope(&saved, &p.design_name)?;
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
    super::super::read_constructed_modal(c, &design).await?;
    let editor: w::Returned = c
        .call(&design, M::SetActiveEditor, w::text("3D Modeler"))
        .await?;
    let editor = editor.service("aedt.geometry3d.Geometry3DIDL")?;
    let units: w::Text = c.call(&editor, M::GetModelUnits, w::Empty {}).await?;
    require(units.value == "mm", "Saved patch units differ")?;
    let mut survivors: Vec<_> = plan.bodies.iter().filter(|b| !b.copper).cloned().collect();
    let mut unions = vec![];
    for group in &plan.copper_components {
        let (body, evidence) = union(c, &editor, &plan, group).await?;
        survivors.push(body);
        unions.push(evidence);
    }
    survivors.push(exterior(&plan));
    let boundary = module(c, &design, "BoundarySetup").await?;
    let geometry = geometry(c, &editor, &boundary, &plan, &survivors).await?;
    let (endpoints, sheet_edges) = endpoints(c, &editor, &plan, &saved).await?;
    let solutions = module(c, &design, "Solutions").await?;
    let source = super::super::saved_outputs::source(c, &solutions).await?;
    super::super::saved_outputs::validate_source(&source)?;
    let boundaries = invoke(c, &boundary, M::GetBoundaries, vec![]).await?;
    let excitations = invoke(c, &boundary, M::GetExcitations, vec![]).await?;
    require(
        boundaries == json!(["open_radiation", "Radiation"])
            && excitations == json!(["P1:1", "Lumped Port"]),
        "Saved patch boundary/mode roster differs",
    )?;
    let mut extra_geometry = serde_json::Map::new();
    for group in ["Lines", "Unclassified"] {
        let roster = invoke(c, &editor, M::GetObjectsInGroup, vec![json!(group)]).await?;
        require(roster == json!([]), "Unaccounted saved patch geometry")?;
        extra_geometry.insert(group.into(), roster);
    }
    Ok(Built {
        project,
        design,
        objects: arr(&geometry["objects"])?.clone(),
        evidence: json!({"scope":"Read-only saved frozen patch verification","read_only":true,"project":p.project_path(),"solution_type":super::super::V242_MODAL_SOLUTION,"units":"mm","plan":plan,"copper_unions":unions,"source":source,"boundaries":boundaries,"excitations":excitations,"boundary_assignments":geometry["boundary_assignments"],"port_native_bounds_mm":geometry["port_native_bounds_mm"],"ordered_port_endpoints":endpoints,"port_sheet_edge_ids":sheet_edges,"native_solid_roster":geometry["native_solid_roster"],"native_sheet_roster":geometry["native_sheet_roster"],"extra_geometry":extra_geometry,"construction_calls":0,"analyze_calls":0,"native_solve_executed":false,"scientific_qualification":false}),
    })
}
fn check_bounds(actual: &Value, b: [f64; 6]) -> Result<(), String> {
    let a = arr(actual)?;
    let expected = [b[0], b[2], b[4], b[1], b[3], b[5]];
    require(a.len() == 6, "Recorded bounds length differs")?;
    for (a, b) in a.iter().zip(expected) {
        require(close(native_number(a)?, b), "Recorded bounds differ")?;
    }
    Ok(())
}
/// Rechecks persisted observed values; a stored verification Boolean alone is
/// insufficient. This preserves the constructor's volume/external-area proof,
/// which is separate from arbitrary-shape topology or numerical qualification.
pub fn verify_recorded(p: &Preparation, e: &Value) -> Result<(), String> {
    let plan = p.plan()?;
    require(
        e["read_only"] == true
            && e["project"] == json!(p.project_path())
            && e["solution_type"] == super::super::V242_MODAL_SOLUTION
            && e["units"] == "mm"
            && e["plan"] == json!(plan)
            && e["construction_calls"] == 0
            && e["analyze_calls"] == 0
            && e["native_solve_executed"] == false,
        "Saved patch identity/scope differs",
    )?;
    super::super::saved_outputs::validate_source(&e["source"])?;
    require(
        e["source_after"] == e["source"],
        "Saved patch source changed during readback",
    )?;
    require(
        e["boundaries"] == json!(["open_radiation", "Radiation"])
            && e["excitations"] == json!(["P1:1", "Lumped Port"]),
        "Recorded boundary/mode roster differs",
    )?;
    let unions = arr(&e["copper_unions"])?;
    require(
        unions.len() == plan.copper_components.len(),
        "Recorded union count differs",
    )?;
    let mut bodies: Vec<_> = plan.bodies.iter().filter(|b| !b.copper).cloned().collect();
    for (group, row) in plan.copper_components.iter().zip(unions) {
        let expected = expected_union(&plan, group)?;
        require(
            row["survivor"] == expected.body.name
                && row["members"] == json!(expected.members)
                && row["expected_volume_mm3"] == json!(expected.volume)
                && row["expected_external_area_mm2"] == json!(expected.area)
                && row["shared_internal_faces_removed"] == true,
            "Recorded union membership/expected geometry differs",
        )?;
        require(
            (number(&row["native_volume_mm3"])? - expected.volume).abs()
                <= 1e-8 * expected.volume.max(1.),
            "Recorded native union volume differs",
        )?;
        let face_ids = ids(&row["native_face_ids"])?;
        let areas = arr(&row["native_face_areas_mm2"])?;
        require(
            areas.len() == face_ids.len(),
            "Recorded native face areas missing",
        )?;
        let mut sum = 0.;
        for a in areas {
            let value = number(a)?;
            require(value > 0., "Invalid recorded native face area")?;
            sum += value;
        }
        require(
            number(&row["native_face_area_mm2"])? == sum
                && (sum - expected.area).abs() <= 1e-8 * expected.area.max(1.),
            "Recorded external area differs",
        )?;
        bodies.push(expected.body);
    }
    bodies.push(exterior(&plan));
    let roster = arr(&e["native_solid_roster"])?;
    let names = roster
        .iter()
        .map(text)
        .collect::<Result<BTreeSet<_>, _>>()?;
    require(
        roster.len() == bodies.len()
            && names == bodies.iter().map(|b| b.name.as_str()).collect()
            && e["native_sheet_roster"] == json!(["port_aperture"])
            && e["extra_geometry"] == json!({"Lines":[],"Unclassified":[]}),
        "Recorded geometry roster differs",
    )?;
    let objects = arr(&e["objects"])?;
    require(
        objects.len() == bodies.len(),
        "Recorded solid count differs",
    )?;
    for (b, o) in bodies.iter().zip(objects) {
        require(
            o["name"] == b.name
                && text(&o["material"])?.trim_matches('"') == b.material
                && text(&o["solve_inside"])?.to_ascii_lowercase() == (!b.copper).to_string(),
            "Recorded body identity/material differs",
        )?;
        check_bounds(&o["native_bounds"], b.bounds_mm)?;
    }
    check_bounds(&e["port_native_bounds_mm"], plan.port_bounds_mm)?;
    let assignments = arr(&e["boundary_assignments"])?;
    require(assignments.len() == 2, "Recorded assignment count differs")?;
    for (a, (boundary, object)) in assignments.iter().zip([
        ("P1", "port_aperture"),
        ("open_radiation", "open_radiation_Region"),
    ]) {
        require(
            a["boundary"] == boundary
                && a["object"] == object
                && assignment_matches(
                    &a["native_assignment"],
                    &a["object_id"],
                    &a["object_face_ids"],
                )?,
            "Recorded port/radiation assignment differs",
        )?;
    }
    let saved = String::from_utf8(super::super::retained::read(&p.project_path())?)
        .map_err(|e| e.to_string())?;
    verify_saved_scope(&saved, &p.design_name)?;
    let saved_endpoints = saved_port_endpoints(&saved)?;
    let recorded = arr(&e["ordered_port_endpoints"])?;
    require(recorded.len() == 2, "Recorded endpoint count differs")?;
    let edges = ids(&e["port_sheet_edge_ids"])?;
    for (((id, point), expected), row) in saved_endpoints
        .iter()
        .zip(plan.integration_line_mm)
        .zip(recorded)
    {
        require(
            edges.contains(&(*id as f64))
                && row["edge_id"] == *id
                && row["saved_point_mm"] == json!(point)
                && point.iter().zip(expected).all(|(a, b)| close(*a, b)),
            "Recorded ordered saved endpoint differs",
        )?;
        let actual = vector::<3>(&row["native_midpoint_mm"])?;
        require(
            actual.iter().zip(expected).all(|(a, b)| close(*a, b)),
            "Recorded native endpoint differs",
        )?;
    }
    verify_details(p, &e["detailed_readback"])?;
    Ok(())
}

/// Bind saved flags to this one design/setup/port, not a matching token in an
/// unrelated block. Frozen patch saved text is bounded and must be complete.
pub fn verify_saved_scope(saved: &str, design_name: &str) -> Result<(), String> {
    require(
        !saved.is_empty() && saved.len() <= 64 * 1024 * 1024,
        "Saved patch text bound exceeded",
    )?;
    let model = "AnsoftProject/HFSSModel";
    let setup = format!("{model}/AnalysisSetup/SolveSetups/study_design");
    let sweep = format!("{setup}/Sweeps/DesignSweep");
    let port = format!("{model}/BoundarySetup/Boundaries/P1");
    let mode = format!("{port}/Modes/Mode1");
    let targets = [
        model.to_string(),
        setup.clone(),
        sweep.clone(),
        port.clone(),
        mode.clone(),
    ];
    let mut stack = Vec::<String>::new();
    let mut maps = BTreeMap::<String, BTreeMap<String, String>>::new();
    let mut projects = 0;
    let mut designs = 0;
    let mut blocks = 0;
    for line in saved.lines().map(str::trim) {
        if let Some(name) = line
            .strip_prefix("$begin '")
            .and_then(|s| s.strip_suffix('\''))
        {
            if stack.is_empty() && name == "AnsoftProject" {
                projects += 1;
            }
            if stack == ["AnsoftProject"] && name == "HFSSModel" {
                designs += 1;
            }
            stack.push(name.into());
            blocks += 1;
            require(
                stack.len() <= 64 && blocks <= 100000,
                "Saved patch nesting/count bound exceeded",
            )?;
            let path = stack.join("/");
            if targets.contains(&path) {
                require(
                    maps.insert(path, BTreeMap::new()).is_none(),
                    "Duplicate saved patch scope",
                )?;
            }
        } else if let Some(name) = line
            .strip_prefix("$end '")
            .and_then(|s| s.strip_suffix('\''))
        {
            require(
                stack.last().map(String::as_str) == Some(name),
                "Saved patch nesting differs",
            )?;
            stack.pop();
        } else if let Some((key, value)) = line.split_once('=') {
            if let Some(map) = maps.get_mut(&stack.join("/")) {
                require(
                    map.insert(key.into(), value.into()).is_none(),
                    "Duplicate saved patch property",
                )?;
            }
        }
    }
    require(
        stack.is_empty() && projects == 1 && designs == 1 && maps.len() == targets.len(),
        "One complete saved patch design/setup/port required",
    )?;
    for (path, properties) in [
        (
            model.to_string(),
            vec![
                ("Name", format!("'{design_name}'")),
                (
                    "SolutionType",
                    format!("'{}'", super::super::V242_MODAL_SOLUTION),
                ),
            ],
        ),
        (
            setup,
            vec![
                ("MinimumPasses", "5".into()),
                ("MaximumPasses", "5".into()),
                ("MinimumConvergedPasses", "2".into()),
                ("UseMaxTetIncrease", "false".into()),
            ],
        ),
        (
            sweep,
            vec![
                ("RangeType", "'SinglePoints'".into()),
                ("RangeStart", "'60000000000Hz'".into()),
                ("RangeEnd", "'60000000000Hz'".into()),
                ("Type", "'Discrete'".into()),
                ("SaveFields", "true".into()),
                ("SaveRadFields", "true".into()),
            ],
        ),
        (
            port,
            vec![
                ("DoDeembed", "false".into()),
                ("BoundType", "'Lumped Port'".into()),
            ],
        ),
        (mode, vec![("UseIntLine", "true".into())]),
    ] {
        let values = maps.get(&path).ok_or("Saved patch scope absent")?;
        for (key, expected) in properties {
            let observed = values
                .get(key)
                .ok_or_else(|| format!("Saved patch {path}/{key} absent"))?;
            let matches = match key {
                "RangeStart" | "RangeEnd" => {
                    super::super::quantity::literal_equal(observed, &expected, true)
                }
                "MinimumPasses" | "MaximumPasses" | "MinimumConvergedPasses" => {
                    super::super::quantity::count_equal(
                        &json!(observed),
                        expected
                            .parse()
                            .map_err(|_| "Invalid expected pass count")?,
                    )
                }
                _ => observed == &expected,
            };
            require(matches, &format!("Saved patch {path}/{key} differs"))?;
        }
    }
    Ok(())
}
