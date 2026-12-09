//! Native Rust HFSS worker: owned preparation, retained model inspection and
//! read-only recovery and explicitly gated fresh procedural solves.
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_hfss::{
    Command, NativeStatus, Operation, Reply,
    native::{self, Preparation, Request as NativeRequest, wire as w},
};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
#[cfg(windows)]
#[path = "../native/windows_owner.rs"]
mod windows_owner;

fn stamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}
fn write_new(path: &Path, value: &impl serde::Serialize) -> Result<(), String> {
    let mut f = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut f, value).map_err(|e| e.to_string())?;
    f.write_all(b"\n").map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())
}
fn bounded_read(path: &Path) -> Result<Vec<u8>, String> {
    native::reject_links(path)?;
    let mut data = Vec::new();
    std::fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() > 4 * 1024 * 1024 {
        return Err("Command/payload exceeds 4 MiB".into());
    }
    Ok(data)
}
fn reply(command: &Command, payload: Value) -> Reply {
    Reply {
        schema: metaclaw_hfss::REPLY_SCHEMA.into(),
        request_id: command.request_id.clone(),
        operation: command.operation,
        execution_kind: command.operation.expected_kind(),
        native_status: NativeStatus::NotRun,
        run_id: None,
        solve_id: None,
        original_solve_id: None,
        design_readback_sha256: None,
        production_export_role: None,
        artifacts: vec![],
        payload: Some(json!({"native_worker_result":payload})),
        error: None,
    }
}
fn capabilities() -> Value {
    json!({"backend":"rust-v242-scripting-grpc","python_runtime_required":false,"pyaedt_required":false,
    "packaged_coordinator":{"schema":native::coordinator::REQUEST_SCHEMA,"command":"coordinate REQUEST.json RESULT.json","output_schema":"metaclaw.hfss.coordinator-output/1","durable_native_sessions":true,"explicit_backend":true,"new_analysis":false},
    "vendor_executable":native::AEDT,"operations":{"capabilities":true,"plan":true,"prepare":"unsolved boxes, custom constant material volumes, frozen patch or explicit canonical planar PCB SimIR","inspect":"copied retained project; geometry and optional live physics readback","solve_fresh":false,"extract":"canonical ExtractionOnly; complete-output schema 1, network-only schema 2, or selected Cartesian E/H schema 3"},
    "resource_profiles":{"shared_operation":"read_resource_profile","schema":native::resources::PROFILE_SCHEMA,"manual_tasks":1,"manual_cores":4,"manual_gpus":0,"adaptive_and_discrete":true,"configuration_applied":false,"fresh_analysis_admission":false,"manual_registry_control_implemented":true,"manual_registry_control_native_verified":false,"profile_export_implemented":true,"profile_export_native_verified":false},
    "simir_scene_construction":{"schema":native::scene::SCHEMA,"families":["pcb-network/microstrip_line","pcb-network/edge_coupled_lines","pcb-network/stepped_impedance_line","pcb-network/open_stub_line","antenna-radiation/printed_patch","antenna-radiation/ceramic_resonator","antenna-radiation/finite_ground_monopole","antenna-radiation/free_space_dipole","floquet/ceramic_post","floquet/ceramic_dimer","floquet/printed_split_ring","floquet/printed_cut_wire"],"native_verified_families":["antenna-radiation/printed_patch"],"historical_native_families_missing_solution_type_check":["pcb-network/microstrip_line"],"strict_constructed_solution_type":"HFSS Modal Network","source_differential_tested_families":["pcb-network/microstrip_line","pcb-network/edge_coupled_lines","pcb-network/stepped_impedance_line","pcb-network/open_stub_line","antenna-radiation/printed_patch","antenna-radiation/ceramic_resonator","antenna-radiation/finite_ground_monopole","antenna-radiation/free_space_dipole","floquet/ceramic_post","floquet/ceramic_dimer","floquet/printed_split_ring","floquet/printed_cut_wire"],"boxes":true,"lumped_ports":[1,2,4],"port_planes":["YZ","ZX","XY"],"radiation_padding":"explicit quarter wavelength","far_field_sphere_configuration":"original procedural antenna Theta-Phi Global sphere; printed_patch native save/reopen/readback verified, no field export","setup_mesh_discrete_sweep":true,"output_requests_preserved":true,"native_analysis":false},
    "periodic_cell_readiness":{"source_lowering":true,"complete_native_acceptance":false,"missing_evidence":"independent Floquet renormalization readback; v242 OO property and saved boundary value absent","new_analysis":false},
    "rfic_source_projection":{"schema":native::rfic_sources::SCHEMA,"shared_operation":"plan_rfic_sources","native_calls":0,"geometry_admitted":false,"fresh_solve":false,"profiles":["ordinary_modal","array_unit_basis","floating_contact_current_v1","composite_original_coherent_v1","analytic_modal_sheet_discrimination_v1"]},
    "rfic_finite_volume_construction":{"schema":native::rfic_native::SCHEMA,"shared_operation":"prepare_simir","native_prepare_implemented":true,"native_execution_verified":false,"families":["ordinary_physical60"],"analyze":false,"array_current_construction_admitted":false,"required_readback":["finite materials","Solve Inside","body volume","sheet vertices","ordered port line","sources","boundaries","setup","exact frequency roster","mesh"]},
    "rfic_geometry_projection":{"schema":native::rfic_geometry::SCHEMA,"shared_operation":"plan_simir","families":["rfic60","rfic_array"],"exact_rectilinear_partition":true,"rigid_port_frames":true,"current_sheet_spec":true,"native_prepare_admitted":false,"native_calls":0,"fresh_solve":false},
    "analysis_control":{"implemented":"explicit owned admission, nonblocking dispatch, status, clean stop and bounded fence","native_tested":false,"worker_solve_fresh_enabled":false,"stopped_status_qualifies_outputs":false,"explicit_fresh_transaction_implemented":true,"additional_flag_required":"--permit-native-analyze","current_campaign_analyze_authorized":false},
    "fresh_procedural_transaction":{"schema":native::fresh::SCHEMA,"role":native::fresh::ROLE,"implemented":true,"native_verified":false,"default_enabled":false,"scope":"all_declared_procedural_outputs","output_kinds":["s_parameters","near_field","far_field"],"separate_analyze_authorization_required":true,"fresh_model_per_request":true,"mesh_reuse":false,"independent_power_outputs":false,"scientific_qualification":false,"recovery_never_solves":true},
    "canonical_filter_hollow":{"families":["planar_filter","hollow_cube_unit_cell"],"construction_implemented":true,"native_verified":false,"maximum_objects":96,"conductor_model":"original ideal PEC sheets; not finite-copper patch qualification","original_resource_policy_preserved":true,"fresh_analysis_admitted":false,"fresh_source_implemented":true,"fresh_required_policy":"original shared mutex, empty prelaunch vendor inventory, durable suspended-child arm, 1 task/4 cores/0 GPUs, explicit restore and profile","extraction_schema":native::extract::CANONICAL_SCHEMA,"output_scope":"all_declared_canonical_network_outputs","output_names":["study_design_full_network_0.s2p","Design_S11.csv"],"hollow_network_modes":["P1:1","P1:2"],"native_default_sources":"observed exact original readback required","recovery_never_reexports":true},
    "general_saved_network":{"schema":native::network_export::SCHEMA,"route":"inspect.network_outputs","port_counts":(1..=native::touchstone::MAX_PORTS).collect::<Vec<_>>(),"explicit_port_count_required":true,"multimode_supported":false,"modes_per_port":1,"format":"MA","digits":15,"renormalized":false,"native_verified":false,"source_readback_and_recovery_checks":true,"complete_physical_outputs":false},
    "canonical_extract":{"schema":native::extract::SCHEMA,"production_role":native::extract::ROLE,"production_schema":"metaclaw.hfss.rust-saved-output/1","network_schema":native::extract::NETWORK_SCHEMA,"network_production_role":native::extract::NETWORK_ROLE,"network_complete_physical_outputs":false,"legacy_antenna_yaml_schema":false,"explicit_original_solve_id":true,"recovery_never_reexports":true},
    "simir_network_caller":{"operations":["plan_simir_network","extract_simir_network"],"required_output_scope":"network_only","original_scene_readback":true,"other_declared_outputs_satisfied":false,"source_differential_family_count":8,"family_native_export_verified":false,"multimode_admitted":false},
    "finite_material_powers":{"extraction_schema":native::extract::POWER_SCHEMA,"production_role":native::extract::POWER_ROLE,"output_scope":"network_and_finite_material_power","source_authority":"retained_native_project","native_verified":false,"simir_lowering":false,"exterior_only":true,"complex_fields":false,"recovery_never_reexports":true},
    "simir_far_field":{"operations":["plan_simir_far_field","extract_simir_far_field"],"extraction_schema":native::extract::FAR_FIELD_SCHEMA,"production_role":native::extract::FAR_FIELD_ROLE,"required_output_scope":"far_field_directivity_only","original_scene_readback":true,"native_verified":false,"network_outputs":false,"power_outputs":false,"recovery_never_reexports":true},
    "simir_cartesian_fields":{"operations":["plan_simir_grid","extract_simir_grid"],"extraction_schema":native::extract::GRID_SCHEMA,"production_role":native::extract::GRID_ROLE,"required_output_scope":"complex_eh_grid_only","original_scene_readback":true,"channels":native::grid_fields::CHANNELS,"point_order":"z_fastest_then_y_then_x","coordinate_unit":"meter","network_outputs":false,"power_outputs":false,"native_verified":false,"recovery_never_reexports":true},
    "transport":"AEDT v242 installed scripting gRPC API","canonical_protocol":metaclaw_hfss::COMMAND_SCHEMA,
    "retained_output_inspection":{"native_saved_s11":true,"native_z_export":true,"preserves_s_derived_impedance":true,"output_scopes":["complete","network_only"],"default_output_scope":"complete","field_samples":5038,"frequency_hz":60000000000_f64,"power_channels":["surface_copper","volume_dielectric","closed_box_radiation"],"fresh_solve":false,"production_export_selection":"explicit retained study_design : DesignSweep only"},
    "saved_patch_readback":{"route":"inspect.expected_scene","canonical_kind":"antenna_scene","shared_constructor_checks":true,"scope":"frozen_six_designs_read_only","native_verified":false,"exports":false,"analyze":false},
    "patch_construction":{"shared_operations":["plan_simir","prepare_simir"],"schema":native::patch::SCHEMA,"custom_materials":true,"connected_copper_union":true,"lumped_port":true,"one_watt_zero_phase_source":true,"radiation":true,"mesh_setup_sweep":true,"saved_reopen":true,"native_analysis":false},
    "limitations":["Arbitrary SimIR beyond the frozen patch and explicit planar PCB subset is not implemented.","Fresh procedural solving needs a separate explicit flag; current campaign has no Analyze authorization or native fresh acceptance. HTTP PlanFresh is available; SolveFresh is separately policy/request-gated and disabled by default.","Saved extraction uses a copied solved project and never qualifies the original solution.","Legacy Python/PyAEDT client remains available and unchanged."]})
}

#[cfg(windows)]
fn license() -> Result<Value, String> {
    use std::os::windows::process::CommandExt;
    use std::process::{Command as Process, Stdio};
    fn invoke(args: &[&str]) -> Result<(bool, String), String> {
        let mut child = Process::new(native::LICENSE_CLIENT)
            .args(args)
            .creation_flags(0x08000000)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        let mut stdout = child.stdout.take().ok_or("License output pipe missing")?;
        let mut stderr = child.stderr.take().ok_or("License error pipe missing")?;
        let a = std::thread::spawn(move || {
            let mut v = Vec::new();
            stdout.by_ref().take(65537).read_to_end(&mut v).map(|_| v)
        });
        let b = std::thread::spawn(move || {
            let mut v = Vec::new();
            stderr.by_ref().take(65537).read_to_end(&mut v).map(|_| v)
        });
        let began = Instant::now();
        let status = loop {
            if let Some(s) = child.try_wait().map_err(|e| e.to_string())? {
                break s;
            }
            if began.elapsed() > Duration::from_secs(45) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("License utility timed out; no desktop launch".into());
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        let out = a
            .join()
            .map_err(|_| "License reader failed")?
            .map_err(|e| e.to_string())?;
        let err = b
            .join()
            .map_err(|_| "License reader failed")?
            .map_err(|e| e.to_string())?;
        if out.len() > 65536 || err.len() > 65536 {
            return Err("Oversized license response".into());
        }
        Ok((
            status.success(),
            format!(
                "{}\n{}",
                String::from_utf8_lossy(&out),
                String::from_utf8_lossy(&err)
            ),
        ))
    }
    let began = Instant::now();
    let start = stamp_ms();
    let (ok, version) = invoke(&["-version", "short"])?;
    if !ok || !version.contains("2024.2.0") || !version.contains("2024 R2") {
        return Err("Exact v242 license utility version not admitted".into());
    }
    let server = std::env::var("ANSYSLMD_LICENSE_FILE")
        .map_err(|_| "Existing ANSYSLMD_LICENSE_FILE not configured")?;
    let mut rows = vec![];
    for feature in ["electronics_desktop", "elec_solve_hfss"] {
        if native::scripting::cancellation_requested()? {
            return Err("Cancelled between owned license checks; desktop not launched".into());
        }
        let (ok, text) = invoke(&[
            "-prefsvr",
            &server,
            "-preffeat",
            feature,
            "-checkloop",
            "1",
            "-checkout",
            feature,
            "-wait",
            "1",
        ])?;
        let out = text
            .lines()
            .any(|l| l.trim_start().starts_with(&format!("{feature} OUT")));
        let bound = text
            .lines()
            .any(|l| l.trim() == format!("feature={feature}"));
        let denied = ["denied", "checkout failed", "cannot connect", "error:"]
            .iter()
            .any(|v| text.to_ascii_lowercase().contains(v));
        rows.push(json!({"feature":feature,"utility_exit_zero":ok,"positive_out":out,"exact_feature_record":bound,"denial_detected":denied}));
        if !ok || !out || !bound || denied {
            return Err(format!(
                "Positive v242 checkout failed for {feature}; raw license text is not retained"
            ));
        }
    }
    Ok(
        json!({"schema":"metaclaw.hfss.rust-positive-license/1","started_unix_ms":start,"completed_unix_ms":stamp_ms(),
        "seconds":began.elapsed().as_secs_f64(),"client":native::LICENSE_CLIENT,"version":"2024.2.0","features":rows,
        "success":true,"license_server_retained":false,"agent_hash_gate":false}),
    )
}

async fn model(
    client: &mut native::scripting::Client,
    prep: &Preparation,
    materials: &[native::materials::Material],
) -> Result<Value, String> {
    use w::{Empty, Method as M, Returned, Text};
    let desktop = w::desktop();
    let version: Text = client.call(&desktop, M::GetVersion, Empty {}).await?;
    if !version.value.starts_with("2024.2") {
        return Err("Native AEDT version differs from 2024.2".into());
    }
    let created: Returned = client
        .call(&desktop, M::NewProject, w::text(&prep.project_name))
        .await?;
    let project = created.service("aedt.project.ProjectIDL")?;
    let material_definitions = if materials.is_empty() {
        Value::Null
    } else {
        native::materials::define(client, &project, materials).await?
    };
    let project_name: Text = client.call(&project, M::ProjectName, Empty {}).await?;
    if project_name.value != prep.project_name {
        return Err("Native project name differs".into());
    }
    let design: Returned = client
        .call(
            &project,
            M::InsertDesign,
            w::InsertDesign {
                design_type: "HFSS".into(),
                name: prep.design_name.clone(),
                solution_type: native::V242_MODAL_SOLUTION.into(),
                instance: String::new(),
            },
        )
        .await?;
    let design = design.service("aedt.hfss.design.HfssDesignIDL")?;
    let solution_type = native::read_constructed_modal(client, &design).await?;
    let editor: Returned = client
        .call(&design, M::SetActiveEditor, w::text("3D Modeler"))
        .await?;
    let editor = editor.service("aedt.geometry3d.Geometry3DIDL")?;
    let _: Empty = client
        .call(
            &editor,
            M::SetModelUnits,
            w::Parameters {
                parameters: Some(w::value(json!([
                    "NAME:Units Parameter",
                    "Units:=",
                    "meter",
                    "Rescale:=",
                    false
                ]))?),
            },
        )
        .await?;
    let units: Text = client.call(&editor, M::GetModelUnits, Empty {}).await?;
    if units.value != "meter" {
        return Err(format!("Native model units differ: {}", units.value));
    }
    let mut readback = vec![];
    for object in &prep.objects {
        let o = object.origin_m;
        let s = object.size_m;
        let unit = |x: f64| format!("{x:.17e}meter");
        let created: Text = client
            .call(
                &editor,
                M::CreateBox,
                w::CreateBox {
                    parameters: Some(w::value(json!([
                        "NAME:BoxParameters",
                        "XPosition:=",
                        unit(o[0]),
                        "YPosition:=",
                        unit(o[1]),
                        "ZPosition:=",
                        unit(o[2]),
                        "XSize:=",
                        unit(s[0]),
                        "YSize:=",
                        unit(s[1]),
                        "ZSize:=",
                        unit(s[2])
                    ]))?),
                    attributes: Some(w::value(json!([
                        "NAME:Attributes",
                        "Name:=",
                        object.name,
                        "Flags:=",
                        "",
                        "MaterialValue:=",
                        format!("\"{}\"", object.material),
                        "SolveInside:=",
                        object.solve_inside
                    ]))?),
                },
            )
            .await?;
        if created.value != object.name {
            return Err("Native box name differs".into());
        }
        let bounds: Returned = client
            .call(&editor, M::GetObjectBoundingBox, w::text(&object.name))
            .await?;
        let bounds = bounds.array()?;
        let list = bounds.as_array().ok_or("Bounding-box array missing")?;
        if list.len() != 6 {
            return Err("Bounding-box coordinate count differs".into());
        }
        let expected = [o[0], o[1], o[2], o[0] + s[0], o[1] + s[1], o[2] + s[2]];
        let mut actual = vec![];
        for (i, v) in list.iter().enumerate() {
            let n = if let Some(n) = v.as_f64() {
                n
            } else {
                v.as_str()
                    .ok_or("Non-numeric native bound")?
                    .parse::<f64>()
                    .map_err(|_| "Native bound is not an SI scalar")?
            };
            if !n.is_finite() || (n - expected[i]).abs() > 1e-12 {
                return Err("Native geometry bounds differ from exact SI request".into());
            }
            actual.push(n);
        }
        let material: Text = client
            .call(
                &editor,
                M::GetPropertyValue,
                w::Property {
                    tab: "Geometry3DAttributeTab".into(),
                    server: object.name.clone(),
                    property: "Material".into(),
                },
            )
            .await?;
        let inside: Text = client
            .call(
                &editor,
                M::GetPropertyValue,
                w::Property {
                    tab: "Geometry3DAttributeTab".into(),
                    server: object.name.clone(),
                    property: "Solve Inside".into(),
                },
            )
            .await?;
        if material.value.trim_matches('"') != object.material
            || inside.value.to_ascii_lowercase() != object.solve_inside.to_string()
        {
            return Err("Native material or solve-inside readback differs".into());
        }
        readback.push(json!({"name":object.name,"bounds_m":actual,"material":material.value,"solve_inside":inside.value}));
    }
    let objects: Returned = client
        .call(&editor, M::GetObjectsInGroup, w::text("Solids"))
        .await?;
    let objects = objects.array()?;
    let mut actual: Vec<_> = objects
        .as_array()
        .ok_or("Solid roster missing")?
        .iter()
        .map(|v| v.as_str().ok_or("Non-string object"))
        .collect::<Result<_, _>>()?;
    let mut expected: Vec<_> = prep.objects.iter().map(|o| o.name.as_str()).collect();
    actual.sort();
    expected.sort();
    if actual != expected {
        return Err("Native solid roster differs".into());
    }
    let project_path = prep.project_path();
    let _: Empty = client
        .call(
            &project,
            M::SaveAs,
            w::SaveAs {
                path: project_path.to_str().ok_or("Invalid project path")?.into(),
                overwrite: 0,
                external_action: String::new(),
                overrides: Some(w::value(json!([]))?),
            },
        )
        .await?;
    let bytes = std::fs::metadata(&project_path)
        .map_err(|e| e.to_string())?
        .len();
    if bytes == 0 {
        return Err("Saved native project is empty".into());
    }
    Ok(
        json!({"aedt_version":version.value,"project":project_path,"project_bytes":bytes,"design":prep.design_name,
        "units":units.value,"solution_type":solution_type,"objects":readback,"material_definitions":material_definitions,"analyze_calls":0,"mesh_generated":false,
        "physical_model_qualified":false,"scope":"Unsolved native box preparation and geometry readback only"}),
    )
}

#[cfg(windows)]
async fn prepare(
    command: &Command,
    prep: &NativeRequest,
    authorize_analyze: bool,
) -> Result<Value, String> {
    prep.validate()?;
    // Create-only root is also the durable uncertain-operation guard. Never
    // automatically reuse it after failure, interrupted response or cleanup.
    std::fs::create_dir(prep.root())
        .map_err(|e| format!("New exclusive run root required: {e}"))?;
    write_new(
        &prep.root().join("intent.json"),
        &json!({"command":command,"preparation":prep,"started_unix_ms":stamp_ms(),"automatic_retry":false}),
    )?;
    let mut resources = match prep {
        NativeRequest::Fresh(p) if p.canonical_resources.is_some() => {
            Some(native::fresh_resources::Context::begin(p)?)
        }
        _ => None,
    };
    let result = prepare_inner(command, prep, authorize_analyze, resources.as_ref()).await;
    let resource_cleanup = resources.take().map(|r| r.close());
    if let Some(ref cleanup) = resource_cleanup {
        write_new(
            &prep.root().join("host-resource-cleanup.json"),
            &json!({"result":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}),
        )?;
    }
    let mut evidence = result?;
    if let Some(cleanup) = resource_cleanup {
        match cleanup {
            Ok(value) => {
                if value["accepted_host_state"] != true {
                    evidence["success"] = json!(false);
                }
                evidence["host_resources"] = value;
            }
            Err(e) => {
                evidence["success"] = json!(false);
                evidence["host_resource_error"] = json!(e);
            }
        }
    }
    write_new(&prep.root().join("native-result.json"), &evidence)?;
    if evidence["success"] != true {
        return Err(format!(
            "Native preparation/cleanup failed; retained {}",
            prep.root().join("native-result.json").display()
        ));
    }
    Ok(evidence)
}
#[cfg(windows)]
async fn prepare_inner(
    command: &Command,
    prep: &NativeRequest,
    authorize_analyze: bool,
    resources: Option<&native::fresh_resources::Context>,
) -> Result<Value, String> {
    use windows_owner::{Owner, protected_identity_if_present};
    let protected = protected_identity_if_present(80000)?;
    write_new(&prep.root().join("protected-before.json"), &protected)?;
    let free = windows_owner::available_disk_bytes(prep.root())?;
    write_new(
        &prep.root().join("resource-admission.json"),
        &json!({"actual_output_directory":prep.root(),"available_bytes":free,"required_bytes":64u64*1024*1024*1024,"native_analyze_allowed":authorize_analyze && command.operation==Operation::SolveFresh}),
    )?;
    if free < 64 * 1024 * 1024 * 1024 {
        return Err("Native output volume has less than 64 GiB available".into());
    }
    if native::scripting::cancellation_requested()? {
        return Err("Cancelled before native license checkout or desktop launch".into());
    }
    let gate = match license() {
        Ok(value) => value,
        Err(e) => {
            write_new(
                &prep.root().join("license-failure.json"),
                &json!({"success":false,"error":e,"desktop_launched":false}),
            )?;
            return Err(e);
        }
    };
    write_new(&prep.root().join("license.json"), &gate)?;
    if native::scripting::cancellation_requested()? {
        return Err("Cancelled after license checkout and before desktop launch".into());
    }
    let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .map_err(|e| e.to_string())?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    drop(listener);
    let mut resource_admission = None;
    let owner = if let Some(resources) = resources {
        let prelaunch = resources.prelaunch()?;
        Owner::spawn_with_admission(Path::new(native::AEDT), port, prep.root(), |identity| {
            let process = prep.root().join("suspended-owner.json");
            write_new(
                &process,
                &json!({"identity":identity,"port":port,"created_suspended":true,"job_assigned_before_resume":true,"resumed":false}),
            )?;
            let child = prelaunch.confirm_child(
                identity.pid,
                identity.creation_filetime_ticks,
                Path::new(&identity.executable),
            )?;
            resource_admission = Some(resources.arm(
                child,
                &process,
                &prep.root().join("license.json"),
                json!({"command":command,"native_executable":native::AEDT,"port":port}),
            )?);
            Ok(())
        })?
    } else {
        Owner::spawn(Path::new(native::AEDT), port, prep.root())?
    };
    let owner_record = json!({"identity":owner.identity,"port":port,"created_suspended":true,"job_assigned_before_resume":true,"python_calls":0,"pyaedt_calls":0});
    // Keep cleanup reachable even if retaining ownership evidence fails.
    let mut client = None;
    let mut bound = false;
    let mut quit = false;
    let operation = async {
        write_new(&prep.root().join("owner.json"), &owner_record)?;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(90) {
            if native::scripting::cancellation_requested()? {
                return Err("Cancelled while waiting for the owned AEDT endpoint".into());
            }
            if owner.active()? == 0 {
                return Err("Owned AEDT exited before gRPC readiness".into());
            }
            if !owner.owns_listener(port)? {
                tokio::time::sleep(Duration::from_millis(250)).await;
                continue;
            }
            match native::scripting::Client::connect_owned_loopback(port).await {
                Ok(c) => {
                    client = Some(c);
                    break;
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(250)).await,
            }
        }
        let c = client
            .as_mut()
            .ok_or("Owned gRPC endpoint did not become ready")?;
        if !owner.owns_listener(port)? {
            return Err("Endpoint listener ownership changed".into());
        }
        c.bind_desktop().await?;
        let pid: w::Integer = c
            .call(&w::desktop(), w::Method::GetProcessId, w::Empty {})
            .await?;
        if pid.value as u32 != owner.identity.pid || !owner.still_same_owner()? {
            return Err("gRPC endpoint does not match the newly owned process".into());
        }
        bound = true;
        let value = match prep {
            NativeRequest::Fresh(p) => {
                p.check_command(command).map_err(|e| e.message)?;
                let plan = p.plan()?;
                let admission = native::analysis::Admission::from_owned_command(
                    command,
                    &plan.setup,
                    owner.identity.pid,
                    authorize_analyze,
                    p.analysis_timeout_s,
                    p.cancellation_fence_s,
                )?;
                let mut built = native::scene::construct(c, &p.scene).await?;
                let details =
                    detailed_readback(c, &built.project, &built.design, &built.objects).await?;
                write_new(&p.root().join("scene-native-details.json"), &details)?;
                built.evidence["verification"] = native::scene::verify_details(&p.scene, &details)?;
                built.evidence["detailed_readback"] = details;
                built.evidence["objects"] = json!(built.objects);
                // Retain pre-solve readback even if analysis/output extraction fails.
                write_new(&p.root().join("fresh-construction.json"), &built.evidence)?;
                let outcome=if let Some(resource)=resource_admission.take(){
                    let design=built.design.clone();
                    let controlled=native::resource_control::run(c,resource,move |client| Box::pin(async move{
                        native::analysis::run(client,&design,admission).await.map(|v|json!(v))
                    })).await?;
                    if !controlled.accepted(){return Err(format!("Manual resource control failed: {controlled:?}"));}
                    let outcome=serde_json::from_value::<native::analysis::Outcome>(controlled.body.clone().ok_or("Controlled analysis outcome missing")?).map_err(|e|e.to_string())?;
                    built.evidence["manual_resource_control"]=json!(controlled);
                    outcome
                }else{native::analysis::run(c,&built.design,admission).await?};
                write_new(&p.root().join("analysis-outcome.json"), &outcome)?;
                c.call::<_, w::Empty>(&built.project,w::Method::Save,w::Empty{}).await?;
                std::fs::OpenOptions::new().read(true).write(true).open(p.scene.project_path()).map_err(|e|e.to_string())?.sync_all().map_err(|e|e.to_string())?;
                built.evidence["solved_project_saved"]=json!(true);
                built.evidence["saved_project"]=native::fresh::capture_project(p)?;
                built.evidence["project_bytes"]=json!(std::fs::metadata(p.scene.project_path()).map_err(|e|e.to_string())?.len());
                // Preserve solved bytes before profile/output validation can fail.
                if p.canonical_resources.is_some(){
                    built.evidence["resource_profile"]=native::resources::export(c,&built.design,&p.profile_request()?).await?;
                }
                built.evidence["fresh_outputs"] =
                    native::fresh::execute_outputs(c, &built.design, p, &outcome).await?;
                built.evidence["scope"]=json!("Fresh owned procedural solve and all declared outputs; scientific qualification separate");
                built.evidence
            }
            NativeRequest::RficProjection(_) => {
                return Err("RFIC projection cannot launch native construction".into());
            }
            NativeRequest::Rfic(p) => {
                let mut built = native::rfic_native::construct(c, p).await?;
                let details =
                    detailed_readback(c, &built.project, &built.design, &built.objects).await?;
                metaclaw_runtime::atomic_json_new(
                    &p.run_root.join("rfic-native-details.json"),
                    &details,
                )
                .map_err(|e| e.to_string())?;
                built.evidence["verification"] = native::rfic_native::verify_details(p, &details)?;
                built.evidence["detailed_readback"] = details;
                built.evidence
            }
            NativeRequest::Build(p) => model(c, p, &[]).await?,
            NativeRequest::GenericModel(p) => native::generic_scene::construct(c,p,owner.identity.pid).await?.evidence,
            NativeRequest::Materials(p) => model(c, &p.model(), &p.materials).await?,
            NativeRequest::Scene(p) => {
                let mut built = native::scene::construct(c, p).await?;
                let details =
                    detailed_readback(c, &built.project, &built.design, &built.objects).await?;
                // Preserve independently read vendor properties even when the
                // subsequent semantic verifier refuses an unfamiliar value.
                // This enables no-launch parser repair without another model.
                metaclaw_runtime::atomic_json_new(
                    &p.run_root.join("scene-native-details.json"),
                    &details,
                )
                .map_err(|e| e.to_string())?;
                built.evidence["verification"] = native::scene::verify_details(p, &details)?;
                built.evidence["detailed_readback"] = details;
                built.evidence["objects"] = json!(built.objects);
                built.evidence
            }
            NativeRequest::Inspect(p) => inspect_model(c, p).await?,
            NativeRequest::Extract(p) => inspect_model(c, &p.inspection).await?,
            NativeRequest::Patch(p) => {
                let mut built = native::patch::construct(c, p).await?;
                let details =
                    detailed_readback(c, &built.project, &built.design, &built.objects).await?;
                built.evidence["verification"] = native::patch::verify_details(p, &details)?;
                built.evidence["detailed_readback"] = details;
                built.evidence["objects"] = json!(built.objects);
                built.evidence
            }
        };
        write_new(&prep.root().join("native-readback.json"), &value)?;
        Ok::<Value, String>(value)
    }
    .await;
    let mut close_errors = vec![];
    if bound {
        if let Some(c) = client.as_mut() {
            match c
                .call::<_, w::Empty>(&w::desktop(), w::Method::QuitApplication, w::Empty {})
                .await
            {
                Ok(_) => quit = true,
                Err(e) => close_errors.push(e),
            }
        }
    }
    let closed = owner.close_wait(Duration::from_secs(30));
    if let Some(c) = client.as_ref() {
        write_new(&prep.root().join("native-rpc-record.json"), &c.calls)?;
    }
    let after = protected_identity_if_present(80000);
    let preserved = after.as_ref().is_ok_and(|v| v == &protected);
    let cleanup = json!({"vendor_quit_acknowledged":quit,"owned_process_tree":closed.as_ref().ok(),"job_query_error":closed.as_ref().err(),
        "errors":close_errors,"protected_foreign_preserved":preserved,"protected_after":after.as_ref().ok(),
        "cleanup_verified":quit&&closed.as_ref().is_ok_and(|v|v.child_exited&&v.active_job_processes==0&&!v.forced_owned_job_termination)&&preserved});
    write_new(&prep.root().join("cleanup.json"), &cleanup)?;
    let success = operation.is_ok() && cleanup["cleanup_verified"] == true;
    let analyze_calls = client
        .as_ref()
        .map(|c| c.calls.iter().filter(|v| v["method"] == "Analyze").count())
        .unwrap_or(0);
    let evidence = json!({"schema":"metaclaw.hfss.rust-native-preparation-result/1","success":success,"command":command,
        "cancellation_observed":native::scripting::cancellation_requested().unwrap_or(false),
        "worker_identity":{"executable":std::env::current_exe().ok(),"package_version":env!("CARGO_PKG_VERSION"),"process_id":std::process::id(),"implementation":"Rust owned v242 scripting gRPC"},
        "vendor_preparation_executed":bound,"native_analysis_performed":analyze_calls>0,"analyze_calls":analyze_calls,"python_calls":0,"pyaedt_calls":0,
        "readback":operation.as_ref().ok(),"operation_error":operation.as_ref().err(),"ownership":owner_record,"cleanup":cleanup,"completed_unix_ms":stamp_ms()});
    Ok(evidence)
}

async fn extract_inspected_network(
    client: &mut native::scripting::Client,
    design: &w::Service,
    input: &native::retained::Inspection,
) -> Result<Option<(Value, Value)>, String> {
    let Some(output) = &input.network_outputs else {
        return Ok(None);
    };
    let setup: w::Returned = client
        .call(design, w::Method::GetModule, w::text("AnalysisSetup"))
        .await?;
    let setup = setup.service("aedt.module.Native")?;
    let setups: w::Returned = client
        .call(&setup, w::Method::GetSetups, w::Empty {})
        .await?;
    let setups = setups.array()?;
    if !setups
        .as_array()
        .is_some_and(|s| s.contains(&json!(output.setup_name)))
    {
        return Err("Saved network requested setup absent from native registry".into());
    }
    let network = native::network_export::extract(client, design, &input.run_root, output).await?;
    if let Some(preparation) = input.rfic_preparation() {
        preparation.verify_network_output(output, &network)?;
    }
    Ok(Some((setups, network)))
}

fn add_network_readback(
    readback: &mut Value,
    input: &native::retained::Inspection,
    saved_copy: &Option<Value>,
    network: Option<(Value, Value)>,
) {
    if let Some((setups, network)) = network {
        readback["scope"] =
            json!("Canonical saved-network extraction on owned copy; no fresh solve");
        readback["design"] = json!(input.design_name);
        readback["setups"] = setups;
        readback["saved_solution_fields_extracted"] = json!(false);
        readback["saved_outputs"] = Value::Null;
        readback["saved_solution_copy"] = json!(saved_copy);
        readback["network_outputs"] = network;
    }
}

async fn inspect_model(
    client: &mut native::scripting::Client,
    input: &native::retained::Inspection,
) -> Result<Value, String> {
    use w::{Empty, Method as M, Returned, Text};
    let bytes = input.stage()?;
    let saved_copy = if input.saved_outputs.is_some()
        || input.network_outputs.is_some()
        || input.grid_outputs.is_some()
        || input.far_field_outputs.is_some()
        || input.power_outputs.is_some()
        || input.canonical_outputs.is_some()
    {
        Some(native::saved_outputs::stage(
            &input.source_project,
            &input.copy_path(),
            &input.run_root,
        )?)
    } else {
        None
    };
    let version: Text = client.call(&w::desktop(), M::GetVersion, Empty {}).await?;
    if version.value != "2024.2.0" {
        return Err("Retained inspection requires native v242".into());
    }
    if let Some(preparation) = input.patch_preparation() {
        let mut built = native::patch::readback::open_saved(client, &preparation).await?;
        let details =
            detailed_readback(client, &built.project, &built.design, &built.objects).await?;
        metaclaw_runtime::atomic_json_new(
            &input.run_root.join("patch-native-details.json"),
            &details,
        )
        .map_err(|e| e.to_string())?;
        built.evidence["verification"] = native::patch::verify_details(&preparation, &details)?;
        built.evidence["detailed_readback"] = details;
        built.evidence["objects"] = json!(built.objects);
        let solutions: Returned = client
            .call(&built.design, M::GetModule, w::text("Solutions"))
            .await?;
        let solutions = solutions.service("aedt.module.Native")?;
        built.evidence["source_after"] = native::saved_outputs::source(client, &solutions).await?;
        native::patch::readback::verify_recorded(&preparation, &built.evidence)?;
        if !input.source_unchanged(&bytes)? {
            return Err("Original patch source changed during copy-only inspection".into());
        }
        return Ok(
            json!({"scope":"Read-only frozen finite-copper patch verification on owned copy","aedt_version":version.value,"source_project":input.source_project,"source_bytes":bytes.len(),"source_byte_identical_after_readback":true,"copy_project":input.copy_path(),"scene_readback":built.evidence,"analyze_calls":0,"construction_calls":0,"physical_model_qualified":false}),
        );
    }
    if let Some(preparation) = input.rfic_preparation() {
        let mut built = native::rfic_native::open_saved(client, &preparation).await?;
        let details =
            detailed_readback(client, &built.project, &built.design, &built.objects).await?;
        metaclaw_runtime::atomic_json_new(
            &input.run_root.join("rfic-native-details.json"),
            &details,
        )
        .map_err(|e| e.to_string())?;
        built.evidence["verification"] =
            native::rfic_native::verify_details(&preparation, &details)?;
        built.evidence["detailed_readback"] = details;
        built.evidence["objects"] = json!(built.objects);
        let network_outputs = extract_inspected_network(client, &built.design, input).await?;
        if !input.source_unchanged(&bytes)? {
            return Err("Original RFIC source changed during read-only copy inspection".into());
        }
        let mut readback = json!({"scope":"Read-only canonical RFIC saved-model verification on owned copy","aedt_version":version.value,"source_project":input.source_project,"source_bytes":bytes.len(),"source_byte_identical_after_readback":true,"copy_project":input.copy_path(),"scene_readback":built.evidence,"analyze_calls":0,"construction_calls":0,"physical_model_qualified":false});
        // Keep old no-export receipt shape unchanged. The explicitly selected
        // network profile has its own declared subset of physical outputs.
        add_network_readback(&mut readback, input, &saved_copy, network_outputs);
        return Ok(readback);
    }
    if let Some(preparation) = input.scene_preparation() {
        let mut built = native::scene::open_saved(client, &preparation).await?;
        let details =
            detailed_readback(client, &built.project, &built.design, &built.objects).await?;
        metaclaw_runtime::atomic_json_new(
            &input.run_root.join("scene-native-details.json"),
            &details,
        )
        .map_err(|e| e.to_string())?;
        built.evidence["verification"] = native::scene::verify_details(&preparation, &details)?;
        built.evidence["detailed_readback"] = details;
        built.evidence["objects"] = json!(built.objects);
        let network_outputs = extract_inspected_network(client, &built.design, input).await?;
        let grid_outputs = match &input.grid_outputs {
            Some(output) => Some(
                native::grid_fields::extract(client, &built.design, &input.run_root, output)
                    .await?,
            ),
            None => None,
        };
        let far_field_outputs = match &input.far_field_outputs {
            Some(output) => Some(
                native::far_field::extract(client, &built.design, &input.run_root, output).await?,
            ),
            None => None,
        };
        let canonical_outputs = match &input.canonical_outputs {
            Some(output) => Some(
                native::canonical_outputs::extract(client, &built.design, &input.run_root, output)
                    .await?,
            ),
            None => None,
        };
        if !input.source_unchanged(&bytes)? {
            return Err("Original canonical project bytes changed during inspection".into());
        }
        let mut readback = json!({"scope":"Read-only canonical scene verification on an owned saved project copy",
            "aedt_version":version.value,"source_project":input.source_project,"source_bytes":bytes.len(),
            "source_byte_identical_after_readback":true,"copy_project":input.copy_path(),
            "scene_readback":built.evidence,"analyze_calls":0,"construction_calls":0,
            "physical_model_qualified":false});
        add_network_readback(&mut readback, input, &saved_copy, network_outputs);
        if let Some(outputs) = canonical_outputs {
            readback["scope"] = json!(
                "Complete original canonical network and named S11 on owned saved copy; no fresh solve"
            );
            readback["design"] = json!(input.design_name);
            readback["saved_solution_copy"] = json!(saved_copy);
            readback["canonical_outputs"] = outputs;
        }
        if let Some(grid) = grid_outputs {
            readback["scope"] =
                json!("Original canonical Cartesian E/H extraction on owned copy; no fresh solve");
            readback["design"] = json!(input.design_name);
            readback["saved_solution_fields_extracted"] = json!(true);
            readback["saved_outputs"] = Value::Null;
            readback["network_outputs"] = Value::Null;
            readback["saved_solution_copy"] = json!(saved_copy);
            readback["grid_outputs"] = grid;
        }
        if let Some(pattern) = far_field_outputs {
            readback["scope"] =
                json!("Original canonical directivity extraction on owned copy; no fresh solve");
            readback["design"] = json!(input.design_name);
            readback["saved_far_field_extracted"] = json!(true);
            readback["saved_solution_fields_extracted"] = json!(false);
            readback["saved_outputs"] = Value::Null;
            readback["network_outputs"] = Value::Null;
            readback["grid_outputs"] = Value::Null;
            readback["saved_solution_copy"] = json!(saved_copy);
            readback["far_field_outputs"] = pattern;
        }
        return Ok(readback);
    }
    let project: Returned = client
        .call(
            &w::desktop(),
            M::OpenProject,
            w::text(input.copy_path().to_str().ok_or("Invalid copy path")?),
        )
        .await?;
    let project = project.service("aedt.project.ProjectIDL")?;
    let design: Returned = client
        .call(&project, M::SetActiveDesign, w::text(&input.design_name))
        .await?;
    let design = design.service("aedt.hfss.design.HfssDesignIDL")?;
    let solution: Text = client.call(&design, M::GetSolutionType, Empty {}).await?;
    if !native::retained::modal_solution_matches(&input.expected_solution_type, &solution.value) {
        return Err(format!(
            "Retained solution type differs: {}",
            solution.value
        ));
    }
    let editor: Returned = client
        .call(&design, M::SetActiveEditor, w::text("3D Modeler"))
        .await?;
    let editor = editor.service("aedt.geometry3d.Geometry3DIDL")?;
    let units: Text = client.call(&editor, M::GetModelUnits, Empty {}).await?;
    if units.value != input.expected_units {
        return Err("Retained model units differ".into());
    }
    let mut objects = vec![];
    let groups: &[&str] = if input.power_outputs.is_some() {
        &["Solids", "Sheets", "Lines", "Unclassified"]
    } else {
        &["Solids", "Sheets"]
    };
    for &group in groups {
        let names: Returned = client
            .call(&editor, M::GetObjectsInGroup, w::text(group))
            .await?;
        let names = names.array()?;
        let names = names.as_array().ok_or("Native object roster absent")?;
        if names.len() > 512 {
            return Err("Retained object count exceeds bounded inspection".into());
        }
        for name in names {
            let name = name.as_str().ok_or("Native object name malformed")?;
            let bounds: Returned = client
                .call(&editor, M::GetObjectBoundingBox, w::text(name))
                .await?;
            let inventory: Returned = client
                .call(
                    &editor,
                    M::GetProperties,
                    w::Properties {
                        tab: "Geometry3DAttributeTab".into(),
                        server: name.into(),
                    },
                )
                .await?;
            let inventory = inventory.array()?;
            let mut attributes = serde_json::Map::new();
            let props = inventory
                .as_array()
                .ok_or("Geometry attribute inventory absent")?;
            for key in ["Material", "Solve Inside"] {
                if props.iter().any(|v| v.as_str() == Some(key)) {
                    let value: Text = client
                        .call(
                            &editor,
                            M::GetPropertyValue,
                            w::Property {
                                tab: "Geometry3DAttributeTab".into(),
                                server: name.into(),
                                property: key.into(),
                            },
                        )
                        .await?;
                    attributes.insert(key.into(), json!(value.value));
                } else if group == "Solids" {
                    return Err(format!("Solid {name} is missing required {key} readback"));
                } else {
                    attributes.insert(key.into(), Value::Null);
                }
            }
            objects.push(json!({"name":name,"group":group,"native_bounds":bounds.array()?,
                "material":attributes["Material"],"solve_inside":attributes["Solve Inside"],
                "native_attribute_inventory":inventory,
                "missing_property_meaning":"Not present in native object's declared attribute inventory"}));
        }
    }
    let setup: Returned = client
        .call(&design, M::GetModule, w::text("AnalysisSetup"))
        .await?;
    let setup = setup.service("aedt.module.Native")?;
    let setups: Returned = client.call(&setup, M::GetSetups, Empty {}).await?;
    let setups = setups.array()?;
    let boundary: Returned = client
        .call(&design, M::GetModule, w::text("BoundarySetup"))
        .await?;
    let boundary = boundary.service("aedt.module.Native")?;
    let boundaries: Returned = client.call(&boundary, M::GetBoundaries, Empty {}).await?;
    let excitations: Returned = client.call(&boundary, M::GetExcitations, Empty {}).await?;
    let detailed = if input.detailed_readback {
        Some(detailed_readback(client, &project, &design, &objects).await?)
    } else {
        None
    };
    let saved_outputs = if let Some(request) = &input.saved_outputs {
        Some(native::saved_outputs::extract(client, &design, &input.run_root, request).await?)
    } else {
        None
    };
    let network_request = input
        .network_outputs
        .as_ref()
        .or_else(|| input.power_outputs.as_ref().map(|p| &p.network));
    let network_outputs = if let Some(request) = network_request {
        if !setups
            .as_array()
            .is_some_and(|v| v.contains(&json!(request.setup_name)))
        {
            return Err("Requested saved-network setup is absent from native readback".into());
        }
        Some(native::network_export::extract(client, &design, &input.run_root, request).await?)
    } else {
        None
    };
    let power_outputs = if let Some(request) = &input.power_outputs {
        native::power_extract::verify_model(
            request,
            &json!({"units":units.value,"objects":objects,"boundaries":boundaries.clone().array()?,"excitations":excitations.clone().array()?,"detailed_readback":detailed}),
        )?;
        Some(
            native::power_bundle::export(
                client,
                &project,
                &design,
                &input.run_root,
                &input.run_root.join("finite-power"),
                request,
                network_outputs
                    .as_ref()
                    .ok_or("Power network result absent")?,
            )
            .await?,
        )
    } else {
        None
    };
    if !input.source_unchanged(&bytes)? {
        return Err("Original retained project bytes changed during inspection".into());
    }
    Ok(
        json!({"scope":"Native readback of a private project copy; optional retained solved-output extraction never invokes Analyze",
        "aedt_version":version.value,"source_project":input.source_project,"source_bytes":bytes.len(),"source_byte_identical_after_readback":true,
        "copy_project":input.copy_path(),"design":input.design_name,"solution_type":solution.value,"units":units.value,"objects":objects,
        "setups":setups,"boundaries":boundaries.array()?,"excitations":excitations.array()?,"analyze_calls":0,
        "detailed_readback":detailed,
        "saved_result_copy":saved_copy,"saved_outputs":saved_outputs,
        "network_outputs":network_outputs,
        "power_outputs":power_outputs,"saved_finite_power_extracted":power_outputs.is_some(),
        "saved_solution_fields_extracted":input.saved_outputs.as_ref().is_some_and(|r| r.scope == native::saved_outputs::Scope::Complete),"physical_model_qualified":false}),
    )
}

/// Inspect actual live native property inventories, not requested values or a
/// parsed project cache. Every unsupported query remains an explicit error.
async fn detailed_readback(
    client: &mut native::scripting::Client,
    project: &w::Service,
    design: &w::Service,
    objects: &[Value],
) -> Result<Value, String> {
    use w::{Empty, Method as M, Returned};
    let roots: Returned = client.call(design, M::DesignChildNames, Empty {}).await?;
    let roots = roots.array()?;
    let root_names = roots.as_array().ok_or("Native design child names absent")?;
    let mut nodes = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    for name in ["Analysis", "Boundaries", "Excitations", "Mesh"] {
        if root_names.iter().any(|v| v.as_str() == Some(name)) {
            let node: Returned = client
                .call(design, M::DesignChildObject, w::text(name))
                .await?;
            queue.push_back((
                name.to_string(),
                node.service("aedt.module.Native")?,
                0usize,
            ));
        }
    }
    while let Some((path, node, depth)) = queue.pop_front() {
        if nodes.len() + queue.len() >= 256 {
            return Err("Live property tree exceeds 256 nodes".into());
        }
        let props: Returned = client.call(&node, M::NativePropNames, Empty {}).await?;
        let props = props.array()?;
        let prop_names = props.as_array().ok_or("Live property roster absent")?;
        if prop_names.len() > 128 {
            return Err("Live property roster exceeds 128 names".into());
        }
        let mut properties = serde_json::Map::new();
        for property in prop_names {
            let name = property.as_str().ok_or("Invalid live property name")?;
            let value: Result<Returned, String> =
                client.call(&node, M::NativePropValue, w::text(name)).await;
            properties.insert(
                name.into(),
                match value {
                    Ok(v) => json!({"status":"read","value":v.array()?}),
                    Err(e) => json!({"status":"unavailable","error":e}),
                },
            );
        }
        let children: Returned = client.call(&node, M::NativeChildNames, Empty {}).await?;
        let children = children.array()?;
        let child_names = children.as_array().ok_or("Live child roster absent")?;
        if child_names.len() > 128 {
            return Err("Live children exceed 128 names".into());
        }
        if depth < 3 {
            for name in child_names {
                let name = name.as_str().ok_or("Invalid live child name")?;
                let child: Returned = client
                    .call(&node, M::NativeChildObject, w::text(name))
                    .await?;
                queue.push_back((
                    format!("{path}/{name}"),
                    child.service("aedt.module.Native")?,
                    depth + 1,
                ));
            }
        }
        nodes.push(json!({"path":path,"properties":properties,"child_names":children,"children_visited":depth<3}));
    }
    let definitions: Returned = client
        .call(project, M::GetDefinitionManager, Empty {})
        .await?;
    let definitions = definitions.service("aedt.module.Native")?;
    let materials: Returned = client
        .call(&definitions, M::GetManager, w::text("Material"))
        .await?;
    let materials = materials.service("aedt.module.Native")?;
    let names: std::collections::BTreeSet<_> = objects
        .iter()
        .filter_map(|v| v["material"].as_str())
        .map(|s| s.trim_matches('"'))
        .collect();
    let mut material_data = serde_json::Map::new();
    for name in names {
        let data: Result<Returned, String> = client
            .call(&materials, M::MaterialData, w::text(name))
            .await;
        material_data.insert(
            name.into(),
            match data {
                Ok(v) => json!({"status":"read","native_definition":v.array()?}),
                Err(e) => json!({"status":"unavailable","error":e}),
            },
        );
    }
    Ok(
        json!({"design_children":roots,"nodes":nodes,"materials":material_data,"analyze_calls":0,"maximum_tree_depth":3,"cached_properties_used":false}),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() == 3 && args[0] == "coordinate" {
        let path = Path::new(&args[1]);
        let output = Path::new(&args[2]);
        if !path.is_absolute() || !output.is_absolute() || output.exists() {
            return Err("Coordinator requires absolute input and new absolute output".into());
        }
        native::reject_links(output.parent().ok_or("Coordinator output parent missing")?)?;
        let raw = bounded_read(path)?;
        let operation = (|| -> Result<native::coordinator::Receipt, ApiError> {
            let request = native::coordinator::parse(&raw)?;
            if std::fs::canonicalize(&request.native_worker)?
                != std::fs::canonicalize(std::env::current_exe()?)?
            {
                return Err(ApiError::invalid(
                    "Packaged coordinator worker must be this installed executable",
                ));
            }
            let cancel = std::env::var_os("METACLAW_CANCEL_PATH").map(PathBuf::from);
            native::coordinator::execute(request, cancel.as_deref())
        })();
        let (receipt, error) = match operation {
            Ok(v) => (Some(v), None),
            Err(e) => (None, Some(e)),
        };
        let succeeded = receipt.as_ref().is_some_and(|v| v.succeeded) && error.is_none();
        write_new(
            output,
            &json!({"schema":"metaclaw.hfss.coordinator-output/1", "succeeded":succeeded,
            "request":serde_json::from_slice::<Value>(&raw)?,
            "receipt":receipt,"error":error,"fresh_solve_count":0,"python_calls":0,"analyze_calls":0}),
        )?;
        return if succeeded {
            Ok(())
        } else {
            Err("Coordinator refused/failed; structured output retained".into())
        };
    }
    if args == ["capabilities"] {
        println!("{}", serde_json::to_string_pretty(&capabilities())?);
        return Ok(());
    }
    if args.len() < 3
        || !matches!(args[0].as_str(), "run" | "recover")
        || args.len() > 5
        || args.iter().skip(3).any(|s| {
            !matches!(
                s.as_str(),
                "--permit-native-prepare" | "--permit-native-analyze"
            )
        })
        || args
            .iter()
            .skip(3)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != args.len().saturating_sub(3)
    {
        return Err("Usage: metaclaw-hfss-native capabilities | run COMMAND.json REPLY.json [--permit-native-prepare] [--permit-native-analyze]".into());
    }
    let command_path = PathBuf::from(&args[1]);
    let reply_path = PathBuf::from(&args[2]);
    if !command_path.is_absolute() || !reply_path.is_absolute() {
        return Err("Native command/reply paths must be absolute".into());
    }
    if reply_path.exists() {
        return Err("Reply target already exists".into());
    }
    let command = metaclaw_hfss::decode_command(&bounded_read(&command_path)?)?;
    let mut admitted_input = None;
    let result: Result<Value, String> = (|| {
        if command.operation == Operation::Capabilities {
            return Ok(capabilities());
        }
        if command.operation == Operation::SolveFresh
            && args[0] != "recover"
            && (!args.iter().skip(3).any(|v| v == "--permit-native-prepare")
                || !args.iter().skip(3).any(|v| v == "--permit-native-analyze"))
        {
            return Err("SolveFresh requires separate explicit Analyze permission and native preparation admission".into());
        }
        if !matches!(
            command.operation,
            Operation::Plan
                | Operation::Prepare
                | Operation::Inspect
                | Operation::Extract
                | Operation::SolveFresh
        ) {
            return Err("Operation not implemented by the native Rust preparation slice; no Python fallback".into());
        }
        let payload = command
            .payload_ref
            .as_ref()
            .ok_or("Missing preparation payload")?;
        let path = command_path
            .parent()
            .ok_or("Command parent missing")?
            .join(payload);
        let prep: NativeRequest =
            serde_json::from_slice(&bounded_read(&path)?).map_err(|e| e.to_string())?;
        prep.validate()?;
        let matched = match command.operation {
            Operation::Plan => true,
            Operation::Inspect => matches!(prep, NativeRequest::Inspect(_)),
            Operation::Extract => matches!(prep, NativeRequest::Extract(_)),
            Operation::SolveFresh => matches!(prep, NativeRequest::Fresh(_)),
            Operation::Prepare => matches!(
                prep,
                NativeRequest::Build(_)
                    | NativeRequest::Patch(_)
                    | NativeRequest::Materials(_)
                    | NativeRequest::Scene(_)
                    | NativeRequest::GenericModel(_)
                    | NativeRequest::Rfic(_)
            ),
            _ => false,
        };
        if !matched {
            return Err("Native operation differs from its typed payload".into());
        }
        if let NativeRequest::Extract(p) = &prep {
            if command.operation == Operation::Extract {
                p.check_command(&command).map_err(|e| e.message)?;
            }
        }
        if let NativeRequest::Fresh(p) = &prep {
            if command.operation == Operation::SolveFresh {
                p.check_command(&command).map_err(|e| e.message)?;
            }
        }
        admitted_input = Some(prep.clone());
        if args[0] == "recover" {
            let intent: Value =
                serde_json::from_slice(&bounded_read(&prep.root().join("intent.json"))?)
                    .map_err(|e| e.to_string())?;
            let result: Value =
                serde_json::from_slice(&bounded_read(&prep.root().join("native-result.json"))?)
                    .map_err(|e| e.to_string())?;
            let identity = serde_json::to_value(&command).map_err(|e| e.to_string())?;
            if intent["command"] != identity
                || result["command"] != identity
                || intent["preparation"]
                    != serde_json::to_value(&prep).map_err(|e| e.to_string())?
                || result["success"] != true
                || result["analyze_calls"]
                    != if command.operation == Operation::SolveFresh {
                        1
                    } else {
                        0
                    }
                || result["python_calls"] != 0
                || result["pyaedt_calls"] != 0
                || result["cleanup"]["cleanup_verified"] != true
                || result["cleanup"]["vendor_quit_acknowledged"] != true
                || result["cleanup"]["owned_process_tree"]["active_job_processes"] != 0
                || result["cleanup"]["owned_process_tree"]["forced_owned_job_termination"] != false
            {
                return Err(
                    "Retained native result is not a bound successful closed operation".into(),
                );
            }
            if let Some(inspection) = prep.saved_inspection() {
                inspection.verify_saved_scene(&result)?;
                if inspection.network_outputs.is_some() {
                    native::network_export::admit(inspection, &result)?;
                }
                if inspection.canonical_outputs.is_some() {
                    native::canonical_outputs::admit(inspection, &result)?;
                }
                if inspection.grid_outputs.is_some() {
                    native::grid_fields::admit(inspection, &result)?;
                }
                if inspection.power_outputs.is_some() {
                    native::power_extract::admit(inspection, &result)?;
                }
                if inspection.far_field_outputs.is_some() {
                    native::far_field::admit(inspection, &result)?;
                }
            }
            if let NativeRequest::Fresh(p) = &prep {
                native::fresh::admit(p, &command, &result).map_err(|e| e.message)?;
            }
            return Ok(
                json!({"retained_operation":result,"recovery_native_calls":0,"recovery_did_not_launch":true}),
            );
        }
        if command.operation == Operation::Plan {
            if let NativeRequest::Fresh(p) = &prep {
                return Ok(
                    json!({"backend":"rust-v242-scripting-grpc","fresh_plan":p.plan()?,"vendor_launched":false,"analyze_calls":0,"native_fresh_verified":false}),
                );
            }
            if let NativeRequest::RficProjection(p) = &prep {
                return Ok(
                    json!({"backend":"rust-v242-scripting-grpc","preparation_schema":native::rfic_geometry::PAYLOAD_SCHEMA,"run_root":p.run_root,"plan":p.plan()?,"complete_input_retained_at":path,"vendor_launched":false,"analyze_calls":0,"native_prepare_admitted":false}),
                );
            }
            if let Some(p) = prep.saved_inspection() {
                if let Some(output) = &p.canonical_outputs {
                    return Ok(
                        json!({"backend":"rust-v242-scripting-grpc","canonical_output_plan":output.plan()?,"preparation":prep,"required_artifacts":native::canonical_outputs::files(output)?,"vendor_launched":false,"analyze_calls":0,"native_verified":false}),
                    );
                }
                if let Some(patch) = p.patch_preparation() {
                    return Ok(
                        json!({"backend":"rust-v242-scripting-grpc","preparation_schema":native::retained::SCHEMA,"expected_scene_schema":native::patch::SCHEMA,"run_root":p.run_root,"source_project":p.source_project,"copy_project":p.copy_path(),"plan":patch.plan()?,"complete_input_retained_at":path,"field_output_point_count":5038,"native_readback_verified":false,"vendor_launched":false,"analyze_calls":0}),
                    );
                }
                if let Some(power) = &p.power_outputs {
                    return Ok(
                        json!({"backend":"rust-v242-scripting-grpc","preparation":prep,"power_frequencies":power.selected()?,"required_power_artifacts":native::power_extract::files(power)?,"vendor_launched":false,"analyze_calls":0,"complete_physical_outputs":false}),
                    );
                }
                if let Some(pattern) = &p.far_field_outputs {
                    return Ok(
                        json!({"backend":"rust-v242-scripting-grpc","preparation":prep,"directivity_plan":pattern.plan()?,"vendor_launched":false,"analyze_calls":0,"complete_physical_outputs":false}),
                    );
                }
                if let Some(grid) = &p.grid_outputs {
                    return Ok(
                        json!({"backend":"rust-v242-scripting-grpc","preparation":prep,"cartesian_field_plan":grid.validate()?,"vendor_launched":false,"analyze_calls":0,"complete_physical_outputs":false}),
                    );
                }
                if let Some(network) = &p.network_outputs {
                    return Ok(
                        json!({"backend":"rust-v242-scripting-grpc", "preparation":prep,
                        "network_export_plan":network.plan(&p.run_root)?,
                        "vendor_launched":false,"analyze_calls":0}),
                    );
                }
            }
            if let NativeRequest::Rfic(p) = &prep {
                return Ok(
                    json!({"backend":"rust-v242-scripting-grpc","preparation_schema":native::rfic_native::SCHEMA,"run_root":p.run_root,"project_path":p.project_path(),"plan":p.plan()?,"complete_input_retained_at":path,"vendor_launched":false,"analyze_calls":0}),
                );
            }
            if let NativeRequest::Scene(p) = &prep {
                return Ok(
                    json!({"backend":"rust-v242-scripting-grpc","preparation_schema":native::scene::SCHEMA,
                    "run_root":p.run_root,"project_path":p.project_path(),"plan":p.plan()?,
                    "complete_input_retained_at":path,"vendor_launched":false,"analyze_calls":0}),
                );
            }
            if let NativeRequest::GenericModel(p) = &prep {
                return Ok(
                    json!({"backend":"rust-v242-scripting-grpc","preparation_schema":native::generic_scene::SCHEMA,"run_root":p.run_root,"project_path":p.project_path(),"plan":p.plan()?,"complete_input_retained_at":path,"geometry_only":true,"complete_physical_outputs":false,"vendor_launched":false,"analyze_calls":0}),
                );
            }
            if let NativeRequest::Patch(p) = &prep {
                return Ok(
                    json!({"backend":"rust-v242-scripting-grpc","preparation_schema":native::patch::SCHEMA,
                    "run_root":p.run_root,"project_path":p.project_path(),"plan":p.plan()?,
                    "complete_input_retained_at":path,"field_output_point_count":5038,
                    "vendor_launched":false,"analyze_calls":0}),
                );
            }
            return Ok(
                json!({"backend":"rust-v242-scripting-grpc","preparation":prep,"vendor_launched":false,"analyze_calls":0}),
            );
        }
        if !args.iter().skip(3).any(|v| v == "--permit-native-prepare") {
            return Err("Explicit native preparation admission flag required".into());
        }
        let authorize_analyze = args.iter().skip(3).any(|v| v == "--permit-native-analyze");
        if (command.operation == Operation::SolveFresh) != authorize_analyze {
            return Err("SolveFresh requires separate explicit Analyze permission; other operations may not carry it".into());
        }
        #[cfg(windows)]
        {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?
                .block_on(prepare(&command, &prep, authorize_analyze))
        }
        #[cfg(not(windows))]
        {
            Err("Native AEDT preparation is Windows-only".into())
        }
    })();
    let result = result.and_then(|payload| {
        if command.operation == Operation::Extract {
            let path = command_path
                .parent()
                .ok_or("Command parent missing")?
                .join(command.payload_ref.as_ref().ok_or("Payload absent")?);
            let prep: NativeRequest =
                serde_json::from_slice(&bounded_read(&path)?).map_err(|e| e.to_string())?;
            let NativeRequest::Extract(p) = prep else {
                return Err("Extraction payload changed".into());
            };
            native::extract::reply(&p, &command, payload).map_err(|e| e.message)
        } else if command.operation == Operation::SolveFresh {
            let Some(NativeRequest::Fresh(p)) = &admitted_input else {
                return Err("Fresh input absent".into());
            };
            native::fresh::reply(p, &command, payload).map_err(|e| e.message)
        } else {
            Ok(reply(&command, payload))
        }
    });
    let answer = match result {
        Ok(reply) => reply,
        Err(error) => {
            let error = ApiError::new(ErrorCode::NativeFailure, error);
            if matches!(
                command.operation,
                Operation::Extract | Operation::SolveFresh
            ) {
                let native: Option<Value> = admitted_input
                    .as_ref()
                    .and_then(|p| bounded_read(&p.root().join("native-result.json")).ok())
                    .and_then(|b| serde_json::from_slice(&b).ok());
                native::extract::failure(
                    &command,
                    native.as_ref(),
                    admitted_input
                        .as_ref()
                        .is_some_and(|p| p.root().join("owner.json").exists()),
                    error,
                )
            } else {
                Reply::failure(&command, NativeStatus::NotRun, error)
            }
        }
    };
    answer.validate()?;
    write_new(&reply_path, &answer)?;
    if answer.succeeded() {
        Ok(())
    } else {
        Err("Command refused/failed; exact canonical reply retained".into())
    }
}
