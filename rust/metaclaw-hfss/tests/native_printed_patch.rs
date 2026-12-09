//! Original procedural antenna construction contracts; no AEDT or Analyze.
use metaclaw_hfss::native::{
    radiation,
    scene::{Preparation, SCHEMA, rectangle_parameters},
};
use serde_json::{Value, json};
fn input() -> Preparation {
    Preparation {
        schema: SCHEMA.into(),
        run_root: std::env::temp_dir().join("NativePrintedPatch"),
        project_name: "PrintedPatch".into(),
        design_name: "Design1".into(),
        simir: serde_json::from_str(include_str!("fixtures/printed_patch_scene.json")).unwrap(),
    }
}
fn expected() -> Value {
    serde_json::from_str(include_str!("fixtures/printed_patch_python_plan.json")).unwrap()
}

#[test]
fn original_printed_patch_geometry_port_material_mesh_and_sphere_are_preserved() {
    let p = input();
    let plan = p.plan().unwrap();
    let e = expected();
    assert_eq!(plan.family, "printed_patch");
    assert_eq!(plan.solids.len(), 4);
    assert_eq!(plan.ports.len(), 1);
    assert_eq!(plan.materials[0].conductivity_s_m, 58e6);
    assert_eq!(plan.materials[1].relative_permittivity, 2.57);
    assert_eq!(plan.materials[1].dielectric_loss_tangent, 0.015);
    for solid in &plan.solids {
        let row = e["geometry"]["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == solid.id)
            .unwrap();
        assert_eq!(json!(solid.bounds_mm), row["bounds"]);
        assert_eq!(solid.solve_inside, solid.id == "substrate");
        if solid.id != "substrate" {
            assert!((solid.bounds_mm[5] - solid.bounds_mm[2] - 0.035).abs() < 1e-14);
        }
    }
    let port = &plan.ports[0];
    assert_eq!(port.signal, "feed");
    assert_eq!(port.reference, "ground");
    assert_eq!(json!(port.line_mm), e["ports"][0]["integration_line"]);
    assert_eq!(port.power_w, 1.);
    assert_eq!(port.phase_deg, 0.);
    assert_eq!(port.impedance_ohm, 50.);
    let r = rectangle_parameters(port.bounds_mm).unwrap();
    assert_eq!(r[14], "Y");
    let scalar = |v: &Value| {
        v.as_str()
            .unwrap()
            .strip_suffix("mm")
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };
    assert_eq!(scalar(&r[10]), port.bounds_mm[5] - port.bounds_mm[2]);
    assert_eq!(scalar(&r[12]), port.bounds_mm[3] - port.bounds_mm[0]);
    assert_eq!(plan.conductor_contacts.len(), 1);
    assert_eq!(plan.conductor_contacts[0].objects, ["feed", "patch"]);
    assert_eq!(plan.conductor_contacts[0].axis, 1);
    assert!(plan.conductor_contacts[0].area_mm2 > 0.);
    for (m, e) in inplan_mesh(&plan, &e) {
        assert_eq!(m.target, e["assignment_name"]);
        assert_eq!(json!(m.max_length_mm), e["maximum_length"]);
        assert_eq!(json!(m.inside), e["inside_selection"]);
    }
    assert_eq!(
        json!(plan.exterior_mm),
        e["boundaries"]["boundaries"][0]["required_bounds"]
    );
    assert_eq!(plan.requested_outputs, p.simir["studies"][0]["outputs"]);
    assert!(plan.setup.sweeps[0].save_rad_fields);
    assert_eq!(plan.far_field_spheres.len(), 1);
    assert_eq!(
        plan.far_field_spheres[0].arguments(),
        e["vendor_sphere_arguments"]
    );
}
fn inplan_mesh<'a>(
    p: &'a metaclaw_hfss::native::scene::Plan,
    e: &'a Value,
) -> impl Iterator<Item = (&'a metaclaw_hfss::native::scene::Mesh, &'a Value)> {
    p.mesh.iter().zip(e["mesh"].as_array().unwrap())
}

#[test]
fn changed_patch_contact_port_plane_and_far_field_contract_refuse() {
    let p = input();
    for (pointer, value) in [
        (
            "/metadata/procedural_generation/category",
            json!("pcb-network"),
        ),
        (
            "/studies/0/outputs/2/properties/source_context",
            json!("port2:1"),
        ),
        (
            "/studies/0/outputs/2/properties/sphere/coordinate_system",
            json!("Other"),
        ),
        (
            "/studies/0/outputs/2/properties/sphere/theta/step/value",
            json!(0),
        ),
    ] {
        let mut changed = p.clone();
        *changed.simir.pointer_mut(pointer).unwrap() = value;
        assert!(changed.plan().is_err(), "{pointer}");
    }
    let mut bad = p.clone();
    let fixture = bad.simir["nodes"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["kind"] == "fixture")
        .unwrap();
    fixture["geometry"]["parameters"]["orientation"] = json!("YZ");
    assert!(bad.plan().is_err());
    let mut gap = p.clone();
    let feed = gap.simir["nodes"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["id"] == "feed")
        .unwrap();
    let size = &mut feed["geometry"]["parameters"]["size"][1];
    *size = json!(size.as_f64().unwrap() - 1e-7);
    assert!(gap.plan().is_err());
    let mut omitted = p;
    omitted.simir["studies"][0]["outputs"]
        .as_array_mut()
        .unwrap()
        .pop();
    assert!(omitted.plan().is_err());
}

fn saved_fixture(sphere: &radiation::Sphere) -> String {
    let mut s = String::from(
        "$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$begin 'RadField'\n$begin 'FarFieldSetups'\n",
    );
    s.push_str(&format!("$begin '{}'\n", sphere.name));
    let args = sphere.arguments();
    for row in args.as_array().unwrap()[1..].as_chunks::<2>().0 {
        let key = row[0].as_str().unwrap().strip_suffix(":=").unwrap();
        let value = if let Some(v) = row[1].as_str() {
            format!("'{v}'")
        } else {
            row[1].to_string()
        };
        s.push_str(&format!("{key}={value}\n"));
    }
    s.push_str(&format!("$end '{}'\n$end 'FarFieldSetups'\n$end 'RadField'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n",sphere.name));
    s
}
#[test]
fn persisted_sphere_readback_rejects_missing_duplicate_foreign_and_changed_settings() {
    let sphere = input().plan().unwrap().far_field_spheres.remove(0);
    let saved = saved_fixture(&sphere);
    radiation::verify_saved(&saved, std::slice::from_ref(&sphere)).unwrap();
    radiation::verify_saved(
        &saved.replace("0.0deg", "0deg"),
        std::slice::from_ref(&sphere),
    )
    .unwrap();
    for changed in [
        saved.replace("ThetaStop='180.0deg'", "ThetaStop='170deg'"),
        saved.replace("CoordSystem='Global'", "CoordSystem='Local'"),
        saved.replace("UseLocalCS=true", "UseLocalCS=false"),
        saved.replace("Polarization='Linear'", "Polarization='Slant'"),
        saved.replace("FarFieldSphere", "AnotherSphere"),
        saved.replace(
            "ThetaStart='0.0deg'",
            "ThetaStart='0.0deg'\nThetaStart='0.0deg'",
        ),
    ] {
        assert!(radiation::verify_saved(&changed, std::slice::from_ref(&sphere)).is_err());
    }
}

#[test]
fn v242_persisted_inactive_surface_and_slant_are_absent_not_unknown_defaults() {
    let sphere = input().plan().unwrap().far_field_spheres.remove(0);
    let saved = include_str!("fixtures/printed_patch_v242_sphere.txt").replace("\r\n", "\n");
    radiation::verify_saved(&saved, std::slice::from_ref(&sphere)).unwrap();
    for changed in [
        saved.replace(
            "UseCustomRadiationSurface=false",
            "UseCustomRadiationSurface=true",
        ),
        saved.replace("UseCustomRadiationSurface=false\n", ""),
        saved.replace("Polarization='Linear'", "Polarization='Slant'"),
        saved.replace("Polarization='Linear'\n", ""),
        saved.replace("ThetaStart='0deg'\n", ""),
    ] {
        assert!(radiation::verify_saved(&changed, std::slice::from_ref(&sphere)).is_err());
    }
}
