//! Differential admission against the original procedural antenna planner.
//! No vendor process or solve is launched by these tests.
use metaclaw_hfss::native::scene::{Preparation, SCHEMA, rectangle_parameters};
use serde_json::{Value, json};

fn fixtures() -> Vec<(&'static str, Preparation, Value)> {
    [
        (
            "ceramic_resonator",
            include_str!("fixtures/ceramic_resonator_scene.json"),
            include_str!("fixtures/ceramic_resonator_python_plan.json"),
        ),
        (
            "finite_ground_monopole",
            include_str!("fixtures/finite_ground_monopole_scene.json"),
            include_str!("fixtures/finite_ground_monopole_python_plan.json"),
        ),
        (
            "free_space_dipole",
            include_str!("fixtures/free_space_dipole_scene.json"),
            include_str!("fixtures/free_space_dipole_python_plan.json"),
        ),
    ]
    .into_iter()
    .map(|(name, scene, expected)| {
        (
            name,
            Preparation {
                schema: SCHEMA.into(),
                run_root: std::env::temp_dir().join(format!("NativeAntenna_{name}")),
                project_name: "AntennaFixture".into(),
                design_name: "Design1".into(),
                simir: serde_json::from_str(scene).unwrap(),
            },
            serde_json::from_str(expected).unwrap(),
        )
    })
    .collect()
}

#[test]
fn original_antenna_geometry_materials_ports_mesh_setup_and_outputs_are_preserved() {
    for (family, p, e) in fixtures() {
        let plan = p.plan().unwrap_or_else(|why| panic!("{family}: {why}"));
        assert_eq!(plan.family, family);
        assert_eq!(plan.ports.len(), 1);
        assert!(plan.conductor_contacts.is_empty());
        assert_eq!(
            plan.solids.len() + 1,
            e["geometry"]["objects"].as_array().unwrap().len()
        );
        for solid in &plan.solids {
            let original = e["geometry"]["objects"]
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["name"] == solid.id)
                .unwrap();
            assert_eq!(
                json!(solid.bounds_mm),
                original["bounds"],
                "{family}: {}",
                solid.id
            );
            let material = plan
                .materials
                .iter()
                .find(|m| m.name == solid.material)
                .unwrap();
            if solid.id == "resonator" {
                assert!(solid.solve_inside);
                assert_eq!(material.relative_permittivity, 2.57);
                assert_eq!(material.dielectric_loss_tangent, 0.015);
                assert_eq!(material.conductivity_s_m, 0.);
            } else {
                assert!(!solid.solve_inside);
                assert_eq!(material.conductivity_s_m, 58e6);
            }
        }
        let port = &plan.ports[0];
        assert_eq!(port.signal, e["ports"][0]["signal_node"]);
        assert_eq!(port.reference, e["ports"][0]["reference_node"]);
        assert_eq!(json!(port.line_mm), e["ports"][0]["integration_line"]);
        assert_eq!(port.impedance_ohm, 50.);
        assert_eq!(port.power_w, 1.);
        assert_eq!(port.phase_deg, 0.);
        let original_sheet = e["geometry"]["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == port.sheet)
            .unwrap();
        assert_eq!(json!(port.bounds_mm), original_sheet["bounds"]);
        let r = rectangle_parameters(port.bounds_mm).unwrap();
        let (normal, width, height) = if family == "free_space_dipole" {
            ("Z", 0, 1)
        } else {
            ("Y", 2, 0)
        };
        assert_eq!(r[14], normal);
        let scalar = |v: &Value| {
            v.as_str()
                .unwrap()
                .strip_suffix("mm")
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        assert_eq!(
            scalar(&r[10]),
            port.bounds_mm[width + 3] - port.bounds_mm[width]
        );
        assert_eq!(
            scalar(&r[12]),
            port.bounds_mm[height + 3] - port.bounds_mm[height]
        );
        assert_eq!(plan.mesh.len(), e["mesh"].as_array().unwrap().len());
        for (m, original) in plan.mesh.iter().zip(e["mesh"].as_array().unwrap()) {
            assert_eq!(m.target, original["assignment_name"]);
            // The original planner's SI conversion can differ by one ULP;
            // compare the actual length expression passed to the vendor.
            let original_native_length = original["maximum_length_expr"]
                .as_str()
                .unwrap()
                .strip_suffix("mm")
                .unwrap()
                .parse::<f64>()
                .unwrap();
            assert!(
                (m.max_length_mm - original_native_length).abs()
                    <= 8. * f64::EPSILON * m.max_length_mm.abs()
            );
            assert_eq!(json!(m.inside), original["inside_selection"]);
        }
        assert_eq!(
            json!(plan.exterior_mm),
            e["boundaries"]["boundaries"][0]["required_bounds"]
        );
        assert_eq!(plan.requested_outputs, p.simir["studies"][0]["outputs"]);
        assert_eq!(plan.setup.frequency_hz, 60e9);
        let policy = &e["setup_policy"]["props"];
        assert_eq!(json!(plan.setup.max_delta_s), policy["MaxDeltaS"]);
        assert_eq!(json!(plan.setup.maximum_passes), policy["MaximumPasses"]);
        assert_eq!(json!(plan.setup.minimum_passes), policy["MinimumPasses"]);
        assert_eq!(
            json!(plan.setup.minimum_converged_passes),
            policy["MinimumConvergedPasses"]
        );
        assert_eq!(
            json!(plan.setup.percent_refinement),
            policy["PercentRefinement"]
        );
        assert_eq!(json!(plan.setup.basis_order), policy["BasisOrder"]);
        assert_eq!(plan.far_field_spheres.len(), 1);
        assert_eq!(plan.far_field_spheres[0].theta_deg, [0., 180., 5.]);
        assert_eq!(plan.far_field_spheres[0].phi_deg, [-180., 180., 5.]);
        assert!(plan.setup.sweeps[0].save_rad_fields);
    }
}

#[test]
fn antenna_family_source_and_port_disconnection_fail_before_native_launch() {
    for (family, p, _) in fixtures() {
        for (pointer, value) in [
            (
                "/metadata/procedural_generation/category",
                json!("pcb-network"),
            ),
            (
                "/excitations/0/waveform/reference_node",
                json!("absent_conductor"),
            ),
            (
                "/excitations/0/waveform/integration_line/start",
                json!([100., 100., 100.]),
            ),
            ("/excitations/0/power/value", json!(0.)),
            (
                "/studies/0/outputs/2/properties/source_context",
                json!("port2:1"),
            ),
        ] {
            let mut changed = p.clone();
            *changed.simir.pointer_mut(pointer).unwrap() = value;
            assert!(changed.plan().is_err(), "{family}: {pointer}");
        }
        let mut changed = p.clone();
        changed.simir["materials"].as_array_mut().unwrap().pop();
        assert!(changed.plan().is_err(), "{family}: absent material");
        let mut changed = p.clone();
        let fixture = changed.simir["nodes"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|v| v["kind"] == "fixture")
            .unwrap();
        fixture["geometry"]["parameters"]["orientation"] = json!("YZ");
        assert!(changed.plan().is_err(), "{family}: wrong port plane");
        let mut changed = p;
        let signal = changed.simir["excitations"][0]["waveform"]["signal_node"]
            .as_str()
            .unwrap()
            .to_string();
        let frame = changed.simir["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["id"] == signal)
            .unwrap()["frame"]
            .as_str()
            .unwrap()
            .to_string();
        let frame = changed.simir["frames"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|v| v["id"] == frame)
            .unwrap();
        frame["transform"]["translation"][0] = json!(20.);
        assert!(
            changed.plan().is_err(),
            "{family}: detached signal conductor"
        );
    }
}
