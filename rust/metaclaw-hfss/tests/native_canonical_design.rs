use metaclaw_hfss::native::{
    canonical_design as c,
    scene::{self, Preparation},
};
use serde_json::{Value, json};

fn fixture(hollow: bool) -> Preparation {
    Preparation {
        schema: scene::SCHEMA.into(),
        run_root: std::env::temp_dir().join("Canonical32"),
        project_name: "Canonical".into(),
        design_name: "Design1".into(),
        simir: serde_json::from_str(if hollow {
            include_str!("fixtures/canonical_hollow_scene.json")
        } else {
            include_str!("fixtures/canonical_filter_scene.json")
        })
        .unwrap(),
    }
}
#[test]
fn original_filter_preserves_partition_ports_native_open_region_and_outputs() {
    let p = fixture(false);
    let plan = p.plan().unwrap();
    assert_eq!(plan.family, "planar_filter");
    assert_eq!(plan.solids.len(), 1);
    assert_eq!(plan.ports.len(), 2);
    let policy = plan.canonical.unwrap();
    assert!(policy.native_open_region && policy.preserve_native_source_defaults);
    assert_eq!(policy.perfect_sheets.len(), 2);
    assert_eq!(plan.solids[0].bounds_mm, [0., 0., 0., 20., 10., 0.2]);
    assert_eq!(plan.ports[0].line_mm, [[0., 5., 0.2], [0., 5., 0.]]);
    assert_eq!(plan.ports[1].line_mm, [[20., 5., 0.2], [20., 5., 0.]]);
    assert_eq!(plan.ports[0].signal, "trace_0_0");
    assert_eq!(plan.setup.sweeps[0].start_hz, 2e9);
    assert_eq!(plan.setup.sweeps[0].stop_hz, 2.8e9);
    assert!(plan.mesh[0].inside && !plan.mesh[1].inside && !plan.mesh[2].inside);
    assert_eq!(plan.requested_outputs, p.simir["studies"][0]["outputs"]);
    assert_eq!(policy.resource_policy["requested_cores"], 4);
    assert_eq!(plan.materials[0].conductivity_s_m, 0.);
}
#[test]
fn original_hollow_preserves_six_disjoint_walls_one_top_port_and_true_reverse_v() {
    let p = fixture(true);
    let plan = p.plan().unwrap();
    let policy = plan.canonical.as_ref().unwrap();
    assert_eq!(plan.solids.len(), 6);
    assert!(plan.ports.is_empty());
    assert!(!policy.native_open_region);
    assert_eq!(policy.perfect_sheets.len(), 1);
    let cell = plan.unit_cell.unwrap();
    assert_eq!(cell.ports.len(), 1);
    assert!(cell.reverse_v);
    assert_eq!(cell.additional_boundaries, vec!["pec_ground"]);
    let lam = 299792458. / 60e9 * 1000.;
    assert!((cell.ports[0].deembed_mm - lam / 4.).abs() < 1e-14);
    assert_eq!(cell.ports[0].location, "top");
    assert!(cell.required_export_source_basis.is_null());
    let volume: f64 = plan
        .solids
        .iter()
        .map(|b| {
            (0..3)
                .map(|i| b.bounds_mm[i + 3] - b.bounds_mm[i])
                .product::<f64>()
        })
        .sum();
    assert!((volume - ((0.4 * lam).powi(3) - (0.3 * lam).powi(3))).abs() < 1e-13);
    for (i, a) in plan.solids.iter().enumerate() {
        for b in &plan.solids[i + 1..] {
            assert!(!(0..3).all(|k| a.bounds_mm[k + 3].min(b.bounds_mm[k + 3])
                - a.bounds_mm[k].max(b.bounds_mm[k])
                > 1e-12));
        }
    }
    let args = cell.ports[0].arguments(77).unwrap();
    let args = args.as_array().unwrap();
    let get = |key| &args[args.iter().position(|x| x == key).unwrap() + 1];
    assert_eq!(*get("DoDeembed:="), true);
    assert_eq!(*get("RenormalizeAllTerminals:="), false);
    cell.validate_source_roster(&json!({"sources":["P1"],"modes":["2"],"magnitudes":["1W","0W"],"phases":["0deg","0deg"],"port_post_processing":false})).unwrap();
    assert!(cell.validate_source_roster(&json!({"sources":["P1","P2"],"modes":["2","2"],"magnitudes":["1W","0W","0W","0W"],"phases":["0deg","0deg","0deg","0deg"],"port_post_processing":false})).is_err());
}
#[test]
fn exact_original_source_cannot_be_replaced_under_same_family_label() {
    for hollow in [false, true] {
        let original = fixture(hollow);
        let changes: Vec<(&str, Value)> = vec![
            ("/nodes/0/geometry/parameters/size/0", json!(99.)),
            ("/frames/1/transform/translation/2", json!(4.)),
            ("/materials/0/domains/em/conductivity/value", json!(58e6)),
            (
                "/studies/0/solver_hints/resource_policy/requested_cores",
                json!(1),
            ),
            (
                "/studies/0/outputs/1/properties/expression",
                json!("dB(S(2,2))"),
            ),
            ("/studies/0/sweeps/0/points", json!(31)),
            (
                "/studies/0/solver_hints/evidence_policy/max_delta_s",
                json!(0.1),
            ),
        ];
        for (path, value) in changes {
            let mut p = original.clone();
            *p.simir.pointer_mut(path).unwrap() = value;
            assert!(p.plan().is_err(), "{hollow}: {path}");
        }
        let mut p = original.clone();
        p.simir["nodes"].as_array_mut().unwrap().pop();
        assert!(p.plan().is_err());
    }
}
#[test]
fn orthogonal_partition_preserves_l_shape_and_refuses_self_touch_or_diagonal() {
    assert_eq!(
        c::orthogonal_rectangles(&json!([[0, 0], [4, 0], [4, 1], [1, 1], [1, 3], [0, 3]])).unwrap(),
        vec![[0., 0., 1., 3.], [1., 0., 4., 1.]]
    );
    for points in [
        json!([[0, 0], [4, 0], [3, 1], [0, 1]]),
        json!([[0, 0], [2, 0], [2, 2], [1, 2], [1, 0], [0, 0]]),
        json!([[0, 0], [0, 0], [1, 0], [1, 1], [0, 1]]),
    ] {
        assert!(c::orthogonal_rectangles(&points).is_err());
    }
}
#[test]
fn observed_open_region_requires_one_actual_enclosing_native_box() {
    let p = fixture(false).plan().unwrap();
    let result = c::observed_open_region(
        &p,
        &json!(["substrate", "Region"]),
        &json!([
            "pec_ground",
            "Perfect E",
            "pec_trace_0_0",
            "Perfect E",
            "Radiation1",
            "Radiation"
        ]),
        &json!([-1, -1, -1, 21, 11, 2]),
    )
    .unwrap();
    assert_eq!(result.0.id, "Region");
    assert_eq!(result.1, "Radiation1");
    for (names, bb) in [
        (
            json!(["substrate", "Region", "Other"]),
            json!([-1, -1, -1, 21, 11, 2]),
        ),
        (
            json!(["substrate", "Region"]),
            json!([0, 0, 0, 20, 10, 0.2]),
        ),
    ] {
        assert!(c::observed_open_region(&p, &names, &json!(["R", "Radiation"]), &bb).is_err());
    }
}
#[test]
fn default_source_state_is_observed_without_inventing_explicit_power() {
    let plan = fixture(false).plan().unwrap();
    scene::validate_source(&plan,&json!({"sources":["P1","P2"],"modes":["1","1"],"magnitudes":["1W","0W"],"phases":["0deg","90deg"],"port_post_processing":false})).unwrap();
    assert!(scene::validate_source(&plan,&json!({"sources":["P1","P3"],"modes":["1","1"],"magnitudes":["1W","0W"],"phases":["0deg","0deg"],"port_post_processing":false})).is_err());
    assert!(metaclaw_hfss::native::simir_network::from_scene(&fixture(false), "saved", 0).is_err());
}
