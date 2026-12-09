use metaclaw_studio::array4x4::{Session, Work, admission, draft, technology, view};
use serde_json::json;
#[test]
fn canonical_seed_admits_and_three_views_share_the_recorded_owner() {
    let s = Session::default();
    assert_eq!(s.work().revision(), "rev_0001");
    for html in [
        view::geometry(&s, true),
        view::geometry(&s, false),
        view::circuit(s.work()),
    ] {
        assert!(html.contains("data-action=\"array-select\""));
    }
    assert_eq!(
        Session::restore(&s.persist().unwrap())
            .unwrap()
            .work()
            .source,
        s.work().source
    );
}
#[test]
fn instance_master_and_technology_drafts_are_atomic_and_keep_geometry() {
    let mut s = Session::default();
    let w = s.work_mut();
    let original = w.source.clone();
    assert!(
        w.stage_parameter("instance", "ant_ch_00", "patch_length", "bad", false)
            .is_err()
    );
    assert!(w.draft.is_none());
    w.stage_parameter("instance", "ant_ch_00", "patch_length", "1.2", false)
        .unwrap();
    w.stage_parameter("master", "master_radiator", "patch_width", "1.7", false)
        .unwrap();
    w.stage_technology(
        json!({"op":"set_layer_thickness","layer_id":"die_ild","thickness_m":12e-6}),
    )
    .unwrap();
    let transaction = w.transaction("test-array-01").unwrap();
    assert_eq!(transaction["operations"].as_array().unwrap().len(), 3);
    assert_eq!(transaction["operations"][0]["value"]["value"], 0.0012);
    assert_eq!(w.revision(), "rev_0001");
    assert_eq!(w.source, original);
    let before = w.draft.clone();
    assert!(
        w.stage_technology(
            json!({"op":"set_layer_thickness","layer_id":"die_ild","thickness_m":12.001e-6})
        )
        .is_err()
    );
    assert_eq!(w.draft, before);
    w.undo();
    assert!(
        w.draft
            .as_ref()
            .unwrap()
            .get("technology_context")
            .is_none()
    );
    assert_eq!(
        w.transaction("same").unwrap()["operations"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}
#[test]
fn generated_reference_and_realization_tampering_refuse() {
    let s = Session::default();
    let b = s.work().bundle.clone();
    for mutation in 0..6 {
        let mut v = b.clone();
        match mutation {
            0 => v["physical_model"]["design_revision_id"] = json!("rev_9999"),
            1 => v["physical_model"]["shapes"][0]["bbox_m"][0] = json!(42.),
            2 => {
                v["physical_model"]["port_map"]["ports"][0]["return_terminal_ids"] =
                    json!(["term.feed_ch_00.port_signal"])
            }
            3 => v["physical_model"]["channel_map"][0]["register_bit"] = json!(1),
            4 => v["physical_model"]["stackup"]["layers"][0]["thickness_m"] = json!(2.),
            _ => {
                v["physical_model"]["components"][1]["parameter_values"]["edge_margin"]["value"] =
                    json!(3.)
            }
        }
        assert!(Work::open(&v.to_string()).is_err(), "mutation {mutation}");
    }
}
#[test]
fn retained_invalid_text_and_stale_drafts_do_not_replace_data() {
    let mut s = Session::default();
    s.work_mut()
        .pending
        .insert("param:instance:ant_ch_00:patch_length".into(), "2e".into());
    let restored = Session::restore(&s.persist().unwrap()).unwrap();
    assert_eq!(restored.work().pending, s.work().pending);
    s.work_mut()
        .stage_parameter("instance", "ant_ch_00", "patch_length", "1.2", false)
        .unwrap();
    let original = s.work().source.clone();
    assert!(s.open(&original).is_err());
    s.work_mut().draft.as_mut().unwrap()["base_revision_id"] = json!("rev_0999");
    assert!(s.persist().is_err());
}
#[test]
fn material_draft_dependencies_and_authority_are_validated() {
    let mut s = Session::default();
    let w = s.work_mut();
    let m = json!({"kind":"dielectric","model":"constant_complex","label":"Custom","relative_permittivity":3.1,"loss_tangent":0.002,"provenance":"user_defined_development","validity":"user_defined_unqualified_constant_model"});
    w.stage_technology(
        json!({"op":"create_development_material","material_id":"my_dielectric","material":m}),
    )
    .unwrap();
    w.stage_technology(
        json!({"op":"assign_layer_material","layer_id":"die_ild","material_id":"my_dielectric"}),
    )
    .unwrap();
    draft::validate(w, w.draft.as_ref()).unwrap();
    assert_eq!(
        w.transaction("tech").unwrap()["operations"][1]["material_id"],
        "my_dielectric"
    );
    assert!(w.stage_technology(json!({"op":"assign_layer_material","layer_id":"die_top_metal","material_id":"my_dielectric"})).is_err());
    let mut p = technology::projection(&w.project()["technology"]).unwrap();
    p["editable"] = json!(false);
    assert!(
        technology::preview(
            &p,
            &[json!({"op":"set_layer_thickness","layer_id":"die_ild","thickness_m":12e-6})]
        )
        .is_err()
    );
    assert!(admission::id("my_dielectric"));
    assert!(!admission::id("<script>"));
}
