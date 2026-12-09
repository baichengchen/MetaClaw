use metaclaw_hfss::native::BoxSpec;
use metaclaw_hfss::native::materials::{Material, Preparation, SCHEMA};
use serde_json::json;
fn material() -> Material {
    Material {
        name: "CustomPLA".into(),
        relative_permittivity: 2.57,
        relative_permeability: 1.,
        conductivity_s_m: 0.,
        dielectric_loss_tangent: 0.015,
    }
}
fn fixture() -> Preparation {
    Preparation {
        schema: SCHEMA.into(),
        run_root: std::env::temp_dir().join("NativeMaterials"),
        project_name: "MaterialModel".into(),
        design_name: "Design1".into(),
        materials: vec![material()],
        objects: vec![BoxSpec {
            name: "Slab".into(),
            origin_m: [0.; 3],
            size_m: [0.001; 3],
            material: "CustomPLA".into(),
            solve_inside: true,
        }],
    }
}
#[test]
fn existing_simir_materials_lower_without_changing_frozen_laws() {
    let s: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/frozen_patch_c03.json")).unwrap();
    for source in s["materials"].as_array().unwrap() {
        let m = Material::from_simir(source).unwrap();
        assert_eq!(
            m.relative_permittivity,
            source["domains"]["em"]["relative_permittivity"]["value"]
                .as_f64()
                .unwrap()
        );
        assert_eq!(
            m.conductivity_s_m,
            source["domains"]["em"]["conductivity"]["value"]
                .as_f64()
                .unwrap()
        );
    }
}
#[test]
fn native_material_readback_rejects_missing_duplicate_nonfinite_or_changed_scalars() {
    let m = material();
    let raw = json!([
        "NAME:CustomPLA",
        "permittivity:=",
        "2.57",
        "permeability:=",
        "1",
        "conductivity:=",
        "0",
        "dielectric_loss_tangent:=",
        "0.015"
    ]);
    m.verify(&raw).unwrap();
    let mut wrong = raw.clone();
    wrong[2] = json!(2.56);
    assert!(m.verify(&wrong).is_err());
    wrong = raw.clone();
    wrong[8] = json!("NaN");
    assert!(m.verify(&wrong).is_err());
    wrong = raw.clone();
    wrong
        .as_array_mut()
        .unwrap()
        .extend([json!("permittivity:="), json!("2.57")]);
    assert!(m.verify(&wrong).is_err());
    wrong = raw.clone();
    wrong.as_array_mut().unwrap().truncate(7);
    assert!(m.verify(&wrong).is_err());
}
#[test]
fn material_names_assignments_and_representation_are_explicit() {
    let p = fixture();
    p.validate().unwrap();
    let mut wrong = p.clone();
    wrong.materials.push(material());
    assert!(wrong.validate().is_err());
    wrong = p.clone();
    wrong.materials[0].name = "pec".into();
    assert!(wrong.validate().is_err());
    wrong = p.clone();
    wrong.objects[0].material = "Missing".into();
    assert!(wrong.validate().is_err());
    wrong = p.clone();
    wrong.objects[0].solve_inside = false;
    assert!(wrong.validate().is_err());
    wrong = p;
    wrong.materials[0].conductivity_s_m = f64::INFINITY;
    assert!(wrong.validate().is_err());
}
#[test]
fn unsupported_source_law_is_not_silently_replaced_by_constant() {
    let s: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/frozen_patch_c03.json")).unwrap();
    let mut m = s["materials"][0].clone();
    m["domains"]["em"]["relative_permittivity"]["kind"] = json!("debye");
    assert!(Material::from_simir(&m).is_err());
    m = s["materials"][0].clone();
    m["domains"]["thermal"] = json!({});
    assert!(Material::from_simir(&m).is_err());
}

#[test]
fn installed_v242_add_material_returns_the_created_name() {
    use metaclaw_hfss::native::{
        scripting::{Output, decode},
        wire::{Method, Text},
    };
    // Actual n01 retained vendor reply; successful AddMaterial is not void.
    let result = Text::convert(decode("8:9,CustomPLA").unwrap(), Method::AddMaterial).unwrap();
    assert_eq!(result.value, "CustomPLA");
}
