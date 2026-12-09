//! Radome v2 (HARP cell-table ring levels) contract, asset, level rule and evaluator.
//! The full 1,188,973-cell evaluations are meant to run with `--release`.
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_lens::{
    radome, radome_contract as contract,
    radome_design::{self as design, level_for_delay, wrap_phase},
    radome_result,
    radome_search::{self, Hooks},
};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{collections::VecDeque, f64::consts::PI};

const C0: f64 = 299_792_458.0;
/// One named mutation of a JSON document.
type Edit = Box<dyn Fn(&mut Value)>;

fn asset_json() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/assets/radome_v2_harp_design.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}
fn scene() -> Value {
    contract::current_default_scene()
}
fn no_cancel() -> impl FnMut() -> Result<(), ApiError> {
    || Ok(())
}
fn eval(s: &Value, c: Option<&Value>, final_probes: bool) -> Value {
    radome::evaluate(
        s,
        c,
        "radome-candidate-000000000000",
        final_probes,
        &mut no_cancel(),
        &mut |_| {},
    )
    .unwrap()
}
fn field(r: &Value, kind: &str, i: usize) -> C {
    C::new(
        r["observation"][kind]["real"][i].as_f64().unwrap(),
        r["observation"][kind]["imag"][i].as_f64().unwrap(),
    )
}

// ---------------------------------------------------------------------------
// Asset and tessellation
// ---------------------------------------------------------------------------

#[test]
fn bundled_design_is_a_retained_harp_study() {
    let d = design::design().unwrap();
    assert_eq!(
        d.status, "retained_harp_study",
        "the embedded design asset is still the development placeholder"
    );
    assert_eq!(asset_json()["status"], "retained_harp_study");
}

#[test]
fn asset_validates_and_recomputed_tessellation_matches_stored_rings() {
    let d = design::design().unwrap();
    assert!(matches!(
        d.status.as_str(),
        design::STATUS_RETAINED | design::STATUS_PLACEHOLDER
    ));
    assert_eq!(design::cell_arc_m(), 0.0006245676208333333);
    assert_eq!(design::half_footprint_m(), 500. * 0.0006245676208333333);
    let t = &d.tessellation;
    assert_eq!(t.rings.len(), 866);
    assert_eq!(t.cell_count, 1_188_973);
    assert_eq!(t.full_ring_count, 540);
    let raw = asset_json();
    let stored = &raw["tessellation"];
    let sectors: Vec<usize> = serde_json::from_value(stored["sectors_per_ring"].clone()).unwrap();
    let cells: Vec<usize> = serde_json::from_value(stored["cells_per_ring"].clone()).unwrap();
    assert_eq!(
        t.rings.iter().map(|r| r.sectors).collect::<Vec<_>>(),
        sectors
    );
    assert_eq!(t.rings.iter().map(|r| r.cells).collect::<Vec<_>>(), cells);
    assert_eq!(cells.iter().sum::<usize>(), 1_188_973);
    assert!(t.rings[..540].iter().all(|r| r.cells == r.sectors));
    assert!(t.rings[540].cells < t.rings[540].sectors);
    // Independent count from the contract formulae.
    let a = C0 / 60e9 / 8.;
    let (radius, half) = (0.5, 1000. * a / 2.);
    let mut total = 0usize;
    for r in 0..866 {
        let theta = (r as f64 + 0.5) * a / radius;
        assert!((raw["rings"]["theta_rad"][r].as_f64().unwrap() - theta).abs() < 1e-12);
        let rho = radius * theta.sin();
        let n = ((2. * PI * rho / a + 0.5).floor() as usize).max(1);
        total += (0..n)
            .filter(|&j| {
                let phi = 2. * PI * (j as f64 + 0.5) / n as f64;
                (radius * theta.sin() * phi.cos()).abs() <= half
                    && (radius * theta.sin() * phi.sin()).abs() <= half
            })
            .count();
        let area = 2.
            * PI
            * radius
            * radius
            * ((r as f64 * a / radius).cos() - ((r + 1) as f64 * a / radius).cos())
            / n as f64;
        assert!((t.rings[r].area - area).abs() <= 1e-15 * area);
    }
    assert_eq!(total, 1_188_973);
    // Ring 866 has no cell and lies outside the footprint half width.
    let theta = 866.5 * a / radius;
    assert!(radius * theta.sin() > half);
}

#[test]
fn malformed_assets_are_refused() {
    let raw = asset_json();
    assert!(design::parse_design(&raw.to_string()).is_ok());
    let mutations: Vec<Edit> = vec![
        Box::new(|v| v["schema"] = json!("metahz.lens-radome-harp-design/2")),
        Box::new(|v| v["id"] = json!("other")),
        Box::new(|v| v["status"] = json!("draft")),
        Box::new(|v| v["frequency_Hz"] = json!(61e9)),
        Box::new(|v| v["cap_radius_m"] = json!(0.6)),
        Box::new(|v| v["footprint_cells"] = json!([1000, 999])),
        Box::new(|v| v["tessellation"]["ring_count"] = json!(865)),
        Box::new(|v| v["tessellation"]["cell_count"] = json!(1_188_974)),
        Box::new(|v| {
            v["tessellation"]["cells_per_ring"][865] =
                json!(v["tessellation"]["cells_per_ring"][865].as_u64().unwrap() - 1);
            v["tessellation"]["cells_per_ring"][864] =
                json!(v["tessellation"]["cells_per_ring"][864].as_u64().unwrap() + 1);
        }),
        Box::new(|v| v["tessellation"]["sectors_per_ring"][3] = json!(23)),
        Box::new(|v| v["unit_cell_library"]["delay_rad"][5] = json!(0.0)),
        Box::new(|v| v["unit_cell_library"]["delay_rad"][0] = json!(-0.01)),
        Box::new(|v| {
            let p = v["unit_cell_library"]["principal_level_count"]
                .as_u64()
                .unwrap();
            v["unit_cell_library"]["principal_level_count"] = json!(p - 1);
        }),
        Box::new(|v| v["unit_cell_library"]["principal_level_count"] = json!(1)),
        Box::new(|v| v["unit_cell_library"]["transmission"][3] = json!([1.0])),
        Box::new(|v| v["unit_cell_library"]["airy"] = json!([])),
        Box::new(|v| v["rings"]["focal"]["levels"][7] = json!(87)),
        Box::new(|v| v["rings"]["compensated"]["levels"][7] = json!(-1)),
        Box::new(|v| v["rings"]["compensated"]["coupled_transmission"][0] = json!(["x", 0])),
        Box::new(|v| v["rings"]["target_phase_rad"] = json!([0.0])),
        Box::new(|v| v["zone_curves"] = json!({})),
        Box::new(|v| v["performance"]["improvement_dB"] = json!("high")),
        Box::new(|v| v["limitations"] = json!([1])),
        Box::new(|v| {
            v.as_object_mut().unwrap().remove("unit_cell_library");
        }),
    ];
    for (i, mutate) in mutations.iter().enumerate() {
        let mut v = raw.clone();
        mutate(&mut v);
        assert!(
            design::parse_design(&v.to_string()).is_err(),
            "mutation {i} was admitted"
        );
    }
}

/// An in-memory copy of the asset with one synthetic entry in every display
/// table, so the display-data checks run whatever the bundled tables hold.
/// Software fixture only; the asset file is never edited.
fn asset_with_display_rows() -> Value {
    let mut v = asset_json();
    v["zone_curves"] = json!([{"period_cells":9,"deflection_deg":62.7,"naive_levels":[0,10,20],
        "best_levels":[0,11,22],"naive_power_efficiency":0.52,"best_power_efficiency":0.73}]);
    let rows = json!([{"n":3,"groups":40,"rms_relative_error":0.01,"max_relative_error":0.05}]);
    v["group_study"] = json!({"focal":{"unit_cell_rms_relative_error":0.09,"rows":rows},
        "compensated":{"unit_cell_rms_relative_error":0.08,"rows":rows}});
    v["performance"]["bands"] =
        json!([{"theta_range_deg":[0.0,20.0],"cells":1234,"focal":0.7,"compensated":0.71}]);
    v["performance"]["mesh_check"] = json!({"per_pitch_16_difference":0.001});
    v
}

#[test]
fn display_data_is_type_checked_like_the_page_validator() {
    let raw = asset_with_display_rows();
    design::parse_design(&raw.to_string()).unwrap();
    // The page allows an empty reference and study root; so does the runtime.
    let mut lenient = raw.clone();
    lenient["performance"]["reference"] = json!("");
    lenient["provenance"]["study_root"] = json!("");
    design::parse_design(&lenient.to_string()).unwrap();
    let mutations: Vec<(&str, Edit)> = vec![
        ("zone entry", Box::new(|v| v["zone_curves"][0] = json!(3))),
        (
            "period",
            Box::new(|v| v["zone_curves"][0]["period_cells"] = json!(0)),
        ),
        (
            "period type",
            Box::new(|v| v["zone_curves"][0]["period_cells"] = json!(9.5)),
        ),
        (
            "deflection",
            Box::new(|v| v["zone_curves"][0]["deflection_deg"] = json!(181.0)),
        ),
        (
            "naive level",
            Box::new(|v| v["zone_curves"][0]["naive_levels"][1] = json!(87)),
        ),
        (
            "best levels",
            Box::new(|v| v["zone_curves"][0]["best_levels"] = json!("0,11")),
        ),
        (
            "zone efficiency",
            Box::new(|v| {
                v["zone_curves"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("best_power_efficiency");
            }),
        ),
        (
            "group object",
            Box::new(|v| v["group_study"]["focal"] = json!([])),
        ),
        (
            "group unit-cell error",
            Box::new(|v| v["group_study"]["focal"]["unit_cell_rms_relative_error"] = json!(-0.1)),
        ),
        (
            "group rows",
            Box::new(|v| v["group_study"]["compensated"]["rows"] = json!({})),
        ),
        (
            "group n",
            Box::new(|v| v["group_study"]["focal"]["rows"][0]["n"] = json!(0)),
        ),
        (
            "group count",
            Box::new(|v| v["group_study"]["focal"]["rows"][0]["groups"] = json!(-1)),
        ),
        (
            "group rms",
            Box::new(|v| v["group_study"]["focal"]["rows"][0]["rms_relative_error"] = json!(-1e-9)),
        ),
        (
            "group max",
            Box::new(|v| v["group_study"]["focal"]["rows"][0]["max_relative_error"] = json!(null)),
        ),
        (
            "reference type",
            Box::new(|v| v["performance"]["reference"] = json!(7)),
        ),
        (
            "band range",
            Box::new(|v| v["performance"]["bands"][0]["theta_range_deg"] = json!([0.0])),
        ),
        (
            "band cells",
            Box::new(|v| v["performance"]["bands"][0]["cells"] = json!(1_188_974)),
        ),
        (
            "band focal",
            Box::new(|v| v["performance"]["bands"][0]["focal"] = json!("0.7")),
        ),
        (
            "band compensated",
            Box::new(|v| {
                v["performance"]["bands"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("compensated");
            }),
        ),
        (
            "mesh check",
            Box::new(|v| v["performance"]["mesh_check"] = json!([])),
        ),
        (
            "mesh check absent",
            Box::new(|v| {
                v["performance"]
                    .as_object_mut()
                    .unwrap()
                    .remove("mesh_check");
            }),
        ),
        (
            "solver",
            Box::new(|v| v["provenance"]["solver"] = json!("  ")),
        ),
        ("mesh", Box::new(|v| v["provenance"]["mesh"] = json!(8))),
        (
            "per pitch",
            Box::new(|v| v["provenance"]["mesh"]["per_pitch"] = json!(-8)),
        ),
        (
            "dz",
            Box::new(|v| v["provenance"]["mesh"]["dz_m"] = json!("5e-5")),
        ),
        (
            "study root",
            Box::new(|v| v["provenance"]["study_root"] = json!(null)),
        ),
        (
            "created",
            Box::new(|v| v["provenance"]["created_utc"] = json!("")),
        ),
        (
            "note",
            Box::new(|v| v["provenance"]["notes"] = json!(["ok", ""])),
        ),
        (
            "limitation",
            Box::new(|v| v["limitations"] = json!(["\u{a0}"])),
        ),
        ("revision", Box::new(|v| v["revision_utc"] = json!(" "))),
        (
            "airy difference",
            Box::new(|v| v["unit_cell_library"]["max_abs_difference_from_airy"] = json!(-1.0)),
        ),
        (
            "power closure",
            Box::new(|v| v["unit_cell_library"]["max_abs_power_closure"] = json!(-1.0)),
        ),
        (
            "nesting",
            Box::new(|v| {
                let mut deep = json!(1);
                for _ in 0..12 {
                    deep = json!([deep]);
                }
                v["performance"]["mesh_check"] = json!({"deep":deep});
            }),
        ),
    ];
    for (name, mutate) in &mutations {
        let mut v = raw.clone();
        mutate(&mut v);
        assert!(
            design::parse_design(&v.to_string()).is_err(),
            "display mutation {name} was admitted"
        );
    }
}

#[test]
fn asset_is_pinned_to_the_library_source_target_material_and_realization() {
    let raw = asset_json();
    let mutations: Vec<(&str, Edit)> = vec![
        (
            "source",
            Box::new(|v| v["source_m"] = json!([0.0, 0.0, 0.1])),
        ),
        (
            "target",
            Box::new(|v| v["target_m"] = json!([0.0, 0.0, 2000.0])),
        ),
        (
            "epsilon",
            Box::new(|v| v["material"]["epsilon_r"] = json!(2.6)),
        ),
        (
            "loss tangent",
            Box::new(|v| v["material"]["loss_tangent"] = json!(0.02)),
        ),
        (
            "minimum thickness",
            Box::new(|v| v["realization"]["min_thickness_m"] = json!(0.0005)),
        ),
        (
            "maximum thickness",
            Box::new(|v| v["realization"]["max_thickness_m"] = json!(0.0091)),
        ),
        (
            "thickness step",
            Box::new(|v| v["realization"]["thickness_step_m"] = json!(0.0002)),
        ),
    ];
    for (name, mutate) in &mutations {
        let mut v = raw.clone();
        mutate(&mut v);
        assert!(
            design::parse_design(&v.to_string()).is_err(),
            "asset with a different {name} was admitted"
        );
    }
    // The built-in preset is built from the same constants, so it validates
    // against every asset that parses.
    let d = design::design().unwrap();
    assert_eq!(d.source, design::SOURCE_M);
    assert_eq!(d.target, design::TARGET_M);
    let s = scene();
    assert_eq!(s["material"]["loss_tangent"], json!(d.loss_tangent));
    assert_eq!(s["realization"]["max_thickness_m"], json!(d.max_thickness));
    assert_eq!(s["target_m"], json!(d.target));
}

#[test]
fn integral_float_tokens_are_integers_and_huge_ring_counts_fail_without_overflow() {
    // JSON.parse on the page cannot tell 866 from 866.0, so the runtime accepts both.
    let mut floats = asset_json();
    floats["tessellation"]["ring_count"] = json!(866.0);
    floats["tessellation"]["cell_count"] = json!(1_188_973.0);
    floats["footprint_cells"] = json!([1000.0, 1000.0]);
    floats["unit_cell_library"]["level_count"] = json!(87.0);
    let p = floats["unit_cell_library"]["principal_level_count"]
        .as_u64()
        .unwrap();
    floats["unit_cell_library"]["principal_level_count"] = json!(p as f64);
    for key in ["sectors_per_ring", "cells_per_ring"] {
        let n = floats["tessellation"][key][7].as_u64().unwrap();
        floats["tessellation"][key][7] = json!(n as f64);
    }
    let level = floats["rings"]["focal"]["levels"][3].as_u64().unwrap();
    floats["rings"]["focal"]["levels"][3] = json!(level as f64);
    let text = floats.to_string();
    assert!(text.contains("\"ring_count\":866.0"));
    let d = design::parse_design(&text).unwrap();
    assert_eq!(d.focal.levels[3] as u64, level);
    let mut fractional = asset_json();
    fractional["rings"]["focal"]["levels"][3] = json!(level as f64 + 0.5);
    assert!(design::parse_design(&fractional.to_string()).is_err());
    // Two entries of 2^63 used to overflow the u64 sum in debug builds.
    let mut huge = asset_json();
    for i in [0, 1] {
        huge["tessellation"]["sectors_per_ring"][i] = json!(1u64 << 63);
        huge["tessellation"]["cells_per_ring"][i] = json!(1u64 << 63);
    }
    assert!(design::parse_design(&huge.to_string()).is_err());
    let mut more_cells_than_sectors = asset_json();
    let sectors = more_cells_than_sectors["tessellation"]["sectors_per_ring"][0]
        .as_u64()
        .unwrap();
    more_cells_than_sectors["tessellation"]["cells_per_ring"][0] = json!(sectors + 1);
    assert!(design::parse_design(&more_cells_than_sectors.to_string()).is_err());
}

/// Removes `key` from the object at `path` (a JSON pointer).
fn remove(v: &mut Value, path: &str, key: &str) {
    v.pointer_mut(path)
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove(key);
}

#[test]
fn added_study_fields_are_optional_tolerant_of_new_keys_and_type_checked() {
    let raw = asset_json();
    // The retained asset carries every added field.
    for pointer in [
        "/group_study/focal/rows/0/window_rms_error",
        "/group_study/focal/rows/0/window_unit_cell_rms_error",
        "/group_study/focal/rows/0/windows",
        "/group_study/focal/rows/0/ascent_efficiency",
        "/performance/focal_coupled_efficiency_volume_route",
        "/performance/compensated_coupled_efficiency_volume_route",
        "/performance/scalar_kirchhoff_check/focal_unit_cell_model/target_enhancement_dB",
        "/performance/mesh_check/profiles/long",
        "/performance/ablation/0/profile",
        "/performance/bands_quantity",
        "/provenance/search_mesh/dz_m",
    ] {
        assert!(raw.pointer(pointer).is_some(), "{pointer}");
    }
    design::parse_design(&raw.to_string()).unwrap();
    // Every added field is optional.
    let mut bare = raw.clone();
    for row in bare["group_study"]["focal"]["rows"].as_array_mut().unwrap() {
        for key in [
            "window_rms_error",
            "window_unit_cell_rms_error",
            "windows",
            "ascent_efficiency",
        ] {
            row.as_object_mut().unwrap().remove(key);
        }
    }
    for key in [
        "focal_coupled_efficiency_volume_route",
        "compensated_coupled_efficiency_volume_route",
        "scalar_kirchhoff_check",
        "ablation",
        "bands_quantity",
    ] {
        remove(&mut bare, "/performance", key);
    }
    bare["performance"]["mesh_check"] = json!({});
    remove(&mut bare, "/provenance", "search_mesh");
    design::parse_design(&bare.to_string()).unwrap();
    // Unknown extra keys inside performance, provenance and rows are tolerated.
    let mut extra = raw.clone();
    extra["performance"]["later_display_value"] = json!({"any":[1, "text"]});
    extra["provenance"]["later_note"] = json!("text");
    extra["group_study"]["compensated"]["rows"][0]["later"] = json!(0.5);
    extra["performance"]["scalar_kirchhoff_check"]["focal"]["later"] = json!(true);
    extra["performance"]["mesh_check"]["focal"]["finer"] = json!(0.1);
    extra["performance"]["ablation"][0]["note"] = json!("text");
    design::parse_design(&extra.to_string()).unwrap();
    let mutations: Vec<(&str, Edit)> = vec![
        (
            "window error sign",
            Box::new(|v| v["group_study"]["focal"]["rows"][2]["window_rms_error"] = json!(-0.1)),
        ),
        (
            "window unit-cell error type",
            Box::new(|v| {
                v["group_study"]["focal"]["rows"][2]["window_unit_cell_rms_error"] = json!("0.3")
            }),
        ),
        (
            "windows integer",
            Box::new(|v| v["group_study"]["focal"]["rows"][0]["windows"] = json!(865.5)),
        ),
        (
            "ascent null",
            Box::new(|v| {
                v["group_study"]["compensated"]["rows"][0]["ascent_efficiency"] = json!(null)
            }),
        ),
        (
            "volume route",
            Box::new(|v| v["performance"]["focal_coupled_efficiency_volume_route"] = json!(-0.1)),
        ),
        (
            "kirchhoff object",
            Box::new(|v| v["performance"]["scalar_kirchhoff_check"] = json!([])),
        ),
        (
            "kirchhoff case",
            Box::new(|v| v["performance"]["scalar_kirchhoff_check"]["compensated"] = json!(41.5)),
        ),
        (
            "kirchhoff offsets",
            Box::new(|v| {
                v["performance"]["scalar_kirchhoff_check"]["focal"]["offsets_m"][1] =
                    json!([3.0, 0.0])
            }),
        ),
        (
            "kirchhoff no offsets",
            Box::new(|v| {
                v["performance"]["scalar_kirchhoff_check"]["focal"]["offsets_m"] = json!([]);
                v["performance"]["scalar_kirchhoff_check"]["focal"]["intensity"] = json!([]);
                v["performance"]["scalar_kirchhoff_check"]["focal"]["bare_intensity"] = json!([]);
            }),
        ),
        (
            "kirchhoff intensity length",
            Box::new(|v| {
                v["performance"]["scalar_kirchhoff_check"]["focal"]["intensity"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }),
        ),
        (
            "kirchhoff bare intensity sign",
            Box::new(|v| {
                v["performance"]["scalar_kirchhoff_check"]["compensated"]["bare_intensity"][0] =
                    json!(-1e-7)
            }),
        ),
        (
            "kirchhoff enhancement",
            Box::new(|v| {
                remove(
                    v,
                    "/performance/scalar_kirchhoff_check/focal_unit_cell_model",
                    "target_enhancement_dB",
                )
            }),
        ),
        (
            "mesh check design",
            Box::new(|v| v["performance"]["mesh_check"]["focal"] = json!(0.15)),
        ),
        (
            "mesh check value",
            Box::new(|v| v["performance"]["mesh_check"]["compensated"]["long"] = json!("0.49")),
        ),
        (
            "mesh check profile text",
            Box::new(|v| v["performance"]["mesh_check"]["profiles"]["search"] = json!(" ")),
        ),
        (
            "mesh check profiles",
            Box::new(|v| v["performance"]["mesh_check"]["profiles"] = json!(["search"])),
        ),
        (
            "ablation list",
            Box::new(|v| v["performance"]["ablation"] = json!({})),
        ),
        (
            "ablation design",
            Box::new(|v| v["performance"]["ablation"][1]["design"] = json!("")),
        ),
        (
            "ablation efficiency",
            Box::new(|v| v["performance"]["ablation"][1]["efficiency"] = json!(-0.4)),
        ),
        (
            "ablation profile",
            Box::new(|v| v["performance"]["ablation"][1]["profile"] = json!("fine")),
        ),
        (
            "bands quantity",
            Box::new(|v| v["performance"]["bands_quantity"] = json!(3)),
        ),
        (
            "search mesh object",
            Box::new(|v| v["provenance"]["search_mesh"] = json!(4)),
        ),
        (
            "search mesh pitch",
            Box::new(|v| remove(v, "/provenance/search_mesh", "per_pitch")),
        ),
        (
            "search mesh dz",
            Box::new(|v| v["provenance"]["search_mesh"]["dz_m"] = json!(-1e-4)),
        ),
    ];
    for (name, mutate) in &mutations {
        let mut v = raw.clone();
        mutate(&mut v);
        assert!(
            design::parse_design(&v.to_string()).is_err(),
            "added-field mutation {name} was admitted"
        );
    }
}

// ---------------------------------------------------------------------------
// Level rule
// ---------------------------------------------------------------------------

#[test]
fn level_rule_wraps_and_resolves_ties_to_the_smaller_level() {
    assert_eq!(wrap_phase(PI), PI);
    assert_eq!(wrap_phase(-PI), PI);
    assert_eq!(wrap_phase(0.), 0.);
    assert!((wrap_phase(3. * PI / 2.) + PI / 2.).abs() < 1e-15);
    assert!((wrap_phase(-3. * PI / 2.) - PI / 2.).abs() < 1e-15);
    let delay = [0., 1., 2., 3., 4., 5., 6.5];
    // Exact tie between 0 and 1.
    assert_eq!(level_for_delay(&delay, 6, 0.5), 0);
    assert_eq!(level_for_delay(&delay, 6, 0.75), 1);
    // Wrapped distance: 2 pi - 0.1 is nearest to level 0, not level 5.
    assert_eq!(level_for_delay(&delay, 6, 2. * PI - 0.1), 0);
    assert_eq!(level_for_delay(&delay, 6, 5.2), 5);
    // Only principal levels are candidates: 6.5 (> 2 pi) is never chosen.
    assert_eq!(level_for_delay(&delay, 6, 6.5 - 2. * PI), 0);
    assert_eq!(level_for_delay(&delay, 2, 2.9), 1);
    // A tie through the wrap: delays 0 and pi at D = pi/2 and D = 3 pi/2.
    assert_eq!(level_for_delay(&[0., PI], 2, PI / 2.), 0);
    assert_eq!(level_for_delay(&[0., PI], 2, 3. * PI / 2.), 0);
}

#[test]
fn focal_levels_are_reproduced_from_the_stored_and_recomputed_target_phase() {
    let d = design::design().unwrap();
    for r in 0..866 {
        let stored = d.target_phase[r];
        assert_eq!(
            d.level_for_delay((-stored).rem_euclid(2. * PI)),
            d.focal.levels[r],
            "ring {r}"
        );
        let k = 2. * PI * 60e9 / C0;
        let phase = design::focal_phase(k, 0.5, d.tessellation.rings[r].theta, [0., 0., 3000.]);
        assert!(
            (phase - stored).abs() < 1e-6,
            "ring {r}: {phase} vs {stored}"
        );
        assert_eq!(
            d.level_for_delay((-phase).rem_euclid(2. * PI)),
            d.focal.levels[r]
        );
    }
    assert!(d.focal.levels.iter().all(|&l| l < d.principal_level_count));
}

// ---------------------------------------------------------------------------
// Scene admission
// ---------------------------------------------------------------------------

#[test]
fn default_v2_scene_validates_and_v1_default_is_unchanged() {
    let s = scene();
    assert_eq!(contract::validate_scene(&s).unwrap(), s);
    assert!(contract::is_v2(&s));
    assert_eq!(s["id"], "radome-60ghz-1m-harp-3km");
    assert_eq!(
        s["tessellation"]["cell_arc_m"],
        json!(0.0006245676208333333)
    );
    let v1 = contract::default_scene();
    assert_eq!(v1["schema"], contract::SCHEMA);
    assert!(!contract::is_v2(&v1));
    assert_eq!(contract::validate_scene(&v1).unwrap(), v1);
    // A v2 schema with v1 keys is refused, and vice versa.
    let mut wrong = v1.clone();
    wrong["schema"] = json!(contract::SCHEMA_V2);
    assert!(contract::validate_scene(&wrong).is_err());
    let mut wrong = s.clone();
    wrong["schema"] = json!(contract::SCHEMA);
    assert!(contract::validate_scene(&wrong).is_err());
}

#[test]
fn forbidden_v2_edits_are_rejected() {
    let edits: Vec<(&str, Edit)> = vec![
        ("frequency", Box::new(|s| s["frequency_Hz"] = json!(61e9))),
        (
            "rule",
            Box::new(|s| s["tessellation"]["rule"] = json!("square-grid/1")),
        ),
        (
            "arc",
            Box::new(|s| s["tessellation"]["cell_arc_m"] = json!(0.000625)),
        ),
        (
            "footprint",
            Box::new(|s| s["tessellation"]["footprint_cells"] = json!([1000, 900])),
        ),
        (
            "footprint float",
            Box::new(|s| s["tessellation"]["footprint_cells"] = json!([1000., 1000.])),
        ),
        (
            "rings",
            Box::new(|s| s["tessellation"]["ring_count"] = json!(865)),
        ),
        (
            "cells",
            Box::new(|s| s["tessellation"]["cell_count"] = json!(1_000_000)),
        ),
        ("radius", Box::new(|s| s["cap_radius_m"] = json!(0.6))),
        (
            "epsilon",
            Box::new(|s| s["material"]["epsilon_r"] = json!(2.6)),
        ),
        (
            "loss",
            Box::new(|s| s["material"]["loss_tangent"] = json!(0.01)),
        ),
        (
            "material status",
            Box::new(|s| s["material"]["status"] = json!("measured")),
        ),
        (
            "material reference",
            Box::new(|s| s["material"]["reference_frequency_Hz"] = json!(61e9)),
        ),
        (
            "min thickness",
            Box::new(|s| s["realization"]["min_thickness_m"] = json!(0.0005)),
        ),
        (
            "max thickness",
            Box::new(|s| s["realization"]["max_thickness_m"] = json!(0.008)),
        ),
        (
            "thickness step",
            Box::new(|s| s["realization"]["thickness_step_m"] = json!(0.0002)),
        ),
        ("unknown key", Box::new(|s| s["extra"] = json!(true))),
        (
            "missing key",
            Box::new(|s| {
                s.as_object_mut().unwrap().remove("unit_cell");
            }),
        ),
        (
            "v1 grid key",
            Box::new(|s| s["grid_shape"] = json!([10, 10])),
        ),
        (
            "unit cell model",
            Box::new(|s| s["unit_cell"]["model"] = json!("slab_formula")),
        ),
        (
            "design id",
            Box::new(|s| s["unit_cell"]["design_id"] = json!("other")),
        ),
        (
            "profile",
            Box::new(|s| s["design"]["profile"] = json!("free_form")),
        ),
        (
            "cell response",
            Box::new(|s| s["solver"]["cell_response"] = json!("airy")),
        ),
        (
            "fidelity",
            Box::new(|s| s["solver"]["fidelity"] = json!("full_wave")),
        ),
        (
            "chunk",
            Box::new(|s| s["solver"]["cell_chunk_size"] = json!(128)),
        ),
        (
            "off lattice",
            Box::new(|s| s["design"]["coefficients_rad"] = json!([0.05, 0., 0., 0.])),
        ),
        (
            "out of bounds",
            Box::new(|s| s["design"]["coefficients_rad"] = json!([0., 1.7, 0., 0.])),
        ),
        (
            "first probe",
            Box::new(|s| s["observation"]["offsets_m"] = json!([[1., 0., 0.]])),
        ),
        (
            "target inside cap",
            Box::new(|s| s["target_m"] = json!([0., 0., 1.4])),
        ),
        (
            "compensated moved target",
            Box::new(|s| s["target_m"] = json!([0., 0., 3100.])),
        ),
        (
            "compensated moved source",
            Box::new(|s| s["source_m"] = json!([0., 0., 0.01])),
        ),
        (
            "coupled moved target",
            Box::new(|s| {
                s["design"]["profile"] = json!("focal_formula");
                s["target_m"] = json!([0., 0., 3100.]);
            }),
        ),
        (
            "compensated unit cell moved target",
            Box::new(|s| {
                s["solver"]["cell_response"] = json!("harp_unit_cell");
                s["target_m"] = json!([0., 0., 3100.]);
            }),
        ),
        (
            "optimization mode",
            Box::new(|s| s["optimization"]["mode"] = json!("genetic")),
        ),
    ];
    for (name, edit) in edits {
        let mut s = scene();
        edit(&mut s);
        assert!(contract::validate_scene(&s).is_err(), "{name} was admitted");
    }
    let mut moved = scene();
    moved["target_m"] = json!([0., 0., 3100.]);
    let message = contract::validate_scene(&moved).unwrap_err().message;
    assert!(
        message.contains("focal_formula") && message.contains("harp_unit_cell"),
        "{message}"
    );
}

#[test]
fn focal_formula_with_unit_cell_response_accepts_a_moved_target() {
    let mut s = scene();
    s["design"]["profile"] = json!("focal_formula");
    s["solver"]["cell_response"] = json!("harp_unit_cell");
    s["target_m"] = json!([0., 0., 3100.]);
    assert_eq!(contract::validate_scene(&s).unwrap(), s);
    s["source_m"] = json!([0.1, -0.2, 0.05]);
    s["target_m"] = json!([0.1, -0.2, 2000.]);
    assert!(contract::validate_scene(&s).is_ok());
    // The other two allowed combinations at the retained source/target.
    for (profile, response) in [
        ("focal_formula", "harp_coupled_strip"),
        ("coupling_compensated", "harp_unit_cell"),
        ("focal_formula", "harp_unit_cell"),
    ] {
        let mut s = scene();
        s["design"]["profile"] = json!(profile);
        s["solver"]["cell_response"] = json!(response);
        assert!(contract::validate_scene(&s).is_ok(), "{profile}/{response}");
    }
}

// ---------------------------------------------------------------------------
// Independent straightforward double loop (rings x sectors)
// ---------------------------------------------------------------------------

/// Independent level rule: wrapped distance via atan2, first minimum wins.
fn independent_level(delay: &[f64], principal: usize, d: f64) -> usize {
    let mut best = (f64::INFINITY, 0);
    for (l, value) in delay.iter().enumerate().take(principal) {
        let x = value - d;
        let e = x.sin().atan2(x.cos()).abs();
        if e < best.0 {
            best = (e, l);
        }
    }
    best.1
}
fn pairs(v: &Value) -> Vec<C> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| C::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
        .collect()
}
/// Direct sum of contract section 5 written without the library: returns the
/// field at every probe and the area-weighted mean |t|^2.
fn independent_fields(s: &Value, control: &str, coefficients: [f64; 4]) -> (Vec<C>, f64) {
    let asset = asset_json();
    let lib = &asset["unit_cell_library"];
    let transmission = pairs(&lib["transmission"]);
    let delay: Vec<f64> = serde_json::from_value(lib["delay_rad"].clone()).unwrap();
    let principal = lib["principal_level_count"].as_u64().unwrap() as usize;
    let compensated = s["design"]["profile"] == "coupling_compensated";
    let coupled = s["solver"]["cell_response"] == "harp_coupled_strip";
    let profile = &asset["rings"][if compensated { "compensated" } else { "focal" }];
    let stored: Vec<usize> = serde_json::from_value(profile["levels"].clone()).unwrap();
    let coupled_t = pairs(&profile["coupled_transmission"]);
    let v = |key: &str| -> [f64; 3] { serde_json::from_value(s[key].clone()).unwrap() };
    let (source, target) = (v("source_m"), v("target_m"));
    let tr = [
        target[0] - source[0],
        target[1] - source[1],
        target[2] - source[2],
    ];
    let offsets: Vec<[f64; 3]> =
        serde_json::from_value(s["observation"]["offsets_m"].clone()).unwrap();
    let observers: Vec<[f64; 3]> = offsets
        .iter()
        .map(|o| [tr[0] + o[0], tr[1] + o[1], tr[2] + o[2]])
        .collect();
    let lambda = C0 / 60e9;
    let a = lambda / 8.;
    let k = 2. * PI / lambda;
    let radius = 0.5;
    let half = 500. * a;
    let corner2 = 2. * half * half;
    let e = |phase: f64| C::new(0., -phase).exp();
    let incident = e(k * radius) / radius;
    let mut fields: Vec<C> = observers
        .iter()
        .map(|p| {
            let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            e(k * d) / d
        })
        .collect();
    let (mut power, mut area_total) = (0., 0.);
    let mut cells = 0usize;
    let mut r = 0usize;
    loop {
        let theta = (r as f64 + 0.5) * a / radius;
        let rho = radius * theta.sin();
        let n = ((2. * PI * rho / a + 0.5).floor() as usize).max(1);
        let area = 2.
            * PI
            * radius.powi(2)
            * ((r as f64 * a / radius).cos() - ((r as f64 + 1.) * a / radius).cos())
            / n as f64;
        let base = if compensated {
            // The terminating ring (index 866) has no cell and no stored level.
            stored.get(r).copied().unwrap_or(0)
        } else {
            let qr = [radius * theta.sin(), 0., radius * theta.cos()];
            let dist =
                ((tr[0] - qr[0]).powi(2) + (tr[1] - qr[1]).powi(2) + (tr[2] - qr[2]).powi(2))
                    .sqrt();
            let norm_t = (tr[0].powi(2) + tr[1].powi(2) + tr[2].powi(2)).sqrt();
            let phi_t = k * (radius + dist - norm_t);
            independent_level(&delay, principal, (-phi_t).rem_euclid(2. * PI))
        };
        let reference = if base < principal {
            base
        } else {
            independent_level(&delay, principal, delay[base].rem_euclid(2. * PI))
        };
        let mut ring_cells = 0;
        for j in 0..n {
            let phi = 2. * PI * (j as f64 + 0.5) / n as f64;
            let q = [
                radius * theta.sin() * phi.cos(),
                radius * theta.sin() * phi.sin(),
                radius * theta.cos(),
            ];
            if q[0].abs() > half || q[1].abs() > half {
                continue;
            }
            ring_cells += 1;
            let t = if control == "uniform" {
                transmission[0]
            } else {
                let (x, y) = (q[0], q[1]);
                let rho2 = (x * x + y * y) / corner2;
                let c = coefficients;
                let dphi =
                    c[0] + c[1] * rho2 + c[2] * rho2 * rho2 + c[3] * (x * x - y * y) / corner2;
                let level = if dphi == 0. {
                    base
                } else {
                    independent_level(
                        &delay,
                        principal,
                        (delay[reference] - dphi).rem_euclid(2. * PI),
                    )
                };
                if coupled {
                    transmission[level] * (coupled_t[r] / transmission[stored[r]])
                } else {
                    transmission[level]
                }
            };
            power += t.norm_sqr() * area;
            area_total += area;
            for (p, f) in observers.iter().zip(fields.iter_mut()) {
                let vv = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                let d = (vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2]).sqrt();
                let cosine = (vv[0] * q[0] + vv[1] * q[1] + vv[2] * q[2]) / (d * radius);
                let kernel = e(k * d) / (4. * PI * d)
                    * ((C::new(1. / radius, k)) + C::new(1. / d, k) * cosine);
                *f += kernel * (t - 1.) * incident * area;
            }
        }
        if ring_cells == 0 && rho > half {
            break;
        }
        cells += ring_cells;
        r += 1;
    }
    assert_eq!(cells, 1_188_973);
    (fields, power / area_total)
}
fn small_probe_scene(mut s: Value) -> Value {
    s["observation"]["offsets_m"] = json!([[0., 0., 0.], [3., 0., 0.]]);
    s
}
fn assert_close(actual: C, expected: C, scale: f64, what: &str) {
    assert!(
        (actual - expected).norm() <= 1e-9 * scale,
        "{what}: {actual} vs {expected} (scale {scale})"
    );
}
fn compare_with_independent(s: &Value, control: &str, coefficients: [f64; 4]) -> Value {
    let candidate =
        radome::compile_candidate(s, Some(&coefficients), control, "independent-check").unwrap();
    let result = eval(s, Some(&candidate), true);
    let (expected, power) = independent_fields(s, control, coefficients);
    for (i, e) in expected.iter().enumerate() {
        let bare = field(&result, "bare", i);
        let lens = field(&result, "lens", i);
        assert_close(
            lens,
            *e,
            e.norm().max(bare.norm()),
            &format!("{control} probe {i}"),
        );
    }
    let fraction = result["metrics"]["local_slab_transmission_fraction"]
        .as_f64()
        .unwrap();
    assert!((fraction - power).abs() <= 1e-12, "{fraction} vs {power}");
    result
}

#[test]
fn zero_coefficient_coupled_design_uses_exactly_the_coupled_ring_transmission() {
    let d = design::design().unwrap();
    let s = small_probe_scene(scene());
    let result = compare_with_independent(&s, "design", [0.; 4]);
    // Through the exact per-cell values: the preview at zero coefficients reports
    // the stored compensated levels, and the transmission fraction equals the
    // area-weighted mean of |coupled_transmission[r]|^2.
    // Summed cell by cell in ring order, as the evaluator streams them, so the
    // comparison is not blurred by a different floating-point summation order.
    let t = &d.tessellation;
    let (mut p, mut a) = (0., 0.);
    for ring in &t.rings {
        for _ in 0..ring.cells {
            p += d.compensated.coupled_transmission[ring.index].norm_sqr() * ring.area;
            a += ring.area;
        }
    }
    let fraction = result["metrics"]["local_slab_transmission_fraction"]
        .as_f64()
        .unwrap();
    assert!((fraction - p / a).abs() <= 1e-12, "{fraction} vs {}", p / a);
    for (i, ring) in result["geometry_preview"]["ring_indices"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let r = ring.as_u64().unwrap() as usize;
        assert_eq!(
            result["geometry_preview"]["thickness_m"][i]
                .as_f64()
                .unwrap(),
            d.thickness(d.compensated.levels[r])
        );
    }
}

#[test]
fn focal_unit_cell_design_with_moved_target_and_coefficients_matches_independent_loop() {
    let mut s = small_probe_scene(scene());
    s["design"]["profile"] = json!("focal_formula");
    s["solver"]["cell_response"] = json!("harp_unit_cell");
    s["target_m"] = json!([0., 0., 3100.]);
    compare_with_independent(&s, "design", [0.0, 0.0, 0.0, 0.0]);
    compare_with_independent(&s, "design", [0.3, -0.2, 0.4, 0.1]);
}

#[test]
fn coupled_response_with_nonzero_coefficients_and_uniform_control_match_independent_loop() {
    let s = small_probe_scene(scene());
    let changed = compare_with_independent(&s, "design", [-1.2, 0.5, -0.3, 0.2]);
    let uniform = compare_with_independent(&s, "uniform", [0.; 4]);
    let d = design::design().unwrap();
    assert!(
        (uniform["metrics"]["local_slab_transmission_fraction"]
            .as_f64()
            .unwrap()
            - d.transmission[0].norm_sqr())
        .abs()
            < 1e-9
    );
    assert!(
        uniform["geometry_preview"]["thickness_m"]
            .as_array()
            .unwrap()
            .iter()
            .all(|t| t.as_f64() == Some(0.0004))
    );
    assert_ne!(
        changed["observation"]["lens"],
        uniform["observation"]["lens"]
    );
    let mut s = small_probe_scene(scene());
    s["design"]["profile"] = json!("focal_formula");
    compare_with_independent(&s, "design", [0.; 4]);
    compare_with_independent(&s, "design", [0.7, 0., 0., -0.4]);
    s["solver"]["cell_response"] = json!("harp_unit_cell");
    compare_with_independent(&s, "design", [0.; 4]);
}

#[test]
fn nonzero_coefficient_changes_levels_as_specified() {
    let d = design::design().unwrap();
    let s = scene();
    let half = design::half_footprint_m();
    let corner2 = 2. * half * half;
    let values = [0.5, -0.3, 0.2, 0.6];
    let candidate = radome::compile_candidate(&s, Some(&values), "design", "levels").unwrap();
    let zero = radome::compile_candidate(&s, None, "design", "zero").unwrap();
    let points: Vec<[f64; 3]> = d
        .tessellation
        .rings
        .iter()
        .step_by(37)
        .map(|r| {
            (0..r.sectors)
                .map(|j| r.sector(j, half))
                .find(|(_, inside)| *inside)
                .unwrap()
                .0
        })
        .collect();
    let changed = radome::heights(&s, &candidate, &points).unwrap();
    let baseline = radome::heights(&s, &zero, &points).unwrap();
    let mut differences = 0;
    for (i, q) in points.iter().enumerate() {
        let ring = i * 37;
        assert_eq!(baseline[i], d.thickness(d.compensated.levels[ring]));
        let rho2 = (q[0] * q[0] + q[1] * q[1]) / corner2;
        let dphi = values[0]
            + values[1] * rho2
            + values[2] * rho2 * rho2
            + values[3] * (q[0] * q[0] - q[1] * q[1]) / corner2;
        let b = d.compensated.levels[ring];
        let reference = if b < d.principal_level_count {
            b
        } else {
            independent_level(
                &d.delay,
                d.principal_level_count,
                d.delay[b].rem_euclid(2. * PI),
            )
        };
        let level = independent_level(
            &d.delay,
            d.principal_level_count,
            (d.delay[reference] - dphi).rem_euclid(2. * PI),
        );
        assert_eq!(changed[i], d.thickness(level), "ring {ring}");
        differences += usize::from(changed[i] != baseline[i]);
    }
    assert!(differences > 0);
}

// ---------------------------------------------------------------------------
// Controls, result layout, determinism, cancellation
// ---------------------------------------------------------------------------

#[test]
fn bare_control_is_the_closed_form_point_source() {
    let s = scene();
    let c = radome::compile_candidate(&s, None, "bare", "bare").unwrap();
    let r = eval(&s, Some(&c), true);
    let k = 2. * PI * 60e9 / C0;
    let offsets: Vec<[f64; 3]> =
        serde_json::from_value(s["observation"]["offsets_m"].clone()).unwrap();
    for (i, o) in offsets.iter().enumerate() {
        let p = [o[0], o[1], 3000. + o[2]];
        let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let expected = C::new(0., -k * d).exp() / d;
        assert_close(field(&r, "lens", i), expected, expected.norm(), "bare");
        assert_eq!(field(&r, "lens", i), field(&r, "bare", i));
    }
    assert_eq!(r["evaluation"]["evaluated_cell_count"], 0);
    assert_eq!(r["evaluation"]["full_grid_evaluated"], false);
    assert_eq!(
        r["evaluation"]["baseline_shortcut"],
        "exact bare point source; no lens integral"
    );
    assert_eq!(r["metrics"]["target_enhancement_dB"], 0.);
    assert!(
        r["geometry_preview"]["thickness_m"]
            .as_array()
            .unwrap()
            .iter()
            .all(|t| t == 0.)
    );
}

#[test]
fn full_evaluation_block_layout_and_determinism() {
    let s = scene();
    let started = std::time::Instant::now();
    let mut events = Vec::new();
    let first = radome::evaluate(
        &s,
        None,
        "radome-candidate-0123456789ab",
        true,
        &mut no_cancel(),
        &mut |v| events.push(v),
    )
    .unwrap();
    let seconds = started.elapsed().as_secs_f64();
    println!(
        "full v2 evaluation, 7 probes: {seconds:.3} s; evaluation {}",
        first["evaluation"]
    );
    let second = eval(&s, None, true);
    assert_eq!(first["observation"], second["observation"]);
    assert_eq!(first["metrics"], second["metrics"]);
    assert_eq!(first["geometry_preview"], second["geometry_preview"]);
    let d = design::design().unwrap();
    let e = &first["evaluation"];
    assert_eq!(first["schema"], contract::RESULT_SCHEMA_V2);
    assert_eq!(first["candidate"]["schema"], contract::CANDIDATE_SCHEMA_V2);
    assert_eq!(
        first["candidate"]["representation"],
        "harp_cell_table_ring_levels"
    );
    assert_eq!(first["candidate"]["id"], "radome-candidate-0123456789ab");
    assert_eq!(e["physical_cell_count"], 1_188_973);
    assert_eq!(e["evaluated_cell_count"], 1_188_973);
    assert_eq!(e["probe_count"], 7);
    assert_eq!(e["surface_rule"], "one_midpoint_per_ring_sector");
    assert_eq!(e["full_grid_evaluated"], true);
    assert_eq!(e["full_wave"], false);
    assert_eq!(e["complex_dtype"], "complex128");
    assert_eq!(e["max_cell_chunk"], 65536);
    assert_eq!(e["baseline_shortcut"], Value::Null);
    assert_eq!(e["design_id"], "radome-60ghz-1m-harp-v1");
    assert_eq!(e["design_revision_utc"], d.revision_utc.as_str());
    assert_eq!(e["design_status"], d.status.as_str());
    assert_eq!(e["design_profile"], "coupling_compensated");
    assert_eq!(e["cell_response"], "harp_coupled_strip");
    assert_eq!(e["ring_count"], 866);
    for key in [
        "elapsed_seconds",
        "geometry_wall_seconds",
        "probe_wall_seconds",
    ] {
        assert!(e[key].as_f64().unwrap() >= 0.);
    }
    assert_eq!(
        first["provenance"]["model"],
        "source-centered-spherical-cap-kirchhoff-harp-cell-table-v2"
    );
    assert_eq!(first["provenance"]["scientific_validation"], false);
    assert_eq!(first["provenance"]["calibrated"], false);
    let limitations: Vec<String> = serde_json::from_value(first["limitations"].clone()).unwrap();
    assert_eq!(limitations.len(), if d.is_retained() { 10 } else { 11 });
    assert!(
        limitations
            .iter()
            .any(|l| l.contains("azimuthally symmetric") && l.contains("displaced laterally"))
    );
    assert_eq!(
        limitations.iter().any(|l| l.contains("placeholder")),
        !d.is_retained()
    );
    let intensity = first["metrics"]["target_intensity"].as_f64().unwrap();
    let lens = field(&first, "lens", 0);
    assert_eq!(intensity, lens.norm_sqr());
    let last = events.last().unwrap();
    assert_eq!(last["cells_completed"], 1_188_973);
    assert_eq!(last["total_cells"], 1_188_973);
    // Chunking does not change the cell set and the streaming order is fixed.
    let mut small_chunks = s.clone();
    small_chunks["solver"]["cell_chunk_size"] = json!(4096);
    let chunked = eval(&small_chunks, None, false);
    let target_only = eval(&s, None, false);
    assert_eq!(chunked["evaluation"]["evaluated_cell_count"], 1_188_973);
    assert_close(
        field(&chunked, "lens", 0),
        field(&target_only, "lens", 0),
        field(&target_only, "lens", 0).norm(),
        "chunking",
    );
    assert_eq!(field(&target_only, "lens", 0), lens);
}

#[test]
fn cancellation_and_wall_time_return_the_interruption_error() {
    let s = scene();
    let mut calls = 0;
    let error = radome::evaluate(
        &s,
        None,
        "cancelled",
        true,
        &mut || {
            calls += 1;
            if calls > 3 {
                Err(ApiError::new(ErrorCode::Cancelled, "test cancellation"))
            } else {
                Ok(())
            }
        },
        &mut |_| {},
    )
    .unwrap_err();
    assert!(matches!(error.code, ErrorCode::Cancelled));
    assert_eq!(error.message, "test cancellation");
    // Cancellation after positive progress (between chunks) also stops the run.
    let mut chunked = s.clone();
    chunked["solver"]["cell_chunk_size"] = json!(4096);
    let progressed = std::cell::Cell::new(0u64);
    let error = radome::evaluate(
        &chunked,
        None,
        "late",
        true,
        &mut || {
            if progressed.get() > 0 {
                Err(ApiError::new(ErrorCode::Cancelled, "after progress"))
            } else {
                Ok(())
            }
        },
        &mut |v| progressed.set(v["cells_completed"].as_u64().unwrap()),
    )
    .unwrap_err();
    assert!(matches!(error.code, ErrorCode::Cancelled));
    assert!(progressed.get() > 0 && progressed.get() < 1_188_973);
}

#[test]
fn geometry_preview_shape_and_value_ranges() {
    let d = design::design().unwrap();
    let s = scene();
    let half = design::half_footprint_m();
    let c =
        radome::compile_candidate(&s, Some(&[0.4, 0.3, -0.2, 0.1]), "design", "preview").unwrap();
    let p = radome::geometry_preview(&s, &c).unwrap();
    assert_eq!(p["sample_grid_shape"], json!([33, 33]));
    let points = p["points_m"].as_array().unwrap();
    let thickness = p["thickness_m"].as_array().unwrap();
    let rings = p["ring_indices"].as_array().unwrap();
    assert_eq!(
        (points.len(), thickness.len(), rings.len()),
        (1089, 1089, 1089)
    );
    assert!(p.get("cell_indices").is_none());
    for i in 0..1089 {
        let (ix, iy) = (i % 33, i / 33);
        let x = -half + 2. * half * ix as f64 / 32.;
        let y = -half + 2. * half * iy as f64 / 32.;
        let q: [f64; 3] = serde_json::from_value(points[i].clone()).unwrap();
        assert!((q[0] - x).abs() < 1e-15 && (q[1] - y).abs() < 1e-15);
        assert!((q[0] * q[0] + q[1] * q[1] + q[2] * q[2] - 0.25).abs() < 1e-12);
        assert!(q[2] > 0. && q[2] <= 0.5);
        let ring = rings[i].as_u64().unwrap() as usize;
        assert!(ring < 866);
        let expected = ((x * x + y * y).sqrt() / 0.5).asin() * 0.5 / design::cell_arc_m();
        assert_eq!(ring, (expected.floor() as usize).min(865));
        let t = thickness[i].as_f64().unwrap();
        assert!((0.0004..=0.009 + 1e-12).contains(&t));
        let level = ((t - d.min_thickness) / d.thickness_step).round();
        assert!((d.thickness(level as usize) - t).abs() < 1e-15);
    }
    let corner: [f64; 3] = serde_json::from_value(points[0].clone()).unwrap();
    assert!((corner[2] - (0.25f64 - 2. * half * half).sqrt()).abs() < 1e-15);
    assert_eq!(rings[0], 865);
    assert_eq!(rings[16 * 33 + 16], 0);
    assert_eq!(points[16 * 33 + 16], json!([0., 0., 0.5]));
}

#[test]
fn cell_geometry_follows_ring_order() {
    let d = design::design().unwrap();
    let s = scene();
    let q = radome::cell_geometry(&s, &[3, 0, 1_188_972, 12]).unwrap();
    let all: Vec<_> = design::Cells::new(&d.tessellation).collect();
    assert_eq!(all.len(), 1_188_973);
    assert_eq!(q, vec![all[3].1, all[0].1, all[1_188_972].1, all[12].1]);
    assert_eq!(all[0].0, 0);
    assert_eq!(all[3].0, 1);
    assert_eq!(all[1_188_972].0, 865);
    assert!(radome::cell_geometry(&s, &[1_188_973]).is_err());
}

// ---------------------------------------------------------------------------
// Result admission and ADO
// ---------------------------------------------------------------------------

fn admitted(mut r: Value, action: &str) -> Value {
    r["run_id"] = json!("run-v2");
    r["requested_solver"] = json!("analytical");
    r["action"] = json!(action);
    r["search_mode"] = json!("ado");
    r["artifacts"] = json!(radome_result::artifacts(action));
    r
}

#[test]
fn v2_results_are_admitted_and_bound_to_the_design_asset() {
    let s = small_probe_scene(scene());
    let r = admitted(eval(&s, None, true), "evaluate");
    radome_result::validate_result(&r, Some("run-v2"), Some(&s)).unwrap();
    let tamper: Vec<Edit> = vec![
        Box::new(|r| r["evaluation"]["design_status"] = json!("other")),
        Box::new(|r| r["evaluation"]["design_revision_utc"] = json!("2000-01-01T00:00:00.000Z")),
        Box::new(|r| r["evaluation"]["design_profile"] = json!("focal_formula")),
        Box::new(|r| r["evaluation"]["cell_response"] = json!("harp_unit_cell")),
        Box::new(|r| r["evaluation"]["ring_count"] = json!(865)),
        Box::new(|r| r["evaluation"]["surface_rule"] = json!("one_midpoint_per_logical_cell")),
        Box::new(|r| r["evaluation"]["physical_cell_count"] = json!(100_000_000u64)),
        Box::new(|r| r["schema"] = json!(contract::RESULT_SCHEMA)),
        Box::new(|r| r["candidate"]["schema"] = json!(contract::CANDIDATE_SCHEMA)),
        Box::new(|r| {
            r["candidate"]["representation"] = json!("quantized_spherical_cap_height_function")
        }),
        Box::new(|r| r["limitations"][0] = json!("changed")),
        Box::new(|r| {
            r["provenance"]["model"] =
                json!("source-centered-spherical-cap-kirchhoff-local-slab-v1")
        }),
        Box::new(|r| r["geometry_preview"]["thickness_m"][0] = json!(0.0091)),
    ];
    for (i, edit) in tamper.iter().enumerate() {
        let mut bad = r.clone();
        edit(&mut bad);
        assert!(
            radome_result::validate_result(&bad, Some("run-v2"), Some(&s)).is_err(),
            "tamper {i} admitted"
        );
    }
}

#[derive(Default)]
struct Owner {
    proposals: VecDeque<Value>,
    checkpoints: Vec<(Value, Value)>,
}
impl Hooks for Owner {
    fn elapsed_seconds(&self) -> f64 {
        0.
    }
    fn check(&mut self) -> Result<(), ApiError> {
        Ok(())
    }
    fn progress(&mut self, _: &Value) -> Result<(), ApiError> {
        Ok(())
    }
    fn retain(&mut self, _: &Value) -> Result<(), ApiError> {
        Ok(())
    }
    fn checkpoint(&mut self, v: &Value, s: &Value) -> Result<(), ApiError> {
        self.checkpoints.push((v.clone(), s.clone()));
        Ok(())
    }
    fn propose(&mut self, request: &Value) -> Result<(Value, Value), ApiError> {
        assert_eq!(request["prompt_profile"], "radome_phase_v1");
        Ok((
            self.proposals
                .pop_front()
                .ok_or_else(|| ApiError::invalid("No further fixture proposal"))?,
            json!({"fixture":true}),
        ))
    }
}

#[test]
fn ado_search_runs_on_the_v2_scene_and_its_result_and_checkpoint_are_admitted() {
    let mut s = small_probe_scene(scene());
    s["optimization"]["max_evaluations"] = json!(5);
    let mut h = Owner {
        proposals: VecDeque::from([json!({"values":[0.1,0.,0.,0.]})]),
        ..Owner::default()
    };
    let r = radome_search::optimize(&s, "fixture", "v2-run", &mut h).unwrap();
    let kinds: Vec<_> = r["search"]["trace"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["kind"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        kinds,
        [
            "no_lens",
            "uniform_control",
            "initialization",
            "ado_proposal",
            "fresh_final"
        ]
    );
    assert_eq!(r["schema"], contract::RESULT_SCHEMA_V2);
    assert_eq!(r["evaluation"]["probe_count"], 2);
    assert_eq!(r["evaluation"]["evaluated_cell_count"], 1_188_973);
    let r = admitted(r, "optimize");
    radome_result::validate_result(&r, Some("run-v2"), Some(&s)).unwrap();
    let (best, search) = h.checkpoints.last().unwrap().clone();
    let mut best = best;
    best["run_id"] = json!("run-v2");
    best["artifacts"] = json!([]);
    let checkpoint = json!({"schema":"metahz.lens-radome-checkpoint/v1","run_id":"run-v2","candidate_id":best["candidate_id"],
        "source_scene":s,"best_result":best,"search":search,"complete":false});
    radome_result::validate_checkpoint(&checkpoint, "run-v2", &s).unwrap();
    let mut bad = checkpoint.clone();
    bad["best_result"]["evaluation"]["design_status"] = json!("other");
    assert!(radome_result::validate_checkpoint(&bad, "run-v2", &s).is_err());
}

// ---------------------------------------------------------------------------
// Retained asset: stored levels above the principal range, Kirchhoff cross-check
// ---------------------------------------------------------------------------

#[test]
fn compensated_levels_above_the_principal_range_use_the_nearest_principal_reference() {
    let d = design::design().unwrap();
    let p = d.principal_level_count;
    let above: Vec<usize> = (0..866).filter(|&r| d.compensated.levels[r] >= p).collect();
    if !d.is_retained() {
        return;
    }
    // The retained study stores 14 rings at or above the principal range.
    assert_eq!(above.len(), 14, "{above:?}");
    let s = scene();
    let half = design::half_footprint_m();
    let corner2 = 2. * half * half;
    let points: Vec<[f64; 3]> = above
        .iter()
        .map(|&r| {
            let ring = &d.tessellation.rings[r];
            (0..ring.sectors)
                .map(|j| ring.sector(j, half))
                .find(|(_, inside)| *inside)
                .unwrap()
                .0
        })
        .collect();
    let zero = radome::compile_candidate(&s, None, "design", "zero").unwrap();
    // Zero coefficients keep the stored level, also above the principal range.
    for (i, h) in radome::heights(&s, &zero, &points)
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(*h, d.thickness(d.compensated.levels[above[i]]));
    }
    for values in [[0.1, 0., 0., 0.], [-0.1, 0., 0., 0.], [0.3, -0.2, 0.4, 0.1]] {
        let c = radome::compile_candidate(&s, Some(&values), "design", "above").unwrap();
        let heights = radome::heights(&s, &c, &points).unwrap();
        for (i, q) in points.iter().enumerate() {
            let b = d.compensated.levels[above[i]];
            // Contract section 5 step 3: the principal level nearest in wrapped delay.
            let reference = (0..p)
                .min_by(|&x, &y| {
                    let ex = (d.delay[x] - d.delay[b])
                        .sin()
                        .atan2((d.delay[x] - d.delay[b]).cos())
                        .abs();
                    let ey = (d.delay[y] - d.delay[b])
                        .sin()
                        .atan2((d.delay[y] - d.delay[b]).cos())
                        .abs();
                    ex.total_cmp(&ey)
                })
                .unwrap();
            assert!(reference < p);
            let rho2 = (q[0] * q[0] + q[1] * q[1]) / corner2;
            let dphi = values[0]
                + values[1] * rho2
                + values[2] * rho2 * rho2
                + values[3] * (q[0] * q[0] - q[1] * q[1]) / corner2;
            let level =
                independent_level(&d.delay, p, (d.delay[reference] - dphi).rem_euclid(2. * PI));
            assert!(level < p);
            assert_eq!(
                heights[i],
                d.thickness(level),
                "ring {} values {values:?}",
                above[i]
            );
        }
    }
}

/// The asset's `performance.scalar_kirchhoff_check` was computed by the study's
/// Python driver; the runtime's own Kirchhoff sum over all 1,188,973 cells is an
/// independent implementation of the same model and must agree at the target.
#[test]
fn runtime_kirchhoff_target_enhancement_matches_the_study_driver() {
    let raw = asset_json();
    let check = &raw["performance"]["scalar_kirchhoff_check"];
    if !design::design().unwrap().is_retained() || check.is_null() {
        return;
    }
    for (case, profile, response) in [
        ("compensated", "coupling_compensated", "harp_coupled_strip"),
        ("focal", "focal_formula", "harp_coupled_strip"),
        ("focal_unit_cell_model", "focal_formula", "harp_unit_cell"),
    ] {
        let mut s = scene();
        s["design"]["profile"] = json!(profile);
        s["solver"]["cell_response"] = json!(response);
        s["observation"]["offsets_m"] = check[case]["offsets_m"].clone();
        let r = eval(&s, None, true);
        let ours = r["metrics"]["target_enhancement_dB"].as_f64().unwrap();
        let recorded = check[case]["target_enhancement_dB"].as_f64().unwrap();
        let intensities: Vec<f64> = (0..check[case]["intensity"].as_array().unwrap().len())
            .map(|i| field(&r, "lens", i).norm_sqr())
            .collect();
        println!(
            "kirchhoff {case} ({profile} + {response}): runtime {ours} dB, asset {recorded} dB, difference {:e} dB; runtime intensities {intensities:?}, asset {}",
            ours - recorded,
            check[case]["intensity"]
        );
        assert!(
            (ours - recorded).abs() <= 0.05,
            "{case}: runtime {ours} dB vs asset {recorded} dB"
        );
    }
}
