//! HARP-054: admission and planning of the body-loaded MetaRayBan scene (head,
//! finger and antenna on one three-tier mesh), the enclosure of the radiation
//! surfaces, and the per-material split of the dielectric power output.
//!
//! The fixture is the phase 1 scene builder's own output
//! (`site/lib/antenna-body-loading.ts`, default geometry and tiers) stored as
//! the delta against the released preset: axes, the two tissue materials and
//! the head and finger boxes as axis-line indices. Nothing here propagates a
//! field; these are structural checks, not solver or accuracy evidence.
use metaclaw_harp::{
    near_to_far::{self, Complex64, SceneBounds},
    physical::{Material, PhysicalAssemblyPlan, Solid},
    scene::ScenePlan,
};
use serde_json::{Value, json};

const PRESET: &str = include_str!("../../metaclaw-studio/src/antenna_presets/metarayban.json");
const FIXTURE: &str = include_str!("fixtures/scene_body_loading/metarayban_head_finger.json");
/// The temple-leg sweat film the same builder writes with `sweat: 'heavy'`
/// (default film): its material and its boxes as line indices of `FIXTURE`'s axes.
const SWEAT_FIXTURE: &str = include_str!("fixtures/scene_body_loading/metarayban_sweat_film.json");

/// 12,318,312 cells before the far-field clearance was built into the mesh.
const CELLS: [usize; 3] = [336, 166, 287];

#[derive(Clone, Copy, PartialEq)]
enum Finger {
    None,
    Touching,
    Farthest,
}

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).unwrap()
}

/// The scene `bodyLoadedScene(preset, {head, finger_distance_mm})` writes.
fn body_scene(head: bool, finger: Finger) -> Value {
    let mut scene: Value = serde_json::from_str(PRESET).unwrap();
    let fixture = fixture();
    let axes: Vec<Vec<f64>> = ["x", "y", "z"]
        .iter()
        .map(|a| serde_json::from_value(fixture["axes_m"][a].clone()).unwrap())
        .collect();
    scene["mesh"]["axes_m"] = fixture["axes_m"].clone();
    let mut add = |key: &str, prefix: &str, material: usize| {
        let boxes: Vec<[usize; 6]> = serde_json::from_value(fixture[key].clone()).unwrap();
        scene["materials"]
            .as_array_mut()
            .unwrap()
            .push(fixture["materials"][material].clone());
        let id = fixture["materials"][material]["id"].clone();
        for (i, b) in boxes.iter().enumerate() {
            let bounds: Vec<f64> = (0..6).map(|k| axes[k / 2][b[k]]).collect();
            scene["dielectrics"].as_array_mut().unwrap().push(
                json!({"id": format!("{prefix}-{i}"), "material_id": id, "bounds_m": bounds}),
            );
        }
        boxes.len()
    };
    if head {
        assert_eq!(add("head_boxes", "head", 0), 2451);
    }
    match finger {
        Finger::None => {}
        Finger::Touching => assert_eq!(add("finger_boxes_d0", "finger", 1), 275),
        Finger::Farthest => {
            add("finger_boxes_d50", "finger", 1);
        }
    }
    scene
}

fn axes_of(scene: &Value) -> [Vec<f64>; 3] {
    near_to_far::scene_axes(scene).unwrap()
}

fn steps(axis: &[f64], lo: f64, hi: f64) -> Vec<f64> {
    axis.windows(2)
        .filter(|w| w[0] >= lo - 1e-12 && w[1] <= hi + 1e-12)
        .map(|w| w[1] - w[0])
        .collect()
}

fn bounds_of(scene: &Value, material: &str) -> [f64; 6] {
    let mut out = [f64::INFINITY, f64::NEG_INFINITY].repeat(3);
    for d in scene["dielectrics"].as_array().unwrap() {
        if d["material_id"] == material {
            for a in 0..3 {
                out[2 * a] = out[2 * a].min(d["bounds_m"][2 * a].as_f64().unwrap());
                out[2 * a + 1] = out[2 * a + 1].max(d["bounds_m"][2 * a + 1].as_f64().unwrap());
            }
        }
    }
    out.try_into().unwrap()
}

#[test]
fn three_tier_body_scene_is_admitted_and_planned() {
    let scene = body_scene(true, Finger::Touching);
    let settings = json!({"power_outputs": true, "dielectric_loss_by_material": true});
    let started = std::time::Instant::now();
    let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
    eprintln!("from_request: {:.2?}", started.elapsed());
    let resource = plan.resource();
    assert_eq!(resource["grid_cells_xyz"], json!(CELLS));
    assert_eq!(resource["grid_cells"], 16_007_712);
    assert_eq!(fixture()["body_loading"]["cells"], json!(CELLS));
    assert_eq!(scene["dielectrics"].as_array().unwrap().len(), 2 + 2451 + 275);
    assert!(plan.loss_by_material());

    // The three tiers as the solver receives them.
    let [x, y, z] = axes_of(&plan.scene);
    let head = bounds_of(&scene, "head-tissue");
    let finger = bounds_of(&scene, "finger-tissue");
    let max = |v: Vec<f64>| v.into_iter().fold(0., f64::max);
    let min = |v: Vec<f64>| v.into_iter().fold(f64::INFINITY, f64::min);
    // Tier 1, head: 3.0 mm where no antenna or finger line crosses it.
    assert!((max(steps(&z, head[4], head[5])) - 3.0e-3).abs() < 1e-9);
    assert!(max(steps(&x, head[0], head[1])) <= 3.0e-3 + 1e-9);
    assert!(max(steps(&y, head[2], head[3])) <= 3.0e-3 + 1e-9);
    // Tier 2, finger: at most 0.6 mm across, 0.5 mm along its axis.
    assert!(max(steps(&x, finger[0], finger[1])) <= 0.6e-3 + 1e-9);
    assert!(max(steps(&y, finger[2], finger[3])) <= 0.6e-3 + 1e-9);
    let along = steps(&z, finger[4], finger[5]);
    assert!(along.iter().all(|s| (s - 0.5e-3).abs() < 1e-9));
    // Tier 3, antenna: the 18 um copper and 50 um substrate cells survive.
    assert!((min(steps(&z, 0., 68e-6)) - 18e-6).abs() < 1e-12);
    assert!((max(steps(&z, 0., 68e-6)) - 50e-6).abs() < 1e-12);

    // Cost fact for the GPU protocol: the preset's substrate and housing are
    // loss-tangent materials, and with power outputs those become one
    // conductivity per frequency, so every frequency is a separate solve.
    let frequencies = scene["frequencies_hz"].as_array().unwrap().len();
    assert_eq!(frequencies, 11);
    assert_eq!(plan.material_forward_count(), frequencies);
    assert_eq!(resource["required_time_steps_per_forward"], 423_721);
    // With those two written as band-centre conductivities (the tissues
    // already are) the whole roster is one broadband solve.
    let mut broadband = scene.clone();
    for material in broadband["materials"].as_array_mut().unwrap() {
        if material["loss"]["kind"] == "loss_tangent" {
            let sigma = std::f64::consts::TAU * 2.45e9 * 8.8541878128e-12
                * material["epsilon_r"].as_f64().unwrap() * material["loss"]["tan_delta"].as_f64().unwrap();
            material["loss"] = json!({"kind": "conductivity", "sigma_s_m": sigma});
        }
    }
    let plan = ScenePlan::from_request(&broadband, None, &settings).unwrap();
    assert_eq!(plan.material_forward_count(), 1);
}

/// CPU-only preparation of the whole scene on the device route: monitors, loss
/// probes and the per-material split, with no propagation and no GPU. It
/// walks 4.7 million loss probes, so it wants an optimized build (the
/// workspace release profile takes about half an hour to compile this crate):
/// `CARGO_PROFILE_DEV_OPT_LEVEL=3 cargo test -p metaclaw-harp --test scene_body_loading -- --ignored --nocapture`
#[test]
#[ignore = "about a minute of CPU in an optimized build; a report, not a gate"]
fn body_scene_device_preparation_report() {
    let scene = body_scene(true, Finger::Touching);
    let base = json!({"power_outputs": true, "dielectric_loss_by_material": true});
    // The far-field surface is the same automatic box. Its accumulator has its
    // own budget (default 64 MiB) and is always sized for the whole frequency
    // roster, which this surface exceeds with the preset's 11 frequencies.
    let selection = near_to_far::select(&axes_of(&scene), &SceneBounds::from_scene(&scene).unwrap(), None, "report").unwrap();
    let cells = selection.plane_indices.map(|[lo, hi]| hi - lo);
    let points = 2 * (cells[0] * cells[1] + cells[1] * cells[2] + cells[2] * cells[0]);
    let far_bytes = |frequencies: usize| points * 4 * (16 * frequencies + 8);
    eprintln!("far-field surface: {points} points; accumulator {} bytes for the 11-frequency roster, {} for 61 (default budget 67108864)",
        far_bytes(11), far_bytes(61));
    let mut far = base.clone();
    far["radiation"] = json!({"grid_step_deg": 5, "max_accumulator_bytes": far_bytes(11)});
    let mut far_default = base.clone();
    far_default["radiation"] = json!({"grid_step_deg": 5});
    let refused = ScenePlan::from_request(&scene, None, &far_default).unwrap().prepare_device_forward(0).err().unwrap();
    assert_eq!(refused, "radiation surface exceeds max_accumulator_bytes");
    for (label, settings) in [("power", base), ("power + far field", far)] {
        let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
        let started = std::time::Instant::now();
        let prepared = match plan.prepare_device_forward(0) {
            Ok(Some(prepared)) => prepared,
            Ok(None) => panic!("{label}: the device route declined the scene"),
            Err(error) => {
                eprintln!("{label}: preparation refused after {:.1?}: {error}", started.elapsed());
                continue;
            }
        };
        let monitors = prepared.radiation.as_ref().unwrap();
        let rates = prepared.dielectric_material_rates.as_ref().unwrap();
        let probes = monitors.loss_indices.len();
        eprintln!("{label}: prepared in {:.1?}; flux box {:?}; monitor dofs {}; loss probes {probes}",
            started.elapsed(), monitors.boxes[0].selection.bounds_m, monitors.indices.len());
        assert_eq!(rates.ids, ["substrate", "plastic", "head-tissue", "finger-tissue"]);
        for (id, row) in rates.ids.iter().zip(&rates.rates) {
            eprintln!("  {id}: {} probes with loss", row.iter().filter(|v| **v > 0.).count());
        }
        for k in 0..probes {
            let (sum, total) = (rates.rates.iter().map(|row| row[k]).sum::<f64>(), prepared.dielectric_loss_samples[k]);
            assert!((sum - total).abs() <= 4. * f64::EPSILON * total);
        }
        for frequencies in [1, 11, 61] {
            let bytes = monitors.indices.len() * frequencies * near_to_far::flux::ACCUMULATOR_BYTES_PER_FREQUENCY;
            eprintln!("  power accumulator at {frequencies} frequencies per solve: {bytes} bytes ({})",
                if bytes as u64 <= near_to_far::flux::DEFAULT_ACCUMULATOR_BUDGET_BYTES { "within the 512 MiB budget" } else { "over the 512 MiB budget" });
        }
        if let Some(observer) = &prepared.observer {
            eprintln!("  field observer rows {} terms {}", observer.offsets.len() - 1, observer.indices.len());
        }
    }
}

#[test]
fn flux_surface_encloses_head_and_finger_with_cpml_clearance() {
    for finger in [Finger::None, Finger::Touching, Finger::Farthest] {
        let scene = body_scene(true, finger);
        let axes = axes_of(&scene);
        let bounds = SceneBounds::from_scene(&scene).unwrap();
        // The automatic box: two existing planes outside every body.
        let selection = near_to_far::select(&axes, &bounds, None, "test").unwrap();
        for body in bounds.geometry.iter().chain(bounds.sources.as_ref().unwrap()) {
            for a in 0..3 {
                assert!(selection.bounds_m[a][0] < body[2 * a]);
                assert!(body[2 * a + 1] < selection.bounds_m[a][1]);
            }
        }
        for (a, [lo, hi]) in selection.plane_indices.into_iter().enumerate() {
            assert!(lo > bounds.pml_cells && hi < axes[a].len() - bounds.pml_cells - 1);
        }
        // An explicit box that cuts through tissue is refused, never clipped.
        let head = bounds_of(&scene, "head-tissue");
        let mut cut: [f64; 6] =
            core::array::from_fn(|i| selection.bounds_m[i / 2][i % 2]);
        cut[4] = axes[2][axes[2].partition_point(|v| *v < head[4]) + 4];
        let error = near_to_far::select(&axes, &bounds, Some(&cut), "radiation_flux_box_m")
            .unwrap_err()
            .to_string();
        assert!(error.contains("must strictly enclose every body and source"), "{error}");
    }
}

/// A far-field request makes the solver pad the exterior to 42 mm from the
/// geometry present. The body mesh already holds that clearance around the
/// largest body envelope, so both controls and both ends of the finger sweep
/// are planned on identical axes with nothing added.
#[test]
fn far_field_request_keeps_one_mesh_for_controls_and_sweep() {
    let settings = json!({"power_outputs": true, "radiation": {"grid_step_deg": 5}});
    let reference = axes_of(&body_scene(false, Finger::None));
    for (head, finger) in [
        (false, Finger::None),
        (true, Finger::None),
        (true, Finger::Touching),
        (true, Finger::Farthest),
    ] {
        let plan = ScenePlan::from_request(&body_scene(head, finger), None, &settings).unwrap();
        assert!(plan.resource().get("exterior_padding").is_none());
        assert_eq!(plan.resource()["grid_cells_xyz"], json!(CELLS));
        assert_eq!(axes_of(&plan.scene), reference);
        let faces = plan.cpml_effective()["exterior_admission"]["faces"].as_array().unwrap().clone();
        assert_eq!(faces.len(), 6);
        for face in faces {
            assert!(face["clearance_m"].as_f64().unwrap() >= 0.042, "{face}");
        }
    }
}

fn small_lossy_scene() -> Value {
    let a: Vec<_> = (-2..=16).map(|i| f64::from(i) * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"material-loss","revision":0,"name":"Per-material dielectric loss fixture","units":"m","provenance":{"scope":"unqualified small algebra fixture"},
        "materials":[{"id":"substrate","epsilon_r":3.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.01}},
                     {"id":"head-tissue","epsilon_r":39.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":1.8}},
                     {"id":"finger-tissue","epsilon_r":25.7,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":1.32}},
                     {"id":"lossless","epsilon_r":2.,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.}},
                     {"id":"unused","epsilon_r":5.,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":3.}}],
        // The head touches the board and the finger touches the head, so
        // edges on the shared faces carry two materials.
        "dielectrics":[{"id":"board","material_id":"substrate","bounds_m":[0.004,0.008,0.004,0.008,0.005,0.006]},
                       {"id":"head-0","material_id":"head-tissue","bounds_m":[0.004,0.008,0.004,0.007,0.003,0.005]},
                       {"id":"head-1","material_id":"head-tissue","bounds_m":[0.004,0.006,0.007,0.009,0.003,0.005]},
                       {"id":"finger-0","material_id":"finger-tissue","bounds_m":[0.006,0.008,0.007,0.009,0.003,0.005]},
                       {"id":"spacer","material_id":"lossless","bounds_m":[0.008,0.010,0.004,0.008,0.005,0.006]}],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.004,0.008,0.004,0.005,0.006,0.006]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.004,0.008,0.006,0.008,0.006,0.006]}],
        "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.005,0.006,0.005,0.006,0.006,0.006],"integration_line_m":[[0.0055,0.006,0.006],[0.0055,0.005,0.006]],"deembed_m":0}],
        "frequencies_hz":[2.4e9,2.45e9,2.5e9],"targets":[{"id":"band","start_hz":2.4e9,"stop_hz":2.5e9,"max_s11_db":-10,"weight":1}],"mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}})
}

fn spectra_inputs(probes: usize) -> (Vec<Complex64>, Vec<Complex64>) {
    let surface = (0..probes * 3)
        .map(|i| Complex64 { re: 0.1 + (i % 7) as f64 * 0.02, im: -0.03 + (i % 5) as f64 * 0.011 })
        .collect();
    let port = (0..3)
        .flat_map(|_| [Complex64 { re: 1., im: 0.1 }, Complex64 { re: 0.02, im: 0. }, Complex64 { re: 1., im: 0. }])
        .collect();
    (surface, port)
}

#[test]
fn dielectric_loss_by_material_sums_to_the_total_on_both_routes() {
    let scene = small_lossy_scene();
    let requested = json!({"duration_ns": 0.02, "power_outputs": true, "dielectric_loss_by_material": true});
    let plain = json!({"duration_ns": 0.02, "power_outputs": true});

    let compact = ScenePlan::from_request(&scene, None, &requested).unwrap().prepare_device_forward(0).unwrap().unwrap();
    let host = ScenePlan::from_request(&scene, None, &requested).unwrap().prepare_forward(0).unwrap();
    let rates = compact.dielectric_material_rates.as_ref().unwrap();
    assert_eq!(host.dielectric_material_rates.as_ref(), Some(rates));
    // Every material that owns a dielectric box, in material order; never one that does not.
    assert_eq!(rates.ids, ["substrate", "head-tissue", "finger-tissue", "lossless"]);

    let monitors = compact.radiation.as_ref().unwrap();
    let n = monitors.loss_indices.len();
    assert!(n > 0 && rates.rates.iter().all(|row| row.len() == n));
    let mut shared = 0;
    for k in 0..n {
        let parts: Vec<f64> = rates.rates.iter().map(|row| row[k]).collect();
        let total = compact.dielectric_loss_samples[k];
        assert!(parts.iter().all(|v| *v >= 0.));
        assert!((parts.iter().sum::<f64>() - total).abs() <= 4. * f64::EPSILON * total);
        assert_eq!(parts[3], 0., "a lossless material absorbs nothing");
        shared += usize::from(parts.iter().filter(|v| **v > 0.).count() > 1);
    }
    assert!(shared > 0, "the fixture must exercise edges shared by two materials");

    // Independent check of one material: the same factor arithmetic as the plan's own evaluation.
    let materials: Vec<Material> = scene["materials"].as_array().unwrap().iter().map(|m| Material {
        id: m["id"].as_str().unwrap().into(), epsilon_r: [m["epsilon_r"].as_f64().unwrap(); 3], mu_r: [1.; 3],
        sigma_s_m: m["loss"]["sigma_s_m"].as_f64().unwrap() }).collect();
    let solids = |only: Option<&str>| -> Vec<Solid> { scene["dielectrics"].as_array().unwrap().iter()
        .filter(|d| only.is_none_or(|id| d["material_id"] == id))
        .map(|d| Solid { id: d["id"].as_str().unwrap().into(),
            material: materials.iter().position(|m| d["material_id"] == m.id.as_str()).unwrap(),
            bounds: serde_json::from_value(d["bounds_m"].clone()).unwrap() }).collect() };
    let axes = axes_of(&scene);
    let all = PhysicalAssemblyPlan::new(axes.clone(), &materials, &solids(None), &[], false).unwrap();
    for (m, id) in ["substrate", "head-tissue", "finger-tissue"].into_iter().enumerate() {
        let alone = PhysicalAssemblyPlan::new(axes.clone(), &materials, &solids(Some(id)), &[], false).unwrap();
        for (k, &i) in monitors.loss_indices.iter().enumerate() {
            // sigma_m / (eps0 * eps_edge): the lone material's rate rescaled to the full edge permittivity.
            let (one, full) = (alone.electric_at(i).unwrap(), all.electric_at(i).unwrap());
            let expected = one.dielectric_loss * one.epsilon / full.epsilon;
            assert!((rates.rates[m][k] - expected).abs() <= 1e-12 * full.dielectric_loss, "{id} probe {k}");
        }
    }

    // Power extraction: the split sums to the unchanged total at every frequency.
    let (surface, port) = spectra_inputs(monitors.indices.len());
    let spectra = monitors.power_spectra_sampled(&surface, &port, &compact.copper_loss_samples, &compact.dielectric_loss_samples, None).unwrap();
    let by_material = monitors.dielectric_by_material(&surface, &spectra, rates).unwrap();
    assert_eq!(by_material["material_ids"], json!(["substrate", "head-tissue", "finger-tissue", "lossless"]));
    assert!(by_material["sum_relative_difference_max"].as_f64().unwrap() <= 1e-12);
    for f in 0..3 {
        let part = |group: &str, id: &str| by_material[group][id][f].as_f64().unwrap();
        let sum: f64 = rates.ids.iter().map(|id| part("raw_spectral", id)).sum();
        assert!((sum - spectra.dielectric[f]).abs() <= 1e-12 * spectra.dielectric[f]);
        let normalized: f64 = rates.ids.iter().map(|id| part("normalized_power_w", id)).sum();
        assert!((normalized - spectra.pdiel_over_pinc[f]).abs() <= 1e-12 * spectra.pdiel_over_pinc[f]);
        assert!(part("raw_spectral", "head-tissue") > 0. && part("raw_spectral", "finger-tissue") > 0.);
        assert_eq!(part("raw_spectral", "lossless"), 0.);
    }
    // A split that does not sum to the total is refused, not reported.
    let mut wrong = rates.clone();
    wrong.rates[1].iter_mut().for_each(|v| *v *= 1.001);
    assert!(monitors.dielectric_by_material(&surface, &spectra, &wrong).is_err());

    // Not requested: no split is prepared and every existing quantity is bit-identical.
    let unrequested = ScenePlan::from_request(&scene, None, &plain).unwrap();
    assert!(!unrequested.loss_by_material());
    let plain_compact = unrequested.prepare_device_forward(0).unwrap().unwrap();
    assert!(plain_compact.dielectric_material_rates.is_none());
    assert!(ScenePlan::from_request(&scene, None, &plain).unwrap().prepare_forward(0).unwrap().dielectric_material_rates.is_none());
    let plain_monitors = plain_compact.radiation.as_ref().unwrap();
    assert_eq!(plain_monitors.loss_indices, monitors.loss_indices);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&plain_compact.dielectric_loss_samples), bits(&compact.dielectric_loss_samples));
    let plain_spectra = plain_monitors.power_spectra_sampled(&surface, &port, &plain_compact.copper_loss_samples, &plain_compact.dielectric_loss_samples, None).unwrap();
    assert_eq!(plain_spectra, spectra);
    let response = plain_spectra.power_response(&[2.4e9, 2.45e9, 2.5e9]).unwrap();
    assert_eq!(response["schema"], "metaclaw.antenna-power-response/1");
    assert!(response.get("dielectric_by_material").is_none());
}

#[test]
fn dielectric_loss_by_material_request_is_admitted_only_where_implemented() {
    let scene = small_lossy_scene();
    let refused = |scene: &Value, settings: Value| ScenePlan::from_request(scene, None, &settings).err().unwrap();
    assert_eq!(refused(&scene, json!({"dielectric_loss_by_material": true})),
        "dielectric_loss_by_material requires complete native power_outputs");
    assert_eq!(refused(&scene, json!({"power_outputs": true, "dielectric_loss_by_material": "yes"})),
        "dielectric_loss_by_material must be boolean");
    assert!(ScenePlan::from_request(&scene, None, &json!({"dielectric_loss_by_material": false})).is_ok());
    let plan = ScenePlan::from_request(&scene, None, &json!({"power_outputs": true, "dielectric_loss_by_material": true})).unwrap();
    assert_eq!(plan.prepare_forward_f64(0).err().unwrap(), "dielectric_loss_by_material is not implemented for the FP64 route");
}

/// HARP-054 phase 3: `settings.power_monitor_max_bytes` is the opt-in budget of
/// the power-monitor accumulator. Without it the 512 MiB default guard stands;
/// with it the same check runs against the requested number on both
/// preparation routes, and it can never exceed the request's memory caps.
#[test]
fn power_monitor_budget_is_an_explicit_opt_in() {
    let scene = small_lossy_scene();
    let with = |budget: Value| json!({"duration_ns": 0.02, "power_outputs": true, "power_monitor_max_bytes": budget});
    let refused = |settings: Value| ScenePlan::from_request(&scene, None, &settings).err().unwrap();
    assert_eq!(refused(json!({"power_monitor_max_bytes": 1 << 20})),
        "power_monitor_max_bytes requires complete native power_outputs");
    for bad in [json!(0), json!(-1), json!(1.5), json!("1GiB"), json!(true), json!(null)] {
        assert_eq!(refused(with(bad)), "power_monitor_max_bytes must be a positive integer");
    }
    let mut capped = with(json!(2u64 << 30));
    capped["device_memory_bytes"] = json!(1u64 << 30);
    assert_eq!(refused(capped), "power_monitor_max_bytes exceeds host_memory_bytes or device_memory_bytes");
    // 16 GiB default device cap.
    assert_eq!(refused(with(json!(17u64 << 30))), "power_monitor_max_bytes exceeds host_memory_bytes or device_memory_bytes");

    // The scene's three constant-conductivity frequencies are one forward.
    let plain = ScenePlan::from_request(&scene, None, &json!({"duration_ns": 0.02, "power_outputs": true})).unwrap();
    assert_eq!(plain.forward_count(), 1);
    let prepared = plain.prepare_forward(0).unwrap();
    let needed = (prepared.radiation.as_ref().unwrap().indices.len() * prepared.frequencies.len()
        * near_to_far::flux::ACCUMULATOR_BYTES_PER_FREQUENCY) as u64;
    assert!(needed > 1 && needed <= near_to_far::flux::DEFAULT_ACCUMULATOR_BUDGET_BYTES);

    let message = "Requested physical power monitors exceed their explicit accumulator memory budget";
    let exact = ScenePlan::from_request(&scene, None, &with(json!(needed))).unwrap();
    let short = ScenePlan::from_request(&scene, None, &with(json!(needed - 1))).unwrap();
    assert!(exact.prepare_forward(0).is_ok());
    assert!(exact.prepare_device_forward(0).unwrap().is_some());
    assert!(exact.prepare_forward_f64(0).is_ok());
    assert!(short.prepare_forward(0).err().unwrap().contains(message));
    assert!(short.prepare_device_forward(0).err().unwrap().contains(message));
    assert!(short.prepare_forward_f64(0).err().unwrap().contains(message));
    // The setting is echoed in the resolved settings and changes nothing else.
    assert_eq!(exact.effective_settings()["power_monitor_max_bytes"], json!(needed));
    assert!(plain.effective_settings().get("power_monitor_max_bytes").is_none());
}

/// HARP-054 phase 3 on the real scene: with the substrate and the housing
/// written as band-centre conductivities (the builder's
/// `broadband_tissue_conductivity`), the eleven preset frequencies are one
/// forward whose power monitor exceeds the 512 MiB default. The default guard
/// refuses it; the explicit `power_monitor_max_bytes` admits it. Preparation
/// only (CPU, no propagation); run as the report above.
#[test]
#[ignore = "about a minute of CPU in an optimized build; a report, not a gate"]
fn broadband_body_scene_needs_and_accepts_the_monitor_budget() {
    let mut scene = body_scene(true, Finger::Touching);
    let centre = 2.45e9;
    for material in scene["materials"].as_array_mut().unwrap() {
        if material["loss"]["kind"] == "loss_tangent" {
            let sigma = 2. * std::f64::consts::PI * centre * 8.8541878128e-12
                * material["epsilon_r"].as_f64().unwrap() * material["loss"]["tan_delta"].as_f64().unwrap();
            material["loss"] = json!({"kind": "conductivity", "sigma_s_m": sigma});
        }
    }
    let base = json!({"power_outputs": true, "dielectric_loss_by_material": true});
    let plain = ScenePlan::from_request(&scene, None, &base).unwrap();
    assert_eq!(plain.forward_count(), 1, "constant conductivities share one forward");
    let started = std::time::Instant::now();
    let refused = plain.prepare_device_forward(0).err().unwrap();
    eprintln!("default budget: refused after {:.1?}: {refused}", started.elapsed());
    assert!(refused.contains("Requested physical power monitors exceed their explicit accumulator memory budget"), "{refused}");

    let mut raised = base.clone();
    raised["power_monitor_max_bytes"] = json!(2u64 << 30);
    let plan = ScenePlan::from_request(&scene, None, &raised).unwrap();
    assert_eq!(plan.forward_count(), 1);
    let started = std::time::Instant::now();
    let prepared = plan.prepare_device_forward(0).unwrap().expect("device route");
    let monitors = prepared.radiation.as_ref().unwrap();
    let bytes = monitors.indices.len() * prepared.frequencies.len() * near_to_far::flux::ACCUMULATOR_BYTES_PER_FREQUENCY;
    eprintln!("2 GiB budget: prepared in {:.1?}; {} frequencies in one forward; monitor dofs {}; accumulator {bytes} bytes",
        started.elapsed(), prepared.frequencies.len(), monitors.indices.len());
    assert_eq!(prepared.frequencies.len(), 11);
    assert!(bytes as u64 > near_to_far::flux::DEFAULT_ACCUMULATOR_BUDGET_BYTES && (bytes as u64) < 2u64 << 30);
    assert_eq!(prepared.dielectric_material_rates.as_ref().unwrap().ids, ["substrate", "plastic", "head-tissue", "finger-tissue"]);
}

/// Adds the sweat film to a scene built by `body_scene`. `key` names the box
/// list: the film next to a touching finger, or the whole film.
fn add_sweat(scene: &mut Value, key: &str) -> usize {
    let sweat: Value = serde_json::from_str(SWEAT_FIXTURE).unwrap();
    let fixture = fixture();
    let axes: Vec<Vec<f64>> = ["x", "y", "z"]
        .iter()
        .map(|a| serde_json::from_value(fixture["axes_m"][a].clone()).unwrap())
        .collect();
    let boxes: Vec<[usize; 6]> = serde_json::from_value(sweat[key].clone()).unwrap();
    scene["materials"].as_array_mut().unwrap().push(sweat["material"].clone());
    for (i, b) in boxes.iter().enumerate() {
        let bounds: Vec<f64> = (0..6).map(|k| axes[k / 2][b[k]]).collect();
        scene["dielectrics"].as_array_mut().unwrap().push(
            json!({"id": format!("sweat-{i}"), "material_id": "sweat_film", "bounds_m": bounds}),
        );
    }
    boxes.len()
}

/// HARP-054 sweat on the temple leg: the saline film is written into cells the
/// fixed mesh already has (one 0.5 mm layer on the copper-side face, no finer
/// than the finger tier across), so head + finger + film is admitted on the
/// axes of the dry controls, and a far-field request still adds no padding.
#[test]
fn sweat_film_scene_is_admitted_on_the_same_fixed_mesh() {
    let reference = axes_of(&body_scene(false, Finger::None));
    let mut scene = body_scene(true, Finger::Touching);
    assert_eq!(add_sweat(&mut scene, "sweat_boxes_finger_d0"), 17);
    assert_eq!(scene["dielectrics"].as_array().unwrap().len(), 2 + 2451 + 275 + 17);
    let material = scene["materials"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(material, json!({"id": "sweat_film", "epsilon_r": 76, "mu_r": 1, "loss": {"kind": "conductivity", "sigma_s_m": 4}}));

    let settings = json!({"power_outputs": true, "dielectric_loss_by_material": true});
    let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
    assert!(plan.loss_by_material());
    assert_eq!(plan.resource()["grid_cells_xyz"], json!(CELLS));
    assert_eq!(axes_of(&plan.scene), reference);
    // The film has a constant conductivity, so it adds no forward of its own:
    // the preset's two loss-tangent materials still set one per frequency.
    assert_eq!(plan.material_forward_count(), 11);
    let materials: Vec<&str> = plan.scene["materials"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(materials, ["substrate", "plastic", "head-tissue", "finger-tissue", "sweat_film"]);

    // Where the film is: on the top copper face, one travel cell thick, along
    // the copper and across the housing, in cells of the finger tier or finer.
    let [x, y, z] = reference.clone();
    let film = bounds_of(&scene, "sweat_film");
    let housing = bounds_of(&scene, "plastic");
    assert_eq!([film[0], film[1], film[2], film[3]], [0., 0.06, housing[2], housing[3]]);
    assert_eq!(film[4], 68e-6);
    assert_eq!(steps(&z, film[4], film[5]).len(), 1);
    assert!((film[5] - film[4] - 0.5e-3).abs() < 1e-12);
    let max = |v: Vec<f64>| v.into_iter().fold(0., f64::max);
    assert!(max(steps(&x, film[0], film[1])) <= 0.6e-3 + 1e-9);
    assert!(max(steps(&y, film[2], film[3])) <= 0.6e-3 + 1e-9);
    // No film cell shares volume with the finger or lies within 3 mm of the feed gap.
    let boxes = |id: &str| -> Vec<[f64; 6]> { scene["dielectrics"].as_array().unwrap().iter()
        .filter(|d| d["material_id"] == id).map(|d| serde_json::from_value(d["bounds_m"].clone()).unwrap()).collect() };
    let port: [f64; 6] = serde_json::from_value(scene["ports"][0]["sheet_bounds_m"].clone()).unwrap();
    for s in boxes("sweat_film") {
        for f in boxes("finger-tissue") {
            assert!((0..3).any(|a| s[2 * a + 1] <= f[2 * a] + 1e-12 || f[2 * a + 1] <= s[2 * a] + 1e-12), "{s:?} overlaps {f:?}");
        }
        assert!(s[0] >= port[1] + 3e-3 - 1e-12 || s[2] >= port[3] + 3e-3 - 1e-12 || s[3] <= port[2] - 3e-3 + 1e-12, "{s:?}");
    }

    // Dry and wet, with and without the bodies, plan on identical axes; a
    // far-field request pads nothing because the film is inside the envelope.
    let far = json!({"power_outputs": true, "dielectric_loss_by_material": true, "radiation": {"grid_step_deg": 5}});
    for (head, finger, key) in [(false, Finger::None, "sweat_boxes_no_finger"), (true, Finger::None, "sweat_boxes_no_finger"), (true, Finger::Touching, "sweat_boxes_finger_d0")] {
        let mut wet = body_scene(head, finger);
        assert_eq!(add_sweat(&mut wet, key), if finger == Finger::None { 3 } else { 17 });
        let plan = ScenePlan::from_request(&wet, None, &far).unwrap();
        assert!(plan.resource().get("exterior_padding").is_none());
        assert_eq!(plan.resource()["grid_cells_xyz"], json!(CELLS));
        assert_eq!(axes_of(&plan.scene), reference);
    }
}

/// The film is its own loss channel: `sweat_film` is a row of the prepared
/// per-material rates and of `dielectric_by_material`, next to the tissues,
/// and the rows still sum to the dielectric total. Small algebra fixture (the
/// film lies on the copper plane above the board), device and host routes.
#[test]
fn sweat_film_is_its_own_row_of_dielectric_by_material() {
    let mut scene = small_lossy_scene();
    scene["materials"].as_array_mut().unwrap().push(serde_json::from_str::<Value>(SWEAT_FIXTURE).unwrap()["material"].clone());
    scene["dielectrics"].as_array_mut().unwrap().push(json!({"id":"sweat-0","material_id":"sweat_film","bounds_m":[0.004,0.008,0.004,0.008,0.006,0.007]}));
    let settings = json!({"duration_ns": 0.02, "power_outputs": true, "dielectric_loss_by_material": true});
    let compact = ScenePlan::from_request(&scene, None, &settings).unwrap().prepare_device_forward(0).unwrap().unwrap();
    let host = ScenePlan::from_request(&scene, None, &settings).unwrap().prepare_forward(0).unwrap();
    let rates = compact.dielectric_material_rates.as_ref().unwrap();
    assert_eq!(host.dielectric_material_rates.as_ref(), Some(rates));
    assert_eq!(rates.ids, ["substrate", "head-tissue", "finger-tissue", "lossless", "sweat_film"]);
    let monitors = compact.radiation.as_ref().unwrap();
    let film = &rates.rates[4];
    assert!(film.iter().any(|v| *v > 0.) && film.iter().all(|v| *v >= 0.));
    for k in 0..monitors.loss_indices.len() {
        let (sum, total) = (rates.rates.iter().map(|row| row[k]).sum::<f64>(), compact.dielectric_loss_samples[k]);
        assert!((sum - total).abs() <= 4. * f64::EPSILON * total);
    }
    let (surface, port) = spectra_inputs(monitors.indices.len());
    let spectra = monitors.power_spectra_sampled(&surface, &port, &compact.copper_loss_samples, &compact.dielectric_loss_samples, None).unwrap();
    let by_material = monitors.dielectric_by_material(&surface, &spectra, rates).unwrap();
    assert_eq!(by_material["material_ids"], json!(["substrate", "head-tissue", "finger-tissue", "lossless", "sweat_film"]));
    assert!(by_material["sum_relative_difference_max"].as_f64().unwrap() <= 1e-12);
    for f in 0..3 {
        let part = |group: &str, id: &str| by_material[group][id][f].as_f64().unwrap();
        assert!(part("raw_spectral", "sweat_film") > 0. && part("normalized_power_w", "sweat_film") > 0.);
        let normalized: f64 = rates.ids.iter().map(|id| part("normalized_power_w", id)).sum();
        assert!((normalized - spectra.pdiel_over_pinc[f]).abs() <= 1e-12 * spectra.pdiel_over_pinc[f]);
    }
}

/// The real scene's film as the device route prepares it: temple and film
/// only (no head, no finger), so the loss probes are few (125,371; about two
/// seconds in a debug build). Preparation only: CPU, no propagation, no GPU.
/// `sweat_film` is the third row of the per-material rates of the real scene.
#[test]
fn sweat_film_is_prepared_as_its_own_material_on_the_real_scene() {
    let mut scene = body_scene(false, Finger::None);
    add_sweat(&mut scene, "sweat_boxes_no_finger");
    let plan = ScenePlan::from_request(&scene, None, &json!({"power_outputs": true, "dielectric_loss_by_material": true})).unwrap();
    let started = std::time::Instant::now();
    let prepared = plan.prepare_device_forward(0).unwrap().expect("device route");
    let rates = prepared.dielectric_material_rates.as_ref().unwrap();
    assert_eq!(rates.ids, ["substrate", "plastic", "sweat_film"]);
    let wet = rates.rates[2].iter().filter(|v| **v > 0.).count();
    eprintln!("temple + sweat film: prepared in {:.1?}; loss probes {}; {wet} with film loss",
        started.elapsed(), prepared.radiation.as_ref().unwrap().loss_indices.len());
    assert!(wet > 0);
    let probes = prepared.radiation.as_ref().unwrap().loss_indices.len();
    for k in 0..probes {
        let (sum, total) = (rates.rates.iter().map(|row| row[k]).sum::<f64>(), prepared.dielectric_loss_samples[k]);
        assert!((sum - total).abs() <= 4. * f64::EPSILON * total);
    }
}
