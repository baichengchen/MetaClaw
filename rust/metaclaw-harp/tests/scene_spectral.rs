//! Preparation-only contracts: these checks never propagate a field or claim
//! physical radiation accuracy. GPU qualification has its separate frozen gate.
use metaclaw_harp::{physical::PhysicalObserver, scene::ScenePlan};
use serde_json::{Value, json};

fn scene() -> Value {
    serde_json::from_str(include_str!("fixtures/scene_spectral/dipole.json")).unwrap()
}

fn settings() -> Value {
    json!({"duration_ns":0.02,"harp_mode":"direct","use_graph":true,
        "host_memory_bytes":4294967296u64,"device_memory_bytes":4294967296u64,
        "storage_bytes":1073741824u64})
}

fn radiation() -> Value {
    json!({"frequencies_hz":[0.9e9,1e9,1.1e9],
        "box_bounds_m":[-0.010,0.011,-0.010,0.011,-0.010,0.010],
        "grid_step_deg":5,"reference_phi_deg":90,
        "max_accumulator_bytes":67108864,"max_output_bytes":52428800})
}

fn valid_support(observer: &PhysicalObserver, ne: usize, nh: usize) {
    assert_eq!(observer.offsets.len(), observer.magnetic.len() + 1);
    assert_eq!(observer.offsets.first(), Some(&0));
    assert_eq!(observer.offsets.last(), Some(&observer.indices.len()));
    assert_eq!(observer.indices.len(), observer.coefficients.len());
    assert!(observer.coefficients.iter().all(|v| v.is_finite()));
    for row in 0..observer.magnetic.len() {
        assert!(observer.offsets[row] < observer.offsets[row + 1]);
        assert!(
            observer.indices[observer.offsets[row]..observer.offsets[row + 1]]
                .iter()
                .all(|&i| i < if observer.magnetic[row] { nh } else { ne })
        );
    }
}

fn compare_support(a: &PhysicalObserver, b: &PhysicalObserver) {
    assert_eq!(a.offsets, b.offsets);
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.magnetic, b.magnetic);
    for (i, (&x, &y)) in a.coefficients.iter().zip(&b.coefficients).enumerate() {
        assert!(
            (x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1.),
            "CSR coefficient {i}: {x:e} versus {y:e}"
        );
    }
}

fn same_f64(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
}

fn same_f32(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn radiation_only_adds_read_only_observations_to_existing_preparation() {
    let scene = scene();
    let mut enabled = settings();
    enabled["radiation"] = radiation();
    let on = ScenePlan::from_request(&scene, None, &enabled).unwrap();
    let off = ScenePlan::from_request(&on.scene, None, &settings()).unwrap();
    assert!(on.resource().get("exterior_padding").is_some());
    assert!(off.resource().get("exterior_padding").is_none());
    let old = off.prepare_forward(0).unwrap();
    let new = on.prepare_forward(0).unwrap();
    assert!(old.observer.is_none());
    assert!(off.spectral_support().is_none());
    assert!(old.radiation.is_none());
    assert!(
        new.radiation.is_none(),
        "opt-in far field does not enable legacy power dumps"
    );
    assert_eq!(old.mesh.layout.v, new.mesh.layout.v);
    for a in 0..3 {
        same_f64(&old.mesh.axes[a], &new.mesh.axes[a]);
    }
    same_f64(&old.mesh.widths, &new.mesh.widths);
    same_f64(&old.mesh.sh, &new.mesh.sh);
    same_f64(&old.mesh.ie, &new.mesh.ie);
    same_f64(&old.mesh.mass, &new.mesh.mass);
    same_f64(&old.mesh.loss, &new.mesh.loss);
    same_f64(&old.mesh.copper_loss, &new.mesh.copper_loss);
    same_f64(&old.mesh.dielectric_loss, &new.mesh.dielectric_loss);
    assert_eq!(old.mesh.pec, new.mesh.pec);
    assert_eq!(old.mesh.h_excluded, new.mesh.h_excluded);
    same_f32(&old.widths, &new.widths);
    same_f32(&old.sh, &new.sh);
    same_f32(&old.ie, &new.ie);
    same_f32(&old.ca, &new.ca);
    same_f32(&old.cb, &new.cb);
    same_f32(&old.profiles, &new.profiles);
    assert_eq!(old.indices, new.indices);
    same_f32(&old.g, &new.g);
    same_f64(&old.g_geometry, &new.g_geometry);
    same_f64(&old.pulse, &new.pulse);
    same_f64(&old.frequencies, &new.frequencies);
    assert_eq!(old.dt.to_bits(), new.dt.to_bits());
    assert_eq!(
        old.source.amplitude.to_bits(),
        new.source.amplitude.to_bits()
    );
    assert_eq!(
        old.source.frequency_hz.to_bits(),
        new.source.frequency_hz.to_bits()
    );
    assert_eq!(old.source.width_hz.to_bits(), new.source.width_hz.to_bits());
    assert_eq!(old.source.phase.to_bits(), new.source.phase.to_bits());
    let support = on.spectral_support().unwrap();
    let (range, prepared) = support.radiation.as_ref().unwrap();
    assert_eq!(support.legacy_scalars, 0);
    assert_eq!(range.start, 0);
    assert_eq!(range.len(), 4 * prepared.huygens.len());
    assert_eq!(support.observer.magnetic.len(), range.len());
    assert!(support.exports.is_none());
    assert_eq!(new.observer_frequencies, new.frequencies);
    valid_support(
        &support.observer,
        new.mesh.layout.count(true),
        new.mesh.layout.count(false),
    );
}

#[test]
fn radiation_preserves_default_dispersive_operator_and_refuses_expanding_sparse_legacy_roster() {
    let mut scene = scene();
    scene["materials"] = json!([{"id":"substrate","epsilon_r":3.2,"mu_r":1.,
        "loss":{"kind":"loss_tangent","tan_delta":0.02}}]);
    scene["dielectrics"] = json!([{"id":"board","material_id":"substrate",
        "bounds_m":[0.002,0.004,0.001,0.003,0.001,0.003]}]);
    let mut enabled = settings();
    enabled["radiation"] = radiation();
    let plan = ScenePlan::from_request(&scene, None, &enabled).unwrap();
    let plain = ScenePlan::from_request(&plan.scene, None, &settings()).unwrap();
    let baseline = plain.prepare_forward(0).unwrap();
    assert!(baseline.dispersive.is_some());
    assert!(plan.resource().get("exterior_padding").is_some());
    assert!(plain.resource().get("exterior_padding").is_none());
    assert_eq!(plan.forward_count(), 1);
    let observed = plan.prepare_forward(0).unwrap();
    assert!(plan.spectral_support().unwrap().radiation.is_some());
    assert_eq!(baseline.dispersive, observed.dispersive);
    assert_eq!(baseline.indices, observed.indices);
    same_f32(&baseline.ca, &observed.ca);
    same_f32(&baseline.cb, &observed.cb);
    same_f64(&baseline.pulse, &observed.pulse);

    enabled["field_observer"] = json!({"schema":"metaclaw.harp-field-observer/1",
        "points":[{"id":"p","position_m":[0.009,0.009,0.009]}],"components":["Hz","Ex"],
        "frequencies_hz":[1e9],"source_floor_abs_v_s":1e-30,"source_floor_relative":1e-6,
        "available_power_w":1.,"max_accumulator_bytes":1048576});
    assert_eq!(ScenePlan::from_request(&scene, None, &enabled).err().unwrap(),
        "Spectral products with a sparse broadband field observer are not supported.");
    enabled.as_object_mut().unwrap().remove("radiation");
    let sparse = ScenePlan::from_request(&scene, None, &enabled).unwrap();
    assert_eq!(sparse.prepare_forward(0).unwrap().observer_frequencies, [1e9]);
}

#[test]
fn spectral_and_retained_record_storage_are_checked_together() {
    let scene = scene();
    let mut export = settings();
    export["field_export"] = json!({"frequencies_hz":[0.9e9,1e9,1.1e9],
        "bounds_m":[-0.006,-0.004,-0.008,-0.006,0.008,0.008],
        "components":["Ex","Hy"],"max_bytes":1048576});
    let plan = ScenePlan::from_request(&scene, None, &export).unwrap();
    let export_forward = plan.prepare_forward(0).unwrap();
    let baseline_bytes = plan.resource()["estimated_storage_bytes"].as_u64().unwrap();
    let export_bytes =
        plan.spectral_support().unwrap().exports.as_ref().unwrap().1.estimated_output_bytes as u64;

    let mut record = settings();
    record["port_record"] = json!(true);

    let mut both = export.clone();
    both["port_record"] = json!(true);
    let combined = ScenePlan::from_request(&scene, None, &both).unwrap();
    let combined_forward = combined.prepare_forward(0).unwrap();
    assert_eq!(combined.resource()["estimated_device_bytes"], plan.resource()["estimated_device_bytes"]);
    compare_support(export_forward.observer.as_deref().unwrap(), combined_forward.observer.as_deref().unwrap());
    same_f32(&export_forward.ca, &combined_forward.ca);
    same_f32(&export_forward.cb, &combined_forward.cb);

    let record_bytes = combined.resource()["port_record_reserved_bytes"].as_u64().unwrap();
    let limit = json!(baseline_bytes + record_bytes.max(export_bytes));
    export["storage_bytes"] = limit.clone();
    record["storage_bytes"] = limit.clone();
    both["storage_bytes"] = limit;
    ScenePlan::from_request(&scene, None, &export).unwrap().prepare_forward(0).unwrap();
    ScenePlan::from_request(&scene, None, &record).unwrap().prepare_forward(0).unwrap();
    let combined = ScenePlan::from_request(&scene, None, &both).unwrap();
    assert_eq!(combined.prepare_forward(0).err().unwrap(),
        "Spectral observations exceed the requested storage byte budget.");
}

#[test]
fn compact_and_full_preparation_independently_build_matching_csr() {
    let scene = scene();
    let mut enabled = settings();
    enabled["radiation"] = radiation();
    // Separate plans are essential: a single plan caches the first support.
    let full_plan = ScenePlan::from_request(&scene, None, &enabled).unwrap();
    let device_plan = ScenePlan::from_request(&scene, None, &enabled).unwrap();
    let full = full_plan.prepare_forward(0).unwrap();
    let device = device_plan.prepare_device_forward(0).unwrap().unwrap();
    let a = full_plan.spectral_support().unwrap();
    let b = device_plan.spectral_support().unwrap();
    compare_support(&a.observer, &b.observer);
    assert_eq!(
        a.radiation.as_ref().unwrap().0,
        b.radiation.as_ref().unwrap().0
    );
    assert_eq!(
        a.radiation.as_ref().unwrap().1.huygens.points_m(),
        b.radiation.as_ref().unwrap().1.huygens.points_m()
    );
    assert_eq!(
        a.radiation.as_ref().unwrap().1.huygens.weights_m2(),
        b.radiation.as_ref().unwrap().1.huygens.weights_m2()
    );
    assert_eq!(a.accumulator_bytes, b.accumulator_bytes);
    assert_eq!(device.observer_frequencies, full.observer_frequencies);
    assert_eq!(device.indices, full.indices);
    assert_eq!(device.pulse, full.pulse);
    assert_eq!(device.g, full.g);
}

#[test]
fn bounded_plane_and_sheet_current_are_combined_with_signed_magnetic_rows() {
    let scene = scene();
    let mut enabled = settings();
    enabled["field_export"] = json!({"frequencies_hz":[0.9e9,1e9,1.1e9],
        "bounds_m":[-0.006,-0.004,-0.008,-0.006,0.008,0.008],
        "components":["Ex","Hy"],"max_bytes":1048576});
    enabled["surface_current"] = json!({"frequencies_hz":[0.9e9,1e9,1.1e9],
        "conductor_ids":["negative"],"max_bytes":1048576});
    let plan = ScenePlan::from_request(&scene, None, &enabled).unwrap();
    let prepared = plan.prepare_forward(0).unwrap();
    let support = plan.spectral_support().unwrap();
    let (range, exports) = support.exports.as_ref().unwrap();
    assert_eq!(support.legacy_scalars, 0);
    assert!(support.radiation.is_none());
    assert_eq!(range.len(), exports.scalar_count);
    let field_rows = exports.header["field"]["scalar_count"].as_u64().unwrap() as usize;
    assert!(field_rows > 0);
    assert!(exports.scalar_count > field_rows);
    assert!(exports.observer.magnetic[field_rows..].iter().all(|h| *h));
    assert!(exports.observer.coefficients.iter().any(|c| *c < 0.));
    valid_support(
        &support.observer,
        prepared.mesh.layout.count(true),
        prepared.mesh.layout.count(false),
    );
    let compact_plan = ScenePlan::from_request(&scene, None, &enabled).unwrap();
    compact_plan.prepare_device_forward(0).unwrap().unwrap();
    compare_support(
        &support.observer,
        &compact_plan.spectral_support().unwrap().observer,
    );
}

#[test]
fn explicit_caps_and_unsupported_modes_fail_before_propagation() {
    let scene = scene();
    let mut enabled = settings();
    enabled["radiation"] = radiation();
    enabled["radiation"]["max_output_bytes"] = json!(1);
    assert!(ScenePlan::from_request(&scene, None, &enabled).is_err());
    enabled["radiation"] = radiation();
    enabled["radiation"]["max_accumulator_bytes"] = json!(1);
    let plan = ScenePlan::from_request(&scene, None, &enabled).unwrap();
    assert!(plan.prepare_device_forward(0).is_err());
    enabled["radiation"] = radiation();
    enabled["harp_mode"] = json!("hybrid");
    assert!(ScenePlan::from_mode_request(&scene, None, &enabled).is_err());
    enabled["harp_mode"] = json!("direct");
    enabled.as_object_mut().unwrap().remove("radiation");
    enabled["field_export"] = json!({"frequencies_hz":[0.9e9,1e9,1.1e9],
        "bounds_m":[-0.006,-0.004,-0.008,-0.006,0.008,0.008],
        "components":["Ex"],"max_bytes":1});
    let plan = ScenePlan::from_request(&scene, None, &enabled).unwrap();
    assert!(plan.prepare_device_forward(0).is_err());
}
