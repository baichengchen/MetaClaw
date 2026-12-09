use metaclaw_harp::{
    physical::{HeightField, Material, PhysicalMesh, Solid},
    scene::ScenePlan,
};
use serde_json::{Value, json};
fn field(unaligned: bool) -> HeightField {
    HeightField {
        id: "steps".into(),
        material: 0,
        origin_m: [0.003; 3],
        pitch_m: [0.001; 2],
        shape: [2, 2],
        heights_m: if unaligned {
            vec![0.0012, 0.0023, 0.0031, 0.]
        } else {
            vec![0.001, 0.002, 0.003, 0.]
        },
    }
}
fn boxes(f: &HeightField) -> Vec<Solid> {
    let mut v = Vec::new();
    for y in 0..f.shape[1] {
        for x in 0..f.shape[0] {
            let h = f.heights_m[y * f.shape[0] + x];
            if h > 0. {
                v.push(Solid {
                    id: format!("p{x}_{y}"),
                    material: f.material,
                    bounds: [
                        f.origin_m[0] + x as f64 * f.pitch_m[0],
                        f.origin_m[0] + (x + 1) as f64 * f.pitch_m[0],
                        f.origin_m[1] + y as f64 * f.pitch_m[1],
                        f.origin_m[1] + (y + 1) as f64 * f.pitch_m[1],
                        f.origin_m[2],
                        f.origin_m[2] + h,
                    ],
                });
            }
        }
    }
    v
}
fn assert_bits(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "index {i}: {x} != {y}");
    }
}
#[test]
fn coefficients_exact_for_aligned_and_unaligned_steps() {
    let m = [Material {
        id: "PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.1287,
    }];
    let axis: Vec<f64> = (0..=10).map(|i| i as f64 * 0.001).collect();
    for unaligned in [false, true] {
        let f = field(unaligned);
        let explicit = PhysicalMesh::compile_with(
            [axis.clone(), axis.clone(), axis.clone()],
            &m,
            &boxes(&f),
            &[],
            unaligned,
        )
        .unwrap();
        let compact = PhysicalMesh::compile_with_height_fields(
            [axis.clone(), axis.clone(), axis.clone()],
            &m,
            &[],
            &[],
            &[f],
            unaligned,
        )
        .unwrap();
        for (a, b) in [
            (&explicit.mass, &compact.mass),
            (&explicit.ie, &compact.ie),
            (&explicit.sh, &compact.sh),
            (&explicit.loss, &compact.loss),
            (&explicit.dielectric_loss, &compact.dielectric_loss),
        ] {
            assert_bits(a, b);
        }
        assert!(compact.dielectric_loss.iter().any(|v| *v > 0.));
    }
}
#[test]
fn height_validation_refuses_bad_shape_and_values() {
    let mut f = field(false);
    f.heights_m.pop();
    assert!(f.validate(1).is_err());
    f = field(false);
    f.heights_m[0] = f64::NAN;
    assert!(f.validate(1).is_err());
    f = field(false);
    f.pitch_m[0] = 0.;
    assert!(f.validate(1).is_err());
    f = field(false);
    f.material = 1;
    assert!(f.validate(1).is_err());
}
fn scene() -> Value {
    let a: Vec<_> = (0..=12).map(|i| i as f64 * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"heightmap-native-test","revision":0,"name":"Stepped PLA native parity","units":"m","provenance":{"scope":"unqualified small coupled Direct regression"},"materials":[{"id":"PLA","epsilon_r":2.57,"mu_r":1.,"loss":{"kind":"loss_tangent","tan_delta":0.015}}],"dielectrics":[],"height_fields":[{"id":"steps","material_id":"PLA","origin_m":[0.002,0.002,0.002],"pitch_m":[0.001,0.001],"shape":[3,3],"heights_m":[0.001,0.002,0.001,0.002,0.001,0.002,0.001,0.002,0.001]}],"conductors":[{"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.002,0.003,0.004,0.004]},{"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.004,0.005,0.004,0.004]},{"id":"safe","kind":"sheet","role":"design","bounds_m":[0.005,0.006,0.004,0.005,0.004,0.004]}],"initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],"integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0}],"frequencies_hz":[60e9],"targets":[{"id":"band","start_hz":60e9,"stop_hz":60e9,"max_s11_db":-10,"weight":1}],"mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}})
}
fn explicit(s: &Value) -> Value {
    let mut v = s.clone();
    let h = &s["height_fields"][0];
    let f = HeightField {
        id: "steps".into(),
        material: 0,
        origin_m: serde_json::from_value(h["origin_m"].clone()).unwrap(),
        pitch_m: [0.001; 2],
        shape: [3, 3],
        heights_m: serde_json::from_value(h["heights_m"].clone()).unwrap(),
    };
    v["dielectrics"] = json!(
        boxes(&f)
            .iter()
            .map(|b| json!({"id":b.id,"material_id":"PLA","bounds_m":b.bounds}))
            .collect::<Vec<_>>()
    );
    v.as_object_mut().unwrap().remove("height_fields");
    v
}
#[test]
fn coupled_fp64_direct_matches_explicit_boxes_exactly() {
    let s = scene();
    let e = explicit(&s);
    let settings = json!({"duration_ns":0.1});
    let a = ScenePlan::from_request(&s, None, &settings).unwrap();
    let b = ScenePlan::from_request(&e, None, &settings).unwrap();
    let pa = a.prepare_forward_f64(0).unwrap();
    let pb = b.prepare_forward_f64(0).unwrap();
    assert_bits(pa.config().coefficients.ie, pb.config().coefficients.ie);
    assert_bits(pa.config().coefficients.ca, pb.config().coefficients.ca);
    assert_bits(pa.config().coefficients.cb, pb.config().coefficients.cb);
    let mut da = pa.direct(64 << 20).unwrap();
    let mut db = pb.direct(64 << 20).unwrap();
    let steps = pa.config().pulse.len().min(64);
    da.advance(steps, || false).unwrap();
    db.advance(steps, || false).unwrap();
    assert_bits(&da.state().e, &db.state().e);
    assert_bits(&da.state().h, &db.state().h);
    assert!(da.state().e.iter().any(|v| *v != 0.));
    assert!(a.prepare_device_forward(0).is_err());
    let fa = a.prepare_forward(0).unwrap();
    let fb = b.prepare_forward(0).unwrap();
    assert_eq!(fa.config().coefficients.ie, fb.config().coefficients.ie);
}
#[test]
fn scene_rejects_overlap_and_unqualified_observers() {
    let mut s = scene();
    s["dielectrics"] = json!([{"id":"overlap","material_id":"PLA","bounds_m":[0.002,0.003,0.002,0.003,0.002,0.003]}]);
    assert!(ScenePlan::from_request(&s, None, &json!({"duration_ns":0.1})).is_err());
    let s = scene();
    assert!(
        ScenePlan::from_request(&s, None, &json!({"duration_ns":0.1,"field_observer":{}})).is_err()
    );
}

fn observed_settings() -> Value {
    json!({"duration_ns":0.1,"power_outputs":true,"radiation_flux_box_m":[0.,0.01,0.,0.01,0.,0.01],"field_observer":{"schema":"metaclaw.harp-field-observer/1","points":[{"id":"vacuum","position_m":[0.008,0.008,0.008]}],"components":["Ex","Ey","Ez","Hx","Hy","Hz"],"frequencies_hz":[60e9],"source_floor_abs_v_s":0.,"source_floor_relative":0.,"available_power_w":1.,"max_accumulator_bytes":1048576}})
}
fn exterior_scene() -> Value {
    let mut s = scene();
    let axis: Vec<f64> = (0..=20).map(|i| (i as f64 - 4.) * 0.001).collect();
    s["mesh"]["axes_m"] = json!({"x":axis,"y":axis,"z":axis});
    s
}
#[test]
fn native_eh_and_power_observers_match_explicit_geometry() {
    let s = exterior_scene();
    let e = explicit(&s);
    let settings = observed_settings();
    let a = ScenePlan::from_request(&s, None, &settings).unwrap();
    let b = ScenePlan::from_request(&e, None, &settings).unwrap();
    let pa = a.prepare_forward_f64(0).unwrap();
    let pb = b.prepare_forward_f64(0).unwrap();
    let oa = pa.observer.as_ref().unwrap();
    let ob = pb.observer.as_ref().unwrap();
    assert_eq!(oa.indices, ob.indices);
    assert_bits(&oa.coefficients, &ob.coefficients);
    let mut da = pa.direct(64 << 20).unwrap();
    let mut db = pb.direct(64 << 20).unwrap();
    let steps = pa.pulse.len().min(64);
    da.advance(steps, || false).unwrap();
    db.advance(steps, || false).unwrap();
    assert_eq!(da.state().observer_dft, db.state().observer_dft);
    assert_eq!(da.surface_dft(), db.surface_dft());
    assert!(!da.surface_dft().is_empty());
    assert_eq!(da.state().observer_dft.len(), 6);
    assert!(
        da.state()
            .observer_dft
            .iter()
            .any(|v| v.re != 0. || v.im != 0.)
    );
}
#[test]
fn observer_interfaces_and_height_enclosure_fail_closed() {
    let s = exterior_scene();
    let mut settings = observed_settings();
    settings["field_observer"]["points"][0]["position_m"] = json!([0.003, 0.003, 0.003]);
    let plan = ScenePlan::from_request(&s, None, &settings).unwrap();
    assert!(plan.prepare_forward_f64(0).is_err());
    let mut s = exterior_scene();
    s["height_fields"][0]["heights_m"] = json!(vec![0.009; 9]);
    let settings = observed_settings();
    let plan = ScenePlan::from_request(&s, None, &settings).unwrap();
    assert!(plan.prepare_forward_f64(0).is_err());
}

#[test]
fn million_pixel_geometry_stays_compact_and_samples_locally() {
    let f = HeightField {
        id: "million-geometry-only".into(),
        material: 0,
        origin_m: [0.; 3],
        pitch_m: [0.001; 2],
        shape: [1024, 1024],
        heights_m: vec![0.002; 1024 * 1024],
    };
    f.validate(1).unwrap();
    let mut visited = 0usize;
    let mut total = 0.;
    f.for_each_fraction(
        &[0.5002, 0.5008, 0.5002, 0.5008, 0.0002, 0.0008],
        |fraction| {
            visited += 1;
            total += fraction;
        },
    );
    assert_eq!(visited, 1);
    assert_eq!(total, 1.);
    assert_eq!(
        f.heights_m.len() * std::mem::size_of::<f64>(),
        8 * 1024 * 1024
    );
}
fn indexed_scene() -> Value {
    let mut s = exterior_scene();
    let h = &mut s["height_fields"][0];
    h.as_object_mut().unwrap().remove("heights_m");
    h["height_levels_m"] = json!([0.001, 0.002]);
    h["payload_id"] = json!("height-bytes");
    s
}
#[test]
fn binary_payload_binds_exact_geometry_and_observed_native_output() {
    use metaclaw_harp::physical::height_field::IndexedHeightPayload;
    let s = indexed_scene();
    let bytes = [0, 1, 0, 1, 0, 1, 0, 1, 0];
    let payload = [IndexedHeightPayload {
        id: "height-bytes",
        indices: &bytes,
    }];
    let settings = observed_settings();
    let plan =
        ScenePlan::from_request_with_height_payloads(&s, None, &settings, &payload, 81, false)
            .unwrap();
    assert_eq!(plan.resource()["height_payload_raw_and_decoded_bytes"], 81);
    let refplan = ScenePlan::from_request(&exterior_scene(), None, &settings).unwrap();
    let a = plan.prepare_forward_f64(0).unwrap();
    let b = refplan.prepare_forward_f64(0).unwrap();
    assert_bits(&a.mesh.mass, &b.mesh.mass);
    assert_bits(&a.mesh.loss, &b.mesh.loss);
    let mut da = a.direct(64 << 20).unwrap();
    let mut db = b.direct(64 << 20).unwrap();
    let steps = a.pulse.len().min(64);
    da.advance(steps, || false).unwrap();
    db.advance(steps, || false).unwrap();
    assert_eq!(da.state().observer_dft, db.state().observer_dft);
    assert_eq!(da.surface_dft(), db.surface_dft());
    assert!(ScenePlan::from_request(&s, None, &settings).is_err());
}
#[test]
fn binary_payload_refuses_missing_duplicate_unused_budget_size_and_index() {
    use metaclaw_harp::physical::height_field::IndexedHeightPayload;
    let s = indexed_scene();
    let bytes = [0, 1, 0, 1, 0, 1, 0, 1, 0];
    let p = IndexedHeightPayload {
        id: "height-bytes",
        indices: &bytes,
    };
    let settings = json!({"duration_ns":0.1});
    for (payloads, budget) in [
        (vec![], 81),
        (vec![p, p], 162),
        (
            vec![IndexedHeightPayload {
                id: "unused",
                indices: &bytes,
            }],
            81,
        ),
        (vec![p], 80),
        (
            vec![IndexedHeightPayload {
                id: "height-bytes",
                indices: &bytes[..8],
            }],
            81,
        ),
        (
            vec![IndexedHeightPayload {
                id: "height-bytes",
                indices: &[3; 9],
            }],
            81,
        ),
    ] {
        assert!(
            ScenePlan::from_request_with_height_payloads(
                &s, None, &settings, &payloads, budget, false
            )
            .is_err()
        );
    }
    let mut bad = s.clone();
    bad["height_fields"][0]["material_id"] = json!("unknown");
    assert!(
        ScenePlan::from_request_with_height_payloads(&bad, None, &settings, &[p], 81, false)
            .is_err()
    );
    let mut bad = s.clone();
    bad["height_fields"][0]["height_levels_m"] = json!([null, 0.002]);
    assert!(
        ScenePlan::from_request_with_height_payloads(&bad, None, &settings, &[p], 81, false)
            .is_err()
    );
    let empty = exterior_scene();
    assert!(
        ScenePlan::from_request_with_height_payloads(&empty, None, &settings, &[p], 81, false)
            .is_err()
    );
}
#[test]
fn full_1024_squared_binary_payload_parses_without_large_grid_or_solve() {
    use metaclaw_harp::physical::height_field::IndexedHeightPayload;
    let mut s = indexed_scene();
    s["height_fields"][0]["shape"] = json!([1024, 1024]);
    s["height_fields"][0]["pitch_m"] = json!([0.001 / 1024., 0.001 / 1024.]);
    let levels: Vec<f64> = (0..256).map(|i| 0.001 + i as f64 * 0.000001).collect();
    s["height_fields"][0]["height_levels_m"] = json!(levels);
    let bytes: Vec<u8> = (0..1024 * 1024)
        .map(|i| ((i * 73 + (i / 1024) * 151) % 256) as u8)
        .collect();
    assert!(serde_json::to_vec(&s).unwrap().len() < 1024 * 1024);
    let payload = [IndexedHeightPayload {
        id: "height-bytes",
        indices: &bytes,
    }];
    let plan = ScenePlan::from_request_with_height_payloads(
        &s,
        None,
        &json!({"duration_ns":0.1}),
        &payload,
        9 * 1024 * 1024,
        true,
    )
    .unwrap();
    assert_eq!(plan.resource()["height_field_pixels"], 1048576);
    assert_eq!(
        plan.resource()["height_payload_raw_and_decoded_bytes"],
        9 * 1024 * 1024
    );
    assert_eq!(plan.resource()["grid_cells"], 8000);
    assert!(plan.prepare_device_forward(0).is_err()); /* Deliberately no propagation: grid does not spatially resolve those pixels. */
}
#[test]
fn global64_samples_match_full_coefficients_without_global_allocation() {
    use metaclaw_harp::{physical::sampler64::PhysicalSampler64, tiled_grid::Field};
    let m = [Material {
        id: "PLA".into(),
        epsilon_r: [2.57, 2.6, 2.7],
        mu_r: [1., 1.2, 1.3],
        sigma_s_m: 0.1287,
    }];
    let axes = core::array::from_fn(|a| (0..=10 + a).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
    for unaligned in [false, true] {
        let heights = [field(unaligned)];
        let mesh = PhysicalMesh::compile_with_height_fields(
            axes.clone(),
            &m,
            &[],
            &[],
            &heights,
            unaligned,
        )
        .unwrap();
        let sampler = PhysicalSampler64::new(&axes, &m, &[], &heights, unaligned).unwrap();
        for electric in [true, false] {
            let f = if electric {
                Field::Electric
            } else {
                Field::Magnetic
            };
            for t in 0..mesh.layout.count(electric) {
                let (c, q) = sampler.layout().decode(f, t as u64).unwrap();
                assert_eq!(
                    sampler.control(f, c, q).unwrap(),
                    mesh.control(t, !electric)
                );
                if electric {
                    let e = sampler.electric(c, q).unwrap();
                    for (x, y) in [
                        (e.mass, mesh.mass[t]),
                        (e.ie, mesh.ie[t]),
                        (e.loss, mesh.loss[t]),
                        (e.dielectric_loss, mesh.dielectric_loss[t]),
                    ] {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                } else {
                    assert_eq!(
                        sampler.magnetic(c, q).unwrap().to_bits(),
                        mesh.sh[t].to_bits()
                    );
                }
            }
        }
        assert!(sampler.electric(3, [0; 3]).is_err());
        assert!(sampler.magnetic(0, [u64::MAX; 3]).is_err());
    }
}
#[test]
fn exterior_cpml_and_compact_pec_match_legacy_rows_and_edges() {
    use metaclaw_harp::{
        Layout,
        physical::{
            CpmlSettings,
            boundary64::{PecBoxes64, exterior_cpml},
            cpml_profiles_for_axes,
        },
        tiled_grid::Field,
    };
    let axes = core::array::from_fn(|a| (0..=10 + a).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
    let layout = Layout::new(axes.each_ref().map(|a| a.len() - 1)).unwrap();
    let settings = CpmlSettings {
        reflection: 1e-8,
        kappa: 5.,
        alpha_rate: 1e10,
        grading_order: 3.,
    };
    let layers = [[2, 1], [1, 2], [2, 2]];
    let old = cpml_profiles_for_axes(&axes, layout, 1e-13, layers, settings).unwrap();
    let p = exterior_cpml(&axes, 1e-13, layers, settings).unwrap();
    let mut new = Vec::new();
    for a in 0..3 {
        for row in p.electric[a].iter().chain(&p.magnetic[a]) {
            new.extend(row);
        }
    }
    assert_bits(&old, &new);
    let bounds = [
        [0.002, 0.005, 0.002, 0.003, 0.004, 0.004],
        [0.003, 0.005, 0.005, 0.007, 0.005, 0.007],
    ];
    let pec = PecBoxes64::new(&axes, &bounds).unwrap();
    let mut explicit = vec![false; layout.count(true)];
    for b in bounds {
        let limits: [[usize; 2]; 3] = core::array::from_fn(|a| {
            core::array::from_fn(|s| {
                axes[a]
                    .iter()
                    .position(|v| (*v - b[2 * a + s]).abs() <= 1e-12)
                    .unwrap()
            })
        });
        for c in 0..3 {
            if limits[c][0] == limits[c][1] {
                continue;
            }
            for x in limits[0][0]..limits[0][1] + usize::from(c != 0) {
                for y in limits[1][0]..limits[1][1] + usize::from(c != 1) {
                    for z in limits[2][0]..limits[2][1] + usize::from(c != 2) {
                        explicit[layout
                            .electric_index(c, [x as i32, y as i32, z as i32])
                            .unwrap()] = true;
                    }
                }
            }
        }
    }
    for (i, want) in explicit.iter().enumerate() {
        let (c, q) = pec.layout().decode(Field::Electric, i as u64).unwrap();
        assert_eq!(pec.electric_pec(c, q).unwrap(), *want);
    }
    assert!(PecBoxes64::new(&axes, &[[0., 0.001, 0., 0.001, 0., 0.]]).is_err());
    assert!(exterior_cpml(&axes, 1e-13, [[usize::MAX, 1]; 3], settings).is_err());
}
#[test]
fn unit_mu_fast_path_is_bitwise_for_every_magnetic_control() {
    use metaclaw_harp::{physical::sampler64::PhysicalSampler64,tiled_grid::Field};
    let axes=core::array::from_fn(|a|(0..=10+a).map(|i|i as f64*0.001).collect::<Vec<_>>());
    let m=[Material{id:"PLA".into(),epsilon_r:[2.57;3],mu_r:[1.;3],sigma_s_m:0.1287}];let h=[field(true)];
    let mesh=PhysicalMesh::compile_with_height_fields(axes.clone(),&m,&[],&[],&h,true).unwrap();let sampler=PhysicalSampler64::new(&axes,&m,&[],&h,true).unwrap();
    for i in 0..mesh.sh.len(){let(c,q)=sampler.layout().decode(Field::Magnetic,i as u64).unwrap();assert_eq!(sampler.magnetic(c,q).unwrap().to_bits(),mesh.sh[i].to_bits());}
}
