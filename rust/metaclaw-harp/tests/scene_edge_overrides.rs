use metaclaw_harp::{
    edge_hodge::omega_max,
    float64::{Coefficients, update_e_cell, update_h_cell},
    scene::{PreparedScene, ScenePlan},
};
use serde_json::{Value, json};

fn scene() -> Value {
    let axis: Vec<_> = (0..=6).map(|i| i as f64 * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"overrides","revision":0,"name":"Sparse metric fixture","units":"m","provenance":{},
        "materials":[{"id":"air","epsilon_r":1.,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.}}],
        "dielectrics":[],"conductors":[
          {"id":"neg","kind":"sheet","role":"fixed","bounds_m":[0.001,0.002,0.001,0.002,0.002,0.002]},
          {"id":"pos","kind":"sheet","role":"fixed","bounds_m":[0.001,0.002,0.001,0.002,0.003,0.003]},
          {"id":"extra","kind":"sheet","role":"fixed","bounds_m":[0.003,0.004,0.003,0.004,0.003,0.003]}],
        "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50.,
          "positive_conductor_ids":["pos"],"negative_conductor_ids":["neg"],"sheet_bounds_m":[0.001,0.002,0.001,0.001,0.002,0.003],
          "integration_line_m":[[0.0015,0.001,0.003],[0.0015,0.001,0.002]],"deembed_m":0.}],
        "frequencies_hz":[1e9],"targets":[{"id":"f","start_hz":1e9,"stop_hz":1e9,"max_s11_db":-1.,"weight":1.}],
        "mesh":{"axes_m":{"x":axis,"y":axis,"z":axis},"pml_cells":1},"boundary":{"type":"faces","padding_m":0.001,
          "faces":{"x_low":"pec","x_high":"pec","y_low":"pec","y_high":"pec","z_low":"pec","z_high":"pec"}}})
}

fn empty() -> Value {
    json!({"schema":"metaclaw.edge-overrides/1","pec_edges":[],"mass_scale_edges":[],"mass_scales":[],"sh_scale_faces":[],"sh_scales":[]})
}

fn prepare(scene: &Value) -> Result<PreparedScene, String> {
    ScenePlan::from_request(scene, None, &json!({"duration_ns":0.02}))?.prepare_forward(0)
}

#[test]
fn overrides_reproduce_pec_and_rescale_only_requested_metrics() {
    let mut source = scene();
    let base = prepare(&source).unwrap();
    source["conductors"].as_array_mut().unwrap().pop();
    source["edge_overrides"] = empty();
    source["edge_overrides"]["pec_edges"] =
        json!([[0, 3, 3, 3], [0, 3, 4, 3], [1, 3, 3, 3], [1, 4, 3, 3]]);
    let restored = prepare(&source).unwrap();
    assert_eq!(base.mesh.pec, restored.mesh.pec);
    assert_eq!(base.mesh.mass, restored.mesh.mass);
    assert_eq!(base.mesh.ie, restored.mesh.ie);
    assert_eq!(base.mesh.sh, restored.mesh.sh);
    assert_eq!(base.g_geometry, restored.g_geometry);

    source["edge_overrides"]["mass_scale_edges"] = json!([[2, 4, 4, 3]]);
    source["edge_overrides"]["mass_scales"] = json!([2.]);
    let changed = prepare(&source).unwrap();
    let edge = base.mesh.layout.electric_index(2, [4, 4, 3]).unwrap();
    assert_eq!(changed.mesh.mass[edge], 2. * base.mesh.mass[edge]);
    assert_eq!(changed.mesh.ie[edge], 1. / changed.mesh.mass[edge].sqrt());
    assert_eq!(changed.mesh.loss, base.mesh.loss);
    assert_eq!(changed.ca, base.ca);
    assert_eq!(changed.cb, base.cb);
}

#[test]
fn malformed_and_driven_overrides_are_refused() {
    for (key, value, message) in [
        ("schema", json!("invalid"), "unknown schema"),
        (
            "pec_edges",
            json!([[0, 0, 0, 0]]),
            "index outside native storage",
        ),
        (
            "pec_edges",
            json!([[0, 3, 3, 3], [0, 3, 3, 3]]),
            "duplicate entry",
        ),
        (
            "pec_edges",
            json!([[2, 1, 1, 2]]),
            "overlaps a driven port edge",
        ),
        ("mass_scales", json!([1.]), "list lengths differ"),
    ] {
        let mut source = scene();
        source["edge_overrides"] = empty();
        source["edge_overrides"][key] = value;
        assert!(prepare(&source).err().unwrap().contains(message));
    }
}

#[test]
fn scales_refuse_conflicts_ranges_and_incompatible_edge_correction() {
    let mut source = scene();
    source["edge_overrides"] = empty();
    source["edge_overrides"]["mass_scale_edges"] = json!([[2, 4, 4, 3]]);
    source["edge_overrides"]["mass_scales"] = json!([0.9]);
    assert!(
        prepare(&source)
            .err()
            .unwrap()
            .contains("mass scale must be finite")
    );
    source["edge_overrides"]["mass_scales"] = json!([2.]);
    source["edge_overrides"]["pec_edges"] = json!([[2, 4, 4, 3]]);
    assert!(
        prepare(&source)
            .err()
            .unwrap()
            .contains("both PEC and scaled")
    );
    source["edge_overrides"]["pec_edges"] = json!([]);
    source["edge_overrides"]["sh_scale_faces"] = json!([[1, 3, 3, 3]]);
    source["edge_overrides"]["sh_scales"] = json!([4.01]);
    assert!(
        prepare(&source)
            .err()
            .unwrap()
            .contains("sh scale must be finite")
    );
    source["edge_overrides"]["sh_scales"] = json!([1.2]);
    let settings = json!({"duration_ns":0.02,
        "thin_conductor_edges":{"method":"singular_hodge_v1","radius_m":1e-5}});
    assert!(
        ScenePlan::from_request(&source, None, &settings)
            .err()
            .unwrap()
            .contains("edge_overrides cannot be combined")
    );
}

#[test]
fn sh_scale_two_admitted_only_with_reduced_dt() {
    let mut source = scene();
    source["edge_overrides"] = empty();
    source["edge_overrides"]["sh_scale_faces"] = json!([[1, 3, 3, 3]]);
    source["edge_overrides"]["sh_scales"] = json!([2.]);
    assert!(prepare(&source).err().unwrap().contains("scaled CFL bound"));
    let reduced = json!({"duration_ns":0.02,"dt_scale":0.5});
    let mesh = ScenePlan::from_request(&source, None, &reduced)
        .unwrap().prepare_forward(0).unwrap();
    assert!(mesh.dt * 2. < mesh.mesh.cfl_limit());
}

#[test]
fn magnetic_face_has_the_four_documented_incident_edges() {
    let base = prepare(&scene()).unwrap();
    let mesh = &base.mesh;
    let l = &mesh.layout;
    let profiles = [1., 0., 0.].repeat(l.profile_rows());
    let unit = vec![1.; l.count(true)];
    let c = Coefficients {
        widths: &mesh.widths,
        sh: &mesh.sh,
        ie: &mesh.ie,
        ca: &unit,
        cb: &unit,
        profiles: &profiles,
        pec: &mesh.pec,
    };
    for a in 0..3 {
        let face = l.magnetic_index(a, [3, 3, 3]).unwrap();
        let b = (a + 1) % 3;
        let d = (a + 2) % 3;
        let mut qb = [3; 3];
        qb[b] += 1;
        let mut qd = [3; 3];
        qd[d] += 1;
        let incident = [(d, [3; 3]), (d, qb), (b, [3; 3]), (b, qd)]
            .map(|(a, q)| l.electric_index(a, q).unwrap());
        let mut e = vec![0.; l.count(true)];
        for t in 0..e.len() {
            e[t] = 1.;
            assert_eq!(
                update_h_cell(face, l, base.dt, &c, &e, 0., [0.; 2]).value != 0.,
                incident.contains(&t)
            );
            e[t] = 0.;
        }
    }
}

#[test]
fn scaled_closed_box_preserves_energy_and_respects_curl_bound() {
    let mut source = scene();
    let base = prepare(&source).unwrap();
    source["edge_overrides"] = empty();
    source["edge_overrides"]["mass_scale_edges"] = json!([
        [2, 3, 3, 2],
        [2, 3, 3, 3],
        [2, 4, 3, 2],
        [2, 4, 3, 3],
        [0, 2, 3, 4],
        [1, 3, 2, 4],
        [0, 3, 3, 4]
    ]);
    source["edge_overrides"]["mass_scales"] =
        json!([1.5, 1.5, 1.5, 1.5, 1. / 0.3, 1. / 0.3, 1. / 0.3]);
    let shell2: Vec<_> = (2..=4)
        .flat_map(|p| [[0, 1, p, 4], [0, 4, p, 4], [1, p, 1, 4], [1, p, 4, 4]])
        .collect();
    for q in &shell2 {
        source["edge_overrides"]["mass_scale_edges"]
            .as_array_mut()
            .unwrap()
            .push(json!(q));
        source["edge_overrides"]["mass_scales"]
            .as_array_mut()
            .unwrap()
            .push(json!(1.2));
    }
    let electric_only = prepare(&source).unwrap();
    let bound = omega_max(&base.mesh).unwrap();
    assert!(omega_max(&electric_only.mesh).unwrap() <= bound);
    source["edge_overrides"]["sh_scale_faces"] =
        json!([[1, 3, 3, 2], [1, 3, 3, 3], [0, 4, 3, 2], [0, 4, 3, 3]]);
    source["edge_overrides"]["sh_scales"] = json!([
        1.5_f64.sqrt(),
        1.5_f64.sqrt(),
        1.5_f64.sqrt(),
        1.5_f64.sqrt()
    ]);
    for [c, i, j, k] in shell2 {
        source["edge_overrides"]["sh_scale_faces"]
            .as_array_mut()
            .unwrap()
            .push(json!([1 - c, i, j, k]));
        source["edge_overrides"]["sh_scales"]
            .as_array_mut()
            .unwrap()
            .push(json!(1.2_f64.sqrt()));
    }
    let changed = prepare(&source).unwrap();
    let mesh = &changed.mesh;
    assert!(omega_max(mesh).unwrap() <= bound * 1.2248);
    let l = &mesh.layout;
    let dt = 0.8 * mesh.cfl_limit();
    let profiles = [1., 0., 0.].repeat(l.profile_rows());
    let ca = vec![1.; l.count(true)];
    let cb = vec![dt; l.count(true)];
    let c = Coefficients {
        widths: &mesh.widths,
        sh: &mesh.sh,
        ie: &mesh.ie,
        ca: &ca,
        cb: &cb,
        profiles: &profiles,
        pec: &mesh.pec,
    };
    let mut state = 7u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    let mut e: Vec<_> = mesh
        .pec
        .iter()
        .map(|&p| if p == 0 { next() } else { 0. })
        .collect();
    let mut h: Vec<_> = mesh.sh.iter().map(|_| next()).collect();
    let advance = |e: &mut [f64], h: &mut [f64]| {
        let mut cross = 0.;
        for (t, value) in h.iter_mut().enumerate() {
            let new = update_h_cell(t, l, dt, &c, e, *value, [0.; 2]).value;
            cross += new * *value;
            *value = new;
        }
        let energy = (e.iter().map(|v| v * v).sum::<f64>() + cross) / 2.;
        for (t, value) in e.iter_mut().enumerate() {
            *value = update_e_cell(t, l, &c, h, *value, [0.; 2]).value;
        }
        energy
    };
    let initial = advance(&mut e, &mut h);
    let mut largest = 0_f64;
    for _ in 0..20_000 {
        largest = largest.max((advance(&mut e, &mut h) / initial - 1.).abs());
    }
    eprintln!("maximum relative energy drift {largest:.17e}");
    assert!(largest <= 1e-10);
}
