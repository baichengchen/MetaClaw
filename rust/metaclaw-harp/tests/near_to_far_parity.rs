//! Parity of `near_to_far` against the retained Python solver.
//!
//! Fixtures come from `tools/gen_near_to_far_fixtures.py`, which runs the
//! Python `flux_surface`, `Evaluator._prepare_surface`/`collect_observables`
//! and `near_to_far` code itself. Comparison classes used below:
//!
//! * `exact`: integers, flags, strings, JSON records and error messages.
//! * `bitwise`: `f64` equality (signed zeros compare equal).
//! * `rel`: `max_i |a_i - b_i| / max_i |b_i| <= 1e-12`, i.e. relative to the
//!   largest magnitude of the compared array (plain relative error for a
//!   scalar). Used where NumPy evaluates complex products with fused
//!   multiply-add SIMD loops, complex `abs` by its scaled formula, LAPACK
//!   eigenvalues (`leggauss`) or BLAS products (`transform`).
//!
//! Every test prints its maximum observed differences (`--nocapture`).
use metaclaw_harp::{
    Layout,
    near_to_far::{
        Complex64 as C, EmbeddedPatterns, FarField, HomogeneousMedium, HuygensBox, MonitorTail,
        PhasorConvention, RadiationMonitors, SampleClock, SceneBounds, SurfaceError, SurfaceFields,
        YeeLattice, YeeSurfaceSampler, angular_grid, declared, energy_box_fractions,
        huygens::{AngularGrid, gauss_legendre},
        radiation_request_token, rectangular_box, scene_axes, select, select_declared, transform,
        validate_bounds, validate_boxes,
    },
    physical::{Material, PhysicalMesh, PhysicalPort, Solid, SurfaceGeometry},
    power::PowerPlan,
};
use serde_json::{Value, json};
use std::cell::RefCell;

const REL: f64 = 1e-12;

fn load(name: &str) -> Value {
    let path = format!(
        "{}/tests/fixtures/near_to_far/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn fs(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(f).collect()
}
fn fs_nested(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(items) => items.iter().flat_map(fs_nested).collect(),
        other => vec![f(other)],
    }
}
fn us(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}
fn cs(v: &Value) -> Vec<C> {
    fs(v)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| C { re: p[0], im: p[1] })
        .collect()
}
fn c3(v: &Value) -> Vec<[C; 3]> {
    cs(v).as_chunks::<3>().0.to_vec()
}
fn v3(v: &Value) -> Vec<[f64; 3]> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let p = fs(p);
            [p[0], p[1], p[2]]
        })
        .collect()
}
fn b32(v: &Value) -> [[f64; 2]; 3] {
    let x = fs_nested(v);
    [[x[0], x[1]], [x[2], x[3]], [x[4], x[5]]]
}
fn flat3(v: &[[C; 3]]) -> Vec<C> {
    v.iter().flatten().copied().collect()
}
fn reals(v: &[C]) -> Vec<f64> {
    v.iter().flat_map(|z| [z.re, z.im]).collect()
}
fn synthetic(m: usize, f: usize) -> C {
    C {
        re: ((m * 7919 + f * 104729 + 13) % 2003) as f64 / 2003. - 0.5,
        im: ((m * 6007 + f * 3001 + 7) % 1999) as f64 / 1999. - 0.5,
    }
}

thread_local! {
    static REPORT: RefCell<Vec<(String, f64)>> = const { RefCell::new(Vec::new()) };
}

fn record(label: &str, value: f64) {
    REPORT.with(|r| r.borrow_mut().push((label.to_owned(), value)));
}

fn print_report(test: &str) {
    REPORT.with(|r| {
        for (label, value) in r.borrow_mut().drain(..) {
            println!("[{test}] {label}: max difference {value:.3e}");
        }
    });
}

/// `bitwise`: identical values (signed zeros equal).
fn bitwise(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let mut worst = 0f64;
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(a == b, "{label}[{i}]: {a:e} != {b:e}");
        worst = worst.max((a - b).abs());
    }
    record(&format!("{label} (bitwise)"), worst);
}

/// `rel`: relative to the array's largest expected magnitude.
fn rel(label: &str, actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let scale = expected.iter().fold(0f64, |m, v| m.max(v.abs()));
    let scale = if scale == 0. { 1. } else { scale };
    let worst = actual
        .iter()
        .zip(expected)
        .fold(0f64, |m, (a, b)| m.max((a - b).abs() / scale));
    assert!(worst <= REL, "{label}: relative difference {worst:e}");
    record(&format!("{label} (rel)"), worst);
    worst
}

/// JSON equality; numbers compare as `f64` (exact) and integers exactly.
fn json_exact(path: &str, actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(a), Value::Object(b)) => {
            let mut ka: Vec<_> = a.keys().collect();
            let mut kb: Vec<_> = b.keys().collect();
            ka.sort();
            kb.sort();
            assert_eq!(ka, kb, "{path}: keys");
            for k in kb {
                json_exact(&format!("{path}.{k}"), &a[k], &b[k]);
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: length");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                json_exact(&format!("{path}[{i}]"), x, y);
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            assert_eq!(a.as_f64(), b.as_f64(), "{path}");
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

fn error_of(e: &SurfaceError) -> Value {
    match e {
        SurfaceError::Invalid(m) => json!(["ValueError", m]),
        SurfaceError::Unsupported(m) => json!(["UnsupportedSurfaceError", m]),
    }
}

// ------------------------------------------------------------- monitors

struct MonitorFixture {
    data: Value,
    axes: [Vec<f64>; 3],
    mesh: PhysicalMesh,
}

/// A layout-true mesh carrying the Python metric only where it is probed.
fn monitor_fixture(name: &str) -> MonitorFixture {
    let data = load(name);
    let axes: [Vec<f64>; 3] = core::array::from_fn(|a| fs(&data["axes"][a]));
    let layout = Layout::new(axes.each_ref().map(|a| a.len() - 1)).unwrap();
    let (ne, nh) = (layout.count(true), layout.count(false));
    let mut mesh = PhysicalMesh {
        widths: axes
            .iter()
            .flat_map(|a| a.windows(2).map(|w| w[1] - w[0]))
            .collect(),
        axes: axes.clone(),
        layout,
        sh: vec![f64::NAN; nh],
        ie: vec![f64::NAN; ne],
        mass: vec![f64::NAN; ne],
        loss: vec![0.; ne],
        copper_loss: vec![0.; ne],
        dielectric_loss: vec![0.; ne],
        pec: vec![0; ne],
        h_excluded: vec![0; nh],
        minimum_epsilon: 1.,
        minimum_mu: 1.,
    };
    let indices = us(&data["indices"]);
    let magnetic = us(&data["magnetic"]);
    for (j, metric) in fs(&data["probe_metric"]).into_iter().enumerate() {
        if magnetic[j] == 1 {
            mesh.sh[indices[j]] = metric;
        } else {
            mesh.ie[indices[j]] = metric;
        }
    }
    let loss = us(&data["loss_indices"]);
    for (k, &i) in loss.iter().enumerate() {
        mesh.loss[i] = f(&data["loss_rate"][k]);
        mesh.copper_loss[i] = f(&data["copper_loss"][k]);
        mesh.dielectric_loss[i] = f(&data["dielectric_loss"][k]);
    }
    MonitorFixture { data, axes, mesh }
}

fn prepared(fx: &MonitorFixture) -> RadiationMonitors {
    let scene = SceneBounds::from_scene(&fx.data["scene"]).unwrap();
    let request = declared(&fx.data["case"]).unwrap();
    let selections = select_declared(&fx.axes, &scene, &request).unwrap();
    RadiationMonitors::prepare(
        &fx.mesh,
        &selections,
        request.collection_declared(),
        MonitorTail::default(),
    )
    .unwrap()
}

fn check_monitor(name: &str) {
    let fx = monitor_fixture(name);
    let d = &fx.data;
    let scene = SceneBounds::from_scene(&d["scene"]).unwrap();
    let request = declared(&d["case"]).unwrap();
    let selections = select_declared(&fx.axes, &scene, &request).unwrap();
    let expected: Vec<&Value> = d["selections"].as_array().unwrap().iter().collect();
    assert_eq!(selections.len(), expected.len());
    for (s, e) in selections.iter().zip(expected) {
        json_exact("selection", &s.to_json(), e);
    }
    let plan = prepared(&fx);
    assert_eq!(plan.indices, us(&d["indices"]), "probe indices");
    let magnetic: Vec<bool> = us(&d["magnetic"]).iter().map(|m| *m == 1).collect();
    assert_eq!(plan.magnetic, magnetic, "magnetic flags");
    bitwise("scales", &plan.scales, &fs(&d["scales"]));
    assert_eq!(plan.loss_indices, us(&d["loss_indices"]));
    let starts = &d["starts"];
    assert_eq!(
        [
            plan.loss_start,
            plan.skin_start,
            plan.mode_start,
            plan.zero_start
        ],
        ["loss", "skin", "mode", "zero"].map(|k| starts[k].as_u64().unwrap() as usize)
    );
    let monitors = d["monitors"].as_array().unwrap();
    assert_eq!(plan.boxes.len(), monitors.len());
    for (b, m) in plan.boxes.iter().zip(monitors) {
        assert_eq!(b.ordinal, m["ordinal"].as_u64().unwrap() as usize);
        assert_eq!(b.field_dofs, m["field_dofs"].as_u64().unwrap() as usize);
        assert_eq!(
            b.new_field_dofs,
            m["new_field_dofs"].as_u64().unwrap() as usize
        );
        assert_eq!(
            b.shared_field_dofs,
            m["shared_field_dofs"].as_u64().unwrap() as usize
        );
        json_exact("bounds", &json!(b.selection.bounds_m), &m["bounds_m"]);
        let terms = m["terms"].as_array().unwrap();
        assert_eq!(b.terms.len(), terms.len());
        let ids: Vec<usize> = b.terms.iter().flat_map(|t| [t.e, t.h0, t.h1]).collect();
        let eids: Vec<usize> = terms
            .iter()
            .flat_map(|t| {
                (0..3)
                    .map(|k| t[k].as_u64().unwrap() as usize)
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(ids, eids, "term probe ids");
        let w: Vec<f64> = b.terms.iter().flat_map(|t| [t.w0, t.w1, t.area]).collect();
        let ew: Vec<f64> = terms
            .iter()
            .flat_map(|t| [f(&t[3]), f(&t[4]), f(&t[5])])
            .collect();
        bitwise(&format!("box {} weights/areas", b.ordinal), &w, &ew);
    }
    let nf = d["frequencies_hz"].as_array().unwrap().len();
    json_exact(
        "surface_flux_monitor",
        &plan.preparation_record(nf),
        &d["preparation"]["surface_flux_monitor"],
    );
    json_exact(
        "radiation_monitors",
        &plan.monitors_record(nf),
        &d["preparation"]["radiation_monitors"],
    );
    // The case-level entry point (with its default budget) is the same plan.
    let mut case = d["case"].clone();
    case["scene"] = d["scene"].clone();
    let whole = RadiationMonitors::from_case(&fx.mesh, &case, MonitorTail::default(), nf).unwrap();
    assert_eq!(whole.indices, plan.indices);
    case["max_power_accumulator_bytes"] = json!(plan.indices.len() * nf * 16 - 1);
    assert_eq!(
        RadiationMonitors::from_case(&fx.mesh, &case, MonitorTail::default(), nf)
            .err()
            .map(|e| e.to_string()),
        Some(
            "Requested physical power monitors exceed their explicit accumulator memory budget"
                .into()
        )
    );
    // The executor monitor is exactly this gather.
    let monitor = plan.surface_monitor();
    assert_eq!(monitor.indices.len(), monitor.scales.len());
    assert!(monitor.scales.iter().all(|s| s.is_finite() && *s > 0.));

    // Post-processing over exact rational DFT samples.
    let dft: Vec<C> = (0..plan.indices.len())
        .flat_map(|m| (0..nf).map(move |f| synthetic(m, f)))
        .collect();
    let port: Vec<C> = d["port_spectrum"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(cs)
        .collect();
    let s = plan
        .power_spectra(
            &dft,
            &port,
            &fx.mesh.copper_loss,
            &fx.mesh.dielectric_loss,
            None,
        )
        .unwrap();
    let post = &d["post"];
    for (label, actual) in [
        ("radiated_power_spectral", &s.radiated),
        ("accepted_power_spectral", &s.accepted),
        ("incident_power_spectral", &s.incident),
        ("copper_power_spectral", &s.copper),
        ("dielectric_power_spectral", &s.dielectric),
        ("prad_over_pinc", &s.prad_over_pinc),
        ("pcu_over_pinc", &s.pcu_over_pinc),
        ("pdiel_over_pinc", &s.pdiel_over_pinc),
        (
            "power_balance_fraction_incident",
            &s.power_balance_fraction_incident,
        ),
    ] {
        rel(label, actual, &fs(&post[label]));
    }
    bitwise(
        "surface_bounds_m",
        &s.surface_bounds_m.concat(),
        &fs_nested(&post["surface_bounds_m"]),
    );
    if plan.collection_declared {
        let rows = post["radiation_monitor_power_spectral"].as_array().unwrap();
        assert_eq!(rows.len(), s.monitor_radiated.len());
        for (i, (a, e)) in s.monitor_radiated.iter().zip(rows).enumerate() {
            rel(&format!("radiation_monitor_power_spectral[{i}]"), a, &fs(e));
        }
        assert_eq!(
            plan.boxes.iter().map(|b| b.terms.len()).collect::<Vec<_>>(),
            us(&post["radiation_monitor_quadrature_terms"])
        );
        assert_eq!(
            plan.boxes.iter().map(|b| b.field_dofs).collect::<Vec<_>>(),
            us(&post["radiation_monitor_field_dofs"])
        );
        assert_eq!(
            plan.boxes
                .iter()
                .map(|b| b.new_field_dofs)
                .collect::<Vec<_>>(),
            us(&post["radiation_monitor_new_field_dofs"])
        );
        let bounds: Vec<f64> = plan
            .boxes
            .iter()
            .flat_map(|b| b.selection.bounds_m.concat())
            .collect();
        bitwise(
            "radiation_monitor_bounds_m",
            &bounds,
            &fs_nested(&post["radiation_monitor_bounds_m"]),
        );
    } else {
        assert!(post.get("radiation_monitor_power_spectral").is_none());
    }
    let frequencies = fs(&d["frequencies_hz"]);
    let response = s.power_response(&frequencies).unwrap();
    let expected = &post["power_response"];
    for key in [
        "schema",
        "frequencies_hz",
        "normalization",
        "raw_units",
        "raw_transform",
        "convergence_qualified",
    ] {
        json_exact(key, &response[key], &expected[key]);
    }
    for group in ["raw_spectral", "normalized_power_w"] {
        for channel in ["incident", "accepted", "radiated", "copper", "dielectric"] {
            rel(
                &format!("{group}.{channel}"),
                &fs(&response[group][channel]),
                &fs(&expected[group][channel]),
            );
        }
    }
    print_report(name);
}

#[test]
fn monitor_explicit_box() {
    check_monitor("monitor_explicit.json");
}

#[test]
fn monitor_ordered_collection() {
    check_monitor("monitor_collection.json");
}

#[test]
fn monitor_default_box() {
    check_monitor("monitor_default.json");
}

/// The scene construction equals the frozen patch `PowerPlan` quadrature on a
/// natively compiled mesh (independent of the Python metric values).
#[test]
fn monitor_matches_power_plan_on_compiled_mesh() {
    let d = load("monitor_explicit.json");
    let axes: [Vec<f64>; 3] = core::array::from_fn(|a| fs(&d["axes"][a]));
    let bodies: Vec<[f64; 6]> = ["conductors", "dielectrics"]
        .iter()
        .flat_map(|k| d["scene"][k].as_array().unwrap().iter())
        .map(|r| {
            let b = fs(&r["bounds_m"]);
            [b[0], b[1], b[2], b[3], b[4], b[5]]
        })
        .collect();
    let material = Material {
        id: "vacuum".into(),
        epsilon_r: [1.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.,
    };
    let solids: Vec<Solid> = bodies
        .iter()
        .enumerate()
        .map(|(i, b)| Solid {
            id: format!("body{i}"),
            material: 0,
            bounds: *b,
        })
        .collect();
    let mesh = PhysicalMesh::compile(axes.clone(), &[material], &solids, &[]).unwrap();
    let port = PhysicalPort {
        indices: vec![],
        g: vec![],
        g_geometry: vec![],
        weights: vec![],
        u: vec![],
        metric: 1.,
        zero_indices: vec![],
    };
    let skin = SurfaceGeometry {
        indices: vec![],
        areas: vec![],
        area_over_mass: vec![],
        faces: vec![],
        sigma_s_m: 0.,
        original_mass: vec![],
    };
    let sheet = fs(&d["scene"]["ports"][0]["sheet_bounds_m"]);
    let sheet = [sheet[0], sheet[1], sheet[2], sheet[3], sheet[4], sheet[5]];
    let scene = SceneBounds {
        geometry: bodies.clone(),
        sources: Some(vec![sheet]),
        pml_cells: d["scene"]["mesh"]["pml_cells"].as_u64().unwrap() as usize,
    };
    let explicit = {
        let b = fs(&d["case"]["settings"]["radiation_flux_box_m"]);
        [b[0], b[1], b[2], b[3], b[4], b[5]]
    };
    for requested in [None, Some(explicit)] {
        let selection = select(&axes, &scene, requested.as_ref(), "radiation_flux_box_m").unwrap();
        let ours =
            RadiationMonitors::prepare(&mesh, &[selection], false, MonitorTail::default()).unwrap();
        let frozen = PowerPlan::compile(
            &mesh,
            &solids,
            &port,
            sheet,
            &skin,
            scene.pml_cells,
            requested.as_slice(),
        )
        .unwrap();
        assert_eq!(ours.indices, frozen.indices);
        assert_eq!(ours.magnetic, frozen.magnetic);
        bitwise("PowerPlan scales", &ours.scales, &frozen.scales);
        let a: Vec<f64> = ours.boxes[0]
            .terms
            .iter()
            .flat_map(|t| [t.e as f64, t.h0 as f64, t.h1 as f64, t.w0, t.w1, t.area])
            .collect();
        let b: Vec<f64> = frozen.boxes[0].terms.iter().flatten().copied().collect();
        bitwise("PowerPlan terms", &a, &b);
    }
    print_report("power_plan");
}

// -------------------------------------------------- requests and selection

#[test]
fn requests_selection_fractions_and_tokens() {
    let d = load("selection_cases.json");
    let ok_or_error = |r: Result<Value, SurfaceError>| match r {
        Ok(v) => json!(["ok", v]),
        Err(e) => error_of(&e),
    };
    for row in d["validate_bounds"].as_array().unwrap() {
        let got =
            ok_or_error(validate_bounds(&row["value"], "radiation_flux_box_m").map(|b| json!(b)));
        json_exact("validate_bounds", &got, &row["result"]);
    }
    for row in d["validate_boxes"].as_array().unwrap() {
        let got = ok_or_error(validate_boxes(&row["value"]).map(|b| json!(b)));
        json_exact("validate_boxes", &got, &row["result"]);
    }
    for row in d["declared"].as_array().unwrap() {
        let got = ok_or_error(declared(&row["case"]).map(|r| json!([r.single, r.boxes])));
        json_exact(&format!("declared {}", row["case"]), &got, &row["result"]);
    }
    for row in d["select"].as_array().unwrap() {
        let scene = &row["scene"];
        let got = ok_or_error((|| {
            let bounds = SceneBounds::from_scene(scene)?;
            let axes = scene_axes(scene)?;
            let requested = (!row["requested"].is_null())
                .then(|| validate_bounds(&row["requested"], "radiation_flux_box_m"))
                .transpose()?;
            Ok(select(&axes, &bounds, requested.as_ref(), "radiation_flux_box_m")?.to_json())
        })());
        json_exact(&format!("select {}", row["label"]), &got, &row["result"]);
    }
    let axes: Vec<Vec<f64>> = d["axes_fraction"]
        .as_array()
        .unwrap()
        .iter()
        .map(fs)
        .collect();
    for row in d["energy_box_fractions"].as_array().unwrap() {
        let got = energy_box_fractions(
            [&axes[0], &axes[1], &axes[2]],
            row["magnetic"].as_bool().unwrap(),
            row["component"].as_u64().unwrap() as usize,
            b32(&row["bounds"]),
        );
        for (a, e) in got.iter().zip(row["fractions"].as_array().unwrap()) {
            bitwise("energy_box_fractions", a, &fs(e));
        }
    }
    for row in d["tokens"].as_array().unwrap() {
        assert_eq!(
            radiation_request_token(&row["case"]),
            row["token"].as_str().unwrap()
        );
    }
    print_report("selection");
}

// ------------------------------------------------------------ transforms

fn fixture_box(b: &Value) -> HuygensBox {
    HuygensBox::new(
        b32(&b["bounds"]),
        v3(&b["points"]),
        v3(&b["normals"]),
        fs(&b["weights"]),
    )
    .unwrap()
}

fn fixture_grid(g: &Value, shape: [usize; 2]) -> AngularGrid {
    AngularGrid::new(
        fs_nested(&g["theta"]),
        fs_nested(&g["phi"]),
        fs_nested(&g["weights_sr"]),
        shape,
    )
    .unwrap()
}

#[test]
fn quadrature_transform_metrics_and_embedded_patterns() {
    let d = load("ntff_transform.json");
    for row in d["gauss"].as_array().unwrap() {
        let order = row["order"].as_u64().unwrap() as usize;
        let (x, w) = gauss_legendre(order).unwrap();
        rel(&format!("leggauss({order}) nodes"), &x, &fs(&row["nodes"]));
        rel(
            &format!("leggauss({order}) weights"),
            &w,
            &fs(&row["weights"]),
        );
    }
    for row in d["grids"].as_array().unwrap() {
        let (nt, np) = (
            row["n_theta"].as_u64().unwrap() as usize,
            row["n_phi"].as_u64().unwrap() as usize,
        );
        let g = angular_grid(nt, np).unwrap();
        rel("angular_grid theta", g.theta(), &fs_nested(&row["theta"]));
        bitwise("angular_grid phi", g.phi(), &fs_nested(&row["phi"]));
        rel(
            "angular_grid weights",
            g.weights_sr(),
            &fs_nested(&row["weights_sr"]),
        );
    }
    for row in d["boxes"].as_array().unwrap() {
        let cells = us(&row["cells"]);
        let b = rectangular_box(
            b32(&row["bounds"]),
            [cells[0], cells[1], cells[2]],
            row["order"].as_u64().unwrap() as usize,
        )
        .unwrap();
        let points: Vec<f64> = b.points_m().iter().flatten().copied().collect();
        let normals: Vec<f64> = b.normals().iter().flatten().copied().collect();
        rel(
            "rectangular_box points",
            &points,
            &fs_nested(&row["points"]),
        );
        bitwise(
            "rectangular_box normals",
            &normals,
            &fs_nested(&row["normals"]),
        );
        rel(
            "rectangular_box weights",
            b.weights_m2(),
            &fs(&row["weights"]),
        );
    }
    let frequency = f(&d["frequency_hz"]);
    let m = &d["medium"];
    let vacuum = HomogeneousMedium::default();
    let dielectric_medium = HomogeneousMedium::new(f(&m["epsilon_r"]), f(&m["mu_r"])).unwrap();
    bitwise(
        "medium impedance/wavenumber",
        &[
            dielectric_medium.impedance_ohm(),
            dielectric_medium.wavenumber(frequency).unwrap(),
            vacuum.impedance_ohm(),
            vacuum.wavenumber(frequency).unwrap(),
        ],
        &[
            f(&m["impedance_ohm"]),
            f(&m["wavenumber"]),
            f(&m["vacuum_impedance_ohm"]),
            f(&m["vacuum_wavenumber"]),
        ],
    );
    let huygens = fixture_box(&d["box"]);
    let grid = fixture_grid(&d["grid"], [5, 8]);
    let surface =
        SurfaceFields::new(&huygens, c3(&d["electric"]), c3(&d["magnetic"]), vacuum).unwrap();
    rel(
        "outward_power_w",
        &[surface.outward_power_w()],
        &[f(&d["outward_power_w"])],
    );
    let pattern = transform(&surface, frequency, &grid).unwrap();
    rel("e_theta", &reals(pattern.e_theta()), &fs(&d["e_theta"]));
    rel(
        "e_phi (scaled by max|e_phi|)",
        &reals(pattern.e_phi()),
        &fs(&d["e_phi"]),
    );
    let p = pattern.radiated_power_w();
    rel("radiated_power_w", &[p], &[f(&d["radiated_power_w"])]);
    rel(
        "intensity_w_sr",
        &pattern.intensity_w_sr(),
        &fs_nested(&d["intensity_w_sr"]),
    );
    let plain = pattern.metrics(None, None).unwrap();
    rel(
        "directivity",
        &plain.directivity,
        &fs_nested(&d["directivity"]),
    );
    rel(
        "peak_directivity",
        &[plain.peak_directivity],
        &[f(&d["peak_directivity"])],
    );
    let full = pattern.metrics(Some(2. * p), Some(4. * p)).unwrap();
    rel("gain", full.gain.as_ref().unwrap(), &fs_nested(&d["gain"]));
    rel(
        "realized_gain",
        full.realized_gain.as_ref().unwrap(),
        &fs_nested(&d["realized_gain"]),
    );
    rel(
        "radiation_efficiency",
        &[full.radiation_efficiency.unwrap()],
        &[f(&d["radiation_efficiency"])],
    );
    let dd = &d["dielectric"];
    let dsurface = SurfaceFields::new(
        &huygens,
        c3(&dd["electric"]),
        c3(&dd["magnetic"]),
        dielectric_medium,
    )
    .unwrap();
    let dpattern = transform(&dsurface, frequency, &grid).unwrap();
    rel(
        "dielectric e_theta",
        &reals(dpattern.e_theta()),
        &fs(&dd["e_theta"]),
    );
    rel(
        "dielectric e_phi",
        &reals(dpattern.e_phi()),
        &fs(&dd["e_phi"]),
    );

    let e = &d["embedded"];
    let farfield = |p: &Value| {
        FarField::new(
            grid.clone(),
            frequency,
            vacuum,
            cs(&p["e_theta"]),
            cs(&p["e_phi"]),
        )
        .unwrap()
    };
    let patterns: Vec<FarField> = e["patterns"]
        .as_array()
        .unwrap()
        .iter()
        .map(farfield)
        .collect();
    let flat_basis = cs(&e["basis"]);
    let basis = vec![flat_basis[..2].to_vec(), flat_basis[2..].to_vec()];
    let embedded = EmbeddedPatterns::new(
        patterns.clone(),
        basis.clone(),
        vec![50., 50.],
        json!({"scope": "fixture"}),
    )
    .unwrap();
    let combined = embedded
        .superpose(&cs(&e["incident"]), Some(&[50., 50.]))
        .unwrap();
    rel(
        "embedded e_theta",
        &reals(combined.e_theta()),
        &fs(&e["combined"]["e_theta"]),
    );
    rel(
        "embedded e_phi",
        &reals(combined.e_phi()),
        &fs(&e["combined"]["e_phi"]),
    );
    for (u, x) in embedded
        .unit_patterns()
        .unwrap()
        .iter()
        .zip(e["units"].as_array().unwrap())
    {
        rel("unit e_theta", &reals(u.e_theta()), &fs(&x["e_theta"]));
        rel("unit e_phi", &reals(u.e_phi()), &fs(&x["e_phi"]));
    }

    let r = &d["rejections"];
    let ones = vec![vec![C { re: 1., im: 0. }; 2]; 2];
    let check = |key: &str, got: SurfaceError| json_exact(key, &error_of(&got), &r[key]);
    check(
        "rank",
        EmbeddedPatterns::new(patterns.clone(), ones, vec![50., 50.], json!({"a": 1})).unwrap_err(),
    );
    check(
        "shape",
        EmbeddedPatterns::new(
            patterns.clone(),
            vec![vec![C { re: 1., im: 0. }]; 2],
            vec![50., 50.],
            json!({"a": 1}),
        )
        .unwrap_err(),
    );
    check(
        "provenance",
        EmbeddedPatterns::new(patterns.clone(), basis.clone(), vec![50., 50.], json!({}))
            .unwrap_err(),
    );
    check(
        "reference",
        EmbeddedPatterns::new(
            patterns.clone(),
            basis.clone(),
            vec![50., -1.],
            json!({"a": 1}),
        )
        .unwrap_err(),
    );
    check(
        "target",
        embedded
            .superpose(&[C { re: 1., im: 0. }], None)
            .unwrap_err(),
    );
    check(
        "termination",
        embedded
            .superpose(&[C { re: 1., im: 0. }, C::default()], Some(&[50., 75.]))
            .unwrap_err(),
    );
    let zero = vec![[C::default(); 3]; huygens.len()];
    let silent = SurfaceFields::new(&huygens, zero.clone(), zero, vacuum).unwrap();
    check(
        "zero_radiation",
        transform(&silent, frequency, &grid)
            .unwrap()
            .metrics(None, None)
            .unwrap_err(),
    );
    check(
        "accepted_above_incident",
        pattern.metrics(Some(2.), Some(1.)).unwrap_err(),
    );
    check(
        "bad_accepted",
        pattern.metrics(Some(-1.), None).unwrap_err(),
    );
    print_report("transform");
}

#[test]
fn yee_surface_sampler_and_monitor_binding() {
    let d = load("ntff_sampler.json");
    let widths: Vec<Vec<f64>> = d["widths"].as_array().unwrap().iter().map(fs).collect();
    let lattice =
        YeeLattice::from_widths([&widths[0], &widths[1], &widths[2]], [0.; 3], 1., 1.).unwrap();
    let (ne, nh) = (lattice.ne(), lattice.nh());
    assert_eq!(ne, d["ne"].as_u64().unwrap() as usize);
    assert_eq!(nh, d["nh"].as_u64().unwrap() as usize);
    let coords = |v: &[[f64; 3]]| v.iter().flatten().copied().collect::<Vec<f64>>();
    bitwise(
        "electric coordinates",
        &coords(&lattice.electric.coordinates[..40]),
        &fs_nested(&d["coordinates_e"]),
    );
    bitwise(
        "magnetic coordinates",
        &coords(&lattice.magnetic.coordinates[nh - 40..]),
        &fs_nested(&d["coordinates_h"]),
    );
    bitwise(
        "electric mass",
        &lattice.electric.mass[..40],
        &fs(&d["mass_e"]),
    );
    bitwise(
        "magnetic mass",
        &lattice.magnetic.mass[nh - 40..],
        &fs(&d["mass_h"]),
    );

    let huygens = fixture_box(&d["box"]);
    let vacuum = HomogeneousMedium::default();
    let sampler = YeeSurfaceSampler::new(&lattice, huygens.clone(), vacuum, None, None).unwrap();
    for (label, ours, theirs) in [
        ("electric", sampler.electric_matrix(), &d["e_matrix"]),
        ("magnetic", sampler.magnetic_matrix(), &d["h_matrix"]),
    ] {
        assert_eq!(ours.indptr, us(&theirs["indptr"]), "{label} indptr");
        assert_eq!(ours.indices, us(&theirs["indices"]), "{label} indices");
        bitwise(
            &format!("{label} interpolation data"),
            &ours.data,
            &fs(&theirs["data"]),
        );
    }
    let e: Vec<C> = (0..ne).map(|i| synthetic(i, 0)).collect();
    let h: Vec<C> = (0..nh).map(|i| synthetic(i, 1)).collect();
    let frequency = f(&d["frequency_hz"]);
    let physical = sampler
        .sample(
            &e,
            &h,
            frequency,
            SampleClock::Physical,
            PhasorConvention::PositiveJwt,
        )
        .unwrap();
    bitwise(
        "sampled E",
        &reals(&flat3(physical.electric_v_m())),
        &fs(&d["physical"]["electric"]),
    );
    bitwise(
        "sampled H",
        &reals(&flat3(physical.magnetic_a_m())),
        &fs(&d["physical"]["magnetic"]),
    );
    rel(
        "sampled outward_power_w",
        &[physical.outward_power_w()],
        &[f(&d["physical"]["outward_power_w"])],
    );
    let dt = f(&d["dt_s"]);
    let shifted = sampler
        .sample(
            &e,
            &h,
            frequency,
            SampleClock::Electric { dt_s: dt },
            PhasorConvention::PositiveJwt,
        )
        .unwrap();
    bitwise(
        "electric-clock E",
        &reals(&flat3(shifted.electric_v_m())),
        &fs(&d["electric_clock"]["electric"]),
    );
    rel(
        "electric-clock H",
        &reals(&flat3(shifted.magnetic_a_m())),
        &fs(&d["electric_clock"]["magnetic"]),
    );
    let imported = sampler
        .sample(
            &e,
            &h,
            frequency,
            SampleClock::Physical,
            PhasorConvention::NegativeJwt,
        )
        .unwrap();
    bitwise(
        "-jwt E",
        &reals(&flat3(imported.electric_v_m())),
        &fs(&d["imported"]["electric"]),
    );
    bitwise(
        "-jwt H",
        &reals(&flat3(imported.magnetic_a_m())),
        &fs(&d["imported"]["magnetic"]),
    );

    // Monitor binding: a probe-major DFT holding the support at offset 3 of
    // two frequencies reproduces the full-vector sample exactly.
    let support = sampler.support();
    let offset = 3;
    let nf = 2;
    let mut dft = vec![C { re: 9., im: 9. }; (offset + support.len()) * nf];
    for (s, (&index, &magnetic)) in support.indices.iter().zip(&support.magnetic).enumerate() {
        dft[(offset + s) * nf + 1] = if magnetic { h[index] } else { e[index] };
    }
    let bound = sampler
        .sample_support(
            &support,
            &dft,
            nf,
            1,
            offset,
            frequency,
            SampleClock::Physical,
            PhasorConvention::PositiveJwt,
        )
        .unwrap();
    assert_eq!(bound.electric_v_m(), physical.electric_v_m());
    assert_eq!(bound.magnetic_a_m(), physical.magnetic_a_m());
    assert!(support.scales.iter().all(|s| *s == 1.));
    assert_eq!(support.surface_monitor().indices.len(), support.len());

    let r = &d["rejections"];
    let check = |key: &str, got: SurfaceError| json_exact(key, &error_of(&got), &r[key]["result"]);
    let mut changed = lattice.clone();
    changed.electric.mass[r["exterior"]["index"].as_u64().unwrap() as usize] *= 2.;
    check(
        "exterior",
        YeeSurfaceSampler::new(&changed, huygens.clone(), vacuum, None, None).unwrap_err(),
    );
    let mut changed = lattice.clone();
    changed.magnetic.mass[r["support_h"]["index"].as_u64().unwrap() as usize] *= 1.2;
    check(
        "support_h",
        YeeSurfaceSampler::new(&changed, huygens.clone(), vacuum, None, None).unwrap_err(),
    );
    let mut mask = vec![false; ne];
    mask[r["excluded_e"]["index"].as_u64().unwrap() as usize] = true;
    check(
        "excluded_e",
        YeeSurfaceSampler::new(&lattice, huygens.clone(), vacuum, Some(&mask), None).unwrap_err(),
    );
    check(
        "outside",
        YeeSurfaceSampler::new(&lattice, fixture_box(&r["outside"]), vacuum, None, None)
            .unwrap_err(),
    );

    // A natively compiled vacuum mesh has the same state order and metric.
    let axes: [Vec<f64>; 3] = core::array::from_fn(|a| {
        let mut x = vec![0.];
        for w in &widths[a] {
            x.push(x.last().unwrap() + w);
        }
        x
    });
    let mesh = PhysicalMesh::compile(axes, &[], &[], &[]).unwrap();
    let native = YeeLattice::from_physical(&mesh).unwrap();
    // Widths recovered as diff(cumsum(widths)) differ in the last ulp.
    rel(
        "physical electric coordinates",
        &coords(&native.electric.coordinates),
        &coords(&lattice.electric.coordinates),
    );
    rel(
        "physical magnetic coordinates",
        &coords(&native.magnetic.coordinates),
        &coords(&lattice.magnetic.coordinates),
    );
    assert_eq!(native.electric.components, lattice.electric.components);
    assert_eq!(native.magnetic.components, lattice.magnetic.components);
    rel(
        "physical electric mass",
        &native.electric.mass,
        &lattice.electric.mass,
    );
    rel(
        "physical magnetic mass",
        &native.magnetic.mass,
        &lattice.magnetic.mass,
    );
    let [ex, eh] = native.physical_exclusions(&mesh, 1).unwrap();
    assert_eq!((ex.len(), eh.len()), (ne, nh));
    print_report("sampler");
}
