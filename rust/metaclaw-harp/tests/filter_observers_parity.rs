//! Parity of the Rust FIL-024 filter observers with the Python reference.
//!
//! Fixtures come from `tools/gen_filter_observers_fixtures.py`, which runs
//! `metaclaw_solvers.harp.line_reference` and `.modal_energy` on small
//! synthetic meshes and fields. Acceptance: every compared float agrees to
//! within 1e-12 relative (scalars: |r - p| <= 1e-12 |p|; arrays: normwise
//! max|r - p| <= 1e-12 max|p|). Dimensionless diagnostics that are formed from
//! cancelling differences (relative fit residuals, gamma I/V difference,
//! Zc agreement, energy/charge difference, solve and closure residuals,
//! unexplained fraction) are compared by absolute difference |r - p| <= 1e-12:
//! their relative precision is bounded by eps/value on either side. Integer,
//! index and message outputs must be identical. The printed table reports the
//! observed maximum difference and whether each quantity was bitwise identical.
use metaclaw_harp::Layout;
use metaclaw_harp::filter_observers::line_reference::{
    self as lr, Boundary, Capacitance, FitOptions, LoopRectangle, ReferenceMesh, VoltageLine,
};
use metaclaw_harp::filter_observers::modal_energy::{
    self as me, AdmissionTolerances, Clock, ModeChannels, Terminal,
};
use metaclaw_harp::filter_observers::numeric::{self, Csr};
use metaclaw_harp::filter_observers::{C64, ObserverError};
use metaclaw_harp::physical::PhysicalMesh;
use serde_json::Value;

const TOL: f64 = 1e-12;

fn load(name: &str) -> Value {
    let path = format!(
        "{}/tests/fixtures/filter_observers/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(&path).expect("fixture")).expect("json")
}

fn f(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().expect("f64"),
        Value::String(s) => match s.as_str() {
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            "nan" => f64::NAN,
            other => panic!("unexpected number text {other}"),
        },
        other => panic!("not a number: {other}"),
    }
}
fn fs(v: &Value) -> Vec<f64> {
    v.as_array().expect("array").iter().map(f).collect()
}
fn c(v: &Value) -> C64 {
    C64::new(f(&v[0]), f(&v[1]))
}
fn cs(v: &Value) -> Vec<C64> {
    v.as_array().expect("array").iter().map(c).collect()
}
fn cmat(v: &Value) -> Vec<Vec<C64>> {
    v.as_array().expect("array").iter().map(cs).collect()
}
fn us(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("uint") as usize)
        .collect()
}
fn points(v: &Value) -> Vec<[f64; 3]> {
    fs(v).chunks(3).map(|p| [p[0], p[1], p[2]]).collect()
}
fn s(v: &Value) -> &str {
    v.as_str().expect("string")
}

/// The generator's deterministic pattern `((i*a + b) % m) / m - 0.5`.
fn det(n: usize, a: u64, b: u64, m: u64) -> Vec<f64> {
    (0..n as u64)
        .map(|i| ((i * a + b) % m) as f64 / m as f64 - 0.5)
        .collect()
}
fn cdet(n: usize, a: u64, b: u64, m: u64, c: u64, d: u64, k: u64) -> Vec<C64> {
    det(n, a, b, m)
        .into_iter()
        .zip(det(n, c, d, k))
        .map(|(re, im)| C64::new(re, im))
        .collect()
}

fn same(r: f64, p: f64) -> bool {
    r.to_bits() == p.to_bits() || (r.is_nan() && p.is_nan()) || (r == 0.0 && p == 0.0)
}

struct Row {
    label: String,
    max: f64,
    bitwise: bool,
    count: usize,
    floor: Option<f64>,
}

#[derive(Default)]
struct Report {
    rows: Vec<Row>,
    failures: Vec<String>,
}

impl Report {
    fn row(&mut self, label: &str, floor: Option<f64>) -> &mut Row {
        if let Some(i) = self.rows.iter().position(|r| r.label == label) {
            return &mut self.rows[i];
        }
        self.rows.push(Row {
            label: label.to_string(),
            max: 0.0,
            bitwise: true,
            count: 0,
            floor,
        });
        self.rows.last_mut().expect("row")
    }

    fn record(&mut self, label: &str, err: f64, bitwise: bool, ok: bool, floor: Option<f64>) {
        let row = self.row(label, floor);
        row.max = row.max.max(err);
        row.bitwise &= bitwise;
        row.count += 1;
        if !ok {
            self.failures.push(format!("{label}: difference {err:e}"));
        }
    }

    fn scalar(&mut self, label: &str, r: f64, p: f64) {
        let bitwise = same(r, p);
        let (err, ok) = if bitwise || (r.is_infinite() && r == p) {
            (0.0, true)
        } else {
            let e = (r - p).abs() / p.abs();
            (e, e <= TOL)
        };
        self.record(label, err, bitwise, ok, None);
    }

    fn array(&mut self, label: &str, r: &[f64], p: &[f64]) {
        assert_eq!(r.len(), p.len(), "{label}: length");
        let bitwise = r.iter().zip(p).all(|(a, b)| same(*a, *b));
        let scale = p.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let diff = r
            .iter()
            .zip(p)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        let err = if bitwise { 0.0 } else { diff / scale };
        self.record(label, err, bitwise, bitwise || err <= TOL, None);
    }

    fn complex(&mut self, label: &str, r: C64, p: C64) {
        let bitwise = same(r.re, p.re) && same(r.im, p.im);
        let err = if bitwise {
            0.0
        } else {
            (r - p).norm() / p.norm()
        };
        self.record(label, err, bitwise, bitwise || err <= TOL, None);
    }

    fn carray(&mut self, label: &str, r: &[C64], p: &[C64]) {
        assert_eq!(r.len(), p.len(), "{label}: length");
        let bitwise = r
            .iter()
            .zip(p)
            .all(|(a, b)| same(a.re, b.re) && same(a.im, b.im));
        let scale = p.iter().fold(0.0f64, |m, x| m.max(x.norm()));
        let diff = r
            .iter()
            .zip(p)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).norm()));
        let err = if bitwise { 0.0 } else { diff / scale };
        self.record(label, err, bitwise, bitwise || err <= TOL, None);
    }

    fn cmatrix(&mut self, label: &str, r: &[Vec<C64>], p: &[Vec<C64>]) {
        assert_eq!(r.len(), p.len(), "{label}: rows");
        let rf: Vec<C64> = r.iter().flatten().copied().collect();
        let pf: Vec<C64> = p.iter().flatten().copied().collect();
        self.carray(label, &rf, &pf);
    }

    /// Dimensionless diagnostics: absolute difference at most `TOL`.
    fn absolute(&mut self, label: &str, r: f64, p: f64) {
        let bitwise = same(r, p);
        let err = if bitwise { 0.0 } else { (r - p).abs() };
        self.record(label, err, bitwise, bitwise || err <= TOL, Some(TOL));
    }

    fn finish(self, test: &str) {
        println!("\n{test}: quantity | n | bitwise | max difference");
        for row in &self.rows {
            let kind = match row.floor {
                Some(_) => "abs".to_string(),
                None => "rel".to_string(),
            };
            println!(
                "  {:<46} {:>4} {:>7} {:>11.3e} {kind}",
                row.label,
                row.count,
                if row.bitwise { "yes" } else { "no" },
                row.max
            );
        }
        assert!(
            self.failures.is_empty(),
            "{test} parity failures: {:#?}",
            self.failures
        );
    }
}

fn err_text<T: core::fmt::Debug>(result: Result<T, ObserverError>) -> String {
    result.expect_err("expected a refusal").to_string()
}

// ------------------------------------------------------------------ numeric

#[test]
fn numeric_helpers_match_numpy_and_cpython() {
    let d = load("numeric.json");
    let mut report = Report::default();
    let scales = [1e-6, 1e-3, 1.0, 1e3, 1e6];
    for case in d["sums"].as_array().expect("sums") {
        let n = case["n"].as_u64().expect("n") as usize;
        let x: Vec<f64> = det(n, 7919, 13, 1009)
            .iter()
            .enumerate()
            .map(|(i, v)| v * scales[i % 5])
            .collect();
        let r = numeric::pairwise_sum(&x);
        assert!(
            same(r, f(&case["sum"])),
            "np.sum n={n}: {r:e} vs {}",
            f(&case["sum"])
        );
        report.scalar("np.sum float64", r, f(&case["sum"]));
    }
    for case in d["complex_sums"].as_array().expect("complex sums") {
        let n = case["n"].as_u64().expect("n") as usize;
        let z: Vec<C64> = cdet(n, 7919, 13, 1009, 104729, 3, 997)
            .iter()
            .enumerate()
            .map(|(i, v)| C64::new(v.re * scales[i % 5], v.im * scales[i % 5]))
            .collect();
        let r = numeric::pairwise_sum_complex(&z);
        let p = c(&case["sum"]);
        assert!(same(r.re, p.re) && same(r.im, p.im), "complex np.sum n={n}");
        report.complex("np.sum complex128", r, p);
    }
    for case in d["divisions"].as_array().expect("divisions") {
        let (a, b) = (c(&case["a"]), c(&case["b"]));
        let np_ = numeric::np_cdiv(a, b);
        let py = numeric::py_cdiv(a, b).expect("nonzero");
        assert!(same(np_.re, f(&case["numpy"][0])) && same(np_.im, f(&case["numpy"][1])));
        assert!(same(py.re, f(&case["python"][0])) && same(py.im, f(&case["python"][1])));
        report.complex("numpy complex division", np_, c(&case["numpy"]));
        report.complex("CPython complex division", py, c(&case["python"]));
    }
    for case in d["logs"].as_array().expect("logs") {
        report.complex(
            "np.log complex",
            numeric::np_log(c(&case["z"])),
            c(&case["log"]),
        );
    }
    for case in d["formats"].as_array().expect("formats") {
        let x = f(&case["x"]);
        assert_eq!(numeric::format_g(x, 3), s(&case["g3"]), "format {x:e} .3g");
        assert_eq!(numeric::format_g(x, 6), s(&case["g"]), "format {x:e} g");
    }
    for case in d["reprs"].as_array().expect("reprs") {
        assert_eq!(numeric::py_repr(s(&case["s"])), s(&case["repr"]));
    }
    report.finish("numeric");
}

// -------------------------------------------------------------- native mesh

fn native_mesh(d: &Value) -> PhysicalMesh {
    let axes: [Vec<f64>; 3] = core::array::from_fn(|a| fs(&d["axes"][a]));
    let layout = Layout::new(core::array::from_fn(|a| axes[a].len() - 1)).expect("layout");
    let expected: Vec<i32> = us(&d["layout"]).into_iter().map(|x| x as i32).collect();
    assert_eq!(layout.v.to_vec(), expected, "Python and Rust layouts");
    let (ne, nh) = (layout.count(true), layout.count(false));
    assert_eq!(
        (ne, nh),
        (
            d["ne"].as_u64().unwrap() as usize,
            d["nh"].as_u64().unwrap() as usize
        )
    );
    let ie = fs(&d["ie"]);
    let mut pec = vec![0u8; ne];
    for i in us(&d["pec"]) {
        pec[i] = 1;
    }
    PhysicalMesh {
        widths: axes
            .iter()
            .flat_map(|a| a.windows(2).map(|w| w[1] - w[0]))
            .collect(),
        mass: ie.iter().map(|x| 1.0 / (x * x)).collect(),
        loss: vec![0.0; ne],
        copper_loss: vec![0.0; ne],
        dielectric_loss: vec![0.0; ne],
        pec,
        h_excluded: vec![0; nh],
        minimum_epsilon: 1.0,
        minimum_mu: 1.0,
        sh: fs(&d["sh"]),
        ie,
        axes,
        layout,
    }
}

fn layers(d: &Value) -> [[usize; 2]; 3] {
    core::array::from_fn(|a| {
        let v = us(&d["layers"][a]);
        [v[0], v[1]]
    })
}

fn capacitance_check(report: &mut Report, label: &str, r: &Capacitance, p: &Value) {
    report.scalar(
        &format!("{label} C (energy)"),
        r.capacitance_f_per_m,
        f(&p["capacitance_f_per_m"]),
    );
    report.scalar(
        &format!("{label} C (charge)"),
        r.charge_capacitance_f_per_m,
        f(&p["charge_capacitance_f_per_m"]),
    );
    report.array(
        &format!("{label} potential"),
        &r.potential,
        &fs(&p["potential"]),
    );
    report.absolute(
        &format!("{label} energy/charge difference"),
        r.energy_charge_relative_difference,
        f(&p["energy_charge_relative_difference"]),
    );
    report.absolute(
        &format!("{label} solve relative residual"),
        r.relative_residual,
        f(&p["relative_residual"]),
    );
    assert_eq!(r.boundary.as_str(), s(&p["boundary"]));
    assert_eq!(r.nodes, p["nodes"].as_u64().unwrap() as usize);
    assert_eq!(r.free_nodes, p["free_nodes"].as_u64().unwrap() as usize);
}

#[test]
fn native_geometry_paths_and_cross_section() {
    let d = load("native_mesh.json");
    let mesh = native_mesh(&d);
    let mut report = Report::default();
    let (egeo, hgeo) = lr::native_geometry(&mesh).expect("geometry");
    let stride = d["geometry_stride"].as_u64().unwrap() as usize;
    for (name, geo) in [("electric", &egeo), ("magnetic", &hgeo)] {
        let p = &d[format!("{name}_geometry")];
        let rows: Vec<usize> = (0..geo.components.len()).step_by(stride).collect();
        let coords: Vec<f64> = rows.iter().flat_map(|&t| geo.coordinates[t]).collect();
        report.array(
            &format!("{name} coordinates"),
            &coords,
            &fs(&p["coordinates"]),
        );
        assert_eq!(
            rows.iter().map(|&t| geo.components[t]).collect::<Vec<_>>(),
            us(&p["components"])
        );
        report.array(
            &format!("{name} SI scale"),
            &rows.iter().map(|&t| geo.scale[t]).collect::<Vec<_>>(),
            &fs(&p["scale"]),
        );
        report.array(
            &format!("{name} length"),
            &rows.iter().map(|&t| geo.length[t]).collect::<Vec<_>>(),
            &fs(&p["length"]),
        );
    }
    let paths = &d["paths"];
    let spec = &paths["voltage"]["spec"];
    let line = VoltageLine {
        propagation_axis: spec["propagation_axis"].as_u64().unwrap() as usize,
        plane_m: f(&spec["plane_m"]),
        vertical_axis: spec["vertical_axis"].as_u64().unwrap() as usize,
        transverse_m: f(&spec["transverse_m"]),
        from_m: f(&spec["from_m"]),
        to_m: f(&spec["to_m"]),
        tolerance_m: lr::DEFAULT_TOLERANCE_M,
    };
    let path = lr::voltage_path(&egeo, &line).expect("voltage path");
    assert_eq!(path.indices, us(&paths["voltage"]["indices"]));
    report.array(
        "voltage path weights",
        &path.weights,
        &fs(&paths["voltage"]["weights"]),
    );
    report.scalar(
        "voltage path length",
        path.length_m,
        f(&paths["voltage"]["length_m"]),
    );
    report.scalar(
        "voltage path plane",
        path.plane_m,
        f(&paths["voltage"]["plane_m"]),
    );
    let e_pattern: Vec<f64> = det(mesh.ie.len(), 7919, 13, 1009)
        .iter()
        .map(|x| x * 1e-3)
        .collect();
    let h_pattern: Vec<f64> = det(mesh.sh.len(), 104729, 3, 997)
        .iter()
        .map(|x| x * 1e-3)
        .collect();
    let value: f64 = path
        .indices
        .iter()
        .zip(&path.weights)
        .map(|(&i, w)| w * e_pattern[i])
        .sum();
    report.scalar("voltage path V = w.e", value, f(&paths["voltage"]["value"]));
    let reverse = lr::voltage_path(
        &egeo,
        &VoltageLine {
            from_m: line.to_m,
            to_m: line.from_m,
            ..line
        },
    )
    .unwrap();
    assert_eq!(reverse.indices, us(&paths["reverse"]["indices"]));
    report.array(
        "reversed voltage path weights",
        &reverse.weights,
        &fs(&paths["reverse"]["weights"]),
    );
    let bounds = fs(&paths["loop"]["bounds_m"]);
    let rect = LoopRectangle {
        propagation_axis: 0,
        plane_m: f(&paths["loop"]["plane_m"]),
        bounds_m: [bounds[0], bounds[1], bounds[2], bounds[3]],
        tolerance_m: lr::DEFAULT_TOLERANCE_M,
    };
    let current = lr::current_loop(&hgeo, &rect).expect("loop");
    assert_eq!(current.indices, us(&paths["loop"]["indices"]));
    report.array(
        "current loop weights",
        &current.weights,
        &fs(&paths["loop"]["weights"]),
    );
    let value: f64 = current
        .indices
        .iter()
        .zip(&current.weights)
        .map(|(&i, w)| w * h_pattern[i])
        .sum();
    report.scalar("current loop I = w.h", value, f(&paths["loop"]["value"]));
    let errors = &paths["errors"];
    assert_eq!(
        err_text(lr::voltage_path(
            &egeo,
            &VoltageLine {
                transverse_m: line.transverse_m + 1e-4,
                ..line
            }
        )),
        s(&errors["voltage"])
    );
    let mut shifted = rect;
    shifted.bounds_m[0] += 1e-5;
    assert_eq!(
        err_text(lr::current_loop(&hgeo, &shifted)),
        s(&errors["loop"])
    );
    assert_eq!(
        err_text(lr::voltage_path(
            &egeo,
            &VoltageLine {
                vertical_axis: 0,
                ..line
            }
        )),
        s(&errors["axes"])
    );
    let mut swapped = rect;
    swapped.bounds_m.swap(0, 1);
    assert_eq!(
        err_text(lr::current_loop(&hgeo, &swapped)),
        s(&errors["extents"])
    );

    let xs = &d["cross_section"];
    let lay = layers(&d);
    let strip_point = fs(&xs["strip_point_m"]);
    let ground_point = fs(&xs["ground_point_m"]);
    let plane = f(&xs["plane_request_m"]);
    let section = lr::native_cross_section(
        &mesh,
        lay,
        0,
        plane,
        [strip_point[0], strip_point[1], strip_point[2]],
        [ground_point[0], ground_point[1], ground_point[2]],
        lr::DEFAULT_TOLERANCE_M,
    )
    .expect("cross section");
    assert_eq!(
        section.edges.iter().flatten().copied().collect::<Vec<_>>(),
        us(&xs["edges"])
    );
    report.array("cross-section kappa", &section.kappa, &fs(&xs["kappa"]));
    assert_eq!(
        section.node_count,
        xs["node_count"].as_u64().unwrap() as usize
    );
    assert_eq!(section.strip, us(&xs["strip"]));
    assert_eq!(section.ground, us(&xs["ground"]));
    assert_eq!(section.outer, us(&xs["outer"]));
    report.scalar("cross-section plane", section.plane_m, f(&xs["plane_m"]));
    report.array(
        "cross-section box",
        &section.box_m.iter().flatten().copied().collect::<Vec<_>>(),
        &[fs(&xs["box_m"][0]), fs(&xs["box_m"][1])].concat(),
    );
    assert_eq!(section.scope, s(&xs["scope"]));
    let neumann = lr::cross_section_capacitance(
        &section.edges,
        &section.kappa,
        section.node_count,
        &section.strip,
        &section.ground,
        &[],
        Boundary::Neumann,
    )
    .expect("neumann");
    let dirichlet = lr::cross_section_capacitance(
        &section.edges,
        &section.kappa,
        section.node_count,
        &section.strip,
        &section.ground,
        &section.outer,
        Boundary::Dirichlet,
    )
    .expect("dirichlet");
    capacitance_check(&mut report, "Neumann", &neumann, &xs["neumann"]);
    capacitance_check(&mut report, "Dirichlet", &dirichlet, &xs["dirichlet"]);
    let errors = &xs["errors"];
    let at = |p: &[f64]| [p[0], p[1], p[2]];
    assert_eq!(
        err_text(lr::native_cross_section(
            &mesh,
            lay,
            0,
            plane + 1e-5,
            at(&strip_point),
            [plane, 0.0, ground_point[2]],
            1e-12
        )),
        s(&errors["plane"])
    );
    assert_eq!(
        err_text(lr::native_cross_section(
            &mesh,
            lay,
            0,
            plane,
            [plane, strip_point[1], ground_point[2]],
            [plane, 0.0, ground_point[2]],
            1e-12
        )),
        s(&errors["connected"])
    );
    let (e, k, n) = (&section.edges, &section.kappa, section.node_count);
    assert_eq!(
        err_text(lr::cross_section_capacitance(
            e,
            k,
            n,
            &section.ground,
            &section.ground,
            &[],
            Boundary::Neumann
        )),
        s(&errors["disjoint"])
    );
    let negative: Vec<f64> = k.iter().map(|x| -x).collect();
    assert_eq!(
        err_text(lr::cross_section_capacitance(
            e,
            &negative,
            n,
            &section.strip,
            &section.ground,
            &[],
            Boundary::Neumann
        )),
        s(&errors["kappa"])
    );
    assert_eq!(
        err_text(lr::cross_section_capacitance(
            e,
            k,
            n,
            &section.strip,
            &section.ground,
            &section.strip,
            Boundary::Dirichlet
        )),
        s(&errors["outer"])
    );

    let curl = me::native_curl(&mesh).expect("curl");
    assert_eq!(curl.nnz(), d["curl"]["nnz"].as_u64().unwrap() as usize);
    assert_eq!(curl.indptr, us(&d["curl"]["indptr"]));
    report.array(
        "native curl K e",
        &curl.matvec(&e_pattern),
        &fs(&d["curl"]["matvec"]),
    );
    report.array(
        "native curl K^T h",
        &curl.transpose_matvec(&h_pattern),
        &fs(&d["curl"]["transpose_matvec"]),
    );
    report.finish("native geometry, paths and cross-section");
}

fn terminals(v: &Value) -> Vec<Terminal> {
    v.as_array()
        .expect("terminals")
        .iter()
        .map(|t| Terminal {
            label: s(&t["label"]).to_string(),
            indices: us(&t["indices"]),
            g: fs(&t["g"]),
        })
        .collect()
}

fn box6(v: &Value) -> [f64; 6] {
    let b = fs(v);
    [b[0], b[1], b[2], b[3], b[4], b[5]]
}

fn summary_check(r: &me::PartitionSummary, p: &Value) {
    assert_eq!(r.to_json(), *p, "partition summary");
}

fn csr_check(report: &mut Report, label: &str, r: &Csr, p: &Value) {
    assert_eq!(
        (r.rows, r.cols),
        (
            p["rows"].as_u64().unwrap() as usize,
            p["cols"].as_u64().unwrap() as usize
        )
    );
    assert_eq!(r.indptr, us(&p["indptr"]), "{label} indptr");
    assert_eq!(r.indices, us(&p["indices"]), "{label} indices");
    report.array(label, &r.data, &fs(&p["data"]));
}

fn mode_check(report: &mut Report, label: &str, r: &ModeChannels, p: &Value) {
    let named = |values: &[(String, f64)], p: &Value, report: &mut Report, key: &str| {
        let object = p.as_object().expect("object");
        assert_eq!(values.len(), object.len(), "{key} keys");
        for (k, v) in values {
            report.scalar(
                &format!("{label} {key}"),
                *v,
                f(object.get(k).expect("same channel names")),
            );
        }
    };
    report.array(
        &format!("{label} pole"),
        &r.pole_per_s,
        &fs(&p["pole_per_s"]),
    );
    for (key, value) in [
        ("frequency_hz", r.frequency_hz),
        ("loaded_q_pole", r.loaded_q_pole),
        ("loaded_q_ledger", r.loaded_q_ledger),
        ("stored_energy_coefficient_j", r.stored_energy_coefficient_j),
        ("rate_energy_j", r.rate_energy_j),
        ("intrinsic_q", r.intrinsic_q),
        ("radiation_q", r.radiation_q),
        ("material_q", r.material_q),
        ("pole_closure_relative", r.pole_closure_relative),
    ] {
        report.scalar(&format!("{label} {key}"), value, f(&p[key]));
    }
    named(&r.power_out_w, &p["power_out_w"], report, "power_out_w");
    named(&r.channel_q, &p["channel_q"], report, "channel_q");
    named(&r.external_q, &p["external_q"], report, "external_q");
    named(
        &r.terminal_voltage_consistency,
        &p["terminal_voltage_consistency"],
        report,
        "terminal consistency",
    );
    let negative: Vec<String> = p["negative_channels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| s(x).to_string())
        .collect();
    assert_eq!(r.negative_channels, negative);
}

fn admission_check(report: &mut Report, r: &me::Admission, p: &Value) {
    assert_eq!(r.accepted, p["accepted"].as_bool().unwrap());
    let reasons: Vec<&str> = p["reasons"].as_array().unwrap().iter().map(s).collect();
    assert_eq!(r.reasons, reasons);
    assert_eq!(r.quantity, s(&p["quantity"]));
    assert_eq!(r.status, s(&p["status"]));
    assert_eq!(r.evidence_scope, s(&p["evidence_scope"]));
    match (&r.intrinsic_q, &p["intrinsic_q"]) {
        (None, Value::Null) => {}
        (Some(q), v) => report.scalar("admission intrinsic_q", *q, f(v)),
        other => panic!("intrinsic_q mismatch {other:?}"),
    }
    match (&r.external_q, &p["external_q"]) {
        (None, Value::Null) => {}
        (Some(q), v) => {
            for (k, x) in q {
                report.scalar("admission external_q", *x, f(&v[k]));
            }
        }
        other => panic!("external_q mismatch {other:?}"),
    }
}

#[test]
fn native_partition_ledger_and_modal_channels() {
    let d = load("native_mesh.json");
    let mesh = native_mesh(&d);
    let lay = layers(&d);
    let p = &d["partition"];
    let mut report = Report::default();
    let box_m = box6(&p["box_m"]);
    let terms = terminals(&p["terminals"]);
    let part = me::native_partition(&mesh, lay, box_m, terms.clone(), 2).expect("partition");
    let bare = me::native_partition(&mesh, lay, box_m, Vec::new(), 2).expect("bare partition");
    csr_check(
        &mut report,
        "interface X = K P_E - P_H K",
        &part.interface,
        &p["interface"],
    );
    assert_eq!(part.observed_electric, us(&p["observed_electric"]));
    assert_eq!(part.observed_magnetic, us(&p["observed_magnetic"]));
    summary_check(&part.summary(), &p["summary"]);
    summary_check(&bare.summary(), &p["bare_summary"]);

    // Exact native-curl leapfrog with two passive terminals, as the generator.
    let dt = f(&p["dt_s"]);
    let resistance = f(&p["resistance"]);
    let (ne, nh) = (mesh.ie.len(), mesh.sh.len());
    let mut e: Vec<f64> = det(ne, 7919, 13, 1009).iter().map(|x| x * 1e-3).collect();
    let mut h: Vec<f64> = det(nh, 104729, 3, 997).iter().map(|x| x * 1e-3).collect();
    for (x, &flag) in e.iter_mut().zip(&mesh.pec) {
        if flag != 0 {
            *x = 0.0;
        }
    }
    let cb = vec![dt; ne];
    let mut states: Vec<[f64; 5]> = terms
        .iter()
        .map(|t| [t.g[0] * e[t.indices[0]], 0.0, 0.0, 0.0, 0.0])
        .collect();
    let mut ledger = me::ChannelLedger::new(&part, dt).expect("ledger");
    let recorded = p["steps"].as_array().expect("steps");
    let mut next = 0;
    for n in 0..120usize {
        let ke = part.curl.matvec(&e);
        let h_new: Vec<f64> = h.iter().zip(&ke).map(|(a, b)| a - dt * b).collect();
        let kth = part.curl.transpose_matvec(&h_new);
        let mut e_new: Vec<f64> = e.iter().zip(&kth).map(|(a, b)| a + dt * b).collect();
        for (x, &flag) in e_new.iter_mut().zip(&mesh.pec) {
            if flag != 0 {
                *x = 0.0;
            }
        }
        for (terminal, state) in terms.iter().zip(states.iter_mut()) {
            me::reference_terminal_step(terminal, &cb, &mut e_new, resistance, 0.0, state)
                .expect("terminal");
        }
        let pairs: Vec<[f64; 2]> = states.iter().map(|s| [s[1], s[2]]).collect();
        let step = ledger
            .observe(&e, &h, &h_new, &e_new, &pairs, None)
            .expect("observe");
        if next < recorded.len() && recorded[next]["step"].as_u64().unwrap() as usize == n {
            let q = &recorded[next];
            report.scalar("ledger step energy", step.energy_j, f(&q["energy_j"]));
            report.scalar("ledger step flux", step.flux_in_j, f(&q["flux_in_j"]));
            report.scalar(
                "ledger step material",
                step.material_in_j,
                f(&q["material_in_j"]),
            );
            report.scalar("ledger step drive", step.drive_in_j, f(&q["drive_in_j"]));
            report.array(
                "ledger step terminal work",
                &step.terminal_in_j,
                &fs(&q["terminal_in_j"]),
            );
            for (state, expected) in states.iter().zip(q["terminal_states"].as_array().unwrap()) {
                report.array("terminal oracle state", state, &fs(expected));
            }
            let probe: Vec<f64> = terms
                .iter()
                .map(|t| e_new[t.indices[0]])
                .chain([e_new[5], e_new[77]])
                .collect();
            report.array("leapfrog e probes", &probe, &fs(&q["e_probe"]));
            report.array(
                "leapfrog h probes",
                &[h_new[0], h_new[40], h_new[99]],
                &fs(&q["h_probe"]),
            );
            next += 1;
        }
        e = e_new;
        h = h_new;
    }
    assert_eq!(next, recorded.len());
    let ke = part.curl.matvec(&e);
    let h_next: Vec<f64> = h.iter().zip(&ke).map(|(a, b)| a - dt * b).collect();
    let receipt = ledger.close(&e, &h, &h_next).expect("close");
    let pr = &p["receipt"];
    for (key, value) in [
        ("initial_energy_j", receipt.initial_energy_j),
        ("final_energy_j", receipt.final_energy_j),
        ("energy_change_j", receipt.energy_change_j),
        ("flux_in_j", receipt.flux_in_j),
        ("material_in_j", receipt.material_in_j),
        ("drive_in_j", receipt.drive_in_j),
        ("dt_s", receipt.dt_s),
    ] {
        report.scalar(&format!("ledger {key}"), value, f(&pr[key]));
    }
    for (label, value) in &receipt.terminal_in_j {
        report.scalar(
            "ledger terminal_in_j",
            *value,
            f(&pr["terminal_in_j"][label]),
        );
    }
    let scale = receipt.initial_energy_j.abs();
    report.absolute(
        "ledger closure residual / W0",
        receipt.closure_residual_j / scale,
        f(&pr["closure_residual_j"]) / scale,
    );
    report.absolute(
        "ledger closure relative",
        receipt.closure_relative,
        f(&pr["closure_relative"]),
    );
    let json = receipt.to_json();
    let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(keys(&json), keys(pr), "ledger receipt keys");
    for key in ["schema", "implementation", "scope", "steps", "partition"] {
        assert_eq!(json[key], pr[key], "ledger receipt {key}");
    }
    let cost = me::overlay_cost(&part, 4, 64, 6400, 8).expect("overlay");
    let po = &p["overlay"];
    assert_eq!(
        cost.observed_states,
        po["observed_states"].as_u64().unwrap() as usize
    );
    assert_eq!(
        cost.accumulator_bytes,
        po["accumulator_bytes"].as_u64().unwrap() as usize
    );
    assert_eq!(cost.samples, po["samples"].as_u64().unwrap() as usize);
    assert_eq!(
        cost.complex_mac,
        po["complex_mac"].as_u64().unwrap() as usize
    );
    assert_eq!(cost.scope, s(&po["scope"]));

    let errors = &p["errors"];
    let mut near_cpml = box_m;
    near_cpml[2] = mesh.axes[1][2];
    assert_eq!(
        err_text(me::native_partition(&mesh, lay, near_cpml, Vec::new(), 2)),
        s(&errors["clearance"])
    );
    let t1 = terms[0].clone();
    let straddle = Terminal {
        label: "P1".into(),
        indices: vec![t1.indices[0], 0],
        g: vec![1.0, 1.0],
    };
    assert_eq!(
        err_text(me::native_partition(&mesh, lay, box_m, vec![straddle], 2)),
        s(&errors["straddles"])
    );
    let outside = Terminal {
        label: "P9".into(),
        indices: vec![0],
        g: vec![1.0],
    };
    assert_eq!(
        err_text(me::native_partition(&mesh, lay, box_m, vec![outside], 2)),
        s(&errors["outside"])
    );
    let overlap = Terminal {
        label: "P2".into(),
        ..t1.clone()
    };
    assert_eq!(
        err_text(me::native_partition(
            &mesh,
            lay,
            box_m,
            vec![t1.clone(), overlap],
            2
        )),
        s(&errors["overlap"])
    );
    let relabel = Terminal {
        label: "P1".into(),
        ..terms[1].clone()
    };
    assert_eq!(
        err_text(me::native_partition(
            &mesh,
            lay,
            box_m,
            vec![t1.clone(), relabel],
            2
        )),
        s(&errors["labels"])
    );
    let mut lossy = mesh.clone();
    lossy.loss[t1.indices[0]] = 1e3;
    assert_eq!(
        err_text(me::native_partition(&lossy, lay, box_m, Vec::new(), 2)),
        s(&errors["loss"])
    );
    let mut flipped = box_m;
    flipped.swap(0, 1);
    assert_eq!(
        err_text(me::native_partition(&mesh, lay, flipped, Vec::new(), 2)),
        s(&errors["box"])
    );
    assert_eq!(
        err_text(me::ChannelLedger::new(&part, dt).unwrap().close(&e, &h, &h)),
        s(&errors["no_steps"])
    );
    assert_eq!(
        err_text(me::ChannelLedger::new(&part, 0.0).map(|_| ())),
        s(&errors["dt"])
    );
    assert_eq!(
        err_text(me::ChannelLedger::new(&part, dt).unwrap().observe(
            &e,
            &h,
            &h,
            &e,
            &[[0.0, 1.0]],
            None
        )),
        s(&errors["terminal_states"])
    );

    let mc = &d["modal_channels"];
    let poles = cs(&mc["poles"]);
    for case in mc["cases"].as_array().unwrap() {
        let with_terminals = s(&case["case"]) == "terminals";
        let target = if with_terminals { &part } else { &bare };
        let (no, nm) = (
            target.observed_electric.len(),
            target.observed_magnetic.len(),
        );
        let ep: Vec<Vec<C64>> = cdet(no * 2, 31, 3, 89, 17, 11, 83)
            .chunks(2)
            .map(<[C64]>::to_vec)
            .collect();
        let hp: Vec<Vec<C64>> = cdet(nm * 2, 29, 7, 79, 13, 5, 73)
            .iter()
            .map(|z| C64::new(z.re * 1e-2, z.im * 1e-2))
            .collect::<Vec<_>>()
            .chunks(2)
            .map(<[C64]>::to_vec)
            .collect();
        let raw = cdet(8, 11, 2, 23, 7, 3, 19);
        let tp: Vec<Vec<[C64; 2]>> = (0..2)
            .map(|k| {
                (0..2)
                    .map(|m| [raw[k * 4 + m * 2], raw[k * 4 + m * 2 + 1]])
                    .collect()
            })
            .collect();
        let modes = me::modal_channels(
            target,
            &ep,
            &hp,
            &poles,
            dt,
            with_terminals.then_some(tp.as_slice()),
        )
        .expect("modal channels");
        let expected = case["modes"].as_array().unwrap();
        assert_eq!(modes.len(), expected.len());
        for (m, (mode, pm)) in modes.iter().zip(expected).enumerate() {
            mode_check(&mut report, "modal", mode, pm);
            for (u, pa) in [None, Some(1e-5), Some(0.5)]
                .into_iter()
                .zip(case["admissions"][m].as_array().unwrap())
            {
                admission_check(
                    &mut report,
                    &me::admit_channels(mode, AdmissionTolerances::default(), u),
                    pa,
                );
            }
        }
    }
    let errors = &mc["errors"];
    let zeros = |n: usize| vec![vec![C64::new(0.0, 0.0); 2]; n];
    assert_eq!(
        err_text(me::modal_channels(
            &part,
            &zeros(1),
            &zeros(1),
            &poles,
            dt,
            None
        )),
        s(&errors["coverage"])
    );
    assert_eq!(
        err_text(me::modal_channels(
            &part,
            &zeros(part.observed_electric.len()),
            &zeros(part.observed_magnetic.len()),
            &poles,
            dt,
            None
        )),
        s(&errors["terminals"])
    );
    report.finish("native partition, ledger and modal channels");
}

#[test]
fn reference_mesh_geometry_and_partition() {
    let d = load("reference_mesh.json");
    let mut report = Report::default();
    let axes: Vec<Vec<f64>> = (0..3).map(|a| fs(&d["axes"][a])).collect();
    let (ec, hc) = (
        points(&d["electric_coordinates"]),
        points(&d["magnetic_coordinates"]),
    );
    let (ecomp, hcomp) = (us(&d["electric_components"]), us(&d["magnetic_components"]));
    let (em, hm) = (fs(&d["electric_mass"]), fs(&d["magnetic_mass"]));
    let mesh = ReferenceMesh {
        axes: [&axes[0], &axes[1], &axes[2]],
        electric_coordinates: &ec,
        electric_components: &ecomp,
        electric_mass: &em,
        magnetic_coordinates: &hc,
        magnetic_components: &hcomp,
        magnetic_mass: &hm,
    };
    let (egeo, hgeo) = lr::reference_geometry(&mesh).expect("reference geometry");
    let g = &d["geometry"];
    report.array(
        "reference E length",
        &egeo.length,
        &fs(&g["electric_length"]),
    );
    report.array("reference E scale", &egeo.scale, &fs(&g["electric_scale"]));
    report.array(
        "reference H length",
        &hgeo.length,
        &fs(&g["magnetic_length"]),
    );
    report.array("reference H scale", &hgeo.scale, &fs(&g["magnetic_scale"]));
    let cj = &d["curl"];
    let curl = Csr::new(
        cj["rows"].as_u64().unwrap() as usize,
        cj["cols"].as_u64().unwrap() as usize,
        us(&cj["indptr"]),
        us(&cj["indices"]),
        fs(&cj["data"]),
    )
    .expect("curl");
    let p = &d["partition"];
    let terminal = Terminal {
        label: s(&p["terminal"]["label"]).into(),
        indices: us(&p["terminal"]["indices"]),
        g: fs(&p["terminal"]["g"]),
    };
    let part = me::reference_partition(
        curl,
        &ec,
        &hc,
        fs(&d["loss_rate"]),
        box6(&p["box_m"]),
        vec![terminal],
    )
    .expect("reference partition");
    csr_check(
        &mut report,
        "reference interface",
        &part.interface,
        &p["interface"],
    );
    assert_eq!(part.observed_electric, us(&p["observed_electric"]));
    assert_eq!(part.observed_magnetic, us(&p["observed_magnetic"]));
    summary_check(&part.summary(), &p["summary"]);
    report.finish("reference mesh");
}

// ---------------------------------------------------------------- line fits

fn options(v: &Value) -> FitOptions {
    let mut o = FitOptions::default();
    if let Some(beta) = v.get("beta_estimate_per_m") {
        o.beta_estimate_per_m = Some(f(beta));
    }
    if let Some(gamma) = v.get("gamma_per_m") {
        o.gamma_per_m = Some(c(gamma));
    }
    o
}

fn fit_check(report: &mut Report, label: &str, r: &lr::LineFit, p: &Value) {
    report.complex(
        &format!("{label} gamma"),
        r.gamma_per_m,
        c(&p["gamma_per_m"]),
    );
    report.complex(&format!("{label} Zc"), r.zc_ohm, c(&p["zc_ohm"]));
    assert_eq!(r.gamma_source.as_str(), s(&p["gamma_source"]));
    report.absolute(
        &format!("{label} V fit residual"),
        r.voltage_fit_relative_residual,
        f(&p["voltage_fit_relative_residual"]),
    );
    report.absolute(
        &format!("{label} I fit residual"),
        r.current_fit_relative_residual,
        f(&p["current_fit_relative_residual"]),
    );
    match (
        &r.gamma_from_current_planes_per_m,
        &p["gamma_from_current_planes_per_m"],
    ) {
        (None, Value::Null) => {}
        (Some(g), v) => report.complex(&format!("{label} gamma from I planes"), *g, c(v)),
        other => panic!("{label}: gamma from current planes {other:?}"),
    }
    match (
        &r.gamma_current_relative_difference,
        &p["gamma_current_relative_difference"],
    ) {
        (None, Value::Null) => {}
        (Some(x), v) => report.absolute(&format!("{label} gamma I/V difference"), *x, f(v)),
        other => panic!("{label}: gamma difference {other:?}"),
    }
    let amplitudes: Vec<Vec<C64>> = r.wave_amplitudes.iter().map(|a| a.to_vec()).collect();
    report.cmatrix(
        &format!("{label} wave amplitudes"),
        &amplitudes,
        &cmat(&p["wave_amplitudes"]),
    );
}

fn capacitance_input(v: &Value) -> Capacitance {
    Capacitance {
        capacitance_f_per_m: f(&v["capacitance_f_per_m"]),
        charge_capacitance_f_per_m: f(&v["capacitance_f_per_m"]),
        energy_charge_relative_difference: f(&v["energy_charge_relative_difference"]),
        relative_residual: 0.0,
        boundary: if s(&v["boundary"]) == "neumann" {
            Boundary::Neumann
        } else {
            Boundary::Dirichlet
        },
        nodes: 0,
        free_nodes: 0,
        potential: Vec::new(),
    }
}

#[test]
fn line_fits_and_receipts() {
    let d = load("line_fit.json");
    let mut report = Report::default();
    for case in d["cases"].as_array().unwrap() {
        let name = s(&case["name"]);
        let result = lr::fit_uniform_line(
            &fs(&case["xv"]),
            &cmat(&case["v"]),
            &fs(&case["xi"]),
            &cmat(&case["i"]),
            options(&case["options"]),
        );
        match (&result, case.get("error")) {
            (Ok(fit), None) => fit_check(&mut report, "fit", fit, &case["fit"]),
            (Err(e), Some(message)) => assert_eq!(e.to_string(), s(message), "{name}"),
            other => panic!("{name}: {other:?}"),
        }
        if name == "lossy_beta_far" {
            let default = lr::fit_uniform_line(
                &fs(&case["xv"]),
                &cmat(&case["v"]),
                &fs(&case["xi"]),
                &cmat(&case["i"]),
                FitOptions::default(),
            )
            .unwrap();
            assert_ne!(
                default.gamma_per_m,
                result.as_ref().unwrap().gamma_per_m,
                "branch selection used"
            );
        }
    }
    let frequencies = fs(&d["receipt_frequencies"]);
    let fit_set = |key: &str| -> Vec<lr::LineFit> {
        d["receipt_inputs"][key]
            .as_array()
            .unwrap()
            .iter()
            .map(|q| {
                lr::fit_uniform_line(
                    &fs(&q["xv"]),
                    &cmat(&q["v"]),
                    &fs(&q["xi"]),
                    &cmat(&q["i"]),
                    FitOptions::default(),
                )
                .unwrap()
            })
            .collect()
    };
    let clean = fit_set("clean");
    let mw = lr::marks_williams(
        &frequencies,
        &clean.iter().map(|q| q.gamma_per_m).collect::<Vec<_>>(),
        f(&d["marks_williams"]["capacitance"]),
    )
    .unwrap();
    report.carray(
        "Marks-Williams Zc",
        &mw,
        &cs(&d["marks_williams"]["values"]),
    );
    for variant in d["receipts"].as_array().unwrap() {
        let name = s(&variant["name"]);
        let fits = fit_set(s(&variant["fits"]));
        let opts = &variant["options"];
        let consistency = opts.get("consistency_tolerance").map(f).unwrap_or(0.01);
        let residual = opts.get("residual_tolerance").map(f).unwrap_or(1e-3);
        let receipt = lr::line_reference_receipt(
            &frequencies,
            &fits,
            &capacitance_input(&variant["neumann"]),
            &capacitance_input(&variant["dirichlet"]),
            serde_json::json!({"line": "unit", "n": 2}),
            consistency,
            residual,
        )
        .expect("receipt");
        let json = receipt.to_json();
        let p = &variant["receipt"];
        let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&json), keys(p), "{name}: receipt keys");
        for key in [
            "schema",
            "implementation",
            "scope",
            "passed",
            "reasons",
            "identity",
            "frequencies_hz",
        ] {
            assert_eq!(json[key], p[key], "{name}: {key}");
        }
        for key in [
            "capacitance_neumann_f_per_m",
            "capacitance_dirichlet_f_per_m",
            "capacitance_bracket_relative",
            "consistency_tolerance",
            "residual_tolerance",
        ] {
            report.scalar(&format!("receipt {key}"), f(&json[key]), f(&p[key]));
        }
        for key in [
            "field_vs_capacitance_max_relative",
            "max_voltage_fit_residual",
            "max_current_fit_residual",
        ] {
            report.absolute(&format!("receipt {key}"), f(&json[key]), f(&p[key]));
        }
        for key in [
            "gamma_per_m",
            "zc_field_integral_ohm",
            "zc_marks_williams_ohm",
        ] {
            report.carray(&format!("receipt {key}"), &cs(&json[key]), &cs(&p[key]));
        }
        assert_eq!(json["planes"], p["planes"], "{name}: retained planes");
    }
    let neumann = capacitance_input(&d["receipts"][0]["neumann"]);
    let dirichlet = capacitance_input(&d["receipts"][0]["dirichlet"]);
    let errors = &d["receipt_errors"];
    assert_eq!(
        err_text(lr::line_reference_receipt(
            &frequencies[..1],
            &clean,
            &neumann,
            &dirichlet,
            serde_json::json!({}),
            0.01,
            1e-3
        )),
        s(&errors["count"])
    );
    assert_eq!(
        err_text(lr::line_reference_receipt(
            &frequencies,
            &clean,
            &dirichlet,
            &neumann,
            serde_json::json!({}),
            0.01,
            1e-3
        )),
        s(&errors["boundaries"])
    );
    report.finish("line fits and receipts");
}

// ------------------------------------------------------------- modal decay

#[test]
fn modal_projection_and_matrix_pencil() {
    let d = load("modal.json");
    let mut report = Report::default();
    let dt = f(&d["dt_s"]);
    let poles = cs(&d["poles"]);
    let steps: Vec<usize> = (0..d["steps"].as_u64().unwrap() as usize).collect();
    let te = me::clock_times(&steps, dt, Clock::E);
    let th = me::clock_times(&steps, dt, Clock::H);
    report.array("E clock times", &te[..5], &fs(&d["times_e"]));
    report.array("H clock times", &th[..5], &fs(&d["times_h"]));
    let decay = |amplitudes: &[Vec<C64>], times: &[f64]| -> Vec<Vec<f64>> {
        amplitudes
            .iter()
            .map(|a| {
                times
                    .iter()
                    .map(|&t| {
                        let mut x = 0.0;
                        for (m, s) in poles.iter().enumerate() {
                            x += (a[m] * C64::new(s.re * t, s.im * t).exp()).re;
                        }
                        x
                    })
                    .collect()
            })
            .collect()
    };
    let xe = decay(&cmat(&d["amplitudes_e"]), &te);
    let xh = decay(&cmat(&d["amplitudes_h"]), &th);
    let probe = |x: &[Vec<f64>]| -> Vec<f64> {
        x.iter()
            .flat_map(|r| [r[0], r[1], r[199], r[399]])
            .collect()
    };
    report.array("decay samples (E)", &probe(&xe), &fs(&d["samples_e_probe"]));
    report.array("decay samples (H)", &probe(&xh), &fs(&d["samples_h_probe"]));
    let freqs = fs(&d["frequencies_hz"]);
    let de = me::windowed_dft(&xe, &te, &freqs, dt).unwrap();
    let dh = me::windowed_dft(&xh, &th, &freqs, dt).unwrap();
    report.cmatrix("windowed DFT (E)", &de, &cmat(&d["dft_e"]));
    report.cmatrix("windowed DFT (H)", &dh, &cmat(&d["dft_h"]));
    for (m, row) in d["kernels"].as_array().unwrap().iter().enumerate() {
        let kernels: Vec<C64> = freqs
            .iter()
            .map(|&fr| me::modal_kernel(poles[m], fr, &te, dt))
            .collect();
        report.carray("modal kernels", &kernels, &cs(row));
    }
    for (label, dft, times, p) in [
        ("E", &de, &te, &d["projection_e"]),
        ("H", &dh, &th, &d["projection_h"]),
    ] {
        let projection = me::project_modes(dft, &freqs, &poles, times, dt).unwrap();
        report.cmatrix(
            &format!("projected phasors ({label})"),
            &projection.phasors,
            &cmat(&p["phasors"]),
        );
        report.scalar(
            "projector condition",
            projection.condition,
            f(&p["condition"]),
        );
        report.absolute(
            "projection unexplained fraction",
            projection.unexplained_fraction,
            f(&p["unexplained_fraction"]),
        );
    }
    let pencil = &d["pencil"];
    let n = pencil["samples"].as_u64().unwrap() as usize;
    let signal: Vec<f64> = (0..n)
        .map(|k| {
            let t = k as f64 * dt;
            let a = C64::new(1.3, 0.0) * C64::new(poles[0].re * t, poles[0].im * t).exp();
            let b = C64::new(0.4, -0.9) * C64::new(poles[1].re * t, poles[1].im * t).exp();
            (a + b).re
        })
        .collect();
    let mut sigma_max = 0.0f64;
    for (label, found, expected) in [
        (
            "matrix pencil poles",
            me::estimate_poles(&signal, dt, 2, None).unwrap(),
            cs(&pencil["found"]),
        ),
        (
            "matrix pencil poles (L=150)",
            me::estimate_poles(&signal, dt, 2, Some(150)).unwrap(),
            cs(&pencil["found_pencil150"]),
        ),
    ] {
        report.carray(label, &found, &expected);
        for (r, p) in found.iter().zip(&expected) {
            sigma_max = sigma_max.max((r.re - p.re).abs() / p.re.abs());
        }
    }
    let three = cs(&pencil["three_poles"]);
    let signal3: Vec<f64> = (0..n)
        .map(|k| {
            let t = k as f64 * dt;
            let e = |s: C64| C64::new(s.re * t, s.im * t).exp();
            (e(three[0]) + C64::new(0.2, 0.1) * e(three[1]) + C64::new(0.0, 0.05) * e(three[2])).re
        })
        .collect();
    let found3 = me::estimate_poles(&signal3, dt, 3, None).unwrap();
    report.carray(
        "matrix pencil poles (3 modes)",
        &found3,
        &cs(&pencil["found_three"]),
    );
    for (r, p) in found3.iter().zip(cs(&pencil["found_three"])) {
        sigma_max = sigma_max.max((r.re - p.re).abs() / p.re.abs());
    }
    println!("matrix pencil decay-rate (Re s) max relative difference: {sigma_max:.3e}");
    assert!(sigma_max <= 1e-9, "decay rates agree to 1e-9 relative");

    let hand =
        |negative: Vec<String>, closure: f64, consistency: Vec<(String, f64)>| ModeChannels {
            pole_per_s: [-1.0, 1.0],
            frequency_hz: 0.0,
            loaded_q_pole: 0.0,
            loaded_q_ledger: 0.0,
            stored_energy_coefficient_j: 0.0,
            rate_energy_j: 0.0,
            power_out_w: Vec::new(),
            channel_q: Vec::new(),
            intrinsic_q: 100.0,
            radiation_q: 0.0,
            material_q: 0.0,
            external_q: vec![("P1".into(), 50.0)],
            terminal_voltage_consistency: consistency,
            negative_channels: negative,
            pole_closure_relative: closure,
        };
    let full = hand(vec!["flux".into()], 0.1, vec![("P1".into(), 0.5)]);
    admission_check(
        &mut report,
        &me::admit_channels(&full, AdmissionTolerances::default(), Some(0.2)),
        &d["hand_admission"]["full"],
    );
    let missing = hand(Vec::new(), 0.0, Vec::new());
    admission_check(
        &mut report,
        &me::admit_channels(&missing, AdmissionTolerances::default(), None),
        &d["hand_admission"]["missing"],
    );
    let errors = &d["errors"];
    assert_eq!(
        err_text(me::project_modes(
            &[vec![C64::new(1.0, 0.0); 2], vec![C64::new(1.0, 0.0); 2]],
            &[1e9, 2e9],
            &[C64::new(0.0, 1e9)],
            &[0.0, 1e-12],
            1e-12
        )),
        s(&errors["decaying"])
    );
    assert_eq!(
        err_text(me::project_modes(
            &vec![vec![C64::new(1.0, 0.0)]; 2],
            &[1e9],
            &poles,
            &te,
            dt
        )),
        s(&errors["frequencies"])
    );
    assert_eq!(
        err_text(me::project_modes(
            &vec![vec![C64::new(1.0, 0.0); 3]; 2],
            &[1e9, 2e9],
            &poles,
            &te,
            dt
        )),
        s(&errors["inputs"])
    );
    assert_eq!(
        err_text(me::estimate_poles(&signal[..15], dt, 2, None)),
        s(&errors["samples"])
    );
    assert_eq!(
        err_text(me::windowed_dft(
            &vec![vec![1.0; 3]; 2],
            &te[..4],
            &freqs,
            dt
        )),
        s(&errors["shape"])
    );
    report.finish("modal projection and matrix pencil");
}
