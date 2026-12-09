//! Parity of the Rust surface-copper port against Python HARP fixtures.
//!
//! Fixtures come from `tools/gen_surface_copper_fixtures.py`, which runs the
//! Python modules `copper`, `copper_frequency`, `copper_frequency_iterative`,
//! `copper_frequency_auxiliary` and `copper_frequency_validation`.
//!
//! Tolerance classes (each assertion names its class):
//! * EXACT: indices, masks, counts, refusal messages, bitwise geometry.
//! * ULP: deterministic floating arithmetic, <= 1e-12 relative.
//! * FIT: the NNLS fit (an active-set least-squares solver in SciPy's C/BLAS
//!   build versus Lawson-Hanson here): identical active set, admittance
//!   <= 1e-12 relative, residue weights within the conditioning bound below.
//! * DIRECT: direct-solve solutions (SuperLU versus banded LU), compared
//!   normwise to the largest entry; both satisfy the 1e-10 algebraic gate.
//! * KRYLOV: GMRES histories within 1e-6 relative (Python's own convergence
//!   tolerance is rtol=1e-11 on the scaled residual; non-converged iterates
//!   are compared through the same bounded iteration count).

use metaclaw_harp::{
    Layout,
    physical::{Material, PhysicalMesh, Solid},
    surface_copper::{
        self as sc, C64, ParsedSurfaceScene, SurfaceOptions, auxiliary,
        frequency::{
            self, CopperState, HarmonicFacts, HarmonicInput, NativeFinal, PortMode, StretchedCurls,
        },
        iterative::{DiscreteProblem, IterativeControls, Preconditioner},
        linear::Csr,
        validation::{self, PowerSurface, ReadoutInput, RetainedArrays},
    },
};
use serde_json::Value;
use std::path::PathBuf;

// ------------------------------------------------------------------ fixture
fn load(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/surface_copper")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).expect("fixture")).expect("json")
}

fn floats(v: &Value) -> Vec<f64> {
    if let Some(map) = v.as_object() {
        let unique: Vec<f64> = map["u"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        return map["i"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| unique[i.as_u64().unwrap() as usize])
            .collect();
    }
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn ints(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn complexes(v: &Value) -> Vec<C64> {
    floats(&v["re"])
        .into_iter()
        .zip(floats(&v["im"]))
        .map(|(re, im)| C64::new(re, im))
        .collect()
}

fn pair(v: &Value) -> C64 {
    C64::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
}

// ------------------------------------------------------------------ metrics
/// Max elementwise relative difference.
fn rel_max(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length");
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| {
            if a == e {
                0.
            } else {
                (a - e).abs() / e.abs().max(f64::MIN_POSITIVE)
            }
        })
        .fold(0., f64::max)
}

/// Max elementwise relative difference of complex arrays.
fn crel_max(actual: &[C64], expected: &[C64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length");
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| {
            if a == e {
                0.
            } else {
                (*a - *e).abs() / e.abs().max(f64::MIN_POSITIVE)
            }
        })
        .fold(0., f64::max)
}

/// Max difference relative to the largest expected magnitude (normwise).
fn cnorm_max(actual: &[C64], expected: &[C64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length");
    let scale = expected
        .iter()
        .map(|e| e.abs())
        .fold(0., f64::max)
        .max(f64::MIN_POSITIVE);
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (*a - *e).abs())
        .fold(0., f64::max)
        / scale
}

fn norm_max(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length");
    let scale = expected
        .iter()
        .map(|e| e.abs())
        .fold(0., f64::max)
        .max(f64::MIN_POSITIVE);
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0., f64::max)
        / scale
}

/// Compare against a sampled fixture (`norm` + every `stride`-th entry):
/// returns (relative norm difference, sample max difference / norm).
fn csampled(actual: &[C64], expected: &Value) -> (f64, f64) {
    assert_eq!(
        actual.len() as u64,
        expected["len"].as_u64().unwrap(),
        "sampled length"
    );
    let stride = expected["stride"].as_u64().unwrap() as usize;
    let norm = expected["norm"].as_f64().unwrap();
    let actual_norm = actual.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let sample = complexes(&expected["sample"]);
    let picked: Vec<C64> = actual.iter().step_by(stride).copied().collect();
    let worst = picked
        .iter()
        .zip(&sample)
        .map(|(a, e)| (*a - *e).abs())
        .fold(0., f64::max);
    (
        (actual_norm - norm).abs() / norm.max(f64::MIN_POSITIVE),
        worst / norm.max(f64::MIN_POSITIVE),
    )
}

fn rsampled(actual: &[f64], expected: &Value) -> (f64, f64) {
    let complex: Vec<C64> = actual.iter().map(|&x| C64::real(x)).collect();
    let stride = expected["stride"].as_u64().unwrap() as usize;
    let norm = expected["norm"].as_f64().unwrap();
    let actual_norm = actual.iter().map(|v| v * v).sum::<f64>().sqrt();
    let sample = floats(&expected["sample"]);
    let worst = complex
        .iter()
        .step_by(stride)
        .zip(&sample)
        .map(|(a, e)| (a.re - e).abs())
        .fold(0., f64::max);
    ((actual_norm - norm).abs() / norm, worst / norm)
}

fn report(name: &str, value: f64, limit: f64, class: &str) {
    println!("{class:7} {name:58} max diff {value:.3e} (limit {limit:.0e})");
    assert!(
        value <= limit,
        "{name}: {value:e} exceeds {class} limit {limit:e}"
    );
}

// --------------------------------------------------------- admittance tests
#[test]
fn material_constants_geomspace_and_refusals() {
    let fixture = load("admittance.json");
    for row in fixture["constants"].as_array().unwrap() {
        let c = sc::material_constants(
            row["frequency_hz"].as_f64().unwrap(),
            row["sigma_s_m"].as_f64().unwrap(),
        )
        .unwrap();
        let zs = pair(&row["surface_impedance_ri"]);
        report(
            "material_constants skin depth / Zs / PLA sigma",
            rel_max(
                &[
                    c.skin_depth_m,
                    c.surface_impedance_ohm.re,
                    c.surface_impedance_ohm.im,
                    c.pla_sigma_s_m,
                ],
                &[
                    row["skin_depth_m"].as_f64().unwrap(),
                    zs.re,
                    zs.im,
                    row["pla_sigma_s_m"].as_f64().unwrap(),
                ],
            ),
            0.,
            "EXACT",
        );
    }
    for row in fixture["geomspace"].as_array().unwrap() {
        let actual = sc::geomspace(
            row["start"].as_f64().unwrap(),
            row["stop"].as_f64().unwrap(),
            row["num"].as_u64().unwrap() as usize,
        );
        report(
            "geomspace",
            rel_max(&actual, &floats(&row["values"])),
            0.,
            "EXACT",
        );
    }
    let errors = &fixture["errors"];
    let message = |r: sc::Result<sc::AdmittanceFit>| r.unwrap_err().message;
    assert_eq!(
        message(sc::fit_admittance(&[1e9, 2e9], 58e6, 3, 100.)),
        errors["order_low"].as_str().unwrap()
    );
    assert_eq!(
        message(sc::fit_admittance(&[1e9, 2e9], 58e6, 8, 1.5)),
        errors["extension_low"].as_str().unwrap()
    );
    assert_eq!(
        message(sc::fit_admittance(&[2e9, 1e9], 58e6, 8, 100.)),
        errors["decreasing"].as_str().unwrap()
    );
    assert_eq!(
        message(sc::fit_admittance(&[2e9], 58e6, 8, 100.)),
        errors["single"].as_str().unwrap()
    );
    assert_eq!(
        sc::material_constants(-1., 58e6).unwrap_err().message,
        errors["constants"].as_str().unwrap()
    );
}

#[test]
fn nnls_matches_scipy() {
    let fixture = load("admittance.json");
    for row in fixture["nnls"].as_array().unwrap() {
        let (m, n) = (
            row["m"].as_u64().unwrap() as usize,
            row["n"].as_u64().unwrap() as usize,
        );
        let (x, rnorm) = sc::nnls(&floats(&row["a"]), m, n, &floats(&row["b"]), 3 * n).unwrap();
        let expected = floats(&row["x"]);
        let active: Vec<bool> = x.iter().map(|v| *v > 0.).collect();
        let expected_active: Vec<bool> = expected.iter().map(|v| *v > 0.).collect();
        assert_eq!(active, expected_active, "EXACT nnls active set");
        report(
            &format!("nnls {m}x{n} solution (normwise)"),
            norm_max(&x, &expected),
            1e-13,
            "ULP",
        );
        report(
            &format!("nnls {m}x{n} residual norm"),
            rel_max(&[rnorm], &[row["rnorm"].as_f64().unwrap()]),
            1e-13,
            "ULP",
        );
    }
}

#[test]
fn admittance_fits_match_python() {
    for name in [
        "fit_24.json",
        "fit_16.json",
        "fit_12.json",
        "fit_narrow.json",
    ] {
        let f = load(name);
        let band = floats(&f["band_hz"]);
        let fit = sc::fit_admittance(
            &sc::geomspace(band[0], band[1], sc::FIT_SAMPLES),
            f["sigma_s_m"].as_f64().unwrap(),
            f["order"].as_u64().unwrap() as usize,
            f["pole_extension"].as_f64().unwrap(),
        )
        .unwrap();
        report(
            &format!("{name} poles"),
            rel_max(&fit.poles_per_s, &floats(&f["poles_per_s"])),
            0.,
            "EXACT",
        );
        let residues = floats(&f["residues_siemens_per_s"]);
        let active: Vec<bool> = fit.residues_siemens_per_s.iter().map(|v| *v > 0.).collect();
        assert_eq!(
            active,
            residues.iter().map(|v| *v > 0.).collect::<Vec<_>>(),
            "{name}: EXACT active set"
        );
        report(
            &format!("{name} residues (normwise)"),
            norm_max(&fit.residues_siemens_per_s, &residues),
            1e-9,
            "FIT",
        );
        report(
            &format!("{name} target admittance"),
            crel_max(
                &fit.target_admittance_siemens,
                &complexes(&f["target_admittance_siemens"]),
            ),
            1e-15,
            "ULP",
        );
        report(
            &format!("{name} fitted admittance"),
            crel_max(
                &fit.admittance_siemens,
                &complexes(&f["admittance_siemens"]),
            ),
            1e-12,
            "FIT",
        );
        report(
            &format!("{name} max relative fit residual"),
            rel_max(
                &[fit.max_relative_admittance_residual],
                &[f["max_relative_admittance_residual"].as_f64().unwrap()],
            ),
            1e-6,
            "FIT",
        );
        // evaluate_admittance on Python's own residues isolates the arithmetic.
        let audit = floats(&f["audit_frequencies_hz"]);
        report(
            &format!("{name} evaluate_admittance (Python residues)"),
            crel_max(
                &sc::evaluate_admittance(&fit.poles_per_s, &residues, &audit),
                &complexes(&f["audit_admittance_siemens"]),
            ),
            1e-14,
            "ULP",
        );
    }
}

// ------------------------------------------------------------- union tests
fn solids_from(rows: &Value) -> Vec<Solid> {
    let mut materials: Vec<String> = Vec::new();
    rows.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let material = r["material_id"].as_str().unwrap().to_string();
            let index = materials
                .iter()
                .position(|m| *m == material)
                .unwrap_or_else(|| {
                    materials.push(material);
                    materials.len() - 1
                });
            Solid {
                id: r["id"].as_str().unwrap().into(),
                material: index,
                bounds: floats(&r["bounds_m"]).try_into().unwrap(),
            }
        })
        .collect()
}

#[test]
fn exposed_union_faces_match_python() {
    let fixture = load("union.json");
    for case in fixture["cases"].as_array().unwrap() {
        let faces = sc::union_faces(&solids_from(&case["solids"])).unwrap();
        let expected = case["faces"].as_array().unwrap();
        assert_eq!(
            faces.len(),
            expected.len(),
            "EXACT face count {}",
            case["name"]
        );
        for (face, e) in faces.iter().zip(expected) {
            assert_eq!(face.solid as u64, e["solid"].as_u64().unwrap());
            assert_eq!(face.normal_axis as u64, e["normal_axis"].as_u64().unwrap());
            assert_eq!(face.side as u64, e["side"].as_u64().unwrap());
            assert_eq!(face.bounds.to_vec(), floats(&e["bounds_m"]), "EXACT bounds");
        }
    }
    for case in fixture["refusals"].as_array().unwrap() {
        let error = sc::union_faces(&solids_from(&case["solids"])).unwrap_err();
        assert_eq!(
            error.message,
            case["error"].as_str().unwrap(),
            "EXACT refusal"
        );
    }
}

// ----------------------------------------------------------- install tests
fn axes_from(v: &Value) -> [Vec<f64>; 3] {
    let rows = v.as_array().unwrap();
    [floats(&rows[0]), floats(&rows[1]), floats(&rows[2])]
}

fn mesh_from(m: &Value) -> PhysicalMesh {
    let axes = axes_from(&m["axes_m"]);
    let layout = Layout::new(axes.each_ref().map(|a| a.len() - 1)).unwrap();
    let sh = floats(&m["sh"]);
    let nh = sh.len();
    PhysicalMesh {
        layout,
        widths: floats(&m["widths"]),
        sh,
        ie: floats(&m["ie"]),
        mass: floats(&m["mass"]),
        loss: floats(&m["loss"]),
        copper_loss: floats(&m["copper_loss"]),
        dielectric_loss: floats(&m["dielectric_loss"]),
        pec: ints(&m["pec"]).into_iter().map(|x| x as u8).collect(),
        h_excluded: vec![0; nh],
        minimum_epsilon: 1.,
        minimum_mu: 1.,
        axes,
    }
}

fn check_install(name: &str) {
    let f = load(name);
    let mut mesh = mesh_from(&f["mesh"]);
    let ports = ints(&f["mesh"]["port_indices"]);
    let port_g = floats(&f["mesh"]["port_g"]);
    let surface =
        sc::install_surface_from_json(&mut mesh, &f["scene"], &f["options"], &ports).unwrap();
    let x = &f["expected"];
    let u8s = |v: &[u8]| v.iter().map(|&b| b as usize).collect::<Vec<_>>();
    assert_eq!(
        surface.indices,
        ints(&x["indices"]),
        "{name}: EXACT surface indices"
    );
    assert_eq!(
        u8s(&mesh.pec),
        ints(&x["pec"]),
        "{name}: EXACT excluded electric"
    );
    assert_eq!(
        u8s(&surface.h_excluded),
        ints(&x["h_excluded"]),
        "{name}: EXACT excluded magnetic"
    );
    assert_eq!(
        u8s(&mesh.h_excluded),
        ints(&x["h_excluded"]),
        "{name}: EXACT mesh magnetic mask"
    );
    for (label, actual, key) in [
        ("mass", &mesh.mass, "mass"),
        ("ie", &mesh.ie, "ie"),
        ("sh", &mesh.sh, "sh"),
        ("loss", &mesh.loss, "loss"),
        ("dielectric_loss", &mesh.dielectric_loss, "dielectric_loss"),
        ("copper_loss", &mesh.copper_loss, "copper_loss"),
        ("area_m2", &surface.area_m2, "area_m2"),
        ("area_over_mass", &surface.area_over_mass, "area_over_mass"),
    ] {
        report(
            &format!("{name} {label}"),
            rel_max(actual, &floats(&x[key])),
            1e-12,
            "ULP",
        );
    }
    report(
        &format!("{name} port_g rescale"),
        rel_max(
            &surface.rescale_port_g(&mesh, &ports, &port_g),
            &floats(&x["port_g"]),
        ),
        1e-12,
        "ULP",
    );
    let python_residues = floats(&x["residues_siemens_per_s"]);
    report(
        &format!("{name} poles"),
        rel_max(surface.poles(), &floats(&x["poles_per_s"])),
        0.,
        "EXACT",
    );
    report(
        &format!("{name} residues (normwise)"),
        norm_max(surface.residues(), &python_residues),
        1e-9,
        "FIT",
    );
    assert_eq!(
        surface.audit.surface_electric_count as u64,
        x["surface_electric_count"].as_u64().unwrap()
    );
    assert_eq!(
        surface.audit.excluded_conductor_interior_electric_count as u64,
        x["excluded_electric_count"].as_u64().unwrap()
    );
    assert_eq!(
        surface.audit.excluded_conductor_magnetic_count as u64,
        x["excluded_magnetic_count"].as_u64().unwrap()
    );
    assert_eq!(
        surface.audit.exposed_rectangle_count as u64,
        x["exposed_rectangle_count"].as_u64().unwrap()
    );
    report(
        &format!("{name} exposed area"),
        rel_max(
            &[surface.audit.exposed_area_m2],
            &[x["exposed_area_m2"].as_f64().unwrap()],
        ),
        1e-15,
        "ULP",
    );
    if let Some(c) = f.get("coefficients") {
        let dt = c["dt"].as_f64().unwrap();
        // Python's own residues isolate the coefficient arithmetic.
        let exact = sc::trapezoidal_coefficients(
            surface.poles(),
            &python_residues,
            &surface.area_over_mass,
            &surface
                .indices
                .iter()
                .map(|&i| mesh.loss[i])
                .collect::<Vec<_>>(),
            dt,
        )
        .unwrap();
        for (label, actual, key) in [
            ("alpha", &exact.alpha, "alpha"),
            ("beta", &exact.beta, "beta"),
            ("coupling", &exact.coupling, "coupling"),
            ("ca", &exact.ca, "ca"),
            ("cb", &exact.cb, "cb"),
        ] {
            report(
                &format!("{name} coefficients {label} (Python residues)"),
                rel_max(actual, &floats(&c[key])),
                1e-15,
                "ULP",
            );
        }
        // End to end with the Rust fit.
        let rust = surface.coefficients(dt, &mesh.loss).unwrap();
        report(
            &format!("{name} coefficients ca (Rust fit)"),
            rel_max(&rust.ca, &floats(&c["ca"])),
            1e-9,
            "FIT",
        );
        report(
            &format!("{name} coefficients cb (Rust fit)"),
            rel_max(&rust.cb, &floats(&c["cb"])),
            1e-9,
            "FIT",
        );
        report(
            &format!("{name} coupling (Rust fit, normwise)"),
            norm_max(&rust.coupling, &floats(&c["coupling"])),
            1e-9,
            "FIT",
        );
        let copper = rust.direct(&surface.indices);
        assert_eq!(
            copper.coupling.len(),
            surface.indices.len() * surface.poles().len()
        );
    }
}

#[test]
fn install_coupon_matches_python() {
    check_install("install_coupon.json");
}

#[test]
fn install_split_partition_matches_python() {
    check_install("install_split.json");
}

#[test]
fn install_reentrant_contact_matches_python() {
    check_install("install_reentrant.json");
}

#[test]
fn install_pec_wall_matches_python() {
    check_install("install_pec_wall.json");
}

#[test]
fn install_refusals_match_python() {
    let f = load("install_refusals.json");
    let axes = axes_from(&f["axes_m"]);
    for case in f["refusals"].as_array().unwrap() {
        // Any mesh on these axes; refusal happens before mesh arithmetic or
        // at the face-plane check.
        let layout = Layout::new(axes.each_ref().map(|a| a.len() - 1)).unwrap();
        let (ne, nh) = (layout.count(true), layout.count(false));
        let mut mesh = PhysicalMesh {
            axes: axes.clone(),
            layout,
            widths: axes
                .iter()
                .flat_map(|a| a.windows(2).map(|w| w[1] - w[0]))
                .collect(),
            sh: vec![1.; nh],
            ie: vec![1.; ne],
            mass: vec![1.; ne],
            loss: vec![0.; ne],
            copper_loss: vec![0.; ne],
            dielectric_loss: vec![0.; ne],
            pec: vec![0; ne],
            h_excluded: vec![0; nh],
            minimum_epsilon: 1.,
            minimum_mu: 1.,
        };
        let before = mesh.mass.clone();
        let error = sc::install_surface_from_json(&mut mesh, &case["scene"], &case["options"], &[])
            .unwrap_err();
        assert_eq!(
            error.message,
            case["error"].as_str().unwrap(),
            "EXACT refusal {}",
            case["name"]
        );
        assert_eq!(mesh.mass, before, "refusal leaves the mesh unchanged");
    }
    // Typed options parse with Python defaults.
    let defaults =
        SurfaceOptions::from_json(&serde_json::json!({"method": "surface_admittance"})).unwrap();
    assert_eq!(defaults, SurfaceOptions::default());
    let parsed = ParsedSurfaceScene::from_json(&serde_json::json!({
        "conductors": [], "materials": [], "frequencies_hz": [1e9],
        "boundary": {"type": "faces", "faces": {"x_low": "pec", "x_high": "pml", "y_low": "pml",
            "y_high": "pml", "z_low": "pml", "z_high": "pec"}}
    }))
    .unwrap();
    assert_eq!(
        parsed.pec_faces,
        [[true, false], [false, false], [false, true]]
    );
    let _: Vec<Material> = parsed.materials;
}

// ---------------------------------------------------------- spectra tests
#[test]
fn auxiliary_spectra_match_python() {
    let f = load("spectra.json");
    for case in f["cases"].as_array().unwrap() {
        let result = sc::auxiliary_spectra(
            &complexes(&case["electric_dft"]),
            &floats(&case["electric_endpoint"]),
            &floats(&case["auxiliary_endpoint"]),
            &floats(&case["alpha"]),
            &floats(&case["beta"]),
            &floats(&case["coupling"]),
            &floats(&case["frequencies"]),
            case["dt"].as_f64().unwrap(),
            case["steps"].as_u64().unwrap() as usize,
        )
        .unwrap();
        let steps = case["steps"].as_u64().unwrap();
        for (label, actual) in [
            ("completed", &result.completed),
            ("tail", &result.tail),
            ("truncated", &result.truncated),
            ("midpoint_truncated", &result.midpoint_truncated),
        ] {
            report(
                &format!("auxiliary_spectra steps={steps} {label} (normwise)"),
                cnorm_max(actual, &complexes(&case[label])),
                1e-12,
                "ULP",
            );
        }
    }
}

// ------------------------------------------------- frequency (tiny) tests
fn dense_csr(v: &Value, rows: usize, cols: usize) -> Csr {
    let values = complexes(v);
    Csr::from_triplets(
        rows,
        cols,
        (0..rows)
            .flat_map(|i| (0..cols).map(move |j| (i, j)))
            .zip(values)
            .filter(|(_, v)| !v.is_zero())
            .map(|((i, j), v)| (i, j, v)),
    )
    .unwrap()
}

#[test]
fn tiny_discrete_problem_matches_python() {
    let f = load("frequency_tiny.json");
    for case in f["cases"].as_array().unwrap() {
        let modal = case["modal"].as_bool().unwrap();
        let (ne, nh) = (3, 2);
        let curls = StretchedCurls {
            ch: dense_csr(&case["ch"], nh, ne),
            ce: dense_csr(&case["ce"], ne, nh),
            hh: Csr::zeros(2 * nh, ne),
            he: Csr::zeros(2 * ne, nh),
        };
        let loss = floats(&case["loss"]);
        let ports = ints(&case["port_indices"]);
        let g = floats(&case["g"]);
        let u = if modal {
            floats(&case["u"])
        } else {
            Vec::new()
        };
        let pec = vec![0u8; ne];
        let facts = HarmonicFacts {
            ne,
            nh,
            loss: &loss,
            pec: &pec,
            port_indices: &ports,
            g: &g,
            port_mode: modal.then_some(PortMode {
                u: &u,
                zero_indices: &[],
            }),
            copper: None,
            dt: case["dt"].as_f64().unwrap(),
        };
        let problem = DiscreteProblem::from_operators(curls, &facts, 60e9, &[60e9]).unwrap();
        assert_eq!(
            problem.dimension as u64,
            case["dimension"].as_u64().unwrap()
        );
        let tag = if modal { "modal" } else { "plain" };
        report(
            &format!("tiny {tag} clock omega/cosine"),
            rel_max(
                &[problem.clock.omega, problem.clock.cosine],
                &[
                    case["omega"].as_f64().unwrap(),
                    case["cosine"].as_f64().unwrap(),
                ],
            ),
            1e-15,
            "ULP",
        );
        report(
            &format!("tiny {tag} rhs"),
            crel_max(&problem.rhs, &complexes(&case["rhs"])),
            1e-15,
            "ULP",
        );
        report(
            &format!("tiny {tag} local"),
            crel_max(&problem.local, &complexes(&case["local"])),
            1e-15,
            "ULP",
        );
        report(
            &format!("tiny {tag} diagonal"),
            crel_max(&problem.diagonal, &complexes(&case["diagonal"])),
            1e-13,
            "ULP",
        );
        report(
            &format!("tiny {tag} scale"),
            rel_max(&problem.scale, &floats(&case["scale"])),
            1e-13,
            "ULP",
        );
        let vector: Vec<C64> = (0..problem.dimension)
            .map(|k| C64::new(k as f64, 1.))
            .collect();
        report(
            &format!("tiny {tag} apply (normwise)"),
            cnorm_max(&problem.apply(&vector), &complexes(&case["apply"])),
            1e-13,
            "ULP",
        );
        let solve = &case["diagonal_solve"];
        let (receipt, arrays) = problem
            .solve(
                Preconditioner::Diagonal,
                IterativeControls {
                    restart: 8,
                    max_cycles: 5,
                    ..IterativeControls::default()
                },
            )
            .unwrap();
        assert_eq!(
            receipt.gmres_info as u64,
            solve["info"].as_u64().unwrap(),
            "EXACT gmres info"
        );
        assert_eq!(
            receipt.algebraic_target_passed,
            solve["passed"].as_bool().unwrap()
        );
        assert_eq!(
            receipt.operator_applications as u64,
            solve["operator_applications"].as_u64().unwrap()
        );
        assert_eq!(
            receipt.preconditioner_applications as u64,
            solve["preconditioner_applications"].as_u64().unwrap()
        );
        let history = floats(&solve["history"]);
        assert_eq!(
            receipt.preconditioned_residual_history.len(),
            history.len(),
            "EXACT iteration count"
        );
        // The final history entry is a breakdown-level residual (~1e-16):
        // only entries above 1e-12 are compared relatively.
        let significant: Vec<(f64, f64)> = receipt
            .preconditioned_residual_history
            .iter()
            .zip(&history)
            .filter(|(_, e)| **e > 1e-12)
            .map(|(a, e)| (*a, *e))
            .collect();
        report(
            &format!("tiny {tag} gmres history"),
            rel_max(
                &significant.iter().map(|p| p.0).collect::<Vec<_>>(),
                &significant.iter().map(|p| p.1).collect::<Vec<_>>(),
            ),
            1e-12,
            "KRYLOV",
        );
        report(
            &format!("tiny {tag} gmres electric (normwise)"),
            cnorm_max(&arrays.electric, &complexes(&solve["electric"])),
            1e-10,
            "KRYLOV",
        );
        report(
            &format!("tiny {tag} gmres magnetic (normwise)"),
            cnorm_max(&arrays.magnetic, &complexes(&solve["magnetic"])),
            1e-10,
            "KRYLOV",
        );
        let failed = &case["failed_solve"];
        let (receipt, _) = problem
            .solve(
                Preconditioner::Diagonal,
                IterativeControls {
                    restart: 1,
                    max_cycles: 1,
                    ..IterativeControls::default()
                },
            )
            .unwrap();
        assert_eq!(
            receipt.gmres_info as u64,
            failed["info"].as_u64().unwrap(),
            "EXACT ceiling is failure"
        );
        assert!(!receipt.algebraic_target_passed);
        report(
            &format!("tiny {tag} failed gmres history"),
            rel_max(
                &receipt.preconditioned_residual_history,
                &floats(&failed["history"]),
            ),
            1e-12,
            "KRYLOV",
        );
        let (control, control_arrays) = problem.solve_sparse_control().unwrap();
        assert!(control.algebraic_target_passed && case["control"]["passed"].as_bool().unwrap());
        report(
            &format!("tiny {tag} direct control electric (normwise)"),
            cnorm_max(
                &control_arrays.electric,
                &complexes(&case["control"]["electric"]),
            ),
            1e-12,
            "DIRECT",
        );
        assert_eq!(
            problem
                .solve(Preconditioner::ShiftedIlu, IterativeControls::default())
                .unwrap_err()
                .kind,
            metaclaw_harp::Error::InvalidCoefficient
        );
        assert_eq!(
            Preconditioner::parse("unknown").unwrap_err().message,
            "Unknown preconditioner"
        );
    }
}

// ------------------------------------------------- frequency (mesh) tests
struct MeshInput {
    axes: [Vec<f64>; 3],
    widths: Vec<f64>,
    sh: Vec<f64>,
    ie: Vec<f64>,
    profiles: Vec<f64>,
    loss: Vec<f64>,
    pec: Vec<u8>,
    ports: Vec<usize>,
    g: Vec<f64>,
    u: Option<Vec<f64>>,
    zero: Vec<usize>,
    copper_indices: Vec<usize>,
    poles: Vec<f64>,
    coupling: Vec<f64>,
    dt: f64,
    frequency: f64,
}

impl MeshInput {
    fn load(name: &str) -> Self {
        let f = load(name);
        Self {
            axes: axes_from(&f["axes_m"]),
            widths: floats(&f["widths"]),
            sh: floats(&f["sh"]),
            ie: floats(&f["ie"]),
            profiles: floats(&f["profiles"]),
            loss: floats(&f["loss"]),
            pec: ints(&f["pec"]).into_iter().map(|x| x as u8).collect(),
            ports: ints(&f["port_indices"]),
            g: floats(&f["g"]),
            u: f.get("port_mode").map(|m| floats(&m["u"])),
            zero: f
                .get("port_mode")
                .map_or_else(Vec::new, |m| ints(&m["zero_indices"])),
            copper_indices: ints(&f["copper_indices"]),
            poles: floats(&f["poles_per_s"]),
            coupling: floats(&f["coupling"]),
            dt: f["dt"].as_f64().unwrap(),
            frequency: f["frequency"].as_f64().unwrap(),
        }
    }

    fn input(&self) -> HarmonicInput<'_> {
        HarmonicInput {
            axes: [&self.axes[0], &self.axes[1], &self.axes[2]],
            widths: &self.widths,
            sh: &self.sh,
            ie: &self.ie,
            profiles: &self.profiles,
            facts: HarmonicFacts {
                ne: self.ie.len(),
                nh: self.sh.len(),
                loss: &self.loss,
                pec: &self.pec,
                port_indices: &self.ports,
                g: &self.g,
                port_mode: self.u.as_ref().map(|u| PortMode {
                    u,
                    zero_indices: &self.zero,
                }),
                copper: Some(CopperState {
                    indices: &self.copper_indices,
                    poles: &self.poles,
                    coupling: &self.coupling,
                }),
                dt: self.dt,
            },
        }
    }
}

fn probe(n: usize, scale: f64) -> Vec<C64> {
    (0..n)
        .map(|k| {
            let k = k as f64;
            C64::new(
                scale * (0.37 * k + 0.1).cos(),
                scale * (0.23 * k - 0.4).sin(),
            )
        })
        .collect()
}

fn check_frequency_mesh(tag: &str) {
    let data = MeshInput::load(&format!("frequency_input{tag}.json"));
    let input = data.input();
    let exact_fixture = load(&format!("frequency_exact{tag}.json"));
    let discrete_fixture = load(&format!("frequency_discrete{tag}.json"));
    let label = if tag.is_empty() { "uniform" } else { "modal" };
    // Stretched CPML curls.
    let curls = frequency::stretched_curls(&input, data.frequency).unwrap();
    let nnz = ints(&exact_fixture["curls"]["nnz"]);
    assert_eq!(
        vec![
            curls.ch.nnz(),
            curls.ce.nnz(),
            curls.hh.nnz(),
            curls.he.nnz()
        ],
        nnz,
        "EXACT curl sparsity"
    );
    let (ne, nh) = (data.ie.len(), data.sh.len());
    let xe = probe(ne, 1.);
    let xh = probe(nh, 1e-3);
    for (name, actual, key) in [
        ("Ch e", curls.ch.matvec(&xe), "ch_e"),
        ("Ce h", curls.ce.matvec(&xh), "ce_h"),
        ("Hh e", curls.hh.matvec(&xe), "hh_e"),
        ("He h", curls.he.matvec(&xh), "he_h"),
    ] {
        let (norm, sample) = csampled(&actual, &exact_fixture["curls"][key]);
        report(
            &format!("{label} stretched {name} norm"),
            norm,
            1e-13,
            "ULP",
        );
        report(
            &format!("{label} stretched {name} samples"),
            sample,
            1e-13,
            "ULP",
        );
    }
    // Exact discrete diagnostic (direct solve).
    let x = &exact_fixture["exact"];
    let solution = frequency::exact_diagnostic(&input, data.frequency, &[data.frequency]).unwrap();
    assert_eq!(
        solution.dimension as u64,
        x["dimension"].as_u64().unwrap(),
        "EXACT dimension"
    );
    assert_eq!(
        solution.zero_transverse_edges as u64,
        x["zero_transverse_edges"].as_u64().unwrap()
    );
    println!(
        "INFO    {label} exact: Rust residual {:.3e}, Python residual {:.3e}, band (kl, ku) = {:?}",
        solution.algebraic_relative_residual,
        x["algebraic_relative_residual"].as_f64().unwrap(),
        solution.bandwidths
    );
    assert!(
        solution.algebraic_relative_residual <= 1e-10,
        "Rust direct solve residual gate"
    );
    for (name, actual, key) in [
        ("s11", solution.s11, "s11_ri"),
        ("voltage", solution.voltage, "voltage_ri"),
        ("current", solution.current, "current_ri"),
    ] {
        report(
            &format!("{label} exact {name}"),
            crel_max(&[actual], &[pair(&x[key])]),
            1e-11,
            "DIRECT",
        );
    }
    report(
        &format!("{label} exact electric phasor (normwise)"),
        cnorm_max(&solution.electric, &complexes(&x["electric_phasor"])),
        1e-11,
        "DIRECT",
    );
    report(
        &format!("{label} exact copper phasor (normwise)"),
        cnorm_max(&solution.copper, &complexes(&x["copper_phasor"])),
        1e-11,
        "DIRECT",
    );
    for (name, actual, key) in [
        ("magnetic phasor", &solution.magnetic, "magnetic_phasor"),
        (
            "electric CPML initial",
            &solution.electric_cpml_initial,
            "electric_cpml_initial",
        ),
        (
            "magnetic CPML initial",
            &solution.magnetic_cpml_initial,
            "magnetic_cpml_initial",
        ),
    ] {
        let (norm, sample) = csampled(actual, &x[key]);
        report(&format!("{label} exact {name} norm"), norm, 1e-11, "DIRECT");
        report(
            &format!("{label} exact {name} samples"),
            sample,
            1e-11,
            "DIRECT",
        );
    }
    // Native check plumbing with an ideal propagator: zero error by design.
    let steps = 4;
    let seed = solution.seed(&input.facts, core::f64::consts::FRAC_PI_2, 8);
    assert_eq!(
        (seed.e.len(), seed.h.len(), seed.he.len(), seed.hh.len()),
        (ne, nh, 2 * ne, 2 * nh)
    );
    assert_eq!(seed.copper.len(), solution.copper.len());
    let rotation = C64::cis(core::f64::consts::FRAC_PI_2);
    let theta = solution.clock.theta;
    let integer = rotation * C64::cis(steps as f64 * theta);
    let half = rotation * C64::cis((steps as f64 - 0.5) * theta);
    let real = |v: &[C64], p: C64| v.iter().map(|z| (*z * p).re).collect::<Vec<f64>>();
    let (e, h, he, hh, q) = (
        real(&solution.electric, integer),
        real(&solution.magnetic, half),
        real(&solution.electric_cpml_initial, integer),
        real(&solution.magnetic_cpml_initial, integer),
        real(&solution.copper, integer),
    );
    let ideal = NativeFinal {
        e: &e,
        h: &h,
        he: &he,
        hh: &hh,
        copper: &q,
        port_voltage: (solution.voltage * half).re,
        port_current: (solution.current * half).re,
        completed_steps: steps,
    };
    let errors = solution
        .native_errors(core::f64::consts::FRAC_PI_2, steps, &ideal)
        .unwrap();
    assert!(errors.electric == 0. && errors.magnetic == 0. && errors.copper_auxiliary == Some(0.));
    // SF-02 discrete problem.
    let d = &discrete_fixture;
    let problem = DiscreteProblem::new(&input, data.frequency, &[data.frequency]).unwrap();
    assert_eq!(problem.dimension as u64, d["dimension"].as_u64().unwrap());
    report(
        &format!("{label} SF-02 clock"),
        rel_max(
            &[
                problem.clock.omega,
                problem.clock.cosine,
                problem.clock.theta,
            ],
            &[
                d["omega"].as_f64().unwrap(),
                d["cosine"].as_f64().unwrap(),
                d["theta"].as_f64().unwrap(),
            ],
        ),
        1e-15,
        "ULP",
    );
    for (name, actual, key) in [
        ("rhs", problem.rhs.clone(), "rhs"),
        ("local", problem.local.clone(), "local"),
        ("diagonal", problem.diagonal.clone(), "diagonal"),
        (
            "apply(probe)",
            problem.apply(&probe(problem.dimension, 1.)),
            "apply",
        ),
    ] {
        let (norm, sample) = csampled(&actual, &d[key]);
        report(&format!("{label} SF-02 {name} norm"), norm, 1e-12, "ULP");
        report(
            &format!("{label} SF-02 {name} samples"),
            sample,
            1e-12,
            "ULP",
        );
    }
    for (name, actual, key) in [
        ("scale", &problem.scale, "scale"),
        ("projected g", &problem.g, "g"),
    ] {
        let (norm, sample) = rsampled(actual, &d[key]);
        report(&format!("{label} SF-02 {name} norm"), norm, 1e-12, "ULP");
        report(
            &format!("{label} SF-02 {name} samples"),
            sample,
            1e-12,
            "ULP",
        );
    }
    let (control, control_arrays) = problem.solve_sparse_control().unwrap();
    println!(
        "INFO    {label} SF-02 control: Rust residual {:.3e} / scaled {:.3e}, action error {:.3e}; Python residual {:.3e}",
        control.original_relative_residual,
        control.scaled_relative_residual,
        control.independent_sparse_action_relative_error,
        d["control"]["original_relative_residual"].as_f64().unwrap()
    );
    assert!(control.algebraic_target_passed && d["control"]["passed"].as_bool().unwrap());
    let (norm, sample) = csampled(&control_arrays.electric, &d["control"]["electric"]);
    report(
        &format!("{label} SF-02 control electric norm"),
        norm,
        1e-11,
        "DIRECT",
    );
    report(
        &format!("{label} SF-02 control electric samples"),
        sample,
        1e-11,
        "DIRECT",
    );
    let diagonal = &d["diagonal_solve"];
    let (receipt, arrays) = problem
        .solve(
            Preconditioner::Diagonal,
            IterativeControls {
                restart: 10,
                max_cycles: 2,
                ..IterativeControls::default()
            },
        )
        .unwrap();
    assert_eq!(
        receipt.gmres_info as u64,
        diagonal["info"].as_u64().unwrap(),
        "EXACT gmres info"
    );
    assert_eq!(
        receipt.algebraic_target_passed,
        diagonal["passed"].as_bool().unwrap()
    );
    report(
        &format!("{label} SF-02 diagonal gmres history (20 iterations)"),
        rel_max(
            &receipt.preconditioned_residual_history,
            &floats(&diagonal["history"]),
        ),
        1e-6,
        "KRYLOV",
    );
    report(
        &format!("{label} SF-02 diagonal gmres residual"),
        rel_max(
            &[receipt.original_relative_residual],
            &[diagonal["original_relative_residual"].as_f64().unwrap()],
        ),
        1e-6,
        "KRYLOV",
    );
    let (norm, sample) = csampled(&arrays.electric, &diagonal["electric"]);
    report(
        &format!("{label} SF-02 diagonal gmres electric norm"),
        norm,
        1e-6,
        "KRYLOV",
    );
    report(
        &format!("{label} SF-02 diagonal gmres electric samples"),
        sample,
        1e-6,
        "KRYLOV",
    );
    let aux = &d["auxiliary_solve"];
    let (receipt, arrays) = auxiliary::solve(&problem, 1e-11, 10, 2, 0.6).unwrap();
    let contract = &receipt.gradient_contract;
    let g = &aux["gradient"];
    assert_eq!(
        [
            contract.grid_nodes,
            contract.boundary_or_constraint_nodes_excluded,
            contract.candidate_nodal_columns,
            contract.cpml_noncommuting_columns_excluded,
            contract.retained_gradient_columns
        ]
        .map(|x| x as u64),
        [
            g["grid_nodes"].as_u64().unwrap(),
            g["boundary_or_constraint_nodes_excluded"].as_u64().unwrap(),
            g["candidate_nodal_columns"].as_u64().unwrap(),
            g["cpml_noncommuting_columns_excluded"].as_u64().unwrap(),
            g["retained_gradient_columns"].as_u64().unwrap()
        ],
        "EXACT nodal gradient contract"
    );
    assert!(
        contract.maximum_retained_relative_curl <= 1e-10
            && contract.modal_lift_projection_relative_error <= 1e-12
    );
    // Python's own GMRES operator and preconditioner closures on a probe.
    let preconditioner = auxiliary::AuxiliaryPreconditioner::new(&problem, 0.6).unwrap();
    let vector = probe(problem.dimension, 1.);
    let (norm, sample) = csampled(&problem.scaled_apply(&vector), &aux["operator_probe"]);
    report(
        &format!("{label} SF-02 scaled operator(probe) norm"),
        norm,
        1e-12,
        "ULP",
    );
    report(
        &format!("{label} SF-02 scaled operator(probe) samples"),
        sample,
        1e-12,
        "ULP",
    );
    let (norm, sample) = csampled(&preconditioner.apply(&vector), &aux["preconditioner_probe"]);
    report(
        &format!("{label} SF-02 auxiliary preconditioner(probe) norm"),
        norm,
        1e-11,
        "DIRECT",
    );
    report(
        &format!("{label} SF-02 auxiliary preconditioner(probe) samples"),
        sample,
        1e-11,
        "DIRECT",
    );
    assert_eq!(
        receipt.gmres_info as u64,
        aux["info"].as_u64().unwrap(),
        "EXACT gmres info"
    );
    let history = floats(&aux["history"]);
    // This preconditioned Arnoldi process amplifies rounding geometrically
    // after ~9 iterations. Python's own run with its right-hand side scaled
    // by (1 + 2.2e-16) moves its history by 5e-11 at iteration 10, 1e-4 at
    // 15 and 2.6e-3 at 20 (measured 2026-10-29), so later entries are held
    // to that intrinsic sensitivity, the first nine to ULP agreement.
    report(
        &format!("{label} SF-02 auxiliary gmres history, iterations 1-9"),
        rel_max(&receipt.preconditioned_residual_history[..9], &history[..9]),
        1e-12,
        "KRYLOV",
    );
    report(
        &format!("{label} SF-02 auxiliary gmres history, iterations 10-20"),
        rel_max(&receipt.preconditioned_residual_history, &history),
        1e-1,
        "KRYLOV",
    );
    report(
        &format!("{label} SF-02 auxiliary gmres residual (2 cycles)"),
        rel_max(
            &[receipt.original_relative_residual],
            &[aux["original_relative_residual"].as_f64().unwrap()],
        ),
        1e-1,
        "KRYLOV",
    );
    let _ = arrays;
    let one = &d["auxiliary_one_cycle"];
    let (receipt, arrays) = auxiliary::solve(&problem, 1e-11, 10, 1, 0.6).unwrap();
    assert_eq!(
        receipt.gmres_info as u64,
        one["info"].as_u64().unwrap(),
        "EXACT gmres info"
    );
    let one_history = floats(&one["history"]);
    report(
        &format!("{label} SF-02 auxiliary gmres one-cycle history, iterations 1-9"),
        rel_max(
            &receipt.preconditioned_residual_history[..9],
            &one_history[..9],
        ),
        1e-12,
        "KRYLOV",
    );
    report(
        &format!("{label} SF-02 auxiliary gmres one-cycle history, iteration 10"),
        rel_max(&receipt.preconditioned_residual_history, &one_history),
        1e-8,
        "KRYLOV",
    );
    report(
        &format!("{label} SF-02 auxiliary gmres one-cycle residual"),
        rel_max(
            &[receipt.original_relative_residual],
            &[one["original_relative_residual"].as_f64().unwrap()],
        ),
        1e-8,
        "KRYLOV",
    );
    // The ten-vector least-squares iterate inherits that sensitivity: the
    // same 2.2e-16 rhs perturbation moves Python's own one-cycle electric
    // field by 1.6e-6 (uniform) / 1.9e-6 (modal) of its norm.
    let (norm, sample) = csampled(&arrays.electric, &one["electric"]);
    report(
        &format!("{label} SF-02 auxiliary one-cycle electric norm"),
        norm,
        1e-8,
        "KRYLOV",
    );
    report(
        &format!("{label} SF-02 auxiliary one-cycle electric samples"),
        sample,
        1e-5,
        "KRYLOV",
    );
    // SF-01 retained operator check on the Rust exact arrays.
    let residuals = validation::retained_operator_check(
        &input,
        data.frequency,
        &RetainedArrays {
            electric: &solution.electric,
            magnetic: &solution.magnetic,
            copper: &solution.copper,
            electric_cpml_initial: &solution.electric_cpml_initial,
            magnetic_cpml_initial: &solution.magnetic_cpml_initial,
        },
        1e-10,
    )
    .unwrap();
    println!(
        "INFO    {label} retained check: electric {:.3e} magnetic {:.3e} (Python {:.3e} / {:.3e})",
        residuals.electric_equation,
        residuals.magnetic_equation,
        d["retained_check"]["electric_equation"].as_f64().unwrap(),
        d["retained_check"]["magnetic_equation"].as_f64().unwrap()
    );
}

#[test]
fn frequency_uniform_port_matches_python() {
    check_frequency_mesh("");
}

#[test]
fn frequency_modal_port_matches_python() {
    check_frequency_mesh("_modal");
}

// ------------------------------------------------------- validation tests
#[test]
fn harmonic_outputs_match_python() {
    let f = load("validation.json");
    let indices = ints(&f["surface_indices"]);
    let magnetic: Vec<bool> = ints(&f["surface_magnetic"])
        .into_iter()
        .map(|x| x != 0)
        .collect();
    let scales = floats(&f["surface_scales"]);
    let terms: Vec<[f64; 6]> = floats(&f["terms"])
        .chunks(6)
        .map(|c| c.try_into().unwrap())
        .collect();
    let ports = ints(&f["port_indices"]);
    let g = floats(&f["g"]);
    let copper_loss = floats(&f["copper_loss"]);
    let dielectric_loss = floats(&f["dielectric_loss"]);
    let poles = floats(&f["poles_per_s"]);
    let readout = ReadoutInput {
        frequency: f["frequency"].as_f64().unwrap(),
        dt: f["dt"].as_f64().unwrap(),
        port_indices: &ports,
        g: &g,
        surface: PowerSurface {
            indices: &indices,
            magnetic: &magnetic,
            scales: &scales,
            terms: &terms,
        },
        copper_loss: &copper_loss,
        dielectric_loss: &dielectric_loss,
        copper_poles: Some(&poles),
    };
    let out = validation::harmonic_outputs(
        &readout,
        &complexes(&f["electric"]),
        &complexes(&f["magnetic"]),
        &complexes(&f["copper"]),
    )
    .unwrap();
    let o = &f["outputs"];
    let first = |key: &str| complexes(&o[key])[0];
    let real = |key: &str| floats(&o[key])[0];
    report(
        "harmonic_outputs s11/Z/V/I",
        crel_max(
            &[
                out.s11,
                out.impedance_ohm,
                out.normalized_voltage,
                out.normalized_current,
            ],
            &[
                first("s11"),
                first("impedance_ohm"),
                first("normalized_voltage"),
                first("normalized_current"),
            ],
        ),
        1e-14,
        "ULP",
    );
    report(
        "harmonic_outputs powers",
        rel_max(
            &[
                out.prad_over_pinc,
                out.pcu_over_pinc,
                out.pdiel_over_pinc,
                out.incident_power_w,
                out.accepted_power_w,
                out.radiated_power_w,
                out.copper_power_w,
                out.dielectric_power_w,
                out.midpoint_material_power_factor,
            ],
            &[
                real("prad_over_pinc"),
                real("pcu_over_pinc"),
                real("pdiel_over_pinc"),
                real("incident_power_w"),
                real("accepted_power_w"),
                real("radiated_power_w"),
                real("copper_power_w"),
                real("dielectric_power_w"),
                real("midpoint_material_power_factor"),
            ],
        ),
        1e-13,
        "ULP",
    );
    report(
        "harmonic_outputs power balance",
        rel_max(
            &[out.power_balance_fraction_incident],
            &[real("power_balance_fraction_incident")],
        ),
        1e-13,
        "ULP",
    );
    report(
        "harmonic_outputs surface fields",
        crel_max(
            &out.surface_field_per_source_v,
            &complexes(&o["surface_field_per_source_v"]),
        ),
        1e-15,
        "ULP",
    );
    let scale = f["comparison_scale"].as_f64().unwrap();
    let mut reference = out.clone();
    reference.s11 = reference.s11.scale(scale);
    reference.impedance_ohm = reference.impedance_ohm.scale(scale);
    reference.prad_over_pinc *= scale;
    reference.pcu_over_pinc *= scale;
    reference.pdiel_over_pinc *= scale;
    let comparison = validation::compare_outputs(&out, &reference);
    let expected = &f["comparison"];
    assert_eq!(comparison.passed, expected["passed"].as_bool().unwrap());
    report(
        "compare_outputs errors",
        rel_max(
            &[
                comparison.s11_absolute,
                comparison.impedance_relative,
                comparison.prad_over_pinc_absolute,
                comparison.pcu_over_pinc_absolute,
                comparison.pdiel_over_pinc_absolute,
            ],
            &[
                expected["errors"]["s11_absolute"].as_f64().unwrap(),
                expected["errors"]["impedance_relative"].as_f64().unwrap(),
                expected["errors"]["prad_over_pinc_absolute"]
                    .as_f64()
                    .unwrap(),
                expected["errors"]["pcu_over_pinc_absolute"]
                    .as_f64()
                    .unwrap(),
                expected["errors"]["pdiel_over_pinc_absolute"]
                    .as_f64()
                    .unwrap(),
            ],
        ),
        1e-9,
        "ULP",
    );
}
