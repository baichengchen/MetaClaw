//! Parity of the whole-device gap port against the retained Python owners.
//! Fixtures: tools/gen_whole_device_gap_fixtures.py. Structural/numerical
//! parity only; no physical accuracy, convergence or certificate is claimed.
#![allow(clippy::type_complexity)]
use metaclaw_harp::grid::Layout;
use metaclaw_harp::whole_device::{
    constraints::{self, AuditInputs, AuditOptions, MeshTopology},
    curl_complete::{self, Options as CurlOptions, PriorModel},
    dynamic_repair::{self, DynamicPlan, ElectricRankExchange},
    enrichment::{self, Options as EnrichmentOptions},
    family_law::{self, CoefficientLaw, NativeOperator, format_g},
    original::{Limits as OriginalLimits, OriginalFamily},
    original_writer,
    pod::Limits as PodLimits,
    preparation::{AffineCoefficients, CoefficientsInput, Limits},
    reference,
    response::Complex64,
    shifted, window_bundle,
};
use serde_json::{Value, json};

fn fixture(name: &str) -> Value {
    let path = format!(
        "{}/tests/fixtures/whole_device_gap/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}
fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}
fn c64s(v: &Value) -> Vec<Complex64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| Complex64::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
        .collect()
}
fn message(python: &Value) -> String {
    let s = python.as_str().unwrap();
    s.split_once(": ").map_or(s, |x| x.1).to_string()
}
fn assert_message(result: Result<impl Sized, String>, python: &Value) {
    let expected = message(python);
    match result {
        Ok(_) => panic!("expected rejection: {expected}"),
        Err(e) => assert!(e.contains(&expected), "Rust `{e}` vs Python `{expected}`"),
    }
}
/// max |a-b| / max(||b||_inf, floor)
fn rel(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b
        .iter()
        .fold(0f64, |m, x| m.max(x.abs()))
        .max(f64::MIN_POSITIVE);
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((x - y).abs())) / scale
}
fn crel(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b
        .iter()
        .fold(0f64, |m, z| m.max(z.norm()))
        .max(f64::MIN_POSITIVE);
    a.iter()
        .zip(b)
        .fold(0f64, |m, (x, y)| m.max((x - y).norm()))
        / scale
}
fn model(v: &Value) -> AffineCoefficients {
    AffineCoefficients::prepare_exact_piecewise_affine(
        CoefficientsInput {
            knots: &f64s(&v["knots"]),
            masses: &f64s(&v["masses"]),
            intrinsic_losses: &f64s(&v["losses"]),
            skew: &f64s(&v["J"]),
            terminal: &f64s(&v["b"]),
            z0: v["z0"].as_f64().unwrap(),
            family_id: v["family_id"].as_str().unwrap(),
            frequency_band_hz: [
                v["frequency_band_hz"][0].as_f64().unwrap(),
                v["frequency_band_hz"][1].as_f64().unwrap(),
            ],
            full_dimension: v["full_dimension"].as_u64().unwrap() as usize,
            accuracy_scope: v["accuracy_scope"].as_str().unwrap(),
        },
        Limits::default(),
    )
    .unwrap()
}
/// Row-major projector Q Q^T of a row-major n x k block.
fn projector(q: &[f64], n: usize) -> Vec<f64> {
    let k = q.len() / n;
    let mut p = vec![0.; n * n];
    for i in 0..n {
        for j in 0..n {
            p[i * n + j] = (0..k).map(|c| q[i * k + c] * q[j * k + c]).sum();
        }
    }
    p
}

/// Exact-width tabulated coefficient law.
struct TabLaw {
    knots: Vec<f64>,
    table: Vec<(f64, Vec<f64>, Vec<f64>)>,
}
impl CoefficientLaw for TabLaw {
    fn knots(&self) -> &[f64] {
        &self.knots
    }
    fn coefficients_into(&self, w: f64, m: &mut [f64], l: &mut [f64]) -> Result<(), String> {
        let row = self
            .table
            .iter()
            .find(|r| r.0 == w)
            .ok_or(format!("width {w} not tabulated"))?;
        m.copy_from_slice(&row.1);
        l.copy_from_slice(&row.2);
        Ok(())
    }
}
fn dense_law(knots: &Value, rows: &Value) -> TabLaw {
    TabLaw {
        knots: f64s(knots),
        table: rows
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r["width"].as_f64().unwrap(),
                    f64s(&r["mass"]),
                    f64s(&r["loss"]),
                )
            })
            .collect(),
    }
}

// ------------------------------------------------------------------ shifted
#[test]
fn shifted_kernel_is_bitwise_python_and_native_cpp() {
    let v = fixture("shifted.json");
    let n = v["n"].as_u64().unwrap() as usize;
    let t = c64s(&v["T"]);
    let drive = c64s(&v["drive"]);
    let observe = c64s(&v["observe"]);
    let f = f64s(&v["frequencies_hz"]);
    let norm_t = v["norm_t"].as_f64().unwrap();
    let mut voltage = vec![Complex64::default(); f.len()];
    let mut workspace = vec![Complex64::default(); n];
    let mut states = vec![Complex64::default(); n * f.len()];
    let status = shifted::solve(
        &t,
        &drive,
        &observe,
        &f,
        norm_t,
        &mut voltage,
        &mut workspace,
        Some(&mut states),
    )
    .unwrap();
    assert_eq!(status, (shifted::OK, -1));
    // Bitwise: same operation order, Smith division and no contraction.
    assert_eq!(voltage, c64s(&v["voltage"]));
    assert_eq!(states, c64s(&v["states"]));
    if v.get("native_dll").is_some() {
        assert_eq!(voltage, c64s(&v["native_dll"]["voltage"]));
        assert_eq!(states, c64s(&v["native_dll"]["states"]));
    }
    let singular = c64s(&v["singular_T"]);
    let got = shifted::solve(
        &singular,
        &drive,
        &observe,
        &f,
        norm_t,
        &mut voltage,
        &mut workspace,
        None,
    )
    .unwrap();
    assert_eq!([got.0 as i64, got.1], [1, 2]);
    assert_eq!(f64s(&v["singular"]), vec![1., 2.]);
    let bad = f64s(&v["invalid_frequencies_hz"]);
    let got = shifted::solve(
        &t,
        &drive,
        &observe,
        &bad,
        norm_t,
        &mut voltage,
        &mut workspace,
        None,
    )
    .unwrap();
    assert_eq!([got.0 as i64, got.1], [4, 3]);
    assert!(
        shifted::solve(
            &t,
            &drive,
            &observe,
            &f,
            -1.,
            &mut voltage,
            &mut workspace,
            None
        )
        .is_err()
    );
    let e = &v["endpoint"];
    let lam = c64s(&e["lam"]);
    let beta = c64s(&e["beta"]);
    let source = f64s(&e["source"]);
    let total = e["total"].as_u64().unwrap() as usize;
    let mut endpoint = vec![Complex64::new(9., 9.); lam.len()];
    assert_eq!(
        shifted::modal_endpoint(&lam, &beta, &source, total, &mut endpoint, true),
        shifted::OK
    );
    // Python reference uses the same polar power formula and C library calls.
    let expected = c64s(&e["expected"]);
    let d = crel(&endpoint, &expected);
    println!("modal endpoint vs python polar reference: {d:e}");
    assert!(d <= 1e-15, "{d:e}");
    if v.get("native_dll").is_some() {
        // MSVC std::pow(complex,double) differs by ulps in the suffix power.
        let d = crel(&endpoint, &c64s(&v["native_dll"]["endpoint"]));
        println!("modal endpoint vs native DLL: {d:e}");
        assert!(d <= 1e-14, "{d:e}");
    }
    // Chunked endpoint (the session's 1024-sample loop) equals one pass.
    let mut chunked = vec![Complex64::default(); lam.len()];
    assert_eq!(
        shifted::modal_endpoint(&lam, &beta, &source[..20], 20, &mut chunked, true),
        0
    );
    assert_eq!(
        shifted::modal_endpoint(&lam, &beta, &source[20..], total - 20, &mut chunked, false),
        0
    );
    assert!(crel(&chunked, &endpoint) <= 1e-15);
}

// ---------------------------------------------------------------- reference
#[test]
fn dense_midpoint_breakeven_and_tsqr_match_python() {
    let v = fixture("reference.json");
    let m = model(&v["model"]);
    let width = v["width"].as_f64().unwrap();
    let f = f64s(&v["frequencies_hz"]);
    let states = reference::dense_reduced_states(&m, width, &f).unwrap();
    let d = crel(&states, &c64s(&v["dense_states"]));
    println!("dense_reduced_states rel {d:e}");
    assert!(d <= 1e-13, "{d:e}");
    let mp = &v["midpoint"];
    let out = reference::midpoint(
        &m,
        width,
        mp["dt"].as_f64().unwrap(),
        &f64s(&mp["source"]),
        Some(&f64s(&mp["initial"])),
        || false,
    )
    .unwrap();
    let (ds, de, dv) = (
        rel(&out.states, &f64s(&mp["states"])),
        rel(&out.energy, &f64s(&mp["energy"])),
        rel(&out.voltage, &f64s(&mp["voltage"])),
    );
    println!("midpoint rel states {ds:e} energy {de:e} voltage {dv:e}");
    assert!(ds <= 1e-13 && de <= 1e-13 && dv <= 1e-13);
    assert_eq!((out.factorization_count, out.solve_count), (1, 48));
    for case in v["break_even"].as_array().unwrap() {
        let x = f64s(&case["inputs"]);
        let got = reference::campaign_break_even(x[0], x[1], x[2]).unwrap();
        assert_eq!(json!(got), case["expected"]);
    }
    for x in v["break_even_invalid"].as_array().unwrap() {
        let x = f64s(x);
        assert!(reference::campaign_break_even(x[0], x[1], x[2]).is_err());
    }
    let t = &v["tsqr"];
    let blocks: Vec<(usize, Vec<f64>)> = t["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| (b["rows"].as_u64().unwrap() as usize, f64s(&b["values"])))
        .collect();
    let (rows, factor) =
        reference::tsqr_factor(blocks.iter().map(|(r, v)| (*r, &v[..])), 5, || false).unwrap();
    assert_eq!(rows, t["factor_rows"].as_u64().unwrap() as usize);
    // Householder R (same sign convention as LAPACK geqrf); backward stable.
    let d = rel(&factor, &f64s(&t["factor"]));
    println!("tsqr rel {d:e}");
    assert!(d <= 1e-13, "{d:e}");
}

// ------------------------------------------------------------ curl complete
fn curl_parts(v: &Value) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
    (
        usizes(&v["curl"]["offsets"]),
        usizes(&v["curl"]["columns"]),
        f64s(&v["curl"]["values"]),
        f64s(&v["terminal"]),
    )
}

#[test]
fn curl_complete_projection_matches_python() {
    let v = fixture("curl_complete.json");
    let (offsets, columns, values, terminal) = curl_parts(&v);
    let (ne, nh) = (
        v["ne"].as_u64().unwrap() as usize,
        v["nh"].as_u64().unwrap() as usize,
    );
    let op = NativeOperator {
        ne,
        nh,
        curl_offsets: &offsets,
        curl_columns: &columns,
        curl_values: &values,
        terminal: &terminal,
        z0: 50.,
    };
    let law = dense_law(&v["knots"], &v["coefficients"]);
    let ve = f64s(&v["electric_basis"]);
    let re = v["electric_rank"].as_u64().unwrap() as usize;
    let family = v["family_id"].as_str().unwrap();
    let options = |chunk: usize| {
        let mut o = CurlOptions::new(50., [4e9, 8e9]);
        o.row_chunk = chunk;
        o
    };
    let mut o = options(6);
    o.metadata = Some(&v["metadata_in"]);
    let got = curl_complete::project_curl_complete_family(&op, &law, family, &ve, re, o, || false)
        .unwrap();
    let python = &v["model"];
    let rank = got.model.rank();
    assert_eq!(
        got.magnetic_rank,
        v["magnetic_rank"].as_u64().unwrap() as usize
    );
    assert_eq!(rank, f64s(&python["b"]).len());
    // R factor: Householder sign convention equals LAPACK; tolerance from the
    // backward error of streamed QR (|dR| <= c n eps |A|).
    let j = f64s(&python["J"]);
    let r_py: Vec<f64> = (0..got.magnetic_rank)
        .flat_map(|i| (0..re).map(move |k| (i, k)))
        .map(|(i, k)| -j[(re + i) * rank + k])
        .collect();
    let dr = rel(&got.rfactor, &r_py);
    let dj = rel(got.model.skew(), &j);
    let db = rel(got.model.terminal(), &f64s(&python["b"]));
    let masses_py = f64s(&python["masses"]);
    let losses_py = f64s(&python["losses"]);
    let square = rank * rank;
    let mut dm = 0f64;
    let mut dl = 0f64;
    for k in 0..2 {
        dm = dm.max(rel(
            got.model.endpoint_mass(k).unwrap(),
            &masses_py[k * square..(k + 1) * square],
        ));
        dl = dl.max(rel(
            got.model.endpoint_intrinsic_loss(k).unwrap(),
            &losses_py[k * square..(k + 1) * square],
        ));
    }
    println!("curl-complete rel R {dr:e} J {dj:e} b {db:e} M {dm:e} R_loss {dl:e}");
    assert!(dr <= 1e-13 && dj <= 1e-13 && db <= 1e-13 && dm <= 1e-14 && dl <= 1e-14);
    // Metadata: exact except the invalidated roster, whose order is the JSON
    // map order (sorted in this crate, insertion order in Python).
    let mut got_meta = got.metadata.clone();
    let mut py_meta = v["metadata"].clone();
    let sorted = |m: &mut Value| {
        let mut list: Vec<String> = m["invalidated_prior_evidence"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().into())
            .collect();
        list.sort();
        m["invalidated_prior_evidence"] = json!(list);
    };
    sorted(&mut got_meta);
    sorted(&mut py_meta);
    assert_eq!(got_meta, py_meta);
    let audit = &v["audit"];
    for key in [
        "electric_rank",
        "magnetic_auxiliary_rank",
        "prior_model_compared",
        "response_accuracy",
    ] {
        assert_eq!(got.audit[key], audit[key], "{key}");
    }
    let fro = got.audit["projected_native_stiffness_fro"]
        .as_f64()
        .unwrap();
    let fro_py = audit["projected_native_stiffness_fro"].as_f64().unwrap();
    assert!((fro - fro_py).abs() <= 1e-13 * fro_py);
    // The response is invariant to the auxiliary magnetic coordinates.
    let states = reference::dense_reduced_states(
        &got.model,
        v["dense_width"].as_f64().unwrap(),
        &f64s(&v["dense_frequencies_hz"]),
    )
    .unwrap();
    let ds = crel(&states[..re * 3], &c64s(&v["dense_states"])[..re * 3]);
    println!("curl-complete electric dense states rel {ds:e}");
    assert!(ds <= 1e-11, "{ds:e}");
    // Prior two-sided projection: positive stiffness gap audit.
    let prior = model(&v["prior"]["model"]);
    let mut o = options(6);
    o.prior = Some(PriorModel {
        model: &prior,
        electric_rank: Some(re),
    });
    let got = curl_complete::project_curl_complete_family(&op, &law, family, &ve, re, o, || false)
        .unwrap();
    let pa = &v["prior_audit"];
    assert_eq!(got.audit["prior_model_compared"], true);
    assert_eq!(got.audit["prior_basis_binding"], pa["prior_basis_binding"]);
    for key in [
        "relative_stiffness_gap",
        "minimum_gap_eigenvalue_normalized",
        "maximum_gap_eigenvalue_normalized",
    ] {
        let (a, b) = (got.audit[key].as_f64().unwrap(), pa[key].as_f64().unwrap());
        assert!((a - b).abs() <= 1e-12, "{key} {a:e} {b:e}");
    }
    let scale = got.audit["stiffness_gap_fro"].as_f64().unwrap()
        / got.audit["relative_stiffness_gap"].as_f64().unwrap();
    for key in [
        "gap_eigenvalues",
        "old_stiffness_eigenvalues",
        "new_stiffness_eigenvalues",
    ] {
        let (a, b) = (f64s(&got.audit[key]), f64s(&pa[key]));
        let d = a
            .iter()
            .zip(&b)
            .fold(0f64, |m, (x, y)| m.max((x - y).abs()))
            / scale;
        println!("prior audit {key} max |d|/||K|| {d:e}");
        assert!(d <= 1e-12, "{key} {d:e}");
    }
    assert!(pa["relative_stiffness_gap"].as_f64().unwrap() > 0.1);
    // Rejections, with the original messages.
    let errors = &v["errors"];
    type Edit<'a> = dyn Fn(f64, &mut Vec<f64>, &mut Vec<f64>) + 'a;
    let bad = |edit: &Edit<'_>| {
        let mut l = dense_law(&v["knots"], &v["coefficients"]);
        for row in &mut l.table {
            edit(row.0, &mut row.1, &mut row.2);
        }
        l
    };
    let lossy = bad(&|_, _, loss| *loss.last_mut().unwrap() = 0.1);
    assert_message(
        curl_complete::project_curl_complete_family(
            &op,
            &lossy,
            family,
            &ve,
            re,
            options(6),
            || false,
        ),
        &errors["magnetic_loss"],
    );
    let varying = bad(&|w, mass, _| *mass.last_mut().unwrap() += w);
    assert_message(
        curl_complete::project_curl_complete_family(
            &op,
            &varying,
            family,
            &ve,
            re,
            options(6),
            || false,
        ),
        &errors["variable_magnetic_mass"],
    );
    let mut o = options(6);
    o.max_total_rank = 9;
    assert_message(
        curl_complete::project_curl_complete_family(&op, &law, family, &ve, re, o, || false),
        &errors["rank_budget"],
    );
    assert_message(
        curl_complete::project_curl_complete_family(
            &op,
            &law,
            family,
            &ve,
            re,
            CurlOptions::new(75., [4e9, 8e9]),
            || false,
        ),
        &errors["impedance"],
    );
    assert_message(
        curl_complete::project_curl_complete_family(&op, &law, family, &ve, re, options(4), || {
            false
        }),
        &errors["row_chunk"],
    );
    assert!(
        curl_complete::project_curl_complete_family(&op, &law, family, &ve, re, options(6), || {
            true
        })
        .is_err()
    );
    // NativeDescriptor.collocate_native core: bitwise (CSR order, same ops).
    let c = &v["collocation"];
    let mut z = f64s(&c["z"]);
    family_law::collocate_fixed(
        &op,
        &mut z,
        &f64s(&c["magnetic_mass"]),
        c["dt"].as_f64().unwrap(),
    )
    .unwrap();
    assert_eq!(z, f64s(&c["expected"]));
}

// --------------------------------------------------------------- enrichment
#[test]
fn material_action_enrichment_matches_python_span_and_record() {
    let v = fixture("enrichment.json");
    let (ne, nh) = (12, 9);
    let law = dense_law(&v["knots"], &v["coefficients"]);
    assert_eq!(
        enrichment::declared_action_widths(&law.knots).unwrap(),
        f64s(&v["action_widths"])
    );
    let e = f64s(&v["electric"]);
    let h = f64s(&v["magnetic"]);
    for case in v["cases"].as_array().unwrap() {
        let options = EnrichmentOptions {
            total_rank: case["total_rank"].as_u64().unwrap() as usize,
            dynamic_rank: case["dynamic_rank"].as_u64().unwrap() as usize,
            block_size: case["block_size"].as_u64().unwrap() as usize,
            pod: PodLimits::default(),
        };
        let got = enrichment::material_action_basis(ne, nh, &law, &e, 4, &h, 4, &options, || false)
            .unwrap();
        assert_eq!(
            got.electric_rank,
            case["electric_rank"].as_u64().unwrap() as usize
        );
        // Basis columns are unique only up to rotation/sign within the POD;
        // the spanned subspace (projector) is the invariant compared here.
        let d = rel(
            &projector(&got.electric, ne),
            &projector(&f64s(&case["electric"]), ne),
        );
        println!("enrichment projector rel {d:e}");
        assert!(d <= 1e-12, "{d:e}");
        if case.get("magnetic").is_some() {
            assert_eq!(got.magnetic, f64s(&case["magnetic"]));
        }
        assert_eq!(got.record, case["record"]);
    }
    let errors = &v["roster_errors"];
    assert_message(
        enrichment::declared_action_widths(&[10., 11.]),
        &errors["held_out"],
    );
    assert_message(
        enrichment::declared_action_widths(&[10., 9.5]),
        &errors["increasing"],
    );
}

// ----------------------------------------------------------- dynamic repair
fn compare_receipt(got: &Value, python: &Value) {
    for key in [
        "original_electric_rank",
        "protected_old_prefix_rank",
        "requested_replacement_slots",
        "actual_electric_rank",
        "dynamic_snapshot_columns",
        "construction",
        "accuracy",
        "old_tail_is_not_locked",
    ] {
        assert_eq!(got[key], python[key], "{key}");
    }
    for key in [
        "mandatory_direction_span_errors",
        "final_mandatory_direction_span_errors",
    ] {
        let (a, b) = (f64s(&got[key]), f64s(&python[key]));
        assert_eq!(a.len(), b.len());
        assert!(
            a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 1e-13),
            "{key}"
        );
    }
    let (a, b) = (
        got["final_orthogonality_error"].as_f64().unwrap(),
        python["final_orthogonality_error"].as_f64().unwrap(),
    );
    assert!(a <= 1e-13 && b <= 1e-13);
}

#[test]
fn electric_rank_exchange_plan_and_scrub_match_python() {
    let v = fixture("dynamic_repair.json");
    let x = &v["exchange"];
    let (n, columns, blocks) = (32, 120, 12);
    let rows = usizes(&x["frame_rows"]);
    let packed = f64s(&x["frames"]);
    let mut frames = vec![0.; n * columns];
    for (i, &r) in rows.iter().enumerate() {
        frames[r * columns..(r + 1) * columns]
            .copy_from_slice(&packed[i * columns..(i + 1) * columns]);
    }
    let limits = PodLimits {
        maximum_block_columns: 16,
        ..PodLimits::default()
    };
    let mut repair = ElectricRankExchange::new(
        &f64s(&x["old"]),
        n,
        8,
        4,
        &f64s(&x["mandatory"]),
        2,
        limits,
        || false,
    )
    .unwrap();
    let width = columns / blocks;
    for b in 0..blocks {
        let block: Vec<f64> = (0..n)
            .flat_map(|r| {
                frames[r * columns + b * width..r * columns + (b + 1) * width]
                    .iter()
                    .copied()
            })
            .collect();
        repair.add(&block, width, || false).unwrap();
    }
    let (q, k, receipt) = repair.finish(|| false).unwrap();
    assert_eq!(k, 8);
    let d = rel(&projector(&q, n), &projector(&f64s(&x["candidate"]), n));
    println!("rank-exchange projector rel {d:e}");
    assert!(d <= 1e-12, "{d:e}");
    compare_receipt(&receipt, &x["receipt"]);
    let y = &v["dependent"];
    let mut dependent = ElectricRankExchange::new(
        &f64s(&y["old"]),
        12,
        6,
        2,
        &f64s(&y["mandatory"]),
        3,
        PodLimits::default(),
        || false,
    )
    .unwrap();
    dependent.add(&f64s(&y["block"]), 2, || false).unwrap();
    let (q, _, receipt) = dependent.finish(|| false).unwrap();
    assert!(rel(&projector(&q, 12), &projector(&f64s(&y["candidate"]), 12)) <= 1e-12);
    compare_receipt(&receipt, &y["receipt"]);
    let small: Vec<f64> = (0..12)
        .flat_map(|r| (0..6).map(move |c| f64::from(r == c)))
        .collect();
    let first_two: Vec<f64> = (0..12)
        .flat_map(|r| (0..2).map(move |c| f64::from(r == c)))
        .collect();
    for (slots, python) in v["slot_errors"].as_object().unwrap() {
        let slots: usize = slots.parse().unwrap();
        assert_message(
            ElectricRankExchange::new(
                &small,
                12,
                6,
                slots,
                &first_two,
                2,
                PodLimits::default(),
                || false,
            ),
            python,
        );
    }
    let zero_five: Vec<f64> = (0..12)
        .flat_map(|r| [f64::from(r == 0), f64::from(r == 5)])
        .collect();
    assert_message(
        ElectricRankExchange::new(
            &small,
            12,
            6,
            2,
            &zero_five,
            2,
            PodLimits::default(),
            || false,
        ),
        &v["mandatory_error"],
    );
    let empty = ElectricRankExchange::new(
        &small,
        12,
        6,
        2,
        &first_two,
        2,
        PodLimits::default(),
        || false,
    )
    .unwrap();
    assert_message(empty.finish(|| false), &v["no_data_error"]);
    for case in v["plans"].as_array().unwrap() {
        assert_message(DynamicPlan::from_json(&case["plan"]), &case["error"]);
    }
    let valid = DynamicPlan::from_json(&v["valid_plan"]["input"]).unwrap();
    assert_eq!(valid.to_json(), v["valid_plan"]["asdict"]);
    for c in v["continue_width"].as_array().unwrap() {
        let c = c.as_array().unwrap();
        assert_eq!(
            dynamic_repair::continue_width(c[0].as_f64().unwrap(), c[1].as_f64().unwrap(), &valid),
            c[2].as_bool().unwrap()
        );
    }
    for case in v["scrub"].as_array().unwrap() {
        assert_eq!(
            dynamic_repair::scrub_candidate_metadata(&case["input"]).unwrap(),
            case["expected"]
        );
    }
    for case in v["graph_counts"].as_array().unwrap() {
        assert_eq!(
            dynamic_repair::graph_counts(
                case["stride"].as_u64().unwrap() as usize,
                case["count"].as_u64().unwrap() as usize
            ),
            usizes(&case["expected"])
        );
    }
}

// -------------------------------------------------------------- constraints
#[test]
fn native_divergence_identities_and_field_audit_match_python() {
    let v = fixture("constraints.json");
    let mesh = &v["mesh"];
    let mut layout = Layout { v: [0; 31] };
    for (i, x) in mesh["layout"].as_array().unwrap().iter().enumerate() {
        layout.v[i] = x.as_i64().unwrap() as i32;
    }
    let axes: Vec<Vec<f64>> = mesh["axes"].as_array().unwrap().iter().map(f64s).collect();
    let mut pec = vec![0u8; mesh["ne"].as_u64().unwrap() as usize];
    for e in usizes(&mesh["pec"]) {
        pec[e] = 1;
    }
    let topology = MeshTopology {
        layout: &layout,
        axes: [&axes[0], &axes[1], &axes[2]],
        pec: &pec,
    };
    let electric = usizes(&v["electric_indices"]);
    let magnetic = usizes(&v["magnetic_indices"]);
    let ref_mass = f64s(&v["reference_electric_mass"]);
    let ref_sh = f64s(&v["reference_magnetic_sh"]);
    let div =
        constraints::native_divergence(topology, &electric, &magnetic, &ref_mass, &ref_sh).unwrap();
    let d = &v["divergence"];
    for (got, py) in [
        (&div.electric, &d["electric"]),
        (&div.magnetic, &d["magnetic"]),
    ] {
        assert_eq!(
            [got.rows, got.columns],
            [
                py["shape"][0].as_u64().unwrap() as usize,
                py["shape"][1].as_u64().unwrap() as usize
            ]
        );
        assert_eq!(got.offsets, usizes(&py["offsets"]));
        assert_eq!(got.indices, usizes(&py["columns"]));
        // Bitwise: sqrt/division/product order equal the original.
        assert_eq!(got.values, f64s(&py["values"]));
    }
    assert_eq!(
        div.electric_control_groups,
        usizes(&d["electric_control_groups"])
    );
    assert_eq!(
        div.electric_group_node_counts,
        usizes(&d["electric_group_node_counts"])
    );
    assert_eq!(
        div.magnetic_cell_indices,
        usizes(&d["magnetic_cell_indices"])
    );
    assert_eq!(div.metadata, d["metadata"]);
    let (offsets, columns, values, terminal) = curl_parts(&v);
    let op = NativeOperator {
        ne: electric.len(),
        nh: magnetic.len(),
        curl_offsets: &offsets,
        curl_columns: &columns,
        curl_values: &values,
        terminal: &terminal,
        z0: 50.,
    };
    let p = &v["probes"];
    let (pe, ph, pphi) = (f64s(&p["e"]), f64s(&p["h"]), f64s(&p["phi"]));
    let identities = constraints::operator_identities(&op, &div, &pe, &ph, &pphi).unwrap();
    let py = &v["identities"];
    for key in ["status", "tolerance", "scope"] {
        assert_eq!(identities[key], py[key]);
    }
    for key in [
        "magnetic_divergence_of_curl_relative",
        "electric_divergence_of_curl_relative",
        "native_curl_of_pec_compatible_gradient_relative",
    ] {
        let (a, b) = (identities[key].as_f64().unwrap(), py[key].as_f64().unwrap());
        // Roundoff-level identity values: both far inside the 2e-12 gate.
        assert!(a <= 1e-15 && b <= 1e-15, "{key} {a:e} {b:e}");
    }
    let positive = py["source_positive_terminal_current_per_amp"]
        .as_f64()
        .unwrap();
    for key in [
        "source_global_net_current_per_amp",
        "source_positive_terminal_current_per_amp",
        "source_negative_terminal_current_per_amp",
    ] {
        let (a, b) = (identities[key].as_f64().unwrap(), py[key].as_f64().unwrap());
        assert!((a - b).abs() <= 1e-14 * positive, "{key}");
    }
    // Field audit.
    let m = model(&v["model"]);
    let dimension = electric.len() + magnetic.len();
    let law = TabLaw {
        knots: f64s(&v["knots"]),
        table: v["coefficients"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let mut mass = vec![1.; dimension];
                let mut loss = vec![0.; dimension];
                for (i, x) in usizes(&r["mass_index"])
                    .into_iter()
                    .zip(f64s(&r["mass_value"]))
                {
                    mass[i] = x;
                }
                for (i, x) in usizes(&r["loss_index"])
                    .into_iter()
                    .zip(f64s(&r["loss_value"]))
                {
                    loss[i] = x;
                }
                (r["width"].as_f64().unwrap(), mass, loss)
            })
            .collect(),
    };
    let ve = f64s(&v["electric_basis"]);
    let vh = f64s(&v["magnetic_basis"]);
    let inputs = AuditInputs {
        model: &m,
        model_metadata: &v["model_metadata"],
        family_metadata: &v["family_metadata"],
        family_id: v["family_id"].as_str().unwrap(),
        op,
        law: &law,
        mesh: topology,
        electric_indices: &electric,
        magnetic_indices: &magnetic,
        reference_electric_mass: &ref_mass,
        reference_magnetic_sh: &ref_sh,
        electric_basis: &ve,
        magnetic_basis: &vh,
    };
    let widths = f64s(&v["widths"]);
    let f = f64s(&v["frequencies_hz"]);
    let limits = [("magnetic_gauss_relative", 1e-3)];
    let options = AuditOptions {
        widths_mm: &widths,
        frequencies_hz: &f,
        relative_limits: &limits,
        row_chunk: 17,
        probes: Some((&pe, &ph, &pphi)),
        ..AuditOptions::default()
    };
    let audit = constraints::audit_constraints(&inputs, &options, || false)
        .unwrap_or_else(|e| panic!("{}", e.error));
    let record = &audit.record;
    let py = &v["record"];
    for key in [
        "schema",
        "status",
        "family_id",
        "widths_mm",
        "frequencies_hz",
        "relative_limits",
        "physical_convergence",
        "pointwise_output_error_certificate",
        "electrical_charge_reference",
        "ordinary_online_query",
        "full_grid_update_calls",
        "operational_reference_solves",
        "reconstructed_field_vectors",
        "fresh_solve_count",
        "memory_admission_bytes",
        "storage_admission_bytes",
        "divergence",
    ] {
        assert_eq!(record[key], py[key], "{key}");
    }
    assert_eq!(record["operator_identities"]["status"], "pass");
    let exact = [
        "width_mm",
        "frequency_hz",
        "pec_electric_max_abs_v_per_m",
        "pec_check_scope",
        "status",
        "failed_checks",
        "evidence_file",
    ];
    let roundoff = [
        "port_voltage_reconstruction_error",
        "galerkin_residual_relative_to_drive",
    ];
    let mut worst = 0f64;
    let rows = record["rows"].as_array().unwrap();
    let py_rows = py["rows"].as_array().unwrap();
    assert_eq!(rows.len(), py_rows.len());
    for (a, b) in rows.iter().zip(py_rows) {
        assert_eq!(
            a.as_object().unwrap().keys().collect::<Vec<_>>(),
            b.as_object().unwrap().keys().collect::<Vec<_>>()
        );
        for (key, value) in b.as_object().unwrap() {
            if exact.contains(&key.as_str()) {
                assert_eq!(&a[key], value, "{key}");
            } else if roundoff.contains(&key.as_str()) {
                let (x, y) = (a[key].as_f64().unwrap(), value.as_f64().unwrap());
                assert!(x <= 1e-12 && y <= 1e-12, "{key} {x:e} {y:e}");
            } else {
                let (x, y) = (a[key].as_f64().unwrap(), value.as_f64().unwrap());
                // Reduced states come from Schur (Rust) vs LU-free Schur with
                // BLAS reductions (Python): ~1e-15 relative; subtractive field
                // defects (charge - continuity charge) amplify that by their
                // cancellation ratio, observed <= ~1e-12.
                let d = (x - y).abs() / y.abs().max(f64::MIN_POSITIVE);
                worst = worst.max(d);
                assert!(d <= 1e-10, "{key} {x:e} {y:e}");
            }
        }
    }
    println!("field audit worst relative row difference {worst:e}");
    for item in &audit.evidence {
        let Some(py) = v["evidence"].get(&item.evidence_file) else {
            continue;
        };
        let pairs = [
            (&item.displacement_charge_c, &py["charge"]),
            (&item.continuity_charge_c, &py["continuity"]),
            (&item.magnetic_flux_divergence_wb, &py["flux"]),
            (&item.reduced_state, &py["state"]),
        ];
        for (got, expected) in pairs {
            let d = crel(got, &c64s(expected));
            assert!(d <= 1e-10, "{} {d:e}", item.evidence_file);
        }
    }
    assert_eq!(audit.evidence.len(), 9);
    // Failure receipts keep the original status vocabulary.
    let failure = constraints::audit_constraints(&inputs, &options, || true)
        .err()
        .unwrap();
    assert_eq!(failure.record["status"], "cancelled");
    let bad_limits = [("fake_certificate", 1.)];
    let failure = constraints::audit_constraints(
        &inputs,
        &AuditOptions {
            relative_limits: &bad_limits,
            ..AuditOptions {
                widths_mm: &widths,
                frequencies_hz: &f,
                probes: Some((&pe, &ph, &pphi)),
                ..AuditOptions::default()
            }
        },
        || false,
    )
    .err()
    .unwrap();
    assert_eq!(failure.record["status"], "failed");
    assert!(
        failure
            .error
            .contains("Unknown or invalid frozen field-indicator limit")
    );
}

// ------------------------------------------------------------ window bundle
/// Numerical JSON equality with a relative tolerance on floats.
fn close(a: &Value, b: &Value, tolerance: f64, path: &str) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let (mut kx, mut ky): (Vec<_>, Vec<_>) = (x.keys().collect(), y.keys().collect());
            kx.sort();
            ky.sort();
            assert_eq!(kx, ky, "{path}");
            for (k, v) in x {
                close(v, &y[k], tolerance, &format!("{path}.{k}"));
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            assert_eq!(x.len(), y.len(), "{path}");
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                close(p, q, tolerance, &format!("{path}[{i}]"));
            }
        }
        (Value::Number(_), Value::Number(_)) => {
            let (p, q) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!((p - q).abs() <= tolerance * q.abs(), "{path}: {p} vs {q}");
        }
        _ => assert_eq!(a, b, "{path}"),
    }
}

#[test]
fn finite_window_bundle_builder_matches_python() {
    let v = fixture("window_bundle.json");
    let path = format!(
        "{}/tests/fixtures/whole_device_gap/{}",
        env!("CARGO_MANIFEST_DIR"),
        v["model_file"].as_str().unwrap()
    );
    let model = OriginalFamily::load(
        std::path::Path::new(&path),
        v["family_id"].as_str().unwrap(),
        OriginalLimits::default(),
    )
    .unwrap();
    let source = f64s(&v["source"]);
    let rows = v["rows"].as_array().unwrap().clone();
    let bundle = window_bundle::build_bundle(&model, &v["case"], &source, &rows, None).unwrap();
    close(&bundle, &v["bundle"], 1e-15, "bundle");
    // Saved FP64 source samples are preserved exactly.
    assert_eq!(bundle["source_samples"], v["bundle"]["source_samples"]);
    let admitted = window_bundle::admit_width(&bundle, 10.).unwrap();
    close(&admitted, &v["admit"]["10.0"], 1e-15, "admit");
    assert_message(
        window_bundle::admit_width(&bundle, 10.2),
        &v["admit"]["10.2"],
    );
    assert_message(
        window_bundle::admit_width(&bundle, 10.1),
        &v["admit"]["10.1"],
    );
    let case = window_bundle::case_at(&bundle, v["case_at"]["width"].as_f64().unwrap()).unwrap();
    assert_eq!(case, v["case_at"]["expected"]);
    for label in v["labels"].as_array().unwrap() {
        assert_eq!(
            window_bundle::prepared_width_id(label[0].as_f64().unwrap()),
            label[1].as_str().unwrap()
        );
    }
    assert_eq!(format_g(1e-5, 12), "1e-05");
    assert!(window_bundle::py_eq(
        &window_bundle::physical_contract(&v["case"]).unwrap(),
        &v["physical"]
    ));
    let s = &v["source_check"];
    let regenerated = window_bundle::source_from_case(
        &v["case"],
        s["dt"].as_f64().unwrap(),
        s["count"].as_u64().unwrap() as usize,
        s["offset"].as_f64().unwrap(),
    )
    .unwrap();
    let worst = regenerated
        .iter()
        .zip(&source)
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    println!("source_from_case vs numpy max |d| {worst:e}");
    assert!(worst <= 4. * f64::EPSILON);
    for (name, case) in v["rejected"].as_object().unwrap() {
        let result = window_bundle::build_bundle(
            &model,
            &case["case"],
            &f64s(&case["source"]),
            case["rows"].as_array().unwrap(),
            None,
        );
        assert!(result.is_err(), "{name} admitted");
        assert_message(result, &case["error"]);
    }
}

#[test]
fn original_archive_writer_reproduces_python_manifest_and_reloads() {
    let v = fixture("window_bundle.json");
    let w = &v["writer"];
    for pair in w["floats"].as_array().unwrap() {
        assert_eq!(
            original_writer::python_float_repr(pair[0].as_f64().unwrap()).unwrap(),
            pair[1].as_str().unwrap()
        );
    }
    let mut text = String::new();
    original_writer::python_json(&w["nested"], &mut text).unwrap();
    assert_eq!(text, w["nested_text"].as_str().unwrap());
    let source = format!(
        "{}/tests/fixtures/whole_device_gap/{}",
        env!("CARGO_MANIFEST_DIR"),
        v["model_file"].as_str().unwrap()
    );
    let family = v["family_id"].as_str().unwrap();
    let python = OriginalFamily::load(
        std::path::Path::new(&source),
        family,
        OriginalLimits::default(),
    )
    .unwrap();
    let parameter = w["parameter_name"].as_str().unwrap();
    // The exact Python json.dumps(sort_keys=True) manifest text, identity included.
    let archive =
        original_writer::archive(python.coefficients(), parameter, &w["metadata"]).unwrap();
    assert_eq!(archive.manifest, w["manifest"].as_str().unwrap());
    let directory =
        std::env::temp_dir().join(format!("metaclaw-gap-writer-{}", std::process::id()));
    let path = directory.join("family.npz");
    let saved = original_writer::save(&path, python.coefficients(), parameter, &w["metadata"]);
    let reloaded = OriginalFamily::load(&path, family, OriginalLimits::default());
    let wrong_suffix = original_writer::save(
        &directory.join("family.zip"),
        python.coefficients(),
        parameter,
        &w["metadata"],
    );
    let _ = std::fs::remove_dir_all(&directory);
    assert_eq!(saved.unwrap(), archive.manifest);
    let reloaded = reloaded.unwrap();
    let (a, b) = (reloaded.coefficients(), python.coefficients());
    assert_eq!(a.knots(), b.knots());
    assert_eq!(a.skew(), b.skew());
    assert_eq!(a.terminal(), b.terminal());
    for k in 0..a.knots().len() {
        assert_eq!(a.endpoint_mass(k), b.endpoint_mass(k));
        assert_eq!(a.endpoint_intrinsic_loss(k), b.endpoint_intrinsic_loss(k));
    }
    assert_eq!(reloaded.metadata(), python.metadata());
    assert!(wrong_suffix.unwrap_err().contains(".npz suffix"));
}
