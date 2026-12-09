//! Synthetic native-dialect tests plus original production consumer fixtures.
use metaclaw_hfss::native::{grid_fields as g, scene};
use serde_json::{Value, json};
use std::{
    fs,
    io::Cursor,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "hfss-grid-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
fn request(t: &Temp, file: &str) -> g::Request {
    let source: Value = serde_json::from_slice(
        &fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(file),
        )
        .unwrap(),
    )
    .unwrap();
    let output_index = source["studies"][0]["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .position(|v| v["kind"] == "near_field")
        .unwrap();
    g::Request {
        scene: scene::Preparation {
            schema: scene::SCHEMA.into(),
            run_root: t.0.join("native"),
            project_name: "SavedProject".into(),
            design_name: "Design1".into(),
            simir: source,
        },
        output_index,
        original_solve_id: "original-solve1".into(),
        output_scope: "complex_eh_grid_only".into(),
        expression_namespace: "fixture01".into(),
    }
}
fn small_plan(t: &Temp) -> g::Plan {
    let mut r = request(t, "microstrip_scene.json");
    let index = r.output_index;
    r.scene.simir["studies"][0]["outputs"][index]["properties"]["canonical_grid"] =
        json!({"origin":[-1.,0.,1.],"spacing":[0.25,0.5,0.75],"counts":[2,3,4],"unit":"mm"});
    r.plan().unwrap()
}
fn budget() -> g::Budget {
    g::Budget {
        max_points: 1_000_000,
        max_working_bytes: 128 * 1024 * 1024,
        max_file_bytes: 16 * 1024 * 1024,
    }
}
fn texts(p: &g::Plan) -> [String; 12] {
    std::array::from_fn(|channel| {
        let tri = |v: [f64; 3]| v.map(|n| format!("{:.17e}meter", n / 1000.)).join(" ");
        let mut text = format!(
            "Grid Output Min: [{}] Max: [{}] Grid Size: [{}]\nX, Y, Z, Scalar data \"{}\"\n",
            tri(p.grid.origin),
            tri(p.grid.stop()),
            tri(p.grid.spacing),
            p.quantity_names[channel]
        );
        for index in 0..p.grid.validate().unwrap() {
            let point = p.grid.point_m(index).unwrap();
            text.push_str(&format!(
                "{:.17e} {:.17e} {:.17e} {:.17e}\n",
                point[0],
                point[1],
                point[2],
                channel as f64 * 100. + index as f64
            ));
        }
        text
    })
}
fn parse(p: &g::Plan, t: [String; 12]) -> Result<Vec<[f64; 12]>, String> {
    g::parse_readers(&mut t.map(Cursor::new), p, &budget())
}

#[test]
fn original_eight_procedural_grid_and_export_argument_contracts() {
    let t = Temp::new();
    let oracle: Value =
        serde_json::from_str(include_str!("fixtures/grid_fields_original.json")).unwrap();
    for row in oracle["cases"].as_array().unwrap() {
        let r = request(&t, row["fixture"].as_str().unwrap());
        let p = r.plan().unwrap();
        let spec = &row["spec"];
        assert_eq!(json!(p.grid.origin), spec["grid_start"]);
        assert_eq!(json!(p.grid.stop()), spec["grid_stop"]);
        assert_eq!(json!(p.grid.spacing), spec["grid_step"]);
        assert_eq!(json!(p.grid.counts), spec["grid_samples"]);
        assert_eq!(json!(p.frequency_hz), row["frequency_hz"]);
        assert_eq!(json!(p.solution), row["solution"]);
        assert_eq!(json!(p.output_prefix), row["output_prefix"]);
        let args = g::export_arguments(&p, &t.0, 0).unwrap();
        let original = &row["arguments"];
        // Vendor length/frequency numeric expressions are equivalent despite
        // Rust's full-precision scientific spelling rather than Python str().
        for index in [1, 2, 3, 8] {
            for axis in 0..3 {
                let a = args[index][axis]
                    .as_str()
                    .unwrap()
                    .strip_suffix("mm")
                    .unwrap()
                    .parse::<f64>()
                    .unwrap();
                let b = original[index][axis]
                    .as_str()
                    .unwrap()
                    .strip_suffix("mm")
                    .unwrap()
                    .parse::<f64>()
                    .unwrap();
                assert_eq!(a, b);
            }
        }
        for index in [4, 6, 7, 9] {
            assert_eq!(args[index], original[index]);
        }
        assert_eq!(args[5], original[5]);
    }
}
#[test]
fn original_parser_accepted_dialect_matches_all_values_and_strides() {
    let t = Temp::new();
    let p = small_plan(&t);
    let actual = parse(&p, texts(&p)).unwrap();
    assert_eq!(actual.len(), 24);
    for (point, row) in actual.iter().enumerate() {
        for (channel, value) in row.iter().enumerate() {
            assert_eq!(*value, channel as f64 * 100. + point as f64);
        }
    }
    let original: Value =
        serde_json::from_str(include_str!("fixtures/grid_fields_original.json")).unwrap();
    assert_eq!(json!(actual), original["synthetic_parser"]["values"]);
    assert_eq!(
        original["synthetic_parser"]["measured_strides_xyz"],
        json!([12, 4, 1])
    );
    let calls = original["synthetic_original_export"]["calls"]
        .as_array()
        .unwrap();
    assert_eq!(calls.len(), 12);
    for (i, expected) in calls.iter().enumerate() {
        let args = g::export_arguments(&p, &t.0, i).unwrap();
        for field in [1, 2, 3, 8] {
            for axis in 0..3 {
                let decode = |v: &Value| {
                    v.as_str()
                        .unwrap()
                        .strip_suffix("mm")
                        .unwrap()
                        .parse::<f64>()
                        .unwrap()
                };
                assert_eq!(decode(&args[field][axis]), decode(&expected[field][axis]));
            }
        }
        for field in [4, 5, 6, 7, 9] {
            assert_eq!(args[field], expected[field]);
        }
        assert!(
            expected[0]
                .as_str()
                .unwrap()
                .ends_with(&format!("_{}.fld", g::CHANNELS[i]))
        );
    }
}
#[test]
fn malformed_grid_files_and_cross_channel_drift_fail_closed() {
    let t = Temp::new();
    let p = small_plan(&t);
    let base = texts(&p);
    let mut bad = base.clone();
    bad[0] = bad[0].replace("meter", "mm");
    assert!(parse(&p, bad).is_err());
    let mut bad = base.clone();
    bad[0] = bad[0].replace("Scalar data", "Vector data");
    assert!(parse(&p, bad).is_err());
    let mut bad = base.clone();
    bad[0] = bad[0].replace("_Ex_real", "_Ex_imag");
    assert!(parse(&p, bad).is_err());
    let mut bad = base.clone();
    bad[0].push_str("0 0 0 1\n");
    assert!(parse(&p, bad).is_err());
    let mut bad = base.clone();
    bad[0] = bad[0].lines().take(25).collect::<Vec<_>>().join("\n");
    assert!(parse(&p, bad).is_err());
    let mut bad = base.clone();
    let mut lines: Vec<String> = bad[0].lines().map(str::to_owned).collect();
    lines.swap(2, 3);
    bad[0] = lines.join("\n");
    assert!(parse(&p, bad).is_err());
    let mut bad = base.clone();
    bad[0] = bad[0].replace("0.00000000000000000e0", "NaN");
    assert!(parse(&p, bad).is_err());
    let mut bad = base.clone();
    let mut lines: Vec<String> = bad[1].lines().map(str::to_owned).collect();
    let mut tokens: Vec<String> = lines[2].split_whitespace().map(str::to_owned).collect();
    tokens[0] = "-0.001".into();
    lines[2] = tokens.join(" ");
    bad[1] = lines.join("\n");
    assert!(parse(&p, bad).unwrap_err().contains("coordinate tokens"));
    let mut bad = base.clone();
    bad[0] = format!("\u{feff}{}", bad[0]);
    assert!(parse(&p, bad).is_err());
    let mut bad = base;
    bad[0] = format!("{}\n{}", " ".repeat(1025), bad[0]);
    assert!(parse(&p, bad).is_err());
}
#[test]
fn original_contract_scope_and_resource_refusals_precede_allocation() {
    let t = Temp::new();
    let base = request(&t, "microstrip_scene.json");
    for key in [
        "export_in_si_system",
        "export_field_in_reference",
        "export_with_sample_points",
    ] {
        let mut r = base.clone();
        r.scene.simir["studies"][0]["outputs"][r.output_index]["properties"][key] = json!(false);
        assert!(r.plan().is_err());
    }
    let mut r = base.clone();
    r.output_scope = "all_outputs".into();
    assert!(r.plan().is_err());
    let mut r = base.clone();
    r.expression_namespace = "../../escape".into();
    assert!(r.plan().is_err());
    let mut r = base.clone();
    r.scene.simir["studies"][0]["outputs"][r.output_index]["properties"]["mask_nan"] = json!(true);
    assert!(r.plan().is_err());
    let p = base.plan().unwrap();
    let mut b = budget();
    b.max_working_bytes = 1;
    assert!(b.admit(&p.grid).is_err());
    b = budget();
    b.max_points = 8;
    assert!(b.admit(&p.grid).is_err());
    let mut grid = p.grid.clone();
    grid.counts = [usize::MAX, 2, 2];
    assert!(grid.validate().is_err());
    grid.counts = [0, 2, 2];
    assert!(grid.validate().is_err());
    assert!(grid.point_m(0).is_err());
    grid.counts = [201; 3];
    assert_eq!(grid.validate().unwrap(), 8_120_601);
    assert!(grid.point_m(8_120_601).is_err());
}
#[test]
fn bounded_saved_bundle_reopens_exact_logical_channels_without_solve() {
    let t = Temp::new();
    let p = small_plan(&t);
    for (channel, text) in texts(&p).iter().enumerate() {
        fs::write(
            t.0.join(format!("{}_{}.fld", p.output_prefix, g::CHANNELS[channel])),
            text,
        )
        .unwrap();
    }
    let b = g::read_bundle(&t.0, &p, &budget()).unwrap();
    assert_eq!(b.values.len(), 24);
    assert!(!b.fresh_solve);
    assert!(!b.scientific_qualification);
    assert!(b.bytes.iter().all(|v| *v > 0));
    let mut limited = budget();
    limited.max_file_bytes = 16;
    assert!(g::read_bundle(&t.0, &p, &limited).is_err());
    fs::remove_file(&b.files[11]).unwrap();
    assert!(g::read_bundle(&t.0, &p, &budget()).is_err());
}
