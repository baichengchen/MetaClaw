//! End-to-end parity of the native electric rank exchange
//! (`whole_device_dynamic_repair.train_native_electric_exchange`, HARP-033).
//!
//! Fixture: tests/fixtures/whole_device_gap/dynamic_exchange.json and
//! dynamic_exchange/{old_basis,python_basis}.npy, written by
//! `tools/gen_whole_device_gap_fixtures.py --only dynamic_exchange`: two CPU
//! FP64 native Direct trajectories of the retained coarse cavity (widths 9.5
//! and 11 mm, 263 steps each, stride 49, snapshot blocks of four) streamed into
//! a rank-6 exchange with three replacement slots.
//!
//! The Rust run repeats the route with the Rust FP64 Direct executor and is
//! compared with the Python receipt: clocks, strides, sampled steps, snapshot
//! and rank counts exactly; native spectra (S11 and port history) and the POD
//! singular values within 1e-9 of their peaks; the candidate basis by its
//! subspace (projector difference). Measured values are printed with
//! --nocapture. This is an unqualified candidate; nothing here is accuracy.
#[path = "../tools/reconstruction_replay.rs"]
#[allow(dead_code)]
mod helper;

use metaclaw_harp::copper_edit::persist::{NpyArray, read_npz};
use metaclaw_harp::whole_device::dynamic_repair::DynamicPlan;
use metaclaw_harp::whole_device::dynamic_training::{
    ExchangeFamily, ParentModel, PreparationLimits, Probes, basis_key,
    train_native_electric_exchange,
};
use serde_json::{Value, json};
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture() -> Value {
    let text = std::fs::read_to_string(fixtures().join("whole_device_gap/dynamic_exchange.json"))
        .expect("fixture written by gen_whole_device_gap_fixtures.py");
    serde_json::from_str(&text).unwrap()
}

fn npy(name: &str) -> (Vec<f64>, Vec<usize>) {
    let array =
        NpyArray::decode(&std::fs::read(fixtures().join("whole_device_gap").join(name)).unwrap())
            .unwrap();
    (array.as_f64().unwrap().to_vec(), array.shape.clone())
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("dynamic-exchange-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// ||Q_a Q_a^T Q_b - Q_b||_F / sqrt(k) for row-major orthonormal n x k blocks.
fn projector_difference(a: &[f64], b: &[f64], k: usize) -> f64 {
    let mut cross = vec![0.; k * k];
    for (ra, rb) in a.chunks_exact(k).zip(b.chunks_exact(k)) {
        for i in 0..k {
            for j in 0..k {
                cross[i * k + j] += ra[i] * rb[j];
            }
        }
    }
    let mut squared = 0.;
    for (ra, rb) in a.chunks_exact(k).zip(b.chunks_exact(k)) {
        for j in 0..k {
            let projected: f64 = (0..k).map(|i| ra[i] * cross[i * k + j]).sum();
            squared += (projected - rb[j]).powi(2);
        }
    }
    squared.sqrt() / (k as f64).sqrt()
}

fn relative_to_peak(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let peak = expected
        .iter()
        .fold(f64::MIN_POSITIVE, |m, x| m.max(x.abs()));
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0., f64::max)
        / peak
}

struct Inputs {
    request: Value,
    plan: DynamicPlan,
    limits: PreparationLimits,
    parent: ParentModel,
    old: Vec<f64>,
    rank: usize,
    positive_bounds: Vec<[f64; 6]>,
}

fn inputs(f: &Value) -> Inputs {
    let (old, shape) = npy("dynamic_exchange/old_basis.npy");
    let plan = &f["plan"];
    let widths = floats(&plan["training_widths_mm"]);
    let band = floats(&plan["frequency_band_hz"]);
    Inputs {
        request: f["request"].clone(),
        plan: DynamicPlan::new(
            widths,
            plan["duration_ns"].as_f64().unwrap(),
            plan["correction_slots"].as_u64().unwrap() as usize,
            [band[0], band[1]],
        )
        .unwrap(),
        limits: PreparationLimits {
            seconds: f["limits"]["seconds"].as_f64().unwrap(),
            snapshot_block: f["limits"]["snapshot_block"].as_u64().unwrap() as usize,
            ..PreparationLimits::default()
        },
        parent: ParentModel {
            family_id: f["family_id"].as_str().unwrap().into(),
            model_id: f["parent_model_id"].as_str().unwrap().into(),
            electric_rank: Some(shape[1]),
            electric_binding: f["parent_electric_binding"].clone(),
        },
        rank: shape[1],
        old,
        positive_bounds: f["positive_bounds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| floats(b).try_into().unwrap())
            .collect(),
    }
}

#[test]
fn native_electric_exchange_matches_python_run() {
    let f = fixture();
    let input = inputs(&f);
    let p = helper::prepared::prepared(&input.request, None);
    let d = helper::prepared::descriptor(&p);
    let w = helper::width(&d, &p);
    assert_eq!(
        d.electric_indices().len(),
        f["ne"].as_u64().unwrap() as usize
    );
    // The parent binding record is reproduced from the actual columns.
    assert_eq!(
        basis_key(&input.old, d.electric_indices().len(), input.rank).unwrap(),
        f["parent_electric_binding"]
    );
    let family = ExchangeFamily {
        width: &w,
        family_id: input.parent.family_id.clone(),
        request: input.request.clone(),
        insert_id: f["insert_id"].as_str().unwrap().into(),
        positive_bounds: input.positive_bounds.clone(),
    };
    let root = scratch("run");
    let mut cancel = || false;
    let started = std::time::Instant::now();
    let (basis, k, record) = train_native_electric_exchange(
        &family,
        &input.old,
        input.rank,
        &root,
        &input.plan,
        &input.limits,
        &input.parent,
        Probes {
            cancel: &mut cancel,
            guard: None,
            rss_bytes: None,
        },
    )
    .expect("Rust native electric exchange");
    let python = &f["record"];
    println!(
        "rust exchange: {:.1} s (debug build); python receipt elapsed {:.1} s",
        started.elapsed().as_secs_f64(),
        python["elapsed_s"].as_f64().unwrap()
    );
    for key in [
        "schema",
        "status",
        "completed_widths_mm",
        "training_widths_mm",
        "partial_width_coverage",
        "estimated_working_bytes",
        "basis_bytes",
        "basis_path",
        "curl_completion_pending",
        "online_model_published",
        "phase",
        "parent_model_id",
        "parent_basis_binding",
        "family_id",
    ] {
        assert_eq!(record[key], python[key], "record {key}");
    }
    let rows = record["training"].as_array().unwrap();
    let python_rows = python["training"].as_array().unwrap();
    assert_eq!(rows.len(), python_rows.len());
    for (row, prow) in rows.iter().zip(python_rows) {
        for key in [
            "width_mm",
            "status",
            "phase",
            "sampled_steps",
            "dt_s",
            "steps",
            "duration_s",
            "native_precision",
            "graph_counts",
            "stride",
            "completed_steps",
            "snapshot_count",
            "native_step_count",
            "field_clock",
            "port_clock",
            "full_state_harmonic_solve",
            "checkpoint_path",
        ] {
            assert_eq!(row[key], prow[key], "width {} {key}", row["width_mm"]);
        }
    }
    let receipt = &record["basis"];
    let preceipt = &python["basis"];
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
        assert_eq!(receipt[key], preceipt[key], "basis receipt {key}");
    }
    for key in [
        "mandatory_direction_span_errors",
        "final_mandatory_direction_span_errors",
    ] {
        for (a, b) in floats(&receipt[key]).iter().zip(floats(&preceipt[key])) {
            assert!(*a <= 1e-12 && b <= 1e-12, "{key}: rust {a:e} python {b:e}");
        }
        println!("{key}: rust {} python {}", receipt[key], preceipt[key]);
    }
    let orthogonality = receipt["final_orthogonality_error"].as_f64().unwrap();
    assert!(orthogonality <= 1e-12);
    println!(
        "final orthogonality: rust {orthogonality:e} python {}",
        preceipt["final_orthogonality_error"]
    );
    // Native spectra, POD checkpoints and files of every width.
    for (row, pw) in rows.iter().zip(f["widths"].as_array().unwrap()) {
        let spectra = read_npz(&root.join(row["spectrum_path"].as_str().unwrap())).unwrap();
        let mut keys: Vec<&String> = spectra.keys().collect();
        keys.sort();
        let expected_keys: Vec<String> = pw["spectra_keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            keys,
            expected_keys.iter().collect::<Vec<_>>(),
            "spectra members"
        );
        let s11: Vec<f64> = spectra["s11"]
            .as_c128()
            .unwrap()
            .iter()
            .flat_map(|z| [z.re, z.im])
            .collect();
        let ps11: Vec<f64> = pw["s11"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(floats)
            .collect();
        let s11_error = relative_to_peak(&s11, &ps11);
        let history_error = relative_to_peak(
            spectra["port_history"].as_f64().unwrap(),
            &floats(&pw["port_history"]),
        );
        let steps: Vec<usize> = spectra["sampled_steps"].as_indices().unwrap();
        assert_eq!(
            steps,
            pw["sampled_steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            spectra["electric_snapshot_times_s"].as_f64().unwrap(),
            &floats(&pw["electric_snapshot_times_s"])[..]
        );
        let checkpoint = read_npz(&root.join(row["checkpoint_path"].as_str().unwrap())).unwrap();
        let singular = checkpoint["singular_values"].as_f64().unwrap();
        let psingular = floats(&pw["singular_values"]);
        let singular_error = relative_to_peak(singular, &psingular);
        let metadata: Value =
            serde_json::from_str(&checkpoint["metadata"].as_texts().unwrap()[0]).unwrap();
        let pmeta = &pw["checkpoint_metadata"];
        for key in [
            "widths_mm",
            "snapshots",
            "capacity",
            "retained_prefix",
            "family_id",
            "parent_model_id",
            "status",
        ] {
            assert_eq!(metadata[key], pmeta[key], "checkpoint {key}");
        }
        let history = metadata["history"].as_array().unwrap();
        let phistory = pmeta["history"].as_array().unwrap();
        assert_eq!(history.len(), phistory.len());
        let mut energy_error: f64 = 0.;
        for (h, ph) in history.iter().zip(phistory) {
            assert_eq!(h["snapshots"], ph["snapshots"]);
            assert_eq!(h["rank"], ph["rank"]);
            let (a, b) = (
                h["cumulative_input_energy"].as_f64().unwrap(),
                ph["cumulative_input_energy"].as_f64().unwrap(),
            );
            energy_error = energy_error.max((a - b).abs() / b.abs());
        }
        let mut files: Vec<String> = std::fs::read_dir(root.join(format!(
            "training-width-{}",
            row["width_mm"].as_f64().unwrap()
        )))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
        files.sort();
        assert_eq!(json!(files), pw["width_files"], "width files");
        println!(
            "width {}: s11 {s11_error:.3e}, port history {history_error:.3e}, POD singular values {singular_error:.3e}, input energy {energy_error:.3e} (relative to peak)",
            row["width_mm"]
        );
        assert!(
            s11_error <= 1e-9 && history_error <= 1e-9,
            "native spectra differ"
        );
        assert!(singular_error <= 1e-9, "POD singular values differ");
        assert!(energy_error <= 1e-9, "POD input energies differ");
    }
    let mut files: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .filter_map(|e| {
            let e = e.unwrap();
            e.file_type()
                .unwrap()
                .is_file()
                .then(|| e.file_name().into_string().unwrap())
        })
        .collect();
    files.sort();
    assert_eq!(json!(files), f["root_files"], "run files");
    // The candidate: the same subspace as the Python candidate, and the file equals the returned basis.
    let (python_basis, shape) = npy("dynamic_exchange/python_basis.npy");
    assert_eq!(k, shape[1]);
    let span = projector_difference(&basis, &python_basis, k);
    let reverse = projector_difference(&python_basis, &basis, k);
    let saved =
        NpyArray::decode(&std::fs::read(root.join("electric_basis_candidate.npy")).unwrap())
            .unwrap();
    assert_eq!(saved.as_f64().unwrap(), &basis[..]);
    println!("candidate subspace projector difference: {span:.3e} (reverse {reverse:.3e})");
    assert!(
        span <= 1e-8 && reverse <= 1e-8,
        "candidate subspace differs from Python"
    );
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn bindings_and_output_directory_are_refused_with_a_failure_receipt() {
    let f = fixture();
    let input = inputs(&f);
    let p = helper::prepared::prepared(&input.request, None);
    let d = helper::prepared::descriptor(&p);
    let w = helper::width(&d, &p);
    let family = ExchangeFamily {
        width: &w,
        family_id: input.parent.family_id.clone(),
        request: input.request.clone(),
        insert_id: "insert".into(),
        positive_bounds: input.positive_bounds.clone(),
    };
    let run = |parent: &ParentModel, root: &PathBuf| {
        let mut cancel = || false;
        train_native_electric_exchange(
            &family,
            &input.old,
            input.rank,
            root,
            &input.plan,
            &input.limits,
            parent,
            Probes {
                cancel: &mut cancel,
                guard: None,
                rss_bytes: None,
            },
        )
    };
    let mut wrong = input.parent.clone();
    wrong.electric_binding["content"] = json!("0");
    let root = scratch("binding");
    let error = run(&wrong, &root).err().unwrap();
    assert_eq!(error.kind, "ValueError");
    assert_eq!(
        error.message,
        "Parent model/native electric basis binding mismatch"
    );
    let result: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("result.json")).unwrap()).unwrap();
    assert_eq!(result["status"], "failed_or_budget_limited");
    assert_eq!(result["retained_completed_candidate"], false);
    assert_eq!(run(&input.parent, &root).err().unwrap().kind, "OSError");
    std::fs::remove_dir_all(&root).unwrap();
    let mut other = input.parent.clone();
    other.family_id = "another-family".into();
    let root = scratch("family");
    assert_eq!(
        run(&other, &root).err().unwrap().message,
        "Parent model/native family binding mismatch"
    );
    std::fs::remove_dir_all(&root).unwrap();
    // Cancellation before admission leaves only the failure receipt.
    let root = scratch("cancel");
    let mut cancel = || true;
    let error = train_native_electric_exchange(
        &family,
        &input.old,
        input.rank,
        &root,
        &input.plan,
        &input.limits,
        &input.parent,
        Probes {
            cancel: &mut cancel,
            guard: None,
            rss_bytes: None,
        },
    )
    .err()
    .unwrap();
    assert_eq!(error.kind, "InterruptedError");
    std::fs::remove_dir_all(&root).unwrap();
}
