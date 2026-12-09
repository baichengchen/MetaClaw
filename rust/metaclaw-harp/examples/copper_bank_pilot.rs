//! ANT-070 P1 feasibility pilot for the ideal-PEC toggle bank (non-gating).
//!
//! `copper_bank_pilot <scene.json> <frequency_hz> <threads> [settings.json]`
//!
//! Takes a `metaclaw.antenna-scene/1` scene (or a `{scene, settings}` request),
//! builds the all-design-off case with an explicit empty candidate and runs
//! `toggle::operator_context -> operator::assemble_operator ->
//! SparseLu::factorize_with_threads -> toggle::tile_unknowns` for every
//! `role: design` conductor. It then times one response-column solve (with the
//! same residual check as `toggle::prepare`), prepares a bank for 8 admitted
//! tiles and evaluates S11 with those 8 tiles on. Each phase prints one JSON
//! line. A refusal prints the refusal text and exits with status 2.
//!
//! Env `PILOT_ADMISSION_ONLY=1` stops after `tile_unknowns` (no factorization).
//! Peak working set is the OS high-water mark read through PowerShell on
//! Windows (`PeakWorkingSet64`); it is omitted elsewhere.
//!
//! This is product mechanism timing on CPU sparse algebra. It makes no S11
//! comparison with any other solver and is not a solver gate; residuals are
//! algebraic consistency only.
use std::collections::BTreeMap;
use std::time::Instant;

use metaclaw_harp::copper_edit::dense::Trans;
use metaclaw_harp::copper_edit::factor::{Factor, SparseLu};
use metaclaw_harp::copper_edit::{C64, operator, toggle};
use serde_json::{Value, json};

fn emit(value: Value) {
    println!("{value}");
}

fn refuse(phase: &str, message: impl std::fmt::Display) -> ! {
    emit(json!({"phase": phase, "admitted": false, "refusal": message.to_string()}));
    std::process::exit(2);
}

/// OS-tracked peak working set of this process in bytes (Windows only).
fn peak_working_set() -> Option<u64> {
    if !cfg!(windows) {
        return None;
    }
    let pid = std::process::id();
    let out = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            &format!("(Get-Process -Id {pid}).PeakWorkingSet64"),
        ])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn norm2(v: &[C64]) -> f64 {
    v.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: copper_bank_pilot <scene.json> <frequency_hz> <threads> [settings.json]");
        std::process::exit(64);
    }
    let text = std::fs::read_to_string(&args[1]).unwrap_or_else(|e| refuse("read", e));
    let input: Value = serde_json::from_str(&text).unwrap_or_else(|e| refuse("read", e));
    let frequency: f64 = args[2].parse().unwrap_or_else(|e| refuse("args", e));
    let threads: usize = args[3].parse().unwrap_or_else(|e| refuse("args", e));
    let (scene, mut settings) = if input.get("scene").is_some() {
        (
            input["scene"].clone(),
            input.get("settings").cloned().unwrap_or_else(|| json!({})),
        )
    } else {
        (input, json!({}))
    };
    if let Some(path) = args.get(4) {
        let s = std::fs::read_to_string(path).unwrap_or_else(|e| refuse("read", e));
        settings = serde_json::from_str(&s).unwrap_or_else(|e| refuse("read", e));
    }
    let admission_only = std::env::var("PILOT_ADMISSION_ONLY").is_ok_and(|v| v == "1");

    // All design tiles off: explicit empty candidate (an absent candidate would
    // substitute `initial_conductor_ids` into the baseline).
    let mut tiles: Vec<String> = scene["conductors"]
        .as_array()
        .map(|cs| {
            cs.iter()
                .filter(|c| c["role"] == "design")
                .filter_map(|c| c["id"].as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    tiles.sort();
    let case = json!({"scene": scene, "candidate": {"id": "all-off", "conductor_ids": []}, "settings": settings});
    emit(
        json!({"phase": "input", "frequency_hz": frequency, "threads": threads,
        "design_tiles": tiles.len(), "settings": case["settings"],
        "scene_frequencies": case["scene"]["frequencies_hz"].as_array().map_or(0, Vec::len)}),
    );

    let started = Instant::now();
    let plan = metaclaw_harp::scene::ScenePlan::from_request(
        &case["scene"],
        Some(&case["candidate"]),
        &case["settings"],
    )
    .unwrap_or_else(|e| refuse("scene_plan", e));
    let lowered = plan
        .catalogue_support()
        .unwrap_or_else(|e| refuse("catalogue_support", e));
    let context = toggle::operator_context(&case, frequency)
        .unwrap_or_else(|e| refuse("operator_context", e));
    let context_s = started.elapsed().as_secs_f64();
    let assembled = Instant::now();
    let op =
        operator::assemble_operator(&context).unwrap_or_else(|e| refuse("assemble_operator", e));
    let assemble_s = assembled.elapsed().as_secs_f64();
    let mapped = Instant::now();
    let slots = toggle::tile_unknowns(&lowered, &context.mesh, &op, &tiles)
        .unwrap_or_else(|e| refuse("tile_unknowns", e));
    let tile_unknowns_s = mapped.elapsed().as_secs_f64();
    let mut union: Vec<usize> = slots.values().flatten().copied().collect();
    union.sort_unstable();
    union.dedup();
    let m = union.len();
    emit(
        json!({"phase": "admission", "admitted": true, "unknowns": op.n(),
        "matrix_nnz": op.matrix.nnz(), "dt_s": op.dt, "theta": op.theta,
        "representation": op.representation, "distributed_port": op.distributed.is_some(),
        "design_edges": lowered.design_edges().len(), "tiles": slots.len(), "union_edges_m": m,
        "max_edges_per_tile": slots.values().map(Vec::len).max(),
        "context_s": context_s, "assemble_s": assemble_s, "tile_unknowns_s": tile_unknowns_s,
        "operator_bytes": op.bytes(), "peak_working_set_bytes": peak_working_set()}),
    );
    if admission_only {
        return;
    }
    if op.distributed.is_some() {
        refuse(
            "prepare",
            "distributed_edges port is not admitted by toggle::prepare",
        );
    }

    let factored = Instant::now();
    let factor = SparseLu::factorize_with_threads(&op.matrix, "AUTO", threads)
        .unwrap_or_else(|e| refuse("factorize", e));
    let factor_s = factored.elapsed().as_secs_f64();
    emit(
        json!({"phase": "factor", "factor_s": factor_s, "ordering": factor.ordering,
        "ordering_s": factor.ordering_s, "symbolic_s": factor.symbolic_s,
        "numeric_s": factor.numeric_s, "threads_used": factor.threads,
        "numeric_backend": factor.numeric_backend, "factor_nnz": factor.factor_nnz(),
        "peak_bytes_estimated": factor.peak_bytes_estimated,
        "peak_working_set_bytes": peak_working_set()}),
    );

    // One response column, residual-checked exactly as in toggle::prepare.
    let n = op.n();
    let mut column = vec![C64::new(0., 0.); n];
    column[union[0]] = C64::new(1., 0.);
    let solved = Instant::now();
    let x = factor
        .solve(&column, Trans::N)
        .unwrap_or_else(|e| refuse("column_solve", e));
    let solve_s = solved.elapsed().as_secs_f64();
    let checked = Instant::now();
    let ax = op.matrix.matvec_c(&x);
    let r: Vec<C64> = ax.iter().zip(&column).map(|(a, b)| a - b).collect();
    let residual = norm2(&r) / norm2(&column);
    let residual_s = checked.elapsed().as_secs_f64();
    emit(
        json!({"phase": "one_column", "solve_s": solve_s, "residual_check_s": residual_s,
        "column_s": solve_s + residual_s, "relative_residual": residual}),
    );

    // Small bank: the first 8 sorted tiles that are admitted together.
    let mut subset: Vec<String> = Vec::new();
    for t in &tiles {
        let mut trial = subset.clone();
        trial.push(t.clone());
        if toggle::check_candidate(&lowered, &trial).is_ok() {
            subset = trial;
        }
        if subset.len() == 8 {
            break;
        }
    }
    let sub_slots: BTreeMap<String, Vec<usize>> = subset
        .iter()
        .map(|t| (t.clone(), slots[t].clone()))
        .collect();
    let prepared = Instant::now();
    let mut bank = toggle::prepare(&op, &sub_slots, &factor, 4, 1e-10, None)
        .unwrap_or_else(|e| refuse("prepare_8", e));
    let prepare_s = prepared.elapsed().as_secs_f64();
    let on: Vec<&str> = subset.iter().map(String::as_str).collect();
    let evaluated = Instant::now();
    let s11 = bank.s11(&on).unwrap_or_else(|e| refuse("evaluate_8", e));
    let evaluate_s = evaluated.elapsed().as_secs_f64();
    let v0_s11 = C64::new(2. * bank.v0.re - 1., 2. * bank.v0.im);
    emit(
        json!({"phase": "bank_8", "tiles": subset, "union_size": bank.union.len(),
        "solve_columns": bank.union.len() + 1, "prepare_8_s": prepare_s,
        "evaluate_s": evaluate_s, "diagnostics": bank.last_diagnostics,
        "symmetry_relative": bank.meta["symmetry_relative"],
        "s11_all_off": [v0_s11.re, v0_s11.im], "s11_8_on": [s11.re, s11.im],
        "note": "algebraic bank values only; no comparison with any other solver"}),
    );
    let per_column = prepare_s / (bank.union.len() + 1) as f64;
    emit(
        json!({"phase": "summary", "unknowns": n, "union_edges_m": m, "tiles": slots.len(),
        "factor_s": factor_s, "one_column_s": solve_s + residual_s,
        "prepare_8_per_column_s": per_column,
        "estimate_full_prepare_one_frequency_sequential_s": factor_s + (m + 1) as f64 * per_column,
        "peak_working_set_bytes": peak_working_set()}),
    );
}
