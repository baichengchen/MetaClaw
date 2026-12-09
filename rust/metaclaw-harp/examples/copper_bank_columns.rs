//! HARP-053 exact controls and column data for copper-edit bank preparation (non-gating).
//!
//! `copper_bank_columns <mode> <scene.json> <settings.json> ...`
//!
//! - `prepare <scene> <settings> <freq_hz> <threads> <out.json> [c2|c3]`:
//!   one scene bank with its native phase times. Omitting the arm selects C1.
//! - `compare <scene> <settings> <freq_hz> <threads> <selection> <pairs> <out.json>`:
//!   compare C2 and C3 column preparation on one shared static-pivot factor.
//!   Include the drive in the selection. Successive pairs alternate arm order.
//! - `anchor <scene> <settings> <anchor_hz> <target_hz> <threads> <selection> <out.json>
//!   [--arms R0,R1,N] [--restart 40] [--max-iterations 400] [--rtol 1e-10]
//!   [--guess-npy f.npy --guess-index f.json]`: the target frequency's response
//!   solves by GMRES (`copper_edit::harmonic::gmres`) preconditioned with the
//!   anchor frequency's exact sparse LU factor (control C4 and the E1 arms).
//!   R0 starts from zero, R1 from the anchor column, N from a supplied guess.
//! - `columns <scene> <settings> <freq_hz> <threads> <selection> <out_dir>`:
//!   exact response columns as complex64 `.npy` plus the edge layout (E1 data).
//!
//! Every accepted solve meets the bank's own relative residual
//! (`||A x - b|| / ||b|| <= 1e-10`, as `toggle::prepare`'s `checked_solve`).
//! Selections: `all`, `draw:<count>:<seed>`, `drive+draw:<count>:<seed>`,
//! `list:<path.json>` (solve index 0 is the port drive, j >= 1 the unit column
//! of union edge j - 1). CPU sparse algebra; timings are product mechanism
//! timings, not a solver qualification.
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use metaclaw_harp::copper_edit::dense::Trans;
use metaclaw_harp::copper_edit::factor::{
    DEFAULT_ORDERING, Factor, FactorOptions, SparseLu, StaticPivoting,
};
use metaclaw_harp::copper_edit::harmonic::gmres;
use metaclaw_harp::copper_edit::operator::{self, DiscreteOperator};
use metaclaw_harp::copper_edit::sparse::norm2;
use metaclaw_harp::copper_edit::toggle::{self, PreparePhase, SCENE_BANK_RESIDUAL_TOLERANCE};
use metaclaw_harp::copper_edit::{C64, EditError};
use serde_json::{Value, json};

fn emit(value: &Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{value}");
    let _ = out.flush();
}

fn refuse(phase: &str, message: impl std::fmt::Display) -> ! {
    emit(
        &json!({"phase": phase, "admitted": false, "refusal": message.to_string(), "utc": utc_now()}),
    );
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

/// Civil date of a day count since 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

/// `YYYY-MM-DDTHH:MM:SS.mmmZ` of milliseconds since the Unix epoch.
fn utc_text_ms(ms: i64) -> String {
    let days = ms.div_euclid(86_400_000);
    let rest = ms.rem_euclid(86_400_000);
    let (y, mo, d) = civil_from_days(days);
    let (h, mi, s, milli) = (
        rest / 3_600_000,
        (rest / 60_000) % 60,
        (rest / 1_000) % 60,
        rest % 1_000,
    );
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{milli:03}Z")
}

/// `utc_text_ms` of whole seconds since the epoch.
#[cfg(test)]
fn utc_text(seconds: i64) -> String {
    utc_text_ms(seconds * 1_000)
}

fn utc_now() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64);
    utc_text_ms(ms)
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn shuffled(mut v: Vec<usize>, seed: u64) -> Vec<usize> {
    let mut rng = SplitMix64(seed);
    for i in (1..v.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v
}

/// Sorted solve indices of a selection spec over `total` solves.
fn select(spec: &str, total: usize) -> Result<Vec<usize>, String> {
    let parse_draw = |rest: &str| -> Result<(usize, u64), String> {
        let mut parts = rest.split(':');
        let count = parts
            .next()
            .and_then(|c| c.parse().ok())
            .ok_or_else(|| format!("bad count in {spec:?}"))?;
        let seed = parts
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("bad seed in {spec:?}"))?;
        if parts.next().is_some() {
            return Err(format!("bad selection {spec:?}"));
        }
        Ok((count, seed))
    };
    let mut chosen = if spec == "all" {
        (0..total).collect()
    } else if let Some(rest) = spec.strip_prefix("drive+draw:") {
        let (count, seed) = parse_draw(rest)?;
        if count == 0 || count > total {
            return Err(format!("count {count} outside 1..={total}"));
        }
        let mut v = vec![0];
        v.extend(
            shuffled((1..total).collect(), seed)
                .into_iter()
                .take(count - 1),
        );
        v
    } else if let Some(rest) = spec.strip_prefix("draw:") {
        let (count, seed) = parse_draw(rest)?;
        if count == 0 || count > total {
            return Err(format!("count {count} outside 1..={total}"));
        }
        shuffled((0..total).collect(), seed)
            .into_iter()
            .take(count)
            .collect()
    } else if let Some(path) = spec.strip_prefix("list:") {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let v: Vec<usize> = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let mut sorted = v.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != v.len() || sorted.last().is_some_and(|&x| x >= total) || v.is_empty() {
            return Err(format!(
                "list {path:?} must hold distinct indices below {total}"
            ));
        }
        v
    } else {
        return Err(format!("unknown selection {spec:?}"));
    };
    chosen.sort_unstable();
    Ok(chosen)
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn p90(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let index = (0.9 * v.len() as f64).ceil() as usize;
    v[index.max(1) - 1]
}

fn max_of(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NAN, f64::max)
}

/// NumPy v1.0 header for a C-ordered array; 10 + header length is a multiple of 64.
fn npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
    let shape_text = if dims.len() == 1 {
        format!("({},)", dims[0])
    } else {
        format!("({})", dims.join(", "))
    };
    let mut dict =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_text}, }}");
    let unpadded = 10 + dict.len() + 1;
    let padding = (64 - unpadded % 64) % 64;
    dict.push_str(&" ".repeat(padding));
    dict.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out
}

/// Reads a `<c8` C-ordered 2-D `.npy` as rows of C64.
fn read_npy_c8(path: &str) -> Result<(usize, usize, Vec<C64>), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(format!("{path}: not a .npy file"));
    }
    let (header_len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        v => return Err(format!("{path}: npy version {v}")),
    };
    let header =
        std::str::from_utf8(&bytes[start..start + header_len]).map_err(|e| e.to_string())?;
    if !header.contains("'<c8'") || !header.contains("'fortran_order': False") {
        return Err(format!("{path}: needs descr '<c8' in C order: {header}"));
    }
    let shape_text = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| format!("{path}: no shape"))?;
    let dims: Vec<usize> = shape_text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse()
                .map_err(|_| format!("{path}: bad shape {shape_text}"))
        })
        .collect::<Result<_, _>>()?;
    if dims.len() != 2 {
        return Err(format!("{path}: expected a 2-D array"));
    }
    let data = &bytes[start + header_len..];
    if data.len() != dims[0] * dims[1] * 8 {
        return Err(format!("{path}: data length does not match the shape"));
    }
    let values = data
        .chunks_exact(8)
        .map(|c| {
            C64::new(
                f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                f64::from(f32::from_le_bytes([c[4], c[5], c[6], c[7]])),
            )
        })
        .collect();
    Ok((dims[0], dims[1], values))
}

struct Inputs {
    scene: Value,
    settings: Value,
}

fn load(scene_path: &str, settings_path: &str) -> Inputs {
    let text = std::fs::read_to_string(scene_path).unwrap_or_else(|e| refuse("read", e));
    let input: Value = serde_json::from_str(&text).unwrap_or_else(|e| refuse("read", e));
    let (scene, mut settings) = if input.get("scene").is_some() {
        (
            input["scene"].clone(),
            input.get("settings").cloned().unwrap_or_else(|| json!({})),
        )
    } else {
        (input, json!({}))
    };
    if settings_path != "-" {
        let s = std::fs::read_to_string(settings_path).unwrap_or_else(|e| refuse("read", e));
        settings = serde_json::from_str(&s).unwrap_or_else(|e| refuse("read", e));
    }
    Inputs { scene, settings }
}

struct Setup {
    op: DiscreteOperator,
    slots: BTreeMap<String, Vec<usize>>,
    union: Vec<usize>,
    /// (component, i, j, k) of each reduced unknown; [-1; 4] for the modal port coordinate.
    layout_rows: Vec<[i32; 4]>,
    component_dims: Vec<[usize; 3]>,
    axes_len: Vec<usize>,
    setup_s: f64,
}

fn setup(compiled: &toggle::SceneCase, frequency: f64) -> Result<Setup, EditError> {
    let started = Instant::now();
    let context = toggle::operator_context(&compiled.case, frequency)?;
    let op = operator::assemble_operator(&context)?;
    if op.distributed.is_some() {
        return Err(EditError::pec_bank(
            "a distributed_edges port is not admitted by the toggle bank",
        ));
    }
    let slots: BTreeMap<String, Vec<usize>> =
        toggle::tile_unknowns(&compiled.lowered, &context.mesh, &op, &compiled.tiles)?;
    let mut union: Vec<usize> = slots.values().flatten().copied().collect();
    union.sort_unstable();
    union.dedup();
    let layout = &context.mesh.layout;
    let layout_rows = (0..op.n())
        .map(|r| match op.free.get(r) {
            Some(&t) => {
                let (c, g) = layout.decode(t, true);
                [c as i32, g[0] as i32, g[1] as i32, g[2] as i32]
            }
            None => [-1; 4],
        })
        .collect();
    let component_dims = (0..3).map(|c| layout.dims(true, c)).collect();
    let axes_len = context.mesh.axes.iter().map(Vec::len).collect();
    Ok(Setup {
        op,
        slots,
        union,
        layout_rows,
        component_dims,
        axes_len,
        setup_s: started.elapsed().as_secs_f64(),
    })
}

impl Setup {
    fn total(&self) -> usize {
        self.union.len() + 1
    }

    fn rhs(&self, j: usize) -> Vec<C64> {
        if j == 0 {
            return self.op.rhs.clone();
        }
        let mut b = vec![C64::new(0., 0.); self.op.n()];
        b[self.union[j - 1]] = C64::new(1., 0.);
        b
    }

    fn union_edge(&self, j: usize) -> i64 {
        if j == 0 { -1 } else { self.union[j - 1] as i64 }
    }

    /// `toggle::prepare`'s `checked_solve` residual.
    fn residual(&self, x: &[C64], b: &[C64]) -> f64 {
        let ax = self.op.matrix.matvec_c(x);
        let r: Vec<C64> = ax.iter().zip(b).map(|(a, c)| a - c).collect();
        norm2(&r) / norm2(b).max(f64::MIN_POSITIVE)
    }
}

fn factorize(setup: &Setup, threads: usize) -> (SparseLu, Value) {
    let started = Instant::now();
    let factor = SparseLu::factorize_with_threads(&setup.op.matrix, DEFAULT_ORDERING, threads)
        .unwrap_or_else(|e| refuse("factorize", e));
    let record = json!({"factor_s": started.elapsed().as_secs_f64(), "frequency_hz": setup.op.frequency,
        "ordering": factor.ordering, "ordering_s": factor.ordering_s, "symbolic_s": factor.symbolic_s,
        "numeric_s": factor.numeric_s, "numeric_backend": factor.numeric_backend,
        "fallback_reason": factor.fallback_reason, "fallback_after_s": factor.fallback_after_s,
        "factor_nnz": factor.factor_nnz(), "threads": factor.threads,
        "matrix_nnz": setup.op.matrix.nnz(), "peak_working_set_bytes": peak_working_set(),
        "utc": utc_now()});
    (factor, record)
}

/// Runs `work(position)` for every position on `threads` scoped workers; the
/// calling thread prints a progress line every `every` finished items.
fn pool<T: Send>(
    count: usize,
    threads: usize,
    every: usize,
    label: &str,
    work: &(dyn Fn(usize) -> T + Sync),
) -> (Vec<T>, f64) {
    let started = Instant::now();
    let next = AtomicUsize::new(0);
    let mut results: Vec<Option<T>> = (0..count).map(|_| None).collect();
    std::thread::scope(|scope| {
        let (sender, receiver) = mpsc::channel::<()>();
        let handles: Vec<_> = (0..threads.min(count).max(1))
            .map(|_| {
                let sender = sender.clone();
                let next = &next;
                scope.spawn(move || {
                    let mut done = Vec::new();
                    loop {
                        let p = next.fetch_add(1, Ordering::SeqCst);
                        if p >= count {
                            break;
                        }
                        done.push((p, work(p)));
                        let _ = sender.send(());
                    }
                    done
                })
            })
            .collect();
        drop(sender);
        let mut finished = 0;
        for () in receiver {
            finished += 1;
            if finished % every == 0 || finished == count {
                emit(
                    &json!({"phase": "progress", "label": label, "done": finished, "total": count,
                    "elapsed_s": started.elapsed().as_secs_f64(), "utc": utc_now()}),
                );
            }
        }
        for handle in handles {
            match handle.join() {
                Ok(done) => {
                    for (p, value) in done {
                        results[p] = Some(value);
                    }
                }
                Err(_) => refuse(label, "a worker panicked"),
            }
        }
    });
    let wall = started.elapsed().as_secs_f64();
    let results = results
        .into_iter()
        .map(|r| r.unwrap_or_else(|| refuse(label, "a result is missing")))
        .collect();
    (results, wall)
}

fn write_json(path: &str, value: &Value) {
    let text = serde_json::to_string_pretty(value).unwrap_or_else(|e| refuse("write", e));
    std::fs::write(path, text).unwrap_or_else(|e| refuse("write", e));
}

fn parse<T: std::str::FromStr>(what: &str, text: &str) -> T
where
    T::Err: std::fmt::Display,
{
    text.parse()
        .unwrap_or_else(|e| refuse("args", format!("{what}: {e}")))
}

fn mode_prepare(args: &[String]) {
    if !(7..=8).contains(&args.len()) {
        refuse(
            "args",
            "prepare <scene> <settings> <freq_hz> <threads> <out.json> [c2|c3]",
        );
    }
    let inputs = load(&args[2], &args[3]);
    let frequency: f64 = parse("freq_hz", &args[4]);
    let threads: usize = parse("threads", &args[5]);
    let arm = args.get(7).map_or("c1", String::as_str);
    let started_utc = utc_now();
    let started = Instant::now();
    emit(
        &json!({"phase": "start", "mode": "prepare", "arm": arm, "frequency_hz": frequency, "threads": threads,
        "utc": started_utc}),
    );
    let mut progress = |phase: PreparePhase| {
        let line = match phase {
            PreparePhase::Assembling => Some(json!({"phase": "assembling"})),
            PreparePhase::Factorizing => Some(json!({"phase": "factorizing"})),
            PreparePhase::Columns { done, total } if done == total || done % 100 == 0 => {
                Some(json!({"phase": "columns", "done": done, "total": total}))
            }
            PreparePhase::Columns { .. } => None,
        };
        if let Some(mut line) = line {
            line["elapsed_s"] = json!(started.elapsed().as_secs_f64());
            line["utc"] = json!(utc_now());
            emit(&line);
        }
    };
    let cancel = AtomicBool::new(false);
    let bank = match arm {
        "c1" => toggle::prepare_scene_bank(
            &inputs.scene,
            &inputs.settings,
            frequency,
            threads,
            Some(&mut progress),
            &cancel,
        ),
        "c2" => toggle::prepare_scene_bank_with_options(
            &inputs.scene,
            &inputs.settings,
            frequency,
            threads,
            Some(&mut progress),
            &cancel,
            &FactorOptions {
                static_pivoting: Some(StaticPivoting::default()),
            },
        ),
        "c3" => toggle::prepare_scene_bank_c3(
            &inputs.scene,
            &inputs.settings,
            frequency,
            threads,
            Some(&mut progress),
            &cancel,
        ),
        _ => refuse("args", "prepare arm must be c1, c2 or c3"),
    }
    .unwrap_or_else(|e| refuse("prepare_scene_bank", e));
    let result = json!({"mode": "prepare", "arm": arm, "frequency_hz": frequency, "threads": threads,
        "started_utc": started_utc, "finished_utc": utc_now(), "wall_s": started.elapsed().as_secs_f64(),
        "preparation": bank.bank.meta["preparation"], "meta": bank.bank.meta,
        "tiles": bank.compiled.tiles.len(), "union_size": bank.bank.union.len(),
        "peak_working_set_bytes": peak_working_set()});
    write_json(&args[6], &result);
    emit(&result);
}

fn bank_difference(a: &toggle::PecToggleBank, b: &toggle::PecToggleBank) -> f64 {
    if a.union != b.union || a.slots != b.slots || (a.g.rows, a.g.cols) != (b.g.rows, b.g.cols) {
        refuse("parity", "bank dimensions or edge identities differ");
    }
    let mut max = 0.0_f64;
    for (left, right) in [
        (&a.g.data[..], &b.g.data[..]),
        (&a.h, &b.h),
        (&a.z0, &b.z0),
        (std::slice::from_ref(&a.v0), std::slice::from_ref(&b.v0)),
    ] {
        if left.len() != right.len() {
            refuse("parity", "bank vector lengths differ");
        }
        for (x, y) in left.iter().zip(right) {
            let diff = (x - y).norm();
            if !diff.is_finite() {
                refuse("parity", "nonfinite bank coefficient difference");
            }
            max = max.max(diff);
        }
    }
    max
}

fn mode_compare(args: &[String]) {
    if args.len() != 9 {
        refuse(
            "args",
            "compare <scene> <settings> <freq_hz> <threads> <selection> <pairs> <out.json>",
        );
    }
    let inputs = load(&args[2], &args[3]);
    let frequency = parse("freq_hz", &args[4]);
    let threads: usize = parse("threads", &args[5]);
    let pairs: usize = parse("pairs", &args[7]);
    if pairs == 0 || threads == 0 {
        refuse("args", "pairs and threads must be positive");
    }
    let started_utc = utc_now();
    let compiled = toggle::compile_scene(&inputs.scene, &inputs.settings)
        .unwrap_or_else(|e| refuse("compile_scene", e));
    let mut s = setup(&compiled, frequency).unwrap_or_else(|e| refuse("setup", e));
    let selected = select(&args[6], s.total()).unwrap_or_else(|e| refuse("selection", e));
    if selected.len() < 2 || selected[0] != 0 {
        refuse(
            "selection",
            "a bank needs the drive and at least one unit column",
        );
    }
    let edges: Vec<_> = selected[1..].iter().map(|&j| s.union[j - 1]).collect();
    s.slots.retain(|_, v| {
        v.retain(|i| edges.binary_search(i).is_ok());
        !v.is_empty()
    });
    let factor_start = Instant::now();
    let factor = SparseLu::factorize_with_options(
        &s.op.matrix,
        DEFAULT_ORDERING,
        threads,
        None,
        &FactorOptions {
            static_pivoting: Some(StaticPivoting::default()),
        },
    )
    .unwrap_or_else(|e| refuse("factor", e));
    let factor_s = factor_start.elapsed().as_secs_f64();
    emit(
        &json!({"phase":"factored", "factor_s":factor_s, "n":s.op.n(), "columns": selected.len(), "utc":utc_now()}),
    );
    let cancel = AtomicBool::new(false);
    let mut records = Vec::new();
    let mut c2_sum = 0.;
    let mut c3_sum = 0.;
    const LIMIT: f64 = 1e-11;
    for pair in 0..pairs {
        let run = |c3: bool| {
            let start = Instant::now();
            let result = if c3 {
                toggle::prepare_parallel_c3(&s.op, &s.slots, &factor, threads, None, &cancel)
            } else {
                toggle::prepare_parallel(&s.op, &s.slots, &factor, threads, LIMIT, None, &cancel)
            }
            .unwrap_or_else(|e| refuse(if c3 { "c3" } else { "c2" }, e));
            let wall_s = start.elapsed().as_secs_f64();
            emit(
                &json!({"phase":if c3 {"c3"} else {"c2"}, "pair":pair+1, "columns_s":wall_s, "utc":utc_now()}),
            );
            (result, wall_s)
        };
        let c3_first = pair % 2 == 1;
        let first = run(c3_first);
        let second = run(!c3_first);
        let ((a, c2_s), (b, c3_s)) = if c3_first {
            (second, first)
        } else {
            (first, second)
        };
        let diff = bank_difference(&a, &b);
        if diff > LIMIT {
            refuse(
                "parity",
                format!("maximum bank coefficient difference {diff} exceeds {LIMIT}"),
            );
        }
        c2_sum += c2_s;
        c3_sum += c3_s;
        records.push(
            json!({"order": if c3_first {["c3","c2"]} else {["c2","c3"]},
            "c2_columns_s":c2_s, "c3_columns_s":c3_s, "speedup":c2_s/c3_s,
            "max_bank_difference":diff, "c3_max_column_residual":b.meta["max_column_residual"]}),
        );
    }
    let result = json!({"mode":"compare", "started_utc":started_utc, "finished_utc":utc_now(),
        "frequency_hz":frequency, "threads":threads, "grid_nodes":s.axes_len, "unknowns":s.op.n(),
        "matrix_nnz":s.op.matrix.nnz(), "factor_nnz":factor.factor_nnz(), "backend":factor.numeric_backend,
        "lifted_pivots":factor.static_perturbations, "factor_s":factor_s, "scene_union_size":s.union.len(),
        "selection":selected, "selection_spec":args[6], "columns_per_arm":edges.len()+1,
        "residual_limit":LIMIT, "parity_limit":LIMIT, "pairs":records, "pooled_speedup":c2_sum/c3_sum,
        "column_time_saved_fraction":1.0-c3_sum/c2_sum, "peak_working_set_bytes":peak_working_set()});
    write_json(&args[8], &result);
    emit(&json!({"phase":"done","out":args[8],"pooled_speedup":c2_sum/c3_sum}));
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm {
    R0,
    R1,
    N,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::R0 => "R0",
            Arm::R1 => "R1",
            Arm::N => "N",
        }
    }
}

fn mode_anchor(args: &[String]) {
    if args.len() < 9 {
        refuse(
            "args",
            "anchor <scene> <settings> <anchor_hz> <target_hz> <threads> <selection> <out.json> [options]",
        );
    }
    let inputs = load(&args[2], &args[3]);
    let anchor_hz: f64 = parse("anchor_hz", &args[4]);
    let target_hz: f64 = parse("target_hz", &args[5]);
    let threads: usize = parse("threads", &args[6]);
    let spec = args[7].clone();
    let out = args[8].clone();
    let (mut arms, mut restart, mut max_iterations, mut rtol) =
        (vec![Arm::R0, Arm::R1], 40usize, 400usize, 1e-10f64);
    let (mut guess_npy, mut guess_index): (Option<String>, Option<String>) = (None, None);
    let mut rest = args[9..].iter();
    while let Some(flag) = rest.next() {
        let value = rest
            .next()
            .unwrap_or_else(|| refuse("args", format!("{flag} needs a value")));
        match flag.as_str() {
            "--arms" => {
                arms = value
                    .split(',')
                    .map(|a| match a {
                        "R0" => Arm::R0,
                        "R1" => Arm::R1,
                        "N" => Arm::N,
                        other => refuse("args", format!("unknown arm {other}")),
                    })
                    .collect();
            }
            "--restart" => restart = parse("restart", value),
            "--max-iterations" => max_iterations = parse("max-iterations", value),
            "--rtol" => rtol = parse("rtol", value),
            "--guess-npy" => guess_npy = Some(value.clone()),
            "--guess-index" => guess_index = Some(value.clone()),
            other => refuse("args", format!("unknown option {other}")),
        }
    }
    if arms.contains(&Arm::N) != (guess_npy.is_some() && guess_index.is_some()) {
        refuse(
            "args",
            "--guess-npy and --guess-index are required exactly when arm N is run",
        );
    }
    if restart == 0 || max_iterations == 0 {
        refuse("args", "restart and max-iterations must be positive");
    }
    let started_utc = utc_now();
    emit(
        &json!({"phase": "start", "mode": "anchor", "anchor_hz": anchor_hz, "target_hz": target_hz,
        "threads": threads, "selection_spec": spec, "utc": started_utc}),
    );
    let compiled = toggle::compile_scene(&inputs.scene, &inputs.settings)
        .unwrap_or_else(|e| refuse("compile_scene", e));
    let anchor = setup(&compiled, anchor_hz).unwrap_or_else(|e| refuse("setup_anchor", e));
    let target = setup(&compiled, target_hz).unwrap_or_else(|e| refuse("setup_target", e));
    if anchor.op.n() != target.op.n() || anchor.union != target.union {
        refuse(
            "setup",
            "anchor and target operators differ in unknowns or design union",
        );
    }
    emit(
        &json!({"phase": "setup", "n": target.op.n(), "union_size": target.union.len(),
        "setup_s": {"anchor": anchor.setup_s, "target": target.setup_s}, "utc": utc_now()}),
    );
    let (factor, factor_record) = factorize(&anchor, threads);
    emit(&json!({"phase": "factor", "factor": factor_record}));
    let total = target.total();
    let selection = select(&spec, total).unwrap_or_else(|e| refuse("selection", e));
    let guesses: BTreeMap<usize, Vec<C64>> = match (&guess_npy, &guess_index) {
        (Some(npy), Some(index)) => {
            let (rows, cols, values) = read_npy_c8(npy).unwrap_or_else(|e| refuse("guess", e));
            let text = std::fs::read_to_string(index).unwrap_or_else(|e| refuse("guess", e));
            let order: Vec<usize> =
                serde_json::from_str(&text).unwrap_or_else(|e| refuse("guess", e));
            if rows != order.len() || cols != target.op.n() {
                refuse("guess", "guess array shape differs from (index length, n)");
            }
            order
                .iter()
                .enumerate()
                .map(|(r, &j)| (j, values[r * cols..(r + 1) * cols].to_vec()))
                .collect()
        }
        _ => BTreeMap::new(),
    };
    if arms.contains(&Arm::N) && selection.iter().any(|j| !guesses.contains_key(j)) {
        refuse("guess", "a selected solve has no guess row");
    }
    let maxiter_outer = max_iterations.div_ceil(restart);
    let mut summaries = Vec::new();
    let mut solves = serde_json::Map::new();
    for &arm in &arms {
        let work = |p: usize| -> Value {
            let j = selection[p];
            let b = target.rhs(j);
            let guess_started = Instant::now();
            let guess: Option<Vec<C64>> = match arm {
                Arm::R0 => None,
                Arm::R1 => Some(
                    factor
                        .solve(&anchor.rhs(j), Trans::N)
                        .unwrap_or_else(|e| refuse("anchor_solve", e)),
                ),
                Arm::N => Some(guesses[&j].clone()),
            };
            let guess_s = if arm == Arm::R1 {
                guess_started.elapsed().as_secs_f64()
            } else {
                0.
            };
            let guess_relative_residual = guess.as_ref().map_or(1., |g| target.residual(g, &b));
            let mut iterations = 0usize;
            let solving = Instant::now();
            let apply = |x: &[C64]| target.op.matrix.matvec_c(x);
            let psolve = |r: &[C64]| {
                factor
                    .solve(r, Trans::N)
                    .unwrap_or_else(|e| refuse("preconditioner_solve", e))
            };
            let mut callback = |_: f64| iterations += 1;
            let (x, info) = gmres(
                &apply,
                &b,
                guess.as_deref(),
                rtol,
                0.,
                restart,
                maxiter_outer,
                &psolve,
                &mut callback,
            );
            let gmres_s = solving.elapsed().as_secs_f64();
            let residual = target.residual(&x, &b);
            json!({"j": j, "union_edge": target.union_edge(j), "arm": arm.name(),
                "iterations": iterations, "info": info, "guess_s": guess_s, "gmres_s": gmres_s,
                "total_s": guess_s + gmres_s, "guess_relative_residual": guess_relative_residual,
                "residual": residual, "accepted": residual <= SCENE_BANK_RESIDUAL_TOLERANCE})
        };
        let (records, batch_wall_s) = pool(selection.len(), threads, 16, arm.name(), &work);
        let field = |key: &str| -> Vec<f64> {
            records
                .iter()
                .map(|r| r[key].as_f64().unwrap_or(f64::NAN))
                .collect()
        };
        let iterations = field("iterations");
        let per_iteration: Vec<f64> = records
            .iter()
            .map(|r| {
                r["gmres_s"].as_f64().unwrap_or(f64::NAN)
                    / r["iterations"].as_f64().unwrap_or(1.).max(1.)
            })
            .collect();
        let failures = records.iter().filter(|r| r["accepted"] != true).count();
        let summary = json!({"phase": "arm", "arm": arm.name(), "solves": records.len(),
            "failures": failures, "failure_fraction": failures as f64 / records.len() as f64,
            "iterations_median": median(&iterations), "iterations_max": max_of(&iterations),
            "iterations_p90": p90(&iterations), "total_s_median": median(&field("total_s")),
            "total_s_max": max_of(&field("total_s")), "batch_wall_s": batch_wall_s,
            "per_iteration_s_median": median(&per_iteration),
            "guess_relative_residual_median": median(&field("guess_relative_residual")),
            "residual_max": max_of(&field("residual")),
            "projected_all_columns_wall_s": batch_wall_s * total as f64 / records.len() as f64,
            "utc": utc_now()});
        emit(&summary);
        summaries.push(summary);
        solves.insert(arm.name().into(), Value::Array(records));
    }
    let result = json!({"mode": "anchor", "anchor_hz": anchor_hz, "target_hz": target_hz,
        "threads": threads, "selection_spec": spec, "selection": selection, "n": target.op.n(),
        "union_size": target.union.len(), "total_solves": total, "restart": restart,
        "max_iterations": max_iterations, "maxiter_outer_cycles": maxiter_outer, "rtol": rtol,
        "started_utc": started_utc, "finished_utc": utc_now(),
        "setup_s": {"anchor": anchor.setup_s, "target": target.setup_s}, "factor": factor_record,
        "arms": summaries, "solves": solves, "peak_working_set_bytes": peak_working_set()});
    write_json(&out, &result);
    emit(&json!({"phase": "done", "out": out, "utc": utc_now()}));
}

fn mode_columns(args: &[String]) {
    if args.len() != 8 {
        refuse(
            "args",
            "columns <scene> <settings> <freq_hz> <threads> <selection> <out_dir>",
        );
    }
    let inputs = load(&args[2], &args[3]);
    let frequency: f64 = parse("freq_hz", &args[4]);
    let threads: usize = parse("threads", &args[5]);
    let spec = args[6].clone();
    let out_dir = std::path::PathBuf::from(&args[7]);
    let started_utc = utc_now();
    emit(
        &json!({"phase": "start", "mode": "columns", "frequency_hz": frequency, "threads": threads,
        "selection_spec": spec, "utc": started_utc}),
    );
    let compiled = toggle::compile_scene(&inputs.scene, &inputs.settings)
        .unwrap_or_else(|e| refuse("compile_scene", e));
    let s = setup(&compiled, frequency).unwrap_or_else(|e| refuse("setup", e));
    let (factor, factor_record) = factorize(&s, threads);
    emit(&json!({"phase": "factor", "factor": factor_record}));
    let total = s.total();
    let selection = select(&spec, total).unwrap_or_else(|e| refuse("selection", e));
    let work = |p: usize| -> (Vec<u8>, f64) {
        let j = selection[p];
        let b = s.rhs(j);
        let x = factor
            .solve(&b, Trans::N)
            .unwrap_or_else(|e| refuse("column_solve", e));
        let residual = s.residual(&x, &b);
        let mut row = Vec::with_capacity(8 * x.len());
        for v in &x {
            row.extend_from_slice(&(v.re as f32).to_le_bytes());
            row.extend_from_slice(&(v.im as f32).to_le_bytes());
        }
        (row, residual)
    };
    let (rows, solve_batch_wall_s) = pool(selection.len(), threads, 16, "columns", &work);
    let residuals: Vec<f64> = rows.iter().map(|(_, r)| *r).collect();
    let max_residual = max_of(&residuals);
    if !(max_residual <= SCENE_BANK_RESIDUAL_TOLERANCE) {
        refuse(
            "columns",
            format!("a column residual {max_residual} exceeds 1e-10"),
        );
    }
    std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| refuse("write", e));
    let n = s.op.n();
    {
        let file = std::fs::File::create(out_dir.join("columns.npy"))
            .unwrap_or_else(|e| refuse("write", e));
        let mut w = std::io::BufWriter::new(file);
        w.write_all(&npy_header("<c8", &[selection.len(), n]))
            .unwrap_or_else(|e| refuse("write", e));
        for (row, _) in &rows {
            w.write_all(row).unwrap_or_else(|e| refuse("write", e));
        }
        w.flush().unwrap_or_else(|e| refuse("write", e));
    }
    {
        let file = std::fs::File::create(out_dir.join("layout.npy"))
            .unwrap_or_else(|e| refuse("write", e));
        let mut w = std::io::BufWriter::new(file);
        w.write_all(&npy_header("<i4", &[n, 4]))
            .unwrap_or_else(|e| refuse("write", e));
        for row in &s.layout_rows {
            for v in row {
                w.write_all(&v.to_le_bytes())
                    .unwrap_or_else(|e| refuse("write", e));
            }
        }
        w.flush().unwrap_or_else(|e| refuse("write", e));
    }
    let union_edge_of_row: Vec<i64> = selection.iter().map(|&j| s.union_edge(j)).collect();
    let result = json!({"mode": "columns", "frequency_hz": frequency, "n": n,
        "union_size": s.union.len(), "total_solves": total, "selection_spec": spec,
        "selection": selection, "union_edge_of_row": union_edge_of_row, "residuals": residuals,
        "max_residual": max_residual, "factor": factor_record, "solve_batch_wall_s": solve_batch_wall_s,
        "setup_s": s.setup_s, "component_dims": s.component_dims, "axes_len": s.axes_len,
        "started_utc": started_utc, "finished_utc": utc_now(),
        "peak_working_set_bytes": peak_working_set()});
    write_json(
        out_dir
            .join("columns.json")
            .to_str()
            .unwrap_or("columns.json"),
        &result,
    );
    emit(
        &json!({"phase": "done", "out_dir": args[7], "max_residual": max_residual, "utc": utc_now()}),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("prepare") => mode_prepare(&args),
        Some("compare") => mode_compare(&args),
        Some("anchor") => mode_anchor(&args),
        Some("columns") => mode_columns(&args),
        _ => {
            eprintln!(
                "usage: copper_bank_columns prepare|compare|anchor|columns <scene.json> <settings.json|-> ..."
            );
            std::process::exit(64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_matches_reference() {
        let mut rng = SplitMix64(0);
        assert_eq!(rng.next(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(rng.next(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(rng.next(), 0x06c4_5d18_8009_454f);
    }

    #[test]
    fn select_all_draw_and_drive() {
        assert_eq!(select("all", 5).unwrap(), vec![0, 1, 2, 3, 4]);
        let a = select("draw:3:7", 10).unwrap();
        assert_eq!(a.len(), 3);
        assert!(a.windows(2).all(|w| w[0] < w[1]) && a.iter().all(|&x| x < 10));
        assert_eq!(a, select("draw:3:7", 10).unwrap());
        let d = select("drive+draw:4:7", 10).unwrap();
        assert_eq!((d.len(), d[0]), (4, 0));
        assert!(d.windows(2).all(|w| w[0] < w[1]));
        assert!(select("draw:0:1", 10).is_err());
        assert!(select("draw:11:1", 10).is_err());
        assert!(select("bogus", 10).is_err());
    }

    #[test]
    fn npy_header_is_aligned_and_round_trips() {
        let header = npy_header("<c8", &[3, 5]);
        assert_eq!(header.len() % 64, 0);
        assert!(header.starts_with(b"\x93NUMPY\x01\x00"));
        let text = String::from_utf8_lossy(&header);
        assert!(text.contains("'descr': '<c8'") && text.contains("'shape': (3, 5)"));
        assert!(text.ends_with('\n'));
        let mut bytes = header.clone();
        for i in 0..15 {
            bytes.extend_from_slice(&(i as f32).to_le_bytes());
            bytes.extend_from_slice(&(-(i as f32)).to_le_bytes());
        }
        assert_eq!(bytes.len(), header.len() + 3 * 5 * 8);
        let dir =
            std::env::temp_dir().join(format!("copper_bank_columns_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.npy");
        std::fs::write(&path, &bytes).unwrap();
        let (rows, cols, values) = read_npy_c8(path.to_str().unwrap()).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((rows, cols), (3, 5));
        assert_eq!(values[7], C64::new(7., -7.));
    }

    #[test]
    fn median_and_p90() {
        assert_eq!(median(&[3., 1., 2.]), 2.);
        assert_eq!(median(&[4., 1., 3., 2.]), 2.5);
        let v: Vec<f64> = (1..=10).map(f64::from).collect();
        assert_eq!(p90(&v), 9.);
    }

    #[test]
    fn utc_format() {
        assert_eq!(utc_text(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(utc_text_ms(1_700_000_000_123), "2023-11-14T22:13:20.123Z");
        assert_eq!(utc_text_ms(951_782_400_000), "2000-02-29T00:00:00.000Z");
    }
}
