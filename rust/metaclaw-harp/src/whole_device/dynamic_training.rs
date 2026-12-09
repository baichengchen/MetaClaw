//! Offline electric rank exchange from actual native Direct trajectories
//! (`whole_device_dynamic_repair.train_native_electric_exchange`).
//!
//! Every declared width gets a fresh scene plan and a fresh CPU FP64 Direct
//! trajectory ([`ScenePlan::prepare_forward_f64`] / `PreparedScene64::direct`,
//! the Rust port of the native FP64 evaluator). Electric snapshots at the
//! original stride are mapped to fixed coordinates and streamed into the
//! [`ElectricRankExchange`] (the protected old prefix plus POD of the changed
//! design fields; total electric order never grows). Each completed width
//! leaves its request (`case.json`), native spectra (`spectra.npz`), a worker
//! receipt, a POD checkpoint and the current candidate basis
//! (`electric_basis_candidate.npy`); `progress.json` and `result.json` record
//! every phase, as the original does.
//!
//! The result is an unqualified candidate: curl completion and independent
//! validation remain separate calls, and partial-width admission reads elapsed
//! time only, never response accuracy. Differences from the original:
//! process RSS is observed only through a caller-supplied probe (the crate has
//! no process API), only the CPU route exists (no CUDA graphs or Torch
//! allocator), and the POD checkpoint stores the candidate basis, singular
//! values and mandatory directions instead of the POD owner's private
//! locked/Q factors (resuming from a checkpoint exists in neither language).
use super::dynamic_repair::{DynamicPlan, ElectricRankExchange, continue_width, snapshot_stride};
use super::family_law::format_g;
use super::pod::{Limits as PodLimits, Record};
use super::training::port_gradient;
use super::width::WidthFamily;
use crate::copper_edit::C64;
use crate::copper_edit::persist::{NpyArray, write_npz};
use crate::copper_edit::sparse::cdiv;
use crate::scene::ScenePlan;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const SCHEMA: &str = "metaclaw.harp-electric-dynamic-rank-exchange/2";

/// Python exception class and message of a refusal or failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicError {
    pub kind: &'static str,
    pub message: String,
}

impl DynamicError {
    fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
    fn value(message: impl Into<String>) -> Self {
        Self::new("ValueError", message)
    }
    fn memory(message: impl Into<String>) -> Self {
        Self::new("MemoryError", message)
    }
    fn arithmetic(message: impl Into<String>) -> Self {
        Self::new("ArithmeticError", message)
    }
    fn io(error: impl std::fmt::Display) -> Self {
        Self::new("OSError", error.to_string())
    }
}

impl std::fmt::Display for DynamicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for DynamicError {}

/// The cavity's preparation ceilings, including offline work (`PreparationLimits`).
#[derive(Clone, Debug, PartialEq)]
pub struct PreparationLimits {
    pub seconds: f64,
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub storage_bytes: u64,
    pub snapshot_block: usize,
    pub rank_budgets: Vec<usize>,
}

impl Default for PreparationLimits {
    fn default() -> Self {
        Self {
            seconds: 180.,
            host_bytes: 8 << 30,
            device_bytes: 8 << 30,
            storage_bytes: 2 << 30,
            snapshot_block: 8,
            rank_budgets: vec![32, 64, 96, 128, 192, 256],
        }
    }
}

impl PreparationLimits {
    pub fn validated(self) -> Result<Self, DynamicError> {
        if !self.seconds.is_finite() || self.seconds <= 0. {
            return Err(DynamicError::value(
                "A finite positive preparation deadline is required",
            ));
        }
        if self.host_bytes == 0
            || self.device_bytes == 0
            || self.storage_bytes == 0
            || self.snapshot_block == 0
        {
            return Err(DynamicError::value("Preparation budgets must be positive"));
        }
        if self.rank_budgets.is_empty() || self.rank_budgets.iter().any(|&r| r < 2 || r % 2 != 0) {
            return Err(DynamicError::value(
                "Even total E/H rank budgets are required",
            ));
        }
        if self.rank_budgets.windows(2).any(|w| w[0] >= w[1]) {
            return Err(DynamicError::value(
                "Rank budgets must be unique and increasing",
            ));
        }
        Ok(self)
    }
    /// The original `dataclasses.asdict` record.
    pub fn to_json(&self) -> Value {
        json!({"seconds": self.seconds, "host_bytes": self.host_bytes, "device_bytes": self.device_bytes,
               "storage_bytes": self.storage_bytes, "snapshot_block": self.snapshot_block,
               "rank_budgets": self.rank_budgets})
    }
}

/// The parent reduced model's binding fields that the exchange checks.
#[derive(Clone, Debug)]
pub struct ParentModel {
    pub family_id: String,
    pub model_id: String,
    /// `metadata['electric_rank']`.
    pub electric_rank: Option<usize>,
    /// `metadata['reconstruction_basis']['electric']` (the `_basis_key` record).
    pub electric_binding: Value,
}

/// The native width family together with the request it varies (`family`).
pub struct ExchangeFamily<'a, 'b, 'm> {
    pub width: &'a WidthFamily<'b, 'm>,
    pub family_id: String,
    /// The family's base request (`scene`, `candidate`, `settings`).
    pub request: Value,
    /// Declared id of the moving dielectric insert.
    pub insert_id: String,
    /// Positive-terminal conductor bounds for the capacitive direction.
    pub positive_bounds: Vec<[f64; 6]>,
}

/// Cancellation, an optional enclosing-job guard and an optional process RSS probe.
pub struct Probes<'p> {
    pub cancel: &'p mut dyn FnMut() -> bool,
    pub guard: Option<&'p mut dyn FnMut() -> Result<(), DynamicError>>,
    pub rss_bytes: Option<&'p dyn Fn() -> Option<u64>>,
}

/// `whole_device_reconstruction._basis_key` of a row-major float64 n x k basis:
/// shape, dtype and the content digest the parent model records for its
/// electric columns (a product binding, not an audit).
pub fn basis_key(rows: &[f64], n: usize, k: usize) -> Result<Value, DynamicError> {
    if n.checked_mul(k) != Some(rows.len()) {
        return Err(DynamicError::value(
            "Offline basis must be a real float64 column matrix",
        ));
    }
    let mut digest = Sha256::new();
    digest.update(format!("(({n}, {k}), 'float64')").as_bytes());
    for chunk in rows.chunks(8192 * k.max(1)) {
        if chunk.iter().any(|x| !x.is_finite()) {
            return Err(DynamicError::value(
                "Offline basis contains nonfinite values",
            ));
        }
        for x in chunk {
            digest.update(x.to_le_bytes());
        }
    }
    Ok(json!({"shape": [n, k], "dtype": "float64", "content": format!("{:x}", digest.finalize())}))
}

/// `WidthFamily.case_at`: the base request with the insert's x faces at
/// `center -/+ width/2` (center of the declared insert), the width recorded in
/// the scene provenance and the candidate id naming the width.
pub fn width_request(
    request: &Value,
    insert_id: &str,
    width_mm: f64,
) -> Result<Value, DynamicError> {
    let mut out = request.clone();
    let dielectrics = out["scene"]["dielectrics"]
        .as_array_mut()
        .ok_or_else(|| DynamicError::value("Exactly one declared insert is required"))?;
    let mut found = dielectrics
        .iter_mut()
        .filter(|d| d["id"] == insert_id)
        .collect::<Vec<_>>();
    if found.len() != 1 {
        return Err(DynamicError::value(
            "Exactly one declared insert is required",
        ));
    }
    let insert = &mut found[0];
    let lo = insert["bounds_m"][0].as_f64().unwrap_or(f64::NAN);
    let hi = insert["bounds_m"][1].as_f64().unwrap_or(f64::NAN);
    let center = 0.5 * (lo + hi);
    insert["bounds_m"][0] = json!(center - width_mm * 0.0005);
    insert["bounds_m"][1] = json!(center + width_mm * 0.0005);
    if !out["scene"]["provenance"].is_object() {
        out["scene"]["provenance"] = json!({});
    }
    out["scene"]["provenance"]["insert_width_mm"] = json!(width_mm);
    if out["candidate"].is_object() {
        out["candidate"]["id"] = json!(format!("whole-device-width-{}", format_g(width_mm, 12)));
    }
    Ok(out)
}

fn durable(path: &Path, bytes: &[u8]) -> Result<(), DynamicError> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| DynamicError::io("durable path needs a file name"))?;
    let temporary = path.with_file_name(format!("{name}.partial"));
    let result = (|| -> std::io::Result<()> {
        let mut file = fs::File::create_new(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(DynamicError::io)
}

fn durable_json(path: &Path, value: &Value) -> Result<(), DynamicError> {
    let text = serde_json::to_string_pretty(value).map_err(DynamicError::io)?;
    // Unlike the npy writers, JSON receipts are rewritten in place each phase.
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("record.json");
    let temporary = path.with_file_name(format!("{name}.partial"));
    let result = (|| -> std::io::Result<()> {
        let mut file = fs::File::create(&temporary)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)
    })();
    result.map_err(DynamicError::io)
}

fn durable_npz(path: &Path, members: &[(String, NpyArray)]) -> Result<(), DynamicError> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| DynamicError::io("durable path needs a file name"))?;
    let temporary = path.with_file_name(format!("{name}.partial"));
    if temporary.exists() {
        return Err(DynamicError::io(format!(
            "{} already exists",
            temporary.display()
        )));
    }
    let result = write_npz(&temporary, members).and_then(|()| fs::rename(&temporary, path));
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(DynamicError::io)
}

fn used_bytes(root: &Path) -> u64 {
    fn walk(path: &Path) -> u64 {
        fs::read_dir(path).map_or(0, |entries| {
            entries
                .filter_map(Result::ok)
                .map(|entry| match entry.file_type() {
                    Ok(t) if t.is_dir() => walk(&entry.path()),
                    Ok(t) if t.is_file() => entry.metadata().map_or(0, |m| m.len()),
                    _ => 0,
                })
                .sum()
        })
    }
    walk(root)
}

fn record_json(record: &Record) -> Value {
    json!({"snapshots": record.snapshots, "rank": record.rank,
           "cumulative_input_energy": record.cumulative_input_energy,
           "cumulative_discarded_energy": record.cumulative_discarded_energy})
}

/// `PreparationGuard`, the enclosing guard, the RSS probe and the storage ceiling.
struct Run<'p> {
    root: PathBuf,
    started: Instant,
    limits: PreparationLimits,
    probes: Probes<'p>,
    peak_rss: Option<u64>,
    record: Value,
}

impl Run<'_> {
    fn check(&mut self, extra_storage: u64) -> Result<(), DynamicError> {
        if (self.probes.cancel)() {
            return Err(DynamicError::new(
                "InterruptedError",
                "Whole-device preparation cancelled",
            ));
        }
        if self.started.elapsed().as_secs_f64() > self.limits.seconds {
            return Err(DynamicError::new(
                "TimeoutError",
                "Whole-device preparation exhausted its declared time budget",
            ));
        }
        if let Some(guard) = self.probes.guard.as_mut() {
            guard()?;
        }
        if let Some(probe) = self.probes.rss_bytes
            && let Some(rss) = probe()
        {
            self.peak_rss = Some(self.peak_rss.map_or(rss, |p| p.max(rss)));
        }
        if self.peak_rss.is_some_and(|p| p > self.limits.host_bytes) {
            return Err(DynamicError::memory(
                "Observed dynamic-preparation RSS exceeds its budget",
            ));
        }
        if used_bytes(&self.root).saturating_add(extra_storage) > self.limits.storage_bytes {
            return Err(DynamicError::memory(
                "Preparation output/cache bytes exceed the declared storage ceiling",
            ));
        }
        Ok(())
    }
    fn progress(&mut self) -> Result<(), DynamicError> {
        self.record["elapsed_s"] = json!(self.started.elapsed().as_secs_f64());
        self.record["observed_peak_rss_bytes"] = json!(self.peak_rss);
        durable_json(&self.root.join("progress.json"), &self.record)
    }
    fn row(&mut self) -> &mut Value {
        let training = self.record["training"]
            .as_array_mut()
            .expect("training list");
        training.last_mut().expect("current width row")
    }
}

fn add_seconds(value: &mut Value, key: &str, seconds: f64) {
    let old = value[key].as_f64().unwrap_or(0.);
    value[key] = json!(old + seconds);
}

/// `np.allclose(actual, expected, rtol, atol)`.
fn allclose(actual: &[f64], expected: &[f64], rtol: f64, atol: f64) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() <= atol + rtol * b.abs())
}

/// `antenna_observables.observables` of one port over the frequency roster.
struct PortObservables {
    voltage: Vec<C64>,
    current: Vec<C64>,
    s11: Vec<C64>,
    impedance: Vec<C64>,
    incident: Vec<C64>,
    reflected: Vec<C64>,
    valid: Vec<bool>,
}

fn observables(v: &[C64], i: &[C64]) -> PortObservables {
    let z0: f64 = 50.;
    let zero = C64::new(0., 0.);
    let root = C64::new(2. * z0.sqrt(), 0.);
    let mut out = PortObservables {
        voltage: v.to_vec(),
        current: i.to_vec(),
        s11: Vec::with_capacity(v.len()),
        impedance: Vec::with_capacity(v.len()),
        incident: Vec::with_capacity(v.len()),
        reflected: Vec::with_capacity(v.len()),
        valid: Vec::with_capacity(v.len()),
    };
    for (&v, &i) in v.iter().zip(i) {
        let zi = C64::new(z0 * i.re, z0 * i.im);
        let scale = v.norm().max(zi.norm());
        let (vn, zn) = if scale > 0. {
            (cdiv(v, C64::new(scale, 0.)), cdiv(zi, C64::new(scale, 0.)))
        } else {
            (zero, zero)
        };
        let incident = vn + zn;
        let finite = v.re.is_finite() && v.im.is_finite() && i.re.is_finite() && i.im.is_finite();
        let valid = scale > 0. && incident.norm() > 0. && finite;
        out.s11.push(if valid {
            cdiv(vn - zn, incident)
        } else {
            C64::new(f64::NAN, 0.)
        });
        out.impedance.push(if v == zero && i == zero {
            C64::new(f64::NAN, 0.)
        } else if i != zero {
            cdiv(v, i)
        } else {
            C64::new(f64::INFINITY, 0.)
        });
        out.incident.push(cdiv(v + zi, root));
        out.reflected.push(cdiv(v - zi, root));
        out.valid.push(valid);
    }
    out
}

fn ratio(a: &[C64], b: &[C64]) -> Vec<C64> {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            if y.norm() > 0. {
                cdiv(*x, *y)
            } else {
                C64::new(f64::NAN, 0.)
            }
        })
        .collect()
}

/// Build an unqualified electric candidate from exact native Direct
/// trajectories (`train_native_electric_exchange`).
///
/// `old_basis` is the parent model's row-major float64 electric basis in the
/// exact native electric row order (`n x rank`). The parent must bind this
/// family and these actual columns. A shared guard can charge the enclosing
/// job; `limits` independently bounds this stage. Completed widths leave their
/// request, receipt, spectra and a checkpoint; on failure the last completed
/// candidate stays on disk, `result.json` records the failure and the error is
/// returned. Returns `(basis, rank, record)`; the basis is also
/// `electric_basis_candidate.npy` and every path in the record is relative.
#[allow(clippy::too_many_arguments)]
pub fn train_native_electric_exchange(
    family: &ExchangeFamily<'_, '_, '_>,
    old_basis: &[f64],
    rank: usize,
    output: &Path,
    plan: &DynamicPlan,
    limits: &PreparationLimits,
    parent: &ParentModel,
    probes: Probes<'_>,
) -> Result<(Vec<f64>, usize, Value), DynamicError> {
    let limits = limits.clone().validated()?;
    let plan = plan.clone().validated().map_err(DynamicError::value)?;
    if let Some(parent_dir) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent_dir).map_err(DynamicError::io)?;
    }
    fs::create_dir(output).map_err(DynamicError::io)?;
    let record = json!({
        "schema": SCHEMA, "status": "running", "family_id": family.family_id, "plan": plan.to_json(),
        "limits": limits.to_json(), "training_widths_mm": plan.training_widths_mm, "completed_widths_mm": [],
        "formerly_exposed_widths_are_not_holdouts": true, "duration_ns": plan.duration_ns,
        "frequency_band_hz": plan.frequency_band_hz, "native_precision": plan.precision, "device": "cpu",
        "physical_convergence": "unqualified", "response_accuracy": "unqualified", "online_model_published": false,
        "full_order_solves_are_offline": true,
        "projected_rank_selection": "fixed electric rank exchange; independent output validation required",
        "memory_coverage": "Caller-supplied process RSS probe (when given) and the conservative working-set estimate; an outer watchdog must cover the process tree",
        "native_executor": "metaclaw-harp CPU FP64 Direct (Rust port of the native FP64 evaluator)",
        "training": [], "phase": "admission"});
    let mut run = Run {
        root: output.to_path_buf(),
        started: Instant::now(),
        limits,
        probes,
        peak_rss: None,
        record,
    };
    run.progress()?;
    match exchange_body(&mut run, family, old_basis, rank, &plan, parent) {
        Ok((basis, k)) => Ok((basis, k, run.record)),
        Err(error) => {
            let completed = run.record["completed_widths_mm"]
                .as_array()
                .is_some_and(|a| !a.is_empty());
            let elapsed = run.started.elapsed().as_secs_f64();
            let record = &mut run.record;
            record["status"] = json!("failed_or_budget_limited");
            record["error_type"] = json!(error.kind);
            record["error"] = json!(error.message);
            record["elapsed_s"] = json!(elapsed);
            record["observed_peak_rss_bytes"] = json!(run.peak_rss);
            record["retained_completed_candidate"] = json!(completed);
            record["online_model_published"] = json!(false);
            let _ = durable_json(&run.root.join("result.json"), &run.record);
            Err(error)
        }
    }
}

fn exchange_body(
    run: &mut Run<'_>,
    family: &ExchangeFamily<'_, '_, '_>,
    old: &[f64],
    rank: usize,
    plan: &DynamicPlan,
    parent: &ParentModel,
) -> Result<(Vec<f64>, usize), DynamicError> {
    run.check(0)?;
    let d = family.width.descriptor();
    let ne = d.electric_indices().len();
    if rank == 0 || old.len() != ne * rank || old.iter().any(|x| !x.is_finite()) {
        return Err(DynamicError::value(
            "Basis must be float64 in the exact native electric row order",
        ));
    }
    if parent.family_id != family.family_id {
        return Err(DynamicError::value(
            "Parent model/native family binding mismatch",
        ));
    }
    if parent.electric_rank != Some(rank) {
        return Err(DynamicError::value(
            "Parent model/native electric rank binding mismatch",
        ));
    }
    let basis_bytes = (old.len() * 8) as u64;
    let estimate = 5 * basis_bytes
        + 8 * (ne as u64) * (run.limits.snapshot_block as u64) * 3
        + 128 * d.dimension() as u64;
    run.record["estimated_working_bytes"] = json!(estimate);
    if estimate > run.limits.host_bytes {
        return Err(DynamicError::memory(
            "Conservative dynamic working set exceeds the declared budget",
        ));
    }
    let checkpoint_capacity = (plan.training_widths_mm.len() as u64 + 2) * basis_bytes + (1 << 20);
    run.check(checkpoint_capacity)?;
    let key = basis_key(old, ne, rank)?;
    run.check(0)?;
    if !crate::metamaterial::py_eq(&parent.electric_binding, &key) {
        return Err(DynamicError::value(
            "Parent model/native electric basis binding mismatch",
        ));
    }
    run.record["parent_model_id"] = json!(parent.model_id);
    run.record["parent_basis_binding"] =
        json!("actual electric columns match parent model reconstruction binding");
    let dimension = d.dimension();
    let (mut mass, mut loss) = (vec![0.; dimension], vec![0.; dimension]);
    for &width in &plan.training_widths_mm {
        family
            .width
            .coefficients_into(width, &mut mass, &mut loss)
            .map_err(|_| {
                DynamicError::value("Width outside prepared interval; extrapolation prohibited")
            })?;
    }
    let workspace = usize::try_from(run.limits.host_bytes).unwrap_or(usize::MAX);
    let gradient = port_gradient(d, &family.positive_bounds, workspace, || false)
        .map_err(|e| DynamicError::value(format!("native capacitive direction refused: {e:?}")))?;
    let terminal = &d.terminal()[..ne];
    let mandatory: Vec<f64> = (0..ne).flat_map(|i| [terminal[i], gradient[i]]).collect();
    for c in 0..2 {
        if (0..ne).all(|i| mandatory[2 * i + c] == 0.) {
            return Err(DynamicError::value(
                "Actual native source and charge directions must both be nonzero",
            ));
        }
    }
    run.check(0)?;
    let pod_limits = PodLimits {
        maximum_workspace_bytes: workspace,
        maximum_block_columns: run.limits.snapshot_block,
        ..PodLimits::default()
    };
    let mut exchange = ElectricRankExchange::new(
        old,
        ne,
        rank,
        plan.correction_slots,
        &mandatory,
        2,
        pod_limits,
        || false,
    )
    .map_err(DynamicError::value)?;
    run.record["admission_and_pod_setup_s"] = json!(run.started.elapsed().as_secs_f64());
    run.progress()?;
    let mut basis: Option<(Vec<f64>, usize)> = None;
    let mut previous_width_cost: Option<f64> = None;
    let mut partial = false;
    let mut history: Vec<Value> = Vec::new();
    for (width_index, &width) in plan.training_widths_mm.iter().enumerate() {
        run.check(0)?;
        let remaining = run.limits.seconds - run.started.elapsed().as_secs_f64();
        if let Some(cost) = previous_width_cost
            && !continue_width(remaining, cost, plan)
        {
            run.record["next_width_admission"] = json!({"remaining_s": remaining, "previous_width_wall_s": cost,
                "finalization_reserve_s": plan.finalization_reserve_s,
                "skipped_widths_mm": plan.training_widths_mm[width_index..],
                "basis": "time-only admission; no response errors read"});
            if !plan.allow_partial_widths {
                return Err(DynamicError::new(
                    "TimeoutError",
                    "Next full native training width does not fit the declared allowance",
                ));
            }
            partial = true;
            break;
        }
        let begin = Instant::now();
        run.record["training"]
            .as_array_mut()
            .expect("training list")
            .push(json!({"width_mm": width, "status": "preparing", "phase": "case", "sampled_steps": [],
                         "propagation_wall_s": 0., "sample_copy_wall_s": 0., "basis_update_wall_s": 0.}));
        run.record["phase"] = json!("native_trajectory");
        run.progress()?;
        let outcome = run_width(run, family, &mut exchange, &mut history, width, plan, begin);
        if let Err(error) = outcome {
            let row = run.row();
            row["status"] = json!("failed_or_budget_limited");
            row["error_type"] = json!(error.kind);
            row["error"] = json!(error.message);
            return Err(error);
        }
        run.check(0)?;
        let t = Instant::now();
        let (candidate, k, receipt) = exchange
            .finish(|| false)
            .map_err(DynamicError::arithmetic)?;
        let owned = exchange.accumulator().owned_bytes() as u64;
        run.check((candidate.len() * 8) as u64 + owned + (1 << 20))?;
        let label = format_g(width, 6);
        let checkpoint = format!("pod-after-width-{label}.npz");
        let pod = exchange.accumulator().record();
        let mut widths_done: Vec<Value> = run.record["completed_widths_mm"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        widths_done.push(json!(width));
        let metadata = json!({"widths_mm": widths_done, "snapshots": pod.snapshots,
            "total_input_energy": pod.cumulative_input_energy, "discarded_energy": pod.cumulative_discarded_energy,
            "history": history, "capacity": rank, "retained_prefix": rank - plan.correction_slots,
            "mandatory_span": receipt["final_mandatory_direction_span_errors"],
            "family_id": family.family_id, "parent_model_id": parent.model_id,
            "stored_factors": "candidate basis, POD singular values and mandatory directions; the POD owner's locked/Q factors are not exposed",
            "status": "unqualified checkpoint; any resumed job needs explicit budget admission"});
        durable_npz(
            &run.root.join(&checkpoint),
            &[
                ("basis".into(), NpyArray::f64(&candidate, &[ne, k])),
                (
                    "singular_values".into(),
                    NpyArray::f64(
                        exchange.accumulator().singular_values(),
                        &[exchange.accumulator().singular_values().len()],
                    ),
                ),
                (
                    "mandatory_directions".into(),
                    NpyArray::f64(&mandatory, &[ne, 2]),
                ),
                ("metadata".into(), NpyArray::text(&metadata.to_string())),
            ],
        )?;
        let candidate_path = run.root.join("electric_basis_candidate.npy");
        let bytes = NpyArray::f64(&candidate, &[ne, k]).encode();
        durable(&candidate_path, &bytes)?;
        let complete = begin.elapsed().as_secs_f64();
        {
            let row = run.row();
            row["checkpoint_path"] = json!(checkpoint);
            row["candidate_checkpoint_wall_s"] = json!(t.elapsed().as_secs_f64());
            row["phase"] = json!("complete");
            row["complete_wall_s"] = json!(complete);
        }
        run.record["completed_widths_mm"]
            .as_array_mut()
            .expect("completed list")
            .push(json!(width));
        run.record["basis"] = receipt;
        run.record["basis_path"] = json!("electric_basis_candidate.npy");
        previous_width_cost = Some(complete);
        basis = Some((candidate, k));
        run.progress()?;
    }
    run.check(0)?;
    let (basis, k) =
        basis.ok_or_else(|| DynamicError::value("No actual dynamic snapshots were collected"))?;
    let persistent = used_bytes(&run.root);
    let elapsed = run.started.elapsed().as_secs_f64();
    let record = &mut run.record;
    record["status"] = json!(if partial {
        "partial_electric_candidate_prepared_unqualified"
    } else {
        "electric_candidate_prepared_unqualified"
    });
    record["partial_width_coverage"] = json!(partial);
    record["basis_bytes"] = json!(basis.len() * 8);
    record["elapsed_s"] = json!(elapsed);
    record["observed_peak_rss_bytes"] = json!(run.peak_rss);
    record["observed_torch_peak_reserved_bytes"] = Value::Null;
    record["observed_torch_peak_allocated_bytes"] = Value::Null;
    record["curl_completion_pending"] = json!(true);
    record["phase"] = json!("complete");
    record["online_model_published"] = json!(false);
    record["persistent_bytes_before_final_receipt"] = json!(persistent);
    durable_json(&run.root.join("result.json"), &run.record)?;
    Ok((basis, k))
}

fn run_width(
    run: &mut Run<'_>,
    family: &ExchangeFamily<'_, '_, '_>,
    exchange: &mut ElectricRankExchange,
    history: &mut Vec<Value>,
    width: f64,
    plan: &DynamicPlan,
    begin: Instant,
) -> Result<(), DynamicError> {
    let d = family.width.descriptor();
    let mut request = width_request(&family.request, &family.insert_id, width)?;
    let frequencies: Vec<f64> = request["scene"]["frequencies_hz"]
        .as_array()
        .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect())
        .unwrap_or_default();
    let band = plan.frequency_band_hz;
    if frequencies.is_empty()
        || frequencies
            .iter()
            .any(|f| !f.is_finite() || *f < band[0] || *f > band[1])
    {
        return Err(DynamicError::value(
            "Native output frequencies exceed the declared training band",
        ));
    }
    if !request["settings"].is_object() {
        request["settings"] = json!({});
    }
    request["settings"]["duration_ns"] = json!(plan.duration_ns);
    let candidate = request.get("candidate").filter(|c| !c.is_null()).cloned();
    let scene_plan = ScenePlan::from_request_unaligned(
        &request["scene"],
        candidate.as_ref(),
        &request["settings"],
    )
    .map_err(DynamicError::value)?;
    let dt = scene_plan.dt();
    if !dt.is_finite() || dt <= 0. {
        return Err(DynamicError::value(
            "Native timestep must be finite and positive",
        ));
    }
    let count = (plan.duration_ns * 1e-9 / dt).ceil() as usize;
    let authorized = scene_plan.effective_settings()["time_steps"]
        .as_u64()
        .unwrap_or(0) as usize;
    if count > authorized {
        return Err(DynamicError::value(
            "Training horizon exceeds the existing native step authorization",
        ));
    }
    let label = format_g(width, 6);
    let width_root = run.root.join(format!("training-width-{label}"));
    fs::create_dir(&width_root).map_err(DynamicError::io)?;
    let mut resource = scene_plan.resource().clone();
    resource["required_time_steps_per_forward"] = json!(count);
    resource["duration_ns"] = json!(plan.duration_ns);
    let case = json!({"scene": request["scene"], "candidate": candidate, "settings": request["settings"],
                      "resource": resource, "precision": plan.precision, "qualification_port_history": true});
    durable_json(&width_root.join("case.json"), &case)?;
    {
        let row = run.row();
        row["case_path"] = json!(format!("training-width-{label}/case.json"));
        row["dt_s"] = json!(dt);
        row["steps"] = json!(count);
        row["duration_s"] = json!(count as f64 * dt);
        row["native_precision"] = json!(plan.precision);
        row["phase"] = json!("evaluator_construction");
    }
    run.progress()?;
    let prepared = scene_plan
        .prepare_forward_f64(0)
        .map_err(DynamicError::value)?;
    let owned = usize::try_from(run.limits.host_bytes).unwrap_or(usize::MAX);
    let mut direct = prepared
        .direct(owned)
        .map_err(|e| DynamicError::memory(format!("native evaluator construction refused: {e}")))?;
    if prepared.dt != dt || prepared.pulse.len() != count {
        return Err(DynamicError::arithmetic(
            "Native mode or trajectory clock differs from the admitted plan",
        ));
    }
    let (actual_mass, actual_loss) = d
        .coefficients(&prepared.mesh, &prepared.indices, &prepared.g)
        .map_err(|_| {
            DynamicError::arithmetic(
                "Native compiled coefficients differ from the exact width family",
            )
        })?;
    let dimension = d.dimension();
    let (mut mass, mut loss) = (vec![0.; dimension], vec![0.; dimension]);
    family
        .width
        .coefficients_into(width, &mut mass, &mut loss)
        .map_err(|_| {
            DynamicError::value("Width outside prepared interval; extrapolation prohibited")
        })?;
    if !allclose(&actual_mass, &mass, 3e-14, 1e-15) || !allclose(&actual_loss, &loss, 3e-14, 1e-15)
    {
        return Err(DynamicError::arithmetic(
            "Native compiled coefficients differ from the exact width family",
        ));
    }
    let stride = snapshot_stride(plan, dt).map_err(DynamicError::value)?;
    let indices = d.electric_indices().to_vec();
    let reference = &d.reference_mesh().mass;
    let scale: Vec<f64> = indices
        .iter()
        .map(|&e| (reference[e] / prepared.mesh.mass[e]).sqrt())
        .collect();
    // CPU route: no CUDA graph is prewarmed, as for a CPU evaluator.
    let graphs: Vec<usize> = Vec::new();
    {
        let row = run.row();
        row["phase"] = json!("propagation");
        row["graph_counts"] = json!(graphs);
        row["stride"] = json!(stride);
        row["setup_wall_s"] = json!(begin.elapsed().as_secs_f64());
    }
    run.progress()?;
    let ne = indices.len();
    let block_size = run.limits.snapshot_block;
    let mut block: Vec<Vec<f64>> = Vec::with_capacity(block_size);
    let mut sampled: Vec<usize> = Vec::new();
    while direct.state().completed_steps < count {
        run.check(0)?;
        let t = Instant::now();
        let advance = stride.min(count - direct.state().completed_steps);
        direct
            .advance(advance, || false)
            .map_err(|e| DynamicError::arithmetic(format!("native Direct step failed: {e:?}")))?;
        add_seconds(run.row(), "propagation_wall_s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let state = direct.state();
        let snapshot: Vec<f64> = indices
            .iter()
            .zip(&scale)
            .map(|(&e, s)| state.e[e] * s)
            .collect();
        block.push(snapshot);
        let completed = state.completed_steps;
        sampled.push(completed);
        {
            let row = run.row();
            add_seconds(row, "sample_copy_wall_s", t.elapsed().as_secs_f64());
            row["sampled_steps"]
                .as_array_mut()
                .expect("sampled list")
                .push(json!(completed));
            row["completed_steps"] = json!(completed);
        }
        if block.len() == block_size || completed == count {
            run.check(0)?;
            let t = Instant::now();
            let columns = block.len();
            let values: Vec<f64> = (0..ne)
                .flat_map(|r| block.iter().map(move |column| column[r]))
                .collect();
            exchange
                .add(&values, columns, || false)
                .map_err(DynamicError::value)?;
            history.push(record_json(&exchange.accumulator().record()));
            add_seconds(run.row(), "basis_update_wall_s", t.elapsed().as_secs_f64());
            block.clear();
            run.check(0)?;
            run.progress()?;
        }
    }
    run.row()["phase"] = json!("output");
    let state = direct.state();
    let native_count = state.port[4];
    if native_count != count as f64 {
        return Err(DynamicError::arithmetic(
            "Native step counter differs from actual trajectory length",
        ));
    }
    if state.history.len() != count
        || state
            .history
            .iter()
            .zip(&prepared.pulse)
            .any(|(h, p)| h[2] != *p)
    {
        return Err(DynamicError::arithmetic(
            "Observed native excitation differs from compiled source samples",
        ));
    }
    let nf = prepared.frequencies.len();
    if prepared.frequencies != frequencies || state.port_dft.len() != 3 * nf {
        return Err(DynamicError::arithmetic(
            "Native frequency roster or finite S11 admission failed",
        ));
    }
    let take = |offset: usize| -> Vec<C64> {
        (0..nf)
            .map(|f| {
                let z = state.port_dft[3 * f + offset];
                C64::new(z.re, z.im)
            })
            .collect()
    };
    let (v, i, source) = (take(0), take(1), take(2));
    let port = observables(&v, &i);
    if port
        .s11
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(DynamicError::arithmetic(
            "Native frequency roster or finite S11 admission failed",
        ));
    }
    let history_flat: Vec<f64> = state.history.iter().flatten().copied().collect();
    let times: Vec<f64> = (0..count).map(|n| (n as f64 + 0.5) * dt).collect();
    let snapshot_times: Vec<f64> = sampled.iter().map(|&n| n as f64 * dt).collect();
    let members: Vec<(String, NpyArray)> = vec![
        ("voltage".into(), NpyArray::c128(&port.voltage, &[nf])),
        ("current".into(), NpyArray::c128(&port.current, &[nf])),
        ("s11".into(), NpyArray::c128(&port.s11, &[nf])),
        (
            "impedance_ohm".into(),
            NpyArray::c128(&port.impedance, &[nf]),
        ),
        (
            "incident_wave".into(),
            NpyArray::c128(&port.incident, &[nf]),
        ),
        (
            "reflected_wave".into(),
            NpyArray::c128(&port.reflected, &[nf]),
        ),
        (
            "excitation_valid".into(),
            NpyArray::bools(&port.valid, &[nf]),
        ),
        (
            "frequencies_hz".into(),
            NpyArray::f64(&prepared.frequencies, &[nf]),
        ),
        ("source_voltage".into(), NpyArray::c128(&source, &[nf])),
        (
            "normalized_voltage".into(),
            NpyArray::c128(&ratio(&v, &source), &[nf]),
        ),
        (
            "normalized_current".into(),
            NpyArray::c128(&ratio(&i, &source), &[nf]),
        ),
        (
            "port_history".into(),
            NpyArray::f64(&history_flat, &[count, 3]),
        ),
        (
            "port_sample_times_s".into(),
            NpyArray::f64(&times, &[count]),
        ),
        (
            "source_samples".into(),
            NpyArray::f64(&prepared.pulse, &[count]),
        ),
        (
            "sampled_steps".into(),
            NpyArray::i64(&sampled, &[sampled.len()]),
        ),
        (
            "electric_snapshot_times_s".into(),
            NpyArray::f64(&snapshot_times, &[sampled.len()]),
        ),
    ];
    let spectra_bytes: u64 = members.iter().map(|(_, a)| a.nbytes() as u64).sum();
    run.check(spectra_bytes + (1 << 16))?;
    durable_npz(&width_root.join("spectra.npz"), &members)?;
    durable_json(
        &width_root.join("worker-result.json"),
        &json!({"status": "native_trajectory_complete",
                "actual": {"dt_s": dt, "steps": count, "precision": plan.precision, "executed_mode": "direct"},
                "family_id": family.family_id, "width_mm": width, "physical_convergence": "unqualified",
                "native_preparation": {"native_identity": "metaclaw-harp float64::executor::Direct",
                                       "actual_native_cpu_threads": 1},
                "imported_evaluator_source": module_path!()}),
    )?;
    {
        let row = run.row();
        row["status"] = json!("native_trajectory_complete");
        row["phase"] = json!("checkpoint");
        row["snapshot_count"] = json!(sampled.len());
        row["native_step_count"] = json!(count);
        row["field_clock"] = json!("E at completed_step*dt; no magnetic snapshots");
        row["port_clock"] = json!("(n+1/2)*dt");
        row["spectrum_path"] = json!(format!("training-width-{label}/spectra.npz"));
        row["full_state_harmonic_solve"] = json!(false);
    }
    run.progress()?;
    Ok(())
}
