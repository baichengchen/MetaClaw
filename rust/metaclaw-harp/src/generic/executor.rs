//! Native HARP experiments with actual region maps and bounded checkpoints
//! (`executor.py`).
//!
//! `prepare` builds the requested representation (direct, implicit-local
//! hybrid, reduced response, or the measured adaptive choice), binds
//! exact-workload qualification evidence, and `run_passive` advances bounded
//! chunks with cancellation at chunk boundaries, monitor DFT/history, final
//! physical fields and immutable checkpoints. CUDA execution is not ported
//! (`execution.device == "cuda"` is refused). Host RSS sampling has no
//! portable std API, so the RSS fields are `null` (Python reports `None`
//! when `psutil` is absent). Checkpoint records are JSON next to an `.npz`
//! with NumPy member names.
use super::compiler::{CompiledStudy, default_local_indices, source_pulses};
use super::contract::{
    self, BACKEND_ID, CHECKPOINT_SCHEMA, IMPLEMENTATION_REVISION, MODES, RESULT_SCHEMA,
};
use super::embedding::{ReducedHybridStepper, ReductionOptions, prepare_reduced_hybrid};
use super::error::{GenericError, GenericResult};
use super::interface::{HybridOptions, HybridStepper};
use super::kernel::Pulse;
use super::memory::plan_case_memory;
use super::mesh::YeeMesh;
use super::native::{DirectStepper, PulseArray};
use super::npz::{self, Array};
use super::observations::{ObservationState, Spectral};
use super::planner::{MeasuredRepresentation, Selection, median, select_representation};
use super::qualification::{QualificationFailure, WorkloadQualification, qualify_workload};
use super::state::YeeState;
use super::stepper::Stepper;
use super::store::{EvidenceStore, implementation_identity, timestamp};
use crate::local_coupling::scalar::Real;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub const ADAPTIVE_COST_MODEL_REVISION: &str = "harp-adaptive-remaining-cost/4";
pub const POINTER_SCHEMA: &str = "metahz.harp-checkpoint-pointer/1";

/// `PreparedStudy`.
#[derive(Clone, Debug)]
pub struct PreparedStudy<T> {
    pub compiled: CompiledStudy<T>,
    pub stepper: Stepper<T>,
    pub requested_mode: String,
    pub selected_mode: String,
    pub prepare_seconds: f64,
    pub decision_log: Vec<Value>,
    pub calibration_seconds: f64,
    pub qualification: Option<WorkloadQualification>,
    pub internal_calibration: bool,
    pub qualification_seconds: f64,
    pub changed_design: Option<Value>,
    pub qualification_evidence: Option<Value>,
}

impl<T: Real> PreparedStudy<T> {
    fn internal(compiled: CompiledStudy<T>, stepper: Stepper<T>, mode: &str) -> Self {
        Self {
            compiled,
            stepper,
            requested_mode: mode.into(),
            selected_mode: mode.into(),
            prepare_seconds: 0.,
            decision_log: Vec::new(),
            calibration_seconds: 0.,
            qualification: None,
            internal_calibration: true,
            qualification_seconds: 0.,
            changed_design: None,
            qualification_evidence: None,
        }
    }
}

/// Physical final fields in field precision; `lanes` columns per state.
#[derive(Clone, Debug, PartialEq)]
pub struct FinalFields<T> {
    pub electric_v_m: Vec<T>,
    pub magnetic_a_m: Vec<T>,
    pub lanes: usize,
}

/// `_reconstruct_final_fields`.
pub fn reconstruct_final_fields<T: Real>(mesh: &YeeMesh, state: &YeeState<T>) -> FinalFields<T> {
    let (e, h) = mesh.physical_fields(&state.e, &state.h, state.lanes);
    FinalFields {
        electric_v_m: e,
        magnetic_a_m: h,
        lanes: state.lanes,
    }
}

/// `run_passive` output: the scalar/metadata record plus typed arrays.
#[derive(Clone, Debug)]
pub struct PassiveResult<T> {
    pub record: Map<String, Value>,
    pub final_fields: Option<FinalFields<T>>,
    /// Monitor DFT, interleaved `(re, im)` in `(f, m, lane)` order.
    pub monitor_dft: Vec<T>,
    pub monitor_shape: [usize; 3],
    pub monitor_history: Option<Vec<T>>,
    pub initial_energy_j: Vec<f64>,
    pub final_energy_j: Vec<f64>,
}

impl<T: Real> PassiveResult<T> {
    pub fn status(&self) -> &str {
        self.record["status"].as_str().unwrap_or_default()
    }
    pub fn timestep_count(&self) -> usize {
        self.record["timestep_count"].as_u64().unwrap_or(0) as usize
    }
    pub fn checkpoint(&self) -> Option<PathBuf> {
        self.record["checkpoint"].as_str().map(PathBuf::from)
    }
}

/// Persisted evidence when valid, otherwise execute and persist (`_qualification`).
fn qualification_with_store<T: Real>(
    compiled: &CompiledStudy<T>,
    stepper: &mut Stepper<T>,
    mode: &str,
) -> Result<(WorkloadQualification, Value), QualificationFailure> {
    let execution = &compiled.case["execution"];
    let mut receipt = json!({"source": "executed", "lookup_seconds": 0., "validation_seconds": 0.,
                             "persisted": false, "entry": null, "reason": null});
    let mut store = None;
    let mut identity = Value::Null;
    if execution
        .get("evidence_reuse")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        let s = EvidenceStore::new(
            execution
                .get("evidence_store")
                .and_then(Value::as_str)
                .map(Path::new),
        );
        identity = implementation_identity(stepper, compiled);
        let started = Instant::now();
        let (found, lookup) = s.lookup(compiled, stepper, mode, &identity);
        if let (Some(o), Some(l)) = (receipt.as_object_mut(), lookup.as_object()) {
            for (k, v) in l {
                o.insert(k.clone(), v.clone());
            }
        }
        receipt["lookup_seconds"] = json!(started.elapsed().as_secs_f64());
        if let Some(found) = found {
            receipt["source"] = json!("persisted");
            return Ok((found, receipt));
        }
        store = Some(s);
    }
    let qualification = match qualify_workload(compiled, stepper, mode) {
        Ok(q) => q,
        Err((error, record)) => {
            if let (Some(s), Some(r)) = (&store, &record) {
                let _ = s.save_failed(r, compiled, stepper, mode, &identity);
            }
            return Err((error, record));
        }
    };
    if let Some(s) = &store {
        let saved = s.save(&qualification, compiled, stepper, mode, &identity);
        if let (Some(o), Some(l)) = (receipt.as_object_mut(), saved.as_object()) {
            for (k, v) in l {
                o.insert(k.clone(), v.clone());
            }
        }
    }
    Ok((qualification, receipt))
}

fn plain<E>(e: (GenericError, E)) -> GenericError {
    e.0
}

fn refuse_cuda(case: &Value) -> GenericResult<()> {
    if case["execution"]["device"] == json!("cuda") {
        return Err(GenericError::value(
            "CUDA execution is not ported to the Rust generic route; use execution.device=cpu",
        ));
    }
    Ok(())
}

fn local_partition<T: Real>(compiled: &CompiledStudy<T>) -> GenericResult<Vec<usize>> {
    let declared = contract::index_list(&compiled.case, "implicit_e_indices");
    if declared.is_empty() {
        default_local_indices(&compiled.mesh)
    } else {
        Ok(declared)
    }
}

fn reduced_patterns<T: Real>(compiled: &CompiledStudy<T>) -> GenericResult<(&[T], usize)> {
    if !compiled.state.is_zero() {
        return Err(GenericError::value(
            "Reduced response currently admits zero initial state only",
        ));
    }
    Ok((&compiled.source_patterns, compiled.lanes()))
}

/// `prepare(compiled, mode)`.
pub fn prepare<T: Real>(
    mut compiled: CompiledStudy<T>,
    mode: &str,
) -> GenericResult<PreparedStudy<T>> {
    if !MODES.contains(&mode) {
        return Err(GenericError::value("Unknown HARP numerical mode"));
    }
    let started = Instant::now();
    let dt = compiled.dt_s();
    compiled.memory_plan = Some(plan_case_memory(&compiled.case, mode, "csr")?);
    let mut indices = Vec::new();
    let mut partition_error = None;
    if mode != "direct" {
        match local_partition(&compiled) {
            Ok(i) => indices = i,
            Err(e) if mode == "adaptive" => partition_error = Some(e.message().to_string()),
            Err(e) => return Err(e),
        }
    }
    if compiled.case["execution"]["device"] == json!("cuda") && mode != "direct" {
        return Err(GenericError::value(
            "CUDA currently qualified for direct only; hybrid/adaptive require CPU",
        ));
    }
    refuse_cuda(&compiled.case)?;
    let mut decisions = Vec::new();
    let mut calibration = 0.;
    let mut selected = mode.to_string();
    let mut candidate_qualification = None;
    let mesh = Arc::clone(&compiled.mesh);
    let mut stepper = match mode {
        "direct" => Stepper::Direct(DirectStepper::new(mesh, dt)?),
        "hybrid" => Stepper::Hybrid(Box::new(HybridStepper::new(
            mesh,
            dt,
            &indices,
            HybridOptions::default(),
        )?)),
        "hybrid_response" => {
            let steps = compiled.steps();
            let patterns = reduced_patterns(&compiled)?;
            let options = ReductionOptions {
                validation_steps: steps.max(192),
                ..ReductionOptions::default()
            };
            let (reduced, proof) =
                prepare_reduced_hybrid(mesh, dt, &indices, Some(patterns), options)
                    .map_err(plain)?;
            decisions.push(proof);
            Stepper::Reduced(Box::new(reduced))
        }
        _ => {
            let outcome = adaptive(&compiled, &indices, partition_error)?;
            selected = outcome.selected;
            decisions = outcome.decisions;
            calibration = outcome.calibration_seconds;
            candidate_qualification = Some(outcome.qualification);
            outcome.stepper
        }
    };
    let qualification_started = Instant::now();
    let (qualification, evidence) = match candidate_qualification {
        Some(q) => (q, json!({"source": "adaptive_candidate"})),
        None => qualification_with_store(&compiled, &mut stepper, &selected).map_err(plain)?,
    };
    qualification.assert_covers(&compiled, &stepper, &selected)?;
    let qualification_seconds = qualification_started.elapsed().as_secs_f64();
    Ok(PreparedStudy {
        compiled,
        stepper,
        requested_mode: mode.into(),
        selected_mode: selected,
        prepare_seconds: started.elapsed().as_secs_f64(),
        decision_log: decisions,
        calibration_seconds: calibration,
        qualification: Some(qualification),
        internal_calibration: false,
        qualification_seconds,
        changed_design: None,
        qualification_evidence: Some(evidence),
    })
}

/// `prepare_changed`: changed-design preparation reusing execution resources,
/// never accuracy evidence (direct only; the CPU operator is rebuilt).
pub fn prepare_changed<T: Real>(
    prepared: &PreparedStudy<T>,
    mut compiled: CompiledStudy<T>,
) -> GenericResult<PreparedStudy<T>> {
    let started = Instant::now();
    if prepared.selected_mode != "direct" || prepared.requested_mode != "direct" {
        return Err(GenericError::value(
            "Changed-design reuse is implemented for the direct representation only",
        ));
    }
    let (now, before) = (
        &compiled.case["execution"],
        &prepared.compiled.case["execution"],
    );
    if now["device"] != before["device"] || now["precision"] != before["precision"] {
        return Err(GenericError::value(
            "Changed-design reuse requires the same device and precision; prepare a new study",
        ));
    }
    compiled.memory_plan = Some(plan_case_memory(&compiled.case, "direct", "csr")?);
    refuse_cuda(&compiled.case)?;
    let update_started = Instant::now();
    let mut stepper = Stepper::Direct(DirectStepper::new(
        Arc::clone(&compiled.mesh),
        compiled.dt_s(),
    )?);
    let operator_seconds = update_started.elapsed().as_secs_f64();
    let qualification_started = Instant::now();
    let (qualification, evidence) =
        qualification_with_store(&compiled, &mut stepper, "direct").map_err(plain)?;
    qualification.assert_covers(&compiled, &stepper, "direct")?;
    let qualification_seconds = qualification_started.elapsed().as_secs_f64();
    let receipt = json!({
        "execution_structure_reused": false, "accuracy_evidence_reused": false, "graphs_retained": 0,
        "reason": "CPU direct operator is rebuilt for a changed design",
        "operator_update_seconds": operator_seconds, "requalification_seconds": qualification_seconds,
        "requalification_evidence_source": evidence.get("source").cloned().unwrap_or(Value::Null),
        "scope": "Execution-resource reuse and fresh workload accuracy evidence are separate decisions; every changed operator is requalified, by persisted exact-input evidence when valid or by executing the reference"
    });
    Ok(PreparedStudy {
        compiled,
        stepper,
        requested_mode: "direct".into(),
        selected_mode: "direct".into(),
        prepare_seconds: started.elapsed().as_secs_f64(),
        decision_log: Vec::new(),
        calibration_seconds: 0.,
        qualification: Some(qualification),
        internal_calibration: false,
        qualification_seconds,
        changed_design: Some(receipt),
        qualification_evidence: Some(evidence),
    })
}

struct AdaptiveOutcome<T> {
    stepper: Stepper<T>,
    selected: String,
    decisions: Vec<Value>,
    calibration_seconds: f64,
    qualification: WorkloadQualification,
}

/// Deterministic Gaussian samples for unexcited calibration states
/// (splitmix64 + Box-Muller). The Python owner draws PCG64 normals; these
/// states only time the loop and screen energy growth, never accuracy.
fn calibration_normals(seed: u64, count: usize) -> Vec<f64> {
    let mut x = seed;
    let mut next = || {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..count)
        .map(|_| {
            let (u, v) = (next().max(f64::MIN_POSITIVE), next());
            (-2. * u.ln()).sqrt() * (2. * core::f64::consts::PI * v).cos()
        })
        .collect()
}

/// `_adaptive`: measured disjoint calibration through the actual
/// `run_passive` path, then the deterministic planner (remaining-cost).
fn adaptive<T: Real>(
    compiled: &CompiledStudy<T>,
    indices: &[usize],
    partition_error: Option<String>,
) -> GenericResult<AdaptiveOutcome<T>> {
    let case = &compiled.case;
    let mesh = Arc::clone(&compiled.mesh);
    let dt = compiled.dt_s();
    let started_all = Instant::now();
    let names = [
        ("direct", "explicit_bulk"),
        ("hybrid", "implicit_local"),
        ("hybrid_response", "reduced_response"),
    ];
    let steps = compiled.steps();
    let lanes = compiled.lanes();
    let calibration_steps = steps.min(256);
    let mut candidates: BTreeMap<String, (Stepper<T>, WorkloadQualification)> = BTreeMap::new();
    let mut measurements = Vec::new();
    let mut rejections = Vec::new();
    let mut execution_samples: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for (name, representation) in names {
        let started = Instant::now();
        let mut proof: Option<Value> = None;
        let attempt = (|| -> Result<(Stepper<T>, WorkloadQualification, f64), (GenericError, Option<Value>)> {
            if name != "direct"
                && let Some(e) = &partition_error
            {
                return Err((GenericError::value(e.clone()), None));
            }
            let mut solver = match name {
                "direct" => Stepper::Direct(DirectStepper::new(Arc::clone(&mesh), dt).map_err(|e| (e, None))?),
                "hybrid" => Stepper::Hybrid(Box::new(
                    HybridStepper::new(Arc::clone(&mesh), dt, indices, HybridOptions::default()).map_err(|e| (e, None))?,
                )),
                _ => {
                    if !compiled.state.is_zero() {
                        return Err((GenericError::value("nonzero_initial_state_not_qualified"), None));
                    }
                    let options = ReductionOptions {
                        validation_steps: steps.max(192),
                        ..ReductionOptions::default()
                    };
                    let (reduced, p) = prepare_reduced_hybrid(
                        Arc::clone(&mesh),
                        dt,
                        indices,
                        Some((&compiled.source_patterns, lanes)),
                        options,
                    )?;
                    proof = Some(p);
                    Stepper::Reduced(Box::new(reduced))
                }
            };
            let qualification_started = Instant::now();
            let qualification = qualify_workload(compiled, &mut solver, name)?;
            Ok((solver, qualification, qualification_started.elapsed().as_secs_f64()))
        })();
        let (mut solver, qualification, validation_seconds) = match attempt {
            Ok(v) => v,
            Err((error, evidence)) => {
                if matches!(error, GenericError::Value(_) | GenericError::Memory(_)) {
                    rejections.push(json!({"mode": name, "admitted": false, "reason": error.message(),
                        "measured_admission_seconds": started.elapsed().as_secs_f64(), "evidence": evidence}));
                    continue;
                }
                return Err(error);
            }
        };
        let prep = started.elapsed().as_secs_f64();
        let mut samples = Vec::new();
        let mut reconstructions = Vec::new();
        let mut growth: Vec<f64> = Vec::new();
        let mut executions = Vec::new();
        for sample_id in 0..3u64 {
            let mut state = solver.zero_state(lanes)?;
            let mut calibration_case = Map::new();
            for (k, v) in case.as_object().into_iter().flatten() {
                if !["id", "steps", "waveform", "initialization"].contains(&k.as_str()) {
                    calibration_case.insert(k.clone(), v.clone());
                }
            }
            let calibration_id = format!("harp-calibration-18731-{sample_id}");
            calibration_case.insert("id".into(), json!(calibration_id));
            calibration_case.insert("steps".into(), json!(calibration_steps));
            calibration_case.insert("initialization".into(), json!({"kind": "zero"}));
            if let Some(e) = calibration_case
                .get_mut("execution")
                .and_then(Value::as_object_mut)
            {
                e.insert("output_format".into(), json!("none"));
                e.insert("record_history".into(), json!(false));
            }
            let (pulse, patterns) = if compiled.patterns_nonzero() {
                calibration_case.insert(
                    "waveform".into(),
                    json!({"kind": "gaussian", "center_s": (8. + sample_id as f64) * dt, "width_s": 4. * dt}),
                );
                if let Some(sources) = calibration_case
                    .get_mut("sources")
                    .and_then(Value::as_array_mut)
                {
                    for s in sources {
                        if let Some(o) = s.as_object_mut() {
                            o.remove("waveform");
                        }
                    }
                }
                let times: Vec<f64> = (0..calibration_steps)
                    .map(|k| (k as f64 + 0.5) * dt)
                    .collect();
                let (values, stride) =
                    source_pulses(&Value::Object(calibration_case.clone()), &times);
                (
                    PulseArray {
                        values: values.into_iter().map(T::from_f64).collect(),
                        stride,
                    },
                    compiled.source_patterns.clone(),
                )
            } else {
                state.e = calibration_normals(18731 + sample_id, state.e.len())
                    .into_iter()
                    .map(|v| T::from_f64(v * 1e-12))
                    .collect();
                (
                    PulseArray::shared(vec![T::ZERO; calibration_steps]),
                    vec![T::ZERO; state.e.len()],
                )
            };
            let calibration = CompiledStudy {
                case: Value::Object(calibration_case),
                mesh: Arc::clone(&mesh),
                state,
                source_patterns: patterns,
                pulse,
                memory_plan: None,
            };
            let unexcited = !calibration.patterns_nonzero();
            let mut prepared = PreparedStudy::internal(calibration, solver, name);
            let t = Instant::now();
            let observed = run_passive(&mut prepared, RunOptions::default())?;
            let elapsed = t.elapsed().as_secs_f64();
            solver = prepared.stepper;
            let propagation = observed.record["propagate_seconds"].as_f64().unwrap_or(0.);
            let reconstruction = observed.record["field_reconstruction_seconds"]
                .as_f64()
                .unwrap_or(0.);
            let control = (elapsed - propagation - reconstruction).max(0.);
            let prediction = propagation / calibration_steps as f64 * steps as f64 + control;
            samples.push(prediction);
            reconstructions.push(reconstruction);
            executions.push(json!({"calibration_case_id": calibration_id, "steps": calibration_steps,
                "propagation_seconds": propagation, "control_seconds": control, "reconstruction_seconds": reconstruction,
                "complete_run_seconds": elapsed, "predicted_candidate_without_reconstruction_seconds": prediction,
                "source_count": observed.record["actual_source_count"],
                "monitor_count": contract::index_list(case, "monitor_e_indices").len(),
                "frequency_count": contract::f64_list(case, "frequencies_hz").len()}));
            if unexcited {
                growth.push(
                    observed
                        .initial_energy_j
                        .iter()
                        .zip(&observed.final_energy_j)
                        .map(|(b, a)| (a - b) / b.abs().max(1e-40))
                        .fold(f64::NEG_INFINITY, f64::max),
                );
            }
        }
        let growth_gate = 1e-8f64.max(256. * T::EPSILON.to_f64());
        let worst = growth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !growth.is_empty() && worst > growth_gate {
            rejections.push(
                json!({"mode": name, "admitted": false, "reason": "calibration_energy_growth",
                                   "measured_growth": worst, "growth_gate": growth_gate}),
            );
            continue;
        }
        let metadata = solver.preparation().clone();
        let nbytes = plan_case_memory(case, name, "csr")?["host_peak_bytes"]
            .as_u64()
            .unwrap_or(0);
        let validation = validation_seconds
            + proof
                .as_ref()
                .and_then(|p| p["validation_seconds"].as_f64())
                .unwrap_or(0.);
        let prep = (prep - validation).max(0.);
        let reconstruction_started = Instant::now();
        let output_format = case["execution"]["output_format"]
            .as_str()
            .unwrap_or("arrays");
        if output_format != "none" {
            let conversion = reconstruct_final_fields(&mesh, &compiled.state.clone());
            if output_format == "json" {
                let _ = json!(
                    conversion
                        .electric_v_m
                        .iter()
                        .map(|x| x.to_f64())
                        .collect::<Vec<_>>()
                );
                let _ = json!(
                    conversion
                        .magnetic_a_m
                        .iter()
                        .map(|x| x.to_f64())
                        .collect::<Vec<_>>()
                );
            }
        }
        let reconstruction_cost = reconstruction_started.elapsed().as_secs_f64();
        measurements.push(
            MeasuredRepresentation {
                mode: representation.into(),
                qualified: true,
                prepare_seconds: prep,
                validate_seconds: validation,
                calibration_seconds: executions.iter().fold(0., |a, r| {
                    a + r["complete_run_seconds"].as_f64().unwrap_or(0.)
                }),
                candidate_seconds: samples,
                invalidation_seconds: prep + validation,
                reconstruction_seconds: reconstruction_cost,
                memory_bytes: nbytes,
                state_count: if name == "direct" {
                    mesh.ne()
                } else {
                    indices.len()
                },
                interface_count: metadata
                    .get("interface_magnetic_dimension")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
                rank: if name == "hybrid_response" {
                    metadata
                        .get("local_factor_dimension")
                        .and_then(Value::as_u64)
                        .map(|r| r as usize)
                } else {
                    None
                },
                calibration_case_ids: (0..3)
                    .map(|i| format!("harp-calibration-18731-{i}"))
                    .collect(),
                rejection_reason: None,
                error: proof
                    .as_ref()
                    .and_then(|p| p["max_complex_S_absolute_error"].as_f64()),
            }
            .validated()?,
        );
        candidates.insert(representation.into(), (solver, qualification));
        execution_samples.insert(representation.into(), executions);
    }
    let expected_reuses = case
        .get("expected_reuses")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    let holdout = vec![case["id"].as_str().unwrap_or_default().to_string()];
    let retained = compiled
        .memory_plan
        .as_ref()
        .and_then(|p| p["host_peak_bytes"].as_u64())
        .unwrap_or(0);
    let frozen = select_representation(
        "whole_coupled_workload",
        &measurements,
        &Selection {
            expected_reuses,
            memory_limit_bytes: 8 * 1024 * 1024 * 1024,
            expected_invalidations: 0.,
            reconstruction_count: expected_reuses,
            holdout_case_ids: &holdout,
            hysteresis_fraction: 0.05,
            unpaid_seconds: Some(measurements.iter().map(|m| (m.mode.clone(), 0.)).collect()),
            retained_memory_bytes: Some(retained),
        },
    )?;
    let selected = names
        .iter()
        .find(|(_, r)| *r == frozen.representation)
        .map(|(n, _)| n.to_string())
        .unwrap_or_default();
    let mut decision = frozen.to_dict();
    if let Some(rows) = decision["decision_log"].as_array_mut() {
        for row in rows {
            let mode = row["mode"].as_str().unwrap_or_default().to_string();
            let samples = execution_samples.get(&mode).cloned().unwrap_or_default();
            row["reconstruction_samples_seconds"] = json!(
                samples
                    .iter()
                    .map(|s| s["reconstruction_seconds"].clone())
                    .collect::<Vec<_>>()
            );
            row["execution_calibration_samples"] = json!(samples);
        }
    }
    let sunk = started_all.elapsed().as_secs_f64();
    let selected_measurement = measurements
        .iter()
        .find(|m| m.mode == frozen.representation)
        .ok_or_else(|| GenericError::value("selected representation lacks its measurement"))?;
    let mut ordered = execution_samples
        .get(&frozen.representation)
        .cloned()
        .unwrap_or_default();
    ordered.sort_by(|a, b| {
        let key = "predicted_candidate_without_reconstruction_seconds";
        a[key]
            .as_f64()
            .unwrap_or(0.)
            .total_cmp(&b[key].as_f64().unwrap_or(0.))
    });
    let middle = ordered.get(1).cloned().unwrap_or(Value::Null);
    let reuses = expected_reuses as f64;
    let predicted_propagation = middle["propagation_seconds"].as_f64().unwrap_or(0.)
        / calibration_steps as f64
        * steps as f64
        * reuses;
    let predicted_control = middle["control_seconds"].as_f64().unwrap_or(0.) * reuses;
    let predicted_candidate = median(&selected_measurement.candidate_seconds) * reuses;
    let predicted_reconstruction = selected_measurement.reconstruction_seconds * reuses;
    if let Some(d) = decision.as_object_mut() {
        for (k, v) in [
            ("cost_model_revision", json!(ADAPTIVE_COST_MODEL_REVISION)),
            (
                "candidate_cost_scope",
                json!(
                    "Actual run_passive on independent calibration states, including mixed-clock sources, DFT, RSS, control and final output; only propagation scales beyond the bounded calibration horizon"
                ),
            ),
            (
                "reconstruction_scope",
                json!(
                    "One separate requested-format conversion measurement on an unpropagated state; no full-field output materialization in calibration runs; excludes artifact export"
                ),
            ),
            ("reconstruction_count_per_candidate", json!(1)),
            ("calibration_steps_per_sample", json!(calibration_steps)),
            ("calibration_executor", json!("run_passive")),
            (
                "candidate_cost_limits",
                json!(
                    "No artifact export, compile, process startup, checkpoint/recovery I/O or caller-supplied cancellation callback; long-horizon propagation is an extrapolation, not an observed campaign"
                ),
            ),
            ("holdout_case_ids", json!(holdout)),
            (
                "workload",
                json!(
                    "Unchanged operator reuse; physical geometry-edit invalidation is not inferred"
                ),
            ),
            (
                "qualification_scope",
                json!("Admitted numerical fixtures only; no physical mesh/terminal accuracy claim"),
            ),
            ("frozen_during_run", json!(true)),
            ("rejected_modes", json!(rejections)),
            ("measured_all_alternative_planning_seconds", json!(sunk)),
            (
                "predicted_remaining_propagation_seconds",
                json!(predicted_propagation),
            ),
            (
                "predicted_remaining_control_seconds",
                json!(predicted_control),
            ),
            (
                "predicted_remaining_candidate_seconds",
                json!(predicted_candidate),
            ),
            (
                "predicted_remaining_reconstruction_seconds",
                json!(predicted_reconstruction),
            ),
            (
                "predicted_first_plan_campaign_seconds",
                json!(sunk + predicted_candidate + predicted_reconstruction),
            ),
            (
                "predicted_first_plan_scope",
                json!(
                    "All actual admission/preparation/calibration including rejections, plus executable candidate control/propagation and one final-field reconstruction per candidate; excludes unmeasured physical edits, compile/startup, artifact export and checkpoint/recovery I/O"
                ),
            ),
        ] {
            d.insert(k.into(), v);
        }
    }
    let (stepper, qualification) = candidates.remove(&frozen.representation).ok_or_else(|| {
        GenericError::value("selected representation lacks its prepared candidate")
    })?;
    Ok(AdaptiveOutcome {
        stepper,
        selected,
        decisions: vec![decision],
        calibration_seconds: started_all.elapsed().as_secs_f64(),
        qualification,
    })
}

fn write_json(path: &Path, value: &Value, overwrite: bool) -> GenericResult<()> {
    if !overwrite && path.exists() {
        return Err(GenericError::io(format!(
            "{} already exists",
            path.display()
        )));
    }
    let text = serde_json::to_string_pretty(value).map_err(|e| GenericError::io(e.to_string()))?;
    let staging = path.with_extension("json.partial");
    std::fs::write(&staging, text)?;
    std::fs::rename(&staging, path)?;
    Ok(())
}

fn read_json(path: &Path) -> GenericResult<Value> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| GenericError::io(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text)
        .map_err(|e| GenericError::value(format!("unreadable checkpoint record: {e}")))
}

/// `checkpoint`: immutable `state-NNNNNNNN.{npz,json}` plus `current.json`.
/// Unlike the Python owner, a reduced-response checkpoint keeps the
/// observation history next to its basis (Python drops it, which made such
/// resumes with recorded history fail).
#[allow(clippy::too_many_arguments)]
pub fn checkpoint<T: Real>(
    prepared: &PreparedStudy<T>,
    state: &YeeState<T>,
    path: &Path,
    initial_energy: &[f64],
    observer: &ObservationState<T>,
    completed_steps: usize,
) -> GenericResult<PathBuf> {
    std::fs::create_dir_all(path)?;
    let stem = format!("state-{completed_steps:08}");
    let array = path.join(format!("{stem}.npz"));
    if array.exists() {
        return Err(GenericError::io("Checkpoint state already exists"));
    }
    let mesh = &prepared.compiled.mesh;
    let lanes = state.lanes;
    let mut arrays = BTreeMap::new();
    arrays.insert("e".to_string(), Array::real(&state.e, &[mesh.ne(), lanes]));
    arrays.insert("h".to_string(), Array::real(&state.h, &[mesh.nh(), lanes]));
    arrays.insert(
        "monitor_dft".to_string(),
        Array::complex(
            &observer.dft,
            &[observer.frequencies_hz.len(), observer.indices.len(), lanes],
        ),
    );
    arrays.insert(
        "initial_energy".to_string(),
        Array::f64(initial_energy, &[lanes]),
    );
    if let Some(history) = &observer.history {
        arrays.insert(
            "monitor_history".to_string(),
            Array::real(
                history,
                &[observer.history_steps, observer.indices.len(), lanes],
            ),
        );
    }
    if let Stepper::Reduced(r) = &prepared.stepper {
        arrays.insert(
            "reduced_basis".to_string(),
            Array::real(&r.basis, &[r.indices.len(), r.rank]),
        );
        if let Some((q, p)) = &r.qualified_source_basis {
            arrays.insert(
                "qualified_source_basis".to_string(),
                Array::real(q, &[mesh.ne(), *p]),
            );
        }
    }
    npz::save(&array, &arrays)?;
    let qualified_horizon = match &prepared.stepper {
        Stepper::Reduced(r) => json!(r.qualified_horizon_steps),
        _ => Value::Null,
    };
    let record = json!({
        "schema": CHECKPOINT_SCHEMA, "implementation_revision": IMPLEMENTATION_REVISION,
        "case": prepared.compiled.case, "requested_mode": prepared.requested_mode,
        "selected_mode": prepared.selected_mode, "completed_steps": completed_steps,
        "arrays": format!("{stem}.npz"), "recorded_at": timestamp(),
        "region_mode_map": prepared.stepper.region_modes(),
        "decision_log": prepared.decision_log,
        "reduced_qualification": prepared.stepper.preparation().get("qualification").cloned().unwrap_or(Value::Null),
        "qualified_horizon_steps": qualified_horizon
    });
    let record_path = path.join(format!("{stem}.json"));
    write_json(&record_path, &record, false)?;
    write_json(
        &path.join("current.json"),
        &json!({"schema": POINTER_SCHEMA, "record": format!("{stem}.json")}),
        true,
    )?;
    Ok(record_path)
}

/// Resolve a checkpoint directory (its `current.json`) or record path.
pub fn resolve_checkpoint(path: &Path) -> GenericResult<PathBuf> {
    if path.is_dir() {
        for pointer in [
            path.join("current.json"),
            path.join("checkpoints").join("current.json"),
        ] {
            if pointer.is_file() {
                let record = read_json(&pointer)?;
                let name = record["record"]
                    .as_str()
                    .ok_or_else(|| GenericError::value("Invalid checkpoint pointer"))?;
                return Ok(pointer.parent().unwrap_or(path).join(name));
            }
        }
        return Err(GenericError::value("Unknown HARP checkpoint directory"));
    }
    Ok(path.to_path_buf())
}

/// `_checkpoint_record`.
pub fn checkpoint_record<T: Real>(
    compiled: &CompiledStudy<T>,
    record_path: &Path,
) -> GenericResult<Value> {
    let record = read_json(record_path)?;
    if record["schema"] != json!(CHECKPOINT_SCHEMA)
        || record["implementation_revision"] != json!(IMPLEMENTATION_REVISION)
        || record["case"] != compiled.case
    {
        return Err(GenericError::value(
            "Checkpoint numerical inputs or implementation differ",
        ));
    }
    let cursor = record["completed_steps"].as_u64();
    if cursor.is_none_or(|c| c as usize > compiled.steps()) {
        return Err(GenericError::value(
            "Checkpoint cursor is outside the declared horizon",
        ));
    }
    let name = record["arrays"].as_str().unwrap_or_default();
    if name.is_empty() || Path::new(name).file_name().and_then(|n| n.to_str()) != Some(name) {
        return Err(GenericError::value(
            "Checkpoint arrays must be a sibling artifact",
        ));
    }
    Ok(record)
}

/// `prepare_checkpoint`: restore the exact frozen reduced basis; never retrain.
pub fn prepare_checkpoint<T: Real>(
    compiled: CompiledStudy<T>,
    record_path: &Path,
) -> GenericResult<PreparedStudy<T>> {
    let record = checkpoint_record(&compiled, record_path)?;
    let mode = record["selected_mode"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let started = Instant::now();
    let mut prepared = if mode != "hybrid_response" {
        prepare(compiled, &mode)?
    } else {
        let proof = record["reduced_qualification"].clone();
        if proof.get("qualified") != Some(&json!(true)) {
            return Err(GenericError::value(
                "Checkpoint lacks admitted reduced qualification",
            ));
        }
        let indices = local_partition(&compiled)?;
        let arrays = npz::load(
            &record_path
                .parent()
                .unwrap_or(Path::new("."))
                .join(record["arrays"].as_str().unwrap_or_default()),
        )?;
        let basis = arrays
            .get("reduced_basis")
            .ok_or_else(|| GenericError::value("Checkpoint lacks the reduced basis"))?;
        let rank = basis.shape.get(1).copied().unwrap_or(0);
        let mut solver = ReducedHybridStepper::<T>::new(
            Arc::clone(&compiled.mesh),
            compiled.dt_s(),
            &indices,
            &basis.to_f64()?,
            rank,
            Some(proof),
        )?;
        let source = arrays
            .get("qualified_source_basis")
            .ok_or_else(|| GenericError::value("Checkpoint source span differs"))?;
        let p = compiled.lanes();
        let ne = compiled.mesh.ne();
        let q: Vec<T> = source.to_real::<T>()?;
        let tol = 1e-12f64.max(32. * T::EPSILON.to_f64());
        let mut ok = source.shape == [ne, p] && q.iter().all(|x| x.is_finite());
        if ok {
            for i in 0..p {
                for j in 0..p {
                    let g: f64 = (0..ne)
                        .map(|k| q[k * p + i].to_f64() * q[k * p + j].to_f64())
                        .sum();
                    let target = if i == j { 1. } else { 0. };
                    ok &= (g - target).abs() <= tol + tol * target;
                }
            }
            let patterns: Vec<f64> = compiled
                .source_patterns
                .iter()
                .map(|x| x.to_f64())
                .collect();
            let mut residual = 0f64;
            let mut norm = 0f64;
            for l in 0..p {
                let c: Vec<f64> = (0..p)
                    .map(|j| {
                        (0..ne)
                            .map(|k| q[k * p + j].to_f64() * patterns[k * p + l])
                            .sum()
                    })
                    .collect();
                for k in 0..ne {
                    let projected: f64 = (0..p).map(|j| q[k * p + j].to_f64() * c[j]).sum();
                    residual += (patterns[k * p + l] - projected).powi(2);
                    norm += patterns[k * p + l].powi(2);
                }
            }
            ok &= residual.sqrt() <= 1e-10f64.max(tol) * norm.sqrt().max(1e-30);
        }
        if !ok {
            return Err(GenericError::value("Checkpoint source span differs"));
        }
        let horizon = record["qualified_horizon_steps"]
            .as_u64()
            .map(|h| h as usize);
        if horizon.is_none_or(|h| h < compiled.steps() || h > 1024) {
            return Err(GenericError::value("Checkpoint qualified horizon differs"));
        }
        solver.qualified_source_basis = Some((q, p));
        solver.qualified_horizon_steps = horizon;
        let mut stepper = Stepper::Reduced(Box::new(solver));
        let qualification = qualify_workload(&compiled, &mut stepper, &mode).map_err(plain)?;
        PreparedStudy {
            compiled,
            stepper,
            requested_mode: mode.clone(),
            selected_mode: mode.clone(),
            prepare_seconds: started.elapsed().as_secs_f64(),
            decision_log: Vec::new(),
            calibration_seconds: 0.,
            qualification: Some(qualification),
            internal_calibration: false,
            qualification_seconds: 0.,
            changed_design: None,
            qualification_evidence: None,
        }
    };
    if prepared.stepper.region_modes() != record["region_mode_map"] {
        return Err(GenericError::value("Checkpoint region map differs"));
    }
    prepared.requested_mode = record["requested_mode"].as_str().unwrap_or_default().into();
    prepared.decision_log = record["decision_log"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    Ok(prepared)
}

/// Optional controls of `run_passive`.
#[derive(Default)]
pub struct RunOptions<'a> {
    pub cancel: Option<&'a mut dyn FnMut() -> bool>,
    pub checkpoint_dir: Option<PathBuf>,
    pub resume_record: Option<PathBuf>,
}

/// `run_passive`: bounded chunk propagation with observations, checkpoints
/// and physical output.
pub fn run_passive<T: Real>(
    prepared: &mut PreparedStudy<T>,
    mut options: RunOptions<'_>,
) -> GenericResult<PassiveResult<T>> {
    let run_started = Instant::now();
    if !prepared.internal_calibration {
        let q = prepared.qualification.as_ref().ok_or_else(|| {
            GenericError::value("Workload-bound representation qualification required")
        })?;
        q.assert_covers(
            &prepared.compiled,
            &prepared.stepper,
            &prepared.selected_mode,
        )?;
    }
    let compiled = &prepared.compiled;
    let case = compiled.case.clone();
    let mesh = Arc::clone(&compiled.mesh);
    let lanes = compiled.lanes();
    let steps = compiled.steps();
    let dt = compiled.dt_s();
    let execution = case["execution"].clone();
    let precision = T::NAME;
    let mut state = compiled.state.clone();
    let local_indices = prepared.stepper.local_indices().to_vec();
    let monitors = contract::index_list(&case, "monitor_e_indices");
    let offsets: Vec<f64> = monitors
        .iter()
        .map(|i| if local_indices.contains(i) { -0.5 } else { 0. })
        .collect();
    let spectral = Spectral::parse(
        execution["spectral_precision"]
            .as_str()
            .unwrap_or(Spectral::for_field::<T>().name()),
    )?;
    let record_history = execution["record_history"].as_bool().unwrap_or(false);
    let mut observer = ObservationState::<T>::create(
        &mesh,
        &monitors,
        &contract::f64_list(&case, "frequencies_hz"),
        lanes,
        if record_history { steps } else { 0 },
        Some(&offsets),
        Some(spectral),
    )?;
    let mut initial_energy = prepared.stepper.energy(&state);
    if let Some(resume) = &options.resume_record {
        let record = checkpoint_record(compiled, resume)?;
        if record["selected_mode"] != json!(prepared.selected_mode) {
            return Err(GenericError::value("Checkpoint representation differs"));
        }
        let arrays = npz::load(
            &resume
                .parent()
                .unwrap_or(Path::new("."))
                .join(record["arrays"].as_str().unwrap_or_default()),
        )?;
        let differs =
            || GenericError::value("Checkpoint numerical shape/precision/finiteness differs");
        let get = |k: &str| arrays.get(k).ok_or_else(differs);
        let e = get("e")?;
        let h = get("h")?;
        let dft = get("monitor_dft")?;
        if e.shape != [mesh.ne(), lanes]
            || h.shape != [mesh.nh(), lanes]
            || dft.shape != [observer.frequencies_hz.len(), monitors.len(), lanes]
        {
            return Err(differs());
        }
        let (ev, hv, dv) = (e.to_real::<T>()?, h.to_real::<T>()?, dft.to_complex::<T>()?);
        if ev.iter().chain(&hv).chain(&dv).any(|x| !x.is_finite()) {
            return Err(differs());
        }
        let energy = get("initial_energy")?;
        let energy_values = energy.to_f64()?;
        if energy.shape != [lanes] || energy_values.iter().any(|x| !x.is_finite()) {
            return Err(GenericError::value("Checkpoint initial energy differs"));
        }
        state.e = ev;
        state.h = hv;
        observer.dft = dv;
        initial_energy = energy_values;
        if observer.history.is_some() {
            let history = arrays
                .get("monitor_history")
                .filter(|a| a.shape == [observer.history_steps, monitors.len(), lanes])
                .ok_or_else(|| GenericError::value("Checkpoint observation history differs"))?;
            observer.history = Some(
                history
                    .to_real::<T>()
                    .map_err(|_| GenericError::value("Checkpoint observation history differs"))?,
            );
        }
        if let Stepper::Reduced(r) = &prepared.stepper {
            let stored = arrays.get("reduced_basis").map(|a| a.to_real::<T>());
            if !matches!(stored, Some(Ok(ref b)) if *b == r.basis) {
                return Err(GenericError::value(
                    "Checkpoint reduced basis differs; use prepare_checkpoint",
                ));
            }
        }
        state.step = record["completed_steps"].as_u64().unwrap_or(0) as usize;
    }
    let upload_seconds = 0.;
    let chunk = execution["chunk_size"].as_u64().unwrap_or(64) as usize;
    let start = Instant::now();
    let mut status = "completed";
    let has_sources = contract::source_count(&case) > 0;
    while state.step < steps {
        if let Some(cancel) = options.cancel.as_mut()
            && cancel()
        {
            status = "cancelled";
            break;
        }
        let begin = state.step;
        let count = chunk.min(steps - begin);
        let local_pulse = if !local_indices.is_empty() && has_sources {
            let times: Vec<f64> = (0..count).map(|k| (begin + k) as f64 * dt).collect();
            let (values, stride) = source_pulses(&case, &times);
            Some(PulseArray {
                values: values.into_iter().map(T::from_f64).collect::<Vec<T>>(),
                stride,
            })
        } else {
            None
        };
        let observation = if monitors.is_empty() {
            None
        } else {
            Some(&mut observer)
        };
        let pulse = compiled.pulse.slice(begin, count);
        let local = local_pulse.as_ref().map(PulseArray::view);
        prepared.stepper.advance_observed(
            &mut state,
            &compiled.source_patterns,
            pulse,
            observation,
            local,
        )?;
    }
    let propagation = start.elapsed().as_secs_f64();
    let final_energy = prepared.stepper.energy(&state);
    let download_seconds = 0.;
    let checkpoint_started = Instant::now();
    let saved = match &options.checkpoint_dir {
        Some(dir) => Some(checkpoint(
            prepared,
            &state,
            dir,
            &initial_energy,
            &observer,
            state.step,
        )?),
        None => None,
    };
    let checkpoint_seconds = checkpoint_started.elapsed().as_secs_f64();
    let reconstruction_started = Instant::now();
    let output_format = execution["output_format"].as_str().unwrap_or("arrays");
    let final_fields = (output_format != "none").then(|| reconstruct_final_fields(&mesh, &state));
    let reconstruction_seconds = reconstruction_started.elapsed().as_secs_f64();
    let compiled = &prepared.compiled;
    let preparation = Value::Object(prepared.stepper.preparation().clone());
    let mut record = Map::new();
    let sources = contract::source_count(&case);
    let (re, im) = observer.dft_parts();
    for (k, v) in [
        ("schema", json!(RESULT_SCHEMA)),
        ("engine", json!(BACKEND_ID)),
        ("backend_id", json!(BACKEND_ID)),
        ("implementation_revision", json!(IMPLEMENTATION_REVISION)),
        ("case_id", case["id"].clone()),
        ("status", json!(status)),
        ("requested_mode", json!(prepared.requested_mode)),
        ("selected_mode", json!(prepared.selected_mode)),
        ("region_mode_map", prepared.stepper.region_modes()),
        ("decision_log", json!(prepared.decision_log)),
        ("precision", json!(precision)),
        ("spectral_precision", json!(observer.spectral.name())),
        ("phase_clock_precision", json!("float64")),
        (
            "hardware",
            json!(format!(
                "{}-{} CPU",
                std::env::consts::OS,
                std::env::consts::ARCH
            )),
        ),
        ("actual_source_count", json!(sources)),
        (
            "initial_state_count",
            json!(if sources == 0 { 1 } else { 0 }),
        ),
        ("timestep_count", json!(state.step)),
        ("dt_s", json!(dt)),
        ("physical_horizon_s", json!(state.step as f64 * dt)),
        ("prepare_seconds", json!(prepared.prepare_seconds)),
        ("calibration_seconds", json!(prepared.calibration_seconds)),
        ("upload_seconds", json!(upload_seconds)),
        ("propagate_seconds", json!(propagation)),
        ("download_seconds", json!(download_seconds)),
        (
            "propagation_scope",
            json!(
                "Combined propagation, requested observations, chunk control and any graph capture; nested capture/replay metrics are not additive phases"
            ),
        ),
        ("checkpoint_seconds", json!(checkpoint_seconds)),
        (
            "field_reconstruction_seconds",
            json!(download_seconds + reconstruction_seconds),
        ),
        ("physical_conversion_seconds", json!(reconstruction_seconds)),
        ("execution_stats", json!({})),
        (
            "qualification_seconds",
            json!(prepared.qualification_seconds),
        ),
        (
            "changed_design",
            prepared.changed_design.clone().unwrap_or(Value::Null),
        ),
        (
            "qualification_evidence",
            prepared
                .qualification_evidence
                .clone()
                .unwrap_or(Value::Null),
        ),
        ("host_rss_sampled_bytes", Value::Null),
        ("peak_host_rss_bytes", Value::Null),
        (
            "memory_plan",
            compiled.memory_plan.clone().unwrap_or(Value::Null),
        ),
        ("device_allocated_bytes", json!(0)),
        ("device_reserved_bytes", json!(0)),
        ("device_peak_allocated_bytes", json!(0)),
        ("device_peak_reserved_bytes", json!(0)),
        (
            "device_memory_scope",
            json!("CPU execution; no device allocation"),
        ),
        (
            "memory_scope",
            json!(
                "Host process lifetime peak working set where available, including preparation and physical output; export recorded by artifact boundary"
            ),
        ),
        ("initial_energy_j", json!(initial_energy)),
        ("final_energy_j", json!(final_energy)),
        ("mesh", mesh.metadata()),
        ("preparation", preparation),
        ("final_fields_format", json!(output_format)),
        (
            "monitor_dft",
            json!({"shape": [observer.frequencies_hz.len(), monitors.len(), lanes],
                               "frequencies_hz": observer.frequencies_hz, "convention": super::observations::CONVENTION,
                               "real": re, "imag": im}),
        ),
        ("observation_metadata", observer.metadata()),
        (
            "representation_qualification",
            prepared
                .qualification
                .as_ref()
                .map_or(Value::Null, |q| q.record.clone()),
        ),
        (
            "field_time_convention",
            json!({"explicit_e_step_offset": 0., "implicit_e_step_offset": -0.5,
            "magnetic_step_offset": -0.5, "implicit_e_indices": local_indices, "simultaneous_snapshot": false}),
        ),
        (
            "checkpoint",
            saved
                .as_ref()
                .map_or(Value::Null, |p| json!(p.to_string_lossy())),
        ),
        ("matched_physical_accuracy", json!(false)),
        ("qualified_port_matrix", json!(false)),
        (
            "field_scope",
            json!("same-candidate discrete Yee E/H; physical local field accuracy not established"),
        ),
    ] {
        record.insert(k.into(), v);
    }
    let run_seconds = run_started.elapsed().as_secs_f64();
    record.insert(
        "run_seconds_including_reconstruction".into(),
        json!(run_seconds),
    );
    record.insert(
        "total_seconds".into(),
        json!(prepared.prepare_seconds + run_seconds),
    );
    record.insert(
        "timing_scope".into(),
        json!("In-process preparation and complete run including transfer, checkpoints and physical output; compile/startup/export separately recorded"),
    );
    let timeline = timeline(&record);
    record.insert("timeline".into(), timeline);
    record.insert(
        "memory_admission_validation".into(),
        memory_validation(compiled.memory_plan.as_ref()),
    );
    Ok(PassiveResult {
        record,
        final_fields,
        monitor_shape: [observer.frequencies_hz.len(), monitors.len(), lanes],
        monitor_dft: observer.dft,
        monitor_history: observer.history,
        initial_energy_j: initial_energy,
        final_energy_j: final_energy,
    })
}

/// `_timeline`: disjoint synchronized phases reconciling with the run clock.
fn timeline(result: &Map<String, Value>) -> Value {
    let f = |k: &str| result.get(k).and_then(Value::as_f64).unwrap_or(0.);
    let phases = [
        (
            "prepare",
            f("prepare_seconds"),
            "Operator/factor preparation, adaptive calibration and workload qualification"
                .to_string(),
        ),
        (
            "upload",
            f("upload_seconds"),
            "Host-to-device state and source transfer; zero on CPU".into(),
        ),
        (
            "propagation_observation",
            f("propagate_seconds"),
            result["propagation_scope"]
                .as_str()
                .unwrap_or_default()
                .into(),
        ),
        (
            "download",
            f("download_seconds"),
            "Device-to-host state and observation transfer; zero on CPU".into(),
        ),
        (
            "checkpoint",
            f("checkpoint_seconds"),
            "Checkpoint arrays and record; zero when not requested".into(),
        ),
        (
            "physical_conversion",
            f("physical_conversion_seconds"),
            "Energy-coordinate to physical E/H arrays and optional requested list serialization"
                .into(),
        ),
    ];
    let run = f("run_seconds_including_reconstruction");
    let attributed = phases
        .iter()
        .filter(|p| p.0 != "prepare")
        .fold(0., |a, p| a + p.1);
    json!({
        "phases": phases.iter().map(|(n, s, scope)| json!({"phase": n, "seconds": s, "scope": scope})).collect::<Vec<_>>(),
        "nested_non_additive": {"qualification_seconds": f("qualification_seconds"), "graph_capture_seconds": 0.,
            "graph_replay_seconds": 0., "graph_replay_count": 0, "graph_capture_count": 0,
            "observation_download_seconds": 0.},
        "run_wall_seconds": run, "complete_wall_seconds": f("total_seconds"),
        "unattributed_run_seconds": run - attributed,
        "unattributed_scope": "Chunk control, cancellation polling, energy diagnostics, finite/shape validation and host memory sampling outside the hot loop",
        "scope": "Synchronized perf_counter intervals; phases are disjoint and sum with the unattributed remainder to the run wall clock; nested metrics lie inside a phase and are never added"
    })
}

/// `_memory_validation` (host observation unavailable; CPU has no device).
fn memory_validation(plan: Option<&Value>) -> Value {
    let Some(plan) = plan else { return Value::Null };
    json!({
        "host_estimate_bytes": plan["host_peak_bytes"], "host_observed_peak_bytes": null,
        "host_estimate_held": null, "device_allocator_estimate_bytes": 0,
        "device_observed_peak_allocated_bytes": null, "device_estimate_held": null,
        "scope": "Host: OS process lifetime peak working set against the array estimate plus the explicit process/context allowance; device: Torch allocator peak since the pre-preparation reset, including graph-private storage, against the array/graph estimate excluding the context allowance"
    })
}

/// `run_case(case, mode)`: compile, prepare and run in field precision `T`.
pub fn run_case<T: Real>(
    case: &Value,
    mode: &str,
    options: RunOptions<'_>,
) -> GenericResult<PassiveResult<T>> {
    let started = Instant::now();
    let compiled = super::compiler::compile_case::<T>(case, mode)?;
    let compile_seconds = started.elapsed().as_secs_f64();
    let mut prepared = prepare(compiled, mode)?;
    let mut result = run_passive(&mut prepared, options)?;
    result
        .record
        .insert("compile_seconds".into(), json!(compile_seconds));
    result.record.insert(
        "total_seconds".into(),
        json!(started.elapsed().as_secs_f64()),
    );
    result.record.insert(
        "timing_scope".into(),
        json!("Complete in-process compile, prepare and run including field reconstruction; excludes process startup and artifact export"),
    );
    Ok(result)
}

/// Pulse chunk helper for direct callers holding an owned array.
pub fn chunk<T: Real>(pulse: &PulseArray<T>, begin: usize, count: usize) -> Pulse<'_, T> {
    pulse.slice(begin, count)
}
