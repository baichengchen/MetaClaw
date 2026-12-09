//! Original dielectric PNGF and analytical-plus-PNGF lens output composition.
//! These models preserve the existing relative electric-field normalization;
//! no HARP, conductor-loss or independently qualified Maxwell result is implied.
use crate::{
    planar_candidate::compile_candidate,
    planar_contract::validate_scene,
    planar_evaluation::{AnalyticalFields, LegFields},
    planar_result::{self, EvaluationIdentity, FieldEvaluator, FieldRequest, FieldResponse},
    pngf_fft::{METHOD_FFT, SpectrumPrecision},
    pngf_fft_fields::{FftEvaluator, preflight_fft},
    pngf_fields::DenseEvaluator,
    pngf_voxel::dense_preflight,
};
use metaclaw_contracts::ApiError;
use serde_json::{Value, json};
type Result<T> = std::result::Result<T, ApiError>;

pub struct NumericalEvaluator {
    dense: DenseEvaluator,
    fft: FftEvaluator,
}
impl NumericalEvaluator {
    pub fn new(owner: &str) -> Result<Self> {
        Ok(Self {
            dense: DenseEvaluator::new(owner, crate::pngf_dense::MAX_CACHE_BYTES)?,
            fft: FftEvaluator::new(owner, crate::pngf_dense::MAX_CACHE_BYTES as usize)?,
        })
    }
}
impl FieldEvaluator for NumericalEvaluator {
    fn fidelity(&self) -> &'static str {
        "pngf"
    }
    fn fields(
        &mut self,
        input: FieldRequest<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<FieldResponse> {
        let admission = dense_preflight(input.spec, input.candidate, Some(input.points.len()));
        if !admission.admissible {
            self.dense.clear();
            let answer = self.fft.evaluate_fields(
                input.spec,
                input.candidate,
                input.points,
                input.frequency,
                input.beam,
                true,
                SpectrumPrecision::Complex128,
                check,
            )?;
            let nt = answer.basis_tx.logical_shape()[2];
            let nr = answer.basis_rx.logical_shape()[2];
            let mut tx = Vec::with_capacity(input.goals.len() * 3 * nt);
            let mut rx = Vec::with_capacity(input.goals.len() * 3 * nr);
            for point in input.goals {
                check()?;
                let index = input
                    .points
                    .iter()
                    .position(|v| v == point)
                    .ok_or_else(|| {
                        ApiError::invalid("Required goal is absent from evaluated points")
                    })?;
                tx.extend_from_slice(
                    answer.basis_tx.row(index)?.ok_or_else(|| {
                        ApiError::invalid("Exact Tx goal basis was not evaluated")
                    })?,
                );
                rx.extend_from_slice(
                    answer.basis_rx.row(index)?.ok_or_else(|| {
                        ApiError::invalid("Exact Rx goal basis was not evaluated")
                    })?,
                );
            }
            let channel = planar_result::channel_from_bases(input.goals, &tx, nt, &rx, nr, check)?;
            let mut evidence = answer.evidence;
            evidence["dense_rejection"] = json!(admission.reason);
            label(&mut evidence);
            return Ok(FieldResponse {
                fields: AnalyticalFields {
                    tx: LegFields {
                        bare: answer.bare_tx,
                        with_lens: answer.tx,
                    },
                    rx: LegFields {
                        bare: answer.bare_rx,
                        with_lens: answer.rx,
                    },
                },
                channel,
                evidence,
            });
        }
        self.fft.clear();
        let answer = self.dense.evaluate_fields(
            input.spec,
            input.candidate,
            input.points,
            input.frequency,
            input.beam,
            true,
            check,
        )?;
        let nt = answer.basis_tx.columns();
        let nr = answer.basis_rx.columns();
        let mut tx = Vec::with_capacity(input.goals.len() * 3 * nt);
        let mut rx = Vec::with_capacity(input.goals.len() * 3 * nr);
        for point in input.goals {
            check()?;
            let index = input
                .points
                .iter()
                .position(|v| v == point)
                .ok_or_else(|| {
                    ApiError::invalid("Required goal is absent from evaluated points")
                })?;
            tx.extend_from_slice(&answer.basis_tx.values()[index * 3 * nt..(index + 1) * 3 * nt]);
            rx.extend_from_slice(&answer.basis_rx.values()[index * 3 * nr..(index + 1) * 3 * nr]);
        }
        let channel = planar_result::channel_from_bases(input.goals, &tx, nt, &rx, nr, check)?;
        let mut evidence = answer.evidence;
        label(&mut evidence);
        Ok(FieldResponse {
            fields: AnalyticalFields {
                tx: LegFields {
                    bare: answer.bare_tx,
                    with_lens: answer.tx,
                },
                rx: LegFields {
                    bare: answer.bare_rx,
                    with_lens: answer.rx,
                },
            },
            channel,
            evidence,
        })
    }
}

fn label(evidence: &mut Value) {
    evidence["solver"] = json!("pngf");
    evidence["full_wave"] = json!(false);
    evidence["fidelity_status"] = json!("experimental_dielectric_discrete_dipole");
}

/// Exact geometry admission before expensive native work. Dense and uniform
/// FFT discretizations are explicit alternatives; no geometry is reduced.
pub fn preflight(
    spec: &Value,
    candidate: &Value,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Value> {
    check()?;
    let spec = validate_scene(spec)?;
    let goals = spec["beams"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| crate::planar_geometry::goal_points(&spec, b).map(|g| g.points.len()))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .max()
        .unwrap_or(1);
    let count = crate::planar_geometry::observation_points(&spec)?
        .points
        .len()
        .checked_add(
            goals
                .checked_mul(290)
                .ok_or_else(|| ApiError::invalid("Goal count overflow"))?,
        )
        .ok_or_else(|| ApiError::invalid("Observation count overflow"))?;
    let dense = dense_preflight(&spec, candidate, Some(count));
    let mut report = if dense.admissible {
        dense.evidence
    } else {
        match preflight_fft(
            &spec,
            candidate,
            Some(count),
            SpectrumPrecision::Complex128,
            check,
        ) {
            Ok((fft, _)) => {
                let mut value =
                    serde_json::to_value(fft).map_err(|e| ApiError::invalid(e.to_string()))?;
                value["dense_rejection"] = json!(dense.reason);
                value
            }
            Err(error) if error.code == metaclaw_contracts::ErrorCode::Cancelled => {
                return Err(error);
            }
            Err(error) => json!({"admissible":false,"dense_rejection":dense.reason,
                "reason":error.message,"uniform_grid_path":{"representable":false,"reason":error.message}}),
        }
    };
    if report["admissible"] == true {
        let workspace = report["total_working_estimate_bytes"]
            .as_u64()
            .or_else(|| report["whole_job_peak_bytes_estimate"].as_u64())
            .ok_or_else(|| ApiError::invalid("Numerical workspace estimate absent"))?;
        let cost = planar_result::estimate_cost(&spec)?;
        let retained = cost["field_storage_bytes"]
            .as_u64()
            .ok_or_else(|| ApiError::invalid("Retained-output estimate absent"))?;
        let complete = workspace
            .checked_add(retained)
            .ok_or_else(|| ApiError::invalid("Whole evaluation estimate overflow"))?;
        report["complete_evaluation_estimate_bytes"] = json!(complete);
        report["retained_output_estimate_bytes"] = json!(retained);
        if complete as f64 > spec["optimization"]["max_memory_mb"].as_f64().unwrap() * 1048576. {
            report["admissible"] = json!(false);
            report["reason"] = json!(format!(
                "Numerical workspace plus retained outputs require {complete} bytes, above declared memory budget; no samples changed"
            ));
        }
    }
    Ok(report)
}

/// Fresh field/source solves for every frequency/beam. Reusable source and
/// operator preparation remains owned by this complete evaluation only.
pub fn evaluate(
    spec: &Value,
    candidate: Option<&Value>,
    identity: EvaluationIdentity<'_>,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value),
) -> Result<Value> {
    let physical = compile_candidate(spec, candidate, identity.new_candidate_id, check)?;
    let admission = preflight(spec, &physical, check)?;
    if admission["admissible"] != true {
        return Err(ApiError::invalid(format!(
            "Numerical lens admission refused: {}",
            admission["reason"]
                .as_str()
                .unwrap_or("required evidence absent")
        )));
    }
    let mut evaluator = NumericalEvaluator::new(identity.run_id)?;
    let result = planar_result::evaluate_using(
        spec,
        Some(&physical),
        identity,
        &mut evaluator,
        check,
        progress,
    )?;
    planar_result::validate_result(&result, None, None)?;
    Ok(result)
}

/// Original Hybrid lens meaning: analytical metrics plus numerical PNGF fields
/// for one identical candidate. This is unrelated to HARP Hybrid mode.
pub fn evaluate_hybrid(
    spec: &Value,
    candidate: Option<&Value>,
    identity: EvaluationIdentity<'_>,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value),
) -> Result<Value> {
    let scene = validate_scene(spec)?;
    if scene["optimization"]["objectives"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|o| o["metric"] == "local_slab_transmission_fraction")
    {
        return Err(ApiError::invalid(
            "Local slab transmission is an analytical auxiliary and cannot be a PNGF/Hybrid physical-flux objective",
        ));
    }
    let physical = compile_candidate(&scene, candidate, identity.new_candidate_id, check)?;
    let analytical = planar_result::evaluate(
        &scene,
        Some(&physical),
        EvaluationIdentity {
            run_id: identity.run_id,
            new_candidate_id: identity.new_candidate_id,
            created_at: identity.created_at,
        },
        check,
        progress,
    )?;
    let mut numerical = evaluate(&scene, Some(&physical), identity, check, progress)?;
    if analytical["candidate"] != numerical["candidate"]
        || analytical["scene"] != numerical["scene"]
    {
        return Err(ApiError::invalid(
            "Hybrid candidate or scene changed between stages",
        ));
    }
    numerical["analytical_metrics"] = analytical["metrics"].clone();
    numerical["fidelity"] = json!("hybrid");
    numerical["provenance"]["hybrid_candidate_identical"] = json!(true);
    numerical["provenance"]["hybrid_fresh_evaluations"] = json!(2);
    planar_result::validate_result(&numerical, None, None)?;
    Ok(numerical)
}

pub(crate) fn validate_evidence(_spec: &Value, candidate: &Value, row: &Value) -> Result<()> {
    let e = &row["evidence"];
    if e["solver"] != "pngf"
        || e["full_wave"] != false
        || (e["method"] != crate::pngf_dense::METHOD && e["method"] != METHOD_FFT)
        || e["candidate_id"] != candidate["id"]
        || e["physical_geometry_evaluated"] != true
        || e["native_yee_preparation"] != false
    {
        return Err(ApiError::invalid(
            "PNGF method, candidate or physical-evidence identity differs",
        ));
    }
    if e["no_lens"] == true {
        if candidate["lenses"].as_array().is_none_or(|v| !v.is_empty()) {
            return Err(ApiError::invalid(
                "No-lens numerical evidence contains physical lenses",
            ));
        }
        return Ok(());
    }
    if e["equation_residual"]
        .as_f64()
        .is_none_or(|v| !(0.0..=1e-10).contains(&v))
        || e["continuum_validated"] != false
        || e["source_basis_solution_reused"] != false
        || e["fresh_solution_requested"] != true
        || e["preflight"]["admissible"] != true
        || e["maximum_material_cell_phase"]
            .as_f64()
            .is_none_or(|v| !(0.0..=0.5 * (1.0 + 1e-12)).contains(&v))
    {
        return Err(ApiError::invalid(
            "PNGF fresh solve, admission or residual evidence is incomplete",
        ));
    }
    Ok(())
}
