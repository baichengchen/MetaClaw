//! Explicit native qualification only. Normal cargo tests never create CUDA.
use super::*;
use metaclaw_harp::floquet::contract::Request;
use std::{fs, path::PathBuf};

fn metric(label: &str, reference: &[f64], actual: &[f64]) -> Result<Value, String> {
    if reference.len() != actual.len() {
        return Err(format!("{label}: native qualification shape mismatch"));
    }
    let finite = reference.iter().chain(actual).all(|v| v.is_finite());
    let exact = reference
        .iter()
        .zip(actual)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let delta = reference
        .iter()
        .zip(actual)
        .fold(0_f64, |v, (a, b)| v.max((a - b).abs()));
    Ok(
        json!({"array":label,"values":actual.len(),"finite":finite,"bitwise_equal":exact,
        "max_absolute_error":delta,"frozen_maximum_bit_difference":0,"passed":finite&&exact}),
    )
}

fn complex_values(values: &[C]) -> Vec<f64> {
    values.iter().flat_map(|v| [v.re, v.im]).collect()
}

fn cleanup_counts(context_attempts: usize, owners: &[Value]) -> (usize, bool) {
    let closed = owners
        .iter()
        .filter(|v| {
            v["cleanup"]["gpu_resources"]["completion_fenced"] == true
                && v["cleanup"]["gpu_resources"]["owned_allocations_freed"] == true
        })
        .count();
    (
        closed,
        context_attempts == owners.len() && closed == context_attempts,
    )
}

#[test]
fn cleanup_aggregation_distinguishes_known_closed_failure_and_unknown_owner() {
    let known = json!({"native_failure":"synthetic comparison-failure fixture, no native execution",
        "cleanup":{"gpu_resources":{"completion_fenced":true,"owned_allocations_freed":true}}});
    assert_eq!(cleanup_counts(1, std::slice::from_ref(&known)), (1, true));
    assert_eq!(cleanup_counts(2, std::slice::from_ref(&known)), (1, false));
    let mut uncertain = known.clone();
    uncertain["cleanup"]["gpu_resources"]["owned_allocations_freed"] = json!(false);
    assert_eq!(cleanup_counts(2, &[known, uncertain]), (1, false));
    assert_eq!(cleanup_counts(0, &[]), (0, true));
}

fn close_checked(engine: &mut impl ColumnEngine) -> Result<Value, String> {
    let result = engine.close()?;
    if result["gpu_resources"]["completion_fenced"] != true
        || result["gpu_resources"]["owned_allocations_freed"] != true
    {
        return Err("native uniform control qualification cleanup is uncertain".into());
    }
    Ok(result)
}

struct NativePhase {
    columns: Result<Vec<DiagnosticOutputs>, String>,
    cleanup: Result<Value, String>,
    identity: Value,
}
impl NativePhase {
    fn receipt(&self, route: &str, control: Option<&str>) -> Value {
        json!({"route":route,"control_id":control,"cleanup":self.cleanup.as_ref().ok(),
            "cleanup_failure":self.cleanup.as_ref().err(),"native_failure":self.columns.as_ref().err(),
            "identity":self.identity})
    }
    fn result(self) -> Result<Vec<DiagnosticOutputs>, String> {
        self.cleanup?;
        self.columns
    }
}

fn four_full_columns(
    plan: &Plan,
    image: &Path,
    device: i32,
    out: &Path,
    start: Instant,
) -> Result<NativePhase, String> {
    let mut engine = CudaFloquet::new(plan, image, device, 1usize << 30, start, out)?;
    let run = (0..4)
        .map(|column| {
            engine.diagnostic_advance(plan, column, 1024.min(plan.request.steps), start, out)
        })
        .collect::<Result<Vec<_>, _>>();
    let cleanup = close_checked(&mut engine);
    let identity = engine.identity();
    Ok(NativePhase {
        columns: run,
        cleanup,
        identity,
    })
}

fn four_compact_columns(
    plan: &Plan,
    image: &Path,
    device: i32,
    out: &Path,
    start: Instant,
) -> Result<NativePhase, String> {
    let mut engine = UniformControlEngine::new(plan, image, device, 1usize << 30, start, out)?;
    let run = (0..4)
        .map(|column| {
            engine.diagnostic_advance(
                plan,
                column,
                1024.min(plan.request.steps),
                start,
                out,
                16_777_216,
            )
        })
        .collect::<Result<Vec<_>, _>>();
    let cleanup = close_checked(&mut engine);
    let identity = engine.identity();
    Ok(NativePhase {
        columns: run,
        cleanup,
        identity,
    })
}

fn comparison(
    control: Option<&str>,
    column: usize,
    reference: &DiagnosticOutputs,
    actual: &DiagnosticOutputs,
) -> Result<Value, String> {
    let mut arrays = Vec::new();
    for c in 0..10 {
        arrays.push(metric(
            &format!("field_or_cpml_{c}"),
            &reference.fields[c],
            &actual.fields[c],
        )?);
    }
    arrays.push(metric(
        "plane_dft_original_xy_order",
        &complex_values(&reference.plane_integrals),
        &complex_values(&actual.plane_integrals),
    )?);
    arrays.push(metric(
        "loss_dft_original_support_order",
        &complex_values(&reference.loss_integrals),
        &complex_values(&actual.loss_integrals),
    )?);
    arrays.push(metric(
        "completed_source_clock",
        &[reference.completed_steps as f64],
        &[actual.completed_steps as f64],
    )?);
    let passed = arrays.iter().all(|a| a["passed"] == true);
    Ok(json!({"control_id":control,"source_column":column,"arrays":arrays,"passed":passed}))
}

fn cancelled_candidate(
    plan: &Plan,
    image: &Path,
    device: i32,
    out: &Path,
    start: Instant,
) -> Result<(NativePhase, Value), String> {
    let mut engine = UniformControlEngine::new(plan, image, device, 1usize << 30, start, out)?;
    let marker = out.join("CANCEL");
    let payload = format!(
        "owned uniform-control qualification cancellation pid{}\n",
        std::process::id()
    );
    let mut created_marker = false;
    let mut proof = json!({"passed":false});
    let columns = (|| -> Result<Vec<DiagnosticOutputs>, String> {
        let count = 128.min(plan.request.steps);
        let prefix = engine.diagnostic_advance(plan, 0, count, start, out, 16_777_216)?;
        use std::io::Write;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&marker)
            .map_err(|e| format!("cannot create exclusive owned CANCEL marker: {e}"))?;
        created_marker = true;
        file.write_all(payload.as_bytes())
            .map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        let cancel_error = engine
            .run_column(plan, 0, start, out)
            .err()
            .ok_or("candidate ignored owned cancellation")?;
        if !cancel_error.contains("cancel") || !engine.failed || !engine.inner.failed {
            return Err("candidate cancellation did not retain sticky owner failure".into());
        }
        let reuse_error = engine
            .diagnostic_advance(plan, 0, count, start, out, 16_777_216)
            .err()
            .ok_or("cancelled diagnostic owner was reused")?;
        if !reuse_error.contains("previously failed") {
            return Err("cancelled owner was not rejected before diagnostic dispatch".into());
        }
        let arena = engine
            .inner
            .arena
            .as_ref()
            .ok_or("cancelled candidate lost its owned arena before close")?;
        let clock = arena.read(engine.inner.clock).map_err(error)?;
        let actual_clock = u64::from_ne_bytes(
            clock
                .as_slice()
                .try_into()
                .map_err(|_| "cancelled source clock shape")?,
        ) as usize;
        if actual_clock != count {
            return Err("cancelled/rejected owner advanced or reset its source clock".into());
        }
        proof = json!({"passed":true,"completed_prefix_steps":count,"cancel_error":cancel_error,
            "both_owner_failure_flags_sticky":true,"diagnostic_reuse_rejected":true,"reuse_error":reuse_error,
            "source_clock_after_rejected_reuse":actual_clock,"source_clock_unchanged":true});
        Ok(vec![prefix])
    })();
    // Explicit close comes before removing the marker and before any recovery.
    let cleanup = close_checked(&mut engine);
    let identity = engine.identity();
    let marker_cleanup = if created_marker {
        match fs::read(&marker) {
            Ok(bytes) if bytes == payload.as_bytes() => {
                fs::remove_file(&marker).map_err(|e| format!("owned CANCEL marker cleanup: {e}"))
            }
            Ok(_) => Err("owned CANCEL contents changed; preserve the marker".into()),
            Err(e) => Err(format!("owned CANCEL marker could not be verified: {e}")),
        }
    } else {
        Ok(())
    };
    proof["owned_cancel_marker_removed_after_close"] =
        json!(created_marker && marker_cleanup.is_ok());
    let columns = columns.and_then(|v| marker_cleanup.map(|()| v));
    Ok((
        NativePhase {
            columns,
            cleanup,
            identity,
        },
        proof,
    ))
}

#[test]
#[ignore = "requires explicitly admitted idle GPU, qualified04image, PARITY_REQUEST at77/81/85 and fresh UNIFORM_OUTPUT; diagnostic only"]
fn actual_cuda_uniform_control_storage_matches_full_direct_bitwise() -> Result<(), String> {
    let input =
        PathBuf::from(std::env::var_os("METACLAW_FLOQUET_PARITY_REQUEST").ok_or("PARITY_REQUEST")?);
    let image = PathBuf::from(std::env::var_os("METACLAW_FLOQUET_CUDA_IMAGE").ok_or("CUDA_IMAGE")?);
    let output =
        PathBuf::from(std::env::var_os("METACLAW_FLOQUET_UNIFORM_OUTPUT").ok_or("UNIFORM_OUTPUT")?);
    if !input.is_absolute() || !image.is_absolute() || !output.is_absolute() || output.exists() {
        return Err("native uniform qualification requires absolute inputs/image and a fresh absolute output".into());
    }
    let baseline: Value = serde_json::from_slice(&fs::read(&input).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if baseline["backend"] != BACKEND {
        return Err("native uniform qualification requires FP64 CUDA input".into());
    }
    for name in [
        "F64_BATCHED",
        "INDEXED",
        "INDEXED_DFT",
        "UNIFORM_SLAB_LOSS",
        "CORRECT_DIV",
    ] {
        if std::env::var(format!("METACLAW_FLOQUET_CUDA_{name}")).as_deref() != Ok("1") {
            return Err(format!(
                "native uniform qualification requires qualified04 policy {name}=1"
            ));
        }
    }
    if std::env::var("METACLAW_FLOQUET_CUDA_RECIPROCAL").as_deref() != Ok("0") {
        return Err(
            "native uniform qualification refuses unqualified reciprocal arithmetic".into(),
        );
    }
    let device = std::env::var("METACLAW_FLOQUET_CUDA_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<i32>()
        .map_err(|_| "invalid CUDA device ordinal")?;
    let parsed = Request::from_json(&baseline)?;
    if parsed.frequencies_hz != [77e9, 81e9, 85e9]
        || parsed
            .grid
            .cells()
            .checked_mul(10)
            .is_none_or(|n| n > 16_777_216)
    {
        return Err(
            "native uniform qualification needs exact77/81/85 bins and bounded diagnostic grid"
                .into(),
        );
    }
    fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let mut records = Vec::new();
    let mut recovery_records = Vec::new();
    let mut cancellation = json!({"passed":false,"not_started":true});
    let mut owners = Vec::new();
    let mut context_attempts = 0;
    let run = (|| -> Result<(), String> {
        for control in [
            Some("CTRL_EMPTY"),
            Some("CTRL_SOLID_PEC"),
            Some("CTRL_SOLID_LOSSY_SLAB"),
            None,
        ] {
            let mut value = baseline.clone();
            value["control_id"] = json!(control);
            let plan = Plan::new(Request::from_json(&value)?)?;
            context_attempts += 1;
            let reference_phase = four_full_columns(&plan, &image, device, &output, start)?;
            owners.push(reference_phase.receipt("full_direct_reference", control));
            let reference = reference_phase.result()?;
            context_attempts += 1;
            let actual_phase = if control.is_some() {
                four_compact_columns(&plan, &image, device, &output, start)?
            } else {
                if PreparedUniformControl::new(&plan).is_ok() {
                    return Err("native uniform candidate admitted perforated screen".into());
                }
                // The ordinary full Direct route remains unchanged and executes
                // all four screen columns independently with no candidate flag.
                four_full_columns(&plan, &image, device, &output, start)?
            };
            owners.push(actual_phase.receipt(
                if control.is_some() {
                    "exact_uniform_storage_candidate"
                } else {
                    "unchanged_full_direct_screen"
                },
                control,
            ));
            let actual = actual_phase.result()?;
            for (column, (reference, actual)) in reference.iter().zip(&actual).enumerate() {
                let row = comparison(control, column, reference, actual)?;
                let passed = row["passed"] == true;
                records.push(row);
                if !passed {
                    return Err(format!(
                        "native uniform storage mismatch {control:?} column{column}"
                    ));
                }
            }
            if control == Some("CTRL_SOLID_LOSSY_SLAB") {
                context_attempts += 1;
                let (phase, proof) = cancelled_candidate(&plan, &image, device, &output, start)?;
                cancellation = proof;
                owners.push(phase.receipt("cancelled_candidate_explicit_close", control));
                phase.result()?;
                if cancellation["passed"] != true
                    || cancellation["owned_cancel_marker_removed_after_close"] != true
                {
                    return Err("native candidate cancel/sticky/marker proof incomplete".into());
                }
                context_attempts += 1;
                let recovery = four_compact_columns(&plan, &image, device, &output, start)?;
                owners.push(recovery.receipt("fresh_candidate_four_column_recovery", control));
                let recovered = recovery.result()?;
                for (column, (reference, actual)) in reference.iter().zip(&recovered).enumerate() {
                    let row = comparison(control, column, reference, actual)?;
                    let passed = row["passed"] == true;
                    recovery_records.push(row);
                    if !passed {
                        return Err(format!("fresh candidate recovery mismatch column{column}"));
                    }
                }
            }
        }
        Ok(())
    })();
    let (closed_contexts, all_contexts_closed) = cleanup_counts(context_attempts, &owners);
    let passed = run.is_ok()
        && records.len() == 16
        && recovery_records.len() == 4
        && cancellation["passed"] == true
        && all_contexts_closed;
    let receipt = json!({"schema":"metaclaw.harp-floquet-uniform-control-native-diagnostic/1","passed":passed,
        "accepted":false,"physical_results":null,"backend":BACKEND,"input":input,"image":image,"device_ordinal":device,
        "qualification_scope":"same-device full Direct versus exact invariant-storage trajectory and actual original-order observers; four independent columns, not physical convergence",
        "native_cases":records.len(),"array_checks":records.len()*13,"records":records,"owners":owners,
        "cancellation":cancellation,"fresh_recovery_cases":recovery_records.len(),"fresh_recovery_array_checks":recovery_records.len()*13,
        "fresh_recovery_records":recovery_records,"cuda_context_attempts":context_attempts,"closed_contexts":closed_contexts,"owner_receipts":owners.len(),
        "all_attempted_contexts_explicitly_closed":all_contexts_closed,
        "failure":run.as_ref().err(),"measured_wall_seconds":start.elapsed().as_secs_f64(),
        "required_before_production":["full actualmesh controls/exterior/source sensitivities","same completed14.8h2fullDirect result complex/modal/power0delta","accepted1.8screen and carrier05 regressions","actual cancel/recovery/fence/free receipts","prospective separate executor/validator admission"]});
    metaclaw_harp::floquet::worker::atomic_json(&output.join("RESULT.json"), &receipt)?;
    let cleanup = json!({"success":all_contexts_closed,"receipt":{"cuda_context_attempts":context_attempts,"closed_contexts":closed_contexts,"owner_receipts":owners.len(),
        "all_attempted_contexts_explicitly_closed":all_contexts_closed,"owners":receipt["owners"]},
        "engine_identity":{"backend":BACKEND,"executor":"native exact-invariant diagnostic aggregation; inspect each actual CUDA owner",
            "gpu_resources":{"completion_fenced":if context_attempts>0 {Some(all_contexts_closed)}else{None},
                "owned_allocations_freed":if context_attempts>0 {Some(all_contexts_closed)}else{None}},
            "no_cuda_context_attempted":context_attempts==0}});
    metaclaw_harp::floquet::worker::atomic_json(&output.join("engine-cleanup.json"), &cleanup)?;
    run?;
    if !passed {
        return Err("native uniform diagnostic did not complete all16cases".into());
    }
    Ok(())
}
