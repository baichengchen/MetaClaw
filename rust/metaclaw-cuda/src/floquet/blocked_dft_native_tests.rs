//! Explicit source07 native qualification only. Normal tests never create CUDA.
use super::blocked_dft::BlockedDftMode;
use super::*;
use metaclaw_harp::floquet::contract::Request;
use std::{fs, path::PathBuf};

// Diagnostic readback only: admits the unchanged accepted68x118x290 grid.
// Original request resource limits and the separate native wrapper still apply.
const MAX_DIAGNOSTIC_SCALARS: usize = 33_554_432;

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

fn allocation_comparison(reference: &Value, candidate: &Value) -> Result<Value, String> {
    let before = reference["gpu_resources"]["peak_allocated_bytes"]
        .as_u64()
        .ok_or("missing old allocated bytes")?;
    let after = candidate["gpu_resources"]["peak_allocated_bytes"]
        .as_u64()
        .ok_or("missing block8 allocated bytes")?;
    let block = &candidate["blocked_dft"];
    let samples = block["plane_samples"]
        .as_u64()
        .ok_or("missing block8 plane count")?;
    let supports = block["actual_loss_supports"]
        .as_u64()
        .ok_or("missing block8 actual loss count")?;
    let expected = samples
        .checked_add(supports)
        .and_then(|n| n.checked_mul(64))
        .and_then(|n| n.checked_add(36))
        .ok_or("native block8 memory overflow")?;
    if block["additional_device_bytes"] != expected || after.checked_sub(before) != Some(expected) {
        return Err("native block8 actual allocated increment differs from the exact admitted ring/marker/flag/commit bytes".into());
    }
    Ok(
        json!({"passed":true,"original_allocated_bytes":before,"block8_allocated_bytes":after,"actual_additional_bytes":after-before,"expected_additional_bytes":expected,"actual_old_supports":supports,"plane_samples":samples}),
    )
}

#[test]
fn native_allocation_proof_requires_the_actual_exact_increment() {
    const { assert!(68_usize * 118 * 290 * 10 <= MAX_DIAGNOSTIC_SCALARS) };
    let reference = json!({"gpu_resources":{"peak_allocated_bytes":10000}});
    let mut candidate = json!({"gpu_resources":{"peak_allocated_bytes":10000+64*15+36},"blocked_dft":{"plane_samples":12,"actual_loss_supports":3,"additional_device_bytes":64*15+36}});
    assert!(allocation_comparison(&reference, &candidate).is_ok());
    candidate["gpu_resources"]["peak_allocated_bytes"] = json!(10000 + 64 * 15 + 37);
    assert!(allocation_comparison(&reference, &candidate).is_err());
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
        return Err("native source07 qualification cleanup is uncertain".into());
    }
    Ok(result)
}

fn remove_owned_cancel_after_close(
    marker: &Path,
    payload: &[u8],
    closed: bool,
) -> Result<(), String> {
    if !closed {
        return Err("explicit close/fence/free failed; preserve owned CANCEL marker".into());
    }
    match fs::read(marker) {
        Ok(bytes) if bytes == payload => {
            fs::remove_file(marker).map_err(|e| format!("owned CANCEL marker cleanup: {e}"))
        }
        Ok(_) => Err("owned CANCEL contents changed; preserve the marker".into()),
        Err(e) => Err(format!("owned CANCEL marker could not be verified: {e}")),
    }
}

#[test]
fn owned_cancel_survives_unknown_cleanup_and_changed_contents() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/harp-floquet-blocked-dft/marker-fixtures")
        .join(format!(
            "{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&root).unwrap();
    let marker = root.join("CANCEL");
    fs::write(&marker, b"owned").unwrap();
    assert!(remove_owned_cancel_after_close(&marker, b"owned", false).is_err());
    assert_eq!(fs::read(&marker).unwrap(), b"owned");
    assert!(remove_owned_cancel_after_close(&marker, b"changed", true).is_err());
    assert_eq!(fs::read(&marker).unwrap(), b"owned");
    remove_owned_cancel_after_close(&marker, b"owned", true).unwrap();
    assert!(!marker.exists());
    fs::remove_dir(&root).unwrap();
}

struct NativePhase {
    columns: Result<Vec<DiagnosticOutputs>, String>,
    cleanup: Result<Value, String>,
    identity: Value,
    measured_wall_seconds: f64,
}
impl NativePhase {
    fn receipt(&self, route: &str, control: Option<&str>) -> Value {
        json!({"route":route,"control_id":control,"cleanup":self.cleanup.as_ref().ok(),
            "cleanup_failure":self.cleanup.as_ref().err(),"native_failure":self.columns.as_ref().err(),
            "identity":self.identity,"measured_wall_seconds":self.measured_wall_seconds})
    }
    fn result(self) -> Result<Vec<DiagnosticOutputs>, String> {
        self.cleanup?;
        self.columns
    }
}

fn four_columns(
    plan: &Plan,
    image: &Path,
    device: i32,
    out: &Path,
    start: Instant,
    mode: BlockedDftMode,
    count: usize,
) -> Result<NativePhase, String> {
    let phase_started = Instant::now();
    let mut engine =
        CudaFloquet::new_with_dft_mode(plan, image, device, 1usize << 30, start, out, mode)?;
    let columns = (0..4)
        .map(|column| engine.diagnostic_advance(plan, column, count, start, out))
        .collect::<Result<Vec<_>, _>>();
    let cleanup = close_checked(&mut engine);
    let identity = engine.identity();
    Ok(NativePhase {
        columns,
        cleanup,
        identity,
        measured_wall_seconds: phase_started.elapsed().as_secs_f64(),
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
    let phase_started = Instant::now();
    let mut engine = CudaFloquet::new_with_dft_mode(
        plan,
        image,
        device,
        1usize << 30,
        start,
        out,
        BlockedDftMode::Eight,
    )?;
    let marker = out.join("CANCEL");
    let payload = format!(
        "owned block8 observer qualification cancellation pid{}\n",
        std::process::id()
    );
    let mut created_marker = false;
    let mut proof = json!({"passed":false});
    let columns = (|| -> Result<Vec<DiagnosticOutputs>, String> {
        let count = 129;
        let prefix = engine.diagnostic_advance(plan, 0, count, start, out)?;
        // Leave three genuine copied samples unflushed. Cancellation must
        // refuse before reset/dispatch and must not manufacture completed DFTs.
        let arena = engine.arena.as_ref().ok_or("missing cancellation owner")?;
        let graph = engine
            .rhs_graphs
            .as_ref()
            .map_or(engine.graph, |pairs| pairs[0].0);
        for _ in 0..3 {
            arena.replay(graph).map_err(error)?;
        }
        arena.synchronize().map_err(error)?;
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
        if !cancel_error.contains("cancel") || !engine.failed {
            return Err("candidate cancellation did not retain sticky owner failure".into());
        }
        let reuse_error = engine
            .diagnostic_advance(plan, 0, count, start, out)
            .err()
            .ok_or("cancelled diagnostic owner was reused")?;
        if !reuse_error.contains("failed owner") {
            return Err("cancelled owner was not rejected before diagnostic dispatch".into());
        }
        let arena = engine
            .arena
            .as_ref()
            .ok_or("cancelled candidate lost its owned arena before close")?;
        let clock = arena.read(engine.clock).map_err(error)?;
        let actual_clock = u64::from_ne_bytes(
            clock
                .as_slice()
                .try_into()
                .map_err(|_| "cancelled source clock shape")?,
        ) as usize;
        if actual_clock != count + 3 {
            return Err("cancelled/rejected owner advanced or reset its source clock".into());
        }
        let pending = engine
            .blocked_dft
            .as_ref()
            .ok_or("missing cancelled block8 ring")?;
        let flushed = arena.read(pending.flushed_steps).map_err(error)?;
        let flushed = u64::from_ne_bytes(
            flushed
                .as_slice()
                .try_into()
                .map_err(|_| "cancelled marker shape")?,
        ) as usize;
        if flushed != count {
            return Err("cancelled/rejected owner flushed or reset its partial ring".into());
        }
        proof = json!({"passed":true,"completed_prefix_steps":count,"cancel_error":cancel_error,
            "owner_failure_sticky":true,"diagnostic_reuse_rejected":true,"reuse_error":reuse_error,
            "unflushed_samples_on_cancel":3,"flushed_marker_unchanged":flushed,
            "source_clock_after_rejected_reuse":actual_clock,"source_clock_unchanged":true});
        Ok(vec![prefix])
    })();
    // Explicit close comes before removing the marker and before any recovery.
    let cleanup = close_checked(&mut engine);
    let identity = engine.identity();
    let marker_cleanup = if created_marker {
        remove_owned_cancel_after_close(&marker, payload.as_bytes(), cleanup.is_ok())
    } else {
        Ok(())
    };
    proof["owned_cancel_marker_removed_after_close"] =
        json!(created_marker && cleanup.is_ok() && marker_cleanup.is_ok());
    proof["owned_cancel_marker_retained_for_unknown_cleanup"] =
        json!(created_marker && cleanup.is_err());
    let columns = columns.and_then(|v| marker_cleanup.map(|()| v));
    Ok((
        NativePhase {
            columns,
            cleanup,
            identity,
            measured_wall_seconds: phase_started.elapsed().as_secs_f64(),
        },
        proof,
    ))
}

#[test]
#[ignore = "requires root-ledger admitted idle GPU, source07image, original-mesh PARITY_REQUEST and fresh BLOCK8_OUTPUT; diagnostic only"]
fn actual_cuda_block8_observers_match_old_direct_bitwise() -> Result<(), String> {
    let input =
        PathBuf::from(std::env::var_os("METACLAW_FLOQUET_PARITY_REQUEST").ok_or("PARITY_REQUEST")?);
    let image = PathBuf::from(std::env::var_os("METACLAW_FLOQUET_CUDA_IMAGE").ok_or("CUDA_IMAGE")?);
    let output =
        PathBuf::from(std::env::var_os("METACLAW_FLOQUET_BLOCK8_OUTPUT").ok_or("BLOCK8_OUTPUT")?);
    if !input.is_absolute() || !image.is_absolute() || !output.is_absolute() || output.exists() {
        return Err(
            "block8 native proof requires absolute inputs/image and a fresh absolute output".into(),
        );
    }
    let baseline: Value = serde_json::from_slice(&fs::read(&input).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let request = Request::from_json(&baseline)?;
    if baseline["backend"] != BACKEND
        || request.frequencies_hz != [77e9, 81e9, 85e9]
        || request.steps < 1024
        || request
            .grid
            .cells()
            .checked_mul(10)
            .is_none_or(|n| n > MAX_DIAGNOSTIC_SCALARS)
    {
        return Err("block8 proof needs unchanged admitted original mesh,77/81/85 bins,>=1024 requested steps and bounded diagnostic readback".into());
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
                "source07 proof requires complete qualified04 policy {name}=1"
            ));
        }
    }
    if std::env::var("METACLAW_FLOQUET_CUDA_RECIPROCAL").as_deref() != Ok("0") {
        return Err("source07 proof refuses reciprocal field arithmetic".into());
    }
    let device = std::env::var("METACLAW_FLOQUET_CUDA_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<i32>()
        .map_err(|_| "invalid CUDA device ordinal")?;
    if device < 0 {
        return Err("negative CUDA device ordinal".into());
    }
    fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let mut records = Vec::new();
    let mut recovery_records = Vec::new();
    let mut full_spectrum_records = Vec::new();
    let mut allocation_checks = Vec::new();
    let mut owners = Vec::new();
    let mut attempts = 0;
    let mut cancellation = json!({"passed":false,"not_started":true});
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
            attempts += 1;
            let old = four_columns(
                &plan,
                &image,
                device,
                &output,
                start,
                BlockedDftMode::Disabled,
                1023,
            )?;
            owners.push(old.receipt("same-image original observer typed0", control));
            let old_identity = old.identity.clone();
            let reference = old.result()?;
            attempts += 1;
            let new = four_columns(
                &plan,
                &image,
                device,
                &output,
                start,
                BlockedDftMode::Eight,
                1023,
            )?;
            owners.push(new.receipt("same-image block8 observer typed8", control));
            allocation_checks.push(allocation_comparison(&old_identity, &new.identity)?);
            let actual = new.result()?;
            for (column, (reference, actual)) in reference.iter().zip(&actual).enumerate() {
                let row = comparison(control, column, reference, actual)?;
                let passed = row["passed"] == true;
                records.push(row);
                if !passed {
                    return Err(format!(
                        "source07 native array mismatch {control:?} column{column}"
                    ));
                }
            }
            if control == Some("CTRL_SOLID_LOSSY_SLAB") {
                attempts += 1;
                let (phase, proof) = cancelled_candidate(&plan, &image, device, &output, start)?;
                cancellation = proof;
                owners.push(phase.receipt("cancelled source07 explicit close", control));
                phase.result()?;
                if cancellation["passed"] != true
                    || cancellation["owned_cancel_marker_removed_after_close"] != true
                {
                    return Err("source07 cancel/sticky/marker proof incomplete".into());
                }
                attempts += 1;
                let recovered = four_columns(
                    &plan,
                    &image,
                    device,
                    &output,
                    start,
                    BlockedDftMode::Eight,
                    1023,
                )?;
                owners.push(recovered.receipt("fresh source07 four-column recovery", control));
                let recovered = recovered.result()?;
                for (column, (reference, actual)) in reference.iter().zip(&recovered).enumerate() {
                    let row = comparison(control, column, reference, actual)?;
                    let passed = row["passed"] == true;
                    recovery_records.push(row);
                    if !passed {
                        return Err(format!("source07 fresh recovery mismatch column{column}"));
                    }
                }
            }
        }
        // Original mesh/source/materials and requested horizon stay intact. This
        // explicitly diagnostic NF81 prefix cannot establish accepted physics.
        let mut spectrum = baseline.clone();
        spectrum["control_id"] = Value::Null;
        spectrum["frequencies_hz"] =
            json!((0..81).map(|i| 77e9 + i as f64 * 1e8).collect::<Vec<_>>());
        let plan = Plan::new(Request::from_json(&spectrum)?)?;
        metaclaw_harp::floquet::worker::atomic_json(
            &output.join("NF81_DIAGNOSTIC_REQUEST.json"),
            &spectrum,
        )?;
        attempts += 1;
        let old = four_columns(
            &plan,
            &image,
            device,
            &output,
            start,
            BlockedDftMode::Disabled,
            129,
        )?;
        owners.push(old.receipt("NF81 old observer prefix129 typed0", None));
        let old_identity = old.identity.clone();
        let reference = old.result()?;
        attempts += 1;
        let new = four_columns(
            &plan,
            &image,
            device,
            &output,
            start,
            BlockedDftMode::Eight,
            129,
        )?;
        owners.push(new.receipt("NF81 block8 observer prefix129 typed8", None));
        allocation_checks.push(allocation_comparison(&old_identity, &new.identity)?);
        let actual = new.result()?;
        for (column, (reference, actual)) in reference.iter().zip(&actual).enumerate() {
            let row = comparison(None, column, reference, actual)?;
            let passed = row["passed"] == true;
            full_spectrum_records.push(row);
            if !passed {
                return Err(format!("source07 NF81 prefix mismatch column{column}"));
            }
        }
        Ok(())
    })();
    let (closed, all_closed) = cleanup_counts(attempts, &owners);
    let passed = run.is_ok()
        && records.len() == 16
        && recovery_records.len() == 4
        && full_spectrum_records.len() == 4
        && allocation_checks.len() == 5
        && all_closed
        && cancellation["passed"] == true;
    let receipt = json!({"schema":"metaclaw.harp-floquet-block8-native-diagnostic/1","passed":passed,"accepted":false,"physical_results":null,
        "backend":BACKEND,"input":input,"image":image,"device_ordinal":device,"original_physical_grid":[request.grid.nx,request.grid.ny,request.grid.nz],
        "reference_pairing":"sequential same-host same-image same-plan typed original0 versus block8; no environment mutation",
        "maximum_diagnostic_field_scalars":MAX_DIAGNOSTIC_SCALARS,
        "main_prefix_steps":1023,"native_cases":records.len(),"array_checks":records.len()*13,"records":records,
        "full_spectrum_prefix_steps":129,"full_spectrum_nf":81,"full_spectrum_cases":full_spectrum_records.len(),"full_spectrum_array_checks":full_spectrum_records.len()*13,"full_spectrum_records":full_spectrum_records,
        "fresh_recovery_cases":recovery_records.len(),"fresh_recovery_array_checks":recovery_records.len()*13,"fresh_recovery_records":recovery_records,"cancellation":cancellation,
        "cuda_context_attempts":attempts,"closed_contexts":closed,"owner_receipts":owners.len(),"all_attempted_contexts_explicitly_closed":all_closed,"owners":owners,
        "allocation_checks":allocation_checks,"failure":run.as_ref().err(),"measured_wall_seconds":start.elapsed().as_secs_f64(),
        "required_before_production":["whole accepted-grid same-input full-result complex/modal/all-order/volume-power zero deltas","all actual controls77/81/85 and carrier05 proof","measured same-input resource/time and explicit cleanup","prospective profile/validator admission"]});
    metaclaw_harp::floquet::worker::atomic_json(&output.join("RESULT.json"), &receipt)?;
    let cleanup = json!({"success":all_closed,"receipt":{"cuda_context_attempts":attempts,"closed_contexts":closed,"owner_receipts":owners.len(),"all_attempted_contexts_explicitly_closed":all_closed,"owners":receipt["owners"]},
        "engine_identity":{"backend":BACKEND,"executor":"native source07 exact blocked-observer aggregation; inspect each actual owner","gpu_resources":{"completion_fenced":if attempts>0{Some(all_closed)}else{None},"owned_allocations_freed":if attempts>0{Some(all_closed)}else{None}},"no_cuda_context_attempted":attempts==0}});
    metaclaw_harp::floquet::worker::atomic_json(&output.join("engine-cleanup.json"), &cleanup)?;
    run?;
    if !passed {
        return Err("source07 native proof incomplete".into());
    }
    Ok(())
}
