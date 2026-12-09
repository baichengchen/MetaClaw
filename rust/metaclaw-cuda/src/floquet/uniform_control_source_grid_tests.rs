//! Supplemental actual-grid source/index equivalence; never a physical solve.
//! The explicit native test is built separately from the admitted worker. Its
//! only input edit is SCREEN -> EMPTY; original clocks, horizon, geometry,
//! source, CPML, frequencies and caps remain bound to each frozen request.
//! Owner contexts are confined to their creating OS threads (test protocol).
use super::*;
use metaclaw_harp::floquet::contract::{ModelKind, Request, SOURCE_COLUMNS};
use std::{collections::BTreeSet, fs, path::PathBuf, sync::mpsc};

const PREFIX: usize = 128;
const QUOTA: u64 = 16 << 30;
const HOST_RESERVE: u64 = 4 << 30;
const MARGIN: u64 = 2 << 30;
const SCHEMA: &str = "metaclaw.harp-fullxy-compact-source-grid-proof/1";

/// Includes two ten-field outputs, both raw plane outputs, a transient full
/// field read, immutable XY coefficients and a separate 2GiB host margin.
/// No four-column or cross-grid field tensor is retained.
fn retained_bound(nx: u64, ny: u64, nz: u64, nf: u64) -> Result<u64, String> {
    let nxy = nx.checked_mul(ny).ok_or("diagnostic XY overflow")?;
    let cells = nxy.checked_mul(nz).ok_or("diagnostic grid overflow")?;
    let plane = 192u64.checked_mul(nxy).and_then(|v| v.checked_mul(nf));
    cells
        .checked_mul(80)
        .zip(plane)
        .and_then(|(field, plane)| field.checked_add(plane))
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_add(cells.checked_mul(8)?))
        .and_then(|v| v.checked_add(nxy.checked_mul(144)?))
        .and_then(|v| v.checked_add(MARGIN))
        .ok_or_else(|| "diagnostic retained-byte overflow".into())
}

fn admit_quota(bound: u64, original_cap: u64, available: u64) -> Result<(), String> {
    if bound > QUOTA || QUOTA > original_cap || available < bound.saturating_add(HOST_RESERVE) {
        return Err(format!(
            "source-grid host admission refused: retained={bound}, typed_quota={QUOTA}, original_cap={original_cap}, available={available}, reserve={HOST_RESERVE}"
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn host_memory() -> Result<(u64, u64), String> {
    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        total_physical: u64,
        available_physical: u64,
        total_page: u64,
        available_page: u64,
        total_virtual: u64,
        available_virtual: u64,
        available_extended: u64,
    }
    #[repr(C)]
    struct ProcessMemory {
        size: u32,
        faults: u32,
        peak_working_set: usize,
        working_set: usize,
        peak_paged: usize,
        paged: usize,
        peak_nonpaged: usize,
        nonpaged: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemory,
            size: u32,
        ) -> i32;
    }
    let mut status = MemoryStatus {
        length: std::mem::size_of::<MemoryStatus>() as u32,
        load: 0,
        total_physical: 0,
        available_physical: 0,
        total_page: 0,
        available_page: 0,
        total_virtual: 0,
        available_virtual: 0,
        available_extended: 0,
    };
    let mut process = ProcessMemory {
        size: std::mem::size_of::<ProcessMemory>() as u32,
        faults: 0,
        peak_working_set: 0,
        working_set: 0,
        peak_paged: 0,
        paged: 0,
        peak_nonpaged: 0,
        nonpaged: 0,
        pagefile: 0,
        peak_pagefile: 0,
    };
    // SAFETY: Both buffers have the documented Windows64 C layouts, sizes and
    // exclusive writable lifetimes; GetCurrentProcess is the current-process
    // pseudo handle and must not be closed. These calls create no GPU context.
    let success = unsafe {
        GlobalMemoryStatusEx(&mut status) != 0
            && K32GetProcessMemoryInfo(GetCurrentProcess(), &mut process, process.size) != 0
    };
    if !success {
        return Err(format!(
            "Windows memory inventory: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok((status.available_physical, process.peak_working_set as u64))
}

#[cfg(not(windows))]
fn host_memory() -> Result<(u64, u64), String> {
    let read = |path: &str, key: &str| -> Result<u64, String> {
        let contents = fs::read_to_string(path).map_err(|e| e.to_string())?;
        contents
            .lines()
            .find_map(|line| line.strip_prefix(key))
            .and_then(|v| v.split_whitespace().next())
            .and_then(|v| v.parse::<u64>().ok())
            .and_then(|v| v.checked_mul(1024))
            .ok_or_else(|| format!("missing {key} in {path}"))
    };
    Ok((
        read("/proc/meminfo", "MemAvailable:")?,
        read("/proc/self/status", "VmHWM:")?,
    ))
}

fn only_empty_edit(original: &Value, derived: &Value) -> Result<(), String> {
    if original["control_id"] != Value::Null || original["backend"] != BACKEND {
        return Err("source-grid original must be an actual FP64 CUDA SCREEN request".into());
    }
    let mut expected = original.clone();
    expected["control_id"] = json!("CTRL_EMPTY");
    if *derived != expected {
        return Err("source-grid derivative changed more than control_id -> CTRL_EMPTY".into());
    }
    Ok(())
}

fn absolute(value: &Value, key: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(
        value[key]
            .as_str()
            .ok_or_else(|| format!("missing {key}"))?,
    );
    if !path.is_absolute() {
        return Err(format!("{key} must be absolute"));
    }
    Ok(path)
}

struct GridInput {
    id: String,
    original: PathBuf,
    derived: PathBuf,
    request: Request,
    bound: u64,
}

fn read_inputs(manifest: &Value) -> Result<Vec<GridInput>, String> {
    if manifest["schema"] != "metaclaw.harp-source-grid-inputs/1"
        || manifest["prefix_steps"] != PREFIX
        || manifest["diagnostic_quota_bytes"] != QUOTA
        || manifest["host_free_reserve_bytes"] != HOST_RESERVE
    {
        return Err("source-grid manifest policy mismatch".into());
    }
    let entries = manifest["entries"]
        .as_array()
        .ok_or("source-grid entries missing")?;
    if entries.len() != 18 {
        return Err("source-grid proof requires all18 base grids".into());
    }
    let mut roster = BTreeSet::new();
    let mut inputs = Vec::new();
    for entry in entries {
        let original = absolute(entry, "original_request")?;
        let derived = absolute(entry, "empty_request")?;
        let a: Value = serde_json::from_slice(&fs::read(&original).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let b: Value = serde_json::from_slice(&fs::read(&derived).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        only_empty_edit(&a, &b)?;
        let screen = Request::from_json(&a)?;
        let request = Request::from_json(&b)?;
        if screen.control != ModelKind::Screen
            || request.control != ModelKind::Empty
            || request.steps < PREFIX
            || request.frequencies_hz != [81e9]
            || request.resources.max_memory_bytes != 64 << 30
        {
            return Err(
                "source-grid input is not the original81GHz base request with64GiB ceiling".into(),
            );
        }
        let variant = entry["variant"].as_str().ok_or("missing mesh variant")?;
        let mesh = match variant {
            "mesh12" => 12,
            "mesh16" => 16,
            "mesh24" => 24,
            _ => return Err("unexpected base mesh variant".into()),
        };
        if ![
            "HEX_1P8MM",
            "HEX_3P7MM",
            "HEX_5P5MM",
            "HEX_7P4MM",
            "HEX_11P1MM",
            "HEX_14P8MM",
        ]
        .contains(&request.case_id.as_str())
            || !roster.insert((request.case_id.clone(), mesh))
            || request.mesh_max_mm.to_bits() != (1. / f64::from(mesh)).to_bits()
        {
            return Err("source-grid roster duplicate or non-base mesh".into());
        }
        let g = &request.grid;
        if entry["physical_grid"] != json!([g.nx, g.ny, g.nz]) {
            return Err("source-grid physical grid binding mismatch".into());
        }
        let bound = retained_bound(g.nx as u64, g.ny as u64, g.nz as u64, 1)?;
        if entry["retained_bound_bytes"] != bound || bound > QUOTA {
            return Err("source-grid retained-byte binding mismatch".into());
        }
        inputs.push(GridInput {
            id: format!("{}-{variant}", request.case_id),
            original,
            derived,
            request,
            bound,
        });
    }
    Ok(inputs)
}

fn signal(label: &str, values: impl IntoIterator<Item = f64>) -> Value {
    let mut count = 0;
    let mut nonzero = 0;
    let mut first = None;
    let mut peak = 0f64;
    let mut finite = true;
    for value in values {
        finite &= value.is_finite();
        if value != 0. {
            nonzero += 1;
            first.get_or_insert(count);
        }
        peak = peak.max(value.abs());
        count += 1;
    }
    json!({"signal":label,"values":count,"finite":finite,"nonzero_values":nonzero,
        "first_nonzero_index":first,"maximum_absolute_value":peak,"passed":finite && nonzero > 0})
}

fn auxiliary(plan: &Plan, start: Instant, out: &Path) -> Result<Value, String> {
    let mut ports = Vec::new();
    for port in 0..2 {
        let (e, h) = solver::incident_waveforms_bounded(plan, port, start, out)?;
        ports.push(
            json!({"port":port,"auxiliary_drive_k":plan.auxiliary_drive_k(port),
            "source_k":plan.source_k[port],"sample_count":PREFIX,
            "e":signal("auxiliary_source_E_first128_actual_samples", e[..PREFIX].iter().copied()),
            "h":signal("auxiliary_source_H_first128_actual_samples", h[..PREFIX].iter().copied())}),
        );
    }
    let passed = ports
        .iter()
        .all(|p| p["e"]["passed"] == true && p["h"]["passed"] == true);
    Ok(
        json!({"passed":passed,"ports":ports,"source_clock_unchanged":true,
        "waveform":"original uncropped Gaussian carrier; same incident_waveforms_bounded as production; no time shift or amplitude change"}),
    )
}

fn cpu_prefix_activity(plan: &Plan, start: Instant, out: &Path) -> Result<Value, String> {
    // A tiny existing Rust State preview checks causal arrival before native
    // admission. It is not a substitute for any fullXY native comparison.
    let prepared = PreparedUniformControl::new(plan)?;
    let compact = &prepared.compact;
    let mut records = Vec::new();
    for column in 0..4 {
        let mut state = solver::State::new(compact);
        for _ in 0..PREFIX {
            state.step_bounded(compact, column, start, out)?;
        }
        let port = column / 2;
        let pol = column % 2;
        let hc = 1 - pol;
        let sk = compact.source_k[port];
        let hk = if port == 0 { sk } else { sk - 1 };
        let inside = if port == 0 { sk - 1 } else { sk + 1 };
        let mk = compact.monitor_k[port];
        let checks = vec![
            signal("CPU_compact_source_inside_TF_E", [state.e[pol][inside]]),
            signal("CPU_compact_source_inside_TF_H", [state.h[hc][inside]]),
            signal("CPU_compact_incident_monitor_E", [state.e[pol][mk]]),
            signal("CPU_compact_incident_monitor_Hplus", [state.h[hc][mk]]),
            signal("CPU_compact_incident_monitor_Hminus", [state.h[hc][mk - 1]]),
        ];
        let passed = checks.iter().all(|v| v["passed"] == true);
        records.push(json!({"source_column":column,"completed_steps":state.completed_steps,"checks":checks,"passed":passed,
            "source_probe_inside_TF_k":inside,
            "TF_boundary_samples":{"nonzero_required":false,"e":signal("CPU_compact_TF_boundary_E",[state.e[pol][sk]]),"h":signal("CPU_compact_TF_boundary_H",[state.h[hc][hk]])}}));
    }
    let passed = records.iter().all(|v| v["passed"] == true);
    Ok(
        json!({"passed":passed,"records":records,"fullXY_native_evidence":false,
        "executor":"existing Rust State::step_bounded,1x1 invariant preview, actual original128 clocks; no CUDA"}),
    )
}

fn coverage(plan: &Plan, column: usize, data: &DiagnosticOutputs) -> Result<Value, String> {
    let g = &plan.request.grid;
    let nxy = g.nx * g.ny;
    let port = column / 2;
    let pol = column % 2;
    if data.completed_steps != PREFIX
        || data.fields.iter().any(|v| v.len() != g.cells())
        || data.plane_integrals.len() != 12 * nxy
        || !data.loss_integrals.is_empty()
    {
        return Err("source-grid diagnostic output shape/clock mismatch".into());
    }
    let field_signal = |name: &str, component: usize, k: usize| {
        signal(
            name,
            data.fields[component][k * nxy..(k + 1) * nxy]
                .iter()
                .copied(),
        )
    };
    let sk = plan.source_k[port];
    let hk = if port == 0 { sk } else { sk - 1 };
    let inside = if port == 0 { sk - 1 } else { sk + 1 };
    let mk = plan.monitor_k[port];
    let ec = pol;
    let hc = if pol == 0 { 4 } else { 3 };
    let plane_base = port * 6 * nxy;
    let plane_signal = |name: &str, channel: usize| {
        signal(
            name,
            data.plane_integrals[plane_base + channel * nxy..plane_base + (channel + 1) * nxy]
                .iter()
                .flat_map(|z| [z.re, z.im]),
        )
    };
    let checks = vec![
        field_signal("driven_source_inside_TF_E_at_actual128_clock", ec, inside),
        field_signal("driven_source_inside_TF_H_at_actual127.5_clock", hc, inside),
        field_signal("incident_monitor_E_at_actual128_clock", ec, mk),
        field_signal("incident_monitor_Hplus_at_actual127.5_clock", hc, mk),
        field_signal("incident_monitor_Hminus_at_actual127.5_clock", hc, mk - 1),
        plane_signal("incident_monitor_E_raw_DFT", pol),
        plane_signal(
            "incident_monitor_Hplus_raw_DFT",
            if pol == 0 { 3 } else { 2 },
        ),
        plane_signal(
            "incident_monitor_Hminus_raw_DFT",
            if pol == 0 { 5 } else { 4 },
        ),
    ];
    let passed = checks.iter().all(|v| v["passed"] == true);
    Ok(
        json!({"passed":passed,"port":port,"polarization":pol,"source_k":sk,"source_h_k":hk,
        "source_probe_inside_TF_k":inside,"source_probe_E_z_m":g.z_min+inside as f64*g.dz,
        "source_probe_H_z_m":g.z_min+(inside as f64+0.5)*g.dz,
        "TF_boundary_samples":{"nonzero_required":false,
            "E_z_m":g.z_min+sk as f64*g.dz,"H_z_m":g.z_min+(hk as f64+0.5)*g.dz,
            "e":field_signal("actual_TF_boundary_E_cancellation_may_be_zero",ec,sk),
            "h":field_signal("actual_TF_boundary_H_cancellation_may_be_zero",hc,hk)},
        "incident_monitor_k":mk,"incident_monitor_E_z_m":g.z_min+mk as f64*g.dz,
        "incident_monitor_Hplus_z_m":g.z_min+(mk as f64+0.5)*g.dz,
        "incident_monitor_Hminus_z_m":g.z_min+(mk as f64-0.5)*g.dz,
        "checks":checks,"opposite_port_nonzero_not_required":"causal source/index prefix only"}),
    )
}

fn compare(
    label: &str,
    reference: impl ExactSizeIterator<Item = f64>,
    actual: impl ExactSizeIterator<Item = f64>,
) -> Result<Value, String> {
    if reference.len() != actual.len() {
        return Err(format!("{label}: array shape mismatch"));
    }
    let count = actual.len();
    let mut finite = true;
    let mut exact = true;
    let mut delta = 0f64;
    let mut first = None;
    for (i, (a, b)) in reference.zip(actual).enumerate() {
        finite &= a.is_finite() && b.is_finite();
        if a.to_bits() != b.to_bits() {
            exact = false;
            first.get_or_insert(i);
        }
        delta = delta.max((a - b).abs());
    }
    Ok(
        json!({"array":label,"values":count,"finite":finite,"bitwise_equal":exact,
        "max_absolute_error":delta,"first_differing_index":first,"frozen_maximum_bit_difference":0,"passed":finite&&exact}),
    )
}

fn comparison(
    column: usize,
    plan: &Plan,
    reference: &DiagnosticOutputs,
    actual: &DiagnosticOutputs,
) -> Result<Value, String> {
    let mut arrays = Vec::new();
    for c in 0..10 {
        arrays.push(compare(
            &format!("field_or_cpml_{c}"),
            reference.fields[c].iter().copied(),
            actual.fields[c].iter().copied(),
        )?);
    }
    // Re/im components are compared directly without cloning raw plane tensors.
    let complex = |label: &str, a: &[C], b: &[C]| -> Result<Value, String> {
        if a.len() != b.len() {
            return Err(format!("{label}: complex shape mismatch"));
        }
        let mut finite = true;
        let mut exact = true;
        let mut delta = 0f64;
        let mut first = None;
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            for (part, (a, b)) in [(a.re, b.re), (a.im, b.im)].into_iter().enumerate() {
                finite &= a.is_finite() && b.is_finite();
                if a.to_bits() != b.to_bits() {
                    exact = false;
                    first.get_or_insert(2 * i + part);
                }
                delta = delta.max((a - b).abs());
            }
        }
        Ok(
            json!({"array":label,"values":2*a.len(),"finite":finite,"bitwise_equal":exact,"max_absolute_error":delta,"first_differing_index":first,"frozen_maximum_bit_difference":0,"passed":finite&&exact}),
        )
    };
    arrays.push(complex(
        "plane_dft_original_xy_order",
        &reference.plane_integrals,
        &actual.plane_integrals,
    )?);
    arrays.push(complex(
        "loss_dft_original_support_order",
        &reference.loss_integrals,
        &actual.loss_integrals,
    )?);
    arrays.push(compare(
        "completed_source_clock",
        [reference.completed_steps as f64].into_iter(),
        [actual.completed_steps as f64].into_iter(),
    )?);
    let full = coverage(plan, column, reference)?;
    let compact = coverage(plan, column, actual)?;
    let passed = arrays.iter().all(|v| v["passed"] == true)
        && full["passed"] == true
        && compact["passed"] == true;
    Ok(
        json!({"source_column":column,"source_name":SOURCE_COLUMNS[column],"arrays":arrays,"passed":passed,
        "full_xy_activity":full,"compact_expanded_activity":compact,"completed_steps":PREFIX}),
    )
}

fn close_owner(engine: &mut impl ColumnEngine, route: &str, grid: &str) -> Value {
    let cleanup = engine.close();
    json!({"grid_id":grid,"route":route,"process_id":std::process::id(),
        "owning_thread":format!("{:?}",std::thread::current().id()),
        "constructor_advance_and_close_on_same_OS_thread":true,
        "cleanup":cleanup.as_ref().ok(),"cleanup_failure":cleanup.as_ref().err(),"identity":engine.identity()})
}

fn closed(owner: &Value) -> bool {
    owner["cleanup"]["gpu_resources"]["completion_fenced"] == true
        && owner["cleanup"]["gpu_resources"]["owned_allocations_freed"] == true
}

fn closure_counts(attempts: usize, owners: &[Value]) -> (usize, bool) {
    let closed_contexts = owners.iter().filter(|v| closed(v)).count();
    (
        closed_contexts,
        attempts == owners.len() && closed_contexts == attempts,
    )
}

struct Evidence {
    attempts: usize,
    owners: Vec<Value>,
    records: Vec<Value>,
}

enum OwnerReply {
    Ready(Result<(), String>),
    Prefix(Box<Result<DiagnosticOutputs, String>>),
}

struct OwnerEnd {
    receipt: Option<Value>,
    failure: Option<String>,
}

/// The unchanged Driver API requires its private CUDA context to remain
/// current on the owning OS thread. Engines never cross a thread boundary.
/// Only plain completed vectors pass through zero-capacity rendezvous channels.
fn serve_owner<E: ColumnEngine>(
    make: impl FnOnce() -> Result<E, String>,
    mut advance: impl FnMut(&mut E, usize) -> Result<DiagnosticOutputs, String>,
    commands: mpsc::Receiver<usize>,
    replies: mpsc::SyncSender<OwnerReply>,
    route: &str,
    grid: &str,
) -> OwnerEnd {
    let mut engine = match make() {
        Ok(engine) => engine,
        Err(failure) => {
            let _ = replies.send(OwnerReply::Ready(Err(failure.clone())));
            return OwnerEnd {
                receipt: None,
                failure: Some(failure),
            };
        }
    };
    let mut failure = None;
    if replies.send(OwnerReply::Ready(Ok(()))).is_err() {
        failure = Some("source-grid ready receiver closed".into());
    } else {
        while let Ok(column) = commands.recv() {
            let output = advance(&mut engine, column);
            let error = output.as_ref().err().cloned();
            if replies.send(OwnerReply::Prefix(Box::new(output))).is_err() {
                failure = Some("source-grid prefix receiver closed".into());
                break;
            }
            if error.is_some() {
                failure = error;
                break;
            }
        }
    }
    // A dropped parent channel is also an instruction to close this actual
    // owner on its original thread; no destructor is used as cleanup evidence.
    OwnerEnd {
        receipt: Some(close_owner(&mut engine, route, grid)),
        failure,
    }
}

fn ready(receiver: &mpsc::Receiver<OwnerReply>) -> Result<(), String> {
    match receiver
        .recv()
        .map_err(|e| format!("source-grid owner readiness: {e}"))?
    {
        OwnerReply::Ready(result) => result,
        OwnerReply::Prefix(_) => Err("source-grid owner protocol: prefix before ready".into()),
    }
}

fn prefix(
    sender: &mpsc::SyncSender<usize>,
    receiver: &mpsc::Receiver<OwnerReply>,
    column: usize,
) -> Result<DiagnosticOutputs, String> {
    sender
        .send(column)
        .map_err(|e| format!("source-grid prefix command: {e}"))?;
    match receiver
        .recv()
        .map_err(|e| format!("source-grid prefix reply: {e}"))?
    {
        OwnerReply::Prefix(result) => *result,
        OwnerReply::Ready(_) => Err("source-grid owner protocol: duplicate readiness".into()),
    }
}

struct OwnerSpec<F, A> {
    make: F,
    advance: A,
    route: &'static str,
}

fn paired_sources<E1, E2, F1, F2, A1, A2>(
    full_spec: OwnerSpec<F1, A1>,
    compact_spec: OwnerSpec<F2, A2>,
    grid: &str,
    attempts: &mut usize,
    owners: &mut Vec<Value>,
    mut consume: impl FnMut(usize, &DiagnosticOutputs, &DiagnosticOutputs) -> Result<(), String>,
) -> Result<(), String>
where
    E1: ColumnEngine,
    E2: ColumnEngine,
    F1: FnOnce() -> Result<E1, String> + Send,
    F2: FnOnce() -> Result<E2, String> + Send,
    A1: FnMut(&mut E1, usize) -> Result<DiagnosticOutputs, String> + Send,
    A2: FnMut(&mut E2, usize) -> Result<DiagnosticOutputs, String> + Send,
{
    let OwnerSpec {
        make: full_make,
        advance: full_advance,
        route: full_route,
    } = full_spec;
    let OwnerSpec {
        make: compact_make,
        advance: compact_advance,
        route: compact_route,
    } = compact_spec;
    std::thread::scope(|scope| -> Result<(), String> {
        let (full_tx, full_commands) = mpsc::sync_channel(0);
        let (full_replies, full_rx) = mpsc::sync_channel(0);
        let (compact_tx, compact_commands) = mpsc::sync_channel(0);
        let (compact_replies, compact_rx) = mpsc::sync_channel(0);
        *attempts += 1;
        let full = scope.spawn(move || {
            serve_owner(
                full_make,
                full_advance,
                full_commands,
                full_replies,
                full_route,
                grid,
            )
        });
        // Graph capture uses the existing global capture mode. Complete the
        // first constructor before the second context starts any constructor
        // or capture work; the first owner then waits without CUDA operations.
        if let Err(failure) = ready(&full_rx) {
            drop(full_tx);
            drop(full_rx);
            if let Ok(end) = full.join()
                && let Some(receipt) = end.receipt
            {
                owners.push(receipt);
            }
            return Err(failure);
        }
        *attempts += 1;
        let compact = scope.spawn(move || {
            serve_owner(
                compact_make,
                compact_advance,
                compact_commands,
                compact_replies,
                compact_route,
                grid,
            )
        });
        let run = (|| -> Result<(), String> {
            ready(&compact_rx)?;
            for column in 0..4 {
                let reference = prefix(&full_tx, &full_rx, column)?;
                let actual = prefix(&compact_tx, &compact_rx, column)?;
                consume(column, &reference, &actual)?;
                drop(actual);
                drop(reference);
            }
            Ok(())
        })();
        // Drop both directions before joins, including a not-yet-consumed Ready
        // or Prefix. A blocked rendezvous wakes and explicitly closes its owner.
        drop(full_tx);
        drop(compact_tx);
        drop(full_rx);
        drop(compact_rx);
        let mut owner_failures = Vec::new();
        for result in [full.join(), compact.join()] {
            match result {
                Ok(end) => {
                    if let Some(receipt) = end.receipt {
                        owners.push(receipt);
                    }
                    if let Some(failure) = end.failure {
                        owner_failures.push(failure);
                    }
                }
                Err(_) => {
                    owner_failures.push("source-grid owner thread panicked; cleanup unknown".into())
                }
            }
        }
        run?;
        if !owner_failures.is_empty() || owners.iter().rev().take(2).any(|v| !closed(v)) {
            return Err(format!(
                "source-grid owner or cleanup failure: {owner_failures:?}; retain lease if uncertain"
            ));
        }
        Ok(())
    })
}

fn actual_grid(
    input: &GridInput,
    image: &Path,
    device: i32,
    out: &Path,
    start: Instant,
    evidence: &mut Evidence,
) -> Result<(), String> {
    let Evidence {
        attempts,
        owners,
        records,
    } = evidence;
    let (available, _) = host_memory()?;
    admit_quota(
        input.bound,
        input.request.resources.max_memory_bytes,
        available,
    )?;
    let plan = Plan::new(input.request.clone())?;
    let aux = auxiliary(&plan, start, out)?;
    if aux["passed"] != true {
        return Err(format!(
            "{}: original128-step source prefix has no finite/nonzero drive",
            input.id
        ));
    }
    let base_record = json!({"grid_id":input.id,"original_request":input.original,"empty_request":input.derived,
        "only_input_edit":"control_id:null -> CTRL_EMPTY","original_request_echo":serde_json::from_slice::<Value>(&fs::read(&input.original).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?,
        "derived_request_echo":plan.request.raw,"physical_binding":typed_binding(&plan),
        "physical_grid":[plan.request.grid.nx,plan.request.grid.ny,plan.request.grid.nz],
        "retained_bound_bytes":input.bound,"typed_diagnostic_quota_bytes":QUOTA,"available_host_bytes_before_owners":available,
        "free_host_reserve_bytes":HOST_RESERVE,"auxiliary_activity":aux});
    let entries = plan
        .request
        .grid
        .cells()
        .checked_mul(10)
        .ok_or("diagnostic field-entry overflow")?;
    paired_sources(
        OwnerSpec {
            make: || CudaFloquet::new(&plan, image, device, 1usize << 30, start, out),
            advance: |engine: &mut CudaFloquet, column| {
                engine.diagnostic_advance(&plan, column, PREFIX, start, out)
            },
            route: "full_xy_direct",
        },
        OwnerSpec {
            make: || UniformControlEngine::new(&plan, image, device, 1usize << 30, start, out),
            advance: |engine: &mut UniformControlEngine, column| {
                engine.diagnostic_advance(&plan, column, PREFIX, start, out, entries)
            },
            route: "compact_invariant_storage",
        },
        &input.id,
        attempts,
        owners,
        |column, reference, actual| {
            if start.elapsed().as_secs_f64() > 1800. {
                return Err("source-grid diagnostic1800s campaign limit".into());
            }
            let row = comparison(column, &plan, reference, actual)?;
            let passed = row["passed"] == true;
            let mut record = base_record.clone();
            record["comparison"] = row;
            records.push(record);
            if !passed {
                return Err(format!(
                    "{} column{column}: fullXY/compact source proof failed",
                    input.id
                ));
            }
            Ok(())
        },
    )
}

fn read_manifest() -> Result<(PathBuf, Value, Vec<GridInput>), String> {
    let path = PathBuf::from(
        std::env::var_os("METACLAW_FLOQUET_SOURCE_GRID_MANIFEST").ok_or("SOURCE_GRID_MANIFEST")?,
    );
    if !path.is_absolute() {
        return Err("source-grid manifest must be absolute".into());
    }
    let value = serde_json::from_slice(&fs::read(&path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let inputs = read_inputs(&value)?;
    Ok((path, value, inputs))
}

fn require_native_policy() -> Result<(), String> {
    for name in [
        "F64_BATCHED",
        "INDEXED",
        "INDEXED_DFT",
        "UNIFORM_SLAB_LOSS",
        "CORRECT_DIV",
    ] {
        if std::env::var(format!("METACLAW_FLOQUET_CUDA_{name}")).as_deref() != Ok("1") {
            return Err(format!("source-grid proof requires canonical04 {name}=1"));
        }
    }
    for name in ["RECIPROCAL", "UNIFORM_CONTROL", "DFT_BLOCK8"] {
        if std::env::var(format!("METACLAW_FLOQUET_CUDA_{name}")).as_deref() != Ok("0") {
            return Err(format!("source-grid proof requires {name}=0 before CUDA"));
        }
    }
    Ok(())
}

#[test]
#[ignore = "explicit CPU-only18-input/source/quota precheck; no CUDA calls"]
fn actual_source_grid_inputs_and_auxiliary_prefix_cpu_precheck() -> Result<(), String> {
    let (_, _, inputs) = read_manifest()?;
    let out = PathBuf::from(
        std::env::var_os("METACLAW_FLOQUET_SOURCE_GRID_OUTPUT").ok_or("SOURCE_GRID_OUTPUT")?,
    );
    if !out.is_absolute() || out.exists() {
        return Err("CPU source-grid precheck needs fresh absolute output".into());
    }
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let mut records = Vec::new();
    let mut failures = Vec::new();
    for input in inputs {
        let (available, _) = host_memory()?;
        admit_quota(
            input.bound,
            input.request.resources.max_memory_bytes,
            available,
        )?;
        let plan = Plan::new(input.request)?;
        let aux = auxiliary(&plan, start, &out)?;
        let preview = cpu_prefix_activity(&plan, start, &out)?;
        let passed = aux["passed"] == true && preview["passed"] == true;
        records.push(json!({"grid_id":input.id,"physical_binding":typed_binding(&plan),"retained_bound_bytes":input.bound,"auxiliary_activity":aux,"CPU_compact_prefix_activity":preview}));
        if !passed {
            failures.push(input.id);
        }
    }
    metaclaw_harp::floquet::worker::atomic_json(
        &out.join("CPU_PRECHECK.json"),
        &json!({"schema":"metaclaw.harp-source-grid-cpu-precheck/1","passed":failures.is_empty(),"gpu_execution":false,"accepted":false,"records":records,"failures":failures,"elapsed_seconds":start.elapsed().as_secs_f64()}),
    )?;
    if !failures.is_empty() {
        return Err(format!(
            "original128-step CPU source/arrival activity precheck failed: {failures:?}"
        ));
    }
    Ok(())
}

#[test]
#[ignore = "requires root ledger authorization, idle GPU, canonical04image and fresh output;18-grid software source proof only"]
fn actual_cuda_all_production_source_grids_match_compact_bitwise() -> Result<(), String> {
    require_native_policy()?;
    let (manifest_path, manifest, inputs) = read_manifest()?;
    let image = PathBuf::from(std::env::var_os("METACLAW_FLOQUET_CUDA_IMAGE").ok_or("CUDA_IMAGE")?);
    if !image.is_absolute() || image != absolute(&manifest, "canonical04_image")? {
        return Err("source-grid image must be the frozen canonical04 image".into());
    }
    let out = PathBuf::from(
        std::env::var_os("METACLAW_FLOQUET_SOURCE_GRID_OUTPUT").ok_or("SOURCE_GRID_OUTPUT")?,
    );
    if !out.is_absolute() || out.exists() {
        return Err("source-grid native proof requires fresh absolute output".into());
    }
    let device = std::env::var("METACLAW_FLOQUET_CUDA_DEVICE")
        .map_err(|_| "CUDA_DEVICE")?
        .parse::<i32>()
        .map_err(|_| "CUDA_DEVICE integer")?;
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let mut evidence = Evidence {
        attempts: 0,
        owners: Vec::new(),
        records: Vec::new(),
    };
    let run = (|| -> Result<(), String> {
        for input in &inputs {
            let grid_out = out.join(&input.id);
            fs::create_dir(&grid_out).map_err(|e| e.to_string())?;
            actual_grid(input, &image, device, &out, start, &mut evidence)?;
            metaclaw_harp::floquet::worker::atomic_json(
                &out.join("PROGRESS.json"),
                &json!({"completed_source_columns":evidence.records.len(),"context_attempts":evidence.attempts,"owners":evidence.owners,"elapsed_seconds":start.elapsed().as_secs_f64()}),
            )?;
        }
        Ok(())
    })();
    let Evidence {
        attempts,
        owners,
        records,
    } = evidence;
    let (closed_contexts, all_closed) = closure_counts(attempts, &owners);
    let peak = host_memory().map(|(_, p)| p);
    let passed = run.is_ok() && records.len() == 72 && attempts == 36 && all_closed && peak.is_ok();
    let report = json!({"schema":SCHEMA,"passed":passed,"accepted":false,"s_parameters":null,"all_order_power":null,
        "qualification_scope":"supplemental original-grid source/index/storage software equivalence, not physical convergence or A-K/frequency acceptance",
        "backend":BACKEND,"diagnostic_executable":std::env::current_exe().map_err(|e|e.to_string())?,
        "production_worker_reference":manifest["production_worker_reference"],"production_worker_executed":false,
        "input_manifest":manifest_path,"canonical04_image":image,"full_xy_image":image,"compact_image":image,"device_ordinal":device,
        "prefix_steps":PREFIX,"block8":0,"source_grid_count":records.len()/4,"source_column_count":records.len(),"array_checks":records.len()*13,
        "owner_thread_protocol":{"context_thread_confined":true,"full_ready_before_compact_constructor":true,
            "constructors_and_global_graph_capture_serialized":true,"both_ready_before_any_advance":true,
            "reply_channel_capacity":0,"only_completed_CPU_vectors_cross_threads":true,"unsafe_Send_or_Sync_added":false,
            "maximum_retained_column_pairs":1,"both_channel_directions_dropped_before_joins":true,
            "both_joins_and_actual_close_receipts_collected_on_logical_failure":true},
        "expected_source_grids":18,"expected_source_columns":72,"expected_array_checks":936,
        "records":records,"cuda_context_attempts":attempts,"closed_contexts":closed_contexts,"owner_receipts":owners.len(),"owners":owners,
        "all_attempted_contexts_explicitly_closed":all_closed,"unknown_constructor_or_cleanup":!all_closed,
        "typed_diagnostic_quota_bytes":QUOTA,"free_host_reserve_bytes":HOST_RESERVE,"measured_process_peak_working_set_bytes":peak.as_ref().ok(),"memory_inventory_failure":peak.as_ref().err(),
        "measured_wall_seconds":start.elapsed().as_secs_f64(),"failure":run.as_ref().err()});
    metaclaw_harp::floquet::worker::atomic_json(&out.join("RESULT.json"), &report)?;
    metaclaw_harp::floquet::worker::atomic_json(
        &out.join("engine-cleanup.json"),
        &json!({"success":all_closed,"receipt":{"cuda_context_attempts":attempts,"closed_contexts":closed_contexts,"owner_receipts":owners.len(),"all_attempted_contexts_explicitly_closed":all_closed,"owners":report["owners"]},
        "engine_identity":{"backend":BACKEND,"executor":"test-only actual18-grid fullXY/compact source proof aggregation","gpu_resources":{"completion_fenced":if attempts>0{Some(all_closed)}else{None},"owned_allocations_freed":if attempts>0{Some(all_closed)}else{None}},"no_cuda_context_attempted":attempts==0}}),
    )?;
    run?;
    if !passed {
        return Err("source-grid proof incomplete or cleanup uncertain".into());
    }
    Ok(())
}

#[test]
fn bounded_pair_storage_refuses_overflow_cap_and_missing_headroom() {
    let largest = retained_bound(380, 658, 290, 1).unwrap();
    assert_eq!(largest, 14_461_453_568);
    assert!(largest < QUOTA);
    assert!(retained_bound(u64::MAX, 2, 290, 1).is_err());
    assert!(admit_quota(largest, 64 << 30, largest + HOST_RESERVE).is_ok());
    assert!(admit_quota(largest, 64 << 30, largest + HOST_RESERVE - 1).is_err());
    assert!(admit_quota(largest, QUOTA - 1, u64::MAX).is_err());
    assert!(admit_quota(QUOTA + 1, 64 << 30, u64::MAX).is_err());
}

#[test]
fn source_request_conversion_rejects_clock_geometry_and_resource_edits() {
    let original = json!({"control_id":null,"backend":BACKEND,"time":{"steps":11784},"geometry_mm":{"lx":2.8},"resources":{"max_memory_bytes":64u64<<30}});
    let mut derived = original.clone();
    derived["control_id"] = json!("CTRL_EMPTY");
    assert!(only_empty_edit(&original, &derived).is_ok());
    for path in ["time", "geometry_mm", "resources"] {
        let mut wrong = derived.clone();
        wrong[path] = Value::Null;
        assert!(only_empty_edit(&original, &wrong).is_err());
    }
    let mut wrong = derived;
    wrong["control_id"] = json!("CTRL_SOLID_PEC");
    assert!(only_empty_edit(&original, &wrong).is_err());
}

#[test]
fn source_activity_and_exact_bits_do_not_confuse_tiny_signal_or_signed_zero() {
    assert_eq!(signal("tiny", [0., -0., f64::from_bits(1)])["passed"], true);
    assert_eq!(signal("zero", [0., -0.])["passed"], false);
    assert_eq!(signal("bad", [1., f64::NAN])["passed"], false);
    assert_eq!(
        compare("signed_zero", [0.].into_iter(), [-0.].into_iter()).unwrap()["passed"],
        false
    );
    assert_eq!(
        compare(
            "nonfinite",
            [f64::INFINITY].into_iter(),
            [f64::INFINITY].into_iter()
        )
        .unwrap()["passed"],
        false
    );
    assert_eq!(
        compare(
            "tiny",
            [f64::from_bits(1)].into_iter(),
            [f64::from_bits(1)].into_iter()
        )
        .unwrap()["passed"],
        true
    );
}

#[test]
fn cleanup_does_not_upgrade_unknown_constructor_or_close() {
    let known = json!({"cleanup":{"gpu_resources":{"completion_fenced":true,"owned_allocations_freed":true}}});
    assert!(closed(&known));
    assert_eq!(closure_counts(1, std::slice::from_ref(&known)), (1, true));
    assert_eq!(closure_counts(2, std::slice::from_ref(&known)), (1, false));
    assert!(!closed(
        &json!({"cleanup":null,"cleanup_failure":"unknown"})
    ));
    let mut uncertain = known;
    uncertain["cleanup"]["gpu_resources"]["owned_allocations_freed"] = json!(false);
    assert!(!closed(&uncertain));
}

#[test]
fn activity_probes_allow_boundary_cancellation_but_require_incident_fields() {
    let plan = Plan::new(super::super::tests::request(ModelKind::Empty, [4, 6, 64])).unwrap();
    let nxy = plan.request.grid.nx * plan.request.grid.ny;
    let mut data = DiagnosticOutputs {
        fields: core::array::from_fn(|_| vec![0.; plan.request.grid.cells()]),
        plane_integrals: vec![C::new(1., 0.); 12 * nxy],
        loss_integrals: Vec::new(),
        completed_steps: PREFIX,
    };
    for column in 0..4 {
        let port = column / 2;
        let pol = column % 2;
        let inside = if port == 0 {
            plan.source_k[port] - 1
        } else {
            plan.source_k[port] + 1
        };
        let mk = plan.monitor_k[port];
        let hc = if pol == 0 { 4 } else { 3 };
        data.fields[pol][inside * nxy..(inside + 1) * nxy].fill(1.);
        data.fields[hc][inside * nxy..(inside + 1) * nxy].fill(1.);
        data.fields[pol][mk * nxy..(mk + 1) * nxy].fill(1.);
        data.fields[hc][(mk - 1) * nxy..(mk + 1) * nxy].fill(1.);
        assert_eq!(coverage(&plan, column, &data).unwrap()["passed"], true);
        data.fields[hc][mk * nxy..(mk + 1) * nxy].fill(0.);
        assert_eq!(coverage(&plan, column, &data).unwrap()["passed"], false);
    }
}

#[test]
fn rendezvous_owner_closes_on_its_creating_thread_after_all_failure_paths() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct FakeOwner {
        thread: std::thread::ThreadId,
        closes: Arc<AtomicUsize>,
        // Deliberately !Send, like the real Rc-owned CUDA arena.
        marker: std::rc::Rc<()>,
    }
    impl ColumnEngine for FakeOwner {
        fn run_column(
            &mut self,
            _: &Plan,
            _: usize,
            _: Instant,
            _: &Path,
        ) -> Result<ColumnObservations, String> {
            Err("synthetic protocol fixture has no solver".into())
        }
        fn close(&mut self) -> Result<Value, String> {
            assert_eq!(self.thread, std::thread::current().id());
            assert_eq!(std::rc::Rc::strong_count(&self.marker), 1);
            self.closes.fetch_add(1, Ordering::SeqCst);
            Ok(
                json!({"gpu_resources":{"completion_fenced":true,"owned_allocations_freed":true},
                "scope":"synthetic CPU-only thread-protocol fixture; no GPU"}),
            )
        }
        fn identity(&self) -> Value {
            json!({"scope":"synthetic CPU-only owner; no CUDA"})
        }
    }
    // Normal parent close, diagnostic error, lost Ready receiver and lost
    // Prefix receiver must all close exactly once on the constructing thread.
    for case in 0..4 {
        let closes = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            let (commands_tx, commands_rx) = mpsc::sync_channel(0);
            let (reply_tx, reply_rx) = mpsc::sync_channel(0);
            let owner = scope.spawn(|| {
                serve_owner(
                    || {
                        Ok(FakeOwner {
                            thread: std::thread::current().id(),
                            closes: Arc::clone(&closes),
                            marker: std::rc::Rc::new(()),
                        })
                    },
                    |engine, _| {
                        assert_eq!(engine.thread, std::thread::current().id());
                        if case == 1 {
                            Err("synthetic diagnostic failure".into())
                        } else {
                            Ok(DiagnosticOutputs {
                                fields: core::array::from_fn(|_| Vec::new()),
                                plane_integrals: Vec::new(),
                                loss_integrals: Vec::new(),
                                completed_steps: PREFIX,
                            })
                        }
                    },
                    commands_rx,
                    reply_tx,
                    "synthetic",
                    "fixture",
                )
            });
            if case != 2 {
                ready(&reply_rx).unwrap();
                if case == 3 {
                    commands_tx.send(0).unwrap();
                } else {
                    assert_eq!(prefix(&commands_tx, &reply_rx, 0).is_ok(), case == 0);
                }
            }
            drop(commands_tx);
            drop(reply_rx);
            let end = owner.join().unwrap();
            assert!(closed(end.receipt.as_ref().unwrap()));
            assert_eq!(end.failure.is_none(), case == 0);
        });
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }
    std::thread::scope(|scope| {
        let (commands_tx, commands_rx) = mpsc::sync_channel(0);
        let (reply_tx, reply_rx) = mpsc::sync_channel(0);
        let owner = scope.spawn(|| {
            serve_owner::<FakeOwner>(
                || Err("synthetic constructor uncertainty".into()),
                |_, _| unreachable!(),
                commands_rx,
                reply_tx,
                "synthetic",
                "fixture",
            )
        });
        assert!(ready(&reply_rx).is_err());
        drop(commands_tx);
        drop(reply_rx);
        let end = owner.join().unwrap();
        assert!(end.receipt.is_none());
        assert!(end.failure.is_some());
        assert_eq!(closure_counts(1, &[]), (0, false));
    });
    // Exercise the exact paired dispatcher used by the native proof, including
    // the constructor/capture barrier and cleanup after a comparison failure.
    for mismatch in [false, true] {
        let phase = AtomicUsize::new(0);
        let full_columns = AtomicUsize::new(0);
        let compact_columns = AtomicUsize::new(0);
        let closes = Arc::new(AtomicUsize::new(0));
        let make = || FakeOwner {
            thread: std::thread::current().id(),
            closes: Arc::clone(&closes),
            marker: std::rc::Rc::new(()),
        };
        let output = || DiagnosticOutputs {
            fields: core::array::from_fn(|_| Vec::new()),
            plane_integrals: Vec::new(),
            loss_integrals: Vec::new(),
            completed_steps: PREFIX,
        };
        let mut attempts = 0;
        let mut owners = Vec::new();
        let mut compared = 0;
        let result = paired_sources(
            OwnerSpec {
                make: || {
                    assert_eq!(phase.fetch_add(1, Ordering::SeqCst), 0);
                    Ok(make())
                },
                advance: |engine: &mut FakeOwner, column| {
                    assert_eq!(engine.thread, std::thread::current().id());
                    assert_eq!(phase.load(Ordering::SeqCst), 2);
                    assert_eq!(full_columns.fetch_add(1, Ordering::SeqCst), column);
                    Ok(output())
                },
                route: "synthetic_full",
            },
            OwnerSpec {
                make: || {
                    assert_eq!(phase.fetch_add(1, Ordering::SeqCst), 1);
                    Ok(make())
                },
                advance: |engine: &mut FakeOwner, column| {
                    assert_eq!(engine.thread, std::thread::current().id());
                    assert_eq!(phase.load(Ordering::SeqCst), 2);
                    assert_eq!(compact_columns.fetch_add(1, Ordering::SeqCst), column);
                    Ok(output())
                },
                route: "synthetic_compact",
            },
            "synthetic",
            &mut attempts,
            &mut owners,
            |column, a, b| {
                assert_eq!(a.completed_steps, PREFIX);
                assert_eq!(b.completed_steps, PREFIX);
                compared += 1;
                if mismatch && column == 1 {
                    Err("synthetic comparison failure".into())
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(result.is_err(), mismatch);
        assert_eq!(compared, if mismatch { 2 } else { 4 });
        assert_eq!(closes.load(Ordering::SeqCst), 2);
        assert_eq!(closure_counts(attempts, &owners), (2, true));
        assert_ne!(owners[0]["owning_thread"], owners[1]["owning_thread"]);
    }
}
