//! A job-wide, memory-weighted queue. Only the coordinator invokes caller hooks.
use super::{Compiled, Result};
use crate::{observe::Complex64, two_port};
use serde_json::{Value, json};
use std::{
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

/// Placement of native-run threads (PG-1). `choose` is called on the
/// dispatching thread at each admission, in admission order, with the run's
/// slot (the lowest slot no active run holds; a slot is released when its
/// run's result arrives) and the slots of the other active runs; it returns a
/// placement token. `apply` is called first on that run's own thread with the
/// token, before the run creates any solver thread (those inherit the
/// placement). The layout worker binary registers a Windows processor-group
/// placement here; this crate stays free of unsafe code and platform calls.
/// Placement is scheduling only: no input, order or result depends on it.
#[derive(Clone, Copy, Debug)]
pub struct NativeRunPlacement {
    pub choose: fn(usize, &[usize]) -> usize,
    pub apply: fn(usize),
}

static NATIVE_RUN_PLACEMENT: OnceLock<NativeRunPlacement> = OnceLock::new();

/// Register the native-run placement once per process; false if one is set.
pub fn set_native_run_placement(placement: NativeRunPlacement) -> bool {
    NATIVE_RUN_PLACEMENT.set(placement).is_ok()
}

pub(super) struct ParallelLevels {
    pub levels: Vec<(two_port::TwoPortRun, f64)>,
    pub report: Value,
}

struct Column {
    native: two_port::TwoPortRun,
    short_voltage: Vec<Vec<Complex64>>,
    short_source: Vec<Complex64>,
}

#[derive(Clone, Copy)]
struct Work {
    group: usize,
    level: usize,
    driven: usize,
    first: usize,
    ports: usize,
}

struct DeviceBudget {
    ordinal: usize,
    name: String,
    free_bytes: u64,
    total_bytes: u64,
    weights: Vec<u64>,
}

#[cfg(feature = "canonical-cuda")]
fn device_budget(ordinal: usize, weights: Vec<u64>) -> Result<DeviceBudget> {
    let snapshot = metaclaw_cuda_driver::driver::resource_probe(ordinal as i32)
        .map_err(|error| format!("CUDA device {ordinal} admission failed: {error:?}"))?;
    Ok(DeviceBudget {
        ordinal,
        name: snapshot.device_name,
        free_bytes: snapshot.free_bytes as u64,
        total_bytes: snapshot.total_bytes as u64,
        weights,
    })
}

#[cfg(not(feature = "canonical-cuda"))]
fn device_budget(ordinal: usize, _: Vec<u64>) -> Result<DeviceBudget> {
    Err(format!(
        "CUDA device {ordinal} requested, but this worker was built without canonical-cuda; no CPU fallback"
    ))
}

/// Flatten group / mesh / excitation work under one allocation budget. Compact
/// each history before releasing its reservation; only spectra and summaries
/// remain queued for deterministic assembly.
pub(super) fn run(
    prepared: &[Vec<Compiled>],
    start: Instant,
    max_wall: f64,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(&str, f64),
) -> Result<ParallelLevels> {
    let level_count = prepared[0].len();
    let resources = &prepared[0][0].mesh["resource_resolution"];
    let parallel_runs = resources["parallel_runs_resolved"]
        .as_u64()
        .ok_or("Missing resolved parallel run budget")? as usize;
    let memory = resources["memory_limit_bytes_resolved"]
        .as_u64()
        .ok_or("Missing resolved memory budget")?;
    let mut work = Vec::new();
    let mut weights = Vec::new();
    let mut device_weights = Vec::new();
    let mut cuda_ordinal = None;
    let mut retained_spectral_bytes = 0u64;
    for (group_index, group) in prepared.iter().enumerate() {
        for (level_index, level) in group.iter().enumerate() {
            let admitted = two_port::admit(&level.native).map_err(|e| e.to_string())?;
            let ports = admitted.cases.len();
            // Unlike the two-port compatibility path, N-port columns retain
            // growing dense spectra while other runs proceed. Reserve their
            // worst-case compact storage and the assembled/serialized matrices
            // for the entire job before spending the active-run budget.
            if ports > 2 {
                let n = u64::try_from(ports).map_err(|_| "Port count exceeds memory accounting")?;
                let nf = u64::try_from(admitted.frequencies.len())
                    .map_err(|_| "Frequency count exceeds memory accounting")?;
                let bytes = n
                    .checked_mul(n)
                    .and_then(|v| v.checked_mul(nf))
                    .and_then(|v| {
                        n.checked_mul(64)
                            .and_then(|c| c.checked_add(1024))
                            .and_then(|c| v.checked_mul(c))
                    })
                    .ok_or("N-port retained spectral storage exceeds memory accounting")?;
                retained_spectral_bytes = retained_spectral_bytes
                    .checked_add(bytes)
                    .ok_or("N-port retained spectral storage exceeds memory accounting")?;
            }
            if let Some(modes) = level
                .native
                .get("line_mode_probes")
                .and_then(Value::as_array)
            {
                // Modal conversion needs the ordinary midpoint histories and
                // compact device DFTs until every excitation at this level joins.
                let n = ports as u64;
                let m = modes.len() as u64;
                let steps = admitted.steps as u64;
                let bytes = n
                    .checked_mul(steps)
                    .and_then(|v| {
                        n.checked_mul(24)
                            .and_then(|row| row.checked_add(24))
                            .and_then(|row| v.checked_mul(row))
                    })
                    .and_then(|history| {
                        n.checked_mul(m)
                            .and_then(|v| v.checked_mul(admitted.frequencies.len() as u64))
                            .and_then(|v| v.checked_mul(9 * 16 * 2))
                            .and_then(|spectra| history.checked_add(spectra))
                    })
                    .ok_or("Line-mode retained history or DFT exceeds memory accounting")?;
                retained_spectral_bytes = retained_spectral_bytes
                    .checked_add(bytes)
                    .ok_or("Line-mode retained history exceeds memory accounting")?;
            }
            let first = work.len();
            for driven in 0..ports {
                work.push(Work {
                    group: group_index,
                    level: level_index,
                    driven,
                    first,
                    ports,
                });
            }
            let weight = admitted.estimated_bytes.ceil() as u64;
            weights.extend(std::iter::repeat_n(weight, ports));
            if let two_port::Device::Cuda(ordinal) = admitted.settings.device {
                if cuda_ordinal.is_some_and(|previous| previous != ordinal) {
                    return Err("One layout job must use one CUDA device".into());
                }
                cuda_ordinal = Some(ordinal);
                let bytes = two_port::estimated_device_bytes(&admitted)
                    .map_err(|error| error.to_string())? as u64;
                device_weights.extend(std::iter::repeat_n(bytes, ports));
            }
        }
    }
    let device = cuda_ordinal
        .map(|ordinal| device_budget(ordinal, device_weights))
        .transpose()?;
    let mut device_runs = vec![Value::Null; weights.len()];
    let mut levels: Vec<Option<(two_port::TwoPortRun, f64)>> =
        (0..prepared.len() * level_count).map(|_| None).collect();
    let run_memory = memory
        .checked_sub(retained_spectral_bytes)
        .filter(|value| *value > 0)
        .ok_or("N-port retained spectral storage exceeds the resolved job memory budget")?;
    let scheduled = dispatch(
        QueueBudget {
            weights: &weights,
            parallel_runs,
            memory_bytes: run_memory,
            device: device
                .as_ref()
                .map(|d| (d.weights.as_slice(), d.free_bytes)),
            start,
            max_wall,
        },
        cancel,
        progress,
        &|index, cancelled, update| {
            let item = work[index];
            let mut input = prepared[item.group][item.level].native.clone();
            let remaining = max_wall - start.elapsed().as_secs_f64();
            if remaining <= 0. {
                return Err("Layout EM wall deadline exceeded".into());
            }
            input["settings"]["max_wall_s"] = json!(remaining);
            let mut native = two_port::run_excitation(
                &input,
                item.driven,
                two_port::Control {
                    progress: Some(update),
                    cancel: Some(cancelled),
                },
            )
            .map_err(|e| e.to_string())?;
            let excitation = &mut native.excitations[0];
            let (short_voltage, short_source) = if level_count == 1 {
                (Vec::new(), Vec::new())
            } else {
                let count = excitation.history.len() * 3 / 4;
                two_port::spectra_n(
                    &excitation.history[..count],
                    excitation.driven,
                    &native.frequencies,
                    native.dt,
                    native.reference_ohms[excitation.driven],
                )
            };
            if input.get("line_mode_probes").is_none() {
                excitation.history = Vec::new();
            }
            Ok(Column {
                native,
                short_voltage,
                short_source,
            })
        },
        &mut |index, columns| {
            let item = work[index];
            let range = item.first..item.first + item.ports;
            if range.clone().any(|i| columns[i].is_none()) {
                return Ok(());
            }
            if cancel() {
                return Err("Layout EM cancelled during result assembly".into());
            }
            if start.elapsed().as_secs_f64() >= max_wall {
                return Err("Layout EM wall deadline exceeded".into());
            }
            let columns: Vec<Column> = range
                .clone()
                .map(|i| columns[i].take().ok_or("Missing port excitation"))
                .collect::<std::result::Result<_, _>>()?;
            if let Some(device) = &device {
                for (offset, column) in columns.iter().enumerate() {
                    let record = column.native.to_json();
                    let run_index = item.first + offset;
                    device_runs[run_index] = json!({
                        "frequency_group_index": item.group,
                        "discretization": (["base", "half_step", "boundary"][item.level]),
                        "excitation": format!("P{}", offset + 1),
                        "device_ordinal": device.ordinal,
                        "device_name": device.name,
                        "device_peak_bytes": record["memory_bytes"]["device_peak"],
                        "reserved_device_bytes": device.weights[run_index],
                    });
                }
            }
            let mut voltage = vec![
                vec![vec![Complex64::default(); item.ports]; item.ports];
                columns[0].short_voltage.len()
            ];
            let mut source = voltage.clone();
            for (driven, column) in columns.iter().enumerate() {
                for f in 0..voltage.len() {
                    for (port, row) in voltage[f].iter_mut().enumerate() {
                        row[driven] = column.short_voltage[f][port];
                    }
                    source[f][driven][driven] = column.short_source[f];
                }
            }
            let native = two_port::combine_excitations(
                &prepared[item.group][item.level].native,
                columns.into_iter().map(|column| column.native).collect(),
            )
            .map_err(|e| e.to_string())?;
            native
                .passivity_max_singular_value
                .ok_or("Native passivity measurement missing")?;
            native
                .reciprocity_observed
                .ok_or("Native reciprocity measurement missing")?;
            if native.excitations.iter().any(|e| {
                e.peak_sampled_field_energy_j <= 0. || !e.peak_sampled_field_energy_j.is_finite()
            }) {
                return Err("Native field-energy peak is absent".into());
            }
            let delta = if level_count == 1 {
                0.
            } else {
                let shorter =
                two_port::extract_scattering_n(&voltage, &source, &native.reference_ohms, 1e12)
                    .map_err(|e| format!("Window extraction: {e:?}"))?;
                super::solve::difference(
                    &native
                        .scattering
                        .as_ref()
                        .ok_or("Missing native scattering matrix")?
                        .s,
                    &shorter.s,
                )
            };
            levels[item.group * level_count + item.level] = Some((native, delta));
            Ok(())
        },
    )?;
    if scheduled.outputs.iter().any(Option::is_some) {
        return Err("Unassembled native excitation results".into());
    }
    let mut report = json!({
        "peak_concurrent_runs": scheduled.peak_concurrent_runs,
        "peak_estimated_bytes_in_flight": scheduled.peak_estimated_bytes + retained_spectral_bytes,
        "native_run_wall_seconds": scheduled.wall_seconds.iter().enumerate().map(|(i, seconds)| json!({
            "frequency_group_index": work[i].group,
            "discretization": (["base", "half_step", "boundary"][work[i].level]),
            "excitation": format!("P{}", work[i].driven + 1),
            "wall_seconds": seconds,
        })).collect::<Vec<_>>(),
    });
    if retained_spectral_bytes > 0 {
        report["peak_estimated_native_run_bytes_in_flight"] = json!(scheduled.peak_estimated_bytes);
        report["estimated_retained_spectral_bytes"] = json!(retained_spectral_bytes);
        report["native_run_memory_budget_bytes"] = json!(run_memory);
    }
    if let Some(device) = device {
        let object = report.as_object_mut().expect("report object");
        object.extend(json!({
            "device_ordinal": device.ordinal,
            "device_name": device.name,
            "device_memory_free_bytes_at_admission": device.free_bytes,
            "device_memory_total_bytes": device.total_bytes,
            "peak_estimated_device_bytes_in_flight": scheduled.peak_device_bytes,
            "device_memory_peak_scope": "Conservative allocation reservations in flight; not process GPU memory sampling",
            "device_runs": device_runs,
        }).as_object().expect("device report object").clone());
    }
    Ok(ParallelLevels {
        levels: levels
            .into_iter()
            .collect::<Option<_>>()
            .ok_or("Missing layout mesh results")?,
        report,
    })
}

pub(super) struct Scheduled<T> {
    pub outputs: Vec<Option<T>>,
    pub wall_seconds: Vec<f64>,
    pub peak_concurrent_runs: usize,
    pub peak_estimated_bytes: u64,
    pub peak_device_bytes: u64,
}

struct Stop {
    flag: AtomicBool,
    first_error: Mutex<Option<String>>,
    start: Instant,
    max_wall: f64,
}

impl Stop {
    fn fail(&self, error: String) {
        let mut first = self.first_error.lock().expect("layout error lock");
        if first.is_none() {
            *first = Some(error);
        }
        // Publish the cause before asking any sibling to cancel.
        self.flag.store(true, Ordering::Release);
    }

    fn cancelled(&self) -> bool {
        if self.start.elapsed().as_secs_f64() >= self.max_wall {
            self.fail("Layout EM wall deadline exceeded".into());
        }
        self.flag.load(Ordering::Acquire)
    }
}

/// The queue's work weights and its run, host-memory, device-memory and
/// wall-clock budgets.
struct QueueBudget<'a> {
    weights: &'a [u64],
    parallel_runs: usize,
    memory_bytes: u64,
    device: Option<(&'a [u64], u64)>,
    start: Instant,
    max_wall: f64,
}

/// Called with each completed run index and the outputs gathered so far.
type Accept<'a, T> = dyn FnMut(usize, &mut [Option<T>]) -> Result<()> + 'a;

/// Every weight is the unchanged native allocation estimate, reserved before
/// construction. Completed native buffers must be compacted by `execute` before
/// its result is returned. Queue order never becomes result order.
fn dispatch<T: Send>(
    budget: QueueBudget<'_>,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(&str, f64),
    execute: &(impl Fn(usize, &dyn Fn() -> bool, &mut dyn FnMut(&str, f64)) -> Result<T> + Sync),
    accept: &mut Accept<'_, T>,
) -> Result<Scheduled<T>> {
    let QueueBudget {
        weights,
        parallel_runs,
        memory_bytes,
        device,
        start,
        max_wall,
    } = budget;
    dispatch_placed(
        weights,
        parallel_runs,
        memory_bytes,
        device,
        start,
        max_wall,
        cancel,
        progress,
        execute,
        accept,
        NATIVE_RUN_PLACEMENT.get().copied(),
    )
}

/// `dispatch` with an explicit native-run placement (the registered one in
/// production; a recording one in tests). It repeats `dispatch`'s argument
/// list, so it takes the same two signature lints once more.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn dispatch_placed<T: Send>(
    weights: &[u64],
    parallel_runs: usize,
    memory_bytes: u64,
    device: Option<(&[u64], u64)>,
    start: Instant,
    max_wall: f64,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(&str, f64),
    execute: &(impl Fn(usize, &dyn Fn() -> bool, &mut dyn FnMut(&str, f64)) -> Result<T> + Sync),
    accept: &mut dyn FnMut(usize, &mut [Option<T>]) -> Result<()>,
    placement: Option<NativeRunPlacement>,
) -> Result<Scheduled<T>> {
    if weights.is_empty() || parallel_runs == 0 {
        return Err("Layout EM queue requires work and a positive run budget".into());
    }
    if weights.iter().any(|&weight| weight > memory_bytes) {
        return Err("Native allocation estimate exceeds the resolved job memory budget".into());
    }
    if let Some((device_weights, limit)) = device
        && (device_weights.len() != weights.len()
            || device_weights
                .iter()
                .any(|&weight| weight == 0 || weight > limit))
    {
        return Err("CUDA allocation estimate exceeds free device memory or is invalid; no CPU fallback".into());
    }
    let stop = Stop {
        flag: AtomicBool::new(false),
        first_error: Mutex::new(None),
        start,
        max_wall,
    };
    let fractions: Vec<_> = weights.iter().map(|_| AtomicU64::new(0)).collect();
    let running = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let mut peak_bytes = 0;
    let mut peak_device_bytes = 0;
    let mut outputs: Vec<Option<T>> = (0..weights.len()).map(|_| None).collect();
    let mut wall_seconds = vec![0.; weights.len()];
    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        let mut handles = Vec::new();
        let mut pending: Vec<_> = (0..weights.len()).collect();
        let mut active = 0;
        let mut reserved = 0u64;
        let mut device_reserved = 0u64;
        let mut completed = 0;
        let mut last_progress = -1.;
        let mut slot_of = vec![0usize; weights.len()];
        let mut busy_slots: Vec<usize> = Vec::new();
        loop {
            if cancel() {
                stop.fail("Layout EM cancelled before or during native propagation".into());
            }
            if !stop.cancelled() {
                while active < parallel_runs {
                    let Some(position) = pending.iter().position(|&i| {
                        weights[i] <= memory_bytes - reserved
                            && device.is_none_or(|(weights, limit)| {
                                weights[i] <= limit - device_reserved
                            })
                    }) else {
                        break;
                    };
                    let index = pending.remove(position);
                    let (tx, stop, fractions, running, peak) =
                        (tx.clone(), &stop, &fractions, &running, &peak);
                    // Recheck after every admission: a sibling may just have failed.
                    if stop.cancelled() {
                        break;
                    }
                    let slot = (0..).find(|s| !busy_slots.contains(s)).expect("free slot");
                    // Chosen here, in admission order, so a placement sees
                    // exactly the runs admitted before this one and still active.
                    let placed = placement.map(|p| (p.apply, (p.choose)(slot, &busy_slots)));
                    let handle = std::thread::Builder::new()
                        .name(format!("layout-native-{index}"))
                        .spawn_scoped(scope, move || {
                            if let Some((apply, token)) = placed {
                                apply(token);
                            }
                            let count = running.fetch_add(1, Ordering::AcqRel) + 1;
                            peak.fetch_max(count, Ordering::AcqRel);
                            let mark = Instant::now();
                            let result =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    if stop.cancelled() {
                                        return Err(
                                            "Layout native run cancelled before construction"
                                                .into(),
                                        );
                                    }
                                    execute(index, &|| stop.cancelled(), &mut |_, value| {
                                        if value.is_finite() {
                                            fractions[index].fetch_max(
                                                value.clamp(0., 1.).to_bits(),
                                                Ordering::Relaxed,
                                            );
                                        }
                                    })
                                }))
                                .unwrap_or_else(|_| Err("Layout native worker panicked".into()));
                            if let Err(error) = &result {
                                stop.fail(error.clone());
                            } else {
                                fractions[index].store(1f64.to_bits(), Ordering::Relaxed);
                            }
                            running.fetch_sub(1, Ordering::AcqRel);
                            let _ = tx.send((index, result, mark.elapsed().as_secs_f64()));
                        });
                    match handle {
                        Ok(handle) => {
                            handles.push(handle);
                            slot_of[index] = slot;
                            busy_slots.push(slot);
                            active += 1;
                            reserved += weights[index];
                            peak_bytes = peak_bytes.max(reserved);
                            if let Some((device_weights, _)) = device {
                                device_reserved += device_weights[index];
                                peak_device_bytes = peak_device_bytes.max(device_reserved);
                            }
                        }
                        Err(error) => {
                            stop.fail(format!("Cannot start layout native worker: {error}"));
                            break;
                        }
                    }
                }
            }
            let fraction = fractions
                .iter()
                .map(|f| f64::from_bits(f.load(Ordering::Relaxed)))
                .sum::<f64>()
                / weights.len() as f64;
            if fraction != last_progress {
                progress("native_runs", fraction);
                last_progress = fraction;
            }
            if active == 0 && (stop.cancelled() || completed == weights.len()) {
                break;
            }
            match rx.recv_timeout(Duration::from_millis(10)) {
                Ok((index, result, seconds)) => {
                    active -= 1;
                    busy_slots.retain(|&slot| slot != slot_of[index]);
                    reserved -= weights[index];
                    if let Some((device_weights, _)) = device {
                        device_reserved -= device_weights[index];
                    }
                    completed += 1;
                    wall_seconds[index] = seconds;
                    if let Ok(result) = result {
                        outputs[index] = Some(result);
                        if let Err(error) = accept(index, &mut outputs) {
                            stop.fail(error);
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    stop.fail("Layout native result channel disconnected".into());
                    break;
                }
            }
        }
        for handle in handles {
            if handle.join().is_err() {
                stop.fail("Layout native worker panicked during completion".into());
            }
        }
    });
    if let Some(error) = stop.first_error.into_inner().expect("layout error lock") {
        return Err(error);
    }
    Ok(Scheduled {
        outputs,
        wall_seconds,
        peak_concurrent_runs: peak.load(Ordering::Relaxed),
        peak_estimated_bytes: peak_bytes,
        peak_device_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schedule<T: Send>(
        budget: QueueBudget<'_>,
        cancel: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(&str, f64),
        execute: &(impl Fn(usize, &dyn Fn() -> bool, &mut dyn FnMut(&str, f64)) -> Result<T> + Sync),
    ) -> Result<Scheduled<T>> {
        dispatch(budget, cancel, progress, execute, &mut |_, _| Ok(()))
    }

    #[test]
    fn queue_bounds_memory_and_runs_and_restores_order() {
        let weights = [4, 7, 4, 3, 6];
        let usage = Mutex::new((0u64, 0usize, 0u64, 0usize));
        let result = schedule(
            QueueBudget {
                weights: &weights,
                parallel_runs: 3,
                memory_bytes: 10,
                device: None,
                start: Instant::now(),
                max_wall: 5.,
            },
            &|| false,
            &mut |_, _| {},
            &|i, _, _| {
                {
                    let mut state = usage.lock().unwrap();
                    state.0 += weights[i];
                    state.1 += 1;
                    state.2 = state.2.max(state.0);
                    state.3 = state.3.max(state.1);
                    assert!(state.0 <= 10 && state.1 <= 3);
                }
                std::thread::sleep(Duration::from_millis(15));
                let mut state = usage.lock().unwrap();
                state.0 -= weights[i];
                state.1 -= 1;
                Ok(i)
            },
        )
        .unwrap();
        assert_eq!(
            result.outputs,
            vec![Some(0), Some(1), Some(2), Some(3), Some(4)]
        );
        assert!(result.peak_estimated_bytes <= 10);
        assert!(result.peak_concurrent_runs <= 3);
        assert!(result.peak_concurrent_runs >= 2);
        assert!(result.wall_seconds.iter().all(|v| *v > 0.));
        assert_eq!(usage.lock().unwrap().0, 0);
    }

    #[test]
    fn progress_includes_queued_runs_in_the_mean() {
        let observed = AtomicBool::new(false);
        let mut values = Vec::new();
        schedule(
            QueueBudget {
                weights: &[1, 1],
                parallel_runs: 1,
                memory_bytes: 2,
                device: None,
                start: Instant::now(),
                max_wall: 5.,
            },
            &|| false,
            &mut |_, f| {
                values.push(f);
                if f == 0.25 {
                    observed.store(true, Ordering::Release);
                }
            },
            &|i, cancelled, update| {
                update("solve", 0.5);
                if i == 0 {
                    while !observed.load(Ordering::Acquire) && !cancelled() {
                        std::thread::yield_now();
                    }
                    assert!(observed.load(Ordering::Acquire));
                }
                Ok(i)
            },
        )
        .unwrap();
        assert!(values.contains(&0.25));
        assert_eq!(values.last(), Some(&1.));
        assert!(values.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn first_error_cancels_every_sibling_and_stops_the_queue() {
        let started = AtomicUsize::new(0);
        let closed = AtomicUsize::new(0);
        let error = schedule(
            QueueBudget {
                weights: &[1; 8],
                parallel_runs: 3,
                memory_bytes: 3,
                device: None,
                start: Instant::now(),
                max_wall: 5.,
            },
            &|| false,
            &mut |_, _| {},
            &|i, cancelled, _| -> Result<()> {
                started.fetch_add(1, Ordering::AcqRel);
                if i == 0 {
                    while started.load(Ordering::Acquire) != 3 && !cancelled() {
                        std::thread::yield_now();
                    }
                    closed.fetch_add(1, Ordering::AcqRel);
                    return Err("originating native failure".into());
                }
                while !cancelled() {
                    std::thread::yield_now();
                }
                closed.fetch_add(1, Ordering::AcqRel);
                Err("sibling cancellation".into())
            },
        )
        .err()
        .unwrap();
        assert_eq!(error, "originating native failure");
        assert_eq!(started.load(Ordering::Acquire), 3);
        assert_eq!(closed.load(Ordering::Acquire), 3);
    }

    #[test]
    fn extraction_error_stops_in_flight_and_queued_runs() {
        let started = AtomicUsize::new(0);
        let closed = AtomicUsize::new(0);
        let error = dispatch(
            QueueBudget {
                weights: &[1; 6],
                parallel_runs: 2,
                memory_bytes: 2,
                device: None,
                start: Instant::now(),
                max_wall: 5.,
            },
            &|| false,
            &mut |_, _| {},
            &|i, cancelled, _| -> Result<usize> {
                started.fetch_add(1, Ordering::AcqRel);
                if i == 0 {
                    while started.load(Ordering::Acquire) < 2 && !cancelled() {
                        std::thread::yield_now();
                    }
                    return Ok(i);
                }
                while !cancelled() {
                    std::thread::yield_now();
                }
                closed.fetch_add(1, Ordering::AcqRel);
                Err("sibling cancelled".into())
            },
            &mut |_, _| Err("first extraction error".into()),
        )
        .err()
        .unwrap();
        assert_eq!(error, "first extraction error");
        assert_eq!(started.load(Ordering::Acquire), 2);
        assert_eq!(closed.load(Ordering::Acquire), 1);
    }

    #[test]
    fn user_cancel_and_job_deadline_join_in_flight_runs() {
        for deadline in [false, true] {
            let started = AtomicUsize::new(0);
            let closed = AtomicUsize::new(0);
            let error = schedule(
                QueueBudget {
                    weights: &[1; 8],
                    parallel_runs: 3,
                    memory_bytes: 3,
                    device: None,
                    start: Instant::now(),
                    max_wall: if deadline { 0.05 } else { 5. },
                },
                &|| !deadline && started.load(Ordering::Acquire) == 3,
                &mut |_, _| {},
                &|_, cancelled, _| -> Result<()> {
                    started.fetch_add(1, Ordering::AcqRel);
                    while !cancelled() {
                        std::thread::yield_now();
                    }
                    closed.fetch_add(1, Ordering::AcqRel);
                    Err("native cancellation".into())
                },
            )
            .err()
            .unwrap();
            assert!(
                error.contains(if deadline { "deadline" } else { "cancelled" }),
                "{error}"
            );
            assert!(started.load(Ordering::Acquire) <= 3);
            assert_eq!(
                started.load(Ordering::Acquire),
                closed.load(Ordering::Acquire)
            );
        }
    }

    #[test]
    fn overweight_run_and_expired_job_never_start() {
        for overweight in [false, true] {
            let error = schedule(
                QueueBudget {
                    weights: &[2],
                    parallel_runs: 1,
                    memory_bytes: if overweight { 1 } else { 2 },
                    device: None,
                    start: Instant::now() - Duration::from_secs(2),
                    max_wall: 1.,
                },
                &|| false,
                &mut |_, _| {},
                &|_, _, _| -> Result<()> {
                    panic!("must not execute");
                },
            )
            .err()
            .unwrap();
            assert!(error.contains(if overweight {
                "memory budget"
            } else {
                "deadline"
            }));
        }
    }

    #[test]
    fn cuda_queue_reserves_host_and_device_memory_independently() {
        let host_weights = [2, 3, 2, 3];
        let gpu_weights = [6, 4, 6, 4];
        let usage = Mutex::new((0u64, 0u64));
        let scheduled = dispatch(
            QueueBudget {
                weights: &host_weights,
                parallel_runs: 4,
                memory_bytes: 5,
                device: Some((&gpu_weights, 10)),
                start: Instant::now(),
                max_wall: 5.,
            },
            &|| false,
            &mut |_, _| {},
            &|index, _, _| {
                {
                    let mut current = usage.lock().unwrap();
                    current.0 += host_weights[index];
                    current.1 += gpu_weights[index];
                    assert!(current.0 <= 5);
                    assert!(current.1 <= 10);
                }
                std::thread::sleep(Duration::from_millis(20));
                let mut current = usage.lock().unwrap();
                current.0 -= host_weights[index];
                current.1 -= gpu_weights[index];
                Ok(index)
            },
            &mut |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(scheduled.outputs, vec![Some(0), Some(1), Some(2), Some(3)]);
        assert_eq!(scheduled.peak_concurrent_runs, 2);
        assert_eq!(scheduled.peak_estimated_bytes, 5);
        assert_eq!(scheduled.peak_device_bytes, 10);
        assert_eq!(*usage.lock().unwrap(), (0, 0));
    }

    #[test]
    fn cuda_queue_refuses_an_overweight_run_without_executing() {
        let error = dispatch(
            QueueBudget {
                weights: &[1],
                parallel_runs: 1,
                memory_bytes: 100,
                device: Some((&[11], 10)),
                start: Instant::now(),
                max_wall: 5.,
            },
            &|| false,
            &mut |_, _| {},
            &|_, _, _| -> Result<()> { panic!("CUDA admission must precede execution") },
            &mut |_, _| Ok(()),
        )
        .err()
        .unwrap();
        assert!(error.contains("free device memory"));
        assert!(error.contains("no CPU fallback"));
    }

    // PG-1: placement records. `choose` runs on the dispatching (test) thread,
    // so a thread-local keeps parallel tests apart; `apply` runs on the
    // native-run thread and leaves its token there for `execute` to return.
    thread_local! {
        static CHOSEN: std::cell::RefCell<Vec<(usize, Vec<usize>)>> =
            const { std::cell::RefCell::new(Vec::new()) };
        static APPLIED: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }

    fn record_choice(slot: usize, others: &[usize]) -> usize {
        CHOSEN.with(|chosen| {
            let mut chosen = chosen.borrow_mut();
            chosen.push((slot, others.to_vec()));
            1000 + chosen.len() - 1
        })
    }

    fn record_apply(token: usize) {
        APPLIED.with(|applied| applied.set(Some(token)));
    }

    #[test]
    fn placement_is_chosen_in_admission_order_and_applied_on_the_run_thread() {
        // Run 0 ends at once; run 1 waits for run 2 and run 2 for run 3, so
        // the admissions are exactly: 0 (slot 0), 1 (slot 1), then 2 in the
        // slot run 0 released, then 3 in the slot run 1 released.
        CHOSEN.with(|chosen| chosen.take());
        let started: Vec<_> = (0..4).map(|_| AtomicBool::new(false)).collect();
        let scheduled = dispatch_placed(
            &[1; 4],
            2,
            4,
            None,
            Instant::now(),
            5.,
            &|| false,
            &mut |_, _| {},
            &|index, cancelled, _| -> Result<Option<usize>> {
                started[index].store(true, Ordering::Release);
                if let Some(next) = [None, Some(2), Some(3), None][index] {
                    while !started[next].load(Ordering::Acquire) && !cancelled() {
                        std::thread::yield_now();
                    }
                }
                Ok(APPLIED.with(std::cell::Cell::get))
            },
            &mut |_, _| Ok(()),
            Some(NativeRunPlacement {
                choose: record_choice,
                apply: record_apply,
            }),
        )
        .unwrap();
        let chosen = CHOSEN.with(|chosen| chosen.take());
        assert_eq!(
            chosen,
            vec![(0, vec![]), (1, vec![0]), (0, vec![1]), (1, vec![0])]
        );
        // Each run's own thread received the token chosen at its admission.
        assert_eq!(
            scheduled.outputs,
            vec![
                Some(Some(1000)),
                Some(Some(1001)),
                Some(Some(1002)),
                Some(Some(1003))
            ]
        );
        assert_eq!(scheduled.peak_concurrent_runs, 2);
    }

    #[test]
    fn slots_stay_below_the_run_budget_and_never_collide() {
        CHOSEN.with(|chosen| chosen.take());
        let scheduled = dispatch_placed(
            &[1; 9],
            3,
            9,
            None,
            Instant::now(),
            5.,
            &|| false,
            &mut |_, _| {},
            &|index, _, _| -> Result<Option<usize>> {
                std::thread::sleep(Duration::from_millis(1 + (index as u64 * 7) % 5));
                Ok(APPLIED.with(std::cell::Cell::get))
            },
            &mut |_, _| Ok(()),
            Some(NativeRunPlacement {
                choose: record_choice,
                apply: record_apply,
            }),
        )
        .unwrap();
        let chosen = CHOSEN.with(|chosen| chosen.take());
        assert_eq!(chosen.len(), 9);
        assert_eq!(chosen[..3], [(0, vec![]), (1, vec![0]), (2, vec![0, 1])]);
        for (slot, others) in &chosen {
            assert!(*slot < 3 && others.len() < 3, "{chosen:?}");
            assert!(!others.contains(slot), "{chosen:?}");
            // The lowest slot no other active run holds.
            assert!((0..*slot).all(|s| others.contains(&s)), "{chosen:?}");
        }
        let tokens: Vec<_> = scheduled
            .outputs
            .iter()
            .map(|o| o.unwrap().unwrap())
            .collect();
        assert_eq!(tokens, (1000..1009).collect::<Vec<_>>());
    }

    #[test]
    fn no_placement_calls_nothing_and_keeps_threads_unplaced() {
        CHOSEN.with(|chosen| chosen.take());
        let scheduled = dispatch_placed(
            &[1; 3],
            3,
            3,
            None,
            Instant::now(),
            5.,
            &|| false,
            &mut |_, _| {},
            &|_, _, _| -> Result<Option<usize>> { Ok(APPLIED.with(std::cell::Cell::get)) },
            &mut |_, _| Ok(()),
            None,
        )
        .unwrap();
        assert!(CHOSEN.with(|chosen| chosen.borrow().is_empty()));
        assert_eq!(scheduled.outputs, vec![Some(None); 3]);
    }
}
