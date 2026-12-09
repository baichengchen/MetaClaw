//! Excitation sequence, result record and optional run directory.
use super::{
    Admitted, Clock, Control, EXECUTOR, Execution, FieldCoefficients, IMPLEMENTATION, LEGACY,
    MultiTerminal, MultiTerminalConfig, NScattering, Problem, RESISTANCE_OHM, Real,
    ScatteringError, Settings, Terminal, TwoPortError, extract, pair,
};
use crate::observe::Complex64;
use serde_json::{Map, Value, json};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

/// Device-accumulated line integrals on the E sample clock, before H correction.
#[derive(Clone, Debug, PartialEq)]
pub struct LineModeSpectra {
    pub frequencies_hz: Vec<f64>,
    /// Frequency-major physical integral phasors including dt.
    pub full: Vec<Vec<Complex64>>,
    pub short: Vec<Vec<Complex64>>,
    pub samples: usize,
    pub short_samples: usize,
}

/// One executed excitation. `history[n][port]` is `(V, I, source)` in port
/// order (P1, P2); the driven port carries the Thevenin source, the passive
/// port zero. Times are `(n+1/2)dt`.
#[derive(Clone, Debug, PartialEq)]
pub struct Excitation {
    pub port: String,
    pub driven: usize,
    pub history: Vec<Vec<[f64; 3]>>,
    /// Optional 3V/2H integral history per observed line plane.
    pub line_mode_history: Option<Vec<Vec<f64>>>,
    pub line_mode_spectra: Option<LineModeSpectra>,
    pub electric_energy_j: f64,
    pub magnetic_energy_j: f64,
    /// Maximum native field energy sampled at bounded chunk ends. A lower
    /// sampled peak makes the final/peak decay test more conservative.
    pub peak_sampled_field_energy_j: f64,
    /// `sum|source| dt / R`, the scale of the relative source floor.
    pub source_scale: f64,
}

pub(crate) struct Solved {
    pub(super) excitations: Vec<Excitation>,
    pub(super) voltage: Vec<Vec<Vec<Complex64>>>,
    pub(super) source: Vec<Vec<Vec<Complex64>>>,
    pub(super) source_valid: Vec<Vec<bool>>,
    pub(super) threads_used: usize,
    pub(super) field_precision: &'static str,
    pub(super) cuda_receipts: Vec<Value>,
}

/// Completed evaluation. `voltage[f][p][d]` and `source_current[f][p][d]`
/// are port-by-excitation matrices (only column 0 for a P1-only run).
#[derive(Clone, Debug)]
pub struct TwoPortRun {
    pub design_revision: Value,
    pub compiler_version: Value,
    pub settings: Settings,
    pub frequencies: Vec<f64>,
    pub reference_ohms: Vec<f64>,
    pub dt: f64,
    pub steps: usize,
    pub cells: [usize; 3],
    pub excitations: Vec<Excitation>,
    pub voltage: Vec<Vec<Vec<Complex64>>>,
    pub source_current: Vec<Vec<Vec<Complex64>>>,
    pub source_valid: Vec<Vec<bool>>,
    pub scattering: Option<NScattering>,
    pub s_column: Option<Vec<[Complex64; 2]>>,
    pub reciprocity_observed: Option<f64>,
    pub passivity_max_singular_value: Option<f64>,
    pub runtime_s: Vec<(String, f64)>,
    pub owned_bytes: usize,
    pub allocation_estimate: f64,
    pub threads_used: usize,
    pub native_preparation: Vec<Value>,
}

pub(crate) fn solve<R: Real>(
    admitted: &Admitted<'_>,
    problem: &Problem,
    control: &mut Control<'_>,
    log: &mut Vec<String>,
    timing: &mut Vec<(String, f64)>,
    clock: &Clock,
) -> Result<Solved, TwoPortError> {
    if matches!(admitted.settings.device, super::Device::Cuda(_)) {
        #[cfg(feature = "canonical-cuda")]
        return super::cuda::solve(admitted, problem, control, log, timing, clock);
        #[cfg(not(feature = "canonical-cuda"))]
        return Err(TwoPortError::Unsupported(
            "CUDA two-port execution requires feature canonical-cuda; no CPU fallback".into(),
        ));
    }
    let s = &admitted.settings;
    let owned = problem.coefficients::<R>();
    let coefficients = FieldCoefficients {
        widths: &owned.widths,
        sh: &owned.sh,
        ie: &owned.ie,
        ca: &owned.ca,
        cb: &owned.cb,
        profiles: &owned.profiles,
        pec: &problem.mesh.pec,
    };
    let g = problem
        .ports
        .iter()
        .map(|port| port.g_native::<R>())
        .collect::<Vec<_>>();
    let terminals = problem
        .ports
        .iter()
        .zip(&g)
        .map(|(port, g)| Terminal {
            indices: &port.indices,
            g,
        })
        .collect::<Vec<_>>();
    let n = problem.ports.len();
    let modes = problem.uniform_terminals();
    let count = s.excitation_ports.len();
    let chunk = if s.execution == Execution::ScalarReference {
        1
    } else {
        s.chunk_steps
    };
    let steps = problem.steps;
    let nf = problem.frequencies.len();
    let zero = vec![vec![Complex64::default(); n]; n];
    let (mut voltage, mut source) = (vec![zero.clone(); nf], vec![zero; nf]);
    let mut source_valid = vec![vec![false; n]; nf];
    let mut excitations = Vec::with_capacity(count);
    // CPU line-mode observer (HARP-044). The roster comes from the compiled
    // request only; a request without `line_mode_probes` allocates nothing.
    let line_channels = crate::layout_em::mode::channels(admitted.compiled, &problem.mesh)
        .map_err(TwoPortError::Rejected)?;
    if !line_channels.is_empty() {
        // One FP64 row per step and excitation is retained until extraction.
        let extra = line_channels
            .len()
            .checked_mul(8)
            .and_then(|v| v.checked_add(24))
            .and_then(|v| v.checked_mul(steps))
            .and_then(|v| v.checked_mul(count))
            .ok_or_else(|| {
                TwoPortError::Memory("Line-mode host allocation estimate overflow".into())
            })?;
        if extra as f64 + admitted.estimated_bytes > s.memory_limit_bytes {
            return Err(TwoPortError::Memory(
                "Line-mode CPU histories exceed the explicit host memory budget".into(),
            ));
        }
    }
    for selected in 0..count {
        let driven = s.excitation_ports[selected][1..].parse::<usize>().unwrap() - 1;
        clock.check(control)?;
        let label = format!("P{}", driven + 1);
        control.notify(
            log,
            &format!("{label}_prepare"),
            selected as f64 / count as f64,
        );
        let mark = Instant::now();
        let mut executor = MultiTerminal::new_with_modes(MultiTerminalConfig {
            layout: problem.mesh.layout,
            coefficients,
            dt: problem.dt,
            pulse: &problem.pulses[driven],
            terminals: &terminals,
            resistances: &problem.reference_ohms,
            driven,
            threads: s.cpu_threads,
        }, &modes)
        .map_err(|e| TwoPortError::Rejected(format!("Multi-terminal executor admission: {e:?}")))?;
        if !line_channels.is_empty() {
            executor.prepare_line_probes(&line_channels).map_err(|e| {
                TwoPortError::Rejected(format!("Line-mode CPU observer admission: {e:?}"))
            })?;
        }
        timing.push((format!("{label}_prepare"), mark.elapsed().as_secs_f64()));
        clock.check(control)?;
        let mark = Instant::now();
        control.notify(
            log,
            &format!("{label}_solve"),
            selected as f64 / count as f64,
        );
        let mut peak_sampled_field_energy_j: f64 = 0.;
        while executor.completed_steps() < steps {
            clock.check(control)?;
            let first = executor.completed_steps();
            let n = chunk.min(steps - first);
            executor
                .advance(n)
                .map_err(|e| TwoPortError::Arithmetic(format!("Native chunk refused: {e:?}")))?;
            let (electric, magnetic) = executor.field_energy();
            peak_sampled_field_energy_j = peak_sampled_field_energy_j.max(electric + magnetic);
            if let Some(k) = executor.history()[first..]
                .iter()
                .position(|row| row.iter().flatten().any(|x| !x.is_finite()))
            {
                return Err(TwoPortError::Arithmetic(match s.execution {
                    Execution::ScalarReference => {
                        format!(
                            "Nonfinite terminal state during {label}, step {}",
                            first + k
                        )
                    }
                    Execution::BatchedNative => "Nonfinite native terminal history".into(),
                }));
            }
            if executor.line_probe_history().is_some_and(|rows| {
                rows[first..]
                    .iter()
                    .any(|row| row.iter().any(|x| !x.is_finite()))
            }) {
                return Err(TwoPortError::Arithmetic(format!(
                    "Nonfinite line-mode observation during {label}"
                )));
            }
            let fraction =
                (selected as f64 + executor.completed_steps() as f64 / steps as f64) / count as f64;
            control.notify(log, &format!("{label}_solve"), fraction);
        }
        timing.push((format!("{label}_solve"), mark.elapsed().as_secs_f64()));
        clock.check(control)?;
        let mark = Instant::now();
        let (electric, magnetic) = executor.field_energy();
        let counted = |state: &[f64; 5]| state[4] == steps as f64;
        if executor.completed_steps() != steps || !executor.states().iter().all(counted) {
            return Err(TwoPortError::Arithmetic(
                "Native two-terminal counters do not prove the complete trajectory".into(),
            ));
        }
        let line_history = executor.take_line_probe_history();
        if line_history.as_ref().is_some_and(|rows| {
            rows.len() != steps || rows.iter().any(|row| row.len() != line_channels.len())
        }) {
            return Err(TwoPortError::Arithmetic(
                "Line-mode CPU history does not cover the complete trajectory".into(),
            ));
        }
        let history = executor.into_history();
        let (v, i) = extract::spectra_n(
            &history,
            driven,
            &problem.frequencies,
            problem.dt,
            problem.reference_ohms[driven],
        );
        let source_scale = history.iter().map(|r| r[driven][2].abs()).sum::<f64>() * problem.dt
            / problem.reference_ohms[driven];
        for f in 0..nf {
            for p in 0..n {
                voltage[f][p][driven] = v[f][p];
            }
            source[f][driven][driven] = i[f];
            source_valid[f][driven] = i[f].re.hypot(i[f].im) > s.source_min_relative * source_scale;
        }
        excitations.push(Excitation {
            port: label.clone(),
            driven,
            history,
            line_mode_history: line_history,
            line_mode_spectra: None,
            electric_energy_j: electric,
            magnetic_energy_j: magnetic,
            peak_sampled_field_energy_j,
            source_scale,
        });
        timing.push((format!("{label}transform"), mark.elapsed().as_secs_f64()));
        log.push(format!("{label} complete"));
        clock.check(control)?;
        if !source_valid.iter().all(|v| v[driven]) && !s.throughput_only {
            return Err(TwoPortError::Arithmetic(format!(
                "{label} has frequency samples below the measured source spectrum floor"
            )));
        }
    }
    Ok(Solved {
        excitations,
        voltage,
        source,
        source_valid,
        threads_used: super::executor::workers(problem.mesh.layout.count(true), s.cpu_threads),
        field_precision: R::NAME,
        cuda_receipts: Vec::new(),
    })
}

fn native_preparation(
    problem: &Problem,
    admitted: &Admitted<'_>,
    driven: usize,
    solved: &Solved,
) -> Value {
    let s = &admitted.settings;
    let source = &problem.sources[driven];
    let mut record = json!({
        "implementation": EXECUTOR,
        "algorithm_revision": IMPLEMENTATION,
        "field_precision": solved.field_precision,
        "accumulator_precision": "float64/complex128",
        "cpml_histories": "two derivatives per electric/magnetic component; full rectangular component storage",
        "owned_propagation": true,
        "external_em_imports": false,
        "geometry": {
            "pec_electric_count": problem.mesh.pec.iter().filter(|&&p| p != 0).count(),
            "port_indices": problem.ports[driven].indices,
            "passive_port_indices": if problem.ports.len()==2 {json!(problem.ports[1-driven].indices)} else {json!(problem.ports.iter().enumerate().filter(|(p,_)|*p!=driven).map(|(_,p)| &p.indices).collect::<Vec<_>>())},
            "grid_cells": admitted.cells.iter().product::<usize>(),
            "grid_nodes": admitted.cells.map(|n| n + 1),
            "minimum_relative_epsilon": problem.mesh.minimum_epsilon,
            "minimum_relative_mu": problem.mesh.minimum_mu,
        },
        "effective_cpml": problem.cpml_effective,
        "source_drive": source.origin,
        "source_frequency_hz": source.frequency_hz,
        "source_width_hz": source.width_hz,
        "two_port_execution": {
            "implementation": EXECUTOR, "chunk_steps": s.chunk_steps,
            "cpu_threads_requested": s.cpu_threads, "cpu_threads_observed": solved.threads_used,
            "cuda_graph_resident": false,
        },
        "actual_native_cpu_threads": solved.threads_used,
    });
    if let Some(receipt) = admitted
        .settings
        .excitation_ports
        .iter()
        .position(|p| *p == format!("P{}", driven + 1))
        .and_then(|index| solved.cuda_receipts.get(index))
    {
        record["implementation"] = json!(super::CUDA_EXECUTOR);
        record["two_port_execution"]["implementation"] = json!(super::CUDA_EXECUTOR);
        record["two_port_execution"]["cuda_graph_resident"] = json!(true);
        record["cuda"] = receipt.clone();
    }
    record
}

pub(crate) fn finish(
    admitted: &Admitted<'_>,
    problem: &Problem,
    solved: Solved,
    owned_bytes: usize,
    runtime_s: Vec<(String, f64)>,
) -> Result<TwoPortRun, TwoPortError> {
    let s = &admitted.settings;
    let count = s.excitation_ports.len();
    let (mut scattering, mut s_column, mut reciprocity, mut passivity) = (None, None, None, None);
    if !s.throughput_only && count == problem.ports.len() {
        let extracted = extract::extract_scattering_n(
            &solved.voltage,
            &solved.source,
            &problem.reference_ohms,
            1e12,
        )
        .map_err(|e| {
            TwoPortError::Arithmetic(match e {
                ScatteringError::Invalid(m) => m.to_string(),
                ScatteringError::IllConditioned => {
                    "Incident basis ill-conditioned or rank deficient".into()
                }
            })
        })?;
        if extracted
            .s
            .iter()
            .flatten()
            .flatten()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(TwoPortError::Arithmetic(
                "Native two-port extraction produced nonfinite S".into(),
            ));
        }
        let (r, p) = extract::reciprocity_and_passivity_n(&extracted.s);
        (reciprocity, passivity) = (Some(r), Some(p));
        scattering = Some(extracted);
    } else if !s.throughput_only {
        let column = extract::single_column(
            &solved
                .voltage
                .iter()
                .map(|m| [m[0][0], m[1][0]])
                .collect::<Vec<_>>(),
            &solved.source.iter().map(|m| m[0][0]).collect::<Vec<_>>(),
            RESISTANCE_OHM,
        );
        if column
            .iter()
            .flatten()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(TwoPortError::Arithmetic(
                "Native P1 column contains nonfinite values".into(),
            ));
        }
        s_column = Some(column);
    }
    let native = s
        .excitation_ports
        .iter()
        .map(|p| {
            native_preparation(
                problem,
                admitted,
                p[1..].parse::<usize>().unwrap() - 1,
                &solved,
            )
        })
        .collect();
    Ok(TwoPortRun {
        design_revision: admitted.design_revision.clone(),
        compiler_version: admitted.compiler_version.clone(),
        settings: s.clone(),
        frequencies: problem.frequencies.clone(),
        reference_ohms: problem.reference_ohms.clone(),
        dt: problem.dt,
        steps: problem.steps,
        cells: admitted.cells,
        excitations: solved.excitations,
        voltage: solved.voltage,
        source_current: solved.source,
        source_valid: solved.source_valid,
        scattering,
        s_column,
        reciprocity_observed: reciprocity,
        passivity_max_singular_value: passivity,
        runtime_s,
        owned_bytes,
        allocation_estimate: admitted.estimated_bytes,
        threads_used: solved.threads_used,
        native_preparation: native,
    })
}

fn matrices(values: &[Vec<Vec<Complex64>>]) -> Value {
    values
        .iter()
        .map(|m| {
            m.iter()
                .map(|row| row.iter().map(|&z| pair(z)).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        })
        .collect()
}

impl TwoPortRun {
    /// Reuse the existing convergence arithmetic for an explicitly supplied basis.
    pub fn scattering_statistics(s: &[Vec<Vec<Complex64>>]) -> (f64, f64) {
        extract::reciprocity_and_passivity_n(s)
    }
    pub fn complete_two_port(&self) -> bool {
        self.settings.excitation_ports.len() == 2
    }

    /// The `planar_two_port.run` record: report keys, extracted spectra,
    /// `voltage`, `source_current`, `source_valid` and `artifacts` (empty
    /// unless written by [`run_in_directory`]). Complex values are `[re, im]`.
    pub fn to_json(&self) -> Value {
        let complete = self.settings.excitation_ports.len() == self.reference_ohms.len();
        let throughput_only = self.settings.throughput_only;
        let solve: f64 = self
            .runtime_s
            .iter()
            .filter(|(k, _)| {
                self.settings
                    .excitation_ports
                    .iter()
                    .any(|p| *k == format!("{p}_solve"))
            })
            .map(|(_, v)| v)
            .sum();
        let updates = self.excitations.len() * self.cells.iter().product::<usize>() * self.steps;
        let mut report = json!({
            "status": if throughput_only {"throughput_only"} else {"unqualified"},
            "implementation": IMPLEMENTATION,
            "executor": EXECUTOR,
            "design_revision": self.design_revision,
            "compiler_version": self.compiler_version,
            "runtime_s": Value::Object(self.runtime_s.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<_, _>>()),
            "memory_bytes": {"host_peak": self.owned_bytes, "device_peak": 0,
                             "allocation_estimate": self.allocation_estimate},
            "reciprocity_observed": self.reciprocity_observed,
            "excitation_ports": self.settings.excitation_ports,
            "complete_two_port": self.complete_two_port(),
            "observer_receipts": {},
            "passivity_max_singular_value": self.passivity_max_singular_value,
            "source_valid": if complete { json!(self.source_valid) } else { json!(self.source_valid.iter().map(|v| v[0]).collect::<Vec<_>>()) },
            "incident_condition": self.scattering.as_ref().map(|x| json!(x.incident_condition)),
            "power_identity_absolute_error": self.scattering.as_ref().map(|x| x.power_identity_absolute_error),
            "device": "cpu",
            "execution": self.settings.execution.name(),
            "field_precision": self.settings.precision.name(),
            "throughput": {"cell_updates": updates, "solve_wall_s": solve,
                "cell_updates_per_s": if solve > 0. { json!(updates as f64 / solve) } else { Value::Null },
                "definition": "Cartesian updates over actually executed excitations divided by solve intervals"},
            "rss_observer": "not sampled; host_peak counts the owned problem and executor allocations",
            "memory_scope": "Counted owned mesh, coefficient, field, CPML-history and terminal buffers checked against memory_limit_bytes before allocation; process RSS is not sampled",
            "endpoint_energy": self.excitations.iter().map(|x| json!({"port": x.port,
                "electric_energy_j": x.electric_energy_j, "magnetic_energy_j": x.magnetic_energy_j,
                "peak_sampled_field_energy_j": x.peak_sampled_field_energy_j})).collect::<Vec<_>>(),
            "phases": self.excitations.iter().zip(&self.native_preparation).map(|(x, n)| json!({"port": x.port,
                "native_preparation": n, "dt_s": self.dt, "steps": self.steps})).collect::<Vec<_>>(),
            "surface_flux_diagnostic": null,
            "port_model": LEGACY,
            "physical_port_calibration": "unqualified",
            "fourier_sign": "exp(-i omega t)",
            "terminal_clock": "(n+0.5)dt",
            "frequencies_hz": self.frequencies,
            "artifacts": {},
        });
        let o = report.as_object_mut().expect("record object");
        if matches!(self.settings.device, super::Device::Cuda(_)) {
            o.insert("executor".into(), json!(super::CUDA_EXECUTOR));
            o.insert("device".into(), json!(self.settings.device.name()));
            let receipts: Vec<_> = self
                .native_preparation
                .iter()
                .map(|v| v["cuda"].clone())
                .collect();
            let peak = receipts
                .iter()
                .filter_map(|v| v["device_peak_bytes"].as_u64())
                .max()
                .unwrap_or(0);
            o.get_mut("memory_bytes").unwrap()["device_peak"] = json!(peak);
            o.insert("cuda".into(), json!(receipts));
        }
        if let Some(x) = &self.scattering {
            o.insert("S".into(), matrices(&x.s));
            o.insert("incident".into(), matrices(&x.incident));
            o.insert("reflected".into(), matrices(&x.reflected));
            o.insert("current_into".into(), matrices(&x.current_into));
        }
        if let Some(column) = &self.s_column {
            o.insert(
                "S_column".into(),
                column
                    .iter()
                    .map(|r| json!([pair(r[0]), pair(r[1])]))
                    .collect(),
            );
            o.insert("driven_port".into(), json!("P1"));
            o.insert("observed_ports".into(), json!(["P1", "P2"]));
        }
        if complete {
            o.insert("voltage".into(), matrices(&self.voltage));
            o.insert("source_current".into(), matrices(&self.source_current));
        } else {
            o.insert(
                "voltage".into(),
                self.voltage
                    .iter()
                    .map(|m| json!([pair(m[0][0]), pair(m[1][0])]))
                    .collect(),
            );
            o.insert(
                "source_current".into(),
                self.source_current.iter().map(|m| pair(m[0][0])).collect(),
            );
        }
        report
    }
}

/// Lexical `Path.resolve()` without symlink resolution.
fn normalized(path: &Path) -> Result<PathBuf, TwoPortError> {
    let absolute = std::path::absolute(path)
        .map_err(|e| TwoPortError::Io(format!("{}: {e}", path.display())))?;
    let mut out = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

fn write_json(path: &Path, value: &Value) -> Result<(), TwoPortError> {
    let text = serde_json::to_string_pretty(value).map_err(|e| TwoPortError::Io(e.to_string()))?;
    std::fs::write(path, text + "\n")
        .map_err(|e| TwoPortError::Io(format!("{}: {e}", path.display())))
}

/// [`super::run`] plus the original create-exclusive run directory below
/// `root` (`settings.output_dir`): `compiled.json`, `settings.json`,
/// `run.log`, per-excitation `P1.json`/`P2.json` histories and `result.json`,
/// or `failure.json` after any failure once the directory exists.
pub fn run_in_directory(
    compiled: &Value,
    root: &Path,
    mut control: Control<'_>,
) -> Result<Value, TwoPortError> {
    let started = Instant::now();
    let admitted = super::admit(compiled)?;
    let out = normalized(Path::new(&admitted.settings.output_dir))?;
    let base = normalized(root)?;
    if out == base || !out.starts_with(&base) {
        return super::rejected(format!(
            "output_dir must be a new child below {}",
            base.display()
        ));
    }
    if control.cancel.is_some_and(|c| c()) {
        return Err(TwoPortError::Cancelled(
            "Cancelled before native preparation".into(),
        ));
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| TwoPortError::Io(format!("{}: {e}", parent.display())))?;
    }
    std::fs::create_dir(&out).map_err(|e| TwoPortError::Io(format!("{}: {e}", out.display())))?;
    write_json(&out.join("compiled.json"), compiled)?;
    write_json(&out.join("settings.json"), &admitted.settings.effective)?;
    let mut log = Vec::new();
    let outcome = super::run_logged(compiled, &mut control, &mut log);
    let log_text = log.join("\n") + "\n";
    match outcome {
        Ok(run) => {
            let mut artifacts = json!({"report": out.join("result.json"), "log": out.join("run.log"),
                "compiled": out.join("compiled.json"), "settings": out.join("settings.json")});
            for x in &run.excitations {
                let path = out.join(format!("{}.json", x.port));
                write_json(
                    &path,
                    &json!({"port": x.port, "dt_s": run.dt, "times_s": "(n+0.5)dt",
                    "columns": (1..=run.reference_ohms.len()).flat_map(|p|[format!("P{p} V"),format!("P{p} I"),format!("P{p} source")]).collect::<Vec<_>>(),
                    "history": x.history.iter().map(|r|r.iter().flatten().copied().collect::<Vec<_>>()).collect::<Vec<_>>()}),
                )?;
                artifacts[x.port.as_str()] = json!(path);
            }
            let mut record = run.to_json();
            record["artifacts"] = artifacts;
            write_json(&out.join("result.json"), &record)?;
            std::fs::write(out.join("run.log"), log_text)
                .map_err(|e| TwoPortError::Io(e.to_string()))?;
            Ok(record)
        }
        Err(error) => {
            let completed = log.iter().filter(|l| l.ends_with(" complete")).count();
            let failure = json!({"status": if matches!(error, TwoPortError::Cancelled(_)) {"cancelled"} else {"failed"},
                "error": error.to_string(), "runtime_s": {"total": started.elapsed().as_secs_f64()},
                "completed_phases": completed});
            let _ = write_json(&out.join("failure.json"), &failure);
            let _ = std::fs::write(out.join("run.log"), log_text + &error.to_string() + "\n");
            Err(error)
        }
    }
}
