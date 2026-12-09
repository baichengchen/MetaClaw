//! Safe CUDA dependency boundary. The binary supplies the reviewed arena owner;
//! this library retains its crate-wide prohibition on unsafe code.
use super::{
    Admitted, Clock, Control, Device, Excitation, FieldCoefficients, MultiTerminalConfig, Problem,
    Terminal, TwoPortError, extract, report::Solved,
};
use crate::{grid::Layout, observe::Complex64};
use serde_json::Value;
use std::{sync::OnceLock, time::Instant};

/// Full-window and checkpoint line-probe spectra with their sample counts.
pub type LineProbeSpectra = (Vec<Vec<Complex64>>, Vec<Vec<Complex64>>, usize, usize);

/// One private, explicitly closed CUDA trajectory. Implementations must keep
/// every allocation alive until the completion fence succeeds.
pub trait CudaExecutor {
    fn advance(&mut self, count: usize) -> Result<(), TwoPortError>;
    /// Allocate the bounded plane gather before starting a capture trajectory.
    fn prepare_capture(
        &mut self,
        _electric: bool,
        _indices: &[usize],
        _scales: &[f64],
    ) -> Result<(), TwoPortError> {
        Err(TwoPortError::Unsupported(
            "CUDA plane capture is unavailable in this provider".into(),
        ))
    }
    /// Opt-in before the first step: reduce the sampled E/H energies on the
    /// device and decode only new terminal-history rows at each sample. The
    /// propagation graph, the fields and the terminal history are unchanged.
    fn prepare_device_sampling(&mut self) -> Result<(), TwoPortError> {
        Err(TwoPortError::Unsupported(
            "CUDA device-side sampling is unavailable in this provider".into(),
        ))
    }
    /// Copy the complete current electric and magnetic FP64 fields to the
    /// host after fencing pending work. Used by offline probes that publish
    /// fields; the propagation graph is unchanged.
    fn read_fields(&mut self) -> Result<(Vec<f64>, Vec<f64>), TwoPortError> {
        Err(TwoPortError::Unsupported(
            "CUDA field readback is unavailable in this provider".into(),
        ))
    }
    /// Opt-in before the first step: replace the two Yee stages of the step
    /// graph by the lean kernels of the loaded image.
    fn prepare_lean_kernels(&mut self) -> Result<(), TwoPortError> {
        Err(TwoPortError::Unsupported(
            "CUDA lean Yee kernels are unavailable in this provider".into(),
        ))
    }
    /// Capture-only propagation: no whole-field host readback is permitted.
    fn advance_capture(&mut self, _count: usize) -> Result<(), TwoPortError> {
        Err(TwoPortError::Unsupported(
            "CUDA capture-only propagation is unavailable in this provider".into(),
        ))
    }
    fn capture_values(
        &mut self,
        _electric: bool,
        _indices: &[usize],
        _scales: &[f64],
    ) -> Result<Vec<f32>, TwoPortError> {
        Err(TwoPortError::Unsupported(
            "CUDA plane capture is unavailable in this provider".into(),
        ))
    }
    /// Optional per-step sparse physical integral observer; no source changes.
    fn prepare_line_probes(
        &mut self,
        _channels: &[Vec<(bool, usize, f64)>],
        _frequencies_hz: &[f64],
        _dt: f64,
    ) -> Result<(), TwoPortError> {
        Err(TwoPortError::Unsupported(
            "CUDA line-mode observation is unavailable in this provider".into(),
        ))
    }
    fn line_probe_checkpoint(&mut self) -> Result<(), TwoPortError> {
        Ok(())
    }
    fn line_probe_spectra(&mut self) -> Result<Option<LineProbeSpectra>, TwoPortError> {
        Ok(None)
    }
    fn line_probe_history(&mut self) -> Result<Option<Vec<Vec<f64>>>, TwoPortError> {
        Ok(None)
    }
    fn completed_steps(&self) -> usize;
    fn field_energy(&self) -> Result<(f64, f64), TwoPortError>;
    fn history(&self) -> &[Vec<[f64; 3]>];
    fn states(&self) -> &[[f64; 5]];
    fn driven_state(&self) -> &[f64; 5];
    fn passive_state(&self) -> &[f64; 5];
    /// Explicit fence, release and context-close receipt, including failures.
    fn close(&mut self) -> Result<Value, TwoPortError>;
}

pub type CudaFactory = for<'a> fn(
    MultiTerminalConfig<'a, f64>,
    &[super::UniformTerminal<'a>],
    usize,
    usize,
) -> Result<Box<dyn CudaExecutor + 'a>, TwoPortError>;

pub(super) static FACTORY: OnceLock<CudaFactory> = OnceLock::new();

/// Register the binary's fixed-image owner once, before accepting requests.
/// A library-only client without a provider fails closed on CUDA requests.
pub fn register_cuda_factory(factory: CudaFactory) -> Result<(), TwoPortError> {
    FACTORY
        .set(factory)
        .map_err(|_| TwoPortError::Rejected("The two-port CUDA owner is already registered".into()))
}

/// The registered fixed-image owner, if a binary registered one.
pub fn registered_cuda_factory() -> Option<CudaFactory> {
    FACTORY.get().copied()
}

/// Conservative simultaneous device admission, independent of geometry lowering.
/// Dense fields/CPML/coefficient payload tends to 291 bytes per Cartesian cell
/// including a worst-case disjoint terminal support; 1 GiB is retained for
/// context/module/graph overhead. The receipt reports actual payload separately.
pub fn estimated_device_bytes(admitted: &Admitted<'_>) -> Result<usize, TwoPortError> {
    let layout = Layout::new(admitted.cells)
        .map_err(|e| TwoPortError::Memory(format!("CUDA layout admission: {e:?}")))?;
    let ne = layout.count(true);
    let nh = layout.count(false);
    let line_bytes = if let Some(plans) = admitted
        .compiled
        .get("line_mode_probes")
        .and_then(Value::as_array)
    {
        // One phase array is shared by all integral channels. CSR support,
        // spectra, counters and the replacement graph are bounded separately.
        let nf = admitted.frequencies.len();
        let phase = admitted
            .steps
            .checked_mul(nf)
            .and_then(|v| v.checked_mul(16));
        let support = plans.iter().try_fold(0usize, |sum, plan| {
            let a = plan["axis"].as_u64()? as usize;
            if a > 1 {
                return None;
            }
            let values = admitted.cells[2]
                .checked_mul(3)?
                .checked_add(admitted.cells[1 - a].checked_mul(12)?)?
                .checked_add(24)?;
            sum.checked_add(values.checked_mul(16)?.checked_add(9 * 8 + 9 + 80)?)
        });
        phase
            .and_then(|v| support.and_then(|p| v.checked_add(p)))
            .and_then(|v| {
                plans
                    .len()
                    .checked_mul(9)
                    .and_then(|n| n.checked_add(3))
                    .and_then(|n| n.checked_mul(nf))
                    .and_then(|n| n.checked_mul(16))
                    .and_then(|n| v.checked_add(n))
            })
            .ok_or_else(|| TwoPortError::Memory("Line-mode device estimate overflow".into()))?
    } else {
        0
    };
    let value = (|| {
        let nw = admitted
            .cells
            .iter()
            .try_fold(0usize, |a, &b| a.checked_add(b))?;
        let np = layout.profile_rows().checked_mul(3)?;
        let scalars = nw
            .checked_add(np)?
            .checked_add(ne.checked_mul(8)?)?
            .checked_add(nh.checked_mul(4)?)?
            .checked_add(
                admitted
                    .steps
                    .checked_mul(admitted.cases.len().checked_mul(4)?)?,
            )?;
        scalars
            .checked_mul(8)?
            .checked_add(ne)?
            .checked_add(4096)?
            .checked_add(super::CUDA_CONTEXT_RESERVE_BYTES)?
            .checked_add(line_bytes)?
            .checked_add(if admitted.cases[0]["scene"]["ports"][0]["representation"] == crate::port_models::UNIFORM_E {
                ne.checked_mul(16)?.checked_add(admitted.cases.len().checked_mul(192)?)?.checked_add(2080)?
            } else {
                0
            })
    })();
    value.ok_or_else(|| TwoPortError::Memory("CUDA device allocation estimate overflow".into()))
}

pub(super) fn solve(
    admitted: &Admitted<'_>,
    problem: &Problem,
    control: &mut Control<'_>,
    log: &mut Vec<String>,
    timing: &mut Vec<(String, f64)>,
    clock: &Clock,
) -> Result<Solved, TwoPortError> {
    let Device::Cuda(ordinal) = admitted.settings.device else {
        return super::rejected("CUDA executor requires an explicit CUDA device");
    };
    let factory = FACTORY.get().ok_or_else(|| TwoPortError::Unsupported(
        "CUDA two-port owner is not registered; use the canonical-cuda layout worker or register its fixed-image owner (no CPU fallback)".into()
    ))?;
    let s = &admitted.settings;
    let required = estimated_device_bytes(admitted)?;
    if required as f64 > s.device_memory_limit_bytes {
        return Err(TwoPortError::Memory(format!(
            "CUDA device admission needs {required} bytes including context reserve, exceeding device_memory_limit_bytes {}",
            s.device_memory_limit_bytes
        )));
    }
    let owned = problem.coefficients::<f64>();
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
        .map(|port| port.g_native::<f64>())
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
    let modes = problem.uniform_terminals();
    let n = problem.ports.len();
    let count = s.excitation_ports.len();
    let nf = problem.frequencies.len();
    let zero = vec![vec![Complex64::default(); n]; n];
    let (mut voltage, mut source) = (vec![zero.clone(); nf], vec![zero; nf]);
    let mut source_valid = vec![vec![false; n]; nf];
    let mut excitations = Vec::with_capacity(count);
    let mut receipts = Vec::with_capacity(count);
    let line_channels = crate::layout_em::mode::channels(admitted.compiled, &problem.mesh)
        .map_err(TwoPortError::Rejected)?;
    if !line_channels.is_empty() {
        let extra = problem
            .steps
            .checked_mul(nf)
            .and_then(|v| v.checked_mul(32))
            .and_then(|v| {
                line_channels
                    .len()
                    .checked_mul(nf)
                    .and_then(|n| n.checked_mul(64 * count))
                    .and_then(|n| v.checked_add(n))
            })
            .ok_or_else(|| {
                TwoPortError::Memory("Line-mode host allocation estimate overflow".into())
            })?;
        if extra as f64 + admitted.estimated_bytes > s.memory_limit_bytes {
            return Err(TwoPortError::Memory(
                "Line-mode spectra exceed the explicit host memory budget".into(),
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
        let mut executor = factory(
            MultiTerminalConfig {
                layout: problem.mesh.layout,
                coefficients,
                dt: problem.dt,
                pulse: &problem.pulses[driven],
                terminals: &terminals,
                resistances: &problem.reference_ohms,
                driven,
                threads: s.cpu_threads,
            },
            &modes,
            ordinal,
            s.device_memory_limit_bytes.min(usize::MAX as f64) as usize,
        )?;
        timing.push((format!("{label}_prepare"), mark.elapsed().as_secs_f64()));
        // Every post-creation exit passes through close, including cancellation,
        // expired deadlines, nonfinite histories and native launch failures.
        let outcome = (|| {
            clock.check(control)?;
            if s.lean_kernels {
                executor.prepare_lean_kernels()?;
            }
            if s.device_sampling {
                executor.prepare_device_sampling()?;
            }
            if !line_channels.is_empty() {
                executor.prepare_line_probes(&line_channels, &problem.frequencies, problem.dt)?;
            }
            let mark = Instant::now();
            let mut peak: f64 = 0.;
            while executor.completed_steps() < problem.steps {
                clock.check(control)?;
                let first = executor.completed_steps();
                let checkpoint = problem.steps * 3 / 4;
                let remaining = if !line_channels.is_empty() && first < checkpoint {
                    checkpoint - first
                } else {
                    problem.steps - first
                };
                executor.advance(s.chunk_steps.min(remaining))?;
                if !line_channels.is_empty() && executor.completed_steps() == checkpoint {
                    executor.line_probe_checkpoint()?;
                }
                let (e, h) = executor.field_energy()?;
                if !e.is_finite()
                    || !h.is_finite()
                    || executor.history()[first..]
                        .iter()
                        .any(|r| r.iter().flatten().any(|v| !v.is_finite()))
                {
                    return Err(TwoPortError::Arithmetic(
                        "Nonfinite CUDA terminal state or field energy".into(),
                    ));
                }
                peak = peak.max(e + h);
                control.notify(
                    log,
                    &format!("{label}_solve"),
                    (selected as f64 + executor.completed_steps() as f64 / problem.steps as f64)
                        / count as f64,
                );
            }
            timing.push((format!("{label}_solve"), mark.elapsed().as_secs_f64()));
            clock.check(control)?;
            if executor.completed_steps() != problem.steps
                || executor.history().len() != problem.steps
                || executor
                    .states()
                    .iter()
                    .any(|state| state[4] != problem.steps as f64)
            {
                return Err(TwoPortError::Arithmetic(
                    "CUDA terminal counters do not prove the complete trajectory".into(),
                ));
            }
            let energy = executor.field_energy()?;
            let history = executor.history().to_vec();
            let line_history = executor.line_probe_history()?;
            let line_spectra =
                executor
                    .line_probe_spectra()?
                    .map(
                        |(full, short, samples, short_samples)| super::report::LineModeSpectra {
                            frequencies_hz: problem.frequencies.clone(),
                            full,
                            short,
                            samples,
                            short_samples,
                        },
                    );
            Ok((history, energy, peak, line_history, line_spectra))
        })();
        let closed = executor.close();
        let receipt = match closed {
            Ok(receipt) => receipt,
            Err(cleanup) => {
                return Err(TwoPortError::Io(format!(
                    "CUDA explicit close failed: {cleanup}; trajectory error: {:?}",
                    outcome.as_ref().err()
                )));
            }
        };
        log.push(format!("{label} CUDA close receipt: {receipt}"));
        let (history, (electric, magnetic), peak, line_history, line_spectra) =
            outcome.map_err(|error| {
                let message = format!("{}; CUDA cleanup receipt: {receipt}", error.message());
                match error {
                    TwoPortError::Rejected(_) => TwoPortError::Rejected(message),
                    TwoPortError::Unsupported(_) => TwoPortError::Unsupported(message),
                    TwoPortError::Cancelled(_) => TwoPortError::Cancelled(message),
                    TwoPortError::Timeout(_) => TwoPortError::Timeout(message),
                    TwoPortError::Memory(_) => TwoPortError::Memory(message),
                    TwoPortError::Arithmetic(_) => TwoPortError::Arithmetic(message),
                    TwoPortError::Io(_) => TwoPortError::Io(message),
                }
            })?;
        receipts.push(receipt);
        let mark = Instant::now();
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
            line_mode_spectra: line_spectra,
            electric_energy_j: electric,
            magnetic_energy_j: magnetic,
            peak_sampled_field_energy_j: peak,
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
        threads_used: 0,
        field_precision: "float64",
        cuda_receipts: receipts,
    })
}
