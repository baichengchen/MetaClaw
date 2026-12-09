use super::{Prepared, capture, cuda, inversion, pulse::Band};
use crate::filter_observers::C64;
use crate::{float64::Coefficients, observe::Complex64};
use serde_json::{Value, json};
use std::time::Instant;

pub struct ModeField {
    pub electric: Vec<Complex64>,
    pub magnetic: Vec<Complex64>,
}
pub struct RunResult {
    pub report: Value,
    pub fields: Vec<ModeField>,
    pub traces: Vec<Vec<Vec<f64>>>,
}
type TraceSink<'a> = dyn FnMut(&[Vec<Vec<f64>>], f64, usize) -> Result<(), String> + 'a;

fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
pub(crate) struct Supports {
    pub indices: Vec<usize>,
    pub probes: Vec<usize>,
    pub weights: Vec<Vec<f64>>,
}

pub(crate) fn supports(p: &Prepared) -> Result<Supports, String> {
    let mut candidates = Vec::new();
    let mut free = [Vec::new(), Vec::new(), Vec::new()];
    let limits = |a: usize| {
        let [l, r] = p.layers[a].map(|n| if n > 0 { n + 2 } else { 0 });
        let axis = &p.mesh.axes[a];
        if l + r >= axis.len() - 1 {
            None
        } else {
            Some([axis[l], axis[axis.len() - 1 - r]])
        }
    };
    let lohi = [limits(0), limits(1), limits(2)];
    let refusal = "Eigenmode mesh has too few free interior edges for distinct sources and probes.";
    for i in 0..p.mesh.layout.count(true) {
        if p.mesh.pec[i] != 0 {
            continue;
        }
        let b = p.mesh.control(i, false);
        if (0..3).all(|a| lohi[a].is_some_and(|[lo, hi]| b[2 * a] >= lo && b[2 * a + 1] <= hi)) {
            candidates.push(i);
        }
    }
    let mut seed = p.analysis.seed;
    for i in 0..candidates.len() {
        let j = i + random(&mut seed) as usize % (candidates.len() - i);
        candidates.swap(i, j);
    }
    for i in candidates.into_iter().rev() {
        free[p.mesh.layout.decode(i, true).0].push(i);
    }
    let count = p.analysis.source_sets;
    let mut indices = Vec::with_capacity(3 * count);
    let mut weights = vec![vec![0.; 3 * count]; count];
    for (set, row) in weights.iter_mut().enumerate() {
        for (component, pool) in free.iter_mut().enumerate() {
            indices.push(pool.pop().ok_or(refusal)?);
            let word = random(&mut seed);
            let sign = if word & 1 == 0 { 1. } else { -1. };
            let unit = (word >> 11) as f64 / (1u64 << 53) as f64;
            row[3 * set + component] = sign * (0.5 + 0.5 * unit);
        }
    }
    let probes = (0..p.analysis.probes)
        .map(|i| free[i % 3].pop().ok_or_else(|| refusal.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Supports {
        indices,
        probes,
        weights,
    })
}
fn norm2(v: &[C64]) -> f64 {
    v.iter().map(|z| z.norm_sqr()).sum()
}

const R17: &str = "Captured fields do not span the eigenspace with the available source sets.";

struct BasisMember {
    state: Vec<C64>,
    // Flux uses couplings crossing the observation surface. Keep the outside
    // samples for that ledger even though exported fields are restricted.
    unrestricted: Option<Vec<C64>>,
}

fn capture_record(plan: &capture::Plan, status: &str, reason: Option<String>) -> Value {
    json!({"status":status,"reason":reason,"steps":plan.steps,"sigma_s":plan.pulse.sigma,
        "neighbour_gap_hz":plan.gap,"electric_magnetic_imbalance":null,
        "rayleigh_frequency_hz":null,"rayleigh_relative_difference":null,
        "reactive_closure_relative":null,"source_overlap_defect":null})
}

fn capture_state(
    p: &Prepared,
    executor: &mut dyn cuda::Executor,
    weights: &[f64],
    mode: &inversion::Resonance,
    plan: &capture::Plan,
    basis: &[BasisMember],
    keep_interface: bool,
) -> Result<(Option<BasisMember>, f64), String> {
    use crate::filter_observers::modal_energy::Clock;
    let f = mode.frequency_hz;
    let pulse = plan
        .pulse
        .samples(p.dt_s, plan.steps)
        .ok_or("Eigenmode capture pulse exceeds its trajectory.")?;
    let output = executor.run(cuda::Drive {
        steps: plan.steps,
        pulse: &pulse,
        weights,
        capture_frequency_hz: Some(f),
        capture_start_step: plan.start,
    })?;
    let unpack = |dft: &[Complex64], clock| {
        capture::phasors(
            dft,
            f,
            mode.decay_rate_per_s,
            plan.start,
            plan.steps,
            p.dt_s,
            clock,
        )
    };
    let mut e = unpack(&output.electric_dft, Clock::E)?;
    let mut h = unpack(&output.magnetic_dft, Clock::H)?;
    let mut unrestricted = (keep_interface && p
        .layers
        .iter()
        .flatten()
        .any(|&v| v != 0))
        .then(|| e.iter().chain(&h).copied().collect::<Vec<_>>());
    capture::restrict(p, &mut e, &mut h)?;
    let mut field = e;
    field.extend(h);
    let original = norm2(&field).sqrt();
    for prior in basis {
        let coefficient = prior
            .state
            .iter()
            .zip(&field)
            .map(|(x, y)| x.conj() * y)
            .sum::<C64>();
        for (x, y) in field.iter_mut().zip(&prior.state) {
            *x -= coefficient * y;
        }
        if let Some((current, previous)) = unrestricted.as_mut().zip(prior.unrestricted.as_ref()) {
            for (x, y) in current.iter_mut().zip(previous) {
                *x -= coefficient * y;
            }
        }
    }
    let norm = norm2(&field).sqrt();
    if !norm.is_finite() || norm <= f64::MIN_POSITIVE || norm < 1e-3 * original {
        return Ok((None, output.elapsed_s));
    }
    let peak = *field
        .iter()
        .max_by(|a, b| a.norm_sqr().total_cmp(&b.norm_sqr()))
        .unwrap();
    let scale = peak.conj() / (peak.norm() * norm);
    for z in &mut field {
        *z *= scale;
    }
    if let Some(full) = &mut unrestricted {
        for z in full {
            *z *= scale;
        }
    }
    Ok((Some(BasisMember { state: field, unrestricted }), output.elapsed_s))
}

/// Captured basis state, mode field, energy analysis, capture record and
/// capture seconds.
type CapturedMode = (BasisMember, ModeField, Value, Value, f64);

/// The source set driving one capture and the optional independent set
/// used for the overlap check.
struct CaptureSources<'a> {
    weights: &'a [f64],
    check_source: Option<(usize, &'a [f64])>,
}

fn capture_fields(
    p: &Prepared,
    executor: &mut dyn cuda::Executor,
    sources: CaptureSources<'_>,
    mode: &inversion::Resonance,
    plan: &capture::Plan,
    basis: &[BasisMember],
    curl: Option<&crate::filter_observers::numeric::Csr>,
) -> Result<Option<CapturedMode>, String> {
    let CaptureSources {
        weights,
        check_source,
    } = sources;
    let (state, elapsed) = capture_state(p, executor, weights, mode, plan, basis, true)?;
    let Some(state) = state else { return Ok(None) };
    let field = &state.state;
    let ne = p.mesh.layout.count(true);
    let f = mode.frequency_hz;
    let (check, check_elapsed) = if let Some((_, independent_weights)) = check_source {
        capture_state(p, executor, independent_weights, mode, plan, basis, false)?
    } else {
        (None, 0.)
    };
    let overlap = check.as_ref().map(|other| {
        let inner = field.iter().zip(&other.state)
            .map(|(a, b)| a.conj() * b).sum::<C64>();
        (1. - inner.norm()).max(0.)
    });
    let cv = |v: &[C64]| {
        v.iter()
            .map(|z| Complex64 { re: z.re, im: z.im })
            .collect::<Vec<_>>()
    };
    let electric = cv(&field[..ne]);
    let magnetic = cv(&field[ne..]);
    let energy = if let Some(full) = &state.unrestricted {
        super::energy::analyse(
            p,
            f,
            mode.decay_rate_per_s,
            &cv(&full[..ne]),
            &cv(&full[ne..]),
        )?
    } else {
        super::energy::analyse(p, f, mode.decay_rate_per_s, &electric, &magnetic)?
    };
    let we = norm2(&field[..ne]);
    let wh = norm2(&field[ne..]);
    // Physical electric/magnetic equipartition uses the unweighted H norm.
    // The ledger's modified conserved energy has an extra cos(omega*dt).
    let balance = (we - wh).abs() / (we + wh);
    let rayleigh = curl
        .map(|k| super::reference::rayleigh_frequency(k, &field[..ne], p.dt_s))
        .transpose()?;
    let delta = rayleigh.map(|rq| (rq / f - 1.).abs());
    let reactive = energy["reactive_closure_relative"].as_f64();
    let open = state.unrestricted.is_some();
    let failed_balance = if open {
        !reactive.is_some_and(|err| err <= 1e-3) || !overlap.is_some_and(|err| err <= 1e-3)
    } else {
        balance > 1e-3
    };
    let mut record = capture_record(
        plan,
        if delta.is_some_and(|d| d > 1e-6) || failed_balance {
            "impure"
        } else {
            "computed"
        },
        (open && overlap.is_none()).then(|| "The independent source set did not produce a usable mode field.".into()),
    );
    record["electric_magnetic_imbalance"] = json!(balance);
    record["rayleigh_frequency_hz"] = json!(rayleigh);
    record["rayleigh_relative_difference"] = json!(delta);
    if open {
        record["reactive_closure_relative"] = json!(reactive);
        record["source_overlap_defect"] = json!(overlap);
        record["overlap_source_set"] = json!(check_source.map(|(index, _)| index));
        record["overlap_seconds"] = json!(check_elapsed);
    }
    Ok(Some((
        state,
        ModeField { electric, magnetic },
        energy,
        record,
        elapsed,
    )))
}

pub(super) fn execute(
    p: &Prepared,
    support: &Supports,
    executor: &mut dyn cuda::Executor,
    progress: &mut dyn FnMut(&str),
    save_traces: &mut TraceSink<'_>,
) -> Result<RunResult, String> {
    let a = &p.analysis;
    let guard = Band::guard(a.f_min_hz, a.f_max_hz);
    let shape = guard.pulse();
    let free = shape.first_free(p.dt_s);
    let pulse = shape
        .samples(p.dt_s, a.steps)
        .ok_or("Eigenmode pulse exceeds the acquisition.")?;
    let mut traces = Vec::new();
    let mut timing = Vec::new();
    for (index, weights) in support.weights.iter().enumerate() {
        progress(&format!(
            "Broadband source set {}/{}",
            index + 1,
            a.source_sets
        ));
        let output = executor.run(cuda::Drive {
            steps: a.steps,
            pulse: &pulse,
            weights,
            capture_frequency_hz: None,
            capture_start_step: 0,
        })?;
        timing.push(json!({"phase":"broadband","source_set":index,"seconds":output.elapsed_s,"steps":output.steps}));
        traces.push(output.probes);
    }
    save_traces(&traces, p.dt_s, free)?;
    let mut options = inversion::PencilOptions::new(a.f_min_hz, a.f_max_hz, a.max_modes);
    options.relative_rank_tolerance = a.rank_tolerance;
    options.residual_tolerance = a.residual_tolerance;
    let inversion_start = Instant::now();
    let tails = traces
        .iter()
        .map(|s| s.iter().map(|v| v[free..].to_vec()).collect())
        .collect::<Vec<_>>();
    let fit = inversion::extract(&tails, p.dt_s, &options)?;
    drop(tails);
    let inversion_seconds = inversion_start.elapsed().as_secs_f64();
    let closed = p.layers.iter().flatten().all(|&n| n == 0);
    let curl = if closed && a.capture_modes && !fit.modes.is_empty() {
        Some(
            crate::filter_observers::modal_energy::native_curl(&p.mesh)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let mut records = Vec::new();
    let mut fields = Vec::new();
    for (group, m) in fit.modes.iter().enumerate() {
        let f = m.frequency_hz;
        let gap = fit
            .guard_band_poles
            .iter()
            .map(|g| (g - f).abs())
            .filter(|d| *d > 1e-8 * f)
            .fold((f - guard.low).min(guard.high - f), f64::min);
        let plan = capture::Plan::new(f, m.decay_rate_per_s, gap, p.dt_s, 1.);
        let mut basis = Vec::new();
        let mut candidates = m.sources.iter().copied();
        for member in 0..m.multiplicity {
            let mut record = json!({"group":group,"member":member,"frequency_hz":f,
                "decay_rate_per_s":m.decay_rate_per_s,"q_pole":m.q,"q_energy":null,
                "extraction_residual":m.extraction_residual,"eigenspace_dimension":m.multiplicity,
                "cluster_size":m.cluster_size,"residue_rank":m.residue_rank,
                "residue_singular_values":m.residue_singular_values,
                "window_error":{"frequency_hz":m.frequency_error_hz,"decay_rate_per_s":m.decay_error_per_s,
                    "q_relative":m.q_relative_error,"status":m.window_status},
                "capture":capture_record(&plan,"disabled",None),"mode_fields":null,"energy":null});
            if a.capture_modes && plan.steps > 4 * a.steps {
                record["capture"] = capture_record(
                    &plan,
                    "refused",
                    Some(format!(
                        "Mode capture needs a pulse longer than the capture limit because another pole is {:.0} Hz away.",
                        gap
                    )),
                );
            } else if a.capture_modes && !closed && support.weights.len() < 2 {
                record["capture"] = capture_record(
                    &plan, "refused", Some("Open eigenmode capture requires two independent source sets.".into()),
                );
            } else if a.capture_modes {
                record["capture"] = capture_record(&plan, "refused", Some(R17.into()));
                for source in candidates.by_ref() {
                    let check_source = if closed {
                        None
                    } else {
                        m.sources.iter().copied().find(|&other| other != source)
                            .map(|other| (other, support.weights[other].as_slice()))
                    };
                    progress(&format!(
                        "Free-decay capture group {} member {} from source set {}",
                        group + 1,
                        member + 1,
                        source + 1
                    ));
                    let Some(mut result) = capture_fields(
                        p,
                        executor,
                        CaptureSources {
                            weights: &support.weights[source],
                            check_source,
                        },
                        m,
                        &plan,
                        &basis,
                        curl.as_ref(),
                    )?
                    else {
                        continue;
                    };
                    timing.push(json!({"phase":"capture","group":group,"member":member,"source_set":source,"seconds":result.4,"steps":plan.steps}));
                    if let Some((other, _)) = check_source {
                        timing.push(json!({"phase":"capture_overlap","group":group,"member":member,
                            "source_set":other,"seconds":result.3["overlap_seconds"],"steps":plan.steps}));
                    }
                    let mut attempts = vec![result.3.clone()];
                    if result.3["status"] == "impure" {
                        let retry = capture::Plan::new(f, m.decay_rate_per_s, gap, p.dt_s, 2.);
                        if retry.steps <= 4 * a.steps {
                            if let Some(refined) = capture_fields(
                                p,
                                executor,
                                CaptureSources {
                                    weights: &support.weights[source],
                                    check_source,
                                },
                                m,
                                &retry,
                                &basis,
                                curl.as_ref(),
                            )? {
                                timing.push(json!({"phase":"capture_retry","group":group,"member":member,"source_set":source,"seconds":refined.4,"steps":retry.steps}));
                                if let Some((other, _)) = check_source {
                                    timing.push(json!({"phase":"capture_overlap_retry","group":group,"member":member,
                                        "source_set":other,"seconds":refined.3["overlap_seconds"],"steps":retry.steps}));
                                }
                                attempts.push(refined.3.clone());
                                result = refined;
                            } else {
                                attempts.push(capture_record(&retry, "refused", Some(R17.into())));
                            }
                        }
                    }
                    let (state, field, energy, mut capture, _) = result;
                    capture["attempts"] = json!(attempts);
                    basis.push(state);
                    if capture["status"] == "computed" {
                        record["q_energy"] = energy["q_energy_power"].clone();
                    }
                    record["capture"] = capture;
                    record["energy"] = energy;
                    record["mode_fields"] = json!({"file":format!("mode-{:03}.bin",fields.len()),
                        "encoding":"little-endian float64 real,imag pairs; E followed by H in native Layout order",
                        "electric_values":field.electric.len(),"magnetic_values":field.magnetic.len(),
                        "state_units":"energy-normalized Yee state",
                        "normalization":"sum abs(state)^2 = 1; largest component real positive"});
                    fields.push(field);
                    break;
                }
            }
            records.push(record);
        }
    }
    let edge = |index: usize| json!({"index":index,"component":p.mesh.layout.decode(index,true).0});
    let sources = support
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .map(|(set, values)| {
            values
                .iter()
                .enumerate()
                .map(|(i, &index)| {
                    let mut row = edge(index);
                    row["weight"] = json!(support.weights[set][3 * set + i]);
                    row
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    Ok(RunResult {
        traces,
        fields,
        report: json!({
            "schema":super::RESULT_SCHEMA,"native_execution":"completed","physical_qualification":false,
            "status":if records.is_empty() {"no_observable_mode"} else {"computed"},
            "dt_s":p.dt_s,"steps_broadband":a.steps,"n_free":free,"grid_cells_xyz":&p.mesh.layout.v[..3],
            "pulse":{"f0_hz":shape.frequency,"sigma_s":shape.sigma,"steps":free},
            "guard_band_hz":[guard.low,guard.high],"probes":support.probes.iter().copied().map(edge).collect::<Vec<_>>(),
            "sources":sources,"fdm":{"tiles":fit.tiles,"basis_per_tile":fit.basis_per_tile,"rank":fit.rank,
            "spurious_dropped":fit.spurious_dropped,"samples_per_error_window":fit.samples_per_window,
            "additional_error_windows":fit.additional_error_windows,
            "error_window_failures":fit.error_window_failures,"seconds":inversion_seconds},
            "modes":records,"guard_band_poles":fit.guard_band_poles,"timing":timing,
            "limits":["Observable modes only.","Full-field capture only.","Physical qualification is separate from native execution."]
        }),
    })
}

/// Execute one prepared mesh with independent compact sources on a shared device owner.
pub fn run(p: &Prepared, progress: &mut dyn FnMut(&str)) -> Result<RunResult, String> {
    run_with_traces(p, progress, &mut |_, _, _| Ok(()))
}

/// Save the completed acquisition before attempting inversion or mode capture.
pub fn run_with_traces(
    p: &Prepared,
    progress: &mut dyn FnMut(&str),
    save_traces: &mut TraceSink<'_>,
) -> Result<RunResult, String> {
    let start = Instant::now();
    let support = supports(p)?;
    let mut executor = cuda::create(cuda::Config {
        layout: p.mesh.layout,
        coefficients: Coefficients {
            widths: &p.mesh.widths,
            sh: &p.mesh.sh,
            ie: &p.mesh.ie,
            ca: &p.ca,
            cb: &p.cb,
            profiles: &p.profiles,
            pec: &p.mesh.pec,
        },
        dt_s: p.dt_s,
        steps: p.analysis.steps * if p.analysis.capture_modes { 4 } else { 1 },
        source_indices: &support.indices,
        probe_indices: &support.probes,
        sample_stride: 1,
        device: p.device,
        memory_limit_bytes: p.device_memory_bytes,
    })?;
    let setup_seconds = start.elapsed().as_secs_f64();
    let outcome = execute(p, &support, executor.as_mut(), progress, save_traces);
    let close = executor.close();
    match (outcome, close) {
        (Ok(mut result), Ok(receipt)) => {
            result.report["cleanup"] = receipt;
            result.report["setup_seconds"] = json!(setup_seconds);
            result.report["total_seconds"] = json!(start.elapsed().as_secs_f64());
            Ok(result)
        }
        (Err(e), Ok(receipt)) => Err(format!("{e} CUDA cleanup: {receipt}")),
        (result, Err(e)) => Err(format!(
            "{} CUDA close failed: {e}",
            result
                .err()
                .unwrap_or_else(|| "Eigenmode run completed.".into())
        )),
    }
}
