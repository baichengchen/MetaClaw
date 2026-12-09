//! Bounded multi-input, multi-output block filter diagonalisation.
use super::{fdm, pulse::Band};
use nalgebra::linalg::SVD;

const MATRIX_SIDE_LIMIT: usize = 512;
const PRIMARY_SAMPLE_LIMIT: usize = 32_768;
const MARGIN: usize = 6;
pub(crate) const R14: &str =
    "A matched resonance grows in a passive free decay; the run is unstable or not source-free.";

#[derive(Clone, Debug)]
pub struct PencilOptions {
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    pub max_modes: usize,
    pub relative_rank_tolerance: f64,
    pub residual_tolerance: f64,
    pub max_samples: usize,
}

impl PencilOptions {
    pub fn new(f_min_hz: f64, f_max_hz: f64, max_modes: usize) -> Self {
        Self {
            f_min_hz,
            f_max_hz,
            max_modes,
            relative_rank_tolerance: 1e-10,
            residual_tolerance: 1e-6,
            max_samples: 1_000_000,
        }
    }
    pub(crate) fn guard(&self) -> Band {
        Band::guard(self.f_min_hz, self.f_max_hz)
    }
}

#[derive(Clone, Debug)]
pub struct Resonance {
    pub frequency_hz: f64,
    pub decay_rate_per_s: f64,
    pub q: Option<f64>,
    pub frequency_error_hz: Option<f64>,
    pub decay_error_per_s: Option<f64>,
    pub q_relative_error: Option<f64>,
    pub window_status: &'static str,
    pub extraction_residual: f64,
    pub multiplicity: usize,
    pub cluster_size: usize,
    pub residue_rank: usize,
    pub residue_singular_values: Vec<f64>,
    pub(crate) sources: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Extraction {
    pub modes: Vec<Resonance>,
    pub guard_band_poles: Vec<f64>,
    pub tiles: [usize; 3],
    pub basis_per_tile: [Vec<usize>; 3],
    pub rank: [Vec<usize>; 3],
    pub spurious_dropped: usize,
    pub samples_per_window: usize,
    pub additional_error_windows: usize,
    pub error_window_failures: Vec<(usize, usize, String)>,
}

fn validate(signals: &[Vec<Vec<f64>>], dt: f64, o: &PencilOptions) -> Result<usize, String> {
    if !dt.is_finite()
        || dt <= 0.
        || !o.f_min_hz.is_finite()
        || !o.f_max_hz.is_finite()
        || o.f_min_hz <= 0.
        || o.f_max_hz <= o.f_min_hz
        || o.f_max_hz >= 0.25 / dt
    {
        return Err("Eigenmode band must lie below one quarter of the Yee sample rate.".into());
    }
    if !(1..=32).contains(&o.max_modes)
        || !(1e-14..=1e-4).contains(&o.relative_rank_tolerance)
        || !(1e-12..=1e-2).contains(&o.residual_tolerance)
    {
        return Err("Eigenmode inversion has invalid rank, residual or mode bounds.".into());
    }
    let probes = signals.first().map_or(0, Vec::len);
    let samples = signals.first().and_then(|v| v.first()).map_or(0, Vec::len);
    if !(1..=8).contains(&signals.len())
        || !(1..=16).contains(&probes)
        || samples < 32
        || samples > o.max_samples
        || signals
            .iter()
            .any(|s| s.len() != probes || s.iter().any(|p| p.len() != samples))
    {
        return Err(
            "Eigenmode inversion requires equal-length source/probe traces within its bounds."
                .into(),
        );
    }
    if signals.iter().flatten().flatten().any(|v| !v.is_finite()) {
        return Err(fdm::R15.into());
    }
    Ok(samples)
}

struct Candidate {
    mode: Resonance,
    raw_decay: f64,
    strength: f64,
}

struct Window {
    poles: Vec<Candidate>,
    ranks: Vec<usize>,
    bases: Vec<usize>,
    dropped: usize,
    df: f64,
}

fn q(frequency: f64, decay: f64) -> Option<f64> {
    (decay > std::f64::consts::TAU * frequency * 1e-10)
        .then(|| std::f64::consts::PI * frequency / decay)
}

fn window(
    signals: &[Vec<Vec<f64>>],
    dt: f64,
    o: &PencilOptions,
    start: usize,
    samples: usize,
) -> Result<Window, String> {
    let guard = o.guard();
    let probes = signals[0].len();
    let sources = signals.len();
    // A scalar short-window basis can lose rank to numerical collinearity
    // before the full-rank test detects aliasing of the unresolved poles.
    if probes == 1 && sources == 1 && samples as f64 * dt * guard.width() < 3. {
        return Err(fdm::R18.into());
    }
    let scale = signals
        .iter()
        .flatten()
        .flat_map(|p| &p[start..start + samples])
        .map(|v| v.abs())
        .fold(0., f64::max);
    let df = 1. / ((((samples - 3) / 2 + 1) as f64) * dt);
    let mut w = Window {
        poles: Vec::new(),
        ranks: Vec::new(),
        bases: Vec::new(),
        dropped: 0,
        df,
    };
    if scale == 0. {
        return Ok(w);
    }
    let core_count = MATRIX_SIDE_LIMIT / probes.max(sources) - 2 * MARGIN;
    let tiles = (guard.width() / (core_count as f64 * df)).ceil() as usize;
    let origin = guard.low + (0.5 - MARGIN as f64) * df;
    let cache = (samples >= PRIMARY_SAMPLE_LIMIT || start >= PRIMARY_SAMPLE_LIMIT).then(|| {
        fdm::FourierMoments::new(
            signals,
            start,
            (samples - 3) / 2,
            origin,
            dt,
            scale,
            (guard.width() / df).ceil() as usize + 2 * MARGIN + 1,
        )
    });
    let tile_spec = |tile_index: usize| {
        let lo = guard.low + (tile_index * core_count) as f64 * df;
        let hi = (guard.low + ((tile_index + 1) * core_count) as f64 * df).min(guard.high);
        let k = (((hi - lo) / df).ceil() as usize).min(core_count) + 2 * MARGIN;
        let basis: Vec<_> = (0..k)
            .map(|j| origin + (tile_index * core_count + j) as f64 * df)
            .collect();
        ([lo, hi], basis)
    };
    let diagnostics = std::env::var_os("HARP_EIGEN_FDM_DIAGNOSTICS").is_some();
    let window_s0 = if tiles > 1 {
        let mut global: f64 = 0.;
        for tile_index in 0..tiles {
            let (_, basis) = tile_spec(tile_index);
            global = global.max(fdm::tile_s0(
                signals, start, samples, &basis, dt, scale,
                cache.as_ref().map(|c| (c, tile_index * core_count)),
            )?);
        }
        Some(global)
    } else {
        None
    };
    for tile_index in 0..tiles {
        let (core, basis) = tile_spec(tile_index);
        let k = basis.len();
        let result = fdm::decompose(
            fdm::SignalWindow {
                signals,
                start,
                samples,
                dt,
                scale,
            },
            basis,
            core,
            cache.as_ref().map(|c| (c, tile_index * core_count)),
            fdm::DecomposeThresholds {
                tolerance: o.relative_rank_tolerance,
                residual_limit: o.residual_tolerance,
                window_s0,
                diagnostics,
            },
        )?;
        w.bases.push(k);
        let Some((tile, poles)) = result else {
            w.ranks.push(0);
            continue;
        };
        w.ranks.push(tile.rank);
        let mut i = 0;
        while i < poles.len() {
            let first = &poles[i];
            let mut end = i + 1;
            while end < poles.len()
                && (poles[end].frequency - first.frequency).abs() <= 1e-8 * first.frequency
                && (poles[end].decay - first.decay).abs()
                    <= 1e-8 * std::f64::consts::TAU * first.frequency
            {
                end += 1;
            }
            let group = &poles[i..end];
            i = end;
            let Some(residue) = tile.residue(group) else {
                w.dropped += group.len();
                continue;
            };
            let singular = SVD::try_new(residue.clone(), false, false, f64::EPSILON, 100_000)
                .ok_or("Eigenmode residue SVD did not converge.")?
                .singular_values;
            if singular[0] <= 0. {
                w.dropped += group.len();
                continue;
            }
            let residue_rank = singular
                .iter()
                .take_while(|&&s| s >= 1e-6 * singular[0])
                .count();
            let mut source_order = (0..sources).collect::<Vec<_>>();
            source_order.sort_by(|&a, &b| {
                residue
                    .column(b)
                    .norm_squared()
                    .total_cmp(&residue.column(a).norm_squared())
            });
            let frequency_hz = group.iter().map(|p| p.frequency).sum::<f64>() / group.len() as f64;
            let raw_decay = group.iter().map(|p| p.decay).sum::<f64>() / group.len() as f64;
            let q = q(frequency_hz, raw_decay);
            w.poles.push(Candidate {
                raw_decay,
                strength: residue.norm() * scale,
                mode: Resonance {
                    frequency_hz,
                    decay_rate_per_s: if q.is_some() { raw_decay } else { 0. },
                    q,
                    frequency_error_hz: None,
                    decay_error_per_s: None,
                    q_relative_error: None,
                    window_status: "not_compared",
                    extraction_residual: group.iter().map(|p| p.residual).fold(0., f64::max),
                    multiplicity: group.len().min(residue_rank),
                    cluster_size: group.len(),
                    residue_rank,
                    residue_singular_values: singular.iter().map(|x| x * scale).collect(),
                    sources: source_order,
                },
            });
        }
    }
    let peak = w.poles.iter().map(|p| p.strength).fold(0., f64::max);
    let count = w.poles.len();
    w.poles.retain(|p| p.strength >= 1e-10 * peak);
    w.dropped += count - w.poles.len();
    w.poles
        .sort_by(|a, b| a.mode.frequency_hz.total_cmp(&b.mode.frequency_hz));
    Ok(w)
}

/// Single-window frequency fit, for comparison against FFT on the same record.
pub fn extract_window(
    signals: &[Vec<Vec<f64>>],
    dt_s: f64,
    options: &PencilOptions,
) -> Result<Vec<Resonance>, String> {
    let samples = validate(signals, dt_s, options)?;
    Ok(limit(
        window(signals, dt_s, options, 0, samples)?
            .poles
            .into_iter()
            .filter(|p| p.raw_decay >= -1e-8 * std::f64::consts::TAU * p.mode.frequency_hz)
            .map(|p| p.mode),
        options,
    ))
}

fn limit(modes: impl Iterator<Item = Resonance>, options: &PencilOptions) -> Vec<Resonance> {
    let mut count = 0;
    modes
        .filter(|m| m.frequency_hz >= options.f_min_hz && m.frequency_hz <= options.f_max_hz)
        .take_while(|m| {
            let include = count < options.max_modes;
            count += m.multiplicity;
            include
        })
        .collect()
}

/// Independently estimate frequencies and damping on two disjoint free-decay windows.
pub fn extract(
    signals: &[Vec<Vec<f64>>],
    dt_s: f64,
    options: &PencilOptions,
) -> Result<Extraction, String> {
    let samples = validate(signals, dt_s, options)?;
    let primary = samples.min(PRIMARY_SAMPLE_LIMIT);
    let half = primary / 2;
    let w0 = window(signals, dt_s, options, 0, primary)?;
    let w1 = window(signals, dt_s, options, 0, half)?;
    let w2 = window(signals, dt_s, options, primary - half, half)?;
    let mut later = Vec::new();
    let mut error_window_failures = Vec::new();
    for start in (primary..samples).step_by(half) {
        let length = (samples - start).min(half);
        if length < 32 {
            break;
        }
        match window(signals, dt_s, options, start, length) {
            Ok(w) => later.push(w),
            Err(err) => error_window_failures.push((start, length, err)),
        }
    }
    let mut dropped = w0.dropped + w1.dropped + w2.dropped
        + later.iter().map(|w| w.dropped).sum::<usize>();
    let mut confirmed = Vec::new();
    for candidate in &w0.poles {
        let f = candidate.mode.frequency_hz;
        let gap = w0
            .poles
            .iter()
            .filter(|p| !std::ptr::eq(*p, candidate))
            .map(|p| (p.mode.frequency_hz - f).abs())
            .reduce(f64::min)
            .unwrap_or(w1.df);
        let identify = |w: &Window| -> Option<usize> {
            w.poles
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    p.mode.multiplicity == candidate.mode.multiplicity
                        && (p.mode.frequency_hz - f).abs() < gap / 2.
                })
                .min_by(|(_, a), (_, b)| {
                    (a.mode.frequency_hz - f)
                        .abs()
                        .total_cmp(&(b.mode.frequency_hz - f).abs())
                })
                .map(|(index, _)| index)
        };
        let Some(i) = identify(&w1) else {
            dropped += 1;
            continue;
        };
        if candidate.raw_decay < -1e-8 * std::f64::consts::TAU * f {
            return Err(R14.into());
        }
        let first = &w1.poles[i].mode;
        let mut mode = candidate.mode.clone();
        for other in std::iter::once(&w2).chain(&later) {
            let Some(j) = identify(other) else { continue };
            let second = &other.poles[j].mode;
            let max_error = |previous: Option<f64>, value: f64| {
                Some(previous.map_or(value, |old| old.max(value)))
            };
            mode.frequency_error_hz = max_error(
                mode.frequency_error_hz, (first.frequency_hz - second.frequency_hz).abs(),
            );
            mode.decay_error_per_s = max_error(
                mode.decay_error_per_s, (first.decay_rate_per_s - second.decay_rate_per_s).abs(),
            );
            if let Some((q, (a, b))) = mode.q.zip(first.q.zip(second.q)) {
                mode.q_relative_error = max_error(mode.q_relative_error, (a - b).abs() / q);
            }
        }
        if mode.frequency_error_hz.is_some() {
            mode.window_status = "matched";
        } else if (-candidate.raw_decay * (primary - half) as f64 * dt_s).exp() < 1e-12 {
            mode.window_status = "decayed_in_second_window";
        } else {
            mode.window_status = "unmatched_second_window";
        }
        confirmed.push(mode);
    }
    let guard_band_poles = w0
        .poles
        .iter()
        .filter(|p| p.raw_decay >= -1e-8 * std::f64::consts::TAU * p.mode.frequency_hz)
        .map(|p| p.mode.frequency_hz)
        .collect();
    Ok(Extraction {
        modes: limit(confirmed.into_iter(), options),
        guard_band_poles,
        tiles: [w0.ranks.len(), w1.ranks.len(), w2.ranks.len()],
        basis_per_tile: [w0.bases, w1.bases, w2.bases],
        rank: [w0.ranks, w1.ranks, w2.ranks],
        spurious_dropped: dropped,
        samples_per_window: half,
        additional_error_windows: later.len(),
        error_window_failures,
    })
}

#[cfg(test)]
#[path = "hankel_reference.rs"]
mod hankel;

#[cfg(test)]
mod tests {
    use super::*;
    const DT: f64 = 1e-11;
    const MODES: [(f64, f64); 10] = [
        (0.5e9, 1e6),
        (1e9, 0.),
        (2e9, 2e6),
        (2.003e9, 4e6),
        (2.5e9, 0.),
        (2.5e9, 0.),
        (3.71e9, 6e6),
        (4.4e9, 0.),
        (6e9, 3e7),
        (9e9, 0.),
    ];
    fn fixture(n: usize, p: usize, s: usize, modes: &[(f64, f64)]) -> Vec<Vec<Vec<f64>>> {
        (0..s)
            .map(|b| {
                (0..p)
                    .map(|a| {
                        (0..n)
                            .map(|i| {
                                let t = i as f64 * DT;
                                modes
                                    .iter()
                                    .enumerate()
                                    .map(|(m, &(f, g))| {
                                        let m = m as f64;
                                        (0.7 + 1.3 * a as f64 + 2.1 * m).cos()
                                            * (0.4 + 1.7 * b as f64 + 0.9 * m).sin()
                                            * (-g * t).exp()
                                            * (std::f64::consts::TAU * f * t + 0.3 * m).cos()
                                    })
                                    .sum()
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn block_fdm_resolves_split_and_degenerate() {
        let options = PencilOptions::new(1.5e9, 4e9, 8);
        let signals = fixture(200, 4, 4, &MODES);
        let fit = extract_window(&signals, DT, &options).unwrap();
        assert_eq!(fit.len(), 4, "{fit:?}");
        for (m, (f, g)) in fit.iter().zip([MODES[2], MODES[3], MODES[4], MODES[6]]) {
            assert!((m.frequency_hz / f - 1.).abs() < 1e-12, "{m:?}");
            if g > 0. {
                assert!((m.decay_rate_per_s / g - 1.).abs() < 1e-6, "{m:?}");
            }
            assert!(m.extraction_residual < 1e-10, "{m:?}");
        }
        assert_eq!(fit[2].residue_rank, 2);
        assert_eq!(fit[2].multiplicity, 2);
        assert!(fit[2].q.is_none());
        let single = extract_window(&fixture(200, 4, 1, &MODES), DT, &options);
        assert_eq!(single.unwrap_err(), fdm::R18);
        let single = extract_window(&fixture(800, 4, 1, &MODES), DT, &options).unwrap();
        assert_eq!(single.len(), 4);
        assert_eq!(single[2].multiplicity, 1);
        const { assert!(200. * DT < 0.2 / 3e6) };
        let reference = super::hankel::frequencies(&signals, DT, 1.5e9, 4e9).unwrap();
        assert_eq!(reference.len(), 4);
        for (m, f) in fit.iter().zip(reference) {
            assert!((m.frequency_hz / f - 1.).abs() < 1e-9);
        }
    }

    #[test]
    fn no_false_pole_from_strong_neighbour() {
        let mut traces = fixture(400, 2, 2, &[(2e9, 0.)]);
        let neighbour = fixture(400, 2, 2, &[(4.05e9, 0.)]);
        for (a, b) in traces
            .iter_mut()
            .flatten()
            .flatten()
            .zip(neighbour.iter().flatten().flatten())
        {
            *a += 1e3 * b;
        }
        let fit = extract_window(&traces, DT, &PencilOptions::new(1.5e9, 4e9, 8)).unwrap();
        assert_eq!(fit.len(), 1);
        assert!((fit[0].frequency_hz / 2e9 - 1.).abs() < 1e-10);
    }

    #[test]
    fn window_errors_and_whole_clusters() {
        let input = fixture(400, 4, 4, &MODES);
        for (cap, count) in [(2, 2), (3, 4), (8, 5)] {
            let x = extract(&input, DT, &PencilOptions::new(1.5e9, 4e9, cap)).unwrap();
            assert_eq!(x.modes.iter().map(|m| m.multiplicity).sum::<usize>(), count);
            assert!(x.modes.iter().all(|m| {
                m.frequency_error_hz
                    .is_some_and(|err| err < 1e-9 * m.frequency_hz)
            }));
        }
        let mut extra = MODES.to_vec();
        extra.push((2.2e9, 4e10));
        let result = extract(
            &fixture(400, 4, 4, &extra),
            DT,
            &PencilOptions::new(1.5e9, 4e9, 8),
        )
        .unwrap();
        if let Some(mode) = result
            .modes
            .iter()
            .find(|m| (m.frequency_hz / 2.2e9 - 1.).abs() < 1e-6)
        {
            assert_eq!(mode.window_status, "decayed_in_second_window");
        }
    }

    #[test]
    fn growing_resonance_refused() {
        let input = fixture(400, 1, 1, &[(2e9, -1e7)]);
        assert_eq!(
            extract(&input, DT, &PencilOptions::new(1.5e9, 4e9, 2)).unwrap_err(),
            R14
        );
    }

    #[test]
    fn full_rank_refused() {
        let input = fixture(64, 1, 1, &MODES);
        let options = PencilOptions::new(1.5e9, 4e9, 2);
        assert_eq!(extract_window(&input, DT, &options).unwrap_err(), fdm::R18);
    }
}
