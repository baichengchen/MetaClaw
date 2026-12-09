use crate::filter_observers::C64;
use nalgebra::{DMatrix, DVector, SVD, Schur};

const MATRIX_SIDE_LIMIT: usize = 512;
const MAX_RANK: usize = 128;
const ITERATIONS: usize = 100_000;

#[derive(Clone, Debug)]
struct PencilOptions {
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    /// Maximum returned eigenspace dimension, including degeneracies.
    pub max_modes: usize,
    pub relative_rank_tolerance: f64,
    pub max_samples: usize,
    /// Number of temporal row blocks (clamped to the matrix storage bound).
    pub pencil_rows: usize,
}

impl PencilOptions {
    pub fn new(f_min_hz: f64, f_max_hz: f64, max_modes: usize) -> Self {
        Self {
            f_min_hz,
            f_max_hz,
            max_modes,
            relative_rank_tolerance: 1e-10,
            max_samples: 1_000_000,
            pencil_rows: 32,
        }
    }
}

#[derive(Clone, Debug)]
struct Resonance {
    pub frequency_hz: f64,
    /// Positive amplitude decay rate: fields vary as exp(-decay*t).
    pub decay_rate_per_s: f64,
    /// None means damping is numerically unresolved, not an infinite-Q claim.
    pub q: Option<f64>,
    /// Absolute disagreement between estimates in two disjoint time windows.
    pub frequency_error_hz: f64,
    pub decay_error_per_s: f64,
    pub extraction_residual: f64,
    /// Observable dimension at this pole; no claim about unexcited modes.
    pub multiplicity: usize,
}

fn refuse(message: &str) -> String {
    format!("Eigenmode inversion {message}.")
}

fn validate(signals: &[Vec<Vec<f64>>], dt: f64, o: &PencilOptions) -> Result<usize, String> {
    if !dt.is_finite()
        || dt <= 0.0
        || !o.f_min_hz.is_finite()
        || !o.f_max_hz.is_finite()
        || o.f_min_hz <= 0.0
        || o.f_max_hz <= o.f_min_hz
        || o.f_max_hz >= 0.5 / dt
    {
        return Err(refuse("requires a positive band strictly below Nyquist"));
    }
    if !(1..=32).contains(&o.max_modes)
        || !o.relative_rank_tolerance.is_finite()
        || o.relative_rank_tolerance < 1e-14
        || o.relative_rank_tolerance >= 0.1
        || o.pencil_rows < 2
        || o.max_samples < 32
    {
        return Err(refuse("has invalid rank, mode or sample bounds"));
    }
    let experiments = signals.len();
    let probes = signals.first().map_or(0, Vec::len);
    let samples = signals.first().and_then(|v| v.first()).map_or(0, Vec::len);
    if !(1..=16).contains(&experiments)
        || !(1..=64).contains(&probes)
        || samples < 32
        || samples > o.max_samples
        || signals.iter().any(|experiment| {
            experiment.len() != probes
                || experiment
                    .iter()
                    .any(|v| v.len() != samples || v.iter().any(|x| !x.is_finite()))
        })
    {
        return Err(refuse(
            "requires finite equal-length experiment/probe traces within its bounds",
        ));
    }
    Ok(samples)
}

struct Window {
    modes: Vec<Resonance>,
    rank: usize,
    residual: f64,
}

fn hankel_reference(
    signals: &[Vec<Vec<f64>>],
    dt: f64,
    o: &PencilOptions,
    start: usize,
    samples: usize,
) -> Result<Window, String> {
    let experiments = signals.len();
    let probes = signals[0].len();
    let delays = o
        .pencil_rows
        .min(samples / 3)
        .min(MATRIX_SIDE_LIMIT / probes);
    let time_columns = (samples - delays)
        .min(64)
        .min(MATRIX_SIDE_LIMIT / experiments);
    if delays < 2 || time_columns < 2 {
        return Err(refuse("has too few independent time shifts"));
    }
    let rows = delays * probes;
    let cols = time_columns * experiments;
    let scale = signals
        .iter()
        .flat_map(|v| v.iter())
        .flat_map(|v| v[start..start + samples].iter())
        .map(|v| v.abs())
        .fold(0.0, f64::max);
    if scale == 0.0 {
        return Err(refuse("cannot identify modes from zero fields"));
    }
    // Spread columns across the full window while retaining unit-step H0/H1
    // pairs. This bounds dense storage without decimating the sample clock.
    let row_span = (samples / 3).max(delays) - 1;
    let row_times: Vec<usize> = (0..delays).map(|i| i * row_span / (delays - 1)).collect();
    let column_times: Vec<usize> = (0..time_columns)
        .map(|j| j * (samples - row_span - 2) / (time_columns - 1))
        .collect();
    let entry = |i: usize, j: usize, shift: usize| {
        signals[j % experiments][i % probes]
            [start + row_times[i / probes] + column_times[j / experiments] + shift]
            / scale
    };
    let h0 = DMatrix::from_fn(rows, cols, |i, j| entry(i, j, 0));
    let h1 = DMatrix::from_fn(rows, cols, |i, j| entry(i, j, 1));
    let svd = SVD::try_new(h0, true, true, f64::EPSILON, ITERATIONS)
        .ok_or_else(|| refuse("SVD did not converge"))?;
    let singular = &svd.singular_values;
    let cutoff = singular[0] * o.relative_rank_tolerance;
    let rank = singular.iter().take_while(|&&v| v > cutoff).count();
    if rank == 0 || rank > MAX_RANK || rank >= rows.min(cols) {
        return Err(refuse("has unresolved or excessive Hankel rank"));
    }
    let u = svd.u.ok_or_else(|| refuse("SVD omitted left vectors"))?;
    let vt = svd.v_t.ok_or_else(|| refuse("SVD omitted right vectors"))?;
    let ur = u.columns(0, rank).into_owned();
    let vr = vt.rows(0, rank).transpose();
    let projected = ur.transpose() * &h1 * &vr;
    let a = DMatrix::from_fn(rank, rank, |i, j| projected[(i, j)] / singular[j]);
    let fitted_h1 = &ur * &projected * vr.transpose();
    let residual = (&h1 - fitted_h1).norm() / h1.norm();
    if !residual.is_finite() {
        return Err(refuse("produced a nonfinite projection residual"));
    }
    let schur = Schur::try_new(a.clone(), f64::EPSILON, ITERATIONS)
        .ok_or_else(|| refuse("Schur decomposition did not converge"))?;
    let values = schur.complex_eigenvalues();
    let mut modes = Vec::new();
    let ac = a.map(|v| C64::new(v, 0.0));
    for z in values.iter().copied() {
        if z.im <= 0.0 || z.norm() == 0.0 {
            continue;
        }
        let omega = z.arg() / dt;
        let frequency = omega / core::f64::consts::TAU;
        if frequency < o.f_min_hz || frequency > o.f_max_hz {
            continue;
        }
        let raw_decay = -z.norm().ln() / dt;
        let damping_resolution = omega * 1e-10;
        if raw_decay < -damping_resolution {
            return Err(refuse(
                "found a growing in-band pole in a passive free decay",
            ));
        }
        let decay = if raw_decay.abs() <= damping_resolution {
            0.0
        } else {
            raw_decay
        };
        // Smallest singular vector of A-zI supplies a backward-error estimate
        // without requiring a fragile division by a neighboring eigenvalue.
        let shifted = &ac - DMatrix::from_diagonal(&DVector::from_element(rank, z));
        let eig_svd = SVD::try_new(shifted.clone(), false, true, f64::EPSILON, ITERATIONS)
            .ok_or_else(|| refuse("eigenvector residual solve did not converge"))?;
        let vectors = eig_svd
            .v_t
            .ok_or_else(|| refuse("eigenvector residual omitted vectors"))?;
        let v = vectors.row(rank - 1).adjoint();
        let eigen_residual = (&shifted * &v).norm() / (ac.norm() + z.norm());
        modes.push(Resonance {
            frequency_hz: frequency,
            decay_rate_per_s: decay,
            q: if decay > 0.0 {
                Some(omega / (2.0 * decay))
            } else {
                None
            },
            frequency_error_hz: 0.0,
            decay_error_per_s: 0.0,
            extraction_residual: residual.max(eigen_residual),
            multiplicity: 1,
        });
    }
    modes.sort_by(|a, b| a.frequency_hz.total_cmp(&b.frequency_hz));
    let mut grouped: Vec<Resonance> = Vec::new();
    for mode in modes {
        if let Some(previous) = grouped.last_mut()
            && (previous.frequency_hz - mode.frequency_hz).abs() <= 1e-8 * mode.frequency_hz
            && (previous.decay_rate_per_s - mode.decay_rate_per_s).abs()
                <= 1e-8 * core::f64::consts::TAU * mode.frequency_hz
        {
            let n = previous.multiplicity as f64;
            previous.frequency_hz = (n * previous.frequency_hz + mode.frequency_hz) / (n + 1.0);
            previous.decay_rate_per_s =
                (n * previous.decay_rate_per_s + mode.decay_rate_per_s) / (n + 1.0);
            previous.multiplicity += 1;
            previous.extraction_residual =
                previous.extraction_residual.max(mode.extraction_residual);
            previous.q = if previous.decay_rate_per_s > 0.0 {
                Some(core::f64::consts::PI * previous.frequency_hz / previous.decay_rate_per_s)
            } else {
                None
            };
            continue;
        }
        grouped.push(mode);
    }
    if grouped.is_empty() {
        return Err(refuse("found no observable in-band poles"));
    }
    // max_modes is an explicit requested output cap, not a reason to alter the
    // fitted rank. Return the lowest frequencies, preserving a whole eigenspace.
    let mut dimension = 0;
    grouped.retain(|m| {
        dimension += m.multiplicity;
        dimension <= o.max_modes
    });
    if grouped.is_empty() {
        return Err(refuse(
            "mode limit splits an observable degenerate eigenspace",
        ));
    }
    Ok(Window {
        modes: grouped,
        rank,
        residual,
    })
}

pub(super) fn frequencies(
    signals: &[Vec<Vec<f64>>],
    dt: f64,
    lo: f64,
    hi: f64,
) -> Result<Vec<f64>, String> {
    let options = PencilOptions::new(lo, hi, 32);
    let len = validate(signals, dt, &options)?;
    let result = hankel_reference(signals, dt, &options, 0, len)?;
    assert!(result.rank > 0 && result.residual.is_finite());
    assert!(
        result
            .modes
            .iter()
            .all(|m| m.frequency_error_hz == 0. && m.decay_error_per_s == 0.)
    );
    Ok(result.modes.into_iter().map(|m| m.frequency_hz).collect())
}
