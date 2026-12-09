//! Host preparation of scalar recurrence coefficients. These functions do not
//! compile geometry, fit an antenna response or change any physical model.
use crate::{Error, Layout, grid::derivative_axis};

#[derive(Clone, Debug)]
pub struct PackedCpml {
    pub rank: Vec<i32>,
    pub descriptors: [[usize; 2]; 12],
    pub electric_len: usize,
    pub magnetic_len: usize,
}

impl PackedCpml {
    pub fn new(l: &Layout, profiles: &[f32]) -> Result<Self, Error> {
        l.validate()?;
        if profiles.len() != 3 * l.profile_rows() {
            return Err(Error::Shape);
        }
        if profiles.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut rank = vec![-1; l.profile_rows()];
        let mut active = [[0usize; 3]; 2];
        for (kind, electric) in [true, false].into_iter().enumerate() {
            for (axis, count) in active[kind].iter_mut().enumerate() {
                let n = l.v[axis] as usize;
                for node in 0..n + usize::from(electric) {
                    let row = l.profile_row(axis, node, electric);
                    if !(electric && (node == 0 || node == n)) && profiles[3 * row + 1] != 0. {
                        rank[row] = *count as i32;
                        *count += 1;
                    }
                }
            }
        }
        let mut descriptors = [[0; 2]; 12];
        let mut lengths = [0; 2];
        for (kind, electric) in [true, false].into_iter().enumerate() {
            for c in 0..3 {
                let dims = l.dims(electric, c);
                for term in 0..2 {
                    let axis = derivative_axis(electric, c, term);
                    let extent = active[kind][axis];
                    let count = (0..3)
                        .filter(|&a| a != axis)
                        .fold(extent, |p, a| p * dims[a]);
                    descriptors[6 * kind + 2 * c + term] = [lengths[kind], extent];
                    lengths[kind] += count;
                }
            }
        }
        Ok(Self {
            rank,
            descriptors,
            electric_len: lengths[0],
            magnetic_len: lengths[1],
        })
    }

    pub fn slot(&self, l: &Layout, t: usize, term: usize, electric: bool) -> Option<usize> {
        let (c, mut q) = l.decode(t, electric);
        let axis = derivative_axis(electric, c, term);
        let row = l.profile_row(axis, q[axis] + usize::from(electric), electric);
        let r = self.rank[row];
        if r < 0 {
            return None;
        }
        let [base, extent] = self.descriptors[if electric {
            2 * c + term
        } else {
            6 + 2 * c + term
        }];
        let mut dims = l.dims(electric, c);
        q[axis] = r as usize;
        dims[axis] = extent;
        Some(base + (q[0] * dims[1] + q[1]) * dims[2] + q[2])
    }

    pub fn pack(&self, l: &Layout, dense: &[f32], electric: bool) -> Result<Vec<f32>, Error> {
        let n = l.count(electric);
        if dense.len() != 2 * n {
            return Err(Error::Shape);
        }
        let mut output = vec![
            0.;
            if electric {
                self.electric_len
            } else {
                self.magnetic_len
            }
        ];
        for term in 0..2 {
            for t in 0..n {
                if let Some(slot) = self.slot(l, t, term, electric) {
                    output[slot] = dense[term * n + t];
                } else if dense[term * n + t] != 0. {
                    return Err(Error::NonzeroOmittedHistory);
                }
            }
        }
        Ok(output)
    }
}

/// The Direct source is centered at (step+1/2)dt, with a six-sigma delay.
pub fn gaussian_source(
    steps: usize,
    dt: f64,
    amplitude: f64,
    frequency: f64,
    width: f64,
    phase: f64,
) -> Result<Vec<f64>, Error> {
    if ![dt, amplitude, frequency, width, phase]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(Error::NonFinite);
    }
    if dt <= 0. || frequency <= 0. || width <= 0. || phase.abs() > core::f64::consts::PI {
        return Err(Error::InvalidCoefficient);
    }
    let sigma = 1. / (core::f64::consts::TAU * width);
    Ok((0..steps)
        .map(|step| {
            let tau = (step as f64 + 0.5) * dt - 6. * sigma;
            amplitude
                * (-0.5 * (tau / sigma).powi(2)).exp()
                * (core::f64::consts::TAU * frequency * tau + phase).cos()
        })
        .collect())
}

/// A continuous sine carrier with a raised-cosine turn-on, sampled at the
/// same `(step + 1/2) * dt` source clock as [`gaussian_source`].
///
/// The envelope is `(1 - cos(pi * t / ramp_time)) / 2` before
/// `ramp_time = ramp_periods / frequency_hz`, and one thereafter. Amplitude
/// is the peak Thevenin source voltage; the run owner determines duration.
/// This prepares only the source samples and does not change the Gaussian
/// pulse or the terminal's passive resistance.
pub fn ramped_cw_source(
    steps: usize,
    dt: f64,
    amplitude: f64,
    frequency_hz: f64,
    ramp_periods: f64,
) -> Result<Vec<f64>, Error> {
    if ![dt, amplitude, frequency_hz, ramp_periods]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(Error::NonFinite);
    }
    if dt <= 0. || amplitude < 0. || frequency_hz <= 0. || ramp_periods <= 0. {
        return Err(Error::InvalidCoefficient);
    }
    let ramp_time = ramp_periods / frequency_hz;
    if !ramp_time.is_finite() || ramp_time <= 0. {
        return Err(Error::InvalidCoefficient);
    }
    if steps > 0 {
        let last_time = (steps as f64 - 0.5) * dt;
        if !(core::f64::consts::TAU * frequency_hz * last_time).is_finite() {
            return Err(Error::NonFinite);
        }
    }
    let mut source = Vec::new();
    source.try_reserve_exact(steps).map_err(|_| Error::Overflow)?;
    for step in 0..steps {
        let time = (step as f64 + 0.5) * dt;
        let envelope = if time < ramp_time {
            0.5 * (1. - (core::f64::consts::PI * (time / ramp_time)).cos())
        } else {
            1.
        };
        source.push(amplitude * envelope * (core::f64::consts::TAU * frequency_hz * time).sin());
    }
    Ok(source)
}

pub fn conduction_coefficients(dt: f64, loss: &[f64]) -> Result<(Vec<f32>, Vec<f32>), Error> {
    if !dt.is_finite() || dt <= 0. || loss.iter().any(|x| !x.is_finite() || *x < 0.) {
        return Err(Error::InvalidCoefficient);
    }
    let mut ca = Vec::with_capacity(loss.len());
    let mut cb = Vec::with_capacity(loss.len());
    for &rate in loss {
        let denom = 1. + dt * rate / 2.;
        ca.push(((1. - dt * rate / 2.) / denom) as f32);
        cb.push((dt / denom) as f32);
    }
    Ok((ca, cb))
}

/// Passive-pole scalar factors. The positive poles/residues are explicit input;
/// accepting them does not assert their fit or continuum accuracy.
pub struct CopperCoefficients {
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
    pub coupling: Vec<f64>,
    pub ca: Vec<f32>,
    pub cb: Vec<f32>,
}

pub fn copper_coefficients(
    dt: f64,
    poles: &[f64],
    residues: &[f64],
    area_over_mass: &[f64],
    physical_loss: &[f64],
) -> Result<CopperCoefficients, Error> {
    if poles.is_empty()
        || poles.len() != residues.len()
        || area_over_mass.len() != physical_loss.len()
    {
        return Err(Error::Shape);
    }
    if !dt.is_finite()
        || dt <= 0.
        || poles.iter().any(|x| !x.is_finite() || *x <= 0.)
        || [residues, area_over_mass, physical_loss]
            .iter()
            .any(|s| s.iter().any(|x| !x.is_finite() || *x < 0.))
    {
        return Err(Error::InvalidCoefficient);
    }
    let (alpha, beta): (Vec<_>, Vec<_>) = poles
        .iter()
        .map(|&p| crate::copper::pole_coefficients(p, dt))
        .unzip();
    let mut out = CopperCoefficients {
        alpha,
        beta,
        coupling: Vec::new(),
        ca: Vec::new(),
        cb: Vec::new(),
    };
    for (m, &area) in area_over_mass.iter().enumerate() {
        let mut terms = Vec::with_capacity(residues.len());
        for (q, &residue) in residues.iter().enumerate() {
            let b = area * residue;
            out.coupling.push(b.sqrt());
            terms.push(out.beta[q] * b);
        }
        let d = dt / 2. * pairwise_sum(&terms);
        let physical = dt * physical_loss[m] / 2.;
        let denom = 1. + physical + d;
        out.ca.push(((1. - physical - d) / denom) as f32);
        out.cb.push((dt / denom) as f32);
    }
    Ok(out)
}

// NumPy's contiguous float64 add reduction uses eight interleaved accumulators
// for blocks up to128, then balanced recursion; preserve that preparation order.
fn pairwise_sum(x: &[f64]) -> f64 {
    if x.len() < 8 {
        return x.iter().fold(-0., |s, &v| s + v);
    }
    if x.len() <= 128 {
        let mut r: [f64; 8] = x[..8].try_into().expect("eight entries");
        let mut i = 8;
        while i + 7 < x.len() {
            for k in 0..8 {
                r[k] += x[i + k];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < x.len() {
            s += x[i];
            i += 1;
        }
        s
    } else {
        let half = (x.len() / 2 / 8) * 8;
        pairwise_sum(&x[..half]) + pairwise_sum(&x[half..])
    }
}
