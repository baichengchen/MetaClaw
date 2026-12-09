//! Training-only real-conjugate vector pole relocation, independently written
//! from Gustavsen/Semlyen's mathematical formulation (1999, SINTEF):
//! https://www.sintef.no/globalassets/project/vectfit/vector_fitting_1999.pdf
//! No external fitting implementation is embedded. These identified poles are
//! candidates for the subsequent PSD-constrained passive fit; neither a stable
//! scalar trace fit nor pole reflection supplies physical admission.
use super::{extraction::ExtractionSamples, foster::FosterBasis};
use crate::{Error, Result, hb::Fourier};
use nalgebra::{DMatrix, DVector, linalg::Schur};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoleControls {
    pub complex_pairs: usize,
    pub iterations: usize,
    pub initial_minimum_hz: f64,
    pub initial_maximum_hz: f64,
    pub initial_damping_ratio: f64,
    pub frequency_scale_hz: f64,
    pub minimum_decay_rad_s: f64,
    pub svd_relative_tolerance: f64,
    pub plan_identity: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoleIteration {
    pub iteration: usize,
    pub numerical_rank: usize,
    pub reflected_poles: usize,
    pub poles_rad_s: Vec<Fourier>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoleReport {
    pub basis: Vec<FosterBasis>,
    pub iterations: Vec<PoleIteration>,
    pub training_indices: Vec<usize>,
    pub plan_identity: String,
}
#[derive(Clone, Debug)]
enum Pole {
    Real(f64),
    Pair(f64, f64),
}
impl Pole {
    fn dimension(&self) -> usize {
        if matches!(self, Self::Real(_)) { 1 } else { 2 }
    }
    fn values(&self, s: Complex64) -> Vec<Complex64> {
        match self {
            Self::Real(a) => vec![1. / (s - a)],
            Self::Pair(a, b) => {
                let first = 1. / (s - Complex64::new(*a, *b));
                let second = 1. / (s - Complex64::new(*a, -*b));
                vec![first + second, Complex64::new(0., 1.) * (first - second)]
            }
        }
    }
}
pub fn identify_foster_basis(
    data: &ExtractionSamples,
    training_indices: &[usize],
    controls: &PoleControls,
) -> Result<PoleReport> {
    data.validate()?;
    if !(1..=12).contains(&controls.complex_pairs)
        || !(1..=32).contains(&controls.iterations)
        || training_indices.len() < 4 * controls.complex_pairs + 2
        || controls.plan_identity.trim().is_empty()
    {
        return Err(Error::Budget);
    }
    for v in [
        controls.initial_minimum_hz,
        controls.initial_maximum_hz,
        controls.initial_damping_ratio,
        controls.frequency_scale_hz,
        controls.minimum_decay_rad_s,
        controls.svd_relative_tolerance,
    ] {
        if !v.is_finite() || v <= 0. {
            return Err(Error::InvalidInput(
                "positive pole identification controls".into(),
            ));
        }
    }
    if controls.initial_minimum_hz >= controls.initial_maximum_hz
        || controls.svd_relative_tolerance >= 1.
    {
        return Err(Error::InvalidInput(
            "pole identification range/tolerance".into(),
        ));
    }
    let mut used = std::collections::BTreeSet::new();
    for &i in training_indices {
        if i >= data.samples.len() || !used.insert(i) {
            return Err(Error::InvalidInput(
                "exact unique training pole roster".into(),
            ));
        }
    }
    let p = data.binding.port_names.len();
    let omega_scale = std::f64::consts::TAU * controls.frequency_scale_hz;
    let minimum_decay = controls.minimum_decay_rad_s / omega_scale;
    let mut poles = (0..controls.complex_pairs)
        .map(|i| {
            let ratio = (i as f64 + 0.5) / (controls.complex_pairs as f64);
            let f = controls.initial_minimum_hz
                + (controls.initial_maximum_hz - controls.initial_minimum_hz) * ratio;
            let imaginary = f / controls.frequency_scale_hz;
            Pole::Pair(
                -(controls.initial_damping_ratio * imaginary).max(minimum_decay),
                imaginary,
            )
        })
        .collect::<Vec<_>>();
    let trace = training_indices
        .iter()
        .map(|&i| {
            (0..p)
                .map(|port| Complex64::from(data.samples[i].admittance_s[port * p + port]))
                .sum::<Complex64>()
        })
        .collect::<Vec<_>>();
    let scale = trace.iter().map(|v| v.norm()).fold(0f64, f64::max);
    if !scale.is_finite() || scale == 0. {
        return Err(Error::Singular);
    }
    let mut history = Vec::new();
    for iteration in 0..controls.iterations {
        let n = poles.iter().map(Pole::dimension).sum::<usize>();
        let columns = 2 * n + 2;
        let mut matrix = DMatrix::zeros(2 * training_indices.len(), columns);
        let mut rhs = DVector::zeros(2 * training_indices.len());
        for (row, (&sample, &response)) in training_indices.iter().zip(&trace).enumerate() {
            let s = Complex64::new(
                0.,
                data.samples[sample].frequency_hz / controls.frequency_scale_hz,
            );
            let values = poles
                .iter()
                .flat_map(|pole| pole.values(s))
                .collect::<Vec<_>>();
            let f = response / scale;
            for j in 0..n {
                matrix[(2 * row, j)] = values[j].re;
                matrix[(2 * row + 1, j)] = values[j].im;
                let d = -f * values[j];
                matrix[(2 * row, n + 2 + j)] = d.re;
                matrix[(2 * row + 1, n + 2 + j)] = d.im;
            }
            matrix[(2 * row, n)] = 1.;
            matrix[(2 * row, n + 1)] = s.re;
            matrix[(2 * row + 1, n + 1)] = s.im;
            rhs[2 * row] = f.re;
            rhs[2 * row + 1] = f.im;
        }
        let mut column_scales = Vec::with_capacity(columns);
        for j in 0..columns {
            let norm = matrix.column(j).norm();
            if !norm.is_finite() || norm == 0. {
                return Err(Error::Singular);
            }
            column_scales.push(norm);
            matrix.column_mut(j).scale_mut(1. / norm);
        }
        let svd = matrix.svd(true, true);
        let tolerance = controls.svd_relative_tolerance * svd.singular_values.max();
        let rank = svd
            .singular_values
            .iter()
            .filter(|v| **v > tolerance)
            .count();
        let mut solution = svd.solve(&rhs, tolerance).map_err(|_| Error::Singular)?;
        for j in 0..columns {
            solution[j] /= column_scales[j];
        }
        if solution.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut a = DMatrix::<f64>::zeros(n, n);
        let mut b = vec![0.; n];
        let mut offset = 0;
        for pole in &poles {
            match pole {
                Pole::Real(real) => {
                    a[(offset, offset)] = *real;
                    b[offset] = 1.;
                    offset += 1;
                }
                Pole::Pair(real, imaginary) => {
                    a[(offset, offset)] = *real;
                    a[(offset + 1, offset + 1)] = *real;
                    a[(offset, offset + 1)] = *imaginary;
                    a[(offset + 1, offset)] = -*imaginary;
                    b[offset] = 2.;
                    offset += 2;
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                a[(i, j)] -= b[i] * solution[n + 2 + j];
            }
        }
        let schur =
            Schur::try_new(a, 32. * f64::EPSILON, 32768).ok_or_else(|| Error::NonConverged {
                stage: "vector pole relocation Schur".into(),
                residual: f64::MAX,
            })?;
        let eigen = schur.complex_eigenvalues();
        let mut next = Vec::new();
        let mut reflected = 0;
        for value in eigen.iter() {
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(Error::NonFinite);
            }
            if value.re >= 0. {
                reflected += 1;
            }
            let real = -value.re.abs().max(minimum_decay);
            if value.im.abs() <= 1e-10 * value.norm().max(1.) {
                next.push(Pole::Real(real));
            } else if value.im > 0. {
                next.push(Pole::Pair(real, value.im));
            }
        }
        if next.iter().map(Pole::dimension).sum::<usize>() != n {
            return Err(Error::InvalidInput("unpaired real pole relocation".into()));
        }
        next.sort_by(|a, b| {
            let av = match a {
                Pole::Real(a) => *a,
                Pole::Pair(_, b) => *b,
            };
            let bv = match b {
                Pole::Real(a) => *a,
                Pole::Pair(_, b) => *b,
            };
            av.total_cmp(&bv)
        });
        let recorded = next
            .iter()
            .flat_map(|pole| match pole {
                Pole::Real(r) => vec![Fourier {
                    re: r * omega_scale,
                    im: 0.,
                }],
                Pole::Pair(r, i) => vec![
                    Fourier {
                        re: r * omega_scale,
                        im: i * omega_scale,
                    },
                    Fourier {
                        re: r * omega_scale,
                        im: -i * omega_scale,
                    },
                ],
            })
            .collect();
        history.push(PoleIteration {
            iteration: iteration + 1,
            numerical_rank: rank,
            reflected_poles: reflected,
            poles_rad_s: recorded,
        });
        poles = next;
    }
    let mut basis = vec![
        FosterBasis::Conductance,
        FosterBasis::Capacitance {
            reference_rad_s: omega_scale,
        },
    ];
    for pole in poles {
        if let Pole::Real(a) = pole {
            basis.push(FosterBasis::Charging {
                pole_rad_s: -a * omega_scale,
            });
        }
        basis.push(match pole {
            Pole::Real(a) => FosterBasis::Relaxation {
                pole_rad_s: -a * omega_scale,
            },
            Pole::Pair(a, b) => FosterBasis::Resonance {
                frequency_rad_s: a.hypot(b) * omega_scale,
                damping_rad_s: -a * omega_scale,
            },
        });
    }
    Ok(PoleReport {
        basis,
        iterations: history,
        training_indices: training_indices.to_vec(),
        plan_identity: controls.plan_identity.clone(),
    })
}
