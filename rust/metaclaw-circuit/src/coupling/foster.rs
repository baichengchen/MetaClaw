//! Passive reciprocal Foster matrix synthesis with a continuum storage proof.
//!
//! Each coefficient is a symmetric PSD port matrix in siemens. The dimensionless
//! positive-real basis is 1, s/omega_ref, p/(s+p), or
//! 2*alpha*s/(s*s+2*alpha*s+omega0*omega0). A real energy-coordinate
//! realization has B=C^T and P=I, so its KYP dissipation is nonnegative for
//! every frequency, rather than only on a passivity sampling grid.
use super::PassiveStateSpace;
use crate::{Error, Result, finite};
use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FosterBasis {
    Conductance,
    Capacitance {
        reference_rad_s: f64,
    },
    Relaxation {
        pole_rad_s: f64,
    },
    /// Series R/C admittance G*s/(s+p), including its correlated KYP loss.
    Charging {
        pole_rad_s: f64,
    },
    Resonance {
        frequency_rad_s: f64,
        damping_rad_s: f64,
    },
}
impl FosterBasis {
    pub fn validate(&self) -> Result<()> {
        let positive = |v: f64| v.is_finite() && v > 0.;
        match self {
            Self::Conductance => Ok(()),
            Self::Capacitance { reference_rad_s } if positive(*reference_rad_s) => Ok(()),
            Self::Relaxation { pole_rad_s } | Self::Charging { pole_rad_s }
                if positive(*pole_rad_s) =>
            {
                Ok(())
            }
            Self::Resonance {
                frequency_rad_s,
                damping_rad_s,
            } if positive(*frequency_rad_s) && positive(*damping_rad_s) => Ok(()),
            _ => Err(Error::InvalidInput(
                "positive finite Foster basis frequencies".into(),
            )),
        }
    }
    pub fn value(&self, frequency_hz: f64) -> Result<Complex64> {
        self.validate()?;
        if !frequency_hz.is_finite() {
            return Err(Error::NonFinite);
        }
        let s = Complex64::new(0., std::f64::consts::TAU * frequency_hz);
        let v = match self {
            Self::Conductance => Complex64::new(1., 0.),
            Self::Capacitance { reference_rad_s } => s / reference_rad_s,
            Self::Relaxation { pole_rad_s } => pole_rad_s / (s + pole_rad_s),
            Self::Charging { pole_rad_s } => s / (s + pole_rad_s),
            Self::Resonance {
                frequency_rad_s,
                damping_rad_s,
            } => {
                2. * damping_rad_s * s
                    / (s * s + 2. * damping_rad_s * s + frequency_rad_s * frequency_rad_s)
            }
        };
        if !v.re.is_finite() || !v.im.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(v)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FosterTerm {
    pub basis: FosterBasis,
    pub coefficient_s: Vec<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coverage {
    pub minimum_hz: f64,
    pub maximum_hz: f64,
    pub dc_valid: bool,
}

pub(crate) fn psd_projection(values: &[f64], ports: usize) -> Result<Vec<f64>> {
    if ports == 0 || ports > 8 || values.len() != ports * ports {
        return Err(Error::Dimension);
    }
    finite(values)?;
    let matrix = DMatrix::from_fn(ports, ports, |r, c| {
        0.5 * values[r * ports + c] + 0.5 * values[c * ports + r]
    });
    let eig = SymmetricEigen::new(matrix);
    finite(eig.eigenvalues.as_slice())?;
    let diagonal = DMatrix::from_diagonal(&eig.eigenvalues.map(|v| v.max(0.)));
    let result = &eig.eigenvectors * diagonal * eig.eigenvectors.transpose();
    let mut out = vec![0.; ports * ports];
    for i in 0..ports {
        for j in 0..ports {
            out[i * ports + j] = result[(i, j)];
        }
    }
    finite(&out)?;
    Ok(out)
}
fn coefficient_modes(values: &[f64], ports: usize) -> Result<(Vec<f64>, DMatrix<f64>)> {
    if values.len() != ports * ports {
        return Err(Error::Dimension);
    }
    finite(values)?;
    let scale = values.iter().fold(0f64, |a, v| a.max(v.abs()));
    let tolerance = 128. * f64::EPSILON * (ports as f64) * scale;
    for i in 0..ports {
        for j in 0..ports {
            if (values[i * ports + j] - values[j * ports + i]).abs() > tolerance {
                return Err(Error::InvalidInput(
                    "nonsymmetric Foster coefficient".into(),
                ));
            }
        }
    }
    let matrix = DMatrix::from_fn(ports, ports, |r, c| {
        0.5 * values[r * ports + c] + 0.5 * values[c * ports + r]
    });
    let eig = SymmetricEigen::new(matrix);
    if eig
        .eigenvalues
        .iter()
        .any(|v| !v.is_finite() || *v < -tolerance)
    {
        return Err(Error::InvalidInput(
            "negative Foster coefficient eigenvalue".into(),
        ));
    }
    // Only floating roundoff at the semidefinite boundary is removed.
    Ok((
        eig.eigenvalues.iter().map(|v| v.max(0.)).collect(),
        eig.eigenvectors,
    ))
}

pub fn synthesize_foster(
    ports: usize,
    terms: &[FosterTerm],
    coverage: &Coverage,
) -> Result<PassiveStateSpace> {
    if ports == 0 || ports > 8 || terms.is_empty() || terms.len() > 64 {
        return Err(Error::Budget);
    }
    finite(&[coverage.minimum_hz, coverage.maximum_hz])?;
    if coverage.minimum_hz < 0. || coverage.maximum_hz <= coverage.minimum_hz {
        return Err(Error::InvalidInput("Foster finite coverage".into()));
    }
    let mut d = vec![0.; ports * ports];
    let mut e = d.clone();
    let mut blocks = Vec::new();
    let mut states = 0usize;
    for term in terms {
        term.basis.validate()?;
        let (eigenvalues, vectors) = coefficient_modes(&term.coefficient_s, ports)?;
        match term.basis {
            FosterBasis::Conductance => {
                let p = psd_projection(&term.coefficient_s, ports)?;
                for (a, b) in d.iter_mut().zip(p) {
                    *a += b;
                }
            }
            FosterBasis::Capacitance { reference_rad_s } => {
                let p = psd_projection(&term.coefficient_s, ports)?;
                for (a, b) in e.iter_mut().zip(p) {
                    *a += b / reference_rad_s;
                }
            }
            _ => {
                if matches!(term.basis, FosterBasis::Charging { .. }) {
                    let p = psd_projection(&term.coefficient_s, ports)?;
                    for (a, b) in d.iter_mut().zip(p) {
                        *a += b;
                    }
                }
                for (mode, &value) in eigenvalues.iter().enumerate() {
                    if value == 0. {
                        continue;
                    }
                    let n = if matches!(term.basis, FosterBasis::Resonance { .. }) {
                        2
                    } else {
                        1
                    };
                    states = states.checked_add(n).ok_or(Error::Budget)?;
                    if states > 128 {
                        return Err(Error::Budget);
                    }
                    blocks.push((
                        term.basis.clone(),
                        value,
                        (0..ports).map(|i| vectors[(i, mode)]).collect::<Vec<_>>(),
                    ));
                }
            }
        }
    }
    let mut a = vec![0.; states * states];
    let mut b = vec![0.; states * ports];
    let mut c = vec![0.; ports * states];
    let mut storage = vec![0.; states * states];
    let mut offset = 0;
    for (basis, value, direction) in blocks {
        let (index, gain, n, sign) = match basis {
            FosterBasis::Relaxation { pole_rad_s } => {
                a[offset * states + offset] = -pole_rad_s;
                (offset, (pole_rad_s * value).sqrt(), 1, 1.)
            }
            FosterBasis::Charging { pole_rad_s } => {
                a[offset * states + offset] = -pole_rad_s;
                (offset, (pole_rad_s * value).sqrt(), 1, -1.)
            }
            FosterBasis::Resonance {
                frequency_rad_s,
                damping_rad_s,
            } => {
                a[offset * states + offset + 1] = frequency_rad_s;
                a[(offset + 1) * states + offset] = -frequency_rad_s;
                a[(offset + 1) * states + offset + 1] = -2. * damping_rad_s;
                (offset + 1, (2. * damping_rad_s * value).sqrt(), 2, 1.)
            }
            _ => unreachable!("only dynamical Foster blocks are retained"),
        };
        if !gain.is_finite() {
            return Err(Error::NonFinite);
        }
        for port in 0..ports {
            let v = gain * direction[port];
            b[index * ports + port] = v;
            c[port * states + index] = sign * v;
        }
        for i in offset..offset + n {
            storage[i * states + i] = 1.;
        }
        offset += n;
    }
    let model = PassiveStateSpace {
        ports,
        states,
        a,
        b,
        c,
        d,
        e,
        storage,
        state_units: vec!["sqrt(J)".into(); states],
        minimum_hz: coverage.minimum_hz,
        maximum_hz: coverage.maximum_hz,
        dc_valid: coverage.dc_valid,
    };
    model.validate()?;
    Ok(model)
}

/// Exact one-port series R/L model, not a frequency-only complex termination.
pub fn series_rl(ohms: f64, henries: f64, coverage: &Coverage) -> Result<PassiveStateSpace> {
    finite(&[ohms, henries])?;
    if ohms <= 0. || henries <= 0. {
        return Err(Error::InvalidInput("positive series R/L".into()));
    }
    synthesize_foster(
        1,
        &[FosterTerm {
            basis: FosterBasis::Relaxation {
                pole_rad_s: ohms / henries,
            },
            coefficient_s: vec![1. / ohms],
        }],
        coverage,
    )
}
/// Exact physical series R/C; DC is independently declared open, not guessed.
pub fn series_rc(ohms: f64, farads: f64, coverage: &Coverage) -> Result<PassiveStateSpace> {
    finite(&[ohms, farads])?;
    if ohms <= 0. || farads <= 0. {
        return Err(Error::InvalidInput("positive series R/C".into()));
    }
    synthesize_foster(
        1,
        &[FosterTerm {
            basis: FosterBasis::Charging {
                pole_rad_s: 1. / (ohms * farads),
            },
            coefficient_s: vec![1. / ohms],
        }],
        coverage,
    )
}
/// Exact series R/L/C model. Its DC path is open, and all harmonic impedances
/// follow this same physical realization rather than independent target values.
pub fn series_rlc(
    ohms: f64,
    henries: f64,
    farads: f64,
    coverage: &Coverage,
) -> Result<PassiveStateSpace> {
    finite(&[ohms, henries, farads])?;
    if ohms <= 0. || henries <= 0. || farads <= 0. {
        return Err(Error::InvalidInput("positive series R/L/C".into()));
    }
    synthesize_foster(
        1,
        &[FosterTerm {
            basis: FosterBasis::Resonance {
                frequency_rad_s: 1. / (henries * farads).sqrt(),
                damping_rad_s: ohms / (2. * henries),
            },
            coefficient_s: vec![1. / ohms],
        }],
        coverage,
    )
}
