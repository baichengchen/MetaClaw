//! Explicit two-sided terminal FDT. Native data is not physical admission.
use crate::{Error, Result, hb::Fourier};
use nalgebra::{DMatrix, linalg::SymmetricEigen};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TerminalThermalCsd {
    pub temperature_k: f64,
    pub covariance_a2_hz: Vec<Vec<Fourier>>,
    pub covariance_scale_a2_hz: f64,
    pub normalized_minimum_eigenvalue: f64,
    pub normalized_maximum_eigenvalue: f64,
    pub positive_semidefinite: bool,
    pub negative_roundoff_eigenvalue: bool,
    pub positivity_error: Option<String>,
    pub convention: String,
}
impl TerminalThermalCsd {
    pub fn matrix(&self) -> DMatrix<C> {
        DMatrix::from_fn(2, 2, |i, j| C::from(self.covariance_a2_hz[i][j]))
    }
}
pub fn terminal_thermal_csd(admittance_s: &[C], temperature_k: f64) -> Result<TerminalThermalCsd> {
    if admittance_s.len() != 4 {
        return Err(Error::Dimension);
    }
    if !temperature_k.is_finite()
        || temperature_k <= 0.
        || admittance_s
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(Error::InvalidInput(
            "finite two-port admittance and explicit positive equilibrium temperature required"
                .into(),
        ));
    }
    let mut covariance = DMatrix::<C>::zeros(2, 2);
    for i in 0..2 {
        for j in 0..2 {
            let a = admittance_s[i * 2 + j];
            let b = admittance_s[j * 2 + i].conj();
            let scale = a.re.abs().max(a.im.abs()).max(b.re.abs()).max(b.im.abs());
            if scale == 0. {
                continue;
            }
            let hermitian_normalized =
                (C::new(a.re / scale, a.im / scale) + C::new(b.re / scale, b.im / scale)) * 0.5;
            let thermal_scale = (2. * 1.380649e-23 * temperature_k) * scale;
            let value = hermitian_normalized * thermal_scale;
            if !value.re.is_finite()
                || !value.im.is_finite()
                || hermitian_normalized.re != 0. && value.re == 0.
                || hermitian_normalized.im != 0. && value.im == 0.
            {
                return Err(Error::InvalidInput(
                    "thermal CSD conversion would overflow or underflow".into(),
                ));
            }
            covariance[(i, j)] = value;
        }
    }
    let scale = covariance
        .iter()
        .fold(0_f64, |s, z| s.max(z.re.abs()).max(z.im.abs()));
    let (minimum, maximum) = if scale == 0. {
        (0., 0.)
    } else {
        let eig = SymmetricEigen::try_new(
            covariance.map(|z| C::new(z.re / scale, z.im / scale)),
            1e-14,
            100_000,
        )
        .ok_or(Error::NonConverged {
            stage: "terminal FDT diagnostic eigensolve".into(),
            residual: f64::MAX,
        })?;
        let low = eig
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let high = eig
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if !low.is_finite() || !high.is_finite() {
            return Err(Error::NonFinite);
        }
        (low, high)
    };
    let admission = crate::periodic::validate_noise_psd(&covariance);
    Ok(TerminalThermalCsd {
        temperature_k,
        covariance_a2_hz: (0..2)
            .map(|i| (0..2).map(|j| covariance[(i, j)].into()).collect())
            .collect(),
        covariance_scale_a2_hz: scale,
        normalized_minimum_eigenvalue: minimum,
        normalized_maximum_eigenvalue: maximum,
        positive_semidefinite: admission.is_ok(),
        negative_roundoff_eigenvalue: minimum < 0.,
        positivity_error: admission.err().map(|e| e.to_string()),
        convention: "two-sided-per-Hz:kBT*(Y+Y^H);RMS;+jwt;no-clipping".into(),
    })
}
