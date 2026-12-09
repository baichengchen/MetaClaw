//! Raw diagnostics are never passive-model or native-input admission.
use super::{Binding, Provenance, parse_touchstone_scattering};
use crate::{Error, Result, hb::Fourier};
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use serde::Serialize;

/// This type has no qualified state and no conversion into ExtractionSamples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RawDiagnosticStatus {
    RawUnqualified,
}

#[derive(Clone, Debug, Serialize)]
pub struct RawUnqualifiedTouchstoneDiagnostic {
    pub status: RawDiagnosticStatus,
    pub binding: Binding,
    pub provenance: Provenance,
    pub limitations: Vec<String>,
    pub samples: Vec<RawTouchstoneSample>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RawTouchstoneSample {
    pub frequency_hz: f64,
    /// Dimensionless, row-major S11,S12,S21,S22 in the explicit bound port order.
    pub scattering: [Fourier; 4],
    pub maximum_singular_value: f64,
    /// Signed ascending eigenvalues of I-S^H*S; negative values are retained.
    pub absorptivity_eigenvalues: [f64; 2],
    pub raw_admittance: RawAdmittanceDiagnostic,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RawAdmittanceDiagnostic {
    /// Available is an arithmetic result only, including an active/indefinite Y.
    AvailableUnqualified {
        denominator_condition_2: f64,
        admittance_s: [Fourier; 4],
        /// Full row-major (Y+Y^H)/2 in siemens, without PSD modification.
        hermitian_admittance_s: [Fourier; 4],
        hermitian_eigenvalues_s: [f64; 2],
    },
    /// Uses the production converter's unchanged min<=0 or condition>1e12 gate.
    RefusedSingular {
        denominator_singular_values: [f64; 2],
        /// None means the ratio is undefined or unrepresentable, never zero.
        denominator_condition_2: Option<f64>,
    },
}

fn finite_matrix(matrix: &DMatrix<C>) -> Result<()> {
    if matrix
        .iter()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(())
}
fn row_major(matrix: &DMatrix<C>) -> [Fourier; 4] {
    [
        matrix[(0, 0)],
        matrix[(0, 1)],
        matrix[(1, 0)],
        matrix[(1, 1)],
    ]
    .map(Fourier::from)
}
// Closed-form Hermitian2x2 eigenvalues retain their signs. No PSD threshold,
// clamping or passivity projection is applied to these diagnostic quantities.
fn hermitian_eigenvalues(matrix: &DMatrix<C>) -> Result<[f64; 2]> {
    finite_matrix(matrix)?;
    let a = matrix[(0, 0)].re;
    let d = matrix[(1, 1)].re;
    let mid = 0.5 * a + 0.5 * d;
    let off = matrix[(0, 1)];
    let radius = (0.5 * a - 0.5 * d).hypot(off.re.hypot(off.im));
    let eigenvalues = [mid - radius, mid + radius];
    crate::finite(&eigenvalues)?;
    Ok(eigenvalues)
}

fn diagnose_admittance(s: &DMatrix<C>, zref: &[f64]) -> Result<RawAdmittanceDiagnostic> {
    let identity = DMatrix::<C>::identity(2, 2);
    let denominator = &identity + s;
    finite_matrix(&denominator)?;
    let singular = denominator.clone().svd(false, false).singular_values;
    crate::finite(singular.as_slice())?;
    let minimum = singular.min();
    let maximum = singular.max();
    let condition = maximum / minimum;
    if minimum <= 0. || condition > 1e12 {
        return Ok(RawAdmittanceDiagnostic::RefusedSingular {
            denominator_singular_values: [maximum, minimum],
            denominator_condition_2: condition.is_finite().then_some(condition),
        });
    }
    if !condition.is_finite() {
        return Err(Error::NonFinite);
    }
    // Exact same real-reference transform and operation order as the production
    // converter, solely without its passivity admission. No accepted type leaves.
    let y = denominator
        .lu()
        .solve(&(&identity - s))
        .ok_or(Error::Singular)?;
    let mut normalized = DMatrix::zeros(2, 2);
    for i in 0..2 {
        for j in 0..2 {
            normalized[(i, j)] = y[(i, j)] / (zref[i].sqrt() * zref[j].sqrt());
        }
    }
    finite_matrix(&normalized)?;
    let hermitian = (&normalized + normalized.adjoint()) * C::new(0.5, 0.);
    Ok(RawAdmittanceDiagnostic::AvailableUnqualified {
        denominator_condition_2: condition,
        admittance_s: row_major(&normalized),
        hermitian_admittance_s: row_major(&hermitian),
        hermitian_eigenvalues_s: hermitian_eigenvalues(&hermitian)?,
    })
}

/// Strictly decode the same v1 two-port units/options/order/finite literals as
/// production, but retain active S solely for diagnosis. At least three strictly
/// increasing finite nonnegative frequencies and complete provenance are required.
/// This never returns an admitted passive realization or native-validation input.
pub fn diagnose_touchstone_2port(
    text: &str,
    binding: Binding,
    provenance: Provenance,
) -> Result<RawUnqualifiedTouchstoneDiagnostic> {
    let raw = parse_touchstone_scattering(text, &binding)?;
    if raw.len() < 3 || raw.len() > 16384 {
        return Err(Error::Budget);
    }
    provenance.validate()?;
    let mut previous = None;
    let mut samples = Vec::with_capacity(raw.len());
    for row in raw {
        if !row.frequency_hz.is_finite()
            || row.frequency_hz < 0.
            || previous.is_some_and(|f| row.frequency_hz <= f)
        {
            return Err(Error::InvalidInput(
                "complete increasing finite extraction samples".into(),
            ));
        }
        previous = Some(row.frequency_hz);
        let s = DMatrix::from_row_slice(2, 2, &row.scattering);
        finite_matrix(&s)?;
        let absorptivity = DMatrix::<C>::identity(2, 2) - s.adjoint() * &s;
        let absorptivity_eigenvalues = hermitian_eigenvalues(&absorptivity)?;
        let maximum_singular_value = s.clone().svd(false, false).singular_values.max();
        crate::finite(&[maximum_singular_value])?;
        let raw_admittance = diagnose_admittance(&s, &binding.reference_ohms)?;
        samples.push(RawTouchstoneSample {
            frequency_hz: row.frequency_hz,
            scattering: row.scattering.map(Fourier::from),
            maximum_singular_value,
            absorptivity_eigenvalues,
            raw_admittance,
        });
    }
    Ok(RawUnqualifiedTouchstoneDiagnostic {
        status: RawDiagnosticStatus::RawUnqualified,
        binding,
        provenance,
        limitations: vec![
            "RAW UNQUALIFIED: no passivity, calibrated-port, physical or passive-model admission".into(),
            "Signed defects are retained; no clipping, fitting, loss repair or automatic promotion".into(),
            "Raw Y uses only the declared real RMS references; native modal normalization remains unqualified".into(),
        ],
        samples,
    })
}
