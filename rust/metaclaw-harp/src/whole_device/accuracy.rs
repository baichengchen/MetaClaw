//! Original streamed-QR residual and empirical-domain gates. A frozen input
//! records an offline caller's evidence; this module cannot create that evidence
//! or turn a residual into an output-error or physical convergence certificate.
use super::preparation::{AffineCoefficients, PreparationError};
use nalgebra::Complex;

type Complex64 = Complex<f64>;
const MAX_BYTES: usize = 512 * 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccuracyError {
    Preparation(PreparationError),
    Shape,
    NonFinite,
    Budget,
    Interval,
    Owner,
    MissingFactor,
    MissingDomain,
    Domain,
    FrequencyRoster,
    ResidualGuard,
}
impl From<PreparationError> for AccuracyError {
    fn from(value: PreparationError) -> Self {
        Self::Preparation(value)
    }
}
/// Row-major real QR factor, exactly one unique adjacent coefficient interval.
/// The offline producer must establish its relationship to the full equations.
pub struct ResidualInput<'a> {
    pub interval: [f64; 2],
    pub rows: usize,
    pub values: &'a [f64],
}
/// Explicit retained empirical evidence. This is a trusted offline input, not
/// a validation experiment performed by the online evaluator. The reference
/// must identify the retained evidence; no file, network or hash IO occurs here.
pub struct EmpiricalInput<'a> {
    pub parameter_domain: [f64; 2],
    pub frequencies_hz: &'a [f64],
    pub residual_norm_limit: f64,
    pub evidence_reference: &'a str,
}
struct Factor {
    interval_index: usize,
    values: Box<[f64]>,
    rows: usize,
}
struct Domain {
    bounds: [f64; 2],
    frequencies: Box<[f64]>,
    limit: f64,
    reference: String,
}
/// Immutable evidence bound by borrow to the exact immutable coefficient owner.
/// Same-named families cannot substitute for that owner. Missing interval
/// factors remain an explicit refusal rather than a zero residual.
pub struct FrozenEvidence<'a> {
    model: &'a AffineCoefficients,
    factors: Vec<Factor>,
    domain: Option<Domain>,
    factor_bytes: usize,
}
impl<'a> FrozenEvidence<'a> {
    pub fn bind_offline_evidence(
        model: &'a AffineCoefficients,
        factors: &[ResidualInput<'_>],
        empirical: Option<EmpiricalInput<'_>>,
        maximum_owned_bytes: usize,
    ) -> Result<Self, AccuracyError> {
        if maximum_owned_bytes == 0 || maximum_owned_bytes > MAX_BYTES {
            return Err(AccuracyError::Budget);
        }
        let columns = 1 + 5 * model.rank();
        if factors.len() >= model.knots().len() {
            return Err(AccuracyError::Interval);
        }
        let factor_bytes = factors
            .iter()
            .try_fold(0usize, |total, input| {
                input
                    .values
                    .len()
                    .checked_mul(8)
                    .and_then(|v| total.checked_add(v))
            })
            .ok_or(AccuracyError::Budget)?;
        let domain_bytes = empirical
            .as_ref()
            .map_or(Some(0), |e| {
                e.frequencies_hz
                    .len()
                    .checked_mul(8)
                    .and_then(|n| n.checked_add(e.evidence_reference.len()))
            })
            .ok_or(AccuracyError::Budget)?;
        if model
            .coefficient_bytes()
            .checked_add(factor_bytes)
            .and_then(|n| n.checked_add(domain_bytes))
            .is_none_or(|n| n > maximum_owned_bytes)
        {
            return Err(AccuracyError::Budget);
        }
        let mut owned: Vec<Factor> = Vec::with_capacity(factors.len());
        for input in factors {
            if input.rows == 0
                || input.rows > columns
                || input.rows.checked_mul(columns) != Some(input.values.len())
            {
                return Err(AccuracyError::Shape);
            }
            if input.values.iter().any(|v| !v.is_finite()) {
                return Err(AccuracyError::NonFinite);
            }
            let index = model
                .knots()
                .windows(2)
                .position(|pair| pair == input.interval)
                .ok_or(AccuracyError::Interval)?;
            if owned.iter().any(|f| f.interval_index == index) {
                return Err(AccuracyError::Interval);
            }
            owned.push(Factor {
                interval_index: index,
                rows: input.rows,
                values: input.values.into(),
            });
        }
        let domain = empirical
            .map(|e| {
                if e.parameter_domain[0] > e.parameter_domain[1]
                    || !e.residual_norm_limit.is_finite()
                    || e.residual_norm_limit < 0.
                    || e.evidence_reference.is_empty()
                    || e.evidence_reference.len() > 1024 * 1024
                {
                    return Err(AccuracyError::Domain);
                }
                for width in e.parameter_domain {
                    model.check_query(model.family_id(), width, e.frequencies_hz)?;
                }
                if owned.is_empty() {
                    return Err(AccuracyError::MissingFactor);
                }
                Ok(Domain {
                    bounds: e.parameter_domain,
                    frequencies: e.frequencies_hz.into(),
                    limit: e.residual_norm_limit,
                    reference: e.evidence_reference.into(),
                })
            })
            .transpose()?;
        Ok(Self {
            model,
            factors: owned,
            domain,
            factor_bytes,
        })
    }
    pub fn check_owner(&self, model: &AffineCoefficients) -> Result<(), AccuracyError> {
        if core::ptr::eq(self.model, model) {
            Ok(())
        } else {
            Err(AccuracyError::Owner)
        }
    }
    pub fn factor_bytes(&self) -> usize {
        self.factor_bytes
    }
    pub fn evidence_reference(&self) -> Option<&str> {
        self.domain.as_ref().map(|d| d.reference.as_str())
    }
    pub fn covers_query(&self, width: f64, frequencies: &[f64]) -> bool {
        self.check_domain(width, frequencies).is_ok()
    }
    pub fn check_domain(&self, width: f64, frequencies: &[f64]) -> Result<(), AccuracyError> {
        let d = self.domain.as_ref().ok_or(AccuracyError::MissingDomain)?;
        if !width.is_finite() || width < d.bounds[0] || width > d.bounds[1] {
            return Err(AccuracyError::Domain);
        }
        if d.frequencies.as_ref() != frequencies {
            return Err(AccuracyError::FrequencyRoster);
        }
        self.factor(width)?;
        Ok(())
    }
    pub fn check_guard(&self, norm: f64) -> Result<(), AccuracyError> {
        let d = self.domain.as_ref().ok_or(AccuracyError::MissingDomain)?;
        if !norm.is_finite() {
            return Err(AccuracyError::NonFinite);
        }
        if norm < 0. || norm > d.limit {
            Err(AccuracyError::ResidualGuard)
        } else {
            Ok(())
        }
    }
    fn factor(&self, width: f64) -> Result<&Factor, AccuracyError> {
        let (index, _) = self.model.interval(width)?;
        self.factors
            .iter()
            .find(|f| f.interval_index == index)
            .ok_or(AccuracyError::MissingFactor)
    }
    /// Reuses caller-owned feature and product buffers. Mirrors the original
    /// real/imaginary factor products and scaled norm; no Gram product or basis.
    pub fn residual_norm(
        &self,
        width: f64,
        frequency: f64,
        state: &[Complex64],
        features: &mut [Complex64],
        products: &mut [Complex64],
    ) -> Result<f64, AccuracyError> {
        self.model
            .check_query(self.model.family_id(), width, &[frequency])?;
        let factor = self.factor(width)?;
        let n = self.model.rank();
        let columns = 1 + 5 * n;
        if state.len() != n || features.len() != columns || products.len() < factor.rows {
            return Err(AccuracyError::Shape);
        }
        if state.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            return Err(AccuracyError::NonFinite);
        }
        let (_, t) = self.model.interval(width)?;
        let omega = core::f64::consts::TAU * frequency;
        features[0] = Complex64::new(1., 0.);
        for (i, &q) in state.iter().enumerate() {
            features[1 + i] = Complex64::new((1. - t) * omega * q.im, -(1. - t) * omega * q.re);
            features[1 + n + i] = Complex64::new(t * omega * q.im, -t * omega * q.re);
            features[1 + 2 * n + i] = q;
            features[1 + 3 * n + i] = -(1. - t) * q;
            features[1 + 4 * n + i] = -t * q;
        }
        if features
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(AccuracyError::NonFinite);
        }
        let products = &mut products[..factor.rows];
        let mut scale = 0f64;
        for (row, product) in products.iter_mut().enumerate() {
            *product = factor.values[row * columns..(row + 1) * columns]
                .iter()
                .zip(features.iter())
                .fold(Complex64::default(), |sum, (&a, &b)| sum + a * b);
            if !product.re.is_finite() || !product.im.is_finite() {
                return Err(AccuracyError::NonFinite);
            }
            scale = scale.max(product.re.abs()).max(product.im.abs());
        }
        if scale == 0. {
            return Ok(0.);
        }
        // Preserve the original separate real and imaginary square sums.
        let real = products.iter().map(|z| (z.re / scale).powi(2)).sum::<f64>();
        let imag = products.iter().map(|z| (z.im / scale).powi(2)).sum::<f64>();
        let norm = scale * (real + imag).sqrt();
        if norm.is_finite() {
            Ok(norm)
        } else {
            Err(AccuracyError::NonFinite)
        }
    }
}
