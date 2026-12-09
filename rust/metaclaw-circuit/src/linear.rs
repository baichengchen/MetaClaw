//! DC, small-signal and stationary noise around an independently checked bias.
use crate::{
    DaeModel, Error, Result,
    derivatives::{DerivativeSource, current_jacobian, dense_jacobians},
    finite,
    numerics::{NewtonOptions, norm, solve_newton_sparse, solve_newton_with_jacobian},
    sparse::{SparseFactor, SymbolicAnalysis},
};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Validate an additive fixed-pattern frequency operator before assembly.
pub(crate) fn frequency_correction(
    model: &impl DaeModel,
    frequency_hz: f64,
) -> Result<Vec<(usize, usize, Complex64)>> {
    if !frequency_hz.is_finite() {
        return Err(Error::NonFinite);
    }
    let entries = model.frequency_jacobian_correction(frequency_hz)?;
    let n = model.dimension();
    if entries.len() > n.saturating_mul(n).saturating_mul(8) {
        return Err(Error::Budget);
    }
    if entries
        .iter()
        .any(|(r, c, v)| *r >= n || *c >= n || !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(Error::InvalidInput(
            "invalid frequency-domain Jacobian correction".into(),
        ));
    }
    Ok(entries)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OperatingPoint {
    pub state: Vec<f64>,
    pub source: Vec<f64>,
    pub residual_norm: f64,
    pub iterations: usize,
}
pub fn operating_point(
    model: &impl DaeModel,
    source: &[f64],
    initial: &[f64],
    options: &NewtonOptions,
) -> Result<OperatingPoint> {
    operating_point_with_backend(model, source, initial, options, LinearBackend::Dense)
        .map(|(point, _)| point)
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DcStatistics {
    pub backend: LinearBackend,
    pub symbolic_analyses: usize,
    pub numeric_factorizations: usize,
    pub complete_seconds: f64,
}
pub fn operating_point_with_backend(
    model: &impl DaeModel,
    source: &[f64],
    initial: &[f64],
    options: &NewtonOptions,
    backend: LinearBackend,
) -> Result<(OperatingPoint, DcStatistics)> {
    let started = Instant::now();
    model.admit_frequencies(&[0.])?;
    if source.len() != model.dimension() || initial.len() != source.len() {
        return Err(Error::Dimension);
    }
    finite(source)?;
    let residual = |x: &[f64]| {
        let mut f = vec![0.; x.len()];
        model.current(x, &mut f)?;
        for (f, s) in f.iter_mut().zip(source) {
            *f -= s;
        }
        Ok(f)
    };
    let (solved, symbolic_analyses, numeric_factorizations) = match backend {
        LinearBackend::Dense => {
            let solved = solve_newton_with_jacobian(initial, options, residual, |x| {
                current_jacobian(model, x, options.difference_step)
            })?;
            let count = solved.iterations;
            (solved, 0, count)
        }
        LinearBackend::Sparse => {
            let solved = solve_newton_sparse(initial, options, residual, |x| {
                if let Some(entries) = model.analytic_jacobian(x)? {
                    crate::derivatives::validate_entries(&entries)?;
                    if entries.dimension != x.len() {
                        return Err(Error::Dimension);
                    }
                    Ok(entries.current)
                } else {
                    let matrix = current_jacobian(model, x, options.difference_step)?;
                    let mut entries = Vec::with_capacity(x.len() * x.len());
                    for i in 0..x.len() {
                        for j in 0..x.len() {
                            entries.push((i, j, matrix[(i, j)]));
                        }
                    }
                    Ok(entries)
                }
            })?;
            (
                solved.solution,
                solved.symbolic_analyses,
                solved.numeric_factorizations,
            )
        }
    };
    let mut residual = vec![0.; source.len()];
    model.current(&solved.state, &mut residual)?;
    for (r, s) in residual.iter_mut().zip(source) {
        *r -= s;
    }
    if norm(&residual)
        > options
            .absolute_tolerance
            .max(options.relative_tolerance * norm(source))
    {
        return Err(Error::NonConverged {
            stage: "DC source-scaled residual".into(),
            residual: norm(&residual),
        });
    }
    let point = OperatingPoint {
        state: solved.state,
        source: source.to_vec(),
        residual_norm: norm(&residual),
        iterations: solved.iterations,
    };
    Ok((
        point,
        DcStatistics {
            backend,
            symbolic_analyses,
            numeric_factorizations,
            complete_seconds: started.elapsed().as_secs_f64(),
        },
    ))
}
pub struct Linearization {
    pub capacitance: DMatrix<f64>,
    pub conductance: DMatrix<f64>,
    pub derivative_source: DerivativeSource,
}
pub fn linearize(
    model: &impl DaeModel,
    point: &OperatingPoint,
    options: &NewtonOptions,
) -> Result<Linearization> {
    linearize_with_state_limit(model, point, options, 128)
}
/// Explicit bounded capacity for a larger admitted model; legacy linearization
/// retains128 states. This does not change operating-point or frequency gates.
pub fn linearize_with_state_limit(
    model: &impl DaeModel,
    point: &OperatingPoint,
    options: &NewtonOptions,
    maximum_states: usize,
) -> Result<Linearization> {
    if !(1..=256).contains(&maximum_states) {
        return Err(Error::Budget);
    }
    options.validate()?;
    let n = model.dimension();
    if n == 0 || n > maximum_states || point.state.len() != n || point.source.len() != n {
        return Err(Error::Dimension);
    }
    finite(&point.state)?;
    finite(&point.source)?;
    let mut r = vec![0.; n];
    model.current(&point.state, &mut r)?;
    for (v, s) in r.iter_mut().zip(&point.source) {
        *v -= s;
    }
    finite(&r)?;
    if norm(&r)
        > options
            .absolute_tolerance
            .max(options.relative_tolerance * norm(&point.source))
    {
        return Err(Error::NonConverged {
            stage: "operating-point readback".into(),
            residual: norm(&r),
        });
    }
    let derivatives = dense_jacobians(model, &point.state, options.difference_step)?;
    Ok(Linearization {
        capacitance: derivatives.charge,
        conductance: derivatives.current,
        derivative_source: derivatives.source,
    })
}

/// Costs accumulate even when a subsequent factorization or solve fails.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LinearStatistics {
    pub linearizations: usize,
    pub analytic_derivatives: bool,
    pub symbolic_analyses: usize,
    pub factorization_attempts: usize,
    pub factorizations: usize,
    pub rhs_attempts: usize,
    pub successful_rhs: usize,
    pub preparation_seconds: f64,
    pub factorization_seconds: f64,
    pub solve_seconds: f64,
    pub input_nonzeros: usize,
    pub maximum_factor_nonzeros: usize,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearBackend {
    #[default]
    Dense,
    Sparse,
}
enum Factorization {
    Dense {
        matrix: DMatrix<Complex64>,
        lu: nalgebra::linalg::LU<Complex64, nalgebra::Dyn, nalgebra::Dyn>,
    },
    Sparse(SparseFactor),
}
struct FrequencyFactor {
    frequency_hz: f64,
    factor: Factorization,
}

/// One immutable model/bias snapshot. Reuse within this session avoids repeated
/// differentiation and repeated factorization for independent sources.
pub struct PreparedLinearSession<'a, M: DaeModel> {
    model: &'a M,
    linear: Linearization,
    factor: Option<FrequencyFactor>,
    backend: LinearBackend,
    symbolic: Option<SymbolicAnalysis>,
    pattern: Vec<(usize, usize)>,
    statistics: LinearStatistics,
}
impl<'a, M: DaeModel> PreparedLinearSession<'a, M> {
    pub fn new(model: &'a M, point: &OperatingPoint, options: &NewtonOptions) -> Result<Self> {
        Self::with_backend(model, point, options, LinearBackend::Dense)
    }
    pub fn with_backend(
        model: &'a M,
        point: &OperatingPoint,
        options: &NewtonOptions,
        backend: LinearBackend,
    ) -> Result<Self> {
        Self::with_backend_and_state_limit(model, point, options, backend, 128)
    }
    /// Callers must explicitly allocate the larger bounded matrix workspace.
    /// The ordinary constructors preserve their128-state ceiling.
    pub fn with_backend_and_state_limit(
        model: &'a M,
        point: &OperatingPoint,
        options: &NewtonOptions,
        backend: LinearBackend,
        maximum_states: usize,
    ) -> Result<Self> {
        if !(1..=256).contains(&maximum_states) {
            return Err(Error::Budget);
        }
        let started = Instant::now();
        model.admit_frequencies(&[0.])?;
        let linear = linearize_with_state_limit(model, point, options, maximum_states)?;
        let n = model.dimension();
        let mut pattern = Vec::new();
        for i in 0..n {
            for j in 0..n {
                if linear.capacitance[(i, j)] != 0. || linear.conductance[(i, j)] != 0. {
                    pattern.push((i, j));
                }
            }
        }
        // Zero-valued correction entries retain their frequency-varying sparsity.
        for (r, c, _) in frequency_correction(model, 0.)? {
            if !pattern.contains(&(r, c)) {
                pattern.push((r, c));
            }
        }
        pattern.sort_unstable();
        let symbolic = match backend {
            LinearBackend::Dense => None,
            LinearBackend::Sparse => Some(SymbolicAnalysis::analyze(n, &pattern)?),
        };
        let statistics = LinearStatistics {
            linearizations: 1,
            analytic_derivatives: matches!(linear.derivative_source, DerivativeSource::Analytic),
            symbolic_analyses: usize::from(symbolic.is_some()),
            input_nonzeros: pattern.len(),
            preparation_seconds: started.elapsed().as_secs_f64(),
            ..LinearStatistics::default()
        };
        Ok(Self {
            model,
            linear,
            factor: None,
            backend,
            symbolic,
            pattern,
            statistics,
        })
    }
    pub fn statistics(&self) -> &LinearStatistics {
        &self.statistics
    }
    pub fn response(&mut self, frequency_hz: f64, source: &[Complex64]) -> Result<Vec<Complex64>> {
        if !frequency_hz.is_finite() || frequency_hz < 0. {
            return Err(Error::InvalidInput(
                "nonnegative finite AC frequency".into(),
            ));
        }
        if source.len() != self.model.dimension() {
            return Err(Error::Dimension);
        }
        if source
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        // Admission belongs to each query even when the numerical factor is cached.
        self.model.admit_frequencies(&[0., frequency_hz])?;
        if self
            .factor
            .as_ref()
            .is_none_or(|f| f.frequency_hz != frequency_hz)
        {
            self.factor = None;
            self.statistics.factorization_attempts += 1;
            let started = Instant::now();
            let result = (|| {
                let n = self.model.dimension();
                let mut corrections = DMatrix::<Complex64>::zeros(n, n);
                for (r, c, v) in frequency_correction(self.model, frequency_hz)? {
                    if !self.pattern.contains(&(r, c)) {
                        return Err(Error::InvalidInput(
                            "frequency correction changed its fixed sparsity".into(),
                        ));
                    }
                    corrections[(r, c)] += v;
                }
                let value = |i, j| {
                    Complex64::new(
                        self.linear.conductance[(i, j)],
                        std::f64::consts::TAU * frequency_hz * self.linear.capacitance[(i, j)],
                    ) + corrections[(i, j)]
                };
                let factor = match self.backend {
                    LinearBackend::Dense => {
                        let matrix = DMatrix::from_fn(n, n, value);
                        if matrix
                            .iter()
                            .any(|z| !z.re.is_finite() || !z.im.is_finite())
                        {
                            return Err(Error::NonFinite);
                        }
                        let lu = matrix.clone().lu();
                        if !lu.is_invertible() {
                            return Err(Error::Singular);
                        }
                        Factorization::Dense { matrix, lu }
                    }
                    LinearBackend::Sparse => {
                        let entries = self
                            .pattern
                            .iter()
                            .map(|&(i, j)| (i, j, value(i, j)))
                            .collect::<Vec<_>>();
                        let factor = self
                            .symbolic
                            .as_mut()
                            .ok_or(Error::Dimension)?
                            .factorize(&entries)?;
                        self.statistics.maximum_factor_nonzeros = self
                            .statistics
                            .maximum_factor_nonzeros
                            .max(factor.factor_nonzeros);
                        Factorization::Sparse(factor)
                    }
                };
                Ok(FrequencyFactor {
                    frequency_hz,
                    factor,
                })
            })();
            self.statistics.factorization_seconds += started.elapsed().as_secs_f64();
            self.factor = Some(result?);
            self.statistics.factorizations += 1;
        }
        self.statistics.rhs_attempts += 1;
        let started = Instant::now();
        let factor = self.factor.as_ref().ok_or(Error::Singular)?;
        let result = (|| {
            let (matrix, lu) = match &factor.factor {
                Factorization::Dense { matrix, lu } => (matrix, lu),
                Factorization::Sparse(factor) => return factor.solve(source),
            };
            let solved = lu
                .solve(&DVector::from_column_slice(source))
                .ok_or(Error::Singular)?;
            let residual = matrix * &solved - DVector::from_column_slice(source);
            let scale = source.iter().fold(0f64, |v, s| v.hypot(s.norm()));
            let error = residual.iter().fold(0f64, |v, s| v.hypot(s.norm()));
            if solved
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
                || !error.is_finite()
            {
                return Err(Error::NonFinite);
            }
            if error > 1e-10 * scale.max(f64::MIN_POSITIVE) {
                return Err(Error::NonConverged {
                    stage: "prepared AC equation residual".into(),
                    residual: error,
                });
            }
            Ok(solved.as_slice().to_vec())
        })();
        self.statistics.solve_seconds += started.elapsed().as_secs_f64();
        if result.is_ok() {
            self.statistics.successful_rhs += 1;
        }
        result
    }
    pub fn responses(
        &mut self,
        frequency_hz: f64,
        sources: &[Vec<Complex64>],
    ) -> Result<Vec<Vec<Complex64>>> {
        if sources.is_empty() || sources.len() > 1024 {
            return Err(Error::Budget);
        }
        sources
            .iter()
            .map(|source| self.response(frequency_hz, source))
            .collect()
    }
}
impl Linearization {
    fn response(&self, frequency_hz: f64, source: &[Complex64]) -> Result<Vec<Complex64>> {
        let n = self.capacitance.nrows();
        if self.capacitance.ncols() != n || self.conductance.shape() != (n, n) || source.len() != n
        {
            return Err(Error::Dimension);
        }
        if !frequency_hz.is_finite()
            || frequency_hz < 0.
            || source
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        let matrix = DMatrix::from_fn(n, n, |i, j| {
            Complex64::new(
                self.conductance[(i, j)],
                std::f64::consts::TAU * frequency_hz * self.capacitance[(i, j)],
            )
        });
        if matrix
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        let solved = matrix
            .clone()
            .lu()
            .solve(&DVector::from_column_slice(source))
            .ok_or(Error::Singular)?;
        let residual = &matrix * &solved - DVector::from_column_slice(source);
        let scale = source.iter().fold(0f64, |v, s| v.hypot(s.norm()));
        let error = residual.iter().fold(0f64, |v, s| v.hypot(s.norm()));
        if solved
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
            || !error.is_finite()
        {
            return Err(Error::NonFinite);
        }
        if error > 1e-10 * scale.max(f64::MIN_POSITIVE) {
            return Err(Error::NonConverged {
                stage: "AC equation residual".into(),
                residual: error,
            });
        }
        Ok(solved.as_slice().to_vec())
    }
}
pub fn small_signal(
    model: &impl DaeModel,
    point: &OperatingPoint,
    frequency_hz: f64,
    source: &[Complex64],
    options: &NewtonOptions,
) -> Result<Vec<Complex64>> {
    model.admit_frequencies(&[0., frequency_hz])?;
    if frequency_correction(model, frequency_hz)?.is_empty() {
        linearize(model, point, options)?.response(frequency_hz, source)
    } else {
        PreparedLinearSession::new(model, point, options)?.response(frequency_hz, source)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurrentNoise {
    pub origin: String,
    pub equation_vector: Vec<f64>,
    pub one_sided_psd: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NoiseContribution {
    pub origin: String,
    pub output_psd: f64,
}
pub fn stationary_noise(
    model: &impl DaeModel,
    point: &OperatingPoint,
    frequency_hz: f64,
    output: &[f64],
    sources: &[CurrentNoise],
    options: &NewtonOptions,
) -> Result<Vec<NoiseContribution>> {
    model.admit_frequencies(&[0., frequency_hz])?;
    if !frequency_correction(model, frequency_hz)?.is_empty() {
        return Err(Error::Unsupported(
            "stationary noise through distributed frequency-only elements is not yet admitted"
                .into(),
        ));
    }
    let mut prepared = PreparedLinearSession::new(model, point, options)?;
    if output.len() != model.dimension() || sources.len() > 1024 {
        return Err(Error::Dimension);
    }
    finite(output)?;
    let mut result = Vec::with_capacity(sources.len());
    for source in sources {
        if source.origin.trim().is_empty()
            || source.equation_vector.len() != model.dimension()
            || !source.one_sided_psd.is_finite()
            || source.one_sided_psd < 0.
        {
            return Err(Error::InvalidInput(
                "independent stationary noise source".into(),
            ));
        }
        finite(&source.equation_vector)?;
        let drive: Vec<_> = source
            .equation_vector
            .iter()
            .map(|v| Complex64::new(*v, 0.))
            .collect();
        let response = prepared.response(frequency_hz, &drive)?;
        let transfer = response
            .iter()
            .zip(output)
            .map(|(v, w)| v * w)
            .sum::<Complex64>();
        let value = transfer.norm_sqr() * source.one_sided_psd;
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        result.push(NoiseContribution {
            origin: source.origin.clone(),
            output_psd: value,
        });
    }
    Ok(result)
}
/// Classical one-sided Norton current-noise PSD in A^2/Hz.
pub fn johnson_current_psd(
    temperature_k: f64,
    resistance_ohm: f64,
    frequency_hz: f64,
) -> Result<f64> {
    finite(&[temperature_k, resistance_ohm, frequency_hz])?;
    if temperature_k <= 0. || resistance_ohm <= 0. || frequency_hz < 0. {
        return Err(Error::InvalidInput("Johnson noise SI values".into()));
    }
    // Reject use beyond the declared classical approximation domain.
    if 6.626_070_15e-34 * frequency_hz / (1.380_649e-23 * temperature_k) > 0.05 {
        return Err(Error::Unsupported(
            "classical thermal noise frequency domain".into(),
        ));
    }
    let value = 4. * 1.380_649e-23 * temperature_k / resistance_ohm;
    if !value.is_finite() || value <= 0. {
        return Err(Error::NonFinite);
    }
    Ok(value)
}
pub fn noise_factor(source_output_psd: f64, added_output_psd: f64) -> Result<f64> {
    finite(&[source_output_psd, added_output_psd])?;
    if source_output_psd <= 0. || added_output_psd < 0. {
        return Err(Error::InvalidInput("noise contribution powers".into()));
    }
    let value = 1. + added_output_psd / source_output_psd;
    if !value.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(value)
}
