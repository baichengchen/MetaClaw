//! Original `whole_device_core.ReducedFamily` coefficient structure and
//! `OnlineSession._cpu` whitening. Matrices are row-major FP64; intrinsic loss
//! excludes the terminal resistor, which is added exactly once here.
use nalgebra::{
    DMatrix,
    linalg::{Cholesky, SVD, SymmetricEigen},
};

const MAX_ARRAY_BYTES: usize = 512 * 1024 * 1024;
const MAX_FREQUENCIES: usize = 16384;
const STRUCTURE_TOLERANCE: f64 = 1e-11;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparationError {
    Shape,
    NonFinite,
    Budget,
    Family,
    Parameter,
    Frequency,
    Structure,
    Nonconvergence,
    Closed,
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub maximum_owned_bytes: usize,
    pub decomposition_iterations: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            maximum_owned_bytes: MAX_ARRAY_BYTES,
            decomposition_iterations: 100_000,
        }
    }
}
pub struct CoefficientsInput<'a> {
    pub knots: &'a [f64],
    pub masses: &'a [f64],
    pub intrinsic_losses: &'a [f64],
    pub skew: &'a [f64],
    pub terminal: &'a [f64],
    pub z0: f64,
    pub family_id: &'a str,
    pub frequency_band_hz: [f64; 2],
    pub full_dimension: usize,
    /// Retained declaration, never promoted to an accuracy result by this API.
    pub accuracy_scope: &'a str,
}
/// Explicit constructor for the original exact piecewise-affine coefficient
/// law. The caller must establish that physical law offline. Convex endpoint
/// structure checks alone do not prove a native material law or output accuracy.
pub struct AffineCoefficients {
    knots: Box<[f64]>,
    masses: Box<[f64]>,
    losses: Box<[f64]>,
    j: Box<[f64]>,
    b: Box<[f64]>,
    z0: f64,
    family_id: String,
    band: [f64; 2],
    full_dimension: usize,
    accuracy_scope: String,
    limits: Limits,
}
fn finite(values: &[f64]) -> Result<(), PreparationError> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(PreparationError::NonFinite)
    }
}
fn norm(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0f64, |a, b| a.hypot(b))
}
fn row_major(matrix: &DMatrix<f64>) -> Vec<f64> {
    (0..matrix.nrows())
        .flat_map(|i| (0..matrix.ncols()).map(move |j| matrix[(i, j)]))
        .collect()
}
fn structure(
    m: &[f64],
    j: &[f64],
    r: &[f64],
    n: usize,
    iterations: usize,
) -> Result<(), PreparationError> {
    for (matrix, sign) in [(m, -1.), (r, -1.), (j, 1.)] {
        let difference = norm((0..n * n).map(|k| matrix[k] + sign * matrix[(k % n) * n + k / n]));
        if difference > STRUCTURE_TOLERANCE * norm(matrix.iter().copied()).max(f64::MIN_POSITIVE) {
            return Err(PreparationError::Structure);
        }
    }
    if Cholesky::new(DMatrix::from_row_slice(n, n, m)).is_none() {
        return Err(PreparationError::Structure);
    }
    let matrix = DMatrix::from_row_slice(n, n, r);
    // Original eigvalsh reads the lower triangle after symmetry admission.
    let eigen = SymmetricEigen::try_new(matrix.clone(), f64::EPSILON, iterations)
        .ok_or(PreparationError::Nonconvergence)?;
    let singular = SVD::try_new(matrix, false, false, f64::EPSILON, iterations)
        .ok_or(PreparationError::Nonconvergence)?;
    if eigen
        .eigenvalues
        .iter()
        .chain(singular.singular_values.iter())
        .any(|x| !x.is_finite())
    {
        return Err(PreparationError::NonFinite);
    }
    let least = eigen
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let spectral = singular
        .singular_values
        .iter()
        .copied()
        .fold(0f64, f64::max);
    if !least.is_finite() || !spectral.is_finite() {
        return Err(PreparationError::NonFinite);
    }
    if least < -STRUCTURE_TOLERANCE * spectral.max(f64::MIN_POSITIVE) {
        return Err(PreparationError::Structure);
    }
    Ok(())
}
impl AffineCoefficients {
    pub fn prepare_exact_piecewise_affine(
        input: CoefficientsInput<'_>,
        limits: Limits,
    ) -> Result<Self, PreparationError> {
        let n = input.terminal.len();
        let k = input.knots.len();
        if n == 0 || n > 4096 || k < 2 {
            return Err(PreparationError::Shape);
        }
        let square = n.checked_mul(n).ok_or(PreparationError::Budget)?;
        let endpoints = square.checked_mul(k).ok_or(PreparationError::Budget)?;
        if input.skew.len() != square
            || input.masses.len() != endpoints
            || input.intrinsic_losses.len() != endpoints
            || input.full_dimension < n
        {
            return Err(PreparationError::Shape);
        }
        let count = [k, endpoints, endpoints, square, n]
            .iter()
            .try_fold(0usize, |a, b| a.checked_add(*b))
            .ok_or(PreparationError::Budget)?;
        let bytes = count.checked_mul(8).ok_or(PreparationError::Budget)?;
        if limits.maximum_owned_bytes == 0
            || limits.maximum_owned_bytes > MAX_ARRAY_BYTES
            || bytes > limits.maximum_owned_bytes
            || limits.decomposition_iterations == 0
            || limits.decomposition_iterations > 100_000
        {
            return Err(PreparationError::Budget);
        }
        if input.family_id.is_empty()
            || input.family_id.len() > 1024 * 1024
            || input.accuracy_scope.len() > 1024 * 1024
        {
            return Err(PreparationError::Family);
        }
        for values in [
            input.knots,
            input.masses,
            input.intrinsic_losses,
            input.skew,
            input.terminal,
            &input.frequency_band_hz,
        ] {
            finite(values)?;
        }
        if !input.z0.is_finite() || input.z0 <= 0. {
            return Err(PreparationError::Structure);
        }
        if input.frequency_band_hz[0] <= 0.
            || input.frequency_band_hz[0] > input.frequency_band_hz[1]
        {
            return Err(PreparationError::Frequency);
        }
        if input.knots.windows(2).any(|w| w[1] <= w[0]) {
            return Err(PreparationError::Parameter);
        }
        for index in 0..k {
            structure(
                &input.masses[index * square..(index + 1) * square],
                input.skew,
                &input.intrinsic_losses[index * square..(index + 1) * square],
                n,
                limits.decomposition_iterations,
            )?;
        }
        Ok(Self {
            knots: input.knots.into(),
            masses: input.masses.into(),
            losses: input.intrinsic_losses.into(),
            j: input.skew.into(),
            b: input.terminal.into(),
            z0: input.z0,
            family_id: input.family_id.into(),
            band: input.frequency_band_hz,
            full_dimension: input.full_dimension,
            accuracy_scope: input.accuracy_scope.into(),
            limits,
        })
    }
    pub fn rank(&self) -> usize {
        self.b.len()
    }
    pub fn full_dimension(&self) -> usize {
        self.full_dimension
    }
    pub fn family_id(&self) -> &str {
        &self.family_id
    }
    pub fn accuracy_scope(&self) -> &str {
        &self.accuracy_scope
    }
    pub fn z0(&self) -> f64 {
        self.z0
    }
    pub fn frequency_band_hz(&self) -> [f64; 2] {
        self.band
    }
    pub fn terminal(&self) -> &[f64] {
        &self.b
    }
    pub fn skew(&self) -> &[f64] {
        &self.j
    }
    pub fn coefficient_bytes(&self) -> usize {
        (self.knots.len() + self.masses.len() + self.losses.len() + self.j.len() + self.b.len()) * 8
    }
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }
    pub fn endpoint_mass(&self, index: usize) -> Option<&[f64]> {
        let square = self.rank() * self.rank();
        if index >= self.knots.len() {
            return None;
        }
        Some(&self.masses[index * square..(index + 1) * square])
    }
    pub fn endpoint_intrinsic_loss(&self, index: usize) -> Option<&[f64]> {
        let square = self.rank() * self.rank();
        if index >= self.knots.len() {
            return None;
        }
        Some(&self.losses[index * square..(index + 1) * square])
    }
    pub fn check_query(
        &self,
        family: &str,
        width: f64,
        frequencies: &[f64],
    ) -> Result<(), PreparationError> {
        self.validate_query(family, width, frequencies)
    }
    pub fn interval(&self, width: f64) -> Result<(usize, f64), PreparationError> {
        if !width.is_finite() || width < self.knots[0] || width > self.knots[self.knots.len() - 1] {
            return Err(PreparationError::Parameter);
        }
        // Right-sided knot selection, including the final endpoint.
        let index = self
            .knots
            .partition_point(|&k| k <= width)
            .saturating_sub(1)
            .min(self.knots.len() - 2);
        let fraction = (width - self.knots[index]) / (self.knots[index + 1] - self.knots[index]);
        if !fraction.is_finite() {
            return Err(PreparationError::NonFinite);
        }
        Ok((index, fraction))
    }
    pub fn assemble_into(
        &self,
        width: f64,
        mass: &mut [f64],
        loss: &mut [f64],
    ) -> Result<(), PreparationError> {
        let n = self.rank() * self.rank();
        if mass.len() != n || loss.len() != n {
            return Err(PreparationError::Shape);
        }
        let (index, t) = self.interval(width)?;
        for i in 0..n {
            mass[i] = (1. - t) * self.masses[index * n + i] + t * self.masses[(index + 1) * n + i];
            loss[i] = (1. - t) * self.losses[index * n + i] + t * self.losses[(index + 1) * n + i];
        }
        Ok(())
    }
    fn validate_query(
        &self,
        family: &str,
        width: f64,
        frequencies: &[f64],
    ) -> Result<(), PreparationError> {
        if family != self.family_id {
            return Err(PreparationError::Family);
        }
        self.interval(width)?;
        if frequencies.is_empty()
            || frequencies.len() > MAX_FREQUENCIES
            || frequencies
                .iter()
                .any(|f| !f.is_finite() || *f <= 0. || *f < self.band[0] || *f > self.band[1])
        {
            return Err(PreparationError::Frequency);
        }
        Ok(())
    }
}

/// Immutable factors for one width, never a propagated or spectral answer.
pub struct WhitenedOperator {
    width: f64,
    mass: Vec<f64>,
    intrinsic_loss: Vec<f64>,
    terminated_loss: Vec<f64>,
    generator: Vec<f64>,
    lower: Vec<f64>,
    white_generator: Vec<f64>,
    white_port: Vec<f64>,
}
impl WhitenedOperator {
    pub fn width(&self) -> f64 {
        self.width
    }
    pub fn mass(&self) -> &[f64] {
        &self.mass
    }
    pub fn intrinsic_loss(&self) -> &[f64] {
        &self.intrinsic_loss
    }
    pub fn terminated_loss(&self) -> &[f64] {
        &self.terminated_loss
    }
    pub fn generator(&self) -> &[f64] {
        &self.generator
    }
    pub fn lower(&self) -> &[f64] {
        &self.lower
    }
    pub fn white_generator(&self) -> &[f64] {
        &self.white_generator
    }
    pub fn white_port(&self) -> &[f64] {
        &self.white_port
    }
    fn prepare(model: &AffineCoefficients, width: f64) -> Result<Self, PreparationError> {
        let n = model.rank();
        let square = n * n;
        // Output factors plus bounded decomposition staging. This is a stricter
        // declared preparation-workspace admission, not a changed equation.
        let budget = square
            .checked_mul(16)
            .and_then(|v| v.checked_add(n * 4))
            .and_then(|v| v.checked_mul(8))
            .ok_or(PreparationError::Budget)?;
        if budget > model.limits.maximum_owned_bytes {
            return Err(PreparationError::Budget);
        }
        let mut mass = vec![0.; square];
        let mut intrinsic_loss = vec![0.; square];
        model.assemble_into(width, &mut mass, &mut intrinsic_loss)?;
        let terminated_loss: Vec<_> = (0..square)
            .map(|k| intrinsic_loss[k] + model.b[k / n] * model.b[k % n] / model.z0)
            .collect();
        let generator: Vec<_> = model
            .j
            .iter()
            .zip(&terminated_loss)
            .map(|(j, r)| j - r)
            .collect();
        let lower = row_major(
            &Cholesky::new(DMatrix::from_row_slice(n, n, &mass))
                .ok_or(PreparationError::Structure)?
                .l(),
        );
        let mut left = vec![0.; square];
        forward(&lower, &generator, n, n, &mut left)?;
        let transpose: Vec<_> = (0..square).map(|k| left[(k % n) * n + k / n]).collect();
        let mut white_transpose = vec![0.; square];
        forward(&lower, &transpose, n, n, &mut white_transpose)?;
        let white_generator = (0..square)
            .map(|k| white_transpose[(k % n) * n + k / n])
            .collect();
        let mut white_port = vec![0.; n];
        forward(&lower, &model.b, n, 1, &mut white_port)?;
        Ok(Self {
            width,
            mass,
            intrinsic_loss,
            terminated_loss,
            generator,
            lower,
            white_generator,
            white_port,
        })
    }
}
fn forward(
    lower: &[f64],
    rhs: &[f64],
    n: usize,
    columns: usize,
    out: &mut [f64],
) -> Result<(), PreparationError> {
    for i in 0..n {
        for j in 0..columns {
            let mut value = rhs[i * columns + j];
            for k in 0..i {
                value -= lower[i * n + k] * out[k * columns + j];
            }
            out[i * columns + j] = value / lower[i * n + i];
        }
    }
    finite(out)
}
pub struct PreparedQuery<'a> {
    pub operator: &'a WhitenedOperator,
    pub reused: bool,
    pub preparation_count: u64,
}
/// Borrowing the exact immutable family prevents any model replacement while
/// its factors are reused. A changed width builds all staged factors before
/// replacing the cache. No output or dynamic state is cached.
pub struct QueryPreparation<'a> {
    model: &'a AffineCoefficients,
    cached: Option<WhitenedOperator>,
    count: u64,
    closed: bool,
}
impl<'a> QueryPreparation<'a> {
    pub fn new(model: &'a AffineCoefficients) -> Self {
        Self {
            model,
            cached: None,
            count: 0,
            closed: false,
        }
    }
    pub fn prepare(
        &mut self,
        family: &str,
        width: f64,
        frequencies: &[f64],
    ) -> Result<PreparedQuery<'_>, PreparationError> {
        if self.closed {
            return Err(PreparationError::Closed);
        }
        self.model.validate_query(family, width, frequencies)?;
        let reused = self.cached.as_ref().is_some_and(|c| c.width == width);
        if !reused {
            let next = self.count.checked_add(1).ok_or(PreparationError::Budget)?;
            let staged = WhitenedOperator::prepare(self.model, width)?;
            self.cached = Some(staged);
            self.count = next;
        }
        Ok(PreparedQuery {
            operator: self.cached.as_ref().expect("validated prepared factors"),
            reused,
            preparation_count: self.count,
        })
    }
    pub fn close(&mut self) {
        self.cached = None;
        self.closed = true;
    }
}
