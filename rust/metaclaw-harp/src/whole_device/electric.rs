//! Exact lossless-magnetic block elimination from `whole_device_electric`.
//! This reduces a harmonic matrix dimension without deleting physical modes.
//! Preparation is reusable by a CUDA caller; the independent CPU quadratic
//! method is a verification route, not the migrated batched CUDA backend.
use super::preparation::{AffineCoefficients, PreparationError};
use nalgebra::{Complex, DMatrix, DVector, linalg::Cholesky};
type Complex64 = Complex<f64>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElectricError {
    Preparation(PreparationError),
    NotAdmitted,
    Budget,
    Shape,
    NonFinite,
    Singular,
    Cancelled,
}
impl From<PreparationError> for ElectricError {
    fn from(e: PreparationError) -> Self {
        Self::Preparation(e)
    }
}
/// The borrowed coefficient owner cannot be changed or replaced while this
/// plan exists. All admission comparisons are exact zeros/equality, matching
/// the original. There is no threshold-based removal of magnetic loss/coupling.
pub struct ElectricPlan<'a> {
    model: &'a AffineCoefficients,
    ne: usize,
    nh: usize,
    magnetic_mass: Vec<f64>,
    curl: Vec<f64>,
    transfer: Vec<f64>,
    stiffness: Vec<f64>,
    maximum_workspace_bytes: usize,
}
pub struct QuadraticStates {
    /// Row-major state-major/frequency-minor, electric then magnetic.
    pub states: Vec<Complex64>,
    pub frequency_count: usize,
    pub dense_electric_solves: usize,
}
fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
impl<'a> ElectricPlan<'a> {
    pub fn prepare(
        model: &'a AffineCoefficients,
        electric_rank: usize,
        maximum_workspace_bytes: usize,
    ) -> Result<Self, ElectricError> {
        let n = model.rank();
        let ne = electric_rank;
        if ne == 0 || ne >= n {
            return Err(ElectricError::NotAdmitted);
        }
        let nh = n - ne;
        if maximum_workspace_bytes == 0
            || maximum_workspace_bytes > 512 * 1024 * 1024
            || n.checked_mul(n)
                .and_then(|s| s.checked_mul(128))
                .is_none_or(|v| v > maximum_workspace_bytes)
        {
            return Err(ElectricError::Budget);
        }
        let base = model.endpoint_mass(0).expect("admitted endpoints");
        for k in 0..model.knots().len() {
            let mass = model.endpoint_mass(k).expect("admitted endpoints");
            let loss = model
                .endpoint_intrinsic_loss(k)
                .expect("admitted endpoints");
            for i in 0..n {
                for j in 0..n {
                    let opposite = (i < ne) != (j < ne);
                    if (opposite && mass[i * n + j] != 0.)
                        || ((i >= ne || j >= ne) && loss[i * n + j] != 0.)
                        || (i >= ne && j >= ne && mass[i * n + j] != base[i * n + j])
                        || (!opposite && model.skew()[i * n + j] != 0.)
                    {
                        return Err(ElectricError::NotAdmitted);
                    }
                }
            }
        }
        if model.terminal()[ne..].iter().any(|&v| v != 0.) {
            return Err(ElectricError::NotAdmitted);
        }
        let magnetic_mass: Vec<_> = (0..nh)
            .flat_map(|i| (0..nh).map(move |j| base[(ne + i) * n + ne + j]))
            .collect();
        let curl: Vec<_> = (0..nh)
            .flat_map(|i| (0..ne).map(move |j| -model.skew()[(ne + i) * n + j]))
            .collect();
        let lower = Cholesky::new(DMatrix::from_row_slice(nh, nh, &magnetic_mass))
            .ok_or(ElectricError::Singular)?;
        let solved = lower.solve(&DMatrix::from_row_slice(nh, ne, &curl));
        let mut transfer = Vec::with_capacity(nh * ne);
        for i in 0..nh {
            for j in 0..ne {
                transfer.push(solved[(i, j)]);
            }
        }
        let mut stiffness = vec![0.; ne * ne];
        for i in 0..ne {
            for j in 0..ne {
                for k in 0..nh {
                    stiffness[i * ne + j] += curl[k * ne + i] * transfer[k * ne + j];
                }
            }
        }
        if transfer.iter().chain(&stiffness).any(|v| !v.is_finite()) {
            return Err(ElectricError::NonFinite);
        }
        Ok(Self {
            model,
            ne,
            nh,
            magnetic_mass,
            curl,
            transfer,
            stiffness,
            maximum_workspace_bytes,
        })
    }
    pub fn model(&self) -> &AffineCoefficients {
        self.model
    }
    pub fn electric_rank(&self) -> usize {
        self.ne
    }
    pub fn magnetic_rank(&self) -> usize {
        self.nh
    }
    pub fn magnetic_mass(&self) -> &[f64] {
        &self.magnetic_mass
    }
    pub fn curl(&self) -> &[f64] {
        &self.curl
    }
    pub fn transfer(&self) -> &[f64] {
        &self.transfer
    }
    pub fn stiffness(&self) -> &[f64] {
        &self.stiffness
    }
    /// Interpolate only the electric block and add exactly one port resistor.
    pub fn assemble_into(
        &self,
        width: f64,
        mass: &mut [f64],
        damping: &mut [f64],
    ) -> Result<(), ElectricError> {
        if mass.len() != self.ne * self.ne || damping.len() != mass.len() {
            return Err(ElectricError::Shape);
        }
        let (k, t) = self.model.interval(width)?;
        let a = self.model.endpoint_mass(k).expect("admitted endpoint");
        let b = self.model.endpoint_mass(k + 1).expect("admitted endpoint");
        let c = self
            .model
            .endpoint_intrinsic_loss(k)
            .expect("admitted endpoint");
        let d = self
            .model
            .endpoint_intrinsic_loss(k + 1)
            .expect("admitted endpoint");
        let n = self.model.rank();
        for i in 0..self.ne {
            for j in 0..self.ne {
                let full = i * n + j;
                let local = i * self.ne + j;
                mass[local] = (1. - t) * a[full] + t * b[full];
                damping[local] = (1. - t) * c[full]
                    + t * d[full]
                    + self.model.terminal()[i] * self.model.terminal()[j] / self.model.z0();
            }
        }
        if mass.iter().chain(damping.iter()).any(|v| !v.is_finite()) {
            return Err(ElectricError::NonFinite);
        }
        Ok(())
    }
    /// Original independent CPU quadratic equation: (s²Me+sD+K)e=s*b/z0;
    /// h=-(Mh^-1 C)e/s. Includes every electric and magnetic coordinate.
    pub fn quadratic_harmonic(
        &self,
        family: &str,
        width: f64,
        frequencies: &[f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<QuadraticStates, ElectricError> {
        self.model.check_query(family, width, frequencies)?;
        let n = self.model.rank();
        let nf = frequencies.len();
        let bytes = n
            .checked_mul(n)
            .and_then(|v| v.checked_mul(128))
            .and_then(|v| {
                n.checked_mul(nf)
                    .and_then(|v| v.checked_mul(16))
                    .and_then(|w| v.checked_add(w))
            })
            .ok_or(ElectricError::Budget)?;
        if bytes > self.maximum_workspace_bytes {
            return Err(ElectricError::Budget);
        }
        if cancelled() {
            return Err(ElectricError::Cancelled);
        }
        let mut mass = vec![0.; self.ne * self.ne];
        let mut damping = mass.clone();
        self.assemble_into(width, &mut mass, &mut damping)?;
        let mut states = vec![Complex64::default(); n * nf];
        for (k, &frequency) in frequencies.iter().enumerate() {
            if cancelled() {
                return Err(ElectricError::Cancelled);
            }
            let s = Complex64::new(0., core::f64::consts::TAU * frequency);
            let matrix = DMatrix::from_row_iterator(
                self.ne,
                self.ne,
                (0..self.ne * self.ne)
                    .map(|i| s * s * mass[i] + s * damping[i] + self.stiffness[i]),
            );
            let rhs = DVector::from_iterator(
                self.ne,
                self.model.terminal()[..self.ne]
                    .iter()
                    .map(|&b| s * b / self.model.z0()),
            );
            if matrix.iter().chain(rhs.iter()).any(|&z| !finite(z)) {
                return Err(ElectricError::NonFinite);
            }
            let electric = matrix.lu().solve(&rhs).ok_or(ElectricError::Singular)?;
            for i in 0..self.ne {
                states[i * nf + k] = electric[i];
            }
            for i in 0..self.nh {
                let mut value = Complex64::default();
                for j in 0..self.ne {
                    value += self.transfer[i * self.ne + j] * electric[j];
                }
                // s is purely imaginary, so division is exact component form
                // without squaring omega (which may overflow).
                states[(self.ne + i) * nf + k] = Complex64::new(-value.im / s.im, value.re / s.im);
            }
        }
        if cancelled() {
            return Err(ElectricError::Cancelled);
        }
        if states.iter().any(|&z| !finite(z)) {
            return Err(ElectricError::NonFinite);
        }
        Ok(QuadraticStates {
            states,
            frequency_count: nf,
            dense_electric_solves: nf,
        })
    }
}
