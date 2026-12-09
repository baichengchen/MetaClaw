//! Original block E/H congruence projection, entirely offline. Bases are
//! borrowed; the resulting online coefficient owner contains no full-grid
//! fields, sparse curl or reconstruction bases. No response is reused here.
use super::{
    native::Descriptor,
    preparation::{AffineCoefficients, CoefficientsInput, Limits, PreparationError},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionError {
    Shape,
    NonFinite,
    Basis,
    Budget,
    Cancelled,
    Coefficients(PreparationError),
}

pub struct Projection<'a, 'm> {
    descriptor: &'a Descriptor<'m>,
    electric: &'a [f64],
    magnetic: &'a [f64],
    re: usize,
    rh: usize,
    gram_e: Vec<f64>,
    gram_h: Vec<f64>,
    skew: Vec<f64>,
    terminal: Vec<f64>,
}
fn gram(
    basis: &[f64],
    rank: usize,
    cancel: &mut impl FnMut() -> bool,
) -> Result<Vec<f64>, ProjectionError> {
    let mut result = vec![0.; rank * rank];
    for (index, row) in basis.chunks_exact(rank).enumerate() {
        if index % 128 == 0 && cancel() {
            return Err(ProjectionError::Cancelled);
        }
        for i in 0..rank {
            for j in 0..rank {
                result[i * rank + j] += row[i] * row[j];
            }
        }
    }
    Ok(result)
}
fn admitted_basis(g: &[f64], n: usize) -> bool {
    let defect = g
        .iter()
        .enumerate()
        .fold(0f64, |a, (i, x)| a.hypot(*x - f64::from(i / n == i % n)));
    defect <= 1e-8
}
impl<'a, 'm> Projection<'a, 'm> {
    pub(super) fn descriptor(&self) -> &Descriptor<'m> {
        self.descriptor
    }
    pub(super) fn electric_basis(&self) -> (&[f64], usize) {
        (self.electric, self.re)
    }
    pub(super) fn magnetic_basis(&self) -> (&[f64], usize) {
        (self.magnetic, self.rh)
    }
    /// Row-major bases, trained independently at their native staggered clocks.
    /// Full off-diagonal congruence terms are retained, including intrinsic loss.
    pub fn prepare(
        descriptor: &'a Descriptor<'m>,
        electric: &'a [f64],
        re: usize,
        magnetic: &'a [f64],
        rh: usize,
        maximum_workspace_bytes: usize,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Self, ProjectionError> {
        let ne = descriptor.electric_indices().len();
        let nh = descriptor.magnetic_indices().len();
        let rank = re.checked_add(rh).ok_or(ProjectionError::Budget)?;
        if re == 0
            || rh == 0
            || re > ne
            || rh > nh
            || rank > 4096
            || ne.checked_mul(re) != Some(electric.len())
            || nh.checked_mul(rh) != Some(magnetic.len())
        {
            return Err(ProjectionError::Shape);
        }
        let bytes = rank
            .checked_mul(rank)
            .and_then(|n| n.checked_mul(32))
            .ok_or(ProjectionError::Budget)?;
        if bytes > maximum_workspace_bytes {
            return Err(ProjectionError::Budget);
        }
        if electric.iter().chain(magnetic).any(|x| !x.is_finite()) {
            return Err(ProjectionError::NonFinite);
        }
        if cancel() {
            return Err(ProjectionError::Cancelled);
        }
        let gram_e = gram(electric, re, &mut cancel)?;
        let gram_h = gram(magnetic, rh, &mut cancel)?;
        if !admitted_basis(&gram_e, re) || !admitted_basis(&gram_h, rh) {
            return Err(ProjectionError::Basis);
        }
        let mut coupling = vec![0.; rh * re];
        let mut row = vec![0.; re];
        for h in 0..nh {
            if h % 1024 == 0 && cancel() {
                return Err(ProjectionError::Cancelled);
            }
            row.fill(0.);
            for p in descriptor.curl_offsets()[h]..descriptor.curl_offsets()[h + 1] {
                let e = descriptor.curl_columns()[p];
                let c = descriptor.curl_values()[p];
                for j in 0..re {
                    row[j] += c * electric[e * re + j];
                }
            }
            for i in 0..rh {
                for j in 0..re {
                    coupling[i * re + j] += magnetic[h * rh + i] * row[j];
                }
            }
        }
        let mut skew = vec![0.; rank * rank];
        for h in 0..rh {
            for e in 0..re {
                skew[e * rank + re + h] = coupling[h * re + e];
                skew[(re + h) * rank + e] = -coupling[h * re + e];
            }
        }
        let mut terminal = vec![0.; rank];
        for (basis, r, offset, start) in [(electric, re, 0, 0), (magnetic, rh, re, ne)] {
            for (i, row) in basis.chunks_exact(r).enumerate() {
                for j in 0..r {
                    terminal[offset + j] += row[j] * descriptor.terminal()[start + i];
                }
            }
        }
        if skew.iter().chain(&terminal).any(|x| !x.is_finite()) {
            return Err(ProjectionError::NonFinite);
        }
        if cancel() {
            return Err(ProjectionError::Cancelled);
        }
        Ok(Self {
            descriptor,
            electric,
            magnetic,
            re,
            rh,
            gram_e,
            gram_h,
            skew,
            terminal,
        })
    }
    pub fn rank(&self) -> usize {
        self.re + self.rh
    }
    pub fn skew(&self) -> &[f64] {
        &self.skew
    }
    pub fn terminal(&self) -> &[f64] {
        &self.terminal
    }
    /// Project one exact native diagonal endpoint. Caller supplies reusable
    /// output buffers; this operation does not allocate or stamp a port loss.
    pub fn endpoint_into(
        &self,
        mass: &[f64],
        loss: &[f64],
        projected_mass: &mut [f64],
        projected_loss: &mut [f64],
        mut cancel: impl FnMut() -> bool,
    ) -> Result<(), ProjectionError> {
        let n = self.rank();
        if mass.len() != self.descriptor.dimension()
            || loss.len() != mass.len()
            || projected_mass.len() != n * n
            || projected_loss.len() != n * n
        {
            return Err(ProjectionError::Shape);
        }
        if mass.iter().any(|x| !x.is_finite() || *x <= 0.)
            || loss.iter().any(|x| !x.is_finite() || *x < 0.)
        {
            return Err(ProjectionError::NonFinite);
        }
        projected_mass.fill(0.);
        projected_loss.fill(0.);
        for (basis, rank, offset, start, gram) in [
            (self.electric, self.re, 0, 0, &self.gram_e),
            (
                self.magnetic,
                self.rh,
                self.re,
                self.descriptor.electric_indices().len(),
                &self.gram_h,
            ),
        ] {
            for i in 0..rank {
                for j in 0..rank {
                    projected_mass[(offset + i) * n + offset + j] = gram[i * rank + j];
                }
            }
            for (row_index, row) in basis.chunks_exact(rank).enumerate() {
                if row_index % 1024 == 0 && cancel() {
                    return Err(ProjectionError::Cancelled);
                }
                let dm = mass[start + row_index] - 1.;
                let r = loss[start + row_index];
                for i in 0..rank {
                    for j in 0..rank {
                        let index = (offset + i) * n + offset + j;
                        // Keep original V.T@(weight*V) association.
                        if dm != 0. {
                            projected_mass[index] += row[i] * (dm * row[j]);
                        }
                        if r != 0. {
                            projected_loss[index] += row[i] * (r * row[j]);
                        }
                    }
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                let m = (projected_mass[i * n + j] + projected_mass[j * n + i]) * 0.5;
                let r = (projected_loss[i * n + j] + projected_loss[j * n + i]) * 0.5;
                projected_mass[i * n + j] = m;
                projected_mass[j * n + i] = m;
                projected_loss[i * n + j] = r;
                projected_loss[j * n + i] = r;
            }
        }
        if projected_mass
            .iter()
            .chain(projected_loss.iter())
            .any(|x| !x.is_finite())
        {
            return Err(ProjectionError::NonFinite);
        }
        if cancel() {
            return Err(ProjectionError::Cancelled);
        }
        Ok(())
    }
    /// Admission is explicit: exact piecewise-affine physical law and knots
    /// must be established by the offline caller. Endpoint tests do not prove
    /// that law. The supplied endpoint matrices exclude source termination.
    pub fn admit_exact_piecewise_affine(
        &self,
        knots: &[f64],
        masses: &[f64],
        losses: &[f64],
        family_id: &str,
        band: [f64; 2],
        limits: Limits,
    ) -> Result<AffineCoefficients, ProjectionError> {
        AffineCoefficients::prepare_exact_piecewise_affine(
            CoefficientsInput {
                knots,
                masses,
                intrinsic_losses: losses,
                skew: &self.skew,
                terminal: &self.terminal,
                z0: 50.,
                family_id,
                frequency_band_hz: band,
                full_dimension: self.descriptor.dimension(),
                accuracy_scope: "native HARP projection; physical convergence unqualified",
            },
            limits,
        )
        .map_err(ProjectionError::Coefficients)
    }
}
