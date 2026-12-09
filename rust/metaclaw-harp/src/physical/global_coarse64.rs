//! Fixed rank-eight gradient or rank32 gradient/vector coarse control. Not multigrid.
//! B=W A, K=G^T B G, correction G K^-1 G^T. No conjugate transpose.
use super::global_harmonic64::{ComplexField64, GlobalHarmonic64};
use crate::{
    Error,
    copper_edit::C64,
    tiled_grid::{Field, TilePlan64},
};
use nalgebra::DMatrix;
pub struct NodalCoarse64 {
    basis: Vec<Vec<f64>>,
    inverse: DMatrix<C64>,
    pub condition_estimate: f64,
    pub inverse_residual: f64,
    pub maximum_relative_curl: f64,
    pub maximum_vector_curl: f64,
    pub preconditioner_symmetry_error: f64,
}
impl NodalCoarse64 {
    pub fn allocated_bytes(&self) -> u64 {
        self.basis
            .iter()
            .map(|v| v.capacity() as u64 * 8)
            .sum::<u64>()
            + self.basis.capacity() as u64 * std::mem::size_of::<Vec<f64>>() as u64
            + self.inverse.len() as u64 * 16
            + std::mem::size_of::<Self>() as u64
    }
    pub fn rank(&self) -> usize {
        self.basis.len()
    }
    pub fn new(op: &GlobalHarmonic64<'_>, tiles: &TilePlan64, budget: u64) -> Result<Self, Error> {
        Self::new_with_vectors(op, tiles, budget, false)
    }
    pub fn new_with_vectors(
        op: &GlobalHarmonic64<'_>,
        tiles: &TilePlan64,
        budget: u64,
        vector_modes: bool,
    ) -> Result<Self, Error> {
        let grid = tiles.grid();
        let ne = grid.count(Field::Electric);
        let rank = if vector_modes { 32usize } else { 8usize };
        let estimate = ne
            .checked_mul(8 * rank as u64 + 64)
            .and_then(|v| v.checked_add(2 << 20))
            .ok_or(Error::Overflow)?;
        if ne > 20000 || estimate > budget {
            return Err(Error::Shape);
        }
        let mut basis = Vec::with_capacity(rank);
        let mut input = ComplexField64::zeroed(ne, 257, budget)?;
        let mut output = ComplexField64::zeroed(ne, 257, budget)?;
        let mut maximum_relative_curl: f64 = 0.;
        let mut maximum_vector_curl: f64 = 0.;
        for k in 0..rank {
            let mut column = Vec::with_capacity(ne as usize);
            let mut norm: f64 = 0.;
            for i in 0..ne {
                let (c, q) = grid.decode(Field::Electric, i).ok_or(Error::InvalidIndex)?;
                let v = if k < 8 {
                    op.interior_gradient(c, q, [k / 4, (k / 2) % 2, k % 2])?
                } else {
                    let hat = (k - 8) % 8;
                    op.interior_vector_hat(c, q, [hat / 4, (hat / 2) % 2, hat % 2], (k - 8) / 8)?
                };
                norm = norm.hypot(v);
                column.push(v);
            }
            if !norm.is_finite() || norm == 0. {
                return Err(Error::InvalidCoefficient);
            }
            for (i, v) in column.iter_mut().enumerate() {
                *v /= norm;
                input.set(i as u64, C64::new(*v, 0.))?;
            }
            let mut curl: f64 = 0.;
            for i in 0..grid.count(Field::Magnetic) {
                let h = op.magnetic_phasor(&input, i, C64::new(0., 0.))?;
                curl = curl.hypot(h.re).hypot(h.im);
            }
            // H= -Ch G/(i wd), so this is the relative discrete curl normalized by wd.
            if k < 8 {
                maximum_relative_curl = maximum_relative_curl.max(curl);
            } else {
                maximum_vector_curl = maximum_vector_curl.max(curl);
            }
            if !curl.is_finite() || (k < 8 && curl > 1e-10) {
                return Err(Error::InvalidCoefficient);
            }
            basis.push(column);
        }
        let mut coarse = DMatrix::zeros(rank, rank);
        for j in 0..rank {
            for i in 0..ne {
                input.set(i, C64::new(basis[j][i as usize], 0.))?;
            }
            op.apply(tiles, &input, &mut output, budget, ne)?;
            for i in 0..ne {
                let (c, q) = grid.decode(Field::Electric, i).ok_or(Error::InvalidIndex)?;
                let v = op.row_scale(c, q)? * output.get(i)?;
                for k in 0..rank {
                    coarse[(k, j)] += basis[k][i as usize] * v;
                }
            }
        }
        let norm1 = |m: &DMatrix<C64>| {
            (0..m.ncols())
                .map(|j| (0..m.nrows()).map(|i| m[(i, j)].norm()).sum::<f64>())
                .fold(0., f64::max)
        };
        let scale = norm1(&coarse);
        let asym = norm1(&(&coarse - coarse.transpose()));
        if !scale.is_finite() || scale == 0. || asym > 2e-12 * scale {
            return Err(Error::InvalidCoefficient);
        }
        // Symmetrize only roundoff in the preconditioner, never the physical operator.
        coarse = (&coarse + coarse.transpose()) * C64::new(0.5, 0.);
        let inverse = coarse
            .clone()
            .try_inverse()
            .ok_or(Error::InvalidCoefficient)?;
        let condition_estimate = scale * norm1(&inverse);
        let inverse_residual = norm1(&(&coarse * &inverse - DMatrix::identity(rank, rank)));
        if !condition_estimate.is_finite()
            || condition_estimate > 1e10
            || !inverse_residual.is_finite()
            || inverse_residual > 1e-10
        {
            return Err(Error::InvalidCoefficient);
        }
        let mut result = Self {
            basis,
            inverse,
            condition_estimate,
            inverse_residual,
            maximum_relative_curl,
            maximum_vector_curl,
            preconditioner_symmetry_error: 0.,
        };
        if result.allocated_bytes() > budget {
            return Err(Error::Shape);
        }
        // Check complete fixed Jacobi-plus-coarse applied preconditioner, not K alone.
        for i in 0..ne {
            input.set(
                i,
                C64::new((i as f64 * 0.31).sin(), (i as f64 * 0.17).cos()),
            )?;
            output.set(
                i,
                C64::new((i as f64 * 0.23).cos(), (i as f64 * 0.13).sin()),
            )?;
        }
        let u = result.weights(&input)?;
        let v = result.weights(&output)?;
        let mut lhs = C64::new(0., 0.);
        let mut rhs = C64::new(0., 0.);
        let mut norm = 0.;
        for i in 0..ne {
            let (c, q) = grid.decode(Field::Electric, i).ok_or(Error::InvalidIndex)?;
            let d = op.row_scale(c, q)? * op.diagonal(c, q)?;
            if !d.norm().is_finite() || d.norm() < 1e-30 {
                return Err(Error::InvalidCoefficient);
            }
            let pu = input.get(i)? / d + result.value(i, &u)?;
            let pv = output.get(i)? / d + result.value(i, &v)?;
            lhs += input.get(i)? * pv;
            rhs += output.get(i)? * pu;
            norm += input.get(i)?.norm() * pv.norm() + output.get(i)?.norm() * pu.norm();
        }
        result.preconditioner_symmetry_error = (lhs - rhs).norm() / norm;
        if !result.preconditioner_symmetry_error.is_finite()
            || result.preconditioner_symmetry_error > 2e-12
        {
            return Err(Error::InvalidCoefficient);
        }
        Ok(result)
    }
    pub fn weights(&self, r: &ComplexField64) -> Result<Vec<C64>, Error> {
        if r.len() != self.basis[0].len() as u64 {
            return Err(Error::Shape);
        }
        let mut projected = vec![C64::new(0., 0.); self.basis.len()];
        for i in 0..r.len() {
            let v = r.get(i)?;
            for (k, p) in projected.iter_mut().enumerate() {
                *p += self.basis[k][i as usize] * v;
            }
        }
        let result = (0..self.basis.len())
            .map(|k| {
                (0..self.basis.len())
                    .map(|j| self.inverse[(k, j)] * projected[j])
                    .sum::<C64>()
            })
            .collect::<Vec<_>>();
        if result
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(result)
    }
    pub fn value(&self, i: u64, weights: &[C64]) -> Result<C64, Error> {
        if i >= self.basis[0].len() as u64 || weights.len() != self.basis.len() {
            return Err(Error::Shape);
        }
        Ok(weights
            .iter()
            .enumerate()
            .map(|(k, w)| self.basis[k][i as usize] * w)
            .sum())
    }
}
