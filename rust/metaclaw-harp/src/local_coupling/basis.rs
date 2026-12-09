//! Original complete-interface SVD trials. Passing this algebra gate does not
//! establish full-trajectory, physical accuracy or installed mode admission.
use super::{
    LocalOperator, RESISTANCE_OHM, ReducedMaps, cholesky, finite, multiply, solve, transpose,
};
use crate::Error;
use nalgebra::{
    DMatrix,
    linalg::{SVD, SymmetricEigen},
};

pub const INTERFACE_RELATIVE_LIMIT: f64 = 0.01;
const MAX_DECOMPOSITION_ITERATIONS: usize = 100_000;

#[derive(Clone, Debug)]
pub struct Trial {
    pub rank: usize,
    pub input_relative_error: f64,
    pub response_relative_error: f64,
    pub terminal_absolute_error: f64,
    pub minimum_schur_eigenvalue: f64,
    pub accepted: bool,
}
/// A basis and its complete interface proof are tied to this exact operator.
pub struct QualifiedBasis<'a> {
    operator: &'a LocalOperator,
    basis: Vec<f64>,
    rank: usize,
    singular_values: Vec<f64>,
    numerical_rank: usize,
    trials: Vec<Trial>,
}
impl<'a> QualifiedBasis<'a> {
    pub fn basis(&self) -> &[f64] {
        &self.basis
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn is_reduction(&self) -> bool {
        self.rank < self.operator.n
    }
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }
    pub fn numerical_rank(&self) -> usize {
        self.numerical_rank
    }
    pub fn trials(&self) -> &[Trial] {
        &self.trials
    }
    pub fn maps(&self) -> Result<ReducedMaps<'a>, Error> {
        self.operator.project(&self.basis, self.rank)
    }
}

fn worst_column(delta: &[f64], reference: &[f64], rows: usize, cols: usize) -> f64 {
    let mut worst: f64 = 0.;
    for j in 0..cols {
        let mut numerator: f64 = 0.;
        let mut denominator: f64 = 0.;
        for i in 0..rows {
            numerator = numerator.hypot(delta[i * cols + j]);
            denominator = denominator.hypot(reference[i * cols + j]);
        }
        worst = worst.max(numerator / denominator.max(1e-300));
    }
    worst
}
impl LocalOperator {
    fn complete_inputs(&self) -> Vec<f64> {
        let mut input = vec![0.; self.n * (self.nh + 1)];
        for i in 0..self.n {
            for q in 0..self.nh {
                input[i * (self.nh + 1) + q] = self.dt * self.curl[q * self.n + i];
            }
            input[i * (self.nh + 1) + self.nh] = self.dt * self.source_geometry[i] / RESISTANCE_OHM;
        }
        input
    }
    /// Validate a supplied basis against every magnetic interface direction and
    /// physical source. Orthogonality and passive Schur factorization are strict.
    pub fn qualify_basis(&self, basis: &[f64], rank: usize) -> Result<Trial, Error> {
        self.project(basis, rank)?;
        let (n, cols) = (self.n, self.nh + 1);
        let input = self.complete_inputs();
        let ut = transpose(basis, n, rank);
        let projected_rhs = multiply(&ut, &input, rank, n, cols);
        let projected = multiply(basis, &projected_rhs, n, rank, cols);
        let a = multiply(
            &multiply(&ut, &self.schur, rank, n, n),
            basis,
            rank,
            n,
            rank,
        );
        cholesky(&a, rank)?;
        let eigen = SymmetricEigen::try_new(
            DMatrix::from_row_slice(rank, rank, &a),
            f64::EPSILON,
            MAX_DECOMPOSITION_ITERATIONS,
        )
        .ok_or(Error::DecompositionDidNotConverge)?;
        let minimum = eigen
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if !minimum.is_finite() || minimum <= 0. {
            return Err(Error::InvalidCoefficient);
        }
        let full = multiply(&self.inverse, &input, n, n, cols);
        let response = multiply(
            basis,
            &solve(&a, &projected_rhs, rank, cols)?,
            n,
            rank,
            cols,
        );
        let input_delta: Vec<_> = projected.iter().zip(&input).map(|(a, b)| a - b).collect();
        let response_delta: Vec<_> = response.iter().zip(&full).map(|(a, b)| a - b).collect();
        finite(&input_delta)?;
        finite(&response_delta)?;
        let input_relative_error = worst_column(&input_delta, &input, n, cols);
        let response_relative_error = worst_column(&response_delta, &full, n, cols);
        let mut terminal_absolute_error: f64 = 0.;
        for j in 0..cols {
            let mut delta = 0.;
            for i in 0..n {
                delta += self.source_geometry[i] * response_delta[i * cols + j];
            }
            terminal_absolute_error = terminal_absolute_error.max(delta.abs());
        }
        finite(&[
            input_relative_error,
            response_relative_error,
            terminal_absolute_error,
        ])?;
        Ok(Trial {
            rank,
            input_relative_error,
            response_relative_error,
            terminal_absolute_error,
            minimum_schur_eigenvalue: minimum,
            accepted: input_relative_error.max(response_relative_error) <= INTERFACE_RELATIVE_LIMIT,
        })
    }
    /// Bounded FP64 SVD, descending singular values, and the original ascending
    /// powers-of-two/numerical-rank/full-rank trials. Full rank is an honest
    /// no-reduction result, not permission to call a reduced mode faster.
    pub fn select_basis(&self, include_numerical_rank: bool) -> Result<QualifiedBasis<'_>, Error> {
        self.select_basis_bounded(include_numerical_rank, MAX_DECOMPOSITION_ITERATIONS)
    }
    fn select_basis_bounded(
        &self,
        include_numerical_rank: bool,
        iterations: usize,
    ) -> Result<QualifiedBasis<'_>, Error> {
        if iterations == 0 {
            return Err(Error::InvalidCoefficient);
        }
        let input = self.complete_inputs();
        finite(&input)?;
        let cols = self.nh + 1;
        // The tall transpose uses the same singular system. On the retained
        // rank-deficient oracle the library's wide path differed in a singular
        // value by4.7e-11; the tall path passes the unchanged1e-12 oracle gate.
        // The right singular vectors of input^T are the required input U.
        let svd = SVD::try_new(
            DMatrix::from_row_slice(self.n, cols, &input).transpose(),
            false,
            true,
            f64::EPSILON,
            iterations,
        )
        .ok_or(Error::DecompositionDidNotConverge)?;
        let singular_values: Vec<_> = svd.singular_values.iter().copied().collect();
        finite(&singular_values)?;
        if singular_values.is_empty() || singular_values[0] <= 0. {
            return Err(Error::InvalidCoefficient);
        }
        let numerical_rank = singular_values
            .iter()
            .filter(|&&v| v > self.n.max(cols) as f64 * f64::EPSILON * singular_values[0])
            .count();
        let u = svd.v_t.ok_or(Error::InvalidCoefficient)?.transpose();
        let mut ranks = Vec::new();
        let mut rank = 1;
        while rank <= self.n {
            ranks.push(rank);
            rank *= 2;
        }
        ranks.push(self.n);
        if include_numerical_rank {
            ranks.push(numerical_rank);
        }
        ranks.sort_unstable();
        ranks.dedup();
        let mut trials = Vec::new();
        for rank in ranks {
            if rank == 0 || rank > u.ncols() {
                continue;
            }
            let basis: Vec<_> = (0..self.n)
                .flat_map(|i| {
                    (0..rank).map({
                        let u = &u;
                        move |j| u[(i, j)]
                    })
                })
                .collect();
            let trial = self.qualify_basis(&basis, rank)?;
            let accepted = trial.accepted;
            trials.push(trial);
            if accepted {
                return Ok(QualifiedBasis {
                    operator: self,
                    basis,
                    rank,
                    singular_values,
                    numerical_rank,
                    trials,
                });
            }
        }
        Err(Error::InvalidCoefficient)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_svd_cannot_select_unlimited_iterations_or_nonfinite_input() {
        let operator =
            LocalOperator::prepare(2, 2, 0.1, &[1., 0., 0., 1.], &[1., 0.], &[0., 0.]).unwrap();
        assert!(operator.select_basis_bounded(true, 0).is_err());
        assert!(operator.qualify_basis(&[f64::NAN; 2], 1).is_err());
        assert!(!operator.qualify_basis(&[1., 0.], 1).unwrap().accepted);
        assert_eq!(operator.select_basis(true).unwrap().rank(), 2);
    }
}
