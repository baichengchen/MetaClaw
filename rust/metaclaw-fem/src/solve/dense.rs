//! Dense complex LU (nalgebra) for small systems, references and tests.
use super::{LinearOperator, LinearSolver, SolverFactory};
use crate::sparse::Csr;
use crate::{C64, FemError, Result};
use nalgebra::{DMatrix, DVector};

/// Row-major dense operator.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseOperator {
    pub n: usize,
    pub data: Vec<C64>,
}

impl LinearOperator<C64> for DenseOperator {
    fn nrows(&self) -> usize {
        self.n
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn apply(&self, x: &[C64], y: &mut [C64]) -> Result<()> {
        if x.len() != self.n || y.len() != self.n || self.data.len() != self.n * self.n {
            return Err(FemError::Invalid(
                "dense operator dimension mismatch".into(),
            ));
        }
        for (i, yi) in y.iter_mut().enumerate() {
            let row = &self.data[i * self.n..(i + 1) * self.n];
            *yi = row
                .iter()
                .zip(x)
                .fold(C64::new(0.0, 0.0), |acc, (a, b)| acc + a * b);
        }
        Ok(())
    }
}

/// Partial-pivot LU of a dense matrix.
pub struct DenseLu {
    n: usize,
    lu: nalgebra::linalg::LU<C64, nalgebra::Dyn, nalgebra::Dyn>,
}

impl DenseLu {
    /// Factor a row-major n x n matrix; refuses nonfinite or singular input.
    pub fn new(n: usize, row_major: &[C64]) -> Result<Self> {
        if row_major.len() != n * n {
            return Err(FemError::Invalid("dense matrix length is not n*n".into()));
        }
        if row_major
            .iter()
            .any(|v| !(v.re.is_finite() && v.im.is_finite()))
        {
            return Err(FemError::Numerical("nonfinite dense matrix".into()));
        }
        let m = DMatrix::from_row_slice(n, n, row_major);
        let lu = m.lu();
        if !lu.is_invertible() {
            return Err(FemError::Numerical("singular dense matrix".into()));
        }
        Ok(Self { n, lu })
    }
}

impl LinearSolver<C64> for DenseLu {
    fn n(&self) -> usize {
        self.n
    }
    fn solve(&self, b: &[C64], x: &mut [C64]) -> Result<()> {
        if b.len() != self.n || x.len() != self.n {
            return Err(FemError::Invalid("dense solve dimension mismatch".into()));
        }
        let rhs = DVector::from_column_slice(b);
        let sol = self
            .lu
            .solve(&rhs)
            .ok_or_else(|| FemError::Numerical("dense LU solve failed".into()))?;
        x.copy_from_slice(sol.as_slice());
        Ok(())
    }
    fn factor_bytes(&self) -> usize {
        self.n * self.n * std::mem::size_of::<C64>() + self.n * std::mem::size_of::<usize>()
    }
    fn name(&self) -> &str {
        "dense_lu"
    }
}

/// Factory that densifies a CSR matrix; refuses n above `max_n`.
#[derive(Clone, Copy, Debug)]
pub struct DenseFactory {
    pub max_n: usize,
}

impl SolverFactory<C64> for DenseFactory {
    fn factor(&self, a: &Csr<C64>) -> Result<Box<dyn LinearSolver<C64>>> {
        if a.nrows != a.ncols {
            return Err(FemError::Invalid(
                "dense factory needs a square matrix".into(),
            ));
        }
        if a.nrows > self.max_n {
            return Err(FemError::Refused(format!(
                "dense factor of n = {} above {}",
                a.nrows, self.max_n
            )));
        }
        let n = a.nrows;
        let mut dense = vec![C64::new(0.0, 0.0); n * n];
        for i in 0..n {
            for p in a.indptr[i]..a.indptr[i + 1] {
                dense[i * n + a.indices[p] as usize] += a.data[p];
            }
        }
        Ok(Box::new(DenseLu::new(n, &dense)?))
    }
    fn name(&self) -> &str {
        "dense_lu"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_factory_solves_small_system() {
        let a = Csr {
            nrows: 2,
            ncols: 2,
            indptr: vec![0, 2, 3],
            indices: vec![0, 1, 1],
            data: vec![C64::new(2.0, 1.0), C64::new(1.0, 0.0), C64::new(0.0, 3.0)],
        };
        let f = DenseFactory { max_n: 10 }.factor(&a).unwrap();
        let b = [C64::new(1.0, 0.0), C64::new(0.0, 1.0)];
        let mut x = [C64::new(0.0, 0.0); 2];
        f.solve(&b, &mut x).unwrap();
        let r0 = a.data[0] * x[0] + a.data[1] * x[1] - b[0];
        let r1 = a.data[2] * x[1] - b[1];
        assert!(r0.norm() < 1e-14 && r1.norm() < 1e-14);
    }
}
