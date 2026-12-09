//! Real Schur eigenvectors for the real staggered recurrence. LAPACK's original
//! real eigensolver likewise retains real 1x1/2x2 Schur blocks. Complex-Schur
//! roundoff needlessly failed the long-window guard on the retained 256-state
//! family. All Schur off-diagonal terms are kept; no eigenvalue is perturbed.
use super::{Complex64, WindowError, check};
use nalgebra::{DMatrix, DVector, linalg::Schur};

pub(super) struct System {
    pub values: Vec<Complex64>,
    pub vectors: DMatrix<Complex64>,
}
/// Bounded eigenpair residual correction, retaining the full eigenbasis.
/// For E=A V-V Lambda and G=V^-1 E, first-order corrections are
/// dLambda_j=G_jj and dV_j=sum(k!=j) V_k G_kj/(lambda_j-lambda_k).
/// The original condition/defect/finite-window gates run after both steps.
pub(super) fn refine(
    a: &DMatrix<Complex64>,
    system: &mut System,
    cancel: &mut impl FnMut() -> bool,
) -> Result<(), WindowError> {
    let n = system.values.len();
    for _ in 0..2 {
        check(cancel)?;
        let residual = a * &system.vectors
            - DMatrix::from_fn(n, n, |i, j| system.vectors[(i, j)] * system.values[j]);
        let projected = system
            .vectors
            .clone()
            .lu()
            .solve(&residual)
            .ok_or(WindowError::Decomposition)?;
        let mut mixing = DMatrix::zeros(n, n);
        for j in 0..n {
            for k in 0..n {
                if j == k {
                    continue;
                }
                let gap = system.values[j] - system.values[k];
                if gap == Complex64::default() {
                    if projected[(k, j)] != Complex64::default() {
                        return Err(WindowError::Decomposition);
                    }
                } else {
                    mixing[(k, j)] = projected[(k, j)] / gap;
                }
            }
        }
        let delta = &system.vectors * mixing;
        system.vectors += delta;
        for j in 0..n {
            system.values[j] += projected[(j, j)];
            let norm = system.vectors.column(j).norm();
            if norm == 0. || !norm.is_finite() {
                return Err(WindowError::Decomposition);
            }
            system.vectors.column_mut(j).scale_mut(1. / norm);
        }
    }
    Ok(())
}
fn solve2(
    a: Complex64,
    b: Complex64,
    c: Complex64,
    d: Complex64,
    r0: Complex64,
    r1: Complex64,
) -> Result<[Complex64; 2], WindowError> {
    if r0 == Complex64::default() && r1 == Complex64::default() {
        return Ok([Complex64::default(); 2]);
    }
    let (pivot, upper, multiplier, rhs0, rhs1) = if a.norm() >= c.norm() {
        if a == Complex64::default() {
            return Err(WindowError::Decomposition);
        }
        (a, b, c / a, r0, r1)
    } else {
        (c, d, a / c, r1, r0)
    };
    let second = if a.norm() >= c.norm() {
        d - multiplier * b
    } else {
        b - multiplier * d
    };
    if second == Complex64::default() {
        return Err(WindowError::Decomposition);
    }
    let y = (rhs1 - multiplier * rhs0) / second;
    Ok([(rhs0 - upper * y) / pivot, y])
}
pub(super) fn decompose(
    a: DMatrix<f64>,
    iterations: usize,
    cancel: &mut impl FnMut() -> bool,
) -> Result<System, WindowError> {
    let n = a.nrows();
    let schur = Schur::try_new(a, f64::EPSILON, iterations).ok_or(WindowError::Nonconvergence)?;
    let values = schur
        .complex_eigenvalues()
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let (q, t) = schur.unpack();
    check(cancel)?;
    let q = q.map(|x| Complex64::new(x, 0.));
    let mut blocks = Vec::new();
    let mut index = 0;
    while index < n {
        let size = if index + 1 < n && t[(index + 1, index)] != 0. {
            2
        } else {
            1
        };
        blocks.push((index, size));
        index += size;
    }
    let mut vectors = DMatrix::zeros(n, n);
    for (block_index, &(start, size)) in blocks.iter().enumerate() {
        for (column, &lambda) in values.iter().enumerate().skip(start).take(size) {
            check(cancel)?;
            let mut y = DVector::zeros(n);
            if size == 1 {
                y[start] = Complex64::new(1., 0.);
            } else {
                let a = t[(start, start)];
                let b = t[(start, start + 1)];
                let c = t[(start + 1, start)];
                let d = t[(start + 1, start + 1)];
                if b.abs() >= c.abs() {
                    y[start] = Complex64::new(b, 0.);
                    y[start + 1] = lambda - a;
                } else {
                    y[start] = lambda - d;
                    y[start + 1] = Complex64::new(c, 0.);
                }
                let norm = y.norm();
                if norm == 0. || !norm.is_finite() {
                    return Err(WindowError::Decomposition);
                }
                y /= Complex64::new(norm, 0.);
            }
            for &(i, block_size) in blocks[..block_index].iter().rev() {
                let sum = |row| {
                    (i + block_size..start + size)
                        .fold(Complex64::default(), |s, k| s + t[(row, k)] * y[k])
                };
                if block_size == 1 {
                    let rhs = -sum(i);
                    let divisor = Complex64::new(t[(i, i)], 0.) - lambda;
                    if divisor == Complex64::default() {
                        if rhs != Complex64::default() {
                            return Err(WindowError::Decomposition);
                        }
                    } else {
                        y[i] = rhs / divisor;
                    }
                } else {
                    let x = solve2(
                        Complex64::new(t[(i, i)], 0.) - lambda,
                        Complex64::new(t[(i, i + 1)], 0.),
                        Complex64::new(t[(i + 1, i)], 0.),
                        Complex64::new(t[(i + 1, i + 1)], 0.) - lambda,
                        -sum(i),
                        -sum(i + 1),
                    )?;
                    y[i] = x[0];
                    y[i + 1] = x[1];
                }
                let largest = y.iter().map(|v| v.norm()).fold(0f64, f64::max);
                if !largest.is_finite() {
                    return Err(WindowError::Decomposition);
                }
                // Homogeneous eigenvectors permit scale changes; this does not
                // modify the operator, eigenvalue or backward-error admission.
                if largest > 1e100 {
                    y /= Complex64::new(largest, 0.);
                }
            }
            let mut v = &q * y;
            let norm = v.norm();
            if norm == 0. || !norm.is_finite() {
                return Err(WindowError::Decomposition);
            }
            v /= Complex64::new(norm, 0.);
            vectors.set_column(column, &v);
        }
    }
    Ok(System { values, vectors })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_and_conjugate_blocks_preserve_upper_coupling() {
        let a = DMatrix::from_row_slice(
            5,
            5,
            &[
                1., 2., 3., 4., 5., 0., 2., -3., 6., 7., 0., 3., 2., 8., 9., 0., 0., 0., 4., 2.,
                0., 0., 0., 0., 5.,
            ],
        );
        let eig = decompose(a.clone(), 10000, &mut || false).unwrap();
        let a = a.map(|v| Complex64::new(v, 0.));
        let error =
            &a * &eig.vectors - DMatrix::from_fn(5, 5, |i, j| eig.vectors[(i, j)] * eig.values[j]);
        assert!(error.norm() / (a.norm() * eig.vectors.norm()) < 1e-14);
        assert!(eig.vectors[(0, 4)].norm() > 0.1);
    }
    #[test]
    fn repeated_defective_and_semisimple_are_distinguished() {
        let a = DMatrix::from_row_slice(2, 2, &[1., 1., 0., 1.]);
        assert!(matches!(
            decompose(a, 10000, &mut || false),
            Err(WindowError::Decomposition)
        ));
        let result = decompose(DMatrix::identity(3, 3), 10000, &mut || false).unwrap();
        assert_eq!(result.vectors, DMatrix::identity(3, 3));
    }
    #[test]
    fn full_residual_correction_improves_perturbed_nonorthogonal_eigenpairs() {
        let vectors = DMatrix::from_row_slice(
            3,
            3,
            &[
                Complex64::new(1., 0.),
                Complex64::new(0.3, 0.1),
                Complex64::new(-0.2, 0.),
                Complex64::new(0., 0.),
                Complex64::new(1., 0.),
                Complex64::new(0.4, 0.1),
                Complex64::new(0., 0.),
                Complex64::new(0., 0.),
                Complex64::new(1., 0.),
            ],
        );
        let values = vec![
            Complex64::new(0.8, 0.2),
            Complex64::new(0.8, -0.2),
            Complex64::new(0.3, 0.),
        ];
        let a = &vectors
            * DMatrix::from_diagonal(&DVector::from_vec(values.clone()))
            * vectors.clone().try_inverse().unwrap();
        let mut system = System { vectors, values };
        system.values[1] += Complex64::new(1e-8, -1e-8);
        system.vectors[(1, 0)] += Complex64::new(2e-8, -3e-8);
        let defect = |s: &System| {
            (&a * &s.vectors - DMatrix::from_fn(3, 3, |i, j| s.vectors[(i, j)] * s.values[j]))
                .norm()
        };
        assert!(defect(&system) > 1e-9);
        refine(&a, &mut system, &mut || false).unwrap();
        assert!(defect(&system) < 1e-14);
    }
}
