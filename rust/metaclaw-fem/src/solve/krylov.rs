//! Restarted right-preconditioned GMRES and flexible GMRES.

use super::{LinearOperator, Preconditioner};
use crate::sparse::ops::{axpy, dot, norm2};
use crate::{C64, FemError, Result, Scalar};

/// Stopping and restart controls for GMRES.
#[derive(Clone, Debug, PartialEq)]
pub struct KrylovOptions {
    /// Relative residual tolerance.
    pub rtol: f64,
    /// Absolute residual tolerance.
    pub atol: f64,
    /// Maximum Arnoldi steps between restarts.
    pub restart: usize,
    /// Total iteration limit.
    pub max_iterations: usize,
    /// Store individually preconditioned basis vectors for a changing preconditioner.
    pub flexible: bool,
}

impl Default for KrylovOptions {
    fn default() -> Self {
        Self {
            rtol: 1e-10,
            atol: 0.0,
            restart: 100,
            max_iterations: 1000,
            flexible: false,
        }
    }
}

/// Solution and convergence diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct KrylovResult {
    /// Last solution iterate.
    pub x: Vec<C64>,
    /// Total Arnoldi steps attempted.
    pub iterations: usize,
    /// Number of additional Arnoldi cycles started.
    pub restarts: usize,
    /// Whether the recomputed residual meets the tolerance.
    pub converged: bool,
    /// Estimated relative residual after each iteration.
    pub residual_history: Vec<f64>,
    /// Relative residual recomputed using the original operator.
    pub true_relative_residual: f64,
}

#[derive(Clone, Copy)]
struct Rotation {
    cosine: f64,
    sine: C64,
}

impl Rotation {
    // LAPACK convention: [c s; -conj(s) c] [f; g] = [r; 0].
    fn new(f: C64, g: f64) -> (Self, C64) {
        if g == 0.0 {
            return (
                Self {
                    cosine: 1.0,
                    sine: C64::zero(),
                },
                f,
            );
        }
        let abs_f = f.norm();
        let radius = abs_f.hypot(g);
        let phase = if abs_f == 0.0 { C64::one() } else { f / abs_f };
        (
            Self {
                cosine: abs_f / radius,
                sine: phase * (g / radius),
            },
            phase * radius,
        )
    }

    fn apply(self, f: C64, g: C64) -> (C64, C64) {
        (
            f * self.cosine + self.sine * g,
            g * self.cosine - self.sine.conj() * f,
        )
    }
}

fn finite_vector(values: &[C64], context: &str) -> Result<()> {
    if values.iter().any(|&value| !value.is_finite()) {
        return Err(FemError::Numerical(format!("nonfinite GMRES {context}")));
    }
    Ok(())
}

fn finite_number(value: f64, context: &str) -> Result<f64> {
    if !value.is_finite() {
        return Err(FemError::Numerical(format!("nonfinite GMRES {context}")));
    }
    Ok(value)
}

fn precondition(
    m: &mut Option<&mut dyn Preconditioner<C64>>,
    input: &[C64],
    output: &mut [C64],
) -> Result<()> {
    if let Some(preconditioner) = m.as_deref_mut() {
        preconditioner.apply(input, output)?;
        finite_vector(output, "preconditioner output")?;
    } else {
        output.copy_from_slice(input);
    }
    Ok(())
}

fn residual(a: &dyn LinearOperator<C64>, b: &[C64], x: &[C64], r: &mut [C64]) -> Result<f64> {
    a.apply(x, r)?;
    for (value, &rhs) in r.iter_mut().zip(b) {
        *value = rhs - *value;
    }
    finite_number(norm2(r), "true residual norm")
}

fn upper_solve(columns: &[Vec<C64>], rhs: &[C64]) -> Result<Vec<C64>> {
    let mut y = rhs[..columns.len()].to_vec();
    for (j, column) in columns.iter().enumerate().rev() {
        // Scale the divisor by its largest component before complex division.
        let diagonal = column[j];
        let scale = diagonal.re.abs().max(diagonal.im.abs());
        y[j] = (y[j] / scale) / (diagonal / scale);
        let coefficient = y[j];
        for (value, &entry) in y[..j].iter_mut().zip(column) {
            *value -= coefficient * entry;
        }
    }
    finite_vector(&y, "triangular solution")?;
    Ok(y)
}

/// Solve a square system using restarted right-preconditioned GMRES or FGMRES.
pub fn gmres(
    a: &dyn LinearOperator<C64>,
    b: &[C64],
    x0: Option<&[C64]>,
    mut m: Option<&mut dyn Preconditioner<C64>>,
    opts: &KrylovOptions,
) -> Result<KrylovResult> {
    let n = b.len();
    if a.nrows() != n
        || a.ncols() != n
        || x0.is_some_and(|x| x.len() != n)
        || m.as_ref()
            .is_some_and(|preconditioner| preconditioner.n() != n)
    {
        return Err(FemError::Invalid("GMRES dimension mismatch".into()));
    }
    finite_number(opts.rtol, "relative tolerance")?;
    finite_number(opts.atol, "absolute tolerance")?;
    if opts.restart == 0 || opts.rtol < 0.0 || opts.atol < 0.0 || opts.rtol.max(opts.atol) == 0.0 {
        return Err(FemError::Invalid(
            "GMRES needs a positive restart length and a positive tolerance".into(),
        ));
    }
    finite_vector(b, "right-hand side")?;
    if let Some(initial) = x0 {
        finite_vector(initial, "initial guess")?;
    }
    let mut result = KrylovResult {
        x: vec![C64::zero(); n],
        iterations: 0,
        restarts: 0,
        converged: false,
        residual_history: Vec::new(),
        true_relative_residual: 0.0,
    };
    if b.iter().all(|&value| value == C64::zero()) {
        result.converged = true;
        return Ok(result);
    }
    let rhs_norm = finite_number(norm2(b), "right-hand-side norm")?;
    if rhs_norm == 0.0 {
        return Err(FemError::Numerical(
            "GMRES right-hand-side norm underflow".into(),
        ));
    }
    let threshold = finite_number((opts.rtol * rhs_norm).max(opts.atol), "tolerance threshold")?;
    if let Some(initial) = x0 {
        result.x.copy_from_slice(initial);
    }
    let mut r = vec![C64::zero(); n];
    let mut beta = residual(a, b, &result.x, &mut r)?;
    let mut z = vec![C64::zero(); n];
    let mut w = vec![C64::zero(); n];
    while beta > threshold && result.iterations < opts.max_iterations {
        if result.iterations != 0 {
            result.restarts += 1;
        }
        let steps = opts.restart.min(opts.max_iterations - result.iterations);
        let mut basis: Vec<Vec<C64>> = vec![r.iter().map(|&value| value / beta).collect()];
        let mut preconditioned = Vec::new();
        let mut columns = Vec::new();
        let mut rotations: Vec<Rotation> = Vec::new();
        let mut rhs = vec![C64::from(beta)];
        let mut singular = false;
        for j in 0..steps {
            precondition(&mut m, &basis[j], &mut z)?;
            a.apply(&z, &mut w)?;
            let mut column = vec![C64::zero(); j + 1];
            for _ in 0..2 {
                for (h, v) in column.iter_mut().zip(&basis) {
                    let projection = dot(v, &w);
                    *h += projection;
                    axpy(-projection, v, &mut w);
                }
            }
            let tail = finite_number(norm2(&w), "Arnoldi norm")?;
            finite_vector(&column, "Arnoldi coefficients")?;
            for (i, rotation) in rotations.iter().enumerate() {
                (column[i], column[i + 1]) = rotation.apply(column[i], column[i + 1]);
            }
            let (rotation, diagonal) = Rotation::new(column[j], tail);
            finite_vector(&[diagonal], "Hessenberg diagonal")?;
            result.iterations += 1;
            if diagonal == C64::zero() {
                // This column cannot expand the available least-squares space.
                result.residual_history.push(finite_number(
                    rhs[j].norm() / rhs_norm,
                    "estimated relative residual",
                )?);
                singular = true;
                break;
            }
            column[j] = diagonal;
            let (leading, trailing) = rotation.apply(rhs[j], C64::zero());
            rhs[j] = leading;
            rhs.push(trailing);
            rotations.push(rotation);
            columns.push(column);
            if opts.flexible {
                preconditioned.push(z.clone());
            }
            let estimate = trailing.norm();
            result.residual_history.push(finite_number(
                estimate / rhs_norm,
                "estimated relative residual",
            )?);
            if estimate <= threshold || tail == 0.0 || j + 1 == steps {
                break;
            }
            basis.push(w.iter().map(|&value| value / tail).collect());
        }
        let y = upper_solve(&columns, &rhs)?;
        if !y.is_empty() {
            if opts.flexible {
                for (&coef, v) in y.iter().zip(&preconditioned) {
                    axpy(coef, v, &mut result.x);
                }
            } else {
                w.fill(C64::zero());
                for (&coef, v) in y.iter().zip(&basis) {
                    axpy(coef, v, &mut w);
                }
                precondition(&mut m, &w, &mut z)?;
                axpy(C64::one(), &z, &mut result.x);
            }
        }
        finite_vector(&result.x, "solution")?;
        beta = residual(a, b, &result.x, &mut r)?;
        if singular && y.is_empty() && !opts.flexible {
            break;
        }
    }
    result.converged = beta <= threshold;
    result.true_relative_residual = finite_number(beta / rhs_norm, "true relative residual")?;
    Ok(result)
}
