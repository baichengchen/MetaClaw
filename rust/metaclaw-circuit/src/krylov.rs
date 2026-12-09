//! Restarted right-preconditioned GMRES with fresh unpreconditioned acceptance.
//! No matrix is required; orthogonalization retains only bounded Krylov vectors.
use crate::{Error, Result, finite, numerics::norm};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
    pub restart: usize,
    pub maximum_iterations: usize,
    pub maximum_workspace_bytes: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-7,
            absolute_tolerance: 1e-13,
            restart: 30,
            maximum_iterations: 240,
            maximum_workspace_bytes: 128 * 1024 * 1024,
        }
    }
}
impl Options {
    pub fn validate(&self) -> Result<()> {
        if !(1..=512).contains(&self.restart)
            || !(1..=8192).contains(&self.maximum_iterations)
            || !self.relative_tolerance.is_finite()
            || !(0. ..1.).contains(&self.relative_tolerance)
            || self.relative_tolerance == 0.
            || !self.absolute_tolerance.is_finite()
            || self.absolute_tolerance < 0.
        {
            return Err(Error::InvalidInput("GMRES controls".into()));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Solution {
    pub state: Vec<f64>,
    pub iterations: usize,
    pub restarts: usize,
    pub true_residual_norm: f64,
    pub relative_residual: f64,
    pub operator_applications: usize,
    pub preconditioner_applications: usize,
    pub workspace_bytes: usize,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.;
    let mut correction = 0.;
    for (&a, &b) in a.iter().zip(b) {
        let y = a * b - correction;
        let next = sum + y;
        correction = (next - sum) - y;
        sum = next;
    }
    sum
}
pub fn workspace_bytes(dimension: usize, restart: usize) -> Result<usize> {
    if dimension == 0 || dimension > 262_144 || !(1..=512).contains(&restart) {
        return Err(Error::Budget);
    }
    dimension
        .checked_mul(2 * restart + 8)
        .and_then(|v| {
            (restart + 1)
                .checked_mul(restart)
                .and_then(|h| v.checked_add(h))
        })
        .and_then(|v| v.checked_add(8 * restart + 4))
        .and_then(|v| v.checked_mul(8))
        .ok_or(Error::Budget)
}
pub fn solve(
    apply: impl Fn(&[f64]) -> Result<Vec<f64>>,
    precondition: impl Fn(&[f64]) -> Result<Vec<f64>>,
    rhs: &[f64],
    initial: Option<&[f64]>,
    options: &Options,
) -> Result<Solution> {
    finite(rhs)?;
    let n = rhs.len();
    options.validate()?;
    if n == 0 || n > 262_144 {
        return Err(Error::InvalidInput("GMRES dimension".into()));
    }
    let m = options.restart.min(n);
    let workspace = workspace_bytes(n, m)?;
    if workspace > options.maximum_workspace_bytes {
        return Err(Error::Budget);
    }
    let mut state = initial.map_or_else(|| vec![0.; n], |x| x.to_vec());
    if state.len() != n {
        return Err(Error::Dimension);
    }
    finite(&state)?;
    let bnorm = norm(rhs);
    let threshold = options
        .absolute_tolerance
        .max(options.relative_tolerance * bnorm);
    if !bnorm.is_finite() || !threshold.is_finite() {
        return Err(Error::NonFinite);
    }
    let mut operator_applications = 0;
    let mut preconditioner_applications = 0;
    let mut iterations = 0;
    let mut restarts = 0;
    let checked_apply = |v: &[f64]| -> Result<Vec<f64>> {
        let y = apply(v)?;
        if y.len() != n {
            return Err(Error::Dimension);
        }
        finite(&y)?;
        Ok(y)
    };
    loop {
        let ax = checked_apply(&state)?;
        operator_applications += 1;
        let residual: Vec<_> = rhs.iter().zip(ax).map(|(b, a)| b - a).collect();
        let beta = norm(&residual);
        if !beta.is_finite() {
            return Err(Error::NonFinite);
        }
        if beta <= threshold {
            return Ok(Solution {
                state,
                iterations,
                restarts,
                true_residual_norm: beta,
                relative_residual: if bnorm == 0. { beta } else { beta / bnorm },
                operator_applications,
                preconditioner_applications,
                workspace_bytes: workspace,
            });
        }
        if iterations >= options.maximum_iterations {
            return Err(Error::NonConverged {
                stage: "GMRES true residual/iteration limit".into(),
                residual: beta,
            });
        }
        let steps = m.min(options.maximum_iterations - iterations);
        let mut basis = vec![vec![0.; n]; steps + 1];
        let mut directions = Vec::with_capacity(steps);
        for (v, &r) in basis[0].iter_mut().zip(&residual) {
            *v = r / beta;
        }
        let mut h = vec![vec![0.; steps]; steps + 1];
        let mut cos = vec![0.; steps];
        let mut sin = cos.clone();
        let mut g = vec![0.; steps + 1];
        g[0] = beta;
        let mut used = 0;
        for j in 0..steps {
            let z = precondition(&basis[j])?;
            preconditioner_applications += 1;
            if z.len() != n {
                return Err(Error::Dimension);
            }
            finite(&z)?;
            let mut w = checked_apply(&z)?;
            operator_applications += 1;
            directions.push(z);
            // Two MGS passes protect the true-residual contract on nonnormal systems.
            for _ in 0..2 {
                for i in 0..=j {
                    let value = dot(&basis[i], &w);
                    h[i][j] += value;
                    for (w, &v) in w.iter_mut().zip(&basis[i]) {
                        *w -= value * v;
                    }
                }
            }
            h[j + 1][j] = norm(&w);
            let breakdown = h[j + 1][j] <= f64::MIN_POSITIVE;
            if !h[j + 1][j].is_finite() {
                return Err(Error::NonFinite);
            }
            if !breakdown {
                for (v, &w) in basis[j + 1].iter_mut().zip(&w) {
                    *v = w / h[j + 1][j];
                }
            }
            for i in 0..j {
                let a = h[i][j];
                let b = h[i + 1][j];
                h[i][j] = cos[i] * a + sin[i] * b;
                h[i + 1][j] = -sin[i] * a + cos[i] * b;
            }
            let denominator = h[j][j].hypot(h[j + 1][j]);
            if !denominator.is_finite() {
                return Err(Error::NonFinite);
            }
            if denominator <= f64::MIN_POSITIVE {
                return Err(Error::Singular);
            }
            cos[j] = h[j][j] / denominator;
            sin[j] = h[j + 1][j] / denominator;
            h[j][j] = denominator;
            h[j + 1][j] = 0.;
            let a = g[j];
            g[j] = cos[j] * a;
            g[j + 1] = -sin[j] * a;
            iterations += 1;
            used = j + 1;
            if g[j + 1].abs() <= threshold || breakdown {
                break;
            }
        }
        let mut y = vec![0.; used];
        for i in (0..used).rev() {
            let mut value = g[i];
            for j in i + 1..used {
                value -= h[i][j] * y[j];
            }
            if h[i][i].abs() <= f64::MIN_POSITIVE {
                return Err(Error::Singular);
            }
            y[i] = value / h[i][i];
        }
        for (direction, &scale) in directions.iter().zip(&y) {
            for (x, &v) in state.iter_mut().zip(direction) {
                *x += scale * v;
            }
        }
        finite(&state)?;
        restarts += 1;
        // The next loop re-applies A: an Arnoldi estimate alone never admits x.
    }
}
