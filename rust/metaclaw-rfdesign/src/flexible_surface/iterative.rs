//! Restarted complex GMRES with the original SciPy `callback_type="legacy"`
//! contract: the budget counts inner iterations, M is a left inverse, and
//! convergence always uses the unpreconditioned residual. This is not an
//! independent full-operator check for a compressed action; the caller must
//! additionally evaluate that original action with `relative_residual`.
use super::{C, Error, Result};
use serde::Serialize;

pub type Action<'a> = dyn FnMut(&[C]) -> Result<Vec<C>> + 'a;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub restart: usize,
    pub max_iterations: usize,
    pub relative_tolerance: f64,
    /// Owned Krylov arrays only. Operator/preconditioner allocations are separate.
    pub max_bytes: usize,
}

#[derive(Debug, Serialize)]
pub struct IterativeResult {
    pub solution: Vec<C>,
    pub iterations: usize,
    pub preconditioned_relative_history: Vec<f64>,
    pub true_relative_residual: f64,
    /// Exactly the SciPy legacy exit convention: 0 or configured max_iterations.
    pub exit_code: usize,
    pub planned_workspace_bytes: usize,
}

fn cancelled(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err(Error {
            code: "cancelled",
            message: "Surface GMRES cancelled".into(),
        })
    } else {
        Ok(())
    }
}

fn norm(x: &[C]) -> f64 {
    x.iter().fold(0_f64, |v, z| v.hypot(z.abs()))
}

fn checked_apply(action: &mut Action<'_>, x: &[C], cancel: &dyn Fn() -> bool) -> Result<Vec<C>> {
    cancelled(cancel)?;
    let value = action(x)?;
    cancelled(cancel)?;
    if value.len() != x.len() || value.iter().any(|z| !z.finite()) {
        return Err(Error::numerical(
            "GMRES action returned wrong shape or nonfinite values",
        ));
    }
    Ok(value)
}

fn precondition(
    action: &mut Option<&mut Action<'_>>,
    x: &[C],
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<C>> {
    match action {
        Some(action) => checked_apply(*action, x, cancel),
        None => {
            cancelled(cancel)?;
            Ok(x.to_vec())
        }
    }
}

/// Robust complex plane rotation with real cosine, matching ZLARTG's phase.
fn rotation(f: C, g: C) -> (f64, C, C) {
    let fa = f.abs();
    let ga = g.abs();
    if ga == 0. {
        return (1., C::ZERO, f);
    }
    if fa == 0. {
        return (0., g.conj() / ga, C(ga, 0.));
    }
    let magnitude = fa.hypot(ga);
    let alpha = f / fa;
    (
        fa / magnitude,
        alpha * (g.conj() / magnitude),
        alpha * magnitude,
    )
}

pub fn workspace_bytes(n: usize, config: Config) -> Result<usize> {
    let k = config.restart.min(n);
    // V, Hessenberg, Givens, x/r/work/action temporaries, projected RHS/solve,
    // and full callback history. This includes simultaneous A(v) and M(A(v)).
    n.checked_mul(
        k.checked_add(8)
            .ok_or_else(|| Error::domain("GMRES size overflow"))?,
    )
    .and_then(|v| {
        k.checked_mul(k.checked_add(1)?)
            .and_then(|h| v.checked_add(h))
    })
    .and_then(|v| k.checked_mul(4).and_then(|g| v.checked_add(g)))
    .and_then(|v| v.checked_add(2))
    .and_then(|v| v.checked_mul(16))
    .and_then(|v| {
        config
            .max_iterations
            .checked_mul(8)
            .and_then(|h| v.checked_add(h))
    })
    .ok_or_else(|| Error::domain("GMRES memory dimensions overflow"))
}

fn zeros(n: usize) -> Result<Vec<C>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| Error::domain(format!("GMRES allocation: {e}")))?;
    v.resize(n, C::ZERO);
    Ok(v)
}

pub fn relative_residual(
    rhs: &[C],
    solution: &[C],
    action: &mut Action<'_>,
    cancel: &dyn Fn() -> bool,
) -> Result<f64> {
    if rhs.is_empty()
        || rhs.len() != solution.len()
        || rhs.iter().chain(solution).any(|z| !z.finite())
    {
        return Err(Error::domain("Invalid GMRES full-residual vectors"));
    }
    let values = checked_apply(action, solution, cancel)?;
    let error = rhs
        .iter()
        .zip(values)
        .fold(0_f64, |s, (b, ax)| s.hypot((*b - ax).abs()));
    let scale = norm(rhs);
    let result = if scale == 0. { error } else { error / scale };
    if !result.is_finite() {
        return Err(Error::numerical("Nonfinite GMRES full residual"));
    }
    Ok(result)
}

pub fn solve(
    rhs: &[C],
    config: Config,
    action: &mut Action<'_>,
    mut preconditioner: Option<&mut Action<'_>>,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(usize, f64) -> Result<()>,
) -> Result<IterativeResult> {
    if rhs.is_empty()
        || rhs.iter().any(|z| !z.finite())
        || config.restart == 0
        || config.max_iterations == 0
        || !config.relative_tolerance.is_finite()
        || config.relative_tolerance <= 0.
        || config.relative_tolerance >= 1.
    {
        return Err(Error::domain(
            "Invalid GMRES dimensions, values or tolerance",
        ));
    }
    cancelled(cancel)?;
    let n = rhs.len();
    let restart = config.restart.min(n);
    let planned = workspace_bytes(n, config)?;
    if planned > config.max_bytes {
        return Err(Error::domain(
            "GMRES workspace exceeds declared budget before action",
        ));
    }
    let bnorm = norm(rhs);
    if !bnorm.is_finite() {
        return Err(Error::domain("Nonfinite GMRES RHS norm"));
    }
    let mut x = zeros(n)?;
    if bnorm == 0. {
        return Ok(IterativeResult {
            solution: x,
            iterations: 0,
            preconditioned_relative_history: vec![],
            true_relative_residual: 0.,
            exit_code: 0,
            planned_workspace_bytes: planned,
        });
    }
    let atol = bnorm * config.relative_tolerance;
    let mbnorm = norm(&precondition(&mut preconditioner, rhs, cancel)?);
    if mbnorm == 0. || !mbnorm.is_finite() {
        return Err(Error::numerical(
            "Left preconditioner annihilates a nonzero RHS",
        ));
    }
    let mut ptol_factor = 1_f64;
    let mut ptol = mbnorm * config.relative_tolerance;
    let mut v = zeros((restart + 1) * n)?;
    let mut h = zeros(restart * (restart + 1))?;
    let mut givens = vec![(0_f64, C::ZERO); restart];
    let mut history = Vec::new();
    history
        .try_reserve_exact(config.max_iterations)
        .map_err(|e| Error::domain(format!("GMRES history allocation: {e}")))?;
    let mut residual = rhs.to_vec();
    let mut rnorm = bnorm;
    while history.len() < config.max_iterations {
        cancelled(cancel)?;
        let initial = precondition(&mut preconditioner, &residual, cancel)?;
        let beta = norm(&initial);
        if beta == 0. || !beta.is_finite() {
            return Err(Error::numerical("Unresolved left-preconditioned residual"));
        }
        for (dst, value) in v[..n].iter_mut().zip(initial) {
            *dst = value / beta;
        }
        let mut s = zeros(restart + 1)?;
        s[0] = C(beta, 0.);
        let mut last = 0;
        let mut breakdown = false;
        let mut presid = 0_f64;
        for col in 0..restart {
            let av = checked_apply(action, &v[col * n..(col + 1) * n], cancel)?;
            let mut w = precondition(&mut preconditioner, &av, cancel)?;
            let h0 = norm(&w);
            for k in 0..=col {
                let basis = &v[k * n..(k + 1) * n];
                let coefficient = basis
                    .iter()
                    .zip(&w)
                    .fold(C::ZERO, |a, (b, w)| a + b.conj() * *w);
                h[col * (restart + 1) + k] = coefficient;
                for (w, b) in w.iter_mut().zip(basis) {
                    *w = *w - coefficient * *b;
                }
            }
            let h1 = norm(&w);
            h[col * (restart + 1) + col + 1] = C(h1, 0.);
            if h1 <= f64::EPSILON * h0 {
                h[col * (restart + 1) + col + 1] = C::ZERO;
                breakdown = true;
            }
            for (dst, value) in v[(col + 1) * n..(col + 2) * n].iter_mut().zip(w) {
                *dst = if breakdown { value } else { value / h1 };
            }
            for (k, (c, sine)) in givens.iter().copied().enumerate().take(col) {
                let index = col * (restart + 1) + k;
                let f = h[index];
                let g = h[index + 1];
                h[index] = f * c + sine * g;
                h[index + 1] = -sine.conj() * f + g * c;
            }
            let index = col * (restart + 1) + col;
            let (c, sine, magnitude) = rotation(h[index], h[index + 1]);
            givens[col] = (c, sine);
            h[index] = magnitude;
            h[index + 1] = C::ZERO;
            let value = -sine.conj() * s[col];
            s[col] = s[col] * c;
            s[col + 1] = value;
            presid = value.abs();
            if !presid.is_finite() {
                return Err(Error::numerical("Nonfinite GMRES projected residual"));
            }
            history.push(presid / bnorm);
            progress(history.len(), presid / bnorm)?;
            cancelled(cancel)?;
            last = col;
            if history.len() == config.max_iterations || presid <= ptol || breakdown {
                break;
            }
        }
        if h[last * (restart + 1) + last] == C::ZERO {
            s[last] = C::ZERO;
        }
        let mut y = s[..=last].to_vec();
        for k in (1..=last).rev() {
            if y[k] != C::ZERO {
                y[k] = y[k] / h[k * (restart + 1) + k];
                let value = y[k];
                for (i, y) in y[..k].iter_mut().enumerate() {
                    *y = *y - value * h[k * (restart + 1) + i];
                }
            }
        }
        if y[0] != C::ZERO {
            y[0] = y[0] / h[0];
        }
        for (k, value) in y.iter().enumerate() {
            for (x, basis) in x.iter_mut().zip(&v[k * n..(k + 1) * n]) {
                *x = *x + *value * *basis;
            }
        }
        if x.iter().any(|z| !z.finite()) {
            return Err(Error::numerical("Nonfinite GMRES iterate"));
        }
        let ax = checked_apply(action, &x, cancel)?;
        for ((r, b), ax) in residual.iter_mut().zip(rhs).zip(ax) {
            *r = *b - ax;
        }
        rnorm = norm(&residual);
        if !rnorm.is_finite() {
            return Err(Error::numerical("Nonfinite GMRES true residual"));
        }
        if history.len() == config.max_iterations || rnorm <= atol || breakdown {
            break;
        }
        ptol_factor = if presid <= ptol {
            (0.25 * ptol_factor).max(f64::EPSILON)
        } else {
            (1.5 * ptol_factor).min(1.)
        };
        ptol = presid * ptol_factor.min(atol / rnorm);
    }
    let exit_code = if rnorm <= atol {
        0
    } else {
        config.max_iterations
    };
    Ok(IterativeResult {
        solution: x,
        iterations: history.len(),
        preconditioned_relative_history: history,
        true_relative_residual: rnorm / bnorm,
        exit_code,
        planned_workspace_bytes: planned,
    })
}
