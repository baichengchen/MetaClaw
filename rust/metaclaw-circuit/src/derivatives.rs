//! Analytic charge/current COO and bounded, explicitly identified FD fallback.
use crate::{DaeModel, Error, JacobianEntries, Result, finite, numerics};
use nalgebra::DMatrix;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivativeSource {
    Analytic,
    FiniteDifference,
}
pub struct DerivativeMatrices {
    pub charge: DMatrix<f64>,
    pub current: DMatrix<f64>,
    pub source: DerivativeSource,
}
pub struct DerivativeVectors {
    pub charge: Vec<f64>,
    pub current: Vec<f64>,
    pub source: DerivativeSource,
}
/// DC/Newton current-only derivative: fallback never evaluates charge.
pub fn current_jacobian(model: &impl DaeModel, x: &[f64], step: f64) -> Result<DMatrix<f64>> {
    state(model, x, step)?;
    let n = x.len();
    if let Some(entries) = model.analytic_jacobian(x)? {
        validate_entries(&entries)?;
        if entries.dimension != n {
            return Err(Error::Dimension);
        }
        let mut out = DMatrix::zeros(n, n);
        for (r, c, v) in entries.current {
            out[(r, c)] += v;
        }
        finite(out.as_slice())?;
        return Ok(out);
    }
    numerics::jacobian(x, step, |x| {
        let mut out = vec![0.; n];
        model.current(x, &mut out)?;
        finite(&out)?;
        Ok(out)
    })
}
pub fn validate_entries(entries: &JacobianEntries) -> Result<()> {
    let n = entries.dimension;
    if n == 0 || n > 1024 || entries.charge.len() + entries.current.len() > 1_000_000 {
        return Err(Error::Budget);
    }
    for &(row, col, value) in entries.charge.iter().chain(&entries.current) {
        if row >= n || col >= n {
            return Err(Error::Dimension);
        }
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
    }
    Ok(())
}
pub fn apply_entries(entries: &JacobianEntries, direction: &[f64]) -> Result<DerivativeVectors> {
    validate_entries(entries)?;
    if direction.len() != entries.dimension {
        return Err(Error::Dimension);
    }
    finite(direction)?;
    let apply = |values: &[(usize, usize, f64)]| -> Result<Vec<f64>> {
        let mut out = vec![0.; entries.dimension];
        for &(r, c, v) in values {
            out[r] += v * direction[c];
        }
        finite(&out)?;
        Ok(out)
    };
    Ok(DerivativeVectors {
        charge: apply(&entries.charge)?,
        current: apply(&entries.current)?,
        source: DerivativeSource::Analytic,
    })
}
fn state(model: &impl DaeModel, x: &[f64], step: f64) -> Result<()> {
    if x.len() != model.dimension() || x.is_empty() || x.len() > 1024 {
        return Err(Error::Dimension);
    }
    finite(x)?;
    if !step.is_finite() || !(1e-10..=1e-2).contains(&step) {
        return Err(Error::InvalidInput("derivative step".into()));
    }
    Ok(())
}
pub fn dense_jacobians(model: &impl DaeModel, x: &[f64], step: f64) -> Result<DerivativeMatrices> {
    state(model, x, step)?;
    let n = x.len();
    if let Some(entries) = model.analytic_jacobian(x)? {
        validate_entries(&entries)?;
        if entries.dimension != n {
            return Err(Error::Dimension);
        }
        let dense = |values: &[(usize, usize, f64)]| -> Result<DMatrix<f64>> {
            let mut m = DMatrix::zeros(n, n);
            for &(r, c, v) in values {
                m[(r, c)] += v;
            }
            finite(m.as_slice())?;
            Ok(m)
        };
        return Ok(DerivativeMatrices {
            charge: dense(&entries.charge)?,
            current: dense(&entries.current)?,
            source: DerivativeSource::Analytic,
        });
    }
    let evaluate = |at: &[f64], charge: bool| {
        let mut out = vec![0.; n];
        if charge {
            model.charge(at, &mut out)?;
        } else {
            model.current(at, &mut out)?;
        }
        finite(&out)?;
        Ok(out)
    };
    Ok(DerivativeMatrices {
        charge: numerics::jacobian(x, step, |v| evaluate(v, true))?,
        current: numerics::jacobian(x, step, |v| evaluate(v, false))?,
        source: DerivativeSource::FiniteDifference,
    })
}
pub fn jacobian_vector(
    model: &impl DaeModel,
    x: &[f64],
    direction: &[f64],
    step: f64,
) -> Result<DerivativeVectors> {
    state(model, x, step)?;
    if direction.len() != x.len() {
        return Err(Error::Dimension);
    }
    finite(direction)?;
    if let Some(entries) = model.analytic_jacobian(x)? {
        if entries.dimension != x.len() {
            return Err(Error::Dimension);
        }
        return apply_entries(&entries, direction);
    }
    // Relative directional step in scaled coordinates, without a full Jacobian.
    // q is normalized before perturbing, avoiding overflow for large directions.
    let dnorm = direction.iter().fold(0f64, |a, b| a.max(b.abs()));
    if dnorm == 0. {
        return Ok(DerivativeVectors {
            charge: vec![0.; x.len()],
            current: vec![0.; x.len()],
            source: DerivativeSource::FiniteDifference,
        });
    }
    let relative = direction
        .iter()
        .zip(x)
        .fold(0f64, |a, (d, x)| a.max((d / dnorm).abs() / x.abs().max(1.)));
    let h = step / relative;
    if !h.is_finite() || h == 0. {
        return Err(Error::InvalidInput(
            "directional perturbation scale is outside finite domain".into(),
        ));
    }
    let plus = x
        .iter()
        .zip(direction)
        .map(|(x, d)| x + h * (d / dnorm))
        .collect::<Vec<_>>();
    let minus = x
        .iter()
        .zip(direction)
        .map(|(x, d)| x - h * (d / dnorm))
        .collect::<Vec<_>>();
    finite(&plus)?;
    finite(&minus)?;
    if plus == minus {
        return Err(Error::InvalidInput(
            "directional perturbation rounded away".into(),
        ));
    }
    let evaluate = |charge: bool| -> Result<Vec<f64>> {
        let mut a = vec![0.; x.len()];
        let mut b = a.clone();
        if charge {
            model.charge(&plus, &mut a)?;
            model.charge(&minus, &mut b)?;
        } else {
            model.current(&plus, &mut a)?;
            model.current(&minus, &mut b)?;
        }
        finite(&a)?;
        finite(&b)?;
        let out = a
            .iter()
            .zip(b)
            .map(|(a, b)| ((a - b) / (2. * h)) * dnorm)
            .collect::<Vec<_>>();
        finite(&out)?;
        Ok(out)
    };
    Ok(DerivativeVectors {
        charge: evaluate(true)?,
        current: evaluate(false)?,
        source: DerivativeSource::FiniteDifference,
    })
}
