//! Bounded COCG control for the exact complex-symmetric CPML-scaled Yee operator.
//! Five resident complex E vectors; diagonal Jacobi adds one, pair blocks add two.
//! <=20k unknowns. Breakdown/nonconvergence are results, not permission to trust a field.
use super::global_harmonic64::{ComplexField64, GlobalHarmonic64};
use crate::{
    Error,
    copper_edit::C64,
    field_storage64::FieldStorage64,
    tiled_grid::{Field, TilePlan64},
};
#[derive(Debug)]
pub struct CocgReceipt {
    pub converged: bool,
    pub reason: &'static str,
    pub iterations: usize,
    pub true_relative_residual: f64,
    /// Solver vectors, CPML profile heap and stack allowance only.
    /// Excludes borrowed geometry/axes/materials, source/native state and allocator overhead.
    pub admitted_workspace_bytes: u64,
    pub wall_seconds: f64,
}
fn dot(a: &ComplexField64, b: &ComplexField64) -> Result<C64, Error> {
    let mut s = C64::new(0., 0.);
    for i in 0..a.len() {
        s += a.get(i)? * b.get(i)?;
    }
    finite_complex(s)
}
fn finite_complex(v: C64) -> Result<C64, Error> {
    if v.re.is_finite() && v.im.is_finite() {
        Ok(v)
    } else {
        Err(Error::NonFinite)
    }
}
fn norm(a: &ComplexField64) -> Result<f64, Error> {
    let mut s: f64 = 0.;
    for i in 0..a.len() {
        let v = a.get(i)?;
        s = s.hypot(v.re).hypot(v.im);
    }
    if s.is_finite() {
        Ok(s)
    } else {
        Err(Error::NonFinite)
    }
}
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit operator, tile, caller storage and resource/iteration admission"
)]
fn solve_cocg64_core(
    op: &GlobalHarmonic64<'_>,
    tiles: &TilePlan64,
    rhs: &ComplexField64,
    x: &mut ComplexField64,
    segment: u64,
    workspace_budget: u64,
    max_iterations: usize,
    tolerance: f64,
    max_seconds: f64,
    jacobi: bool,
    block: bool,
    coarse: Option<&super::global_coarse64::NodalCoarse64>,
) -> Result<CocgReceipt, Error> {
    let started = std::time::Instant::now();
    let ne = tiles.grid().count(Field::Electric);
    if (block && !jacobi)
        || !max_seconds.is_finite()
        || max_seconds <= 0.
        || max_seconds > 900.
        || ne > 20000
        || rhs.len() != ne
        || x.len() != ne
        || max_iterations == 0
        || max_iterations > 2000
        || !tolerance.is_finite()
        || tolerance <= 0.
        || tolerance > 1e-5
    {
        return Err(Error::Shape);
    }
    let coarse_bytes = coarse.map_or(0, |c| c.allocated_bytes() + 4096);
    let per = FieldStorage64::required_bytes(ne, segment)?
        .checked_mul(2)
        .ok_or(Error::Overflow)?;
    let required = per
        .checked_mul(if block {
            5
        } else if jacobi {
            4
        } else {
            3
        })
        .and_then(|v| v.checked_add(rhs.allocated_bytes()))
        .and_then(|v| v.checked_add(x.allocated_bytes()))
        .and_then(|v| v.checked_add(op.profile_allocated_bytes()))
        .and_then(|v| v.checked_add(4096 + coarse_bytes))
        .ok_or(Error::Overflow)?;
    if required > workspace_budget {
        return Err(Error::Shape);
    }
    let mut r = ComplexField64::zeroed(ne, segment, per)?;
    let mut p = ComplexField64::zeroed(ne, segment, per)?;
    let mut ap = ComplexField64::zeroed(ne, segment, per)?;
    let mut inverse_diagonal = if jacobi {
        Some(ComplexField64::zeroed(ne, segment, per)?)
    } else {
        None
    };
    if let Some(diagonal) = inverse_diagonal.as_mut() {
        for i in 0..ne {
            let (c, q) = tiles
                .grid()
                .decode(Field::Electric, i)
                .ok_or(Error::InvalidIndex)?;
            let d = op.row_scale(c, q)? * op.diagonal(c, q)?;
            if !d.norm().is_finite() || d.norm() < 1e-30 {
                return Err(Error::InvalidCoefficient);
            }
            diagonal.set(i, C64::new(1., 0.) / d)?;
        }
    }
    let mut off_diagonal = if block {
        Some(ComplexField64::zeroed(ne, segment, per)?)
    } else {
        None
    };
    if let (Some(diagonal), Some(off)) = (inverse_diagonal.as_mut(), off_diagonal.as_mut()) {
        for i in (0..ne.saturating_sub(1)).step_by(2) {
            let (ci, qi) = tiles
                .grid()
                .decode(Field::Electric, i)
                .ok_or(Error::InvalidIndex)?;
            let (cj, qj) = tiles
                .grid()
                .decode(Field::Electric, i + 1)
                .ok_or(Error::InvalidIndex)?;
            let a = op.row_scale(ci, qi)? * op.diagonal(ci, qi)?;
            let d = op.row_scale(cj, qj)? * op.diagonal(cj, qj)?;
            let b = op.row_scale(ci, qi)? * op.entry(ci, qi, i + 1)?;
            let bt = op.row_scale(cj, qj)? * op.entry(cj, qj, i)?;
            if (b - bt).norm() > 2e-12 * b.norm().max(bt.norm()).max(1.) {
                return Err(Error::InvalidCoefficient);
            }
            let b = (b + bt) * 0.5;
            let determinant = finite_complex(a * d - b * b)?;
            if determinant.norm() <= 1e-14 * (a.norm() * d.norm() + b.norm() * b.norm()) {
                return Err(Error::InvalidCoefficient);
            }
            diagonal.set(i, d / determinant)?;
            diagonal.set(i + 1, a / determinant)?;
            off.set(i, -b / determinant)?;
            off.set(i + 1, -b / determinant)?;
        }
    }
    let precondition =
        |field: &ComplexField64, i: u64, v: C64, weights: &[C64]| -> Result<C64, Error> {
            Ok(match &inverse_diagonal {
                Some(d) => {
                    d.get(i)? * v
                        + match &off_diagonal {
                            Some(off) if (i ^ 1) < ne => off.get(i)? * field.get(i ^ 1)?,
                            _ => C64::new(0., 0.),
                        }
                }
                None => v,
            } + match coarse {
                Some(c) => c.value(i, weights)?,
                None => C64::new(0., 0.),
            })
        };
    let product = |r: &ComplexField64, weights: &[C64]| -> Result<C64, Error> {
        let mut v = C64::new(0., 0.);
        for i in 0..ne {
            v += r.get(i)? * precondition(r, i, r.get(i)?, weights)?;
        }
        finite_complex(v)
    };
    let actual = coarse_bytes
        + off_diagonal.as_ref().map_or(0, |d| d.allocated_bytes())
        + inverse_diagonal.as_ref().map_or(0, |d| d.allocated_bytes())
        + rhs.allocated_bytes()
        + x.allocated_bytes()
        + r.allocated_bytes()
        + p.allocated_bytes()
        + ap.allocated_bytes()
        + op.profile_allocated_bytes()
        + 4096;
    if actual > workspace_budget {
        return Err(Error::Shape);
    }
    let bn = norm(rhs)?;
    if bn == 0. {
        return Err(Error::InvalidCoefficient);
    }
    let true_residual = |x: &ComplexField64, ap: &mut ComplexField64| -> Result<f64, Error> {
        op.apply(tiles, x, ap, workspace_budget, ne)?;
        let mut n: f64 = 0.;
        for i in 0..ne {
            let v = finite_complex(rhs.get(i)? - ap.get(i)?)?;
            n = n.hypot(v.re).hypot(v.im);
        }
        let relative = n / bn;
        if n.is_finite() && relative.is_finite() {
            Ok(relative)
        } else {
            Err(Error::NonFinite)
        }
    };
    let mut measured = true_residual(x, &mut ap)?;

    if measured <= tolerance {
        return Ok(CocgReceipt {
            converged: true,
            reason: "original residual",
            iterations: 0,
            true_relative_residual: measured,
            admitted_workspace_bytes: actual,
            wall_seconds: started.elapsed().as_secs_f64(),
        });
    }
    for i in 0..ne {
        let (c, q) = tiles
            .grid()
            .decode(Field::Electric, i)
            .ok_or(Error::InvalidIndex)?;
        let value = op.row_scale(c, q)? * (rhs.get(i)? - ap.get(i)?);
        r.set(i, value)?;
    }
    let mut weights = match coarse {
        Some(c) => c.weights(&r)?,
        None => Vec::new(),
    };
    for i in 0..ne {
        p.set(i, precondition(&r, i, r.get(i)?, &weights)?)?;
    }
    let mut rho = product(&r, &weights)?;
    for iteration in 1..=max_iterations {
        if started.elapsed().as_secs_f64() > max_seconds {
            measured = true_residual(x, &mut ap)?;
            return Ok(CocgReceipt {
                converged: false,
                reason: "wall budget",
                iterations: iteration - 1,
                true_relative_residual: measured,
                admitted_workspace_bytes: actual,
                wall_seconds: started.elapsed().as_secs_f64(),
            });
        }
        let mut zn: f64 = 0.;
        for i in 0..ne {
            let z = finite_complex(precondition(&r, i, r.get(i)?, &weights)?)?;
            zn = zn.hypot(z.re).hypot(z.im);
        }
        if !rho.norm().is_finite() || !zn.is_finite() {
            return Err(Error::NonFinite);
        }
        if rho.norm() == 0. || rho.norm() / norm(&r)? / zn <= 1e-28 {
            measured = true_residual(x, &mut ap)?;
            return Ok(CocgReceipt {
                converged: false,
                reason: "bilinear residual breakdown",
                iterations: iteration - 1,
                true_relative_residual: measured,
                admitted_workspace_bytes: actual,
                wall_seconds: started.elapsed().as_secs_f64(),
            });
        }
        op.apply(tiles, &p, &mut ap, workspace_budget, ne)?;
        for i in 0..ne {
            let (c, q) = tiles
                .grid()
                .decode(Field::Electric, i)
                .ok_or(Error::InvalidIndex)?;
            ap.set(i, ap.get(i)? * op.row_scale(c, q)?)?;
        }
        let denominator = dot(&p, &ap)?;
        if !denominator.norm().is_finite() {
            return Err(Error::NonFinite);
        }
        if denominator.norm() == 0. || denominator.norm() / norm(&p)? / norm(&ap)? <= 1e-28 {
            measured = true_residual(x, &mut ap)?;
            return Ok(CocgReceipt {
                converged: false,
                reason: "bilinear curvature breakdown",
                iterations: iteration - 1,
                true_relative_residual: measured,
                admitted_workspace_bytes: actual,
                wall_seconds: started.elapsed().as_secs_f64(),
            });
        }
        let alpha = finite_complex(rho / denominator)?;
        for i in 0..ne {
            x.set(i, x.get(i)? + alpha * p.get(i)?)?;
            r.set(i, r.get(i)? - alpha * ap.get(i)?)?;
        }
        weights = match coarse {
            Some(c) => c.weights(&r)?,
            None => Vec::new(),
        };
        let next = product(&r, &weights)?;
        let beta = finite_complex(next / rho)?;
        for i in 0..ne {
            p.set(
                i,
                precondition(&r, i, r.get(i)?, &weights)? + beta * p.get(i)?,
            )?;
        }
        rho = next;
        // Acceptance always evaluates b-Ax, never just a scaled recurrence residual.
        if iteration % 5 == 0 || norm(&r)? <= tolerance * bn || iteration == max_iterations {
            measured = true_residual(x, &mut ap)?;
            if ne >= 1000 && iteration % 50 == 0 {
                eprintln!(
                    "COCG unknowns={ne} iteration={iteration} true_residual={measured} seconds={}",
                    started.elapsed().as_secs_f64()
                );
            }
            if measured <= tolerance {
                return Ok(CocgReceipt {
                    converged: true,
                    reason: "original residual",
                    iterations: iteration,
                    true_relative_residual: measured,
                    admitted_workspace_bytes: actual,
                    wall_seconds: started.elapsed().as_secs_f64(),
                });
            }
        }
    }
    Ok(CocgReceipt {
        converged: false,
        reason: "iteration budget",
        iterations: max_iterations,
        true_relative_residual: measured,
        admitted_workspace_bytes: actual,
        wall_seconds: started.elapsed().as_secs_f64(),
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "Compatibility wrapper preserves explicit bounded solver inputs"
)]
pub fn solve_cocg64(
    op: &GlobalHarmonic64<'_>,
    tiles: &TilePlan64,
    rhs: &ComplexField64,
    x: &mut ComplexField64,
    segment: u64,
    workspace_budget: u64,
    max_iterations: usize,
    tolerance: f64,
) -> Result<CocgReceipt, Error> {
    solve_cocg64_with_wall_limit(
        op,
        tiles,
        rhs,
        x,
        segment,
        workspace_budget,
        max_iterations,
        tolerance,
        300.,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Explicit bounded compatibility API"
)]
pub fn solve_cocg64_with_wall_limit(
    op: &GlobalHarmonic64<'_>,
    tiles: &TilePlan64,
    rhs: &ComplexField64,
    x: &mut ComplexField64,
    segment: u64,
    workspace_budget: u64,
    max_iterations: usize,
    tolerance: f64,
    max_seconds: f64,
) -> Result<CocgReceipt, Error> {
    solve_cocg64_preconditioned(
        op,
        tiles,
        rhs,
        x,
        segment,
        workspace_budget,
        max_iterations,
        tolerance,
        max_seconds,
        false,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Explicit bounded compatibility API"
)]
pub fn solve_cocg64_preconditioned(
    op: &GlobalHarmonic64<'_>,
    tiles: &TilePlan64,
    rhs: &ComplexField64,
    x: &mut ComplexField64,
    segment: u64,
    workspace_budget: u64,
    max_iterations: usize,
    tolerance: f64,
    max_seconds: f64,
    jacobi: bool,
) -> Result<CocgReceipt, Error> {
    solve_cocg64_block_preconditioned(
        op,
        tiles,
        rhs,
        x,
        segment,
        workspace_budget,
        max_iterations,
        tolerance,
        max_seconds,
        jacobi,
        false,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Explicit bounded preconditioner contract"
)]
pub fn solve_cocg64_block_preconditioned(
    op: &GlobalHarmonic64<'_>,
    tiles: &TilePlan64,
    rhs: &ComplexField64,
    x: &mut ComplexField64,
    segment: u64,
    workspace_budget: u64,
    max_iterations: usize,
    tolerance: f64,
    max_seconds: f64,
    jacobi: bool,
    block: bool,
) -> Result<CocgReceipt, Error> {
    solve_cocg64_core(
        op,
        tiles,
        rhs,
        x,
        segment,
        workspace_budget,
        max_iterations,
        tolerance,
        max_seconds,
        jacobi,
        block,
        None,
    )
}
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit bounded auxiliary-space contract"
)]
pub fn solve_cocg64_auxiliary(
    op: &GlobalHarmonic64<'_>,
    tiles: &TilePlan64,
    rhs: &ComplexField64,
    x: &mut ComplexField64,
    segment: u64,
    workspace_budget: u64,
    max_iterations: usize,
    tolerance: f64,
    max_seconds: f64,
    coarse: &super::global_coarse64::NodalCoarse64,
) -> Result<CocgReceipt, Error> {
    solve_cocg64_core(
        op,
        tiles,
        rhs,
        x,
        segment,
        workspace_budget,
        max_iterations,
        tolerance,
        max_seconds,
        true,
        false,
        Some(coarse),
    )
}
