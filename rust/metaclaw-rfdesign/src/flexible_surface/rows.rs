//! Bounded canonical Galerkin rows, shared by matrix-free, compression and spool.
//! A caller supplies the admitted local integration policy; no policy fallback.
use super::{C, Error, Result, basis::Basis, compile::Discretization, operator::Local};
use std::collections::BTreeSet;
pub type LocalEvaluator<'a> =
    dyn FnMut(&Basis, usize, &[usize], f64, C, usize) -> Result<Local> + 'a;
/// Reassemble the complete uncompressed scaled action in bounded canonical rows.
/// This is independent from all compressed blocks and their iteration residual.
#[allow(clippy::too_many_arguments)]
pub fn action(
    d: &Discretization,
    x: &[C],
    frequency: f64,
    epsilon: C,
    order: usize,
    source_block: usize,
    formulation: &str,
    max_bytes: usize,
    evaluator: &mut LocalEvaluator<'_>,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<C>> {
    let n = d.conductor_basis_indices.len() + 2 * d.basis.count();
    if x.len() != n || x.iter().any(|v| !v.finite()) {
        return Err(Error::domain(
            "Exact row action vector changed dimensions or is nonfinite",
        ));
    }
    let mut out = vec![C::ZERO; n];
    for first in (0..n).step_by(96) {
        cancelled(cancel)?;
        let rows: Vec<_> = (first..(first + 96).min(n)).collect();
        let values = assemble(
            d,
            &rows,
            frequency,
            epsilon,
            order,
            source_block,
            formulation,
            max_bytes,
            evaluator,
            cancel,
        )?;
        for (i, &row) in rows.iter().enumerate() {
            out[row] = values[i * n..(i + 1) * n]
                .iter()
                .zip(x)
                .fold(C::ZERO, |v, (a, x)| v + *a * *x);
        }
    }
    if out.iter().any(|v| !v.finite()) {
        return Err(Error::numerical("Uncompressed row action became nonfinite"));
    }
    Ok(out)
}
fn cancelled(check: &dyn Fn() -> bool) -> Result<()> {
    if check() {
        Err(Error {
            code: "cancelled",
            message: "Surface row assembly cancelled".into(),
        })
    } else {
        Ok(())
    }
}
struct Region {
    electric: Vec<C>,
    magnetic: Vec<C>,
    curl: Vec<C>,
}
#[allow(clippy::too_many_arguments)]
fn region(
    basis: &Basis,
    tests: &[usize],
    frequency: f64,
    epsilon: C,
    order: usize,
    source_block: usize,
    evaluator: &mut LocalEvaluator<'_>,
    cancel: &dyn Fn() -> bool,
) -> Result<Region> {
    let n = basis.count();
    let mut lookup = vec![None; n];
    for (r, &test) in tests.iter().enumerate() {
        lookup[test] = Some(r);
    }
    let mut result = Region {
        electric: vec![C::ZERO; tests.len() * n],
        magnetic: vec![C::ZERO; tests.len() * n],
        curl: vec![C::ZERO; tests.len() * n],
    };
    for (triangle, ids) in basis.triangle_basis.iter().enumerate() {
        let rows = ids.map(|id| if id < 0 { None } else { lookup[id as usize] });
        if rows.iter().all(Option::is_none) {
            continue;
        }
        for start in (0..basis.triangles.len()).step_by(source_block) {
            cancelled(cancel)?;
            let sources: Vec<usize> =
                (start..(start + source_block).min(basis.triangles.len())).collect();
            let local = evaluator(basis, triangle, &sources, frequency, epsilon, order)?;
            if local.source_count != sources.len()
                || [&local.electric, &local.magnetic, &local.curl]
                    .iter()
                    .any(|v| v.len() != 9 * sources.len() || v.iter().any(|c| !c.finite()))
            {
                return Err(Error::numerical(
                    "Local row evaluator changed dimensions or returned nonfinite reactions",
                ));
            }
            for (matrix, values) in [
                (&mut result.electric, &local.electric),
                (&mut result.magnetic, &local.magnetic),
                (&mut result.curl, &local.curl),
            ] {
                for (slot, row) in rows.iter().enumerate() {
                    if let Some(row) = row {
                        for (s, &source) in sources.iter().enumerate() {
                            for b in 0..3 {
                                let column = basis.triangle_basis[source][b];
                                if column >= 0 {
                                    let i = row * n + column as usize;
                                    matrix[i] =
                                        matrix[i] + values[slot * sources.len() * 3 + s * 3 + b];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(result)
}
/// Returns row-major *scaled* canonical c,d,m rows, exactly the original
/// assemble_coupled_rows contract. Duplicate requested rows are retained in order.
#[allow(clippy::too_many_arguments)]
pub fn assemble(
    d: &Discretization,
    rows: &[usize],
    frequency: f64,
    epsilon: C,
    order: usize,
    source_block: usize,
    formulation: &str,
    max_bytes: usize,
    evaluator: &mut LocalEvaluator<'_>,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<C>> {
    let nd = d.basis.count();
    let nc = d.conductor_basis_indices.len();
    let n = nd
        .checked_mul(2)
        .and_then(|v| v.checked_add(nc))
        .ok_or_else(|| Error::domain("Canonical row size overflow"))?;
    if rows.iter().any(|&r| r >= n)
        || rows.len() > n
        || !frequency.is_finite()
        || frequency <= 0.
        || !epsilon.finite()
        || epsilon.0 <= 0.
        || epsilon.1 > 0.
        || !(2..=32).contains(&order)
        || !(1..=192).contains(&source_block)
        || !["trace", "direct_sheet"].contains(&formulation)
    {
        return Err(Error::domain(
            "Canonical row request, integration or formulation invalid",
        ));
    }
    let index = |r: usize| {
        if r < nc {
            d.conductor_basis_indices[r]
        } else {
            (r - nc) % nd
        }
    };
    let tests: Vec<usize> = rows
        .iter()
        .map(|&r| index(r))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let planned = tests
        .len()
        .checked_mul(nd)
        .and_then(|v| v.checked_mul(6))
        .and_then(|v| rows.len().checked_mul(n).and_then(|r| v.checked_add(r)))
        .and_then(|v| v.checked_mul(16));
    if planned.is_none_or(|v| v > max_bytes) || max_bytes as u64 > 8u64 * 1024 * 1024 * 1024 {
        return Err(Error::domain(
            "Canonical row arrays exceed declared allocation budget",
        ));
    }
    cancelled(cancel)?;
    let exterior = region(
        &d.basis,
        &tests,
        frequency,
        C(1., 0.),
        order,
        source_block,
        evaluator,
        cancel,
    )?;
    let interior = region(
        &d.basis,
        &tests,
        frequency,
        epsilon,
        order,
        source_block,
        evaluator,
        cancel,
    )?;
    let mut lookup = vec![0; nd];
    for (i, &test) in tests.iter().enumerate() {
        lookup[test] = i;
    }
    let mut output = vec![C::ZERO; rows.len() * n];
    let eta = super::operator::MU0 * super::operator::C0;
    for (i, &canonical) in rows.iter().enumerate() {
        cancelled(cancel)?;
        let b = index(canonical);
        let r = lookup[b];
        let mut overlap = vec![0.; nd];
        for ((&row, &col), &v) in d
            .overlap
            .rows
            .iter()
            .zip(&d.overlap.columns)
            .zip(&d.overlap.data)
        {
            if row == b {
                overlap[col] += v;
            }
        }
        let e = |v: &[C], j: usize| v[r * nd + j];
        let base = i * n;
        for (j, &selected) in d.conductor_basis_indices.iter().enumerate() {
            output[base + j] = if canonical < nc {
                e(&exterior.electric, selected)
            } else if canonical < nc + nd {
                e(&exterior.electric, selected)
                    - if formulation == "trace" {
                        C::ZERO
                    } else {
                        e(&interior.electric, selected)
                    }
            } else if formulation == "trace" {
                e(&exterior.curl, selected) + C(overlap[selected] / 2., 0.)
            } else {
                e(&exterior.curl, selected) - e(&interior.curl, selected)
            };
        }
        for (j, &overlap) in overlap.iter().enumerate() {
            let (v, w) = if canonical < nc {
                (
                    e(&exterior.electric, j),
                    e(&exterior.curl, j) - C(overlap / 2., 0.),
                )
            } else if canonical < nc + nd {
                (
                    e(&exterior.electric, j) + e(&interior.electric, j),
                    e(&exterior.curl, j) + e(&interior.curl, j),
                )
            } else {
                (
                    e(&exterior.curl, j) + e(&interior.curl, j),
                    -e(&exterior.magnetic, j) - e(&interior.magnetic, j),
                )
            };
            output[base + nc + j] = v;
            output[base + nc + nd + j] = w;
        }
        let rs = if canonical >= nc + nd { eta } else { 1. };
        for j in 0..n {
            output[base + j] = output[base + j] * (rs * if j >= nc + nd { eta } else { 1. });
        }
    }
    if output.iter().any(|v| !v.finite()) {
        return Err(Error::numerical("Nonfinite scaled canonical row"));
    }
    Ok(output)
}
