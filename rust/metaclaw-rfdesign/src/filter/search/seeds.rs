//! Complete `_seed_rows` / `_seed_design`: the coupling-matrix prototype rows of
//! `crate::filter::seed` plus, for a spec carrying a `hydra6_three_path` hint, the Hydra matrix rows
//! (`hydra_pcb.matrix_seed_rows`), clipped to the bounds and with fitted cross lines, in the source's
//! order (prototype rows first, matrix groups numbered after the three bandwidth-scale groups).
use super::hydra_fit::matrix_seed_rows;
use super::score::{rank_key, score, Batch};
use crate::filter::context::{design_from_row, Ctx};
use crate::filter::seed::{clip, fit_cross_lines, seed_rows, SEED_BANDWIDTH_SCALES};
use crate::filter::spec::R;
use serde_json::Value;

fn has_seed_hint(ctx: &Ctx) -> bool {
    ctx.spec.get("seed").is_some_and(|s| !s.is_null())
}

fn clip_rows(ctx: &Ctx, rows: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    rows.into_iter()
        .map(|x| x.iter().zip(&ctx.params).map(|(&v, p)| clip(v, p.lower, p.upper)).collect())
        .collect()
}

/// `_seed_rows(ctx)` including the Hydra matrix rows.
pub(crate) fn full_seed_rows(ctx: &Ctx) -> R<(Vec<Vec<f64>>, Vec<usize>)> {
    if !has_seed_hint(ctx) {
        return seed_rows(ctx);
    }
    // The prototype rows do not depend on the hint; the same context without it yields them.
    let mut plain = ctx.clone();
    if let Some(map) = plain.spec.as_object_mut() {
        map.remove("seed");
    }
    let (mut rows, mut groups) = seed_rows(&plain)?;
    let (matrix_rows, matrix_groups) = matrix_seed_rows(ctx)?;
    let mut matrix_rows = clip_rows(ctx, matrix_rows);
    fit_cross_lines(ctx, &mut matrix_rows);
    rows.extend(matrix_rows);
    groups.extend(matrix_groups.into_iter().map(|g| SEED_BANDWIDTH_SCALES.len() + g));
    Ok((rows, groups))
}

/// `_seed_design(ctx)`: seed rows sorted by rank key (stable for exact ties), their scores and groups.
pub(crate) fn full_seed_design(ctx: &Ctx) -> R<(Vec<Vec<f64>>, Batch, Vec<usize>)> {
    let (rows, groups) = full_seed_rows(ctx)?;
    let sc = score(ctx, &rows, None, None)?;
    let mut order: Vec<usize> = (0..rows.len()).collect();
    let key = |i: usize| rank_key(sc.fitness[i], sc.margin[i]);
    order.sort_by(|&a, &b| {
        let (ka, kb) = (key(a), key(b));
        match (ka.is_nan(), kb.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal),
        }
    });
    let pick_f = |v: &Vec<f64>| order.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let sorted = Batch {
        fitness: pick_f(&sc.fitness),
        margin: pick_f(&sc.margin),
        shortfall: pick_f(&sc.shortfall),
        margins: order.iter().map(|&i| sc.margins[i].clone()).collect(),
        power_deficit: pick_f(&sc.power_deficit),
        min_path_share: pick_f(&sc.min_path_share),
        condition_margins: order.iter().map(|&i| sc.condition_margins[i].clone()).collect(),
        solves: sc.solves,
    };
    Ok((order.iter().map(|&i| rows[i].clone()).collect(), sorted, order.iter().map(|&i| groups[i]).collect()))
}

/// `hydra_pcb.seed_design(spec, scale_index)`: the matrix-derived physical seed as a named design.
pub(crate) fn hydra_seed_design(ctx: &Ctx, scale_index: usize) -> R<Value> {
    let (rows, _) = matrix_seed_rows(ctx)?;
    if rows.is_empty() {
        return Err("the spec carries no hydra6_three_path seed hint".into());
    }
    let mut rows = clip_rows(ctx, rows);
    fit_cross_lines(ctx, &mut rows);
    let row = rows.get(scale_index).ok_or_else(|| format!("index {scale_index} is out of bounds for axis 0 with size {}", rows.len()))?;
    Ok(design_from_row(ctx, row))
}
