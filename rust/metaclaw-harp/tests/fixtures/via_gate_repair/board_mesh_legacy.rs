//! Per-interval board mesh. Kept separate from the frozen /1 mesher.
use super::*;

const MAX_CELLS: usize = 16_384;
const NEIGHBOR_RATIO: f64 = 1.5;
// Ignore only floating-point noise at an already satisfied ratio boundary.
const ROUND_OFF: f64 = 32. * f64::EPSILON;

pub(super) struct Axis {
    pub lines: Vec<f64>,
    pub largest_interior_neighbor_ratio: f64,
    pub minimum_interior_cell_mm: f64,
    pub maximum_interior_cell_mm: f64,
}

pub(super) fn axis(
    points: Vec<f64>,
    step: f64,
    padding: f64,
    pml: usize,
    factor: f64,
    air_cap: f64,
) -> Result<Axis> {
    // The caller has sorted/deduplicated the exact required board coordinates.
    let spans: Vec<_> = points.windows(2).map(|p| p[1] - p[0]).collect();
    let mut counts: Vec<_> = spans
        .iter()
        .map(|span| (span / step).ceil().max(1.) as usize)
        .collect();
    let refinement = if factor == 1. { 1 } else { 2 };
    loop {
        if counts.iter().any(|n| *n > MAX_CELLS / refinement) {
            return Err("Layout feature span exceeds the mesh budget".into());
        }
        if counts.iter().sum::<usize>() * refinement > MAX_CELLS {
            return Err(format!("Layout mesh axis exceeds {MAX_CELLS} cells"));
        }
        let widths: Vec<_> = spans
            .iter()
            .zip(&counts)
            .map(|(s, n)| s / *n as f64)
            .collect();
        let mut next = counts.clone();
        // Every update reads the same previous pass, giving the least monotone
        // fixed point independently of whether the axis is traversed forwards
        // or backwards. Only entire authored intervals are re-divided.
        for i in 0..counts.len() {
            let mut limit = widths[i];
            if i > 0 {
                limit = limit.min(NEIGHBOR_RATIO * widths[i - 1]);
            }
            if i + 1 < counts.len() {
                limit = limit.min(NEIGHBOR_RATIO * widths[i + 1]);
            }
            if widths[i] > limit * (1. + ROUND_OFF) {
                next[i] = ((spans[i] / limit).ceil() as usize).max(counts[i] + 1);
            }
        }
        if next == counts {
            break;
        }
        counts = next;
    }
    let mut base = vec![points[0] * 1e-3];
    for (pair, n) in points.windows(2).zip(counts) {
        for k in 1..=n {
            base.push(if k == n {
                pair[1] * 1e-3
            } else {
                (pair[0] + (pair[1] - pair[0]) * k as f64 / n as f64) * 1e-3
            });
        }
    }
    let interior = if refinement == 1 {
        base
    } else {
        // Preserve each base line bit-for-bit, including non-dyadic coordinates.
        // Independently evaluating k/(2*n) need not produce the same float.
        let mut half = vec![base[0]];
        for pair in base.windows(2) {
            half.extend([pair[0] + (pair[1] - pair[0]) / 2., pair[1]]);
        }
        half
    };
    let widths: Vec<_> = interior.windows(2).map(|p| (p[1] - p[0]) * 1e3).collect();
    let largest_interior_neighbor_ratio = widths
        .windows(2)
        .map(|w| w[0].max(w[1]) / w[0].min(w[1]))
        .fold(1., f64::max);
    let minimum_interior_cell_mm = widths.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum_interior_cell_mm = widths.iter().copied().fold(0., f64::max);
    let extension = |edge: f64| {
        let mut out = Vec::new();
        let mut distance = 0.;
        let mut cell = edge;
        while distance < padding {
            cell = (cell * 1.3).min(air_cap);
            distance += cell;
            out.push(distance * 1e-3);
        }
        for _ in 0..pml {
            distance += cell;
            out.push(distance * 1e-3);
        }
        out
    };
    let left = extension(widths[0]);
    let right = extension(*widths.last().unwrap());
    let mut lines: Vec<_> = left.iter().rev().map(|d| interior[0] - d).collect();
    lines.extend_from_slice(&interior);
    lines.extend(right.iter().map(|d| interior.last().unwrap() + d));
    if lines.len() > MAX_CELLS + 1 {
        return Err(format!("Layout mesh axis exceeds {MAX_CELLS} cells"));
    }
    Ok(Axis {
        lines,
        largest_interior_neighbor_ratio,
        minimum_interior_cell_mm,
        maximum_interior_cell_mm,
    })
}
