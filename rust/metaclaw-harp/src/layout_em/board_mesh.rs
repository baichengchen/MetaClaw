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
    axis_windows(points, step, &[], padding, pml, factor, air_cap)
}

pub(super) fn axis_windows(
    points: Vec<f64>,
    step: f64,
    windows: &[(f64, f64, f64)],
    padding: f64,
    pml: usize,
    factor: f64,
    air_cap: f64,
) -> Result<Axis> {
    axis_windows_rule(points, step, windows, padding, pml, factor, air_cap, false)
}

/// `nearest` (opt-in `window_cells = "nearest_v1"`): an interval inside a
/// refinement window takes the nearest whole number of local cells, not the
/// ceiling, so a span slightly above one local cell is not cut into two
/// half cells. A span of exactly 1.5, 2.5, ... local cells takes the smaller
/// count. No required line moves. A cell never exceeds the base step.
#[allow(clippy::too_many_arguments)]
pub(super) fn axis_windows_rule(
    points: Vec<f64>,
    step: f64,
    windows: &[(f64, f64, f64)],
    padding: f64,
    pml: usize,
    factor: f64,
    air_cap: f64,
    nearest: bool,
) -> Result<Axis> {
    // The caller has sorted/deduplicated the exact required board coordinates.
    let spans: Vec<_> = points.windows(2).map(|p| p[1] - p[0]).collect();
    let mut counts: Vec<_> = if windows.is_empty() {
        spans.iter().map(|span| (span / step).ceil().max(1.) as usize).collect()
    } else {
        points.windows(2).zip(&spans).map(|(pair, span)| {
            let local = windows.iter().filter(|&&(lo, hi, _)| {
                pair[0] >= lo - super::board::BOUNDS_TOLERANCE_MM
                    && pair[1] <= hi + super::board::BOUNDS_TOLERANCE_MM
            }).fold(step, |cap, &(_, _, h)| cap.min(h));
            if nearest && local < step {
                (span / local - 0.5 - 1e-9).ceil().max((span / step).ceil()).max(1.) as usize
            } else {
                (span / local).ceil().max(1.) as usize
            }
        }).collect()
    };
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

#[cfg(test)]
#[path = "../../tests/fixtures/via_gate_repair/board_mesh_legacy.rs"]
mod legacy;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rule_keeps_required_lines_and_removes_half_cells() {
        // One window 0.0 to 1.0 with local cell 0.02; base step 0.125.
        // Spans: 0.025 (ratio 1.25), 0.05 (2.5), 0.049 (2.45), 0.03 (1.5), then
        // 0.846 inside and 1.0 outside the window.
        let points = vec![-1., 0., 0.025, 0.075, 0.124, 0.154, 1., 2.];
        let windows = [(0., 1., 0.02)];
        let ceiling = axis_windows(points.clone(), 0.125, &windows, 1., 8, 1., 0.7).unwrap();
        let nearest =
            axis_windows_rule(points.clone(), 0.125, &windows, 1., 8, 1., 0.7, true).unwrap();
        let has = |axis: &Axis, mm: f64| axis.lines.iter().any(|l| (l - mm * 1e-3).abs() < 1e-15);
        for &point in &points {
            assert!(has(&ceiling, point) && has(&nearest, point));
        }
        let cells = |axis: &Axis, lo: f64, hi: f64| {
            axis.lines
                .iter()
                .filter(|l| **l > lo * 1e-3 + 1e-15 && **l < hi * 1e-3 + 1e-15)
                .count()
        };
        assert_eq!(cells(&ceiling, 0., 0.025), 2);
        assert_eq!(cells(&nearest, 0., 0.025), 1);
        // Ties take the smaller count: 2.5 gives 2 and 1.5 gives 1.
        assert_eq!(cells(&ceiling, 0.025, 0.075), 3);
        assert_eq!(cells(&nearest, 0.025, 0.075), 2);
        assert_eq!(cells(&ceiling, 0.124, 0.154), 2);
        assert_eq!(cells(&nearest, 0.124, 0.154), 1);
        assert!(nearest.minimum_interior_cell_mm > ceiling.minimum_interior_cell_mm);
        assert!(nearest.lines.len() < ceiling.lines.len());
        assert!(nearest.largest_interior_neighbor_ratio <= NEIGHBOR_RATIO * (1. + 1e-12));
        assert!(nearest.maximum_interior_cell_mm <= 0.125 * (1. + 1e-12));
        // Without a window the rule changes nothing.
        let plain = axis_windows(points.clone(), 0.125, &[], 1., 8, 1., 0.7).unwrap();
        let same = axis_windows_rule(points, 0.125, &[], 1., 8, 1., 0.7, true).unwrap();
        assert!(plain.lines.iter().zip(&same.lines).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(plain.lines.len(), same.lines.len());
    }

    #[test]
    fn empty_windows_bit_identical() {
        let mut state = 87293_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for _ in 0..200 {
            let mut points = vec![-2.5];
            for _ in 0..8 {
                points.push(points.last().unwrap() + 0.09 + next() * 0.7);
            }
            let step = 0.08 + next() * 0.35;
            for factor in [1., 0.5] {
                let old = legacy::axis(points.clone(), step, 1., 8, factor, 0.7).unwrap();
                let new = axis_windows(points.clone(), step, &[], 1., 8, factor, 0.7).unwrap();
                assert_eq!(old.lines.len(), new.lines.len());
                assert!(old.lines.iter().zip(&new.lines).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert_eq!(old.minimum_interior_cell_mm.to_bits(), new.minimum_interior_cell_mm.to_bits());
                assert_eq!(old.maximum_interior_cell_mm.to_bits(), new.maximum_interior_cell_mm.to_bits());
                assert_eq!(old.largest_interior_neighbor_ratio.to_bits(), new.largest_interior_neighbor_ratio.to_bits());
            }
        }
    }

    #[test]
    fn windowed_span_uses_local_step() {
        let points = vec![-2., -0.6, 0., 0.6, 2.];
        let windows = [(-0.6, 0.6, 0.0375), (0., 0.6, 0.03)];
        let axis = axis_windows(points, 0.3, &windows, 1., 8, 1., 0.7).unwrap();
        for cell in axis.lines.windows(2) {
            let [lo, hi] = [cell[0] * 1000., cell[1] * 1000.];
            if lo >= -0.6 - 1e-12 && hi <= 0.6 + 1e-12 {
                let cap = if lo >= 0. { 0.03 } else { 0.0375 };
                assert!(hi - lo <= cap + 1e-12);
            }
        }
        assert!(axis.maximum_interior_cell_mm > 0.0375);
        assert!(axis.largest_interior_neighbor_ratio <= 1.5 + 1e-12);
    }
}
