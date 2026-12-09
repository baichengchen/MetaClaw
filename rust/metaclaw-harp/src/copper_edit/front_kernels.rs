//! Bounded-scratch dense kernels for a threshold-admitted LU front.
//!
//! Fronts are row-major. Only their leading `width` variables are eliminated;
//! the remaining square is the contribution to the parent. No row is
//! exchanged. By default no pivot is perturbed either: a diagonal which does
//! not satisfy the sparse LU's diagonal preference is refused so that the
//! owner can use pivoted LU. With an explicit [`Lift`] (HARP-053 C2 static
//! pivoting) such a diagonal is instead replaced in place and recorded; the
//! owner corrects the recorded perturbations exactly.
use super::super::cdiv;
use super::{C64, EditError};

/// Static pivot lift (HARP-053 C2). A diagonal `d` failing the threshold test
/// becomes `d / |d| * max(relative * column maximum, floor)` (phase kept; a
/// zero diagonal becomes real positive). A failing diagonal already at least
/// that large is kept unchanged (accepted small pivot). Every replaced pivot
/// is reported as (local column, new - old).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Lift {
    pub(super) relative: f64,
    pub(super) floor: f64,
}

const PANEL: usize = 64;
const ROW_TILE: usize = 192;
const COLUMN_TILE: usize = 192;

/// In-place partial LU: the diagonal and upper triangle store U, the strict
/// lower pivot columns store L (unit diagonal implied), and the trailing
/// square stores the Schur complement. Each output entry has one writer and
/// a fixed reduction order, independent of worker scheduling.
pub(super) fn eliminate(
    front: &mut [C64],
    m: usize,
    width: usize,
    threshold: f64,
    threads: usize,
) -> Result<(), EditError> {
    eliminate_lifted(front, m, width, threshold, threads, None, &mut Vec::new())
}

/// [`eliminate`] with an optional static pivot lift. With `lift == None` the
/// arithmetic is that of [`eliminate`] (the lift branch replaces a refusal
/// only). `lifted` receives (local column, pivot change) per replaced pivot.
pub(super) fn eliminate_lifted(
    front: &mut [C64],
    m: usize,
    width: usize,
    threshold: f64,
    threads: usize,
    lift: Option<Lift>,
    lifted: &mut Vec<(usize, C64)>,
) -> Result<(), EditError> {
    if m.checked_mul(m) != Some(front.len()) || width > m {
        return Err(EditError::value("invalid dense LU front dimensions"));
    }
    if !threshold.is_finite() || !(0. ..=1.).contains(&threshold) {
        return Err(EditError::value("invalid dense LU pivot threshold"));
    }
    for first in (0..width).step_by(PANEL) {
        let end = (first + PANEL).min(width);
        // Factor the narrow panel. Its columns have already received every
        // contribution from earlier panels, and every active row is present.
        for col in first..end {
            let mut pivot = front[col * m + col];
            let diagonal = pivot.norm();
            let mut maximum = diagonal;
            for row in col + 1..m {
                let magnitude = front[row * m + col].norm();
                if !magnitude.is_finite() {
                    return Err(EditError::arithmetic("non-finite dense LU front column"));
                }
                maximum = maximum.max(magnitude);
            }
            if !maximum.is_finite()
                || !diagonal.is_finite()
                || diagonal == 0.
                || diagonal < threshold * maximum
            {
                let refusal = || {
                    EditError::arithmetic(format!(
                        "dense LU front requires a row pivot at local column {col}"
                    ))
                };
                let Some(lift) = lift else {
                    return Err(refusal());
                };
                if !maximum.is_finite() || !diagonal.is_finite() {
                    return Err(refusal());
                }
                let magnitude = (lift.relative * maximum).max(lift.floor);
                if !(magnitude.is_finite() && magnitude > 0.) {
                    return Err(refusal());
                }
                if diagonal < magnitude {
                    let replaced = if diagonal == 0. {
                        C64::new(magnitude, 0.)
                    } else {
                        pivot * (magnitude / diagonal)
                    };
                    if !(replaced.re.is_finite() && replaced.im.is_finite())
                        || replaced.norm() == 0.
                    {
                        return Err(refusal());
                    }
                    lifted.push((col, replaced - pivot));
                    front[col * m + col] = replaced;
                    pivot = replaced;
                }
            }
            let (upper, lower) = front.split_at_mut((col + 1) * m);
            let pivot_row = &upper[col * m..(col + 1) * m];
            for row in lower.chunks_exact_mut(m) {
                let multiplier = cdiv(row[col], pivot);
                row[col] = multiplier;
                subtract_outer(&mut row[col + 1..end], &pivot_row[col + 1..end], multiplier);
            }
        }
        // Unit-lower TRSM for the upper border. Panel elimination above only
        // touched panel columns, so this applies each internal L entry once.
        for row in first..end {
            let (before, after) = front.split_at_mut(row * m);
            let target = &mut after[..m];
            for col in first..row {
                let multiplier = target[col];
                subtract_outer(
                    &mut target[end..],
                    &before[col * m + end..(col + 1) * m],
                    multiplier,
                );
            }
        }
        if end < m {
            schur_update(front, m, first, end, threads.max(1));
        }
    }
    Ok(())
}

#[inline]
fn subtract_outer(target: &mut [C64], source: &[C64], multiplier: C64) {
    for (value, &right) in target.iter_mut().zip(source) {
        *value -= multiplier * right;
    }
}

fn schur_update(front: &mut [C64], m: usize, first: usize, end: usize, threads: usize) {
    let count = end - first;
    let trailing = m - end;
    // Tiny-rank, cache-resident updates do less arithmetic than the packing,
    // allocation and real-GEMM dispatch they would otherwise require. Keep
    // the source-column order fixed, as in the sparse outer-product path.
    if count <= 8 && trailing <= COLUMN_TILE {
        let (top, bottom) = front.split_at_mut(end * m);
        for row in bottom.chunks_exact_mut(m) {
            for source in first..end {
                let multiplier = row[source];
                subtract_outer(
                    &mut row[end..],
                    &top[source * m + end..(source + 1) * m],
                    multiplier,
                );
            }
        }
        return;
    }
    // Recast complex multiplication as one real GEMM:
    // [Re(L) -Im(L); Im(L) Re(L)] * [Re(U); Im(U)].
    // Existing nalgebra dispatches f64 GEMM to its cache-blocked matrixmultiply
    // backend; complex generic GEMM does not have that real microkernel.
    // U is packed once per panel and shared read-only by all row workers.
    let mut rhs = vec![0.; 2 * count * trailing];
    for col in 0..trailing {
        for lane in 0..count {
            let value = front[(first + lane) * m + end + col];
            rhs[col * 2 * count + lane] = value.re;
            rhs[col * 2 * count + count + lane] = value.im;
        }
    }
    let work = trailing.saturating_mul(trailing).saturating_mul(count);
    let workers = if work >= 2_000_000 {
        threads.min(trailing.div_ceil(ROW_TILE)).min(32)
    } else {
        1
    };
    let rows_per_worker = trailing.div_ceil(workers);
    let bottom = &mut front[end * m..];
    if workers == 1 {
        update_rows(bottom, m, first, end, &rhs);
    } else {
        std::thread::scope(|scope| {
            for rows in bottom.chunks_mut(rows_per_worker * m) {
                let rhs = &rhs;
                scope.spawn(move || update_rows(rows, m, first, end, rhs));
            }
        });
    }
}

fn update_rows(rows: &mut [C64], m: usize, first: usize, end: usize, rhs: &[f64]) {
    let count = end - first;
    let trailing = m - end;
    let mut left = Vec::new();
    let mut product = Vec::new();
    for tile in rows.chunks_mut(ROW_TILE * m) {
        let height = tile.len() / m;
        let real_height = 2 * height;
        left.resize(real_height * 2 * count, 0.);
        for row in 0..height {
            for lane in 0..count {
                let value = tile[row * m + first + lane];
                left[lane * real_height + row] = value.re;
                left[lane * real_height + height + row] = value.im;
                left[(count + lane) * real_height + row] = -value.im;
                left[(count + lane) * real_height + height + row] = value.re;
            }
        }
        let left_view = nalgebra::DMatrixView::from_slice(&left, real_height, 2 * count);
        for column in (0..trailing).step_by(COLUMN_TILE) {
            let columns = COLUMN_TILE.min(trailing - column);
            product.resize(real_height * columns, 0.);
            let rhs_view = nalgebra::DMatrixView::from_slice(
                &rhs[column * 2 * count..(column + columns) * 2 * count],
                2 * count,
                columns,
            );
            nalgebra::DMatrixViewMut::from_slice(&mut product, real_height, columns)
                .gemm(1., &left_view, &rhs_view, 0.);
            for col in 0..columns {
                for row in 0..height {
                    let value = &mut tile[row * m + end + column + col];
                    value.re -= product[col * real_height + row];
                    value.im -= product[col * real_height + height + row];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(n: usize) -> Vec<C64> {
        let mut a = vec![C64::new(0., 0.); n * n];
        for row in 0..n {
            for col in 0..n {
                a[row * n + col] = if row == col {
                    C64::new(n as f64 + 1., 0.1)
                } else {
                    C64::new(
                        ((row * 17 + col * 7) % 23) as f64 * 0.01,
                        ((row + col * 3) % 11) as f64 * -0.01,
                    )
                };
            }
        }
        a
    }

    #[test]
    fn partial_front_lu_reconstructs_original_matrix() {
        for (n, width) in [(1, 1), (7, 3), (67, 65), (131, 130), (211, 67)] {
            let original = matrix(n);
            let mut factor = original.clone();
            eliminate(&mut factor, n, width, 0.001, 4).unwrap();
            let mut error: f64 = 0.;
            for row in 0..n {
                for col in 0..n {
                    let mut value = C64::new(0., 0.);
                    for k in 0..width.min(row + 1).min(col + 1) {
                        let l = if row == k {
                            C64::new(1., 0.)
                        } else {
                            factor[row * n + k]
                        };
                        value += l * factor[k * n + col];
                    }
                    if row >= width && col >= width {
                        value += factor[row * n + col];
                    }
                    error = error.max((value - original[row * n + col]).norm());
                }
            }
            assert!(error <= 2e-11, "n={n} width={width} error={error:e}");
        }
    }

    #[test]
    fn diagonal_threshold_refuses_required_row_exchange() {
        for diagonal in [0., 0.0009] {
            let mut a = [
                C64::new(diagonal, 0.),
                C64::new(1., 0.),
                C64::new(1., 0.),
                C64::new(2., 0.),
            ];
            assert!(eliminate(&mut a, 2, 1, 0.001, 1).is_err());
        }
        let mut a = [
            C64::new(0.001, 0.),
            C64::new(1., 0.),
            C64::new(1., 0.),
            C64::new(2., 0.),
        ];
        eliminate(&mut a, 2, 1, 0.001, 1).unwrap();
    }

    #[test]
    fn absent_lift_is_bitwise_eliminate() {
        for (n, width) in [(7, 3), (131, 130), (211, 67)] {
            let original = matrix(n);
            let mut plain = original.clone();
            let mut lifted = original;
            eliminate(&mut plain, n, width, 0.001, 4).unwrap();
            let mut record = Vec::new();
            eliminate_lifted(&mut lifted, n, width, 0.001, 4, None, &mut record).unwrap();
            assert!(record.is_empty());
            assert!(
                plain
                    .iter()
                    .zip(&lifted)
                    .all(|(a, b)| a.re.to_bits() == b.re.to_bits()
                        && a.im.to_bits() == b.im.to_bits())
            );
            // An admissible front never lifts, so a requested lift is bitwise too.
            let mut requested = matrix(n);
            let lift = Lift {
                relative: 0.001,
                floor: 1e-8,
            };
            eliminate_lifted(&mut requested, n, width, 0.001, 4, Some(lift), &mut record).unwrap();
            assert!(record.is_empty());
            assert!(
                plain
                    .iter()
                    .zip(&requested)
                    .all(|(a, b)| a.re.to_bits() == b.re.to_bits()
                        && a.im.to_bits() == b.im.to_bits())
            );
        }
    }

    #[test]
    fn lift_replaces_a_failing_pivot_and_reports_the_change() {
        let lift = Lift {
            relative: 0.001,
            floor: 1e-12,
        };
        // Zero diagonal: lifted to 0.001 * column maximum, real positive.
        let original = [
            C64::new(0., 0.),
            C64::new(1., 0.),
            C64::new(1., 0.),
            C64::new(2., 0.),
        ];
        let mut a = original;
        let mut record = Vec::new();
        eliminate_lifted(&mut a, 2, 1, 0.001, 1, Some(lift), &mut record).unwrap();
        assert_eq!(record, vec![(0, C64::new(0.001, 0.))]);
        assert_eq!(a[0], C64::new(0.001, 0.));
        // L U reproduces the original plus the reported change on the diagonal.
        assert!((a[2] * a[0] - original[2]).norm() < 1e-15);
        assert!((a[3] - (original[3] - a[2] * a[1])).norm() < 1e-12);
        // Small nonzero diagonal: phase kept, magnitude lifted.
        let mut b = [
            C64::new(0., 2e-4),
            C64::new(1., 0.),
            C64::new(1., 0.),
            C64::new(2., 0.),
        ];
        record.clear();
        eliminate_lifted(&mut b, 2, 1, 0.001, 1, Some(lift), &mut record).unwrap();
        assert_eq!(record.len(), 1);
        assert!((b[0] - C64::new(0., 0.001)).norm() < 1e-18);
        // A failing diagonal already above the lift is accepted unchanged.
        let small = Lift {
            relative: 1e-5,
            floor: 0.,
        };
        let mut c = [
            C64::new(5e-4, 0.),
            C64::new(1., 0.),
            C64::new(1., 0.),
            C64::new(2., 0.),
        ];
        record.clear();
        eliminate_lifted(&mut c, 2, 1, 0.001, 1, Some(small), &mut record).unwrap();
        assert!(record.is_empty());
        assert_eq!(c[0], C64::new(5e-4, 0.));
        // Non-finite fronts still refuse.
        let mut d = [
            C64::new(f64::NAN, 0.),
            C64::new(1., 0.),
            C64::new(1., 0.),
            C64::new(2., 0.),
        ];
        assert!(eliminate_lifted(&mut d, 2, 1, 0.001, 1, Some(lift), &mut record).is_err());
    }

    #[test]
    fn fixed_thread_count_front_is_deterministic() {
        let n = 311;
        let original = matrix(n);
        let mut first = original.clone();
        let mut second = original;
        eliminate(&mut first, n, 131, 0.001, 4).unwrap();
        eliminate(&mut second, n, 131, 0.001, 4).unwrap();
        assert!(
            first
                .iter()
                .zip(&second)
                .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits())
        );
    }
}
