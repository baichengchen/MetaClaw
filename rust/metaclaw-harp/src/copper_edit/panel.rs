//! Cache-blocked left-looking complex LU with threshold partial pivoting.
//!
//! A panel shares one symbolic reach and streams each previously computed L
//! column once across several right-hand sides. Pivoting inside the panel is
//! still sequential, with exactly the scalar backend's diagonal preference.
//! Only exact numeric zeros are omitted; no dropping tolerance or static pivot
//! approximation is used. Original row labels remain in L until completion.
//! Dense historical tails use safe nalgebra real GEMM (existing matrixmultiply
//! backend), with deterministic binary64 reassociation and runtime FMA. This
//! changes rounding relative to sparse outer products, never the pivot rule.
use super::super::sparse::cdiv;
use super::{C64, EditError};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

const WIDTH: usize = 128;
const NONE: usize = usize::MAX;
// Construction-only cache, released before the final factor is returned.
const CACHE_VALUES_LIMIT: usize = 256 * 1024 * 1024;

struct HistoricalPanel {
    first: usize,
    pivot_rows: Vec<usize>,
    internal: Vec<C64>,
    tail_rows: Vec<usize>,
    tail_re: Vec<f64>,
    tail_im: Vec<f64>,
}

impl HistoricalPanel {
    fn values(&self) -> usize {
        self.internal.len() + (self.tail_re.len() + self.tail_im.len()) / 2
    }
}

pub(super) struct PanelFactor {
    pub(super) lp: Vec<usize>,
    pub(super) li: Vec<usize>,
    pub(super) lx: Vec<C64>,
    pub(super) up: Vec<usize>,
    pub(super) ui: Vec<usize>,
    pub(super) ux: Vec<C64>,
    pub(super) pinv: Vec<usize>,
}

/// The caller validates the square, finite CSC and column permutation.
#[cfg(test)]
pub(super) fn factorize(
    n: usize,
    colptr: &[usize],
    rowind: &[usize],
    values: &[C64],
    q: &[usize],
    threshold: f64,
) -> Result<PanelFactor, EditError> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(32);
    factorize_with_threads(n, colptr, rowind, values, q, threshold, threads, None, None)
}

/// The explicit worker budget applies both to panel sizing and to updates.
///
/// `cancel` (when given) is read before every column panel (32 or 128
/// columns) and once after the last; once set, the factorization returns the
/// `Cancelled` refusal. `progress` receives `(columns done, n)` after every
/// panel. Neither changes any arithmetic: a completed factorization is bitwise
/// the one computed without them.
#[allow(clippy::too_many_arguments)]
pub(super) fn factorize_with_threads(
    n: usize,
    colptr: &[usize],
    rowind: &[usize],
    values: &[C64],
    q: &[usize],
    threshold: f64,
    threads: usize,
    cancel: Option<&AtomicBool>,
    mut progress: Option<&mut dyn FnMut(usize, usize)>,
) -> Result<PanelFactor, EditError> {
    let check_cancel = || match cancel {
        Some(flag) if flag.load(AtomicOrdering::SeqCst) => Err(super::supernodal::cancelled()),
        _ => Ok(()),
    };
    let threads = threads.max(1);
    let zero = C64::new(0., 0.);
    let mut x = Vec::new();
    let mut f = PanelFactor {
        lp: vec![0; n + 1],
        li: Vec::new(),
        lx: Vec::new(),
        up: vec![0; n + 1],
        ui: Vec::new(),
        ux: Vec::new(),
        pinv: vec![NONE; n],
    };
    let mut mark = vec![NONE; n];
    let mut row_slot = vec![NONE; n];
    let mut reached = Vec::new();
    let mut pending = Vec::new();
    let mut sources = Vec::new();
    let mut historical: Vec<Option<HistoricalPanel>> = Vec::with_capacity(n);
    let mut cached_values = 0usize;
    let mut oldest_cached = 0usize;
    let trace = std::env::var_os("HARP_SPARSE_LU_TRACE").is_some();
    let started = std::time::Instant::now();
    let mut last_trace = started;
    let panel_width = if n >= 50_000 && threads >= 32 {
        WIDTH
    } else {
        32
    };
    let parallel_available = threads >= 8;
    let mut block_mark = vec![NONE; n.div_ceil(panel_width)];

    for first in (0..n).step_by(panel_width) {
        check_cancel()?;
        let width = panel_width.min(n - first);
        reached.clear();
        pending.clear();
        // Close the union of all panel roots under the pre-panel L graph.
        // New L columns contain only rows in this union, so within-panel
        // pivoting cannot introduce a row outside the workspace's live set.
        for &col in &q[first..first + width] {
            for &row in &rowind[colptr[col]..colptr[col + 1]] {
                if mark[row] != first {
                    mark[row] = first;
                    pending.push(row);
                }
            }
        }
        while let Some(row) = pending.pop() {
            reached.push(row);
            let j = f.pinv[row];
            if j != NONE {
                let block_index = j / panel_width;
                let block_first = block_index * panel_width;
                if let Some(block) = historical.get(block_first).and_then(Option::as_ref) {
                    // A cached relaxed supernode is one conservative graph
                    // element. Expand its unique rows once, rather than
                    // reading the same dense L tail for every source column.
                    // Extra source rows have zero RHS; numerical pivoting and
                    // exact-zero omission retain the original equation.
                    if block_mark[block_index] != first {
                        block_mark[block_index] = first;
                        for &next in block.pivot_rows.iter().chain(&block.tail_rows) {
                            if mark[next] != first {
                                mark[next] = first;
                                pending.push(next);
                            }
                        }
                    }
                } else {
                    // Evicted and sparse panels retain their exact CSC reach.
                    for &next in &f.li[f.lp[j] + 1..f.lp[j + 1]] {
                        if mark[next] != first {
                            mark[next] = first;
                            pending.push(next);
                        }
                    }
                }
            }
        }
        let workspace_len = reached
            .len()
            .checked_mul(WIDTH)
            .ok_or_else(|| EditError::value("sparse LU panel workspace dimension overflow"))?;
        if workspace_len > x.len() {
            x.try_reserve_exact(workspace_len - x.len())
                .map_err(|_| EditError::value("sparse LU panel workspace allocation failed"))?;
        }
        x.resize(workspace_len, zero);
        x.fill(zero);
        for (slot, &row) in reached.iter().enumerate() {
            row_slot[row] = slot;
        }
        sources.clear();
        for &row in &reached {
            if f.pinv[row] != NONE {
                sources.push((f.pinv[row], row));
            }
        }
        // The L columns form a DAG. Pivot order is a deterministic topological
        // order, and each target entry receives updates in this fixed order.
        sources.sort_unstable();
        for (lane, &col) in q[first..first + width].iter().enumerate() {
            for p in colptr[col]..colptr[col + 1] {
                x[row_slot[rowind[p]] * WIDTH + lane] = values[p];
            }
        }
        let prior_entries = sources.iter().fold(0usize, |total, &(j, _)| {
            total.saturating_add(f.lp[j + 1] - f.lp[j] - 1)
        });
        let parallel = parallel_available
            && n >= 50_000
            && width >= 8
            && prior_entries.saturating_mul(width) >= 32_000_000;
        apply_previous_columns_with_threads(
            &mut x,
            width,
            &sources,
            &row_slot,
            &f,
            &historical,
            parallel,
            threads,
        );
        let mut source = [zero; WIDTH];
        // Each new pivot updates all remaining panel lanes. Keeping these
        // dense lanes contiguous is the numeric optimization; the pivot rule
        // and the arithmetic precision remain those of the scalar LU.
        for lane in 0..width {
            let k = first + lane;
            f.lp[k] = f.li.len();
            f.up[k] = f.ui.len();
            let mut ipiv = NONE;
            let mut best = -1.;
            for (slot, &row) in reached.iter().enumerate() {
                if f.pinv[row] == NONE {
                    let magnitude = x[slot * WIDTH + lane].norm();
                    if magnitude > best || (magnitude == best && row < ipiv) {
                        best = magnitude;
                        ipiv = row;
                    }
                }
            }
            if ipiv == NONE || best <= 0. {
                return Err(EditError::arithmetic(format!(
                    "sparse LU: structurally or numerically singular operator at column {k}"
                )));
            }
            let diagonal = q[k];
            if f.pinv[diagonal] == NONE
                && mark[diagonal] == first
                && x[row_slot[diagonal] * WIDTH + lane].norm() >= threshold * best
            {
                ipiv = diagonal;
            }
            let pivot_slot = row_slot[ipiv];
            let pivot = x[pivot_slot * WIDTH + lane];
            for (slot, &row) in reached.iter().enumerate() {
                let j = f.pinv[row];
                let value = x[slot * WIDTH + lane];
                if j != NONE && value != zero {
                    f.ui.push(j);
                    f.ux.push(value);
                }
            }
            f.ui.push(k);
            f.ux.push(pivot);
            f.pinv[ipiv] = k;
            f.li.push(ipiv);
            f.lx.push(C64::new(1., 0.));
            source[..width].copy_from_slice(&x[pivot_slot * WIDTH..pivot_slot * WIDTH + width]);
            for (slot, &row) in reached.iter().enumerate() {
                if f.pinv[row] != NONE {
                    continue;
                }
                let value = x[slot * WIDTH + lane];
                if value == zero {
                    continue;
                }
                let multiplier = cdiv(value, pivot);
                f.li.push(row);
                f.lx.push(multiplier);
                let begin = slot * WIDTH + lane + 1;
                subtract_outer(
                    &mut x[begin..slot * WIDTH + width],
                    &source[lane + 1..width],
                    multiplier,
                );
            }
            f.lp[k + 1] = f.li.len();
            f.up[k + 1] = f.ui.len();
        }
        let block = cache_panel(&f, first, width, &mut row_slot);
        if let Some(block) = &block {
            while cached_values.saturating_add(block.values()) > CACHE_VALUES_LIMIT
                && oldest_cached < historical.len()
            {
                if let Some(old) = historical[oldest_cached].take() {
                    cached_values -= old.values();
                }
                oldest_cached += 1;
            }
            cached_values += block.values();
        }
        // Index by starting column: both 32- and 128-column panels can share
        // the update kernel without assumptions about a fixed panel width.
        historical.resize_with(first, || None);
        historical.push(block);
        if trace && last_trace.elapsed().as_secs_f64() >= 5. {
            eprintln!(
                "[sparse-lu] numeric columns={}/{} factor_nnz={} cached_l_values={} elapsed_s={:.3}",
                first + width,
                n,
                f.lx.len() + f.ux.len(),
                cached_values,
                started.elapsed().as_secs_f64()
            );
            last_trace = std::time::Instant::now();
        }
        if let Some(callback) = progress.as_mut() {
            callback(first + width, n);
        }
    }
    check_cancel()?;
    for row in &mut f.li {
        *row = f.pinv[*row];
    }
    Ok(f)
}

/// A relaxed supernode is useful only when its lower tail is mostly dense.
/// The original sparse columns remain authoritative; this temporary row-major
/// copy permits all source-column updates to one target row while it is hot.
fn cache_panel(
    f: &PanelFactor,
    first: usize,
    width: usize,
    row_slot: &mut [usize],
) -> Option<HistoricalPanel> {
    let mut tail_rows = Vec::new();
    let mut tail_entries = 0usize;
    for col in first..first + width {
        for &row in &f.li[f.lp[col] + 1..f.lp[col + 1]] {
            if f.pinv[row] == NONE {
                tail_rows.push(row);
                tail_entries += 1;
            }
        }
    }
    tail_rows.sort_unstable();
    tail_rows.dedup();
    let entries = tail_rows.len().checked_mul(width)?;
    // Avoid duplicating sparse tails or allocating a single enormous block.
    if entries == 0 || entries > 16 * 1024 * 1024 || tail_entries * 3 < entries * 2 {
        return None;
    }
    let zero = C64::new(0., 0.);
    let mut tail_re = Vec::new();
    let mut tail_im = Vec::new();
    tail_re.try_reserve_exact(entries).ok()?;
    tail_im.try_reserve_exact(entries).ok()?;
    tail_re.resize(entries, 0.);
    tail_im.resize(entries, 0.);
    let mut internal = vec![zero; width * width];
    for (slot, &row) in tail_rows.iter().enumerate() {
        row_slot[row] = slot;
    }
    let mut pivot_rows = Vec::with_capacity(width);
    for lane in 0..width {
        let col = first + lane;
        pivot_rows.push(f.li[f.lp[col]]);
        for p in f.lp[col] + 1..f.lp[col + 1] {
            let row = f.li[p];
            if f.pinv[row] == NONE {
                tail_re[row_slot[row] * width + lane] = f.lx[p].re;
                tail_im[row_slot[row] * width + lane] = f.lx[p].im;
            } else {
                internal[(f.pinv[row] - first) * width + lane] = f.lx[p];
            }
        }
    }
    Some(HistoricalPanel {
        first,
        pivot_rows,
        internal,
        tail_rows,
        tail_re,
        tail_im,
    })
}

/// Only the pre-panel triangular updates have independent right-hand sides.
/// Large panels split those lanes into owned four-lane workspaces. Each
/// lane still applies L columns in the same fixed order as the serial path;
/// pivoting and all within-panel updates remain sequential after the join.
#[cfg(test)]
fn apply_previous_columns(
    x: &mut [C64],
    width: usize,
    sources: &[(usize, usize)],
    row_slot: &[usize],
    f: &PanelFactor,
    historical: &[Option<HistoricalPanel>],
    parallel: bool,
) {
    apply_previous_columns_with_threads(x, width, sources, row_slot, f, historical, parallel, 32);
}

fn apply_previous_columns_with_threads(
    x: &mut [C64],
    width: usize,
    sources: &[(usize, usize)],
    row_slot: &[usize],
    f: &PanelFactor,
    historical: &[Option<HistoricalPanel>],
    parallel: bool,
    threads: usize,
) {
    let zero = C64::new(0., 0.);
    if !parallel || width == 0 {
        update_lanes(x, WIDTH, width, sources, row_slot, f, historical);
        return;
    }
    const LANES: usize = 4;
    let rows = x.len() / WIDTH;
    let mut groups: Vec<Vec<C64>> = (0..width.div_ceil(LANES))
        .map(|_| vec![zero; rows * LANES])
        .collect();
    for (group, buffer) in groups.iter_mut().enumerate() {
        let lane = group * LANES;
        let lanes = LANES.min(width - lane);
        for (target, source) in buffer.chunks_exact_mut(LANES).zip(x.chunks_exact(WIDTH)) {
            target[..lanes].copy_from_slice(&source[lane..lane + lanes]);
        }
    }
    let workers = threads.max(1).min(groups.len());
    let groups_per_worker = groups.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for (chunk, buffers) in groups.chunks_mut(groups_per_worker).enumerate() {
            scope.spawn(move || {
                for (offset, buffer) in buffers.iter_mut().enumerate() {
                    let group = chunk * groups_per_worker + offset;
                    let lanes = LANES.min(width - group * LANES);
                    update_lanes(buffer, LANES, lanes, sources, row_slot, f, historical);
                }
            });
        }
    });
    for (group, buffer) in groups.iter().enumerate() {
        let lane = group * LANES;
        let lanes = LANES.min(width - lane);
        for (target, source) in x.chunks_exact_mut(WIDTH).zip(buffer.chunks_exact(LANES)) {
            target[lane..lane + lanes].copy_from_slice(&source[..lanes]);
        }
    }
}

fn update_lanes(
    x: &mut [C64],
    stride: usize,
    lanes: usize,
    sources: &[(usize, usize)],
    row_slot: &[usize],
    f: &PanelFactor,
    historical: &[Option<HistoricalPanel>],
) {
    let zero = C64::new(0., 0.);
    let mut source = [zero; WIDTH];
    let mut block_sources = [zero; WIDTH * WIDTH];
    let mut gemm_scratch = GemmScratch::default();
    let mut head = 0;
    while head < sources.len() {
        let (j, row) = sources[head];
        let block = historical.get(j).and_then(Option::as_ref);
        if let Some(block) = block.filter(|block| {
            j == block.first
                && sources.len() - head >= block.pivot_rows.len()
                && sources[head..head + block.pivot_rows.len()]
                    .iter()
                    .enumerate()
                    .all(|(lane, &(col, _))| col == block.first + lane)
        }) {
            let count = block.pivot_rows.len();
            // Solve the supernode's internal unit-lower block first. These
            // rows depend only on earlier rows of this block, never its tail.
            for col in 0..count {
                let begin = row_slot[block.pivot_rows[col]] * stride;
                let source_begin = col * WIDTH;
                block_sources[source_begin..source_begin + lanes]
                    .copy_from_slice(&x[begin..begin + lanes]);
                let source = &block_sources[source_begin..source_begin + lanes];
                for row in col + 1..count {
                    let multiplier = block.internal[row * count + col];
                    if multiplier != zero {
                        let begin = row_slot[block.pivot_rows[row]] * stride;
                        subtract_outer(&mut x[begin..begin + lanes], source, multiplier);
                    }
                }
            }
            // Complete source reach implies closure over every cached tail
            // row. A partial source block takes the sparse fallback below,
            // so an unreachable row's stale slot is never dereferenced.
            if count > 5 && block.tail_rows.len() > 5 {
                gemm_tail(
                    block,
                    &block_sources,
                    x,
                    stride,
                    lanes,
                    row_slot,
                    &mut gemm_scratch,
                );
            } else {
                for (tail, &row) in block.tail_rows.iter().enumerate() {
                    let begin = row_slot[row] * stride;
                    let target = &mut x[begin..begin + lanes];
                    for col in 0..count {
                        let multiplier = C64::new(
                            block.tail_re[tail * count + col],
                            block.tail_im[tail * count + col],
                        );
                        if multiplier != zero {
                            let begin = col * WIDTH;
                            subtract_outer(
                                target,
                                &block_sources[begin..begin + lanes],
                                multiplier,
                            );
                        }
                    }
                }
            }
            head += count;
            continue;
        }
        let begin = row_slot[row] * stride;
        source[..lanes].copy_from_slice(&x[begin..begin + lanes]);
        if source[..lanes].iter().any(|&v| v != zero) {
            for p in f.lp[j] + 1..f.lp[j + 1] {
                let begin = row_slot[f.li[p]] * stride;
                subtract_outer(&mut x[begin..begin + lanes], &source[..lanes], f.lx[p]);
            }
        }
        head += 1;
    }
}

#[derive(Default)]
struct GemmScratch {
    rhs: Vec<f64>,
    real_product: Vec<f64>,
    imag_product: Vec<f64>,
}

/// Two augmented real products evaluate the four products of complex GEMM.
/// Four RHS lanes are packed as [Re(B) | Im(B)], giving eight output columns:
/// nalgebra's optimized real GEMM requires every matrix dimension to exceed 5.
/// Fixed four-lane groups give identical GEMM shapes in serial and parallel.
fn gemm_tail(
    block: &HistoricalPanel,
    source: &[C64],
    x: &mut [C64],
    stride: usize,
    lanes: usize,
    row_slot: &[usize],
    scratch: &mut GemmScratch,
) {
    const GROUP: usize = 4;
    let count = block.pivot_rows.len();
    let rows = block.tail_rows.len();
    scratch.rhs.resize(count * GROUP * 2, 0.);
    scratch.real_product.resize(rows * GROUP * 2, 0.);
    scratch.imag_product.resize(rows * GROUP * 2, 0.);
    let real = nalgebra::MatrixView::<
        f64,
        nalgebra::Dyn,
        nalgebra::Dyn,
        nalgebra::Dyn,
        nalgebra::Dyn,
    >::from_slice_with_strides(&block.tail_re, rows, count, count, 1);
    let imag = nalgebra::MatrixView::<
        f64,
        nalgebra::Dyn,
        nalgebra::Dyn,
        nalgebra::Dyn,
        nalgebra::Dyn,
    >::from_slice_with_strides(&block.tail_im, rows, count, count, 1);
    for first_lane in (0..lanes).step_by(GROUP) {
        let group_lanes = GROUP.min(lanes - first_lane);
        scratch.rhs.fill(0.);
        for lane in 0..group_lanes {
            for col in 0..count {
                let value = source[col * WIDTH + first_lane + lane];
                scratch.rhs[lane * count + col] = value.re;
                scratch.rhs[(lane + GROUP) * count + col] = value.im;
            }
        }
        let rhs = nalgebra::DMatrixView::from_slice(&scratch.rhs, count, GROUP * 2);
        nalgebra::DMatrixViewMut::from_slice(&mut scratch.real_product, rows, GROUP * 2)
            .gemm(1., &real, &rhs, 0.);
        nalgebra::DMatrixViewMut::from_slice(&mut scratch.imag_product, rows, GROUP * 2)
            .gemm(1., &imag, &rhs, 0.);
        for (tail, &row) in block.tail_rows.iter().enumerate() {
            let begin = row_slot[row] * stride + first_lane;
            for lane in 0..group_lanes {
                x[begin + lane].re -= scratch.real_product[lane * rows + tail]
                    - scratch.imag_product[(lane + GROUP) * rows + tail];
                x[begin + lane].im -= scratch.real_product[(lane + GROUP) * rows + tail]
                    + scratch.imag_product[lane * rows + tail];
            }
        }
    }
}

#[inline]
fn subtract_outer(target: &mut [C64], source: &[C64], multiplier: C64) {
    for (value, &right) in target.iter_mut().zip(source) {
        *value -= multiplier * right;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reconstruction_error(a: &[C64], n: usize, q: &[usize], threshold: f64) -> f64 {
        let mut colptr = vec![0];
        let mut rowind = Vec::new();
        let mut values = Vec::new();
        for col in 0..n {
            for row in 0..n {
                if a[row * n + col] != C64::new(0., 0.) {
                    rowind.push(row);
                    values.push(a[row * n + col]);
                }
            }
            colptr.push(rowind.len());
        }
        let f = factorize(n, &colptr, &rowind, &values, q, threshold).unwrap();
        let mut lu = vec![C64::new(0., 0.); n * n];
        for col in 0..n {
            for up in f.up[col]..f.up[col + 1] {
                let j = f.ui[up];
                for lp in f.lp[j]..f.lp[j + 1] {
                    lu[f.li[lp] * n + col] += f.lx[lp] * f.ux[up];
                }
            }
        }
        let mut error: f64 = 0.;
        for row in 0..n {
            for col in 0..n {
                error = error.max((lu[f.pinv[row] * n + col] - a[row * n + q[col]]).norm());
            }
        }
        error
    }

    #[test]
    fn panels_reconstruct_with_complex_fill_and_row_pivots() {
        for n in [1, 7, 31, 32, 33, 73] {
            let mut a = vec![C64::new(0., 0.); n * n];
            for row in 0..n {
                a[row * n + row] = C64::new(5., 0.3);
                for col in 0..n {
                    if row != col && (row * 13 + col * 7) % 17 < 2 {
                        a[row * n + col] = C64::new(
                            ((row + col) % 9) as f64 * 0.02,
                            ((row * 3 + col) % 7) as f64 * -0.01,
                        );
                    }
                }
            }
            if n > 1 {
                for col in 0..n {
                    a.swap(col, (n - 1) * n + col);
                }
            }
            let q: Vec<_> = (0..n).rev().collect();
            for threshold in [0.001, 1.] {
                let error = reconstruction_error(&a, n, &q, threshold);
                assert!(
                    error <= 5e-12,
                    "n={n} threshold={threshold} error={error:e}"
                );
            }
        }
    }

    #[test]
    fn panel_singular_operator_is_refused() {
        let result = factorize(
            2,
            &[0, 1, 2],
            &[0, 0],
            &[C64::new(1., 0.), C64::new(2., 0.)],
            &[0, 1],
            0.001,
        );
        assert!(result.is_err());
    }

    #[test]
    fn relaxed_reach_preserves_partial_historical_panel_equation() {
        // The leading panel has a dense lower border but no internal fill.
        // Column32 initially reaches only pivot0 from that panel. Coalescing
        // its graph element adds pivots1..31, whose RHS entries remain zero.
        let n = 96;
        let mut a = vec![C64::new(0., 0.); n * n];
        for row in 0..n {
            a[row * n + row] = C64::new(4., 0.2);
        }
        for row in 64..n {
            for col in 0..64 {
                a[row * n + col] = C64::new((row + col + 1) as f64 * 0.0001, -0.002);
                a[col * n + row] = C64::new(-0.003, (row + col + 1) as f64 * 0.0001);
            }
        }
        a[32] = C64::new(0.3, -0.2);
        for q in [(0..n).collect::<Vec<_>>(), (0..n).rev().collect()] {
            let error = reconstruction_error(&a, n, &q, 0.001);
            assert!(
                error <= 5e-12,
                "relaxed reach reconstruction error {error:e}"
            );
        }
    }

    #[test]
    fn sparse_uncoalesced_reach_preserves_equation() {
        let n = 99;
        let mut a = vec![C64::new(0., 0.); n * n];
        for row in 0..n {
            a[row * n + row] = C64::new(4., 0.2);
            if row + 1 < n {
                a[row * n + row + 1] = C64::new(0.3, -0.1);
                a[(row + 1) * n + row] = C64::new(-0.2, 0.1);
            }
        }
        let q: Vec<_> = (0..n).collect();
        let error = reconstruction_error(&a, n, &q, 0.001);
        assert!(
            error <= 5e-12,
            "sparse reach reconstruction error {error:e}"
        );
    }

    #[test]
    fn parallel_panel_updates_match_serial_bits() {
        let rows = 7;
        let row_slot = [3, 6, 1, 0, 5, 2, 4];
        let mut f = PanelFactor {
            lp: vec![0],
            li: Vec::new(),
            lx: Vec::new(),
            up: Vec::new(),
            ui: Vec::new(),
            ux: Vec::new(),
            pinv: Vec::new(),
        };
        for col in 0..rows {
            for row in col..rows {
                f.li.push(row);
                f.lx.push(C64::new(
                    (row + col + 1) as f64 * 0.1,
                    (row * 2 + col + 1) as f64 * -0.01,
                ));
            }
            f.lp.push(f.li.len());
        }
        let sources: Vec<_> = (0..rows).map(|j| (j, j)).collect();
        for width in [1, 4, 7, 13, 32, 128] {
            let initial: Vec<_> = (0..rows * WIDTH)
                .map(|i| C64::new((i + 1) as f64 * 0.02, (i % 17) as f64 * -0.03))
                .collect();
            let mut serial = initial.clone();
            apply_previous_columns(&mut serial, width, &sources, &row_slot, &f, &[], false);
            for threads in [1, 2, 3, 8, 32] {
                let mut parallel = initial.clone();
                apply_previous_columns_with_threads(
                    &mut parallel,
                    width,
                    &sources,
                    &row_slot,
                    &f,
                    &[],
                    true,
                    threads,
                );
                assert!(
                    serial.iter().zip(parallel).all(|(a, b)| {
                        a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()
                    }),
                    "width={width} threads={threads}"
                );
            }
        }
    }

    #[test]
    fn cached_dense_panel_matches_sparse_update_bits() {
        let rows = WIDTH + 9;
        let row_slot: Vec<_> = (0..rows).rev().collect();
        let mut f = PanelFactor {
            lp: vec![0],
            li: Vec::new(),
            lx: Vec::new(),
            up: Vec::new(),
            ui: Vec::new(),
            ux: Vec::new(),
            pinv: (0..rows)
                .map(|row| if row < WIDTH { row } else { NONE })
                .collect(),
        };
        for col in 0..WIDTH {
            for row in col..rows {
                f.li.push(row);
                f.lx.push(C64::new(
                    (row + col + 1) as f64 * 0.002,
                    (row * 2 + col + 1) as f64 * -0.001,
                ));
            }
            f.lp.push(f.li.len());
        }
        let mut scratch = vec![NONE; rows];
        let historical = vec![Some(cache_panel(&f, 0, WIDTH, &mut scratch).unwrap())];
        for width in [7, 32, 128] {
            for partial in [false, true] {
                let sources: Vec<_> = (0..WIDTH)
                    .filter(|&j| !partial || j != 17)
                    .map(|j| (j, j))
                    .collect();
                let initial: Vec<_> = (0..rows * WIDTH)
                    .map(|i| C64::new((i + 1) as f64 * 0.02, (i % 17) as f64 * -0.03))
                    .collect();
                let mut scalar = initial.clone();
                apply_previous_columns(&mut scalar, width, &sources, &row_slot, &f, &[], false);
                let bound = 1e-12 * scalar.iter().map(|v| v.norm()).fold(1., f64::max);
                let mut serial_blocked = None;
                for parallel in [false, true] {
                    let mut blocked = initial.clone();
                    apply_previous_columns(
                        &mut blocked,
                        width,
                        &sources,
                        &row_slot,
                        &f,
                        &historical,
                        parallel,
                    );
                    let error = scalar
                        .iter()
                        .zip(&blocked)
                        .map(|(a, b)| (*a - *b).norm())
                        .fold(0., f64::max);
                    assert!(
                        error <= bound,
                        "cached GEMM error {error:e} exceeds {bound:e}"
                    );
                    if let Some(serial) = &serial_blocked {
                        let serial: &Vec<C64> = serial;
                        assert!(serial.iter().zip(&blocked).all(|(a, b)| {
                            a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()
                        }));
                    } else {
                        serial_blocked = Some(blocked);
                    }
                }
            }
        }
    }
}
