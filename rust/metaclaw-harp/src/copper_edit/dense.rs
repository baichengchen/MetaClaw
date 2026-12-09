//! Dense union-sized complex algebra: partial-pivot LU, transposed solves and
//! LAPACK's Hager/Higham 1-norm reciprocal condition estimate (zgecon/zlacn2).
//!
//! [`lu_factor`] and [`lu_factor_threads`] are a blocked right-looking LU:
//! column panels with one-panel look-ahead, optionally on worker threads. They
//! perform exactly the floating-point operations of the unblocked reference
//! [`lu_factor_unblocked`], with every entry's operations in the reference's
//! order: the same pivot search, swaps and multipliers, and each update
//! `a[i][j] -= l * u` in increasing elimination step, including the
//! reference's skip of a zero multiplier and of an exactly singular step. Only
//! operations on different entries are reordered, so the factors, pivots and
//! singular flag are bitwise those of the reference for every panel width and
//! thread count (a NaN payload may differ; NaN stays NaN). The parallel O(n^2)
//! helpers ([`DMat::principal`], [`DMat::norm1_threads`],
//! [`DMat::matvec_threads`]) keep each row's or column's summation order and
//! are bitwise equal to their one-thread forms in the same way.
//!
//! LAPACK's blocked/recursive zgetrf orders its updates differently, so the
//! factors agree with SciPy to roundoff, not bitwise; the condition estimate
//! follows the same estimator iteration and therefore agrees to roundoff
//! unless the estimator takes a different branch on a near tie.
use super::C64;
use super::sparse::{cdiv, norm2};

const TINY: f64 = f64::MIN_POSITIVE;

/// Column-panel width of the blocked LU.
pub const LU_PANEL: usize = 32;
/// Rows per cache chunk of a trailing update; the panel's chunk stays in L2.
const LU_ROW_CHUNK: usize = 512;
/// Orders below this run the unblocked loop directly (the same arithmetic).
const LU_BLOCKED_MIN: usize = 2 * LU_PANEL;
/// Orders below this factor on one thread.
const LU_PARALLEL_MIN: usize = 192;
/// Matrices with fewer entries keep the O(n^2) helpers on the calling thread.
const PARALLEL_ENTRIES_MIN: usize = 1 << 16;

/// Contiguous ranges splitting `len` items into at most `parts` near-equal parts.
fn ranges(len: usize, parts: usize) -> Vec<(usize, usize)> {
    let parts = parts.clamp(1, len.max(1));
    (0..parts)
        .map(|p| (p * len / parts, (p + 1) * len / parts))
        .collect()
}

/// Row-major dense complex matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct DMat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<C64>,
}

impl DMat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![C64::new(0., 0.); rows * cols],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = C64::new(1., 0.);
        }
        m
    }

    pub fn from_rows(rows: usize, cols: usize, data: Vec<C64>) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self { rows, cols, data }
    }

    #[inline(always)]
    pub fn at(&self, i: usize, j: usize) -> C64 {
        self.data[i * self.cols + j]
    }

    #[inline(always)]
    pub fn at_mut(&mut self, i: usize, j: usize) -> &mut C64 {
        &mut self.data[i * self.cols + j]
    }

    pub fn row(&self, i: usize) -> &[C64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    pub fn transpose(&self) -> Self {
        let mut t = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                t.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        t
    }

    pub fn conj_transpose(&self) -> Self {
        let mut t = self.transpose();
        for v in &mut t.data {
            *v = v.conj();
        }
        t
    }

    pub fn matvec(&self, x: &[C64]) -> Vec<C64> {
        self.matvec_threads(x, 1)
    }

    /// [`Self::matvec`] with the rows split over up to `threads` threads;
    /// each row's sum keeps its column order, so the result is bitwise the same.
    pub fn matvec_threads(&self, x: &[C64], threads: usize) -> Vec<C64> {
        assert_eq!(x.len(), self.cols);
        let mut out = vec![C64::new(0., 0.); self.rows];
        let rows_into = |start: usize, out: &mut [C64]| {
            for (r, o) in out.iter_mut().enumerate() {
                let mut s = C64::new(0., 0.);
                for (a, b) in self.row(start + r).iter().zip(x) {
                    s += a * b;
                }
                *o = s;
            }
        };
        let threads = if self.rows * self.cols < PARALLEL_ENTRIES_MIN {
            1
        } else {
            threads
        };
        let parts = ranges(self.rows, threads);
        if parts.len() == 1 {
            rows_into(0, &mut out);
        } else {
            std::thread::scope(|scope| {
                let mut rest = out.as_mut_slice();
                for &(start, stop) in &parts {
                    let (mine, tail) = rest.split_at_mut(stop - start);
                    rest = tail;
                    let rows_into = &rows_into;
                    scope.spawn(move || rows_into(start, mine));
                }
            });
        }
        out
    }

    pub fn matmul(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows);
        let mut out = Self::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                if a == C64::new(0., 0.) {
                    continue;
                }
                let brow = &other.data[k * other.cols..(k + 1) * other.cols];
                let orow = &mut out.data[i * other.cols..(i + 1) * other.cols];
                for (o, b) in orow.iter_mut().zip(brow) {
                    *o += a * b;
                }
            }
        }
        out
    }

    pub fn sub(&self, other: &Self) -> Self {
        assert!(self.rows == other.rows && self.cols == other.cols);
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a - b)
                .collect(),
        }
    }

    /// Frobenius norm (NumPy `norm(M)`).
    pub fn frobenius(&self) -> f64 {
        norm2(&self.data)
    }

    /// Maximum absolute column sum (NumPy `norm(M, 1)`).
    pub fn norm1(&self) -> f64 {
        self.norm1_threads(1)
    }

    /// [`Self::norm1`] with the columns split over up to `threads` threads.
    /// Each column sum adds its rows in row order, so the value is bitwise
    /// the same for every thread count.
    pub fn norm1_threads(&self, threads: usize) -> f64 {
        let mut sums = vec![0.; self.cols];
        let column_sums = |start: usize, sums: &mut [f64]| {
            for i in 0..self.rows {
                let row = &self.row(i)[start..start + sums.len()];
                for (s, v) in sums.iter_mut().zip(row) {
                    *s += v.norm();
                }
            }
        };
        let threads = if self.rows * self.cols < PARALLEL_ENTRIES_MIN {
            1
        } else {
            threads
        };
        let parts = ranges(self.cols, threads);
        if parts.len() == 1 {
            column_sums(0, &mut sums);
        } else {
            std::thread::scope(|scope| {
                let mut rest = sums.as_mut_slice();
                for &(start, stop) in &parts {
                    let (mine, tail) = rest.split_at_mut(stop - start);
                    rest = tail;
                    let column_sums = &column_sums;
                    scope.spawn(move || column_sums(start, mine));
                }
            });
        }
        let mut best: f64 = 0.;
        for s in sums {
            if s > best || s.is_nan() {
                best = s;
            }
        }
        best
    }

    /// The principal submatrix `M[index, index]`, its rows gathered on up to
    /// `threads` threads.
    pub fn principal(&self, index: &[usize], threads: usize) -> DMat {
        let k = index.len();
        let mut out = DMat::zeros(k, k);
        if k == 0 {
            return out;
        }
        let gather = |start: usize, rows: &mut [C64]| {
            for (r, row) in rows.chunks_exact_mut(k).enumerate() {
                let source = self.row(index[start + r]);
                for (o, &j) in row.iter_mut().zip(index) {
                    *o = source[j];
                }
            }
        };
        let threads = if k * k < PARALLEL_ENTRIES_MIN {
            1
        } else {
            threads
        };
        let parts = ranges(k, threads);
        if parts.len() == 1 {
            gather(0, &mut out.data);
        } else {
            std::thread::scope(|scope| {
                let mut rest = out.data.as_mut_slice();
                for &(start, stop) in &parts {
                    let (mine, tail) = rest.split_at_mut((stop - start) * k);
                    rest = tail;
                    let gather = &gather;
                    scope.spawn(move || gather(start, mine));
                }
            });
        }
        out
    }

    pub fn all_finite(&self) -> bool {
        self.data
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
    }

    pub fn diagonal(&self) -> Vec<C64> {
        (0..self.rows.min(self.cols))
            .map(|i| self.at(i, i))
            .collect()
    }

    /// Columns `[start, stop)` as a new matrix.
    pub fn columns(&self, start: usize, stop: usize) -> Self {
        let mut out = Self::zeros(self.rows, stop - start);
        for i in 0..self.rows {
            out.data[i * (stop - start)..(i + 1) * (stop - start)]
                .copy_from_slice(&self.data[i * self.cols + start..i * self.cols + stop]);
        }
        out
    }
}

/// I + diag(d) M as one fresh matrix.
pub fn shifted(d: &[C64], m: &DMat) -> DMat {
    let mut out = m.clone();
    for i in 0..m.rows {
        for j in 0..m.cols {
            out.data[i * m.cols + j] = d[i] * m.data[i * m.cols + j];
        }
        out.data[i * m.cols + i] += C64::new(1., 0.);
    }
    out
}

/// I + M diag(d) as one fresh matrix.
pub fn column_shifted(m: &DMat, d: &[C64]) -> DMat {
    let mut out = m.clone();
    for i in 0..m.rows {
        for j in 0..m.cols {
            out.data[i * m.cols + j] = m.data[i * m.cols + j] * d[j];
        }
        out.data[i * m.cols + i] += C64::new(1., 0.);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trans {
    N,
    T,
    H,
}

/// Packed LU with row pivots: P M = L U, L unit lower.
#[derive(Clone, Debug)]
pub struct DenseLu {
    pub lu: DMat,
    /// piv[k] = row exchanged with row k at step k (LAPACK convention, 0-based).
    pub piv: Vec<usize>,
    pub singular: bool,
}

#[inline(always)]
fn cabs1(z: C64) -> f64 {
    z.re.abs() + z.im.abs()
}

/// Blocked partial-pivot LU on the calling thread; bitwise the factors of
/// [`lu_factor_unblocked`] (module notes).
pub fn lu_factor(m: &DMat) -> DenseLu {
    lu_factor_threads(m, 1)
}

/// Blocked partial-pivot LU on up to `threads` threads (the calling thread
/// included). The factors, pivots and singular flag are bitwise those of
/// [`lu_factor_unblocked`] for every thread count; only the time changes.
pub fn lu_factor_threads(m: &DMat, threads: usize) -> DenseLu {
    assert_eq!(m.rows, m.cols);
    if m.rows < LU_BLOCKED_MIN {
        return lu_factor_unblocked(m);
    }
    let threads = if m.rows < LU_PARALLEL_MIN { 1 } else { threads };
    blocked::factor(m, threads, LU_PANEL, LU_ROW_CHUNK)
}

/// Unblocked right-looking partial-pivot LU with LAPACK's |re|+|im| pivot
/// rule: the original single-threaded loop, kept as the parity reference.
pub fn lu_factor_unblocked(m: &DMat) -> DenseLu {
    assert_eq!(m.rows, m.cols);
    let n = m.rows;
    let mut lu = m.clone();
    let mut piv = vec![0usize; n];
    let mut singular = false;
    for k in 0..n {
        let mut p = k;
        let mut best = cabs1(lu.at(k, k));
        for i in k + 1..n {
            let v = cabs1(lu.at(i, k));
            if v > best {
                best = v;
                p = i;
            }
        }
        piv[k] = p;
        if lu.at(p, k) == C64::new(0., 0.) {
            singular = true;
            continue;
        }
        if p != k {
            for j in 0..n {
                lu.data.swap(k * n + j, p * n + j);
            }
        }
        let pivot = lu.at(k, k);
        // zgetf2 scales by the reciprocal when |pivot| >= sfmin.
        let recip = cdiv(C64::new(1., 0.), pivot);
        for i in k + 1..n {
            let l = if pivot.norm() >= TINY {
                lu.at(i, k) * recip
            } else {
                cdiv(lu.at(i, k), pivot)
            };
            *lu.at_mut(i, k) = l;
            if l == C64::new(0., 0.) {
                continue;
            }
            for j in k + 1..n {
                let u = lu.data[k * n + j];
                lu.data[i * n + j] -= l * u;
            }
        }
    }
    DenseLu { lu, piv, singular }
}

/// Column-panel LU with one-panel look-ahead over split column-major storage.
///
/// Panel `p` holds columns `p * width ..` and belongs to worker `p % workers`.
/// Its owner factors it exactly as the reference's steps do on those columns
/// (pivot search, swap, scale, rank-one updates restricted to the panel) and
/// shares the multiplier columns, pivots and step kinds on a board. Each
/// worker then applies the panel's swaps to its own columns and subtracts
/// `l * u` from them step by step: row `k` of a column is final before step
/// `k` uses it, and every entry receives the reference's updates in the
/// reference's order. The owner of panel `p + 1` updates and factors it before
/// its other columns (look-ahead), so the next panel is ready early.
///
/// Layout only (no arithmetic depends on it): a worker keeps all its columns
/// in one buffer, each as `[re | im]` with a leading dimension of half a page
/// modulo 4 KiB, and copies each shared panel into its own buffer at an
/// offset that keeps the four streams of the update kernel (column real and
/// imaginary parts, multiplier real and imaginary parts) 1 KiB apart modulo
/// 4 KiB. Streams that agree in their low 12 address bits suffer
/// store-to-load "4K aliasing" stalls on x86.
mod blocked {
    use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

    use super::{C64, DMat, DenseLu, PARALLEL_ENTRIES_MIN, TINY, cdiv, ranges};

    const PAGE: usize = 4096;
    const PER_PAGE: usize = PAGE / std::mem::size_of::<f64>();

    /// Smallest leading dimension >= `rows` congruent to half a page modulo a page
    /// (in f64 values): an `[re | im]` column then puts its imaginary half 2 KiB
    /// after its real half modulo 4 KiB, and columns `2 * ld` apart start at the
    /// same page offset.
    fn leading(rows: usize) -> usize {
        rows + (PER_PAGE / 2 + PER_PAGE - rows % PER_PAGE) % PER_PAGE
    }

    /// Page offset of a slice's first value.
    fn page_offset(values: &[f64]) -> usize {
        values.as_ptr() as usize % PAGE
    }

    /// How one step's multipliers enter the updates.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Step {
        /// Exactly singular step, or every multiplier exactly zero: no update.
        Skip,
        /// No exact zero multiplier: every row below the step is updated.
        Dense,
        /// Some multipliers exactly zero: their rows are skipped, as in the reference.
        Sparse,
    }

    /// A factored panel as shared with the workers: its columns from row `k0`
    /// down (`n - k0` rows each), the pivot row and kind of each step.
    struct Panel {
        k0: usize,
        piv: Vec<usize>,
        steps: Vec<Step>,
        re: Vec<f64>,
        im: Vec<f64>,
    }

    struct Slot {
        panel: Option<Arc<Panel>>,
        readers: usize,
    }

    struct State {
        slots: Vec<Slot>,
        piv: Vec<usize>,
        singular: bool,
        failed: bool,
    }

    /// Published panels; a worker blocks until the panel it needs is shared.
    struct Board {
        state: Mutex<State>,
        ready: Condvar,
    }

    impl Board {
        fn new(n: usize, panels: usize, workers: usize) -> Self {
            Self {
                state: Mutex::new(State {
                    slots: (0..panels)
                        .map(|_| Slot {
                            panel: None,
                            readers: workers,
                        })
                        .collect(),
                    piv: vec![0; n],
                    singular: false,
                    failed: false,
                }),
                ready: Condvar::new(),
            }
        }

        fn lock(&self) -> MutexGuard<'_, State> {
            self.state.lock().unwrap_or_else(PoisonError::into_inner)
        }

        fn publish(&self, index: usize, panel: Panel, singular: bool) {
            let mut state = self.lock();
            let k0 = panel.k0;
            state.piv[k0..k0 + panel.piv.len()].copy_from_slice(&panel.piv);
            state.singular |= singular;
            state.slots[index].panel = Some(Arc::new(panel));
            drop(state);
            self.ready.notify_all();
        }

        fn take(&self, index: usize) -> Arc<Panel> {
            let mut state = self.lock();
            loop {
                assert!(!state.failed, "another dense LU worker failed");
                if let Some(panel) = &state.slots[index].panel {
                    return Arc::clone(panel);
                }
                state = self
                    .ready
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }

        /// One worker is finished with panel `index`; the last one frees it.
        fn release(&self, index: usize) {
            let mut state = self.lock();
            let slot = &mut state.slots[index];
            slot.readers -= 1;
            if slot.readers == 0 {
                slot.panel = None;
            }
        }

        fn fail(&self) {
            self.lock().failed = true;
            self.ready.notify_all();
        }
    }

    /// Wakes the other workers when this one unwinds, so none waits forever.
    struct FailGuard<'a>(&'a Board);

    impl Drop for FailGuard<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.0.fail();
            }
        }
    }

    /// One worker's panels: for matrix order `n`, its `j`-th column is
    /// `buf[2 ld j..][..n]` (real part) and `buf[2 ld j + ld..][..n]` (imaginary part).
    struct Store {
        ld: usize,
        /// Global first column of each owned panel, in increasing order.
        starts: Vec<usize>,
        widths: Vec<usize>,
        buf: Vec<f64>,
    }

    impl Store {
        fn load(m: &DMat, starts: Vec<usize>, widths: Vec<usize>) -> Self {
            let n = m.rows;
            let ld = leading(n);
            let columns: usize = widths.iter().sum();
            let mut buf = vec![0.; 2 * ld * columns];
            let mut first = 0;
            for (&start, &width) in starts.iter().zip(&widths) {
                for i in 0..n {
                    for (c, v) in m.data[i * n + start..i * n + start + width]
                        .iter()
                        .enumerate()
                    {
                        let base = 2 * ld * (first + c);
                        buf[base + i] = v.re;
                        buf[base + ld + i] = v.im;
                    }
                }
                first += width;
            }
            Self {
                ld,
                starts,
                widths,
                buf,
            }
        }

        /// Local column range of owned panel `q`.
        fn columns(&self, q: usize) -> (usize, usize) {
            let first: usize = self.widths[..q].iter().sum();
            (first, first + self.widths[q])
        }

        /// `[re | im]` columns `from..to` as one mutable slice.
        fn span(&mut self, from: usize, to: usize) -> &mut [f64] {
            &mut self.buf[2 * self.ld * from..2 * self.ld * to]
        }
    }

    /// The reference's row exchanges of one panel, applied to stored columns.
    fn swap_rows(columns: &mut [f64], ld: usize, panel: &Panel) {
        for (s, &p) in panel.piv.iter().enumerate() {
            let k = panel.k0 + s;
            if p != k {
                for column in columns.chunks_exact_mut(2 * ld) {
                    column.swap(k, p);
                    column.swap(ld + k, ld + p);
                }
            }
        }
    }

    /// A worker's copy of one panel's multiplier columns, placed so that its real
    /// and imaginary rows sit 1 KiB on either side of the worker's columns
    /// modulo 4 KiB.
    struct Multipliers {
        buf: Vec<f64>,
        offset: usize,
        ld: usize,
    }

    impl Multipliers {
        fn new(n: usize, width: usize) -> Self {
            Self {
                buf: vec![0.; 2 * (n + PER_PAGE) * width + PER_PAGE],
                offset: 0,
                ld: 0,
            }
        }

        fn fill(&mut self, panel: &Panel, n: usize, columns_offset: usize) {
            let h = n - panel.k0;
            self.ld = leading(h);
            // Row i of a stored column sits at page offset columns_offset + 8 i and
            // row i of multiplier column s at page_offset(buf) + 8 (offset + i - k0);
            // keep the difference at 1 KiB.
            let target = (columns_offset + 8 * panel.k0 + 3 * PAGE - PAGE / 4) % PAGE;
            self.offset = ((target + PAGE - page_offset(&self.buf)) % PAGE) / 8;
            for s in 0..panel.piv.len() {
                let base = self.offset + 2 * self.ld * s;
                self.buf[base..base + h].copy_from_slice(&panel.re[s * h..(s + 1) * h]);
                self.buf[base + self.ld..base + self.ld + h]
                    .copy_from_slice(&panel.im[s * h..(s + 1) * h]);
            }
        }

        /// Rows `from..to` (global) of step `s`'s multipliers.
        fn rows(&self, s: usize, k0: usize, from: usize, to: usize) -> (&[f64], &[f64]) {
            let base = self.offset + 2 * self.ld * s;
            (
                &self.buf[base + from - k0..base + to - k0],
                &self.buf[base + self.ld + from - k0..base + self.ld + to - k0],
            )
        }
    }

    pub(super) fn factor(m: &DMat, threads: usize, width: usize, chunk: usize) -> DenseLu {
        let n = m.rows;
        if n == 0 {
            return super::lu_factor_unblocked(m);
        }
        let width = width.max(1);
        let panels = n.div_ceil(width);
        let workers = threads.clamp(1, panels);
        let board = Board::new(n, panels, workers);
        let stores = std::thread::scope(|scope| {
            let handles: Vec<_> = (1..workers)
                .map(|t| {
                    let board = &board;
                    scope.spawn(move || worker(t, workers, m, width, chunk, board))
                })
                .collect();
            let mut stores = vec![worker(0, workers, m, width, chunk, &board)];
            for handle in handles {
                match handle.join() {
                    Ok(store) => stores.push(store),
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }
            stores
        });
        let state = board
            .state
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        DenseLu {
            lu: assemble(&stores, n, workers),
            piv: state.piv,
            singular: state.singular,
        }
    }

    fn worker(
        t: usize,
        workers: usize,
        m: &DMat,
        width: usize,
        chunk: usize,
        board: &Board,
    ) -> Store {
        let _guard = FailGuard(board);
        let n = m.rows;
        let panels = n.div_ceil(width);
        let owned: Vec<usize> = (t..panels).step_by(workers).collect();
        let mut store = Store::load(
            m,
            owned.iter().map(|p| p * width).collect(),
            owned.iter().map(|p| width.min(n - p * width)).collect(),
        );
        let ld = store.ld;
        let columns_offset = page_offset(&store.buf);
        let mut multipliers = Multipliers::new(n, width);
        if t == 0 {
            let (from, to) = store.columns(0);
            let (panel, singular) = factor_block(store.span(from, to), n, ld, 0);
            board.publish(0, panel, singular);
        }
        for p in 0..panels {
            let panel = board.take(p);
            multipliers.fill(&panel, n, columns_offset);
            // Owned panels right of `p` form a suffix of the store.
            let right = store.starts.partition_point(|&s| s <= panel.k0);
            let mut bulk = right;
            if p + 1 < panels && (p + 1) % workers == t {
                let (from, to) = store.columns(right);
                let next = store.span(from, to);
                swap_rows(next, ld, &panel);
                update(next, ld, &panel, &multipliers, n, chunk);
                let (factored, singular) = factor_block(next, n, ld, (p + 1) * width);
                board.publish(p + 1, factored, singular);
                bulk += 1;
            }
            if bulk < store.starts.len() {
                let (from, _) = store.columns(bulk);
                let to = store.columns(store.starts.len() - 1).1;
                let rest = store.span(from, to);
                swap_rows(rest, ld, &panel);
                update(rest, ld, &panel, &multipliers, n, chunk);
            }
            let left = store.starts.partition_point(|&s| s < panel.k0);
            if left > 0 {
                let to = store.columns(left - 1).1;
                swap_rows(store.span(0, to), ld, &panel);
            }
            drop(panel);
            board.release(p);
        }
        store
    }

    /// Writes the workers' columns back as one row-major matrix.
    fn assemble(stores: &[Store], n: usize, threads: usize) -> DMat {
        let mut lu = DMat::zeros(n, n);
        let fill = |start: usize, rows: &mut [C64]| {
            let count = rows.len() / n;
            for store in stores {
                let mut local = 0;
                for (&first, &width) in store.starts.iter().zip(&store.widths) {
                    for c in 0..width {
                        let base = 2 * store.ld * (local + c);
                        let re = &store.buf[base + start..base + start + count];
                        let im =
                            &store.buf[base + store.ld + start..base + store.ld + start + count];
                        for (r, (&x, &y)) in re.iter().zip(im).enumerate() {
                            rows[r * n + first + c] = C64::new(x, y);
                        }
                    }
                    local += width;
                }
            }
        };
        let threads = if n * n < PARALLEL_ENTRIES_MIN {
            1
        } else {
            threads
        };
        let parts = ranges(n, threads);
        if parts.len() == 1 {
            fill(0, &mut lu.data);
        } else {
            std::thread::scope(|scope| {
                let mut rest = lu.data.as_mut_slice();
                for &(start, stop) in &parts {
                    let (mine, tail) = rest.split_at_mut((stop - start) * n);
                    rest = tail;
                    let fill = &fill;
                    scope.spawn(move || fill(start, mine));
                }
            });
        }
        lu
    }

    /// Subtracts the panel's eliminations from `[re | im]` columns, rows `k0..n`,
    /// one row chunk at a time; the first chunk holds the panel's own rows, so
    /// each `u = a[k][j]` is final before a later chunk uses it.
    fn update(
        columns: &mut [f64],
        ld: usize,
        panel: &Panel,
        l: &Multipliers,
        n: usize,
        chunk: usize,
    ) {
        let k0 = panel.k0;
        let mut r0 = k0;
        while r0 < n {
            let r1 = if r0 == k0 {
                (k0 + chunk.max(panel.piv.len())).min(n)
            } else {
                (r0 + chunk).min(n)
            };
            for column in columns.chunks_exact_mut(2 * ld) {
                let (re, im) = column.split_at_mut(ld);
                for (s, &step) in panel.steps.iter().enumerate() {
                    let k = k0 + s;
                    let lo = (k + 1).max(r0);
                    if step == Step::Skip || lo >= r1 {
                        continue;
                    }
                    let (ur, ui) = (re[k], im[k]);
                    let (lr, li) = l.rows(s, k0, lo, r1);
                    subtract(step, &mut re[lo..r1], &mut im[lo..r1], lr, li, ur, ui);
                }
            }
            r0 = r1;
        }
    }

    /// `c -= l * u` (num-complex's product: re = l.re u.re - l.im u.im,
    /// im = l.re u.im + l.im u.re), skipping a zero multiplier like the reference.
    #[inline(always)]
    fn subtract(
        step: Step,
        cr: &mut [f64],
        ci: &mut [f64],
        lr: &[f64],
        li: &[f64],
        ur: f64,
        ui: f64,
    ) {
        match step {
            Step::Dense => {
                for (((cr, ci), &lr), &li) in cr.iter_mut().zip(ci.iter_mut()).zip(lr).zip(li) {
                    let tr = lr * ur - li * ui;
                    let ti = lr * ui + li * ur;
                    *cr -= tr;
                    *ci -= ti;
                }
            }
            Step::Sparse => {
                for (((cr, ci), &lr), &li) in cr.iter_mut().zip(ci.iter_mut()).zip(lr).zip(li) {
                    if lr == 0. && li == 0. {
                        continue;
                    }
                    let tr = lr * ur - li * ui;
                    let ti = lr * ui + li * ur;
                    *cr -= tr;
                    *ci -= ti;
                }
            }
            Step::Skip => {}
        }
    }

    fn classify(re: &[f64], im: &[f64]) -> Step {
        let zeros = re
            .iter()
            .zip(im)
            .filter(|&(&r, &i)| r == 0. && i == 0.)
            .count();
        if zeros == 0 {
            Step::Dense
        } else if zeros == re.len() {
            Step::Skip
        } else {
            Step::Sparse
        }
    }

    /// Factors one panel (`[re | im]` columns starting at global column `k0`) as
    /// the reference's steps do on those columns; [`swap_rows`] carries its
    /// exchanges to the other columns.
    fn factor_block(columns: &mut [f64], n: usize, ld: usize, k0: usize) -> (Panel, bool) {
        let width = columns.len() / (2 * ld);
        let mut piv = Vec::with_capacity(width);
        let mut steps = Vec::with_capacity(width);
        let mut singular = false;
        for c in 0..width {
            let k = k0 + c;
            let (p, zero) = {
                let re = &columns[2 * ld * c..2 * ld * c + n];
                let im = &columns[2 * ld * c + ld..2 * ld * c + ld + n];
                let mut p = k;
                let mut best = re[k].abs() + im[k].abs();
                for i in k + 1..n {
                    let v = re[i].abs() + im[i].abs();
                    if v > best {
                        best = v;
                        p = i;
                    }
                }
                (p, re[p] == 0. && im[p] == 0.)
            };
            piv.push(p);
            if zero {
                // The pivot search cannot move past an exact zero, so p == k:
                // the reference neither swaps nor eliminates here.
                debug_assert_eq!(p, k);
                singular = true;
                steps.push(Step::Skip);
                continue;
            }
            if p != k {
                for column in columns.chunks_exact_mut(2 * ld) {
                    column.swap(k, p);
                    column.swap(ld + k, ld + p);
                }
            }
            let (left, right) = columns.split_at_mut(2 * ld * (c + 1));
            let (lre, lim) = left[2 * ld * c..].split_at_mut(ld);
            let pivot = C64::new(lre[k], lim[k]);
            // zgetf2 scales by the reciprocal when |pivot| >= sfmin.
            let recip = cdiv(C64::new(1., 0.), pivot);
            let lr = &mut lre[k + 1..n];
            let li = &mut lim[k + 1..n];
            if pivot.norm() >= TINY {
                for (r, i) in lr.iter_mut().zip(li.iter_mut()) {
                    let l = C64::new(*r, *i) * recip;
                    (*r, *i) = (l.re, l.im);
                }
            } else {
                for (r, i) in lr.iter_mut().zip(li.iter_mut()) {
                    let l = cdiv(C64::new(*r, *i), pivot);
                    (*r, *i) = (l.re, l.im);
                }
            }
            let step = classify(lr, li);
            steps.push(step);
            for column in right.chunks_exact_mut(2 * ld) {
                let (re, im) = column.split_at_mut(ld);
                let (ur, ui) = (re[k], im[k]);
                subtract(step, &mut re[k + 1..n], &mut im[k + 1..n], lr, li, ur, ui);
            }
        }
        let h = n - k0;
        let mut re = Vec::with_capacity(width * h);
        let mut im = Vec::with_capacity(width * h);
        for column in columns.chunks_exact(2 * ld) {
            re.extend_from_slice(&column[k0..n]);
            im.extend_from_slice(&column[ld + k0..ld + n]);
        }
        (
            Panel {
                k0,
                piv,
                steps,
                re,
                im,
            },
            singular,
        )
    }
}

impl DenseLu {
    pub fn n(&self) -> usize {
        self.lu.rows
    }

    /// Solve op(M) x = b.
    pub fn solve(&self, b: &[C64], trans: Trans) -> Vec<C64> {
        let n = self.n();
        let a = &self.lu;
        let mut x = b.to_vec();
        match trans {
            Trans::N => {
                for k in 0..n {
                    if self.piv[k] != k {
                        x.swap(k, self.piv[k]);
                    }
                }
                for i in 0..n {
                    let mut s = x[i];
                    for j in 0..i {
                        s -= a.at(i, j) * x[j];
                    }
                    x[i] = s;
                }
                for i in (0..n).rev() {
                    let mut s = x[i];
                    for j in i + 1..n {
                        s -= a.at(i, j) * x[j];
                    }
                    x[i] = cdiv(s, a.at(i, i));
                }
            }
            Trans::T | Trans::H => {
                let op = |z: C64| if trans == Trans::H { z.conj() } else { z };
                // U^op y = b
                for i in 0..n {
                    let mut s = x[i];
                    for j in 0..i {
                        s -= op(a.at(j, i)) * x[j];
                    }
                    x[i] = cdiv(s, op(a.at(i, i)));
                }
                // L^op x = y
                for i in (0..n).rev() {
                    let mut s = x[i];
                    for j in i + 1..n {
                        s -= op(a.at(j, i)) * x[j];
                    }
                    x[i] = s;
                }
                for k in (0..n).rev() {
                    if self.piv[k] != k {
                        x.swap(k, self.piv[k]);
                    }
                }
            }
        }
        x
    }

    /// Solve op(M) X = B column by column for a row-major block.
    pub fn solve_matrix(&self, b: &DMat, trans: Trans) -> DMat {
        let mut out = DMat::zeros(b.rows, b.cols);
        let mut column = vec![C64::new(0., 0.); b.rows];
        for j in 0..b.cols {
            for i in 0..b.rows {
                column[i] = b.at(i, j);
            }
            let x = self.solve(&column, trans);
            for i in 0..b.rows {
                *out.at_mut(i, j) = x[i];
            }
        }
        out
    }

    fn lower_unit(&self, x: &mut [C64], conj_trans: bool) {
        let n = self.n();
        let a = &self.lu;
        if !conj_trans {
            for j in 0..n {
                let xj = x[j];
                if xj != C64::new(0., 0.) {
                    for i in j + 1..n {
                        x[i] -= xj * a.at(i, j);
                    }
                }
            }
        } else {
            for j in (0..n).rev() {
                let mut t = x[j];
                for i in (j + 1..n).rev() {
                    t -= a.at(i, j).conj() * x[i];
                }
                x[j] = t;
            }
        }
    }

    fn upper(&self, x: &mut [C64], conj_trans: bool) {
        let n = self.n();
        let a = &self.lu;
        if !conj_trans {
            for j in (0..n).rev() {
                if x[j] != C64::new(0., 0.) {
                    x[j] = cdiv(x[j], a.at(j, j));
                    let xj = x[j];
                    for i in (0..j).rev() {
                        x[i] -= xj * a.at(i, j);
                    }
                }
            }
        } else {
            for j in 0..n {
                let mut t = x[j];
                for i in 0..j {
                    t -= a.at(i, j).conj() * x[i];
                }
                x[j] = cdiv(t, a.at(j, j).conj());
            }
        }
    }

    /// LAPACK zgecon('1') reciprocal condition estimate from the factor and ||M||_1.
    pub fn rcond(&self, anorm: f64) -> f64 {
        let n = self.n();
        if n == 0 {
            return 1.;
        }
        if anorm == 0. || !anorm.is_finite() || self.singular {
            return 0.;
        }
        let mut est = Lacn2::new(n);
        let mut x = vec![C64::new(0., 0.); n];
        loop {
            let kase = est.step(&mut x);
            match kase {
                0 => break,
                1 => {
                    self.lower_unit(&mut x, false);
                    self.upper(&mut x, false);
                }
                _ => {
                    self.upper(&mut x, true);
                    self.lower_unit(&mut x, true);
                }
            }
            if !x.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
                return 0.;
            }
        }
        if est.est != 0. {
            (1. / est.est) / anorm
        } else {
            0.
        }
    }
}

/// Reverse-communication state of LAPACK zlacn2 (itmax = 5).
struct Lacn2 {
    n: usize,
    v: Vec<C64>,
    est: f64,
    isave: [usize; 3],
    started: bool,
}

fn dzsum1(x: &[C64]) -> f64 {
    x.iter().map(|v| v.norm()).sum()
}

fn izmax1(x: &[C64]) -> usize {
    let mut best = 0;
    let mut value = x[0].norm();
    for (i, v) in x.iter().enumerate().skip(1) {
        let a = v.norm();
        if a > value {
            value = a;
            best = i;
        }
    }
    best
}

impl Lacn2 {
    fn new(n: usize) -> Self {
        Self {
            n,
            v: vec![C64::new(0., 0.); n],
            est: 0.,
            isave: [0; 3],
            started: false,
        }
    }

    fn unit(x: &mut [C64]) {
        for v in x.iter_mut() {
            let a = v.norm();
            if a > TINY {
                *v = C64::new(v.re / a, v.im / a);
            } else {
                *v = C64::new(1., 0.);
            }
        }
    }

    fn alternating(&mut self, x: &mut [C64]) -> usize {
        let n = self.n;
        let mut sign = 1.;
        for (i, v) in x.iter_mut().enumerate() {
            *v = C64::new(sign * (1. + i as f64 / (n as f64 - 1.)), 0.);
            sign = -sign;
        }
        self.isave[0] = 5;
        1
    }

    /// Returns kase: 1 = apply M, 2 = apply M^H, 0 = done.
    fn step(&mut self, x: &mut [C64]) -> usize {
        let n = self.n;
        if !self.started {
            self.started = true;
            for v in x.iter_mut() {
                *v = C64::new(1. / n as f64, 0.);
            }
            self.isave[0] = 1;
            return 1;
        }
        match self.isave[0] {
            1 => {
                if n == 1 {
                    self.v[0] = x[0];
                    self.est = self.v[0].norm();
                    return 0;
                }
                self.est = dzsum1(x);
                Self::unit(x);
                self.isave[0] = 2;
                2
            }
            2 => {
                self.isave[1] = izmax1(x);
                self.isave[2] = 2;
                self.basis(x)
            }
            3 => {
                self.v.copy_from_slice(x);
                let old = self.est;
                self.est = dzsum1(&self.v);
                if self.est <= old {
                    return self.alternating(x);
                }
                Self::unit(x);
                self.isave[0] = 4;
                2
            }
            4 => {
                let last = self.isave[1];
                self.isave[1] = izmax1(x);
                if x[last].norm() != x[self.isave[1]].norm() && self.isave[2] < 5 {
                    self.isave[2] += 1;
                    return self.basis(x);
                }
                self.alternating(x)
            }
            5 => {
                let temp = 2. * (dzsum1(x) / (3 * n) as f64);
                if temp > self.est {
                    self.v.copy_from_slice(x);
                    self.est = temp;
                }
                0
            }
            _ => 0,
        }
    }

    fn basis(&mut self, x: &mut [C64]) -> usize {
        for v in x.iter_mut() {
            *v = C64::new(0., 0.);
        }
        x[self.isave[1]] = C64::new(1., 0.);
        self.isave[0] = 3;
        1
    }
}

/// 1-norm condition estimate through LU and zgecon: (condition, factor) or (inf, None).
pub fn dense_condition(m: &DMat) -> (f64, Option<DenseLu>) {
    let anorm = m.norm1();
    let lu = lu_factor(m);
    if lu.singular {
        return (f64::INFINITY, None);
    }
    let rcond = lu.rcond(anorm);
    if !rcond.is_finite() || rcond <= 0. {
        return (f64::INFINITY, None);
    }
    (1. / rcond, Some(lu))
}

/// The bank's two reduced-system residual tests on M x = rhs: (relative, row-scaled relative).
pub fn residual_pair(m: &DMat, solution: &[C64], rhs: &[C64]) -> (f64, f64) {
    let mx = m.matvec(solution);
    let residual: Vec<C64> = mx.iter().zip(rhs).map(|(a, b)| a - b).collect();
    let denominator = m.frobenius() * norm2(solution) + norm2(rhs);
    let relative = norm2(&residual) / denominator.max(TINY);
    let scale: Vec<f64> = (0..m.rows)
        .map(|i| 1. / m.row(i).iter().map(|v| v.norm()).sum::<f64>().max(TINY))
        .collect();
    let sr: Vec<C64> = residual.iter().zip(&scale).map(|(r, s)| r * *s).collect();
    let sb: Vec<C64> = rhs.iter().zip(&scale).map(|(r, s)| r * *s).collect();
    let scaled = norm2(&sr) / norm2(&sb).max(TINY);
    (relative, scaled)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64: deterministic test entries without a random-number crate.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in [-1, 1).
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.
        }

        fn complex(&mut self) -> C64 {
            C64::new(self.unit(), self.unit())
        }
    }

    fn random(n: usize, seed: u64) -> DMat {
        let mut rng = Rng(seed);
        DMat::from_rows(n, n, (0..n * n).map(|_| rng.complex()).collect())
    }

    /// Bitwise equality, with every NaN equal to every NaN.
    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    fn assert_same_lu(blocked: &DenseLu, reference: &DenseLu, label: &str) {
        assert_eq!(blocked.piv, reference.piv, "{label}: pivots");
        assert_eq!(blocked.singular, reference.singular, "{label}: singular");
        assert_eq!(blocked.lu.rows, reference.lu.rows, "{label}: order");
        for (index, (x, y)) in blocked.lu.data.iter().zip(&reference.lu.data).enumerate() {
            assert!(
                same(x.re, y.re) && same(x.im, y.im),
                "{label}: entry {index} differs: {x} vs {y}"
            );
        }
    }

    /// Every blocking/thread combination against the unblocked reference.
    fn check_all(m: &DMat, label: &str) -> DenseLu {
        let reference = lu_factor_unblocked(m);
        assert_same_lu(&lu_factor(m), &reference, &format!("{label} lu_factor"));
        for threads in [1, 2, 3, 8] {
            let got = lu_factor_threads(m, threads);
            assert_same_lu(&got, &reference, &format!("{label} threads {threads}"));
            for (width, chunk) in [(1, 1), (3, 4), (4, 8), (8, 5), (32, 512)] {
                let got = blocked::factor(m, threads, width, chunk);
                let tag = format!("{label} threads {threads} width {width} chunk {chunk}");
                assert_same_lu(&got, &reference, &tag);
            }
        }
        reference
    }

    /// max |P M - L U| / (n max |M|), from the packed factor.
    fn factor_residual(m: &DMat, f: &DenseLu) -> f64 {
        let n = m.rows;
        let mut pm = m.clone();
        for k in 0..n {
            if f.piv[k] != k {
                for j in 0..n {
                    pm.data.swap(k * n + j, f.piv[k] * n + j);
                }
            }
        }
        let mut worst: f64 = 0.;
        for i in 0..n {
            for j in 0..n {
                // (L U)_ij = sum over k <= min(i, j) of L_ik U_kj with L_ii = 1.
                let mut s = C64::new(0., 0.);
                for k in 0..=i.min(j) {
                    let l = if k == i {
                        C64::new(1., 0.)
                    } else {
                        f.lu.at(i, k)
                    };
                    s += l * f.lu.at(k, j);
                }
                worst = worst.max((pm.at(i, j) - s).norm());
            }
        }
        let scale = m.data.iter().map(|v| v.norm()).fold(0., f64::max);
        worst / (n as f64 * scale)
    }

    #[test]
    fn blocked_lu_is_bitwise_the_unblocked_lu_on_random_systems() {
        for (n, seed) in [
            (0, 1),
            (1, 2),
            (2, 3),
            (5, 4),
            (31, 5),
            (64, 6),
            (97, 7),
            (130, 8),
        ] {
            let m = random(n, seed);
            let f = check_all(&m, &format!("random n={n}"));
            assert!(!f.singular);
            if n > 0 {
                let residual = factor_residual(&m, &f);
                assert!(residual < 1e-15, "n={n}: factor residual {residual}");
                let mut rng = Rng(seed + 100);
                let b: Vec<C64> = (0..n).map(|_| rng.complex()).collect();
                let x = f.solve(&b, Trans::N);
                let r: Vec<C64> = m.matvec(&x).iter().zip(&b).map(|(a, c)| a - c).collect();
                let backward = norm2(&r) / (m.frobenius() * norm2(&x) + norm2(&b));
                assert!(backward < 1e-14, "n={n}: solve backward error {backward}");
            }
        }
    }

    #[test]
    fn blocked_lu_is_bitwise_the_unblocked_lu_near_singularity() {
        let n = 70;
        // Rank-deficient: one column repeats another, so a pivot becomes roundoff-sized.
        let mut m = random(n, 11);
        for i in 0..n {
            *m.at_mut(i, 40) = m.at(i, 7) * C64::new(0.5, -2.);
        }
        let f = check_all(&m, "dependent column");
        assert!(!f.singular, "a roundoff-sized pivot is not an exact zero");
        let (condition, _) = dense_condition(&m);
        assert!(condition > 1e12, "condition {condition}");
        // Exactly singular: a zero column; the reference skips that step.
        let mut z = random(n, 12);
        for i in 0..n {
            *z.at_mut(i, 33) = C64::new(0., 0.);
        }
        assert!(check_all(&z, "zero column").singular);
        // Graded rows over 1e-150..1e150 and a tiny pivot below sfmin.
        let mut g = random(n, 13);
        for i in 0..n {
            let scale = 10f64.powf(-150. + 300. * i as f64 / (n - 1) as f64);
            for j in 0..n {
                *g.at_mut(i, j) *= scale;
            }
        }
        check_all(&g, "graded rows");
        let mut t = random(n, 14);
        for i in 0..n {
            for j in 0..n {
                *t.at_mut(i, j) *= 1e-310;
            }
        }
        check_all(&t, "subnormal entries");
        // Exact zero multipliers: rows 50.. are zero in columns ..50, so every
        // step below 50 skips those rows (no fill-in reaches them).
        let mut s = random(n, 15);
        for i in 50..n {
            for j in 0..50 {
                *s.at_mut(i, j) = C64::new(0., 0.);
            }
        }
        check_all(&s, "zero multipliers");
        // Column 0 is zero below its pivot: every multiplier of step 0 is zero.
        let mut u = random(n, 17);
        *u.at_mut(0, 0) = C64::new(3., 1.);
        for i in 1..n {
            *u.at_mut(i, 0) = C64::new(0., if i % 2 == 0 { -0. } else { 0. });
        }
        check_all(&u, "zero step");
        // Non-finite entries keep the reference's propagation.
        let mut q = random(n, 16);
        *q.at_mut(20, 20) = C64::new(f64::NAN, 0.);
        *q.at_mut(45, 3) = C64::new(f64::INFINITY, 1.);
        check_all(&q, "non-finite");
    }

    #[test]
    fn parallel_helpers_are_bitwise_the_one_thread_helpers() {
        let m = random(300, 21);
        let mut rng = Rng(22);
        let x: Vec<C64> = (0..300).map(|_| rng.complex()).collect();
        let index: Vec<usize> = (0..300).filter(|i| i % 3 != 1).collect();
        let reference: Vec<C64> = (0..300)
            .map(|i| {
                let mut s = C64::new(0., 0.);
                for (a, b) in m.row(i).iter().zip(&x) {
                    s += a * b;
                }
                s
            })
            .collect();
        let mut best: f64 = 0.;
        for j in 0..300 {
            let mut s = 0.;
            for i in 0..300 {
                s += m.at(i, j).norm();
            }
            if s > best || s.is_nan() {
                best = s;
            }
        }
        for threads in [1, 2, 7] {
            assert_eq!(m.matvec_threads(&x, threads), reference);
            assert_eq!(m.norm1_threads(threads).to_bits(), best.to_bits());
            let p = m.principal(&index, threads);
            for (r, &i) in index.iter().enumerate() {
                for (c, &j) in index.iter().enumerate() {
                    assert_eq!(p.at(r, c), m.at(i, j));
                }
            }
        }
        assert_eq!(m.principal(&[], 4).rows, 0);
    }
}
