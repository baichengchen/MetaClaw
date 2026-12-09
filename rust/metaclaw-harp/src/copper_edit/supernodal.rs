//! Symmetric-pattern multifrontal LU, with checked diagonal threshold pivots.
//!
//! The pattern is that of Q^T(A+A^T)Q; values are always those of Q^TAQ.
//! No numerical symmetry is assumed. A diagonal failing the existing 0.001
//! column-maximum test refuses this attempt; the owner retries the pivoted LU.
//! With an explicit [`StaticLift`] (HARP-053 C2) such a diagonal is lifted in
//! place instead; the lifted pivots are returned, ordered by permuted index,
//! for the owner's exact low-rank correction.
//! Independent subtrees own their fronts. Child contributions are assembled in
//! increasing node order, irrespective of worker scheduling.
use super::super::ToggleRefusal;
use super::super::dense::Trans;
use super::super::sparse::{Csr, cdiv};
use super::{C64, Csc, EditError};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

#[path = "supernodal_columns.rs"]
mod columns;
#[path = "front_kernels.rs"]
mod kernels;

/// Static pivoting request of [`factorize`]: the kernel lift and the largest
/// admitted number of lifted pivots (more refuses this attempt).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct StaticLift {
    pub(super) relative: f64,
    pub(super) floor: f64,
    pub(super) max_lifted: usize,
}

const NONE: usize = usize::MAX;

#[derive(Debug)]
struct Node {
    first: usize,
    width: usize,
    rows: Vec<usize>,
    children: Vec<usize>,
}

struct Symbolic {
    nodes: Vec<Node>,
    roots: Vec<usize>,
    inverse: Vec<usize>,
    subtree_work: Vec<u128>,
}

impl Symbolic {
    fn analyze(a: &Csr<C64>, q: &[usize]) -> Result<Self, EditError> {
        let n = a.nrows;
        let mut inverse = vec![NONE; n];
        for (i, &v) in q.iter().enumerate() {
            if v >= n || inverse[v] != NONE {
                return Err(EditError::value(
                    "multifrontal ordering is not a permutation",
                ));
            }
            inverse[v] = i;
        }
        // Upper triangular adjacency of the symmetrized pattern.
        let mut upper = vec![Vec::new(); n];
        for i in 0..n {
            let r = inverse[i];
            for &j in a.row(i).0 {
                let c = inverse[j];
                if r != c {
                    upper[r.max(c)].push(r.min(c));
                }
            }
        }
        for list in &mut upper {
            list.sort_unstable();
            list.dedup();
        }
        let mut parent = vec![NONE; n];
        let mut ancestor = vec![NONE; n];
        for (k, neighbors) in upper.iter().enumerate() {
            for &start in neighbors {
                let mut i = start;
                while i != NONE && i < k {
                    let next = ancestor[i];
                    ancestor[i] = k;
                    if next == NONE {
                        parent[i] = k;
                    }
                    i = next;
                }
            }
        }
        let mut counts = vec![1usize; n];
        let mut mark = vec![NONE; n];
        for (k, neighbors) in upper.iter().enumerate() {
            mark[k] = k;
            for &start in neighbors {
                let mut i = start;
                while mark[i] != k {
                    mark[i] = k;
                    counts[i] += 1;
                    i = parent[i];
                }
            }
        }
        // Amalgamate adjacent elimination-tree chains. Exact supernodes are
        // unrestricted; relaxed nodes have at most 256 columns and at most
        // 20% additional structural storage. Along an adjacent parent chain,
        // every earlier tail is contained in the last column's tail plus the
        // intervening pivots. Thus the union needs no explicit fill graph.
        let mut nodes = Vec::new();
        let mut owner = vec![NONE; n];
        let mut first = 0;
        while first < n {
            let mut end = first + 1;
            let mut exact_entries = counts[first];
            while end < n && parent[end - 1] == end {
                let width = end + 1 - first;
                let original = exact_entries + counts[end];
                let rows = width + counts[end] - 1;
                let dense = width * rows - width * (width - 1) / 2;
                if dense != original && (width > 256 || dense * 5 > original * 6) {
                    break;
                }
                exact_entries = original;
                end += 1;
            }
            let id = nodes.len();
            owner[first..end].fill(id);
            let mut rows = Vec::with_capacity(end - first + counts[end - 1] - 1);
            rows.extend(first..end);
            nodes.push(Node {
                first,
                width: end - first,
                rows,
                children: Vec::new(),
            });
            first = end;
        }
        mark.fill(NONE);
        for (k, neighbors) in upper.iter().enumerate() {
            mark[k] = k;
            for &start in neighbors {
                let mut i = start;
                while mark[i] != k {
                    mark[i] = k;
                    let node = &mut nodes[owner[i]];
                    if i == node.first + node.width - 1 && k >= node.first + node.width {
                        node.rows.push(k);
                    }
                    i = parent[i];
                }
            }
        }
        let mut roots = Vec::new();
        for id in 0..nodes.len() {
            let node = &nodes[id];
            if node.rows.len() != node.width + counts[node.first + node.width - 1] - 1
                || node.rows[..node.width]
                    .iter()
                    .copied()
                    .ne(node.first..node.first + node.width)
            {
                return Err(EditError::arithmetic(
                    "invalid multifrontal symbolic pattern",
                ));
            }
            let p = parent[node.first + node.width - 1];
            if p == NONE {
                roots.push(id);
            } else {
                nodes[owner[p]].children.push(id);
            }
        }
        let mut subtree_work = vec![0u128; nodes.len()];
        for (id, node) in nodes.iter().enumerate() {
            let m = node.rows.len() as u128;
            subtree_work[id] = m * m * node.width as u128
                + node.children.iter().map(|&c| subtree_work[c]).sum::<u128>();
        }
        Ok(Self {
            nodes,
            roots,
            inverse,
            subtree_work,
        })
    }
}

#[derive(Clone, Debug)]
struct Block {
    first: usize,
    width: usize,
    rows: Vec<usize>,
    // Row-major m by width, including both triangles of the pivot block.
    panel: Vec<C64>,
    // Row-major width by separator size.
    upper: Vec<C64>,
}

#[derive(Clone, Debug)]
pub(super) struct SuperLu {
    blocks: Vec<Block>,
    pub(super) symbolic_s: f64,
    pub(super) numeric_s: f64,
    pub(super) threads: usize,
    pub(super) peak_bytes_estimated: usize,
    /// (permuted index, pivot change) of every lifted pivot, ascending index;
    /// empty without a [`StaticLift`].
    pub(super) lifted: Vec<(usize, C64)>,
}

struct Schur {
    values: Vec<C64>,
}

#[derive(Default)]
struct Memory {
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl Memory {
    fn add(&self, n: usize) {
        let live = self.live.fetch_add(n, Ordering::Relaxed) + n;
        self.peak.fetch_max(live, Ordering::Relaxed);
    }
    fn sub(&self, n: usize) {
        self.live.fetch_sub(n, Ordering::Relaxed);
    }
}

struct Numeric<'a> {
    a: &'a Csr<C64>,
    csc: &'a Csc,
    q: &'a [usize],
    symbolic: &'a Symbolic,
    factors: Vec<OnceLock<Block>>,
    schurs: Vec<Mutex<Option<Schur>>>,
    memory: Memory,
    threshold: f64,
    lift: Option<StaticLift>,
    lifted: Mutex<Vec<(usize, C64)>>,
}

impl Numeric<'_> {
    fn front(&self, id: usize, slots: &mut [usize], threads: usize) -> Result<(), EditError> {
        let node = &self.symbolic.nodes[id];
        let m = node.rows.len();
        let w = node.width;
        let t = m - w;
        let entries = m
            .checked_mul(m)
            .ok_or_else(|| EditError::value("front size overflow"))?;
        let mut front = Vec::new();
        front
            .try_reserve_exact(entries)
            .map_err(|_| EditError::value("front allocation failed"))?;
        front.resize(entries, C64::new(0., 0.));
        self.memory.add(entries * 16);
        for (slot, &row) in node.rows.iter().enumerate() {
            slots[row] = slot;
        }
        for col in 0..w {
            let original = self.q[node.first + col];
            for p in self.csc.colptr[original]..self.csc.colptr[original + 1] {
                let row = self.symbolic.inverse[self.csc.rowind[p]];
                if row >= node.first {
                    front[slots[row] * m + col] = self.csc.values[p];
                }
            }
            let (columns, values) = self.a.row(original);
            for (&column, &value) in columns.iter().zip(values) {
                let column = self.symbolic.inverse[column];
                if column >= node.first + w {
                    front[col * m + slots[column]] = value;
                }
            }
        }
        // The separator of each child is a subset of this front. Contributions
        // are consumed in fixed order, even if their tasks finish out of order.
        for &child in &node.children {
            let child_node = &self.symbolic.nodes[child];
            let rows = &child_node.rows[child_node.width..];
            let contribution = self.schurs[child]
                .lock()
                .unwrap()
                .take()
                .ok_or_else(|| EditError::arithmetic("missing child contribution"))?;
            let map: Vec<_> = rows.iter().map(|&r| slots[r]).collect();
            // Separator maps are sorted and usually consist of long adjacent
            // runs. Expose those runs as slices so assembly can vectorize,
            // rather than performing a checked indirect scatter per entry.
            let mut runs: Vec<(usize, usize, usize)> = Vec::new();
            for (source, &target) in map.iter().enumerate() {
                if let Some(last) = runs.last_mut()
                    && last.1 + last.2 == target
                {
                    last.2 += 1;
                } else {
                    runs.push((source, target, 1));
                }
            }
            for (i, &r) in map.iter().enumerate() {
                let target = &mut front[r * m..(r + 1) * m];
                let source = &contribution.values[i * rows.len()..(i + 1) * rows.len()];
                for &(from, to, len) in &runs {
                    for (a, b) in target[to..to + len]
                        .iter_mut()
                        .zip(&source[from..from + len])
                    {
                        a.re += b.re;
                        a.im += b.im;
                    }
                }
            }
            self.memory.sub(contribution.values.len() * 16);
        }
        match self.lift {
            None => kernels::eliminate(&mut front, m, w, self.threshold, threads)?,
            Some(lift) => {
                let mut local = Vec::new();
                kernels::eliminate_lifted(
                    &mut front,
                    m,
                    w,
                    self.threshold,
                    threads,
                    Some(kernels::Lift {
                        relative: lift.relative,
                        floor: lift.floor,
                    }),
                    &mut local,
                )?;
                if !local.is_empty() {
                    let mut lifted = self.lifted.lock().unwrap();
                    lifted.extend(local.into_iter().map(|(col, d)| (node.first + col, d)));
                    if lifted.len() > lift.max_lifted {
                        return Err(EditError::arithmetic(format!(
                            "static pivoting needs more than max_perturbations = {} lifted pivots",
                            lift.max_lifted
                        )));
                    }
                }
            }
        }
        let mut panel = Vec::with_capacity(m * w);
        for row in front.chunks_exact(m) {
            panel.extend_from_slice(&row[..w]);
        }
        let mut upper = Vec::with_capacity(w * t);
        for row in front.chunks_exact(m).take(w) {
            upper.extend_from_slice(&row[w..]);
        }
        let mut values = Vec::with_capacity(t * t);
        for row in front.chunks_exact(m).skip(w) {
            values.extend_from_slice(&row[w..]);
        }
        self.memory
            .add((panel.len() + upper.len() + values.len()) * 16 + m * 8);
        let block = Block {
            first: node.first,
            width: w,
            rows: node.rows.clone(),
            panel,
            upper,
        };
        self.factors[id]
            .set(block)
            .map_err(|_| EditError::arithmetic("duplicate front"))?;
        *self.schurs[id].lock().unwrap() = Some(Schur { values });
        self.memory.sub(entries * 16);
        Ok(())
    }

    fn subtree(
        &self,
        root: usize,
        slots: &mut [usize],
        cancel: Option<&AtomicBool>,
    ) -> Result<(), EditError> {
        // Iterative postorder avoids stack growth on long elimination chains.
        let mut stack = vec![(root, false)];
        while let Some((id, visited)) = stack.pop() {
            if visited {
                check_cancel(cancel)?;
                self.front(id, slots, 1)?;
            } else {
                stack.push((id, true));
                stack.extend(
                    self.symbolic.nodes[id]
                        .children
                        .iter()
                        .rev()
                        .map(|&c| (c, false)),
                );
            }
        }
        Ok(())
    }
}

/// Refusal of a factorization stopped through its cancel flag (read between
/// fronts; one front's dense elimination is not interrupted).
pub(super) fn cancelled() -> EditError {
    EditError::arithmetic("sparse LU factorization cancelled")
        .with_refusal(ToggleRefusal::Cancelled)
}

fn check_cancel(cancel: Option<&AtomicBool>) -> Result<(), EditError> {
    match cancel {
        Some(flag) if flag.load(Ordering::SeqCst) => Err(cancelled()),
        _ => Ok(()),
    }
}

/// `cancel` (when given) is read before every front, in the subtree workers
/// and in the ancestor-front loop; without it the computation is unchanged.
pub(super) fn factorize(
    a: &Csr<C64>,
    q: &[usize],
    threshold: f64,
    threads: usize,
    cancel: Option<&AtomicBool>,
) -> Result<SuperLu, EditError> {
    factorize_lifted(a, q, threshold, threads, cancel, None)
}

/// [`factorize`] with an optional static pivot lift; `None` is [`factorize`].
pub(super) fn factorize_lifted(
    a: &Csr<C64>,
    q: &[usize],
    threshold: f64,
    threads: usize,
    cancel: Option<&AtomicBool>,
    lift: Option<StaticLift>,
) -> Result<SuperLu, EditError> {
    let began = std::time::Instant::now();
    let symbolic = Symbolic::analyze(a, q)?;
    let symbolic_s = began.elapsed().as_secs_f64();
    if std::env::var_os("HARP_SPARSE_LU_TRACE").is_some() {
        let contribution_entries: usize = symbolic
            .nodes
            .iter()
            .map(|n| (n.rows.len() - n.width).pow(2))
            .sum();
        eprintln!(
            "[multifrontal] nodes={} max_width={} max_front={} contribution_entries={} symbolic_s={symbolic_s:.6}",
            symbolic.nodes.len(),
            symbolic.nodes.iter().map(|n| n.width).max().unwrap_or(0),
            symbolic
                .nodes
                .iter()
                .map(|n| n.rows.len())
                .max()
                .unwrap_or(0),
            contribution_entries
        );
    }
    let began = std::time::Instant::now();
    let csc = Csc::from_csr(a);
    let count = symbolic.nodes.len();
    let numeric = Numeric {
        a,
        csc: &csc,
        q,
        symbolic: &symbolic,
        factors: (0..count).map(|_| OnceLock::new()).collect(),
        schurs: (0..count).map(|_| Mutex::new(None)).collect(),
        memory: Memory::default(),
        threshold,
        lift,
        lifted: Mutex::new(Vec::new()),
    };
    // Cut the heaviest subtrees until there are several jobs per worker.
    // The remaining ancestor fronts use the full dense-kernel thread budget.
    let mut jobs = symbolic.roots.clone();
    let mut top = Vec::new();
    while jobs.len() < threads * 4 {
        let next = jobs
            .iter()
            .enumerate()
            .filter(|&(_, &id)| !symbolic.nodes[id].children.is_empty())
            .max_by_key(|&(_, &id)| (symbolic.subtree_work[id], id));
        let Some((index, &id)) = next else { break };
        jobs.swap_remove(index);
        top.push(id);
        jobs.extend_from_slice(&symbolic.nodes[id].children);
    }
    jobs.sort_unstable();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| -> Result<(), EditError> {
        let mut workers = Vec::new();
        for _ in 0..threads.min(jobs.len()) {
            let jobs = &jobs;
            let next = &next;
            let numeric = &numeric;
            workers.push(scope.spawn(move || {
                let mut slots = vec![NONE; a.nrows];
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= jobs.len() {
                        break;
                    }
                    numeric.subtree(jobs[index], &mut slots, cancel)?;
                }
                Ok::<_, EditError>(())
            }));
        }
        let mut result = Ok(());
        for worker in workers {
            let joined = worker
                .join()
                .map_err(|_| EditError::arithmetic("multifrontal worker panicked"))?;
            if let Err(e) = joined {
                // The last refusal wins as before, except that a cancellation
                // is never replaced by another worker's refusal.
                let held = result.as_ref().err().and_then(|r: &EditError| r.refusal);
                if held != Some(ToggleRefusal::Cancelled) {
                    result = Err(e);
                }
            }
        }
        result
    })?;
    top.sort_unstable();
    let trace = std::env::var_os("HARP_SPARSE_LU_TRACE").is_some();
    let mut slots = vec![NONE; a.nrows];
    for &id in &top {
        if trace && symbolic.nodes[id].width >= 128 {
            eprintln!(
                "[multifrontal] front={id} first={} m={} w={} threads={threads} numeric_s={:.3}",
                symbolic.nodes[id].first,
                symbolic.nodes[id].rows.len(),
                symbolic.nodes[id].width,
                began.elapsed().as_secs_f64()
            );
        }
        check_cancel(cancel)?;
        numeric.front(id, &mut slots, threads)?;
    }
    let input_bytes = (a.nnz() + csc.values.len()) * 24 + (a.nrows + 1) * 16;
    let symbolic_bytes = symbolic
        .nodes
        .iter()
        .map(|n| (n.rows.len() + n.children.len()) * 8 + std::mem::size_of::<Node>())
        .sum::<usize>()
        + a.nrows * (8 + threads * 8);
    // Numeric vector high-water plus inputs/symbolic and a conservative dense
    // kernel scratch allowance. This is an allocation estimate, not sampled RSS.
    let peak_bytes_estimated = numeric.memory.peak.load(Ordering::Relaxed)
        + input_bytes
        + symbolic_bytes
        + threads * 16 * 1024 * 1024;
    let blocks = numeric
        .factors
        .into_iter()
        .map(|f| {
            f.into_inner()
                .ok_or_else(|| EditError::arithmetic("unfactored supernode"))
        })
        .collect::<Result<_, _>>()?;
    let mut lifted = numeric.lifted.into_inner().unwrap();
    lifted.sort_unstable_by_key(|&(index, _)| index);
    Ok(SuperLu {
        blocks,
        symbolic_s,
        numeric_s: began.elapsed().as_secs_f64(),
        threads,
        peak_bytes_estimated,
        lifted,
    })
}

impl SuperLu {
    /// Normal solves for a row-major n by k block in original coordinates.
    pub(super) fn solve_block_normal(&self, rhs: &[C64], q: &[usize], k: usize) -> Vec<C64> {
        columns::solve(&self.blocks, rhs, q, k)
    }

    pub(super) fn nnz(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| {
                b.width
                    + b.panel
                        .iter()
                        .chain(&b.upper)
                        .filter(|&&z| z != C64::new(0., 0.))
                        .count()
            })
            .sum()
    }
    pub(super) fn bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| {
                (b.panel.len() + b.upper.len()) * 16
                    + b.rows.len() * 8
                    + std::mem::size_of::<Block>()
            })
            .sum()
    }
    pub(super) fn solve(&self, rhs: &[C64], q: &[usize], trans: Trans) -> Vec<C64> {
        let mut y: Vec<_> = q.iter().map(|&i| rhs[i]).collect();
        match trans {
            Trans::N => {
                for b in &self.blocks {
                    let w = b.width;
                    for i in 0..w {
                        let mut value = y[b.first + i];
                        for j in 0..i {
                            value -= b.panel[i * w + j] * y[b.first + j];
                        }
                        y[b.first + i] = value;
                    }
                    for (i, &row) in b.rows.iter().enumerate().skip(w) {
                        let mut value = y[row];
                        for j in 0..w {
                            value -= b.panel[i * w + j] * y[b.first + j];
                        }
                        y[row] = value;
                    }
                }
                for b in self.blocks.iter().rev() {
                    let w = b.width;
                    let t = b.rows.len() - w;
                    for i in (0..w).rev() {
                        let mut value = y[b.first + i];
                        for j in i + 1..w {
                            value -= b.panel[i * w + j] * y[b.first + j];
                        }
                        for (j, &row) in b.rows[w..].iter().enumerate() {
                            value -= b.upper[i * t + j] * y[row];
                        }
                        y[b.first + i] = cdiv(value, b.panel[i * w + i]);
                    }
                }
            }
            Trans::T | Trans::H => {
                let op = |z: C64| if trans == Trans::H { z.conj() } else { z };
                for b in &self.blocks {
                    let w = b.width;
                    let t = b.rows.len() - w;
                    for i in 0..w {
                        let mut value = y[b.first + i];
                        for j in 0..i {
                            value -= op(b.panel[j * w + i]) * y[b.first + j];
                        }
                        y[b.first + i] = cdiv(value, op(b.panel[i * w + i]));
                    }
                    for (i, &row) in b.rows.iter().enumerate().skip(w) {
                        let mut value = y[row];
                        for j in 0..w {
                            value -= op(b.upper[j * t + i - w]) * y[b.first + j];
                        }
                        y[row] = value;
                    }
                }
                for b in self.blocks.iter().rev() {
                    let w = b.width;
                    for i in (0..w).rev() {
                        let mut value = y[b.first + i];
                        for j in i + 1..w {
                            value -= op(b.panel[j * w + i]) * y[b.first + j];
                        }
                        for (j, &row) in b.rows.iter().enumerate().skip(w) {
                            value -= op(b.panel[j * w + i]) * y[row];
                        }
                        y[b.first + i] = value;
                    }
                }
            }
        }
        let mut x = vec![C64::new(0., 0.); q.len()];
        for (k, &i) in q.iter().enumerate() {
            x[i] = y[k];
        }
        x
    }
}
