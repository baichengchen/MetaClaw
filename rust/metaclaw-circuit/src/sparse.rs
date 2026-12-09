//! Bounded sparse complex LU: graph ordering is reusable, values are freshly
//! factored. Sparse row maps retain numerical fill; no dense factor is created.
use crate::{Error, Result};
use num_complex::Complex64;
use std::collections::{BTreeMap, BTreeSet};
pub const SOLVER_ID: &str = "rust-sparse-row-lu-md-partial-pivot/1";
const MAX_N: usize = 1024;
const MAX_INPUT: usize = 100_000;
const MAX_FACTOR: usize = 500_000;
fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn magnitude(z: Complex64) -> f64 {
    z.re.hypot(z.im)
}
#[derive(Clone, Debug)]
pub struct SymbolicAnalysis {
    dimension: usize,
    pattern: BTreeSet<(usize, usize)>,
    order: Vec<usize>,
    /// Completed symbolic analyses (one for a constructed reusable owner).
    pub analysis_count: usize,
    /// Numeric factorization attempts after exact structure/value admission;
    /// a singular numeric attempt remains charged when it returns an error.
    pub factorization_count: usize,
}
impl SymbolicAnalysis {
    pub fn analyze(dimension: usize, positions: &[(usize, usize)]) -> Result<Self> {
        if dimension == 0
            || dimension > MAX_N
            || positions.is_empty()
            || positions.len() > MAX_INPUT
        {
            return Err(Error::Budget);
        }
        if positions
            .iter()
            .any(|&(r, c)| r >= dimension || c >= dimension)
        {
            return Err(Error::Dimension);
        }
        let pattern = positions.iter().copied().collect::<BTreeSet<_>>();
        let mut graph = vec![BTreeSet::new(); dimension];
        for &(r, c) in &pattern {
            if r != c {
                graph[r].insert(c);
                graph[c].insert(r);
            }
        }
        let mut active = (0..dimension).collect::<BTreeSet<_>>();
        let mut order = Vec::with_capacity(dimension);
        while !active.is_empty() {
            let node = *active
                .iter()
                .min_by_key(|&&i| (graph[i].len(), i))
                .expect("nonempty symbolic graph");
            let neighbors = graph[node].iter().copied().collect::<Vec<_>>();
            for &i in &neighbors {
                graph[i].remove(&node);
                for &j in &neighbors {
                    if i != j {
                        graph[i].insert(j);
                    }
                }
            }
            graph[node].clear();
            active.remove(&node);
            order.push(node);
            if graph.iter().map(BTreeSet::len).sum::<usize>() > 2 * MAX_FACTOR {
                return Err(Error::Budget);
            }
        }
        Ok(Self {
            dimension,
            pattern,
            order,
            analysis_count: 1,
            factorization_count: 0,
        })
    }
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    pub fn ordering(&self) -> &[usize] {
        &self.order
    }
    pub fn factorize(&mut self, entries: &[(usize, usize, Complex64)]) -> Result<SparseFactor> {
        if entries.is_empty() || entries.len() > MAX_INPUT {
            return Err(Error::Budget);
        }
        let mut pattern = BTreeSet::new();
        let mut original = vec![BTreeMap::<usize, Complex64>::new(); self.dimension];
        for &(r, c, v) in entries {
            if r >= self.dimension || c >= self.dimension {
                return Err(Error::Dimension);
            }
            if !finite(v) {
                return Err(Error::NonFinite);
            }
            pattern.insert((r, c));
            let sum = original[r].entry(c).or_default();
            *sum += v;
            if !finite(*sum) {
                return Err(Error::NonFinite);
            }
        }
        if pattern != self.pattern {
            return Err(Error::InvalidInput(
                "numeric sparse pattern differs from analyzed graph".into(),
            ));
        }
        self.factorization_count = self
            .factorization_count
            .checked_add(1)
            .ok_or(Error::Budget)?;
        let n = self.dimension;
        let mut inverse = vec![0; n];
        for (i, &node) in self.order.iter().enumerate() {
            inverse[node] = i;
        }
        let scales = original
            .iter()
            .map(|row| row.values().fold(0f64, |a, &b| a.max(magnitude(b))))
            .collect::<Vec<_>>();
        if scales.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        if scales.contains(&0.) {
            return Err(Error::Singular);
        }
        let mut rows = vec![BTreeMap::new(); n];
        for (r, row) in original.iter().enumerate() {
            for (&c, &v) in row {
                if v != Complex64::default() {
                    rows[inverse[r]].insert(inverse[c], v / scales[r]);
                }
            }
        }
        let mut swaps = Vec::with_capacity(n);
        for k in 0..n {
            let pivot_row = (k..n)
                .max_by(|&i, &j| {
                    magnitude(*rows[i].get(&k).unwrap_or(&Complex64::default())).total_cmp(
                        &magnitude(*rows[j].get(&k).unwrap_or(&Complex64::default())),
                    )
                })
                .expect("remaining pivot rows");
            let pivot = *rows[pivot_row].get(&k).unwrap_or(&Complex64::default());
            if !finite(pivot) {
                return Err(Error::NonFinite);
            }
            if magnitude(pivot) <= 64. * f64::EPSILON {
                return Err(Error::Singular);
            }
            rows.swap(k, pivot_row);
            swaps.push((k, pivot_row));
            let upper = rows[k]
                .range((k + 1)..)
                .map(|(&j, &v)| (j, v))
                .collect::<Vec<_>>();
            for row in rows.iter_mut().skip(k + 1) {
                let value = *row.get(&k).unwrap_or(&Complex64::default());
                if value == Complex64::default() {
                    continue;
                }
                let factor = value / pivot;
                if !finite(factor) {
                    return Err(Error::NonFinite);
                }
                row.insert(k, factor);
                for &(j, u) in &upper {
                    let value = *row.get(&j).unwrap_or(&Complex64::default()) - factor * u;
                    if !finite(value) {
                        return Err(Error::NonFinite);
                    }
                    if value == Complex64::default() {
                        row.remove(&j);
                    } else {
                        row.insert(j, value);
                    }
                }
            }
            if rows.iter().map(BTreeMap::len).sum::<usize>() > MAX_FACTOR {
                return Err(Error::Budget);
            }
        }
        let input_nonzeros = original.iter().map(BTreeMap::len).sum();
        let factor_nonzeros = rows.iter().map(BTreeMap::len).sum();
        Ok(SparseFactor {
            dimension: n,
            rows,
            original,
            order: self.order.clone(),
            scales,
            swaps,
            input_nonzeros,
            factor_nonzeros,
            symbolic_analysis_count: self.analysis_count,
            numeric_factorization_count: self.factorization_count,
            solver_identity: SOLVER_ID,
        })
    }
}
pub struct SparseFactor {
    dimension: usize,
    rows: Vec<BTreeMap<usize, Complex64>>,
    original: Vec<BTreeMap<usize, Complex64>>,
    order: Vec<usize>,
    scales: Vec<f64>,
    swaps: Vec<(usize, usize)>,
    pub input_nonzeros: usize,
    pub factor_nonzeros: usize,
    pub symbolic_analysis_count: usize,
    pub numeric_factorization_count: usize,
    pub solver_identity: &'static str,
}
impl SparseFactor {
    pub fn solve(&self, rhs: &[Complex64]) -> Result<Vec<Complex64>> {
        let n = self.dimension;
        if rhs.len() != n {
            return Err(Error::Dimension);
        }
        if rhs.iter().any(|&z| !finite(z)) {
            return Err(Error::NonFinite);
        }
        let mut values = self
            .order
            .iter()
            .map(|&i| rhs[i] / self.scales[i])
            .collect::<Vec<_>>();
        if values.iter().any(|&z| !finite(z)) {
            return Err(Error::NonFinite);
        }
        for &(i, j) in &self.swaps {
            values.swap(i, j);
        }
        for i in 0..n {
            let mut v = values[i];
            for (&j, &factor) in self.rows[i].range(..i) {
                v -= factor * values[j];
            }
            values[i] = v;
        }
        for i in (0..n).rev() {
            let mut v = values[i];
            for (&j, &factor) in self.rows[i].range((i + 1)..) {
                v -= factor * values[j];
            }
            values[i] = v / self.rows[i][&i];
        }
        if values.iter().any(|&z| !finite(z)) {
            return Err(Error::NonFinite);
        }
        let mut out = vec![Complex64::default(); n];
        for (i, &old) in self.order.iter().enumerate() {
            out[old] = values[i];
        }
        let mut residual = 0f64;
        let mut scale = 0f64;
        for (i, row) in self.original.iter().enumerate() {
            let mut v = -rhs[i];
            for (&j, &a) in row {
                v += a * out[j];
            }
            residual = residual.hypot(magnitude(v));
            scale = scale.hypot(magnitude(rhs[i]));
        }
        if !residual.is_finite() {
            return Err(Error::NonFinite);
        }
        if residual > 1e-10 * scale.max(f64::MIN_POSITIVE) {
            return Err(Error::NonConverged {
                stage: "sparse LU original-equation residual".into(),
                residual,
            });
        }
        Ok(out)
    }
}
