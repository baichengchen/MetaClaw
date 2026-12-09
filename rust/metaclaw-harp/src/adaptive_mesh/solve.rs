//! Small-mesh reference direct solver for [`super::direct_solutions`]:
//! reverse Cuthill-McKee ordering and banded LU with partial pivoting.
//!
//! The Python original uses scipy `splu` ("small meshes only"). This solver is
//! the Rust stand-in for tests and positive controls; its rounding differs
//! from SuperLU, so solutions agree to the conditioning of the system, not
//! bitwise. Production harmonic solves belong to the harmonic executor.
use std::collections::VecDeque;

use super::indicator::{Factorization, Factorizer};
use super::numeric::C64;
use super::sparse::Csr;
use super::{Result, error};

/// Reverse Cuthill-McKee ordering of the symmetrized pattern; returns the
/// original index of each new position.
pub fn reverse_cuthill_mckee(matrix: &Csr<C64>) -> Vec<usize> {
    let n = matrix.rows;
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (r, c, _) in matrix.triplets() {
        if r != c {
            adjacency[r].push(c);
            adjacency[c].push(r);
        }
    }
    for list in &mut adjacency {
        list.sort_unstable();
        list.dedup();
    }
    let degree: Vec<usize> = adjacency.iter().map(Vec::len).collect();
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut by_degree: Vec<usize> = (0..n).collect();
    by_degree.sort_by_key(|&v| (degree[v], v));
    for &start in &by_degree {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut queue = VecDeque::from([start]);
        while let Some(v) = queue.pop_front() {
            order.push(v);
            let mut next: Vec<usize> = adjacency[v]
                .iter()
                .copied()
                .filter(|&w| !visited[w])
                .collect();
            next.sort_by_key(|&w| (degree[w], w));
            for w in next {
                visited[w] = true;
                queue.push_back(w);
            }
        }
    }
    order.reverse();
    order
}

/// Banded LU factors of one permuted matrix.
struct BandLu {
    n: usize,
    kl: usize,
    width: usize,
    upper: Vec<C64>,
    lower: Vec<C64>,
    pivot: Vec<usize>,
}

impl BandLu {
    fn new(matrix: &Csr<C64>, order: &[usize]) -> Result<Self> {
        let n = matrix.rows;
        let mut position = vec![0; n];
        for (new, &old) in order.iter().enumerate() {
            position[old] = new;
        }
        let entries: Vec<(usize, usize, C64)> = matrix
            .triplets()
            .into_iter()
            .map(|(r, c, v)| (position[r], position[c], v))
            .collect();
        let (mut kl, mut ku) = (0, 0);
        for &(r, c, _) in &entries {
            kl = kl.max(r.saturating_sub(c));
            ku = ku.max(c.saturating_sub(r));
        }
        // Row i stores columns i - kl ..= i + ku + kl (pivoting fill).
        let width = 2 * kl + ku + 1;
        let zero = C64::new(0., 0.);
        let mut upper = vec![zero; n * width];
        for &(r, c, v) in &entries {
            upper[r * width + c + kl - r] += v;
        }
        let mut lower = vec![zero; n * kl.max(1)];
        let mut pivot = vec![0; n];
        let at = |r: usize, c: usize| r * width + c + kl - r;
        for k in 0..n {
            let last_row = (k + kl).min(n - 1);
            let last_col = (k + ku + kl).min(n - 1);
            let mut p = k;
            let mut best = upper[at(k, k)].norm();
            for r in k + 1..=last_row {
                let value = upper[at(r, k)].norm();
                if value > best {
                    best = value;
                    p = r;
                }
            }
            if best.is_nan() || best <= 0. || best.is_infinite() {
                return Err(error("singular or non-finite matrix in the banded LU"));
            }
            pivot[k] = p;
            if p != k {
                for c in k..=last_col {
                    upper.swap(at(k, c), at(p, c));
                }
            }
            let diagonal = upper[at(k, k)];
            for r in k + 1..=last_row {
                let factor = upper[at(r, k)] / diagonal;
                lower[k * kl + (r - k - 1)] = factor;
                upper[at(r, k)] = zero;
                if factor != zero {
                    for c in k + 1..=last_col {
                        let update = factor * upper[at(k, c)];
                        upper[at(r, c)] -= update;
                    }
                }
            }
        }
        Ok(Self {
            n,
            kl,
            width,
            upper,
            lower,
            pivot,
        })
    }

    fn solve_in_place(&self, b: &mut [C64]) {
        let (n, kl, width) = (self.n, self.kl, self.width);
        for k in 0..n {
            b.swap(k, self.pivot[k]);
            let bk = b[k];
            let last = (k + kl).min(n - 1);
            let multipliers = &self.lower[k * kl..];
            for (br, l) in b[k + 1..=last].iter_mut().zip(multipliers) {
                *br -= l * bk;
            }
        }
        for k in (0..n).rev() {
            let last = (k + width - 1 - kl).min(n - 1);
            // Row k stores column c at k * width + c + kl - k.
            let row = &self.upper[k * width + kl + 1..];
            let mut sum = b[k];
            for (u, bc) in row.iter().zip(&b[k + 1..=last]) {
                sum -= u * bc;
            }
            b[k] = sum / self.upper[k * width + kl];
        }
    }
}

/// Factors of `A` and of `A^T`, each in its own reverse Cuthill-McKee order.
pub struct BandedFactor {
    order: Vec<usize>,
    forward: BandLu,
    transpose_order: Vec<usize>,
    transpose: BandLu,
}

fn permuted_solve(order: &[usize], lu: &BandLu, rhs: &[C64]) -> Result<Vec<C64>> {
    if rhs.len() != order.len() {
        return Err(error("right-hand side length differs from the matrix"));
    }
    let mut b: Vec<C64> = order.iter().map(|&old| rhs[old]).collect();
    lu.solve_in_place(&mut b);
    let mut x = vec![C64::new(0., 0.); b.len()];
    for (new, &old) in order.iter().enumerate() {
        x[old] = b[new];
    }
    Ok(x)
}

impl Factorization for BandedFactor {
    fn solve(&self, rhs: &[C64]) -> Result<Vec<C64>> {
        permuted_solve(&self.order, &self.forward, rhs)
    }

    fn solve_transpose(&self, rhs: &[C64]) -> Result<Vec<C64>> {
        permuted_solve(&self.transpose_order, &self.transpose, rhs)
    }
}

/// Reverse Cuthill-McKee banded LU (small meshes only).
#[derive(Clone, Copy, Debug, Default)]
pub struct BandedLu;

impl Factorizer for BandedLu {
    type Factor = BandedFactor;

    fn factor(&self, matrix: &Csr<C64>) -> Result<BandedFactor> {
        if matrix.rows != matrix.cols || matrix.rows == 0 {
            return Err(error("a nonempty square matrix is required"));
        }
        let transposed = matrix.transpose();
        let order = reverse_cuthill_mckee(matrix);
        let transpose_order = reverse_cuthill_mckee(&transposed);
        Ok(BandedFactor {
            forward: BandLu::new(matrix, &order)?,
            transpose: BandLu::new(&transposed, &transpose_order)?,
            order,
            transpose_order,
        })
    }
}
