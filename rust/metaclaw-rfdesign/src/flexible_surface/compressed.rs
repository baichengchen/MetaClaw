//! Original geometrical block partition and discarded-Frobenius SVD admission.
//! Accurate near blocks stay dense. Compression never changes integration.
use super::{C, Error, Result, Vec3, compile::Discretization, math::*};
use nalgebra::{Complex, DMatrix, linalg::SVD};
#[derive(Clone, Debug)]
pub struct Grouping {
    pub order: Vec<usize>,
    pub groups: Vec<Vec<usize>>,
    pub bounds: Vec<(Vec3, Vec3)>,
}
pub fn groups(d: &Discretization, block: usize) -> Result<Grouping> {
    if !(12..=4096).contains(&block) {
        return Err(Error::domain(
            "Compression block size must be 12 through 4096",
        ));
    }
    let nd = d.basis.count();
    let nc = d.conductor_basis_indices.len();
    let n = nc + 2 * nd;
    let ids: Vec<usize> = d
        .conductor_basis_indices
        .iter()
        .copied()
        .chain(0..nd)
        .chain(0..nd)
        .collect();
    let centers: Vec<Vec3> = ids
        .iter()
        .map(|&id| {
            let edge = d.basis.basis_edges[id];
            scale(
                add(d.basis.vertices_m[edge[0]], d.basis.vertices_m[edge[1]]),
                0.5,
            )
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        centers[a][0]
            .total_cmp(&centers[b][0])
            .then(centers[a][1].total_cmp(&centers[b][1]))
            .then(centers[a][2].total_cmp(&centers[b][2]))
    });
    let groups: Vec<Vec<usize>> = order.chunks(block).map(<[usize]>::to_vec).collect();
    let bounds = groups
        .iter()
        .map(|group| {
            let mut min = [f64::INFINITY; 3];
            let mut max = [f64::NEG_INFINITY; 3];
            for &row in group {
                for t in d.basis.basis_triangles[ids[row]] {
                    for p in d.basis.triangle_vertices_m[t] {
                        for j in 0..3 {
                            min[j] = min[j].min(p[j]);
                            max[j] = max[j].max(p[j]);
                        }
                    }
                }
            }
            (min, max)
        })
        .collect();
    Ok(Grouping {
        order,
        groups,
        bounds,
    })
}
pub fn near(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> bool {
    let gap = std::array::from_fn(|i| (a.0[i] - b.1[i]).max(b.0[i] - a.1[i]).max(0.));
    norm(gap) <= norm(sub(a.1, a.0)).max(norm(sub(b.1, b.0)))
}
#[derive(Clone, Debug)]
pub struct StoredBlock {
    pub rows: Vec<usize>,
    pub columns: Vec<usize>,
    pub left: Vec<C>,
    pub right: Option<Vec<C>>,
    pub rank: usize,
    pub near: bool,
    pub preconditioner: bool,
    pub discarded_relative_frobenius: f64,
}
impl StoredBlock {
    pub fn bytes(&self) -> usize {
        16 * (self.left.len() + self.right.as_ref().map_or(0, Vec::len))
    }
    pub fn entry(&self, row: usize, column: usize) -> C {
        if let Some(right) = &self.right {
            (0..self.rank).fold(C::ZERO, |s, k| {
                s + self.left[row * self.rank + k] * right[k * self.columns.len() + column]
            })
        } else {
            self.left[row * self.columns.len() + column]
        }
    }
}
#[allow(clippy::too_many_arguments)]
pub fn store(
    rows: Vec<usize>,
    columns: Vec<usize>,
    dense: Vec<C>,
    close: bool,
    preconditioner: bool,
    tolerance: f64,
    max_workspace_bytes: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<StoredBlock> {
    let (m, n) = (rows.len(), columns.len());
    if m == 0
        || n == 0
        || m.checked_mul(n) != Some(dense.len())
        || dense.iter().any(|v| !v.finite())
        || !tolerance.is_finite()
        || !(0.0..1.).contains(&tolerance)
        || tolerance == 0.
    {
        return Err(Error::domain(
            "Compression block shape, values or tolerance invalid",
        ));
    }
    let check = || {
        if cancel() {
            Err(Error {
                code: "cancelled",
                message: "Surface block compression cancelled".into(),
            })
        } else {
            Ok(())
        }
    };
    check()?;
    let mut block = StoredBlock {
        rows,
        columns,
        left: dense,
        right: None,
        rank: m.min(n),
        near: close,
        preconditioner,
        discarded_relative_frobenius: 0.,
    };
    if block.bytes() > max_workspace_bytes {
        return Err(Error::domain("Dense block exceeds declared array budget"));
    }
    if close {
        return Ok(block);
    }
    // Input, owned SVD copy, bidiagonal workspace and full factors are bounded
    // before allocation. This is array accounting, not a process hard limit.
    let k = m.min(n);
    let workspace = m
        .checked_mul(n)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| m.checked_mul(k).and_then(|u| v.checked_add(u)))
        .and_then(|v| n.checked_mul(k).and_then(|u| v.checked_add(u)))
        .and_then(|v| v.checked_mul(16));
    if workspace.is_none_or(|v| v > max_workspace_bytes) {
        return Err(Error::domain("SVD workspace exceeds declared array budget"));
    }
    let matrix =
        DMatrix::from_row_iterator(m, n, block.left.iter().map(|v| Complex::new(v.0, v.1)));
    let decomposition = SVD::try_new(matrix, true, true, f64::EPSILON, 100_000)
        .ok_or_else(|| Error::numerical("Complex block SVD did not converge within its bound"))?;
    check()?;
    let singular = decomposition.singular_values;
    if singular.iter().any(|v| !v.is_finite() || *v < 0.) {
        return Err(Error::numerical("Nonfinite block singular values"));
    }
    let mut tail = vec![0.; k + 1];
    for i in (0..k).rev() {
        tail[i] = tail[i + 1] + singular[i] * singular[i];
    }
    let total = tail[0].sqrt();
    if !total.is_finite() {
        return Err(Error::numerical("Block Frobenius norm overflow"));
    }
    let rank = if total == 0. {
        1
    } else {
        tail.iter()
            .position(|v| *v <= (tolerance * total).powi(2))
            .unwrap_or(k)
            .max(1)
    };
    if rank * (m + n) >= m * n {
        return Ok(block);
    }
    let u = decomposition
        .u
        .ok_or_else(|| Error::numerical("SVD left factors absent"))?;
    let right = decomposition
        .v_t
        .ok_or_else(|| Error::numerical("SVD right factors absent"))?;
    let mut left = Vec::with_capacity(m * rank);
    let mut rt = Vec::with_capacity(rank * n);
    for row in 0..m {
        for r in 0..rank {
            let v = u[(row, r)] * singular[r];
            left.push(C(v.re, v.im));
        }
    }
    for r in 0..rank {
        for col in 0..n {
            let v = right[(r, col)];
            rt.push(C(v.re, v.im));
        }
    }
    if left.iter().chain(&rt).any(|v| !v.finite()) {
        return Err(Error::numerical("Nonfinite compressed factor"));
    }
    block.left = left;
    block.right = Some(rt);
    block.rank = rank;
    block.discarded_relative_frobenius = if total == 0. {
        0.
    } else {
        tail[rank].sqrt() / total
    };
    Ok(block)
}
pub fn action(
    blocks: &[StoredBlock],
    n: usize,
    x: &[C],
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<C>> {
    if x.len() != n || x.iter().any(|v| !v.finite()) {
        return Err(Error::domain(
            "Compressed operator vector differs from owned dimensions",
        ));
    }
    let mut out = vec![C::ZERO; n];
    for block in blocks {
        if cancel() {
            return Err(Error {
                code: "cancelled",
                message: "Compressed surface action cancelled".into(),
            });
        }
        if block.rows.iter().chain(&block.columns).any(|&i| i >= n) {
            return Err(Error::domain("Stored block index outside operator"));
        }
        let shape_valid = if let Some(right) = &block.right {
            block.rank > 0
                && block.rank <= block.rows.len().min(block.columns.len())
                && block.rows.len().checked_mul(block.rank) == Some(block.left.len())
                && block.rank.checked_mul(block.columns.len()) == Some(right.len())
        } else {
            block.rows.len().checked_mul(block.columns.len()) == Some(block.left.len())
        };
        if !shape_valid {
            return Err(Error::domain("Stored compressed block dimensions changed"));
        }
        if let Some(right) = &block.right {
            let mut inner = vec![C::ZERO; block.rank];
            for (r, y) in inner.iter_mut().enumerate() {
                for (j, &col) in block.columns.iter().enumerate() {
                    *y = *y + right[r * block.columns.len() + j] * x[col];
                }
            }
            for (i, &row) in block.rows.iter().enumerate() {
                for (r, &y) in inner.iter().enumerate() {
                    out[row] = out[row] + block.left[i * block.rank + r] * y;
                }
            }
        } else {
            for (i, &row) in block.rows.iter().enumerate() {
                for (j, &col) in block.columns.iter().enumerate() {
                    out[row] = out[row] + block.left[i * block.columns.len() + j] * x[col];
                }
            }
        }
    }
    if out.iter().any(|v| !v.finite()) {
        return Err(Error::numerical("Compressed operator product nonfinite"));
    }
    Ok(out)
}
