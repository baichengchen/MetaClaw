//! Bounded exact-matrix reuse for the coupled local Schur solve
//! (`schur_cache.py`). Only a factor and its immutable compatibility inputs
//! are retained; no candidate field, source history, basis or result. Matching
//! is exact, never a tolerance-based approximation to an edited operator.
//!
//! Byte accounting is Rust-owned: Python charges `sys.getsizeof` CPython
//! object sizes for the compatibility key, while this owner charges the
//! struct plus its heap payload (see [`BoundedSchurCache::compatibility_bytes`]).
//! Matrix and factor bytes are identical (`n*n*itemsize` each).
use super::dense::{LocalError, LocalResult};
use super::scalar::{Precisioned, Real, cholesky};
use std::sync::Arc;

pub const REVISION: &str = "exact-local-schur-cache/3";
pub const FORMULATION: &str = "tierens_modified_storage_local_e_schur/1";
pub const MAX_CACHE_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_CACHE_ENTRIES: usize = 16;

#[derive(Clone, Debug, PartialEq)]
pub struct SchurCompatibility {
    pub region_id: String,
    pub indices: Vec<usize>,
    pub axes_m: Vec<Vec<f64>>,
    pub dt_s: f64,
    pub formulation: String,
    pub precision: String,
}
impl SchurCompatibility {
    pub fn new(
        region_id: &str,
        indices: &[usize],
        axes_m: &[Vec<f64>],
        dt_s: f64,
        precision: &str,
    ) -> LocalResult<Self> {
        Self {
            region_id: region_id.into(),
            indices: indices.to_vec(),
            axes_m: axes_m.to_vec(),
            dt_s,
            formulation: FORMULATION.into(),
            precision: precision.into(),
        }
        .validated()
    }
    /// Re-run admission after a field change (Python `dataclasses.replace`).
    pub fn validated(self) -> LocalResult<Self> {
        if self.region_id.is_empty()
            || self.indices.is_empty()
            || self.indices.windows(2).any(|w| w[0] >= w[1])
            || !self.dt_s.is_finite()
            || self.dt_s <= 0.
            || !matches!(self.precision.as_str(), "float32" | "float64")
            || self.formulation != FORMULATION
            || self.axes_m.len() != 3
            || self.axes_m.iter().any(|a| {
                a.len() < 2
                    || a.iter().any(|x| !x.is_finite())
                    || a.windows(2).any(|w| w[1] - w[0] <= 0.)
            })
        {
            return Err(LocalError::Value(
                "Actual ordered region, Cartesian mesh, positive clock and admitted formulation are required",
            ));
        }
        Ok(self)
    }
}

/// Lower Cholesky factor in its factor precision, row-major with zero upper.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseFactor {
    pub n: usize,
    pub lower: Precisioned,
}
impl DenseFactor {
    pub fn nbytes(&self) -> usize {
        self.lower.nbytes()
    }
    pub fn factor<F: Real>(matrix: &[F], n: usize) -> LocalResult<Self> {
        let lower = cholesky(matrix, n).ok_or(LocalError::Arithmetic(
            "local Schur matrix is not positive definite",
        ))?;
        Ok(Self {
            n,
            lower: F::wrap(lower),
        })
    }
    pub fn view<F: Real>(&self) -> Option<&[F]> {
        F::view(&self.lower)
    }
    /// Count of nonzero lower-triangle entries (`np.count_nonzero(np.tril(L))`).
    pub fn nonzeros(&self) -> usize {
        self.lower.to_f64().iter().filter(|x| **x != 0.).count()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CacheReceipt {
    pub action: &'static str,
    pub resident_bytes: usize,
    pub cache_revision: &'static str,
    pub reason: &'static str,
}

struct Entry {
    key: SchurCompatibility,
    matrix: Precisioned,
    factor: Arc<DenseFactor>,
}

pub struct BoundedSchurCache {
    memory_limit_bytes: usize,
    max_entries: usize,
    entries: Vec<Entry>,
    pub reuses: usize,
    pub rebuilds: usize,
    pub evictions: usize,
}
impl Default for BoundedSchurCache {
    fn default() -> Self {
        Self::new(MAX_CACHE_BYTES, MAX_CACHE_ENTRIES).expect("default ceilings")
    }
}
impl BoundedSchurCache {
    /// Limits may only tighten the 128 MiB / 16 entry ceiling.
    pub fn new(memory_limit_bytes: usize, max_entries: usize) -> LocalResult<Self> {
        if memory_limit_bytes == 0
            || memory_limit_bytes > MAX_CACHE_BYTES
            || max_entries == 0
            || max_entries > MAX_CACHE_ENTRIES
        {
            return Err(LocalError::Value(
                "Cache limits may tighten the 128 MiB / 16 entry ceiling",
            ));
        }
        Ok(Self {
            memory_limit_bytes,
            max_entries,
            entries: Vec::new(),
            reuses: 0,
            rebuilds: 0,
            evictions: 0,
        })
    }
    /// Conservative Rust storage of one key: struct plus heap payloads.
    pub fn compatibility_bytes(key: &SchurCompatibility) -> usize {
        core::mem::size_of::<SchurCompatibility>()
            + key.region_id.len()
            + key.formulation.len()
            + key.precision.len()
            + key.indices.len() * core::mem::size_of::<usize>()
            + key
                .axes_m
                .iter()
                .map(|a| core::mem::size_of::<Vec<f64>>() + 8 * a.len())
                .sum::<usize>()
    }
    pub fn resident_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|e| e.matrix.nbytes() + e.factor.nbytes() + Self::compatibility_bytes(&e.key))
            .sum()
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// Exact-match reuse (moved to most recent) or eviction then rebuild.
    pub fn prepare<F: Real>(
        &mut self,
        compatibility: &SchurCompatibility,
        matrix: &[F],
        n: usize,
    ) -> LocalResult<(Arc<DenseFactor>, CacheReceipt)> {
        let symmetric = (0..n).all(|i| (0..i).all(|j| matrix[i * n + j] == matrix[j * n + i]));
        if compatibility.precision != F::NAME
            || n == 0
            || n > 2048
            || matrix.len() != n * n
            || compatibility.indices.len() != n
            || matrix.iter().any(|x| !x.is_finite())
            || !symmetric
        {
            return Err(LocalError::Value(
                "A bounded precision-matched Schur matrix and matching compatibility inputs are required",
            ));
        }
        let entry_bytes = 2 * n * n * F::BYTES + Self::compatibility_bytes(compatibility);
        if entry_bytes > self.memory_limit_bytes {
            return Err(LocalError::Memory(
                "Factor and exact compatibility matrix exceed cache admission",
            ));
        }
        if let Some(index) = self.entries.iter().position(|e| {
            &e.key == compatibility && F::view(&e.matrix).is_some_and(|m| m == matrix)
        }) {
            let entry = self.entries.remove(index);
            let factor = Arc::clone(&entry.factor);
            self.entries.push(entry);
            self.reuses += 1;
            return Ok((
                factor,
                CacheReceipt {
                    action: "reuse",
                    resident_bytes: self.resident_bytes(),
                    cache_revision: REVISION,
                    reason: "Exact same local Schur matrix, ordering, mesh, clock and formulation",
                },
            ));
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.resident_bytes() + entry_bytes > self.memory_limit_bytes)
        {
            self.entries.remove(0);
            self.evictions += 1;
        }
        let factor = Arc::new(DenseFactor::factor(matrix, n)?);
        self.entries.push(Entry {
            key: compatibility.clone(),
            matrix: F::wrap(matrix.to_vec()),
            factor: Arc::clone(&factor),
        });
        self.rebuilds += 1;
        Ok((
            factor,
            CacheReceipt {
                action: "rebuild",
                resident_bytes: self.resident_bytes(),
                cache_revision: REVISION,
                reason: "No retained exactly compatible local Schur factor",
            },
        ))
    }
}
