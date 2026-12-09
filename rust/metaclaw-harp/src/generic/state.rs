//! Staggered Yee state in metric-normalized energy coordinates
//! (`yee_reference.YeeState`, `zero_state`, `validate_state`).
//!
//! `e` is row-major `(ne, lanes)` at the integer clock, `h` is `(nh, lanes)`
//! at the half-step clock; lanes are independent source directions.
use super::error::{GenericError, GenericResult};
use super::mesh::YeeMesh;
use crate::local_coupling::scalar::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct YeeState<T> {
    pub e: Vec<T>,
    pub h: Vec<T>,
    pub lanes: usize,
    pub step: usize,
    pub failed: bool,
}

impl<T: Real> YeeState<T> {
    pub fn zeros(mesh: &YeeMesh, lanes: usize) -> GenericResult<Self> {
        if lanes < 1 {
            return Err(GenericError::value(
                "positive integer source_count required",
            ));
        }
        Ok(Self {
            e: vec![T::ZERO; mesh.ne() * lanes],
            h: vec![T::ZERO; mesh.nh() * lanes],
            lanes,
            step: 0,
            failed: false,
        })
    }

    /// `validate_state`: matching dimensions, not failed, optionally finite.
    pub fn validate(&self, mesh: &YeeMesh, finite: bool) -> GenericResult<()> {
        if self.failed {
            return Err(GenericError::value("invalid Yee state or completed step"));
        }
        if self.lanes < 1
            || self.e.len() != mesh.ne() * self.lanes
            || self.h.len() != mesh.nh() * self.lanes
            || (finite
                && (self.e.iter().any(|x| !x.is_finite()) || self.h.iter().any(|x| !x.is_finite())))
        {
            return Err(GenericError::value(
                "finite contiguous matching FP32/FP64 electric/magnetic state required",
            ));
        }
        Ok(())
    }

    pub fn is_zero(&self) -> bool {
        self.e.iter().all(|&x| x == T::ZERO) && self.h.iter().all(|&x| x == T::ZERO)
    }

    /// Exact widening/rounding copy (`astype`).
    pub fn cast<W: Real>(&self) -> YeeState<W> {
        YeeState {
            e: self.e.iter().map(|&x| W::from_f64(x.to_f64())).collect(),
            h: self.h.iter().map(|&x| W::from_f64(x.to_f64())).collect(),
            lanes: self.lanes,
            step: self.step,
            failed: self.failed,
        }
    }
}

/// `zero_state(mesh, source_count, dtype)`.
pub fn zero_state<T: Real>(mesh: &YeeMesh, source_count: usize) -> GenericResult<YeeState<T>> {
    YeeState::zeros(mesh, source_count)
}

/// FP64 diagnostic modified energy `E^2/2 + H^2/2 - dt/2 H.(C e)` per lane;
/// `curl` keeps its stored precision and is widened (SciPy upcasting).
/// Reductions follow NumPy `sum(axis=0)` (see [`axis0_sums`]).
pub fn modified_energy<T: Real, V: Real>(
    curl: &super::csr::Csr<V>,
    state: &YeeState<T>,
    dt_s: f64,
) -> Vec<f64> {
    let lanes = state.lanes;
    let e: Vec<f64> = state.e.iter().map(|x| x.to_f64()).collect();
    let h: Vec<f64> = state.h.iter().map(|x| x.to_f64()).collect();
    let ce = curl.cast::<f64>().matvec_lanes(&e, lanes);
    let ee: Vec<f64> = e.iter().map(|x| x * x).collect();
    let hh: Vec<f64> = h.iter().map(|x| x * x).collect();
    let hc: Vec<f64> = h.iter().zip(&ce).map(|(a, b)| a * b).collect();
    let (se, sh, sc) = (
        axis0_sums(&ee, lanes),
        axis0_sums(&hh, lanes),
        axis0_sums(&hc, lanes),
    );
    (0..lanes)
        .map(|l| 0.5 * se[l] + 0.5 * sh[l] - 0.5 * dt_s * sc[l])
        .collect()
}

/// NumPy contiguous `add.reduce`: pairwise blocks of 128 with eight
/// unrolled partial sums (`pairwise_sum_DOUBLE`).
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for (j, slot) in r.iter_mut().enumerate() {
                *slot += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// NumPy `sum(axis=0)` of a C-contiguous `(rows, lanes)` array: one lane
/// coalesces to a pairwise contiguous reduction; several lanes accumulate
/// rows sequentially per lane.
pub fn axis0_sums(values: &[f64], lanes: usize) -> Vec<f64> {
    if lanes == 1 {
        return vec![pairwise_sum(values)];
    }
    let mut out = vec![0f64; lanes];
    for row in values.chunks_exact(lanes) {
        for (o, v) in out.iter_mut().zip(row) {
            *o += v;
        }
    }
    out
}
