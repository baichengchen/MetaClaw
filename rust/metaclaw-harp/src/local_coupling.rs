//! Bounded CPU antenna local Schur and authoritative reduced-coordinate math.
//!
//! Equations follow `antenna.py::_prepare_local`,
//! `antenna_response.projected_maps`, and `native/antenna_cpu.cpp`.
//! All matrices are row-major FP64. The represented E/H fields and local source
//! vector use FP32, including the CPU terminal's FP32 product before accumulation.
//! The scalar APIs do not schedule Yee/CPML, select a basis, qualify a trajectory,
//! or admit a Hybrid/Reduced solver mode. Callers must supply unstretched support without
//! local copper auxiliary states and execute the exterior updates in the original
//! order. The allocating step API remains available; [`LocalEvaluator`] reuses
//! bounded buffers and returns borrowed outputs. The frozen Direct implementation
//! is independent. [`hybrid`] adds a separately validated CPU full-grid executor
//! for explicit local partitions, with strict coupling refusals. It does not
//! qualify an antenna, select ranks or enable installed Hybrid/Reduced modes.
//!
//! The closed-PEC descriptor stack ported from the Python solver lives beside
//! it: passive descriptors and midpoint factors ([`descriptor`]), causal
//! responses ([`response`]), congruence reduction ([`reduction`]), reuse
//! contracts ([`reuse`]), the exact Schur cache ([`schur_cache`]), complete
//! sparse factors ([`sparse_factor`]), the Tierens hybrid stepper and its
//! native kernel ([`closed_pec`]), the reduced embedding ([`reduced_hybrid`]),
//! the 1D manufactured interface ([`interface_1d`]), geometry-edit reuse
//! ([`geometry_reuse`]) and the antenna response policy ([`antenna_policy`]).
//! Parity: `tests/local_coupling_gap_parity.rs`.

use crate::Error;

mod evaluator;
pub use evaluator::{LocalEvaluator, LocalStepRef};
pub mod antenna_policy;
pub mod basis;
pub mod closed_pec;
pub mod dense;
pub mod descriptor;
pub mod float64;
pub mod geometry_reuse;
pub mod hybrid;
pub mod incremental;
pub mod interface_1d;
pub mod invariance;
pub mod outputs;
pub mod partition;
pub mod physical;
pub mod preparation;
pub mod qualification;
pub mod reduced_hybrid;
pub mod reduction;
pub mod response;
pub mod reuse;
pub mod scalar;
pub mod scattering;
pub mod schur_cache;
pub mod sparse_factor;

pub const MAX_LOCAL_STATES: usize = 512;
pub const RESISTANCE_OHM: f64 = 50.;

#[derive(Clone, Debug)]
pub struct LocalOperator {
    n: usize,
    nh: usize,
    dt: f64,
    curl: Vec<f64>,
    source: Vec<f32>,
    source_geometry: Vec<f64>,
    physical_loss: Vec<f64>,
    schur: Vec<f64>,
    old_action: Vec<f64>,
    inverse: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct ReducedMaps<'a> {
    operator: &'a LocalOperator,
    n: usize,
    nh: usize,
    rank: usize,
    basis: Vec<f64>,
    old: Vec<f64>,
    magnetic: Vec<f64>,
    source: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct LocalStep {
    pub electric: Vec<f32>,
    pub magnetic: Vec<f32>,
    /// Retained FP64 solution used by magnetic correction before E is rounded.
    pub unrounded_electric: Vec<f64>,
    pub reduced_state: Vec<f64>,
    /// New terminal voltage, midpoint voltage, current, source voltage.
    pub terminal: [f64; 4],
}

fn finite(values: &[f64]) -> Result<(), Error> {
    if values.iter().any(|x| !x.is_finite()) {
        Err(Error::NonFinite)
    } else {
        Ok(())
    }
}

// Small dense operations retain left-to-right scalar reductions. Preparation
// roundoff can differ from BLAS; the fixture bounds it separately from FP32 state.
fn multiply(a: &[f64], b: &[f64], rows: usize, inner: usize, columns: usize) -> Vec<f64> {
    let mut out = vec![0.; rows * columns];
    for (i, row) in out.chunks_mut(columns).enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            for k in 0..inner {
                *value += a[i * inner + k] * b[k * columns + j];
            }
        }
    }
    out
}

fn transpose(a: &[f64], rows: usize, columns: usize) -> Vec<f64> {
    let mut out = vec![0.; a.len()];
    for (i, row) in a.chunks(columns).enumerate().take(rows) {
        for (j, value) in row.iter().enumerate() {
            out[j * rows + i] = *value;
        }
    }
    out
}

fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>, Error> {
    let mut lower = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut value = a[i * n + j];
            for k in 0..j {
                value -= lower[i * n + k] * lower[j * n + k];
            }
            if i == j {
                if !value.is_finite() || value <= 0. {
                    return Err(Error::InvalidCoefficient);
                }
                lower[i * n + j] = value.sqrt();
            } else {
                lower[i * n + j] = value / lower[j * n + j];
            }
        }
    }
    Ok(lower)
}

fn inverse_from_cholesky(lower: &[f64], n: usize) -> Vec<f64> {
    let mut inverse = vec![0.; n * n];
    for column in 0..n {
        let mut x = vec![0.; n];
        for i in 0..n {
            let mut value = if i == column { 1. } else { 0. };
            for j in 0..i {
                value -= lower[i * n + j] * x[j];
            }
            x[i] = value / lower[i * n + i];
        }
        for i in (0..n).rev() {
            let mut value = x[i];
            for j in i + 1..n {
                value -= lower[j * n + i] * x[j];
            }
            x[i] = value / lower[i * n + i];
        }
        for (i, value) in x.into_iter().enumerate() {
            inverse[i * n + column] = value;
        }
    }
    inverse
}

// Partial-pivot LU, matching the solve family used by numpy.linalg.solve.
fn solve(a: &[f64], rhs: &[f64], n: usize, columns: usize) -> Result<Vec<f64>, Error> {
    let mut a = a.to_vec();
    let mut x = rhs.to_vec();
    for k in 0..n {
        let mut pivot = k;
        for i in k + 1..n {
            if a[i * n + k].abs() > a[pivot * n + k].abs() {
                pivot = i;
            }
        }
        if a[pivot * n + k] == 0. {
            return Err(Error::InvalidCoefficient);
        }
        for j in 0..n {
            a.swap(k * n + j, pivot * n + j);
        }
        for j in 0..columns {
            x.swap(k * columns + j, pivot * columns + j);
        }
        for i in k + 1..n {
            let factor = a[i * n + k] / a[k * n + k];
            a[i * n + k] = factor;
            for j in k + 1..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            for j in 0..columns {
                x[i * columns + j] -= factor * x[k * columns + j];
            }
        }
    }
    for i in (0..n).rev() {
        for column in 0..columns {
            let mut value = x[i * columns + column];
            for j in i + 1..n {
                value -= a[i * n + j] * x[j * columns + column];
            }
            x[i * columns + column] = value / a[i * n + i];
        }
    }
    finite(&x)?;
    Ok(x)
}

impl LocalOperator {
    /// Construct A=I+K+L+D and B=I+K-L-D with K=(dt C)^T(dt C)/4,
    /// L=dt gg^T/(2*50), D=diag(dt loss/2), exactly as original preparation.
    /// `source` is the original FP64 geometry vector; forcing uses its FP32 cast.
    pub fn prepare(
        n: usize,
        nh: usize,
        dt: f64,
        curl: &[f64],
        source: &[f64],
        loss: &[f64],
    ) -> Result<Self, Error> {
        if n == 0
            || n > MAX_LOCAL_STATES
            || nh == 0
            || nh > 4 * n
            || curl.len() != nh * n
            || source.len() != n
            || loss.len() != n
        {
            return Err(Error::Shape);
        }
        if !dt.is_finite() || dt <= 0. {
            return Err(Error::InvalidClock);
        }
        finite(curl)?;
        finite(source)?;
        finite(loss)?;
        if loss.iter().any(|x| *x < 0.) {
            return Err(Error::InvalidCoefficient);
        }
        let source_f32: Vec<_> = source.iter().map(|x| *x as f32).collect();
        if source_f32.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut schur = vec![0.; n * n];
        let mut old_action = vec![0.; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut k = 0.;
                for q in 0..nh {
                    k += (dt * curl[q * n + i]) * (dt * curl[q * n + j]);
                }
                k *= 0.25;
                let load = dt * (source[i] * source[j]) / (2. * RESISTANCE_OHM);
                let damping = if i == j { dt * loss[i] / 2. } else { 0. };
                let base = if i == j { 1. + k } else { k };
                schur[i * n + j] = (base + load) + damping;
                old_action[i * n + j] = (base - load) - damping;
            }
        }
        finite(&schur)?;
        finite(&old_action)?;
        let inverse = inverse_from_cholesky(&cholesky(&schur, n)?, n);
        finite(&inverse)?;
        Ok(Self {
            n,
            nh,
            dt,
            curl: curl.to_vec(),
            source: source_f32,
            source_geometry: source.to_vec(),
            physical_loss: loss.to_vec(),
            schur,
            old_action,
            inverse,
        })
    }

    pub fn schur(&self) -> &[f64] {
        &self.schur
    }
    pub fn old_action(&self) -> &[f64] {
        &self.old_action
    }
    pub fn inverse(&self) -> &[f64] {
        &self.inverse
    }

    fn validate_fields(
        &self,
        e: &[f32],
        old_h: &[f32],
        explicit_h: &[f32],
        source: f64,
    ) -> Result<(), Error> {
        if e.len() != self.n || old_h.len() != self.nh || explicit_h.len() != self.nh {
            return Err(Error::Shape);
        }
        if !source.is_finite()
            || e.iter()
                .chain(old_h)
                .chain(explicit_h)
                .any(|x| !x.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(())
    }

    /// Apply the full local inverse after the exterior explicit H update.
    pub fn step(
        &self,
        old_e: &[f32],
        old_h: &[f32],
        explicit_h: &[f32],
        source: f64,
    ) -> Result<LocalStep, Error> {
        self.validate_fields(old_e, old_h, explicit_h, source)?;
        let mut rhs = vec![0.; self.n];
        for (j, rhs) in rhs.iter_mut().enumerate() {
            for (q, old) in old_e.iter().enumerate() {
                *rhs += self.old_action[j * self.n + q] * f64::from(*old);
            }
            let mut before = 0.;
            let mut after = 0.;
            for q in 0..self.nh {
                before += self.curl[q * self.n + j] * f64::from(old_h[q]);
                after += self.curl[q * self.n + j] * f64::from(explicit_h[q]);
            }
            *rhs += self.dt * 0.5 * (before + after)
                + self.dt * f64::from(self.source[j]) * source / RESISTANCE_OHM;
        }
        let next = multiply(&self.inverse, &rhs, self.n, self.n, 1);
        self.finish(old_e, explicit_h, next, Vec::new(), source)
    }

    fn finish(
        &self,
        old_e: &[f32],
        explicit_h: &[f32],
        next: Vec<f64>,
        reduced_state: Vec<f64>,
        source: f64,
    ) -> Result<LocalStep, Error> {
        finite(&next)?;
        let mut magnetic = explicit_h.to_vec();
        for (q, value) in magnetic.iter_mut().enumerate() {
            let mut correction = 0.;
            for j in 0..self.n {
                correction += self.curl[q * self.n + j] * (f64::from(old_e[j]) - next[j]);
            }
            *value += (0.5 * self.dt * correction) as f32;
        }
        let electric: Vec<_> = next.iter().map(|x| *x as f32).collect();
        let mut voltage = 0.;
        let mut old_voltage = 0.;
        for j in 0..self.n {
            voltage += f64::from(self.source[j] * electric[j]);
            old_voltage += f64::from(self.source[j]) * f64::from(old_e[j]);
        }
        let midpoint = 0.5 * (voltage + old_voltage);
        let terminal = [
            voltage,
            midpoint,
            (source - midpoint) / RESISTANCE_OHM,
            source,
        ];
        finite(&terminal)?;
        if electric.iter().chain(&magnetic).any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(LocalStep {
            electric,
            magnetic,
            unrounded_electric: next,
            reduced_state,
            terminal,
        })
    }

    /// Prepare the original congruence recurrence, not a rank-admission decision.
    pub fn project(&self, basis: &[f64], rank: usize) -> Result<ReducedMaps<'_>, Error> {
        if rank == 0 || rank > self.n || basis.len() != self.n * rank {
            return Err(Error::Shape);
        }
        finite(basis)?;
        let ut = transpose(basis, self.n, rank);
        let gram = multiply(&ut, basis, rank, self.n, rank);
        for i in 0..rank {
            for j in 0..rank {
                if (gram[i * rank + j] - if i == j { 1. } else { 0. }).abs() > 1e-10 {
                    return Err(Error::InvalidCoefficient);
                }
            }
        }
        let a = multiply(
            &multiply(&ut, &self.schur, rank, self.n, self.n),
            basis,
            rank,
            self.n,
            rank,
        );
        cholesky(&a, rank)?;
        let old = multiply(
            &multiply(&ut, &self.old_action, rank, self.n, self.n),
            basis,
            rank,
            self.n,
            rank,
        );
        let scaled_ut: Vec<_> = ut.iter().map(|x| (0.5 * self.dt) * x).collect();
        let h = multiply(
            &scaled_ut,
            &transpose(&self.curl, self.nh, self.n),
            rank,
            self.n,
            self.nh,
        );
        let scaled_source_ut: Vec<_> = ut.iter().map(|x| (self.dt / RESISTANCE_OHM) * x).collect();
        let g: Vec<_> = self.source.iter().map(|x| f64::from(*x)).collect();
        let source = multiply(&scaled_source_ut, &g, rank, self.n, 1);
        Ok(ReducedMaps {
            operator: self,
            n: self.n,
            nh: self.nh,
            rank,
            basis: basis.to_vec(),
            old: solve(&a, &old, rank, rank)?,
            magnetic: solve(&a, &h, rank, self.nh)?,
            source: solve(&a, &source, rank, 1)?,
        })
    }

    /// Keep z authoritative. Do not replace it by a projection of rounded E.
    pub fn step_reduced(
        &self,
        maps: &ReducedMaps<'_>,
        z: &[f64],
        old_e: &[f32],
        old_h: &[f32],
        explicit_h: &[f32],
        source: f64,
    ) -> Result<LocalStep, Error> {
        self.validate_fields(old_e, old_h, explicit_h, source)?;
        if !std::ptr::eq(maps.operator, self) {
            return Err(Error::InvalidCoefficient);
        }
        if maps.n != self.n || maps.nh != self.nh || z.len() != maps.rank {
            return Err(Error::Shape);
        }
        finite(z)?;
        let mut next = vec![0.; maps.rank];
        for (r, value) in next.iter_mut().enumerate() {
            for (q, state) in z.iter().enumerate() {
                *value += maps.old[r * maps.rank + q] * state;
            }
            for q in 0..self.nh {
                *value += maps.magnetic[r * self.nh + q]
                    * (f64::from(old_h[q]) + f64::from(explicit_h[q]));
            }
            *value += maps.source[r] * source;
        }
        let e = multiply(&maps.basis, &next, self.n, maps.rank, 1);
        self.finish(old_e, explicit_h, e, next, source)
    }
}

impl ReducedMaps<'_> {
    /// The exact orthonormal basis used to prepare these maps.
    pub fn basis(&self) -> &[f64] {
        &self.basis
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn old_map(&self) -> &[f64] {
        &self.old
    }
    pub fn magnetic_map(&self) -> &[f64] {
        &self.magnetic
    }
    pub fn source_map(&self) -> &[f64] {
        &self.source
    }
}

#[cfg(test)]
mod tests;
