//! Original REAL=double local equations. Matrix helpers are shared with the
//! FP32 route; no represented field or source is narrowed through that route.
use super::{
    Error, MAX_LOCAL_STATES, RESISTANCE_OHM, cholesky, finite, inverse_from_cholesky, multiply,
    solve, transpose,
};

// Compile the same precision-independent complete-interface SVD/qualification
// source against this FP64 operator. This preserves one basis implementation;
// the FP32 module and its represented forcing remain unchanged.
type LocalOperator = Operator;
type ReducedMaps<'a> = Maps<'a>;
#[path = "basis.rs"]
#[allow(clippy::duplicate_mod)] // Same FP64 matrix algorithm, distinct typed operator owner.
pub mod basis;

pub struct Operator {
    pub(crate) n: usize,
    pub(crate) nh: usize,
    pub(crate) dt: f64,
    pub(crate) curl: Vec<f64>,
    pub(crate) source_geometry: Vec<f64>,
    schur: Vec<f64>,
    old: Vec<f64>,
    inverse: Vec<f64>,
}
pub struct Maps<'a> {
    operator: &'a Operator,
    rank: usize,
    basis: Vec<f64>,
    old: Vec<f64>,
    magnetic: Vec<f64>,
    source: Vec<f64>,
}
impl Operator {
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
            || curl.len() != n * nh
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
        if loss.iter().any(|v| *v < 0.) {
            return Err(Error::InvalidCoefficient);
        }
        let mut schur = vec![0.; n * n];
        let mut old = vec![0.; n * n];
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
                old[i * n + j] = (base - load) - damping;
            }
        }
        finite(&schur)?;
        finite(&old)?;
        let inverse = inverse_from_cholesky(&cholesky(&schur, n)?, n);
        finite(&inverse)?;
        Ok(Self {
            n,
            nh,
            dt,
            curl: curl.to_vec(),
            source_geometry: source.to_vec(),
            schur,
            old,
            inverse,
        })
    }
    pub fn dimension(&self) -> usize {
        self.n
    }
    pub fn magnetic_dimension(&self) -> usize {
        self.nh
    }
    pub fn schur(&self) -> &[f64] {
        &self.schur
    }
    pub fn inverse(&self) -> &[f64] {
        &self.inverse
    }
    pub fn old_action(&self) -> &[f64] {
        &self.old
    }
    /// Exact immutable maps for the separate FP64 CUDA owner.
    pub fn curl(&self) -> &[f64] {
        &self.curl
    }
    pub fn source_geometry(&self) -> &[f64] {
        &self.source_geometry
    }
    pub fn project(&self, basis: &[f64], rank: usize) -> Result<Maps<'_>, Error> {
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
            &multiply(&ut, &self.old, rank, self.n, self.n),
            basis,
            rank,
            self.n,
            rank,
        );
        let scaled: Vec<_> = ut.iter().map(|x| (0.5 * self.dt) * x).collect();
        let magnetic = multiply(
            &scaled,
            &transpose(&self.curl, self.nh, self.n),
            rank,
            self.n,
            self.nh,
        );
        let source_ut: Vec<_> = ut.iter().map(|x| (self.dt / RESISTANCE_OHM) * x).collect();
        let source = multiply(&source_ut, &self.source_geometry, rank, self.n, 1);
        Ok(Maps {
            operator: self,
            rank,
            basis: basis.to_vec(),
            old: solve(&a, &old, rank, rank)?,
            magnetic: solve(&a, &magnetic, rank, self.nh)?,
            source: solve(&a, &source, rank, 1)?,
        })
    }
}
impl Maps<'_> {
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn basis(&self) -> &[f64] {
        &self.basis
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
    pub fn belongs_to(&self, operator: &Operator) -> bool {
        std::ptr::eq(self.operator, operator)
    }
}
pub struct Evaluator<'a> {
    op: &'a Operator,
    maps: Option<&'a Maps<'a>>,
    rhs: Vec<f64>,
    next: Vec<f64>,
    z: Vec<f64>,
    next_z: Vec<f64>,
}
impl<'a> Evaluator<'a> {
    pub fn new(op: &'a Operator, maps: Option<&'a Maps<'a>>) -> Result<Self, Error> {
        if maps.is_some_and(|m| !m.belongs_to(op)) {
            return Err(Error::InvalidCoefficient);
        }
        let rank = maps.map_or(0, |m| m.rank);
        Ok(Self {
            op,
            maps,
            rhs: vec![0.; op.n],
            next: vec![0.; op.n],
            z: vec![0.; rank],
            next_z: vec![0.; rank],
        })
    }
    pub fn workspace_bytes(&self) -> usize {
        16 * (self.op.n + self.z.len())
    }
    pub fn reduced_state(&self) -> &[f64] {
        &self.z
    }
    pub fn reset(&mut self) {
        self.rhs.fill(0.);
        self.next.fill(0.);
        self.z.fill(0.);
        self.next_z.fill(0.);
    }
    /// Exact original CPU local stage. Output H is committed only after finite
    /// local solution checks. The enclosing executor poisons on any failure.
    pub fn step(
        &mut self,
        old_e: &[f64],
        old_h: &[f64],
        new_h: &mut [f64],
        source: f64,
    ) -> Result<&[f64], Error> {
        let op = self.op;
        if old_e.len() != op.n || old_h.len() != op.nh || new_h.len() != op.nh {
            return Err(Error::Shape);
        }
        finite(old_e)?;
        finite(old_h)?;
        finite(new_h)?;
        if !source.is_finite() {
            return Err(Error::NonFinite);
        }
        if let Some(m) = self.maps {
            for (r, value) in self.next_z.iter_mut().enumerate() {
                *value = 0.;
                for (q, z) in self.z.iter().enumerate() {
                    *value += m.old[r * m.rank + q] * z;
                }
                for q in 0..op.nh {
                    *value += m.magnetic[r * op.nh + q] * (old_h[q] + new_h[q]);
                }
                *value += m.source[r] * source;
            }
            finite(&self.next_z)?;
            for (j, value) in self.next.iter_mut().enumerate() {
                *value = 0.;
                for (r, z) in self.next_z.iter().enumerate() {
                    *value += m.basis[j * m.rank + r] * z;
                }
            }
        } else {
            for (j, rhs) in self.rhs.iter_mut().enumerate() {
                *rhs = 0.;
                for (q, e) in old_e.iter().enumerate() {
                    *rhs += op.old[j * op.n + q] * e;
                }
                let (mut before, mut after) = (0., 0.);
                for q in 0..op.nh {
                    before += op.curl[q * op.n + j] * old_h[q];
                    after += op.curl[q * op.n + j] * new_h[q];
                }
                *rhs += op.dt * 0.5 * (before + after)
                    + op.dt * op.source_geometry[j] * source / RESISTANCE_OHM;
            }
            for (j, value) in self.next.iter_mut().enumerate() {
                *value = 0.;
                for (q, rhs) in self.rhs.iter().enumerate() {
                    *value += op.inverse[j * op.n + q] * rhs;
                }
            }
        }
        finite(&self.next)?;
        for (q, h) in new_h.iter_mut().enumerate() {
            let mut correction = 0.;
            for (j, e) in old_e.iter().enumerate() {
                correction += op.curl[q * op.n + j] * (e - self.next[j]);
            }
            *h += 0.5 * op.dt * correction;
        }
        finite(new_h)?;
        if self.maps.is_some() {
            std::mem::swap(&mut self.z, &mut self.next_z);
        }
        Ok(&self.next)
    }
}
