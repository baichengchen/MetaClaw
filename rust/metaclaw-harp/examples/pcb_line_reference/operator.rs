use super::diagnostics::Journal;
use super::{C, Result, finite, require};
use nalgebra::DMatrix;
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use std::{cell::RefCell, path::Path};
#[derive(Clone, Copy)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub g: C,
}
#[derive(Clone, Copy)]
pub struct Boundary {
    pub cell: usize,
    pub terminal: usize,
    pub g: C,
}
#[derive(Clone)]
pub struct CoarseSpace {
    pub basis: Vec<Vec<f64>>,
    pub galerkin: DMatrix<f64>,
    inverse: DMatrix<f64>,
}
#[derive(Clone)]
pub struct System {
    pub diagonal: Vec<C>,
    pub mass: Vec<C>,
    pub edges: Vec<Edge>,
    pub boundary: Vec<Boundary>,
    pub coarse: Option<CoarseSpace>,
    pub multigrid: Option<super::multigrid::Hierarchy>,
    pub gauge_transformed: bool,
}
pub struct Limits {
    pub start: Instant,
    pub seconds: f64,
    pub iterations: usize,
    pub dc_multigrid: bool,
    pub dc_precision: bool,
    journal: Option<RefCell<Journal>>,
    precision_middle: Option<super::diagnostics::MiddleHiLoResources>,
}
impl Limits {
    pub fn new(seconds: f64) -> Result<Self> {
        require(seconds.is_finite() && seconds > 0., "invalid wall cap")?;
        Ok(Self {
            start: Instant::now(),
            seconds,
            iterations: 5000,
            dc_multigrid: false,
            dc_precision: false,
            journal: None,
            precision_middle: None,
        })
    }
    pub fn diagnostics(
        mut self,
        path: &Path,
        source: &Value,
        artifact_bytes: usize,
    ) -> Result<Self> {
        self.journal = Some(RefCell::new(Journal::new(path, source, artifact_bytes)?));
        Ok(self)
    }
    pub fn new_precision_middle(
        path: &Path,
        source: &Value,
        resources: super::diagnostics::MiddleHiLoResources,
    ) -> Result<Self> {
        let mut limits = Self::new(resources.wall_seconds())?;
        limits.dc_precision = true;
        limits.precision_middle = Some(resources);
        limits.journal = Some(RefCell::new(Journal::new_precision_middle(
            path, source, resources,
        )?));
        Ok(limits)
    }
    pub fn record(&self, name: &str, data: &Value) -> Result<()> {
        if let Some(j) = &self.journal {
            j.borrow_mut().record(name, data)?;
        }
        Ok(())
    }
    pub fn voltage(&self, v: &[C]) {
        if let Some(j) = &self.journal {
            j.borrow_mut().voltage = v.to_vec();
        }
    }
    pub fn field(&self, name: &str, v: &[C]) -> Result<()> {
        if let Some(j) = &self.journal {
            j.borrow_mut().field(name, v)?;
        }
        Ok(())
    }
    pub fn precision_preflight(&self, a: &System) -> Result<Value> {
        self.validate_precision_middle()?;
        let n = a.diagonal.len();
        let memory = n
            .checked_mul(512 + 768 + 320)
            .and_then(|v| v.checked_add(24 << 20))
            .ok_or("precision memory overflow")?;
        require(
            memory <= 1536 << 20,
            "precision memory preflight exceeds unchanged1536MiB",
        )?;
        let artifact = match &self.journal {
            Some(j) => Some(j.borrow().reserve_precision(a)?),
            None => None,
        };
        Ok(
            json!({"memory_bound_bytes":memory,"complete_artifact_bound_bytes":artifact,
            "extra_artifact_bound_bytes":n*super::dc_precision::EXTRA_ARTIFACT_BYTES_PER_NODE+(8<<20),"maximum_corrections":super::dc_precision::MAX_CORRECTIONS,"total_iterations_per_RHS":5000,"correction_forcing_eta":0.01}),
        )
    }
    fn checkpoint(&self, x: &[C], iteration: usize) {
        if let Some(j) = &self.journal {
            let mut j = j.borrow_mut();
            j.last_field.clone_from_slice(x);
            j.last_iteration = iteration;
        }
    }
    fn attempt(&self, iteration: usize) {
        if let Some(j) = &self.journal {
            j.borrow_mut().attempted_iteration = iteration;
        }
    }
    pub fn check(&self) -> Result<()> {
        self.validate_precision_middle()?;
        require(
            self.start.elapsed() < Duration::from_secs_f64(self.seconds),
            "reference wall limit",
        )
    }
    fn validate_precision_middle(&self) -> Result<()> {
        if let Some(resources) = self.precision_middle {
            require(
                self.dc_precision
                    && self.seconds.is_finite()
                    && self.seconds > 0.
                    && self.seconds <= resources.wall_seconds()
                    && self.iterations <= 5000,
                "middle hi-lo precision/wall/iteration declaration changed",
            )?;
        }
        Ok(())
    }
}
pub struct Solution {
    pub x: Vec<C>,
    pub iterations: usize,
    pub fresh: ResidualMetrics,
}
/// Explicit opt-in shared budget, including failed correction attempts.
pub struct AttemptBudget {
    pub used: usize,
    pub last_field: Vec<C>,
}
impl AttemptBudget {
    pub fn new() -> Self {
        Self {
            used: 0,
            last_field: vec![],
        }
    }
    fn charge(&mut self) -> Result<()> {
        require(self.used < 5000, "precision total5000 iteration cap")?;
        self.used += 1;
        Ok(())
    }
}
pub struct ResidualMetrics {
    pub unscaled_l2: f64,
    pub unscaled_rhs_l2: f64,
    pub unscaled_relative: f64,
    pub row_equilibrated_l2: f64,
    pub row_equilibrated_relative: f64,
    pub maximum_scaled_row: f64,
}
impl ResidualMetrics {
    pub fn passed(&self) -> bool {
        self.row_equilibrated_relative <= 1e-11
            && self.maximum_scaled_row <= 1e-12
            && self.unscaled_relative <= 1e-11
    }
    pub fn json(&self) -> Value {
        let finite = [
            self.unscaled_l2,
            self.unscaled_rhs_l2,
            self.unscaled_relative,
            self.row_equilibrated_l2,
            self.row_equilibrated_relative,
            self.maximum_scaled_row,
        ]
        .iter()
        .all(|x| x.is_finite());
        json!({"method":"independent-fresh-CSR-row-flux/1","unscaled_residual_l2":self.unscaled_l2,"unscaled_rhs_l2":self.unscaled_rhs_l2,"unscaled_relative_residual":self.unscaled_relative,"row_equilibrated_residual_l2":self.row_equilibrated_l2,"row_equilibrated_relative_residual":self.row_equilibrated_relative,"maximum_row_equilibrated_absolute_residual":self.maximum_scaled_row,"all_residuals_finite":finite,"all_three_frozen_guards_pass":self.passed()})
    }
}
pub fn norm(x: &[C]) -> f64 {
    x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}
fn dot(a: &[C], b: &[C]) -> C {
    a.iter().zip(b).map(|(a, b)| a.conj() * b).sum()
}
impl System {
    pub fn new(n: usize) -> Self {
        Self {
            diagonal: vec![C::default(); n],
            mass: vec![C::default(); n],
            edges: Vec::new(),
            boundary: Vec::new(),
            coarse: None,
            multigrid: None,
            gauge_transformed: false,
        }
    }
    pub fn edge(&mut self, a: usize, b: usize, g: C) -> Result<()> {
        require(
            a < self.diagonal.len()
                && b < self.diagonal.len()
                && a != b
                && finite(g)
                && g.re >= 0.
                && g.im >= 0.
                && g.norm() > 0.,
            "invalid conservative edge",
        )?;
        self.diagonal[a] += g;
        self.diagonal[b] += g;
        self.edges.push(Edge { a, b, g });
        Ok(())
    }
    pub fn boundary(&mut self, cell: usize, terminal: usize, g: C) -> Result<()> {
        require(
            cell < self.diagonal.len() && finite(g) && g.re >= 0. && g.im >= 0. && g.norm() > 0.,
            "invalid boundary",
        )?;
        self.diagonal[cell] += g;
        self.boundary.push(Boundary { cell, terminal, g });
        Ok(())
    }
    pub fn apply(&self, x: &[C]) -> Vec<C> {
        let mut y = self
            .mass
            .iter()
            .zip(x)
            .map(|(a, x)| a * x)
            .collect::<Vec<_>>();
        for e in &self.edges {
            let flux = e.g * (x[e.a] - x[e.b]);
            y[e.a] += flux;
            y[e.b] -= flux;
        }
        for e in &self.boundary {
            y[e.cell] += e.g * x[e.cell];
        }
        y
    }
    pub fn mass(&mut self, cell: usize, value: C) -> Result<()> {
        require(
            cell < self.diagonal.len() && finite(value) && value.re >= 0. && value.im >= 0.,
            "invalid unchanged volume mass",
        )?;
        self.mass[cell] += value;
        self.diagonal[cell] += value;
        Ok(())
    }
    pub fn rhs(&self, voltage: &[C]) -> Vec<C> {
        let mut b = vec![C::default(); self.diagonal.len()];
        for e in &self.boundary {
            b[e.cell] += e.g * voltage[e.terminal];
        }
        b
    }
    pub fn currents(&self, x: &[C], voltage: &[C]) -> Vec<C> {
        let mut i = vec![C::default(); voltage.len()];
        for e in &self.boundary {
            i[e.terminal] += e.g * (voltage[e.terminal] - x[e.cell]);
        }
        i
    }
    pub fn energy(&self, x: &[C], voltage: &[C]) -> C {
        let mut p = C::default();
        for e in &self.edges {
            p += e.g * (x[e.a] - x[e.b]).norm_sqr();
        }
        for e in &self.boundary {
            p += e.g * (x[e.cell] - voltage[e.terminal]).norm_sqr();
        }
        p
    }
    // Nonoverlapping 2x2 block Jacobi: retain each actual coupling, never
    // alter the physical operator or omit its weak matrix modes.
    fn block_precondition(&self, r: &[C]) -> Result<Vec<C>> {
        let mut z = r
            .iter()
            .zip(&self.diagonal)
            .map(|(r, d)| r / d)
            .collect::<Vec<_>>();
        let mut used = vec![false; r.len()];
        for e in &self.edges {
            if used[e.a] || used[e.b] {
                continue;
            }
            let a = self.diagonal[e.a];
            let b = self.diagonal[e.b];
            let det = a * b - e.g * e.g;
            if det.norm() <= 1e-14 * (a * b).norm() {
                continue;
            }
            z[e.a] = (b * r[e.a] + e.g * r[e.b]) / det;
            z[e.b] = (e.g * r[e.a] + a * r[e.b]) / det;
            used[e.a] = true;
            used[e.b] = true;
        }
        require(
            z.iter().all(|v| finite(*v)),
            "preconditioner singular/nonfinite",
        )?;
        Ok(z)
    }
    pub fn set_dc_coarse(&mut self, basis: Vec<Vec<f64>>) -> Result<()> {
        require(
            !basis.is_empty()
                && basis.len() <= 4
                && basis
                    .iter()
                    .all(|z| z.len() == self.diagonal.len() && z.iter().all(|v| v.is_finite()))
                && self.diagonal.iter().all(|d| d.im == 0.),
            "explicit finite DC-only coarse basis required",
        )?;
        // Check input-space independence before Cholesky: roundoff can make
        // duplicate columns appear positive. These temporary vectors only
        // validate rank; the physical Z and edge-energy E remain unchanged.
        let mut orthogonal: Vec<Vec<f64>> = Vec::new();
        for column in &basis {
            let initial = column.iter().map(|x| x * x).sum::<f64>().sqrt();
            require(
                initial.is_finite() && initial > 0.,
                "zero/nonfinite coarse column",
            )?;
            let mut v = column.clone();
            for _ in 0..2 {
                for u in &orthogonal {
                    let projection = v.iter().zip(u).map(|(a, b)| a * b).sum::<f64>();
                    for (a, b) in v.iter_mut().zip(u) {
                        *a -= projection * b;
                    }
                }
            }
            let length = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            require(
                length > 1e-12 * initial,
                "physical coarse columns are dependent",
            )?;
            orthogonal.push(v.iter().map(|x| x / length).collect());
        }
        let k = basis.len();
        let mut e = DMatrix::<f64>::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                for edge in &self.edges {
                    e[(i, j)] += edge.g.re
                        * (basis[i][edge.a] - basis[i][edge.b])
                        * (basis[j][edge.a] - basis[j][edge.b]);
                }
                for edge in &self.boundary {
                    e[(i, j)] += edge.g.re * basis[i][edge.cell] * basis[j][edge.cell];
                }
                for (cell, mass) in self.mass.iter().enumerate() {
                    e[(i, j)] += mass.re * basis[i][cell] * basis[j][cell];
                }
            }
        }
        let inverse = e
            .clone()
            .cholesky()
            .ok_or("physical coarse space is not independent/SPD")?
            .inverse();
        require(
            inverse.iter().all(|v| v.is_finite()),
            "nonfinite coarse inverse",
        )?;
        self.coarse = Some(CoarseSpace {
            basis,
            galerkin: e,
            inverse,
        });
        Ok(())
    }
    fn precondition(&self, r: &[C]) -> Result<Vec<C>> {
        let Some(coarse) = &self.coarse else {
            return self.local_precondition(r);
        };
        let project = |v: &[C]| {
            let inner = coarse
                .basis
                .iter()
                .map(|z| z.iter().zip(v).map(|(a, b)| b * a).sum::<C>())
                .collect::<Vec<_>>();
            (0..inner.len())
                .map(|i| {
                    (0..inner.len())
                        .map(|j| coarse.inverse[(i, j)] * inner[j])
                        .sum::<C>()
                })
                .collect::<Vec<_>>()
        };
        let expand = |v: &[C]| {
            (0..r.len())
                .map(|i| coarse.basis.iter().zip(v).map(|(z, c)| z[i] * c).sum::<C>())
                .collect::<Vec<_>>()
        };
        let coarse_r = expand(&project(r));
        let a_coarse_r = self.apply(&coarse_r);
        let left = r
            .iter()
            .zip(&a_coarse_r)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        let mut v = self.local_precondition(&left)?;
        let correction = expand(&project(&self.apply(&v)));
        for i in 0..v.len() {
            v[i] += coarse_r[i] - correction[i];
        }
        require(
            v.iter().all(|x| finite(*x)),
            "balanced coarse correction nonfinite",
        )?;
        Ok(v)
    }
    fn local_precondition(&self, r: &[C]) -> Result<Vec<C>> {
        if let Some(mg) = &self.multigrid {
            mg.apply(r)
        } else {
            self.block_precondition(r)
        }
    }
    pub fn pin_zero(&self, pin: usize) -> Result<Self> {
        require(
            self.coarse.is_none() && self.multigrid.is_none(),
            "DC coarse space cannot enter a magnetic gauge transform",
        )?;
        require(pin < self.diagonal.len(), "invalid gauge")?;
        let mut a = self.clone();
        a.gauge_transformed = true;
        // Exact elimination of a zero gauge: each former incident edge
        // becomes its unchanged neighboring diagonal/zero-boundary term.
        for e in &self.edges {
            if e.a == pin || e.b == pin {
                a.boundary.push(Boundary {
                    cell: if e.a == pin { e.b } else { e.a },
                    terminal: 0,
                    g: e.g,
                });
            }
        }
        a.edges.retain(|e| e.a != pin && e.b != pin);
        a.boundary.retain(|e| e.cell != pin);
        a.diagonal[pin] = C::new(1., 0.);
        a.mass[pin] = C::new(1., 0.);
        Ok(a)
    }
    pub fn residual(&self, x: &[C], b: &[C]) -> ResidualMetrics {
        // Fresh incidence construction and ROW traversal, independent of the
        // iterative edge-pair scatter/apply. Compensated row sums preserve
        // weak flux terms; no iterative result or recursive residual is reused.
        let n = x.len();
        let mut counts = vec![0usize; n];
        for e in &self.edges {
            counts[e.a] += 1;
            counts[e.b] += 1;
        }
        for e in &self.boundary {
            counts[e.cell] += 1;
        }
        let mut starts = vec![0usize; n + 1];
        for i in 0..n {
            starts[i + 1] = starts[i] + counts[i];
        }
        let mut cursor = starts[..n].to_vec();
        let mut entries = vec![(false, 0usize); starts[n]];
        for (i, e) in self.edges.iter().enumerate() {
            for row in [e.a, e.b] {
                entries[cursor[row]] = (false, i);
                cursor[row] += 1;
            }
        }
        for (i, e) in self.boundary.iter().enumerate() {
            entries[cursor[e.cell]] = (true, i);
            cursor[e.cell] += 1;
        }
        let mut raw: f64 = 0.;
        let mut rhs: f64 = 0.;
        let mut scaled: f64 = 0.;
        let mut scaled_rhs: f64 = 0.;
        let mut maximum: f64 = 0.;
        for row in 0..n {
            let mut lhs = self.mass[row] * x[row];
            let mut correction = C::default();
            for &(boundary, index) in &entries[starts[row]..starts[row + 1]] {
                let value = if boundary {
                    self.boundary[index].g * x[row]
                } else {
                    let e = self.edges[index];
                    let other = if e.a == row { e.b } else { e.a };
                    e.g * (x[row] - x[other])
                };
                let adjusted = value - correction;
                let next = lhs + adjusted;
                correction = (next - lhs) - adjusted;
                lhs = next;
            }
            let error = (b[row] - lhs).norm();
            let scale = self.diagonal[row].norm();
            raw = raw.hypot(error);
            rhs = rhs.hypot(b[row].norm());
            scaled = scaled.hypot(error / scale);
            scaled_rhs = scaled_rhs.hypot(b[row].norm() / scale);
            maximum = maximum.max(error / scale);
        }
        let relative = |a: f64, b: f64| {
            if b > 0. {
                a / b
            } else if a == 0. {
                0.
            } else {
                f64::INFINITY
            }
        };
        ResidualMetrics {
            unscaled_l2: raw,
            unscaled_rhs_l2: rhs,
            unscaled_relative: relative(raw, rhs),
            row_equilibrated_l2: scaled,
            row_equilibrated_relative: relative(scaled, scaled_rhs),
            maximum_scaled_row: maximum,
        }
    }
    fn complete(&self, x: Vec<C>, b: &[C], iterations: usize) -> Result<Solution> {
        require(x.iter().all(|v| finite(*v)), "nonfinite field")?;
        let fresh = self.residual(&x, b);
        require(fresh.passed(), "fresh true residual failed")?;
        Ok(Solution {
            x,
            iterations,
            fresh,
        })
    }
    pub fn solve(&self, b: &[C], limits: &Limits) -> Result<Solution> {
        require(
            b.len() == self.diagonal.len()
                && !b.is_empty()
                && b.iter().all(|v| finite(*v))
                && self.diagonal.iter().all(|d| finite(*d) && d.norm() > 0.),
            "invalid linear system",
        )?;
        let id = if let Some(j) = &limits.journal {
            Some(j.borrow_mut().begin(self, b)?)
        } else {
            None
        };
        let result = (|| {
            limits.check()?;
            if norm(b) == 0. {
                return self.complete(vec![C::default(); b.len()], b, 0);
            }
            if b.iter().all(|v| v.im == 0.) && self.diagonal.iter().all(|v| v.im == 0.) {
                self.pcg(b, limits)
            } else {
                self.gmres(b, limits)
            }
        })();
        if let Some(id) = id {
            limits
                .journal
                .as_ref()
                .unwrap()
                .borrow_mut()
                .finish(id, self, b, &result)?;
        }
        result
    }
    fn pcg(&self, b: &[C], limits: &Limits) -> Result<Solution> {
        self.pcg_kernel(b, limits, None, None)
    }
    /// Same PCG/preconditioner; correction forcing is algorithmic, not final admission.
    pub fn precision_linear(
        &self,
        b: &[C],
        limits: &Limits,
        budget: &mut AttemptBudget,
        correction: bool,
    ) -> Result<Solution> {
        self::Limits::validate_precision_middle(limits)?;
        require(
            b.len() == self.diagonal.len()
                && !b.is_empty()
                && b.iter().all(|v| finite(*v) && v.im == 0.)
                && self
                    .diagonal
                    .iter()
                    .all(|v| finite(*v) && v.im == 0. && v.re > 0.),
            "precision realDC system required",
        )?;
        budget.last_field = vec![C::default(); b.len()];
        let unjournaled = Limits {
            start: limits.start,
            seconds: limits.seconds,
            iterations: limits.iterations,
            dc_multigrid: limits.dc_multigrid,
            dc_precision: limits.dc_precision,
            journal: None,
            precision_middle: limits.precision_middle,
        };
        if norm(b) == 0. {
            return self.complete(vec![C::default(); b.len()], b, 0);
        }
        self.pcg_kernel(
            b,
            &unjournaled,
            Some(budget),
            if correction { Some(0.01) } else { None },
        )
    }
    pub fn precision_seed(
        &self,
        b: &[C],
        limits: &Limits,
        budget: &mut AttemptBudget,
    ) -> Result<Solution> {
        let id = match &limits.journal {
            Some(j) => Some(j.borrow_mut().begin(self, b)?),
            None => None,
        };
        let result = self.precision_linear(b, limits, budget, false);
        if let Some(id) = id {
            let mut j = limits.journal.as_ref().unwrap().borrow_mut();
            if budget.last_field.len() == b.len() {
                j.last_field.clone_from(&budget.last_field);
            }
            j.last_iteration = budget.used;
            j.attempted_iteration = budget.used;
            j.finish(id, self, b, &result)?;
        }
        result
    }
    fn pcg_kernel(
        &self,
        b: &[C],
        limits: &Limits,
        mut budget: Option<&mut AttemptBudget>,
        forcing: Option<f64>,
    ) -> Result<Solution> {
        let mut x = vec![C::default(); b.len()];
        let mut r = b.to_vec();
        let mut z = self.precondition(&r)?;
        let mut p = z.clone();
        let mut rz = dot(&r, &z).re;
        for it in 1..=limits.iterations {
            if let Some(total) = budget.as_deref_mut() {
                total.charge()?;
            }
            limits.attempt(it);
            limits.check()?;
            let ap = self.apply(&p);
            let denominator = dot(&p, &ap).re;
            require(
                denominator > 0. && denominator.is_finite(),
                "PCG nonpositive curvature",
            )?;
            let alpha = rz / denominator;
            for i in 0..x.len() {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            limits.checkpoint(&x, it);
            if let Some(total) = budget.as_deref_mut() {
                total.last_field.clone_from(&x);
            }
            let fresh = self.residual(&x, b);
            if forcing.is_some_and(|eta| fresh.unscaled_l2 <= eta * norm(b)) {
                return Ok(Solution {
                    x,
                    iterations: it,
                    fresh,
                });
            }
            if forcing.is_none() && fresh.passed() {
                return self.complete(x, b, it);
            }
            if it.is_multiple_of(32) {
                // Reliable replacement of recursively accumulated residual;
                // restart conjugacy with the SAME A, RHS and stopping gates.
                let ax = self.apply(&x);
                for i in 0..r.len() {
                    r[i] = b[i] - ax[i];
                }
                z = self.precondition(&r)?;
                p.clone_from(&z);
                rz = dot(&r, &z).re;
                require(rz > 0. && rz.is_finite(), "PCG reliable restart breakdown")?;
                continue;
            }
            z = self.precondition(&r)?;
            let next = dot(&r, &z).re;
            require(next > 0. && next.is_finite(), "PCG breakdown")?;
            let beta = next / rz;
            for i in 0..p.len() {
                p[i] = z[i] + beta * p[i];
            }
            rz = next;
        }
        Err("PCG iteration cap".into())
    }
    fn gmres(&self, b: &[C], limits: &Limits) -> Result<Solution> {
        let n = b.len();
        let mut x = vec![C::default(); n];
        let mut total = 0;
        while total < limits.iterations {
            limits.check()?;
            let ax = self.apply(&x);
            let raw = b.iter().zip(ax).map(|(b, a)| b - a).collect::<Vec<_>>();
            let r = self.precondition(&raw)?;
            let beta = norm(&r);
            require(beta.is_finite() && beta > 0., "GMRES residual breakdown")?;
            let mut v = vec![r.iter().map(|z| z / beta).collect::<Vec<_>>()];
            let mut h = vec![vec![C::default(); 20]; 21];
            let mut cs = Vec::new();
            let mut ss: Vec<C> = Vec::new();
            let mut rhs = vec![C::default(); 21];
            rhs[0] = C::new(beta, 0.);
            let mut count = 0;
            for j in 0..20.min(limits.iterations - total) {
                limits.attempt(total + j + 1);
                limits.check()?;
                let mut w = self.precondition(&self.apply(&v[j]))?;
                for _ in 0..2 {
                    for i in 0..=j {
                        let d = dot(&v[i], &w);
                        h[i][j] += d;
                        for (w, v) in w.iter_mut().zip(&v[i]) {
                            *w -= d * v;
                        }
                    }
                }
                let length = norm(&w);
                h[j + 1][j] = C::new(length, 0.);
                if length > 1e-30 {
                    v.push(w.iter().map(|z| z / length).collect());
                }
                for i in 0..j {
                    let a = h[i][j];
                    let b = h[i + 1][j];
                    h[i][j] = cs[i] * a + ss[i] * b;
                    h[i + 1][j] = -ss[i].conj() * a + cs[i] * b;
                }
                let a = h[j][j];
                let b = h[j + 1][j];
                let scale = (a.norm_sqr() + b.norm_sqr()).sqrt();
                require(scale > 0. && scale.is_finite(), "GMRES Arnoldi breakdown")?;
                let phase = if a.norm() > 0. {
                    a / a.norm()
                } else {
                    C::new(1., 0.)
                };
                let c = a.norm() / scale;
                let s = phase * b.conj() / scale;
                cs.push(c);
                ss.push(s);
                h[j][j] = phase * scale;
                h[j + 1][j] = C::default();
                let z = rhs[j];
                rhs[j] = c * z;
                rhs[j + 1] = -s.conj() * z;
                count = j + 1;
                if rhs[j + 1].norm() <= 1e-13 * beta || length <= 1e-30 {
                    break;
                }
            }
            let mut y = vec![C::default(); count];
            for i in (0..count).rev() {
                let tail: C = ((i + 1)..count).map(|j| h[i][j] * y[j]).sum();
                y[i] = (rhs[i] - tail) / h[i][i];
            }
            for j in 0..count {
                for (x, v) in x.iter_mut().zip(&v[j]) {
                    *x += v * y[j];
                }
            }
            total += count;
            limits.checkpoint(&x, total);
            let fresh = self.residual(&x, b);
            if fresh.passed() {
                return self.complete(x, b, total);
            }
        }
        Err("GMRES iteration cap".into())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_middle_preflight_counts_actual_graph_and_refuses_insufficient_declared_caps() {
        use super::super::diagnostics::MiddleHiLoResources as M;
        let base = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap();
        let root = base.join(format!("pcb-middle-hilo-preflight-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let mut graph = System::new(100_000);
        for node in 0..graph.diagonal.len() {
            graph.boundary(node, 0, C::new(1., 0.)).unwrap();
        }
        let token =
            |bytes| M::admit("dc1", super::super::dc_precision::PROFILE, 17., bytes).unwrap();
        let mut high = Limits::new_precision_middle(
            &root.join("high"),
            &json!({"synthetic_no_PDE":true}),
            token(256 << 20),
        )
        .unwrap();
        assert!(high.dc_precision);
        assert_eq!(high.seconds, 17.);
        assert_eq!(high.iterations, 5000);
        let first = high.precision_preflight(&graph).unwrap()["complete_artifact_bound_bytes"]
            .as_u64()
            .unwrap();
        assert!(first > 128 << 20 && first < 256 << 20);
        graph.edge(0, 1, C::new(1., 0.)).unwrap();
        let second = high.precision_preflight(&graph).unwrap()["complete_artifact_bound_bytes"]
            .as_u64()
            .unwrap();
        assert_eq!(second - first, 3 * 80); // Actual extra edge contributes to all three seed closures.
        let lower = Limits::new_precision_middle(&root.join("lower"), &json!({}), token(128 << 20))
            .unwrap();
        assert!(lower.precision_preflight(&graph).is_err());
        assert_eq!(std::fs::read_dir(root.join("lower")).unwrap().count(), 1); // No iteration/field files.
        assert!(
            Limits::new(17.)
                .unwrap()
                .diagnostics(&root.join("old-high"), &json!({}), 256 << 20)
                .is_err()
        );
        high.dc_precision = false;
        assert!(high.precision_preflight(&graph).is_err());
        assert!(high.check().is_err());
        let mut untouched = AttemptBudget::new();
        assert!(
            graph
                .precision_linear(
                    &vec![C::default(); graph.diagonal.len()],
                    &high,
                    &mut untouched,
                    true
                )
                .is_err()
        );
        assert_eq!(untouched.used, 0); // Even a zero-RHS shortcut cannot bypass the declared DD3 binding.
        high.dc_precision = true;
        high.seconds = 17.01;
        assert!(high.check().is_err());
        high.seconds = 17.;
        high.iterations = 5001;
        assert!(high.check().is_err());
        let resolved = root.canonicalize().unwrap();
        assert_eq!(resolved.parent(), Some(base.as_path()));
        std::fs::remove_dir_all(resolved).unwrap();
    }
    #[test]
    fn floating_conductor_constant_is_exact_null_at_original_sigma_contrast() {
        let mut a = System::new(4);
        a.edge(0, 1, C::new(58e6 / 3., 0.)).unwrap();
        a.edge(0, 2, C::new(0.02 / 7., 0.)).unwrap();
        a.edge(0, 3, C::new(0.02 / 11., 0.)).unwrap();
        // Exact Kirchhoff/gauge identity: every physical edge has zero drop.
        let residual = a.apply(&[C::new(1., 0.); 4]);
        assert!(
            residual.iter().all(|v| v.norm() <= 1e-12),
            "constant-null residual {residual:?}"
        );
    }
    #[test]
    fn high_contrast_weak_contact_chain_matches_independent_series_reference() {
        let n = 17;
        let metal = 58e6 / 3.;
        let contact = 0.02 / 7.;
        let mut a = System::new(n);
        for i in 0..n - 1 {
            a.edge(i, i + 1, C::new(metal, 0.)).unwrap();
        }
        a.boundary(0, 0, C::new(contact, 0.)).unwrap();
        a.boundary(n - 1, 1, C::new(contact, 0.)).unwrap();
        a.set_dc_coarse(vec![
            vec![1.; n],
            (0..n).map(|i| i as f64 / (n - 1) as f64 - 0.5).collect(),
        ])
        .unwrap();
        let voltage = [C::new(0.5, 0.), C::new(-0.5, 0.)];
        let sol = a
            .solve(&a.rhs(&voltage), &Limits::new(3.).unwrap())
            .unwrap();
        // Independent Kirchhoff series law; centered potentials avoid
        // subtracting two nearly equal numbers in the analytic reference.
        let current = 1. / (2. / contact + (n - 1) as f64 / metal);
        let exact = (0..n)
            .map(|i| C::new(current * ((n - 1) as f64 / 2. - i as f64) / metal, 0.))
            .collect::<Vec<_>>();
        let error = sol
            .x
            .iter()
            .zip(&exact)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        assert!(
            norm(&error) / norm(&exact) < 1e-8,
            "independent weakmode error={} iterations={} relres={} absres={} exactnorm={}",
            norm(&error) / norm(&exact),
            sol.iterations,
            sol.fresh.row_equilibrated_relative,
            sol.fresh.maximum_scaled_row,
            norm(&exact)
        );
        assert!((a.currents(&sol.x, &voltage)[0].re / current - 1.).abs() < 1e-8);
        for pair in sol.x.windows(2) {
            assert!((metal * (pair[0] - pair[1]).re / current - 1.).abs() < 1e-8);
        }
        assert!((a.energy(&sol.x, &voltage).re / current - 1.).abs() < 1e-8);
    }
    #[test]
    fn absolute_bound_alone_cannot_admit_a_tiny_weak_rhs() {
        let mut a = System::new(1);
        a.boundary(0, 0, C::new(1., 0.)).unwrap();
        let b = [C::new(1e-15, 0.)];
        assert!(a.complete(vec![C::default()], &b, 0).is_err());
        let solved = a.solve(&b, &Limits::new(2.).unwrap()).unwrap();
        assert!(solved.fresh.passed());
        assert!((solved.x[0].re / 1e-15 - 1.).abs() < 1e-12);
    }
    #[test]
    fn independent_rows_report_raw_norms_and_detect_each_physical_term_change() {
        let mut a = System::new(3);
        a.edge(0, 1, C::new(2., 0.)).unwrap();
        a.edge(1, 2, C::new(3., 0.)).unwrap();
        a.boundary(0, 0, C::new(0.5, 0.)).unwrap();
        a.boundary(2, 1, C::new(0.7, 0.)).unwrap();
        a.mass(1, C::new(0.25, 0.)).unwrap();
        let x = [C::new(0.2, 0.), C::new(-0.1, 0.), C::new(0.4, 0.)];
        // Independently assembled rows [2.5,-2,0],[-2,5.25,-3],
        // [0,-3,3.7], not generated by apply() or the residual implementation.
        let b = [C::new(0.7, 0.), C::new(-2.125, 0.), C::new(1.78, 0.)];
        let reference_energy = 1.0645;
        let baseline = a.residual(&x, &b);
        assert!(baseline.passed());
        assert!((baseline.unscaled_rhs_l2 - (0.7_f64.hypot(2.125).hypot(1.78))).abs() < 1e-14);
        let full_energy = |op: &System| {
            op.energy(&x, &[C::default(); 2]).re
                + op.mass
                    .iter()
                    .zip(x)
                    .map(|(m, v)| m.re * v.norm_sqr())
                    .sum::<f64>()
        };
        assert!((full_energy(&a) - reference_energy).abs() < 1e-14);
        for change in 0..3 {
            let mut changed = a.clone();
            let expected = match change {
                0 => {
                    changed.mass[1] += C::new(0.125, 0.);
                    0.0125
                }
                1 => {
                    changed.boundary[0].g += C::new(0.1, 0.);
                    0.02
                }
                _ => {
                    changed.edges[0].g += C::new(0.1, 0.);
                    0.03 * 2_f64.sqrt()
                }
            };
            let fresh = changed.residual(&x, &b);
            assert!(!fresh.passed());
            assert!((fresh.unscaled_l2 - expected).abs() < 1e-14);
            assert!((full_energy(&changed) - reference_energy).abs() > 1e-8);
            assert!(changed.complete(x.to_vec(), &b, 0).is_err());
        }
        let mut different_scales = baseline;
        different_scales.row_equilibrated_relative = 0.001;
        assert!(!different_scales.passed());
        different_scales.row_equilibrated_relative = 0.;
        different_scales.unscaled_relative = 0.001;
        assert!(!different_scales.passed());
    }
    #[test]
    fn coarse_api_refuses_dependent_nonfinite_non_dc_without_changing_operator() {
        let mut a = System::new(2);
        a.edge(0, 1, C::new(2., 0.)).unwrap();
        a.boundary(0, 0, C::new(1., 0.)).unwrap();
        a.boundary(1, 1, C::new(1., 0.)).unwrap();
        let x = [C::new(0.3, 0.), C::new(-0.1, 0.)];
        let before = a.apply(&x);
        assert!(a.set_dc_coarse(vec![vec![1., 1.], vec![1., 1.]]).is_err());
        assert!(a.set_dc_coarse(vec![vec![f64::NAN, 1.]]).is_err());
        assert!(a.set_dc_coarse(vec![vec![1., 1.]; 5]).is_err());
        assert_eq!(a.apply(&x), before);
        a.mass(0, C::new(0., 0.1)).unwrap();
        assert!(a.set_dc_coarse(vec![vec![1., 0.]]).is_err());
    }
    #[test]
    fn balanced_coarse_matches_independently_assembled_dense_resistor_inverse() {
        let mut a = System::new(3);
        a.edge(0, 1, C::new(2., 0.)).unwrap();
        a.edge(1, 2, C::new(3., 0.)).unwrap();
        a.boundary(0, 0, C::new(0.5, 0.)).unwrap();
        a.boundary(2, 1, C::new(0.7, 0.)).unwrap();
        a.set_dc_coarse(vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]])
            .unwrap();
        let dense = nalgebra::Matrix3::new(2.5, -2., 0., -2., 5., -3., 0., -3., 3.7);
        let rhs = nalgebra::Vector3::new(0.3, -0.7, 1.2);
        let exact = dense.try_inverse().unwrap() * rhs;
        let b = rhs.iter().map(|v| C::new(*v, 0.)).collect::<Vec<_>>();
        let actual = a.precondition(&b).unwrap();
        for (actual, expected) in actual.iter().zip(exact.iter()) {
            assert!((actual.re - expected).abs() < 1e-12);
        }
        assert!(dot(&b, &actual).re > 0.);
    }
    #[test]
    fn uniform_bar_complex_flux_energy_and_true_residual() {
        for k in [C::new(2., 0.), C::new(2., 3.)] {
            let mut a = System::new(8);
            for i in 0..7 {
                a.edge(i, i + 1, k * 8.).unwrap();
            }
            a.boundary(0, 0, k * 16.).unwrap();
            a.boundary(7, 1, k * 16.).unwrap();
            let voltage = [C::new(1., 0.), C::default()];
            let b = a.rhs(&voltage);
            let x = a.solve(&b, &Limits::new(2.).unwrap()).unwrap();
            let currents = a.currents(&x.x, &voltage);
            assert!((currents[0] - k).norm() < 1e-10);
            assert!((currents[0] + currents[1]).norm() < 1e-10);
            assert!((a.energy(&x.x, &voltage) - k).norm() < 1e-10);
            let mut wrong = x.x.clone();
            wrong[3] += C::new(0.01, 0.);
            assert!(a.complete(wrong, &b, 0).is_err());
        }
    }
    #[test]
    fn invalid_operators_and_deadline_refuse() {
        let mut a = System::new(1);
        assert!(a.boundary(0, 0, C::new(-1., 0.)).is_err());
        a.boundary(0, 0, C::new(1., 0.)).unwrap();
        let mut l = Limits::new(1.).unwrap();
        l.start = Instant::now() - Duration::from_secs(2);
        assert!(a.solve(&[C::new(1., 0.)], &l).is_err());
    }

    #[test]
    fn radial_coax_flux_log_potential_and_gauge_are_independent_identities() {
        let n = 20;
        let inner = 1e-3_f64;
        let outer = 5e-3_f64;
        let dr = (outer - inner) / n as f64;
        let mut a = System::new(n);
        let eps = super::super::EPS0 * 2.25;
        let center = |i: usize| inner + (i as f64 + 0.5) * dr;
        for i in 0..n - 1 {
            a.edge(
                i,
                i + 1,
                C::new(
                    std::f64::consts::TAU * eps / (center(i + 1) / center(i)).ln(),
                    0.,
                ),
            )
            .unwrap();
        }
        a.boundary(
            0,
            0,
            C::new(std::f64::consts::TAU * eps / (center(0) / inner).ln(), 0.),
        )
        .unwrap();
        a.boundary(
            n - 1,
            1,
            C::new(
                std::f64::consts::TAU * eps / (outer / center(n - 1)).ln(),
                0.,
            ),
        )
        .unwrap();
        for gauge in [0., 3.] {
            let voltage = [C::new(1. + gauge, 0.), C::new(gauge, 0.)];
            let sol = a
                .solve(&a.rhs(&voltage), &Limits::new(2.).unwrap())
                .unwrap();
            let exact = std::f64::consts::TAU * eps / (outer / inner).ln();
            assert!((a.currents(&sol.x, &voltage)[0].re / exact - 1.).abs() < 1e-8);
            assert!((a.energy(&sol.x, &voltage).re / exact - 1.).abs() < 1e-8);
            for (i, v) in sol.x.iter().enumerate() {
                assert!(
                    (v.re - gauge - (outer / center(i)).ln() / (outer / inner).ln()).abs() < 1e-8
                );
            }
        }
    }
}
