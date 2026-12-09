//! Bounded exact discrete-frequency open Yee operator using native CPML transfers.
//! No source synthesis: caller supplies the actual normalized staggered forcing.
//! Algebraic residual acceptance is not physical mesh/PML convergence.
use super::PhysicalMesh;
use crate::copper_edit::{
    C64,
    harmonic::{gmres, native_curl, stretched_curls},
    sparse::{Csr, norm2},
};
type Result<T> = std::result::Result<T, String>;
pub struct OpenHarmonic {
    pub ch: Csr<C64>,
    pub ce: Csr<C64>,
    local: Vec<C64>,
    pub wd: f64,
    scale: f64,
    restart: usize,
    cycles: usize,
}
pub struct OpenSolution {
    pub electric: Vec<C64>,
    pub magnetic: Vec<C64>,
    pub relative_residual: f64,
    pub iterations: usize,
    pub solve_seconds: f64,
}
impl OpenHarmonic {
    /// Conservative live sparse preparation + physical/source + Krylov estimate.
    /// Not measured RSS. This is coupon-only admission, not a full-array gate.
    pub fn estimated_total_bytes(ne: usize, nh: usize, restart: usize) -> Result<usize> {
        let electric_per = 1696usize
            .checked_add(
                16usize
                    .checked_mul(restart.checked_add(24).ok_or("size overflow")?)
                    .ok_or("size overflow")?,
            )
            .ok_or("size overflow")?;
        ne.checked_mul(electric_per)
            .and_then(|v| nh.checked_mul(480).and_then(|h| v.checked_add(h)))
            .and_then(|v| v.checked_add(16 << 20))
            .ok_or("complete memory estimate overflow".into())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mesh: &PhysicalMesh,
        dt: f64,
        frequency_hz: f64,
        profiles: &[f64],
        max_electric: usize,
        max_total_bytes: usize,
        restart: usize,
        cycles: usize,
    ) -> Result<Self> {
        let ne = mesh.ie.len();
        if ne > max_electric
            || ne > 250000
            || restart == 0
            || restart > 200
            || cycles == 0
            || cycles > 200
        {
            return Err("open harmonic bounded resource gate".into());
        }
        let bytes = Self::estimated_total_bytes(ne, mesh.sh.len(), restart)?;
        if bytes > max_total_bytes {
            return Err(format!(
                "open harmonic complete preparation/solve budget: {bytes} bytes"
            ));
        }
        if !dt.is_finite()
            || dt <= 0.
            || dt >= mesh.cfl_limit()
            || !frequency_hz.is_finite()
            || frequency_hz <= 0.
        {
            return Err("open harmonic frequency/CFL".into());
        }
        if mesh.pec.iter().any(|v| *v != 0) || mesh.copper_loss.iter().any(|v| *v != 0.) {
            return Err("initial open harmonic excludes internal PEC/copper".into());
        }
        let omega = std::f64::consts::TAU * frequency_hz;
        let theta = omega * dt;
        if theta >= std::f64::consts::PI {
            return Err("frequency above Nyquist".into());
        }
        let wd = 2. * (theta / 2.).sin() / dt;
        let cosine = (theta / 2.).cos();
        let curl = native_curl(&mesh.layout, &mesh.ie, &mesh.sh, &mesh.widths)
            .map_err(|e| format!("{e:?}"))?;
        let stretched = stretched_curls(&mesh.layout, &curl, profiles, dt, frequency_hz)
            .map_err(|e| format!("{e:?}"))?;
        Ok(Self {
            ch: stretched.ch,
            ce: stretched.ce,
            local: mesh
                .loss
                .iter()
                .map(|v| C64::new(-wd * wd, wd * cosine * v))
                .collect(),
            wd,
            scale: 1. / omega.powi(2),
            restart,
            cycles,
        })
    }
    pub fn apply(&self, x: &[C64]) -> Vec<C64> {
        let mut y = self.ce.matvec_c(&self.ch.matvec_c(x));
        for (i, v) in y.iter_mut().enumerate() {
            *v = (*v + self.local[i] * x[i]) * self.scale;
        }
        y
    }
    pub fn apply_adjoint(&self, x: &[C64]) -> Vec<C64> {
        let mut y = self
            .ch
            .conj()
            .transpose()
            .matvec_c(&self.ce.conj().transpose().matvec_c(x));
        for (i, v) in y.iter_mut().enumerate() {
            *v = (*v + self.local[i].conj() * x[i]) * self.scale;
        }
        y
    }
    pub fn solve(&self, fe: &[C64], fh: &[C64], tolerance: f64) -> Result<OpenSolution> {
        if fe.len() != self.local.len()
            || fh.len() != self.ch.nrows
            || fe
                .iter()
                .chain(fh)
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
            || !tolerance.is_finite()
            || tolerance <= 0.
            || tolerance > 1e-6
        {
            return Err("invalid harmonic forcing/residual gate".into());
        }
        let mut rhs = self.ce.matvec_c(fh);
        for (i, v) in rhs.iter_mut().enumerate() {
            *v = (*v + C64::new(0., self.wd) * fe[i]) * self.scale;
        }
        if norm2(&rhs) == 0. {
            return Err("zero harmonic forcing".into());
        }
        let apply = |v: &[C64]| self.apply(v);
        let started = std::time::Instant::now();
        let mut iterations = 0usize;
        let mut x = vec![C64::new(0., 0.); rhs.len()];
        // Separate restart cycles expose progress and permit bounded wall admission.
        for cycle in 0..self.cycles {
            let (next, _) = gmres(
                &apply,
                &rhs,
                Some(&x),
                tolerance * 0.1,
                0.,
                self.restart,
                1,
                &|v| v.to_vec(),
                &mut |_| {
                    iterations += 1;
                },
            );
            x = next;
            let r = norm2(
                &apply(&x)
                    .iter()
                    .zip(&rhs)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>(),
            ) / norm2(&rhs);
            if self.local.len() > 20000 {
                eprintln!(
                    "harmonic cycle={} iterations={} true_residual={} elapsed_s={}",
                    cycle + 1,
                    iterations,
                    r,
                    started.elapsed().as_secs_f64()
                );
            }
            if r <= tolerance || !r.is_finite() {
                break;
            }
            if started.elapsed().as_secs_f64() > 300. {
                return Err(format!(
                    "harmonic wall budget exhausted after {iterations} iterations; residual {r}"
                ));
            }
        }
        let residual = norm2(
            &apply(&x)
                .iter()
                .zip(&rhs)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        ) / norm2(&rhs);
        if !residual.is_finite() || residual > tolerance {
            return Err(format!("unconverged open harmonic residual {residual}"));
        }
        let ce = self.ch.matvec_c(&x);
        let h = fh
            .iter()
            .zip(&ce)
            .map(|(f, c)| (f - c) / C64::new(0., self.wd))
            .collect();
        Ok(OpenSolution {
            electric: x,
            magnetic: h,
            relative_residual: residual,
            iterations,
            solve_seconds: started.elapsed().as_secs_f64(),
        })
    }
}

/// Fixed linear physical-field map. Weights multiply phasors without conjugation.
/// For the far-field objective these must come from a validated closed vacuum
/// observer surface and the matching exp(+i omega t) reciprocity kernel.
/// `offset` is a separately known direct incident field at the target.
pub struct LinearFieldObjective {
    pub electric: Vec<(usize, C64)>,
    pub magnetic: Vec<(usize, C64)>,
    pub offset: C64,
}
pub struct ObjectiveAdjoint {
    pub value: C64,
    pub lambda: Vec<C64>,
    pub residual: f64,
}
impl OpenHarmonic {
    pub fn objective_adjoint(
        &self,
        solution: &OpenSolution,
        objective: &LinearFieldObjective,
        tolerance: f64,
    ) -> Result<ObjectiveAdjoint> {
        let ne = self.local.len();
        let nh = self.ch.nrows;
        if solution.electric.len() != ne
            || solution.magnetic.len() != nh
            || objective
                .electric
                .iter()
                .any(|(i, v)| *i >= ne || !v.re.is_finite() || !v.im.is_finite())
            || objective
                .magnetic
                .iter()
                .any(|(i, v)| *i >= nh || !v.re.is_finite() || !v.im.is_finite())
            || !objective.offset.re.is_finite()
            || !objective.offset.im.is_finite()
            || !tolerance.is_finite()
            || tolerance <= 0.
            || tolerance > 1e-6
        {
            return Err("invalid fixed field objective".into());
        }
        let mut value = objective.offset;
        for &(i, w) in &objective.electric {
            value += w * solution.electric[i];
        }
        for &(i, w) in &objective.magnetic {
            value += w * solution.magnetic[i];
        }
        let mut effective = vec![C64::new(0., 0.); ne];
        for &(i, w) in &objective.electric {
            effective[i] += w;
        }
        for &(h, w) in &objective.magnetic {
            let (cols, values) = self.ch.row(h);
            for (&e, &c) in cols.iter().zip(values) {
                effective[e] -= w * c / C64::new(0., self.wd);
            }
        }
        let rhs: Vec<_> = effective.iter().map(|w| w.conj() * value).collect();
        if norm2(&rhs) == 0. {
            return Err("zero objective adjoint forcing".into());
        }
        let chh = self.ch.conj().transpose();
        let ceh = self.ce.conj().transpose();
        let apply = |x: &[C64]| {
            let mut y = chh.matvec_c(&ceh.matvec_c(x));
            for (i, v) in y.iter_mut().enumerate() {
                *v = (*v + self.local[i].conj() * x[i]) * self.scale;
            }
            y
        };
        let (lambda, _) = gmres(
            &apply,
            &rhs,
            None,
            tolerance * 0.1,
            0.,
            self.restart,
            self.cycles,
            &|v| v.to_vec(),
            &mut |_| {},
        );
        let residual = norm2(
            &apply(&lambda)
                .iter()
                .zip(&rhs)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        ) / norm2(&rhs);
        if !residual.is_finite() || residual > tolerance {
            return Err(format!("unconverged open adjoint residual {residual}"));
        }
        Ok(ObjectiveAdjoint {
            value,
            lambda,
            residual,
        })
    }
    /// Exact derivative for fixed source corrections and fixed vacuum observer
    /// weights. Caller must establish the unchanged material-free source collar.
    /// Ratios are d(ie)/ie and d(sh)/sh of the same prepared physical operator.
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit binding of forward, adjoint, objective and constitutive derivative arrays"
    )]
    pub fn height_objective_derivative(
        &self,
        solution: &OpenSolution,
        adjoint: &ObjectiveAdjoint,
        objective: &LinearFieldObjective,
        die_over_ie: &[f64],
        dsh_over_sh: &[f64],
        dloss: &[f64],
        cos_half_step: f64,
    ) -> Result<f64> {
        let ne = self.local.len();
        let nh = self.ch.nrows;
        if die_over_ie.len() != ne
            || dloss.len() != ne
            || dsh_over_sh.len() != nh
            || solution.electric.len() != ne
            || solution.magnetic.len() != nh
            || adjoint.lambda.len() != ne
            || die_over_ie
                .iter()
                .chain(dsh_over_sh)
                .chain(dloss)
                .any(|v| !v.is_finite())
            || !cos_half_step.is_finite()
        {
            return Err("invalid coefficient derivative binding".into());
        }
        let ce = self.ch.matvec_c(&solution.electric);
        let weighted_e: Vec<_> = solution
            .electric
            .iter()
            .zip(die_over_ie)
            .map(|(x, d)| x * d)
            .collect();
        let mut dch_e = self.ch.matvec_c(&weighted_e);
        for i in 0..nh {
            dch_e[i] += ce[i] * dsh_over_sh[i];
        }
        // d(rhs-AE) = dCe(i wd H) - Ce(dCh E) - i wd cos loss' E.
        let h: Vec<_> = solution
            .magnetic
            .iter()
            .map(|v| v * C64::new(0., self.wd))
            .collect();
        let ceh = self.ce.matvec_c(&h);
        let dh: Vec<_> = h.iter().zip(dsh_over_sh).map(|(v, d)| v * d).collect();
        let mut correction = self.ce.matvec_c(&dh);
        let second = self.ce.matvec_c(&dch_e);
        for i in 0..ne {
            correction[i] = (correction[i] + ceh[i] * die_over_ie[i]
                - second[i]
                - C64::new(0., self.wd * cos_half_step * dloss[i]) * solution.electric[i])
                * self.scale;
        }
        let mut explicit = C64::new(0., 0.);
        for &(i, w) in &objective.magnetic {
            explicit -= w * dch_e[i] / C64::new(0., self.wd);
        }
        Ok(
            2. * crate::copper_edit::sparse::vdot(&adjoint.lambda, &correction).re
                + 2. * (adjoint.value.conj() * explicit).re,
        )
    }
}
