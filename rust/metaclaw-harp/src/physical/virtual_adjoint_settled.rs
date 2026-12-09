//! Private, opt-in settled virtual-adjoint CPU control. No production authority.
//! Normal tests only exercise admission and synthetic fits, never propagation.
use super::*;
use crate::physical::{height_derivative::HeightDerivativePlan, open_harmonic::ObjectiveAdjoint};
const HEIGHTS: [f64; 4] = [0.00121, 0.00173, 0.00227, 0.00281];

const WINDOW: usize = 256;
const WINDOWS: usize = 8;
#[derive(Clone, Copy, Debug)]
enum Experiment {
    Original2048,
    Separate4096,
}
impl Experiment {
    fn windows(self) -> usize {
        match self {
            Self::Original2048 => WINDOWS,
            Self::Separate4096 => 16,
        }
    }
    fn steps(self) -> usize {
        self.windows() * WINDOW
    }
    fn report_bytes(self) -> Result<u64> {
        checked_bytes(
            self.windows() as u64,
            std::mem::size_of::<WindowReport>() as u64,
        )
    }
}
const EXTRA: u64 = 8 << 20;

struct Lifetime {
    started: std::time::Instant,
    failed: bool,
    bytes: u64,
    extra_peak: u64,
}
impl Lifetime {
    fn admit(budget: u64) -> Result<Self> {
        let started = std::time::Instant::now();
        // Two complete conservative operator/preparation/GMRES plans cover the
        // retained baseline and one sequential perturbation. EXTRA covers all
        // state, fit, derivative, residual, report and inline/allocator reserves.
        let one = sum(&[
            OpenHarmonic::estimated_total_bytes(450, 756, 200).map_err(|_| "estimate")? as u64,
            1 << 20,
        ])?;
        let bytes = sum(&[checked_bytes(one, 2)?, EXTRA])?;
        if budget > CAP || bytes > budget {
            return Err("settled total budget");
        }
        Ok(Self {
            started,
            failed: false,
            bytes,
            extra_peak: 0,
        })
    }
    fn capacities(&mut self, bytes: &[u64]) -> Result<()> {
        let actual = sum(bytes)?;
        // Fixed reserve includes inline objects, allocator headers, small
        // fixture arrays/strings and temporary scalar operations. Sparse solve
        // preparation and its work vectors are charged separately twice.
        if sum(&[actual, 1 << 20])? > EXTRA {
            self.failed = true;
            return Err("actual extra capacity");
        }
        self.extra_peak = self.extra_peak.max(actual);
        self.fence()
    }
    fn fence(&mut self) -> Result<()> {
        if self.failed || self.started.elapsed().as_secs_f64() >= 120. {
            self.failed = true;
            return Err("settled lifetime expired/poisoned");
        }
        Ok(())
    }
}
fn capacity<T>(v: &Vec<T>) -> Result<u64> {
    checked_bytes(v.capacity() as u64, std::mem::size_of::<T>() as u64)
}
fn relative(a: &[C], b: &[C]) -> Result<f64> {
    if a.len() != b.len() || a.iter().chain(b).any(|&z| !finite(z)) {
        return Err("relative shape/finite");
    }
    let d = norm(b.iter().copied());
    if !d.is_finite() || d < 1e-250 {
        return Err("unresolved reference norm");
    }
    let r = norm(a.iter().zip(b).map(|(a, b)| a - b)) / d;
    if !r.is_finite() {
        return Err("relative overflow");
    }
    Ok(r)
}
fn gradient_errors(a: &[f64; 4], b: &[f64; 4]) -> Result<[f64; 4]> {
    let scale = b.iter().fold(0f64, |m, v| m.max(v.abs()));
    if a.iter().chain(b).any(|v| !v.is_finite()) || scale < 1e-250 {
        return Err("unresolved gradient");
    }
    Ok(core::array::from_fn(|i| {
        (a[i] - b[i]).abs() / a[i].abs().max(b[i].abs()).max(scale * 1e-12)
    }))
}

// DC + Re(v)*cos(wt) - Im(v)*sin(wt), separately clocked E and H.
struct Fit {
    gram: [[[f64; 3]; 3]; 2],
    sums: Vec<[f64; 3]>,
    samples: usize,
}
impl Fit {
    fn new() -> Self {
        Self {
            gram: [[[0.; 3]; 3]; 2],
            sums: vec![[0.; 3]; 1206],
            samples: 0,
        }
    }
    fn push(&mut self, e: &[f64], h: &[f64], phase_e: f64, phase_h: f64) -> Result<()> {
        if e.len() != 450
            || h.len() != 756
            || self.samples >= WINDOW
            || !phase_e.is_finite()
            || !phase_h.is_finite()
        {
            return Err("fit binding");
        }
        for (f, (values, phase, offset)) in
            [(e, phase_e, 0), (h, phase_h, 450)].into_iter().enumerate()
        {
            let row = [1., phase.cos(), -phase.sin()];
            for (i, &v) in values.iter().enumerate() {
                if !v.is_finite() {
                    return Err("fit nonfinite");
                }
                for (j, &r) in row.iter().enumerate() {
                    self.sums[offset + i][j] += v * r;
                }
            }
            for (i, &a) in row.iter().enumerate() {
                for (j, &b) in row.iter().enumerate() {
                    self.gram[f][i][j] += a * b;
                }
            }
        }
        self.samples += 1;
        Ok(())
    }
    fn finish(self) -> Result<(Vec<C>, Vec<C>)> {
        if self.samples != WINDOW {
            return Err("incomplete fixed window");
        }
        let inv = [inverse(self.gram[0])?, inverse(self.gram[1])?];
        let mut all = Vec::with_capacity(1206);
        for (i, s) in self.sums.iter().enumerate() {
            let a = &inv[usize::from(i >= 450)];
            let re = (0..3).map(|j| a[1][j] * s[j]).sum();
            let im = (0..3).map(|j| a[2][j] * s[j]).sum();
            let z = C::new(re, im);
            if !finite(z) {
                return Err("fit nonfinite result");
            }
            all.push(z);
        }
        let h = all.split_off(450);
        Ok((all, h))
    }
}
fn inverse(a: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let mut q = [[0.; 6]; 3];
    for i in 0..3 {
        q[i][..3].copy_from_slice(&a[i]);
        q[i][i + 3] = 1.;
    }
    for k in 0..3 {
        let p = (k..3)
            .max_by(|&i, &j| q[i][k].abs().total_cmp(&q[j][k].abs()))
            .unwrap();
        if !q[p][k].is_finite() || q[p][k].abs() < 1e-10 {
            return Err("singular fit");
        }
        q.swap(p, k);
        let d = q[k][k];
        for x in &mut q[k] {
            *x /= d;
        }
        let row = q[k];
        for (i, r) in q.iter_mut().enumerate() {
            if i != k {
                let t = r[k];
                for j in 0..6 {
                    r[j] -= t * row[j];
                }
            }
        }
    }
    let out = core::array::from_fn(|i| [q[i][3], q[i][4], q[i][5]]);
    let an = a
        .iter()
        .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0f64, f64::max);
    let bn = out
        .iter()
        .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0f64, f64::max);
    if !bn.is_finite() || an * bn > 100. {
        return Err("fit condition");
    }
    Ok(out)
}
struct Derivatives {
    die: [Vec<f64>; 4],
    dh: [Vec<f64>; 4],
    dl: [Vec<f64>; 4],
    radius: f64,
}
impl Derivatives {
    fn prepare(o: &FrozenOperator) -> Result<Self> {
        let axes = core::array::from_fn(|_| (0..=6).map(|q| q as f64 * 0.001).collect::<Vec<_>>());
        let materials = [Material {
            id: "fixed algebra PLA".into(),
            epsilon_r: [2.57; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.1287,
        }];
        let heights = [HeightField {
            id: "four unequal heights".into(),
            material: 0,
            origin_m: [0.0015; 3],
            pitch_m: [0.001; 2],
            shape: [2; 2],
            heights_m: HEIGHTS.to_vec(),
        }];
        let p = HeightDerivativePlan::new(&axes, &materials, &[], &heights)
            .map_err(|_| "height plan")?;
        let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true)
            .map_err(|_| "sampler")?;
        let grid = sampler.layout();
        let mut out = Self {
            die: core::array::from_fn(|_| vec![0.; 450]),
            dh: core::array::from_fn(|_| vec![0.; 756]),
            dl: core::array::from_fn(|_| vec![0.; 450]),
            radius: f64::INFINITY,
        };
        for pixel in 0..4 {
            for i in 0..450 {
                let (c, q) = grid.decode(Field::Electric, i as u64).ok_or("index")?;
                let d = p.electric(0, pixel, c, q).map_err(|_| "height kink")?;
                out.radius = out.radius.min(d.valid_radius_m);
                out.die[pixel][i] = d.ie / o.mesh.ie[i];
                out.dl[pixel][i] = d.loss;
            }
            for i in 0..756 {
                let (c, q) = grid.decode(Field::Magnetic, i as u64).ok_or("index")?;
                let d = p.magnetic(0, pixel, c, q).map_err(|_| "height kink")?;
                out.radius = out.radius.min(d.valid_radius_m);
                out.dh[pixel][i] = d.sh / o.mesh.sh[i];
            }
        }
        if !out.radius.is_finite() || 1e-8 >= out.radius || 5e-9 >= out.radius {
            return Err("strict perturbation radius");
        }
        Ok(out)
    }
    fn evaluate(&self, plan: &VirtualPlan, adj: &ObjectiveAdjoint) -> Result<[f64; 4]> {
        let f = &plan.forward;
        let o = &f.objective.operator;
        let cosine = (core::f64::consts::TAU * o.frequency * o.dt / 2.).cos();
        let mut g = [0.; 4];
        for (pixel, v) in g.iter_mut().enumerate() {
            *v =
                o.op.height_objective_derivative(
                    &f.fields,
                    adj,
                    &f.objective.value,
                    &self.die[pixel],
                    &self.dh[pixel],
                    &self.dl[pixel],
                    cosine,
                )
                .map_err(|_| "height derivative")?;
        }
        if g.iter().any(|v| !v.is_finite()) {
            return Err("gradient finite");
        }
        Ok(g)
    }
}
#[derive(Debug)]
struct WindowReport {
    window: usize,
    passive: f64,
    magnetic: f64,
    drift_e: Option<f64>,
    drift_h: Option<f64>,
    adjoint: f64,
    lambda: f64,
    gradients: [f64; 4],
    gradient_error: [f64; 4],
}
impl WindowReport {
    fn passes(&self) -> bool {
        self.passive <= 1e-5
            && self.magnetic <= 1e-5
            && self.adjoint <= 1e-5
            && self.lambda <= 1e-4
            && self.drift_e.is_some_and(|v| v <= 1e-5)
            && self.drift_h.is_some_and(|v| v <= 1e-5)
            && self
                .gradient_error
                .iter()
                .all(|v| v.is_finite() && *v <= 1e-3)
            && self.gradients.iter().all(|v| v.is_finite())
    }
}
fn final_gate(reports: &[WindowReport]) -> bool {
    final_gate_for(reports, Experiment::Original2048)
}
fn final_gate_for(reports: &[WindowReport], experiment: Experiment) -> bool {
    let windows = experiment.windows();
    reports.len() == windows
        && reports.iter().enumerate().all(|(i, r)| r.window == i + 1)
        && reports[windows - 3..].iter().all(WindowReport::passes)
}

// This runner is not called by normal tests. The ignored entry additionally
// requires explicit process admission. No source/trajectory certificate exists.
fn run_settled(budget: u64) -> Result<()> {
    run_fixed(budget, Experiment::Original2048)
}
fn run_fixed(budget: u64, experiment: Experiment) -> Result<()> {
    let mut life = Lifetime::admit(budget)?;
    let windows = experiment.windows();
    let steps = experiment.steps();
    life.capacities(&[experiment.report_bytes()?])?;
    println!(
        "phase=admission bytes_bound={} experiment={experiment:?} steps={steps} windows={windows} window_steps={WINDOW} extra_capacity_peak={}",
        life.bytes, life.extra_peak
    );
    let (o, fields) = FrozenOperator::fixture(CAP)?;
    life.fence()?;
    let objective = FrozenObjective::fixture(o.clone());
    let forward = VerifiedForward::check(objective.clone(), &o, fields)?;
    let plan = VirtualPlan::prepare(forward, &objective, CAP)?;
    let deriv = Derivatives::prepare(&o)?;
    let oracle =
        o.op.objective_adjoint(&plan.forward.fields, &objective.value, 1e-11)
            .map_err(|_| "oracle solve")?;
    life.fence()?;
    if !oracle.residual.is_finite() || oracle.residual > 1e-10 {
        return Err("oracle residual");
    }
    // Actual original Hermitian RHS, not A^H applied to an approximate oracle.
    let mut effective = vec![C::new(0., 0.); 450];
    for &(i, w) in &objective.value.electric {
        effective[i] += w;
    }
    for &(h, w) in &objective.value.magnetic {
        let (columns, values) = o.op.ch.row(h);
        for (&i, &v) in columns.iter().zip(values) {
            effective[i] -= w * v / C::new(0., o.op.wd);
        }
    }
    let oracle_rhs = effective
        .iter()
        .map(|w| w.conj() * plan.forward.q)
        .collect::<Vec<_>>();
    if relative(&o.op.apply_adjoint(&oracle.lambda), &oracle_rhs)? > 1e-10 {
        return Err("true oracle residual");
    }
    let derivative_bytes = sum(&[
        deriv
            .die
            .iter()
            .try_fold(0u64, |n, v| sum(&[n, capacity(v)?]))?,
        deriv
            .dh
            .iter()
            .try_fold(0u64, |n, v| sum(&[n, capacity(v)?]))?,
        deriv
            .dl
            .iter()
            .try_fold(0u64, |n, v| sum(&[n, capacity(v)?]))?,
    ])?;
    let baseline_extra = sum(&[
        derivative_bytes,
        capacity(&effective)?,
        capacity(&oracle_rhs)?,
        capacity(&oracle.lambda)?,
        capacity(&plan.increments)?,
        capacity(&plan.forward.fields.electric)?,
        capacity(&plan.forward.fields.magnetic)?,
    ])?;
    life.capacities(&[baseline_extra])?;
    let g = deriv.evaluate(&plan, &oracle)?;
    println!(
        "phase=baseline dt={} frequency={} radius={} q={:?} gradient={g:?} oracle_residual={}",
        o.dt, o.frequency, deriv.radius, plan.forward.q, oracle.residual
    );
    // Fresh strengthened objective, sequential perturbations, no retained bank.
    for delta in [1e-8, 5e-9] {
        for pixel in 0..4 {
            let mut values = [0.; 2];
            for (slot, sign) in [1., -1.].into_iter().enumerate() {
                life.fence()?;
                let mut h = HEIGHTS;
                h[pixel] += sign * delta;
                let (p, fields) = FrozenOperator::fixture_heights(CAP, h)?;
                life.fence()?;
                if p.dt.to_bits() != o.dt.to_bits()
                    || p.profiles != o.profiles
                    || p.weights != o.weights
                {
                    return Err("fixed operator geometry clocks");
                }
                let obj = FrozenObjective::fixture(p.clone());
                let f = VerifiedForward::check(obj, &p, fields)?;
                life.capacities(&[
                    baseline_extra,
                    capacity(&f.fields.electric)?,
                    capacity(&f.fields.magnetic)?,
                ])?;
                values[slot] = f.q.norm_sqr();
                if !values[slot].is_finite() {
                    return Err("finite difference objective overflow");
                }
            }
            let fd = (values[0] - values[1]) / (2. * delta);
            let mut candidate = g;
            candidate[pixel] = fd;
            let err = gradient_errors(&candidate, &g)?[pixel];
            println!(
                "phase=finite_difference pixel={pixel} delta={delta} derivative={fd} oracle={} error={err}",
                g[pixel]
            );
            if err > 2e-4 {
                return Err("fresh strengthened finite difference");
            }
        }
    }
    life.fence()?;
    let mut rhs = vec![C::new(0., 0.); 450];
    let omega = core::f64::consts::TAU * o.frequency;
    let ca = o
        .mesh
        .loss
        .iter()
        .map(|r| (1. - 0.5 * o.dt * r) / (1. + 0.5 * o.dt * r))
        .collect::<Vec<_>>();
    let cb = o
        .mesh
        .loss
        .iter()
        .map(|r| o.dt / (1. + 0.5 * o.dt * r))
        .collect::<Vec<_>>();
    for &(i, z) in &plan.increments {
        rhs[i as usize] = C::new(0., o.op.wd / omega.powi(2)) * z.conj() / cb[i as usize];
    }
    let c = crate::float64::Coefficients {
        widths: &o.mesh.widths,
        sh: &o.mesh.sh,
        ie: &o.mesh.ie,
        ca: &ca,
        cb: &cb,
        profiles: &o.profiles,
        pec: &o.mesh.pec,
    };
    c.validate(&o.mesh.layout)
        .map_err(|_| "coefficient binding")?;
    let mut state = RawState::zero();
    let mut previous: Option<(Vec<C>, Vec<C>)> = None;
    let mut reports = Vec::with_capacity(windows);
    for window in 0..windows {
        let mut fit = Fit::new();
        let previous_bytes = match &previous {
            Some((e, h)) => sum(&[capacity(e)?, capacity(h)?])?,
            None => 0,
        };
        let state_bytes = sum(&[
            capacity(&state.e)?,
            capacity(&state.h)?,
            capacity(&state.he)?,
            capacity(&state.hh)?,
        ])?;
        let persistent_extra = sum(&[
            baseline_extra,
            state_bytes,
            previous_bytes,
            capacity(&rhs)?,
            capacity(&ca)?,
            capacity(&cb)?,
            capacity(&reports)?,
        ])?;
        life.capacities(&[persistent_extra, capacity(&fit.sums)?, 1206 * 32])?; // fit split/finish overlap
        for local in 0..WINDOW {
            life.fence()?;
            let n = window * WINDOW + local;
            for i in 0..756 {
                let q = crate::float64::update_h_cell(
                    i,
                    &o.mesh.layout,
                    o.dt,
                    &c,
                    &state.e,
                    state.h[i],
                    [state.hh[2 * i], state.hh[2 * i + 1]],
                );
                state.h[i] = q.value;
                state.hh[2 * i..2 * i + 2].copy_from_slice(&q.history);
            }
            life.fence()?;
            for i in 0..450 {
                let q = crate::float64::update_e_cell(
                    i,
                    &o.mesh.layout,
                    &c,
                    &state.h,
                    state.e[i],
                    [state.he[2 * i], state.he[2 * i + 1]],
                );
                state.e[i] = q.value;
                state.he[2 * i..2 * i + 2].copy_from_slice(&q.history);
            }
            let phase = C::from_polar(1., -omega * (n as f64 + 0.5) * o.dt);
            for &(i, z) in &plan.increments {
                state.e[i as usize] += (z * phase).re;
            }
            if !state.finite() {
                return Err("transient nonfinite");
            }
            fit.push(
                &state.e,
                &state.h,
                omega * (n as f64 + 1.) * o.dt,
                omega * (n as f64 + 0.5) * o.dt,
            )?;
        }
        let (e, h) = fit.finish()?;
        life.fence()?;
        let predicted_h =
            o.op.ch
                .matvec_c(&e)
                .into_iter()
                .map(|z| -z / C::new(0., o.op.wd))
                .collect::<Vec<_>>();
        let lambda = e
            .iter()
            .zip(&o.weights)
            .map(|(&v, &w)| {
                crate::physical::reciprocal_adjoint::recover_lambda(v, w)
                    .map_err(|_| "lambda scale")
            })
            .collect::<Result<Vec<_>>>()?;
        let adjoint = relative(&o.op.apply_adjoint(&lambda), &oracle_rhs)?;
        let adj = ObjectiveAdjoint {
            value: plan.forward.q,
            lambda,
            residual: adjoint,
        };
        life.capacities(&[
            persistent_extra,
            capacity(&e)?,
            capacity(&h)?,
            capacity(&predicted_h)?,
            capacity(&adj.lambda)?,
            1206 * 64,
        ])?; // apply/gradient temporaries
        let gradients = deriv.evaluate(&plan, &adj)?;
        let report = WindowReport {
            window: window + 1,
            passive: relative(&o.op.apply(&e), &rhs)?,
            magnetic: relative(&h, &predicted_h)?,
            drift_e: previous.as_ref().map(|p| relative(&e, &p.0)).transpose()?,
            drift_h: previous.as_ref().map(|p| relative(&h, &p.1)).transpose()?,
            adjoint,
            lambda: relative(&adj.lambda, &oracle.lambda)?,
            gradients,
            gradient_error: gradient_errors(&gradients, &g)?,
        };
        life.fence()?;
        println!("phase=raw_window {report:?}");
        reports.push(report);
        previous = Some((e, h));
    }
    life.fence()?;
    let pass = match experiment {
        Experiment::Original2048 => final_gate(&reports),
        Experiment::Separate4096 => final_gate_for(&reports, experiment),
    };
    // Final publication fence after evaluation, not merely before fitting.
    life.fence()?;
    println!(
        "phase=terminal passed={pass} raw_windows={} elapsed_s={} bytes_bound={} extra_capacity_peak={}",
        reports.len(),
        life.started.elapsed().as_secs_f64(),
        life.bytes,
        life.extra_peak
    );
    if !pass {
        return Err("fixed settling/adjoint/gradient gates failed");
    }
    Ok(())
}
#[test]
fn settled_admission_fit_and_final_gate_without_propagation() {
    assert!(Lifetime::admit(0).is_err());
    assert!(Lifetime::admit(CAP + 1).is_err());
    let mut life = Lifetime::admit(CAP).unwrap();
    assert!(life.bytes <= CAP);
    assert!(Lifetime::admit(life.bytes - 1).is_err());
    life.started -= std::time::Duration::from_secs(121);
    assert!(life.fence().is_err());
    assert!(life.failed);
    assert!(relative(&[C::new(0., 0.)], &[C::new(0., 0.)]).is_err());
    assert!(relative(&[C::new(f64::NAN, 0.)], &[C::new(1., 0.)]).is_err());
    assert!(gradient_errors(&[0.; 4], &[0.; 4]).is_err());
    let mut fit = Fit::new();
    let e0 = C::new(0.7, -0.2);
    let h0 = C::new(-0.1, 0.3);
    for n in 0..WINDOW {
        let pe = 0.361 * (n as f64 + 1.);
        let ph = 0.361 * (n as f64 + 0.5);
        fit.push(
            &vec![0.13 + e0.re * pe.cos() - e0.im * pe.sin(); 450],
            &vec![-0.4 + h0.re * ph.cos() - h0.im * ph.sin(); 756],
            pe,
            ph,
        )
        .unwrap();
    }
    let (e, h) = fit.finish().unwrap();
    assert!(relative(&e, &vec![e0; 450]).unwrap() < 1e-13);
    assert!(relative(&h, &vec![h0; 756]).unwrap() < 1e-13);
    let mut reports = (1..=8)
        .map(|window| WindowReport {
            window,
            passive: 0.,
            magnetic: 0.,
            drift_e: Some(0.),
            drift_h: Some(0.),
            adjoint: 0.,
            lambda: 0.,
            gradients: [1.; 4],
            gradient_error: [0.; 4],
        })
        .collect::<Vec<_>>();
    assert!(final_gate(&reports));
    for i in 5..8 {
        reports[i].drift_e = None;
        assert!(!final_gate(&reports));
        reports[i].drift_e = Some(0.);
    }
    assert!(!final_gate(&reports[..7]));
    reports[5].gradient_error[0] = 0.1;
    assert!(!final_gate(&reports));
    println!(
        "settled preflight only: bytes_bound={} extra_capacity_peak={} no propagation",
        life.bytes, life.extra_peak
    );
}
#[test]
#[ignore = "requires separate reviewed 2048-step CPU admission"]
fn settled_virtual_adjoint_explicit_run() {
    assert_eq!(
        std::env::var("METACLAW_VIRTUAL_ADJOINT_SETTLED_CPU").as_deref(),
        Ok("450-2048-64MiB-120s")
    );
    if let Err(e) = run_settled(CAP) {
        println!("phase=failure reason={e}");
        panic!("{e}");
    }
}

#[test]
fn settled_fixture_preflight_without_evolution() {
    let mut life = Lifetime::admit(CAP).unwrap();
    let (o, fields) = FrozenOperator::fixture(CAP).unwrap();
    let objective = FrozenObjective::fixture(o.clone());
    let f = VerifiedForward::check(objective.clone(), &o, fields).unwrap();
    let plan = VirtualPlan::prepare(f, &objective, CAP).unwrap();
    let d = Derivatives::prepare(&o).unwrap();
    for delta in [1e-8, 5e-9] {
        assert!(delta < d.radius);
    }
    assert_eq!(plan.increments.len(), 5);
    assert!(plan.increments.iter().all(|(_, v)| finite(*v)));
    life.fence().unwrap();
    println!(
        "settled fixture preflight: dt={} steps_per_cycle={} min_radius={} bytes_bound={} no evolution",
        o.dt,
        1. / (o.frequency * o.dt),
        d.radius,
        life.bytes
    );
}

#[test]
fn separate4096_report_admission_and_final_three_gates() {
    let experiment = Experiment::Separate4096;
    assert_eq!(experiment.steps(), 4096);
    assert_eq!(experiment.windows(), 16);
    assert_eq!(Experiment::Original2048.steps(), 2048);
    let mut life = Lifetime::admit(CAP).unwrap();
    life.capacities(&[experiment.report_bytes().unwrap()])
        .unwrap();
    let mut reports = (1..=16)
        .map(|window| WindowReport {
            window,
            passive: 0.,
            magnetic: 0.,
            drift_e: Some(0.),
            drift_h: Some(0.),
            adjoint: 0.,
            lambda: 0.,
            gradients: [1.; 4],
            gradient_error: [0.; 4],
        })
        .collect::<Vec<_>>();
    assert!(final_gate_for(&reports, experiment));
    assert!(!final_gate(&reports));
    assert!(!final_gate_for(&reports[..8], experiment));
    for i in 13..16 {
        reports[i].drift_e = None;
        assert!(!final_gate_for(&reports, experiment));
        reports[i].drift_e = Some(0.);
        reports[i].adjoint = 1.0001e-5;
        assert!(!final_gate_for(&reports, experiment));
        reports[i].adjoint = 0.;
    }
    reports[12].passive = 1.; // prior window is a drift reference, not a fourth terminal gate.
    assert!(final_gate_for(&reports, experiment));
    println!(
        "separate4096 preflight: reports_bytes={} total_bound={} no propagation",
        experiment.report_bytes().unwrap(),
        life.bytes
    );
}
#[test]
#[ignore = "requires separate reviewed 4096-step CPU admission"]
fn settled_virtual_adjoint_separate4096_explicit_run() {
    assert_eq!(
        std::env::var("METACLAW_VIRTUAL_ADJOINT_SETTLED_CPU").as_deref(),
        Ok("450-4096-64MiB-120s")
    );
    if let Err(e) = run_fixed(CAP, Experiment::Separate4096) {
        println!("phase=failure experiment=Separate4096 reason={e}");
        panic!("{e}");
    }
}
