//! Private test-only 450-DOF source lease and bounded CPU parity control.
//! No production source/observer authority or GPU API.
use super::{
    CpmlSettings, HeightField, Material, PhysicalMesh,
    boundary64::exterior_cpml,
    cpml_profiles,
    global_harmonic64::GlobalHarmonic64,
    open_harmonic::{LinearFieldObjective, OpenHarmonic, OpenSolution},
    reciprocal_adjoint::{SourceRole, VirtualElectricIncrement, passive_rhs},
    sampler64::PhysicalSampler64,
};
use crate::{copper_edit::C64 as C, tiled_grid::Field};
use std::sync::Arc;
type Result<T> = std::result::Result<T, &'static str>;
const CAP: u64 = 64 << 20;
fn finite(z: C) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn norm(v: impl Iterator<Item = C>) -> f64 {
    v.fold(0f64, |n, z| n.hypot(z.re).hypot(z.im))
}
fn sum(v: &[u64]) -> Result<u64> {
    v.iter()
        .try_fold(0u64, |n, &v| n.checked_add(v).ok_or("byte overflow"))
}
fn checked_bytes(n: u64, width: u64) -> Result<u64> {
    n.checked_mul(width).ok_or("byte overflow")
}
struct FrozenOperator {
    op: OpenHarmonic,
    mesh: PhysicalMesh,
    profiles: Vec<f64>,
    weights: Vec<C>,
    fe: Vec<C>,
    fh: Vec<C>,
    dt: f64,
    frequency: f64,
    admitted: u64,
}
struct FrozenObjective {
    operator: Arc<FrozenOperator>,
    value: LinearFieldObjective,
}
struct VerifiedForward {
    objective: Arc<FrozenObjective>,
    fields: OpenSolution,
    q: C,
    residual: f64,
}
struct VirtualPlan {
    forward: Arc<VerifiedForward>,
    increments: Vec<(u64, C)>,
    admitted: u64,
}
struct VirtualLease {
    plan: Arc<VirtualPlan>,
    identity: Arc<()>,
    e: Vec<f64>,
    h: Vec<f64>,
    he: Vec<f64>,
    hh: Vec<f64>,
    pending: bool,
    poisoned: bool,
    completed: u64,
    started: std::time::Instant,
}
struct HostBatch {
    plan: Arc<VirtualPlan>,
    lease: Arc<()>,
    start: u64,
    steps: u8,
    indices: Vec<u64>,
    values: Vec<f64>,
    used: bool,
    magnetic_indices: Vec<u64>,
    magnetic_values: Vec<f64>,
}
impl FrozenOperator {
    fn fixture(budget: u64) -> Result<(Arc<Self>, OpenSolution)> {
        Self::fixture_heights(budget, [0.00121, 0.00173, 0.00227, 0.00281])
    }
    fn fixture_heights(budget: u64, heights: [f64; 4]) -> Result<(Arc<Self>, OpenSolution)> {
        for (h, base) in heights.iter().zip([0.00121, 0.00173, 0.00227, 0.00281]) {
            if !h.is_finite() || (h - base).abs() > 1.000001e-8 {
                return Err("fixed perturbation scope");
            }
        }
        let estimate =
            OpenHarmonic::estimated_total_bytes(450, 756, 200).map_err(|_| "estimate")? as u64;
        let admitted = sum(&[estimate, 1 << 20])?;
        if budget > CAP || admitted > budget {
            return Err("budget");
        }
        let axes = core::array::from_fn(|_| (0..=6).map(|q| q as f64 * 0.001).collect::<Vec<_>>());
        let m = [Material {
            id: "fixed algebra PLA".into(),
            epsilon_r: [2.57; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.1287,
        }];
        let h = [HeightField {
            id: "four unequal heights".into(),
            material: 0,
            origin_m: [0.0015; 3],
            pitch_m: [0.001; 2],
            shape: [2; 2],
            heights_m: heights.to_vec(),
        }];
        let mesh = PhysicalMesh::compile_with_height_fields(axes.clone(), &m, &[], &[], &h, true)
            .map_err(|_| "mesh")?;
        if mesh.ie.len() != 450 || mesh.sh.len() != 756 {
            return Err("closed fixture");
        }
        let dt = 0.5 * mesh.cfl_limit();
        let frequency = 60e9;
        let settings = CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 1e9,
            grading_order: 3.,
        };
        let profiles = cpml_profiles(&mesh, dt, [[1; 2]; 3], settings).map_err(|_| "profiles")?;
        let ap = exterior_cpml(&axes, dt, [[1; 2]; 3], settings).map_err(|_| "profiles")?;
        let op = OpenHarmonic::new(&mesh, dt, frequency, &profiles, 512, CAP as usize, 200, 20)
            .map_err(|_| "operator")?;
        let sampler = PhysicalSampler64::new(&axes, &m, &[], &h, true).map_err(|_| "sampler")?;
        let grid = sampler.layout();
        let global =
            GlobalHarmonic64::new(sampler, &ap, dt, frequency, 1 << 20).map_err(|_| "global")?;
        let weights = (0..450)
            .map(|i| {
                let (c, q) = grid.decode(Field::Electric, i).ok_or("index")?;
                global.row_scale(c, q).map_err(|_| "weight")
            })
            .collect::<Result<Vec<_>>>()?;
        let mut fe = vec![C::new(0., 0.); 450];
        let mut fh = vec![C::new(0., 0.); 756];
        fe[0] = C::new(1e11, 0.3e11);
        fh[0] = C::new(-0.2e11, 0.1e11);
        let fields = op.solve(&fe, &fh, 1e-11).map_err(|_| "forward solve")?;
        Ok((
            Arc::new(Self {
                op,
                mesh,
                profiles,
                weights,
                fe,
                fh,
                dt,
                frequency,
                admitted,
            }),
            fields,
        ))
    }
}
impl FrozenObjective {
    fn fixture(operator: Arc<FrozenOperator>) -> Arc<Self> {
        Arc::new(Self {
            operator,
            value: LinearFieldObjective {
                electric: vec![(449, C::new(0.7, -0.2))],
                magnetic: vec![(0, C::new(0.2, 0.1)), (43, C::new(-0.13, 0.07))],
                offset: C::new(0.03, -0.04),
            },
        })
    }
}
impl VerifiedForward {
    fn check(
        objective: Arc<FrozenObjective>,
        operator: &Arc<FrozenOperator>,
        fields: OpenSolution,
    ) -> Result<Arc<Self>> {
        if !Arc::ptr_eq(&objective.operator, operator)
            || fields.electric.len() != 450
            || fields.magnetic.len() != 756
            || fields
                .electric
                .iter()
                .chain(&fields.magnetic)
                .any(|&z| !finite(z))
        {
            return Err("forward binding");
        }
        let mut rhs = operator.op.ce.matvec_c(&operator.fh);
        let scale = 1. / (core::f64::consts::TAU * operator.frequency).powi(2);
        for (i, r) in rhs.iter_mut().enumerate() {
            *r = (*r + C::new(0., operator.op.wd) * operator.fe[i]) * scale;
        }
        let denominator = norm(rhs.iter().copied());
        let residual = norm(
            operator
                .op
                .apply(&fields.electric)
                .iter()
                .zip(&rhs)
                .map(|(a, b)| a - b),
        ) / denominator;
        let curl = operator.op.ch.matvec_c(&fields.electric);
        let predicted: Vec<_> = operator
            .fh
            .iter()
            .zip(curl)
            .map(|(f, c)| (f - c) / C::new(0., operator.op.wd))
            .collect();
        let magnetic = norm(predicted.iter().zip(&fields.magnetic).map(|(a, b)| a - b))
            / norm(predicted.iter().copied());
        if !denominator.is_finite()
            || denominator == 0.
            || !residual.is_finite()
            || residual > 1e-10
            || !magnetic.is_finite()
            || magnetic > 1e-10
        {
            return Err("true residual");
        }
        let mut q = objective.value.offset;
        for &(i, w) in &objective.value.electric {
            q += w * fields.electric[i];
        }
        for &(i, w) in &objective.value.magnetic {
            q += w * fields.magnetic[i];
        }
        if !finite(q) {
            return Err("objective");
        }
        Ok(Arc::new(Self {
            objective,
            fields,
            q,
            residual,
        }))
    }
}
impl VirtualPlan {
    fn prepare(
        forward: Arc<VerifiedForward>,
        objective: &Arc<FrozenObjective>,
        budget: u64,
    ) -> Result<Arc<Self>> {
        if !Arc::ptr_eq(&forward.objective, objective) {
            return Err("objective binding");
        }
        let o = &objective.operator;
        let admitted = sum(&[
            o.admitted,
            checked_bytes(450, 128)?,
            checked_bytes(756, 32)?,
            65536,
        ])?;
        if budget > CAP || admitted > budget {
            return Err("plan budget");
        }
        let mut effective = vec![C::new(0., 0.); 450];
        for &(i, w) in &objective.value.electric {
            effective[i] += w;
        }
        for &(h, w) in &objective.value.magnetic {
            let (cols, vals) = o.op.ch.row(h);
            for (&e, &c) in cols.iter().zip(vals) {
                effective[e] -= w * c / C::new(0., o.op.wd);
            }
        }
        let mut increments = Vec::with_capacity(450);
        for (i, w) in effective.into_iter().enumerate() {
            let rhs =
                passive_rhs(w.conj() * forward.q, o.weights[i]).map_err(|_| "reciprocal rhs")?;
            if rhs != C::new(0., 0.) {
                let inc = VirtualElectricIncrement::from_scaled_rhs(
                    rhs,
                    o.dt,
                    o.frequency,
                    o.mesh.loss[i],
                )
                .map_err(|_| "increment")?;
                if inc.role() != SourceRole::VirtualAdjointOnly {
                    return Err("role");
                }
                increments.push((i as u64, inc.increment_negative_time()));
            }
        }
        Ok(Arc::new(Self {
            forward,
            increments,
            admitted,
        }))
    }
}
impl VirtualLease {
    fn zeroed(plan: Arc<VirtualPlan>, budget: u64) -> Result<Self> {
        let state = checked_bytes(450 + 756, 24)?; // E/H and two complete histories per sample
        if budget > CAP || sum(&[plan.admitted, state, 65536])? > budget {
            return Err("lease budget");
        }
        Ok(Self {
            plan,
            identity: Arc::new(()),
            e: vec![0.; 450],
            h: vec![0.; 756],
            he: vec![0.; 900],
            hh: vec![0.; 1512],
            pending: false,
            poisoned: false,
            completed: 0,
            started: std::time::Instant::now(),
        })
    }
    fn prepare_batch(&mut self, steps: u8, budget: u64) -> Result<HostBatch> {
        if self.poisoned || self.completed != 0 || self.pending || !(2..=8).contains(&steps) {
            return Err("pending/steps");
        }
        let n = self.plan.increments.len() as u64;
        let bytes = sum(&[
            self.plan.admitted,
            checked_bytes(450 + 756, 24)?,
            checked_bytes(n, 8 * (steps as u64 + 1))?,
            65536,
        ])?;
        if budget > CAP || bytes > budget {
            return Err("batch budget");
        }
        let o = &self.plan.forward.objective.operator;
        let omega = core::f64::consts::TAU * o.frequency;
        let indices = self.plan.increments.iter().map(|p| p.0).collect();
        let mut values = Vec::with_capacity(n as usize * steps as usize);
        for step in 0..steps {
            let phase = C::from_polar(1., -omega * (step as f64 + 0.5) * o.dt);
            for &(_, c) in &self.plan.increments {
                let v = (c * phase).re;
                if !v.is_finite() {
                    return Err("nonfinite batch");
                }
                values.push(v);
            }
        }
        self.pending = true;
        Ok(HostBatch {
            plan: self.plan.clone(),
            lease: self.identity.clone(),
            start: 0,
            steps,
            indices,
            values,
            used: false,
            magnetic_indices: Vec::new(),
            magnetic_values: Vec::new(),
        })
    }
    // Test-only one-shot admission validation: no device call, mutation or commit.
    fn check_once(&self, batch: &mut HostBatch) -> Result<()> {
        if !(2..=8).contains(&batch.steps)
            || self.poisoned
            || self.completed != 0
            || self.started.elapsed().as_secs() >= 120
            || !batch.magnetic_indices.is_empty()
            || !batch.magnetic_values.is_empty()
            || !self.pending
            || batch.used
            || batch.start != 0
            || !Arc::ptr_eq(&batch.plan, &self.plan)
            || !Arc::ptr_eq(&batch.lease, &self.identity)
            || batch.values.len() != batch.indices.len() * batch.steps as usize
        {
            return Err("stale/replayed binding");
        }
        batch.used = true;
        Ok(())
    }
}
#[test]
fn fixed_host_virtual_lease_is_bound_zero_and_nonexecuting() {
    let started = std::time::Instant::now();
    assert!(FrozenOperator::fixture(0).is_err());
    assert!(checked_bytes(u64::MAX, 24).is_err());
    assert!(
        VirtualElectricIncrement::from_scaled_rhs(C::new(f64::from_bits(1), 0.), 5e-13, 60e9, 0.)
            .is_err()
    );
    assert!(
        VirtualElectricIncrement::from_scaled_rhs(C::new(f64::NAN, 0.), 5e-13, 60e9, 0.).is_err()
    );
    let (operator, fields) = FrozenOperator::fixture(CAP).unwrap();
    let objective = FrozenObjective::fixture(operator.clone());
    let bad = |nonfinite: bool| {
        let mut electric = fields.electric.clone();
        electric[0] = if nonfinite {
            C::new(f64::NAN, 0.)
        } else {
            electric[0] + C::new(1., 0.)
        };
        OpenSolution {
            electric,
            magnetic: fields.magnetic.clone(),
            relative_residual: 0.,
            iterations: 0,
            solve_seconds: 0.,
        }
    };
    assert!(VerifiedForward::check(objective.clone(), &operator, bad(true)).is_err());
    assert!(VerifiedForward::check(objective.clone(), &operator, bad(false)).is_err());
    let forward = VerifiedForward::check(objective.clone(), &operator, fields).unwrap();
    assert!(forward.residual < 1e-10);
    assert!(forward.fields.electric.iter().any(|z| z.norm() > 0.));
    assert!(!operator.profiles.is_empty());
    let other_objective = FrozenObjective::fixture(operator.clone());
    assert!(VirtualPlan::prepare(forward.clone(), &other_objective, CAP).is_err());
    assert!(VirtualPlan::prepare(forward.clone(), &objective, 0).is_err());
    let plan = VirtualPlan::prepare(forward, &objective, CAP).unwrap();
    // Independent existing Hermitian-adjoint path includes the complex magnetic
    // objective, physical Fh contribution, and offset. Do not reuse plan's w_eff.
    let oracle = operator
        .op
        .objective_adjoint(&plan.forward.fields, &objective.value, 1e-11)
        .unwrap();
    assert!((oracle.value - plan.forward.q).norm() < 1e-14);
    let oracle_rhs = operator.op.apply_adjoint(&oracle.lambda);
    let mut reconstructed = vec![C::new(0., 0.); 450];
    let omega = core::f64::consts::TAU * operator.frequency;
    for &(i, delta) in &plan.increments {
        let cb = operator.dt / (1. + 0.5 * operator.dt * operator.mesh.loss[i as usize]);
        reconstructed[i as usize] = C::new(0., operator.op.wd / omega.powi(2)) * delta.conj() / cb;
    }
    let (v, _) = crate::copper_edit::harmonic::gmres(
        &|x| operator.op.apply(x),
        &reconstructed,
        None,
        1e-12,
        0.,
        200,
        20,
        &|x| x.to_vec(),
        &mut |_| {},
    );
    let passive_residual = norm(
        operator
            .op
            .apply(&v)
            .iter()
            .zip(&reconstructed)
            .map(|(a, b)| a - b),
    ) / norm(reconstructed.iter().copied());
    assert!(passive_residual < 2e-10);
    let lambda = v
        .iter()
        .zip(&operator.weights)
        .map(|(&v, &w)| super::reciprocal_adjoint::recover_lambda(v, w).unwrap())
        .collect::<Vec<_>>();
    let true_adjoint_residual = norm(
        operator
            .op
            .apply_adjoint(&lambda)
            .iter()
            .zip(&oracle_rhs)
            .map(|(a, b)| a - b),
    ) / norm(oracle_rhs.iter().copied());
    let lambda_difference = norm(lambda.iter().zip(&oracle.lambda).map(|(a, b)| a - b))
        / norm(oracle.lambda.iter().copied());
    assert!(
        true_adjoint_residual < 2e-10,
        "original Hermitian residual {true_adjoint_residual}"
    );
    assert!(
        lambda_difference < 2e-8,
        "independent adjoint mismatch {lambda_difference}"
    );
    println!(
        "independent magnetic objective: oracle_residual={}, passive_residual={passive_residual}, true_adjoint_residual={true_adjoint_residual}, lambda_difference={lambda_difference}",
        oracle.residual
    );

    assert!(VirtualLease::zeroed(plan.clone(), 0).is_err());
    let mut lease = VirtualLease::zeroed(plan.clone(), CAP).unwrap();
    assert!(
        lease
            .e
            .iter()
            .chain(&lease.h)
            .chain(&lease.he)
            .chain(&lease.hh)
            .all(|&v| v == 0.)
    );
    assert!(lease.prepare_batch(1, CAP).is_err());
    assert!(lease.prepare_batch(9, CAP).is_err());
    assert!(lease.prepare_batch(8, 0).is_err());
    let mut batch = lease.prepare_batch(8, CAP).unwrap();
    assert_eq!(3 * batch.steps, 24);
    assert!(
        batch.indices.len() > 1,
        "magnetic objective contributes transpose-curl support"
    );
    assert!(batch.magnetic_indices.is_empty() && batch.magnetic_values.is_empty());
    assert!(batch.indices.windows(2).all(|w| w[0] < w[1]));
    for step in 0..8 {
        for (j, &(_, z)) in plan.increments.iter().enumerate() {
            let angle =
                core::f64::consts::TAU * operator.frequency * (step as f64 + 0.5) * operator.dt;
            let expected = z.re * angle.cos() + z.im * angle.sin();
            assert!(
                (batch.values[step * batch.indices.len() + j] - expected).abs()
                    < 1e-12 * expected.abs().max(1e-30)
            );
        }
    }
    let mut other = VirtualLease::zeroed(plan, CAP).unwrap();
    let _other_batch = other.prepare_batch(2, CAP).unwrap();
    assert!(other.check_once(&mut batch).is_err());
    batch.start = 1;
    assert!(lease.check_once(&mut batch).is_err());
    batch.start = 0;
    lease.check_once(&mut batch).unwrap();
    assert!(lease.check_once(&mut batch).is_err());
    assert!(lease.prepare_batch(2, CAP).is_err());
    assert!(
        lease
            .e
            .iter()
            .chain(&lease.h)
            .chain(&lease.he)
            .chain(&lease.hh)
            .all(|&v| v == 0.)
    );
    assert!(started.elapsed().as_secs() < 120);
    println!(
        "host-only virtual lease: q={:?}, true residual={}, source indices={}, planned_launches={}, bytes_bound={}, elapsed_s={}",
        lease.plan.forward.q,
        lease.plan.forward.residual,
        batch.indices.len(),
        3 * batch.steps,
        lease.plan.admitted,
        started.elapsed().as_secs_f64()
    );
}

#[derive(Clone)]
struct RawState {
    e: Vec<f64>,
    h: Vec<f64>,
    he: Vec<f64>,
    hh: Vec<f64>,
}
impl RawState {
    fn zero() -> Self {
        Self {
            e: vec![0.; 450],
            h: vec![0.; 756],
            he: vec![0.; 900],
            hh: vec![0.; 1512],
        }
    }
    fn finite(&self) -> bool {
        self.e
            .iter()
            .chain(&self.h)
            .chain(&self.he)
            .chain(&self.hh)
            .all(|v| v.is_finite())
    }
    fn equal(&self, other: &Self) {
        assert_eq!(
            [self.e.len(), self.h.len(), self.he.len(), self.hh.len()],
            [other.e.len(), other.h.len(), other.he.len(), other.hh.len()]
        );
        for (a, b) in self
            .e
            .iter()
            .chain(&self.h)
            .chain(&self.he)
            .chain(&self.hh)
            .zip(
                other
                    .e
                    .iter()
                    .chain(&other.h)
                    .chain(&other.he)
                    .chain(&other.hh),
            )
        {
            assert_eq!(a.to_bits(), b.to_bits(), "all-field/history scalar parity");
        }
    }
}
struct PendingRawEndpoint {
    plan: Arc<VirtualPlan>,
    lease: Arc<()>,
    steps: u8,
    state: RawState,
}
impl VirtualLease {
    fn execute_cpu(
        &mut self,
        batch: &mut HostBatch,
        budget: u64,
        inject_after_changed_h: bool,
    ) -> Result<Vec<RawState>> {
        let bytes = sum(&[
            self.plan.admitted,
            checked_bytes(450 + 756, 24 * (2 * batch.steps as u64 + 5))?,
            checked_bytes(450, 16)?,
            checked_bytes(batch.indices.len() as u64, 8 * (batch.steps as u64 + 1))?,
            65536,
        ])?;
        if budget > CAP || bytes > budget {
            return Err("cpu budget");
        }
        self.check_once(batch)?;
        self.poisoned = true; // stays armed across Result errors and unwinding
        let mut pending = PendingRawEndpoint {
            plan: self.plan.clone(),
            lease: self.identity.clone(),
            steps: batch.steps,
            state: RawState {
                e: self.e.clone(),
                h: self.h.clone(),
                he: self.he.clone(),
                hh: self.hh.clone(),
            },
        };
        let o = &self.plan.forward.objective.operator;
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
        let c = crate::float64::Coefficients {
            widths: &o.mesh.widths,
            sh: &o.mesh.sh,
            ie: &o.mesh.ie,
            ca: &ca,
            cb: &cb,
            profiles: &o.profiles,
            pec: &o.mesh.pec,
        };
        c.validate(&o.mesh.layout).map_err(|_| "coefficients")?;
        let mut trace = Vec::with_capacity(batch.steps as usize);
        for step in 0..batch.steps as usize {
            if self.started.elapsed().as_secs() >= 120 {
                return Err("deadline");
            }
            for i in 0..756 {
                let old = pending.state.h[i];
                let history = [pending.state.hh[2 * i], pending.state.hh[2 * i + 1]];
                let next = crate::float64::update_h_cell(
                    i,
                    &o.mesh.layout,
                    o.dt,
                    &c,
                    &pending.state.e,
                    old,
                    history,
                );
                pending.state.h[i] = next.value;
                pending.state.hh[2 * i..2 * i + 2].copy_from_slice(&next.history);
                if inject_after_changed_h && (next.value != old || next.history != history) {
                    return Err("fault after changed H write");
                }
            }
            if step == 0
                && pending
                    .state
                    .h
                    .iter()
                    .chain(&pending.state.hh)
                    .any(|&v| v != 0.)
            {
                return Err("first H not zero");
            }
            for i in 0..450 {
                let next = crate::float64::update_e_cell(
                    i,
                    &o.mesh.layout,
                    &c,
                    &pending.state.h,
                    pending.state.e[i],
                    [pending.state.he[2 * i], pending.state.he[2 * i + 1]],
                );
                pending.state.e[i] = next.value;
                pending.state.he[2 * i..2 * i + 2].copy_from_slice(&next.history);
            }
            for (j, &i) in batch.indices.iter().enumerate() {
                pending.state.e[i as usize] += batch.values[step * batch.indices.len() + j];
            }
            if !pending.state.finite() {
                return Err("nonfinite pending");
            }
            trace.push(pending.state.clone());
        }
        if self.started.elapsed().as_secs() >= 120
            || !Arc::ptr_eq(&pending.plan, &self.plan)
            || !Arc::ptr_eq(&pending.lease, &self.identity)
            || pending.steps != batch.steps
        {
            return Err("endpoint binding/deadline");
        }
        // Only complete success publishes the private raw state. No certificate.
        self.e = pending.state.e;
        self.h = pending.state.h;
        self.he = pending.state.he;
        self.hh = pending.state.hh;
        self.completed = pending.steps as u64;
        self.poisoned = false;
        Ok(trace)
    }
}
// Separately owned scalar control: reverse traversal, direct trigonometric
// source evaluation, no prepared batch values or pending implementation reuse.
fn scalar_oracle(plan: &VirtualPlan, steps: usize) -> Vec<RawState> {
    let o = &plan.forward.objective.operator;
    let mut state = RawState::zero();
    let mut trace = Vec::new();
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
    let c = crate::float64::Coefficients {
        widths: &o.mesh.widths,
        sh: &o.mesh.sh,
        ie: &o.mesh.ie,
        ca: &ca,
        cb: &cb,
        profiles: &o.profiles,
        pec: &o.mesh.pec,
    };
    for step in 0..steps {
        for i in (0..756).rev() {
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
        for i in (0..450).rev() {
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
        let phase = core::f64::consts::TAU * o.frequency * (step as f64 + 0.5) * o.dt;
        for &(i, z) in &plan.increments {
            state.e[i as usize] += z.re * phase.cos() + z.im * phase.sin();
        }
        trace.push(state.clone());
    }
    trace
}
#[test]
fn cpu_virtual_recurrence_parity_and_atomic_failure() {
    let start = std::time::Instant::now();
    let (o, fields) = FrozenOperator::fixture(CAP).unwrap();
    let objective = FrozenObjective::fixture(o.clone());
    let f = VerifiedForward::check(objective.clone(), &o, fields).unwrap();
    let plan = VirtualPlan::prepare(f, &objective, CAP).unwrap();
    for steps in [2, 4, 8] {
        let mut lease = VirtualLease::zeroed(plan.clone(), CAP).unwrap();
        let mut batch = lease.prepare_batch(steps, CAP).unwrap();
        assert!(lease.execute_cpu(&mut batch, 0, false).is_err());
        assert!(!lease.poisoned && !batch.used);
        let trace = lease.execute_cpu(&mut batch, CAP, false).unwrap();
        let reference = scalar_oracle(&plan, steps as usize);
        for (a, b) in trace.iter().zip(&reference) {
            a.equal(b);
        }
        assert!(trace[0].h.iter().chain(&trace[0].hh).all(|&v| v == 0.));
        let mut first = vec![0.; 450];
        let phase = core::f64::consts::TAU * o.frequency * 0.5 * o.dt;
        for &(i, z) in &plan.increments {
            first[i as usize] = z.re * phase.cos() + z.im * phase.sin();
        }
        assert_eq!(trace[0].e, first);
        assert!(trace[0].he.iter().all(|&v| v == 0.));
        assert_eq!(lease.completed, steps as u64);
        assert!(lease.execute_cpu(&mut batch, CAP, false).is_err());
        assert!(
            trace
                .last()
                .unwrap()
                .hh
                .iter()
                .chain(&trace.last().unwrap().he)
                .any(|&v| v != 0.)
        );
        println!(
            "CPU virtual steps={steps}: all E/H/dense histories bitwise parity; nonzero CPML; no GPU/certificate"
        );
    }
    let mut failed = VirtualLease::zeroed(plan, CAP).unwrap();
    let mut batch = failed.prepare_batch(4, CAP).unwrap();
    assert_eq!(
        failed.execute_cpu(&mut batch, CAP, true).err(),
        Some("fault after changed H write")
    );
    assert!(failed.poisoned);
    assert_eq!(failed.completed, 0);
    assert!(
        failed
            .e
            .iter()
            .chain(&failed.h)
            .chain(&failed.he)
            .chain(&failed.hh)
            .all(|&v| v == 0.)
    );
    assert!(failed.execute_cpu(&mut batch, CAP, false).is_err());
    assert!(failed.prepare_batch(2, CAP).is_err());
    assert!(start.elapsed().as_secs() < 120);
}

#[path = "virtual_adjoint_settled.rs"]
mod settled;
