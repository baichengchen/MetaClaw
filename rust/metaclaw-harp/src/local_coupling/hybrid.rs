//! CPU full-grid loop for an explicitly supplied local partition and basis.
//! No rank selection, trajectory qualification, GPU scheduling or physical
//! antenna admission is implied. Direct and installed kernels are independent.
use super::preparation::{Binding, LocalPreparation};
use super::{LocalEvaluator, LocalOperator, MAX_LOCAL_STATES, RESISTANCE_OHM, ReducedMaps};
use crate::{
    Error, copper,
    direct::{Config, Direct, Port, State},
    observe::{self, Complex64},
    prepare::PackedCpml,
    update_e_cell, update_h_cell,
};
use std::sync::Arc;

mod checkpoint;
pub use checkpoint::Checkpoint;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridError {
    Input(Error),
    UnsupportedPort,
    LocalCopper,
    LocalCpml,
    ObserverOverlap,
    GeometryBinding,
    SourceBinding,
    FactorBinding,
    InitialLocalHistory,
    InitialReducedState,
    FailedState,
    CheckpointBinding,
}
impl From<Error> for HybridError {
    fn from(e: Error) -> Self {
        Self::Input(e)
    }
}

/// Original FP64 mesh metrics, before conversion to the global FP32 arrays.
/// `source` follows local E order and must include every rank-one port edge.
pub struct Metrics<'a> {
    pub widths: &'a [f64],
    pub sh: &'a [f64],
    pub ie: &'a [f64],
    pub loss: &'a [f64],
    pub source: &'a [f64],
}

/// Gaussian drive on the original Hybrid integer clock with six-sigma delay.
/// The executor also accepts an explicit finite pulse in Config; the caller
/// owns its physical source provenance, as for Direct.
pub fn integer_source(
    steps: usize,
    dt: f64,
    amplitude: f64,
    frequency: f64,
    width: f64,
    phase: f64,
) -> Result<Vec<f64>, Error> {
    if ![dt, amplitude, frequency, width, phase]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err(Error::NonFinite);
    }
    if dt <= 0. || frequency <= 0. || width <= 0. || phase.abs() > core::f64::consts::PI {
        return Err(Error::InvalidCoefficient);
    }
    let sigma = 1. / (core::f64::consts::TAU * width);
    let values: Vec<_> = (0..steps)
        .map(|step| {
            let tau = step as f64 * dt - 6. * sigma;
            amplitude
                * (-0.5 * (tau / sigma).powi(2)).exp()
                * (core::f64::consts::TAU * frequency * tau + phase).cos()
        })
        .collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(values)
}

/// Binds one immutable full-grid configuration to its derived curl columns.
pub struct Plan<'a> {
    config: Config<'a>,
    electric: Vec<usize>,
    magnetic: Vec<usize>,
    operator: Arc<LocalOperator>,
    binding: Binding,
    reused_factors: bool,
}
impl<'a> Plan<'a> {
    /// Borrow the exact admitted grid/source/output configuration.
    pub fn config(&self) -> Config<'a> {
        self.config
    }
    /// Check factor ownership without allocating a second full-grid state.
    pub fn validate_maps(&self, maps: Option<&ReducedMaps<'_>>) -> Result<(), HybridError> {
        if maps.is_some_and(|m| !std::ptr::eq(m.operator, self.operator.as_ref())) {
            return Err(HybridError::FactorBinding);
        }
        Ok(())
    }
    pub fn prepare(
        config: Config<'a>,
        electric: &[usize],
        metrics: Metrics<'_>,
    ) -> Result<Self, HybridError> {
        Self::prepare_with_cache(config, electric, metrics, None)
    }
    /// Re-run every support/geometry/source guard before selecting immutable
    /// matching factors. A mismatch fails without altering the previous cache.
    pub fn prepare_with_cache(
        config: Config<'a>,
        electric: &[usize],
        metrics: Metrics<'_>,
        cache: Option<&LocalPreparation>,
    ) -> Result<Self, HybridError> {
        let Port::RankOne { indices, g } = config.port else {
            return Err(HybridError::UnsupportedPort);
        };
        if config.resistance != RESISTANCE_OHM || !config.lumped_elements.is_empty() {
            return Err(HybridError::UnsupportedPort);
        }
        // Reuse all existing Direct structural checks. The temporary zero state
        // is dropped here; only construction allocates, never the step/reset path.
        drop(Direct::new(config)?);
        if electric.is_empty() || electric.len() > MAX_LOCAL_STATES {
            return Err(Error::Shape.into());
        }
        let l = &config.layout;
        let c = &config.coefficients;
        let mut ordered = electric.to_vec();
        ordered.sort_unstable();
        if ordered != electric || ordered.windows(2).any(|w| w[0] == w[1]) {
            return Err(Error::DuplicateIndex.into());
        }
        if electric.iter().any(|&i| i >= l.count(true)) {
            return Err(Error::InvalidIndex.into());
        }
        if electric.iter().any(|&i| c.pec[i] != 0) {
            return Err(Error::Overlap.into());
        }
        if config
            .copper
            .is_some_and(|s| s.indices.iter().any(|i| electric.contains(i)))
        {
            return Err(HybridError::LocalCopper);
        }
        for (full, represented) in [
            (metrics.widths, c.widths),
            (metrics.sh, c.sh),
            (metrics.ie, c.ie),
        ] {
            if full.len() != represented.len()
                || full
                    .iter()
                    .zip(represented)
                    .any(|(&a, &b)| !a.is_finite() || (a as f32).to_bits() != b.to_bits())
            {
                return Err(HybridError::GeometryBinding);
            }
        }
        if metrics.widths.iter().chain(metrics.ie).any(|x| *x <= 0.)
            || metrics.sh.iter().any(|x| *x < 0.)
        {
            return Err(HybridError::GeometryBinding);
        }
        if metrics.loss.len() != l.count(true)
            || metrics.loss.iter().any(|x| !x.is_finite() || *x < 0.)
            || metrics.source.len() != electric.len()
        {
            return Err(HybridError::GeometryBinding);
        }
        for (j, &id) in electric.iter().enumerate() {
            let rate = metrics.loss[id];
            let denominator = 1. + config.dt * rate / 2.;
            if (((1. - config.dt * rate / 2.) / denominator) as f32).to_bits() != c.ca[id].to_bits()
                || ((config.dt / denominator) as f32).to_bits() != c.cb[id].to_bits()
            {
                return Err(HybridError::GeometryBinding);
            }
            let port_position = indices.iter().position(|&i| i == id);
            let expected = port_position.map_or(0., |q| g[q]);
            if !metrics.source[j].is_finite()
                || (metrics.source[j] as f32).to_bits() != expected.to_bits()
                || (port_position.is_none() && metrics.source[j] != 0.)
            {
                return Err(HybridError::SourceBinding);
            }
        }
        if indices.iter().any(|i| !electric.contains(i)) {
            return Err(HybridError::SourceBinding);
        }
        let mut entries = Vec::with_capacity(4 * electric.len());
        let mut magnetic = Vec::with_capacity(4 * electric.len());
        for (j, &id) in electric.iter().enumerate() {
            let (component, q) = l.decode(id, true);
            let mut grid = q.map(|x| x as i32);
            for (axis, x) in grid.iter_mut().enumerate() {
                *x += i32::from(axis != component);
            }
            for a in 0..3 {
                if a == component {
                    continue;
                }
                let b = 3 - a - component;
                let sign = if component == (a + 2) % 3 { 1. } else { -1. };
                for (shift, orientation) in [(0, -1.), (-1, 1.)] {
                    let mut point = grid;
                    point[b] += shift;
                    let h = l.magnetic_index(a, point).ok_or(Error::InvalidIndex)?;
                    let value = metrics.ie[id] * sign * orientation * metrics.sh[h]
                        / metrics.widths[l.v[28 + b] as usize + point[b] as usize];
                    entries.push((j, h, value));
                    magnetic.push(h);
                }
            }
        }
        magnetic.sort_unstable();
        magnetic.dedup();
        for (is_electric, ids) in [(true, electric), (false, magnetic.as_slice())] {
            for &id in ids {
                let (component, q) = l.decode(id, is_electric);
                for (axis, &node) in q.iter().enumerate() {
                    if axis == component {
                        continue;
                    }
                    let row = l.profile_row(axis, node + usize::from(is_electric), is_electric);
                    if c.profiles[3 * row] != 1. || c.profiles[3 * row + 1] != 0. {
                        return Err(HybridError::LocalCpml);
                    }
                }
            }
        }
        if let Some(o) = config.observer {
            for (m, &h) in o.magnetic.iter().enumerate() {
                let local = if h { magnetic.as_slice() } else { electric };
                if o.indices[o.offsets[m]..o.offsets[m + 1]]
                    .iter()
                    .any(|i| local.contains(i))
                {
                    return Err(HybridError::ObserverOverlap);
                }
            }
        }
        let mut curl = vec![0.; magnetic.len() * electric.len()];
        for (j, h, value) in entries {
            curl[magnetic.binary_search(&h).expect("assembled row") * electric.len() + j] = value;
        }
        let loss: Vec<_> = electric.iter().map(|&i| metrics.loss[i]).collect();
        let binding = Binding::new(config, electric, &magnetic, &loss);
        let operator = if let Some(previous) = cache {
            previous.reuse(&binding, config.dt, &curl, metrics.source)?
        } else {
            Arc::new(LocalOperator::prepare(
                electric.len(),
                magnetic.len(),
                config.dt,
                &curl,
                metrics.source,
                &loss,
            )?)
        };
        Ok(Self {
            config,
            electric: electric.to_vec(),
            magnetic,
            operator,
            binding,
            reused_factors: cache.is_some(),
        })
    }
    pub fn electric_indices(&self) -> &[usize] {
        &self.electric
    }
    pub fn magnetic_indices(&self) -> &[usize] {
        &self.magnetic
    }
    pub fn operator(&self) -> &LocalOperator {
        &self.operator
    }
    pub fn local_preparation(&self) -> LocalPreparation {
        LocalPreparation {
            binding: self.binding.clone(),
            operator: Arc::clone(&self.operator),
        }
    }
    pub fn reused_factors(&self) -> bool {
        self.reused_factors
    }
    /// Derived FP64 curl, read-only for separately admitted device preparation.
    pub fn curl(&self) -> &[f64] {
        &self.operator.curl
    }
    pub fn project(&self, basis: &[f64], rank: usize) -> Result<ReducedMaps<'_>, Error> {
        self.operator.project(basis, rank)
    }
}

pub struct InitialFields<'a> {
    pub e: &'a [f32],
    pub h: &'a [f32],
    pub he: &'a [f32],
    pub hh: &'a [f32],
    pub copper: &'a [f64],
    pub reduced: &'a [f64],
}

/// Owns fresh global fields and clocks; factors/configuration are borrowed.
/// On arithmetic failure state can be partial and is explicitly poisoned until
/// reset. A failed step never increments completed_steps or admits a result.
pub struct Hybrid<'a> {
    plan: &'a Plan<'a>,
    evaluator: LocalEvaluator<'a>,
    maps: Option<&'a ReducedMaps<'a>>,
    state: State,
    old_e: Vec<f32>,
    old_h: Vec<f32>,
    explicit_h: Vec<f32>,
    old_copper: Vec<f64>,
    zero_z: Vec<f64>,
    packed: Option<PackedCpml>,
    failed: bool,
}
impl<'a> Hybrid<'a> {
    pub fn new(plan: &'a Plan<'a>, maps: Option<&'a ReducedMaps<'a>>) -> Result<Self, HybridError> {
        plan.validate_maps(maps)?;
        let c = &plan.config;
        let ne = c.layout.count(true);
        let nh = c.layout.count(false);
        let no = c.observer.map_or(0, |o| o.magnetic.len());
        let nof = c.observer.map_or(0, |o| o.frequencies.len());
        let packed = c
            .packed_cpml
            .then(|| PackedCpml::new(&c.layout, c.coefficients.profiles))
            .transpose()?;
        let state = State {
            e: vec![0.; ne],
            h: vec![0.; nh],
            he: vec![0.; packed.as_ref().map_or(2 * ne, |p| p.electric_len)],
            hh: vec![0.; packed.as_ref().map_or(2 * nh, |p| p.magnetic_len)],
            port: [0.; 5],
            port_dft: vec![Complex64::default(); 3 * c.frequencies.len()],
            history: vec![[0.; 3]; c.pulse.len()],
            copper: vec![0.; c.copper.map_or(0, |s| s.coupling.len())],
            observer_dft: vec![Complex64::default(); no * nof],
            observer_samples: vec![0; no],
            surface_dft: vec![
                Complex64::default();
                c.surface.map_or(0, |s| s.indices.len()) * c.frequencies.len()
            ],
            lumped: Default::default(),
            completed_steps: 0,
        };
        Ok(Self {
            plan,
            evaluator: maps.map_or_else(
                || LocalEvaluator::full(&plan.operator),
                LocalEvaluator::reduced,
            ),
            maps,
            state,
            old_e: vec![0.; plan.electric.len()],
            old_h: vec![0.; plan.magnetic.len()],
            explicit_h: vec![0.; plan.magnetic.len()],
            old_copper: vec![0.; c.copper.map_or(0, |s| s.indices.len())],
            zero_z: vec![0.; maps.map_or(0, |m| m.rank)],
            packed,
            failed: false,
        })
    }
    pub fn state(&self) -> &State {
        &self.state
    }
    /// Layout of the owned CPML buffers. Dense initialization remains the input
    /// contract; omitted slots must be zero. This does not allocate a readback.
    pub fn packed_cpml(&self) -> Option<&PackedCpml> {
        self.packed.as_ref()
    }
    /// Transfer owned output buffers; allocation-free, with no copied fields.
    pub fn into_state(self) -> State {
        self.state
    }
    pub fn reduced_state(&self) -> &[f64] {
        self.evaluator.output().reduced_state
    }
    pub fn failed(&self) -> bool {
        self.failed
    }
    pub fn reset(&mut self) {
        for a in [
            &mut self.state.e,
            &mut self.state.h,
            &mut self.state.he,
            &mut self.state.hh,
            &mut self.old_e,
            &mut self.old_h,
            &mut self.explicit_h,
        ] {
            a.fill(0.);
        }
        self.state.port.fill(0.);
        self.state.port_dft.fill(Complex64::default());
        self.state.history.fill([0.; 3]);
        self.state.copper.fill(0.);
        self.old_copper.fill(0.);
        self.state.observer_dft.fill(Complex64::default());
        self.state.observer_samples.fill(0);
        self.state.surface_dft.fill(Complex64::default());
        self.state.completed_steps = 0;
        self.failed = false;
        self.evaluator.reset(&self.zero_z).expect("fixed zero rank");
    }
    pub fn initialize_fields(&mut self, initial: InitialFields<'_>) -> Result<(), HybridError> {
        if self.failed {
            return Err(HybridError::FailedState);
        }
        if self.state.completed_steps != 0 {
            return Err(Error::InvalidClock.into());
        }
        for (a, length) in [
            (initial.e, self.state.e.len()),
            (initial.h, self.state.h.len()),
            (initial.he, 2 * self.state.e.len()),
            (initial.hh, 2 * self.state.h.len()),
        ] {
            if a.len() != length {
                return Err(Error::Shape.into());
            }
            if a.iter().any(|x| !x.is_finite()) {
                return Err(Error::NonFinite.into());
            }
        }
        if let Some(packed) = &self.packed {
            for (electric, history) in [(true, initial.he), (false, initial.hh)] {
                let n = self.plan.config.layout.count(electric);
                for term in 0..2 {
                    for t in 0..n {
                        if packed
                            .slot(&self.plan.config.layout, t, term, electric)
                            .is_none()
                            && history[term * n + t] != 0.
                        {
                            return Err(Error::NonzeroOmittedHistory.into());
                        }
                    }
                }
            }
        }
        if initial.copper.len() != self.state.copper.len()
            || initial.reduced.len() != self.zero_z.len()
        {
            return Err(Error::Shape.into());
        }
        if initial
            .copper
            .iter()
            .chain(initial.reduced)
            .any(|x| !x.is_finite())
        {
            return Err(Error::NonFinite.into());
        }
        for (ids, hist, n) in [
            (&self.plan.electric, initial.he, initial.e.len()),
            (&self.plan.magnetic, initial.hh, initial.h.len()),
        ] {
            if ids.iter().any(|&i| hist[i] != 0. || hist[n + i] != 0.) {
                return Err(HybridError::InitialLocalHistory);
            }
        }
        if let Some(m) = self.maps {
            for (j, &i) in self.plan.electric.iter().enumerate() {
                let mut value = 0.;
                for (r, &z) in initial.reduced.iter().enumerate() {
                    value += m.basis[j * m.rank + r] * z;
                }
                if (value as f32).to_bits() != initial.e[i].to_bits() {
                    return Err(HybridError::InitialReducedState);
                }
            }
        }
        self.evaluator.reset(initial.reduced)?;
        self.state.e.copy_from_slice(initial.e);
        self.state.h.copy_from_slice(initial.h);
        if let Some(packed) = &self.packed {
            for (electric, source, target) in [
                (true, initial.he, &mut self.state.he),
                (false, initial.hh, &mut self.state.hh),
            ] {
                let n = self.plan.config.layout.count(electric);
                for term in 0..2 {
                    for t in 0..n {
                        if let Some(slot) = packed.slot(&self.plan.config.layout, t, term, electric)
                        {
                            target[slot] = source[term * n + t];
                        }
                    }
                }
            }
        } else {
            self.state.he.copy_from_slice(initial.he);
            self.state.hh.copy_from_slice(initial.hh);
        }
        self.state.copper.copy_from_slice(initial.copper);
        Ok(())
    }
    pub fn advance(&mut self, count: usize) -> Result<(), HybridError> {
        if self.failed {
            return Err(HybridError::FailedState);
        }
        if count == 0
            || self
                .state
                .completed_steps
                .checked_add(count)
                .is_none_or(|n| n > self.plan.config.pulse.len())
        {
            return Err(Error::InvalidClock.into());
        }
        for _ in 0..count {
            if let Err(e) = self.step() {
                self.failed = true;
                return Err(e.into());
            }
        }
        Ok(())
    }
    fn step(&mut self) -> Result<(), Error> {
        let config = &self.plan.config;
        let l = &config.layout;
        let c = &config.coefficients;
        let s = &mut self.state;
        let ne = s.e.len();
        let nh = s.h.len();
        let step = s.completed_steps;
        for (j, &i) in self.plan.electric.iter().enumerate() {
            self.old_e[j] = s.e[i];
        }
        for (j, &i) in self.plan.magnetic.iter().enumerate() {
            self.old_h[j] = s.h[i];
        }
        for t in 0..nh {
            let slots = [0, 1].map(|term| {
                self.packed
                    .as_ref()
                    .map_or(Some(term * nh + t), |p| p.slot(l, t, term, false))
            });
            let v = update_h_cell(
                t,
                l,
                config.dt as f32,
                c,
                &s.e,
                s.h[t],
                slots.map(|slot| slot.map_or(0., |i| s.hh[i])),
            );
            s.h[t] = v.value;
            for (term, slot) in slots.into_iter().enumerate() {
                if let Some(i) = slot {
                    s.hh[i] = v.history[term];
                }
            }
        }
        for (j, &i) in self.plan.magnetic.iter().enumerate() {
            self.explicit_h[j] = s.h[i];
        }
        let local = self.evaluator.step(
            &self.old_e,
            &self.old_h,
            &self.explicit_h,
            config.pulse[step],
        )?;
        for (j, &i) in self.plan.magnetic.iter().enumerate() {
            s.h[i] = local.magnetic[j];
        }
        if let Some(cu) = config.copper {
            for (m, &i) in cu.indices.iter().enumerate() {
                self.old_copper[m] = f64::from(s.e[i]);
            }
        }
        for t in 0..ne {
            let slots = [0, 1].map(|term| {
                self.packed
                    .as_ref()
                    .map_or(Some(term * ne + t), |p| p.slot(l, t, term, true))
            });
            let v = update_e_cell(
                t,
                l,
                c,
                &s.h,
                s.e[t],
                slots.map(|slot| slot.map_or(0., |i| s.he[i])),
            );
            s.e[t] = v.value;
            for (term, slot) in slots.into_iter().enumerate() {
                if let Some(i) = slot {
                    s.he[i] = v.history[term];
                }
            }
        }
        if let Some(cu) = config.copper {
            let nk = cu.alpha.len();
            for (m, &i) in cu.indices.iter().enumerate() {
                let range = m * nk..(m + 1) * nk;
                s.e[i] = copper::correct_e(
                    s.e[i],
                    c.cb[i],
                    cu.alpha,
                    &cu.coupling[range.clone()],
                    &s.copper[range],
                );
            }
        }
        for (j, &i) in self.plan.electric.iter().enumerate() {
            s.e[i] = local.electric[j];
        }
        s.port[..4].copy_from_slice(&local.terminal);
        s.port[4] += 1.;
        s.history[step] = [s.port[1], s.port[2], s.port[3]];
        for (f, &frequency) in config.frequencies.iter().enumerate() {
            let time = step as f64 * config.dt;
            let angle = -core::f64::consts::TAU * frequency * time;
            let phase = Complex64 {
                re: angle.cos() * config.dt,
                im: angle.sin() * config.dt,
            };
            for a in 0..3 {
                observe::accumulate(&mut s.port_dft[3 * f + a], s.port[a + 1], phase);
            }
        }
        if let Some(cu) = config.copper {
            let nk = cu.alpha.len();
            for (m, &i) in cu.indices.iter().enumerate() {
                for q in 0..nk {
                    let t = m * nk + q;
                    s.copper[t] = copper::update_pole(
                        cu.alpha[q],
                        cu.beta[q],
                        cu.coupling[t],
                        s.copper[t],
                        self.old_copper[m],
                        s.e[i],
                    );
                }
            }
        }
        if let Some(o) = config.observer {
            for (m, &magnetic) in o.magnetic.iter().enumerate() {
                let field = if magnetic { &s.h } else { &s.e };
                let range = o.offsets[m]..o.offsets[m + 1];
                let value =
                    observe::interpolate(field, &o.indices[range.clone()], &o.coefficients[range]);
                for (f, &frequency) in o.frequencies.iter().enumerate() {
                    let phase = observe::phase(frequency, step, config.dt, magnetic);
                    observe::accumulate(
                        &mut s.observer_dft[m * o.frequencies.len() + f],
                        value,
                        Complex64 {
                            re: phase.re * config.dt,
                            im: phase.im * config.dt,
                        },
                    );
                }
                s.observer_samples[m] += 1;
            }
        }
        // Native CPU monitors sample the committed E and corrected H, including
        // local support. Their field clocks and multiply order differ from port.
        if let Some(monitor) = config.surface {
            for (m, &index) in monitor.indices.iter().enumerate() {
                let magnetic = monitor.magnetic[m];
                let field = if magnetic { &s.h } else { &s.e };
                let value = monitor.scales[m] * f64::from(field[index]);
                for (f, &frequency) in config.frequencies.iter().enumerate() {
                    observe::accumulate_surface(
                        &mut s.surface_dft[m * config.frequencies.len() + f],
                        value,
                        observe::phase(frequency, step, config.dt, magnetic),
                        config.dt,
                    );
                }
            }
        }
        if [&s.e, &s.h, &s.he, &s.hh]
            .iter()
            .any(|a| a.iter().any(|x| !x.is_finite()))
            || s.copper.iter().chain(&s.port).any(|x| !x.is_finite())
            || s.port_dft
                .iter()
                .chain(&s.observer_dft)
                .chain(&s.surface_dft)
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        s.completed_steps += 1;
        Ok(())
    }
}
