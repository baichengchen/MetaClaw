//! Original FP64 local full-grid stages, sharing the FP64 Direct state owner.
//! Only rank-one, unstretched local PEC support and exterior observers are
//! admitted. Caller trajectory qualification and mode choice remain separate.
use super::executor::{Config, Direct, State, accumulate, update_e, update_h};
use crate::{
    Error,
    local_coupling::{
        MAX_LOCAL_STATES, RESISTANCE_OHM,
        float64::{Evaluator, Maps, Operator},
        hybrid::HybridError,
    },
};
use std::sync::Arc;

/// Immutable factors only. Dynamic fields, trajectory qualification and timing
/// are deliberately not cached. Rebinding checks the represented local operator.
#[derive(Clone)]
pub struct Preparation {
    binding: Binding,
    operator: Arc<Operator>,
}
#[derive(Clone, PartialEq)]
struct Binding {
    layout: crate::Layout,
    electric: Vec<usize>,
    magnetic: Vec<usize>,
    electric_coefficients: Vec<[u64; 3]>,
    magnetic_coefficients: Vec<u64>,
    loss: Vec<u64>,
}
impl Preparation {
    pub fn shares_factor_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.operator, &other.operator)
    }
}

pub struct Plan<'a> {
    config: Config<'a>,
    electric: Vec<usize>,
    magnetic: Vec<usize>,
    operator: Arc<Operator>,
    preparation: Preparation,
    reused: bool,
}
impl<'a> Plan<'a> {
    pub fn prepare(
        config: Config<'a>,
        electric: &[usize],
        loss: &[f64],
    ) -> Result<Self, HybridError> {
        Self::prepare_with_cache(config, electric, loss, None)
    }
    pub fn prepare_with_cache(
        config: Config<'a>,
        electric: &[usize],
        loss: &[f64],
        previous: Option<&Preparation>,
    ) -> Result<Self, HybridError> {
        config.validate()?;
        if config.resistance != RESISTANCE_OHM {
            return Err(HybridError::UnsupportedPort);
        }
        if electric.is_empty()
            || electric.len() > MAX_LOCAL_STATES
            || loss.len() != config.layout.count(true)
        {
            return Err(Error::Shape.into());
        }
        if electric.windows(2).any(|v| v[0] >= v[1]) {
            return Err(Error::DuplicateIndex.into());
        }
        let l = &config.layout;
        let c = &config.coefficients;
        if electric.iter().any(|&i| i >= l.count(true)) {
            return Err(Error::InvalidIndex.into());
        }
        if electric.iter().any(|&i| c.pec[i] != 0) {
            return Err(Error::Overlap.into());
        }
        if config.indices.iter().any(|i| !electric.contains(i)) {
            return Err(HybridError::SourceBinding);
        }
        let mut source = vec![0.; electric.len()];
        for (j, &i) in electric.iter().enumerate() {
            let rate = loss[i];
            let den = 1. + config.dt * rate / 2.;
            if !rate.is_finite()
                || rate < 0.
                || ((1. - config.dt * rate / 2.) / den).to_bits() != c.ca[i].to_bits()
                || (config.dt / den).to_bits() != c.cb[i].to_bits()
            {
                return Err(HybridError::GeometryBinding);
            }
            source[j] = config
                .indices
                .iter()
                .position(|&q| q == i)
                .map_or(0., |q| config.g[q]);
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
                    let mut p = grid;
                    p[b] += shift;
                    let h = l.magnetic_index(a, p).ok_or(Error::InvalidIndex)?;
                    let value = c.ie[id] * sign * orientation * c.sh[h]
                        / c.widths[l.v[28 + b] as usize + p[b] as usize];
                    entries.push((j, h, value));
                    magnetic.push(h);
                }
            }
        }
        magnetic.sort_unstable();
        magnetic.dedup();
        for (e, ids) in [(true, electric), (false, magnetic.as_slice())] {
            for &id in ids {
                let (component, q) = l.decode(id, e);
                for (axis, &node) in q.iter().enumerate() {
                    if axis == component {
                        continue;
                    }
                    let row = l.profile_row(axis, node + usize::from(e), e);
                    if c.profiles[3 * row] != 1. || c.profiles[3 * row + 1] != 0. {
                        return Err(HybridError::LocalCpml);
                    }
                }
            }
        }
        if let Some(o) = config.observer {
            for (m, &h) in o.magnetic.iter().enumerate() {
                let ids = if h { magnetic.as_slice() } else { electric };
                if o.indices[o.offsets[m]..o.offsets[m + 1]]
                    .iter()
                    .any(|i| ids.contains(i))
                {
                    return Err(HybridError::ObserverOverlap);
                }
            }
        }
        let mut curl = vec![0.; electric.len() * magnetic.len()];
        for (j, h, value) in entries {
            curl[magnetic.binary_search(&h).expect("assembled row") * electric.len() + j] = value;
        }
        let local_loss: Vec<_> = electric.iter().map(|&i| loss[i]).collect();
        let binding = Binding {
            layout: config.layout,
            electric: electric.to_vec(),
            magnetic: magnetic.clone(),
            electric_coefficients: electric
                .iter()
                .map(|&i| [c.ie[i].to_bits(), c.ca[i].to_bits(), c.cb[i].to_bits()])
                .collect(),
            magnetic_coefficients: magnetic.iter().map(|&i| c.sh[i].to_bits()).collect(),
            loss: local_loss.iter().map(|v| v.to_bits()).collect(),
        };
        let operator = if let Some(p) = previous {
            let exact = |a: &[f64], b: &[f64]| {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
            };
            if p.binding != binding
                || p.operator.dt.to_bits() != config.dt.to_bits()
                || !exact(&curl, &p.operator.curl)
                || !exact(&source, &p.operator.source_geometry)
            {
                return Err(HybridError::FactorBinding);
            }
            Arc::clone(&p.operator)
        } else {
            Arc::new(Operator::prepare(
                electric.len(),
                magnetic.len(),
                config.dt,
                &curl,
                &source,
                &local_loss,
            )?)
        };
        let preparation = Preparation {
            binding,
            operator: Arc::clone(&operator),
        };
        Ok(Self {
            config,
            electric: electric.to_vec(),
            magnetic,
            operator,
            preparation,
            reused: previous.is_some(),
        })
    }
    pub fn config(&self) -> Config<'a> {
        self.config
    }
    pub fn electric_indices(&self) -> &[usize] {
        &self.electric
    }
    pub fn magnetic_indices(&self) -> &[usize] {
        &self.magnetic
    }
    pub fn operator(&self) -> &Operator {
        &self.operator
    }
    pub fn preparation(&self) -> Preparation {
        self.preparation.clone()
    }
    pub fn reused_factors(&self) -> bool {
        self.reused
    }
    pub fn project(&self, basis: &[f64], rank: usize) -> Result<Maps<'_>, Error> {
        self.operator.project(basis, rank)
    }
}

pub struct Hybrid<'a> {
    plan: &'a Plan<'a>,
    owner: Direct<'a>,
    local: Evaluator<'a>,
    old_e: Vec<f64>,
    old_h: Vec<f64>,
    new_h: Vec<f64>,
}
impl<'a> Hybrid<'a> {
    pub fn new(
        plan: &'a Plan<'a>,
        maps: Option<&'a Maps<'a>>,
        maximum_owned_bytes: usize,
    ) -> Result<Self, HybridError> {
        let local = Evaluator::new(&plan.operator, maps)?;
        let scratch = 8 * (plan.electric.len() + 2 * plan.magnetic.len()) + local.workspace_bytes();
        let cap = maximum_owned_bytes
            .checked_sub(scratch)
            .ok_or(Error::Overflow)?;
        let owner = Direct::new(plan.config, cap)?;
        Ok(Self {
            plan,
            owner,
            local,
            old_e: vec![0.; plan.electric.len()],
            old_h: vec![0.; plan.magnetic.len()],
            new_h: vec![0.; plan.magnetic.len()],
        })
    }
    pub fn state(&self) -> &State {
        self.owner.state()
    }
    pub fn reduced_state(&self) -> &[f64] {
        self.local.reduced_state()
    }
    pub fn reset(&mut self) {
        self.owner.reset();
        self.local.reset();
        self.old_e.fill(0.);
        self.old_h.fill(0.);
        self.new_h.fill(0.);
    }
    pub fn advance(
        &mut self,
        count: usize,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<usize, HybridError> {
        if self.owner.failed
            || count
                > self
                    .plan
                    .config
                    .pulse
                    .len()
                    .saturating_sub(self.owner.state.completed_steps)
        {
            return Err(HybridError::FailedState);
        }
        let before = self.owner.state.completed_steps;
        for _ in 0..count {
            if cancel() {
                break;
            }
            if let Err(e) = self.step() {
                self.owner.failed = true;
                return Err(e);
            }
        }
        if let Err(e) = self.owner.validate_state() {
            self.owner.failed = true;
            return Err(e.into());
        }
        Ok(self.owner.state.completed_steps - before)
    }
    fn step(&mut self) -> Result<(), HybridError> {
        let c = &self.plan.config;
        let s = &mut self.owner.state;
        for (j, &i) in self.plan.electric.iter().enumerate() {
            self.old_e[j] = s.e[i];
        }
        for (q, &i) in self.plan.magnetic.iter().enumerate() {
            self.old_h[q] = s.h[i];
        }
        update_h(c, s);
        for (q, &i) in self.plan.magnetic.iter().enumerate() {
            self.new_h[q] = s.h[i];
        }
        let source = c.pulse[s.completed_steps];
        let electric = self
            .local
            .step(&self.old_e, &self.old_h, &mut self.new_h, source)?;
        for (q, &i) in self.plan.magnetic.iter().enumerate() {
            s.h[i] = self.new_h[q];
        }
        update_e(c, s);
        let (mut voltage, mut old_voltage) = (0., 0.);
        for (j, &i) in self.plan.electric.iter().enumerate() {
            s.e[i] = electric[j];
            voltage += self.plan.operator.source_geometry[j] * s.e[i];
            old_voltage += self.plan.operator.source_geometry[j] * self.old_e[j];
        }
        s.port[0] = voltage;
        s.port[1] = 0.5 * (voltage + old_voltage);
        s.port[3] = source;
        s.port[2] = (source - s.port[1]) / c.resistance;
        s.port[4] += 1.;
        accumulate(c, s, 0.);
        Ok(())
    }
}
