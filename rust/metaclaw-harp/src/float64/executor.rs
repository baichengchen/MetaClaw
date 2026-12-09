//! Dense-history FP64 CPU propagation with the same physics as the FP32
//! Direct route: the original rank-one PEC terminal, the uniform-current port
//! mode, the openEMS-compatible `distributed_edges` port, surface-admittance
//! copper and the closed-surface power monitor ([`Direct::with_physics`]).
//! Arithmetic and stage order follow the native `antenna_cpu.cpp` and
//! `antenna_yee.hpp` with `REAL=double`. No implicit conversion from a FP32
//! configuration is accepted. All buffers are allocated before stepping;
//! cancellation occurs between complete steps.
use super::{Coefficients, update_e_cell, update_h_cell};
pub use crate::direct::{Copper, ModalReduction, SurfaceMonitor};
use crate::{
    Error, Layout,
    dispersive_scene::{PreparedDispersion, State64 as DispersionState},
    direct::Observer,
    observe::{self, Complex64},
    port,
    port_models::distributed::{self, DistributedPort},
};

/// Native `distributed_edges` step arrays aligned with `Config::indices`
/// (`port_edge_rate/drive/voltage`, `port_loop_*`). With this port the
/// configuration's rank-one `g` must be empty and `resistance` is not read.
#[derive(Clone, Copy)]
pub struct Distributed<'a> {
    pub rate: &'a [f64],
    pub drive: &'a [f64],
    pub voltage: &'a [f64],
    pub loop_indices: &'a [usize],
    pub loop_weights: &'a [f64],
}

impl<'a> Distributed<'a> {
    /// Borrow a compiled distributed port; `Config::indices` must be
    /// `port.indices`.
    pub fn from_port(port: &'a DistributedPort) -> Self {
        Self {
            rate: &port.rate,
            drive: &port.drive,
            voltage: &port.voltage,
            loop_indices: &port.loop_indices,
            loop_weights: &port.loop_weights,
        }
    }

    fn validate(&self, edges: usize, nh: usize) -> Result<(), Error> {
        if edges == 0
            || [self.rate, self.drive, self.voltage]
                .iter()
                .any(|a| a.len() != edges)
            || self.loop_indices.is_empty()
            || self.loop_weights.len() != self.loop_indices.len()
        {
            return Err(Error::Shape);
        }
        if self.loop_indices.iter().any(|&i| i >= nh) {
            return Err(Error::InvalidIndex);
        }
        for values in [self.rate, self.drive, self.voltage, self.loop_weights] {
            finite(values)?;
        }
        if self.rate.iter().any(|r| *r <= 0.) {
            return Err(Error::InvalidCoefficient);
        }
        Ok(())
    }
}

/// Uniform physical tangential electric mode on `Config::indices`
/// (`antenna_port_mode_one` and the CUDA 256-lane `antenna_port_mode`).
/// `Config::g` must be empty; `Config::resistance` is the Thevenin load.
/// `zero_indices` are the dedicated midpoint-zero transverse constraints.
#[derive(Clone, Copy)]
pub struct Uniform<'a> {
    pub u: &'a [f64],
    pub metric: f64,
    pub zero_indices: &'a [usize],
    pub reduction: ModalReduction,
}

impl Uniform<'_> {
    fn validate_shape(&self, edges: usize) -> Result<(), Error> {
        if edges == 0 || self.u.len() != edges {
            return Err(Error::Shape);
        }
        finite(self.u)?;
        if !self.metric.is_finite() || self.metric <= 0. {
            return Err(Error::InvalidCoefficient);
        }
        Ok(())
    }
}

/// Source terminal of an FP64 Direct.
#[derive(Clone, Copy)]
pub enum Terminal<'a> {
    /// Original midpoint rank-one resistor on `Config::indices`/`Config::g`.
    RankOne,
    Uniform(Uniform<'a>),
    Distributed(Distributed<'a>),
}

/// Physics bound beside the frozen [`Config`] shape. The default is the
/// original rank-one PEC contract without copper or power monitors.
#[derive(Clone, Copy)]
pub struct Physics<'a> {
    pub terminal: Terminal<'a>,
    pub copper: Option<Copper<'a>>,
    pub surface: Option<SurfaceMonitor<'a>>,
    pub lumped_elements: &'a [crate::lumped_scene::PreparedElement],
}

impl Default for Physics<'_> {
    fn default() -> Self {
        Self {
            terminal: Terminal::RankOne,
            copper: None,
            surface: None,
            lumped_elements: &[],
        }
    }
}

impl Physics<'_> {
    /// True when this binding is exactly the original rank-one contract.
    pub fn is_rank_one_only(&self) -> bool {
        matches!(self.terminal, Terminal::RankOne)
            && self.copper.is_none()
            && self.surface.is_none()
            && self.lumped_elements.is_empty()
    }

    /// Complete admission of the configuration together with this physics.
    pub fn validate(&self, c: &Config<'_>) -> Result<(), Error> {
        c.validate_base(self)?;
        let ne = c.layout.count(true);
        let nh = c.layout.count(false);
        let zero: &[usize] = match self.terminal {
            Terminal::Uniform(m) => m.zero_indices,
            _ => &[],
        };
        if !zero.is_empty() {
            unique_in_range(zero, ne)?;
            let mut mark = vec![false; ne];
            for &i in c.indices {
                mark[i] = true;
            }
            if zero.iter().any(|&i| c.coefficients.pec[i] != 0 || mark[i]) {
                return Err(Error::Overlap);
            }
        }
        if let Some(s) = self.copper {
            unique_in_range(s.indices, ne)?;
            if s.alpha.is_empty()
                || s.alpha.len() != s.beta.len()
                || s.indices.len().checked_mul(s.alpha.len()) != Some(s.coupling.len())
            {
                return Err(Error::Shape);
            }
            finite(s.alpha)?;
            finite(s.beta)?;
            finite(s.coupling)?;
            if s.alpha.iter().any(|x| x.abs() > 1.)
                || s.beta.iter().any(|x| *x <= 0.)
                || s.coupling.iter().any(|x| *x < 0.)
            {
                return Err(Error::InvalidCoefficient);
            }
            let mut mark = vec![false; ne];
            for &i in c.indices.iter().chain(zero) {
                mark[i] = true;
            }
            if s.indices
                .iter()
                .any(|&i| c.coefficients.pec[i] != 0 || mark[i])
            {
                return Err(Error::Overlap);
            }
        }
        crate::lumped_runtime::validate(
            self.lumped_elements, &c.layout, c.dt, c.coefficients.ca, c.coefficients.cb,
            c.coefficients.pec, c.coefficients.profiles, c.indices, zero,
            self.copper.map_or(&[], |s| s.indices),
        )?;
        if let Some(s) = self.surface {
            let nm = s.indices.len();
            if s.magnetic.len() != nm || s.scales.len() != nm {
                return Err(Error::Shape);
            }
            finite(s.scales)?;
            if (0..nm).any(|m| s.indices[m] >= if s.magnetic[m] { nh } else { ne }) {
                return Err(Error::InvalidIndex);
            }
        }
        Ok(())
    }

    /// Dynamic bytes owned beyond [`Config::workspace_bytes`]: previous source
    /// and constraint E, copper memory and previous copper E, surface DFT and
    /// its per-step phase table.
    pub fn workspace_bytes(&self, c: &Config<'_>) -> Result<usize, Error> {
        let nf = c.frequencies.len();
        let (old_port, zero) = match self.terminal {
            Terminal::RankOne => (0, 0),
            Terminal::Uniform(m) => (c.indices.len(), m.zero_indices.len()),
            Terminal::Distributed(_) => (c.indices.len(), 0),
        };
        let (copper, old_copper) = self
            .copper
            .map_or((0, 0), |s| (s.coupling.len(), s.indices.len()));
        let nm = self.surface.map_or(0, |s| s.indices.len());
        let surface = nm.checked_mul(nf).ok_or(Error::Overflow)?;
        let phase = if nm > 0 { 2 * nf } else { 0 };
        [
            (old_port, 8usize),
            (zero, 8),
            (copper, 8),
            (old_copper, 8),
            (surface, 16),
            (phase, 16),
            (crate::lumped_runtime::Runtime::required_bytes(self.lumped_elements, nf), 1),
        ]
        .into_iter()
        .try_fold(0usize, |s, (n, b)| {
            s.checked_add(n.checked_mul(b).ok_or(Error::Overflow)?)
                .ok_or(Error::Overflow)
        })
    }
}

#[derive(Clone, Copy)]
pub struct Config<'a> {
    pub layout: Layout,
    pub coefficients: Coefficients<'a>,
    pub dt: f64,
    pub pulse: &'a [f64],
    pub frequencies: &'a [f64],
    pub resistance: f64,
    pub indices: &'a [usize],
    pub g: &'a [f64],
    pub observer: Option<Observer<'a>>,
}

fn finite(v: &[f64]) -> Result<(), Error> {
    if v.iter().any(|x| !x.is_finite()) {
        Err(Error::NonFinite)
    } else {
        Ok(())
    }
}
fn frequencies(v: &[f64]) -> Result<(), Error> {
    finite(v)?;
    if v.is_empty() || v.iter().any(|x| *x <= 0.) || v.windows(2).any(|x| x[0] >= x[1]) {
        Err(Error::InvalidCoefficient)
    } else {
        Ok(())
    }
}
/// Range and uniqueness in O(n log n); large copper rosters are admitted.
fn unique_in_range(ids: &[usize], n: usize) -> Result<(), Error> {
    if ids.iter().any(|&i| i >= n) {
        return Err(Error::InvalidIndex);
    }
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|v| v[0] == v[1]) {
        return Err(Error::DuplicateIndex);
    }
    Ok(())
}
impl Config<'_> {
    /// Admission of the original rank-one contract.
    pub fn validate(&self) -> Result<(), Error> {
        Physics::default().validate(self)
    }
    /// Shared admission; a uniform or distributed port replaces the rank-one
    /// `g` checks. Copper, constraints and monitors are checked by `Physics`.
    fn validate_base(&self, physics: &Physics<'_>) -> Result<(), Error> {
        self.coefficients.validate(&self.layout)?;
        if !self.dt.is_finite()
            || self.dt <= 0.
            || !self.resistance.is_finite()
            || self.resistance <= 0.
        {
            return Err(Error::InvalidCoefficient);
        }
        finite(self.pulse)?;
        frequencies(self.frequencies)?;
        finite(self.g)?;
        let g_len = match physics.terminal {
            Terminal::RankOne => self.indices.len(),
            _ => 0,
        };
        if self.pulse.is_empty() || self.indices.is_empty() || self.g.len() != g_len {
            return Err(Error::Shape);
        }
        match physics.terminal {
            Terminal::RankOne => {}
            Terminal::Uniform(m) => m.validate_shape(self.indices.len())?,
            Terminal::Distributed(p) => p.validate(self.indices.len(), self.layout.count(false))?,
        }
        let ne = self.layout.count(true);
        for (j, &i) in self.indices.iter().enumerate() {
            if i >= ne {
                return Err(Error::InvalidIndex);
            }
            if self.indices[..j].contains(&i) {
                return Err(Error::DuplicateIndex);
            }
            if self.coefficients.pec[i] != 0 {
                return Err(Error::Overlap);
            }
        }
        if let Some(o) = self.observer {
            frequencies(o.frequencies)?;
            finite(o.coefficients)?;
            if o.offsets.len() != o.magnetic.len() + 1
                || o.offsets.first() != Some(&0)
                || o.offsets.last() != Some(&o.indices.len())
                || o.indices.len() != o.coefficients.len()
                || o.offsets.windows(2).any(|x| x[0] >= x[1])
            {
                return Err(Error::Shape);
            }
            for (m, &h) in o.magnetic.iter().enumerate() {
                if o.indices[o.offsets[m]..o.offsets[m + 1]]
                    .iter()
                    .any(|&i| i >= self.layout.count(!h))
                {
                    return Err(Error::InvalidIndex);
                }
            }
        }
        Ok(())
    }
    /// Dynamic buffers only; immutable geometry and coefficients are borrowed.
    pub fn workspace_bytes(&self) -> Result<usize, Error> {
        let ne = self.layout.count(true);
        let nh = self.layout.count(false);
        let no = self.observer.map_or(0, |o| o.magnetic.len());
        let nof = self.observer.map_or(0, |o| o.frequencies.len());
        let terms = [
            (ne, 24usize),
            (nh, 24),
            (self.pulse.len(), 24),
            (self.frequencies.len(), 48),
            (no, 8),
            (no.checked_mul(nof).ok_or(Error::Overflow)?, 16),
            (1, 40),
        ];
        terms.into_iter().try_fold(0usize, |s, (n, b)| {
            s.checked_add(n.checked_mul(b).ok_or(Error::Overflow)?)
                .ok_or(Error::Overflow)
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub e: Vec<f64>,
    pub h: Vec<f64>,
    pub he: Vec<f64>,
    pub hh: Vec<f64>,
    pub port: [f64; 5],
    pub port_dft: Vec<Complex64>,
    pub history: Vec<[f64; 3]>,
    pub observer_dft: Vec<Complex64>,
    pub observer_samples: Vec<u64>,
    pub completed_steps: usize,
    pub lumped: crate::lumped_runtime::Runtime,
}
pub struct Direct<'a> {
    config: Config<'a>,
    pub(super) state: State,
    pub(super) failed: bool,
    physics: Physics<'a>,
    dispersion: Option<DispersionState>,
    old_port: Vec<f64>,
    old_zero: Vec<f64>,
    old_copper: Vec<f64>,
    /// Row-major `surface x pole` copper auxiliary state (FP32 `State::copper`).
    copper: Vec<f64>,
    /// Row-major `monitor x frequency` (FP32 `State::surface_dft`).
    surface_dft: Vec<Complex64>,
    /// Per-step `[E, H]` unscaled phase per frequency, rewritten each step.
    surface_phase: Vec<Complex64>,
}
impl<'a> Direct<'a> {
    pub fn new(config: Config<'a>, maximum_owned_bytes: usize) -> Result<Self, Error> {
        Self::with_physics(config, Physics::default(), maximum_owned_bytes)
    }
    /// FP64 Direct with the native distributed-edge port on `config.indices`.
    /// `config.g` must be empty; PEC/duplicate/range admission is shared.
    pub fn distributed(
        config: Config<'a>,
        port: Distributed<'a>,
        maximum_owned_bytes: usize,
    ) -> Result<Self, Error> {
        Self::with_physics(
            config,
            Physics {
                terminal: Terminal::Distributed(port),
                copper: None,
                surface: None,
                lumped_elements: &[],
            },
            maximum_owned_bytes,
        )
    }
    /// FP64 Direct with any admitted terminal, copper and power monitor.
    pub fn with_physics(
        config: Config<'a>,
        physics: Physics<'a>,
        maximum_owned_bytes: usize,
    ) -> Result<Self, Error> {
        Self::with_physics_and_dispersion(config, physics, None, maximum_owned_bytes)
    }
    /// Optional compact Debye state; ca/cb already include its denominator.
    pub fn with_physics_and_dispersion(
        config: Config<'a>,
        physics: Physics<'a>,
        dispersion: Option<&PreparedDispersion>,
        maximum_owned_bytes: usize,
    ) -> Result<Self, Error> {
        if !physics.lumped_elements.is_empty() && dispersion.is_some_and(|d| !d.indices.is_empty()) {
            return Err(Error::UnsupportedCombination);
        }
        physics.validate(&config)?;
        if let Some(dispersion) = dispersion {
            dispersion.validate(config.layout.count(true))?;
            if physics.copper.is_some() {
                return Err(Error::Overlap);
            }
            for &i in &dispersion.indices {
                if config.coefficients.pec[i] != 0 {
                    return Err(Error::Overlap);
                }
                // CPML stretches curl H before the constitutive update.
                // Its history and compact Debye history remain independent.
            }
        }
        let bytes = config
            .workspace_bytes()?
            .checked_add(physics.workspace_bytes(&config)?)
            .and_then(|bytes| bytes.checked_add(dispersion.map_or(0, |d| d.owned_bytes(8))))
            .ok_or(Error::Overflow)?;
        if bytes > maximum_owned_bytes {
            return Err(Error::Overflow);
        }
        let ne = config.layout.count(true);
        let nh = config.layout.count(false);
        let nf = config.frequencies.len();
        let no = config.observer.map_or(0, |o| o.magnetic.len());
        let nof = config.observer.map_or(0, |o| o.frequencies.len());
        let (old_port, old_zero) = match physics.terminal {
            Terminal::RankOne => (0, 0),
            Terminal::Uniform(m) => (config.indices.len(), m.zero_indices.len()),
            Terminal::Distributed(_) => (config.indices.len(), 0),
        };
        let nm = physics.surface.map_or(0, |s| s.indices.len());
        Ok(Self {
            config,
            state: State {
                e: vec![0.; ne],
                h: vec![0.; nh],
                he: vec![0.; 2 * ne],
                hh: vec![0.; 2 * nh],
                port: [0.; 5],
                port_dft: vec![Complex64::default(); 3 * nf],
                history: vec![[0.; 3]; config.pulse.len()],
                observer_dft: vec![Complex64::default(); no * nof],
                observer_samples: vec![0; no],
                completed_steps: 0,
                lumped: crate::lumped_runtime::Runtime::new(physics.lumped_elements, config.coefficients.cb, nf),
            },
            failed: false,
            physics,
            dispersion: dispersion.map(DispersionState::new),
            old_port: vec![0.; old_port],
            old_zero: vec![0.; old_zero],
            old_copper: vec![0.; physics.copper.map_or(0, |s| s.indices.len())],
            copper: vec![0.; physics.copper.map_or(0, |s| s.coupling.len())],
            surface_dft: vec![Complex64::default(); nm * nf],
            surface_phase: vec![Complex64::default(); if nm > 0 { 2 * nf } else { 0 }],
        })
    }
    pub fn config(&self) -> Config<'a> {
        self.config
    }
    pub fn physics(&self) -> Physics<'a> {
        self.physics
    }
    pub fn state(&self) -> &State {
        &self.state
    }
    /// Passive Debye storage in normalized electric-field energy units.
    pub fn polarization_energy(&self) -> f64 {
        self.dispersion.as_ref().map_or(0., DispersionState::stored_energy)
    }
    /// Copper auxiliary state, row-major `surface x pole`; empty without copper.
    pub fn copper_state(&self) -> &[f64] {
        &self.copper
    }
    /// Closed-surface monitor DFT, row-major `monitor x frequency`, with the
    /// original `(value * phase) * dt` order; empty without a monitor.
    pub fn surface_dft(&self) -> &[Complex64] {
        &self.surface_dft
    }
    pub fn failed(&self) -> bool {
        self.failed
    }
    pub fn reset(&mut self) {
        if let Some(dispersion) = &mut self.dispersion {
            dispersion.reset();
        }
        for v in [
            &mut self.state.e,
            &mut self.state.h,
            &mut self.state.he,
            &mut self.state.hh,
        ] {
            v.fill(0.);
        }
        self.state.port.fill(0.);
        self.state.port_dft.fill(Complex64::default());
        self.state.history.fill([0.; 3]);
        self.state.observer_dft.fill(Complex64::default());
        self.state.observer_samples.fill(0);
        self.state.completed_steps = 0;
        self.state.lumped.reset();
        for v in [
            &mut self.old_port,
            &mut self.old_zero,
            &mut self.old_copper,
            &mut self.copper,
        ] {
            v.fill(0.);
        }
        self.surface_dft.fill(Complex64::default());
        self.surface_phase.fill(Complex64::default());
        self.failed = false;
    }
    /// Test/checkpoint initialization preserves FP64 values exactly. It cannot
    /// overwrite a running trajectory or retain earlier accumulated outputs.
    /// Copper memory stays zero; see [`Direct::initialize_copper`].
    pub fn initialize(
        &mut self,
        e: &[f64],
        h: &[f64],
        he: &[f64],
        hh: &[f64],
    ) -> Result<(), Error> {
        if self.state.completed_steps != 0 || self.failed {
            return Err(Error::InvalidClock);
        }
        for (input, expected) in [
            (e, self.state.e.len()),
            (h, self.state.h.len()),
            (he, self.state.he.len()),
            (hh, self.state.hh.len()),
        ] {
            if input.len() != expected {
                return Err(Error::Shape);
            }
            finite(input)?;
        }
        if e.iter()
            .zip(self.config.coefficients.pec)
            .any(|(&x, &p)| p != 0 && x != 0.)
        {
            return Err(Error::Overlap);
        }
        self.state.e.copy_from_slice(e);
        self.state.h.copy_from_slice(h);
        self.state.he.copy_from_slice(he);
        self.state.hh.copy_from_slice(hh);
        self.state.lumped.initialize(self.physics.lumped_elements, e);
        if !matches!(self.physics.terminal, Terminal::RankOne) {
            // The distributed probe overwrites the whole port state each step;
            // the uniform mode starts from the original zero terminal state.
            return Ok(());
        }
        // Original state[0] is the terminal voltage of the admitted old E.
        self.state.port[0] = self
            .config
            .indices
            .iter()
            .zip(self.config.g)
            .map(|(&i, &g)| g * e[i])
            .sum();
        Ok(())
    }
    /// Explicit initial copper auxiliary state (row-major `surface x pole`).
    pub fn initialize_copper(&mut self, copper: &[f64]) -> Result<(), Error> {
        if self.state.completed_steps != 0 || self.failed {
            return Err(Error::InvalidClock);
        }
        if copper.len() != self.copper.len() {
            return Err(Error::Shape);
        }
        finite(copper)?;
        self.copper.copy_from_slice(copper);
        Ok(())
    }
    pub fn advance(
        &mut self,
        count: usize,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<usize, Error> {
        if self.failed
            || count
                > self
                    .config
                    .pulse
                    .len()
                    .saturating_sub(self.state.completed_steps)
        {
            return Err(Error::InvalidClock);
        }
        let before = self.state.completed_steps;
        for _ in 0..count {
            if cancel() {
                break;
            }
            self.step();
        }
        if let Err(e) = self.validate_state() {
            self.failed = true;
            return Err(e);
        }
        Ok(self.state.completed_steps - before)
    }
    pub(super) fn validate_state(&self) -> Result<(), Error> {
        if !self.state.lumped.is_finite()
            || self.dispersion.as_ref().is_some_and(|d| !d.is_finite())
        {
            return Err(Error::NonFinite);
        }
        for v in [
            &self.state.e[..],
            &self.state.h,
            &self.state.he,
            &self.state.hh,
            &self.state.port,
            &self.copper,
        ] {
            finite(v)?;
        }
        if self
            .state
            .port_dft
            .iter()
            .chain(&self.state.observer_dft)
            .chain(&self.surface_dft)
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(())
    }
    /// Native order: previous source/constraint E, H update, previous copper
    /// E, E update, copper correction, terminal, copper recurrence, port DFT,
    /// power monitor, field observers and the completed-step clock.
    fn step(&mut self) {
        let c = self.config;
        let p = self.physics;
        self.state.lumped.begin(p.lumped_elements, &self.state.e);
        match p.terminal {
            Terminal::RankOne => {}
            Terminal::Uniform(m) => {
                distributed::capture_old_e(c.indices, &self.state.e, &mut self.old_port);
                distributed::capture_old_e(m.zero_indices, &self.state.e, &mut self.old_zero);
            }
            Terminal::Distributed(_) => {
                distributed::capture_old_e(c.indices, &self.state.e, &mut self.old_port);
            }
        }
        update_h(&c, &mut self.state);
        if let Some(cu) = p.copper {
            distributed::capture_old_e(cu.indices, &self.state.e, &mut self.old_copper);
        }
        if let Some(dispersion) = &mut self.dispersion {
            dispersion.capture(&self.state.e);
        }
        update_e(&c, &mut self.state);
        if let Some(dispersion) = &self.dispersion {
            dispersion.correct(&mut self.state.e);
        }
        let s = &mut self.state;
        s.lumped.finish(p.lumped_elements, &mut s.e, c.frequencies, s.completed_steps, c.dt);
        if let Some(cu) = p.copper {
            copper_correct(cu, c.coefficients.cb, &self.copper, &mut s.e);
        }
        let step = s.completed_steps;
        let source = c.pulse[step];
        match p.terminal {
            Terminal::RankOne => rank_one(&c, s, source),
            Terminal::Uniform(m) => uniform(&c, m, &self.old_port, &self.old_zero, s, source),
            Terminal::Distributed(d) => {
                for j in 0..c.indices.len() {
                    distributed::port_edge_one(
                        j,
                        c.indices,
                        d.rate,
                        d.drive,
                        &self.old_port,
                        c.coefficients.cb,
                        &mut s.e,
                        source,
                    );
                }
                distributed::port_edge_observe(
                    c.indices,
                    d.voltage,
                    &s.e,
                    d.loop_indices,
                    d.loop_weights,
                    &s.h,
                    source,
                    &mut s.port,
                );
            }
        }
        if let Some(cu) = p.copper {
            copper_update(cu, &self.old_copper, &s.e, &mut self.copper);
        }
        if let Some(dispersion) = &mut self.dispersion {
            dispersion.advance(&s.e);
        }
        if let Terminal::Distributed(_) = p.terminal {
            s.history[step] = [s.port[1], s.port[2], s.port[3]];
            distributed::accumulate_dft(&mut s.port_dft, &s.port, c.frequencies, step, c.dt);
        } else {
            port_dft(&c, s, 0.5);
        }
        if let Some(m) = p.surface {
            surface(
                &c,
                m,
                s,
                &mut self.surface_phase,
                &mut self.surface_dft,
                step,
            );
        }
        observe_and_advance(&c, s);
    }
}

/// `antenna_port_one` with REAL=double.
fn rank_one(c: &Config<'_>, s: &mut State, source: f64) {
    let (mut freev, mut beta) = (0., 0.);
    for (j, &i) in c.indices.iter().enumerate() {
        freev += c.g[j] * s.e[i];
        beta += c.coefficients.cb[i] * c.g[j] * c.g[j];
    }
    let current = (source - 0.5 * (s.port[0] + freev)) / (c.resistance + 0.5 * beta);
    let mut newv = 0.;
    for (j, &i) in c.indices.iter().enumerate() {
        s.e[i] += c.coefficients.cb[i] * c.g[j] * current;
        newv += c.g[j] * s.e[i];
    }
    s.port[1] = 0.5 * (newv + s.port[0]);
    s.port[2] = current;
    s.port[0] = newv;
    s.port[3] = source;
    s.port[4] += 1.;
}

/// One uniform-mode reduction term, `u*(old+e)/cb` (native order).
#[inline(always)]
pub fn uniform_term(u: f64, old_e: f64, free_e: f64, cb: f64) -> f64 {
    u * (old_e + free_e) / cb
}

/// `antenna_port_mode_one` (sequential) or the CUDA 256-lane tree, then the
/// midpoint mode write and the dedicated zero constraints, REAL=double.
fn uniform(
    c: &Config<'_>,
    m: Uniform<'_>,
    old: &[f64],
    old_zero: &[f64],
    s: &mut State,
    source: f64,
) {
    let cb = c.coefficients.cb;
    let n = c.indices.len();
    let sum = match m.reduction {
        ModalReduction::Sequential => {
            let mut sum = 0.;
            for (j, &i) in c.indices.iter().enumerate() {
                sum += uniform_term(m.u[j], old[j], s.e[i], cb[i]);
            }
            sum
        }
        ModalReduction::Cuda256 => {
            let mut partial = [0.; 256];
            for (lane, item) in partial.iter_mut().enumerate() {
                let mut j = lane;
                while j < n {
                    let i = c.indices[j];
                    *item += uniform_term(m.u[j], old[j], s.e[i], cb[i]);
                    j += 256;
                }
            }
            port::reduce_256(&mut partial)
        }
    };
    let voltage = port::uniform_voltage(source, c.resistance, sum, m.metric);
    for (j, &i) in c.indices.iter().enumerate() {
        s.e[i] = 2. * m.u[j] * voltage - old[j];
    }
    for (j, &i) in m.zero_indices.iter().enumerate() {
        s.e[i] = -old_zero[j];
    }
    port::uniform_state(&mut s.port, voltage, c.resistance, source);
}

/// `antenna_skin_correct`: subtract the old copper memory from the advanced E.
pub(super) fn copper_correct(cu: Copper<'_>, cb: &[f64], state: &[f64], e: &mut [f64]) {
    let nk = cu.alpha.len();
    for (m, &i) in cu.indices.iter().enumerate() {
        let mut memory = 0.;
        for q in 0..nk {
            let t = m * nk + q;
            memory += 0.5 * cu.coupling[t] * (1. + cu.alpha[q]) * state[t];
        }
        e[i] -= cb[i] * memory;
    }
}

/// `antenna_skin_update`: the trapezoidal pole recurrence after the source.
pub(super) fn copper_update(cu: Copper<'_>, old: &[f64], e: &[f64], state: &mut [f64]) {
    let nk = cu.alpha.len();
    for (m, &i) in cu.indices.iter().enumerate() {
        let sum = old[m] + e[i];
        for q in 0..nk {
            let t = m * nk + q;
            state[t] = cu.alpha[q] * state[t] + cu.beta[q] * cu.coupling[t] * sum;
        }
    }
}

/// Closed-surface monitor with the native CPU phase table: E at (n+1)dt,
/// H at (n+1/2)dt, accumulated as `(value * phase) * dt`.
fn surface(
    c: &Config<'_>,
    m: SurfaceMonitor<'_>,
    s: &State,
    phase: &mut [Complex64],
    dft: &mut [Complex64],
    step: usize,
) {
    let nf = c.frequencies.len();
    for (f, &frequency) in c.frequencies.iter().enumerate() {
        phase[2 * f] = observe::phase(frequency, step, c.dt, false);
        phase[2 * f + 1] = observe::phase(frequency, step, c.dt, true);
    }
    for k in 0..m.indices.len() {
        let magnetic = m.magnetic[k];
        let field = if magnetic { &s.h } else { &s.e };
        let value = m.scales[k] * field[m.indices[k]];
        for f in 0..nf {
            observe::accumulate_surface(
                &mut dft[k * nf + f],
                value,
                phase[2 * f + usize::from(magnetic)],
                c.dt,
            );
        }
    }
}

pub(super) fn update_h(c: &Config<'_>, s: &mut State) {
    let nh = s.h.len();
    for t in 0..nh {
        let next = update_h_cell(
            t,
            &c.layout,
            c.dt,
            &c.coefficients,
            &s.e,
            s.h[t],
            [s.hh[t], s.hh[nh + t]],
        );
        s.h[t] = next.value;
        s.hh[t] = next.history[0];
        s.hh[nh + t] = next.history[1];
    }
}
pub(super) fn update_e(c: &Config<'_>, s: &mut State) {
    let ne = s.e.len();
    for t in 0..ne {
        let next = update_e_cell(
            t,
            &c.layout,
            &c.coefficients,
            &s.h,
            s.e[t],
            [s.he[t], s.he[ne + t]],
        );
        s.e[t] = next.value;
        s.he[t] = next.history[0];
        s.he[ne + t] = next.history[1];
    }
}
/// Port history and the three-entry port DFT on the given source clock.
fn port_dft(c: &Config<'_>, s: &mut State, port_offset: f64) {
    let step = s.completed_steps;
    s.history[step] = [s.port[1], s.port[2], s.port[3]];
    for (f, &frequency) in c.frequencies.iter().enumerate() {
        let angle = -core::f64::consts::TAU * frequency * ((step as f64 + port_offset) * c.dt);
        let phase = Complex64 {
            re: angle.cos() * c.dt,
            im: angle.sin() * c.dt,
        };
        for a in 0..3 {
            observe::accumulate(&mut s.port_dft[3 * f + a], s.port[a + 1], phase);
        }
    }
}
pub(super) fn accumulate(c: &Config<'_>, s: &mut State, port_offset: f64) {
    port_dft(c, s, port_offset);
    observe_and_advance(c, s);
}
/// Field observers and the completed-step clock, shared by every port.
fn observe_and_advance(c: &Config<'_>, s: &mut State) {
    let step = s.completed_steps;
    if let Some(o) = c.observer {
        for (m, &h) in o.magnetic.iter().enumerate() {
            let field = if h { &s.h } else { &s.e };
            let mut value = 0.;
            for q in o.offsets[m]..o.offsets[m + 1] {
                value += o.coefficients[q] * field[o.indices[q]];
            }
            for (f, &frequency) in o.frequencies.iter().enumerate() {
                // Original CPU observer multiplies w by time after w=-tau*f.
                let angle = (-core::f64::consts::TAU * frequency)
                    * ((step as f64 + if h { 0.5 } else { 1. }) * c.dt);
                observe::accumulate(
                    &mut s.observer_dft[m * o.frequencies.len() + f],
                    value,
                    Complex64 {
                        re: angle.cos() * c.dt,
                        im: angle.sin() * c.dt,
                    },
                );
            }
            s.observer_samples[m] += 1;
        }
    }
    s.completed_steps += 1;
}
