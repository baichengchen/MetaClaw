//! Two-terminal Direct executor: the Python `harp_planar_advance` loop.
//!
//! Per step: every magnetic cell, every electric cell (dense CPML histories),
//! then the driven rank-one midpoint Thevenin terminal at `pulse[n]`, then the
//! passive terminal with the same primitive at zero source. `direct::Direct`
//! owns exactly one port and exposes no mutable state between steps, so it
//! cannot host the second (passive) terminal; this executor reuses its cell
//! kernels and terminal law unchanged instead. Multithreaded cell sweeps write
//! disjoint outputs from read-only inputs, so results are bit-identical for
//! every thread count.
use crate::{Error, Layout, YeeCoefficients, float64, port};

/// Field precision: FP32 uses the accepted Direct kernels, FP64 the original
/// REAL=double kernels. Terminal reductions and state are FP64 in both.
pub trait Real: Copy + Default + PartialEq + Send + Sync + core::fmt::Debug + 'static {
    const NAME: &'static str;
    const BYTES: usize;
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn is_finite(self) -> bool;
    #[allow(clippy::too_many_arguments)]
    fn h_cell(
        t: usize,
        l: &Layout,
        dt: f64,
        c: &FieldCoefficients<'_, Self>,
        e: &[Self],
        old: Self,
        history: [Self; 2],
    ) -> (Self, [Self; 2]);
    fn e_cell(
        t: usize,
        l: &Layout,
        c: &FieldCoefficients<'_, Self>,
        h: &[Self],
        old: Self,
        history: [Self; 2],
    ) -> (Self, [Self; 2]);
    /// `antenna_port_one` with REAL=Self.
    fn terminal(
        indices: &[usize],
        g: &[Self],
        cb: &[Self],
        e: &mut [Self],
        resistance: f64,
        source: f64,
        state: &mut [f64; 5],
    );
    #[inline(always)]
    fn uniform_e(u: f64, voltage: f64, old: Self) -> Self {
        Self::from_f64(port::uniform_e_f64(u, voltage, old.to_f64()))
    }
    fn validate(c: &FieldCoefficients<'_, Self>, l: &Layout) -> Result<(), Error>;
}

/// Borrowed native-precision coefficients, as `YeeCoefficients`.
#[derive(Clone, Copy)]
pub struct FieldCoefficients<'a, R> {
    pub widths: &'a [R],
    pub sh: &'a [R],
    pub ie: &'a [R],
    pub ca: &'a [R],
    pub cb: &'a [R],
    pub profiles: &'a [R],
    pub pec: &'a [u8],
}

impl<'a> FieldCoefficients<'a, f32> {
    #[inline(always)]
    fn yee(&self) -> YeeCoefficients<'a> {
        YeeCoefficients {
            widths: self.widths,
            sh: self.sh,
            ie: self.ie,
            ca: self.ca,
            cb: self.cb,
            profiles: self.profiles,
            pec: self.pec,
        }
    }
}

impl<'a> FieldCoefficients<'a, f64> {
    #[inline(always)]
    fn yee(&self) -> float64::Coefficients<'a> {
        float64::Coefficients {
            widths: self.widths,
            sh: self.sh,
            ie: self.ie,
            ca: self.ca,
            cb: self.cb,
            profiles: self.profiles,
            pec: self.pec,
        }
    }
}

impl Real for f32 {
    const NAME: &'static str = "float32";
    const BYTES: usize = 4;
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    #[inline(always)]
    fn h_cell(
        t: usize,
        l: &Layout,
        dt: f64,
        c: &FieldCoefficients<'_, f32>,
        e: &[f32],
        old: f32,
        history: [f32; 2],
    ) -> (f32, [f32; 2]) {
        // The native call passes REAL(dt).
        let u = crate::update_h_cell(t, l, dt as f32, &c.yee(), e, old, history);
        (u.value, u.history)
    }
    #[inline(always)]
    fn e_cell(
        t: usize,
        l: &Layout,
        c: &FieldCoefficients<'_, f32>,
        h: &[f32],
        old: f32,
        history: [f32; 2],
    ) -> (f32, [f32; 2]) {
        let u = crate::update_e_cell(t, l, &c.yee(), h, old, history);
        (u.value, u.history)
    }
    fn terminal(
        indices: &[usize],
        g: &[f32],
        cb: &[f32],
        e: &mut [f32],
        resistance: f64,
        source: f64,
        state: &mut [f64; 5],
    ) {
        port::rank_one(indices, g, cb, e, resistance, source, state);
    }
    fn validate(c: &FieldCoefficients<'_, f32>, l: &Layout) -> Result<(), Error> {
        c.yee().validate(l)
    }
    #[inline(always)]
    fn uniform_e(u: f64, voltage: f64, old: f32) -> f32 {
        port::uniform_e(u, voltage, f64::from(old))
    }
}

impl Real for f64 {
    const NAME: &'static str = "float64";
    const BYTES: usize = 8;
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline(always)]
    fn h_cell(
        t: usize,
        l: &Layout,
        dt: f64,
        c: &FieldCoefficients<'_, f64>,
        e: &[f64],
        old: f64,
        history: [f64; 2],
    ) -> (f64, [f64; 2]) {
        let u = float64::update_h_cell(t, l, dt, &c.yee(), e, old, history);
        (u.value, u.history)
    }
    #[inline(always)]
    fn e_cell(
        t: usize,
        l: &Layout,
        c: &FieldCoefficients<'_, f64>,
        h: &[f64],
        old: f64,
        history: [f64; 2],
    ) -> (f64, [f64; 2]) {
        let u = float64::update_e_cell(t, l, &c.yee(), h, old, history);
        (u.value, u.history)
    }
    /// `antenna_port_one` with REAL=double; same operation order as
    /// `port::rank_one` without the FP32 field-write rounding.
    fn terminal(
        indices: &[usize],
        g: &[f64],
        cb: &[f64],
        e: &mut [f64],
        resistance: f64,
        source: f64,
        state: &mut [f64; 5],
    ) {
        let (mut freev, mut beta) = (0., 0.);
        for j in 0..indices.len() {
            freev += g[j] * e[indices[j]];
            beta += cb[indices[j]] * g[j] * g[j];
        }
        let current = (source - 0.5 * (state[0] + freev)) / (resistance + 0.5 * beta);
        let mut newv = 0.;
        for j in 0..indices.len() {
            let i = indices[j];
            e[i] += cb[i] * g[j] * current;
            newv += g[j] * e[i];
        }
        state[1] = 0.5 * (newv + state[0]);
        state[2] = current;
        state[0] = newv;
        state[3] = source;
        state[4] += 1.;
    }
    fn validate(c: &FieldCoefficients<'_, f64>, l: &Layout) -> Result<(), Error> {
        c.yee().validate(l)
    }
}

/// One aperture: electric DOFs and native-precision weights.
#[derive(Clone, Copy)]
pub struct Terminal<'a, R> {
    pub indices: &'a [usize],
    pub g: &'a [R],
}

/// Energy-coordinate basis and Crank–Nicolson reaction metric of one sheet.
#[derive(Clone, Copy, Debug)]
pub struct UniformTerminal<'a> {
    pub u: &'a [f64],
    pub metric: f64,
}

struct UniformState<'a, R> {
    mode: UniformTerminal<'a>,
    old: Vec<R>,
}

fn prepare_uniform<'a, R: Real>(
    terminals: &[Terminal<'_, R>],
    modes: &[UniformTerminal<'a>],
    cb: &[R],
) -> Result<Vec<UniformState<'a, R>>, Error> {
    if modes.is_empty() {
        return Ok(Vec::new());
    }
    if modes.len() != terminals.len() {
        return Err(Error::Shape);
    }
    terminals.iter().zip(modes).map(|(terminal, &mode)| {
        if mode.u.len() != terminal.indices.len() {
            return Err(Error::Shape);
        }
        if !mode.metric.is_finite() || mode.metric <= 0.
            || mode.u.iter().any(|v| !v.is_finite())
            || terminal.indices.iter().any(|&i| cb[i].to_f64() <= 0.)
        {
            return Err(Error::InvalidCoefficient);
        }
        Ok(UniformState { mode, old: vec![R::default(); mode.u.len()] })
    }).collect()
}

fn snapshot_uniform<R: Copy>(
    uniform: &mut UniformState<'_, R>,
    indices: &[usize],
    e: &[R],
) {
    for (old, &i) in uniform.old.iter_mut().zip(indices) {
        *old = e[i];
    }
}

fn step_terminal<R: Real>(
    terminal: Terminal<'_, R>,
    uniform: Option<&UniformState<'_, R>>,
    cb: &[R],
    e: &mut [R],
    resistance: f64,
    source: f64,
    state: &mut [f64; 5],
) {
    let Some(UniformState { mode, old }) = uniform else {
        R::terminal(terminal.indices, terminal.g, cb, e, resistance, source, state);
        return;
    };
    let mut sum = 0.;
    for (j, &i) in terminal.indices.iter().enumerate() {
        sum += port::uniform_term_f64(mode.u[j], old[j].to_f64(), e[i].to_f64(), cb[i].to_f64());
    }
    let voltage = port::uniform_voltage(source, resistance, sum, mode.metric);
    for (j, &i) in terminal.indices.iter().enumerate() {
        e[i] = R::uniform_e(mode.u[j], voltage, old[j]);
    }
    port::uniform_state(state, voltage, resistance, source);
}

#[derive(Clone, Copy)]
pub struct TwoTerminalConfig<'a, R> {
    pub layout: Layout,
    pub coefficients: FieldCoefficients<'a, R>,
    pub dt: f64,
    /// Driven Thevenin source per step; its length is the trajectory horizon.
    pub pulse: &'a [f64],
    pub resistance: f64,
    pub driven: Terminal<'a, R>,
    pub passive: Terminal<'a, R>,
    /// Worker threads for the cell sweeps (1 = inline, no spawning).
    pub threads: usize,
}

/// Owned dynamic state of one fresh excitation trajectory.
pub struct TwoTerminal<'a, R: Real> {
    config: TwoTerminalConfig<'a, R>,
    e: Vec<R>,
    h: Vec<R>,
    he: Vec<R>,
    hh: Vec<R>,
    driven_state: [f64; 5],
    passive_state: [f64; 5],
    uniform: Vec<UniformState<'a, R>>,
    /// Per step: [driven (V, I, source), passive (V, I, 0)].
    history: Vec<[[f64; 3]; 2]>,
    completed_steps: usize,
}

/// Cells per worker below which spawning costs more than it saves.
const MIN_CELLS_PER_THREAD: usize = 8 * 1024;

fn valid_support<R: Real>(t: &Terminal<'_, R>, pec: &[u8], ne: usize) -> Result<(), Error> {
    if t.indices.is_empty() || t.indices.len() != t.g.len() {
        return Err(Error::Shape);
    }
    if t.g.iter().any(|g| !g.is_finite()) {
        return Err(Error::NonFinite);
    }
    let mut sorted = t.indices.to_vec();
    sorted.sort_unstable();
    if sorted.iter().any(|&i| i >= ne) {
        return Err(Error::InvalidIndex);
    }
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err(Error::DuplicateIndex);
    }
    if sorted.iter().any(|&i| pec[i] != 0) {
        return Err(Error::Overlap);
    }
    Ok(())
}

/// Worker count actually used for `cells` electric or magnetic cells.
pub(crate) fn workers(cells: usize, threads: usize) -> usize {
    threads.min(cells / MIN_CELLS_PER_THREAD).max(1)
}

fn h_sweep<R: Real>(
    l: &Layout,
    dt: f64,
    c: &FieldCoefficients<'_, R>,
    e: &[R],
    h: &mut [R],
    hh: &mut [R],
    threads: usize,
) {
    let nh = h.len();
    let (first, second) = hh.split_at_mut(nh);
    let run = |start: usize, h: &mut [R], a: &mut [R], b: &mut [R]| {
        for j in 0..h.len() {
            let (value, history) = R::h_cell(start + j, l, dt, c, e, h[j], [a[j], b[j]]);
            h[j] = value;
            a[j] = history[0];
            b[j] = history[1];
        }
    };
    let n = workers(nh, threads);
    if n == 1 {
        run(0, h, first, second);
        return;
    }
    let chunk = nh.div_ceil(n);
    std::thread::scope(|s| {
        for (k, ((h, a), b)) in h
            .chunks_mut(chunk)
            .zip(first.chunks_mut(chunk))
            .zip(second.chunks_mut(chunk))
            .enumerate()
        {
            let run = &run;
            s.spawn(move || run(k * chunk, h, a, b));
        }
    });
}

fn e_sweep<R: Real>(
    l: &Layout,
    c: &FieldCoefficients<'_, R>,
    h: &[R],
    e: &mut [R],
    he: &mut [R],
    threads: usize,
) {
    let ne = e.len();
    let (first, second) = he.split_at_mut(ne);
    let run = |start: usize, e: &mut [R], a: &mut [R], b: &mut [R]| {
        for j in 0..e.len() {
            let (value, history) = R::e_cell(start + j, l, c, h, e[j], [a[j], b[j]]);
            e[j] = value;
            a[j] = history[0];
            b[j] = history[1];
        }
    };
    let n = workers(ne, threads);
    if n == 1 {
        run(0, e, first, second);
        return;
    }
    let chunk = ne.div_ceil(n);
    std::thread::scope(|s| {
        for (k, ((e, a), b)) in e
            .chunks_mut(chunk)
            .zip(first.chunks_mut(chunk))
            .zip(second.chunks_mut(chunk))
            .enumerate()
        {
            let run = &run;
            s.spawn(move || run(k * chunk, e, a, b));
        }
    });
}

impl<'a, R: Real> TwoTerminal<'a, R> {
    /// Validate shapes, supports and clocks, then allocate zero state.
    pub fn new(config: TwoTerminalConfig<'a, R>) -> Result<Self, Error> {
        Self::new_with_modes(config, &[])
    }

    pub fn new_with_modes(
        config: TwoTerminalConfig<'a, R>,
        modes: &[UniformTerminal<'a>],
    ) -> Result<Self, Error> {
        let l = &config.layout;
        R::validate(&config.coefficients, l)?;
        if !config.dt.is_finite()
            || config.dt <= 0.
            || !R::from_f64(config.dt).is_finite()
            || R::from_f64(config.dt).to_f64() <= 0.
            || !config.resistance.is_finite()
            || config.resistance <= 0.
            || config.threads == 0
        {
            return Err(Error::InvalidCoefficient);
        }
        if config.pulse.is_empty() {
            return Err(Error::Shape);
        }
        if config.pulse.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let ne = l.count(true);
        let nh = l.count(false);
        valid_support(&config.driven, config.coefficients.pec, ne)?;
        valid_support(&config.passive, config.coefficients.pec, ne)?;
        if config
            .driven
            .indices
            .iter()
            .any(|i| config.passive.indices.contains(i))
        {
            return Err(Error::Overlap);
        }
        Ok(Self {
            e: vec![R::default(); ne],
            h: vec![R::default(); nh],
            he: vec![R::default(); 2 * ne],
            hh: vec![R::default(); 2 * nh],
            driven_state: [0.; 5],
            passive_state: [0.; 5],
            uniform: prepare_uniform(&[config.driven, config.passive], modes, config.coefficients.cb)?,
            history: Vec::with_capacity(config.pulse.len()),
            completed_steps: 0,
            config,
        })
    }

    /// Advance a bounded chunk inside the declared fresh trajectory.
    pub fn advance(&mut self, count: usize) -> Result<(), Error> {
        if count == 0
            || self
                .completed_steps
                .checked_add(count)
                .is_none_or(|n| n > self.config.pulse.len())
        {
            return Err(Error::InvalidClock);
        }
        for _ in 0..count {
            self.step();
        }
        Ok(())
    }

    fn step(&mut self) {
        let c = &self.config.coefficients;
        let l = &self.config.layout;
        let threads = self.config.threads;
        h_sweep(
            l,
            self.config.dt,
            c,
            &self.e,
            &mut self.h,
            &mut self.hh,
            threads,
        );
        let (d, p) = (self.config.driven, self.config.passive);
        for (mode, terminal) in self.uniform.iter_mut().zip([d, p]) {
            snapshot_uniform(mode, terminal.indices, &self.e);
        }
        e_sweep(l, c, &self.h, &mut self.e, &mut self.he, threads);
        let resistance = self.config.resistance;
        let source = self.config.pulse[self.completed_steps];
        step_terminal(
            d,
            self.uniform.first(),
            c.cb,
            &mut self.e,
            resistance,
            source,
            &mut self.driven_state,
        );
        step_terminal(
            p,
            self.uniform.get(1),
            c.cb,
            &mut self.e,
            resistance,
            0.,
            &mut self.passive_state,
        );
        let s = (&self.driven_state, &self.passive_state);
        self.history
            .push([[s.0[1], s.0[2], s.0[3]], [s.1[1], s.1[2], s.1[3]]]);
        self.completed_steps += 1;
    }

    pub fn completed_steps(&self) -> usize {
        self.completed_steps
    }
    pub fn horizon(&self) -> usize {
        self.config.pulse.len()
    }
    /// `[V_kept, V_mid, I, source, count]` of the driven terminal.
    pub fn driven_state(&self) -> &[f64; 5] {
        &self.driven_state
    }
    pub fn passive_state(&self) -> &[f64; 5] {
        &self.passive_state
    }
    pub fn history(&self) -> &[[[f64; 3]; 2]] {
        &self.history
    }
    pub fn into_history(self) -> Vec<[[f64; 3]; 2]> {
        self.history
    }
    pub fn electric(&self) -> &[R] {
        &self.e
    }
    pub fn magnetic(&self) -> &[R] {
        &self.h
    }
    /// Energy-normalized fields: `sum(x^2)/2` in J, accumulated in FP64.
    pub fn field_energy(&self) -> (f64, f64) {
        let energy = |v: &[R]| v.iter().map(|x| x.to_f64() * x.to_f64()).sum::<f64>() / 2.;
        (energy(&self.e), energy(&self.h))
    }
}

/// N (N >= 1) independent disjoint lumped terminals on one Yee field trajectory.
#[derive(Clone, Copy)]
pub struct MultiTerminalConfig<'a, R> {
    pub layout: Layout,
    pub coefficients: FieldCoefficients<'a, R>,
    pub dt: f64,
    pub pulse: &'a [f64],
    pub terminals: &'a [Terminal<'a, R>],
    pub resistances: &'a [f64],
    pub driven: usize,
    pub threads: usize,
}

pub struct MultiTerminal<'a, R: Real> {
    config: MultiTerminalConfig<'a, R>,
    e: Vec<R>,
    h: Vec<R>,
    he: Vec<R>,
    hh: Vec<R>,
    states: Vec<[f64; 5]>,
    uniform: Vec<UniformState<'a, R>>,
    history: Vec<Vec<[f64; 3]>>,
    /// Optional sparse physical integrals, one FP64 row per completed step.
    line_probes: Vec<Vec<(bool, usize, f64)>>,
    line_history: Vec<Vec<f64>>,
    completed_steps: usize,
}
impl<'a, R: Real> MultiTerminal<'a, R> {
    pub fn new(config: MultiTerminalConfig<'a, R>) -> Result<Self, Error> {
        Self::new_with_modes(config, &[])
    }

    pub fn new_with_modes(
        config: MultiTerminalConfig<'a, R>,
        modes: &[UniformTerminal<'a>],
    ) -> Result<Self, Error> {
        R::validate(&config.coefficients, &config.layout)?;
        let n = config.terminals.len();
        if n == 0
            || config.resistances.len() != n
            || config.driven >= n
            || config.threads == 0
            || !config.dt.is_finite()
            || config.dt <= 0.
            || !R::from_f64(config.dt).is_finite()
            || R::from_f64(config.dt).to_f64() <= 0.
            || config
                .resistances
                .iter()
                .any(|r| !r.is_finite() || *r <= 0.)
        {
            return Err(Error::InvalidCoefficient);
        }
        if config.pulse.is_empty() {
            return Err(Error::Shape);
        }
        if config.pulse.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let ne = config.layout.count(true);
        let nh = config.layout.count(false);
        for (i, t) in config.terminals.iter().enumerate() {
            valid_support(t, config.coefficients.pec, ne)?;
            if config.terminals[..i]
                .iter()
                .any(|other| t.indices.iter().any(|index| other.indices.contains(index)))
            {
                return Err(Error::Overlap);
            }
        }
        Ok(Self {
            e: vec![R::default(); ne],
            h: vec![R::default(); nh],
            he: vec![R::default(); 2 * ne],
            hh: vec![R::default(); 2 * nh],
            states: vec![[0.; 5]; n],
            uniform: prepare_uniform(config.terminals, modes, config.coefficients.cb)?,
            history: Vec::with_capacity(config.pulse.len()),
            line_probes: Vec::new(),
            line_history: Vec::new(),
            completed_steps: 0,
            config,
        })
    }
    /// Opt-in CPU line observer (HARP-044): before the first step, register
    /// sparse `(electric, field index, weight)` rows. After every completed
    /// step `n` one row of `sum(weight * field)` is recorded: E channels hold
    /// E at `(n+1)dt` after the terminal updates, H channels hold H at
    /// `(n+1/2)dt`. This is the convention of the CUDA observer, so the
    /// caller applies the same exact half-step Fourier correction to H.
    /// Sources, terminations and the field updates are unchanged. Every
    /// malformed roster refuses; nothing is clamped or skipped.
    pub fn prepare_line_probes(
        &mut self,
        channels: &[Vec<(bool, usize, f64)>],
    ) -> Result<(), Error> {
        if self.completed_steps != 0 || !self.line_probes.is_empty() {
            return Err(Error::InvalidClock);
        }
        if channels.is_empty() || channels.iter().any(Vec::is_empty) {
            return Err(Error::Shape);
        }
        for row in channels {
            let electric = row[0].0;
            let count = if electric { self.e.len() } else { self.h.len() };
            if row.iter().any(|&(kind, _, _)| kind != electric) {
                return Err(Error::UnsupportedCombination);
            }
            if row.iter().any(|&(_, index, _)| index >= count) {
                return Err(Error::InvalidIndex);
            }
            if row.iter().any(|&(_, _, weight)| !weight.is_finite()) {
                return Err(Error::NonFinite);
            }
        }
        self.line_probes = channels.to_vec();
        self.line_history = Vec::with_capacity(self.config.pulse.len());
        Ok(())
    }
    /// Rows recorded so far; `None` when no observer was prepared.
    pub fn line_probe_history(&self) -> Option<&[Vec<f64>]> {
        (!self.line_probes.is_empty()).then_some(self.line_history.as_slice())
    }
    /// Move the recorded rows out, leaving the observer registered but empty.
    pub fn take_line_probe_history(&mut self) -> Option<Vec<Vec<f64>>> {
        (!self.line_probes.is_empty()).then(|| core::mem::take(&mut self.line_history))
    }
    pub fn advance(&mut self, count: usize) -> Result<(), Error> {
        if count == 0
            || self
                .completed_steps
                .checked_add(count)
                .is_none_or(|n| n > self.config.pulse.len())
        {
            return Err(Error::InvalidClock);
        }
        for _ in 0..count {
            let c = &self.config.coefficients;
            h_sweep(
                &self.config.layout,
                self.config.dt,
                c,
                &self.e,
                &mut self.h,
                &mut self.hh,
                self.config.threads,
            );
            for (mode, terminal) in self.uniform.iter_mut().zip(self.config.terminals) {
                snapshot_uniform(mode, terminal.indices, &self.e);
            }
            e_sweep(
                &self.config.layout,
                c,
                &self.h,
                &mut self.e,
                &mut self.he,
                self.config.threads,
            );
            // Driven first, then other ports in order: identical to the original
            // two-terminal update. Supports are disjoint, so updates commute.
            for p in std::iter::once(self.config.driven)
                .chain((0..self.states.len()).filter(|&p| p != self.config.driven))
            {
                let t = self.config.terminals[p];
                let source = if p == self.config.driven {
                    self.config.pulse[self.completed_steps]
                } else {
                    0.
                };
                step_terminal(
                    t,
                    self.uniform.get(p),
                    c.cb,
                    &mut self.e,
                    self.config.resistances[p],
                    source,
                    &mut self.states[p],
                );
            }
            self.history
                .push(self.states.iter().map(|s| [s[1], s[2], s[3]]).collect());
            if !self.line_probes.is_empty() {
                let (e, h) = (&self.e, &self.h);
                self.line_history.push(
                    self.line_probes
                        .iter()
                        .map(|row| {
                            row.iter()
                                .map(|&(electric, index, weight)| {
                                    let field = if electric { e[index] } else { h[index] };
                                    weight * field.to_f64()
                                })
                                .sum::<f64>()
                        })
                        .collect(),
                );
            }
            self.completed_steps += 1;
        }
        Ok(())
    }
    pub fn completed_steps(&self) -> usize {
        self.completed_steps
    }
    pub fn states(&self) -> &[[f64; 5]] {
        &self.states
    }
    pub fn history(&self) -> &[Vec<[f64; 3]>] {
        &self.history
    }
    pub fn into_history(self) -> Vec<Vec<[f64; 3]>> {
        self.history
    }
    pub fn electric(&self) -> &[R] {
        &self.e
    }
    pub fn magnetic(&self) -> &[R] {
        &self.h
    }
    pub fn field_energy(&self) -> (f64, f64) {
        let energy = |v: &[R]| v.iter().map(|x| x.to_f64() * x.to_f64()).sum::<f64>() / 2.;
        (energy(&self.e), energy(&self.h))
    }
}
