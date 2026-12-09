//! Owned CPU Direct time loop. Production propagation never invokes Python.
//!
//! The E and H cell sweeps run on scoped `std` threads ([`Threads`]). Within
//! one half step each cell reads only the other field and writes only its own
//! value and its own CPML history slots, so every contiguous partition of the
//! cells produces exactly the sequential bits. Port, copper, observer and
//! monitor reductions keep their original sequential order on the caller.
use crate::{
    CellUpdate, Error, Layout, YeeCoefficients, copper,
    dispersive_scene::{PreparedDispersion, State32 as DispersionState},
    observe::{self, Complex64},
    port,
    port_models::distributed::{self, DistributedPort},
    prepare::PackedCpml,
    update_e_cell, update_h_cell,
};
use std::{num::NonZeroUsize, ops::Range};

/// Explicit no-terminal Direct path for admitted periodic plane-source jobs.
/// Its request, topology, source and observer contracts are independent of the
/// antenna `Config`; no dummy resistance or terminal damping is introduced.
pub use crate::floquet::solver as plane;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModalReduction {
    Sequential,
    Cuda256,
}

#[derive(Clone, Copy)]
pub enum Port<'a> {
    RankOne {
        indices: &'a [usize],
        g: &'a [f32],
    },
    Uniform {
        indices: &'a [usize],
        u: &'a [f64],
        metric: f64,
        zero_indices: &'a [usize],
        reduction: ModalReduction,
    },
    /// openEMS-compatible `distributed_edges` port: the native arrays of
    /// [`DistributedPort`] (`port_edge_rate/drive/voltage`, `port_loop_*`),
    /// aligned with `indices`. Direct only; local, hybrid and power-output
    /// routes refuse it. `Config::resistance` is not read by this port.
    Distributed {
        indices: &'a [usize],
        rate: &'a [f64],
        drive: &'a [f64],
        voltage: &'a [f64],
        loop_indices: &'a [usize],
        loop_weights: &'a [f64],
    },
}
impl<'a> Port<'a> {
    /// Borrow a compiled distributed port's native step arrays.
    pub fn distributed(port: &'a DistributedPort) -> Self {
        Self::Distributed {
            indices: &port.indices,
            rate: &port.rate,
            drive: &port.drive,
            voltage: &port.voltage,
            loop_indices: &port.loop_indices,
            loop_weights: &port.loop_weights,
        }
    }
}
impl Port<'_> {
    /// Driven electric edges, in port order.
    pub fn indices(&self) -> &[usize] {
        match self {
            Self::RankOne { indices, .. }
            | Self::Uniform { indices, .. }
            | Self::Distributed { indices, .. } => indices,
        }
    }
    /// Electric edges the uniform port zeroes; empty for the other ports.
    pub fn zero_indices(&self) -> &[usize] {
        match self {
            Self::Uniform { zero_indices, .. } => zero_indices,
            _ => &[],
        }
    }
}

#[derive(Clone, Copy)]
pub struct Copper<'a> {
    pub indices: &'a [usize],
    pub alpha: &'a [f64],
    pub beta: &'a [f64],
    pub coupling: &'a [f64],
}

#[derive(Clone, Copy)]
pub struct Observer<'a> {
    pub offsets: &'a [usize],
    pub indices: &'a [usize],
    pub coefficients: &'a [f64],
    pub magnetic: &'a [bool],
    pub frequencies: &'a [f64],
}

#[derive(Clone, Copy)]
pub struct SurfaceMonitor<'a> {
    pub indices: &'a [usize],
    pub magnetic: &'a [bool],
    pub scales: &'a [f64],
}

#[derive(Clone, Copy)]
pub struct Config<'a> {
    pub layout: Layout,
    pub coefficients: YeeCoefficients<'a>,
    pub dt: f64,
    pub pulse: &'a [f64],
    pub frequencies: &'a [f64],
    pub resistance: f64,
    pub port: Port<'a>,
    pub copper: Option<Copper<'a>>,
    pub observer: Option<Observer<'a>>,
    pub surface: Option<SurfaceMonitor<'a>>,
    pub packed_cpml: bool,
    /// Passive RLC boundaries; an empty slice preserves the original loop.
    pub lumped_elements: &'a [crate::lumped_scene::PreparedElement],
}

#[derive(Clone, Debug)]
pub struct State {
    pub e: Vec<f32>,
    pub h: Vec<f32>,
    pub he: Vec<f32>,
    pub hh: Vec<f32>,
    pub port: [f64; 5],
    pub port_dft: Vec<Complex64>,
    pub history: Vec<[f64; 3]>,
    pub copper: Vec<f64>,
    pub observer_dft: Vec<Complex64>,
    pub observer_samples: Vec<u64>,
    pub surface_dft: Vec<Complex64>,
    pub completed_steps: usize,
    pub lumped: crate::lumped_runtime::Runtime,
}

/// Worker threads for the E and H cell sweeps. Every choice produces the same
/// bits; only wall time changes. Reductions always stay on the caller.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Threads {
    /// `std::thread::available_parallelism`, limited so that each sweep
    /// thread owns at least [`AUTO_CELLS_PER_THREAD`] cells.
    #[default]
    Auto,
    /// Exactly this many contiguous partitions per sweep, one thread each,
    /// bounded only by the number of cells.
    Exact(NonZeroUsize),
}

/// Smallest sweep share of an automatically chosen thread. Smaller grids use
/// fewer threads, so scoped spawning never dominates a half step (measured
/// 2026-10-29: a 48^3 grid peaks near 16 threads, i.e. about 20k cells each).
pub const AUTO_CELLS_PER_THREAD: usize = 16 * 1024;

impl Threads {
    /// `Exact(count)`, or `None` for zero.
    pub fn exact(count: usize) -> Option<Self> {
        NonZeroUsize::new(count).map(Self::Exact)
    }
    /// Partitions planned for a sweep over `cells` cells.
    pub fn partitions(self, cells: usize) -> usize {
        match self {
            Self::Auto => std::thread::available_parallelism()
                .map_or(1, NonZeroUsize::get)
                .min(cells / AUTO_CELLS_PER_THREAD)
                .max(1),
            Self::Exact(count) => count.get().min(cells).max(1),
        }
    }
}

/// Electric values at the copper, driven and zeroed port edges as binary64:
/// the compact endpoints the CUDA Direct snapshot gathers for its outputs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Endpoints {
    pub copper: Vec<f64>,
    pub port: Vec<f64>,
    pub zero: Vec<f64>,
}

/// Borrowing executor: the configuration arrays outlive the time loop.
pub struct Direct<'a> {
    config: Config<'a>,
    machine: Machine,
}

/// Owning executor: an [`OwnedConfig`] copy of every configuration array, for
/// owners (such as a resident scene worker) that outlive the preparation.
/// Arithmetic, admission and state are exactly those of [`Direct`].
pub struct OwnedDirect {
    config: OwnedConfig,
    machine: Machine,
}

/// Time-loop state and buffers, independent of the borrowed configuration.
struct Machine {
    state: State,
    dispersion: Option<DispersionState>,
    packed: Option<PackedCpml>,
    old_port: Vec<f64>,
    old_zero: Vec<f64>,
    old_copper: Vec<f64>,
    threads: Threads,
    /// Electric, then magnetic sweep schedule.
    sweeps: [Schedule; 2],
    /// Opt-in resident halo sweep, leaving default scheduling unchanged.
    tiled: Option<[crate::tiled_sweep::HaloSweep32; 2]>,
}

fn valid_indices(ids: &[usize], n: usize) -> Result<(), Error> {
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    if sorted.iter().any(|&i| i >= n) {
        return Err(Error::InvalidIndex);
    }
    if sorted.windows(2).any(|v| v[0] == v[1]) {
        return Err(Error::DuplicateIndex);
    }
    Ok(())
}
fn finite(values: &[f64]) -> Result<(), Error> {
    if values.iter().any(|x| !x.is_finite()) {
        Err(Error::NonFinite)
    } else {
        Ok(())
    }
}
fn frequencies(values: &[f64]) -> Result<(), Error> {
    finite(values)?;
    if values.iter().any(|x| *x <= 0.) || values.windows(2).any(|v| v[0] >= v[1]) {
        return Err(Error::InvalidCoefficient);
    }
    Ok(())
}

/// Structural admission shared by every executor. Returns the compact CPML
/// history map when requested; allocates no time-loop state.
fn admit(config: &Config<'_>) -> Result<Option<PackedCpml>, Error> {
    let c = &config.coefficients;
    let l = &config.layout;
    c.validate(l)?;
    if !config.dt.is_finite()
        || config.dt <= 0.
        || !(config.dt as f32).is_finite()
        || config.dt as f32 <= 0.
        || !config.resistance.is_finite()
        || config.resistance <= 0.
    {
        return Err(Error::InvalidCoefficient);
    }
    finite(config.pulse)?;
    frequencies(config.frequencies)?;
    let ne = l.count(true);
    let nh = l.count(false);
    let ids = config.port.indices();
    let zero = config.port.zero_indices();
    valid_indices(ids, ne)?;
    valid_indices(zero, ne)?;
    if ids.iter().chain(zero).any(|&i| c.pec[i] != 0) || zero.iter().any(|i| ids.contains(i)) {
        return Err(Error::Overlap);
    }
    match config.port {
        Port::RankOne { g, .. } => {
            if g.len() != ids.len() {
                return Err(Error::Shape);
            }
            if g.iter().any(|x| !x.is_finite()) {
                return Err(Error::NonFinite);
            }
        }
        Port::Uniform { u, metric, .. } => {
            if u.len() != ids.len() || ids.is_empty() {
                return Err(Error::Shape);
            }
            finite(u)?;
            if !metric.is_finite() || metric <= 0. {
                return Err(Error::InvalidCoefficient);
            }
        }
        Port::Distributed {
            rate,
            drive,
            voltage,
            loop_indices,
            loop_weights,
            ..
        } => {
            if ids.is_empty()
                || [rate, drive, voltage].iter().any(|a| a.len() != ids.len())
                || loop_indices.is_empty()
                || loop_weights.len() != loop_indices.len()
            {
                return Err(Error::Shape);
            }
            if loop_indices.iter().any(|&i| i >= nh) {
                return Err(Error::InvalidIndex);
            }
            for values in [rate, drive, voltage, loop_weights] {
                finite(values)?;
            }
            if rate.iter().any(|r| *r <= 0.) {
                return Err(Error::InvalidCoefficient);
            }
        }
    }
    if let Some(s) = config.copper {
        valid_indices(s.indices, ne)?;
        if s.alpha.is_empty()
            || s.alpha.len() != s.beta.len()
            || s.coupling.len() != s.indices.len() * s.alpha.len()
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
        if s.indices
            .iter()
            .any(|i| c.pec[*i] != 0 || ids.contains(i) || zero.contains(i))
        {
            return Err(Error::Overlap);
        }
    }
    if let Some(o) = config.observer {
        let no = o.magnetic.len();
        if o.offsets.len() != no + 1
            || o.offsets[0] != 0
            || o.offsets[no] != o.indices.len()
            || o.indices.len() != o.coefficients.len()
            || o.offsets.windows(2).any(|w| w[0] > w[1])
        {
            return Err(Error::Shape);
        }
        finite(o.coefficients)?;
        frequencies(o.frequencies)?;
        for m in 0..no {
            if o.indices[o.offsets[m]..o.offsets[m + 1]]
                .iter()
                .any(|&i| i >= if o.magnetic[m] { nh } else { ne })
            {
                return Err(Error::InvalidIndex);
            }
        }
    }
    if let Some(s) = config.surface {
        let nm = s.indices.len();
        if s.magnetic.len() != nm || s.scales.len() != nm {
            return Err(Error::Shape);
        }
        finite(s.scales)?;
        if (0..nm).any(|m| s.indices[m] >= if s.magnetic[m] { nh } else { ne }) {
            return Err(Error::InvalidIndex);
        }
    }
    crate::lumped_runtime::validate(
        config.lumped_elements, l, config.dt, c.ca, c.cb, c.pec, c.profiles,
        ids, zero, config.copper.map_or(&[], |s| s.indices),
    )?;
    if config.packed_cpml {
        Ok(Some(PackedCpml::new(l, c.profiles)?))
    } else {
        Ok(None)
    }
}

fn admit_dispersion_elements(config: &Config<'_>, dispersion: &PreparedDispersion) -> Result<(), Error> {
    if !dispersion.indices.is_empty() && !config.lumped_elements.is_empty() {
        return Err(Error::UnsupportedCombination);
    }
    Ok(())
}

fn admit_dispersion(config: &Config<'_>, dispersion: &PreparedDispersion) -> Result<(), Error> {
    admit_dispersion_elements(config, dispersion)?;
    dispersion.validate_f32(config.layout.count(true))?;
    if config.copper.is_some() {
        return Err(Error::Overlap);
    }
    for &i in &dispersion.indices {
        if config.coefficients.pec[i] != 0 {
            return Err(Error::Overlap);
        }
        // CPML is applied to curl H before the ca/cb constitutive update,
        // so the same compact ADE equations also hold within its support.
    }
    Ok(())
}

fn dispersion_bytes(dispersion: &PreparedDispersion) -> usize {
    dispersion.owned_bytes(4)
        + (2 * dispersion.a.len() + dispersion.indices.len()) * 4
}

/// Bytes of every array a configuration borrows.
fn array_bytes(config: &Config<'_>) -> usize {
    let c = &config.coefficients;
    let ids = core::mem::size_of_val::<[usize]>;
    let mut bytes = 4 * (c.widths.len() + c.sh.len() + c.ie.len() + c.ca.len() + c.cb.len())
        + 4 * c.profiles.len()
        + c.pec.len()
        + 8 * (config.pulse.len() + config.frequencies.len());
    bytes += match config.port {
        Port::RankOne { indices, g } => ids(indices) + 4 * g.len(),
        Port::Uniform {
            indices,
            u,
            zero_indices,
            ..
        } => ids(indices) + ids(zero_indices) + 8 * u.len(),
        Port::Distributed {
            indices,
            rate,
            drive,
            voltage,
            loop_indices,
            loop_weights,
        } => {
            ids(indices)
                + ids(loop_indices)
                + 8 * (rate.len() + drive.len() + voltage.len() + loop_weights.len())
        }
    };
    if let Some(s) = config.copper {
        bytes += ids(s.indices) + 8 * (s.alpha.len() + s.beta.len() + s.coupling.len());
    }
    if let Some(o) = config.observer {
        bytes += ids(o.offsets)
            + ids(o.indices)
            + 8 * (o.coefficients.len() + o.frequencies.len())
            + o.magnetic.len();
    }
    if let Some(s) = config.surface {
        bytes += ids(s.indices) + 8 * s.scales.len() + s.magnetic.len();
    }
    bytes + crate::lumped_runtime::configuration_bytes(config.lumped_elements)
}

/// Bytes of the time-loop state, endpoint snapshots and compact CPML map.
fn state_bytes(config: &Config<'_>, packed: Option<&PackedCpml>) -> usize {
    let l = &config.layout;
    let (ne, nh) = (l.count(true), l.count(false));
    let (he, hh) = packed.map_or((2 * ne, 2 * nh), |p| (p.electric_len, p.magnetic_len));
    let nf = config.frequencies.len();
    let (no, nof) = config
        .observer
        .map_or((0, 0), |o| (o.magnetic.len(), o.frequencies.len()));
    let nm = config.surface.map_or(0, |s| s.indices.len());
    let (nc, ncu) = config
        .copper
        .map_or((0, 0), |s| (s.coupling.len(), s.indices.len()));
    let snapshots = config.port.indices().len() + config.port.zero_indices().len() + ncu;
    4 * (ne + nh + he + hh + packed.map_or(0, |p| p.rank.len()))
        + 8 * (5 + nc + no + snapshots)
        + 24 * config.pulse.len()
        + 16 * (3 * nf + no * nof + nm * nf)
        + crate::lumped_runtime::Runtime::required_bytes(config.lumped_elements, nf)
}

#[inline(always)]
fn slot(
    packed: Option<&PackedCpml>,
    l: &Layout,
    t: usize,
    term: usize,
    electric: bool,
) -> Option<usize> {
    match packed {
        Some(p) => p.slot(l, t, term, electric),
        None => Some(term * l.count(electric) + t),
    }
}

/// Read/write access to the CPML history slots a sweep partition owns.
trait History {
    fn get(&self, term: usize, slot: usize) -> f32;
    fn set(&mut self, term: usize, slot: usize, value: f32);
}
/// The whole history array (sequential sweep).
struct Whole<'s>(&'s mut [f32]);
impl History for Whole<'_> {
    #[inline(always)]
    fn get(&self, _: usize, slot: usize) -> f32 {
        self.0[slot]
    }
    #[inline(always)]
    fn set(&mut self, _: usize, slot: usize, value: f32) {
        self.0[slot] = value;
    }
}
/// One disjoint sub-slice per derivative term, starting at slot `base`.
struct Split<'s> {
    parts: [&'s mut [f32]; 2],
    base: [usize; 2],
}
impl History for Split<'_> {
    #[inline(always)]
    fn get(&self, term: usize, slot: usize) -> f32 {
        self.parts[term][slot - self.base[term]]
    }
    #[inline(always)]
    fn set(&mut self, term: usize, slot: usize, value: f32) {
        self.parts[term][slot - self.base[term]] = value;
    }
}

/// The original per-cell loop over `range`; `field[0]` is cell `range.start`.
#[inline(always)]
fn sweep_cells<V: History, U: Fn(usize, f32, [f32; 2]) -> CellUpdate>(
    l: &Layout,
    packed: Option<&PackedCpml>,
    electric: bool,
    range: Range<usize>,
    field: &mut [f32],
    history: &mut V,
    update: &U,
) {
    let first = range.start;
    for t in range {
        let slots = [
            slot(packed, l, t, 0, electric),
            slot(packed, l, t, 1, electric),
        ];
        let old = [0, 1].map(|term| slots[term].map_or(0., |i| history.get(term, i)));
        let next = update(t, field[t - first], old);
        field[t - first] = next.value;
        for (term, s) in slots.into_iter().enumerate() {
            if let Some(i) = s {
                history.set(term, i, next.history[term]);
            }
        }
    }
}

/// Contiguous cells of one field component and the history slots they own.
#[derive(Clone, Debug)]
struct Item {
    cells: Range<usize>,
    slots: [Range<usize>; 2],
}

/// Thread partition of one half-step sweep. Construction proves that every
/// history slot a cell can touch lies inside its own item's range, and that
/// all item ranges are disjoint; otherwise the sweep stays sequential.
#[derive(Clone, Debug)]
struct Plan {
    /// One group per thread, cells in increasing order across all groups.
    groups: Vec<Vec<Item>>,
    /// Non-empty history ranges by increasing start: (group, item, term).
    order: Vec<(usize, usize, usize)>,
}

/// One partition's exclusive cells and history slots for this half step.
struct Job<'s> {
    range: Range<usize>,
    field: &'s mut [f32],
    history: Split<'s>,
}

impl Plan {
    fn build(
        l: &Layout,
        packed: Option<&PackedCpml>,
        electric: bool,
        partitions: usize,
        history_len: usize,
    ) -> Option<Self> {
        let n = l.count(electric);
        let bounds = [0, l.offset(electric, 1), l.offset(electric, 2), n];
        let edge = |k: usize| (k as u128 * n as u128 / partitions as u128) as usize;
        let mut groups = Vec::with_capacity(partitions);
        let mut starts = Vec::new();
        for g in 0..partitions {
            let (a, b) = (edge(g), edge(g + 1));
            let mut items = Vec::new();
            for c in 0..3 {
                let cells = a.max(bounds[c])..b.min(bounds[c + 1]);
                if cells.is_empty() {
                    continue;
                }
                let mut slots = [0..0, 0..0];
                for (term, owned) in slots.iter_mut().enumerate() {
                    let mut span: Option<(usize, usize)> = None;
                    for t in cells.clone() {
                        if let Some(s) = slot(packed, l, t, term, electric) {
                            span = Some(span.map_or((s, s), |(lo, hi)| (lo.min(s), hi.max(s))));
                        }
                    }
                    if let Some((lo, hi)) = span {
                        *owned = lo..hi + 1;
                        starts.push((lo, g, items.len(), term));
                    }
                }
                items.push(Item { cells, slots });
            }
            groups.push(items);
        }
        starts.sort_unstable();
        let mut end = 0;
        for &(start, g, i, term) in &starts {
            let owned = &groups[g][i].slots[term];
            if start < end || owned.end > history_len {
                return None;
            }
            end = owned.end;
        }
        Some(Self {
            groups,
            order: starts.into_iter().map(|(_, g, i, t)| (g, i, t)).collect(),
        })
    }

    fn run<U: Fn(usize, f32, [f32; 2]) -> CellUpdate + Sync>(
        &self,
        l: &Layout,
        packed: Option<&PackedCpml>,
        electric: bool,
        field: &mut [f32],
        history: &mut [f32],
        update: &U,
    ) {
        let mut jobs: Vec<Vec<Job<'_>>> = Vec::with_capacity(self.groups.len());
        let mut rest = field;
        for items in &self.groups {
            let mut group = Vec::with_capacity(items.len());
            for item in items {
                let (cells, tail) = std::mem::take(&mut rest).split_at_mut(item.cells.len());
                rest = tail;
                group.push(Job {
                    range: item.cells.clone(),
                    field: cells,
                    history: Split {
                        parts: [Default::default(), Default::default()],
                        base: [0, 0],
                    },
                });
            }
            jobs.push(group);
        }
        let mut rest = history;
        let mut consumed = 0;
        for &(g, i, term) in &self.order {
            let owned = &self.groups[g][i].slots[term];
            let (_, tail) = std::mem::take(&mut rest).split_at_mut(owned.start - consumed);
            let (part, tail) = tail.split_at_mut(owned.len());
            rest = tail;
            consumed = owned.end;
            jobs[g][i].history.parts[term] = part;
            jobs[g][i].history.base[term] = owned.start;
        }
        let execute = |group: Vec<Job<'_>>| {
            for mut job in group {
                sweep_cells(
                    l,
                    packed,
                    electric,
                    job.range,
                    job.field,
                    &mut job.history,
                    update,
                );
            }
        };
        std::thread::scope(|scope| {
            let mut groups = jobs.into_iter();
            let local = groups.next();
            for group in groups {
                scope.spawn(move || execute(group));
            }
            if let Some(group) = local {
                execute(group);
            }
        });
    }
}

/// Sweep schedule, planned on first use for the configured thread count.
#[derive(Clone, Debug)]
enum Schedule {
    Sequential,
    Pending(usize),
    Parallel(Plan),
}
impl Schedule {
    fn new(l: &Layout, electric: bool, threads: Threads) -> Self {
        match threads.partitions(l.count(electric)) {
            0 | 1 => Self::Sequential,
            n => Self::Pending(n),
        }
    }
    fn partitions(&self) -> usize {
        match self {
            Self::Sequential => 1,
            Self::Pending(n) => *n,
            Self::Parallel(plan) => plan.groups.len(),
        }
    }
    fn run<U: Fn(usize, f32, [f32; 2]) -> CellUpdate + Sync>(
        &mut self,
        l: &Layout,
        packed: Option<&PackedCpml>,
        electric: bool,
        field: &mut [f32],
        history: &mut [f32],
        update: &U,
    ) {
        if let Self::Pending(n) = *self {
            *self = Plan::build(l, packed, electric, n, history.len())
                .map_or(Self::Sequential, Self::Parallel);
        }
        match self {
            Self::Parallel(plan) => plan.run(l, packed, electric, field, history, update),
            _ => sweep_cells(
                l,
                packed,
                electric,
                0..field.len(),
                field,
                &mut Whole(history),
                update,
            ),
        }
    }
}

impl Machine {
    /// Admit the configuration and allocate zero state.
    fn new(config: &Config<'_>, threads: Threads) -> Result<Self, Error> {
        let packed = admit(config)?;
        let l = &config.layout;
        let ne = l.count(true);
        let nh = l.count(false);
        let nc = config.copper.map_or(0, |s| s.coupling.len());
        let (no, nof) = config
            .observer
            .map_or((0, 0), |o| (o.magnetic.len(), o.frequencies.len()));
        let nm = config.surface.map_or(0, |s| s.indices.len());
        let state = State {
            e: vec![0.; ne],
            h: vec![0.; nh],
            he: vec![0.; packed.as_ref().map_or(2 * ne, |p| p.electric_len)],
            hh: vec![0.; packed.as_ref().map_or(2 * nh, |p| p.magnetic_len)],
            port: [0.; 5],
            port_dft: vec![Complex64::default(); 3 * config.frequencies.len()],
            history: vec![[0.; 3]; config.pulse.len()],
            copper: vec![0.; nc],
            observer_dft: vec![Complex64::default(); no * nof],
            observer_samples: vec![0; no],
            surface_dft: vec![Complex64::default(); nm * config.frequencies.len()],
            completed_steps: 0,
            lumped: crate::lumped_runtime::Runtime::new(config.lumped_elements, config.coefficients.cb, config.frequencies.len()),
        };
        Ok(Self {
            state,
            dispersion: None,
            packed,
            old_port: vec![0.; config.port.indices().len()],
            old_zero: vec![0.; config.port.zero_indices().len()],
            old_copper: vec![0.; config.copper.map_or(0, |s| s.indices.len())],
            threads,
            sweeps: [
                Schedule::new(l, true, threads),
                Schedule::new(l, false, threads),
            ],
            tiled: None,
        })
    }

    fn set_threads(&mut self, l: &Layout, threads: Threads) {
        self.tiled = None;
        self.threads = threads;
        self.sweeps = [
            Schedule::new(l, true, threads),
            Schedule::new(l, false, threads),
        ];
    }

    fn partitions(&self) -> [usize; 2] {
        [self.sweeps[0].partitions(), self.sweeps[1].partitions()]
    }

    /// Zero every dynamic value and the clock; structure and plans remain.
    fn reset(&mut self) {
        if let Some(dispersion) = &mut self.dispersion {
            dispersion.reset();
        }
        let s = &mut self.state;
        for field in [&mut s.e, &mut s.h, &mut s.he, &mut s.hh] {
            field.fill(0.);
        }
        s.port = [0.; 5];
        s.port_dft.fill(Complex64::default());
        s.history.fill([0.; 3]);
        s.copper.fill(0.);
        s.observer_dft.fill(Complex64::default());
        s.observer_samples.fill(0);
        s.surface_dft.fill(Complex64::default());
        s.completed_steps = 0;
        s.lumped.reset();
        for snapshot in [&mut self.old_port, &mut self.old_zero, &mut self.old_copper] {
            snapshot.fill(0.);
        }
    }

    /// Every field, CPML history, copper, port, spectral and snapshot value.
    fn is_finite(&self) -> bool {
        let s = &self.state;
        let complex = |v: &[Complex64]| v.iter().all(|z| z.re.is_finite() && z.im.is_finite());
        [&s.e, &s.h, &s.he, &s.hh]
            .iter()
            .all(|v| v.iter().all(|x| x.is_finite()))
            && self.dispersion.as_ref().is_none_or(DispersionState::is_finite)
            && complex(&s.port_dft)
            && complex(&s.observer_dft)
            && complex(&s.surface_dft)
            && s.lumped.is_finite()
            && s.port
                .iter()
                .chain(s.history.iter().flatten())
                .chain(&s.copper)
                .chain(&self.old_port)
                .chain(&self.old_zero)
                .chain(&self.old_copper)
                .all(|x| x.is_finite())
    }

    fn endpoints(&self, config: &Config<'_>) -> Endpoints {
        let gather = |ids: &[usize]| ids.iter().map(|&i| f64::from(self.state.e[i])).collect();
        Endpoints {
            copper: gather(config.copper.map_or(&[], |s| s.indices)),
            port: gather(config.port.indices()),
            zero: gather(config.port.zero_indices()),
        }
    }

    fn initialize_fields(
        &mut self,
        config: &Config<'_>,
        e: &[f32],
        h: &[f32],
        he_dense: &[f32],
        hh_dense: &[f32],
        copper: &[f64],
    ) -> Result<(), Error> {
        if self.state.completed_steps != 0 {
            return Err(Error::InvalidClock);
        }
        if e.len() != self.state.e.len()
            || h.len() != self.state.h.len()
            || he_dense.len() != 2 * e.len()
            || hh_dense.len() != 2 * h.len()
            || copper.len() != self.state.copper.len()
        {
            return Err(Error::Shape);
        }
        if [e, h, he_dense, hh_dense]
            .iter()
            .any(|s| s.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::NonFinite);
        }
        finite(copper)?;
        let he = if let Some(p) = &self.packed {
            p.pack(&config.layout, he_dense, true)?
        } else {
            he_dense.to_vec()
        };
        let hh = if let Some(p) = &self.packed {
            p.pack(&config.layout, hh_dense, false)?
        } else {
            hh_dense.to_vec()
        };
        self.state.e.copy_from_slice(e);
        self.state.lumped.initialize(config.lumped_elements, e);
        self.state.h.copy_from_slice(h);
        self.state.he = he;
        self.state.hh = hh;
        self.state.copper.copy_from_slice(copper);
        Ok(())
    }

    fn advance(&mut self, config: &Config<'_>, count: usize) -> Result<(), Error> {
        if count == 0
            || self
                .state
                .completed_steps
                .checked_add(count)
                .is_none_or(|n| n > config.pulse.len())
        {
            return Err(Error::InvalidClock);
        }
        for _ in 0..count {
            self.step(config)?;
        }
        Ok(())
    }

    fn step(&mut self, config: &Config<'_>) -> Result<(), Error> {
        let l = &config.layout;
        let c = &config.coefficients;
        let step = self.state.completed_steps;
        self.state.lumped.begin(config.lumped_elements, &self.state.e);
        for (j, &i) in config.port.indices().iter().enumerate() {
            self.old_port[j] = f64::from(self.state.e[i]);
        }
        for (j, &i) in config.port.zero_indices().iter().enumerate() {
            self.old_zero[j] = f64::from(self.state.e[i]);
        }
        let packed = self.packed.as_ref();
        {
            let dt = config.dt as f32;
            let e = &self.state.e;
            let update =
                |t: usize, old: f32, history: [f32; 2]| update_h_cell(t, l, dt, c, e, old, history);
            if let Some(tiles) = self.tiled.as_mut() {
                tiles[1].run(
                    c,
                    config.dt as f32,
                    &self.state.e,
                    &mut self.state.h,
                    &mut self.state.hh,
                )?;
            } else {
                self.sweeps[1].run(
                    l,
                    packed,
                    false,
                    &mut self.state.h,
                    &mut self.state.hh,
                    &update,
                );
            }
        }
        if let Some(s) = config.copper {
            for (m, &i) in s.indices.iter().enumerate() {
                self.old_copper[m] = f64::from(self.state.e[i]);
            }
        }
        if let Some(dispersion) = &mut self.dispersion {
            dispersion.capture(&self.state.e);
        }
        {
            let h = &self.state.h;
            let update =
                |t: usize, old: f32, history: [f32; 2]| update_e_cell(t, l, c, h, old, history);
            if let Some(tiles) = self.tiled.as_mut() {
                tiles[0].run(
                    c,
                    config.dt as f32,
                    &self.state.h,
                    &mut self.state.e,
                    &mut self.state.he,
                )?;
            } else {
                self.sweeps[0].run(
                    l,
                    packed,
                    true,
                    &mut self.state.e,
                    &mut self.state.he,
                    &update,
                );
            }
        }
        if let Some(dispersion) = &self.dispersion {
            dispersion.correct(&mut self.state.e);
        }
        if let Some(s) = config.copper {
            let nk = s.alpha.len();
            for (m, &i) in s.indices.iter().enumerate() {
                let range = m * nk..(m + 1) * nk;
                self.state.e[i] = copper::correct_e(
                    self.state.e[i],
                    c.cb[i],
                    s.alpha,
                    &s.coupling[range.clone()],
                    &self.state.copper[range],
                );
            }
        }
        self.state.lumped.finish(config.lumped_elements, &mut self.state.e, config.frequencies, step, config.dt);
        let source = config.pulse[step];
        let resistance = config.resistance;
        match config.port {
            Port::RankOne { indices, g } => port::rank_one(
                indices,
                g,
                c.cb,
                &mut self.state.e,
                resistance,
                source,
                &mut self.state.port,
            ),
            Port::Uniform {
                indices,
                u,
                metric,
                zero_indices,
                reduction,
            } => {
                let mut sum = 0.;
                if reduction == ModalReduction::Sequential {
                    for (j, &i) in indices.iter().enumerate() {
                        sum += port::uniform_term(u[j], self.old_port[j], self.state.e[i], c.cb[i]);
                    }
                } else {
                    let mut partial = [0.; 256];
                    for (lane, item) in partial.iter_mut().enumerate() {
                        for j in (lane..indices.len()).step_by(256) {
                            let i = indices[j];
                            *item += port::uniform_term(
                                u[j],
                                self.old_port[j],
                                self.state.e[i],
                                c.cb[i],
                            );
                        }
                    }
                    sum = port::reduce_256(&mut partial);
                }
                let voltage = port::uniform_voltage(source, resistance, sum, metric);
                for (j, &i) in indices.iter().enumerate() {
                    self.state.e[i] = port::uniform_e(u[j], voltage, self.old_port[j]);
                }
                for (j, &i) in zero_indices.iter().enumerate() {
                    self.state.e[i] = (-self.old_zero[j]) as f32;
                }
                port::uniform_state(&mut self.state.port, voltage, resistance, source);
            }
            Port::Distributed {
                indices,
                rate,
                drive,
                voltage,
                loop_indices,
                loop_weights,
            } => {
                // Every local resistor commits before the probe reads E.
                for j in 0..indices.len() {
                    distributed::port_edge_one(
                        j,
                        indices,
                        rate,
                        drive,
                        &self.old_port,
                        c.cb,
                        &mut self.state.e,
                        source,
                    );
                }
                distributed::port_edge_observe(
                    indices,
                    voltage,
                    &self.state.e,
                    loop_indices,
                    loop_weights,
                    &self.state.h,
                    source,
                    &mut self.state.port,
                );
            }
        }
        if let Some(dispersion) = &mut self.dispersion {
            dispersion.advance(&self.state.e);
        }
        if let Some(s) = config.copper {
            let nk = s.alpha.len();
            for (m, &i) in s.indices.iter().enumerate() {
                for q in 0..nk {
                    let t = m * nk + q;
                    self.state.copper[t] = copper::update_pole(
                        s.alpha[q],
                        s.beta[q],
                        s.coupling[t],
                        self.state.copper[t],
                        self.old_copper[m],
                        self.state.e[i],
                    );
                }
            }
        }
        self.state.history[step] = [self.state.port[1], self.state.port[2], self.state.port[3]];
        if matches!(config.port, Port::Distributed { .. }) {
            // Voltage on the integer E clock, current/source on the half clock.
            distributed::accumulate_dft(
                &mut self.state.port_dft,
                &self.state.port,
                config.frequencies,
                step,
                config.dt,
            );
        } else {
            for (f, &frequency) in config.frequencies.iter().enumerate() {
                let phase = observe::phase(frequency, step, config.dt, true);
                let scaled = Complex64 {
                    re: phase.re * config.dt,
                    im: phase.im * config.dt,
                };
                for a in 0..3 {
                    observe::accumulate(
                        &mut self.state.port_dft[3 * f + a],
                        self.state.port[a + 1],
                        scaled,
                    );
                }
            }
        }
        if let Some(o) = config.observer {
            for (m, &magnetic) in o.magnetic.iter().enumerate() {
                let field = if magnetic {
                    &self.state.h
                } else {
                    &self.state.e
                };
                let range = o.offsets[m]..o.offsets[m + 1];
                let value =
                    observe::interpolate(field, &o.indices[range.clone()], &o.coefficients[range]);
                for (f, &frequency) in o.frequencies.iter().enumerate() {
                    let phase = observe::phase(frequency, step, config.dt, magnetic);
                    observe::accumulate(
                        &mut self.state.observer_dft[m * o.frequencies.len() + f],
                        value,
                        Complex64 {
                            re: phase.re * config.dt,
                            im: phase.im * config.dt,
                        },
                    );
                }
                self.state.observer_samples[m] += 1;
            }
        }
        if let Some(s) = config.surface {
            for m in 0..s.indices.len() {
                let field = if s.magnetic[m] {
                    &self.state.h
                } else {
                    &self.state.e
                };
                let value = s.scales[m] * f64::from(field[s.indices[m]]);
                for (f, &frequency) in config.frequencies.iter().enumerate() {
                    observe::accumulate_surface(
                        &mut self.state.surface_dft[m * config.frequencies.len() + f],
                        value,
                        observe::phase(frequency, step, config.dt, s.magnetic[m]),
                        config.dt,
                    );
                }
            }
        }
        self.state.completed_steps += 1;
        Ok(())
    }
}

impl<'a> Direct<'a> {
    /// Perform exactly the Direct configuration admission without allocating
    /// propagation state. Device owners allocate their own state after this
    /// check and do not need a temporary CPU executor.
    pub fn validate_config(config: &Config<'_>) -> Result<(), Error> {
        admit(config).map(|_| ())
    }

    /// Admit and allocate with [`Threads::Auto`] sweeps.
    pub fn new(config: Config<'a>) -> Result<Self, Error> {
        Self::with_threads(config, Threads::Auto)
    }

    pub fn with_threads(config: Config<'a>, threads: Threads) -> Result<Self, Error> {
        let machine = Machine::new(&config, threads)?;
        Ok(Self { config, machine })
    }

    /// Opt-in explicit halo transport on the SAME globally coupled Yee grid.
    /// All native copper/source/observer reductions retain their normal order.
    /// This resident path currently requires dense CPML; no scene limits or
    /// legacy integer ABI are relaxed. Scratch cap applies to each half step.
    pub fn with_tiles(
        config: Config<'a>,
        extent: [u64; 3],
        max_halo_bytes_per_field: u64,
    ) -> Result<Self, Error> {
        if config.packed_cpml {
            return Err(Error::InvalidCoefficient);
        }
        Self::validate_config(&config)?;
        let grid = crate::tiled_grid::GlobalYee64::new([
            config.layout.v[0] as u64,
            config.layout.v[1] as u64,
            config.layout.v[2] as u64,
        ])?;
        let plan = crate::tiled_grid::TilePlan64::new(grid, extent)?;
        let tiles = [
            crate::tiled_sweep::HaloSweep32::new(
                plan,
                config.layout,
                crate::tiled_grid::Field::Electric,
                max_halo_bytes_per_field,
            )?,
            crate::tiled_sweep::HaloSweep32::new(
                plan,
                config.layout,
                crate::tiled_grid::Field::Magnetic,
                max_halo_bytes_per_field,
            )?,
        ];
        let mut machine =
            Machine::new(&config, Threads::exact(1).ok_or(Error::InvalidCoefficient)?)?;
        machine.tiled = Some(tiles);
        Ok(Self { config, machine })
    }
    /// Resident transport scratch only; excludes global state and coefficients.
    pub fn tile_halo_bytes(&self) -> Option<u64> {
        self.machine
            .tiled
            .as_ref()
            .map(|v| v[0].halo_bytes() + v[1].halo_bytes())
    }
    /// Direct ADE state beside the unchanged legacy configuration contract.
    /// ca/cb must already include this prepared material's denominator.
    pub fn with_dispersion(config: Config<'a>, dispersion: &PreparedDispersion, threads: Threads) -> Result<Self, Error> {
        admit_dispersion_elements(&config, dispersion)?;
        admit(&config)?;
        admit_dispersion(&config, dispersion)?;
        let mut machine = Machine::new(&config, threads)?;
        machine.dispersion = Some(DispersionState::new(dispersion));
        Ok(Self { config, machine })
    }

    pub fn state(&self) -> &State {
        &self.machine.state
    }
    pub fn config(&self) -> &Config<'a> {
        &self.config
    }

    /// Passive Debye storage, in the same normalized units as E/H energy.
    pub fn polarization_energy(&self) -> f64 {
        self.machine.dispersion.as_ref().map_or(0., DispersionState::stored_energy)
    }

    pub fn threads(&self) -> Threads {
        self.machine.threads
    }
    /// Change the sweep threads at any step; the trajectory bits are unchanged.
    /// Selecting threads exits explicit tile mode and releases its halo scratch.
    pub fn set_threads(&mut self, threads: Threads) {
        self.machine.set_threads(&self.config.layout, threads);
    }
    /// Electric and magnetic sweep partitions currently scheduled. A plan
    /// whose slot ownership cannot be proven falls back to one partition.
    pub fn sweep_partitions(&self) -> [usize; 2] {
        self.machine.partitions()
    }

    /// Transfer the completed owned state without copying full-grid buffers.
    pub fn into_state(self) -> State {
        self.machine.state
    }

    /// Explicit initial-condition import. Lengths and finiteness are checked;
    /// restart clocks/DFT are not reconstructed from incomplete state.
    pub fn initialize_fields(
        &mut self,
        e: &[f32],
        h: &[f32],
        he_dense: &[f32],
        hh_dense: &[f32],
        copper: &[f64],
    ) -> Result<(), Error> {
        self.machine
            .initialize_fields(&self.config, e, h, he_dense, hh_dense, copper)
    }

    pub fn advance(&mut self, count: usize) -> Result<(), Error> {
        self.machine.advance(&self.config, count)
    }

    /// Zero all dynamic state and the clock; the admitted structure remains.
    pub fn reset(&mut self) {
        self.machine.reset();
    }

    /// All E/H, CPML history, copper, port, spectral and snapshot values.
    pub fn is_finite(&self) -> bool {
        self.machine.is_finite()
    }

    pub fn endpoints(&self) -> Endpoints {
        self.machine.endpoints(&self.config)
    }
}

impl OwnedDirect {
    /// Same admission as [`Direct::with_threads`], then an owned copy of the
    /// configuration arrays.
    pub fn new(config: Config<'_>, threads: Threads) -> Result<Self, Error> {
        let machine = Machine::new(&config, threads)?;
        Ok(Self {
            config: OwnedConfig::new(&config),
            machine,
        })
    }

    pub fn new_with_dispersion(config: Config<'_>, dispersion: &PreparedDispersion, threads: Threads) -> Result<Self, Error> {
        admit_dispersion_elements(&config, dispersion)?;
        admit(&config)?;
        admit_dispersion(&config, dispersion)?;
        let mut machine = Machine::new(&config, threads)?;
        machine.dispersion = Some(DispersionState::new(dispersion));
        Ok(Self { config: OwnedConfig::new(&config), machine })
    }

    /// Array bytes [`OwnedDirect::new`] would own for `config` (configuration
    /// copy, state, snapshots and CPML map), before allocating any of them.
    /// Allocator slack and the O(threads) sweep plans are excluded.
    pub fn estimate_bytes(config: &Config<'_>) -> Result<usize, Error> {
        let packed = if config.packed_cpml {
            Some(PackedCpml::new(
                &config.layout,
                config.coefficients.profiles,
            )?)
        } else {
            None
        };
        Ok(array_bytes(config) + state_bytes(config, packed.as_ref()))
    }

    pub fn estimate_bytes_with_dispersion(config: &Config<'_>, dispersion: &PreparedDispersion) -> Result<usize, Error> {
        admit_dispersion_elements(config, dispersion)?;
        admit(config)?;
        admit_dispersion(config, dispersion)?;
        Self::estimate_bytes(config)?.checked_add(dispersion_bytes(dispersion)).ok_or(Error::Overflow)
    }

    /// Array bytes currently owned, on the same basis as `estimate_bytes`.
    pub fn owned_bytes(&self) -> usize {
        let config = self.config.view();
        array_bytes(&config) + state_bytes(&config, self.machine.packed.as_ref())
            + self.machine.dispersion.as_ref().map_or(0, |d| dispersion_bytes(&d.prepared))
    }

    pub fn config(&self) -> Config<'_> {
        self.config.view()
    }
    /// Passive Debye storage, in the same normalized units as E/H energy.
    pub fn polarization_energy(&self) -> f64 {
        self.machine.dispersion.as_ref().map_or(0., DispersionState::stored_energy)
    }
    pub fn state(&self) -> &State {
        &self.machine.state
    }
    pub fn threads(&self) -> Threads {
        self.machine.threads
    }
    pub fn set_threads(&mut self, threads: Threads) {
        self.machine.set_threads(&self.config.layout, threads);
    }
    pub fn sweep_partitions(&self) -> [usize; 2] {
        self.machine.partitions()
    }

    pub fn advance(&mut self, count: usize) -> Result<(), Error> {
        let config = self.config.view();
        self.machine.advance(&config, count)
    }

    pub fn reset(&mut self) {
        self.machine.reset();
    }

    pub fn is_finite(&self) -> bool {
        self.machine.is_finite()
    }

    pub fn endpoints(&self) -> Endpoints {
        self.machine.endpoints(&self.config.view())
    }

    /// Whether `config` differs from the owned one only in loss (`ca`, `cb`),
    /// PEC states and frequency values: what a resident update may rewrite.
    pub fn same_structure(&self, config: &Config<'_>) -> bool {
        same_structure(&self.config.view(), config)
    }

    /// Resident update: full admission of `config`, which must have the same
    /// structure (otherwise [`Error::Shape`]), then an owned copy of its arrays
    /// and a complete state reset. Sweep plans are kept, since the layout and
    /// CPML profiles that determine them are part of the structure.
    pub fn update(&mut self, config: Config<'_>) -> Result<(), Error> {
        if !config.lumped_elements.is_empty()
            && self.machine.dispersion.as_ref().is_some_and(|d| !d.prepared.indices.is_empty())
        {
            return Err(Error::UnsupportedCombination);
        }
        if self.machine.dispersion.is_some() {
            return Err(Error::Shape);
        }
        self.update_with_dispersion(config, None)
    }

    /// Admit a complete resident material binding, then reset every history.
    /// Equal material preparation retains the allocation across excitations.
    pub fn update_with_dispersion(&mut self, config: Config<'_>, dispersion: Option<&PreparedDispersion>) -> Result<(), Error> {
        if !config.lumped_elements.is_empty() && dispersion.is_some_and(|d| !d.indices.is_empty()) {
            return Err(Error::UnsupportedCombination);
        }
        if !self.same_structure(&config) {
            return Err(Error::Shape);
        }
        admit(&config)?;
        if let Some(dispersion) = dispersion {
            admit_dispersion(&config, dispersion)?;
        }
        match (&self.machine.dispersion, dispersion) {
            (Some(current), Some(next)) if current.prepared == *next => {}
            (_, next) => self.machine.dispersion = next.map(DispersionState::new),
        }
        self.config = OwnedConfig::new(&config);
        self.machine.reset();
        Ok(())
    }
}

fn same_f32(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
fn same_f64(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Structural identity used by resident updates, as the CUDA Direct defines
/// it: everything except `ca`, `cb`, `pec` and frequency values must match
/// bit for bit (observer frequency values may change; their count may not).
pub fn same_structure(a: &Config<'_>, b: &Config<'_>) -> bool {
    let (x, y) = (&a.coefficients, &b.coefficients);
    let port = match (a.port, b.port) {
        (Port::RankOne { indices, g }, Port::RankOne { indices: i, g: h }) => {
            indices == i && same_f32(g, h)
        }
        (
            Port::Uniform {
                indices,
                u,
                metric,
                zero_indices,
                reduction,
            },
            Port::Uniform {
                indices: i,
                u: v,
                metric: m,
                zero_indices: z,
                reduction: r,
            },
        ) => {
            indices == i
                && same_f64(u, v)
                && metric.to_bits() == m.to_bits()
                && zero_indices == z
                && reduction == r
        }
        (
            Port::Distributed {
                indices,
                rate,
                drive,
                voltage,
                loop_indices,
                loop_weights,
            },
            Port::Distributed {
                indices: i,
                rate: r,
                drive: d,
                voltage: v,
                loop_indices: li,
                loop_weights: lw,
            },
        ) => {
            indices == i
                && same_f64(rate, r)
                && same_f64(drive, d)
                && same_f64(voltage, v)
                && loop_indices == li
                && same_f64(loop_weights, lw)
        }
        _ => false,
    };
    let copper = match (a.copper, b.copper) {
        (None, None) => true,
        (Some(p), Some(q)) => {
            p.indices == q.indices
                && same_f64(p.alpha, q.alpha)
                && same_f64(p.beta, q.beta)
                && same_f64(p.coupling, q.coupling)
        }
        _ => false,
    };
    let observer = match (a.observer, b.observer) {
        (None, None) => true,
        (Some(p), Some(q)) => {
            p.offsets == q.offsets
                && p.indices == q.indices
                && same_f64(p.coefficients, q.coefficients)
                && p.magnetic == q.magnetic
                && p.frequencies.len() == q.frequencies.len()
        }
        _ => false,
    };
    let surface = match (a.surface, b.surface) {
        (None, None) => true,
        (Some(p), Some(q)) => {
            p.indices == q.indices && p.magnetic == q.magnetic && same_f64(p.scales, q.scales)
        }
        _ => false,
    };
    a.layout == b.layout
        && same_f32(x.widths, y.widths)
        && same_f32(x.sh, y.sh)
        && same_f32(x.ie, y.ie)
        && same_f32(x.profiles, y.profiles)
        && x.ca.len() == y.ca.len()
        && x.cb.len() == y.cb.len()
        && x.pec.len() == y.pec.len()
        && same_f64(a.pulse, b.pulse)
        && a.frequencies.len() == b.frequencies.len()
        && a.dt.to_bits() == b.dt.to_bits()
        && a.resistance.to_bits() == b.resistance.to_bits()
        && a.packed_cpml == b.packed_cpml
        && a.lumped_elements == b.lumped_elements
        && port
        && copper
        && observer
        && surface
}

#[derive(Clone)]
enum OwnedPort {
    RankOne {
        indices: Vec<usize>,
        g: Vec<f32>,
    },
    Uniform {
        indices: Vec<usize>,
        u: Vec<f64>,
        metric: f64,
        zero_indices: Vec<usize>,
        reduction: ModalReduction,
    },
    Distributed {
        indices: Vec<usize>,
        rate: Vec<f64>,
        drive: Vec<f64>,
        voltage: Vec<f64>,
        loop_indices: Vec<usize>,
        loop_weights: Vec<f64>,
    },
}

#[derive(Clone)]
struct OwnedCopper {
    indices: Vec<usize>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    coupling: Vec<f64>,
}

#[derive(Clone)]
struct OwnedObserver {
    offsets: Vec<usize>,
    indices: Vec<usize>,
    coefficients: Vec<f64>,
    magnetic: Vec<bool>,
    frequencies: Vec<f64>,
}

#[derive(Clone)]
struct OwnedSurface {
    indices: Vec<usize>,
    magnetic: Vec<bool>,
    scales: Vec<f64>,
}

/// Owned copy of every array a [`Config`] borrows; [`OwnedConfig::view`]
/// borrows it back bit for bit.
#[derive(Clone)]
pub struct OwnedConfig {
    layout: Layout,
    widths: Vec<f32>,
    sh: Vec<f32>,
    ie: Vec<f32>,
    ca: Vec<f32>,
    cb: Vec<f32>,
    profiles: Vec<f32>,
    pec: Vec<u8>,
    dt: f64,
    pulse: Vec<f64>,
    frequencies: Vec<f64>,
    resistance: f64,
    port: OwnedPort,
    copper: Option<OwnedCopper>,
    observer: Option<OwnedObserver>,
    surface: Option<OwnedSurface>,
    packed_cpml: bool,
    lumped_elements: Vec<crate::lumped_scene::PreparedElement>,
}

impl OwnedConfig {
    pub fn new(config: &Config<'_>) -> Self {
        let c = &config.coefficients;
        Self {
            layout: config.layout,
            widths: c.widths.to_vec(),
            sh: c.sh.to_vec(),
            ie: c.ie.to_vec(),
            ca: c.ca.to_vec(),
            cb: c.cb.to_vec(),
            profiles: c.profiles.to_vec(),
            pec: c.pec.to_vec(),
            dt: config.dt,
            pulse: config.pulse.to_vec(),
            frequencies: config.frequencies.to_vec(),
            resistance: config.resistance,
            port: match config.port {
                Port::RankOne { indices, g } => OwnedPort::RankOne {
                    indices: indices.to_vec(),
                    g: g.to_vec(),
                },
                Port::Uniform {
                    indices,
                    u,
                    metric,
                    zero_indices,
                    reduction,
                } => OwnedPort::Uniform {
                    indices: indices.to_vec(),
                    u: u.to_vec(),
                    metric,
                    zero_indices: zero_indices.to_vec(),
                    reduction,
                },
                Port::Distributed {
                    indices,
                    rate,
                    drive,
                    voltage,
                    loop_indices,
                    loop_weights,
                } => OwnedPort::Distributed {
                    indices: indices.to_vec(),
                    rate: rate.to_vec(),
                    drive: drive.to_vec(),
                    voltage: voltage.to_vec(),
                    loop_indices: loop_indices.to_vec(),
                    loop_weights: loop_weights.to_vec(),
                },
            },
            copper: config.copper.map(|s| OwnedCopper {
                indices: s.indices.to_vec(),
                alpha: s.alpha.to_vec(),
                beta: s.beta.to_vec(),
                coupling: s.coupling.to_vec(),
            }),
            observer: config.observer.map(|o| OwnedObserver {
                offsets: o.offsets.to_vec(),
                indices: o.indices.to_vec(),
                coefficients: o.coefficients.to_vec(),
                magnetic: o.magnetic.to_vec(),
                frequencies: o.frequencies.to_vec(),
            }),
            surface: config.surface.map(|s| OwnedSurface {
                indices: s.indices.to_vec(),
                magnetic: s.magnetic.to_vec(),
                scales: s.scales.to_vec(),
            }),
            packed_cpml: config.packed_cpml,
            lumped_elements: config.lumped_elements.to_vec(),
        }
    }

    pub fn view(&self) -> Config<'_> {
        Config {
            layout: self.layout,
            coefficients: YeeCoefficients {
                widths: &self.widths,
                sh: &self.sh,
                ie: &self.ie,
                ca: &self.ca,
                cb: &self.cb,
                profiles: &self.profiles,
                pec: &self.pec,
            },
            dt: self.dt,
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: self.resistance,
            port: match &self.port {
                OwnedPort::RankOne { indices, g } => Port::RankOne { indices, g },
                OwnedPort::Uniform {
                    indices,
                    u,
                    metric,
                    zero_indices,
                    reduction,
                } => Port::Uniform {
                    indices,
                    u,
                    metric: *metric,
                    zero_indices,
                    reduction: *reduction,
                },
                OwnedPort::Distributed {
                    indices,
                    rate,
                    drive,
                    voltage,
                    loop_indices,
                    loop_weights,
                } => Port::Distributed {
                    indices,
                    rate,
                    drive,
                    voltage,
                    loop_indices,
                    loop_weights,
                },
            },
            copper: self.copper.as_ref().map(|s| Copper {
                indices: &s.indices,
                alpha: &s.alpha,
                beta: &s.beta,
                coupling: &s.coupling,
            }),
            observer: self.observer.as_ref().map(|o| Observer {
                offsets: &o.offsets,
                indices: &o.indices,
                coefficients: &o.coefficients,
                magnetic: &o.magnetic,
                frequencies: &o.frequencies,
            }),
            surface: self.surface.as_ref().map(|s| SurfaceMonitor {
                indices: &s.indices,
                magnetic: &s.magnetic,
                scales: &s.scales,
            }),
            packed_cpml: self.packed_cpml,
            lumped_elements: &self.lumped_elements,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_plans_prove_disjoint_history_ownership() {
        for cells in [[2, 3, 4], [7, 5, 6], [9, 8, 7]] {
            let l = Layout::new(cells).unwrap();
            for pattern in 0..3 {
                let profiles = (0..l.profile_rows())
                    .flat_map(|row| {
                        let active = pattern == 0 || (pattern == 1 && row % 3 != 1);
                        [0.7, if active { -0.02 } else { 0. }, 0.9]
                    })
                    .collect::<Vec<_>>();
                let p = PackedCpml::new(&l, &profiles).unwrap();
                for electric in [true, false] {
                    let n = l.count(electric);
                    let packed_len = if electric {
                        p.electric_len
                    } else {
                        p.magnetic_len
                    };
                    for (packed, len) in [(None, 2 * n), (Some(&p), packed_len)] {
                        for partitions in [2, 3, 5, 17, n] {
                            let plan = Plan::build(&l, packed, electric, partitions, len)
                                .expect("provable partition");
                            let items: Vec<_> = plan.groups.iter().flatten().collect();
                            assert_eq!(items.first().unwrap().cells.start, 0);
                            assert_eq!(items.last().unwrap().cells.end, n);
                            assert!(items.windows(2).all(|w| w[0].cells.end == w[1].cells.start));
                            let mut owner = vec![usize::MAX; len];
                            for (k, item) in items.iter().enumerate() {
                                for t in item.cells.clone() {
                                    for term in 0..2 {
                                        if let Some(s) = slot(packed, &l, t, term, electric) {
                                            assert!(item.slots[term].contains(&s));
                                            assert_eq!(owner[s], usize::MAX);
                                            owner[s] = k;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn automatic_threads_keep_small_sweeps_sequential() {
        assert_eq!(Threads::Auto.partitions(AUTO_CELLS_PER_THREAD - 1), 1);
        assert_eq!(Threads::exact(0), None);
        assert_eq!(Threads::exact(8).unwrap().partitions(3), 3);
        assert_eq!(Threads::exact(8).unwrap().partitions(100), 8);
    }
}
