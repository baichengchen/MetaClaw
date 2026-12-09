//! One time-domain run of one tile and the executor interface.
//!
//! The host prepares a [`TileRun`]; an executor (CPU or CUDA) allocates the
//! buffers listed by [`buffers`], fills a [`TileDescriptor`] with their
//! addresses, runs the material stage once and then the E, gather and H
//! stages per step, and returns the accumulators.
use super::abi::{
    ACC_E_WORDS, ACC_G_WORDS, ACC_H_WORDS, KT_WORDS, POINTERS, TileDescriptor, flag, ptr,
};
use super::grid::{TileGrid, axis_profiles};
use super::signal::StepTable;
use crate::periodic_cell::layout::{EPS0, ETA0, MU0};

/// Complex sheet pattern on one node plane: `(re, im)` per mesh column for
/// the x and y components.
#[derive(Clone, Copy, Debug)]
pub struct Sheet<'a> {
    /// Node plane (electric) or node plane straddled by the two half planes
    /// (magnetic).
    pub k: usize,
    pub x: &'a [f64],
    pub y: &'a [f64],
}

/// Energy-decay stop rule (`None`: run every step of the table).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StopRule {
    pub min_steps: usize,
    pub check_interval: usize,
    pub decay_threshold: f64,
}

/// Inputs of one run.
#[derive(Clone, Copy, Debug)]
pub struct TileRun<'a> {
    pub grid: &'a TileGrid,
    /// `epsilon_r - 1`.
    pub chi: f64,
    /// Bulk conductivity, S/m.
    pub sigma: f64,
    /// Column height above the base plane in units of dz, per mesh column.
    pub heights_cells: &'a [f64],
    pub electric: Option<Sheet<'a>>,
    pub magnetic: Option<Sheet<'a>>,
    pub steps: &'a StepTable,
    pub stop: Option<StopRule>,
    /// Gather cells (`KT_WORDS` per column) when the top-cell DFT is wanted.
    pub gather: Option<&'a [f64]>,
}

/// Outputs of one run. Accumulators are raw DFT sums (see `abi`).
#[derive(Clone, Debug, PartialEq)]
pub struct TileRunOutput {
    pub steps: usize,
    pub decayed: bool,
    /// Last checked energy over the largest checked energy (1 without a stop rule).
    pub energy_ratio: f64,
    pub acc_e: Vec<f64>,
    pub acc_h: Vec<f64>,
    /// Empty without a gather table.
    pub acc_g: Vec<f64>,
    /// Allocation, upload and material stage.
    pub setup_seconds: f64,
    /// Time stepping including the final synchronisation.
    pub stepping_seconds: f64,
    /// Accumulator read-back.
    pub readback_seconds: f64,
}

/// Runs tiles. Implementations own their device resources.
pub trait TileExecutor {
    fn name(&self) -> &'static str;
    fn run(&mut self, run: &TileRun<'_>) -> Result<TileRunOutput, String>;
}

/// One device array: zero filled unless `data` is given.
#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub slot: usize,
    pub words: usize,
    pub data: Option<Vec<f64>>,
}

fn check_sheet(what: &str, sheet: &Sheet<'_>, grid: &TileGrid) -> Result<(), String> {
    let columns = grid.columns();
    if sheet.x.len() != 2 * columns || sheet.y.len() != 2 * columns {
        return Err(format!("{what} sheet: pattern length is not 2 per column"));
    }
    if sheet.k < grid.z.cpml + 1 || sheet.k + grid.z.cpml + 1 > grid.z.nz {
        return Err(format!("{what} sheet: plane {} is inside a CPML", sheet.k));
    }
    let (lo, hi) = grid.z.material_range();
    if sheet.k + 1 >= lo && sheet.k <= hi {
        return Err(format!(
            "{what} sheet: plane {} touches the material range",
            sheet.k
        ));
    }
    if sheet.x.iter().chain(sheet.y).any(|v| !v.is_finite()) {
        return Err(format!("{what} sheet: non-finite pattern"));
    }
    Ok(())
}

/// Validate a run against its grid. Executors call this before allocating.
pub fn validate(run: &TileRun<'_>) -> Result<(), String> {
    let g = run.grid;
    let columns = g.columns();
    if run.heights_cells.len() != columns {
        return Err("run: heights are not one per mesh column".into());
    }
    let limit = g.z.structure_cells as f64 + 1e-9;
    if run
        .heights_cells
        .iter()
        .any(|h| !h.is_finite() || *h < 0.0 || *h > limit)
    {
        return Err(format!(
            "run: a column height is outside 0..={} cells",
            g.z.structure_cells
        ));
    }
    if !(run.chi.is_finite() && run.chi >= 0.0 && run.sigma.is_finite() && run.sigma >= 0.0) {
        return Err("run: material constants out of range".into());
    }
    if let Some(sheet) = &run.electric {
        check_sheet("electric", sheet, g)?;
    }
    if let Some(sheet) = &run.magnetic {
        check_sheet("magnetic", sheet, g)?;
    }
    if run.steps.steps == 0 || run.steps.dt.to_bits() != g.dt.to_bits() {
        return Err("run: step table does not belong to this grid".into());
    }
    if let Some(stop) = &run.stop
        && (stop.check_interval == 0 || !(stop.decay_threshold > 0.0 && stop.decay_threshold < 1.0))
    {
        return Err("run: stop rule out of range".into());
    }
    if let Some(kt) = run.gather {
        if kt.len() != columns * KT_WORDS {
            return Err("run: gather table is not two cells per column".into());
        }
        let top = g.z.nz as f64;
        if kt
            .iter()
            .any(|k| !(k.is_finite() && *k >= 0.0 && *k + 1.0 <= top && k.fract() == 0.0))
        {
            return Err("run: gather cell outside the grid".into());
        }
    }
    Ok(())
}

/// Every array of a run, in a fixed order.
pub fn buffers(run: &TileRun<'_>) -> Vec<Buffer> {
    let g = run.grid;
    let columns = g.columns();
    let nzp = g.nzp();
    let field = g.field_words();
    let (lo, hi) = g.z.material_range();
    let stored = columns * (hi - lo);
    let zero = |slot: usize, words: usize| Buffer {
        slot,
        words: words.max(1),
        data: None,
    };
    let data = |slot: usize, values: Vec<f64>| Buffer {
        slot,
        words: values.len(),
        data: Some(values),
    };
    let mut out = Vec::with_capacity(POINTERS);
    for slot in [ptr::EX, ptr::EY, ptr::EZ, ptr::HX, ptr::HY, ptr::HZ] {
        out.push(zero(slot, field));
    }
    for slot in [ptr::CAX, ptr::CBX, ptr::CAY, ptr::CBY, ptr::CAZ, ptr::CBZ] {
        out.push(zero(slot, stored));
    }
    for (base, cells, len, pml, d) in [
        (ptr::AXIS_X, g.nx, g.nx, g.px, g.dx),
        (ptr::AXIS_Y, g.ny, g.ny, g.py, g.dy),
        (ptr::AXIS_Z, g.z.nz, nzp, g.z.cpml, g.dz),
    ] {
        for (offset, values) in axis_profiles(cells, len, pml, d, g.dt)
            .into_iter()
            .enumerate()
        {
            out.push(data(base + offset, values));
        }
    }
    let psi_x = 2 * g.px * g.ny * nzp;
    let psi_y = g.nx * 2 * g.py * nzp;
    let psi_z = columns * 2 * g.z.cpml;
    for (slot, words) in [
        (ptr::PSI_EX_Y, psi_y),
        (ptr::PSI_EX_Z, psi_z),
        (ptr::PSI_EY_Z, psi_z),
        (ptr::PSI_EY_X, psi_x),
        (ptr::PSI_EZ_X, psi_x),
        (ptr::PSI_EZ_Y, psi_y),
        (ptr::PSI_HX_Y, psi_y),
        (ptr::PSI_HX_Z, psi_z),
        (ptr::PSI_HY_Z, psi_z),
        (ptr::PSI_HY_X, psi_x),
        (ptr::PSI_HZ_X, psi_x),
        (ptr::PSI_HZ_Y, psi_y),
    ] {
        out.push(zero(slot, words));
    }
    match &run.electric {
        Some(sheet) => {
            out.push(data(ptr::JX, sheet.x.to_vec()));
            out.push(data(ptr::JY, sheet.y.to_vec()));
        }
        None => {
            out.push(zero(ptr::JX, 1));
            out.push(zero(ptr::JY, 1));
        }
    }
    match &run.magnetic {
        Some(sheet) => {
            out.push(data(ptr::MX, sheet.x.to_vec()));
            out.push(data(ptr::MY, sheet.y.to_vec()));
        }
        None => {
            out.push(zero(ptr::MX, 1));
            out.push(zero(ptr::MY, 1));
        }
    }
    out.push(data(ptr::STEPS, run.steps.words.clone()));
    out.push(zero(ptr::ACC_E, columns * ACC_E_WORDS));
    out.push(zero(ptr::ACC_H, columns * ACC_H_WORDS));
    match run.gather {
        Some(kt) => {
            out.push(data(ptr::KT, kt.to_vec()));
            out.push(zero(ptr::ACC_G, columns * ACC_G_WORDS));
        }
        None => {
            out.push(zero(ptr::KT, 1));
            out.push(zero(ptr::ACC_G, 1));
        }
    }
    out.push(zero(ptr::ENERGY, columns));
    out.push(data(ptr::HEIGHT, run.heights_cells.to_vec()));
    out
}

/// Descriptor of a run whose buffers live at `pointers` (by slot).
pub fn descriptor(run: &TileRun<'_>, pointers: &[u64; POINTERS]) -> TileDescriptor {
    let g = run.grid;
    let (lo, hi) = g.z.material_range();
    let mut flags = 0;
    if g.px > 0 {
        flags |= flag::WALL_X;
    }
    if g.py > 0 {
        flags |= flag::WALL_Y;
    }
    if run.electric.is_some() {
        flags |= flag::ELECTRIC;
    }
    if run.magnetic.is_some() {
        flags |= flag::MAGNETIC;
    }
    TileDescriptor {
        nx: g.nx as u64,
        ny: g.ny as u64,
        nz: g.z.nz as u64,
        flags,
        mat_lo: lo as u64,
        mat_hi: hi as u64,
        px: g.px as u64,
        py: g.py as u64,
        pz: g.z.cpml as u64,
        k_je: run.electric.map_or(0, |s| s.k) as u64,
        k_m: run.magnetic.map_or(0, |s| s.k) as u64,
        k_exit: g.z.k_exit as u64,
        k_base: g.z.k_base as u64,
        dth: g.dt / MU0,
        cb0: g.dt / EPS0,
        idx: 1.0 / g.dx,
        idy: 1.0 / g.dy,
        idz: 1.0 / g.dz,
        dt: g.dt,
        eps0: EPS0,
        chi: run.chi,
        sigma: run.sigma,
        eta0_sq: ETA0 * ETA0,
        ptr: *pointers,
    }
}

/// Stage sizes of a run: threads of the material, field and column stages.
pub fn stage_counts(run: &TileRun<'_>) -> (usize, usize, usize) {
    let g = run.grid;
    let (lo, hi) = g.z.material_range();
    (g.columns() * (hi - lo), g.field_words(), g.columns())
}

/// Shared stop-rule bookkeeping for executors.
#[derive(Clone, Copy, Debug, Default)]
pub struct Decay {
    pub largest: f64,
    pub ratio: f64,
}

impl Decay {
    pub fn new() -> Self {
        Self {
            largest: 0.0,
            ratio: 1.0,
        }
    }

    /// Record an energy sample taken after `step` steps; `Ok(true)` stops the run.
    pub fn check(&mut self, rule: &StopRule, step: usize, energy: f64) -> Result<bool, String> {
        if !energy.is_finite() {
            return Err(format!("field energy became non-finite at step {step}"));
        }
        self.largest = self.largest.max(energy);
        self.ratio = if self.largest > 0.0 {
            energy / self.largest
        } else {
            0.0
        };
        Ok(step >= rule.min_steps && energy <= rule.decay_threshold * self.largest)
    }
}
