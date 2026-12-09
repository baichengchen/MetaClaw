//! A pass over an aperture: tiling, per-tile forward and adjoint solves,
//! overlap-add of the cell contributions and of the height gradient.
use super::exec::{StopRule, TileExecutor, TileRunOutput};
use super::field::{Incident, Polarization, TargetCell};
use super::grid::ZLayout;
use super::material::Material;
use super::signal::{Pulse, StepTable, gather_stride};
use super::tile::{
    AxisGlobal, AxisTile, MeshSpec, Normalization, RunSetup, TileProblem, adjoint, forward,
    reference,
};
use rustfft::num_complex::Complex64;
use std::collections::HashMap;

/// The whole height field with its per-cell target waves.
#[derive(Clone, Debug, PartialEq)]
pub struct Aperture {
    pub x: AxisGlobal,
    pub y: AxisGlobal,
    pub pitch_m: f64,
    /// Column height of cell `ix + cells_x * iy`, metres.
    pub heights_m: Vec<f64>,
    pub targets: Vec<TargetCell>,
}

impl Aperture {
    pub fn cells(&self) -> usize {
        self.x.cells * self.y.cells
    }

    pub fn admit(&self) -> Result<(), String> {
        if self.x.cells == 0 || self.y.cells == 0 {
            return Err("lattice: empty aperture".into());
        }
        if !(self.pitch_m.is_finite() && self.pitch_m > 0.0) {
            return Err("lattice.pitch_m: must be positive and finite".into());
        }
        if self.heights_m.len() != self.cells() || self.targets.len() != self.cells() {
            return Err("lattice: heights and targets must have one entry per cell".into());
        }
        if self.heights_m.iter().any(|h| !(h.is_finite() && *h >= 0.0)) {
            return Err("heights: negative or non-finite value".into());
        }
        self.targets.iter().try_for_each(TargetCell::admit)
    }

    /// Lattice cell of an unwrapped cell pair.
    pub fn resolve(&self, gx: i64, gy: i64) -> Option<usize> {
        Some(self.x.resolve(gx)? + self.x.cells * self.y.resolve(gy)?)
    }
}

/// Tiling of one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisTiling {
    /// Largest core size in cells; cores are balanced to within one cell.
    pub core_cells: usize,
    /// `false` on a periodic axis whose core covers it: one periodic tile.
    pub absorbing: bool,
}

/// Tiling of the aperture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    pub x: AxisTiling,
    pub y: AxisTiling,
    /// Cells between a core edge and the PML.
    pub margin_cells: usize,
    /// Cross-fade width in cells (at most twice the margin).
    pub taper_cells: usize,
    /// PML thickness in unit cells.
    pub pml_cells: usize,
}

/// Tiles along one axis.
pub fn axis_tiles(
    name: &str,
    global: &AxisGlobal,
    tiling: &AxisTiling,
    margin: usize,
    taper: usize,
    pml: usize,
) -> Result<Vec<AxisTile>, String> {
    let n = global.cells;
    if tiling.core_cells == 0 {
        return Err(format!("tiling.{name}.core_cells: must be positive"));
    }
    if !tiling.absorbing {
        if !(global.periodic && tiling.core_cells >= n) {
            return Err(format!(
                "tiling.{name}: a non-absorbing tile needs a periodic axis covered by one core"
            ));
        }
        return Ok(vec![AxisTile::periodic(n)]);
    }
    if pml == 0 {
        return Err("tiling.pml_cells: absorbing tiles need a PML".into());
    }
    if taper > 2 * margin {
        return Err("tiling.taper_cells: must not exceed twice the margin".into());
    }
    let count = n.div_ceil(tiling.core_cells);
    let smallest = n / count;
    if taper > smallest && (count > 1 || global.periodic) {
        return Err(format!(
            "tiling.taper_cells: {taper} exceeds the smallest {name} core of {smallest} cells"
        ));
    }
    let mut out = Vec::with_capacity(count);
    for t in 0..count {
        let lo = (t * n / count) as i64;
        let hi = ((t + 1) * n / count) as i64;
        out.push(AxisTile {
            start: lo - (margin + pml) as i64,
            cells: (hi - lo) as usize + 2 * (margin + pml),
            pml_cells: pml,
            core: (lo, hi),
            taper: taper as f64,
            open_low: !global.periodic && t == 0,
            open_high: !global.periodic && t + 1 == count,
        });
    }
    Ok(out)
}

/// Inputs of a pass.
#[derive(Clone, Debug)]
pub struct PassSetup {
    pub aperture: Aperture,
    pub material: Material,
    pub frequency_hz: f64,
    pub mesh: MeshSpec,
    pub z: ZLayout,
    pub incident: Incident,
    pub polarizations: Vec<Polarization>,
    pub pulse: Pulse,
    pub max_time_s: f64,
    /// `(min_time_s, check_interval_steps, decay_threshold)`.
    pub stop: Option<(f64, usize, f64)>,
    pub tiling: Tiling,
    pub adjoint: bool,
    /// 0: derive the gather stride from the pulse band.
    pub gather_stride: usize,
}

/// Timing and identity of one run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunStats {
    pub steps: usize,
    pub decayed: bool,
    pub energy_ratio: f64,
    pub setup_seconds: f64,
    pub stepping_seconds: f64,
    pub readback_seconds: f64,
}

impl RunStats {
    fn of(out: &TileRunOutput) -> Self {
        Self {
            steps: out.steps,
            decayed: out.decayed,
            energy_ratio: out.energy_ratio,
            setup_seconds: out.setup_seconds,
            stepping_seconds: out.stepping_seconds,
            readback_seconds: out.readback_seconds,
        }
    }
}

/// Result of one tile and polarisation.
#[derive(Clone, Debug, PartialEq)]
pub struct TileSolution {
    /// Per tile cell.
    pub contributions: Vec<Complex64>,
    /// `sum weight * contribution` over the tile.
    pub s: Complex64,
    /// `dS/dh` per tile cell, `(grow, shrink)`.
    pub gradient: Option<(Vec<Complex64>, Vec<Complex64>)>,
    pub forward: RunStats,
    pub adjoint: Option<RunStats>,
    pub normalization: Normalization,
}

/// Vacuum references by step count.
pub struct References<'a> {
    pub exec: &'a mut dyn TileExecutor,
    pub mesh: MeshSpec,
    pub z: ZLayout,
    cache: HashMap<usize, Normalization>,
}

impl<'a> References<'a> {
    pub fn new(exec: &'a mut dyn TileExecutor, mesh: MeshSpec, z: ZLayout) -> Self {
        Self {
            exec,
            mesh,
            z,
            cache: HashMap::new(),
        }
    }

    pub fn get(&mut self, setup: &RunSetup<'_>, steps: usize) -> Result<Normalization, String> {
        if let Some(n) = self.cache.get(&steps) {
            return Ok(*n);
        }
        let n = reference(self.exec, &self.mesh, &self.z, setup, steps)?;
        self.cache.insert(steps, n);
        Ok(n)
    }
}

/// Forward (and adjoint) solve of one tile for one polarisation.
/// `targets` and `weights` have one entry per tile cell.
#[allow(clippy::too_many_arguments)]
pub fn solve_tile(
    exec: &mut dyn TileExecutor,
    references: &mut References<'_>,
    problem: &TileProblem,
    incident: &Incident,
    pol: Polarization,
    setup: &RunSetup<'_>,
    targets: &[Option<TargetCell>],
    weights: &[Complex64],
    want_adjoint: bool,
) -> Result<TileSolution, String> {
    let cells = problem.x.cells * problem.y.cells;
    if targets.len() != cells || weights.len() != cells {
        return Err("solve_tile: targets and weights must have one entry per tile cell".into());
    }
    let fwd = forward(exec, problem, incident, pol, setup, want_adjoint)?;
    let norm = references.get(setup, fwd.steps)?;
    let contributions =
        problem.contributions(targets, pol, setup.k0, &norm, &fwd.acc_e, &fwd.acc_h);
    let s = contributions
        .iter()
        .zip(weights)
        .map(|(c, w)| c * w)
        .sum::<Complex64>();
    let mut solution = TileSolution {
        contributions,
        s,
        gradient: None,
        forward: RunStats::of(&fwd),
        adjoint: None,
        normalization: norm,
    };
    if want_adjoint {
        let functional = problem.functional(targets, weights, pol, setup.k0, &norm);
        let zero = Complex64::new(0.0, 0.0);
        match functional.adjoint_sheets(setup.table) {
            Some(sheets) => {
                let adj = adjoint(exec, problem, &sheets, setup)?;
                solution.gradient = Some(problem.gradient(
                    &fwd.acc_g,
                    &adj.acc_g,
                    &sheets,
                    setup.table,
                    setup.chi,
                    setup.sigma,
                ));
                solution.adjoint = Some(RunStats::of(&adj));
            }
            None => solution.gradient = Some((vec![zero; cells], vec![zero; cells])),
        }
    }
    Ok(solution)
}

/// One tile of a pass.
#[derive(Clone, Debug, PartialEq)]
pub struct TileRecord {
    pub index: usize,
    pub tx: usize,
    pub ty: usize,
    pub core_x: (i64, i64),
    pub core_y: (i64, i64),
    pub mesh: [usize; 3],
    pub yee_cells: u64,
    /// One entry per polarisation.
    pub s: Vec<Complex64>,
    pub forward: Vec<RunStats>,
    pub adjoint: Vec<Option<RunStats>>,
    pub seconds: f64,
}

/// Accumulated outputs of the selected tiles.
#[derive(Clone, Debug, PartialEq)]
pub struct PassResult {
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub steps: usize,
    pub dt: f64,
    pub gather_stride: usize,
    /// `[polarisation][cell]`: overlap-added cell contributions.
    pub cells: Vec<Vec<Complex64>>,
    /// `[polarisation]`: `sum weight exp(-j phase) contribution`.
    pub s: Vec<Complex64>,
    /// `[polarisation][cell]`: `dS/dh` for growing and for shrinking columns.
    pub gradient_up: Vec<Vec<Complex64>>,
    pub gradient_down: Vec<Vec<Complex64>>,
    /// `sum weight |E_inc| sqrt(cos(theta_i) cos(theta_t))` over all cells.
    pub ideal_sum: f64,
    pub tiles: Vec<TileRecord>,
    pub normalization: Option<Normalization>,
}

/// Tiles of a pass along x and y; tile `t` is `(t % nx_tiles, t / nx_tiles)`.
pub fn tiles(setup: &PassSetup) -> Result<(Vec<AxisTile>, Vec<AxisTile>), String> {
    let t = &setup.tiling;
    Ok((
        axis_tiles(
            "x",
            &setup.aperture.x,
            &t.x,
            t.margin_cells,
            t.taper_cells,
            t.pml_cells,
        )?,
        axis_tiles(
            "y",
            &setup.aperture.y,
            &t.y,
            t.margin_cells,
            t.taper_cells,
            t.pml_cells,
        )?,
    ))
}

/// Largest admitted column height for the pass's z layout.
pub fn height_limit(setup: &PassSetup) -> f64 {
    (setup.z.structure_cells - 1) as f64 * setup.mesh.dz_m
}

/// `sum weight |E_inc| sqrt(cos(theta_i) cos(theta_t))`: the coherent sum of
/// an ideal lens that sends all incident power into the target waves.
pub fn ideal_sum(setup: &PassSetup) -> f64 {
    let a = &setup.aperture;
    let k0 = 2.0 * std::f64::consts::PI * setup.frequency_hz / crate::periodic_cell::layout::C0;
    let mut total = 0.0;
    for iy in 0..a.y.cells {
        for ix in 0..a.x.cells {
            let t = &a.targets[ix + a.x.cells * iy];
            let r = [
                (ix as f64 + 0.5) * a.pitch_m,
                (iy as f64 + 0.5) * a.pitch_m,
                0.0,
            ];
            let s = setup.incident.sample(k0, Polarization::X, r);
            let cos_t = (1.0 - t.sx * t.sx - t.sy * t.sy).sqrt();
            total += t.weight * s.amplitude * (s.direction[2] * cos_t).sqrt();
        }
    }
    total
}

/// Run the selected tiles (`None`: all).
pub fn run_pass(
    setup: &PassSetup,
    selection: Option<&[usize]>,
    exec: &mut dyn TileExecutor,
    reference_exec: &mut dyn TileExecutor,
    progress: &mut dyn FnMut(&str),
) -> Result<PassResult, String> {
    let a = &setup.aperture;
    a.admit()?;
    setup.incident.admit()?;
    setup.pulse.admit(setup.frequency_hz)?;
    if setup.polarizations.is_empty() {
        return Err("source.polarizations: need at least one".into());
    }
    let limit = height_limit(setup) + 1e-12;
    if a.heights_m.iter().any(|h| *h > limit) {
        return Err(format!(
            "heights: a column exceeds domain.structure_height_m ({limit:e} m)"
        ));
    }
    let (xs, ys) = tiles(setup)?;
    let total = xs.len() * ys.len();
    let all: Vec<usize> = (0..total).collect();
    let selected = selection.unwrap_or(&all);
    if let Some(bad) = selected.iter().find(|t| **t >= total) {
        return Err(format!("tiles: index {bad} is outside 0..{total}"));
    }
    // Every tile shares the lateral steps and dz, hence the time step.
    let probe = TileProblem::new(
        AxisTile::periodic(1),
        AxisTile::periodic(1),
        &setup.mesh,
        &setup.z,
        &|_, _| 0.0,
    )?;
    let dt = probe.grid.dt;
    let steps = (setup.max_time_s / dt).ceil();
    if !(steps.is_finite() && (1.0..=1.0e8).contains(&steps)) {
        return Err("time.max_time_s: out of range".into());
    }
    let steps = steps as usize;
    let stride = if setup.gather_stride == 0 {
        gather_stride(&setup.pulse, setup.frequency_hz, dt)
    } else {
        setup.gather_stride
    };
    let table = StepTable::new(&setup.pulse, setup.frequency_hz, dt, steps, stride);
    let run = RunSetup {
        chi: setup.material.epsilon_r - 1.0,
        sigma: setup.material.conductivity(setup.frequency_hz),
        k0: 2.0 * std::f64::consts::PI * setup.frequency_hz / crate::periodic_cell::layout::C0,
        table: &table,
        stop: setup.stop.map(|(min_time, interval, threshold)| StopRule {
            min_steps: (min_time / dt).ceil() as usize,
            check_interval: interval,
            decay_threshold: threshold,
        }),
    };
    let mut references = References::new(reference_exec, setup.mesh, setup.z.clone());
    let pols = setup.polarizations.len();
    let zero = Complex64::new(0.0, 0.0);
    let mut result = PassResult {
        tiles_x: xs.len(),
        tiles_y: ys.len(),
        steps,
        dt,
        gather_stride: stride,
        cells: vec![vec![zero; a.cells()]; pols],
        s: vec![zero; pols],
        gradient_up: vec![vec![zero; if setup.adjoint { a.cells() } else { 0 }]; pols],
        gradient_down: vec![vec![zero; if setup.adjoint { a.cells() } else { 0 }]; pols],
        ideal_sum: ideal_sum(setup),
        tiles: Vec::with_capacity(selected.len()),
        normalization: None,
    };
    let height = |gx: i64, gy: i64| a.resolve(gx, gy).map_or(0.0, |g| a.heights_m[g]);
    for (done, &index) in selected.iter().enumerate() {
        let started = std::time::Instant::now();
        let (tx, ty) = (index % xs.len(), index / xs.len());
        let problem = TileProblem::new(xs[tx], ys[ty], &setup.mesh, &setup.z, &height)?;
        let cells = problem.x.cells * problem.y.cells;
        let mut map = vec![None; cells];
        let mut targets = vec![None; cells];
        let mut weights = vec![zero; cells];
        for ly in 0..problem.y.cells {
            for lx in 0..problem.x.cells {
                if !problem.interior(lx, ly) {
                    continue;
                }
                let cell = lx + problem.x.cells * ly;
                if let Some(g) = a.resolve(problem.x.start + lx as i64, problem.y.start + ly as i64)
                {
                    let t = a.targets[g];
                    map[cell] = Some(g);
                    targets[cell] = Some(t);
                    weights[cell] = Complex64::from_polar(t.weight, -t.phase_rad);
                }
            }
        }
        let mut record = TileRecord {
            index,
            tx,
            ty,
            core_x: problem.x.core,
            core_y: problem.y.core,
            mesh: [problem.grid.nx, problem.grid.ny, problem.grid.z.nz],
            yee_cells: problem.grid.yee_cells(),
            s: Vec::with_capacity(pols),
            forward: Vec::with_capacity(pols),
            adjoint: Vec::with_capacity(pols),
            seconds: 0.0,
        };
        for (p, &pol) in setup.polarizations.iter().enumerate() {
            let solution = solve_tile(
                exec,
                &mut references,
                &problem,
                &setup.incident,
                pol,
                &run,
                &targets,
                &weights,
                setup.adjoint,
            )?;
            for (cell, g) in map.iter().enumerate() {
                if let Some(g) = *g {
                    result.cells[p][g] += solution.contributions[cell];
                    if let Some((up, down)) = &solution.gradient {
                        result.gradient_up[p][g] += up[cell];
                        result.gradient_down[p][g] += down[cell];
                    }
                }
            }
            result.s[p] += solution.s;
            result.normalization = Some(solution.normalization);
            record.s.push(solution.s);
            record.forward.push(solution.forward);
            record.adjoint.push(solution.adjoint);
        }
        record.seconds = started.elapsed().as_secs_f64();
        progress(&format!(
            "aperture-tiles tile {index} ({}/{}) mesh {}x{}x{} wall={:.1} s",
            done + 1,
            selected.len(),
            record.mesh[0],
            record.mesh[1],
            record.mesh[2],
            record.seconds
        ));
        result.tiles.push(record);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cores_are_balanced_and_cover_the_axis() {
        let global = AxisGlobal {
            cells: 1732,
            periodic: true,
        };
        let tiling = AxisTiling {
            core_cells: 64,
            absorbing: true,
        };
        let tiles = axis_tiles("x", &global, &tiling, 16, 16, 4).unwrap();
        assert_eq!(tiles.len(), 28);
        assert_eq!(tiles[0].core.0, 0);
        assert_eq!(tiles[27].core.1, 1732);
        for pair in tiles.windows(2) {
            assert_eq!(pair[0].core.1, pair[1].core.0);
        }
        assert!(tiles.iter().all(|t| {
            let core = t.core.1 - t.core.0;
            (61..=62).contains(&core) && t.cells as i64 == core + 40 && !t.open_low
        }));
        // The windows of a periodic tiling add up to one across the wrap.
        for n in 0..400 {
            let x = n as f64 * 0.37;
            let total: f64 = tiles
                .iter()
                .map(|t| t.window(x) + t.window(x + 1732.0) + t.window(x - 1732.0))
                .sum();
            assert!((total - 1.0).abs() < 1e-13);
        }
    }

    #[test]
    fn single_periodic_tile_and_open_rims() {
        let periodic = AxisGlobal {
            cells: 12,
            periodic: true,
        };
        let whole = AxisTiling {
            core_cells: 12,
            absorbing: false,
        };
        assert_eq!(
            axis_tiles("y", &periodic, &whole, 16, 16, 4).unwrap(),
            vec![AxisTile::periodic(12)]
        );
        let open = AxisGlobal {
            cells: 100,
            periodic: false,
        };
        assert!(axis_tiles("y", &open, &whole, 16, 16, 4).is_err());
        let tiling = AxisTiling {
            core_cells: 40,
            absorbing: true,
        };
        let tiles = axis_tiles("x", &open, &tiling, 16, 16, 4).unwrap();
        assert_eq!(tiles.len(), 3);
        assert!(tiles[0].open_low && !tiles[0].open_high && tiles[2].open_high);
        for n in 0..=1000 {
            let x = n as f64 * 0.1;
            let total: f64 = tiles.iter().map(|t| t.window(x)).sum();
            assert!((total - 1.0).abs() < 1e-13, "{x}");
        }
        assert!(axis_tiles("x", &open, &tiling, 4, 16, 4).is_err());
        assert!(axis_tiles("x", &open, &tiling, 16, 16, 0).is_err());
    }
}
