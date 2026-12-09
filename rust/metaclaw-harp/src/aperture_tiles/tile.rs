//! One tile: lateral layout and windows, mesh columns, incident sheet,
//! far-field functional with its adjoint sheets, and the height gradient.
//!
//! Along an absorbing axis a tile is `[PML][margin][core][margin][PML]` unit
//! cells. Its illumination window is 1 on the core and cross-fades with the
//! neighbouring tiles' windows over `taper` cells centred on the core
//! boundaries, so the windows of all tiles add up to 1 and the fields of all
//! tiles add up to the field of the whole aperture (up to what leaves a tile
//! through its margins). Columns inside the PML repeat the nearest interior
//! column, so the material does not vary along the PML normal.
use super::abi::{ACC_E_WORDS, ACC_G_WORDS, ACC_H_WORDS, CELL_EDGES, KT_WORDS};
use super::exec::{Sheet, StopRule, TileExecutor, TileRun, TileRunOutput};
use super::field::{Incident, Polarization, TargetCell, transverse};
use super::grid::{TileGrid, ZLayout};
use super::signal::StepTable;
use crate::periodic_cell::layout::{EPS0, ETA0};
use rustfft::num_complex::Complex64;

/// A global lattice axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisGlobal {
    pub cells: usize,
    pub periodic: bool,
}

impl AxisGlobal {
    /// Lattice cell of unwrapped cell `g`, or `None` outside an open axis.
    pub fn resolve(&self, g: i64) -> Option<usize> {
        let n = self.cells as i64;
        if self.periodic {
            Some(g.rem_euclid(n) as usize)
        } else if (0..n).contains(&g) {
            Some(g as usize)
        } else {
            None
        }
    }
}

/// One tile along one axis, in unit cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisTile {
    /// Unwrapped global cell of local cell 0.
    pub start: i64,
    /// Local cells, PML included.
    pub cells: usize,
    /// PML cells on each side; 0 makes the tile periodic along this axis.
    pub pml_cells: usize,
    /// Unwrapped global core range `[lo, hi)`.
    pub core: (i64, i64),
    /// Cross-fade width in cells.
    pub taper: f64,
    /// The low (high) core boundary is an open rim of the aperture: the
    /// window is 1 up to the rim and falls to 0 over `taper / 2` outside it.
    pub open_low: bool,
    pub open_high: bool,
}

fn smooth(u: f64) -> f64 {
    let s = (0.5 * std::f64::consts::PI * u.clamp(0.0, 1.0)).sin();
    s * s
}

fn step(x: f64, boundary: f64) -> f64 {
    if x < boundary {
        0.0
    } else if x > boundary {
        1.0
    } else {
        0.5
    }
}

impl AxisTile {
    /// A tile that is the whole periodic axis.
    pub fn periodic(cells: usize) -> Self {
        Self {
            start: 0,
            cells,
            pml_cells: 0,
            core: (0, cells as i64),
            taper: 0.0,
            open_low: false,
            open_high: false,
        }
    }

    /// Illumination window at unwrapped global coordinate `x` (cells).
    pub fn window(&self, x: f64) -> f64 {
        if self.pml_cells == 0 {
            return 1.0;
        }
        let (lo, hi) = (self.core.0 as f64, self.core.1 as f64);
        let rise = if self.taper <= 0.0 {
            if self.open_low {
                f64::from(x >= lo)
            } else {
                step(x, lo)
            }
        } else if self.open_low {
            smooth((x - lo) / (0.5 * self.taper) + 1.0)
        } else {
            smooth((x - lo) / self.taper + 0.5)
        };
        let fall = if self.taper <= 0.0 {
            if self.open_high {
                f64::from(x <= hi)
            } else {
                1.0 - step(x, hi)
            }
        } else if self.open_high {
            1.0 - smooth((x - hi) / (0.5 * self.taper))
        } else {
            1.0 - smooth((x - hi) / self.taper + 0.5)
        };
        rise * fall
    }

    /// Whether local cell `l` is outside the PML.
    pub fn interior(&self, l: usize) -> bool {
        l >= self.pml_cells && l + self.pml_cells < self.cells
    }

    /// Unwrapped global cell whose height local cell `l` carries.
    pub fn height_cell(&self, l: usize) -> i64 {
        let l = if self.pml_cells == 0 {
            l
        } else {
            l.clamp(self.pml_cells, self.cells - self.pml_cells - 1)
        };
        self.start + l as i64
    }
}

/// Lateral mesh and time-step inputs common to every tile of a pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshSpec {
    pub pitch_m: f64,
    pub per_pitch_x: usize,
    pub per_pitch_y: usize,
    pub dz_m: f64,
    pub cfl: f64,
}

/// Phasor normalisation from the one-column vacuum reference: physical
/// `E = nu_e * raw`, `eta0 H = nu_h * raw`, for a unit incident wave with
/// zero phase on the base plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Normalization {
    pub nu_e: Complex64,
    pub nu_h: Complex64,
    /// Raw reference phasors on the exit plane.
    pub e_ref: Complex64,
    pub h_ref: Complex64,
    pub steps: usize,
}

/// A tile ready to run.
#[derive(Clone, Debug, PartialEq)]
pub struct TileProblem {
    pub x: AxisTile,
    pub y: AxisTile,
    pub mesh: MeshSpec,
    pub grid: TileGrid,
    /// Height per tile cell (`lx + cells_x * ly`), metres.
    pub cell_heights_m: Vec<f64>,
    /// Height per mesh column in units of dz.
    pub heights_cells: Vec<f64>,
    /// Gather cells per mesh column.
    pub kt: Vec<f64>,
}

/// Coefficients of the linear functional `S = sum a.E + b.H` on the raw
/// exit-plane accumulators (`H` the mean of the two half planes).
#[derive(Clone, Debug, PartialEq)]
pub struct Functional {
    pub ax: Vec<Complex64>,
    pub ay: Vec<Complex64>,
    pub bx: Vec<Complex64>,
    pub by: Vec<Complex64>,
}

/// Sheets of the adjoint run and the scale that turns the product of the
/// forward and adjoint gather sums into `dS/dh`.
#[derive(Clone, Debug, PartialEq)]
pub struct AdjointSheets {
    pub jx: Vec<f64>,
    pub jy: Vec<f64>,
    pub mx: Vec<f64>,
    pub my: Vec<f64>,
    /// `max |a|` used to normalise the patterns.
    pub scale: f64,
}

fn interleave(values: &[Complex64], factor: Complex64) -> Vec<f64> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        let w = v * factor;
        out.push(w.re);
        out.push(w.im);
    }
    out
}

fn pair(words: &[f64], at: usize) -> Complex64 {
    Complex64::new(words[at], words[at + 1])
}

/// Raw exit-plane phasors of one mesh column: Ex, Ey, Hx, Hy.
pub fn exit_phasors(acc_e: &[f64], acc_h: &[f64], col: usize) -> [Complex64; 4] {
    let e = col * ACC_E_WORDS;
    let h = col * ACC_H_WORDS;
    [
        pair(acc_e, e),
        pair(acc_e, e + 2),
        (pair(acc_h, h) + pair(acc_h, h + 4)) * 0.5,
        (pair(acc_h, h + 2) + pair(acc_h, h + 6)) * 0.5,
    ]
}

impl TileProblem {
    /// Build the tile. `height(gx, gy)` gives the column height (m) of an
    /// unwrapped global cell (0 outside an open aperture).
    pub fn new(
        x: AxisTile,
        y: AxisTile,
        mesh: &MeshSpec,
        z: &ZLayout,
        height: &dyn Fn(i64, i64) -> f64,
    ) -> Result<Self, String> {
        let (mx, my) = (mesh.per_pitch_x, mesh.per_pitch_y);
        if mx == 0 || my == 0 || x.cells == 0 || y.cells == 0 {
            return Err("tile: empty mesh".into());
        }
        for (name, axis) in [("x", &x), ("y", &y)] {
            if axis.pml_cells > 0 && axis.cells < 2 * axis.pml_cells + 1 {
                return Err(format!("tile: {name} extent is smaller than its PML"));
            }
        }
        let grid = TileGrid::new(
            x.cells * mx,
            y.cells * my,
            mesh.pitch_m / mx as f64,
            mesh.pitch_m / my as f64,
            mesh.dz_m,
            mesh.cfl,
            x.pml_cells * mx,
            y.pml_cells * my,
            z.clone(),
        )?;
        let mut cell_heights_m = vec![0.0; x.cells * y.cells];
        for ly in 0..y.cells {
            for lx in 0..x.cells {
                let h = height(x.height_cell(lx), y.height_cell(ly));
                if !(h.is_finite() && h >= 0.0) {
                    return Err("tile: a column height is negative or non-finite".into());
                }
                cell_heights_m[lx + x.cells * ly] = h;
            }
        }
        let limit = z.structure_cells as f64 + 1e-9;
        let columns = grid.columns();
        let mut heights_cells = vec![0.0; columns];
        let mut kt = vec![0.0; columns * KT_WORDS];
        for i in 0..grid.nx {
            for j in 0..grid.ny {
                let col = i * grid.ny + j;
                let q = cell_heights_m[i / mx + x.cells * (j / my)] / mesh.dz_m;
                if q > limit {
                    return Err(format!(
                        "tile: a column of {q:.3} cells exceeds the structure range of {} cells",
                        z.structure_cells
                    ));
                }
                heights_cells[col] = q;
                // Cell that gains material when the column grows, and the
                // cell that loses material when it shrinks (the same cell
                // unless the top sits on a cell face).
                let grow = (q + 1e-9).floor();
                let on_face = q - grow < 1e-9;
                let shrink = if on_face && grow >= 1.0 {
                    grow - 1.0
                } else {
                    grow
                };
                kt[col * KT_WORDS] = z.k_base as f64 + grow;
                kt[col * KT_WORDS + 1] = z.k_base as f64 + shrink;
            }
        }
        Ok(Self {
            x,
            y,
            mesh: *mesh,
            grid,
            cell_heights_m,
            heights_cells,
            kt,
        })
    }

    /// Whether tile cell `(lx, ly)` is outside the PML on both axes.
    pub fn interior(&self, lx: usize, ly: usize) -> bool {
        self.x.interior(lx) && self.y.interior(ly)
    }

    /// Height of the sheet plane relative to the base plane (negative).
    fn sheet_z(&self) -> f64 {
        (self.grid.z.k_source as f64 - self.grid.z.k_base as f64) * self.grid.dz
    }

    /// Windowed electric sheet that launches `incident`: `(jx, jy)` as
    /// `(re, im)` per mesh column, in units where a uniform `jx = 1` launches
    /// the unit normal-incidence x-polarised wave of the reference.
    pub fn source_sheet(
        &self,
        incident: &Incident,
        pol: Polarization,
        k0: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let g = &self.grid;
        let (mx, my) = (self.mesh.per_pitch_x as f64, self.mesh.per_pitch_y as f64);
        let z = self.sheet_z();
        let back = Complex64::from_polar(1.0, k0 * z);
        let mut jx = vec![0.0; 2 * g.columns()];
        let mut jy = vec![0.0; 2 * g.columns()];
        let (ox, oy) = (self.x.start as f64 * mx, self.y.start as f64 * my);
        for i in 0..g.nx {
            for j in 0..g.ny {
                let col = i * g.ny + j;
                // Ex node.
                let (u, v) = (ox + i as f64 + 0.5, oy + j as f64);
                let w = self.x.window(u / mx) * self.y.window(v / my);
                if w != 0.0 {
                    let s = incident.sample(k0, pol, [u * g.dx, v * g.dy, z]);
                    let value = s.eta_h[1] * back * w;
                    jx[2 * col] = value.re;
                    jx[2 * col + 1] = value.im;
                }
                // Ey node.
                let (u, v) = (ox + i as f64, oy + j as f64 + 0.5);
                let w = self.x.window(u / mx) * self.y.window(v / my);
                if w != 0.0 {
                    let s = incident.sample(k0, pol, [u * g.dx, v * g.dy, z]);
                    let value = -s.eta_h[0] * back * w;
                    jy[2 * col] = value.re;
                    jy[2 * col + 1] = value.im;
                }
            }
        }
        (jx, jy)
    }

    /// Visit the exit-plane nodes of tile cell `(lx, ly)`: `(is_ex_node,
    /// column, weight, x - xc, y - yc)`. Ex and Hy sit on Ex nodes, Ey and Hx
    /// on Ey nodes; nodes on a cell edge are shared half and half.
    fn visit(&self, lx: usize, ly: usize, mut f: impl FnMut(bool, usize, f64, f64, f64)) {
        let g = &self.grid;
        let (mx, my) = (self.mesh.per_pitch_x, self.mesh.per_pitch_y);
        let (hx, hy) = (mx as f64 / 2.0, my as f64 / 2.0);
        for a in 0..mx {
            let i = lx * mx + a;
            let dx = (a as f64 + 0.5 - hx) * g.dx;
            for b in 0..=my {
                let j = (ly * my + b) % g.ny;
                let w = if b == 0 || b == my { 0.5 } else { 1.0 };
                f(true, i * g.ny + j, w, dx, (b as f64 - hy) * g.dy);
            }
        }
        for a in 0..=mx {
            let i = (lx * mx + a) % g.nx;
            let w = if a == 0 || a == mx { 0.5 } else { 1.0 };
            let dx = (a as f64 - hx) * g.dx;
            for b in 0..my {
                let j = ly * my + b;
                f(false, i * g.ny + j, w, dx, (b as f64 + 0.5 - hy) * g.dy);
            }
        }
    }

    fn mode(target: &TargetCell, pol: Polarization) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let s = [
            target.sx,
            target.sy,
            (1.0 - target.sx * target.sx - target.sy * target.sy).sqrt(),
        ];
        let (e, h) = transverse(s, pol);
        (s, e, h)
    }

    /// Contribution of every tile cell to the on-axis far field: the overlap
    /// of the exit-plane field with the cell's target plane wave, referred to
    /// the base plane, without the cell weight or commanded phase. A cell
    /// that sends a unit incident wave entirely into its target wave gives
    /// `sqrt(cos(theta_i) cos(theta_t))`. `targets` has one entry per tile
    /// cell; cells with `None` give 0.
    pub fn contributions(
        &self,
        targets: &[Option<TargetCell>],
        pol: Polarization,
        k0: f64,
        norm: &Normalization,
        acc_e: &[f64],
        acc_h: &[f64],
    ) -> Vec<Complex64> {
        let exit = (self.grid.z.k_exit - self.grid.z.k_base) as f64 * self.grid.dz;
        let area = 2.0 * (self.mesh.per_pitch_x * self.mesh.per_pitch_y) as f64;
        let mut out = vec![Complex64::new(0.0, 0.0); self.x.cells * self.y.cells];
        for ly in 0..self.y.cells {
            for lx in 0..self.x.cells {
                let cell = lx + self.x.cells * ly;
                let Some(target) = &targets[cell] else {
                    continue;
                };
                let (s, e, h) = Self::mode(target, pol);
                let mut sum = Complex64::new(0.0, 0.0);
                self.visit(lx, ly, |ex_node, col, w, dx, dy| {
                    let f = exit_phasors(acc_e, acc_h, col);
                    let phase = Complex64::from_polar(w, k0 * (s[0] * dx + s[1] * dy));
                    sum += phase
                        * if ex_node {
                            norm.nu_e * f[0] * h[1] + norm.nu_h * f[3] * e[0]
                        } else {
                            -(norm.nu_e * f[1] * h[0] + norm.nu_h * f[2] * e[1])
                        };
                });
                out[cell] = sum * Complex64::from_polar(1.0 / area, k0 * s[2] * exit);
            }
        }
        out
    }

    /// The functional `S = sum_cells weight_cell * contribution_cell` as
    /// coefficients on the raw accumulators.
    pub fn functional(
        &self,
        targets: &[Option<TargetCell>],
        weights: &[Complex64],
        pol: Polarization,
        k0: f64,
        norm: &Normalization,
    ) -> Functional {
        let columns = self.grid.columns();
        let zero = Complex64::new(0.0, 0.0);
        let mut out = Functional {
            ax: vec![zero; columns],
            ay: vec![zero; columns],
            bx: vec![zero; columns],
            by: vec![zero; columns],
        };
        let exit = (self.grid.z.k_exit - self.grid.z.k_base) as f64 * self.grid.dz;
        let area = 2.0 * (self.mesh.per_pitch_x * self.mesh.per_pitch_y) as f64;
        for ly in 0..self.y.cells {
            for lx in 0..self.x.cells {
                let cell = lx + self.x.cells * ly;
                let Some(target) = &targets[cell] else {
                    continue;
                };
                if weights[cell] == zero {
                    continue;
                }
                let (s, e, h) = Self::mode(target, pol);
                let scale = weights[cell] * Complex64::from_polar(1.0 / area, k0 * s[2] * exit);
                self.visit(lx, ly, |ex_node, col, w, dx, dy| {
                    let phase = scale * Complex64::from_polar(w, k0 * (s[0] * dx + s[1] * dy));
                    if ex_node {
                        out.ax[col] += phase * norm.nu_e * h[1];
                        out.by[col] += phase * norm.nu_h * e[0];
                    } else {
                        out.ay[col] -= phase * norm.nu_e * h[0];
                        out.bx[col] -= phase * norm.nu_h * e[1];
                    }
                });
            }
        }
        out
    }

    /// `dS/dh` (per metre) of every tile cell from the forward and adjoint
    /// gather sums: `(grow, shrink)` one-sided derivatives. Cells inside the
    /// PML get 0: their columns are copies held fixed.
    pub fn gradient(
        &self,
        forward: &[f64],
        adjoint: &[f64],
        sheets: &AdjointSheets,
        table: &StepTable,
        chi: f64,
        sigma: f64,
    ) -> (Vec<Complex64>, Vec<Complex64>) {
        let g = &self.grid;
        let (mx, my) = (self.mesh.per_pitch_x, self.mesh.per_pitch_y);
        let omega = table.omega_discrete();
        let chi_complex = Complex64::new(chi, -sigma * table.conduction_factor() / (omega * EPS0));
        // dS/dh = -j Omega chi dt a_max / (2 dz P) * sum_e adjoint_e forward_e
        let factor = Complex64::new(0.0, -1.0) * chi_complex * omega * table.dt * sheets.scale
            / (table.p_hat * 2.0 * g.dz);
        let zero = Complex64::new(0.0, 0.0);
        let cells = self.x.cells * self.y.cells;
        let (mut up, mut down) = (vec![zero; cells], vec![zero; cells]);
        for ly in 0..self.y.cells {
            for lx in 0..self.x.cells {
                if !self.interior(lx, ly) {
                    continue;
                }
                let (mut su, mut sd) = (zero, zero);
                for a in 0..mx {
                    for b in 0..my {
                        let col = (lx * mx + a) * g.ny + ly * my + b;
                        let base = col * ACC_G_WORDS;
                        for e in 0..CELL_EDGES {
                            su += pair(forward, base + 2 * e) * pair(adjoint, base + 2 * e);
                            let o = base + 2 * (CELL_EDGES + e);
                            sd += pair(forward, o) * pair(adjoint, o);
                        }
                    }
                }
                up[lx + self.x.cells * ly] = factor * su;
                down[lx + self.x.cells * ly] = factor * sd;
            }
        }
        (up, down)
    }
}

impl Functional {
    /// Value of the functional on raw accumulators.
    pub fn evaluate(&self, acc_e: &[f64], acc_h: &[f64]) -> Complex64 {
        let mut sum = Complex64::new(0.0, 0.0);
        for col in 0..self.ax.len() {
            let f = exit_phasors(acc_e, acc_h, col);
            sum += self.ax[col] * f[0]
                + self.ay[col] * f[1]
                + self.bx[col] * f[2]
                + self.by[col] * f[3];
        }
        sum
    }

    /// Sheets whose fields are the adjoint solution (up to `scale`): electric
    /// `a / max|a|` on the exit plane and magnetic `-(P/Q) b / (2 eta0^2
    /// max|a|)` on the two half planes around it. `None` when the functional
    /// is identically zero.
    pub fn adjoint_sheets(&self, table: &StepTable) -> Option<AdjointSheets> {
        let scale = self
            .ax
            .iter()
            .chain(&self.ay)
            .map(|v| v.norm())
            .fold(0.0_f64, f64::max);
        if !(scale > 0.0 && scale.is_finite()) {
            return None;
        }
        let electric = Complex64::new(1.0 / scale, 0.0);
        let magnetic = -(table.p_hat / table.q_hat) / (2.0 * ETA0 * ETA0 * scale);
        Some(AdjointSheets {
            jx: interleave(&self.ax, electric),
            jy: interleave(&self.ay, electric),
            mx: interleave(&self.bx, magnetic),
            my: interleave(&self.by, magnetic),
            scale,
        })
    }
}

/// Material and timing inputs common to every run of a pass.
#[derive(Clone, Debug)]
pub struct RunSetup<'a> {
    /// `epsilon_r - 1`.
    pub chi: f64,
    /// Bulk conductivity, S/m.
    pub sigma: f64,
    pub k0: f64,
    pub table: &'a StepTable,
    pub stop: Option<StopRule>,
}

/// One-column vacuum reference on the tiles' z grid and lateral steps.
pub fn reference(
    exec: &mut dyn TileExecutor,
    mesh: &MeshSpec,
    z: &ZLayout,
    setup: &RunSetup<'_>,
    steps: usize,
) -> Result<Normalization, String> {
    let grid = TileGrid::new(
        1,
        1,
        mesh.pitch_m / mesh.per_pitch_x as f64,
        mesh.pitch_m / mesh.per_pitch_y as f64,
        mesh.dz_m,
        mesh.cfl,
        0,
        0,
        z.clone(),
    )?;
    if steps == 0 || steps > setup.table.steps {
        return Err("reference: step count outside the table".into());
    }
    let table = StepTable {
        steps,
        words: setup.table.words[..steps * super::abi::STEP_WORDS].to_vec(),
        ..setup.table.clone()
    };
    let out = exec.run(&TileRun {
        grid: &grid,
        chi: 0.0,
        sigma: 0.0,
        heights_cells: &[0.0],
        electric: Some(Sheet {
            k: z.k_source,
            x: &[1.0, 0.0],
            y: &[0.0, 0.0],
        }),
        magnetic: None,
        steps: &table,
        stop: None,
        gather: None,
    })?;
    let f = exit_phasors(&out.acc_e, &out.acc_h, 0);
    let (e_ref, h_ref) = (f[0], f[3]);
    if !(e_ref.norm().is_normal() && h_ref.norm().is_normal()) {
        return Err("reference: the exit-plane phasor is zero or non-finite".into());
    }
    let exit = (z.k_exit - z.k_base) as f64 * mesh.dz_m;
    let back = Complex64::from_polar(1.0, -setup.k0 * exit);
    Ok(Normalization {
        nu_e: back / e_ref,
        nu_h: back / h_ref,
        e_ref,
        h_ref,
        steps,
    })
}

/// Forward run of a tile for one polarisation.
pub fn forward(
    exec: &mut dyn TileExecutor,
    problem: &TileProblem,
    incident: &Incident,
    pol: Polarization,
    setup: &RunSetup<'_>,
    gather: bool,
) -> Result<TileRunOutput, String> {
    let (jx, jy) = problem.source_sheet(incident, pol, setup.k0);
    exec.run(&TileRun {
        grid: &problem.grid,
        chi: setup.chi,
        sigma: setup.sigma,
        heights_cells: &problem.heights_cells,
        electric: Some(Sheet {
            k: problem.grid.z.k_source,
            x: &jx,
            y: &jy,
        }),
        magnetic: None,
        steps: setup.table,
        stop: setup.stop,
        gather: gather.then_some(&problem.kt[..]),
    })
}

/// Adjoint run of a tile for the functional `functional`.
pub fn adjoint(
    exec: &mut dyn TileExecutor,
    problem: &TileProblem,
    sheets: &AdjointSheets,
    setup: &RunSetup<'_>,
) -> Result<TileRunOutput, String> {
    let k = problem.grid.z.k_exit;
    exec.run(&TileRun {
        grid: &problem.grid,
        chi: setup.chi,
        sigma: setup.sigma,
        heights_cells: &problem.heights_cells,
        electric: Some(Sheet {
            k,
            x: &sheets.jx,
            y: &sheets.jy,
        }),
        magnetic: Some(Sheet {
            k,
            x: &sheets.mx,
            y: &sheets.my,
        }),
        steps: setup.table,
        stop: setup.stop,
        gather: Some(&problem.kt),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn absorbing(start: i64, core: (i64, i64), margin: usize, pml: usize, taper: f64) -> AxisTile {
        AxisTile {
            start,
            cells: (core.1 - core.0) as usize + 2 * (margin + pml),
            pml_cells: pml,
            core,
            taper,
            open_low: false,
            open_high: false,
        }
    }

    #[test]
    fn neighbouring_windows_add_up_to_one() {
        let a = absorbing(-12, (0, 20), 8, 4, 8.0);
        let b = absorbing(8, (20, 44), 8, 4, 8.0);
        let c = absorbing(32, (44, 60), 8, 4, 8.0);
        for n in 0..=1200 {
            let x = 4.0 + n as f64 * 0.04;
            let total = a.window(x) + b.window(x) + c.window(x);
            assert!((total - 1.0).abs() < 1e-14, "x = {x}: {total}");
        }
        assert_eq!(a.window(10.0), 1.0);
        assert_eq!(a.window(24.0), 0.0);
        // Hard windows share a boundary node half and half.
        let hard_a = absorbing(-12, (0, 20), 8, 4, 0.0);
        let hard_b = absorbing(8, (20, 44), 8, 4, 0.0);
        assert_eq!(hard_a.window(20.0) + hard_b.window(20.0), 1.0);
        assert_eq!(hard_a.window(19.99), 1.0);
        assert_eq!(hard_b.window(19.99), 0.0);
    }

    #[test]
    fn open_rims_are_fully_lit_and_fall_outside() {
        let mut tile = absorbing(-12, (0, 20), 8, 4, 8.0);
        tile.open_low = true;
        tile.open_high = true;
        assert_eq!(tile.window(0.0), 1.0);
        assert_eq!(tile.window(20.0), 1.0);
        assert!(tile.window(-2.0) > 0.0 && tile.window(-2.0) < 1.0);
        assert_eq!(tile.window(-4.0), 0.0);
        assert_eq!(tile.window(24.0), 0.0);
    }

    #[test]
    fn pml_cells_copy_the_nearest_interior_cell() {
        let tile = absorbing(-12, (0, 20), 8, 4, 8.0);
        assert_eq!(tile.cells, 44);
        assert!(!tile.interior(3) && tile.interior(4) && tile.interior(39) && !tile.interior(40));
        assert_eq!(tile.height_cell(0), -8);
        assert_eq!(tile.height_cell(4), -8);
        assert_eq!(tile.height_cell(20), 8);
        assert_eq!(tile.height_cell(43), 27);
        let axis = AxisGlobal {
            cells: 20,
            periodic: true,
        };
        assert_eq!(axis.resolve(-8), Some(12));
        assert_eq!(axis.resolve(27), Some(7));
        let open = AxisGlobal {
            cells: 20,
            periodic: false,
        };
        assert_eq!(open.resolve(-1), None);
        assert_eq!(open.resolve(19), Some(19));
    }

    #[test]
    fn gather_cells_follow_the_column_top() {
        let z = ZLayout::new(1.0e-4, 3.0e-3, 2.0e-3, 3.0e-3, 2.0e-3, 16).unwrap();
        let mesh = MeshSpec {
            pitch_m: 6.0e-4,
            per_pitch_x: 2,
            per_pitch_y: 1,
            dz_m: 1.0e-4,
            cfl: 0.9,
        };
        let heights = [0.0, 0.5e-3, 0.55e-3, 2.0e-3];
        let problem = TileProblem::new(
            AxisTile::periodic(4),
            AxisTile::periodic(1),
            &mesh,
            &z,
            &|gx, _| heights[gx as usize],
        )
        .unwrap();
        let base = z.k_base as f64;
        let cells: Vec<(f64, f64)> = (0..4)
            .map(|c| (problem.kt[4 * c] - base, problem.kt[4 * c + 1] - base))
            .collect();
        assert_eq!(cells, [(0.0, 0.0), (5.0, 4.0), (5.0, 5.0), (20.0, 19.0)]);
        assert!(
            TileProblem::new(
                AxisTile::periodic(4),
                AxisTile::periodic(1),
                &mesh,
                &z,
                &|_, _| 2.2e-3
            )
            .is_err()
        );
    }
}
