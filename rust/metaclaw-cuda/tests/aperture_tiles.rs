//! HARP aperture tiles on the CPU executor: parity with the periodic-cell
//! solver, the exact slab at normal and oblique incidence, tiled against
//! untiled solves, and the adjoint height gradient against finite
//! differences. The CUDA executor is compared with the CPU executor when
//! `METACLAW_APERTURE_TILE_PTX` names the PTX module (native admission).
//!
//! Run with `cargo test -p metaclaw-cuda --locked --release --test aperture_tiles`.
use metaclaw_cuda::aperture_tiles::{CudaTileExecutor, HostTileExecutor};
use metaclaw_harp::aperture_tiles::Complex64;
use metaclaw_harp::aperture_tiles::exec::{TileExecutor, TileRunOutput};
use metaclaw_harp::aperture_tiles::field::{Incident, Polarization, TargetCell};
use metaclaw_harp::aperture_tiles::grid::ZLayout;
use metaclaw_harp::aperture_tiles::material::{Material, SlabPolarization, slab_response};
use metaclaw_harp::aperture_tiles::plan::{
    Aperture, AxisTiling, PassSetup, References, Tiling, axis_tiles, run_pass, solve_tile,
};
use metaclaw_harp::aperture_tiles::signal::{Pulse, StepTable};
use metaclaw_harp::aperture_tiles::tile::{
    AxisGlobal, AxisTile, MeshSpec, RunSetup, TileProblem, exit_phasors, forward, reference,
};
use metaclaw_harp::periodic_cell::{self, layout::C0};
use serde_json::{Value, json};

const F0: f64 = 6.0e10;
const PITCH: f64 = 6.245676208333333e-4;
const PLA: Material = Material {
    epsilon_r: 2.57,
    loss_tangent: 0.015,
};

fn k0() -> f64 {
    2.0 * std::f64::consts::PI * F0 / C0
}

fn pulse(phase_rad: f64) -> Pulse {
    Pulse {
        carrier_hz: F0,
        sigma_s: 3.0e-11,
        delay_s: 1.5e-10,
        phase_rad,
    }
}

fn mesh(per_pitch_x: usize, per_pitch_y: usize) -> MeshSpec {
    MeshSpec {
        pitch_m: PITCH,
        per_pitch_x,
        per_pitch_y,
        dz_m: 1.0e-4,
        cfl: 0.9,
    }
}

/// Short z layout: columns up to 2 mm, exit plane at 3 mm.
fn short_z() -> ZLayout {
    ZLayout::new(1.0e-4, 2.0e-3, 2.0e-3, 3.0e-3, 2.0e-3, 16).unwrap()
}

fn setup<'a>(table: &'a StepTable, material: &Material) -> RunSetup<'a> {
    RunSetup {
        chi: material.epsilon_r - 1.0,
        sigma: material.conductivity(F0),
        k0: k0(),
        table,
        stop: None,
    }
}

fn steps_for(problem: &TileProblem, seconds: f64) -> usize {
    (seconds / problem.grid.dt).ceil() as usize
}

/// Deterministic pseudo-random values in [0, 1).
fn noise(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        })
        .collect()
}

fn normal_target() -> TargetCell {
    TargetCell {
        sx: 0.0,
        sy: 0.0,
        phase_rad: 0.0,
        weight: 1.0,
    }
}

// ---------------------------------------------------------------- parity

fn periodic_request(pol: &str, heights: &[f64]) -> Value {
    json!({
        "schema": "metaclaw.harp-periodic-cell-request/1",
        "frequencies_hz": [F0],
        "lattice": {"pitch_x_m": PITCH, "pitch_y_m": PITCH, "cells_x": 3, "cells_y": 2},
        "heights_m": heights,
        "material": {"epsilon_r": PLA.epsilon_r, "loss_tangent": PLA.loss_tangent, "loss_reference_hz": F0},
        "mesh": {"per_pitch_x": 2, "per_pitch_y": 2, "dz_m": 1.0e-4},
        "domain": {"air_below_m": 0.003, "air_above_m": 0.003, "cpml_cells": 16},
        "source": {"polarization": pol, "sigma_s": 3.0e-11, "delay_s": 1.5e-10, "carrier_hz": F0},
        "time": {"cfl": 0.9, "min_time_s": 4.0e-10, "max_time_s": 1.0e-9,
                 "decay_threshold": 1.0e-7, "check_interval_steps": 200},
        "observation": {"exit_clearance_m": 0.001, "reflection_clearance_m": 0.001,
                        "max_order_x": 0, "max_order_y": 0,
                        "volume_loss": false, "write_exit_plane": true},
        "threads": 1,
        "limits": {"max_yee_cells": 2_000_000_000u64, "max_wall_seconds": 3600}
    })
}

/// The tile kernels reproduce the periodic-cell solver (a separate
/// implementation) on a periodic height field with partial fills and loss.
#[test]
fn periodic_tile_equals_the_periodic_cell_solver() {
    let heights = [1.23e-3, 0.4e-3, 1.75e-3, 0.0, 2.0e-3, 0.86e-3];
    for (name, pol) in [("x", Polarization::X), ("y", Polarization::Y)] {
        let request = serde_json::to_vec(&periodic_request(name, &heights)).unwrap();
        let prepared = periodic_cell::prepare(&request).unwrap();
        let analysis = periodic_cell::run(&prepared, &mut |_| {}).unwrap();
        let steps = analysis.result["grid"]["steps"].as_u64().unwrap() as usize;
        let dump = analysis.exit_plane.unwrap();
        let (nx, ny) = (prepared.layout.nx, prepared.layout.ny);
        assert_eq!(dump.len(), 4 * nx * ny * 16);
        let theirs = |block: usize, i: usize, j: usize| -> Complex64 {
            let at = (block * nx * ny + j * nx + i) * 16;
            let word = |o: usize| f64::from_le_bytes(dump[at + o..at + o + 8].try_into().unwrap());
            Complex64::new(word(0), word(8))
        };

        let z = ZLayout::from_periodic(&prepared.layout);
        let problem = TileProblem::new(
            AxisTile::periodic(3),
            AxisTile::periodic(2),
            &mesh(2, 2),
            &z,
            &|gx, gy| heights[gx as usize + 3 * gy as usize],
        )
        .unwrap();
        assert_eq!(problem.grid.dt.to_bits(), prepared.layout.dt.to_bits());
        let table = StepTable::new(
            &pulse(-std::f64::consts::FRAC_PI_2),
            F0,
            problem.grid.dt,
            steps,
            1,
        );
        let run = setup(&table, &PLA);
        let mut exec = HostTileExecutor::new(1);
        let out = forward(
            &mut exec,
            &problem,
            &Incident::PlaneWave { sx: 0.0, sy: 0.0 },
            pol,
            &run,
            false,
        )
        .unwrap();
        let norm = reference(&mut exec, &problem.mesh, &z, &run, steps).unwrap();
        let h_sign = if pol == Polarization::X { 1.0 } else { -1.0 };
        let mut worst: f64 = 0.0;
        for i in 0..nx {
            for j in 0..ny {
                let f = exit_phasors(&out.acc_e, &out.acc_h, i * ny + j);
                let mine = [
                    f[0] / norm.e_ref,
                    f[1] / norm.e_ref,
                    f[2] / norm.h_ref * h_sign,
                    f[3] / norm.h_ref * h_sign,
                ];
                for (block, value) in mine.iter().enumerate() {
                    worst = worst.max((value - theirs(block, i, j)).norm());
                }
            }
        }
        assert!(worst < 1e-9, "{name}: largest difference {worst:e}");
    }
}

// ---------------------------------------------------------------- slab

/// A uniform periodic tile gives the exact slab transmission as its cell
/// contribution (search mesh, dz 0.1 mm).
#[test]
fn uniform_tile_reproduces_the_slab_transmission() {
    let z = short_z();
    let mut exec = HostTileExecutor::new(1);
    let lam = C0 / F0;
    for h in [0.4e-3, 1.0e-3, 1.7e-3] {
        let problem = TileProblem::new(
            AxisTile::periodic(1),
            AxisTile::periodic(1),
            &mesh(2, 2),
            &z,
            &|_, _| h,
        )
        .unwrap();
        let steps = steps_for(&problem, 1.0e-9);
        let table = StepTable::new(&pulse(0.0), F0, problem.grid.dt, steps, 1);
        let run = setup(&table, &PLA);
        let (exact, _) = slab_response(&PLA, lam, h, 0.0, SlabPolarization::Te);
        for pol in [Polarization::X, Polarization::Y] {
            let mut references = References::new(&mut exec, problem.mesh, z.clone());
            let mut solver = HostTileExecutor::new(1);
            let solution = solve_tile(
                &mut solver,
                &mut references,
                &problem,
                &Incident::PlaneWave { sx: 0.0, sy: 0.0 },
                pol,
                &run,
                &[Some(normal_target())],
                &[Complex64::new(1.0, 0.0)],
                false,
            )
            .unwrap();
            let error = (solution.contributions[0] - exact).norm();
            assert!(error < 5e-3, "h = {h}: |t - t_exact| = {error:e}");
            assert!((solution.s - solution.contributions[0]).norm() < 1e-15);
        }
    }
}

/// Windowed oblique beam through a slab on an absorbing tile: the beam's
/// projection on the incident plane wave, relative to the same tile in
/// vacuum, is the slab transmission at that angle (TM for x, TE for y).
#[test]
fn oblique_beam_reproduces_the_slab_transmission() {
    let z = short_z();
    let m = mesh(4, 1);
    let lam = C0 / F0;
    let theta = (0.5f64).asin();
    let h = 1.5e-3;
    let global = AxisGlobal {
        cells: 28,
        periodic: false,
    };
    let x = axis_tiles(
        "x",
        &global,
        &AxisTiling {
            core_cells: 28,
            absorbing: true,
        },
        16,
        12,
        4,
    )
    .unwrap()[0];
    let incident = Incident::PlaneWave { sx: 0.5, sy: 0.0 };
    let target = TargetCell {
        sx: 0.5,
        sy: 0.0,
        phase_rad: 0.0,
        weight: 1.0,
    };
    let mut exec = HostTileExecutor::new(4);
    let mut reference_exec = HostTileExecutor::new(1);
    for (pol, slab) in [
        (Polarization::X, SlabPolarization::Tm),
        (Polarization::Y, SlabPolarization::Te),
    ] {
        let mut sums = Vec::new();
        for height in [0.0, h] {
            // The slab continues under the margins and into the PML.
            let problem =
                TileProblem::new(x, AxisTile::periodic(1), &m, &z, &|_, _| height).unwrap();
            let steps = steps_for(&problem, 0.8e-9);
            let table = StepTable::new(&pulse(0.0), F0, problem.grid.dt, steps, 1);
            let run = setup(&table, &PLA);
            let cells = problem.x.cells;
            // A cell's contribution is referred to its own centre, so the
            // commanded phase of the cell at xc is that of the plane wave there.
            let targets: Vec<_> = (0..cells)
                .map(|lx| {
                    let xc = (problem.x.start as f64 + lx as f64 + 0.5) * PITCH;
                    problem.interior(lx, 0).then_some(TargetCell {
                        phase_rad: -k0() * target.sx * xc,
                        ..target
                    })
                })
                .collect();
            let weights: Vec<_> = targets
                .iter()
                .map(|t| {
                    t.map_or(Complex64::new(0.0, 0.0), |t| {
                        Complex64::from_polar(1.0, -t.phase_rad)
                    })
                })
                .collect();
            let mut references = References::new(&mut reference_exec, m, z.clone());
            let solution = solve_tile(
                &mut exec,
                &mut references,
                &problem,
                &incident,
                pol,
                &run,
                &targets,
                &weights,
                false,
            )
            .unwrap();
            sums.push(solution.s);
        }
        let (exact, _) = slab_response(&PLA, lam, h, theta, slab);
        let measured = sums[1] / sums[0];
        // In vacuum the window integral is 28 cells plus two 6-cell cos^2
        // falls (3 cells each), and a fully lit cell gives cos(theta).
        let vacuum = sums[0] / (34.0 * theta.cos());
        assert!((vacuum - 1.0).norm() < 2e-2, "{pol:?}: vacuum sum {vacuum}");
        let error = (measured - exact).norm();
        assert!(error < 1.5e-2, "{pol:?}: |t - t_exact| = {error:e}");
    }
}

// ---------------------------------------------------------------- tiling

fn band_setup(heights: Vec<f64>, absorbing: bool, core: usize, margin: usize) -> PassSetup {
    let cells = heights.len();
    PassSetup {
        aperture: Aperture {
            x: AxisGlobal {
                cells,
                periodic: true,
            },
            y: AxisGlobal {
                cells: 1,
                periodic: true,
            },
            pitch_m: PITCH,
            heights_m: heights,
            targets: vec![normal_target(); cells],
        },
        material: PLA,
        frequency_hz: F0,
        mesh: mesh(4, 1),
        z: short_z(),
        incident: Incident::PlaneWave { sx: 0.0, sy: 0.0 },
        polarizations: vec![Polarization::X, Polarization::Y],
        pulse: pulse(0.0),
        max_time_s: 0.8e-9,
        stop: None,
        tiling: Tiling {
            x: AxisTiling {
                core_cells: core,
                absorbing,
            },
            y: AxisTiling {
                core_cells: 1,
                absorbing: false,
            },
            margin_cells: margin,
            taper_cells: 8,
            pml_cells: 4,
        },
        adjoint: false,
        gather_stride: 0,
    }
}

/// Overlapping absorbing tiles reproduce the untiled periodic solve of the
/// same rough height row: the coherent sum closely, single cells less so
/// (a cell's value also carries grazing waves from distant columns, which
/// cancel only in sums), and both improve as the margin grows.
#[test]
fn tiles_add_up_to_the_untiled_solve() {
    let cells = 48;
    let heights: Vec<f64> = noise(cells, 7)
        .iter()
        .map(|u| 0.4e-3 + 1.5e-3 * u)
        .collect();
    let mut exec = HostTileExecutor::new(8);
    let mut reference_exec = HostTileExecutor::new(1);
    let whole = run_pass(
        &band_setup(heights.clone(), false, cells, 0),
        None,
        &mut exec,
        &mut reference_exec,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(whole.tiles.len(), 1);
    let mut errors = Vec::new();
    for margin in [4, 8, 16, 24] {
        let tiled = run_pass(
            &band_setup(heights.clone(), true, 24, margin),
            None,
            &mut exec,
            &mut reference_exec,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(tiled.tiles.len(), 2);
        let (mut sum, mut rms, mut scale): (f64, f64, f64) = (0.0, 0.0, 0.0);
        for p in 0..2 {
            for g in 0..cells {
                rms += (tiled.cells[p][g] - whole.cells[p][g]).norm_sqr();
                scale += whole.cells[p][g].norm_sqr();
            }
            sum = sum.max((tiled.s[p] - whole.s[p]).norm() / whole.s[p].norm());
        }
        eprintln!(
            "margin {margin}: sum error {sum:.3e}, cell rms error {:.3e}",
            (rms / scale).sqrt()
        );
        errors.push((sum, (rms / scale).sqrt()));
    }
    assert!(
        errors[2].0 < 1e-2,
        "16-cell margin: sum error {:e}",
        errors[2].0
    );
    assert!(
        errors[3].1 < errors[0].1,
        "cell errors do not fall with the margin: {errors:?}"
    );
}

// ---------------------------------------------------------------- adjoint

/// One-sided height derivatives per tile cell: (grow, shrink).
type Gradient = (Vec<Complex64>, Vec<Complex64>);

struct Check {
    problem: TileProblem,
    heights: Vec<f64>,
    x: AxisTile,
    y: AxisTile,
    m: MeshSpec,
    z: ZLayout,
    targets: Vec<Option<TargetCell>>,
    weights: Vec<Complex64>,
    incident: Incident,
    seconds: f64,
}

impl Check {
    fn new(x: AxisTile, y: AxisTile, m: MeshSpec, heights: Vec<f64>, seconds: f64) -> Self {
        let z = short_z();
        let cells_x = x.cells;
        let problem = TileProblem::new(x, y, &m, &z, &|gx, gy| {
            heights[(gx - x.start) as usize + cells_x * (gy - y.start) as usize]
        })
        .unwrap();
        let count = x.cells * y.cells;
        let n = noise(4 * count, 99);
        let mut targets = vec![None; count];
        let mut weights = vec![Complex64::new(0.0, 0.0); count];
        for ly in 0..y.cells {
            for lx in 0..x.cells {
                let cell = lx + x.cells * ly;
                if problem.interior(lx, ly) {
                    let t = TargetCell {
                        sx: 0.8 * (n[4 * cell] - 0.5),
                        sy: 0.6 * (n[4 * cell + 1] - 0.5),
                        phase_rad: 6.0 * n[4 * cell + 2],
                        weight: 0.5 + n[4 * cell + 3],
                    };
                    targets[cell] = Some(t);
                    weights[cell] = Complex64::from_polar(t.weight, -t.phase_rad);
                }
            }
        }
        Self {
            problem,
            heights,
            x,
            y,
            m,
            z,
            targets,
            weights,
            // An off-axis point source: a complex, non-uniform sheet pattern.
            incident: Incident::Point {
                position_m: [1.0e-3, -2.0e-3, -8.0e-3],
            },
            seconds,
        }
    }

    fn at(&self, heights: &[f64]) -> TileProblem {
        let (x, y) = (self.x, self.y);
        TileProblem::new(x, y, &self.m, &self.z, &|gx, gy| {
            heights[(gx - x.start) as usize + x.cells * (gy - y.start) as usize]
        })
        .unwrap()
    }

    /// `(S, gradient)` at `heights` for one polarisation.
    fn solve(
        &self,
        problem: &TileProblem,
        pol: Polarization,
        adjoint: bool,
        stride: usize,
    ) -> (Complex64, Option<Gradient>) {
        let steps = steps_for(problem, self.seconds);
        let table = StepTable::new(&pulse(0.4), F0, problem.grid.dt, steps, stride);
        let run = setup(&table, &PLA);
        let mut exec = HostTileExecutor::new(8);
        let mut reference_exec = HostTileExecutor::new(1);
        let mut references = References::new(&mut reference_exec, self.m, self.z.clone());
        let solution = solve_tile(
            &mut exec,
            &mut references,
            problem,
            &self.incident,
            pol,
            &run,
            &self.targets,
            &self.weights,
            adjoint,
        )
        .unwrap();
        (solution.s, solution.gradient)
    }
}

/// Adjoint gradient against central differences on a periodic 3 x 3 tile
/// with partial fills, oblique per-cell targets and a point source.
#[test]
fn adjoint_gradient_equals_finite_differences_on_a_periodic_tile() {
    let heights: Vec<f64> = noise(9, 3).iter().map(|u| 0.43e-3 + 1.4e-3 * u).collect();
    let check = Check::new(
        AxisTile::periodic(3),
        AxisTile::periodic(3),
        mesh(2, 2),
        heights,
        1.6e-9,
    );
    let step = 2.0e-7;
    for pol in [Polarization::X, Polarization::Y] {
        let (s, gradient) = check.solve(&check.problem, pol, true, 1);
        let (up, down) = gradient.unwrap();
        assert!(s.norm() > 0.1);
        for cell in [0, 4, 7] {
            // Off a cell face both one-sided derivatives are the derivative.
            assert_eq!(up[cell], down[cell]);
            let mut plus = check.heights.clone();
            let mut minus = check.heights.clone();
            plus[cell] += step;
            minus[cell] -= step;
            let fd = (check.solve(&check.at(&plus), pol, false, 1).0
                - check.solve(&check.at(&minus), pol, false, 1).0)
                / (2.0 * step);
            let error = (up[cell] - fd).norm() / fd.norm();
            assert!(
                error < 2e-5,
                "{pol:?} cell {cell}: adjoint {} finite difference {fd} relative error {error:e}",
                up[cell]
            );
        }
    }
}

/// Columns whose top sits on a cell face have different derivatives for
/// growing and for shrinking; each matches its one-sided difference.
#[test]
fn one_sided_gradients_match_on_level_columns() {
    let levels = [5.0, 12.0, 9.0, 16.0, 4.0, 11.0, 14.0, 7.0, 10.0];
    let heights: Vec<f64> = levels.iter().map(|l| l * 1.0e-4).collect();
    let check = Check::new(
        AxisTile::periodic(3),
        AxisTile::periodic(3),
        mesh(2, 2),
        heights,
        1.6e-9,
    );
    let step = 1.0e-8;
    let (s, gradient) = check.solve(&check.problem, Polarization::X, true, 1);
    let (up, down) = gradient.unwrap();
    for cell in [1, 4] {
        assert!((up[cell] - down[cell]).norm() > 1e-3 * up[cell].norm());
        let mut plus = check.heights.clone();
        let mut minus = check.heights.clone();
        plus[cell] += step;
        minus[cell] -= step;
        let fd_up = (check.solve(&check.at(&plus), Polarization::X, false, 1).0 - s) / step;
        let fd_down = (s - check.solve(&check.at(&minus), Polarization::X, false, 1).0) / step;
        for (name, adjoint, fd) in [("grow", up[cell], fd_up), ("shrink", down[cell], fd_down)] {
            let error = (adjoint - fd).norm() / fd.norm();
            assert!(error < 2e-3, "cell {cell} {name}: relative error {error:e}");
        }
    }
}

/// The same check on a tile with absorbing sides in x and y (PML, wall and
/// window), for interior cells, with the production gather stride.
#[test]
fn adjoint_gradient_equals_finite_differences_on_an_absorbing_tile() {
    let axis = |core: i64| AxisTile {
        start: -5,
        cells: core as usize + 10,
        pml_cells: 2,
        core: (0, core),
        taper: 4.0,
        open_low: false,
        open_high: false,
    };
    let (x, y) = (axis(4), axis(3));
    let heights: Vec<f64> = noise(x.cells * y.cells, 11)
        .iter()
        .map(|u| 0.43e-3 + 1.4e-3 * u)
        .collect();
    let check = Check::new(x, y, mesh(2, 2), heights, 0.9e-9);
    let stride = metaclaw_harp::aperture_tiles::signal::gather_stride(
        &pulse(0.4),
        F0,
        check.problem.grid.dt,
    );
    assert!(stride > 1);
    let step = 2.0e-7;
    let (_, exact) = check.solve(&check.problem, Polarization::X, true, 1);
    let (_, strided) = check.solve(&check.problem, Polarization::X, true, stride);
    let (exact, strided) = (exact.unwrap().0, strided.unwrap().0);
    // A cell in the core and one in the margin.
    for (lx, ly) in [(7, 6), (9, 4)] {
        let cell = lx + x.cells * ly;
        let mut plus = check.heights.clone();
        let mut minus = check.heights.clone();
        plus[cell] += step;
        minus[cell] -= step;
        let fd = (check.solve(&check.at(&plus), Polarization::X, false, 1).0
            - check.solve(&check.at(&minus), Polarization::X, false, 1).0)
            / (2.0 * step);
        let error = (exact[cell] - fd).norm() / fd.norm();
        assert!(error < 1e-4, "cell ({lx}, {ly}): relative error {error:e}");
        let decimated = (strided[cell] - exact[cell]).norm() / exact[cell].norm();
        assert!(
            decimated < 1e-4,
            "cell ({lx}, {ly}): stride error {decimated:e}"
        );
    }
    // PML cells carry no gradient.
    assert_eq!(exact[0], Complex64::new(0.0, 0.0));
}

// ---------------------------------------------------------------- CUDA

fn same(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let worst = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(worst <= 1e-10 * scale, "{what}: {worst:e} of {scale:e}");
}

/// CUDA against CPU on an absorbing tile with both sheets and the gather.
/// Runs only when the PTX module is named (native admission).
#[test]
fn cuda_executor_equals_the_cpu_executor() {
    let Some(path) = std::env::var_os("METACLAW_APERTURE_TILE_PTX") else {
        eprintln!("skipped: METACLAW_APERTURE_TILE_PTX is not set");
        return;
    };
    let ptx = std::fs::read_to_string(&path).expect("PTX module");
    let axis = |core: i64| AxisTile {
        start: -5,
        cells: core as usize + 10,
        pml_cells: 2,
        core: (0, core),
        taper: 4.0,
        open_low: false,
        open_high: false,
    };
    let (x, y) = (axis(4), axis(3));
    let heights: Vec<f64> = noise(x.cells * y.cells, 11)
        .iter()
        .map(|u| 0.43e-3 + 1.4e-3 * u)
        .collect();
    let check = Check::new(x, y, mesh(2, 2), heights, 0.5e-9);
    let problem = &check.problem;
    let steps = steps_for(problem, check.seconds);
    let table = StepTable::new(&pulse(0.4), F0, problem.grid.dt, steps, 4);
    let mut run = setup(&table, &PLA);
    run.stop = Some(metaclaw_harp::aperture_tiles::exec::StopRule {
        min_steps: steps,
        check_interval: 100,
        decay_threshold: 1.0e-6,
    });
    let mut cpu = HostTileExecutor::new(4);
    let mut gpu = CudaTileExecutor::new(0, ptx).unwrap();
    let solve = |exec: &mut dyn TileExecutor| -> (TileRunOutput, TileRunOutput) {
        let fwd = forward(exec, problem, &check.incident, Polarization::X, &run, true).unwrap();
        let mut reference_exec = HostTileExecutor::new(1);
        let norm = reference(&mut reference_exec, &check.m, &check.z, &run, fwd.steps).unwrap();
        let functional = problem.functional(
            &check.targets,
            &check.weights,
            Polarization::X,
            run.k0,
            &norm,
        );
        let sheets = functional.adjoint_sheets(&table).unwrap();
        let adj =
            metaclaw_harp::aperture_tiles::tile::adjoint(exec, problem, &sheets, &run).unwrap();
        (fwd, adj)
    };
    let (cf, ca) = solve(&mut cpu);
    let (gf, ga) = solve(&mut gpu);
    assert_eq!(cf.steps, gf.steps);
    same(&cf.acc_e, &gf.acc_e, "forward exit E");
    same(&cf.acc_h, &gf.acc_h, "forward exit H");
    same(&cf.acc_g, &gf.acc_g, "forward gather");
    same(&ca.acc_g, &ga.acc_g, "adjoint gather");
    assert!((cf.energy_ratio - gf.energy_ratio).abs() <= 1e-9 * cf.energy_ratio);
}
