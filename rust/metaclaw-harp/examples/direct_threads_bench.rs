//! CPU Direct sweep scaling on a medium grid, with a bitwise check of every
//! thread count against the single-thread trajectory.
//!
//! `cargo run -p metaclaw-harp --release --example direct_threads_bench -- [CELLS_PER_AXIS] [STEPS] [THREADS,...]`
//!
//! Prepared physical scene: 1 mm cubic cells, 8-layer graded CPML on every
//! face, a Cu surface cube, field observers and a closed power monitor, with
//! the prepared uniform modal port. Timing covers `advance` only, after two
//! warm-up steps that build the sweep plans; preparation is excluded.
use metaclaw_harp::{
    compiled::{GaussianSource, PhysicalInput, PreparedPhysical},
    direct::{Direct, ModalReduction, State, Threads},
    physical::{CpmlSettings, Material, Solid},
};
use std::time::Instant;

fn same(a: &State, b: &State) -> bool {
    let f32s = |x: &[f32], y: &[f32]| {
        x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
    };
    let complex = |x: &[metaclaw_harp::observe::Complex64],
                   y: &[metaclaw_harp::observe::Complex64]| {
        x.len() == y.len()
            && x.iter()
                .zip(y)
                .all(|(p, q)| p.re.to_bits() == q.re.to_bits() && p.im.to_bits() == q.im.to_bits())
    };
    f32s(&a.e, &b.e)
        && f32s(&a.h, &b.h)
        && f32s(&a.he, &b.he)
        && f32s(&a.hh, &b.hh)
        && a.port.map(f64::to_bits) == b.port.map(f64::to_bits)
        && complex(&a.port_dft, &b.port_dft)
        && complex(&a.observer_dft, &b.observer_dft)
        && complex(&a.surface_dft, &b.surface_dft)
        && a.copper
            .iter()
            .map(|x| x.to_bits())
            .eq(b.copper.iter().map(|x| x.to_bits()))
        && a.history.iter().flatten().map(|x| x.to_bits()).eq(b
            .history
            .iter()
            .flatten()
            .map(|x| x.to_bits()))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).map_or(Ok(128), |v| v.parse())?;
    let steps: usize = args.get(2).map_or(Ok(20), |v| v.parse())?;
    let available = std::thread::available_parallelism().map_or(1, |v| v.get());
    let counts: Vec<Option<usize>> = match args.get(3) {
        Some(list) => list
            .split(',')
            .map(|v| {
                if v == "auto" {
                    Ok(None)
                } else {
                    v.parse().map(Some)
                }
            })
            .collect::<Result<_, _>>()?,
        None => [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, available]
            .into_iter()
            .filter(|&c| c <= available)
            .map(Some)
            .chain([None])
            .collect(),
    };
    let materials = [Material {
        id: "Cu".into(),
        epsilon_r: [1.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 58e6,
    }];
    if n < 40 {
        return Err("at least 40 cells per axis".into());
    }
    // Every coordinate is an exact grid node, centred inside the CPML.
    let at = |i: usize| i as f64 * 0.001;
    let m = n / 2;
    let copper = [Solid {
        id: "copper".into(),
        material: 0,
        bounds: [
            at(m - 6),
            at(m - 2),
            at(m - 6),
            at(m - 2),
            at(m - 6),
            at(m - 2),
        ],
    }];
    let b = m + 1;
    let started = Instant::now();
    let prepared = PreparedPhysical::compile(PhysicalInput {
        axes: core::array::from_fn(|_| (0..=n).map(|i| i as f64 * 0.001).collect()),
        materials: &materials,
        dielectrics: &[],
        conductors: &copper,
        dt: 0.5e-12,
        steps: steps + 2,
        source: GaussianSource {
            amplitude: 20.,
            phase: 0.,
            frequency_hz: 60e9,
            width_hz: 20e9,
        },
        frequencies: &[50e9, 60e9, 70e9],
        layers: [[8, 8]; 3],
        cpml: CpmlSettings {
            reflection: 1e-8,
            kappa: 5.,
            alpha_rate: 0.05,
            grading_order: 3.,
        },
        poles: &[1e10, 1e11],
        residues: &[1e12, 1e13],
        fit_band_hz: [40e9, 80e9],
        conductor_sigma_s_m: 58e6,
        port_bounds: [at(b), at(b + 2), at(b - 1), at(b + 1), at(b), at(b)],
        port_line: [[at(b), at(b), at(b)], [at(b + 2), at(b), at(b)]],
        single_trace: false,
        field_points: &[
            [at(m + 8) + 5e-4, at(m + 8) + 5e-4, at(m + 8) + 5e-4],
            [at(m + 6) + 5e-4, at(m + 5) + 5e-4, at(m + 7) + 5e-4],
        ],
        field_components: &[0, 1, 2, 3, 4, 5],
        flux_boxes: &[[
            at(m - 10),
            at(m + 10),
            at(m - 10),
            at(m + 10),
            at(m - 10),
            at(m + 10),
        ]],
    })
    .map_err(|e| format!("{e:?}"))?;
    let preparation_s = started.elapsed().as_secs_f64();
    let config = prepared.config_with(true, ModalReduction::Cuda256);
    let (ne, nh) = (config.layout.count(true), config.layout.count(false));
    println!(
        "grid {n}^3 cells: {ne} E + {nh} H; {steps} timed steps; preparation {preparation_s:.2} s; available_parallelism {available}"
    );
    let mut reference: Option<(State, f64)> = None;
    let mut rows = Vec::new();
    for count in counts {
        let threads = count.map_or(Threads::Auto, |c| Threads::exact(c).unwrap());
        let mut direct = Direct::with_threads(config, threads).map_err(|e| format!("{e:?}"))?;
        direct.advance(2).map_err(|e| format!("{e:?}"))?;
        let start = Instant::now();
        direct.advance(steps).map_err(|e| format!("{e:?}"))?;
        let seconds = start.elapsed().as_secs_f64();
        let partitions = direct.sweep_partitions();
        let state = direct.into_state();
        let (bitwise, speedup) = match &reference {
            Some((first, base)) => (same(first, &state), base / seconds),
            None => (true, 1.),
        };
        let label = count.map_or("auto".to_string(), |c| c.to_string());
        println!(
            "threads {label:>5} (E/H partitions {:>3}/{:>3}): {:>8.2} ms/step  {:>7.1} Mcell-updates/s  speed-up {speedup:>5.2}x  bitwise {bitwise}",
            partitions[0],
            partitions[1],
            1e3 * seconds / steps as f64,
            (ne + nh) as f64 * steps as f64 / seconds / 1e6,
        );
        rows.push(format!(
            "{{\"threads\":\"{label}\",\"partitions\":[{},{}],\"seconds\":{seconds},\"ms_per_step\":{},\"speedup\":{speedup},\"bitwise\":{bitwise}}}",
            partitions[0],
            partitions[1],
            1e3 * seconds / steps as f64
        ));
        if !bitwise {
            return Err(format!("threads {label} changed the trajectory bits").into());
        }
        if reference.is_none() {
            reference = Some((state, seconds));
        }
    }
    println!(
        "{{\"grid_cells_per_axis\":{n},\"electric_cells\":{ne},\"magnetic_cells\":{nh},\"timed_steps\":{steps},\"rows\":[{}]}}",
        rows.join(",")
    );
    Ok(())
}
