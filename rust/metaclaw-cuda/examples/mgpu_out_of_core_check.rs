//! Native FP64 causality-window comparison for the out-of-core gate.
use metaclaw_cuda::{
    driver::resource_probe,
    multi_gpu::{run_out_of_core, run_resident},
};
use metaclaw_harp::{
    multi_gpu::staging::{PreparedDomain, SlabPacket},
    physical::{CpmlSettings, Material, PhysicalMesh, Solid, cpml_profiles},
    tiled_grid::{Bounds64, Field},
};
use serde_json::{Value, json};
use std::{error::Error, fs, io::Write, path::Path, time::Instant};

fn input(cells: [usize; 3], large: bool) -> Result<PreparedDomain<f64>, Box<dyn Error>> {
    let axes =
        core::array::from_fn(|a| (0..=cells[a]).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
    let (start, end) = if large {
        (1000, 1100)
    } else {
        (cells[0] / 4, cells[0] / 2)
    };
    let m = Material {
        id: "slab".into(),
        epsilon_r: [4.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.,
    };
    let solid = Solid {
        id: "slab".into(),
        material: 0,
        bounds: [
            axes[0][start],
            axes[0][end],
            0.,
            axes[1][cells[1]],
            0.,
            axes[2][cells[2]],
        ],
    };
    let mut mesh =
        PhysicalMesh::compile(axes, &[m], &[solid], &[]).map_err(|e| format!("{e:?}"))?;
    let dt = 0.99 * mesh.cfl_limit();
    let layout = mesh.layout;
    let (ne, nh) = (layout.count(true), layout.count(false));
    let n = if large { 10 } else { 2 };
    let profiles = cpml_profiles(
        &mesh,
        dt,
        [[n, n]; 3],
        CpmlSettings {
            reflection: 1e-6,
            kappa: 1.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .map_err(|e| format!("{e:?}"))?;
    let grid = metaclaw_harp::tiled_grid::GlobalYee64::new(cells.map(|v| v as u64))
        .map_err(|e| format!("{e:?}"))?;
    for component in [0, 1] {
        for z in [cells[2] / 4, 3 * cells[2] / 4] {
            for x in cells[0] / 4..cells[0] / 4 + cells[0] / 16 {
                for y in cells[1] / 4..3 * cells[1] / 4 {
                    if let Some(i) =
                        grid.index(Field::Electric, component, [x as u64, y as u64, z as u64])
                    {
                        mesh.pec[i as usize] = 1;
                    }
                }
            }
        }
    }
    let mut seed = 17u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 11) as f64) * 2f64.powi(-53) - 0.5) * 1e-3
    };
    let e = mesh
        .pec
        .iter()
        .map(|&p| if p != 0 { 0. } else { next() })
        .collect();
    let h = (0..nh).map(|_| next()).collect();
    let ca = mesh
        .loss
        .iter()
        .map(|l| (1. - dt * l / 2.) / (1. + dt * l / 2.))
        .collect();
    let cb = mesh.loss.iter().map(|l| dt / (1. + dt * l / 2.)).collect();
    Ok(PreparedDomain {
        layout,
        dt,
        widths: mesh.widths,
        sh: mesh.sh,
        ie: mesh.ie,
        ca,
        cb,
        profiles,
        pec: mesh.pec,
        e,
        h,
        he: vec![0.; 2 * ne],
        hh: vec![0.; 2 * nh],
    })
}
fn write(dir: &Path, name: &str, value: &Value) -> Result<(), Box<dyn Error>> {
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(dir.join(name))?;
    serde_json::to_writer_pretty(&mut f, value)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    Ok(())
}
fn run(ptx: &str, dir: &Path, k: usize, large: bool) -> Result<(), Box<dyn Error>> {
    let reserve = 1usize << 30;
    let (shape, steps) = if large {
        ([3400, 256, 256], 200)
    } else {
        ([64, 20, 16], 7)
    };
    let gpu = resource_probe(0)?;
    let original = input(shape, large)?;
    let device_bytes = original.bytes().map_err(|e| format!("{e:?}"))?;
    if large && device_bytes as u128 * 2 < gpu.total_bytes as u128 * 3 {
        return Err("Full domain occupies less than 1.5 times device memory.".into());
    }
    let cap = if large {
        gpu.free_bytes.saturating_sub(reserve) / 5 * 4
    } else {
        3 * 1024 * 1024
    };
    let start = Instant::now();
    let ooc = run_out_of_core(
        ptx,
        original.clone(),
        0,
        if large { 0 } else { 4 },
        k,
        None,
        steps,
        reserve as u64,
        cap as u64,
    )?;
    let wall = start.elapsed().as_secs_f64();
    write(
        dir,
        "sweep.json",
        &json!({"statistics":ooc.statistics,"shape":shape,"domain_bytes":device_bytes,
        "device_bytes":gpu.total_bytes,"device_allocation_cap":cap,"wall_s":wall,
        "cell_steps_per_second":(shape.iter().product::<usize>()*steps) as f64/wall}),
    )?;
    let mut mismatches = [0u64; 4];
    let mut compared = [0u64; 4];
    for j in 0..4 {
        let core = Bounds64 {
            start: [(shape[0] * j / 4) as u64, 0, 0],
            end: [
                (shape[0] * (j + 1) / 4) as u64,
                shape[1] as u64,
                shape[2] as u64,
            ],
        };
        let mut window = SlabPacket::gather(&original, core, (steps + 2) as u64)
            .map_err(|e| format!("{e:?}"))?;
        // Keep the address mapping, move the arrays into the reference owner.
        let reference = run_resident(
            ptx,
            std::mem::replace(&mut window.domain, input([6, 6, 6], false)?),
            &[0],
            None,
            steps,
            reserve as u64,
        )?;
        window.domain = reference.domain;
        for (kind, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
            let gn = ooc.domain.field(f).len();
            let ln = window.domain.field(f).len();
            window.owned_runs(f, |g, l, n| {
                let diff = |a: &[f64], b: &[f64]| {
                    a.iter()
                        .zip(b)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count() as u64
                };
                mismatches[kind] += diff(
                    &ooc.domain.field(f)[g..g + n],
                    &window.domain.field(f)[l..l + n],
                );
                compared[kind] += n as u64;
                for term in 0..2 {
                    let (g, l) = (term * gn + g, term * ln + l);
                    mismatches[kind + 2] += diff(
                        &ooc.domain.history(f)[g..g + n],
                        &window.domain.history(f)[l..l + n],
                    );
                    compared[kind + 2] += n as u64;
                }
            });
        }
        write(
            dir,
            &format!("window-{j}.json"),
            &json!({"core":core.start,"end":core.end,"cumulative_differences":mismatches,
            "cumulative_samples":compared,"reference_statistics":reference.statistics}),
        )?;
    }
    let passes = mismatches == [0; 4]
        && compared
            == [
                original.e.len() as u64,
                original.h.len() as u64,
                original.he.len() as u64,
                original.hh.len() as u64,
            ];
    write(
        dir,
        "result.json",
        &json!({"passed":passes,"physical_capacity_gate":large,"differences_e_h_he_hh":mismatches,"compared":compared}),
    )?;
    if passes {
        Ok(())
    } else {
        Err("Out-of-core endpoint differs from the in-memory GPU windows.".into())
    }
}
fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if !(3..=4).contains(&args.len()) {
        return Err("Usage: mgpu_out_of_core_check PTX NEW_OUT_DIR K [large]".into());
    }
    let dir = Path::new(&args[1]);
    fs::create_dir(dir)?;
    let result = run(
        &fs::read_to_string(&args[0])?,
        dir,
        args[2].parse()?,
        args.get(3).is_some_and(|x| x == "large"),
    );
    if let Err(e) = &result {
        write(dir, "error.json", &json!({"error":e.to_string()}))?;
    }
    result
}
