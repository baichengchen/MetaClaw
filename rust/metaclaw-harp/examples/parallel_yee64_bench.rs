//! Bounded throughput diagnostic, not PLA/radar convergence qualification.
use metaclaw_harp::{
    float64::{Coefficients, update_e_cell, update_h_cell},
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh, boundary64::exterior_cpml,
        cpml_profiles_for_axes, sampler64::PhysicalSampler64,
    },
    tiled_grid::Field,
    yee_transport64::DielectricYee64,
};
use std::time::Instant;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run().map_err(|e| format!("{e:?}").into())
}
fn run() -> Result<(), metaclaw_harp::Error> {
    let n = std::env::args()
        .nth(1)
        .map(|v| {
            v.parse::<usize>()
                .map_err(|_| metaclaw_harp::Error::InvalidGrid)
        })
        .transpose()?
        .unwrap_or(32);
    if ![32, 64, 96].contains(&n) {
        return Err(metaclaw_harp::Error::InvalidGrid);
    }
    let estimated_peak_bytes = (n as u64)
        .checked_pow(3)
        .and_then(|x| x.checked_mul(1024))
        .and_then(|x| x.checked_add(192 * 1024 * 1024))
        .ok_or(metaclaw_harp::Error::Overflow)?;
    if estimated_peak_bytes > 2 * 1024 * 1024 * 1024 {
        return Err(metaclaw_harp::Error::Shape);
    }
    let workers = std::env::args()
        .nth(2)
        .map(|v| v.parse::<usize>().map_err(|_| metaclaw_harp::Error::Shape))
        .transpose()?
        .unwrap_or(0);
    if ![0, 1, 2, 3, 4, 6].contains(&workers) {
        return Err(metaclaw_harp::Error::Shape);
    }
    let tiles_per_axis = n.div_ceil(16);
    let worker_count = workers.max(1);
    let x_tiles_per_worker: Vec<_> = (0..worker_count)
        .map(|w| (w + 1) * tiles_per_axis / worker_count - w * tiles_per_axis / worker_count)
        .collect();
    let tiles_per_worker: Vec<_> = x_tiles_per_worker
        .iter()
        .map(|x| x * tiles_per_axis * tiles_per_axis)
        .collect();
    let steps = 8;
    let warmup = 2;
    let dx = 0.00025;
    let dt = 0.25e-12;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=n).map(|i| i as f64 * dx).collect());
    let materials = vec![Material {
        id: "PLA assumption".into(),
        epsilon_r: [2.75; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.10097,
    }];
    let heights = vec![HeightField {
        id: "stepped coupon".into(),
        material: 0,
        origin_m: [0.002, 0.002, 0.003],
        pitch_m: [0.001; 2],
        shape: [4, 4],
        heights_m: (0..16)
            .map(|i| if i % 2 == 0 { 0.0005 } else { 0.001 })
            .collect(),
    }];
    let settings = || CpmlSettings {
        reflection: 1e-8,
        kappa: 5.,
        alpha_rate: 1e10,
        grading_order: 3.,
    };
    let prep = Instant::now();
    let mesh = PhysicalMesh::compile_with_height_fields(
        axes.clone(),
        &materials,
        &[],
        &[],
        &heights,
        false,
    )?;
    let l = mesh.layout;
    let ne = l.count(true);
    let nh = l.count(false);
    let profiles = cpml_profiles_for_axes(&axes, l, dt, [[4, 4]; 3], settings())?;
    let ca: Vec<_> = mesh
        .loss
        .iter()
        .map(|loss| (1. - dt * loss / 2.) / (1. + dt * loss / 2.))
        .collect();
    let cb: Vec<_> = mesh
        .loss
        .iter()
        .map(|loss| dt / (1. + dt * loss / 2.))
        .collect();
    let coefficients = Coefficients {
        widths: &mesh.widths,
        sh: &mesh.sh,
        ie: &mesh.ie,
        ca: &ca,
        cb: &cb,
        profiles: &profiles,
        pec: &mesh.pec,
    };
    coefficients.validate(&l)?;
    let mut e = vec![0.; ne];
    let mut h = vec![0.; nh];
    let mut he = vec![0.; 2 * ne];
    let mut hh = vec![0.; 2 * nh];
    let native_prep = prep.elapsed().as_secs_f64();
    let source = l
        .electric_index(0, [16, 16, 8])
        .ok_or(metaclaw_harp::Error::InvalidIndex)?;
    let delta =
        |step: usize| 1e-12 * (2. * core::f64::consts::PI * 60e9 * (step as f64 + 0.5) * dt).sin();
    let mut start = Instant::now();
    for step in 0..warmup + steps {
        if step == warmup {
            start = Instant::now();
        }
        for i in 0..nh {
            let r = update_h_cell(i, &l, dt, &coefficients, &e, h[i], [hh[i], hh[nh + i]]);
            h[i] = r.value;
            hh[i] = r.history[0];
            hh[nh + i] = r.history[1];
        }
        for i in 0..ne {
            let r = update_e_cell(i, &l, &coefficients, &h, e[i], [he[i], he[ne + i]]);
            e[i] = r.value;
            he[i] = r.history[0];
            he[ne + i] = r.history[1];
        }
        e[source] += delta(step);
    }
    let native_seconds = start.elapsed().as_secs_f64();
    let prep = Instant::now();
    let cpml = exterior_cpml(&axes, dt, [[4, 4]; 3], settings())?;
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, false)?;
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &cpml,
        dt,
        [16, 16, 16],
        65536,
        100_000_000,
        10_000_000,
    )?;
    if workers != 0 {
        run.set_parallel_workers(workers, 128 * 1024 * 1024)?;
    }
    let sampled_prep = prep.elapsed().as_secs_f64();
    for step in 0..warmup + steps {
        if step == warmup {
            start = Instant::now();
        }
        run.half_step(Field::Magnetic)?;
        run.half_step(Field::Electric)?;
        run.transport
            .add_after_half_step(Field::Electric, &[(source as u64, delta(step))])?;
    }
    let sampled_seconds = start.elapsed().as_secs_f64();
    let mut bitwise = true;
    for (field, values, hist) in [(Field::Electric, &e, &he), (Field::Magnetic, &h, &hh)] {
        for (i, v) in values.iter().enumerate() {
            bitwise &= run.transport.field(field).get(i as u64)?.to_bits() == v.to_bits();
        }
        for (i, v) in hist.iter().enumerate() {
            bitwise &= run.history(field).get(i as u64)?.to_bits() == v.to_bits();
        }
    }
    for (mode, seconds, preparation) in [
        ("native_monolithic_fp64", native_seconds, native_prep),
        ("sampled_global64_fp64", sampled_seconds, sampled_prep),
    ] {
        println!(
            "{}",
            serde_json::json!({"workers":workers,"tile_extent":[16,16,16],"tiles_per_axis":[tiles_per_axis,tiles_per_axis,tiles_per_axis],"x_tiles_per_worker":x_tiles_per_worker,"tiles_per_worker":tiles_per_worker,"transient_worker_budget_bytes":128u64*1024*1024,"mode":mode,"grid":[n,n,n],"estimated_peak_bytes":estimated_peak_bytes,"memory_cap_bytes":2u64*1024*1024*1024,"geometry_note":"fixed4x4 steppedcoupon [2,6]mm XY; source at [4,4,2]mm; larger grid adds vacuum, not a scaled aperture","timed_steps":steps,"warmup_steps":warmup,"preparation_seconds":preparation,"advance_seconds":seconds,"ms_per_step":seconds*1000./steps as f64,"voxel_steps_per_second":(n*n*n*steps) as f64/seconds,"bitwise_complete_fields_and_histories":bitwise,"scope":"single bounded diagnostic, no convergence or full-aperture throughput claim"})
        );
    }
    if !bitwise {
        return Err(metaclaw_harp::Error::Shape);
    }
    Ok(())
}
