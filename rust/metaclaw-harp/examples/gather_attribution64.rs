//! Isolated read-only passes for attribution, not additive slices of the production pipeline.
use metaclaw_harp::{
    physical::{
        CpmlSettings, HeightField, Material, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    },
    streamed_tile64::StreamedTile64,
    tiled_grid::{Field, GlobalYee64, TilePlan64},
    yee_transport64::DielectricYee64,
};
use std::{hint::black_box, time::Instant};
fn walk(
    run: &DielectricYee64<'_>,
    plan: TilePlan64,
    mut visit: impl FnMut(Field, usize, [u64; 3], u64) -> f64,
) -> (f64, u64) {
    let global = run.sampler().layout();
    let mut sum = 0.;
    let mut count = 0;
    for _half in 0..2 {
        for tile in 0..plan.count() {
            let b = plan.tile(tile).unwrap().cells;
            let origin = b.start.map(|v| v.saturating_sub(1));
            let end = core::array::from_fn::<_, 3, _>(|a| (b.end[a] + 1).min(global.cells()[a]));
            let local = GlobalYee64::new(core::array::from_fn(|a| end[a] - origin[a])).unwrap();
            for f in [Field::Electric, Field::Magnetic] {
                for c in 0..3 {
                    let b = local.bounds(f, c).unwrap();
                    for x in b.start[0]..b.end[0] {
                        for y in b.start[1]..b.end[1] {
                            let base = global
                                .index(f, c, [x + origin[0], y + origin[1], b.start[2] + origin[2]])
                                .unwrap();
                            for z in b.start[2]..b.end[2] {
                                let q = [x + origin[0], y + origin[1], z + origin[2]];
                                sum += visit(f, c, q, base + z - b.start[2]);
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    (black_box(sum), count)
}
fn main() {
    if cfg!(debug_assertions) {
        panic!("release attribution only");
    }
    let dx = 0.000125;
    let dt = 0.125e-12;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=48).map(|i| i as f64 * dx).collect());
    let m = vec![Material {
        id: "PLA attribution fixture".into(),
        epsilon_r: [2.75; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.10097,
    }];
    let heights = vec![HeightField {
        id: "same physical steps".into(),
        material: 0,
        origin_m: [0.00275; 3],
        pitch_m: [0.00025; 2],
        shape: [2, 2],
        heights_m: vec![0.00025, 0.0005, 0.0005, 0.00025],
    }];
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[4, 4]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let sampler = PhysicalSampler64::new(&axes, &m, &[], &heights, false).unwrap();
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &profiles,
        dt,
        [24; 3],
        65536,
        256 * 1024 * 1024,
        16 * 1024 * 1024,
    )
    .unwrap();
    let g = run.sampler().layout();
    for f in [Field::Electric, Field::Magnetic] {
        for i in 0..g.count(f) {
            run.transport
                .initialize(f, i, (i % 17) as f64 * 1e-12)
                .unwrap();
        }
    }
    run.half_step(Field::Magnetic).unwrap();
    run.half_step(Field::Electric).unwrap();
    let plan = TilePlan64::new(g, [24; 3]).unwrap();
    let mut records = Vec::new();
    for repeat in 0..4 {
        let t = Instant::now();
        let (metric_checksum, visits) = walk(black_box(&run), plan, |f, c, q, _| {
            if f == Field::Electric {
                let m = run.sampler().electric(c, q).unwrap();
                black_box(m.ie)
                    + black_box((1. - dt * m.loss / 2.) / (1. + dt * m.loss / 2.))
                    + black_box(dt / (1. + dt * m.loss / 2.))
            } else {
                black_box(run.sampler().magnetic(c, q).unwrap())
            }
        });
        let metric = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let (copy_checksum, copy_visits) = walk(black_box(&run), plan, |f, _, _, i| {
            black_box(run.transport.field(f).get(i).unwrap())
                + black_box(run.history(f).get(i).unwrap())
                + black_box(run.history(f).get(g.count(f) + i).unwrap())
        });
        let copy = t.elapsed().as_secs_f64();
        assert_eq!(visits, copy_visits);
        let t = Instant::now();
        let mut packed = 0;
        for f in [Field::Magnetic, Field::Electric] {
            for tile in 0..plan.count() {
                let p = StreamedTile64::gather(&run, plan, tile, f, 128 * 1024 * 1024).unwrap();
                packed += black_box(p.staging_and_result_bytes());
            }
        }
        let gather = t.elapsed().as_secs_f64();
        records.push(serde_json::json!({"repeat":repeat,"warmup":repeat==0,"metric_evaluation_plus_traversal_seconds":metric,"field_history_reads_plus_traversal_seconds":copy,"complete_gather_seconds":gather,"dof_visits":visits,"metric_checksum":metric_checksum,"copy_checksum":copy_checksum,"total_staged_bytes_over_all_tiles":packed}));
    }
    println!(
        "{}",
        serde_json::json!({"scope":"isolated read-only repeated passes on nonzero synthetic fields and physical CPML; no GPU or source/observer solve; timings are not additive pipeline partitions","grid":[48,48,48],"tile_extent":[24,24,24],"records":records})
    );
}
