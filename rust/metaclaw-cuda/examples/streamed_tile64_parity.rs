//! Task-owned bounded tile GPU parity; not a whole-array GPU executor.
use metaclaw_cuda::driver::{KernelArena, resource_probe};
use metaclaw_harp::{
    physical::{
        CpmlSettings, HeightField, Material, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    },
    streamed_tile64::StreamedTile64,
    tiled_grid::{Field, TilePlan64},
    yee_transport64::DielectricYee64,
};
use std::{error::Error, fs, io::Write, time::Instant};
fn floats(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn decode(v: Vec<u8>) -> Vec<f64> {
    v.as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_ne_bytes(*x))
        .collect()
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: streamed_tile64_parity ABSOLUTE_PTX NEW_OUTPUT_JSON DEVICE_1".into());
    }
    let device: i32 = args[3].parse()?;
    let local_opt_in = cfg!(windows)
        && device == 0
        && std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
            .ok()
            .as_deref()
            == Some("1");
    if device != 1 && !local_opt_in {
        return Err("GPU0 protected unless Windows5090 diagnostic explicitly opted in".into());
    }
    if !std::path::Path::new(&args[1]).is_absolute()
        || fs::metadata(&args[1])?.len() > 64 * 1024 * 1024
    {
        return Err("invalid bounded PTX path".into());
    }
    if std::path::Path::new(&args[2]).exists() {
        return Err("output already exists".into());
    }
    let ptx = fs::read_to_string(&args[1])?;
    let initial = resource_probe(device)?;
    if local_opt_in && initial.device_name != "NVIDIA GeForce RTX 5090" {
        return Err("local opt-in device identity mismatch".into());
    }
    let err = |e: metaclaw_harp::Error| format!("{e:?}");
    let cells = [8usize, 7, 6];
    let axes: [Vec<f64>; 3] = core::array::from_fn(|a| {
        (0..=cells[a])
            .map(|q| q as f64 * 0.00025 + 0.000001 * (q as f64 * (a + 1) as f64).sin())
            .collect()
    });
    let materials = vec![Material {
        id: "bounded PLA fixture".into(),
        epsilon_r: [2.75; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.10097,
    }];
    let heights = vec![HeightField {
        id: "steps".into(),
        material: 0,
        origin_m: [0.00075, 0.00075, 0.0005],
        pitch_m: [0.00025; 2],
        shape: [2, 2],
        heights_m: vec![0.00025, 0.0005, 0.0005, 0.00025],
    }];
    let dt = 0.2e-12;
    let cpml = exterior_cpml(
        &axes,
        dt,
        [[2, 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 1e10,
            grading_order: 3.,
        },
    )
    .map_err(err)?;
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true).map_err(err)?;
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &cpml,
        dt,
        [3, 4, 3],
        17,
        16 * 1024 * 1024,
        1024 * 1024,
    )
    .map_err(err)?;
    for f in [Field::Electric, Field::Magnetic] {
        for i in 0..run.sampler().layout().count(f) {
            run.transport
                .initialize(f, i, 1e-12 * (i as f64 * 0.13).sin())
                .map_err(err)?;
        }
    }
    let plan = TilePlan64::new(run.sampler().layout(), [3, 4, 3]).map_err(err)?;
    let mut uploads = 0u64;
    let mut downloads = 0u64;
    let mut max_device_bytes = 0usize;
    let mut tile_count = 0;
    let mut compared = 0;
    let mut bitwise = true;
    let mut max_abs = 0f64;
    let mut gather_s = 0.;
    let mut upload_s = 0.;
    let mut kernel_s = 0.;
    let mut download_s = 0.;
    let wall = Instant::now();
    let mut arena = KernelArena::create(device)?;
    let module = arena.load_ptx(&ptx)?;
    let context_module_s = wall.elapsed().as_secs_f64();
    let mut resident_device_bytes = 0usize;
    for _ in 0..2 {
        for field in [Field::Magnetic, Field::Electric] {
            let mut global_results = Vec::new();
            for tile in 0..plan.count() {
                let t = Instant::now();
                let packet = StreamedTile64::gather(&run, plan, tile, field, 4 * 1024 * 1024)
                    .map_err(err)?;
                let oracle = packet.evaluate_owned().map_err(err)?;
                gather_s += t.elapsed().as_secs_f64();
                let l = packet.layout();
                let c = packet.coefficients();
                let (e, h) = packet.fields();
                let (he, hh) = packet.histories();
                let payloads = [
                    l.v.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
                    floats(c.widths),
                    floats(c.sh),
                    floats(c.ie),
                    floats(c.ca),
                    floats(c.cb),
                    floats(c.profiles),
                    c.pec.to_vec(),
                    floats(e),
                    floats(h),
                    floats(he),
                    floats(hh),
                ];
                let bytes = payloads.iter().map(Vec::len).sum::<usize>()
                    + core::mem::size_of::<metaclaw_harp_device::float64::YeeView>();
                if wall.elapsed().as_secs_f64() > 25. {
                    return Err("bounded diagnostic wall deadline reached".into());
                }
                resident_device_bytes = resident_device_bytes
                    .checked_add(bytes)
                    .ok_or("device byte overflow")?;
                if resident_device_bytes > 128 * 1024 * 1024 {
                    return Err("aggregate payload cap exceeded".into());
                }
                arena.resource_snapshot()?.admit_allocation(
                    bytes,
                    128 * 1024 * 1024 - (resident_device_bytes - bytes),
                    1024 * 1024 * 1024,
                )?;
                max_device_bytes = max_device_bytes.max(resident_device_bytes);
                let t = Instant::now();
                let mut ids = Vec::new();
                let mut descriptor = Vec::new();
                for payload in &payloads {
                    let id = arena.upload(payload)?;
                    ids.push(id);
                    descriptor.extend(arena.pointer(id)?.to_ne_bytes());
                }
                descriptor.extend(packet.dt().to_ne_bytes());
                if descriptor.len()
                    != core::mem::size_of::<metaclaw_harp_device::float64::YeeView>()
                {
                    return Err("FP64 descriptor ABI differs".into());
                }
                let descriptor = arena.upload(&descriptor)?;
                uploads += bytes as u64;
                upload_s += t.elapsed().as_secs_f64();
                arena.begin_timing()?;
                // SAFETY: All 12 descriptor pointers refer to this arena's disjoint
                // exact-length arrays. Local Layout and coefficients were validated.
                // One stage reads immutable opposite fields and uniquely writes its
                // local output/history. Halo outputs are discarded, never committed.
                unsafe {
                    arena.launch_descriptor(
                        module,
                        if field == Field::Electric {
                            "harp_f64_e"
                        } else {
                            "harp_f64_h"
                        },
                        descriptor,
                        l.count(field == Field::Electric),
                    )?;
                }
                kernel_s += arena.finish_timing()?;
                let t = Instant::now();
                let values = arena.read(ids[if field == Field::Electric { 8 } else { 9 }])?;
                let histories = arena.read(ids[if field == Field::Electric { 10 } else { 11 }])?;
                downloads += (values.len() + histories.len()) as u64;
                let values = decode(values);
                let histories = decode(histories);
                download_s += t.elapsed().as_secs_f64();

                for ((global, local), (_, expected)) in packet.ownership().iter().zip(oracle) {
                    let actual = [
                        values[*local],
                        histories[*local],
                        histories[values.len() + *local],
                    ];
                    let expected = [expected.value, expected.history[0], expected.history[1]];
                    for k in 0..3 {
                        bitwise &= actual[k].to_bits() == expected[k].to_bits();
                        max_abs = max_abs.max((actual[k] - expected[k]).abs());
                        compared += 1;
                    }
                    global_results.push((*global, actual));
                }
                tile_count += 1;
            }
            run.half_step(field).map_err(err)?;
            for (i, actual) in global_results {
                let expected = [
                    run.transport.field(field).get(i).map_err(err)?,
                    run.history(field).get(i).map_err(err)?,
                    run.history(field)
                        .get(run.sampler().layout().count(field) + i)
                        .map_err(err)?,
                ];
                for k in 0..3 {
                    bitwise &= actual[k].to_bits() == expected[k].to_bits();
                    max_abs = max_abs.max((actual[k] - expected[k]).abs());
                    compared += 1;
                }
            }
        }
    }
    arena.close()?;
    let result = serde_json::json!({"device":initial,"grid":cells,"steps":2,"tile_extent":[3,4,3],"tile_launches":tile_count,"compared_values":compared,"bitwise":bitwise,"maximum_absolute_difference":max_abs,"frozen_tolerance":"bitwise equality required before launch; no adaptive tolerance","uploaded_bytes":uploads,"downloaded_bytes":downloads,"maximum_device_allocation_payload_bytes":max_device_bytes,"device_payload_cap_bytes":128*1024*1024,"device_headroom_bytes":1024*1024*1024,"gather_and_cpu_oracle_seconds":gather_s,"context_module_seconds":context_module_s,"upload_seconds":upload_s,"local_5090_explicit_opt_in":local_opt_in,"internal_deadline_seconds":25,"external_watchdog_required_seconds":30,"device_kernel_seconds":kernel_s,"download_seconds":download_s,"total_seconds":wall.elapsed().as_secs_f64(),"history_staging":"dense local kernel histories gathered from sparse physical exterior histories; halo outputs discarded; no internal tile PML","scope":"bounded GPU tile-stage parity against CPU tile and global step; global trajectory advanced by CPU oracle, not full streamed GPU executor or physical convergence"});
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    writeln!(out, "{}", serde_json::to_string_pretty(&result)?)?;
    println!("{result}");
    if !bitwise {
        return Err("GPU tile parity failed frozen bitwise gate".into());
    }
    Ok(())
}
