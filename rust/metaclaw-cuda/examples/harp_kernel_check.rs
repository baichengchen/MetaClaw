//! Native Rust-PTX cell/graph diagnostic; this is not a complete antenna solve.
use metaclaw_cuda::driver::KernelArena;
use metaclaw_harp::{Layout, YeeCoefficients, update_e_cell, update_h_cell};
use std::{error::Error, fs, path::Path, time::Instant};

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
fn ints(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
fn decode(v: &[u8]) -> Vec<f32> {
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_ne_bytes(*x))
        .collect()
}
fn difference(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0., f64::max)
}
fn bitwise_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 && !(args.len() == 4 && args[3] == "specialized") {
        return Err("usage: harp_kernel_check PTX OUTPUT.json [specialized]".into());
    }
    let output = Path::new(&args[2]);
    if output.exists() {
        return Err("output exists".into());
    }
    let start = Instant::now();
    let l = Layout::new([7, 6, 5]).map_err(|_| "layout")?;
    let ne = l.count(true);
    let nh = l.count(false);
    let dt = 0.013f32;
    let widths = vec![0.4; 18];
    let sh = vec![0.7; nh];
    let ie = vec![0.8; ne];
    let ca = vec![0.97; ne];
    let cb = vec![0.023; ne];
    let pec = vec![0; ne];
    let profiles: Vec<_> = (0..l.profile_rows())
        .flat_map(|_| [0.94, -0.011, 0.86])
        .collect();
    let c = YeeCoefficients {
        widths: &widths,
        sh: &sh,
        ie: &ie,
        ca: &ca,
        cb: &cb,
        profiles: &profiles,
        pec: &pec,
    };
    c.validate(&l).map_err(|_| "coefficients")?;
    let mut e: Vec<f32> = (0..ne)
        .map(|i| ((i * 17 % 113) as f32 - 56.) / 127.)
        .collect();
    let mut h: Vec<f32> = (0..nh)
        .map(|i| ((i * 13 % 97) as f32 - 48.) / 109.)
        .collect();
    let mut eh = vec![0.0003; 2 * ne];
    let mut hh = vec![-0.0004; 2 * nh];
    let em: Vec<i32> = (0..2 * ne).map(|i| i as i32).collect();
    let hm: Vec<i32> = (0..2 * nh).map(|i| i as i32).collect();
    let mut arena = KernelArena::create(0)?;
    let payloads = [
        ints(&l.v),
        floats(&widths),
        floats(&sh),
        floats(&ie),
        floats(&ca),
        floats(&cb),
        floats(&profiles),
        pec.clone(),
        floats(&e),
        floats(&h),
        ints(&em),
        ints(&hm),
        floats(&eh),
        floats(&hh),
    ];
    let mut descriptor = Vec::new();
    let mut ids = Vec::new();
    for bytes in &payloads {
        let id = arena.upload(bytes)?;
        ids.push(id);
        descriptor.extend(arena.pointer(id)?.to_ne_bytes());
    }
    descriptor.extend(dt.to_ne_bytes());
    descriptor.extend([0u8; 4]);
    let descriptor = arena.upload(&descriptor)?;
    let module = arena.load_ptx(&fs::read_to_string(&args[1])?)?;
    arena.begin_capture()?;
    // SAFETY: Every descriptor allocation matches the exact Rust YeeDeviceView
    // layout. Counts and coefficient lengths validated, two unique history slots
    // per field, all immutable/input arrays disjoint from outputs. H then E on
    // one owned stream; no host mutation until completion.
    unsafe {
        let specialized = args.len() == 4;
        arena.launch_descriptor(
            module,
            if specialized {
                "harp_rust_h_specialized"
            } else {
                "harp_rust_h"
            },
            descriptor,
            nh,
        )?;
        arena.launch_descriptor(
            module,
            if specialized {
                "harp_rust_e_specialized"
            } else {
                "harp_rust_e"
            },
            descriptor,
            ne,
        )?;
    }
    let graph = arena.end_capture()?;
    let steps = 19;
    let gpu_start = Instant::now();
    for _ in 0..steps {
        arena.replay(graph)?;
    }
    arena.synchronize()?;
    let gpu_wall_s = gpu_start.elapsed().as_secs_f64();
    for _ in 0..steps {
        for t in 0..nh {
            let n = update_h_cell(t, &l, dt, &c, &e, h[t], [hh[2 * t], hh[2 * t + 1]]);
            h[t] = n.value;
            hh[2 * t..2 * t + 2].copy_from_slice(&n.history);
        }
        for t in 0..ne {
            let n = update_e_cell(t, &l, &c, &h, e[t], [eh[2 * t], eh[2 * t + 1]]);
            e[t] = n.value;
            eh[2 * t..2 * t + 2].copy_from_slice(&n.history);
        }
    }
    let ge = decode(&arena.read(ids[8])?);
    let gh = decode(&arena.read(ids[9])?);
    let geh = decode(&arena.read(ids[12])?);
    let ghh = decode(&arena.read(ids[13])?);
    let differences = [
        difference(&e, &ge),
        difference(&h, &gh),
        difference(&eh, &geh),
        difference(&hh, &ghh),
    ];
    let kernel_load_route = arena.module_load_route(module)?;
    let kernel_loads = arena.kernel_loads().to_vec();
    let cuda_initialization_timing = arena.initialization_timing();
    arena.close()?;
    let bitwise = [
        bitwise_equal(&e, &ge),
        bitwise_equal(&h, &gh),
        bitwise_equal(&eh, &geh),
        bitwise_equal(&hh, &ghh),
    ];
    let accepted = bitwise.iter().all(|value| *value);
    let result = serde_json::json!({"schema":"metaclaw.rust-ptx-diagnostic/1","accepted":accepted,
        "native_device_index":0,"implementation":"Rust source compiled to PTX","graph_replays":steps,
        "kernels_per_graph":2,"steps":steps,"electric_unknowns":ne,"magnetic_unknowns":nh,
        "max_abs_differences_e_h_epml_hpml":differences,"gpu_complete_loop_wall_s":gpu_wall_s,
        "bitwise_e_h_epml_hpml":bitwise,
        "kernel_load_route":kernel_load_route,"kernel_loads":kernel_loads,
        "cuda_initialization_timing":cuda_initialization_timing,
        "bitwise_equal_e_h_epml_hpml":bitwise,
        "legacy_numeric_tolerance_passed":differences.iter().all(|x|*x<=1e-6),
        "elapsed_s":start.elapsed().as_secs_f64(),"explicit_completion":true,"explicit_cleanup":true,
        "scope":"small nonphysical arithmetic fixture; not antenna parity or performance ranking"});
    let text = serde_json::to_vec_pretty(&result)?;
    let mut f = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    use std::io::Write;
    f.write_all(&text)?;
    f.sync_all()?;
    println!("{}", serde_json::to_string(&result)?);
    if !accepted {
        return Err("native Rust PTX arithmetic mismatch".into());
    }
    Ok(())
}
