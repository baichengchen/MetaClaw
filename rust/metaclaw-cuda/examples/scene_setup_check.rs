//! Exact resident setup against the CPU route; explicit full-array readback.
use metaclaw_cuda::{driver::KernelArena, harp::setup};
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};
use std::{collections::BTreeMap, error::Error, fs, path::Path, time::Instant};

fn compare64(values: impl Iterator<Item = f64>, bytes: &[u8], count: usize) -> Value {
    let mut bad = 0usize;
    let mut first = None;
    let mut maximum = 0f64;
    for (i, (value, b)) in values.zip(bytes.as_chunks::<8>().0).enumerate() {
        let candidate = f64::from_ne_bytes(*b);
        if value.to_bits() != candidate.to_bits() {
            bad += 1;
            first.get_or_insert(i);
        }
        maximum = maximum.max((value - candidate).abs());
    }
    json!({"passed":bytes.len()==count*8 && bad==0,"count":count,"mismatches":bad,"first_mismatch":first,"max_absolute":maximum})
}
fn compare32(values: &[f32], bytes: &[u8]) -> Value {
    let mut bad = 0usize;
    let mut first = None;
    for (i, (v, b)) in values.iter().zip(bytes.as_chunks::<4>().0).enumerate() {
        if v.to_bits() != u32::from_ne_bytes(*b) {
            bad += 1;
            first.get_or_insert(i);
        }
    }
    json!({"passed":bytes.len()==values.len()*4 && bad==0,"count":values.len(),"mismatches":bad,"first_mismatch":first})
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 && !(args.len() == 5 && args[4] == "--write-arrays") {
        return Err(
            "usage: scene_setup_check SETUP_PTX REQUEST NEW_OUTPUT [--write-arrays]".into(),
        );
    }
    let out = Path::new(&args[3]);
    fs::create_dir(out)?;
    let request: Value = serde_json::from_slice(&fs::read(&args[2])?)?;
    let started = Instant::now();
    let plan = ScenePlan::from_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )?;
    let admission_s = started.elapsed().as_secs_f64();
    let t = Instant::now();
    let cpu = plan.prepare_forward(0)?;
    let cpu_preparation_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let compact = plan
        .prepare_device_forward(0)?
        .ok_or("scene needs host preparation")?;
    let compact_preparation_s = t.elapsed().as_secs_f64();
    let ptx = fs::read(&args[1])?;
    let t = Instant::now();
    let mut arena = KernelArena::create(0)?;
    let context_s = t.elapsed().as_secs_f64();
    let work = (|| -> Result<Value, Box<dyn Error>> {
        let result = setup::diagnose_in_arena(&mut arena, &compact, &ptx, None)?;
        let mut checks = BTreeMap::new();
        let arrays = &result.arrays;
        for (name, values) in [
            ("mass", &cpu.mesh.mass),
            ("ie", &cpu.mesh.ie),
            ("sh", &cpu.mesh.sh),
            ("loss", &cpu.mesh.loss),
            ("copper_loss", &cpu.mesh.copper_loss),
            ("dielectric_loss", &cpu.mesh.dielectric_loss),
            ("widths", &cpu.mesh.widths),
            ("port_g", &cpu.g_geometry),
        ] {
            checks.insert(
                name,
                compare64(values.iter().copied(), &arrays[name], values.len()),
            );
        }
        for (name, values) in [
            ("widths32", &cpu.widths),
            ("ie32", &cpu.ie),
            ("sh32", &cpu.sh),
            ("ca32", &cpu.ca),
            ("cb32", &cpu.cb),
            ("profiles32", &cpu.profiles),
        ] {
            checks.insert(name, compare32(values, &arrays[name]));
        }
        let dt = cpu.dt;
        checks.insert(
            "ca64",
            compare64(
                cpu.mesh
                    .loss
                    .iter()
                    .map(|rate| (1. - dt * rate / 2.) / (1. + dt * rate / 2.)),
                &arrays["ca64"],
                cpu.mesh.loss.len(),
            ),
        );
        checks.insert(
            "cb64",
            compare64(
                cpu.mesh.loss.iter().map(|rate| dt / (1. + dt * rate / 2.)),
                &arrays["cb64"],
                cpu.mesh.loss.len(),
            ),
        );
        checks.insert(
            "pec",
            json!({"passed":arrays["pec"]==cpu.mesh.pec,"count":cpu.mesh.pec.len()}),
        );
        let layout: Vec<_> = cpu
            .mesh
            .layout
            .v
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        checks.insert("layout", json!({"passed":arrays["layout"]==layout}));
        let indices: Vec<_> = cpu
            .indices
            .iter()
            .flat_map(|v| (*v as u64).to_ne_bytes())
            .collect();
        checks.insert(
            "port_indices",
            json!({"passed":arrays["port_indices"]==indices}),
        );
        checks.insert(
            "port_g32",
            compare32(
                &cpu.g,
                &compact
                    .g
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect::<Vec<_>>(),
            ),
        );
        if compact.correction.is_some() {
            let omega = metaclaw_harp::edge_hodge::curl_norm_bound(
                &cpu.mesh.layout,
                &cpu.mesh.ie,
                &cpu.mesh.sh,
                &cpu.mesh.widths,
                &cpu.mesh.pec,
            )? * dt;
            let gpu = result.resident.timings["omega_max_dt"]
                .as_f64()
                .ok_or("missing bound")?;
            checks.insert(
                "curl_bound",
                json!({"passed":omega.to_bits()==gpu.to_bits(),"cpu":omega,"gpu":gpu}),
            );
        }
        if args.len() == 5 {
            for (name, bytes) in arrays {
                fs::write(out.join(format!("{name}.bin")), bytes)?;
            }
        }
        let passed = checks.values().all(|v| v["passed"] == true);
        Ok(
            json!({"passed":passed,"checks":checks,"admission_s":admission_s,"cpu_preparation_s":cpu_preparation_s,"compact_preparation_s":compact_preparation_s,"context_s":context_s,"setup":result.resident.timings,"retained_bytes":result.resident.retained_bytes,"peak_bytes":result.resident.peak_bytes,"scope":"prepared arrays and certified bound; no propagation or physical qualification"}),
        )
    })();
    let cleanup = arena.close();
    cleanup?;
    let report = work?;
    fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&report)?)?;
    println!("{}", json!({"passed":report["passed"],"output":out}));
    if report["passed"] != true {
        return Err("GPU setup parity failed".into());
    }
    Ok(())
}
