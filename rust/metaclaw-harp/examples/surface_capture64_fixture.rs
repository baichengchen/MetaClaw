//! Tiny vacuum source/capture validation. Not an aperture simulation.
use metaclaw_harp::{
    incident_field::Dipole,
    physical::{CpmlSettings, boundary64::exterior_cpml, sampler64::PhysicalSampler64},
    source_transport64::{DipoleTfsf64, SourceBudget64},
    surface_capture_exec64::{CaptureBudget64, SurfaceCapture64},
    yee_transport64::DielectricYee64,
};
use rustfft::num_complex::Complex64 as C;
use serde_json::json;
use std::{io::Write, path::Path, time::Instant};
fn new_json(path: &Path, value: serde_json::Value) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(&serde_json::to_vec_pretty(&value)?)?;
    file.sync_all()?;
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args().nth(1).ok_or("output directory required")?;
    let out = Path::new(&out);
    std::fs::create_dir_all(out)?;
    let start = Instant::now();
    let axes: [Vec<f64>; 3] =
        core::array::from_fn(|_| (0..=24).map(|i| i as f64 * 0.00025).collect());
    let dt = 0.25e-12;
    let map = |e| format!("{e:?}");
    let cpml = exterior_cpml(
        &axes,
        dt,
        [[2; 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .map_err(map)?;
    let sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false).map_err(map)?;
    let dipole = Dipole::from_power(
        [0.0025, 0.0025, -5.],
        60e9,
        1.,
        [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
        "raw surface capture validation fixture; ideal dipole, not measured radar",
    )?;
    let source_bounds = [[axes[0][5], axes[0][19]]; 3];
    let run_ref = out.join("run_inputs.json");
    new_json(
        &run_ref,
        json!({"schema":"metaclaw.harp.surface-capture-fixture/1","scope":"small vacuum validation, not metasurface result","axes_m":axes,"materials":[],"geometry":[],"dt_s":dt,"frequency_hz":60e9,"source_position_m":dipole.position_m(),"source_moment_c_m":dipole.moment_c_m().map(|z|[z.re,z.im]),"source_bounds_m":source_bounds,"cpml_layers":[[2,2],[2,2],[2,2]],"cpml_parameters":{"reflection":1e-8,"kappa":3.,"alpha_rate":0.,"grading_order":3.},"source_snapshot_status":"development working tree, not frozen publication replay","physical_qualification_passed":false}),
    )?;
    let mut source = DipoleTfsf64::prepare(
        &axes,
        &sampler,
        &cpml,
        dt,
        dipole,
        source_bounds,
        SourceBudget64 {
            max_candidates: 1_000_000,
            max_bytes: 10_000_000,
            max_steps: 64,
        },
    )
    .map_err(map)?;
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &cpml,
        dt,
        [7, 6, 8],
        127,
        10_000_000,
        1_000_000,
    )
    .map_err(map)?;
    source.initialize(&mut run).map_err(map)?;
    let mut capture = SurfaceCapture64::new(
        &run,
        &source,
        [[8, 16]; 3],
        CaptureBudget64 {
            max_traces: 10000,
            max_samples: 32,
            segment: 31,
            max_bytes: 1_000_000,
        },
    )
    .map_err(map)?;
    let mut files = Vec::new();
    for window in 1..=2 {
        for _ in 0..32 {
            source.advance(&mut run).map_err(map)?;
            capture.push(&run).map_err(map)?;
        }
        capture.finish_window(&run).map_err(map)?;
        let path = out.join(format!("window{window}.scap"));
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        let mut writer = std::io::BufWriter::new(file);
        let written = capture.write_window(
            &mut writer,
            1_000_000,
            1_000_000,
            &run_ref.to_string_lossy(),
        )?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        if writer.get_ref().metadata()?.len() != written {
            return Err("capture output length mismatch".into());
        }
        files.push(
            json!({"path":path,"output_bytes":written,"manifest":capture.manifest().map_err(map)?}),
        );
        if window == 1 {
            capture.begin_next_window(&run).map_err(map)?;
        }
    }
    let comparison = capture.comparison([1e-12, 1e-15]).map_err(map)?;
    let receipt = json!({"schema":"metaclaw.harp.surface-capture-validation/1","charged_allocation_bytes":capture.allocated_bytes(),"trace_count":capture.plan().traces(),"files":files,"relative_e_window_change":comparison.relative_e_l2,"relative_h_window_change":comparison.relative_h_l2,"norm":"separate unweighted SI native-trace L2, intentional face duplicates","elapsed_s":start.elapsed().as_secs_f64(),"os_rss_limit_enforced":false,"physical_qualification_passed":false,"note":"two short windows validate capture execution, not settled physical fields"});
    new_json(&out.join("receipt.json"), receipt.clone())?;
    println!("{}", receipt);
    Ok(())
}
