//! Geometry-only inspection of an admitted native Floquet SCREEN request.
//!
//! No Plan, field arrays, source propagation, CUDA context or Maxwell solve is
//! constructed. Fractions are produced by the exact shared production helper.
use metaclaw_harp::floquet::{
    contract::{ModelKind, Request},
    geometry,
    worker::atomic_json,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const BACKEND: &str = "rust-harp-geometry-inspector-f64-cpu";
const MAX_INPUT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_MEMORY_BYTES: u64 = 512 * 1024 * 1024;
const MAX_WALL_SECONDS: f64 = 120.;
const GEOMETRY_TOLERANCE: f64 = 1e-10;

fn guard(start: Instant, wall: f64, out: &Path) -> Result<(), String> {
    if start.elapsed().as_secs_f64() > wall {
        return Err("geometry-only wall-time resource limit".into());
    }
    if out.join("CANCEL").exists() {
        return Err("geometry-only cancelled by owned CANCEL marker".into());
    }
    Ok(())
}

fn estimated_2d_bytes(input_bytes: u64, nx: usize, ny: usize) -> Result<u64, String> {
    let nxy = nx.checked_mul(ny).ok_or("geometry-only Nxy overflow")?;
    let fractions = nxy
        .checked_mul(24)
        .ok_or("geometry-only fraction byte overflow")?;
    let overhead = input_bytes
        .checked_mul(12)
        .and_then(|v| v.checked_add(8 * 1024 * 1024))
        .ok_or("geometry-only input/metadata memory overflow")?;
    (fractions as u64)
        .checked_add(overhead)
        .ok_or("geometry-only memory estimate overflow".into())
}

fn component_statistics(
    values: &[f64],
    nx: usize,
    ny: usize,
    expected_open: f64,
) -> Result<Value, String> {
    let nxy = nx.checked_mul(ny).ok_or("geometry-only Nxy overflow")?;
    if nx == 0 || ny == 0 || !nx.is_multiple_of(2) || !ny.is_multiple_of(2) || values.len() != nxy {
        return Err("geometry-only requires a complete even physical Nx/Ny grid".into());
    }
    if values.iter().any(|v| !v.is_finite() || *v < 0. || *v > 1.) {
        return Err(
            "geometry-only shared helper produced nonfinite/out-of-range material fraction".into(),
        );
    }
    let solid_mean = values.iter().sum::<f64>() / nxy as f64;
    let open_mean = 1. - solid_mean;
    let area_error = (open_mean - expected_open).abs();
    let mut translation_error = 0_f64;
    for j in 0..ny {
        for i in 0..nx {
            let shifted = (i + nx / 2) % nx + nx * ((j + ny / 2) % ny);
            translation_error = translation_error.max((values[i + nx * j] - values[shifted]).abs());
        }
    }
    Ok(
        json!({"solid_fraction_mean":solid_mean,"open_fraction_mean":open_mean,"expected_open_fraction":expected_open,
        "open_area_absolute_error":area_error,"half_cell_translation_max_absolute_error":translation_error,
        "tolerance":GEOMETRY_TOLERANCE,"passed":area_error<=GEOMETRY_TOLERANCE&&translation_error<=GEOMETRY_TOLERANCE,
        "positive_solid_supports":values.iter().filter(|&&v|v>0.).count(),
        "full_solid_samples":values.iter().filter(|&&v|v==1.).count(),
        "full_air_samples":values.iter().filter(|&&v|v==0.).count(),
        "partial_samples":values.iter().filter(|&&v|v>0.&&v<1.).count(),
        "minimum":values.iter().copied().fold(f64::INFINITY,f64::min),
        "maximum":values.iter().copied().fold(f64::NEG_INFINITY,f64::max),
        "support_rule":"exact fraction>0, including tiny positive fractions; no snap/threshold/pruning"}),
    )
}

fn finished_writer(mut writer: BufWriter<fs::File>) -> Result<(), String> {
    writer.flush().map_err(|e| e.to_string())?;
    writer.get_ref().sync_all().map_err(|e| e.to_string())
}

fn export(
    request: &Request,
    fractions: &[Vec<f64>; 3],
    out: &Path,
    start: Instant,
    wall: f64,
) -> Result<(), String> {
    let g = &request.grid;
    let mut csv = BufWriter::with_capacity(
        1024 * 1024,
        fs::File::create(out.join("material-fractions.csv")).map_err(|e| e.to_string())?,
    );
    writeln!(
        csv,
        "i,j,Ex_solid_fraction,Ey_solid_fraction,Ez_solid_fraction"
    )
    .map_err(|e| e.to_string())?;
    for j in 0..g.ny {
        if j % 64 == 0 {
            guard(start, wall, out)?;
        }
        for i in 0..g.nx {
            let q = i + g.nx * j;
            writeln!(
                csv,
                "{i},{j},{},{},{}",
                fractions[0][q], fractions[1][q], fractions[2][q]
            )
            .map_err(|e| e.to_string())?;
        }
    }
    finished_writer(csv)?;
    let mut svg = BufWriter::with_capacity(
        1024 * 1024,
        fs::File::create(out.join("material-slice.svg")).map_err(|e| e.to_string())?,
    );
    writeln!(svg,"<svg xmlns='http://www.w3.org/2000/svg' width='800' height='1386' viewBox='0 0 {} {}'><title>{} actual Ez dual-cell material fractions; geometry only; black solid, white air</title><g transform='scale({},{})'>",
        request.geometry.lx_mm,request.geometry.ly_mm,request.case_id,g.dx*1000.,g.dy*1000.).map_err(|e|e.to_string())?;
    let mut ppm = BufWriter::with_capacity(
        1024 * 1024,
        fs::File::create(out.join("material-slice.ppm")).map_err(|e| e.to_string())?,
    );
    writeln!(ppm, "P6\n{} {}\n255", g.nx, g.ny).map_err(|e| e.to_string())?;
    for display_j in 0..g.ny {
        if display_j % 64 == 0 {
            guard(start, wall, out)?;
        }
        let j = g.ny - 1 - display_j;
        for i in 0..g.nx {
            let shade = (255. * (1. - fractions[2][i + g.nx * j])).round() as u8;
            writeln!(svg,"<rect x='{i}' y='{display_j}' width='1' height='1' fill='rgb({shade},{shade},{shade})'/>").map_err(|e|e.to_string())?;
            ppm.write_all(&[shade; 3]).map_err(|e| e.to_string())?;
        }
    }
    writeln!(svg, "</g></svg>").map_err(|e| e.to_string())?;
    finished_writer(svg)?;
    finished_writer(ppm)?;
    guard(start, wall, out)
}

fn inspect(
    input: &Path,
    out: &Path,
    requested_wall: f64,
    requested_memory: u64,
    start: Instant,
) -> Result<Value, String> {
    let length = fs::metadata(input).map_err(|e| e.to_string())?.len();
    if length == 0 || length > MAX_INPUT_BYTES {
        return Err("geometry-only native input exceeds bounded JSON size".into());
    }
    let bytes = fs::read(input).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err("geometry-only native input changed beyond bounded JSON size".into());
    }
    let value: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let request = Request::from_json(&value)?;
    if request.control != ModelKind::Screen {
        return Err(
            "geometry-only inspector requires a native SCREEN request; controls cannot substitute"
                .into(),
        );
    }
    let wall = requested_wall.min(request.resources.max_wall_seconds);
    let memory = requested_memory.min(request.resources.max_memory_bytes);
    let g = &request.grid;
    let estimate = estimated_2d_bytes(bytes.len() as u64, g.nx, g.ny)?;
    if estimate > memory {
        return Err(format!(
            "geometry-only resource refusal: bounded 2D estimate{estimate} exceeds cap{memory}"
        ));
    }
    guard(start, wall, out)?;
    fs::write(out.join("request.json"), &bytes).map_err(|e| e.to_string())?;
    atomic_json(
        &out.join("state.json"),
        &json!({"status":"geometry_lowering","accepted":false,"backend":BACKEND,"estimated_2d_peak_bytes":estimate,"field_solver_executed":false,"gpu_context_created":false}),
    )?;
    let fractions = geometry::component_material_fractions(&request.geometry, g.nx, g.ny);
    guard(start, wall, out)?;
    let expected = request.geometry.analytic_open_area_fraction();
    let components = fractions
        .iter()
        .map(|v| component_statistics(v, g.nx, g.ny, expected))
        .collect::<Result<Vec<_>, _>>()?;
    let passed = components.iter().all(|v| v["passed"] == true);
    export(&request, &fractions, out, start, wall)?;
    Ok(
        json!({"schema":"metaclaw.harp-floquet-geometry-inspection/1","status":if passed{"completed_geometry_only"}else{"failed_geometry_checks"},
        "accepted":false,"structural_geometry_checks_passed":passed,"fundamental_s":null,"power":null,"microdoppler_reduction_db":null,
        "backend":BACKEND,"executor":"native Rust CPU binary64 shared HARP geometry lowering only; no Direct field/source/CPML/DFT solve",
        "native_executable":std::env::current_exe().ok().map(|v|v.to_string_lossy().to_string()),
        "request_schema":value["schema"],"request_backend_not_executed":value["backend"],"request_path":input,"input_echo":"request.json",
        "case_id":request.case_id,"control_id":null,"geometry_mm":value["geometry_mm"],"material_assumptions":value["materials"],
        "physical_mesh":{"nx":g.nx,"ny":g.ny,"nz_not_allocated":g.nz,"dx_m":g.dx,"dy_m":g.dy,"dz_m_not_allocated":g.dz,
            "max_step_mm":request.mesh_max_mm,"period_m":[request.geometry.lx_m(),request.geometry.ly_m()]},
        "sample_coordinates":{"origin_xy_m":[-request.geometry.lx_m()/2.,-request.geometry.ly_m()/2.],
            "component_order":["Ex","Ey","Ez"],"component_xy_offsets_in_cells":[[0.5,0.],[0.,0.5],[0.,0.]],
            "equation":"x=origin_x+(i+offset_x)*dx; y=origin_y+(j+offset_y)*dy; exact periodic dual-cell averages",
            "no_repeated_periodic_endpoints":true,"svg_and_rgb_rows":"display_y=Ny-1-j; all physical XY samples retained"},
        "components":components,"half_translation_cells":[g.nx/2,g.ny/2],"analytic_open_fraction":expected,
        "resources":{"max_wall_seconds":wall,"max_memory_bytes":memory,"estimated_2d_peak_bytes":estimate,
            "memory_estimate_scope":"three full binary64 XY arrays, bounded input/JSON metadata and streaming buffers; no3Dloss/fieldarrays",
            "external_process_peak_and_hard_cap":"outer CPU-only owner records actual OS memory/time and enforces caps"},
        "artifacts":{"fractions_csv":"material-fractions.csv","all_cell_ez_svg":"material-slice.svg","native_ez_rgb_ppm":"material-slice.ppm"},
        "precision":"binary64 exact shared production geometry helper; original tiny positive fractions retained",
        "field_solver_executed":false,"gpu_context_created":false,"wall_seconds":start.elapsed().as_secs_f64(),
        "qualification":"structural geometry evidence only; no control, source, propagation, convergence, physical acceptance or GPU allocation qualification"}),
    )
}

fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 4 {
        return Err("usage: floquet_geometry ABS_REQUEST.json FRESH_ABS_OUTPUT MAX_WALL_SECONDS MAX_MEMORY_BYTES".into());
    }
    let input = PathBuf::from(&args[0]);
    let out = PathBuf::from(&args[1]);
    if !input.is_absolute() || !out.is_absolute() {
        return Err("geometry-only input/output paths must be absolute".into());
    }
    let wall = args[2]
        .parse::<f64>()
        .map_err(|_| "invalid geometry-only wall cap")?;
    let memory = args[3]
        .parse::<u64>()
        .map_err(|_| "invalid geometry-only memory cap")?;
    if !wall.is_finite()
        || wall <= 0.
        || wall > MAX_WALL_SECONDS
        || memory == 0
        || memory > MAX_MEMORY_BYTES
    {
        return Err("geometry-only caps must be positive and no greater than120s/512MiB".into());
    }
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::create_dir(&out).map_err(|e| {
        format!("preserve existing output; cannot exclusively claim new geometry directory: {e}")
    })?;
    let start = Instant::now();
    match inspect(&input, &out, wall, memory, start) {
        Ok(report) => {
            atomic_json(&out.join("result.json"), &report)?;
            let passed = report["structural_geometry_checks_passed"] == true;
            atomic_json(
                &out.join("state.json"),
                &json!({"status":report["status"],"completed":true,"accepted":false,
                "structural_geometry_checks_passed":passed,"field_solver_executed":false,"gpu_context_created":false}),
            )?;
            if !passed {
                return Err("geometry-only area/halftranslation criteria failed".into());
            }
            Ok(())
        }
        Err(reason) => {
            atomic_json(
                &out.join("result.json"),
                &json!({"schema":"metaclaw.harp-floquet-geometry-inspection/1","status":"failed_geometry_inspection",
                "accepted":false,"backend":BACKEND,"failure_reasons":[reason],"fundamental_s":null,"power":null,
                "field_solver_executed":false,"gpu_context_created":false,"wall_seconds":start.elapsed().as_secs_f64()}),
            )?;
            atomic_json(
                &out.join("state.json"),
                &json!({"status":"failed_geometry_inspection","completed":true,"accepted":false,
                "field_solver_executed":false,"gpu_context_created":false}),
            )?;
            Err(reason)
        }
    }
}

fn main() {
    if let Err(reason) = run() {
        eprintln!("{reason}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_admission_counts_only_bounded_2d_arrays_and_refuses_overflow() {
        assert_eq!(
            estimated_2d_bytes(100, 4, 6).unwrap(),
            24 * 24 + 1200 + 8 * 1024 * 1024
        );
        assert!(estimated_2d_bytes(1, usize::MAX, 2).is_err());
        assert!(estimated_2d_bytes(u64::MAX, 4, 6).is_err());
    }

    #[test]
    fn exact_supports_and_translation_keep_tiny_values_and_refuse_nonfinite() {
        let tiny = f64::from_bits(1);
        let values = [tiny, 1., 1., tiny];
        let v = component_statistics(&values, 2, 2, 0.5).unwrap();
        assert_eq!(v["positive_solid_supports"], 4);
        assert_eq!(v["partial_samples"], 2);
        assert_eq!(v["passed"], true);
        assert!(component_statistics(&[f64::NAN; 4], 2, 2, 0.5).is_err());
        assert!(component_statistics(&values, 1, 4, 0.5).is_err());
    }
}
