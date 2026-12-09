//! HARP periodic-cell Direct solver: binary64 explicit Yee FDTD of a laterally
//! periodic dielectric height field at normal incidence.
//!
//! A supercell of `cells_x * cells_y` square dielectric columns on a flat base
//! plane is periodic in x and y, CPML-terminated in z and driven by a uniform
//! soft electric current sheet. A vacuum run on a 1x1 mesh column with the same
//! z grid, time step and step count gives the incident reference; every output
//! is a ratio to it. Request/result contracts: `metaclaw.harp-periodic-cell-request/1`
//! and `metaclaw.harp-periodic-cell-result/1` (see `periodic_cell/README.md`).
//! A completed run is discrete-model evidence; it is not a finite-aperture,
//! curved-surface or oblique-incidence solve.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

pub mod analysis;
pub mod diagnostics;
pub mod layout;
pub mod request;
pub mod solver;

pub use analysis::{Analysis, BACKEND, RESULT_SCHEMA};
pub use layout::Layout;
pub use request::{Polarization, REQUEST_SCHEMA, Request, parse_request};

use serde_json::{Value, json};
use std::{fs, io::Write, path::Path, time::Instant};

/// Maximum accepted request file size.
pub const MAX_REQUEST_BYTES: u64 = 16 * 1024 * 1024;

/// A validated request with its derived geometry.
pub struct Prepared {
    pub request: Request,
    pub layout: Layout,
    pub spectrum: Vec<f64>,
    /// Volume DFT sampling stride in steps (see [`volume_dft_stride`]).
    pub volume_dft_stride: usize,
}

/// Largest stride `D` with a volume DFT sampling rate `1/(D dt)` of at least
/// ten times the highest significant frequency (the larger of the top
/// requested frequency and `carrier + 8/(2 pi sigma_s)`). The rectangle-rule
/// DFT of a band-limited signal is exact up to aliases at `f +- k/(D dt)`,
/// which lie far outside the source band.
pub fn volume_dft_stride(r: &Request, l: &Layout) -> usize {
    let band = r.carrier_hz + 8.0 / (2.0 * std::f64::consts::PI * r.sigma_s);
    let f_top = r.frequencies_hz.iter().copied().fold(band, f64::max);
    ((1.0 / (l.dt * 10.0 * f_top)).floor() as usize).max(1)
}

/// Parse and admit a request (contract, ranges, plane layout, cell budget,
/// source spectrum). Every failure here is a refusal.
pub fn prepare(bytes: &[u8]) -> Result<Prepared, String> {
    let request = parse_request(bytes)?;
    let layout = Layout::new(&request)?;
    let spectrum = layout::source_spectrum_relative(&request)?;
    let volume_dft_stride = volume_dft_stride(&request, &layout);
    Ok(Prepared {
        request,
        layout,
        spectrum,
        volume_dft_stride,
    })
}

/// Run the structure and reference simulations and analyse them.
pub fn run(p: &Prepared, progress: &mut dyn FnMut(&str)) -> Result<Analysis, String> {
    let start = Instant::now();
    let r = &p.request;
    let l = &p.layout;
    let (ppx, ppy, cx) = (r.per_pitch_x, r.per_pitch_y, r.cells_x);
    let heights = &r.heights_m;
    let structure_height = move |i: usize, j: usize| heights[i / ppx + cx * (j / ppy)];
    let materials = layout::Materials::new(r, l, l.nx, l.ny, &structure_height)?;
    let volume = r.volume_loss || r.write_volume_fields;
    let structure = solver::run(
        &solver::RunSpec {
            request: r,
            layout: l,
            materials: &materials,
            nx: l.nx,
            ny: l.ny,
            threads: r.threads,
            fixed_steps: None,
            volume,
            volume_stride: p.volume_dft_stride,
        },
        progress,
    )?;
    let vacuum = layout::Materials::new(r, l, 1, 1, &|_, _| 0.0)?;
    let reference = solver::run(
        &solver::RunSpec {
            request: r,
            layout: l,
            materials: &vacuum,
            nx: 1,
            ny: 1,
            threads: 1,
            fixed_steps: Some(structure.steps),
            volume: false,
            volume_stride: 1,
        },
        &mut |_| {},
    )?;
    analysis::analyse(
        r,
        l,
        &materials,
        &p.spectrum,
        &structure,
        &reference,
        p.volume_dft_stride,
        start.elapsed().as_secs_f64(),
    )
}

/// Worker failure with its process exit code (2 = refusal, 1 = run failure).
#[derive(Debug)]
pub struct WorkerError {
    pub exit_code: i32,
    pub message: String,
}

fn refuse(message: String) -> WorkerError {
    WorkerError {
        exit_code: 2,
        message,
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn json_bytes(v: &Value) -> Vec<u8> {
    let mut out = serde_json::to_vec_pretty(v).unwrap_or_default();
    out.push(b'\n');
    out
}

/// File-bound worker: read `request`, refuse or create `output`, run, and
/// write `request.json`, optional dumps and finally `result.json`.
pub fn run_worker(
    request: &Path,
    output: &Path,
    progress: &mut dyn FnMut(&str),
) -> Result<Value, WorkerError> {
    let size = fs::metadata(request)
        .map_err(|e| refuse(format!("cannot read request {}: {e}", request.display())))?
        .len();
    if size > MAX_REQUEST_BYTES {
        return Err(refuse(format!("request exceeds {MAX_REQUEST_BYTES} bytes")));
    }
    let bytes = fs::read(request)
        .map_err(|e| refuse(format!("cannot read request {}: {e}", request.display())))?;
    let prepared = prepare(&bytes).map_err(refuse)?;
    if output.exists() {
        return Err(refuse(format!(
            "output directory {} already exists",
            output.display()
        )));
    }
    fs::create_dir(output).map_err(|e| {
        refuse(format!(
            "cannot create output directory {}: {e}",
            output.display()
        ))
    })?;
    let fail = |message: String| -> WorkerError {
        let _ = write_new(
            &output.join("error.json"),
            &json_bytes(
                &json!({"schema": "metaclaw.harp-periodic-cell-error/1", "error": message}),
            ),
        );
        WorkerError {
            exit_code: 1,
            message,
        }
    };
    write_new(&output.join("request.json"), &bytes).map_err(fail)?;
    // A panic (the release profile unwinds) still leaves error.json behind.
    // Allocation failures do not unwind; the large allocations are fallible.
    let analysis =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&prepared, progress)))
            .unwrap_or_else(|payload| {
                let what = payload
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic".to_string());
                Err(format!("internal error: the run panicked: {what}"))
            })
            .map_err(fail)?;
    if let Some(b) = &analysis.exit_plane {
        write_new(&output.join("exit_plane.f64"), b).map_err(fail)?;
    }
    if let Some(b) = &analysis.volume {
        write_new(&output.join("volume_e.f64"), b).map_err(fail)?;
    }
    write_new(&output.join("result.json"), &json_bytes(&analysis.result)).map_err(fail)?;
    Ok(analysis.result)
}
