//! Diagnostic native full trajectory from a frozen preparation oracle. This
//! entrypoint explicitly does not claim migrated physical-model preparation.
use metaclaw_cuda::harp::CudaDirect;
use metaclaw_harp::{
    Layout, YeeCoefficients,
    direct::{Config, Copper, ModalReduction, Observer, Port, SurfaceMonitor},
    observe::Complex64 as C,
    output::{self, FluxTerm},
};
use serde_json::{Value, json};
use std::{
    error::Error,
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Reader {
    root: PathBuf,
    m: Value,
}
impl Reader {
    fn raw(&self, key: &str, dtype: &str) -> Result<Vec<u8>> {
        let row = &self.m["arrays"][key];
        if row["dtype"] != dtype {
            return Err(format!("dtype {key}").into());
        }
        let name = row["path"].as_str().ok_or("missing path")?;
        if Path::new(name).components().count() != 1 {
            return Err("nonlocal buffer path".into());
        }
        let p = self.root.join(name).canonicalize()?;
        if p.parent() != Some(self.root.as_path()) {
            return Err("buffer escaped root".into());
        }
        let bytes = fs::read(p)?;
        if row["bytes"].as_u64() != Some(bytes.len() as u64) {
            return Err("buffer length".into());
        }
        Ok(bytes)
    }
    fn f32(&self, k: &str) -> Result<Vec<f32>> {
        Ok(self
            .raw(k, "<f4")?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect())
    }
    fn f64(&self, k: &str) -> Result<Vec<f64>> {
        Ok(self
            .raw(k, "<f8")?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|x| f64::from_le_bytes(*x))
            .collect())
    }
    fn ids(&self, k: &str) -> Result<Vec<usize>> {
        self.raw(k, "<i8")?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|x| usize::try_from(i64::from_le_bytes(*x)).map_err(Into::into))
            .collect()
    }
    fn flags(&self, k: &str) -> Result<Vec<bool>> {
        let a = self.raw(k, "|u1")?;
        if a.iter().any(|x| *x > 1) {
            return Err("invalid flag".into());
        }
        Ok(a.iter().map(|x| *x != 0).collect())
    }
}
fn write(path: PathBuf, bytes: &[u8]) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}
fn f64bytes(a: &[f64]) -> Vec<u8> {
    a.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn complex(a: &[C]) -> Vec<u8> {
    a.iter()
        .flat_map(|x| [x.re.to_le_bytes(), x.im.to_le_bytes()].concat())
        .collect()
}

fn main() -> Result<()> {
    let started = Instant::now();
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: harp_prepared_run PREPARED.json PTX NEW_OUTPUT_DIR".into());
    }
    let manifest = Path::new(&args[1]).canonicalize()?;
    let root = manifest.parent().unwrap().to_path_buf();
    let r = Reader {
        root,
        m: serde_json::from_slice(&fs::read(&manifest)?)?,
    };
    if r.m["schema"] != "metaclaw.harp.prepared-oracle/1" || r.m["complete"] != true {
        return Err("incomplete preparation oracle".into());
    }
    let out = Path::new(&args[3]);
    fs::create_dir(out)?;
    let layout: Vec<_> = r
        .raw("layout", "<i4")?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect();
    let l = Layout {
        v: layout.try_into().map_err(|_| "layout length")?,
    };
    l.validate().map_err(|_| "layout validation")?;
    if l.count(true) > 10_000_000 || l.count(false) > 10_000_000 {
        return Err("diagnostic admission exceeds ten million unknowns per field".into());
    }
    let widths = r.f32("widths")?;
    let sh = r.f32("sh")?;
    let ie = r.f32("ie")?;
    let ca = r.f32("ca")?;
    let cb = r.f32("cb")?;
    let profiles = r.f32("profiles")?;
    let pec = r.raw("pec", "|u1")?;
    let pi = r.ids("indices")?;
    let pu = r.f64("port_mode_u")?;
    let zi = r.ids("port_zero_indices")?;
    let pulse = r.f64("pulse")?;
    let frequencies = r.f64("frequencies")?;
    if frequencies != [60e9] || pulse.len() != 23766 {
        return Err("frozen diagnostic frequency/step contract differs".into());
    }
    let ci = r.ids("skin_indices")?;
    let alpha = r.f64("skin_alpha")?;
    let beta = r.f64("skin_beta")?;
    let coupling = r.f64("skin_coupling")?;
    if alpha.len() != 12 {
        return Err("frozen pole contract differs".into());
    }
    let oo = r.ids("obs_offsets")?;
    let oi = r.ids("obs_indices")?;
    let oc = r.f64("obs_coefficients")?;
    let om = r.flags("obs_magnetic")?;
    let si = r.ids("mon_indices")?;
    let sm = r.flags("mon_magnetic")?;
    let ss = r.f64("mon_scales")?;
    let dt = r.m["dt"].as_f64().ok_or("dt")?;
    let config = Config {
        layout: l,
        coefficients: YeeCoefficients {
            widths: &widths,
            sh: &sh,
            ie: &ie,
            ca: &ca,
            cb: &cb,
            profiles: &profiles,
            pec: &pec,
        },
        dt,
        pulse: &pulse,
        frequencies: &frequencies,
        resistance: 50.,
        port: Port::Uniform {
            indices: &pi,
            u: &pu,
            metric: r.m["port_metric"].as_f64().ok_or("metric")?,
            zero_indices: &zi,
            reduction: ModalReduction::Cuda256,
        },
        copper: Some(Copper {
            indices: &ci,
            alpha: &alpha,
            beta: &beta,
            coupling: &coupling,
        }),
        observer: Some(Observer {
            offsets: &oo,
            indices: &oi,
            coefficients: &oc,
            magnetic: &om,
            frequencies: &frequencies,
        }),
        surface: Some(SurfaceMonitor {
            indices: &si,
            magnetic: &sm,
            scales: &ss,
        }),
        packed_cpml: true,
        lumped_elements: &[],
    };
    let mut solver = CudaDirect::new(config, &fs::read_to_string(&args[2])?, 0)?;
    let preparation_s = started.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({"stage":"prepared","seconds":preparation_s,"ne":l.count(true),"nh":l.count(false)})
    );
    // Bounded native blocks preserve every physical step and expose progress.
    let mut remaining = pulse.len();
    let mut completed = 0;
    while remaining > 0 {
        let count = remaining.min(512);
        solver.advance(count)?;
        remaining -= count;
        completed += count;
        if completed % 4096 == 0 {
            println!(
                "{}",
                json!({"stage":"propagation","completed_steps":completed})
            );
        }
    }
    let o = solver.outputs()?;
    let extraction = Instant::now();
    if o.completed_steps != 23766 || o.observer_samples.iter().any(|n| *n != 23766) {
        return Err("native sample count mismatch".into());
    }
    let rf = output::rf(o.port_dft[0], o.port_dft[1], o.port_dft[2], 50.)
        .map_err(|e| format!("RF {e:?}"))?;
    let fields = output::normalize_fields(
        &o.observer_dft,
        &o.observer_samples,
        o.completed_steps,
        rf.incident_spectrum,
    )
    .map_err(|e| format!("field {e:?}"))?;
    let terms = r.f64("mon_terms")?;
    let terms: Vec<_> = terms
        .as_chunks::<6>()
        .0
        .iter()
        .map(|t| FluxTerm {
            e: t[0] as usize,
            h0: t[1] as usize,
            h1: t[2] as usize,
            w0: t[3],
            w1: t[4],
            area: t[5],
        })
        .collect();
    let prad = output::closed_flux(&o.surface_dft, &terms).map_err(|e| format!("flux {e:?}"))?;
    let surf = &r.m["surface"];
    let loss_start = surf["loss_start"].as_u64().ok_or("loss_start")? as usize;
    let skin_start = surf["skin_start"].as_u64().ok_or("skin_start")? as usize;
    let mode_start = surf["mode_start"].as_u64().ok_or("mode_start")? as usize;
    let li = r.ids("mon_loss_indices")?;
    let losses = r.f64("mesh_dielectric_loss")?;
    let selected: Vec<_> = li.iter().map(|i| losses[*i]).collect();
    let pdiel = output::volume_loss(&o.surface_dft[loss_start..skin_start], &selected)
        .map_err(|e| format!("loss {e:?}"))?;
    let model: Value = serde_json::from_slice(&fs::read(r.root.join("model.json"))?)?;
    let poles: Vec<_> = model["constitutive"]["poles_per_s"]
        .as_array()
        .ok_or("poles")?
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let cu = output::copper_spectrum(
        &o.surface_dft[skin_start..mode_start],
        &o.copper_electric_endpoint,
        &o.copper_state,
        &alpha,
        &beta,
        &coupling,
        &poles,
        60e9,
        dt,
        23766,
    )
    .map_err(|e| format!("copper {e:?}"))?;
    let powers = output::normalized_powers(&rf, prad, cu.completed_power, pdiel)
        .map_err(|e| format!("powers {e:?}"))?;
    for (name, bytes) in [
        ("field_raw_dft.bin", complex(&o.observer_dft)),
        ("fields_incident_normalized.bin", complex(&fields)),
        ("surface_dft.bin", complex(&o.surface_dft)),
        ("port_dft.bin", complex(&o.port_dft)),
        ("copper_state.bin", f64bytes(&o.copper_state)),
        ("copper_endpoint.bin", f64bytes(&o.copper_electric_endpoint)),
        ("port_endpoint.bin", f64bytes(&o.port_electric_endpoint)),
        ("zero_endpoint.bin", f64bytes(&o.zero_electric_endpoint)),
        (
            "history.bin",
            f64bytes(&o.history.iter().flatten().copied().collect::<Vec<_>>()),
        ),
        ("copper_completed_dft.bin", complex(&cu.completed)),
        ("copper_truncated_dft.bin", complex(&cu.truncated)),
    ] {
        write(out.join(name), &bytes)?;
    }
    let extraction_s = extraction.elapsed().as_secs_f64();
    let cleanup = Instant::now();
    solver.close()?;
    let report = json!({"schema":"metaclaw.rust-frozen-prepared-run/1","completed":true,"native_steps":23766,"solve_counter":o.solve_counter,"field_points":5038,
        "prepared_manifest":manifest,"scope":"Rust native propagation and extraction from TEST-ONLY original prepared arrays; physical compiler and installed adoption not claimed",
        "preparation_s":preparation_s,"propagation_wall_s":o.propagation_wall_s,"cuda_event_s":o.propagation_gpu_s,"extraction_and_write_s":extraction_s,"cleanup_s":cleanup.elapsed().as_secs_f64(),"elapsed_before_receipt_s":started.elapsed().as_secs_f64(),
        "s11":[rf.s11.re,rf.s11.im],"zin":[rf.zin.re,rf.zin.im],"incident_spectrum":[rf.incident_spectrum.re,rf.incident_spectrum.im],"source_law_residual":rf.source_law_relative_residual,
        "powers":{"pinc":powers.incident,"pacc":powers.accepted,"prad":powers.radiation,"pcu":powers.copper,"pdiel":powers.dielectric,"closure":powers.closure},"explicit_cleanup":true});
    write(
        out.join("RESULT.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", report);
    Ok(())
}
