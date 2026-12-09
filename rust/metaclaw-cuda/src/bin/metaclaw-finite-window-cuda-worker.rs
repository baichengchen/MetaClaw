//! Separate trusted FP64 CUDA family endpoint. CPU worker/profile unchanged.
use metaclaw_cuda::{driver, float64::session::CudaFactory};
use metaclaw_harp::whole_device::{
    protocol::{self, emit, object, size, text},
    window_family_worker, worker,
};
use serde_json::{Value, json};
use std::{
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
fn path(c: &Value, key: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(text(c, key)?);
    if !p.is_absolute() {
        return Err("absolute trusted CUDA path required".into());
    }
    worker::checked(&p)?;
    p.canonicalize().map_err(|e| e.to_string())
}
fn run(config_path: &Path, root: &Path, out: protocol::Output) -> Result<(), String> {
    let c = worker::read_configuration(config_path)?;
    object(
        &c,
        &[
            "schema",
            "family_config_path",
            "ptx_path",
            "device_ordinal",
            "allocation_cap_bytes",
            "reserve_device_bytes",
        ],
    )?;
    if c["schema"] != "metaclaw.finite-window-cuda-launch/1" {
        return Err("CUDA family launch schema".into());
    }
    let family = path(&c, "family_config_path")?;
    let ptx_path = path(&c, "ptx_path")?;
    let ordinal = c["device_ordinal"]
        .as_u64()
        .and_then(|x| i32::try_from(x).ok())
        .ok_or("CUDA device ordinal")?;
    let cap = size(&c, "allocation_cap_bytes", 1 << 20, 2usize << 30)?;
    let reserve = size(&c, "reserve_device_bytes", 64 << 20, 16usize << 30)?;
    let f = worker::read_configuration(&family)?;
    if f["device"] != "cuda" || f["precision"] != "float64" {
        return Err("CUDA family profile precision/device".into());
    }
    let metadata = std::fs::metadata(&ptx_path).map_err(|e| e.to_string())?;
    if metadata.len() == 0 || metadata.len() > 64 << 20 {
        return Err("bounded nonempty FP64 PTX required".into());
    }
    let ptx = std::fs::read_to_string(&ptx_path).map_err(|e| e.to_string())?;
    for name in [
        "harp_f64_h",
        "harp_f64_e",
        "harp_f64_port",
        "harp_f64_local_apply",
        "harp_f64_observe",
    ] {
        if !ptx.contains(name) {
            return Err("FP64 PTX entrypoint roster".into());
        }
    }
    // Readiness context is explicitly closed before any numerical context is
    // created. Its current observation cannot reserve memory from foreign work.
    let resource =
        driver::resource_probe(ordinal).map_err(|e| format!("CUDA resource probe {e:?}"))?;
    let available = resource.free_bytes.saturating_sub(reserve).min(cap);
    if available < 1 << 20 {
        return Err("insufficient CUDA headroom".into());
    }
    let identity = json!({"package_identity":f["package_identity"],"numerical_runtime":"rust","device":"cuda","precision":"float64/complex128","cpu_threads":1,"worker_profile":"finite_window_family_cuda","device_ordinal":ordinal,"device_name":resource.device_name,"device_uuid":resource.device_uuid,"ptx_path":ptx_path,"ptx_bytes":metadata.len(),"explicit_allocation_cap_bytes":cap,"reserve_device_bytes":reserve});
    let factory = CudaFactory {
        ptx: &ptx,
        device: ordinal,
        allocation_cap: cap,
        reserve_bytes: reserve,
    };
    window_family_worker::run_with_backend(&family, root, out, &factory, &identity)
}
fn main() {
    let out = Arc::new(Mutex::new(io::stdout()));
    let a: Vec<_> = std::env::args_os().collect();
    let result = if a.len() == 3 {
        run(Path::new(&a[1]), Path::new(&a[2]), out.clone())
    } else {
        Err("usage: metaclaw-finite-window-cuda-worker TRUSTED_LAUNCH.json NEW_SESSION".into())
    };
    if let Err(error) = result {
        let _ = emit(
            &out,
            &json!({"event":"fatal","error":error,"physical_convergence":"not_established"}),
        );
        std::process::exit(1);
    }
}
