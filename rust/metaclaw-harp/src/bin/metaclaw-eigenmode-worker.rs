//! Explicit file-bound eigenmode worker; CUDA only, no CPU fallback.
#[cfg(feature = "canonical-cuda")]
#[path = "../eigenmode/cuda_owner.rs"]
mod cuda_owner;

use std::{io::Write, path::Path};

fn admit_reuse(value: Option<&std::ffi::OsStr>) -> Result<(), String> {
    match value {
        None => Ok(()),
        Some(value) if value == "0" => Ok(()),
        Some(value) if value == "1" => {
            Err("Eigenmode analysis does not support incremental device reuse.".into())
        }
        _ => Err("METACLAW_HARP_SESSION_RESIDENT requires 0 or 1.".into()),
    }
}

fn admit_http_reuse(value: Option<&std::ffi::OsStr>) -> Result<(), String> {
    match value {
        None => Ok(()),
        Some(value) if value == "0" => Ok(()),
        Some(value) if value == "1" => {
            Err("Eigenmode analysis does not support HTTP scene setup reuse.".into())
        }
        _ => Err("METACLAW_HARP_HTTP_SETUP_REUSE requires 0 or 1.".into()),
    }
}

fn run() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 2 {
        return Err("usage: metaclaw-eigenmode-worker REQUEST.json NEW_OUTPUT_DIRECTORY".into());
    }
    admit_reuse(std::env::var_os("METACLAW_HARP_SESSION_RESIDENT").as_deref())?;
    admit_http_reuse(std::env::var_os("METACLAW_HARP_HTTP_SETUP_REUSE").as_deref())?;
    let bytes = std::fs::read(&args[0]).map_err(|e| e.to_string())?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err("Eigenmode request exceeds 16 MiB.".into());
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| e.to_string())?
        .trim_start_matches('\u{feff}');
    let input = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let p = metaclaw_harp::eigenmode::prepare(&input)?;
    #[cfg(feature = "canonical-cuda")]
    cuda_owner::register()?;
    let output = Path::new(&args[1]);
    std::fs::create_dir(output)
        .map_err(|e| format!("Cannot create new eigenmode output directory: {e}"))?;
    std::fs::write(output.join("request.json"), bytes).map_err(|e| e.to_string())?;
    let result = metaclaw_harp::eigenmode::run_with_traces(
        &p,
        &mut |m| eprintln!("{m}"),
        &mut |data, dt_s, n_free| {
            let mut traces = std::io::BufWriter::new(
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(output.join("traces.bin"))
                    .map_err(|e| e.to_string())?,
            );
            for value in data.iter().flatten().flatten() {
                traces
                    .write_all(&value.to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
            traces.flush().map_err(|e| e.to_string())?;
            let meta = serde_json::json!({
                "dt_s":dt_s,"n_free":n_free,"steps_broadband":p.analysis.steps,
                "grid_cells_xyz":&p.mesh.layout.v[..3],
                "shape":[p.analysis.source_sets,p.analysis.probes,p.analysis.steps],
                "encoding":"little-endian float64 in source, probe, time order"
            });
            std::fs::write(
                output.join("traces.json"),
                serde_json::to_vec(&meta).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            Ok(())
        },
    );
    match result {
        Ok(result) => {
            for (n, field) in result.fields.iter().enumerate() {
                let mut file = std::io::BufWriter::new(
                    std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(output.join(format!("mode-{n:03}.bin")))
                        .map_err(|e| e.to_string())?,
                );
                for z in field.electric.iter().chain(&field.magnetic) {
                    file.write_all(&z.re.to_le_bytes())
                        .and_then(|_| file.write_all(&z.im.to_le_bytes()))
                        .map_err(|e| e.to_string())?;
                }
                file.flush().map_err(|e| e.to_string())?;
            }
            std::fs::write(
                output.join("result.json"),
                serde_json::to_vec_pretty(&result.report).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            println!("{}", output.join("result.json").display());
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::write(
                output.join("failure.json"),
                serde_json::to_vec_pretty(&serde_json::json!({"status":"failed","message":e}))
                    .unwrap(),
            );
            Err(e)
        }
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn http_scene_setup_reuse_is_refused_before_preparation() {
        use std::ffi::OsStr;

        assert!(super::admit_http_reuse(None).is_ok());
        assert_eq!(
            super::admit_http_reuse(Some(OsStr::new("1"))).unwrap_err(),
            "Eigenmode analysis does not support HTTP scene setup reuse."
        );
    }

    #[test]
    fn incremental_device_reuse_is_refused_before_preparation() {
        use std::ffi::OsStr;

        assert!(super::admit_reuse(None).is_ok());
        assert!(super::admit_reuse(Some(OsStr::new("0"))).is_ok());
        assert_eq!(
            super::admit_reuse(Some(OsStr::new("1"))).unwrap_err(),
            "Eigenmode analysis does not support incremental device reuse."
        );
    }
}
