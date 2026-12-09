//! Algebraic network post-processing; never starts a solver.
#[cfg(feature = "std")]
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(not(feature = "std"))]
fn main() {
    eprintln!("metaclaw-network-tool requires the std feature");
    std::process::exit(1);
}

#[cfg(feature = "std")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use metaclaw_harp::network::{io, touchstone};
    use serde_json::{Value, json};
    use std::{fs, io::Write, path::Path};

    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Usage: metaclaw-network-tool INPUT OUTPUT [--operations FILE.json] [--format ri|ma|db] [--representation s|z|y] [--sources FILE.json]\nINPUT: layout dataset /2 or /3, layout result envelope, network JSON, Touchstone .sNp or v2 .ts. Each input file is limited to 64 MiB.\nOUTPUT: .json or Touchstone .sNp; .ts output is unsupported and existing outputs are refused.\nOperations JSON is an ordered array with kinds renormalize, embed, deembed, embed_delay, deembed_delay, mixed_mode. Port indices are zero based.\n--sources writes only stored-response superposition JSON and cannot be combined with --operations.\nZ/Y and mixed-mode output require .json; wave conventions and mode order are explicit in JSON."
        );
        return Ok(());
    }
    if args.len() < 2 {
        return Err("INPUT and OUTPUT are required".into());
    }
    let input_path = Path::new(&args[0]);
    let output_path = Path::new(&args[1]);
    let mut operations_path = None;
    let mut sources_path = None;
    let mut representation = "s";
    let mut format = touchstone::Format::Ri;
    let mut i = 2;
    while i < args.len() {
        let value = args.get(i + 1).ok_or("Each option requires a value")?;
        match args[i].as_str() {
            "--operations" if operations_path.is_none() => operations_path = Some(value),
            "--sources" if sources_path.is_none() => sources_path = Some(value),
            "--representation" => {
                if !matches!(value.as_str(), "s" | "z" | "y") {
                    return Err("Representation must be s, z or y".into());
                }
                representation = value;
            }
            "--format" => {
                format = match value.as_str() {
                    "ri" => touchstone::Format::Ri,
                    "ma" => touchstone::Format::Ma,
                    "db" => touchstone::Format::Db,
                    _ => return Err("Format must be ri, ma or db".into()),
                }
            }
            _ => return Err(format!("Unsupported or repeated option {}", args[i]).into()),
        }
        i += 2;
    }
    let output_json = output_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if !output_json && representation != "s" {
        return Err("Z/Y output requires a .json output path".into());
    }
    if sources_path.is_some()
        && (operations_path.is_some() || !output_json || representation != "s")
    {
        return Err(
            "Stored source reweighting requires JSON output without network operations".into(),
        );
    }
    let input = read_text(input_path)?;
    let value: Option<Value> = if input.trim_start().starts_with('{') {
        Some(serde_json::from_str(&input)?)
    } else {
        None
    };
    let network = if let Some(value) = &value {
        io::from_json(value)?
    } else {
        touchstone::read(&input, touchstone_input_ports(input_path)?)?
    };
    let operations = operations_path
        .map(|path| -> Result<Value, Box<dyn std::error::Error>> {
            Ok(serde_json::from_str(&read_text(Path::new(path))?)?)
        })
        .transpose()?
        .unwrap_or_else(|| json!([]));
    let output = if let Some(path) = sources_path {
        let request: Value = serde_json::from_str(&read_text(Path::new(path))?)?;
        let weighted = io::reweight_for_network_json(&network, &request)?;
        format!("{}\n", serde_json::to_string_pretty(&weighted)?)
    } else {
        let transformed = io::apply_operations(&network, &operations)?;
        let provenance = value.as_ref().map(|v| io::provenance(v,&input_path.to_string_lossy())).unwrap_or_else(|| json!({"source_path":input_path.to_string_lossy(),"source_format":"Touchstone","physical_qualification":"not inferred"}));
        if output_json {
            format!(
                "{}\n",
                serde_json::to_string_pretty(&io::to_json(
                    &transformed,
                    provenance,
                    operations,
                    representation
                )?)?
            )
        } else {
            if io::mixed_mode_order(
                transformed.ports,
                provenance.get("source_mixed_mode_order"),
                &operations,
            )?
            .is_some()
            {
                return Err("Mixed-mode Touchstone metadata is unsupported; write JSON to retain the mode order".into());
            }
            if touchstone_ports(output_path)? != transformed.ports {
                return Err("Output .sNp port count differs from network".into());
            }
            touchstone::write(&transformed, format)?
        }
    };
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output_path)?;
    if let Err(error) = file
        .write_all(output.as_bytes())
        .and_then(|()| file.sync_all())
    {
        drop(file);
        let _ = fs::remove_file(output_path);
        return Err(error.into());
    }
    println!("Wrote {} without a new solver run", output_path.display());
    Ok(())
}

#[cfg(feature = "std")]
fn read_text(path: &std::path::Path) -> Result<String, Box<dyn std::error::Error>> {
    use std::io::Read;
    const MAX_BYTES: u64 = 64 * 1024 * 1024;
    let file = std::fs::File::open(path)?;
    if file.metadata()?.len() > MAX_BYTES {
        return Err("Network input exceeds the 64 MiB file limit".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("Network input exceeds the 64 MiB file limit".into());
    }
    Ok(String::from_utf8(bytes)?)
}

#[cfg(feature = "std")]
fn touchstone_ports(path: &std::path::Path) -> Result<usize, Box<dyn std::error::Error>> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let count = extension
        .strip_prefix('s')
        .and_then(|s| s.strip_suffix('p'))
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0 && *n <= 256)
        .ok_or("Touchstone files require an .sNp extension with a valid port count")?;
    Ok(count)
}

#[cfg(feature = "std")]
fn touchstone_input_ports(
    path: &std::path::Path,
) -> Result<Option<usize>, Box<dyn std::error::Error>> {
    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("ts"))
    {
        // A .ts file has no port-count suffix; the v2 header must supply it.
        Ok(None)
    } else {
        touchstone_ports(path).map(Some)
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn touchstone_extension_and_v2_header_bind_port_count() {
        use metaclaw_harp::network::touchstone;
        assert_eq!(touchstone_input_ports(Path::new("input.TS")).unwrap(), None);
        assert_eq!(
            touchstone_input_ports(Path::new("input.s3p")).unwrap(),
            Some(3)
        );
        assert!(touchstone_input_ports(Path::new("input.txt")).is_err());
        assert!(touchstone_ports(Path::new("output.ts")).is_err());
        let text = "[Version] 2.0\n# Hz S RI R 50\n[Number of Ports] 1\n[Number of Frequencies] 1\n[Network Data]\n1000000000 0.2 0.1\n[End]\n";
        let loaded =
            touchstone::read(text, touchstone_input_ports(Path::new("input.ts")).unwrap()).unwrap();
        assert_eq!(loaded.ports, 1);
        assert!(touchstone::read(text, Some(2)).is_err());
    }
}
