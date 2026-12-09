//! A KiCad project folder in, an Altium Designer project out, through the Rust models (feature `kicad-model`).
//!
//! ```text
//! cargo run --release -p metaclaw-kicad-altium --features kicad-model --example kicad_project_to_altium -- \
//!     <project folder> <lib folder> <out folder> [--seed N] [--power-ports] [--font-size PT] [--dump]
//! ```
//!
//! The project folder and the library folder must share a parent folder (the KiCad library tables name the
//! libraries relative to the project, `${KIPRJMOD}/../lib`). Writes `<out>/<name>.PrjPcb`, one `.SchDoc` per sheet
//! instance, `<out>/<name>.PcbDoc`, `<out>/<name>.notes.json` and `<out>/<name>.summary.json`; with `--dump` also the
//! writer's inputs `<name>.board.json` and `<name>.schematic.json`. File I/O lives here, not in the library.

use metaclaw_kicad_altium::adapter::{
    ExportOptions, IdentifierSource, ProjectDocuments, compare_netlists, export_prepared,
    implied_netlist, prepare,
};
use metaclaw_kicad_altium::kicad_sch::{GlobalLabels, SchematicOptions};
use metaclaw_kicad_project::Limits;
use std::path::Path;
use std::time::Instant;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if pos.len() < 3 {
        eprintln!(
            "usage: kicad_project_to_altium <project folder> <lib folder> <out folder> [--seed N] [--power-ports] [--dump]"
        );
        std::process::exit(2);
    }
    let seed = args
        .iter()
        .position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1))
        .map(|s| s.parse::<u64>())
        .transpose()?
        .unwrap_or(20_261_115);
    let value_of = |flag: &str| args.iter().skip_while(|x| *x != flag).nth(1);
    let pos: Vec<&String> = pos
        .into_iter()
        .filter(|a| Some(*a) != value_of("--seed") && Some(*a) != value_of("--font-size"))
        .collect();
    let power_ports = args.iter().any(|a| a == "--power-ports");
    let dump = args.iter().any(|a| a == "--dump");
    let font_size = args
        .iter()
        .position(|a| a == "--font-size")
        .and_then(|i| args.get(i + 1))
        .map(|s| s.parse::<u32>())
        .transpose()?;
    let project_dir = Path::new(pos[0]).canonicalize()?;
    let lib_dir = Path::new(pos[1]).canonicalize()?;
    let out_dir = Path::new(pos[2]);
    let root = project_dir
        .parent()
        .ok_or("the project folder has no parent folder")?;
    if lib_dir.parent() != Some(root) {
        return Err("the project folder and the library folder must share a parent folder".into());
    }
    let folder = project_dir
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("project folder name")?
        .to_string();
    let lib = lib_dir
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("library folder name")?
        .to_string();

    let t0 = Instant::now();
    let ws = metaclaw_kicad_project::fs::read_workspace(
        root,
        &[folder.as_str(), lib.as_str()],
        &["__pycache__"],
        &Limits::default(),
    )?;
    let info = ws
        .projects()
        .into_iter()
        .find(|p| p.folder == folder)
        .ok_or("no KiCad project in the project folder")?;
    let name = info.name.clone();
    let missing = info.missing();
    for m in &missing {
        println!("missing: {m:?}");
    }
    let strip = |p: &str| {
        p.strip_prefix(&format!("{folder}/"))
            .unwrap_or(p)
            .to_string()
    };
    let t_read = t0.elapsed();
    // parse the documents (the caller of the library holds them parsed)
    let mut sheet_docs = Vec::new();
    for p in info.schematics() {
        let bytes = ws.get(p).ok_or("schematic not in the workspace")?;
        sheet_docs.push((strip(p), metaclaw_kicad::parse_bytes(bytes)?));
    }
    let board_doc = match &info.board {
        Some(b) => Some(metaclaw_kicad::parse_bytes(
            ws.get(b).ok_or("board not in the workspace")?,
        )?),
        None => None,
    };
    let pro_text = match &info.project_file {
        Some(p) => Some(String::from_utf8(
            ws.get(p)
                .ok_or("project file not in the workspace")?
                .to_vec(),
        )?),
        None => None,
    };
    let t_parse = t0.elapsed();
    let sheets: Vec<(&str, &metaclaw_kicad::Document)> =
        sheet_docs.iter().map(|(p, d)| (p.as_str(), d)).collect();
    let root_sch = info.root_schematic.as_deref().map(strip);
    let docs = ProjectDocuments {
        name: &name,
        project_file: pro_text.as_deref(),
        root_schematic: root_sch.as_deref(),
        sheets: &sheets,
        board: board_doc.as_ref(),
    };
    let opt = ExportOptions {
        ids: IdentifierSource::Seeded { seed },
        global_labels: if power_ports {
            GlobalLabels::PowerPorts
        } else {
            GlobalLabels::GlobalNetLabels
        },
        font_size: font_size.unwrap_or(metaclaw_kicad_altium::kicad_sch::DEFAULT_FONT_SIZE),
        ..Default::default()
    };
    let prepared = prepare(&docs)?;
    let t_prepare = t0.elapsed();
    let out = export_prepared(&name, &prepared, &opt)?;
    let t_export = t0.elapsed();
    std::fs::create_dir_all(out_dir)?;
    let mut sizes = Vec::new();
    for (path, bytes) in &out.files {
        std::fs::write(out_dir.join(path), bytes)?;
        sizes.push(serde_json::json!({"path": path, "bytes": bytes.len()}));
    }
    std::fs::write(
        out_dir.join(format!("{name}.notes.json")),
        serde_json::to_string_pretty(&out.notes)?,
    )?;
    // the netlist check without Altium (acceptance B)
    let mut netcheck = serde_json::Value::Null;
    if let (Some(k), Some(p)) = (&prepared.schematic, &prepared.sch_project) {
        let implied = implied_netlist(
            k,
            &SchematicOptions {
                global_labels: opt.global_labels,
                ..Default::default()
            },
        );
        let kicad = metaclaw_kicad_sch::build_netlist(p);
        let c = compare_netlists(&implied, &kicad);
        println!(
            "netlist check: exact {}, components KiCad {} implied {}, nets KiCad {} implied {}, several names {}, unnamed multi-pin {}",
            c.exact(),
            c.kicad_components,
            c.implied_components,
            c.kicad_nets,
            c.implied_nets,
            c.several_names,
            c.unnamed_multi_pin
        );
        netcheck = serde_json::to_value(&c)?;
    }
    if dump {
        if let Some(b) = &prepared.board {
            std::fs::write(
                out_dir.join(format!("{name}.board.json")),
                serde_json::to_string(b)?,
            )?;
        }
        if let Some(s) = &prepared.schematic {
            std::fs::write(
                out_dir.join(format!("{name}.schematic.json")),
                serde_json::to_string(s)?,
            )?;
        }
    }
    let summary = serde_json::json!({
        "project": name,
        "seed": seed,
        "global_labels": format!("{:?}", opt.global_labels),
        "missing_references": missing.len(),
        "counts": out.counts,
        "files": sizes,
        "notes": out.notes.len(),
        "netcheck": netcheck,
        "seconds": {
            "read_folder": t_read.as_secs_f64(),
            "parse": (t_parse - t_read).as_secs_f64(),
            "models_and_inputs": (t_prepare - t_parse).as_secs_f64(),
            "convert_and_write": (t_export - t_prepare).as_secs_f64(),
        }
    });
    std::fs::write(
        out_dir.join(format!("{name}.summary.json")),
        serde_json::to_string_pretty(&summary)?,
    )?;
    for f in &sizes {
        println!("{} {} bytes", f["path"], f["bytes"]);
    }
    println!(
        "{name}: {} sheets, {} schematic components, {} board components, {} nets, linked {}, unlinked {}, {} notes; read {:.2} s, parse {:.2} s, models {:.2} s, write {:.2} s",
        out.counts.sheets,
        out.counts.schematic_components,
        out.counts.board_components,
        out.counts.nets,
        out.counts.linked,
        out.counts.unlinked,
        out.notes.len(),
        t_read.as_secs_f64(),
        (t_parse - t_read).as_secs_f64(),
        (t_prepare - t_parse).as_secs_f64(),
        (t_export - t_prepare).as_secs_f64()
    );
    Ok(())
}
