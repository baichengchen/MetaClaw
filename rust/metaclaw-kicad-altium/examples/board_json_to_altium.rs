//! KicadBoard JSON in, Altium project out (board only until the schematic crate is ready).
//!
//! ```text
//! cargo run -p metaclaw-kicad-altium --example board_json_to_altium -- <board.json> <out-dir> [<name>]
//! ```
//!
//! Writes `<out-dir>/<name>.PcbDoc` (PCB ASCII), `<out-dir>/<name>.PrjPcb` (holding the board) and
//! `<out-dir>/<name>.warnings.json`. File I/O lives here, not in the library.

use metaclaw_kicad_altium::{
    BoardOptions, Project, ProjectSettings, SeededIds, assign_unique_ids, convert_board,
    kicad_board_from_json, write_project,
};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: board_json_to_altium <board.json> <out-dir> [<name>]");
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let json = std::fs::read_to_string(&args[1])?;
    let kicad = kicad_board_from_json(&json)?;
    let name = args.get(3).cloned().unwrap_or_else(|| {
        if kicad.name.is_empty() {
            "board".into()
        } else {
            kicad.name.clone()
        }
    });
    let t_parse = t0.elapsed();
    let conv = convert_board(&kicad, &BoardOptions::default())?;
    let t_conv = t0.elapsed();
    let mut project = Project {
        variants: Default::default(),
        name: name.clone(),
        settings: ProjectSettings::default(),
        sheets: vec![],
        board: Some(conv.board),
        board_unique_id: String::new(),
        extra: vec![],
    };
    assign_unique_ids(&mut project, &mut SeededIds::new(20_261_114));
    let out = write_project(&project)?;
    let t_write = t0.elapsed();
    let dir = std::path::Path::new(&args[2]);
    std::fs::create_dir_all(dir)?;
    for (path, bytes) in &out.files {
        std::fs::write(dir.join(path), bytes)?;
        println!("{} {} bytes", dir.join(path).display(), bytes.len());
    }
    let mut warnings = conv.warnings;
    warnings.extend(out.warnings);
    let wj: Vec<serde_json::Value> = warnings
        .iter()
        .map(|w| serde_json::json!({"object": w.object, "message": w.message}))
        .collect();
    std::fs::write(
        dir.join(format!("{name}.warnings.json")),
        serde_json::to_string_pretty(&wj)?,
    )?;
    for w in &warnings {
        println!("warning: {}: {}", w.object, w.message);
    }
    let b = project.board.as_ref().expect("board");
    println!(
        "components {}, nets {}, tracks {}, vias {}, polygons {}, regions {}; parse {:.2} s, convert {:.2} s, write {:.2} s",
        b.components.len(),
        b.nets.len(),
        b.free.tracks.len(),
        b.free.vias.len(),
        b.polygons.len(),
        b.free.regions.len(),
        t_parse.as_secs_f64(),
        (t_conv - t_parse).as_secs_f64(),
        (t_write - t_conv).as_secs_f64()
    );
    Ok(())
}
