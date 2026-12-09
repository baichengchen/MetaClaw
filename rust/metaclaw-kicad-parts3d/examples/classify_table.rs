//! Print the classification table of one or more boards: footprint reference, library id, family, kind,
//! confidence, rule, dimensions (body w x l, height and its source), and the fallback reason of boxes.
//!
//! ```text
//! cargo run -p metaclaw-kicad-parts3d --release --features pcb --example classify_table -- <board.kicad_pcb>... [--summary]
//! ```
//!
//! With `--summary` only the per-board counts (parts per family, recognised / box / no body) are printed.

use std::collections::BTreeMap;
use std::time::Instant;

use metaclaw_kicad_parts3d::{BuildOptions, Family, PartsScene, input_from_board};
use metaclaw_kicad_pcb::{Board, ItemKind, ItemRef, item_id_of};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let summary = args.iter().any(|a| a == "--summary");
    let boards: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if boards.is_empty() {
        eprintln!("usage: classify_table <board.kicad_pcb>... [--summary]");
        std::process::exit(2);
    }
    let mut failed = false;
    for path in boards {
        if let Err(e) = one(path, summary) {
            eprintln!("{path}: {e}");
            failed = true;
        }
    }
    if failed {
        std::process::exit(1);
    }
}

fn one(path: &str, summary: bool) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let doc = metaclaw_kicad::parse(text).map_err(|e| format!("parse: {e:?}"))?;
    let board = Board::build(&doc).map_err(|e| format!("board: {e:?}"))?;
    let t = Instant::now();
    let input = input_from_board(&board, &|fi| {
        item_id_of(ItemRef {
            kind: ItemKind::Footprint,
            index: fi as u32,
        })
    });
    let scene = PartsScene::build(&input, &BuildOptions::default());
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let mut fam: BTreeMap<&str, usize> = BTreeMap::new();
    let (mut boxes, mut nobody) = (0usize, 0usize);
    if !summary {
        println!("# {path}");
        println!(
            "reference\tlib\tfamily\tkind\tconfidence\trule\tbody_w\tbody_l\theight\theight_from\tinstances\tfallback"
        );
    }
    for i in 0..scene.len() as u32 {
        let Some(p) = scene.info(i) else { continue };
        *fam.entry(p.family.name()).or_default() += 1;
        match p.family {
            Family::Box => boxes += 1,
            Family::Nobody => nobody += 1,
            _ => {}
        }
        if !summary {
            println!(
                "{}\t{}\t{}\t{}\t{:.2}\t{}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}",
                p.reference,
                p.lib,
                p.family.name(),
                p.kind,
                p.confidence,
                p.rule,
                p.size.0,
                p.size.1,
                p.top,
                p.height_from,
                p.instances,
                if p.fallback.is_empty() {
                    "-"
                } else {
                    p.fallback
                }
            );
        }
    }
    let n = scene.len();
    let recognised = n - boxes - nobody;
    println!(
        "{path}: {n} parts, recognised {recognised} ({:.1} %), no body {nobody}, box {boxes} ({:.1} %), input + build {ms:.2} ms",
        100.0 * recognised as f64 / n.max(1) as f64,
        100.0 * boxes as f64 / n.max(1) as f64
    );
    let list: Vec<String> = fam.iter().map(|(k, v)| format!("{k} {v}")).collect();
    println!("  families: {}", list.join(", "));
    Ok(())
}
