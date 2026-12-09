//! Read a `.kicad_pcb` and write the JSON + binary dump of INTERFACE.md 6 (for the renderer's builder and the
//! referee):
//!
//! ```text
//! cargo run -p metaclaw-kicad-parts3d --release --features pcb --example dump -- <board.kicad_pcb> <out dir> [--lod 0|1|2] [--input]
//! ```
//!
//! Writes `parts3d.json`, `parts3d.bin` and `parts.tsv` into `<out dir>` and prints counts and times.

use std::path::Path;
use std::time::Instant;

use metaclaw_kicad_parts3d::dump::{DumpBoard, DumpPolygon, write_dump};
use metaclaw_kicad_parts3d::{BuildOptions, PartsScene, input_from_board};
use metaclaw_kicad_pcb::{Board, ItemKind, ItemRef, Scene3d, item_id_of};

fn main() {
    if let Err(e) = run() {
        eprintln!("dump: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut pos = Vec::new();
    let mut lod = None;
    let mut with_input = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lod" => {
                i += 1;
                lod = Some(
                    args.get(i)
                        .and_then(|v| v.parse::<u8>().ok())
                        .filter(|v| *v <= 2)
                        .ok_or("--lod needs 0, 1 or 2")?,
                );
            }
            "--input" => with_input = true,
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        return Err("usage: dump <board.kicad_pcb> <out dir> [--lod 0|1|2] [--input]".into());
    }
    let (board_path, out) = (Path::new(&pos[0]), Path::new(&pos[1]));
    let t0 = Instant::now();
    let text = std::fs::read_to_string(board_path)
        .map_err(|e| format!("{}: {e}", board_path.display()))?;
    let doc = metaclaw_kicad::parse(text).map_err(|e| format!("parse: {e:?}"))?;
    let board = Board::build(&doc).map_err(|e| format!("board: {e:?}"))?;
    let t_board = t0.elapsed();
    let t1 = Instant::now();
    let input = input_from_board(&board, &|fi| {
        item_id_of(ItemRef {
            kind: ItemKind::Footprint,
            index: fi as u32,
        })
    });
    let t_input = t1.elapsed();
    let t2 = Instant::now();
    let scene = PartsScene::build(&input, &BuildOptions { lod });
    let t_build = t2.elapsed();
    let t3 = Instant::now();
    let arrays = scene.arrays();
    let t_arrays = t3.elapsed();
    let s3 = Scene3d::build(&board);
    let mut bb = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut outline = Vec::new();
    for p in &s3.outline {
        let pts = |v: &[metaclaw_kicad_pcb::Pt]| -> Vec<[f64; 2]> {
            v.iter().map(|q| [q.x, q.y]).collect()
        };
        for q in &p.outer {
            bb[0] = bb[0].min(q.x);
            bb[1] = bb[1].min(q.y);
            bb[2] = bb[2].max(q.x);
            bb[3] = bb[3].max(q.y);
        }
        outline.push(DumpPolygon {
            outer: pts(&p.outer),
            holes: p.holes.iter().map(|h| pts(h)).collect(),
        });
    }
    if !bb[0].is_finite() {
        bb = [0.0; 4];
    }
    let board_info = DumpBoard {
        file: board_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
        r#box: bb,
        total_thickness: s3.total_thickness,
        laminate_bottom: s3.z_bottom,
        laminate_top: s3.z_top,
        z_top: s3.total_thickness.max(s3.z_top),
        z_bottom: 0.0f64.min(s3.z_bottom),
        outline,
    };
    let infos: Vec<_> = (0..scene.len() as u32)
        .filter_map(|i| scene.info(i))
        .collect();
    let input_arrays = with_input.then(|| input.to_arrays());
    let files = write_dump(&arrays, &board_info, &infos, input_arrays.as_ref());
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let w = |n: &str, b: &[u8]| std::fs::write(out.join(n), b).map_err(|e| format!("{n}: {e}"));
    w("parts3d.json", files.json.as_bytes())?;
    w("parts3d.bin", &files.bin)?;
    w("parts.tsv", files.tsv.as_bytes())?;
    let m = &arrays.meta;
    println!(
        "{}: {} parts, {} instances, {} drawn triangles, lod {}, non-empty batches {}, extent top {:.2} below {:.2} mm",
        board_info.file,
        m.counts.parts,
        m.counts.instances,
        m.counts.drawn_triangles,
        m.lod,
        m.batches.iter().filter(|b| b.count > 0).count(),
        m.extent.top,
        m.extent.below
    );
    println!(
        "times: board {:.1} ms, input {:.2} ms, build {:.2} ms, arrays {:.2} ms; wrote {} ({} bytes bin)",
        t_board.as_secs_f64() * 1e3,
        t_input.as_secs_f64() * 1e3,
        t_build.as_secs_f64() * 1e3,
        t_arrays.as_secs_f64() * 1e3,
        out.display(),
        files.bin.len()
    );
    Ok(())
}
