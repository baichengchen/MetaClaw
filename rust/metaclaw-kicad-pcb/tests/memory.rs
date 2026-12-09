//! Memory of the board model as the operating system counts it (a test binary of its own, so no other test
//! runs in the process): private bytes after the tree parse and after the model build, and the tree's own
//! growth (`Document::heap_bytes`, the lists the model materialised).

mod common;

use std::time::Instant;

use metaclaw_kicad::parse;
use metaclaw_kicad_pcb::Board;

/// Private bytes of this process as Windows reports them (None elsewhere or without PowerShell).
fn private_bytes() -> Option<u64> {
    let out = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!(
                "(Get-Process -Id {}).PrivateMemorySize64",
                std::process::id()
            ),
        ])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

#[test]
fn model_memory() {
    if !cfg!(windows) {
        common::skip("memory", "not Windows");
        return;
    }
    let mut neutral = 0;
    for b in common::boards_under_test() {
        let (name, path) = (b.name.as_str(), &b.path);
        if b.neutral {
            neutral += 1;
        }
        let text = common::read(path);
        let size = text.len() as f64;
        let doc = parse(text).unwrap();
        let tree0 = doc.heap_bytes() as f64;
        let Some(p0) = private_bytes() else {
            common::skip("memory", "PowerShell unavailable");
            return;
        };
        let t = Instant::now();
        let board = Board::build(&doc).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let p1 = private_bytes().unwrap();
        let tree1 = doc.heap_bytes() as f64;
        let growth = p1.saturating_sub(p0) as f64;
        println!(
            "{name} ({:.1} MB file): model build {ms:.1} ms; process private bytes +{:.1} MB for the model \
             (tree materialised by it +{:.1} MB per heap_bytes, the rest the model's own data); {} items",
            size / 1e6,
            growth / 1e6,
            (tree1 - tree0) / 1e6,
            board.item_count()
        );
        assert!(growth < 20.0 * size, "{name}: {growth} bytes");
        drop(board);
        drop(doc);
    }
    common::assert_neutral_coverage("model_memory", neutral);
}
