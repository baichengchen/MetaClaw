//! Memory of the parsed reference board as the operating system counts it. A test binary of its own: tests of one
//! binary share a process, so another test running at the same time would be counted too.

mod common;

use metaclaw_kicad::parse;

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
fn reference_board_memory_as_the_operating_system_counts_it() {
    let path = common::reference_board();
    if !path.exists() || !cfg!(windows) {
        common::skip(
            "reference board memory",
            "reference board absent or not Windows",
        );
        return;
    }
    let text = common::read(&path);
    let size = text.len() as f64;
    let Some(before) = private_bytes() else {
        common::skip("reference board memory", "PowerShell unavailable");
        return;
    };
    let t = std::time::Instant::now();
    let doc = parse(text).unwrap();
    let parse_ms = t.elapsed().as_secs_f64() * 1e3;
    let after = private_bytes().unwrap();
    let t = std::time::Instant::now();
    let printed = doc.print();
    let print_ms = t.elapsed().as_secs_f64() * 1e3;
    assert!(printed.len() == doc.source().len());
    drop(printed);
    // The source text moved into the document, so the growth is everything but the text.
    let growth = after.saturating_sub(before) as f64;
    let total = (size + growth) / size;
    println!(
        "reference board memory (OS private bytes): parse {parse_ms:.1} ms, print {print_ms:.1} ms; document {:.1} MB = {total:.2} x the file (text {:.1} MB + {:.1} MB grown by parse); heap_bytes() says {:.2} x",
        (size + growth) / 1e6,
        size / 1e6,
        growth / 1e6,
        doc.heap_bytes() as f64 / size
    );
    assert!(total <= 3.0, "{total:.2} x");
}
