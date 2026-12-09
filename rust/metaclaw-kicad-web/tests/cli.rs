mod common;

use std::process::Command;

use common::{fixture, skip};

fn cli(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_metaclaw-kicad"))
        .args(args)
        .output()
        .expect("run metaclaw-kicad");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn temp_file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("metaclaw-kicad-web-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

#[test]
fn roundtrip_and_stats_on_fixtures() {
    let board = fixture("kicad_saved_small.kicad_pcb");
    let sch = fixture("usb_sheet.kicad_sch");
    let (code, out, err) = cli(&["roundtrip", board.to_str().unwrap(), sch.to_str().unwrap()]);
    assert_eq!(code, 0, "{out}{err}");
    assert_eq!(out.matches("OK ").count(), 2, "{out}");
    let (code, out, _) = cli(&["roundtrip", "--expand", board.to_str().unwrap()]);
    assert_eq!(code, 0);
    assert!(out.contains("printed from nodes"));

    let (code, out, _) = cli(&["stats", board.to_str().unwrap()]);
    assert_eq!(code, 0);
    assert!(out.contains("(kicad_pcb ...)"));
    assert!(out.lines().any(|l| l.trim_end().ends_with("  footprint")));
    let (code, out, _) = cli(&["stats", "--json", board.to_str().unwrap()]);
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["root_head"], "kicad_pcb");
    assert_eq!(v["top_level"]["version"], 1);
}

#[test]
fn failures_have_non_zero_exit_codes() {
    let broken = temp_file("broken.kicad_pcb", b"(kicad_pcb\n (version 1)\n (net 0 \"");
    let (code, out, err) = cli(&["roundtrip", broken.to_str().unwrap()]);
    assert_eq!(code, 1, "{out}{err}");
    assert!(out.contains("FAILED") && out.contains("line 3"), "{out}");
    let (code, _, err) = cli(&["stats", broken.to_str().unwrap()]);
    assert_eq!(code, 1);
    assert!(err.contains("Parse"), "{err}");
    let (code, _, err) = cli(&["roundtrip", "C:/no/such/file.kicad_pcb"]);
    assert_eq!(code, 1);
    assert!(err.contains("cannot read"));
    assert_eq!(cli(&[]).0, 2);
    assert_eq!(cli(&["teleport"]).0, 2);
    assert_eq!(cli(&["roundtrip"]).0, 2);
    assert_eq!(cli(&["stats", "a", "b"]).0, 2);
    assert_eq!(cli(&["roundtrip", "--bogus", "a"]).0, 2);
    let (code, out, _) = cli(&["--help"]);
    assert_eq!(code, 0);
    assert!(out.contains("roundtrip") && out.contains("stats"));
    std::fs::remove_dir_all(broken.parent().unwrap()).unwrap();
}

#[test]
fn the_reference_board_from_the_command_line() {
    let board = common::reference_board();
    if !board.exists() {
        skip(
            "the_reference_board_from_the_command_line",
            "the reference board is absent",
        );
        return;
    }
    let (code, out, err) = cli(&["roundtrip", board.to_str().unwrap()]);
    assert_eq!(code, 0, "{out}{err}");
    print!("{out}");
    let (code, out, _) = cli(&["stats", board.to_str().unwrap()]);
    assert_eq!(code, 0);
    print!("{out}");
}

/// `render-stats` and `dump-slots` (feature `pcb`) on the small fixture: the dump's files exist with the
/// lengths `slots.json` names, and the board-wide slots are in it. The folder is removed when the test passes.
#[cfg(feature = "pcb")]
#[test]
fn render_stats_and_dump_slots_on_the_fixture() {
    let board = fixture("kicad_saved_small.kicad_pcb");
    let (code, out, err) = cli(&["render-stats", board.to_str().unwrap(), "--json"]);
    assert_eq!(code, 0, "{out}{err}");
    let stats: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(stats["slots"].as_u64().unwrap() > 0);
    assert_eq!(stats["itemCapacity"], 16_384);
    let dir = std::env::temp_dir().join(format!("metaclaw-kicad-web-dump-{}", std::process::id()));
    let (code, out, err) = cli(&[
        "dump-slots",
        board.to_str().unwrap(),
        "--out",
        dir.to_str().unwrap(),
        "--fills",
    ]);
    assert_eq!(code, 0, "{out}{err}");
    let slots: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("slots.json")).unwrap()).unwrap();
    let rows = slots.as_array().unwrap();
    assert!(rows.iter().any(|r| r["layer"] == 255 && r["cls"] == 128));
    assert!(rows.iter().any(|r| r["layer"] == 255 && r["cls"] == 16));
    for r in rows {
        for (_, a) in r["arrays"].as_object().unwrap() {
            let width = match a["type"].as_str().unwrap() {
                "f32" | "u32" => 4,
                "u16" => 2,
                _ => 1,
            };
            let len = std::fs::metadata(dir.join(a["file"].as_str().unwrap()))
                .unwrap()
                .len();
            assert_eq!(len, width * a["length"].as_u64().unwrap());
        }
    }
    for f in ["summary.json", "scene3d.json"] {
        assert!(dir.join(f).exists());
    }
    let (code, _, _) = cli(&["dump-slots", board.to_str().unwrap()]);
    assert_eq!(code, 2);
    std::fs::remove_dir_all(&dir).unwrap();
}
