//! KiCad as referee for the footprint commands: the same moves, rotations and flips are made by this
//! crate (commands on the tree) and by pcbnew (`FOOTPRINT::Move`, `Rotate`, `Flip` on a copy of the
//! board, tests/refs/pcbnew_edit.py). pcbnew then reads our edited file, and every pad of the board must
//! have the same absolute position (1 um), orientation (0.01 degree) and layers in both; so must every
//! footprint's position, orientation and side, and every text field's position, angle, mirroring and
//! layer. `kicad-cli pcb drc` must load our edited file.

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use metaclaw_kicad::Session;
use metaclaw_kicad_pcb::{BoardCommand, BoardEditor, FlipDirection, SequentialUuids, Side};
use serde_json::{Value, json};

fn angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

fn run_py(script: &Path, args: &[&Path]) {
    let mut c = std::process::Command::new(common::kicad_python());
    c.arg(script);
    for a in args {
        c.arg(a);
    }
    let out = c.output().expect("run KiCad's python");
    assert!(
        out.status.success(),
        "pcbnew_edit.py failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn referee(name: &str, path: &Path) -> (usize, usize, Vec<String>) {
    let dir = common::scratch(&format!("fpref-{name}"));
    let copy = common::copy_board(path, &dir);
    let l = common::load(path);
    let mut s = Session::new();
    s.open("b", l.doc).unwrap();
    let rules = common::project_of(path)
        .map(|p| metaclaw_kicad_pcb::ProjectRules::parse(&common::read(&p)).unwrap());
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), rules).unwrap();
    // A varied choice of unlocked footprints (this crate refuses to move a locked one): each (side,
    // rotation) seen, the footprint with most pads, every footprint with zones.
    let b = e.board();
    let mut chosen: Vec<u32> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (i, f) in b.footprints.iter().enumerate().filter(|(_, f)| !f.locked) {
        let k = (f.side == Side::Back, (f.rotation * 10.0).round() as i64);
        if seen.insert(k) {
            chosen.push(i as u32);
        }
    }
    if let Some((i, _)) = b
        .footprints
        .iter()
        .enumerate()
        .filter(|(_, f)| !f.locked)
        .max_by_key(|(_, f)| f.pads.len())
    {
        chosen.push(i as u32);
    }
    for (i, f) in b.footprints.iter().enumerate().filter(|(_, f)| !f.locked) {
        if !f.zones.is_empty() && chosen.len() < 24 {
            chosen.push(i as u32);
        }
    }
    chosen.sort();
    chosen.dedup();
    let mut ops: Vec<Value> = Vec::new();
    let mut cmds: Vec<BoardCommand> = Vec::new();
    for (k, &fi) in chosen.iter().enumerate() {
        let f = &e.board().footprints[fi as usize];
        let (key, r) = (f.key.to_string(), f.reference.clone());
        let mut add = |op: &str, arg: Value, c: BoardCommand| {
            ops.push(json!([r.clone(), op, arg]));
            cmds.push(c);
        };
        let mv = |key: &str| BoardCommand::MoveFootprints {
            footprints: vec![key.to_string()],
            by: [1.27, -0.635],
        };
        let rot = |key: &str, a: f64| BoardCommand::RotateFootprint {
            footprint: key.to_string(),
            angle: a,
        };
        let flip = |key: &str, d: FlipDirection| BoardCommand::FlipFootprint {
            footprint: key.to_string(),
            direction: d,
        };
        match k % 6 {
            0 => add("move", json!([1.27, -0.635]), mv(&key)),
            1 => add("rotate", json!(37.5), rot(&key, 37.5)),
            2 => add("rotate", json!(90.0), rot(&key, 90.0)),
            3 => add(
                "flip",
                json!("top_bottom"),
                flip(&key, FlipDirection::TopBottom),
            ),
            4 => add(
                "flip",
                json!("left_right"),
                flip(&key, FlipDirection::LeftRight),
            ),
            _ => {
                add("rotate", json!(-45.0), rot(&key, -45.0));
                add(
                    "flip",
                    json!("top_bottom"),
                    flip(&key, FlipDirection::TopBottom),
                );
                add("move", json!([1.27, -0.635]), mv(&key));
            }
        }
    }
    let mut u = SequentialUuids::new(9);
    let t = Instant::now();
    for c in &cmds {
        e.execute(&mut s, c, &mut u)
            .unwrap_or_else(|err| panic!("{c:?}: {err}"));
    }
    let ours_ms = t.elapsed().as_secs_f64() * 1e3;
    let ours_path = dir.join("ours.kicad_pcb");
    std::fs::write(&ours_path, s.serialize("b").unwrap()).unwrap();
    if let Some(pro) = common::project_of(path) {
        std::fs::copy(pro, dir.join("ours.kicad_pro")).unwrap();
    }
    let ops_path = dir.join("ops.json");
    std::fs::write(&ops_path, serde_json::to_string(&ops).unwrap()).unwrap();
    let empty = dir.join("none.json");
    std::fs::write(&empty, "[]").unwrap();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/refs/pcbnew_edit.py");
    let theirs_json = dir.join("theirs.json");
    let ours_json = dir.join("ours.json");
    let t = Instant::now();
    run_py(&script, &[&copy, &ops_path, &theirs_json]);
    run_py(&script, &[&ours_path, &empty, &ours_json]);
    println!(
        "{name}: {} footprints, {} commands (ours {ours_ms:.1} ms); pcbnew runs {:.1} s",
        chosen.len(),
        cmds.len(),
        t.elapsed().as_secs_f64()
    );
    let theirs: BTreeMap<String, Value> =
        serde_json::from_str(&common::read(&theirs_json)).unwrap();
    let ours: BTreeMap<String, Value> = serde_json::from_str(&common::read(&ours_json)).unwrap();
    let mut diffs = Vec::new();
    let (mut pads, mut texts) = (0, 0);
    let nm = |v: &Value| v.as_f64().unwrap_or(f64::NAN);
    // Fields the file lacks (pcbnew adds them on loading, with a fresh uuid each time) cannot be paired.
    let source = common::read(path);
    let mut added_by_pcbnew = 0;
    for (uuid, t) in &theirs {
        let Some(o) = ours.get(uuid) else {
            diffs.push(format!("{name}: footprint {uuid} missing in ours"));
            continue;
        };
        let r = t["reference"].as_str().unwrap_or("");
        let dp = (nm(&t["x"]) - nm(&o["x"])).hypot(nm(&t["y"]) - nm(&o["y"]));
        if dp > 1000.0
            || angle_diff(nm(&t["rotation"]), nm(&o["rotation"])) > 0.01
            || t["side"] != o["side"]
        {
            diffs.push(format!(
                "{name}: {r}: pcbnew {} {} {} {}, ours {} {} {} {}",
                t["x"], t["y"], t["rotation"], t["side"], o["x"], o["y"], o["rotation"], o["side"]
            ));
        }
        for (pu, tp) in t["pads"].as_object().cloned().unwrap_or_default() {
            pads += 1;
            let Some(op) = o["pads"].get(&pu) else {
                diffs.push(format!("{name}: {r}: pad {pu} missing"));
                continue;
            };
            let d = (nm(&tp["x"]) - nm(&op["x"])).hypot(nm(&tp["y"]) - nm(&op["y"]));
            let a = angle_diff(nm(&tp["angle"]), nm(&op["angle"]));
            if d > 1000.0 || a > 0.01 || tp["layers"] != op["layers"] {
                diffs.push(format!(
                    "{name}: {r} pad {pu}: pcbnew {tp}, ours {op} ({:.1} nm, {a:.4} deg)",
                    d
                ));
            }
        }
        for (tu, tt) in t["texts"].as_object().cloned().unwrap_or_default() {
            if !source.contains(tu.as_str()) {
                added_by_pcbnew += 1;
                continue;
            }
            texts += 1;
            let Some(ot) = o["texts"].get(&tu) else {
                diffs.push(format!("{name}: {r}: text {tu} missing"));
                continue;
            };
            let d = (nm(&tt["x"]) - nm(&ot["x"])).hypot(nm(&tt["y"]) - nm(&ot["y"]));
            if d > 1000.0
                || angle_diff(nm(&tt["angle"]), nm(&ot["angle"])) > 0.01
                || tt["mirrored"] != ot["mirrored"]
                || tt["layer"] != ot["layer"]
                || tt["hjustify"] != ot["hjustify"]
            {
                diffs.push(format!("{name}: {r} text {tu}: pcbnew {tt}, ours {ot}"));
            }
        }
    }
    // kicad-cli loads our edited board.
    let drc = common::drc_json(&ours_path);
    match drc {
        Some(v) => assert!(
            v["violations"].is_array(),
            "{name}: kicad-cli DRC gave no report"
        ),
        None => common::skip("footprint_referee", "kicad-cli absent: load check skipped"),
    }
    if diffs.is_empty() {
        common::remove_scratch(&dir);
    }
    if added_by_pcbnew > 0 {
        println!(
            "{name}: {added_by_pcbnew} fields pcbnew added on loading (not in the file) not compared"
        );
    }
    (pads, texts, diffs)
}

#[test]
fn footprint_commands_match_pcbnew() {
    if !common::kicad_python().exists() {
        common::skip("footprint_commands_match_pcbnew", "KiCad's python absent");
        return;
    }
    let mut all = Vec::new();
    // The boards under test (KiCad demo boards, then the reference project's boards) and the fixture.
    let mut boards: Vec<(String, std::path::PathBuf)> = common::boards_under_test()
        .into_iter()
        .map(|b| (b.name, b.path))
        .collect();
    boards.push((
        "fixture".into(),
        common::fixtures().join("kicad_saved_small.kicad_pcb"),
    ));
    common::assert_neutral_coverage(
        "footprint_commands_match_pcbnew",
        common::neutral_boards().len(),
    );
    for (name, p) in &boards {
        let name = name.as_str();
        let (pads, texts, d) = referee(name, p);
        println!(
            "{name}: {pads} pads and {texts} text fields compared, {} differences",
            d.len()
        );
        all.extend(d);
    }
    for d in all.iter().take(40) {
        println!("DIFF {d}");
    }
    assert!(all.is_empty(), "{} differences", all.len());
}
