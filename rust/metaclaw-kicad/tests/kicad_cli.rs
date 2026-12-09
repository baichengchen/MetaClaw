//! KiCad is the referee: files edited through the tree must still load in KiCad. A schematic with a changed
//! property value exports a netlist that carries it; boards with a moved footprint, an inserted segment and
//! (where the board has vias) a removed via load in `kicad-cli pcb drc` and read back in pcbnew. Skipped when
//! kicad-cli or the files are absent; temporary files go under the OS temp folder and are removed on success.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use metaclaw_kicad::{Change, Document, Layout, NodeId, Sx, parse};

fn run(program: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(program)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", program.display()));
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

fn path_str(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

fn property(doc: &Document, symbol: NodeId, name: &str) -> Option<NodeId> {
    doc.lists_with_head(symbol, "property")
        .find(|&p| doc.str_at(p, 1).as_deref() == Some(name))
}

#[test]
fn a_schematic_with_a_changed_property_value_exports_a_netlist_that_carries_it() {
    let cli = common::kicad_cli();
    // The reference project's board folder: its root schematic is the board's stem, and the first other sheet
    // (by name) is the one edited.
    let board = common::reference_board();
    let folder = board.parent().map(Path::to_path_buf).unwrap_or_default();
    if !cli.exists() || !board.exists() {
        common::skip(
            "schematic referee",
            &format!("needs {} and {}", cli.display(), board.display()),
        );
        return;
    }
    let stem = board.file_stem().unwrap().to_string_lossy().into_owned();
    let root_name = format!("{stem}.kicad_sch");
    let dir = common::scratch("sch");
    let mut sheets = Vec::new();
    for e in std::fs::read_dir(&folder).unwrap().filter_map(Result::ok) {
        let n = e.file_name().to_string_lossy().into_owned();
        if n.ends_with(".kicad_sch") || n.ends_with(".kicad_pro") || n.ends_with("lib-table") {
            std::fs::copy(e.path(), dir.join(&n)).unwrap();
            if n.ends_with(".kicad_sch") && n != root_name {
                sheets.push(n);
            }
        }
    }
    sheets.sort();
    let file = dir.join(&sheets[0]);
    let text = common::read(&file);
    let mut doc = parse(text.as_str()).unwrap();
    let root = doc.root();
    // The first placed symbol that is a real component (power symbols, "#PWR...", are not in the netlist).
    let symbol = doc
        .lists_with_head(root, "symbol")
        .find(|&s| {
            property(&doc, s, "Reference")
                .and_then(|p| doc.str_at(p, 2))
                .is_some_and(|r| !r.starts_with('#'))
        })
        .unwrap();
    let reference = doc
        .str_at(property(&doc, symbol, "Reference").unwrap(), 2)
        .unwrap()
        .into_owned();
    let value = property(&doc, symbol, "Value").unwrap();
    let old_value = doc.str_at(value, 2).unwrap().into_owned();
    let export = |name: &str| -> String {
        let out = dir.join(name);
        let (ok, log) = run(
            &cli,
            &[
                "sch",
                "export",
                "netlist",
                "-o",
                &path_str(&out),
                &path_str(&dir.join(&root_name)),
            ],
        );
        assert!(ok, "kicad-cli sch export netlist failed:\n{log}");
        common::read(&out)
    };
    std::fs::write(&file, doc.serialize()).unwrap();
    let original = export("before.net");
    let mut change = doc
        .set_string_at(value, 2, "EDITED \"value\" 4.7k")
        .unwrap();
    std::fs::write(&file, doc.serialize()).unwrap();
    let net = export("after.net");
    assert!(net.contains("(value \"EDITED \\\"value\\\" 4.7k\")"));
    let (a, b): (Vec<&str>, Vec<&str>) = (original.lines().collect(), net.lines().collect());
    assert_eq!(a.len(), b.len());
    let differing: Vec<&str> = b
        .iter()
        .zip(&a)
        .filter(|(x, y)| x != y)
        .map(|(x, _)| *x)
        .collect();
    assert!(
        differing
            .iter()
            .all(|l| l.contains("EDITED") || l.contains("(date")),
        "{differing:?}"
    );
    assert!(
        a.iter()
            .zip(&b)
            .filter(|(x, y)| x != y && !x.contains("(date"))
            .all(|(x, _)| x.contains(&old_value))
    );
    doc.revert(&mut change).unwrap();
    assert!(doc.serialize() == text.as_bytes());
    println!(
        "schematic: Value of {reference} in usb.kicad_sch changed; the kicad-cli netlist carries it and differs from the \
         unedited netlist in {} line(s) (the value and the export date) only",
        differing.len()
    );
    std::fs::remove_dir_all(&dir).ok();
}

struct Edited {
    text: String,
    footprint_uuid: String,
    x: f64,
    y: f64,
    segment_uuid: String,
    removed_via: bool,
    changes: Vec<Change>,
}

/// Move the first footprint by rewriting its `at`, insert a segment after the last segment (or footprint) away
/// from every pad, and remove the first via if there is one.
fn edit_board(doc: &mut Document) -> Edited {
    let root = doc.root();
    let mut changes = Vec::new();
    let fp = doc.find_list(root, "footprint").unwrap();
    let footprint_uuid = doc
        .str_at(doc.find_list(fp, "uuid").unwrap(), 1)
        .unwrap()
        .into_owned();
    let at = doc.find_list(fp, "at").unwrap();
    let x = doc.f64_at(at, 1).unwrap() + 1.27;
    let y = doc.f64_at(at, 2).unwrap() - 0.635;
    let mut items = vec![Sx::num(x), Sx::num(y)];
    if let Some(r) = doc.atom_at(at, 3) {
        items.push(Sx::raw(doc.raw(r).unwrap()));
    }
    let new_at = doc.build(&Sx::list("at", items)).unwrap();
    changes.push(doc.replace_node(at, new_at, Layout::Kicad).unwrap());

    // Layer and net from an existing segment, else from the first pad with a net.
    let model = doc.lists_with_head(root, "segment").last();
    let (layer, net) = match model {
        Some(s) => (
            doc.str_at(doc.find_list(s, "layer").unwrap(), 1)
                .unwrap()
                .into_owned(),
            doc.find_list(s, "net").unwrap(),
        ),
        None => {
            let pad = doc
                .lists_with_head(root, "footprint")
                .flat_map(|f| doc.find_lists(f, "pad"))
                .find(|&p| doc.find_list(p, "net").is_some())
                .unwrap();
            let layers = doc.find_list(pad, "layers").unwrap();
            (
                doc.str_at(layers, 1).unwrap().into_owned(),
                doc.find_list(pad, "net").unwrap(),
            )
        }
    };
    let net = doc.clone_node(net).unwrap();
    let segment_uuid = "6f1c2d3e-4b5a-4c7d-8e9f-0a1b2c3d4e5f".to_string();
    let seg = doc
        .build(&Sx::list(
            "segment",
            [
                // Away from every pad (KiCad's boards lie at positive coordinates): pcbnew keeps the net of a
                // segment that touches no pad and would take over a pad's net on an unrouted board.
                Sx::list("start", [Sx::num(-25.0), Sx::num(-25.0)]),
                Sx::list("end", [Sx::num(-23.5), Sx::num(-25.0)]),
                Sx::list("width", [Sx::num(0.2)]),
                Sx::list("layer", [Sx::str(&layer)]),
                Sx::Node(net),
                Sx::list("uuid", [Sx::str(&segment_uuid)]),
            ],
        ))
        .unwrap();
    let after = model.unwrap_or_else(|| doc.lists_with_head(root, "footprint").last().unwrap());
    let index = doc.index_of(after).unwrap() + 1;
    changes.push(doc.insert_child(root, index, seg, Layout::Kicad).unwrap());

    let via = doc.find_list(root, "via");
    if let Some(v) = via {
        // A group that lists the via loses it from its members, laid out again as KiCad rewraps the list.
        let uuid = doc
            .str_at(doc.find_list(v, "uuid").unwrap(), 1)
            .unwrap()
            .into_owned();
        for group in doc.find_lists(root, "group") {
            let Some(members) = doc.find_list(group, "members") else {
                continue;
            };
            let kept: Vec<Sx> = doc
                .children(members)
                .into_iter()
                .skip(1)
                .filter(|&m| doc.value(m).as_deref() != Some(uuid.as_str()))
                .map(|m| Sx::raw(doc.raw(m).unwrap()))
                .collect();
            if kept.len() + 1 < doc.len(members) {
                let rebuilt = doc.build(&Sx::list("members", kept)).unwrap();
                changes.push(doc.replace_node(members, rebuilt, Layout::Kicad).unwrap());
            }
        }
        changes.push(doc.remove_node(v).unwrap());
    }
    Edited {
        text: doc.print(),
        footprint_uuid,
        x,
        y,
        segment_uuid,
        removed_via: via.is_some(),
        changes,
    }
}

const READBACK: &str = r#"import wx
wx.Log.SetActiveTarget(wx.LogStderr())
import pcbnew, sys

def facts(path, fp_uuid, seg_uuid):
    b = pcbnew.LoadBoard(path)
    t = list(b.GetTracks())
    f = [m for m in b.GetFootprints() if str(m.m_Uuid.AsString()) == fp_uuid]
    p = f[0].GetPosition() if f else None
    segments = sum(1 for x in t if x.GetClass() == "PCB_TRACK")
    vias = sum(1 for x in t if x.GetClass() == "PCB_VIA")
    added = any(str(x.m_Uuid.AsString()) == seg_uuid for x in t)
    return b, segments, vias, (pcbnew.ToMM(p.x) if p else 0), (pcbnew.ToMM(p.y) if p else 0), added

edited, original, fp_uuid, seg_uuid, saved_edited, saved_original = sys.argv[1:7]
b, s, v, x, y, added = facts(edited, fp_uuid, seg_uuid)
pcbnew.SaveBoard(saved_edited, b)
b0, s0, v0, x0, y0, _ = facts(original, fp_uuid, seg_uuid)
pcbnew.SaveBoard(saved_original, b0)
print("FACTS %d %d %.6f %.6f %d %d %d" % (s, v, x, y, 1 if added else 0, s0, v0))
"#;

fn sorted_lines(text: &str) -> Vec<&str> {
    let mut l: Vec<&str> = text.lines().collect();
    l.sort_unstable();
    l
}

fn board_referee(name: &str, board: &Path, project: Option<PathBuf>) {
    let cli = common::kicad_cli();
    if !cli.exists() || !board.exists() {
        common::skip(
            name,
            &format!("needs {} and {}", cli.display(), board.display()),
        );
        return;
    }
    let dir = common::scratch("pcb");
    let stem = board.file_stem().unwrap().to_string_lossy().into_owned();
    if let Some(pro) = project.filter(|p| p.exists()) {
        std::fs::copy(&pro, dir.join(format!("{stem}.kicad_pro"))).unwrap();
    }
    let text = common::read(board);
    let mut doc = parse(text.as_str()).unwrap();
    let edited = edit_board(&mut doc);
    let file = dir.join(format!("{stem}.kicad_pcb"));
    std::fs::write(&file, &edited.text).unwrap();
    let report = dir.join("drc.json");
    let t = Instant::now();
    let (ok, log) = run(
        &cli,
        &[
            "pcb",
            "drc",
            "--format",
            "json",
            "-o",
            &path_str(&report),
            &path_str(&file),
        ],
    );
    let drc_s = t.elapsed().as_secs_f64();
    assert!(ok, "{name}: kicad-cli pcb drc failed:\n{log}");
    let drc = common::read(&report);
    assert!(drc.contains("\"violations\""), "{name}: no DRC report");
    let items = drc.matches("\"severity\"").count();

    let mut readback = "pcbnew read-back skipped: KiCad python absent".to_string();
    let python = common::kicad_python();
    if python.exists() {
        let script = dir.join("readback.py");
        std::fs::write(&script, READBACK).unwrap();
        let original = dir.join(format!("{stem}_original.kicad_pcb"));
        std::fs::write(&original, &text).unwrap();
        let saved = dir.join("saved_edited.kicad_pcb");
        let saved_original = dir.join("saved_original.kicad_pcb");
        let (ok, log) = run(
            &python,
            &[
                "-I",
                &path_str(&script),
                &path_str(&file),
                &path_str(&original),
                &edited.footprint_uuid,
                &edited.segment_uuid,
                &path_str(&saved),
                &path_str(&saved_original),
            ],
        );
        assert!(ok, "{name}: pcbnew read-back failed:\n{log}");
        let line = log
            .lines()
            .find(|l| l.starts_with("FACTS "))
            .unwrap_or_else(|| panic!("no facts:\n{log}"));
        let f: Vec<f64> = line[6..].split(' ').map(|v| v.parse().unwrap()).collect();
        let (segments, vias, x, y, added, segments0, vias0) =
            (f[0], f[1], f[2], f[3], f[4], f[5], f[6]);
        assert_eq!(segments, segments0 + 1.0, "{name}");
        assert_eq!(
            vias,
            vias0 - f64::from(u8::from(edited.removed_via)),
            "{name}"
        );
        assert_eq!(added, 1.0);
        assert!(
            (x - edited.x).abs() < 1e-6 && (y - edited.y).abs() < 1e-6,
            "{name}: footprint at {x} {y}"
        );
        // Where pcbnew writes the unedited board back line for line, its save of the edited board must have
        // exactly our lines too: the new nodes carry KiCad's layout.
        let kicad_original = common::read(&saved_original);
        let kicad_edited = common::read(&saved);
        let same_original = sorted_lines(&kicad_original) == sorted_lines(&text);
        let layout = if same_original {
            assert!(
                sorted_lines(&kicad_edited) == sorted_lines(&edited.text),
                "{name}: pcbnew's save of the edited board has other lines"
            );
            let moved = kicad_edited
                .lines()
                .zip(edited.text.lines())
                .filter(|(a, b)| a != b)
                .count();
            format!(
                "pcbnew's save of the edited board has exactly our lines ({moved} in another order)"
            )
        } else {
            "pcbnew rewrites this older file on save, so the line comparison does not apply"
                .to_string()
        };
        readback = format!(
            "pcbnew reads {segments} segments (was {segments0}), {vias} vias (was {vias0}), footprint at {x} {y}; {layout}"
        );
    }
    let mut changes = edited.changes;
    for c in changes.iter_mut().rev() {
        doc.revert(c).unwrap();
    }
    assert!(doc.print() == text);
    println!(
        "{name}: footprint moved, segment inserted{}; kicad-cli DRC loaded it in {drc_s:.1} s ({items} reported items); {readback}",
        if edited.removed_via {
            ", via removed"
        } else {
            " (the board has no via)"
        }
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_reference_board_with_a_moved_footprint_and_a_new_segment_loads_in_kicad() {
    let board = common::reference_board();
    let project = board.with_extension("kicad_pro");
    board_referee("reference board", &board, Some(project));
}

#[test]
fn a_kicad_demo_board_with_a_removed_via_loads_in_kicad() {
    let dir = common::demos_dir().join("interf_u");
    board_referee(
        "interf_u demo board",
        &dir.join("interf_u.kicad_pcb"),
        Some(dir.join("interf_u.kicad_pro")),
    );
}

#[test]
fn the_kicad_saved_fixture_board_loads_in_kicad_after_edits() {
    board_referee(
        "fixture board",
        &common::fixtures().join("kicad_saved_small.kicad_pcb"),
        None,
    );
}
