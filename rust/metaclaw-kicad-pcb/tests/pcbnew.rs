//! KiCad as referee: pcbnew (KiCad 10's own reader, through its python) loads every board and prints its
//! counts and, per footprint, reference, position, rotation, side, the reference text and each pad's
//! absolute position, orientation, layers and net (tests/refs/pcbnew_dump.py). This model must give the same
//! counts and every pad position within 1 um. Boards: the reference project's boards, the LMX2820 board, every
//! `.kicad_pcb` of KiCad's demos and the synthetic fixture. Copies go to the OS temp folder (pcbnew reads
//! the `.kicad_pro` beside a board) and are removed when the test passes.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use metaclaw_kicad_pcb::{Board, Side};
use serde_json::Value;

const UM: f64 = 1e-3;

fn nm(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN) * 1e-6
}

fn angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

fn boards() -> Vec<PathBuf> {
    let mut v = Vec::new();
    v.extend(common::reference_boards().into_iter().map(|b| b.path));
    if common::lmx2820().exists() {
        v.push(common::lmx2820());
    }
    v.extend(common::demo_boards());
    v.push(common::fixtures().join("synthetic_v9.kicad_pcb"));
    v.push(common::fixtures().join("kicad_saved_small.kicad_pcb"));
    v
}

#[derive(Default)]
struct Report {
    lines: Vec<String>,
    failures: Vec<String>,
}

fn compare(name: &str, b: &Board, doc: &metaclaw_kicad::Document, rec: &Value, r: &mut Report) {
    let c = b.counts();
    let fill_points: usize = b
        .zones
        .iter()
        .filter(|z| z.owner.is_none())
        .flat_map(|z| z.fills.iter())
        .map(|f| b.fill_point_list(doc, f).map(|l| l.count()).unwrap_or(0))
        .sum();
    let k = &rec["counts"];
    let theirs = |key: &str| k[key].as_u64().unwrap_or(u64::MAX) as usize;
    let ours: [(&str, usize); 10] = [
        ("footprints", c.footprints),
        ("pads", c.pads),
        ("segments", c.segments),
        ("arcs", c.arcs),
        ("vias", c.vias),
        ("zones", c.zones),
        ("keepout_zones", c.keepout_zones),
        ("fill_points", fill_points),
        ("nets", c.nets + 1),
        ("groups", c.groups),
    ];
    let mut diffs = Vec::new();
    for (key, v) in ours {
        if theirs(key) != v {
            diffs.push(format!("{key} ours {v} pcbnew {}", theirs(key)));
        }
    }
    let drawings = c.board_graphics + c.board_texts + c.dimensions;
    let drawings_note = if theirs("drawings") != drawings {
        format!(
            " (board drawings: ours {drawings} = graphics + texts + dimensions, pcbnew {})",
            theirs("drawings")
        )
    } else {
        String::new()
    };
    // Footprints and pads in file order.
    let fps = rec["footprints"].as_array().cloned().unwrap_or_default();
    let (mut pads_checked, mut worst_pad, mut worst_fp) = (0usize, 0.0f64, 0.0f64);
    let mut pad_diffs = 0usize;
    let mut text_diffs = 0usize;
    let mut zone_checked = 0usize;
    for (fi, (f, theirs)) in b.footprints.iter().zip(fps.iter()).enumerate() {
        let mut fd = Vec::new();
        if theirs["reference"].as_str() != Some(f.reference.as_str()) {
            fd.push(format!(
                "reference {} vs {}",
                f.reference, theirs["reference"]
            ));
        }
        let d = (f.at.x - nm(&theirs["x"])).hypot(f.at.y - nm(&theirs["y"]));
        worst_fp = worst_fp.max(d);
        if d > UM {
            fd.push(format!("position off by {:.6} mm", d));
        }
        if angle_diff(f.rotation, theirs["rotation"].as_f64().unwrap_or(f64::NAN)) > 1e-6 {
            fd.push(format!("rotation {} vs {}", f.rotation, theirs["rotation"]));
        }
        let side = if f.side == Side::Back { "B" } else { "F" };
        if theirs["side"].as_str() != Some(side) {
            fd.push(format!("side {side} vs {}", theirs["side"]));
        }
        let tp = theirs["pads"].as_array().cloned().unwrap_or_default();
        let ours = &b.pads[f.pads.start as usize..f.pads.end as usize];
        if tp.len() != ours.len() {
            fd.push(format!("{} pads vs {}", ours.len(), tp.len()));
        }
        for (p, t) in ours.iter().zip(tp.iter()) {
            pads_checked += 1;
            let d = (p.pos.x - nm(&t["x"])).hypot(p.pos.y - nm(&t["y"]));
            worst_pad = worst_pad.max(d);
            let mut pd = Vec::new();
            if d > UM {
                pd.push(format!("position off by {d:.6} mm"));
            }
            if t["number"].as_str() != Some(p.number.as_str()) {
                pd.push(format!("number {} vs {}", p.number, t["number"]));
            }
            if angle_diff(p.angle, t["angle"].as_f64().unwrap_or(f64::NAN)) > 1e-6 {
                pd.push(format!("angle {} vs {}", p.angle, t["angle"]));
            }
            let mine: BTreeSet<&str> = p
                .layers
                .iter()
                .filter(|&l| b.layers.info(l).ordinal >= 0)
                .map(|l| b.layers.name(l))
                .collect();
            let them: BTreeSet<&str> = t["layers"]
                .as_array()
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            if mine != them {
                pd.push(format!("layers {mine:?} vs {them:?}"));
            }
            if t["net"].as_str() != Some(b.net(p.net).name.as_str()) {
                pd.push(format!("net {:?} vs {}", b.net(p.net).name, t["net"]));
            }
            if !pd.is_empty() {
                pad_diffs += 1;
                if pad_diffs <= 5 {
                    fd.push(format!("pad {}: {}", p.number, pd.join(", ")));
                }
            }
        }
        // The reference text where pcbnew puts it.
        let rt = &theirs["ref_text"];
        if rt.is_object() {
            let mine = f
                .properties
                .iter()
                .find(|p| p.name == "Reference")
                .and_then(|p| p.text)
                .or_else(|| {
                    (f.texts.start..f.texts.end).find(|&t| {
                        matches!(&b.texts[t as usize].kind, metaclaw_kicad_pcb::TextKind::Footprint(k) if k == "reference")
                    })
                });
            if let Some(ti) = mine {
                let t = &b.texts[ti as usize];
                let d = (t.pos.x - nm(&rt["x"])).hypot(t.pos.y - nm(&rt["y"]));
                if d > UM || angle_diff(t.angle, rt["angle"].as_f64().unwrap_or(f64::NAN)) > 1e-6 {
                    text_diffs += 1;
                    if text_diffs <= 3 {
                        fd.push(format!(
                            "reference text at ({:.4}, {:.4}) {} vs ({:.4}, {:.4}) {}",
                            t.pos.x,
                            t.pos.y,
                            t.angle,
                            nm(&rt["x"]),
                            nm(&rt["y"]),
                            rt["angle"]
                        ));
                    }
                }
            }
        }
        // Zones inside the footprint: same outline box.
        let tz = theirs["zones"].as_array().cloned().unwrap_or_default();
        if tz.len() != f.zones.len() {
            fd.push(format!("{} footprint zones vs {}", f.zones.len(), tz.len()));
        } else {
            for (&zi, t) in f.zones.iter().zip(tz.iter()) {
                zone_checked += 1;
                let z = &b.zones[zi as usize];
                let tb: Vec<f64> = t.as_array().unwrap().iter().map(nm).collect();
                let e = (z.bbox.min.x - tb[0])
                    .abs()
                    .max((z.bbox.min.y - tb[1]).abs())
                    .max((z.bbox.max.x - tb[2]).abs())
                    .max((z.bbox.max.y - tb[3]).abs());
                if e > UM {
                    fd.push(format!("footprint zone box off by {e:.6} mm"));
                }
            }
        }
        if !fd.is_empty() && diffs.len() < 40 {
            diffs.push(format!("footprint {fi} {}: {}", f.reference, fd.join("; ")));
        }
    }
    if fps.len() != b.footprints.len() {
        diffs.push(format!(
            "footprint list {} vs {}",
            b.footprints.len(),
            fps.len()
        ));
    }
    // Net classes as pcbnew resolves them (only boards whose project was read).
    let mut class_diffs = Vec::new();
    let mut classes_checked = 0;
    if b.nets.iter().skip(1).any(|n| n.class.is_some())
        && let Some(nets) = rec["nets"].as_object()
    {
        for n in b.nets.iter().skip(1) {
            let (Some(theirs), Some(ours)) =
                (nets.get(&n.name).and_then(Value::as_str), n.class.as_ref())
            else {
                continue;
            };
            classes_checked += 1;
            if theirs != ours.name {
                class_diffs.push(format!("{}: ours {} pcbnew {theirs}", n.name, ours.name));
            }
        }
    }
    let line = format!(
        "{name}: footprints {} pads {} segments {} arcs {} vias {} zones {} fill points {fill_points} nets {}; \
         pads checked {pads_checked} (worst {:.3} nm), footprints worst {:.3} nm, footprint zones {zone_checked}, \
         pad differences {pad_diffs}, reference text differences {text_diffs}, net classes checked {classes_checked} \
         (differences {}); pcbnew load {:.2} s{drawings_note}",
        c.footprints,
        c.pads,
        c.segments,
        c.arcs,
        c.vias,
        c.zones,
        c.nets,
        worst_pad * 1e6,
        worst_fp * 1e6,
        class_diffs.len(),
        rec["load_s"].as_f64().unwrap_or(f64::NAN)
    );
    r.lines.push(line);
    if pad_diffs > 0 || !diffs.is_empty() || !class_diffs.is_empty() {
        r.failures.push(format!(
            "{name}: {}{}",
            diffs.join(" | "),
            if class_diffs.is_empty() {
                String::new()
            } else {
                format!(
                    " | net classes: {}",
                    class_diffs[..class_diffs.len().min(10)].join(", ")
                )
            }
        ));
    }
}

#[test]
fn counts_and_positions_equal_pcbnew() {
    let py = common::kicad_python();
    if !py.exists() {
        common::skip("pcbnew", "KiCad's python absent");
        return;
    }
    let list = boards();
    let tmp =
        std::env::temp_dir().join(format!("metaclaw-kicad-pcb-pcbnew-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut copies = Vec::new();
    for (i, p) in list.iter().enumerate() {
        let dir = tmp.join(format!("{i:02}"));
        std::fs::create_dir_all(&dir).unwrap();
        let dst = dir.join(p.file_name().unwrap());
        std::fs::copy(p, &dst).unwrap();
        if let Some(pro) = common::project_of(p) {
            std::fs::copy(&pro, dst.with_extension("kicad_pro")).unwrap();
        }
        copies.push(dst);
    }
    let out = tmp.join("pcbnew.json");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/refs/pcbnew_dump.py");
    let t = Instant::now();
    let status = std::process::Command::new(&py)
        .arg(&script)
        .arg(&out)
        .args(&copies)
        .stderr(std::process::Stdio::null())
        .status()
        .expect("run KiCad's python");
    println!(
        "pcbnew dump of {} boards: {:.1} s",
        copies.len(),
        t.elapsed().as_secs_f64()
    );
    assert!(status.success(), "pcbnew_dump.py failed: {status}");
    let all: Value = serde_json::from_str(&common::read(&out)).unwrap();
    let mut r = Report::default();
    for (orig, copy) in list.iter().zip(copies.iter()) {
        let key = copy.to_string_lossy().to_string();
        let rec = &all[&key];
        let name = orig
            .strip_prefix(common::demos_dir())
            .unwrap_or(orig)
            .to_string_lossy()
            .to_string();
        if let Some(e) = rec.get("error") {
            r.failures
                .push(format!("{name}: pcbnew failed to load it: {e}"));
            continue;
        }
        let l = common::load(orig);
        compare(&name, &l.board, &l.doc, rec, &mut r);
    }
    for line in &r.lines {
        println!("{line}");
    }
    let mut by: BTreeMap<&str, usize> = BTreeMap::new();
    for f in &r.failures {
        println!("DIFFERENCE {f}");
        *by.entry("boards").or_default() += 1;
    }
    assert!(
        r.failures.is_empty(),
        "{} boards differ from pcbnew",
        r.failures.len()
    );
    std::fs::remove_dir_all(&tmp).ok();
}

/// One command of every kind on a board (keys taken from the board as it is), as a reviewer's sequence.
fn edit_everything(path: &Path) -> (String, usize) {
    use metaclaw_kicad::Session;
    use metaclaw_kicad_pcb::{
        BoardCommand as C, BoardEditor, FlipDirection, GraphicShape, ItemKind, ItemRef,
        KeepoutRules, SequentialUuids, TrackEnd,
    };
    let text = common::read(path);
    let mut s = Session::new();
    s.open("b", metaclaw_kicad::parse(text).unwrap()).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
    let b = e.board();
    let keys = |kind: ItemKind, ok: &dyn Fn(usize) -> bool| -> Vec<String> {
        (0..b.len_of(kind))
            .filter(|&i| {
                b.is_live(ItemRef {
                    kind,
                    index: i as u32,
                }) && ok(i)
            })
            .map(|i| {
                b.key_of(ItemRef {
                    kind,
                    index: i as u32,
                })
                .to_string()
            })
            .collect()
    };
    let locked_fps = keys(ItemKind::Footprint, &|i| b.footprints[i].locked);
    let fps = keys(ItemKind::Footprint, &|_| true);
    let tracks = keys(ItemKind::Track, &|i| {
        !b.tracks[i].locked && b.tracks[i].mid.is_none()
    });
    let vias = keys(ItemKind::Via, &|i| !b.vias[i].locked);
    let zones = keys(ItemKind::Zone, &|i| {
        b.zones[i].owner.is_none() && !b.zones[i].locked && b.zones[i].keepout.is_none()
    });
    let keepouts = keys(ItemKind::Zone, &|i| {
        b.zones[i].owner.is_none() && !b.zones[i].locked && b.zones[i].keepout.is_some()
    });
    let graphics = keys(ItemKind::Graphic, &|i| {
        let g = &b.graphics[i];
        g.owner.is_none() && !g.locked && b.layers.name(g.layer) != "Edge.Cuts"
    });
    let mut pads = keys(ItemKind::Pad, &|i| b.pads[i].net != 0);
    if pads.len() < 2 {
        pads = keys(ItemKind::Pad, &|_| true);
    }
    let pad0 = b.find_key(&pads[0]).unwrap();
    let p0 = b.pads[pad0.index as usize].pos;
    let net0 = match b.pads[pad0.index as usize].net {
        0 => b.nets[b.nets.len() - 1].name.clone(),
        n => b.net(n).name.clone(),
    };
    let cu: Vec<String> = b
        .layers
        .copper
        .iter()
        .map(|&l| b.layers.name(l).to_string())
        .collect();
    let mid = cu.get(1).cloned().unwrap_or(cu[0].clone());
    let renamed = b
        .nets
        .iter()
        .skip(1)
        .map(|n| n.name.clone())
        .find(|n| *n != net0 && !n.is_empty());
    let at = |dx: f64, dy: f64| [p0.x + dx, p0.y + dy];
    let f = |k: usize| fps[k % fps.len()].clone();
    let mut cmds = Vec::new();
    if !locked_fps.is_empty() {
        cmds.push(C::SetLocked {
            items: locked_fps.clone(),
            locked: false,
        });
    }
    cmds.extend(vec![
        C::MoveFootprints {
            footprints: vec![f(0)],
            by: [1.27, -0.635],
        },
        C::RotateFootprint {
            footprint: f(1),
            angle: 30.0,
        },
        C::FlipFootprint {
            footprint: f(2),
            direction: FlipDirection::TopBottom,
        },
        C::FlipFootprint {
            footprint: f(3),
            direction: FlipDirection::LeftRight,
        },
        C::SetFootprintField {
            footprint: f(0),
            name: "MPN".into(),
            value: "REVIEW \"1\"".into(),
        },
        C::SetFootprintField {
            footprint: f(0),
            name: "Value".into(),
            value: "V\\2".into(),
        },
        C::SetLocked {
            items: vec![f(1)],
            locked: true,
        },
        C::AddTrack {
            start: at(0.0, 0.0),
            end: at(1.0, 0.0),
            mid: None,
            width: 0.15,
            layer: cu[0].clone(),
            net: net0.clone(),
        },
        C::AddTrack {
            start: at(0.0, 0.0),
            end: at(1.0, 1.0),
            mid: Some(at(0.3, 0.7)),
            width: 0.15,
            layer: cu[0].clone(),
            net: net0.clone(),
        },
        C::AddVia {
            at: at(1.0, 0.0),
            size: 0.45,
            drill: 0.2,
            from: None,
            to: None,
            net: net0.clone(),
        },
        C::AddVia {
            at: at(1.0, 1.0),
            size: 0.45,
            drill: 0.2,
            from: Some(cu[0].clone()),
            to: Some(mid.clone()),
            net: net0.clone(),
        },
        C::SetPadNet {
            pad: pads[1].clone(),
            net: "REVIEW_NEW_NET".into(),
        },
        C::AddText {
            layer: "F.SilkS".into(),
            text: "review \u{e9} \"q\"".into(),
            at: at(2.0, 2.0),
            angle: 33.0,
            size: Some(0.8),
            thickness: None,
        },
        C::AddGraphic {
            layer: "F.SilkS".into(),
            shape: GraphicShape::Arc {
                start: at(0.0, 3.0),
                mid: at(0.5, 3.5),
                end: at(1.0, 3.0),
            },
            width: 0.1,
            fill: false,
        },
        C::AddGraphic {
            layer: "Dwgs.User".into(),
            shape: GraphicShape::Poly {
                points: vec![at(0.0, 4.0), at(1.0, 4.0), at(0.5, 5.0)],
            },
            width: 0.0,
            fill: true,
        },
        C::AddGraphic {
            layer: "B.SilkS".into(),
            shape: GraphicShape::Circle {
                center: at(3.0, 3.0),
                radius: 0.4,
            },
            width: 0.1,
            fill: false,
        },
        C::AddKeepout {
            layers: vec![cu[0].clone()],
            polygon: vec![at(5.0, 5.0), at(6.0, 5.0), at(6.0, 6.0)],
            rules: KeepoutRules::default(),
            name: Some("review".into()),
        },
    ]);
    if let Some(t) = tracks.first() {
        cmds.push(C::MoveTrackEnd {
            track: t.clone(),
            end: TrackEnd::End,
            to: at(0.2, 0.2),
            drag: true,
        });
        cmds.push(C::SetTrackWidth {
            tracks: vec![t.clone()],
            width: 0.21,
        });
        cmds.push(C::SetTrackLayer {
            tracks: vec![t.clone()],
            layer: cu[cu.len() - 1].clone(),
        });
    }
    if tracks.len() > 2 {
        cmds.push(C::MoveTracks {
            tracks: vec![tracks[1].clone()],
            by: [0.1, 0.1],
            drag: true,
        });
        cmds.push(C::SetNet {
            items: vec![tracks[2].clone()],
            net: net0.clone(),
        });
        cmds.push(C::Delete {
            items: vec![tracks[tracks.len() - 1].clone()],
        });
    }
    if vias.len() > 1 {
        cmds.push(C::MoveVias {
            vias: vec![vias[0].clone()],
            by: [0.05, 0.0],
            drag: true,
        });
        cmds.push(C::Delete {
            items: vec![vias[1].clone()],
        });
    }
    if fps.len() > 5 {
        cmds.push(C::Delete { items: vec![f(5)] });
    }
    if let Some(z) = zones.first() {
        cmds.push(C::MoveZone {
            zone: z.clone(),
            by: [0.25, 0.0],
        });
        cmds.push(C::SetZonePriority {
            zone: z.clone(),
            priority: 3,
        });
        cmds.push(C::MoveZoneVertex {
            zone: z.clone(),
            polygon: 0,
            index: 0,
            to: at(-1.0, -1.0),
        });
    }
    if let Some(k) = keepouts.first() {
        cmds.push(C::SetZoneLayers {
            zone: k.clone(),
            layers: vec![cu[0].clone(), cu[cu.len() - 1].clone()],
        });
        cmds.push(C::SetZoneOutline {
            zone: k.clone(),
            polygons: vec![vec![at(7.0, 7.0), at(8.0, 7.0), at(8.0, 8.0), at(7.0, 8.0)]],
        });
    }
    if let Some(g) = graphics.first() {
        cmds.push(C::MoveGraphics {
            items: vec![g.clone()],
            by: [0.5, 0.5],
        });
        cmds.push(C::SetGraphicShape {
            item: g.clone(),
            shape: GraphicShape::Rect {
                start: at(9.0, 9.0),
                end: at(10.0, 10.0),
            },
        });
    }
    if let Some(n) = renamed {
        cmds.push(C::RenameNet {
            from: n.clone(),
            to: format!("{n}_REVIEW"),
        });
    }
    let mut u = SequentialUuids::new(0xbeef);
    let mut done = 0;
    for c in &cmds {
        match e.execute(&mut s, c, &mut u) {
            Ok(_) => done += 1,
            // An older board names nets by number; a new net cannot be made there.
            Err(err) if err.0.contains("net table") => {}
            Err(err) => panic!("{}: {c:?}: {err}", path.display()),
        }
    }
    (String::from_utf8(s.serialize("b").unwrap()).unwrap(), done)
}

/// Review: boards edited with one command of every kind are read by pcbnew with the counts, footprint
/// and pad positions, layers and nets our model of the edited text has, and kicad-cli loads them.
#[test]
fn edited_boards_equal_pcbnew() {
    let py = common::kicad_python();
    if !py.exists() {
        common::skip("edited_boards_equal_pcbnew", "KiCad's python absent");
        return;
    }
    let mut sources = vec![
        common::fixtures().join("synthetic_v9.kicad_pcb"),
        common::fixtures().join("kicad_saved_small.kicad_pcb"),
    ];
    // The boards under test: KiCad demo boards, then the reference project's boards.
    sources.extend(common::boards_under_test().into_iter().map(|b| b.path));
    let tmp = common::scratch("pcbnew-edited");
    let mut copies = Vec::new();
    for (i, p) in sources.iter().enumerate() {
        let (text, n) = edit_everything(p);
        let dst = tmp.join(format!("edited{i}.kicad_pcb"));
        std::fs::write(&dst, text).unwrap();
        println!("{}: {n} commands", p.display());
        copies.push(dst);
    }
    let out = tmp.join("pcbnew.json");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/refs/pcbnew_dump.py");
    let status = std::process::Command::new(&py)
        .arg(&script)
        .arg(&out)
        .args(&copies)
        .stderr(std::process::Stdio::null())
        .status()
        .expect("run KiCad's python");
    assert!(status.success(), "pcbnew_dump.py failed: {status}");
    let all: Value = serde_json::from_str(&common::read(&out)).unwrap();
    let mut r = Report::default();
    for copy in &copies {
        let rec = &all[&copy.to_string_lossy().to_string()];
        let name = copy.file_name().unwrap().to_string_lossy().to_string();
        if let Some(e) = rec.get("error") {
            r.failures
                .push(format!("{name}: pcbnew failed to load it: {e}"));
            continue;
        }
        let l = common::load(copy);
        compare(&name, &l.board, &l.doc, rec, &mut r);
        if let Some(v) = common::drc_json(copy) {
            assert!(
                v["violations"].is_array(),
                "{name}: kicad-cli gave no report"
            );
        }
    }
    for line in &r.lines {
        println!("{line}");
    }
    for f in &r.failures {
        println!("DIFFERENCE {f}");
    }
    assert!(
        r.failures.is_empty(),
        "{} edited boards differ from pcbnew",
        r.failures.len()
    );
    common::remove_scratch(&tmp);
}
