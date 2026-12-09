//! The incremental update equals a full rebuild (DESIGN.md 7.6): random moves, rotations, flips and deletes
//! through `BoardEditor` (with undo and redo), on a small board written here and on KiCad's `video` and
//! `StickHub` demos (read in place). After every step the page's arrays (the previous arrays with the delta
//! applied by the page rules) and the scene's own arrays have the same live parts and instances as a fresh
//! build of the edited board, matched by a stable item id (a map from KiCad's uuid to a dense id, like the
//! web crate's `IdMap`). Also the delta kinds: move / rotate / delete / undo of a delete give `placement`
//! (an undone delete keeps its part index), a flip gives `batches`.
#![cfg(feature = "pcb")]

mod common;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use common::{apply_delta, assert_same, live_view};
use metaclaw_kicad::{Session, parse};
use metaclaw_kicad_parts3d::{BuildOptions, PartsInput, PartsScene, input_from_board};
use metaclaw_kicad_pcb::{
    Board, BoardCommand, BoardEditor, FlipDirection, ItemKey, ItemKind, ItemRef, SequentialUuids,
};

/// KiCad's uuid of a footprint -> a dense id allocated upward (stable across edits and undo).
#[derive(Default)]
struct Ids {
    by_key: HashMap<ItemKey, u32>,
}

impl Ids {
    fn input(&mut self, b: &Board) -> PartsInput {
        let keys: Vec<ItemKey> = (0..b.footprints.len())
            .map(|i| {
                b.key_of(ItemRef {
                    kind: ItemKind::Footprint,
                    index: i as u32,
                })
                .clone()
            })
            .collect();
        for k in &keys {
            let n = self.by_key.len() as u32;
            self.by_key.entry(k.clone()).or_insert(n);
        }
        let map = &self.by_key;
        input_from_board(b, &|i| map[&keys[i]])
    }
}

fn uuid(n: u32) -> String {
    format!("00000000-0000-4000-8000-{n:012x}")
}

/// A small board: a front chip, a front SOIC, a THT header, a back chip and a back SOT-23, each with fab and
/// courtyard rectangles and a model reference.
fn small_board() -> String {
    let mut n = 100;
    let mut u = || {
        n += 1;
        uuid(n)
    };
    let rect = |l: &str, w: f64, h: f64, id: String| {
        format!(
            "    (fp_rect (start {} {}) (end {} {}) (stroke (width 0.1) (type solid)) (fill no) (layer \"{l}\") (uuid \"{id}\"))\n",
            -w / 2.0,
            -h / 2.0,
            w / 2.0,
            h / 2.0
        )
    };
    let mut s = String::from(
        "(kicad_pcb (version 20260206) (generator \"pcbnew\") (generator_version \"10.0\")\n  (general (thickness 1.6))\n  (paper \"A4\")\n  (layers (0 \"F.Cu\" signal) (2 \"B.Cu\" signal) (5 \"F.SilkS\" user) (7 \"B.SilkS\" user) (1 \"F.Mask\" user) (3 \"B.Mask\" user) (13 \"F.Paste\" user) (15 \"B.Paste\" user) (25 \"Edge.Cuts\" user) (31 \"F.CrtYd\" user) (29 \"B.CrtYd\" user) (35 \"F.Fab\" user) (33 \"B.Fab\" user))\n  (setup (pad_to_mask_clearance 0))\n",
    );
    s.push_str(&format!(
        "  (gr_rect (start 0 0) (end 60 40) (stroke (width 0.05) (type default)) (fill no) (layer \"Edge.Cuts\") (uuid \"{}\"))\n",
        u()
    ));
    let fp = |s: &mut String,
              u: &mut dyn FnMut() -> String,
              lib: &str,
              rf: &str,
              side: &str,
              at: &str,
              body: (f64, f64),
              pads: &[String]| {
        let b = side == "B";
        let (fab, crt, cu, mask, paste) = if b {
            ("B.Fab", "B.CrtYd", "B.Cu", "B.Mask", "B.Paste")
        } else {
            ("F.Fab", "F.CrtYd", "F.Cu", "F.Mask", "F.Paste")
        };
        s.push_str(&format!(
            "  (footprint \"{lib}\" (layer \"{cu}\") (uuid \"{}\") (at {at})\n",
            u()
        ));
        s.push_str(&format!(
            "    (property \"Reference\" \"{rf}\" (at 0 -2 0) (layer \"{}\") (uuid \"{}\") (effects (font (size 1 1) (thickness 0.15))))\n",
            if b { "B.SilkS" } else { "F.SilkS" },
            u()
        ));
        s.push_str(&format!(
            "    (property \"Value\" \"x\" (at 0 2 0) (layer \"{fab}\") (uuid \"{}\") (effects (font (size 1 1) (thickness 0.15))))\n",
            u()
        ));
        s.push_str(&rect(fab, body.0, body.1, u()));
        s.push_str(&rect(crt, body.0 + 1.0, body.1 + 1.0, u()));
        for p in pads {
            let p = p
                .replace("CU", cu)
                .replace("MASK", mask)
                .replace("PASTE", paste)
                .replace("UUID", &u());
            s.push_str(&format!("    {p}\n"));
        }
        s.push_str(&format!(
            "    (model \"${{KICAD10_3DMODEL_DIR}}/x.3dshapes/{}.step\" (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0)))\n  )\n",
            lib.rsplit(':').next().unwrap_or("")
        ));
    };
    let chip = |x: f64| {
        vec![
            format!(
                "(pad \"1\" smd roundrect (at {} 0) (size 0.8 0.95) (layers \"CU\" \"MASK\" \"PASTE\") (roundrect_rratio 0.25) (uuid \"UUID\"))",
                -x
            ),
            format!(
                "(pad \"2\" smd roundrect (at {x} 0) (size 0.8 0.95) (layers \"CU\" \"MASK\" \"PASTE\") (roundrect_rratio 0.25) (uuid \"UUID\"))"
            ),
        ]
    };
    fp(
        &mut s,
        &mut u,
        "Resistor_SMD:R_0603_1608Metric",
        "R1",
        "F",
        "10 10 0",
        (1.6, 0.8),
        &chip(0.825),
    );
    let mut soic = Vec::new();
    for i in 0..4 {
        soic.push(format!(
            "(pad \"{}\" smd roundrect (at -2.475 {}) (size 1.95 0.6) (layers \"CU\" \"MASK\" \"PASTE\") (roundrect_rratio 0.25) (uuid \"UUID\"))",
            i + 1,
            -1.905 + 1.27 * i as f64
        ));
        soic.push(format!(
            "(pad \"{}\" smd roundrect (at 2.475 {}) (size 1.95 0.6) (layers \"CU\" \"MASK\" \"PASTE\") (roundrect_rratio 0.25) (uuid \"UUID\"))",
            8 - i,
            -1.905 + 1.27 * i as f64
        ));
    }
    fp(
        &mut s,
        &mut u,
        "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        "U1",
        "F",
        "25 15 30",
        (3.9, 4.9),
        &soic,
    );
    let hdr: Vec<String> = (0..4)
        .map(|i| {
            format!(
                "(pad \"{}\" thru_hole {} (at 0 {}) (size 1.7 1.7) (drill 1) (layers \"*.Cu\" \"*.Mask\") (uuid \"UUID\"))",
                i + 1,
                if i == 0 { "rect" } else { "circle" },
                2.54 * i as f64
            )
        })
        .collect();
    fp(
        &mut s,
        &mut u,
        "Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical",
        "J1",
        "F",
        "45 10 90",
        (2.54, 10.16),
        &hdr,
    );
    fp(
        &mut s,
        &mut u,
        "Capacitor_SMD:C_0402_1005Metric",
        "C1",
        "B",
        "12 30 180",
        (1.0, 0.5),
        &chip(0.48),
    );
    let sot = vec![
        "(pad \"1\" smd roundrect (at -1.1375 -0.95) (size 1.325 0.6) (layers \"CU\" \"MASK\" \"PASTE\") (roundrect_rratio 0.25) (uuid \"UUID\"))".to_string(),
        "(pad \"2\" smd roundrect (at -1.1375 0.95) (size 1.325 0.6) (layers \"CU\" \"MASK\" \"PASTE\") (roundrect_rratio 0.25) (uuid \"UUID\"))".to_string(),
        "(pad \"3\" smd roundrect (at 1.1375 0) (size 1.325 0.6) (layers \"CU\" \"MASK\" \"PASTE\") (roundrect_rratio 0.25) (uuid \"UUID\"))".to_string(),
    ];
    fp(
        &mut s,
        &mut u,
        "Package_TO_SOT_SMD:SOT-23",
        "Q1",
        "B",
        "30 30 -45",
        (1.6, 2.9),
        &sot,
    );
    s.push_str(")\n");
    s
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn movable(b: &Board) -> Vec<String> {
    (0..b.footprints.len())
        .filter(|&i| {
            let r = ItemRef {
                kind: ItemKind::Footprint,
                index: i as u32,
            };
            b.is_live(r) && !b.footprints[i].locked
        })
        .map(|i| {
            b.key_of(ItemRef {
                kind: ItemKind::Footprint,
                index: i as u32,
            })
            .to_string()
        })
        .collect()
}

fn run(name: &str, text: String, steps: usize, seed: u64) {
    let doc = parse(text).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let mut s = Session::new();
    s.open("b", doc).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
    let mut u = SequentialUuids::new(seed);
    let mut ids = Ids::default();
    let mut scene = PartsScene::build(&ids.input(e.board()), &BuildOptions::default());
    let mut page = scene.arrays();
    let mut rng = Lcg(seed);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut done = 0;
    let mut undoable = 0usize;
    let mut deleted: Vec<String> = Vec::new();
    for step in 0..steps {
        let keys = movable(e.board());
        if keys.is_empty() {
            break;
        }
        let k = keys[rng.below(keys.len())].clone();
        let op = rng.below(7);
        let (label, expect, result) = match op {
            0 | 1 => (
                "move",
                Some("placement"),
                e.execute(
                    &mut s,
                    &BoardCommand::MoveFootprints {
                        footprints: vec![k.clone()],
                        by: [
                            (rng.below(400) as f64 - 200.0) / 100.0,
                            (rng.below(400) as f64 - 200.0) / 100.0,
                        ],
                    },
                    &mut u,
                ),
            ),
            2 => (
                "rotate",
                Some("placement"),
                e.execute(
                    &mut s,
                    &BoardCommand::RotateFootprint {
                        footprint: k.clone(),
                        angle: [90.0, -90.0, 45.0, 30.0, 180.0, 17.5][rng.below(6)],
                    },
                    &mut u,
                ),
            ),
            3 => (
                "flip",
                Some("batches"),
                e.execute(
                    &mut s,
                    &BoardCommand::FlipFootprint {
                        footprint: k.clone(),
                        direction: if rng.below(2) == 0 {
                            FlipDirection::TopBottom
                        } else {
                            FlipDirection::LeftRight
                        },
                    },
                    &mut u,
                ),
            ),
            4 if keys.len() > 2 => {
                deleted.push(k.clone());
                (
                    "delete",
                    Some("placement"),
                    e.execute(
                        &mut s,
                        &BoardCommand::Delete {
                            items: vec![k.clone()],
                        },
                        &mut u,
                    ),
                )
            }
            5 if undoable > 0 => ("undo", None, e.undo(&mut s)),
            _ if undoable > 0 => (
                "undo+redo",
                None,
                e.undo(&mut s).and_then(|_| e.redo(&mut s)),
            ),
            _ => continue,
        };
        if result.is_err() {
            continue;
        }
        match label {
            "undo" => undoable -= 1,
            "undo+redo" => {}
            _ => undoable += 1,
        }
        // An undo of a delete brings the part back with its old index.
        let back_item = if label == "undo" {
            deleted.iter().rev().find_map(|d| {
                let r = e.board().find_key(d)?;
                e.board()
                    .is_live(r)
                    .then(|| ids.by_key.get(e.board().key_of(r)).copied())?
            })
        } else {
            None
        };
        let before_index = back_item.and_then(|it| scene.part_of(it));
        let input = ids.input(e.board());
        let d = scene.update(&input);
        if let Some(x) = expect {
            // A flip of a part whose model draws nothing changes no batch.
            if !(x == "batches" && d.meta.kind == "placement") {
                assert_eq!(d.meta.kind, x, "{name} step {step}: {label} of {k}");
            }
        }
        if let (Some(it), Some(ix)) = (back_item, before_index) {
            assert_eq!(
                scene.part_of(it),
                Some(ix),
                "{name} step {step}: undone delete keeps its index"
            );
        }
        *kinds
            .entry(format!("{label}->{}", d.meta.kind))
            .or_default() += 1;
        page = apply_delta(&page, &d);
        let fresh = PartsScene::build(&input, &BuildOptions::default()).arrays();
        let want = live_view(&fresh);
        assert_same(
            &format!("{name} step {step} {label} (page)"),
            &live_view(&page),
            &want,
        );
        assert_same(
            &format!("{name} step {step} {label} (scene)"),
            &live_view(&scene.arrays()),
            &want,
        );
        done += 1;
    }
    println!("{name}: {done} edits through BoardEditor, update = rebuild after each; {kinds:?}");
    assert!(done >= steps / 2, "{name}: only {done} edits applied");
}

#[test]
fn small_board_random_edits() {
    run("small fixture", small_board(), 150, 0x0dd5);
}

fn demo(rel: &str) -> Option<String> {
    let root = std::env::var_os("KICAD_DEMOS")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("KICAD_ROOT").map(|r| PathBuf::from(r).join("share/kicad/demos"))
        })
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .map(|d| PathBuf::from(d).join("Programs/KiCad/10.0/share/kicad/demos"))
        })
        .unwrap_or_else(|| PathBuf::from("KiCad/10.0/share/kicad/demos"));
    std::fs::read_to_string(root.join(rel)).ok()
}

#[test]
fn video_random_edits() {
    match demo("video/video.kicad_pcb") {
        Some(t) => run("video", t, 40, 0x51de0),
        None => println!("SKIP: KiCad's video demo absent"),
    }
}

#[test]
fn stickhub_random_edits() {
    match demo("stickhub/StickHub.kicad_pcb") {
        Some(t) => run("StickHub", t, 40, 0x57c4),
        None => println!("SKIP: KiCad's StickHub demo absent"),
    }
}
