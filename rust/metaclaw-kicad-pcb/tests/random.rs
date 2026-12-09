//! 300 random valid commands on each board under test (KiCad demo boards, then the reference project's
//! boards; every command kind), with the pick index
//! and connectivity queried in between; after every twentieth command the incrementally kept model, pick
//! index, render geometry and connectivity must equal those of a board built from the printed text; then
//! all are undone in reverse order and every byte of the original must come back.

mod common;

use std::time::Instant;

use metaclaw_kicad::Session;
use metaclaw_kicad_pcb::{
    BoardCommand, BoardEditor, FlipDirection, GraphicShape, ItemKind, ItemRef, KeepoutRules,
    LayerSet, Pt, SequentialUuids, TrackEnd,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn f(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next() % 1_000_000) as f64 / 1e6
    }
}

fn live(e: &BoardEditor, kind: ItemKind, f: impl Fn(u32) -> bool) -> Vec<u32> {
    let b = e.board();
    (0..b.len_of(kind) as u32)
        .filter(|&i| b.is_live(ItemRef { kind, index: i }) && f(i))
        .collect()
}

fn pick(r: &mut Rng, v: &[u32]) -> Option<u32> {
    (!v.is_empty()).then(|| v[r.below(v.len())])
}

/// A random command that fits the board as it is now (None when the choice found nothing to act on).
fn random_command(e: &BoardEditor, r: &mut Rng, step: usize) -> Option<BoardCommand> {
    let b = e.board();
    let key = |kind, i: u32| b.key_of(ItemRef { kind, index: i }).to_string();
    let fps = live(e, ItemKind::Footprint, |i| !b.footprints[i as usize].locked);
    let tracks = live(e, ItemKind::Track, |i| !b.tracks[i as usize].locked);
    let vias = live(e, ItemKind::Via, |i| !b.vias[i as usize].locked);
    let zones = live(e, ItemKind::Zone, |i| {
        let z = &b.zones[i as usize];
        z.owner.is_none() && !z.locked && !z.polygons.is_empty()
    });
    let graphics = live(e, ItemKind::Graphic, |i| {
        let g = &b.graphics[i as usize];
        g.owner.is_none() && !g.locked && b.layers.name(g.layer) != "Edge.Cuts"
    });
    let pads = live(e, ItemKind::Pad, |_| true);
    let copper: Vec<String> = b
        .layers
        .copper
        .iter()
        .map(|&l| b.layers.name(l).to_string())
        .collect();
    let nets: Vec<String> = b
        .nets
        .iter()
        .skip(1)
        .map(|n| n.name.clone())
        .filter(|n| !n.is_empty())
        .collect();
    let net = |r: &mut Rng| nets[r.below(nets.len())].clone();
    let near = |r: &mut Rng, p: Pt| [p.x + r.f(-2.0, 2.0), p.y + r.f(-2.0, 2.0)];
    let by = |r: &mut Rng| [r.f(-1.5, 1.5), r.f(-1.5, 1.5)];
    Some(match r.below(27) {
        0 | 1 => BoardCommand::MoveFootprints {
            footprints: vec![key(ItemKind::Footprint, pick(r, &fps)?)],
            by: by(r),
        },
        2 => BoardCommand::RotateFootprint {
            footprint: key(ItemKind::Footprint, pick(r, &fps)?),
            angle: [90.0, -90.0, 180.0, 45.0, 17.3][r.below(5)],
        },
        3 => BoardCommand::FlipFootprint {
            footprint: key(ItemKind::Footprint, pick(r, &fps)?),
            direction: if r.below(2) == 0 {
                FlipDirection::TopBottom
            } else {
                FlipDirection::LeftRight
            },
        },
        4 => BoardCommand::SetFootprintField {
            footprint: key(ItemKind::Footprint, pick(r, &fps)?),
            name: ["Value", "Reference", "MPN"][r.below(3)].into(),
            value: format!("V{step} \"q\""),
        },
        5 => BoardCommand::SetLocked {
            items: vec![key(ItemKind::Track, pick(r, &tracks)?)],
            locked: true,
        },
        6 => {
            // Unlock something locked (by this run or the file).
            let locked = live(e, ItemKind::Track, |i| b.tracks[i as usize].locked);
            BoardCommand::SetLocked {
                items: vec![key(ItemKind::Track, pick(r, &locked)?)],
                locked: false,
            }
        }
        7 | 8 => {
            let p = &b.pads[pick(r, &pads)? as usize];
            let start = [p.pos.x, p.pos.y];
            BoardCommand::AddTrack {
                start,
                end: near(r, p.pos),
                mid: None,
                width: [0.1, 0.15, 0.2][r.below(3)],
                layer: copper[r.below(copper.len())].clone(),
                net: b.net(p.net).name.clone(),
            }
        }
        9 => {
            let p = &b.pads[pick(r, &pads)? as usize];
            let a = p.pos;
            BoardCommand::AddTrack {
                start: [a.x, a.y],
                mid: Some([a.x + 0.5, a.y + 0.7]),
                end: [a.x + 1.0, a.y],
                width: 0.12,
                layer: copper[0].clone(),
                net: b.net(p.net).name.clone(),
            }
        }
        10 => {
            let mut items = Vec::new();
            for _ in 0..1 + r.below(3) {
                match r.below(4) {
                    0 => items.push(key(ItemKind::Via, pick(r, &vias)?)),
                    1 => items.push(key(ItemKind::Graphic, pick(r, &graphics)?)),
                    _ => items.push(key(ItemKind::Track, pick(r, &tracks)?)),
                }
            }
            items.sort();
            items.dedup();
            BoardCommand::Delete { items }
        }
        11 => BoardCommand::Delete {
            items: vec![key(ItemKind::Footprint, pick(r, &fps)?)],
        },
        12 => {
            let t = &b.tracks[pick(r, &tracks)? as usize];
            let end = if r.below(2) == 0 {
                TrackEnd::Start
            } else {
                TrackEnd::End
            };
            let at = if end == TrackEnd::Start {
                t.start
            } else {
                t.end
            };
            BoardCommand::MoveTrackEnd {
                track: t.key.to_string(),
                end,
                to: near(r, at),
                drag: r.below(2) == 0,
            }
        }
        13 => BoardCommand::MoveTracks {
            tracks: vec![key(ItemKind::Track, pick(r, &tracks)?)],
            by: by(r),
            drag: r.below(2) == 0,
        },
        14 => BoardCommand::SetTrackWidth {
            tracks: vec![key(ItemKind::Track, pick(r, &tracks)?)],
            width: r.f(0.08, 0.4),
        },
        15 => BoardCommand::SetTrackLayer {
            tracks: vec![key(ItemKind::Track, pick(r, &tracks)?)],
            layer: copper[r.below(copper.len())].clone(),
        },
        16 => BoardCommand::SetNet {
            items: vec![if r.below(2) == 0 {
                key(ItemKind::Via, pick(r, &vias)?)
            } else {
                key(ItemKind::Track, pick(r, &tracks)?)
            }],
            net: net(r),
        },
        17 => {
            let p = &b.pads[pick(r, &pads)? as usize];
            BoardCommand::AddVia {
                at: near(r, p.pos),
                size: 0.35,
                drill: 0.15,
                from: None,
                to: None,
                net: b.net(p.net).name.clone(),
            }
        }
        18 => BoardCommand::MoveVias {
            vias: vec![key(ItemKind::Via, pick(r, &vias)?)],
            by: by(r),
            drag: r.below(2) == 0,
        },
        19 => {
            let from = net(r);
            BoardCommand::RenameNet {
                to: format!("{from}_R{step}"),
                from,
            }
        }
        20 => BoardCommand::SetPadNet {
            pad: key(ItemKind::Pad, pick(r, &pads)?),
            net: if r.below(4) == 0 {
                String::new()
            } else {
                net(r)
            },
        },
        21 => {
            let zi = pick(r, &zones)?;
            let z = &b.zones[zi as usize];
            let n = z.polygons[0].len();
            let k = r.below(n);
            let q = z.polygons[0][k];
            match r.below(4) {
                0 => BoardCommand::MoveZoneVertex {
                    zone: z.key.to_string(),
                    polygon: 0,
                    index: k,
                    to: [q.x + r.f(-0.5, 0.5), q.y + r.f(-0.5, 0.5)],
                },
                1 => BoardCommand::MoveZone {
                    zone: z.key.to_string(),
                    by: by(r),
                },
                2 => BoardCommand::SetZonePriority {
                    zone: z.key.to_string(),
                    priority: r.below(4) as i64,
                },
                _ => BoardCommand::SetNet {
                    items: vec![z.key.to_string()],
                    net: net(r),
                },
            }
        }
        22 => {
            let p = b.pads[pick(r, &pads)? as usize].pos;
            BoardCommand::AddKeepout {
                layers: vec![copper[r.below(copper.len())].clone()],
                polygon: vec![[p.x, p.y], [p.x + 1.0, p.y], [p.x + 1.0, p.y + 1.0]],
                rules: KeepoutRules::default(),
                name: None,
            }
        }
        23 => {
            let p = b.pads[pick(r, &pads)? as usize].pos;
            let shape = match r.below(4) {
                0 => GraphicShape::Line {
                    start: [p.x, p.y],
                    end: near(r, p),
                },
                1 => GraphicShape::Circle {
                    center: [p.x, p.y],
                    radius: r.f(0.2, 2.0),
                },
                2 => GraphicShape::Rect {
                    start: [p.x, p.y],
                    end: near(r, p),
                },
                _ => GraphicShape::Arc {
                    start: [p.x, p.y],
                    mid: [p.x + 0.5, p.y + 0.4],
                    end: [p.x + 1.0, p.y],
                },
            };
            BoardCommand::AddGraphic {
                layer: ["F.SilkS", "B.SilkS", "Dwgs.User", "F.Cu"][r.below(4)].into(),
                shape,
                width: 0.12,
                fill: r.below(2) == 0,
            }
        }
        24 => {
            let gi = pick(r, &graphics)?;
            let p = b.graphics[gi as usize].shape.bbox().center();
            BoardCommand::SetGraphicShape {
                item: key(ItemKind::Graphic, gi),
                shape: GraphicShape::Poly {
                    points: vec![[p.x, p.y], [p.x + 1.0, p.y], [p.x, p.y + 1.0]],
                },
            }
        }
        25 => BoardCommand::MoveGraphics {
            items: vec![key(ItemKind::Graphic, pick(r, &graphics)?)],
            by: by(r),
        },
        _ => {
            let p = b.pads[pick(r, &pads)? as usize].pos;
            BoardCommand::AddText {
                layer: ["F.SilkS", "B.SilkS"][r.below(2)].into(),
                text: format!("T{step}"),
                at: [p.x, p.y],
                angle: r.f(0.0, 360.0),
                size: Some(0.8),
                thickness: None,
            }
        }
    })
}

#[test]
fn random_commands_on_each_board() {
    let mut neutral = 0;
    for tb in common::boards_under_test() {
        random_commands(&tb.name, &tb.path);
        if tb.neutral {
            neutral += 1;
        }
    }
    common::assert_neutral_coverage("random_commands_on_each_board", neutral);
}

fn random_commands(board: &str, path: &std::path::Path) {
    let original = std::fs::read(path).unwrap();
    let l = common::load(path);
    let rules = common::rules_of(path);
    let mut s = Session::new();
    s.open("b", l.doc).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), rules).unwrap();
    // Routing changes this count: take it from the board as opened.
    let unconnected0 = e.connectivity().unconnected();
    let mut u = SequentialUuids::new(0xa11);
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut done, mut refused, mut checks) = (0usize, 0usize, 0usize);
    let mut kinds = std::collections::BTreeMap::<String, usize>::new();
    let t0 = Instant::now();
    let mut exec_ms = 0.0f64;
    let mut slowest = (0.0f64, String::new());
    // `METACLAW_RANDOM_EVERY` compares with a rebuild after every that many commands (default 20); the
    // commands since the last comparison are printed when one differs.
    let every: usize = std::env::var("METACLAW_RANDOM_EVERY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20)
        .max(1);
    let mut recent: Vec<String> = Vec::new();
    while done < 300 {
        let Some(cmd) = random_command(&e, &mut r, done) else {
            continue;
        };
        let name = format!("{cmd:?}")
            .split([' ', '{'])
            .next()
            .unwrap_or("")
            .to_string();
        let t = Instant::now();
        match e.execute(&mut s, &cmd, &mut u) {
            Ok(_) => {
                let ms = t.elapsed().as_secs_f64() * 1e3;
                exec_ms += ms;
                if ms > slowest.0 {
                    slowest = (ms, name.clone());
                }
                done += 1;
                *kinds.entry(name).or_default() += 1;
                recent.push(format!("{cmd:?}").chars().take(300).collect());
            }
            Err(_) => {
                refused += 1;
                continue;
            }
        }
        // Queries between commands.
        let b = e.board();
        let q = Pt::new(
            r.f(b.outline.bbox.min.x, b.outline.bbox.max.x),
            r.f(b.outline.bbox.min.y, b.outline.bbox.max.y),
        );
        let _ = e.pick().hit_test(q, 0.2, LayerSet::ALL);
        let _ = e.connectivity().unconnected();
        if done % every == 0 {
            let t = Instant::now();
            let d = e.differences_from_rebuild(s.document("b").unwrap());
            checks += 1;
            println!(
                "{board}: after {done} commands: {} differences (comparison {:.0} ms), unconnected {}, zones needing refill {}",
                d.len(),
                t.elapsed().as_secs_f64() * 1e3,
                e.connectivity().unconnected(),
                e.stale_zones().len()
            );
            for x in d.iter().take(10) {
                println!("  {x}");
            }
            if !d.is_empty() {
                for c in &recent {
                    println!("  since the last comparison: {c}");
                }
                print_propagation_difference(&e, &s);
            }
            recent.clear();
            assert!(
                d.is_empty(),
                "{board}: state differs from a rebuild after {done} commands"
            );
        }
    }
    println!(
        "{board}: 300 commands ({refused} refused and skipped) in {:.1} s, execute + refresh {exec_ms:.0} ms in total, slowest {:.1} ms ({}); kinds {kinds:?}",
        t0.elapsed().as_secs_f64(),
        slowest.0,
        slowest.1
    );
    let t = Instant::now();
    for _ in 0..300 {
        e.undo(&mut s).unwrap();
    }
    println!("300 undos in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    assert!(
        s.serialize("b").unwrap() == original,
        "{board}: every byte restored"
    );
    let d = e.differences_from_rebuild(s.document("b").unwrap());
    assert!(d.is_empty(), "{board}: {d:?}");
    assert!(e.stale_zones().is_empty());
    assert_eq!(e.connectivity().unconnected(), unconnected0);
    assert!(checks >= 300 / every);
}

/// On a difference: the copper whose net KiCad's propagation changes, incrementally and in a rebuild.
fn print_propagation_difference(e: &BoardEditor, s: &Session) {
    let list = |e: &BoardEditor| -> std::collections::BTreeSet<String> {
        let b = e.board();
        e.connectivity()
            .propagated()
            .into_iter()
            .filter_map(|(id, from, to)| {
                let c = e.copper().get(id)?;
                Some(format!(
                    "{:?} {} {} -> {}",
                    c.item.kind,
                    b.key_of(c.item),
                    b.net(from).name,
                    b.net(to).name
                ))
            })
            .collect()
    };
    let doc = s.document("b").unwrap();
    let text = String::from_utf8(s.serialize("b").unwrap()).unwrap();
    let rebuilt_doc = metaclaw_kicad::parse(text).unwrap();
    let rebuilt = BoardEditor::open("r", &rebuilt_doc, Some(e.rules().clone())).unwrap();
    let (a, r) = (list(e), list(&rebuilt));
    for x in a.difference(&r) {
        println!("  propagated, only incremental: {x}");
    }
    for x in r.difference(&a) {
        println!("  propagated, only rebuilt: {x}");
    }
    let _ = doc;
}

/// Review: random commands interleaved with undo and redo on the two small fixtures (every pad shape,
/// blind / buried / micro vias, arcs, a group, a dimension, a pour with a hole), many seeds. After every
/// step the bytes are those recorded for that point of the history and the incremental state equals a
/// rebuild from the printed text; at the end everything is undone to the original bytes.
#[test]
fn random_steps_with_undo_and_redo_on_the_fixtures() {
    for file in ["synthetic_v9.kicad_pcb", "kicad_saved_small.kicad_pcb"] {
        let text = common::read(&common::fixtures().join(file));
        let mut steps = 0;
        for seed in 1..=25u64 {
            let mut s = Session::new();
            s.open("b", metaclaw_kicad::parse(text.clone()).unwrap())
                .unwrap();
            let mut e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
            let mut u = SequentialUuids::new(seed);
            let mut r = Rng(0x2545_f491_4f6c_dd1d ^ seed.wrapping_mul(0x9e37_79b9));
            // texts[k] = bytes after k applied commands; `at` = commands applied now.
            let mut texts: Vec<Vec<u8>> = vec![s.serialize("b").unwrap()];
            let mut at = 0usize;
            for step in 0..50 {
                let choice = r.below(10);
                if choice < 2 && at > 0 {
                    e.undo(&mut s).unwrap();
                    at -= 1;
                } else if choice < 4 && at + 1 < texts.len() {
                    e.redo(&mut s).unwrap();
                    at += 1;
                } else {
                    let Some(cmd) = random_command(&e, &mut r, step) else {
                        continue;
                    };
                    if e.execute(&mut s, &cmd, &mut u).is_err() {
                        assert_eq!(
                            s.serialize("b").unwrap(),
                            texts[at],
                            "{file} seed {seed}: refused {cmd:?} changed the bytes"
                        );
                        continue;
                    }
                    at += 1;
                    texts.truncate(at);
                    texts.push(s.serialize("b").unwrap());
                }
                steps += 1;
                assert_eq!(
                    s.serialize("b").unwrap(),
                    texts[at],
                    "{file} seed {seed} step {step}"
                );
                let d = e.differences_from_rebuild(s.document("b").unwrap());
                assert!(d.is_empty(), "{file} seed {seed} step {step}: {d:#?}");
            }
            while at > 0 {
                e.undo(&mut s).unwrap();
                at -= 1;
            }
            assert_eq!(s.serialize("b").unwrap(), texts[0], "{file} seed {seed}");
            assert!(e.stale_zones().is_empty(), "{file} seed {seed}");
        }
        println!("{file}: {steps} steps over 25 seeds, every one equal to a rebuild");
    }
}
