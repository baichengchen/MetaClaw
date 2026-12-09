//! Checks against KiCad, on each board under test (KiCad demo boards, then the reference project's
//! boards). On the untouched board this crate must report the numbers of unconnected items and dangling
//! tracks and vias that `kicad-cli pcb drc` reports, and per rule the findings KiCad reports of the same
//! kind (clearance pairs, track width, via sizes, edge clearance, courtyards). Into a copy of each board
//! are then seeded two tracks of different nets
//! 0.03 mm apart, a 0.05 mm track and a footprint moved onto another; both this crate and
//! `kicad-cli pcb drc` must flag each at the same place (0.2 mm) with the same items, and every copper
//! pair KiCad flags (clearance, short, crossing) must be one this crate flags, and the other way round.
//! A rule the board's project sets to `ignore` is not in KiCad's report and is not compared (printed).

mod common;

use std::collections::BTreeSet;
use std::time::Instant;

use metaclaw_kicad::{Session, parse};
use metaclaw_kicad_pcb::{
    BBox, BoardCommand, BoardEditor, CheckOptions, ItemKind, Marker, ProjectRules, Pt, Rule,
    SequentialUuids, Side,
};
use serde_json::Value;

fn rules_of(p: &std::path::Path) -> Option<ProjectRules> {
    common::project_of(p).map(|x| ProjectRules::parse(&common::read(&x)).unwrap())
}

fn count(m: &[Marker], r: Rule) -> usize {
    m.iter().filter(|x| x.rule == r).count()
}

/// KiCad's DRC violation types that correspond to each of this crate's rules (connectivity aside), and
/// a word the first item's description must contain (this crate checks the sizes of tracks
/// and vias, not of pads: KiCad's `annular_width` and `drill_out_of_range` of pads are not compared).
const KICAD_TYPES: [(Rule, &[&str], &str); 7] = [
    (
        Rule::Clearance,
        &["clearance", "shorting_items", "tracks_crossing"],
        "",
    ),
    (Rule::TrackWidth, &["track_width"], "track"),
    (Rule::ViaDiameter, &["via_diameter"], "via "),
    (Rule::ViaDrill, &["drill_out_of_range"], "via "),
    (Rule::ViaAnnularRing, &["annular_width"], "via "),
    (Rule::CopperEdgeClearance, &["copper_edge_clearance"], ""),
    (Rule::CourtyardOverlap, &["courtyards_overlap"], ""),
];

#[test]
fn untouched_boards_agree_with_kicad() {
    if !common::kicad_cli().exists() && std::env::var_os("METACLAW_DRC_REPORTS").is_none() {
        common::skip("untouched_boards_agree_with_kicad", "kicad-cli absent");
        return;
    }
    let mut failures = Vec::new();
    let mut neutral = 0;
    for tb in common::boards_under_test() {
        let (name, p) = (&tb.name, &tb.path);
        // Routing changes these counts: take them from KiCad's DRC of an untouched copy.
        let dir = common::scratch(&format!("checks-{name}"));
        let drc = common::drc_json(&common::copy_board(p, &dir)).expect("kicad-cli report");
        common::remove_scratch(&dir);
        let unconnected = drc["unconnected_items"].as_array().map_or(0, Vec::len);
        let of_type = |t: &str| {
            drc["violations"]
                .as_array()
                .map_or(0, |v| v.iter().filter(|x| x["type"] == t).count())
        };
        let (tracks, vias) = (of_type("track_dangling"), of_type("via_dangling"));
        let l = common::load(p);
        let e = BoardEditor::open("b", &l.doc, rules_of(p)).unwrap();
        let t = Instant::now();
        let m = e.checks(&CheckOptions::default());
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "{name}: {} markers in {ms:.1} ms: unconnected {} (KiCad {unconnected}), dangling tracks {}              (KiCad {tracks}), dangling vias {} (KiCad {vias})",
            m.len(),
            count(&m, Rule::Unconnected),
            count(&m, Rule::TrackDangling),
            count(&m, Rule::ViaDangling),
        );
        let ignored = common::ignored_rules(p);
        for (rule, kicad, want) in [
            (Rule::Unconnected, "unconnected_items", unconnected),
            (Rule::TrackDangling, "track_dangling", tracks),
            (Rule::ViaDangling, "via_dangling", vias),
        ] {
            if ignored.contains(kicad) {
                println!("  {rule:?}: not compared (the project ignores {kicad})");
                continue;
            }
            if rule == Rule::Unconnected && !common::unconnected_listed_in_full(&drc) {
                println!(
                    "  SKIPPED {rule:?} of {name}: KiCad's report lists only its first {} unconnected items",
                    common::KICAD_DRC_UNCONNECTED_LISTED
                );
                continue;
            }
            if count(&m, rule) != want {
                failures.push(format!(
                    "{name}: {rule:?}: ours {} KiCad {want}",
                    count(&m, rule)
                ));
            }
        }
        let kicad_of = |types: &[&str], prefix: &str| -> Vec<Value> {
            drc["violations"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|x| types.iter().any(|t| x["type"] == *t))
                .filter(|x| {
                    x["items"][0]["description"]
                        .as_str()
                        .unwrap_or("")
                        .to_lowercase()
                        .contains(prefix)
                })
                .cloned()
                .collect()
        };
        for (rule, types, prefix) in KICAD_TYPES {
            if types.iter().all(|t| ignored.contains(*t)) {
                println!(
                    "  {rule:?}: not compared (the project ignores {}; ours {})",
                    types.join(" + "),
                    count(&m, rule)
                );
                continue;
            }
            let theirs = kicad_of(types, prefix).len();
            let ours = count(&m, rule);
            println!(
                "  {rule:?}: ours {ours}, KiCad {theirs} ({})",
                types.join(" + ")
            );
            if ours != theirs {
                failures.push(format!("{name}: {rule:?}: ours {ours} KiCad {theirs}"));
                for x in m.iter().filter(|x| x.rule == rule).take(5) {
                    println!("    ours: {} at {:?} {:?}", x.message, x.pos, x.items);
                }
                for x in kicad_of(types, prefix).iter().take(5) {
                    println!("    KiCad: {} {}", x["type"], x["description"]);
                }
            }
        }
        let other: Vec<&Marker> = m
            .iter()
            .filter(|x| x.rule == Rule::CopperOutsideOutline || x.rule == Rule::ZoneNeedsRefill)
            .collect();
        for x in &other {
            println!("  other: {x:?}");
        }
        if tb.neutral {
            neutral += 1;
        }
    }
    for f in &failures {
        println!("FAIL {f}");
    }
    common::assert_neutral_coverage("untouched_boards_agree_with_kicad", neutral);
    assert!(failures.is_empty(), "{} differences", failures.len());
}

/// A point on the board where the box from (-0.5, -0.5) to (2.5, 0.7) around it holds no F.Cu copper
/// (fills included) and stays 0.5 mm inside the outline (None when the board has no such place).
fn free_spot(e: &BoardEditor, skip: &[Pt]) -> Option<Pt> {
    let b = e.board();
    let bb = b.outline.bbox;
    for i in 1..400 {
        for j in 1..200 {
            let p = Pt::new(
                bb.min.x + bb.width() * i as f64 / 400.0,
                bb.min.y + bb.height() * j as f64 / 200.0,
            );
            if skip.iter().any(|q| q.dist(p) < 4.0) {
                continue;
            }
            let area = BBox {
                min: p.plus(Pt::new(-0.5, -0.5)),
                max: p.plus(Pt::new(2.5, 0.7)),
            };
            let corners = [
                area.min,
                area.max,
                Pt::new(area.min.x, area.max.y),
                Pt::new(area.max.x, area.min.y),
            ];
            let inside = corners.iter().all(|&c| {
                b.outline.contains(c)
                    && b.outline.polygons.iter().all(|q| {
                        metaclaw_kicad_pcb::geom::dist_to_polyline(c, &q.outer, true) > 0.5
                    })
            });
            if !inside {
                continue;
            }
            let probe = metaclaw_kicad_pcb::CuItem {
                item: metaclaw_kicad_pcb::ItemRef {
                    kind: ItemKind::Track,
                    index: u32::MAX,
                },
                fill: None,
                net: 0,
                layers: b.layers.set_of(&["F.Cu"]),
                geom: metaclaw_kicad_pcb::CuGeom::Polys {
                    rings: vec![corners_ring(&area)],
                    r: 0.0,
                },
                bbox: area,
            };
            let mut busy = false;
            e.copper().query(&area.inflate(0.3), probe.layers, |_, c| {
                if !c.is_fill() || metaclaw_kicad_pcb::gap(&probe, c, 0.3).0 < 0.3 {
                    busy = true;
                }
            });
            if !busy {
                return Some(p);
            }
        }
    }
    None
}

fn corners_ring(b: &BBox) -> Vec<Pt> {
    vec![
        b.min,
        Pt::new(b.max.x, b.min.y),
        b.max,
        Pt::new(b.min.x, b.max.y),
    ]
}

fn pairs(markers: &[Marker]) -> BTreeSet<(String, String)> {
    markers
        .iter()
        .filter(|m| m.rule == Rule::Clearance)
        .map(|m| {
            let (a, b) = (m.items[0].clone(), m.items[1].clone());
            if a <= b { (a, b) } else { (b, a) }
        })
        .collect()
}

#[test]
fn seeded_violations_agree_with_kicad() {
    if !common::kicad_cli().exists() {
        common::skip("seeded_violations_agree_with_kicad", "kicad-cli absent");
        return;
    }
    let mut neutral = 0;
    for tb in common::boards_under_test() {
        if seeded(&tb.name, &tb.path) && tb.neutral {
            neutral += 1;
        }
    }
    common::assert_neutral_coverage("seeded_violations_agree_with_kicad", neutral);
}

/// Seed the violations into a copy of one board and compare with KiCad; false when the board has no
/// free place for the seeded tracks.
fn seeded(name: &str, path: &std::path::Path) -> bool {
    let ignored = common::ignored_rules(path);
    let needed = [
        "clearance",
        "shorting_items",
        "tracks_crossing",
        "track_width",
        "courtyards_overlap",
    ];
    if let Some(r) = needed.iter().find(|r| ignored.contains(**r)) {
        common::skip(
            "seeded_violations_agree_with_kicad",
            &format!("{name}: the project ignores {r}"),
        );
        return false;
    }
    let l = common::load(path);
    let mut s = Session::new();
    s.open("b", l.doc).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), rules_of(path)).unwrap();
    let mut u = SequentialUuids::new(0xc0de);
    // Two nets with pads on F.Cu, other than the net with the most pads.
    let b = e.board();
    let busiest = common::busiest_net(b).unwrap_or(0);
    let mut nets: Vec<String> = b
        .pads
        .iter()
        .filter(|p| p.net != 0 && p.net != busiest)
        .filter(|p| p.layers.contains(b.layers.get("F.Cu").unwrap()))
        .map(|p| b.net(p.net).name.clone())
        .collect();
    nets.sort();
    nets.dedup();
    let (na, nb) = (nets[0].clone(), nets[1].clone());
    let Some(p1) = free_spot(&e, &[]) else {
        common::skip(
            "seeded_violations_agree_with_kicad",
            &format!("{name}: no free place"),
        );
        return false;
    };
    let Some(p2) = free_spot(&e, &[p1]) else {
        common::skip(
            "seeded_violations_agree_with_kicad",
            &format!("{name}: no second free place"),
        );
        return false;
    };
    let add = |s: &mut Session,
               e: &mut BoardEditor,
               u: &mut SequentialUuids,
               a: Pt,
               z: Pt,
               w: f64,
               net: &str| {
        e.execute(
            s,
            &BoardCommand::AddTrack {
                start: [a.x, a.y],
                end: [z.x, z.y],
                mid: None,
                width: w,
                layer: "F.Cu".into(),
                net: net.into(),
            },
            u,
        )
        .unwrap();
        e.board().tracks.last().map(|t| t.key.to_string()).unwrap()
    };
    // Gap 0.03 mm: centre lines 0.13 apart, width 0.1.
    let ta = add(
        &mut s,
        &mut e,
        &mut u,
        p1,
        p1.plus(Pt::new(2.0, 0.0)),
        0.1,
        &na,
    );
    let tb = add(
        &mut s,
        &mut e,
        &mut u,
        p1.plus(Pt::new(0.0, 0.13)),
        p1.plus(Pt::new(2.0, 0.13)),
        0.1,
        &nb,
    );
    // A track thinner than the board's minimum track width (0.05 mm, or half the minimum when that is
    // smaller); without a minimum neither KiCad nor this crate flags it.
    let min_w = e.rules().minimums.min_track_width.unwrap_or(0.0);
    let thin = if min_w > 0.0 {
        (min_w / 2.0).min(0.05)
    } else {
        0.05
    };
    let thin_flagged = usize::from(min_w > thin);
    let tc = add(
        &mut s,
        &mut e,
        &mut u,
        p2,
        p2.plus(Pt::new(2.0, 0.0)),
        thin,
        &na,
    );
    // Footprint F moved onto G (two front parts with courtyards, F's origin 0.3 mm beside G's).
    let cy = e.courtyards();
    let front: Vec<u32> = cy
        .iter()
        .filter(|(f, side, _)| *side == Side::Front && !e.board().footprints[*f as usize].locked)
        .map(|(f, _, _)| *f)
        .collect();
    let (fi, gi) = (front[0], front[front.len() / 2]);
    let (f, g) = (
        &e.board().footprints[fi as usize],
        &e.board().footprints[gi as usize],
    );
    let (fk, gk) = (f.key.to_string(), g.key.to_string());
    let by = g.at.plus(Pt::new(0.3, 0.0)).minus(f.at);
    e.execute(
        &mut s,
        &BoardCommand::MoveFootprints {
            footprints: vec![fk.clone()],
            by: [by.x, by.y],
        },
        &mut u,
    )
    .unwrap();
    assert!(
        e.differences_from_rebuild(s.document("b").unwrap())
            .is_empty()
    );
    let t = Instant::now();
    let ours = e.checks(&CheckOptions::default());
    println!(
        "{name} seeded: {} markers in {:.1} ms (tracks {ta} / {tb} on {na} / {nb}, thin {tc}, {} onto {})",
        ours.len(),
        t.elapsed().as_secs_f64() * 1e3,
        e.board().footprints[fi as usize].reference,
        e.board().footprints[gi as usize].reference
    );
    let dir = common::scratch(&format!("seeded-{name}"));
    let file = dir.join(path.file_name().unwrap());
    std::fs::write(&file, s.serialize("b").unwrap()).unwrap();
    if let Some(pro) = common::project_of(path) {
        std::fs::copy(pro, file.with_extension("kicad_pro")).unwrap();
    }
    let drc = common::drc_json(&file).expect("kicad-cli");
    let v = drc["violations"].as_array().cloned().unwrap_or_default();
    let items_of = |x: &Value| -> Vec<String> {
        x["items"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|i| i["uuid"].as_str().unwrap_or("").to_string())
                    .collect()
            })
            .unwrap_or_default()
    };
    let pos_of = |x: &Value| {
        Pt::new(
            x["items"][0]["pos"]["x"].as_f64().unwrap_or(f64::NAN),
            x["items"][0]["pos"]["y"].as_f64().unwrap_or(f64::NAN),
        )
    };
    let mut kinds = std::collections::BTreeMap::new();
    for x in &v {
        *kinds
            .entry(x["type"].as_str().unwrap_or("").to_string())
            .or_insert(0) += 1;
    }
    println!("KiCad violations by type: {kinds:?}");
    // 1. The 0.03 mm gap.
    let k_clear: Vec<&Value> = v
        .iter()
        .filter(|x| {
            x["type"] == "clearance" && {
                let it = items_of(x);
                it.contains(&ta) && it.contains(&tb)
            }
        })
        .collect();
    let o_clear: Vec<&Marker> = ours
        .iter()
        .filter(|m| m.rule == Rule::Clearance && m.items.contains(&ta) && m.items.contains(&tb))
        .collect();
    assert_eq!(k_clear.len(), 1, "KiCad flags the 0.03 mm gap once");
    assert_eq!(o_clear.len(), 1, "we flag the 0.03 mm gap once");
    let ko = Pt::new(
        k_clear[0]["items"][0]["pos"]["x"].as_f64().unwrap(),
        k_clear[0]["items"][0]["pos"]["y"].as_f64().unwrap(),
    );
    println!(
        "gap: KiCad '{}' at item {ko:?}; ours {:.4} < {:.4} at {:?}",
        k_clear[0]["description"],
        o_clear[0].measured.unwrap(),
        o_clear[0].limit.unwrap(),
        o_clear[0].pos
    );
    assert!((o_clear[0].measured.unwrap() - 0.03).abs() < 1e-6);
    // KiCad's item position is the track's start; the violation lies on the segment between.
    let our = Pt::new(o_clear[0].pos[0], o_clear[0].pos[1]);
    assert!(metaclaw_kicad_pcb::geom::dist_to_segment(our, p1, p1.plus(Pt::new(2.0, 0.13))) < 0.2);
    // 2. The thin track.
    let k_w: Vec<&Value> = v
        .iter()
        .filter(|x| x["type"] == "track_width" && items_of(x).contains(&tc))
        .collect();
    let o_w: Vec<&Marker> = ours
        .iter()
        .filter(|m| m.rule == Rule::TrackWidth && m.items.contains(&tc))
        .collect();
    assert_eq!(
        (k_w.len(), o_w.len()),
        (thin_flagged, thin_flagged),
        "thin track flagged by both (board minimum {min_w} mm)"
    );
    if thin_flagged == 1 {
        println!(
            "width: KiCad '{}'; ours {}",
            k_w[0]["description"], o_w[0].message
        );
    }
    let all_w = v.iter().filter(|x| x["type"] == "track_width").count();
    assert_eq!(all_w, count(&ours, Rule::TrackWidth));
    // 3. The courtyards.
    let k_cy: Vec<&Value> = v
        .iter()
        .filter(|x| {
            x["type"] == "courtyards_overlap" && {
                let it = items_of(x);
                it.contains(&fk) && it.contains(&gk)
            }
        })
        .collect();
    let o_cy: Vec<&Marker> = ours
        .iter()
        .filter(|m| {
            m.rule == Rule::CourtyardOverlap && m.items.contains(&fk) && m.items.contains(&gk)
        })
        .collect();
    assert_eq!(
        (k_cy.len(), o_cy.len()),
        (1, 1),
        "courtyard overlap flagged by both"
    );
    let kp = pos_of(k_cy[0]);
    // KiCad gives a footprint's position; ours is a point of the overlap: it lies on (or within 0.1 mm
    // of) both front courtyards.
    let op = Pt::new(o_cy[0].pos[0], o_cy[0].pos[1]);
    let on_courtyard = |fp: u32| {
        e.courtyards().iter().any(|(f, side, rings)| {
            *f == fp
                && *side == Side::Front
                && rings.iter().any(|r| {
                    metaclaw_kicad_pcb::geom::point_in_ring(op, r)
                        || metaclaw_kicad_pcb::geom::dist_to_polyline(op, r, true) < 0.1
                })
        })
    };
    assert!(
        on_courtyard(fi) && on_courtyard(gi),
        "courtyard marker {op:?} not on both courtyards (KiCad {kp:?})"
    );
    println!(
        "courtyards: KiCad '{}' item at {kp:?}; ours at {:?}",
        k_cy[0]["description"], o_cy[0].pos
    );
    assert_eq!(
        v.iter()
            .filter(|x| x["type"] == "courtyards_overlap")
            .count(),
        count(&ours, Rule::CourtyardOverlap)
    );
    // Every copper pair: KiCad's clearance / short / crossing against ours.
    let theirs: BTreeSet<(String, String)> = v
        .iter()
        .filter(|x| {
            matches!(
                x["type"].as_str(),
                Some("clearance") | Some("shorting_items") | Some("tracks_crossing")
            )
        })
        .filter_map(|x| {
            let it = items_of(x);
            (it.len() == 2).then(|| {
                if it[0] <= it[1] {
                    (it[0].clone(), it[1].clone())
                } else {
                    (it[1].clone(), it[0].clone())
                }
            })
        })
        .collect();
    let mine = pairs(&ours);
    // Pairs with a zone this crate marks as needing a refill are explained: KiCad checks against the old
    // fill, this crate does not trust it (README, "Zone fills").
    let stale = e.stale_zone_keys();
    let explained = |p: &(String, String)| stale.contains(&p.0) || stale.contains(&p.1);
    for p in theirs.difference(&mine).filter(|p| explained(p)) {
        println!("explained: KiCad pair {p:?} involves a zone that needs a refill here");
    }
    let only_kicad: Vec<_> = theirs.difference(&mine).filter(|p| !explained(p)).collect();
    let only_ours: Vec<_> = mine.difference(&theirs).collect();
    println!(
        "copper pairs: KiCad {}, ours {}; only KiCad {only_kicad:?}; only ours {only_ours:?}",
        theirs.len(),
        mine.len()
    );
    assert!(only_kicad.is_empty() && only_ours.is_empty());
    let _ = ItemKind::Track;
    common::remove_scratch(&dir);
    true
}

#[allow(dead_code)]
fn reparse(s: &Session) -> metaclaw_kicad::Document {
    parse(String::from_utf8(s.serialize("b").unwrap()).unwrap()).unwrap()
}
