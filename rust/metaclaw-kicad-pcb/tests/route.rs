//! The routing helper on each board under test (KiCad demo boards, then the reference project's boards)
//! and KiCad's unrouted mixer demo: for each ratsnest line (up to 100 per board), a candidate from one
//! item of the line towards the other, on the start's layer. A board with fewer than five lines first has
//! ten of its tracks deleted (spread over the file) so that there are lines to route; the deletions are
//! undone at the end. The path has one
//! straight and one 45-degree segment, ends snapped on the target, and its clearance verdict equals the
//! clearance check run on the same tracks once they are added to the board.

mod common;

use std::collections::BTreeSet;
use std::time::Instant;

use metaclaw_kicad::Session;
use metaclaw_kicad_pcb::{
    BoardCommand, BoardEditor, ItemKind, Posture, Pt, RouteRequest, RouteStart, SequentialUuids,
    TrackEnd, corner,
};

#[test]
fn corners_are_45_degrees() {
    let a = Pt::new(0.0, 0.0);
    let b = Pt::new(5.0, 2.0);
    assert_eq!(corner(a, b, Posture::DiagonalFirst), Pt::new(2.0, 2.0));
    assert_eq!(corner(a, b, Posture::StraightFirst), Pt::new(3.0, 0.0));
    let c = Pt::new(-1.0, -4.0);
    assert_eq!(corner(a, c, Posture::DiagonalFirst), Pt::new(-1.0, -1.0));
}

#[test]
fn routes_along_the_ratsnest_of_each_board() {
    let mut neutral = 0;
    let mut boards = common::boards_under_test();
    let unrouted = common::demos_dir().join("multichannel/multichannel_mixer-unrouted.kicad_pcb");
    if unrouted.exists() {
        boards.push(common::TestBoard {
            name: "multichannel_mixer-unrouted".into(),
            path: unrouted,
            neutral: true,
        });
    }
    for tb in boards {
        if route_board(&tb.name, &tb.path) && tb.neutral {
            neutral += 1;
        }
    }
    common::assert_neutral_coverage("routes_along_the_ratsnest_of_each_board", neutral);
}

/// Route along the ratsnest of one board; false when it has no line even after the deletions.
fn route_board(name: &str, path: &std::path::Path) -> bool {
    let original = std::fs::read(path).unwrap();
    let l = common::load(path);
    let rules = common::rules_of(path);
    let mut s = Session::new();
    s.open("b", l.doc).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), rules).unwrap();
    let mut u = SequentialUuids::new(3);
    // Routing changes this count: take it from the board as opened.
    let before = e.connectivity().unconnected();
    assert_eq!(e.connectivity().edges().len(), before, "{name}");
    let mut deleted = 0;
    if before < 5 {
        let b = e.board();
        let tracks = common::live(b, ItemKind::Track, |i| {
            let t = &b.tracks[i as usize];
            !t.locked && t.net != 0 && t.mid.is_none()
        });
        let keys: Vec<String> = (1..=10)
            .filter_map(|k| tracks.get(tracks.len() * k / 11))
            .map(|&i| b.tracks[i as usize].key.to_string())
            .collect();
        for k in keys {
            e.execute(&mut s, &BoardCommand::Delete { items: vec![k] }, &mut u)
                .unwrap();
            deleted += 1;
        }
    }
    let mut edges = e.connectivity().edges();
    println!(
        "{name}: {before} ratsnest lines as opened, {} after {deleted} track deletions",
        edges.len()
    );
    if edges.is_empty() {
        common::skip(
            "routes_along_the_ratsnest_of_each_board",
            &format!("{name}: no ratsnest line"),
        );
        return false;
    }
    edges.truncate(100);
    let (mut tried, mut clear, mut snapped) = (0, 0, 0);
    let mut total_ms = 0.0;
    for edge in edges {
        let b = e.board();
        let (start, layer) = match edge.from.kind {
            ItemKind::Pad => {
                let p = &b.pads[edge.from.index as usize];
                let l = p.layers.iter().find(|&l| b.layers.is_copper(l)).unwrap();
                (
                    RouteStart::Pad {
                        pad: p.key.to_string(),
                    },
                    l,
                )
            }
            ItemKind::Via => {
                let v = &b.vias[edge.from.index as usize];
                (
                    RouteStart::Via {
                        via: v.key.to_string(),
                    },
                    v.from,
                )
            }
            ItemKind::Track => {
                let t = &b.tracks[edge.from.index as usize];
                let end = if t.start.dist(edge.from_pos) < t.end.dist(edge.from_pos) {
                    TrackEnd::Start
                } else {
                    TrackEnd::End
                };
                (
                    RouteStart::TrackEnd {
                        track: t.key.to_string(),
                        end,
                    },
                    t.layer,
                )
            }
            _ => continue,
        };
        // Aim at the target anchor if it is on the layer; otherwise the snap may find nothing.
        let req = RouteRequest {
            start,
            cursor: [edge.to_pos.x + 0.05, edge.to_pos.y - 0.05],
            layer: b.layers.name(layer).to_string(),
            width: None,
            snap_radius: None,
            posture: None,
        };
        let t = Instant::now();
        let c = e.route_candidate(&req).unwrap();
        total_ms += t.elapsed().as_secs_f64() * 1e3;
        tried += 1;
        // Geometry: each segment horizontal, vertical or diagonal.
        for w in c.points.windows(2) {
            let (dx, dy) = ((w[1][0] - w[0][0]).abs(), (w[1][1] - w[0][1]).abs());
            assert!(
                dx < 1e-9 || dy < 1e-9 || (dx - dy).abs() < 1e-9,
                "{:?}",
                c.points
            );
        }
        assert!(c.points.len() <= 3);
        if let Some(sn) = &c.snapped {
            snapped += 1;
            assert_eq!(c.points.last().unwrap(), &sn.pos);
        }
        if c.clear {
            clear += 1;
        }
        // The verdict equals the clearance check on the same tracks added to the board.
        let mut added = Vec::new();
        for w in c.points.windows(2) {
            e.execute(
                &mut s,
                &BoardCommand::AddTrack {
                    start: w[0],
                    end: w[1],
                    mid: None,
                    width: c.width,
                    layer: c.layer.clone(),
                    net: c.net.clone(),
                },
                &mut u,
            )
            .unwrap();
            added.push(e.board().tracks.len() as u32 - 1);
        }
        let refs: Vec<_> = added
            .iter()
            .map(|&i| metaclaw_kicad_pcb::ItemRef {
                kind: ItemKind::Track,
                index: i,
            })
            .collect();
        let new_keys: BTreeSet<String> = refs
            .iter()
            .map(|&r| e.board().key_of(r).to_string())
            .collect();
        let checked: BTreeSet<String> = e
            .clearance_markers(Some(&refs))
            .into_iter()
            .flat_map(|m| m.items.into_iter())
            .filter(|k| !new_keys.contains(k))
            .collect();
        // Once added, the tracks make zones they cross need a refill, and the check leaves those fills out;
        // the candidate's verdict was against the fills as they are.
        let stale: BTreeSet<String> = e.stale_zone_keys().into_iter().collect();
        let verdict: BTreeSet<String> = c
            .violations
            .iter()
            .flat_map(|m| m.items.clone())
            .filter(|k| !stale.contains(k))
            .collect();
        assert_eq!(
            verdict, checked,
            "{name}: route verdict vs clearance check on {:?}",
            c.points
        );
        for _ in &added {
            e.undo(&mut s).unwrap();
        }
    }
    for _ in 0..deleted {
        e.undo(&mut s).unwrap();
    }
    println!(
        "{name}: {tried} candidates along the ratsnest ({:.2} ms each), {snapped} snapped on a target, {clear} clear",
        total_ms / tried.max(1) as f64
    );
    assert_eq!(e.connectivity().unconnected(), before, "{name}");
    assert!(
        s.serialize("b").unwrap() == original,
        "{name}: every byte restored"
    );
    true
}
