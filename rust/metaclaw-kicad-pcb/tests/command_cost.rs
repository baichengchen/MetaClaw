//! The cost of every command on each board under test (KiCad demo boards, then the reference project's
//! boards; run in release: `cargo test --release -p metaclaw-kicad-pcb --test command_cost -- --nocapture`):
//! plan + tree edit + refresh of the model, pick index, render pieces, copper and connectivity; then the
//! re-assembly of the render buffers of the changed layers; then the undo (with its refresh). Each command
//! is undone before the next, and the board ends with its original bytes, its unconnected count and a
//! state equal to a rebuild. The parts acted on are chosen by rule: the footprint with the most pads
//! ("large"), the two-pad footprint with the closest pads ("small"), the middle unlocked track, via and
//! pad of the file, the net with the most pads ("busiest"), the first filled zone; coordinates are taken
//! from the board outline. A command the board cannot take (no via, no zone) is left out with a printed
//! reason.

mod common;

use std::time::Instant;

use metaclaw_kicad::Session;
use metaclaw_kicad_pcb::{
    BoardCommand, BoardEditor, FlipDirection, GraphicShape, ItemKind, ItemRef, KeepoutRules, Pt,
    SequentialUuids, TrackEnd,
};

#[test]
fn every_command_on_each_board() {
    let mut neutral = 0;
    for tb in common::boards_under_test() {
        every_command(&tb.name, &tb.path);
        if tb.neutral {
            neutral += 1;
        }
    }
    common::assert_neutral_coverage("every_command_on_each_board", neutral);
}

fn every_command(name: &str, path: &std::path::Path) {
    let original = std::fs::read(path).unwrap();
    let size_mb = original.len() as f64 / 1e6;
    let l = common::load(path);
    let rules = common::rules_of(path);
    let mut s = Session::new();
    s.open("b", l.doc).unwrap();
    let t = Instant::now();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), rules).unwrap();
    let open_ms = t.elapsed().as_secs_f64() * 1e3;
    let unconnected0 = e.connectivity().unconnected();
    let t = Instant::now();
    let _ = e.render();
    println!(
        "\n{name} ({size_mb:.1} MB, {} footprints, {} pads, {} tracks, {} vias, {} zones): editor opened in \
         {open_ms:.0} ms (model, pick index, render pieces, copper, connectivity), first render assembly {:.0} ms",
        e.board().footprints.len(),
        e.board().pads.len(),
        e.board().tracks.len(),
        e.board().vias.len(),
        e.board().zones.len(),
        t.elapsed().as_secs_f64() * 1e3
    );
    let cmds = commands(&e);
    let mut u = SequentialUuids::new(77);
    println!(
        "{:<34} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9} {:>8} {:>6} {:>6}",
        "command",
        "total ms",
        "model",
        "pick",
        "render",
        "copper",
        "conn",
        "assemble",
        "undo ms",
        "items",
        "nets"
    );
    for (label, c) in &cmds {
        let Some(c) = c else {
            println!("{label:<34} left out: the board has no item for it");
            continue;
        };
        let t = Instant::now();
        let r = e
            .execute(&mut s, c, &mut u)
            .unwrap_or_else(|err| panic!("{name}: {label}: {err}"));
        let total = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let _ = e.render();
        let assemble = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        e.undo(&mut s).unwrap();
        let _ = e.render();
        let undo = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "{label:<34} {total:>9.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {assemble:>9.1} {undo:>8.1} {:>6} {:>6}",
            r.ms[0],
            r.ms[1],
            r.ms[2],
            r.ms[3],
            r.ms[4],
            r.items.len(),
            r.nets.len()
        );
    }
    assert!(
        s.serialize("b").unwrap() == original,
        "{name}: every byte restored"
    );
    assert_eq!(e.connectivity().unconnected(), unconnected0, "{name}");
    let t = Instant::now();
    let d = e.differences_from_rebuild(s.document("b").unwrap());
    println!(
        "{name}: comparison with a rebuild: {} differences ({:.0} ms)",
        d.len(),
        t.elapsed().as_secs_f64() * 1e3
    );
    assert!(d.is_empty(), "{name}: {d:?}");
}

/// The command list of one board; `None` where the board has no item for the command.
fn commands(e: &BoardEditor) -> Vec<(String, Option<BoardCommand>)> {
    let b = e.board();
    let key = |kind, i: u32| b.key_of(ItemRef { kind, index: i }).to_string();
    let large_i = common::largest_footprint(b);
    let large = large_i.map(|i| key(ItemKind::Footprint, i));
    let large_pads = large_i.map_or(0, |i| b.footprints[i as usize].pads.len());
    let small = common::small_two_pad_footprint(b).map(|i| key(ItemKind::Footprint, i));
    let tracks = common::live(b, ItemKind::Track, |i| {
        let t = &b.tracks[i as usize];
        !t.locked && t.net != 0 && t.mid.is_none()
    });
    let tr_i = common::middle(&tracks);
    let tr = tr_i.map(|i| key(ItemKind::Track, i));
    let tr_net = tr_i.map(|i| b.net(b.tracks[i as usize].net).name.clone());
    let vias = common::live(b, ItemKind::Via, |i| !b.vias[i as usize].locked);
    let via = common::middle(&vias).map(|i| key(ItemKind::Via, i));
    let pads = common::live(b, ItemKind::Pad, |i| b.pads[i as usize].net != 0);
    let pad = common::middle(&pads).map(|i| key(ItemKind::Pad, i));
    let signal = common::middle(&pads).map(|i| b.net(b.pads[i as usize].net).name.clone());
    let busiest = common::busiest_net(b).map(|n| b.net(n).name.clone());
    let zone = b
        .zones
        .iter()
        .find(|z| z.owner.is_none() && z.keepout.is_none() && !z.fills.is_empty());
    let zone_key = zone.map(|z| z.key.to_string());
    let corner = zone.map(|z| z.polygons[0][0]);
    let gr = b
        .graphics
        .iter()
        .find(|g| g.owner.is_none() && !g.locked)
        .map(|g| g.key.to_string());
    let bb = b.outline.bbox;
    let c0 = Pt::new((bb.min.x + bb.max.x) / 2.0, (bb.min.y + bb.max.y) / 2.0);
    let at = |dx: f64, dy: f64| [c0.x + dx, c0.y + dy];
    let top = b.layers.name(b.layers.copper[0]).to_string();
    let bottom = b.layers.name(*b.layers.copper.last().unwrap()).to_string();
    let any_net = tr_net.clone().or_else(|| signal.clone());
    let mut v: Vec<(String, Option<BoardCommand>)> = Vec::new();
    let mut add = |label: String, c: Option<BoardCommand>| v.push((label, c));
    let big = format!("({large_pads} pads)");
    add(
        format!("move footprint, large {big}"),
        large.clone().map(|f| BoardCommand::MoveFootprints {
            footprints: vec![f],
            by: [0.5, 0.0],
        }),
    );
    add(
        "move footprint, small".into(),
        small.clone().map(|f| BoardCommand::MoveFootprints {
            footprints: vec![f],
            by: [0.5, 0.0],
        }),
    );
    add(
        "rotate footprint 90, small".into(),
        small.clone().map(|f| BoardCommand::RotateFootprint {
            footprint: f,
            angle: 90.0,
        }),
    );
    add(
        "rotate footprint 33.3, large".into(),
        large.clone().map(|f| BoardCommand::RotateFootprint {
            footprint: f,
            angle: 33.3,
        }),
    );
    add(
        "flip footprint, small".into(),
        small.clone().map(|f| BoardCommand::FlipFootprint {
            footprint: f,
            direction: FlipDirection::TopBottom,
        }),
    );
    add(
        "flip footprint, large".into(),
        large.clone().map(|f| BoardCommand::FlipFootprint {
            footprint: f,
            direction: FlipDirection::LeftRight,
        }),
    );
    add(
        "set field".into(),
        small.clone().map(|f| BoardCommand::SetFootprintField {
            footprint: f,
            name: "Value".into(),
            value: "47uF".into(),
        }),
    );
    add(
        "lock".into(),
        small.clone().map(|f| BoardCommand::SetLocked {
            items: vec![f],
            locked: true,
        }),
    );
    add(
        "add track".into(),
        any_net.clone().map(|n| BoardCommand::AddTrack {
            start: at(0.0, 0.0),
            end: at(3.0, 0.0),
            mid: None,
            width: 0.12,
            layer: top.clone(),
            net: n,
        }),
    );
    add(
        "delete track".into(),
        tr.clone().map(|t| BoardCommand::Delete { items: vec![t] }),
    );
    add(
        "move track end (drag)".into(),
        tr.clone().map(|t| BoardCommand::MoveTrackEnd {
            track: t,
            end: TrackEnd::End,
            to: at(1.0, 1.0),
            drag: true,
        }),
    );
    add(
        "move track (drag)".into(),
        tr.clone().map(|t| BoardCommand::MoveTracks {
            tracks: vec![t],
            by: [0.1, 0.0],
            drag: true,
        }),
    );
    add(
        "track width".into(),
        tr.clone().map(|t| BoardCommand::SetTrackWidth {
            tracks: vec![t],
            width: 0.2,
        }),
    );
    add(
        "track layer".into(),
        tr.clone().map(|t| BoardCommand::SetTrackLayer {
            tracks: vec![t],
            layer: bottom.clone(),
        }),
    );
    add(
        "track net".into(),
        tr.clone()
            .zip(signal.clone())
            .map(|(t, n)| BoardCommand::SetNet {
                items: vec![t],
                net: n,
            }),
    );
    add(
        "add via".into(),
        any_net.clone().map(|n| BoardCommand::AddVia {
            at: at(1.0, 2.0),
            size: 0.4,
            drill: 0.2,
            from: None,
            to: None,
            net: n,
        }),
    );
    add(
        "move via (drag)".into(),
        via.clone().map(|x| BoardCommand::MoveVias {
            vias: vec![x],
            by: [0.2, 0.0],
            drag: true,
        }),
    );
    add(
        "rename signal net".into(),
        signal.clone().map(|n| BoardCommand::RenameNet {
            from: n,
            to: "RENAMED".into(),
        }),
    );
    add(
        "rename busiest net".into(),
        busiest.clone().map(|n| BoardCommand::RenameNet {
            to: format!("{n}_R"),
            from: n,
        }),
    );
    add(
        "pad net".into(),
        pad.clone()
            .zip(busiest.clone())
            .map(|(p, n)| BoardCommand::SetPadNet { pad: p, net: n }),
    );
    add(
        "zone corner".into(),
        zone_key
            .clone()
            .zip(corner)
            .map(|(z, c)| BoardCommand::MoveZoneVertex {
                zone: z,
                polygon: 0,
                index: 0,
                to: [c.x + 0.5, c.y],
            }),
    );
    add(
        "move zone".into(),
        zone_key.clone().map(|z| BoardCommand::MoveZone {
            zone: z,
            by: [0.2, 0.0],
        }),
    );
    add(
        "zone priority".into(),
        zone_key.clone().map(|z| BoardCommand::SetZonePriority {
            zone: z,
            priority: 5,
        }),
    );
    add(
        "zone net".into(),
        zone_key
            .clone()
            .zip(busiest.clone())
            .map(|(z, n)| BoardCommand::SetNet {
                items: vec![z],
                net: n,
            }),
    );
    add(
        "add keep-out".into(),
        Some(BoardCommand::AddKeepout {
            layers: vec![top.clone()],
            polygon: vec![at(0.0, 0.0), at(2.0, 0.0), at(2.0, 2.0)],
            rules: KeepoutRules::default(),
            name: None,
        }),
    );
    add(
        "add silk line".into(),
        Some(BoardCommand::AddGraphic {
            layer: "F.SilkS".into(),
            shape: GraphicShape::Line {
                start: at(0.0, 0.0),
                end: at(5.0, 5.0),
            },
            width: 0.12,
            fill: false,
        }),
    );
    add(
        "add outline cut-out".into(),
        Some(BoardCommand::AddGraphic {
            layer: "Edge.Cuts".into(),
            shape: GraphicShape::Circle {
                center: at(0.0, 0.0),
                radius: 1.0,
            },
            width: 0.1,
            fill: false,
        }),
    );
    add(
        "edit board graphic".into(),
        gr.clone().map(|g| BoardCommand::SetGraphicShape {
            item: g,
            shape: GraphicShape::Line {
                start: [bb.min.x, bb.min.y],
                end: [bb.max.x, bb.min.y + 1.0],
            },
        }),
    );
    add(
        "move graphic".into(),
        gr.clone().map(|g| BoardCommand::MoveGraphics {
            items: vec![g],
            by: [0.0, 0.1],
        }),
    );
    add(
        "add text".into(),
        Some(BoardCommand::AddText {
            layer: "F.SilkS".into(),
            text: "MetaClaw".into(),
            at: at(0.0, 5.0),
            angle: 0.0,
            size: None,
            thickness: None,
        }),
    );
    add(
        format!("delete footprint, large {big}"),
        large.map(|f| BoardCommand::Delete { items: vec![f] }),
    );
    v
}
