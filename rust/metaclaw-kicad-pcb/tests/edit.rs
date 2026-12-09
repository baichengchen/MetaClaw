//! Every board command on a small KiCad-saved board: applied, undone and redone; after each step the
//! bytes are those before (undo) or after (redo) the command, and the incrementally kept model, pick
//! index, render geometry and connectivity equal those of a board built from the printed text.

mod common;

use metaclaw_kicad::{Session, parse};
use metaclaw_kicad_pcb::{
    BoardCommand, BoardEditor, FlipDirection, GraphicShape, ItemKind, KeepoutRules,
    SequentialUuids, TrackEnd,
};

fn key_of(e: &BoardEditor, kind: ItemKind, k: usize) -> String {
    let b = e.board();
    let mut n = 0;
    for i in 0..b.len_of(kind) {
        let r = metaclaw_kicad_pcb::ItemRef {
            kind,
            index: i as u32,
        };
        if b.is_live(r) {
            if n == k {
                return b.key_of(r).to_string();
            }
            n += 1;
        }
    }
    panic!("no {kind:?} #{k}");
}

/// Run a command, check, undo, check, redo, check.
fn exercise(s: &mut Session, e: &mut BoardEditor, cmd: &BoardCommand, u: &mut SequentialUuids) {
    let before = s.serialize("b").unwrap();
    e.execute(s, cmd, u)
        .unwrap_or_else(|err| panic!("{cmd:?}: {err}"));
    let after = s.serialize("b").unwrap();
    assert_ne!(before, after, "{cmd:?} changed nothing");
    let d = e.differences_from_rebuild(s.document("b").unwrap());
    assert!(d.is_empty(), "after {cmd:?}: {d:#?}");
    // The edited text parses and builds.
    let doc = parse(String::from_utf8(after.clone()).unwrap()).unwrap();
    metaclaw_kicad_pcb::Board::build(&doc).unwrap();
    e.undo(s).unwrap();
    assert_eq!(s.serialize("b").unwrap(), before, "undo of {cmd:?}");
    let d = e.differences_from_rebuild(s.document("b").unwrap());
    assert!(d.is_empty(), "after undo of {cmd:?}: {d:#?}");
    e.redo(s).unwrap();
    assert_eq!(s.serialize("b").unwrap(), after, "redo of {cmd:?}");
    let d = e.differences_from_rebuild(s.document("b").unwrap());
    assert!(d.is_empty(), "after redo of {cmd:?}: {d:#?}");
}

#[test]
fn every_command_on_the_fixture() {
    let text = common::read(&common::fixtures().join("kicad_saved_small.kicad_pcb"));
    let doc = parse(text).unwrap();
    let mut s = Session::new();
    s.open("b", doc).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
    let mut u = SequentialUuids::new(0x5eed);
    let fp0 = key_of(&e, ItemKind::Footprint, 0);
    let fp1 = key_of(&e, ItemKind::Footprint, 1);
    let tr0 = key_of(&e, ItemKind::Track, 0);
    let tr1 = key_of(&e, ItemKind::Track, 1);
    let via = key_of(&e, ItemKind::Via, 0);
    let zone = e
        .board()
        .zones
        .iter()
        .find(|z| z.owner.is_none())
        .map(|z| z.key.to_string())
        .unwrap();
    let pad = key_of(&e, ItemKind::Pad, 0);
    let net = e.board().tracks[0].clone();
    let net_name = e.board().net(net.net).name.clone();
    let gr = e
        .board()
        .graphics
        .iter()
        .find(|g| g.owner.is_none())
        .map(|g| g.key.to_string())
        .unwrap();
    let text_key = e
        .board()
        .texts
        .iter()
        .find(|t| t.owner.is_none())
        .map(|t| t.key.to_string())
        .unwrap();
    let cmds = vec![
        BoardCommand::MoveFootprints {
            footprints: vec![fp0.clone(), fp1.clone()],
            by: [1.27, -0.5],
        },
        BoardCommand::RotateFootprint {
            footprint: fp0.clone(),
            angle: 30.0,
        },
        BoardCommand::RotateFootprint {
            footprint: fp1.clone(),
            angle: -90.0,
        },
        BoardCommand::FlipFootprint {
            footprint: fp0.clone(),
            direction: FlipDirection::TopBottom,
        },
        BoardCommand::FlipFootprint {
            footprint: fp1.clone(),
            direction: FlipDirection::LeftRight,
        },
        BoardCommand::SetFootprintField {
            footprint: fp0.clone(),
            name: "Value".into(),
            value: "NEW \"value\"".into(),
        },
        BoardCommand::SetFootprintField {
            footprint: fp0.clone(),
            name: "MPN".into(),
            value: "X-1".into(),
        },
        BoardCommand::SetLocked {
            items: vec![fp0.clone(), tr0.clone()],
            locked: true,
        },
        BoardCommand::SetLocked {
            items: vec![fp0.clone(), tr0.clone()],
            locked: false,
        },
        BoardCommand::AddTrack {
            start: [100.0, 100.0],
            end: [105.0, 100.0],
            mid: None,
            width: 0.2,
            layer: "F.Cu".into(),
            net: net_name.clone(),
        },
        BoardCommand::AddTrack {
            start: [100.0, 102.0],
            end: [104.0, 102.0],
            mid: Some([102.0, 103.0]),
            width: 0.25,
            layer: "B.Cu".into(),
            net: net_name.clone(),
        },
        BoardCommand::MoveTrackEnd {
            track: tr0.clone(),
            end: TrackEnd::End,
            to: [120.0, 80.0],
            drag: true,
        },
        BoardCommand::MoveTracks {
            tracks: vec![tr0.clone()],
            by: [0.5, 0.5],
            drag: true,
        },
        BoardCommand::SetTrackWidth {
            tracks: vec![tr0.clone(), tr1.clone()],
            width: 0.33,
        },
        BoardCommand::SetTrackLayer {
            tracks: vec![tr0.clone()],
            layer: "B.Cu".into(),
        },
        BoardCommand::SetNet {
            items: vec![tr0.clone(), via.clone()],
            net: "NEWNET".into(),
        },
        BoardCommand::AddVia {
            at: [110.0, 110.0],
            size: 0.6,
            drill: 0.3,
            from: None,
            to: None,
            net: net_name.clone(),
        },
        BoardCommand::MoveVias {
            vias: vec![via.clone()],
            by: [-1.0, 0.25],
            drag: true,
        },
        BoardCommand::RenameNet {
            from: net_name.clone(),
            to: "RENAMED".into(),
        },
        BoardCommand::SetPadNet {
            pad: pad.clone(),
            net: "PADNET".into(),
        },
        BoardCommand::SetPadNet {
            pad: pad.clone(),
            net: String::new(),
        },
        BoardCommand::MoveZone {
            zone: zone.clone(),
            by: [2.0, 0.0],
        },
        BoardCommand::MoveZoneVertex {
            zone: zone.clone(),
            polygon: 0,
            index: 1,
            to: [140.0, 70.0],
        },
        BoardCommand::SetZoneOutline {
            zone: zone.clone(),
            polygons: vec![
                vec![[100.0, 60.0], [150.0, 60.0], [150.0, 90.0], [100.0, 90.0]],
                vec![[110.0, 70.0], [115.0, 70.0], [115.0, 75.0]],
            ],
        },
        BoardCommand::SetNet {
            items: vec![zone.clone()],
            net: "ZNET".into(),
        },
        BoardCommand::SetZonePriority {
            zone: zone.clone(),
            priority: 3,
        },
        BoardCommand::SetZoneLayers {
            zone: zone.clone(),
            layers: vec!["F.Cu".into(), "B.Cu".into()],
        },
        BoardCommand::AddKeepout {
            layers: vec!["F.Cu".into()],
            polygon: vec![[101.0, 61.0], [104.0, 61.0], [104.0, 64.0]],
            rules: KeepoutRules::default(),
            name: Some("keep".into()),
        },
        BoardCommand::AddGraphic {
            layer: "Edge.Cuts".into(),
            shape: GraphicShape::Rect {
                start: [90.0, 50.0],
                end: [170.0, 130.0],
            },
            width: 0.1,
            fill: false,
        },
        BoardCommand::AddGraphic {
            layer: "F.SilkS".into(),
            shape: GraphicShape::Arc {
                start: [95.0, 55.0],
                mid: [96.0, 54.0],
                end: [97.0, 55.0],
            },
            width: 0.15,
            fill: false,
        },
        BoardCommand::AddGraphic {
            layer: "B.SilkS".into(),
            shape: GraphicShape::Poly {
                points: vec![[95.0, 60.0], [97.0, 60.0], [96.0, 62.0]],
            },
            width: 0.1,
            fill: true,
        },
        BoardCommand::AddGraphic {
            layer: "Dwgs.User".into(),
            shape: GraphicShape::Circle {
                center: [95.0, 70.0],
                radius: 1.5,
            },
            width: 0.1,
            fill: false,
        },
        BoardCommand::SetGraphicShape {
            item: gr.clone(),
            shape: GraphicShape::Line {
                start: [91.0, 51.0],
                end: [92.0, 52.0],
            },
        },
        BoardCommand::MoveGraphics {
            items: vec![gr.clone(), text_key.clone()],
            by: [3.0, 4.0],
        },
        BoardCommand::AddText {
            layer: "B.SilkS".into(),
            text: "rev B".into(),
            at: [100.0, 120.0],
            angle: 90.0,
            size: Some(1.2),
            thickness: None,
        },
        BoardCommand::Delete {
            items: vec![tr1.clone(), via.clone()],
        },
        BoardCommand::Delete {
            items: vec![fp1.clone()],
        },
        BoardCommand::Delete {
            items: vec![pad.clone()],
        },
        BoardCommand::Delete {
            items: vec![zone.clone(), gr.clone()],
        },
    ];
    for c in &cmds {
        exercise(&mut s, &mut e, c, &mut u);
    }
    // Everything back: the original bytes.
    let original = common::read(&common::fixtures().join("kicad_saved_small.kicad_pcb"));
    for _ in 0..cmds.len() {
        e.undo(&mut s).unwrap();
    }
    assert_eq!(s.serialize("b").unwrap(), original.as_bytes());
    assert!(
        e.differences_from_rebuild(s.document("b").unwrap())
            .is_empty()
    );
    assert!(e.stale_zones().is_empty(), "fills trusted again after undo");
    println!(
        "{} commands applied, undone and redone on the fixture",
        cmds.len()
    );
}

#[test]
fn refused_commands_change_nothing() {
    let text = common::read(&common::fixtures().join("kicad_saved_small.kicad_pcb"));
    let mut s = Session::new();
    s.open("b", parse(text.clone()).unwrap()).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
    let mut u = SequentialUuids::new(1);
    for c in [
        BoardCommand::RotateFootprint {
            footprint: "nope".into(),
            angle: 1.0,
        },
        BoardCommand::AddTrack {
            start: [0.0, 0.0],
            end: [1.0, 0.0],
            mid: None,
            width: 0.1,
            layer: "F.SilkS".into(),
            net: String::new(),
        },
        BoardCommand::SetTrackWidth {
            tracks: vec![],
            width: -1.0,
        },
    ] {
        assert!(e.execute(&mut s, &c, &mut u).is_err());
    }
    assert_eq!(s.serialize("b").unwrap(), text.as_bytes());
    // The comparison sees a stale state: a command executed without refresh.
    let fp = key_of(&e, ItemKind::Footprint, 0);
    let c = e
        .command(
            s.document("b").unwrap(),
            &BoardCommand::MoveFootprints {
                footprints: vec![fp],
                by: [1.0, 0.0],
            },
            &mut u,
        )
        .unwrap();
    s.execute(Box::new(c)).unwrap();
    let d = e.differences_from_rebuild(s.document("b").unwrap());
    assert!(!d.is_empty(), "a missed refresh must show");
    e.refresh(s.document("b").unwrap()).unwrap();
    assert!(
        e.differences_from_rebuild(s.document("b").unwrap())
            .is_empty()
    );
    let json = r#"{"op":"move_footprints","footprints":[],"by":[1,2]}"#;
    let c: BoardCommand = serde_json::from_str(json).unwrap();
    assert!(matches!(c, BoardCommand::MoveFootprints { .. }));
}

/// A KiCad demo in the older form (a net table, items name nets by number): adding tracks and vias on
/// existing nets, renaming a net (which edits the table and rebuilds), moving and deleting.
#[test]
fn older_board_with_a_net_table() {
    let path = common::demos_dir().join("interf_u/interf_u.kicad_pcb");
    if !path.exists() {
        common::skip("older_board_with_a_net_table", "KiCad demos absent");
        return;
    }
    let text = common::read(&path);
    let mut s = Session::new();
    s.open("b", parse(text.clone()).unwrap()).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
    assert!(
        e.board()
            .nets
            .iter()
            .any(|n| n.code.is_some() && n.node.is_some())
    );
    let mut u = SequentialUuids::new(5);
    let net = e.board().net(e.board().tracks[0].net).name.clone();
    let tr = key_of(&e, ItemKind::Track, 3);
    let fp = key_of(&e, ItemKind::Footprint, 2);
    let cmds = vec![
        BoardCommand::AddTrack {
            start: [120.0, 80.0],
            end: [125.0, 80.0],
            mid: None,
            width: 0.3,
            layer: "B.Cu".into(),
            net: net.clone(),
        },
        BoardCommand::AddVia {
            at: [125.0, 80.0],
            size: 0.8,
            drill: 0.4,
            from: None,
            to: None,
            net: net.clone(),
        },
        BoardCommand::SetNet {
            items: vec![tr.clone()],
            net: net.clone(),
        },
        BoardCommand::RenameNet {
            from: net.clone(),
            to: "RENAMED_NET".into(),
        },
        BoardCommand::RotateFootprint {
            footprint: fp.clone(),
            angle: 90.0,
        },
        BoardCommand::Delete {
            items: vec![tr.clone()],
        },
    ];
    for c in &cmds {
        exercise(&mut s, &mut e, c, &mut u);
    }
    // A net the table lacks is refused with a reason.
    assert!(
        e.execute(
            &mut s,
            &BoardCommand::SetNet {
                items: vec![key_of(&e, ItemKind::Via, 0)],
                net: "NOT_IN_TABLE".into()
            },
            &mut u
        )
        .is_err()
    );
    for _ in 0..cmds.len() {
        e.undo(&mut s).unwrap();
    }
    assert_eq!(s.serialize("b").unwrap(), text.as_bytes());
}
