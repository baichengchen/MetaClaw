//! Hostile model input (review 2026-11-15): the writers return an error naming the object or a warning; they never
//! panic and never write a form Altium 24 refuses or silently loses (measured: zero-length tracks are dropped on load).

use metaclaw_kicad_altium::pcb::{Board, Layer, Net, Region, RegionKind, Shape, Track};
use metaclaw_kicad_altium::units::Point;
use metaclaw_kicad_altium::{
    BoardOptions, KicadBoard, Project, ProjectSettings, convert_board,
    drop_unconnected_single_pad_nets, kicad_board_from_json, records, unconnected_single_pad_nets,
    write_pcb_ascii, write_project,
};
use serde_json::{Value, json};

fn base() -> Value {
    json!({
        "schema": "metaclaw.kicad_board/1",
        "name": "adv",
        "stack": {
            "copper": [{"name": "F.Cu", "thickness_mm": 0.035}, {"name": "B.Cu", "thickness_mm": 0.035}],
            "dielectrics": [{"kind": "core", "thickness_mm": 1.5, "material": "FR4", "epsilon_r": 4.5}]
        },
        "outline": [{"outer": [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]]}],
        "nets": ["GND"],
        "footprints": [],
    })
}

fn board(v: &Value) -> KicadBoard {
    kicad_board_from_json(&v.to_string()).expect("json")
}

fn records_of(bytes: &[u8], kind: &str) -> Vec<records::Record> {
    records::parse(bytes)
        .into_iter()
        .filter(|r| r.get("RECORD") == Some(kind))
        .collect()
}

fn write(k: &KicadBoard) -> (Vec<u8>, Vec<String>) {
    let conv = convert_board(k, &BoardOptions::default()).expect("convert");
    let out = write_pcb_ascii(&conv.board).expect("write");
    let mut w: Vec<String> = conv
        .warnings
        .iter()
        .map(|w| format!("{}: {}", w.object, w.message))
        .collect();
    w.extend(
        out.warnings
            .iter()
            .map(|w| format!("{}: {}", w.object, w.message)),
    );
    (out.bytes, w)
}

#[test]
fn empty_board_is_an_error_not_a_panic() {
    let e = convert_board(&KicadBoard::default(), &BoardOptions::default()).unwrap_err();
    assert!(e.object.contains("outline"), "{e}");
    let e = write_pcb_ascii(&Board::default()).unwrap_err();
    assert!(e.object.contains("stack"), "{e}");
    // an outline with only two distinct points
    let mut v = base();
    v["outline"] = json!([{"outer": [[0.0, 0.0], [5.0, 0.0], [5.0, 0.0], [0.0, 0.0]]}]);
    let e = convert_board(&board(&v), &BoardOptions::default()).unwrap_err();
    assert!(e.reason.contains("distinct points"), "{e}");
    // a project with nothing in it writes just the .PrjPcb
    let p = Project {
        variants: Default::default(),
        name: "empty".into(),
        settings: ProjectSettings::default(),
        sheets: vec![],
        board: None,
        board_unique_id: String::new(),
        extra: vec![],
    };
    let out = write_project(&p).expect("empty project");
    assert_eq!(out.files.len(), 1);
}

#[test]
fn net_names_with_bar_and_non_latin_stay_distinct() {
    let mut v = base();
    v["nets"] = json!(["GND", "A|B", "A/B", "信号", "电源", "Ω1"]);
    v["tracks"] = json!([
        {"layer": "F.Cu", "net": "信号", "start": [1.0, 1.0], "end": [2.0, 1.0], "width": 0.2},
        {"layer": "F.Cu", "net": "电源", "start": [1.0, 2.0], "end": [2.0, 2.0], "width": 0.2},
        {"layer": "F.Cu", "net": "A|B", "start": [1.0, 3.0], "end": [2.0, 3.0], "width": 0.2}
    ]);
    v["net_classes"] = json!([{"name": "RF'信号", "clearance_mm": 0.2, "track_width_mm": 0.2,
        "via_diameter_mm": 0.4, "via_drill_mm": 0.2, "members": ["信号", "A|B"]}]);
    let (bytes, warnings) = write(&board(&v));
    let names: Vec<String> = records_of(&bytes, "Net")
        .iter()
        .map(|r| r.get("NAME").unwrap_or_default().to_string())
        .collect();
    let set: std::collections::HashSet<&String> = names.iter().collect();
    assert_eq!(set.len(), 6, "{names:?}");
    assert!(names.iter().all(|n| !n.contains('|') && !n.contains('?')));
    assert!(
        names.contains(&"A/B".to_string()),
        "an unchanged name keeps its spelling"
    );
    assert!(names.contains(&"Ω1".replace('Ω', "_U03A9_")));
    assert!(
        warnings.iter().any(|w| w.contains("renamed")),
        "{warnings:?}"
    );
    // tracks refer to distinct nets
    let nets: std::collections::HashSet<String> = records_of(&bytes, "Track")
        .iter()
        .filter_map(|r| r.get("NET").map(str::to_string))
        .collect();
    assert_eq!(nets.len(), 3);
    // the class and its rule scope use the same (quote-free) name, members are written names
    let class = &records_of(&bytes, "Class")[0];
    let cname = class.get("NAME").unwrap().to_string();
    assert!(!cname.contains('\'') && !cname.contains('?'), "{cname}");
    let rules = records_of(&bytes, "DXPRule");
    assert!(
        rules
            .iter()
            .any(|r| r.get("SCOPE1EXPRESSION") == Some(&*format!("InNetClass('{cname}')")))
    );
    assert!(names.contains(&class.get("M0").unwrap().to_string()));

    // the writer itself refuses what it cannot hold, naming the object
    let mut b = convert_board(&board(&base()), &BoardOptions::default())
        .unwrap()
        .board;
    b.nets.push(Net { name: "X|Y".into() });
    let e = write_pcb_ascii(&b).unwrap_err();
    assert!(
        e.object.starts_with("Net #") && e.reason.contains('|'),
        "{e}"
    );
    b.nets.pop();
    b.nets.push(Net {
        name: "信号".into(),
    });
    b.nets.push(Net {
        name: "电源".into(),
    });
    let e = write_pcb_ascii(&b).unwrap_err();
    assert!(e.reason.contains("both be written"), "{e}");
}

#[test]
fn zero_length_track_stays_a_one_unit_track() {
    let mut v = base();
    v["tracks"] = json!([
        {"layer": "F.Cu", "net": "GND", "start": [3.0, 3.0], "end": [3.0, 3.0], "width": 0.3},
        {"layer": "B.Cu", "net": "GND", "start": [7.0, 3.0], "end": [8.0, 3.0], "width": 0.2}
    ]);
    v["graphics"] = json!([
        {"layer": "F.SilkS", "kind": "segment", "start": [4.0, 4.0], "end": [4.0, 4.0], "width": 0.15},
        {"layer": "F.SilkS", "kind": "poly", "polys": [{"outer": [[5.0, 5.0], [6.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 5.0]]}], "width": 0.1}
    ]);
    let (bytes, warnings) = write(&board(&v));
    let mil = |s: &str| s.trim_end_matches("mil").parse::<f64>().unwrap();
    let tracks = records_of(&bytes, "Track");
    for t in &tracks {
        assert!(
            t.get("X1") != t.get("X2") || t.get("Y1") != t.get("Y2"),
            "zero-length track written: {t:?}"
        );
    }
    // the KiCad track is one copper track on its layer with its net and width, one Altium unit long
    let cu: Vec<_> = tracks
        .iter()
        .filter(|t| t.get("LAYER") == Some("TOP"))
        .collect();
    assert_eq!(cu.len(), 1, "one copper track on F.Cu");
    let t = cu[0];
    assert_eq!(t.get("NET"), Some("0"));
    assert!((mil(t.get("WIDTH").unwrap()) - 11.811).abs() < 0.001);
    let (x1, x2) = (mil(t.get("X1").unwrap()), mil(t.get("X2").unwrap()));
    assert!((x2 - x1 - 0.0001).abs() < 1e-7, "{x1} {x2}");
    assert_eq!(t.get("Y1"), t.get("Y2"));
    // the nonzero track is unchanged (1 mm = 39.3701 mil)
    let b = tracks
        .iter()
        .find(|t| t.get("LAYER") == Some("BOTTOM"))
        .unwrap();
    let len = mil(b.get("X2").unwrap()) - mil(b.get("X1").unwrap());
    assert!((len.abs() - 39.3701).abs() < 0.001, "{len}");
    // no copper arc is made of it; the zero-length silk segment stays a dot
    let arcs = records_of(&bytes, "Arc");
    assert!(arcs.iter().all(|a| a.get("LAYER") != Some("TOP")));
    assert_eq!(arcs.len(), 1, "one silk dot");
    // copper tracks 2, the triangle keeps 3 edges, the repeated point is skipped
    assert_eq!(tracks.len(), 5);
    assert!(warnings.iter().any(|w| w.contains("zero-length tracks")));

    // a zero-length track handed straight to the writer is written with a warning
    let mut b = convert_board(&board(&base()), &BoardOptions::default())
        .unwrap()
        .board;
    b.free.tracks.push(Track {
        layer: Layer::Top,
        net: None,
        start: Point::new(10_000_000, 10_000_000),
        end: Point::new(10_000_000, 10_000_000),
        width: 10_000,
        keepout: None,
    });
    let out = write_pcb_ascii(&b).unwrap();
    assert!(
        out.warnings
            .iter()
            .any(|w| w.message.contains("drops it on load"))
    );
}

#[test]
fn polygons_with_fewer_than_three_points_are_dropped_with_a_warning() {
    let mut v = base();
    v["zones"] = json!([
        {"name": "GND_POUR", "net": "GND", "layers": ["F.Cu"], "priority": 0,
         "outline": [{"outer": [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0]]}],
         "fills": {"F.Cu": [
            {"outer": [[1.0, 1.0], [2.0, 1.0]]},
            {"outer": [[1.0, 1.0], [8.0, 1.0], [8.0, 8.0]], "holes": [[[2.0, 2.0], [3.0, 2.0]]]}
         ]}},
        {"name": "KO", "layers": ["B.Cu"], "outline": [{"outer": [[1.0, 1.0], [2.0, 2.0]]}],
         "keepout": {"tracks": true, "vias": true, "pads": false, "pour": true, "footprints": false}}
    ]);
    v["graphics"] = json!([
        {"layer": "F.SilkS", "kind": "poly", "filled": true, "polys": [{"outer": [[1.0, 1.0], [2.0, 2.0]]}], "width": 0.0}
    ]);
    v["footprints"] = json!([{
        "reference": "U1", "lib_id": "lib:fp", "at": [10.0, 5.0], "rotation": 0.0, "side": "top",
        "pads": [{"number": "1", "net": "GND", "at": [10.0, 5.0], "orientation": 0.0, "shape": "custom",
                  "size": [0.5, 0.5], "attribute": "smd", "layers": ["F.Cu"], "anchor_shape": "rect",
                  "polygon": [{"outer": [[9.0, 5.0], [11.0, 5.0]]}]}]
    }]);
    let (bytes, warnings) = write(&board(&v));
    let regions = records_of(&bytes, "Region");
    // one poured island (the 2-point island and the 2-point hole dropped), no keep-out, no silk region, no custom
    // region: only the poured island remains
    assert_eq!(regions.len(), 1, "{regions:?}");
    assert_eq!(regions[0].get("HOLECOUNT"), Some("0"));
    assert_eq!(records_of(&bytes, "Pad").len(), 1, "the anchor pad stays");
    for what in [
        "zone fill islands",
        "rule-area outlines",
        "filled polygons",
        "custom pad copper polygons",
    ] {
        assert!(
            warnings
                .iter()
                .any(|w| w.contains(what) && w.contains("fewer than 3")),
            "{what}: {warnings:?}"
        );
    }
    // handed straight to the writer, a two-point region is an error naming it
    let mut b = convert_board(&board(&base()), &BoardOptions::default())
        .unwrap()
        .board;
    b.free.regions.push(Region {
        layer: Layer::Top,
        net: None,
        kind: RegionKind::Copper,
        shape: Shape::from_points(&[Point::new(0, 0), Point::new(1, 1)], vec![]),
        keepout: None,
        name: String::new(),
    });
    let e = write_pcb_ascii(&b).unwrap_err();
    assert_eq!(e.object, "Region #0");
}

#[test]
fn zone_outline_holes_and_several_outlines() {
    let mut v = base();
    v["zones"] = json!([{
        "name": "GND_POUR", "net": "GND", "layers": ["F.Cu"], "priority": 1,
        "outline": [
            {"outer": [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0]], "holes": [[[4.0, 4.0], [6.0, 4.0], [6.0, 6.0], [4.0, 6.0]]]},
            {"outer": [[11.0, 1.0], [19.0, 1.0], [19.0, 9.0], [11.0, 9.0]]}
        ],
        "fills": {"F.Cu": [
            {"outer": [[12.0, 2.0], [18.0, 2.0], [18.0, 8.0], [12.0, 8.0]]},
            {"outer": [[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0]], "holes": [[[4.0, 4.0], [6.0, 4.0], [6.0, 6.0], [4.0, 6.0]]]}
        ]}
    }]);
    let (bytes, _) = write(&board(&v));
    let polys = records_of(&bytes, "Polygon");
    assert_eq!(polys.len(), 2);
    let regions = records_of(&bytes, "Region");
    let cut: Vec<_> = regions
        .iter()
        .filter(|r| r.get("KIND") == Some("1"))
        .collect();
    assert_eq!(cut.len(), 1, "the outline hole is a polygon cut-out");
    assert_eq!(cut[0].get("LAYER"), Some("TOP"));
    // each island belongs to the polygon whose outline holds it
    let poured: Vec<_> = regions
        .iter()
        .filter(|r| r.get("POLYGON").is_some())
        .collect();
    assert_eq!(poured.len(), 2);
    for r in poured {
        let p = r.get("POLYGON").unwrap();
        let holes = r.get("HOLECOUNT").unwrap();
        // polygon 0 = first outline (with the hole) holds the island with the hole
        assert_eq!(p == "0", holes == "1", "{r:?}");
    }
}

#[test]
fn hostile_names_and_texts_are_cleaned_not_fatal() {
    let mut v = base();
    v["layer_user_names"] = json!({"User.1": "Stiff|ener\n"});
    v["footprints"] = json!([{
        "reference": "R|1", "value": "10k\nline2", "lib_id": "lib|x:fp|y", "at": [5.0, 5.0], "rotation": 0.0,
        "side": "top",
        "pads": [{"number": "1|a", "net": "GND", "at": [5.0, 5.0], "orientation": 0.0, "shape": "rect",
                  "size": [1.0, 1.0], "attribute": "smd", "layers": ["F.Cu"]}],
        "texts": [{"layer": "F.SilkS", "text": "R|1\tx\u{7}", "at": [5.0, 6.0], "rotation": 0.0, "height": 1.0,
                   "thickness": 0.15, "role": "reference"},
                  {"layer": "User.1", "text": "日本 | note", "at": [5.0, 7.0], "rotation": 0.0, "height": 1.0,
                   "thickness": 0.15, "role": "user"}]
    }]);
    let (bytes, warnings) = write(&board(&v));
    assert!(!records_of(&bytes, "Component").is_empty());
    let text = String::from_utf8_lossy(&bytes);
    assert!(
        text.contains("TEXT=R/1 x "),
        "{}",
        &text[..200.min(text.len())]
    );
    assert!(
        records_of(&bytes, "Text")
            .iter()
            .any(|t| t.get("WIDESTRING").is_some())
    );
    assert!(warnings.iter().any(|w| w.contains("names with '|'")));
}

#[test]
fn hundred_thousand_tracks_time_and_size() {
    let mut v = base();
    let tracks: Vec<Value> = (0..100_000)
        .map(|i| {
            let y = 0.5 + (i % 9000) as f64 * 0.001;
            let x = 0.5 + (i / 9000) as f64 * 1.5;
            json!({"layer": if i % 2 == 0 {"F.Cu"} else {"B.Cu"}, "net": "GND",
                   "start": [x, y], "end": [x + 1.0, y], "width": 0.1})
        })
        .collect();
    v["tracks"] = Value::Array(tracks);
    let k = board(&v);
    let t0 = std::time::Instant::now();
    let conv = convert_board(&k, &BoardOptions::default()).unwrap();
    let out = write_pcb_ascii(&conv.board).unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let n = out.bytes.iter().filter(|b| **b == b'\n').count();
    println!(
        "100000 tracks: convert + write {dt:.3} s, {} bytes, {n} lines",
        out.bytes.len()
    );
    assert_eq!(records_of(&out.bytes, "Track").len(), 100_000);
    assert!(dt < 60.0, "{dt}");
}

/// KiCad rule areas that forbid footprints (the RX32 board's 96 antenna windows, 2026-11-15): Altium has no keep-out
/// bit for components, so each becomes a Room Definition rule that keeps every component outside, on the side(s)
/// the area covers; an area that forbids footprints only is a room and no keep-out region.
#[test]
fn footprint_rule_areas_become_rooms() {
    let mut v = base();
    v["zones"] = json!([
        {"name": "PARTS", "layers": ["F.Cu"], "outline": [{"outer": [[1.0, 1.0], [8.0, 1.0], [8.0, 8.0], [1.0, 8.0]]}],
         "keepout": {"tracks": false, "vias": false, "pads": false, "pour": false, "footprints": true}},
        {"name": "WIN", "layers": ["F.Cu", "B.Cu"], "outline": [{"outer": [[2.0, 2.0], [7.0, 2.0], [7.0, 7.0], [2.0, 7.0]]}],
         "keepout": {"tracks": true, "vias": true, "pads": false, "pour": true, "footprints": true}},
        {"name": "INNER", "layers": ["In1.Cu"], "outline": [{"outer": [[2.0, 2.0], [7.0, 2.0], [7.0, 7.0]]}],
         "keepout": {"tracks": false, "vias": false, "pads": false, "pour": false, "footprints": true}}
    ]);
    let (bytes, warnings) = write(&board(&v));
    let rules = records_of(&bytes, "DXPRule");
    let rooms: Vec<&records::Record> = rules
        .iter()
        .filter(|r| r.get("RULEKIND") == Some("RoomDefinition"))
        .collect();
    let names: Vec<&str> = rooms.iter().filter_map(|r| r.get("NAME")).collect();
    assert_eq!(
        names,
        vec!["Room_PARTS", "Room_WIN_Top", "Room_WIN_Bottom"],
        "{warnings:?}"
    );
    for r in &rooms {
        assert_eq!(r.get("CONFINEMENTSTYLE"), Some("ConfineOut"));
        // a closed ring: 4 corners + the first again
        assert_eq!(r.get("VX4"), r.get("VX0"));
        assert!(r.get("VX5").is_none());
    }
    assert_eq!(rooms[1].get("LAYER"), Some("TOP"));
    assert_eq!(rooms[2].get("LAYER"), Some("BOTTOM"));
    // the room keeps out the components of its side only (Altium ignores the room's LAYER for that)
    assert_eq!(rooms[0].get("SCOPE1EXPRESSION"), Some("OnTopLayer"));
    assert_eq!(rooms[1].get("SCOPE1EXPRESSION"), Some("OnTopLayer"));
    assert_eq!(rooms[2].get("SCOPE1EXPRESSION"), Some("OnBottomLayer"));
    // the window keeps its copper keep-outs (2 layers); the parts-only area has none
    let keepouts = records_of(&bytes, "Region")
        .into_iter()
        .filter(|r| r.get("KEEPOUT") == Some("TRUE"))
        .count();
    assert_eq!(keepouts, 2);
    assert!(warnings.iter().any(|w| w.contains("written as rooms")));
    assert!(warnings.iter().any(|w| w.contains("inner layers only")));
}

/// KiCad's "unconnected-(...)" one-pad nets have no Altium schematic net (NetlistSinglePinNets=0): kept on the board,
/// Altium's Import Changes proposed removing all 1227 of them on the RX32 board-v2 (2026-11-15). Only such nets go:
/// a named one-pad net, an "unconnected-" net on two pads or one a track uses, and class members stay consistent.
#[test]
fn unconnected_one_pad_nets_become_pads_without_net() {
    let pad = |n: &str, net: &str, x: f64| {
        json!({"number": n, "net": net, "at": [x, 5.0], "orientation": 0.0, "shape": "rect",
               "size": [0.5, 0.5], "attribute": "smd", "layers": ["F.Cu"]})
    };
    let mut v = base();
    v["nets"] = json!([
        "GND",
        "unconnected-(U1-NC-Pad3)",
        "unconnected-(U1-X-Pad4)",
        "unconnected-(U1-T-Pad5)",
        "TP_ONE"
    ]);
    v["footprints"] = json!([{
        "reference": "U1", "value": "x", "lib_id": "l:f", "at": [5.0, 5.0], "rotation": 0.0, "side": "top",
        "pads": [pad("1", "GND", 2.0), pad("2", "GND", 3.0), pad("3", "unconnected-(U1-NC-Pad3)", 4.0),
                 pad("4", "unconnected-(U1-X-Pad4)", 5.0), pad("6", "unconnected-(U1-X-Pad4)", 6.0),
                 pad("5", "unconnected-(U1-T-Pad5)", 7.0), pad("7", "TP_ONE", 8.0)]
    }]);
    v["tracks"] = json!([{"start": [7.0, 5.0], "end": [7.0, 6.0], "width": 0.2, "layer": "F.Cu",
                          "net": "unconnected-(U1-T-Pad5)"}]);
    v["net_classes"] = json!([{"name": "Default", "clearance_mm": 0.2, "track_width_mm": 0.2, "via_diameter_mm": 0.6,
                               "via_drill_mm": 0.3, "members": ["GND", "unconnected-(U1-NC-Pad3)", "TP_ONE"]}]);
    let mut k = board(&v);
    let found: Vec<String> = unconnected_single_pad_nets(&k).into_iter().collect();
    assert_eq!(found, vec!["unconnected-(U1-NC-Pad3)".to_string()]);
    assert_eq!(drop_unconnected_single_pad_nets(&mut k), 1);
    assert_eq!(k.footprints[0].pads[2].net, "");
    assert_eq!(k.footprints[0].pads[3].net, "unconnected-(U1-X-Pad4)");
    assert_eq!(
        k.net_classes[0].members,
        vec!["GND".to_string(), "TP_ONE".to_string()]
    );
    assert!(!k.nets.iter().any(|n| n == "unconnected-(U1-NC-Pad3)"));
    let (bytes, _w) = write(&k);
    let names: Vec<String> = records_of(&bytes, "Net")
        .iter()
        .filter_map(|r| r.get("NAME").map(str::to_string))
        .collect();
    assert_eq!(names.len(), 4, "{names:?}");
    let pad3 = records_of(&bytes, "Pad")
        .into_iter()
        .find(|r| r.get("NAME") == Some("3"))
        .expect("pad 3");
    assert!(pad3.get("NET").is_none());
    // a second pass finds nothing more
    assert_eq!(drop_unconnected_single_pad_nets(&mut k), 0);
}
