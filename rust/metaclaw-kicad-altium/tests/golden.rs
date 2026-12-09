//! Golden-text tests: records this crate writes against text Altium Designer 24.7.2 wrote itself.
//!
//! Fixtures (tests/fixtures/) are Altium's own re-saves of the hand-made "rich" project
//! (scripts/altium_verify/fixtures/gen_rich.py, opened and saved as ASCII by Altium on this host, 2026-11-14):
//! `rich_resave_primitives.PcbDoc` (the primitive, net, class and rule records of `rich_resave.PcbDoc`) and
//! `rich_child_resave.SchDoc`. The model below describes the same design; every field this crate writes must have
//! the value Altium wrote (lengths within one internal unit), except the fields listed in `NORMALISED`, which
//! Altium rewrites on save.

use metaclaw_kicad_altium::pcb::*;
use metaclaw_kicad_altium::records::{Record, parse, parse_float, parse_mil};
use metaclaw_kicad_altium::sch::*;
use metaclaw_kicad_altium::units::{Coord, Point, mm_to_coord, sch_units};
use metaclaw_kicad_altium::{write_pcb_ascii, write_sch_ascii};

const RICH_PCB: &[u8] = include_bytes!("fixtures/rich_resave_primitives.PcbDoc");
const RICH_CHILD: &[u8] = include_bytes!("fixtures/rich_child_resave.SchDoc");

/// Fields Altium rewrites on save, with the reason.
const NORMALISED: &[(&str, &str)] = &[
    ("INDEXFORSAVE", "renumbered per kind on save"),
    ("ISSHAPEBASED", "Altium sets TRUE on save"),
    (
        "TOPLAYERCRPCT",
        "gen_rich wrote 25 without OVERRIDEWITHV6_6SHAPES, so Altium kept its default 50 (FORMAT_NOTES 5)",
    ),
    ("BOTTOMLAYERCRPCT", "as TOPLAYERCRPCT"),
    (
        "OVERRIDEWITHV6_6SHAPES",
        "gen_rich did not write it; Altium derives it",
    ),
    (
        "PADMODE",
        "gen_rich did not write it (0 is Altium's default)",
    ),
    ("HEIGHT", "component height: gen_rich wrote none"),
    ("COMPONENTKIND", "gen_rich wrote none (0 = standard)"),
    ("TENTINGTOP", "gen_rich wrote none"),
    ("TENTINGBOTTOM", "gen_rich wrote none"),
    (
        "SOLDERMASKEXPANSIONMODE",
        "via: Altium writes Rule when absent",
    ),
    ("PASTEMASKEXPANSIONMODE", "via: Altium writes None"),
    ("HOLECOUNT", "Altium omits HOLECOUNT=0"),
    ("ARCRESOLUTION", "gen_rich wrote none; Altium writes 0.5mil"),
    ("SUBPOLYINDEX", "gen_rich wrote none; Altium writes -1"),
    ("NAME", "ComponentBody: gen_rich wrote ' '"),
    (
        "LAYER",
        "Class: Altium writes LAYER=MULTILAYER for classes written as UNKNOWN",
    ),
    ("COMMENT", "rules: empty in both"),
    (
        "MIDLAYER1_MINWIDTH",
        "per-layer width fields: gen_rich wrote none",
    ),
];

fn normalised(k: &str) -> bool {
    NORMALISED.iter().any(|(n, _)| *n == k)
        || k.ends_with("_MINWIDTH")
        || k.ends_with("_MAXWIDTH")
        || k.ends_with("_PREFWIDTH")
        || k.ends_with("CRPCT")
}

fn same_value(a: &str, b: &str) -> bool {
    if a == b || a.eq_ignore_ascii_case(b) {
        return true;
    }
    if (a.ends_with("mil") || b.ends_with("mil"))
        && let (Some(x), Some(y)) = (parse_mil(a), parse_mil(b))
    {
        return (x - y).abs() <= 1;
    }
    if let (Some(x), Some(y)) = (parse_float(a), parse_float(b)) {
        return (x - y).abs() <= 1e-9 * x.abs().max(1.0);
    }
    false
}

/// For every record we wrote, the Altium record of the same kind that matches best; fails with the differing
/// fields when no Altium record carries all of ours.
fn check_against(ours: &[Record], altium: &[Record], skip_kinds: &[&str]) {
    let mut failures = Vec::new();
    for (i, r) in ours.iter().enumerate() {
        if skip_kinds.contains(&r.kind()) {
            continue;
        }
        let mut best: Option<(usize, Vec<String>)> = None;
        for a in altium.iter().filter(|a| a.kind() == r.kind()) {
            let mut diffs = Vec::new();
            for (k, v) in &r.fields {
                if k == "RECORD" || normalised(k) {
                    continue;
                }
                match a.get(k) {
                    Some(av) if same_value(v, av) => {}
                    Some(av) => diffs.push(format!("{k}: ours {v:?} altium {av:?}")),
                    None => diffs.push(format!("{k}: ours {v:?}, Altium has no such field")),
                }
            }
            if best
                .as_ref()
                .map(|b| diffs.len() < b.1.len())
                .unwrap_or(true)
            {
                best = Some((diffs.len(), diffs));
            }
        }
        match best {
            Some((0, _)) => {}
            Some((_, d)) => failures.push(format!("record #{i} {}: {}", r.kind(), d.join("; "))),
            None => failures.push(format!(
                "record #{i} {}: Altium wrote no record of this kind",
                r.kind()
            )),
        }
    }
    assert!(
        failures.is_empty(),
        "{} records differ from Altium's text:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

// ------------------------------------------------------------------------------------------------- the rich board

const OX: f64 = 1000.0; // mil

fn at(x_mm: f64, y_mm: f64) -> Point {
    Point::new(
        (OX * 10_000.0) as Coord + mm_to_coord(x_mm),
        (OX * 10_000.0) as Coord + mm_to_coord(y_mm),
    )
}

fn rot(dx: f64, dy: f64, deg: f64) -> (f64, f64) {
    let (s, c) = deg.to_radians().sin_cos();
    (dx * c - dy * s, dx * s + dy * c)
}

type CompDef = (
    &'static str,
    f64,
    f64,
    f64,
    Layer,
    &'static str,
    Vec<PadDef>,
);
type PadDef = (
    &'static str,
    f64,
    f64,
    PadShape,
    f64,
    f64,
    f64,
    &'static str,
);

fn rich_board() -> Board {
    let nets = ["VCC", "SIG", "CLK", "GND", "D0"];
    let rr = PadShape::RoundedRectangle { corner_pct: 25 };
    let comps: Vec<CompDef> = vec![
        (
            "U1",
            12.0,
            15.0,
            90.0,
            Layer::Top,
            "RICH_U5",
            vec![
                ("1", -1.5, 1.0, PadShape::Rectangle, 0.6, 0.4, 0.0, "VCC"),
                ("2", -1.5, 0.0, PadShape::Round, 0.5, 0.5, 0.0, "SIG"),
                ("3", -1.5, -1.0, PadShape::Octagonal, 0.6, 0.6, 0.0, "CLK"),
                ("4", 1.5, -1.0, rr, 0.6, 0.4, 0.0, "GND"),
                ("5", 1.5, 1.0, PadShape::Round, 1.2, 1.2, 0.6, "D0"),
            ],
        ),
        (
            "R1",
            22.0,
            20.0,
            0.0,
            Layer::Top,
            "RICH_R0402",
            vec![
                ("1", -0.5, 0.0, rr, 0.5, 0.6, 0.0, "SIG"),
                ("2", 0.5, 0.0, rr, 0.5, 0.6, 0.0, "VCC"),
            ],
        ),
        (
            "R2",
            22.0,
            10.0,
            45.0,
            Layer::Bottom,
            "RICH_R0402",
            vec![
                ("1", -0.5, 0.0, rr, 0.5, 0.6, 0.0, "CLK"),
                ("2", 0.5, 0.0, rr, 0.5, 0.6, 0.0, "GND"),
            ],
        ),
        (
            "R3",
            30.0,
            15.0,
            180.0,
            Layer::Top,
            "RICH_CUSTOM",
            vec![
                ("1", -1.0, 0.0, PadShape::Rectangle, 0.3, 0.3, 0.0, "D0"),
                ("2", 1.0, 0.0, PadShape::Rectangle, 0.6, 0.6, 0.0, ""),
            ],
        ),
    ];
    let pad_abs = |x: f64, y: f64, r: f64, layer: Layer, dx: f64, dy: f64| {
        let dx = if layer == Layer::Bottom { -dx } else { dx };
        let (a, b) = rot(dx, dy, r);
        (x + a, y + b)
    };
    let mut board = Board {
        origin: at(0.0, 0.0),
        outline: vec![Vertex::line(0, 0); 3],
        stack: LayerStack {
            copper: ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
                .iter()
                .map(|n| CopperLayer {
                    name: n.to_string(),
                    thickness: mm_to_coord(0.018),
                })
                .collect(),
            dielectrics: [0u8, 1, 0]
                .iter()
                .map(|k| Dielectric {
                    kind: *k,
                    thickness: mm_to_coord(0.05),
                    dk: 3.4,
                    material: "SF230 polyimide".into(),
                })
                .collect(),
            top_surface: None,
            bottom_surface: None,
        },
        nets: nets
            .iter()
            .map(|n| Net {
                name: n.to_string(),
            })
            .collect(),
        net_classes: vec![NetClass {
            name: "CLOCK".into(),
            members: vec!["CLK".into()],
        }],
        rules: vec![
            Rule::Width {
                name: "W_CLOCK".into(),
                scope: "InNetClass('CLOCK')".into(),
                min: mm_to_coord(0.075),
                preferred: mm_to_coord(0.1),
                max: mm_to_coord(0.2),
                priority: 1,
            },
            Rule::Clearance {
                name: "Clr_0p1".into(),
                scope1: "All".into(),
                scope2: "All".into(),
                gap: mm_to_coord(0.1),
                priority: 1,
            },
        ],
        ..Default::default()
    };
    for (des, x, y, r, layer, fp, pads) in comps {
        let mut c = Component {
            designator: des.into(),
            layer,
            position: at(x, y),
            rotation: r,
            pattern: fp.into(),
            comment: String::new(),
            name_on: true,
            comment_on: false,
            source: SourceLink {
                designator: des.into(),
                unique_id: format!("\\RICH{des}00"),
                hierarchical_path: if des == "R2" {
                    "rich_top\\Child".into()
                } else {
                    "rich_top".into()
                },
                lib_reference: format!("RICH_{}", &des[..1]),
                ..Default::default()
            },
            unique_id: None,
            height: 0,
            kind: 0,
            parameters: vec![],
            primitives: Primitives::default(),
        };
        for (name, dx, dy, shape, sx, sy, hole, net) in pads {
            let (ax, ay) = pad_abs(x, y, r, layer, dx, dy);
            c.primitives.pads.push(Pad {
                name: name.into(),
                layer: if hole > 0.0 { Layer::MultiLayer } else { layer },
                position: at(ax, ay),
                rotation: r,
                net: if net.is_empty() {
                    None
                } else {
                    Some(net.into())
                },
                size: PadSize {
                    shape,
                    x: mm_to_coord(sx),
                    y: mm_to_coord(sy),
                },
                stack: None,
                hole: if hole > 0.0 {
                    Some(Hole {
                        size: mm_to_coord(hole),
                        kind: HoleKind::Round,
                        plated: true,
                    })
                } else {
                    None
                },
                mask: Expansion::Rule,
                paste: Expansion::Rule,
                custom: None,
            });
        }
        c.primitives.texts.push(Text {
            layer: if layer == Layer::Top {
                Layer::TopOverlay
            } else {
                Layer::BottomOverlay
            },
            position: at(x - 1.0, y + 2.0),
            height: 400_000,
            width: 60_000,
            rotation: 0.0,
            mirror: layer == Layer::Bottom,
            text: des.into(),
            role: TextRole::Designator,
            font_name: None,
            bold: false,
            italic: false,
        });
        board.components.push(c);
    }
    // R3's custom pad region (anchor + region form)
    let (ax, ay) = pad_abs(30.0, 15.0, 180.0, Layer::Top, -1.0, 0.0);
    board.components[3].primitives.regions.push(Region {
        layer: Layer::Top,
        net: Some("D0".into()),
        kind: RegionKind::Copper,
        shape: Shape::from_points(
            &[
                at(ax - 0.4, ay - 0.3),
                at(ax + 0.2, ay - 0.3),
                at(ax + 0.2, ay + 0.3),
                at(ax - 0.4, ay + 0.6),
            ],
            vec![],
        ),
        keepout: None,
        name: "R3_1_custom".into(),
    });
    let u1 = &board.components[0].primitives.pads[0];
    let r1 = &board.components[1].primitives.pads[1];
    let (p_vcc, p_r1) = (u1.position, r1.position);
    let tr = |layer: Layer, net: &str, a: Point, b: Point| Track {
        layer,
        net: Some(net.into()),
        start: a,
        end: b,
        width: mm_to_coord(0.15),
        keepout: None,
    };
    let mid = Point::new(p_vcc.x, at(0.0, 20.0).y);
    board.free.tracks.extend([
        tr(Layer::Top, "VCC", p_vcc, mid),
        tr(Layer::Top, "VCC", mid, p_r1),
        tr(Layer::Mid(1), "SIG", at(5.0, 5.0), at(15.0, 5.0)),
        tr(Layer::Mid(2), "CLK", at(5.0, 8.0), at(18.0, 8.0)),
        tr(Layer::Bottom, "GND", at(5.0, 25.0), at(15.0, 25.0)),
        tr(Layer::Top, "SIG", at(31.0, 23.0), at(35.0, 23.0)),
    ]);
    board.free.tracks.push(Track {
        layer: Layer::Mechanical(3),
        net: None,
        start: at(1.0, 1.0),
        end: at(39.0, 1.0),
        width: mm_to_coord(0.1),
        keepout: None,
    });
    board.free.tracks.push(Track {
        layer: Layer::Bottom,
        net: None,
        start: at(20.0, 2.0),
        end: at(30.0, 2.0),
        width: mm_to_coord(0.2),
        keepout: Some(31),
    });
    board.free.arcs.push(Arc {
        layer: Layer::Top,
        net: Some("SIG".into()),
        center: at(8.0, 22.0),
        radius: mm_to_coord(2.0),
        start_angle: 0.0,
        end_angle: 90.0,
        width: mm_to_coord(0.15),
        keepout: None,
    });
    for (net, x, y, a, b) in [
        ("SIG", 5.0, 5.0, Layer::Top, Layer::Mid(1)),
        ("CLK", 5.0, 8.0, Layer::Top, Layer::Bottom),
        ("SIG", 15.0, 5.0, Layer::Mid(1), Layer::Mid(2)),
        ("SIG", 32.0, 24.0, Layer::Top, Layer::Bottom),
    ] {
        board.free.vias.push(Via {
            net: Some(net.into()),
            position: at(x, y),
            diameter: mm_to_coord(0.45),
            hole: mm_to_coord(0.2),
            start_layer: a,
            end_layer: b,
            tented_top: false,
            tented_bottom: false,
        });
    }
    board.free.fills.push(Fill {
        layer: Layer::Bottom,
        net: Some("GND".into()),
        corner1: at(2.0, 27.0),
        corner2: at(6.0, 29.0),
        rotation: 0.0,
        keepout: None,
    });
    let rect = |x1: f64, y1: f64, x2: f64, y2: f64| {
        Shape::from_points(&[at(x1, y1), at(x2, y1), at(x2, y2), at(x1, y2)], vec![])
    };
    board.free.regions.push(Region {
        layer: Layer::Bottom,
        net: Some("GND".into()),
        kind: RegionKind::Copper,
        shape: rect(8.0, 26.0, 12.0, 28.0),
        keepout: None,
        name: "GND_patch".into(),
    });
    board.free.regions.push(Region {
        layer: Layer::Top,
        net: None,
        kind: RegionKind::Copper,
        shape: rect(30.0, 22.0, 36.0, 27.0),
        keepout: Some(5),
        name: "KO_TOP_5".into(),
    });
    board.free.regions.push(Region {
        layer: Layer::KeepOut,
        net: None,
        kind: RegionKind::Copper,
        shape: rect(2.0, 12.0, 6.0, 16.0),
        keepout: Some(31),
        name: "KO_ALL".into(),
    });
    board.polygons.push(Polygon {
        name: "GND_In2".into(),
        layer: Layer::Mid(2),
        net: Some("GND".into()),
        outline: rect(1.0, 1.0, 39.0, 12.0).outer,
        pour_over: true,
        remove_dead: true,
        grid: 20_000,
        track_width: 40_000,
        min_prim_length: 30_000,
        pour_index: 0,
        poured: vec![],
    });
    board.free.texts.push(Text {
        layer: Layer::TopOverlay,
        position: at(2.0, 2.0),
        height: 500_000,
        width: 60_000,
        rotation: 0.0,
        mirror: false,
        text: "RICH TEST".into(),
        role: TextRole::Free,
        font_name: None,
        bold: false,
        italic: false,
    });
    board.components[0].primitives.bodies.push(ComponentBody {
        layer: Layer::Mechanical(13),
        outline: vec![
            at(10.0, 13.0),
            at(14.0, 13.0),
            at(14.0, 17.0),
            at(10.0, 17.0),
        ],
        standoff: 0,
        overall_height: mm_to_coord(1.0),
        name: String::new(),
        color: 12_632_256,
    });
    board
}

#[test]
fn pcb_records_match_altiums_own_text() {
    let out = write_pcb_ascii(&rich_board()).expect("write");
    assert!(!out.bytes.contains(&b'\r'), "PCB ASCII must be LF only");
    let ours = parse(&out.bytes);
    let altium = parse(RICH_PCB);
    // Board: Altium's record carries ~2800 fields; DXPRule fields are compared for the two rules in the fixture;
    // Polygon / Region field order and values are checked; the polygon fixture is unpoured.
    check_against(&ours, &altium, &["Board", "DXPRule"]);
    let rules: Vec<&Record> = ours.iter().filter(|r| r.kind() == "DXPRule").collect();
    let arules: Vec<&Record> = altium.iter().filter(|r| r.kind() == "DXPRule").collect();
    for r in rules {
        let a = arules
            .iter()
            .find(|a| a.get("NAME") == r.get("NAME"))
            .expect("rule in fixture");
        for key in [
            "RULEKIND",
            "NETSCOPE",
            "LAYERKIND",
            "SCOPE1EXPRESSION",
            "SCOPE2EXPRESSION",
            "ENABLED",
            "PRIORITY",
            "MAXLIMIT",
            "MINLIMIT",
            "PREFEREDWIDTH",
            "GAP",
            "GENERICCLEARANCE",
        ] {
            if let Some(v) = r.get(key) {
                assert!(
                    same_value(v, a.get(key).unwrap_or("<missing>")),
                    "rule {:?} {key}: ours {v} altium {:?}",
                    r.get("NAME"),
                    a.get(key)
                );
            }
        }
    }
    // Regions and ComponentBody are written without the leading bar, like Altium
    let text = String::from_utf8_lossy(&out.bytes);
    assert!(text.lines().any(|l| l.starts_with("RECORD=Region|")));
    assert!(text.lines().any(|l| l.starts_with("RECORD=ComponentBody|")));
    assert!(
        text.lines()
            .all(|l| l.starts_with("|RECORD=") || l.starts_with("RECORD="))
    );
}

// ------------------------------------------------------------------------------------------------- the rich child

fn rich_child() -> Sheet {
    let u = sch_units;
    let p = |x: i64, y: i64| Point::new(u(x), u(y));
    let pin = |n: &str, x: i64, o: u8| Pin {
        text: Default::default(),
        owner_part: 1,
        location: p(x, 400),
        length: u(10),
        orientation: o,
        name: n.into(),
        designator: n.into(),
        electrical: PinElectrical::Passive,
        name_visible: true,
        number_visible: true,
        hidden: false,
        hidden_net: None,
    };
    Sheet {
        parameters: Default::default(),
        title_block: Default::default(),
        sheet_style: 0,
        file_name: "rich_child.SchDoc".into(),
        unique_id: "RICHCHD1".into(),
        width: u(1150),
        height: u(760),
        fonts: vec![Font {
            name: "Times New Roman".into(),
            size: 10,
            bold: false,
            italic: false,
        }],
        components: vec![SchComponent {
            kind: Default::default(),
            lib_reference: "RICH_R".into(),
            description: "RICH_R test part".into(),
            part_count: 1,
            current_part: 1,
            location: p(290, 404),
            orientation: 0,
            mirrored: false,
            unique_id: "RICHR200".into(),
            designator: Parameter {
                name: "Designator".into(),
                text: "R2".into(),
                location: p(290, 419),
                hidden: false,
                orientation: 0,
                font_id: 1,
                justification: 0,
            },
            parameters: vec![
                Parameter {
                    name: "Comment".into(),
                    text: "33R".into(),
                    location: p(290, 389),
                    hidden: false,
                    orientation: 0,
                    font_id: 1,
                    justification: 0,
                },
                Parameter {
                    name: "Origin".into(),
                    text: "rich-test".into(),
                    location: p(290, 379),
                    hidden: true,
                    orientation: 0,
                    font_id: 1,
                    justification: 0,
                },
            ],
            footprint: Some(Footprint {
                model_name: "RICH_R0402".into(),
                description: "RICH_R0402 footprint".into(),
            }),
            pins: vec![pin("1", 290, 2), pin("2", 310, 0)],
            graphics: vec![PartGraphic {
                owner_part: 1,
                graphic: Graphic::Rectangle {
                    corner1: p(290, 396),
                    corner2: p(310, 404),
                    line_width: 1,
                    solid: true,
                },
            }],
        }],
        wires: vec![
            Wire {
                points: vec![p(250, 400), p(280, 400)],
            },
            Wire {
                points: vec![p(320, 400), p(340, 400)],
            },
        ],
        power_ports: vec![PowerPort {
            location: p(340, 400),
            text: "GND".into(),
            style: PowerStyle::PowerGround,
            orientation: 3,
            show_net_name: true,
        }],
        ports: vec![Port {
            location: p(200, 400),
            name: "CLK".into(),
            width: u(50),
            io: PortIo::Output,
            unique_id: Some("RICHPCLK".into()),
            vertical: false,
        }],
        buses: vec![],
        bus_entries: vec![],
        junctions: vec![],
        net_labels: vec![],
        sheet_symbols: vec![],
        no_ercs: vec![],
        graphics: vec![],
        text_frames: vec![],
    }
}

#[test]
fn sch_records_match_altiums_own_text() {
    let out = write_sch_ascii(&rich_child()).expect("write");
    let text = String::from_utf8(out.bytes.clone()).expect("ascii");
    assert!(
        text.ends_with("\r\n") && !text.replace("\r\n", "").contains('\n'),
        "CRLF only"
    );
    let ours = parse(&out.bytes);
    let altium = parse(RICH_CHILD);
    // WEIGHT counts the records after the header
    // (Altium's own WEIGHT is not its record count: 45 for these 47 records; a hand-written count loads, TESTED)
    assert_eq!(
        ours[0].get("WEIGHT").unwrap().parse::<usize>().unwrap(),
        ours.len() - 1
    );
    // OWNERINDEX is compared by what it points at (Altium's re-save adds records before ours)
    let strip = |rs: &[Record]| -> Vec<Record> {
        rs.iter()
            .map(|r| Record {
                fields: r
                    .fields
                    .iter()
                    .filter(|(k, _)| k != "OWNERINDEX")
                    .cloned()
                    .collect(),
            })
            .collect()
    };
    let owner_kind = |rs: &[Record], r: &Record| -> Option<String> {
        r.get("OWNERINDEX")
            .and_then(|v| v.parse::<usize>().ok())
            .map(|i| rs[i + 1].kind().to_string())
    };
    // every (kind, owner kind) pair we write occurs in Altium's text
    let pairs = |rs: &[Record]| -> std::collections::BTreeSet<(String, Option<String>)> {
        rs.iter()
            .filter(|r| r.get("OWNERINDEX").is_some())
            .map(|r| (r.kind().to_string(), owner_kind(rs, r)))
            .collect()
    };
    let (po, pa) = (pairs(&ours), pairs(&altium));
    assert!(
        po.is_subset(&pa),
        "ownership differs: ours {po:?} altium {pa:?}"
    );
    let skip_sheet_fields = |rs: Vec<Record>| -> Vec<Record> {
        rs.into_iter()
            .map(|mut r| {
                if r.kind() == "31" {
                    // sheet header: Altium normalises the grid / unit / style fields; fonts compared
                    r.fields.retain(|(k, _)| {
                        k == "RECORD"
                            || k.starts_with("FONTNAME")
                            || k.starts_with("SIZE")
                            || k == "FONTIDCOUNT"
                    });
                }
                if r.kind() == "18" {
                    r.fields.retain(|(k, _)| k != "STYLE"); // dropped by Altium on save (FORMAT_NOTES 2)
                }
                if r.kind() == "HEADER" {
                    r.fields.retain(|(k, _)| k != "WEIGHT");
                }
                r
            })
            .collect()
    };
    check_against(
        &skip_sheet_fields(strip(&ours)),
        &skip_sheet_fields(strip(&altium)),
        &[],
    );
}

#[test]
fn sch_fraction_fields() {
    let mut s = rich_child();
    s.junctions
        .push(Point::new(sch_units(100) + 12_345, sch_units(200) + 50_000));
    let out = write_sch_ascii(&s).unwrap();
    let recs = parse(&out.bytes);
    let j = recs.iter().find(|r| r.kind() == "29").unwrap();
    assert_eq!(j.get("LOCATION.X"), Some("100"));
    assert_eq!(j.get("LOCATION.X_FRAC"), Some("12345"));
    assert_eq!(j.get("LOCATION.Y"), Some("200"));
    assert_eq!(j.get("LOCATION.Y_FRAC"), Some("50000"));
    // whole units carry no _FRAC field
    let w = recs.iter().find(|r| r.kind() == "27").unwrap();
    assert!(w.keys().iter().all(|k| !k.ends_with("_FRAC")));
}
