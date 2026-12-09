//! Index computation (OWNERINDEX, NET= / COMPONENT= / POLYGON= after reordering the model), refusals, the project
//! file, the KiCad board and schematic conversions.

use metaclaw_kicad_altium::kicad_board::*;
use metaclaw_kicad_altium::kicad_sch::*;
use metaclaw_kicad_altium::pcb::*;
use metaclaw_kicad_altium::records::{Record, parse, parse_float, parse_mil};
use metaclaw_kicad_altium::sch::*;
use metaclaw_kicad_altium::units::{Coord, Point, mm_to_coord, sch_units};
use metaclaw_kicad_altium::{
    BoardOptions, Project, ProjectSettings, SchematicOptions, SeededIds, align_component_kinds,
    convert_board, convert_schematic, copy_component_parameters, write_pcb_ascii, write_prjpcb,
    write_project, write_sch_ascii,
};
use std::collections::HashMap;

/// Deterministic permutation source (xorshift).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

fn pt(x: i64, y: i64) -> Point {
    Point::new(x * 10_000, y * 10_000)
}

fn small_board(n_nets: usize, n_comps: usize) -> Board {
    let nets: Vec<Net> = (0..n_nets)
        .map(|i| Net {
            name: format!("N{i}"),
        })
        .collect();
    let mut b = Board {
        origin: pt(1000, 1000),
        outline: vec![
            Vertex::line(0, 0),
            Vertex::line(10_000_000, 0),
            Vertex::line(10_000_000, 10_000_000),
            Vertex::line(0, 10_000_000),
        ],
        stack: LayerStack {
            copper: vec![
                CopperLayer {
                    name: "F.Cu".into(),
                    thickness: 350,
                },
                CopperLayer {
                    name: "B.Cu".into(),
                    thickness: 350,
                },
            ],
            dielectrics: vec![Dielectric {
                kind: 0,
                thickness: 600_000,
                dk: 4.5,
                material: "FR4".into(),
            }],
            top_surface: None,
            bottom_surface: None,
        },
        nets,
        ..Default::default()
    };
    for c in 0..n_comps {
        let pads = (0..3)
            .map(|k| Pad {
                name: format!("{}", k + 1),
                layer: Layer::Top,
                position: pt(100 * c as i64, 10 * k),
                rotation: 0.0,
                net: Some(format!("N{}", (c * 3 + k as usize) % n_nets)),
                size: PadSize {
                    shape: PadShape::Rectangle,
                    x: 100_000,
                    y: 100_000,
                },
                stack: None,
                hole: None,
                mask: Expansion::Rule,
                paste: Expansion::Rule,
                custom: None,
            })
            .collect();
        b.components.push(Component {
            designator: format!("R{c}"),
            layer: Layer::Top,
            position: pt(100 * c as i64, 0),
            rotation: 0.0,
            pattern: "P".into(),
            comment: String::new(),
            name_on: true,
            comment_on: false,
            source: SourceLink::default(),
            unique_id: None,
            height: 0,
            kind: 0,
            parameters: vec![],
            primitives: Primitives {
                pads,
                tracks: vec![Track {
                    layer: Layer::TopOverlay,
                    net: None,
                    start: pt(0, 0),
                    end: pt(1, 1),
                    width: 1000,
                    keepout: None,
                }],
                ..Default::default()
            },
        });
    }
    for i in 0..n_nets {
        b.free.tracks.push(Track {
            layer: Layer::Bottom,
            net: Some(format!("N{i}")),
            start: pt(i as i64, 0),
            end: pt(i as i64, 5),
            width: 1000,
            keepout: None,
        });
        b.polygons.push(Polygon {
            name: format!("P{i}"),
            layer: Layer::Bottom,
            net: Some(format!("N{i}")),
            outline: vec![
                Vertex::line(0, 0),
                Vertex::line(10, 0),
                Vertex::line(10, 10),
            ],
            pour_over: true,
            remove_dead: false,
            grid: 1,
            track_width: 1,
            min_prim_length: 1,
            pour_index: i as u32,
            poured: vec![Shape::from_points(
                &[pt(i as i64, 0), pt(i as i64 + 1, 0), pt(i as i64, 1)],
                vec![],
            )],
        });
    }
    b
}

/// What each record refers to, resolved by names: (kind, net name, component designator, polygon name).
type Resolved = (String, Option<String>, Option<String>, Option<String>);

fn resolved(bytes: &[u8]) -> Vec<Resolved> {
    let recs = parse(bytes);
    let nets: Vec<&str> = recs
        .iter()
        .filter(|r| r.kind() == "Net")
        .map(|r| r.get("NAME").unwrap())
        .collect();
    let comps: Vec<&str> = recs
        .iter()
        .filter(|r| r.kind() == "Component")
        .map(|r| r.get("SOURCEDESIGNATOR").unwrap())
        .collect();
    let comps_des: Vec<String> = recs
        .iter()
        .filter(|r| r.kind() == "Component")
        .map(|r| r.get("X").unwrap().to_string())
        .collect();
    let _ = comps_des;
    let polys: Vec<&str> = recs
        .iter()
        .filter(|r| r.kind() == "Polygon")
        .map(|r| r.get("NAME").unwrap())
        .collect();
    // ids must equal the position of the record among its kind
    for (i, r) in recs.iter().filter(|r| r.kind() == "Net").enumerate() {
        assert_eq!(r.get("ID"), Some(i.to_string().as_str()));
    }
    let idx = |r: &Record, k: &str| r.get(k).map(|v| v.parse::<usize>().unwrap());
    recs.iter()
        .filter(|r| {
            !matches!(
                r.kind(),
                "Board"
                    | "Net"
                    | "Component"
                    | "Polygon"
                    | "Class"
                    | "DXPRule"
                    | "DesignRuleCheckerOptions"
            )
        })
        .map(|r| {
            (
                r.kind().to_string(),
                idx(r, "NET").map(|i| nets[i].to_string()),
                idx(r, "COMPONENT").map(|i| comps[i].to_string()),
                idx(r, "POLYGON").map(|i| polys[i].to_string()),
            )
        })
        .collect()
}

#[test]
fn pcb_cross_references_survive_reordering() {
    let base = small_board(7, 5);
    // designators carried in SOURCEDESIGNATOR for the lookup above
    let mut base = base;
    for c in &mut base.components {
        c.source.designator = c.designator.clone();
    }
    let mut expected = resolved(&write_pcb_ascii(&base).unwrap().bytes);
    expected.sort();
    let mut rng = Rng(0x5EED_1234);
    for _ in 0..25 {
        let mut b = base.clone();
        rng.shuffle(&mut b.nets);
        rng.shuffle(&mut b.components);
        rng.shuffle(&mut b.polygons);
        rng.shuffle(&mut b.free.tracks);
        let mut got = resolved(&write_pcb_ascii(&b).unwrap().bytes);
        got.sort();
        assert_eq!(got, expected, "references changed meaning after reordering");
    }
}

#[test]
fn index_for_save_counts_per_kind() {
    let b = small_board(4, 3);
    let recs = parse(&write_pcb_ascii(&b).unwrap().bytes);
    let mut seen: HashMap<String, usize> = HashMap::new();
    for r in recs.iter().filter(|r| r.get("INDEXFORSAVE").is_some()) {
        let n = seen.entry(r.kind().to_string()).or_insert(0);
        assert_eq!(
            r.get("INDEXFORSAVE").unwrap(),
            n.to_string(),
            "kind {}",
            r.kind()
        );
        *n += 1;
    }
    // poured regions number on in the Region sequence and point at their polygon
    let poured: Vec<&Record> = recs
        .iter()
        .filter(|r| r.kind() == "Region" && r.get("POLYGON").is_some())
        .collect();
    assert_eq!(poured.len(), 4);
    assert!(
        poured
            .iter()
            .all(|r| r.get("MVX0").unwrap().ends_with(".000000"))
    );
}

fn sheet_with(n: usize) -> Sheet {
    let mut s = Sheet {
        parameters: Default::default(),
        title_block: Default::default(),
        sheet_style: 0,
        file_name: "s.SchDoc".into(),
        unique_id: "SHEETUID".into(),
        width: sch_units(1100),
        height: sch_units(850),
        fonts: vec![Font {
            name: "Arial".into(),
            size: 10,
            bold: false,
            italic: false,
        }],
        components: vec![],
        wires: vec![],
        buses: vec![],
        bus_entries: vec![],
        junctions: vec![],
        net_labels: vec![],
        power_ports: vec![],
        ports: vec![],
        sheet_symbols: vec![],
        no_ercs: vec![],
        graphics: vec![],
        text_frames: vec![],
    };
    for c in 0..n {
        s.components.push(SchComponent {
            kind: Default::default(),
            lib_reference: format!("L{c}"),
            description: String::new(),
            part_count: 1,
            current_part: 1,
            location: Point::new(sch_units(10 * c as i64), 0),
            orientation: 0,
            mirrored: false,
            unique_id: format!("UID{c:05}"),
            designator: Parameter {
                name: "Designator".into(),
                text: format!("U{c}"),
                location: Point::default(),
                hidden: false,
                orientation: 0,
                font_id: 1,
                justification: 0,
            },
            parameters: vec![Parameter {
                name: "Comment".into(),
                text: format!("C{c}"),
                location: Point::default(),
                hidden: false,
                orientation: 0,
                font_id: 1,
                justification: 0,
            }],
            footprint: Some(Footprint {
                model_name: format!("FP{c}"),
                description: String::new(),
            }),
            pins: (0..c % 4 + 1)
                .map(|k| Pin {
                    text: Default::default(),
                    owner_part: 1,
                    location: Point::default(),
                    length: sch_units(10),
                    orientation: 0,
                    name: format!("p{k}"),
                    designator: format!("{}", k + 1),
                    electrical: PinElectrical::Passive,
                    name_visible: true,
                    number_visible: true,
                    hidden: false,
                    hidden_net: None,
                })
                .collect(),
            graphics: vec![PartGraphic {
                owner_part: 1,
                graphic: Graphic::Line {
                    color: Default::default(),
                    start: Point::default(),
                    end: Point::new(1, 1),
                    line_width: 1,
                },
            }],
        });
    }
    s.sheet_symbols.push(SheetSymbol {
        location: Point::default(),
        size_x: sch_units(50),
        size_y: sch_units(50),
        unique_id: "SYMUID00".into(),
        sheet_name: "child".into(),
        file_name: "c.SchDoc".into(),
        entries: vec![SheetEntry {
            side: Side::Left,
            distance: sch_units(20),
            name: "E".into(),
            io: PortIo::Input,
        }],
    });
    s
}

#[test]
fn owner_index_points_at_the_owner_after_reordering() {
    let mut rng = Rng(77);
    for round in 0..20 {
        let mut s = sheet_with(6);
        rng.shuffle(&mut s.components);
        if round % 2 == 1 {
            s.wires.push(metaclaw_kicad_altium::sch::Wire {
                points: vec![Point::default(), Point::new(1, 0)],
            });
        }
        let recs = parse(&write_sch_ascii(&s).unwrap().bytes);
        let body: Vec<&Record> = recs.iter().skip(1).collect(); // after the header
        assert_eq!(body[0].kind(), "31");
        for r in &body {
            let Some(o) = r.get("OWNERINDEX") else {
                continue;
            };
            let owner = body[o.parse::<usize>().unwrap()];
            match r.kind() {
                "2" | "13" | "34" | "41" | "44" => {
                    assert_eq!(owner.kind(), "1");
                    if r.kind() == "34" {
                        // the designator belongs to the component with the matching library reference
                        let n: usize = r.get("TEXT").unwrap()[1..].parse().unwrap();
                        assert_eq!(owner.get("LIBREFERENCE").unwrap(), format!("L{n}"));
                    }
                }
                "45" => assert_eq!(owner.kind(), "44"),
                "46" | "48" => assert_eq!(owner.kind(), "45"),
                "16" | "32" | "33" => assert_eq!(owner.kind(), "15"),
                k => panic!("unexpected owned kind {k}"),
            }
        }
        // pins of component k: k % 4 + 1, all owned by it
        for (i, c) in body.iter().enumerate().filter(|(_, r)| r.kind() == "1") {
            let n: usize = c.get("LIBREFERENCE").unwrap()[1..].parse().unwrap();
            let pins = body
                .iter()
                .filter(|r| r.kind() == "2" && r.get("OWNERINDEX") == Some(i.to_string().as_str()))
                .count();
            assert_eq!(pins, n % 4 + 1);
        }
    }
}

#[test]
fn refusals_name_the_object() {
    let mut b = small_board(3, 2);
    b.nets[1].name = "A|B".into();
    let e = write_pcb_ascii(&b).unwrap_err();
    assert_eq!(e.object, "Net #1");

    let mut b = small_board(3, 2);
    b.free.tracks[0].net = Some("missing".into());
    let e = write_pcb_ascii(&b).unwrap_err();
    assert_eq!(e.object, "Track #0");
    assert!(e.reason.contains("missing"));

    let mut b = small_board(3, 2);
    b.components[1].primitives.texts.push(Text {
        layer: Layer::TopOverlay,
        position: Point::default(),
        height: 1,
        width: 1,
        rotation: 0.0,
        mirror: false,
        text: "two\nlines".into(),
        role: TextRole::Free,
        font_name: None,
        bold: false,
        italic: false,
    });
    let e = write_pcb_ascii(&b).unwrap_err();
    assert_eq!(e.object, "Component R1 Text #0");
    assert!(e.reason.contains("line break"));

    let mut b = small_board(3, 2);
    b.nets.push(Net { name: "N0".into() });
    assert!(
        write_pcb_ascii(&b)
            .unwrap_err()
            .reason
            .contains("duplicate")
    );

    let mut b = small_board(3, 2);
    b.stack.dielectrics.clear();
    assert_eq!(write_pcb_ascii(&b).unwrap_err().object, "Board layer stack");

    let mut b = small_board(3, 2);
    b.free.vias.push(Via {
        net: None,
        position: Point::default(),
        diameter: 10,
        hole: 20,
        start_layer: Layer::Top,
        end_layer: Layer::Bottom,
        tented_top: false,
        tented_bottom: false,
    });
    assert_eq!(write_pcb_ascii(&b).unwrap_err().object, "Via #0");

    let mut s = sheet_with(2);
    s.net_labels.push(NetLabel {
        location: Point::default(),
        text: "A\nB".into(),
        orientation: 0,
        justification: 0,
        font_id: 1,
    });
    let e = write_sch_ascii(&s).unwrap_err();
    assert_eq!(e.object, "Sheet s.SchDoc: NetLabel #0 \"A\\nB\"");

    let mut s = sheet_with(1);
    s.components[0].unique_id.clear();
    assert!(write_sch_ascii(&s).unwrap_err().reason.contains("UNIQUEID"));

    // a text frame keeps its line breaks as ~1
    let mut s = sheet_with(1);
    s.text_frames.push(TextFrame {
        corner1: Point::default(),
        corner2: Point::new(1, 1),
        text: "a\nb".into(),
        show_border: true,
        font_id: 1,
    });
    let out = write_sch_ascii(&s).unwrap();
    assert!(String::from_utf8_lossy(&out.bytes).contains("TEXT=a~1b"));

    // non-Latin-1 text is not dropped: PCB WIDESTRING with a warning, schematic %UTF8% copy
    let mut b = small_board(3, 1);
    b.free.texts.push(Text {
        layer: Layer::TopOverlay,
        position: Point::default(),
        height: 1,
        width: 1,
        rotation: 0.0,
        mirror: false,
        text: "Ω1".into(),
        role: TextRole::Free,
        font_name: None,
        bold: false,
        italic: false,
    });
    let out = write_pcb_ascii(&b).unwrap();
    assert!(String::from_utf8_lossy(&out.bytes).contains("WIDESTRING=937,49"));
    assert_eq!(out.warnings.len(), 1);
    let mut s = sheet_with(1);
    s.net_labels.push(NetLabel {
        location: Point::default(),
        text: "µA".into(),
        orientation: 0,
        justification: 0,
        font_id: 1,
    });
    let out = write_sch_ascii(&s).unwrap();
    let t: String = out.bytes.iter().map(|b| *b as char).collect();
    assert!(t.contains("|%UTF8%TEXT=\u{c2}\u{b5}A|TEXT=\u{b5}A"));
}

#[test]
fn prjpcb_lists_documents_with_crlf_and_bom() {
    let mut s1 = sheet_with(1);
    s1.file_name = "top.SchDoc".into();
    let mut s2 = sheet_with(1);
    s2.file_name = "element_2.SchDoc".into();
    s2.unique_id = "SECONDID".into();
    let p = Project {
        variants: Default::default(),
        name: "rx".into(),
        settings: ProjectSettings {
            hierarchy_mode: 1,
            ..Default::default()
        },
        sheets: vec![s1, s2],
        board: Some(small_board(2, 1)),
        board_unique_id: "BOARDUID".into(),
        extra: vec![("Preferences".into(), "Foo".into(), "1".into())],
    };
    let t = write_prjpcb(&p).unwrap();
    assert_eq!(&t[..3], &[0xEF, 0xBB, 0xBF]);
    let s = String::from_utf8(t[3..].to_vec()).unwrap();
    assert!(!s.replace("\r\n", "").contains('\n'));
    assert!(s.contains("HierarchyMode=1\r\n"));
    assert!(s.contains("[Document2]\r\nDocumentPath=element_2.SchDoc\r\n"));
    assert!(s.contains("DocumentUniqueId=SECONDID\r\n"));
    assert!(s.contains("[Document3]\r\nDocumentPath=rx.PcbDoc\r\nDocumentUniqueId=BOARDUID\r\n"));
    assert!(s.contains("[Preferences]\r\nFoo=1\r\n"));
    let files = write_project(&p).unwrap().files;
    let names: Vec<&str> = files.iter().map(|f| f.0.as_str()).collect();
    assert_eq!(
        names,
        vec!["rx.PrjPcb", "top.SchDoc", "element_2.SchDoc", "rx.PcbDoc"]
    );
    // deterministic
    assert_eq!(write_project(&p).unwrap().files, files);
}

// --------------------------------------------------------------------------------------------- KiCad board side

fn kboard() -> KicadBoard {
    let sq = |x0: f64, y0: f64, x1: f64, y1: f64| vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    let pad = |num: &str, at: [f64; 2], shape: &str, net: &str| KPad {
        number: num.into(),
        net: net.into(),
        at,
        orientation: 90.0,
        shape: shape.into(),
        size: [1.0, 0.5],
        roundrect_rratio: 0.25,
        attribute: "smd".into(),
        layers: vec!["B.Cu".into(), "B.Mask".into(), "B.Paste".into()],
        drill: None,
        offset: [0.0, 0.0],
        polygon: vec![],
        anchor_shape: String::new(),
        mask_margin_mm: Some(0.05),
        paste_margin_mm: Some(0.0),
        padstack_mode: "normal".into(),
        padstack: vec![],
    };
    let mut custom = pad("3", [12.0, 8.0], "custom", "A");
    custom.anchor_shape = "circle".into();
    custom.polygon = vec![KPoly {
        outer: sq(11.5, 7.5, 13.0, 8.5),
        holes: vec![],
    }];
    let mut th = pad("4", [14.0, 8.0], "oval", "");
    th.attribute = "thru_hole".into();
    th.layers = vec!["*.Cu".into(), "*.Mask".into()];
    th.size = [2.0, 1.2];
    th.drill = Some(KDrill {
        shape: "oval".into(),
        size: [1.2, 0.6],
    });
    KicadBoard {
        schema: KICAD_BOARD_SCHEMA.into(),
        name: "t".into(),
        stack: KStack {
            copper: vec![
                KCopper {
                    name: "F.Cu".into(),
                    thickness_mm: 0.035,
                },
                KCopper {
                    name: "In1.Cu".into(),
                    thickness_mm: 0.0175,
                },
                KCopper {
                    name: "B.Cu".into(),
                    thickness_mm: 0.035,
                },
            ],
            dielectrics: vec![
                KDielectric {
                    kind: "prepreg".into(),
                    thickness_mm: 0.1,
                    material: "FR4".into(),
                    epsilon_r: 4.3,
                },
                KDielectric {
                    kind: "core".into(),
                    thickness_mm: 1.0,
                    material: "FR4".into(),
                    epsilon_r: 4.3,
                },
            ],
            top_mask: Some(KDielectric {
                kind: "mask".into(),
                thickness_mm: 0.01,
                material: "LPI".into(),
                epsilon_r: 3.5,
            }),
            bottom_mask: None,
        },
        layer_user_names: [("User.1".to_string(), "Stiffener".to_string())]
            .into_iter()
            .collect(),
        outline: vec![KPoly {
            outer: sq(10.0, 5.0, 30.0, 25.0),
            holes: vec![sq(20.0, 10.0, 22.0, 12.0)],
        }],
        outline_edges: vec![],
        nets: vec!["A".into(), "B".into(), "CLK_A".into()],
        net_classes: vec![
            KNetClass {
                name: "Default".into(),
                clearance_mm: 0.09,
                track_width_mm: 0.12,
                via_diameter_mm: 0.4,
                via_drill_mm: 0.2,
                members: vec!["A".into(), "B".into()],
            },
            KNetClass {
                name: "CLK".into(),
                clearance_mm: 0.1,
                track_width_mm: 0.075,
                via_diameter_mm: 0.35,
                via_drill_mm: 0.15,
                members: vec!["CLK_A".into()],
            },
        ],
        rules: KRules {
            min_clearance: 0.075,
            min_track_width: 0.075,
            min_via_diameter: 0.35,
            min_through_hole_diameter: 0.15,
            ..Default::default()
        },
        footprints: vec![KFootprint {
            reference: "R1".into(),
            value: "10k".into(),
            lib_id: "Lib:R_0402".into(),
            at: [12.0, 8.0],
            rotation: 90.0,
            side: "bottom".into(),
            path: "/aaa/bbb".into(),
            uuid: "u".into(),
            sheet_name: String::new(),
            sheet_file: String::new(),
            pads: vec![
                pad("1", [11.5, 8.0], "roundrect", "A"),
                pad("2", [12.5, 8.0], "circle", "B"),
                custom,
                th,
            ],
            graphics: vec![
                KGraphic {
                    layer: "B.CrtYd".into(),
                    kind: "rect".into(),
                    start: [11.0, 7.0],
                    end: [13.0, 9.0],
                    mid: [0.0, 0.0],
                    center: [0.0, 0.0],
                    radius: 0.0,
                    polys: vec![],
                    corners: vec![],
                    width: 0.05,
                    filled: false,
                    net: String::new(),
                },
                KGraphic {
                    layer: "B.SilkS".into(),
                    kind: "segment".into(),
                    start: [11.0, 9.5],
                    end: [13.0, 9.5],
                    mid: [0.0, 0.0],
                    center: [0.0, 0.0],
                    radius: 0.0,
                    polys: vec![],
                    corners: vec![],
                    width: 0.1,
                    filled: false,
                    net: String::new(),
                },
                KGraphic {
                    layer: "User.1".into(),
                    kind: "segment".into(),
                    start: [11.0, 9.5],
                    end: [13.0, 9.5],
                    mid: [0.0, 0.0],
                    center: [0.0, 0.0],
                    radius: 0.0,
                    polys: vec![],
                    corners: vec![],
                    width: 0.1,
                    filled: false,
                    net: String::new(),
                },
            ],
            texts: vec![KText {
                layer: "B.SilkS".into(),
                text: "R1".into(),
                at: [12.0, 6.0],
                rotation: 0.0,
                height: 1.0,
                width: 1.0,
                thickness: 0.15,
                mirrored: true,
                role: "reference".into(),
                visible: true,
                bbox: None,
            }],
            dnp: false,
            net_tie: false,
            body_height_mm: None,
        }],
        tracks: vec![KTrack {
            layer: "In1.Cu".into(),
            net: "A".into(),
            start: [11.0, 10.0],
            end: [15.0, 10.0],
            width: 0.2,
        }],
        arcs: vec![KArc {
            layer: "F.Cu".into(),
            net: "B".into(),
            start: [16.0, 10.0],
            mid: [17.0, 9.0],
            end: [18.0, 10.0],
            width: 0.2,
        }],
        vias: vec![KVia {
            net: "A".into(),
            at: [15.0, 10.0],
            diameter: 0.4,
            drill: 0.2,
            top_layer: "F.Cu".into(),
            bottom_layer: "In1.Cu".into(),
            via_type: "blind".into(),
        }],
        zones: vec![
            KZone {
                name: "GNDPOUR".into(),
                net: "B".into(),
                layers: vec!["F.Cu".into()],
                priority: 1,
                outline: vec![KPoly {
                    outer: sq(10.0, 15.0, 30.0, 25.0),
                    holes: vec![],
                }],
                fills: [(
                    "F.Cu".to_string(),
                    vec![KPoly {
                        outer: sq(10.5, 15.5, 29.5, 24.5),
                        holes: vec![sq(15.0, 18.0, 16.0, 19.0)],
                    }],
                )]
                .into_iter()
                .collect(),
                keepout: None,
                footprint: None,
                min_thickness_mm: 0.2,
            },
            KZone {
                name: "KO".into(),
                net: String::new(),
                layers: vec!["F.Cu".into(), "B.Cu".into()],
                priority: 0,
                outline: vec![KPoly {
                    outer: sq(25.0, 6.0, 28.0, 9.0),
                    holes: vec![],
                }],
                fills: Default::default(),
                keepout: Some(KKeepout {
                    tracks: false,
                    vias: true,
                    pads: false,
                    pour: true,
                    footprints: false,
                }),
                footprint: None,
                min_thickness_mm: 0.0,
            },
        ],
        graphics: vec![KGraphic {
            layer: "Edge.Cuts".into(),
            kind: "segment".into(),
            start: [10.0, 5.0],
            end: [30.0, 5.0],
            mid: [0.0, 0.0],
            center: [0.0, 0.0],
            radius: 0.0,
            polys: vec![],
            corners: vec![],
            width: 0.1,
            filled: false,
            net: String::new(),
        }],
        texts: vec![],
        tenting: [true, true],
        skipped: Default::default(),
    }
}

fn mm(c: Coord) -> f64 {
    metaclaw_kicad_altium::units::coord_to_mm(c)
}

#[test]
fn kicad_board_conversion() {
    let conv = convert_board(&kboard(), &BoardOptions::default()).unwrap();
    let b = &conv.board;
    let o = b.origin;
    // flipped about the outline: KiCad (10, 25) (lower-left as seen) is the origin, y up
    assert_eq!(b.outline[0].p, Point::new(o.x, o.y + mm_to_coord(20.0)));
    let rel = |p: Point| (mm(p.x - o.x), mm(p.y - o.y));
    let (x, y) = rel(b.components[0].position);
    assert!((x - 2.0).abs() < 1e-5 && (y - 17.0).abs() < 1e-5);
    assert_eq!(b.components[0].layer, Layer::Bottom);
    assert_eq!(b.components[0].rotation, 90.0);
    assert_eq!(b.cutouts.len(), 1);
    // layers
    assert_eq!(conv.layer_map["In1.Cu"], Layer::Mid(1));
    assert_eq!(conv.layer_map["B.Cu"], Layer::Bottom);
    assert_eq!(conv.layer_map["B.SilkS"], Layer::BottomOverlay);
    let mech: Vec<(u8, &str)> = b
        .mechanical_layers
        .iter()
        .map(|m| (m.number, m.name.as_str()))
        .collect();
    assert_eq!(
        mech,
        vec![(1, "B.CrtYd"), (2, "Stiffener"), (13, "Component bodies")]
    );
    assert_eq!(
        b.stack
            .dielectrics
            .iter()
            .map(|d| d.kind)
            .collect::<Vec<_>>(),
        vec![1, 0]
    );
    assert_eq!(b.stack.top_surface.as_ref().unwrap().kind, 3);
    // pads
    let pads = &b.components[0].primitives.pads;
    assert_eq!(
        pads[0].size.shape,
        PadShape::RoundedRectangle { corner_pct: 50 }
    );
    assert_eq!(pads[0].layer, Layer::Bottom);
    assert_eq!(pads[0].mask, Expansion::Manual(mm_to_coord(0.05)));
    assert_eq!(pads[1].size.shape, PadShape::Round);
    let c = pads[2].custom.as_ref().expect("custom pad region");
    assert_eq!(pads[2].size.shape, PadShape::Round); // circle anchor
    assert!(c.layers.contains(&Layer::Bottom) && c.layers.contains(&Layer::BottomSolder));
    let h = pads[3].hole.unwrap();
    assert_eq!(pads[3].layer, Layer::MultiLayer);
    assert_eq!(h.size, mm_to_coord(0.6));
    assert_eq!(
        h.kind,
        HoleKind::Slot {
            length: mm_to_coord(1.2),
            rotation: 0.0
        }
    );
    assert_eq!(pads[3].paste, Expansion::NoOpening);
    // body from the courtyard with the stated height rule (0.3 x 2 mm = 0.6 mm)
    let body = &b.components[0].primitives.bodies[0];
    assert_eq!(body.layer, Layer::Mechanical(13));
    assert_eq!(body.outline.len(), 4);
    assert!((mm(body.overall_height) - 0.6).abs() < 1e-5);
    // copper
    assert_eq!(b.free.tracks[0].layer, Layer::Mid(1));
    assert_eq!(b.free.vias[0].end_layer, Layer::Mid(1));
    let a = &b.free.arcs[0];
    assert!((mm(a.radius) - 1.0).abs() < 1e-5);
    // KiCad's arc bulges up as seen (y 9 < 10 in y-down): CCW from 0 to 180 in Altium's y-up frame
    assert!(
        (a.start_angle - 0.0).abs() < 1e-6 && (a.end_angle - 180.0).abs() < 1e-6,
        "{a:?}"
    );
    // zones
    assert_eq!(b.polygons.len(), 1);
    assert_eq!(b.polygons[0].poured[0].holes.len(), 1);
    let ko: Vec<&Region> = b
        .free
        .regions
        .iter()
        .filter(|r| r.keepout.is_some())
        .collect();
    assert_eq!(ko.len(), 2);
    assert!(
        ko.iter()
            .all(|r| r.keepout == Some(keepout::VIA | keepout::COPPER))
    );
    // rules: keep-out clearance first, then class clearance before the generic one
    let names: Vec<String> = b
        .rules
        .iter()
        .filter_map(|r| match r {
            Rule::Clearance { name, priority, .. } => Some(format!("{name}:{priority}")),
            _ => None,
        })
        .collect();
    assert_eq!(
        names,
        vec!["Clearance_KeepOut:1", "Clearance_CLK:2", "Clearance:3"]
    );
    assert_eq!(
        b.net_classes,
        vec![NetClass {
            name: "CLK".into(),
            members: vec!["CLK_A".into()]
        }]
    );
    // and it writes
    let out = write_pcb_ascii(b).unwrap();
    let recs = parse(&out.bytes);
    let poured: Vec<&Record> = recs.iter().filter(|r| r.get("POLYGON").is_some()).collect();
    assert_eq!(poured[0].get("HOLECOUNT"), Some("1"));
    let cut = recs
        .iter()
        .find(|r| r.get("ISBOARDCUTOUT").is_some())
        .unwrap();
    assert_eq!(cut.get("LAYER"), Some("MULTILAYER"));
    assert!(parse_mil(recs[0].get("ORIGINX").unwrap()).is_some());
    assert!(
        parse_float(
            recs.iter()
                .find(|r| r.kind() == "Component")
                .unwrap()
                .get("ROTATION")
                .unwrap()
        )
        .unwrap()
            == 90.0
    );
}

#[test]
fn kicad_board_json_round_trip() {
    let k = kboard();
    let json = serde_json::to_string(&k).unwrap();
    let back = metaclaw_kicad_altium::kicad_board_from_json(&json).unwrap();
    assert_eq!(back, k);
    let conv = convert_board(&back, &BoardOptions::default()).unwrap();
    let json = serde_json::to_string(&conv.board).unwrap();
    let b2: Board = serde_json::from_str(&json).unwrap();
    assert_eq!(b2, conv.board);
}

// ------------------------------------------------------------------------------------------ KiCad schematic side

fn ksym(reference: &str, at: [f64; 2], rotation: f64, mirror: &str, uuid: &str) -> KSymbol {
    KSymbol {
        dnp: Default::default(),
        in_bom: true,
        on_board: true,
        lib_id: "Device:R".into(),
        uuid: uuid.into(),
        reference: reference.into(),
        value: "1k".into(),
        footprint: "Resistor_SMD:R_0402".into(),
        unit: 1,
        unit_count: 1,
        at,
        rotation,
        mirror: mirror.into(),
        fields: vec![KField {
            size: 1.27,
            name: "Reference".into(),
            value: reference.into(),
            at: [at[0], at[1] - 2.54],
            rotation: 0.0,
            visible: true,
            h_justify: -1,
            v_justify: 1,
        }],
        power: false,
        description: String::new(),
        body: vec![KSymBody {
            unit: 0,
            graphic: KSymGraphic::Rectangle {
                start: [-1.016, 2.54],
                end: [1.016, -2.54],
                filled: false,
            },
        }],
        // KiCad's resistor: pin 1 at the top (0, 3.81) pointing down into the body (angle 270)
        pins: vec![
            KSymPin {
                name_size: 1.27,
                number_size: 1.27,
                number: "1".into(),
                name: "~".into(),
                unit: 0,
                at: [0.0, 3.81],
                angle: 270.0,
                length: 1.27,
                electrical: "passive".into(),
                hidden: false,
                name_visible: false,
                number_visible: true,
            },
            KSymPin {
                name_size: 1.27,
                number_size: 1.27,
                number: "2".into(),
                name: "~".into(),
                unit: 0,
                at: [0.0, -3.81],
                angle: 90.0,
                length: 1.27,
                electrical: "passive".into(),
                hidden: false,
                name_visible: false,
                number_visible: true,
            },
        ],
    }
}

fn ksheet(path: &str, names: &str, file: &str) -> KSheet {
    KSheet {
        page: Default::default(),
        title_block: Default::default(),
        path: path.into(),
        path_names: names.into(),
        name: names.trim_matches('/').into(),
        file: file.into(),
        paper: [297.0, 210.0],
        symbols: vec![],
        wires: vec![],
        buses: vec![],
        bus_entries: vec![],
        junctions: vec![],
        no_connects: vec![],
        labels: vec![],
        sheet_symbols: vec![],
        texts: vec![],
        graphics: vec![],
    }
}

fn kschematic() -> KicadSchematic {
    let mut root = ksheet("/", "/", "rx.kicad_sch");
    for (k, uid) in [(1, "s1"), (2, "s2")] {
        root.sheet_symbols.push(KSheetSymbol {
            at: [50.8, 25.4 * k as f64],
            size: [25.4, 12.7],
            name: format!("Element{k}"),
            child_path: format!("/{uid}/"),
            pins: vec![KSheetPin {
                name: "RF".into(),
                at: [50.8, 25.4 * k as f64 + 3.81],
                side: "left".into(),
                shape: "input".into(),
                net: String::new(),
            }],
        });
    }
    let mut pwr = ksym("#PWR01", [101.6, 50.8], 0.0, "", "p1");
    pwr.power = true;
    pwr.value = "GND".into();
    pwr.lib_id = "power:GND".into();
    pwr.pins = vec![KSymPin {
        name_size: 1.27,
        number_size: 1.27,
        number: "1".into(),
        name: "GND".into(),
        unit: 0,
        at: [0.0, 0.0],
        angle: 270.0,
        length: 0.0,
        electrical: "power_in".into(),
        hidden: true,
        name_visible: false,
        number_visible: false,
    }];
    root.symbols.push(pwr);
    let mut sheets = vec![root];
    for (k, uid) in [(1, "s1"), (2, "s2")] {
        let mut s = ksheet(
            &format!("/{uid}/"),
            &format!("/Element{k}/"),
            "element.kicad_sch",
        );
        s.symbols
            .push(ksym(&format!("R{k}01"), [100.33, 50.8], 90.0, "", "r1"));
        s.symbols
            .push(ksym(&format!("R{k}02"), [120.65, 50.8], 0.0, "y", "r2"));
        s.labels.push(KLabel {
            size: 1.27,
            kind: "global".into(),
            text: "CLK".into(),
            at: [96.52, 50.8],
            rotation: 180.0,
            shape: "input".into(),
            net: String::new(),
        });
        s.labels.push(KLabel {
            size: 1.27,
            kind: "local".into(),
            text: "L".into(),
            at: [104.14, 50.8],
            rotation: 0.0,
            shape: String::new(),
            net: String::new(),
        });
        s.labels.push(KLabel {
            size: 1.27,
            kind: "hierarchical".into(),
            text: "RF".into(),
            at: [76.2, 40.64],
            rotation: 180.0,
            shape: "input".into(),
            net: String::new(),
        });
        sheets.push(s);
    }
    KicadSchematic {
        schema: KICAD_SCH_SCHEMA.into(),
        project_name: "rx".into(),
        sheets,
    }
}

/// Sheet documents are plain, distinct file names whatever the KiCad file paths are (review 2026-11-15): a sheet in
/// a sub-folder or outside the project must not give a path, and two stems that collide must not give one file.
#[test]
fn sheet_documents_are_plain_distinct_file_names() {
    let mut k = kschematic();
    // the element sheet used twice lives outside the project, and a third sheet is named like its first instance
    k.sheets[1].file = "../shared/element.kicad_sch".into();
    k.sheets[2].file = "../shared/element.kicad_sch".into();
    let mut third = k.sheets[2].clone();
    third.file = "sub/dir\\Element_1.kicad_sch".into();
    third.path = "/s3/".into();
    third.path_names = "/Third/".into();
    third.symbols.clear();
    third.labels.clear();
    let mut fourth = third.clone();
    fourth.file = "C:\\abs\\a|b?.kicad_sch".into();
    fourth.path = "/s4/".into();
    fourth.path_names = "/Fourth/".into();
    k.sheets.push(third);
    k.sheets.push(fourth);
    let names = sheet_file_names(&k);
    println!("{names:?}");
    assert_eq!(
        names,
        [
            "rx.SchDoc",
            "element_1.SchDoc",
            "element_2.SchDoc",
            "Element_1_2.SchDoc",
            "a_b_.SchDoc"
        ]
    );
    for n in &names {
        assert!(metaclaw_kicad_altium::project::plain_file_name(n), "{n}");
    }
    let lower: std::collections::HashSet<String> = names.iter().map(|n| n.to_lowercase()).collect();
    assert_eq!(lower.len(), names.len());
    // the writer refuses a project or sheet name that is a path
    let conv = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let mut p = Project {
        variants: Default::default(),
        name: "../evil".into(),
        settings: conv.settings.clone(),
        sheets: conv.sheets.clone(),
        board: None,
        board_unique_id: String::new(),
        extra: vec![],
    };
    metaclaw_kicad_altium::project::assign_unique_ids(&mut p, &mut SeededIds::new(2));
    let e = write_project(&p).unwrap_err();
    assert!(e.reason.contains("plain file name"), "{e}");
    p.name = "ok".into();
    assert!(write_project(&p).is_ok());
    p.sheets[1].file_name = "sub/x.SchDoc".into();
    let e = write_project(&p).unwrap_err();
    assert!(e.reason.contains("plain file name"), "{e}");
}

#[test]
fn kicad_schematic_conversion() {
    let k = kschematic();
    let conv = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let names: Vec<&str> = conv.sheets.iter().map(|s| s.file_name.as_str()).collect();
    assert_eq!(
        names,
        vec!["rx.SchDoc", "element_1.SchDoc", "element_2.SchDoc"]
    );
    // designators are KiCad's per-instance references
    let des: Vec<&str> = conv.sheets[1..]
        .iter()
        .flat_map(|s| s.components.iter().map(|c| c.designator.text.as_str()))
        .collect();
    assert_eq!(des, vec!["R101", "R102", "R201", "R202"]);
    // the sheet height is A4 landscape 210 mm rounded up to 50 mil: 8300 mil
    let h = conv.sheets[0].height;
    assert_eq!(h, sch_units(830));
    // KiCad's 1.27 mm grid lands on whole 50 mil steps
    for s in &conv.sheets {
        for c in &s.components {
            for p in &c.pins {
                assert_eq!(
                    p.location.x % (5 * 100_000),
                    0,
                    "{} pin {} x",
                    c.designator.text,
                    p.designator
                );
                assert_eq!(
                    p.location.y % (5 * 100_000),
                    0,
                    "{} pin {} y",
                    c.designator.text,
                    p.designator
                );
                assert_eq!(p.hot_end().y % (5 * 100_000), 0);
            }
        }
    }
    // R101: resistor turned 90 deg (horizontal); pin 1 ends at at + place((0, 3.81), 90) = (-3.81, 0) as seen
    let r = &conv.sheets[1].components[0];
    let p1 = r.pins.iter().find(|p| p.designator == "1").unwrap();
    assert_eq!(
        p1.hot_end(),
        Point::new(mm_to_coord(100.33 - 3.81), h - mm_to_coord(50.8))
    );
    assert_eq!(p1.orientation, 2); // the electrical end points left
    assert_eq!(r.orientation, 1);
    // R102 mirrored about the vertical axis at 0 deg: pin 1 still at the top
    let r2 = &conv.sheets[1].components[1];
    let q1 = r2.pins.iter().find(|p| p.designator == "1").unwrap();
    assert_eq!(
        q1.hot_end(),
        Point::new(mm_to_coord(120.65), h - mm_to_coord(50.8 - 3.81))
    );
    assert!(r2.mirrored);
    // labels
    let s1 = &conv.sheets[1];
    assert_eq!(
        s1.net_labels
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>(),
        // global scope (decision ii): global labels keep their name, local names carry the instance path
        vec!["CLK", "/Element1/L", "/Element1/RF"]
    );
    assert_eq!(s1.ports.len(), 1);
    assert_eq!(s1.ports[0].name, "/Element1/RF");
    assert_eq!(conv.settings.hierarchy_mode, 3);
    // the parent joins each instance through a net label of the same unique name at the sheet pin
    let root = &conv.sheets[0];
    assert_eq!(root.sheet_symbols[1].entries[0].name, "/Element2/RF");
    assert!(root.net_labels.iter().any(|l| l.text == "/Element2/RF"));
    // the power-port form keeps the drawn names and HierarchyMode 0
    let pp = convert_schematic(
        &k,
        &SchematicOptions {
            global_labels: metaclaw_kicad_altium::kicad_sch::GlobalLabels::PowerPorts,
            ..Default::default()
        },
        &mut SeededIds::new(1),
    )
    .unwrap();
    assert_eq!(pp.settings.hierarchy_mode, 0);
    assert_eq!(
        pp.sheets[1]
            .net_labels
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>(),
        vec!["/Element1/L"]
    );
    assert_eq!(pp.sheets[1].power_ports[0].text, "CLK");
    assert_eq!(pp.sheets[1].ports[0].name, "RF");
    assert_eq!(
        s1.ports[0].location.x + s1.ports[0].width,
        mm_to_coord(76.2)
    ); // left-pointing port ends at the label
    // sheet symbols point at the instance files with their entries
    let root = &conv.sheets[0];
    assert_eq!(root.sheet_symbols[1].file_name, "element_2.SchDoc");
    assert_eq!(root.sheet_symbols[0].entries[0].distance, mm_to_coord(3.81));
    assert_eq!(root.power_ports[0].text, "GND");
    assert_eq!(
        root.power_ports[0].location,
        Point::new(mm_to_coord(101.6), h - mm_to_coord(50.8))
    );
    // PCB links: HierarchyMode 3 compiles flat, so `\<component id>` (measured on the RX32 hub of 2026-11-15 (a removed design)); the hierarchical
    // modes use `\<sheet symbol id>\<component id>` (probe eco_ok)
    let link = &conv.links["/s2/r1"];
    assert_eq!(link.designator, "R201");
    let comp = &conv.sheets[2].components[0].unique_id;
    assert_eq!(link.unique_id, format!("\\{comp}"));
    let pp_link = &pp.links["/s2/r1"];
    let pp_sym2 = &pp.sheets[0].sheet_symbols[1].unique_id;
    let pp_comp = &pp.sheets[2].components[0].unique_id;
    assert_eq!(pp_link.unique_id, format!("\\{pp_sym2}\\{pp_comp}"));
    // writes, and the same input gives the same bytes
    let p = Project {
        variants: Default::default(),
        name: "rx".into(),
        settings: conv.settings.clone(),
        sheets: conv.sheets.clone(),
        board: None,
        board_unique_id: String::new(),
        extra: vec![],
    };
    let a = write_project(&p).unwrap();
    let conv2 =
        convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let p2 = Project {
        sheets: conv2.sheets,
        ..p
    };
    assert_eq!(write_project(&p2).unwrap().files, a.files);
}

#[test]
fn placement_transform_matches_kicad() {
    // KiCad: rotate counter-clockwise as seen, then mirror x (about the horizontal axis) / y (about the vertical)
    let close =
        |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12;
    assert!(close(place([1.0, 0.0], 90.0, ""), [0.0, 1.0]));
    assert!(close(place([1.0, 0.0], 90.0, "x"), [0.0, -1.0]));
    assert!(close(place([1.0, 0.0], 0.0, "y"), [-1.0, 0.0]));
    assert!(close(place([1.0, 2.0], 180.0, ""), [-1.0, -2.0]));
}

#[test]
fn stub_option_adds_zero_length_wires() {
    let mut k = kschematic();
    // a label exactly on R101's pin-1 end, no wire
    k.sheets[1].labels.push(KLabel {
        size: 1.27,
        kind: "local".into(),
        text: "TOUCH".into(),
        at: [100.33 - 3.81, 50.8],
        rotation: 0.0,
        shape: String::new(),
        net: String::new(),
    });
    // (the pin-number stubs of `clear_pin_numbers` off: this test is about the zero-length form)
    let base = SchematicOptions {
        clear_pin_numbers: false,
        ..Default::default()
    };
    let off = convert_schematic(&k, &base, &mut SeededIds::new(1)).unwrap();
    let on = convert_schematic(
        &k,
        &SchematicOptions {
            stub_unwired_labels: true,
            ..base.clone()
        },
        &mut SeededIds::new(1),
    )
    .unwrap();
    // CLK (global) and L touch R101's pin ends too: three labels on pin ends, three stubs
    assert_eq!(on.sheets[1].wires.len(), off.sheets[1].wires.len() + 3);
    assert!(
        on.sheets[1]
            .wires
            .iter()
            .all(|w| w.points[0] == w.points[1])
    );
}

#[test]
fn hidden_power_pins_and_common_units() {
    let mut k = kschematic();
    // R101 gets a hidden power input "VDD" (unit 0) at (0, 6.35)
    k.sheets[1].symbols[0].pins.push(KSymPin {
        name_size: 1.27,
        number_size: 1.27,
        number: "3".into(),
        name: "VDD".into(),
        unit: 0,
        at: [0.0, 6.35],
        angle: 270.0,
        length: 1.27,
        electrical: "power_in".into(),
        hidden: true,
        name_visible: true,
        number_visible: true,
    });
    let conv = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let r = &conv.sheets[1].components[0];
    let p3 = r.pins.iter().find(|p| p.designator == "3").unwrap();
    assert!(!p3.hidden, "drawn visible");
    assert_eq!(p3.owner_part, 1, "common pins belong to part 1");
    let pp = conv.sheets[1]
        .power_ports
        .iter()
        .find(|p| p.text == "VDD")
        .expect("power port of the pin name");
    assert_eq!(pp.location, p3.hot_end());
    // every pin and graphic is in a real part, so the sheet writes
    assert!(r.pins.iter().all(|p| p.owner_part >= 1));
    assert!(r.graphics.iter().all(|g| g.owner_part >= 1));
    write_sch_ascii(&conv.sheets[1]).unwrap();
    // and the writer refuses a pin outside the parts
    let mut s = conv.sheets[1].clone();
    s.components[0].pins[0].owner_part = 0;
    assert!(
        write_sch_ascii(&s)
            .unwrap_err()
            .reason
            .contains("not one of")
    );
}

#[test]
fn hostile_schematic_input_errors_or_warns_never_panics() {
    // empty schematic
    let r = convert_schematic(
        &KicadSchematic::default(),
        &SchematicOptions::default(),
        &mut SeededIds::new(1),
    );
    if let Ok(c) = &r {
        for s in &c.sheets {
            let _ = write_sch_ascii(s);
        }
    }
    // a label with the record separator, a non-Latin label, a zero-length wire, a one-point wire, a zero paper
    let mut k = kschematic();
    k.sheets[1].labels[1].text = "A|B".into();
    k.sheets[1].labels.push(KLabel {
        size: 1.27,
        kind: "local".into(),
        text: "信号".into(),
        at: [110.0, 50.8],
        rotation: 0.0,
        shape: String::new(),
        net: String::new(),
    });
    k.sheets[1].wires.push(vec![[10.16, 10.16], [10.16, 10.16]]);
    k.sheets[1].wires.push(vec![[12.7, 12.7]]);
    k.sheets[2].paper = [0.0, 0.0];
    match convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(2)) {
        Ok(c) => {
            for s in &c.sheets {
                match write_sch_ascii(s) {
                    Ok(o) => assert!(!o.bytes.is_empty()),
                    Err(e) => assert!(!e.object.is_empty(), "{e}"),
                }
            }
        }
        Err(e) => assert!(!e.object.is_empty(), "{e}"),
    }
}

// ------------------------------------------------------------------------------- RX32 board (2026-11-15)

/// Altium connects a port at both ends: a port as long as its name must not end on another connection point
/// (measured on the RX32 board: the element sheet's vertical VCTL port ended on a GND symbol and joined 32 VCTL nets
/// with GND). The port grows away from its connection point until its free end is clear.
#[test]
fn port_free_end_clears_other_connections() {
    let k = kschematic();
    let a = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let p0 = a.sheets[1].ports[0].clone();
    assert!(!p0.vertical);
    // the hierarchical label RF at (76.2, 40.64) turned 180: the port lies left of it, its free end is `location`
    let conn = Point::new(p0.location.x + p0.width, p0.location.y);
    let w_mm = p0.width as f64 / 10_000.0 * 0.0254;
    assert!(
        !a.warnings
            .iter()
            .any(|w| w.message.contains("ports made longer"))
    );
    // an unrelated label exactly on the free end
    let mut k2 = k.clone();
    k2.sheets[1].labels.push(KLabel {
        size: 1.27,
        kind: "local".into(),
        text: "OTHER".into(),
        at: [76.2 - w_mm, 40.64],
        rotation: 0.0,
        shape: String::new(),
        net: String::new(),
    });
    let b = convert_schematic(&k2, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let other = label_at(&b.sheets[1], "OTHER").location;
    assert_eq!(other, p0.location, "the label stands on the old free end");
    let p1 = &b.sheets[1].ports[0];
    assert_eq!(p1.width, p0.width + 500_000, "one 50 mil step");
    assert_eq!(Point::new(p1.location.x + p1.width, p1.location.y), conn);
    assert_ne!(p1.location, other);
    assert!(
        b.warnings
            .iter()
            .any(|w| w.message.contains("1 ports made longer"))
    );
}

// ------------------------------------------------------------------------------- sheet polish (2026-11-15)

/// The label "TOUCH" on R101's pin-1 end (the fixture's pins are 1.27 mm long with their number shown).
fn touch_schematic() -> KicadSchematic {
    let mut k = kschematic();
    k.sheets[1].labels.push(KLabel {
        size: 1.27,
        kind: "local".into(),
        text: "TOUCH".into(),
        at: [100.33 - 3.81, 50.8],
        rotation: 180.0,
        shape: String::new(),
        net: String::new(),
    });
    k
}

fn label_at<'a>(s: &'a Sheet, text: &str) -> &'a NetLabel {
    s.net_labels
        .iter()
        .find(|l| l.text.ends_with(text))
        .unwrap_or_else(|| panic!("no label {text}"))
}

#[test]
fn pin_number_stub_moves_a_label_clear_of_the_number() {
    // the fixture's global label CLK sits on R101's pin-1 end
    let k = kschematic();
    let off = convert_schematic(
        &k,
        &SchematicOptions {
            clear_pin_numbers: false,
            ..Default::default()
        },
        &mut SeededIds::new(1),
    )
    .unwrap();
    let on = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let end = label_at(&off.sheets[1], "CLK").location;
    let moved = label_at(&on.sheets[1], "CLK").location;
    // R101 is turned by 90 degrees: pin 1 leaves the body to the left; the label moves 50 mil further left
    assert_eq!(moved, Point::new(end.x - 500_000, end.y));
    assert!(
        on.sheets[1]
            .wires
            .iter()
            .any(|w| w.points == vec![end, moved])
    );
    assert!(
        on.warnings
            .iter()
            .any(|w| w.message.contains("moved out on a wire stub"))
    );
    // a connection point where the stub would end keeps the label on the pin end
    let mut k2 = k.clone();
    k2.sheets[1].labels.push(KLabel {
        size: 1.27,
        kind: "local".into(),
        text: "OTHER".into(),
        at: [100.33 - 3.81 - 1.27, 50.8],
        rotation: 0.0,
        shape: String::new(),
        net: String::new(),
    });
    let b = convert_schematic(&k2, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    assert_eq!(label_at(&b.sheets[1], "CLK").location, end);
    assert!(
        b.warnings
            .iter()
            .any(|w| w.message.contains("left on the pin end"))
    );
}

#[test]
fn fonts_follow_kicad_text_heights() {
    let mut k = touch_schematic();
    k.sheets[1].symbols[0].fields[0].size = 1.016;
    k.sheets[1].symbols[0].pins[0].number_size = 1.016;
    let c = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let s = &c.sheets[1];
    assert_eq!(s.fonts[0].name, "Verdana");
    assert_eq!(s.fonts[0].size, 9);
    let r101 = s
        .components
        .iter()
        .find(|c| c.designator.text == "R101")
        .unwrap();
    let small = r101.designator.font_id as usize;
    assert_eq!(s.fonts[small - 1].size, 7);
    // pin 1's number in its own font, both pins' text against the body
    assert_eq!(r101.pins[0].text.number_font as usize, small);
    assert_eq!(r101.pins[1].text.number_font, 0);
    assert!(r101.pins.iter().all(|p| p.text.at_body));
    // the local label carries the instance path: drawn in the small font
    assert_eq!(label_at(s, "TOUCH").font_id as usize, small);
    let text = String::from_utf8_lossy(&write_sch_ascii(s).unwrap().bytes).into_owned();
    assert!(text.contains("|FONTNAME1=Verdana"));
    assert!(text.contains(&format!(
        "|PinDesignator_PositionConglomerate=17|Designator_CustomFontID={small}"
    )));
    assert!(text.contains("|PinName_PositionConglomerate=1|"));
}

#[test]
fn not_fitted_and_no_bom_parts() {
    let mut k = kschematic();
    k.sheets[1].symbols[0].dnp = true;
    k.sheets[1].symbols[1].in_bom = false;
    let c = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let s = &c.sheets[1];
    let r101 = s
        .components
        .iter()
        .find(|c| c.designator.text == "R101")
        .unwrap();
    let r102 = s
        .components
        .iter()
        .find(|c| c.designator.text == "R102")
        .unwrap();
    let crosses = r101
        .graphics
        .iter()
        .filter(|g| matches!(g.graphic, Graphic::Line { color, .. } if color == DNP_CROSS_COLOR))
        .count();
    assert_eq!(crosses, 2);
    // the cross spans the body (KiCad's resistor, 80 x 200 mil, lying down here) widened by the 50 mil pins
    let spans: Vec<(i64, i64)> = r101
        .graphics
        .iter()
        .filter_map(|g| match g.graphic {
            Graphic::Line {
                start,
                end,
                color,
                line_width,
            } if color == DNP_CROSS_COLOR => {
                assert_eq!(line_width, DNP_CROSS_LINE_WIDTH);
                Some(((end.x - start.x).abs(), (end.y - start.y).abs()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(spans, vec![(3_000_000, 1_800_000); 2]);
    assert_eq!(r101.kind, ComponentKind::Standard);
    assert_eq!(r102.kind, ComponentKind::StandardNoBom);
    assert_eq!(c.not_fitted.len(), 1);
    assert_eq!(c.not_fitted[0].0, "R101");
    assert!(c.not_fitted[0].1.starts_with('\\'));
    let text = String::from_utf8_lossy(&write_sch_ascii(s).unwrap().bytes).into_owned();
    assert_eq!(text.matches("|COMPONENTKINDVERSION2=5").count(), 1);
    assert!(text.contains("|COLOR=255"));
    // the project variant
    let p = Project {
        name: "v".into(),
        settings: ProjectSettings::default(),
        sheets: vec![],
        board: None,
        board_unique_id: String::new(),
        extra: vec![],
        variants: vec![metaclaw_kicad_altium::project::Variant {
            unique_id: "VARIANTA".into(),
            description: "KiCad DNP".into(),
            not_fitted: c.not_fitted.clone(),
        }],
    };
    let prj = String::from_utf8_lossy(&write_prjpcb(&p).unwrap()).into_owned();
    assert!(prj.contains("[ProjectVariant1]\r\nUniqueId=VARIANTA\r\nDescription=KiCad DNP\r\n"));
    assert!(prj.contains(&format!(
        "Variation1=Designator=R101|UniqueId={}|Kind=1|AlternatePart=\r\n",
        c.not_fitted[0].1
    )));
    assert!(!prj.contains("[Electrical Rules Check]"));
}

#[test]
fn title_block_from_kicad() {
    let mut k = kschematic();
    k.sheets[1].page = "2".into();
    k.sheets[1].title_block = KTitleBlock {
        title: "Element (x8): a title long enough to need a smaller font in Altium's 3500 mil title block".into(),
        date: "2026-11-13".into(),
        rev: "0.1".into(),
        company: "MetaCapsule".into(),
        comments: vec![(1, "GENERATED".into())],
    };
    let c = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let s = &c.sheets[1];
    assert!(s.title_block);
    let get = |n: &str| s.parameters.iter().find(|p| p.0 == n).map(|p| p.1.as_str());
    assert_eq!(get("Title"), Some(k.sheets[1].title_block.title.as_str()));
    assert_eq!(get("Revision"), Some("0.1"));
    assert_eq!(get("SheetNumber"), Some("2"));
    assert_eq!(get("SheetTotal"), Some("3"));
    assert_eq!(get("DocumentNumber"), Some("/Element1/"));
    assert_eq!(get("Comment1"), Some("GENERATED"));
    let title = s
        .graphics
        .iter()
        .find_map(|g| match g {
            Graphic::Label {
                text,
                font_id,
                location,
                ..
            } if text == "=Title" => Some((*font_id, *location)),
            _ => None,
        })
        .unwrap();
    // inside the block (3500 x 800 mil at the lower right) and in a font that fits it
    assert!(title.1.x > s.width - TITLE_BLOCK_W && title.1.y < TITLE_BLOCK_H);
    let pt = s.fonts[title.0 as usize - 1].size;
    assert!(
        pt < 9 && text_width(k.sheets[1].title_block.title.chars().count(), pt) <= TITLE_BLOCK_W
    );
    let text = String::from_utf8_lossy(&write_sch_ascii(s).unwrap().bytes).into_owned();
    assert!(text.contains("|TITLEBLOCKON=T|"));
    // the Size cell: KiCad's A4 is Altium's default style (not written); A0 and A3 by their size, either way up
    assert_eq!(s.sheet_style, 0);
    assert!(!text.contains("SHEETSTYLE"));
    assert_eq!(altium_sheet_style([1189.0, 841.0]), 4);
    assert_eq!(altium_sheet_style([297.0, 420.0]), 1);
    assert_eq!(altium_sheet_style([279.4, 215.9]), 5);
    assert_eq!(altium_sheet_style([300.0, 200.0]), 0);
    assert_eq!(altium_sheet_style([f64::NAN, 0.0]), 0);
    let mut a0 = k.clone();
    a0.sheets[1].paper = [1189.0, 841.0];
    let c0 = convert_schematic(&a0, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let text0 =
        String::from_utf8_lossy(&write_sch_ascii(&c0.sheets[1]).unwrap().bytes).into_owned();
    assert!(
        text0.contains("|SHEETSTYLE=4|SYSTEMFONT=1|"),
        "A0 by its size"
    );
    assert!(
        text0.contains("|USECUSTOMSHEET=T|CUSTOMX=4685|CUSTOMY=3315|"),
        "KiCad's size kept"
    );
    assert!(text.contains("|ISHIDDEN=T|TEXT=0.1|NAME=Revision|READONLYSTATE=1"));
    // off: no block, no parameters
    let c = convert_schematic(
        &k,
        &SchematicOptions {
            title_block: false,
            ..Default::default()
        },
        &mut SeededIds::new(1),
    )
    .unwrap();
    assert!(!c.sheets[1].title_block && c.sheets[1].parameters.is_empty());
}

/// Hostile and edge inputs for the sheet polish (polish review, 2026-11-15): text heights that are zero, negative,
/// not a number or absurd; a label of 200 characters on a pin end and as a port; a part that is not fitted, out of
/// the BOM and off the board, with and without a body to cross out; a title block with the record separator. An
/// error that names its object or warnings as data, never a panic, and sheets Altium can read.
#[test]
fn hostile_polish_model_inputs() {
    let long = "L".repeat(200);
    for size in [0.0, -1.27, f64::NAN, 1e-9, 1e12, f64::INFINITY] {
        let mut k = touch_schematic();
        let sh = &mut k.sheets[1];
        sh.symbols[0].fields[0].size = size;
        sh.symbols[0].pins[0].number_size = size;
        sh.symbols[0].pins[1].name_size = size;
        sh.symbols[0].pins[1].name_visible = true;
        for l in &mut sh.labels {
            l.size = size;
        }
        sh.texts.push(KSchText {
            text: "note".into(),
            at: [20.0, 20.0],
            rotation: 0.0,
            box_size: None,
            size,
        });
        let c =
            convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
        for s in &c.sheets {
            assert!(
                s.fonts
                    .iter()
                    .all(|f| (1..=MAX_FONT_SIZE).contains(&f.size)),
                "size {size}: fonts {:?}",
                s.fonts
            );
            let o = write_sch_ascii(s).unwrap();
            assert!(!o.bytes.is_empty());
        }
    }
    // 200 characters: a local label on a pin end (it moves out on a stub, whole) and a hierarchical label (a port)
    let mut k = touch_schematic();
    let sh = &mut k.sheets[1];
    let n = sh.labels.len();
    sh.labels[n - 1].text = long.clone();
    sh.labels[2].text = long.clone();
    let c = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let s = &c.sheets[1];
    let l = label_at(s, &long);
    assert_eq!(l.text, format!("/Element1/{long}"));
    let port = s.ports.iter().find(|p| p.name.ends_with(&long)).unwrap();
    assert!(
        port.width >= mm_to_coord(1.27 * 200.0),
        "port as long as its name"
    );
    let text = String::from_utf8_lossy(&write_sch_ascii(s).unwrap().bytes).into_owned();
    assert!(text.contains(&format!("|TEXT=/Element1/{long}")));

    // not fitted, out of the BOM and off the board: crossed out, in the variant list, Altium's Graphical kind; a
    // part with no body graphics has nothing to cross out and is still listed
    let mut k = kschematic();
    for sym in &mut k.sheets[1].symbols {
        sym.dnp = true;
        sym.in_bom = false;
        sym.on_board = false;
    }
    k.sheets[1].symbols[1].body.clear();
    k.sheets[2].symbols[0].on_board = false;
    let c = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let s = &c.sheets[1];
    assert!(
        s.components
            .iter()
            .all(|c| c.kind == ComponentKind::Graphical)
    );
    assert_eq!(c.sheets[2].components[0].kind, ComponentKind::Mechanical);
    assert_eq!(c.sheets[2].components[1].kind, ComponentKind::Standard);
    let crossed = |c: &SchComponent| {
        c.graphics
            .iter()
            .filter(
                |g| matches!(g.graphic, Graphic::Line { color, .. } if color == DNP_CROSS_COLOR),
            )
            .count()
    };
    assert_eq!(crossed(&s.components[0]), 2);
    // nothing to cross out in the body: the cross goes over the pins
    assert_eq!(crossed(&s.components[1]), 2);
    assert_eq!(c.not_fitted.len(), 2);
    let w: Vec<&str> = c
        .warnings
        .iter()
        .filter(|w| w.message.contains("excluded from the board"))
        .map(|w| w.message.as_str())
        .collect();
    assert_eq!(w.len(), 1, "{:?}", c.warnings);
    assert!(
        w[0].starts_with("3 parts") && w[0].contains("R101, R102, R201"),
        "{}",
        w[0]
    );
    let text = String::from_utf8_lossy(&write_sch_ascii(s).unwrap().bytes).into_owned();
    assert_eq!(text.matches("|COMPONENTKIND=2").count(), 2);
    let text = String::from_utf8_lossy(&write_sch_ascii(&c.sheets[2]).unwrap().bytes).into_owned();
    assert_eq!(text.matches("|COMPONENTKIND=1").count(), 1);

    // a title block with the record separator, a line break and a text that starts like a special string
    let mut k = kschematic();
    k.sheets[0].title_block = KTitleBlock {
        title: "RX | board\nsecond line".into(),
        date: "=Date".into(),
        rev: "A|B".into(),
        company: "\u{4fe1}\u{53f7} GmbH".into(),
        comments: vec![(1, "a|b".into()), (-7, "minus".into()), (1, "twice".into())],
    };
    let c = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(1)).unwrap();
    let s = &c.sheets[0];
    let o = write_sch_ascii(s).unwrap();
    let text = String::from_utf8_lossy(&o.bytes).into_owned();
    assert!(
        text.contains("|TEXT=RX / board second line|NAME=Title|"),
        "the title, cleaned"
    );
    assert!(
        c.warnings
            .iter()
            .any(|w| w.message.contains("title block") && w.message.contains("replaced")),
        "{:?}",
        c.warnings
    );
    // parameter names are distinct and plain
    let names: Vec<&str> = s.parameters.iter().map(|p| p.0.as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len(), "{names:?}");
    assert!(
        names
            .iter()
            .all(|n| n.chars().all(|c| c.is_ascii_alphanumeric())),
        "{names:?}"
    );
}

/// Altium's Import Changes compares component kinds (RX32 board-v2, 2026-11-15: "Change Component Type (123)"):
/// net-tie footprints make their schematic parts net ties, parts out of the BOM make their board components
/// "Standard (No BOM)" / "Net Tie (No BOM)"; the sheet writes COMPONENTKIND 3 / 4, the board 4 / 5.
#[test]
fn component_kinds_agree_between_sheet_and_board() {
    let mut sheet = sheet_with(4);
    let mut board = small_board(2, 4);
    for (i, c) in board.components.iter_mut().enumerate() {
        c.designator = format!("U{i}");
    }
    let des: Vec<String> = sheet
        .components
        .iter()
        .map(|c| c.designator.text.clone())
        .collect();
    for (i, d) in des.iter().enumerate() {
        board.components[i].designator = d.clone();
    }
    // 0: standard both; 1: net tie on the board, in the BOM; 2: net tie, out of the BOM; 3: out of the BOM
    board.components[1].kind = 3;
    board.components[2].kind = 3;
    sheet.components[2].kind = ComponentKind::StandardNoBom;
    sheet.components[3].kind = ComponentKind::StandardNoBom;
    let mut sheets = vec![sheet];
    let (ns, nb) = align_component_kinds(&mut sheets, &mut board);
    assert_eq!((ns, nb), (2, 2));
    let k: Vec<ComponentKind> = sheets[0].components.iter().map(|c| c.kind).collect();
    assert_eq!(
        k,
        vec![
            ComponentKind::Standard,
            ComponentKind::NetTie,
            ComponentKind::NetTieNoBom,
            ComponentKind::StandardNoBom
        ]
    );
    let bk: Vec<u8> = board.components.iter().map(|c| c.kind).collect();
    assert_eq!(bk, vec![0, 3, 4, 5]);
    let text = String::from_utf8_lossy(&write_sch_ascii(&sheets[0]).unwrap().bytes).into_owned();
    assert_eq!(text.matches("|COMPONENTKIND=3").count(), 1);
    assert_eq!(text.matches("|COMPONENTKIND=4").count(), 1);
    let pcb = String::from_utf8_lossy(&write_pcb_ascii(&board).unwrap().bytes).into_owned();
    assert_eq!(pcb.matches("|COMPONENTKIND=5").count(), 1);
    assert_eq!(pcb.matches("|COMPONENTKIND=4").count(), 1);
    // a second pass changes nothing
    assert_eq!(align_component_kinds(&mut sheets, &mut board), (0, 0));
}

/// The schematic part's parameters other than Comment arrive on the board component as ParamItem records (RX32
/// board-v2, 2026-11-15: Altium's Import Changes proposed "Change Component Parameters (1426)" for Note / Near /
/// Side).
#[test]
fn schematic_parameters_reach_the_board() {
    let mut sheet = sheet_with(2);
    let mut board = small_board(2, 2);
    for (i, c) in board.components.iter_mut().enumerate() {
        c.designator = sheet.components[i].designator.text.clone();
    }
    let mut note = sheet.components[0].parameters[0].clone();
    note.name = "Note".into();
    note.text = "near U1".into();
    sheet.components[0].parameters.push(note);
    let sheets = vec![sheet];
    assert_eq!(copy_component_parameters(&sheets, &mut board), 1);
    assert_eq!(
        board.components[0].parameters,
        vec![("Note".to_string(), "near U1".to_string())]
    );
    assert!(board.components[1].parameters.is_empty());
    let pcb = String::from_utf8_lossy(&write_pcb_ascii(&board).unwrap().bytes).into_owned();
    assert_eq!(
        pcb.matches(
            "|RECORD=ParamItem|PRIMITIVEINDEX=Component#0|NAME=Note|VALUE=near U1|ISIMPORTED=TRUE"
        )
        .count(),
        1,
        "{}",
        &pcb[..pcb.len().min(400)]
    );
    assert_eq!(copy_component_parameters(&sheets, &mut board), 0);
}

/// Altium's Import Changes on the RX32 board-v2 (2026-11-15) proposed one component class (and room) per sheet:
/// per-sheet class generation is off unless asked for.
#[test]
fn prjpcb_class_generation_and_comparator() {
    let mut p = Project {
        variants: Default::default(),
        name: "rx".into(),
        settings: ProjectSettings::default(),
        sheets: vec![sheet_with(1)],
        board: Some(small_board(2, 1)),
        board_unique_id: "BOARDUID".into(),
        extra: vec![],
    };
    let text = |p: &Project| String::from_utf8(write_prjpcb(p).unwrap()[3..].to_vec()).unwrap();
    let t = text(&p);
    assert!(t.contains("ClassGenCCAutoEnabled=0\r\nClassGenCCAutoRoomEnabled=0\r\n"));
    assert!(!t.contains("[Difference Levels]"));
    p.settings.sheet_component_classes = true;
    let t = text(&p);
    assert!(t.contains("ClassGenCCAutoEnabled=1\r\nClassGenCCAutoRoomEnabled=1\r\n"));
}

/// ColdFire 5213 (`kit-dev-coldfire-xilinx_5213`, W21 export check): `VRH` is tied to `VCCA`, so KiCad resolves
/// both sheet pins and both child hierarchical labels to `/VCCA`. The global scope named the entries and ports by
/// that net: two `/VCCA` entries under one parent and two `/VCCA` child ports (Altium errors). Each connection
/// now keeps its own instance-path name on its entry and its port, paired one to one, and the shared net rides on
/// net labels of its KiCad name on both sides, so the net partition is unchanged.
fn coldfire_vcca_vrh() -> KicadSchematic {
    let mut root = ksheet("/", "/", "kit.kicad_sch");
    let pins = [
        ("VCCA", 3.81, "/VCCA"),
        ("VRH", 6.35, "/VCCA"),
        ("RF", 8.89, "/RF"),
    ];
    root.sheet_symbols.push(KSheetSymbol {
        at: [50.8, 25.4],
        size: [25.4, 12.7],
        name: "Mcu".into(),
        child_path: "/m/".into(),
        pins: pins
            .iter()
            .map(|(name, dy, net)| KSheetPin {
                name: (*name).into(),
                at: [50.8, 25.4 + dy],
                side: "left".into(),
                shape: "passive".into(),
                net: (*net).into(),
            })
            .collect(),
    });
    let mut child = ksheet("/m/", "/Mcu/", "mcu.kicad_sch");
    for (k, (name, _, net)) in pins.iter().enumerate() {
        let x = 101.6 + 12.7 * k as f64;
        let sym = ksym(&format!("R{}", k + 1), [x, 50.8], 0.0, "", &format!("r{k}"));
        // pin 1 of the unrotated resistor: library (0, 3.81), y up, so 3.81 mm above `at` on the sheet
        let top = [x, 50.8 - 3.81];
        child.symbols.push(sym);
        child.labels.push(KLabel {
            size: 1.27,
            kind: "hierarchical".into(),
            text: (*name).into(),
            at: top,
            rotation: 180.0,
            shape: "passive".into(),
            net: (*net).into(),
        });
    }
    KicadSchematic {
        schema: KICAD_SCH_SCHEMA.into(),
        project_name: "kit".into(),
        sheets: vec![root, child],
    }
}

#[test]
fn shared_net_sheet_pins_keep_distinct_paired_entries_and_ports() {
    let k = coldfire_vcca_vrh();
    let conv = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(7)).unwrap();
    let (root, child) = (&conv.sheets[0], &conv.sheets[1]);
    let mut entries: Vec<&str> = root.sheet_symbols[0]
        .entries
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    entries.sort();
    // distinct entries: the shared pair is named by instance path, the unshared pin keeps KiCad's net name
    assert_eq!(entries, vec!["/Mcu/VCCA", "/Mcu/VRH", "/RF"]);
    let mut ports: Vec<&str> = child.ports.iter().map(|p| p.name.as_str()).collect();
    ports.sort();
    // each entry pairs with exactly one child port of its name
    assert_eq!(ports, entries);
    // the shared net is carried by net labels of KiCad's name at both entries and both ports
    let count = |s: &metaclaw_kicad_altium::sch::Sheet, text: &str| {
        s.net_labels.iter().filter(|l| l.text == text).count()
    };
    assert_eq!(count(root, "/VCCA"), 2);
    assert_eq!(count(child, "/VCCA"), 2);
    assert_eq!(count(root, "/RF"), 1);
    assert_eq!(count(child, "/RF"), 1);
    assert_eq!(count(root, "/Mcu/VRH") + count(child, "/Mcu/VRH"), 0);
    // the hierarchical-port form is unchanged: entries and ports keep the drawn pin names
    let pp = convert_schematic(
        &k,
        &SchematicOptions {
            global_labels: GlobalLabels::PowerPorts,
            ..SchematicOptions::default()
        },
        &mut SeededIds::new(7),
    )
    .unwrap();
    let mut pp_entries: Vec<&str> = pp.sheets[0].sheet_symbols[0]
        .entries
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    pp_entries.sort();
    assert_eq!(pp_entries, vec!["RF", "VCCA", "VRH"]);
}

#[test]
fn shared_net_connections_are_found_on_both_sides_and_only_when_shared() {
    let k = coldfire_vcca_vrh();
    let shared = shared_net_connections(&k);
    let mut found: Vec<(usize, String)> = shared.into_iter().collect();
    found.sort();
    assert_eq!(found, vec![(1, "VCCA".to_string()), (1, "VRH".to_string())]);
    // a pin repeated under the same name is not a shared net
    let mut k = coldfire_vcca_vrh();
    k.sheets[0].sheet_symbols[0].pins[1].net = "/VRH".into();
    k.sheets[1].labels[1].net = "/VRH".into();
    assert!(shared_net_connections(&k).is_empty());
}

#[cfg(feature = "kicad-model")]
#[test]
fn shared_net_sheet_pins_keep_the_kicad_net_partition() {
    let k = coldfire_vcca_vrh();
    let implied = metaclaw_kicad_altium::adapter::implied_netlist(&k, &SchematicOptions::default());
    let net_of = |r: &str| {
        implied
            .nets
            .iter()
            .position(|n| n.pins.contains(&(r.to_string(), "1".to_string())))
            .unwrap()
    };
    // R1 (VCCA) and R2 (VRH) stay one net, R3 (RF) its own
    assert_eq!(net_of("R1"), net_of("R2"));
    assert_ne!(net_of("R1"), net_of("R3"));
    let vcca = &implied.nets[net_of("R1")];
    assert!(
        vcca.names.contains(&"/VCCA".to_string()),
        "{:?}",
        vcca.names
    );
}

/// interf_u / ColdFire (WEB-050, 2026-11-29): a KiCad bus label (`PC-DB[0..7]` on a bus, `QSPI_CS[0..3]` as a
/// hierarchical label and sheet pin) is an Altium bus net label, port and carrier label of that name. Altium lists
/// such a bus as a net with no pins (interf_u 175 Altium nets for KiCad's 173, ColdFire 283 for 278), and every
/// KiCad pin list still matched. Writing the bus names as plain text instead (tried 2026-11-29) left the child
/// sheet's buses unlabelled: Altium 24.7.2 then reported 27 "Duplicate nets" errors on ColdFire's `in_out_conn`
/// sheet (`Bus /AN[0..7]` against `Wire /AN0`, ...). The bus objects stay; a netlist comparison skips pinless
/// bus nets.
fn bus_schematic() -> KicadSchematic {
    let label = |kind: &str, text: &str, at: [f64; 2], rotation: f64, net: &str| KLabel {
        size: 1.27,
        kind: kind.into(),
        text: text.into(),
        at,
        rotation,
        shape: if kind == "hierarchical" {
            "bidirectional".into()
        } else {
            String::new()
        },
        net: net.into(),
    };
    let mut root = ksheet("/", "/", "bus.kicad_sch");
    for (k, member) in ["D0", "D1"].iter().enumerate() {
        let x = 50.8 + 12.7 * k as f64;
        root.symbols.push(ksym(
            &format!("R{}", k + 1),
            [x, 50.8],
            0.0,
            "",
            &format!("r{k}"),
        ));
        root.labels.push(label(
            "local",
            member,
            [x, 50.8 - 3.81],
            0.0,
            &format!("/{member}"),
        ));
    }
    root.buses.push(vec![[45.72, 38.1], [76.2, 38.1]]);
    root.labels
        .push(label("local", "D[0..1]", [50.8, 38.1], 0.0, ""));
    // a bracketed plain net name stays a net label
    root.labels
        .push(label("local", "A[3]", [63.5, 50.8 + 3.81], 0.0, "/A[3]"));
    root.sheet_symbols.push(KSheetSymbol {
        at: [101.6, 25.4],
        size: [25.4, 12.7],
        name: "Io".into(),
        child_path: "/io/".into(),
        pins: vec![KSheetPin {
            name: "D[0..1]".into(),
            at: [101.6, 29.21],
            side: "left".into(),
            shape: "bidirectional".into(),
            net: String::new(),
        }],
    });
    let mut child = ksheet("/io/", "/Io/", "io.kicad_sch");
    child
        .labels
        .push(label("hierarchical", "D[0..1]", [50.8, 50.8], 180.0, ""));
    KicadSchematic {
        schema: KICAD_SCH_SCHEMA.into(),
        project_name: "bus".into(),
        sheets: vec![root, child],
    }
}

#[test]
fn bus_labels_stay_altium_bus_labels_and_ports() {
    let k = bus_schematic();
    let conv = convert_schematic(&k, &SchematicOptions::default(), &mut SeededIds::new(3)).unwrap();
    let (root, child) = (&conv.sheets[0], &conv.sheets[1]);
    let texts: Vec<&str> = root.net_labels.iter().map(|l| l.text.as_str()).collect();
    for t in ["/D0", "/D1", "/A[3]"] {
        assert!(texts.contains(&t), "{texts:?}");
    }
    // the bus label on the bus, the bus entry, the child's bus port and its carrier label keep the bus name
    assert!(texts.iter().any(|t| t.ends_with("D[0..1]")), "{texts:?}");
    assert!(
        root.sheet_symbols[0]
            .entries
            .iter()
            .any(|e| e.name.ends_with("D[0..1]"))
    );
    assert!(child.ports.iter().any(|p| p.name.ends_with("D[0..1]")));
    assert!(child.net_labels.iter().any(|l| l.text.ends_with("D[0..1]")));
    assert_eq!(root.buses.len(), 1);
}

fn edge_board(edges: Vec<KEdge>, outer: Vec<[f64; 2]>) -> KicadBoard {
    let mut k = kboard();
    k.outline = vec![KPoly {
        outer,
        holes: vec![],
    }];
    k.outline_edges = edges;
    k
}

/// StickHub (WEB-050, 2026-11-29): the board outline was the chords of the model's arc tessellation, 68 Altium
/// vertices for pcbnew's 76 and 605.2663 for 605.2845 mm2. KiCad's own edges now give Altium arc vertices: a
/// convex corner and a concave notch, each with its centre and radius, the vertex on one end of the arc and the
/// next vertex on the other.
#[test]
fn outline_arcs_are_written_as_arc_vertices() {
    // 20 x 10 mm, upper-right corner rounded (r 2, convex), a half-circle notch (r 1, concave) cut into the bottom
    // edge; KiCad y down
    let e = |start: [f64; 2], mid: Option<[f64; 2]>| KEdge { start, mid };
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    let corner_mid = [18.0 + 2.0 * s2, 2.0 - 2.0 * s2];
    let edges = vec![
        e([0.0, 0.0], None),
        e([18.0, 0.0], Some(corner_mid)),
        e([20.0, 2.0], None),
        e([20.0, 10.0], None),
        e([11.0, 10.0], Some([10.0, 9.0])),
        e([9.0, 10.0], None),
        e([0.0, 10.0], None),
    ];
    // the tessellated ring holds the edge ends and points between them
    let mut ring: Vec<[f64; 2]> = edges.iter().map(|x| x.start).collect();
    ring.insert(2, corner_mid);
    ring.insert(6, [10.0, 9.0]);
    let out = convert_board(
        &edge_board(edges.clone(), ring.clone()),
        &BoardOptions::default(),
    )
    .unwrap();
    let vs = &out.board.outline;
    assert_eq!(vs.len(), 7, "{vs:?}");
    let arcs: Vec<&Vertex> = vs.iter().filter(|v| v.arc.is_some()).collect();
    assert_eq!(arcs.len(), 2);
    let tol = mm_to_coord(1e-5) as f64;
    for (i, v) in vs.iter().enumerate() {
        let Some(a) = &v.arc else { continue };
        let next = vs[(i + 1) % vs.len()].p;
        let at = |deg: f64| {
            let r = a.radius as f64;
            (
                a.center.x as f64 + r * deg.to_radians().cos(),
                a.center.y as f64 + r * deg.to_radians().sin(),
            )
        };
        let d = |p: (f64, f64), q: Point| (p.0 - q.x as f64).hypot(p.1 - q.y as f64);
        let (ps, pe) = (at(a.start_angle), at(a.end_angle));
        assert!(
            d(ps, v.p) < tol && d(pe, next) < tol || d(pe, v.p) < tol && d(ps, next) < tol,
            "{v:?} -> {next:?}"
        );
        let sweep = (a.end_angle - a.start_angle).rem_euclid(360.0);
        assert!(
            (sweep - 90.0).abs() < 1e-6 || (sweep - 180.0).abs() < 1e-6,
            "{sweep}"
        );
    }
    let radii: Vec<Coord> = arcs
        .iter()
        .map(|v| v.arc.as_ref().unwrap().radius)
        .collect();
    assert!(
        radii.contains(&mm_to_coord(2.0)) && radii.contains(&mm_to_coord(1.0)),
        "{radii:?}"
    );
    // the convex corner runs CCW from its vertex, the concave notch CW (vertex on the arc's end angle)
    let from_start = |v: &Vertex| {
        let a = v.arc.as_ref().unwrap();
        let r = a.radius as f64;
        let x = a.center.x as f64 + r * a.start_angle.to_radians().cos();
        let y = a.center.y as f64 + r * a.start_angle.to_radians().sin();
        (x - v.p.x as f64).hypot(y - v.p.y as f64) < tol
    };
    assert_ne!(from_start(arcs[0]), from_start(arcs[1]));
    // the written Board record carries them as KIND<i>=1 (7 vertices + the closing one)
    let text = String::from_utf8(write_pcb_ascii(&out.board).unwrap().bytes).unwrap();
    let board = text.lines().find(|l| l.contains("RECORD=Board")).unwrap();
    assert!(board.contains("|KIND7=0|") && !board.contains("|KIND8="));
    assert_eq!(
        (0..8)
            .filter(|i| board.contains(&format!("|KIND{i}=1|")))
            .count(),
        2
    );

    // edges that are not the largest polygon's ring are ignored: the chords are written
    let mut other = edges.clone();
    other[3].start = [30.0, 30.0];
    let out = convert_board(&edge_board(other, ring.clone()), &BoardOptions::default()).unwrap();
    assert!(out.board.outline.iter().all(|v| v.arc.is_none()));
    assert_eq!(out.board.outline.len(), ring.len());
    // no edges (the pcbnew JSON route): the chords, as before
    let out = convert_board(&edge_board(vec![], ring.clone()), &BoardOptions::default()).unwrap();
    assert_eq!(out.board.outline.len(), ring.len());
}
