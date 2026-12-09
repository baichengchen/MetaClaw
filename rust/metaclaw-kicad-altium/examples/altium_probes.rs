//! Small Altium projects that measure the open points of FORMAT_NOTES section 4 (run them with
//! scripts/altium_verify/altium_verify.py). Every file is written by this crate's writers.
//!
//! ```text
//! cargo run -p metaclaw-kicad-altium --example altium_probes -- <out-dir>
//! ```
//!
//! pour_a / pour_b / pour_c / pour_d .PcbDoc  poured polygon (region without NET / with NET), plain copper regions,
//!                                           unpoured control; region and keep-out holes; a board cut-out
//! keepout.PcbDoc                            keep-out restriction bits 8 and 16 against SMD and through-hole pads
//! multipart_a/_b/_c/                         a two-part component placed twice; hidden power pin (three forms)
//! scope_m<k>/                                net identifier scope (HierarchyMode k) with global / local labels, ports
//! contact/                                   labels and power ports touching pin ends without a wire
//! entry_a/, entry_b/                         sheet entry off the 100 mil step (two fraction forms)
//! eco_ok/, eco_bad/                          PCB SOURCEUNIQUEID links against the flattened schematic

use metaclaw_kicad_altium::kicad_sch::*;
use metaclaw_kicad_altium::pcb::*;
use metaclaw_kicad_altium::sch::*;
use metaclaw_kicad_altium::units::{Coord, Point, mm_to_coord, sch_units};
use metaclaw_kicad_altium::{Project, ProjectSettings, SeededIds, write_pcb_ascii, write_project};
use std::path::Path;

fn p(x: f64, y: f64) -> Point {
    // board probes: mm from the board origin at (1000 mil, 1000 mil)
    Point::new(10_000_000 + mm_to_coord(x), 10_000_000 + mm_to_coord(y))
}

fn rect(x1: f64, y1: f64, x2: f64, y2: f64) -> Vec<Vertex> {
    vec![p(x1, y1), p(x2, y1), p(x2, y2), p(x1, y2)]
        .into_iter()
        .map(|q| Vertex { p: q, arc: None })
        .collect()
}

fn rect_pts(x1: f64, y1: f64, x2: f64, y2: f64) -> Vec<Point> {
    vec![p(x1, y1), p(x2, y1), p(x2, y2), p(x1, y2)]
}

fn base_board(nets: &[&str]) -> Board {
    Board {
        origin: Point::new(10_000_000, 10_000_000),
        outline: rect(0.0, 0.0, 40.0, 30.0),
        stack: LayerStack {
            copper: vec![
                CopperLayer {
                    name: "F.Cu".into(),
                    thickness: mm_to_coord(0.035),
                },
                CopperLayer {
                    name: "B.Cu".into(),
                    thickness: mm_to_coord(0.035),
                },
            ],
            dielectrics: vec![Dielectric {
                kind: 0,
                thickness: mm_to_coord(1.5),
                dk: 4.5,
                material: "FR4".into(),
            }],
            top_surface: None,
            bottom_surface: None,
        },
        nets: nets
            .iter()
            .map(|n| Net {
                name: n.to_string(),
            })
            .collect(),
        drc_max_violations: Some(100_000),
        ..Default::default()
    }
}

fn smd(name: &str, x: f64, y: f64, net: &str, layer: Layer) -> Pad {
    Pad {
        name: name.into(),
        layer,
        position: p(x, y),
        rotation: 0.0,
        net: if net.is_empty() {
            None
        } else {
            Some(net.into())
        },
        size: PadSize {
            shape: PadShape::Rectangle,
            x: mm_to_coord(1.0),
            y: mm_to_coord(1.0),
        },
        stack: None,
        hole: None,
        mask: Expansion::Rule,
        paste: Expansion::Rule,
        custom: None,
    }
}

fn comp(des: &str, x: f64, y: f64, pads: Vec<Pad>) -> Component {
    Component {
        designator: des.into(),
        layer: Layer::Top,
        position: p(x, y),
        rotation: 0.0,
        pattern: "PROBE_2PAD".into(),
        comment: String::new(),
        name_on: true,
        comment_on: false,
        source: SourceLink {
            designator: des.into(),
            ..Default::default()
        },
        unique_id: None,
        height: 0,
        kind: 0,
        parameters: vec![],
        primitives: Primitives {
            pads,
            ..Default::default()
        },
    }
}

/// Two resistors whose GND pads are joined only by copper on TOP; SIG joined by a track.
fn pour_board(variant: char) -> Board {
    let mut b = base_board(&["GND", "SIG"]);
    b.components.push(comp(
        "R1",
        10.0,
        15.0,
        vec![
            smd("1", 10.0, 12.0, "GND", Layer::Top),
            smd("2", 10.0, 18.0, "SIG", Layer::Top),
        ],
    ));
    b.components.push(comp(
        "R2",
        30.0,
        15.0,
        vec![
            smd("1", 30.0, 12.0, "GND", Layer::Top),
            smd("2", 30.0, 18.0, "SIG", Layer::Top),
        ],
    ));
    b.free.tracks.push(Track {
        layer: Layer::Top,
        net: Some("SIG".into()),
        start: p(10.0, 18.0),
        end: p(30.0, 18.0),
        width: mm_to_coord(0.3),
        keepout: None,
    });
    // pour: 5..35 x 5..15 with a 4 x 2 mm void
    let pour = Shape {
        outer: rect(5.0, 5.0, 35.0, 15.0),
        holes: vec![rect_pts(18.0, 8.0, 22.0, 10.0)],
    };
    match variant {
        'a' | 'b' | 'd' => {
            b.polygons.push(Polygon {
                name: "GND_TOP".into(),
                layer: Layer::Top,
                net: Some("GND".into()),
                outline: rect(5.0, 5.0, 35.0, 15.0),
                pour_over: true,
                remove_dead: false,
                grid: 10_000,
                track_width: mm_to_coord(0.2),
                min_prim_length: 10_000,
                pour_index: 0,
                poured: if variant == 'd' {
                    vec![]
                } else {
                    vec![pour.clone()]
                },
            });
        }
        _ => b.free.regions.push(Region {
            layer: Layer::Top,
            net: Some("GND".into()),
            kind: RegionKind::Copper,
            shape: pour.clone(),
            keepout: None,
            name: "GND_plain".into(),
        }),
    }
    // free copper region with a hole on BOTTOM, a keep-out region with a hole, a board cut-out
    b.free.regions.push(Region {
        layer: Layer::Bottom,
        net: Some("GND".into()),
        kind: RegionKind::Copper,
        shape: Shape {
            outer: rect(5.0, 20.0, 15.0, 28.0),
            holes: vec![rect_pts(8.0, 22.0, 10.0, 24.0)],
        },
        keepout: None,
        name: "B_hole".into(),
    });
    b.free.regions.push(Region {
        layer: Layer::Bottom,
        net: None,
        kind: RegionKind::Copper,
        shape: Shape {
            outer: rect(20.0, 20.0, 28.0, 28.0),
            holes: vec![rect_pts(23.0, 23.0, 25.0, 25.0)],
        },
        keepout: Some(keepout::ALL),
        name: "KO_hole".into(),
    });
    b.cutouts.push(Shape {
        outer: rect(36.0, 26.0, 38.0, 28.0),
        holes: vec![],
    });
    b
}

/// Pads inside keep-outs with restriction bits 8 and 16.
fn keepout_board() -> Board {
    let mut b = base_board(&["A", "B", "C", "D"]);
    let th = |name: &str, x: f64, y: f64, net: &str| Pad {
        layer: Layer::MultiLayer,
        hole: Some(Hole {
            size: mm_to_coord(0.6),
            kind: HoleKind::Round,
            plated: true,
        }),
        size: PadSize {
            shape: PadShape::Round,
            x: mm_to_coord(1.2),
            y: mm_to_coord(1.2),
        },
        ..smd(name, x, y, net, Layer::MultiLayer)
    };
    b.components.push(comp(
        "U1",
        10.0,
        10.0,
        vec![smd("1", 10.0, 10.0, "A", Layer::Top)],
    ));
    b.components
        .push(comp("U2", 20.0, 10.0, vec![th("1", 20.0, 10.0, "B")]));
    b.components.push(comp(
        "U3",
        10.0,
        20.0,
        vec![smd("1", 10.0, 20.0, "C", Layer::Top)],
    ));
    b.components
        .push(comp("U4", 20.0, 20.0, vec![th("1", 20.0, 20.0, "D")]));
    for (x, y, bits, name) in [
        (10.0, 10.0, 8u8, "K8_smd"),
        (20.0, 10.0, 8, "K8_th"),
        (10.0, 20.0, 16, "K16_smd"),
        (20.0, 20.0, 16, "K16_th"),
    ] {
        b.free.regions.push(Region {
            layer: Layer::Top,
            net: None,
            kind: RegionKind::Copper,
            shape: Shape {
                outer: rect(x - 2.0, y - 2.0, x + 2.0, y + 2.0),
                holes: vec![],
            },
            keepout: Some(bits),
            name: name.into(),
        });
    }
    // a track inside K8_smd: bit 2 (tracks) is not set, so it must not be flagged
    b.free.tracks.push(Track {
        layer: Layer::Top,
        net: Some("A".into()),
        start: p(10.0, 10.0),
        end: p(11.5, 10.0),
        width: mm_to_coord(0.2),
        keepout: None,
    });
    b
}

// ------------------------------------------------------------------------------------------------- schematic

fn u(v: i64) -> Coord {
    sch_units(v)
}

fn pt(x: i64, y: i64) -> Point {
    Point::new(u(x), u(y))
}

fn sheet(file: &str, uid: &str) -> Sheet {
    Sheet {
        parameters: Default::default(),
        title_block: Default::default(),
        sheet_style: 0,
        file_name: file.into(),
        unique_id: uid.into(),
        width: u(1100),
        height: u(850),
        fonts: vec![Font {
            name: "Times New Roman".into(),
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
    }
}

/// Resistor with its body from (x, y) to (x + 20, y); pin 1 hot end at (x - 10, y), pin 2 at (x + 30, y).
fn res(des: &str, x: i64, y: i64, uid: &str) -> SchComponent {
    let pin = |n: &str, bx: i64, o: u8| Pin {
        text: Default::default(),
        owner_part: 1,
        location: pt(bx, y),
        length: u(10),
        orientation: o,
        name: n.into(),
        designator: n.into(),
        electrical: PinElectrical::Passive,
        name_visible: false,
        number_visible: true,
        hidden: false,
        hidden_net: None,
    };
    SchComponent {
        kind: Default::default(),
        lib_reference: "PROBE_R".into(),
        description: "probe resistor".into(),
        part_count: 1,
        current_part: 1,
        location: pt(x, y),
        orientation: 0,
        mirrored: false,
        unique_id: uid.into(),
        designator: Parameter {
            name: "Designator".into(),
            text: des.into(),
            location: pt(x, y + 6),
            hidden: false,
            orientation: 0,
            font_id: 1,
            justification: 0,
        },
        parameters: vec![Parameter {
            name: "Comment".into(),
            text: "1k".into(),
            location: pt(x, y - 8),
            hidden: false,
            orientation: 0,
            font_id: 1,
            justification: 0,
        }],
        footprint: Some(Footprint {
            model_name: "PROBE_2PAD".into(),
            description: "probe".into(),
        }),
        pins: vec![pin("1", x, 2), pin("2", x + 20, 0)],
        graphics: vec![PartGraphic {
            owner_part: 1,
            graphic: Graphic::Rectangle {
                corner1: pt(x, y - 4),
                corner2: pt(x + 20, y + 4),
                line_width: 1,
                solid: false,
            },
        }],
    }
}

fn wire(a: (i64, i64), b: (i64, i64)) -> Wire {
    Wire {
        points: vec![pt(a.0, a.1), pt(b.0, b.1)],
    }
}

fn label(x: i64, y: i64, t: &str) -> NetLabel {
    NetLabel {
        location: pt(x, y),
        text: t.into(),
        orientation: 0,
        justification: 0,
        font_id: 1,
    }
}

fn project(name: &str, mode: u8, sheets: Vec<Sheet>, board: Option<Board>) -> Project {
    Project {
        variants: Default::default(),
        name: name.into(),
        settings: ProjectSettings {
            hierarchy_mode: mode,
            ..Default::default()
        },
        sheets,
        board,
        board_unique_id: "PRBBOARD".into(),
        extra: vec![],
    }
}

/// Child sheet k: Rk1, Rk2; Rk1.1 on net label G, Rk1.2 and Rk2.2 on net label L, Rk2.1 on port P.
fn scope_child(k: i64, file: &str) -> Sheet {
    let mut s = sheet(file, &format!("PRBCHD{k}0"));
    s.components
        .push(res(&format!("R{k}1"), 300, 500, &format!("PRBR{k}100")));
    s.components
        .push(res(&format!("R{k}2"), 300, 400, &format!("PRBR{k}200")));
    s.wires.push(wire((250, 500), (290, 500)));
    s.net_labels.push(label(250, 500, "G"));
    s.wires.push(wire((330, 500), (370, 500)));
    s.net_labels.push(label(340, 500, "L"));
    s.wires.push(wire((330, 400), (370, 400)));
    s.net_labels.push(label(340, 400, "L"));
    s.wires.push(wire((240, 400), (290, 400)));
    s.ports.push(Port {
        location: pt(200, 400),
        name: "P".into(),
        width: u(40),
        io: PortIo::Bidirectional,
        unique_id: Some(format!("PRBPRT{k}0")),
        vertical: false,
    });
    s
}

fn scope_top(files: [&str; 2], sym_ids: [&str; 2]) -> Sheet {
    let mut s = sheet("top.SchDoc", "PRBTOP00");
    for (i, (f, id)) in files.iter().zip(sym_ids).enumerate() {
        let y = 600 - 200 * i as i64;
        s.sheet_symbols.push(SheetSymbol {
            location: pt(100, y),
            size_x: u(100),
            size_y: u(60),
            unique_id: id.into(),
            sheet_name: format!("Child{}", i + 1),
            file_name: f.to_string(),
            entries: vec![SheetEntry {
                side: Side::Right,
                distance: u(30),
                name: "P".into(),
                io: PortIo::Bidirectional,
            }],
        });
        // entry hot point: right edge (200, y - 30); wire to R0<i+1>.1 hot end at (290, y - 30)
        s.wires.push(wire((200, y - 30), (290, y - 30)));
        s.components.push(res(
            &format!("R0{}", i + 1),
            300,
            y - 30,
            &format!("PRBR0{}00", i + 1),
        ));
        s.no_ercs.push(pt(330, y - 30));
    }
    s.components.push(res("R03", 300, 200, "PRBR0300"));
    s.wires.push(wire((250, 200), (290, 200)));
    s.net_labels.push(label(250, 200, "G"));
    s.no_ercs.push(pt(330, 200));
    s
}

fn scope_project(mode: u8) -> Project {
    let files = ["child_1.SchDoc", "child_2.SchDoc"];
    let sheets = vec![
        scope_top(files, ["PRBSYM10", "PRBSYM20"]),
        scope_child(1, files[0]),
        scope_child(2, files[1]),
    ];
    project(&format!("scope_m{mode}"), mode, sheets, None)
}

fn multipart_project(variant: char) -> Project {
    // a: hidden pin with HIDDENNETNAME=VCC; b: hidden pin named VCC; c: visible pin 5 with a VCC power port on its end
    let mut s = sheet("multipart.SchDoc", "PRBMPT00");
    // U1: part 1 pins 1, 2 (left / right of a box at 400..440 x 480..520); part 2 pins 3, 4; hidden pin 5 (VCC)
    let pin = |n: &str, part: u32, bx: i64, by: i64, o: u8, hidden: bool| Pin {
        text: Default::default(),
        owner_part: part,
        location: pt(bx, by),
        length: u(10),
        orientation: o,
        name: if hidden && variant == 'b' {
            "VCC".to_string()
        } else {
            format!("P{n}")
        },
        designator: n.into(),
        electrical: if hidden {
            PinElectrical::Power
        } else {
            PinElectrical::Passive
        },
        name_visible: true,
        number_visible: true,
        hidden: hidden && variant != 'c',
        hidden_net: if hidden && variant == 'a' {
            Some("VCC".into())
        } else {
            None
        },
    };
    for (part, x, uid) in [(1u32, 400i64, "PRBU1A00"), (2, 700, "PRBU1B00")] {
        let dx = x - 400;
        let mut c = SchComponent {
            kind: Default::default(),
            lib_reference: "PROBE_DUAL".into(),
            description: "two-part probe".into(),
            part_count: 2,
            current_part: part,
            location: pt(x, 480),
            orientation: 0,
            mirrored: false,
            unique_id: uid.into(),
            designator: Parameter {
                name: "Designator".into(),
                text: "U1".into(),
                location: pt(x, 525),
                hidden: false,
                orientation: 0,
                font_id: 1,
                justification: 0,
            },
            parameters: vec![Parameter {
                name: "Comment".into(),
                text: "DUAL".into(),
                location: pt(x, 470),
                hidden: false,
                orientation: 0,
                font_id: 1,
                justification: 0,
            }],
            footprint: Some(Footprint {
                model_name: "PROBE_DUAL".into(),
                description: String::new(),
            }),
            pins: vec![],
            graphics: vec![],
        };
        // every placement carries the primitives of both parts, at this placement's position (Altium's form);
        // pin 5 belongs to part 1 (a pin with OWNERPARTID=-1 is not compiled, measured)
        c.pins.push(pin("1", 1, 400 + dx, 500, 2, false));
        c.pins.push(pin("2", 1, 440 + dx, 500, 0, false));
        c.pins.push(pin("3", 2, 400 + dx, 500, 2, false));
        c.pins.push(pin("4", 2, 440 + dx, 500, 0, false));
        c.pins.push(pin("5", 1, 420 + dx, 520, 1, true));
        for prt in [1, 2] {
            c.graphics.push(PartGraphic {
                owner_part: prt,
                graphic: Graphic::Rectangle {
                    corner1: pt(400 + dx, 480),
                    corner2: pt(440 + dx, 520),
                    line_width: 1,
                    solid: false,
                },
            });
        }
        s.components.push(c);
    }
    // R1.2 -> U1.1 (part A, hot end 390,500); R1.1 power port VCC
    s.components.push(res("R1", 250, 500, "PRBR1000"));
    s.wires.push(wire((280, 500), (390, 500)));
    s.wires.push(wire((200, 500), (240, 500)));
    s.power_ports.push(PowerPort {
        location: pt(200, 500),
        text: "VCC".into(),
        style: PowerStyle::Bar,
        orientation: 1,
        show_net_name: true,
    });
    // R2.2 -> U1.3 (part B, hot end 690,500); R2.1 power port GND
    s.components.push(res("R2", 550, 500, "PRBR2000"));
    s.wires.push(wire((580, 500), (690, 500)));
    s.wires.push(wire((500, 500), (540, 500)));
    s.power_ports.push(PowerPort {
        location: pt(500, 500),
        text: "GND".into(),
        style: PowerStyle::PowerGround,
        orientation: 3,
        show_net_name: true,
    });
    if variant == 'c' {
        s.power_ports.push(PowerPort {
            location: pt(420, 530),
            text: "VCC".into(),
            style: PowerStyle::Bar,
            orientation: 1,
            show_net_name: true,
        });
    }
    for q in [(450, 500), (750, 500)] {
        s.no_ercs.push(pt(q.0, q.1));
    }
    project(&format!("multipart_{variant}"), 0, vec![s], None)
}

fn contact_project() -> Project {
    let mut s = sheet("contact.SchDoc", "PRBCNT00");
    // N1: R1.1 label at the pin end, no wire; R2.1 label on a wire
    s.components.push(res("R1", 300, 600, "PRBC1000"));
    s.net_labels.push(label(290, 600, "N1"));
    s.components.push(res("R2", 300, 500, "PRBC2000"));
    s.wires.push(wire((250, 500), (290, 500)));
    s.net_labels.push(label(250, 500, "N1"));
    // PWR: R3.1 power port at the pin end, no wire; R4.1 power port on a wire
    s.components.push(res("R3", 300, 400, "PRBC3000"));
    s.power_ports.push(PowerPort {
        location: pt(290, 400),
        text: "PWR".into(),
        style: PowerStyle::Bar,
        orientation: 1,
        show_net_name: true,
    });
    s.components.push(res("R4", 300, 300, "PRBC4000"));
    s.wires.push(wire((250, 300), (290, 300)));
    s.power_ports.push(PowerPort {
        location: pt(250, 300),
        text: "PWR".into(),
        style: PowerStyle::Bar,
        orientation: 1,
        show_net_name: true,
    });
    for y in [600, 500, 400, 300] {
        s.no_ercs.push(pt(330, y));
    }
    project("contact", 0, vec![s], None)
}

/// Sheet entry 250 mil below the symbol top (off the 100 mil step); `frac` is the fraction text written.
fn entry_project(name: &str) -> Project {
    let mut top = sheet("top.SchDoc", "PRBETOP0");
    top.sheet_symbols.push(SheetSymbol {
        location: pt(300, 600),
        size_x: u(100),
        size_y: u(60),
        unique_id: "PRBESYM0".into(),
        sheet_name: "E".into(),
        file_name: "child_e.SchDoc".into(),
        entries: vec![SheetEntry {
            side: Side::Left,
            distance: u(25),
            name: "E".into(),
            io: PortIo::Bidirectional,
        }],
    });
    // entry hot point (300, 575); wire to R1.2 hot end at (250, 575)
    top.components.push(res("R1", 200, 575, "PRBE1000"));
    top.wires.push(wire((230, 575), (300, 575)));
    top.no_ercs.push(pt(190, 575));
    let mut child = sheet("child_e.SchDoc", "PRBECHD0");
    child.components.push(res("R2", 300, 500, "PRBE2000"));
    child.ports.push(Port {
        location: pt(200, 500),
        name: "E".into(),
        width: u(40),
        io: PortIo::Bidirectional,
        unique_id: Some("PRBEPRT0".into()),
        vertical: false,
    });
    child.wires.push(wire((240, 500), (290, 500)));
    child.no_ercs.push(pt(330, 500));
    project(name, 0, vec![top, child], None)
}

/// scope_m<mode> plus a board whose components link to the flattened schematic.
fn eco_project(name: &str, mode: u8, break_one: bool) -> Project {
    let mut prj = scope_project(mode);
    prj.name = name.into();
    let mut b = base_board(&[]);
    let links: Vec<(&str, &str, &str)> = vec![
        ("R01", "\\PRBR0100", "top"),
        ("R02", "\\PRBR0200", "top"),
        ("R03", "\\PRBR0300", "top"),
        ("R11", "\\PRBSYM10\\PRBR1100", "top\\Child1"),
        ("R12", "\\PRBSYM10\\PRBR1200", "top\\Child1"),
        ("R21", "\\PRBSYM20\\PRBR2100", "top\\Child2"),
        ("R22", "\\PRBSYM20\\PRBR2200", "top\\Child2"),
    ];
    for (i, (des, uid, path)) in links.iter().enumerate() {
        let x = 5.0 + 4.0 * i as f64;
        let mut c = comp(
            des,
            x,
            10.0,
            vec![
                smd("1", x, 9.0, "", Layer::Top),
                smd("2", x, 11.0, "", Layer::Top),
            ],
        );
        c.source = SourceLink {
            designator: des.to_string(),
            unique_id: if break_one && *des == "R12" {
                "\\PRBSYM10\\WRONGID0".into()
            } else {
                uid.to_string()
            },
            hierarchical_path: path.to_string(),
            lib_reference: "PROBE_R".into(),
            ..Default::default()
        };
        b.components.push(c);
    }
    prj.board = Some(b);
    prj
}

fn write_files(dir: &Path, files: &[(String, Vec<u8>)]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    for (n, bytes) in files {
        std::fs::write(dir.join(n), bytes)?;
    }
    Ok(())
}

// ------------------------------------------------------------------- KiCad schematic through the converter

/// KiCad's resistor (pins at (0, +-3.81) mm, pointing into the body), placed turned 90 degrees.
fn kres(reference: &str, at: [f64; 2], uuid: &str) -> KSymbol {
    let pin = |n: &str, y: f64, angle: f64| KSymPin {
        name_size: 1.27,
        number_size: 1.27,
        number: n.into(),
        name: "~".into(),
        unit: 0,
        at: [0.0, y],
        angle,
        length: 1.27,
        electrical: "passive".into(),
        hidden: false,
        name_visible: false,
        number_visible: true,
    };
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
        rotation: 90.0,
        mirror: String::new(),
        fields: vec![],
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
        pins: vec![pin("1", 3.81, 270.0), pin("2", -3.81, 90.0)],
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

fn klabel(kind: &str, text: &str, at: [f64; 2], rotation: f64) -> KLabel {
    KLabel {
        size: 1.27,
        kind: kind.into(),
        text: text.into(),
        at,
        rotation,
        shape: "bidirectional".into(),
        net: String::new(),
    }
}

/// The scope probe as a flattened KiCad schematic (element.kicad_sch used twice) converted by the crate.
/// KiCad's netlist: G = R11.1 R21.1 R03.1; /Element1/L = R11.2 R12.2; /Element2/L = R21.2 R22.2;
/// R01.1 R12.1 (sheet pin P of Element1); R02.1 R22.1 (Element2).
fn kicad_scope(gl: GlobalLabels) -> Result<Project, Box<dyn std::error::Error>> {
    let mut root = ksheet("/", "/", "kscope.kicad_sch");
    for (k, uid) in [(1, "s1"), (2, "s2")] {
        let y = 25.4 * k as f64 + 3.81;
        root.sheet_symbols.push(KSheetSymbol {
            at: [50.8, 25.4 * k as f64],
            size: [25.4, 12.7],
            name: format!("Element{k}"),
            child_path: format!("/{uid}/"),
            pins: vec![KSheetPin {
                name: "P".into(),
                at: [76.2, y],
                side: "right".into(),
                shape: "bidirectional".into(),
                net: String::new(),
            }],
        });
        root.symbols
            .push(kres(&format!("R0{k}"), [100.33, y], &format!("r0{k}")));
        root.wires.push(vec![[76.2, y], [96.52, y]]);
        root.no_connects.push([104.14, y]);
    }
    root.symbols.push(kres("R03", [100.33, 88.9], "r03"));
    root.labels
        .push(klabel("global", "G", [91.44, 88.9], 180.0));
    root.wires.push(vec![[91.44, 88.9], [96.52, 88.9]]);
    root.no_connects.push([104.14, 88.9]);
    let mut sheets = vec![root];
    for (k, uid) in [(1, "s1"), (2, "s2")] {
        let mut s = ksheet(
            &format!("/{uid}/"),
            &format!("/Element{k}/"),
            "element.kicad_sch",
        );
        s.symbols
            .push(kres(&format!("R{k}1"), [100.33, 50.8], "ra"));
        s.symbols
            .push(kres(&format!("R{k}2"), [100.33, 63.5], "rb"));
        s.labels.push(klabel("global", "G", [91.44, 50.8], 180.0));
        s.wires.push(vec![[91.44, 50.8], [96.52, 50.8]]);
        for y in [50.8, 63.5] {
            s.labels.push(klabel("local", "L", [109.22, y], 0.0));
            s.wires.push(vec![[104.14, y], [109.22, y]]);
        }
        s.labels
            .push(klabel("hierarchical", "P", [88.9, 63.5], 180.0));
        s.wires.push(vec![[88.9, 63.5], [96.52, 63.5]]);
        sheets.push(s);
    }
    let k = KicadSchematic {
        schema: KICAD_SCH_SCHEMA.into(),
        project_name: "kscope".into(),
        sheets,
    };
    let conv = convert_schematic(
        &k,
        &SchematicOptions {
            global_labels: gl,
            ..Default::default()
        },
        &mut SeededIds::new(9),
    )?;
    let name = match gl {
        GlobalLabels::GlobalNetLabels => "kscope_netlabels",
        GlobalLabels::PowerPorts => "kscope_powerports",
    };
    Ok(Project {
        variants: Default::default(),
        name: name.into(),
        settings: conv.settings,
        sheets: conv.sheets,
        board: None,
        board_unique_id: String::new(),
        extra: vec![],
    })
}

/// Rounded-rectangle pads with corner 10 / 25 / 50 / 100 %.
fn rrect_board() -> Board {
    let mut b = base_board(&["A"]);
    let pads = [10u8, 25, 50, 100]
        .iter()
        .enumerate()
        .map(|(i, pct)| Pad {
            size: PadSize {
                shape: PadShape::RoundedRectangle { corner_pct: *pct },
                x: mm_to_coord(2.0),
                y: mm_to_coord(1.0),
            },
            ..smd(
                &format!("{}", i + 1),
                5.0 + 5.0 * i as f64,
                10.0,
                "A",
                Layer::Top,
            )
        })
        .collect();
    b.components.push(comp("U1", 12.0, 10.0, pads));
    b
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .ok_or("usage: altium_probes <out-dir>")?;
    let out = Path::new(&out);
    std::fs::create_dir_all(out)?;
    for v in ['a', 'b', 'c', 'd'] {
        let mut b = pour_board(v);
        let o = write_pcb_ascii(&b)?;
        let mut bytes = o.bytes;
        if v == 'a' {
            // Altium's own poured-region form carries no NET (it inherits the polygon's): drop the writer's NET
            let t = String::from_utf8_lossy(&bytes).to_string();
            let t: String = t
                .lines()
                .map(|l| {
                    if l.starts_with("RECORD=Region|POLYGON=") {
                        l.replacen("|NET=0", "", 1)
                    } else {
                        l.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            bytes = format!("{t}\n").into_bytes();
        }
        std::fs::write(out.join(format!("pour_{v}.PcbDoc")), bytes)?;
        b.polygons.clear();
    }
    std::fs::write(
        out.join("keepout.PcbDoc"),
        write_pcb_ascii(&keepout_board())?.bytes,
    )?;
    for v in ['a', 'b', 'c'] {
        write_files(
            &out.join(format!("multipart_{v}")),
            &write_project(&multipart_project(v))?.files,
        )?;
    }
    for m in 0..=4 {
        write_files(
            &out.join(format!("scope_m{m}")),
            &write_project(&scope_project(m))?.files,
        )?;
    }
    write_files(
        &out.join("contact"),
        &write_project(&contact_project())?.files,
    )?;
    for (name, frac) in [("entry_a", None), ("entry_b", Some("50000"))] {
        let o = write_project(&entry_project(name))?;
        let mut files = o.files;
        if let Some(fr) = frac {
            for (n, bytes) in &mut files {
                if n == "top.SchDoc" {
                    let t = String::from_utf8_lossy(bytes).replace(
                        "DISTANCEFROMTOP_FRAC1=500000",
                        &format!("DISTANCEFROMTOP_FRAC1={fr}"),
                    );
                    *bytes = t.into_bytes();
                }
            }
        }
        write_files(&out.join(name), &files)?;
    }
    write_files(
        &out.join("eco_ok"),
        &write_project(&eco_project("eco_ok", 0, false))?.files,
    )?;
    write_files(
        &out.join("eco_bad"),
        &write_project(&eco_project("eco_bad", 0, true))?.files,
    )?;
    // rrect_a: the writer's form (Altium's field order); rrect_b: the older form (override flag after the
    // top / bottom fields, no mid-layer fields)
    let a = String::from_utf8(write_pcb_ascii(&rrect_board())?.bytes)?;
    std::fs::write(out.join("rrect_a.PcbDoc"), &a)?;
    let b: String = a
        .lines()
        .map(|l| {
            if !l.starts_with("|RECORD=Pad") {
                return l.to_string();
            }
            let fields: Vec<&str> = l
                .split('|')
                .filter(|f| !f.starts_with("MIDLAYER") && *f != "OVERRIDEWITHV6_6SHAPES=TRUE")
                .collect();
            format!("{}|OVERRIDEWITHV6_6SHAPES=TRUE", fields.join("|"))
        })
        .collect::<Vec<_>>()
        .join(
            "
",
        );
    std::fs::write(
        out.join("rrect_b.PcbDoc"),
        format!(
            "{b}
"
        ),
    )?;
    for gl in [GlobalLabels::GlobalNetLabels, GlobalLabels::PowerPorts] {
        let p = kicad_scope(gl)?;
        write_files(&out.join(&p.name), &write_project(&p)?.files)?;
    }
    println!("wrote {}", out.display());
    Ok(())
}
