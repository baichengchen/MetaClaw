//! The small fixtures that ship with the crate: a hand-written KiCad 9 board with every pad shape, a
//! footprint keep-out zone, blind, buried and micro vias, an arc track, a pour with a hole, a board outline
//! with an arc and two cut-outs, a dimension and a group; a pcbnew-saved KiCad 10 board; the project
//! rules of the neutral boards' projects (KiCad's demos, read in place).

mod common;

use metaclaw_kicad::parse;
use metaclaw_kicad_pcb::*;

fn load(name: &str) -> (metaclaw_kicad::Document, Board) {
    let doc = parse(common::read(&common::fixtures().join(name))).unwrap();
    let b = Board::build(&doc).unwrap();
    (doc, b)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

#[test]
fn synthetic_board_model() {
    let (doc, b) = load("synthetic_v9.kicad_pcb");
    assert_eq!(b.version, Some(20241229));
    assert_eq!(b.thickness, Some(1.2));
    assert_eq!(b.title_block.title.as_deref(), Some("Synthetic board"));
    assert_eq!(b.title_block.comments.len(), 1);
    // Layers: copper ordered by stack, user names kept.
    let names: Vec<&str> = b.layers.copper.iter().map(|&l| b.layers.name(l)).collect();
    assert_eq!(names, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]);
    let in1 = b.layers.info(b.layers.get("In1.Cu").unwrap());
    assert_eq!(
        (in1.kind.as_str(), in1.user_name.as_deref(), in1.ordinal),
        ("power", Some("GND plane"), 4)
    );
    assert_eq!(b.layers.get("GND plane"), b.layers.get("In1.Cu"));
    // No stackup in the file: one is assumed from the 1.2 mm thickness.
    assert!(b.stackup.assumed);
    let (z0, z1) = b.stackup.laminate_z();
    assert!(close(z1 - z0, 1.2));
    // Setup.
    assert_eq!(b.setup.pad_to_mask_clearance, Some(0.05));
    assert_eq!(b.setup.tenting, Some((true, true)));
    assert_eq!(b.setup.aux_axis_origin, Some(Pt::new(10.0, 10.0)));
    // Nets of the KiCad 9 table.
    assert_eq!(b.nets.len(), 4);
    assert_eq!(b.net(b.net_by_name("GND").unwrap()).code, Some(1));
    // Footprints.
    let u1 = &b.footprints[0];
    assert_eq!(
        (u1.reference.as_str(), u1.value.as_str(), u1.side),
        ("U1", "SHAPES", Side::Front)
    );
    assert_eq!(u1.properties.len(), 3);
    assert!(
        u1.properties[2].text.is_none(),
        "a property without a layer is not a text"
    );
    assert_eq!(
        u1.path.as_deref(),
        Some("/aaaaaaaa-0000-0000-0000-000000000001")
    );
    assert_eq!(u1.sheetfile.as_deref(), Some("synthetic.kicad_sch"));
    assert_eq!(u1.attributes.kind.as_deref(), Some("smd"));
    assert!(u1.attributes.exclude_from_bom && !u1.attributes.dnp);
    assert_eq!(u1.models.len(), 1);
    let m = &u1.models[0];
    assert_eq!(
        (m.offset, m.scale, m.rotate),
        ([0.1, 0.2, 0.3], [1.0, 1.0, 2.0], [0.0, 0.0, 90.0])
    );
    let r1 = &b.footprints[1];
    assert!(r1.locked);
    assert_eq!(r1.side, Side::Back);
    // Pads: local and board positions (U1 is turned by 90 degrees).
    let pads = &b.pads[u1.pads.start as usize..u1.pads.end as usize];
    assert_eq!(pads.len(), 6);
    assert_eq!(pads[0].local, Pt::new(-2.0, -1.0));
    assert!(pads[0].pos.dist(Pt::new(19.0, 22.0)) < 1e-12);
    assert_eq!(pads[0].pinfunction.as_deref(), Some("IN"));
    assert_eq!(pads[0].solder_mask_margin, Some(0.02));
    assert_eq!((pads[1].chamfer, pads[1].chamfer_ratio), (9, Some(0.2)));
    assert_eq!(
        (pads[2].shape, pads[2].rect_delta),
        (PadShape::Trapezoid, Some((0.0, 0.3)))
    );
    assert_eq!(
        (
            pads[3].shape,
            pads[3].anchor.as_deref(),
            pads[3].primitives.len()
        ),
        (PadShape::Custom, Some("circle"), 2)
    );
    assert_eq!(pads[3].zone_connect, Some(2));
    let d = pads[4].drill.unwrap();
    assert!(d.oval && close(d.width, 0.6) && close(d.height, 1.2));
    assert_eq!(pads[4].offset, Pt::new(0.1, 0.0));
    assert_eq!(pads[4].layers.len(), 6, "*.Cu (4 layers) and *.Mask");
    assert_eq!((pads[5].kind, pads[5].net), (PadKind::NpThruHole, 0));
    // The pad outlines have the right areas.
    let area = |p: &Pad| match pad_outline(p, 1e-4) {
        PadOutline::Circle { radius, .. } => std::f64::consts::PI * radius * radius,
        PadOutline::Areas(a) => a.iter().map(Area::area).sum(),
    };
    assert!(
        (area(&pads[1]) - (0.6 - 2.0 * 0.12 * 0.12 / 2.0)).abs() < 1e-9,
        "{}",
        area(&pads[1])
    );
    assert!((area(&pads[2]) - 1.0).abs() < 1e-9);
    // Footprint keep-out zone (board coordinates in the file).
    let fz = &b.zones[u1.zones[0] as usize];
    assert_eq!(fz.owner, Some(0));
    assert_eq!(
        fz.keepout,
        Some(Keepout {
            tracks: true,
            vias: true,
            pads: false,
            copperpour: true,
            footprints: false
        })
    );
    assert_eq!(fz.bbox.min, Pt::new(19.0, 21.0));
    // Tracks and vias.
    assert_eq!(b.tracks.len(), 3);
    assert!(b.tracks[1].mid.is_some() && b.tracks[2].locked);
    let kinds: Vec<ViaKind> = b.vias.iter().map(|v| v.kind).collect();
    assert_eq!(
        kinds,
        [
            ViaKind::Through,
            ViaKind::Blind,
            ViaKind::Buried,
            ViaKind::Micro
        ]
    );
    assert_eq!(b.vias[0].span.len(), 4);
    assert_eq!(b.vias[2].span.len(), 2);
    // The pour: outline and hole, one fill decoded on demand.
    let pour = b.zones.iter().find(|z| z.owner.is_none()).unwrap();
    assert_eq!(
        (pour.priority, pour.polygons.len(), pour.fills.len()),
        (1, 2, 1)
    );
    assert_eq!(pour.connect_pads.as_deref(), Some("yes"));
    assert_eq!(pour.connect_clearance, Some(0.3));
    assert!(pour.fill.filled && pour.fill.island_removal_mode == Some(1));
    assert_eq!(b.fill_points(&doc, &pour.fills[0]).len(), 12);
    // Outline: four lines and an arc around two cut-outs.
    let o = &b.outline;
    assert_eq!(
        (o.polygons.len(), o.polygons[0].holes.len(), o.open.len()),
        (1, 2, 0)
    );
    let want = 600.0 + std::f64::consts::PI * 25.0 / 2.0 - std::f64::consts::PI - 8.0;
    // Arcs are tessellated with 5 um chords: the area moves by at most that times the curved length.
    let curved = std::f64::consts::PI * 5.0 + 2.0 * std::f64::consts::PI;
    assert!(
        (o.area() - want).abs() < ARC_TOLERANCE * curved,
        "{} vs {want}",
        o.area()
    );
    assert!(
        o.contains(Pt::new(35.0, 33.0))
            && !o.contains(Pt::new(15.0, 15.0))
            && !o.contains(Pt::new(36.0, 13.0))
    );
    // Graphics, texts, dimension, group.
    let c = b.counts();
    assert_eq!(
        (
            c.graphics,
            c.board_graphics,
            c.texts,
            c.board_texts,
            c.dimensions,
            c.groups
        ),
        (14, 8, 6, 1, 1, 1)
    );
    let copper_poly = b.graphics.iter().find(|g| g.head == "gr_poly").unwrap();
    assert!(copper_poly.fill && b.net(copper_poly.net).name == "GND");
    let value = &b.texts[u1.properties[1].text.unwrap() as usize];
    assert!(value.hidden);
    assert_eq!(b.dimensions[0].text.as_deref(), Some("30.0000 mm"));
    assert_eq!(
        b.groups[0].items,
        [
            ItemRef {
                kind: ItemKind::Via,
                index: 0
            },
            ItemRef {
                kind: ItemKind::Via,
                index: 1
            }
        ]
    );
    // Keys are the uuids.
    assert_eq!(
        b.find_key("44444444-0000-0000-0000-000000000003"),
        Some(ItemRef {
            kind: ItemKind::Track,
            index: 2
        })
    );
    assert_eq!(
        b.node_of(ItemRef {
            kind: ItemKind::Track,
            index: 2
        }),
        b.tracks[2].node
    );
    assert_eq!(doc.head(b.tracks[2].node), Some("segment"));
}

#[test]
fn synthetic_board_render_and_scene() {
    let (doc, b) = load("synthetic_v9.kicad_pcb");
    let g = RenderGeometry::build(&b, &doc);
    let fcu = &g.layers[b.layers.get("F.Cu").unwrap() as usize];
    // Two segment pieces at least (the arc is tessellated), all with track items.
    assert!(fcu.segment_items.len() > 2);
    assert_eq!(fcu.segments.len(), fcu.segment_items.len() * 5);
    // The ${REFERENCE} text is drawn with the footprint's reference; the hidden Value is not drawn.
    let fab = &g.layers[b.layers.get("F.Fab").unwrap() as usize];
    assert!(fab.texts.iter().any(|t| t.text == "U1"));
    assert!(!fab.texts.iter().any(|t| t.text == "SHAPES"));
    // Drills: 4 vias, the oval pad (plated) and the unplated hole.
    assert_eq!(g.drills.items.len(), 6);
    assert_eq!(g.drills.plated.iter().filter(|&&p| p == 0).count(), 1);
    let bcu = &g.layers[b.layers.get("B.Cu").unwrap() as usize];
    assert!(bcu.zones.triangle_count() > 0);
    // The outline: outer ring and two holes.
    assert_eq!(g.outline.len(), 3);
    assert_eq!(g.outline.starts.len(), 4);
    // Without fills: no zone triangles, the rest unchanged.
    let nf = RenderGeometry::build_with(&b, &doc, &RenderOptions { zone_fills: false });
    assert_eq!(
        nf.layers
            .iter()
            .map(|l| l.zones.triangle_count())
            .sum::<usize>(),
        0
    );
    assert_eq!(nf.stats.segments, g.stats.segments);
    let s = Scene3d::build(&b);
    assert_eq!(s.copper.len(), 4);
    assert_eq!(s.drills.len(), 6);
    let blind = s
        .drills
        .iter()
        .find(|d| d.at == Pt::new(32.0, 18.0))
        .unwrap();
    let (f_top, in1_bottom) = (s.copper[0].z_top, s.copper[1].z_bottom);
    assert!(close(blind.z_top, f_top) && close(blind.z_bottom, in1_bottom));
    assert_eq!(s.bodies.len(), 2);
    assert!(s.bodies.iter().all(|x| x.source == BodySource::Fab));
    let r1 = s.bodies.iter().find(|x| x.footprint == 1).unwrap();
    assert_eq!((r1.side, r1.height), (Side::Back, 0.5));
    assert!(r1.z_base <= s.z_bottom);
    assert_eq!(s.models.len(), 2);
}

#[test]
fn kicad_saved_board() {
    let (doc, b) = load("kicad_saved_small.kicad_pcb");
    let c = b.counts();
    println!("kicad_saved_small: {c:?}");
    assert_eq!(
        (c.footprints, c.segments, c.arcs, c.vias, c.zones, c.groups),
        (3, 3, 1, 1, 1, 1)
    );
    assert_eq!(c.pads, 26);
    assert!(!b.groups[0].items.is_empty());
    assert_eq!(b.groups[0].items.len(), b.groups[0].members.len());
    let g = RenderGeometry::build(&b, &doc);
    assert!(g.layers.iter().any(|l| l.zones.triangle_count() > 0));
}

/// Project rules of the neutral boards' projects, read in place, against the `.kicad_pro` JSON itself:
/// the classes in file order with their clearance and track width, the patterns, the board minimums, and
/// each pattern's own net class for a net name made from it (`*` and `?` filled in; regex patterns
/// skipped). pcbnew's net classes of every net are compared in tests/pcbnew.rs.
#[test]
fn project_rules_of_the_neutral_boards() {
    let mut ran = 0;
    for tb in common::neutral_boards() {
        let Some(pro) = common::project_of(&tb.path) else {
            continue;
        };
        let text = common::read(&pro);
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        let rules = ProjectRules::parse(&text).unwrap();
        let ns = &json["net_settings"];
        let classes = ns["classes"].as_array().unwrap();
        let names: Vec<&str> = rules.classes.iter().map(|c| c.name.as_str()).collect();
        let want: Vec<&str> = classes
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, want, "{}: classes", tb.name);
        for c in classes {
            let ours = rules.class(c["name"].as_str().unwrap()).unwrap();
            assert_eq!(ours.clearance, c["clearance"].as_f64(), "{}", tb.name);
            assert_eq!(ours.track_width, c["track_width"].as_f64(), "{}", tb.name);
        }
        let patterns = ns["netclass_patterns"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        assert_eq!(
            rules.patterns.len(),
            patterns.len(),
            "{}: patterns",
            tb.name
        );
        let mut tried = 0;
        for p in &patterns {
            let (pat, class) = (
                p["pattern"].as_str().unwrap(),
                p["netclass"].as_str().unwrap(),
            );
            if pat.contains(['\\', '[', '(', '.', '+', '^', '$', '{', '|']) {
                continue;
            }
            let net = pat.replace('*', "X").replace('?', "Y");
            let eff = rules.effective(&net);
            assert!(
                eff.classes.iter().any(|c| c == class) || eff.name == class,
                "{}: net {net} (pattern {pat}) in {:?}, want {class}",
                tb.name,
                eff.classes
            );
            tried += 1;
        }
        let r = &json["board"]["design_settings"]["rules"];
        assert_eq!(
            rules.minimums.min_clearance,
            r["min_clearance"].as_f64(),
            "{}",
            tb.name
        );
        assert_eq!(
            rules.minimums.min_track_width,
            r["min_track_width"].as_f64(),
            "{}",
            tb.name
        );
        println!(
            "{}: {} classes, {} patterns ({tried} tried as net names)",
            tb.name,
            names.len(),
            patterns.len()
        );
        ran += 1;
    }
    common::assert_neutral_coverage("project_rules_of_the_neutral_boards", ran);
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let doc = parse("(kicad_sch (version 1))").unwrap();
    assert!(Board::build(&doc).is_err());
    let doc = parse("(kicad_pcb (segment (start 0 0)))").unwrap();
    assert!(Board::build(&doc).is_err());
    let doc = parse("(kicad_pcb (footprint \"x\" (pad \"1\" smd blob (at 0 0))))").unwrap();
    assert!(Board::build(&doc).is_err());
    // An empty board builds.
    let doc = parse("(kicad_pcb)").unwrap();
    let b = Board::build(&doc).unwrap();
    assert_eq!(b.counts().footprints, 0);
    assert!(PickIndex::build(&b).is_empty());
    let g = RenderGeometry::build(&b, &doc);
    assert_eq!(g.bbox, [0.0; 4]);
}
