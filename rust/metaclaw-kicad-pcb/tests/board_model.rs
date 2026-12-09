//! The board model of each board under test (KiCad demo boards, then the reference project's boards):
//! counts against the file's own top-level items, stackup, rules, outline, identity, render geometry and
//! 3D description, with the measured times (release:
//! `cargo test --release -p metaclaw-kicad-pcb --test board_model -- --nocapture`). Nothing here names a
//! board's contents: every expectation comes from the file or from the model's own invariants (pcbnew's
//! counts and pad positions are compared in tests/pcbnew.rs).

mod common;

use std::time::Instant;

use metaclaw_kicad_pcb::{Board, BodySource, ItemKey, ItemRef, RenderGeometry, Scene3d, StackKind};

fn print_counts(name: &str, b: &Board) {
    let c = b.counts();
    println!(
        "{name}: footprints {} pads {} segments {} arcs {} vias {} zones {} (keep-out {}, in footprints {}) \
         filled polygons {} nets {} graphics {} (board {}) texts {} (board {}) dimensions {} groups {} models {}",
        c.footprints,
        c.pads,
        c.segments,
        c.arcs,
        c.vias,
        c.zones,
        c.keepout_zones,
        c.footprint_zones,
        c.filled_polygons,
        c.nets,
        c.graphics,
        c.board_graphics,
        c.texts,
        c.board_texts,
        c.dimensions,
        c.groups,
        c.models
    );
}

/// Top-level items of the file's tree: footprints, segments, arcs, vias, zones.
fn top_level(doc: &metaclaw_kicad::Document) -> [usize; 5] {
    let mut root = doc.root();
    if doc.head(root) != Some("kicad_pcb") {
        root = doc
            .children(root)
            .into_iter()
            .find(|&c| doc.head(c) == Some("kicad_pcb"))
            .expect("kicad_pcb");
    }
    let mut n = [0usize; 5];
    for c in doc.children(root) {
        match doc.head(c) {
            Some("footprint") => n[0] += 1,
            Some("segment") => n[1] += 1,
            Some("arc") => n[2] += 1,
            Some("via") => n[3] += 1,
            Some("zone") => n[4] += 1,
            _ => {}
        }
    }
    n
}

#[test]
fn model_of_each_board() {
    let mut neutral = 0;
    for tb in common::boards_under_test() {
        check_board(&tb.name, &tb.path);
        if tb.neutral {
            neutral += 1;
        }
    }
    common::assert_neutral_coverage("model_of_each_board", neutral);
}

fn check_board(name: &str, path: &std::path::Path) {
    let l = common::load(path);
    let b = &l.board;
    println!(
        "\n{name}: parse {:.1} ms, model build {:.1} ms",
        l.parse_ms, l.build_ms
    );
    print_counts(name, b);
    let c = b.counts();
    // Counts: the file's own top-level items.
    assert_eq!(
        [c.footprints, c.segments, c.arcs, c.vias, c.zones],
        top_level(&l.doc),
        "{name}: footprints, segments, arcs, vias, board zones against the file's top-level items"
    );
    assert_eq!(
        c.pads,
        b.footprints.iter().map(|f| f.pads.len()).sum::<usize>(),
        "{name}: pads"
    );
    // Stackup: the copper layers of the stackup are the board's copper layers, from the top down.
    let st = &b.stackup;
    if !st.assumed {
        let cu: Vec<_> = st
            .layers
            .iter()
            .filter(|l| l.kind == StackKind::Copper)
            .collect();
        assert_eq!(cu.len(), b.layers.copper.len(), "{name}: copper layers");
        let (z0, z1) = st.laminate_z();
        assert!(z1 > z0, "{name}: laminate {z0} .. {z1}");
        let mut last = f64::INFINITY;
        for &layer in &b.layers.copper {
            let lname = b.layers.name(layer);
            let (a, z) = st
                .copper_z(lname)
                .unwrap_or_else(|| panic!("{name}: no height for {lname}"));
            assert!(a <= z && z <= last + 1e-9, "{name} {lname}: z {a} .. {z}");
            last = a;
        }
        println!(
            "{name} stackup: {} copper layers, laminate {:.4} mm",
            cu.len(),
            z1 - z0
        );
    } else {
        println!("{name} stackup: none in the file (assumed)");
    }
    // Rules: every net has a class when the project was read.
    if let Some(rules) = common::rules_of(path) {
        assert!(!rules.classes.is_empty(), "{name}: net classes");
        assert!(
            b.nets.iter().skip(1).all(|n| n.class.is_some()),
            "{name}: a net without a class"
        );
        println!(
            "{name} rules: {} classes, {} patterns, min clearance {:?}",
            rules.classes.len(),
            rules.patterns.len(),
            rules.minimums.min_clearance
        );
    }
    // Outline: closed polygons of positive area.
    let o = &b.outline;
    println!(
        "{name} outline: {} polygon(s), {} graphics, holes {:?}, area {:.3} mm2, open chains {}, bbox {:?}",
        o.polygons.len(),
        o.graphics.len(),
        o.polygons.iter().map(|p| p.holes.len()).collect::<Vec<_>>(),
        o.area(),
        o.open.len(),
        o.bbox
    );
    assert!(!o.polygons.is_empty(), "{name}: no outline polygon");
    assert!(o.area() > 0.0, "{name}: outline area");
    // Identity: every item has a key and the keys resolve back.
    let mut derived = 0;
    for k in Board::KINDS {
        for i in 0..b.len_of(k) {
            let r = ItemRef {
                kind: k,
                index: i as u32,
            };
            if b.duplicate_keys.contains(b.key_of(r)) {
                continue;
            }
            assert_eq!(b.find_item(b.key_of(r)), Some(r), "{name}");
            assert_eq!(b.find_key(&b.key_of(r).to_string()), Some(r), "{name}");
            if matches!(b.key_of(r), ItemKey::Derived(_)) {
                derived += 1;
            }
            assert_eq!(b.item_ref(b.item_id(r)), Some(r), "{name}");
        }
    }
    println!(
        "{name} identity: {} items, {derived} without a uuid in the file (derived keys), {} uuids used twice \
         in the file",
        b.item_count(),
        b.duplicate_keys.len()
    );
    render_and_scene(name, &l);
}

fn render_and_scene(name: &str, l: &common::Loaded) {
    let b = &l.board;
    let t = Instant::now();
    let g = RenderGeometry::build(b, &l.doc);
    let render_ms = t.elapsed().as_secs_f64() * 1e3;
    let s = &g.stats;
    println!(
        "{name} render geometry: {render_ms:.1} ms; segments {} circles {} pad/shape triangles {} zone triangles {} \
         fill points {} polylines {} texts {} holes {}; buffers {:.2} MB; bbox {:?}",
        s.segments,
        s.circles,
        s.shape_triangles,
        s.zone_triangles,
        s.fill_points,
        s.polylines,
        s.texts,
        s.holes,
        s.bytes as f64 / 1e6,
        g.bbox
    );
    assert_eq!(g.layers.len(), b.layers.list.len());
    assert_eq!(
        s.holes,
        b.vias.len()
            + b.pads
                .iter()
                .filter(|p| p.drill.is_some_and(|d| d.width > 0.0))
                .count(),
        "{name}: holes"
    );
    let tracks = g
        .layers
        .iter()
        .map(|l| l.segment_items.len())
        .sum::<usize>();
    // A straight track is one segment; an arc track is its chords.
    let want: usize = b
        .tracks
        .iter()
        .map(|t| {
            metaclaw_kicad_pcb::track_points(b, t)
                .len()
                .saturating_sub(1)
        })
        .sum();
    assert_eq!(tracks, want, "{name}: track segments (arcs as chords)");
    let t = Instant::now();
    let sc = Scene3d::build(b);
    let scene_ms = t.elapsed().as_secs_f64() * 1e3;
    let src = |s: BodySource| sc.bodies.iter().filter(|x| x.source == s).count();
    println!(
        "{name} 3D: {scene_ms:.1} ms; copper z {:?}; drills {}; bodies {} (fab {}, courtyard {}, pads {}); \
         footprints with models {}",
        sc.copper
            .iter()
            .map(|c| (c.name.as_str(), c.z_bottom, c.z_top))
            .collect::<Vec<_>>(),
        sc.drills.len(),
        sc.bodies.len(),
        src(BodySource::Fab),
        src(BodySource::Courtyard),
        src(BodySource::Pads),
        sc.models.len()
    );
    assert_eq!(sc.copper.len(), b.layers.copper.len(), "{name}: 3D copper");
    assert_eq!(sc.drills.len(), s.holes, "{name}: 3D drills");
}

/// Model build time, best of three fresh parses per board (other work on the host makes single runs
/// noisy); at most 0.5 s per board in a release build.
#[test]
fn model_build_time() {
    let mut neutral = 0;
    for tb in common::boards_under_test() {
        let name = &tb.name;
        let text = common::read(&tb.path);
        let mut times = Vec::new();
        for _ in 0..3 {
            let doc = metaclaw_kicad::parse(text.clone()).unwrap();
            let t = Instant::now();
            let b = Board::build(&doc).unwrap();
            times.push(t.elapsed().as_secs_f64());
            assert!(!b.footprints.is_empty());
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{name} ({:.1} MB): model build after the tree parse, best {:.1} ms, median {:.1} ms, worst {:.1} ms",
            text.len() as f64 / 1e6,
            times[0] * 1e3,
            times[1] * 1e3,
            times[2] * 1e3
        );
        if cfg!(debug_assertions) {
            println!("{name}: debug build, time not asserted");
        } else {
            assert!(times[0] <= 0.5, "{name}: {} s", times[0]);
        }
        if tb.neutral {
            neutral += 1;
        }
    }
    common::assert_neutral_coverage("model_build_time", neutral);
}
