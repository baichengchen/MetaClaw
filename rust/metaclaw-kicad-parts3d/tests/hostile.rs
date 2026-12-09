//! Hostile input never panics (INTERFACE.md 2.2): empty footprints, no pads, zero-size and negative pads,
//! NaN and infinity in transforms, boxes and pads, reversed boxes, pad ranges outside the pads, duplicate
//! item ids, odd names, a 10,000-pad grid; and a hostile board text through the `pcb` reader.

mod common;

use common::{grid, part, rect, smd, tht};
use metaclaw_kicad_parts3d::{BuildOptions, PadIn, PartIn, PartsInput, PartsScene, build_part};

fn all_finite(a: &metaclaw_kicad_parts3d::PartsArrays) {
    assert!(
        a.inst.instances.iter().all(|x| x.is_finite()),
        "instance transforms finite"
    );
    assert!(
        a.table.parts.iter().all(|x| x.is_finite()),
        "part records finite"
    );
    assert!(a.meta.extent.top.is_finite() && a.meta.extent.below.is_finite());
    serde_json::to_string(&a.meta).expect("meta serialises");
}

#[allow(clippy::vec_init_then_push)]
fn hostile_parts() -> Vec<(PartIn, Vec<PadIn>)> {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let mut v = Vec::new();
    v.push((part("", "", None, None), vec![]));
    v.push((part("Lib:Empty", "U1", None, None), vec![]));
    v.push((part("Lib:FabOnly", "U2", rect(3.0, 2.0), None), vec![]));
    v.push((
        part(
            "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
            "U3",
            rect(3.9, 4.9),
            None,
        ),
        vec![smd("1", 0.0, 0.0, 0.0, 0.0), smd("2", 1.0, 0.0, 0.0, 0.0)],
    ));
    v.push((
        part("Resistor_SMD:R_0402_1005Metric", "R1", None, None),
        vec![
            smd("1", -0.5, 0.0, -0.6, -0.5),
            smd("2", 0.5, 0.0, -0.6, -0.5),
        ],
    ));
    let mut p = part(
        "Package_QFP:LQFP-48_7x7mm_P0.5mm",
        "U4",
        rect(7.0, 7.0),
        None,
    );
    p.at = [nan, inf];
    p.rotation = nan;
    p.z_base = inf;
    p.z_far = nan;
    v.push((
        p,
        vec![
            smd("1", nan, 0.0, 1.0, 0.3),
            smd("2", 0.0, inf, 1.0, 0.3),
            smd("3", 3.0, 0.0, nan, 0.3),
        ],
    ));
    let mut p = part(
        "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        "U5",
        Some([nan, 0.0, 1.0, 1.0]),
        Some([0.0, 0.0, inf, 1.0]),
    );
    p.rotation = 1e308;
    v.push((p, vec![smd("1", 0.0, 0.0, 1e300, 1e300)]));
    v.push((
        part(
            "Lib:Reversed",
            "U6",
            Some([2.0, 2.0, -2.0, -2.0]),
            Some([5.0, 5.0, 5.0, 5.0]),
        ),
        vec![smd("1", 0.0, 0.0, 1.0, 1.0)],
    ));
    let mut q = smd("1", 0.0, 0.0, 1.0, 1.0);
    q.angle = nan;
    let mut r = tht("2", 2.54, 0.0, 1.7);
    r.drill = [nan, -1.0];
    v.push((
        part(
            "Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
            "J1",
            None,
            None,
        ),
        vec![q, r],
    ));
    v.push((
        part("Lib:\u{1F600}_\u{0}_weird::name::", "\u{FFFF}", None, None),
        vec![smd("", 0.0, 0.0, 1.0, 1.0)],
    ));
    v.push((
        part("Package_BGA:BGA-10000", "U7", rect(100.0, 100.0), None),
        grid(100, 1.0, 0.5),
    ));
    v.push((
        part("Package_BGA:BGA-4", "U8", rect(1e-9, 1e-9), None),
        vec![
            smd("A1", 0.0, 0.0, 1e-9, 1e-9),
            smd("A2", 1e-9, 0.0, 1e-9, 1e-9),
        ],
    ));
    v
}

#[test]
fn hostile_parts_never_panic() {
    for (p, pads) in hostile_parts() {
        let g = build_part(&p, &pads);
        for i in &g.insts {
            assert!(i.xf.det() > 0.0, "{}: det", p.lib_id);
            assert!(i.xf.t.iter().all(|x| x.is_finite()));
        }
        let tri: usize = g
            .insts
            .iter()
            .map(|i| metaclaw_kicad_parts3d::mesh::triangles_of(i.mesh))
            .sum();
        assert!(
            tri <= metaclaw_kicad_parts3d::recipes::PART_TRIANGLE_BUDGET,
            "{}: {tri}",
            p.lib_id
        );
        println!(
            "{:50} {:16} {:5} instances",
            p.lib_id.escape_debug().to_string(),
            g.class.family.name(),
            g.insts.len()
        );
    }
    let inp = common::input_of(&hostile_parts());
    let mut s = PartsScene::build(&inp, &BuildOptions::default());
    all_finite(&s.arrays());
    // Duplicate items, a pad range outside the pads, an empty input.
    let mut dup = inp.clone();
    let first = dup.parts[0].clone();
    dup.parts.push(first);
    dup.parts[1].pads = 5000..9000;
    // A reversed range (start after end).
    dup.parts[2].pads = std::ops::Range { start: 7, end: 3 };
    let d = s.update(&dup);
    assert!(d.table.parts.iter().all(|x| x.is_finite()));
    let d = s.update(&PartsInput::default());
    assert_eq!(d.meta.kind, "placement", "every part deleted");
    all_finite(&s.arrays());
    let s2 = PartsScene::build(&dup, &BuildOptions { lod: Some(9) });
    all_finite(&s2.arrays());
    assert_eq!(s2.lod(), 2);
}

#[test]
fn hostile_arrays_are_refused() {
    let inp = common::input_of(&hostile_parts());
    // NaN coordinates read from a board: `to_arrays` keeps them; `from_arrays` refuses them by name.
    let e = PartsInput::from_arrays(&inp.to_arrays()).unwrap_err();
    assert!(e.contains("not finite"), "{e}");
}

#[cfg(feature = "pcb")]
#[test]
fn hostile_board_text() {
    use metaclaw_kicad_parts3d::input_from_board;
    let board = r#"(kicad_pcb (version 20240108) (generator "test")
  (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (37 "F.SilkS" user) (44 "Edge.Cuts" user)
          (47 "F.CrtYd" user) (46 "B.CrtYd" user) (49 "F.Fab" user) (48 "B.Fab" user))
  (footprint "Empty:Nothing" (layer "F.Cu") (at 1 2))
  (footprint "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm" (layer "F.Cu") (at nan inf nan)
    (fp_rect (start nan -2) (end 2 inf) (layer "F.Fab") (stroke (width 0.1) (type solid)))
    (pad "1" smd rect (at nan 0) (size 0 0) (layers "F.Cu"))
    (pad "2" smd rect (at 1 0) (size -1 nan) (layers "F.Cu")))
  (footprint "Resistor_SMD:R_0402_1005Metric" (layer "B.Cu") (at 5 5 1e308)
    (pad "1" smd roundrect (at -0.5 0 inf) (size 0.6 0.5) (layers "B.Cu") (roundrect_rratio nan))
    (pad "2" smd roundrect (at 0.5 0) (size 0.6 0.5) (layers "B.Cu")))
  (footprint "NoPads:Module" (layer "F.Cu") (at 0 0)
    (fp_line (start -5 -5) (end 5 5) (layer "F.Fab") (stroke (width 0.1) (type solid)))
    (model "${KIPRJMOD}/x.step" (offset (xyz nan 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0))))
)"#;
    let doc = match metaclaw_kicad::parse(board) {
        Ok(d) => d,
        Err(e) => {
            println!("the reader refuses the text ({e:?}); nothing more to check");
            return;
        }
    };
    let b = match metaclaw_kicad_pcb::Board::build(&doc) {
        Ok(b) => b,
        Err(e) => {
            println!("the board model refuses the text ({e:?}); nothing more to check");
            return;
        }
    };
    let inp = input_from_board(&b, &|i| i as u32);
    println!("{} footprints read from the hostile text", inp.parts.len());
    assert_eq!(inp.parts.len(), b.footprints.len());
    let mut s = PartsScene::build(&inp, &BuildOptions::default());
    all_finite(&s.arrays());
    for i in 0..s.len() as u32 {
        let info = s.info(i).unwrap();
        println!(
            "  {} -> {} ({} instances)",
            info.lib,
            info.family.name(),
            info.instances
        );
    }
    let _ = s.update(&inp);
    let _ = PartsInput::from_arrays(&inp.to_arrays());
}
