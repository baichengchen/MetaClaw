//! Recipe validity (DESIGN.md 7.3) on a synthetic footprint of every family at several sizes, front and
//! turned pads; heights from the name and the table; the families draw what they should (leads for leaded
//! packages, balls for BGAs, pins for THT, a pin-1 dot on ICs, nothing for `nobody`).

mod common;

use common::{check_geom, family_fixtures};
use metaclaw_kicad_parts3d::mesh::id;
use metaclaw_kicad_parts3d::{Family, build_part, instance_flag as flag};

#[test]
fn every_family_at_several_sizes() {
    let mut rows = Vec::new();
    for s in [0.5, 1.0, 2.0, 4.0] {
        for (fam, p, pads) in family_fixtures(s) {
            let g = build_part(&p, &pads);
            assert_eq!(g.class.family.name(), fam, "{} at scale {s}", p.lib_id);
            if let Err(e) = check_geom(&p, &pads, &g) {
                panic!("{fam} ({}) at scale {s}: {e}", p.lib_id);
            }
            if fam == "nobody" {
                assert!(g.insts.is_empty());
            } else {
                assert!(!g.insts.is_empty(), "{fam}: no instances");
                assert!(
                    g.insts.iter().any(|i| i.flags & flag::BODY != 0),
                    "{fam}: no body"
                );
            }
            if s == 1.0 {
                let tri: usize = g
                    .insts
                    .iter()
                    .map(|i| metaclaw_kicad_parts3d::mesh::triangles_of(i.mesh))
                    .sum();
                rows.push(format!(
                    "{fam:18} {:3} instances {:5} triangles  top {:6.3} mm  height from {}",
                    g.insts.len(),
                    tri,
                    g.top,
                    g.height.from
                ));
            }
        }
    }
    for r in rows {
        println!("{r}");
    }
}

#[test]
fn what_each_family_draws() {
    let count = |g: &metaclaw_kicad_parts3d::PartGeom, mesh: u8| {
        g.insts.iter().filter(|i| i.mesh == mesh).count()
    };
    for (fam, p, pads) in family_fixtures(1.0) {
        let g = build_part(&p, &pads);
        let leads = g.insts.iter().filter(|i| i.flags & flag::LEAD != 0).count();
        let through = g
            .insts
            .iter()
            .filter(|i| i.flags & flag::THROUGH != 0)
            .count();
        let marks = g
            .insts
            .iter()
            .filter(|i| i.flags & flag::MARK != 0 && i.mesh == id::DISC)
            .count();
        match g.class.family {
            Family::Sot => assert_eq!(count(&g, id::GULL), 3, "{fam}"),
            Family::Gullwing2 => assert_eq!(count(&g, id::GULL), 8, "{fam}"),
            Family::Qfp => assert_eq!(count(&g, id::GULL), 48, "{fam}"),
            Family::Nolead => assert_eq!(leads, 16, "{fam}: the exposed pad is not drawn"),
            Family::Bga => assert_eq!(count(&g, id::BALL), 64, "{fam}"),
            Family::PinHeader => assert_eq!(through, 4, "{fam}"),
            Family::Dip => assert_eq!(through, 8, "{fam}"),
            Family::Chip => assert_eq!(g.insts.len(), 1, "{fam}"),
            Family::ChipLed => assert!(g.insts.iter().any(|i| i.flags & flag::TRANSLUCENT != 0)),
            Family::Axial => assert_eq!(through, 2, "{fam}"),
            Family::Box => assert_eq!(g.insts.len(), 1, "{fam}"),
            _ => {}
        }
        if matches!(
            g.class.family,
            Family::Sot
                | Family::Gullwing2
                | Family::Qfp
                | Family::Nolead
                | Family::Bga
                | Family::Dip
        ) {
            assert_eq!(marks, 1, "{fam}: pin-1 dot");
        }
    }
}

#[test]
fn heights_follow_the_design() {
    let fx = family_fixtures(1.0);
    let h = |fam: &str| {
        let (_, p, pads) = fx.iter().find(|f| f.0 == fam).unwrap();
        build_part(p, pads).height
    };
    // DESIGN.md 3.2 examples: table rows and name rules.
    let chip = h("chip");
    assert_eq!(chip.from, "table");
    let tant = h("tantalum");
    assert_eq!((tant.mm, tant.from), (2.1, "name"));
    let ind = h("power_inductor");
    assert_eq!((ind.mm, ind.from), (7.0, "name"));
    let ax = h("axial");
    assert_eq!((ax.mm, ax.from), (2.5, "name"));
    let disc = h("radial_disc");
    assert!((disc.mm - 5.1).abs() < 1e-9 && disc.from == "name");
    let soic = h("gullwing2");
    assert_eq!(soic.from, "table");
    let b = h("box");
    assert_eq!(b.from, "rule", "box never takes the family median");
    for (fam, p, pads) in &fx {
        let g = build_part(p, pads);
        assert!(
            g.height.below >= 0.5 && g.height.below <= 6.0,
            "{fam}: below {}",
            g.height.below
        );
        assert!(
            g.height.mm > 0.05 && g.height.mm < 40.0,
            "{fam}: {}",
            g.height.mm
        );
    }
}

#[test]
fn turned_pads_and_odd_rotations() {
    // Pads of a chip turned by 90 degrees in the part frame, and a footprint at 33 degrees: the instances
    // stay valid (the part frame does not depend on the footprint's rotation).
    for (fam, mut p, mut pads) in family_fixtures(1.0) {
        p.rotation = 33.0;
        for q in &mut pads {
            q.angle = (q.angle + 90.0) % 360.0;
            q.size = [q.size[1], q.size[0]];
        }
        let g = build_part(&p, &pads);
        if let Err(e) = check_geom(&p, &pads, &g) {
            panic!("{fam} turned: {e}");
        }
    }
}
