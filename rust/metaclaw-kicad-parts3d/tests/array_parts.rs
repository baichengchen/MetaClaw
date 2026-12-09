//! The package families of a dense receiver-array board (ESP32-S3 QFN-56, 0201 / 0402 / 0805 chips, WSON and
//! small QFN regulators, a TSSOP bus switch, a BGA-216, a TQFP-144, USB-C, edge-mount SMA, a terminal block,
//! a 5032 oscillator, Murata RF test switch-connectors, a 3216 chip antenna, test pads, mounting holes), and
//! KiCad's own visibility rules (do-not-populate, hidden models, no model). Synthetic footprints written
//! here; no board file is read.

mod common;

use common::{four_rows, grid, part, rect, smd, tht, two_rows};
use metaclaw_kicad_parts3d::input::part_attr;
use metaclaw_kicad_parts3d::mesh::id;
use metaclaw_kicad_parts3d::{Family, PadIn, PartIn, build_part, instance_flag as flag};

fn with_model(mut p: PartIn, model: &str) -> PartIn {
    p.model = model.to_string();
    p
}

fn chip_pads(l: f64, pw: f64, ph: f64) -> Vec<PadIn> {
    vec![
        smd("1", -l / 2.0, 0.0, pw, ph),
        smd("2", l / 2.0, 0.0, pw, ph),
    ]
}

/// Every instance inside the body rectangle grown by `m` (leads may leave it by `lead`).
fn inside(g: &metaclaw_kicad_parts3d::PartGeom, m: f64, lead: f64) -> bool {
    let r = g.rect.expect("a body");
    g.insts.iter().all(|i| {
        let (lo, hi) = i.bounds();
        let e = if i.flags & flag::LEAD != 0 { lead } else { m };
        lo[0] >= r.x0 - e && hi[0] <= r.x1 + e && lo[1] >= r.y0 - e && hi[1] <= r.y1 + e
    })
}

#[test]
fn array_board_families() {
    struct Case {
        lib: &'static str,
        reference: &'static str,
        fab: Option<[f64; 4]>,
        pads: Vec<PadIn>,
        model: &'static str,
        family: Family,
        top: (f64, f64),
    }
    let k = "${KICAD10_3DMODEL_DIR}/";
    let mut qfn56 = four_rows(56, 0.4, 3.4, 0.8, 0.2);
    qfn56.push(smd("57", 0.0, 0.0, 4.0, 4.0));
    let mut wson6 = two_rows(6, 0.65, 0.95, 0.6, 0.35);
    wson6.push(smd("7", 0.0, 0.0, 1.0, 1.6));
    let mut cqfn = two_rows(10, 1.0, 1.9, 0.9, 0.5);
    cqfn.iter_mut().for_each(|p| p.at.swap(0, 1));
    let cases = vec![
        Case {
            lib: "Package_DFN_QFN:QFN-56-1EP_7x7mm_P0.4mm_EP4x4mm",
            reference: "U101",
            fab: rect(7.0, 7.0),
            pads: qfn56,
            model: "Package_DFN_QFN.3dshapes/QFN-56-1EP_7x7mm_P0.4mm_EP4x4mm.step",
            family: Family::Nolead,
            top: (0.7, 1.0),
        },
        Case {
            lib: "Capacitor_SMD:C_0201_0603Metric",
            reference: "C1",
            fab: rect(0.6, 0.3),
            pads: chip_pads(0.64, 0.35, 0.3),
            model: "Capacitor_SMD.3dshapes/C_0201_0603Metric.step",
            family: Family::Chip,
            top: (0.2, 0.4),
        },
        Case {
            lib: "Resistor_SMD:R_0402_1005Metric",
            reference: "R1",
            fab: rect(1.0, 0.5),
            pads: chip_pads(1.02, 0.6, 0.64),
            model: "Resistor_SMD.3dshapes/R_0402_1005Metric.step",
            family: Family::Chip,
            top: (0.25, 0.6),
        },
        Case {
            lib: "Capacitor_SMD:C_0805_2012Metric",
            reference: "C2",
            fab: rect(2.0, 1.25),
            pads: chip_pads(1.9, 1.0, 1.45),
            model: "Capacitor_SMD.3dshapes/C_0805_2012Metric.step",
            family: Family::Chip,
            top: (0.8, 1.4),
        },
        Case {
            lib: "Package_SON:WSON-6-1EP_2x2mm_P0.65mm_EP1x1.6mm",
            reference: "U201",
            fab: rect(2.0, 2.0),
            pads: wson6,
            model: "Package_SON.3dshapes/WSON-6-1EP_2x2mm_P0.65mm_EP1x1.6mm.step",
            family: Family::Nolead,
            top: (0.6, 1.0),
        },
        Case {
            lib: "Package_SO:TSSOP-16_4.4x5mm_P0.65mm",
            reference: "U301",
            fab: rect(4.4, 5.0),
            pads: two_rows(16, 0.65, 2.9, 1.45, 0.45),
            model: "Package_SO.3dshapes/TSSOP-16_4.4x5mm_P0.65mm.step",
            family: Family::Gullwing2,
            top: (0.9, 1.4),
        },
        Case {
            lib: "Package_BGA:TFBGA-216_13x13mm_Layout15x15_P0.8mm",
            reference: "U401",
            fab: rect(13.0, 13.0),
            pads: grid(15, 0.8, 0.4),
            model: "Package_BGA.3dshapes/TFBGA-216_13x13mm_Layout15x15_P0.8mm.step",
            family: Family::Bga,
            top: (0.9, 1.5),
        },
        Case {
            lib: "Package_QFP:TQFP-144_20x20mm_P0.5mm",
            reference: "U501",
            fab: rect(20.0, 20.0),
            pads: four_rows(144, 0.5, 10.7, 1.5, 0.3),
            model: "Package_QFP.3dshapes/TQFP-144_20x20mm_P0.5mm.step",
            family: Family::Qfp,
            top: (1.0, 1.7),
        },
        Case {
            lib: "stage1:SiTime_CQFN-10_5.0x3.2mm",
            reference: "X301",
            fab: rect(3.2, 5.0),
            pads: cqfn,
            model: "",
            family: Family::Nolead,
            top: (0.6, 1.2),
        },
        Case {
            lib: "stage1:Murata_SWF_MM8130-2600",
            reference: "J101",
            fab: rect(2.5, 2.5),
            pads: vec![
                smd("1", -1.0, 0.0, 0.5, 0.8),
                smd("2", 1.0, 0.0, 0.5, 0.8),
                smd("3", 0.0, -1.0, 0.8, 0.5),
                smd("4", 0.0, 1.0, 0.8, 0.5),
            ],
            model: "",
            family: Family::Coax,
            top: (0.9, 1.1),
        },
        Case {
            lib: "stage1:Walsin_RFANT3216120A5T",
            reference: "AE101",
            fab: rect(3.2, 1.6),
            pads: chip_pads(3.0, 1.1, 1.8),
            model: "Capacitor_SMD.3dshapes/C_1206_3216Metric.step",
            family: Family::Chip,
            top: (0.5, 1.8),
        },
        Case {
            lib: "TerminalBlock_Phoenix:TerminalBlock_Phoenix_MPT-0,5-2-2.54_1x02_P2.54mm_Horizontal",
            reference: "J1",
            fab: Some([-1.5, -3.1, 4.04, 3.1]),
            pads: vec![tht("1", 0.0, 0.0, 1.8), tht("2", 2.54, 0.0, 1.8)],
            model: "TerminalBlock_Phoenix.3dshapes/TerminalBlock_Phoenix_MPT-0,5-2-2.54_1x02_P2.54mm_Horizontal.step",
            family: Family::TerminalBlock,
            top: (4.0, 15.0),
        },
    ];
    for c in cases {
        let mut p = part(c.lib, c.reference, c.fab, None);
        if !c.model.is_empty() {
            p = with_model(p, &format!("{k}{}", c.model));
        }
        let g = build_part(&p, &c.pads);
        assert_eq!(g.class.family, c.family, "{}", c.lib);
        assert!(!g.insts.is_empty(), "{}: nothing drawn", c.lib);
        assert!(
            g.top >= c.top.0 && g.top <= c.top.1,
            "{}: top {:.3} mm outside {:?}",
            c.lib,
            g.top,
            c.top
        );
        assert!(
            inside(&g, 0.05, 1.5),
            "{}: an instance leaves the body",
            c.lib
        );
        match c.family {
            Family::Nolead | Family::Gullwing2 | Family::Qfp => {
                let marks = g.insts.iter().filter(|i| i.flags & flag::MARK != 0).count();
                assert_eq!(marks, 1, "{}: pin-1 mark", c.lib);
            }
            _ => {}
        }
        if c.family == Family::Bga {
            assert!(g.insts.iter().any(|i| i.mesh == id::BALL), "balls");
        }
        if c.family == Family::Qfp {
            let leads = g.insts.iter().filter(|i| i.mesh == id::GULL).count();
            assert_eq!(leads, 144, "TQFP-144 leads");
        }
        if c.lib.contains("RFANT") {
            assert_eq!(g.class.kind, "antenna");
        }
        if c.lib.contains("MM8130") {
            assert_eq!(g.class.kind, "rf_switch");
            assert!(
                g.insts.iter().any(|i| i.mesh == id::CYL16),
                "round receptacle"
            );
        }
    }
}

#[test]
fn edge_mount_sma_lies_along_its_axis() {
    // Samtec SMA-J-P-H-ST-EM1: centre pin and two ground legs at x < 0, the barrel beyond x = +6.
    let p = with_model(
        part(
            "Connector_Coaxial:SMA_Samtec_SMA-J-P-H-ST-EM1_EdgeMount",
            "J201",
            Some([-4.0, -3.175, 9.33, 3.175]),
            None,
        ),
        "${KICAD10_3DMODEL_DIR}/Connector_Coaxial.3dshapes/SMA_Samtec_SMA-J-P-H-ST-EM1_EdgeMount.step",
    );
    let pads = vec![
        smd("1", -2.5, 0.0, 3.0, 1.3),
        smd("2", -2.5, -2.4, 3.0, 1.0),
        smd("2", -2.5, 2.4, 3.0, 1.0),
    ];
    let g = build_part(&p, &pads);
    assert_eq!(g.class.family, Family::Coax);
    // A lying cylinder: the mesh's z axis maps onto the board's x (m[0][2] is the length).
    let barrel = g
        .insts
        .iter()
        .find(|i| i.mesh == id::CYL16 && i.xf.m[0][2].abs() > 1.0)
        .expect("a lying barrel");
    let (lo, hi) = barrel.bounds();
    assert!(
        lo[0] > 0.0 && hi[0] > 8.0,
        "barrel {lo:?}..{hi:?} points away from the pads"
    );
    assert!(inside(&g, 0.05, 1.5));
}

#[test]
fn usb_c_shell_has_a_mouth_on_its_free_end() {
    let p = with_model(
        part(
            "Connector_USB:USB_C_Receptacle_GCT_USB4105-xx-A_16P_TopMnt_Horizontal",
            "J1",
            Some([-4.47, -2.0, 4.47, 5.35]),
            None,
        ),
        "${KICAD10_3DMODEL_DIR}/Connector_USB.3dshapes/USB_C_Receptacle_GCT_USB4105-xx-A_16P_TopMnt_Horizontal.step",
    );
    let mut pads: Vec<PadIn> = (0..12)
        .map(|i| {
            smd(
                &format!("A{}", i + 1),
                -2.75 + i as f64 * 0.5,
                -2.6,
                0.3,
                1.1,
            )
        })
        .collect();
    pads.push(tht("S1", -4.3, 0.0, 1.0));
    pads.push(tht("S1", 4.3, 0.0, 1.0));
    let g = build_part(&p, &pads);
    assert_eq!(g.class.family, Family::ShellConnector);
    let r = g.rect.unwrap();
    let mouth = g
        .insts
        .iter()
        .find(|i| i.flags & flag::MARK != 0)
        .expect("a mouth");
    let (lo, hi) = mouth.bounds();
    // Pads at y < 0, so the mouth is on the +y end.
    assert!(
        hi[1] >= r.y1 - 1e-6 && lo[1] > r.cy(),
        "mouth {lo:?}..{hi:?} on the free end"
    );
    assert!(inside(&g, 0.05, 1.5));
}

#[test]
fn board_edge_can_lies_down() {
    let p = with_model(
        part(
            "footprints:CP_Elec_6.3x11_Board_Edge_Mirrored",
            "C38",
            Some([-3.15, -5.75, 3.15, 5.75]),
            None,
        ),
        "${KISYS3DMOD}/Capacitor_THT.3dshapes/C_Radial_D6.3mm_H11.0mm_P2.50mm.wrl",
    );
    let pads = vec![smd("1", 0.0, -4.0, 1.5, 2.0), smd("2", 0.0, 4.0, 1.5, 2.0)];
    let g = build_part(&p, &pads);
    assert_eq!(g.class.family, Family::ElecCan);
    assert!(
        g.top > 5.5 && g.top < 6.5,
        "a lying 6.3 mm can is about 6 mm tall, got {:.2}",
        g.top
    );
}

#[test]
fn kicad_visibility() {
    let model = "${KICAD10_3DMODEL_DIR}/Resistor_SMD.3dshapes/R_0402_1005Metric.step";
    let base = with_model(
        part("Resistor_SMD:R_0402_1005Metric", "R7", rect(1.0, 0.5), None),
        model,
    );
    let pads = chip_pads(1.02, 0.6, 0.64);
    let drawn = |p: &PartIn| !build_part(p, &pads).insts.is_empty();
    assert!(drawn(&base));
    // Measured with kicad-cli pcb render: dnp not drawn; board_only and no type attribute drawn.
    let mut dnp = base.clone();
    dnp.attr |= part_attr::DNP;
    assert!(!drawn(&dnp));
    assert_eq!(build_part(&dnp, &pads).class.rule, "kicad-dnp");
    let mut hidden = base.clone();
    hidden.attr |= part_attr::MODELS_HIDDEN;
    assert!(!drawn(&hidden));
    let mut board_only = base.clone();
    board_only.attr |= part_attr::BOARD_ONLY;
    assert!(drawn(&board_only));
    // No model and no rule: nothing (a copper-only Wilkinson divider), instead of an invented box.
    let wilk = part(
        "rx32_host:Wilkinson_2way_L1_h0.11mm",
        "N1",
        Some([-4.4, -2.64, 3.3, 2.64]),
        None,
    );
    // As the board's divider: one feed pad and two custom-shape outputs.
    let wpads = vec![
        smd("1", -4.0, 0.0, 0.8, 0.4),
        common::pad(
            "2",
            3.0,
            -0.5,
            0.3,
            0.3,
            metaclaw_kicad_parts3d::PadKind3::Smd,
            metaclaw_kicad_parts3d::PadShape3::Custom,
        ),
        common::pad(
            "3",
            3.0,
            0.5,
            0.3,
            0.3,
            metaclaw_kicad_parts3d::PadKind3::Smd,
            metaclaw_kicad_parts3d::PadShape3::Custom,
        ),
    ];
    let g = build_part(&wilk, &wpads);
    assert_eq!(g.class.family, Family::Nobody, "{:?}", g.class);
    assert!(g.insts.is_empty());
    // The same with a shown model keeps today's box.
    let g = build_part(&with_model(wilk, "${KIPRJMOD}/x.step"), &wpads);
    assert_eq!(g.class.family, Family::Box);
    // Test pads and mounting holes: no body.
    let tp = part("TestPoint:TestPoint_Pad_D1.0mm", "TP1", None, None);
    assert!(
        build_part(&tp, &[smd("1", 0.0, 0.0, 1.0, 1.0)])
            .insts
            .is_empty()
    );
    let mh = part("MountingHole:MountingHole_2.7mm_M2.5", "H1", None, None);
    assert!(build_part(&mh, &[]).insts.is_empty());
}
