//! Classification fixtures (DESIGN.md 7.1): 187 hand-picked names (KiCad library names, IPC-7351 names,
//! vendor names, case variants) with the prototype's family, kind and rule; model-stem fallbacks; the
//! pad-geometry fallbacks on synthetic pads; every review amendment; this crate's amendment (SMA / SMB
//! coaxial connectors). The demo-board agreement with `review/classified_review.jsonl` is in `demos.rs`.

mod common;

use common::{four_rows, grid, pad, part, rect, smd, tht, two_rows};
use metaclaw_kicad_parts3d::input::part_attr;
use metaclaw_kicad_parts3d::{Family, PadIn, PadKind3, PadShape3, classify};

const NAMES: &str = include_str!("fixtures/names.txt");

#[test]
fn name_fixtures_match_the_prototype() {
    let mut n = 0;
    let mut bad = Vec::new();
    let mut families = std::collections::BTreeSet::new();
    for line in NAMES.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(" | ").collect();
        assert_eq!(f.len(), 4, "fixture line {line}");
        let p = part(f[0], "U1", None, None);
        let c = classify(&p, &[]);
        n += 1;
        families.insert(c.family.name());
        let kind_ok = f[2] == "*" || f[2] == c.kind;
        if c.family.name() != f[1] || !kind_ok || c.rule != f[3] {
            bad.push(format!(
                "{}: got {} / {} / {}, want {} / {} / {}",
                f[0],
                c.family.name(),
                c.kind,
                c.rule,
                f[1],
                f[2],
                f[3]
            ));
        }
        if c.family != Family::Nobody {
            assert!(
                (c.confidence - 0.9).abs() < 1e-6,
                "{}: confidence {}",
                f[0],
                c.confidence
            );
        }
    }
    assert!(n >= 150, "{n} fixtures");
    assert!(
        bad.is_empty(),
        "{} of {n} differ:\n{}",
        bad.len(),
        bad.join("\n")
    );
    println!(
        "{n} name fixtures agree; families covered: {}",
        families.len()
    );
    // Every family except `box` has a name in the fixture (box is the geometry fallback, below).
    assert_eq!(families.len(), 26, "{families:?}");
}

fn with_model(lib: &str, model: &str) -> metaclaw_kicad_parts3d::PartIn {
    let mut p = part(lib, "U1", None, None);
    p.model = model.to_string();
    p
}

#[test]
fn model_stem_is_the_second_source() {
    let cases = [
        (
            "easyeda2kicad:C1234_ABC",
            "${KIPRJMOD}/3d/R_0402_1005Metric.step",
            Family::Chip,
        ),
        (
            "proj:U_MAIN",
            "${KICAD10_3DMODEL_DIR}/Package_QFP.3dshapes/LQFP-64_10x10mm_P0.5mm.wrl",
            Family::Qfp,
        ),
        ("proj:XYZ", "kicad-embed://SOT-23-5.step", Family::Sot),
        (
            "proj:XYZ",
            "C:\\models\\SOIC-8_3.9x4.9mm_P1.27mm.STEP",
            Family::Gullwing2,
        ),
        ("proj:XYZ", "${ANT3DMDL}/CAPC1608X87N.stp", Family::Chip),
    ];
    for (lib, model, want) in cases {
        let c = classify(&with_model(lib, model), &[]);
        assert_eq!(c.family, want, "{lib} {model}");
        assert!((c.confidence - 0.8).abs() < 1e-6, "{lib}: {}", c.confidence);
    }
}

#[test]
fn pad_geometry_fallbacks() {
    // Two equal rectangular SMD pads on one axis: a chip, kind from the reference.
    let pads = vec![smd("1", -0.5, 0.0, 0.6, 0.5), smd("2", 0.5, 0.0, 0.6, 0.5)];
    let c = classify(&part("proj:ODD", "C12", None, None), &pads);
    assert_eq!(
        (c.family, c.kind, c.rule),
        (Family::Chip, "capacitor", "geom-2pad")
    );
    assert!((c.confidence - 0.5).abs() < 1e-6);
    let c = classify(&part("proj:ODD", "R7", None, None), &pads);
    assert_eq!(c.kind, "resistor");
    let c = classify(&part("proj:ODD", "FB3", None, None), &pads);
    assert_eq!(c.kind, "bead");
    // Two rows reaching beyond the fab box: gull-wing; inside it: no-lead.
    let rows = two_rows(8, 1.27, 2.475, 1.95, 0.6);
    let c = classify(&part("proj:ODD", "U1", rect(3.9, 4.9), None), &rows);
    assert_eq!((c.family, c.rule), (Family::Gullwing2, "geom-rows2"));
    let c = classify(&part("proj:ODD", "U1", rect(7.5, 7.5), None), &rows);
    assert_eq!((c.family, c.rule), (Family::Nolead, "geom-rows2"));
    // Four rows: QFP beyond, no-lead inside.
    let quad = four_rows(32, 0.5, 4.1, 1.4, 0.3);
    let c = classify(&part("proj:ODD", "U1", rect(7.0, 7.0), None), &quad);
    assert_eq!((c.family, c.rule), (Family::Qfp, "geom-rows4"));
    let c = classify(&part("proj:ODD", "U1", rect(10.0, 10.0), None), &quad);
    assert_eq!((c.family, c.rule), (Family::Nolead, "geom-rows4"));
    // A 16 x 16 ball grid.
    let c = classify(
        &part("proj:ODD", "U1", rect(17.0, 17.0), None),
        &grid(16, 1.0, 0.5),
    );
    assert_eq!((c.family, c.rule), (Family::Bga, "geom-grid"));
    // A 2.54 mm THT row.
    let row: Vec<PadIn> = (0..6)
        .map(|i| tht(&(i + 1).to_string(), 0.0, i as f64 * 2.54, 1.7))
        .collect();
    let c = classify(&part("proj:ODD", "J1", None, None), &row);
    assert_eq!((c.family, c.rule), (Family::PinHeader, "geom-254"));
    // No pads: nobody; no pads with a shown model and a fab box: box (review amendment).
    let c = classify(&part("proj:ODD", "M1", None, None), &[]);
    assert_eq!((c.family, c.rule), (Family::Nobody, "geom-nopads"));
    let mut m = with_model("proj:ODD", "${KIPRJMOD}/module.step");
    m.fab = rect(20.0, 10.0);
    let c = classify(&m, &[]);
    assert_eq!((c.family, c.rule), (Family::Box, "review-nopads-model"));
    m.attr |= part_attr::MODELS_HIDDEN;
    assert_eq!(classify(&m, &[]).family, Family::Nobody);
    // One pad and no model: nobody.
    let c = classify(
        &part("proj:ODD", "X1", None, None),
        &[smd("1", 0.0, 0.0, 1.0, 1.0)],
    );
    assert_eq!((c.family, c.rule), (Family::Nobody, "geom-single"));
    // Nothing recognisable: box.
    let odd: Vec<PadIn> = (0..5)
        .map(|i| {
            tht(
                &(i + 1).to_string(),
                i as f64 * 3.3,
                (i % 2) as f64 * 1.7,
                1.5,
            )
        })
        .collect();
    let c = classify(&part("proj:Valve", "V1", rect(20.0, 20.0), None), &odd);
    assert_eq!((c.family, c.rule), (Family::Box, "fallback"));
    assert_eq!(c.confidence, 0.0);
}

#[test]
fn review_amendments() {
    // Edge fingers: every pad `connect`, no model.
    let fingers: Vec<PadIn> = (0..8)
        .map(|i| {
            pad(
                &(i + 1).to_string(),
                i as f64,
                0.0,
                0.6,
                3.0,
                PadKind3::Connect,
                PadShape3::Rect,
            )
        })
        .collect();
    let c = classify(
        &part("proj:USB_A_PCB_traces_small", "J1", None, None),
        &fingers,
    );
    assert_eq!((c.family, c.rule), (Family::Nobody, "review-connect"));
    // The same pads with a model are not fingers (the name decides).
    let mut withm = part("proj:USB_A_PCB_traces_small", "J1", None, None);
    withm.model = "x.step".into();
    assert_eq!(classify(&withm, &fingers).family, Family::ShellConnector);
    for (lib, fam) in [
        ("video:sim72", Family::HousingConnector),
        (
            "jetson:Bus_M.2_Socket_Key_E_TE_2199230-6",
            Family::HousingConnector,
        ),
        ("cm5:M.2 M Key socket_2230_2242", Family::HousingConnector),
        ("Diode_SMD:D_SOT-23_ANK", Family::Sot),
        (
            "Inductor_THT:L_Radial_D7.8mm_P5.00mm_Fastron_07HCP",
            Family::ElecCan,
        ),
        ("wren:TPS127", Family::Nobody),
    ] {
        assert_eq!(
            classify(&part(lib, "U1", None, None), &[]).family,
            fam,
            "{lib}"
        );
    }
    // Crystal kind by the pads.
    let hc18 = vec![tht("1", -2.45, 0.0, 1.5), tht("2", 2.45, 0.0, 1.5)];
    let c = classify(
        &part("Crystal:Crystal_HC18-U_Vertical", "Y1", None, None),
        &hc18,
    );
    assert_eq!((c.family, c.kind), (Family::Crystal, "tht"));
    let c = classify(
        &part("Crystal:Crystal_HC49-U_Vertical", "Y1", None, None),
        &[smd("1", 0.0, 0.0, 1.0, 1.0)],
    );
    assert_eq!(c.kind, "smd");
    // Chip kind from the reference when the name gives none.
    let c = classify(&part("lib:1608_C", "C12", None, None), &[]);
    assert_eq!((c.family, c.kind), (Family::Chip, "capacitor"));
    for (r, k) in [
        ("R3", "resistor"),
        ("RN1", "resistor"),
        ("L2", "inductor"),
        ("FB1", "bead"),
        ("D4", "diode"),
        ("LED1", "led"),
        ("F1", "fuse"),
        ("Q9", "capacitor"),
    ] {
        assert_eq!(
            classify(&part("lib:0603", r, None, None), &[]).kind,
            k,
            "{r}"
        );
    }
}

#[test]
fn coax_sma_amendment() {
    for lib in [
        "Connector_Coaxial:SMA_Amphenol_132134_Vertical",
        "Connector_Coaxial:SMA_Samtec_SMA-J-P-H-ST-EM1_EdgeMount",
        "Connector_Coaxial:SMB_Jack_Vertical",
    ] {
        let c = classify(&part(lib, "J1", None, None), &[]);
        assert_eq!(
            (c.family, c.rule),
            (Family::Coax, "parts3d-coax-sma"),
            "{lib}"
        );
    }
    // The diode packages keep their family.
    for lib in [
        "lib:SMA",
        "easyeda2kicad:SMB_L4.4-W3.6-LS5.3-RD",
        "Diode_SMD:D_SMA",
    ] {
        assert_eq!(
            classify(&part(lib, "D1", None, None), &[]).family,
            Family::MoldedDiode,
            "{lib}"
        );
    }
}

#[test]
fn every_family_has_a_synthetic_fixture() {
    let fx = common::family_fixtures(1.0);
    let mut seen = std::collections::BTreeSet::new();
    for (want, p, pads) in &fx {
        let c = classify(p, pads);
        assert_eq!(c.family.name(), *want, "{}", p.lib_id);
        seen.insert(*want);
    }
    assert_eq!(seen.len(), 27, "every family of FAMILY_NAMES");
}
