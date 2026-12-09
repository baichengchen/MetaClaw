//! Regressions found by the independent referee (2026-11-15): footprints whose fab graphics are only a tiny
//! mark, leaded packages with no usable outline, a chip type median out of its size's range, and a vendor-
//! prefixed no-lead name.

mod common;

use common::{part, smd, two_rows};
use metaclaw_kicad_parts3d::dims::{body_rect, inner_rect};
use metaclaw_kicad_parts3d::{Family, build_part, classify, height_of, instance_flag as flag};

/// easyeda2kicad's TSSOP-20 (One-Air-Max U4): a 0.06 mm fab circle, no courtyard, two rows of pads.
fn tssop_with_a_fab_dot() -> (
    metaclaw_kicad_parts3d::PartIn,
    Vec<metaclaw_kicad_parts3d::PadIn>,
) {
    let pads: Vec<_> = two_rows(20, 0.65, 2.87, 1.74, 0.36)
        .into_iter()
        .map(|mut p| {
            // two_rows puts rows at +-x along x with the pad long side in x
            p.size = [1.74, 0.36];
            p
        })
        .collect();
    let p = part(
        "easyeda2kicad:TSSOP-20_L6.5-W4.4-P0.65-LS6.4-BL",
        "U4",
        Some([-3.28, -3.23, -3.22, -3.17]),
        None,
    );
    (p, pads)
}

#[test]
fn a_fab_dot_is_not_a_body() {
    let (p, pads) = tssop_with_a_fab_dot();
    let r = body_rect(&p, &pads, false).expect("a body");
    assert!(
        r.w() > 5.0 && r.h() > 5.0,
        "body {} x {} from a 0.06 mm fab dot",
        r.w(),
        r.h()
    );
}

#[test]
fn leaded_package_without_outline_keeps_its_leads() {
    let (p, pads) = tssop_with_a_fab_dot();
    let g = build_part(&p, &pads);
    assert_eq!(g.class.family, Family::Gullwing2);
    let leads = g.insts.iter().filter(|i| i.flags & flag::LEAD != 0).count();
    assert_eq!(leads, 20, "one lead per pad");
    let r = inner_rect(&pads).expect("inner rectangle");
    assert!(
        (r.x0 + 2.0).abs() < 1e-9 && (r.x1 - 2.0).abs() < 1e-9,
        "{r:?}"
    );
}

#[test]
fn chip_type_median_stays_inside_its_size_range() {
    // `D_0402` has no (D, 0402) row; the diode median is 0.88 mm, every 0402 model is at most 0.5 mm.
    let p = part(
        "footprints:D_0402",
        "D4",
        Some([-0.5, -0.3, 0.5, 0.3]),
        None,
    );
    let pads = vec![smd("1", -0.5, 0.0, 0.6, 0.6), smd("2", 0.5, 0.0, 0.6, 0.6)];
    let c = classify(&p, &pads);
    assert_eq!(c.family, Family::Chip);
    let h = height_of(&p, &pads, &c);
    assert!(h.mm <= 0.5 + 1e-9, "height {}", h.mm);
}

#[test]
fn chip_led_size_from_the_body_bounds_its_height() {
    // StickHub D15: no size word in the name; the LED type median is 2.0 mm, a 1608 LED is under 1.1 mm.
    let p = part(
        "footprints:Duo_LED_1.6x0.8_Kingbright_APHB1608LZGKSURKC",
        "D15",
        Some([-0.8, -0.4, 0.8, 0.4]),
        None,
    );
    let pads = vec![
        smd("1", -0.65, -0.2, 0.5, 0.3),
        smd("2", 0.65, -0.2, 0.5, 0.3),
        smd("3", 0.65, 0.2, 0.5, 0.3),
        smd("4", -0.65, 0.2, 0.5, 0.3),
    ];
    let c = classify(&p, &pads);
    assert_eq!(c.family, Family::ChipLed);
    let h = height_of(&p, &pads, &c);
    assert!(h.mm <= 1.1, "1608 LED height {}", h.mm);
}

#[test]
fn ipc_polarised_radial_is_a_can() {
    // vme-wren C117: drawn as a red film box before; KiCad shows a blue electrolytic can.
    let p = part(
        "wren:CAPPR350-850X700_A",
        "C117",
        Some([-4.25, -4.25, 4.25, 4.25]),
        None,
    );
    let pads = vec![
        common::tht("1", -1.75, 0.0, 1.4),
        common::tht("2", 1.75, 0.0, 1.4),
    ];
    let c = classify(&p, &pads);
    assert_eq!(c.family, Family::ElecCan);
    let h = height_of(&p, &pads, &c);
    assert!((h.mm - 7.0).abs() < 1e-9, "height {}", h.mm);
}

#[test]
fn smd_crystal_without_a_variant_row_is_flat() {
    let p = part(
        "footprints:Crystal_4-SMD_2.5x2mm",
        "Y1",
        Some([-1.25, -1.0, 1.25, 1.0]),
        None,
    );
    let pads = vec![
        smd("1", -0.85, 0.65, 0.9, 0.8),
        smd("2", 0.85, 0.65, 0.9, 0.8),
        smd("3", 0.85, -0.65, 0.9, 0.8),
        smd("4", -0.85, -0.65, 0.9, 0.8),
    ];
    let c = classify(&p, &pads);
    assert_eq!(c.family, Family::Crystal);
    let h = height_of(&p, &pads, &c);
    assert!(h.mm < 1.0, "2520 crystal height {}", h.mm);
}

#[test]
fn fine_pitch_housing_is_not_a_tower() {
    let p = part(
        "footprints:JST_SH_SM04B-SRSS-TB_1x04-1MP_P1.00mm_Horizontal",
        "J7",
        Some([-3.0, -2.0, 3.0, 2.0]),
        None,
    );
    let mut pads: Vec<_> = (0..4)
        .map(|i| smd(&(i + 1).to_string(), -1.5 + i as f64, 2.0, 0.6, 1.55))
        .collect();
    pads.push(smd("MP", -2.8, -1.9, 1.2, 1.8));
    pads.push(smd("MP", 2.8, -1.9, 1.2, 1.8));
    let c = classify(&p, &pads);
    assert_eq!(c.family, Family::HousingConnector);
    let h = height_of(&p, &pads, &c);
    assert!(h.mm <= 3.0 + 1e-9, "JST SH height {}", h.mm);
}

#[test]
fn vendor_prefixed_son_is_no_lead() {
    let p = part(
        "Package_SON:Winbond_USON-8-1EP_3x2mm_P0.5mm_EP0.2x1.6mm",
        "U4",
        Some([-1.5, -1.0, 1.5, 1.0]),
        None,
    );
    let mut pads = two_rows(8, 0.5, 1.4, 0.6, 0.25);
    pads.push(smd("9", 0.0, 0.0, 0.2, 1.6));
    let c = classify(&p, &pads);
    assert_eq!(c.family, Family::Nolead);
    let h = height_of(&p, &pads, &c);
    assert!(h.mm < 0.7, "USON height {}", h.mm);
}
