//! Synthetic footprints written for the tests: one per family, at a scale factor, in the part frame.
#![allow(dead_code)]

use metaclaw_kicad_parts3d::input::{pad_number_bits, part_attr};
use metaclaw_kicad_parts3d::{PadIn, PadKind3, PadShape3, PartIn, PartsInput};

pub fn pad(n: &str, x: f64, y: f64, w: f64, h: f64, kind: PadKind3, shape: PadShape3) -> PadIn {
    PadIn {
        at: [x, y],
        size: [w, h],
        angle: 0.0,
        drill: if kind == PadKind3::Tht || kind == PadKind3::Npth {
            [0.8 * w.min(h), 0.8 * w.min(h)]
        } else {
            [0.0, 0.0]
        },
        rratio: if shape == PadShape3::RoundRect {
            0.25
        } else {
            0.0
        },
        kind,
        shape,
        layers: if kind == PadKind3::Smd { 1 } else { 3 },
        number: pad_number_bits(n),
    }
}

pub fn smd(n: &str, x: f64, y: f64, w: f64, h: f64) -> PadIn {
    pad(n, x, y, w, h, PadKind3::Smd, PadShape3::RoundRect)
}

pub fn tht(n: &str, x: f64, y: f64, d: f64) -> PadIn {
    pad(n, x, y, d, d, PadKind3::Tht, PadShape3::Circle)
}

pub fn rect(w: f64, h: f64) -> Option<[f64; 4]> {
    Some([-w / 2.0, -h / 2.0, w / 2.0, h / 2.0])
}

pub fn part(lib: &str, reference: &str, fab: Option<[f64; 4]>, crt: Option<[f64; 4]>) -> PartIn {
    PartIn {
        item: 0,
        lib_id: lib.to_string(),
        model: String::new(),
        value: String::new(),
        reference: reference.to_string(),
        at: [0.0, 0.0],
        rotation: 0.0,
        side: 1,
        z_base: 1.6,
        z_far: 0.0,
        fab,
        courtyard: crt,
        pads: 0..0,
        attr: part_attr::SMD,
    }
}

/// Two rows of `n / 2` pads (gull-wing or no-lead), pitch `p`, centres at +-`x`.
pub fn two_rows(n: usize, p: f64, x: f64, w: f64, h: f64) -> Vec<PadIn> {
    let k = n / 2;
    let y0 = -(k as f64 - 1.0) * p / 2.0;
    let mut v = Vec::new();
    for i in 0..k {
        v.push(smd(&(i + 1).to_string(), -x, y0 + i as f64 * p, w, h));
    }
    for i in 0..k {
        v.push(smd(&(k + i + 1).to_string(), x, -y0 - i as f64 * p, w, h));
    }
    v
}

/// Four rows of `n / 4` pads around a square, pitch `p`, centres at +-`x`.
pub fn four_rows(n: usize, p: f64, x: f64, w: f64, h: f64) -> Vec<PadIn> {
    let k = n / 4;
    let o = -(k as f64 - 1.0) * p / 2.0;
    let mut v = Vec::new();
    let mut num = 1;
    for i in 0..k {
        v.push(smd(&num.to_string(), -x, o + i as f64 * p, w, h));
        num += 1;
    }
    for i in 0..k {
        let mut q = smd(&num.to_string(), o + i as f64 * p, x, w, h);
        q.angle = 90.0;
        v.push(q);
        num += 1;
    }
    for i in 0..k {
        v.push(smd(&num.to_string(), x, -o - i as f64 * p, w, h));
        num += 1;
    }
    for i in 0..k {
        let mut q = smd(&num.to_string(), -o - i as f64 * p, -x, w, h);
        q.angle = 90.0;
        v.push(q);
        num += 1;
    }
    v
}

/// A grid of n x n circular pads, pitch `p`, numbered A1, A2, ...
pub fn grid(n: usize, p: f64, d: f64) -> Vec<PadIn> {
    let o = -(n as f64 - 1.0) * p / 2.0;
    let mut v = Vec::new();
    for r in 0..n {
        for c in 0..n {
            let row = (b'A' + (r % 26) as u8) as char;
            v.push(pad(
                &format!("{row}{}", c + 1),
                o + c as f64 * p,
                o + r as f64 * p,
                d,
                d,
                PadKind3::Smd,
                PadShape3::Circle,
            ));
        }
    }
    v
}

/// One synthetic footprint of every family at scale `s` (1 = typical size): (family name, part, pads).
pub fn family_fixtures(s: f64) -> Vec<(&'static str, PartIn, Vec<PadIn>)> {
    let mut v: Vec<(&'static str, PartIn, Vec<PadIn>)> = Vec::new();
    let thp = |mut p: PartIn| {
        p.attr = part_attr::THROUGH_HOLE;
        p
    };
    v.push((
        "chip",
        part(
            "Resistor_SMD:R_0603_1608Metric",
            "R1",
            rect(1.6 * s, 0.8 * s),
            rect(2.96 * s, 1.46 * s),
        ),
        vec![
            smd("1", -0.825 * s, 0.0, 0.8 * s, 0.95 * s),
            smd("2", 0.825 * s, 0.0, 0.8 * s, 0.95 * s),
        ],
    ));
    v.push((
        "chip_led",
        part(
            "LED_SMD:LED_0603_1608Metric",
            "D1",
            rect(1.6 * s, 0.8 * s),
            rect(2.96 * s, 1.46 * s),
        ),
        vec![
            smd("1", -0.79 * s, 0.0, 0.8 * s, 0.95 * s),
            smd("2", 0.79 * s, 0.0, 0.8 * s, 0.95 * s),
        ],
    ));
    v.push((
        "molded_diode",
        part(
            "Diode_SMD:D_SOD-123",
            "D2",
            rect(2.7 * s, 1.6 * s),
            rect(4.7 * s, 2.0 * s),
        ),
        vec![
            smd("1", -1.65 * s, 0.0, 0.9 * s, 1.2 * s),
            smd("2", 1.65 * s, 0.0, 0.9 * s, 1.2 * s),
        ],
    ));
    v.push((
        "tantalum",
        part(
            "Capacitor_Tantalum_SMD:CP_EIA-3528-21_Kemet-B",
            "C9",
            rect(3.5 * s, 2.8 * s),
            rect(4.6 * s, 3.2 * s),
        ),
        vec![
            smd("1", -1.5 * s, 0.0, 1.4 * s, 2.3 * s),
            smd("2", 1.5 * s, 0.0, 1.4 * s, 2.3 * s),
        ],
    ));
    v.push((
        "sot",
        part(
            "Package_TO_SOT_SMD:SOT-23",
            "Q1",
            rect(1.6 * s, 2.9 * s),
            rect(4.1 * s, 3.4 * s),
        ),
        vec![
            smd("1", -1.1375 * s, -0.95 * s, 1.325 * s, 0.6 * s),
            smd("2", -1.1375 * s, 0.95 * s, 1.325 * s, 0.6 * s),
            smd("3", 1.1375 * s, 0.0, 1.325 * s, 0.6 * s),
        ],
    ));
    let dpak = vec![
        smd("1", -2.3 * s, 3.0 * s, 1.0 * s, 1.5 * s),
        smd("3", 2.3 * s, 3.0 * s, 1.0 * s, 1.5 * s),
        smd("2", 0.0, -1.5 * s, 3.4 * s, 3.2 * s),
    ];
    v.push((
        "dpak",
        part(
            "Package_TO_SOT_SMD:SOT-223-3_TabPin2",
            "U9",
            rect(6.5 * s, 3.5 * s),
            rect(7.4 * s, 8.0 * s),
        ),
        dpak,
    ));
    v.push((
        "gullwing2",
        part(
            "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
            "U1",
            rect(3.9 * s, 4.9 * s),
            rect(7.4 * s, 5.4 * s),
        ),
        two_rows(8, 1.27 * s, 2.475 * s, 1.95 * s, 0.6 * s),
    ));
    v.push((
        "qfp",
        part(
            "Package_QFP:LQFP-48_7x7mm_P0.5mm",
            "U2",
            rect(7.0 * s, 7.0 * s),
            rect(9.7 * s, 9.7 * s),
        ),
        four_rows(48, 0.5 * s, 4.1625 * s, 1.475 * s, 0.3 * s),
    ));
    let mut qfn = four_rows(16, 0.5 * s, 1.45 * s, 0.7 * s, 0.25 * s);
    qfn.push(smd("17", 0.0, 0.0, 1.6 * s, 1.6 * s));
    v.push((
        "nolead",
        part(
            "Package_DFN_QFN:QFN-16-1EP_3x3mm_P0.5mm",
            "U3",
            rect(3.0 * s, 3.0 * s),
            rect(3.6 * s, 3.6 * s),
        ),
        qfn,
    ));
    v.push((
        "bga",
        part(
            "Package_BGA:BGA-64_8x8mm_Layout8x8_P0.8mm",
            "U4",
            rect(8.0 * s, 8.0 * s),
            rect(9.0 * s, 9.0 * s),
        ),
        grid(8, 0.8 * s, 0.4 * s),
    ));
    v.push((
        "crystal",
        part(
            "Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm",
            "Y1",
            rect(3.2 * s, 2.5 * s),
            rect(4.1 * s, 3.4 * s),
        ),
        vec![
            smd("1", -1.1 * s, 0.8 * s, 1.4 * s, 1.2 * s),
            smd("2", 1.1 * s, 0.8 * s, 1.4 * s, 1.2 * s),
            smd("3", 1.1 * s, -0.8 * s, 1.4 * s, 1.2 * s),
            smd("4", -1.1 * s, -0.8 * s, 1.4 * s, 1.2 * s),
        ],
    ));
    v.push((
        "power_inductor",
        part(
            "Inductor_SMD:L_Coilcraft_XAL7070-XXX",
            "L1",
            rect(7.0 * s, 7.0 * s),
            rect(8.0 * s, 8.0 * s),
        ),
        vec![
            smd("1", -2.9 * s, 0.0, 1.6 * s, 6.0 * s),
            smd("2", 2.9 * s, 0.0, 1.6 * s, 6.0 * s),
        ],
    ));
    v.push((
        "elec_can",
        part(
            "Capacitor_SMD:CP_Elec_6.3x7.7",
            "C1",
            rect(6.6 * s, 6.6 * s),
            rect(8.0 * s, 7.0 * s),
        ),
        vec![
            smd("1", -2.7 * s, 0.0, 3.5 * s, 1.6 * s),
            smd("2", 2.7 * s, 0.0, 3.5 * s, 1.6 * s),
        ],
    ));
    v.push((
        "pin_header",
        thp(part(
            "Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical",
            "J1",
            Some([-1.27 * s, -1.27 * s, 1.27 * s, 8.89 * s]),
            Some([-1.8 * s, -1.8 * s, 1.8 * s, 9.4 * s]),
        )),
        (0..4)
            .map(|i| tht(&(i + 1).to_string(), 0.0, i as f64 * 2.54 * s, 1.7 * s))
            .collect(),
    ));
    v.push((
        "housing_connector",
        thp(part(
            "Connector_JST:JST_XH_B2B-XH-A_1x02_P2.50mm_Vertical",
            "J2",
            Some([-2.45 * s, -2.35 * s, 4.95 * s, 3.4 * s]),
            None,
        )),
        vec![tht("1", 0.0, 0.0, 1.7 * s), tht("2", 2.5 * s, 0.0, 1.7 * s)],
    ));
    v.push((
        "shell_connector",
        part(
            "Connector_USB:USB_C_Receptacle_GCT_USB4085",
            "J3",
            rect(8.94 * s, 7.3 * s),
            None,
        ),
        (0..12)
            .map(|i| {
                smd(
                    &(i + 1).to_string(),
                    (i as f64 - 5.5) * 0.5 * s,
                    -4.0 * s,
                    0.3 * s,
                    1.1 * s,
                )
            })
            .collect(),
    ));
    v.push((
        "coax",
        part(
            "Connector_Coaxial:U.FL_Hirose_U.FL-R-SMT-1_Vertical",
            "J4",
            rect(2.6 * s, 2.6 * s),
            rect(3.6 * s, 4.2 * s),
        ),
        vec![
            smd("1", 0.0, 1.5 * s, 1.0 * s, 1.0 * s),
            smd("2", -1.475 * s, 0.0, 1.05 * s, 2.2 * s),
            smd("2", 1.475 * s, 0.0, 1.05 * s, 2.2 * s),
        ],
    ));
    v.push((
        "ffc",
        part("lib:FFC_0.5mm_10pin", "J5", None, rect(8.0 * s, 5.0 * s)),
        (0..10)
            .map(|i| {
                smd(
                    &(i + 1).to_string(),
                    (i as f64 - 4.5) * 0.5 * s,
                    -2.0 * s,
                    0.3 * s,
                    1.0 * s,
                )
            })
            .collect(),
    ));
    v.push((
        "terminal_block",
        thp(part(
            "TerminalBlock_Phoenix:TerminalBlock_Phoenix_MKDS-1,5-2_1x02_P5.00mm_Horizontal",
            "J6",
            Some([-2.5 * s, -4.0 * s, 7.5 * s, 4.0 * s]),
            None,
        )),
        vec![tht("1", 0.0, 0.0, 2.6 * s), tht("2", 5.0 * s, 0.0, 2.6 * s)],
    ));
    v.push((
        "switch",
        part(
            "Button_Switch_SMD:SW_Push_1P1T_NO_6x6mm",
            "SW1",
            rect(6.0 * s, 6.0 * s),
            None,
        ),
        vec![
            smd("1", -3.975 * s, -2.25 * s, 1.55 * s, 1.3 * s),
            smd("2", 3.975 * s, -2.25 * s, 1.55 * s, 1.3 * s),
            smd("3", -3.975 * s, 2.25 * s, 1.55 * s, 1.3 * s),
            smd("4", 3.975 * s, 2.25 * s, 1.55 * s, 1.3 * s),
        ],
    ));
    v.push((
        "trimmer",
        thp(part(
            "Potentiometer_THT:Potentiometer_Bourns_3296W_Vertical",
            "RV1",
            Some([-4.8 * s, -3.1 * s, 4.8 * s, 3.1 * s]),
            None,
        )),
        vec![
            tht("1", -2.54 * s, 0.0, 1.5 * s),
            tht("2", 0.0, 0.0, 1.5 * s),
            tht("3", 2.54 * s, 0.0, 1.5 * s),
        ],
    ));
    let mut dip = Vec::new();
    for i in 0..4 {
        dip.push(tht(
            &(i + 1).to_string(),
            -3.81 * s,
            (i as f64 - 1.5) * 2.54 * s,
            1.6 * s,
        ));
    }
    for i in 0..4 {
        dip.push(tht(
            &(i + 5).to_string(),
            3.81 * s,
            (1.5 - i as f64) * 2.54 * s,
            1.6 * s,
        ));
    }
    v.push((
        "dip",
        thp(part(
            "Package_DIP:DIP-8_W7.62mm",
            "U5",
            rect(6.35 * s, 10.16 * s),
            None,
        )),
        dip,
    ));
    v.push((
        "to_tht",
        thp(part(
            "Package_TO_SOT_THT:TO-220-3_Vertical",
            "Q2",
            Some([-2.46 * s, -3.15 * s, 7.54 * s, 1.25 * s]),
            None,
        )),
        vec![
            tht("1", 0.0, 0.0, 1.9 * s),
            tht("2", 2.54 * s, 0.0, 1.9 * s),
            tht("3", 5.08 * s, 0.0, 1.9 * s),
        ],
    ));
    v.push((
        "axial",
        thp(part(
            "Resistor_THT:R_Axial_DIN0207_L6.3mm_D2.5mm_P10.16mm_Horizontal",
            "R2",
            Some([1.93 * s, -1.25 * s, 8.23 * s, 1.25 * s]),
            None,
        )),
        vec![
            tht("1", 0.0, 0.0, 1.6 * s),
            tht("2", 10.16 * s, 0.0, 1.6 * s),
        ],
    ));
    v.push((
        "radial_disc",
        thp(part(
            "Capacitor_THT:C_Disc_D5.0mm_W2.5mm_P5.00mm",
            "C2",
            Some([0.0, -1.25 * s, 5.0 * s, 1.25 * s]),
            None,
        )),
        vec![tht("1", 0.0, 0.0, 1.6 * s), tht("2", 5.0 * s, 0.0, 1.6 * s)],
    ));
    v.push((
        "box",
        thp({
            // A shown model the rules do not know: today's box (without any model KiCad draws nothing, and
            // so does the crate).
            let mut p = part(
                "lib:Valve_ECC83",
                "V1",
                Some([-10.0 * s, -10.0 * s, 10.0 * s, 10.0 * s]),
                None,
            );
            p.model = "${KIPRJMOD}/3d/valve.step".to_string();
            p
        }),
        (0..9)
            .map(|i| {
                let a = (i as f64 * 36.0).to_radians();
                tht(
                    &(i + 1).to_string(),
                    6.0 * s * a.cos(),
                    6.0 * s * a.sin(),
                    1.8 * s,
                )
            })
            .collect(),
    ));
    v.push((
        "nobody",
        part(
            "MountingHole:MountingHole_3.2mm_M3",
            "H1",
            None,
            Some([-3.45 * s, -3.45 * s, 3.45 * s, 3.45 * s]),
        ),
        vec![pad(
            "",
            0.0,
            0.0,
            3.2 * s,
            3.2 * s,
            PadKind3::Npth,
            PadShape3::Circle,
        )],
    ));
    v
}

/// One input holding the given parts (item ids 1, 2, ...).
pub fn input_of(parts: &[(PartIn, Vec<PadIn>)]) -> PartsInput {
    let mut inp = PartsInput::default();
    for (i, (p, pads)) in parts.iter().enumerate() {
        let mut q = p.clone();
        let a = inp.pads.len() as u32;
        inp.pads.extend(pads.iter().cloned());
        q.pads = a..inp.pads.len() as u32;
        q.item = i as u32 + 1;
        inp.parts.push(q);
    }
    inp
}

/// The recipe checks of DESIGN.md 7.3 on one part: every transform finite with det > 0; non-lead instances
/// inside the courtyard and the body (else the body rectangle + 0.3 mm), or the pads' box + 1.3 mm, in x, y; lead / through instances inside the pads'
/// box + 0.2 mm (or the body); z >= 0 except THROUGH; `top` = the highest point; every lead or terminal
/// overlapping a pad (THROUGH pins over a pad centre); the pin-1 dot in the quarter of pin 1; the triangle
/// budget. Returns the first problem.
pub fn check_geom(part: &PartIn, pads: &[PadIn], g: &PartGeom) -> Result<(), String> {
    use metaclaw_kicad_parts3d::dims::{Rect, pad_half, pin1};
    use metaclaw_kicad_parts3d::instance_flag as flag;
    use metaclaw_kicad_parts3d::mesh::{id, triangles_of};
    let tol = 1e-6;
    let tri: usize = g.insts.iter().map(|i| triangles_of(i.mesh)).sum();
    if tri > metaclaw_kicad_parts3d::recipes::PART_TRIANGLE_BUDGET {
        return Err(format!("{tri} triangles"));
    }
    let pads: Vec<PadIn> = pads
        .iter()
        .filter(|p| p.at.iter().chain(p.size.iter()).all(|v| v.is_finite()))
        .cloned()
        .collect();
    let body = g.rect;
    let crt = part.courtyard.and_then(Rect::of);
    let zone = match (crt, body) {
        (Some(c), Some(b)) => Rect {
            x0: c.x0.min(b.x0),
            y0: c.y0.min(b.y0),
            x1: c.x1.max(b.x1),
            y1: c.y1.max(b.y1),
        }
        .inflate(0.05),
        (Some(c), None) => c.inflate(0.05),
        (None, Some(b)) => b.inflate(0.3),
        (None, None) => Rect {
            x0: -1e9,
            y0: -1e9,
            x1: 1e9,
            y1: 1e9,
        },
    };
    let mut padbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in &pads {
        let (hx, hy) = pad_half(p);
        padbox[0] = padbox[0].min(p.at[0] - hx);
        padbox[1] = padbox[1].min(p.at[1] - hy);
        padbox[2] = padbox[2].max(p.at[0] + hx);
        padbox[3] = padbox[3].max(p.at[1] + hy);
    }
    // Housings drawn from the pads (pin headers): the pads' box + half a pitch (a footprint's own courtyard can
    // be anywhere, e.g. easyeda imports).
    let housing = Rect {
        x0: padbox[0] - 1.3,
        y0: padbox[1] - 1.3,
        x1: padbox[2] + 1.3,
        y1: padbox[3] + 1.3,
    };
    let mut top = 0.0f64;
    for (k, i) in g.insts.iter().enumerate() {
        let d = i.xf.det();
        if !(d > 0.0 && d.is_finite()) {
            return Err(format!("instance {k}: det {d}"));
        }
        if i.xf
            .m
            .iter()
            .flatten()
            .chain(i.xf.t.iter())
            .any(|v| !v.is_finite())
        {
            return Err(format!("instance {k}: not finite"));
        }
        let (lo, hi) = i.bounds();
        top = top.max(hi[2]);
        let through = i.flags & flag::THROUGH != 0;
        let lead = i.flags & flag::LEAD != 0;
        if !through && lo[2] < -tol {
            return Err(format!(
                "instance {k} (mesh {}): z {} below the seating plane",
                i.mesh, lo[2]
            ));
        }
        let inside = |r: &Rect| {
            lo[0] >= r.x0 - tol && lo[1] >= r.y0 - tol && hi[0] <= r.x1 + tol && hi[1] <= r.y1 + tol
        };
        if lead || through {
            let pb = Rect {
                x0: padbox[0] - 0.2,
                y0: padbox[1] - 0.2,
                x1: padbox[2] + 0.2,
                y1: padbox[3] + 0.2,
            };
            // Leads run from the body edge onto the pads: the box of both.
            let both = match body {
                Some(b) => Rect {
                    x0: pb.x0.min(b.x0 - 0.2),
                    y0: pb.y0.min(b.y0 - 0.2),
                    x1: pb.x1.max(b.x1 + 0.2),
                    y1: pb.y1.max(b.y1 + 0.2),
                },
                None => pb,
            };
            let ok = inside(&both);
            if !ok {
                return Err(format!(
                    "lead instance {k} (mesh {}) [{:.3} {:.3}]..[{:.3} {:.3}] outside the pads' box",
                    i.mesh, lo[0], lo[1], hi[0], hi[1]
                ));
            }
            let over = pads.iter().any(|p| {
                let (hx, hy) = pad_half(p);
                let (hx, hy) = (
                    hx.max(p.drill[0] / 2.0) + 0.05,
                    hy.max(p.drill[1] / 2.0) + 0.05,
                );
                if through {
                    let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
                    (c[0] - p.at[0]).abs() <= hx && (c[1] - p.at[1]).abs() <= hy
                } else {
                    lo[0] <= p.at[0] + hx
                        && hi[0] >= p.at[0] - hx
                        && lo[1] <= p.at[1] + hy
                        && hi[1] >= p.at[1] - hy
                }
            });
            // Wires of axial parts run between the pads; their vertical legs are THROUGH.
            if !over && i.mesh != id::CYL8 {
                return Err(format!(
                    "{}: lead instance {k} (mesh {}, flags {}) [{:.3} {:.3}]..[{:.3} {:.3}] over no pad",
                    g.class.family.name(),
                    i.mesh,
                    i.flags,
                    lo[0],
                    lo[1],
                    hi[0],
                    hi[1]
                ));
            }
        } else if !inside(&zone) && !inside(&housing) {
            return Err(format!(
                "instance {k} (mesh {}) [{:.3} {:.3}]..[{:.3} {:.3}] outside the courtyard [{:.3} {:.3}]..[{:.3} {:.3}]",
                i.mesh, lo[0], lo[1], hi[0], hi[1], zone.x0, zone.y0, zone.x1, zone.y1
            ));
        }
        if i.flags & flag::MARK != 0
            && i.mesh == id::DISC
            && let (Some(b), Some(p1)) = (body, pin1(&pads))
        {
            let p = &pads[p1];
            let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
            let on = |pc: f64, mc: f64, mid: f64, half: f64| {
                (pc - mid).abs() < 0.05 * half || (pc - mid).signum() == (mc - mid).signum()
            };
            if !(on(p.at[0], c[0], b.cx(), b.w()) && on(p.at[1], c[1], b.cy(), b.h())) {
                return Err(format!(
                    "pin-1 mark at {c:?} not in the quarter of pin 1 at {:?}",
                    p.at
                ));
            }
        }
    }
    if (top - g.top).abs() > 1e-9 {
        return Err(format!("top {} but instances reach {top}", g.top));
    }
    Ok(())
}

pub use metaclaw_kicad_parts3d::PartGeom;

/// Live parts of a scene by item: (record, family, sorted instance records per batch).
pub type LiveView = std::collections::BTreeMap<u32, ([f32; 8], u8, Vec<(usize, Vec<u32>)>)>;

/// The live parts and their instances, matched by item id (part indices and order aside; instances as sorted
/// lists per batch; floats rounded to 1e-5 mm for the comparison).
pub fn live_view(a: &metaclaw_kicad_parts3d::PartsArrays) -> LiveView {
    use metaclaw_kicad_parts3d::part_flag;
    let mut v = LiveView::new();
    let n = a.table.part_item.len();
    let mut per: Vec<Vec<(usize, Vec<u32>)>> = vec![Vec::new(); n];
    for (b, bm) in a.meta.batches.iter().enumerate() {
        for k in bm.first..bm.first + bm.count {
            let k = k as usize;
            let part = a.inst.instance_part[k] as usize;
            let mut rec: Vec<u32> = a.inst.instances[k * 12..k * 12 + 12]
                .iter()
                .map(|x| ((*x as f64) * 1e5).round() as i64 as u32)
                .collect();
            rec.extend(
                a.inst.instance_class[k * 4..k * 4 + 4]
                    .iter()
                    .map(|c| *c as u32),
            );
            rec.push(a.inst.instance_item[k]);
            per[part].push((b, rec));
        }
    }
    for (i, mut list) in per.into_iter().enumerate() {
        let r: [f32; 8] = a.table.parts[i * 8..i * 8 + 8].try_into().unwrap();
        if (r[6] as u32) & part_flag::DELETED as u32 != 0 {
            continue;
        }
        list.sort();
        v.insert(a.table.part_item[i], (r, a.table.part_family[i], list));
    }
    v
}

/// Apply a delta to arrays held by a page (the page rules of INTERFACE.md 4), giving the arrays the page would
/// draw: the meshes stay, the part table is replaced, each changed batch's instances replaced.
pub fn apply_delta(
    a: &metaclaw_kicad_parts3d::PartsArrays,
    d: &metaclaw_kicad_parts3d::PartsDelta,
) -> metaclaw_kicad_parts3d::PartsArrays {
    use metaclaw_kicad_parts3d::scene::InstanceArrays;
    let mut out = a.clone();
    out.table = d.table.clone();
    // Per batch: the instance arrays now drawn.
    let mut batches: Vec<InstanceArrays> = Vec::new();
    for bm in &a.meta.batches {
        let (f, c) = (bm.first as usize, bm.count as usize);
        batches.push(InstanceArrays {
            instances: a.inst.instances[f * 12..(f + c) * 12].to_vec(),
            instance_item: a.inst.instance_item[f..f + c].to_vec(),
            instance_part: a.inst.instance_part[f..f + c].to_vec(),
            instance_class: a.inst.instance_class[f * 4..(f + c) * 4].to_vec(),
        });
    }
    for ch in &d.meta.changed {
        let (f, c) = (ch.first as usize, ch.count as usize);
        batches[ch.batch as usize] = InstanceArrays {
            instances: d.inst.instances[f * 12..(f + c) * 12].to_vec(),
            instance_item: d.inst.instance_item[f..f + c].to_vec(),
            instance_part: d.inst.instance_part[f..f + c].to_vec(),
            instance_class: d.inst.instance_class[f * 4..(f + c) * 4].to_vec(),
        };
    }
    out.inst = InstanceArrays::default();
    let mut first = 0u32;
    for (b, x) in batches.iter().enumerate() {
        out.meta.batches[b].first = first;
        out.meta.batches[b].count = x.instance_item.len() as u32;
        first += x.instance_item.len() as u32;
        out.inst.instances.extend_from_slice(&x.instances);
        out.inst.instance_item.extend_from_slice(&x.instance_item);
        out.inst.instance_part.extend_from_slice(&x.instance_part);
        out.inst.instance_class.extend_from_slice(&x.instance_class);
    }
    assert_eq!(
        out.meta.batches, d.meta.batches,
        "delta batch list = the page's after applying it"
    );
    out
}

/// Assert that two views agree; the message lists the first differences.
pub fn assert_same(what: &str, got: &LiveView, want: &LiveView) {
    let mut diffs = Vec::new();
    for (item, w) in want {
        match got.get(item) {
            None => diffs.push(format!("item {item}: missing")),
            Some(g) => {
                let rec_ok =
                    g.0.iter()
                        .zip(w.0.iter())
                        .all(|(a, b)| (a - b).abs() <= 1e-5);
                if !rec_ok {
                    diffs.push(format!("item {item}: record {:?} vs {:?}", g.0, w.0));
                }
                if g.1 != w.1 {
                    diffs.push(format!("item {item}: family {} vs {}", g.1, w.1));
                }
                if g.2 != w.2 {
                    diffs.push(format!(
                        "item {item}: {} vs {} instances differ",
                        g.2.len(),
                        w.2.len()
                    ));
                }
            }
        }
    }
    for item in got.keys() {
        if !want.contains_key(item) {
            diffs.push(format!("item {item}: live but absent from the rebuild"));
        }
    }
    assert!(
        diffs.is_empty(),
        "{what}: {} differences: {:?}",
        diffs.len(),
        &diffs[..diffs.len().min(8)]
    );
}
