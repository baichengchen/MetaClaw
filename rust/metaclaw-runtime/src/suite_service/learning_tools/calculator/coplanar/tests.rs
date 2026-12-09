//! Reference numbers: `tmp/learning-cpw/PLAN.md` section 6 (live everythingRF
//! readings of 2026-11-12 and the settled model), `CPW-MODELS.md`, the
//! existing grounded id and the board service's Python function.
use super::super::{calculate as dispatch, lines, merge_runtime_definitions};
use super::*;

const MM: f64 = 1e-3;
const UM: f64 = 1e-6;
const INCH: f64 = 0.0254;
use Structure::{Cpw, Gcpw};

/// The everythingRF page defaults: FR-4 preset, 1 oz copper, 5 GHz.
fn page(structure: Structure) -> Input {
    Input {
        thickness: 34.79 * UM,
        frequency: Some(5e9),
        tan_delta: Some(0.02),
        resistivity: Some(1.72e-8),
        roughness: 0.4 * UM,
        ..Input::geometry(structure, MM, 0.3 * MM, 1.6 * MM, 4.4)
    }
}
fn bare(structure: Structure) -> Input {
    Input::geometry(structure, MM, 0.3 * MM, 1.6 * MM, 4.4)
}
#[track_caller]
fn close(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{actual} differs from {expected} by more than {relative} relative"
    );
}
/// `actual` rounds to the number a calculator page displayed.
#[track_caller]
fn shown(actual: f64, displayed: &str) {
    let decimals = displayed.split_once('.').map_or(0, |(_, d)| d.len());
    let half = 0.5 * 10f64.powi(-(decimals as i32));
    let expected: f64 = displayed.parse().unwrap();
    assert!(
        (actual - expected).abs() <= half * (1. + 1e-6),
        "{actual} does not display as {displayed}"
    );
}
fn codes(output: &Output) -> Vec<&'static str> {
    output.warnings.iter().map(|w| w.code).collect()
}
fn has(output: &Output, code: &str) -> bool {
    output.warnings.iter().any(|w| w.code == code)
}
fn frequency(output: &Output) -> &Frequency {
    output.frequency.as_ref().unwrap()
}
fn conductor_db_per_inch(output: &Output) -> f64 {
    output.conductor.as_ref().unwrap().alpha_db.unwrap() * INCH
}
fn dielectric_db_per_inch(output: &Output) -> f64 {
    output.dielectric_db.unwrap() * INCH
}
fn catalog() -> Value {
    let mut catalog = json!({"calculator_definitions":[],"calculator_argument_order":{}});
    merge_runtime_definitions(&mut catalog).unwrap();
    catalog
}
fn wire(id: &str, params: Value) -> Result<Value> {
    dispatch(&catalog(), &json!({"calculator":id,"params":params})).map(|v| v["result"].clone())
}

// --- Live everythingRF readings (PLAN section 6, R1-R10) -------------------

struct Reading {
    input: Input,
    /// Model values of section 6: zero thickness, with metal, at frequency.
    z: [f64; 3],
    live_z: [&'static str; 3],
    /// eps_t, eps(f).
    eps: Option<([f64; 2], [&'static str; 2])>,
    /// conductor, dielectric in dB/inch.
    loss: Option<([f64; 2], [&'static str; 2])>,
}
fn readings() -> Vec<(&'static str, Reading)> {
    vec![
        (
            "R1",
            Reading {
                input: page(Cpw),
                z: [64.29240263, 58.02943491, 57.88832555],
                live_z: ["64.292", "58.029", "57.888"],
                eps: Some(([2.493586935, 2.505758554], ["2.4936", "2.5058"])),
                loss: Some(([0.07332222055, 0.2846011699], ["0.07332", "0.2846"])),
            },
        ),
        (
            "R2",
            Reading {
                input: page(Gcpw),
                z: [59.97372739, 57.81537033, 57.68921263],
                live_z: ["59.974", "57.815", "57.689"],
                eps: Some(([2.625411917, 2.63690724], ["2.6254", "2.6369"])),
                loss: Some(([0.0752165526, 0.301597402], ["0.07522", "0.3016"])),
            },
        ),
        (
            "R3",
            Reading {
                input: Input {
                    ground_width: Some(2. * MM),
                    ..page(Gcpw)
                },
                z: [61.28010403, 59.03234648, 58.9029654],
                live_z: ["61.28", "59.032", "58.903"],
                eps: Some(([2.620141269, 2.631664254], ["2.6201", "2.6317"])),
                loss: Some(([0.07284200016, 0.3009307111], ["0.07284", "0.3009"])),
            },
        ),
        (
            "R4",
            Reading {
                input: Input {
                    ground_width: Some(2. * MM),
                    ..page(Cpw)
                },
                z: [65.20725488, 58.768796, 58.62845108],
                live_z: ["65.207", "58.769", "58.628"],
                eps: Some(([2.515892107, 2.52795162], ["2.5159", "2.528"])),
                loss: Some(([0.07139223873, 0.287525374], ["0.07139", "0.2875"])),
            },
        ),
        (
            "R5",
            Reading {
                input: Input {
                    gap: 2. * MM,
                    ..page(Gcpw)
                },
                z: [85.42897975, 84.70499313, 84.04020855],
                live_z: ["85.429", "84.705", "84.04"],
                eps: Some(([2.950644165, 2.997509849], ["2.951", "2.998"])),
                loss: None,
            },
        ),
        (
            "R8",
            Reading {
                input: Input {
                    width: 0.94091 * MM,
                    height: 0.508 * MM,
                    eps_r: 3.48,
                    ..page(Gcpw)
                },
                z: [51.31434236, 50.00010142, 49.96063047],
                live_z: ["51.314", "50", "49.961"],
                eps: Some(([2.398260535, 2.402051481], ["2.3983", "2.4021"])),
                loss: Some(([0.07291068322, 0.2934793587], ["0.07291", "0.2935"])),
            },
        ),
    ]
}

#[test]
fn live_calculator_readings_are_reproduced() {
    // Section 6 was computed with a magnetic constant that differs from the
    // defined 4e-7 pi by 5.5e-10 relative, so 1e-9 is the justified tolerance.
    for (id, reading) in readings() {
        let o = evaluate(&reading.input).unwrap_or_else(|e| panic!("{id}: {e}"));
        let f = frequency(&o);
        for (actual, (model, live)) in [o.z0_zero_thickness, o.z0, f.z0]
            .into_iter()
            .zip(reading.z.into_iter().zip(reading.live_z))
        {
            close(actual, model, 1e-9);
            shown(actual, live);
        }
        if let Some((model, live)) = reading.eps {
            for (actual, (model, live)) in [o.eps_eff, f.eps_eff]
                .into_iter()
                .zip(model.into_iter().zip(live))
            {
                close(actual, model, 1e-9);
                shown(actual, live);
            }
        }
        if let Some((model, live)) = reading.loss {
            for (actual, (model, live)) in [conductor_db_per_inch(&o), dielectric_db_per_inch(&o)]
                .into_iter()
                .zip(model.into_iter().zip(live))
            {
                close(actual, model, 1e-9);
                shown(actual, live);
            }
        }
    }
}

#[test]
fn page_default_intermediates_and_derived_outputs() {
    let cpw = evaluate(&page(Cpw)).unwrap();
    let gcpw = evaluate(&page(Gcpw)).unwrap();
    let t = cpw.thickness.as_ref().unwrap();
    close(t.delta, 95.36721331 * UM, 1e-9);
    shown(100. * t.delta / (0.3 * MM), "31.8");
    close(cpw.kt, 0.7279963743, 1e-9);
    close(cpw.k1, 0.625, 1e-14);
    shown(cpw.k_substrate, "0.588055");
    shown(gcpw.k_substrate, "0.693678");
    shown(cpw.ratio_k1, "0.903688");
    let f = frequency(&cpw);
    let d = f.dispersion.as_ref().unwrap();
    close(d.f_te, 25.40395124e9, 1e-9);
    shown(d.g, "7.16912");
    assert!(d.in_validity_box);
    let c = cpw.conductor.as_ref().unwrap();
    shown(c.surface_resistance * 1e3, "18.4259");
    shown(c.skin_depth / UM, "0.933468");
    close(c.roughness_factor, 1.160186569, 1e-9);
    // Live page: lambda_g 37.88 mm, 134.1 ps/in, total 0.3579 dB/in (CPW);
    // 36.92 mm and 137.6 ps/in (GCPW).
    shown(f.guided_wavelength / MM, "37.88");
    shown(f.delay * 1e12 * INCH, "134.1");
    shown(cpw.total_db().unwrap() * INCH, "0.3579");
    shown(f.inductance * 1e6, "0.305661");
    shown(f.capacitance * 1e12, "91.2132");
    let g = frequency(&gcpw);
    shown(g.guided_wavelength / MM, "36.92");
    shown(g.delay * 1e12 * INCH, "137.6");
    shown(g.inductance * 1e6, "0.312479");
    shown(g.capacitance * 1e12, "93.8928");
    assert_eq!(f.quarter_wave, f.guided_wavelength / 4.);
    close(f.velocity_factor * f.eps_eff.sqrt(), 1., 1e-15);
    close(f.inductance / f.capacitance, f.z0 * f.z0, 1e-14);
    assert!(codes(&cpw).is_empty() && codes(&gcpw).is_empty());
}

#[test]
fn finite_ground_moduli_match_the_live_page() {
    let gcpw = evaluate(&Input {
        ground_width: Some(2. * MM),
        ..page(Gcpw)
    })
    .unwrap();
    shown(gcpw.k1, "0.608731");
    shown(gcpw.k_substrate, "0.675621");
    shown(gcpw.kt, "0.715039");
    let cpw = evaluate(&Input {
        ground_width: Some(2. * MM),
        ..page(Cpw)
    })
    .unwrap();
    shown(cpw.k_substrate, "0.585642");
    let ground = gcpw.finite_ground.as_ref().unwrap();
    close(ground.outer_edge, 2.8 * MM, 1e-15);
    assert!(ground.air_side_factor < 1.);
    assert_eq!(
        codes(&gcpw),
        ["finite_ground_gcpw_indicative"],
        "2 mm exceeds W + 2S = 1.6 mm"
    );
    assert!(codes(&cpw).is_empty());
}

#[test]
fn narrow_gap_readings_carry_their_warnings() {
    // R5: S/h = 1.25.
    let r5 = evaluate(&Input {
        gap: 2. * MM,
        ..page(Gcpw)
    })
    .unwrap();
    assert!(has(&r5, "gcpw_gap_wider_than_substrate"));
    // R6: Delta is 38 % of S.
    let r6 = evaluate(&Input {
        gap: 0.25 * MM,
        ..page(Gcpw)
    })
    .unwrap();
    close(r6.z0_zero_thickness, 57.37077438, 1e-9);
    close(r6.z0, 54.84962832, 1e-9);
    shown(r6.z0_zero_thickness, "57.37");
    shown(r6.z0, "54.85");
    assert!(has(&r6, "thickness_correction_degraded"));
    // R7: Delta is 95 % of S and W/S = 10.
    let r7 = evaluate(&Input {
        gap: 0.1 * MM,
        ..page(Gcpw)
    })
    .unwrap();
    close(r7.z0_zero_thickness, 46.11796395, 1e-9);
    close(r7.z0, 34.94073289, 1e-9);
    close(r7.kt, 0.9916120782, 1e-9);
    shown(r7.z0_zero_thickness, "46.118");
    shown(r7.z0, "34.941");
    // The page calls this one critical ("not trustworthy"), not a bracket.
    assert!(has(&r7, "thickness_correction_critical") && has(&r7, "dispersion_extrapolated"));
    assert!(!has(&r7, "thickness_correction_degraded"));
    assert!(!frequency(&r7).dispersion.as_ref().unwrap().in_validity_box);
    // At S = 0.09 mm the page clamps and prints 14.465 ohm; Delta is 106 % of S.
    let refused = evaluate(&Input {
        gap: 0.09 * MM,
        ..page(Gcpw)
    })
    .unwrap_err();
    assert!(refused.contains("Delta") && refused.contains("t_mm = 0"));
}

#[test]
fn low_frequency_loss_readings() {
    // R9: 10 MHz, t = 1.67 skin depths.
    let r9 = evaluate(&Input {
        frequency: Some(10e6),
        ..page(Cpw)
    })
    .unwrap();
    close(conductor_db_per_inch(&r9), 0.002820379568, 1e-9);
    close(dielectric_db_per_inch(&r9), 0.0005659775856, 1e-9);
    shown(conductor_db_per_inch(&r9), "0.00282");
    shown(dielectric_db_per_inch(&r9), "0.000566");
    let c = r9.conductor.as_ref().unwrap();
    close(c.roughness_factor, 1.00032731, 1e-9);
    shown(34.79 * UM / c.skin_depth, "1.67");
    assert!(has(&r9, "metal_thinner_than_three_skin_depths"));
    // R10: 200 MHz.
    let r10 = evaluate(&Input {
        frequency: Some(200e6),
        ..page(Cpw)
    })
    .unwrap();
    close(conductor_db_per_inch(&r10), 0.01269162644, 1e-9);
    close(dielectric_db_per_inch(&r10), 0.01131974886, 1e-9);
    shown(conductor_db_per_inch(&r10), "0.01269");
    shown(dielectric_db_per_inch(&r10), "0.01132");
    close(
        r10.conductor.as_ref().unwrap().roughness_factor,
        1.006545972,
        1e-9,
    );
    shown(r10.conductor.as_ref().unwrap().roughness_factor, "1.007");
}

#[test]
fn models_file_worked_example() {
    // CPW-MODELS.md: GCPW, er 3.48, h 0.508 mm, S 0.3 mm, 1 oz copper, 5 GHz,
    // 50 ohm -> W just over 0.9 mm, eps_eff about 2.4, lambda_g near 39 mm,
    // total loss about 0.13 dB/in. er 3.48 is the page's low-loss laminate
    // preset; its loss tangent is 0.0037, not the FR-4 value 0.02 that gives
    // 0.366 dB/in for the same geometry (R8).
    let fixed = Input {
        height: 0.508 * MM,
        eps_r: 3.48,
        tan_delta: Some(0.0037),
        ..page(Gcpw)
    };
    let (input, o, found) = synthesize(&fixed, Solve::Width, 50., UM, 100. * MM).unwrap();
    shown(found.solution / MM, "0.94091");
    assert!(input.width > 0.9 * MM && input.width < 0.95 * MM);
    shown(o.eps_eff, "2.4");
    shown(frequency(&o).guided_wavelength / MM, "39");
    shown(o.total_db().unwrap() * INCH, "0.13");
    let fr4 = evaluate(&Input {
        tan_delta: Some(0.02),
        ..input
    })
    .unwrap();
    shown(fr4.total_db().unwrap() * INCH, "0.366");
}

// --- Chemandy / Wadell form and the other implementations -------------------

const WADELL: [([f64; 4], [f64; 3]); 4] = [
    (
        [1.5, 0.3, 1.6, 4.4],
        [51.8414727652, 51.805608517, 2.81609475996],
    ),
    (
        [0.2, 0.15, 0.2, 4.4],
        [65.6286722455, 65.5832699284, 2.97958128848],
    ),
    (
        [1.0, 0.5, 1.0, 10.0],
        [42.6781624166, 42.6486374027, 6.07417187139],
    ),
    (
        [0.3, 0.2, 0.254, 3.48],
        [67.4181525878, 67.3715122973, 2.47605446439],
    ),
];
fn existing(w: f64, s: f64, h: f64, er: f64) -> (f64, f64) {
    let v = lines::calculate(
        "grounded_coplanar_waveguide",
        &json!({"width_mm":w,"gap_mm":s,"height_mm":h,"eps_r":er}),
    )
    .unwrap();
    (
        v["Z0_ohm"].as_f64().unwrap(),
        v["eps_eff"].as_f64().unwrap(),
    )
}

#[test]
fn wadell_form_equals_the_existing_grounded_id() {
    for ([w, s, h, er], [z_60pi, z_eta0, eps]) in WADELL {
        let o = evaluate(&Input::geometry(Gcpw, w * MM, s * MM, h * MM, er)).unwrap();
        let (z_existing, eps_existing) = existing(w, s, h, er);
        let wadell = o.wadell_60pi.unwrap();
        close(wadell, z_existing, 1e-12);
        close(o.eps_eff_zero_thickness, eps_existing, 1e-12);
        close(o.z0_zero_thickness, wadell * ETA0 / (120. * PI), 1e-15);
        close(wadell, z_60pi, 2e-11);
        close(o.eps_eff, eps, 2e-11);
        close(o.z0, z_eta0, 1e-9);
    }
    // The pinned value of the existing id.
    let (z, eps) = existing(1.5, 0.3, 1.6, 4.4);
    close(z, 51.8414727652, 2e-11);
    close(eps, 2.81609475996, 2e-11);
}

#[test]
fn chemandy_live_page_readings() {
    // Typed into the Chemandy page on 2026-11-12 (track width, gap, dielectric
    // thickness in mm, er) -> displayed Eeff and impedance. The page rounds
    // Eeff to three decimals and then computes the impedance from that
    // rounded value, which moves the displayed impedance by up to 1e-4
    // relative (65.62 where the unrounded form gives 65.63).
    for ([w, s, h, er], eps_shown, z_shown) in [
        ([1.5, 0.3, 1.6, 4.4], 2.816, 51.84),
        ([0.2, 0.15, 0.2, 4.4], 2.98, 65.62),
        ([1.0, 0.5, 1.0, 10.0], 6.074, 42.68),
        ([0.3, 0.2, 0.254, 3.48], 2.476, 67.42),
        ([1.0, 0.3, 1.6, 4.4], 2.771, 60.02),
        ([0.94091, 0.3, 0.508, 3.48], 2.526, 51.35),
    ] {
        let o = evaluate(&Input::geometry(Gcpw, w * MM, s * MM, h * MM, er)).unwrap();
        let eps_page = (o.eps_eff_zero_thickness * 1e3).round() / 1e3;
        close(eps_page, eps_shown, 1e-12);
        let z_page = o.wadell_60pi.unwrap() * (o.eps_eff_zero_thickness / eps_page).sqrt();
        close((z_page * 1e2).round() / 1e2, z_shown, 1e-12);
    }
}

#[test]
fn chemandy_and_everything_rf_forms_agree_under_one_constant() {
    // Same mapping; only the prefactor differs: eta0 / (120 pi) = 0.99930819,
    // so the eta0 form reads 0.0692 % lower than the 60 pi form.
    close(ETA0, 376.730313461, 1e-11);
    close(ETA0 / (120. * PI), 0.999308193, 1e-9);
    for er in [1., 2.2, 4.4, 9.8, 12.9] {
        for h in [0.1, 0.254, 1.6] {
            for w_over_h in [0.02, 0.3, 1., 4., 40.] {
                for s_over_w in [0.02, 0.2, 1., 6.] {
                    let (w, s) = (w_over_h * h, s_over_w * w_over_h * h);
                    let o = evaluate(&Input::geometry(Gcpw, w * MM, s * MM, h * MM, er)).unwrap();
                    let (z, eps) = existing(w, s, h, er);
                    close(o.z0_zero_thickness * 120. * PI / ETA0, z, 1e-12);
                    close(o.wadell_60pi.unwrap(), z, 1e-12);
                    close(o.eps_eff_zero_thickness, eps, 1e-12);
                    // Chemandy's printed permittivity form.
                    let q = o.ratio_substrate / o.ratio_k1;
                    close(o.eps_eff_zero_thickness, (1. + er * q) / (1. + q), 1e-13);
                }
            }
        }
    }
}

#[test]
fn board_service_python_function_cannot_drift_silently() {
    // python/metaclaw_board/stackup.py::grounded_cpw(w, gap, h, eps_r), run
    // once on 2026-11-12 with the metaclawsim interpreter. It uses 60 pi, as
    // the existing id does; the eta0 value of this kernel is 0.0692 % lower.
    for ([w, s, h, er], [z, eps]) in [
        (
            [1.5, 0.3, 1.6, 4.4],
            [51.841472765158144, 2.816094759956347],
        ),
        (
            [0.2, 0.15, 0.2, 4.4],
            [65.62867224546602, 2.9795812884795714],
        ),
        (
            [1.0, 0.5, 1.0, 10.0],
            [42.67816241659288, 6.074171871392924],
        ),
        (
            [0.3, 0.2, 0.254, 3.48],
            [67.41815258781384, 2.4760544643859372],
        ),
        ([1.0, 0.3, 1.6, 4.4], [60.01524630577416, 2.77141970242383]),
        (
            [0.94091, 0.3, 0.508, 3.48],
            [51.34986651289248, 2.526018331183336],
        ),
        (
            [0.1, 0.05, 1.6, 4.4],
            [73.3082487905071, 2.7011779686994206],
        ),
        ([3.0, 0.2, 0.2, 2.2], [14.26212390517743, 2.028835977889374]),
    ] {
        let o = evaluate(&Input::geometry(Gcpw, w * MM, s * MM, h * MM, er)).unwrap();
        close(o.wadell_60pi.unwrap(), z, 1e-12);
        close(o.eps_eff_zero_thickness, eps, 1e-12);
        close(o.z0_zero_thickness, z * ETA0 / (120. * PI), 1e-12);
        let (z_existing, eps_existing) = existing(w, s, h, er);
        close(z_existing, z, 1e-12);
        close(eps_existing, eps, 1e-12);
    }
}

// --- Limits ----------------------------------------------------------------

#[test]
fn unit_permittivity_gives_unit_effective_permittivity() {
    for structure in [Cpw, Gcpw] {
        let o = evaluate(&Input {
            eps_r: 1.,
            tan_delta: None,
            ..page(structure)
        })
        .unwrap();
        assert_eq!(o.eps_eff_zero_thickness, 1.);
        assert_eq!(o.eps_eff, 1.);
        let f = frequency(&o);
        assert_eq!(f.eps_eff, 1.);
        assert!(f.dispersion.is_none());
        assert_eq!(f.z0, o.z0);
        close(f.phase_velocity, C0, 1e-15);
        assert!(
            o.notes
                .iter()
                .any(|n| n.code == "no_dispersion_at_unit_permittivity")
        );
    }
    let o = evaluate(&Input {
        eps_r: 1.,
        ..bare(Gcpw)
    })
    .unwrap();
    close(o.z0, 99.84175154, 1e-9);
    // A lossy "dielectric" of er = 1 takes the exact limit of the share.
    let lossy = evaluate(&Input {
        eps_r: 1.,
        ..page(Gcpw)
    })
    .unwrap();
    let near = evaluate(&Input {
        eps_r: 1. + 1e-7,
        ..page(Gcpw)
    })
    .unwrap();
    close(
        lossy.dielectric_db.unwrap(),
        near.dielectric_db.unwrap(),
        1e-6,
    );
}

#[test]
fn thick_substrate_limits() {
    // CPW on a 1 m substrate: eps -> (er + 1) / 2.
    let cpw = evaluate(&Input {
        height: 1.,
        ..bare(Cpw)
    })
    .unwrap();
    close(cpw.eps_eff, 2.6999998, 1e-8);
    assert!(cpw.eps_eff < 2.7);
    // The lower plane recedes: grounded CPW approaches CPW.
    let mut previous = f64::INFINITY;
    for h in [1.6 * MM, 16. * MM, 160. * MM, 1.] {
        let input = Input {
            height: h,
            ..bare(Gcpw)
        };
        let gcpw = evaluate(&input).unwrap();
        let cpw = evaluate(&Input {
            structure: Cpw,
            ..input
        })
        .unwrap();
        let difference = (gcpw.z0 / cpw.z0 - 1.).abs();
        assert!(difference < previous);
        previous = difference;
    }
    assert!(previous < 1e-5);
    let gcpw = evaluate(&Input {
        height: 1.,
        ..bare(Gcpw)
    })
    .unwrap();
    close(gcpw.z0, cpw.z0, 1e-5);
    close(gcpw.eps_eff, 2.7, 1e-5);
    close(gcpw.k_substrate, gcpw.k1, 1e-5);
}

#[test]
fn zero_thickness_limit() {
    for structure in [Cpw, Gcpw] {
        let zero = evaluate(&bare(structure)).unwrap();
        assert_eq!(zero.z0, zero.z0_zero_thickness);
        assert_eq!(zero.eps_eff, zero.eps_eff_zero_thickness);
        assert_eq!(zero.kt, zero.k1);
        assert!(zero.thickness.is_none());
        let mut previous = f64::INFINITY;
        for t in [1e-6, 1e-9, 1e-12, 1e-15] {
            let thin = evaluate(&Input {
                thickness: t,
                ..bare(structure)
            })
            .unwrap();
            assert_eq!(thin.z0_zero_thickness, zero.z0);
            let difference = (thin.z0 / zero.z0 - 1.).abs();
            assert!(difference < previous);
            previous = difference;
        }
        assert!(previous < 1e-9);
    }
}

#[test]
fn wide_ground_approaches_infinite_ground() {
    for structure in [Cpw, Gcpw] {
        let infinite = evaluate(&bare(structure)).unwrap();
        let mut previous = f64::INFINITY;
        // The last one is a 1 m ground on a 1.6 mm substrate: no sinh overflow.
        for wg in [5. * MM, 50. * MM, 500. * MM, 1.] {
            let finite = evaluate(&Input {
                ground_width: Some(wg),
                ..bare(structure)
            })
            .unwrap();
            let difference = finite.z0 / infinite.z0 - 1.;
            assert!(difference > 0. && difference < previous);
            previous = difference;
        }
        assert!(previous < 1e-6);
        let thick = evaluate(&Input {
            ground_width: Some(1.),
            ..page(structure)
        })
        .unwrap();
        close(thick.z0, evaluate(&page(structure)).unwrap().z0, 1e-6);
    }
    let fifty = evaluate(&Input {
        ground_width: Some(50. * MM),
        ..bare(Gcpw)
    })
    .unwrap();
    close(fifty.z0, 59.97751456, 1e-9);
    close(evaluate(&bare(Gcpw)).unwrap().z0, 59.97372739, 1e-9);
}

#[test]
fn extreme_aspect_ratios_stay_finite() {
    for structure in [Cpw, Gcpw] {
        for (w, s, h) in [
            (1e-9, 1e-9, 1.),
            (1., 1e-9, 1e-9),
            (1e-9, 1., 1e-9),
            (1., 1., 1e-9),
            (1e-9, 1., 1.),
            (1., 1e-9, 1.),
            (1e-9, 1e-9, 1e-9),
            (1., 1., 1.),
            (1e-3, 1e-9, 1e-6),
            (1e-6, 1e-2, 1e-4),
        ] {
            for wg in [None, Some(1e-9), Some(1.)] {
                let input = Input {
                    ground_width: wg,
                    ..Input::geometry(structure, w, s, h, 4.4)
                };
                let o = evaluate(&input).unwrap_or_else(|e| panic!("{input:?}: {e}"));
                assert!(o.z0.is_finite() && o.z0 > 0., "{input:?}");
                assert!((1. ..=4.4 + 1e-12).contains(&o.eps_eff), "{input:?}");
                assert!(o.k1 <= 1. && o.k_substrate <= 1.);
            }
        }
    }
}

#[test]
fn impedance_is_monotonic_in_width_and_gap() {
    let steps =
        |low: f64, high: f64| (0..=60).map(move |i| low * (high / low).powf(f64::from(i) / 60.));
    for structure in [Cpw, Gcpw] {
        for t in [0., 17.5 * UM] {
            for wg in [None, Some(3. * MM)] {
                let base = Input {
                    thickness: t,
                    ground_width: wg,
                    ..bare(structure)
                };
                let mut previous = f64::INFINITY;
                for w in steps(0.05 * MM, 5. * MM) {
                    let o = evaluate(&Input {
                        width: w,
                        ..base.clone()
                    })
                    .unwrap();
                    assert!(o.z0 < previous && o.z0_zero_thickness >= o.z0);
                    previous = o.z0;
                }
                let mut previous = 0.;
                for s in steps(0.08 * MM, 4. * MM) {
                    let o = evaluate(&Input {
                        gap: s,
                        ..base.clone()
                    })
                    .unwrap();
                    assert!(o.z0 > previous);
                    previous = o.z0;
                }
            }
        }
    }
}

// --- Refusals and warnings --------------------------------------------------

#[test]
fn refusals() {
    let delta = thickness_delta(MM, 34.79 * UM);
    assert!(
        evaluate(&Input {
            gap: delta * (1. - 1e-9),
            ..page(Gcpw)
        })
        .is_err()
    );
    assert!(
        evaluate(&Input {
            gap: delta * (1. + 1e-6),
            resistivity: None,
            roughness: 0.,
            ..page(Gcpw)
        })
        .is_ok()
    );
    let geometry = Input {
        thickness: 34.79 * UM,
        ..bare(Gcpw)
    };
    let error = evaluate(&Input {
        thickness: 40. * UM,
        width: UM,
        gap: MM,
        ..geometry.clone()
    })
    .unwrap_err();
    assert!(error.contains("too thick"), "{error}");
    for input in [
        Input {
            eps_r: 0.99,
            ..geometry.clone()
        },
        Input {
            eps_r: 1001.,
            ..geometry.clone()
        },
        Input {
            eps_r: f64::NAN,
            ..geometry.clone()
        },
        Input {
            width: 0.,
            ..geometry.clone()
        },
        Input {
            gap: -1e-3,
            ..geometry.clone()
        },
        Input {
            height: 1.1,
            ..geometry.clone()
        },
        Input {
            height: f64::INFINITY,
            ..geometry.clone()
        },
        Input {
            thickness: -1e-9,
            ..geometry.clone()
        },
        Input {
            thickness: 0.011,
            ..geometry.clone()
        },
        Input {
            ground_width: Some(0.),
            ..geometry.clone()
        },
        Input {
            frequency: Some(0.),
            ..geometry.clone()
        },
        Input {
            frequency: Some(3.1e12),
            ..geometry.clone()
        },
        Input {
            frequency: Some(5e9),
            tan_delta: Some(-0.1),
            ..geometry.clone()
        },
        Input {
            frequency: Some(5e9),
            resistivity: Some(0.),
            ..geometry.clone()
        },
        Input {
            frequency: Some(5e9),
            resistivity: Some(1.72e-8),
            roughness: 2e-4,
            ..geometry.clone()
        },
    ] {
        assert!(evaluate(&input).is_err(), "{input:?}");
    }
}

#[test]
fn warning_thresholds_hold_on_both_sides() {
    let warned = |input: &Input, code: &str| has(&evaluate(input).unwrap(), code);
    // S/h > 1 (grounded only).
    let code = "gcpw_gap_wider_than_substrate";
    assert!(warned(
        &Input {
            gap: 1.601 * MM,
            ..bare(Gcpw)
        },
        code
    ));
    assert!(!warned(
        &Input {
            gap: 1.599 * MM,
            ..bare(Gcpw)
        },
        code
    ));
    assert!(!warned(
        &Input {
            gap: 1.601 * MM,
            ..bare(Cpw)
        },
        code
    ));
    // Delta against 35 % of the gap.
    let code = "thickness_correction_degraded";
    let delta = thickness_delta(MM, 34.79 * UM);
    let thick = Input {
        thickness: 34.79 * UM,
        ..bare(Cpw)
    };
    assert!(warned(
        &Input {
            gap: delta / 0.35 * (1. - 1e-6),
            ..thick.clone()
        },
        code
    ));
    assert!(!warned(
        &Input {
            gap: delta / 0.35 * (1. + 1e-6),
            ..thick.clone()
        },
        code
    ));
    // Dispersion box: each bound separately.
    let code = "dispersion_extrapolated";
    let inside = Input {
        frequency: Some(1e9),
        ..Input::geometry(Cpw, 2. * MM, MM, MM, 4.4)
    };
    assert!(!warned(&inside, code));
    for (low, high) in [
        (
            Input {
                width: 4.999 * MM,
                ..inside.clone()
            },
            Input {
                width: 5.001 * MM,
                gap: 1.2 * MM,
                ..inside.clone()
            },
        ),
        (
            Input {
                width: 0.1001 * MM,
                gap: 0.2 * MM,
                ..inside.clone()
            },
            Input {
                width: 0.0999 * MM,
                gap: 0.2 * MM,
                ..inside.clone()
            },
        ),
        (
            Input {
                gap: 0.4001 * MM,
                ..inside.clone()
            },
            Input {
                gap: 0.3999 * MM,
                ..inside.clone()
            },
        ),
        (
            Input {
                gap: 19.99 * MM,
                ..inside.clone()
            },
            Input {
                gap: 20.01 * MM,
                ..inside.clone()
            },
        ),
        (
            Input {
                eps_r: 1.501,
                ..inside.clone()
            },
            Input {
                eps_r: 1.499,
                ..inside.clone()
            },
        ),
        (
            Input {
                eps_r: 49.99,
                ..inside.clone()
            },
            Input {
                eps_r: 50.01,
                ..inside.clone()
            },
        ),
    ] {
        assert!(!warned(&low, code), "{low:?}");
        assert!(warned(&high, code), "{high:?}");
    }
    let f_te = C0 / (4. * MM * 3.4f64.sqrt());
    let narrow = Input::geometry(Cpw, 0.2 * MM, 0.1 * MM, MM, 4.4);
    assert!(!warned(
        &Input {
            frequency: Some(9.99 * f_te),
            ..narrow.clone()
        },
        code
    ));
    assert!(warned(
        &Input {
            frequency: Some(10.01 * f_te),
            ..narrow.clone()
        },
        code
    ));
    let message = evaluate(&Input {
        gap: 20.01 * MM,
        eps_r: 50.01,
        ..inside.clone()
    })
    .unwrap()
    .warnings;
    let message = &message.iter().find(|w| w.code == code).unwrap().message;
    assert!(message.contains("W/S = ") && message.contains("er = ") && !message.contains("W/h = "));
    // Surface-wave cutoff.
    let code = "above_te_cutoff";
    assert!(!warned(
        &Input {
            frequency: Some(f_te * (1. - 1e-9)),
            ..narrow.clone()
        },
        code
    ));
    assert!(warned(
        &Input {
            frequency: Some(f_te * (1. + 1e-9)),
            ..narrow.clone()
        },
        code
    ));
    // Cross-section against lambda_d / 20 with lambda_d = c0 / (f sqrt(eps_eff)):
    // W + 2S = 1.6 mm. The live page shows "Radiation becomes non-negligible
    // above 5.933 GHz" for its default CPW example.
    let code = "electrically_large_cross_section";
    assert!(!warned(
        &Input {
            frequency: Some(5.9325e9),
            ..page(Cpw)
        },
        code
    ));
    assert!(warned(
        &Input {
            frequency: Some(5.9335e9),
            ..page(Cpw)
        },
        code
    ));
    let f_large = C0 / (20. * 1.6 * MM * evaluate(&bare(Gcpw)).unwrap().eps_eff.sqrt());
    assert!(!warned(
        &Input {
            frequency: Some(f_large * 0.999),
            ..bare(Gcpw)
        },
        code
    ));
    assert!(warned(
        &Input {
            frequency: Some(f_large * 1.001),
            ..bare(Gcpw)
        },
        code
    ));
    // Finite ground with a lower plane.
    let code = "finite_ground_gcpw_indicative";
    assert!(warned(
        &Input {
            ground_width: Some(5. * MM),
            ..bare(Gcpw)
        },
        code
    ));
    assert!(!warned(
        &Input {
            ground_width: Some(5. * MM),
            ..bare(Cpw)
        },
        code
    ));
    assert!(!warned(&bare(Gcpw), code));
    // Ground width against W + 2S = 1.6 mm.
    let code = "ground_narrower_than_b";
    assert!(warned(
        &Input {
            ground_width: Some(1.599 * MM),
            ..bare(Cpw)
        },
        code
    ));
    assert!(!warned(
        &Input {
            ground_width: Some(1.601 * MM),
            ..bare(Cpw)
        },
        code
    ));
    // Ground width against lambda_d / 4 at 5 GHz.
    let code = "ground_wider_than_quarter_wave";
    let at = |wg: f64| Input {
        ground_width: Some(wg),
        frequency: Some(5e9),
        ..bare(Cpw)
    };
    let quarter = C0 / (5e9 * evaluate(&at(9.5 * MM)).unwrap().eps_eff.sqrt()) / 4.;
    assert!(quarter > 9. * MM && quarter < 10. * MM);
    assert!(!warned(&at(quarter * 0.99), code));
    assert!(warned(&at(quarter * 1.01), code));
    assert!(!warned(
        &Input {
            ground_width: Some(quarter * 1.01),
            ..bare(Cpw)
        },
        code
    ));
    // Metal thickness against three skin depths.
    let code = "metal_thinner_than_three_skin_depths";
    let f_three = 1.72e-8 / (PI * MU0 * (34.79 * UM / 3.).powi(2));
    assert!(warned(
        &Input {
            frequency: Some(f_three * 0.999),
            ..page(Cpw)
        },
        code
    ));
    assert!(!warned(
        &Input {
            frequency: Some(f_three * 1.001),
            ..page(Cpw)
        },
        code
    ));
    // Roughness model above 20 GHz.
    let code = "roughness_model_above_20_ghz";
    assert!(!warned(
        &Input {
            frequency: Some(20e9),
            ..page(Cpw)
        },
        code
    ));
    assert!(warned(
        &Input {
            frequency: Some(20.001e9),
            ..page(Cpw)
        },
        code
    ));
    assert!(!warned(
        &Input {
            frequency: Some(21e9),
            roughness: 0.,
            ..page(Cpw)
        },
        code
    ));
}

#[test]
fn conductor_loss_is_withheld_where_its_closed_form_fails() {
    let delta = thickness_delta(MM, 34.79 * UM);
    let o = evaluate(&Input {
        gap: delta * 1.0001,
        ..page(Gcpw)
    })
    .unwrap();
    assert!(has(&o, "conductor_loss_formula_invalid"));
    let c = o.conductor.as_ref().unwrap();
    assert!(c.alpha_db.is_none() && c.skin_depth > 0.);
    assert!(o.total_db().is_none() && o.dielectric_db.is_some());
    assert!(
        o.not_evaluated
            .iter()
            .any(|n| n.starts_with("conductor loss"))
    );
}

#[test]
fn notes_and_omissions() {
    let geometry = evaluate(&bare(Gcpw)).unwrap();
    assert_eq!(geometry.notes.len(), 1);
    assert_eq!(geometry.notes[0].code, "gcpw_substrate_ratio");
    assert!(geometry.notes[0].message.contains("(W + 2S)/h = 1."));
    assert_eq!(geometry.not_evaluated.len(), 2);
    assert!(evaluate(&bare(Cpw)).unwrap().notes.is_empty());
    for (structure, word) in [(Cpw, "straps"), (Gcpw, "via fence")] {
        let o = evaluate(&page(structure)).unwrap();
        let note = o
            .notes
            .iter()
            .find(|n| n.code == "ground_tie_spacing")
            .unwrap();
        assert!(note.message.contains(word));
        assert!(o.not_evaluated.is_empty());
    }
    let partial = evaluate(&Input {
        tan_delta: None,
        resistivity: None,
        roughness: 0.,
        ..page(Cpw)
    })
    .unwrap();
    assert!(partial.conductor.is_none() && partial.dielectric_db.is_none());
    assert_eq!(partial.not_evaluated.len(), 2);
    let smooth = evaluate(&Input {
        roughness: 0.,
        ..page(Cpw)
    })
    .unwrap();
    assert_eq!(smooth.conductor.as_ref().unwrap().roughness_factor, 1.);
}

// --- Synthesis --------------------------------------------------------------

fn synthesis_cases() -> Vec<(&'static str, Input, Solve, f64)> {
    let copper = 34.79 * UM;
    vec![
        (
            "S1",
            Input {
                thickness: copper,
                ..bare(Gcpw)
            },
            Solve::Gap,
            50.,
        ),
        ("S2", bare(Gcpw), Solve::Gap, 50.),
        (
            "S3",
            Input {
                thickness: copper,
                ..Input::geometry(Gcpw, MM, 0.3 * MM, 0.508 * MM, 3.48)
            },
            Solve::Width,
            50.,
        ),
        (
            "S4",
            Input {
                thickness: copper,
                ..bare(Cpw)
            },
            Solve::Width,
            50.,
        ),
        (
            "S5",
            Input::geometry(Cpw, 1.2 * MM, MM, 1.6 * MM, 4.4),
            Solve::Gap,
            75.,
        ),
        (
            "S6",
            Input::geometry(Gcpw, MM, 0.2 * MM, 0.254 * MM, 3.48),
            Solve::Width,
            50.,
        ),
        (
            "S7",
            Input {
                thickness: 17.5 * UM,
                ground_width: Some(2. * MM),
                frequency: Some(10e9),
                tan_delta: Some(0.0037),
                resistivity: Some(1.72e-8),
                roughness: 0.5 * UM,
                ..Input::geometry(Gcpw, 0.5 * MM, MM, 0.508 * MM, 3.48)
            },
            Solve::Gap,
            60.,
        ),
        (
            "S8",
            Input {
                thickness: 5. * UM,
                frequency: Some(20e9),
                tan_delta: Some(0.0005),
                ..Input::geometry(Cpw, MM, 0.15 * MM, 0.635 * MM, 9.8)
            },
            Solve::Width,
            50.,
        ),
    ]
}
/// Reference synthesis cases: the monotone ones plus the non-monotone width
/// solve of the 2026-11-13 verification.
fn reference_synthesis_cases() -> Vec<(&'static str, Input, Solve, f64)> {
    let mut cases = synthesis_cases();
    cases.push(("S9-two-widths", capped(MM), Solve::Width, 22.3266));
    cases
}

#[test]
fn synthesis_reference_solutions_and_round_trips() {
    // Section 6 solutions carry nine digits and the 5.5e-10 constant
    // difference times the impedance-to-dimension sensitivity: 1e-8.
    let expected = [
        ("S1", 0.185973823),
        ("S2", 0.141450322),
        ("S3", 0.940913537),
        ("S4", 1.86972361),
    ];
    for (id, fixed, solve, target) in synthesis_cases() {
        let (input, o, found) = synthesize(&fixed, solve, target, UM, 100. * MM)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        if let Some((_, mm)) = expected.iter().find(|(name, _)| *name == id) {
            close(found.solution / MM, *mm, 1e-8);
        }
        assert!(found.iterations <= 80);
        assert!(found.residual.abs() <= 1e-9 * target, "{id}");
        assert_eq!(found.residual, o.z0 - target);
        // Analysis of the solution returns the target.
        let again = evaluate(&input).unwrap();
        close(again.z0, target, 1e-9);
        assert_eq!(
            match solve {
                Solve::Width => input.width,
                Solve::Gap => input.gap,
            },
            found.solution
        );
        // Frequency and loss inputs ride along without moving the solution.
        let (_, _, quiet) =
            synthesize(&fixed.geometry_only(), solve, target, UM, 100. * MM).unwrap();
        assert_eq!(quiet.solution, found.solution);
        assert_eq!(o.frequency.is_some(), fixed.frequency.is_some());
    }
    // S1: Delta is 51 % of the solved gap, and the lower bound was narrowed.
    let (_, o, found) =
        synthesize(&synthesis_cases()[0].1, Solve::Gap, 50., UM, 100. * MM).unwrap();
    shown(
        100. * o.thickness.as_ref().unwrap().delta / found.solution,
        "51",
    );
    assert!(has(&o, "thickness_correction_degraded"));
    let [low, high] = found.searched.unwrap();
    close(low, thickness_delta(MM, 34.79 * UM), 2e-9);
    assert_eq!(high, 100. * MM);
    // S2 needs no narrowing.
    assert!(
        synthesize(&bare(Gcpw), Solve::Gap, 50., UM, 100. * MM)
            .unwrap()
            .2
            .searched
            .is_none()
    );
}

#[test]
fn synthesis_refuses_instead_of_clipping() {
    let thick = Input {
        thickness: 34.79 * UM,
        ..bare(Gcpw)
    };
    for (fixed, solve, target, low, high) in [
        (bare(Gcpw), Solve::Width, 10000., MM, 2. * MM),
        (bare(Gcpw), Solve::Width, 0.01, MM, 2. * MM),
        (bare(Cpw), Solve::Gap, 500., 0.1 * MM, MM),
        (bare(Gcpw), Solve::Width, 50., 2. * MM, MM),
        (bare(Gcpw), Solve::Width, 50., MM, MM),
        (bare(Gcpw), Solve::Width, 50., 0., MM),
        (bare(Gcpw), Solve::Width, 50., MM, 2.),
        (bare(Gcpw), Solve::Width, 0., MM, 2. * MM),
        // Every gap in the interval is below Delta.
        (thick.clone(), Solve::Gap, 50., 0.01 * MM, 0.09 * MM),
    ] {
        assert!(
            synthesize(&fixed, solve, target, low, high).is_err(),
            "{solve:?} {target} {low} {high}"
        );
    }
    let unreachable = synthesize(&bare(Gcpw), Solve::Width, 10000., MM, 2. * MM).unwrap_err();
    assert!(unreachable.contains("not reachable") && unreachable.contains("ohm"));
    // Width search narrowed from above: Delta(W) must stay below the gap.
    let tight = Input {
        thickness: 34.79 * UM,
        ..Input::geometry(Gcpw, MM, 0.08 * MM, 1.6 * MM, 4.4)
    };
    let (input, o, found) = synthesize(&tight, Solve::Width, 60., UM, 100. * MM).unwrap();
    let [low, high] = found.searched.unwrap();
    assert!(low == UM && high < 100. * MM && input.width < high);
    close(thickness_delta(high, 34.79 * UM), 0.08 * MM, 1e-8);
    close(o.z0, 60., 1e-9);
}

// --- Wire contract -----------------------------------------------------------

#[test]
fn wire_units_sections_and_defaults() {
    let params = json!({"structure":"gcpw","width_mm":1,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"t_mm":0.03479,"freq_ghz":5,"tan_delta":0.02,"resistivity_ohm_m":1.72e-8,"roughness_um":0.4});
    let r = wire(ANALYSIS, params.clone()).unwrap();
    let o = evaluate(&page(Gcpw)).unwrap();
    let f = frequency(&o);
    let n = |v: &Value| v.as_f64().unwrap();
    assert_eq!(r["calculator"], ANALYSIS);
    assert_eq!(r["status"], "calculated");
    assert_eq!(r["structure"], "gcpw");
    assert_eq!(r["impedance_basis"], "thickness_corrected");
    close(n(&r["Z0_ohm"]), o.z0, 1e-13);
    assert_eq!(r["Z0_ohm"], r["Z0_thickness_corrected_ohm"]);
    assert_eq!(r["eps_eff"], r["eps_eff_thickness_corrected"]);
    close(n(&r["Z0_zero_thickness_ohm"]), o.z0_zero_thickness, 1e-13);
    close(
        n(&r["eps_eff_zero_thickness"]),
        o.eps_eff_zero_thickness,
        1e-13,
    );
    close(n(&r["moduli"]["k3"]), o.k_substrate, 1e-13);
    close(n(&r["moduli"]["kt"]), o.kt, 1e-13);
    assert!(r["moduli"].get("k2").is_none() && r["moduli"].get("ratio_k3").is_some());
    close(n(&r["thickness"]["delta_mm"]), 0.09536721331, 1e-9);
    close(n(&r["thickness"]["delta_over_gap"]), 0.3178907110, 1e-9);
    close(
        n(&r["thickness"]["effective_width_mm"]),
        1.09536721331,
        1e-9,
    );
    close(n(&r["thickness"]["effective_gap_mm"]), 0.20463278669, 1e-9);
    let section = &r["frequency"];
    close(n(&section["freq_ghz"]), 5., 1e-15);
    close(n(&section["f_te_ghz"]), 25.40395124, 1e-9);
    close(n(&section["Z0_f_ohm"]), f.z0, 1e-13);
    close(n(&section["eps_eff_f"]), f.eps_eff, 1e-13);
    close(
        n(&section["guided_wavelength_mm"]),
        f.guided_wavelength * 1e3,
        1e-13,
    );
    close(
        n(&section["quarter_wave_mm"]) * 4.,
        n(&section["guided_wavelength_mm"]),
        1e-13,
    );
    shown(n(&section["delay_ps_per_mm"]) * 25.4, "137.6");
    close(n(&section["inductance_nh_per_mm"]), 0.312479, 1e-5);
    close(n(&section["capacitance_pf_per_mm"]), 0.0938928, 1e-5);
    close(
        n(&section["phase_velocity_mps"]),
        C0 * n(&section["velocity_factor"]),
        1e-13,
    );
    assert_eq!(section["dispersion_in_validity_box"], true);
    let loss = &r["loss"];
    shown(n(&loss["conductor_db_per_mm"]) * 25.4, "0.07522");
    shown(n(&loss["dielectric_db_per_mm"]) * 25.4, "0.3016");
    close(
        n(&loss["total_db_per_mm"]),
        n(&loss["conductor_db_per_mm"]) + n(&loss["dielectric_db_per_mm"]),
        1e-13,
    );
    shown(n(&loss["skin_depth_um"]), "0.933468");
    shown(n(&loss["surface_resistance_ohm_sq"]) * 1e3, "18.4259");
    close(
        n(&r["comparisons"]["wadell_60pi_zero_thickness_ohm"]),
        60.01524630577416,
        1e-12,
    );
    close(n(&r["constants"]["eta0_ohm"]), ETA0, 1e-15);
    assert_eq!(r["warnings"], json!([]));
    assert_eq!(r["not_evaluated"], json!([]));
    assert_eq!(r["notes"].as_array().unwrap().len(), 2);
    assert_eq!(r["sources"].as_array().unwrap().len(), 3);
    for source in r["sources"].as_array().unwrap() {
        assert!(source["url"].as_str().unwrap().starts_with("https://"));
    }
    assert_eq!(r["submitted_inputs"], params);
    assert_eq!(r["defaulted_inputs"], json!([]));
    assert_eq!(r["inputs"], params);

    // Geometry only: defaults, omitted sections, zero-thickness basis.
    let r = wire(ANALYSIS, json!({"structure":"cpw","width_mm":1,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"ground_width_mm":2})).unwrap();
    assert_eq!(r["defaulted_inputs"], json!(["t_mm", "roughness_um"]));
    assert_eq!(r["impedance_basis"], "zero_thickness");
    assert_eq!(r["Z0_ohm"], r["Z0_zero_thickness_ohm"]);
    shown(n(&r["Z0_ohm"]), "65.207");
    for absent in ["thickness", "frequency", "loss", "comparisons"] {
        assert!(r.get(absent).is_none(), "{absent}");
    }
    assert!(r["moduli"].get("k3").is_none());
    shown(n(&r["moduli"]["k2"]), "0.585642");
    assert_eq!(r["finite_ground"]["indicative"], false);
    close(n(&r["finite_ground"]["outer_edge_mm"]), 2.8, 1e-13);
    assert_eq!(r["not_evaluated"].as_array().unwrap().len(), 2);
    assert_eq!(r["inputs"]["t_mm"], 0.);
    let gcpw = wire(ANALYSIS, json!({"structure":"gcpw","width_mm":1,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"ground_width_mm":2})).unwrap();
    assert_eq!(gcpw["finite_ground"]["indicative"], true);
    assert!(gcpw.get("comparisons").is_none());
    assert_eq!(gcpw["warnings"][0]["code"], "finite_ground_gcpw_indicative");
    assert!(
        gcpw["warnings"][0]["message"].is_string() && gcpw["warnings"][0]["source"].is_string()
    );
}

#[test]
fn wire_refuses_what_the_definitions_exclude() {
    let base = json!({"structure":"gcpw","width_mm":1,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4});
    let with = |key: &str, value: Value| {
        let mut params = base.clone();
        if value.is_null() {
            params.as_object_mut().unwrap().remove(key);
        } else {
            params[key] = value;
        }
        wire(ANALYSIS, params)
    };
    assert!(wire(ANALYSIS, base.clone()).is_ok());
    for (key, value) in [
        ("structure", Value::Null),
        ("structure", json!("microstrip")),
        ("structure", json!(1)),
        ("width_mm", Value::Null),
        ("gap_mm", Value::Null),
        ("height_mm", Value::Null),
        ("eps_r", Value::Null),
        ("width_mm", json!(0)),
        ("width_mm", json!("1 mm")),
        ("gap_mm", json!(1001)),
        ("eps_r", json!(0.5)),
        ("t_mm", json!(-0.1)),
        ("t_mm", json!(11)),
        ("ground_width_mm", json!(0)),
        ("freq_ghz", json!(0)),
        ("freq_ghz", json!(3001)),
        ("tan_delta", json!(11)),
        ("resistivity_ohm_m", json!(0)),
        ("roughness_um", json!(101)),
        ("lid_height_mm", json!(5)),
        ("solve_for", json!("width")),
    ] {
        assert!(with(key, value.clone()).is_err(), "{key} {value}");
    }
    assert_eq!(
        with("structure", Value::Null).unwrap_err(),
        "Please provide params.structure"
    );
    // The kernel repeats the checks for callers that bypass the catalog.
    assert!(
        calculate(
            ANALYSIS,
            &json!({"width_mm":1,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4})
        )
        .unwrap_err()
        .contains("structure")
    );
    assert!(calculate(ANALYSIS, &json!({"structure":"gcpw","width_mm":1,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"tan_delta":11})).is_err());
    // A loss input that cannot be used is listed, not refused.
    for (key, value) in [
        ("tan_delta", json!(0.02)),
        ("resistivity_ohm_m", json!(1.72e-8)),
        ("roughness_um", json!(0.4)),
    ] {
        let r = with(key, value).unwrap();
        assert!(r.get("loss").is_none() && r.get("frequency").is_none());
        let lines = r["not_evaluated"].as_array().unwrap();
        assert!(
            lines
                .iter()
                .any(|line| line.as_str().unwrap().contains(key)),
            "{key}: {lines:?}"
        );
    }
    assert!(calculate(ANALYSIS, &json!([1])).is_err());
    assert!(calculate("grounded_coplanar_waveguide", &base).is_err());
}

#[test]
fn wire_synthesis() {
    let n = |v: &Value| v.as_f64().unwrap();
    // The worked example: 0.94091 mm.
    let r = wire(SYNTHESIS, json!({"structure":"gcpw","target_ohm":50,"gap_mm":0.3,"height_mm":0.508,"eps_r":3.48,"t_mm":0.03479})).unwrap();
    assert_eq!(r["calculator"], SYNTHESIS);
    assert_eq!(
        r["defaulted_inputs"],
        json!(["roughness_um", "solve_for", "minimum_mm", "maximum_mm"])
    );
    let block = &r["synthesis"];
    assert_eq!(block["solve_for"], "width");
    assert_eq!(block["target_ohm"], 50.);
    assert_eq!(block["bounds_mm"], json!([0.001, 100.]));
    assert!(block.get("searched_bounds_mm").is_none());
    shown(n(&block["solution_mm"]), "0.94091");
    assert_eq!(block["solution_mm"], r["inputs"]["width_mm"]);
    assert_eq!(block["solutions_mm"], json!([block["solution_mm"]]));
    assert!(n(&block["residual_ohm"]).abs() <= 5e-8 && n(&block["iterations"]) <= 80.);
    close(n(&r["Z0_ohm"]), 50., 1e-9);
    close(n(&r["Z0_ohm"]) - 50., n(&block["residual_ohm"]), 1e-12);
    let again = wire(ANALYSIS, json!({"structure":"gcpw","width_mm":block["solution_mm"],"gap_mm":0.3,"height_mm":0.508,"eps_r":3.48,"t_mm":0.03479})).unwrap();
    close(n(&again["Z0_ohm"]), 50., 1e-9);
    // Gap synthesis with metal narrows the lower bound and says so.
    let r = wire(SYNTHESIS, json!({"structure":"gcpw","target_ohm":50,"width_mm":1,"height_mm":1.6,"eps_r":4.4,"t_mm":0.03479,"solve_for":"gap","freq_ghz":5,"tan_delta":0.02})).unwrap();
    close(n(&r["synthesis"]["solution_mm"]), 0.185973823, 1e-8);
    assert_eq!(r["synthesis"]["solution_mm"], r["inputs"]["gap_mm"]);
    close(
        n(&r["synthesis"]["searched_bounds_mm"][0]),
        0.09536721331,
        1e-8,
    );
    assert_eq!(r["synthesis"]["searched_bounds_mm"][1], 100.);
    assert!(r["frequency"].is_object() && r["loss"]["dielectric_db_per_mm"].is_number());
    assert_eq!(r["warnings"][0]["code"], "thickness_correction_degraded");
    for params in [
        json!({"structure":"gcpw","target_ohm":50,"gap_mm":0.3,"width_mm":1,"height_mm":1.6,"eps_r":4.4}),
        json!({"structure":"gcpw","target_ohm":50,"height_mm":1.6,"eps_r":4.4}),
        json!({"structure":"gcpw","target_ohm":50,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"solve_for":"gap"}),
        json!({"structure":"gcpw","target_ohm":50,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"solve_for":"height"}),
        json!({"structure":"gcpw","target_ohm":50,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"minimum_mm":2,"maximum_mm":1}),
        json!({"structure":"gcpw","target_ohm":10000,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4}),
        json!({"structure":"gcpw","gap_mm":0.3,"height_mm":1.6,"eps_r":4.4}),
        json!({"target_ohm":50,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4}),
    ] {
        assert!(wire(SYNTHESIS, params.clone()).is_err(), "{params}");
    }
}

#[test]
fn definitions_are_complete_and_bounded() {
    let rows = definitions();
    assert_eq!(rows.len(), 2);
    for (definition, order) in &rows {
        let properties = definition["parameters"]["properties"].as_object().unwrap();
        let order: Vec<_> = order
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(order.len(), properties.len());
        assert!(order.iter().all(|k| properties.contains_key(*k)));
        assert_eq!(
            &order[..5],
            ["structure", "width_mm", "gap_mm", "height_mm", "eps_r"]
        );
        for (key, property) in properties {
            assert!(property["title"].is_string(), "{key}");
            if key.ends_with("_mm")
                || key.ends_with("_ghz")
                || key.ends_with("_um")
                || key.ends_with("_ohm")
            {
                assert!(property["unit"].is_string(), "{key}");
            }
        }
        assert!(
            definition["parameters"]["required"]
                .as_array()
                .unwrap()
                .contains(&json!("structure"))
        );
        assert!(properties["structure"].get("default").is_none());
        assert_eq!(definition["parameters"]["additionalProperties"], false);
        // The published example runs.
        let id = definition["id"].as_str().unwrap();
        wire(id, definition["example"].clone()).unwrap();
    }
    assert_eq!(rows[0].0["id"], ANALYSIS);
    assert_eq!(rows[1].0["id"], SYNTHESIS);
    assert_eq!(rows[1].1.as_array().unwrap().len(), 15);
}

// --- Defects found by the 2026-11-13 verification ---------------------------

/// Thin-film gold line of the live-page check (case E22).
fn thin_film(frequency: f64) -> Input {
    Input {
        thickness: UM,
        frequency: Some(frequency),
        tan_delta: Some(0.0006),
        resistivity: Some(2.44e-8),
        roughness: 0.,
        ..Input::geometry(Cpw, 10. * UM, 6. * UM, 100. * UM, 12.9)
    }
}

#[test]
fn conductor_loss_is_floored_at_the_dc_resistance_as_on_the_live_page() {
    // Live everythingRF readings of 2026-11-13: the page floors alpha_c at
    // R_dc / (2 Z0) with R_dc = rho/(t W) + rho/(2 t Wg), Wg = 3 (W + 2S)
    // for infinitely wide grounds.
    // E22: 1 GHz, page 6.888 dB/in (271.2 dB/m) "floored at DC resistance",
    // total 6.891 dB/in. The closed form alone reads 3.3121 dB/in.
    let e22 = evaluate(&thin_film(1e9)).unwrap();
    let c = e22.conductor.as_ref().unwrap();
    assert!(c.floored);
    close(
        c.dc_resistance,
        2440. + 2.44e-8 / (2. * UM * 66. * UM),
        1e-12,
    );
    shown(c.dc_resistance, "2624.8");
    shown(conductor_db_per_inch(&e22), "6.888");
    shown(c.alpha_db.unwrap(), "271.2");
    assert_eq!(c.alpha_db.unwrap(), c.dc_floor_db);
    shown(e22.total_db().unwrap() * INCH, "6.891");
    shown(e22.z0, "42.037");
    assert!(has(&e22, "conductor_loss_floored_at_dc"));
    assert!(has(&e22, "metal_thinner_than_three_skin_depths"));
    let message = &e22
        .warnings
        .iter()
        .find(|w| w.code == "conductor_loss_floored_at_dc")
        .unwrap()
        .message;
    assert!(message.contains("130.4 dB/m") && message.contains("271.2 dB/m"));
    assert!(message.contains("3 (W + 2S)"), "{message}");
    // E23: the same line at 10 GHz; the bound is inactive, page 10.47 dB/in.
    let e23 = evaluate(&thin_film(10e9)).unwrap();
    let c = e23.conductor.as_ref().unwrap();
    assert!(!c.floored && c.alpha_db.unwrap() > c.dc_floor_db);
    shown(conductor_db_per_inch(&e23), "10.47");
    assert!(!has(&e23, "conductor_loss_floored_at_dc"));
    // E19: the page default CPW at 100 kHz, page 0.001038 dB/in floored and
    // 0.001043 dB/in total. The closed form alone reads 0.00028195.
    let e19 = evaluate(&Input {
        frequency: Some(100e3),
        ..page(Cpw)
    })
    .unwrap();
    let c = e19.conductor.as_ref().unwrap();
    assert!(c.floored);
    shown(c.dc_resistance, "0.5459");
    shown(conductor_db_per_inch(&e19) * 1e3, "1.038");
    shown(e19.total_db().unwrap() * INCH * 1e3, "1.043");
    // E12 (R9): 10 MHz, not floored, 0.00282 dB/in unchanged.
    let e12 = evaluate(&Input {
        frequency: Some(10e6),
        ..page(Cpw)
    })
    .unwrap();
    assert!(!e12.conductor.as_ref().unwrap().floored);
    shown(conductor_db_per_inch(&e12), "0.00282");
    // 1 kHz: the bound is 0.5459 ohm/m / (2 x 58.03 ohm) = 4.09e-5 dB/mm.
    let low = evaluate(&Input {
        frequency: Some(1e3),
        ..page(Cpw)
    })
    .unwrap();
    close(
        low.conductor.as_ref().unwrap().alpha_db.unwrap() * 1e-3,
        4.09e-5,
        2e-3,
    );
    // A finite ground enters the bound with its own width, and the roughness
    // factor does not multiply the bound.
    let finite = evaluate(&Input {
        frequency: Some(100e3),
        ground_width: Some(2. * MM),
        roughness: 2. * UM,
        ..page(Cpw)
    })
    .unwrap();
    let c = finite.conductor.as_ref().unwrap();
    close(
        c.dc_resistance,
        1.72e-8 / (34.79 * UM * MM) + 1.72e-8 / (2. * 34.79 * UM * 2. * MM),
        1e-12,
    );
    close(
        c.dc_floor_db,
        c.dc_resistance / (2. * frequency(&finite).z0) * DB_PER_NEPER,
        1e-12,
    );
    assert!(c.floored && c.roughness_factor > 1.);
    let message = &finite
        .warnings
        .iter()
        .find(|w| w.code == "conductor_loss_floored_at_dc")
        .unwrap()
        .message;
    assert!(!message.contains("3 (W + 2S)"), "{message}");
    // The wire carries the bound, the flag and the DC resistance.
    let r = wire(ANALYSIS, json!({"structure":"cpw","width_mm":0.01,"gap_mm":0.006,"height_mm":0.1,"eps_r":12.9,"t_mm":0.001,"freq_ghz":1,"tan_delta":0.0006,"resistivity_ohm_m":2.44e-8})).unwrap();
    assert_eq!(r["loss"]["conductor_floored"], true);
    assert_eq!(
        r["loss"]["conductor_db_per_mm"],
        r["loss"]["conductor_dc_floor_db_per_mm"]
    );
    shown(
        r["loss"]["dc_resistance_ohm_per_m"].as_f64().unwrap(),
        "2624.8",
    );
    shown(
        r["loss"]["conductor_db_per_mm"].as_f64().unwrap() * 25.4,
        "6.888",
    );
}

#[test]
fn unusable_loss_inputs_are_listed_and_do_not_refuse_the_geometry() {
    // Live page case E3: the grounded default with only t set to 0 gives
    // 59.974 ohm, eps_eff 2.7714, eps_eff(5 GHz) 2.7821, dielectric loss
    // 0.3197 dB/in and no conductor loss.
    let e3 = evaluate(&Input {
        thickness: 0.,
        ..page(Gcpw)
    })
    .unwrap();
    shown(e3.z0, "59.974");
    shown(e3.eps_eff, "2.7714");
    shown(frequency(&e3).eps_eff, "2.7821");
    shown(dielectric_db_per_inch(&e3), "0.3197");
    assert!(e3.conductor.is_none() && e3.total_db().is_none() && e3.thickness.is_none());
    let lines = e3.not_evaluated.join(" | ");
    assert!(
        lines.contains("resistivity_ohm_m was given but t_mm is 0"),
        "{lines}"
    );
    assert!(
        lines.contains("roughness_um only scales the conductor loss"),
        "{lines}"
    );
    assert!(!lines.contains("provide resistivity_ohm_m"), "{lines}");
    // Without a frequency every loss input is named once and the geometry
    // result is the geometry-only one.
    let quiet = evaluate(&Input {
        frequency: None,
        ..page(Gcpw)
    })
    .unwrap();
    let geometry = evaluate(&page(Gcpw).geometry_only()).unwrap();
    assert_eq!(quiet.z0, geometry.z0);
    assert_eq!(quiet.eps_eff, geometry.eps_eff);
    assert!(
        quiet.frequency.is_none() && quiet.conductor.is_none() && quiet.dielectric_db.is_none()
    );
    assert_eq!(
        quiet.not_evaluated.last().unwrap(),
        "loss inputs not used (tan_delta, resistivity_ohm_m, roughness_um): loss is defined at a frequency; provide freq_ghz"
    );
    assert_eq!(quiet.not_evaluated.len(), geometry.not_evaluated.len() + 1);
    // Roughness without a resistivity.
    let rough = evaluate(&Input {
        resistivity: None,
        ..page(Gcpw)
    })
    .unwrap();
    assert!(rough.conductor.is_none() && rough.dielectric_db.is_some());
    assert!(
        rough
            .not_evaluated
            .iter()
            .any(|line| line.starts_with("roughness:"))
    );
    assert!(
        rough
            .not_evaluated
            .iter()
            .any(|line| line.starts_with("conductor loss: provide resistivity_ohm_m"))
    );
    // Nothing is listed when every input is used.
    assert!(evaluate(&page(Gcpw)).unwrap().not_evaluated.is_empty());
    // Synthesis carries the same rule.
    let (_, o, _) = synthesize(
        &Input {
            frequency: None,
            ..page(Gcpw)
        },
        Solve::Gap,
        50.,
        UM,
        100. * MM,
    )
    .unwrap();
    close(o.z0, 50., 1e-9);
    assert!(
        o.not_evaluated
            .iter()
            .any(|line| line.starts_with("loss inputs not used"))
    );
}

#[test]
fn page_validity_rules_that_were_missing() {
    let warned = |input: &Input, code: &str| has(&evaluate(input).unwrap(), code);
    // Ungrounded CPW on a substrate thinner than W + 2S (page case E7:
    // er 10.2, W 0.5, S 0.25, h 0.635 mm, 10 GHz).
    let code = "cpw_substrate_thinner_than_ground_span";
    let e7 = evaluate(&Input {
        frequency: Some(10e9),
        tan_delta: Some(0.0023),
        ..Input {
            thickness: 34.79 * UM,
            resistivity: Some(1.72e-8),
            roughness: 0.4 * UM,
            ..Input::geometry(Cpw, 0.5 * MM, 0.25 * MM, 0.635 * MM, 10.2)
        }
    })
    .unwrap();
    assert_eq!(
        codes(&e7),
        [code, "electrically_large_cross_section"],
        "the page shows these two notices"
    );
    shown(e7.z0, "47.104");
    shown(e7.total_db().unwrap() * INCH, "0.3294");
    assert!(!warned(&bare(Cpw), code), "h equals W + 2S = 1.6 mm");
    assert!(warned(
        &Input {
            height: 1.599 * MM,
            ..bare(Cpw)
        },
        code
    ));
    assert!(!warned(
        &Input {
            height: 0.5 * MM,
            ..bare(Gcpw)
        },
        code
    ));
    // W/S outside 0.02 to 60, with or without a frequency.
    let code = "extreme_width_to_gap_ratio";
    let wide = evaluate(&Input::geometry(Gcpw, 10. * MM, 0.1 * MM, 1.6 * MM, 4.4)).unwrap();
    close(wide.z0, 17.1516, 1e-5);
    assert!(has(&wide, code));
    let narrow = evaluate(&Input::geometry(Cpw, 0.01 * MM, MM, 1.6 * MM, 4.4)).unwrap();
    close(narrow.z0, 245.885, 1e-5);
    assert!(has(&narrow, code));
    for (w, s, expected) in [
        (6.01, 0.1, true),
        (5.99, 0.1, false),
        (0.0199, 1., true),
        (0.0201, 1., false),
    ] {
        assert_eq!(
            warned(&Input::geometry(Gcpw, w * MM, s * MM, 1.6 * MM, 4.4), code),
            expected,
            "{w} {s}"
        );
    }
    // Between one half of f_TE and f_TE (page: "approaching"); above it only
    // the cutoff warning.
    let code = "approaching_te_cutoff";
    let f_te = C0 / (4. * 1.6 * MM * 3.4f64.sqrt());
    let at = |f: f64| Input {
        frequency: Some(f),
        ..bare(Cpw)
    };
    assert_eq!(
        codes(&evaluate(&at(15.3e9)).unwrap()),
        ["approaching_te_cutoff", "electrically_large_cross_section"],
        "0.60 f_TE"
    );
    assert!(!warned(&at(0.4999 * f_te), code) && warned(&at(0.5001 * f_te), code));
    assert!(warned(&at(f_te * (1. - 1e-9)), code) && !warned(&at(f_te * (1. + 1e-9)), code));
    assert!(warned(&at(f_te * (1. + 1e-9)), "above_te_cutoff"));
    // Delta at 90 % of the gap or more is critical, not a bracket.
    let delta = thickness_delta(MM, 34.79 * UM);
    let thick = Input {
        thickness: 34.79 * UM,
        ..bare(Gcpw)
    };
    let just_below = Input {
        gap: delta / 0.9 * (1. + 1e-6),
        ..thick.clone()
    };
    let just_above = Input {
        gap: delta / 0.9 * (1. - 1e-6),
        ..thick.clone()
    };
    assert!(warned(&just_below, "thickness_correction_degraded"));
    assert!(!warned(&just_below, "thickness_correction_critical"));
    assert!(warned(&just_above, "thickness_correction_critical"));
    assert!(!warned(&just_above, "thickness_correction_degraded"));
    let r7 = evaluate(&Input {
        gap: 0.1 * MM,
        ..page(Gcpw)
    })
    .unwrap();
    close(
        r7.thickness.as_ref().unwrap().delta / (0.1 * MM),
        0.954,
        1e-3,
    );
    let message = &r7.warnings[0];
    assert_eq!(message.code, "thickness_correction_critical");
    assert!(message.message.contains("conductor loss") && message.message.contains("95.37 %"));
}

#[test]
fn thickness_correction_that_raises_the_impedance_is_flagged() {
    let code = "thickness_correction_wrong_direction";
    // cpw W 0.003 mm, S 0.3 mm, h 0.5 mm, er 9.8, t 0.105 mm: Delta is
    // negative and the impedance rises from 174.12 to 241.66 ohm.
    let thick = evaluate(&Input {
        thickness: 0.105 * MM,
        ..Input::geometry(Cpw, 0.003 * MM, 0.3 * MM, 0.5 * MM, 9.8)
    })
    .unwrap();
    close(thick.z0_zero_thickness, 174.12, 1e-4);
    close(thick.z0, 241.66, 1e-4);
    close(
        thick.thickness.as_ref().unwrap().delta,
        -0.001016 * MM,
        1e-3,
    );
    assert!(has(&thick, code));
    let message = &thick
        .warnings
        .iter()
        .find(|w| w.code == code)
        .unwrap()
        .message;
    assert!(message.contains("35 times") && message.contains("241.7") && message.contains("174.1"));
    assert!(message.contains("Use the zero-thickness value"));
    // gcpw W 0.005, S 0.2236, h 0.5, er 50, t 0.1118 mm: 68.61 -> 85.90 ohm
    // with a positive Delta of 8.4 % of the gap.
    let second = evaluate(&Input {
        thickness: 0.1118 * MM,
        ..Input::geometry(Gcpw, 0.005 * MM, 0.2236 * MM, 0.5 * MM, 50.)
    })
    .unwrap();
    close(second.z0_zero_thickness, 68.61, 1e-4);
    close(second.z0, 85.90, 1e-4);
    assert!(second.thickness.as_ref().unwrap().delta > 0.);
    assert!(has(&second, code));
    // Ordinary foils on ordinary traces lower the impedance and stay quiet.
    for structure in [Cpw, Gcpw] {
        for t in [5., 17.5, 34.79, 70.] {
            for w in [0.1, 0.3, 1., 3.] {
                let o = evaluate(&Input {
                    thickness: t * UM,
                    ..Input::geometry(structure, w * MM, 0.3 * MM, 1.6 * MM, 4.4)
                })
                .unwrap();
                assert!(
                    o.z0 < o.z0_zero_thickness && !has(&o, code),
                    "{structure:?} {t} {w}"
                );
            }
        }
    }
}

/// Finite-ground grounded line of the verification: er 9.8, h 0.2 mm,
/// S 0.3 mm, Wg 5 mm, zero thickness.
fn capped(width: f64) -> Input {
    Input {
        ground_width: Some(5. * MM),
        ..Input::geometry(Gcpw, width, 0.3 * MM, 0.2 * MM, 9.8)
    }
}

#[test]
fn finite_ground_grounded_line_warns_where_the_plane_term_is_capped() {
    let code = "finite_ground_gcpw_plane_term_capped";
    // The model's impedance has a minimum of 21.9457 ohm at W = 1.21 mm and
    // then rises to 22.7075 ohm at W = 100 mm.
    let minimum = evaluate(&capped(1.21 * MM)).unwrap();
    let wide = evaluate(&capped(100. * MM)).unwrap();
    close(minimum.z0, 21.9457, 1e-5);
    close(wide.z0, 22.7075, 1e-5);
    assert!(has(&minimum, code) && has(&wide, code));
    assert!(has(&wide, "finite_ground_gcpw_indicative"));
    // Ordinary proportions stay quiet: R3 and a narrow line on this stack.
    assert!(!has(
        &evaluate(&Input {
            ground_width: Some(2. * MM),
            ..page(Gcpw)
        })
        .unwrap(),
        code
    ));
    assert!(!has(&evaluate(&capped(0.2 * MM)).unwrap(), code));
    // Neither infinite grounds nor a line without a plane can raise it.
    assert!(!has(
        &evaluate(&Input {
            ground_width: None,
            ..capped(100. * MM)
        })
        .unwrap(),
        code
    ));
    assert!(!has(
        &evaluate(&Input {
            structure: Cpw,
            ..capped(100. * MM)
        })
        .unwrap(),
        code
    ));
    // Wherever the impedance fails to fall as the trace is widened, the
    // warning is present: the verification's sweep over er, h, S and Wg.
    let mut rising = 0;
    for er in [3.48, 4.4, 9.8] {
        for h in [0.2, 0.508, 1.6] {
            for s_over_h in [0.1, 0.3, 1., 2.] {
                for wg_over_span in [0.2, 1., 5.] {
                    let mut previous: Option<f64> = None;
                    for step in 0..=120 {
                        let w = 0.01 * h * 2000f64.powf(f64::from(step) / 120.);
                        let s = s_over_h * h;
                        let input = Input {
                            ground_width: Some(wg_over_span * (w + 2. * s) * MM),
                            ..Input::geometry(Gcpw, w * MM, s * MM, h * MM, er)
                        };
                        let o = evaluate(&input).unwrap();
                        if previous.is_some_and(|z| o.z0 >= z) {
                            rising += 1;
                            assert!(has(&o, code), "{input:?}");
                        }
                        previous = Some(o.z0);
                    }
                }
            }
        }
    }
    // Fixed ground width, as in the verification's sweeps.
    for er in [3.48, 4.4, 9.8] {
        for h in [0.2, 0.508, 1.6] {
            for s in [0.05, 0.3, 1.] {
                for wg in [0.5, 2., 5.] {
                    let mut previous: Option<f64> = None;
                    for step in 0..=160 {
                        let w = 0.01 * 10000f64.powf(f64::from(step) / 160.);
                        let input = Input {
                            ground_width: Some(wg * MM),
                            ..Input::geometry(Gcpw, w * MM, s * MM, h * MM, er)
                        };
                        let o = evaluate(&input).unwrap();
                        if previous.is_some_and(|z| o.z0 >= z) {
                            rising += 1;
                            assert!(has(&o, code), "{input:?}");
                        }
                        previous = Some(o.z0);
                    }
                }
            }
        }
    }
    assert!(
        rising > 100,
        "the sweep must reach the rising branch: {rising}"
    );
}

#[test]
fn synthesis_finds_every_solution_where_the_impedance_is_not_monotone() {
    // 22.3266 ohm lies between the interior minimum (21.9457 ohm) and the
    // value at the upper bound (22.7075 ohm). An endpoint check refused it
    // with a range that did not contain the minimum.
    let (input, o, found) = synthesize(&capped(MM), Solve::Width, 22.3266, UM, 100. * MM).unwrap();
    assert_eq!(found.solutions.len(), 2, "{:?}", found.solutions);
    assert_eq!(found.solution, found.solutions[0]);
    assert_eq!(input.width, found.solution);
    assert!(found.solutions[0] < 1.21 * MM && found.solutions[1] > 1.21 * MM);
    for width in &found.solutions {
        close(evaluate(&capped(*width)).unwrap().z0, 22.3266, 1e-9);
    }
    close(o.z0, 22.3266, 1e-9);
    let several = o
        .warnings
        .iter()
        .find(|w| w.code == "synthesis_several_solutions")
        .unwrap();
    assert!(
        several.message.contains("2 values give 22.33 ohm"),
        "{}",
        several.message
    );
    assert!(several.message.contains("smallest is returned"));
    // The refusal names the true range, minimum included.
    let below = synthesize(&capped(MM), Solve::Width, 21.9, UM, 100. * MM).unwrap_err();
    assert!(below.contains("gives 21.95 to "), "{below}");
    let above_floor = synthesize(&capped(MM), Solve::Width, 22.0, UM, 100. * MM).unwrap();
    assert_eq!(above_floor.2.solutions.len(), 2);
    // Above the value at the upper bound only the falling branch remains.
    let (_, _, single) = synthesize(&capped(MM), Solve::Width, 30., UM, 100. * MM).unwrap();
    assert_eq!(single.solutions.len(), 1);
    assert_eq!(single.solutions[0], single.solution);
    // A range that ends before the minimum is monotone again.
    let (_, falling, single) = synthesize(&capped(MM), Solve::Width, 22.3266, UM, MM).unwrap();
    assert_eq!(single.solutions.len(), 1);
    close(single.solution, found.solutions[0], 1e-6);
    assert!(!has(&falling, "synthesis_several_solutions"));
    // A range that starts after it selects the other one.
    let (_, _, other) =
        synthesize(&capped(MM), Solve::Width, 22.3266, 1.5 * MM, 100. * MM).unwrap();
    assert_eq!(other.solutions.len(), 1);
    // The curve is nearly flat here, so 1e-10 in ohm is about 1e-8 in width.
    close(other.solution, found.solutions[1], 1e-6);
    // Second verification case: er 50, h 0.408, S 0.405, Wg 1.0007 mm. The
    // analysis value at W = 3.4516 mm was refused by its own synthesis.
    let fixed = Input {
        ground_width: Some(1.0007 * MM),
        ..Input::geometry(Gcpw, MM, 0.405 * MM, 0.408 * MM, 50.)
    };
    let target = evaluate(&Input {
        width: 3.4516 * MM,
        ..fixed.clone()
    })
    .unwrap()
    .z0;
    // The verification quotes 15.1652 ohm for inputs it printed rounded.
    close(target, 15.1652, 2e-4);
    let (_, _, found) = synthesize(&fixed, Solve::Width, target, UM, 100. * MM).unwrap();
    assert_eq!(found.solutions.len(), 2);
    close(found.solutions[1], 3.4516 * MM, 1e-7);
    assert!(found.solution < 2. * MM);
    // Round trips over the verification's finite-ground grid: every analysis
    // value is recovered as one of the reported solutions.
    let mut several = 0;
    for er in [3.48, 9.8, 50.] {
        for h in [0.2, 0.508] {
            for s in [0.1, 0.3] {
                for wg in [1., 5.] {
                    for w in [0.05, 0.3, 1., 3., 10., 40.] {
                        let fixed = Input {
                            ground_width: Some(wg * MM),
                            ..Input::geometry(Gcpw, w * MM, s * MM, h * MM, er)
                        };
                        let target = evaluate(&fixed).unwrap().z0;
                        let (_, _, found) = synthesize(&fixed, Solve::Width, target, UM, 100. * MM)
                            .unwrap_or_else(|e| panic!("{fixed:?}: {e}"));
                        assert!(
                            found
                                .solutions
                                .iter()
                                .any(|x| (x - w * MM).abs() <= 1e-6 * w * MM),
                            "{fixed:?}: {:?}",
                            found.solutions
                        );
                        several += usize::from(found.solutions.len() > 1);
                    }
                }
            }
        }
    }
    assert!(several > 10, "{several}");
    // Gap synthesis with metal on a grounded line whose gap exceeds h.
    let fixed = Input {
        thickness: 0.1 * MM,
        ..Input::geometry(Gcpw, 0.02 * MM, MM, 0.2 * MM, 9.8)
    };
    for gap in [0.3, 1., 3.] {
        let target = evaluate(&Input {
            gap: gap * MM,
            ..fixed.clone()
        })
        .unwrap()
        .z0;
        let (_, _, found) = synthesize(&fixed, Solve::Gap, target, UM, 100. * MM).unwrap();
        assert!(
            found
                .solutions
                .iter()
                .any(|x| (x - gap * MM).abs() <= 1e-6 * gap * MM),
            "{gap}: {:?}",
            found.solutions
        );
    }
    // The monotone reference solutions list exactly one value.
    for (id, fixed, solve, target) in synthesis_cases() {
        let (_, o, found) = synthesize(&fixed, solve, target, UM, 100. * MM).unwrap();
        assert_eq!(found.solutions, [found.solution], "{id}");
        assert!(!has(&o, "synthesis_several_solutions"), "{id}");
    }
    // The wire lists them in millimetres.
    let r = wire(SYNTHESIS, json!({"structure":"gcpw","target_ohm":22.3266,"gap_mm":0.3,"height_mm":0.2,"eps_r":9.8,"ground_width_mm":5})).unwrap();
    let listed = r["synthesis"]["solutions_mm"].as_array().unwrap();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0], r["synthesis"]["solution_mm"]);
    assert!(
        r["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "synthesis_several_solutions")
    );
}

#[test]
fn scan_points_are_geometric_and_end_on_the_bounds() {
    let points = scan_points(UM, 100. * MM);
    assert_eq!(points.len(), 257);
    assert_eq!(points[0], UM);
    assert_eq!(points[256], 100. * MM);
    assert!(points.windows(2).all(|p| p[1] > p[0]));
    close(points[128], (UM * 100. * MM).sqrt(), 1e-15);
    close(points[1] / points[0], 1e5f64.powf(1. / 256.), 1e-12);
    // A degenerate interval does not loop or reorder.
    let tight = scan_points(MM, MM * (1. + 1e-15));
    assert!(tight.windows(2).all(|p| p[1] >= p[0]));
}

// --- Reference file ----------------------------------------------------------

fn analysis_cases() -> Vec<(String, Input)> {
    let mut cases: Vec<(String, Input)> = readings()
        .into_iter()
        .map(|(id, r)| (id.to_owned(), r.input))
        .collect();
    cases.extend([
        (
            "R6".to_owned(),
            Input {
                gap: 0.25 * MM,
                ..page(Gcpw)
            },
        ),
        (
            "R7".to_owned(),
            Input {
                gap: 0.1 * MM,
                ..page(Gcpw)
            },
        ),
        (
            "R9".to_owned(),
            Input {
                frequency: Some(10e6),
                ..page(Cpw)
            },
        ),
        (
            "R10".to_owned(),
            Input {
                frequency: Some(200e6),
                ..page(Cpw)
            },
        ),
    ]);
    for (index, ([w, s, h, er], _)) in WADELL.into_iter().enumerate() {
        cases.push((
            format!("C{}", index + 1),
            Input::geometry(Gcpw, w * MM, s * MM, h * MM, er),
        ));
    }
    cases.extend([
        (
            "L1-cpw-1m-substrate".to_owned(),
            Input {
                height: 1.,
                ..bare(Cpw)
            },
        ),
        (
            "L2-gcpw-er1".to_owned(),
            Input {
                eps_r: 1.,
                ..bare(Gcpw)
            },
        ),
        (
            "L3-gcpw-ground-50mm".to_owned(),
            Input {
                ground_width: Some(50. * MM),
                ..bare(Gcpw)
            },
        ),
        (
            "L4-gcpw-1m-substrate".to_owned(),
            Input {
                height: 1.,
                ..bare(Gcpw)
            },
        ),
        (
            "L5-gcpw-er1-frequency".to_owned(),
            Input {
                eps_r: 1.,
                tan_delta: None,
                ..page(Gcpw)
            },
        ),
        (
            "L6-cpw-ground-1m".to_owned(),
            Input {
                ground_width: Some(1.),
                ..page(Cpw)
            },
        ),
        ("M1-gcpw-geometry".to_owned(), bare(Gcpw)),
        ("M2-cpw-geometry".to_owned(), bare(Cpw)),
        (
            "M3-gcpw-frequency-only".to_owned(),
            Input {
                tan_delta: None,
                resistivity: None,
                roughness: 0.,
                ..page(Gcpw)
            },
        ),
        (
            "M4-cpw-narrow-ground".to_owned(),
            Input {
                ground_width: Some(0.5 * MM),
                ..page(Cpw)
            },
        ),
        (
            "M5-gcpw-smooth-copper".to_owned(),
            Input {
                roughness: 0.,
                ..page(Gcpw)
            },
        ),
        (
            "M6-cpw-er1-metal".to_owned(),
            Input {
                eps_r: 1.,
                tan_delta: None,
                ..page(Cpw)
            },
        ),
        (
            "M7-gcpw-above-cutoff".to_owned(),
            Input {
                frequency: Some(40e9),
                ..page(Gcpw)
            },
        ),
        (
            "M8-cpw-large-cross-section".to_owned(),
            Input {
                frequency: Some(10e9),
                tan_delta: Some(0.02),
                ..Input::geometry(Cpw, 5. * MM, 2. * MM, 1.6 * MM, 4.4)
            },
        ),
        // Verification of 2026-11-13: DC-resistance bound, unusable loss
        // inputs, page validity rules, thick metal and the capped plane term.
        ("V1-thin-film-floored".to_owned(), thin_film(1e9)),
        ("V2-thin-film-10ghz".to_owned(), thin_film(10e9)),
        (
            "V3-cpw-100khz-floored".to_owned(),
            Input {
                frequency: Some(100e3),
                ..page(Cpw)
            },
        ),
        (
            "V4-cpw-finite-ground-rough-floored".to_owned(),
            Input {
                frequency: Some(100e3),
                ground_width: Some(2. * MM),
                roughness: 2. * UM,
                ..page(Cpw)
            },
        ),
        (
            "V5-gcpw-zero-thickness-with-loss-inputs".to_owned(),
            Input {
                thickness: 0.,
                ..page(Gcpw)
            },
        ),
        (
            "V6-gcpw-loss-inputs-without-frequency".to_owned(),
            Input {
                frequency: None,
                ..page(Gcpw)
            },
        ),
        (
            "V7-cpw-thin-substrate".to_owned(),
            Input {
                frequency: Some(10e9),
                tan_delta: Some(0.0023),
                ..Input {
                    thickness: 34.79 * UM,
                    resistivity: Some(1.72e-8),
                    roughness: 0.4 * UM,
                    ..Input::geometry(Cpw, 0.5 * MM, 0.25 * MM, 0.635 * MM, 10.2)
                }
            },
        ),
        (
            "V8-gcpw-extreme-ratio".to_owned(),
            Input::geometry(Gcpw, 10. * MM, 0.1 * MM, 1.6 * MM, 4.4),
        ),
        (
            "V9-cpw-approaching-cutoff".to_owned(),
            Input {
                frequency: Some(15.3e9),
                ..bare(Cpw)
            },
        ),
        (
            "V10-cpw-thick-metal-wrong-direction".to_owned(),
            Input {
                thickness: 0.105 * MM,
                ..Input::geometry(Cpw, 0.003 * MM, 0.3 * MM, 0.5 * MM, 9.8)
            },
        ),
        ("V11-gcpw-plane-term-capped".to_owned(), capped(100. * MM)),
        ("V12-gcpw-capped-minimum".to_owned(), capped(1.21 * MM)),
    ]);
    // Grid over er, W/S, S/h, t, Wg and f, for both structures.
    // er, h (mm), W (mm), S (mm), t (um), Wg (mm), f (Hz).
    type Row = (f64, f64, f64, f64, f64, Option<f64>, f64);
    let grid: [Row; 6] = [
        (2.2, 0.254, 0.4, 0.1, 17.5, None, 10e9),
        (9.8, 0.635, 0.3, 0.15, 5., None, 20e9),
        (3.0, 0.127, 0.2, 0.08, 17.5, Some(0.5), 30e9),
        (11.9, 0.5, 0.05, 0.03, 1., None, 60e9),
        (4.4, 1.6, 3.0, 0.2, 35., Some(5.), 1e9),
        (2.2, 0.787, 2.0, 1.5, 0., None, 2.4e9),
    ];
    for structure in [Cpw, Gcpw] {
        for (index, (er, h, w, s, t, wg, f)) in grid.into_iter().enumerate() {
            cases.push((
                format!("G{}-{}", index + 1, structure.id()),
                Input {
                    thickness: t * UM,
                    ground_width: wg.map(|g| g * MM),
                    frequency: Some(f),
                    tan_delta: Some(0.0009 * er),
                    resistivity: (t > 0.).then_some(1.72e-8),
                    roughness: if t > 0. { 0.5 * UM } else { 0. },
                    ..Input::geometry(structure, w * MM, s * MM, h * MM, er)
                },
            ));
        }
    }
    cases
}
fn reference_input(i: &Input, solved: Option<Solve>) -> Value {
    let mut v = json!({"structure":i.structure.id(),"height_m":i.height,"eps_r":i.eps_r,"thickness_m":i.thickness,"roughness_m":i.roughness});
    if solved != Some(Solve::Width) {
        v["width_m"] = json!(i.width);
    }
    if solved != Some(Solve::Gap) {
        v["gap_m"] = json!(i.gap);
    }
    for (key, value) in [
        ("ground_width_m", i.ground_width),
        ("frequency_hz", i.frequency),
        ("tan_delta", i.tan_delta),
        ("resistivity_ohm_m", i.resistivity),
    ] {
        if let Some(x) = value {
            v[key] = json!(x);
        }
    }
    v
}
fn reference_output(i: &Input, o: &Output) -> Value {
    let grounded = i.structure == Gcpw;
    let mut v = json!({"z0_ohm":o.z0,"eps_eff":o.eps_eff,"z0_zero_thickness_ohm":o.z0_zero_thickness,"eps_eff_zero_thickness":o.eps_eff_zero_thickness,"k1":o.k1,"kt":o.kt,"ratio_k1":o.ratio_k1,"ratio_kt":o.ratio_kt,"filling_factor":o.filling_factor,"warnings":codes(o)});
    v[if grounded { "k3" } else { "k2" }] = json!(o.k_substrate);
    v[if grounded { "ratio_k3" } else { "ratio_k2" }] = json!(o.ratio_substrate);
    let mut put = |key: &str, value: Option<f64>| {
        if let Some(x) = value {
            v[key] = json!(x);
        }
    };
    if let Some(x) = &o.thickness {
        put("delta_m", Some(x.delta));
        put("effective_width_m", Some(x.effective_width));
        put("effective_gap_m", Some(x.effective_gap));
    }
    if let Some(x) = &o.finite_ground {
        put("outer_edge_m", Some(x.outer_edge));
        put("air_side_factor", Some(x.air_side_factor));
    }
    if let Some(x) = &o.frequency {
        if let Some(d) = &x.dispersion {
            put("f_te_hz", Some(d.f_te));
            put("f_over_f_te", Some(d.f_over_f_te));
            put("dispersion_g", Some(d.g));
        }
        put("eps_eff_f", Some(x.eps_eff));
        put("z0_f_ohm", Some(x.z0));
        put("velocity_factor", Some(x.velocity_factor));
        put("phase_velocity_m_per_s", Some(x.phase_velocity));
        put("guided_wavelength_m", Some(x.guided_wavelength));
        put("quarter_wave_m", Some(x.quarter_wave));
        put("delay_s_per_m", Some(x.delay));
        put("inductance_h_per_m", Some(x.inductance));
        put("capacitance_f_per_m", Some(x.capacitance));
    }
    if let Some(x) = &o.conductor {
        put("surface_resistance_ohm_sq", Some(x.surface_resistance));
        put("skin_depth_m", Some(x.skin_depth));
        put("roughness_factor", Some(x.roughness_factor));
        put("conductor_db_per_m", x.alpha_db);
    }
    put("dielectric_db_per_m", o.dielectric_db);
    put("total_db_per_m", o.total_db());
    put("wadell_60pi_zero_thickness_ohm", o.wadell_60pi);
    if let Some(x) = &o.conductor {
        put("dc_resistance_ohm_per_m", Some(x.dc_resistance));
        put("conductor_dc_floor_db_per_m", Some(x.dc_floor_db));
        v["conductor_floored"] = json!(x.floored);
    }
    if let Some(d) = o.frequency.as_ref().and_then(|x| x.dispersion.as_ref()) {
        v["dispersion_in_validity_box"] = json!(d.in_validity_box);
    }
    v["not_evaluated_count"] = json!(o.not_evaluated.len());
    v
}
fn reference_document() -> Value {
    let mut cases = Vec::new();
    for (id, input) in analysis_cases() {
        let output = evaluate(&input).unwrap_or_else(|e| panic!("{id}: {e}"));
        cases.push(json!({"id":id,"kind":"analysis","input":reference_input(&input,None),"output":reference_output(&input,&output)}));
    }
    for (id, fixed, solve, target) in reference_synthesis_cases() {
        let (minimum, maximum) = (UM, 100. * MM);
        let (input, output, found) = synthesize(&fixed, solve, target, minimum, maximum)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        let mut request = reference_input(&fixed, Some(solve));
        request["solve_for"] = json!(solve.id());
        request["target_ohm"] = json!(target);
        request["minimum_m"] = json!(minimum);
        request["maximum_m"] = json!(maximum);
        // The residual is rounding noise below the stop rule and is not a
        // reference number.
        let mut result = reference_output(&input, &output);
        result["solution_m"] = json!(found.solution);
        result["solutions_m"] = json!(found.solutions);
        result["iterations"] = json!(found.iterations);
        if let Some(searched) = found.searched {
            result["searched_bounds_m"] = json!(searched);
        }
        cases.push(json!({"id":id,"kind":"synthesis","input":request,"output":result}));
    }
    json!({
        "schema":"metaclaw.coplanar-reference/1",
        "owner":"rust/metaclaw-runtime/src/suite_service/learning_tools/calculator/coplanar.rs",
        "purpose":"Binding numbers of the runtime coplanar waveguide kernel. Any other implementation of the same model (the browser lesson kernel) must reproduce every number.",
        "units":"SI: metres, hertz, ohms, ohm metres, seconds per metre, henries and farads per metre, decibels per metre. Absent output keys are sections the inputs did not ask for.",
        "regenerate":"Set METACLAW_WRITE_COPLANAR_REFERENCE=1 and run the metaclaw-runtime library test coplanar::tests::reference_file_is_current; review tmp/learning-cpw/coplanar_reference.json before copying it over this file.",
        "comparison":{"this_kernel_relative":1e-12,"other_implementations_relative":1e-10},
        "constants":{"c0_m_per_s":C0,"mu0_h_per_m":MU0,"eta0_ohm":ETA0},
        "synthesis":"Target is the quasi-static impedance z0_ohm. The interval [minimum_m, maximum_m] is narrowed (gap: low = Delta (1 + 1e-9) when minimum <= Delta; width: low = t / 36.58783370684173 (1 + 1e-9) when minimum <= that, high = (t / 4 pi) exp(pi S / (1.25 t) - 1) (1 - 1e-9) when maximum >= that), then scanned on 257 points made by eight rounds of geometric-mean bisection sqrt(a b). A sample that lies strictly above or strictly below both neighbours is refined by 40 golden-section steps between those neighbours (ratio 0.6180339887498949, in the dimension itself) and its midpoint is added. Every sign change of z0 - target between adjacent points is bisected with arithmetic midpoints: stop when |z0 - target| <= 1e-10 max(target, 1); at most 80 halvings. solutions_m lists every crossing in ascending order (crossings closer than 1e-6 relative are one); solution_m is the smallest and iterations are its halvings. warnings lists the kernel codes of the solved geometry, then synthesis_several_solutions when more than one crossing exists.",
        "loss":"conductor_db_per_m is max(closed form x roughness factor, conductor_dc_floor_db_per_m) and conductor_floored says which; dc_resistance_ohm_per_m = rho / (t W) + rho / (2 t Wg) with Wg = 3 (W + 2S) for infinitely wide grounds; the bound is dc_resistance / (2 z0_f_ohm) in nepers per metre.",
        "not_evaluated_count":"Number of not_evaluated lines; a loss input that cannot be used (no frequency, t = 0, roughness without a usable resistivity) adds a line and never refuses.",
        "cases":cases})
}
fn same(a: &Value, b: &Value, path: &str, differences: &mut Vec<String>) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            if (x - y).abs() > 1e-12 * x.abs().max(y.abs()) {
                differences.push(format!("{path}: {x} against {y}"));
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys().filter(|k| !x.contains_key(*k))) {
                match (x.get(key), y.get(key)) {
                    (Some(p), Some(q)) => same(p, q, &format!("{path}/{key}"), differences),
                    _ => differences.push(format!("{path}/{key}: present on one side only")),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (index, (p, q)) in x.iter().zip(y).enumerate() {
                same(p, q, &format!("{path}/{index}"), differences);
            }
        }
        _ if a == b => {}
        _ => differences.push(format!("{path}: {a} against {b}")),
    }
}

#[test]
fn reference_file_is_current() {
    let document = reference_document();
    let cases = document["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 61);
    let mut ids: Vec<_> = cases.iter().map(|c| c["id"].as_str().unwrap()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 61);
    if std::env::var_os("METACLAW_WRITE_COPLANAR_REFERENCE").is_some() {
        let directory =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/learning-cpw");
        std::fs::create_dir_all(&directory).unwrap();
        let mut text = serde_json::to_string_pretty(&document).unwrap();
        text.push('\n');
        std::fs::write(directory.join("coplanar_reference.json"), text).unwrap();
    }
    let stored: Value = serde_json::from_str(include_str!("../coplanar_reference.json")).unwrap();
    let mut differences = Vec::new();
    same(&stored, &document, "", &mut differences);
    assert!(
        differences.is_empty(),
        "coplanar_reference.json is stale:\n{}",
        differences.join("\n")
    );
}
