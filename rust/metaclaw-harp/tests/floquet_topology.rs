//! Mixed-boundary tests run the actual Direct stepper, including CPML memory
//! recurrence and all six staggered fields. They are not RF qualification.
use metaclaw_harp::floquet::{
    contract::{BACKEND, C0, REQUEST_SCHEMA, Request, SOURCE_COLUMNS},
    solver::{Plan, State},
};
use serde_json::{Value, json};

fn request(control: Option<&str>) -> Request {
    let lx = 2.8_f64;
    let ly = lx * 3_f64.sqrt();
    let d = C0 / 81e9 / 2.;
    let radial = (std::f64::consts::TAU * 85e9 / C0).hypot(40. * 10_f64.ln() / (20. * d));
    let mut modes: Vec<Value> = Vec::new();
    for m in -3..=3 {
        for n in -4..=4 {
            let g = (std::f64::consts::TAU * f64::from(m) / (lx * 1e-3))
                .hypot(std::f64::consts::TAU * f64::from(n) / (ly * 1e-3));
            if g <= radial {
                for polarization in ["TE", "TM"] {
                    modes.push(json!({"m":m,"n":n,"polarization":polarization}));
                }
            }
        }
    }
    Request::from_json(&json!({
        "schema":REQUEST_SCHEMA,"case_id":"HEX_1P8MM","control_id":control,"backend":BACKEND,
        "geometry_mm":{"hole_flat_to_flat":1.8,"pitch":lx,"lx":lx,"ly":ly,"thickness":1.},
        "materials":{"air":{"eps_r":1.,"mu_r":1.,"sigma_s_m":0.},
            "screen":{"eps_r":3.,"mu_r":1.,"sigma_s_m":10.,"extra_loss_tangent":0.}},
        "boundaries":{"x":{"translation_mm":[lx,0.,0.],"phase_rad":0.},
            "y":{"translation_mm":[0.,ly,0.],"phase_rad":0.},"z":"cpml","k_parallel_per_m":[0.,0.]},
        "ports":[{"id":"P1","normal":[0.,0.,1.],"measurement_z_mm":0.5+d*1e3,"reference_z_mm":0.5},
            {"id":"P2","normal":[0.,0.,-1.],"measurement_z_mm":-0.5-d*1e3,"reference_z_mm":-0.5}],
        "source_columns":SOURCE_COLUMNS,"modes":modes,"frequencies_hz":[81e9],
        "mesh":{"max_step_mm":0.25},
        "time":{"cfl":0.8,"steps":2000,"pulse_sigma_s":30e-12,"pulse_delay_s":180e-12},
        "exterior":{"source_gap_mm":1.,"source_to_cpml_gap_mm":1.5,"cpml_cells":8,
            "cpml_order":3,"cpml_target_reflection":1e-10,"cpml_kappa_max":5.,"cpml_alpha_max_per_s":1e10},
        "resources":{"max_memory_bytes":536870912,"max_wall_seconds":60.,"frequency_chunk_size":1},
        "accuracy":{"profile":"HARP_FLOQUET_20261031","complex_amplitude":0.01,"power":0.01,
            "temporal":0.005,"passivity_eigenvalue":1.02,"forbidden_power":1e-4,"incoming_amplitude":0.01}
    })).unwrap()
}

fn seed(p: &Plan, s: &mut State) {
    let g = &p.request.grid;
    for c in 0..3 {
        for k in 1..g.nz - 1 {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let q = g.index(i, j, k);
                    let t = (i * 13 + j * 17 + k * 19 + c * 23) as f64;
                    s.e[c][q] = 1e-4 * (t * 0.173).sin();
                    s.h[c][q] = 1e-4 / 377. * (t * 0.219).cos();
                }
            }
        }
    }
}

fn translate(p: &Plan, from: &State, to: &mut State, sx: usize, sy: usize) {
    let g = &p.request.grid;
    for c in 0..3 {
        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let a = g.index(i, j, k);
                    let b = g.index((i + sx) % g.nx, (j + sy) % g.ny, k);
                    to.e[c][b] = from.e[c][a];
                    to.h[c][b] = from.h[c][a];
                }
            }
        }
    }
}

fn assert_translation(p: &Plan, a: &State, b: &State, sx: usize, sy: usize) {
    let g = &p.request.grid;
    let mut max_error = 0_f64;
    let mut peak = 0_f64;
    for c in 0..3 {
        for k in 0..g.nz {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let q = g.index(i, j, k);
                    let translated = g.index((i + sx) % g.nx, (j + sy) % g.ny, k);
                    max_error = max_error.max((a.e[c][q] - b.e[c][translated]).abs());
                    max_error = max_error.max(377. * (a.h[c][q] - b.h[c][translated]).abs());
                    peak = peak.max(a.e[c][q].abs()).max(377. * a.h[c][q].abs());
                }
            }
        }
    }
    assert!(
        max_error <= 1e-11 * peak.max(1e-10),
        "error={max_error} peak={peak}"
    );
}

#[test]
fn every_staggered_component_and_cpml_history_commutes_with_periodic_corner_wrap() {
    let p = Plan::new(request(Some("CTRL_EMPTY"))).unwrap();
    for column in 0..4 {
        let mut a = State::new(&p);
        let mut b = State::new(&p);
        seed(&p, &mut a);
        // Both directions cross a corner: this exercises forward and backward
        // curl neighbours and the full XY extent of each Z-CPML layer.
        let shift = if column % 2 == 0 {
            (1, p.request.grid.ny - 1)
        } else {
            (p.request.grid.nx - 1, 1)
        };
        translate(&p, &a, &mut b, shift.0, shift.1);
        for _ in 0..12 {
            a.step(&p, column);
            b.step(&p, column);
            assert_translation(&p, &a, &b, shift.0, shift.1);
        }
    }
}

#[test]
fn wrapped_hex_material_operator_preserves_actual_half_cell_translation() {
    let p = Plan::new(request(None)).unwrap();
    let shift = (p.request.grid.nx / 2, p.request.grid.ny / 2);
    let mut a = State::new(&p);
    let mut b = State::new(&p);
    seed(&p, &mut a);
    translate(&p, &a, &mut b, shift.0, shift.1);
    for _ in 0..12 {
        a.step(&p, 0);
        b.step(&p, 0);
        assert_translation(&p, &a, &b, shift.0, shift.1);
    }
}

#[test]
fn four_physical_sheet_sources_have_no_lateral_seam_or_terminal_load() {
    let p = Plan::new(request(Some("CTRL_EMPTY"))).unwrap();
    let g = &p.request.grid;
    for column in 0..4 {
        let mut s = State::new(&p);
        for _ in 0..120 {
            s.step(&p, column);
        }
        let pol = column % 2;
        let mut electric_peak = 0_f64;
        for k in 1..g.nz - 1 {
            let q0 = g.index(0, 0, k);
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let q = g.index(i, j, k);
                    electric_peak = electric_peak.max(s.e[pol][q].abs());
                    for c in 0..3 {
                        assert_eq!(s.e[c][q], s.e[c][q0]);
                        assert_eq!(s.h[c][q], s.h[c][q0]);
                    }
                    assert_eq!(s.e[1 - pol][q], 0.);
                    assert_eq!(s.e[2][q], 0.);
                    assert_eq!(s.h[pol][q], 0.);
                    assert_eq!(s.h[2][q], 0.);
                }
            }
        }
        assert!(
            electric_peak > 1e-8,
            "physical source did not reach the grid"
        );
        assert_eq!(s.completed_steps, 120);
        // An independent source always starts with fresh fields and counters.
        let reset = State::new(&p);
        assert_eq!(reset.completed_steps, 0);
        assert!(reset.e.iter().chain(&reset.h).flatten().all(|&x| x == 0.));
    }
}

#[test]
fn reverse_sheet_sources_and_both_cpml_exteriors_obey_staggered_z_mirror() {
    let p = Plan::new(request(Some("CTRL_EMPTY"))).unwrap();
    let g = &p.request.grid;
    for pol in 0..2 {
        let mut down = State::new(&p);
        let mut up = State::new(&p);
        for _ in 0..200 {
            down.step(&p, pol);
            up.step(&p, 2 + pol);
        }
        let mut peak = 0_f64;
        let mut error = 0_f64;
        // Tangential E is node-centred in z; tangential H is half-centred.
        // The top E ghost at index nz equals the stored bottom E node zero.
        for k in 1..g.nz {
            let a = g.index(0, 0, k);
            let b = g.index(0, 0, g.nz - k);
            error = error.max((down.e[pol][a] - up.e[pol][b]).abs());
            peak = peak.max(down.e[pol][a].abs());
        }
        for k in 0..g.nz {
            let a = g.index(0, 0, k);
            let b = g.index(0, 0, g.nz - 1 - k);
            error = error.max(377. * (down.h[1 - pol][a] + up.h[1 - pol][b]).abs());
        }
        assert!(peak > 1e-6);
        assert!(
            error < 1e-11 * peak,
            "staggered mirror error={error}, peak={peak}"
        );
    }
}

#[test]
fn threaded_direct_matches_serial_bitwise_for_fields_cpml_and_four_sources() {
    let mut serial_plan = Plan::new(request(None)).unwrap();
    let mut threaded_plan = Plan::new(request(None)).unwrap();
    serial_plan.set_threads(1).unwrap();
    threaded_plan.set_threads(4).unwrap();
    assert_eq!(serial_plan.threads, 1);
    assert_eq!(threaded_plan.threads, 4);
    assert!(threaded_plan.set_threads(0).is_err());
    assert!(threaded_plan.set_threads(17).is_err());
    for column in 0..4 {
        let mut serial = State::new(&serial_plan);
        let mut threaded = State::new(&threaded_plan);
        seed(&serial_plan, &mut serial);
        seed(&threaded_plan, &mut threaded);
        for step in 0..32 {
            serial.step(&serial_plan, column);
            threaded.step(&threaded_plan, column);
            for (a, b) in serial
                .e
                .iter()
                .chain(&serial.h)
                .zip(threaded.e.iter().chain(&threaded.h))
            {
                for (q, (&a, &b)) in a.iter().zip(b).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "column={column} step={step} cell={q}"
                    );
                }
            }
            for (a, b) in serial
                .cpml_histories()
                .into_iter()
                .zip(threaded.cpml_histories())
            {
                for (q, (&a, &b)) in a.iter().zip(b).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "CPML column={column} step={step} cell={q}"
                    );
                }
            }
            assert_eq!(serial.completed_steps, threaded.completed_steps);
        }
    }
}
