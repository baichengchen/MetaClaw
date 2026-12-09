//! Pure arithmetic qualification: no CPU or GPU field solves.
use metaclaw_harp::layout_em::line_mode::{
    ModeObservation, align_time_sample, centered_offset_current, centered_staggered_current,
    extract_frequency, extract_frequency_with_currents, mixed_scattering, propagation_constant,
    propagation_constant_with_length, TelegraphObservation,
};
use metaclaw_harp::observe::Complex64;
use metaclaw_harp::{layout_em, physical::PhysicalMesh, two_port};
use nalgebra::Complex;
use serde_json::{Value, json};

type C = Complex<f64>;

fn p(z: C) -> Complex64 {
    Complex64 { re: z.re, im: z.im }
}

fn c(z: Complex64) -> C {
    C::new(z.re, z.im)
}

fn near(actual: Complex64, expected: C, tolerance: f64) {
    assert!(
        (c(actual) - expected).norm() <= tolerance,
        "actual={actual:?}, expected={expected:?}, tolerance={tolerance}"
    );
}

fn observation(gamma: C, zc: C, s: f64, forward: C, backward: C) -> ModeObservation {
    ModeObservation {
        voltages: [-s, 0., s]
            .map(|x| p(forward * (-gamma * x).exp() + backward * (gamma * x).exp())),
        current: p((forward - backward) / zc),
    }
}

#[test]
fn lossy_line_recovers_waves_impedance_and_gamma() {
    let gamma = C::new(8., 340.);
    let zc = C::new(53., -2.1);
    let forward = [C::new(1., 0.2), C::new(-0.3, 0.8)];
    let backward = [C::new(0.15, -0.4), C::new(0.2, 0.1)];
    let rows: Vec<_> = forward
        .iter()
        .zip(backward)
        .map(|(&f, b)| observation(gamma, zc, 0.001, f, b))
        .collect();
    let out = extract_frequency(&rows, 0.001, p(C::new(0., 330.))).unwrap();
    near(out.gamma_per_m, gamma, 1e-10);
    near(out.zc_ohm, zc, 1e-10);
    for i in 0..2 {
        near(out.forward[i], forward[i], 1e-12);
        near(out.backward[i], backward[i], 1e-12);
        near(out.incident[i], forward[i] / zc.sqrt(), 1e-12);
        near(out.reflected[i], backward[i] / zc.sqrt(), 1e-12);
    }
    assert!(out.gamma_residual < 1e-14);
    assert!(out.impedance_residual < 1e-13);
}

#[test]
fn lossless_line_preserves_measured_attenuation() {
    let gamma = C::new(0., 1200.);
    let row = observation(
        gamma,
        C::new(50., 0.),
        0.001,
        C::new(1., 0.),
        C::new(0., 0.),
    );
    let out = extract_frequency(&[row], 0.001, p(gamma)).unwrap();
    near(out.gamma_per_m, gamma, 1e-9);
    assert!(out.gamma_per_m.re.abs() < 1e-9);
}

#[test]
fn lossless_complex_excitations_preserve_unclamped_measurement() {
    let gamma = C::new(0., 1200.);
    let zc = C::new(50., 0.);
    let rows = [
        observation(gamma, zc, 0.001, C::new(1., 0.2), C::new(0.15, -0.4)),
        observation(gamma, zc, 0.001, C::new(0.7, 0.3), C::new(0.69, 0.29)),
    ];
    let out = extract_frequency(&rows, 0.001, p(gamma)).unwrap();
    near(out.gamma_per_m, gamma, 1e-9);
    near(out.zc_ohm, zc, 1e-10);
    assert!(out.gamma_per_m.re.abs() < 1e-9);
}

#[test]
fn noisy_near_lossless_branch_keeps_forward_phase_and_negative_attenuation() {
    let recurrence = C::new(0.7f64.cos(), -1e-8);
    let observation = ModeObservation {
        voltages: [p(recurrence), p(C::new(1., 0.)), p(recurrence)],
        current: p(C::new(0.01, 0.)),
    };
    let (gamma, residual) = propagation_constant_with_length(
        &[observation], 0.001, p(C::new(0., 700.)), 0.01).unwrap();
    assert!(gamma.re < 0.);
    assert!(gamma.im > 0.);
    assert!(residual < 1e-12);
    let error = propagation_constant_with_length(
        &[observation], 0.001, p(C::new(0., 700.)), 1e6).unwrap_err();
    assert!(error.contains("box-length bound"), "{error}");
}

#[test]
fn a_real_only_estimate_does_not_jump_to_a_two_pi_propagation_alias() {
    let row = ModeObservation {
        voltages: [p(C::new(1.0001, 0.)), p(C::new(1., 0.)), p(C::new(1.0001, 0.))],
        current: p(C::new(0.02, 0.)),
    };
    let error = propagation_constant(&[row], 0.001, p(C::new(0., 1.))).unwrap_err();
    assert!(error.contains("forward gamma"), "{error}");
}

#[test]
fn branch_continuity_retains_phase_beyond_two_pi() {
    let gamma = C::new(2., 8300.);
    let row = observation(
        gamma,
        C::new(51., -0.5),
        0.001,
        C::new(0.4, 0.2),
        C::new(0.1, -0.2),
    );
    let out = extract_frequency(&[row], 0.001, p(C::new(1.8, 8290.))).unwrap();
    near(out.gamma_per_m, gamma, 1e-9);
}

#[test]
fn standing_wave_near_unity_reflection_uses_all_excitations() {
    let gamma = C::new(0.2, 600.);
    let zc = C::new(49., -0.1);
    let rows = [
        observation(gamma, zc, 0.0007, C::new(1., 0.), C::new(-0.999999999, 0.)),
        observation(gamma, zc, 0.0007, C::new(0.7, 0.3), C::new(0.69, 0.29)),
    ];
    let out = extract_frequency(&rows, 0.0007, p(C::new(0., 600.))).unwrap();
    near(out.gamma_per_m, gamma, 1e-8);
    near(out.zc_ohm, zc, 1e-9);
    near(out.forward[0], C::new(1., 0.), 1e-11);
    near(out.backward[0], C::new(-0.999999999, 0.), 1e-11);
}

#[test]
fn all_excitation_voltage_nodes_refuse() {
    let row = observation(
        C::new(0., 600.),
        C::new(50., 0.),
        0.001,
        C::new(1., 0.),
        C::new(-1., 0.),
    );
    let error = extract_frequency(&[row], 0.001, p(C::new(0., 600.))).unwrap_err();
    assert!(error.contains("voltage node"), "{error}");
}

#[test]
fn half_wavelength_spacing_refuses() {
    let gamma = C::new(0., 1000.);
    let s = std::f64::consts::PI / gamma.im * (1. + 1e-8);
    let row = observation(gamma, C::new(50., 0.), s, C::new(1., 0.), C::new(0.1, 0.));
    let error = extract_frequency(&[row], s, p(gamma)).unwrap_err();
    assert!(error.contains("half-wave"), "{error}");
}

#[test]
fn zero_spacing_and_nonfinite_observations_refuse() {
    let row = observation(
        C::new(0., 600.),
        C::new(50., 0.),
        0.001,
        C::new(1., 0.),
        C::new(0.1, 0.),
    );
    assert!(extract_frequency(&[row], 0., p(C::new(0., 600.))).is_err());
    let mut bad = row;
    bad.voltages[0].re = f64::NAN;
    assert!(extract_frequency(&[bad], 0.001, p(C::new(0., 600.))).is_err());
}

#[test]
fn temporal_stagger_uses_exact_fourier_phase() {
    let f = 20e9;
    let dt = 1.3e-12;
    let reference = C::new(0.6, -0.2);
    let h_offset = -0.5 * dt;
    let tagged_at_e = reference * C::from_polar(1., std::f64::consts::TAU * f * h_offset);
    near(
        align_time_sample(p(tagged_at_e), f, h_offset).unwrap(),
        reference,
        1e-15,
    );
    assert!(align_time_sample(p(reference), f64::NAN, h_offset).is_err());
}

#[test]
fn spatial_half_cell_centering_is_exact_on_a_lossy_standing_wave() {
    let gamma = C::new(13., 700.);
    let zc = C::new(51., -2.);
    let forward = C::new(1., 0.3);
    let backward = C::new(-0.92, 0.1);
    let h = 0.0004;
    let i = |x: f64| (forward * (-gamma * x).exp() - backward * (gamma * x).exp()) / zc;
    near(
        centered_staggered_current(p(i(-h / 2.)), p(i(h / 2.)), p(gamma), h).unwrap(),
        i(0.),
        1e-15,
    );
}

#[test]
fn unequal_yee_offsets_center_on_the_same_voltage_plane() {
    let gamma = C::new(4., 840.);
    let zc = C::new(47., -0.4);
    let forward = C::new(0.8, 0.3);
    let backward = C::new(-0.74, 0.1);
    let i = |x: f64| (forward * (-gamma * x).exp() - backward * (gamma * x).exp()) / zc;
    near(
        centered_offset_current(p(i(-0.00015)), p(i(0.0003)), p(gamma), 0.00015, 0.0003).unwrap(),
        i(0.),
        1e-15,
    );
    assert!(centered_offset_current(p(i(0.)), p(i(0.)), p(gamma), 0., 0.0003).is_err());
}

#[test]
fn unequal_current_interpolation_has_the_static_distance_weighted_limit() {
    let left = C::new(0.6, -0.2);
    let right = C::new(-0.3, 0.7);
    near(
        centered_offset_current(p(left), p(right), p(C::new(0., 0.)), 0.00001, 0.00002).unwrap(),
        (2. * left + right) / 3.,
        1e-15,
    );
}

#[test]
fn graded_current_interpolation_remains_conditioned_at_100_mhz() {
    let gamma = C::new(
        0.01,
        std::f64::consts::TAU * 100e6 * 2.9f64.sqrt() / 299_792_458.,
    );
    let zc = C::new(51., -0.1);
    let forward = C::new(0.8, 0.3);
    let backward = C::new(-0.74, 0.1);
    let left = 0.000005;
    let right = 0.00001;
    assert!((gamma * (left + right)).sinh().norm() < 1e-4);
    let i = |x: f64| (forward * (-gamma * x).exp() - backward * (gamma * x).exp()) / zc;
    near(
        centered_offset_current(p(i(-left)), p(i(right)), p(gamma), left, right).unwrap(),
        i(0.),
        1e-15,
    );
}

#[test]
fn graded_current_interpolation_refuses_actual_large_weight_amplification() {
    let gamma = C::new(0., 1000.);
    let distance = std::f64::consts::PI / gamma.im * (1. + 1e-8);
    let error = centered_offset_current(
        p(C::new(1., 0.)),
        p(C::new(1., 0.)),
        p(gamma),
        distance / 3.,
        distance * 2. / 3.,
    )
    .unwrap_err();
    assert!(error.contains("weight amplification"), "{error}");
}

#[test]
fn voltage_only_estimate_does_not_read_an_unfinished_current() {
    let gamma = C::new(2., 620.);
    let mut row = observation(
        gamma,
        C::new(50., 0.),
        0.001,
        C::new(1., 0.),
        C::new(0.1, 0.),
    );
    row.current = p(C::new(f64::NAN, f64::NAN));
    let (estimated, residual) = propagation_constant(&[row], 0.001, p(gamma)).unwrap();
    near(estimated, gamma, 1e-10);
    assert!(residual < 1e-14);
    assert!(extract_frequency(&[row], 0.001, p(gamma)).is_err());
}

#[test]
fn zero_current_and_nonpassive_impedance_refuse() {
    let gamma = C::new(2., 620.);
    let mut row = observation(
        gamma,
        C::new(50., 0.),
        0.001,
        C::new(1., 0.),
        C::new(0.1, 0.),
    );
    row.current = p(C::new(0., 0.));
    assert!(
        extract_frequency(&[row], 0.001, p(gamma))
            .unwrap_err()
            .contains("current node")
    );
    let row = observation(
        gamma,
        C::new(-50., 0.),
        0.001,
        C::new(1., 0.),
        C::new(0.1, 0.),
    );
    assert!(
        extract_frequency(&[row], 0.001, p(gamma))
            .unwrap_err()
            .contains("positive real part")
    );
}

#[test]
fn reciprocal_mixed_basis_survives_poor_launches_to_roundoff() {
    // Port 0 is a real lumped port, port 1 an observed lossy line mode.
    // A contains large launch reflections and strongly cross-coupled drives.
    let s = [
        [C::new(0.15, -0.1), C::new(0.7, 0.2)],
        [C::new(0.7, 0.2), C::new(-0.05, 0.1)],
    ];
    let a = [
        [C::new(1., 0.2), C::new(0.65, -0.1)],
        [C::new(0.8, 0.1), C::new(-0.4, 0.7)],
    ];
    let b: [[C; 2]; 2] =
        std::array::from_fn(|i| std::array::from_fn(|j| s[i][0] * a[0][j] + s[i][1] * a[1][j]));
    let gamma = C::new(2., 550.);
    let zc = C::new(62., -1.7);
    let rows: Vec<_> = (0..2)
        .map(|d| observation(gamma, zc, 0.001, a[1][d] * zc.sqrt(), b[1][d] * zc.sqrt()))
        .collect();
    let mode = extract_frequency(&rows, 0.001, p(gamma)).unwrap();
    let incident = vec![a[0].map(p).to_vec(), mode.incident];
    let reflected = vec![b[0].map(p).to_vec(), mode.reflected];
    let (actual, condition) = mixed_scattering(&incident, &reflected, 1e8).unwrap();
    assert!(condition < 10.);
    for i in 0..2 {
        for j in 0..2 {
            near(actual[i][j], s[i][j], 1e-12);
        }
    }
    near(actual[0][1], c(actual[1][0]), 1e-12);
}

#[test]
fn full_three_port_matrix_is_reconstructed() {
    let a = vec![
        vec![p(C::new(1., 0.)), p(C::new(0.1, 0.)), p(C::new(0., 0.))],
        vec![p(C::new(0., 0.)), p(C::new(2., 0.)), p(C::new(0.2, 0.))],
        vec![p(C::new(0.2, 0.)), p(C::new(0., 0.)), p(C::new(1., 0.))],
    ];
    let s = [[0.1, 0.2, 0.3], [0.2, 0.4, 0.1], [0.3, 0.1, 0.2]];
    let b: Vec<Vec<_>> = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| p((0..3).map(|k| c(a[k][j]) * s[i][k]).sum()))
                .collect()
        })
        .collect();
    let (out, _) = mixed_scattering(&a, &b, 1e8).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            near(out[i][j], C::new(s[i][j], 0.), 1e-14);
        }
    }
}

#[test]
fn singular_incident_basis_refuses_with_condition_number() {
    let a = vec![vec![p(C::new(1., 0.)); 2]; 2];
    let error = mixed_scattering(&a, &a, 1e8).unwrap_err();
    assert!(error.contains("condition number"), "{error}");
    assert!(error.contains("ill-conditioned"), "{error}");
}

fn probe_board(axis: usize) -> Value {
    let mut value = json!({
        "schema":"metahz.layout-em-input/2", "project_id":"probe_weights", "project_revision":0,
        "conductor_model":"pec",
        "polygons":[
            {"id":"line","layer":"signal","holes_mm":[],"points_mm":[[0.,-0.5],[6.,-0.5],[6.,0.5],[0.,0.5]]},
            {"id":"ground","layer":"ground","holes_mm":[],"points_mm":[[-0.25,-1.],[6.25,-1.],[6.25,1.],[-0.25,1.]]}
        ],
        "substrate":{"epsilon_r":3.8,"loss_tangent":0.,"thickness_mm":0.5,"bounds_mm":[-0.5,6.5,-1.5,1.5]},
        "vias":[],
        "ports":[
            {"id":"P1","kind":"edge_gap","polygon_id":"line","at_mm":[0.,0.],"width_mm":1.,"axis":"x","reference_ohms":50.,"line_mode":{"plane_offset_mm":1.5,"probe_spacing_mm":0.5}},
            {"id":"P2","kind":"edge_gap","polygon_id":"line","at_mm":[6.,0.],"width_mm":1.,"axis":"x","reference_ohms":50.,"line_mode":{"plane_offset_mm":1.5,"probe_spacing_mm":0.5}}
        ],
        "frequencies_hz":[8e9,10e9,12e9],
        "settings":{"device":"cuda:0","max_cell_mm":0.25,"duration_ns":0.1,"air_padding_mm":0.5,"pml_cells":4,"cpu_threads":1,"max_wall_s":120.,"memory_limit_mb":1024}
    });
    if axis == 1 {
        for polygon in value["polygons"].as_array_mut().unwrap() {
            for point in polygon["points_mm"].as_array_mut().unwrap() {
                point.as_array_mut().unwrap().swap(0, 1);
            }
            // Swapping axes reverses winding; preserve the authored outer ring.
            polygon["points_mm"].as_array_mut().unwrap().reverse();
        }
        for port in value["ports"].as_array_mut().unwrap() {
            port["at_mm"].as_array_mut().unwrap().swap(0, 1);
            port["axis"] = json!("y");
        }
        value["substrate"]["bounds_mm"] = json!([-1.5, 1.5, -0.5, 6.5]);
    }
    value
}

fn yee_position(mesh: &PhysicalMesh, index: usize, electric: bool) -> (usize, [f64; 3]) {
    let (component, grid) = mesh.layout.decode(index, electric);
    let position = std::array::from_fn(|axis| {
        if electric {
            if axis == component {
                (mesh.axes[axis][grid[axis]] + mesh.axes[axis][grid[axis] + 1]) / 2.
            } else {
                mesh.axes[axis][grid[axis] + 1]
            }
        } else if axis == component {
            mesh.axes[axis][grid[axis]]
        } else {
            (mesh.axes[axis][grid[axis]] + mesh.axes[axis][grid[axis] + 1]) / 2.
        }
    });
    (component, position)
}

#[test]
fn physical_probe_weights_integrate_voltage_and_closed_current_on_both_axes() {
    // This constructs coefficients only. No executor, CPU time step or GPU is run.
    for axis in 0..2 {
        let source = probe_board(axis);
        for factor in [1., 0.5] {
            let compiled = layout_em::compile(&source, factor, &[10e9]).unwrap();
            // The weights depend on the mesh only. Without canonical-cuda the
            // build refuses a `cuda` request at admission, so name the CPU
            // reference device explicitly (HARP-044) to reach the mesh.
            let mut native = compiled.native.clone();
            if !cfg!(feature = "canonical-cuda") {
                native["settings"]["device"] = serde_json::json!("cpu");
            }
            let admitted = two_port::admit(&native).unwrap();
            let problem = two_port::construct(&admitted).unwrap();
            let mesh = &problem.mesh;
            let channels = layout_em::mode::channels(&native, mesh).unwrap();
            assert_eq!(channels.len(), 18);
            let transverse = 1 - axis;
            let handedness = if axis == 0 { 1. } else { -1. };
            let height = 0.0005;
            let current_density = 2.3e6;
            let physical_e =
                |position: [f64; 3]| -(500. + 120_000. * position[axis] + 80_000. * position[2]);
            let physical_h = |component: usize, position: [f64; 3]| {
                if component == transverse {
                    17. - handedness * current_density * (position[2] - height) / 2.
                } else if component == 2 {
                    -4. + handedness * current_density * position[transverse] / 2.
                } else {
                    0.
                }
            };
            let integrate = |channel: &[(bool, usize, f64)]| {
                channel
                    .iter()
                    .map(|&(electric, index, weight)| {
                        let (component, position) = yee_position(mesh, index, electric);
                        let normalized = if electric {
                            assert_eq!(component, 2);
                            physical_e(position) / mesh.ie[index]
                        } else {
                            let bounds = mesh.control(index, true);
                            let volume = (bounds[1] - bounds[0])
                                * (bounds[3] - bounds[2])
                                * (bounds[5] - bounds[4]);
                            physical_h(component, position) * volume / mesh.sh[index]
                        };
                        weight * normalized
                    })
                    .sum::<f64>()
            };
            for (port, sign) in [1., -1.].into_iter().enumerate() {
                let plane = if port == 0 { 0.0015 } else { 0.0045 };
                for section in 0..3 {
                    let coordinate = plane + sign * (section as f64 - 1.) * 0.0005;
                    let expected =
                        (500. + 120_000. * coordinate) * height + 40_000. * height * height;
                    let measured = integrate(&channels[9 * port + section]);
                    assert!(
                        (measured - expected).abs() < 1e-12,
                        "axis={axis} factor={factor} port={port} section={section}: {measured} != {expected}"
                    );
                }
                for loop_index in 3..9 {
                    let row = &channels[9 * port + loop_index];
                    let mut lateral = Vec::new();
                    let mut vertical = Vec::new();
                    for &(electric, index, _) in row {
                        assert!(!electric);
                        let (component, position) = yee_position(mesh, index, false);
                        if component == 2 {
                            lateral.push(position[transverse]);
                        }
                        if component == transverse {
                            vertical.push(position[2]);
                        }
                    }
                    let extent = |samples: &[f64]| {
                        samples.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                            - samples.iter().copied().fold(f64::INFINITY, f64::min)
                    };
                    let area = extent(&lateral) * extent(&vertical);
                    assert!(area > 0.);
                    let expected = sign * current_density * area;
                    let measured = integrate(row);
                    assert!(
                        (measured - expected).abs() < 1e-12,
                        "axis={axis} factor={factor} port={port} loop={loop_index}: {measured} != {expected}"
                    );
                }
            }
        }
    }
}

fn telegraph_observation(gamma: C, zc: C, s: f64, forward: C, backward: C) -> TelegraphObservation {
    let v = |x: f64| forward * (-gamma * x).exp() + backward * (gamma * x).exp();
    let i = |x: f64| (forward * (-gamma * x).exp() - backward * (gamma * x).exp()) / zc;
    TelegraphObservation { voltages: [-s, 0., s].map(|x| p(v(x))), currents: [-s, 0., s].map(|x| p(i(x))) }
}

#[test]
fn telegraph_low_frequency_recovers_mode_without_second_difference_inversion() {
    let gamma = C::new(-0.002, std::f64::consts::TAU * 100e6 * 2.9f64.sqrt() / 299_792_458.);
    let zc = C::new(51., -0.1);
    let s = 0.00009;
    let f = [C::new(1., 0.2), C::new(0.3, -0.8)];
    let b = [C::new(0.15, -0.4), C::new(-0.8, 0.1)];
    let rows: Vec<_> = f.iter().zip(b).map(|(&f,b)| telegraph_observation(gamma,zc,s,f,b)).collect();
    let out = extract_frequency_with_currents(&rows,s,p(C::new(0.,gamma.im)),0.01).unwrap();
    assert_eq!(out.extraction_method,"voltage_current_telegraph");
    assert!(out.voltage_condition > 1e4);
    assert!(out.wave_condition.is_finite());
    assert!(out.telegraph_residual.unwrap() < 1e-10);
    near(out.gamma_per_m,gamma,1e-10);
    near(out.zc_ohm,zc,1e-9);
    for k in 0..2 { near(out.forward[k],f[k],1e-11); near(out.backward[k],b[k],1e-11); }
}

#[test]
fn high_frequency_uses_the_voltage_recurrence_with_supplied_currents() {
    let gamma = C::new(2.,700.);
    let rows = [telegraph_observation(gamma,C::new(50.,0.),0.001,C::new(1.,0.2),C::new(0.1,-0.2))];
    let out = extract_frequency_with_currents(&rows,0.001,p(gamma),0.01).unwrap();
    assert_eq!(out.extraction_method,"three_voltage");
    assert!(out.voltage_condition < 1e4);
    assert_eq!(out.telegraph_residual,None);
    near(out.gamma_per_m,gamma,1e-10);
}

#[test]
fn low_frequency_refuses_inconsistent_telegraph_data() {
    let gamma = C::new(0.01,3.5);
    let mut rows = [
        telegraph_observation(gamma,C::new(50.,0.),0.00009,C::new(1.,0.2),C::new(0.1,-0.2)),
        telegraph_observation(gamma,C::new(50.,0.),0.00009,C::new(0.2,0.1),C::new(-0.1,0.3)),
    ];
    rows[1].currents[0].re += 1e-5;
    let error = extract_frequency_with_currents(&rows,0.00009,p(gamma),1e-9).unwrap_err();
    assert!(error.contains("telegraph residual"),"{error}");
}

#[test]
fn recurrence_residual_bound_is_independent_of_phase_and_attenuation() {
    let gamma = C::new(2.,700.);
    let mut rows = [
        observation(gamma,C::new(50.,0.),0.001,C::new(1.,0.),C::new(0.1,0.)),
        observation(gamma,C::new(50.,0.),0.001,C::new(0.1,0.),C::new(1.,0.)),
    ];
    rows[0].voltages[0].re += 0.1;
    let error = propagation_constant(&rows,0.001,p(gamma)).unwrap_err();
    assert!(error.contains("residual"),"{error}");
}
