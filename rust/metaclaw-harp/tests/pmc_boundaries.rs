//! Small arithmetic fixtures only; these do not qualify an antenna solution.
use metaclaw_harp::{
    boundary::BoundaryWalls,
    float64::{Coefficients, update_e_cell, update_h_cell},
    physical::{EPS0, MU0, PhysicalMesh},
};
use std::f64::consts::PI;

fn vacuum(cells: [usize; 3]) -> PhysicalMesh {
    let axes = cells.map(|n| (0..=n).map(|j| j as f64 * 0.001).collect());
    PhysicalMesh::compile(axes, &[], &[], &[]).unwrap()
}

fn identity_profiles(mesh: &PhysicalMesh) -> Vec<f64> {
    (0..mesh.layout.profile_rows())
        .flat_map(|_| [1., 0., 1.])
        .collect()
}

fn coefficients<'a>(
    mesh: &'a PhysicalMesh,
    ca: &'a [f64],
    cb: &'a [f64],
    profiles: &'a [f64],
) -> Coefficients<'a> {
    Coefficients {
        widths: &mesh.widths,
        sh: &mesh.sh,
        ie: &mesh.ie,
        ca,
        cb,
        profiles,
        pec: &mesh.pec,
    }
}

fn step(mesh: &PhysicalMesh, dt: f64, c: &Coefficients<'_>, e: &mut [f64], h: &mut [f64]) {
    for (t, v) in h.iter_mut().enumerate() {
        *v = update_h_cell(t, &mesh.layout, dt, c, e, *v, [0.; 2]).value;
    }
    for (t, v) in e.iter_mut().enumerate() {
        *v = update_e_cell(t, &mesh.layout, c, h, *v, [0.; 2]).value;
    }
}

/// Exactly conserved staggered leapfrog energy, not the oscillating
/// simultaneous-time sum of E^2 and H^2. H here precedes the next H update.
fn energy(mesh: &PhysicalMesh, dt: f64, e: &[f64], h: &[f64], profiles: &[f64]) -> f64 {
    let zero = vec![0.; e.len()];
    let one = vec![1.; e.len()];
    let c = coefficients(mesh, &zero, &one, profiles);
    let cross: f64 = e
        .iter()
        .enumerate()
        .map(|(t, v)| v * update_e_cell(t, &mesh.layout, &c, h, 0., [0.; 2]).value)
        .sum();
    0.5 * (e.iter().chain(h).map(|v| v * v).sum::<f64>() - dt * cross)
}

#[test]
fn magnetic_wall_masks_exactly_the_dual_plane_components() {
    let mesh = vacuum([7, 6, 5]);
    for face in 0..6 {
        let axis = face / 2;
        let side = face % 2;
        let mut walls = BoundaryWalls::default();
        walls.pmc[face] = true;
        let mut prepared = mesh.clone();
        walls.apply(&mut prepared).unwrap();
        for t in 0..mesh.layout.count(true) {
            let (c, q) = mesh.layout.decode(t, true);
            let expected = c == axis
                && q[axis]
                    == if side == 0 {
                        0
                    } else {
                        mesh.layout.v[axis] as usize - 1
                    };
            assert_eq!(prepared.pec[t] != 0, expected);
        }
        for t in 0..mesh.layout.count(false) {
            let (c, q) = mesh.layout.decode(t, false);
            let expected = c != axis
                && q[axis]
                    == if side == 0 {
                        0
                    } else {
                        mesh.layout.v[axis] as usize - 1
                    };
            assert_eq!(prepared.sh[t] == 0., expected);
            assert_eq!(prepared.h_excluded[t] != 0, expected);
        }
    }
}

#[test]
fn no_magnetic_wall_preserves_coefficients_and_trajectory_bits() {
    let reference = vacuum([5, 4, 6]);
    let mut prepared = reference.clone();
    BoundaryWalls::default().apply(&mut prepared).unwrap();
    assert_eq!(reference.sh, prepared.sh);
    assert_eq!(reference.ie, prepared.ie);
    assert_eq!(reference.pec, prepared.pec);
    let dt = reference.cfl_limit() * 0.8;
    let ca = vec![1.; reference.layout.count(true)];
    let cb = vec![dt; ca.len()];
    let profiles = identity_profiles(&reference);
    let mut e: Vec<f64> = (0..ca.len()).map(|i| ((i * 13 + 3) as f64).sin()).collect();
    let mut h = vec![0.; reference.layout.count(false)];
    let (mut e1, mut h1) = (e.clone(), h.clone());
    for _ in 0..32 {
        step(
            &reference,
            dt,
            &coefficients(&reference, &ca, &cb, &profiles),
            &mut e,
            &mut h,
        );
        step(
            &prepared,
            dt,
            &coefficients(&prepared, &ca, &cb, &profiles),
            &mut e1,
            &mut h1,
        );
    }
    assert!(e.iter().zip(&e1).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(h.iter().zip(&h1).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn mixed_closed_cavity_conserves_discrete_energy_for_10000_steps() {
    let mut mesh = vacuum([5, 4, 6]);
    let walls = BoundaryWalls {
        pmc: [true, true, false, false, true, false],
    };
    walls.apply(&mut mesh).unwrap();
    let dt = mesh.cfl_limit() * 0.7;
    let ca = vec![1.; mesh.layout.count(true)];
    let cb = vec![dt; ca.len()];
    let profiles = identity_profiles(&mesh);
    let c = coefficients(&mesh, &ca, &cb, &profiles);
    c.validate(&mesh.layout).unwrap();
    let mut e: Vec<f64> = (0..ca.len())
        .map(|i| {
            if mesh.pec[i] == 0 {
                ((i * 17 + 5) as f64).sin()
            } else {
                0.
            }
        })
        .collect();
    // A zero initial magnetic state also keeps discarded guard DOFs and
    // normal magnetic flux at the PEC exterior zero throughout the run.
    let mut h = vec![0.; mesh.layout.count(false)];
    let initial = energy(&mesh, dt, &e, &h, &profiles);
    let mut worst = 0f64;
    for i in 0..10_000 {
        step(&mesh, dt, &c, &mut e, &mut h);
        if i % 100 == 99 {
            let relative = (energy(&mesh, dt, &e, &h, &profiles) / initial - 1.).abs();
            worst = worst.max(relative);
        }
    }
    eprintln!("BND mixed cavity: maximum relative modified-energy drift = {worst:.17e}");
    assert!(worst <= 1e-10, "modified-energy drift {worst:.17e}");
}

#[test]
fn pmc_cavity_resonances_match_exact_yee_dispersion() {
    // PMC at x=(0.5,Nx-0.5) dx; PEC at z=(0,Nz) dz. E_y is even at
    // the x walls and zero at the z walls. Translation in y is allowed.
    let cells = [17, 3, 18];
    let mut mesh = vacuum(cells);
    BoundaryWalls {
        pmc: [true, true, false, false, false, false],
    }
    .apply(&mut mesh)
    .unwrap();
    let dt = mesh.cfl_limit() * 0.8;
    let ca = vec![1.; mesh.layout.count(true)];
    let cb = vec![dt; ca.len()];
    let profiles = identity_profiles(&mesh);
    let c = coefficients(&mesh, &ca, &cb, &profiles);
    let light = 1. / (EPS0 * MU0).sqrt();
    let dx = 0.001;
    let lx = (cells[0] - 1) as f64 * dx;
    let lz = cells[2] as f64 * dx;
    for (mx, mz) in [(0usize, 1usize), (1, 1), (2, 3)] {
        let mut e = vec![0.; ca.len()];
        for (t, value) in e.iter_mut().enumerate() {
            let (component, q) = mesh.layout.decode(t, true);
            if component == 1 {
                *value = mesh.mass[t].sqrt()
                    * (mx as f64 * PI * (q[0] as f64 + 0.5) / (cells[0] - 1) as f64).cos()
                    * (mz as f64 * PI * (q[2] + 1) as f64 / cells[2] as f64).sin();
            }
        }
        let e0 = e.clone();
        let norm = e0.iter().map(|v| v * v).sum::<f64>();
        let mut h = vec![0.; mesh.layout.count(false)];
        step(&mesh, dt, &c, &mut e, &mut h);
        let ratio = e.iter().zip(&e0).map(|(a, b)| a * b).sum::<f64>() / norm;
        let observed = ((1. + ratio) / 2.).acos() / dt;
        let space = light * 2. / dx
            * ((mx as f64 * PI / (2. * (cells[0] - 1) as f64))
                .sin()
                .powi(2)
                + (mz as f64 * PI / (2. * cells[2] as f64)).sin().powi(2))
            .sqrt();
        let expected = 2. / dt * (dt * space / 2.).asin();
        let continuum = light * PI * ((mx as f64 / lx).powi(2) + (mz as f64 / lz).powi(2)).sqrt();
        let dispersion_bound = (expected / continuum - 1.).abs() + 1e-12;
        let discrete_relative = (observed / expected - 1.).abs();
        let continuum_relative = (observed / continuum - 1.).abs();
        eprintln!(
            "BND PMC mode ({mx}, {mz}): observed_hz={:.17e}, continuum_hz={:.17e}, discrete_relative={discrete_relative:.17e}, continuum_relative={continuum_relative:.17e}, dispersion_bound={dispersion_bound:.17e}",
            observed / (2. * PI),
            continuum / (2. * PI)
        );
        assert!(discrete_relative <= 1e-12);
        assert!(continuum_relative <= dispersion_bound);
        // The full field must be this single eigenmode, not only its projection.
        let residual = e
            .iter()
            .zip(&e0)
            .map(|(a, b)| (a - ratio * b).powi(2))
            .sum::<f64>()
            .sqrt()
            / norm.sqrt();
        assert!(residual <= 1e-12, "mode residual {residual}");
    }
}

#[test]
fn graded_dual_wall_is_the_full_grid_image_restriction() {
    let half_x: Vec<f64> = [0., 1., 2.3, 3.7, 5.5, 8.]
        .into_iter()
        .map(|v| v * 0.001)
        .collect();
    let n = half_x.len() - 1;
    let wall_twice = half_x[0] + half_x[1];
    let full_x: Vec<f64> = half_x
        .iter()
        .rev()
        .map(|v| wall_twice - v)
        .chain(half_x.iter().skip(2).copied())
        .collect();
    let yz: Vec<f64> = (0..=4).map(|j| j as f64 * 0.001).collect();
    let mut half = PhysicalMesh::compile([half_x, yz.clone(), yz.clone()], &[], &[], &[]).unwrap();
    let full = PhysicalMesh::compile([full_x, yz.clone(), yz], &[], &[], &[]).unwrap();
    BoundaryWalls {
        pmc: [true, false, false, false, false, false],
    }
    .apply(&mut half)
    .unwrap();
    let dt = half.cfl_limit().min(full.cfl_limit()) * 0.7;
    let half_ca = vec![1.; half.layout.count(true)];
    let half_cb = vec![dt; half_ca.len()];
    let full_ca = vec![1.; full.layout.count(true)];
    let full_cb = vec![dt; full_ca.len()];
    let half_profiles = identity_profiles(&half);
    let full_profiles = identity_profiles(&full);
    let hc = coefficients(&half, &half_ca, &half_cb, &half_profiles);
    let fc = coefficients(&full, &full_ca, &full_cb, &full_profiles);
    let mut he = vec![0.; half_ca.len()];
    let mut fe = vec![0.; full_ca.len()];
    for (t, value) in he.iter_mut().enumerate() {
        if half.pec[t] != 0 {
            continue;
        }
        *value = ((t * 19 + 7) as f64).sin();
        let (component, q) = half.layout.decode(t, true);
        let mut g = q.map(|v| v as i32);
        for (a, v) in g.iter_mut().enumerate() {
            if a != component {
                *v += 1;
            }
        }
        g[0] += n as i32 - 1;
        fe[full.layout.electric_index(component, g).unwrap()] = *value;
        g[0] = if component == 0 {
            2 * (n as i32 - 1) - g[0]
        } else {
            2 * n as i32 - 1 - g[0]
        };
        fe[full.layout.electric_index(component, g).unwrap()] =
            if component == 0 { -*value } else { *value };
    }
    let mut hh = vec![0.; half.layout.count(false)];
    let mut fh = vec![0.; full.layout.count(false)];
    let mut worst = 0f64;
    for _ in 0..100 {
        step(&half, dt, &hc, &mut he, &mut hh);
        step(&full, dt, &fc, &mut fe, &mut fh);
        for (t, value) in he.iter().enumerate() {
            let (component, q) = half.layout.decode(t, true);
            let mut g = q.map(|v| v as i32);
            for (a, v) in g.iter_mut().enumerate() {
                if a != component {
                    *v += 1;
                }
            }
            g[0] += n as i32 - 1;
            let expected = fe[full.layout.electric_index(component, g).unwrap()];
            worst = worst.max((value - expected).abs());
        }
        for (t, value) in hh.iter().enumerate() {
            let (component, q) = half.layout.decode(t, false);
            if component == 0 && q[0] == 0 {
                continue;
            } // discarded guard sample
            let mut g = q.map(|v| v as i32);
            g[0] += n as i32 - 1;
            let expected = fh[full.layout.magnetic_index(component, g).unwrap()];
            worst = worst.max((value - expected).abs());
        }
    }
    eprintln!("BND graded image restriction: maximum field error = {worst:.17e}");
    assert!(worst <= 1e-12, "graded image error {worst}");
}
