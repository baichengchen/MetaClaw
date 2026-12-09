//! Bind modal arithmetic to the exact native Yee locations and Hodge masses.
//!
//! The complete transverse domain is a rectangular PEC enclosure. Boundary
//! tangential E samples omitted by `Layout` are exactly zero, never invented
//! interpolation samples. Cross-section uniformity toward the absorber is a
//! separate source-admission check. All allocation here is preparation only.

use super::full_wave::{
    FullWaveMode, ModeFamily, RectangularGuide, VectorCrossSection, VectorWaveMode,
    WaveComplex as C,
};
use super::observe::{ModalDual, ModeTrace, biorthogonal_duals};
use crate::physical::{EPS0, MU0, PhysicalMesh};

type Result<T> = core::result::Result<T, String>;

/// Incident peak phasors in native energy coordinates, at their own spatial
/// Yee locations, using exp(+i omega t). No time staggering is baked into them.
#[derive(Clone, Debug)]
pub struct GlobalMode {
    pub electric: Vec<C>,
    pub magnetic: Vec<C>,
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 2e-11 * a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
}

fn volume(mesh: &PhysicalMesh, i: usize, magnetic: bool) -> f64 {
    let b = mesh.control(i, magnetic);
    (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4])
}

fn validate(mesh: &PhysicalMesh, axis: usize, plane: usize) -> Result<[usize; 3]> {
    mesh.layout
        .validate()
        .map_err(|_| "Wave-port native layout is invalid.")?;
    if axis >= 3 {
        return Err("Wave-port normal axis must be x, y or z.".into());
    }
    let count = mesh.axes.each_ref().map(|a| a.len().saturating_sub(1));
    if count.iter().enumerate().any(|(a, &n)| {
        n != mesh.layout.v[a] as usize
            || mesh.axes[a].iter().any(|x| !x.is_finite())
            || mesh.axes[a].windows(2).any(|w| w[1] <= w[0])
    }) || plane == 0
        || plane >= count[axis]
        || mesh.mass.len() != mesh.layout.count(true)
        || mesh.loss.len() != mesh.mass.len()
        || mesh.pec.len() != mesh.mass.len()
        || mesh.sh.len() != mesh.layout.count(false)
        || mesh.mass.iter().any(|&x| !x.is_finite() || x <= 0.)
        || mesh.sh.iter().any(|&x| !x.is_finite() || x <= 0.)
        || mesh.loss.iter().any(|&x| !x.is_finite() || x < 0.)
    {
        return Err("Wave-port plane or native material arrays are invalid.".into());
    }
    let dz = mesh.axes[axis][plane] - mesh.axes[axis][plane - 1];
    if !close(mesh.axes[axis][plane + 1] - mesh.axes[axis][plane], dz) {
        return Err("Wave-port native mapping requires a uniform longitudinal grid.".into());
    }
    Ok(count)
}

fn electric_id(
    mesh: &PhysicalMesh,
    axis: usize,
    component: usize,
    plane: usize,
    i: usize,
    j: usize,
) -> Result<usize> {
    let mut g = [0; 3];
    g[axis] = plane as i32;
    g[(axis + 1) % 3] = i as i32;
    g[(axis + 2) % 3] = j as i32;
    mesh.layout
        .electric_index(component, g)
        .ok_or_else(|| "Wave-port electric sample is outside the native lattice.".into())
}

fn magnetic_id(
    mesh: &PhysicalMesh,
    axis: usize,
    component: usize,
    plane: usize,
    i: usize,
    j: usize,
) -> Result<usize> {
    let mut g = [0; 3];
    g[axis] = plane as i32;
    g[(axis + 1) % 3] = i as i32;
    g[(axis + 2) % 3] = j as i32;
    mesh.layout
        .magnetic_index(component, g)
        .ok_or_else(|| "Wave-port magnetic sample is outside the native lattice.".into())
}

struct Samples {
    eu: Vec<f64>,
    ev: Vec<f64>,
    ew: Vec<f64>,
    conductivity: Vec<f64>,
    mu_r: f64,
    dz: f64,
}

fn samples(mesh: &PhysicalMesh, axis: usize, plane: usize) -> Result<Samples> {
    let n = validate(mesh, axis, plane)?;
    let u = (axis + 1) % 3;
    let v = (axis + 2) % 3;
    let (nu, nv) = (n[u], n[v]);
    let mut conductivity = Vec::new();
    let mut value = |component: usize, i: usize, j: usize| -> Result<f64> {
        let id = electric_id(mesh, axis, component, plane, i, j)?;
        if mesh.pec[id] != 0 {
            return Err(
                "A rectangular full-wave port cannot cross an interior PEC conductor.".into(),
            );
        }
        let epsilon = mesh.mass[id] / volume(mesh, id, false);
        conductivity.push(mesh.loss[id] * epsilon);
        Ok(epsilon / EPS0)
    };
    let mut eu = Vec::with_capacity(nu * (nv + 1));
    for j in 0..=nv {
        for i in 0..nu {
            // At a PEC wall this boundary E is prescribed zero and omitted
            // from the native layout; its coefficient is never used.
            eu.push(value(u, i, j.clamp(1, nv - 1))?);
        }
    }
    let mut ev = Vec::with_capacity((nu + 1) * nv);
    for j in 0..nv {
        for i in 0..=nu {
            ev.push(value(v, i.clamp(1, nu - 1), j)?);
        }
    }
    let mut ew = Vec::with_capacity((nu + 1) * (nv + 1));
    for j in 0..=nv {
        for i in 0..=nu {
            ew.push(value(axis, i.clamp(1, nu - 1), j.clamp(1, nv - 1))?);
        }
    }
    let mut mu_r = None;
    for id in 0..mesh.layout.count(false) {
        let (c, q) = mesh.layout.decode(id, false);
        if (c == axis && q[axis] != plane)
            || (c != axis && q[axis] != plane && q[axis] + 1 != plane)
        {
            continue;
        }
        let mu = volume(mesh, id, true) / (mesh.sh[id] * mesh.sh[id] * MU0);
        if let Some(reference) = mu_r {
            if !close(mu, reference) {
                return Err(
                    "Wave-port full-wave sampling requires uniform scalar permeability.".into(),
                );
            }
        } else {
            mu_r = Some(mu);
        }
    }
    Ok(Samples {
        eu,
        ev,
        ew,
        conductivity,
        mu_r: mu_r.ok_or("Wave-port magnetic cross-section is empty.")?,
        dz: mesh.axes[axis][plane] - mesh.axes[axis][plane - 1],
    })
}

/// Sample homogeneous scalar material coefficients from native energy masses.
/// Transverse grids may be graded. Anisotropic/heterogeneous sections use the
/// separate full-vector sampler, not an averaged effective epsilon.
pub fn sample_rectangular(
    mesh: &PhysicalMesh,
    normal_axis: usize,
    plane_node: usize,
    dt_s: f64,
) -> Result<RectangularGuide> {
    let s = samples(mesh, normal_axis, plane_node)?;
    let epsilon = s.eu[0];
    let sigma = s.conductivity[0];
    if s.eu
        .iter()
        .chain(&s.ev)
        .chain(&s.ew)
        .any(|&e| !close(e, epsilon))
        || s.conductivity.iter().any(|&x| !close(x, sigma))
    {
        return Err("Homogeneous TE/TM modes require uniform isotropic native permittivity and conductivity.".into());
    }
    Ok(RectangularGuide {
        u_nodes_m: mesh.axes[(normal_axis + 1) % 3].clone(),
        v_nodes_m: mesh.axes[(normal_axis + 2) % 3].clone(),
        longitudinal_step_m: s.dz,
        dt_s,
        epsilon_r: epsilon,
        mu_r: s.mu_r,
        conductivity_s_m: sigma,
    })
}

/// Sample lossless heterogeneous native edge coefficients without averaging
/// across different Yee edges. Only coefficient entries on prescribed-zero
/// enclosure walls are copied from the closest interior edge; they are unused
/// by the full-vector operator.
pub fn sample_vector(
    mesh: &PhysicalMesh,
    normal_axis: usize,
    plane_node: usize,
    dt_s: f64,
) -> Result<VectorCrossSection> {
    let s = samples(mesh, normal_axis, plane_node)?;
    if s.conductivity.iter().any(|&x| x != 0.) {
        return Err(
            "The heterogeneous full-vector wave port currently requires lossless material.".into(),
        );
    }
    Ok(VectorCrossSection {
        u_nodes_m: mesh.axes[(normal_axis + 1) % 3].clone(),
        v_nodes_m: mesh.axes[(normal_axis + 2) % 3].clone(),
        longitudinal_step_m: s.dz,
        dt_s,
        epsilon_u_r: s.eu,
        epsilon_v_r: s.ev,
        epsilon_w_r: s.ew,
        mu_r: s.mu_r,
    })
}

/// Admit an inward reference-plane translation only through the same uniform
/// native guide. The endpoint's enclosing grid plane is also checked, because
/// a fractional-cell shift still traverses that cell's constitutive volume.
/// This does not make an absorber boundary a valid deembedding reference.
pub fn validate_uniform_shift(
    mesh: &PhysicalMesh,
    axis: usize,
    plane: usize,
    direction: i8,
    distance_m: f64,
) -> Result<()> {
    let n = validate(mesh, axis, plane)?;
    if !matches!(direction, -1 | 1) || !distance_m.is_finite() || distance_m < 0. {
        return Err("Wave reference shift requires a finite nonnegative inward distance.".into());
    }
    let initial = sample_rectangular(mesh, axis, plane, 1.)?;
    if distance_m == 0. {
        return Ok(());
    }
    let target = mesh.axes[axis][plane] + direction as f64 * distance_m;
    if target < mesh.axes[axis][1] || target > mesh.axes[axis][n[axis] - 1] {
        return Err("Wave reference shift must remain inside the native guide.".into());
    }
    let target_node = if direction > 0 {
        mesh.axes[axis].partition_point(|&x| x < target)
    } else {
        mesh.axes[axis].partition_point(|&x| x <= target) - 1
    };
    for node in plane.min(target_node)..=plane.max(target_node) {
        let section = sample_rectangular(mesh, axis, node, 1.)?;
        if !close(section.epsilon_r, initial.epsilon_r)
            || !close(section.mu_r, initial.mu_r)
            || !close(section.conductivity_s_m, initial.conductivity_s_m)
        {
            return Err("Wave reference shift crosses a nonuniform native guide section.".into());
        }
    }
    Ok(())
}

struct Fields<'a> {
    shape: [usize; 2],
    beta: C,
    eu: &'a [C],
    ev: &'a [C],
    hu: &'a [C],
    hv: &'a [C],
    ew: Option<&'a [C]>,
    hw: Option<&'a [C]>,
}

fn map(
    mesh: &PhysicalMesh,
    axis: usize,
    plane: usize,
    direction: i8,
    field: Fields<'_>,
) -> Result<GlobalMode> {
    let n = validate(mesh, axis, plane)?;
    let dz = mesh.axes[axis][plane + 1] - mesh.axes[axis][plane];
    if mesh.axes[axis].windows(2).any(|w| !close(w[1] - w[0], dz)) {
        return Err("Full-volume modal phasors require uniform longitudinal spacing.".into());
    }
    let u = (axis + 1) % 3;
    let v = (axis + 2) % 3;
    let (nu, nv) = (n[u], n[v]);
    if !matches!(direction, -1 | 1)
        || field.shape != [nu, nv]
        || field.eu.len() != nu * (nv + 1)
        || field.hv.len() != field.eu.len()
        || field.ev.len() != (nu + 1) * nv
        || field.hu.len() != field.ev.len()
        || field.ew.is_some_and(|x| x.len() != (nu + 1) * (nv + 1))
        || field.hw.is_some_and(|x| x.len() != nu * nv)
        || !field.beta.re.is_finite()
        || !field.beta.im.is_finite()
        || field.beta.re <= 0.
    {
        return Err("Native wave-mode shape, direction or propagation constant is invalid.".into());
    }
    let mut result = GlobalMode {
        electric: vec![C::new(0., 0.); mesh.layout.count(true)],
        magnetic: vec![C::new(0., 0.); mesh.layout.count(false)],
    };
    for electric in [true, false] {
        let count = mesh.layout.count(electric);
        for id in 0..count {
            let (c, q) = mesh.layout.decode(id, electric);
            let nodes: [usize; 3] =
                core::array::from_fn(|a| q[a] + usize::from(electric && a != c));
            let (i, j) = (nodes[u], nodes[v]);
            let amplitude = match (electric, c) {
                (true, c) if c == u => field.eu[j * nu + i],
                (true, c) if c == v => field.ev[j * (nu + 1) + i],
                (true, _) => {
                    field.ew.map_or(C::new(0., 0.), |a| a[j * (nu + 1) + i]) * direction as f64
                }
                (false, c) if c == u => field.hu[j * (nu + 1) + i] * direction as f64,
                (false, c) if c == v => field.hv[j * nu + i] * direction as f64,
                (false, _) => field.hw.map_or(C::new(0., 0.), |a| a[j * nu + i]),
            };
            let z = if (c == axis) == electric {
                0.5 * (mesh.axes[axis][nodes[axis]] + mesh.axes[axis][nodes[axis] + 1])
            } else {
                mesh.axes[axis][nodes[axis]]
            };
            let distance = direction as f64 * (z - mesh.axes[axis][plane]);
            let phasor = amplitude * (C::new(0., -1.) * field.beta * distance).exp();
            let energy = if electric {
                phasor * mesh.mass[id].sqrt()
            } else {
                phasor * (volume(mesh, id, true) / mesh.sh[id])
            };
            if !energy.re.is_finite() || !energy.im.is_finite() {
                return Err("Native modal field exceeds finite dynamic range.".into());
            }
            if electric {
                result.electric[id] = energy;
            } else {
                result.magnetic[id] = energy;
            }
        }
    }
    Ok(result)
}

/// Expand a homogeneous mode onto all native spatial locations. For a negative
/// normal, Et and Hz retain sign; Ht and Ez reverse sign. This is reversal of
/// propagation, not a reflection of the transverse mesh.
pub fn map_mode(
    mesh: &PhysicalMesh,
    normal_axis: usize,
    plane_node: usize,
    direction: i8,
    mode: &FullWaveMode,
) -> Result<GlobalMode> {
    map(
        mesh,
        normal_axis,
        plane_node,
        direction,
        Fields {
            shape: mode.shape,
            beta: mode.beta_per_m,
            eu: &mode.e_u,
            ev: &mode.e_v,
            hu: &mode.h_u,
            hv: &mode.h_v,
            ew: (mode.family == ModeFamily::Tm).then_some(&mode.scalar_longitudinal),
            hw: (mode.family == ModeFamily::Te).then_some(&mode.scalar_longitudinal),
        },
    )
}

pub fn map_vector_mode(
    mesh: &PhysicalMesh,
    normal_axis: usize,
    plane_node: usize,
    direction: i8,
    mode: &VectorWaveMode,
) -> Result<GlobalMode> {
    map(
        mesh,
        normal_axis,
        plane_node,
        direction,
        Fields {
            shape: mode.shape,
            beta: C::new(mode.beta_per_m, 0.),
            eu: &mode.e_u,
            ev: &mode.e_v,
            hu: &mode.h_u,
            hv: &mode.h_v,
            ew: Some(&mode.e_w),
            hw: Some(&mode.h_w),
        },
    )
}

/// Exact discrete same-plane extraction for homogeneous propagating modes.
/// The symmetric pair of H half-planes divided by cos(beta dz/2) reconstructs
/// both forward and backward waves at the E node. A one-sided phase rotation
/// would be correct for only one direction and would create false S11.
pub fn modal_duals(
    mesh: &PhysicalMesh,
    axis: usize,
    plane: usize,
    direction: i8,
    modes: &[FullWaveMode],
) -> Result<Vec<ModalDual>> {
    let n = validate(mesh, axis, plane)?;
    if modes.is_empty() || !matches!(direction, -1 | 1) {
        return Err("Native modal observation requires modes and an oriented normal.".into());
    }
    let u = (axis + 1) % 3;
    let v = (axis + 2) % 3;
    let (nu, nv) = (n[u], n[v]);
    let f = modes[0].frequency_hz;
    let mut e_u = Vec::new();
    let mut e_v = Vec::new();
    let mut h_u = Vec::new();
    let mut h_v = Vec::new();
    let mut hu_lower = Vec::new();
    let mut hv_lower = Vec::new();
    let mut u_at = Vec::new();
    let mut v_at = Vec::new();
    for j in 1..nv {
        for i in 0..nu {
            e_u.push(electric_id(mesh, axis, u, plane, i, j)?);
            h_v.push(magnetic_id(mesh, axis, v, plane, i, j)?);
            hv_lower.push(magnetic_id(mesh, axis, v, plane - 1, i, j)?);
            u_at.push(j * nu + i);
        }
    }
    for j in 0..nv {
        for i in 1..nu {
            e_v.push(electric_id(mesh, axis, v, plane, i, j)?);
            h_u.push(magnetic_id(mesh, axis, u, plane, i, j)?);
            hu_lower.push(magnetic_id(mesh, axis, u, plane - 1, i, j)?);
            v_at.push(j * (nu + 1) + i);
        }
    }
    let mut traces = Vec::with_capacity(modes.len());
    for mode in modes {
        if mode.shape != [nu, nv]
            || mode.frequency_hz != f
            || mode.e_u.len() != nu * (nv + 1)
            || mode.h_v.len() != nu * (nv + 1)
            || mode.e_v.len() != (nu + 1) * nv
            || mode.h_u.len() != (nu + 1) * nv
            || mode.e_u_weights_m2.len() != nu * (nv + 1)
            || mode.e_v_weights_m2.len() != (nu + 1) * nv
            || !mode.beta_per_m.re.is_finite()
            || !mode.beta_per_m.im.is_finite()
        {
            return Err("Native modal observation modes must share one grid and frequency.".into());
        }
        traces.push(ModeTrace {
            e_u: u_at.iter().map(|&i| mode.e_u[i]).collect(),
            e_v: v_at.iter().map(|&i| mode.e_v[i]).collect(),
            h_u: v_at
                .iter()
                .map(|&i| mode.h_u[i] * direction as f64)
                .collect(),
            h_v: u_at
                .iter()
                .map(|&i| mode.h_v[i] * direction as f64)
                .collect(),
        });
    }
    let u_weights: Vec<_> = u_at.iter().map(|&i| modes[0].e_u_weights_m2[i]).collect();
    let v_weights: Vec<_> = v_at.iter().map(|&i| modes[0].e_v_weights_m2[i]).collect();
    let mut duals = biorthogonal_duals(f, &traces, &e_u, &e_v, &h_u, &h_v, &u_weights, &v_weights)?;
    let lower: Vec<_> = hu_lower.into_iter().chain(hv_lower).collect();
    let dz = mesh.axes[axis][plane] - mesh.axes[axis][plane - 1];
    for (dual, mode) in duals.iter_mut().zip(modes) {
        // Lossy reciprocal counter-propagating modes are not represented by
        // the conjugated Gram dual above, so do not silently use this formula.
        if mode.beta_per_m.im != 0. {
            return Err(
                "Native bidirectional modal extraction currently requires lossless modes.".into(),
            );
        }
        let cosine = (mode.beta_per_m.re * dz * 0.5).cos();
        if cosine.abs() <= 1e-8 {
            return Err(
                "Native magnetic plane reconstruction is ill-conditioned near spatial Nyquist."
                    .into(),
            );
        }
        for (&id, weight) in dual.electric.indices.iter().zip(&mut dual.electric.weights) {
            *weight /= mesh.mass[id].sqrt();
        }
        let original = dual.magnetic.indices.len();
        for (j, &lo) in lower[..original].iter().enumerate() {
            let upper = dual.magnetic.indices[j];
            let w = dual.magnetic.weights[j] * (0.5 / cosine);
            dual.magnetic.weights[j] = w * mesh.sh[upper] / volume(mesh, upper, true);
            dual.magnetic.indices.push(lo);
            dual.magnetic
                .weights
                .push(w * mesh.sh[lo] / volume(mesh, lo, true));
        }
    }
    Ok(duals)
}

#[cfg(test)]
mod tests {
    use super::super::full_wave::solve_rectangular;
    use super::*;
    use crate::physical::{Material, Solid};

    fn mesh(axis: usize, er: f64) -> PhysicalMesh {
        let mut axes = [vec![], vec![], vec![]];
        axes[axis] = (0..=12).map(|i| i as f64 * 0.001).collect();
        axes[(axis + 1) % 3] = (0..=12).map(|i| i as f64 * 0.002).collect();
        axes[(axis + 2) % 3] = (0..=7).map(|i| i as f64 * 0.0015).collect();
        let material = Material {
            id: "medium".into(),
            epsilon_r: [er; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.,
        };
        let bounds = core::array::from_fn(|i| {
            if i % 2 == 0 {
                axes[i / 2][0]
            } else {
                *axes[i / 2].last().unwrap()
            }
        });
        PhysicalMesh::compile(
            axes,
            &[material],
            &[Solid {
                id: "all".into(),
                material: 0,
                bounds,
            }],
            &[],
        )
        .unwrap()
    }

    #[test]
    fn native_sampling_and_exact_bidirectional_plane_for_every_axis() {
        for axis in 0..3 {
            let mesh = mesh(axis, 2.2);
            let dt = mesh.cfl_limit() * 0.7;
            let guide = sample_rectangular(&mesh, axis, 5, dt).unwrap();
            assert!((guide.epsilon_r - 2.2).abs() < 1e-13);
            let mode = solve_rectangular(&guide, ModeFamily::Te, 1, 0, 10e9).unwrap();
            for direction in [-1, 1] {
                let d = modal_duals(&mesh, axis, 5, direction, std::slice::from_ref(&mode)).unwrap();
                let forward = map_mode(&mesh, axis, 5, direction, &mode).unwrap();
                let reverse = map_mode(&mesh, axis, 5, -direction, &mode).unwrap();
                let project = |field: &GlobalMode| {
                    let ep: C = d[0]
                        .electric
                        .indices
                        .iter()
                        .zip(&d[0].electric.weights)
                        .map(|(&i, &w)| w * field.electric[i])
                        .sum();
                    let hp: C = d[0]
                        .magnetic
                        .indices
                        .iter()
                        .zip(&d[0].magnetic.weights)
                        .map(|(&i, &w)| w * field.magnetic[i])
                        .sum();
                    (ep, hp)
                };
                let (e, h) = project(&forward);
                assert!(
                    (e - C::new(1., 0.)).norm() < 1e-12,
                    "axis={axis} direction={direction}: {e}"
                );
                assert!(
                    (h - C::new(1., 0.)).norm() < 1e-12,
                    "axis={axis} direction={direction}: {h}"
                );
                let (e, h) = project(&reverse);
                assert!((e - C::new(1., 0.)).norm() < 1e-12);
                assert!((h + C::new(1., 0.)).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn native_vector_samples_preserve_edge_materials_and_refuse_invalid_inputs() {
        let mesh = mesh(2, 2.2);
        let section = sample_vector(&mesh, 2, 5, mesh.cfl_limit() * 0.7).unwrap();
        assert!(
            section
                .epsilon_u_r
                .iter()
                .chain(&section.epsilon_v_r)
                .chain(&section.epsilon_w_r)
                .all(|&x| (x - 2.2).abs() < 1e-13)
        );
        assert!(sample_rectangular(&mesh, 3, 5, 1e-12).is_err());
        assert!(sample_rectangular(&mesh, 2, 0, 1e-12).is_err());
        let mut blocked = mesh.clone();
        let id = electric_id(&blocked, 2, 0, 5, 3, 3).unwrap();
        blocked.pec[id] = 1;
        assert!(sample_rectangular(&blocked, 2, 5, 1e-12).is_err());
        assert!(validate_uniform_shift(&mesh, 2, 5, 1, 0.).is_ok());
        assert!(validate_uniform_shift(&mesh, 2, 5, 1, 0.0025).is_ok());
        assert!(validate_uniform_shift(&mesh, 2, 5, -1, 0.0025).is_ok());
        assert!(validate_uniform_shift(&mesh, 2, 5, 1, 1.).is_err());
        let mut ended = mesh.clone();
        for id in 0..ended.layout.count(true) {
            let (c, q) = ended.layout.decode(id, true);
            let z = q[2] + usize::from(c != 2);
            if z >= 7 {
                ended.mass[id] *= 1.5;
            }
        }
        assert!(validate_uniform_shift(&ended, 2, 5, 1, 0.0025).is_err());
    }

    #[test]
    fn mapped_mode_satisfies_the_native_yee_half_steps() {
        use crate::float64::{Coefficients, update_e_cell, update_h_cell};
        for axis in 0..3 {
            let mesh = mesh(axis, 2.2);
            let dt = mesh.cfl_limit() * 0.7;
            let guide = sample_rectangular(&mesh, axis, 5, dt).unwrap();
            for (family, m, n) in [(ModeFamily::Te, 1, 0), (ModeFamily::Tm, 1, 1)] {
                let mode = solve_rectangular(&guide, family, m, n, 16e9).unwrap();
                let profiles: Vec<f64> = (0..mesh.layout.profile_rows())
                    .flat_map(|_| [1., 0., 0.])
                    .collect();
                let ca = vec![1.; mesh.mass.len()];
                let cb = vec![dt; mesh.mass.len()];
                let c = Coefficients {
                    widths: &mesh.widths,
                    sh: &mesh.sh,
                    ie: &mesh.ie,
                    ca: &ca,
                    cb: &cb,
                    profiles: &profiles,
                    pec: &mesh.pec,
                };
                for direction in [-1, 1] {
                    let wave = map_mode(&mesh, axis, 5, direction, &mode).unwrap();
                    let omega_dt = std::f64::consts::TAU * mode.frequency_hz * dt;
                    let e: Vec<f64> = wave.electric.iter().map(|v| v.re).collect();
                    let h: Vec<f64> = wave
                        .magnetic
                        .iter()
                        .map(|v| (*v * C::from_polar(1., -omega_dt / 2.)).re)
                        .collect();
                    let next_h: Vec<f64> = (0..h.len())
                        .map(|i| update_h_cell(i, &mesh.layout, dt, &c, &e, h[i], [0.; 2]).value)
                        .collect();
                    let h_scale = wave.magnetic.iter().map(|v| v.norm()).fold(0f64, f64::max);
                    for (i, &value) in next_h.iter().enumerate() {
                        let (_, q) = mesh.layout.decode(i, false);
                        if q[axis] >= 2 && q[axis] + 2 < mesh.layout.v[axis] as usize {
                            let expected = (wave.magnetic[i] * C::from_polar(1., omega_dt / 2.)).re;
                            assert!(
                                (value - expected).abs() / h_scale < 2e-11,
                                "H axis={axis} family={family:?} direction={direction} index={i} relative={}",
                                (value - expected).abs() / h_scale
                            );
                        }
                    }
                    let e_scale = wave.electric.iter().map(|v| v.norm()).fold(0f64, f64::max);
                    for (i, &old) in e.iter().enumerate() {
                        let (_, q) = mesh.layout.decode(i, true);
                        if q[axis] >= 2 && q[axis] + 2 < mesh.layout.v[axis] as usize {
                            let next =
                                update_e_cell(i, &mesh.layout, &c, &next_h, old, [0.; 2]).value;
                            let expected = (wave.electric[i] * C::from_polar(1., omega_dt)).re;
                            assert!(
                                (next - expected).abs() / e_scale < 2e-11,
                                "E axis={axis} family={family:?} direction={direction} index={i} relative={}",
                                (next - expected).abs() / e_scale
                            );
                        }
                    }
                }
            }
        }
    }
}
