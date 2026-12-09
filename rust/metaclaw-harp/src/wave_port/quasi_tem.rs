//! Multiconductor quasi-TEM modes on the native electric-edge graph.
//!
//! The electrostatic solve reuses the line observer's Dirichlet Laplacian.
//! `kappa` must come from the installed electric mass, not a separately sampled
//! dielectric. The vacuum graph has exactly the same geometric edge weights.
//! The inhomogeneous result is a quasi-TEM approximation, not a full-wave mode.

use crate::filter_observers::line_reference::{Boundary, cross_section_capacitance};
use crate::physical::{EPS0, MU0, PhysicalMesh};
use nalgebra::{DMatrix, SymmetricEigen};

type Result<T> = core::result::Result<T, String>;

/// One transverse primal edge, oriented from `nodes[0]` to `nodes[1]`.
#[derive(Clone, Debug)]
pub struct StaticEdge {
    pub nodes: [usize; 2],
    pub component: usize,
    pub length_m: f64,
    pub kappa_f_per_m: f64,
    pub vacuum_kappa_f_per_m: f64,
    /// The original electric-state index when extracted from a 3-D mesh.
    pub electric_index: Option<usize>,
}

/// Conductors include every fixed PEC node; the first is the voltage reference.
/// Free exterior nodes use the natural zero-normal-flux (Neumann) boundary.
#[derive(Clone, Debug)]
pub struct StaticCrossSection {
    pub node_count: usize,
    pub propagation_axis: usize,
    pub edges: Vec<StaticEdge>,
    pub conductors: Vec<Vec<usize>>,
}

#[derive(Clone, Debug)]
pub struct QuasiTemMode {
    /// Signal-conductor voltages and currents, with positive 1 W forward power.
    pub voltage_v: Vec<f64>,
    pub current_a: Vec<f64>,
    pub potential_v: Vec<f64>,
    pub electric_v_per_m: Vec<f64>,
    /// H components are the right-hand rotation of the corresponding E edge.
    pub magnetic_a_per_m: Vec<f64>,
    pub magnetic_components: Vec<usize>,
    pub effective_epsilon_r: f64,
    pub velocity_m_per_s: f64,
    /// Euclidean voltage/current modal convention; ordinary Zc for one signal.
    pub impedance_ohm: f64,
    pub power_w: f64,
    pub generalized_residual_relative: f64,
}

#[derive(Clone, Debug)]
pub struct QuasiTemModes {
    /// Row-major signal-conductor Maxwell capacitance matrix.
    pub capacitance_f_per_m: Vec<f64>,
    pub vacuum_capacitance_f_per_m: Vec<f64>,
    pub conductor_count: usize,
    pub maximum_static_residual_relative: f64,
    pub homogeneous: bool,
    pub modes: Vec<QuasiTemMode>,
}

impl StaticCrossSection {
    fn validate(&self) -> Result<()> {
        if self.propagation_axis >= 3
            || self.node_count < 2
            || self.node_count > 1_000_000
            || self.conductors.len() < 2
            || self.conductors.len() > 33
            || self.edges.is_empty()
        {
            return Err(
                "Quasi-TEM modes require a bounded transverse graph and 2 to 33 conductors.".into(),
            );
        }
        let mut used = vec![false; self.node_count];
        for conductor in &self.conductors {
            if conductor.is_empty() {
                return Err("Every quasi-TEM conductor must contain at least one node.".into());
            }
            for &node in conductor {
                if node >= self.node_count || used[node] {
                    return Err("Quasi-TEM conductor node sets must be valid and disjoint.".into());
                }
                used[node] = true;
            }
        }
        for edge in &self.edges {
            if edge.nodes.iter().any(|&n| n >= self.node_count)
                || edge.nodes[0] == edge.nodes[1]
                || edge.component >= 3
                || edge.component == self.propagation_axis
                || [edge.length_m, edge.kappa_f_per_m, edge.vacuum_kappa_f_per_m]
                    .iter()
                    .any(|x| !x.is_finite() || *x <= 0.)
            {
                return Err("Quasi-TEM graph edges require valid transverse nodes and positive finite native weights.".into());
            }
        }
        Ok(())
    }
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn join(parent: &mut [usize], a: usize, b: usize) {
    let a = root(parent, a);
    let b = root(parent, b);
    if a != b {
        parent[a.max(b)] = a.min(b);
    }
}

/// Extract a cropped native node-plane without resampling dielectric data.
/// `bounds` and conductor seeds use node indices on the cyclic transverse axes
/// `(axis+1)%3, (axis+2)%3`; the first seed names the reference conductor.
/// Every PEC component must be named. `ground_outer` joins the crop perimeter
/// into the reference conductor, suitable only for an explicitly PEC enclosure.
/// Native loss, magnetic media and unnamed floating conductors are refused.
pub fn from_native(
    mesh: &PhysicalMesh,
    axis: usize,
    plane_node: usize,
    bounds: [[usize; 2]; 2],
    conductor_seeds: &[[usize; 2]],
    ground_outer: bool,
) -> Result<StaticCrossSection> {
    mesh.layout
        .validate()
        .map_err(|_| "Quasi-TEM extraction requires a valid native layout.")?;
    if axis >= 3
        || mesh.axes.iter().any(|a| a.len() < 3)
        || mesh.mass.len() != mesh.layout.count(true)
        || mesh.pec.len() != mesh.mass.len()
        || mesh.loss.len() != mesh.mass.len()
        || mesh.sh.len() != mesh.layout.count(false)
    {
        return Err("Quasi-TEM extraction requires matching native axes and field arrays.".into());
    }
    let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    if plane_node == 0
        || plane_node + 1 >= mesh.axes[axis].len()
        || bounds
            .iter()
            .enumerate()
            .any(|(i, b)| b[0] >= b[1] || b[1] >= mesh.axes[[u, v][i]].len())
        || conductor_seeds.len() < 2
        || conductor_seeds.len() > 33
        || mesh
            .axes
            .iter()
            .any(|a| a.iter().any(|x| !x.is_finite()) || a.windows(2).any(|w| w[0] >= w[1]))
    {
        return Err("Quasi-TEM extraction requires an interior node plane, valid crop and explicit conductor seeds.".into());
    }
    let nu = bounds[0][1] - bounds[0][0] + 1;
    let nv = bounds[1][1] - bounds[1][0] + 1;
    let node_count = nu.checked_mul(nv).ok_or("Quasi-TEM crop size overflow.")?;
    if node_count > 1_000_000 {
        return Err("Quasi-TEM crop exceeds the one-million-node preparation limit.".into());
    }
    let index = |i: usize, j: usize| (i - bounds[0][0]) * nv + j - bounds[1][0];
    let dual_normal = (mesh.axes[axis][plane_node + 1] - mesh.axes[axis][plane_node - 1]) / 2.;
    let mut parent: Vec<_> = (0..node_count).collect();
    let mut conductor_node = vec![false; node_count];
    for i in bounds[0][0]..=bounds[0][1] {
        for j in bounds[1][0]..=bounds[1][1] {
            let mut g = [0; 3];
            g[axis] = plane_node as i32;
            g[u] = i as i32;
            g[v] = j as i32;
            if mesh
                .layout
                .electric_index(axis, g)
                .is_some_and(|k| mesh.pec[k] != 0)
            {
                conductor_node[index(i, j)] = true;
            }
        }
    }
    if ground_outer {
        let anchor = index(bounds[0][0], bounds[1][0]);
        for i in bounds[0][0]..=bounds[0][1] {
            for j in bounds[1][0]..=bounds[1][1] {
                if i == bounds[0][0] || i == bounds[0][1] || j == bounds[1][0] || j == bounds[1][1]
                {
                    let n = index(i, j);
                    conductor_node[n] = true;
                    join(&mut parent, anchor, n);
                }
            }
        }
    }
    let mut edges = Vec::new();
    for i in bounds[0][0]..=bounds[0][1] {
        for j in bounds[1][0]..=bounds[1][1] {
            for c in [u, v] {
                if (c == u && i == bounds[0][1]) || (c == v && j == bounds[1][1]) {
                    continue;
                }
                let pair = [
                    index(i, j),
                    index(i + usize::from(c == u), j + usize::from(c == v)),
                ];
                let mut g = [0i32; 3];
                g[axis] = plane_node as i32;
                g[u] = i as i32;
                g[v] = j as i32;
                let Some(e) = mesh.layout.electric_index(c, g) else {
                    if ground_outer && conductor_node[pair[0]] && conductor_node[pair[1]] {
                        continue;
                    }
                    return Err("Quasi-TEM crop touches an omitted boundary edge without an explicit PEC enclosure.".into());
                };
                if mesh.pec[e] != 0 {
                    conductor_node[pair[0]] = true;
                    conductor_node[pair[1]] = true;
                    join(&mut parent, pair[0], pair[1]);
                    continue;
                }
                if mesh.loss[e] != 0. {
                    return Err("Quasi-TEM native extraction currently requires lossless dielectric and PEC conductors.".into());
                }
                let along = if c == u { i } else { j };
                let length = mesh.axes[c][along + 1] - mesh.axes[c][along];
                let control = mesh.control(e, false);
                let volume = (0..3)
                    .map(|a| control[2 * a + 1] - control[2 * a])
                    .product::<f64>();
                edges.push(StaticEdge {
                    nodes: pair,
                    component: c,
                    length_m: length,
                    kappa_f_per_m: mesh.mass[e] / (length * length * dual_normal),
                    vacuum_kappa_f_per_m: EPS0 * volume / (length * length * dual_normal),
                    electric_index: Some(e),
                });
            }
        }
    }
    // H reconstruction below assumes mu0. Check the actual magnetic material
    // weights in the crop instead of silently accepting magnetic media.
    for h in 0..mesh.sh.len() {
        let (c, g) = mesh.layout.decode(h, false);
        if c == axis || g[axis] != plane_node {
            continue;
        }
        if g[u] < bounds[0][0]
            || g[u] >= bounds[0][1]
            || g[v] < bounds[1][0]
            || g[v] >= bounds[1][1]
        {
            continue;
        }
        let control = mesh.control(h, true);
        let volume = (0..3)
            .map(|a| control[2 * a + 1] - control[2 * a])
            .product::<f64>();
        if (mesh.sh[h] * mesh.sh[h] * MU0 / volume - 1.).abs() > 1e-11 {
            return Err("Quasi-TEM native extraction currently requires nonmagnetic media.".into());
        }
    }
    let labels: Vec<_> = (0..node_count).map(|i| root(&mut parent, i)).collect();
    let mut selected_labels = Vec::new();
    let mut conductors = Vec::new();
    for seed in conductor_seeds {
        if seed[0] < bounds[0][0]
            || seed[0] > bounds[0][1]
            || seed[1] < bounds[1][0]
            || seed[1] > bounds[1][1]
        {
            return Err("Quasi-TEM conductor seed lies outside the native crop.".into());
        }
        let n = index(seed[0], seed[1]);
        if !conductor_node[n] || selected_labels.contains(&labels[n]) {
            return Err("Quasi-TEM conductor seeds must identify distinct PEC components.".into());
        }
        selected_labels.push(labels[n]);
        conductors.push(
            (0..node_count)
                .filter(|&i| conductor_node[i] && labels[i] == labels[n])
                .collect(),
        );
    }
    if conductor_node
        .iter()
        .enumerate()
        .any(|(i, &c)| c && !selected_labels.contains(&labels[i]))
    {
        return Err("Quasi-TEM crop contains an unnamed PEC conductor.".into());
    }
    if ground_outer && labels[index(bounds[0][0], bounds[1][0])] != selected_labels[0] {
        return Err("Quasi-TEM PEC enclosure must be the reference conductor.".into());
    }
    let section = StaticCrossSection {
        node_count,
        propagation_axis: axis,
        edges,
        conductors,
    };
    section.validate()?;
    Ok(section)
}

fn capacitance_basis(
    section: &StaticCrossSection,
    vacuum: bool,
) -> Result<(DMatrix<f64>, Vec<Vec<f64>>, f64)> {
    let edges: Vec<_> = section.edges.iter().map(|e| e.nodes).collect();
    let kappa: Vec<_> = section
        .edges
        .iter()
        .map(|e| {
            if vacuum {
                e.vacuum_kappa_f_per_m
            } else {
                e.kappa_f_per_m
            }
        })
        .collect();
    let count = section.conductors.len() - 1;
    let mut basis = Vec::with_capacity(count);
    let mut maximum_residual = 0f64;
    for source in 1..section.conductors.len() {
        let ground: Vec<_> = section
            .conductors
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != source)
            .flat_map(|(_, nodes)| nodes.iter().copied())
            .collect();
        let solution = cross_section_capacitance(
            &edges,
            &kappa,
            section.node_count,
            &section.conductors[source],
            &ground,
            &[],
            Boundary::Neumann,
        )
        .map_err(|e| format!("Quasi-TEM static solve refused: {e}."))?;
        if !solution.relative_residual.is_finite()
            || solution.relative_residual > 1e-9
            || !solution.energy_charge_relative_difference.is_finite()
            || solution.energy_charge_relative_difference > 1e-9
        {
            return Err(
                "Quasi-TEM static solve did not satisfy its residual and charge-energy checks."
                    .into(),
            );
        }
        maximum_residual = maximum_residual.max(solution.relative_residual);
        basis.push(solution.potential);
    }
    let matrix = DMatrix::from_fn(count, count, |i, j| {
        edges
            .iter()
            .zip(&kappa)
            .map(|(&[a, b], &k)| k * (basis[i][a] - basis[i][b]) * (basis[j][a] - basis[j][b]))
            .sum()
    });
    Ok((matrix, basis, maximum_residual))
}

/// Solve the electric and vacuum static bases once, then diagonalize the
/// multiconductor transmission-line system `L C v = v / velocity^2`, where
/// `L = mu0*eps0*C0^-1`. No per-step or per-excitation setup is needed.
pub fn solve(section: &StaticCrossSection) -> Result<QuasiTemModes> {
    section.validate()?;
    let (cap, basis, residual) = capacitance_basis(section, false)?;
    let (vacuum, vacuum_basis, vacuum_residual) = capacitance_basis(section, true)?;
    let count = cap.nrows();
    let cholesky = vacuum
        .clone()
        .cholesky()
        .ok_or("Quasi-TEM vacuum capacitance is not positive definite.")?;
    let lower_inverse = cholesky
        .l()
        .try_inverse()
        .ok_or("Quasi-TEM vacuum capacitance factor is singular.")?;
    let transformed = &lower_inverse * &cap * lower_inverse.transpose();
    let c = 1. / (MU0 * EPS0).sqrt();
    let eta = (MU0 / EPS0).sqrt();
    let ratio = section.edges[0].kappa_f_per_m / section.edges[0].vacuum_kappa_f_per_m;
    let homogeneous = section.edges.iter().all(|e| {
        (e.kappa_f_per_m / e.vacuum_kappa_f_per_m - ratio).abs() <= 1e-12 * ratio.abs().max(1.)
    });
    // Homogeneity makes the generalized eigenvalues degenerate. The
    // capacitance eigensystem selects the basis and orders its channels.
    let eigensystem = if homogeneous {
        SymmetricEigen::new(cap.clone())
    } else {
        SymmetricEigen::new((&transformed + transformed.transpose()) * 0.5)
    };
    let mut order: Vec<_> = (0..count).collect();
    order.sort_by(|&i, &j| eigensystem.eigenvalues[i].total_cmp(&eigensystem.eigenvalues[j]));
    let mut modes = Vec::with_capacity(count);
    for index in order {
        let er = if homogeneous {
            ratio
        } else {
            eigensystem.eigenvalues[index]
        };
        if !er.is_finite() || er <= 0. {
            return Err("Quasi-TEM modal permittivity is not positive finite.".into());
        }
        let velocity = c / er.sqrt();
        let mut voltage = if homogeneous {
            eigensystem.eigenvectors.column(index).into_owned()
        } else {
            lower_inverse.transpose() * eigensystem.eigenvectors.column(index)
        };
        let mut current = (&cap * &voltage) * velocity;
        let power = 0.5 * voltage.dot(&current);
        if !power.is_finite() || power <= 0. {
            return Err("Quasi-TEM mode has no positive finite forward power.".into());
        }
        let scale = 1. / power.sqrt();
        voltage *= scale;
        current *= scale;
        // Fix the eigenvector's arbitrary sign for deterministic source phases.
        if voltage
            .iter()
            .find(|v| v.abs() > 1e-15)
            .is_some_and(|v| *v < 0.)
        {
            voltage *= -1.;
            current *= -1.;
        }
        let potential: Vec<_> = (0..section.node_count)
            .map(|node| (0..count).map(|i| voltage[i] * basis[i][node]).sum())
            .collect();
        // Vacuum electrostatic field with equivalent Vh satisfying I=c*C0*Vh.
        let magnetic_voltage = cholesky.solve(&(&current / c));
        let magnetic_potential: Vec<f64> = (0..section.node_count)
            .map(|node| {
                (0..count)
                    .map(|i| magnetic_voltage[i] * vacuum_basis[i][node])
                    .sum()
            })
            .collect();
        let electric_v_per_m = section
            .edges
            .iter()
            .map(|e| (potential[e.nodes[0]] - potential[e.nodes[1]]) / e.length_m)
            .collect();
        let magnetic_a_per_m = section
            .edges
            .iter()
            .map(|e| {
                let sign = if e.component == (section.propagation_axis + 1) % 3 {
                    1.
                } else {
                    -1.
                };
                sign * (magnetic_potential[e.nodes[0]] - magnetic_potential[e.nodes[1]])
                    / (eta * e.length_m)
            })
            .collect();
        let generalized = &cap * &voltage - (&vacuum * &voltage) * er;
        let modal_residual = generalized.norm() / (&cap * &voltage).norm().max(f64::MIN_POSITIVE);
        if !modal_residual.is_finite() || modal_residual > 1e-9 {
            return Err(
                "Quasi-TEM modal decomposition did not satisfy its generalized eigen-equation."
                    .into(),
            );
        }
        modes.push(QuasiTemMode {
            impedance_ohm: voltage.norm() / current.norm(),
            power_w: 0.5 * voltage.dot(&current),
            voltage_v: voltage.iter().copied().collect(),
            current_a: current.iter().copied().collect(),
            potential_v: potential,
            electric_v_per_m,
            magnetic_a_per_m,
            magnetic_components: section
                .edges
                .iter()
                .map(|e| 3 - section.propagation_axis - e.component)
                .collect(),
            effective_epsilon_r: er,
            velocity_m_per_s: velocity,
            generalized_residual_relative: modal_residual,
        });
    }
    Ok(QuasiTemModes {
        capacitance_f_per_m: (0..count)
            .flat_map(|i| (0..count).map(move |j| (i, j)))
            .map(|(i, j)| cap[(i, j)])
            .collect(),
        vacuum_capacitance_f_per_m: (0..count)
            .flat_map(|i| (0..count).map(move |j| (i, j)))
            .map(|(i, j)| vacuum[(i, j)])
            .collect(),
        conductor_count: section.conductors.len(),
        maximum_static_residual_relative: residual.max(vacuum_residual),
        homogeneous,
        modes,
    })
}

impl QuasiTemMode {
    /// Longitudinal Yee propagation constant, including the leapfrog clock.
    /// Exact discrete separation for homogeneous TEM; quasi-TEM for mixed media.
    pub fn discrete_beta_rad_per_m(&self, frequency_hz: f64, dt_s: f64, dz_m: f64) -> Result<f64> {
        if [frequency_hz, dt_s, dz_m]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.)
            || frequency_hz * dt_s >= 0.5
        {
            return Err("Quasi-TEM propagation requires positive finite frequency, time step and axial spacing below Nyquist.".into());
        }
        let argument = dz_m * (std::f64::consts::PI * frequency_hz * dt_s).sin()
            / (self.velocity_m_per_s * dt_s);
        if argument >= 1. {
            return Err(
                "The requested quasi-TEM frequency is outside the axial Yee propagation band."
                    .into(),
            );
        }
        Ok(2. * argument.asin() / dz_m)
    }
}

/// Place a homogeneous static mode on the rectangular staggered plane.
pub fn to_wave_mode(
    mesh: &PhysicalMesh,
    section: &StaticCrossSection,
    mode: &QuasiTemMode,
    frequency_hz: f64,
    dt: f64,
    delta: f64,
) -> Result<super::full_wave::FullWaveMode> {
    use super::full_wave::{FullWaveMode, ModeFamily, WaveComplex as C};
    let axis = section.propagation_axis;
    let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    let [nu, nv] = [mesh.axes[u].len() - 1, mesh.axes[v].len() - 1];
    let width = |a: usize, i: usize| mesh.axes[a][i + 1] - mesh.axes[a][i];
    let dual = |a: usize, i: usize, n: usize| {
        (if i > 0 { width(a, i - 1) } else { 0. } + if i < n { width(a, i) } else { 0. }) * 0.5
    };
    let beta = mode.discrete_beta_rad_per_m(frequency_hz, dt, delta)?;
    let z_field = (MU0 / (EPS0 * mode.effective_epsilon_r)).sqrt();
    let mut out = FullWaveMode {
        frequency_hz,
        family: ModeFamily::Tem,
        indices: [0, 0],
        shape: [nu, nv],
        beta_per_m: C::new(beta, 0.),
        beta_hat_per_m: C::new(2. * (beta * delta / 2.).sin() / delta, 0.),
        impedance_ohm: C::new(mode.impedance_ohm, 0.),
        cutoff_eigenvalue_per_m2: 0.,
        eigen_relative_residual: mode.generalized_residual_relative,
        e_u: vec![C::default(); nu * (nv + 1)],
        e_v: vec![C::default(); (nu + 1) * nv],
        h_u: vec![C::default(); (nu + 1) * nv],
        h_v: vec![C::default(); nu * (nv + 1)],
        scalar_longitudinal: vec![],
        e_u_weights_m2: (0..=nv)
            .flat_map(|j| (0..nu).map(move |i| width(u, i) * dual(v, j, nv)))
            .collect(),
        e_v_weights_m2: (0..nv)
            .flat_map(|j| (0..=nu).map(move |i| dual(u, i, nu) * width(v, j)))
            .collect(),
    };
    for (edge, &value) in section.edges.iter().zip(&mode.electric_v_per_m) {
        let id = edge
            .electric_index
            .ok_or("TEM mapping requires native electric edge indices.")?;
        let (c, q) = mesh.layout.decode(id, true);
        let i = q[u] + usize::from(c != u);
        let j = q[v] + usize::from(c != v);
        if c == u {
            out.e_u[j * nu + i] = C::new(value, 0.);
            out.h_v[j * nu + i] = C::new(value / z_field, 0.);
        } else {
            out.e_v[j * (nu + 1) + i] = C::new(value, 0.);
            out.h_u[j * (nu + 1) + i] = C::new(-value / z_field, 0.);
        }
    }
    let power = out.power_w();
    if !power.is_finite() || power <= 0. {
        return Err("TEM wave mode has no positive finite power.".into());
    }
    for value in out
        .e_u
        .iter_mut()
        .chain(&mut out.e_v)
        .chain(&mut out.h_u)
        .chain(&mut out.h_v)
    {
        *value /= power.sqrt();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn homogeneous_wire_mode_has_zero_longitudinal_yee_curl() {
        use super::super::{full_wave::WaveComplex as C, native};
        use crate::float64::{Coefficients, update_e_cell, update_h_cell};
        let axes = [4, 4, 8].map(|n| (0..=n).map(|i| i as f64 * 0.001).collect());
        let mut mesh = PhysicalMesh::compile(axes, &[], &[], &[]).unwrap();
        for k in 0..8 {
            mesh.pec[mesh.layout.electric_index(2, [2, 2, k]).unwrap()] = 1;
        }
        let section = from_native(&mesh, 2, 4, [[0, 4], [0, 4]], &[[0, 0], [2, 2]], true).unwrap();
        let modes = solve(&section).unwrap();
        let dt = mesh.cfl_limit() * 0.95;
        let f = 60e9;
        let mode = to_wave_mode(&mesh, &section, &modes.modes[0], f, dt, 0.001).unwrap();
        let fields = native::map_mode(&mesh, 2, 4, 1, &mode).unwrap();
        let e: Vec<_> = fields.electric.iter().map(|z| z.re).collect();
        let h: Vec<_> = fields
            .magnetic
            .iter()
            .map(|z| (z * C::from_polar(1., std::f64::consts::PI * f * dt)).re)
            .collect();
        let ca = vec![1.; e.len()];
        let cb = vec![dt; e.len()];
        let identity = [1., 0., 0.].repeat(mesh.layout.profile_rows());
        let c = Coefficients {
            widths: &mesh.widths,
            sh: &mesh.sh,
            ie: &mesh.ie,
            ca: &ca,
            cb: &cb,
            profiles: &identity,
            pec: &mesh.pec,
        };
        let mut longitudinal: f64 = 0.;
        let mut transverse: f64 = 0.;
        for (k, &e_k) in e.iter().enumerate() {
            let (component, q) = mesh.layout.decode(k, true);
            if !(2..=5).contains(&q[2]) {
                continue;
            }
            let value = (update_e_cell(k, &mesh.layout, &c, &h, e_k, [0.; 2]).value - e_k).abs();
            if component == 2 {
                longitudinal = longitudinal.max(value);
            } else {
                transverse = transverse.max(value);
            }
        }
        for k in 0..h.len() {
            let (component, q) = mesh.layout.decode(k, false);
            if component == 2 && (2..=5).contains(&q[2]) {
                longitudinal = longitudinal.max(
                    update_h_cell(k, &mesh.layout, dt, &c, &e, 0., [0.; 2])
                        .value
                        .abs(),
                );
            }
        }
        let mut charge = vec![0.; section.node_count];
        for edge in &section.edges {
            let [a, b] = edge.nodes;
            let val = edge.kappa_f_per_m
                * (modes.modes[0].potential_v[a] - modes.modes[0].potential_v[b]);
            charge[a] += val;
            charge[b] -= val;
        }
        let [ground, signal]: [f64; 2] = section
            .conductors
            .iter()
            .map(|rows| rows.iter().map(|&i| charge[i]).sum())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        assert!(((ground + signal) / signal).abs() < 1e-9);
        assert!((modes.modes[0].effective_epsilon_r - 1.).abs() < 1e-9);
        assert!((mode.power_w() - 1.).abs() < 1e-10);
        assert!(
            longitudinal / transverse < 1e-14,
            "{:.17e}",
            longitudinal / transverse
        );
        println!(
            "U10 relative TEM longitudinal curl {:.17e}; charge imbalance {:.17e}",
            longitudinal / transverse,
            ((ground + signal) / signal).abs()
        );
    }

    fn plate(er: f64) -> StaticCrossSection {
        StaticCrossSection {
            node_count: 3,
            propagation_axis: 2,
            conductors: vec![vec![0], vec![2]],
            edges: (0..2)
                .map(|i| StaticEdge {
                    nodes: [i, i + 1],
                    component: 0,
                    length_m: 0.5,
                    kappa_f_per_m: 2. * EPS0 * er,
                    vacuum_kappa_f_per_m: 2. * EPS0,
                    electric_index: None,
                })
                .collect(),
        }
    }

    #[test]
    fn parallel_plate_capacitance_impedance_power_and_discrete_phase() {
        let modes = solve(&plate(4.)).unwrap();
        let mode = &modes.modes[0];
        assert!(modes.homogeneous);
        assert!((modes.capacitance_f_per_m[0] / (4. * EPS0) - 1.).abs() < 1e-14);
        assert!((mode.effective_epsilon_r - 4.).abs() < 1e-14);
        assert!((mode.impedance_ohm / ((MU0 / EPS0).sqrt() / 2.) - 1.).abs() < 1e-14);
        assert!((mode.power_w - 1.).abs() < 1e-14);
        assert!((mode.electric_v_per_m[0] - mode.electric_v_per_m[1]).abs() < 1e-12);
        assert!(mode.magnetic_a_per_m.iter().all(|v| *v < 0.));
        let f = 1e9;
        let dt = 1e-12;
        let dz = 1e-3;
        let beta = mode.discrete_beta_rad_per_m(f, dt, dz).unwrap();
        assert!(
            ((beta * dz / 2.).sin() / dz
                - (std::f64::consts::PI * f * dt).sin() / (mode.velocity_m_per_s * dt))
                .abs()
                < 1e-12
        );
    }

    #[test]
    fn inhomogeneous_series_dielectric_uses_edge_mass_and_labels_approximation() {
        let mut section = plate(2.);
        section.edges[1].kappa_f_per_m = 8. * EPS0;
        let modes = solve(&section).unwrap();
        assert!(!modes.homogeneous);
        assert!((modes.capacitance_f_per_m[0] / (8. * EPS0 / 3.) - 1.).abs() < 1e-14);
        assert!(
            (modes.modes[0].electric_v_per_m[0] / modes.modes[0].electric_v_per_m[1] - 2.).abs()
                < 1e-14
        );
        assert!(modes.maximum_static_residual_relative < 1e-14);
    }

    #[test]
    fn multiconductor_modes_are_power_orthogonal() {
        let mut section = plate(3.);
        section.node_count = 4;
        section.conductors = vec![vec![0], vec![2], vec![3]];
        section.edges.push(StaticEdge {
            nodes: [1, 3],
            component: 1,
            length_m: 0.5,
            kappa_f_per_m: 4. * EPS0,
            vacuum_kappa_f_per_m: EPS0,
            electric_index: None,
        });
        let modes = solve(&section).unwrap();
        assert_eq!(modes.modes.len(), 2);
        let a = &modes.modes[0];
        let b = &modes.modes[1];
        assert!(
            a.voltage_v
                .iter()
                .zip(&b.current_a)
                .map(|(v, i)| v * i)
                .sum::<f64>()
                .abs()
                < 1e-12
        );
        for mode in &modes.modes {
            assert!((mode.power_w - 1.).abs() < 1e-13);
            assert!(mode.generalized_residual_relative < 1e-12);
        }
    }

    #[test]
    fn invalid_weights_overlapping_conductors_and_nyquist_fail_closed() {
        let mut section = plate(1.);
        section.edges[0].kappa_f_per_m = f64::NAN;
        assert!(solve(&section).is_err());
        section = plate(1.);
        section.conductors[1].push(0);
        assert!(solve(&section).is_err());
        let mode = solve(&plate(1.)).unwrap().modes.remove(0);
        assert!(mode.discrete_beta_rad_per_m(1e9, 1e-9, 1e-3).is_err());
        assert!(mode.discrete_beta_rad_per_m(1e9, 1e-12, 1.).is_err());
    }

    #[test]
    fn native_graph_retains_installed_mass_and_explicit_pec_components() {
        let axes = core::array::from_fn(|_| vec![0., 1., 2., 3., 4.]);
        let mut mesh = PhysicalMesh::compile(axes, &[], &[], &[]).unwrap();
        // One interior horizontal strip; omitted outer tangential E is the
        // explicitly declared enclosing PEC, not an invented floating metal.
        let strip = mesh.layout.electric_index(0, [1, 2, 2]).unwrap();
        mesh.pec[strip] = 1;
        let mut section =
            from_native(&mesh, 2, 2, [[0, 4], [0, 4]], &[[0, 0], [1, 2]], true).unwrap();
        let modes = solve(&section).unwrap();
        assert!(modes.homogeneous);
        assert!(modes.maximum_static_residual_relative < 1e-12);
        for edge in &section.edges {
            let index = edge.electric_index.unwrap();
            assert_eq!(edge.kappa_f_per_m, mesh.mass[index] / edge.length_m.powi(2));
        }
        section.conductors.pop();
        assert!(solve(&section).is_err());
        assert!(from_native(&mesh, 2, 2, [[0, 4], [0, 4]], &[[0, 0], [1, 2]], false).is_err());
        mesh.loss[mesh.layout.electric_index(1, [2, 1, 2]).unwrap()] = 1.;
        assert!(from_native(&mesh, 2, 2, [[0, 4], [0, 4]], &[[0, 0], [1, 2]], true).is_err());
    }
}
