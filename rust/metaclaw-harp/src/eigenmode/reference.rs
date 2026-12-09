//! Independent homogeneous PEC-cavity spectrum and nondispersive energy references.
//!
//! These are comparison arithmetic, not a field solver. The discrete spectrum
//! assumes uniform Yee cells, all six walls PEC, and the ordinary leapfrog step.
//! Phasor quadrature below is a continuum reference; the existing
//! `filter_observers::modal_energy` owns the exact staggered-time energy ledger.

use crate::observe::Complex64;
use crate::physical::{EPS0, MU0, Material};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

#[derive(Clone, Copy, Debug)]
pub struct CavitySpec {
    pub lengths_m: [f64; 3],
    pub cells: [usize; 3],
    pub dt_s: f64,
    pub epsilon_r: f64,
    pub mu_r: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavityMode {
    pub indices: [usize; 3],
    /// Two transverse polarisations exist only when all indices are nonzero.
    pub polarization: usize,
    pub frequency_hz: f64,
    pub continuum_frequency_hz: f64,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    indices: [usize; 3],
    discrete: f64,
    continuum: f64,
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.indices == other.indices && self.discrete == other.discrete
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .discrete
            .total_cmp(&self.discrete)
            .then_with(|| other.indices.cmp(&self.indices))
    }
}

/// First `minimum_modes` vector modes, retaining the complete final frequency
/// degeneracy. The result may therefore contain more than `minimum_modes` rows.
/// There is no zero-frequency or one-nonzero-index electromagnetic cavity mode.
pub fn rectangular_cavity_modes(
    spec: &CavitySpec,
    minimum_modes: usize,
) -> Result<Vec<CavityMode>, String> {
    if spec.lengths_m.iter().any(|x| !x.is_finite() || *x <= 0.0)
        || spec.cells.iter().any(|n| *n < 2)
        || !spec.dt_s.is_finite()
        || spec.dt_s <= 0.0
        || !spec.epsilon_r.is_finite()
        || spec.epsilon_r <= 0.0
        || !spec.mu_r.is_finite()
        || spec.mu_r <= 0.0
        || !(1..=256).contains(&minimum_modes)
    {
        return Err(
            "The cavity reference requires positive uniform-grid data and 1 to 256 modes.".into(),
        );
    }
    let speed = 1.0 / (EPS0 * MU0 * spec.epsilon_r * spec.mu_r).sqrt();
    let widths: [f64; 3] = std::array::from_fn(|a| spec.lengths_m[a] / spec.cells[a] as f64);
    let cfl = 1.0 / (speed * widths.iter().map(|d| 1.0 / (d * d)).sum::<f64>().sqrt());
    if !speed.is_finite() || !cfl.is_finite() || spec.dt_s > cfl * (1.0 + 4.0 * f64::EPSILON) {
        return Err(
            "The cavity reference requires a time step at or below the Yee CFL limit.".into(),
        );
    }
    let candidate = |indices: [usize; 3]| -> Result<Candidate, String> {
        let mut spatial = 0.0;
        let mut continuum = 0.0;
        for a in 0..3 {
            let k = std::f64::consts::PI * indices[a] as f64 / spec.lengths_m[a];
            let discrete_k = (0.5 * k * widths[a]).sin() / widths[a];
            spatial += discrete_k * discrete_k;
            continuum += k * k;
        }
        let argument = speed * spec.dt_s * spatial.sqrt();
        if !argument.is_finite() || argument > 1.0 + 4.0 * f64::EPSILON {
            return Err(
                "The requested cavity mode lies outside the stable discrete dispersion branch."
                    .into(),
            );
        }
        Ok(Candidate {
            indices,
            discrete: argument.min(1.0).asin() / (std::f64::consts::PI * spec.dt_s),
            continuum: speed * continuum.sqrt() / std::f64::consts::TAU,
        })
    };
    // Best-first enumeration is bounded by the requested low spectrum, even
    // for a highly elongated cavity. Enumerating the full grid is unnecessary.
    let mut pending = BinaryHeap::new();
    let mut visited = HashSet::new();
    for indices in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
        visited.insert(indices);
        pending.push(candidate(indices)?);
    }
    let mut modes = Vec::new();
    let mut cutoff = None::<f64>;
    while let Some(next) = pending.pop() {
        if let Some(last) = cutoff
            && (next.discrete - last).abs() > 1e-12 * last
        {
            break;
        }
        let multiplicity = if next.indices.contains(&0) { 1 } else { 2 };
        for polarization in 0..multiplicity {
            modes.push(CavityMode {
                indices: next.indices,
                polarization,
                frequency_hz: next.discrete,
                continuum_frequency_hz: next.continuum,
            });
        }
        if modes.len() >= minimum_modes && cutoff.is_none() {
            cutoff = Some(next.discrete);
        }
        for a in 0..3 {
            let mut indices = next.indices;
            indices[a] += 1;
            if indices[a] < spec.cells[a] && visited.insert(indices) {
                pending.push(candidate(indices)?);
            }
        }
    }
    if modes.len() < minimum_modes {
        return Err("The cavity grid contains fewer electromagnetic modes than requested.".into());
    }
    Ok(modes)
}

/// One component at its native quadrature position. Electric and magnetic
/// samples may have different positions and volumes; no collocation is implied.
#[derive(Clone, Copy, Debug)]
pub struct PhasorSample {
    pub material: usize,
    pub component: usize,
    pub field: Complex64,
    pub volume_m3: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaterialEnergy {
    pub material_id: String,
    pub electric_j: f64,
    pub magnetic_j: f64,
    pub dissipated_w: f64,
    pub fraction_total: f64,
    pub fraction_electric: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhasorEnergy {
    pub materials: Vec<MaterialEnergy>,
    pub stored_j: f64,
    pub dissipated_w: f64,
    /// None denotes lossless data, not a failed or infinite JSON number.
    pub q_absorption: Option<f64>,
}

/// Nondispersive cycle-average reference: U = (eps |E|² + mu |H|²)/4,
/// P_abs = sigma |E|²/2, Q_abs = omega U/P_abs. The complex fields use peak
/// amplitudes. Do not use this as a CPML or dispersive stored-energy model.
pub fn nondispersive_phasor_energy(
    frequency_hz: f64,
    materials: &[Material],
    electric: &[PhasorSample],
    magnetic: &[PhasorSample],
) -> Result<PhasorEnergy, String> {
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 || materials.is_empty() {
        return Err(
            "The energy reference requires a positive frequency and explicit materials.".into(),
        );
    }
    let mut names = HashSet::new();
    if materials.iter().any(|m| {
        m.id.is_empty()
            || !names.insert(&m.id)
            || m.epsilon_r
                .iter()
                .chain(&m.mu_r)
                .any(|x| !x.is_finite() || *x <= 0.0)
            || !m.sigma_s_m.is_finite()
            || m.sigma_s_m < 0.0
    }) {
        return Err("The energy reference requires unique nondispersive passive materials.".into());
    }
    let mut values: Vec<MaterialEnergy> = materials
        .iter()
        .map(|m| MaterialEnergy {
            material_id: m.id.clone(),
            electric_j: 0.0,
            magnetic_j: 0.0,
            dissipated_w: 0.0,
            fraction_total: 0.0,
            fraction_electric: 0.0,
        })
        .collect();
    for (samples, is_electric) in [(electric, true), (magnetic, false)] {
        for s in samples {
            if s.material >= materials.len()
                || s.component > 2
                || !s.field.re.is_finite()
                || !s.field.im.is_finite()
                || !s.volume_m3.is_finite()
                || s.volume_m3 <= 0.0
            {
                return Err("The energy reference requires finite fields and valid positive-volume sample assignments.".into());
            }
            let field2_volume = (s.field.re * s.field.re + s.field.im * s.field.im) * s.volume_m3;
            let m = &materials[s.material];
            let out = &mut values[s.material];
            if is_electric {
                out.electric_j += 0.25 * EPS0 * m.epsilon_r[s.component] * field2_volume;
                out.dissipated_w += 0.5 * m.sigma_s_m * field2_volume;
            } else {
                out.magnetic_j += 0.25 * MU0 * m.mu_r[s.component] * field2_volume;
            }
        }
    }
    let electric_j = values.iter().map(|m| m.electric_j).sum::<f64>();
    let stored_j = values
        .iter()
        .map(|m| m.electric_j + m.magnetic_j)
        .sum::<f64>();
    let dissipated_w = values.iter().map(|m| m.dissipated_w).sum::<f64>();
    if !stored_j.is_finite() || stored_j <= 0.0 || !dissipated_w.is_finite() {
        return Err("The energy reference requires finite nonzero stored energy.".into());
    }
    for m in &mut values {
        m.fraction_total = (m.electric_j + m.magnetic_j) / stored_j;
        m.fraction_electric = if electric_j > 0.0 {
            m.electric_j / electric_j
        } else {
            0.0
        };
    }
    let q_absorption = if dissipated_w > 0.0 {
        let q = std::f64::consts::TAU * frequency_hz * stored_j / dissipated_w;
        if !q.is_finite() {
            return Err("The absorption Q exceeds the finite reference range.".into());
        }
        Some(q)
    } else {
        None
    };
    Ok(PhasorEnergy {
        materials: values,
        stored_j,
        dissipated_w,
        q_absorption,
    })
}

/// First-order weak-loss dielectric perturbation, 1/Q = p_e tan(delta),
/// where p_e is the lossy material's fraction of total electric energy.
/// This assumes a nearly lossless resonant mode with equipartition; it does
/// not assume that a geometrical volume fraction is an electric filling factor.
pub fn perturbative_dielectric_q(
    electric_energy_fraction: f64,
    loss_tangent: f64,
) -> Result<Option<f64>, String> {
    if !electric_energy_fraction.is_finite()
        || !(0.0..=1.0).contains(&electric_energy_fraction)
        || !loss_tangent.is_finite()
        || loss_tangent < 0.0
    {
        return Err("The perturbation reference requires an electric-energy fraction in [0,1] and nonnegative loss tangent.".into());
    }
    let inverse_q = electric_energy_fraction * loss_tangent;
    if inverse_q == 0.0 {
        Ok(None)
    } else if (1.0 / inverse_q).is_finite() {
        Ok(Some(1.0 / inverse_q))
    } else {
        Err("The perturbative Q exceeds the finite reference range.".into())
    }
}

/// First-order conductive loss of an energy-normalized electric mode.
pub fn weak_loss_q(loss_rate: &[f64], e: &[crate::filter_observers::C64], omega: f64) -> f64 {
    if loss_rate.len() != e.len()
        || !omega.is_finite()
        || omega <= 0.
        || loss_rate.iter().any(|x| !x.is_finite() || *x < 0.)
    {
        return f64::NAN;
    }
    let (energy, power) = e
        .iter()
        .zip(loss_rate)
        .fold((0., 0.), |(energy, power), (v, rate)| {
            let amp = v.norm_sqr();
            (energy + amp, power + rate * amp)
        });
    omega * energy / power
}

pub(crate) fn rayleigh_frequency(
    curl: &crate::filter_observers::numeric::Csr,
    e: &[crate::filter_observers::C64],
    dt: f64,
) -> Result<f64, String> {
    let norm =
        |x: &[crate::filter_observers::C64]| x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let argument = 0.5 * dt * norm(&curl.matvec_complex(e)) / norm(e);
    if !(0. ..=1.).contains(&argument) {
        return Err("Eigenmode Rayleigh quotient lies outside the Yee dispersion branch.".into());
    }
    Ok(argument.asin() / (std::f64::consts::PI * dt))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tm110() -> (
        crate::physical::PhysicalMesh,
        Vec<crate::filter_observers::C64>,
    ) {
        let axes = [20, 20, 14].map(|n| (0..=n).map(|i| i as f64 * 0.001).collect());
        let materials = [Material {
            id: "lossy".into(),
            epsilon_r: [1.; 3],
            mu_r: [1.; 3],
            sigma_s_m: 1.2e-3,
        }];
        let b = crate::physical::Solid {
            id: "block".into(),
            material: 0,
            bounds: [0.006, 0.014, 0.006, 0.014, 0., 0.014],
        };
        let mesh = crate::physical::PhysicalMesh::compile(axes, &materials, &[b], &[]).unwrap();
        let field = (0..mesh.layout.count(true))
            .map(|i| {
                let (c, q) = mesh.layout.decode(i, true);
                let a = |k| (std::f64::consts::PI * k as f64 / 20.).sin();
                crate::filter_observers::C64::new(
                    if c == 2 {
                        a(q[0] + 1) * a(q[1] + 1)
                    } else {
                        0.
                    },
                    0.,
                )
            })
            .collect();
        (mesh, field)
    }

    #[test]
    fn rayleigh_of_analytic_tm110() {
        let (mesh, field) = tm110();
        let curl = crate::filter_observers::modal_energy::native_curl(&mesh).unwrap();
        let f = rayleigh_frequency(&curl, &field, 0.8 * mesh.cfl_limit()).unwrap();
        assert!((f / 10.593010953e9 - 1.).abs() < 1e-10, "{f}");
    }

    #[test]
    fn weak_loss_q_reference() {
        let (mesh, field) = tm110();
        let q = weak_loss_q(&mesh.loss, &field, std::f64::consts::TAU * 10.593010953e9);
        println!("B1 perturbative Q = {q:.9}");
        assert!((950. ..=1050.).contains(&q), "{q}");
    }

    fn cube(n: usize) -> CavitySpec {
        let speed = 1.0 / (EPS0 * MU0).sqrt();
        CavitySpec {
            lengths_m: [0.1; 3],
            cells: [n; 3],
            dt_s: 0.9 * 0.1 / n as f64 / (speed * 3.0f64.sqrt()),
            epsilon_r: 1.0,
            mu_r: 1.0,
        }
    }

    #[test]
    fn complete_cube_degeneracies_and_discrete_dispersion() {
        let spec = cube(20);
        let modes = rectangular_cavity_modes(&spec, 8).unwrap();
        assert_eq!(modes.len(), 11); // 3 at (011), 2 at (111), 6 at (012).
        let groups: Vec<usize> = [0, 3, 5]
            .iter()
            .map(|&i| {
                modes
                    .iter()
                    .filter(|m| (m.frequency_hz / modes[i].frequency_hz - 1.0).abs() < 1e-12)
                    .count()
            })
            .collect();
        assert_eq!(groups, [3, 2, 6]);
        let speed = 1.0 / (EPS0 * MU0).sqrt();
        let exact = speed * 2.0f64.sqrt() / 0.2;
        assert!((modes[0].continuum_frequency_hz / exact - 1.0).abs() < 1e-15);
        let dx = spec.lengths_m[0] / spec.cells[0] as f64;
        let rhs = 2.0 * (std::f64::consts::PI / 40.0).sin().powi(2) / (dx * dx);
        let lhs = (std::f64::consts::PI * modes[0].frequency_hz * spec.dt_s)
            .sin()
            .powi(2)
            / (speed * spec.dt_s).powi(2);
        assert!((lhs / rhs - 1.0).abs() < 1e-14);
    }

    #[test]
    fn dispersion_error_is_second_order_and_unstable_steps_refused() {
        let coarse = rectangular_cavity_modes(&cube(10), 1).unwrap()[0];
        let fine = rectangular_cavity_modes(&cube(20), 1).unwrap()[0];
        let ratio = (coarse.frequency_hz / coarse.continuum_frequency_hz - 1.0).abs()
            / (fine.frequency_hz / fine.continuum_frequency_hz - 1.0).abs();
        assert!((ratio - 4.0).abs() < 0.05);
        let mut invalid = cube(10);
        invalid.dt_s *= 2.0;
        assert!(rectangular_cavity_modes(&invalid, 1).is_err());
    }

    #[test]
    fn filling_fraction_q_matches_independent_cycle_power() {
        let f = 1e9;
        let tan_delta = 0.001;
        let materials = [Material {
            id: "dielectric".into(),
            epsilon_r: [4.0; 3],
            mu_r: [1.0; 3],
            sigma_s_m: std::f64::consts::TAU * f * EPS0 * 4.0 * tan_delta,
        }];
        let e = [PhasorSample {
            material: 0,
            component: 0,
            field: Complex64 { re: 1.0, im: 0.0 },
            volume_m3: 1e-9,
        }];
        let h = [PhasorSample {
            field: Complex64 {
                re: (EPS0 * 4.0 / MU0).sqrt(),
                im: 0.0,
            },
            ..e[0]
        }];
        let result = nondispersive_phasor_energy(f, &materials, &e, &h).unwrap();
        assert!((result.materials[0].fraction_electric - 1.0).abs() < 1e-15);
        assert!(
            (result.q_absorption.unwrap()
                - perturbative_dielectric_q(1.0, tan_delta).unwrap().unwrap())
            .abs()
                < 1e-10
        );
        assert_eq!(perturbative_dielectric_q(0.0, tan_delta).unwrap(), None);
        assert!(perturbative_dielectric_q(1.1, tan_delta).is_err());
    }
}
