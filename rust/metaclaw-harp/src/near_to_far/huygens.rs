//! Closed rectangular Huygens-surface transform in a homogeneous lossless
//! medium (`near_to_far.py`).
//!
//! `Js = n x H`, `Ms = -n x E`; `F = lim r E exp(+jkr)` is reported in volts
//! (multiply by `exp(-jkr)/r` at distance `r`). IEEE Std 145: `U=|F|^2/(2 eta)`,
//! `Prad = int U dOmega`, `D = 4 pi U/Prad`, efficiency `Prad/Paccepted`,
//! `G = 4 pi U/Paccepted`, realized `G = 4 pi U/Pincident`. Efficiency is not
//! clipped to one. All sources must lie inside the box and the exterior must
//! be the declared homogeneous medium; no convergence is inferred.
use super::{
    Complex64 as C, Result, SurfaceError, cx, invalid,
    numeric::{isclose, leggauss, linspace, pairwise_sum},
    positive, unsupported,
};
use crate::physical::{EPS0, MU0};
use core::f64::consts::PI;
use nalgebra::{Complex, DMatrix, DVector};
use serde_json::Value;

/// Port admission floors reused from `ports.extract_scattering`.
pub const PORT_CONDITION_LIMIT: f64 = 1e10;
pub const SOURCE_ABSOLUTE_FLOOR: f64 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HomogeneousMedium {
    epsilon_r: f64,
    mu_r: f64,
}

impl Default for HomogeneousMedium {
    fn default() -> Self {
        Self {
            epsilon_r: 1.,
            mu_r: 1.,
        }
    }
}

impl HomogeneousMedium {
    pub fn new(epsilon_r: f64, mu_r: f64) -> Result<Self> {
        Ok(Self {
            epsilon_r: positive(epsilon_r, "epsilon_r")?,
            mu_r: positive(mu_r, "mu_r")?,
        })
    }

    /// Only the `"homogeneous"` exterior is admitted.
    pub fn with_exterior(epsilon_r: f64, mu_r: f64, exterior: &str) -> Result<Self> {
        let medium = Self::new(epsilon_r, mu_r)?;
        if exterior != "homogeneous" {
            return unsupported("layered/inhomogeneous exterior is unsupported");
        }
        Ok(medium)
    }

    pub fn epsilon_r(&self) -> f64 {
        self.epsilon_r
    }
    pub fn mu_r(&self) -> f64 {
        self.mu_r
    }
    pub fn impedance_ohm(&self) -> f64 {
        (MU0 * self.mu_r / (EPS0 * self.epsilon_r)).sqrt()
    }
    pub fn wavenumber(&self, frequency_hz: f64) -> Result<f64> {
        Ok(2.
            * PI
            * positive(frequency_hz, "frequency_hz")?
            * (EPS0 * self.epsilon_r * MU0 * self.mu_r).sqrt())
    }
}

/// Verified closed box: six outward faces with their full areas.
#[derive(Clone, Debug, PartialEq)]
pub struct HuygensBox {
    bounds: [[f64; 2]; 3],
    points: Vec<[f64; 3]>,
    normals: Vec<[f64; 3]>,
    weights: Vec<f64>,
}

fn valid_bounds(b: &[[f64; 2]; 3]) -> bool {
    b.iter()
        .all(|[lo, hi]| lo.is_finite() && hi.is_finite() && hi > lo)
}

fn unit(axis: usize, sign: f64) -> [f64; 3] {
    core::array::from_fn(|a| if a == axis { sign } else { 0. * sign })
}

impl HuygensBox {
    pub fn new(
        bounds: [[f64; 2]; 3],
        points: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        weights: Vec<f64>,
    ) -> Result<Self> {
        if !valid_bounds(&bounds) {
            return invalid("box bounds must be finite increasing (3,2)");
        }
        let n = points.len();
        if n == 0
            || normals.len() != n
            || weights.len() != n
            || points
                .iter()
                .chain(&normals)
                .flatten()
                .any(|v| !v.is_finite())
            || weights.iter().any(|w| !w.is_finite() || *w <= 0.)
        {
            return invalid("finite box points/normals/positive areas required");
        }
        let mut assigned = vec![false; n];
        for axis in 0..3 {
            let [q, r] = others(axis);
            let area = (bounds[q][1] - bounds[q][0]) * (bounds[r][1] - bounds[r][0]);
            for (side, sign) in [(0, -1.), (1, 1.)] {
                let normal = unit(axis, sign);
                let selected: Vec<usize> = (0..n).filter(|&i| normals[i] == normal).collect();
                let total: Vec<f64> = selected.iter().map(|&i| weights[i]).collect();
                if selected.is_empty() || !isclose(pairwise_sum(&total), area, 1e-12, 0.) {
                    return invalid(
                        "closed box requires all six outward faces and their full areas",
                    );
                }
                if selected.iter().any(|&i| {
                    let p = points[i];
                    (p[axis] - bounds[axis][side]).abs() > 1e-14
                        || [q, r]
                            .iter()
                            .any(|&o| p[o] < bounds[o][0] || p[o] > bounds[o][1])
                }) {
                    return invalid("quadrature points must lie on their declared box face");
                }
                for i in selected {
                    assigned[i] = true;
                }
            }
        }
        if !assigned.iter().all(|a| *a) {
            return invalid("axis-aligned unit outward normals required");
        }
        Ok(Self {
            bounds,
            points,
            normals,
            weights,
        })
    }

    pub fn bounds_m(&self) -> &[[f64; 2]; 3] {
        &self.bounds
    }
    pub fn points_m(&self) -> &[[f64; 3]] {
        &self.points
    }
    pub fn normals(&self) -> &[[f64; 3]] {
        &self.normals
    }
    pub fn weights_m2(&self) -> &[f64] {
        &self.weights
    }
    pub fn len(&self) -> usize {
        self.points.len()
    }
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// `numpy.polynomial.legendre.leggauss(order)` nodes and weights on `[-1, 1]`.
pub fn gauss_legendre(order: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if order == 0 {
        return invalid("deg must be a positive integer");
    }
    Ok(leggauss(order))
}

fn others(axis: usize) -> [usize; 2] {
    match axis {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    }
}

/// Six face quadratures, tensor Gauss-Legendre per subrectangle, no edge
/// duplicates (`rectangular_box`).
pub fn rectangular_box(
    bounds: [[f64; 2]; 3],
    cells_per_axis: [usize; 3],
    quadrature_order: usize,
) -> Result<HuygensBox> {
    if !valid_bounds(&bounds) {
        return invalid("box bounds must be finite increasing (3,2)");
    }
    if cells_per_axis.contains(&0) {
        return invalid("positive integer subdivisions required");
    }
    if !(1..=16).contains(&quadrature_order) {
        return invalid("quadrature_order must be an integer in 1..16");
    }
    let (gx, gw) = leggauss(quadrature_order);
    let mut axes: [Vec<f64>; 3] = Default::default();
    let mut weights: [Vec<f64>; 3] = Default::default();
    for a in 0..3 {
        let edges = linspace(bounds[a][0], bounds[a][1], cells_per_axis[a] + 1);
        for cell in edges.windows(2) {
            let width = cell[1] - cell[0];
            for (x, w) in gx.iter().zip(&gw) {
                axes[a].push((cell[0] + cell[1]) / 2. + width * x / 2.);
                weights[a].push(width * w / 2.);
            }
        }
    }
    let (mut points, mut normals, mut areas) = (Vec::new(), Vec::new(), Vec::new());
    for axis in 0..3 {
        let [q, r] = others(axis);
        for (side, sign) in [(0, -1.), (1, 1.)] {
            for (u, wu) in axes[q].iter().zip(&weights[q]) {
                for (v, wv) in axes[r].iter().zip(&weights[r]) {
                    let mut xyz = [0.; 3];
                    xyz[axis] = bounds[axis][side];
                    xyz[q] = *u;
                    xyz[r] = *v;
                    points.push(xyz);
                    normals.push(unit(axis, sign));
                    areas.push(wu * wv);
                }
            }
        }
    }
    HuygensBox::new(bounds, points, normals, areas)
}

/// One finite complex SI vector per quadrature point (E in V/m, H in A/m).
#[derive(Clone, Debug)]
pub struct SurfaceFields<'a> {
    huygens: &'a HuygensBox,
    electric: Vec<[C; 3]>,
    magnetic: Vec<[C; 3]>,
    medium: HomogeneousMedium,
}

impl<'a> SurfaceFields<'a> {
    pub fn new(
        huygens: &'a HuygensBox,
        electric: Vec<[C; 3]>,
        magnetic: Vec<[C; 3]>,
        medium: HomogeneousMedium,
    ) -> Result<Self> {
        if electric.len() != huygens.len()
            || magnetic.len() != huygens.len()
            || electric
                .iter()
                .chain(&magnetic)
                .flatten()
                .any(|z| !cx::finite(*z))
        {
            return invalid("one finite complex SI vector per surface quadrature point required");
        }
        Ok(Self {
            huygens,
            electric,
            magnetic,
            medium,
        })
    }

    pub fn huygens(&self) -> &'a HuygensBox {
        self.huygens
    }
    pub fn electric_v_m(&self) -> &[[C; 3]] {
        &self.electric
    }
    pub fn magnetic_a_m(&self) -> &[[C; 3]] {
        &self.magnetic
    }
    pub fn medium(&self) -> HomogeneousMedium {
        self.medium
    }

    /// Caller-declared normalization, e.g. division by a source spectrum.
    pub fn normalized(&self, divisor: C) -> Result<Self> {
        let map = |fields: &[[C; 3]]| -> Result<Vec<[C; 3]>> {
            fields
                .iter()
                .map(|v| {
                    let mut out = [cx::ZERO; 3];
                    for (o, z) in out.iter_mut().zip(v) {
                        *o = cx::div(*z, divisor).ok_or_else(|| {
                            SurfaceError::Invalid("non-finite surface normalization".into())
                        })?;
                    }
                    Ok(out)
                })
                .collect()
        };
        Self::new(
            self.huygens,
            map(&self.electric)?,
            map(&self.magnetic)?,
            self.medium,
        )
    }

    /// Net time-average outward power `sum w n . 0.5 Re(E x conj(H))`.
    pub fn outward_power_w(&self) -> f64 {
        let b = self.huygens;
        let terms: Vec<f64> = (0..b.len())
            .map(|i| {
                let (e, h) = (&self.electric[i], &self.magnetic[i]);
                let flux = [
                    0.5 * (cx::re_mul_conj(e[1], h[2]) - cx::re_mul_conj(e[2], h[1])),
                    0.5 * (cx::re_mul_conj(e[2], h[0]) - cx::re_mul_conj(e[0], h[2])),
                    0.5 * (cx::re_mul_conj(e[0], h[1]) - cx::re_mul_conj(e[1], h[0])),
                ];
                let n = b.normals[i];
                b.weights[i] * (flux[0] * n[0] + flux[1] * n[1] + flux[2] * n[2])
            })
            .collect();
        pairwise_sum(&terms)
    }
}

/// Full-sphere angles with positive solid-angle weights summing to 4 pi.
#[derive(Clone, Debug, PartialEq)]
pub struct AngularGrid {
    theta: Vec<f64>,
    phi: Vec<f64>,
    weights: Vec<f64>,
    shape: [usize; 2],
}

impl AngularGrid {
    /// Row-major `shape` arrays (`theta` rows by `phi` columns for
    /// [`angular_grid`]).
    pub fn new(
        theta: Vec<f64>,
        phi: Vec<f64>,
        weights_sr: Vec<f64>,
        shape: [usize; 2],
    ) -> Result<Self> {
        let n = theta.len();
        if n == 0
            || phi.len() != n
            || weights_sr.len() != n
            || shape[0] * shape[1] != n
            || theta
                .iter()
                .chain(&phi)
                .chain(&weights_sr)
                .any(|v| !v.is_finite())
            || theta.iter().any(|t| *t < 0. || *t > PI)
            || weights_sr.iter().any(|w| *w <= 0.)
            || !isclose(pairwise_sum(&weights_sr), 4. * PI, 1e-12, 0.)
        {
            return invalid(
                "full-sphere angles and positive solid-angle weights summing to 4pi required",
            );
        }
        Ok(Self {
            theta,
            phi,
            weights: weights_sr,
            shape,
        })
    }
    pub fn theta(&self) -> &[f64] {
        &self.theta
    }
    pub fn phi(&self) -> &[f64] {
        &self.phi
    }
    pub fn weights_sr(&self) -> &[f64] {
        &self.weights
    }
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    pub fn len(&self) -> usize {
        self.theta.len()
    }
    pub fn is_empty(&self) -> bool {
        self.theta.is_empty()
    }
}

/// Gauss-Legendre in `cos(theta)`, periodic trapezoidal rule in `phi`.
pub fn angular_grid(n_theta: usize, n_phi: usize) -> Result<AngularGrid> {
    if n_theta < 3 || n_phi < 4 {
        return invalid("integer n_theta>=3 and n_phi>=4 required");
    }
    let (mu, w) = leggauss(n_theta);
    let (mut theta, mut phi, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n_theta {
        let t = mu[i].acos();
        let weight = w[i] * 2. * PI / n_phi as f64;
        for j in 0..n_phi {
            theta.push(t);
            phi.push((2 * j) as f64 * PI / n_phi as f64);
            weights.push(weight);
        }
    }
    AngularGrid::new(theta, phi, weights, [n_theta, n_phi])
}

/// Far-field components `E_theta`, `E_phi` of `F` on an angular grid.
#[derive(Clone, Debug, PartialEq)]
pub struct FarField {
    grid: AngularGrid,
    frequency_hz: f64,
    medium: HomogeneousMedium,
    e_theta: Vec<C>,
    e_phi: Vec<C>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FarFieldMetrics {
    pub radiated_power_w: f64,
    pub directivity: Vec<f64>,
    pub peak_directivity: f64,
    pub radiation_efficiency: Option<f64>,
    pub gain: Option<Vec<f64>>,
    pub realized_gain: Option<Vec<f64>>,
}

impl FarField {
    pub fn new(
        grid: AngularGrid,
        frequency_hz: f64,
        medium: HomogeneousMedium,
        e_theta: Vec<C>,
        e_phi: Vec<C>,
    ) -> Result<Self> {
        let frequency_hz = positive(frequency_hz, "frequency_hz")?;
        if e_theta.len() != grid.len()
            || e_phi.len() != grid.len()
            || e_theta.iter().chain(&e_phi).any(|z| !cx::finite(*z))
        {
            return invalid("finite complex far-field components must match angular grid");
        }
        Ok(Self {
            grid,
            frequency_hz,
            medium,
            e_theta,
            e_phi,
        })
    }
    pub fn grid(&self) -> &AngularGrid {
        &self.grid
    }
    pub fn frequency_hz(&self) -> f64 {
        self.frequency_hz
    }
    pub fn medium(&self) -> HomogeneousMedium {
        self.medium
    }
    pub fn e_theta(&self) -> &[C] {
        &self.e_theta
    }
    pub fn e_phi(&self) -> &[C] {
        &self.e_phi
    }

    /// Radiation intensity `U = (|E_theta|^2 + |E_phi|^2)/(2 eta)` in W/sr.
    pub fn intensity_w_sr(&self) -> Vec<f64> {
        let denominator = 2. * self.medium.impedance_ohm();
        self.e_theta
            .iter()
            .zip(&self.e_phi)
            .map(|(t, p)| (cx::abs2(*t) + cx::abs2(*p)) / denominator)
            .collect()
    }

    pub fn radiated_power_w(&self) -> f64 {
        let terms: Vec<f64> = self
            .intensity_w_sr()
            .iter()
            .zip(&self.grid.weights)
            .map(|(u, w)| u * w)
            .collect();
        pairwise_sum(&terms)
    }

    pub fn metrics(
        &self,
        accepted_power_w: Option<f64>,
        incident_power_w: Option<f64>,
    ) -> Result<FarFieldMetrics> {
        let p = positive(self.radiated_power_w(), "radiated power")?;
        let intensity = self.intensity_w_sr();
        let ratio =
            |base: f64| -> Vec<f64> { intensity.iter().map(|u| 4. * PI * u / base).collect() };
        let directivity = ratio(p);
        let peak = directivity
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut metrics = FarFieldMetrics {
            radiated_power_w: p,
            peak_directivity: peak,
            directivity,
            radiation_efficiency: None,
            gain: None,
            realized_gain: None,
        };
        if let Some(accepted) = accepted_power_w {
            let accepted = positive(accepted, "accepted power")?;
            metrics.radiation_efficiency = Some(p / accepted);
            metrics.gain = Some(ratio(accepted));
        }
        if let Some(incident) = incident_power_w {
            let incident = positive(incident, "incident power")?;
            if accepted_power_w.is_some_and(|a| a > incident * (1. + 1e-12)) {
                return invalid("accepted power exceeds incident power");
            }
            metrics.realized_gain = Some(ratio(incident));
        }
        Ok(metrics)
    }
}

/// Surface equivalence `F = jk/(4 pi) (eta r x (r x N) + r x L)` with
/// `N = sum exp(jk r.p) Js w`, `L = sum exp(jk r.p) Ms w`.
pub fn transform(
    surface: &SurfaceFields<'_>,
    frequency_hz: f64,
    grid: &AngularGrid,
) -> Result<FarField> {
    let medium = surface.medium;
    let k = medium.wavenumber(frequency_hz)?;
    let eta = medium.impedance_ohm();
    let b = surface.huygens;
    let js: Vec<[C; 3]> = (0..b.len())
        .map(|i| {
            cx::cross_real(&b.normals[i], &surface.magnetic[i]).map(|z| cx::scale(z, b.weights[i]))
        })
        .collect();
    let ms: Vec<[C; 3]> = (0..b.len())
        .map(|i| {
            cx::cross_real(&b.normals[i], &surface.electric[i])
                .map(|z| cx::scale(cx::neg(z), b.weights[i]))
        })
        .collect();
    let prefactor = cx::new(0., k / (4. * PI));
    let mut e_theta = Vec::with_capacity(grid.len());
    let mut e_phi = Vec::with_capacity(grid.len());
    for (t, p) in grid.theta.iter().zip(&grid.phi) {
        let (st, ct, sp, cp) = (t.sin(), t.cos(), p.sin(), p.cos());
        let radial = [st * cp, st * sp, ct];
        let theta_hat = [ct * cp, ct * sp, -st];
        let phi_hat = [-sp, cp, 0.];
        let (mut n, mut l) = ([cx::ZERO; 3], [cx::ZERO; 3]);
        for (i, point) in b.points.iter().enumerate() {
            let d = radial[0] * point[0] + radial[1] * point[1] + radial[2] * point[2];
            let phase = cx::cis(k * d);
            for c in 0..3 {
                n[c] = cx::add(n[c], cx::mul(phase, js[i][c]));
                l[c] = cx::add(l[c], cx::mul(phase, ms[i][c]));
            }
        }
        let rrn = cx::cross_real(&radial, &cx::cross_real(&radial, &n));
        let rl = cx::cross_real(&radial, &l);
        let result: [C; 3] =
            core::array::from_fn(|c| cx::mul(prefactor, cx::add(cx::scale(rrn[c], eta), rl[c])));
        e_theta.push(cx::dot_real(&result, &theta_hat));
        e_phi.push(cx::dot_real(&result, &phi_hat));
    }
    FarField::new(grid.clone(), frequency_hz, medium, e_theta, e_phi)
}

fn admit_basis(basis: &[Vec<C>]) -> Result<DMatrix<Complex<f64>>> {
    let n = basis.len();
    if n == 0 || basis.iter().any(|row| row.len() != n) {
        return invalid("one full square independent excitation basis is required");
    }
    if basis.iter().flatten().any(|z| !cx::finite(*z)) {
        return invalid("nonfinite port basis");
    }
    let matrix = DMatrix::from_fn(n, n, |r, c| Complex::new(basis[r][c].re, basis[r][c].im));
    let singular = matrix.clone().svd(false, false).singular_values;
    let largest = singular.iter().copied().fold(0., f64::max);
    let smallest = singular.iter().copied().fold(f64::INFINITY, f64::min);
    if smallest <= SOURCE_ABSOLUTE_FLOOR {
        return invalid("incident source basis is rank deficient or below spectral floor");
    }
    if largest / smallest > PORT_CONDITION_LIMIT {
        return invalid("incident source basis condition exceeds admission");
    }
    Ok(matrix)
}

/// `ports.coherent_coefficients`: exact complex weights `A c = a`.
fn coherent_coefficients(basis: &[Vec<C>], target: &[C]) -> Result<Vec<C>> {
    let matrix = admit_basis(basis)?;
    if target.len() != basis.len() || target.iter().any(|z| !cx::finite(*z)) {
        return invalid("coherent target must specify every incident port wave");
    }
    let rhs = DVector::from_iterator(
        target.len(),
        target.iter().map(|z| Complex::new(z.re, z.im)),
    );
    let solved = matrix
        .lu()
        .solve(&rhs)
        .ok_or_else(|| SurfaceError::Invalid("incident source basis is singular".into()))?;
    Ok(solved.iter().map(|z| cx::new(z.re, z.im)).collect())
}

/// Complete coupled embedded patterns per unit incident wave. Columns of the
/// incident basis are independent excitations of the same geometry, port
/// order, references and terminations; `E_embedded = E_measured A^-1`.
#[derive(Clone, Debug)]
pub struct EmbeddedPatterns {
    patterns: Vec<FarField>,
    incident_basis: Vec<Vec<C>>,
    reference_ohms: Vec<f64>,
    provenance: Value,
}

impl EmbeddedPatterns {
    /// `incident_basis[port][excitation]`; `provenance` must be a non-empty
    /// object identifying the actual excitation and termination.
    pub fn new(
        patterns: Vec<FarField>,
        incident_basis: Vec<Vec<C>>,
        reference_ohms: Vec<f64>,
        provenance: Value,
    ) -> Result<Self> {
        if patterns.is_empty() || !provenance.as_object().is_some_and(|o| !o.is_empty()) {
            return invalid("patterns and explicit excitation/termination provenance required");
        }
        let count = patterns.len();
        if incident_basis.len() != count || incident_basis.iter().any(|r| r.len() != count) {
            return invalid("complete port-by-excitation basis required");
        }
        admit_basis(&incident_basis)?;
        let first = &patterns[0];
        if patterns.iter().any(|p| {
            p.frequency_hz != first.frequency_hz || p.medium != first.medium || p.grid != first.grid
        }) {
            return invalid(
                "embedded patterns must share frequency, medium and angular quadrature",
            );
        }
        if reference_ohms.len() != count
            || reference_ohms.iter().any(|r| !r.is_finite() || *r <= 0.)
        {
            return invalid("one positive real reference impedance per port required");
        }
        Ok(Self {
            patterns,
            incident_basis,
            reference_ohms,
            provenance,
        })
    }

    pub fn patterns(&self) -> &[FarField] {
        &self.patterns
    }
    pub fn reference_ohms(&self) -> &[f64] {
        &self.reference_ohms
    }
    pub fn provenance(&self) -> &Value {
        &self.provenance
    }

    /// Coherent superposition for one incident wave per port.
    pub fn superpose(&self, incident: &[C], reference_ohms: Option<&[f64]>) -> Result<FarField> {
        if reference_ohms.is_some_and(|r| r != self.reference_ohms.as_slice()) {
            return unsupported("changed reference terminations require new embedded patterns");
        }
        let coefficients = coherent_coefficients(&self.incident_basis, incident)?;
        let first = &self.patterns[0];
        let combine = |pick: &dyn Fn(&FarField) -> &[C]| -> Vec<C> {
            (0..first.grid.len())
                .map(|k| {
                    let mut sum = cx::ZERO;
                    for (c, p) in coefficients.iter().zip(&self.patterns) {
                        sum = cx::add(sum, cx::mul(*c, pick(p)[k]));
                    }
                    sum
                })
                .collect()
        };
        FarField::new(
            first.grid.clone(),
            first.frequency_hz,
            first.medium,
            combine(&|p| &p.e_theta),
            combine(&|p| &p.e_phi),
        )
    }

    pub fn unit_patterns(&self) -> Result<Vec<FarField>> {
        let n = self.patterns.len();
        (0..n)
            .map(|i| {
                let unit: Vec<C> = (0..n)
                    .map(|j| cx::new(if i == j { 1. } else { 0. }, 0.))
                    .collect();
                self.superpose(&unit, None)
            })
            .collect()
    }
}
