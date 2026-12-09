//! Physical preparation for aligned finite-volume boxes on a nonuniform Yee grid.
//! Inputs are explicit SI geometry/material facts. No Python or foreign solver is
//! used. The finite-copper surface model remains a continuum approximation.
use crate::{Error, Layout};
mod assembly;
pub mod height_field;
pub mod height_derivative;
pub mod height_support;
pub mod global_harmonic64;
pub mod global_cocg64;
pub mod global_coarse64;
pub mod height_adjoint;
pub mod open_harmonic;
pub mod reciprocal_adjoint;
pub mod sampler64;
pub mod boundary64;
mod metrics;
pub use assembly::{ElectricMetric, PhysicalAssemblyPlan};
pub use height_field::HeightField;
pub(crate) use metrics::MetricSampler;

pub const EPS0: f64 = 8.854_187_812_8e-12;
pub const MU0: f64 = 1.256_637_062_12e-6;
pub const GEOMETRY_COINCIDENCE_M: f64 = 1e-14;

#[derive(Clone, Debug)]
pub struct Material {
    pub id: String,
    pub epsilon_r: [f64; 3],
    pub mu_r: [f64; 3],
    pub sigma_s_m: f64,
}

#[derive(Clone, Debug)]
pub struct Solid {
    pub id: String,
    pub material: usize,
    pub bounds: [f64; 6],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Face {
    pub solid: usize,
    pub normal_axis: usize,
    pub side: usize,
    pub bounds: [f64; 6],
}

#[derive(Clone, Debug)]
pub struct PhysicalMesh {
    pub axes: [Vec<f64>; 3],
    pub layout: Layout,
    pub widths: Vec<f64>,
    pub sh: Vec<f64>,
    pub ie: Vec<f64>,
    pub mass: Vec<f64>,
    pub loss: Vec<f64>,
    pub copper_loss: Vec<f64>,
    pub dielectric_loss: Vec<f64>,
    pub pec: Vec<u8>,
    pub h_excluded: Vec<u8>,
    pub minimum_epsilon: f64,
    pub minimum_mu: f64,
}

fn valid_bounds(b: &[f64; 6]) -> bool {
    b.iter().all(|x| x.is_finite()) && (0..3).all(|a| b[2 * a] < b[2 * a + 1])
}

/// Original source02 coincidence rule: a genuinely sub-tolerance interval is
/// also zero measure. This is part of the frozen geometry convention.
fn overlap(lo: f64, hi: f64, lower: f64, upper: f64, tolerance: f64) -> f64 {
    let d = hi.min(upper) - lo.max(lower);
    if d > tolerance { d } else { 0. }
}

fn interval(axis: &[f64], node: bool, index: usize) -> (f64, f64) {
    if node {
        (
            if index == 0 {
                axis[0]
            } else {
                (axis[index - 1] + axis[index]) / 2.
            },
            if index == axis.len() - 1 {
                axis[index]
            } else {
                (axis[index] + axis[index + 1]) / 2.
            },
        )
    } else {
        (axis[index], axis[index + 1])
    }
}

impl PhysicalMesh {
    pub fn compile(
        axes: [Vec<f64>; 3],
        materials: &[Material],
        dielectrics: &[Solid],
        conductors: &[Solid],
    ) -> Result<Self, Error> {
        Self::compile_with(axes, materials, dielectrics, conductors, false)
    }

    /// `allow_unaligned_dielectrics` admits dielectric boxes whose faces are
    /// not grid planes, with the same exact control-volume overlap arithmetic
    /// (Python `compile_scene(..., allow_unaligned_materials=True)`). This is
    /// an algebraic coefficient law, not continuum interface convergence.
    /// Conductor boxes must stay grid aligned.
    pub fn compile_with(
        axes: [Vec<f64>; 3],
        materials: &[Material],
        dielectrics: &[Solid],
        conductors: &[Solid],
        allow_unaligned_dielectrics: bool,
    ) -> Result<Self, Error> {
        Self::compile_with_height_fields(
            axes,
            materials,
            dielectrics,
            conductors,
            &[],
            allow_unaligned_dielectrics,
        )
    }

    /// Exact compact stepped-dielectric volume assembly for the existing global Yee operator.
    /// No propagation approximation is added; interface convergence remains a separate gate.
    pub fn compile_with_height_fields(
        axes: [Vec<f64>; 3],
        materials: &[Material],
        dielectrics: &[Solid],
        conductors: &[Solid],
        height_fields: &[HeightField],
        allow_unaligned_dielectrics: bool,
    ) -> Result<Self, Error> {
        for field in height_fields {
            field.validate(materials.len())?;
            if !allow_unaligned_dielectrics && !field.aligned(&axes) {
                return Err(Error::InvalidGrid);
            }
        }
        let mut profile = crate::scene::SetupProfile::new("physical");
        if axes.iter().any(|a| {
            a.len() < 3 || a.iter().any(|x| !x.is_finite()) || a.windows(2).any(|v| v[0] >= v[1])
        }) {
            return Err(Error::InvalidGrid);
        }
        if materials.iter().any(|m| {
            m.epsilon_r
                .iter()
                .chain(&m.mu_r)
                .any(|x| !x.is_finite() || *x <= 0.)
                || !m.sigma_s_m.is_finite()
                || m.sigma_s_m < 0.
        }) {
            return Err(Error::InvalidCoefficient);
        }
        for (k, s) in dielectrics.iter().chain(conductors).enumerate() {
            if s.material >= materials.len() || !valid_bounds(&s.bounds) {
                return Err(Error::InvalidCoefficient);
            }
            if allow_unaligned_dielectrics && k < dielectrics.len() {
                continue;
            }
            // This initial production compiler accepts grid-aligned interfaces.
            // Offline unaligned prepared families remain a separate contract.
            for (a, axis) in axes.iter().enumerate() {
                for side in 0..2 {
                    if !axis
                        .iter()
                        .any(|x| (*x - s.bounds[2 * a + side]).abs() <= GEOMETRY_COINCIDENCE_M)
                    {
                        return Err(Error::InvalidGrid);
                    }
                }
            }
        }
        let layout = Layout::new(axes.each_ref().map(|a| a.len() - 1))?;
        let ne = layout.count(true);
        let nh = layout.count(false);
        profile.stage("validation");
        let mut mesh = Self {
            widths: axes
                .iter()
                .flat_map(|a| a.windows(2).map(|w| w[1] - w[0]))
                .collect(),
            axes,
            layout,
            sh: vec![0.; nh],
            ie: vec![0.; ne],
            mass: vec![0.; ne],
            loss: vec![0.; ne],
            copper_loss: vec![0.; ne],
            dielectric_loss: vec![0.; ne],
            pec: vec![0; ne],
            h_excluded: vec![0; nh],
            minimum_epsilon: f64::INFINITY,
            minimum_mu: f64::INFINITY,
        };
        profile.stage("allocation");
        for t in 0..ne {
            let (c, _) = layout.decode(t, true);
            let control = mesh.control(t, false);
            let volume =
                (control[1] - control[0]) * (control[3] - control[2]) * (control[5] - control[4]);
            let mut eps = 1.;
            let mut sigma = 0.;
            let mut sigma_copper = 0.;
            for (copper, boxes) in [(false, dielectrics), (true, conductors)] {
                for b in boxes {
                    let fraction = Self::fraction(&control, &b.bounds, 0.);
                    let m = &materials[b.material];
                    eps += (m.epsilon_r[c] - 1.) * fraction;
                    if copper {
                        sigma_copper += m.sigma_s_m * fraction;
                    } else {
                        sigma += m.sigma_s_m * fraction;
                    }
                }
            }
            for field in height_fields {
                let m = &materials[field.material];
                field.for_each_fraction(&control, |fraction| {
                    eps += (m.epsilon_r[c] - 1.) * fraction;
                    sigma += m.sigma_s_m * fraction;
                });
            }
            mesh.minimum_epsilon = mesh.minimum_epsilon.min(eps);
            mesh.mass[t] = EPS0 * eps * volume;
            mesh.ie[t] = 1. / mesh.mass[t].sqrt();
            mesh.loss[t] = (sigma + sigma_copper) / (EPS0 * eps);
            mesh.copper_loss[t] = sigma_copper / (EPS0 * eps);
            mesh.dielectric_loss[t] = sigma / (EPS0 * eps);
        }
        profile.stage("electric_assembly");
        for t in 0..nh {
            let (c, _) = layout.decode(t, false);
            let control = mesh.control(t, true);
            let volume =
                (control[1] - control[0]) * (control[3] - control[2]) * (control[5] - control[4]);
            let mut inverse_mu = 1.;
            for b in dielectrics {
                inverse_mu += (1. / materials[b.material].mu_r[c] - 1.)
                    * Self::fraction(&control, &b.bounds, 0.);
            }
            for field in height_fields {
                let m = &materials[field.material];
                field.for_each_fraction(&control, |fraction| {
                    inverse_mu += (1. / m.mu_r[c] - 1.) * fraction;
                });
            }
            let mu = 1. / inverse_mu;
            mesh.minimum_mu = mesh.minimum_mu.min(mu);
            mesh.sh[t] = (volume / (MU0 * mu)).sqrt();
        }
        profile.stage("magnetic_assembly");
        Ok(mesh)
    }

    fn fraction(control: &[f64; 6], b: &[f64; 6], tolerance: f64) -> f64 {
        let f: [f64; 3] = core::array::from_fn(|a| {
            overlap(
                control[2 * a],
                control[2 * a + 1],
                b[2 * a],
                b[2 * a + 1],
                tolerance,
            ) / (control[2 * a + 1] - control[2 * a])
        });
        f[0] * f[1] * f[2]
    }

    pub fn control(&self, t: usize, magnetic: bool) -> [f64; 6] {
        let (c, q) = self.layout.decode(t, !magnetic);
        let mut result = [0.; 6];
        for a in 0..3 {
            let node = (a == c) == magnetic;
            let index = q[a] + usize::from(!magnetic && a != c);
            let (lo, hi) = interval(&self.axes[a], node, index);
            result[2 * a] = lo;
            result[2 * a + 1] = hi;
        }
        result
    }

    pub fn cfl_limit(&self) -> f64 {
        let inv_squared_sum: f64 = self
            .axes
            .iter()
            .map(|a| {
                let width = a
                    .windows(2)
                    .map(|w| w[1] - w[0])
                    .fold(f64::INFINITY, f64::min);
                1. / width.powi(2)
            })
            .sum();
        (self.minimum_epsilon * self.minimum_mu).sqrt()
            / ((1. / (EPS0 * MU0).sqrt()) * inv_squared_sum.sqrt())
    }

    /// Exclude conductor interiors and retain only the exposed union surface.
    /// The caller supplies and retains the original positive fitted pole table.
    pub fn install_copper_surface(
        &mut self,
        materials: &[Material],
        solids: &[Solid],
    ) -> Result<SurfaceGeometry, Error> {
        if solids.is_empty() {
            return Err(Error::Shape);
        }
        let faces = exposed_union_faces(solids)?;
        let sigma = materials
            .get(solids[0].material)
            .ok_or(Error::InvalidIndex)?
            .sigma_s_m;
        if sigma <= 0.
            || solids.iter().any(|s| {
                materials.get(s.material).is_none_or(|m| {
                    m.sigma_s_m != sigma || m.epsilon_r != [1.; 3] || m.mu_r != [1.; 3]
                })
            })
        {
            return Err(Error::InvalidCoefficient);
        }
        let mut areas = vec![0.; self.mass.len()];
        let mut new_mass = self.mass.clone();
        let mut excluded = vec![0; self.mass.len()];
        // Validate each exposed plane exactly once before mutating mesh state.
        let mut face_nodes = Vec::with_capacity(faces.len());
        for face in &faces {
            let axis = &self.axes[face.normal_axis];
            let plane = face.bounds[2 * face.normal_axis];
            let found: Vec<_> = axis
                .iter()
                .enumerate()
                .skip(1)
                .take(axis.len() - 2)
                .filter(|(_, x)| (**x - plane).abs() <= GEOMETRY_COINCIDENCE_M)
                .map(|(i, _)| i)
                .collect();
            if found.len() != 1 {
                return Err(Error::InvalidGrid);
            }
            face_nodes.push(found[0]);
        }
        for t in 0..self.mass.len() {
            let (c, q) = self.layout.decode(t, true);
            let control = self.control(t, false);
            let volume =
                (control[1] - control[0]) * (control[3] - control[2]) * (control[5] - control[4]);
            let mut fraction = 0.;
            for s in solids {
                fraction += Self::fraction(&control, &s.bounds, GEOMETRY_COINCIDENCE_M);
            }
            excluded[t] = u8::from(fraction > 1. - 1e-10);
            if excluded[t] == 0 {
                new_mass[t] -= EPS0 * (volume * fraction);
            }
            for (f, face) in faces.iter().enumerate() {
                let normal = face.normal_axis;
                if normal == c || q[normal] + 1 != face_nodes[f] {
                    continue;
                }
                let tangent = 3 - normal - c;
                let length = overlap(
                    control[2 * c],
                    control[2 * c + 1],
                    face.bounds[2 * c],
                    face.bounds[2 * c + 1],
                    GEOMETRY_COINCIDENCE_M,
                );
                let dual = overlap(
                    control[2 * tangent],
                    control[2 * tangent + 1],
                    face.bounds[2 * tangent],
                    face.bounds[2 * tangent + 1],
                    GEOMETRY_COINCIDENCE_M,
                );
                areas[t] += length * dual;
            }
        }
        let indices: Vec<_> = areas
            .iter()
            .enumerate()
            .filter(|(_, a)| **a != 0.)
            .map(|(i, _)| i)
            .collect();
        if new_mass.iter().any(|x| !x.is_finite() || *x <= 0.)
            || indices.iter().any(|&i| excluded[i] != 0)
        {
            return Err(Error::InvalidCoefficient);
        }
        let mut new_sh = self.sh.clone();
        let mut h_excluded = vec![0; self.sh.len()];
        for t in 0..self.sh.len() {
            let control = self.control(t, true);
            let mut fraction = 0.;
            for s in solids {
                fraction += Self::fraction(&control, &s.bounds, GEOMETRY_COINCIDENCE_M);
            }
            new_sh[t] *= (1. - fraction).max(0.).sqrt();
            if fraction > 1. - 1e-10 {
                h_excluded[t] = 1;
                new_sh[t] = 0.;
            }
        }
        let old_mass = core::mem::replace(&mut self.mass, new_mass);
        self.sh = new_sh;
        self.h_excluded = h_excluded;
        self.pec = excluded;
        for (i, &old) in old_mass.iter().enumerate() {
            self.ie[i] = 1. / self.mass[i].sqrt();
            self.dielectric_loss[i] = self.dielectric_loss[i] * old / self.mass[i];
            self.loss[i] = self.dielectric_loss[i];
            self.copper_loss[i] = 0.;
        }
        Ok(SurfaceGeometry {
            areas: indices.iter().map(|&i| areas[i]).collect(),
            area_over_mass: indices.iter().map(|&i| areas[i] / self.mass[i]).collect(),
            indices,
            faces,
            sigma_s_m: sigma,
            original_mass: old_mass,
        })
    }
}

pub struct SurfaceGeometry {
    pub indices: Vec<usize>,
    pub areas: Vec<f64>,
    pub area_over_mass: Vec<f64>,
    pub faces: Vec<Face>,
    pub sigma_s_m: f64,
    /// Retained for the original port-g rescaling order.
    pub original_mass: Vec<f64>,
}

pub fn exposed_union_faces(solids: &[Solid]) -> Result<Vec<Face>, Error> {
    let tol = GEOMETRY_COINCIDENCE_M;
    for (i, s) in solids.iter().enumerate() {
        if !valid_bounds(&s.bounds) {
            return Err(Error::InvalidCoefficient);
        }
        for other in &solids[..i] {
            let o: [f64; 3] = core::array::from_fn(|a| {
                s.bounds[2 * a + 1].min(other.bounds[2 * a + 1])
                    - s.bounds[2 * a].max(other.bounds[2 * a])
            });
            if o.iter().all(|x| *x > tol) {
                return Err(Error::Overlap);
            }
            if o.iter().all(|x| *x >= -tol) && s.material != other.material {
                return Err(Error::Overlap);
            }
        }
    }
    let mut faces = Vec::new();
    for (i, s) in solids.iter().enumerate() {
        for normal in 0..3 {
            let u = if normal == 0 { 1 } else { 0 };
            let v = if normal == 2 { 1 } else { 2 };
            for side in 0..2 {
                let plane = s.bounds[2 * normal + side];
                let mut rectangles = vec![[
                    s.bounds[2 * u],
                    s.bounds[2 * u + 1],
                    s.bounds[2 * v],
                    s.bounds[2 * v + 1],
                ]];
                for (j, other) in solids.iter().enumerate() {
                    if i == j || (other.bounds[2 * normal + 1 - side] - plane).abs() > tol {
                        continue;
                    }
                    let mut remaining = Vec::new();
                    for [x0, x1, y0, y1] in rectangles {
                        let lo = x0.max(other.bounds[2 * u]);
                        let hi = x1.min(other.bounds[2 * u + 1]);
                        let low = y0.max(other.bounds[2 * v]);
                        let high = y1.min(other.bounds[2 * v + 1]);
                        if hi - lo <= tol || high - low <= tol {
                            remaining.push([x0, x1, y0, y1]);
                            continue;
                        }
                        for r in [
                            [x0, lo, y0, y1],
                            [hi, x1, y0, y1],
                            [lo, hi, y0, low],
                            [lo, hi, high, y1],
                        ] {
                            if r[1] - r[0] > tol && r[3] - r[2] > tol {
                                remaining.push(r);
                            }
                        }
                    }
                    rectangles = remaining;
                }
                for [x0, x1, y0, y1] in rectangles {
                    let mut bounds = s.bounds;
                    bounds[2 * normal] = plane;
                    bounds[2 * normal + 1] = plane;
                    bounds[2 * u] = x0;
                    bounds[2 * u + 1] = x1;
                    bounds[2 * v] = y0;
                    bounds[2 * v + 1] = y1;
                    faces.push(Face {
                        solid: i,
                        normal_axis: normal,
                        side,
                        bounds,
                    });
                }
            }
        }
    }
    Ok(faces)
}

#[derive(Clone, Copy, Debug)]
pub struct CpmlSettings {
    pub reflection: f64,
    pub kappa: f64,
    pub alpha_rate: f64,
    pub grading_order: f64,
}

pub fn cpml_profiles(
    mesh: &PhysicalMesh,
    dt: f64,
    layers: [[usize; 2]; 3],
    settings: CpmlSettings,
) -> Result<Vec<f64>, Error> {
    cpml_profiles_for_axes(&mesh.axes, mesh.layout, dt, layers, settings)
}

/// One-dimensional CPML preparation without any full-grid host metrics.
pub fn cpml_profiles_for_axes(
    axes: &[Vec<f64>; 3],
    layout: Layout,
    dt: f64,
    layers: [[usize; 2]; 3],
    settings: CpmlSettings,
) -> Result<Vec<f64>, Error> {
    layout.validate()?;
    if (0..3).any(|a| axes[a].len() != layout.v[a] as usize + 1) {
        return Err(Error::Shape);
    }
    cpml_profiles_for_global_axes(axes, dt, layers, settings)
}

/// Axis-global exterior CPML, independent of legacy global field indexing.
pub fn cpml_profiles_for_global_axes(axes: &[Vec<f64>; 3], dt: f64, layers: [[usize; 2]; 3], settings: CpmlSettings) -> Result<Vec<f64>, Error> {
    if axes.iter().any(|a| a.len() < 3 || a.iter().any(|x| !x.is_finite()) || a.windows(2).any(|w| w[0] >= w[1])) { return Err(Error::InvalidGrid); }
    if ![
        dt,
        settings.reflection,
        settings.kappa,
        settings.alpha_rate,
        settings.grading_order,
    ]
    .iter()
    .all(|x| x.is_finite())
        || dt <= 0.
        || settings.reflection <= 0.
        || settings.reflection >= 1.
        || settings.kappa < 1.
        || settings.alpha_rate < 0.
        || settings.grading_order <= 0.
    {
        return Err(Error::InvalidCoefficient);
    }
    let c0 = 1. / (EPS0 * MU0).sqrt();
    let rows = axes.iter().try_fold(0usize, |n, a| n.checked_add(a.len().checked_mul(2)?.checked_sub(1)?)).ok_or(Error::Overflow)?;
    let mut profiles = Vec::with_capacity(rows.checked_mul(3).ok_or(Error::Overflow)?);
    for (a, layer_pair) in layers.iter().enumerate() {
        let axis = &axes[a];
        let n = axis.len() - 1;
        let [left, right] = *layer_pair;
        if left.checked_add(right).is_none_or(|v| v >= n) {
            return Err(Error::InvalidGrid);
        }
        let starts = [axis[left], axis[n - right]];
        let thickness = [starts[0] - axis[0], axis[n] - starts[1]];
        for electric in [true, false] {
            for i in 0..n + usize::from(electric) {
                let x = if electric {
                    axis[i]
                } else {
                    (axis[i] + axis[i + 1]) / 2.
                };
                let mut depth: f64 = 0.;
                let mut rate = 0.;
                for side in 0..2 {
                    if layer_pair[side] == 0 {
                        continue;
                    }
                    let d = (if side == 0 {
                        starts[0] - x
                    } else {
                        x - starts[1]
                    })
                    .max(0.)
                        / thickness[side];
                    depth = depth.max(d);
                    rate += -(settings.grading_order + 1.) * c0 * settings.reflection.ln()
                        / (2. * thickness[side])
                        * d.powf(settings.grading_order);
                }
                let stretch = 1. + (settings.kappa - 1.) * depth.powf(settings.grading_order);
                let alpha = settings.alpha_rate * (1. - depth) * f64::from(depth > 0.);
                let decay = (-(rate / stretch + alpha) * dt).exp();
                let drive = if rate > 0. {
                    rate * (decay - 1.) / (stretch * (rate + stretch * alpha))
                } else {
                    0.
                };
                profiles.extend([1. / stretch, drive, decay]);
            }
        }
    }
    Ok(profiles)
}

pub struct PhysicalPort {
    pub indices: Vec<usize>,
    pub g: Vec<f32>,
    /// Geometry value before the existing FP32 source cast; local Schur uses
    /// this FP64 value for its physical load, as original preparation does.
    pub g_geometry: Vec<f64>,
    pub weights: Vec<f64>,
    pub u: Vec<f64>,
    pub metric: f64,
    pub zero_indices: Vec<usize>,
}

fn node(axis: &[f64], value: f64, tolerance: f64) -> Result<usize, Error> {
    let mut found = None;
    for (i, &x) in axis.iter().enumerate() {
        if (x - value).abs() <= tolerance {
            if found.is_some() {
                return Err(Error::InvalidGrid);
            }
            found = Some(i);
        }
    }
    found.ok_or(Error::InvalidGrid)
}

impl PhysicalPort {
    /// Complete axis-aligned uniform electric sheet, with positive-to-negative
    /// line orientation. Inputs are the actual compiled FP32 ca/cb arrays.
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit geometry, coefficients and source-space binding are independently checked"
    )]
    pub fn compile(
        mesh: &PhysicalMesh,
        surface: &SurfaceGeometry,
        bounds: [f64; 6],
        line: [[f64; 3]; 2],
        cb: &[f32],
        ca: &[f32],
        dt: f64,
        single_trace: bool,
    ) -> Result<Self, Error> {
        if !bounds
            .iter()
            .chain(line.iter().flatten())
            .all(|x| x.is_finite())
            || cb.len() != mesh.mass.len()
            || ca.len() != mesh.mass.len()
        {
            return Err(Error::Shape);
        }
        let varying: Vec<_> = (0..3).filter(|&a| line[0][a] != line[1][a]).collect();
        let normals: Vec<_> = (0..3)
            .filter(|&a| bounds[2 * a] == bounds[2 * a + 1])
            .collect();
        if varying.len() != 1 || normals.len() != 1 || varying[0] == normals[0] {
            return Err(Error::InvalidGrid);
        }
        let axis = varying[0];
        let normal = normals[0];
        let width = 3 - axis - normal;
        if (0..3).any(|a| bounds[2 * a] > bounds[2 * a + 1])
            || line[0][axis].min(line[1][axis]) != bounds[2 * axis]
            || line[0][axis].max(line[1][axis]) != bounds[2 * axis + 1]
            || (line[0][normal] - bounds[2 * normal]).abs() > 1e-12
            || line[0][width] < bounds[2 * width] - 1e-12
            || line[0][width] > bounds[2 * width + 1] + 1e-12
        {
            return Err(Error::InvalidGrid);
        }
        let sign = if line[1][axis] > line[0][axis] {
            1.
        } else {
            -1.
        };
        let length = (line[1][axis] - line[0][axis]).abs();
        let mut limits = [[0; 2]; 3];
        for a in 0..3 {
            for side in 0..2 {
                limits[a][side] = node(&mesh.axes[a], bounds[2 * a + side], 1e-12)?;
            }
        }
        let mut grid = Vec::new();
        let mut indices = Vec::new();
        for x in limits[0][0]..limits[0][1] + usize::from(axis != 0) {
            for y in limits[1][0]..limits[1][1] + usize::from(axis != 1) {
                for z in limits[2][0]..limits[2][1] + usize::from(axis != 2) {
                    let g = [x, y, z];
                    let id = mesh
                        .layout
                        .electric_index(axis, g.map(|i| i as i32))
                        .ok_or(Error::InvalidIndex)?;
                    if mesh.pec[id] != 0 || surface.indices.binary_search(&id).is_ok() {
                        return Err(Error::Overlap);
                    }
                    grid.push(g);
                    indices.push(id);
                }
            }
        }
        if indices.is_empty() {
            return Err(Error::Shape);
        }
        let tangents: Vec<_> = (0..3).filter(|&a| a != axis).collect();
        let mut columns: Vec<([usize; 2], f64)> = Vec::new();
        for g in &grid {
            let key = [g[tangents[0]], g[tangents[1]]];
            if columns.iter().any(|(k, _)| *k == key) {
                continue;
            }
            let mut area = 1.;
            for &a in &tangents {
                let (mut lo, mut hi) = interval(&mesh.axes[a], true, g[a]);
                if bounds[2 * a] != bounds[2 * a + 1] {
                    lo = lo.max(bounds[2 * a]);
                    hi = hi.min(bounds[2 * a + 1]);
                }
                area *= hi - lo;
            }
            columns.push((key, area));
        }
        let total: f64 = columns.iter().map(|(_, a)| a).sum();
        let mut weights = Vec::new();
        let mut g_values = Vec::new();
        let mut g_geometry = Vec::new();
        let mut u = Vec::new();
        for (j, &id) in indices.iter().enumerate() {
            let coords = grid[j];
            let key = [coords[tangents[0]], coords[tangents[1]]];
            let area = columns
                .iter()
                .find(|(k, _)| *k == key)
                .ok_or(Error::InvalidGrid)?
                .1;
            let weight = sign
                * (area / total)
                * (mesh.axes[axis][coords[axis] + 1] - mesh.axes[axis][coords[axis]]);
            weights.push(weight);
            // Preserve initial volume compile followed by surface mass rescale.
            let old = surface.original_mass[id];
            let geometry = weight / old.sqrt() * (old / mesh.mass[id]).sqrt();
            g_geometry.push(geometry);
            g_values.push(geometry as f32);
            u.push(sign * mesh.mass[id].sqrt() / length);
            if !cb[id].is_finite()
                || cb[id] <= 0.
                || (f64::from(cb[id]) - dt * (1. + f64::from(ca[id])) / 2.).abs()
                    > 8. * f64::from(f32::EPSILON) * dt
            {
                return Err(Error::InvalidCoefficient);
            }
        }
        let normalization: f64 = g_values
            .iter()
            .zip(&u)
            .map(|(&g, &x)| f64::from(g) * x)
            .sum();
        if (normalization - 1.).abs() > 2e-6 {
            return Err(Error::InvalidCoefficient);
        }
        let mut metric = 0.;
        for (j, &id) in indices.iter().enumerate() {
            metric += u[j] * (u[j] / f64::from(cb[id]));
        }
        if !metric.is_finite() || metric <= 0. {
            return Err(Error::InvalidCoefficient);
        }
        let mut zero_indices = Vec::new();
        if single_trace {
            for along in limits[axis][0] + 1..limits[axis][1] {
                for transverse in limits[width][0]..limits[width][1] {
                    let mut coords = [0i32; 3];
                    coords[axis] = along as i32;
                    coords[width] = transverse as i32;
                    coords[normal] = limits[normal][0] as i32;
                    let id = mesh
                        .layout
                        .electric_index(width, coords)
                        .ok_or(Error::InvalidIndex)?;
                    if mesh.pec[id] != 0
                        || surface.indices.binary_search(&id).is_ok()
                        || indices.contains(&id)
                    {
                        return Err(Error::Overlap);
                    }
                    if !cb[id].is_finite()
                        || cb[id] <= 0.
                        || (f64::from(cb[id]) - dt * (1. + f64::from(ca[id])) / 2.).abs()
                            > 8. * f64::from(f32::EPSILON) * dt
                    {
                        return Err(Error::InvalidCoefficient);
                    }
                    zero_indices.push(id);
                }
            }
        }
        Ok(Self {
            indices,
            g: g_values,
            g_geometry,
            weights,
            u,
            metric,
            zero_indices,
        })
    }
}

pub struct PhysicalObserver {
    pub offsets: Vec<usize>,
    pub indices: Vec<usize>,
    pub coefficients: Vec<f64>,
    pub magnetic: Vec<bool>,
}

fn closed_touch(a: &[f64; 6], b: &[f64; 6]) -> bool {
    (0..3).all(|axis| a[2 * axis] <= b[2 * axis + 1] && b[2 * axis] <= a[2 * axis + 1])
}
fn strictly_inside(a: &[f64; 6], b: &[f64; 6]) -> bool {
    (0..3).all(|axis| b[2 * axis] < a[2 * axis] && a[2 * axis + 1] < b[2 * axis + 1])
}

impl PhysicalObserver {
    /// Fixed physical points, component ordering and full-support admission.
    /// Component IDs 0..5 mean Ex,Ey,Ez,Hx,Hy,Hz. No field fitting or relocation.
    #[allow(
        clippy::too_many_arguments,
        reason = "Observer admission needs all physical exclusions and the actual CPML coefficient table"
    )]
    pub fn compile(
        mesh: &PhysicalMesh,
        points: &[[f64; 3]],
        components: &[usize],
        materials: &[Material],
        dielectrics: &[Solid],
        conductors: &[Solid],
        port_bounds: &[[f64; 6]],
        port_indices: &[usize],
        layers: [[usize; 2]; 3],
        profiles: &[f64],
    ) -> Result<Self, Error> {
        Self::compile_sampled(
            &MetricSampler::Full(mesh),
            points,
            components,
            materials,
            dielectrics,
            conductors,
            port_bounds,
            port_indices,
            layers,
            profiles,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Observer admission retains all physical exclusions and CPML facts"
    )]
    pub(crate) fn compile_sampled(
        mesh: &MetricSampler<'_>,
        points: &[[f64; 3]],
        components: &[usize],
        materials: &[Material],
        dielectrics: &[Solid],
        conductors: &[Solid],
        port_bounds: &[[f64; 6]],
        port_indices: &[usize],
        layers: [[usize; 2]; 3],
        profiles: &[f64],
    ) -> Result<Self, Error> {
        let axes = mesh.axes();
        let layout = mesh.layout();
        if points.is_empty()
            || points.len() > 8192
            || components.is_empty()
            || components.len() > 6
            || components.iter().any(|&c| c > 5)
            || components
                .iter()
                .enumerate()
                .any(|(i, c)| components[..i].contains(c))
            || points.iter().flatten().any(|x| !x.is_finite())
            || profiles.len() != 3 * layout.profile_rows()
        {
            return Err(Error::Shape);
        }
        let mut physical = [0.; 6];
        for a in 0..3 {
            let n = axes[a].len() - 1;
            if layers[a][0] + layers[a][1] >= n {
                return Err(Error::InvalidGrid);
            }
            physical[2 * a] = axes[a][layers[a][0]];
            physical[2 * a + 1] = axes[a][n - layers[a][1]];
        }
        let mut plan = Self {
            offsets: vec![0],
            indices: Vec::new(),
            coefficients: Vec::new(),
            magnetic: Vec::new(),
        };
        for position in points {
            for &component in components {
                let magnetic = component >= 3;
                let c = component % 3;
                let mut choices: [Vec<(usize, f64)>; 3] = core::array::from_fn(|_| Vec::new());
                for a in 0..3 {
                    let axis = &axes[a];
                    let node = (a == c) == magnetic;
                    let first = usize::from(node && !magnetic);
                    let coords: Vec<_> = if node {
                        axis[first..axis.len() - first].to_vec()
                    } else {
                        axis.windows(2).map(|w| (w[0] + w[1]) / 2.).collect()
                    };
                    let x = position[a];
                    if x < coords[0] || x > coords[coords.len() - 1] {
                        return Err(Error::InvalidIndex);
                    }
                    let i = coords.partition_point(|&v| v <= x) - 1;
                    if coords[i] == x {
                        choices[a].push((first + i, 1.));
                    } else {
                        let low = coords[i];
                        let high = coords[i + 1];
                        let width = high - low;
                        choices[a].push((first + i, (high - x) / width));
                        choices[a].push((first + i + 1, (x - low) / width));
                    }
                }
                let mut support = [
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                ];
                for &(gx, wx) in &choices[0] {
                    for &(gy, wy) in &choices[1] {
                        for &(gz, wz) in &choices[2] {
                            let g = [gx, gy, gz];
                            let grid = g.map(|i| i as i32);
                            let index = if magnetic {
                                layout.magnetic_index(c, grid)
                            } else {
                                layout.electric_index(c, grid)
                            }
                            .ok_or(Error::InvalidIndex)?;
                            let control = mesh.control(index, magnetic);
                            for a in 0..3 {
                                support[2 * a] = support[2 * a].min(control[2 * a]);
                                support[2 * a + 1] = support[2 * a + 1].max(control[2 * a + 1]);
                            }
                            let touched: Vec<_> = dielectrics
                                .iter()
                                .filter(|s| closed_touch(&control, &s.bounds))
                                .collect();
                            if touched.len() > 1
                                || touched
                                    .iter()
                                    .any(|s| !strictly_inside(&control, &s.bounds))
                            {
                                return Err(Error::Overlap);
                            }
                            let (er, mur, sigma) = if let Some(s) = touched.first() {
                                let m = materials.get(s.material).ok_or(Error::InvalidIndex)?;
                                (m.epsilon_r[c], m.mu_r[c], m.sigma_s_m)
                            } else {
                                (1., 1., 0.)
                            };
                            let volume = (control[1] - control[0])
                                * (control[3] - control[2])
                                * (control[5] - control[4]);
                            let scale = if magnetic {
                                let sh = mesh.magnetic(index).ok_or(Error::InvalidIndex)?;
                                if sh <= 0. || (sh.powi(2) * MU0 * mur / volume - 1.).abs() > 1e-12
                                {
                                    return Err(Error::InvalidCoefficient);
                                }
                                sh / volume
                            } else {
                                let electric = mesh.electric(index).ok_or(Error::InvalidIndex)?;
                                let expected_loss = sigma / (EPS0 * er);
                                if electric.pec
                                    || port_indices.contains(&index)
                                    || (electric.loss - expected_loss).abs()
                                        > 1e-12 * expected_loss.abs().max(1.)
                                    || (electric.mass / (EPS0 * er * volume) - 1.).abs() > 1e-12
                                    || (electric.ie * electric.mass.sqrt() - 1.).abs() > 1e-12
                                {
                                    return Err(Error::InvalidCoefficient);
                                }
                                electric.ie
                            };
                            for (a, &node) in g.iter().enumerate() {
                                if a != c {
                                    let row = layout.profile_row(a, node, !magnetic);
                                    if profiles[3 * row..3 * row + 3] != [1., 0., 1.] {
                                        return Err(Error::InvalidCoefficient);
                                    }
                                }
                            }
                            let coefficient = (wx * wy * wz) * scale;
                            if !coefficient.is_finite() || coefficient <= 0. {
                                return Err(Error::InvalidCoefficient);
                            }
                            plan.indices.push(index);
                            plan.coefficients.push(coefficient);
                        }
                    }
                }
                if !strictly_inside(&support, &physical)
                    || conductors.iter().any(|s| closed_touch(&support, &s.bounds))
                    || port_bounds.iter().any(|b| closed_touch(&support, b))
                    || dielectrics.iter().any(|s| {
                        closed_touch(&support, &s.bounds) && !strictly_inside(&support, &s.bounds)
                    })
                {
                    return Err(Error::Overlap);
                }
                plan.offsets.push(plan.indices.len());
                plan.magnetic.push(magnetic);
            }
        }
        Ok(plan)
    }
}

#[cfg(test)]
mod virtual_adjoint_contract;
