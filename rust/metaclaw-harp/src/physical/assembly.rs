//! Compact, validated one-dimensional factors for exact host/device assembly.
use super::{
    EPS0, GEOMETRY_COINCIDENCE_M, MU0, Material, PhysicalMesh, Solid, interval, overlap,
    valid_bounds,
};
use crate::{Error, Layout};

/// Electric metrics at one state, in the frozen host arithmetic order.
#[derive(Clone, Copy, Debug)]
pub struct ElectricMetric {
    pub mass: f64,
    pub ie: f64,
    pub loss: f64,
    pub copper_loss: f64,
    pub dielectric_loss: f64,
    pub epsilon: f64,
}

/// No full-grid arrays: three volume factors and three overlap factors per
/// component/box. Offsets use `(component * (boxes + 1) + row) * 3 + axis`,
/// with row zero holding volume factors. Electric scalars are component-major
/// `(epsilon_r - 1, conductivity)` pairs; magnetic scalars are `1 / mu_r - 1`.
/// Public arrays may be inspected or serialized; call [`Self::validate`] after
/// mutating them and before using a native device kernel.
#[derive(Clone, Debug)]
pub struct PhysicalAssemblyPlan {
    pub axes: [Vec<f64>; 3],
    pub layout: Layout,
    pub widths: Vec<f64>,
    pub factors: Vec<f64>,
    pub electric_offsets: Vec<i32>,
    pub magnetic_offsets: Vec<i32>,
    pub electric_scalars: Vec<f64>,
    pub magnetic_scalars: Vec<f64>,
    pub copper_flags: Vec<i32>,
    pub electric_boxes: usize,
    pub magnetic_boxes: usize,
    /// Derived from the factor arrays by [`Self::new`]; [`Self::validate`]
    /// refuses a plan whose factors were changed without rebuilding it.
    electric_support: ElectricSupport,
}

/// Per electric component, one axis and for each position on it the boxes
/// whose overlap factor there is nonzero, in ascending box order. A box left
/// out has an exactly zero volume fraction at that state, so skipping it adds
/// nothing and [`PhysicalAssemblyPlan::electric_at`] keeps its arithmetic
/// bit for bit while its cost follows the local box count, not the scene's.
#[derive(Clone, Debug, Default, PartialEq)]
struct ElectricSupport {
    axis: [usize; 3],
    starts: [Vec<u32>; 3],
    boxes: [Vec<u32>; 3],
}

impl PhysicalAssemblyPlan {
    pub fn new(
        axes: [Vec<f64>; 3],
        materials: &[Material],
        dielectrics: &[Solid],
        conductors: &[Solid],
        allow_unaligned_dielectrics: bool,
    ) -> Result<Self, Error> {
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
        for (k, solid) in dielectrics.iter().chain(conductors).enumerate() {
            if solid.material >= materials.len() || !valid_bounds(&solid.bounds) {
                return Err(Error::InvalidCoefficient);
            }
            if allow_unaligned_dielectrics && k < dielectrics.len() {
                continue;
            }
            for (a, axis) in axes.iter().enumerate() {
                for side in 0..2 {
                    if !axis
                        .iter()
                        .any(|x| (*x - solid.bounds[2 * a + side]).abs() <= GEOMETRY_COINCIDENCE_M)
                    {
                        return Err(Error::InvalidGrid);
                    }
                }
            }
        }
        let layout = Layout::new(axes.each_ref().map(|a| a.len() - 1))?;
        let mut plan = Self {
            widths: axes
                .iter()
                .flat_map(|a| a.windows(2).map(|w| w[1] - w[0]))
                .collect(),
            axes,
            layout,
            factors: Vec::new(),
            electric_offsets: Vec::new(),
            magnetic_offsets: Vec::new(),
            electric_scalars: Vec::new(),
            magnetic_scalars: Vec::new(),
            copper_flags: dielectrics
                .iter()
                .map(|_| 0)
                .chain(conductors.iter().map(|_| 1))
                .collect(),
            electric_boxes: dielectrics.len() + conductors.len(),
            magnetic_boxes: dielectrics.len(),
            electric_support: ElectricSupport::default(),
        };
        for electric in [true, false] {
            for component in 0..3 {
                let dims = layout.dims(electric, component);
                let controls: [Vec<(f64, f64)>; 3] = core::array::from_fn(|a| {
                    (0..dims[a])
                        .map(|q| {
                            interval(
                                &plan.axes[a],
                                (a == component) != electric,
                                q + usize::from(electric && a != component),
                            )
                        })
                        .collect()
                });
                for control in &controls {
                    let offset = plan.stash(control.iter().map(|&(lo, hi)| hi - lo))?;
                    if electric {
                        plan.electric_offsets.push(offset);
                    } else {
                        plan.magnetic_offsets.push(offset);
                    }
                }
                let boxes: Vec<_> = if electric {
                    dielectrics.iter().chain(conductors).collect()
                } else {
                    dielectrics.iter().collect()
                };
                for solid in boxes {
                    for (a, control) in controls.iter().enumerate() {
                        let offset = plan.stash(control.iter().map(|&(lo, hi)| {
                            overlap(lo, hi, solid.bounds[2 * a], solid.bounds[2 * a + 1], 0.)
                                / (hi - lo)
                        }))?;
                        if electric {
                            plan.electric_offsets.push(offset);
                        } else {
                            plan.magnetic_offsets.push(offset);
                        }
                    }
                    let material = &materials[solid.material];
                    if electric {
                        plan.electric_scalars
                            .extend([material.epsilon_r[component] - 1., material.sigma_s_m]);
                    } else {
                        plan.magnetic_scalars
                            .push(1. / material.mu_r[component] - 1.);
                    }
                }
            }
        }
        plan.check_arrays()?;
        plan.electric_support = plan.build_electric_support();
        plan.validate()?;
        Ok(plan)
    }

    /// For each component the axis on which the boxes' supports are smallest
    /// in total. Requires arrays that passed [`Self::check_arrays`].
    fn build_electric_support(&self) -> ElectricSupport {
        let mut support = ElectricSupport::default();
        let rows = self.electric_boxes + 1;
        for component in 0..3 {
            let dims = self.layout.dims(true, component);
            let nonzero = |b: usize, a: usize, q: usize| {
                let offset = self.electric_offsets[(component * rows + b + 1) * 3 + a] as usize;
                self.factors[offset + q] != 0.
            };
            let total = |a: usize| -> usize {
                (0..self.electric_boxes)
                    .map(|b| (0..dims[a]).filter(|&q| nonzero(b, a, q)).count())
                    .sum()
            };
            let axis = (0..3).min_by_key(|&a| total(a)).unwrap_or(0);
            let mut counts = vec![0u32; dims[axis] + 1];
            for b in 0..self.electric_boxes {
                for q in (0..dims[axis]).filter(|&q| nonzero(b, axis, q)) {
                    counts[q + 1] += 1;
                }
            }
            for q in 0..dims[axis] {
                counts[q + 1] += counts[q];
            }
            let mut boxes = vec![0u32; counts[dims[axis]] as usize];
            let mut next = counts.clone();
            // Ascending box order within every position.
            for b in 0..self.electric_boxes {
                for q in (0..dims[axis]).filter(|&q| nonzero(b, axis, q)) {
                    boxes[next[q] as usize] = b as u32;
                    next[q] += 1;
                }
            }
            support.axis[component] = axis;
            support.starts[component] = counts;
            support.boxes[component] = boxes;
        }
        support
    }

    fn stash(&mut self, values: impl Iterator<Item = f64>) -> Result<i32, Error> {
        let offset = i32::try_from(self.factors.len()).map_err(|_| Error::Shape)?;
        self.factors.extend(values);
        i32::try_from(self.factors.len()).map_err(|_| Error::Shape)?;
        Ok(offset)
    }

    /// Validate all sizes, offsets and scalar domains in O(one-dimensional
    /// factors), without allocating or scanning electric/magnetic grids.
    pub fn validate(&self) -> Result<(), Error> {
        self.check_arrays()?;
        if self.build_electric_support() != self.electric_support {
            return Err(Error::Shape);
        }
        Ok(())
    }

    fn check_arrays(&self) -> Result<(), Error> {
        self.layout.validate()?;
        i32::try_from(self.electric_boxes).map_err(|_| Error::Shape)?;
        i32::try_from(self.magnetic_boxes).map_err(|_| Error::Shape)?;
        i32::try_from(self.factors.len()).map_err(|_| Error::Shape)?;
        if self.axes.iter().any(|a| {
            a.len() < 3 || a.iter().any(|x| !x.is_finite()) || a.windows(2).any(|w| w[0] >= w[1])
        }) || Layout::new(self.axes.each_ref().map(|a| a.len() - 1))? != self.layout
        {
            return Err(Error::InvalidGrid);
        }
        let expected_widths = self
            .axes
            .iter()
            .flat_map(|a| a.windows(2).map(|w| w[1] - w[0]));
        if self.widths.len() != self.axes.iter().map(|a| a.len() - 1).sum::<usize>()
            || self
                .widths
                .iter()
                .zip(expected_widths)
                .any(|(&a, b)| !a.is_finite() || a <= 0. || a.to_bits() != b.to_bits())
        {
            return Err(Error::Shape);
        }
        if self.electric_scalars.len() != self.electric_boxes.checked_mul(6).ok_or(Error::Shape)?
            || self.magnetic_scalars.len()
                != self.magnetic_boxes.checked_mul(3).ok_or(Error::Shape)?
            || self.copper_flags.len() != self.electric_boxes
            || self.copper_flags.iter().any(|&v| v != 0 && v != 1)
            || self
                .electric_scalars
                .as_chunks::<2>()
                .0
                .iter()
                .any(|s| !s[0].is_finite() || s[0] <= -1. || !s[1].is_finite() || s[1] < 0.)
            || self
                .magnetic_scalars
                .iter()
                .any(|v| !v.is_finite() || *v <= -1.)
        {
            return Err(Error::InvalidCoefficient);
        }
        for (electric, offsets, boxes) in [
            (true, &self.electric_offsets, self.electric_boxes),
            (false, &self.magnetic_offsets, self.magnetic_boxes),
        ] {
            let rows = boxes.checked_add(1).ok_or(Error::Shape)?;
            if offsets.len() != rows.checked_mul(9).ok_or(Error::Shape)? {
                return Err(Error::Shape);
            }
            for component in 0..3 {
                let dims = self.layout.dims(electric, component);
                for row in 0..rows {
                    for (a, &dim) in dims.iter().enumerate() {
                        let offset = usize::try_from(offsets[(component * rows + row) * 3 + a])
                            .map_err(|_| Error::Shape)?;
                        let end = offset.checked_add(dim).ok_or(Error::Shape)?;
                        let values = self.factors.get(offset..end).ok_or(Error::Shape)?;
                        if values.iter().any(|v| {
                            !v.is_finite()
                                || (row == 0 && *v <= 0.)
                                || (row != 0 && (*v < 0. || *v > 1.))
                        }) {
                            return Err(Error::InvalidCoefficient);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn product(
        &self,
        offsets: &[i32],
        boxes: usize,
        component: usize,
        row: usize,
        q: [usize; 3],
    ) -> Option<f64> {
        let base = (component * (boxes + 1) + row) * 3;
        let at = |a: usize| {
            self.factors
                .get(
                    usize::try_from(*offsets.get(base + a)?)
                        .ok()?
                        .checked_add(q[a])?,
                )
                .copied()
        };
        Some(at(0)? * at(1)? * at(2)?)
    }

    /// Exact sparse electric evaluation; the plan must have passed validation.
    pub fn electric_at(&self, index: usize) -> Option<ElectricMetric> {
        if index >= self.layout.count(true) {
            return None;
        }
        let (component, q) = self.layout.decode(index, true);
        let volume = self.product(&self.electric_offsets, self.electric_boxes, component, 0, q)?;
        let (mut epsilon, mut sigma, mut sigma_copper) = (1., 0., 0.);
        let support = &self.electric_support;
        let position = q[support.axis[component]];
        let starts = &support.starts[component];
        let local = *starts.get(position)? as usize..*starts.get(position + 1)? as usize;
        // Every other box has a zero factor at this state: an exact zero term.
        for &b in support.boxes[component].get(local)? {
            let b = b as usize;
            let fraction = self.product(
                &self.electric_offsets,
                self.electric_boxes,
                component,
                b + 1,
                q,
            )?;
            let scalar = 2 * (component * self.electric_boxes + b);
            epsilon += self.electric_scalars[scalar] * fraction;
            if self.copper_flags[b] != 0 {
                sigma_copper += self.electric_scalars[scalar + 1] * fraction;
            } else {
                sigma += self.electric_scalars[scalar + 1] * fraction;
            }
        }
        let mass = EPS0 * epsilon * volume;
        Some(ElectricMetric {
            mass,
            ie: 1. / mass.sqrt(),
            loss: (sigma + sigma_copper) / (EPS0 * epsilon),
            copper_loss: sigma_copper / (EPS0 * epsilon),
            dielectric_loss: sigma / (EPS0 * epsilon),
            epsilon,
        })
    }

    /// Exact sparse magnetic evaluation, returning `(sh, relative_mu)`.
    pub fn magnetic_at(&self, index: usize) -> Option<(f64, f64)> {
        if index >= self.layout.count(false) {
            return None;
        }
        let (component, q) = self.layout.decode(index, false);
        let volume = self.product(&self.magnetic_offsets, self.magnetic_boxes, component, 0, q)?;
        let mut inverse_mu = 1.;
        for b in 0..self.magnetic_boxes {
            let scalar = self.magnetic_scalars[component * self.magnetic_boxes + b];
            // A non-magnetic box (mu_r = 1) contributes an exact zero term.
            if scalar == 0. {
                continue;
            }
            inverse_mu += scalar
                * self.product(
                    &self.magnetic_offsets,
                    self.magnetic_boxes,
                    component,
                    b + 1,
                    q,
                )?;
        }
        let mu = 1. / inverse_mu;
        Some(((volume / (MU0 * mu)).sqrt(), mu))
    }

    /// Hodge's pointwise permittivity, including its single negative-index
    /// wrap and mass/division arithmetic, rather than a simplified epsilon.
    pub fn eps_relative(&self, component: usize, raw: [i64; 3]) -> Option<f64> {
        if component >= 3 {
            return None;
        }
        let dims = self.layout.dims(true, component);
        let mut q = [0; 3];
        for a in 0..3 {
            let value = if raw[a] < 0 {
                raw[a] + dims[a] as i64
            } else {
                raw[a]
            };
            if value < 0 || value >= dims[a] as i64 {
                return None;
            }
            q[a] = value as usize;
        }
        let index = self.layout.offset(true, component) + (q[0] * dims[1] + q[1]) * dims[2] + q[2];
        let volume = self.product(&self.electric_offsets, self.electric_boxes, component, 0, q)?;
        Some(self.electric_at(index)?.mass / (EPS0 * volume))
    }

    /// Nonzero-loss states in native order, found from the Cartesian support
    /// of nonzero-conductivity box factors. This allocates only candidate and
    /// final loss supports, never a full-grid metric or boolean mask.
    pub fn nonzero_loss_indices(&self) -> Result<Vec<usize>, Error> {
        self.validate()?;
        let mut candidates = Vec::new();
        for component in 0..3 {
            let dims = self.layout.dims(true, component);
            for b in 0..self.electric_boxes {
                if self.electric_scalars[2 * (component * self.electric_boxes + b) + 1] == 0. {
                    continue;
                }
                let base = (component * (self.electric_boxes + 1) + b + 1) * 3;
                let choices: [Vec<usize>; 3] = core::array::from_fn(|a| {
                    let offset = self.electric_offsets[base + a] as usize;
                    (0..dims[a])
                        .filter(|&q| self.factors[offset + q] != 0.)
                        .collect()
                });
                for &x in &choices[0] {
                    for &y in &choices[1] {
                        for &z in &choices[2] {
                            candidates.push(
                                self.layout.offset(true, component)
                                    + (x * dims[1] + y) * dims[2]
                                    + z,
                            );
                        }
                    }
                }
            }
        }
        candidates.sort_unstable();
        candidates.dedup();
        candidates.retain(|&index| {
            self.electric_at(index)
                .is_some_and(|value| value.loss != 0.)
        });
        Ok(candidates)
    }

    /// Dielectric conductivity at the given electric states, split by a caller
    /// group per box: `out[group][slot] = sum over the group's non-copper boxes
    /// of sigma * volume fraction`, the same terms [`Self::electric_at`] adds
    /// into its dielectric conductivity. `indices` must be strictly ascending;
    /// `groups` has one entry per electric box (`None` leaves a box out).
    /// Work is proportional to the lossy boxes' own supports, not to
    /// `indices.len() * boxes`.
    pub fn dielectric_sigma_by_group(
        &self,
        indices: &[usize],
        groups: &[Option<usize>],
        group_count: usize,
    ) -> Result<Vec<Vec<f64>>, Error> {
        if groups.len() != self.electric_boxes
            || groups.iter().flatten().any(|&g| g >= group_count)
            || indices.windows(2).any(|w| w[0] >= w[1])
            || indices.last().is_some_and(|&i| i >= self.layout.count(true))
        {
            return Err(Error::Shape);
        }
        let mut out = vec![vec![0.; indices.len()]; group_count];
        for component in 0..3 {
            let dims = self.layout.dims(true, component);
            let start = self.layout.offset(true, component);
            for (b, group) in groups.iter().enumerate() {
                let sigma = self.electric_scalars[2 * (component * self.electric_boxes + b) + 1];
                let Some(group) = *group else { continue };
                if sigma == 0. || self.copper_flags[b] != 0 {
                    continue;
                }
                let base = (component * (self.electric_boxes + 1) + b + 1) * 3;
                let support: [Vec<(usize, f64)>; 3] = core::array::from_fn(|a| {
                    let offset = self.electric_offsets[base + a] as usize;
                    (0..dims[a])
                        .map(|q| (q, self.factors[offset + q]))
                        .filter(|(_, f)| *f != 0.)
                        .collect()
                });
                for &(x, fx) in &support[0] {
                    for &(y, fy) in &support[1] {
                        for &(z, fz) in &support[2] {
                            let index = start + (x * dims[1] + y) * dims[2] + z;
                            if let Ok(slot) = indices.binary_search(&index) {
                                out[group][slot] += sigma * (fx * fy * fz);
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Material CFL from the two exact minima reduced by the device assembler.
    pub fn cfl_limit(&self, minimum_epsilon: f64, minimum_mu: f64) -> f64 {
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
        (minimum_epsilon * minimum_mu).sqrt()
            / ((1. / (EPS0 * MU0).sqrt()) * inv_squared_sum.sqrt())
    }

    /// Diagnostic/host assembly of the same compact plan. Ordinary CPU scene
    /// preparation remains an independent reference implementation.
    pub fn assemble(&self) -> Result<PhysicalMesh, Error> {
        self.validate()?;
        let ne = self.layout.count(true);
        let nh = self.layout.count(false);
        let mut mesh = PhysicalMesh {
            axes: self.axes.clone(),
            layout: self.layout,
            widths: self.widths.clone(),
            mass: vec![0.; ne],
            ie: vec![0.; ne],
            loss: vec![0.; ne],
            copper_loss: vec![0.; ne],
            dielectric_loss: vec![0.; ne],
            sh: vec![0.; nh],
            pec: vec![0; ne],
            h_excluded: vec![0; nh],
            minimum_epsilon: f64::INFINITY,
            minimum_mu: f64::INFINITY,
        };
        for index in 0..ne {
            let value = self.electric_at(index).ok_or(Error::Shape)?;
            mesh.mass[index] = value.mass;
            mesh.ie[index] = value.ie;
            mesh.loss[index] = value.loss;
            mesh.copper_loss[index] = value.copper_loss;
            mesh.dielectric_loss[index] = value.dielectric_loss;
            mesh.minimum_epsilon = mesh.minimum_epsilon.min(value.epsilon);
        }
        for index in 0..nh {
            let (sh, mu) = self.magnetic_at(index).ok_or(Error::Shape)?;
            mesh.sh[index] = sh;
            mesh.minimum_mu = mesh.minimum_mu.min(mu);
        }
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The local-box index must not change one bit of the electric metrics:
    /// compare against the plain loop over every box, written out here.
    #[test]
    fn local_box_index_is_bit_identical_to_the_loop_over_every_box() {
        let axes = [
            vec![0., 0.001, 0.0027, 0.0048, 0.009, 0.011],
            vec![0., 0.0012, 0.0029, 0.005, 0.01, 0.012],
            vec![0., 0.0009, 0.0023, 0.0046, 0.008, 0.0095],
        ];
        let material = |id: &str, epsilon_r: f64, sigma_s_m: f64| Material {
            id: id.into(),
            epsilon_r: [epsilon_r, epsilon_r + 0.3, epsilon_r + 0.7],
            mu_r: [1.; 3],
            sigma_s_m,
        };
        let materials = [
            material("a", 39.2, 1.8),
            material("b", 25.7, 1.32),
            material("c", 2., 0.),
            material("metal", 1., 5.8e7),
        ];
        let solid = |id: &str, material: usize, bounds: [f64; 6]| Solid { id: id.into(), material, bounds };
        // Touching, separated and unaligned boxes, long in different directions.
        let dielectrics = [
            solid("a0", 0, [0.001, 0.0048, 0.0012, 0.0029, 0.0009, 0.0023]),
            solid("a1", 0, [0.001, 0.0027, 0.0029, 0.01, 0.0009, 0.0023]),
            solid("b0", 1, [0.0027, 0.009, 0.0029, 0.005, 0.0009, 0.008]),
            solid("c0", 2, [0.00113, 0.0048, 0.0012, 0.0029, 0.0023, 0.0041]),
        ];
        let conductors = [solid("m", 3, [0.0048, 0.009, 0.005, 0.01, 0.0046, 0.008])];
        let plan = PhysicalAssemblyPlan::new(axes, &materials, &dielectrics, &conductors, true).unwrap();
        let mut lossy = 0;
        for index in 0..plan.layout.count(true) {
            let (component, q) = plan.layout.decode(index, true);
            let volume = plan.product(&plan.electric_offsets, plan.electric_boxes, component, 0, q).unwrap();
            let (mut epsilon, mut sigma, mut sigma_copper) = (1., 0., 0.);
            for b in 0..plan.electric_boxes {
                let fraction = plan.product(&plan.electric_offsets, plan.electric_boxes, component, b + 1, q).unwrap();
                let scalar = 2 * (component * plan.electric_boxes + b);
                epsilon += plan.electric_scalars[scalar] * fraction;
                if plan.copper_flags[b] != 0 {
                    sigma_copper += plan.electric_scalars[scalar + 1] * fraction;
                } else {
                    sigma += plan.electric_scalars[scalar + 1] * fraction;
                }
            }
            let mass = EPS0 * epsilon * volume;
            let expected = [mass, 1. / mass.sqrt(), (sigma + sigma_copper) / (EPS0 * epsilon),
                sigma_copper / (EPS0 * epsilon), sigma / (EPS0 * epsilon), epsilon];
            let value = plan.electric_at(index).unwrap();
            let actual = [value.mass, value.ie, value.loss, value.copper_loss, value.dielectric_loss, value.epsilon];
            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits), "state {index}");
            lossy += usize::from(value.loss != 0.);
        }
        assert!(lossy > 0);
        // The split by group adds the same terms the dielectric conductivity is made of.
        let indices = plan.nonzero_loss_indices().unwrap();
        assert_eq!(indices.len(), lossy);
        let groups = [Some(0), Some(0), Some(1), Some(2), None];
        let split = plan.dielectric_sigma_by_group(&indices, &groups, 3).unwrap();
        for (slot, &index) in indices.iter().enumerate() {
            let value = plan.electric_at(index).unwrap();
            let sigma = value.dielectric_loss * (EPS0 * value.epsilon);
            let sum: f64 = split.iter().map(|row| row[slot]).sum();
            assert!((sum - sigma).abs() <= 4. * f64::EPSILON * sigma.abs(), "state {index}");
            assert_eq!(split[2][slot], 0.);
        }
        assert!(plan.dielectric_sigma_by_group(&indices, &groups[..4], 3).is_err());
        // A factor changed behind the index is refused, not silently used.
        let mut stale = plan.clone();
        let row = (plan.electric_boxes + 1) * 3 * 0 + 3; // component 0, box 0, axis 0
        let offset = stale.electric_offsets[row] as usize;
        let zero = (0..stale.layout.dims(true, 0)[0]).find(|&q| stale.factors[offset + q] == 0.).unwrap();
        stale.factors[offset + zero] = 0.5;
        assert!(stale.validate().is_err());
    }

    #[test]
    fn compact_plan_matches_independent_full_grid_arithmetic() {
        let axes = [
            vec![0., 0.001, 0.0027, 0.0048, 0.009],
            vec![0., 0.0012, 0.0029, 0.005, 0.01],
            vec![0., 0.0009, 0.0023, 0.0046, 0.008],
        ];
        let materials = [
            Material {
                id: "anisotropic".into(),
                epsilon_r: [2.3, 4.1, 1.7],
                mu_r: [1.2, 0.9, 2.1],
                sigma_s_m: 0.03,
            },
            Material {
                id: "metal".into(),
                epsilon_r: [1.; 3],
                mu_r: [1.; 3],
                sigma_s_m: 5.8e7,
            },
        ];
        for unaligned in [false, true] {
            let shift = if unaligned { 0.00013 } else { 0. };
            let dielectrics = [Solid {
                id: "box".into(),
                material: 0,
                bounds: [0.001 + shift, 0.0048, 0.0012, 0.005, 0.0009, 0.0046],
            }];
            let conductors = [Solid {
                id: "copper".into(),
                material: 1,
                bounds: [0.0027, 0.0048, 0.0029, 0.005, 0.0023, 0.0046],
            }];
            let reference = PhysicalMesh::compile_with(
                axes.clone(),
                &materials,
                &dielectrics,
                &conductors,
                unaligned,
            )
            .unwrap();
            let plan = PhysicalAssemblyPlan::new(
                axes.clone(),
                &materials,
                &dielectrics,
                &conductors,
                unaligned,
            )
            .unwrap();
            let actual = plan.assemble().unwrap();
            assert_eq!(
                plan.nonzero_loss_indices().unwrap(),
                reference
                    .loss
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| (v != 0.).then_some(i))
                    .collect::<Vec<_>>()
            );
            for (a, b) in [
                (&actual.mass, &reference.mass),
                (&actual.ie, &reference.ie),
                (&actual.sh, &reference.sh),
                (&actual.loss, &reference.loss),
                (&actual.copper_loss, &reference.copper_loss),
                (&actual.dielectric_loss, &reference.dielectric_loss),
            ] {
                assert_eq!(
                    a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
            assert_eq!(
                actual.minimum_epsilon.to_bits(),
                reference.minimum_epsilon.to_bits()
            );
            assert_eq!(actual.minimum_mu.to_bits(), reference.minimum_mu.to_bits());
            assert_eq!(
                plan.cfl_limit(actual.minimum_epsilon, actual.minimum_mu)
                    .to_bits(),
                reference.cfl_limit().to_bits()
            );
            let mut malformed = plan.clone();
            malformed.electric_offsets[0] = -1;
            assert!(malformed.validate().is_err());
            let mut malformed = plan.clone();
            malformed.factors[0] = f64::NAN;
            assert!(malformed.validate().is_err());
        }
    }
}
