//! Trilinear SI co-location of staggered Yee samples onto a Huygens box
//! (`near_to_far.YeeSurfaceSampler`).
//!
//! E lives on primal edge centers and H on primal face centers. Each component
//! is interpolated independently to the same face quadrature point; energy
//! coordinates are divided by `sqrt(mass)` before interpolation. Every
//! interpolation support must match the declared homogeneous background and
//! avoid caller-supplied conductor/source/CPML exclusions; material in the
//! physical exterior is audited too (CPML may be excluded from that audit).
//!
//! Native DFTs with actual clocks (E at `(n+1)dt`, H at `(n+1/2)dt`) need no
//! phase correction. [`SampleClock::Electric`] restores an H accumulated on the
//! E clock by `exp(+j omega dt/2)`, which assumes a settled harmonic.
use super::{
    Complex64 as C, Result, cx,
    huygens::{HomogeneousMedium, HuygensBox, SurfaceFields},
    invalid,
    numeric::isclose,
    positive, unsupported,
};
use crate::physical::{EPS0, MU0, PhysicalMesh};
use core::f64::consts::PI;

/// One staggered Yee field in the native state order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LatticeField {
    pub coordinates: Vec<[f64; 3]>,
    pub components: Vec<u8>,
    pub volume: Vec<f64>,
    /// Energy-coordinate mass (`eps V` or `mu V`).
    pub mass: Vec<f64>,
    /// State-to-SI divisor; `sqrt(mass)` unless the mesh stores it directly.
    pub sqrt_mass: Vec<f64>,
    /// Electric conductivity rate; empty for the magnetic field.
    pub loss_rate: Vec<f64>,
}

impl LatticeField {
    pub fn len(&self) -> usize {
        self.coordinates.len()
    }
    pub fn is_empty(&self) -> bool {
        self.coordinates.is_empty()
    }
    fn consistent(&self) -> bool {
        let n = self.len();
        self.components.len() == n
            && self.volume.len() == n
            && self.mass.len() == n
            && self.sqrt_mass.len() == n
            && (self.loss_rate.is_empty() || self.loss_rate.len() == n)
    }
}

/// Staggered Yee coordinates, control volumes and masses of a closed box.
#[derive(Clone, Debug, PartialEq)]
pub struct YeeLattice {
    pub electric: LatticeField,
    pub magnetic: LatticeField,
}

impl YeeLattice {
    /// `mesh.build_mesh(shape, widths, boundary='pec')` geometry for a uniform
    /// medium, shifted by `origin` as the native mesh adapter does.
    pub fn from_widths(
        widths: [&[f64]; 3],
        origin: [f64; 3],
        epsilon_r: f64,
        mu_r: f64,
    ) -> Result<Self> {
        if widths
            .iter()
            .any(|w| w.len() < 2 || w.iter().any(|v| !v.is_finite() || *v <= 0.))
        {
            return invalid("cell width must be finite and positive");
        }
        let epsilon = EPS0 * positive(epsilon_r, "epsilon_r")?;
        let mu = MU0 * positive(mu_r, "mu_r")?;
        let nodes: [Vec<f64>; 3] = core::array::from_fn(|a| {
            let mut out = vec![0.];
            for w in widths[a] {
                let last = *out.last().unwrap_or(&0.);
                out.push(last + w);
            }
            out
        });
        let duals: [Vec<f64>; 3] = core::array::from_fn(|a| {
            let d = widths[a];
            let n = d.len();
            let mut out = vec![d[0] / 2.];
            out.extend((1..n).map(|i| (d[i - 1] + d[i]) / 2.));
            out.push(d[n - 1] / 2.);
            out
        });
        let shape = widths.map(<[f64]>::len);
        let mut electric = LatticeField::default();
        let mut magnetic = LatticeField::default();
        for (field, is_magnetic) in [(&mut electric, false), (&mut magnetic, true)] {
            for c in 0..3 {
                let range = |a: usize| -> core::ops::Range<usize> {
                    match (a == c, is_magnetic) {
                        (true, false) => 0..shape[a],
                        (false, false) => 1..shape[a],
                        (true, true) => 0..shape[a] + 1,
                        (false, true) => 0..shape[a],
                    }
                };
                for i0 in range(0) {
                    for i1 in range(1) {
                        for i2 in range(2) {
                            let g = [i0, i1, i2];
                            let mut xyz = [0.; 3];
                            let mut volume = 1.;
                            for a in 0..3 {
                                let staggered = (a == c) != is_magnetic;
                                let local = if staggered {
                                    nodes[a][g[a]] + widths[a][g[a]] / 2.
                                } else {
                                    nodes[a][g[a]] + 0.
                                };
                                xyz[a] = local + origin[a];
                                let length = if staggered {
                                    widths[a][g[a]]
                                } else {
                                    duals[a][g[a]]
                                };
                                volume = if a == 0 { length } else { volume * length };
                            }
                            let mass = if is_magnetic { mu } else { epsilon } * volume;
                            field.coordinates.push(xyz);
                            field.components.push(c as u8);
                            field.volume.push(volume);
                            field.mass.push(mass);
                            field.sqrt_mass.push(mass.sqrt());
                            if !is_magnetic {
                                field.loss_rate.push(0.);
                            }
                        }
                    }
                }
            }
        }
        Ok(Self { electric, magnetic })
    }

    /// Geometry from the compiled axes with the mesh's own electric masses
    /// and conductivity rates and `sqrt(magnetic mass) = MU0 * sh`, so the
    /// state-to-SI factors equal the closed flux monitor's scales.
    pub fn from_physical(mesh: &PhysicalMesh) -> Result<Self> {
        let widths: [Vec<f64>; 3] =
            core::array::from_fn(|a| mesh.axes[a].windows(2).map(|w| w[1] - w[0]).collect());
        let origin = core::array::from_fn(|a| mesh.axes[a].first().copied().unwrap_or(0.));
        let mut lattice = Self::from_widths(widths.each_ref().map(Vec::as_slice), origin, 1., 1.)?;
        if lattice.electric.len() != mesh.mass.len()
            || lattice.electric.len() != mesh.loss.len()
            || lattice.magnetic.len() != mesh.sh.len()
        {
            return invalid("Yee lattice does not match the physical mesh layout");
        }
        lattice.electric.mass.clone_from(&mesh.mass);
        lattice.electric.sqrt_mass = mesh.mass.iter().map(|m| m.sqrt()).collect();
        lattice.electric.loss_rate.clone_from(&mesh.loss);
        lattice.magnetic.sqrt_mass = mesh.sh.iter().map(|sh| MU0 * sh).collect();
        lattice.magnetic.mass = lattice.magnetic.sqrt_mass.iter().map(|s| s * s).collect();
        Ok(lattice)
    }

    pub fn ne(&self) -> usize {
        self.electric.len()
    }
    pub fn nh(&self) -> usize {
        self.magnetic.len()
    }

    /// States at or beyond the first CPML node plane on any axis.
    pub fn cpml_exclusions(&self, axes: &[Vec<f64>; 3], pml: usize) -> [Vec<bool>; 2] {
        let inside = |xyz: &[f64; 3]| {
            (0..3).any(|a| {
                let axis = &axes[a];
                let (lo, hi) = (pml.min(axis.len() - 1), axis.len().saturating_sub(pml + 1));
                xyz[a] <= axis[lo] || xyz[a] >= axis[hi]
            })
        };
        [
            self.electric.coordinates.iter().map(inside).collect(),
            self.magnetic.coordinates.iter().map(inside).collect(),
        ]
    }

    /// CPML exclusions plus the mesh's PEC electric and excluded magnetic states.
    pub fn physical_exclusions(&self, mesh: &PhysicalMesh, pml: usize) -> Result<[Vec<bool>; 2]> {
        if mesh.pec.len() != self.ne() || mesh.h_excluded.len() != self.nh() {
            return invalid("Yee lattice does not match the physical mesh layout");
        }
        let [mut e, mut h] = self.cpml_exclusions(&mesh.axes, pml);
        e.iter_mut().zip(&mesh.pec).for_each(|(x, p)| *x |= *p != 0);
        h.iter_mut()
            .zip(&mesh.h_excluded)
            .for_each(|(x, p)| *x |= *p != 0);
        Ok([e, h])
    }
}

/// Canonical CSR rows (ascending columns, duplicates summed).
#[derive(Clone, Debug, PartialEq)]
pub struct SparseRows {
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<f64>,
    pub columns: usize,
}

impl SparseRows {
    fn from_rows(rows: Vec<Vec<(usize, f64)>>, columns: usize) -> Self {
        let mut out = Self {
            indptr: vec![0],
            indices: Vec::new(),
            data: Vec::new(),
            columns,
        };
        for mut row in rows {
            row.sort_by_key(|(c, _)| *c);
            let start = out.indices.len();
            for (c, v) in row {
                if out.indices.len() > start && out.indices.last() == Some(&c) {
                    *out.data.last_mut().unwrap_or(&mut 0.) += v;
                } else {
                    out.indices.push(c);
                    out.data.push(v);
                }
            }
            out.indptr.push(out.indices.len());
        }
        out
    }

    pub fn rows(&self) -> usize {
        self.indptr.len() - 1
    }

    /// Sequential row sums of `data[k] * value(k)` starting from zero.
    fn apply(&self, value: impl Fn(usize) -> C) -> Vec<C> {
        (0..self.rows())
            .map(|r| {
                let mut sum = cx::ZERO;
                for k in self.indptr[r]..self.indptr[r + 1] {
                    let x = value(k);
                    sum.re += self.data[k] * x.re;
                    sum.im += self.data[k] * x.im;
                }
                sum
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SampleClock {
    /// E and H DFTs used their own physical clocks.
    Physical,
    /// H was accumulated on the E clock after Direct steps of `dt_s`.
    Electric { dt_s: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhasorConvention {
    /// `exp(+j omega t)`, the native DFT convention.
    PositiveJwt,
    /// An imported `exp(-j omega t)` phasor; it is conjugated first.
    NegativeJwt,
}

/// Monitor binding of a sampler: sorted unique E then H support states with
/// unit scales (raw energy coordinates) and the slot of every CSR entry.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerSupport {
    pub indices: Vec<usize>,
    pub magnetic: Vec<bool>,
    pub scales: Vec<f64>,
    pub electric_count: usize,
    electric_slots: Vec<usize>,
    magnetic_slots: Vec<usize>,
}

impl SamplerSupport {
    pub fn len(&self) -> usize {
        self.indices.len()
    }
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
    /// A Direct executor monitor over this support alone.
    pub fn surface_monitor(&self) -> crate::direct::SurfaceMonitor<'_> {
        crate::direct::SurfaceMonitor {
            indices: &self.indices,
            magnetic: &self.magnetic,
            scales: &self.scales,
        }
    }
}

#[derive(Clone, Debug)]
pub struct YeeSurfaceSampler {
    huygens: HuygensBox,
    medium: HomogeneousMedium,
    electric: SparseRows,
    magnetic: SparseRows,
}

fn interpolation(
    field: &LatticeField,
    magnetic: bool,
    excluded: Option<&[bool]>,
    huygens: &HuygensBox,
    medium: HomogeneousMedium,
) -> Result<SparseRows> {
    let n = field.len();
    if !field.consistent() {
        return invalid("Yee lattice arrays must share the state count");
    }
    let excluded: Vec<bool> = match excluded {
        Some(mask) if mask.len() != n => {
            return invalid("exclusion mask must match Yee state count");
        }
        Some(mask) => mask.to_vec(),
        None => vec![false; n],
    };
    let bounds = huygens.bounds_m();
    let expected = if magnetic {
        MU0 * medium.mu_r()
    } else {
        EPS0 * medium.epsilon_r()
    };
    let material: Vec<bool> = (0..n)
        .map(|i| {
            isclose(field.mass[i] / field.volume[i], expected, 1e-11, 0.)
                && (magnetic || field.loss_rate.get(i).is_none_or(|r| *r == 0.))
        })
        .collect();
    let exterior =
        |xyz: &[f64; 3]| (0..3).any(|a| xyz[a] <= bounds[a][0] || xyz[a] >= bounds[a][1]);
    if (0..n).any(|i| exterior(&field.coordinates[i]) && !excluded[i] && !material[i]) {
        return unsupported("layered/dielectric/lossy physical exterior is unsupported");
    }
    let points = huygens.points_m();
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); 3 * points.len()];
    for c in 0..3u8 {
        let ids: Vec<usize> = (0..n).filter(|&i| field.components[i] == c).collect();
        let axes: [Vec<f64>; 3] = core::array::from_fn(|a| {
            let mut values: Vec<f64> = ids.iter().map(|&i| field.coordinates[i][a]).collect();
            values.sort_by(f64::total_cmp);
            values.dedup_by(|x, y| x == y);
            values
        });
        let shape = axes.each_ref().map(Vec::len);
        if shape[0] * shape[1] * shape[2] != ids.len() {
            return invalid("complete Cartesian component lattice required");
        }
        let position = |axis: &[f64], v: f64| axis.partition_point(|&x| x < v);
        let mut table = vec![usize::MAX; ids.len()];
        for &id in &ids {
            let g: [usize; 3] =
                core::array::from_fn(|a| position(&axes[a], field.coordinates[id][a]));
            table[(g[0] * shape[1] + g[1]) * shape[2] + g[2]] = id;
        }
        let mut lo = vec![[0usize; 3]; points.len()];
        let mut frac = vec![[0f64; 3]; points.len()];
        for a in 0..3 {
            let axis = &axes[a];
            if axis.len() < 2
                || points
                    .iter()
                    .any(|p| p[a] < axis[0] || p[a] > axis[axis.len() - 1])
            {
                return unsupported("surface interpolation leaves the physical Yee lattice");
            }
            for (i, p) in points.iter().enumerate() {
                let index = axis
                    .partition_point(|&x| x <= p[a])
                    .saturating_sub(1)
                    .min(axis.len() - 2);
                lo[i][a] = index;
                frac[i][a] = (p[a] - axis[index]) / (axis[index + 1] - axis[index]);
            }
        }
        for corner in 0..8usize {
            let bit = [corner >> 2 & 1, corner >> 1 & 1, corner & 1];
            let mut entries = Vec::new();
            for i in 0..points.len() {
                let factor = |q: usize| {
                    if bit[q] == 1 {
                        frac[i][q]
                    } else {
                        1. - frac[i][q]
                    }
                };
                let weight = factor(0) * factor(1) * factor(2);
                if weight > 0. {
                    let g: [usize; 3] = core::array::from_fn(|q| lo[i][q] + bit[q]);
                    let id = table[(g[0] * shape[1] + g[1]) * shape[2] + g[2]];
                    entries.push((i, id, weight));
                }
            }
            if entries
                .iter()
                .any(|&(_, id, _)| excluded[id] || !material[id])
            {
                return unsupported(
                    "surface support crosses dielectric/source/conductor/CPML exclusion",
                );
            }
            for (i, id, weight) in entries {
                rows[3 * i + c as usize].push((id, weight / field.sqrt_mass[id]));
            }
        }
    }
    Ok(SparseRows::from_rows(rows, n))
}

impl YeeSurfaceSampler {
    pub fn new(
        lattice: &YeeLattice,
        huygens: HuygensBox,
        medium: HomogeneousMedium,
        excluded_e: Option<&[bool]>,
        excluded_h: Option<&[bool]>,
    ) -> Result<Self> {
        let electric = interpolation(&lattice.electric, false, excluded_e, &huygens, medium)?;
        let magnetic = interpolation(&lattice.magnetic, true, excluded_h, &huygens, medium)?;
        Ok(Self {
            huygens,
            medium,
            electric,
            magnetic,
        })
    }

    pub fn huygens(&self) -> &HuygensBox {
        &self.huygens
    }
    pub fn medium(&self) -> HomogeneousMedium {
        self.medium
    }
    /// Rows `3*point + component`, columns electric energy-coordinate states.
    pub fn electric_matrix(&self) -> &SparseRows {
        &self.electric
    }
    pub fn magnetic_matrix(&self) -> &SparseRows {
        &self.magnetic
    }

    fn operand(
        frequency_hz: f64,
        clock: SampleClock,
        convention: PhasorConvention,
    ) -> Result<impl Fn(C, bool) -> C> {
        positive(frequency_hz, "frequency_hz")?;
        let shift = match clock {
            SampleClock::Physical => None,
            SampleClock::Electric { dt_s } => {
                Some(cx::cis(PI * frequency_hz * positive(dt_s, "dt_s")?))
            }
        };
        Ok(move |value: C, magnetic: bool| {
            let value = match convention {
                PhasorConvention::PositiveJwt => value,
                PhasorConvention::NegativeJwt => cx::conj(value),
            };
            match (magnetic, shift) {
                (true, Some(s)) => cx::mul(value, s),
                _ => value,
            }
        })
    }

    fn assemble(&self, electric: Vec<C>, magnetic: Vec<C>) -> Result<SurfaceFields<'_>> {
        let group = |v: Vec<C>| -> Vec<[C; 3]> { v.as_chunks::<3>().0.to_vec() };
        SurfaceFields::new(&self.huygens, group(electric), group(magnetic), self.medium)
    }

    /// Full energy-coordinate phasor vectors (`sample`).
    pub fn sample(
        &self,
        electric: &[C],
        magnetic: &[C],
        frequency_hz: f64,
        clock: SampleClock,
        convention: PhasorConvention,
    ) -> Result<SurfaceFields<'_>> {
        positive(frequency_hz, "frequency_hz")?;
        if electric.len() != self.electric.columns
            || magnetic.len() != self.magnetic.columns
            || electric.iter().chain(magnetic).any(|z| !cx::finite(*z))
        {
            return invalid("finite energy-coordinate Yee phasor vectors required");
        }
        let op = Self::operand(frequency_hz, clock, convention)?;
        let e = self
            .electric
            .apply(|k| op(electric[self.electric.indices[k]], false));
        let h = self
            .magnetic
            .apply(|k| op(magnetic[self.magnetic.indices[k]], true));
        self.assemble(e, h)
    }

    /// Unique support states to accumulate with unit scales.
    pub fn support(&self) -> SamplerSupport {
        let unique = |m: &SparseRows| {
            let mut v = m.indices.clone();
            v.sort_unstable();
            v.dedup();
            v
        };
        let (e, h) = (unique(&self.electric), unique(&self.magnetic));
        let slot = |set: &[usize], i: usize| set.partition_point(|&x| x < i);
        let electric_slots = self.electric.indices.iter().map(|&i| slot(&e, i)).collect();
        let magnetic_slots = self
            .magnetic
            .indices
            .iter()
            .map(|&i| e.len() + slot(&h, i))
            .collect();
        let mut indices = e.clone();
        indices.extend(&h);
        let mut magnetic = vec![false; e.len()];
        magnetic.extend(vec![true; h.len()]);
        SamplerSupport {
            scales: vec![1.; indices.len()],
            indices,
            magnetic,
            electric_count: e.len(),
            electric_slots,
            magnetic_slots,
        }
    }

    /// Sample frequency `f` from a probe-major monitor DFT (`State::surface_dft`)
    /// whose support section begins at probe `offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_support(
        &self,
        support: &SamplerSupport,
        dft: &[C],
        frequencies: usize,
        f: usize,
        offset: usize,
        frequency_hz: f64,
        clock: SampleClock,
        convention: PhasorConvention,
    ) -> Result<SurfaceFields<'_>> {
        if support.electric_slots.len() != self.electric.indices.len()
            || support.magnetic_slots.len() != self.magnetic.indices.len()
            || f >= frequencies
            || dft.len() < (offset + support.len()) * frequencies
        {
            return invalid("sampler support does not match the monitor spectrum");
        }
        let section = &dft[offset * frequencies..(offset + support.len()) * frequencies];
        if section.iter().any(|z| !cx::finite(*z)) {
            return invalid("finite energy-coordinate Yee phasor vectors required");
        }
        let op = Self::operand(frequency_hz, clock, convention)?;
        let value = |slot: usize| section[slot * frequencies + f];
        let e = self
            .electric
            .apply(|k| op(value(support.electric_slots[k]), false));
        let h = self
            .magnetic
            .apply(|k| op(value(support.magnetic_slots[k]), true));
        self.assemble(e, h)
    }
}
