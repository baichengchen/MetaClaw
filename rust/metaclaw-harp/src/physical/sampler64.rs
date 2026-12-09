//! Global-coordinate dielectric metrics, without global arrays or legacy i32 Layout.
//! Material sampling only: no propagation, CPML, PEC, or surface-copper admission.
use super::{
    EPS0, ElectricMetric, GEOMETRY_COINCIDENCE_M, HeightField, MU0, Material, PhysicalMesh, Solid,
    interval, valid_bounds,
};
use crate::{
    Error,
    tiled_grid::{Field, GlobalYee64},
};
pub struct PhysicalSampler64<'a> {
    layout: GlobalYee64,
    axes: &'a [Vec<f64>; 3],
    materials: &'a [Material],
    boxes: &'a [Solid],
    heights: &'a [HeightField],
    unit_mu: bool,
}
impl<'a> PhysicalSampler64<'a> {
    /// Conservative material support enclosure, including all declared height pixels.
    pub fn supports_inside(&self, bounds: [[f64; 2]; 3], margin: f64) -> bool {
        if !margin.is_finite()
            || margin < 0.
            || bounds
                .iter()
                .any(|b| !b[0].is_finite() || !b[1].is_finite() || b[0] + margin >= b[1] - margin)
        {
            return false;
        }
        let inside = |b: [f64; 6]| {
            (0..3).all(|a| b[2 * a] > bounds[a][0] + margin && b[2 * a + 1] < bounds[a][1] - margin)
        };
        self.boxes.iter().all(|b| inside(b.bounds))
            && self.heights.iter().all(|h| inside(h.bounds()))
    }
    pub fn axes(&self) -> &[Vec<f64>; 3] {
        self.axes
    }
    /// Conservative sufficient bound for vacuum CFL; magnetic response must be exactly unity.
    /// This deliberately refuses nonunity mu rather than assume overlapping material bounds.
    pub fn vacuum_cfl_is_safe(&self) -> bool {
        self.materials
            .iter()
            .all(|m| m.mu_r == [1.; 3] && m.epsilon_r.iter().all(|v| *v >= 1.))
    }
    pub fn layout(&self) -> GlobalYee64 {
        self.layout
    }
    pub fn new(
        axes: &'a [Vec<f64>; 3],
        materials: &'a [Material],
        boxes: &'a [Solid],
        heights: &'a [HeightField],
        allow_unaligned: bool,
    ) -> Result<Self, Error> {
        if axes.iter().any(|a| {
            a.len() < 3 || a.iter().any(|x| !x.is_finite()) || a.windows(2).any(|w| w[0] >= w[1])
        }) {
            return Err(Error::InvalidGrid);
        }
        if materials.iter().any(|m| {
            m.epsilon_r
                .iter()
                .chain(&m.mu_r)
                .any(|v| !v.is_finite() || *v <= 0.)
                || !m.sigma_s_m.is_finite()
                || m.sigma_s_m < 0.
        }) {
            return Err(Error::InvalidCoefficient);
        }
        for b in boxes {
            if b.material >= materials.len() || !valid_bounds(&b.bounds) {
                return Err(Error::InvalidCoefficient);
            }
            if !allow_unaligned
                && (0..3).any(|a| {
                    (0..2).any(|s| {
                        !axes[a]
                            .iter()
                            .any(|x| (*x - b.bounds[2 * a + s]).abs() <= GEOMETRY_COINCIDENCE_M)
                    })
                })
            {
                return Err(Error::InvalidGrid);
            }
        }
        for h in heights {
            h.validate(materials.len())?;
            if !allow_unaligned && !h.aligned(axes) {
                return Err(Error::InvalidGrid);
            }
        }
        Ok(Self {
            layout: GlobalYee64::new(axes.each_ref().map(|a| (a.len() - 1) as u64))?,
            axes,
            materials,
            boxes,
            heights,
            unit_mu: materials.iter().all(|m| m.mu_r == [1.; 3]),
        })
    }
    pub fn control(&self, field: Field, c: usize, q: [u64; 3]) -> Result<[f64; 6], Error> {
        if self.layout.index(field, c, q).is_none() {
            return Err(Error::InvalidIndex);
        }
        let magnetic = field == Field::Magnetic;
        let mut control = [0.; 6];
        for a in 0..3 {
            let i = usize::try_from(q[a]).map_err(|_| Error::Overflow)?;
            let (lo, hi) = interval(&self.axes[a], (a == c) == magnetic, i);
            control[2 * a] = lo;
            control[2 * a + 1] = hi;
        }
        Ok(control)
    }
    pub fn electric(&self, c: usize, q: [u64; 3]) -> Result<ElectricMetric, Error> {
        let b = self.control(Field::Electric, c, q)?;
        let volume = (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]);
        let mut eps = 1.;
        let mut sigma = 0.;
        for s in self.boxes {
            let f = PhysicalMesh::fraction(&b, &s.bounds, 0.);
            let m = &self.materials[s.material];
            eps += (m.epsilon_r[c] - 1.) * f;
            sigma += m.sigma_s_m * f;
        }
        for h in self.heights {
            let m = &self.materials[h.material];
            h.for_each_fraction(&b, |f| {
                eps += (m.epsilon_r[c] - 1.) * f;
                sigma += m.sigma_s_m * f;
            });
        }
        let mass = EPS0 * eps * volume;
        let loss = sigma / (EPS0 * eps);
        Ok(ElectricMetric {
            mass,
            ie: 1. / mass.sqrt(),
            loss,
            copper_loss: 0.,
            dielectric_loss: loss,
            epsilon: eps,
        })
    }
    pub fn magnetic(&self, c: usize, q: [u64; 3]) -> Result<f64, Error> {
        let b = self.control(Field::Magnetic, c, q)?;
        let volume = (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]);
        if self.unit_mu {
            return Ok((volume / (MU0 * 1.)).sqrt());
        }
        let mut inverse_mu = 1.;
        for s in self.boxes {
            inverse_mu += (1. / self.materials[s.material].mu_r[c] - 1.)
                * PhysicalMesh::fraction(&b, &s.bounds, 0.);
        }
        for h in self.heights {
            let m = &self.materials[h.material];
            h.for_each_fraction(&b, |f| inverse_mu += (1. / m.mu_r[c] - 1.) * f);
        }
        let mu = 1. / inverse_mu;
        Ok((volume / (MU0 * mu)).sqrt())
    }
}
