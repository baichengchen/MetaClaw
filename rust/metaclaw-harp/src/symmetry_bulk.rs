//! Experimental shared native-kernel tile scratch for a mirror quotient.
//! Global coefficients and physical CPML are sampled without artificial tile boundaries.
use crate::{
    Error, Layout,
    float64::{Coefficients, update_e_cell, update_h_cell},
    physical::sampler64::PhysicalSampler64,
    symmetry_storage64::{SymmetryPlan64, SymmetryStorage64},
    tiled_grid::{Bounds64, Field, GlobalYee64},
};
struct Owned {
    representative: u64,
    local: usize,
    history: [Option<u64>; 2],
}
pub(crate) struct BulkTiles {
    extent: usize,
    layout: Layout,
    local: GlobalYee64,
    widths: Vec<f64>,
    profiles: Vec<f64>,
    ie: Vec<f64>,
    sh: Vec<f64>,
    ca: Vec<f64>,
    cb: Vec<f64>,
    pec: Vec<u8>,
    e: Vec<f64>,
    h: Vec<f64>,
    owned: Vec<Owned>,
}
fn zeros(n: usize) -> Result<Vec<f64>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Shape)?;
    v.resize(n, 0.);
    Ok(v)
}
impl BulkTiles {
    pub(crate) fn planned(extent: usize) -> Result<u64, Error> {
        if !(2..=8).contains(&extent) {
            return Err(Error::Shape);
        }
        let l = Layout::new([extent + 2; 3])?;
        Ok(l.count(true) as u64 * 33
            + l.count(false) as u64 * 16
            + ((extent + 2) * 3 + 3 * l.profile_rows()) as u64 * 8
            + 3 * (extent as u64 + 1).pow(3) * core::mem::size_of::<Owned>() as u64)
    }
    pub(crate) fn new(extent: usize, budget: u64) -> Result<Self, Error> {
        if Self::planned(extent)? > budget.min(4 << 20) {
            return Err(Error::Shape);
        }
        let layout = Layout::new([extent + 2; 3])?;
        let local = GlobalYee64::new([extent as u64 + 2; 3])?;
        let ne = layout.count(true);
        let nh = layout.count(false);
        let mut pec = Vec::new();
        pec.try_reserve_exact(ne).map_err(|_| Error::Shape)?;
        pec.resize(ne, 0);
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(3 * (extent + 1).pow(3))
            .map_err(|_| Error::Shape)?;
        let out = Self {
            extent,
            layout,
            local,
            widths: zeros((extent + 2) * 3)?,
            profiles: zeros(3 * layout.profile_rows())?,
            ie: zeros(ne)?,
            sh: zeros(nh)?,
            ca: zeros(ne)?,
            cb: zeros(ne)?,
            pec,
            e: zeros(ne)?,
            h: zeros(nh)?,
            owned,
        };
        if out.heap_bytes()? > budget.min(4 << 20) {
            return Err(Error::Shape);
        }
        Ok(out)
    }
    pub(crate) fn heap_bytes(&self) -> Result<u64, Error> {
        let mut n = self.pec.capacity() as u64
            + self.owned.capacity() as u64 * core::mem::size_of::<Owned>() as u64;
        for v in [
            &self.widths,
            &self.profiles,
            &self.ie,
            &self.sh,
            &self.ca,
            &self.cb,
            &self.e,
            &self.h,
        ] {
            n = n
                .checked_add(v.capacity() as u64 * 8)
                .ok_or(Error::Overflow)?;
        }
        Ok(n)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn half_step(
        &mut self,
        plan: &SymmetryPlan64<'_>,
        sampler: &PhysicalSampler64<'_>,
        f: Field,
        dt: f64,
        state: &mut SymmetryStorage64<'_, '_>,
        mut after: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let n = plan.grid().cells();
        for x in (n[0] / 2..n[0]).step_by(self.extent) {
            for y in (n[1] / 2..n[1]).step_by(self.extent) {
                for z in (0..n[2]).step_by(self.extent) {
                    let primary = Bounds64 {
                        start: [x, y, z],
                        end: [
                            (x + self.extent as u64).min(n[0]),
                            (y + self.extent as u64).min(n[1]),
                            (z + self.extent as u64).min(n[2]),
                        ],
                    };
                    let origin = primary.start.map(|q| q as i64 - 1);
                    // Fixed local scratch includes one-cell halos and harmless padded final tiles.
                    for a in 0..3 {
                        let axis = &sampler.axes()[a];
                        let offset = self.layout.v[28 + a] as usize;
                        for q in 0..self.extent + 2 {
                            let g = (origin[a] + q as i64).clamp(0, n[a] as i64 - 1) as usize;
                            self.widths[offset + q] = axis[g + 1] - axis[g];
                        }
                        for electric in [true, false] {
                            let count = self.extent + 2 + usize::from(electric);
                            for q in 0..count {
                                let g = origin[a] + q as i64;
                                let rows = if electric {
                                    &plan.input().profiles.electric[a]
                                } else {
                                    &plan.input().profiles.magnetic[a]
                                };
                                let p = if g >= 0 && (g as usize) < rows.len() {
                                    rows[g as usize]
                                } else {
                                    [1., 0., 0.]
                                };
                                let row = self.layout.profile_row(a, q, electric);
                                self.profiles[3 * row..3 * row + 3].copy_from_slice(&p);
                            }
                        }
                    }
                    // Each physical coefficient and opposite-field sample is staged once per tile.
                    for field in [Field::Electric, Field::Magnetic] {
                        for i in 0..self.local.count(field) {
                            let (c, q) = self.local.decode(field, i).ok_or(Error::InvalidIndex)?;
                            let signed =
                                core::array::from_fn::<_, 3, _>(|a| origin[a] + q[a] as i64);
                            let valid = signed.iter().all(|&v| v >= 0);
                            let g = signed.map(|v| v.max(0) as u64);
                            let valid = valid && plan.grid().index(field, c, g).is_some();
                            let i = i as usize;
                            if field == Field::Electric {
                                if valid {
                                    let m = sampler.electric(c, g)?;
                                    self.ie[i] = m.ie;
                                    self.ca[i] =
                                        (1. - 0.5 * dt * m.loss) / (1. + 0.5 * dt * m.loss);
                                    self.cb[i] = dt / (1. + 0.5 * dt * m.loss);
                                    self.e[i] = if f == Field::Magnetic {
                                        state.get(field, c, g)?
                                    } else {
                                        0.
                                    };
                                } else {
                                    self.ie[i] = 1.;
                                    self.ca[i] = 1.;
                                    self.cb[i] = dt;
                                    self.e[i] = 0.;
                                }
                            } else if valid {
                                self.sh[i] = sampler.magnetic(c, g)?;
                                self.h[i] = if f == Field::Electric {
                                    state.get(field, c, g)?
                                } else {
                                    0.
                                };
                            } else {
                                self.sh[i] = 1.;
                                self.h[i] = 0.;
                            }
                        }
                    }
                    self.owned.clear();
                    for (c, &size) in n.iter().enumerate() {
                        let mut b = primary;
                        if f == Field::Magnetic && b.end[c] == size {
                            b.end[c] += 1;
                        }
                        let valid = plan
                            .representative_bounds(f, c)
                            .ok_or(Error::InvalidIndex)?;
                        b.start = core::array::from_fn(|a| b.start[a].max(valid.start[a]));
                        b.end =
                            core::array::from_fn(|a| b.end[a].min(valid.end[a]).max(b.start[a]));
                        for gx in b.start[0]..b.end[0] {
                            for gy in b.start[1]..b.end[1] {
                                for gz in b.start[2]..b.end[2] {
                                    let q = [gx, gy, gz];
                                    let r =
                                        plan.representative(f, c, q)?.ok_or(Error::InvalidIndex)?;
                                    if r.sign != 1. {
                                        return Err(Error::Shape);
                                    }
                                    let lq =
                                        core::array::from_fn(|a| (q[a] as i64 - origin[a]) as u64);
                                    let local =
                                        self.local.index(f, c, lq).ok_or(Error::InvalidIndex)?
                                            as usize;
                                    let mut history = [None; 2];
                                    for (t, h) in history.iter_mut().enumerate() {
                                        let a = if f == Field::Magnetic {
                                            (c + 1 + t) % 3
                                        } else {
                                            3 - (0..3).filter(|&a| a != c).nth(t).unwrap() - c
                                        };
                                        if let Some((i, s)) = plan.history_index(f, c, a, q)? {
                                            if s != 1. {
                                                return Err(Error::Shape);
                                            }
                                            *h = Some(i);
                                        }
                                    }
                                    if self.owned.len() >= self.owned.capacity() {
                                        return Err(Error::Shape);
                                    }
                                    self.owned.push(Owned {
                                        representative: r.index,
                                        local,
                                        history,
                                    });
                                }
                            }
                        }
                    }
                    let coeff = Coefficients {
                        widths: &self.widths,
                        profiles: &self.profiles,
                        ie: &self.ie,
                        sh: &self.sh,
                        ca: &self.ca,
                        cb: &self.cb,
                        pec: &self.pec,
                    };
                    for owned in &self.owned {
                        let mut history = [0.; 2];
                        for (t, i) in owned.history.iter().enumerate() {
                            if let Some(i) = i {
                                history[t] = state.indexed_history(f, *i)?;
                            }
                        }
                        let old = state.indexed_field(f, owned.representative)?;
                        let out = if f == Field::Electric {
                            update_e_cell(owned.local, &self.layout, &coeff, &self.h, old, history)
                        } else {
                            update_h_cell(
                                owned.local,
                                &self.layout,
                                dt,
                                &coeff,
                                &self.e,
                                old,
                                history,
                            )
                        };
                        if !out.value.is_finite() || out.history.iter().any(|v| !v.is_finite()) {
                            return Err(Error::NonFinite);
                        }
                        for (t, i) in owned.history.iter().enumerate() {
                            if let Some(i) = i {
                                state.set_indexed_history(f, *i, out.history[t])?;
                            } else if out.history[t] != 0. {
                                return Err(Error::InvalidCoefficient);
                            }
                        }
                        state.set_indexed_field(f, owned.representative, out.value)?;
                        after()?;
                    }
                }
            }
        }
        Ok(())
    }
}
