//! Bounded global-u64 matrix-free discrete-frequency Yee stencil.
//! Exact native CPML transfers; no CSR/dense matrix or full H workspace.
//! Each E output recomputes four H curls from immutable global E (radius two).
//! Serial resident reference only: no distributed halos, Krylov, or convergence claim.
use super::sampler64::PhysicalSampler64;
use crate::{
    Error,
    copper_edit::C64,
    field_storage64::FieldStorage64,
    tiled_grid::{Field, Sample64, TilePlan64},
    yee_transport64::AxisCpml64,
};
pub struct ComplexField64 {
    real: FieldStorage64,
    imag: FieldStorage64,
}
impl ComplexField64 {
    pub fn zeroed(len: u64, segment: u64, budget: u64) -> Result<Self, Error> {
        let need = FieldStorage64::required_bytes(len, segment)?
            .checked_mul(2)
            .ok_or(Error::Overflow)?;
        if need > budget {
            return Err(Error::Shape);
        }
        let real = FieldStorage64::zeroed(len, segment, budget)?;
        let imag = FieldStorage64::zeroed(
            len,
            segment,
            budget
                .checked_sub(real.allocated_bytes())
                .ok_or(Error::Shape)?,
        )?;
        Ok(Self { real, imag })
    }
    pub fn len(&self) -> u64 {
        self.real.len()
    }
    pub fn is_empty(&self) -> bool {
        self.real.is_empty()
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.real.allocated_bytes() + self.imag.allocated_bytes()
    }
    pub fn get(&self, i: u64) -> Result<C64, Error> {
        Ok(C64::new(self.real.get(i)?, self.imag.get(i)?))
    }
    pub fn set(&mut self, i: u64, v: C64) -> Result<(), Error> {
        if !v.re.is_finite() || !v.im.is_finite() {
            return Err(Error::NonFinite);
        }
        self.real.set(i, v.re)?;
        self.imag.set(i, v.im)
    }
}
pub struct GlobalHarmonic64<'a> {
    sampler: PhysicalSampler64<'a>,
    electric: [Vec<C64>; 3],
    magnetic: [Vec<C64>; 3],
    wd: f64,
    cosine: f64,
    scale: f64,
    profile_bytes: u64,
}
impl<'a> GlobalHarmonic64<'a> {
    pub fn profile_allocated_bytes(&self) -> u64 {
        self.profile_bytes
    }
    pub fn new(
        sampler: PhysicalSampler64<'a>,
        profiles: &AxisCpml64,
        dt: f64,
        frequency: f64,
        profile_budget: u64,
    ) -> Result<Self, Error> {
        profiles.validate(sampler.layout().cells())?;
        if !sampler.vacuum_cfl_is_safe()
            || !dt.is_finite()
            || dt <= 0.
            || !frequency.is_finite()
            || frequency <= 0.
        {
            return Err(Error::InvalidClock);
        }
        let inverse2: f64 = sampler
            .axes()
            .iter()
            .map(|a| {
                let d = a
                    .windows(2)
                    .map(|w| w[1] - w[0])
                    .fold(f64::INFINITY, f64::min);
                1. / (d * d)
            })
            .sum();
        if dt * 299792458. * inverse2.sqrt() >= 1. {
            return Err(Error::InvalidClock);
        }
        let omega = std::f64::consts::TAU * frequency;
        let theta = omega * dt;
        if !theta.is_finite() || theta >= std::f64::consts::PI {
            return Err(Error::InvalidClock);
        }
        let rows = profiles
            .electric
            .iter()
            .chain(&profiles.magnetic)
            .try_fold(0u64, |n, a| n.checked_add(a.len() as u64))
            .ok_or(Error::Overflow)?;
        let needed = rows
            .checked_mul(16)
            .and_then(|v| v.checked_add(6 * std::mem::size_of::<Vec<C64>>() as u64))
            .ok_or(Error::Overflow)?;
        if needed > profile_budget {
            return Err(Error::Shape);
        }
        let zinv = C64::from_polar(1., -theta);
        let convert = |p: &Vec<[f64; 3]>| {
            p.iter()
                .map(|v| C64::new(v[0], 0.) + v[1] / (C64::new(1., 0.) - v[2] * zinv))
                .collect::<Vec<_>>()
        };
        let electric = profiles.electric.each_ref().map(convert);
        let magnetic = profiles.magnetic.each_ref().map(convert);
        if electric
            .iter()
            .chain(&magnetic)
            .flatten()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::InvalidCoefficient);
        }
        let profile_bytes = electric
            .iter()
            .chain(&magnetic)
            .map(|v| v.capacity() as u64 * 16)
            .sum::<u64>()
            + 6 * std::mem::size_of::<Vec<C64>>() as u64;
        if profile_bytes > profile_budget {
            return Err(Error::Shape);
        }
        Ok(Self {
            sampler,
            electric,
            magnetic,
            wd: 2. * (theta / 2.).sin() / dt,
            cosine: (theta / 2.).cos(),
            scale: 1. / omega.powi(2),
            profile_bytes,
        })
    }
    /// Exact separable CPML equation scale. WA is transpose-symmetric, not
    /// Hermitian. Any reciprocal adjoint reuse still requires residual checks.
    pub fn row_scale(&self, component: usize, q: [u64; 3]) -> Result<C64, Error> {
        if self
            .sampler
            .layout()
            .index(Field::Electric, component, q)
            .is_none()
        {
            return Err(Error::InvalidIndex);
        }
        let mut w = C64::new(1., 0.);
        for (a, &coordinate) in q.iter().enumerate() {
            let f = if a == component {
                self.magnetic[a][coordinate as usize]
            } else {
                self.electric[a][coordinate as usize]
            };
            if f == C64::new(0., 0.) {
                return Err(Error::InvalidCoefficient);
            }
            w /= f;
        }
        Ok(w)
    }
    fn electric_value(&self, input: &ComplexField64, s: Option<Sample64>) -> Result<C64, Error> {
        match s {
            None => Ok(C64::new(0., 0.)),
            Some(s) => Ok(input.get(s.index)? * self.sampler.electric(s.component, s.point)?.ie),
        }
    }
    fn h_curl(&self, input: &ComplexField64, s: Sample64) -> Result<C64, Error> {
        let g = self.sampler.layout();
        let reads = g
            .curl_sources(Field::Magnetic, s.index)
            .ok_or(Error::InvalidIndex)?;
        let sh = self.sampler.magnetic(s.component, s.point)?;
        let mut sum = C64::new(0., 0.);
        for term in 0..2 {
            let b = (s.component + 1 + term) % 3;
            let k = s.point[b] as usize;
            let dx = self.sampler.axes()[b][k + 1] - self.sampler.axes()[b][k];
            let mut d = (self.electric_value(input, reads[2 * term + 1])?
                - self.electric_value(input, reads[2 * term])?)
                * sh
                / dx;
            if term == 1 {
                d = -d;
            }
            sum += d * self.magnetic[b][k];
        }
        Ok(sum)
    }
    fn h_curl_diagonal(&self, index: u64, s: Sample64) -> Result<C64, Error> {
        let value = |sample: Option<Sample64>| -> Result<C64, Error> {
            match sample {
                Some(v) if v.index == index => Ok(C64::new(
                    self.sampler.electric(v.component, v.point)?.ie,
                    0.,
                )),
                _ => Ok(C64::new(0., 0.)),
            }
        };
        let g = self.sampler.layout();
        let reads = g
            .curl_sources(Field::Magnetic, s.index)
            .ok_or(Error::InvalidIndex)?;
        let sh = self.sampler.magnetic(s.component, s.point)?;
        let mut sum = C64::new(0., 0.);
        for term in 0..2 {
            let b = (s.component + 1 + term) % 3;
            let k = s.point[b] as usize;
            let dx = self.sampler.axes()[b][k + 1] - self.sampler.axes()[b][k];
            let mut d = (value(reads[2 * term + 1])? - value(reads[2 * term])?) * sh / dx;
            if term == 1 {
                d = -d;
            }
            sum += d * self.magnetic[b][k];
        }
        Ok(sum)
    }
    /// Exact matrix-free entry of A, including material loss and discrete CPML.
    /// Samples only the same radius-two stencil as apply; no unit-vector allocation.
    pub fn entry(&self, c: usize, q: [u64; 3], column: u64) -> Result<C64, Error> {
        let g = self.sampler.layout();
        if column >= g.count(Field::Electric) {
            return Err(Error::InvalidIndex);
        }
        let index = g.index(Field::Electric, c, q).ok_or(Error::InvalidIndex)?;
        let metric = self.sampler.electric(c, q)?;
        let reads = g
            .curl_sources(Field::Electric, index)
            .ok_or(Error::InvalidIndex)?;
        let mut sum = C64::new(0., 0.);
        let mut term = 0;
        for a in 0..3 {
            if a == c {
                continue;
            }
            let b = 3 - a - c;
            let k = q[b] as usize;
            let sign = if c == (a + 2) % 3 { 1. } else { -1. };
            let mut values = [C64::new(0., 0.); 2];
            for side in 0..2 {
                if let Some(s) = reads[2 * term + side] {
                    let dx = if side == 0 {
                        self.sampler.axes()[b][k + 1] - self.sampler.axes()[b][k]
                    } else {
                        self.sampler.axes()[b][k] - self.sampler.axes()[b][k - 1]
                    };
                    values[side] = self.h_curl_diagonal(column, s)?
                        * self.sampler.magnetic(s.component, s.point)?
                        / dx;
                }
            }
            sum += (values[1] - values[0]) * metric.ie * sign * self.electric[b][k];
            term += 1;
        }
        let local = C64::new(-self.wd * self.wd, self.wd * self.cosine * metric.loss);
        Ok((sum
            + if column == index {
                local
            } else {
                C64::new(0., 0.)
            })
            * self.scale)
    }
    pub fn diagonal(&self, c: usize, q: [u64; 3]) -> Result<C64, Error> {
        let index = self
            .sampler
            .layout()
            .index(Field::Electric, c, q)
            .ok_or(Error::InvalidIndex)?;
        self.entry(c, q, index)
    }
    /// Fixed interior tensor hat gradient in native energy-normalized coordinates.
    /// Coarse diagnostic only: caller must verify CPML curl compatibility.
    pub fn interior_gradient(
        &self,
        c: usize,
        q: [u64; 3],
        which: [usize; 3],
    ) -> Result<f64, Error> {
        let g = self.sampler.layout();
        if g.index(Field::Electric, c, q).is_none()
            || which.iter().any(|&v| v > 1)
            || g.cells().iter().any(|&n| n < 8)
        {
            return Err(Error::Shape);
        }
        let phi = |node: [u64; 3]| {
            let mut value = 1.;
            for a in 0..3 {
                let axis = &self.sampler.axes()[a];
                let low = axis[2];
                let high = axis[axis.len() - 3];
                let x = axis[node[a] as usize];
                if x <= low || x >= high {
                    return 0.;
                }
                let u = (x - low) / (high - low);
                let center = (which[a] + 1) as f64 / 3.;
                value *= (1. - 3. * (u - center).abs()).max(0.);
            }
            value
        };
        let mut upper = q;
        upper[c] += 1;
        let dx = self.sampler.axes()[c][upper[c] as usize] - self.sampler.axes()[c][q[c] as usize];
        Ok((phi(upper) - phi(q)) / (dx * self.sampler.electric(c, q)?.ie))
    }
    /// Interior vector-valued hat sampled on physical Yee edge centers.
    pub fn interior_vector_hat(
        &self,
        c: usize,
        q: [u64; 3],
        which: [usize; 3],
        direction: usize,
    ) -> Result<f64, Error> {
        let g = self.sampler.layout();
        if g.index(Field::Electric, c, q).is_none()
            || direction > 2
            || which.iter().any(|&v| v > 1)
            || g.cells().iter().any(|&n| n < 8)
        {
            return Err(Error::Shape);
        }
        if c != direction {
            return Ok(0.);
        }
        let mut value = 1.;
        for a in 0..3 {
            let axis = &self.sampler.axes()[a];
            let low = axis[2];
            let high = axis[axis.len() - 3];
            let k = q[a] as usize;
            let x = if a == c {
                (axis[k] + axis[k + 1]) * 0.5
            } else {
                axis[k]
            };
            if x <= low || x >= high {
                return Ok(0.);
            }
            let center = (which[a] + 1) as f64 / 3.;
            value *= (1. - 3. * ((x - low) / (high - low) - center).abs()).max(0.);
        }
        Ok(value / self.sampler.electric(c, q)?.ie)
    }
    /// Recover one normalized magnetic phasor at its own staggered clock.
    /// Forcing is the explicit native magnetic increment conjugated / dt.
    pub fn magnetic_phasor(
        &self,
        input: &ComplexField64,
        index: u64,
        forcing: C64,
    ) -> Result<C64, Error> {
        let g = self.sampler.layout();
        if input.len() != g.count(Field::Electric)
            || !forcing.re.is_finite()
            || !forcing.im.is_finite()
        {
            return Err(Error::Shape);
        }
        let (component, point) = g
            .decode(Field::Magnetic, index)
            .ok_or(Error::InvalidIndex)?;
        let s = Sample64 {
            index,
            component,
            point,
        };
        let result = (forcing - self.h_curl(input, s)?) / C64::new(0., self.wd);
        if result.re.is_finite() && result.im.is_finite() {
            Ok(result)
        } else {
            Err(Error::NonFinite)
        }
    }
    /// Operator-workspace and work-item admission only; excludes borrowed axes,
    /// materials, height geometry, other caller state and allocator overhead.
    /// Stack workspace is conservatively
    /// charged 4096 bytes. Global reads cross tile seams; only global exterior is zero.
    pub fn apply(
        &self,
        tiles: &TilePlan64,
        input: &ComplexField64,
        output: &mut ComplexField64,
        max_live_bytes: u64,
        max_work_items: u64,
    ) -> Result<(), Error> {
        let g = self.sampler.layout();
        let ne = g.count(Field::Electric);
        let bytes = input
            .allocated_bytes()
            .checked_add(output.allocated_bytes())
            .and_then(|v| v.checked_add(self.profile_bytes))
            .and_then(|v| v.checked_add(4096))
            .ok_or(Error::Overflow)?;
        if tiles.grid() != g
            || input.len() != ne
            || output.len() != ne
            || bytes > max_live_bytes
            || ne > max_work_items
        {
            return Err(Error::Shape);
        }
        for tile in 0..tiles.count() {
            for c in 0..3 {
                let owned = tiles
                    .owned(tile, Field::Electric, c)
                    .ok_or(Error::InvalidIndex)?;
                for x in owned.start[0]..owned.end[0] {
                    for y in owned.start[1]..owned.end[1] {
                        for z in owned.start[2]..owned.end[2] {
                            let q = [x, y, z];
                            let index =
                                g.index(Field::Electric, c, q).ok_or(Error::InvalidIndex)?;
                            let metric = self.sampler.electric(c, q)?;
                            let reads = g
                                .curl_sources(Field::Electric, index)
                                .ok_or(Error::InvalidIndex)?;
                            let mut sum = C64::new(0., 0.);
                            let mut term = 0;
                            for a in 0..3 {
                                if a == c {
                                    continue;
                                }
                                let b = 3 - a - c;
                                let k = q[b] as usize;
                                let sign = if c == (a + 2) % 3 { 1. } else { -1. };
                                let mut values = [C64::new(0., 0.); 2];
                                for side in 0..2 {
                                    if let Some(s) = reads[2 * term + side] {
                                        let dx = if side == 0 {
                                            self.sampler.axes()[b][k + 1]
                                                - self.sampler.axes()[b][k]
                                        } else {
                                            self.sampler.axes()[b][k]
                                                - self.sampler.axes()[b][k - 1]
                                        };
                                        values[side] = self.h_curl(input, s)?
                                            * self.sampler.magnetic(s.component, s.point)?
                                            / dx;
                                    }
                                }
                                sum += (values[1] - values[0])
                                    * metric.ie
                                    * sign
                                    * self.electric[b][k];
                                term += 1;
                            }
                            let local =
                                C64::new(-self.wd * self.wd, self.wd * self.cosine * metric.loss);
                            output.set(index, (sum + local * input.get(index)?) * self.scale)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl GlobalHarmonic64<'_> {
    /// Assemble Ce Fh + i wd Fe from explicit sorted normalized staggered
    /// forcing rates, then apply the same omega^-2 equation scaling as apply.
    /// No source synthesis or CSR is performed. Caller binds physical source data.
    pub fn rhs_from_sparse(
        &self,
        fe: &[(u64, C64)],
        fh: &[(u64, C64)],
        rhs: &mut ComplexField64,
        max_bytes: u64,
        max_work_items: u64,
    ) -> Result<(), Error> {
        let g = self.sampler.layout();
        let ne = g.count(Field::Electric);
        let validate = |v: &[(u64, C64)], count: u64| {
            v.iter()
                .all(|(i, z)| *i < count && z.re.is_finite() && z.im.is_finite())
                && v.windows(2).all(|w| w[0].0 < w[1].0)
        };
        let bytes = rhs
            .allocated_bytes()
            .checked_add(self.profile_bytes)
            .and_then(|v| {
                (fe.len() as u64 + fh.len() as u64)
                    .checked_mul(std::mem::size_of::<(u64, C64)>() as u64)
                    .and_then(|s| v.checked_add(s))
            })
            .and_then(|v| v.checked_add(4096))
            .ok_or(Error::Overflow)?;
        if rhs.len() != ne
            || ne > max_work_items
            || bytes > max_bytes
            || !validate(fe, ne)
            || !validate(fh, g.count(Field::Magnetic))
        {
            return Err(Error::Shape);
        }
        let value = |v: &[(u64, C64)], i: u64| {
            v.binary_search_by_key(&i, |p| p.0)
                .map(|k| v[k].1)
                .unwrap_or(C64::new(0., 0.))
        };
        for index in 0..ne {
            let (c, q) = g
                .decode(Field::Electric, index)
                .ok_or(Error::InvalidIndex)?;
            let ie = self.sampler.electric(c, q)?.ie;
            let reads = g
                .curl_sources(Field::Electric, index)
                .ok_or(Error::InvalidIndex)?;
            let mut result = C64::new(0., 0.);
            let mut term = 0;
            for a in 0..3 {
                if a == c {
                    continue;
                }
                let b = 3 - a - c;
                let k = q[b] as usize;
                let sign = if c == (a + 2) % 3 { 1. } else { -1. };
                let mut v = [C64::new(0., 0.); 2];
                for side in 0..2 {
                    if let Some(s) = reads[2 * term + side] {
                        let dx = if side == 0 {
                            self.sampler.axes()[b][k + 1] - self.sampler.axes()[b][k]
                        } else {
                            self.sampler.axes()[b][k] - self.sampler.axes()[b][k - 1]
                        };
                        v[side] =
                            value(fh, s.index) * self.sampler.magnetic(s.component, s.point)? / dx;
                    }
                }
                result += (v[1] - v[0]) * ie * sign * self.electric[b][k];
                term += 1;
            }
            rhs.set(
                index,
                (result + C64::new(0., self.wd) * value(fe, index)) * self.scale,
            )?;
        }
        Ok(())
    }
}
