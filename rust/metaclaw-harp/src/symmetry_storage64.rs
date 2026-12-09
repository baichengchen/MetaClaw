//! Experimental mirror quotient storage. No execution or source certificate.
//! Implicit u64 addressing retains full-grid coordinates and energy normalization.
use crate::{
    Error,
    field_storage64::FieldStorage64,
    physical::{HeightField, Material},
    tiled_grid::{Bounds64, Field, GlobalYee64},
    yee_transport64::AxisCpml64,
};
fn slot(f: Field) -> usize {
    usize::from(f == Field::Magnetic)
}
fn parity(f: Field, c: usize, a: usize) -> f64 {
    match (f, a) {
        (Field::Electric, 0) => [1., -1., -1.][c],
        (Field::Electric, 1) => [1., -1., 1.][c],
        (Field::Magnetic, 0) => [-1., 1., 1.][c],
        (Field::Magnetic, 1) => [-1., 1., -1.][c],
        _ => 1.,
    }
}
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}
/// Input contract supports only this single isotropic stepped dielectric and
/// pure-x centered electric dipole. Other geometry/source kinds are excluded.
pub struct SymmetryInput<'a> {
    pub axes: &'a [Vec<f64>; 3],
    pub profiles: &'a AxisCpml64,
    pub height: &'a HeightField,
    pub material: &'a Material,
    pub source_position_m: [f64; 3],
    pub moment_x_re_im: [f64; 2],
    pub frequency_hz: f64,
    pub mask_bounds: [[f64; 2]; 3],
}
/// Storage-only plan borrows immutable inputs. It does not certify the source,
/// observer, CFL, material sampling, or physical accuracy. No field allocation.
pub struct SymmetryPlan64<'a> {
    grid: GlobalYee64,
    exact_node_source: bool,
    profiles: &'a AxisCpml64,
    bounds: [[Bounds64; 3]; 2],
    offsets: [[u64; 3]; 2],
    counts: [u64; 2],
    history_offsets: [[[u64; 3]; 3]; 2],
    history_counts: [u64; 2],
    input: SymmetryInput<'a>,
}
#[derive(Clone, Copy, Debug)]
pub struct Representative64 {
    pub index: u64,
    pub sign: f64,
    pub orbit_weight: u64,
    pub point: [u64; 3],
}
#[derive(Clone, Copy, Debug)]
pub struct SymmetryBytes {
    pub fields: u64,
    pub state_metadata: u64,
    pub histories: u64,
    pub borrowed_inputs: u64,
    pub state_generations: u64,
    pub planned_total: u64,
}
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 64. * f64::EPSILON * a.abs().max(b.abs()).max(1e-30)
}
impl<'a> SymmetryPlan64<'a> {
    pub fn new(input: SymmetryInput<'a>) -> Result<Self, Error> {
        Self::build(input, false)
    }
    /// Experimental node-aligned path. Exact native coordinate reflection is
    /// necessary; production source preparation and recurrence validation remain separate.
    pub fn new_exact_node_source(input: SymmetryInput<'a>) -> Result<Self, Error> {
        Self::build(input, true)
    }
    pub(crate) fn exact_node_source(&self) -> bool {
        self.exact_node_source
    }
    fn build(input: SymmetryInput<'a>, exact_node_source: bool) -> Result<Self, Error> {
        let cells = input
            .axes
            .each_ref()
            .map(|a| a.len().saturating_sub(1) as u64);
        let grid = GlobalYee64::new(cells)?;
        if cells[0] % 2 != 0 || cells[1] % 2 != 0 {
            return Err(Error::Shape);
        }
        input.profiles.validate(cells)?;
        if exact_node_source {
            // Match the production prefix-sum coordinate evaluation exactly.
            // O(axis length) proof, no volume state or reflection lookup table.
            let dx = input.axes[0][1] - input.axes[0][0];
            for (a, axis) in input.axes.iter().enumerate() {
                if !dx.is_finite()
                    || dx <= 0.
                    || axis.windows(2).any(|w| w[1] - w[0] != dx)
                    || input.mask_bounds[a]
                        .iter()
                        .any(|v| axis.iter().filter(|x| *x == v).count() != 1)
                {
                    return Err(Error::InvalidGrid);
                }
                if a < 2 {
                    let mut sum = 0.;
                    for i in 0..axis.len() {
                        if sum != i as f64 * dx {
                            return Err(Error::InvalidGrid);
                        }
                        if i + 1 < axis.len() {
                            sum += axis[i + 1] - axis[i];
                        }
                    }
                    let native = |i: usize, half: bool| {
                        let prefix = i as f64 * dx;
                        prefix
                            + if half {
                                (axis[i + 1] - axis[i]) / 2.
                            } else {
                                0.
                            }
                            + axis[0]
                    };
                    for half in [false, true] {
                        let len = axis.len() - usize::from(half);
                        for i in 0..len {
                            let x = native(i, half);
                            let y = native(len - 1 - i, half);
                            let inside =
                                |v| v >= input.mask_bounds[a][0] && v <= input.mask_bounds[a][1];
                            if x != -y || inside(x) != inside(y) {
                                return Err(Error::InvalidGrid);
                            }
                        }
                    }
                }
            }
        }
        for (a, axis) in input.axes.iter().enumerate() {
            if axis.iter().any(|x| !x.is_finite()) || axis.windows(2).any(|w| w[0] >= w[1]) {
                return Err(Error::InvalidGrid);
            }
            if a < 2
                && axis
                    .iter()
                    .zip(axis.iter().rev())
                    .any(|(&x, &y)| !close(x, -y))
            {
                return Err(Error::InvalidGrid);
            }
            let b = input.mask_bounds[a];
            if !b.iter().all(|v| v.is_finite())
                || b[0] >= b[1]
                || b[0] <= axis[0]
                || b[1] >= axis[axis.len() - 1]
            {
                return Err(Error::Shape);
            }
            if a < 2 {
                if !close(b[0], -b[1]) {
                    return Err(Error::Shape);
                }
                // Test both node and midpoint classifiers, exactly as strict mask.
                for half in [false, true] {
                    let len = axis.len() - usize::from(half);
                    for i in 0..len {
                        let position = |j| {
                            if half {
                                0.5 * (axis[j] + axis[j + 1])
                            } else {
                                axis[j]
                            }
                        };
                        // Boundary coincidences are refused: different native coordinate
                        // evaluation order can otherwise change strict membership.
                        if !exact_node_source && [b[0], b[1]].iter().any(|&v| close(position(i), v))
                        {
                            return Err(Error::Shape);
                        }
                        let inside = |x| x >= b[0] && x <= b[1];
                        if inside(position(i)) != inside(position(len - 1 - i)) {
                            return Err(Error::Shape);
                        }
                    }
                }
                for rows in [&input.profiles.electric[a], &input.profiles.magnetic[a]] {
                    if rows.iter().zip(rows.iter().rev()).any(|(x, y)| {
                        (x[1] != 0.) != (y[1] != 0.) || x.iter().zip(y).any(|(&v, &w)| !close(v, w))
                    }) {
                        return Err(Error::InvalidCoefficient);
                    }
                }
            }
        }
        let h = input.height;
        h.validate(h.material.checked_add(1).ok_or(Error::Overflow)?)?;
        let hb = h.bounds();
        if h.material != 0
            || (0..3).any(|a| {
                hb[2 * a] <= input.mask_bounds[a][0] || hb[2 * a + 1] >= input.mask_bounds[a][1]
            })
        {
            return Err(Error::Shape);
        }
        let m = input.material;
        if !m.epsilon_r.iter().all(|v| v.is_finite() && *v >= 1.)
            || m.epsilon_r.iter().any(|v| *v != m.epsilon_r[0])
            || m.mu_r != [1.; 3]
            || !m.sigma_s_m.is_finite()
            || m.sigma_s_m < 0.
        {
            return Err(Error::InvalidCoefficient);
        }
        for a in 0..2 {
            if !h.shape[a].is_multiple_of(2)
                || !close(h.origin_m[a], -0.5 * h.pitch_m[a] * h.shape[a] as f64)
            {
                return Err(Error::Shape);
            }
        }
        for y in 0..h.shape[1] {
            for x in 0..h.shape[0] {
                let v = h.heights_m[y * h.shape[0] + x];
                if v != h.heights_m[y * h.shape[0] + h.shape[0] - 1 - x]
                    || v != h.heights_m[(h.shape[1] - 1 - y) * h.shape[0] + x]
                {
                    return Err(Error::Shape);
                }
            }
        }
        if input.source_position_m.iter().any(|v| !v.is_finite())
            || input.source_position_m[0] != 0.
            || input.source_position_m[1] != 0.
            || input.moment_x_re_im.iter().any(|v| !v.is_finite())
            || input.moment_x_re_im == [0.; 2]
            || !input.frequency_hz.is_finite()
            || input.frequency_hz <= 0.
        {
            return Err(Error::Shape);
        }
        if (0..3).all(|a| {
            input.source_position_m[a] >= input.mask_bounds[a][0]
                && input.source_position_m[a] <= input.mask_bounds[a][1]
        }) {
            return Err(Error::Shape);
        }
        let mut out = Self {
            grid,
            exact_node_source,
            profiles: input.profiles,
            bounds: [[Bounds64 {
                start: [0; 3],
                end: [0; 3],
            }; 3]; 2],
            offsets: [[0; 3]; 2],
            counts: [0; 2],
            history_offsets: [[[0; 3]; 3]; 2],
            history_counts: [0; 2],
            input,
        };
        for f in [Field::Electric, Field::Magnetic] {
            let s = slot(f);
            for c in 0..3 {
                let mut b = grid.bounds(f, c).ok_or(Error::Shape)?;
                for (a, &n) in cells.iter().enumerate().take(2) {
                    let half = if f == Field::Electric { a == c } else { a != c };
                    b.start[a] = n / 2 + u64::from(!half && parity(f, c, a) < 0.);
                }
                out.bounds[s][c] = b;
                out.offsets[s][c] = out.counts[s];
                out.counts[s] = add(out.counts[s], b.count()?)?;
                for a in 0..3 {
                    out.history_offsets[s][c][a] = out.history_counts[s];
                    if a != c {
                        let active = (b.start[a]..b.end[a])
                            .filter(|&q| out.active(f, a, q))
                            .count() as u64;
                        let mut count = active;
                        for k in 0..3 {
                            if k != a {
                                count = count
                                    .checked_mul(b.end[k] - b.start[k])
                                    .ok_or(Error::Overflow)?;
                            }
                        }
                        out.history_counts[s] = add(out.history_counts[s], count)?;
                    }
                }
            }
        }
        Ok(out)
    }
    /// Visit every physical sample through canonical XY orbits, including odd
    /// self-orbits. No full-volume index scan or allocated lookup table.
    pub(crate) fn for_each_orbit_point(
        &self,
        f: Field,
        c: usize,
        mut visit: impl FnMut([u64; 3]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let b = self.grid.bounds(f, c).ok_or(Error::InvalidIndex)?;
        let n = self.grid.cells();
        let half = [
            u64::from((f == Field::Electric) == (c == 0)),
            u64::from((f == Field::Electric) == (c == 1)),
        ];
        for x in b.start[0].max(n[0] / 2)..b.end[0] {
            for y in b.start[1].max(n[1] / 2)..b.end[1] {
                let rx = n[0] - x - half[0];
                let ry = n[1] - y - half[1];
                for z in b.start[2]..b.end[2] {
                    visit([x, y, z])?;
                    if rx != x {
                        visit([rx, y, z])?;
                    }
                    if ry != y {
                        visit([x, ry, z])?;
                        if rx != x {
                            visit([rx, ry, z])?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
    pub fn representative_bounds(&self, field: Field, component: usize) -> Option<Bounds64> {
        self.bounds[slot(field)].get(component).copied()
    }
    pub fn decode(&self, field: Field, index: u64) -> Result<(usize, [u64; 3]), Error> {
        let s = slot(field);
        if index >= self.counts[s] {
            return Err(Error::InvalidIndex);
        }
        let c = if index >= self.offsets[s][2] {
            2
        } else if index >= self.offsets[s][1] {
            1
        } else {
            0
        };
        let b = self.bounds[s][c];
        let d = core::array::from_fn::<_, 3, _>(|a| b.end[a] - b.start[a]);
        let i = index - self.offsets[s][c];
        Ok((
            c,
            [
                b.start[0] + i / d[2] / d[1],
                b.start[1] + i / d[2] % d[1],
                b.start[2] + i % d[2],
            ],
        ))
    }
    pub(crate) fn input(&self) -> &SymmetryInput<'_> {
        &self.input
    }
    pub fn grid(&self) -> GlobalYee64 {
        self.grid
    }
    pub fn count(&self, f: Field) -> u64 {
        self.counts[slot(f)]
    }
    pub fn history_count(&self, f: Field) -> u64 {
        self.history_counts[slot(f)]
    }
    fn active(&self, f: Field, a: usize, q: u64) -> bool {
        let rows = if f == Field::Electric {
            &self.profiles.electric[a]
        } else {
            &self.profiles.magnetic[a]
        };
        rows[q as usize][1] != 0.
    }
    pub fn representative(
        &self,
        f: Field,
        c: usize,
        mut q: [u64; 3],
    ) -> Result<Option<Representative64>, Error> {
        if self.grid.index(f, c, q).is_none() {
            return Err(Error::InvalidIndex);
        }
        let mut sign = 1.;
        let mut weight = 1;
        for (a, v) in q.iter_mut().enumerate().take(2) {
            let half = u64::from(if f == Field::Electric { a == c } else { a != c });
            let n = self.grid.cells()[a];
            let t = v
                .checked_mul(2)
                .and_then(|v| v.checked_add(half))
                .ok_or(Error::Overflow)?;
            if t == n {
                if parity(f, c, a) < 0. {
                    return Ok(None);
                }
            } else {
                weight *= 2;
            }
            if t < n {
                *v = n - *v - half;
                sign *= parity(f, c, a);
            }
        }
        let b = self.bounds[slot(f)][c];
        let d = core::array::from_fn::<_, 3, _>(|a| b.end[a] - b.start[a]);
        let index = self.offsets[slot(f)][c]
            + ((q[0] - b.start[0]) * d[1] + q[1] - b.start[1]) * d[2]
            + q[2]
            - b.start[2];
        Ok(Some(Representative64 {
            index,
            sign,
            orbit_weight: weight,
            point: q,
        }))
    }
    pub(crate) fn history_index(
        &self,
        f: Field,
        c: usize,
        a: usize,
        q: [u64; 3],
    ) -> Result<Option<(u64, f64)>, Error> {
        if a >= 3 || a == c {
            return Err(Error::InvalidIndex);
        }
        let Some(r) = self.representative(f, c, q)? else {
            return Ok(None);
        };
        if !self.active(f, a, r.point[a]) {
            return Ok(None);
        }
        let b = self.bounds[slot(f)][c];
        let mut d = core::array::from_fn::<_, 3, _>(|k| b.end[k] - b.start[k]);
        let mut p = core::array::from_fn::<_, 3, _>(|k| r.point[k] - b.start[k]);
        d[a] = (b.start[a]..b.end[a])
            .filter(|&v| self.active(f, a, v))
            .count() as u64;
        p[a] = (b.start[a]..r.point[a])
            .filter(|&v| self.active(f, a, v))
            .count() as u64;
        Ok(Some((
            self.history_offsets[slot(f)][c][a] + (p[0] * d[1] + p[1]) * d[2] + p[2],
            r.sign,
        )))
    }
    /// Exact logical allocations plus Vec capacities of borrowed inputs. Excludes
    /// allocator bookkeeping, stack, source tables, capture and execution scratch.
    pub fn bytes(&self, segment: u64, generations: u64) -> Result<SymmetryBytes, Error> {
        if generations == 0 {
            return Err(Error::Shape);
        }
        let mut fields = 0;
        let state_metadata = core::mem::size_of::<SymmetryStorage64<'_, '_>>() as u64;
        let mut histories = 0;
        for f in [Field::Electric, Field::Magnetic] {
            fields = add(
                fields,
                FieldStorage64::required_bytes(self.count(f), segment)?,
            )?;
            histories = add(
                histories,
                FieldStorage64::required_bytes(self.history_count(f), segment)?,
            )?;
        }
        let mut borrowed = (core::mem::size_of::<Self>()
            + core::mem::size_of::<AxisCpml64>()
            + core::mem::size_of::<HeightField>()
            + core::mem::size_of::<Material>()
            + core::mem::size_of::<[Vec<f64>; 3]>()) as u64;
        for a in 0..3 {
            borrowed = add(
                borrowed,
                (self.input.axes[a].capacity() as u64)
                    .checked_mul(8)
                    .ok_or(Error::Overflow)?,
            )?;
            for p in [&self.profiles.electric[a], &self.profiles.magnetic[a]] {
                borrowed = add(
                    borrowed,
                    (p.capacity() as u64)
                        .checked_mul(24)
                        .ok_or(Error::Overflow)?,
                )?;
            }
        }
        borrowed = add(
            borrowed,
            (self.input.height.heights_m.capacity() as u64)
                .checked_mul(8)
                .ok_or(Error::Overflow)?,
        )?;
        borrowed = add(
            borrowed,
            (self.input.height.id.capacity() + self.input.material.id.capacity()) as u64,
        )?;
        let total = add(
            add(add(fields, histories)?, state_metadata)?
                .checked_mul(generations)
                .ok_or(Error::Overflow)?,
            borrowed,
        )?;
        Ok(SymmetryBytes {
            fields,
            state_metadata,
            histories,
            borrowed_inputs: borrowed,
            state_generations: generations,
            planned_total: total,
        })
    }
}
/// Separate experimental allocation. No source/observer or propagation token.
pub struct SymmetryStorage64<'p, 'a> {
    plan: &'p SymmetryPlan64<'a>,
    fields: [FieldStorage64; 2],
    history: [FieldStorage64; 2],
}
impl<'p, 'a> SymmetryStorage64<'p, 'a> {
    pub fn zeroed(plan: &'p SymmetryPlan64<'a>, segment: u64, budget: u64) -> Result<Self, Error> {
        let b = plan.bytes(segment, 1)?;
        // Experimental allocation cap is separate from allocation-free planning.
        if b.planned_total > budget || b.planned_total > 256 << 20 {
            return Err(Error::Shape);
        }
        let mut remaining =
            budget.min(256 << 20) - b.borrowed_inputs - core::mem::size_of::<Self>() as u64;
        let mut allocate = |n| {
            let v = FieldStorage64::zeroed(n, segment, remaining)?;
            remaining = remaining
                .checked_sub(v.allocated_bytes())
                .ok_or(Error::Shape)?;
            Ok::<_, Error>(v)
        };
        let fields = [
            allocate(plan.count(Field::Electric))?,
            allocate(plan.count(Field::Magnetic))?,
        ];
        let history = [
            allocate(plan.history_count(Field::Electric))?,
            allocate(plan.history_count(Field::Magnetic))?,
        ];
        Ok(Self {
            plan,
            fields,
            history,
        })
    }
    /// Allocated field/history payload and segment-table capacities only.
    /// Inline storage struct and borrowed plan/input memory are excluded.
    pub fn owned_heap_bytes(&self) -> Result<u64, Error> {
        self.fields
            .iter()
            .chain(&self.history)
            .try_fold(0u64, |n, a| add(n, a.allocated_bytes()))
    }
    pub(crate) fn indexed_field(&self, f: Field, i: u64) -> Result<f64, Error> {
        self.fields[slot(f)].get(i)
    }
    pub(crate) fn indexed_history(&self, f: Field, i: u64) -> Result<f64, Error> {
        self.history[slot(f)].get(i)
    }
    pub(crate) fn set_indexed_field(&mut self, f: Field, i: u64, v: f64) -> Result<(), Error> {
        if !v.is_finite() {
            return Err(Error::NonFinite);
        }
        self.fields[slot(f)].set(i, v)
    }
    pub(crate) fn set_indexed_history(&mut self, f: Field, i: u64, v: f64) -> Result<(), Error> {
        if !v.is_finite() {
            return Err(Error::NonFinite);
        }
        self.history[slot(f)].set(i, v)
    }
    pub fn get(&self, f: Field, c: usize, q: [u64; 3]) -> Result<f64, Error> {
        match self.plan.representative(f, c, q)? {
            Some(r) => Ok(r.sign * self.fields[slot(f)].get(r.index)?),
            None => Ok(0.),
        }
    }
    pub fn set(&mut self, f: Field, c: usize, q: [u64; 3], v: f64) -> Result<(), Error> {
        if !v.is_finite() {
            return Err(Error::NonFinite);
        }
        match self.plan.representative(f, c, q)? {
            Some(r) => self.fields[slot(f)].set(r.index, r.sign * v),
            None if v == 0. => Ok(()),
            None => Err(Error::InvalidCoefficient),
        }
    }
    pub fn history(&self, f: Field, c: usize, a: usize, q: [u64; 3]) -> Result<f64, Error> {
        match self.plan.history_index(f, c, a, q)? {
            Some((i, s)) => Ok(s * self.history[slot(f)].get(i)?),
            None => Ok(0.),
        }
    }
    pub fn set_history(
        &mut self,
        f: Field,
        c: usize,
        a: usize,
        q: [u64; 3],
        v: f64,
    ) -> Result<(), Error> {
        if !v.is_finite() {
            return Err(Error::NonFinite);
        }
        match self.plan.history_index(f, c, a, q)? {
            Some((i, s)) => self.history[slot(f)].set(i, s * v),
            None if v == 0. => Ok(()),
            None => Err(Error::InvalidCoefficient),
        }
    }
}
