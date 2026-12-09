use crate::{Error, Layout};

/// Borrowed immutable coefficients. Validate once before entering a time loop.
#[derive(Clone, Copy)]
pub struct YeeCoefficients<'a> {
    pub widths: &'a [f32],
    pub sh: &'a [f32],
    pub ie: &'a [f32],
    pub ca: &'a [f32],
    pub cb: &'a [f32],
    pub profiles: &'a [f32],
    pub pec: &'a [u8],
}

impl YeeCoefficients<'_> {
    pub fn validate(&self, l: &Layout) -> Result<(), Error> {
        l.validate()?;
        let ne = l.count(true);
        let nh = l.count(false);
        if self.widths.len() != (l.v[0] + l.v[1] + l.v[2]) as usize
            || self.sh.len() != nh
            || self.ie.len() != ne
            || self.ca.len() != ne
            || self.cb.len() != ne
            || self.pec.len() != ne
            || self.profiles.len() != 3 * l.profile_rows()
        {
            return Err(Error::Shape);
        }
        for s in [
            self.widths,
            self.sh,
            self.ie,
            self.ca,
            self.cb,
            self.profiles,
        ] {
            if s.iter().any(|x| !x.is_finite()) {
                return Err(Error::NonFinite);
            }
        }
        if self.widths.iter().any(|&x| x <= 0.)
            || self.ie.iter().any(|&x| x <= 0.)
            || self.sh.iter().any(|&x| x < 0.)
            || self.cb.iter().any(|&x| x <= 0.)
            || self.pec.iter().any(|&x| x > 1)
        {
            return Err(Error::InvalidCoefficient);
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellUpdate {
    pub value: f32,
    pub history: [f32; 2],
}

/// Operation order matches convolution() in antenna_yee.hpp. No implicit FMA.
#[inline(always)]
pub fn convolution(d: f32, old: f32, profile: &[f32]) -> (f32, f32) {
    let next = profile[2] * old + profile[1] * d;
    (profile[0] * d + next, next)
}

/// One magnetic cell. The caller owns this output and both history slots.
/// Input layout, field and coefficient lengths must have been validated.
#[inline(always)]
pub fn update_h_cell(
    t: usize,
    l: &Layout,
    dt: f32,
    c: &YeeCoefficients<'_>,
    e: &[f32],
    old_h: f32,
    mut history: [f32; 2],
) -> CellUpdate {
    let (a, q) = l.decode(t, false);
    let g = [q[0] as i32, q[1] as i32, q[2] as i32];
    let mut sum = 0f32;
    for (term, hist) in history.iter_mut().enumerate() {
        let b = (a + 1 + term) % 3;
        let component = (a + 2 - term) % 3;
        let mut gg = g;
        gg[b] += 1;
        let v0 = l
            .electric_index(component, g)
            .map_or(0., |i| c.ie[i] * e[i]);
        let v1 = l
            .electric_index(component, gg)
            .map_or(0., |i| c.ie[i] * e[i]);
        let mut d = (v1 - v0) * c.sh[t] / c.widths[l.v[28 + b] as usize + q[b]];
        d *= if term == 0 { 1. } else { -1. };
        let row = l.profile_row(b, q[b], false);
        let (value, next) = convolution(d, *hist, &c.profiles[3 * row..3 * row + 3]);
        *hist = next;
        sum += value;
    }
    CellUpdate {
        value: old_h - dt * sum,
        history,
    }
}

/// One electric cell; PEC still advances its CPML histories before zeroing E.
#[inline(always)]
pub fn update_e_cell(
    t: usize,
    l: &Layout,
    c: &YeeCoefficients<'_>,
    h: &[f32],
    old_e: f32,
    mut history: [f32; 2],
) -> CellUpdate {
    let (component, q) = l.decode(t, true);
    let mut g = [q[0] as i32, q[1] as i32, q[2] as i32];
    for (a, x) in g.iter_mut().enumerate() {
        if a != component {
            *x += 1;
        }
    }
    let mut sum = 0f32;
    let mut term = 0;
    for a in 0..3 {
        if a == component {
            continue;
        }
        let b = 3 - a - component;
        let sign = if component == (a + 2) % 3 { 1. } else { -1. };
        let mut gg = g;
        gg[b] -= 1;
        let width = l.v[28 + b] as usize + g[b] as usize;
        let v0 = l
            .magnetic_index(a, g)
            .map_or(0., |i| c.sh[i] * h[i] / c.widths[width]);
        let v1 = l
            .magnetic_index(a, gg)
            .map_or(0., |i| c.sh[i] * h[i] / c.widths[width - 1]);
        let d = c.ie[t] * sign * (v1 - v0);
        let row = l.profile_row(b, g[b] as usize, true);
        let (value, next) = convolution(d, history[term], &c.profiles[3 * row..3 * row + 3]);
        history[term] = next;
        sum += value;
        term += 1;
    }
    CellUpdate {
        value: if c.pec[t] != 0 {
            0.
        } else {
            c.ca[t] * old_e + c.cb[t] * sum
        },
        history,
    }
}
