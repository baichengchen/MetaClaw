//! Original antenna_yee.hpp REAL=double specialization. No narrowing casts.
use crate::{Error, Layout};

/// Borrowed immutable coefficients. Validate once before entering a time loop.
#[derive(Clone, Copy)]
pub struct Coefficients<'a> {
    pub widths: &'a [f64],
    pub sh: &'a [f64],
    pub ie: &'a [f64],
    pub ca: &'a [f64],
    pub cb: &'a [f64],
    pub profiles: &'a [f64],
    pub pec: &'a [u8],
}

impl Coefficients<'_> {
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
    pub value: f64,
    pub history: [f64; 2],
}

/// Operation order matches convolution() in antenna_yee.hpp. No implicit FMA.
#[inline(always)]
pub fn convolution(d: f64, old: f64, profile: &[f64]) -> (f64, f64) {
    let next = profile[2] * old + profile[1] * d;
    (profile[0] * d + next, next)
}

/// A CPML row with unit stretch and no drive. `convolution` then returns its
/// derivative unchanged and a zero history stays zero, for any decay value.
#[inline(always)]
fn identity_row(profiles: &[f64], row: usize) -> bool {
    profiles[3 * row] == 1. && profiles[3 * row + 1] == 0.
}

/// Both CPML rows of magnetic cell `t` are identity rows. Its two histories
/// are zero at every step, so a caller can skip their read and write.
#[inline(always)]
pub fn h_interior(a: usize, q: [usize; 3], l: &Layout, c: &Coefficients<'_>) -> bool {
    (0..2).all(|term| {
        let b = (a + 1 + term) % 3;
        identity_row(c.profiles, l.profile_row(b, q[b], false))
    })
}

/// Both CPML rows of electric cell `t` are identity rows; see [`h_interior`].
#[inline(always)]
pub fn e_interior(component: usize, q: [usize; 3], l: &Layout, c: &Coefficients<'_>) -> bool {
    (0..3).filter(|&a| a != component).all(|a| {
        let b = 3 - a - component;
        identity_row(c.profiles, l.profile_row(b, q[b] + 1, true))
    })
}

/// One magnetic cell. The caller owns this output and both history slots.
/// Input layout, field and coefficient lengths must have been validated.
#[inline(always)]
pub fn update_h_cell(
    t: usize,
    l: &Layout,
    dt: f64,
    c: &Coefficients<'_>,
    e: &[f64],
    old_h: f64,
    history: [f64; 2],
) -> CellUpdate {
    let (a, q) = l.decode(t, false);
    update_h_decoded(a, q, t, l, dt, c, e, old_h, history, None, false)
}

/// [`update_h_cell`] for a cell the caller has decoded (`Layout::decode` or
/// `Layout::decode32`). With `inverse = None` the arithmetic is the same.
/// `inverse = Some(table)` holds `1 / widths[i]`: each division by a cell
/// width becomes one multiplication (a last-digit rounding difference).
/// `plain = true` is valid only for a cell with two identity CPML rows
/// ([`h_interior`], [`e_interior`]) and zero histories: the convolution then
/// returns its derivative exactly, so it is not evaluated.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn update_h_decoded(
    a: usize,
    q: [usize; 3],
    t: usize,
    l: &Layout,
    dt: f64,
    c: &Coefficients<'_>,
    e: &[f64],
    old_h: f64,
    mut history: [f64; 2],
    inverse: Option<&[f64]>,
    plain: bool,
) -> CellUpdate {
    let g = [q[0] as i32, q[1] as i32, q[2] as i32];
    let mut sum = 0f64;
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
        let width = l.v[28 + b] as usize + q[b];
        let mut d = match inverse {
            Some(inverse) => (v1 - v0) * c.sh[t] * inverse[width],
            None => (v1 - v0) * c.sh[t] / c.widths[width],
        };
        d *= if term == 0 { 1. } else { -1. };
        if plain {
            sum += d;
            continue;
        }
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
    c: &Coefficients<'_>,
    h: &[f64],
    old_e: f64,
    history: [f64; 2],
) -> CellUpdate {
    let (component, q) = l.decode(t, true);
    update_e_decoded(component, q, t, l, c, h, old_e, history, None, false)
}

/// [`update_e_cell`] for a cell the caller has decoded; see [`update_h_decoded`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn update_e_decoded(
    component: usize,
    q: [usize; 3],
    t: usize,
    l: &Layout,
    c: &Coefficients<'_>,
    h: &[f64],
    old_e: f64,
    history: [f64; 2],
    inverse: Option<&[f64]>,
    plain: bool,
) -> CellUpdate {
    let loss = (c.pec[t] == 0).then(|| [c.ca[t], c.cb[t]]);
    update_e_with_loss(component, q, t, l, c, h, old_e, history, inverse, plain, loss)
}

/// Same electric curl as the dense and CPML stages. Closed-cavity stages
/// supply their scalar bulk or exceptional coefficients directly.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn update_e_with_loss(
    component: usize,
    q: [usize; 3],
    t: usize,
    l: &Layout,
    c: &Coefficients<'_>,
    h: &[f64],
    old_e: f64,
    mut history: [f64; 2],
    inverse: Option<&[f64]>,
    plain: bool,
    loss: Option<[f64; 2]>,
) -> CellUpdate {
    let mut g = [q[0] as i32, q[1] as i32, q[2] as i32];
    for (a, x) in g.iter_mut().enumerate() {
        if a != component {
            *x += 1;
        }
    }
    let mut sum = 0f64;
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
        let v0 = l.magnetic_index(a, g).map_or(0., |i| match inverse {
            Some(inverse) => c.sh[i] * h[i] * inverse[width],
            None => c.sh[i] * h[i] / c.widths[width],
        });
        let v1 = l.magnetic_index(a, gg).map_or(0., |i| match inverse {
            Some(inverse) => c.sh[i] * h[i] * inverse[width - 1],
            None => c.sh[i] * h[i] / c.widths[width - 1],
        });
        let d = c.ie[t] * sign * (v1 - v0);
        if plain {
            sum += d;
            term += 1;
            continue;
        }
        let row = l.profile_row(b, g[b] as usize, true);
        let (value, next) = convolution(d, history[term], &c.profiles[3 * row..3 * row + 3]);
        history[term] = next;
        sum += value;
        term += 1;
    }
    CellUpdate {
        value: loss.map_or(0., |[ca, cb]| ca * old_e + cb * sum),
        history,
    }
}
