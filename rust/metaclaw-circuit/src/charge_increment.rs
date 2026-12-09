//! Source-built arithmetic witnesses. Bounds concern evaluated charge values,
//! not model fit, continuous dynamics or a caller-selected physical tolerance.
use crate::{Error, Result, finite};
const MAX_DIMENSION: usize = 1024;
const MAX_STAMPS: usize = 8192;
pub(crate) struct PrimitiveDifference {
    pub from: Vec<f64>,
    pub to: Vec<f64>,
    pub delta: Vec<f64>,
}

pub(crate) struct Group {
    from: f64,
    to: f64,
    delta: f64,
    error: f64,
    primitive_terms: usize,
}
impl Group {
    pub(crate) fn linear_port(
        coefficients: &[f64],
        from_nodes: &[(f64, f64)],
        to_nodes: &[(f64, f64)],
    ) -> Result<Self> {
        let p = coefficients.len();
        if p == 0 || p > MAX_STAMPS || from_nodes.len() != p || to_nodes.len() != p {
            return Err(Error::Dimension);
        }
        finite(coefficients)?;
        let mut old_v = zeros(p)?;
        let mut new_v = zeros(p)?;
        let mut differences = zeros(p)?;
        let mut primitives = Builder::new(1)?;
        for j in 0..p {
            let (ap, an) = from_nodes[j];
            let (bp, bn) = to_nodes[j];
            finite(&[ap, an, bp, bn])?;
            old_v[j] = ap - an;
            new_v[j] = bp - bn;
            finite(&[old_v[j], new_v[j]])?;
            let c = coefficients[j];
            let q0 = c * old_v[j];
            let q1 = c * new_v[j];
            finite(&[q0, q1])?;
            if (c != 0. && old_v[j] != 0. && q0 == 0.)
                || (c != 0. && new_v[j] != 0. && q1 == 0.)
                || (q0 != 0. && !q0.is_normal())
                || (q1 != 0. && !q1.is_normal())
            {
                return Err(Error::Unsupported("EM product underflow".into()));
            }
            let magnitude = capacitor_delta(c.abs(), ap, an, bp, bn)?;
            differences[j] = if c.is_sign_negative() {
                -magnitude
            } else {
                magnitude
            };
            // Child checks remain per product, before any port cancellation.
            primitives.stamp(0, q0, q1, differences[j])?;
        }
        let checked = primitives.finish()?;
        // Same Range.map.sum expression/order and IEEE zero identity as the
        // actual CoupledModel::charge port product. Do not replace with +=0.
        let from = (0..p).map(|j| coefficients[j] * old_v[j]).sum::<f64>();
        let to = (0..p).map(|j| coefficients[j] * new_v[j]).sum::<f64>();
        let delta = (0..p).map(|j| differences[j]).sum::<f64>();
        finite(&[from, to, delta])?;
        Ok(Self {
            from,
            to,
            delta,
            error: checked.error[0],
            primitive_terms: p,
        })
    }
    pub(crate) fn negated(&self) -> Self {
        Self {
            from: -self.from,
            to: -self.to,
            delta: -self.delta,
            error: self.error,
            primitive_terms: self.primitive_terms,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChargeIncrementWitness {
    from: Vec<f64>,
    to: Vec<f64>,
    delta: Vec<f64>,
    error: Vec<f64>,
}
fn zeros(n: usize) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Budget)?;
    v.resize(n, 0.);
    Ok(v)
}
fn up(x: f64) -> Result<f64> {
    if x == 0. {
        return Ok(0.);
    }
    if !x.is_normal() || x < 0. {
        return Err(Error::Unsupported("charge-witness arithmetic range".into()));
    }
    let y = x.next_up();
    if !y.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(y)
}
fn plus(a: f64, b: f64) -> Result<f64> {
    finite(&[a, b])?;
    if a < 0. || b < 0. {
        return Err(Error::InvalidInput("negative charge error bound".into()));
    }
    if a == 0. {
        return Ok(b);
    }
    if b == 0. {
        return Ok(a);
    }
    up(a + b)
}
fn times(a: f64, b: f64) -> Result<f64> {
    finite(&[a, b])?;
    if a < 0. || b < 0. {
        return Err(Error::InvalidInput("negative charge error bound".into()));
    }
    if a == 0. || b == 0. {
        return Ok(0.);
    }
    let product = a * b;
    if product == 0. {
        return Err(Error::Unsupported("charge bound product underflow".into()));
    }
    up(product)
}
fn divide(a: f64, b: f64) -> Result<f64> {
    finite(&[a, b])?;
    if a < 0. || b <= 0. {
        return Err(Error::InvalidInput("charge error scale".into()));
    }
    if a == 0. {
        return Ok(0.);
    }
    let quotient = a / b;
    if quotient == 0. {
        return Err(Error::Unsupported("charge bound division underflow".into()));
    }
    up(quotient)
}
fn magnitude3(a: f64, b: f64, c: f64) -> Result<f64> {
    plus(plus(a.abs(), b.abs())?, c.abs())
}
fn gamma(k: usize) -> Result<f64> {
    if k > MAX_STAMPS {
        return Err(Error::Budget);
    }
    if k == 0 {
        return Ok(0.);
    }
    let ku = k as f64 * (f64::EPSILON / 2.);
    if !ku.is_finite() || ku >= 1. {
        return Err(Error::Budget);
    }
    up(ku / (1. - ku))
}
impl ChargeIncrementWitness {
    pub fn dimension(&self) -> usize {
        self.delta.len()
    }
    pub fn error_bounds(&self) -> &[f64] {
        &self.error
    }
    /// Independent absolute charge callbacks must agree bit-for-bit, including
    /// signed zero. A wrapper cannot silently rescale or replace these values.
    pub fn validate_against(&self, from: &[f64], to: &[f64], delta: &[f64]) -> Result<()> {
        let n = self.dimension();
        if from.len() != n
            || to.len() != n
            || delta.len() != n
            || self.from.len() != n
            || self.to.len() != n
            || self.error.len() != n
        {
            return Err(Error::Dimension);
        }
        for values in [
            from,
            to,
            delta,
            &self.from,
            &self.to,
            &self.delta,
            &self.error,
        ] {
            finite(values)?;
        }
        for i in 0..n {
            if from[i].to_bits() != self.from[i].to_bits()
                || to[i].to_bits() != self.to[i].to_bits()
                || delta[i].to_bits() != self.delta[i].to_bits()
            {
                return Err(Error::InvalidInput(
                    "charge witness differs from actual aggregate".into(),
                ));
            }
            if self.error[i] < 0. {
                return Err(Error::InvalidInput("negative charge witness bound".into()));
            }
            let difference = to[i] - from[i];
            finite(&[difference])?;
            let comparison = plus(
                times(gamma(1)?, plus(to[i].abs(), from[i].abs())?)?,
                times(gamma(1)?, plus(delta[i].abs(), difference.abs())?)?,
            )?;
            let bound = plus(self.error[i], comparison)?;
            if (delta[i] - difference).abs() > bound {
                return Err(Error::InvalidInput(
                    "charge increment differs from certified primitive assembly".into(),
                ));
            }
        }
        Ok(())
    }
    pub(crate) fn write_delta(&self, out: &mut [f64]) -> Result<()> {
        if out.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        out.copy_from_slice(&self.delta);
        Ok(())
    }
    pub(crate) fn scaled(mut self, scales: &[f64]) -> Result<Self> {
        if scales.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        for (i, &scale) in scales.iter().enumerate() {
            if !scale.is_finite() || scale <= 0. {
                return Err(Error::InvalidInput("charge witness equation scales".into()));
            }
            let added = times(
                gamma(1)?,
                magnitude3(self.from[i], self.to[i], self.delta[i])?,
            )?;
            self.error[i] = divide(plus(self.error[i], added)?, scale)?;
            self.from[i] /= scale;
            self.to[i] /= scale;
            self.delta[i] /= scale;
        }
        finite(&self.from)?;
        finite(&self.to)?;
        finite(&self.delta)?;
        Ok(self)
    }
}

pub(crate) struct Builder {
    witness: ChargeIncrementWitness,
    magnitudes: Vec<f64>,
    terms: Vec<usize>,
    total: usize,
}
impl Builder {
    pub(crate) fn new(n: usize) -> Result<Self> {
        if n == 0 || n > MAX_DIMENSION {
            return Err(Error::Budget);
        }
        let mut terms = Vec::new();
        terms.try_reserve_exact(n).map_err(|_| Error::Budget)?;
        terms.resize(n, 0);
        Ok(Self {
            witness: ChargeIncrementWitness {
                from: zeros(n)?,
                to: zeros(n)?,
                delta: zeros(n)?,
                error: zeros(n)?,
            },
            magnitudes: zeros(n)?,
            terms,
            total: 0,
        })
    }
    pub(crate) fn seed(w: ChargeIncrementWitness, n: usize) -> Result<Self> {
        if w.dimension() > n {
            return Err(Error::Dimension);
        }
        let mut b = Self::new(n)?;
        for i in 0..w.dimension() {
            b.witness.from[i] = w.from[i];
            b.witness.to[i] = w.to[i];
            b.witness.delta[i] = w.delta[i];
            b.witness.error[i] = w.error[i];
            b.magnitudes[i] = magnitude3(w.from[i], w.to[i], w.delta[i])?;
            b.terms[i] = 1;
            b.total = b.total.checked_add(1).ok_or(Error::Budget)?;
        }
        Ok(b)
    }
    pub(crate) fn stamp(&mut self, row: usize, from: f64, to: f64, delta: f64) -> Result<()> {
        if row >= self.witness.dimension() {
            return Err(Error::Dimension);
        }
        finite(&[from, to, delta])?;
        self.total = self.total.checked_add(1).ok_or(Error::Budget)?;
        if self.total > MAX_STAMPS {
            return Err(Error::Budget);
        }
        // Exactly the previous local 16EPS identity check; assembly cannot hide
        // wrong primitive increments, including opposite errors that cancel.
        let local = 16. * f64::EPSILON * (from.abs() + to.abs() + delta.abs());
        let difference = to - from;
        finite(&[local, difference])?;
        if (delta - difference).abs() > local {
            return Err(Error::InvalidInput(
                "primitive charge increment differs from original charge".into(),
            ));
        }
        // Account for both subtractions in that floating comparison as well as
        // the primitive rule. No libm or physical-model accuracy is assumed.
        let e = plus(
            up(local)?,
            plus(
                times(gamma(1)?, plus(from.abs(), to.abs())?)?,
                times(gamma(1)?, plus(delta.abs(), difference.abs())?)?,
            )?,
        )?;
        self.witness.error[row] = plus(self.witness.error[row], e)?;
        self.magnitudes[row] = plus(self.magnitudes[row], magnitude3(from, to, delta)?)?;
        self.terms[row] += 1;
        self.witness.from[row] += from;
        self.witness.to[row] += to;
        self.witness.delta[row] += delta;
        finite(&[
            self.witness.from[row],
            self.witness.to[row],
            self.witness.delta[row],
        ])
    }
    pub(crate) fn stamp_group(&mut self, row: usize, group: &Group) -> Result<()> {
        if row >= self.witness.dimension() {
            return Err(Error::Dimension);
        }
        self.total = self
            .total
            .checked_add(group.primitive_terms)
            .ok_or(Error::Budget)?;
        if self.total > MAX_STAMPS {
            return Err(Error::Budget);
        }
        // Group is opaque and obtainable only after every primitive was checked.
        // Applying the cancelled row-total16EPS rule here would recreate the bug.
        self.witness.error[row] = plus(self.witness.error[row], group.error)?;
        self.magnitudes[row] = plus(
            self.magnitudes[row],
            magnitude3(group.from, group.to, group.delta)?,
        )?;
        self.terms[row] = self.terms[row].checked_add(1).ok_or(Error::Budget)?;
        self.witness.from[row] += group.from;
        self.witness.to[row] += group.to;
        self.witness.delta[row] += group.delta;
        finite(&[
            self.witness.from[row],
            self.witness.to[row],
            self.witness.delta[row],
        ])
    }
    pub(crate) fn assign_identity(&mut self, row: usize, from: f64, to: f64) -> Result<()> {
        if row >= self.witness.dimension() {
            return Err(Error::Dimension);
        }
        if self.terms[row] != 0
            || self.witness.error[row] != 0.
            || self.witness.from[row].to_bits() != 0
            || self.witness.to[row].to_bits() != 0
            || self.witness.delta[row].to_bits() != 0
        {
            return Err(Error::InvalidInput(
                "identity storage overlaps previous assembly".into(),
            ));
        }
        let delta = to - from;
        let mut child = Builder::new(1)?;
        child.stamp(0, from, to, delta)?;
        let child = child.finish()?;
        self.total = self.total.checked_add(1).ok_or(Error::Budget)?;
        if self.total > MAX_STAMPS {
            return Err(Error::Budget);
        }
        // Assignment, not zero+value. This preserves the actual negative-zero Q.
        self.witness.from[row] = from;
        self.witness.to[row] = to;
        self.witness.delta[row] = delta;
        self.witness.error[row] = child.error[0];
        self.magnitudes[row] = 0.;
        self.terms[row] = 1;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<ChargeIncrementWitness> {
        for i in 0..self.witness.dimension() {
            self.witness.error[i] = plus(
                self.witness.error[i],
                times(gamma(self.terms[i])?, self.magnitudes[i])?,
            )?;
        }
        Ok(self.witness)
    }
}

fn two_sum(a: f64, b: f64) -> Result<(f64, f64)> {
    let sum = a + b;
    let v = sum - a;
    let error = (a - (sum - v)) + (b - v);
    finite(&[sum, error])?;
    if (sum != 0. && !sum.is_normal()) || (error != 0. && !error.is_normal()) {
        return Err(Error::Unsupported("charge expansion underflow".into()));
    }
    Ok((sum, error))
}
fn grow(exp: &mut [f64; 8], len: &mut usize, x: f64) -> Result<()> {
    let old = *exp;
    let mut q = x;
    let mut size = 0;
    for &e in old.iter().take(*len) {
        let (sum, error) = two_sum(q, e)?;
        if error != 0. {
            if size >= 8 {
                return Err(Error::Budget);
            }
            exp[size] = error;
            size += 1;
        }
        q = sum;
    }
    if q != 0. || size == 0 {
        if size >= 8 {
            return Err(Error::Budget);
        }
        exp[size] = q;
        size += 1;
    }
    *len = size;
    Ok(())
}
/// Same C*(Vto-Vfrom), with an error-free four-term voltage expansion and
/// two-product FMA expansion. Unsupported underflow/overflow refuses explicitly.
pub(crate) fn capacitor_delta(
    c: f64,
    from_p: f64,
    from_n: f64,
    to_p: f64,
    to_n: f64,
) -> Result<f64> {
    finite(&[c, from_p, from_n, to_p, to_n])?;
    if c < 0. {
        return Err(Error::InvalidInput("negative charge coefficient".into()));
    }
    if c == 0. {
        return Ok(0.);
    }
    let mut voltage = [0.; 8];
    let mut n = 0;
    for x in [to_p, -from_p, -to_n, from_n] {
        grow(&mut voltage, &mut n, x)?;
    }
    let mut product = [0.; 8];
    let mut m = 0;
    for &x in voltage.iter().take(n) {
        let hi = c * x;
        let lo = c.mul_add(x, -hi);
        finite(&[hi, lo])?;
        if (hi != 0. && !hi.is_normal()) || (lo != 0. && !lo.is_normal()) || (hi == 0. && x != 0.) {
            return Err(Error::Unsupported("charge product underflow".into()));
        }
        grow(&mut product, &mut m, lo)?;
        grow(&mut product, &mut m, hi)?;
    }
    let result = product.iter().take(m).fold(0., |a, b| a + b);
    finite(&[result])?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_subtraction_conditioning_regimes_keep_exact_dyadic_oracle_result() {
        let c = 1e-9;
        let a = capacitor_delta(c, 1., 1f64.next_down(), 0.25, 0.25f64.next_up()).unwrap();
        let b = capacitor_delta(c, 1., 0.25, 1f64.next_up(), 0.25f64.next_up()).unwrap();
        // Independent exact dyadic oracle frozen in Source30, opposite signs.
        assert_eq!(a.to_bits(), (-1.665334536937735e-25f64).to_bits());
        assert_eq!(b.to_bits(), (1.665334536937735e-25f64).to_bits());
        assert_ne!(
            (c * ((0.25 - 1.) - (0.25f64.next_up() - 1f64.next_down()))).to_bits(),
            a.to_bits()
        );
        assert_ne!(
            (c * ((1f64.next_up() - 0.25f64.next_up()) - (1. - 0.25))).to_bits(),
            b.to_bits()
        );
    }
    #[test]
    fn local_wrong_increment_and_cancelling_wrong_increments_cannot_hide() {
        let mut bad = Builder::new(1).unwrap();
        assert!(
            bad.stamp(
                0,
                1.1102230246251566e-25,
                -5.551115123125783e-26,
                -2.220446049250313e-25
            )
            .is_err()
        );
        let mut bad = Builder::new(1).unwrap();
        assert!(bad.stamp(0, 1., 2., 1.1).is_err());
        // A second opposite error cannot erase a refusal at the first primitive.
        assert!(bad.stamp(0, -1., -2., -1.1).is_err());
    }
    #[test]
    fn actual_frozen_cancelling_row_keeps_local_rule_and_checked_assembly_bound() {
        let mut b = Builder::new(1).unwrap();
        b.stamp(
            0,
            1.413163998205698e-13,
            1.409624727500288e-13,
            -3.539270705410157e-16,
        )
        .unwrap();
        b.stamp(
            0,
            -1.4147402737808254e-13,
            -1.4154346506225415e-13,
            -6.943768417160397e-17,
        )
        .unwrap();
        let w = b.finish().unwrap();
        let old: [f64; 1] = [-1.576275575127411e-16];
        let new: [f64; 1] = [-5.80992312225347e-16];
        let delta: [f64; 1] = [-4.2336475471261967e-16];
        assert!(
            (delta[0] - (new[0] - old[0])).abs()
                > 16. * f64::EPSILON * (old[0].abs() + new[0].abs() + delta[0].abs())
        );
        w.validate_against(&old, &new, &delta).unwrap();
        assert!(w.error_bounds()[0] > 0. && w.error_bounds()[0] < 1e-26);
    }
    #[test]
    fn exact_actual_aggregate_and_signed_zero_required() {
        let mut b = Builder::new(1).unwrap();
        b.stamp(0, 1., 2., 1.).unwrap();
        let w = b.finish().unwrap();
        assert!(w.validate_against(&[1f64.next_up()], &[2.], &[1.]).is_err());
        assert!(w.validate_against(&[1.], &[2.], &[1f64.next_up()]).is_err());
        let z = Builder::new(1).unwrap().finish().unwrap();
        assert!(z.validate_against(&[-0.], &[0.], &[0.]).is_err());
        assert_eq!(z.error_bounds(), &[0.]);
        let mut bad = w.clone();
        bad.error[0] = -1.;
        assert!(bad.validate_against(&[1.], &[2.], &[1.]).is_err());
        let mut bad = w.clone();
        bad.error[0] = f64::NAN;
        assert!(bad.validate_against(&[1.], &[2.], &[1.]).is_err());
        let mut bad = w;
        bad.from.clear();
        assert!(bad.validate_against(&[1.], &[2.], &[1.]).is_err());
    }
    #[test]
    fn scales_are_after_assembly_and_invalid_dimensions_counts_ranges_refuse() {
        let mut b = Builder::new(1).unwrap();
        b.stamp(0, 0.2, 0.3, 0.3 - 0.2).unwrap();
        let w = b.finish().unwrap();
        let z = w.clone().scaled(&[0.05]).unwrap();
        z.validate_against(&[0.2 / 0.05], &[0.3 / 0.05], &[(0.3 - 0.2) / 0.05])
            .unwrap();
        assert!(w.clone().scaled(&[0.]).is_err());
        assert!(w.clone().scaled(&[]).is_err());
        assert!(Builder::new(0).is_err());
        assert!(Builder::new(MAX_DIMENSION + 1).is_err());
        assert!(gamma(usize::MAX).is_err());
        let mut b = Builder::new(1).unwrap();
        for _ in 0..MAX_STAMPS {
            b.stamp(0, 0., 0., 0.).unwrap()
        }
        assert!(b.stamp(0, 0., 0., 0.).is_err());
        assert!(capacitor_delta(1e-300, 0., 0., 1e-100, 0.).is_err());
        assert!(capacitor_delta(1., 0., 0., f64::INFINITY, 0.).is_err());
        assert!(capacitor_delta(-1., 0., 0., 1., 0.).is_err());
        let mut bad = Builder::new(1).unwrap();
        assert!(bad.stamp(0, f64::MAX, -f64::MAX, 1.).is_err());
        assert!(bad.stamp(0, f64::NAN, 1., 0.).is_err());
        assert!(times(1e-300, 1e-100).is_err());
        assert!(divide(1e-300, 1e100).is_err());
    }
    #[test]
    fn manufactured_three_grid_pss_keeps_none_and_witness_math_and_model_counts_exact() {
        use crate::{DaeModel, JacobianEntries, periodic};
        use std::cell::Cell;
        struct Rc {
            enabled: bool,
            q: Cell<usize>,
            f: Cell<usize>,
            d: Cell<usize>,
            j: Cell<usize>,
        }
        impl DaeModel for Rc {
            fn dimension(&self) -> usize {
                2
            }
            fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
                self.q.set(self.q.get() + 1);
                out.copy_from_slice(&[0.1 * x[0], 0.]);
                Ok(())
            }
            fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
                self.f.set(self.f.get() + 1);
                out.copy_from_slice(&[x[0], x[1] - x[0]]);
                Ok(())
            }
            fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
                self.j.set(self.j.get() + 1);
                Ok(Some(JacobianEntries {
                    dimension: 2,
                    charge: vec![(0, 0, 0.1)],
                    current: vec![(0, 0, 1.), (1, 1, 1.), (1, 0, -1.)],
                }))
            }
            fn charge_increment(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> Result<()> {
                if self.enabled {
                    return Err(Error::Unsupported(
                        "manufactured Some path must use witness".into(),
                    ));
                }
                self.d.set(self.d.get() + 1);
                out.copy_from_slice(&[0.1 * (b[0] - a[0]), 0.]);
                Ok(())
            }
            fn charge_increment_with_witness(
                &self,
                a: &[f64],
                b: &[f64],
                out: &mut [f64],
            ) -> Result<Option<ChargeIncrementWitness>> {
                if !self.enabled {
                    return Ok(None);
                }
                self.d.set(self.d.get() + 1);
                let mut builder = Builder::new(2)?;
                builder.stamp(0, 0.1 * a[0], 0.1 * b[0], 0.1 * (b[0] - a[0]))?;
                let w = builder.finish()?;
                w.write_delta(out)?;
                Ok(Some(w))
            }
        }
        let source = |t: f64, out: &mut [f64]| {
            out.copy_from_slice(&[(std::f64::consts::TAU * t).sin(), 0.]);
            Ok(())
        };
        for n in [512, 1024, 2048] {
            let run = |enabled| {
                let m = Rc {
                    enabled,
                    q: Cell::new(0),
                    f: Cell::new(0),
                    d: Cell::new(0),
                    j: Cell::new(0),
                };
                let mut options = periodic::ShootingOptions::with_scales(vec![1.; 2]);
                options.time.method = periodic::IntegrationMethod::ConstrainedTrBdf2;
                options.time.charge_rank = Some(1);
                let o = periodic::driven_pss(&m, &source, &[0.; 2], 1., n, &options).unwrap();
                (
                    serde_json::to_value(o).unwrap(),
                    [m.q.get(), m.f.get(), m.d.get(), m.j.get()],
                )
            };
            assert_eq!(run(false), run(true), "actual manufactured grid {n}");
        }
    }
    #[test]
    fn actual_rust_negative_zero_sum_and_signed_products_are_preserved() {
        let coefficients = [-1., -1.];
        let a = [(0., 0.), (0., 0.)];
        let g = Group::linear_port(&coefficients, &a, &a).unwrap();
        let actual = (0..2)
            .map(|j| coefficients[j] * (a[j].0 - a[j].1))
            .sum::<f64>();
        assert_eq!(g.from.to_bits(), actual.to_bits());
        assert_eq!(g.to.to_bits(), actual.to_bits());
        assert_eq!(
            g.delta.to_bits(),
            (0..2).map(|_| -0f64).sum::<f64>().to_bits()
        );
        let g =
            Group::linear_port(&[2., -1.], &[(2., 1.), (3., 1.)], &[(3., 1.), (5., 1.)]).unwrap();
        assert_eq!(g.from, 0.);
        assert_eq!(g.to, 0.);
        assert_eq!(g.delta, 0.);
        assert!(g.error > 0.);
    }
    #[test]
    fn assigned_identity_negative_zero_and_overlap_are_explicit() {
        let mut b = Builder::new(1).unwrap();
        b.assign_identity(0, -0., -0.).unwrap();
        assert!(b.assign_identity(0, 0., 0.).is_err());
        let w = b.finish().unwrap();
        w.validate_against(&[-0.], &[-0.], &[0.]).unwrap();
        assert!(w.validate_against(&[0.], &[-0.], &[0.]).is_err());
    }
    #[test]
    fn grouped_shapes_ranges_and_stamp_budget_refuse_without_lossy_fallback() {
        assert!(Group::linear_port(&[], &[], &[]).is_err());
        assert!(Group::linear_port(&[1.], &[], &[]).is_err());
        assert!(Group::linear_port(&[f64::NAN], &[(1., 0.)], &[(2., 0.)]).is_err());
        assert!(Group::linear_port(&[1e300], &[(1e300, 0.)], &[(1e300, 0.)]).is_err());
        assert!(Group::linear_port(&[1e-300], &[(1e-300, 0.)], &[(2e-300, 0.)]).is_err());
        let mut g = Group::linear_port(&[1.], &[(1., 0.)], &[(2., 0.)]).unwrap();
        g.primitive_terms = MAX_STAMPS + 1;
        assert!(matches!(
            Builder::new(1).unwrap().stamp_group(0, &g),
            Err(Error::Budget)
        ));
    }
}
