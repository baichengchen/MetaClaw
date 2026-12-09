//! Correctly rounded, range-guarded invariant division inside Direct fields.
//! Canonical outer floating expression trees and all source scales are unchanged.
//! Normal execution requires independent native qualification; no fast-math flags.
use crate::floquet::{EPS0, FloquetView, MU0};
use crate::floquet_indexed::FloquetIndexedView;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FloquetCorrectDivView {
    pub base: FloquetIndexedView,
    pub inv_dx: f64,
    pub inv_dy: f64,
    pub inv_dz: f64,
}

#[inline(always)]
fn domain(x: f64) -> bool {
    let exponent = (x.to_bits() >> 52) & 2047;
    (623..=1423).contains(&exponent)
}
#[inline(always)]
fn positive_domain(x: f64) -> bool {
    x.to_bits() >> 63 == 0 && domain(x)
}

impl FloquetCorrectDivView {
    pub fn new(base: FloquetIndexedView) -> Option<Self> {
        let v = &base.base;
        let values = [v.dx, v.dy, v.dz];
        if values.iter().any(|&v| !positive_domain(v)) {
            return None;
        }
        let [inv_dx, inv_dy, inv_dz] = values.map(|v| 1.0 / v);
        if [inv_dx, inv_dy, inv_dz]
            .iter()
            .any(|&v| !positive_domain(v))
        {
            return None;
        }
        Some(Self {
            base,
            inv_dx,
            inv_dy,
            inv_dz,
        })
    }
    #[inline(always)]
    fn divide(&self, a: f64, b: f64) -> f64 {
        let v = &self.base.base;
        let r = if b.to_bits() == v.dx.to_bits() {
            self.inv_dx
        } else if b.to_bits() == v.dy.to_bits() {
            self.inv_dy
        } else if b.to_bits() == v.dz.to_bits() {
            self.inv_dz
        } else if b.to_bits() == MU0.to_bits() {
            1.0 / MU0
        } else if b.to_bits() == EPS0.to_bits() {
            1.0 / EPS0
        } else {
            return fallback_div(a, b);
        };
        divide_prepared(a, b, r)
    }
}

/// 288-byte image: exact indexed prefix, then host RN(1/dx), RN(1/dy), RN(1/dz).
/// All ownership remains with the caller; no pointer transmute/dereference.
pub fn correct_parameter_words(base: &[u64; 33]) -> Result<[u64; 36], &'static str> {
    let admitted = crate::floquet_indexed::parameter_words(&base[..31])?;
    if &admitted != base {
        return Err("correct division requires exact admitted indexed prefix");
    }
    let mut out = [0; 36];
    out[..33].copy_from_slice(base);
    for (axis, word) in [3, 4, 5].into_iter().enumerate() {
        let b = f64::from_bits(base[word]);
        if !positive_domain(b) {
            return Err("correct division divisor outside positive safe domain");
        }
        let r = 1.0 / b;
        if !positive_domain(r) {
            return Err("correct division reciprocal outside positive safe domain");
        }
        out[33 + axis] = r.to_bits();
    }
    Ok(out)
}

#[inline(always)]
fn decode(p: &FloquetIndexedView, q: u32) -> (usize, usize, usize, usize) {
    let (k, ij) = p.by_nxy.quotient_remainder(q);
    let (j, i) = p.by_nx.quotient_remainder(ij);
    (k as usize, ij as usize, j as usize, i as usize)
}

#[inline(always)]
fn magnetic_source(v: &FloquetView) -> *mut f64 {
    if v.polarization == 0 { v.h[1] } else { v.h[0] }
}

#[inline(always)]
fn electric_source(v: &FloquetView) -> *mut f64 {
    if v.polarization == 0 { v.e[0] } else { v.e[1] }
}

#[inline(always)]
fn electric_component_pointer(v: &FloquetView, c: usize) -> *mut f64 {
    match c {
        0 => v.e[0],
        1 => v.e[1],
        _ => v.e[2],
    }
}

#[inline(always)]
fn scalar_curl(c: usize, c0: f64, c1: f64, c2: f64) -> f64 {
    match c {
        0 => c0,
        1 => c1,
        _ => c2,
    }
}

macro_rules! binary {
    ($name:ident, $instruction:literal, $op:tt) => {
        #[inline(always)]
        fn $name(a: f64, b: f64) -> f64 {
            #[cfg(target_arch = "nvptx64")]
            {
                let bits: u64;
                // SAFETY: Register-only correctly rounded IEEE operation.
                unsafe {
                    core::arch::asm!(
                        concat!("{{ .reg .f64 x,y,r; mov.b64 x,{a}; mov.b64 y,{b}; ",
                                $instruction," r,x,y; mov.b64 {out},r; }}"),
                        a=in(reg64) a.to_bits(), b=in(reg64) b.to_bits(),
                        out=out(reg64) bits, options(pure,nomem,nostack)
                    );
                }
                f64::from_bits(bits)
            }
            #[cfg(not(target_arch = "nvptx64"))]
            { a $op b }
        }
    };
}
binary!(add, "add.rn.f64", +);
binary!(sub, "sub.rn.f64", -);
binary!(mul, "mul.rn.f64", *);
binary!(fallback_div, "div.rn.f64", /);

#[inline(always)]
unsafe fn profile(p: *const f64, k: usize, value: f64, history: *mut f64) -> f64 {
    // SAFETY: Host-bound 3*Nz coefficients and one uniquely owned history cell.
    unsafe {
        let next = add(
            mul(*p.add(k * 3 + 1), *history),
            mul(*p.add(k * 3 + 2), value),
        );
        *history = next;
        add(mul(*p.add(k * 3), value), next)
    }
}

/// IEEE fused product-plus-sum; the only deliberate FMA is inside division.
#[inline(always)]
fn fused(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_arch = "nvptx64")]
    {
        let bits: u64;
        // SAFETY: Register-only correctly rounded IEEE fusedMultiplyAdd.
        unsafe {
            core::arch::asm!(
            "{{ .reg .f64 a,b,c,r; mov.b64 a,{a}; mov.b64 b,{b}; mov.b64 c,{c}; fma.rn.f64 r,a,b,c; mov.b64 {out},r; }}",
            a=in(reg64) a.to_bits(), b=in(reg64) b.to_bits(), c=in(reg64) c.to_bits(),
            out=out(reg64) bits, options(pure,nomem,nostack));
        }
        f64::from_bits(bits)
    }
    #[cfg(not(target_arch = "nvptx64"))]
    {
        a.mul_add(b, c)
    }
}

/// BMR2004 Theorem1 (normal-range model): one RN multiply and two RN FMA.
/// Guards ensure no rounded operation underflows/overflows. In the admitted
/// domain, nonzero residual quantum is at least2^-904. A fused internal product
/// may be tiny; it is not rounded separately. All exceptional cases retain the
/// exact canonical division instruction. This does not hoist any field scale.
#[inline(always)]
fn divide_prepared(a: f64, b: f64, r: f64) -> f64 {
    let x = f64::from_bits(a.to_bits() & !(1_u64 << 63));
    if positive_domain(b) && positive_domain(r) {
        if a == 0.0 {
            return a;
        }
        if domain(x) {
            let q0 = mul(x, r);
            if domain(q0) {
                let residual = fused(-q0, b, x);
                let q1 = fused(residual, r, q0);
                if q1.is_normal() && residual.is_finite() {
                    return f64::from_bits(q1.to_bits() | (a.to_bits() & (1_u64 << 63)));
                }
            }
        }
    }
    fallback_div(a, b)
}

/// # Safety
/// Host admits the complete descriptor, unique writers and ordered H/E stages.
#[inline(always)]
pub unsafe fn magnetic_item(p: &FloquetCorrectDivView, q: usize) {
    // SAFETY: The host admitted every pointer and exact u32 coordinates.
    unsafe {
        let v = &p.base.base;
        let div = |a, b| p.divide(a, b);
        let nxy = v.nx * v.ny;
        let cells = nxy * v.nz;
        let step = *v.clock as usize;
        if q >= cells || step >= v.steps {
            return;
        }
        let (k, _ij, j, i) = decode(&p.base, q as u32);
        let ip = if i + 1 == v.nx { 0 } else { i + 1 };
        let jp = if j + 1 == v.ny { 0 } else { j + 1 };
        let qx = k * nxy + j * v.nx + ip;
        let qy = k * nxy + jp * v.nx + i;
        let qz = q + nxy;
        let dezdy = div(sub(*v.e[2].add(qy), *v.e[2].add(q)), v.dy);
        let deydz = profile(
            v.ph,
            k,
            div(
                sub(
                    if k + 1 < v.nz { *v.e[1].add(qz) } else { 0. },
                    *v.e[1].add(q),
                ),
                v.dz,
            ),
            v.hh[0].add(q),
        );
        let dexdz = profile(
            v.ph,
            k,
            div(
                sub(
                    if k + 1 < v.nz { *v.e[0].add(qz) } else { 0. },
                    *v.e[0].add(q),
                ),
                v.dz,
            ),
            v.hh[1].add(q),
        );
        let dezdx = div(sub(*v.e[2].add(qx), *v.e[2].add(q)), v.dx);
        *v.h[0].add(q) = add(*v.h[0].add(q), mul(div(v.dt, MU0), sub(deydz, dezdy)));
        *v.h[1].add(q) = add(*v.h[1].add(q), mul(div(v.dt, MU0), sub(dezdx, dexdz)));
        *v.h[2].add(q) = add(
            *v.h[2].add(q),
            mul(
                div(v.dt, MU0),
                sub(
                    div(sub(*v.e[0].add(qy), *v.e[0].add(q)), v.dy),
                    div(sub(*v.e[1].add(qx), *v.e[1].add(q)), v.dx),
                ),
            ),
        );
        if k == v.source_h_k {
            let polsign = if v.polarization == 0 { 1. } else { -1. };
            let correction = mul(
                div(div(mul(mul(v.direction, polsign), v.dt), MU0), v.dz),
                *v.source_e.add(step),
            );
            let h = magnetic_source(v).add(q);
            *h = add(*h, correction);
        }
    }
}

/// # Safety
/// Host admits the complete descriptor, unique writers and ordered H/E stages.
#[inline(always)]
pub unsafe fn electric_item(p: &FloquetCorrectDivView, q: usize) {
    // SAFETY: The host admitted every pointer and exact u32 coordinates.
    unsafe {
        let v = &p.base.base;
        let div = |a, b| p.divide(a, b);
        let nxy = v.nx * v.ny;
        let cells = nxy * v.nz;
        let step = *v.clock as usize;
        if q >= cells || step >= v.steps {
            return;
        }
        let (k, ij, j, i) = decode(&p.base, q as u32);
        let im = if i == 0 { v.nx - 1 } else { i - 1 };
        let jm = if j == 0 { v.ny - 1 } else { j - 1 };
        let qx = k * nxy + j * v.nx + im;
        let qy = k * nxy + jm * v.nx + i;
        let qz = q.saturating_sub(nxy);
        let dhydz = profile(
            v.pe,
            k,
            div(sub(*v.h[1].add(q), *v.h[1].add(qz)), v.dz),
            v.he[0].add(q),
        );
        let dhxdz = profile(
            v.pe,
            k,
            div(sub(*v.h[0].add(q), *v.h[0].add(qz)), v.dz),
            v.he[1].add(q),
        );
        let [curl0, curl1, curl2] = [
            sub(div(sub(*v.h[2].add(q), *v.h[2].add(qy)), v.dy), dhydz),
            sub(dhxdz, div(sub(*v.h[2].add(q), *v.h[2].add(qx)), v.dx)),
            sub(
                div(sub(*v.h[1].add(q), *v.h[1].add(qx)), v.dx),
                div(sub(*v.h[0].add(q), *v.h[0].add(qy)), v.dy),
            ),
        ];
        for c in 0..3 {
            let curl = scalar_curl(c, curl0, curl1, curl2);
            if k == 0 && c < 2 {
                continue;
            }
            let kind = *v.z_kinds.add(c * v.nz + k) as usize;
            let coefficient = (c * 3 + kind) * nxy + ij;
            let e = electric_component_pointer(v, c).add(q);
            *e = if v.solid_pec != 0 && kind > 0 {
                0.
            } else {
                add(
                    mul(*v.ca.add(coefficient), *e),
                    mul(*v.cb.add(coefficient), curl),
                )
            };
        }
        if k == v.source_k {
            let polsign = if v.polarization == 0 { 1. } else { -1. };
            // Keep the CPU's signed global-polarization expression order.
            let correction = mul(
                div(div(mul(mul(v.direction, polsign), v.dt), EPS0), v.dz),
                mul(polsign, *v.source_h.add(step)),
            );
            let e = electric_source(v).add(q);
            *e = add(*e, correction);
        }
    }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    #[inline(always)]
    fn index() -> usize {
        // SAFETY: Read-only launch registers; admitted u32 field extent.
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize }
    }
    /// # Safety
    /// Exact admitted by-value parameter image and unique ordered H writers.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_h_correct_div(p: FloquetCorrectDivView) {
        // SAFETY: Host admits all pointers, cached reciprocals and stage ordering.
        unsafe {
            magnetic_item(&p, index());
        }
    }
    /// # Safety
    /// Exact admitted by-value parameter image and unique ordered E writers.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_e_correct_div(p: FloquetCorrectDivView) {
        // SAFETY: Host admits all pointers, cached reciprocals and stage ordering.
        unsafe {
            electric_item(&p, index());
        }
    }
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod tests {
    use super::*;
    use std::hint::black_box;
    const FRACTION: u64 = (1_u64 << 52) - 1;
    struct Prepared {
        b: f64,
        r: f64,
        eligible: bool,
    }
    impl Prepared {
        fn new(b: f64) -> Self {
            let r = 1.0 / b;
            Self {
                b,
                r,
                eligible: b > 0. && domain(b) && domain(r),
            }
        }
        fn divide(&self, a: f64) -> (f64, bool) {
            let fast = self.eligible && a != 0. && domain(a.abs()) && domain(a.abs() * self.r);
            (divide_prepared(a, self.b, self.r), fast)
        }
    }
    fn oracle(a: f64, b: f64) -> Option<f64> {
        if !a.is_normal() || !b.is_normal() || b <= 0. {
            return None;
        }
        let aa = a.abs().to_bits();
        let bb = b.to_bits();
        let am = (1_u64 << 52) | (aa & FRACTION);
        let bm = (1_u64 << 52) | (bb & FRACTION);
        let mut exponent = ((aa >> 52) as i32) - ((bb >> 52) as i32);
        let shift = if am >= bm {
            52
        } else {
            exponent -= 1;
            53
        };
        let numerator = (am as u128) << shift;
        let divisor = bm as u128;
        let mut mantissa = numerator / divisor;
        let remainder = numerator % divisor;
        if 2 * remainder > divisor || (2 * remainder == divisor && mantissa & 1 != 0) {
            mantissa += 1
        }
        if mantissa == 1_u128 << 53 {
            mantissa >>= 1;
            exponent += 1
        }
        if !(-1022..=1023).contains(&exponent) {
            return None;
        }
        Some(f64::from_bits(
            (a.to_bits() & (1_u64 << 63))
                | (((exponent + 1023) as u64) << 52)
                | ((mantissa as u64) & FRACTION),
        ))
    }
    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }
    #[derive(Default)]
    struct Stats {
        cases: u64,
        fast: u64,
        fallback: u64,
        oracle: u64,
        errors: u64,
        naive_wrong: u64,
        hard: u64,
    }
    fn check(p: &Prepared, a: f64, s: &mut Stats) {
        let reference = black_box(a) / black_box(p.b);
        let (value, fast) = p.divide(black_box(a));
        s.cases += 1;
        if fast {
            s.fast += 1;
            if (a * p.r).to_bits() != reference.to_bits() {
                s.naive_wrong += 1
            }
        } else {
            s.fallback += 1
        }
        let same = if reference.is_nan() {
            value.is_nan()
        } else {
            value.to_bits() == reference.to_bits()
        };
        if !same {
            if s.errors < 20 {
                eprintln!(
                    "mismatch a={:016x} b={:016x} got={:016x} expected={:016x} fast={fast}",
                    a.to_bits(),
                    p.b.to_bits(),
                    value.to_bits(),
                    reference.to_bits()
                );
            }
            s.errors += 1
        }
        if let Some(exact) = oracle(a, p.b) {
            s.oracle += 1;
            if exact.to_bits() != value.to_bits() {
                if s.errors < 20 {
                    eprintln!(
                        "oracle mismatch a={:016x} b={:016x}",
                        a.to_bits(),
                        p.b.to_bits()
                    );
                }
                s.errors += 1
            }
        }
    }
    fn inverse(a: u64, b: u64) -> u64 {
        let (mut r0, mut r1, mut t0, mut t1) = (b as i128, a as i128, 0_i128, 1_i128);
        while r1 != 0 {
            let q = r0 / r1;
            (r0, r1) = (r1, r0 - q * r1);
            (t0, t1) = (t1, t0 - q * t1)
        }
        assert_eq!(r0, 1);
        t0.rem_euclid(b as i128) as u64
    }
    fn hard_cases(p: &Prepared, s: &mut Stats) {
        let bm = (1_u64 << 52) | (p.b.to_bits() & FRACTION);
        let zeros = bm.trailing_zeros();
        let odd = bm >> zeros;
        if odd == 1 {
            return;
        }
        for shift in [52_u32, 53] {
            let inv = inverse(((1_u128 << (shift - zeros)) % (odd as u128)) as u64, odd);
            let lo = if shift == 52 { bm } else { 1_u64 << 52 };
            let hi = if shift == 52 {
                (1_u64 << 53) - 1
            } else {
                bm - 1
            };
            if lo > hi {
                continue;
            }
            for rem in [odd / 2, odd / 2 + 1] {
                let root = ((rem as u128 * inv as u128) % odd as u128) as u64;
                let candidate = root + lo.saturating_sub(root).div_ceil(odd) * odd;
                if candidate > hi {
                    continue;
                }
                for exponent in [-400_i32, -399, -1, 0, 1, 399, 400] {
                    for negative in [false, true] {
                        let bits = (((exponent + 1023) as u64) << 52)
                            | (candidate & FRACTION)
                            | ((negative as u64) << 63);
                        check(p, f64::from_bits(bits), s);
                        s.hard += 1;
                    }
                }
            }
        }
    }
    #[test]
    fn primitive_matches_exact_normal_oracle_and_exception_fallback() {
        use std::hint::black_box;
        let denominators: &[f64] = &[
            8.8541878128e-12,
            1.25663706212e-06,
            4.1099510688075054e-05,
            4.117647058823529e-05,
            4.12280701754386e-05,
            4.139092003381508e-05,
            4.143835616438356e-05,
            4.153387140598839e-05,
            4.156921938165305e-05,
            4.157894736842106e-05,
            4.1582965816633764e-05,
            4.158415841584159e-05,
            4.159027775013414e-05,
            4.1666666666666665e-05,
            4.166666666666667e-05,
            6.0869565217391306e-05,
            6.167150602707366e-05,
            6.176470588235295e-05,
            6.18421052631579e-05,
            6.185895741317418e-05,
            6.217618283580584e-05,
            6.220472440944882e-05,
            6.237113402061855e-05,
            6.237444872495064e-05,
            6.248037159723348e-05,
            6.25e-05,
            8.08290376865476e-05,
            8.103448275862069e-05,
            8.235294117647058e-05,
            8.23529411764706e-05,
            8.266606127033277e-05,
            8.278184006763016e-05,
            8.287671232876712e-05,
            8.292849321087353e-05,
            8.306774281197677e-05,
            8.315789473684212e-05,
            8.316593163326753e-05,
            8.333333333333333e-05,
            8.333333333333334e-05,
        ];
        let mut stats = Stats::default();
        let mut state = 0xd17b_315e_6f42_38a1;
        for &b in denominators {
            let p = Prepared::new(b);
            assert_eq!(oracle(1., b).unwrap().to_bits(), p.r.to_bits());
            for i in 0..150_000 {
                let bits = if i % 5 == 0 {
                    rng(&mut state)
                } else {
                    let e = 623 + rng(&mut state) % 801;
                    let m = rng(&mut state) & FRACTION;
                    let sign = rng(&mut state) & (1_u64 << 63);
                    sign | (e << 52) | m
                };
                check(&p, f64::from_bits(bits), &mut stats);
            }
            hard_cases(&p, &mut stats);
            for a in [
                0.,
                -0.,
                f64::MIN_POSITIVE,
                -f64::MIN_POSITIVE,
                f64::from_bits(1),
                f64::from_bits((1_u64 << 52) - 1),
                f64::MAX,
                -f64::MAX,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::from_bits(0x7ff0_0000_0000_0001),
            ] {
                check(&p, a, &mut stats)
            }
        }
        for _ in 0..1_000_000 {
            let b = f64::from_bits(
                ((623 + rng(&mut state) % 801) << 52) | (rng(&mut state) & FRACTION),
            );
            let a = f64::from_bits(
                ((623 + rng(&mut state) % 801) << 52)
                    | (rng(&mut state) & FRACTION)
                    | (rng(&mut state) & (1_u64 << 63)),
            );
            check(&Prepared::new(b), a, &mut stats);
        }
        for b in [
            0.,
            -0.,
            -1.,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ] {
            for a in [
                0.,
                -0.,
                1.,
                -1.,
                f64::MIN_POSITIVE,
                f64::from_bits(1),
                f64::MAX,
                f64::INFINITY,
                f64::NAN,
            ] {
                check(&Prepared::new(b), a, &mut stats)
            }
        }
        println!(
            "primitive cases={} fast={} fallback={} exact_u128={} errors={} naive_wrong={} near_halfway={}",
            stats.cases,
            stats.fast,
            stats.fallback,
            stats.oracle,
            stats.errors,
            stats.naive_wrong,
            stats.hard
        );
        assert_eq!(stats.errors, 0);
        assert!(
            stats.fast > 5_000_000 && stats.oracle > 6_000_000 && stats.naive_wrong > 1_000_000
        );
        let _ = black_box(stats.cases);
    }
    #[test]
    fn parameter_abi_and_positive_reciprocal_range_admission() {
        assert_eq!(core::mem::size_of::<FloquetCorrectDivView>(), 288);
        assert_eq!(core::mem::offset_of!(FloquetCorrectDivView, base), 0);
        assert_eq!(core::mem::offset_of!(FloquetCorrectDivView, inv_dx), 264);
        assert_eq!(core::mem::offset_of!(FloquetCorrectDivView, inv_dy), 272);
        assert_eq!(core::mem::offset_of!(FloquetCorrectDivView, inv_dz), 280);
        let mut base = [0; 31];
        base[0] = 7;
        base[1] = 11;
        base[2] = 64;
        for (axis, word) in base[3..6].iter_mut().enumerate() {
            *word = (0.0001 + (axis + 3) as f64 * 1e-6).to_bits();
        }
        let indexed = crate::floquet_indexed::parameter_words(&base).unwrap();
        let image = correct_parameter_words(&indexed).unwrap();
        assert_eq!(&image[..33], &indexed);
        for axis in 0..3 {
            assert_eq!(
                image[33 + axis],
                oracle(1., f64::from_bits(base[3 + axis]))
                    .unwrap()
                    .to_bits()
            );
        }
        let mut malformed = indexed;
        malformed[31] ^= 1;
        assert!(correct_parameter_words(&malformed).is_err());
        for b in [
            0.,
            -1.,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NAN,
            2_f64.powi(401),
            2_f64.powi(-401),
        ] {
            let mut bad = indexed;
            bad[3] = b.to_bits();
            assert!(correct_parameter_words(&bad).is_err());
        }
    }
    #[test]
    fn all_outer_floating_expressions_and_profile_recurrence_stay_verbatim() {
        fn tail<'a>(s: &'a str, field: &str, marker: &str) -> &'a str {
            let s = &s[s.find(field).unwrap()..];
            let s = &s[s.find(marker).unwrap()..];
            &s[..s.find("\n}\n").unwrap() + 3]
        }
        let old = include_str!("floquet_indexed.rs");
        let new = include_str!("floquet_correct_div.rs");
        for (field, marker) in [
            ("pub unsafe fn magnetic_item(", "        let dezdy ="),
            ("pub unsafe fn electric_item(", "        let dhydz ="),
        ] {
            // Only integer component/array addressing is scalarized. The
            // complete floating expression strings and update order stay exact.
            let actual = tail(new, field, marker)
                .replace("let [curl0, curl1, curl2] =", "let curl =")
                .replace(
                    "for c in 0..3 {\n            let curl = scalar_curl(c, curl0, curl1, curl2);",
                    "for (c, curl) in curl.into_iter().enumerate() {",
                )
                .replace("electric_component_pointer(v, c)", "v.e[c]");
            assert_eq!(tail(old, field, marker), actual);
        }
        assert_eq!(
            tail(old, "unsafe fn profile(", "unsafe fn profile("),
            tail(new, "unsafe fn profile(", "unsafe fn profile(")
        );
    }
    fn arithmetic_request(
        control: metaclaw_harp::floquet::contract::ModelKind,
        grid: [usize; 3],
    ) -> metaclaw_harp::floquet::contract::Request {
        use metaclaw_harp::floquet::contract::*;
        let [nx, ny, nz] = grid;
        let dx = 2.8e-3 / nx as f64;
        let dy = 2.8e-3 * 3_f64.sqrt() / ny as f64;
        let dz = 0.25e-3_f64;
        let dt = 0.8 / (C0 * (dx.recip().powi(2) + dy.recip().powi(2) + dz.recip().powi(2)).sqrt());
        let offset = C0 / 81e9 / 2.;
        // Internal arithmetic fixture: deliberately small transverse grid, not
        // an admitted physical-production request or convergence experiment.
        Request {
            case_id: "HEX_1P8MM".into(),
            control,
            geometry: Geometry {
                hole_mm: 1.8,
                pitch_mm: 2.8,
                lx_mm: 2.8,
                ly_mm: 2.8 * 3_f64.sqrt(),
                thickness_mm: 1.,
            },
            grid: Grid {
                nx,
                ny,
                nz,
                dx,
                dy,
                dz,
                z_min: -0.008,
            },
            mesh_max_mm: 0.7,
            cfl: 0.8,
            dt_s: dt,
            steps: 384,
            pulse_sigma_s: 30e-12,
            pulse_delay_s: 180e-12,
            pulse_carrier_hz: 81e9,
            frequencies_hz: vec![81e9],
            modes: vec![],
            port_offset_m: [offset; 2],
            measurement_z_m: [0.5e-3 + offset, -0.5e-3 - offset],
            reference_z_m: [0.5e-3, -0.5e-3],
            exterior: Exterior {
                source_gap_m: 1e-3,
                source_to_cpml_gap_m: 1e-3,
                cpml_cells: 8,
                cpml_order: 3,
                cpml_target_reflection: 1e-10,
                cpml_kappa_max: 5.,
                cpml_alpha_max_per_s: 1e10,
                cpml_thickness_m: 0.002,
                cpml_inner_z_m: [0.006, -0.006],
                cpml_outer_z_m: [0.008, -0.008],
            },
            resources: Resources {
                max_memory_bytes: 512 * 1024 * 1024,
                max_wall_seconds: 60.,
                frequency_chunk_size: 1,
            },
            raw: Default::default(),
        }
    }
    #[test]
    fn corrected_division_fields_match_cpu_bitwise_all_controls_sources_grids_and_initial_states() {
        use metaclaw_harp::floquet::{
            contract::ModelKind,
            solver::{Plan, State, incident_waveforms},
        };
        for grid in [[6, 8, 64], [7, 11, 64]] {
            for control in [
                ModelKind::Empty,
                ModelKind::Screen,
                ModelKind::SolidPec,
                ModelKind::SolidLossySlab,
            ] {
                let mut plan = Plan::new(arithmetic_request(control, grid)).unwrap();
                plan.set_threads(1).unwrap();
                let g = &plan.request.grid;
                let cells = g.cells();
                let (ca, cb, kinds) = plan.coefficient_arrays();
                let kinds: Vec<u8> = kinds.iter().flatten().map(|x| *x as u8).collect();
                let (pe, ph) = plan.profiles();
                let pe: Vec<f64> = pe.iter().flat_map(|a| [a.inv_kappa, a.b, a.c]).collect();
                let ph: Vec<f64> = ph.iter().flat_map(|a| [a.inv_kappa, a.b, a.c]).collect();
                for column in 0..4 {
                    let port = column / 2;
                    let (source_e, source_h) = incident_waveforms(&plan, port).unwrap();
                    assert!(source_e.iter().any(|a| a.abs() > 0.01));
                    for seeded in [false, true] {
                        let mut cpu = State::new(&plan);
                        if seeded {
                            for c in 0..3 {
                                for k in 1..g.nz {
                                    for ij in 0..g.nx * g.ny {
                                        let q = k * g.nx * g.ny + ij;
                                        cpu.e[c][q] = 1e-4 * ((q + c * cells) as f64 * 0.173).sin();
                                        cpu.h[c][q] =
                                            1e-4 / 377. * ((q + c * cells) as f64 * 0.219).cos();
                                    }
                                }
                            }
                        }
                        let mut e = cpu.e.clone();
                        let mut h = cpu.h.clone();
                        let mut he: [Vec<f64>; 2] = core::array::from_fn(|_| vec![0.; cells]);
                        let mut hh: [Vec<f64>; 2] = core::array::from_fn(|_| vec![0.; cells]);
                        let mut clock = 0_u64;
                        let view = FloquetView {
                            nx: g.nx,
                            ny: g.ny,
                            nz: g.nz,
                            dx: g.dx,
                            dy: g.dy,
                            dz: g.dz,
                            dt: plan.request.dt_s,
                            e: e.each_mut().map(|a| a.as_mut_ptr()),
                            h: h.each_mut().map(|a| a.as_mut_ptr()),
                            he: he.each_mut().map(|a| a.as_mut_ptr()),
                            hh: hh.each_mut().map(|a| a.as_mut_ptr()),
                            ca: ca.as_ptr(),
                            cb: cb.as_ptr(),
                            pe: pe.as_ptr(),
                            ph: ph.as_ptr(),
                            z_kinds: kinds.as_ptr(),
                            source_e: source_e.as_ptr(),
                            source_h: source_h.as_ptr(),
                            clock: &mut clock,
                            steps: plan.request.steps,
                            source_k: plan.source_k[port],
                            source_h_k: if port == 0 {
                                plan.source_k[port]
                            } else {
                                plan.source_k[port] - 1
                            },
                            polarization: column % 2,
                            direction: if port == 0 { -1. } else { 1. },
                            solid_pec: usize::from(control == ModelKind::SolidPec),
                        };
                        let indexed =
                            FloquetCorrectDivView::new(FloquetIndexedView::new(view).unwrap())
                                .unwrap();
                        for step in 0..plan.request.steps {
                            // SAFETY: All buffers are owned by this fixture and
                            // stages complete before the opposite-field reads.
                            unsafe {
                                for q in 0..cells {
                                    magnetic_item(&indexed, q);
                                }
                                for q in 0..cells {
                                    electric_item(&indexed, q);
                                }
                            }
                            cpu.step(&plan, column);
                            clock += 1;
                            if step % 32 == 0 || step + 1 == plan.request.steps {
                                for (component, (a, b)) in cpu
                                    .e
                                    .iter()
                                    .chain(&cpu.h)
                                    .zip(e.iter().chain(&h))
                                    .enumerate()
                                {
                                    for (q, (&a, &b)) in a.iter().zip(b).enumerate() {
                                        assert_eq!(
                                            a.to_bits(),
                                            b.to_bits(),
                                            "{grid:?} {control:?} col{column} seeded{seeded} step{step} field{component} q{q}"
                                        );
                                    }
                                }
                                for (component, (a, b)) in cpu
                                    .cpml_histories()
                                    .into_iter()
                                    .zip(he.iter().chain(&hh))
                                    .enumerate()
                                {
                                    for (q, (&a, &b)) in a.iter().zip(b).enumerate() {
                                        assert_eq!(
                                            a.to_bits(),
                                            b.to_bits(),
                                            "{grid:?} {control:?} col{column} seeded{seeded} step{step} CPML{component} q{q}"
                                        );
                                    }
                                }
                            }
                        }
                        assert_eq!(clock as usize, cpu.completed_steps);
                    }
                }
            }
        }
    }
}
