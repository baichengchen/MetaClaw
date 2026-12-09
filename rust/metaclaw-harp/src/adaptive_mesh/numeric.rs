//! numpy-compatible scalar and array primitives used by the adaptive mesh port.
//!
//! Each helper reproduces the operation order of the numpy 1.26 routine named
//! in its comment, so results are bitwise identical for finite inputs. NaN and
//! signed-zero tie behaviour follows the numpy scalar loops.
use nalgebra::Complex;

pub type C64 = Complex<f64>;

/// `np.finfo(float).eps`.
pub const EPS: f64 = f64::EPSILON;

/// numpy `minimum` scalar loop: NaN propagates, ties return the first operand.
#[inline]
pub fn np_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || a <= b { a } else { b }
}

/// numpy `maximum` scalar loop: NaN propagates, ties return the first operand.
#[inline]
pub fn np_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || a >= b { a } else { b }
}

/// Python builtin `max(a, b)` on floats: `b` only when `b > a`.
#[inline]
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python builtin `min(a, b)` on floats: `b` only when `b < a`.
#[inline]
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `np.searchsorted(a, v, side='left')`.
#[inline]
pub fn searchsorted_left(a: &[f64], v: f64) -> usize {
    a.partition_point(|x| *x < v)
}

/// `np.searchsorted(a, v, side='right')`.
#[inline]
pub fn searchsorted_right(a: &[f64], v: f64) -> usize {
    a.partition_point(|x| *x <= v)
}

/// `np.diff`.
pub fn diff(a: &[f64]) -> Vec<f64> {
    a.windows(2).map(|w| w[1] - w[0]).collect()
}

/// `np.min` of a nonempty array (NaN-propagating).
pub fn array_min(a: &[f64]) -> f64 {
    a.iter().copied().reduce(np_min).unwrap_or(f64::NAN)
}

/// `np.max` of a nonempty array (NaN-propagating).
pub fn array_max(a: &[f64]) -> f64 {
    a.iter().copied().reduce(np_max).unwrap_or(f64::NAN)
}

/// `np.ptp`.
pub fn ptp(a: &[f64]) -> f64 {
    array_max(a) - array_min(a)
}

/// `float(np.max(abs(a)))`.
pub fn max_abs(a: &[f64]) -> f64 {
    a.iter().map(|x| x.abs()).reduce(np_max).unwrap_or(f64::NAN)
}

/// `int(np.argmin(abs(nodes - value)))`: first minimal index.
pub fn argmin_distance(nodes: &[f64], value: f64) -> usize {
    let mut best = 0;
    let mut distance = f64::INFINITY;
    for (k, x) in nodes.iter().enumerate() {
        let d = (x - value).abs();
        // numpy argmin treats the first NaN as the minimum.
        if d.is_nan() {
            return k;
        }
        if d < distance {
            distance = d;
            best = k;
        }
    }
    best
}

/// `np.linspace(lo, hi, num)` with `endpoint=True` (scalar endpoints).
pub fn linspace(lo: f64, hi: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    let div = num - 1;
    let delta = hi - lo;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64).collect();
    if div > 0 {
        let step = delta / div as f64;
        if step == 0. {
            for v in &mut y {
                *v = *v / div as f64 * delta;
            }
        } else {
            for v in &mut y {
                *v *= step;
            }
        }
    } else {
        for v in &mut y {
            *v *= delta;
        }
    }
    for v in &mut y {
        *v += lo;
    }
    if num > 1 {
        y[num - 1] = hi;
    }
    y
}

/// `np.interp(x, xp, fp)` for one sample, with the default end values
/// `fp[0]` and `fp[-1]`; `xp` must be nondecreasing (numpy arr_interp).
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x.is_nan() {
        return x;
    }
    if n == 1 {
        // numpy's single-sample path: left, right and centre values coincide.
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    if x < xp[0] {
        return fp[0];
    }
    // binary_search_with_guess: the j with xp[j] <= x < xp[j + 1].
    let j = searchsorted_right(xp, x) - 1;
    if j == n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut value = slope * (x - xp[j]) + fp[j];
    if value.is_nan() {
        value = slope * (x - xp[j + 1]) + fp[j + 1];
        if value.is_nan() && fp[j] == fp[j + 1] {
            value = fp[j];
        }
    }
    value
}

/// `np.unique` of a float array: sorted, exact duplicates removed.
pub fn unique(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(|a, b| a.total_cmp(b));
    // numpy sorts -0.0 and 0.0 as equal; total_cmp orders -0.0 first, and the
    // equality-based dedup below keeps that first element.
    values.dedup_by(|b, a| *a == *b);
    values
}

/// `np.isin(value, set)` for floats: exact equality membership.
pub fn contains(set: &[f64], value: f64) -> bool {
    set.contains(&value)
}

/// numpy `pairwise_sum` of a contiguous float64 array (`np.sum`).
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.;
        for x in a {
            res += *x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// numpy complex `pairwise_sum` (`np.sum` of a contiguous complex128 array).
pub fn pairwise_sum_complex(a: &[C64]) -> C64 {
    // numpy counts doubles: n = 2 * len, blocks of four complex values.
    let n = 2 * a.len();
    if n < 8 {
        let (mut rr, mut ri) = (0., 0.);
        for x in a {
            rr += x.re;
            ri += x.im;
        }
        C64::new(rr, ri)
    } else if n <= 128 {
        let mut r = [0.; 8];
        for k in 0..4 {
            r[2 * k] = a[k].re;
            r[2 * k + 1] = a[k].im;
        }
        let mut i = 8;
        while i < n - (n % 8) {
            for k in 0..4 {
                r[2 * k] += a[i / 2 + k].re;
                r[2 * k + 1] += a[i / 2 + k].im;
            }
            i += 8;
        }
        let mut rr = (r[0] + r[2]) + (r[4] + r[6]);
        let mut ri = (r[1] + r[3]) + (r[5] + r[7]);
        while i < n {
            rr += a[i / 2].re;
            ri += a[i / 2].im;
            i += 2;
        }
        C64::new(rr, ri)
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        let left = pairwise_sum_complex(&a[..n2 / 2]);
        let right = pairwise_sum_complex(&a[n2 / 2..]);
        C64::new(left.re + right.re, left.im + right.im)
    }
}

/// CPython `complex.__truediv__` (`_Py_c_quot`); a zero divisor is an error.
pub fn py_complex_div(a: C64, b: C64) -> Option<C64> {
    let (abs_re, abs_im) = (b.re.abs(), b.im.abs());
    if abs_re >= abs_im {
        if abs_re == 0. {
            return None;
        }
        let ratio = b.im / b.re;
        let denom = b.re + b.im * ratio;
        Some(C64::new(
            (a.re + a.im * ratio) / denom,
            (a.im - a.re * ratio) / denom,
        ))
    } else if abs_im >= abs_re {
        let ratio = b.re / b.im;
        let denom = b.re * ratio + b.im;
        Some(C64::new(
            (a.re * ratio + a.im) / denom,
            (a.im * ratio - a.re) / denom,
        ))
    } else {
        // At least one NaN component.
        Some(C64::new(f64::NAN, f64::NAN))
    }
}

/// numpy complex128 `divide` scalar loop (Smith's algorithm with a reciprocal).
pub fn np_complex_div(a: C64, b: C64) -> C64 {
    let (abs_re, abs_im) = (b.re.abs(), b.im.abs());
    if abs_re >= abs_im {
        if abs_re == 0. && abs_im == 0. {
            return C64::new(a.re / abs_re, a.im / abs_im);
        }
        let rat = b.im / b.re;
        let scl = 1.0 / (b.re + b.im * rat);
        C64::new((a.re + a.im * rat) * scl, (a.im - a.re * rat) * scl)
    } else {
        let rat = b.re / b.im;
        let scl = 1.0 / (b.im + b.re * rat);
        C64::new((a.re * rat + a.im) * scl, (a.im * rat - a.re) * scl)
    }
}

/// numpy `abs` of a complex value (`npy_hypot`).
#[inline]
pub fn cabs(z: C64) -> f64 {
    z.re.hypot(z.im)
}

/// Real-times-complex as numpy computes it after promoting the real operand.
#[inline]
pub fn scale(a: f64, z: C64) -> C64 {
    C64::new(a * z.re - 0. * z.im, a * z.im + 0. * z.re)
}

/// Non-conjugated dot product (`a @ b` on complex vectors), sequential order.
pub fn dot(a: &[C64], b: &[C64]) -> C64 {
    let mut sum = C64::new(0., 0.);
    for (x, y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

/// `np.linalg.norm` of a complex vector (2-norm).
pub fn norm(a: &[C64]) -> f64 {
    let mut re = 0.;
    let mut im = 0.;
    for z in a {
        re += z.re * z.re;
        im += z.im * z.im;
    }
    (re + im).sqrt()
}
