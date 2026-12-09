//! Scalar numerics the port models share with NumPy/SciPy.

/// NumPy's float64 `add.reduce` on a contiguous array: the identity plus
/// pairwise summation (8 accumulators, 128-element blocks), so `np.sum`
/// results are reproduced bitwise.
pub fn pairwise_sum(values: &[f64]) -> f64 {
    0. + pairwise(values)
}

fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.;
        for &x in a {
            res += x;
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
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// Plain left-to-right sum (`for ... += ...` in the native code).
pub fn sequential_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.;
    for (x, y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

/// `np.argmin(abs(axis - value))`: first index of the smallest distance
/// (NumPy returns the first NaN when one occurs).
pub fn argmin_abs(axis: &[f64], value: f64) -> usize {
    let mut best = 0;
    let mut distance = f64::INFINITY;
    for (i, &x) in axis.iter().enumerate() {
        let d = (x - value).abs();
        if d.is_nan() {
            return i;
        }
        if i == 0 || d < distance {
            best = i;
            distance = d;
        }
    }
    best
}

/// `np.searchsorted(axis, value, side='left')`.
pub fn searchsorted_left(axis: &[f64], value: f64) -> usize {
    axis.iter().take_while(|&&x| x < value).count()
}

// Cephes ndtr.c coefficients, as used by scipy.special.erf/erfc. The digits
// are kept as published; the compiler rounds each to the same binary64.
#[allow(clippy::excessive_precision, reason = "Published Cephes digits")]
const ERFC_P: [f64; 9] = [
    2.461_969_814_735_305_125_24E-10,
    5.641_895_648_310_688_219_77E-1,
    7.463_210_564_422_699_126_87E0,
    4.863_719_709_856_813_666_14E1,
    1.965_208_329_560_770_982_42E2,
    5.264_451_949_954_773_586_31E2,
    9.345_285_271_719_576_075_40E2,
    1.027_551_886_895_157_102_72E3,
    5.575_353_353_693_993_275_26E2,
];
#[allow(clippy::excessive_precision, reason = "Published Cephes digits")]
const ERFC_Q: [f64; 8] = [
    1.322_819_511_547_449_925_08E1,
    8.670_721_408_859_897_423_29E1,
    3.549_377_788_878_198_910_62E2,
    9.757_085_017_432_054_897_53E2,
    1.823_909_166_879_097_362_89E3,
    2.246_337_608_187_109_817_92E3,
    1.656_663_091_941_613_501_82E3,
    5.575_353_408_177_276_755_46E2,
];
#[allow(clippy::excessive_precision, reason = "Published Cephes digits")]
const ERFC_R: [f64; 6] = [
    5.641_895_835_477_550_739_84E-1,
    1.275_366_707_599_781_044_16E0,
    5.019_050_422_511_804_774_14E0,
    6.160_210_979_930_535_851_95E0,
    7.409_742_699_504_489_391_60E0,
    2.978_866_653_721_002_406_70E0,
];
#[allow(clippy::excessive_precision, reason = "Published Cephes digits")]
const ERFC_S: [f64; 6] = [
    2.260_528_632_201_172_765_90E0,
    9.396_035_249_380_014_346_73E0,
    1.204_895_398_080_966_566_05E1,
    1.708_144_507_475_658_972_22E1,
    9.608_968_090_632_858_781_98E0,
    3.369_076_451_000_815_160_50E0,
];
#[allow(clippy::excessive_precision, reason = "Published Cephes digits")]
const ERF_T: [f64; 5] = [
    9.604_973_739_870_516_387_49E0,
    9.002_601_972_038_426_892_17E1,
    2.232_005_345_946_843_192_26E3,
    7.003_325_141_128_050_754_73E3,
    5.559_230_130_103_949_627_68E4,
];
#[allow(clippy::excessive_precision, reason = "Published Cephes digits")]
const ERF_U: [f64; 5] = [
    3.356_171_416_475_030_996_47E1,
    5.213_579_497_801_526_797_95E2,
    4.594_323_829_709_801_279_87E3,
    2.262_900_006_138_909_342_46E4,
    4.926_739_426_086_359_210_86E4,
];
#[allow(clippy::excessive_precision, reason = "Published Cephes digits")]
const MAXLOG: f64 = 7.097_827_128_933_839_968_43E2;

fn polevl(x: f64, coefficients: &[f64]) -> f64 {
    let mut ans = coefficients[0];
    for &c in &coefficients[1..] {
        ans = ans * x + c;
    }
    ans
}

fn p1evl(x: f64, coefficients: &[f64]) -> f64 {
    let mut ans = x + coefficients[0];
    for &c in &coefficients[1..] {
        ans = ans * x + c;
    }
    ans
}

/// Cephes `erf` (the scipy.special real-argument algorithm). It agrees with
/// SciPy to a few ulps; the CRT `exp` SciPy links can differ by one ulp.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0. {
        return -erf(-x);
    }
    if x.abs() > 1. {
        return 1. - erfc(x);
    }
    let z = x * x;
    x * polevl(z, &ERF_T) / p1evl(z, &ERF_U)
}

/// Cephes `erfc` (the scipy.special real-argument algorithm).
pub fn erfc(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = a.abs();
    if x < 1. {
        return 1. - erf(a);
    }
    let z = -a * a;
    let under = if a < 0. { 2. } else { 0. };
    if z < -MAXLOG {
        return under;
    }
    let z = z.exp();
    let (p, q) = if x < 8. {
        (polevl(x, &ERFC_P), p1evl(x, &ERFC_Q))
    } else {
        (polevl(x, &ERFC_R), p1evl(x, &ERFC_S))
    };
    let mut y = (z * p) / q;
    if a < 0. {
        y = 2. - y;
    }
    if y != 0. { y } else { under }
}
