//! Resident FP64 BiCGStab arithmetic and composed sparse-curl operator.
//! Every entry point takes one validated arena-owned descriptor. Kernels are
//! separate from time stepping and never mutate any transient state.
pub const LANES: usize = 65536;
pub const FOLD_LANES: usize = 256;
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Z {
    pub re: f64,
    pub im: f64,
}
impl Z {
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn add(self, b: Self) -> Self {
        Self::new(self.re + b.re, self.im + b.im)
    }
    pub fn sub(self, b: Self) -> Self {
        Self::new(self.re - b.re, self.im - b.im)
    }
    pub fn mul(self, b: Self) -> Self {
        Self::new(
            self.re * b.re - self.im * b.im,
            self.re * b.im + self.im * b.re,
        )
    }
    pub fn scale(self, b: f64) -> Self {
        Self::new(self.re * b, self.im * b)
    }
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    pub fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn div(self, b: Self) -> Self {
        if b.re.abs() >= b.im.abs() {
            let r = b.im / b.re;
            let d = b.re + b.im * r;
            Self::new((self.re + self.im * r) / d, (self.im - self.re * r) / d)
        } else {
            let r = b.re / b.im;
            let d = b.im + b.re * r;
            Self::new((self.re * r + self.im) / d, (self.im * r - self.re) / d)
        }
    }
    pub fn finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}
/// Sparse curls have disjoint row writes and validated indices. `part` has 256
/// complex elements. All vector extents are n or nh as their names imply.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OperatorView {
    pub n: usize,
    pub nh: usize,
    pub ch_rows: *const usize,
    pub ch_cols: *const usize,
    pub ch_values: *const Z,
    pub ce_rows: *const usize,
    pub ce_cols: *const usize,
    pub ce_values: *const Z,
    pub local: *const Z,
    pub port: *const f64,
    pub port_factor: Z,
    pub x: *const Z,
    pub h: *mut Z,
    pub y: *mut Z,
    pub part: *mut Z,
    pub folded: *mut Z,
    pub projection: *mut Z,
}
/// Vectors are distinct allocations, except immutable `b`/`inverse`.
/// `part` has 3*256 complex values and `scalars` has 10 complex values.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KrylovView {
    pub n: usize,
    pub tolerance: f64,
    pub b: *const Z,
    pub inverse: *const Z,
    pub x: *mut Z,
    pub ax: *const Z,
    pub r: *mut Z,
    pub rhat: *mut Z,
    pub p: *mut Z,
    pub phat: *mut Z,
    pub v: *mut Z,
    pub s: *mut Z,
    pub shat: *mut Z,
    pub t: *mut Z,
    pub part: *mut Z,
    pub folded: *mut Z,
    pub scalars: *mut Z,
}

// SAFETY of the helpers: the host validates all extents and nonaliasing writes;
// callers provide either distinct vector lanes, distinct partial lanes, or
// exactly one scalar lane. No helper uses atomics or cross-block synchronization.
pub unsafe fn port_partial(v: &OperatorView, lane: usize) {
    unsafe {
        let mut sum = Z::default();
        let mut i = lane;
        while i < v.n {
            sum = sum.add((*v.x.add(i)).scale(*v.port.add(i)));
            i += LANES;
        }
        *v.part.add(lane) = sum;
    }
}
pub unsafe fn port_sum(v: &OperatorView) {
    unsafe {
        let mut s = Z::default();
        for i in 0..FOLD_LANES {
            s = s.add(*v.folded.add(i));
        }
        *v.projection = s.mul(v.port_factor);
    }
}
pub unsafe fn curl_h(v: &OperatorView, i: usize) {
    unsafe {
        let mut z = Z::default();
        for p in *v.ch_rows.add(i)..*v.ch_rows.add(i + 1) {
            z = z.add((*v.ch_values.add(p)).mul(*v.x.add(*v.ch_cols.add(p))));
        }
        *v.h.add(i) = z;
    }
}
pub unsafe fn curl_e(v: &OperatorView, i: usize) {
    unsafe {
        let mut z = (*v.local.add(i))
            .mul(*v.x.add(i))
            .add((*v.projection).scale(*v.port.add(i)));
        for p in *v.ce_rows.add(i)..*v.ce_rows.add(i + 1) {
            z = z.add((*v.ce_values.add(p)).mul(*v.h.add(*v.ce_cols.add(p))));
        }
        *v.y.add(i) = z;
    }
}
unsafe fn sum(v: &KrylovView, slot: usize) -> Z {
    unsafe {
        let mut z = Z::default();
        for i in 0..FOLD_LANES {
            z = z.add(*v.folded.add(slot * FOLD_LANES + i));
        }
        z
    }
}
unsafe fn active(v: &KrylovView) -> bool {
    unsafe { (*v.scalars.add(7)).re == 0. }
}
pub unsafe fn initialize(v: &KrylovView, i: usize) {
    unsafe {
        let r = (*v.b.add(i)).sub(*v.ax.add(i));
        *v.r.add(i) = r;
        *v.rhat.add(i) = r;
        *v.p.add(i) = Z::default();
        *v.v.add(i) = Z::default();
    }
}
pub unsafe fn initial_partial(v: &KrylovView, lane: usize) {
    unsafe {
        let mut b = 0.;
        let mut r = 0.;
        let mut i = lane;
        while i < v.n {
            b += (*v.b.add(i)).norm2();
            r += (*v.r.add(i)).norm2();
            i += LANES;
        }
        *v.part.add(lane) = Z::new(b, 0.);
        *v.part.add(LANES + lane) = Z::new(r, 0.);
    }
}
pub unsafe fn initial_sum(v: &KrylovView) {
    unsafe {
        *v.scalars = Z::new(1., 0.);
        *v.scalars.add(1) = Z::new(1., 0.);
        *v.scalars.add(2) = Z::new(1., 0.);
        *v.scalars.add(5) = sum(v, 0);
        *v.scalars.add(6) = sum(v, 1);
        *v.scalars.add(8) = Z::default();
        let bb = (*v.scalars.add(5)).re;
        let rr = (*v.scalars.add(6)).re;
        *v.scalars.add(7) = Z::new(
            if !bb.is_finite() || bb <= 0. || !rr.is_finite() {
                2.
            } else if rr <= bb * v.tolerance * v.tolerance {
                1.
            } else {
                0.
            },
            0.,
        );
    }
}
pub unsafe fn rho_partial(v: &KrylovView, lane: usize) {
    unsafe {
        let mut z = Z::default();
        if active(v) {
            let mut i = lane;
            while i < v.n {
                z = z.add((*v.rhat.add(i)).conj().mul(*v.r.add(i)));
                i += LANES;
            }
        }
        *v.part.add(lane) = z;
    }
}
pub unsafe fn beta(v: &KrylovView) {
    unsafe {
        if !active(v) {
            return;
        }
        let rho = sum(v, 0);
        let old = *v.scalars;
        let omega = *v.scalars.add(2);
        let a = *v.scalars.add(1);
        let b = rho.div(old).mul(a.div(omega));
        if !b.finite() || rho.norm2() == 0. {
            *v.scalars.add(7) = Z::new(2., 0.);
            return;
        }
        *v.scalars.add(3) = rho;
        *v.scalars.add(4) = b;
    }
}
pub unsafe fn direction(v: &KrylovView, i: usize) {
    unsafe {
        if !active(v) {
            return;
        }
        let p = (*v.r.add(i))
            .add((*v.scalars.add(4)).mul((*v.p.add(i)).sub((*v.scalars.add(2)).mul(*v.v.add(i)))));
        *v.p.add(i) = p;
        *v.phat.add(i) = p.mul(*v.inverse.add(i));
    }
}
pub unsafe fn alpha_partial(v: &KrylovView, lane: usize) {
    unsafe {
        let mut z = Z::default();
        if active(v) {
            let mut i = lane;
            while i < v.n {
                z = z.add((*v.rhat.add(i)).conj().mul(*v.v.add(i)));
                i += LANES;
            }
        }
        *v.part.add(lane) = z;
    }
}
pub unsafe fn alpha(v: &KrylovView) {
    unsafe {
        if !active(v) {
            return;
        }
        let a = (*v.scalars.add(3)).div(sum(v, 0));
        if !a.finite() {
            *v.scalars.add(7) = Z::new(2., 0.);
        } else {
            *v.scalars.add(1) = a;
        }
    }
}
pub unsafe fn residual_s(v: &KrylovView, i: usize) {
    unsafe {
        if !active(v) {
            return;
        }
        let s = (*v.r.add(i)).sub((*v.scalars.add(1)).mul(*v.v.add(i)));
        *v.s.add(i) = s;
        *v.shat.add(i) = s.mul(*v.inverse.add(i));
    }
}
pub unsafe fn omega_partial(v: &KrylovView, lane: usize) {
    unsafe {
        let mut ts = Z::default();
        let mut tt = 0.;
        let mut ss = 0.;
        if active(v) {
            let mut i = lane;
            while i < v.n {
                let t = *v.t.add(i);
                let s = *v.s.add(i);
                ts = ts.add(t.conj().mul(s));
                tt += t.norm2();
                ss += s.norm2();
                i += LANES;
            }
        }
        *v.part.add(lane) = ts;
        *v.part.add(LANES + lane) = Z::new(tt, 0.);
        *v.part.add(2 * LANES + lane) = Z::new(ss, 0.);
    }
}
pub unsafe fn omega(v: &KrylovView) {
    unsafe {
        if !active(v) {
            return;
        }
        let ss = sum(v, 2).re;
        if ss <= (*v.scalars.add(5)).re * v.tolerance * v.tolerance {
            *v.scalars.add(2) = Z::default();
            *v.scalars.add(7) = Z::new(3., 0.);
            return;
        }
        let w = sum(v, 0).div(sum(v, 1));
        if !w.finite() || w.norm2() == 0. {
            *v.scalars.add(7) = Z::new(2., 0.);
        } else {
            *v.scalars.add(2) = w;
        }
    }
}
pub unsafe fn update(v: &KrylovView, i: usize) {
    unsafe {
        let status = (*v.scalars.add(7)).re;
        if status != 0. && status != 3. {
            return;
        }
        let a = *v.scalars.add(1);
        let w = *v.scalars.add(2);
        *v.x.add(i) = (*v.x.add(i))
            .add(a.mul(*v.phat.add(i)))
            .add(w.mul(*v.shat.add(i)));
        *v.r.add(i) = (*v.s.add(i)).sub(w.mul(*v.t.add(i)));
    }
}
pub unsafe fn iteration_done(v: &KrylovView) {
    unsafe {
        let s = (*v.scalars.add(7)).re;
        if s != 0. && s != 3. {
            return;
        }
        *v.scalars.add(8) = Z::new((*v.scalars.add(8)).re + 1., 0.);
        *v.scalars = *v.scalars.add(3);
        if s == 3. {
            *v.scalars.add(7) = Z::new(1., 0.);
        }
    }
}
pub unsafe fn true_partial(v: &KrylovView, lane: usize) {
    unsafe {
        let mut rr = 0.;
        let mut i = lane;
        while i < v.n {
            rr += (*v.b.add(i)).sub(*v.ax.add(i)).norm2();
            i += LANES;
        }
        *v.part.add(lane) = Z::new(rr, 0.);
    }
}
pub unsafe fn true_sum(v: &KrylovView) {
    unsafe {
        *v.scalars.add(6) = sum(v, 0);
    }
}
#[repr(C)]
pub struct FoldView {
    pub part: *const Z,
    pub folded: *mut Z,
    pub channels: usize,
}

/// Safety: buffers contain channels * LANES and channels * FOLD_LANES entries.
pub unsafe fn fold(v: &FoldView, i: usize) {
    unsafe {
        let channel = i / FOLD_LANES;
        let first = channel * LANES + (i % FOLD_LANES) * FOLD_LANES;
        let mut total = Z::default();
        for j in 0..FOLD_LANES {
            total = total.add(*v.part.add(first + j));
        }
        *v.folded.add(i) = total;
    }
}
#[repr(C)]
pub struct DotView {
    pub n: usize,
    pub a: *const Z,
    pub b: *const Z,
    pub part: *mut Z,
    pub folded: *const Z,
    pub result: *mut Z,
}

pub unsafe fn dot_partial(v: &DotView, lane: usize) {
    unsafe {
        let mut sum = Z::default();
        let mut i = lane;
        while i < v.n {
            sum = sum.add((*v.a.add(i)).conj().mul(*v.b.add(i)));
            i += LANES;
        }
        *v.part.add(lane) = sum;
    }
}
pub unsafe fn dot_sum(v: &DotView) {
    unsafe {
        let mut sum = Z::default();
        for i in 0..FOLD_LANES {
            sum = sum.add(*v.folded.add(i));
        }
        *v.result = sum;
    }
}

#[repr(C)]
pub struct AxpyView {
    pub n: usize,
    pub x: *mut Z,
    pub v: *const Z,
    pub coefficient: Z,
}
pub unsafe fn axpy(v: &AxpyView, i: usize) {
    unsafe {
        *v.x.add(i) = (*v.x.add(i)).add(v.coefficient.mul(*v.v.add(i)));
    }
}

#[repr(C)]
pub struct DftView {
    pub ne: usize,
    pub count: usize,
    pub field: *const f64,
    pub port: *const f64,
    pub frequency_dt: *const f64,
    pub phase: *mut Z,
    pub accum: *mut Z,
}

// Range reduction to [-pi/4, pi/4], with a binary64 Taylor polynomial.
// Avoids the FP32 approximate NVPTX sine and any libdevice dependency.
fn unit_phase(cycles: f64) -> Z {
    let frac = cycles - (cycles as u64) as f64;
    let quadrant = (4.0 * frac + 0.5) as u32;
    let x = core::f64::consts::TAU * (frac - quadrant as f64 * 0.25);
    let mut sin = x;
    let mut cos = 1.0;
    let mut ts = sin;
    let mut tc = cos;
    for k in 1..=9 {
        let i = (2 * k) as f64;
        ts *= -x * x / (i * (i + 1.0));
        tc *= -x * x / (i * (i - 1.0));
        sin += ts;
        cos += tc;
    }
    match quadrant & 3 {
        0 => Z::new(cos, -sin),
        1 => Z::new(-sin, -cos),
        2 => Z::new(-cos, sin),
        _ => Z::new(sin, cos),
    }
}

pub unsafe fn dft_phase(v: &DftView) {
    unsafe {
        let step = *v.port.add(4);
        for k in 0..v.count {
            *v.phase.add(k) = unit_phase(step * *v.frequency_dt.add(k));
        }
    }
}
pub unsafe fn dft_accumulate(v: &DftView, i: usize) {
    unsafe {
        let e = *v.field.add(i);
        for k in 0..v.count {
            let entry = v.accum.add(k * v.ne + i);
            *entry = (*entry).add((*v.phase.add(k)).scale(e));
        }
    }
}

macro_rules! kernel {
    ($name:ident,$view:ty,$fun:ident,$limit:expr) => {
        #[cfg(target_arch = "nvptx64")]
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(ptr: *const $view) {
            use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
            unsafe {
                let v = &*ptr;
                let i =
                    _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize;
                if i < ($limit)(v) {
                    $fun(v, i);
                }
            }
        }
    };
}
macro_rules! scalar {
    ($name:ident,$view:ty,$fun:ident) => {
        #[cfg(target_arch = "nvptx64")]
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(ptr: *const $view) {
            use core::arch::nvptx::{_block_idx_x, _thread_idx_x};
            unsafe {
                if _block_idx_x() == 0 && _thread_idx_x() == 0 {
                    $fun(&*ptr);
                }
            }
        }
    };
}
kernel!(
    sweep_port_partial,
    OperatorView,
    port_partial,
    |_: &OperatorView| LANES
);
scalar!(sweep_port_sum, OperatorView, port_sum);
kernel!(sweep_curl_h, OperatorView, curl_h, |v: &OperatorView| v.nh);
kernel!(sweep_curl_e, OperatorView, curl_e, |v: &OperatorView| v.n);
kernel!(
    sweep_initialize,
    KrylovView,
    initialize,
    |v: &KrylovView| v.n
);
kernel!(
    sweep_initial_partial,
    KrylovView,
    initial_partial,
    |_: &KrylovView| LANES
);
scalar!(sweep_initial_sum, KrylovView, initial_sum);
kernel!(
    sweep_rho_partial,
    KrylovView,
    rho_partial,
    |_: &KrylovView| LANES
);
scalar!(sweep_beta, KrylovView, beta);
kernel!(sweep_direction, KrylovView, direction, |v: &KrylovView| v.n);
kernel!(
    sweep_alpha_partial,
    KrylovView,
    alpha_partial,
    |_: &KrylovView| LANES
);
scalar!(sweep_alpha, KrylovView, alpha);
kernel!(
    sweep_residual_s,
    KrylovView,
    residual_s,
    |v: &KrylovView| v.n
);
kernel!(
    sweep_omega_partial,
    KrylovView,
    omega_partial,
    |_: &KrylovView| LANES
);
scalar!(sweep_omega, KrylovView, omega);
kernel!(sweep_update, KrylovView, update, |v: &KrylovView| v.n);
scalar!(sweep_iteration_done, KrylovView, iteration_done);
kernel!(
    sweep_true_partial,
    KrylovView,
    true_partial,
    |_: &KrylovView| LANES
);
scalar!(sweep_true_sum, KrylovView, true_sum);
kernel!(sweep_fold, FoldView, fold, |v: &FoldView| v.channels
    * FOLD_LANES);
kernel!(sweep_dot, DotView, dot_partial, |_: &DotView| LANES);
scalar!(sweep_dot_sum, DotView, dot_sum);
kernel!(sweep_axpy, AxpyView, axpy, |v: &AxpyView| v.n);
scalar!(sweep_dft_phase, DftView, dft_phase);
kernel!(
    sweep_dft_accumulate,
    DftView,
    dft_accumulate,
    |v: &DftView| v.ne
);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_stage_reduction_matches_sequential() {
        let n = 1_000_003;
        let a: Vec<_> = (0..n)
            .map(|i| {
                Z::new(
                    1.0 + ((i * 163) % 1031) as f64 / 1024.0,
                    ((i * 1297) % 4093) as f64 / 4096.0,
                )
            })
            .collect();
        let b: Vec<_> = a.iter().map(|z| z.mul(Z::new(0.8, -0.2))).collect();
        let mut part = vec![Z::default(); LANES];
        let mut folded = vec![Z::default(); FOLD_LANES];
        let mut result = Z::default();
        let dot = DotView {
            n,
            a: a.as_ptr(),
            b: b.as_ptr(),
            part: part.as_mut_ptr(),
            folded: folded.as_ptr(),
            result: &mut result,
        };
        let reduce = FoldView {
            part: part.as_ptr(),
            folded: folded.as_mut_ptr(),
            channels: 1,
        };
        unsafe {
            for lane in 0..LANES {
                dot_partial(&dot, lane);
            }
            for lane in 0..FOLD_LANES {
                fold(&reduce, lane);
            }
            dot_sum(&dot);
        }
        let reference = a
            .iter()
            .zip(b)
            .fold(Z::default(), |sum, (a, b)| sum.add(a.conj().mul(b)));
        assert!(result.sub(reference).norm2().sqrt() <= 1e-13 * reference.norm2().sqrt());
    }

    #[test]
    fn phase_clock_retains_double_precision() {
        for cycles in [0.0, 0.25, 0.78, 12.999, 18326.3123456789] {
            let actual = unit_phase(cycles);
            let (sin, cos) = (-core::f64::consts::TAU * f64::fract(cycles)).sin_cos();
            assert!((actual.re - cos).hypot(actual.im - sin) < 2e-15);
        }
    }
    #[test]
    fn complex_arithmetic_and_sparse_curl_match_reference() {
        let a = Z::new(3., 4.);
        let b = Z::new(-2., 1.);
        let c = a.div(b).mul(b);
        assert!((c.re - a.re).abs() < 1e-14 && (c.im - a.im).abs() < 1e-14);
        let rows = [0usize, 2, 4];
        let cols = [0usize, 1, 0, 1];
        let values = [
            Z::new(2., 0.),
            Z::new(-1., 0.),
            Z::new(0., 1.),
            Z::new(3., 0.),
        ];
        let x = [Z::new(1., 2.), Z::new(3., -1.)];
        let mut h = [Z::default(); 2];
        let mut y = [Z::default(); 2];
        let local = [Z::new(1., 0.); 2];
        let port = [1., 0.5];
        let mut part = vec![Z::default(); LANES];
        let mut folded = vec![Z::default(); FOLD_LANES];
        let mut projection = Z::default();
        let view = OperatorView {
            n: 2,
            nh: 2,
            ch_rows: rows.as_ptr(),
            ch_cols: cols.as_ptr(),
            ch_values: values.as_ptr(),
            ce_rows: rows.as_ptr(),
            ce_cols: cols.as_ptr(),
            ce_values: values.as_ptr(),
            local: local.as_ptr(),
            port: port.as_ptr(),
            port_factor: Z::new(0., 1.),
            x: x.as_ptr(),
            h: h.as_mut_ptr(),
            y: y.as_mut_ptr(),
            part: part.as_mut_ptr(),
            folded: folded.as_mut_ptr(),
            projection: &mut projection,
        };
        unsafe {
            for i in 0..LANES {
                port_partial(&view, i);
            }
            for i in 0..1 * FOLD_LANES {
                fold(
                    &FoldView {
                        part: view.part,
                        folded: view.folded,
                        channels: 1,
                    },
                    i,
                );
            }
            port_sum(&view);
            for i in 0..2 {
                curl_h(&view, i);
            }
            for i in 0..2 {
                curl_e(&view, i);
            }
        }
        for i in 0..2 {
            let mut expected = local[i].mul(x[i]).add(projection.scale(port[i]));
            for p in rows[i]..rows[i + 1] {
                expected = expected.add(values[p].mul(h[cols[p]]));
            }
            assert_eq!(y[i].re, expected.re);
            assert_eq!(y[i].im, expected.im);
        }
    }
    #[test]
    fn bicgstab_cpu_emulation_converges() {
        let n = 64;
        let b: Vec<_> = (0..n)
            .map(|i| Z::new(0.5 + 0.02 * i as f64, 0.1 - 0.013 * i as f64))
            .collect();
        let diagonal = Z::new(4.0, 0.5);
        let inverse = vec![Z::new(1., 0.).div(diagonal); n];
        let product = |x: &[Z], i: usize| {
            let mut y = diagonal.mul(x[i]);
            if i > 0 {
                y = y.sub(x[i - 1].scale(1.2));
            }
            if i + 1 < n {
                y = y.sub(x[i + 1]);
            }
            y
        };
        let mut x = vec![Z::new(0.1, -0.2); n];
        let mut ax = vec![Z::default(); n];
        let mut r = vec![Z::default(); n];
        let mut rh = vec![Z::default(); n];
        let mut p = vec![Z::default(); n];
        let mut ph = vec![Z::default(); n];
        let mut vv = vec![Z::default(); n];
        let mut s = vec![Z::default(); n];
        let mut sh = vec![Z::default(); n];
        let mut t = vec![Z::default(); n];
        let mut part = vec![Z::default(); LANES * 3];
        let mut folded = vec![Z::default(); FOLD_LANES * 3];
        let mut sc = [Z::default(); 10];
        for i in 0..n {
            ax[i] = product(&x, i);
        }
        let v = KrylovView {
            n,
            tolerance: 1e-12,
            b: b.as_ptr(),
            inverse: inverse.as_ptr(),
            x: x.as_mut_ptr(),
            ax: ax.as_ptr(),
            r: r.as_mut_ptr(),
            rhat: rh.as_mut_ptr(),
            p: p.as_mut_ptr(),
            phat: ph.as_mut_ptr(),
            v: vv.as_mut_ptr(),
            s: s.as_mut_ptr(),
            shat: sh.as_mut_ptr(),
            t: t.as_mut_ptr(),
            part: part.as_mut_ptr(),
            folded: folded.as_mut_ptr(),
            scalars: sc.as_mut_ptr(),
        };
        unsafe {
            for i in 0..n {
                initialize(&v, i);
            }
            for i in 0..LANES {
                initial_partial(&v, i);
            }
            for i in 0..2 * FOLD_LANES {
                fold(
                    &FoldView {
                        part: v.part,
                        folded: v.folded,
                        channels: 2,
                    },
                    i,
                );
            }
            initial_sum(&v);
            for _ in 0..n {
                if sc[7].re != 0.0 {
                    break;
                }
                for i in 0..LANES {
                    rho_partial(&v, i);
                }
                for i in 0..1 * FOLD_LANES {
                    fold(
                        &FoldView {
                            part: v.part,
                            folded: v.folded,
                            channels: 1,
                        },
                        i,
                    );
                }
                beta(&v);
                for i in 0..n {
                    direction(&v, i);
                }
                for i in 0..n {
                    vv[i] = product(&ph, i);
                }
                for i in 0..LANES {
                    alpha_partial(&v, i);
                }
                for i in 0..1 * FOLD_LANES {
                    fold(
                        &FoldView {
                            part: v.part,
                            folded: v.folded,
                            channels: 1,
                        },
                        i,
                    );
                }
                alpha(&v);
                for i in 0..n {
                    residual_s(&v, i);
                }
                for i in 0..n {
                    t[i] = product(&sh, i);
                }
                for i in 0..LANES {
                    omega_partial(&v, i);
                }
                for i in 0..3 * FOLD_LANES {
                    fold(
                        &FoldView {
                            part: v.part,
                            folded: v.folded,
                            channels: 3,
                        },
                        i,
                    );
                }
                omega(&v);
                for i in 0..n {
                    update(&v, i);
                }
                iteration_done(&v);
            }
        }
        let b_norm = b.iter().map(|z| z.norm2()).sum::<f64>().sqrt();
        let residual = (0..n)
            .map(|i| product(&x, i).sub(b[i]).norm2())
            .sum::<f64>()
            .sqrt()
            / b_norm;
        assert!(residual <= 1e-12, "{residual:e}");
        assert_eq!(sc[7].re, 1.);
        assert!(sc[8].re <= n as f64);
    }
}
