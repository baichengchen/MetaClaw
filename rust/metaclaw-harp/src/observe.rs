//! Read-only observer primitives with distinct E=(n+1)dt and H=(n+1/2)dt clocks.

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

/// CSR scalar interpolation; coefficients already include state-to-SI factors.
#[inline(always)]
pub fn interpolate(field: &[f32], indices: &[usize], coefficients: &[f64]) -> f64 {
    let mut value = 0.;
    for q in 0..indices.len() {
        value += coefficients[q] * f64::from(field[indices[q]]);
    }
    value
}

/// Field and port accumulation: value * (trigonometric phase * dt).
#[inline(always)]
pub fn accumulate(sum: &mut Complex64, value: f64, phase_times_dt: Complex64) {
    sum.re += value * phase_times_dt.re;
    sum.im += value * phase_times_dt.im;
}

/// Power-monitor accumulation has the original (value * phase) * dt order.
#[inline(always)]
pub fn accumulate_surface(sum: &mut Complex64, value: f64, phase: Complex64, dt: f64) {
    sum.re += value * phase.re * dt;
    sum.im += value * phase.im * dt;
}

#[inline(always)]
pub fn phase_angle(frequency: f64, step: usize, dt: f64, magnetic: bool) -> f64 {
    let time = (step as f64 + if magnetic { 0.5 } else { 1. }) * dt;
    -core::f64::consts::TAU * frequency * time
}

#[cfg(feature = "std")]
pub fn phase(frequency: f64, step: usize, dt: f64, magnetic: bool) -> Complex64 {
    let angle = phase_angle(frequency, step, dt, magnetic);
    // Separate calls match the original host observer; no fast math.
    Complex64 {
        re: angle.cos(),
        im: angle.sin(),
    }
}
