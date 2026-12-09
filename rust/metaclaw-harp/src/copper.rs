//! Passive rational surface-admittance recurrence. Twelve poles are supported
//! directly, while slice lengths retain the original general pole count.

/// Correct the already advanced electric field for the old copper memory.
#[inline(always)]
pub fn correct_e(e: f32, cb: f32, alpha: &[f64], coupling: &[f64], state: &[f64]) -> f32 {
    let mut memory = 0f64;
    for q in 0..alpha.len() {
        memory += 0.5 * coupling[q] * (1. + alpha[q]) * state[q];
    }
    e - (f64::from(cb) * memory) as f32
}

/// One surface/pole state, after the source has updated the new electric field.
#[inline(always)]
pub fn update_pole(
    alpha: f64,
    beta: f64,
    coupling: f64,
    old_q: f64,
    old_e: f64,
    new_e: f32,
) -> f64 {
    alpha * old_q + beta * coupling * (old_e + f64::from(new_e))
}

/// Joint trapezoidal elimination for one positive pole. Arithmetic order matches
/// copper.trapezoidal_coefficients; validation belongs to the host preparation.
#[inline(always)]
pub fn pole_coefficients(pole: f64, dt: f64) -> (f64, f64) {
    (
        (1. - dt * pole / 2.) / (1. + dt * pole / 2.),
        dt / (2. * (1. + dt * pole / 2.)),
    )
}
