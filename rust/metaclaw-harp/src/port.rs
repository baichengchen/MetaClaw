//! Power-conjugate finite-port updates. All reductions and port state use FP64.

/// Scalar term used by either the CPU sequential or CUDA 256-lane reduction.
#[inline(always)]
pub fn uniform_term(u: f64, old_e: f64, free_e: f32, cb: f32) -> f64 {
    uniform_term_f64(u, old_e, f64::from(free_e), f64::from(cb))
}

#[inline(always)]
pub fn uniform_term_f64(u: f64, old_e: f64, free_e: f64, cb: f64) -> f64 {
    u * (old_e + free_e) / cb
}

#[inline(always)]
pub fn uniform_voltage(source: f64, resistance: f64, sum: f64, metric: f64) -> f64 {
    (source + resistance * sum) / (1. + 2. * resistance * metric)
}

#[inline(always)]
pub fn uniform_e(u: f64, voltage: f64, old_e: f64) -> f32 {
    uniform_e_f64(u, voltage, old_e) as f32
}

#[inline(always)]
pub fn uniform_e_f64(u: f64, voltage: f64, old_e: f64) -> f64 {
    2. * u * voltage - old_e
}

#[inline(always)]
pub fn uniform_state(state: &mut [f64; 5], voltage: f64, resistance: f64, source: f64) {
    state[0] = 2. * voltage - state[0];
    state[1] = voltage;
    state[2] = (source - voltage) / resistance;
    state[3] = source;
    state[4] += 1.;
}

/// Sequential rank-one midpoint resistor, including FP32 field-write rounding.
pub fn rank_one(
    indices: &[usize],
    g: &[f32],
    cb: &[f32],
    e: &mut [f32],
    resistance: f64,
    source: f64,
    state: &mut [f64; 5],
) {
    let (mut freev, mut beta) = (0., 0.);
    for j in 0..indices.len() {
        freev += f64::from(g[j]) * f64::from(e[indices[j]]);
        beta += f64::from(cb[indices[j]]) * f64::from(g[j]) * f64::from(g[j]);
    }
    let current = (source - 0.5 * (state[0] + freev)) / (resistance + 0.5 * beta);
    let mut newv = 0.;
    for j in 0..indices.len() {
        let i = indices[j];
        e[i] += (f64::from(cb[i]) * f64::from(g[j]) * current) as f32;
        newv += f64::from(g[j]) * f64::from(e[i]);
    }
    state[1] = 0.5 * (newv + state[0]);
    state[2] = current;
    state[0] = newv;
    state[3] = source;
    state[4] += 1.;
}

/// CUDA's specified reduction tree, useful for host replay of modal source math.
/// Each lane's input is its already accumulated j=lane+256*k partial sum.
#[inline(always)]
pub fn reduce_256(partial: &mut [f64; 256]) -> f64 {
    let mut stride = 128;
    while stride > 0 {
        for lane in 0..stride {
            partial[lane] += partial[lane + stride];
        }
        stride /= 2;
    }
    partial[0]
}
