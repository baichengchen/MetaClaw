//! Compact passive RLC corrections. One thread owns one complete element.
//! The host proves that every support is unique and disjoint from every port,
//! copper state and other element, and that all pointers belong to one arena.
use metaclaw_harp::{
    lumped::{Coefficients, State},
    observe::Complex64,
};

/// Shared FP32/FP64 descriptor; field/step pointers use the matching scalar type.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct View {
    pub e: *mut u8,
    pub offsets: *const usize,
    pub indices: *const usize,
    pub weights: *const f64,
    pub response: *const f64,
    pub coefficients: *const Coefficients,
    /// Two values per element: beta and the inverse companion denominator.
    pub metrics: *const f64,
    pub state: *mut State,
    pub old_voltage: *mut f64,
    pub dft: *mut Complex64,
    pub clock: *const f64,
    pub phase: *const Complex64,
    pub elements: usize,
    pub frequencies: usize,
    pub phase_scale: f64,
    /// Four midpoint values per element, refreshed by each correction.
    pub sample: *mut f64,
}

/// Rank-one port parameters followed by the disjoint lumped correction view.
#[repr(C)]
pub struct LumpedPortParams {
    pub port: crate::stage::PortParams,
    pub lumped: View,
}

/// Existing observers plus the lumped element-frequency accumulators.
#[repr(C)]
pub struct LumpedObserveParams {
    pub step: *const crate::StepDeviceView,
    pub base: usize,
    pub lumped: View,
    /// Explicit final word in the 19-word launch image.
    pub reserved: u64,
}

#[cfg(any(target_arch = "nvptx64", test))]
pub(crate) trait Scalar: Copy {
    fn f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
}
#[cfg(any(target_arch = "nvptx64", test))]
impl Scalar for f32 {
    fn f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}
#[cfg(any(target_arch = "nvptx64", test))]
impl Scalar for f64 {
    fn f64(self) -> f64 {
        self
    }
    fn from_f64(value: f64) -> Self {
        value
    }
}

/// # Safety
/// Host-validated `View` with one writer per element and disjoint E supports.
#[inline(always)]
#[cfg(any(target_arch = "nvptx64", test))]
pub(crate) unsafe fn correct<T: Scalar, const FUSED: bool>(v: &View, element: usize) {
    if element >= v.elements {
        return;
    }
    // SAFETY: Caller owns this element, its state and its complete E support.
    unsafe {
        let e = v.e.cast::<T>();
        let start = *v.offsets.add(element);
        let end = *v.offsets.add(element + 1);
        let mut free = 0.;
        for j in start..end {
            let edge = *v.indices.add(j);
            let b = *v.weights.add(j);
            free += b * (*e.add(edge)).f64();
        }
        let (sample, state) = if FUSED {
            let coefficients = *v.coefficients.add(element);
            let beta = *v.metrics.add(2 * element);
            let inverse_denom = *v.metrics.add(2 * element + 1);
            let old_voltage = *v.old_voltage.add(element);
            let mut state = *v.state.add(element);
            let sample = coefficients.solve_prepared(old_voltage, free, beta, inverse_denom, &mut state);
            (sample, state)
        } else {
            let sample = (*v.coefficients.add(element)).solve_prepared(
                *v.old_voltage.add(element),
                free,
                *v.metrics.add(2 * element),
                *v.metrics.add(2 * element + 1),
                &mut *v.state.add(element),
            );
            (sample, State::default())
        };
        let mut next = 0.;
        for j in start..end {
            let edge = *v.indices.add(j);
            let b = *v.weights.add(j);
            let value = (*e.add(edge)).f64() - *v.response.add(j) * sample.current_a;
            let stored = T::from_f64(value);
            *e.add(edge) = stored;
            next += b * if FUSED { stored.f64() } else { (*e.add(edge)).f64() };
        }
        if FUSED {
            *v.state.add(element) = state;
        }
        *v.old_voltage.add(element) = next;
        *v.sample.add(4 * element) = sample.voltage_v;
        *v.sample.add(4 * element + 1) = sample.current_a;
        *v.sample.add(4 * element + 2) = sample.resistor_voltage_v;
        *v.sample.add(4 * element + 3) = sample.resistor_current_a;
    }
}

/// # Safety
/// Correction and port stages have completed. The caller owns this validated
/// element-frequency pair and its four DFT slots.
#[inline(always)]
#[cfg(any(target_arch = "nvptx64", test))]
pub(crate) unsafe fn accumulate(v: &View, element: usize, f: usize) {
    // SAFETY: The caller owns all four DFT slots for this pair.
    unsafe {
        let step = *v.clock.add(4) as usize - 1;
        let phase = *v.phase.add(step * v.frequencies + f);
        let values = *v.sample.add(4 * element).cast::<[f64; 4]>();
        let target = v.dft.add((element * v.frequencies + f) * 4).cast::<[Complex64; 4]>();
        let old = *target;
        let new = accumulate_values(old, values, phase, v.phase_scale);
        *target = new;
    }
}

#[inline(always)]
#[cfg(any(target_arch = "nvptx64", test))]
fn accumulate_values(
    old: [Complex64; 4],
    values: [f64; 4],
    phase: Complex64,
    scale: f64,
) -> [Complex64; 4] {
    core::array::from_fn(|i| Complex64 {
        re: old[i].re + values[i] * (phase.re * scale),
        im: old[i].im + values[i] * (phase.im * scale),
    })
}

/// Initialize the old terminal voltage after an explicit nonzero field seed.
/// # Safety
/// Same ownership and bounds contract as `correct`.
#[inline(always)]
#[cfg(any(target_arch = "nvptx64", test))]
unsafe fn initialize<T: Scalar>(v: &View, element: usize) {
    if element >= v.elements {
        return;
    }
    // SAFETY: Only this element's old-voltage slot is written.
    unsafe {
        let e = v.e.cast::<T>();
        let mut voltage = 0.;
        for j in *v.offsets.add(element)..*v.offsets.add(element + 1) {
            voltage += *v.weights.add(j) * (*e.add(*v.indices.add(j))).f64();
        }
        *v.old_voltage.add(element) = voltage;
        let c = &*v.coefficients.add(element);
        if c.capacitor_is_terminal() {
            (*v.state.add(element)).capacitor_voltage_v = voltage;
        }
    }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    #[inline(always)]
    fn index() -> usize {
        // SAFETY: NVPTX special register reads have no memory effects.
        unsafe {
            core::arch::nvptx::_block_idx_x() as usize * core::arch::nvptx::_block_dim_x() as usize
                + core::arch::nvptx::_thread_idx_x() as usize
        }
    }
    #[inline(always)]
    unsafe fn element_block<T: Scalar>(v: &View) {
        // SAFETY: All participating lanes agree on the element and barrier.
        unsafe {
            let element = core::arch::nvptx::_block_idx_x() as usize;
            if element >= v.elements {
                return;
            }
            let lane = core::arch::nvptx::_thread_idx_x() as usize;
            if lane == 0 {
                correct::<T, false>(v, element);
            }
            core::arch::nvptx::_syncthreads();
            let mut f = lane;
            while f < v.frequencies {
                accumulate(v, element, f);
                f += core::arch::nvptx::_block_dim_x() as usize;
            }
        }
    }

    /// # Safety
    /// One block per validated, disjoint element after the port clock update.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_lumped_f32(v: *const View) {
        // SAFETY: Forward the validated block ownership contract.
        unsafe { element_block::<f32>(&*v) }
    }

    /// # Safety
    /// One block per validated, disjoint element after the port clock update.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_lumped_f64(v: *const View) {
        // SAFETY: Forward the validated block ownership contract.
        unsafe { element_block::<f64>(&*v) }
    }
    /// # Safety
    /// The host validates the descriptor and launches before the first step.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_lumped_initialize_f32(v: *const View) {
        // SAFETY: Forward the entrypoint's validated ownership contract.
        unsafe {
            initialize::<f32>(&*v, index());
        }
    }
    /// # Safety
    /// The host validates the descriptor and launches before the first step.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_lumped_initialize_f64(v: *const View) {
        // SAFETY: Forward the entrypoint's validated ownership contract.
        unsafe {
            initialize::<f64>(&*v, index());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::lumped::Topology;
    #[test]
    fn descriptor_abi_and_cpu_kernel_body_agree() {
        assert_eq!(core::mem::size_of::<View>(), 16 * 8);
        assert_eq!(core::mem::size_of::<Coefficients>(), 64);
        let c =
            Coefficients::new(Topology::Series, Some(50.), Some(1e-9), Some(1e-12), 1e-12).unwrap();
        let mut field = [0.3f64, 0.7];
        let cb = [0.01, 0.02];
        let offsets = [0usize, 2];
        let indices = [0usize, 1];
        let weights = [0.4, 0.6];
        let response = [cb[0] * weights[0], cb[1] * weights[1]];
        let beta = weights[0] * response[0] + weights[1] * response[1];
        let metrics = [beta, c.inverse_denominator(beta).unwrap()];
        let old = 0.25;
        let mut old_voltage = [old];
        let mut state = [State::default()];
        let mut dft = [Complex64::default(); 4];
        let mut samples = [0.; 4];
        let clock = [0., 0., 0., 0., 1.];
        let phase = [Complex64 { re: 0.8, im: -0.6 }];
        let v = View {
            e: field.as_mut_ptr().cast(),
            offsets: offsets.as_ptr(),
            indices: indices.as_ptr(),
            weights: weights.as_ptr(),
            response: response.as_ptr(),
            coefficients: &c,
            metrics: metrics.as_ptr(),
            state: state.as_mut_ptr(),
            old_voltage: old_voltage.as_mut_ptr(),
            dft: dft.as_mut_ptr(),
            clock: clock.as_ptr(),
            phase: phase.as_ptr(),
            elements: 1,
            frequencies: 1,
            phase_scale: 1e-12,
            sample: samples.as_mut_ptr(),
        };
        let mut expected_state = State::default();
        let sample = c.solve_prepared(
            old,
            weights[0] * field[0] + weights[1] * field[1],
            beta,
            metrics[1],
            &mut expected_state,
        );
        // SAFETY: The descriptor borrows live disjoint local arrays above.
        unsafe {
            correct::<f64, false>(&v, 0);
            accumulate(&v, 0, 0);
        }
        assert_eq!(state[0], expected_state);
        assert!((field[0] - (0.3 - cb[0] * weights[0] * sample.current_a)).abs() < 1e-16);
        assert!((field[1] - (0.7 - cb[1] * weights[1] * sample.current_a)).abs() < 1e-16);
        assert!((dft[1].re - sample.current_a * 0.8e-12).abs() < 1e-28);
        assert_eq!(
            old_voltage[0],
            weights[0] * field[0] + weights[1] * field[1]
        );
    }

    #[test]
    fn fused_source_reuses_rank_one_arithmetic_with_exact_state_bits() {
        use crate::stage::rank_one;
        let cases: [(&[usize], &[f32]); 2] = [
            (&[0, 3], &[0.75, -0.25]),
            (&[4, 1, 8, 3, 6, 0, 7, 2, 5], &[0.125, -0.25, 0.75, 0.2, 0.15, -0.1, 0.05, 0.03, 0.5]),
        ];
        let layout = metaclaw_harp::Layout::new([2, 2, 2]).unwrap();
        let n = layout.count(true);
        let source = 0.7;
        for (indices, weights) in cases {
            let n = n.max(indices.iter().copied().max().unwrap() + 1);
            let cb = vec![0.01f32; n];
            let mut actual: Vec<_> = (0..n).map(|i| (i as f32 - 2.) * 0.1).collect();
            let mut expected = actual.clone();
            let mut actual_state = [0.1, 0., 0., 0., 0.];
            let mut expected_state = actual_state;
            metaclaw_harp::port::rank_one(
                indices, weights, &cb, &mut expected, 50., source, &mut expected_state,
            );
            let (mut free, mut beta) = (0., 0.);
            for (&i, &g) in indices.iter().zip(weights) {
                let (free_term, beta_term) = rank_one::terms(g, actual[i], cb[i]);
                free += free_term;
                beta += beta_term;
            }
            let current = rank_one::current(source, 50., actual_state[0], free, beta);
            let mut voltage = 0.;
            for (&i, &g) in indices.iter().zip(weights) {
                let (next, term) = rank_one::commit(g, actual[i], cb[i], current);
                actual[i] = next;
                voltage += term;
            }
            rank_one::finish(&mut actual_state, voltage, current, source);
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(actual_state.map(f64::to_bits), expected_state.map(f64::to_bits));
        }
    }

    fn reference_trajectory<T: Scalar + metaclaw_harp::port_models::Real, const FUSED: bool>() {
        use metaclaw_harp::{
            lumped_runtime::Runtime, lumped_scene::PreparedElement, port_models::Real,
        };
        let dt = 1e-12;
        let frequencies = [0.9e9, 2.45e9, 7e9];
        let cb: Vec<T> = [1e-12, 1.1e-12, 0.9e-12, 1e-12, 1.2e-12, 1e-12]
            .iter()
            .map(|&v| <T as Real>::from_f64(v))
            .collect();
        let a =
            Coefficients::new(Topology::Series, Some(50.), Some(2e-9), Some(1e-12), dt).unwrap();
        let b =
            Coefficients::new(Topology::Parallel, Some(75.), Some(3e-9), Some(2e-12), dt).unwrap();
        let elements = vec![
            PreparedElement::from_pattern(
                "series",
                vec![0, 2],
                vec![1e5, -2e5],
                a,
                &[cb[0].to_f64(), cb[2].to_f64()],
            )
            .unwrap(),
            PreparedElement::from_pattern(
                "parallel",
                vec![1, 4],
                vec![-1.5e5, 0.7e5],
                b,
                &[cb[1].to_f64(), cb[4].to_f64()],
            )
            .unwrap(),
        ];
        let mut field: Vec<T> = [0.3, -0.2, 0.6, 0.25, -0.15, 0.75]
            .iter()
            .map(|&v| <T as Real>::from_f64(v))
            .collect();
        let mut reference_field = field.clone();
        let mut reference = Runtime::new(&elements, &cb, frequencies.len());
        reference.initialize(&elements, &reference_field);
        let offsets = [0usize, 2, 4];
        let indices = [0usize, 2, 1, 4];
        let weights: Vec<_> = elements
            .iter()
            .flat_map(|e| e.weights.iter().copied())
            .collect();
        let response: Vec<_> = elements
            .iter()
            .flat_map(|e| e.response.iter().copied())
            .collect();
        let coefficients: Vec<_> = elements.iter().map(|e| e.coefficients).collect();
        let metrics: Vec<_> = elements
            .iter()
            .flat_map(|e| [e.beta, e.inverse_denominator])
            .collect();
        let mut state = vec![State::default(); 2];
        let mut old_voltage = [0.; 2];
        let mut dft = vec![Complex64::default(); 2 * frequencies.len() * 4];
        let mut clock = [0.; 5];
        let mut samples = [0.; 8];
        let mut phase = Vec::new();
        for step in 0..70 {
            for &frequency in &frequencies {
                phase.push(metaclaw_harp::observe::phase(frequency, step, dt, true));
            }
        }
        let v = View {
            e: field.as_mut_ptr().cast(),
            offsets: offsets.as_ptr(),
            indices: indices.as_ptr(),
            weights: weights.as_ptr(),
            response: response.as_ptr(),
            coefficients: coefficients.as_ptr(),
            metrics: metrics.as_ptr(),
            state: state.as_mut_ptr(),
            old_voltage: old_voltage.as_mut_ptr(),
            dft: dft.as_mut_ptr(),
            clock: clock.as_ptr(),
            phase: phase.as_ptr(),
            elements: 2,
            frequencies: frequencies.len(),
            phase_scale: dt,
            sample: samples.as_mut_ptr(),
        };
        // SAFETY: Every pointer borrows a live array with the descriptor's exact extent.
        unsafe {
            for j in 0..2 {
                initialize::<T>(&v, j);
            }
        }
        for step in 0..70 {
            reference.begin(&elements, &reference_field);
            for j in 0..field.len() {
                let increment = ((step + 3 * j) as f64 * 0.7).sin() * 0.1;
                field[j] = <T as Real>::from_f64(field[j].to_f64() + increment);
                reference_field[j] = <T as Real>::from_f64(reference_field[j].to_f64() + increment);
            }
            clock[4] = (step + 1) as f64;
            reference.finish(&elements, &mut reference_field, &frequencies, step, dt);
            // SAFETY: Supports [0,2] and [1,4] are disjoint and all extents remain fixed.
            unsafe {
                for j in 0..2 {
                    correct::<T, FUSED>(&v, j);
                }
                for j in 0..2 {
                    for f in 0..frequencies.len() {
                        accumulate(&v, j, f);
                    }
                }
            }
            assert_eq!(
                field
                    .iter()
                    .map(|v| v.to_f64().to_bits())
                    .collect::<Vec<_>>(),
                reference_field
                    .iter()
                    .map(|v| v.to_f64().to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(state, reference.states);
            assert_eq!(old_voltage.as_slice(), reference.old_voltage);
            assert_eq!(dft, reference.dft);
        }
    }

    #[test]
    fn fp32_and_fp64_device_bodies_match_cpu_multielement_trajectory() {
        reference_trajectory::<f32, false>();
        reference_trajectory::<f64, false>();
        reference_trajectory::<f32, true>();
        reference_trajectory::<f64, true>();
    }

    #[test]
    fn accumulate_reordered_bits_equal() {
        let mut rng = 0x0735_d7b3_8a4e_2a65u64;
        let mut value = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let exponent = 993 + ((rng >> 48) % 61);
            f64::from_bits((rng & 0x800f_ffff_ffff_ffff) | (exponent << 52))
        };
        for _ in 0..10_000 {
            let mut old = core::array::from_fn(|_| Complex64 { re: value(), im: value() });
            let values = core::array::from_fn(|_| value());
            let phase = Complex64 { re: value(), im: value() };
            let scale = value();
            let new = accumulate_values(old, values, phase, scale);
            for (target, value) in old.iter_mut().zip(values) {
                target.re += value * (phase.re * scale);
                target.im += value * (phase.im * scale);
            }
            assert_eq!(new.map(|z| (z.re.to_bits(), z.im.to_bits())),
                old.map(|z| (z.re.to_bits(), z.im.to_bits())));
        }
    }
}
