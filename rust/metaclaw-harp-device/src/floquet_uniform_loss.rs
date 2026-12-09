//! Every-sample, every-support bitwise guard for lossless slab E-DFT storage.
//! No propagation, constitutive law or complex128 recurrence is changed.
use crate::floquet::FloquetView;

pub const NONFINITE: u32 = 1;
pub const BIT_MISMATCH: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UniformLossGuardView {
    pub yee: *const FloquetView,
    pub original_indices: *const usize,
    pub representative_indices: *const usize,
    pub support_group: *const u32,
    pub invalid: *mut u32,
    /// First invalid E sample number (step+1); zero means no violation.
    pub first_bad_step: *mut u64,
    pub supports: usize,
    pub guard_groups: usize,
    pub start_step: usize,
    pub end_step: usize,
}

/// Explicit 80-byte by-value ABI. Pointer ownership and map coverage are
/// independently validated by the native host's complete slab-support plan.
pub fn parameter_words(words: &[u64]) -> Result<[u64; 10], &'static str> {
    let out: [u64; 10] = words
        .try_into()
        .map_err(|_| "uniform loss guard requires 10 words")?;
    if out[..6].contains(&0)
        || out[6] == 0
        || out[6] > u64::from(u32::MAX)
        || out[7] != out[6].div_ceil(256)
        || out[8] > out[9]
    {
        return Err("invalid uniform loss guard pointer/extent/window");
    }
    Ok(out)
}

#[inline(always)]
unsafe fn electric_bits(v: &FloquetView, cells: usize, index: usize) -> u64 {
    let (field, cell) = if index >= 2 * cells {
        (v.e[2], index - 2 * cells)
    } else if index >= cells {
        (v.e[1], index - cells)
    } else {
        (v.e[0], index)
    };
    // SAFETY: Every flattened support/representative names one admitted E cell.
    unsafe { (*field.add(cell)).to_bits() }
}

/// # Safety
/// Complete canonical supports and exact map/representatives are host-validated.
/// One thread owns each sticky flag/time word. E is immutable after its stage.
#[inline(always)]
pub unsafe fn guard_item(p: &UniformLossGuardView, group: usize) {
    // SAFETY: Host admits all pointers, lengths, source clocks and unique writers.
    unsafe {
        if group >= p.guard_groups {
            return;
        }
        let v = &*p.yee;
        let step = *v.clock;
        if step >= v.steps as u64 || step < p.start_step as u64 || step >= p.end_step as u64 {
            return;
        }
        let cells = v.nx * v.ny * v.nz;
        let mut invalid = *p.invalid.add(group);
        let mut first = *p.first_bad_step.add(group);
        let mut support = group;
        while support < p.supports {
            let representative = *p.support_group.add(support) as usize;
            let bits = electric_bits(v, cells, *p.original_indices.add(support));
            let reference = electric_bits(v, cells, *p.representative_indices.add(representative));
            let mut reason = 0;
            if bits & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000
                || reference & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000
            {
                reason |= NONFINITE;
            }
            if bits != reference {
                reason |= BIT_MISMATCH;
            }
            if reason != 0 && first == 0 {
                first = step + 1;
            }
            invalid |= reason;
            // No early exit: every original support is checked each sample,
            // even after this unique writer has recorded a sticky violation.
            support += p.guard_groups;
        }
        *p.invalid.add(group) = invalid;
        *p.first_bad_step.add(group) = first;
    }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    /// # Safety
    /// Ordered after each sampled E stage, before the loss observer and clock.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_uniform_loss_guard(p: UniformLossGuardView) {
        // SAFETY: Read-only launch registers and host-admitted descriptor.
        unsafe {
            let group =
                _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize;
            guard_item(&p, group);
        }
    }
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod tests {
    use super::*;
    use crate::floquet::{self, LossDftView};
    use metaclaw_harp::observe::{self, Complex64};

    struct Fixture {
        e: [Vec<f64>; 3],
        indices: Vec<usize>,
        representatives: Vec<usize>,
        map: Vec<u32>,
        invalid: Vec<u32>,
        first: Vec<u64>,
        clock: u64,
        steps: usize,
    }
    impl Fixture {
        const NX: usize = 17;
        const NY: usize = 19;
        const NZ: usize = 5;
        fn cells() -> usize {
            Self::NX * Self::NY * Self::NZ
        }
        fn new() -> Self {
            let nxy = Self::NX * Self::NY;
            let cells = Self::cells();
            let mut indices = vec![];
            let mut representatives = vec![];
            let mut map = vec![];
            for (g, (c, z)) in [(0, 1), (1, 2), (2, 1)].into_iter().enumerate() {
                representatives.push(c * cells + z * nxy);
                for xy in 0..nxy {
                    indices.push(c * cells + z * nxy + xy);
                    map.push(g as u32);
                }
            }
            let groups = indices.len().div_ceil(256);
            let mut f = Self {
                e: core::array::from_fn(|_| vec![0.; cells]),
                indices,
                representatives,
                map,
                invalid: vec![0; groups],
                first: vec![0; groups],
                clock: 0,
                steps: 9,
            };
            f.uniform();
            f
        }
        fn uniform(&mut self) {
            let cells = Self::cells();
            for (i, &index) in self.indices.iter().enumerate() {
                self.e[index / cells][index % cells] =
                    0.75 + self.map[i] as f64 * 0.5 + self.clock as f64 * 0.03125;
            }
        }
        fn change(&mut self, support: usize, bits: u64) {
            let index = self.indices[support];
            self.e[index / Self::cells()][index % Self::cells()] = f64::from_bits(bits);
        }
        fn bits(&self, support: usize) -> u64 {
            let index = self.indices[support];
            self.e[index / Self::cells()][index % Self::cells()].to_bits()
        }
        fn view(&mut self) -> FloquetView {
            FloquetView {
                nx: Self::NX,
                ny: Self::NY,
                nz: Self::NZ,
                dx: 1.,
                dy: 1.,
                dz: 1.,
                dt: 2e-13,
                e: self.e.each_mut().map(|a| a.as_mut_ptr()),
                h: [core::ptr::null_mut(); 3],
                he: [core::ptr::null_mut(); 2],
                hh: [core::ptr::null_mut(); 2],
                ca: core::ptr::null(),
                cb: core::ptr::null(),
                pe: core::ptr::null(),
                ph: core::ptr::null(),
                z_kinds: core::ptr::null(),
                source_e: core::ptr::null(),
                source_h: core::ptr::null(),
                clock: &mut self.clock,
                steps: self.steps,
                source_k: 0,
                source_h_k: 0,
                polarization: 0,
                direction: -1.,
                solid_pec: 0,
            }
        }
        fn check(&mut self) {
            let v = self.view();
            let p = UniformLossGuardView {
                yee: &v,
                original_indices: self.indices.as_ptr(),
                representative_indices: self.representatives.as_ptr(),
                support_group: self.map.as_ptr(),
                invalid: self.invalid.as_mut_ptr(),
                first_bad_step: self.first.as_mut_ptr(),
                supports: self.indices.len(),
                guard_groups: self.invalid.len(),
                start_step: 0,
                end_step: self.steps,
            };
            for group in 0..self.invalid.len() + 3 {
                // SAFETY: Fixture owns all complete supports/maps and unique outputs.
                unsafe {
                    guard_item(&p, group);
                }
            }
        }
    }

    #[test]
    fn abi_bounds_and_complete_unique_strided_support_coverage() {
        assert_eq!(core::mem::size_of::<UniformLossGuardView>(), 80);
        assert_eq!(core::mem::align_of::<UniformLossGuardView>(), 8);
        assert_eq!(
            core::mem::offset_of!(UniformLossGuardView, first_bad_step),
            40
        );
        assert_eq!(core::mem::offset_of!(UniformLossGuardView, supports), 48);
        assert_eq!(core::mem::offset_of!(UniformLossGuardView, end_step), 72);
        let good = [1, 2, 3, 4, 5, 6, 969, 4, 0, 9];
        assert_eq!(parameter_words(&good).unwrap(), good);
        for (slot, value) in [(0, 0), (6, 0), (6, u64::MAX), (7, 0), (7, 3), (8, 10)] {
            let mut bad = good;
            bad[slot] = value;
            assert!(parameter_words(&bad).is_err());
        }
        assert!(parameter_words(&good[..9]).is_err());
        let mut max = good;
        max[6] = u64::from(u32::MAX);
        max[7] = max[6].div_ceil(256);
        assert!(parameter_words(&max).is_ok());
        for supports in [1_usize, 2, 255, 256, 257, 969, 65537] {
            let groups = supports.div_ceil(256);
            let mut visited = vec![0; supports];
            for g in 0..groups {
                for i in (g..supports).step_by(groups) {
                    visited[i] += 1;
                }
            }
            assert!(visited.iter().all(|&n| n == 1));
        }
    }

    #[test]
    fn one_ulp_first_middle_and_last_sample_remains_sticky_until_rhs_reset() {
        for bad_step in [0, 4, 8] {
            for support in [1, 484, 968] {
                let mut f = Fixture::new();
                assert_ne!(
                    f.indices[support],
                    f.representatives[f.map[support] as usize]
                );
                for step in 0..f.steps {
                    f.clock = step as u64;
                    f.uniform();
                    if step == bad_step {
                        f.change(support, f.bits(support) + 1);
                    }
                    f.check();
                    if step < bad_step {
                        assert!(f.invalid.iter().all(|&x| x == 0));
                    } else {
                        assert!(f.invalid.iter().any(|&x| x & BIT_MISMATCH != 0));
                        assert_eq!(
                            f.first.iter().copied().filter(|&v| v != 0).min(),
                            Some(bad_step as u64 + 1)
                        );
                    }
                }
                f.invalid.fill(0);
                f.first.fill(0);
                f.clock = 0;
                f.uniform();
                f.check();
                assert!(f.invalid.iter().all(|&x| x == 0));
                assert!(f.first.iter().all(|&x| x == 0));
            }
        }
    }

    #[test]
    fn nan_infinity_and_signed_zero_reject_even_with_equal_nan_payloads() {
        for bits in [
            f64::NAN.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
        ] {
            let mut f = Fixture::new();
            f.change(1, bits);
            f.check();
            assert!(f.invalid.iter().any(|&x| x & NONFINITE != 0));
            f.uniform();
            f.clock = 1;
            f.check();
            assert!(f.invalid.iter().any(|&x| x != 0));
            let mut f = Fixture::new();
            for i in 0..f.indices.len() {
                if f.map[i] == 0 {
                    f.change(i, bits);
                }
            }
            f.check();
            assert!(f.invalid.iter().any(|&x| x & NONFINITE != 0));
        }
        for changed in [0, 1] {
            let mut f = Fixture::new();
            for i in 0..f.indices.len() {
                if f.map[i] == 0 {
                    f.change(i, 0_f64.to_bits());
                }
            }
            f.change(changed, (-0_f64).to_bits());
            f.check();
            assert!(f.invalid.iter().any(|&x| x & BIT_MISMATCH != 0));
            assert!(f.invalid.iter().all(|&x| x & NONFINITE == 0));
        }
    }

    #[test]
    fn every_expanded_raw_dft_bit_matches_full_canonical_observer() {
        for frequencies in [1, 3, 96] {
            let mut f = Fixture::new();
            let dt = 2e-13;
            let phase: Vec<Complex64> = (0..f.steps)
                .flat_map(|step| {
                    (0..frequencies).map(move |fi| {
                        let p = observe::phase(77e9 + fi as f64 * 0.1e9, step, dt, false);
                        Complex64 {
                            re: p.re * dt,
                            im: p.im * dt,
                        }
                    })
                })
                .collect();
            let zero = Complex64 { re: 0., im: 0. };
            let mut full = vec![zero; f.indices.len() * frequencies];
            let mut compact = vec![zero; f.representatives.len() * frequencies];
            let v = f.view();
            let full_view = LossDftView {
                yee: &v,
                indices: f.indices.as_ptr(),
                phase_e: phase.as_ptr(),
                output: full.as_mut_ptr(),
                count: f.indices.len(),
                frequencies,
            };
            let compact_view = LossDftView {
                yee: &v,
                indices: f.representatives.as_ptr(),
                phase_e: phase.as_ptr(),
                output: compact.as_mut_ptr(),
                count: f.representatives.len(),
                frequencies,
            };
            for step in 0..f.steps {
                f.clock = step as u64;
                f.uniform();
                f.check();
                assert!(f.invalid.iter().all(|&v| v == 0));
                // SAFETY: Fixture owns complete arrays; both observers use
                // identical immutable fields/phase clocks and unique outputs.
                unsafe {
                    for t in 0..full.len() {
                        floquet::loss_dft_item(&full_view, t);
                    }
                    for t in 0..compact.len() {
                        floquet::loss_dft_item(&compact_view, t);
                    }
                }
                for fi in 0..frequencies {
                    for (i, &group) in f.map.iter().enumerate() {
                        let a = full[fi * f.indices.len() + i];
                        let b = compact[fi * f.representatives.len() + group as usize];
                        assert_eq!(
                            (a.re.to_bits(), a.im.to_bits()),
                            (b.re.to_bits(), b.im.to_bits()),
                            "nf{frequencies} step{step} support{i}"
                        );
                    }
                }
            }
        }
    }
}
