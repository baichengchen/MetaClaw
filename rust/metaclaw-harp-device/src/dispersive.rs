//! Compact Debye ADE stages. One polarization value is stored per pole/edge;
//! the old electric endpoint is scratch shared by all poles on that edge.
//! The ordinary Yee coefficients already contain the trapezoidal denominator.
//! No full-grid index map, per-step allocation or host communication is used.

macro_rules! ade_view {
    ($view:ident, $scalar:ty, $snapshot:ident, $correct:ident, $update:ident) => {
        /// All pointers are in one context. Indices are unique, offsets form a
        /// checked CSR partition, and every edge/pole has exactly one writer.
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $view {
            pub e: *mut $scalar,
            pub indices: *const usize,
            pub offsets: *const usize,
            pub a: *const $scalar,
            pub b: *const $scalar,
            pub inverse_denominator: *const $scalar,
            pub polarization: *mut $scalar,
            pub old_e: *mut $scalar,
            pub count: usize,
        }

        /// Gather the previous integer-time E endpoint before the Yee update.
        /// # Safety
        /// The descriptor is admitted by the host and `j < count`.
        #[inline(always)]
        pub unsafe fn $snapshot(v: &$view, j: usize) {
            // SAFETY: The host binds unique, in-range field and scratch slots.
            unsafe {
                *v.old_e.add(j) = *v.e.add(*v.indices.add(j));
            }
        }

        /// Add the old-polarization part of Ampere's equation after Yee E.
        /// # Safety
        /// As the snapshot; all input polarization values precede this step.
        #[inline(always)]
        pub unsafe fn $correct(v: &$view, j: usize) {
            // SAFETY: CSR ranges and the unique edge output are host-validated.
            unsafe {
                let mut memory: $scalar = 0.;
                for k in *v.offsets.add(j)..*v.offsets.add(j + 1) {
                    memory += (1. - *v.a.add(k)) * *v.polarization.add(k);
                }
                *v.e.add(*v.indices.add(j)) += memory * *v.inverse_denominator.add(j);
            }
        }

        /// Commit polarization after all source/terminal E updates.
        /// # Safety
        /// As the snapshot; E and old-E are complete immutable endpoints.
        #[inline(always)]
        pub unsafe fn $update(v: &$view, j: usize) {
            // SAFETY: Disjoint CSR pole slices have exactly one writer each.
            unsafe {
                let endpoints = *v.e.add(*v.indices.add(j)) + *v.old_e.add(j);
                for k in *v.offsets.add(j)..*v.offsets.add(j + 1) {
                    *v.polarization.add(k) =
                        *v.a.add(k) * *v.polarization.add(k) + *v.b.add(k) * endpoints;
                }
            }
        }
    };
}

ade_view!(DispersionView32, f32, snapshot32, correct32, update32);
ade_view!(DispersionView64, f64, snapshot64, correct64, update64);

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    #[inline(always)]
    fn index() -> usize {
        // SAFETY: Read-only per-kernel special registers.
        unsafe { (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize }
    }
    macro_rules! entry {
        ($name:ident, $view:ident, $body:ident) => {
            /// # Safety
            /// The host owns and validates the compact descriptor for the
            /// whole ordered graph lifetime; one thread handles one edge.
            #[unsafe(no_mangle)]
            pub unsafe extern "ptx-kernel" fn $name(p: *const $view) {
                // SAFETY: Forwarded descriptor and unique-lane contract.
                unsafe {
                    let v = &*p;
                    let j = index();
                    if j < v.count {
                        $body(v, j);
                    }
                }
            }
        };
    }
    entry!(harp_dispersion_snapshot32, DispersionView32, snapshot32);
    entry!(harp_dispersion_correct32, DispersionView32, correct32);
    entry!(harp_dispersion_update32, DispersionView32, update32);
    entry!(harp_dispersion_snapshot64, DispersionView64, snapshot64);
    entry!(harp_dispersion_correct64, DispersionView64, correct64);
    entry!(harp_dispersion_update64, DispersionView64, update64);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_stages_keep_unlisted_edges_and_commit_after_source() {
        let mut e = [1., 2., 3.];
        let indices = [1usize];
        let offsets = [0usize, 2];
        let a = [0.4, 0.7];
        let b = [0.2, 0.1];
        let inverse = [0.75];
        let mut polarization = [0.5, -0.25];
        let mut old = [0.];
        let v = DispersionView64 {
            e: e.as_mut_ptr(),
            indices: indices.as_ptr(),
            offsets: offsets.as_ptr(),
            a: a.as_ptr(),
            b: b.as_ptr(),
            inverse_denominator: inverse.as_ptr(),
            polarization: polarization.as_mut_ptr(),
            old_e: old.as_mut_ptr(),
            count: 1,
        };
        // SAFETY: All arrays above satisfy the compact descriptor contract.
        unsafe {
            snapshot64(&v, 0);
            e[1] = 1.25; // The ordinary Yee update with admitted ca/cb.
            correct64(&v, 0);
            assert_eq!([e[0], e[2]], [1., 3.]);
            assert!((e[1] - 1.41875).abs() < 1e-14);
            e[1] += 0.3; // A terminal update must precede P commit.
            assert!((e[1] - 1.71875).abs() < 1e-14);
            update64(&v, 0);
        }
        assert_eq!(old, [2.]);
        assert!((polarization[0] - (0.4 * 0.5 + 0.2 * 3.71875)).abs() < 1e-14);
        assert!((polarization[1] - (0.7 * -0.25 + 0.1 * 3.71875)).abs() < 1e-14);
        assert_eq!(core::mem::size_of::<DispersionView32>(), 72);
        assert_eq!(core::mem::size_of::<DispersionView64>(), 72);
    }

    #[test]
    fn scalar_precisions_preserve_the_pole_dc_equilibrium() {
        macro_rules! equilibrium {
            ($ty:ty, $view:ident, $snapshot:ident, $correct:ident, $update:ident, $tol:expr) => {{
                let chi: $ty = 1.7;
                let a: [$ty; 1] = [0.8];
                let b: [$ty; 1] = [chi * (1. - a[0]) / 2.];
                let inverse = [1. / (1. + b[0])];
                let mut e: [$ty; 1] = [2.3];
                let mut p = [chi * e[0]];
                let mut old: [$ty; 1] = [0.];
                let indices = [0usize];
                let offsets = [0usize, 1];
                let v = $view {
                    e: e.as_mut_ptr(),
                    indices: indices.as_ptr(),
                    offsets: offsets.as_ptr(),
                    a: a.as_ptr(),
                    b: b.as_ptr(),
                    inverse_denominator: inverse.as_ptr(),
                    polarization: p.as_mut_ptr(),
                    old_e: old.as_mut_ptr(),
                    count: 1,
                };
                let initial = e[0];
                // SAFETY: Fixed one-edge arrays satisfy every descriptor extent.
                unsafe {
                    for _ in 0..100 {
                        $snapshot(&v, 0);
                        e[0] *= (1. - b[0]) * inverse[0];
                        $correct(&v, 0);
                        $update(&v, 0);
                    }
                }
                assert!((e[0] - initial).abs() < $tol);
                assert!((p[0] - chi * initial).abs() < 3. * $tol);
            }};
        }
        equilibrium!(f32, DispersionView32, snapshot32, correct32, update32, 2e-5);
        equilibrium!(
            f64,
            DispersionView64,
            snapshot64,
            correct64,
            update64,
            1e-13
        );
    }
}
