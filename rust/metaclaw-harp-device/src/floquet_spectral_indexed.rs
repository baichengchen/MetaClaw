//! Exact integer-address variant of canonical complex128 Floquet observers.
//!
//! No frequency loops, layout changes, floating scale changes or reassociation.
//! Every output retains one writer and the canonical step-by-step summation.
use crate::coordinate::Divider;
use crate::floquet::{LossDftView, PlaneDftView};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PlaneDftIndexedView {
    pub base: PlaneDftView,
    pub by_nxy: Divider,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LossDftIndexedView {
    pub base: LossDftView,
    pub by_count: Divider,
}

fn pack(divisor: u32) -> u64 {
    let reciprocal = if divisor == 1 {
        0
    } else {
        ((1_u64 << 32) / u64::from(divisor)) as u32
    };
    u64::from(divisor) | (u64::from(reciprocal) << 32)
}

fn extent(count: u64, frequencies: u64, channels: u64) -> Option<u32> {
    if count == 0 || frequencies == 0 {
        return None;
    }
    let total = count.checked_mul(frequencies)?.checked_mul(channels)?;
    if total > u64::from(u32::MAX) {
        return None;
    }
    Some(count as u32)
}

/// Append Divider(Nxy) to the canonical 72-byte plane descriptor image.
/// All pointers, monitor coordinates and source clocks stay unchanged.
pub fn plane_parameter_words(base: &[u64], nxy: usize) -> Result<[u64; 10], &'static str> {
    if base.len() != 9 {
        return Err("indexed plane descriptor must contain 9 words");
    }
    let divisor = extent(nxy as u64, base[6], 12)
        .ok_or("indexed plane output exceeds positive u32 extent")?;
    let mut out = [0; 10];
    out[..9].copy_from_slice(base);
    out[9] = pack(divisor);
    Ok(out)
}

/// Append Divider(count) to the canonical 48-byte sparse loss descriptor.
/// Zero-support observers are skipped by the host and cannot be launched.
pub fn loss_parameter_words(base: &[u64]) -> Result<[u64; 7], &'static str> {
    if base.len() != 6 {
        return Err("indexed loss descriptor must contain 6 words");
    }
    let divisor =
        extent(base[4], base[5], 1).ok_or("indexed loss output exceeds positive u32 extent")?;
    let mut out = [0; 7];
    out[..6].copy_from_slice(base);
    out[6] = pack(divisor);
    Ok(out)
}

#[inline(always)]
fn plane_coordinates(divider: Divider, t: u32) -> (usize, usize, usize, usize) {
    let (slot, xy) = divider.quotient_remainder(t);
    let slot = slot as usize;
    (xy as usize, slot % 6, (slot / 6) % 2, slot / 12)
}

/// Sparse source indices always name one of three admitted E arrays.
#[inline(always)]
fn loss_coordinates(index: usize, cells: usize) -> (usize, usize) {
    if index >= 2 * cells {
        (2, index - 2 * cells)
    } else if index >= cells {
        (1, index - cells)
    } else {
        (0, index)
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
binary!(mul, "mul.rn.f64", *);

/// # Safety
/// Exact Nxy divider and all canonical plane/phase/output bounds are admitted.
pub unsafe fn plane_dft_item(indexed: &PlaneDftIndexedView, t: usize) {
    // SAFETY: One uniquely owned output, immutable fields and actual clocks.
    unsafe {
        let p = &indexed.base;
        let v = &*p.yee;
        let step = *v.clock as usize;
        let nxy = v.nx * v.ny;
        if t >= p.frequencies * 12 * nxy
            || step >= v.steps
            || step < p.start_step
            || step >= p.end_step
        {
            return;
        }
        let (xy, channel, port, frequency) = plane_coordinates(indexed.by_nxy, t as u32);
        let k = if port == 0 {
            p.monitor_k[0]
        } else {
            p.monitor_k[1]
        };
        let value = match channel {
            0 => *v.e[0].add(k * nxy + xy),
            1 => *v.e[1].add(k * nxy + xy),
            2 => *v.h[0].add(k * nxy + xy),
            3 => *v.h[1].add(k * nxy + xy),
            4 => *v.h[0].add((k - 1) * nxy + xy),
            _ => *v.h[1].add((k - 1) * nxy + xy),
        };
        let phase = if channel < 2 { p.phase_e } else { p.phase_h };
        let phase = *phase.add(step * p.frequencies + frequency);
        let output = &mut *p.output.add(t);
        output.re = add(output.re, mul(value, phase.re));
        output.im = add(output.im, mul(value, phase.im));
    }
}

/// # Safety
/// Exact support-count divider and three-component E indices are admitted.
pub unsafe fn loss_dft_item(indexed: &LossDftIndexedView, t: usize) {
    // SAFETY: One uniquely owned output, immutable support and actual E clock.
    unsafe {
        let p = &indexed.base;
        let v = &*p.yee;
        let step = *v.clock as usize;
        if t >= p.count * p.frequencies || step >= v.steps {
            return;
        }
        let (frequency, support) = indexed.by_count.quotient_remainder(t as u32);
        let (frequency, support) = (frequency as usize, support as usize);
        let cells = v.nx * v.ny * v.nz;
        let index = *p.indices.add(support);
        let (component, cell) = loss_coordinates(index, cells);
        let field = match component {
            0 => v.e[0],
            1 => v.e[1],
            _ => v.e[2],
        };
        let value = *field.add(cell);
        let phase = *p.phase_e.add(step * p.frequencies + frequency);
        let output = &mut *p.output.add(t);
        output.re = add(output.re, mul(value, phase.re));
        output.im = add(output.im, mul(value, phase.im));
    }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    #[inline(always)]
    fn index() -> usize {
        // SAFETY: Read-only launch registers; host admits a u32 output count.
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize }
    }
    /// # Safety
    /// Host admitted all extents, exact integer descriptor and output ownership.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_plane_dft_indexed(p: PlaneDftIndexedView) {
        // SAFETY: Ordered fields are immutable and each output has one writer.
        unsafe {
            plane_dft_item(&p, index());
        }
    }
    /// # Safety
    /// Host admitted all extents, three-component support and output ownership.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_loss_dft_indexed(p: LossDftIndexedView) {
        // SAFETY: Ordered fields are immutable and each output has one writer.
        unsafe {
            loss_dft_item(&p, index());
        }
    }
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod tests {
    use super::*;
    use crate::floquet::{self, FloquetView};
    use metaclaw_harp::observe::{self, Complex64};

    #[test]
    fn descriptor_images_offsets_and_admission() {
        assert_eq!(core::mem::size_of::<PlaneDftIndexedView>(), 80);
        assert_eq!(core::mem::size_of::<LossDftIndexedView>(), 56);
        assert_eq!(core::mem::offset_of!(PlaneDftIndexedView, base), 0);
        assert_eq!(core::mem::offset_of!(PlaneDftIndexedView, by_nxy), 72);
        assert_eq!(core::mem::offset_of!(LossDftIndexedView, base), 0);
        assert_eq!(core::mem::offset_of!(LossDftIndexedView, by_count), 48);
        let plane = [0x1000, 17, 3, 0x2000, 0x3000, 0x4000, 64, 2, 90];
        let encoded = plane_parameter_words(&plane, 77).unwrap();
        assert_eq!(&encoded[..9], &plane);
        assert_eq!(encoded[9], pack(77));
        let loss = [0x1000, 0x2000, 0x3000, 0x4000, 19, 64];
        let encoded = loss_parameter_words(&loss).unwrap();
        assert_eq!(&encoded[..6], &loss);
        assert_eq!(encoded[6], pack(19));
        assert!(plane_parameter_words(&plane[..8], 77).is_err());
        assert!(plane_parameter_words(&plane, 0).is_err());
        assert!(plane_parameter_words(&plane, usize::MAX).is_err());
        assert!(loss_parameter_words(&loss[..5]).is_err());
        assert!(loss_parameter_words(&[0; 6]).is_err());
        let mut maximal_loss = loss;
        maximal_loss[4] = u64::from(u32::MAX);
        maximal_loss[5] = 1;
        assert!(loss_parameter_words(&maximal_loss).is_ok());
        maximal_loss[5] = 2;
        assert!(loss_parameter_words(&maximal_loss).is_err());
        let mut maximal_plane = plane;
        maximal_plane[6] = 1;
        assert!(plane_parameter_words(&maximal_plane, u32::MAX as usize / 12).is_ok());
        assert!(plane_parameter_words(&maximal_plane, u32::MAX as usize / 12 + 1).is_err());
        assert_eq!(pack(1), 1);
    }

    #[test]
    fn integer_addresses_match_canonical_at_extremes_and_transitions() {
        for (nxy, frequencies) in [
            (1, 1),
            (3, 64),
            (77, 81),
            (250040, 64),
            (u32::MAX as usize / 12, 1),
        ] {
            let count = 12 * nxy * frequencies;
            let divider = Divider::new(nxy as u32).unwrap();
            let mut state = 0_u32;
            for sample in 0..1024 {
                let t = match sample {
                    0 => 0,
                    1 => count - 1,
                    2 => nxy - 1,
                    3 => nxy,
                    _ => {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        state as usize % count
                    }
                };
                assert_eq!(
                    plane_coordinates(divider, t as u32),
                    (t % nxy, (t / nxy) % 6, (t / (nxy * 6)) % 2, t / (nxy * 12))
                );
            }
        }
        for cells in [1, 7, 509, u32::MAX as usize] {
            for component in 0..3 {
                for cell in [0, cells / 2, cells - 1] {
                    let index = component * cells + cell;
                    assert_eq!(
                        loss_coordinates(index, cells),
                        (index / cells, index % cells)
                    );
                }
            }
        }
    }

    #[test]
    fn complex128_operation_trees_remain_verbatim() {
        fn tail<'a>(s: &'a str, field: &str) -> &'a str {
            let s = &s[s.find(field).unwrap()..];
            let s = &s[s.find("        let phase =").unwrap()..];
            &s[..s.find("\n}\n").unwrap() + 3]
        }
        let canonical = include_str!("floquet.rs");
        let indexed = include_str!("floquet_spectral_indexed.rs");
        for field in [
            "pub unsafe fn plane_dft_item(",
            "pub unsafe fn loss_dft_item(",
        ] {
            assert_eq!(tail(canonical, field), tail(indexed, field));
        }
        fn helper(s: &str) -> &str {
            let s = &s[s.find("macro_rules! binary").unwrap()..];
            &s[..s.find("binary!(add").unwrap()]
        }
        assert_eq!(helper(canonical), helper(indexed));
    }

    #[test]
    fn all_samples_frequencies_ports_and_loss_components_match_canonical_bits() {
        for [nx, ny, nz] in [[3, 5, 7], [1, 2, 4]] {
            for frequencies in [1, 3, 64] {
                let nxy = nx * ny;
                let cells = nxy * nz;
                let steps = 13;
                let mut clock = 0;
                let mut e: [Vec<f64>; 3] = core::array::from_fn(|_| vec![0.; cells]);
                let mut h: [Vec<f64>; 3] = core::array::from_fn(|_| vec![0.; cells]);
                let dt = 2e-13;
                let phase = |magnetic| {
                    (0..steps)
                        .flat_map(|step| {
                            (0..frequencies).map(move |fi| {
                                let p =
                                    observe::phase(77e9 + fi as f64 * 0.1e9, step, dt, magnetic);
                                Complex64 {
                                    re: p.re * dt,
                                    im: p.im * dt,
                                }
                            })
                        })
                        .collect::<Vec<_>>()
                };
                let phase_e = phase(false);
                let phase_h = phase(true);
                let v = FloquetView {
                    nx,
                    ny,
                    nz,
                    dx: 0.13,
                    dy: 0.17,
                    dz: 0.23,
                    dt,
                    e: e.each_mut().map(|a| a.as_mut_ptr()),
                    h: h.each_mut().map(|a| a.as_mut_ptr()),
                    he: [core::ptr::null_mut(); 2],
                    hh: [core::ptr::null_mut(); 2],
                    ca: core::ptr::null(),
                    cb: core::ptr::null(),
                    pe: core::ptr::null(),
                    ph: core::ptr::null(),
                    z_kinds: core::ptr::null(),
                    source_e: core::ptr::null(),
                    source_h: core::ptr::null(),
                    clock: &mut clock,
                    steps,
                    source_k: 0,
                    source_h_k: 0,
                    polarization: 0,
                    direction: -1.,
                    solid_pec: 0,
                };
                let zero = Complex64 { re: 0., im: 0. };
                let mut plane = vec![zero; 12 * nxy * frequencies];
                let mut plane_indexed = plane.clone();
                let plane_view = PlaneDftView {
                    yee: &v,
                    monitor_k: [nz - 2, 1],
                    phase_e: phase_e.as_ptr(),
                    phase_h: phase_h.as_ptr(),
                    output: plane.as_mut_ptr(),
                    frequencies,
                    start_step: 2,
                    end_step: 11,
                };
                let indexed_plane = PlaneDftIndexedView {
                    base: PlaneDftView {
                        output: plane_indexed.as_mut_ptr(),
                        ..plane_view
                    },
                    by_nxy: Divider::new(nxy as u32).unwrap(),
                };
                // Every cell of every E component participates; ordering is retained.
                let indices: Vec<usize> = (0..3 * cells).collect();
                let mut loss = vec![zero; indices.len() * frequencies];
                let mut loss_indexed = loss.clone();
                let loss_view = LossDftView {
                    yee: &v,
                    indices: indices.as_ptr(),
                    phase_e: phase_e.as_ptr(),
                    output: loss.as_mut_ptr(),
                    count: indices.len(),
                    frequencies,
                };
                let indexed_loss = LossDftIndexedView {
                    base: LossDftView {
                        output: loss_indexed.as_mut_ptr(),
                        ..loss_view
                    },
                    by_count: Divider::new(indices.len() as u32).unwrap(),
                };
                for step in 0..=steps {
                    clock = step as u64;
                    for c in 0..3 {
                        for q in 0..cells {
                            e[c][q] = ((2 * q + 13 * c + 17 * step) % 127) as f64 + 0.5;
                            h[c][q] = -(((3 * q + 19 * c + 23 * step) % 131) as f64 + 0.25) / 377.;
                        }
                    }
                    // SAFETY: All arrays are fixture-owned; outputs have one
                    // writer, and each observer reads immutable current fields.
                    unsafe {
                        for t in 0..plane.len() + 3 {
                            floquet::plane_dft_item(&plane_view, t);
                            plane_dft_item(&indexed_plane, t);
                        }
                        for t in 0..loss.len() + 3 {
                            floquet::loss_dft_item(&loss_view, t);
                            loss_dft_item(&indexed_loss, t);
                        }
                    }
                    for (family, a, b) in [
                        ("plane", &plane, &plane_indexed),
                        ("loss", &loss, &loss_indexed),
                    ] {
                        for (t, (a, b)) in a.iter().zip(b).enumerate() {
                            assert_eq!(
                                (a.re.to_bits(), a.im.to_bits()),
                                (b.re.to_bits(), b.im.to_bits()),
                                "{nx}x{ny}x{nz} nf{frequencies} step{step} {family} sample{t}"
                            );
                        }
                    }
                }
                assert_eq!(clock, steps as u64);
                assert!(plane.iter().all(|v| v.re != 0. && v.im != 0.));
                assert!(loss.iter().all(|v| v.re != 0. && v.im != 0.));
            }
        }
    }
}
