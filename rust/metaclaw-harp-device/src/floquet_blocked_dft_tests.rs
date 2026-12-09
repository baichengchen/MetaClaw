use super::*;
use crate::floquet::{LossDftView, PlaneDftView};
use crate::floquet_spectral_indexed::{loss_dft_item, plane_dft_item};
use metaclaw_harp::observe::Complex64;

fn empty_view(clock: *mut u64, steps: usize) -> FloquetView {
    FloquetView {
        nx: 4,
        ny: 6,
        nz: 8,
        dx: 1e-4,
        dy: 1.1e-4,
        dz: 1.2e-4,
        dt: 1e-13,
        e: [core::ptr::null_mut(); 3],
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
        clock,
        steps,
        source_k: 0,
        source_h_k: 0,
        polarization: 0,
        direction: -1.,
        solid_pec: 0,
    }
}
fn bits(values: &[Complex64]) -> Vec<(u64, u64)> {
    values
        .iter()
        .map(|v| (v.re.to_bits(), v.im.to_bits()))
        .collect()
}

#[test]
fn descriptors_and_allocation_extents_are_explicit_and_checked() {
    assert_eq!(core::mem::size_of::<BlockPlaneView>(), 104);
    assert_eq!(core::mem::offset_of!(BlockPlaneView, history), 80);
    assert_eq!(core::mem::offset_of!(BlockPlaneView, flushed_steps), 88);
    assert_eq!(core::mem::offset_of!(BlockPlaneView, by_samples), 96);
    assert_eq!(core::mem::size_of::<BlockLossView>(), 72);
    assert_eq!(core::mem::offset_of!(BlockLossView, history), 56);
    assert_eq!(core::mem::offset_of!(BlockLossView, flushed_steps), 64);
    assert_eq!(core::mem::size_of::<CommitView>(), 24);
    let base = [0x1000, 5, 2, 0x2000, 0x3000, 0x4000, 3, 2, 129];
    let plane = plane_parameter_words(&base, 24, 0x5000, 0x6000).unwrap();
    assert_eq!(&plane[..9], &base);
    assert_eq!(&plane[10..12], &[0x5000, 0x6000]);
    assert_eq!(plane[12], pack(288));
    assert!(plane_parameter_words(&base, 0, 1, 2).is_err());
    assert!(plane_parameter_words(&base, usize::MAX, 1, 2).is_err());
    let base = [0x1000, 0x2000, 0x3000, 0x4000, 5, 3];
    let loss = loss_parameter_words(&base, 0x5000, 0x6000).unwrap();
    assert_eq!(&loss[..6], &base);
    assert_eq!(&loss[7..], &[0x5000, 0x6000]);
    assert!(loss_parameter_words(&[0; 6], 1, 2).is_err());
}

#[test]
fn every_old_term_is_bitwise_equal_for_full_prefix_windows_tails_and_four_resets() {
    let mut trajectories = 0;
    for length in [1, 7, 8, 9, 127, 128, 129] {
        for nf in [1, 3, 9] {
            for prefix in [false, true] {
                for clipped in [false, true] {
                    let steps = length + if prefix { 13 } else { 0 };
                    let mut clock = 0_u64;
                    let mut marker = 0_u64;
                    let mut invalid = 0_u32;
                    let mut view = empty_view(&mut clock, steps);
                    let nxy = view.nx * view.ny;
                    let cells = nxy * view.nz;
                    let ns = 12 * nxy;
                    let mut e: [Vec<f64>; 3] = core::array::from_fn(|_| vec![0.; cells]);
                    let mut h = e.clone();
                    view.e = e.each_mut().map(|v| v.as_mut_ptr());
                    view.h = h.each_mut().map(|v| v.as_mut_ptr());
                    let phase = |magnetic| -> Vec<Complex64> {
                        (0..steps)
                            .flat_map(|step| {
                                (0..nf).map(move |fi| {
                                    let v = metaclaw_harp::observe::phase(
                                        77e9 + fi as f64 * 1e9,
                                        step,
                                        1e-13,
                                        magnetic,
                                    );
                                    Complex64 {
                                        re: v.re * 1e-13,
                                        im: v.im * 1e-13,
                                    }
                                })
                            })
                            .collect()
                    };
                    let ephase = phase(false);
                    let hphase = phase(true);
                    let indices = [1, 63, cells + 5, 2 * cells + 7, 3 * cells - 1];
                    let k = indices.len();
                    let mut old_plane = vec![Complex64::default(); ns * nf];
                    let mut new_plane = old_plane.clone();
                    let mut old_loss = vec![Complex64::default(); k * nf];
                    let mut new_loss = old_loss.clone();
                    let mut plane_history = vec![0.; BLOCK_SAMPLES * ns];
                    let mut loss_history = vec![0.; BLOCK_SAMPLES * k];
                    let start = if clipped { 2.min(length) } else { 0 };
                    let end = if clipped {
                        length.saturating_sub(1).max(start)
                    } else {
                        steps
                    };
                    let old_observer = PlaneDftIndexedView {
                        base: PlaneDftView {
                            yee: &view,
                            monitor_k: [5, 2],
                            phase_e: ephase.as_ptr(),
                            phase_h: hphase.as_ptr(),
                            output: old_plane.as_mut_ptr(),
                            frequencies: nf,
                            start_step: start,
                            end_step: end,
                        },
                        by_nxy: Divider::new(nxy as u32).unwrap(),
                    };
                    let new_observer = BlockPlaneView {
                        base: PlaneDftIndexedView {
                            base: PlaneDftView {
                                output: new_plane.as_mut_ptr(),
                                ..old_observer.base
                            },
                            ..old_observer
                        },
                        history: plane_history.as_mut_ptr(),
                        flushed_steps: &marker,
                        by_samples: Divider::new(ns as u32).unwrap(),
                    };
                    let old_losses = LossDftIndexedView {
                        base: LossDftView {
                            yee: &view,
                            indices: indices.as_ptr(),
                            phase_e: ephase.as_ptr(),
                            output: old_loss.as_mut_ptr(),
                            count: k,
                            frequencies: nf,
                        },
                        by_count: Divider::new(k as u32).unwrap(),
                    };
                    let new_losses = BlockLossView {
                        base: LossDftIndexedView {
                            base: LossDftView {
                                output: new_loss.as_mut_ptr(),
                                ..old_losses.base
                            },
                            ..old_losses
                        },
                        history: loss_history.as_mut_ptr(),
                        flushed_steps: &marker,
                    };
                    let commit = CommitView {
                        yee: &view,
                        flushed_steps: &mut marker,
                        invalid: &mut invalid,
                    };
                    for source in 0..4 {
                        // Same already-owned buffers, explicit reset including a partial
                        // previous block; each source is an independent trajectory.
                        old_plane.fill(Complex64::default());
                        new_plane.fill(Complex64::default());
                        old_loss.fill(Complex64::default());
                        new_loss.fill(Complex64::default());
                        plane_history.fill(0.);
                        loss_history.fill(0.);
                        clock = 0;
                        marker = 0;
                        invalid = 0;
                        for step in 0..length {
                            for c in 0..3 {
                                for q in 0..cells {
                                    let scale = if c == 0 {
                                        1e-60
                                    } else if c == 1 {
                                        1e60
                                    } else {
                                        1.
                                    };
                                    e[c][q] = if (q + step) % 29 == 0 {
                                        -0.
                                    } else {
                                        ((q + 17 * step + 11 * c + source * 7) as f64 * 0.17).sin()
                                            * scale
                                    };
                                    h[c][q] = if (q + step) % 31 == 0 {
                                        0.
                                    } else {
                                        ((q + 13 * step + 19 * c + source * 5) as f64 * 0.23).cos()
                                            * scale
                                            / 377.
                                    };
                                }
                            }
                            // SAFETY: Complete finite fixture fields and one writer per
                            // original/candidate output; phase/clock values are identical.
                            unsafe {
                                for index in 0..old_plane.len() {
                                    plane_dft_item(&old_observer, index);
                                }
                                for index in 0..old_loss.len() {
                                    loss_dft_item(&old_losses, index);
                                }
                                for sample in 0..ns {
                                    plane_copy_item(&new_observer, sample);
                                }
                                for sample in 0..k {
                                    loss_copy_item(&new_losses, sample);
                                }
                            }
                            clock += 1;
                            if (step + 1) % BLOCK_SAMPLES == 0 || clock as usize == steps {
                                // SAFETY: All copied samples precede both flushes; only
                                // the ordered commit writes marker/invalid after outputs.
                                unsafe {
                                    for index in 0..new_plane.len() {
                                        plane_flush_item(&new_observer, index);
                                    }
                                    for index in 0..new_loss.len() {
                                        loss_flush_item(&new_losses, index);
                                    }
                                    commit_item(&commit);
                                }
                            }
                        }
                        // Arbitrary diagnostic prefixes flush their final partial window.
                        // Calling finalization twice must not add any term a second time.
                        for repeat in 0..2 {
                            // SAFETY: At most7 pending samples remain, same complete ring.
                            unsafe {
                                for index in 0..new_plane.len() {
                                    plane_flush_item(&new_observer, index);
                                }
                                for index in 0..new_loss.len() {
                                    loss_flush_item(&new_losses, index);
                                }
                                commit_item(&commit);
                            }
                            assert_eq!(invalid, 0);
                            assert_eq!(marker, length as u64);
                            assert_eq!(
                                bits(&old_plane),
                                bits(&new_plane),
                                "plane n{length} nf{nf} prefix{prefix} clipped{clipped} source{source} repeat{repeat}"
                            );
                            assert_eq!(
                                bits(&old_loss),
                                bits(&new_loss),
                                "loss n{length} nf{nf} prefix{prefix} clipped{clipped} source{source} repeat{repeat}"
                            );
                        }
                        trajectories += 1;
                    }
                }
            }
        }
    }
    assert_eq!(trajectories, 336);
}

#[test]
fn missed_flush_or_clock_corruption_is_sticky_and_never_silently_recovers() {
    let mut clock = 9_u64;
    let mut marker = 0_u64;
    let mut invalid = 0_u32;
    let view = empty_view(&mut clock, 129);
    let commit = CommitView {
        yee: &view,
        flushed_steps: &mut marker,
        invalid: &mut invalid,
    };
    // SAFETY: Only admitted live scalar pointers are used by commit.
    unsafe {
        commit_item(&commit);
    }
    assert_eq!(invalid, 1);
    assert_eq!(marker, 0);
    clock = 7;
    // SAFETY: Same owner; a later valid range must not erase sticky failure.
    unsafe {
        commit_item(&commit);
    }
    assert_eq!(invalid, 1);
    assert_eq!(marker, 0);
    assert_eq!(clock, 7);
    invalid = 0;
    marker = 8;
    // SAFETY: Reversed clock/marker is explicitly rejected.
    unsafe {
        commit_item(&commit);
    }
    assert_eq!(invalid, 1);
    assert_eq!(marker, 8);
    assert!(pending(130, 129, 129).is_none());
}
