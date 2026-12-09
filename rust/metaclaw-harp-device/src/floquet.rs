//! SI binary64 Direct periodic-XY/open-Z Yee kernels with no antenna terminal.
//!
//! Host admission owns all extents and validates every pointer in one context.
//! Each field/history/DFT cell has one writer. Ordered H -> E -> DFT -> clock
//! stages preserve CPU clocks and expression order. All device binary64
//! arithmetic uses explicit round-to-nearest PTX, preventing FMA contraction.
use metaclaw_harp::observe::Complex64;

pub const EPS0: f64 = 8.854_187_812_8e-12;
pub const MU0: f64 = 1.256_637_062_12e-6;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FloquetView {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    pub dt: f64,
    pub e: [*mut f64; 3],
    pub h: [*mut f64; 3],
    pub he: [*mut f64; 2],
    pub hh: [*mut f64; 2],
    /// Component/kind/transverse coefficients, exactly 9*Nx*Ny scalars.
    pub ca: *const f64,
    pub cb: *const f64,
    /// Each Z profile is [inverse kappa,b,c]; no lateral CPML arrays exist.
    pub pe: *const f64,
    pub ph: *const f64,
    /// Component-major 3*Nz values in {0,1,2}, unchanged from CPU admission.
    pub z_kinds: *const u8,
    /// Exact auxiliary Yee line E^n[b], H^(n+1/2)[hk], respectively.
    pub source_e: *const f64,
    pub source_h: *const f64,
    pub clock: *mut u64,
    pub steps: usize,
    pub source_k: usize,
    pub source_h_k: usize,
    pub polarization: usize,
    /// -1 for P1/-Z incidence, +1 for P2/+Z incidence.
    pub direction: f64,
    pub solid_pec: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PlaneDftView {
    pub yee: *const FloquetView,
    pub monitor_k: [usize; 2],
    /// Actual CPU negative-DFT clocks already multiplied by dt; step-major.
    pub phase_e: *const Complex64,
    pub phase_h: *const Complex64,
    /// [frequency][port][Ex,Ey,Hx+,Hy+,Hx-,Hy-][xy], 12*Nxy*Nf entries.
    pub output: *mut Complex64,
    pub frequencies: usize,
    pub start_step: usize,
    pub end_step: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LossDftView {
    pub yee: *const FloquetView,
    /// Flattened E component*Nxyz+cell, same ordering as CPU loss supports.
    pub indices: *const usize,
    pub phase_e: *const Complex64,
    pub output: *mut Complex64,
    pub count: usize,
    pub frequencies: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CheckView {
    pub yee: *const FloquetView,
    /// One output/invalid flag per group; each group scans up to 256 cells.
    pub peak: *mut f64,
    pub invalid: *mut u32,
    pub groups: usize,
    pub eta: f64,
}

/// Explicit name for the FP64 accumulating-checker ABI. Its peak pointer must
/// own 2*groups entries; the existing nonaccumulating checker still uses groups.
pub type CheckView64 = CheckView;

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
binary!(sub, "sub.rn.f64", -);
binary!(mul, "mul.rn.f64", *);
binary!(div, "div.rn.f64", /);

#[inline(always)]
unsafe fn profile(p: *const f64, k: usize, value: f64, history: *mut f64) -> f64 {
    // SAFETY: Host-bound 3*Nz coefficients and one uniquely owned history cell.
    unsafe {
        let next = add(
            mul(*p.add(k * 3 + 1), *history),
            mul(*p.add(k * 3 + 2), value),
        );
        *history = next;
        add(mul(*p.add(k * 3), value), next)
    }
}

/// # Safety
/// All descriptor extents are admitted; q is the unique magnetic/history writer.
#[inline(always)]
pub unsafe fn magnetic_item(v: &FloquetView, q: usize) {
    // SAFETY: The caller validates complete field/CPML/source arrays and stages.
    unsafe {
        let nxy = v.nx * v.ny;
        let cells = nxy * v.nz;
        let step = *v.clock as usize;
        if q >= cells || step >= v.steps {
            return;
        }
        let k = q / nxy;
        let ij = q % nxy;
        let j = ij / v.nx;
        let i = ij % v.nx;
        let ip = (i + 1) % v.nx;
        let jp = (j + 1) % v.ny;
        let qx = k * nxy + j * v.nx + ip;
        let qy = k * nxy + jp * v.nx + i;
        let qz = q + nxy;
        let dezdy = div(sub(*v.e[2].add(qy), *v.e[2].add(q)), v.dy);
        let deydz = profile(
            v.ph,
            k,
            div(
                sub(
                    if k + 1 < v.nz { *v.e[1].add(qz) } else { 0. },
                    *v.e[1].add(q),
                ),
                v.dz,
            ),
            v.hh[0].add(q),
        );
        let dexdz = profile(
            v.ph,
            k,
            div(
                sub(
                    if k + 1 < v.nz { *v.e[0].add(qz) } else { 0. },
                    *v.e[0].add(q),
                ),
                v.dz,
            ),
            v.hh[1].add(q),
        );
        let dezdx = div(sub(*v.e[2].add(qx), *v.e[2].add(q)), v.dx);
        *v.h[0].add(q) = add(*v.h[0].add(q), mul(div(v.dt, MU0), sub(deydz, dezdy)));
        *v.h[1].add(q) = add(*v.h[1].add(q), mul(div(v.dt, MU0), sub(dezdx, dexdz)));
        *v.h[2].add(q) = add(
            *v.h[2].add(q),
            mul(
                div(v.dt, MU0),
                sub(
                    div(sub(*v.e[0].add(qy), *v.e[0].add(q)), v.dy),
                    div(sub(*v.e[1].add(qx), *v.e[1].add(q)), v.dx),
                ),
            ),
        );
        if k == v.source_h_k {
            let polsign = if v.polarization == 0 { 1. } else { -1. };
            let correction = mul(
                div(div(mul(mul(v.direction, polsign), v.dt), MU0), v.dz),
                *v.source_e.add(step),
            );
            let h = v.h[1 - v.polarization].add(q);
            *h = add(*h, correction);
        }
    }
}

/// # Safety
/// H stage is complete. All admitted E/history cells have one unique q writer.
#[inline(always)]
pub unsafe fn electric_item(v: &FloquetView, q: usize) {
    // SAFETY: Opposite fields are immutable and every E/history address is bound.
    unsafe {
        let nxy = v.nx * v.ny;
        let cells = nxy * v.nz;
        let step = *v.clock as usize;
        if q >= cells || step >= v.steps {
            return;
        }
        let k = q / nxy;
        let ij = q % nxy;
        let j = ij / v.nx;
        let i = ij % v.nx;
        let im = (i + v.nx - 1) % v.nx;
        let jm = (j + v.ny - 1) % v.ny;
        let qx = k * nxy + j * v.nx + im;
        let qy = k * nxy + jm * v.nx + i;
        let qz = q.saturating_sub(nxy);
        let dhydz = profile(
            v.pe,
            k,
            div(sub(*v.h[1].add(q), *v.h[1].add(qz)), v.dz),
            v.he[0].add(q),
        );
        let dhxdz = profile(
            v.pe,
            k,
            div(sub(*v.h[0].add(q), *v.h[0].add(qz)), v.dz),
            v.he[1].add(q),
        );
        let curl = [
            sub(div(sub(*v.h[2].add(q), *v.h[2].add(qy)), v.dy), dhydz),
            sub(dhxdz, div(sub(*v.h[2].add(q), *v.h[2].add(qx)), v.dx)),
            sub(
                div(sub(*v.h[1].add(q), *v.h[1].add(qx)), v.dx),
                div(sub(*v.h[0].add(q), *v.h[0].add(qy)), v.dy),
            ),
        ];
        for (c, curl) in curl.into_iter().enumerate() {
            if k == 0 && c < 2 {
                continue;
            }
            let kind = *v.z_kinds.add(c * v.nz + k) as usize;
            let coefficient = (c * 3 + kind) * nxy + ij;
            let e = v.e[c].add(q);
            *e = if v.solid_pec != 0 && kind > 0 {
                0.
            } else {
                add(
                    mul(*v.ca.add(coefficient), *e),
                    mul(*v.cb.add(coefficient), curl),
                )
            };
        }
        if k == v.source_k {
            let polsign = if v.polarization == 0 { 1. } else { -1. };
            // Keep the CPU's signed global-polarization expression order.
            let correction = mul(
                div(div(mul(mul(v.direction, polsign), v.dt), EPS0), v.dz),
                mul(polsign, *v.source_h.add(step)),
            );
            let e = v.e[v.polarization].add(q);
            *e = add(*e, correction);
        }
    }
}

/// # Safety
/// One thread owns each output t; phases contain every requested step/frequency.
pub unsafe fn plane_dft_item(p: &PlaneDftView, t: usize) {
    // SAFETY: All plane, phase and accumulator extents are validated by the host.
    unsafe {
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
        let xy = t % nxy;
        let channel = (t / nxy) % 6;
        let port = (t / (nxy * 6)) % 2;
        let frequency = t / (nxy * 12);
        let k = p.monitor_k[port];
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
/// One thread owns output t; every sparse E support and phase row is admitted.
pub unsafe fn loss_dft_item(p: &LossDftView, t: usize) {
    // SAFETY: Flattened support indices are bound to the same resident E arrays.
    unsafe {
        let v = &*p.yee;
        let step = *v.clock as usize;
        if t >= p.count * p.frequencies || step >= v.steps {
            return;
        }
        let frequency = t / p.count;
        let support = t % p.count;
        let cells = v.nx * v.ny * v.nz;
        let index = *p.indices.add(support);
        let value = *v.e[index / cells].add(index % cells);
        let phase = *p.phase_e.add(step * p.frequencies + frequency);
        let output = &mut *p.output.add(t);
        output.re = add(output.re, mul(value, phase.re));
        output.im = add(output.im, mul(value, phase.im));
    }
}

/// # Safety
/// One q group owns a peak/invalid pair. No shared atomic state is used.
pub unsafe fn check_item(p: &CheckView, group: usize) {
    // SAFETY: Host owns groups=ceil(cells/256) outputs and the complete fields.
    unsafe {
        if group >= p.groups {
            return;
        }
        let v = &*p.yee;
        let cells = v.nx * v.ny * v.nz;
        let mut peak = 0_f64;
        let mut invalid = 0;
        let end = ((group + 1) * 256).min(cells);
        for q in group * 256..end {
            for c in 0..3 {
                let e = *v.e[c].add(q);
                let h = *v.h[c].add(q);
                if !e.is_finite() || !h.is_finite() {
                    invalid = 1;
                }
                peak = peak.max(e.abs()).max(mul(h.abs(), p.eta));
            }
        }
        *p.peak.add(group) = peak;
        *p.invalid.add(group) = invalid;
    }
}

/// FP64 checkpoint accumulation, separate from the frozen single-check kernel.
///
/// # Safety
/// Host owns 2*groups peak entries and groups sticky invalid flags, zeroed for
/// each fresh source. One group has one ordered writer, as in `check_item`.
pub unsafe fn check_accum_item(p: &CheckView64, group: usize) {
    // SAFETY: The host admitted both diagnostic families and complete fields.
    unsafe {
        if group >= p.groups {
            return;
        }
        let previous_peak = *p.peak.add(group);
        let previous_invalid = *p.invalid.add(group);
        check_item(p, group);
        let current_peak = *p.peak.add(group);
        *p.peak.add(group) = previous_peak.max(current_peak);
        let v = &*p.yee;
        if *v.clock > (v.steps * 9 / 10) as u64 {
            let late = p.peak.add(p.groups + group);
            *late = (*late).max(current_peak);
        }
        *p.invalid.add(group) |= previous_invalid;
    }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    #[inline(always)]
    fn index() -> usize {
        // SAFETY: Read-only launch-register values.
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize }
    }
    /// # Safety
    /// One admitted context, immutable E and unique magnetic/history writers.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_h(p: *const FloquetView) {
        // SAFETY: The host admitted the complete descriptor before launch.
        unsafe {
            magnetic_item(&*p, index());
        }
    }
    /// # Safety
    /// H launch completed and every E/history cell has a unique writer.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_e(p: *const FloquetView) {
        // SAFETY: The host admitted ordered complete Direct stages.
        unsafe {
            electric_item(&*p, index());
        }
    }
    /// # Safety
    /// E/H stages are complete; every spectral accumulator has one writer.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_plane_dft(p: *const PlaneDftView) {
        // SAFETY: Every plane/sample/phase row is bound by host admission.
        unsafe {
            plane_dft_item(&*p, index());
        }
    }
    /// # Safety
    /// Sparse conductive supports and phase tables match the admitted operator.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_loss_dft(p: *const LossDftView) {
        // SAFETY: Each output row has a single writer and valid support.
        unsafe {
            loss_dft_item(&*p, index());
        }
    }
    /// # Safety
    /// One ordered clock writer runs after all observers have completed.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_step(p: *const FloquetView) {
        // SAFETY: Exactly one launch thread mutates this owned clock.
        unsafe {
            if index() == 0 {
                let v = &*p;
                if *v.clock < (v.steps as u64) {
                    *v.clock += 1;
                }
            }
        }
    }
    /// # Safety
    /// Fenced fields and groups independently owned diagnostic rows.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_check(p: *const CheckView) {
        // SAFETY: Host allocated groups outputs and validated every field.
        unsafe {
            check_item(&*p, index());
        }
    }
    /// # Safety
    /// Complete FP64 fields, 2*groups peak entries, groups sticky flags and one
    /// ordered writer per group. Buffers reset for every independent source.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_check_accum(p: *const CheckView64) {
        // SAFETY: The separately admitted accumulating diagnostic descriptor.
        unsafe {
            check_accum_item(&*p, index());
        }
    }
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod tests {
    use super::*;

    fn arithmetic_request(
        control: metaclaw_harp::floquet::contract::ModelKind,
    ) -> metaclaw_harp::floquet::contract::Request {
        use metaclaw_harp::floquet::contract::*;
        let nx = 6;
        let ny = 8;
        let nz = 64;
        let dx = 2.8e-3 / nx as f64;
        let dy = 2.8e-3 * 3_f64.sqrt() / ny as f64;
        let dz = 0.25e-3_f64;
        let dt = 0.8 / (C0 * (dx.recip().powi(2) + dy.recip().powi(2) + dz.recip().powi(2)).sqrt());
        let offset = C0 / 81e9 / 2.;
        // Internal arithmetic fixture: deliberately small transverse grid, not
        // an admitted physical-production request or convergence experiment.
        Request {
            case_id: "HEX_1P8MM".into(),
            control,
            geometry: Geometry {
                hole_mm: 1.8,
                pitch_mm: 2.8,
                lx_mm: 2.8,
                ly_mm: 2.8 * 3_f64.sqrt(),
                thickness_mm: 1.,
            },
            grid: Grid {
                nx,
                ny,
                nz,
                dx,
                dy,
                dz,
                z_min: -0.008,
            },
            mesh_max_mm: 0.7,
            cfl: 0.8,
            dt_s: dt,
            steps: 384,
            pulse_sigma_s: 30e-12,
            pulse_delay_s: 180e-12,
            pulse_carrier_hz: 81e9,
            frequencies_hz: vec![81e9],
            modes: vec![],
            port_offset_m: [offset; 2],
            measurement_z_m: [0.5e-3 + offset, -0.5e-3 - offset],
            reference_z_m: [0.5e-3, -0.5e-3],
            exterior: Exterior {
                source_gap_m: 1e-3,
                source_to_cpml_gap_m: 1e-3,
                cpml_cells: 8,
                cpml_order: 3,
                cpml_target_reflection: 1e-10,
                cpml_kappa_max: 5.,
                cpml_alpha_max_per_s: 1e10,
                cpml_thickness_m: 0.002,
                cpml_inner_z_m: [0.006, -0.006],
                cpml_outer_z_m: [0.008, -0.008],
            },
            resources: Resources {
                max_memory_bytes: 512 * 1024 * 1024,
                max_wall_seconds: 60.,
                frequency_chunk_size: 1,
            },
            raw: Default::default(),
        }
    }

    #[test]
    fn device_cell_bodies_match_cpu_direct_bitwise_all_controls_and_sources() {
        use metaclaw_harp::floquet::{
            contract::ModelKind,
            solver::{Plan, State, incident_waveforms},
        };
        for control in [
            ModelKind::Empty,
            ModelKind::Screen,
            ModelKind::SolidPec,
            ModelKind::SolidLossySlab,
        ] {
            let p = Plan::new(arithmetic_request(control)).unwrap();
            let g = &p.request.grid;
            let cells = g.cells();
            let (ca, cb, kinds) = p.coefficient_arrays();
            let kinds: Vec<u8> = kinds.iter().flatten().map(|x| *x as u8).collect();
            let (pe, ph) = p.profiles();
            let pe: Vec<f64> = pe.iter().flat_map(|a| [a.inv_kappa, a.b, a.c]).collect();
            let ph: Vec<f64> = ph.iter().flat_map(|a| [a.inv_kappa, a.b, a.c]).collect();
            for column in 0..4 {
                let port = column / 2;
                let (source_e, source_h) = incident_waveforms(&p, port).unwrap();
                let mut cpu = State::new(&p);
                for c in 0..3 {
                    for k in 1..g.nz {
                        for ij in 0..g.nx * g.ny {
                            let q = k * g.nx * g.ny + ij;
                            cpu.e[c][q] = 1e-4 * ((q + c * cells) as f64 * 0.173).sin();
                            cpu.h[c][q] = 1e-4 / 377. * ((q + c * cells) as f64 * 0.219).cos();
                        }
                    }
                }
                let mut e = cpu.e.clone();
                let mut h = cpu.h.clone();
                let mut he: [Vec<f64>; 2] = std::array::from_fn(|_| vec![0.; cells]);
                let mut hh: [Vec<f64>; 2] = std::array::from_fn(|_| vec![0.; cells]);
                let mut clock = 0;
                let v = FloquetView {
                    nx: g.nx,
                    ny: g.ny,
                    nz: g.nz,
                    dx: g.dx,
                    dy: g.dy,
                    dz: g.dz,
                    dt: p.request.dt_s,
                    e: e.each_mut().map(|a| a.as_mut_ptr()),
                    h: h.each_mut().map(|a| a.as_mut_ptr()),
                    he: he.each_mut().map(|a| a.as_mut_ptr()),
                    hh: hh.each_mut().map(|a| a.as_mut_ptr()),
                    ca: ca.as_ptr(),
                    cb: cb.as_ptr(),
                    pe: pe.as_ptr(),
                    ph: ph.as_ptr(),
                    z_kinds: kinds.as_ptr(),
                    source_e: source_e.as_ptr(),
                    source_h: source_h.as_ptr(),
                    clock: &mut clock,
                    steps: p.request.steps,
                    source_k: p.source_k[port],
                    source_h_k: if port == 0 {
                        p.source_k[port]
                    } else {
                        p.source_k[port] - 1
                    },
                    polarization: column % 2,
                    direction: if port == 0 { -1. } else { 1. },
                    solid_pec: usize::from(control == ModelKind::SolidPec),
                };
                for step in 0..p.request.steps {
                    // SAFETY: Fixture buffers own every descriptor pointer, and
                    // all opposite-field reads follow the completed stage.
                    unsafe {
                        for q in 0..cells {
                            magnetic_item(&v, q);
                        }
                        for q in 0..cells {
                            electric_item(&v, q);
                        }
                    }
                    cpu.step(&p, column);
                    clock += 1;
                    if step % 32 == 0 || step + 1 == p.request.steps {
                        for (a, b) in cpu.e.iter().chain(&cpu.h).zip(e.iter().chain(&h)) {
                            for (q, (&a, &b)) in a.iter().zip(b).enumerate() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "{control:?} column{column} step{step} cell{q}"
                                );
                            }
                        }
                        for (a, b) in cpu.cpml_histories().into_iter().zip(he.iter().chain(&hh)) {
                            for (q, (&a, &b)) in a.iter().zip(b).enumerate() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "CPML {control:?} column{column} step{step} cell{q}"
                                );
                            }
                        }
                    }
                }
                assert_eq!(cpu.completed_steps, clock as usize);
                assert!(
                    source_e.iter().any(|a| a.abs() > 0.01),
                    "source emission not exercised"
                );
            }
        }
    }

    #[test]
    fn descriptor_abi_is_padding_free_u64_words() {
        assert_eq!(core::mem::size_of::<FloquetView>(), 31 * 8);
        assert_eq!(core::mem::size_of::<PlaneDftView>(), 9 * 8);
        assert_eq!(core::mem::size_of::<LossDftView>(), 6 * 8);
        assert_eq!(core::mem::size_of::<CheckView>(), 5 * 8);
        assert_eq!(core::mem::offset_of!(FloquetView, e), 7 * 8);
        assert_eq!(core::mem::offset_of!(FloquetView, clock), 24 * 8);
        assert_eq!(core::mem::offset_of!(FloquetView, solid_pec), 30 * 8);
    }

    #[test]
    fn separate_fp64_checker_retains_checkpoint_peak_late_and_invalid() {
        let cells = 8;
        let mut e: [Vec<f64>; 3] = std::array::from_fn(|_| vec![1.; cells]);
        let mut h: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.01; cells]);
        let mut clock = 0;
        let v = FloquetView {
            nx: 2,
            ny: 2,
            nz: 2,
            dx: 1.,
            dy: 1.,
            dz: 1.,
            dt: 1.,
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
            steps: 100,
            source_k: 0,
            source_h_k: 0,
            polarization: 0,
            direction: -1.,
            solid_pec: 0,
        };
        let mut peak = [0_f64; 2];
        let mut invalid = [0_u32; 1];
        let p = CheckView64 {
            yee: &v,
            peak: peak.as_mut_ptr(),
            invalid: invalid.as_mut_ptr(),
            groups: 1,
            eta: 377.,
        };
        // SAFETY: All fields and both peak rows are fixture-owned and bounded.
        unsafe {
            check_accum_item(&p, 0);
        }
        assert_eq!(peak, [3.77, 0.]);
        for field in e.iter_mut().chain(&mut h) {
            for value in field {
                *value *= 0.5;
            }
        }
        clock = 95;
        // SAFETY: The same buffers now represent a later lower-amplitude sample.
        unsafe {
            check_accum_item(&p, 0);
        }
        assert_eq!(peak, [3.77, 1.885]);
        e[0][0] = f64::NAN;
        // SAFETY: Deliberate invalid-data observation with valid allocations.
        unsafe {
            check_accum_item(&p, 0);
        }
        e[0][0] = 0.5;
        // SAFETY: A finite later sample must retain the prior invalid observation.
        unsafe {
            check_accum_item(&p, 0);
        }
        assert_eq!(invalid, [1]);
        assert_eq!(clock, 95);
        // The legacy checker keeps its frozen one-check overwrite behavior.
        // SAFETY: Its shorter groups-only output contract is also satisfied.
        unsafe {
            check_item(&p, 0);
        }
        assert_eq!(peak[0], 1.885);
        assert_eq!(invalid, [0]);
    }

    #[test]
    fn plane_loss_dfts_preserve_sample_clocks_and_check_flags() {
        let nx = 4;
        let ny = 6;
        let nz = 8;
        let cells = nx * ny * nz;
        let mut e: [Vec<f64>; 3] = std::array::from_fn(|c| {
            (0..cells)
                .map(|q| (c * cells + q) as f64 * 0.17 - 3.)
                .collect()
        });
        let mut h: [Vec<f64>; 3] = std::array::from_fn(|c| {
            (0..cells)
                .map(|q| (c * cells + q) as f64 * 0.11 + 2.)
                .collect()
        });
        let mut clock = 0;
        let v = FloquetView {
            nx,
            ny,
            nz,
            dx: 0.1,
            dy: 0.2,
            dz: 0.3,
            dt: 1e-13,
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
            steps: 3,
            source_k: 0,
            source_h_k: 0,
            polarization: 0,
            direction: -1.,
            solid_pec: 0,
        };
        let nf = 3;
        let mut phase_e = Vec::new();
        let mut phase_h = Vec::new();
        for step in 0..3 {
            for f in [77e9, 81e9, 85e9] {
                let weighted = |magnetic| {
                    let p = metaclaw_harp::observe::phase(f, step, v.dt, magnetic);
                    Complex64 {
                        re: p.re * v.dt,
                        im: p.im * v.dt,
                    }
                };
                phase_e.push(weighted(false));
                phase_h.push(weighted(true));
            }
        }
        let nxy = nx * ny;
        let monitors = [5, 2];
        let mut plane = vec![Complex64::default(); 12 * nxy * nf];
        let pv = PlaneDftView {
            yee: &v,
            monitor_k: monitors,
            phase_e: phase_e.as_ptr(),
            phase_h: phase_h.as_ptr(),
            output: plane.as_mut_ptr(),
            frequencies: nf,
            start_step: 0,
            end_step: 3,
        };
        let supports = [17, cells + 23, 2 * cells + 29];
        let mut loss = vec![Complex64::default(); supports.len() * nf];
        let lv = LossDftView {
            yee: &v,
            indices: supports.as_ptr(),
            phase_e: phase_e.as_ptr(),
            output: loss.as_mut_ptr(),
            count: supports.len(),
            frequencies: nf,
        };
        for step in 0..3 {
            clock = step;
            // SAFETY: Complete fixture-owned descriptors, supports and unique
            // accumulator indices. Stages execute sequentially on the host.
            unsafe {
                for t in 0..plane.len() {
                    plane_dft_item(&pv, t);
                }
                for t in 0..loss.len() {
                    loss_dft_item(&lv, t);
                }
            }
        }
        for (t, value) in plane.iter().enumerate() {
            let xy = t % nxy;
            let channel = t / nxy % 6;
            let port = t / (nxy * 6) % 2;
            let frequency = t / (nxy * 12);
            let k = monitors[port];
            let field = match channel {
                0 => e[0][k * nxy + xy],
                1 => e[1][k * nxy + xy],
                2 => h[0][k * nxy + xy],
                3 => h[1][k * nxy + xy],
                4 => h[0][(k - 1) * nxy + xy],
                _ => h[1][(k - 1) * nxy + xy],
            };
            let mut expected = Complex64::default();
            for step in 0..3 {
                let phase = if channel < 2 {
                    phase_e[step * nf + frequency]
                } else {
                    phase_h[step * nf + frequency]
                };
                expected.re += field * phase.re;
                expected.im += field * phase.im;
            }
            assert_eq!(value.re.to_bits(), expected.re.to_bits());
            assert_eq!(value.im.to_bits(), expected.im.to_bits());
        }
        for (t, value) in loss.iter().enumerate() {
            let frequency = t / supports.len();
            let index = supports[t % supports.len()];
            let field = e[index / cells][index % cells];
            let mut expected = Complex64::default();
            for step in 0..3 {
                expected.re += field * phase_e[step * nf + frequency].re;
                expected.im += field * phase_e[step * nf + frequency].im;
            }
            assert_eq!(value.re.to_bits(), expected.re.to_bits());
            assert_eq!(value.im.to_bits(), expected.im.to_bits());
        }
        let groups = cells.div_ceil(256);
        let mut peak = vec![0.; groups];
        let mut invalid = vec![0; groups];
        let check = CheckView {
            yee: &v,
            peak: peak.as_mut_ptr(),
            invalid: invalid.as_mut_ptr(),
            groups,
            eta: 377.,
        };
        // SAFETY: One fixture-owned diagnostic pair per valid group.
        unsafe {
            for group in 0..groups {
                check_item(&check, group);
            }
        }
        assert!(invalid.iter().all(|x| *x == 0));
        assert!(peak.iter().all(|x| *x > 0.));
        e[0][1] = f64::NAN;
        // SAFETY: Same admitted descriptors; the test injects one invalid field.
        unsafe {
            check_item(&check, 0);
        }
        assert_eq!(invalid[0], 1);
        assert_eq!(clock, 2);
    }
}
