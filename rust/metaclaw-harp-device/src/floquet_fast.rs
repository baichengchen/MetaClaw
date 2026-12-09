//! Separately admitted binary64 Direct execution with precomputed inverse
//! spacings and exact u32 coordinate decomposition. The canonical kernels and
//! images remain the numerical reference. No FMA or lower precision is used.
use crate::floquet::FloquetView;

/// Shared descriptor prefix allows existing DFT, clock and accumulating-check
/// kernels to consume exactly the same field/operator/source allocations.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FloquetFastView {
    pub base: FloquetView,
    pub inv_dx: f64,
    pub inv_dy: f64,
    pub inv_dz: f64,
    pub h_scale: f64,
    pub e_scale: f64,
}

/// Host admission must call this before allocating/launching the fast variant.
pub fn supports_u32_coordinates(nx: usize, ny: usize, nz: usize) -> bool {
    if nx == 0 || ny == 0 || nz == 0 {
        return false;
    }
    nx.checked_mul(ny)
        .and_then(|nxy| nxy.checked_mul(nz)?.checked_add(nxy))
        .is_some_and(|bound| bound <= u32::MAX as usize)
}

macro_rules! binary {
    ($name:ident,$instruction:literal,$op:tt)=>{
        #[inline(always)]
        fn $name(a:f64,b:f64)->f64 {
            #[cfg(target_arch="nvptx64")]
            {
                let bits:u64;
                // SAFETY: Register-only correctly rounded binary64 arithmetic.
                unsafe {core::arch::asm!(
                    concat!("{{ .reg .f64 x,y,r; mov.b64 x,{a}; mov.b64 y,{b}; ",$instruction," r,x,y; mov.b64 {out},r; }}"),
                    a=in(reg64)a.to_bits(),b=in(reg64)b.to_bits(),out=out(reg64)bits,
                    options(pure,nomem,nostack));}
                f64::from_bits(bits)
            }
            #[cfg(not(target_arch="nvptx64"))]
            {a $op b}
        }
    };
}
binary!(add,"add.rn.f64",+);
binary!(sub,"sub.rn.f64",-);
binary!(mul,"mul.rn.f64",*);

#[inline(always)]
fn coordinates(q: usize, nx: usize, ny: usize) -> (usize, usize, usize, usize) {
    let q = q as u32;
    let nx = nx as u32;
    let nxy = nx * ny as u32;
    let k = q / nxy;
    let ij = q % nxy;
    (
        (ij % nx) as usize,
        (ij / nx) as usize,
        k as usize,
        ij as usize,
    )
}

#[inline(always)]
unsafe fn profile(p: *const f64, k: usize, value: f64, history: *mut f64) -> f64 {
    // SAFETY: Complete admitted coefficient rows and one unique history writer.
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
/// Descriptor pointers and reciprocal values are bound to the admitted base
/// operator. `supports_u32_coordinates` passed; q has one field/history writer.
pub unsafe fn magnetic_item(f: &FloquetFastView, q: usize) {
    // SAFETY: The host admitted every field, material, source and history extent.
    unsafe {
        let v = &f.base;
        let nxy = v.nx * v.ny;
        let cells = nxy * v.nz;
        let step = *v.clock as usize;
        if q >= cells || step >= v.steps {
            return;
        }
        let (i, j, k, _) = coordinates(q, v.nx, v.ny);
        let ip = if i + 1 == v.nx { 0 } else { i + 1 };
        let jp = if j + 1 == v.ny { 0 } else { j + 1 };
        let qx = k * nxy + j * v.nx + ip;
        let qy = k * nxy + jp * v.nx + i;
        let qz = q + nxy;
        let dezdy = mul(sub(*v.e[2].add(qy), *v.e[2].add(q)), f.inv_dy);
        let deydz = profile(
            v.ph,
            k,
            mul(
                sub(
                    if k + 1 < v.nz { *v.e[1].add(qz) } else { 0. },
                    *v.e[1].add(q),
                ),
                f.inv_dz,
            ),
            v.hh[0].add(q),
        );
        let dexdz = profile(
            v.ph,
            k,
            mul(
                sub(
                    if k + 1 < v.nz { *v.e[0].add(qz) } else { 0. },
                    *v.e[0].add(q),
                ),
                f.inv_dz,
            ),
            v.hh[1].add(q),
        );
        let dezdx = mul(sub(*v.e[2].add(qx), *v.e[2].add(q)), f.inv_dx);
        *v.h[0].add(q) = add(*v.h[0].add(q), mul(f.h_scale, sub(deydz, dezdy)));
        *v.h[1].add(q) = add(*v.h[1].add(q), mul(f.h_scale, sub(dezdx, dexdz)));
        *v.h[2].add(q) = add(
            *v.h[2].add(q),
            mul(
                f.h_scale,
                sub(
                    mul(sub(*v.e[0].add(qy), *v.e[0].add(q)), f.inv_dy),
                    mul(sub(*v.e[1].add(qx), *v.e[1].add(q)), f.inv_dx),
                ),
            ),
        );
        if k == v.source_h_k {
            let polsign = if v.polarization == 0 { 1. } else { -1. };
            let correction = mul(
                mul(mul(mul(v.direction, polsign), f.h_scale), f.inv_dz),
                *v.source_e.add(step),
            );
            let h = v.h[1 - v.polarization].add(q);
            *h = add(*h, correction);
        }
    }
}

/// # Safety
/// H stage completed; the same exact-index and allocation admission as H holds.
pub unsafe fn electric_item(f: &FloquetFastView, q: usize) {
    // SAFETY: One E/history writer per cell, immutable completed H arrays.
    unsafe {
        let v = &f.base;
        let nxy = v.nx * v.ny;
        let cells = nxy * v.nz;
        let step = *v.clock as usize;
        if q >= cells || step >= v.steps {
            return;
        }
        let (i, j, k, ij) = coordinates(q, v.nx, v.ny);
        let im = if i == 0 { v.nx - 1 } else { i - 1 };
        let jm = if j == 0 { v.ny - 1 } else { j - 1 };
        let qx = k * nxy + j * v.nx + im;
        let qy = k * nxy + jm * v.nx + i;
        let qz = q.saturating_sub(nxy);
        let dhydz = profile(
            v.pe,
            k,
            mul(sub(*v.h[1].add(q), *v.h[1].add(qz)), f.inv_dz),
            v.he[0].add(q),
        );
        let dhxdz = profile(
            v.pe,
            k,
            mul(sub(*v.h[0].add(q), *v.h[0].add(qz)), f.inv_dz),
            v.he[1].add(q),
        );
        let curl = [
            sub(mul(sub(*v.h[2].add(q), *v.h[2].add(qy)), f.inv_dy), dhydz),
            sub(dhxdz, mul(sub(*v.h[2].add(q), *v.h[2].add(qx)), f.inv_dx)),
            sub(
                mul(sub(*v.h[1].add(q), *v.h[1].add(qx)), f.inv_dx),
                mul(sub(*v.h[0].add(q), *v.h[0].add(qy)), f.inv_dy),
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
            let correction = mul(
                mul(mul(mul(v.direction, polsign), f.e_scale), f.inv_dz),
                mul(polsign, *v.source_h.add(step)),
            );
            let e = v.e[v.polarization].add(q);
            *e = add(*e, correction);
        }
    }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    #[inline(always)]
    fn index() -> usize {
        // SAFETY: Read-only GPU launch-register values. Range check precedes u32.
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize }
    }
    /// # Safety
    /// One admitted fast descriptor, unique magnetic/history cell writers.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_h_fast(p: *const FloquetFastView) {
        // SAFETY: The host validated all geometry, reciprocal and source bindings.
        unsafe {
            magnetic_item(&*p, index());
        }
    }
    /// # Safety
    /// H completed and every electric/history cell has one ordered writer.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_e_fast(p: *const FloquetFastView) {
        // SAFETY: Same admitted descriptor; opposite fields immutable for stage.
        unsafe {
            electric_item(&*p, index());
        }
    }
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod tests {
    use super::*;
    use crate::floquet::{EPS0, MU0};
    #[test]
    fn wrapper_abi_preserves_base_prefix_and_exact_coordinate_mapping() {
        assert_eq!(core::mem::size_of::<FloquetFastView>(), 288);
        assert_eq!(core::mem::offset_of!(FloquetFastView, base), 0);
        assert_eq!(core::mem::offset_of!(FloquetFastView, inv_dx), 248);
        assert_eq!(core::mem::offset_of!(FloquetFastView, inv_dy), 256);
        assert_eq!(core::mem::offset_of!(FloquetFastView, inv_dz), 264);
        assert_eq!(core::mem::offset_of!(FloquetFastView, h_scale), 272);
        assert_eq!(core::mem::offset_of!(FloquetFastView, e_scale), 280);
        for (nx, ny, nz) in [(6, 8, 64), (7, 11, 13), (380, 658, 242)] {
            assert!(supports_u32_coordinates(nx, ny, nz));
            let nxy = nx * ny;
            let n = nxy * nz;
            for q in [
                0,
                1,
                nx - 1,
                nx,
                nxy - 1,
                nxy,
                nxy + nx - 1,
                n - nxy,
                n - 2,
                n - 1,
            ] {
                assert_eq!(
                    coordinates(q, nx, ny),
                    (q % nx, (q / nx) % ny, q / nxy, q % nxy)
                );
            }
        }
        assert!(!supports_u32_coordinates(0, 2, 2));
        assert!(!supports_u32_coordinates(usize::MAX, 2, 2));
        assert!(!supports_u32_coordinates(65535, 65535, 2));
    }
    fn assert_relative(a: &[f64], b: &[f64], context: &str) -> f64 {
        let mut peak = 0_f64;
        let mut error = 0_f64;
        for (&a, &b) in a.iter().zip(b) {
            assert!(a.is_finite() && b.is_finite(), "{context}");
            peak = peak.max(a.abs());
            error = error.max((a - b).abs());
        }
        assert!(
            error <= 1e-12 * peak + 1e-14,
            "{context}: error={error} reference_own_peak={peak}"
        );
        if peak > 0. { error / peak } else { 0. }
    }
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

    fn check_precision_cases(cases: &[(metaclaw_harp::floquet::contract::ModelKind, usize, bool)]) {
        use metaclaw_harp::floquet::{
            contract::ModelKind,
            solver::{Plan, State, incident_waveforms_reciprocal_bounded},
        };
        let mut worst_component_relative = 0_f64;
        for &(control, steps, seeded) in cases {
            let mut request = arithmetic_request(control);
            request.steps = steps;
            let p = Plan::new(request).unwrap();
            let g = &p.request.grid;
            let cells = g.cells();
            let (ca, cb, kinds) = p.coefficient_arrays();

            let kinds: Vec<u8> = kinds.iter().flatten().map(|x| *x as u8).collect();
            let (pe, ph) = p.profiles();
            let pe: Vec<f64> = pe.iter().flat_map(|a| [a.inv_kappa, a.b, a.c]).collect();
            let ph: Vec<f64> = ph.iter().flat_map(|a| [a.inv_kappa, a.b, a.c]).collect();
            for column in 0..4 {
                let port = column / 2;
                let (source_e, source_h) = incident_waveforms_reciprocal_bounded(
                    &p,
                    port,
                    std::time::Instant::now(),
                    std::path::Path::new("tmp/harp-floquet-device-arithmetic-fixture"),
                )
                .unwrap();
                let mut cpu = State::new(&p);
                if seeded {
                    for c in 0..3 {
                        for k in 1..g.nz {
                            for ij in 0..g.nx * g.ny {
                                let q = k * g.nx * g.ny + ij;
                                cpu.e[c][q] = 1e-4 * ((q + c * cells) as f64 * 0.173).sin();
                                cpu.h[c][q] = 1e-4 / 377. * ((q + c * cells) as f64 * 0.219).cos();
                            }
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
                let fast = FloquetFastView {
                    base: v,
                    inv_dx: g.dx.recip(),
                    inv_dy: g.dy.recip(),
                    inv_dz: g.dz.recip(),
                    h_scale: p.request.dt_s / MU0,
                    e_scale: p.request.dt_s / EPS0,
                };
                for step in 0..p.request.steps {
                    // SAFETY: Fixture buffers own every descriptor pointer, and
                    // all opposite-field reads follow the completed stage.
                    unsafe {
                        for q in 0..cells {
                            magnetic_item(&fast, q);
                        }
                        for q in 0..cells {
                            electric_item(&fast, q);
                        }
                    }
                    cpu.step(&p, column);
                    clock += 1;
                    if step % 32 == 0 || step + 1 == p.request.steps {
                        for (component, (a, b)) in cpu
                            .e
                            .iter()
                            .chain(&cpu.h)
                            .zip(e.iter().chain(&h))
                            .enumerate()
                        {
                            worst_component_relative =
                                worst_component_relative.max(assert_relative(
                                    a,
                                    b,
                                    &format!(
                                        "{control:?} column{column} step{step} component{component}"
                                    ),
                                ));
                        }
                        let history = cpu.cpml_histories();
                        for (component, (a, b)) in
                            history.into_iter().zip(he.iter().chain(&hh)).enumerate()
                        {
                            assert_relative(
                                a,
                                b,
                                &format!(
                                    "CPML {control:?} column{column} step{step} component{component}"
                                ),
                            );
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
        eprintln!(
            "FP64 reciprocal diagnostic worst per-component relative field delta={worst_component_relative}; admission uses each of10 separate array own reference peaks, abs floor1e-14"
        );
    }

    #[test]
    fn reciprocal_seeded_fixture_is_rejected_by_original_strict_gate() {
        use metaclaw_harp::floquet::contract::ModelKind;
        assert_original_gate_rejects(&[(ModelKind::Empty, 384, true)]);
    }
    #[test]
    fn reciprocal_late_fixture_is_rejected_by_original_strict_gate() {
        use metaclaw_harp::floquet::contract::ModelKind;
        assert_original_gate_rejects(&[(ModelKind::Empty, 2048, false)]);
    }
    fn assert_original_gate_rejects(
        cases: &[(metaclaw_harp::floquet::contract::ModelKind, usize, bool)],
    ) {
        // Negative qualification: the optional reciprocal candidate has not met
        // the canonical ten-array gate. This preserves denial, not acceptance.
        let rejection=std::panic::catch_unwind(||check_precision_cases(cases))
            .expect_err("unqualified reciprocal fixture unexpectedly passed; reassess with full native evidence");
        let message = if let Some(text) = rejection.downcast_ref::<String>() {
            text.as_str()
        } else if let Some(text) = rejection.downcast_ref::<&str>() {
            text
        } else {
            panic!("unexpected non-text rejection");
        };
        assert!(
            message.starts_with("CPML Empty column0 step"),
            "unexpected rejection: {message}"
        );
        assert!(
            message.contains("error=") && message.contains("reference_own_peak="),
            "strict unchanged history-array gate must reject the retained residual: {message}"
        );
    }
}
