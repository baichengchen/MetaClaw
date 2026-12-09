//! Exact integer-coordinate/by-value variant of the canonical Floquet fields.
//!
//! Floating-point operations below are copied verbatim from `floquet.rs`.
//! Only admitted integer coordinate decoding and neighbour wrapping differ.
//! Each source column needs its own captured by-value descriptor/graph; its
//! clock is still a live device pointer. Native qualification remains separate.
use crate::coordinate::Divider;
use crate::floquet::{EPS0, FloquetView, MU0};

/// Immutable kernel parameter image; the canonical descriptor remains its prefix.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FloquetIndexedView {
    pub base: FloquetView,
    pub by_nxy: Divider,
    pub by_nx: Divider,
}

fn dimensions(nx: u64, ny: u64, nz: u64) -> Option<(u32, u32)> {
    if nx == 0 || ny == 0 || nz == 0 {
        return None;
    }
    let nxy = nx.checked_mul(ny)?;
    let cells = nxy.checked_mul(nz)?;
    if cells > u32::MAX as u64 {
        return None;
    }
    Some((nx as u32, nxy as u32))
}

impl FloquetIndexedView {
    /// Admit exact u32 coordinates; all pointer/array ownership stays with host.
    pub fn new(base: FloquetView) -> Option<Self> {
        if base.polarization > 1 {
            return None;
        }
        let (nx, nxy) = dimensions(base.nx as u64, base.ny as u64, base.nz as u64)?;
        Some(Self {
            base,
            by_nxy: Divider::new(nxy)?,
            by_nx: Divider::new(nx)?,
        })
    }

    #[inline(always)]
    fn decode(&self, q: u32) -> (usize, usize, usize, usize) {
        let (k, ij) = self.by_nxy.quotient_remainder(q);
        let (j, i) = self.by_nx.quotient_remainder(ij);
        (k as usize, ij as usize, j as usize, i as usize)
    }
}

/// Encode the exact 264-byte kernel image from the host's canonical 31 words.
/// There is no transmute, pointer dereference or floating-point recalculation.
/// Source/polarization words must describe the particular graph's RHS column.
pub fn parameter_words(base: &[u64]) -> Result<[u64; 33], &'static str> {
    if base.len() != 31 {
        return Err("indexed Floquet base must contain 31 words");
    }
    if base[28] > 1 {
        return Err("indexed Floquet polarization must be 0 or 1");
    }
    let (nx, nxy) = dimensions(base[0], base[1], base[2])
        .ok_or("indexed Floquet coordinates exceed positive u32 extent")?;
    let pack = |divisor: u32| {
        let reciprocal = if divisor == 1 {
            0
        } else {
            ((1_u64 << 32) / u64::from(divisor)) as u32
        };
        u64::from(divisor) | (u64::from(reciprocal) << 32)
    };
    let mut out = [0; 33];
    out[..31].copy_from_slice(base);
    out[31] = pack(nxy);
    out[32] = pack(nx);
    Ok(out)
}

#[inline(always)]
fn magnetic_source(v: &FloquetView) -> *mut f64 {
    if v.polarization == 0 { v.h[1] } else { v.h[0] }
}

#[inline(always)]
fn electric_source(v: &FloquetView) -> *mut f64 {
    if v.polarization == 0 { v.e[0] } else { v.e[1] }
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
/// Host admits the complete descriptor, unique writers and ordered H/E stages.
#[inline(always)]
pub unsafe fn magnetic_item(p: &FloquetIndexedView, q: usize) {
    // SAFETY: The host admitted every pointer and exact u32 coordinates.
    unsafe {
        let v = &p.base;
        let nxy = v.nx * v.ny;
        let cells = nxy * v.nz;
        let step = *v.clock as usize;
        if q >= cells || step >= v.steps {
            return;
        }
        let (k, _ij, j, i) = p.decode(q as u32);
        let ip = if i + 1 == v.nx { 0 } else { i + 1 };
        let jp = if j + 1 == v.ny { 0 } else { j + 1 };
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
            let h = magnetic_source(v).add(q);
            *h = add(*h, correction);
        }
    }
}

/// # Safety
/// Host admits the complete descriptor, unique writers and ordered H/E stages.
#[inline(always)]
pub unsafe fn electric_item(p: &FloquetIndexedView, q: usize) {
    // SAFETY: The host admitted every pointer and exact u32 coordinates.
    unsafe {
        let v = &p.base;
        let nxy = v.nx * v.ny;
        let cells = nxy * v.nz;
        let step = *v.clock as usize;
        if q >= cells || step >= v.steps {
            return;
        }
        let (k, ij, j, i) = p.decode(q as u32);
        let im = if i == 0 { v.nx - 1 } else { i - 1 };
        let jm = if j == 0 { v.ny - 1 } else { j - 1 };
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
            let e = electric_source(v).add(q);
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
        // SAFETY: Read-only launch registers; host admits a u32 cell count.
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize }
    }
    /// # Safety
    /// Immutable admitted parameter image and unique magnetic/history writers.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_h_indexed(p: FloquetIndexedView) {
        // SAFETY: The host owns every pointer and orders complete stages.
        unsafe {
            magnetic_item(&p, index());
        }
    }
    /// # Safety
    /// Ordered after H; immutable parameter image and unique electric writers.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_floquet_e_indexed(p: FloquetIndexedView) {
        // SAFETY: The host owns every pointer and orders complete stages.
        unsafe {
            electric_item(&p, index());
        }
    }
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod tests {
    use super::*;

    fn arithmetic_request(
        control: metaclaw_harp::floquet::contract::ModelKind,
        grid: [usize; 3],
    ) -> metaclaw_harp::floquet::contract::Request {
        use metaclaw_harp::floquet::contract::*;
        let [nx, ny, nz] = grid;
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

    fn empty_view(nx: usize, ny: usize, nz: usize) -> FloquetView {
        FloquetView {
            nx,
            ny,
            nz,
            dx: 0.13,
            dy: 0.17,
            dz: 0.23,
            dt: 0.29,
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
            clock: core::ptr::null_mut(),
            steps: 384,
            source_k: 17,
            source_h_k: 16,
            polarization: 1,
            direction: -1.,
            solid_pec: 0,
        }
    }

    fn base_words(v: &FloquetView) -> [u64; 31] {
        [
            v.nx as u64,
            v.ny as u64,
            v.nz as u64,
            v.dx.to_bits(),
            v.dy.to_bits(),
            v.dz.to_bits(),
            v.dt.to_bits(),
            v.e[0] as u64,
            v.e[1] as u64,
            v.e[2] as u64,
            v.h[0] as u64,
            v.h[1] as u64,
            v.h[2] as u64,
            v.he[0] as u64,
            v.he[1] as u64,
            v.hh[0] as u64,
            v.hh[1] as u64,
            v.ca as u64,
            v.cb as u64,
            v.pe as u64,
            v.ph as u64,
            v.z_kinds as u64,
            v.source_e as u64,
            v.source_h as u64,
            v.clock as u64,
            v.steps as u64,
            v.source_k as u64,
            v.source_h_k as u64,
            v.polarization as u64,
            v.direction.to_bits(),
            v.solid_pec as u64,
        ]
    }

    #[test]
    fn parameter_image_offsets_words_and_checked_admission() {
        assert_eq!(core::mem::size_of::<FloquetIndexedView>(), 264);
        assert_eq!(core::mem::align_of::<FloquetIndexedView>(), 8);
        assert_eq!(core::mem::offset_of!(FloquetIndexedView, base), 0);
        assert_eq!(core::mem::offset_of!(FloquetIndexedView, by_nxy), 248);
        assert_eq!(core::mem::offset_of!(FloquetIndexedView, by_nx), 256);
        let mut v = empty_view(7, 11, 64);
        v.e = core::array::from_fn(|c| (0x1000 + c * 0x80) as *mut f64);
        v.h = core::array::from_fn(|c| (0x2000 + c * 0x80) as *mut f64);
        v.he = core::array::from_fn(|c| (0x3000 + c * 0x80) as *mut f64);
        v.hh = core::array::from_fn(|c| (0x4000 + c * 0x80) as *mut f64);
        let base = base_words(&v);
        let image = parameter_words(&base).unwrap();
        assert_eq!(&image[..31], &base);
        for (offset, divisor) in [(31, 77_u32), (32, 7)] {
            assert_eq!(image[offset] as u32, divisor);
            assert_eq!(
                (image[offset] >> 32) as u32,
                ((1_u64 << 32) / u64::from(divisor)) as u32
            );
        }
        assert!(parameter_words(&base[..30]).is_err());
        assert!(parameter_words(&[0; 31]).is_err());
        let mut bad_polarization = base;
        bad_polarization[28] = 2;
        assert!(parameter_words(&bad_polarization).is_err());
        let mut invalid = base;
        invalid[0] = u64::MAX;
        assert!(parameter_words(&invalid).is_err());
        invalid[0] = u32::MAX as u64;
        invalid[1] = 1;
        invalid[2] = 1;
        assert!(parameter_words(&invalid).is_ok());
        invalid[2] = 2;
        assert!(parameter_words(&invalid).is_err());
        let unit = parameter_words(&base_words(&empty_view(1, 1, 1))).unwrap();
        assert_eq!(&unit[31..], &[1, 1]);
    }

    #[test]
    fn exact_index_decode_and_wrapped_neighbors_cover_extremes() {
        for [nx, ny, nz] in [
            [1, 1, 1],
            [1, 17, 31],
            [19, 1, 29],
            [7, 11, 64],
            [331, 573, 319],
            [65535, 65535, 1],
            [u32::MAX as usize, 1, 1],
        ] {
            let p = FloquetIndexedView::new(empty_view(nx, ny, nz)).unwrap();
            let nxy = nx * ny;
            let cells = nxy * nz;
            let mut q = 0_u32;
            for sample in 0..1024 {
                let q_usize = match sample {
                    0 => 0,
                    1 => cells - 1,
                    2 => nxy - 1,
                    3 => (nxy - 1).min(cells - 1),
                    _ => {
                        q = q.wrapping_mul(1664525).wrapping_add(1013904223);
                        q as usize % cells
                    }
                };
                let (k, ij, j, i) = p.decode(q_usize as u32);
                assert_eq!(
                    (k, ij, j, i),
                    (
                        q_usize / nxy,
                        q_usize % nxy,
                        (q_usize % nxy) / nx,
                        (q_usize % nxy) % nx
                    )
                );
                let ip = if i + 1 == nx { 0 } else { i + 1 };
                let jp = if j + 1 == ny { 0 } else { j + 1 };
                let im = if i == 0 { nx - 1 } else { i - 1 };
                let jm = if j == 0 { ny - 1 } else { j - 1 };
                assert_eq!(
                    (ip, jp, im, jm),
                    (
                        (i + 1) % nx,
                        (j + 1) % ny,
                        (i + nx - 1) % nx,
                        (j + ny - 1) % ny
                    )
                );
            }
        }
    }

    #[test]
    fn floating_expression_trees_are_copied_verbatim() {
        fn tail<'a>(s: &'a str, field: &str, marker: &str) -> &'a str {
            let s = &s[s.find(field).unwrap()..];
            let s = &s[s.find(marker).unwrap()..];
            &s[..s.find("\n}\n").unwrap() + 3]
        }
        let canonical = include_str!("floquet.rs");
        let indexed = include_str!("floquet_indexed.rs");
        for (field, marker) in [
            ("pub unsafe fn magnetic_item(", "        let dezdy ="),
            ("pub unsafe fn electric_item(", "        let dhydz ="),
        ] {
            // Only admitted 0/1 source pointer selection differs. Floating
            // operations, including all source signs/scales, remain verbatim.
            let actual = tail(indexed, field, marker)
                .replace("magnetic_source(v)", "v.h[1 - v.polarization]")
                .replace("electric_source(v)", "v.e[v.polarization]");
            assert_eq!(tail(canonical, field, marker), actual);
        }
        let helpers = |s: &'static str| {
            let s = &s[s.find("macro_rules! binary").unwrap()..];
            &s[..s.find("/// # Safety").unwrap()]
        };
        assert_eq!(helpers(canonical), helpers(indexed));
    }

    #[test]
    fn indexed_fields_match_cpu_bitwise_all_controls_sources_grids_and_initial_states() {
        use metaclaw_harp::floquet::{
            contract::ModelKind,
            solver::{Plan, State, incident_waveforms},
        };
        for grid in [[6, 8, 64], [7, 11, 64]] {
            for control in [
                ModelKind::Empty,
                ModelKind::Screen,
                ModelKind::SolidPec,
                ModelKind::SolidLossySlab,
            ] {
                let mut plan = Plan::new(arithmetic_request(control, grid)).unwrap();
                plan.set_threads(1).unwrap();
                let g = &plan.request.grid;
                let cells = g.cells();
                let (ca, cb, kinds) = plan.coefficient_arrays();
                let kinds: Vec<u8> = kinds.iter().flatten().map(|x| *x as u8).collect();
                let (pe, ph) = plan.profiles();
                let pe: Vec<f64> = pe.iter().flat_map(|a| [a.inv_kappa, a.b, a.c]).collect();
                let ph: Vec<f64> = ph.iter().flat_map(|a| [a.inv_kappa, a.b, a.c]).collect();
                for column in 0..4 {
                    let port = column / 2;
                    let (source_e, source_h) = incident_waveforms(&plan, port).unwrap();
                    assert!(source_e.iter().any(|a| a.abs() > 0.01));
                    for seeded in [false, true] {
                        let mut cpu = State::new(&plan);
                        if seeded {
                            for c in 0..3 {
                                for k in 1..g.nz {
                                    for ij in 0..g.nx * g.ny {
                                        let q = k * g.nx * g.ny + ij;
                                        cpu.e[c][q] = 1e-4 * ((q + c * cells) as f64 * 0.173).sin();
                                        cpu.h[c][q] =
                                            1e-4 / 377. * ((q + c * cells) as f64 * 0.219).cos();
                                    }
                                }
                            }
                        }
                        let mut e = cpu.e.clone();
                        let mut h = cpu.h.clone();
                        let mut he: [Vec<f64>; 2] = core::array::from_fn(|_| vec![0.; cells]);
                        let mut hh: [Vec<f64>; 2] = core::array::from_fn(|_| vec![0.; cells]);
                        let mut clock = 0_u64;
                        let view = FloquetView {
                            nx: g.nx,
                            ny: g.ny,
                            nz: g.nz,
                            dx: g.dx,
                            dy: g.dy,
                            dz: g.dz,
                            dt: plan.request.dt_s,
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
                            steps: plan.request.steps,
                            source_k: plan.source_k[port],
                            source_h_k: if port == 0 {
                                plan.source_k[port]
                            } else {
                                plan.source_k[port] - 1
                            },
                            polarization: column % 2,
                            direction: if port == 0 { -1. } else { 1. },
                            solid_pec: usize::from(control == ModelKind::SolidPec),
                        };
                        let indexed = FloquetIndexedView::new(view).unwrap();
                        for step in 0..plan.request.steps {
                            // SAFETY: All buffers are owned by this fixture and
                            // stages complete before the opposite-field reads.
                            unsafe {
                                for q in 0..cells {
                                    magnetic_item(&indexed, q);
                                }
                                for q in 0..cells {
                                    electric_item(&indexed, q);
                                }
                            }
                            cpu.step(&plan, column);
                            clock += 1;
                            if step % 32 == 0 || step + 1 == plan.request.steps {
                                for (component, (a, b)) in cpu
                                    .e
                                    .iter()
                                    .chain(&cpu.h)
                                    .zip(e.iter().chain(&h))
                                    .enumerate()
                                {
                                    for (q, (&a, &b)) in a.iter().zip(b).enumerate() {
                                        assert_eq!(
                                            a.to_bits(),
                                            b.to_bits(),
                                            "{grid:?} {control:?} col{column} seeded{seeded} step{step} field{component} q{q}"
                                        );
                                    }
                                }
                                for (component, (a, b)) in cpu
                                    .cpml_histories()
                                    .into_iter()
                                    .zip(he.iter().chain(&hh))
                                    .enumerate()
                                {
                                    for (q, (&a, &b)) in a.iter().zip(b).enumerate() {
                                        assert_eq!(
                                            a.to_bits(),
                                            b.to_bits(),
                                            "{grid:?} {control:?} col{column} seeded{seeded} step{step} CPML{component} q{q}"
                                        );
                                    }
                                }
                            }
                        }
                        assert_eq!(clock as usize, cpu.completed_steps);
                    }
                }
            }
        }
    }
}
