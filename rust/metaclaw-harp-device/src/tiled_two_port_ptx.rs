//! Physical-basis Yee sweeps for one space-time band. H and E launches are
//! ordered on the same stream. Each fused E grid starts with one CTA per
//! included terminal, followed by the disjoint bulk writers.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)
)]

#[cfg(target_arch = "nvptx64")]
mod tiled_abi;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: An invalid kernel invocation cannot return a usable state.
    unsafe { core::arch::nvptx::trap() }
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::tiled_abi::{TiledMetric, TiledParams, TiledPort};
    use core::arch::nvptx::{_block_idx_x, _thread_idx_x};

    // LLVM's NVPTX register classes carry bits. Explicit FMA preserves the
    // rounding of the selected physical-field and sparse-terminal stencils.
    macro_rules! fused {
        ($fn:ident, $ty:ty, $bits:ty, $reg:ident, $ft:literal, $bt:literal) => {
            #[inline(always)]
            fn $fn(a: $ty, b: $ty, c: $ty) -> $ty {
                let out: $bits;
                // SAFETY: Register-only IEEE round-to-nearest fused multiply-add.
                unsafe {
                    core::arch::asm!(
                        concat!("{{ .reg .", $ft, " a,b,c,r; mov.", $bt, " a,{a}; mov.",
                            $bt, " b,{b}; mov.", $bt, " c,{c}; fma.rn.", $ft,
                            " r,a,b,c; mov.", $bt, " {out},r; }}"),
                        a = in($reg) a.to_bits(), b = in($reg) b.to_bits(), c = in($reg) c.to_bits(),
                        out = out($reg) out, options(pure, nomem, nostack)
                    );
                }
                <$ty>::from_bits(out)
            }
        };
    }
    fused!(fma32, f32, u32, reg32, "f32", "b32");
    fused!(fma64, f64, u64, reg64, "f64", "b64");

    struct Cell {
        x: u32,
        y: u32,
        z: u32,
        i: isize,
        nz: isize,
        plane: isize,
    }

    #[inline(always)]
    fn cell(p: &TiledParams, block: u32, lane: u32) -> Option<Cell> {
        let (slab, within) = p.block_divider.quotient_remainder(block);
        let yz = within * 256 + lane;
        let plane = p.ny * p.nz;
        if yz >= plane {
            return None;
        }
        let (y, z) = p.z_divider.quotient_remainder(yz);
        let x = p.first + slab;
        Some(Cell {
            x,
            y,
            z,
            i: (x * plane + yz) as isize,
            nz: p.nz as isize,
            plane: plane as isize,
        })
    }

    #[inline(always)]
    unsafe fn coefficient(table: u64, i: u32) -> f32 {
        let bits: u32;
        // SAFETY: The admitted axis tables are immutable and span the physical axis.
        unsafe {
            core::arch::asm!("ld.global.nc.b32 {bits}, [{p}];",
                bits = out(reg32) bits, p = in(reg64) table + 4 * u64::from(i),
                options(pure, readonly, nostack));
        }
        f32::from_bits(bits)
    }

    #[inline(always)]
    fn curl(a: f32, da: f32, b: f32, db: f32) -> f32 {
        fma32(a, da, -(b * db))
    }

    /// # Safety
    /// Launch ceil(ny*nz/256) CTAs per admitted x slab. All six field arrays
    /// have a zero x slab at each end. The omitted upper exterior has zero
    /// tangential E; a row-wrapped tangential read there accesses a zero face.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_tiled_h_v1(p: TiledParams) {
        unsafe {
            let Some(c) = cell(&p, _block_idx_x() as u32, _thread_idx_x() as u32) else {
                return;
            };
            let [ex, ey, ez] = p.e.map(|ptr| (ptr as *const f32).offset(c.i));
            let [hx, hy, hz] = p.h.map(|ptr| (ptr as *mut f32).offset(c.i));
            let cx = coefficient(p.h_axis[0], c.x);
            let cy = coefficient(p.h_axis[1], c.y);
            let cz = coefficient(p.h_axis[2], c.z);
            *hx += curl(cz, *ey.add(1) - *ey, cy, *ez.offset(c.nz) - *ez);
            *hy += curl(cx, *ez.offset(c.plane) - *ez, cz, *ex.add(1) - *ex);
            *hz += curl(cy, *ex.offset(c.nz) - *ex, cx, *ey.offset(c.plane) - *ey);
        }
    }

    #[inline(always)]
    unsafe fn update_e(ptr: *mut f32, enabled: bool, damping: f32, delta: f32) {
        unsafe {
            *ptr = if enabled {
                let previous = *ptr;
                previous + fma32(damping, previous, delta)
            } else {
                0.0
            };
        }
    }

    /// # Safety
    /// As for H, plus a leading CTA for each set port bit. All supports are
    /// disjoint, fully in-band, lossless Ex, and flagged in the material byte.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_tiled_e_v1(p: TiledParams) {
        unsafe {
            let block = _block_idx_x() as u32;
            let lane = _thread_idx_x() as u32;
            let n_ports = p.port_mask.count_ones();
            if block < n_ports {
                if lane < 32 {
                    let port = if p.port_mask == 2 { 1 } else { block };
                    sparse_port(p.e[0], p.h[1], p.h[2], p.nz, p.ports, port, p.dt, lane);
                }
                return;
            }
            let Some(c) = cell(&p, block - n_ports, lane) else {
                return;
            };
            let [hx, hy, hz] = p.h.map(|ptr| (ptr as *const f32).offset(c.i));
            let [ex, ey, ez] = p.e.map(|ptr| (ptr as *mut f32).offset(c.i));
            let tag = *(p.material as *const u8).offset(c.i);
            let cx = coefficient(p.e_axis[0], c.x);
            let cy = coefficient(p.e_axis[1], c.y);
            let cz = coefficient(p.e_axis[2], c.z);
            // The terminal warp exclusively owns both reads and writes of Ex
            // at tagged intervals. PEC zeroes the relevant bulk components.
            if tag & 8 == 0 {
                let dx = curl(cy, *hz - *hz.offset(-c.nz), cz, *hy - *hy.sub(1));
                update_e(ex, tag & 1 == 0, p.damping, dx);
            }
            let dy = curl(cz, *hx - *hx.sub(1), cx, *hz - *hz.offset(-c.plane));
            let dz = curl(cx, *hy - *hy.offset(-c.plane), cy, *hx - *hx.offset(-c.nz));
            update_e(ey, tag & 2 == 0, p.damping, dy);
            update_e(ez, tag & 4 == 0, p.damping, dz);
        }
    }

    // Convergent warp instructions must execute even on lanes whose final
    // voltage isn't stored. Keep the assembly side-effecting for the optimizer.
    macro_rules! shuffle {
        ($v:expr, $mode:literal, $src:expr) => {{
            let bits = $v.to_bits();
            let lo: u32;
            let hi: u32;
            unsafe {
                core::arch::asm!(
                    concat!("shfl.sync.", $mode, ".b32 {lo}, {x}, {src}, 31, -1;"),
                    concat!("shfl.sync.", $mode, ".b32 {hi}, {y}, {src}, 31, -1;"),
                    x = in(reg32) bits as u32, y = in(reg32) (bits >> 32) as u32,
                    src = in(reg32) $src, lo = out(reg32) lo, hi = out(reg32) hi,
                    options(nomem, nostack)
                );
            }
            f64::from_bits(u64::from(lo) | (u64::from(hi) << 32))
        }};
    }

    #[inline(always)]
    fn warp_sum(mut v: f64) -> f64 {
        for shift in [16u32, 8, 4, 2, 1] {
            v += shuffle!(v, "down", shift);
        }
        shuffle!(v, "idx", 0u32)
    }

    /// The entire first warp participates, padding absent support edges with
    /// zero. Corrected voltage is gathered independently after scattering E.
    #[inline(never)]
    unsafe fn sparse_port(
        ex: u64,
        hy: u64,
        hz: u64,
        nz: u32,
        ports: u64,
        port: u32,
        dt: f64,
        lane: u32,
    ) {
        unsafe {
            let p = *(ports as *const TiledPort).add(port as usize);
            let state = p.state as *mut f64;
            let step = *state.add(4) as u32;
            if step >= p.steps {
                core::arch::nvptx::trap();
            }
            let previous = *state;
            let source = *(p.pulse as *const f64).add(step as usize);
            let mut m = TiledMetric::default();
            let mut free = 0.0;
            let k = lane as usize;
            if lane < p.count {
                m = *(p.metrics as *const TiledMetric).add(k);
                let hz = (hz as *const f32).add(m.index as usize);
                let hy = (hy as *const f32).add(m.index as usize);
                let dhz = f64::from(*hz) - f64::from(*hz.sub(nz as usize));
                let dhy = f64::from(*hy) - f64::from(*hy.sub(1));
                let edge = *(p.edges as *const f64).add(k);
                free = fma64(-m.normalized_z, dhy, fma64(m.normalized_y, dhz, edge));
            }
            let free_v = warp_sum(m.coupling * free);
            let current = fma64(-0.5, previous + free_v, source) / fma64(0.5, p.beta, p.resistance);
            let mut next = 0.0;
            if lane < p.count {
                next = fma64(dt * m.coupling, current, free);
                *(p.edges as *mut f64).add(k) = next;
                *(ex as *mut f32).add(m.index as usize) = (m.ie * next) as f32;
            }
            let voltage = warp_sum(m.coupling * next);
            if lane == 0 {
                let midpoint = 0.5 * (previous + voltage);
                *(state as *mut [f64; 5]) =
                    [voltage, midpoint, current, source, f64::from(step + 1)];
                *(p.history as *mut [f64; 3]).add(step as usize) = [midpoint, current, source];
            }
        }
    }
}
