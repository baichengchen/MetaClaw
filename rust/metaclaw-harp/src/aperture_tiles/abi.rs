//! Device ABI of the aperture-tile kernels, shared by the host (preparation,
//! CPU and CUDA executors) and the `metaclaw-harp-device` kernels.
//!
//! One [`TileDescriptor`] of 8-byte words describes one time-domain run of one
//! tile. Every array is binary64 with 8-byte elements; `ptr[..]` holds host
//! pointers (CPU executor) or device addresses (CUDA executor). Field arrays
//! are indexed `(i * ny + j) * (nz + 1) + k`, z fastest.

/// Number of pointer slots in [`TileDescriptor::ptr`].
pub const POINTERS: usize = 56;

/// Words per row of the step table.
pub const STEP_WORDS: usize = 10;
/// Step-table columns.
pub mod step {
    /// Electric injection pulse at `(n - 1/2) dt`: real and imaginary parts.
    pub const PR: usize = 0;
    pub const PI: usize = 1;
    /// Magnetic injection pulse at `n dt`.
    pub const QR: usize = 2;
    pub const QI: usize = 3;
    /// `dt exp(-j omega n dt)` for E accumulators.
    pub const WE_R: usize = 4;
    pub const WE_I: usize = 5;
    /// `dt exp(-j omega (n + 1/2) dt)` for H accumulators.
    pub const WH_R: usize = 6;
    pub const WH_I: usize = 7;
    /// `stride dt exp(-j omega n dt)` for the top-cell gather.
    pub const GW_R: usize = 8;
    pub const GW_I: usize = 9;
}

/// Words per mesh column of the exit-plane E accumulator: Ex (re, im), Ey (re, im).
pub const ACC_E_WORDS: usize = 4;
/// Words per mesh column of the exit-plane H accumulator: the half plane
/// below the exit node plane (Hx re, im, Hy re, im), then the one above.
pub const ACC_H_WORDS: usize = 8;
/// Edges of one Yee cell whose permittivity depends on that cell's fill.
pub const CELL_EDGES: usize = 12;
/// Words per mesh column of the top-cell gather: the cell that gains material
/// when the column grows, then the cell that loses material when it shrinks;
/// each 12 edges (4 Ex, 4 Ey, 4 Ez) as (re, im).
pub const ACC_G_WORDS: usize = 2 * CELL_EDGES * 2;
/// Words per mesh column of the gather cell table: grow cell, shrink cell
/// (node-plane index of the cell's lower face, stored as binary64 integers).
pub const KT_WORDS: usize = 2;

/// `flags` bits.
pub mod flag {
    /// PEC wall on node plane `i = 0` (absorbing x sides).
    pub const WALL_X: u64 = 1;
    /// PEC wall on node plane `j = 0` (absorbing y sides).
    pub const WALL_Y: u64 = 2;
    /// Electric sheet injection on node plane `k_je`.
    pub const ELECTRIC: u64 = 4;
    /// Magnetic sheet injection on the half planes `k_m - 1` and `k_m`.
    pub const MAGNETIC: u64 = 8;
}

/// Pointer slots.
pub mod ptr {
    pub const EX: usize = 0;
    pub const EY: usize = 1;
    pub const EZ: usize = 2;
    pub const HX: usize = 3;
    pub const HY: usize = 4;
    pub const HZ: usize = 5;
    /// E update coefficients on node planes `mat_lo..mat_hi`, indexed
    /// `col * (mat_hi - mat_lo) + (k - mat_lo)`.
    pub const CAX: usize = 6;
    pub const CBX: usize = 7;
    pub const CAY: usize = 8;
    pub const CBY: usize = 9;
    pub const CAZ: usize = 10;
    pub const CBZ: usize = 11;
    /// Axis profiles, six per axis: `1/(kappa d)`, `b`, `c` at E positions,
    /// then the same at H (half-cell) positions. x and y have `n` entries,
    /// z has `nz + 1`.
    pub const AXIS_X: usize = 12;
    pub const AXIS_Y: usize = 18;
    pub const AXIS_Z: usize = 24;
    pub const IK_E: usize = 0;
    pub const B_E: usize = 1;
    pub const C_E: usize = 2;
    pub const IK_H: usize = 3;
    pub const B_H: usize = 4;
    pub const C_H: usize = 5;
    /// CPML memory variables, stored on the PML slabs only.
    pub const PSI_EX_Y: usize = 30;
    pub const PSI_EX_Z: usize = 31;
    pub const PSI_EY_Z: usize = 32;
    pub const PSI_EY_X: usize = 33;
    pub const PSI_EZ_X: usize = 34;
    pub const PSI_EZ_Y: usize = 35;
    pub const PSI_HX_Y: usize = 36;
    pub const PSI_HX_Z: usize = 37;
    pub const PSI_HY_Z: usize = 38;
    pub const PSI_HY_X: usize = 39;
    pub const PSI_HZ_X: usize = 40;
    pub const PSI_HZ_Y: usize = 41;
    /// Sheet patterns, `(re, im)` per mesh column.
    pub const JX: usize = 42;
    pub const JY: usize = 43;
    pub const MX: usize = 44;
    pub const MY: usize = 45;
    /// Step table, [`super::STEP_WORDS`] per step.
    pub const STEPS: usize = 46;
    pub const ACC_E: usize = 47;
    pub const ACC_H: usize = 48;
    pub const KT: usize = 49;
    pub const ACC_G: usize = 50;
    /// One word per mesh column.
    pub const ENERGY: usize = 51;
    /// Column height in units of `dz` above the base plane, one per column.
    pub const HEIGHT: usize = 52;
}

/// One run of one tile. Exactly `23 + POINTERS` 8-byte words.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileDescriptor {
    pub nx: u64,
    pub ny: u64,
    /// Cells along z; node planes are `0..=nz`.
    pub nz: u64,
    pub flags: u64,
    /// Node planes `mat_lo..mat_hi` carry stored E coefficients.
    pub mat_lo: u64,
    pub mat_hi: u64,
    /// CPML thickness in mesh cells on each side of x, y and z (0: none).
    pub px: u64,
    pub py: u64,
    pub pz: u64,
    /// Node plane of the electric sheet.
    pub k_je: u64,
    /// Node plane straddled by the magnetic sheet.
    pub k_m: u64,
    /// Exit node plane (observation).
    pub k_exit: u64,
    /// Base node plane of the height field.
    pub k_base: u64,
    /// `dt / mu0`.
    pub dth: f64,
    /// Vacuum `dt / eps0`.
    pub cb0: f64,
    pub idx: f64,
    pub idy: f64,
    pub idz: f64,
    pub dt: f64,
    pub eps0: f64,
    /// `epsilon_r - 1`.
    pub chi: f64,
    /// Bulk conductivity (S/m).
    pub sigma: f64,
    /// `eta0^2`, the H weight of the stop-rule energy.
    pub eta0_sq: f64,
    pub ptr: [u64; POINTERS],
}

/// Words in a descriptor.
pub const DESCRIPTOR_WORDS: usize = 23 + POINTERS;

impl TileDescriptor {
    /// The descriptor as 8-byte words in ABI order.
    pub fn words(&self) -> [u64; DESCRIPTOR_WORDS] {
        let mut out = [0u64; DESCRIPTOR_WORDS];
        let head = [
            self.nx,
            self.ny,
            self.nz,
            self.flags,
            self.mat_lo,
            self.mat_hi,
            self.px,
            self.py,
            self.pz,
            self.k_je,
            self.k_m,
            self.k_exit,
            self.k_base,
            self.dth.to_bits(),
            self.cb0.to_bits(),
            self.idx.to_bits(),
            self.idy.to_bits(),
            self.idz.to_bits(),
            self.dt.to_bits(),
            self.eps0.to_bits(),
            self.chi.to_bits(),
            self.sigma.to_bits(),
            self.eta0_sq.to_bits(),
        ];
        out[..23].copy_from_slice(&head);
        out[23..].copy_from_slice(&self.ptr);
        out
    }

    /// Mesh columns.
    pub fn columns(&self) -> u64 {
        self.nx * self.ny
    }

    /// Field words per array.
    pub fn field_words(&self) -> u64 {
        self.columns() * (self.nz + 1)
    }
}

/// PML slab slot of position `i` on an axis of `n` cells with `p` PML cells
/// per side: `0..p` below, `p..2p` above, `None` between.
#[inline(always)]
pub fn slab_slot(i: usize, n: usize, p: usize) -> Option<usize> {
    if i < p {
        Some(i)
    } else if i >= n - p {
        Some(p + i - (n - p))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_is_plain_words() {
        assert_eq!(core::mem::size_of::<TileDescriptor>(), 8 * DESCRIPTOR_WORDS);
        assert_eq!(core::mem::align_of::<TileDescriptor>(), 8);
        assert_eq!(core::mem::offset_of!(TileDescriptor, dth), 13 * 8);
        assert_eq!(core::mem::offset_of!(TileDescriptor, ptr), 23 * 8);
    }

    #[test]
    fn slab_slots_cover_both_sides() {
        assert_eq!(slab_slot(0, 20, 4), Some(0));
        assert_eq!(slab_slot(3, 20, 4), Some(3));
        assert_eq!(slab_slot(4, 20, 4), None);
        assert_eq!(slab_slot(15, 20, 4), None);
        assert_eq!(slab_slot(16, 20, 4), Some(4));
        assert_eq!(slab_slot(19, 20, 4), Some(7));
        assert_eq!(slab_slot(5, 20, 0), None);
    }
}
