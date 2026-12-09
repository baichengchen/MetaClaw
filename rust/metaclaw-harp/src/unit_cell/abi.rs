//! Device ABI of the unit-cell kernels, shared by the host (preparation, CPU
//! and CUDA executors) and the `metaclaw-harp-device` kernels.
//!
//! One [`CellDescriptor`] of 8-byte words describes one time-domain run of
//! one cell. Every array is binary64; `ptr[..]` holds host pointers (CPU
//! executor) or device addresses (CUDA executor). Field arrays are indexed
//! `(i * ny + j) * (nz + 1) + k`, z fastest. x and y wrap periodically; z has
//! CPML of `pz_lo` cells at the bottom (0: the bottom node plane is a PEC
//! wall) and `pz_hi` cells at the top, both backed by a PEC wall.

/// Number of pointer slots in [`CellDescriptor::ptr`].
pub const POINTERS: usize = 27;

/// Words per step of the observation series: mean Ex and Ey on the
/// reflection plane, then mean Ex and Ey on the transmission plane.
pub const SERIES_WORDS: usize = 4;

/// Steps buffered in the per-row partial sums before the series kernel folds
/// them (one series launch per `PARTIAL_RING` steps).
pub const PARTIAL_RING: usize = 64;

/// `flags` bits.
pub mod flag {
    /// The soft source drives Ey (otherwise Ex).
    pub const SOURCE_Y: u64 = 1;
}

/// Pointer slots.
pub mod ptr {
    pub const EX: usize = 0;
    pub const EY: usize = 1;
    pub const EZ: usize = 2;
    pub const HX: usize = 3;
    pub const HY: usize = 4;
    pub const HZ: usize = 5;
    /// E update coefficients of node planes `mat_lo..mat_hi`, indexed
    /// `col * (mat_hi - mat_lo) + (k - mat_lo)`. A PEC edge has `ca = cb = 0`.
    pub const CAX: usize = 6;
    pub const CBX: usize = 7;
    pub const CAY: usize = 8;
    pub const CBY: usize = 9;
    pub const CAZ: usize = 10;
    pub const CBZ: usize = 11;
    /// z profiles (`nz + 1` entries each): `1/(kappa dz)`, `b`, `c` at node
    /// planes, then the same at half planes.
    pub const IK_E: usize = 12;
    pub const B_E: usize = 13;
    pub const C_E: usize = 14;
    pub const IK_H: usize = 15;
    pub const B_H: usize = 16;
    pub const C_H: usize = 17;
    /// CPML memory of the z derivatives, `columns * (pz_lo + pz_hi)` words.
    pub const PSI_EX_Z: usize = 18;
    pub const PSI_EY_Z: usize = 19;
    pub const PSI_HX_Z: usize = 20;
    pub const PSI_HY_Z: usize = 21;
    /// Source amplitude added to the driven E component at step row `n`.
    pub const PULSE: usize = 22;
    /// Per-row sums: `PARTIAL_RING * nx * SERIES_WORDS` words.
    pub const PARTIAL: usize = 23;
    /// Plane means, `SERIES_WORDS` per step.
    pub const SERIES: usize = 24;
    /// Stop-rule energy, one word per mesh column.
    pub const ENERGY: usize = 25;
    /// Completed steps as a binary64 integer (graph-driven stepping reads
    /// the step row from here instead of a kernel parameter).
    pub const STEP: usize = 26;
}

/// One run of one cell. Exactly `HEAD_WORDS + POINTERS` 8-byte words.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellDescriptor {
    pub nx: u64,
    pub ny: u64,
    /// Cells along z; node planes are `0..=nz`.
    pub nz: u64,
    pub flags: u64,
    /// Node planes `mat_lo..mat_hi` carry stored E coefficients.
    pub mat_lo: u64,
    pub mat_hi: u64,
    /// CPML cells at the bottom (0: PEC bottom wall) and at the top.
    pub pz_lo: u64,
    pub pz_hi: u64,
    /// Node plane of the soft source sheet.
    pub k_src: u64,
    /// Node plane of the reflection observation.
    pub k_refl: u64,
    /// Node plane of the transmission observation (any plane when unused).
    pub k_trans: u64,
    /// `dt / mu0`.
    pub dth: f64,
    /// Vacuum `dt / eps0`.
    pub cb0: f64,
    pub idx: f64,
    pub idy: f64,
    pub idz: f64,
    /// `eta0^2`, the H weight of the stop-rule energy.
    pub eta0_sq: f64,
    /// `1 / (nx * ny)`.
    pub inv_columns: f64,
    pub ptr: [u64; POINTERS],
}

/// Words before the pointer table.
pub const HEAD_WORDS: usize = 18;
/// Words in a descriptor.
pub const DESCRIPTOR_WORDS: usize = HEAD_WORDS + POINTERS;

impl CellDescriptor {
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
            self.pz_lo,
            self.pz_hi,
            self.k_src,
            self.k_refl,
            self.k_trans,
            self.dth.to_bits(),
            self.cb0.to_bits(),
            self.idx.to_bits(),
            self.idy.to_bits(),
            self.idz.to_bits(),
            self.eta0_sq.to_bits(),
            self.inv_columns.to_bits(),
        ];
        out[..HEAD_WORDS].copy_from_slice(&head);
        out[HEAD_WORDS..].copy_from_slice(&self.ptr);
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

/// CPML slot of node plane / half plane `k` on a z axis of `nz` cells with
/// `lo` cells at the bottom and `hi` at the top: `0..lo` below, `lo..lo+hi`
/// above, `None` between.
#[inline(always)]
pub fn z_slot(k: usize, nz: usize, lo: usize, hi: usize) -> Option<usize> {
    if k < lo {
        Some(k)
    } else if k >= nz - hi {
        Some(lo + k - (nz - hi))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_is_plain_words() {
        assert_eq!(core::mem::size_of::<CellDescriptor>(), 8 * DESCRIPTOR_WORDS);
        assert_eq!(core::mem::align_of::<CellDescriptor>(), 8);
        assert_eq!(core::mem::offset_of!(CellDescriptor, dth), 11 * 8);
        assert_eq!(core::mem::offset_of!(CellDescriptor, ptr), HEAD_WORDS * 8);
    }

    #[test]
    fn z_slots_cover_both_sides() {
        assert_eq!(z_slot(0, 40, 0, 8), None);
        assert_eq!(z_slot(31, 40, 0, 8), None);
        assert_eq!(z_slot(32, 40, 0, 8), Some(0));
        assert_eq!(z_slot(39, 40, 0, 8), Some(7));
        assert_eq!(z_slot(3, 40, 4, 8), Some(3));
        assert_eq!(z_slot(4, 40, 4, 8), None);
        assert_eq!(z_slot(33, 40, 4, 8), Some(5));
    }
}
