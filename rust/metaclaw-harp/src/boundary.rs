//! Perfect magnetic walls on the dual planes of the existing Yee layout.
//!
//! An exterior PMC is at the midpoint of the first/last primary interval,
//! rather than at its exterior primary node. Tangential H and normal E on
//! that dual plane vanish. The other degrees of freedom and their original
//! curl updates are unchanged. The unused half interval outside the wall is
//! a guard: no active interior electric curl reads its normal H samples.
//!
//! This is the exact odd/even image restriction of the full Yee operator,
//! including on graded grids. The first active tangential E control volume
//! begins at the dual wall, so the existing metric already has the correct
//! half-cell extent; no one-sided derivative or first-order approximation is
//! introduced. CPML can remain active in the directions along the wall.

use crate::Layout;

/// Face order is x_low, x_high, y_low, y_high, z_low, z_high.
/// False retains the existing (primary-plane PEC or exterior CPML) behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoundaryWalls {
    pub pmc: [bool; 6],
}

impl BoundaryWalls {
    /// Whether any exterior dual plane is a perfect magnetic wall.
    pub fn any(&self) -> bool {
        self.pmc.iter().any(|&face| face)
    }

    /// Normal E on a magnetic wall is an odd image and therefore zero.
    /// `t` must identify an electric degree of freedom in `layout`.
    #[inline]
    pub fn excludes_e(&self, layout: &Layout, t: usize) -> bool {
        let (component, point) = layout.decode(t, true);
        (self.pmc[2 * component] && point[component] == 0)
            || (self.pmc[2 * component + 1] && point[component] + 1 == layout.v[component] as usize)
    }

    /// Tangential H on a magnetic wall is an odd image and therefore zero.
    /// `t` must identify a magnetic degree of freedom in `layout`.
    #[inline]
    pub fn excludes_h(&self, layout: &Layout, t: usize) -> bool {
        let (component, point) = layout.decode(t, false);
        (0..3).any(|axis| {
            axis != component
                && ((self.pmc[2 * axis] && point[axis] == 0)
                    || (self.pmc[2 * axis + 1] && point[axis] + 1 == layout.v[axis] as usize))
        })
    }

    /// Prepare the existing CPU/CUDA coefficient representation once.
    /// Zero magnetic coupling is already supported by the original kernels.
    /// Fields must start from the normal zero/reset state; no step-time work,
    /// allocation, additional field storage, or device readback is needed.
    #[cfg(feature = "std")]
    pub fn apply(&self, mesh: &mut crate::physical::PhysicalMesh) -> Result<(), crate::Error> {
        if !self.any() {
            return Ok(());
        }
        mesh.layout.validate()?;
        if mesh.pec.len() != mesh.layout.count(true)
            || mesh.sh.len() != mesh.layout.count(false)
            || mesh.h_excluded.len() != mesh.sh.len()
        {
            return Err(crate::Error::Shape);
        }
        for (t, value) in mesh.pec.iter_mut().enumerate() {
            if self.excludes_e(&mesh.layout, t) {
                *value = 1;
            }
        }
        for (t, value) in mesh.sh.iter_mut().enumerate() {
            if self.excludes_h(&mesh.layout, t) {
                *value = 0.;
                mesh.h_excluded[t] = 1;
            }
        }
        Ok(())
    }
}
