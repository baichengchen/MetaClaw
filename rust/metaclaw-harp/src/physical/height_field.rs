//! Compact XY stepped-dielectric pixels, evaluated against actual Yee dual cells.
//! No per-pixel Solid allocation and no independent-cell electromagnetic model.
use super::{Error, GEOMETRY_COINCIDENCE_M, PhysicalMesh};
/// Caller-owned binary transport. Physics preparation never opens a path or URL.
/// Indices are copied into immutable physical heights only after exact admission.
#[derive(Clone, Copy, Debug)]
pub struct IndexedHeightPayload<'a> {
    pub id: &'a str,
    pub indices: &'a [u8],
}

#[derive(Clone, Debug)]
pub struct HeightField {
    pub id: String,
    pub material: usize,
    pub origin_m: [f64; 3],
    pub pitch_m: [f64; 2],
    pub shape: [usize; 2],
    pub heights_m: Vec<f64>,
}
impl HeightField {
    pub fn validate(&self, material_count: usize) -> Result<(), Error> {
        let count = self.shape[0]
            .checked_mul(self.shape[1])
            .ok_or(Error::Overflow)?;
        if self.id.is_empty()
            || self.material >= material_count
            || self.shape.iter().any(|&n| n == 0 || n > 1024)
            || count > 1_048_576
            || self.heights_m.len() != count
            || self.origin_m.iter().any(|x| !x.is_finite())
            || self.pitch_m.iter().any(|x| !x.is_finite() || *x <= 0.)
            || self.heights_m.iter().any(|x| !x.is_finite() || *x < 0.)
            || !self.heights_m.iter().any(|x| *x > 0.)
        {
            return Err(Error::InvalidCoefficient);
        }
        let b = self.bounds();
        if b.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidCoefficient);
        }
        Ok(())
    }
    pub fn bounds(&self) -> [f64; 6] {
        [
            self.origin_m[0],
            self.origin_m[0] + self.pitch_m[0] * self.shape[0] as f64,
            self.origin_m[1],
            self.origin_m[1] + self.pitch_m[1] * self.shape[1] as f64,
            self.origin_m[2],
            self.origin_m[2] + self.heights_m.iter().copied().fold(0., f64::max),
        ]
    }
    pub fn aligned(&self, axes: &[Vec<f64>; 3]) -> bool {
        let node = |a: usize, v: f64| {
            axes[a]
                .iter()
                .any(|x| (*x - v).abs() <= GEOMETRY_COINCIDENCE_M)
        };
        (0..2).all(|a| {
            (0..=self.shape[a]).all(|i| node(a, self.origin_m[a] + i as f64 * self.pitch_m[a]))
        }) && node(2, self.origin_m[2])
            && self.heights_m.iter().all(|h| node(2, self.origin_m[2] + h))
    }
    /// Visit only pixels intersecting one Yee control volume, in row-major order.
    /// The one-pixel conservative guard avoids floating-point boundary exclusions.
    pub fn for_each_fraction(&self, control: &[f64; 6], mut visit: impl FnMut(f64)) {
        self.for_each_box(control, |_, bounds| {
            let f = PhysicalMesh::fraction(control, &bounds, 0.);
            if f > 0. {
                visit(f);
            }
        });
    }
    /// Actual pixel boxes near a support region, not a flattened slab surrogate.
    pub fn for_each_box(&self, control: &[f64; 6], mut visit: impl FnMut(usize, [f64; 6])) {
        let lo: [usize; 2] = core::array::from_fn(|a| {
            (((control[2 * a] - self.origin_m[a]) / self.pitch_m[a]).floor() - 1.)
                .max(0.)
                .min(self.shape[a] as f64) as usize
        });
        let hi: [usize; 2] = core::array::from_fn(|a| {
            (((control[2 * a + 1] - self.origin_m[a]) / self.pitch_m[a]).ceil() + 1.)
                .max(0.)
                .min(self.shape[a] as f64) as usize
        });
        for y in lo[1]..hi[1] {
            for x in lo[0]..hi[0] {
                let h = self.heights_m[y * self.shape[0] + x];
                if h == 0. {
                    continue;
                }
                let x0 = self.origin_m[0] + x as f64 * self.pitch_m[0];
                let x1 = self.origin_m[0] + (x + 1) as f64 * self.pitch_m[0];
                let y0 = self.origin_m[1] + y as f64 * self.pitch_m[1];
                let y1 = self.origin_m[1] + (y + 1) as f64 * self.pitch_m[1];
                let b = [x0, x1, y0, y1, self.origin_m[2], self.origin_m[2] + h];
                if (0..3).all(|a| control[2 * a] <= b[2 * a + 1] && b[2 * a] <= control[2 * a + 1])
                {
                    visit(y * self.shape[0] + x, b);
                }
            }
        }
    }
}
