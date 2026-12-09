//! Exact nonzero electric material-derivative support, without scanning a volume.
//! This is a support/budget plan, not approximate fields or an adjoint executor.
//! Fixed mesh, unit mu, and non-kink heights only. Consumers must also establish
//! vacuum source/observer/CPML collars before localized gradient contraction.
use super::{
    HeightField, Material, Solid,
    height_derivative::{HeightDerivativeError, HeightDerivativePlan},
    interval,
};
use crate::{
    Error,
    tiled_grid::{Bounds64, Field, GlobalYee64},
};
type Result<T> = std::result::Result<T, HeightDerivativeError>;
pub struct HeightSupport64<'a> {
    axes: &'a [Vec<f64>; 3],
    heights: &'a [HeightField],
    materials: &'a [Material],
    layout: GlobalYee64,
    derivative: HeightDerivativePlan<'a>,
}
#[derive(Clone, Debug)]
pub struct PixelSupport64 {
    pub rectangles: [Option<Bounds64>; 3],
    pub samples: u64,
    pub maximum_indexed_complex_bytes: u64,
}
fn first(mut lo: u64, mut hi: u64, predicate: impl Fn(u64) -> bool) -> u64 {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if predicate(mid) {
            hi = mid
        } else {
            lo = mid + 1
        }
    }
    lo
}
impl<'a> HeightSupport64<'a> {
    pub fn new(
        axes: &'a [Vec<f64>; 3],
        materials: &'a [Material],
        boxes: &'a [Solid],
        heights: &'a [HeightField],
    ) -> Result<Self> {
        if materials.iter().any(|m| m.mu_r != [1.; 3]) {
            return Err(Error::InvalidCoefficient.into());
        }
        let derivative = HeightDerivativePlan::new(axes, materials, boxes, heights)?;
        let layout = GlobalYee64::new(axes.each_ref().map(|a| (a.len() - 1) as u64))?;
        Ok(Self {
            axes,
            heights,
            materials,
            layout,
            derivative,
        })
    }
    /// No samples are emitted or allocated until the full per-pixel budget passes.
    /// Entries shared by pixels are deliberately counted repeatedly: no unproved
    /// deduplication credit. 24 bytes = global u64 index + complex FP64 field.
    pub fn pixel(
        &self,
        field: usize,
        pixel: usize,
        max_samples: u64,
        max_bytes: u64,
    ) -> Result<PixelSupport64> {
        let h = self.heights.get(field).ok_or(Error::InvalidIndex)?;
        let height = *h.heights_m.get(pixel).ok_or(Error::InvalidIndex)?;
        if height == 0. {
            return Err(HeightDerivativeError::Nondifferentiable);
        }
        let xy = [pixel % h.shape[0], pixel / h.shape[0]];
        let top = h.origin_m[2] + height;
        let mut rectangles = [None; 3];
        let mut samples = 0u64;
        for (c, slot) in rectangles.iter_mut().enumerate() {
            let all = self
                .layout
                .bounds(Field::Electric, c)
                .ok_or(Error::InvalidIndex)?;
            let mut b = all;
            for (a, &pixel_axis) in xy.iter().enumerate() {
                let lo = h.origin_m[a] + pixel_axis as f64 * h.pitch_m[a];
                let hi = h.origin_m[a] + (pixel_axis + 1) as f64 * h.pitch_m[a];
                let node = a != c;
                b.start[a] = first(all.start[a], all.end[a], |q| {
                    interval(&self.axes[a], node, q as usize).1 > lo
                });
                b.end[a] = first(b.start[a], all.end[a], |q| {
                    interval(&self.axes[a], node, q as usize).0 >= hi
                });
            }
            if (0..2).any(|a| b.start[a] >= b.end[a]) {
                continue;
            }
            let z = first(all.start[2], all.end[2], |q| {
                interval(&self.axes[2], 2 != c, q as usize).1 >= top
            });
            if z == all.end[2] {
                continue;
            }
            let (lo, hi) = interval(&self.axes[2], 2 != c, z as usize);
            if top == lo || top == hi {
                return Err(HeightDerivativeError::Nondifferentiable);
            }
            if top < lo || top > hi || h.origin_m[2] >= hi {
                continue;
            }
            let m = &self.materials[h.material];
            if m.epsilon_r[c] == 1. && m.sigma_s_m == 0. {
                continue;
            }
            b.start[2] = z;
            b.end[2] = z + 1;
            let n = b.count()?;
            samples = samples.checked_add(n).ok_or(Error::Overflow)?;
            *slot = Some(b);
        }
        let bytes = samples.checked_mul(24).ok_or(Error::Overflow)?;
        if samples > max_samples || bytes > max_bytes {
            return Err(Error::Overflow.into());
        }
        Ok(PixelSupport64 {
            rectangles,
            samples,
            maximum_indexed_complex_bytes: bytes,
        })
    }
    pub fn verify_and_visit(
        &self,
        field: usize,
        pixel: usize,
        support: &PixelSupport64,
        mut visit: impl FnMut(usize, [u64; 3], u64),
    ) -> Result<()> {
        let exact = self.pixel(
            field,
            pixel,
            support.samples,
            support.maximum_indexed_complex_bytes,
        )?;
        if exact.rectangles != support.rectangles
            || exact.samples != support.samples
            || exact.maximum_indexed_complex_bytes != support.maximum_indexed_complex_bytes
        {
            return Err(Error::Shape.into());
        }
        for (c, b) in support.rectangles.iter().enumerate() {
            if let Some(b) = b {
                for x in b.start[0]..b.end[0] {
                    for y in b.start[1]..b.end[1] {
                        for z in b.start[2]..b.end[2] {
                            let q = [x, y, z];
                            let d = self.derivative.electric(field, pixel, c, q)?;
                            if d.mass == 0. && d.loss == 0. {
                                return Err(Error::InvalidCoefficient.into());
                            }
                            visit(
                                c,
                                q,
                                self.layout
                                    .index(Field::Electric, c, q)
                                    .ok_or(Error::InvalidIndex)?,
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
impl PixelSupport64 {
    /// Explicit source/observer derivative-support exclusion in global Yee coordinates.
    pub fn excludes(&self, protected: &[(usize, [u64; 3])]) -> bool {
        protected
            .iter()
            .all(|(c, q)| *c < 3 && self.rectangles[*c].is_none_or(|b| !b.contains(*q)))
    }
}
