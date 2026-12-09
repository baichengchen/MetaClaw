//! Exterior-only CPML adapter and compact PEC box edge membership.
use super::{CpmlSettings, cpml_profiles_for_global_axes};
use crate::{
    Error,
    tiled_grid::{Bounds64, Field, GlobalYee64},
    yee_transport64::AxisCpml64,
};
pub fn exterior_cpml(
    axes: &[Vec<f64>; 3],
    dt: f64,
    layers: [[usize; 2]; 3],
    settings: CpmlSettings,
) -> Result<AxisCpml64, Error> {
    let flat = cpml_profiles_for_global_axes(axes, dt, layers, settings)?;
    let mut electric = core::array::from_fn(|_| Vec::new());
    let mut magnetic = core::array::from_fn(|_| Vec::new());
    let mut offset = 0;
    for a in 0..3 {
        for (n, out) in [
            (axes[a].len(), &mut electric[a]),
            (axes[a].len() - 1, &mut magnetic[a]),
        ] {
            for _ in 0..n {
                out.push([flat[offset], flat[offset + 1], flat[offset + 2]]);
                offset += 3;
            }
        }
    }
    let p = AxisCpml64 { electric, magnetic };
    p.validate(axes.each_ref().map(|a| (a.len() - 1) as u64))?;
    Ok(p)
}
/// Immutable compact membership of already selected PEC boxes/sheets.
/// No finite conductivity, galvanic/terminal validation, or scene-selection fallback.
pub struct PecBoxes64 {
    layout: GlobalYee64,
    ranges: Vec<(usize, Bounds64)>,
}
impl PecBoxes64 {
    pub fn new(axes: &[Vec<f64>; 3], boxes: &[[f64; 6]]) -> Result<Self, Error> {
        if axes.iter().any(|a| {
            a.len() < 3 || a.iter().any(|x| !x.is_finite()) || a.windows(2).any(|w| w[0] >= w[1])
        }) {
            return Err(Error::InvalidGrid);
        }
        let layout = GlobalYee64::new(axes.each_ref().map(|a| (a.len() - 1) as u64))?;
        let mut ranges = Vec::new();
        for b in boxes {
            if b.iter().any(|v| !v.is_finite()) || (0..3).any(|a| b[2 * a] > b[2 * a + 1]) {
                return Err(Error::InvalidGrid);
            }
            let mut limits = [[0u64; 2]; 3];
            for a in 0..3 {
                for side in 0..2 {
                    let mut found = axes[a]
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| (**v - b[2 * a + side]).abs() <= 1e-12);
                    let i = found.next().ok_or(Error::InvalidGrid)?.0;
                    if found.next().is_some() {
                        return Err(Error::InvalidGrid);
                    }
                    limits[a][side] = i as u64;
                }
            }
            let before = ranges.len();
            for c in 0..3 {
                if limits[c][0] == limits[c][1] {
                    continue;
                }
                let range = Bounds64 {
                    start: limits.map(|x| x[0]),
                    end: core::array::from_fn(|a| limits[a][1] + u64::from(a != c)),
                };
                let allowed = layout
                    .bounds(Field::Electric, c)
                    .ok_or(Error::InvalidIndex)?;
                if (0..3)
                    .any(|a| range.start[a] < allowed.start[a] || range.end[a] > allowed.end[a])
                {
                    return Err(Error::InvalidIndex);
                }
                ranges.push((c, range));
            }
            if before == ranges.len() {
                return Err(Error::InvalidGrid);
            }
        }
        Ok(Self { layout, ranges })
    }
    pub fn electric_pec(&self, c: usize, q: [u64; 3]) -> Result<bool, Error> {
        if self.layout.index(Field::Electric, c, q).is_none() {
            return Err(Error::InvalidIndex);
        }
        Ok(self
            .ranges
            .iter()
            .any(|(component, b)| *component == c && b.contains(q)))
    }
    pub fn layout(&self) -> GlobalYee64 {
        self.layout
    }
}
