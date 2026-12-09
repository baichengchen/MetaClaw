//! Exact periodic hexagonal-prism control-volume geometry.
//!
//! Every aperture and its intersecting periodic images are clipped against the
//! requested dual cell. Apertures do not overlap because the admitted web is
//! positive, so the clipped areas can be added without inclusion/exclusion.
use super::contract::Geometry;

#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    y: f64,
}

fn clip(poly: &[Point], axis: usize, limit: f64, keep_above: bool) -> Vec<Point> {
    if poly.is_empty() {
        return Vec::new();
    }
    let coord = |p: Point| if axis == 0 { p.x } else { p.y };
    let inside = |p: Point| (coord(p) >= limit) == keep_above;
    let mut result = Vec::with_capacity(poly.len() + 2);
    let mut previous = poly[poly.len() - 1];
    for &current in poly {
        let pin = inside(previous);
        let cin = inside(current);
        if pin != cin {
            let t = (limit - coord(previous)) / (coord(current) - coord(previous));
            result.push(Point {
                x: previous.x + t * (current.x - previous.x),
                y: previous.y + t * (current.y - previous.y),
            });
        }
        if cin {
            result.push(current);
        }
        previous = current;
    }
    result
}

fn area(poly: &[Point]) -> f64 {
    if poly.len() < 3 {
        return 0.;
    }
    // Translate before the shoelace sum to avoid cancellation for tiny cells
    // near the edge of a large supercell.
    let origin = poly[0];
    let mut a = 0.;
    for i in 1..poly.len() - 1 {
        let p = poly[i];
        let q = poly[i + 1];
        a += (p.x - origin.x) * (q.y - origin.y) - (p.y - origin.y) * (q.x - origin.x);
    }
    a.abs() / 2.
}

impl Geometry {
    pub fn lx_m(&self) -> f64 {
        self.lx_mm * 1e-3
    }

    pub fn ly_m(&self) -> f64 {
        self.ly_mm * 1e-3
    }

    pub fn thickness_m(&self) -> f64 {
        self.thickness_mm * 1e-3
    }

    pub fn analytic_open_area_fraction(&self) -> f64 {
        (self.hole_mm / self.pitch_mm).powi(2)
    }
}

/// Fraction of a periodic transverse dual cell occupied by screen material.
/// All coordinates/widths passed to this function are metres. `x`, `y` locate
/// the centre of the dual cell, including cells centred on periodic seams.
pub fn material_fraction_xy(g: &Geometry, x: f64, y: f64, dx: f64, dy: f64) -> f64 {
    debug_assert!(dx > 0. && dy > 0. && dx <= g.lx_m() && dy <= g.ly_m());
    let lx = g.lx_m();
    let ly = g.ly_m();
    // Bring arbitrary translated requests back to one canonical period.
    let x = (x + lx / 2.).rem_euclid(lx) - lx / 2.;
    let y = (y + ly / 2.).rem_euclid(ly) - ly / 2.;
    let bounds = [x - dx / 2., x + dx / 2., y - dy / 2., y + dy / 2.];
    let r = g.hole_mm * 1e-3 / 3_f64.sqrt();
    let mut hole_area = 0.;
    for sign in [-1., 1.] {
        for ix in -1..=1 {
            for iy in -1..=1 {
                let cx = sign * lx / 4. + f64::from(ix) * lx;
                let cy = sign * ly / 4. + f64::from(iy) * ly;
                if cx + g.hole_mm * 0.5e-3 < bounds[0]
                    || cx - g.hole_mm * 0.5e-3 > bounds[1]
                    || cy + r < bounds[2]
                    || cy - r > bounds[3]
                {
                    continue;
                }
                let mut poly: Vec<Point> = (0..6)
                    .map(|i| {
                        let theta = (30. + 60. * f64::from(i)).to_radians();
                        Point {
                            x: cx + r * theta.cos(),
                            y: cy + r * theta.sin(),
                        }
                    })
                    .collect();
                for (axis, limit, above) in [
                    (0, bounds[0], true),
                    (0, bounds[1], false),
                    (1, bounds[2], true),
                    (1, bounds[3], false),
                ] {
                    poly = clip(&poly, axis, limit, above);
                }
                hole_area += area(&poly);
            }
        }
    }
    // Only roundoff is clipped. Positive web makes physical overlaps absent.
    (1. - hole_area / (dx * dy)).clamp(0., 1.)
}

/// Yee electric dual-cell material fractions, x-fast: index = i + nx*j.
/// Ex: (i+1/2,j), Ey: (i,j+1/2), Ez: (i,j), measured from the cell minimum.
pub fn component_material_fractions(g: &Geometry, nx: usize, ny: usize) -> [Vec<f64>; 3] {
    assert!(nx > 0 && ny > 0);
    let dx = g.lx_m() / nx as f64;
    let dy = g.ly_m() / ny as f64;
    let shifts = [(0.5, 0.), (0., 0.5), (0., 0.)];
    std::array::from_fn(|component| {
        let (sx, sy) = shifts[component];
        let mut fraction = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let x = -g.lx_m() / 2. + (i as f64 + sx) * dx;
                let y = -g.ly_m() / 2. + (j as f64 + sy) * dy;
                fraction.push(material_fraction_xy(g, x, y, dx, dy));
            }
        }
        fraction
    })
}

/// Exact axial overlap of a dual cell with the 1-mm screen slab, in metres.
pub fn material_fraction_z(g: &Geometry, z: f64, dz: f64) -> f64 {
    let half = g.thickness_m() / 2.;
    ((z + dz / 2.).min(half) - (z - dz / 2.).max(-half)).max(0.) / dz
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(hole: f64) -> Geometry {
        Geometry {
            hole_mm: hole,
            pitch_mm: hole + 1.,
            lx_mm: hole + 1.,
            ly_mm: (hole + 1.) * 3_f64.sqrt(),
            thickness_mm: 1.,
        }
    }

    #[test]
    fn exact_area_and_half_translation_all_sizes_three_distinct_meshes() {
        for hole in [1.8, 3.7, 5.5, 7.4, 11.1, 14.8] {
            let g = geometry(hole);
            for resolution in [12., 16., 24.] {
                let nx = ((g.lx_mm * resolution / 2.).ceil() as usize) * 2;
                let ny = ((g.ly_mm * resolution / 2.).ceil() as usize) * 2;
                let f = component_material_fractions(&g, nx, ny);
                for a in &f {
                    let open = 1. - a.iter().sum::<f64>() / a.len() as f64;
                    assert!(
                        (open - g.analytic_open_area_fraction()).abs() < 2e-12,
                        "a={hole}, {nx}x{ny}, area={open}"
                    );
                    for j in 0..ny {
                        for i in 0..nx {
                            let shifted = (i + nx / 2) % nx + nx * ((j + ny / 2) % ny);
                            assert!((a[i + nx * j] - a[shifted]).abs() < 2e-11);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn periodic_seams_do_not_gain_air_slots() {
        let g = geometry(3.7);
        let dx = g.lx_m() / 100.;
        let dy = g.ly_m() / 160.;
        for i in 0..160 {
            let y = -g.ly_m() / 2. + i as f64 * dy;
            let a = material_fraction_xy(&g, -g.lx_m() / 2., y, dx, dy);
            let b = material_fraction_xy(&g, g.lx_m() / 2., y + g.ly_m(), dx, dy);
            assert!((a - b).abs() < 1e-12);
        }
        // The physical seam contains both solid web and aperture intersections.
        assert!(material_fraction_xy(&g, -g.lx_m() / 2., 0., dx, dy) > 0.999);
    }

    #[test]
    fn axial_overlap_is_conservative() {
        let g = geometry(1.8);
        for n in [12, 16, 24] {
            let dz = g.thickness_m() / f64::from(n);
            let sum: f64 = (-n..=n)
                .map(|i| material_fraction_z(&g, f64::from(i) * dz, dz) * dz)
                .sum();
            assert!((sum - g.thickness_m()).abs() < 1e-16);
        }
    }
}
