use super::input::{Budget, Fixture};
use super::{Result, require};
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Region {
    Air,
    Dielectric,
    Signal,
    Ground,
}
pub fn region(f: Fixture, y: f64, z: f64) -> Region {
    if y.abs() < f.width / 2. && z < 0. && z > -f.thickness {
        Region::Ground
    } else if y.abs() < f.trace / 2. && z > f.height && z < f.height + f.thickness {
        Region::Signal
    } else if y.abs() < f.width / 2. && z > 0. && z < f.height {
        Region::Dielectric
    } else {
        Region::Air
    }
}
pub fn uniform(a: f64, b: f64, n: usize) -> Result<Vec<f64>> {
    require(
        a.is_finite() && b.is_finite() && b > a && n > 0 && n <= 1_000_000,
        "invalid axis",
    )?;
    let mut x = (0..=n)
        .map(|i| a + (b - a) * i as f64 / n as f64)
        .collect::<Vec<_>>();
    x[n] = b;
    require(x.windows(2).all(|v| v[1] > v[0]), "axis underflow")?;
    Ok(x)
}
pub fn join(parts: Vec<Vec<f64>>) -> Vec<f64> {
    let mut out = Vec::new();
    for mut p in parts {
        if !out.is_empty() {
            p.remove(0);
        }
        out.extend(p);
    }
    out
}
fn graded(a: f64, b: f64, h: f64, max: f64) -> Result<Vec<f64>> {
    require(h > 0. && max >= h, "invalid grading")?;
    let midpoint = (a + b) / 2.;
    let mut widths = vec![h];
    let mut total = h;
    while total < (b - a) / 2. {
        let step = (widths.last().unwrap() * 1.25).min(max);
        total += step;
        widths.push(step);
        require(widths.len() < 10000, "axis grading budget")?;
    }
    // Rescale the entire half-axis downward. Clipping only the final cell
    // would create an arbitrarily small cell and violate the frozen1.25 ratio.
    let scale = (b - a) / (2. * total);
    let mut left = vec![a];
    for width in widths {
        left.push(left.last().unwrap() + width * scale);
    }
    *left.last_mut().unwrap() = midpoint;
    let mut result = left.clone();
    result.extend(left[..left.len() - 1].iter().rev().map(|x| a + b - x));
    require(
        result.windows(2).all(|x| x[1] > x[0]),
        "graded axis underflow",
    )?;
    Ok(result)
}
#[derive(Clone)]
pub struct Grid2 {
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub material: Vec<Region>,
}
impl Grid2 {
    pub fn build(f: Fixture, level: usize, margin: f64, budget: Budget) -> Result<Self> {
        require(
            level < 3 && (margin == 8. || margin == 16.),
            "unfrozen cross-section grid",
        )?;
        let bulk = 127e-6 / (1usize << level) as f64;
        let delta = (2. / (super::MU0 * f.copper_sigma * std::f64::consts::TAU * 2e9)).sqrt();
        let edge = delta / (2usize << level) as f64;
        let yp = [
            -f.width / 2. - margin * f.height,
            -f.width / 2.,
            -f.trace / 2.,
            f.trace / 2.,
            f.width / 2.,
            f.width / 2. + margin * f.height,
        ];
        let y = join(
            yp.windows(2)
                .map(|x| graded(x[0], x[1], edge, bulk))
                .collect::<Result<Vec<_>>>()?,
        );
        let z = join(vec![
            graded(-f.thickness - margin * f.height, -f.thickness, edge, bulk)?,
            uniform(-f.thickness, 0., 48 << level)?,
            graded(0., f.height, edge, bulk)?,
            uniform(f.height, f.height + f.thickness, 48 << level)?,
            graded(
                f.height + f.thickness,
                f.height + f.thickness + margin * f.height,
                edge,
                bulk,
            )?,
        ]);
        let n = (y.len() - 1)
            .checked_mul(z.len() - 1)
            .ok_or("grid overflow")?;
        budget.check(n, true)?;
        let mut material = Vec::with_capacity(n);
        for zs in z.windows(2) {
            for ys in y.windows(2) {
                material.push(region(f, (ys[0] + ys[1]) / 2., (zs[0] + zs[1]) / 2.));
            }
        }
        Ok(Self { y, z, material })
    }
    pub fn ny(&self) -> usize {
        self.y.len() - 1
    }
    pub fn nz(&self) -> usize {
        self.z.len() - 1
    }
    pub fn area(&self, i: usize) -> f64 {
        (self.y[i % self.ny() + 1] - self.y[i % self.ny()])
            * (self.z[i / self.ny() + 1] - self.z[i / self.ny()])
    }
}
pub struct Grid3 {
    pub x: Vec<f64>,
    pub section: Grid2,
}
impl Grid3 {
    pub fn build(f: Fixture, level: usize, budget: Budget) -> Result<Self> {
        require(level < 3, "unfrozen DC grid")?;
        let k = 1usize << level;
        let y = uniform(-f.width / 2., f.width / 2., 48 * k)?;
        let z = join(vec![
            uniform(-f.thickness, 0., 2 * k)?,
            uniform(0., f.height, 6 * k)?,
            uniform(f.height, f.height + f.thickness, 2 * k)?,
        ]);
        let n = (24 * k)
            .checked_mul((y.len() - 1) * (z.len() - 1))
            .ok_or("DC grid overflow")?;
        budget.check(n, false)?;
        let mut material = Vec::new();
        for zs in z.windows(2) {
            for ys in y.windows(2) {
                material.push(region(f, (ys[0] + ys[1]) / 2., (zs[0] + zs[1]) / 2.));
            }
        }
        Ok(Self {
            x: uniform(-f.length / 2., f.length / 2., 24 * k)?,
            section: Grid2 { y, z, material },
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_faces_and_invalid_axis() {
        let x = uniform(-0.035, 0., 8).unwrap();
        assert_eq!(x[0], -0.035);
        assert_eq!(x[8], 0.);
        assert!(uniform(1., 1., 2).is_err());
        assert!(uniform(0., 1., 0).is_err());
        let g = graded(0., 1., 0.001, 0.1).unwrap();
        assert_eq!(g[0], 0.);
        assert_eq!(*g.last().unwrap(), 1.);
        assert!(g.windows(2).all(|a| a[1] > a[0]));
        let widths = g.windows(2).map(|x| x[1] - x[0]).collect::<Vec<_>>();
        assert!(widths[0] <= 0.001 * (1. + 1e-12));
        assert!(
            widths
                .windows(2)
                .all(|x| x[0] / x[1] <= 1.25 + 1e-12 && x[1] / x[0] <= 1.25 + 1e-12)
        );
    }
}
