//! Circle/rectangle CSG on individual Yee edges and sheet windows.
use super::via;
use crate::layout_em::Result;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) type Rect = [f64; 4];
pub(crate) type Edge = [usize; 4];
pub(crate) type Window = [usize; 4];
const TOL: f64 = 1e-9;
const F_MIN: f64 = 0.05;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Circle {
    pub center: [f64; 2],
    pub radius: f64,
}

impl Circle {
    pub fn touches(self, r: Rect) -> bool {
        let x = self.center[0].clamp(r[0], r[1]);
        let y = self.center[1].clamp(r[2], r[3]);
        self.inside([x, y], true)
    }
    fn inside(self, p: [f64; 2], closed: bool) -> bool {
        let distance = (p[0] - self.center[0]).hypot(p[1] - self.center[1]);
        if closed {
            distance <= self.radius + TOL
        } else {
            distance < self.radius - TOL
        }
    }

    fn chord(self, c: usize, fixed: f64, span: [f64; 2]) -> Option<[f64; 2]> {
        let q = via::circle_edge_fraction(self.center, self.radius, c, fixed, span).ok()?;
        if q == 0. {
            return None;
        }
        let offset = fixed - self.center[1 - c];
        let h = ((self.radius - offset) * (self.radius + offset))
            .max(0.)
            .sqrt();
        Some([
            span[0].max(self.center[c] - h),
            span[1].min(self.center[c] + h),
        ])
    }
}

#[derive(Default)]
pub(crate) struct LayerCuts {
    pub pads: Vec<Circle>,
    pub antipads: Vec<Circle>,
    pub windows: Vec<Window>,
}

fn merge(mut spans: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut result: Vec<[f64; 2]> = Vec::new();
    for span in spans {
        if let Some(last) = result.last_mut().filter(|last| last[1] >= span[0]) {
            last[1] = last[1].max(span[1]);
        } else {
            result.push(span);
        }
    }
    result
}

fn adaptive_simpson(
    f: &impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    samples: [f64; 3],
    tolerance: f64,
    depth: u32,
) -> f64 {
    let [fa, fm, fb] = samples;
    let mid = (a + b) / 2.;
    let left = f((a + mid) / 2.);
    let right = f((mid + b) / 2.);
    let whole = (b - a) * (fa + 4. * fm + fb) / 6.;
    let split = (b - a) * (fa + 4. * left + 2. * fm + 4. * right + fb) / 12.;
    let correction = (split - whole) / 15.;
    if depth == 0 || correction.abs() <= tolerance {
        split + correction
    } else {
        adaptive_simpson(f, a, mid, [fa, left, fm], tolerance / 2., depth - 1)
            + adaptive_simpson(f, mid, b, [fm, right, fb], tolerance / 2., depth - 1)
    }
}

impl LayerCuts {
    pub fn add_windows(&mut self, axes: &[Vec<f64>; 3]) -> Result<()> {
        for circle in self.pads.iter().chain(&self.antipads) {
            let mut w = [0; 4];
            for c in 0..2 {
                let lo = axes[c].partition_point(|&x| x <= circle.center[c] - circle.radius + TOL);
                let hi = axes[c].partition_point(|&x| x < circle.center[c] + circle.radius - TOL);
                if lo == 0 || hi == axes[c].len() {
                    return Err("Via circle window is outside the mesh".into());
                }
                w[2 * c] = lo - 1;
                w[2 * c + 1] = hi;
            }
            self.windows.push(w);
        }
        Ok(())
    }

    pub fn contains(&self, metal: &[Rect], point: [f64; 2]) -> bool {
        let metal = metal
            .iter()
            .any(|r| (0..2).all(|a| point[a] >= r[2 * a] - TOL && point[a] <= r[2 * a + 1] + TOL));
        (metal && !self.antipads.iter().any(|c| c.inside(point, false)))
            || self.pads.iter().any(|c| c.inside(point, true))
    }

    pub fn covered(&self, metal: &[Rect], c: usize, fixed: f64, span: [f64; 2]) -> f64 {
        let d = 1 - c;
        let mut on: Vec<_> = metal
            .iter()
            .filter_map(|r| {
                if fixed < r[2 * d] - TOL || fixed > r[2 * d + 1] + TOL {
                    return None;
                }
                let lo = span[0].max(r[2 * c]);
                let hi = span[1].min(r[2 * c + 1]);
                (lo < hi).then_some([lo, hi])
            })
            .collect();
        for hole in self.antipads.iter().filter_map(|v| v.chord(c, fixed, span)) {
            on = on
                .into_iter()
                .flat_map(|[lo, hi]| {
                    [[lo, hi.min(hole[0])], [lo.max(hole[1]), hi]]
                        .into_iter()
                        .filter(|p| p[0] < p[1])
                })
                .collect();
        }
        on.extend(self.pads.iter().filter_map(|v| v.chord(c, fixed, span)));
        merge(on).iter().map(|p| p[1] - p[0]).sum()
    }

    pub fn free_area_fraction(&self, metal: &[Rect], [x0, x1, y0, y1]: Rect) -> f64 {
        let area = (x1 - x0) * (y1 - y0);
        let mut breaks = vec![y0, y1];
        let mut x_edges = vec![x0, x1];
        for &[lo, hi, bottom, top] in metal {
            breaks.extend([bottom, top]);
            x_edges.extend([lo, hi]);
        }
        for circle in self.pads.iter().chain(&self.antipads) {
            let [cx, cy] = circle.center;
            let r = circle.radius;
            breaks.extend([cy - r, cy + r]);
            for &x in &x_edges {
                let d = (x - cx).abs();
                if d < r {
                    let height = ((r - d) * (r + d)).sqrt();
                    breaks.extend([cy - height, cy + height]);
                }
            }
        }
        breaks.retain(|&y| y >= y0 && y <= y1);
        breaks.sort_by(f64::total_cmp);
        breaks.dedup();
        let tolerance = 1e-14_f64.min(area * 2e-13);
        let mut covered = 0.;
        for w in breaks.windows(2) {
            let [a, b] = [w[0], w[1]];
            let mid = (a + b) / 2.;
            // A rectangle enters or leaves only at a breakpoint. Use the
            // interior roster at both endpoints to integrate its one-sided limit.
            let active: Vec<_> = metal.iter().copied()
                .filter(|r| r[2] <= mid && mid <= r[3]).collect();
            let width = |y| self.covered(&active, 0, y, [x0, x1]);
            covered += adaptive_simpson(&width, a, b, [width(a), width(mid), width(b)],
                tolerance * (b - a) / (y1 - y0), 28);
        }
        (1. - covered / area).clamp(0., 1.)
    }

    pub fn emit(
        &self,
        axes: &[Vec<f64>; 3],
        z: usize,
        metal: &[Rect],
        entries: &mut Entries,
    ) -> Result<()> {
        let mut edges = BTreeSet::new();
        for &[x0, x1, y0, y1] in &self.windows {
            for i in x0..=x1 {
                for j in y0..=y1 {
                    if i < x1 {
                        edges.insert([0, i, j, z]);
                    }
                    if j < y1 {
                        edges.insert([1, i, j, z]);
                    }
                    if edges.len() > 4_194_304 {
                        return Err("edge_overrides: more than 4194304 entries".into());
                    }
                }
            }
        }
        for edge in edges {
            let [c, i, j, _] = edge;
            let q = [i, j];
            let span = [axes[c][q[c]], axes[c][q[c] + 1]];
            let length = span[1] - span[0];
            let covered = self.covered(metal, c, axes[1 - c][q[1 - c]], span);
            if covered <= TOL {
                continue;
            }
            let free = (1. - covered / length).clamp(0., 1.);
            if free < F_MIN || free * length <= TOL {
                entries.pec(edge);
            } else {
                entries.mass(edge, 1. / free)?;
            }
        }
        let mut faces = BTreeSet::new();
        for &[x0, x1, y0, y1] in &self.windows {
            for i in x0..x1 {
                for j in y0..y1 {
                    faces.insert((i, j));
                }
            }
        }
        for (i, j) in faces {
            let rim = [[0, i, j, z], [0, i, j + 1, z], [1, i, j, z], [1, i + 1, j, z]];
            if rim.iter().all(|edge| entries.electric.get(edge).is_some_and(Option::is_none)) {
                continue;
            }
            let face = [axes[0][i], axes[0][i + 1], axes[1][j], axes[1][j + 1]];
            let free = self.free_area_fraction(metal, face);
            if free <= 1. - 1e-12 {
                entries.face([2, i, j, z], 1. / free.max(0.25).sqrt())?;
            }
        }
        Ok(())
    }
}

pub(crate) fn bounds(axes: &[Vec<f64>; 3], w: Window) -> Rect {
    [axes[0][w[0]], axes[0][w[1]], axes[1][w[2]], axes[1][w[3]]]
}

pub(crate) fn subtract(r: Rect, cut: Rect) -> Vec<Rect> {
    let x0 = r[0].max(cut[0]);
    let x1 = r[1].min(cut[1]);
    let y0 = r[2].max(cut[2]);
    let y1 = r[3].min(cut[3]);
    if x0 >= x1 || y0 >= y1 {
        return vec![r];
    }
    [
        [r[0], x0, r[2], r[3]],
        [x1, r[1], r[2], r[3]],
        [x0, x1, r[2], y0],
        [x0, x1, y1, r[3]],
    ]
    .into_iter()
    .filter(|p| p[0] < p[1] && p[2] < p[3])
    .collect()
}

pub(crate) fn fragments(r: Rect, cuts: &[Rect]) -> Vec<Rect> {
    cuts.iter().fold(vec![r], |pieces, &cut| {
        pieces.into_iter().flat_map(|p| subtract(p, cut)).collect()
    })
}

/// Equal-area cumulative rounding on a square lattice, mirrored around x=0.
pub(crate) fn staircase(center: [f64; 2], radius: f64, pitch: f64) -> Vec<Rect> {
    let r = radius / pitch;
    let area = |x: f64| {
        let x = x.min(r);
        (x * (r * r - x * x).max(0.).sqrt() + r * r * (x / r).asin()) / 2.
    };
    let mut result = Vec::new();
    for i in 0..r.ceil() as usize {
        let x = i as f64;
        let h = (area(x + 1.).round() - area(x).round()) * pitch;
        if h <= 0. {
            continue;
        }
        let lo = x * pitch;
        let hi = (x + 1.) * pitch;
        let [cx, cy] = center;
        result.extend([
            [cx + lo, cx + hi, cy - h, cy + h],
            [cx - hi, cx - lo, cy - h, cy + h],
        ]);
    }
    result
}

#[derive(Default)]
pub(crate) struct Entries {
    pub electric: BTreeMap<Edge, Option<f64>>,
    pub magnetic: BTreeMap<Edge, f64>,
}

impl Entries {
    pub fn pec(&mut self, q: Edge) {
        self.electric.insert(q, None);
    }
    pub fn mass(&mut self, q: Edge, m: f64) -> Result<()> {
        if m == 1. {
            return Ok(());
        }
        match self.electric.entry(q) {
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(Some(m));
            }
            std::collections::btree_map::Entry::Occupied(e)
                if e.get().is_none() || *e.get() == Some(m) => {}
            _ => return Err("Overlapping vias require coupled metric calibration".into()),
        }
        Ok(())
    }
    pub fn face(&mut self, q: Edge, s: f64) -> Result<()> {
        if s != 1. && self.magnetic.insert(q, s).is_some() {
            return Err("Overlapping vias require coupled metric calibration".into());
        }
        Ok(())
    }
    pub fn json(&self) -> Result<Value> {
        if self.electric.len() + self.magnetic.len() > 4_194_304 {
            return Err("edge_overrides: more than 4194304 entries".into());
        }
        let pec: Vec<_> = self
            .electric
            .iter()
            .filter_map(|(q, m)| m.is_none().then_some(q))
            .collect();
        let (edges, scales): (Vec<Edge>, Vec<f64>) = self
            .electric
            .iter()
            .filter_map(|(&q, m)| m.map(|m| (q, m)))
            .unzip();
        let (faces, sh): (Vec<Edge>, Vec<f64>) =
            self.magnetic.iter().map(|(&q, &s)| (q, s)).unzip();
        Ok(
            json!({"schema":"metaclaw.edge-overrides/1","pec_edges":pec,"mass_scale_edges":edges,
            "mass_scales":scales,"sh_scale_faces":faces,"sh_scales":sh}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_area_matches_disk_rectangle_analytic() {
        let disk = Circle { center: [0.13, -0.08], radius: 0.6 };
        let pad = LayerCuts { pads: vec![disk], ..Default::default() };
        let hole = LayerCuts { antipads: vec![disk], ..Default::default() };
        let mut seed = 192_731_u64;
        let mut sample = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 11) as f64 / (1_u64 << 53) as f64
        };
        for _ in 0..200 {
            let x = 1.8 * sample() - 0.9;
            let y = 1.8 * sample() - 0.9;
            let r = [x, x + 0.03 + 0.55 * sample(), y, y + 0.03 + 0.55 * sample()];
            let area = (r[1] - r[0]) * (r[3] - r[2]);
            let exact = via::circle_cell_weights(disk.center, disk.radius, r).unwrap().area_mm2 / area;
            assert!((pad.free_area_fraction(&[], r) - (1. - exact)).abs() <= 1e-12, "{r:?}");
            assert!((hole.free_area_fraction(&[r], r) - exact).abs() <= 1e-12, "{r:?}");
        }
    }
    #[test]
    fn staircase_sixteen_cells_has_equal_area_column_roster() {
        let columns = staircase([0.; 2], 8., 1.);
        let heights: Vec<_> = columns.iter().step_by(2).map(|r| r[3] as usize).collect();
        assert_eq!(heights, [8, 8, 7, 8, 6, 6, 5, 2]);
        assert_eq!(heights.iter().sum::<usize>() * 4, 200);
    }
    #[test]
    fn chords_and_area_quadrature() {
        let disk = Circle {
            center: [0.013, -0.021],
            radius: 0.35,
        };
        let cuts = LayerCuts {
            pads: vec![disk],
            ..Default::default()
        };
        let mut area = 0.;
        for j in -20..=20 {
            let y = j as f64 * 0.05;
            let length: f64 = (-20..20)
                .map(|i| cuts.covered(&[], 0, y, [i as f64 * 0.05, (i + 1) as f64 * 0.05]))
                .sum();
            let offset = y - disk.center[1];
            let wanted = 2. * (disk.radius.powi(2) - offset.powi(2)).max(0.).sqrt();
            assert!((length - wanted).abs() < 1e-12);
            area += length * 0.05;
        }
        let relative = area / (std::f64::consts::PI * disk.radius.powi(2)) - 1.;
        assert!(
            (relative - 0.005494743150184389).abs() < 1e-12,
            "{relative}"
        );
        assert_eq!(
            cuts.covered(&[], 0, disk.center[1] + disk.radius, [-1., 1.]),
            0.
        );
    }

    #[test]
    fn window_boundary_preserves_original_pec() {
        let axes = std::array::from_fn(|_| (0..=8).map(|i| i as f64).collect());
        let rect = [1., 7., 1., 7.];
        let mut cuts = LayerCuts {
            antipads: vec![Circle {
                center: [4., 4.],
                radius: 1.25,
            }],
            ..Default::default()
        };
        cuts.add_windows(&axes).unwrap();
        let w = bounds(&axes, cuts.windows[0]);
        let split = subtract(rect, w);
        assert_eq!(split.len(), 4);
        let mut entries = Entries::default();
        cuts.emit(&axes, 4, &[rect], &mut entries).unwrap();
        for (q, m) in entries.electric {
            let [c, i, j, _] = q;
            let p = [i, j];
            let d = 1 - c;
            if p[d] as f64 == w[2 * d] || p[d] as f64 == w[2 * d + 1] {
                assert!(m.is_none());
            }
        }
        assert_eq!(cuts.covered(&[rect], 0, 4., [3., 4.]), 0.);
    }
}
