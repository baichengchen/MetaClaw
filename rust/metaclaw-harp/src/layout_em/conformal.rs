//! HARP-039 Work Package 1: pure cut-entity geometry for nonorthogonal
//! planar PEC copper (`metahz.layout-em-input/3` candidate).
//!
//! Implements the geometric part of the contract frozen in
//! `docs/harp/HARP039_CONFORMAL_BOARD_WP0_20261129.md` (frozen
//! 2026-11-30T05:09:54.280Z) and nothing else: in-plane edge and face
//! clipping against one layer's unioned PEC, the cut-topology refusals, the
//! `s = 0.7` face-area clamp and its budget (5 % since Owner Decision 112,
//! 2026-12-04; 1 % as frozen in WP0), the four-cells-across
//! admission and supporting-coordinate mesh seeding. No schema, scene, kernel
//! or solve path consumes it yet; `/1`, `/2` and `/4` are unchanged.
//!
//! Coordinates use one consistent length unit (the layout route uses mm).
//! The covered set is the *closed* copper region, so an edge lying on a
//! copper boundary is PEC, as in the existing whole-edge rasterization.
use std::collections::BTreeMap;

/// HARP-039 Work Package 2: opt-in lowering of these cut entities into the
/// CPU coefficient arrays and native edge overrides.
pub mod update;

pub const CONTRACT: &str = "metaclaw.harp-conformal-board-cuts/1";
/// Fractions within this of 0 or 1 are canonicalized after topology checks.
pub const FRACTION_SNAP: f64 = 1e-9;
/// Frozen clamp scale `s` and `dt3 = s * 0.8 * vacuum_CFL`.
pub const CLAMP_SCALE: f64 = 0.7;
/// Cap on `sum(area * (f_A_eff - f_A)) / sum(area * f_A)`.
///
/// Owner Decision 112 (2026-12-04) widened the WP0-frozen 1 % budget to 5 %:
/// generic rotated lattice directions (3,1), (3,2), (4,1) and (4,3) clamp
/// 1.77, 1.40, 2.94 and 1.15 % of their cut free area and were refused at
/// 1 %. The clamp scale `s`, the `dt3` clock and the `omega * dt < 1.9`
/// certificate are unchanged; every run still certifies its own clock.
pub const MAX_CLAMP_AREA_RATIO: f64 = 0.05;
/// Frozen minimum cells across every intended oblique trace neck.
pub const MIN_CELLS_ACROSS: f64 = 4.;
/// Upper bin edges of the clamp-inflation histogram (`f_A_eff / f_A`).
pub const CLAMP_HISTOGRAM_EDGES: [f64; 5] = [1.1, 1.5, 2., 5., f64::INFINITY];

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug)]
struct Segment {
    a: [f64; 2],
    b: [f64; 2],
    lo: [f64; 2],
    hi: [f64; 2],
}

impl Segment {
    fn new(a: [f64; 2], b: [f64; 2]) -> Self {
        Self {
            a,
            b,
            lo: [a[0].min(b[0]), a[1].min(b[1])],
            hi: [a[0].max(b[0]), a[1].max(b[1])],
        }
    }
    fn overlaps_x(&self, lo: f64, hi: f64, tol: f64) -> bool {
        self.lo[0] <= hi + tol && self.hi[0] >= lo - tol
    }
    fn vertical(&self, tol: f64) -> bool {
        self.hi[0] - self.lo[0] <= tol
    }
    /// Line value of the other coordinate at `along` on axis `axis`.
    fn at(&self, axis: usize, along: f64) -> f64 {
        let other = 1 - axis;
        let span = self.b[axis] - self.a[axis];
        let t = ((along - self.a[axis]) / span).clamp(0., 1.);
        self.a[other] + t * (self.b[other] - self.a[other])
    }
}

fn distance_to_segment(p: [f64; 2], s: &Segment) -> f64 {
    let d = [s.b[0] - s.a[0], s.b[1] - s.a[1]];
    let len2 = d[0] * d[0] + d[1] * d[1];
    let t = (((p[0] - s.a[0]) * d[0] + (p[1] - s.a[1]) * d[1]) / len2).clamp(0., 1.);
    let q = [s.a[0] + t * d[0], s.a[1] + t * d[1]];
    (p[0] - q[0]).hypot(p[1] - q[1])
}

fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn segments_distance(s: &Segment, t: &Segment) -> f64 {
    let (o1, o2) = (orient(s.a, s.b, t.a), orient(s.a, s.b, t.b));
    let (o3, o4) = (orient(t.a, t.b, s.a), orient(t.a, t.b, s.b));
    if o1 * o2 < 0. && o3 * o4 < 0. {
        return 0.;
    }
    distance_to_segment(s.a, t)
        .min(distance_to_segment(s.b, t))
        .min(distance_to_segment(t.a, s))
        .min(distance_to_segment(t.b, s))
}

/// Signed shoelace area of one ring (counter-clockwise positive).
pub fn ring_area(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            a[0] * b[1] - a[1] * b[0]
        })
        .sum::<f64>()
        / 2.
}

/// One planar copper layer after same-net union: simple, pairwise disjoint
/// rings filled by the even/odd rule (outer rings and their holes).
#[derive(Clone, Debug)]
pub struct Layer {
    segments: Vec<Segment>,
    tol: f64,
}

/// Axis of an in-plane edge: `X` edges run along x (Ex), `Y` along y (Ey).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeAxis {
    X,
    Y,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EdgeRefusal {
    /// More than one free interval on a single edge (the edge is crossed).
    MultipleFreeIntervals(usize),
    /// One free interval whose closure reaches neither original endpoint.
    IsolatedFreeInterval,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EdgeClass {
    /// Uncut edge, `f_l = 1`.
    Free,
    /// Fully covered edge: whole PEC edge.
    Pec,
    /// Admitted cut edge with free length fraction `f_l` in (0, 1).
    Partial { f_l: f64 },
    Refused(EdgeRefusal),
}

#[derive(Clone, Debug, PartialEq)]
pub struct EdgeCut {
    pub length: f64,
    pub free_length: f64,
    /// Maximal free intervals in running coordinate, ascending.
    pub free_intervals: Vec<[f64; 2]>,
    pub class: EdgeClass,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FaceRefusal {
    /// The free area splits into this many components (point joins split).
    DisconnectedFree(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FaceClass {
    /// Uncut face, `f_A = 1`.
    Free,
    /// Fully covered Hz face: zero active curl row.
    Covered,
    /// Admitted cut face with free area fraction `f_a` in (0, 1).
    Partial { f_a: f64 },
    Refused(FaceRefusal),
}

#[derive(Clone, Debug, PartialEq)]
pub struct FaceCut {
    pub area: f64,
    pub free_area: f64,
    pub covered_area: f64,
    /// Positive-area free components; parts joined only at a point count apart.
    pub free_components: usize,
    pub class: FaceClass,
}

fn canonical(fraction: f64) -> f64 {
    if fraction <= FRACTION_SNAP {
        0.
    } else if fraction >= 1. - FRACTION_SNAP {
        1.
    } else {
        fraction
    }
}

fn sorted_unique(mut values: Vec<f64>, lo: f64, hi: f64, tol: f64) -> Vec<f64> {
    values.retain(|v| *v > lo + tol && *v < hi - tol);
    values.sort_by(f64::total_cmp);
    let mut out = vec![lo];
    for v in values {
        if v - out[out.len() - 1] > tol {
            out.push(v);
        }
    }
    if hi - out[out.len() - 1] <= tol && out.len() > 1 {
        out.pop();
    }
    out.push(hi);
    out
}

impl Layer {
    /// Admit the unioned copper rings of one layer. Rings need at least
    /// three vertices (do not repeat the first), finite coordinates, edges
    /// longer than `tol` and nonzero area. Any two non-adjacent segments,
    /// in the same or different rings, must stay farther apart than `tol`;
    /// adjacent segments must not backtrack. Touching or crossing copper is
    /// refused: union same-net copper upstream.
    pub fn new(rings: &[Vec<[f64; 2]>], tol: f64) -> Result<Self> {
        if !(tol.is_finite() && tol > 0.) {
            return Err("Conformal coordinate tolerance must be finite and positive".into());
        }
        if rings.is_empty() {
            return Err("A conformal copper layer needs at least one ring".into());
        }
        let mut segments = Vec::new();
        let mut owner = Vec::new();
        for (r, ring) in rings.iter().enumerate() {
            if ring.len() < 3 {
                return Err(format!("Conformal ring {r} needs at least three vertices"));
            }
            if ring.iter().flatten().any(|v| !v.is_finite()) {
                return Err(format!("Conformal ring {r} has a nonfinite coordinate"));
            }
            if ring_area(ring).abs() <= tol * tol {
                return Err(format!("Zero-area conformal ring {r} refused"));
            }
            let n = ring.len();
            for i in 0..n {
                let s = Segment::new(ring[i], ring[(i + 1) % n]);
                if (s.b[0] - s.a[0]).hypot(s.b[1] - s.a[1]) <= tol {
                    return Err(format!("Conformal ring {r} has a zero-length edge at vertex {i}"));
                }
                let c = ring[(i + 2) % n];
                let (d1, d2) = ([s.b[0] - s.a[0], s.b[1] - s.a[1]], [c[0] - s.b[0], c[1] - s.b[1]]);
                let cross = d1[0] * d2[1] - d1[1] * d2[0];
                let dot = d1[0] * d2[0] + d1[1] * d2[1];
                if cross.abs() <= tol * d1[0].hypot(d1[1]).max(d2[0].hypot(d2[1])) && dot < 0. {
                    return Err(format!("Conformal ring {r} backtracks at vertex {}", (i + 1) % n));
                }
                segments.push(s);
                owner.push((r, i, n));
            }
        }
        let adjacent = |p: usize, q: usize| {
            let ((rp, ip, n), (rq, iq, _)) = (owner[p], owner[q]);
            rp == rq && ((ip + 1) % n == iq || (iq + 1) % n == ip)
        };
        let mut order: Vec<usize> = (0..segments.len()).collect();
        order.sort_by(|&p, &q| segments[p].lo[0].total_cmp(&segments[q].lo[0]));
        for (k, &p) in order.iter().enumerate() {
            for &q in &order[k + 1..] {
                if segments[q].lo[0] > segments[p].hi[0] + tol {
                    break;
                }
                if segments[q].lo[1] > segments[p].hi[1] + tol
                    || segments[p].lo[1] > segments[q].hi[1] + tol
                    || adjacent(p, q)
                {
                    continue;
                }
                if segments_distance(&segments[p], &segments[q]) <= tol {
                    let ((rp, ip, _), (rq, iq, _)) = (owner[p], owner[q]);
                    return Err(format!(
                        "Touching or crossing copper refused: ring {rp} edge {ip} and ring {rq} edge {iq}"
                    ));
                }
            }
        }
        Ok(Self { segments, tol })
    }

    pub fn tolerance(&self) -> f64 {
        self.tol
    }

    /// Closed-set membership: on a copper boundary (within `tol`) or inside.
    pub fn contains_closed(&self, p: [f64; 2]) -> bool {
        contains_closed(&self.segments, p, self.tol)
    }

    /// Clip one in-plane edge from `lo` to `hi` along `axis`, at `fixed` on
    /// the other axis.
    pub fn cut_edge(&self, axis: EdgeAxis, fixed: f64, lo: f64, hi: f64) -> Result<EdgeCut> {
        cut_edge(&self.segments, self.tol, axis, fixed, lo, hi)
    }

    /// Clip the in-plane Hz face `[x0, x1] x [y0, y1]`.
    pub fn cut_face(&self, x: [f64; 2], y: [f64; 2]) -> Result<FaceCut> {
        cut_face(&self.segments, self.tol, x, y)
    }
}

fn contains_closed(segments: &[Segment], p: [f64; 2], tol: f64) -> bool {
    let mut inside = false;
    for s in segments {
        if s.lo[0] > p[0] + tol || s.hi[0] < p[0] - tol {
            continue;
        }
        if s.lo[1] <= p[1] + tol && s.hi[1] >= p[1] - tol && distance_to_segment(p, s) <= tol {
            return true;
        }
        // Upward ray; half-open x-ranges count each shared vertex once.
        if (s.a[0] <= p[0]) != (s.b[0] <= p[0]) && s.at(0, p[0]) > p[1] {
            inside = !inside;
        }
    }
    inside
}

fn cut_edge(
    segments: &[Segment],
    tol: f64,
    axis: EdgeAxis,
    fixed: f64,
    lo: f64,
    hi: f64,
) -> Result<EdgeCut> {
    if !(lo.is_finite() && hi.is_finite() && fixed.is_finite() && hi - lo > tol) {
        return Err("A conformal edge needs finite ordered endpoints longer than the tolerance".into());
    }
    let (run, other) = match axis {
        EdgeAxis::X => (0, 1),
        EdgeAxis::Y => (1, 0),
    };
    let mut splits = Vec::new();
    for s in segments {
        if s.hi[run] < lo - tol || s.lo[run] > hi + tol {
            continue;
        }
        if s.hi[other] < fixed - tol || s.lo[other] > fixed + tol {
            continue;
        }
        let (fa, fb) = (s.a[other] - fixed, s.b[other] - fixed);
        if fa.abs() <= tol && fb.abs() <= tol {
            splits.extend([s.a[run], s.b[run]]);
        } else if fa.abs() <= tol {
            splits.push(s.a[run]);
        } else if fb.abs() <= tol {
            splits.push(s.b[run]);
        } else if fa * fb < 0. {
            splits.push(s.at(other, fixed));
        }
    }
    let points = sorted_unique(splits, lo, hi, tol);
    let point = |t: f64| match axis {
        EdgeAxis::X => [t, fixed],
        EdgeAxis::Y => [fixed, t],
    };
    let mut free_intervals: Vec<[f64; 2]> = Vec::new();
    let mut open = false;
    for w in points.windows(2) {
        let free = !contains_closed(segments, point(0.5 * (w[0] + w[1])), tol);
        if free && open {
            free_intervals.last_mut().expect("open interval")[1] = w[1];
        } else if free {
            free_intervals.push([w[0], w[1]]);
        }
        open = free;
    }
    let length = hi - lo;
    let free_length: f64 = free_intervals.iter().map(|i| i[1] - i[0]).sum();
    let class = match free_intervals.as_slice() {
        [] => EdgeClass::Pec,
        [only] if only[0] != lo && only[1] != hi => EdgeClass::Refused(EdgeRefusal::IsolatedFreeInterval),
        [_] => {
            let f_l = canonical(free_length / length);
            if f_l == 0. {
                EdgeClass::Pec
            } else if f_l == 1. {
                EdgeClass::Free
            } else {
                EdgeClass::Partial { f_l }
            }
        }
        many => EdgeClass::Refused(EdgeRefusal::MultipleFreeIntervals(many.len())),
    };
    Ok(EdgeCut { length, free_length, free_intervals, class })
}

struct Piece {
    slab: usize,
    left: [f64; 2],
    right: [f64; 2],
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Exact trapezoidal slab decomposition. Slab lines pass through every
/// vertex and every crossing of the copper boundary with `y0`/`y1`, so the
/// pieces between consecutive boundary segments are trapezoids, alternately
/// free and covered by the even/odd rule.
fn cut_face(segments: &[Segment], tol: f64, x: [f64; 2], y: [f64; 2]) -> Result<FaceCut> {
    if !(x.iter().chain(&y).all(|v| v.is_finite()) && x[1] - x[0] > tol && y[1] - y[0] > tol) {
        return Err("A conformal face needs finite ordered bounds larger than the tolerance".into());
    }
    let column: Vec<&Segment> = segments.iter().filter(|s| s.overlaps_x(x[0], x[1], tol)).collect();
    let mut breaks = Vec::new();
    for s in &column {
        breaks.extend([s.a[0], s.b[0]]);
        if !s.vertical(tol) {
            for level in y {
                if s.lo[1] < level && s.hi[1] > level {
                    breaks.push(s.at(1, level));
                }
            }
        }
    }
    let slabs = sorted_unique(breaks, x[0], x[1], tol);
    let area = (x[1] - x[0]) * (y[1] - y[0]);
    let piece_floor = tol * (x[1] - x[0]).max(y[1] - y[0]);
    let (mut free_area, mut covered_area) = (0., 0.);
    let mut pieces: Vec<Piece> = Vec::new();
    for (k, w) in slabs.windows(2).enumerate() {
        let (xa, xb) = (w[0], w[1]);
        let xm = 0.5 * (xa + xb);
        let mut spanning: Vec<&&Segment> = column
            .iter()
            .filter(|s| !s.vertical(tol) && s.lo[0] <= xa + tol && s.hi[0] >= xb - tol)
            .collect();
        spanning.sort_by(|p, q| p.at(0, xm).total_cmp(&q.at(0, xm)));
        for region in 0..=spanning.len() {
            let lower = region.checked_sub(1).map(|i| spanning[i]);
            let upper = spanning.get(region);
            let bottom = |at: f64| lower.map_or(y[0], |s| s.at(0, at).max(y[0]));
            let top = |at: f64| upper.map_or(y[1], |s| s.at(0, at).min(y[1]));
            let left = [bottom(xa), top(xa)];
            let right = [bottom(xb), top(xb)];
            let piece_area =
                0.5 * (xb - xa) * ((left[1] - left[0]).max(0.) + (right[1] - right[0]).max(0.));
            if region % 2 == 1 {
                covered_area += piece_area;
            } else {
                free_area += piece_area;
                if piece_area > piece_floor {
                    pieces.push(Piece { slab: k, left, right });
                }
            }
        }
    }
    let mut parent: Vec<usize> = (0..pieces.len()).collect();
    for p in 0..pieces.len() {
        for q in p + 1..pieces.len() {
            if pieces[q].slab != pieces[p].slab + 1 {
                continue;
            }
            let (r, l) = (pieces[p].right, pieces[q].left);
            if r[1].min(l[1]) - r[0].max(l[0]) > tol {
                let (a, b) = (find(&mut parent, p), find(&mut parent, q));
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    let free_components = (0..pieces.len()).filter(|&i| find(&mut parent, i) == i).count();
    let class = if free_components > 1 {
        FaceClass::Refused(FaceRefusal::DisconnectedFree(free_components))
    } else {
        let f_a = canonical(free_area / area);
        if f_a == 0. {
            FaceClass::Covered
        } else if f_a == 1. {
            FaceClass::Free
        } else {
            FaceClass::Partial { f_a }
        }
    };
    Ok(FaceCut { area, free_area, covered_area, free_components, class })
}

/// Bare absolute curl coefficient `B_fe` of one face edge and its `f_l`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeCoefficient {
    pub bare: f64,
    pub f_l: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceClamp {
    pub f_a: f64,
    pub floor: f64,
    pub f_a_eff: f64,
    pub clamped: bool,
}

/// `f_A_eff = max(f_A, s^2 * max_e sqrt(f_l) * sum_e(B sqrt(f_l)) / sum_e B)`.
/// Whole PEC edges enter with `f_l = 0`, uncut edges with `f_l = 1`.
pub fn clamp_face(f_a: f64, edges: &[EdgeCoefficient], s: f64) -> Result<FaceClamp> {
    if !(f_a.is_finite() && f_a > 0. && f_a <= 1.) {
        return Err("Clamped face fraction must lie in (0, 1]".into());
    }
    if !(s.is_finite() && s > 0. && s <= 1.) {
        return Err("Clamp scale s must lie in (0, 1]".into());
    }
    if edges.is_empty()
        || edges.iter().any(|e| {
            !(e.bare.is_finite() && e.bare >= 0. && e.f_l.is_finite() && (0. ..=1.).contains(&e.f_l))
        })
    {
        return Err("Face edge coefficients must be finite, nonnegative, with f_l in [0, 1]".into());
    }
    let total: f64 = edges.iter().map(|e| e.bare).sum();
    let floor = if total > 0. {
        let weighted: f64 = edges.iter().map(|e| e.bare * e.f_l.sqrt()).sum();
        let largest = edges.iter().map(|e| e.f_l.sqrt()).fold(0., f64::max);
        s * s * largest * weighted / total
    } else {
        0.
    };
    let clamped = floor > f_a;
    Ok(FaceClamp { f_a, floor, f_a_eff: if clamped { floor } else { f_a }, clamped })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClampBudget {
    pub cut_faces: usize,
    pub clamped_faces: usize,
    /// `sum(cell_area * f_A)` over geometrically cut faces.
    pub free_area: f64,
    /// `sum(cell_area * (f_A_eff - f_A))`: physical added area.
    pub added_area: f64,
    pub ratio: f64,
    pub max_inflation: f64,
    /// Clamped-face counts per `CLAMP_HISTOGRAM_EDGES` bin of `f_A_eff / f_A`.
    pub histogram: [usize; 5],
    pub admitted: bool,
}

/// Aggregate the clamp-area rule (`MAX_CLAMP_AREA_RATIO`, 5 % since Owner
/// Decision 112) over `(cell_area, clamp)`.
pub fn clamp_budget<'a>(faces: impl IntoIterator<Item = (f64, &'a FaceClamp)>) -> ClampBudget {
    let mut budget = ClampBudget {
        cut_faces: 0,
        clamped_faces: 0,
        free_area: 0.,
        added_area: 0.,
        ratio: 0.,
        max_inflation: 1.,
        histogram: [0; 5],
        admitted: true,
    };
    for (area, clamp) in faces {
        budget.cut_faces += 1;
        budget.free_area += area * clamp.f_a;
        if clamp.clamped {
            budget.clamped_faces += 1;
            budget.added_area += area * (clamp.f_a_eff - clamp.f_a);
            let inflation = clamp.f_a_eff / clamp.f_a;
            budget.max_inflation = budget.max_inflation.max(inflation);
            let bin = CLAMP_HISTOGRAM_EDGES.iter().position(|edge| inflation < *edge).unwrap_or(4);
            budget.histogram[bin] += 1;
        }
    }
    if budget.cut_faces > 0 {
        budget.ratio = budget.added_area / budget.free_area;
    }
    budget.admitted = budget.ratio <= MAX_CLAMP_AREA_RATIO;
    budget
}

/// Index of an in-plane edge on axes `xs`, `ys`: `X` runs from `(xs[i], ys[j])`
/// to `(xs[i + 1], ys[j])`, `Y` from `(xs[i], ys[j])` to `(xs[i], ys[j + 1])`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EdgeRef {
    pub axis: EdgeAxis,
    pub i: usize,
    pub j: usize,
}

/// Whole-layer cut survey on one prepared grid (no solve, no arrays).
#[derive(Clone, Debug, PartialEq)]
pub struct Survey {
    pub pec_edges: Vec<EdgeRef>,
    pub partial_edges: BTreeMap<EdgeRef, f64>,
    pub refused_edges: Vec<(EdgeRef, EdgeRefusal)>,
    pub covered_faces: Vec<[usize; 2]>,
    pub partial_faces: BTreeMap<[usize; 2], FaceClamp>,
    pub refused_faces: Vec<([usize; 2], FaceRefusal)>,
    /// Sum of covered area over every face of the grid.
    pub covered_area: f64,
    pub budget: ClampBudget,
}

impl Survey {
    /// Cut topology and the 5 % clamp budget (Owner Decision 112) both pass.
    pub fn admitted(&self) -> bool {
        self.refused_edges.is_empty() && self.refused_faces.is_empty() && self.budget.admitted
    }
}

fn check_axis(values: &[f64], tol: f64, name: &str) -> Result<()> {
    if values.len() < 2
        || values.iter().any(|v| !v.is_finite())
        || values.windows(2).any(|w| w[1] - w[0] <= tol)
    {
        return Err(format!("Conformal survey axis {name} needs increasing finite lines"));
    }
    Ok(())
}

/// Classify every in-plane edge and Hz face of `xs` x `ys` against `layer`
/// and apply the clamp with scale `s`. `bare(face, edge)` returns the bare
/// absolute curl coefficient `B_fe` of the prepared graded arrays.
pub fn survey(
    layer: &Layer,
    xs: &[f64],
    ys: &[f64],
    s: f64,
    bare: impl Fn([usize; 2], EdgeRef) -> f64,
) -> Result<Survey> {
    let tol = layer.tol;
    check_axis(xs, tol, "x")?;
    check_axis(ys, tol, "y")?;
    let (nx, ny) = (xs.len(), ys.len());
    let mut edge_class = BTreeMap::<EdgeRef, EdgeClass>::new();
    let mut out = Survey {
        pec_edges: Vec::new(),
        partial_edges: BTreeMap::new(),
        refused_edges: Vec::new(),
        covered_faces: Vec::new(),
        partial_faces: BTreeMap::new(),
        refused_faces: Vec::new(),
        covered_area: 0.,
        budget: clamp_budget(std::iter::empty()),
    };
    let columns: Vec<Vec<Segment>> = (0..nx - 1)
        .map(|i| {
            layer.segments.iter().filter(|s| s.overlaps_x(xs[i], xs[i + 1], tol)).copied().collect()
        })
        .collect();
    let mut record = |edge: EdgeRef, cut: EdgeCut, out: &mut Survey| {
        match cut.class {
            EdgeClass::Pec => out.pec_edges.push(edge),
            EdgeClass::Partial { f_l } => {
                out.partial_edges.insert(edge, f_l);
            }
            EdgeClass::Refused(reason) => out.refused_edges.push((edge, reason)),
            EdgeClass::Free => {}
        }
        edge_class.insert(edge, cut.class);
    };
    for j in 0..ny {
        for i in 0..nx {
            if i + 1 < nx {
                let cut = cut_edge(&columns[i], tol, EdgeAxis::X, ys[j], xs[i], xs[i + 1])?;
                record(EdgeRef { axis: EdgeAxis::X, i, j }, cut, &mut out);
            }
            if j + 1 < ny {
                let column = &columns[i.min(nx - 2)];
                let cut = cut_edge(column, tol, EdgeAxis::Y, xs[i], ys[j], ys[j + 1])?;
                record(EdgeRef { axis: EdgeAxis::Y, i, j }, cut, &mut out);
            }
        }
    }
    let f_l = |class: &EdgeClass| match class {
        EdgeClass::Free => Some(1.),
        EdgeClass::Pec => Some(0.),
        EdgeClass::Partial { f_l } => Some(*f_l),
        EdgeClass::Refused(_) => None,
    };
    let mut cut_areas = Vec::new();
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let face = [i, j];
            let cut = cut_face(&columns[i], tol, [xs[i], xs[i + 1]], [ys[j], ys[j + 1]])?;
            out.covered_area += cut.covered_area;
            match cut.class {
                FaceClass::Free => {}
                FaceClass::Covered => out.covered_faces.push(face),
                FaceClass::Refused(reason) => out.refused_faces.push((face, reason)),
                FaceClass::Partial { f_a } => {
                    let edges = [
                        EdgeRef { axis: EdgeAxis::X, i, j },
                        EdgeRef { axis: EdgeAxis::X, i, j: j + 1 },
                        EdgeRef { axis: EdgeAxis::Y, i, j },
                        EdgeRef { axis: EdgeAxis::Y, i: i + 1, j },
                    ];
                    let mut coefficients = Vec::with_capacity(4);
                    for edge in edges {
                        // A refused bounding edge already fails admission;
                        // treat it as uncut here only to keep the clamp defined.
                        let fl = f_l(&edge_class[&edge]).unwrap_or(1.);
                        coefficients.push(EdgeCoefficient { bare: bare(face, edge), f_l: fl });
                    }
                    let clamp = clamp_face(f_a, &coefficients, s)?;
                    cut_areas.push(cut.area);
                    out.partial_faces.insert(face, clamp);
                }
            }
        }
    }
    out.budget = clamp_budget(cut_areas.iter().copied().zip(out.partial_faces.values()));
    Ok(out)
}

/// Mesh seeds from copper: x lines from vertical edges and y lines from
/// horizontal edges, sorted and merged within `tol`.
#[derive(Clone, Debug, PartialEq)]
pub struct Seeds {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    /// Vertices whose incident edges are all oblique (they seed no line).
    pub oblique_only_vertices: usize,
}

fn merged(mut values: Vec<f64>, tol: f64) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    let mut out: Vec<f64> = Vec::with_capacity(values.len());
    for v in values {
        if out.last().is_none_or(|last| v - last > tol) {
            out.push(v);
        }
    }
    out
}

/// Supporting-coordinate seeding of the frozen /3 mesh rule.
pub fn support_coordinates(rings: &[Vec<[f64; 2]>], tol: f64) -> Seeds {
    let (mut xs, mut ys, mut oblique_only) = (Vec::new(), Vec::new(), 0);
    for ring in rings {
        let n = ring.len();
        for i in 0..n {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            if (a[0] - b[0]).abs() <= tol {
                xs.push(a[0]);
            }
            if (a[1] - b[1]).abs() <= tol {
                ys.push(a[1]);
            }
            let prev = ring[(i + n - 1) % n];
            let axis = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).abs() <= tol || (p[1] - q[1]).abs() <= tol;
            if !axis(prev, a) && !axis(a, b) {
                oblique_only += 1;
            }
        }
    }
    Seeds { xs: merged(xs, tol), ys: merged(ys, tol), oblique_only_vertices: oblique_only }
}

/// The all-vertex comparison rule (every ring vertex is a mesh line).
pub fn all_vertex_coordinates(rings: &[Vec<[f64; 2]>], tol: f64) -> Seeds {
    let points = rings.iter().flatten();
    Seeds {
        xs: merged(points.clone().map(|p| p[0]).collect(), tol),
        ys: merged(points.map(|p| p[1]).collect(), tol),
        oblique_only_vertices: 0,
    }
}

/// One authored trace section: centreline `p0 -> p1` and transverse width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub p0: [f64; 2],
    pub p1: [f64; 2],
    pub width: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellsAcross {
    pub cells_across: f64,
    pub max_projected_cell: f64,
    pub controlling_cell: [usize; 2],
    pub admitted: bool,
}

/// `width / max(|n_x| dx + |n_y| dy)` over every cell with positive-area
/// overlap of the run's rectangle; admitted at `MIN_CELLS_ACROSS` or more.
pub fn cells_across(xs: &[f64], ys: &[f64], run: &Run, tol: f64) -> Result<CellsAcross> {
    check_axis(xs, tol, "x")?;
    check_axis(ys, tol, "y")?;
    let d = [run.p1[0] - run.p0[0], run.p1[1] - run.p0[1]];
    let length = d[0].hypot(d[1]);
    if !(length.is_finite() && length > tol && run.width.is_finite() && run.width > tol) {
        return Err("Trace run needs a centreline and width longer than the tolerance".into());
    }
    let u = [d[0] / length, d[1] / length];
    let n = [-u[1], u[0]];
    let c = [0.5 * (run.p0[0] + run.p1[0]), 0.5 * (run.p0[1] + run.p1[1])];
    let (hu, hn) = (0.5 * length, 0.5 * run.width);
    let reach = [hu * u[0].abs() + hn * n[0].abs(), hu * u[1].abs() + hn * n[1].abs()];
    let range = |axis: &[f64], centre: f64, half: f64| {
        let lo = axis.partition_point(|v| *v <= centre - half).saturating_sub(1);
        let hi = axis.partition_point(|v| *v < centre + half).min(axis.len() - 1);
        lo..hi
    };
    let mut best: Option<(f64, [usize; 2])> = None;
    for i in range(xs, c[0], reach[0]) {
        for j in range(ys, c[1], reach[1]) {
            let (bx, by) = ([xs[i], xs[i + 1]], [ys[j], ys[j + 1]]);
            let (hx, hy) = (0.5 * (bx[1] - bx[0]), 0.5 * (by[1] - by[0]));
            let delta = [0.5 * (bx[0] + bx[1]) - c[0], 0.5 * (by[0] + by[1]) - c[1]];
            // Separating-axis test; touching is not a positive-area overlap.
            let separated = delta[0].abs() >= hx + reach[0] - tol
                || delta[1].abs() >= hy + reach[1] - tol
                || (delta[0] * u[0] + delta[1] * u[1]).abs() >= hu + hx * u[0].abs() + hy * u[1].abs() - tol
                || (delta[0] * n[0] + delta[1] * n[1]).abs() >= hn + hx * n[0].abs() + hy * n[1].abs() - tol;
            if separated {
                continue;
            }
            let projected = n[0].abs() * 2. * hx + n[1].abs() * 2. * hy;
            if best.is_none_or(|(value, _)| projected > value) {
                best = Some((projected, [i, j]));
            }
        }
    }
    let (max_projected_cell, controlling_cell) =
        best.ok_or("Trace run does not overlap the prepared grid")?;
    let cells_across = run.width / max_projected_cell;
    Ok(CellsAcross {
        cells_across,
        max_projected_cell,
        controlling_cell,
        admitted: cells_across >= MIN_CELLS_ACROSS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-9;

    fn layer(rings: &[Vec<[f64; 2]>]) -> Layer {
        Layer::new(rings, TOL).expect("admitted layer")
    }

    fn uniform(lo: f64, hi: f64, n: usize) -> Vec<f64> {
        (0..=n).map(|k| lo + (hi - lo) * k as f64 / n as f64).collect()
    }

    fn rotated_rectangle(c: [f64; 2], half: [f64; 2], angle: f64) -> Vec<[f64; 2]> {
        let (s, k) = angle.sin_cos();
        [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]
            .iter()
            .map(|p| {
                let (x, y) = (p[0] * half[0], p[1] * half[1]);
                [c[0] + k * x - s * y, c[1] + s * x + k * y]
            })
            .collect()
    }

    #[test]
    fn node_aligned_45_degree_half_cell_has_half_area_and_no_clamp() {
        let l = layer(&[vec![[0., 0.], [1., 0.], [1., 1.]]]);
        let face = l.cut_face([0., 1.], [0., 1.]).unwrap();
        assert_eq!(face.free_components, 1);
        assert!(matches!(face.class, FaceClass::Partial { f_a } if (f_a - 0.5).abs() < 1e-15));
        assert_eq!(l.cut_edge(EdgeAxis::X, 0., 0., 1.).unwrap().class, EdgeClass::Pec);
        assert_eq!(l.cut_edge(EdgeAxis::Y, 1., 0., 1.).unwrap().class, EdgeClass::Pec);
        assert_eq!(l.cut_edge(EdgeAxis::X, 1., 0., 1.).unwrap().class, EdgeClass::Free);
        assert_eq!(l.cut_edge(EdgeAxis::Y, 0., 0., 1.).unwrap().class, EdgeClass::Free);
        let edges = [0., 0., 1., 1.].map(|f_l| EdgeCoefficient { bare: 1., f_l });
        for s in [1., CLAMP_SCALE] {
            let clamp = clamp_face(0.5, &edges, s).unwrap();
            assert!(!clamp.clamped, "s = {s}");
            assert_eq!(clamp.f_a_eff, 0.5);
        }
        let s = survey(&l, &uniform(-1., 2., 3), &uniform(-1., 2., 3), CLAMP_SCALE, |_, _| 1.).unwrap();
        assert_eq!(s.partial_faces.len(), 1);
        assert_eq!(s.budget.clamped_faces, 0);
        assert_eq!(s.budget.ratio, 0.);
        assert!(s.admitted());
    }

    #[test]
    fn grid_aligned_rectangle_reduces_to_whole_edges() {
        let l = layer(&[vec![[1., 1.], [3., 1.], [3., 2.], [1., 2.]]]);
        let xs = uniform(0., 4., 4);
        let ys = uniform(0., 3., 3);
        let s = survey(&l, &xs, &ys, CLAMP_SCALE, |_, _| 1.).unwrap();
        assert!(s.partial_edges.is_empty() && s.partial_faces.is_empty());
        assert!(s.refused_edges.is_empty() && s.refused_faces.is_empty());
        assert_eq!(s.covered_faces, vec![[1, 1], [2, 1]]);
        // The closed rectangle: X edges i=1,2 at j=1,2; Y edges i=1,2,3 at j=1.
        let mut expected = Vec::new();
        for j in [1, 2] {
            for i in [1, 2] {
                expected.push(EdgeRef { axis: EdgeAxis::X, i, j });
            }
        }
        for i in [1, 2, 3] {
            expected.push(EdgeRef { axis: EdgeAxis::Y, i, j: 1 });
        }
        let mut pec = s.pec_edges.clone();
        pec.sort();
        expected.sort();
        assert_eq!(pec, expected);
        assert!((s.covered_area - 2.).abs() < 1e-15);
    }

    #[test]
    fn arbitrary_angle_conserves_covered_area_on_a_graded_grid() {
        let ring = rotated_rectangle([2.03, 1.47], [1.31, 0.37], 0.523_598_775_598_298_8);
        let expected = ring_area(&ring).abs();
        let l = layer(&[ring]);
        let xs: Vec<f64> = (0..=37).map(|k| 0.1 * f64::from(k) + 0.002 * f64::from(k * k) / 37.).collect();
        let ys: Vec<f64> = (0..=29).map(|k| 0.11 * f64::from(k) - 0.001 * f64::from(k)).collect();
        let s = survey(&l, &xs, &ys, CLAMP_SCALE, |_, _| 1.).unwrap();
        assert!((s.covered_area - expected).abs() <= 1e-12 * expected, "{} vs {expected}", s.covered_area);
        assert!(!s.partial_faces.is_empty());
        for clamp in s.partial_faces.values() {
            assert!(clamp.f_a > 0. && clamp.f_a < 1. && clamp.f_a_eff >= clamp.f_a);
        }
    }

    #[test]
    fn winding_and_mirror_do_not_change_fractions() {
        let ring = rotated_rectangle([0., 0.], [1.2, 0.45], 0.37);
        let reversed: Vec<_> = ring.iter().rev().copied().collect();
        let mirrored: Vec<_> = ring.iter().map(|p| [-p[0], p[1]]).collect();
        let xs = uniform(-2., 2., 16);
        let ys = uniform(-1.5, 1.5, 11);
        let base = survey(&layer(&[ring]), &xs, &ys, 1., |_, _| 1.).unwrap();
        let rev = survey(&layer(&[reversed]), &xs, &ys, 1., |_, _| 1.).unwrap();
        let mir = survey(&layer(&[mirrored]), &xs, &ys, 1., |_, _| 1.).unwrap();
        let n = xs.len() - 2;
        assert_eq!(base.partial_faces.keys().collect::<Vec<_>>(), rev.partial_faces.keys().collect::<Vec<_>>());
        for (face, clamp) in &base.partial_faces {
            assert!((rev.partial_faces[face].f_a - clamp.f_a).abs() < 1e-12);
            assert!((mir.partial_faces[&[n - face[0], face[1]]].f_a - clamp.f_a).abs() < 1e-12);
        }
        assert_eq!(base.partial_faces.len(), mir.partial_faces.len());
        assert_eq!(base.partial_edges.len(), mir.partial_edges.len());
    }

    #[test]
    fn hole_removes_copper() {
        let outer = vec![[0., 0.], [4., 0.], [4., 4.], [0., 4.]];
        let hole = vec![[1.5, 1.5], [2.5, 1.5], [2.5, 2.5], [1.5, 2.5]];
        let l = layer(&[outer, hole]);
        assert!(!l.contains_closed([2., 2.]));
        assert!(l.contains_closed([1.5, 2.]));
        assert!(l.contains_closed([0.5, 0.5]));
        let s = survey(&l, &uniform(0., 4., 8), &uniform(0., 4., 8), 1., |_, _| 1.).unwrap();
        assert!((s.covered_area - 15.).abs() < 1e-14);
        let free_cell = l.cut_face([1.5, 2.], [1.5, 2.]).unwrap();
        assert_eq!(free_cell.class, FaceClass::Free);
    }

    #[test]
    fn crossed_edge_is_refused_as_multiply_cut() {
        // A thin oblique strip crosses the long edge y = 0.5 mid-span.
        let strip = vec![[1.0, 0.], [1.2, 0.], [1.7, 1.], [1.5, 1.]];
        let l = layer(&[strip]);
        let cut = l.cut_edge(EdgeAxis::X, 0.5, 0., 3.).unwrap();
        assert_eq!(cut.free_intervals.len(), 2);
        assert_eq!(cut.class, EdgeClass::Refused(EdgeRefusal::MultipleFreeIntervals(2)));
        let face = l.cut_face([0., 3.], [0., 1.]).unwrap();
        assert_eq!(face.class, FaceClass::Refused(FaceRefusal::DisconnectedFree(2)));
    }

    #[test]
    fn isolated_free_interval_is_refused() {
        let outer = vec![[-1., 0.], [4., 0.], [4., 1.], [-1., 1.]];
        let hole = vec![[1.2, 0.3], [1.8, 0.5], [1.2, 0.7]];
        let l = layer(&[outer, hole]);
        let cut = l.cut_edge(EdgeAxis::X, 0.5, 0., 3.).unwrap();
        assert_eq!(cut.class, EdgeClass::Refused(EdgeRefusal::IsolatedFreeInterval));
        assert!((cut.free_length - 0.6).abs() < 1e-12);
    }

    #[test]
    fn edge_cut_from_one_end_is_partial() {
        let l = layer(&[vec![[0., 0.], [0.25, 0.], [0.75, 1.], [0., 1.]]]);
        let cut = l.cut_edge(EdgeAxis::X, 0.5, 0., 1.).unwrap();
        assert_eq!(cut.free_intervals, vec![[0.5, 1.]]);
        assert_eq!(cut.class, EdgeClass::Partial { f_l: 0.5 });
    }

    #[test]
    fn point_join_splits_free_area() {
        // Covered sliver tip lands exactly on the face's right wall.
        let tip = layer(&[vec![[-1., 0.4], [1., 0.5], [-1., 0.6]]]);
        let pinched = tip.cut_face([0., 1.], [0., 1.]).unwrap();
        assert_eq!(pinched.class, FaceClass::Refused(FaceRefusal::DisconnectedFree(2)));
        let short = layer(&[vec![[-1., 0.4], [0.8, 0.5], [-1., 0.6]]]);
        let open = short.cut_face([0., 1.], [0., 1.]).unwrap();
        assert_eq!(open.free_components, 1);
        assert!(matches!(open.class, FaceClass::Partial { .. }));
    }

    #[test]
    fn fractions_snap_after_topology() {
        // Covers only the triangle x, y >= 0, x + y <= 1e-6 of the face.
        let corner = layer(&[vec![[-1., -1.], [1. + 1e-6, -1.], [-1., 1. + 1e-6]]]);
        let face = corner.cut_face([0., 1.], [0., 1.]).unwrap();
        assert!(face.covered_area > 0.);
        assert_eq!(face.class, FaceClass::Free);
    }

    #[test]
    fn clamp_budget_admits_up_to_five_percent_per_decision_112() {
        assert_eq!(MAX_CLAMP_AREA_RATIO, 0.05);
        // One clamped face (area 1, f_A = 1/4) beside one uncovered-free face
        // (area 1, f_A = 1): free area 5/4, so added area 1/16 is exactly 5 %.
        let open = FaceClamp { f_a: 1., floor: 0., f_a_eff: 1., clamped: false };
        let at = |f_a_eff: f64| {
            let clamp = FaceClamp { f_a: 0.25, floor: f_a_eff, f_a_eff, clamped: true };
            clamp_budget([(1., &clamp), (1., &open)])
        };
        // 1.25 %: refused by the WP0 1 % budget, admitted since Decision 112.
        let old = at(0.265625);
        assert_eq!(old.ratio, 0.0125);
        assert!(old.ratio > 0.01 && old.admitted);
        let edge = at(0.3125);
        assert_eq!(edge.ratio, 0.05);
        assert!(edge.admitted);
        let over = at(0.3125 + 2f64.powi(-10));
        assert!(over.ratio > 0.05 && !over.admitted, "{}", over.ratio);
    }

    #[test]
    fn small_triangle_is_clamped_and_counted() {
        let edges = [1., 1., 1., 1.].map(|f_l| EdgeCoefficient { bare: 1., f_l });
        let clamp = clamp_face(0.1, &edges, CLAMP_SCALE).unwrap();
        assert!(clamp.clamped);
        assert!((clamp.f_a_eff - 0.49).abs() < 1e-15);
        let partial = [0.04, 1., 0.25, 1.].map(|f_l| EdgeCoefficient { bare: 2., f_l });
        // max sqrt = 1, weighted mean = (0.2 + 1 + 0.5 + 1) / 4 = 0.675.
        let c = clamp_face(0.2, &partial, 1.).unwrap();
        assert!((c.floor - 0.675).abs() < 1e-15 && c.clamped);
        let budget = clamp_budget([(1., &clamp), (2., &c)]);
        assert_eq!(budget.cut_faces, 2);
        assert_eq!(budget.clamped_faces, 2);
        assert!((budget.added_area - (0.39 + 2. * 0.475)).abs() < 1e-14);
        assert!((budget.ratio - budget.added_area / 0.5).abs() < 1e-15);
        assert!(!budget.admitted);
        assert_eq!(budget.histogram, [0, 0, 0, 2, 0]);
        let empty = clamp_budget(std::iter::empty());
        assert_eq!((empty.ratio, empty.admitted), (0., true));
        assert!(clamp_face(0., &edges, 1.).is_err());
        assert!(clamp_face(0.5, &edges, 1.1).is_err());
    }

    #[test]
    fn cells_across_uses_projected_cell_width() {
        let xs = uniform(0., 10., 100);
        let ys = uniform(0., 10., 100);
        let h = 0.1;
        let axis = cells_across(&xs, &ys, &Run { p0: [2., 5.], p1: [8., 5.], width: 0.45 }, TOL).unwrap();
        assert!((axis.max_projected_cell - h).abs() < 1e-12);
        assert!((axis.cells_across - 4.5).abs() < 1e-9 && axis.admitted);
        let diagonal = Run { p0: [2., 2.], p1: [7., 7.], width: 6. * h };
        let d = cells_across(&xs, &ys, &diagonal, TOL).unwrap();
        assert!((d.max_projected_cell - 2f64.sqrt() * h).abs() < 1e-12);
        assert!(d.admitted);
        let narrow = cells_across(&xs, &ys, &Run { width: 5. * h, ..diagonal }, TOL).unwrap();
        assert!(!narrow.admitted);
        let outside = Run { p0: [20., 20.], p1: [30., 20.], width: 1. };
        assert!(cells_across(&xs, &ys, &outside, TOL).is_err());
    }

    #[test]
    fn graded_cells_control_the_projection() {
        let mut xs = uniform(0., 5., 50);
        xs.extend(uniform(5., 10., 25).into_iter().skip(1));
        let ys = uniform(0., 10., 100);
        let run = Run { p0: [1., 1.], p1: [9., 9.], width: 1. };
        let r = cells_across(&xs, &ys, &run, TOL).unwrap();
        let expected = (0.2 + 0.1) / 2f64.sqrt();
        assert!((r.max_projected_cell - expected).abs() < 1e-12);
        assert!(r.controlling_cell[0] >= 50);
    }

    #[test]
    fn support_coordinates_skip_oblique_vertices() {
        // A mitred 45-degree trace: horizontal launch, diagonal, vertical exit.
        let w = 0.2;
        let k = w * (2f64.sqrt() - 1.);
        let ring = vec![
            [0., 0.], [1. + k, 0.], [2. + w, 1. + w - k], [2. + w, 2.],
            [2., 2.], [2., 1. + w], [1., w], [0., w],
        ];
        let seeds = support_coordinates(&[ring.clone()], TOL);
        assert_eq!(seeds.oblique_only_vertices, 0);
        assert_eq!(seeds.xs, vec![0., 2., 2. + w]);
        assert_eq!(seeds.ys, vec![0., w, 2.]);
        let all = all_vertex_coordinates(&[ring], TOL);
        assert!(all.xs.len() > seeds.xs.len() && all.ys.len() > seeds.ys.len());
        let oblique = vec![[0., 0.], [1., 0.5], [0.5, 1.5]];
        assert_eq!(support_coordinates(&[oblique], TOL).oblique_only_vertices, 3);
    }

    #[test]
    fn invalid_layers_are_refused() {
        let balanced = vec![[0., 0.], [1., 1.], [1., 0.], [0., 1.]];
        assert!(Layer::new(&[balanced], TOL).unwrap_err().contains("Zero-area"));
        let bowtie = vec![[0., 0.], [2., 2.], [2., 0.], [0., 1.]];
        assert!(Layer::new(&[bowtie], TOL).unwrap_err().contains("Touching or crossing"));
        let a = vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
        let b = vec![[1., 0.], [2., 0.], [2., 1.], [1., 1.]];
        assert!(Layer::new(&[a.clone(), b], TOL).is_err());
        let dup = vec![[0., 0.], [1., 0.], [1., 0.], [0., 1.]];
        assert!(Layer::new(&[dup], TOL).unwrap_err().contains("zero-length"));
        let back = vec![[0., 0.], [2., 0.], [1., 0.], [1., 1.]];
        assert!(Layer::new(&[back], TOL).is_err());
        assert!(Layer::new(&[a], 0.).is_err());
        assert!(Layer::new(&[], TOL).is_err());
    }
}
