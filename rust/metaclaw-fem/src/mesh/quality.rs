//! Element quality metrics and deterministic mesh reductions.

use super::{TET_EDGES, TetMesh, TriMesh2};
use crate::par::{self, DEFAULT_CHUNK};
use crate::{FemError, Point2, Point3, Result};
use std::collections::BTreeMap;

/// Tetrahedral quality extrema, volumes and dihedral distribution.
#[derive(Clone, Debug, PartialEq)]
pub struct TetQualityReport {
    /// Number of tetrahedra.
    pub tets: usize,
    /// Smallest interior dihedral angle in degrees.
    pub min_dihedral_deg: f64,
    /// Largest interior dihedral angle in degrees.
    pub max_dihedral_deg: f64,
    /// Largest ratio of circumradius to shortest edge.
    pub max_radius_edge: f64,
    /// Smallest tetrahedron volume in cubic metres.
    pub min_volume: f64,
    /// Largest tetrahedron volume in cubic metres.
    pub max_volume: f64,
    /// Total volume in cubic metres for each region index.
    pub region_volumes: Vec<f64>,
    /// Interior dihedrals in consecutive 10-degree bins, with 180 in the last bin.
    pub dihedral_histogram: [usize; 18],
}

impl TetQualityReport {
    fn empty() -> Self {
        Self {
            tets: 0,
            min_dihedral_deg: f64::INFINITY,
            max_dihedral_deg: 0.0,
            max_radius_edge: 0.0,
            min_volume: f64::INFINITY,
            max_volume: 0.0,
            region_volumes: Vec::new(),
            dihedral_histogram: [0; 18],
        }
    }
}

/// Triangular quality extrema and areas.
#[derive(Clone, Debug, PartialEq)]
pub struct TriQualityReport {
    /// Number of triangles.
    pub tris: usize,
    /// Smallest interior angle in degrees.
    pub min_angle_deg: f64,
    /// Largest interior angle in degrees.
    pub max_angle_deg: f64,
    /// Smallest triangle area in square metres.
    pub min_area: f64,
    /// Total area in square metres for each region index.
    pub region_areas: Vec<f64>,
}

impl TriQualityReport {
    fn empty() -> Self {
        Self {
            tris: 0,
            min_angle_deg: f64::INFINITY,
            max_angle_deg: 0.0,
            min_area: f64::INFINITY,
            region_areas: Vec::new(),
        }
    }
}

fn sub<const D: usize>(a: [f64; D], b: [f64; D]) -> [f64; D] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot<const D: usize>(a: [f64; D], b: [f64; D]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: Point3, b: Point3) -> Point3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn cross2(a: Point2, b: Point2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn norm(a: Point3) -> f64 {
    dot(a, a).sqrt()
}

// Translate to the first vertex and work at a scale independent of the mesh units.
fn scaled_offsets<const D: usize, const N: usize>(points: [[f64; D]; N]) -> ([[f64; D]; N], f64) {
    let offsets = points.map(|p| sub(p, points[0]));
    let scale = offsets
        .iter()
        .flatten()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    (offsets.map(|p| p.map(|x| x / scale)), scale)
}

fn dihedrals([a, b, c, d]: [Point3; 4]) -> [f64; 6] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ad = sub(d, a);
    let normals = [
        cross(sub(c, b), sub(d, b)),
        cross(ad, ac),
        cross(ab, ad),
        cross(ac, ab),
    ];
    // The faces meeting at an edge are opposite the two complementary vertices.
    std::array::from_fn(|k| {
        let [i, j] = TET_EDGES[5 - k];
        let [u, v] = [normals[i], normals[j]];
        if u == [0.0; 3] || v == [0.0; 3] {
            f64::NAN
        } else {
            norm(cross(u, v)).atan2(-dot(u, v))
        }
    })
}

fn radius_edge(points: [Point3; 4], determinant: f64) -> f64 {
    let [a, b, c, d] = points;
    let [u, v, w] = [sub(b, a), sub(c, a), sub(d, a)];
    let coefficients = [dot(u, u), dot(v, v), dot(w, w)];
    let [vw, wu, uv] = [cross(v, w), cross(w, u), cross(u, v)];
    let twice_det_center = std::array::from_fn(|i| {
        coefficients[0] * vw[i] + coefficients[1] * wu[i] + coefficients[2] * uv[i]
    });
    let shortest = TET_EDGES
        .iter()
        .map(|&[i, j]| {
            let edge = sub(points[i], points[j]);
            dot(edge, edge)
        })
        .fold(f64::INFINITY, f64::min)
        .sqrt();
    (norm(twice_det_center) / shortest) / (2.0 * determinant.abs())
}

/// Return each interior dihedral angle in radians in [TET_EDGES] order.
/// An angle with an undefined face normal is NaN.
pub fn dihedral_angles(p: [Point3; 4]) -> [f64; 6] {
    dihedrals(scaled_offsets(p).0)
}

/// Return the circumradius divided by the shortest edge.
/// Degenerate input can give a nonfinite ratio.
pub fn radius_edge_ratio(p: [Point3; 4]) -> f64 {
    let (p, _) = scaled_offsets(p);
    radius_edge(p, dot(p[1], cross(p[2], p[3])))
}

fn add_region_totals(
    totals: &mut [f64],
    partials: BTreeMap<usize, f64>,
    measure: &str,
) -> Result<()> {
    for (region, partial) in partials {
        totals[region] += partial;
        if !totals[region].is_finite() {
            return Err(FemError::Numerical(format!(
                "{measure} total for region {region} is nonfinite"
            )));
        }
    }
    Ok(())
}

/// Measure tetrahedron quality with a fixed reduction order.
/// An empty mesh has infinite minima, zero maxima and zero region volumes.
pub fn tet_quality(mesh: &TetMesh) -> Result<TetQualityReport> {
    mesh.validate_basic()?;
    let partials = par::map_chunks(mesh.tets.len(), DEFAULT_CHUNK, |range| {
        let mut report = TetQualityReport::empty();
        let mut volumes = BTreeMap::new();
        report.tets = range.len();
        for t in range {
            let (p, scale) = scaled_offsets(mesh.tets[t].map(|v| mesh.points[v as usize]));
            let det = dot(p[1], cross(p[2], p[3]));
            let volume = ((det.abs() / 6.0) * scale) * scale * scale;
            let ratio = radius_edge(p, det);
            let angles = dihedrals(p);
            if !volume.is_finite()
                || volume == 0.0
                || !ratio.is_finite()
                || angles.iter().any(|angle| !angle.is_finite())
            {
                return Err(FemError::Numerical(format!(
                    "tet {t} has degenerate or unrepresentable quality"
                )));
            }
            report.min_volume = report.min_volume.min(volume);
            report.max_volume = report.max_volume.max(volume);
            report.max_radius_edge = report.max_radius_edge.max(ratio);
            *volumes.entry(mesh.tet_region[t] as usize).or_insert(0.0) += volume;
            for angle in angles.map(f64::to_degrees) {
                report.min_dihedral_deg = report.min_dihedral_deg.min(angle);
                report.max_dihedral_deg = report.max_dihedral_deg.max(angle);
                report.dihedral_histogram[((angle / 10.0) as usize).min(17)] += 1;
            }
        }
        Ok((report, volumes))
    });

    let mut report = TetQualityReport::empty();
    report.region_volumes = vec![0.0; mesh.region_names.len()];
    for partial in partials {
        let (part, volumes) = partial?;
        report.tets += part.tets;
        report.min_dihedral_deg = report.min_dihedral_deg.min(part.min_dihedral_deg);
        report.max_dihedral_deg = report.max_dihedral_deg.max(part.max_dihedral_deg);
        report.min_volume = report.min_volume.min(part.min_volume);
        report.max_volume = report.max_volume.max(part.max_volume);
        report.max_radius_edge = report.max_radius_edge.max(part.max_radius_edge);
        add_region_totals(&mut report.region_volumes, volumes, "volume")?;
        for (total, count) in report
            .dihedral_histogram
            .iter_mut()
            .zip(part.dihedral_histogram)
        {
            *total += count;
        }
    }
    Ok(report)
}

/// Measure triangle quality with a fixed reduction order.
/// An empty mesh has infinite minima, a zero maximum and zero region areas.
pub fn tri_quality(mesh: &TriMesh2) -> Result<TriQualityReport> {
    mesh.validate_basic()?;
    let partials = par::map_chunks(mesh.tris.len(), DEFAULT_CHUNK, |range| {
        let mut report = TriQualityReport::empty();
        let mut areas = BTreeMap::new();
        report.tris = range.len();
        for t in range {
            let ([a, b, c], scale) = scaled_offsets(mesh.tris[t].map(|v| mesh.points[v as usize]));
            let area_twice = cross2(sub(b, a), sub(c, a)).abs();
            let area = (area_twice * 0.5 * scale) * scale;
            if !area.is_finite() || area == 0.0 {
                return Err(FemError::Numerical(format!(
                    "triangle {t} has degenerate or unrepresentable area"
                )));
            }
            report.min_area = report.min_area.min(area);
            *areas.entry(mesh.tri_region[t] as usize).or_insert(0.0) += area;
            for (u, v) in [
                (sub(b, a), sub(c, a)),
                (sub(a, b), sub(c, b)),
                (sub(a, c), sub(b, c)),
            ] {
                let angle = area_twice.atan2(dot(u, v)).to_degrees();
                report.min_angle_deg = report.min_angle_deg.min(angle);
                report.max_angle_deg = report.max_angle_deg.max(angle);
            }
        }
        Ok((report, areas))
    });

    let mut report = TriQualityReport::empty();
    report.region_areas = vec![0.0; mesh.region_names.len()];
    for partial in partials {
        let (part, areas) = partial?;
        report.tris += part.tris;
        report.min_angle_deg = report.min_angle_deg.min(part.min_angle_deg);
        report.max_angle_deg = report.max_angle_deg.max(part.max_angle_deg);
        report.min_area = report.min_area.min(part.min_area);
        add_region_totals(&mut report.region_areas, areas, "area")?;
    }
    Ok(report)
}
