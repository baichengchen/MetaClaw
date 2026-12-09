//! Image-completed radiated power for one declared exterior symmetry plane.
//!
//! This is a surface-flux measurement, not a directional far-field transform.
//! The wall face has zero flux. Each of the other five faces has a reflected
//! partner: both its outward normal and Poynting vector transform by R, so
//! their dot product is unchanged. The full closed-surface flux is therefore
//! twice the measured open half-surface flux. Reflection phases must still be
//! included explicitly by any future directional Huygens transform.

use super::symmetry::{FACES, Symmetry};
use crate::near_to_far::{
    MonitorTail, RadiationMonitors, SceneBounds, Selection, SelectionKind, SurfaceError, flux,
};
use crate::physical::MetricSampler;
use serde_json::{Value, json};

type Result<T> = crate::near_to_far::Result<T>;

fn invalid(message: &str) -> SurfaceError {
    SurfaceError::Invalid(message.into())
}

/// Reuse the native surface DFT gather, with only the physical half-surface
/// registered. There is no field-volume download or new stepping operation.
pub(crate) fn prepare(
    mesh: &MetricSampler<'_>,
    case: &Value,
    symmetry: &Symmetry,
    layers: [[usize; 2]; 3],
    tail: MonitorTail<'_>,
    frequencies: usize,
) -> Result<RadiationMonitors> {
    let face = FACES
        .iter()
        .position(|s| *s == symmetry.plane)
        .ok_or_else(|| invalid("Power symmetry requires one exterior plane."))?;
    let request = flux::declared(case)?;
    let scene = SceneBounds::from_scene(&case["scene"])?;
    let inputs: Vec<Option<&[f64; 6]>> = match &request.boxes {
        Some(boxes) => boxes.iter().map(Some).collect(),
        None => vec![request.single.as_ref()],
    };
    let selections = inputs
        .into_iter()
        .map(|bounds| select(mesh.axes(), &scene, symmetry, face, layers, bounds))
        .collect::<Result<Vec<_>>>()?;
    let plan = RadiationMonitors::prepare_reflected_sampled(
        mesh,
        &selections,
        request.collection_declared(),
        tail,
        face,
        symmetry.kind == "magnetic",
    )?;
    plan.check_accumulator_budget(frequencies, flux::accumulator_limit(case)?)?;
    Ok(plan)
}

fn select(
    axes: &[Vec<f64>; 3],
    scene: &SceneBounds,
    symmetry: &Symmetry,
    face: usize,
    layers: [[usize; 2]; 3],
    requested: Option<&[f64; 6]>,
) -> Result<Selection> {
    if scene.geometry.is_empty() {
        return Err(invalid(
            "Power symmetry requires explicit physical body bounds.",
        ));
    }
    let mut planes = [[0usize; 2]; 3];
    for a in 0..3 {
        for side in 0..2 {
            if 2 * a + side == face {
                if requested.is_some_and(|r| r[face] != symmetry.position_m) {
                    return Err(invalid(
                        "The open radiation surface must end on the declared symmetry plane.",
                    ));
                }
                planes[a][side] = if side == 0 { 0 } else { axes[a].len() - 1 };
                continue;
            }
            let index = if let Some(r) = requested {
                axes[a]
                    .iter()
                    .position(|v| *v == r[2 * a + side])
                    .ok_or_else(|| {
                        invalid("The radiation surface must use exact existing Yee planes.")
                    })?
            } else {
                let edge = scene.geometry.iter().map(|b| b[2 * a + side]).fold(
                    if side == 0 {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    },
                    |x, y| if side == 0 { x.min(y) } else { x.max(y) },
                );
                let insertion = axes[a].partition_point(|v| *v < edge);
                if side == 0 {
                    insertion.checked_sub(2)
                } else {
                    insertion.checked_add(2)
                }
                .ok_or_else(|| {
                    invalid("The radiation surface lacks a two-plane geometry collar.")
                })?
            };
            if index <= layers[a][0] || index + layers[a][1] + 1 >= axes[a].len() {
                return Err(invalid(
                    "The radiation surface lacks CPML clearance for its complete E/H stencil.",
                ));
            }
            planes[a][side] = index;
        }
        if planes[a][0] >= planes[a][1] {
            return Err(invalid(
                "The open radiation surface requires positive extents.",
            ));
        }
    }
    let mut bounds = core::array::from_fn(|a| planes[a].map(|i| axes[a][i]));
    bounds[face / 2][face % 2] = symmetry.position_m;
    if scene
        .geometry
        .iter()
        .chain(
            scene
                .sources
                .as_ref()
                .ok_or_else(|| invalid("Power symmetry requires explicit source bounds."))?,
        )
        .any(|b| {
            (0..3).any(|a| {
                (0..2).any(|side| {
                    if 2 * a + side == face {
                        if side == 0 {
                            b[2 * a] < bounds[a][0]
                        } else {
                            b[2 * a + 1] > bounds[a][1]
                        }
                    } else if side == 0 {
                        b[2 * a] <= bounds[a][0]
                    } else {
                        b[2 * a + 1] >= bounds[a][1]
                    }
                })
            })
        })
    {
        return Err(invalid(
            "The open radiation surface must strictly enclose all bodies and sources away from its symmetry plane.",
        ));
    }
    Ok(Selection {
        plane_indices: planes,
        bounds_m: bounds,
        requested_bounds_m: requested.copied(),
        selection: if requested.is_some() {
            SelectionKind::ExactExistingYeePlanes
        } else {
            SelectionKind::GeometryTwoPlaneOffset
        },
        quadrature_terms: 0,
    })
}

/// Full-object scalar surface power, with an explicit image-completion record.
pub fn record(symmetry: &Symmetry) -> Value {
    json!({
        "reference":"full_structure",
        "method":"reflected_open_surface_flux",
        "plane":symmetry.plane,
        "position_m":symmetry.position_m,
        "kind":symmetry.kind,
        "measured_faces":5,
        "wall_normal_flux":0,
        "image_count":2,
        "poynting_image":"R*S",
        "outward_normal_image":"R*n",
        "integral_rule":"sum the open surface and its reflected partner",
        "directional_far_field":false
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{observe::Complex64 as C, physical::PhysicalMesh};

    #[test]
    fn all_image_planes_integrate_the_reflected_open_surface() {
        for face in 0..6 {
            for magnetic in [false, true] {
                let axis = face / 2;
                let mut axes: [Vec<f64>; 3] =
                    core::array::from_fn(|_| (0..=12).map(f64::from).collect());
                if magnetic {
                    axes[axis].iter_mut().for_each(|x| *x -= 0.5);
                }
                let wall = if face % 2 == 0 {
                    0.
                } else if magnetic {
                    11.
                } else {
                    12.
                };
                let symmetry = Symmetry {
                    plane: FACES[face].into(),
                    kind: if magnetic { "magnetic" } else { "electric" }.into(),
                    position_m: wall,
                };
                let mut geometry = [4., 7., 4., 7., 4., 7.];
                geometry[face] = wall;
                let scene = SceneBounds {
                    geometry: vec![geometry],
                    sources: Some(vec![]),
                    pml_cells: 0,
                };
                let selection = select(&axes, &scene, &symmetry, face, [[0; 2]; 3], None).unwrap();
                let mesh = PhysicalMesh::compile(axes.clone(), &[], &[], &[]).unwrap();
                let plan = RadiationMonitors::prepare_reflected_sampled(
                    &MetricSampler::Full(&mesh),
                    std::slice::from_ref(&selection),
                    false,
                    MonitorTail::default(),
                    face,
                    magnetic,
                )
                .unwrap();
                let ec = (axis + 1) % 3;
                let hc = (axis + 2) % 3;
                let mut samples = Vec::new();
                for (&index, &is_magnetic) in plan.indices.iter().zip(&plan.magnetic) {
                    let (component, g) = mesh.layout.decode(index, !is_magnetic);
                    let value = if is_magnetic && component == hc {
                        if magnetic {
                            (axes[axis][g[axis]] + axes[axis][g[axis] + 1]) / 2. - wall
                        } else {
                            1.
                        }
                    } else if !is_magnetic && component == ec {
                        if magnetic {
                            1.
                        } else {
                            axes[axis][g[axis] + 1] - wall
                        }
                    } else {
                        0.
                    };
                    samples.push(C { re: value, im: 0. });
                }
                let half_flux =
                    crate::output::closed_flux(&samples, &plan.primary().terms).unwrap();
                let b = selection.bounds_m;
                let distance = (b[axis][1 - face % 2] - wall).abs();
                let area = (b[ec][1] - b[ec][0]) * (b[hc][1] - b[hc][0]);
                // Peak-phasor factor 1/2, followed by the two reflected halves.
                assert!(
                    (2. * half_flux - distance * area).abs() < 1e-11,
                    "{face} {magnetic}: {half_flux} versus {}",
                    distance * area / 2.
                );
            }
        }
    }

    #[test]
    fn transverse_flux_uses_the_physical_wall_clipped_area() {
        for face in 0..6 {
            for magnetic in [false, true] {
                let axis = face / 2;
                let t1 = (axis + 1) % 3;
                let t2 = (axis + 2) % 3;
                let mut axes: [Vec<f64>; 3] =
                    core::array::from_fn(|_| (0..=12).map(f64::from).collect());
                if magnetic {
                    axes[axis].iter_mut().for_each(|x| *x -= 0.5);
                }
                let wall = if face % 2 == 0 {
                    0.
                } else if magnetic {
                    11.
                } else {
                    12.
                };
                let symmetry = Symmetry {
                    plane: FACES[face].into(),
                    kind: if magnetic { "magnetic" } else { "electric" }.into(),
                    position_m: wall,
                };
                let mut geometry = [4., 7., 4., 7., 4., 7.];
                geometry[face] = wall;
                let scene = SceneBounds {
                    geometry: vec![geometry],
                    sources: Some(vec![]),
                    pml_cells: 0,
                };
                let selection = select(&axes, &scene, &symmetry, face, [[0; 2]; 3], None).unwrap();
                let mesh = PhysicalMesh::compile(axes.clone(), &[], &[], &[]).unwrap();
                let plan = RadiationMonitors::prepare_reflected_sampled(
                    &MetricSampler::Full(&mesh),
                    std::slice::from_ref(&selection),
                    false,
                    MonitorTail::default(),
                    face,
                    magnetic,
                )
                .unwrap();
                let samples: Vec<_> = plan
                    .indices
                    .iter()
                    .zip(&plan.magnetic)
                    .map(|(&index, &hm)| {
                        let (component, g) = mesh.layout.decode(index, !hm);
                        let value = if hm && component == if magnetic { axis } else { t1 } {
                            let coordinate = (axes[t2][g[t2]] + axes[t2][g[t2] + 1]) / 2.;
                            if magnetic { -coordinate } else { coordinate }
                        } else if !hm && component == if magnetic { t1 } else { axis } {
                            1.
                        } else {
                            0.
                        };
                        C { re: value, im: 0. }
                    })
                    .collect();
                // S_t2 = t2 in both cases. Its divergence is one, including
                // the first/last half-cell on the symmetry wall.
                let half_flux =
                    crate::output::closed_flux(&samples, &plan.primary().terms).unwrap();
                let volume: f64 = selection.bounds_m.iter().map(|b| b[1] - b[0]).product();
                assert!(
                    (2. * half_flux - volume).abs() < 1e-11,
                    "{face} {magnetic}: {half_flux} versus {}",
                    volume / 2.
                );
            }
        }
    }

    #[test]
    fn a_displaced_open_surface_or_missing_collar_is_rejected() {
        let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=12).map(f64::from).collect());
        let symmetry = Symmetry {
            plane: "x_low".into(),
            kind: "electric".into(),
            position_m: 0.,
        };
        let scene = SceneBounds {
            geometry: vec![[0., 4., 4., 7., 4., 7.]],
            sources: Some(vec![]),
            pml_cells: 0,
        };
        assert!(
            select(
                &axes,
                &scene,
                &symmetry,
                0,
                [[0; 2]; 3],
                Some(&[1., 9., 2., 9., 2., 9.])
            )
            .is_err()
        );
        assert!(select(&axes, &scene, &symmetry, 0, [[4; 2]; 3], None).is_err());
    }

    #[test]
    fn reflection_respects_the_explicit_accumulator_budget() {
        let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=12).map(f64::from).collect());
        let mesh = PhysicalMesh::compile(axes, &[], &[], &[]).unwrap();
        let symmetry = Symmetry {
            plane: "x_low".into(),
            kind: "electric".into(),
            position_m: 0.,
        };
        let case = json!({"scene": {
            "conductors":[{"bounds_m":[0.,4.,4.,7.,4.,7.]}],
            "dielectrics":[],"ports":[],"mesh":{"pml_cells":0}
        }, "settings":{}, "max_power_accumulator_bytes":0});
        let error = prepare(
            &MetricSampler::Full(&mesh),
            &case,
            &symmetry,
            [[0; 2]; 3],
            MonitorTail::default(),
            1,
        )
        .err()
        .unwrap();
        assert!(error.message().contains("accumulator memory budget"));
    }
}
