//! Decision 86 exterior padding for scenes requesting a far-field result.

use crate::{cpml_admission::BOUNDARY_FACES, near_to_far::SceneBounds};
use serde_json::{Value, json};

// The dipole sweep measured interface distance from the fixture origin.
// Apply its admitted distance as a clearance from the geometry in a scene.
const CLEARANCE_M: f64 = 0.042;

#[derive(Clone, Copy)]
struct Face {
    geometry_edge: f64,
    clearance: f64,
    cell_width: f64,
    added_cells: usize,
}

impl Face {
    fn new(interface: f64, inner: f64, geometry_edge: f64, sign: f64) -> Self {
        let clearance = sign * (interface - geometry_edge);
        let cell_width = sign * (interface - inner);
        // Allow for roundoff when a face is already at the threshold or the
        // missing distance is exactly a whole number of adjacent cells.
        let tolerance =
            8. * f64::EPSILON * interface.abs().max(geometry_edge.abs()).max(CLEARANCE_M);
        let deficit = CLEARANCE_M - clearance;
        let added_cells = ((deficit - tolerance) / cell_width).ceil() as usize;
        Self {
            geometry_edge,
            clearance,
            cell_width,
            added_cells,
        }
    }

    fn distance_added(self) -> f64 {
        self.added_cells as f64 * self.cell_width
    }
}

pub(super) fn pad(
    scene: &Value,
    settings: &Value,
    axes: &mut [Vec<f64>; 3],
    pml: usize,
    axis_nodes: usize,
    board_layout: bool,
) -> super::Result<Option<Value>> {
    if settings.get("radiation").is_none()
        || scene["boundary"]["type"] != "open"
        || scene.get("excitation").is_some()
        || scene.get("symmetry").is_some()
    {
        return Ok(None);
    }

    let bounds = SceneBounds::from_scene(scene).map_err(|err| err.to_string())?;
    let mut geometry = bounds.geometry;
    geometry.extend(bounds.sources.into_iter().flatten());
    if geometry.is_empty() {
        return Err("Radiation exterior padding needs declared geometry or source bounds".into());
    }

    let requested_counts = axes.each_ref().map(|axis| axis.len() - 1);
    let faces = std::array::from_fn::<_, 3, _>(|a| {
        let [low, high] = geometry
            .iter()
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], b| {
                [low.min(b[2 * a]), high.max(b[2 * a + 1])]
            });
        let axis = &axes[a];
        let upper = requested_counts[a] - pml;
        [
            Face::new(axis[pml], axis[pml + 1], low, -1.),
            Face::new(axis[upper], axis[upper - 1], high, 1.),
        ]
    });
    if faces.iter().flatten().all(|face| face.added_cells == 0) {
        return Ok(None);
    }

    let padded_counts = std::array::from_fn::<_, 3, _>(|a| {
        requested_counts[a]
            .saturating_add(faces[a][0].added_cells)
            .saturating_add(faces[a][1].added_cells)
    });
    let fits = padded_counts.iter().all(|&cells| cells < axis_nodes)
        && if board_layout {
            crate::Layout::new(padded_counts).is_ok()
        } else {
            padded_counts
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .is_some_and(|cells| cells <= 64_000_000)
        };
    if !fits {
        return Err(format!(
            "Radiation exterior padding refused: 42 mm clearance would grow the grid from {requested_counts:?} to {padded_counts:?} cells, exceeding the scene grid budget.",
        ));
    }

    let extent = |grid: &[Vec<f64>; 3]| grid.each_ref().map(|axis| [axis[0], axis[axis.len() - 1]]);
    let requested_extent = extent(axes);
    let mut records = Vec::with_capacity(6);
    for (a, axis) in axes.iter_mut().enumerate() {
        let [low, high] = faces[a];
        if low.added_cells > 0 || high.added_cells > 0 {
            let upper = requested_counts[a] - pml;
            // Translate each CPML as a block. Keep the original interior
            // coordinates, including both old interfaces, exactly as given.
            let padded: Vec<_> = axis[..pml]
                .iter()
                .map(|x| x - low.distance_added())
                .chain(
                    (1..=low.added_cells)
                        .rev()
                        .map(|j| axis[pml] - j as f64 * low.cell_width),
                )
                .chain(axis[pml..=upper].iter().copied())
                .chain((1..=high.added_cells).map(|j| axis[upper] + j as f64 * high.cell_width))
                .chain(axis[upper + 1..].iter().map(|x| x + high.distance_added()))
                .collect();
            if padded.iter().any(|x| x.abs() > 100.) || padded.windows(2).any(|w| w[0] >= w[1]) {
                return Err("Radiation exterior padding refused: padded axis exceeds admitted coordinate bounds or precision".into());
            }
            *axis = padded;
        }
        let clearances = [
            low.geometry_edge - axis[pml],
            axis[axis.len() - 1 - pml] - high.geometry_edge,
        ];
        for (side, (face, clearance)) in faces[a].into_iter().zip(clearances).enumerate() {
            records.push(json!({
                "face": BOUNDARY_FACES[2 * a + side],
                "requested_clearance_m": face.clearance,
                "padded_clearance_m": clearance,
                "added_cells": face.added_cells,
                "added_m": face.distance_added(),
            }));
        }
    }

    Ok(Some(json!({
        "policy": "metaclaw.harp-radiation-exterior-padding/1",
        "reason": "radiation_exterior_below_admitted_distance",
        "message": "Added exterior air to place the CPML interfaces at least 42 mm from the declared geometry and sources for the radiation result.",
        "rule_clearance_m": CLEARANCE_M,
        "requested_extent_m": requested_extent,
        "padded_extent_m": extent(axes),
        "requested_grid_cells_xyz": requested_counts,
        "padded_grid_cells_xyz": padded_counts,
        "faces": records,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ScenePlan;

    fn request() -> (Value, Value) {
        let scene = serde_json::from_str(include_str!(
            "../../tests/fixtures/scene_spectral/dipole.json"
        ))
        .unwrap();
        let settings = json!({"duration_ns": 0.02, "radiation": {
            "box_bounds_m": [-0.010, 0.011, -0.010, 0.011, -0.010, 0.010], "grid_step_deg": 5
        }});
        (scene, settings)
    }

    #[test]
    fn close_radiation_exterior_is_padded_and_reported() {
        let (scene, settings) = request();
        let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
        let note = &plan.resource()["exterior_padding"];
        assert_eq!(note, &plan.cpml_effective()["exterior_padding"]);
        assert_eq!(note["reason"], "radiation_exterior_below_admitted_distance");
        assert!(note["message"].as_str().unwrap().contains("42 mm"));
        assert_eq!(note["requested_grid_cells_xyz"], json!([60, 60, 60]));
        assert_eq!(note["padded_grid_cells_xyz"], json!([101, 111, 100]));
        assert_eq!(
            plan.resource()["grid_cells_xyz"],
            note["padded_grid_cells_xyz"]
        );

        let faces = note["faces"].as_array().unwrap();
        for (a, name) in ["x", "y", "z"].into_iter().enumerate() {
            let original = scene["mesh"]["axes_m"][name].as_array().unwrap();
            let padded = plan.scene["mesh"]["axes_m"][name].as_array().unwrap();
            let low_added = faces[2 * a]["added_cells"].as_u64().unwrap() as usize;
            assert_eq!(&original[8..53], &padded[8 + low_added..53 + low_added]);
        }
        for face in faces {
            assert!(face["requested_clearance_m"].as_f64().unwrap() < CLEARANCE_M);
            assert!(face["padded_clearance_m"].as_f64().unwrap() >= CLEARANCE_M - 1e-14);
        }
        let effective_faces = plan.cpml_effective()["exterior_admission"]["faces"]
            .as_array()
            .unwrap();
        for (effective, recorded) in effective_faces.iter().zip(faces) {
            assert_eq!(effective["face"], recorded["face"]);
            assert_eq!(effective["clearance_m"], recorded["padded_clearance_m"]);
            assert_eq!(effective["layers"], 8);
            assert!((effective["thickness_m"].as_f64().unwrap() - 0.008).abs() < 1e-14);
        }

        let replay = ScenePlan::from_request(&plan.scene, None, &settings).unwrap();
        assert_eq!(replay.scene, plan.scene);
        assert!(replay.resource().get("exterior_padding").is_none());
    }

    #[test]
    fn radiation_exterior_at_or_beyond_42_mm_is_unchanged() {
        let (mut scene, settings) = request();
        // The fixture geometry spans x [0, 1], y [-5, 6], z [0, 0] mm.
        for (name, low, high) in [("x", -50, 51), ("y", -55, 56), ("z", -51, 50)] {
            let axis: Vec<_> = (low..=high).map(|i| f64::from(i) * 1e-3).collect();
            scene["mesh"]["axes_m"][name] = json!(axis);
        }
        let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
        assert_eq!(plan.scene, scene);
        assert_eq!(plan.resource()["grid_cells_xyz"], json!([101, 111, 101]));
        assert!(plan.resource().get("exterior_padding").is_none());
        assert!(plan.cpml_effective().get("exterior_padding").is_none());
    }

    #[test]
    fn close_exterior_without_radiation_is_unchanged() {
        let (scene, mut settings) = request();
        settings.as_object_mut().unwrap().remove("radiation");
        let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
        assert_eq!(plan.scene, scene);
        assert_eq!(plan.resource()["grid_cells_xyz"], json!([60, 60, 60]));
        assert!(plan.resource().get("exterior_padding").is_none());
        assert!(plan.cpml_effective().get("exterior_padding").is_none());
    }

    #[test]
    fn radiation_exterior_rebuilds_incidence_when_padding_changes_the_grid() {
        let (scene, settings) = request();
        let plain = ScenePlan::from_request(&scene, None, &json!({"duration_ns": 0.02})).unwrap();
        let fresh = ScenePlan::from_request(&scene, None, &settings).unwrap();
        let reused =
            ScenePlan::from_request_reusing(&scene, None, &settings, Some(&plain)).unwrap();
        assert_ne!(fresh.geometry.source, plain.geometry.source);
        assert_eq!(reused.geometry.source, fresh.geometry.source);
        assert_eq!(
            reused.geometry.selected_edges,
            fresh.geometry.selected_edges
        );
    }

    #[test]
    fn padding_over_grid_budget_is_refused() {
        let (mut scene, mut settings) = request();
        let axis: Vec<_> = (-300..=300).map(|i| f64::from(i) * 5e-5).collect();
        scene["mesh"]["axes_m"]["x"] = json!(axis);
        let err = ScenePlan::from_request(&scene, None, &settings)
            .err()
            .unwrap();
        assert!(
            err.starts_with("Radiation exterior padding refused:"),
            "{err}"
        );
        settings.as_object_mut().unwrap().remove("radiation");
        let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
        assert_eq!(plan.resource()["grid_cells_xyz"], json!([600, 60, 60]));
    }
}
