"""Explicit, source-bound import interpretations; no native launch or setters."""
from itertools import product
import math
import os
from pathlib import Path

SCHEMA = "metaclaw.hfss_original_stl_extent100_qualification/1"
PHASES = ("source-import", "before-save", "after-reopen", "retained-reopen")


def _require(condition, message):
    if not condition:
        raise ValueError("HFSS extent100 import profile: " + message)


def _path(value):
    return os.path.normcase(str(Path(value).resolve()))


def validate_extent100_qualification(value, source_snapshot):
    """Validate closed source-identity proof without upgrading whole-case readiness."""
    _require(isinstance(value, dict) and value.get("schema") == SCHEMA and value.get("accepted") is True,
             "accepted versioned qualification required")
    _require(type(value.get("native_model_extent")) is int and value["native_model_extent"] == 100
             and value.get("length_unit") == "mm" and value.get("raw_stl_only") is True
             and value.get("source_coordinate_frame") == "original_source_identity"
             and value.get("complete_native_api_facet_correspondence_verified") is True,
             "explicit original-STL extent100 complete geometry proof required")
    _require(all(value.get(key) is False for key in ("derivative_used", "native_scale_applied",
             "raw_point_tolerance_override", "parent_assembly_transform_qualified_here", "physical_condition_prepared",
             "ordinary_default_changed", "solve_authorized", "rf_qualified", "electrical_contacts_resolved"))
             and type(value.get("analyze_calls")) is int and value["analyze_calls"] == 0,
             "source qualification cannot change geometry/defaults or claim whole-case/RF readiness")
    _require(value.get("allowed_explicit_case_ids") == ["FINITE_SHAPE_SQUARE"]
             and value.get("source_case_id") == "FINITE_SHAPE_SQUARE" and value.get("source_asset_id") == "NW_LOWER"
             and value.get("ordinary_target_once_placement_and_full_readback_required") is True,
             "qualification scope differs from the explicit Square retry")
    receipt = value["native_case_receipt"]
    _require(receipt.get("schema") == "metaclaw.hfss.native-source-cache-diagnostic/1"
             and all(receipt.get(key) is True for key in ("accepted", "native_created", "native_saved", "native_reopened",
                 "retained_native_saved", "retained_native_reopen_verified"))
             and receipt.get("diagnostic_coordinate_frame") == "original_source_identity"
             and receipt.get("material_role") == "conductive_pla" and receipt.get("canonical_model_flag") is True
             and receipt.get("canonical_solve_inside") is True and receipt.get("derivative_used") is False
             and receipt.get("raw_point_tolerance_override") is False and receipt.get("construction_scale_power") == 0,
             "closed original-source native creation/readbacks/role proof missing")
    _require(_path(receipt["source_authority_path"]) == _path(value["source_authority_path"]), "source authority differs")
    for key in ("reopened_geometry", "retained_geometry"):
        geometry = receipt[key]
        _require(geometry.get("accepted") is True and geometry.get("full_geometry_verified") is True
                 and geometry.get("connected_components_verified") is True and not geometry.get("unmapped_native_objects"),
                 "complete fresh native geometry readback missing")
        objects = [obj for asset in geometry["assets"] for obj in asset["objects"]]
        _require(objects and all(obj.get("object_type") == "solid" and obj.get("material") == "mh81_conductive_pla"
                 and obj.get("model") is True and obj.get("solve_inside") is True for obj in objects),
                 "fresh native material/Model/SolveInside proof differs")
    extents = list(receipt["native_extent_readbacks"].values())
    _require(len(extents) >= 3 and all(row.get("model_extent") == 100 and type(row.get("model_extent")) is int
             and row.get("units") == "mm" and row.get("native_setter_used_for_observation") is False for row in extents),
             "independent constructed/C/J extent100 observations missing")
    for trace in (receipt["native_call_trace"], value["native_terminal_trace"]):
        _require(type(trace.get("analyze_calls")) is int and trace["analyze_calls"] == 0
                 and trace.get("blocked_analysis_attempts") == [], "terminal zero-Analyze trace missing")
    cleanup, dispatch, closure = value["native_cleanup"], value["outer_dispatch"], value["native_closure"]
    _require(all(cleanup.get(key) is True for key in ("accepted", "api_returned_true", "owned_process_exited", "baseline_untouched"))
             and cleanup.get("forced_termination") is False and dispatch.get("accepted") is True
             and type(dispatch.get("returncode")) is int and dispatch["returncode"] == 0
             and type(dispatch["tree_before_close"].get("active_processes")) is int
             and dispatch["tree_before_close"]["active_processes"] == 0
             and all(closure.get(key) is True for key in ("all_original_actor_identities_absent",
                 "normal_native_api_release_verified", "owned_job_empty_before_close_verified")),
             "normal native/owned-process closure proof missing")
    actor = closure["actor_identities"]["native"]
    comparisons = value["api_phase_comparisons"]
    _require(set(comparisons) == set(PHASES), "complete four-phase Native API proof required")
    counts = receipt["source_geometry"]
    for phase, proof in comparisons.items():
        binding, observed = proof["binding"], proof["comparison"]
        _require(proof.get("schema") == "metaclaw.hfss_native_api_full_facet_comparison/1"
                 and proof.get("accepted") is True and proof.get("full_native_api_facet_correspondence_verified") is True
                 and proof.get("native_hfss_called") is False and proof.get("source_unchanged") is True
                 and proof.get("capture_unchanged") is True and binding.get("native_pid") == actor["pid"]
                 and binding.get("native_port") == actor["port"] and binding.get("phase") == phase
                 and binding.get("frame") == "original_source_identity"
                 and binding.get("design_name") == ("SourceGeometry" if phase == "source-import" else "Model")
                 and observed.get("complete_triangle_count") == counts["triangle_count"]
                 and observed.get("complete_edge_count") == counts["source_edge_count"]
                 and all(observed.get(key) is True for key in ("vertex_bijection_verified",
                     "edge_and_face_incidence_bijection_verified", "all_original_triangles_verified",
                     "source_compatible_closed_orientation_derived", "finite_edge_samples_verified"))
                 and proof.get("thresholds_frozen_before_read") == {"coordinate_euclidean_distance_mm":1e-6,
                    "normal_one_minus_dot":1e-9,"volume_relative":1e-4,"volume_absolute_mm3":1e-6},
                 "source-bound complete Native API phase differs")
    snapshot = Path(source_snapshot)
    _require(snapshot.is_absolute() and snapshot.is_file() and not snapshot.is_symlink()
             and type(value.get("source_bytes")) is int and snapshot.stat().st_size == value["source_bytes"]
             and value.get("source_unchanged_direct_bytes_verified") is True, "qualified original source snapshot missing")
    return {"native_model_extent":100,"length_unit":"mm","qualified_source_authority":value["source_authority_path"],
            "qualified_source_bytes":value["source_bytes"],"complete_native_api_facet_correspondence_verified":True,
            "whole_physical_condition_qualified":False,"analyze_calls":0}


def validate_extent100_case(canonical, qualification, source_snapshot, *, asset_paths=None):
    """Check all import, installed, air and sampling coordinates before Desktop."""
    result = validate_extent100_qualification(qualification, source_snapshot)
    _require(canonical.get("model_id") == "FINITE_SHAPE_SQUARE" and canonical.get("geometry_assets"),
             "extent100 is opt-in for the one qualified physical Square condition")
    from .model_preparation_geometry import source_stl_summary
    placed = []
    qualified = []
    for asset in canonical["geometry_assets"]:
        _require(asset.get("format") == "stl" and asset.get("length_unit") == "mm"
                 and asset.get("material_role") == "conductive_pla" and asset.get("model") is True
                 and asset.get("solve_inside") is True and asset.get("repair_merge_decimate_seal_allowed") is False,
                 "explicit Square profile preserves every original modeled conductive-PLA STL")
        path = Path((asset_paths or {}).get(asset["path"], asset["path"]))
        if _path(asset["path"]) == _path(qualification["source_authority_path"]):
            _require(path.read_bytes() == Path(source_snapshot).read_bytes(), "qualified original STL bytes changed")
            qualified.append(asset["asset_id"])
        summary = source_stl_summary(path)
        matrix = asset["transform_matrix4x4"]
        for component in summary["components"]:
            for corner in product(*zip(*component["bounds_mm"])):
                _require(all(math.isfinite(x) and abs(x) < 500 for x in corner), "source geometry exceeds strict ±500mm range")
                point = [sum(matrix[i][j]*corner[j] for j in range(3))+matrix[i][3] for i in range(3)]
                _require(all(math.isfinite(x) and abs(x) < 500 for x in point), "placed geometry exceeds strict ±500mm range")
                placed.append(point)
    _require(qualified, "qualified original authority is absent from this case")
    bounds = [min(p[i] for p in placed) for i in range(3)]+[max(p[i] for p in placed) for i in range(3)]
    from .model_preparation_em import expected_region_bounds
    region = expected_region_bounds(canonical, bounds)
    sampling = canonical["original_spec"]["interior_field_sampling"]
    extra = [v for row in sampling["regions"] for corner in row["cartesian_bounds_mm"] for v in corner]
    extra += sampling["diagnostic_z_planes_mm"]
    _require(all(type(x) in (int,float) and math.isfinite(x) and abs(x)<500 for x in region+extra),
             "air or sampling geometry exceeds strict ±500mm range")
    return {**result,"qualified_asset_ids":qualified,"physical_expected_bounds_mm":bounds,
            "air_expected_bounds_mm":region,"all_native_coordinates_strictly_within_500_mm":True}
