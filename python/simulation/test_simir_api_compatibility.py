from __future__ import annotations

import copy
from metaclaw_core.yaml_io import read_yaml, dumps as dump_yaml
import json
from metaclaw_core import yaml_io
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def _yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from materials import MaterialLibraryStore, common_material_seed_payload  # noqa: E402
from simir.adapter_selection import (  # noqa: E402
    build_adapter_compatibility_report,
    geometry_ir_compatibility_payload,
    scene_ir_compatibility_payload,
)
from simir.material_repair import apply_material_frequency_repair  # noqa: E402
from simir.terminal_repair import apply_terminal_sheet_conductor_repair  # noqa: E402


GEOMETRY_BOX_OPS = [
    {"op": "domain", "physics": "rf"},
    {"op": "box", "name": "substrate", "center": [0, 0, 0.8], "size": [24, 24, 1.6], "material": "FR4", "eps_r": 4.4},
    {"op": "box", "name": "patch", "center": [0, 0, 1.62], "size": [10, 8, 0.035], "material": "copper", "sigma_S_m": 58000000},
    {"op": "ground_plane", "name": "backplane", "z": -0.0175, "size": [24, 24, 0.035], "material": "copper", "thickness": 0.035},
    {"op": "port", "type": "floquet", "location": "top"},
    {"op": "boundary", "xy": "periodic", "z_min": "pec", "z_top": "open"},
    {"op": "frequency", "center_ghz": 0.915},
    {"op": "output", "terms": ["S11"]},
]

GEOMETRY_OUT_OF_RANGE_FR4_OPS = [
    {**item, "center_ghz": 5.8} if item.get("op") == "frequency" else dict(item)
    for item in GEOMETRY_BOX_OPS
]

GEOMETRY_SPHERE_OPS = [
    {"op": "domain", "physics": "rf"},
    {"op": "sphere", "name": "fruit", "center": [0, 0, 10], "radius": 10, "material": "water", "eps_r": 70.0},
    {"op": "frequency", "center_ghz": 5.8},
    {"op": "output", "terms": ["S11"]},
]

SCENE_OPS = [
    {"op": "room", "width_m": 10, "length_m": 8, "height_m": 3, "wall_material": "drywall"},
    {"op": "tx", "pos": [5, 4, 2.8], "power_dbm": 20, "antenna_type": "omni"},
    {"op": "rx", "pos": [8, 6, 1.0], "antenna_type": "omni"},
    {"op": "frequency", "center_ghz": 60},
]


def common_seed_library() -> MaterialLibraryStore:
    """Return deterministic common-material grounding for API compatibility tests."""

    return MaterialLibraryStore(common_material_seed_payload())


def frequency_repair_library() -> MaterialLibraryStore:
    payload = {
        "schema_version": "metaclaw.material-library/0.1",
        "generated_at": "2026-06-23T00:00:00Z",
        "sources": [
            {
                "id": "source_frequency_repair_fixture",
                "kind": "measurement",
                "name": "Frequency repair fixture material data",
            }
        ],
        "materials": [
            {
                "id": "fr4_low_frequency_fixture",
                "name": "FR4 low-frequency fixture",
                "aliases": ["FR4", "FR-4"],
                "class": "composite",
                "composition": None,
                "em": {
                    "epsilon_r": {
                        "value": 4.4,
                        "unit": "1",
                        "basis": "constant",
                        "valid_ranges": [{"min": 0.001, "max": 1.0, "unit": "GHz"}],
                        "source_id": "source_frequency_repair_fixture",
                    },
                    "loss_tangent": {
                        "value": 0.02,
                        "unit": "1",
                        "basis": "constant",
                        "valid_ranges": [{"min": 0.001, "max": 1.0, "unit": "GHz"}],
                        "source_id": "source_frequency_repair_fixture",
                    },
                },
                "provenance": {"source_ids": ["source_frequency_repair_fixture"], "confidence": "measured"},
            },
            {
                "id": "fr4_mmwave_laminate_fixture",
                "name": "FR4-compatible high-frequency laminate fixture",
                "aliases": ["mmwave laminate fixture"],
                "class": "composite",
                "composition": None,
                "em": {
                    "epsilon_r": {
                        "value": 3.2,
                        "unit": "1",
                        "basis": "constant",
                        "valid_ranges": [{"min": 1.0, "max": 100.0, "unit": "GHz"}],
                        "source_id": "source_frequency_repair_fixture",
                    },
                    "loss_tangent": {
                        "value": 0.004,
                        "unit": "1",
                        "basis": "constant",
                        "valid_ranges": [{"min": 1.0, "max": 100.0, "unit": "GHz"}],
                        "source_id": "source_frequency_repair_fixture",
                    },
                },
                "provenance": {"source_ids": ["source_frequency_repair_fixture"], "confidence": "measured"},
            },
        ],
    }
    return MaterialLibraryStore(payload)


class SimIRApiCompatibilityTests(unittest.TestCase):
    def _load_simir_fixture(self, name: str) -> dict:
        path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / name
        return json.loads(path.read_text(encoding="utf-8"))

    def _terminal_lumped_port_simir(self) -> dict:
        simir = self._load_simir_fixture("object_patch.simir.json")
        simir["metadata"]["id"] = "fixture_terminal_lumped_port_repair_logs"
        simir["frames"].extend(
            [
                {
                    "id": "frame_ground",
                    "parent": "world",
                    "transform": {
                        "translation": [0.0, 0.0, -0.02],
                        "rotation": {"kind": "euler_xyz", "value": [0, 0, 0]},
                        "scale": [1, 1, 1],
                    },
                },
                {
                    "id": "frame_lumped_port",
                    "parent": "world",
                    "transform": {
                        "translation": [0.0, -4.0, 0.8],
                        "rotation": {"kind": "euler_xyz", "value": [0, 0, 0]},
                        "scale": [1, 1, 1],
                    },
                },
            ]
        )
        simir["nodes"].extend(
            [
                {
                    "id": "node_ground",
                    "kind": "fixture",
                    "label": "ground",
                    "semantic_tags": ["ground", "reference_conductor"],
                    "frame": "frame_ground",
                    "geometry": {"kind": "plane", "parameters": {"orientation": "XY", "size": [24.0, 24.0]}},
                    "material_slots": [{"slot": "surface", "material_id": "mat_copper"}],
                },
                {
                    "id": "node_lumped_port_sheet",
                    "kind": "fixture",
                    "label": "lumped port sheet",
                    "semantic_tags": ["feed", "port_sheet"],
                    "frame": "frame_lumped_port",
                    "geometry": {"kind": "plane", "parameters": {"orientation": "YZ", "size": [1.2, 1.64]}},
                    "material_slots": [],
                },
            ]
        )
        simir["excitations"] = [
            {
                "id": "excitation_lumped_feed",
                "kind": "lumped_port",
                "frame": "world",
                "target_node": "node_lumped_port_sheet",
                "frequency": {"value": 5.8, "unit": "GHz"},
                "waveform": {
                    "integration_line": {
                        "start": [0.0, -4.0, 1.62],
                        "end": [0.0, -4.0, -0.02],
                    },
                    "signal_node": "node_patch",
                    "reference_node": "node_ground",
                    "impedance": {"value": 50.0, "unit": "ohm"},
                    "renormalize": True,
                    "deembed": False,
                },
            }
        ]
        simir["studies"][0]["solver_hints"] = {
            **simir["studies"][0].get("solver_hints", {}),
            "hfss_solution_type": "terminal",
        }
        return simir

    def _make_frequency_repair(self) -> tuple[dict, dict]:
        store = frequency_repair_library()
        payload = geometry_ir_compatibility_payload(GEOMETRY_OUT_OF_RANGE_FR4_OPS, material_store=store)
        diagnostic = next(
            item
            for item in payload["simir_compatibility"]["schema_diagnostics"]
            if item.get("code") == "material_frequency_range"
        )
        repair = apply_material_frequency_repair(
            payload["simir"],
            node_id=diagnostic["node_id"],
            slot_index=diagnostic["slot_index"],
            expected_material_id=diagnostic["material_id"],
            selected_material_id="fr4_mmwave_laminate_fixture",
            property_name=diagnostic["property_name"],
            requested_start_hz=diagnostic["requested_start_hz"],
            requested_stop_hz=diagnostic["requested_stop_hz"],
            material_store=store,
        )
        self.assertTrue(repair["success"], repair)
        return repair, diagnostic

    def _make_scene_artifact(self, metaclaw_app) -> dict:
        payload = scene_ir_compatibility_payload(SCENE_OPS)
        self.assertIn("simir", payload)
        return metaclaw_app._persist_accepted_simir_repair_artifact(
            simir=payload["simir"],
            repair_audit={
                "material_slot_path": "scene[test].material_slots[0]",
                "selected_material": {"id": "scene_fixture_material"},
                "execution_policy": {"solver_execution": False, "artifact_translation": False},
            },
            surface="test_scene_chat",
        )

    def test_geometry_payload_rejects_ambiguous_legacy_domain_pec(self) -> None:
        payload = geometry_ir_compatibility_payload([op for op in GEOMETRY_BOX_OPS if op["op"] != "ground_plane"])
        report = payload["simir_compatibility"]

        self.assertFalse(payload["simir_conversion"]["success"], payload["simir_conversion"])
        self.assertTrue(any("exactly one explicit ground_plane" in error for error in payload["simir_conversion"]["errors"]))
        self.assertFalse(report["success"], report)
        self.assertIsNone(report["selected_adapter_id"])
        self.assertEqual(report["selection_reason"], "simir_conversion_failed")
        self.assertFalse(report["execution_policy"]["solver_execution"])

    def test_geometry_payload_selects_hfss_for_supported_sphere(self) -> None:
        payload = geometry_ir_compatibility_payload(GEOMETRY_SPHERE_OPS)
        report = payload["simir_compatibility"]

        self.assertTrue(payload["simir_conversion"]["success"], payload["simir_conversion"])
        self.assertTrue(report["success"], report)
        self.assertEqual(report["selected_adapter_id"], "hfss_pyaedt")
        self.assertEqual(report["selection_reason"], "preferred_adapter_compatible")

    def test_geometry_payload_reports_material_frequency_diagnostics(self) -> None:
        payload = geometry_ir_compatibility_payload(
            GEOMETRY_OUT_OF_RANGE_FR4_OPS,
            material_store=common_seed_library(),
        )
        report = payload["simir_compatibility"]

        self.assertFalse(payload["simir_conversion"]["success"])
        self.assertFalse(report["schema_valid"])
        diagnostics = report["schema_diagnostics"]
        material_diagnostics = [item for item in diagnostics if item.get("code") == "material_frequency_range"]
        self.assertGreaterEqual(len(material_diagnostics), 1)
        diagnostic = material_diagnostics[0]
        self.assertEqual(diagnostic["material_id"], "fr4_generic_rf_estimate")
        self.assertEqual(diagnostic["node_id"], "node_substrate")
        self.assertIn("Choose a material record", diagnostic["recommended_action"])

        import app as metaclaw_app

        logs = metaclaw_app._simir_diagnostic_log_lines(payload, max_lines=20)
        self.assertTrue(any("Material-frequency mismatch" in line for line in logs), logs)
        self.assertTrue(any("change the study frequency" in line for line in logs), logs)

    def test_material_frequency_diagnostic_logs_include_action_marker(self) -> None:
        import app as metaclaw_app

        payload = geometry_ir_compatibility_payload(
            GEOMETRY_OUT_OF_RANGE_FR4_OPS,
            material_store=common_seed_library(),
        )
        logs = metaclaw_app._simir_diagnostic_log_lines(payload, max_lines=20)
        material_line = next(line for line in logs if "Material-frequency mismatch" in line)

        self.assertIn("Action:", material_line)
        self.assertIn("Choose a material record", material_line)

    def test_geometry_payload_reports_material_frequency_repair_candidates(self) -> None:
        payload = geometry_ir_compatibility_payload(
            GEOMETRY_OUT_OF_RANGE_FR4_OPS,
            material_store=frequency_repair_library(),
        )
        report = payload["simir_compatibility"]
        diagnostics = report["schema_diagnostics"]
        diagnostic = next(item for item in diagnostics if item.get("code") == "material_frequency_range")

        repair = diagnostic["repair"]
        self.assertEqual(repair["status"], "candidates_found")
        candidate_ids = [item["material_id"] for item in repair["candidates"]]
        self.assertIn("fr4_mmwave_laminate_fixture", candidate_ids)
        self.assertNotIn("fr4_low_frequency_fixture", candidate_ids)
        candidate = next(item for item in repair["candidates"] if item["material_id"] == "fr4_mmwave_laminate_fixture")
        self.assertEqual(candidate["covering_properties"][0]["property_name"], "epsilon_r")
        self.assertEqual(candidate["covering_properties"][0]["valid_start_hz"], 1.0e9)

    def test_hfss_name_diagnostics_surface_in_compatibility_logs(self) -> None:
        import app as metaclaw_app

        simir = self._load_simir_fixture("object_patch.simir.json")
        simir["studies"][0]["outputs"].insert(
            1,
            {
                "kind": "s_parameters",
                "target": "S11_db",
                "format": "csv",
                "properties": {
                    "expression": "dB(S(1,1))",
                    "report_name": "../Unsafe S11 Report.csv",
                    "setup_sweep": "LastAdaptive",
                    "report_category": "modal_solution",
                    "primary_sweep": "Freq",
                },
            },
        )
        far_field_output = simir["studies"][0]["outputs"][2]
        far_field_output["properties"]["report_name"] = "../Far Field/../../Gain Report.csv"
        far_field_output["properties"]["sphere"]["name"] = "Sphere ../../Bad"

        report = build_adapter_compatibility_report(simir)
        payload = {
            "simir": simir,
            "simir_conversion": {"success": True, "warnings": [], "errors": []},
            "simir_compatibility": report,
        }
        logs = metaclaw_app._simir_diagnostic_log_lines(payload, max_lines=30)

        self.assertTrue(report["success"], report)
        self.assertTrue(any("HFSS name normalized" in line and "Unsafe_S11_Report_csv" in line for line in logs), logs)
        self.assertTrue(any("HFSS name normalized" in line and "Sphere_Bad" in line for line in logs), logs)
        self.assertTrue(any("Action: No action is required" in line for line in logs), logs)

    def test_hfss_terminal_repair_payload_surfaces_in_compatibility_logs(self) -> None:
        import app as metaclaw_app

        simir = self._terminal_lumped_port_simir()
        report = build_adapter_compatibility_report(simir)
        payload = {
            "simir": simir,
            "simir_conversion": {"success": True, "warnings": [], "errors": []},
            "simir_compatibility": report,
        }
        logs = metaclaw_app._simir_diagnostic_log_lines(payload, max_lines=30)

        self.assertFalse(report["success"], report)
        gap = next(
            item
            for item in report["capability_gaps"]
            if item.get("code") == "hfss_terminal_lumped_port_solid_conductors_unsupported"
        )
        repair = gap["unsupported_value"]["repair"]
        self.assertEqual(repair["kind"], "terminal_sheet_conductor_conversion")
        self.assertFalse(repair["execution_policy"]["solver_execution"])
        candidates = report["repair_candidates"]
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["kind"], "terminal_sheet_conductor_conversion")
        self.assertEqual(candidates[0]["code"], "hfss_terminal_lumped_port_solid_conductors_unsupported")
        self.assertEqual(candidates[0]["simir_path"], "excitations[0]")
        self.assertFalse(candidates[0]["execution_policy"]["solver_execution"])
        self.assertEqual(candidates[0]["blocked_conductors"][0]["candidate_sheet_node"], "node_patch_terminal_sheet")
        self.assertEqual(candidates[0]["operations"][1]["operation"], "rewire_lumped_port_waveform")
        repair_line = next(line for line in logs if "Solver repair candidate" in line)
        self.assertIn("hfss_terminal_lumped_port_solid_conductors_unsupported", repair_line)
        self.assertIn("terminal_sheet_conductor_conversion", repair_line)
        self.assertIn("validation=preflight_supported_live_unproven", repair_line)
        self.assertIn("solver_execution=false", repair_line)
        self.assertIn("artifact_translation=false", repair_line)
        self.assertIn("requires_user_acceptance=true", repair_line)
        self.assertIn("signal node_patch (box) -> node_patch_terminal_sheet", repair_line)
        self.assertIn("add_explicit_sheet_conductor", repair_line)
        self.assertIn("rewire_lumped_port_waveform", repair_line)
        self.assertIn("explicitly accept the repaired SimIR before requesting solver execution", repair_line)

    def test_apply_terminal_sheet_repair_validates_patched_simir_without_solver_launch(self) -> None:
        simir = self._terminal_lumped_port_simir()
        report = build_adapter_compatibility_report(simir)
        candidate = report["repair_candidates"][0]

        repair = apply_terminal_sheet_conductor_repair(simir, candidate)

        self.assertTrue(repair["success"], repair)
        self.assertEqual(repair["validation_errors"], [])
        self.assertFalse(repair["execution_policy"]["solver_execution"])
        self.assertFalse(repair["execution_policy"]["artifact_translation"])
        repaired_simir = repair["simir"]
        sheet = next(item for item in repaired_simir["nodes"] if item["id"] == "node_patch_terminal_sheet")
        self.assertEqual(sheet["geometry"]["kind"], "plane")
        self.assertEqual(sheet["geometry"]["parameters"]["orientation"], "ZX")
        self.assertEqual(sheet["material_slots"][0]["material_id"], "mat_copper")
        self.assertEqual(sheet["material_slots"][0]["slot"], "surface")
        frame = next(item for item in repaired_simir["frames"] if item["id"] == "frame_node_patch_terminal_sheet")
        self.assertEqual(frame["transform"]["translation"], [0.0, -4.0, 1.62])
        waveform = repaired_simir["excitations"][0]["waveform"]
        self.assertEqual(waveform["signal_node"], "node_patch_terminal_sheet")
        self.assertEqual(waveform["reference_node"], "node_ground")
        audit = repair["repair_audit"]
        self.assertEqual(audit["kind"], "terminal_sheet_conductor_conversion")
        self.assertEqual(audit["waveform_updates"][0]["from"], "node_patch")
        self.assertEqual(audit["waveform_updates"][0]["to"], "node_patch_terminal_sheet")
        self.assertFalse(audit["execution_policy"]["solver_execution"])

        repaired_report = build_adapter_compatibility_report(repaired_simir)
        self.assertFalse(
            any(
                gap.get("code") == "hfss_terminal_lumped_port_solid_conductors_unsupported"
                for gap in repaired_report["capability_gaps"]
            ),
            repaired_report,
        )

    def test_apply_terminal_sheet_repair_rejects_stale_candidate_node_without_solver_launch(self) -> None:
        simir = self._terminal_lumped_port_simir()
        candidate = copy.deepcopy(build_adapter_compatibility_report(simir)["repair_candidates"][0])
        candidate["blocked_conductors"][0]["candidate_sheet_node"] = "node_ground"

        repair = apply_terminal_sheet_conductor_repair(simir, candidate)

        self.assertFalse(repair["success"])
        self.assertEqual(repair["status"], "candidate_sheet_node_already_exists")
        self.assertFalse(repair["execution_policy"]["solver_execution"])
        self.assertNotIn("simir", repair)

    def test_terminal_repair_route_returns_validated_compatibility_payload_without_solver_launch(self) -> None:
        import app as metaclaw_app

        simir = self._terminal_lumped_port_simir()
        candidate = build_adapter_compatibility_report(simir)["repair_candidates"][0]
        response = metaclaw_app.app.test_client().post(
            "/api/simir/apply-terminal-repair",
            data=yaml_io.dumps({
                "simir": simir,
                "repair_candidate": candidate,
            }), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 200)
        repaired = _yaml_body(response)
        self.assertTrue(repaired["success"], repaired)
        self.assertEqual(repaired["validation_errors"], [])
        self.assertFalse(repaired["execution_policy"]["solver_execution"])
        self.assertFalse(repaired["execution_policy"]["artifact_translation"])
        self.assertFalse(repaired["simir_compatibility"]["execution_policy"]["solver_execution"])
        self.assertNotIn("result", repaired)
        self.assertEqual(repaired["repair_audit"]["added_nodes"], ["node_patch_terminal_sheet"])
        self.assertTrue(any("Terminal repair applied" in line for line in repaired["logs"]))
        self.assertFalse(
            any(
                gap.get("code") == "hfss_terminal_lumped_port_solid_conductors_unsupported"
                for gap in repaired["simir_compatibility"]["capability_gaps"]
            ),
            repaired["simir_compatibility"],
        )

    def test_hfss_name_diagnostics_compact_long_original_values(self) -> None:
        import app as metaclaw_app

        simir = self._load_simir_fixture("object_patch.simir.json")
        long_report_name = "Very Long S Parameter Report Name " + "AlphaSegment_" * 24
        simir["studies"][0]["outputs"].insert(
            1,
            {
                "kind": "s_parameters",
                "target": "S11_db",
                "format": "csv",
                "properties": {
                    "expression": "dB(S(1,1))",
                    "report_name": long_report_name,
                    "setup_sweep": "LastAdaptive",
                    "report_category": "modal_solution",
                    "primary_sweep": "Freq",
                },
            },
        )

        report = build_adapter_compatibility_report(simir)
        payload = {
            "simir": simir,
            "simir_conversion": {"success": True, "warnings": [], "errors": []},
            "simir_compatibility": report,
        }
        logs = metaclaw_app._simir_diagnostic_log_lines(payload, max_lines=30)
        diagnostic_line = next(line for line in logs if "HFSS name normalized" in line and "truncated length=" in line)
        digest = hashlib.sha256(long_report_name.encode("utf-8")).hexdigest()[:12]

        self.assertNotIn(long_report_name, diagnostic_line)
        self.assertIn("truncated length=", diagnostic_line)
        self.assertIn(f"sha256={digest}", diagnostic_line)
        self.assertIn("length_cap", diagnostic_line)

    def test_hfss_name_collision_logs_recommended_action(self) -> None:
        import app as metaclaw_app

        simir = self._load_simir_fixture("object_patch.simir.json")
        simir["studies"][0]["outputs"].insert(
            1,
            {
                "kind": "s_parameters",
                "target": "S11_db",
                "format": "csv",
                "properties": {
                    "expression": "dB(S(1,1))",
                    "report_name": "Duplicate Report",
                    "setup_sweep": "LastAdaptive",
                    "report_category": "modal_solution",
                    "primary_sweep": "Freq",
                },
            },
        )
        simir["studies"][0]["outputs"][2]["properties"]["report_name"] = "Duplicate/Report"

        report = build_adapter_compatibility_report(simir)
        payload = {
            "simir": simir,
            "simir_conversion": {"success": True, "warnings": [], "errors": []},
            "simir_compatibility": report,
        }
        logs = metaclaw_app._simir_diagnostic_log_lines(payload, max_lines=30)

        self.assertFalse(report["success"], report)
        self.assertTrue(any("hfss_output_report_name_collision" in line and "Action: Set unique" in line for line in logs), logs)
        collision_detail = next(line for line in logs if "HFSS name collision details" in line)
        self.assertIn("Duplicate_Report", collision_detail)
        self.assertIn("studies[0].outputs[1]", collision_detail)
        self.assertIn("studies[0].outputs[2]", collision_detail)
        self.assertIn("target 'S11_db'", collision_detail)
        self.assertIn("target 'gain'", collision_detail)

    def test_hfss_far_field_sphere_collision_logs_affected_outputs(self) -> None:
        import app as metaclaw_app

        simir = self._load_simir_fixture("object_patch.simir.json")
        far_field_output = simir["studies"][0]["outputs"][1]
        far_field_output["properties"]["report_name"] = "Gain Report A"
        far_field_output["properties"]["sphere"]["name"] = "Shared Sphere"

        second_far_field_output = copy.deepcopy(far_field_output)
        second_far_field_output["target"] = "gain_b"
        second_far_field_output["properties"]["report_name"] = "Gain Report B"
        second_far_field_output["properties"]["sphere"]["theta"]["step"] = {"value": 5, "unit": "deg"}
        simir["studies"][0]["outputs"].append(second_far_field_output)

        report = build_adapter_compatibility_report(simir)
        payload = {
            "simir": simir,
            "simir_conversion": {"success": True, "warnings": [], "errors": []},
            "simir_compatibility": report,
        }
        logs = metaclaw_app._simir_diagnostic_log_lines(payload, max_lines=30)

        self.assertFalse(report["success"], report)
        self.assertTrue(
            any(
                "hfss_far_field_sphere_name_collision" in line
                and "Action: Use unique far-field sphere names" in line
                for line in logs
            ),
            logs,
        )
        collision_detail = next(
            line for line in logs if "HFSS name collision details" in line and "Shared_Sphere" in line
        )
        self.assertIn("studies[0].outputs[1]", collision_detail)
        self.assertIn("studies[0].outputs[2]", collision_detail)
        self.assertIn("target 'gain'", collision_detail)
        self.assertIn("target 'gain_b'", collision_detail)
        self.assertIn("far_field_csv", collision_detail)

    def test_hfss_collision_details_cap_affected_output_list(self) -> None:
        import app as metaclaw_app

        max_outputs = metaclaw_app.SIMIR_DIAGNOSTIC_COLLISION_DETAIL_MAX_OUTPUTS
        outputs = [
            {
                "simir_path": f"studies[0].outputs[{index}]",
                "target": f"gain_{index}",
                "lowering": "far_field_csv",
            }
            for index in range(max_outputs + 2)
        ]
        payload = {
            "simir_conversion": {"success": True, "warnings": [], "errors": []},
            "simir_compatibility": {
                "schema_valid": True,
                "selected_adapter_id": None,
                "selection_reason": "preferred_adapter_failed",
                "capability_gaps": [
                    {
                        "severity": "error",
                        "adapter_id": "hfss_pyaedt",
                        "code": "hfss_far_field_sphere_name_collision",
                        "message": "Multiple lowerable HFSS far-field outputs reuse an incompatible sphere name.",
                        "unsupported_value": {
                            "kind": "far_field_sphere_name_collision",
                            "name": "Shared Sphere",
                            "outputs": outputs,
                        },
                        "recommended_action": "Use unique far-field sphere names.",
                    }
                ],
            },
        }

        logs = metaclaw_app._simir_diagnostic_log_lines(payload, max_lines=20)
        collision_detail = next(line for line in logs if "HFSS name collision details" in line)

        for index in range(max_outputs):
            self.assertIn(f"studies[0].outputs[{index}]", collision_detail)
            self.assertIn(f"target 'gain_{index}'", collision_detail)
        self.assertNotIn(f"studies[0].outputs[{max_outputs}]", collision_detail)
        self.assertNotIn(f"target 'gain_{max_outputs}'", collision_detail)
        self.assertIn("+2 more affected output(s) not shown", collision_detail)

    def test_simir_diagnostic_logs_report_truncation(self) -> None:
        import app as metaclaw_app

        payload = {
            "simir_conversion": {"success": True, "warnings": [], "errors": []},
            "simir_compatibility": {
                "schema_valid": True,
                "selected_adapter_id": None,
                "selection_reason": "preferred_adapter_failed",
                "capability_gaps": [
                    {
                        "severity": "error" if index == 0 else "warning",
                        "adapter_id": "hfss_pyaedt",
                        "code": f"diagnostic_gap_{index}",
                        "message": f"Diagnostic gap {index}.",
                        "recommended_action": "Review the SimIR document.",
                    }
                    for index in range(3)
                ],
            },
        }

        logs = metaclaw_app._simir_diagnostic_log_lines(payload, max_lines=3)

        self.assertEqual(len(logs), 3)
        self.assertIn("[simir] Conversion succeeded.", logs)
        self.assertTrue(any("No compatible adapter selected" in line for line in logs), logs)
        self.assertEqual(
            "[simir] Diagnostic log truncated: +3 more line(s) not shown, including 1 error(s), 2 warning(s), 3 action item(s).",
            logs[-1],
        )
        self.assertFalse(any("diagnostic_gap_0" in line for line in logs), logs)

    def test_apply_material_frequency_repair_validates_patched_simir(self) -> None:
        store = frequency_repair_library()
        payload = geometry_ir_compatibility_payload(GEOMETRY_OUT_OF_RANGE_FR4_OPS, material_store=store)
        diagnostic = next(
            item
            for item in payload["simir_compatibility"]["schema_diagnostics"]
            if item.get("code") == "material_frequency_range"
        )

        repair = apply_material_frequency_repair(
            payload["simir"],
            node_id=diagnostic["node_id"],
            slot_index=diagnostic["slot_index"],
            expected_material_id=diagnostic["material_id"],
            selected_material_id="fr4_mmwave_laminate_fixture",
            property_name=diagnostic["property_name"],
            requested_start_hz=diagnostic["requested_start_hz"],
            requested_stop_hz=diagnostic["requested_stop_hz"],
            material_store=store,
        )

        self.assertTrue(repair["success"], repair)
        self.assertEqual(repair["validation_errors"], [])
        self.assertFalse(repair["execution_policy"]["solver_execution"])
        node = next(item for item in repair["simir"]["nodes"] if item["id"] == diagnostic["node_id"])
        self.assertEqual(node["material_slots"][diagnostic["slot_index"]]["material_id"], "fr4_mmwave_laminate_fixture")
        audit = repair["repair_audit"]
        self.assertEqual(audit["material_slot_path"], f"nodes[{diagnostic['node_id']}].material_slots[{diagnostic['slot_index']}]")
        self.assertEqual(audit["replaced_material"]["id"], diagnostic["material_id"])
        self.assertEqual(audit["selected_material"]["id"], "fr4_mmwave_laminate_fixture")
        self.assertEqual(audit["selected_material"]["confidence"], "measured")
        self.assertEqual(audit["selected_material"]["sources"][0]["name"], "Frequency repair fixture material data")
        self.assertEqual(audit["covering_properties"][0]["property_name"], "epsilon_r")
        self.assertFalse(audit["execution_policy"]["solver_execution"])

    def test_apply_material_frequency_repair_rejects_incompatible_selection(self) -> None:
        store = frequency_repair_library()
        payload = geometry_ir_compatibility_payload(GEOMETRY_OUT_OF_RANGE_FR4_OPS, material_store=store)
        diagnostic = next(
            item
            for item in payload["simir_compatibility"]["schema_diagnostics"]
            if item.get("code") == "material_frequency_range"
        )

        repair = apply_material_frequency_repair(
            payload["simir"],
            node_id=diagnostic["node_id"],
            slot_index=diagnostic["slot_index"],
            expected_material_id=diagnostic["material_id"],
            selected_material_id="fr4_low_frequency_fixture",
            property_name=diagnostic["property_name"],
            requested_start_hz=diagnostic["requested_start_hz"],
            requested_stop_hz=diagnostic["requested_stop_hz"],
            material_store=store,
        )

        self.assertFalse(repair["success"])
        self.assertEqual(repair["status"], "selected_material_not_frequency_compatible")
        self.assertFalse(repair["execution_policy"]["solver_execution"])

    def test_material_repair_route_returns_validated_compatibility_payload_without_solver_launch(self) -> None:
        import app as metaclaw_app

        store = frequency_repair_library()
        payload = geometry_ir_compatibility_payload(GEOMETRY_OUT_OF_RANGE_FR4_OPS, material_store=store)
        diagnostic = next(
            item
            for item in payload["simir_compatibility"]["schema_diagnostics"]
            if item.get("code") == "material_frequency_range"
        )
        client = metaclaw_app.app.test_client()
        response = client.post(
            "/api/simir/apply-material-repair",
            data=yaml_io.dumps({
                "simir": payload["simir"],
                "diagnostic": diagnostic,
                "selected_material_id": "fr4_mmwave_laminate_fixture",
                "material_library": store.payload,
            }), content_type="application/yaml",
        )

        self.assertEqual(response.status_code, 200)
        repaired = _yaml_body(response)
        self.assertTrue(repaired["success"], repaired)
        self.assertEqual(repaired["validation_errors"], [])
        self.assertTrue(repaired["simir_compatibility"]["schema_valid"])
        self.assertFalse(repaired["execution_policy"]["solver_execution"])
        self.assertFalse(repaired["simir_compatibility"]["execution_policy"]["solver_execution"])
        self.assertNotIn("result", repaired)
        self.assertTrue(any("Material repair applied" in line for line in repaired["logs"]))
        self.assertEqual(repaired["repair_audit"]["selected_material"]["id"], "fr4_mmwave_laminate_fixture")
        self.assertEqual(repaired["repair_audit"]["selected_material"]["sources"][0]["id"], "source_frequency_repair_fixture")
        self.assertEqual(repaired["repair_audit"]["requested_frequency_range_hz"]["start"], diagnostic["requested_start_hz"])

    def test_accept_material_repair_route_persists_validated_artifact_without_solver_launch(self) -> None:
        import app as metaclaw_app

        repair, diagnostic = self._make_frequency_repair()

        original_dir = metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR
        with tempfile.TemporaryDirectory() as tmp:
            metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = Path(tmp)
            try:
                response = metaclaw_app.app.test_client().post(
                    "/api/simir/accept-material-repair",
                    data=yaml_io.dumps({
                        "simir": repair["simir"],
                        "repair_audit": repair["repair_audit"],
                        "surface": "test_geometry_chat",
                    }), content_type="application/yaml",
                )
            finally:
                metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = original_dir

            self.assertEqual(response.status_code, 200)
            accepted = _yaml_body(response)
            self.assertTrue(accepted["success"], accepted)
            self.assertFalse(accepted["execution_policy"]["solver_execution"])
            artifact = accepted["accepted_repair"]
            self.assertFalse(artifact["execution_policy"]["solver_execution"])
            self.assertTrue(artifact["repair_audit_policy"]["success"])
            self.assertEqual(
                artifact["repair_audit_policy_sha256"],
                metaclaw_app._artifact_value_sha256(artifact["repair_audit_policy"], artifact),
            )
            self.assertTrue(Path(artifact["path"]).is_file())
            self.assertTrue(Path(artifact["simir_artifact_path"]).is_file())
            self.assertTrue(Path(artifact["latest_path"]).is_file())
            record = read_yaml(Path(artifact["path"]))
            self.assertEqual(record["audit_id"], artifact["audit_id"])
            self.assertEqual(record["surface"], "test_geometry_chat")
            self.assertTrue(record["repair_audit_policy"]["success"])
            self.assertEqual(record["repair_audit_policy_sha256"], artifact["repair_audit_policy_sha256"])
            self.assertEqual(record["repair_audit"]["selected_material"]["id"], "fr4_mmwave_laminate_fixture")
            persisted_simir = read_yaml(Path(artifact["simir_artifact_path"]))
            node = next(item for item in persisted_simir["nodes"] if item["id"] == diagnostic["node_id"])
            self.assertEqual(node["material_slots"][diagnostic["slot_index"]]["material_id"], "fr4_mmwave_laminate_fixture")
            self.assertTrue(any("Accepted repaired SimIR artifact persisted" in line for line in accepted["logs"]))

    def test_accept_repair_route_persists_terminal_repair_artifact_without_solver_launch(self) -> None:
        import app as metaclaw_app

        simir = self._terminal_lumped_port_simir()
        candidate = build_adapter_compatibility_report(simir)["repair_candidates"][0]
        repair = apply_terminal_sheet_conductor_repair(simir, candidate)
        self.assertTrue(repair["success"], repair)

        original_dir = metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR
        with tempfile.TemporaryDirectory() as tmp:
            metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = Path(tmp)
            try:
                response = metaclaw_app.app.test_client().post(
                    "/api/simir/accept-repair",
                    data=yaml_io.dumps({
                        "simir": repair["simir"],
                        "repair_audit": repair["repair_audit"],
                        "surface": "test_terminal_chat",
                    }), content_type="application/yaml",
                )
            finally:
                metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = original_dir

            self.assertEqual(response.status_code, 200)
            accepted = _yaml_body(response)
            self.assertTrue(accepted["success"], accepted)
            self.assertFalse(accepted["execution_policy"]["solver_execution"])
            artifact = accepted["accepted_repair"]
            self.assertFalse(artifact["execution_policy"]["solver_execution"])
            self.assertTrue(artifact["repair_audit_policy"]["success"])
            self.assertEqual(
                artifact["repair_audit_policy_sha256"],
                metaclaw_app._artifact_value_sha256(artifact["repair_audit_policy"], artifact),
            )
            self.assertTrue(Path(artifact["path"]).is_file())
            self.assertTrue(Path(artifact["simir_artifact_path"]).is_file())
            record = read_yaml(Path(artifact["path"]))
            self.assertEqual(record["surface"], "test_terminal_chat")
            self.assertTrue(record["repair_audit_policy"]["success"])
            self.assertEqual(record["repair_audit_policy_sha256"], artifact["repair_audit_policy_sha256"])
            self.assertEqual(record["repair_audit"]["kind"], "terminal_sheet_conductor_conversion")
            persisted_simir = read_yaml(Path(artifact["simir_artifact_path"]))
            self.assertTrue(any(item["id"] == "node_patch_terminal_sheet" for item in persisted_simir["nodes"]))
            self.assertTrue(any("Accepted repaired SimIR artifact persisted" in line for line in accepted["logs"]))

    def test_accept_repair_route_rejects_terminal_audit_policy_violation_without_persisting(self) -> None:
        import app as metaclaw_app

        simir = self._terminal_lumped_port_simir()
        candidate = build_adapter_compatibility_report(simir)["repair_candidates"][0]
        repair = apply_terminal_sheet_conductor_repair(simir, candidate)
        self.assertTrue(repair["success"], repair)
        unsafe_audit = copy.deepcopy(repair["repair_audit"])
        unsafe_audit["execution_policy"]["solver_execution"] = True

        original_dir = metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR
        with tempfile.TemporaryDirectory() as tmp:
            metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = Path(tmp)
            try:
                response = metaclaw_app.app.test_client().post(
                    "/api/simir/accept-repair",
                    data=yaml_io.dumps({
                        "simir": repair["simir"],
                        "repair_audit": unsafe_audit,
                        "surface": "test_terminal_chat",
                    }), content_type="application/yaml",
                )
                persisted_files = list(Path(tmp).glob("*.json"))
            finally:
                metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = original_dir

            self.assertEqual(response.status_code, 400)
            rejected = _yaml_body(response)
            self.assertFalse(rejected["success"], rejected)
            self.assertEqual(rejected["status"], "repair_audit_policy_failed")
            self.assertIn("solver_execution_not_false", rejected["repair_audit_policy"]["issues"])
            self.assertFalse(rejected["execution_policy"]["solver_execution"])
            self.assertEqual(persisted_files, [])

    def test_accepted_repair_reference_verifies_valid_artifact_without_solver_launch(self) -> None:
        import app as metaclaw_app

        repair, _diagnostic = self._make_frequency_repair()
        original_dir = metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR
        with tempfile.TemporaryDirectory() as tmp:
            metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = Path(tmp)
            try:
                artifact = metaclaw_app._persist_accepted_simir_repair_artifact(
                    simir=repair["simir"],
                    repair_audit=repair["repair_audit"],
                    surface="test_solver_gate",
                )
                verified = metaclaw_app._enforce_accepted_repair_reference_for_solver_request(
                    "run_simulation",
                    {"requires_accepted_repair": True, "accepted_repair": artifact},
                )
            finally:
                metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = original_dir

            self.assertTrue(verified["verified"])
            self.assertEqual(verified["audit_id"], artifact["audit_id"])
            self.assertEqual(verified["simir_sha256"], artifact["simir_sha256"])
            self.assertEqual(verified["repair_audit_policy_sha256"], artifact["repair_audit_policy_sha256"])

    def test_accepted_repair_reference_verifier_rejects_tampered_artifact_without_solver_launch(self) -> None:
        import app as metaclaw_app

        repair, _diagnostic = self._make_frequency_repair()
        original_dir = metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR
        with tempfile.TemporaryDirectory() as tmp:
            metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = Path(tmp)
            try:
                artifact = metaclaw_app._persist_accepted_simir_repair_artifact(
                    simir=repair["simir"],
                    repair_audit=repair["repair_audit"],
                    surface="test_solver_gate",
                )
                simir_path = Path(artifact["simir_artifact_path"])
                tampered_simir = read_yaml(simir_path)
                tampered_simir["document_id"] = "tampered-after-acceptance"
                simir_path.write_text(dump_yaml(tampered_simir, sort_keys=True), encoding="utf-8")

                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    metaclaw_app._verify_accepted_simir_repair_reference({"accepted_repair": artifact})
            finally:
                metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = original_dir

    def test_accepted_repair_reference_verifier_rejects_stale_policy_metadata_without_solver_launch(self) -> None:
        import app as metaclaw_app

        repair, _diagnostic = self._make_frequency_repair()
        original_dir = metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR
        with tempfile.TemporaryDirectory() as tmp:
            metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = Path(tmp)
            try:
                artifact = metaclaw_app._persist_accepted_simir_repair_artifact(
                    simir=repair["simir"],
                    repair_audit=repair["repair_audit"],
                    surface="test_solver_gate",
                )
                record_path = Path(artifact["path"])
                record = read_yaml(record_path)
                record["repair_audit_policy"] = {"checked": True, "success": True, "issues": ["stale_issue"]}
                record["repair_audit_policy_sha256"] = metaclaw_app._artifact_value_sha256(record["repair_audit_policy"], record)
                record["record_integrity_sha256"] = metaclaw_app._audit_integrity_sha256(record)
                record_path.write_text(dump_yaml(record, sort_keys=True), encoding="utf-8")

                minimal_reference = {
                    "audit_id": artifact["audit_id"],
                    "path": artifact["path"],
                    "simir_artifact_path": artifact["simir_artifact_path"],
                    "simir_sha256": artifact["simir_sha256"],
                    "simir_file_sha256": artifact["simir_file_sha256"],
                }
                with self.assertRaisesRegex(ValueError, "policy mismatch"):
                    metaclaw_app._verify_accepted_simir_repair_reference({"accepted_repair": minimal_reference})
            finally:
                metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = original_dir

    def test_action_route_rejects_solver_job_when_accepted_repair_required_without_reference(self) -> None:
        import app as metaclaw_app

        response = metaclaw_app.app.test_client().post(
            "/api/action",
            data={
                "action": "simulate_skill",
                "pattern_type": "millimirror",
                "requires_accepted_repair": "true",
            },
        )
        self.assertEqual(response.status_code, 400)
        payload = _yaml_body(response)
        self.assertFalse(payload["success"], payload)
        self.assertNotIn("job_id", payload)
        self.assertIn("audit_id", payload["error"])

    def test_geometry_route_accepts_direct_ir_compatibility_without_solver_launch(self) -> None:
        import app as metaclaw_app

        response = metaclaw_app.app.test_client().post(
            "/api/geometry",
            data=yaml_io.dumps({"geometry_ir": GEOMETRY_BOX_OPS, "compatibility_only": True}), content_type="application/yaml",
        )
        self.assertEqual(response.status_code, 200)
        payload = _yaml_body(response)
        self.assertTrue(payload["success"], payload)
        self.assertEqual(payload["geometry_ir"], GEOMETRY_BOX_OPS)
        self.assertIn("simir", payload)
        self.assertNotIn("result", payload)
        self.assertNotIn("results", payload)

    def test_scene_route_verifies_accepted_repair_reference_without_solver_launch(self) -> None:
        import app as metaclaw_app

        original_dir = metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR
        with tempfile.TemporaryDirectory() as tmp:
            metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = Path(tmp)
            try:
                artifact = self._make_scene_artifact(metaclaw_app)
                client = metaclaw_app.app.test_client()
                scene_response = client.post(
                    "/api/scene",
                    data=yaml_io.dumps({
                        "scene_ir": SCENE_OPS,
                        "compatibility_only": True,
                        "requires_accepted_repair": True,
                        "accepted_repair": artifact,
                    }), content_type="application/yaml",
                )
            finally:
                metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = original_dir

            self.assertEqual(scene_response.status_code, 200)
            scene_payload = _yaml_body(scene_response)
            self.assertTrue(scene_payload["success"], scene_payload)
            self.assertTrue(scene_payload["operation_completed"], scene_payload)
            self.assertFalse(scene_payload["scientific_success"], scene_payload)
            self.assertEqual(scene_payload["analysis_mode"], "translation_only")
            self.assertFalse(scene_payload["solver_execution"], scene_payload)
            self.assertFalse(scene_payload["solver_execution_verified"], scene_payload)
            self.assertFalse(scene_payload["result_semantics_verified"], scene_payload)
            self.assertNotIn("simulation", scene_payload)
            self.assertTrue(any("Accepted repair artifact verified for scene analysis" in line for line in scene_payload["logs"]))

    def test_scene_route_rejects_tampered_accepted_repair_reference_without_solver_launch(self) -> None:
        import app as metaclaw_app

        original_dir = metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR
        with tempfile.TemporaryDirectory() as tmp:
            metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = Path(tmp)
            try:
                artifact = self._make_scene_artifact(metaclaw_app)
                simir_path = Path(artifact["simir_artifact_path"])
                tampered_simir = read_yaml(simir_path)
                tampered_simir["document_id"] = "tampered-scene-artifact"
                simir_path.write_text(dump_yaml(tampered_simir, sort_keys=True), encoding="utf-8")
                response = metaclaw_app.app.test_client().post(
                    "/api/scene",
                    data=yaml_io.dumps({
                        "scene_ir": SCENE_OPS,
                        "compatibility_only": True,
                        "requires_accepted_repair": True,
                        "accepted_repair": artifact,
                    }), content_type="application/yaml",
                )
            finally:
                metaclaw_app.ACCEPTED_SIMIR_REPAIR_DIR = original_dir

            self.assertEqual(response.status_code, 400)
            payload = _yaml_body(response)
            self.assertFalse(payload["success"], payload)
            self.assertIn("hash mismatch", payload["error"])
            self.assertTrue(any("Accepted repair artifact verification failed" in line for line in payload["logs"]))

    def test_scene_payload_selects_sionna_and_reports_unregistered_remcom(self) -> None:
        payload = scene_ir_compatibility_payload(SCENE_OPS)
        report = payload["simir_compatibility"]

        self.assertTrue(report["success"], report)
        self.assertEqual(report["selected_adapter_id"], "sionna_rt")
        self.assertTrue(any(item["target"] == "remcom_wireless_insite" for item in report["unresolved_preferred_targets"]))

    def test_planned_targets_remain_unregistered_and_use_an_explicit_surrogate(self) -> None:
        # Use a genuinely compatible HFSS payload so this test remains about
        # explicit surrogate routing, not the separate fail-closed legacy PEC
        # selector whose domain-wide z-min face is topology-ambiguous.
        base_simir = geometry_ir_compatibility_payload(GEOMETRY_SPHERE_OPS)["simir"]
        planned_targets = ["meep", "cst", "feko", "ansys_lumerical_fdtd"]

        for target in planned_targets:
            with self.subTest(target=target):
                simir = copy.deepcopy(base_simir)
                simir["adapter_policy"] = {"preferred_targets": [target], "allow_surrogates": True}
                report = build_adapter_compatibility_report(simir)
                unresolved = {item["target"]: item for item in report["unresolved_preferred_targets"]}

                self.assertTrue(report["schema_valid"], report)
                self.assertEqual(report["preferred_adapter_ids"], [target])
                self.assertIn(target, unresolved)
                self.assertNotIn(target, report["registered_adapter_ids"])
                self.assertTrue(report["success"], report)
                self.assertFalse(report["selected_preferred"])
                self.assertEqual(report["selection_reason"], "fallback_adapter_compatible")
                self.assertTrue(report["execution_policy"]["allow_surrogates"])

    def test_unavailable_preferred_target_cannot_fall_back_when_surrogates_are_disabled(self) -> None:
        simir = copy.deepcopy(geometry_ir_compatibility_payload(GEOMETRY_BOX_OPS)["simir"])
        simir["adapter_policy"] = {"preferred_targets": ["meep"], "allow_surrogates": False}

        report = build_adapter_compatibility_report(simir)

        self.assertTrue(report["schema_valid"], report)
        self.assertFalse(report["success"], report)
        self.assertIsNone(report["selected_adapter_id"])
        self.assertFalse(report["selected_preferred"])
        self.assertEqual(report["selection_reason"], "preferred_adapter_unavailable_surrogates_disabled")
        self.assertFalse(report["execution_policy"]["allow_surrogates"])

    def test_scene_route_exposes_compatibility_only_payload(self) -> None:
        import app as metaclaw_app

        client = metaclaw_app.app.test_client()
        response = client.post("/api/scene", data=yaml_io.dumps({"scene_ir": SCENE_OPS, "compatibility_only": True}), content_type="application/yaml")
        self.assertEqual(response.status_code, 200)
        payload = _yaml_body(response)

        self.assertTrue(payload["success"], payload)
        self.assertIn("simir", payload)
        self.assertEqual(payload["simir_compatibility"]["selected_adapter_id"], "sionna_rt")
        self.assertNotIn("simulation", payload)
        self.assertTrue(any("Selected adapter: sionna_rt" in line for line in payload["logs"]))
        self.assertTrue(any("Preferred target unavailable" in line for line in payload["logs"]))

    def test_geometry_route_exposes_compatibility_only_payload(self) -> None:
        import app as metaclaw_app

        client = metaclaw_app.app.test_client()
        # The route deliberately requires grounded materials. Supply the
        # fixture explicitly instead of depending on the owner's local library.
        scratch_root = REPO_ROOT / "tmp"
        scratch_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="simir-materials-", dir=scratch_root) as temporary:
            library_path = Path(temporary) / "materials.yaml"
            library_path.write_text(dump_yaml(common_material_seed_payload()), encoding="utf-8")
            with mock.patch.dict(os.environ, {"METACLAW_MATERIAL_LIBRARY_PATH": str(library_path)}):
                response = client.post("/api/geometry", data=yaml_io.dumps({"deterministic": True, "compatibility_only": True, "frequency_ghz": 77}), content_type="application/yaml")
        self.assertEqual(response.status_code, 200)
        payload = _yaml_body(response)

        self.assertTrue(payload["success"], payload)
        self.assertTrue(payload["operation_completed"], payload)
        self.assertFalse(payload["scientific_success"], payload)
        self.assertEqual(payload["execution_mode"], "translation_only")
        self.assertFalse(payload["native_executed"], payload)
        self.assertFalse(payload["solver_execution_verified"], payload)
        self.assertFalse(payload["result_semantics_verified"], payload)
        self.assertIn("simir", payload)
        compatibility = payload["simir_compatibility"]
        self.assertFalse(compatibility["success"], compatibility)
        self.assertIsNone(compatibility["selected_adapter_id"])
        self.assertEqual(
            compatibility["selection_reason"],
            "preferred_adapter_unavailable_surrogates_disabled",
        )
        self.assertFalse(compatibility["execution_policy"]["allow_surrogates"])
        self.assertFalse(compatibility["execution_policy"]["solver_execution"])
        self.assertNotIn("result", payload)
        self.assertNotIn("results", payload)
        self.assertTrue(any("No compatible adapter selected" in line for line in payload["logs"]))
        self.assertTrue(any(line.startswith("[simir]") for line in payload["logs"]))


if __name__ == "__main__":
    unittest.main()
