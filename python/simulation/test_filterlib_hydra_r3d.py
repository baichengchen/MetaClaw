from __future__ import annotations

import copy
import hashlib
from metaclaw_core import yaml_io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

SIMULATION_ROOT = Path(__file__).resolve().parent
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from adapters.base import AdapterLossSeverity
from adapters.hfss_adapter import HfssPyaedtAdapter
from filterlib.demo_hydra_r3d import (
    BundleVerificationError,
    EXPECTED_FILES,
    run_demo,
    verify_bundle,
)
from filterlib.hydra_r3d import (
    MODE_INDEX,
    NODE_LABELS,
    _actual_contacts,
    canonical_sha256,
    generate_hydra_r3d_design,
    hydra_r3d_simir,
    hydra_r3d_stage,
    hydra_r3d_optimization_contract,
    validate_hydra_r3d_construction,
)
from filterlib.hydra_r3d_cad import (
    cadquery_capability,
    export_hydra_r3d_step,
    validate_hydra_r3d_cad_directory,
)
from simir.validate import validate_simir


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRATCH_ROOT = REPO_ROOT / "tmp"


_NO_LAUNCH_WRAPPER = r"""
import json
import os
from pathlib import Path
import runpy
import sys

report = Path(sys.argv[1])
sys.argv = sys.argv[2:]
sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
blocked = []
def guard(event, arguments):
    # PyAEDT's import queries the Windows version. This exact OS query is the
    # only child process permitted; no arbitrary cmd arguments are admitted.
    if event == "subprocess.Popen":
        command_processor = str(Path(os.environ["SystemRoot"]) / "system32" / "cmd.exe")
        if (os.path.normcase(str(arguments[0])) == os.path.normcase(command_processor)
                and os.path.normcase(str(arguments[1])) == os.path.normcase(command_processor + ' /c "ver"')):
            return
    forbidden = event in {"subprocess.Popen", "os.system", "os.posix_spawn", "os.fork",
                          "os.exec", "os.spawn", "socket.connect"}
    if forbidden:
        blocked.append({"event": event, "command": str(arguments[:2]) if event == "subprocess.Popen" else None})
        raise RuntimeError("No-launch preflight attempted " + event)
sys.addaudithook(guard)
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    report.write_text(json.dumps({"guard_installed": True, "blocked_events": blocked}), encoding="utf-8")
"""


def _run_guarded_preflight(command, directory):
    """Attribute the no-launch assertion to this child, not unrelated host jobs."""
    report = Path(directory) / "no-launch-audit.json"
    completed = subprocess.run(
        [command[0], "-B", "-c", _NO_LAUNCH_WRAPPER, str(report), *command[1:]],
        cwd=directory, check=False, capture_output=True, text=True, timeout=180,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    evidence = json.loads(report.read_text(encoding="utf-8"))
    if evidence != {"guard_installed": True, "blocked_events": []}:
        raise AssertionError("The owned preflight child attempted a process launch or network connection: " + str(evidence))
    return completed


class HydraR3DCoreTests(unittest.TestCase):
    def test_no_launch_guard_rejects_child_process_creation(self):
        SCRATCH_ROOT.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="hydra-no-launch-", dir=SCRATCH_ROOT) as root:
            path = Path(root) / "attempt.py"
            path.write_text("import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'pass'])\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "subprocess.Popen"):
                _run_guarded_preflight([sys.executable, str(path)], root)

    @classmethod
    def setUpClass(cls) -> None:
        cls.design = generate_hydra_r3d_design()

    def test_exact_circuit_is_bound_once_to_all_twelve_physical_edges(self):
        design = self.design
        matrix = np.asarray(design.circuit_matrix, dtype=float)
        self.assertEqual(matrix.shape, (8, 8))
        self.assertLess(float(np.max(np.abs(matrix - matrix.T))), 1.0e-12)
        self.assertTrue(design.circuit_spec["circuit_exact"])
        self.assertLess(float(design.circuit_spec["dense_complex_residual"]), 1.0e-6)

        active_edges = {
            tuple(sorted((NODE_LABELS[i], NODE_LABELS[j])))
            for i in range(8)
            for j in range(i + 1, 8)
            if abs(float(matrix[i, j])) > 1.0e-10
        }
        bindings = {
            tuple(sorted(tuple(item["circuit_edge"]))): item
            for item in design.coupling_bindings
        }
        self.assertEqual(len(active_edges), 12)
        self.assertEqual(len(design.coupling_bindings), 12)
        self.assertEqual(set(bindings), active_edges)
        for edge, binding in bindings.items():
            with self.subTest(edge=edge):
                i, j = MODE_INDEX[edge[0]], MODE_INDEX[edge[1]]
                self.assertAlmostEqual(
                    float(binding["normalized_matrix_value"]),
                    float(matrix[i, j]),
                    places=12,
                )
                self.assertFalse(binding["calibrated"])
                self.assertFalse(binding["fullwave_verified"])

    def test_all_25_primitives_contacts_and_construction_gates_pass(self):
        design = self.design
        self.assertEqual(len(design.boxes), 25)
        self.assertEqual(len({item.id for item in design.boxes}), 25)
        self.assertEqual(
            len([item for item in design.boxes if item.role == "rectangular_te101_cavity"]),
            6,
        )
        actual_contacts = _actual_contacts(design.boxes)
        self.assertEqual(actual_contacts, set(design.intended_contacts))
        self.assertEqual(len(actual_contacts), 29)

        validation = validate_hydra_r3d_construction(design)
        self.assertTrue(validation["passed"], validation["blockers"])
        self.assertEqual(validation["blockers"], [])
        self.assertTrue(all(item["passed"] for item in validation["checks"]))
        check_ids = {item["id"] for item in validation["checks"]}
        self.assertTrue(
            {
                "all_intended_contacts_exist",
                "no_unintended_void_intersections",
                "air_network_connected",
                "every_circuit_edge_has_one_physical_feature",
                "one_primary_binding_per_circuit_edge",
                "binding_values_match_exact_matrix",
                "cross_slots_touch_only_named_cavities",
                "wr90_single_mode_over_verification_sweep",
            }
            <= check_ids
        )

    def test_cavity_frequency_seeds_use_negative_matrix_diagonal(self):
        design = self.design
        matrix = np.asarray(design.circuit_matrix, dtype=float)
        f0 = float(design.circuit_spec["f0_hz"])
        fbw = float(design.circuit_spec["fractional_bandwidth"])
        for cavity in design.physical_spec["cavities"]:
            mode = cavity["mode"]
            expected_omega = -float(matrix[MODE_INDEX[mode], MODE_INDEX[mode]])
            term = expected_omega * fbw
            expected_frequency = f0 * (term + math.sqrt(term * term + 4.0)) / 2.0
            with self.subTest(mode=mode):
                self.assertAlmostEqual(
                    float(cavity["normalized_detuning_omega"]), expected_omega, places=12
                )
                self.assertAlmostEqual(
                    float(cavity["target_frequency_hz"]), expected_frequency, places=4
                )
                self.assertEqual(
                    cavity["frequency_mapping"],
                    "Omega_i=-M_ii_then_exact_bandpass_map_then_sharp_wall_TE101",
                )

    def test_simir_schema_semantics_and_stage_are_fail_closed(self):
        design = self.design
        construction = validate_hydra_r3d_construction(design)
        stage = hydra_r3d_stage(design, construction)
        simir = hydra_r3d_simir(design)
        self.assertEqual(validate_simir(simir), [])
        self.assertEqual(len(simir["nodes"]), 27)  # 25 volumes + two port sheets.
        self.assertEqual(len(simir["relations"]), 24)
        self.assertEqual(len(simir["excitations"]), 2)
        self.assertEqual(stage["stage"], "construction_validated")
        self.assertEqual(stage["fullwave"]["state"], "not_requested")
        self.assertFalse(stage["fullwave"]["scientific_spec_validated"])
        admission = simir["metadata"]["execution_admission"]
        self.assertFalse(admission["hfss_launch_admitted"])
        self.assertEqual(admission["state"], "translation_only")
        self.assertGreaterEqual(len(admission["blockers"]), 4)

    def test_optimization_contract_is_bounded_and_does_not_overclaim(self):
        contract = hydra_r3d_optimization_contract(self.design)
        self.assertEqual(contract["artifact_id"], self.design.artifact_id)
        self.assertEqual(len(contract["decision_variables"]["cavity_lengths"]), 6)
        self.assertEqual(len(contract["decision_variables"]["coupling_features"]), 12)
        self.assertEqual(contract["fast_search"]["surrogate_current_state"], "not_trained_for_this_geometry_family")
        self.assertFalse(contract["current_evidence"]["step_readback_validated"])
        self.assertEqual(contract["current_evidence"]["hfss_run"], "not_run")
        self.assertFalse(contract["current_evidence"]["measured"])

    def test_mutated_design_fails_creation_integrity_gate(self):
        mutated = copy.deepcopy(self.design)
        mutated.physical_spec["envelope"]["size_mm"][0] += 0.25
        self.assertFalse(mutated.integrity_valid)
        with self.assertRaisesRegex(ValueError, "mutated after construction"):
            mutated.validate_integrity()
        validation = validate_hydra_r3d_construction(mutated)
        self.assertFalse(validation["passed"])
        self.assertIn("design_creation_integrity_recomputes", validation["blockers"])


class HydraR3DHfssNoLaunchTests(unittest.TestCase):
    def test_adapter_assess_translate_and_generated_runner_preflight_only(self):
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
        design = generate_hydra_r3d_design()
        simir = hydra_r3d_simir(design)
        adapter = HfssPyaedtAdapter()
        assessment = adapter.assess(simir)
        self.assertTrue(assessment.compatible)
        self.assertFalse(
            any(loss.severity == AdapterLossSeverity.ERROR for loss in assessment.losses)
        )

        with tempfile.TemporaryDirectory(prefix="hydra-r3d-preflight-", dir=SCRATCH_ROOT) as root:
            translation_dir = Path(root) / "translation"
            result = adapter.translate(simir, translation_dir)
            self.assertTrue(result.success)
            self.assertFalse(
                any(loss.severity == AdapterLossSeverity.ERROR for loss in result.losses)
            )
            self.assertEqual(
                {path.name for path in translation_dir.iterdir()},
                {"hfss_manifest.yaml", "run_hfss.py", "simir_input.yaml"},
            )
            manifest = yaml_io.loads(
                (translation_dir / "hfss_manifest.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["stage"], "translated")
            self.assertFalse(manifest["solver_execution_verified"])
            for binding in manifest["bindings"].values():
                bound_path = translation_dir / binding["path"]
                self.assertEqual(bound_path.stat().st_size, binding["size_bytes"])
                self.assertEqual(
                    hashlib.sha256(bound_path.read_bytes()).hexdigest(), binding["sha256"]
                )

            command = [
                sys.executable,
                str(translation_dir / "run_hfss.py"),
                "--input",
                str(translation_dir / "simir_input.yaml"),
                "--project",
                str(Path(root) / "hydra_preflight_only.aedt"),
                "--version",
                "2024.2",
                "--preflight",
            ]
            self.assertIn("--preflight", command)
            self.assertNotIn("--solve", command)
            completed = _run_guarded_preflight(command, translation_dir)
            self.assertEqual(
                completed.returncode,
                0,
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
            )
            report = yaml_io.loads(
                (translation_dir / "hfss_results" / "hfss_run_report.yaml").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "preflight_passed")
            self.assertTrue(report["preflight"])
            self.assertFalse(report["solve"])
            self.assertFalse(report["release_desktop"]["attempted"])
            self.assertEqual(
                report["release_desktop"]["reason"], "preflight_no_desktop_created"
            )
            self.assertIn("without launching AEDT", report["message"])


class HydraR3DBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(
            prefix="hydra-r3d-bundle-test-", dir=SCRATCH_ROOT
        )
        self.output_root = Path(self.temporary.name) / "bundles"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_bundle_is_content_bound_has_no_extras_and_reruns_byte_identically(self):
        first = run_demo(self.output_root)
        bundle_dir = Path(first["bundle_dir"])
        capability = cadquery_capability()
        self.assertTrue(first["created"])
        observed = {
            item.relative_to(bundle_dir).as_posix()
            for item in bundle_dir.rglob("*")
            if item.is_file()
        }
        self.assertEqual(observed, set(first["manifest"]["expected_files"]))
        self.assertEqual(
            observed == set(EXPECTED_FILES), capability["available"] is True
        )
        before = {
            item.relative_to(bundle_dir).as_posix(): item.read_bytes()
            for item in bundle_dir.rglob("*")
            if item.is_file()
        }
        manifest = verify_bundle(bundle_dir)
        self.assertEqual(manifest, first["manifest"])
        self.assertEqual(manifest["stage"], "construction_validated")
        self.assertEqual(manifest["fullwave"], "not_requested")
        self.assertEqual(
            manifest["cad"]["capability_available"], capability["available"] is True
        )
        self.assertEqual(
            manifest["cad"]["step_readback_validated"], capability["available"] is True
        )
        self.assertFalse(manifest["claims"]["cam_validated"])
        self.assertFalse(manifest["claims"]["manufacturing_process_validated"])
        self.assertFalse(manifest["claims"]["electromagnetic_performance_validated"])
        self.assertEqual(len(manifest["artifacts"]), len(observed) - 1)
        self.assertTrue(
            all(item["size_bytes"] > 0 and len(item["sha256"]) == 64 for item in manifest["artifacts"])
        )

        second = run_demo(self.output_root)
        self.assertFalse(second["created"])
        self.assertEqual(second["manifest"], first["manifest"])
        after = {
            item.relative_to(bundle_dir).as_posix(): item.read_bytes()
            for item in bundle_dir.rglob("*")
            if item.is_file()
        }
        self.assertEqual(after, before)

    def test_step_bundle_reopens_and_optimization_stage_records_only_cad_evidence(self):
        capability = cadquery_capability()
        if capability["available"] is not True:
            self.skipTest(
                "optional CadQuery/OCC STEP round-trip unavailable: "
                + str(capability.get("reason") or "dependency probe failed")
            )
        result = run_demo(self.output_root)
        bundle_dir = Path(result["bundle_dir"])
        design = generate_hydra_r3d_design()
        reopened = validate_hydra_r3d_cad_directory(design, bundle_dir / "cad")
        self.assertTrue(reopened["passed"], reopened["blockers"])
        cad_manifest = yaml_io.loads(
            (bundle_dir / "cad" / "cad_manifest.yaml").read_text(encoding="utf-8")
        )
        cad_validation = yaml_io.loads(
            (bundle_dir / "cad" / "cad_validation.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(len(cad_manifest["artifacts"]), 5)
        self.assertTrue(
            cad_manifest["step_bytes_determinism"][
                "claimed_within_same_cadquery_occ_version"
            ]
        )
        self.assertFalse(cad_manifest["step_bytes_determinism"]["cross_version_claim"])
        self.assertTrue(cad_validation["passed"])
        self.assertTrue(cad_validation["claims"]["step_readback_validated"])
        self.assertFalse(cad_validation["claims"]["cam_validated"])
        self.assertFalse(cad_validation["claims"]["manufacturing_performance_validated"])
        self.assertFalse(cad_validation["claims"]["electromagnetic_performance_validated"])
        stage = yaml_io.loads((bundle_dir / "stage.yaml").read_text(encoding="utf-8"))
        optimization = yaml_io.loads(
            (bundle_dir / "optimization_contract.yaml").read_text(encoding="utf-8")
        )
        self.assertTrue(stage["cad"]["step_readback_validated"])
        self.assertTrue(optimization["current_evidence"]["step_readback_validated"])
        self.assertFalse(optimization["current_evidence"]["cam_validated"])
        self.assertFalse(
            optimization["current_evidence"]["manufacturing_performance_validated"]
        )
        self.assertFalse(
            optimization["current_evidence"]["electromagnetic_performance_validated"]
        )
        fabrication = yaml_io.loads(
            (bundle_dir / "fabrication.yaml").read_text(encoding="utf-8")
        )
        self.assertTrue(fabrication["watertight_brep_generated"])
        self.assertTrue(fabrication["sharp_wall_step_readback_validated"])
        self.assertFalse(fabrication["cam_validated"])
        self.assertFalse(fabrication["manufacturing_validated"])

        deterministic_a = export_hydra_r3d_step(
            design, Path(self.temporary.name) / "cad_same_version_a"
        )
        deterministic_b = export_hydra_r3d_step(
            design, Path(self.temporary.name) / "cad_same_version_b"
        )
        hashes_a = {
            item["name"]: item["sha256"]
            for item in deterministic_a.manifest["artifacts"]
        }
        hashes_b = {
            item["name"]: item["sha256"]
            for item in deterministic_b.manifest["artifacts"]
        }
        self.assertEqual(hashes_b, hashes_a)

    def test_cadquery_absence_keeps_logical_bundle_functional_and_honest(self):
        unavailable = {
            "available": False,
            "version": None,
            "reason": "CadQuery intentionally unavailable in base-runtime test",
        }
        with mock.patch(
            "filterlib.demo_hydra_r3d.cadquery_capability", return_value=unavailable
        ), mock.patch(
            "filterlib.demo_hydra_r3d.export_hydra_r3d_step"
        ) as exporter:
            result = run_demo(self.output_root)
        exporter.assert_not_called()
        bundle_dir = Path(result["bundle_dir"])
        self.assertFalse((bundle_dir / "cad").exists())
        manifest = verify_bundle(bundle_dir)
        self.assertFalse(manifest["cad"]["capability_available"])
        self.assertFalse(manifest["cad"]["step_readback_validated"])
        self.assertIn("intentionally unavailable", manifest["cad"]["absence_reason"])
        stage = yaml_io.loads((bundle_dir / "stage.yaml").read_text(encoding="utf-8"))
        self.assertFalse(stage["cad"]["sharp_wall_step_generated"])

    def test_artifact_mutation_is_rejected_and_never_overwritten(self):
        result = run_demo(self.output_root)
        bundle_dir = Path(result["bundle_dir"])
        geometry_path = bundle_dir / "geometry.yaml"
        original = geometry_path.read_bytes()
        geometry_path.write_bytes(original + b" ")
        mutated = geometry_path.read_bytes()
        with self.assertRaisesRegex(BundleVerificationError, "size mismatch"):
            verify_bundle(bundle_dir)
        with self.assertRaises(BundleVerificationError):
            run_demo(self.output_root)
        self.assertEqual(geometry_path.read_bytes(), mutated)

    def test_extra_file_is_rejected(self):
        result = run_demo(self.output_root)
        bundle_dir = Path(result["bundle_dir"])
        (bundle_dir / "unexpected.txt").write_text("not admitted\n", encoding="utf-8")
        with self.assertRaisesRegex(BundleVerificationError, "extra=.*unexpected.txt"):
            verify_bundle(bundle_dir)

    def test_cross_artifact_semantic_mutation_fails_even_with_rehashed_manifest(self):
        result = run_demo(self.output_root)
        bundle_dir = Path(result["bundle_dir"])
        stage_path = bundle_dir / "stage.yaml"
        stage = yaml_io.loads(stage_path.read_text(encoding="utf-8"))
        stage["fullwave"]["state"] = "validated"
        stage_bytes = (yaml_io.dumps(stage, indent=2, sort_keys=True) + "\n").encode("utf-8")
        stage_path.write_bytes(stage_bytes)

        manifest_path = bundle_dir / "manifest.yaml"
        manifest = yaml_io.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest["artifacts"]:
            if entry["path"] == "stage.yaml":
                entry["size_bytes"] = len(stage_bytes)
                entry["sha256"] = hashlib.sha256(stage_bytes).hexdigest()
        manifest["bindings"]["stage_file_sha256"] = hashlib.sha256(stage_bytes).hexdigest()
        manifest["bundle_content_sha256"] = canonical_sha256(
            {"artifact_id": manifest["artifact_id"], "files": manifest["artifacts"]}
        )
        logical_entries = [
            item for item in manifest["artifacts"] if not item["path"].startswith("cad/")
        ]
        manifest["logical_content_sha256"] = canonical_sha256(
            {"artifact_id": manifest["artifact_id"], "files": logical_entries}
        )
        manifest_path.write_text(
            yaml_io.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(BundleVerificationError, "fullwave state"):
            verify_bundle(bundle_dir)


if __name__ == "__main__":
    unittest.main()
