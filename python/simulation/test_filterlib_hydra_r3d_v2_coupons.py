from __future__ import annotations

import copy
import hashlib
from metaclaw_core import yaml_io
from python.simulation.filterlib.artifact_io import ENCODING
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


SIMULATION_ROOT = Path(__file__).resolve().parent
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from adapters.base import AdapterLossSeverity
from adapters.hfss_adapter import HfssPyaedtAdapter
from filterlib.hydra_r3d_v2 import generate_hydra_r3d_v2_design
from filterlib.hydra_r3d_v2_coupons import (
    BRANCH_PHASE_RESIDUAL_LIMIT_DEG,
    EVIDENCE_SCHEMA,
    FIT_RESIDUAL_LIMIT,
    PARITY_SCHEMA,
    QE_RELATIVE_LIMIT,
    SIDECAR_POLE_SCHEMA,
    CouponEvidenceError,
    _frequency_from_normalized,
    _normalized_frequency,
    analyze_branch_map_coupon,
    analyze_cavity_coupon,
    analyze_external_q_coupon,
    analyze_hydra_r3d_v2_coupon_campaign,
    analyze_signed_k_coupon,
    generate_hydra_r3d_v2_coupon_campaign,
    hydra_r3d_v2_coupon_stage,
    parse_hfss_eigenmode_csv,
    parse_solver_touchstone,
    write_hydra_r3d_v2_coupon_bundle,
)
from simir.validate import validate_simir


REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_touchstone(path: Path, frequencies_hz: np.ndarray, matrices: np.ndarray) -> None:
    n_ports = matrices.shape[1]
    if path.suffix.casefold() != f".s{n_ports}p":
        raise AssertionError("fixture extension/shape mismatch")
    lines = ["! SYNTHETIC FIXTURE - NEVER SOLVER EVIDENCE", "# GHz S RI R 50"]
    for frequency, matrix in zip(frequencies_hz, matrices):
        values = [f"{frequency / 1.0e9:.12g}"]
        for source_port in range(n_ports):
            for response_port in range(n_ports):
                value = complex(matrix[response_port, source_port])
                values.extend([f"{value.real:.16g}", f"{value.imag:.16g}"])
        lines.append(" ".join(values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _touchstone_artifact(path: Path, role: str) -> dict:
    return {
        "kind": "touchstone",
        "role": role,
        "path": str(path.resolve()),
        "sha256": _sha(path),
        "origin": "synthetic_fixture",
        "export_contract": {
            "renormalized": False,
            "characteristic_impedance": "Zpi",
        },
    }


def _yaml_artifact(path: Path, kind: str, role: str) -> dict:
    return {
        "kind": kind,
        "role": role,
        "path": str(path.resolve()),
        "sha256": _sha(path),
        "origin": "synthetic_fixture",
    }


def _eigen_artifact(path: Path) -> dict:
    return {
        "kind": "hfss_eigenmode_csv",
        "role": "primary",
        "path": str(path.resolve()),
        "sha256": _sha(path),
        "origin": "synthetic_fixture",
        "frequency_unit": "GHz",
    }


def _base_evidence(case, route: str, artifacts: list[dict], fit: dict) -> dict:
    return {
        "schema": EVIDENCE_SCHEMA,
        "encoding": ENCODING,
        "coupon_id": case.coupon_id,
        "evidence_class": "synthetic_only",
        "synthetic_fixture": True,
        "route": route,
        "bindings": case.evidence_bindings,
        "artifacts": artifacts,
        "fit": fit,
    }


class SyntheticCampaignFactory:
    def __init__(self, root: Path, campaign) -> None:
        self.root = root
        self.campaign = campaign
        self.evidence: dict[str, dict] = {}
        self.isolated_frequency: dict[str, float] = {}

    def build(self) -> dict[str, dict]:
        for case in self.campaign.cases:
            if case.family == "isolated_cavity":
                self._cavity(case)
        for case in self.campaign.cases:
            if case.family == "resonator_pair_signed_k":
                self._pair(case)
            elif case.family == "external_q_end_to_end":
                self._qe(case)
            elif case.family == "complex_branch_map":
                self._branch(case)
        return self.evidence

    def _cavity(self, case) -> None:
        target = case.definition["target_contract"]
        frequency = float(target["target_frequency_hz"])
        path = self.root / f"{case.coupon_id}.eigenmode.csv"
        path.write_text(
            "Mode,Frequency [GHz],Q\n"
            f"1,{frequency / 1.0e9:.15g},1000000\n"
            "2,15.1,1000000\n",
            encoding="utf-8",
        )
        mode = case.targets[0]
        self.isolated_frequency[mode] = frequency
        self.evidence[case.coupon_id] = _base_evidence(
            case,
            "hfss_eigenmode_csv",
            [_eigen_artifact(path)],
            {
                "complex_residual": 0.001,
                "modeled_in_band_poles_hz": [frequency],
                "unmodeled_in_band_poles_hz": [],
            },
        )

    def _pair(self, case) -> None:
        target = case.definition["target_contract"]
        edge = tuple(target["circuit_edge"])
        f0 = 10.0e9
        fbw = 819_672_131.147541 / f0
        omega = [
            _normalized_frequency(self.isolated_frequency[mode], f0, fbw)
            for mode in edge
        ]
        normalized_k = abs(float(target["target_signed_physical_k"])) / fbw
        midpoint = 0.5 * (omega[0] + omega[1])
        split = math.sqrt((0.5 * (omega[1] - omega[0])) ** 2 + normalized_k**2)
        coupled = [
            _frequency_from_normalized(midpoint - split, f0, fbw),
            _frequency_from_normalized(midpoint + split, f0, fbw),
        ]
        eigen_path = self.root / f"{case.coupon_id}.eigenmode.csv"
        eigen_path.write_text(
            "Mode,Frequency [GHz],Q\n"
            f"1,{coupled[0] / 1.0e9:.15g},1000000\n"
            f"2,{coupled[1] / 1.0e9:.15g},1000000\n"
            "3,15.2,1000000\n",
            encoding="utf-8",
        )
        target_sign = 1 if float(target["target_signed_physical_k"]) > 0.0 else -1
        lower_parity = -target_sign
        parity_path = self.root / f"{case.coupon_id}.parity.yaml"
        parity_payload = {
            "schema": PARITY_SCHEMA,
            "encoding": ENCODING,
            "coupon_id": case.coupon_id,
            "bindings": case.evidence_bindings,
            "field_component": "Ez",
            "probe_gauge": "positive_real_at_first_resonator",
            "modes": [
                {
                    "frequency_hz": coupled[0],
                    "probe_u": [1.0, 0.0],
                    "probe_v": [float(lower_parity), 0.0],
                },
                {
                    "frequency_hz": coupled[1],
                    "probe_u": [1.0, 0.0],
                    "probe_v": [float(-lower_parity), 0.0],
                },
            ],
            "synthetic_fixture": True,
        }
        parity_path.write_text(yaml_io.dumps(parity_payload, sort_keys=True), encoding="utf-8")
        artifacts = [
            _eigen_artifact(eigen_path),
            _yaml_artifact(parity_path, "hfss_parity_yaml", "parity"),
        ]
        if bool(target["sidecar_pair"]):
            pole_path = self.root / f"{case.coupon_id}.sidecar-poles.yaml"
            sidecar_cutoff = 15.0e9
            pole_payload = {
                "schema": SIDECAR_POLE_SCHEMA,
                "encoding": ENCODING,
                "coupon_id": case.coupon_id,
                "bindings": case.evidence_bindings,
                "loaded_intended_poles_hz": coupled,
                "unmodeled_in_band_poles_hz": [],
                "b_lane_and_feed_contact_exclusions_verified": True,
                "isolated_sidecar_cutoff_hz": sidecar_cutoff,
                "synthetic_fixture": True,
            }
            pole_path.write_text(yaml_io.dumps(pole_payload, sort_keys=True), encoding="utf-8")
            artifacts.append(
                _yaml_artifact(
                    pole_path,
                    "sidecar_pole_audit_yaml",
                    "sidecar_poles",
                )
            )
        self.evidence[case.coupon_id] = _base_evidence(
            case,
            "hfss_eigenmode_csv_plus_parity",
            artifacts,
            {
                "complex_residual": 0.001,
                "modeled_in_band_poles_hz": coupled,
                "unmodeled_in_band_poles_hz": [],
            },
        )

    def _reflection(self, frequencies: np.ndarray, f0: float, qe: float) -> np.ndarray:
        x = qe * (frequencies / f0 - f0 / frequencies)
        return (1j * x - 1.0) / (1j * x + 1.0)

    def _qe(self, case) -> None:
        target = case.definition["target_contract"]
        qe = float(target["target_qe"])
        f0 = float(target["target_resonance_frequency_hz"])
        wide_frequency = np.linspace(8.5e9, 11.8e9, 661)
        sweep = next(
            item for item in case.simir["studies"][0]["sweeps"] if item["name"] == "CouponPole"
        )
        local_frequency = np.linspace(
            float(sweep["start"]["value"]) * 1.0e9,
            float(sweep["stop"]["value"]) * 1.0e9,
            int(sweep["points"]),
        )
        wide_matrix = self._reflection(wide_frequency, f0, qe)[:, None, None]
        local_matrix = self._reflection(local_frequency, f0, qe)[:, None, None]
        wide_path = self.root / f"{case.coupon_id}.wide.s1p"
        local_path = self.root / f"{case.coupon_id}.fit.s1p"
        _write_touchstone(wide_path, wide_frequency, wide_matrix)
        _write_touchstone(local_path, local_frequency, local_matrix)
        self.evidence[case.coupon_id] = _base_evidence(
            case,
            "hfss_unrenormalized_s1p",
            [
                _touchstone_artifact(wide_path, "wide"),
                _touchstone_artifact(local_path, "fit"),
            ],
            {
                "complex_residual": 0.001,
                "modeled_in_band_poles_hz": [f0],
                "unmodeled_in_band_poles_hz": [],
                "external_q": qe,
                "resonance_frequency_hz": f0,
            },
        )

    def _terminal_value(self, left: str, right: str) -> float:
        for case in self.campaign.cases:
            if case.family != "external_q_end_to_end":
                continue
            target = case.definition["target_contract"]
            if set(target["circuit_edge"]) == {left, right}:
                return float(target["normalized_matrix_value"])
        raise AssertionError((left, right))

    def _branch(self, case) -> None:
        side = case.targets[0]
        common_phase = math.radians(27.0 if side == "input" else -41.0)
        values = []
        for path in ("A", "B", "C"):
            if side == "input":
                target_value = self._terminal_value("S", f"{path}x")
            else:
                target_value = self._terminal_value(f"{path}y", "L")
            sign = 1.0 if target_value > 0.0 else -1.0
            values.append(0.42 * sign * np.exp(1j * common_phase))
        frequency = np.linspace(8.5e9, 11.8e9, 661)
        matrices = np.zeros((len(frequency), 4, 4), dtype=complex)
        matrices[:, 0, 0] = 0.1
        for port, value in enumerate(values, start=1):
            matrices[:, port, 0] = value
            matrices[:, 0, port] = value
        path = self.root / f"{case.coupon_id}.wide.s4p"
        _write_touchstone(path, frequency, matrices)
        self.evidence[case.coupon_id] = _base_evidence(
            case,
            "hfss_unrenormalized_s4p",
            [_touchstone_artifact(path, "wide")],
            {
                "complex_residual": 0.001,
                "modeled_in_band_poles_hz": [],
                "unmodeled_in_band_poles_hz": [],
            },
        )


class HydraR3DV2CouponGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.design = generate_hydra_r3d_v2_design()
        cls.campaign = generate_hydra_r3d_v2_coupon_campaign(cls.design)

    def test_campaign_is_deterministic_complete_and_hash_bound(self):
        second = generate_hydra_r3d_v2_coupon_campaign(generate_hydra_r3d_v2_design())
        self.assertEqual(second.to_dict(), self.campaign.to_dict())
        self.assertEqual(len(self.campaign.cases), 20)
        self.assertEqual(
            self.campaign.to_dict(include_simir=False)["family_counts"],
            {
                "isolated_cavity": 6,
                "resonator_pair_signed_k": 6,
                "external_q_end_to_end": 6,
                "complex_branch_map": 2,
            },
        )
        for case in self.campaign.cases:
            self.assertEqual(case.design_bindings["geometry_sha256"], self.design.geometry_sha256)
            self.assertEqual(case.simir["metadata"]["bindings"]["coupon_definition_sha256"], case.definition_sha256)
            self.assertEqual(case.evidence_bindings["coupon_simir_sha256"], case.simir_sha256)

    def test_every_coupon_is_schema_valid_and_hfss_adapter_compatible(self):
        adapter = HfssPyaedtAdapter()
        port_counts = {}
        for case in self.campaign.cases:
            with self.subTest(case=case.coupon_id):
                self.assertEqual(validate_simir(case.simir), [])
                assessment = adapter.assess(case.simir)
                self.assertTrue(assessment.compatible)
                self.assertFalse(
                    any(loss.severity == AdapterLossSeverity.ERROR for loss in assessment.losses)
                )
                port_counts.setdefault(case.family, set()).add(len(case.simir["excitations"]))
                admission = case.simir["metadata"]["execution_admission"]
                self.assertTrue(admission["coupon_model_launch_admitted"])
                self.assertEqual(admission["runtime_launch_admitted"], "deferred_to_attempt_specific_runtime_and_license_gates")
                self.assertFalse(admission["assembly_scientific_promotion_admitted"])
        self.assertEqual(
            port_counts,
            {
                "isolated_cavity": {2},
                "resonator_pair_signed_k": {2},
                "external_q_end_to_end": {1},
                "complex_branch_map": {4},
            },
        )

    def test_one_case_per_family_translates_to_expected_touchstone_port_count(self):
        adapter = HfssPyaedtAdapter()
        with tempfile.TemporaryDirectory(prefix="hydra-coupon-translate-", dir=REPO_ROOT / "tmp") as root:
            for family, port_count in {
                "isolated_cavity": 2,
                "resonator_pair_signed_k": 2,
                "external_q_end_to_end": 1,
                "complex_branch_map": 4,
            }.items():
                case = next(item for item in self.campaign.cases if item.family == family)
                translation = adapter.translate(case.simir, Path(root) / case.coupon_id)
                self.assertTrue(translation.success)
                touchstone = [
                    item
                    for item in translation.backend_payload["output_exports"]
                    if item["kind"] == "sparameter_touchstone"
                ]
                self.assertTrue(touchstone)
                self.assertTrue(all(item["port_count"] == port_count for item in touchstone))
                self.assertTrue(all(item["file_extension"] == f".s{port_count}p" for item in touchstone))

    def test_numeric_gates_and_end_to_end_qe_geometry_are_exact(self):
        pair_cases = [case for case in self.campaign.cases if case.family == "resonator_pair_signed_k"]
        qe_cases = [case for case in self.campaign.cases if case.family == "external_q_end_to_end"]
        self.assertEqual(len(pair_cases), 6)
        self.assertEqual(len(qe_cases), 6)
        for case in pair_cases:
            target = case.definition["target_contract"]
            expected = max(0.0005, 0.03 * abs(float(target["target_signed_physical_k"])))
            self.assertAlmostEqual(float(target["abs_k_error_max"]), expected, places=15)
            self.assertLessEqual(case.definition["promotion_gates"]["fit_complex_residual_max"], 0.01)
        for case in qe_cases:
            target = case.definition["target_contract"]
            self.assertEqual(target["relative_qe_error_max"], 0.05)
            self.assertTrue(target["includes_complete_junction_match_lane_and_iris"])
            ids = set(case.definition["source_geometry_ids"])
            self.assertTrue(any("match" in value for value in ids))
            self.assertTrue(any("lane" in value for value in ids))
            self.assertTrue(any("iris" in value for value in ids))
            self.assertTrue(any("cavity" in value for value in ids))
        sidecar = self.campaign.case_by_id("coupon_k_ay_cy_sidecar")
        self.assertTrue(sidecar.definition["target_contract"]["sidecar_pair"])
        self.assertTrue(sidecar.definition["evidence_contract"]["sidecar_loaded_pole_audit_required"])

    def test_stage_never_conflates_diagnostic_launch_and_assembly_promotion(self):
        stage = hydra_r3d_v2_coupon_stage(self.campaign)
        self.assertEqual(stage["stage"], "coupon_models_generated")
        self.assertTrue(stage["diagnostic_case_model_launch_admitted"])
        self.assertEqual(stage["runtime_launch_admission"], "per_attempt_only")
        self.assertFalse(stage["coupon_stage_promotion_eligible"])
        self.assertFalse(stage["assembly_scientific_promotion_admitted"])

    def test_bundle_writer_is_complete_hash_bound_and_non_overwriting(self):
        with tempfile.TemporaryDirectory(prefix="hydra-coupon-bundle-parent-", dir=REPO_ROOT / "tmp") as parent:
            target = Path(parent) / "bundle"
            manifest = write_hydra_r3d_v2_coupon_bundle(self.campaign, target)
            self.assertEqual(manifest["case_count"], 20)
            self.assertFalse(manifest["launch_performed"])
            self.assertFalse(manifest["license_checkout_performed"])
            self.assertEqual(_sha(Path(manifest["manifest_path"])), manifest["manifest_file_sha256"])
            for case in self.campaign.cases:
                item = manifest["cases"][case.coupon_id]
                simir_path = target / item["simir_path"]
                self.assertEqual(_sha(simir_path), item["simir_file_sha256"])
                self.assertEqual(item["simir_semantic_sha256"], case.simir_sha256)
            with self.assertRaises(FileExistsError):
                write_hydra_r3d_v2_coupon_bundle(self.campaign, target)

    def test_mutation_invalidates_case_and_campaign(self):
        mutated = copy.deepcopy(self.campaign)
        mutated.cases[0].definition["target_contract"]["target_frequency_hz"] += 1.0
        with self.assertRaisesRegex(ValueError, "mutated"):
            mutated.validate_integrity()


class HydraR3DV2CouponEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.design = generate_hydra_r3d_v2_design()
        cls.campaign = generate_hydra_r3d_v2_coupon_campaign(cls.design)

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="hydra-coupon-evidence-", dir=REPO_ROOT / "tmp")
        self.root = Path(self.temp.name)
        self.factory = SyntheticCampaignFactory(self.root, self.campaign)
        self.evidence = self.factory.build()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_strict_touchstone_parser_handles_four_port_rows(self):
        case = self.campaign.case_by_id("coupon_branch_input")
        path = Path(self.evidence[case.coupon_id]["artifacts"][0]["path"])
        parsed = parse_solver_touchstone(path)
        self.assertEqual(parsed.n_ports, 4)
        self.assertEqual(parsed.s.shape, (661, 4, 4))
        self.assertTrue(np.all(np.diff(parsed.frequency_hz) > 0.0))
        self.assertTrue(np.allclose(parsed.s[:, 1, 0], parsed.s[:, 0, 1]))

    def test_eigenmode_parser_requires_explicit_units(self):
        path = self.root / "unitless.csv"
        path.write_text("Mode,Frequency\n1,10.0\n", encoding="utf-8")
        with self.assertRaisesRegex(CouponEvidenceError, "unit"):
            parse_hfss_eigenmode_csv(path.resolve())
        rows = parse_hfss_eigenmode_csv(path.resolve(), frequency_unit="GHz")
        self.assertEqual(rows[0]["frequency_hz"], 10.0e9)

    def test_all_synthetic_numeric_gates_pass_but_never_promote(self):
        analysis = analyze_hydra_r3d_v2_coupon_campaign(self.campaign, self.evidence)
        self.assertEqual(analysis["analysis_count"], 20)
        self.assertTrue(analysis["all_numeric_coupon_gates_passed"], analysis["blockers"])
        self.assertTrue(analysis["gauge_compatibility"]["passed"])
        self.assertFalse(analysis["all_evidence_solver_native"])
        self.assertFalse(analysis["coupon_stage_promotion_eligible"])
        self.assertFalse(analysis["assembly_scientific_promotion_admitted"])
        self.assertIn("synthetic_or_non_solver_evidence_is_not_promotable", analysis["blockers"])

    def test_cavity_analyzer_rejects_more_than_one_percent_fit(self):
        case = self.campaign.case_by_id("coupon_cavity_ax")
        evidence = copy.deepcopy(self.evidence[case.coupon_id])
        evidence["fit"]["complex_residual"] = FIT_RESIDUAL_LIMIT + 1.0e-6
        result = analyze_cavity_coupon(case, evidence)
        self.assertFalse(result["numeric_gates_passed"])
        self.assertIn("fit_complex_residual_exceeds_1_percent", result["blockers"])

    def test_pair_analyzer_enforces_max_point_zero_zero_zero_five_or_three_percent(self):
        case = self.campaign.case_by_id("coupon_k_ax_ay")
        evidence = copy.deepcopy(self.evidence[case.coupon_id])
        eigen = Path(evidence["artifacts"][0]["path"])
        rows = parse_hfss_eigenmode_csv(eigen)
        midpoint = 0.5 * (float(rows[0]["frequency_hz"]) + float(rows[1]["frequency_hz"]))
        bad = [midpoint - 600.0e6, midpoint + 600.0e6]
        eigen.write_text(
            "Mode,Frequency [GHz],Q\n"
            f"1,{bad[0]/1e9:.15g},1000000\n"
            f"2,{bad[1]/1e9:.15g},1000000\n",
            encoding="utf-8",
        )
        evidence["artifacts"][0]["sha256"] = _sha(eigen)
        evidence["fit"]["modeled_in_band_poles_hz"] = bad
        parity_artifact = next(item for item in evidence["artifacts"] if item["kind"] == "hfss_parity_yaml")
        parity_path = Path(parity_artifact["path"])
        parity = yaml_io.loads(parity_path.read_text(encoding="utf-8"))
        for item, frequency in zip(parity["modes"], bad):
            item["frequency_hz"] = frequency
        parity_path.write_text(yaml_io.dumps(parity, sort_keys=True), encoding="utf-8")
        parity_artifact["sha256"] = _sha(parity_path)
        result = analyze_signed_k_coupon(
            case,
            evidence,
            isolated_frequencies_hz=self.factory.isolated_frequency,
        )
        self.assertFalse(result["numeric_gates_passed"])
        self.assertIn("signed_k_magnitude_error_exceeds_max_0p0005_or_3_percent", result["blockers"])

    def test_external_q_analyzer_enforces_five_percent(self):
        case = self.campaign.case_by_id("coupon_qe_source_b")
        evidence = copy.deepcopy(self.evidence[case.coupon_id])
        target = float(case.definition["target_contract"]["target_qe"])
        wrong_qe = target * (1.0 + QE_RELATIVE_LIMIT + 0.03)
        f0 = float(case.definition["target_contract"]["target_resonance_frequency_hz"])
        for artifact in evidence["artifacts"]:
            path = Path(artifact["path"])
            parsed = parse_solver_touchstone(path)
            values = self.factory._reflection(parsed.frequency_hz, f0, wrong_qe)[:, None, None]
            _write_touchstone(path, parsed.frequency_hz, values)
            artifact["sha256"] = _sha(path)
        evidence["fit"]["external_q"] = wrong_qe
        result = analyze_external_q_coupon(case, evidence)
        self.assertFalse(result["numeric_gates_passed"])
        self.assertGreater(result["metrics"]["relative_qe_error"], QE_RELATIVE_LIMIT)
        self.assertIn("external_q_relative_error_exceeds_5_percent", result["blockers"])

    def test_sidecar_requires_bound_loaded_pole_audit(self):
        case = self.campaign.case_by_id("coupon_k_ay_cy_sidecar")
        evidence = copy.deepcopy(self.evidence[case.coupon_id])
        evidence["artifacts"] = [
            item for item in evidence["artifacts"] if item["kind"] != "sidecar_pole_audit_yaml"
        ]
        with self.assertRaisesRegex(CouponEvidenceError, "sidecar_pole_audit_yaml"):
            analyze_signed_k_coupon(
                case,
                evidence,
                isolated_frequencies_hz=self.factory.isolated_frequency,
            )

    def test_stale_geometry_binding_is_rejected_before_numeric_analysis(self):
        case = self.campaign.case_by_id("coupon_branch_output")
        evidence = copy.deepcopy(self.evidence[case.coupon_id])
        evidence["bindings"]["geometry_sha256"] = "0" * 64
        with self.assertRaisesRegex(CouponEvidenceError, "stale"):
            analyze_branch_map_coupon(case, evidence)

    def test_campaign_rejects_branch_phase_that_has_no_common_diagonal_gauge(self):
        case = self.campaign.case_by_id("coupon_branch_input")
        evidence = self.evidence[case.coupon_id]
        artifact = evidence["artifacts"][0]
        path = Path(artifact["path"])
        parsed = parse_solver_touchstone(path)
        matrices = parsed.s.copy()
        rotation = np.exp(1j * math.radians(BRANCH_PHASE_RESIDUAL_LIMIT_DEG + 15.0))
        matrices[:, 3, 0] *= rotation
        matrices[:, 0, 3] *= rotation
        _write_touchstone(path, parsed.frequency_hz, matrices)
        artifact["sha256"] = _sha(path)
        analysis = analyze_hydra_r3d_v2_coupon_campaign(self.campaign, self.evidence)
        self.assertFalse(analysis["gauge_compatibility"]["passed"])
        self.assertFalse(analysis["all_numeric_coupon_gates_passed"])
        self.assertIn(
            "branch_maps_or_pair_parity_are_not_gauge_compatible",
            analysis["blockers"],
        )


if __name__ == "__main__":
    unittest.main()
