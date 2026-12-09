"""ADP-008 Floquet lattice-phase admission: static assessment and generated runner.

Offline only: the generated runner is executed against fake PyAEDT objects and
never launches or attaches to AEDT. Native v242 model validation is a separate
gate that needs an AEDT seat.
"""
from __future__ import annotations

import copy
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from metaclaw_hfss.runtime import native_protocol as data_protocol  # noqa: E402
from adapters import AdapterLossSeverity  # noqa: E402
from adapters import hfss_adapter  # noqa: E402
from adapters.hfss_adapter import HfssPyaedtAdapter, render_hfss_pyaedt_script  # noqa: E402
from adapters.hfss_construction.quantities import parse_quantity  # noqa: E402
from test_hfss_adapter import _FakeHfssForPeriodicBoundary  # noqa: E402

admit = hfss_adapter.floquet_periodic_phase_admission
EVIDENCE = REPO_ROOT / hfss_adapter.FLOQUET_PHASE_DELAY_REJECTION_EVIDENCE


def _fixture():
    path = REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json"
    return data_protocol.loads(path.read_text(encoding="utf-8"))


def _with_phase(simir, phase_delay, p1, p2, *, drop_floquet=False):
    simir = copy.deepcopy(simir)
    periodic = next(b for b in simir["boundaries"] if b["kind"] == "periodic")
    periodic["properties"].update(phase_delay=phase_delay, phase_delay_param1=p1, phase_delay_param2=p2)
    if drop_floquet:
        simir["excitations"] = [e for e in simir["excitations"] if e.get("kind") != "floquet_port"]
    return simir, simir["boundaries"].index(periodic)


class PureAdmissionTest(unittest.TestCase):
    def test_zero_input_phase_delay_lowers_to_normal_scan_angle(self):
        for p1, p2 in [("0deg", "0deg"), ("0", "0"), (0, 0.0), ("0rad", "-0deg"), ("0.000e+00deg", "0 deg")]:
            with self.subTest(p1=p1, p2=p2):
                result = admit({"phase_delay": "InputPhaseDelay", "phase_delay_param1": p1,
                                "phase_delay_param2": p2}, True, parse_quantity)
                self.assertEqual(result["status"], "lowered")
                self.assertEqual(result["phase"], {"reverse_v": True, "phase_delay": "UseScanAngle",
                                                   "phase_delay_param1": "0deg", "phase_delay_param2": "0deg"})
                self.assertEqual(result["requested"]["phase_delay"], "InputPhaseDelay")
                self.assertEqual(result["aedt_release"], "2024.2")

    def test_nonzero_or_unparseable_input_phase_delay_is_rejected(self):
        for p1, p2 in [("10deg", "0deg"), ("0deg", "1e-9deg"), ("0.5rad", "0rad"), ("phi_x", "0deg"),
                       ("nandeg", "0deg"), ("infdeg", "0deg"), ("0mm", "0deg"), ("0GHz", "0deg"),
                       (True, "0deg"), (float("nan"), 0), ("1e-10000deg", "0deg"), ("", "0deg")]:
            with self.subTest(p1=p1, p2=p2):
                result = admit({"phase_delay": "InputPhaseDelay", "phase_delay_param1": p1,
                                "phase_delay_param2": p2}, True, parse_quantity, "2024.2")
                self.assertEqual(result["status"], "rejected")
                self.assertIn("AEDT 2024.2", result["reason"])
                self.assertIn("UseScanAngle or UseScanUV", result["reason"])
                self.assertEqual(result["phase"]["phase_delay"], "InputPhaseDelay")

    def test_scan_angle_uv_and_non_floquet_are_unchanged(self):
        for phase_delay in ("UseScanAngle", "UseScanUV"):
            result = admit({"phase_delay": phase_delay, "phase_delay_param1": "30deg",
                            "phase_delay_param2": "15deg"}, True, parse_quantity)
            self.assertEqual(result, {"status": "unchanged", "phase": {
                "reverse_v": True, "phase_delay": phase_delay,
                "phase_delay_param1": "30deg", "phase_delay_param2": "15deg"}})
        non_floquet = admit({"phase_delay": "InputPhaseDelay", "phase_delay_param1": "45deg"}, False, parse_quantity)
        self.assertEqual(non_floquet["status"], "unchanged")
        self.assertEqual(non_floquet["phase"]["phase_delay"], "InputPhaseDelay")
        self.assertEqual(admit({}, True, parse_quantity)["phase"]["phase_delay"], "UseScanAngle")

    def test_version_awareness_uses_only_explicitly_accepted_releases(self):
        props = {"phase_delay": "InputPhaseDelay", "phase_delay_param1": "45deg", "phase_delay_param2": "0deg"}
        self.assertEqual(hfss_adapter.FLOQUET_INPUT_PHASE_DELAY_ACCEPTED_RELEASES, frozenset())
        for release in ("2024.2", "2025.2", "unknown"):
            self.assertEqual(admit(props, True, parse_quantity, release)["status"], "rejected")
        self.assertIn("AEDT 2025.2", admit(props, True, parse_quantity, "2025.2")["reason"])
        accepted = admit(props, True, parse_quantity, "2099.1", frozenset({"2099.1"}))
        self.assertEqual(accepted["status"], "unchanged")

    def test_reverse_v_is_preserved_through_lowering(self):
        result = admit({"phase_delay": "InputPhaseDelay", "reverse_v": False}, True, parse_quantity)
        self.assertEqual(result["status"], "lowered")
        self.assertIs(result["phase"]["reverse_v"], False)

    def test_evidence_file_records_the_v242_native_rule(self):
        text = EVIDENCE.read_text(encoding="utf-8")
        self.assertIn("scan angles/UV", text)
        self.assertIn("2024.2", text)


class StaticAssessmentTest(unittest.TestCase):
    def _codes(self, simir):
        assessment = HfssPyaedtAdapter().assess(simir)
        return assessment, [(loss.severity, loss.code) for loss in assessment.losses]

    def test_baseline_fixture_has_no_floquet_phase_losses(self):
        _, codes = self._codes(_fixture())
        self.assertFalse([c for s, c in codes if "phase_delay" in c])
        self.assertIn((AdapterLossSeverity.INFO, "hfss_periodic_auto_boundary_sheets"), codes)

    def test_zero_input_phase_delay_is_admitted_with_lowering_loss(self):
        simir, _ = _with_phase(_fixture(), "InputPhaseDelay", "0deg", "0deg")
        assessment, codes = self._codes(simir)
        self.assertTrue(assessment.compatible)
        self.assertIn((AdapterLossSeverity.INFO, "hfss_floquet_zero_phase_delay_lowered_to_scan_angle"), codes)
        self.assertIn((AdapterLossSeverity.INFO, "hfss_periodic_auto_boundary_sheets"), codes)
        self.assertNotIn("hfss_boundary_manual_review", [c for _, c in codes])

    def test_nonzero_input_phase_delay_fails_closed(self):
        simir, index = _with_phase(_fixture(), "InputPhaseDelay", "30deg", "0deg")
        assessment, codes = self._codes(simir)
        self.assertFalse(assessment.compatible)
        loss = next(l for l in assessment.losses if l.code == "hfss_floquet_input_phase_delay_rejected")
        self.assertEqual(loss.severity, AdapterLossSeverity.ERROR)
        self.assertEqual(loss.simir_path, f"boundaries[{index}].properties.phase_delay")
        self.assertIn("AEDT 2024.2", loss.message)
        self.assertEqual(loss.unsupported_value["phase_delay_param1"], "30deg")
        self.assertNotIn("hfss_periodic_auto_boundary_sheets", [c for _, c in codes])

    def test_non_floquet_input_phase_delay_keeps_prior_behaviour(self):
        simir, _ = _with_phase(_fixture(), "InputPhaseDelay", "30deg", "0deg", drop_floquet=True)
        _, codes = self._codes(simir)
        names = [c for _, c in codes]
        self.assertNotIn("hfss_floquet_input_phase_delay_rejected", names)
        self.assertNotIn("hfss_floquet_zero_phase_delay_lowered_to_scan_angle", names)
        self.assertIn("hfss_periodic_auto_boundary_sheets", names)

    def test_unsupported_phase_kind_still_manual_review(self):
        simir, _ = _with_phase(_fixture(), "Arbitrary", "0deg", "0deg")
        _, codes = self._codes(simir)
        names = [c for _, c in codes]
        self.assertIn("hfss_boundary_manual_review", names)
        self.assertNotIn("hfss_floquet_input_phase_delay_rejected", names)


class GeneratedRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = REPO_ROOT / "tmp"
        parent.mkdir(exist_ok=True)
        cls._tmp = Path(tempfile.mkdtemp(prefix="hfss-floquet-phase-", dir=parent))
        script_path = cls._tmp / "run_hfss.py"
        cls.script = render_hfss_pyaedt_script()
        script_path.write_text(cls.script, encoding="utf-8")
        cls.ns = {"__name__": "__hfss_floquet_phase_test__", "__file__": str(script_path)}
        exec(compile(cls.script, str(script_path), "exec"), cls.ns)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_runner_embeds_the_same_admission_function(self):
        self.assertIn("def floquet_periodic_phase_admission(", self.script)
        self.assertNotIn("__FLOQUET_PHASE_ADMISSION_HELPERS__", self.script)
        self.assertEqual(self.ns["FLOQUET_INPUT_PHASE_DELAY_ACCEPTED_RELEASES"], frozenset())
        for props in ({"phase_delay": "InputPhaseDelay"}, {"phase_delay": "InputPhaseDelay", "phase_delay_param1": "5deg"},
                      {"phase_delay": "UseScanUV", "phase_delay_param1": "0.2"}):
            simir = {"excitations": [{"kind": "floquet_port"}]}
            self.assertEqual(self.ns["floquet_phase_admission_for"](props, simir),
                             admit(props, True, parse_quantity, "2024.2"))

    def _lower(self, simir):
        frames = {frame["id"]: frame for frame in simir["frames"]}
        periodic = next(b for b in simir["boundaries"] if b["kind"] == "periodic")
        return frames, periodic, self.ns["is_lowerable_periodic_boundary"](periodic, simir, frames, "mm")

    def test_runner_lowers_zero_phase_delay_in_contract_and_creation(self):
        simir, _ = _with_phase(_fixture(), "InputPhaseDelay", "0deg", "0deg")
        frames, periodic, lowerable = self._lower(simir)
        self.assertTrue(lowerable)
        self.assertEqual(self.ns["periodic_phase_properties"](periodic, simir)["phase_delay"], "UseScanAngle")
        payload = self.ns["source_boundary_lowering_validation_payload"](simir)
        item = next(i for i in payload["boundaries"] if i["boundary_id"] == periodic["id"])
        contract = item["lowering_contract"]
        self.assertEqual(contract["phase"]["phase_delay"], "UseScanAngle")
        self.assertTrue(all(kw["phase_delay"] == "UseScanAngle" and kw["phase_delay_param1"] == "0deg"
                            for kw in contract["call_kwargs"]))
        self.assertEqual(contract["floquet_phase_admission"]["status"], "lowered")
        fake = _FakeHfssForPeriodicBoundary()
        domain = self.ns["create_solver_domain"](fake, simir, frames, "mm")
        records = self.ns["create_periodic_boundaries"](fake, simir, frames, "mm", domain)
        self.assertEqual(len(fake.lattice_pairs), 2)
        self.assertTrue(all(call["phase_delay"] == "UseScanAngle" for call in fake.lattice_pairs))
        self.assertTrue(all(r["floquet_phase_admission"]["status"] == "lowered" for r in records))

    def test_runner_refuses_nonzero_phase_delay_before_construction(self):
        simir, _ = _with_phase(_fixture(), "InputPhaseDelay", "30deg", "0deg")
        frames, periodic, lowerable = self._lower(simir)
        self.assertFalse(lowerable)
        payload = self.ns["source_boundary_lowering_validation_payload"](simir)
        self.assertFalse(payload["valid"])
        item = next(i for i in payload["boundaries"] if i["boundary_id"] == periodic["id"])
        self.assertFalse(item["valid"])
        with self.assertRaisesRegex(RuntimeError, "AEDT 2024.2 rejects InputPhaseDelay"):
            self.ns["periodic_phase_properties"](periodic, simir)
        fake = _FakeHfssForPeriodicBoundary()
        self.assertEqual(self.ns["create_periodic_boundaries"](fake, simir, frames, "mm"), [])
        self.assertEqual(fake.lattice_pairs, [])

    def test_runner_non_floquet_and_scan_angle_contracts_unchanged(self):
        base = _fixture()
        payload = self.ns["source_boundary_lowering_validation_payload"](base)
        periodic_id = next(b["id"] for b in base["boundaries"] if b["kind"] == "periodic")
        contract = next(i for i in payload["boundaries"] if i["boundary_id"] == periodic_id)["lowering_contract"]
        self.assertNotIn("floquet_phase_admission", contract)
        self.assertEqual(contract["phase"], {"reverse_v": True, "phase_delay": "UseScanAngle",
                                             "phase_delay_param1": "0deg", "phase_delay_param2": "0deg"})
        simir, _ = _with_phase(base, "InputPhaseDelay", "30deg", "0deg", drop_floquet=True)
        periodic = next(b for b in simir["boundaries"] if b["kind"] == "periodic")
        self.assertEqual(self.ns["periodic_phase_properties"](periodic, simir)["phase_delay"], "InputPhaseDelay")
        self.assertEqual(self.ns["periodic_phase_properties"](periodic)["phase_delay"], "InputPhaseDelay")


if __name__ == "__main__":
    unittest.main()
