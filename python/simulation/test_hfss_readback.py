from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hfss_readback import collect_hfss_readback


class FakeODesktop:
    def GetProcessID(self) -> int:
        return 12345


class FakeDesktop:
    aedt_process_id = 12345
    port = 14021
    odesktop = FakeODesktop()


class FakeSetup:
    name = "Setup1"
    props = {"Frequency": "centerFrequency"}
    sweeps = []


class FakeVariableManager:
    variable_names = ["centerFrequency", "latchingTravelMm"]
    variables = {"centerFrequency": "60GHz", "latchingTravelMm": "1.25mm"}


class FakePost:
    report_names = ["S11 Magnitude"]


class FakeODesign:
    def GetDesignType(self) -> str:
        return "HFSS"


class FakeHfss:
    project_name = "Project4"
    design_name = "MetaClaw_Multiphysics"
    design_type = "HFSS"
    desktop_class = FakeDesktop()
    setups = [FakeSetup()]
    existing_analysis_setups = ["Setup1"]
    existing_analysis_sweeps = ["Setup1 : Sweep1"]
    variable_manager = FakeVariableManager()
    post = FakePost()
    odesign = FakeODesign()
    project_path = r"C:\tmp\MetaClaw_Project.aedt"

    def __getitem__(self, key: str) -> str:
        return self.variable_manager.variables[key]

    def is_solved(self, setup_name: str) -> bool:
        return False


class SaveTrapHfss(FakeHfss):
    project_path = ""
    save_calls = 0

    def save_project(self) -> str:
        self.save_calls += 1
        raise AssertionError("readback must never save or mutate the project")


class HfssReadbackTests(unittest.TestCase):
    def test_invalid_observed_frequency_does_not_become_declared_fallback(self):
        hfss = FakeHfss()
        hfss.variable_manager = SimpleNamespace(variable_names=['centerFrequency'],
                                               variables={'centerFrequency': 'NaNGHz'})
        result = collect_hfss_readback(hfss=hfss, pyaedt_payload={'frequency_ghz': 80.})
        self.assertIsNone(result['frequency_ghz'])
        self.assertEqual(result['frequency_provenance']['kind'], 'invalid_observation')
        self.assertFalse(result['frequency_provenance']['fallback_used'])
        self.assertTrue(any('declared fallback was not used' in warning for warning in result['warnings']))

    def test_absent_observation_retains_explicitly_labeled_declared_fallback(self):
        result = collect_hfss_readback(hfss=None, pyaedt_payload={'frequency_ghz': 80.})
        self.assertEqual(result['frequency_ghz'], 80.)
        self.assertEqual(result['frequency_provenance']['kind'], 'declared_fallback')
        self.assertFalse(result['frequency_provenance']['native_variable_observed'])
        self.assertTrue(result['frequency_provenance']['fallback_used'])

    def test_declared_setup_variable_is_not_labeled_native_observation(self):
        result = collect_hfss_readback(hfss=None, setup_result={'variables': {'frequency': '80GHz'}})
        self.assertEqual(result['frequency_ghz'], 80.)
        self.assertEqual(result['frequency_provenance']['kind'], 'declared_variable')
        self.assertFalse(result['frequency_provenance']['native_variable_observed'])

    def test_collect_hfss_readback_from_mocked_pyaedt_objects(self) -> None:
        result = collect_hfss_readback(hfss=FakeHfss(), pyaedt_payload={"frequency_ghz": 60.0})

        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["project_name"], "Project4")
        self.assertEqual(result["design_name"], "MetaClaw_Multiphysics")
        self.assertIn("Setup1", result["setup_names"])
        self.assertIn("Setup1 : Sweep1", result["sweep_names"])
        self.assertEqual(result["variables"]["centerFrequency"], "60GHz")
        self.assertEqual(result["frequency_ghz"], 60.0)
        self.assertFalse(result["solved"])
        self.assertIn("S11 Magnitude", result["reports"])
        self.assertTrue(any("No solved HFSS solution data" in warning for warning in result["warnings"]))

    def test_missing_hfss_returns_partial_warning_without_fake_success(self) -> None:
        result = collect_hfss_readback(hfss=None, pyaedt_payload={"frequency_ghz": 60.0})

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "unavailable")
        self.assertTrue(any("No live HFSS" in warning for warning in result["warnings"]))

    def test_readback_does_not_save_project_to_discover_its_path(self) -> None:
        hfss = SaveTrapHfss()

        result = collect_hfss_readback(hfss=hfss)

        self.assertEqual(hfss.save_calls, 0)
        self.assertNotIn("project_file", result["result_files"])


if __name__ == "__main__":
    unittest.main()
