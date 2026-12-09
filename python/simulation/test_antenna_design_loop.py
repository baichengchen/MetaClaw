from __future__ import annotations

from metaclaw_core import yaml_io
import os
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from antenna_design_loop import (
    build_hfss_formulation,
    derive_seed_parameters,
    load_latest_antenna_state,
    load_latest_revision_seed,
    parse_hfss_csv_metrics,
    parse_hfss_export_metrics,
    parse_antenna_requirements,
    parse_touchstone_metrics,
    run_antenna_design_loop,
    validate_pyaedt_script,
)


class AntennaDesignLoopTests(unittest.TestCase):
    def test_fan_3d_request_becomes_checklist_items(self) -> None:
        req = parse_antenna_requirements("I want a 3D WiFi antenna that looks like a fan on FR4")

        self.assertEqual(req["template"]["family"], "3d_fan_folded_monopole")
        ids = {item["id"] for item in req["requirement_checklist"]}
        self.assertIn("fan_appearance", ids)
        self.assertIn("three_dimensional", ids)
        self.assertIn("excitation_port", ids)
        self.assertIn("near_far_fields", ids)

    def test_hfss_formulation_includes_port_waveform_and_fields(self) -> None:
        req = parse_antenna_requirements("wifi antenna at 2.4 ghz")
        params = derive_seed_parameters(req)
        formulation = build_hfss_formulation(req, params)

        self.assertEqual(formulation["solver"]["engine"], "hfss")
        self.assertEqual(formulation["excitation_port"]["type"], "lumped_port")
        self.assertIn("S11 =", formulation["excitation_port"]["formula"])
        self.assertEqual(formulation["waveform"]["type"], "frequency_domain_sinusoidal")
        self.assertIn("requested_reports", formulation["near_field"])
        self.assertIn("fraunhofer_distance_mm", formulation["far_field"])

    def test_loop_writes_timestamped_handoff_and_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_antenna_design_loop(
                "I want a wifi antenna that looks like a fan and is 3D",
                max_iterations=2,
                output_root=root,
            )

            self.assertTrue(result["success"])
            self.assertEqual(len(result["iterations"]), 2)
            handoff = Path(result["handoff_file"])
            state = Path(result["state_file"])
            script = Path(result["pyaedt_script_file"])
            self.assertTrue(handoff.is_file())
            self.assertTrue(state.is_file())
            self.assertTrue(script.is_file())
            self.assertRegex(handoff.name, r"antenna_design_handoff_\d{8}_\d{6}\.md")
            self.assertTrue(result["pyaedt_script_validation"]["success"])

            state_payload = yaml_io.loads(state.read_text(encoding="utf-8"))
            self.assertEqual(state_payload["iteration_count"], 2)
            self.assertIn("pyaedt_script_file", state_payload)
            self.assertTrue(state_payload["pyaedt_script_validation"]["success"])
            self.assertEqual(load_latest_antenna_state(root)["iteration_count"], 2)
            self.assertIn("Needs Next", handoff.read_text(encoding="utf-8"))
            script_text = script.read_text(encoding="utf-8")
            self.assertIn("from ansys.aedt.core import Desktop, Hfss", script_text)
            self.assertIn("lumped port", script_text.lower())
            self.assertIn("create_linear_count_sweep", script_text)
            self.assertIn("hfss.analyze(", script_text)
            self.assertIn("export_report_to_file", script_text)
            self.assertIn("METACLAW_HFSS_READBACK=", script_text)
            self.assertIn("release_desktop", script_text)
            self.assertIn("close_projects=True", script_text)
            self.assertIn("close_desktop=True", script_text)
            self.assertIn("GROUND_CLEARANCE", script_text)
            self.assertIn("partial_ground_with_radiator_keepout", script_text)
            self.assertIn("explicit_planar_lumped_port_sheet", script_text)
            self.assertIn("Plane.YZ", script_text)
            self.assertIn("create_port_sheet=False", script_text)
            self.assertTrue(validate_pyaedt_script(script)["success"])

    def test_loop_can_start_from_stored_hfss_revision_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".metaclaw" / "runtime"
            runtime.mkdir(parents=True)
            runtime.joinpath("antenna_design_state.yaml").write_text(
                yaml_io.dumps(
                    {
                        "status": "hfss_revision_required",
                        "handoff_file": "previous.md",
                        "result_file": "previous.yaml",
                        "best_iteration": {
                            "metrics": {
                                "source": "hfss_export_touchstone",
                                "estimated_resonance_ghz": 2.5,
                                "s11_db": -0.2179,
                                "bandwidth_ghz": 0.0,
                            }
                        },
                        "revision_source": {
                            "previous_metrics": {
                                "source": "hfss_export_touchstone",
                                "s11_db": -0.1,
                            }
                        },
                        "hfss_revision_plan": {
                            "next_params": {
                                "frequency_ghz": 2.45,
                                "feed_gap_mm": 0.528,
                                "trace_width_mm": 0.972,
                                "fan_angle_deg": 75.0,
                                "resonant_path_mm": 18.617131,
                            },
                            "reason": "Tighten feed coupling.",
                        },
                    }
                ),
                encoding="utf-8",
            )

            revision_seed = load_latest_revision_seed(root)
            self.assertTrue(revision_seed["success"])
            self.assertEqual(revision_seed["previous_metrics"]["s11_db"], -0.2179)
            result = run_antenna_design_loop(
                "I want a wifi antenna that looks like a fan and is 3D",
                max_iterations=1,
                output_root=root,
                initial_params=revision_seed["params"],
                revision_source=revision_seed,
            )

            self.assertEqual(result["seed_mode"], "hfss_revision_seed")
            self.assertTrue(result["hfss_execution_options"]["used_revision_seed"])
            self.assertEqual(result["iterations"][0]["seed_mode"], "hfss_revision_seed")
            self.assertEqual(result["iterations"][0]["params"]["feed_gap_mm"], 0.528)
            self.assertEqual(result["iterations"][0]["params"]["fan_angle_deg"], 75.0)

    def test_latest_revision_seed_retries_last_geometry_after_hfss_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".metaclaw" / "runtime"
            runtime.mkdir(parents=True)
            runtime.joinpath("antenna_design_state.yaml").write_text(
                yaml_io.dumps(
                    {
                        "status": "hfss_execution_failed",
                        "handoff_file": "failed.md",
                        "result_file": "failed.yaml",
                        "pyaedt_script_file": "failed.py",
                        "best_iteration": {
                            "params": {
                                "frequency_ghz": 2.45,
                                "feed_gap_mm": 0.46464,
                                "trace_width_mm": 1.04976,
                                "ground_clearance_mm": 4.654283,
                                "fan_angle_deg": 80.0,
                                "resonant_path_mm": 18.997072,
                            },
                            "metrics": {"source": "analytical_proxy_not_hfss", "s11_db": -29.52},
                        },
                        "hfss_revision_plan": None,
                        "revision_source": {
                            "params": {"feed_gap_mm": 0.46464},
                            "previous_metrics": {
                                "source": "hfss_export_touchstone",
                                "s11_db": -0.2372,
                                "bandwidth_ghz": 0.0,
                            },
                            "reason": "Previous HFSS seed needs a corrected solver setup.",
                        },
                    }
                ),
                encoding="utf-8",
            )

            revision_seed = load_latest_revision_seed(root)

            self.assertTrue(revision_seed["success"])
            self.assertTrue(revision_seed["retry_after_failure"])
            self.assertEqual(revision_seed["seed_source"], "best_iteration.params_after_execution_failure")
            self.assertEqual(revision_seed["params"]["ground_clearance_mm"], 4.654283)
            self.assertEqual(revision_seed["previous_metrics"]["source"], "hfss_export_touchstone")

    def test_latest_revision_seed_recovers_from_regressed_hfss_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".metaclaw" / "runtime"
            handoffs = root / ".metaclaw" / "handoffs"
            runtime.mkdir(parents=True)
            handoffs.mkdir(parents=True)
            previous_result = handoffs / "previous_best.yaml"
            previous_result.write_text(
                yaml_io.dumps(
                    {
                        "requirements": parse_antenna_requirements("I want a wifi antenna that looks like a fan and is 3D"),
                        "handoff_file": "previous_best.md",
                        "result_file": str(previous_result),
                        "pyaedt_script_file": "previous_best.py",
                        "best_iteration": {
                            "params": {
                                "frequency_ghz": 2.45,
                                "wavelength0_mm": 122.364269,
                                "effective_eps_r": 2.7,
                                "guided_wavelength_mm": 74.468522,
                                "target_resonant_path_mm": 18.617131,
                                "board_length_mm": 50.0,
                                "board_width_mm": 20.0,
                                "substrate_thickness_mm": 1.6,
                                "feed_gap_mm": 0.46464,
                                "trace_width_mm": 1.04976,
                                "ground_clearance_mm": 4.654283,
                                "matching_stub_length_mm": 4.2036,
                                "shorting_pin_diameter_mm": 0.6,
                                "radiator_height_mm": 7.183886,
                                "fan_radius_mm": 17.686274,
                                "fan_angle_deg": 80.0,
                                "fan_rib_count": 5.0,
                                "outer_arc_width_mm": 1.0,
                                "resonant_path_mm": 18.997072,
                            },
                            "metrics": {
                                "source": "hfss_export_touchstone",
                                "estimated_resonance_ghz": 2.5,
                                "s11_db": -3.3206,
                                "bandwidth_ghz": 0.0,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            runtime.joinpath("antenna_design_state.yaml").write_text(
                yaml_io.dumps(
                    {
                        "status": "hfss_revision_required",
                        "handoff_file": "regressed.md",
                        "result_file": "regressed.yaml",
                        "pyaedt_script_file": "regressed.py",
                        "best_iteration": {
                            "params": {
                                "frequency_ghz": 2.45,
                                "feed_gap_mm": 0.408883,
                                "trace_width_mm": 1.133741,
                                "ground_clearance_mm": 6.0,
                                "matching_stub_length_mm": 4.708032,
                                "resonant_path_mm": 19.384767,
                            },
                            "metrics": {
                                "source": "hfss_export_touchstone",
                                "estimated_resonance_ghz": 2.5,
                                "s11_db": -3.3055,
                                "bandwidth_ghz": 0.0,
                            },
                        },
                        "hfss_revision_plan": {
                            "next_params": {
                                "feed_gap_mm": 0.359817,
                                "trace_width_mm": 1.22444,
                                "ground_clearance_mm": 7.2,
                            }
                        },
                        "hfss_metric_delta": {
                            "deltas": {
                                "s11_db": {
                                    "previous": -3.3206,
                                    "current": -3.3055,
                                    "trend": "regressed",
                                }
                            }
                        },
                        "revision_source": {
                            "previous_result_file": str(previous_result),
                            "previous_metrics": {"source": "hfss_export_touchstone", "s11_db": -3.3206},
                        },
                    }
                ),
                encoding="utf-8",
            )

            revision_seed = load_latest_revision_seed(root)

            self.assertTrue(revision_seed["success"])
            self.assertEqual(revision_seed["seed_source"], "best_known_regression_recovery")
            self.assertEqual(revision_seed["best_known"]["metrics"]["s11_db"], -3.3206)
            self.assertGreater(revision_seed["params"]["feed_gap_mm"], 0.408883)
            self.assertLess(revision_seed["params"]["feed_gap_mm"], 0.46464)
            self.assertIn("avoid continuing a regressed HFSS branch", revision_seed["reason"])

    def test_latest_revision_seed_uses_opposite_branch_after_recovery_regresses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".metaclaw" / "runtime"
            handoffs = root / ".metaclaw" / "handoffs"
            runtime.mkdir(parents=True)
            handoffs.mkdir(parents=True)
            requirements = parse_antenna_requirements("I want a wifi antenna that looks like a fan and is 3D")
            best_known = {
                "params": {
                    "frequency_ghz": 2.45,
                    "wavelength0_mm": 122.364269,
                    "effective_eps_r": 2.7,
                    "guided_wavelength_mm": 74.468522,
                    "target_resonant_path_mm": 18.617131,
                    "board_length_mm": 50.0,
                    "board_width_mm": 20.0,
                    "substrate_thickness_mm": 1.6,
                    "feed_gap_mm": 0.46464,
                    "trace_width_mm": 1.04976,
                    "ground_clearance_mm": 4.654283,
                    "matching_stub_length_mm": 4.2036,
                    "shorting_pin_diameter_mm": 0.6,
                    "radiator_height_mm": 7.183886,
                    "fan_radius_mm": 17.686274,
                    "fan_angle_deg": 80.0,
                    "fan_rib_count": 5.0,
                    "outer_arc_width_mm": 1.0,
                    "resonant_path_mm": 18.997072,
                },
                "metrics": {
                    "source": "hfss_export_touchstone",
                    "estimated_resonance_ghz": 2.5,
                    "s11_db": -3.3206,
                    "bandwidth_ghz": 0.0,
                },
                "result_file": "previous_best.yaml",
            }
            previous_result = handoffs / "previous_best.yaml"
            previous_result.write_text(
                yaml_io.dumps({"requirements": requirements, "best_iteration": best_known}),
                encoding="utf-8",
            )
            current_result = handoffs / "current_regressed_recovery.yaml"
            current_result.write_text(yaml_io.dumps({"requirements": requirements}), encoding="utf-8")
            current_params = {
                "frequency_ghz": 2.45,
                "wavelength0_mm": 122.364269,
                "effective_eps_r": 2.7,
                "guided_wavelength_mm": 74.468522,
                "target_resonant_path_mm": 18.617131,
                "board_length_mm": 50.0,
                "board_width_mm": 20.0,
                "substrate_thickness_mm": 1.6,
                "feed_gap_mm": 0.436762,
                "trace_width_mm": 1.09175,
                "ground_clearance_mm": 5.327141,
                "matching_stub_length_mm": 4.455816,
                "shorting_pin_diameter_mm": 0.6,
                "radiator_height_mm": 7.363483,
                "fan_radius_mm": 17.686274,
                "fan_angle_deg": 82.5,
                "fan_rib_count": 5.0,
                "outer_arc_width_mm": 1.0,
                "resonant_path_mm": 19.19092,
            }
            runtime.joinpath("antenna_design_state.yaml").write_text(
                yaml_io.dumps(
                    {
                        "status": "hfss_revision_required",
                        "handoff_file": "current.md",
                        "result_file": str(current_result),
                        "best_iteration": {
                            "params": current_params,
                            "metrics": {
                                "source": "hfss_export_touchstone",
                                "estimated_resonance_ghz": 2.5,
                                "s11_db": -3.2743,
                                "bandwidth_ghz": 0.0,
                            },
                        },
                        "hfss_best_known": best_known,
                        "hfss_revision_plan": {
                            "revision_basis": "best_known_regression_recovery",
                            "next_params": current_params,
                        },
                        "hfss_metric_delta": {
                            "deltas": {
                                "s11_db": {
                                    "previous": -3.3055,
                                    "current": -3.2743,
                                    "trend": "regressed",
                                }
                            }
                        },
                        "revision_source": {
                            "previous_result_file": str(previous_result),
                            "previous_metrics": {"source": "hfss_export_touchstone", "s11_db": -3.3055},
                        },
                    }
                ),
                encoding="utf-8",
            )

            revision_seed = load_latest_revision_seed(root)

            self.assertTrue(revision_seed["success"])
            self.assertEqual(revision_seed["seed_source"], "best_known_opposite_recovery")
            self.assertGreater(revision_seed["params"]["feed_gap_mm"], best_known["params"]["feed_gap_mm"])
            self.assertLess(revision_seed["params"]["trace_width_mm"], best_known["params"]["trace_width_mm"])
            self.assertLess(revision_seed["params"]["ground_clearance_mm"], best_known["params"]["ground_clearance_mm"])
            self.assertIn("opposite branch", revision_seed["reason"])

    def test_latest_revision_seed_continues_successful_opposite_branch_with_momentum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".metaclaw" / "runtime"
            handoffs = root / ".metaclaw" / "handoffs"
            runtime.mkdir(parents=True)
            handoffs.mkdir(parents=True)
            requirements = parse_antenna_requirements("I want a wifi antenna that looks like a fan and is 3D")
            current_result = handoffs / "current_best.yaml"
            current_result.write_text(yaml_io.dumps({"requirements": requirements}), encoding="utf-8")
            prior_best = {
                "params": {
                    "frequency_ghz": 2.45,
                    "wavelength0_mm": 122.364269,
                    "effective_eps_r": 2.7,
                    "guided_wavelength_mm": 74.468522,
                    "target_resonant_path_mm": 18.617131,
                    "board_length_mm": 50.0,
                    "board_width_mm": 20.0,
                    "substrate_thickness_mm": 1.6,
                    "feed_gap_mm": 0.46464,
                    "trace_width_mm": 1.04976,
                    "ground_clearance_mm": 4.654283,
                    "matching_stub_length_mm": 4.2036,
                    "shorting_pin_diameter_mm": 0.6,
                    "radiator_height_mm": 7.183886,
                    "fan_radius_mm": 17.686274,
                    "fan_angle_deg": 80.0,
                    "fan_rib_count": 5.0,
                    "outer_arc_width_mm": 1.0,
                    "resonant_path_mm": 18.997072,
                },
                "metrics": {"source": "hfss_export_touchstone", "s11_db": -3.3206},
            }
            current_params = {
                "frequency_ghz": 2.45,
                "wavelength0_mm": 122.364269,
                "effective_eps_r": 2.7,
                "guided_wavelength_mm": 74.468522,
                "target_resonant_path_mm": 18.617131,
                "board_length_mm": 50.0,
                "board_width_mm": 20.0,
                "substrate_thickness_mm": 1.6,
                "feed_gap_mm": 0.478579,
                "trace_width_mm": 1.028765,
                "ground_clearance_mm": 4.317854,
                "matching_stub_length_mm": 4.077492,
                "shorting_pin_diameter_mm": 0.6,
                "radiator_height_mm": 7.094088,
                "fan_radius_mm": 17.686274,
                "fan_angle_deg": 78.75,
                "fan_rib_count": 5.0,
                "outer_arc_width_mm": 1.0,
                "resonant_path_mm": 18.900148,
            }
            runtime.joinpath("antenna_design_state.yaml").write_text(
                yaml_io.dumps(
                    {
                        "status": "hfss_revision_required",
                        "result_file": str(current_result),
                        "best_iteration": {
                            "params": current_params,
                            "metrics": {
                                "source": "hfss_export_touchstone",
                                "estimated_resonance_ghz": 2.5,
                                "s11_db": -3.3332,
                                "bandwidth_ghz": 0.0,
                            },
                        },
                        "hfss_revision_plan": {
                            "next_params": {
                                "feed_gap_mm": 0.42115,
                                "trace_width_mm": 1.111066,
                                "ground_clearance_mm": 6.0,
                            }
                        },
                        "hfss_metric_delta": {
                            "deltas": {
                                "s11_db": {
                                    "previous": -3.2743,
                                    "current": -3.3332,
                                    "trend": "improved",
                                }
                            }
                        },
                        "revision_source": {
                            "seed_source": "best_known_opposite_recovery",
                            "best_known": prior_best,
                            "previous_metrics": {"source": "hfss_export_touchstone", "s11_db": -3.2743},
                        },
                    }
                ),
                encoding="utf-8",
            )

            revision_seed = load_latest_revision_seed(root)

            self.assertTrue(revision_seed["success"])
            self.assertEqual(revision_seed["seed_source"], "best_known_momentum")
            self.assertGreater(revision_seed["params"]["feed_gap_mm"], current_params["feed_gap_mm"])
            self.assertLess(revision_seed["params"]["trace_width_mm"], current_params["trace_width_mm"])
            self.assertLess(revision_seed["params"]["ground_clearance_mm"], current_params["ground_clearance_mm"])
            self.assertIn("momentum", revision_seed["reason"])

    def test_latest_revision_seed_uses_coordinate_search_after_momentum_regresses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".metaclaw" / "runtime"
            handoffs = root / ".metaclaw" / "handoffs"
            runtime.mkdir(parents=True)
            handoffs.mkdir(parents=True)
            requirements = parse_antenna_requirements("I want a wifi antenna that looks like a fan and is 3D")
            best_params = {
                "frequency_ghz": 2.45,
                "wavelength0_mm": 122.364269,
                "effective_eps_r": 2.7,
                "guided_wavelength_mm": 74.468522,
                "target_resonant_path_mm": 18.617131,
                "board_length_mm": 50.0,
                "board_width_mm": 20.0,
                "substrate_thickness_mm": 1.6,
                "feed_gap_mm": 0.478579,
                "trace_width_mm": 1.028765,
                "ground_clearance_mm": 4.317854,
                "matching_stub_length_mm": 4.077492,
                "shorting_pin_diameter_mm": 0.6,
                "radiator_height_mm": 7.094088,
                "fan_radius_mm": 17.686274,
                "fan_angle_deg": 78.75,
                "fan_rib_count": 5.0,
                "outer_arc_width_mm": 1.0,
                "resonant_path_mm": 18.900148,
            }
            current_params = dict(best_params)
            current_params.update(
                {
                    "feed_gap_mm": 0.485548,
                    "trace_width_mm": 1.018267,
                    "ground_clearance_mm": 4.149639,
                    "matching_stub_length_mm": 4.014438,
                    "radiator_height_mm": 7.049189,
                    "fan_angle_deg": 78.125,
                    "resonant_path_mm": 18.851686,
                }
            )
            planned_next = dict(best_params)
            planned_next.update(
                {
                    "feed_gap_mm": 0.449864,
                    "trace_width_mm": 1.069916,
                    "ground_clearance_mm": 5.158927,
                    "matching_stub_length_mm": 4.322142,
                    "radiator_height_mm": 7.27144,
                    "fan_angle_deg": 81.25,
                    "resonant_path_mm": 19.093007,
                }
            )
            best_result = handoffs / "antenna_design_result_20260618_075409.yaml"
            current_result = handoffs / "antenna_design_result_20260618_081630.yaml"
            best_known = {
                "params": best_params,
                "metrics": {
                    "source": "hfss_export_touchstone",
                    "estimated_resonance_ghz": 2.5,
                    "s11_db": -3.3332,
                    "bandwidth_ghz": 0.0,
                },
                "result_file": str(best_result),
            }
            best_result.write_text(
                yaml_io.dumps(
                    {
                        "requirements": requirements,
                        "result_file": str(best_result),
                        "best_iteration": {
                            "params": best_params,
                            "metrics": best_known["metrics"],
                            "status": "hfss_revision_required",
                        },
                    }
                ),
                encoding="utf-8",
            )
            current_result.write_text(
                yaml_io.dumps(
                    {
                        "requirements": requirements,
                        "result_file": str(current_result),
                        "best_iteration": {
                            "params": current_params,
                            "metrics": {
                                "source": "hfss_export_touchstone",
                                "estimated_resonance_ghz": 2.5,
                                "s11_db": -3.3299,
                                "bandwidth_ghz": 0.0,
                            },
                            "status": "hfss_revision_required",
                        },
                    }
                ),
                encoding="utf-8",
            )
            runtime.joinpath("antenna_design_state.yaml").write_text(
                yaml_io.dumps(
                    {
                        "status": "hfss_revision_required",
                        "result_file": str(current_result),
                        "best_iteration": {
                            "params": current_params,
                            "metrics": {
                                "source": "hfss_export_touchstone",
                                "estimated_resonance_ghz": 2.5,
                                "s11_db": -3.3299,
                                "bandwidth_ghz": 0.0,
                            },
                        },
                        "hfss_best_known": best_known,
                        "hfss_revision_plan": {
                            "revision_basis": "best_known_regression_recovery",
                            "next_params": planned_next,
                        },
                        "hfss_metric_delta": {
                            "deltas": {
                                "s11_db": {
                                    "previous": -3.3332,
                                    "current": -3.3299,
                                    "delta": 0.0033,
                                    "unit": "dB",
                                    "trend": "regressed",
                                }
                            }
                        },
                        "revision_source": {
                            "seed_source": "best_known_momentum",
                            "best_known": best_known,
                            "previous_result_file": str(best_result),
                            "previous_metrics": best_known["metrics"],
                        },
                    }
                ),
                encoding="utf-8",
            )

            revision_seed = load_latest_revision_seed(root)

            self.assertTrue(revision_seed["success"])
            self.assertEqual(revision_seed["seed_source"], "trial_history_coordinate_search")
            self.assertGreaterEqual(len(revision_seed["trial_history"]), 2)
            self.assertNotEqual(revision_seed["params"]["feed_gap_mm"], current_params["feed_gap_mm"])
            self.assertNotEqual(revision_seed["params"]["feed_gap_mm"], planned_next["feed_gap_mm"])
            self.assertIn("coordinate-search", revision_seed["reason"])

    def test_latest_revision_seed_continues_improved_coordinate_direction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".metaclaw" / "runtime"
            handoffs = root / ".metaclaw" / "handoffs"
            runtime.mkdir(parents=True)
            handoffs.mkdir(parents=True)
            requirements = parse_antenna_requirements("I want a wifi antenna that looks like a fan and is 3D")
            prior_best_params = {
                "frequency_ghz": 2.45,
                "wavelength0_mm": 122.364269,
                "effective_eps_r": 2.7,
                "guided_wavelength_mm": 74.468522,
                "target_resonant_path_mm": 18.617131,
                "board_length_mm": 50.0,
                "board_width_mm": 20.0,
                "substrate_thickness_mm": 1.6,
                "feed_gap_mm": 0.478579,
                "trace_width_mm": 1.028765,
                "ground_clearance_mm": 4.317854,
                "matching_stub_length_mm": 4.077492,
                "shorting_pin_diameter_mm": 0.6,
                "radiator_height_mm": 7.094088,
                "fan_radius_mm": 17.686274,
                "fan_angle_deg": 78.75,
                "fan_rib_count": 5.0,
                "outer_arc_width_mm": 1.0,
                "resonant_path_mm": 18.900148,
            }
            current_params = dict(prior_best_params)
            current_params["trace_width_mm"] = 1.053765
            prior_best_metrics = {
                "source": "hfss_export_touchstone",
                "estimated_resonance_ghz": 2.5,
                "s11_db": -3.3332,
                "bandwidth_ghz": 0.0,
            }
            current_metrics = {
                "source": "hfss_export_touchstone",
                "estimated_resonance_ghz": 2.5,
                "s11_db": -3.3353,
                "bandwidth_ghz": 0.0,
            }
            previous_result = handoffs / "antenna_design_result_20260618_085029.yaml"
            current_result = handoffs / "antenna_design_result_20260618_085438.yaml"
            previous_result.write_text(
                yaml_io.dumps(
                    {
                        "requirements": requirements,
                        "result_file": str(previous_result),
                        "best_iteration": {
                            "params": prior_best_params,
                            "metrics": prior_best_metrics,
                            "status": "hfss_revision_required",
                        },
                    }
                ),
                encoding="utf-8",
            )
            current_result.write_text(
                yaml_io.dumps(
                    {
                        "requirements": requirements,
                        "result_file": str(current_result),
                        "best_iteration": {
                            "params": current_params,
                            "metrics": current_metrics,
                            "status": "hfss_revision_required",
                        },
                    }
                ),
                encoding="utf-8",
            )
            runtime.joinpath("antenna_design_state.yaml").write_text(
                yaml_io.dumps(
                    {
                        "status": "hfss_revision_required",
                        "result_file": str(current_result),
                        "best_iteration": {"params": current_params, "metrics": current_metrics},
                        "hfss_best_known": {
                            "params": current_params,
                            "metrics": current_metrics,
                            "result_file": str(current_result),
                        },
                        "hfss_revision_plan": {
                            "next_params": {
                                "feed_gap_mm": 0.42115,
                                "trace_width_mm": 1.138066,
                                "ground_clearance_mm": 6.0,
                            }
                        },
                        "hfss_metric_delta": {
                            "deltas": {
                                "s11_db": {
                                    "previous": -3.3332,
                                    "current": -3.3353,
                                    "delta": -0.0021,
                                    "unit": "dB",
                                    "trend": "improved",
                                }
                            }
                        },
                        "revision_source": {
                            "seed_source": "trial_history_coordinate_search",
                            "previous_result_file": str(previous_result),
                            "previous_metrics": prior_best_metrics,
                            "best_known": {
                                "params": prior_best_params,
                                "metrics": prior_best_metrics,
                                "result_file": str(previous_result),
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            revision_seed = load_latest_revision_seed(root)

            self.assertTrue(revision_seed["success"])
            self.assertEqual(revision_seed["seed_source"], "trial_history_coordinate_momentum")
            self.assertEqual(revision_seed["params"]["feed_gap_mm"], current_params["feed_gap_mm"])
            self.assertGreater(revision_seed["params"]["trace_width_mm"], current_params["trace_width_mm"])
            self.assertIn("continues the same", revision_seed["reason"])

    def test_latest_revision_seed_reports_stalled_coordinate_axis_after_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".metaclaw" / "runtime"
            handoffs = root / ".metaclaw" / "handoffs"
            runtime.mkdir(parents=True)
            handoffs.mkdir(parents=True)
            requirements = parse_antenna_requirements("I want a wifi antenna that looks like a fan and is 3D")
            best_params = derive_seed_parameters(requirements)
            best_params.update(
                {
                    "feed_gap_mm": 0.478579,
                    "trace_width_mm": 1.103765,
                    "ground_clearance_mm": 4.317854,
                    "matching_stub_length_mm": 4.077492,
                    "radiator_height_mm": 7.094088,
                    "fan_angle_deg": 78.75,
                    "resonant_path_mm": 18.900148,
                }
            )
            current_params = dict(best_params)
            current_params["trace_width_mm"] = 1.128765
            best_metrics = {
                "source": "hfss_export_touchstone",
                "estimated_resonance_ghz": 2.5,
                "s11_db": -3.5445,
                "bandwidth_ghz": 0.0,
            }
            current_metrics = {
                "source": "hfss_export_touchstone",
                "estimated_resonance_ghz": 2.5,
                "s11_db": -3.4483,
                "bandwidth_ghz": 0.0,
            }
            previous_result = handoffs / "antenna_design_result_20260618_092000.yaml"
            current_result = handoffs / "antenna_design_result_20260618_094722.yaml"
            best_known = {"params": best_params, "metrics": best_metrics, "result_file": str(previous_result)}
            revision_source = {
                "seed_source": "trial_history_coordinate_momentum",
                "previous_result_file": str(previous_result),
                "previous_metrics": best_metrics,
                "previous_params": best_params,
                "best_known": best_known,
            }
            previous_result.write_text(
                yaml_io.dumps(
                    {
                        "requirements": requirements,
                        "result_file": str(previous_result),
                        "best_iteration": {
                            "params": best_params,
                            "metrics": best_metrics,
                            "status": "hfss_revision_required",
                        },
                    }
                ),
                encoding="utf-8",
            )
            current_result.write_text(
                yaml_io.dumps(
                    {
                        "requirements": requirements,
                        "result_file": str(current_result),
                        "best_iteration": {
                            "params": current_params,
                            "metrics": current_metrics,
                            "status": "hfss_revision_required",
                        },
                        "revision_source": revision_source,
                    }
                ),
                encoding="utf-8",
            )
            runtime.joinpath("antenna_design_state.yaml").write_text(
                yaml_io.dumps(
                    {
                        "status": "hfss_revision_required",
                        "result_file": str(current_result),
                        "best_iteration": {"params": current_params, "metrics": current_metrics},
                        "hfss_best_known": best_known,
                        "hfss_revision_plan": {
                            "revision_basis": "best_known_regression_recovery",
                            "next_params": {"trace_width_mm": 1.16, "feed_gap_mm": 0.42},
                        },
                        "hfss_metric_delta": {
                            "deltas": {
                                "s11_db": {
                                    "previous": -3.5445,
                                    "current": -3.4483,
                                    "delta": 0.0962,
                                    "unit": "dB",
                                    "trend": "regressed",
                                }
                            }
                        },
                        "revision_source": revision_source,
                    }
                ),
                encoding="utf-8",
            )

            revision_seed = load_latest_revision_seed(root)

            self.assertTrue(revision_seed["success"])
            self.assertEqual(revision_seed["seed_source"], "trial_history_coordinate_search")
            self.assertEqual(revision_seed["stalled_axis"], "trace_width_mm")
            self.assertEqual(revision_seed["stalled_axis_outcome"]["outcome"], "regressed")
            current_trials = [
                trial for trial in revision_seed["trial_history"]
                if trial.get("result_file") == str(current_result)
            ]
            self.assertTrue(current_trials)
            self.assertEqual(current_trials[-1]["axis_outcome"]["primary_axis"], "trace_width_mm")

    def test_latest_revision_seed_does_not_continue_coordinate_momentum_on_tied_best(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".metaclaw" / "runtime"
            handoffs = root / ".metaclaw" / "handoffs"
            runtime.mkdir(parents=True)
            handoffs.mkdir(parents=True)
            requirements = parse_antenna_requirements("I want a wifi antenna that looks like a fan and is 3D")
            best_params = derive_seed_parameters(requirements)
            best_params.update(
                {
                    "feed_gap_mm": 0.478579,
                    "trace_width_mm": 1.103765,
                    "ground_clearance_mm": 4.317854,
                    "matching_stub_length_mm": 4.077492,
                    "radiator_height_mm": 7.094088,
                    "fan_angle_deg": 78.75,
                    "resonant_path_mm": 18.900148,
                }
            )
            current_params = dict(best_params)
            current_params["feed_gap_mm"] = 0.466579
            best_metrics = {
                "source": "hfss_export_touchstone",
                "estimated_resonance_ghz": 2.5,
                "s11_db": -3.5445,
                "bandwidth_ghz": 0.0,
            }
            regressed_metrics = {
                "source": "hfss_export_touchstone",
                "estimated_resonance_ghz": 2.5,
                "s11_db": -3.4483,
                "bandwidth_ghz": 0.0,
            }
            previous_result = handoffs / "antenna_design_result_20260618_094722.yaml"
            current_result = handoffs / "antenna_design_result_20260618_101814.yaml"
            best_known = {"params": best_params, "metrics": best_metrics, "result_file": "best.yaml"}
            previous_result.write_text(
                yaml_io.dumps(
                    {
                        "requirements": requirements,
                        "result_file": str(previous_result),
                        "best_iteration": {
                            "params": dict(best_params, trace_width_mm=1.128765),
                            "metrics": regressed_metrics,
                            "status": "hfss_revision_required",
                        },
                    }
                ),
                encoding="utf-8",
            )
            current_result.write_text(
                yaml_io.dumps(
                    {
                        "requirements": requirements,
                        "result_file": str(current_result),
                        "best_iteration": {
                            "params": current_params,
                            "metrics": best_metrics,
                            "status": "hfss_revision_required",
                        },
                    }
                ),
                encoding="utf-8",
            )
            runtime.joinpath("antenna_design_state.yaml").write_text(
                yaml_io.dumps(
                    {
                        "status": "hfss_revision_required",
                        "result_file": str(current_result),
                        "best_iteration": {"params": current_params, "metrics": best_metrics},
                        "hfss_best_known": best_known,
                        "hfss_revision_plan": {
                            "next_params": {
                                "feed_gap_mm": 0.454579,
                                "trace_width_mm": 1.103765,
                                "ground_clearance_mm": 4.317854,
                            }
                        },
                        "hfss_metric_delta": {
                            "deltas": {
                                "s11_db": {
                                    "previous": -3.4483,
                                    "current": -3.5445,
                                    "delta": -0.0962,
                                    "unit": "dB",
                                    "trend": "improved",
                                }
                            }
                        },
                        "revision_source": {
                            "seed_source": "trial_history_coordinate_search",
                            "previous_result_file": str(previous_result),
                            "previous_metrics": regressed_metrics,
                            "best_known": best_known,
                        },
                    }
                ),
                encoding="utf-8",
            )

            revision_seed = load_latest_revision_seed(root)

            self.assertTrue(revision_seed["success"])
            self.assertEqual(revision_seed["seed_source"], "trial_history_coordinate_search")
            self.assertNotEqual(revision_seed["params"]["feed_gap_mm"], 0.454579)
            self.assertIn("tied the best-known", revision_seed["reason"])

    def test_trial_history_is_persisted_from_revision_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requirements = parse_antenna_requirements("I want a wifi antenna that looks like a fan and is 3D")
            params = derive_seed_parameters(requirements)
            trial = {
                "params": {key: params[key] for key in ("feed_gap_mm", "trace_width_mm", "ground_clearance_mm")},
                "all_params": params,
                "metrics": {
                    "source": "hfss_export_touchstone",
                    "estimated_resonance_ghz": 2.5,
                    "s11_db": -3.2,
                    "bandwidth_ghz": 0.0,
                },
                "status": "hfss_revision_required",
                "result_file": "previous_result.yaml",
            }

            result = run_antenna_design_loop(
                "I want a wifi antenna that looks like a fan and is 3D",
                max_iterations=1,
                output_root=root,
                initial_params=params,
                revision_source={"success": True, "params": params, "trial_history": [trial]},
            )

            state_payload = yaml_io.loads(Path(result["state_file"]).read_text(encoding="utf-8"))
            self.assertEqual(len(result["hfss_trial_history"]), 1)
            self.assertEqual(len(state_payload["hfss_trial_history"]), 1)
            self.assertEqual(state_payload["hfss_trial_history"][0]["s11_db"], -3.2)

    def test_hfss_export_parser_reads_csv_and_touchstone_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_file = root / "S11_dB.csv"
            csv_file.write_text(
                "Freq [GHz],dB(S(Port1,Port1)) []\n"
                "2.40,-8.1\n"
                "2.44,-14.5\n"
                "2.45,-21.2\n"
                "2.48,-12.0\n"
                "2.50,-7.5\n",
                encoding="utf-8",
            )
            touchstone = root / "antenna.s1p"
            touchstone.write_text(
                "# GHZ S DB R 50\n"
                "2.40 -8.0 0\n"
                "2.45 -18.0 10\n"
                "2.50 -9.0 0\n",
                encoding="utf-8",
            )
            derived_csv = root / "S11_from_touchstone.csv"
            derived_csv.write_text(
                "frequency_ghz,s11_db,s11_angle_deg,source_touchstone\n"
                "2.400,-0.20,41.0,antenna_design_hfss_20260618_1.s1p\n"
                "2.450,-0.30,39.0,antenna_design_hfss_20260618_1.s1p\n",
                encoding="utf-8",
            )
            readback = root / "metaclaw_hfss_readback.yaml"
            readback.write_text(yaml_io.dumps({"exported_files": [str(csv_file), str(touchstone)]}), encoding="utf-8")

            csv_metrics = parse_hfss_csv_metrics(csv_file)
            derived_metrics = parse_hfss_csv_metrics(derived_csv)
            touchstone_metrics = parse_touchstone_metrics(touchstone)
            combined = parse_hfss_export_metrics(
                {"exported_files": [str(csv_file), str(touchstone)], "readback_file": str(readback)}
            )

            self.assertTrue(csv_metrics["success"])
            self.assertEqual(csv_metrics["row_count"], 5)
            self.assertEqual(csv_metrics["metrics"]["estimated_resonance_ghz"], 2.45)
            self.assertEqual(csv_metrics["metrics"]["s11_db"], -21.2)
            self.assertGreater(csv_metrics["metrics"]["bandwidth_ghz"], 0.0)
            self.assertTrue(derived_metrics["success"])
            self.assertEqual(derived_metrics["row_count"], 2)
            self.assertEqual(derived_metrics["metrics"]["s11_db"], -0.3)
            self.assertTrue(touchstone_metrics["success"])
            self.assertTrue(combined["success"])
            self.assertEqual(combined["metrics"]["source"], "hfss_export_csv")
            self.assertEqual(combined["metrics"]["s11_db"], -21.2)

    @unittest.skipUnless(
        os.environ.get("METACLAW_RUN_HFSS_INTEGRATION") == "1",
        "Set METACLAW_RUN_HFSS_INTEGRATION=1 to launch real HFSS/PyAEDT.",
    )
    def test_run_hfss_executes_real_pyaedt_project_setup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = run_antenna_design_loop(
                "Design a compact 2.4 GHz Wi-Fi antenna",
                max_iterations=1,
                run_hfss=True,
                hfss_available=True,
                output_root=Path(tmp),
            )

            self.assertEqual(result["status"], "hfss_project_prepared")
            self.assertTrue(result["pyaedt_script_validation"]["success"])
            self.assertTrue(result["hfss_execution_result"]["success"])
            self.assertTrue(result["hfss_execution_result"]["readback"]["project_saved"])
            self.assertIn("solve/readback", result["message"])
            hfss_trace = [item for item in result["workflow_trace"] if item["step"] == "hfss_execution"]
            self.assertTrue(hfss_trace)
            self.assertEqual(hfss_trace[-1]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
