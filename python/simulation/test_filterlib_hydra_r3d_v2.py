from __future__ import annotations

import copy
import json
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
from filterlib.hydra_r3d import NODE_LABELS, canonical_sha256
from filterlib.hydra_r3d_v2 import (
    HydraR3DV2Parameters,
    generate_hydra_r3d_v2_design,
    hydra_r3d_v2_simir,
    hydra_r3d_v2_stage,
    rectangular_waveguide_cutoff_hz,
    validate_hydra_r3d_v2_construction,
)
from simir.validate import validate_simir


REPO_ROOT = Path(__file__).resolve().parents[2]


class HydraR3DV2ConstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.design = generate_hydra_r3d_v2_design()
        cls.validation = validate_hydra_r3d_v2_construction(cls.design)
        cls.simir = hydra_r3d_v2_simir(cls.design)

    def test_generation_is_deterministic_and_hash_bound(self):
        second = generate_hydra_r3d_v2_design()
        self.assertEqual(second.to_dict(), self.design.to_dict())
        self.assertEqual(second.geometry_sha256, self.design.geometry_sha256)
        self.assertEqual(second.artifact_id, self.design.artifact_id)
        self.assertEqual(canonical_sha256(hydra_r3d_v2_simir(second)), canonical_sha256(self.simir))
        self.assertTrue(self.validation["passed"], self.validation["blockers"])
        self.assertEqual(self.validation["geometry_sha256"], self.design.geometry_sha256)
        self.assertEqual(len(self.validation["validation_sha256"]), 64)

    def test_wr90_ports_lanes_and_matching_bridges_are_single_mode(self):
        contract = self.design.physical_spec["mode_contract"]
        for region in ("port_wr90", "reduced_height_lanes", "matching_bridges_nominal"):
            with self.subTest(region=region):
                item = contract[region]
                self.assertTrue(item["single_mode_over_band"])
                self.assertLess(item["te10_cutoff_hz"], 8.5e9)
                self.assertGreater(item["next_mode_cutoff_hz"], 11.8e9)
        self.assertTrue(contract["matching_bridge_bounds_all_single_mode"])
        self.assertAlmostEqual(
            rectangular_waveguide_cutoff_hz(22.86, 10.16, 1, 0),
            6.557140376202998e9,
            delta=1.0,
        )
        self.assertAlmostEqual(
            rectangular_waveguide_cutoff_hz(22.86, 10.16, 2, 0),
            13.114280752405996e9,
            delta=1.0,
        )

    def test_no_common_overmoded_plenum_and_exact_two_port_mapping(self):
        roles = {item.role for item in self.design.boxes}
        self.assertFalse(any("plenum" in role or "manifold" in role for role in roles))
        self.assertNotIn("one_to_three_divider", roles)
        self.assertNotIn("three_to_one_recombiner", roles)
        self.assertEqual(self.design.physical_spec["ports"]["requested_modes_each"], 1)
        self.assertEqual(self.design.physical_spec["ports"]["touchstone_port_count"], 2)
        self.assertFalse(self.design.physical_spec["ports"]["renormalize"])
        self.assertEqual(self.design.physical_spec["ports"]["characteristic_impedance"], "Zpi")
        checks = {item["id"]: item for item in self.validation["checks"]}
        self.assertTrue(checks["port_sheets_match_only_wr90_end_faces"]["passed"])
        self.assertTrue(checks["no_overmoded_common_plenum"]["passed"])

    def test_topology_connectivity_and_all_twelve_bindings_pass(self):
        checks = {item["id"]: item for item in self.validation["checks"]}
        self.assertTrue(checks["all_and_only_intended_contacts_exist"]["passed"])
        self.assertTrue(checks["air_network_connected"]["passed"])
        self.assertTrue(checks["every_circuit_edge_has_one_uncalibrated_binding"]["passed"])
        self.assertEqual(len(self.design.boxes), 30)
        self.assertEqual(len(self.design.coupling_bindings), 12)
        matrix = np.asarray(self.design.circuit_matrix, dtype=float)
        active = {
            tuple(sorted((NODE_LABELS[i], NODE_LABELS[j])))
            for i in range(8)
            for j in range(i + 1, 8)
            if abs(float(matrix[i, j])) > 1.0e-10
        }
        bound = {tuple(sorted(item["circuit_edge"])) for item in self.design.coupling_bindings}
        self.assertEqual(bound, active)

    def test_sidecar_is_below_cutoff_avoids_b_and_requires_no_pole_coupon(self):
        sidecar = self.design.physical_spec["mode_contract"]["sidecar"]
        self.assertGreater(sidecar["first_mode_cutoff_hz"], 14.75e9)
        self.assertTrue(sidecar["below_cutoff_gate_passed"])
        self.assertTrue(sidecar["loaded_resonant_tunneling_still_requires_coupon"])
        self.assertGreaterEqual(sidecar["minimum_end_and_tap_ligament_mm"], 0.8)
        checks = {item["id"]: item for item in self.validation["checks"]}
        self.assertTrue(checks["ay_cy_sidecar_avoids_b_and_feeds"]["passed"])
        contacts = checks["ay_cy_sidecar_avoids_b_and_feeds"]["evidence"]["contacts"]
        self.assertFalse(any("air_b" in endpoint for pair in contacts for endpoint in pair))
        gate = self.design.physical_spec["calibration_plan"]["sidecar_specific_gate"]
        self.assertEqual(gate["unmodeled_loaded_poles_in_band"], 0)
        self.assertTrue(gate["signed_Ay_Cy_k_extracted"])

    def test_cavity_seed_spectrum_has_no_isolated_spurious_mode_in_sweep(self):
        cavities = self.design.physical_spec["mode_contract"]["cavities"]
        self.assertEqual(len(cavities), 6)
        for cavity in cavities:
            with self.subTest(mode=cavity["mode"]):
                spectrum = cavity["spectrum"]
                self.assertTrue(spectrum["next_seed_above_verification_band"])
                self.assertGreater(spectrum["next_seed_frequency_hz"], 11.8e9)
                self.assertEqual(spectrum["analytic_scope"], "isolated_sharp_wall_empty_cavity_only")

    def test_long_lanes_and_gauge_gate_cover_junction_phase_memory(self):
        decay = self.design.physical_spec["mode_contract"]["lane_te20_evanescent_decay"]
        self.assertGreaterEqual(decay["straight_length_mm"], 38.5)
        self.assertLessEqual(decay["amplitude_decay_db"], -40.0)
        gauge = self.design.physical_spec["calibration_plan"]["output_phase_gauge_compatibility_gate"]
        self.assertLessEqual(gauge["maximum_branch_phase_residual_deg"], 3.0)
        self.assertTrue(gauge["cycle_parity_must_match"])
        self.assertIn("reject", gauge["failure_action"])
        pair = self.design.physical_spec["calibration_plan"]["pair_coupon_requirements"]
        self.assertEqual(pair["abs_k_error_rule"], "max(0.0005, 0.03*abs(target_k))")
        self.assertTrue(all(value >= 0.0005 for value in pair["per_edge_abs_k_error_max"].values()))
        self.assertEqual(
            self.design.physical_spec["calibration_plan"]["external_q_coupon_requirements"]["relative_qe_error_max"],
            0.05,
        )

    def test_parameter_bounds_reject_out_of_family_geometry(self):
        for name, (minimum, maximum) in HydraR3DV2Parameters.BOUNDS.items():
            with self.subTest(parameter=name, side="low"):
                values = {name: minimum - 0.001}
                with self.assertRaisesRegex(ValueError, name):
                    HydraR3DV2Parameters(**values)
            with self.subTest(parameter=name, side="high"):
                values = {name: maximum + 0.001}
                with self.assertRaisesRegex(ValueError, name):
                    HydraR3DV2Parameters(**values)

    def test_mutation_fails_integrity_and_construction(self):
        mutated = copy.deepcopy(self.design)
        mutated.physical_spec["ports"]["requested_modes_each"] = 3
        with self.assertRaisesRegex(ValueError, "mutated after construction"):
            mutated.validate_integrity()
        result = validate_hydra_r3d_v2_construction(mutated)
        self.assertFalse(result["passed"])
        self.assertIn("design_creation_integrity_recomputes", result["blockers"])


class HydraR3DV2SimIRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.design = generate_hydra_r3d_v2_design()
        cls.simir = hydra_r3d_v2_simir(cls.design)

    def test_schema_semantics_adapter_and_material_contract(self):
        self.assertEqual(validate_simir(self.simir), [])
        assessment = HfssPyaedtAdapter().assess(self.simir)
        self.assertTrue(assessment.compatible)
        self.assertFalse(any(item.severity == AdapterLossSeverity.ERROR for item in assessment.losses))
        self.assertEqual(len(self.simir["materials"]), 1)
        vacuum = self.simir["materials"][0]
        self.assertEqual(vacuum["id"], "vacuum")
        self.assertEqual(vacuum["backend_names"]["hfss"], "vacuum")
        volume_nodes = [node for node in self.simir["nodes"] if node["geometry"]["kind"] == "box"]
        self.assertTrue(volume_nodes)
        self.assertTrue(all(node["material_slots"] == [{"slot": "bulk", "material_id": "vacuum"}] for node in volume_nodes))
        boundary = self.simir["boundaries"]
        self.assertEqual(boundary, [{"id": "hydra_v2_pec_walls", "kind": "pec", "target": "air_input_lead", "properties": {"selection": "exterior_faces_except_ports", "exclude_nodes": ["port_sheet_p1", "port_sheet_p2"]}}])

    def test_exact_one_mode_ports_produce_s2p_export_plan(self):
        self.assertEqual(len(self.simir["excitations"]), 2)
        for excitation in self.simir["excitations"]:
            waveform = excitation["waveform"]
            self.assertEqual(waveform["modes"], 1)
            self.assertEqual(waveform["characteristic_impedance"], "Zpi")
            self.assertFalse(waveform["renormalize"])
            self.assertEqual(waveform["deembed_distance"], {"value": 0.0, "unit": "mm"})
        assessment = HfssPyaedtAdapter().assess(self.simir)
        wave_port_infos = [item for item in assessment.losses if item.code == "hfss_wave_port_auto_sheet"]
        self.assertEqual(len(wave_port_infos), 2)
        with tempfile.TemporaryDirectory(prefix="hydra-v2-translate-", dir=REPO_ROOT / "tmp") as root:
            translation = HfssPyaedtAdapter().translate(self.simir, Path(root) / "translation")
            self.assertTrue(translation.success)
            plan = translation.backend_payload["output_exports"]
            touchstone = [item for item in plan if item["kind"] == "sparameter_touchstone"]
            self.assertEqual(len(touchstone), 5)
            self.assertTrue(all(item["port_count"] == 2 and item["file_extension"] == ".s2p" for item in touchstone))

    def test_wide_and_four_notch_sweeps_are_discrete_and_bound(self):
        study = self.simir["studies"][0]
        sweeps = study["sweeps"]
        self.assertEqual([item["name"] for item in sweeps], ["HydraWide", "HydraNotch1", "HydraNotch2", "HydraNotch3", "HydraNotch4"])
        self.assertTrue(all(item["sweep_type"] == "Discrete" for item in sweeps))
        self.assertEqual(sweeps[0]["points"], 661)
        targets = self.design.circuit_spec["tx_zero_frequencies_hz"]
        for sweep, target in zip(sweeps[1:], targets):
            self.assertEqual(sweep["points"], 201)
            self.assertAlmostEqual(sweep["start"]["value"] * 1.0e9, target - 50.0e6, delta=1.0e-4)
            self.assertAlmostEqual(sweep["stop"]["value"] * 1.0e9, target + 50.0e6, delta=1.0e-4)

    def test_mesh_policy_is_explicit_but_launch_remains_fail_closed(self):
        study = self.simir["studies"][0]
        evidence = study["solver_hints"]["evidence_policy"]
        self.assertEqual(evidence["local_mesh_policy_id"], "hydra-r3d-v2-preunion-feature-mesh-v1")
        self.assertTrue(evidence["current_adapter_applies_setup_policy"])
        self.assertEqual(evidence["final_sweep_type"], "Discrete")
        self.assertIsNone(evidence["maximum_elements"])
        refinements = study["mesh"]["local_refinements"]
        self.assertGreaterEqual(len(refinements), 10)
        self.assertTrue(all(item["maximum_elements"] is None for item in refinements))
        feature_refinements = [item for item in refinements if item.get("requires_pre_union_named_selection")]
        self.assertTrue(feature_refinements)
        admission = self.simir["metadata"]["execution_admission"]
        self.assertTrue(admission["hfss_launch_admitted"])
        self.assertEqual(admission["state"], "diagnostic_only")
        self.assertFalse(admission["scientific_promotion_admitted"])
        self.assertGreaterEqual(len(admission["diagnostic_execution_requirements"]), 5)
        self.assertGreaterEqual(len(admission["scientific_promotion_blockers"]), 3)

    def test_all_cross_artifact_hash_bindings_recompute(self):
        bindings = self.simir["metadata"]["bindings"]
        construction = validate_hydra_r3d_v2_construction(self.design)
        self.assertEqual(bindings["artifact_id"], self.design.artifact_id)
        self.assertEqual(bindings["geometry_sha256"], self.design.geometry_sha256)
        self.assertEqual(bindings["construction_validation_sha256"], construction["validation_sha256"])
        self.assertEqual(bindings["calibration_plan_sha256"], canonical_sha256(self.design.physical_spec["calibration_plan"]))
        self.assertEqual(bindings["solver_parameter_sha256"], canonical_sha256(self.design.physical_spec["solver_parameters"]))
        self.assertEqual(bindings["analytic_mode_contract_sha256"], canonical_sha256(self.design.physical_spec["mode_contract"]))
        stage = hydra_r3d_v2_stage(self.design)
        self.assertEqual(stage["stage"], "construction_validated")
        self.assertEqual(stage["hfss"], "not_run")
        self.assertFalse(stage["electromagnetic_performance_validated"])

    def test_serialized_simir_is_finite_and_byte_deterministic(self):
        first = json.dumps(self.simir, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        second = json.dumps(hydra_r3d_v2_simir(generate_hydra_r3d_v2_design()), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.assertEqual(second, first)

    def test_diagnostic_profile_is_fast_explicit_and_cannot_be_promoted(self):
        diagnostic = hydra_r3d_v2_simir(self.design, profile="diagnostic")
        self.assertEqual(validate_simir(diagnostic), [])
        assessment = HfssPyaedtAdapter().assess(diagnostic)
        self.assertTrue(assessment.compatible)
        self.assertFalse(any(item.severity == AdapterLossSeverity.ERROR for item in assessment.losses))

        production_sweeps = self.simir["studies"][0]["sweeps"]
        diagnostic_study = diagnostic["studies"][0]
        self.assertEqual(len(production_sweeps), 5)
        self.assertEqual(production_sweeps[0]["points"], 661)
        self.assertEqual([item["points"] for item in production_sweeps[1:]], [201] * 4)
        self.assertEqual(
            diagnostic_study["sweeps"],
            [
                {
                    "name": "HydraDiagnosticCoarse",
                    "type": "linear_count",
                    "sweep_type": "Interpolating",
                    "start": {"value": 8.5, "unit": "GHz"},
                    "stop": {"value": 11.8, "unit": "GHz"},
                    "points": 101,
                    "save_fields": False,
                    "save_rad_fields": False,
                }
            ],
        )
        self.assertFalse(any("Notch" in item["name"] for item in diagnostic_study["sweeps"]))
        admission = diagnostic["metadata"]["execution_admission"]
        self.assertEqual(admission["state"], "diagnostic_only")
        self.assertFalse(admission["scientific_promotion_admitted"])
        self.assertFalse(admission["diagnostic_profile"]["scientific_promotion_eligible"])
        self.assertEqual(
            diagnostic["metadata"]["bindings"]["production_simir_sha256"],
            canonical_sha256(self.simir),
        )
        evidence = diagnostic_study["solver_hints"]["evidence_policy"]
        self.assertTrue(evidence["non_promoting"])
        self.assertFalse(evidence["notch_verification_enabled"])
        self.assertFalse(evidence["all_sweeps_discrete"])
        self.assertFalse(evidence["production_mesh_policy_satisfied"])
        self.assertEqual(evidence["final_sweep_type"], "Interpolating")
        production_refinements = self.simir["studies"][0]["mesh"]["local_refinements"]
        diagnostic_refinements = diagnostic_study["mesh"]["local_refinements"]
        for production, coarse in zip(production_refinements, diagnostic_refinements):
            self.assertAlmostEqual(
                coarse["max_length"]["value"],
                2.0 * production["max_length"]["value"],
            )
        with self.assertRaisesRegex(ValueError, "production.*diagnostic"):
            hydra_r3d_v2_simir(self.design, profile="fast")


if __name__ == "__main__":
    unittest.main()
