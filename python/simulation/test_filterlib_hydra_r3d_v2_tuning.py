from __future__ import annotations

import copy
import unittest

from python.simulation.filterlib.artifact_io import ENCODING

from python.simulation.filterlib.hydra_r3d import canonical_sha256
from python.simulation.filterlib.hydra_r3d_v2 import generate_hydra_r3d_v2_design
from python.simulation.filterlib.hydra_r3d_v2_coupons import (
    ANALYSIS_SCHEMA,
    generate_hydra_r3d_v2_coupon_campaign,
)
from python.simulation.filterlib.hydra_r3d_v2_tuning import (
    COUPON_CAMPAIGN_ANALYSIS_SCHEMA,
    HISTORY_ENTRY_SCHEMA,
    HydraTuningDataRequired,
    HydraTuningEvidenceError,
    bind_coupon_campaign_sample,
    build_hydra_tuning_variable_catalog,
    create_hydra_tuning_state,
    create_synthetic_diagnostic_sample,
    create_tuning_history,
    fit_monotonic_inverse,
    propose_hydra_r3d_v2_tuning,
    record_tuning_outcome,
    update_trust_region_radius,
    validate_coupon_campaign_sample,
    validate_hydra_tuning_state,
)


def _seal(payload: dict, field: str) -> dict:
    result = copy.deepcopy(payload)
    result["encoding"] = ENCODING
    result[field] = canonical_sha256(result)
    return result


def _synthetic_coupon_analysis(
    *,
    cavity_error_hz: float = 0.0,
    bad_qe_coupon: str | None = None,
    all_numeric_pass: bool = True,
) -> dict:
    design = generate_hydra_r3d_v2_design()
    campaign = generate_hydra_r3d_v2_coupon_campaign(design)
    case_results: dict[str, dict] = {}
    for case in campaign.cases:
        target = case.definition["target_contract"]
        if case.family == "isolated_cavity":
            target_frequency = float(target["target_frequency_hz"])
            error = cavity_error_hz if case.targets[0] == "Ax" else 0.0
            metrics = {
                "target_frequency_hz": target_frequency,
                "measured_frequency_hz": target_frequency + error,
                "frequency_error_hz": error,
                "frequency_abs_error_hz_max": 5.0e6,
                "fit_complex_residual": 1.0e-6,
                "unmodeled_in_band_pole_count": 0,
            }
            numeric = abs(error) <= 5.0e6
        elif case.family == "resonator_pair_signed_k":
            target_k = float(target["target_signed_physical_k"])
            metrics = {
                "circuit_edge": list(target["circuit_edge"]),
                "target_signed_physical_k": target_k,
                "measured_signed_physical_k": target_k,
                "fit_complex_residual": 1.0e-6,
                "unmodeled_in_band_pole_count": 0,
            }
            if bool(target.get("sidecar_pair")):
                metrics["sidecar_loaded_pole_audit"] = {
                    "unmodeled_in_band_pole_count": 0
                }
            numeric = True
        elif case.family == "external_q_end_to_end":
            target_qe = float(target["target_qe"])
            measured = target_qe * (1.20 if case.coupon_id == bad_qe_coupon else 1.0)
            metrics = {
                "circuit_edge": list(target["circuit_edge"]),
                "target_qe": target_qe,
                "measured_qe": measured,
                "fit_complex_residual": 1.0e-6,
                "unmodeled_in_band_pole_count": 0,
            }
            numeric = case.coupon_id != bad_qe_coupon
        else:
            side = case.targets[0]
            values = {}
            for path in ("A", "B", "C"):
                qe_case = campaign.case_by_id(
                    f"coupon_qe_{'source' if side == 'input' else 'load'}_{path.lower()}"
                )
                qe = float(qe_case.definition["target_contract"]["target_qe"])
                magnitude = 1.0 / (qe**0.5)
                values[path] = [-magnitude, 0.0] if side == "input" else [magnitude, 0.0]
            metrics = {
                "complex_branch_map": values,
                "fit_complex_residual": 1.0e-6,
                "unmodeled_in_band_pole_count": 0,
            }
            numeric = True
        if not all_numeric_pass and cavity_error_hz == 0.0 and bad_qe_coupon is None:
            # Used only when a caller wants a generic non-passing analysis.
            numeric = False
        result = {
            "schema": ANALYSIS_SCHEMA,
            "coupon_id": case.coupon_id,
            "family": case.family,
            "evidence_class": "synthetic_only",
            "evidence_sha256": canonical_sha256({"fixture": case.coupon_id}),
            "bindings": case.evidence_bindings,
            "metrics": metrics,
            "numeric_gates_passed": numeric,
            "blockers": [] if numeric else ["synthetic_target_mismatch"],
            "coupon_promotion_eligible": False,
            "assembly_scientific_promotion_admitted": False,
        }
        case_results[case.coupon_id] = _seal(result, "analysis_sha256")

    gauge = _seal(
        {
            "schema": "metaclaw.hydra-r3d-v2-gauge-compatibility/1.1",
            "diagonal_resonator_gauge": {
                mode: 1 for mode in ("Ax", "Ay", "Bx", "By", "Cx", "Cy")
            },
            "pair_cycle_contradictions": [],
            "passed": True,
            "blockers": [],
        },
        "gauge_analysis_sha256",
    )
    numeric_pass = all(
        result["numeric_gates_passed"] for result in case_results.values()
    )
    analysis = {
        "schema": COUPON_CAMPAIGN_ANALYSIS_SCHEMA,
        "campaign_sha256": campaign.campaign_sha256,
        "design_bindings": dict(campaign.design_bindings),
        "analysis_count": 20,
        "case_analyses": case_results,
        "gauge_compatibility": gauge,
        "structural_failures": {},
        "all_numeric_coupon_gates_passed": numeric_pass,
        "all_evidence_solver_native": False,
        "coupon_stage_promotion_eligible": False,
        "assembly_scientific_promotion_admitted": False,
        "assembly_promotion_blockers": ["full assembly is separate"],
        "blockers": ["synthetic_or_non_solver_evidence_is_not_promotable"],
        "claim_scope": "synthetic fixture",
    }
    return _seal(analysis, "campaign_analysis_sha256")


class HydraTuningStateAndFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = build_hydra_tuning_variable_catalog()
        cls.state = create_hydra_tuning_state(catalog=cls.catalog)

    def test_catalog_is_v2_derived_deterministic_and_hard_bounded(self):
        self.assertEqual(self.catalog, build_hydra_tuning_variable_catalog())
        self.assertEqual(len(self.catalog["variables"]), 22)
        values = dict(self.state["values_mm"])
        values["StraightLaneLength"] = 38.499
        with self.assertRaisesRegex(HydraTuningEvidenceError, "hard geometry"):
            create_hydra_tuning_state(values_mm=values, catalog=self.catalog)

    def test_state_hash_and_nested_audit_tampering_are_refused(self):
        tampered = copy.deepcopy(self.state)
        tampered["values_mm"]["ASourceIrisWidth"] += 0.1
        with self.assertRaisesRegex(HydraTuningEvidenceError, "SHA-256"):
            validate_hydra_tuning_state(tampered, catalog=self.catalog)
        tampered["state_sha256"] = canonical_sha256(
            {key: value for key, value in tampered.items() if key != "state_sha256"}
        )
        with self.assertRaisesRegex(HydraTuningEvidenceError, "audit"):
            validate_hydra_tuning_state(tampered, catalog=self.catalog)

    def test_monotonic_inverse_needs_three_uncertainty_separated_bracketed_points(self):
        source = "1" * 64
        with self.assertRaises(HydraTuningDataRequired):
            fit_monotonic_inverse(
                [
                    {"x_mm": 1.0, "y": 10.0, "sigma_y": 0.01, "source_sample_sha256": source},
                    {"x_mm": 2.0, "y": 8.0, "sigma_y": 0.01, "source_sample_sha256": source},
                ],
                target_y=9.0,
                variable_id="test",
                observable="qe",
            )
        nonmonotonic = [
            {"x_mm": 1.0, "y": 10.0, "sigma_y": 0.01, "source_sample_sha256": source},
            {"x_mm": 2.0, "y": 8.0, "sigma_y": 0.01, "source_sample_sha256": source},
            {"x_mm": 3.0, "y": 9.0, "sigma_y": 0.01, "source_sample_sha256": source},
        ]
        with self.assertRaises(HydraTuningDataRequired):
            fit_monotonic_inverse(
                nonmonotonic,
                target_y=9.0,
                variable_id="test",
                observable="qe",
            )
        monotonic = [
            {"x_mm": 1.0, "y": 12.0, "sigma_y": 0.01, "source_sample_sha256": "1" * 64},
            {"x_mm": 2.0, "y": 10.0, "sigma_y": 0.01, "source_sample_sha256": "2" * 64},
            {"x_mm": 3.0, "y": 8.0, "sigma_y": 0.01, "source_sample_sha256": "3" * 64},
        ]
        fit = fit_monotonic_inverse(
            monotonic,
            target_y=9.0,
            variable_id="test",
            observable="qe",
        )
        self.assertAlmostEqual(fit["estimated_x_mm"], 2.5)
        self.assertFalse(fit["extrapolation_used"])
        self.assertTrue(fit["single_point_inverse_rejected"])
        self.assertEqual(
            fit,
            fit_monotonic_inverse(
                list(reversed(monotonic)),
                target_y=9.0,
                variable_id="test",
                observable="qe",
            ),
        )
        with self.assertRaises(HydraTuningDataRequired):
            fit_monotonic_inverse(
                monotonic,
                target_y=20.0,
                variable_id="test",
                observable="qe",
            )

    def test_trust_region_shrinks_and_expands(self):
        shrunk = update_trust_region_radius(
            0.30,
            actual_reduction=-0.1,
            predicted_reduction=0.2,
            step_norm_mm=0.30,
        )
        self.assertEqual(shrunk["action"], "shrink")
        self.assertFalse(shrunk["accepted"])
        self.assertAlmostEqual(shrunk["updated_radius_mm"], 0.15)
        expanded = update_trust_region_radius(
            0.30,
            actual_reduction=0.19,
            predicted_reduction=0.20,
            step_norm_mm=0.29,
        )
        self.assertEqual(expanded["action"], "expand")
        self.assertTrue(expanded["accepted"])
        self.assertAlmostEqual(expanded["updated_radius_mm"], 0.60)


class HydraTuningProposalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = build_hydra_tuning_variable_catalog()
        self.state = create_hydra_tuning_state(catalog=self.catalog)

    def test_cavity_frequency_stage_is_bounded_deterministic_and_nonpromoting(self):
        analysis = _synthetic_coupon_analysis(cavity_error_hz=30.0e6)
        sample = bind_coupon_campaign_sample(self.state, analysis)
        first = propose_hydra_r3d_v2_tuning(self.state, coupon_samples=[sample])
        second = propose_hydra_r3d_v2_tuning(self.state, coupon_samples=[sample])
        self.assertEqual(first, second)
        self.assertEqual(first["stage"], "cavity_frequency")
        update = next(item for item in first["updates"] if item["variable_id"] == "CavityLengthAx")
        self.assertGreater(update["delta_mm"], 0.0)
        self.assertLessEqual(abs(update["delta_mm"]), 0.50)
        self.assertFalse(first["promotion_eligible"])
        self.assertFalse(first["proposal_is_verified_design"])
        self.assertTrue(first["hfss_final_verification_required"])

    def test_single_point_aperture_inverse_is_refused_with_concrete_hfss_request(self):
        analysis = _synthetic_coupon_analysis(bad_qe_coupon="coupon_qe_source_a")
        sample = bind_coupon_campaign_sample(self.state, analysis)
        proposal = propose_hydra_r3d_v2_tuning(self.state, coupon_samples=[sample])
        self.assertEqual(proposal["stage"], "aperture_qe_k_calibration")
        self.assertEqual(proposal["updates"], [])
        self.assertIn("bracketed_monotonic_multi_point_hfss_fit_required", proposal["blockers"])
        request = next(
            item for item in proposal["requested_experiments"]
            if item["variable_id"] == "ASourceIrisWidth"
        )
        self.assertEqual(request["required_distinct_points"], 3)
        self.assertTrue(request["monotonicity_must_be_observed_not_assumed"])

    def test_tampered_coupon_analysis_and_sample_are_refused(self):
        analysis = _synthetic_coupon_analysis()
        sample = bind_coupon_campaign_sample(self.state, analysis)
        tampered = copy.deepcopy(sample)
        tampered["source_analysis"]["case_analyses"]["coupon_cavity_ax"]["metrics"][
            "measured_frequency_hz"
        ] += 1.0
        with self.assertRaisesRegex(HydraTuningEvidenceError, "sample SHA-256"):
            validate_coupon_campaign_sample(tampered)
        tampered["sample_sha256"] = canonical_sha256(
            {key: value for key, value in tampered.items() if key != "sample_sha256"}
        )
        with self.assertRaisesRegex(HydraTuningEvidenceError, "campaign analysis SHA-256"):
            validate_coupon_campaign_sample(tampered)

    def test_single_coarse_diagnostic_is_classified_but_never_promoted(self):
        diagnostic = create_synthetic_diagnostic_sample(
            self.state,
            residual_vector=[0.1, 0.0, 0.0, 0.5],
            diagnostic_checks_passed=True,
        )
        proposal = propose_hydra_r3d_v2_tuning(
            self.state,
            diagnostic_samples=[diagnostic],
        )
        self.assertEqual(proposal["classification"], "calibration_or_coupling_update")
        self.assertEqual(proposal["stage"], "coupon_truth_acquisition")
        self.assertTrue(proposal["synthetic_evidence_used"])
        self.assertFalse(proposal["promotion_eligible"])
        self.assertTrue(proposal["hfss_final_verification_required"])

    def test_synthetic_local_diagnostic_truth_drives_only_a_bounded_trust_step(self):
        coupon = bind_coupon_campaign_sample(
            self.state, _synthetic_coupon_analysis()
        )
        samples = [
            create_synthetic_diagnostic_sample(
                self.state,
                residual_vector=[1.0, 0.0, 0.0, 0.0],
            )
        ]
        for delta, residual in ((-0.1, 1.2), (0.1, 0.8)):
            values = dict(self.state["values_mm"])
            values["InputMatchWidth"] += delta
            state = create_hydra_tuning_state(
                values_mm=values,
                realization="solver_realized",
                geometry_sha256=canonical_sha256({"delta": delta}),
                catalog=self.catalog,
            )
            samples.append(
                create_synthetic_diagnostic_sample(
                    state,
                    residual_vector=[residual, 0.0, 0.0, 0.0],
                )
            )
        proposal = propose_hydra_r3d_v2_tuning(
            self.state,
            coupon_samples=[coupon],
            diagnostic_samples=samples,
        )
        self.assertEqual(proposal["stage"], "assembled_trust_region")
        self.assertEqual(proposal["classification"], "calibration_or_coupling_update")
        update = next(item for item in proposal["updates"] if item["variable_id"] == "InputMatchWidth")
        self.assertGreater(update["delta_mm"], 0.0)
        self.assertLessEqual(abs(update["delta_mm"]), 0.1 + 1.0e-12)
        self.assertLess(proposal["predicted_objective"], proposal["baseline_objective"])
        self.assertFalse(proposal["promotion_eligible"])
        self.assertTrue(proposal["hfss_final_verification_required"])

        realized = create_hydra_tuning_state(
            values_mm=proposal["candidate_state"]["values_mm"],
            realization="solver_realized",
            geometry_sha256=canonical_sha256({"proposal": proposal["proposal_sha256"]}),
            parent_proposal_sha256=proposal["proposal_sha256"],
            catalog=self.catalog,
        )
        history = record_tuning_outcome(
            create_tuning_history(),
            proposal,
            realized,
            observed_objective=proposal["predicted_objective"] * 0.95,
        )
        self.assertEqual(history["iteration_count"], 1)
        self.assertEqual(history["entries"][0]["schema"], HISTORY_ENTRY_SCHEMA)
        self.assertTrue(history["entries"][0]["accepted"])

    def test_history_is_hash_bound(self):
        history = create_tuning_history()
        tampered = copy.deepcopy(history)
        tampered["trust_radius_mm"] = 0.4
        with self.assertRaises(HydraTuningEvidenceError):
            propose_hydra_r3d_v2_tuning(self.state, history=tampered)
        self.assertEqual(history["entries"], [])
        self.assertEqual(history["iteration_count"], 0)


if __name__ == "__main__":
    unittest.main()
