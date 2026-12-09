"""Prospective profile guard tests; no electromagnetic solve or admission.

All numerical values below are explicitly synthetic software fixtures. They
exercise whole-family/schema control flow, not scientific qualification.
"""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from metaclaw_core import flexible_antenna_policy as policy
from metaclaw_solvers.flexible_antenna import surface_qualification as admission
from metaclaw_solvers.flexible_antenna import surface_qualification_build as builder
from metaclaw_solvers.flexible_antenna.surface_validation import PROBES_M


@pytest.fixture
def prospective_profile(monkeypatch):
    numerical = dict(policy.surface_diagnostic_policy(), max_step_m=.004,
                     mesh_policy="graded_edge", local_refinement=1,
                     solve_method="compressed", quadrature_policy="adaptive_near")
    dense = {key: value for key, value in numerical.items() if key not in (
        "true_residual_method", "operator_spool_budget_bytes", "preconditioner_policy")}
    reference = dict(dense, max_step_m=.003, solve_method="dense")
    coarse = dict(dense, max_step_m=.006, local_refinement=0, solve_method="dense")
    middle = dict(dense, solve_method="dense")
    monkeypatch.setattr(policy, "SURFACE_QUALIFICATION_PROFILE_ID", "software-guard-fixture-only")
    monkeypatch.setattr(policy, "surface_diagnostic_policy", lambda: deepcopy(numerical))
    errors = {**dict.fromkeys(policy.SURFACE_CONVERGENCE_LIMITS, 0.), "shared_probe_count": 6}
    fields = np.stack((np.ones((6, 3)), np.zeros((6, 3))), axis=-1).tolist()
    states = []
    for index in range(31):
        states.append({"index":index, "curvature_m_inv":40*(index-15)/15,
            "passed":True, "errors":deepcopy(errors), "default_s11":[0.,0.],
            "default_e_v_per_m":deepcopy(fields), "default_h_a_per_m":deepcopy(fields),
            "default_coefficients_c_a":builder.encoded_current(np.ones(2,complex)),
            "default_coefficients_d_a":builder.encoded_current(np.ones(6,complex)),
            "default_coefficients_m_v":builder.encoded_current(np.ones(6,complex)),
            "default_accepted_power_w":1., "default_radiated_power_w":1.})
    pilots = [{"index":index, "mesh_triangle_counts":[100,200,300],
        "numerical_policies":[deepcopy(coarse),deepcopy(middle),deepcopy(reference)],
        "coarse_to_middle":deepcopy(errors), "coarse_step_pass":True,
        "middle_to_reference":deepcopy(errors), "candidate_step_pass":True}
        for index in (0,15,30)]
    bounded = [{"index":index, "passed":True, "relative_gate":1e-5, "s_absolute_gate":1e-6,
        "errors":dict.fromkeys(("complex_s11_absolute_error", "electric_relative_error",
            "magnetic_relative_error", "c_relative_error", "d_relative_error", "m_relative_error"),0.)}
        for index in (0,15,30)]
    return {"schema":"metaclaw.flexible-surface-qualification-profile/1",
        "profile_id":policy.SURFACE_QUALIFICATION_PROFILE_ID, "passed":True,
        "scope":policy.SURFACE_QUALIFICATION_SCOPE,
        "current_projection_policy_id":policy.SURFACE_CURRENT_PROJECTION_POLICY_ID,
        "default_numerical_policy":deepcopy(numerical), "reference_numerical_policy":deepcopy(reference),
        "limits":deepcopy(policy.SURFACE_CONVERGENCE_LIMITS), "probe_points_m":PROBES_M.tolist(),
        "states":states, "three_resolution_pilots":pilots,
        "bounded_dense_production_mesh_comparisons":bounded,
        "evidence":"Software guard fixture only; no solved antenna evidence",
        "independent_reference_suite":{"schema":"metaclaw.flexible-surface-reference-suite/1",
            "kind":"operator_and_boundary_fixtures", **policy.SURFACE_REFERENCE_SUITE_COUNTS,
            **dict.fromkeys(policy.SURFACE_REFERENCE_SUITE_LIMITS,0.)}}


def _set(value, path, replacement):
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] = replacement


def test_explicit_software_profile_seam_passes_only_with_test_admitted_id(prospective_profile, monkeypatch):
    assert admission.validate_surface_profile(prospective_profile) is prospective_profile
    monkeypatch.setattr(policy, "SURFACE_QUALIFICATION_PROFILE_ID", None)
    with pytest.raises(ValueError):
        admission.validate_surface_profile(prospective_profile)


@pytest.mark.parametrize("path,replacement", [
    (("passed",),False), (("passed",),1), (("profile_id",),"invented"),
    (("scope",),"independent_entire_antenna_oracle"), (("evidence",),[]),
    (("evidence",),""), (("evidence",),"x"*2049),
    (("current_projection_policy_id",),"pointwise-current"),
    (("limits","current_d_patch_relative_error"),.051),
    (("default_numerical_policy","quadrature_policy"),"fixed_reference"),
    (("probe_points_m",0,0),.5), (("states",0,"index"),1),
    (("states",0,"index"),False), (("states",30,"curvature_m_inv"),0.),
    (("states",0,"passed"),False), (("states",0),None),
    (("states",0,"errors","shared_probe_count"),5),
    (("states",0,"default_e_v_per_m"),[[[0.,0.]]]),
    (("states",0,"default_h_a_per_m",0,0,0),float("nan")),
    (("states",0,"default_accepted_power_w"),-1.),
    (("states",0,"default_radiated_power_w"),float("inf")),
    (("states",0,"default_radiated_power_w"),.5),
    (("states",0,"default_s11"),[0.]),
    (("states",0,"default_s11"),[float("nan"),0.]),
    (("states",0,"default_coefficients_d_a","data_base64"),"bad"),
    (("states",0,"default_coefficients_m_v","dtype"),"<i4"),
    (("three_resolution_pilots",0,"index"),False),
    (("three_resolution_pilots",1,"index"),30),
    (("three_resolution_pilots",0,"mesh_triangle_counts"),[100,100,300]),
    (("three_resolution_pilots",0,"mesh_triangle_counts"),[100,300,200]),
    (("three_resolution_pilots",0,"candidate_step_pass"),False),
    (("three_resolution_pilots",0,"numerical_policies"),["a","b","c"]),
    (("three_resolution_pilots",0,"numerical_policies",2,"max_step_m"),.002),
    (("reference_numerical_policy","max_step_m"),.002),
    (("three_resolution_pilots",0,"middle_to_reference","current_d_patch_relative_error"),.051),
    (("bounded_dense_production_mesh_comparisons",0,"index"),False),
    (("bounded_dense_production_mesh_comparisons",0,"passed"),False),
    (("bounded_dense_production_mesh_comparisons",0,"relative_gate"),1e-4),
    (("bounded_dense_production_mesh_comparisons",0,"errors","d_relative_error"),1.1e-5),
    (("independent_reference_suite","sphere_case_count"),4),
    (("independent_reference_suite","hard_pair_max_relative_error"),.001),
])
def test_profile_corruption_anywhere_in_family_rejects(prospective_profile, path, replacement):
    _set(prospective_profile,path,replacement)
    with pytest.raises(ValueError):
        admission.validate_surface_profile(prospective_profile)


@pytest.mark.parametrize("key,limit", list(policy.SURFACE_CONVERGENCE_LIMITS.items()))
def test_each_frozen_error_in_another_state_rejects(prospective_profile,key,limit):
    for invalid in (limit*1.001, -1., float("nan"), float("inf"), False, True):
        value = deepcopy(prospective_profile)
        value["states"][0]["errors"][key] = invalid
        with pytest.raises(ValueError):
            admission.validate_surface_profile(value)


@pytest.mark.parametrize("key", ["states", "three_resolution_pilots", "bounded_dense_production_mesh_comparisons"])
def test_family_requires_every_ordered_record(prospective_profile,key):
    for records in (prospective_profile[key][:-1], prospective_profile[key]+[deepcopy(prospective_profile[key][-1])]):
        value=deepcopy(prospective_profile);value[key]=records
        with pytest.raises(ValueError):
            admission.validate_surface_profile(value)


def test_binder_rejects_partial_family_before_live_geometry(prospective_profile,monkeypatch):
    prospective_profile["states"][0] = None
    monkeypatch.setattr(admission,"qualification_profile",lambda:prospective_profile)
    def forbidden(*args,**kwargs):
        raise AssertionError("invalid whole-family profile reached live geometry")
    monkeypatch.setattr(admission,"compile_surface",forbidden)
    result=admission.bind_surface_qualification(SimpleNamespace())
    assert result["qualified"] is False


@pytest.fixture
def software_comparison_seam(monkeypatch):
    result=SimpleNamespace(points_m=PROBES_M.copy(), valid_mask=np.ones(6,bool),
        E_v_per_m=np.ones((6,3),complex), H_a_per_m=np.ones((6,3),complex),
        s11=0j,input_impedance_ohm=50+0j,accepted_power_w=1.,radiation_power_w=1.,
        diagnostics={"quadrature_order":4,"power_balance_relative":0.,"true_scaled_relative_residual":1e-12})
    monkeypatch.setattr(builder,"validate_surface_field_coherence",lambda *args:6)
    monkeypatch.setattr(builder,"compare_surface_currents",lambda *args:
        dict.fromkeys((key for key in policy.SURFACE_CONVERGENCE_LIMITS if key.startswith("current_")),0.))
    return result


@pytest.mark.parametrize("name,value", [
    ("E_v_per_m",np.ones((1,3),complex)), ("H_a_per_m",np.full((6,3),np.nan)),
    ("valid_mask",np.ones(6,int)), ("radiation_power_w",-1.), ("accepted_power_w",np.nan),
])
def test_offline_comparison_rejects_malformed_saved_fields_and_powers(software_comparison_seam,name,value):
    candidate=deepcopy(software_comparison_seam);setattr(candidate,name,value)
    with pytest.raises(ValueError):
        builder.state_comparison(candidate,software_comparison_seam)


def test_offline_power_gate_uses_actual_values_not_declared_diagnostic(software_comparison_seam):
    candidate=deepcopy(software_comparison_seam);candidate.radiation_power_w=.95
    errors,passed=builder.state_comparison(candidate,software_comparison_seam)
    assert errors["default_power_balance_relative"] == pytest.approx(.05)
    assert not passed


def test_offline_field_binding_failure_cannot_be_swallowed(software_comparison_seam,monkeypatch):
    def mismatch(*args):
        raise ValueError("saved probes disagree with retained currents")
    monkeypatch.setattr(builder,"validate_surface_field_coherence",mismatch)
    with pytest.raises(ValueError,match="retained currents"):
        builder.state_comparison(software_comparison_seam,deepcopy(software_comparison_seam))


@pytest.fixture
def bounded_software_pair(software_comparison_seam):
    candidate=deepcopy(software_comparison_seam)
    # Prescribed metadata and coefficients only; these are not a discretized solve.
    candidate.basis=SimpleNamespace(vertices_m=np.eye(3),triangles=np.array([[0,1,2]]))
    for key in ("coefficients_c_a","coefficients_d_a","coefficients_m_v"):
        setattr(candidate,key,np.ones(2,complex))
    candidate.diagnostics.update(solve_method="compressed",process_memory_after={},total_s=0.)
    reference=deepcopy(candidate);reference.diagnostics["solve_method"]="dense"
    return candidate,reference


def test_same_mesh_comparison_passes_only_its_explicit_software_seam(bounded_software_pair):
    assert builder.bounded_reference_comparison(*bounded_software_pair)["passed"]


@pytest.mark.parametrize("mutation", ["geometry","method","probe_positions","mask","field_shape","negative_residual","large_residual"])
def test_bounded_comparison_checks_dense_reference_identity_and_validity(bounded_software_pair,mutation):
    candidate,reference=bounded_software_pair
    if mutation=="geometry":reference.basis.vertices_m[0,0]=2
    elif mutation=="method":reference.diagnostics["solve_method"]="compressed"
    elif mutation=="probe_positions":reference.points_m[0,0]+=.01
    elif mutation=="mask":reference.valid_mask[:]=False
    elif mutation=="field_shape":reference.E_v_per_m=reference.E_v_per_m[:1]
    elif mutation=="negative_residual":reference.diagnostics["true_scaled_relative_residual"]=-1
    else:reference.diagnostics["true_scaled_relative_residual"]=1e-5
    with pytest.raises(ValueError):
        builder.bounded_reference_comparison(candidate,reference)


def test_bounded_comparison_enforces_actual_current_difference(bounded_software_pair):
    candidate,reference=bounded_software_pair
    candidate.coefficients_d_a*=1.001
    assert not builder.bounded_reference_comparison(candidate,reference)["passed"]
