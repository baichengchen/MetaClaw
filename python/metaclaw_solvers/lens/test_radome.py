"""Independent same-grid scalar checks; no continuum/Maxwell qualification."""
from copy import deepcopy
import math
import numpy as np
import pytest

from metaclaw_core.radome_contract import C0, default_scene, validate_scene
from metaclaw_solvers.lens import radome


def small_scene(n=24):
    scene = default_scene()
    scene["grid_shape"] = [n, n]
    scene["cap_radius_m"] = .75*n*scene["pitch_m"]
    scene["target_m"] = [0., 0., 3.]
    scene["observation"]["offsets_m"] = [[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]]
    scene["optimization"].update(max_evaluations=5, max_seconds=60.)
    return scene


def seven_probe_scene():
    scene = small_scene()
    scene["observation"]["offsets_m"] = [[0., 0., 0.], [.1, 0., 0.], [-.1, 0., 0.],
                                         [0., .1, 0.], [0., -.1, 0.], [0., 0., .2], [0., 0., .4]]
    return scene


def field(result, key="lens"):
    return np.asarray(result["observation"][key]["real"])+1j*np.asarray(result["observation"][key]["imag"])


def test_contract_preserves_one_hundred_million_cells_without_arrays():
    scene = validate_scene(default_scene())
    assert scene["grid_shape"] == [10000, 10000]
    assert scene["pitch_m"] == C0/60e9/8
    assert len(str(scene)) < 5000
    assert math.prod(scene["grid_shape"]) == 100_000_000
    for change in ({"grid_shape": [10001, 10000]}, {"cap_radius_m": 1.}, {"extra": True}):
        with pytest.raises(ValueError):
            validate_scene({**scene, **change})


def test_streaming_matches_independent_dense_scalar_boundary_sum():
    scene = small_scene()
    candidate = radome.compile_candidate(scene)
    actual = radome.evaluate(scene, candidate)
    # Independent vectorized construction and direct sum on exactly the same grid.
    n = scene["grid_shape"][0]
    p, R, f = scene["pitch_m"], scene["cap_radius_m"], scene["frequency_Hz"]
    xy = (np.arange(n)+.5-n/2)*p
    x, y = np.meshgrid(xy, xy)
    z = np.sqrt(R**2-x*x-y*y)
    q = np.stack((x.ravel(), y.ravel(), z.ravel()), axis=1)
    k = 2*np.pi*f/C0
    h = radome.heights(scene, candidate, q)
    nr = np.sqrt(scene["material"]["epsilon_r"]*(1-1j*scene["material"]["loss_tangent"]))
    r = (nr-1)/(nr+1)
    t = (1-r*r)*np.exp(-1j*k*nr*h)/(1-r*r*np.exp(-2j*k*nr*h))*np.exp(1j*k*h)
    expected = []
    for point in np.asarray(actual["observation"]["points_m"]):
        dvec = point-q
        d = np.sqrt(np.sum(dvec*dvec, axis=1))
        c = np.sum(dvec*q, axis=1)/(R*d)
        kernel = np.exp(-1j*k*d)/(4*np.pi*d)*((1j*k+1/R)+(1j*k+1/d)*c)
        correction = np.sum(kernel*(t-1)*np.exp(-1j*k*R)/R*(p*p*R/z.ravel()))
        bare = np.exp(-1j*k*np.linalg.norm(point))/np.linalg.norm(point)
        expected.append(bare+correction)
    np.testing.assert_allclose(field(actual), expected, rtol=2e-12, atol=1e-13)
    assert actual["evaluation"]["evaluated_cell_count"] == n*n
    assert actual["evaluation"]["full_grid_evaluated"] is True
    assert 0 <= actual["evaluation"]["geometry_wall_seconds"]
    assert 0 <= actual["evaluation"]["probe_wall_seconds"]
    assert (actual["evaluation"]["geometry_wall_seconds"] + actual["evaluation"]["probe_wall_seconds"]
            <= actual["evaluation"]["elapsed_seconds"])
    scene["solver"]["cell_chunk_size"] = 256
    changed_chunk = radome.evaluate(scene, candidate)
    np.testing.assert_allclose(field(changed_chunk), field(actual), rtol=2e-13, atol=1e-13)


def test_transparent_limit_and_translation(monkeypatch):
    scene = small_scene()
    candidate = radome.compile_candidate(scene)
    original = radome.evaluate(scene, candidate)
    shifted = deepcopy(scene)
    translation = np.array([1., -.3, .7])
    shifted["source_m"] = translation.tolist()
    shifted["target_m"] = (np.asarray(scene["target_m"])+translation).tolist()
    moved = radome.evaluate(shifted, candidate)
    np.testing.assert_allclose(field(moved), field(original), rtol=3e-11, atol=1e-12)
    monkeypatch.setattr(radome, "slab_transmission", lambda h, f, m: np.ones(len(h), dtype=complex))
    transparent = radome.evaluate(scene, candidate)
    np.testing.assert_array_equal(field(transparent), field(transparent, "bare"))


def test_physical_coefficients_target_and_non_aligned_thickness_limit():
    scene = small_scene()
    points = radome.cell_geometry(scene, np.arange(24*24))
    base = radome.compile_candidate(scene)
    changed = radome.compile_candidate(scene, [1., .5, -.5, 0.])
    assert not np.array_equal(radome.heights(scene, base, points), radome.heights(scene, changed, points))
    scene["realization"]["max_thickness_m"] = .00065
    h = radome.heights(scene, base, points)
    np.testing.assert_allclose((h-.0004)/.0001, np.rint((h-.0004)/.0001), atol=1e-12)
    assert np.max(h) <= .00065
    target = deepcopy(scene)
    target["target_m"][0] = .3
    assert not np.array_equal(radome.heights(scene, base, points), radome.heights(target, base, points))


def test_cancel_fails_before_surface_allocation():
    with pytest.raises(InterruptedError):
        radome.evaluate(default_scene(), cancelled=lambda: True)


class Advisor:
    def __init__(self, values=None):
        self.values = [.1, 0., 0., 0.] if values is None else values
        self.calls = []
    def propose(self, **kwargs):
        self.calls.append(kwargs)
        return {"values": self.values}, {"test_fixture": True}


def test_ado_budget_bound_feedback_and_fresh_final():
    advisor = Advisor()
    result = radome.optimize(small_scene(), model_selection={"model": "test-model", "base_url": "http://unused"}, advisor=advisor)
    assert len(advisor.calls) == 1
    search = result["search"]
    assert search["evaluations"] == 5
    assert [row["kind"] for row in search["trace"]] == ["no_lens", "uniform_control", "initialization", "ado_proposal", "fresh_final"]
    assert all(row["evaluation_evidence"]["evaluated_cell_count"] == 24*24 for row in search["trace"][1:])
    assert search["trace"][-1]["candidate_id"] == result["candidate_id"]
    assert search["final_fresh_evaluation"]
    assert result["evaluation"]["probe_count"] == 3
    assert search["best_score"] >= search["baselines"]["initialization"]["metrics"]["target_intensity"]
    with pytest.raises(ValueError, match="phase coefficient"):
        radome.optimize(small_scene(), model_selection={"model": "test"}, advisor=Advisor([11., 0., 0., 0.]))


def test_duplicate_feedback_forbids_seen_vectors_and_retains_rejections():
    class SequenceAdvisor(Advisor):
        def propose(self, **kwargs):
            self.calls.append(kwargs)
            return {"values": [0., 0., 0., 0.] if len(self.calls) == 1 else [.1, 0., 0., 0.]}, {"test_fixture": True}
    advisor, snapshots = SequenceAdvisor(), []
    result = radome.optimize(small_scene(), model_selection={"model": "test"}, advisor=advisor, trace_sink=snapshots.append)
    assert len(advisor.calls) == 2
    for call in advisor.calls:
        assert call["prompt_profile"] == "radome_phase_v1"
        assert call["schema"]["properties"]["values"]["not"]["enum"] == [[0., 0., 0., 0.]]
    assert advisor.calls[1]["evidence"]["recent_rejections"][0]["values"] == [0., 0., 0., 0.]
    assert any(s["proposals"] and s["proposals"][0]["status"] == "duplicate_rejected" for s in snapshots)
    assert result["search"]["evaluations"] == 5
    assert result["search"]["proposals"][0]["status"] == "duplicate_rejected"
    assert result["search"]["proposals"][1]["status"] == "evaluated"


def test_invalid_values_are_retained_before_failure():
    snapshots = []
    with pytest.raises(ValueError, match="phase coefficient"):
        radome.optimize(small_scene(), model_selection={"model": "test"}, advisor=Advisor([11., 0., 0., 0.]), trace_sink=snapshots.append)
    assert snapshots[-1]["status"] == "invalid_proposal"
    assert snapshots[-1]["proposals"][-1]["status"] == "bounds_rejected"
    assert snapshots[-1]["proposals"][-1]["values"] == [11., 0., 0., 0.]
    assert snapshots[-1]["proposals"][-1]["receipt"] == {"test_fixture": True}


def test_ado_checkpoints_only_design_candidates_and_keeps_fresh_final(monkeypatch):
    source = seven_probe_scene()
    source["optimization"]["max_seconds"] = 20.
    real_evaluate = radome.evaluate
    checkpoints = []
    def measured_evaluate(*args, **kwargs):
        result = real_evaluate(*args, **kwargs)
        if result["candidate"]["control"] != "bare":
            probes = result["evaluation"]["probe_count"]
            result["evaluation"].update(geometry_wall_seconds=2., probe_wall_seconds=.5 * probes,
                                        elapsed_seconds=2. + .5 * probes)
        return result
    monkeypatch.setattr(radome, "evaluate", measured_evaluate)
    advisor = Advisor()
    result = radome.optimize(source, model_selection={"model": "test"}, advisor=advisor,
                             checkpoint=lambda best, search: checkpoints.append((best["candidate_id"], search["evaluations"])))
    assert len(advisor.calls) == 1
    # Reserve both the measured fresh final pass and the one-probe evaluation
    # that must follow this model proposal.
    assert advisor.calls[0]["timeout_seconds"] < 8.7
    assert result["search"]["stopped_reason"] == "evaluation_limit"
    assert result["search"]["final_fresh_evaluation"] is True
    assert [count for _, count in checkpoints] == [3, 4]


def test_ado_reserve_prices_seven_probe_final_from_measured_geometry_and_per_probe_cost(monkeypatch):
    source = seven_probe_scene()
    source["optimization"].update(max_evaluations=5, max_seconds=10.)
    real_evaluate = radome.evaluate
    calls = []
    def priced_evaluate(*args, **kwargs):
        probes = len(source["observation"]["offsets_m"]) if kwargs.get("final_probes") else 1
        calls.append(probes)
        if probes > 1:
            raise AssertionError("The seven-probe final pass exceeded the measured time reserve")
        result = real_evaluate(*args, **kwargs)
        result["evaluation"].update(geometry_wall_seconds=2., probe_wall_seconds=float(probes),
                                    elapsed_seconds=2. + probes)
        return result
    monkeypatch.setattr(radome, "evaluate", priced_evaluate)
    advisor = Advisor()
    with pytest.raises(TimeoutError, match="cannot fit a design proposal and seven-probe"):
        radome.optimize(source, model_selection={"model": "test"}, advisor=advisor)
    assert calls == [1, 1, 1]
    assert advisor.calls == []


def test_ado_distinguishes_user_cancellation_from_timeout():
    kwargs = {"model_selection": {"model": "test"}, "cancelled": lambda: True, "advisor": Advisor()}
    with pytest.raises(InterruptedError, match="cancelled by user"):
        radome.optimize(small_scene(), stop_reason=lambda: "cancelled", **kwargs)
    with pytest.raises(TimeoutError, match="wall-time budget"):
        radome.optimize(small_scene(), stop_reason=lambda: "timeout", **kwargs)
