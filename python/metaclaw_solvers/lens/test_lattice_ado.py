"""ado_lattice: the model picks experiments; the compass search picks every value."""
import numpy as np
import pytest

from metaclaw_core.ado.ollama import ModelIntervention
from metaclaw_solvers.lens.lattice_ado import LatticePlanner
from metaclaw_solvers.lens.search import optimize
from metaclaw_solvers.lens.test_search import search_scene

SELECTION = {"model": "fixture", "base_url": "http://127.0.0.1:11434"}
PLAN = {"operation": "compass_segment", "controls": ["v0", "v1"], "start_id": "s1", "initial_step": 1,
        "hypothesis": "refine around the best start"}


class Advisor:
    """Contract-only advisor fixture; evaluations below are real analytical solves."""
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def propose(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return dict(reply), {"fixture": True}


def run(advisor, evaluations=8):
    spec = search_scene("analytical")
    spec["optimization"]["max_evaluations"] = evaluations
    return optimize(spec, fidelity="analytical", mode="ado_lattice", advisor=advisor, model_selection=SELECTION)


def lattice_values(result):
    return [r["values"] for r in result["search"]["trace"] if r["kind"] == "proposal"]


def test_model_chooses_plans_only_and_compass_values_stay_on_lattice_without_duplicates():
    advisor = Advisor([PLAN])
    result = run(advisor)
    values = lattice_values(result)
    assert values and len({tuple(v) for v in values}) == len(values)
    initial = [r["values"] for r in result["search"]["trace"] if r["kind"] == "analytical_initialization"][0]
    assert initial not in values
    for thickness, x in values:
        assert round((thickness - .0002) / .0001, 9) % 1 == 0 and .0002 <= thickness <= .0003
        assert round((x + .0001) / .0001, 9) % 1 == 0 and -.0001 <= x <= .0001
    call = advisor.calls[0]
    assert call["prompt_profile"] == "lattice_ops_v1"
    operations = {alt["properties"]["operation"]["const"]: set(alt["properties"]) for alt in call["schema"]["oneOf"]}
    assert set(operations) == {"compass_segment", "global_batch", "space_filling_batch"}
    assert all("values" not in keys for keys in operations.values())
    assert result["search"]["model_decisions"] < len(values) + 1
    assert result["search"]["lattice_plans"] and result["search"]["mode"] == "ado_lattice"


def test_invalid_or_malformed_plans_are_fed_back_before_any_evaluation():
    bad = [dict(PLAN, start_id="s9"), dict(PLAN, values=[.0003, 0.]),
           ModelIntervention("MODEL_OUTPUT_INVALID", "malformed action YAML"), PLAN]
    advisor = Advisor(bad)
    result = run(advisor)
    rejected = [r for r in result["search"]["trace"] if r["kind"] == "invalid_proposal"]
    assert len(rejected) == 3
    assert "start_id must be one of" in rejected[0]["reason"] and "requires exactly" in rejected[1]["reason"]
    assert rejected[2]["reason"].startswith("MODEL_OUTPUT_INVALID")
    fed_back = advisor.calls[3]["evidence"]["recent_rejections"]
    assert [r["reason"] for r in fed_back] == [r["reason"] for r in rejected]
    # Rejections spend no evaluation: the full budget still reaches proposals.
    assert result["search"]["evaluations"] == 8 and lattice_values(result)


def test_other_model_interventions_still_end_the_search():
    advisor = Advisor([ModelIntervention("MODEL_UNAVAILABLE", "Local Ollama failed")])
    result = run(advisor)
    assert result["search"]["stop_reason"] == "model_or_solver_failure"
    assert not lattice_values(result)


def test_exhausted_plan_is_rejected_and_off_lattice_bounds_fail_up_front():
    bounds = [{"path": "a", "lower": 0., "upper": .2, "step": .1, "initial": 0.},
              {"path": "b", "lower": 0., "upper": .2, "step": .1, "initial": 0.}]
    planner = LatticePlanner(bounds)
    for i in range(3):
        for j in range(3):
            planner.observe([i * .1, j * .1], float(i + j), f"e{i}{j}")
    planner.schema()
    assert planner.accept(dict(PLAN, initial_step=1)).startswith("Plan exhausted")
    assert planner.indices([.05, 0.]) is None
    with pytest.raises(ValueError, match="whole number of fabrication steps"):
        LatticePlanner([dict(bounds[0], upper=.25)])


def bounds_3d(size=11):
    return [{"path": f"p{i}", "lower": 0., "upper": (size - 1) * .1, "step": .1, "initial": 0.} for i in range(3)]


def score(vector):
    return -sum((v - .7) ** 2 for v in vector)


def drive(planner, plan, limit=40):
    """Run one accepted plan to completion with a synthetic objective; return evaluated vectors."""
    planner.schema()
    assert planner.accept(plan) is None
    seen = []
    while len(seen) < limit:
        vector = planner.next_vector()
        if vector is None:
            break
        seen.append(vector)
        planner.observe(vector, score(vector), f"e{len(planner.points)}")
    return seen


@pytest.mark.parametrize("plan", [
    {"operation": "space_filling_batch", "size": 8, "hypothesis": "explore"},
    {"operation": "global_batch", "engine": "cmaes", "size": 6, "start_id": "s1", "sigma": .3, "restart": True,
     "hypothesis": "global"},
    {"operation": "global_batch", "engine": "ga", "size": 6, "start_id": "s1", "sigma": .1, "restart": False,
     "hypothesis": "recombine"}])
def test_batch_operations_draw_new_in_bounds_lattice_points_only(plan):
    planner = LatticePlanner(bounds_3d(), seed=3)
    planner.observe([0., 0., 0.], score([0., 0., 0.]), "init")
    batch = drive(planner, plan)
    assert len(batch) == plan["size"] and len({tuple(v) for v in batch}) == len(batch)
    assert [0., 0., 0.] not in batch
    for vector in batch:
        assert planner.indices(vector) is not None and all(0 <= v <= 1.0 + 1e-12 for v in vector)
    assert planner.closed[-1]["operation"] == plan["operation"] and planner.closed[-1]["evaluations"] == plan["size"]


def test_cmaes_state_persists_moves_toward_better_points_and_restarts_explicitly():
    planner = LatticePlanner(bounds_3d(21), seed=5)
    planner.observe([0., 0., 0.], score([0., 0., 0.]), "init")
    plan = {"operation": "global_batch", "engine": "cmaes", "size": 8, "start_id": "s1", "sigma": .2,
            "restart": True, "hypothesis": "global"}
    drive(planner, plan)
    first_mean = planner.cmaes.mean.copy()
    for _ in range(4):
        drive(planner, dict(plan, restart=False))
    assert planner.cmaes.generations == 5
    target = np.full(3, .7 / 2.)
    assert np.linalg.norm(planner.cmaes.mean - target) < np.linalg.norm(first_mean - target) + 1e-9
    drive(planner, dict(plan, restart=True))
    assert planner.cmaes.generations == 1


def test_batch_plan_rejected_when_no_new_point_exists():
    tiny = [{"path": "a", "lower": 0., "upper": .1, "step": .1, "initial": 0.}]
    planner = LatticePlanner(tiny, seed=1)
    planner.observe([0.], 1., "a0")
    planner.observe([.1], 2., "a1")
    planner.schema()
    assert planner.accept({"operation": "space_filling_batch", "size": 4, "hypothesis": "x"}).startswith("No unevaluated")
    assert "produced no new" in planner.accept({"operation": "global_batch", "engine": "ga", "size": 4, "start_id": "s1",
                                                "sigma": .1, "restart": False, "hypothesis": "x"})


def test_default_ado_lattice_without_a_model_is_deterministic_compass_from_the_seed():
    spec = search_scene("analytical")
    spec["optimization"]["max_evaluations"] = 8
    first = optimize(spec, fidelity="analytical", mode="ado_lattice")
    second = optimize(spec, fidelity="analytical", mode="ado_lattice")
    assert first["search"]["policy"] == "compass_restart" and "model_selection" not in first["search"]
    assert lattice_values(first) == lattice_values(second) and lattice_values(first)
    plans = first["search"]["lattice_plans"]
    assert plans and plans[0]["operation"] == "compass_segment" and plans[0]["start_id"] == "s1"
    assert not any(r["kind"] == "ado_proposal" and "fixture" in str(r.get("receipt")) for r in first["search"]["trace"])


def two_peaks(vector):
    """1-D lattice 0..4.0 with a secondary peak at 1.0 (height 1) and the main peak at 3.4 (height 3)."""
    x = vector[0]
    return max(1 - abs(x - 1.0), 3 - 2 * abs(x - 3.4))


def run_policy(policy, start, budget):
    planner = LatticePlanner([{"path": "x", "lower": 0., "upper": 4., "step": .1, "initial": start}], seed=7)
    planner.observe([start], two_peaks([start]), "seed")
    evaluations, rejected = 0, 0
    while evaluations < budget and rejected <= 30:   # same bounded allowance as the search loop
        vector = planner.next_vector()
        if vector is None:
            schema = planner.schema()
            evidence = planner.evidence(remaining_evaluations=budget - evaluations, recent_rejections=[],
                                        last_evaluations=[], rejected_plans=rejected)
            plan, _ = policy.propose(schema=schema, evidence=evidence)
            if planner.accept(plan) is not None:
                rejected += 1
            continue
        evaluations += 1
        planner.observe(vector, two_peaks(vector), f"e{evaluations}")
    return planner


def test_restart_policy_escapes_a_secondary_peak_that_plain_compass_keeps():
    from metaclaw_solvers.lens.lattice_ado import CompassPolicy, CompassRestartPolicy
    plain = run_policy(CompassPolicy(), 1.0, 40)
    restart = run_policy(CompassRestartPolicy(), 1.0, 40)
    best = lambda planner: max(p["score"] for p in planner.points.values() if p["score"] is not None)
    assert best(plain) == pytest.approx(1.0)
    assert best(restart) > 2.5
    operations = [p["operation"] for p in restart.closed]
    assert "space_filling_batch" in operations
    after = operations.index("space_filling_batch") + 1
    assert restart.closed[after]["operation"] == "compass_segment" and restart.closed[after]["start_id"] == "r1"


def test_portfolio_tries_every_arm_compass_first_and_ends_with_compass():
    from metaclaw_solvers.lens.lattice_ado import PortfolioPolicy
    planner = run_policy(PortfolioPolicy(), 1.0, 40)
    operations = [(p["operation"], p.get("engine")) for p in planner.closed]
    assert operations[0] == ("compass_segment", None)
    assert {("global_batch", "cmaes"), ("global_batch", "ga"), ("space_filling_batch", None)} <= set(operations)
    assert operations[-1] == ("compass_segment", None)
    assert max(p["score"] for p in planner.points.values() if p["score"] is not None) > 2.5
    # Deterministic for a fixed seed.
    again = run_policy(PortfolioPolicy(), 1.0, 40)
    assert [p.get("operation") for p in again.closed] == [p.get("operation") for p in planner.closed]
