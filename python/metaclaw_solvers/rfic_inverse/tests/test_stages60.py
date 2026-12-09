"""Staged ADO grammar, compiler and check stage; software-only, no native solve."""
from contextlib import contextmanager
from copy import deepcopy

import pytest

from metaclaw_core.ado.controller import domain_feedback_controller
from metaclaw_core.ado.persistence import ArtifactStore
from metaclaw_solvers.rfic_inverse import stages60
from metaclaw_solvers.rfic_inverse.ado_adapter import StagedRficAdoDomain
from metaclaw_solvers.rfic_inverse.contract60 import validate_scene
from metaclaw_solvers.rfic_inverse.design60 import compile_local_access_candidate60


@pytest.fixture(scope="module")
def default_scene():
    return stages60.compile_staged60(stages60.default_design(), candidate_id="staged_default")


def _design(**edits):
    return stages60.validate_design({**stages60.default_design(), **edits})


def _shape(scene, identity):
    return next(s for s in scene["layout"]["flattened_shapes"] if s["id"] == identity)


def test_default_design_is_the_historical_seed_geometry(default_scene):
    historical = compile_local_access_candidate60(candidate_id="staged_default",
        source_candidate_id="staged60_unique", original_candidate_id="staged60_seed")
    for key in ("layout", "numerical_geometry", "ports", "partition", "bias", "parameters"):
        assert default_scene[key] == historical[key], key
    assert default_scene["family_id"] == stages60.FAMILY_ID
    assert default_scene["lineage"]["evidence_inherited"] is False
    validate_scene(default_scene)


def test_grammar_covers_every_edit_stage_and_check_is_automatic():
    stages = stages60.grammar_by_stage()
    assert list(stages) == list(stages60.STAGES)
    assert all(stages[name] for name in stages60.EDIT_STAGES)
    assert stages["check"]["automatic"] is True


def test_select_stage_swaps_the_reviewed_capacitor_cell(default_scene):
    scene = stages60.compile_staged60(_design(input_cap_cell="rfcmim_8p2um"), candidate_id="staged_cin")
    cin = next(d for d in scene["partition"]["devices"] if d["id"] == "CIN")
    assert cin["parameters"]["w_m"] == 8.2e-6
    assert "CCIN RF_IN VBIAS VSS rfcmim w=8.2u l=8.2u" in stages60.connectivity_intent(scene)
    assert "CCIN RF_IN VBIAS VSS rfcmim w=7u l=7u" in stages60.connectivity_intent(default_scene)


def test_size_bias_stage_sets_the_scene_supplies():
    scene = stages60.compile_staged60(_design(collector_supply_V=1.35, base_bias_supply_V=1.1),
                                      candidate_id="staged_bias")
    assert scene["bias"]["collector_supply_V"] == 1.35 and scene["bias"]["base_bias_supply_V"] == 1.1


def test_place_stage_moves_the_device_and_its_routes(default_scene):
    scene = stages60.compile_staged60(_design(q1_dy_um=5.), candidate_id="staged_q1")
    anchor = next(i for i in scene["layout"]["instances"] if i["id"] == "Q1")["anchor_um"]
    assert anchor == [140., 90.]
    moved, before = _shape(scene, "BASE_CONTACT_0"), _shape(default_scene, "BASE_CONTACT_0")
    assert [p[1] - 5. for p in moved["outer_um"]] == pytest.approx([p[1] for p in before["outer_um"]])
    assert scene["construction_check"]["status"] == "passed"


def test_route_stage_moves_matching_lines_to_topmetal1(default_scene):
    scene = stages60.compile_staged60(_design(match_layer="TopMetal1"), candidate_id="staged_tm1")
    assert _shape(scene, "INPUT_MATCH_0")["layer_id"] == "gds:126:0"
    assert _shape(default_scene, "INPUT_MATCH_0")["layer_id"] == "gds:134:0"


@pytest.mark.parametrize("edit,match", [
    (dict(stage="place", parameter_id="input_cap_cell", value="rfcmim_8p2um"), "belongs to stage select"),
    (dict(stage="route", parameter_id="gain_dB", value=12), "Unknown"),
    (dict(stage="place", parameter_id="q1_dx_um", value=2.5), "steps of"),
    (dict(stage="size_bias", parameter_id="collector_supply_V", value=1.8), "steps of"),
    (dict(stage="select", parameter_id="topology", value="cascode"), "one of"),
    (dict(stage="route", parameter_id="match_layer", value="TopMetal2"), "changes nothing"),
])
def test_staged_proposals_reject_illegal_edits(edit, match):
    proposal = dict(schema=stages60.PROPOSAL_SCHEMA, parent_candidate_id="p", hypothesis="h", edits=[edit])
    with pytest.raises(ValueError, match=match):
        stages60.validate_proposal(proposal, parent_id="p", current_design=stages60.default_design())


def test_io_mirror_is_enforced_as_a_placement_constraint():
    with pytest.raises(ValueError, match="io_mirror"):
        _design(io_mirror=True, cin_dx_um=-5.)
    assert _design(io_mirror=True, cin_dx_um=-5., cout_dx_um=5.)["cout_dx_um"] == 5.


def test_check_stage_passes_the_drc_clean_seed_and_names_the_failed_stage():
    _, passed = stages60.compile_and_check(stages60.default_design(), candidate_id="staged_ok")
    assert passed["status"] == "passed" and passed["official_drc"] is False
    scene, failed = stages60.compile_and_check(_design(q1_dx_um=-10.), candidate_id="staged_bad")
    assert scene is None and failed["status"] == "failed"
    assert any("place" in v["stages"] for v in failed["violations"])
    assert "[place" in stages60.repair_feedback(failed)


def test_screens_detect_width_spacing_clearance_and_crossing(default_scene):
    narrow = deepcopy(default_scene)
    body = next(b for b in narrow["numerical_geometry"]["conductors"] if b["object_id"] == "INPUT_MATCH_0")
    x0 = min(p[0] for p in body["outer_um"])
    body["outer_um"] = [[min(p[0], x0 + 1.), p[1]] for p in body["outer_um"]]
    assert any(v["check"] == "min_width" for v in stages60.rule_screen(narrow))

    close = deepcopy(default_scene)
    other = deepcopy(next(b for b in close["numerical_geometry"]["conductors"] if b["object_id"] == "OUTPUT_PAD_0"))
    other.update(object_id="NEAR", net_id="RETURN")
    other["outer_um"] = [[p[0], p[1] + 4.] for p in other["outer_um"]]
    close["numerical_geometry"]["conductors"].append(other)
    assert any(v["check"] == "spacing" for v in stages60.rule_screen(close))

    crowded = deepcopy(default_scene)
    for shape in crowded["layout"]["flattened_shapes"]:
        if shape.get("instance_id") == "TAP":
            shape["outer_um"] = [[p[0] - 3., p[1] + 30.] for p in shape["outer_um"]]
    assert any(v["check"] == "device_clearance" for v in stages60.clearance_screen(crowded))

    crossing = deepcopy(default_scene)
    route = deepcopy(next(b for b in crossing["numerical_geometry"]["conductors"] if b["object_id"] == "OUTPUT_PAD_0"))
    route.update(object_id="OVER_CIN", layer_id="gds:126:0", net_id="OUTPUT",
                 outer_um=[[35., 75.], [45., 75.], [45., 85.], [35., 85.]])
    crossing["numerical_geometry"]["conductors"].append(route)
    assert any(v["check"] == "route_over_device" for v in stages60.crossing_screen(crossing))


class _Ledger:
    def __init__(self):
        self.models = 0

    @contextmanager
    def run(self, **_):
        self.models += 1
        yield {"id": f"model_{self.models}"}

    def snapshot(self):
        return {"counts": {"model": self.models}}


class _Evaluator:
    """Software-only metric fixture; never an RF or native result."""
    def readiness(self):
        return {"ready": True}

    def evaluate(self, candidate, *, fresh=False):
        score = candidate["design"]["input_line_width_um"]
        return {"id": "eval_" + candidate["id"], "candidate_id": candidate["id"], "eligible": True,
                "status": "completed_infeasible", "metrics": {"feasible": False, "fixture_score": score}}

    def rank(self, evaluation):
        return (-evaluation["metrics"]["fixture_score"],)

    def verify_perturbation(self, baseline, perturbed):
        return {"scope": "software-only"}

    def verification(self, baseline, finalists):
        return {"scope": "software-only"}


class _Client:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def propose(self, *, evidence, schema, **_):
        self.requests.append(deepcopy(evidence))
        edits = self.replies.pop(0)
        return (dict(schema=stages60.PROPOSAL_SCHEMA, parent_candidate_id=evidence["parent_candidate_id"],
                     hypothesis="fixture", edits=edits), {"source": "software-only"})


def test_feedback_round_repairs_a_failed_check_and_evaluates_the_staged_candidate(tmp_path):
    campaign = dict(id="staged_test", specification={}, engines={"search": {"model": "fixture", "endpoint": "none"}},
                    search=dict(maximum_rounds=1, minimum_live_rounds=1, stagnation_rounds=1,
                                improvement_resolution=.1, maximum_finalists=1, master_seed=1))
    client = _Client([
        [dict(stage="place", parameter_id="q1_dx_um", value=-10.)],
        [dict(stage="select", parameter_id="output_cap_cell", value="rfcmim_7um"),
         dict(stage="size_bias", parameter_id="input_line_width_um", value=3.),
         dict(stage="route", parameter_id="match_layer", value="TopMetal1")],
    ])
    domain = StagedRficAdoDomain(campaign, _Evaluator(), _Ledger(), tmp_path, client=client)
    domain.verification = lambda baseline, finalists: {"scope": "software-only"}
    state = domain_feedback_controller(ArtifactStore(tmp_path / "store"), campaign, domain).run()
    assert state["status"] == "completed" and state["live_feedback_rounds"] == 1
    round_ = state["rounds"][0]
    assert "[place" in round_["proposals"][0]["rejection"]
    assert client.requests[1]["previous_rejection"] == round_["proposals"][0]["rejection"]
    assert client.requests[1]["check_feedback"][-1]["status"] == "failed"
    chosen = next(c for c in state["candidates"] if c["id"] == round_["candidate_id"])
    assert chosen["design"]["output_cap_cell"] == "rfcmim_7um" and chosen["design"]["match_layer"] == "TopMetal1"
    assert (tmp_path / chosen["scene"]).is_file()
    assert state["selected_id"] == chosen["id"]
