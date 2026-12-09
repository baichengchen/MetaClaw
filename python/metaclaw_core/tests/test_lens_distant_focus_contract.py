"""Additive benchmark inputs and explicit finite-budget admission."""
import copy
import math

import pytest

from metaclaw_core.lens_contract import C0, default_scene, distant_focus_scene, distant_collimation_scene, validate_scene


def test_additive_preset_keeps_existing_defaults_and_exact_array_drive():
    previous = default_scene()
    scene = validate_scene(distant_focus_scene())
    assert default_scene() == previous
    assert scene["id"] != previous["id"]
    assert scene["optimization"]["max_evaluations"] == 48
    assert scene["optimization"]["max_seconds"] == 1200
    assert scene["optimization"]["max_memory_mb"] == 512
    for side in ("tx", "rx"):
        assert scene[side]["pitch_m"] == [C0/126e9]*2
        assert scene[side]["transform"]["position_m"] == [0, 0, -.8]
        assert scene[side]["counts"] == [8, 8]
        weights = scene["beams"][0][side]["weights"]
        assert len(weights) == 64 and all(value[1] == 0 for value in weights)
        assert sum(re*re+im*im for re, im in weights) == pytest.approx(1.)
        assert weights[0][0]/weights[27][0] == pytest.approx(math.exp(-.5*((3.5/1.25)**2*2-(.5/1.25)**2*2)))
    assert scene["distant_focus"]["requested_target_m"] != scene["distant_focus"]["phase_design_target_m"]
    assert scene["lenses"][0]["grid_shape"] != [160, 160]


@pytest.mark.parametrize("key,value", [("max_evaluations", 49), ("max_seconds", 1201), ("max_memory_mb", 513)])
def test_new_campaign_rejects_unauthorized_budget_increase(key, value):
    scene = distant_focus_scene()
    scene["optimization"][key] = value
    with pytest.raises(ValueError, match="authorized"):
        validate_scene(scene)


def test_range_extension_changes_no_physical_or_native_domain_inputs():
    scene = distant_focus_scene()
    extended = copy.deepcopy(scene)
    extended["observation"]["range_m"][1] = 20
    validate_scene(extended)
    for key in ("tx", "rx", "lenses", "solver", "beams"):
        assert extended[key] == scene[key]


@pytest.mark.parametrize("operation", ["observe", "array_control"])
def test_fixed_lens_operations_cannot_implicitly_resynthesize(operation):
    scene = distant_focus_scene()
    scene["distant_focus"]["operation"] = operation
    with pytest.raises(ValueError, match="retained physical candidate"):
        validate_scene(scene)


def test_missing_and_unknown_protocol_settings_fail_closed():
    scene = distant_focus_scene()
    del scene["distant_focus"]["surface_samples"]
    with pytest.raises(ValueError, match="complete supported"):
        validate_scene(scene)
    scene = distant_focus_scene()
    scene["distant_focus"]["implicit_resynthesis"] = True
    with pytest.raises(ValueError, match="complete supported"):
        validate_scene(scene)


def test_far_field_preset_has_distinct_hardware_identity_and_directional_goal():
    focus = distant_focus_scene()
    collimation = validate_scene(distant_collimation_scene())
    assert focus["id"] != collimation["id"]
    assert focus["lenses"][0]["id"] != collimation["lenses"][0]["id"]
    assert collimation["distant_focus"]["operation"] == "collimation"
    assert collimation["beams"][0]["goal"]["kind"] == "collimation"
    assert collimation["distant_focus"]["observation_plane_z_m"] >= 250
    assert collimation["optimization"]["max_evaluations"] == 2
