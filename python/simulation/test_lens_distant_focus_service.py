"""Admission tests, independent of the expensive demonstration campaign."""
import copy

import numpy as np
import pytest

from metaclaw_core.lens_contract import distant_focus_scene
from simulation.lens_service import _validate_distant_fields, validate_request


def test_protocol_action_cannot_be_native_or_implicit_preview():
    request = {"scene": distant_focus_scene(), "action": "distant_focus", "solver": "analytical"}
    assert validate_request(request)["action"] == "distant_focus"
    for solver in ("pngf", "hybrid"):
        with pytest.raises(ValueError, match="analytical"):
            validate_request({**request, "solver": solver})
    for action in ("preview", "evaluate", "optimize"):
        with pytest.raises(ValueError, match="bounded distant_focus"):
            validate_request({**request, "action": action})


def test_dense_artifact_is_bound_to_identity_shape_and_finite_samples(tmp_path):
    fields = np.array([[1+2j, 3-4j]])
    result = {"run_id": "012345678abc", "candidate_id": "physical-lens",
              "distant_focus": {"field_artifact": {
                  "name": "distant-focus.npz", "run_id": "012345678abc", "candidate_id": "physical-lens",
                  "arrays": [{"name": "xy_field", "shape": [1, 2], "dtype": "complex128"}]}}}
    def write(values=fields, identity="physical-lens"):
        np.savez_compressed(tmp_path/"distant-focus.npz", schema="metahz.lens-distant-focus-fields/v1",
                            run_id="012345678abc", candidate_id=identity, xy_field=values)
    write()
    _validate_distant_fields(tmp_path, result)
    write(identity="different-lens")
    with pytest.raises(ValueError, match="different run or candidate"):
        _validate_distant_fields(tmp_path, result)
    write(np.array([[complex(float("nan"), 0), 1j]]))
    with pytest.raises(ValueError, match="samples differ"):
        _validate_distant_fields(tmp_path, result)
    write()
    changed = copy.deepcopy(result)
    changed["distant_focus"]["field_artifact"]["arrays"][0]["shape"] = [2, 1]
    with pytest.raises(ValueError, match="samples differ"):
        _validate_distant_fields(tmp_path, changed)
