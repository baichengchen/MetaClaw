"""Pure-Python bounds of shape trees and the additive BrepModel editing methods (no kernel)."""
import math

import pytest

from metaclaw_core import geometry as g
from metaclaw_core.geometry.model import bounds


def close(a, b, tol=1e-9):
    return a is not None and len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))


def test_primitive_bounds_are_exact():
    assert close(bounds(g.box((1, 2, 3), (4, 5, 6))), [1, 2, 3, 5, 7, 9])
    assert close(bounds(g.cylinder((0, 0, -1), 2, 3)), [-2, -2, -1, 2, 2, 2])
    assert close(bounds(g.cylinder((1, 0, 0), 0.5, 4, "x")), [1, -0.5, -0.5, 5, 0.5, 0.5])
    assert close(bounds(g.cylinder((0, 1, 0), 0.5, 4, "y")), [-0.5, 1, -0.5, 0.5, 5, 0.5])
    assert close(bounds(g.sphere((1, 1, 1), 2)), [-1, -1, -1, 3, 3, 3])
    assert close(bounds(g.prism([(0, 0), (3, 0), (1, 2)], 0.5, 0.25)), [0, 0, 0.5, 3, 2, 0.75])
    assert close(bounds(g.trace([(0, 0), (10, 0)], 1.0, 0.5, 0.035)), [0, -0.5, 0.5, 10, 0.5, 0.535])


def test_wire_bounds_are_exact_for_straight_and_mitred_wires():
    assert close(bounds(g.wire([(0, 0, 0), (0, 0, 5)], 0.5)), [-0.5, -0.5, 0, 0.5, 0.5, 5])
    # A right-angle bend: the joint section is an ellipse with semi-axis r / cos(45 deg) in the bend plane,
    # whose outer corner reaches (x, y) = (r, -r) beyond the joint at (0, 0): the outer edges meet there.
    r = 0.5
    b = bounds(g.wire([(-5, 0, 0), (0, 0, 0), (0, 5, 0)], r))
    assert close(b, [-5, -r, -r, r, 5, r])
    # The tube is the hull of its sections, so these bounds equal the outer edge lines of the bend.
    tilted = bounds(g.wire([(0, 0, 0), (3, 4, 0)], 1.0))
    assert close(tilted, [-0.8, -0.6, -1, 3.8, 4.6, 1])


def test_transforms_and_booleans():
    base = g.box((0, 0, 0), (2, 2, 2))
    assert close(bounds(g.translate(base, (1, -1, 3))), [1, -1, 3, 3, 1, 5])
    turned = bounds(g.rotate(base, (0, 0, 0), (0, 0, 1), 90))
    assert close(turned, [-2, 0, 0, 0, 2, 2], 1e-12)
    diagonal = bounds(g.rotate(base, (1, 1, 0), (0, 0, 1), 45))
    half = math.sqrt(2)
    assert close(diagonal, [1 - half, 1 - half, 0, 1 + half, 1 + half, 2], 1e-12)
    other = g.box((1, 1, 1), (3, 3, 3))
    assert close(bounds(g.union(base, other)), [0, 0, 0, 4, 4, 4])
    assert close(bounds(g.intersection(base, other)), [1, 1, 1, 2, 2, 2])
    assert bounds(g.intersection(base, g.box((5, 5, 5), (1, 1, 1)))) is None
    assert close(bounds(g.difference(base, other)), [0, 0, 0, 2, 2, 2])
    assert close(bounds(g.translate(g.union(base, other), (1, 0, 0))), [1, 0, 0, 5, 4, 4])
    with pytest.raises(g.ModelError):
        bounds({"op": "box", "min": [0, 0, 0], "size": [0, 1, 1]})


def test_use_material_remove_replace_and_set_material():
    model = g.BrepModel("edit")
    model.use_material("ro4350").use_material("pec").use_material("copper")
    assert model.materials["ro4350"] == {"epsilon_r": 3.66, "mu_r": 1.0, "loss_tangent": 0.004}
    assert "pec" not in model.materials and model.materials["copper"]["conductivity_s_m"] == 5.8e7
    with pytest.raises(g.ModelError, match="unknown material 'nope'"):
        model.use_material("nope")
    model.add_part("sub", g.box((0, 0, 0), (1, 1, 1)), role="dielectric", material="ro4350")
    model.add_part("top", g.box((0, 0, 1), (1, 1, 0.1)), role="conductor", material="copper")
    model.replace_shape("top", g.box((0, 0, 1), (2, 1, 0.1)))
    assert model.parts[1]["shape"]["size"] == [2, 1, 0.1]
    with pytest.raises(g.ModelError):
        model.replace_shape("top", {"op": "box", "min": [0, 0, 0], "size": [-1, 1, 1]})
    with pytest.raises(g.ModelError, match="needs a declared material"):
        model.set_part_material("sub", "fr4_epoxy")
    model.use_material("fr4_epoxy").set_part_material("sub", "fr4_epoxy")
    model.remove_part("top")
    assert [p["id"] for p in model.parts] == ["sub"]
    with pytest.raises(g.ModelError, match="no part 'top'"):
        model.remove_part("top")
    assert g.BrepModel.from_dict(model.to_dict()).parts[0]["material"] == "fr4_epoxy"
