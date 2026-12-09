"""Independent analytic contracts for wave assembly (no S-to-Y oracle)."""
from copy import deepcopy
import numpy as np
import pytest

from metaclaw_board import network
from metaclaw_board.sblock import SBlock

F = np.array([1e8, 1e9, 4e9])


def port(node, ref="plane", **more):
    return {"node": node, "net": node, "land_owner": "land:" + node,
            "reference_conductor": ref, **more}


def block(name, nodes, s, z=50., **kwargs):
    value = np.asarray(s, complex)
    if value.ndim == 2:
        value = np.repeat(value[None], len(F), axis=0)
    return SBlock(name, kwargs.pop("model_kind", "short"), kwargs.pop("freqs", F), value,
                  [port(n) for n in nodes], z, kwargs.pop("evidence_class", "ideal"),
                  "Analytic test element", **kwargs)


def series(name, nodes, z):
    z = np.broadcast_to(np.asarray(z, complex), (len(F),))
    values = np.zeros((len(F), 2, 2), complex)
    values[:, 0, 0] = values[:, 1, 1] = z / (100 + z)
    values[:, 0, 1] = values[:, 1, 0] = 100 / (100 + z)
    return block(name, nodes, values)


def test_ideal_through_zero_ohm_and_independent_series_cascade():
    a = series("R", ["in", "middle"], 17)
    short = series("zero", ["middle", "next"], 0)
    c = series("C", ["next", "out"], 1 / (2j * np.pi * F * 1e-7))
    result = network.assemble([a, short, c], ["in", "out"])
    expected = series("expected", ["in", "out"], 17 + 1 / (2j * np.pi * F * 1e-7))
    np.testing.assert_allclose(result.s, expected.s, rtol=0, atol=1e-14)
    assert result.metadata["assembly"]["maximum_condition"] < 1e8
    assert "not the Rust" in " ".join(result.limitations)


def test_shared_three_way_junction_is_not_pairwise_discarded():
    arms = [series(str(i), [name, "center"], 0) for i, name in enumerate(["A", "B", "C"])]
    result = network.assemble(arms, ["C", "A", "B"], report_ohms=[100, 50, 25])
    y = 1 / np.array([100, 50, 25.])
    expected = 2 * np.sqrt(y[:, None] * y[None, :]) / y.sum() - np.eye(3)
    np.testing.assert_allclose(result.s, np.repeat(expected[None], len(F), axis=0), atol=1e-14)
    assert [p["node"] for p in result.ports] == ["C", "A", "B"]
    assert result.metadata["assembly"]["reference_reconciliation"]


def test_termination_and_dangling_ports_are_explicit():
    b = series("R", ["in", "out"], 25)
    r = network.assemble([b], ["in"], terminations={"out": 0})
    np.testing.assert_allclose(r.s[:, 0, 0], 25 / 125, atol=1e-15)
    r = network.assemble([b], ["in"], terminations={"out": 1})
    np.testing.assert_allclose(r.s[:, 0, 0], 1, atol=1e-15)
    assert len(network.assemble([b], ["in"]).ports) == 2
    with pytest.raises(ValueError, match="both exposed and terminated"):
        network.assemble([b], ["in"], terminations={"in": 0})


def test_shared_reference_mismatch_names_both_sides():
    a, b = series("a", ["in", "mid"], 0), series("b", ["mid", "out"], 0)
    b.ports[0]["reference_conductor"] = "different-plane"
    with pytest.raises(ValueError, match="plane.*different-plane|different-plane.*plane"):
        network.assemble([a, b])


def test_every_merged_pad_seam_is_validated():
    b = series("a", ["in", "out"], 0)
    b.ports[0]["seams"] = [deepcopy(b.ports[0]), port("in-second", "other-plane")]
    with pytest.raises(ValueError, match="plane.*other-plane"):
        network.assemble([b])


def test_separate_per_pad_mappings_connect_to_one_terminal():
    a = series("a", ["in", "merged-first"], 0)
    a.ports[1]["seams"] = [port("merged-first"), port("merged-second", net="merged-first")]
    b = series("b", ["merged-second", "out"], 13)
    b.ports[0]["net"] = "merged-first"
    result = network.assemble([a, b], ["in", "out"])
    np.testing.assert_allclose(result.s, b.s, atol=1e-15)


def test_frequency_reconciliation_requires_explicit_vendor_action():
    off_grid = block("vendor", ["A", "B"], np.zeros((2, 2, 2)), freqs=[1e8, 4e9],
                     model_kind="touchstone", evidence_class="vendor_data")
    with pytest.raises(ValueError, match="re-solve on the board grid"):
        network.assemble([off_grid], board_freqs=F)
    result = network.assemble([off_grid], board_freqs=F, interpolate_vendor=True)
    assert result.metadata["assembly"]["interpolation"][0]["label"] == "interpolated vendor data"
    assert np.array_equal(off_grid.freqs, [1e8, 4e9])
    with pytest.raises(ValueError, match="extrapolation"):
        network.assemble([off_grid], board_freqs=[1e7, 1e9], interpolate_vendor=True)
    off_grid.evidence_class = "field_converged"
    with pytest.raises(ValueError, match="no implicit interpolation"):
        network.assemble([off_grid], board_freqs=F, interpolate_vendor=True)


def test_sblock_serialization_and_preassembly_checks():
    b = block("HARP", ["A", "B"], [[0, 1.00005], [1.00005, 0]], model_kind="harp_planar",
              evidence_class="field_unconverged", source={"mesh_verdict": "unconverged", "failed_checks": ["mesh"]})
    assert b.validate()["passivity"]["limit"] == 1.001
    assert "Volumetric FDTD" in b.engine_statement
    assert b.checks()["field_verdict"]["mesh_verdict"] == "unconverged"
    restored = SBlock.from_json(b.to_json())
    np.testing.assert_array_equal(restored.s, b.s)
    b.s[0, 0, 1] = 1.002
    with pytest.raises(ValueError, match="passivity"):
        b.validate()
    b.s[0, 0, 1] = complex(float("nan"), 0)
    assert not b.checks()["finite"]["passed"]


def test_ill_conditioned_feedback_is_refused():
    # Disconnected hidden unit-reflection mode cannot be assigned a unique wave.
    s = np.diag([0., 1.])
    b = block("singular", ["in", "closed"], s)
    with pytest.raises(ValueError, match="condition limit"):
        network.assemble([b], ["in"], terminations={"closed": 1})


def test_passivity_uses_singular_value_not_largest_entry():
    b = block("active-combination", ["A", "B"], np.full((2, 2), .8))
    assert b.checks()["passivity"]["maximum_singular_value"] == pytest.approx(1.6)
    with pytest.raises(ValueError, match="passivity"):
        network.assemble([b])
