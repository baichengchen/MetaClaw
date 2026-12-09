"""A CUDA plan is refused when the device cannot load the released kernel (GPU-CLOSURE B2, package GC-2).

The released FP64 kernel image is built for one GPU generation: compute capability 8.6
(rust/metaclaw-cuda-driver/assets/harp_fp64_sm86.ptx, ``.target sm_86``). The host's device row
carries ``"compute_capability": "<major>.<minor>"`` or null with ``"compute_capability_error"``
(rust/metaclaw-runtime/src/circuit_service/devices.rs). The planner refuses a device below 8.6
and a device whose capability it does not know, each with a sentence, and never plans the job on
CPU instead. Major and minor are compared as integers: 8.10 is above 8.6.
"""
import json
from pathlib import Path
import re

import pytest

pytest.importorskip("numpy", reason="Board library tests require numpy")
pytest.importorskip("shapely", reason="Board service requires shapely")

from metaclaw_board import harp_cost, service, settings
from metaclaw_board.harp_cost import compute_capability, estimate

FIXTURES = Path(__file__).parent / "fixtures"
GIB = 1 << 30
MISSING = object()   # the row has no compute_capability key at all (a host older than the key)
BELOW = "HARP CUDA device {}: compute capability {} is below 8.6, the target of the released FP64 kernel; choose device cpu"
UNKNOWN = "HARP CUDA device {}: compute capability is unknown; choose device cpu"
UNKNOWN_BECAUSE = "HARP CUDA device {}: compute capability is unknown ({}); choose device cpu"
NO_KEY = "the device row has no compute_capability"
NOT_A_CAPABILITY = "the device row gives {} as compute_capability, not the text <major>.<minor>"
NO_ROW = "HARP CUDA device {}: free device memory is unavailable; no CPU fallback"
# What the host writes when the tool refuses the field (report-GC-1.txt, R2): quotation marks and
# backslashes are part of the reason and are repeated as they are.
TOOL_REFUSAL = ('compute capability query: nvidia-smi reported a failure: '
                '"Field \\"compute_cap\\" is not a valid field to query."')


def board_input(device="cuda:0"):
    # The recorded native smoke request of test_harp_cost.py (native-smoke-2 and -3), on CUDA.
    return {
        "schema": "metahz.layout-em-input/2",
        "polygons": [
            {"id": "line", "layer": "signal", "holes_mm": [],
             "points_mm": [[0, -.275], [10, -.275], [10, .275], [0, .275]]},
            {"id": "ground", "layer": "ground", "holes_mm": [],
             "points_mm": [[-1, -1], [11, -1], [11, 1], [-1, 1]]},
        ],
        "ports": [{"id": f"P{i + 1}", "at_mm": [x, 0], "axis": "x", "width_mm": .55}
                  for i, x in enumerate([1, 9])],
        "vias": [],
        "substrate": {"bounds_mm": [-1, 11, -1, 1], "thickness_mm": .254,
                      "epsilon_r": 3.66, "loss_tangent": 0},
        "frequencies_hz": [2e9, 10e9, 20e9],
        "settings": {"max_cell_mm": .5, "duration_ns": 1, "air_padding_mm": .5,
                     "pml_cells": 4, "cpu_threads": 16, "max_wall_s": 3600,
                     "memory_limit_mb": 4096, "device": device},
    }


def row(capability=MISSING, ordinal=0, **more):
    out = {"ordinal": ordinal, "name": "stand-in CUDA board", "free_bytes": 24 * GIB, "total_bytes": 32 * GIB}
    if capability is not MISSING:
        out["compute_capability"] = capability
    out.update(more)
    return out


def refused(inventory, sentence, device="cuda:0"):
    """The plan is refused with exactly this sentence, stays a CUDA plan and still reports every mesh."""
    cost = estimate(board_input(device), strict=False, device_inventory=inventory)
    assert cost["violations"] == [sentence]
    assert not cost["admissible"]
    # No CPU fallback: the refused plan is still the CUDA plan that was asked for.
    assert cost["device"] == device
    assert cost["cell_steps_per_second"] == harp_cost.CELL_STEPS_PER_S_CUDA
    assert cost["throughput_measured_at_threads"] is None and cost["throughput_measured_at_cells"] == 3_128_000
    assert len(cost["grids"]) == 3 and all("device_memory_estimate_bytes" in grid for grid in cost["grids"])
    with pytest.raises(ValueError) as raised:
        estimate(board_input(device), device_inventory=inventory)
    assert str(raised.value) == sentence
    return cost


def admitted(inventory, device="cuda:0"):
    cost = estimate(board_input(device), device_inventory=inventory)
    assert cost["violations"] == [] and cost["admissible"]
    assert cost["device"] == device
    assert estimate(board_input(device), strict=False, device_inventory=inventory) == cost
    return cost


def test_the_planner_target_is_the_target_of_the_released_kernel_image():
    assert harp_cost.CUDA_KERNEL_TARGET == (8, 6)
    image = Path(__file__).parents[3] / "rust" / "metaclaw-cuda-driver" / "assets" / "harp_fp64_sm86.ptx"
    if not image.is_file():
        pytest.skip("the kernel image is not beside this copy of the package")
    with image.open(encoding="ascii", errors="replace") as lines:
        head = [next(lines, "") for _ in range(16)]
    targets = [re.fullmatch(r"\.target sm_(\d+)(\d)\s*", line) for line in head]
    targets = [(int(found[1]), int(found[2])) for found in targets if found]
    assert targets == [harp_cost.CUDA_KERNEL_TARGET]


# The seven values of GPU-CLOSURE B2, each with its sentence (None: admitted, no sentence).
B2 = [
    pytest.param("8.5", BELOW.format(0, "8.5"), id="8.5 refused"),
    pytest.param("8.6", None, id="8.6 admitted"),
    pytest.param("8.10", None, id="8.10 admitted"),
    pytest.param("12.0", None, id="12.0 admitted"),
    pytest.param(None, UNKNOWN.format(0), id="null refused"),
    pytest.param(MISSING, UNKNOWN_BECAUSE.format(0, NO_KEY), id="missing key refused"),
    pytest.param("8.6.1", UNKNOWN_BECAUSE.format(0, NOT_A_CAPABILITY.format("'8.6.1'")), id="unparsable refused"),
]


@pytest.mark.parametrize("capability,sentence", B2)
def test_the_seven_values_of_the_closure_text(capability, sentence):
    if sentence is None:
        cost = admitted([row(capability)])
        assert cost["device_inventory"]["compute_capability"] == capability
    else:
        cost = refused([row(capability)], sentence)
        known = capability if isinstance(capability, str) and capability.count(".") == 1 else None
        assert cost["device_inventory"]["compute_capability"] == known
    assert cost["device_inventory"]["kernel_compute_capability"] == "8.6"
    assert cost["device_inventory"]["name"] == "stand-in CUDA board"


def test_the_exact_sentences():
    assert BELOW.format(0, "8.5") == ("HARP CUDA device 0: compute capability 8.5 is below 8.6, "
                                      "the target of the released FP64 kernel; choose device cpu")
    assert UNKNOWN.format(0) == "HARP CUDA device 0: compute capability is unknown; choose device cpu"
    refused([row("8.5")], "HARP CUDA device 0: compute capability 8.5 is below 8.6, "
                          "the target of the released FP64 kernel; choose device cpu")
    refused([row(None)], "HARP CUDA device 0: compute capability is unknown; choose device cpu")
    refused([row()], "HARP CUDA device 0: compute capability is unknown "
                     "(the device row has no compute_capability); choose device cpu")
    refused([row("[N/A]")], "HARP CUDA device 0: compute capability is unknown (the device row gives '[N/A]' "
                            "as compute_capability, not the text <major>.<minor>); choose device cpu")


@pytest.mark.parametrize("capability", ["8.6", "8.7", "8.9", "8.10", "8.60", "8.100", "8.9999",
                                        "9.0", "10.0", "12.0", "12.1", "86.0", "100.0", "9999.9999"])
def test_major_and_minor_are_compared_as_integers_and_admitted(capability):
    # As text "10.0" and "100.0" sort below "8.6"; as one decimal number 8.10 reads 8.1, below 8.6.
    assert compute_capability(row(capability))[0] >= harp_cost.CUDA_KERNEL_TARGET
    admitted([row(capability)])


@pytest.mark.parametrize("capability", ["0.0", "0.9999", "1.0", "5.2", "6.1", "6.10", "7.0", "7.5",
                                        "7.10", "7.86", "7.9999", "8.0", "8.1", "8.5"])
def test_major_and_minor_are_compared_as_integers_and_refused(capability):
    # "7.10" and "7.86" are above 8.6 by their minor alone; "6.10" is above "6.1" and still below.
    refused([row(capability)], BELOW.format(0, capability))


def test_every_admitted_capability_gives_the_same_plan():
    costs = [admitted([row(capability)]) for capability in ("8.6", "8.10", "12.0")]
    for cost in costs:
        assert cost["device_inventory"].pop("compute_capability") in ("8.6", "8.10", "12.0")
    assert costs[0] == costs[1] == costs[2]


@pytest.mark.parametrize("reason", [
    TOOL_REFUSAL,
    "compute capability query: nvidia-smi did not answer within 3 s",
    "nvidia-smi listed no compute capability for device 0",
    'nvidia-smi gave "[N/A]" as the compute capability of device 0, which is not <major>.<minor>',
])
def test_an_unknown_capability_carries_the_reason_of_the_row(reason):
    refused([row(None, compute_capability_error=reason)], UNKNOWN_BECAUSE.format(0, reason))


@pytest.mark.parametrize("reason", [MISSING, None, "", "   ", 3, ["nvidia-smi reported a failure"], {"reason": "x"}])
def test_a_null_capability_without_a_usable_reason_keeps_the_plain_sentence(reason):
    more = {} if reason is MISSING else {"compute_capability_error": reason}
    refused([row(None, **more)], UNKNOWN.format(0))


def test_a_reason_is_repeated_trimmed_and_bounded():
    refused([row(None, compute_capability_error="  the tool said no \n")], UNKNOWN_BECAUSE.format(0, "the tool said no"))
    long = "x" * 5000
    refused([row(None, compute_capability_error=long)], UNKNOWN_BECAUSE.format(0, "x" * 1024))


def test_a_reason_is_never_read_as_a_capability_and_a_known_capability_needs_none():
    # The reason is text to repeat. A well-formed capability inside it changes nothing.
    refused([row(None, compute_capability_error="12.0")], UNKNOWN_BECAUSE.format(0, "12.0"))
    cost = admitted([row("12.0", compute_capability_error="a reason beside a known capability is not used")])
    assert cost["device_inventory"]["compute_capability"] == "12.0"


UNPARSABLE_TEXT = ["", " ", ".", "8", "12", "8.", ".6", "8..6", "8.6.1", " 8.6", "8.6 ", "8. 6", "8 .6", "8.6\n",
                   "+8.6", "-8.6", "8.-6", "8.06", "08.6", "00.0", "8,6", "8_0.6", "0x8.6", "8.6e0", "1e1.0",
                   "[N/A]", "N/A", "twelve", "null", "12345.0", "8.12345", "８.６", "8.²", "٨.٦"]


@pytest.mark.parametrize("capability", UNPARSABLE_TEXT, ids=[ascii(text) for text in UNPARSABLE_TEXT])
def test_text_that_is_not_major_dot_minor_is_unknown(capability):
    assert compute_capability(row(capability))[0] is None
    cost = refused([row(capability)], UNKNOWN_BECAUSE.format(0, NOT_A_CAPABILITY.format(repr(capability))))
    assert cost["device_inventory"]["compute_capability"] is None


@pytest.mark.parametrize("capability,shown", [
    (8.6, "a number"), (12.0, "a number"), (12, "a number"), (86, "a number"), (0, "a number"),
    (float("nan"), "a number"), (float("inf"), "a number"), (10**400, "a number"),
    (True, "a boolean"), (False, "a boolean"),
    (["8", "6"], "a list"), ([8, 6], "a list"), ([], "a list"),
    ({"major": 8, "minor": 6}, "an object"), ({}, "an object"),
    ((8, 6), "a value"), (b"8.6", "a value"),
])
def test_a_value_that_is_not_text_is_unknown_and_never_a_number(capability, shown):
    # A number cannot tell 8.1 from 8.10, so it is not read as a capability at all.
    assert compute_capability(row(capability))[0] is None
    refused([row(capability)], UNKNOWN_BECAUSE.format(0, NOT_A_CAPABILITY.format(shown)))


def test_long_text_is_shown_bounded():
    text = "9" * 300
    shown = repr("9" * 64) + "..."
    refused([row(text)], UNKNOWN_BECAUSE.format(0, NOT_A_CAPABILITY.format(shown)))


def test_the_sentence_names_the_requested_device_and_reads_only_its_row():
    inventory = [row("12.0", ordinal=0), row("7.5", ordinal=1), row(None, ordinal=2), row(ordinal=3)]
    admitted(inventory, "cuda:0")
    admitted(inventory, "cuda")
    assert refused(inventory, BELOW.format(1, "7.5"), "cuda:1")["device_inventory"]["ordinal"] == 1
    refused(inventory, UNKNOWN.format(2), "cuda:2")
    refused(inventory, UNKNOWN_BECAUSE.format(3, NO_KEY), "cuda:3")
    # A device without a row keeps the frozen sentence; nothing is said about a capability.
    cost = refused(inventory, NO_ROW.format(4), "cuda:4")
    assert cost["device_inventory"] == {"ordinal": 4, "name": None, "free_bytes": None}


@pytest.mark.parametrize("inventory", [None, []])
def test_no_device_row_keeps_the_frozen_sentence(inventory):
    refused(inventory, NO_ROW.format(0))


def test_the_capability_sentence_stands_before_the_memory_sentence_and_both_are_given():
    needed = admitted([row("12.0")])["grids"][-1]["device_memory_estimate_bytes"]
    for capability, sentence in (("8.5", BELOW.format(0, "8.5")), (None, UNKNOWN.format(0))):
        small = row(capability, free_bytes=needed - 1)
        cost = estimate(board_input(), strict=False, device_inventory=[small])
        assert cost["violations"][0] == sentence
        assert len(cost["violations"]) == 2 and f"free device memory is {needed - 1} bytes; no CPU fallback" in cost["violations"][1]
        with pytest.raises(ValueError) as raised:
            estimate(board_input(), device_inventory=[small])
        assert str(raised.value) == sentence


# A row whose memory fields are not integers does not come from the host (it writes integers, and
# the page refuses such a row before it plans). Its sentence is listed after the capability sentence,
# not instead of it (review of GC-2, finding 2).
FREE_FIELD = "HARP free device memory bytes must be an integer in [0, 18446744073709551615]"
TOTAL_FIELD = "HARP total device memory bytes must be an integer in [{}, 18446744073709551615]"
FREE = 24 * GIB    # free_bytes of row(): the lower bound the total is held to
NOT_BYTES = {
    "free_bytes": [MISSING, None, "many", str(FREE), 1.5, float(FREE), True, -1, 2**64, [FREE]],
    "total_bytes": [MISSING, None, "many", str(32 * GIB), 1.5, float(32 * GIB), True, -1, FREE - 1, 2**64, [32 * GIB]],
}
FIELD_SENTENCE = {"free_bytes": FREE_FIELD, "total_bytes": TOTAL_FIELD.format(FREE)}
MEMORY_CASES = [pytest.param(field, value, id=f"{field} {'missing' if value is MISSING else repr(value)}")
                for field, values in NOT_BYTES.items() for value in values]


def memory_row(capability, field, value, **more):
    out = row(capability, **more)
    if value is MISSING:
        del out[field]
    else:
        out[field] = value
    return out


def test_the_exact_memory_field_sentences():
    assert FIELD_SENTENCE == {
        "free_bytes": "HARP free device memory bytes must be an integer in [0, 18446744073709551615]",
        "total_bytes": "HARP total device memory bytes must be an integer in [25769803776, 18446744073709551615]"}


@pytest.mark.parametrize("field,value", MEMORY_CASES)
@pytest.mark.parametrize("capability,more,sentence,echo", [
    pytest.param(None, {}, UNKNOWN.format(0), None, id="null"),
    pytest.param(None, {"compute_capability_error": TOOL_REFUSAL}, UNKNOWN_BECAUSE.format(0, TOOL_REFUSAL), None,
                 id="null with the host's reason"),
    pytest.param(MISSING, {}, UNKNOWN_BECAUSE.format(0, NO_KEY), None, id="missing key"),
    pytest.param("8.5", {}, BELOW.format(0, "8.5"), "8.5", id="below"),
])
def test_a_memory_field_that_is_not_an_integer_does_not_hide_the_capability_sentence(
        capability, more, sentence, echo, field, value):
    bad = memory_row(capability, field, value, **more)
    cost = estimate(board_input(), strict=False, device_inventory=[bad])
    # Both reasons, the capability first; before the repair the second was raised and the first lost.
    assert cost["violations"] == [sentence, FIELD_SENTENCE[field]]
    assert not cost["admissible"]
    assert cost["device"] == "cuda:0" and cost["cell_steps_per_second"] == harp_cost.CELL_STEPS_PER_S_CUDA
    assert len(cost["grids"]) == 3 and all("device_memory_estimate_bytes" in grid for grid in cost["grids"])
    # Without a usable free value no per-mesh device memory or fence check is made, and none is reported as made.
    assert not any("max_concurrent_contexts" in grid or "estimated_cuda_fence_s" in grid for grid in cost["grids"])
    assert cost["device_inventory"] == {"ordinal": 0, "name": "stand-in CUDA board", "free_bytes": None,
                                        "total_bytes": None, "compute_capability": echo,
                                        "kernel_compute_capability": "8.6"}
    # A library caller gets the first reason, which is the capability.
    with pytest.raises(ValueError) as raised:
        estimate(board_input(), device_inventory=[bad])
    assert str(raised.value) == sentence


@pytest.mark.parametrize("field,value", MEMORY_CASES)
@pytest.mark.parametrize("capability", ["8.6", "12.0"])
def test_a_memory_field_that_is_not_an_integer_refuses_a_capable_device_too(capability, field, value):
    # Never admitted: the capability alone does not make such a row usable.
    bad = memory_row(capability, field, value)
    cost = estimate(board_input(), strict=False, device_inventory=[bad])
    assert cost["violations"] == [FIELD_SENTENCE[field]]
    assert not cost["admissible"] and cost["device"] == "cuda:0"
    assert cost["device_inventory"]["free_bytes"] is None and cost["device_inventory"]["total_bytes"] is None
    assert cost["device_inventory"]["compute_capability"] == capability
    # A library caller gets the sentence it got before GC-2, as the same exception.
    with pytest.raises(ValueError) as raised:
        estimate(board_input(), device_inventory=[bad])
    assert str(raised.value) == FIELD_SENTENCE[field]


def test_a_total_equal_to_the_free_value_is_a_usable_row():
    # The bound of the total is the free value itself, inclusive; the checks then run as ever.
    cost = admitted([row("12.0", total_bytes=FREE)])
    assert cost["device_inventory"]["free_bytes"] == FREE and cost["device_inventory"]["total_bytes"] == FREE
    assert all("estimated_cuda_fence_s" in grid for grid in cost["grids"])


def test_only_the_requested_device_s_memory_fields_are_read():
    inventory = [row("12.0", ordinal=0), memory_row(None, "free_bytes", "many", ordinal=1)]
    admitted(inventory, "cuda:0")
    cost = estimate(board_input("cuda:1"), strict=False, device_inventory=inventory)
    assert cost["violations"] == [UNKNOWN.format(1), FREE_FIELD]


def test_a_cpu_plan_never_reads_the_memory_fields_either():
    cpu = estimate(board_input("cpu"))
    for inventory in ([memory_row(None, "free_bytes", "many")], [memory_row("12.0", "total_bytes", MISSING)]):
        assert estimate(board_input("cpu"), device_inventory=inventory) == cpu


def test_a_cpu_plan_never_reads_the_device_rows():
    cpu = estimate(board_input("cpu"))
    for inventory in ([row("7.5")], [row(None)], [row()], [row("12.0")]):
        assert estimate(board_input("cpu"), device_inventory=inventory) == cpu
    assert cpu["admissible"] and cpu["device"] == "cpu" and cpu["device_inventory"] is None


# The same refusals through the board service's plan route, as the page receives them.
PAYLOAD = {"net": "RF", "maximum_wall_seconds": 604800, "maximum_artifact_bytes": 1 << 30}


@pytest.fixture
def app(monkeypatch):
    # The two machine probes of RS-4 are replaced, so that the plan does not depend on this machine.
    monkeypatch.setattr(service, "physical_memory_bytes", lambda: 767 * GIB)
    monkeypatch.setattr(service, "logical_cpus", lambda: 112)
    return service.App(FIXTURES / "fx_line.kicad_pcb")


def service_plan(app, tmp_path, inventory, **named):
    return app.harp_plan({**PAYLOAD, "settings": {"max_cell_mm": 1, **named}, "device_inventory": inventory}, tmp_path)


def test_the_service_default_device_is_cuda_so_the_rule_meets_every_default_plan():
    assert settings.HARP_DEFAULTS["device"] == "cuda:0"


@pytest.mark.parametrize("capability", ["8.6", "8.10", "12.0"])
def test_the_service_admits_a_plan_on_a_device_at_or_above_the_target(app, tmp_path, capability):
    result = service_plan(app, tmp_path, [row(capability)])
    assert result["admissible"], result["violations"]
    assert result["violations"] == []
    assert result["request"]["input"]["settings"]["device"] == "cuda:0"
    assert result["cost"]["device_inventory"]["compute_capability"] == capability


@pytest.mark.parametrize("inventory,sentence", [
    ([row("8.5")], BELOW.format(0, "8.5")),
    ([row(None)], UNKNOWN.format(0)),
    ([row(None, compute_capability_error=TOOL_REFUSAL)], UNKNOWN_BECAUSE.format(0, TOOL_REFUSAL)),
    ([row()], UNKNOWN_BECAUSE.format(0, NO_KEY)),
    ([row("8.6.1")], UNKNOWN_BECAUSE.format(0, NOT_A_CAPABILITY.format("'8.6.1'"))),
    ([row(8.6)], UNKNOWN_BECAUSE.format(0, NOT_A_CAPABILITY.format("a number"))),
], ids=["below", "null", "null with the host's reason", "missing key", "unparsable text", "a number"])
def test_the_service_refuses_with_the_sentence_and_does_not_fall_back_to_cpu(app, tmp_path, inventory, sentence):
    result = service_plan(app, tmp_path, inventory)
    assert not result["admissible"]
    assert result["violations"] == [sentence]
    # The refused plan is still the CUDA request that was asked for; nothing was replanned on CPU.
    assert result["request"]["input"]["settings"]["device"] == "cuda:0"
    assert result["cost"]["device"] == "cuda:0" and not result["cost"]["admissible"]
    assert result["cost"]["cell_steps_per_second"] == settings.HARP_DEFAULTS["cell_steps_per_s_cuda"]
    # The reader's own choice of CPU is admitted with the same rows: the sentence's way out works.
    cpu = service_plan(app, tmp_path, inventory, device="cpu")
    assert cpu["admissible"], cpu["violations"]
    assert cpu["request"]["input"]["settings"]["device"] == "cpu" and cpu["cost"]["device_inventory"] is None


@pytest.mark.parametrize("capability,more,first", [
    (None, {"compute_capability_error": TOOL_REFUSAL}, UNKNOWN_BECAUSE.format(0, TOOL_REFUSAL)),
    ("8.5", {}, BELOW.format(0, "8.5")),
    ("12.0", {}, None),
], ids=["null with the host's reason", "below", "capable"])
@pytest.mark.parametrize("field,value", [("free_bytes", "many"), ("free_bytes", MISSING), ("total_bytes", 1.5),
                                         ("total_bytes", FREE - 1)],
                         ids=["free is text", "free is missing", "total is a fraction", "total below free"])
def test_the_service_lists_a_memory_field_that_is_not_an_integer_beside_the_capability(
        app, tmp_path, capability, more, first, field, value):
    inventory = [memory_row(capability, field, value, **more)]
    result = service_plan(app, tmp_path, inventory)
    assert not result["admissible"]
    assert result["violations"] == [sentence for sentence in (first, FIELD_SENTENCE[field]) if sentence]
    # The plan is still the CUDA request with its meshes (before the repair: only the memory sentence, cost null).
    assert result["request"]["input"]["settings"]["device"] == "cuda:0"
    assert result["cost"]["device"] == "cuda:0" and not result["cost"]["admissible"]
    assert len(result["cost"]["grids"]) == 3
    assert result["cost"]["device_inventory"]["free_bytes"] is None
    json.dumps(result, allow_nan=False)
    cpu = service_plan(app, tmp_path, inventory, device="cpu")
    assert cpu["admissible"], cpu["violations"]


def test_a_real_worker_process_gives_the_sentences_as_the_host_forwards_them(tmp_path):
    """Through real pipes, in the launch form of tests/test_worker.py: the reply the host passes to the page."""
    from .test_worker import PipeWorker
    worker = PipeWorker(tmp_path / "pipe-data")
    try:
        route = "boards/" + worker.upload()["id"] + "/harp-plan"
        # The worker reads the real machine (RS-4). Both budgets are named and small (the boundary mesh of
        # this board needs about 6.8 GiB), so any machine with 8 GiB to give plans the same request.
        body = {"net": "RF", "attempt": 0, "maximum_wall_seconds": 604800, "maximum_artifact_bytes": 1 << 30,
                "settings": {"device": "cuda:0", "max_cell_mm": 1, "memory_limit_mb": 8192, "cpu_threads": 1}}
        result = worker.request("POST", route, {**body, "device_inventory": [row("12.0")]})
        assert result["admissible"] is True and result["violations"] == []
        assert result["cost"]["device_inventory"]["compute_capability"] == "12.0"
        for inventory, sentence in (
                ([row("8.5")], BELOW.format(0, "8.5")),
                ([row(None, compute_capability_error=TOOL_REFUSAL)], UNKNOWN_BECAUSE.format(0, TOOL_REFUSAL)),
                ([row()], UNKNOWN_BECAUSE.format(0, NO_KEY))):
            result = worker.request("POST", route, {**body, "device_inventory": inventory})
            assert result["admissible"] is False and result["violations"] == [sentence]
            assert result["request"]["input"]["settings"]["device"] == "cuda:0"
            assert result["cost"]["device"] == "cuda:0"
    finally:
        worker.close()
