"""A HARP plan's memory and thread budgets fit the machine it is planned on (release package RS-4).

The defaults (settings.HARP_DEFAULTS) and the native ceilings (harp_cost.MAX_MEMORY_MB, MAX_THREADS)
stay as they are. A budget the request does not name is the smaller of its default and the machine's
number; a named budget above the machine's number is a plan violation. The two probes are replaced
here, so no test depends on the machine that runs it except the last one, which reads the real probes.
"""
from pathlib import Path
import re
import sys

import pytest

pytest.importorskip("numpy", reason="Board service requires numpy")
pytest.importorskip("shapely", reason="Board service requires shapely")

from metaclaw_board import harp_cost, service, settings

FIXTURES = Path(__file__).parent / "fixtures"
PAYLOAD = {"net": "RF", "maximum_wall_seconds": 604800, "maximum_artifact_bytes": 1 << 30}
GIB = 1 << 30
MACHINE_NOTE = re.compile(r"this machine")


@pytest.fixture
def app():
    return service.App(FIXTURES / "fx_line.kicad_pcb")


def probe(monkeypatch, memory_bytes, cpus):
    monkeypatch.setattr(service, "physical_memory_bytes", lambda: memory_bytes)
    monkeypatch.setattr(service, "logical_cpus", lambda: cpus)


def plan(app, tmp_path, **named):
    return app.harp_plan({**PAYLOAD, "settings": {"device": "cpu", "max_cell_mm": 1, **named}}, tmp_path)


def budgets(result):
    native = result["request"]["input"]["settings"]
    return native["memory_limit_mb"], native["cpu_threads"]


def test_defaults_and_native_ceilings_stay_as_they_are(app, monkeypatch):
    probe(monkeypatch, 16 * GIB, 8)
    assert settings.HARP_DEFAULTS["memory_limit_mb"] == 65536 and settings.HARP_DEFAULTS["cpu_threads"] == 16
    assert harp_cost.MAX_MEMORY_MB == 65536 and harp_cost.MAX_THREADS == 56
    # What the page reads as defaults is the portable table, not this machine's numbers.
    assert app.board_json()["defaults"]["harp_settings"] == settings.HARP_DEFAULTS


def test_small_machine_gets_budgets_it_has(app, monkeypatch, tmp_path):
    probe(monkeypatch, 16 * GIB, 8)
    result = plan(app, tmp_path)
    assert result["admissible"], result["violations"]
    assert budgets(result) == (14745, 8)
    assert result["cost"]["cpu_threads"] == 8
    # 8 threads are planned at half the 16-thread throughput: the wall estimate follows the machine.
    assert result["cost"]["cell_steps_per_second"] == pytest.approx(settings.HARP_DEFAULTS["cell_steps_per_s_at_16_threads"] / 2)
    notes = [note for note in result["notes"] if MACHINE_NOTE.search(note)]
    assert len(notes) == 2
    assert any("memory_limit_mb" in note and "14745" in note and "65536" in note and "16384" in note for note in notes)
    assert any("cpu_threads" in note and "8" in note and "16" in note for note in notes)


def test_large_machine_keeps_the_defaults_and_the_request_identity(app, monkeypatch, tmp_path):
    probe(monkeypatch, 767 * GIB, 112)
    result = plan(app, tmp_path)
    assert result["admissible"], result["violations"]
    assert budgets(result) == (65536, 16)
    assert not [note for note in result["notes"] if MACHINE_NOTE.search(note)]
    # The same request, and so the same job identity, as naming the two defaults outright.
    named = plan(app, tmp_path, memory_limit_mb=65536, cpu_threads=16)
    assert named["request"] == result["request"]
    assert named["client_request_id"] == result["client_request_id"]


def test_named_memory_above_the_machine_is_refused_with_both_numbers(app, monkeypatch, tmp_path):
    probe(monkeypatch, 16 * GIB, 8)
    result = plan(app, tmp_path, memory_limit_mb=65536)
    assert not result["admissible"] and result["request"] is None and result["client_request_id"] is None
    assert len(result["violations"]) == 1
    sentence = result["violations"][0]
    assert "memory_limit_mb" in sentence and "65536" in sentence and "14745" in sentence


def test_named_threads_above_the_machine_are_refused_with_both_numbers(app, monkeypatch, tmp_path):
    probe(monkeypatch, 16 * GIB, 8)
    result = plan(app, tmp_path, cpu_threads=16)
    assert not result["admissible"] and result["request"] is None
    sentence = result["violations"][0]
    assert "cpu_threads" in sentence and re.search(r"\b16\b", sentence) and re.search(r"\b8\b", sentence)
    # Both named budgets above the machine: each is named in the refusal.
    both = plan(app, tmp_path, cpu_threads=16, memory_limit_mb=65536)["violations"]
    assert len(both) == 1 and "memory_limit_mb" in both[0] and "cpu_threads" in both[0]


@pytest.mark.parametrize("named", [{"memory_limit_mb": 14745, "cpu_threads": 8},
                                   {"memory_limit_mb": 8192, "cpu_threads": 4}])
def test_named_budgets_within_the_machine_are_used_as_named(app, monkeypatch, tmp_path, named):
    probe(monkeypatch, 16 * GIB, 8)
    result = plan(app, tmp_path, **named)
    assert result["admissible"], result["violations"]
    assert budgets(result) == (named["memory_limit_mb"], named["cpu_threads"])
    assert not [note for note in result["notes"] if MACHINE_NOTE.search(note)]


def test_one_named_budget_leaves_the_other_fitted(app, monkeypatch, tmp_path):
    probe(monkeypatch, 16 * GIB, 8)
    assert budgets(plan(app, tmp_path, cpu_threads=4)) == (14745, 4)
    assert budgets(plan(app, tmp_path, memory_limit_mb=8192)) == (8192, 8)


def test_fitted_default_holds_for_the_default_device_too(app, monkeypatch, tmp_path):
    probe(monkeypatch, 16 * GIB, 8)
    inventory = [{"ordinal": 0, "name": "test device", "free_bytes": 20 * GIB, "total_bytes": 24 * GIB}]
    result = app.harp_plan({**PAYLOAD, "settings": {"max_cell_mm": 1}, "device_inventory": inventory}, tmp_path)
    assert result["request"]["input"]["settings"]["device"] == settings.HARP_DEFAULTS["device"]
    assert budgets(result) == (14745, 8)


@pytest.mark.parametrize("value", [0, 65537])
def test_native_memory_domain_is_not_widened_on_a_large_machine(app, monkeypatch, tmp_path, value):
    probe(monkeypatch, 767 * GIB, 112)
    result = plan(app, tmp_path, memory_limit_mb=value)
    assert not result["admissible"]
    assert any("memory_limit_mb must be an integer in [64, 65536]" in item for item in result["violations"])


def test_native_thread_domain_is_not_widened_on_a_large_machine(app, monkeypatch, tmp_path):
    probe(monkeypatch, 767 * GIB, 112)
    result = plan(app, tmp_path, cpu_threads=57)
    assert not result["admissible"]
    assert any("cpu_threads must be an integer in [1, 56]" in item for item in result["violations"])


def unfitted(app, monkeypatch, tmp_path, **named):
    """The reply of the path that fits nothing (probes give None), without its two notes."""
    with monkeypatch.context() as patch:
        probe(patch, None, None)
        result = plan(app, tmp_path, **named)
    result["notes"] = [note for note in result["notes"] if not MACHINE_NOTE.search(note)]
    return result


# RS-4 review F1: a named value above the native ceiling AND above a machine that offers that ceiling or
# more keeps harp_cost's sentence (the bound that applies), and the whole reply is the one of the unfitted path.
@pytest.mark.parametrize("named, sentence", [
    ({"cpu_threads": 200}, "HARP cpu_threads must be an integer in [1, 56]"),
    ({"memory_limit_mb": 800000}, "HARP memory_limit_mb must be an integer in [64, 65536]"),
    ({"cpu_threads": 200, "memory_limit_mb": 800000}, "HARP cpu_threads must be an integer in [1, 56]"),
])
def test_value_above_the_native_ceiling_and_a_large_machine_keeps_the_native_sentence(app, monkeypatch, tmp_path,
                                                                                    named, sentence):
    probe(monkeypatch, 767 * GIB, 112)
    assert all(value > service.machine_budgets()[key][0] for key, value in named.items())
    result = plan(app, tmp_path, **named)
    assert not result["admissible"]
    assert result["violations"] == [sentence]
    assert result == unfitted(app, monkeypatch, tmp_path, **named)


def test_caller_on_64_cpus_is_told_the_bound_that_applies(app, monkeypatch, tmp_path):
    probe(monkeypatch, 767 * GIB, 64)
    refused = plan(app, tmp_path, cpu_threads=100)
    assert refused["violations"] == ["HARP cpu_threads must be an integer in [1, 56]"]
    # Naming the bound of that sentence is then admitted: no second refusal behind the first.
    assert budgets(plan(app, tmp_path, cpu_threads=56)) == (65536, 56)
    # 64 threads are inside the machine and above the native ceiling: the native sentence, as before.
    assert plan(app, tmp_path, cpu_threads=64)["violations"] == ["HARP cpu_threads must be an integer in [1, 56]"]


@pytest.mark.parametrize("named, numbers", [
    ({"cpu_threads": 100}, ("cpu_threads", "100", "8")),
    ({"memory_limit_mb": 70000}, ("memory_limit_mb", "70000", "14745")),
])
def test_value_above_the_native_ceiling_on_a_small_machine_names_the_machine(app, monkeypatch, tmp_path,
                                                                           named, numbers):
    # The machine is the tighter bound here: its sentence is the one whose number is then admitted.
    probe(monkeypatch, 16 * GIB, 8)
    result = plan(app, tmp_path, **named)
    assert not result["admissible"] and result["request"] is None and result["client_request_id"] is None
    assert len(result["violations"]) == 1 and "this machine" in result["violations"][0]
    assert all(re.search(rf"\b{re.escape(text)}\b", result["violations"][0]) for text in numbers)
    assert plan(app, tmp_path, cpu_threads=8, memory_limit_mb=14745)["admissible"]


@pytest.mark.parametrize("cpus, named, machine_sentence", [
    (55, 56, True),      # inside the native domain, above the machine
    (55, 57, True),      # above both; the machine is the tighter bound
    (56, 57, False),     # the machine offers exactly the native ceiling
    (57, 57, False),
    (57, 58, False),
])
def test_thread_sentence_at_the_native_ceiling(app, monkeypatch, tmp_path, cpus, named, machine_sentence):
    probe(monkeypatch, 767 * GIB, cpus)
    violations = plan(app, tmp_path, cpu_threads=named)["violations"]
    assert len(violations) == 1
    if machine_sentence:
        assert violations[0] == f"cpu_threads {named} is above this machine's {cpus} logical CPUs"
    else:
        assert violations[0] == "HARP cpu_threads must be an integer in [1, 56]"


@pytest.mark.parametrize("physical_bytes, machine_mb, named, machine_sentence", [
    (76354974151, 65535, 65536, True),     # inside the native domain, above the machine
    (76354974151, 65535, 65537, True),     # above both; the machine is the tighter bound
    (76354974152, 65536, 65537, False),    # one byte more: the machine offers exactly the native ceiling
    (73 * GIB, 67276, 70000, False),
])
def test_memory_sentence_at_the_native_ceiling(app, monkeypatch, tmp_path, physical_bytes, machine_mb, named,
                                               machine_sentence):
    probe(monkeypatch, physical_bytes, 112)
    assert service.machine_budgets()["memory_limit_mb"][0] == machine_mb
    violations = plan(app, tmp_path, memory_limit_mb=named)["violations"]
    assert len(violations) == 1
    if machine_sentence:
        assert violations[0].startswith(f"memory_limit_mb {named} is above this machine's {machine_mb} MiB (")
    else:
        assert violations[0] == "HARP memory_limit_mb must be an integer in [64, 65536]"


def test_machine_bound_and_native_bound_named_together(app, monkeypatch, tmp_path):
    # 16 GiB and 64 CPUs: memory is bound by the machine, threads by the native ceiling.
    probe(monkeypatch, 16 * GIB, 64)
    first = plan(app, tmp_path, memory_limit_mb=65536, cpu_threads=100)["violations"]
    assert len(first) == 1 and first[0].startswith("memory_limit_mb 65536 is above this machine's 14745 MiB (")
    assert "cpu_threads" not in first[0]
    second = plan(app, tmp_path, memory_limit_mb=14745, cpu_threads=100)["violations"]
    assert second == ["HARP cpu_threads must be an integer in [1, 56]"]
    assert budgets(plan(app, tmp_path, memory_limit_mb=14745, cpu_threads=56)) == (14745, 56)


def test_unreadable_machine_changes_nothing_and_says_so(app, monkeypatch, tmp_path):
    probe(monkeypatch, None, None)
    result = plan(app, tmp_path)
    assert result["admissible"], result["violations"]
    assert budgets(result) == (65536, 16)
    notes = [note for note in result["notes"] if MACHINE_NOTE.search(note)]
    assert len(notes) == 2 and any("memory_limit_mb" in n for n in notes) and any("cpu_threads" in n for n in notes)
    # A named budget cannot be compared with a number the system did not give.
    assert budgets(plan(app, tmp_path, memory_limit_mb=65536, cpu_threads=56)) == (65536, 56)


@pytest.mark.parametrize("physical_bytes, automatic_mb", [
    (16 * GIB, 14745),               # 17179869184 - 1717986919 = 15461882265 bytes
    (767 * GIB, 706867),
    (823161860096, 706525),          # the development workstation as GlobalMemoryStatusEx reports it
    (64 << 20, 57),
    (10, 0),
])
def test_machine_memory_is_the_layout_worker_automatic_rule(monkeypatch, physical_bytes, automatic_mb):
    probe(monkeypatch, physical_bytes, 8)
    # Physical memory less one tenth (the tenth rounded up), in whole MiB.
    assert (physical_bytes - -(-physical_bytes // 10)) // (1 << 20) == automatic_mb
    assert service.machine_budgets()["memory_limit_mb"][0] == automatic_mb


def test_layout_worker_source_still_states_that_rule():
    source = Path(__file__).resolve().parents[3] / "rust" / "metaclaw-harp" / "src" / "layout_em" / "resources.rs"
    if not source.is_file():
        pytest.skip("the layout worker source is not beside this package")
    text = source.read_text(encoding="utf-8")
    assert re.search(r"\(host\.physical_bytes\s*-\s*host\.physical_bytes\.div_ceil\(10\)\)\s*/\s*MIB", text)
    assert re.search(r"const MIB: u64 = 1024 \* 1024;", text)


def test_real_probes_answer_on_this_machine():
    cpus, memory = service.logical_cpus(), service.physical_memory_bytes()
    assert type(cpus) is int and cpus >= 1
    if sys.platform == "win32":
        assert type(memory) is int and memory >= 64 << 20
    else:
        assert memory is None            # GlobalMemoryStatusEx is a Windows call; nothing is fitted elsewhere
