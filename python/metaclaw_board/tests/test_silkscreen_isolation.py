"""Regression coverage for concurrent KiCad silkscreen exports."""

from pathlib import Path
import threading

import pytest

pytest.importorskip("shapely", reason="Silkscreen geometry requires shapely")

from metaclaw_board import checks


def test_concurrent_silkscreen_exports_use_isolated_layer_directories(tmp_path, monkeypatch):
    barrier = threading.Barrier(2)
    seen = []
    seen_lock = threading.Lock()

    def fake_kicad_cli(command, timeout, scratch=None):
        layer = command[command.index("--layers") + 1]
        target = Path(command[command.index("-o") + 1])
        board = Path(command[-1])
        lock_file = board.parent / f"{board.name}.lck"

        assert timeout == 7
        assert Path(scratch) == tmp_path
        assert board.name == "board.kicad_pcb"
        assert board.read_text(encoding="utf-8") == "(kicad_pcb test)"
        assert target.parent == board.parent
        lock_file.write_text(layer, encoding="utf-8")

        with seen_lock:
            seen.append({"layer": layer, "board": board, "target": target, "lock": lock_file})
        barrier.wait(timeout=5)

        with seen_lock:
            assert len({call["board"] for call in seen}) == 2
            assert len({call["lock"] for call in seen}) == 2
            assert len({call["board"].parent for call in seen}) == 2

        target.write_text("<svg></svg>", encoding="utf-8")
        return 0, "", "", 0.01

    monkeypatch.setattr(checks, "_run_cli", fake_kicad_cli)

    result = checks.run_silkscreen(
        "kicad-cli", "(kicad_pcb test)", tmp_path, timeout=7
    )

    assert list(result) == ["F.SilkS", "B.SilkS"]
    assert {call["layer"] for call in seen} == {"F.SilkS", "B.SilkS"}
    assert {call["board"].parent.name for call in seen} == {"F_SilkS", "B_SilkS"}
    assert all(not call["board"].exists() for call in seen)
    assert all(not call["target"].exists() for call in seen)
    assert all(not call["lock"].exists() for call in seen)
    assert list(tmp_path.iterdir()) == []
