"""Generation-2 HFSS is retained for inspection and cannot create new output.

The former 182 generation-success tests are retained verbatim as historical
source under docs/roadmap/evidence/2026-09-24/rfic-studio-demo/verification/.
180 same-named tests exercise the current adapter; its two previously unique
filesystem regressions now also live in test_hfss_adapter.py.
"""
from pathlib import Path

import pytest

from simulation.adapters import hfss_adapter_v2 as legacy


def test_retired_renderer_refuses_new_runner():
    with pytest.raises(RuntimeError, match="Retained HFSS generation 2 is read-only"):
        legacy.render_hfss_pyaedt_script()


@pytest.mark.parametrize("existing", [False, True])
def test_retired_translator_preserves_destination_without_new_output(tmp_path: Path, existing: bool):
    destination = tmp_path / "attempt"
    if existing:
        destination.mkdir()
        (destination / "retained.txt").write_bytes(b"original evidence\n")
    with pytest.raises(RuntimeError, match="Retained HFSS generation 2 is read-only"):
        legacy.HfssPyaedtAdapter().translate({}, destination)
    if existing:
        assert list(destination.iterdir()) == [destination / "retained.txt"]
        assert (destination / "retained.txt").read_bytes() == b"original evidence\n"
    else:
        assert not destination.exists()
