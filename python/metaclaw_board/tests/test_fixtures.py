"""Synthetic fixture output is stable across repeated and reordered calls."""
from . import make_fixtures


def test_fixture_generation_is_byte_stable(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    make_fixtures.main(first)
    # Interleave unrelated calls: they must not advance a global identity counter.
    make_fixtures.board(8, 5, make_fixtures.seg((1, 2), (3, 4)))
    make_fixtures.port("UNRELATED", 1, 2)
    make_fixtures.main(second)
    for name in ("fx_line.kicad_pcb", "fx_stub.kicad_pcb"):
        actual = (first / name).read_bytes()
        assert actual == (second / name).read_bytes()
        assert b"\r" not in actual
        assert b"FIXTURE_ID" not in actual
        assert actual == (make_fixtures.Path(__file__).parent / "fixtures" / name).read_bytes()
