"""Library tests from the kit; the optional scikit-rf cross-check runs when present."""

import pytest

pytest.importorskip("numpy", reason="Board library tests require numpy")
pytest.importorskip("shapely", reason="Board library tests require shapely; managed locks are deferred to WP9")
import json
import math
from pathlib import Path

import numpy as np
from shapely import affinity
from shapely.geometry import box

ROOT = Path(__file__).resolve().parent.parent

from metaclaw_board import geom, nport, ortho, region
from .support import capabilities  # noqa: E402
from metaclaw_board.board import Board, arc_points  # noqa: E402
from metaclaw_board.sexpr import dumps, parse  # noqa: E402
from metaclaw_board.solvers import mock  # noqa: E402
from metaclaw_board.solvers.harp import prepare  # noqa: E402
from metaclaw_board.stackup import C0, microstrip, parse_value, stripline  # noqa: E402

FX = ROOT / "tests" / "fixtures"


def test_sexpr_round_trip():
    for p in FX.glob("*.kicad_pcb"):
        s = p.read_text()
        assert dumps(*parse(s)) == s


def test_board_reads_fixture():
    b = Board(FX / "fx_line.kicad_pcb")
    assert b.copper_layers == ["F.Cu", "B.Cu"] and not b.stack_assumed
    assert set(b.nets()) == {"GND", "RF"} and len(b.tracks) == 1 and len(b.fills) == 1
    h, eps, tan = b.between("F.Cu", "B.Cu")
    assert h == pytest.approx(0.254) and eps == pytest.approx(3.66) and tan == pytest.approx(0.0037)
    assert [fp.ref for fp in b.footprints] == ["J1", "J2"]


def test_microstrip_table():
    for w, h, er, z, ee in [(3.0, 1.6, 4.4, 50.82, 3.325), (0.55, 0.254, 3.66, 50.59, 2.850), (0.34, 0.127, 3.0, 48.25, 2.427)]:
        z0, e = microstrip(w, h, er)
        assert z0 == pytest.approx(z, abs=0.01) and e == pytest.approx(ee, abs=0.001)
    assert 40 < stripline(0.2, 0.5, 4.0)[0] < 70


def test_value_parser():
    cases = {"10nH": 1e-8, "2.2p": 2.2e-12, "4k7": 4700, "4R7": 4.7, "0R": 0, "1.2 pF": 1.2e-12, "100n/16V": 1e-7, "1M": 1e6}
    for text, want in cases.items():
        assert parse_value(text) == pytest.approx(want), text
    assert parse_value("DNP") is None and parse_value("") is None


def test_arc_points_stay_on_circle():
    pts = arc_points((1, 0), (0, 1), (-1, 0))
    assert all(abs(math.hypot(x, y) - 1) < 1e-9 for x, y in pts) and pts[0] == pytest.approx((1, 0)) and pts[-1] == pytest.approx((-1, 0))


def test_region_and_ports():
    b = Board(FX / "fx_line.kicad_pcb")
    r = region.extract(b, "RF")
    assert [p.name for p in r.ports] == ["pin:J1.1", "pin:J2.1"]
    assert r.ref_of["F.Cu"]["layer"] == "B.Cu" and r.ref_of["F.Cu"]["kind"] == "microstrip"
    assert set(r.copper) == {"F.Cu", "B.Cu"} and "GND" in r.copper["B.Cu"] and not r.warnings
    assert r.hash == region.extract(b, "RF").hash
    with pytest.raises(ValueError):
        region.extract(b, "GND")


def test_mock_line_delay_and_match():
    b = Board(FX / "fx_line.kicad_pcb")
    r = region.extract(b, "RF")
    f = np.linspace(1e9, 1e10, 181)
    S, meta = mock.solve(b, r, f)
    assert np.abs(S[:, 1, 0]).min() > 0.97 and 20 * np.log10(np.abs(S[:, 0, 0]).max()) < -30
    z0, ee = microstrip(0.55, 0.254, 3.66)
    delay = -np.gradient(np.unwrap(np.angle(S[:, 1, 0])), 2 * np.pi * f)
    assert delay.mean() == pytest.approx(20e-3 * math.sqrt(ee) / C0, rel=0.01)
    rep = nport.report(S)
    assert rep["passivity_max_sv"] <= 1.0 + 1e-9 and rep["reciprocity"] < 1e-9


def test_mock_stub_notch():
    b = Board(FX / "fx_stub.kicad_pcb")
    r = region.extract(b, "RF")
    f = np.linspace(4e9, 9e9, 2001)
    S, meta = mock.solve(b, r, f)
    z0, ee = microstrip(0.55, 0.254, 3.66)
    assert meta["nodes"] == 4 and len(meta["lines"]) == 3
    assert f[np.abs(S[:, 1, 0]).argmin()] == pytest.approx(C0 / (4 * 7e-3 * math.sqrt(ee)), rel=0.005)


def test_touchstone_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    f = np.linspace(1e9, 2e9, 5)
    for n in (1, 2, 3, 5):
        S = rng.normal(size=(5, n, n)) + 1j * rng.normal(size=(5, n, n))
        p = nport.write_touchstone(tmp_path / "x", f, S)
        f2, S2, z0 = nport.read_touchstone(p)
        assert p.suffix == f".s{n}p" and z0 == 50 and np.allclose(f2, f) and np.allclose(S2, S, atol=1e-8)
        try:
            from skrf.network import Network
        except Exception:                                                # noqa: BLE001
            continue
        assert np.allclose(Network(str(p)).s, S, atol=1e-8)


def test_terminate_matches_circuit_theory():
    f = np.array([1e9, 2e9])
    z0, zs = 50.0, 30 + 40j
    s = np.array([[zs, 2 * z0], [2 * z0, zs]]) / (zs + 2 * z0)             # series impedance two-port
    S = np.repeat(s[None], 2, axis=0)
    for zl in (75.0, 10 - 20j):
        g = np.full((2, 1, 1), nport.load_gamma(zl, z0))
        got = nport.terminate(S, [0], [1], g)[:, 0, 0]
        assert np.allclose(got, ((zs + zl) - z0) / ((zs + zl) + z0))
    assert np.allclose(nport.terminate(S, [0], [1], np.ones((2, 1, 1)))[:, 0, 0], 1.0)       # open


def test_orthogonalize_keeps_axis_aligned_edges():
    a = box(0, 0, 10, 0.55)
    tilted = affinity.rotate(box(0, 3, 10, 3.55), 20, origin=(5, 3.275))
    res, info = ortho.orthogonalize_checked({"A": a, "B": tilted}, 0.1)
    assert res["A"].symmetric_difference(a).area < 1e-9
    assert abs(res["B"].area - tilted.area) / tilted.area < 0.05 and ortho.islands(res["B"]) == 1
    for g in res.values():
        for poly in ortho._polys(g):
            c = list(poly.exterior.coords)
            assert all(abs(x1 - x2) < 1e-9 or abs(y1 - y2) < 1e-9 for (x1, y1), (x2, y2) in zip(c, c[1:]))


def test_harp_job_files(tmp_path):
    b = Board(FX / "fx_stub.kicad_pcb")
    r = region.extract(b, "RF")
    f = np.linspace(1e9, 1e10, 11)
    job = prepare(b, r, f, tmp_path / "job", capabilities())
    for name in ("layers.json", "layers_ortho.json", "ports.json", "job.json"):
        assert (job / name).exists(), name
    ports = json.loads((job / "ports.json").read_text())
    assert ports[0]["y"] == pytest.approx(-5.0) and ports[0]["z_reference"] == pytest.approx(0.035)
    lo = json.loads((job / "layers_ortho.json").read_text())
    assert lo["frame"] == "solver" and "RF" in lo["copper"]["F.Cu"] and lo["ortho"]["F.Cu"]["cells"] > 0
