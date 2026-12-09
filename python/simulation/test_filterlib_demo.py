"""Fast smoke tests for the flagship demo runner
(filterlib/demo_branched_filter.py): default N=4 spec into a tmp output
dir; all artifact files exist, the report carries the full design log, and
the ideal .s2p round-trips through the repo touchstone parser."""

from __future__ import annotations

from metaclaw_core import yaml_io
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from filterlib import demo_branched_filter as demo
from touchstone_utils import parse_touchstone


EXPECTED_ARTIFACTS = [
    "geometry.yaml",
    "layout.svg",
    "layout.dxf",
    "ideal_response.s2p",
    "ideal_metrics.yaml",
    "response.svg",
    "coupling_transversal.yaml",
    "coupling_transversal.svg",
    "coupling_folded.yaml",
    "coupling_folded.svg",
    "topology_comparison.svg",
    "design_report.md",
]


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("filter_demo") / "smoke-run"
    result = demo.run_demo(out_dir=out_dir, show_branched=True)
    return Path(result["out_dir"]), result


def test_all_artifacts_exist_and_nonempty(demo_run):
    out_dir, _ = demo_run
    for name in EXPECTED_ARTIFACTS:
        path = out_dir / name
        assert path.is_file(), f"missing artifact: {name}"
        assert path.stat().st_size > 0, f"empty artifact: {name}"


def test_report_contains_full_design_log_and_spec(demo_run):
    out_dir, _ = demo_run
    report = (out_dir / "design_report.md").read_text(encoding="utf-8")
    geom = yaml_io.loads((out_dir / "geometry.yaml").read_text(encoding="utf-8"))
    assert geom["design_log"], "realization produced no design log"
    for line in geom["design_log"]:
        assert line in report, f"design_log line missing from report: {line!r}"
    # spec table and both coupling-matrix sections are rendered
    assert "2.4400 GHz" in report
    assert "transversal (branched)" in report
    assert "folded (cross-coupled)" in report
    assert "Achieved equiripple return loss" in report


def test_ideal_s2p_parses_via_touchstone_utils(demo_run):
    out_dir, _ = demo_run
    parsed = parse_touchstone(str(out_dir / "ideal_response.s2p"))
    assert parsed["n_ports"] == 2
    assert parsed["parse_errors"] == []
    assert parsed["option_line_seen"] is True
    assert parsed["format"] == "RI"
    assert parsed["n_points"] == 801


def test_ideal_metrics_meet_default_spec(demo_run):
    _, result = demo_run
    m = result["metrics"]
    # equiripple return loss hits the 20 dB spec on the ideal curve
    assert m["inband_max_s11_db"] == pytest.approx(-20.0, abs=0.05)
    assert m["rl_mask_ok"] is True
    # transmission zeros are deep in the circuit model
    assert len(m["s21_at_zeros_db"]) == 2
    for s21z in m["s21_at_zeros_db"]:
        assert s21z < -100.0
    # transversal and folded matrices give the same response
    assert m["topology_closure_max_dS21"] < 1e-9
    assert m["stopband_mask_ok"] is True


def test_svg_artifacts_are_well_formed_xml(demo_run):
    out_dir, _ = demo_run
    for name in EXPECTED_ARTIFACTS:
        if name.endswith(".svg"):
            ET.fromstring((out_dir / name).read_text(encoding="utf-8"))


def test_geometry_json_passes_hfss_schema_validation(demo_run):
    out_dir, _ = demo_run
    from filterlib.hfss_validate import validate_geometry_dict
    geom = yaml_io.loads((out_dir / "geometry.yaml").read_text(encoding="utf-8"))
    validate_geometry_dict(geom)  # raises ValueError on any schema problem


def test_comparison_svg_only_with_flag(tmp_path):
    result = demo.run_demo(out_dir=tmp_path / "no-branched", show_branched=False)
    out_dir = Path(result["out_dir"])
    assert not (out_dir / "topology_comparison.svg").exists()
    assert (out_dir / "coupling_transversal.svg").is_file()
    assert (out_dir / "coupling_folded.svg").is_file()


def test_parse_zeros_and_bandpass_mapping():
    assert demo._parse_zeros("1.8,-1.8") == [1.8, -1.8]
    assert demo._parse_zeros("") == []
    assert demo._parse_zeros(" 2.1 ; -1.5 ") == [2.1, -1.5]
    # omega = +/-1 maps to f = sqrt(f0^2 + (bw/2)^2) +/- bw/2
    f0, bw = 2.44e9, 200e6
    import math
    root = math.sqrt(f0 ** 2 + (bw / 2) ** 2)
    assert demo.bandpass_freq(1.0, f0, bw) == pytest.approx(root + bw / 2, rel=1e-12)
    assert demo.bandpass_freq(-1.0, f0, bw) == pytest.approx(root - bw / 2, rel=1e-12)


def test_correct_without_hfss_rejected(tmp_path):
    with pytest.raises(ValueError):
        demo.run_demo(out_dir=tmp_path / "bad", hfss=False, correct=True)
