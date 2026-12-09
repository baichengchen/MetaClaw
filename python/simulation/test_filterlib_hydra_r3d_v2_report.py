"""Focused fail-closed tests for the Hydra-R3D v2 report pipeline."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest
from metaclaw_core import yaml_io
from python.simulation.filterlib.artifact_io import ENCODING
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))

from filterlib.hydra_r3d import canonical_sha256  # noqa: E402
from filterlib.hydra_r3d_v2 import (  # noqa: E402
    generate_hydra_r3d_v2_design,
    validate_hydra_r3d_v2_construction,
)
from filterlib.hydra_r3d_v2_report import (  # noqa: E402
    ARCHITECTURE_PNG,
    ASSET_MANIFEST_JSON,
    BOUND_DIAGNOSTIC_SCHEMA,
    BOUND_VERIFICATION_SCHEMA,
    CUTAWAY_PNG,
    EVIDENCE_JSON,
    EVIDENCE_LADDER_PNG,
    HydraR3DV2ReportError,
    RESPONSE_PNG,
    build_hydra_r3d_v2_report_assets,
    report_semantics,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
RETAINED_CANONICAL_REPORT_ASSETS = (
    REPO_ROOT
    / "research"
    / "filter_platform"
    / "artifacts"
    / "hydra-r3d-v2-static"
    / "figures"
)
RETAINED_CANONICAL_DOCX = (
    REPO_ROOT
    / "research"
    / "filter_platform"
    / "artifacts"
    / "reports"
    / "Hydra-R3D_Cadence-style_Report.docx"
)
RETAINED_CANONICAL_CIRCUIT_SHA256 = (
    "3898f984e390f03a6449a046a8182596d0eac3ef118f64be29901688845d0e01"
)


def _document_python() -> Path:
    configured = os.environ.get("METACLAW_DOCUMENT_PYTHON")
    if configured:
        candidates = [Path(configured).expanduser()]
    else:
        runtime_root = (
            Path.home()
            / ".cache"
            / "codex-runtimes"
            / "codex-primary-runtime"
            / "dependencies"
            / "python"
        )
        candidates = [
            Path(sys.executable),
            runtime_root / "python.exe",
            runtime_root / "bin" / "python",
        ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        probe = subprocess.run(
            [str(candidate), "-c", "import docx; import scipy; from PIL import Image"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return candidate.resolve()
    if configured:
        pytest.fail("METACLAW_DOCUMENT_PYTHON is not a usable document runtime")
    pytest.skip("No Python runtime with python-docx, SciPy and Pillow is available")


@pytest.fixture(scope="module")
def design_and_construction():
    design = generate_hydra_r3d_v2_design()
    construction = validate_hydra_r3d_v2_construction(design)
    assert construction["passed"] is True
    return design, construction


def _synthetic_nonpromoting_diagnostic(design, *, passed: bool = True):
    """Schema fixture only; it is never plotted or emitted as solver data."""

    run = {
        "schema": "metaclaw.hydra-r3d-bound-run-inspection/1.1",
        "encoding": ENCODING,
        "run_root": "X:/synthetic-nonpromoting-fixture",
        "run_id": "synthetic-nonpromoting-diagnostic",
        "profile": "diagnostic_interpolating",
        "transport": "dotnet_com_local_process",
        "transport_exception_policy_id": "synthetic-nonpromoting-fixture",
        "integrity_verified": True,
        "native_solve_verified": True,
        "promotion_eligible": False,
        "geometry_sha256": design.geometry_sha256,
        "circuit_design_sha256": design.circuit_design_sha256,
        "touchstone_artifacts": [],
    }
    run["inspection_sha256"] = canonical_sha256(run)
    base = {
        "schema": BOUND_DIAGNOSTIC_SCHEMA,
        "encoding": ENCODING,
        "scope": "synthetic_nonpromoting_test_fixture",
        "artifact": {"path": "never-read", "sha256": "0" * 64, "size_bytes": 1},
        "limits": {},
        "gates": [{"name": "synthetic_fixture_gate", "passed": passed, "evidence": {}}],
        "metrics": {},
        "diagnostic_checks_passed": passed,
        "passed": passed,
        "promotion_eligible": False,
        "fullwave_validated": False,
        "validation_class": "nonpromoting_interpolating_geometry_diagnostic",
        "production_spacing_gates_applied": False,
        "production_notch_gates_applied": False,
    }
    base["diagnostic_sha256"] = canonical_sha256(base)
    result = {**base, "bound_run": run}
    result["bound_diagnostic_sha256"] = canonical_sha256(result)
    return result


def test_construction_status_never_implies_solver_result(design_and_construction):
    design, construction = design_and_construction
    semantics, evidence = report_semantics(design, construction)
    assert semantics.state == "construction_only"
    assert semantics.fullwave_validated is False
    assert semantics.curve_label is None
    assert "HFSS REQUIRED" in semantics.badge
    assert evidence["solver_evidence"] is None


def test_diagnostic_can_be_useful_but_never_promotes(design_and_construction):
    design, construction = design_and_construction
    diagnostic = _synthetic_nonpromoting_diagnostic(design, passed=True)
    semantics, _ = report_semantics(
        design, construction, diagnostic_evidence=diagnostic
    )
    assert semantics.state == "diagnostic_passed"
    assert semantics.diagnostic_only is True
    assert semantics.fullwave_validated is False
    assert semantics.production_spacing_gates_applied is False
    assert semantics.production_notch_gates_applied is False
    assert "NOT FULL-WAVE VALIDATED" in semantics.badge


def test_diagnostic_claim_inflation_and_tampering_fail_closed(design_and_construction):
    design, construction = design_and_construction
    diagnostic = _synthetic_nonpromoting_diagnostic(design)
    inflated = deepcopy(diagnostic)
    inflated["fullwave_validated"] = True
    inflated["bound_diagnostic_sha256"] = canonical_sha256(
        {key: value for key, value in inflated.items() if key != "bound_diagnostic_sha256"}
    )
    with pytest.raises(HydraR3DV2ReportError, match="SHA-256|production validation"):
        report_semantics(design, construction, diagnostic_evidence=inflated)

    tampered = deepcopy(diagnostic)
    tampered["bound_run"]["geometry_sha256"] = "0" * 64
    tampered["bound_run"]["inspection_sha256"] = canonical_sha256(
        {
            key: value
            for key, value in tampered["bound_run"].items()
            if key != "inspection_sha256"
        }
    )
    tampered["bound_diagnostic_sha256"] = canonical_sha256(
        {key: value for key, value in tampered.items() if key != "bound_diagnostic_sha256"}
    )
    with pytest.raises(HydraR3DV2ReportError, match="not bound"):
        report_semantics(design, construction, diagnostic_evidence=tampered)


def test_unverified_fullwave_dictionary_is_rejected(design_and_construction):
    design, construction = design_and_construction
    fake = {
        "schema": BOUND_VERIFICATION_SCHEMA,
        "encoding": ENCODING,
        "passed": True,
        "fullwave_validated": True,
        "gates": [{"name": "asserted", "passed": True, "evidence": {}}],
    }
    fake["verification_sha256"] = canonical_sha256(fake)
    with pytest.raises(HydraR3DV2ReportError, match="nominal and fine"):
        report_semantics(design, construction, fullwave_evidence=fake)


def test_four_figures_and_manifest_are_bound_without_solver_data(
    design_and_construction, tmp_path: Path
):
    design, construction = design_and_construction
    root = tmp_path / "assets"
    result = build_hydra_r3d_v2_report_assets(
        root, design=design, construction=construction
    )
    assert result["semantics"]["state"] == "construction_only"
    assert (root / EVIDENCE_JSON).is_file()
    assert (root / ASSET_MANIFEST_JSON).is_file()
    for name in (
        ARCHITECTURE_PNG,
        CUTAWAY_PNG,
        RESPONSE_PNG,
        EVIDENCE_LADDER_PNG,
    ):
        with Image.open(root / name) as image:
            assert image.width >= 2000
            assert image.height >= 700
    evidence = yaml_io.loads((root / EVIDENCE_JSON).read_text(encoding="utf-8"))
    assert evidence["solver_evidence"] is None
    assert evidence["semantics"]["fullwave_validated"] is False


def test_retained_docx_has_bounded_accessible_structure():
    output = RETAINED_CANONICAL_DOCX
    assert output.is_file() and output.stat().st_size > 100_000
    with ZipFile(output) as archive:
        document_xml = archive.read("word/document.xml").decode("utf-8")
        styles_xml = archive.read("word/styles.xml").decode("utf-8")
        numbering_xml = archive.read("word/numbering.xml").decode("utf-8")
    assert document_xml.count('w:type="page"') == 6
    assert document_xml.count("<wp:inline") == 4
    assert document_xml.count('descr="') >= 4
    assert "w:tblHeader" in document_xml
    assert 'w:type="dxa"' in document_xml
    assert "Heading1" in styles_xml and "Heading2" in styles_xml
    assert "w:abstractNum" in numbering_xml and "w:numFmt" in numbering_xml


def test_docx_builder_rejects_original_generation_asset_bundle(tmp_path: Path):
    assets = RETAINED_CANONICAL_REPORT_ASSETS
    # Retained reports predate the current YAML writer; inspect their original
    # filename without treating the legacy bundle as current report input.
    retained_evidence = json.loads(
        (assets / "hydra_r3d_v2_report_evidence.json").read_text(encoding="utf-8")
    )
    assert retained_evidence["circuit_design_sha256"] == RETAINED_CANONICAL_CIRCUIT_SHA256
    output = tmp_path / "must-not-rebuild-retained.docx"
    document_python = _document_python()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        (str(REPO_ROOT / "python"), str(Path(__file__).resolve().parent))
    )
    command = (
        "from filterlib.hydra_r3d_v2_cadence_report import "
        "build_hydra_r3d_v2_cadence_docx as build; import sys; "
        "build(sys.argv[1], assets_dir=sys.argv[2])"
    )
    completed = subprocess.run(
        [str(document_python), "-c", command, str(output), str(assets)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode != 0
    assert "FileNotFoundError" in completed.stderr
    assert "hydra_r3d_v2_report_asset_manifest.yaml" in completed.stderr
    assert not output.exists()


def test_docx_builder_rejects_drifted_current_asset_bundle(
    design_and_construction, tmp_path: Path
):
    document_python = _document_python()
    design, construction = design_and_construction
    assets = tmp_path / "current-assets"
    build_hydra_r3d_v2_report_assets(
        assets, design=design, construction=construction
    )
    figure = assets / ARCHITECTURE_PNG
    figure.write_bytes(figure.read_bytes() + b"tampered figure")
    output = tmp_path / "must-not-build-tampered.docx"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        (str(REPO_ROOT / "python"), str(Path(__file__).resolve().parent))
    )
    command = (
        "from filterlib.hydra_r3d_v2_cadence_report import "
        "build_hydra_r3d_v2_cadence_docx as build; import sys; "
        "build(sys.argv[1], assets_dir=sys.argv[2])"
    )
    completed = subprocess.run(
        [str(document_python), "-c", command, str(output), str(assets)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode != 0
    assert "report asset changed after manifest creation" in completed.stderr
    assert not output.exists()


@pytest.mark.parametrize("circuit_generation", ["current", "retained"])
def test_docx_preview_requires_assets_for_its_current_circuit(
    design_and_construction, tmp_path: Path, circuit_generation: str
):
    design, construction = design_and_construction
    if circuit_generation == "retained":
        # Keep the geometry fixed and author the bundle for the real earlier circuit.
        earlier = json.loads((RETAINED_CANONICAL_REPORT_ASSETS.parent / "design.json").read_text(encoding="utf-8"))
        design = replace(
            design,
            circuit_spec=earlier["circuit_spec"],
            circuit_matrix=tuple(tuple(row) for row in earlier["circuit_matrix"]),
            circuit_payload=earlier["circuit_payload"],
            circuit_design_sha256=earlier["circuit_design_sha256"],
        )
        construction = validate_hydra_r3d_v2_construction(design)
    assets = tmp_path / "assets"
    build_hydra_r3d_v2_report_assets(
        assets, design=design, construction=construction
    )
    generated_evidence = yaml_io.loads(
        (assets / EVIDENCE_JSON).read_text(encoding="utf-8")
    )
    assert generated_evidence["circuit_design_sha256"] == design.circuit_design_sha256
    output = tmp_path / "report.docx"
    document_python = _document_python()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        (str(REPO_ROOT / "python"), str(Path(__file__).resolve().parent))
    )
    command = (
        "from filterlib.hydra_r3d_v2_cadence_report import "
        "build_hydra_r3d_v2_cadence_docx as build; import sys; "
        "build(sys.argv[1], assets_dir=sys.argv[2])"
    )
    completed = subprocess.run(
        [str(document_python), "-c", command, str(output), str(assets)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if circuit_generation == "current":
        assert completed.returncode == 0, completed.stderr
        assert output.is_file()
    else:
        assert completed.returncode != 0
        assert "asset bundle is not bound to the canonical Hydra v2 design" in completed.stderr
        assert not output.exists()
