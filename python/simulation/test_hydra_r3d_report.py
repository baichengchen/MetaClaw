"""Focused tests for the deterministic Hydra-R3D report layer."""

from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import html
import os
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from filterlib.hydra_r3d import (  # noqa: E402
    RFABDT_PROVENANCE,
    generate_hydra_r3d_design,
    hydra_r3d_optimization_contract,
    hydra_r3d_stage,
    validate_hydra_r3d_construction,
)
from filterlib.hydra_r3d_report import (  # noqa: E402
    ARCHITECTURE_SVG,
    CUTAWAY_SVG,
    REPORT_FILES,
    REPORT_HTML,
    REPORT_MARKDOWN,
    VALIDATION_SVG,
    build_hydra_r3d_report_artifacts,
    stage_semantics,
    write_hydra_r3d_report,
)


@pytest.fixture(scope="module")
def evidence():
    design = generate_hydra_r3d_design()
    construction = validate_hydra_r3d_construction(design)
    stage = hydra_r3d_stage(design, construction)
    assert construction["passed"] is True
    assert stage["stage"] == "construction_validated"
    return design, construction, stage


def _future_stage(base_stage, name: str, *, job_id: str = "hydra-job-001"):
    stage = copy.deepcopy(base_stage)
    stage["stage"] = name
    stage["blockers"] = []
    if name == "fullwave_pending":
        stage["fullwave"] = {
            "state": "running",
            "job_id": job_id,
            "simir_sha256": "a" * 64,
            "scientific_spec_validated": False,
        }
    elif name == "fullwave_validated":
        stage["fullwave"] = {
            "state": "validated",
            "job_id": job_id,
            "simir_sha256": "b" * 64,
            "scientific_spec_validated": True,
        }
    else:
        raise ValueError(name)
    # Free-form source text is deliberately not report authority.
    stage["claim_scope"] = "UNTRUSTED CLAIM STRING"
    return stage


def _generated_evidence(valid_design):
    moved_lead = replace(
        valid_design.boxes[0],
        center_mm=(-120.0, valid_design.boxes[0].center_mm[1], valid_design.boxes[0].center_mm[2]),
    )
    design = replace(valid_design, boxes=(moved_lead, *valid_design.boxes[1:]))
    construction = validate_hydra_r3d_construction(design)
    stage = hydra_r3d_stage(design, construction)
    assert construction["passed"] is False
    assert stage["stage"] == "generated"
    return design, construction, stage


def test_bundle_is_deterministic_and_writes_exact_roster(evidence, tmp_path: Path):
    design, construction, stage = evidence
    first = tmp_path / "first"
    second = tmp_path / "second"
    manifest_a = write_hydra_r3d_report(
        first,
        design=design,
        construction=construction,
        stage=stage,
    )
    manifest_b = write_hydra_r3d_report(
        second,
        design=design,
        construction=construction,
        stage=stage,
    )

    assert manifest_a == manifest_b
    assert tuple(item["name"] for item in manifest_a["files"]) == REPORT_FILES
    assert set(path.name for path in first.iterdir()) == set(REPORT_FILES)
    for item in manifest_a["files"]:
        payload_a = (first / item["name"]).read_bytes()
        payload_b = (second / item["name"]).read_bytes()
        assert payload_a == payload_b
        assert hashlib.sha256(payload_a).hexdigest() == item["sha256"]
        assert len(payload_a) == item["bytes"]


def test_construction_badge_says_fullwave_not_run_everywhere(evidence):
    design, construction, stage = evidence
    artifacts = build_hydra_r3d_report_artifacts(design, construction, stage)
    semantics = stage_semantics(design, construction, stage)

    assert semantics.badge == "CONSTRUCTION VALIDATED - FULL-WAVE NOT RUN"
    assert semantics.fullwave_label == "not run"
    for name, payload in artifacts.items():
        folded = payload.casefold()
        assert "full-wave not run" in folded, name
        assert "full-wave validated - not measurement" not in folded, name
    assert "no electromagnetic performance claim is made" in artifacts[REPORT_MARKDOWN]
    assert "Construction validation is not electromagnetic validation" in artifacts[REPORT_MARKDOWN]


def test_three_svg_assets_are_safe_well_formed_and_include_core_views(evidence):
    design, construction, stage = evidence
    artifacts = build_hydra_r3d_report_artifacts(design, construction, stage)
    svg_names = [name for name in artifacts if name.endswith(".svg")]

    assert svg_names == [ARCHITECTURE_SVG, CUTAWAY_SVG, VALIDATION_SVG]
    for name in svg_names:
        root = ElementTree.fromstring(artifacts[name])
        assert root.tag.rsplit("}", 1)[-1] == "svg"
        assert not root.findall(".//{http://www.w3.org/2000/svg}script")
        assert "javascript:" not in artifacts[name].casefold()
        assert "https://" not in artifacts[name].casefold()
    assert "Ax" in artifacts[ARCHITECTURE_SVG]
    assert "Ay-By" in artifacts[ARCHITECTURE_SVG]
    assert "isometric" in artifacts[CUTAWAY_SVG].casefold()
    assert "LOWER BODY" in artifacts[CUTAWAY_SVG]
    assert "UPPER BODY" in artifacts[CUTAWAY_SVG]
    assert "Validation is a ladder" in artifacts[VALIDATION_SVG]


def test_html_is_standalone_mobile_safe_and_ieee_article_like(evidence):
    design, construction, stage = evidence
    page = build_hydra_r3d_report_artifacts(design, construction, stage)[REPORT_HTML]

    assert page.startswith("<!doctype html>")
    assert 'name="viewport"' in page
    assert "@media (max-width:760px)" in page
    assert "Georgia,'Times New Roman',serif" in page
    assert "font-style:italic" in page
    assert "Challenges ahead" in page
    assert "Why it matters" in page
    assert "Conclusions" in page
    assert "References and provenance" in page
    assert "Early-stage prototype" in page
    assert "<script" not in page.casefold()
    assert "<link" not in page.casefold()
    assert not re.search(r'(?:href|src)=["\'](?:https?:|//)', page, flags=re.IGNORECASE)
    # The report embeds every figure instead of depending on sibling files.
    assert page.count('<svg xmlns="http://www.w3.org/2000/svg"') >= 5


def test_report_sections_are_driven_by_structured_optimization_contract(evidence):
    design, construction, stage = evidence
    contract = hydra_r3d_optimization_contract(design)
    artifacts = build_hydra_r3d_report_artifacts(design, construction, stage)
    markdown = artifacts[REPORT_MARKDOWN]
    page = artifacts[REPORT_HTML]

    samples = (
        contract["input_contract"]["required"][0],
        contract["hard_constraints"][0],
        contract["objectives"]["primary"],
        contract["fast_search"]["stage_4"],
        contract["fast_search"]["nuhertz_role"],
        contract["promotion_ladder"][4]["guarantee"],
        contract["non_guarantees"][0],
    )
    for sample in samples:
        assert html.escape(sample, quote=False) in markdown
        assert html.escape(sample, quote=True) in page


def test_rfabdt_provenance_and_naming_boundary_are_preserved(evidence):
    design, construction, stage = evidence
    artifacts = build_hydra_r3d_report_artifacts(design, construction, stage)
    for name in (REPORT_MARKDOWN, REPORT_HTML):
        payload = artifacts[name]
        assert RFABDT_PROVENANCE["repository"] in payload
        assert RFABDT_PROVENANCE["commit"] in payload
        assert RFABDT_PROVENANCE["license"] in payload
        assert "Runtime code imported" in payload
        assert "false" in payload
        assert "not a literature-standard topology name" in payload
        assert "Hydra-R3D is the physical realization" in payload


@pytest.mark.parametrize(
    ("name", "expected_badge", "expected_caption"),
    [
        (
            "construction_validated",
            "CONSTRUCTION VALIDATED - FULL-WAVE NOT RUN",
            "full-wave not run",
        ),
        (
            "fullwave_pending",
            "FULL-WAVE PENDING - NO RESULT ADMITTED",
            "no S-parameter result is admitted",
        ),
        (
            "fullwave_validated",
            "FULL-WAVE VALIDATED - NOT MEASUREMENT",
            "manufacturing and measurement remain outside this claim",
        ),
    ],
)
def test_badges_and_captions_are_selected_from_stage_semantics(
    evidence,
    name,
    expected_badge,
    expected_caption,
):
    design, construction, base_stage = evidence
    stage = base_stage if name == "construction_validated" else _future_stage(base_stage, name)
    semantics = stage_semantics(design, construction, stage)
    artifacts = build_hydra_r3d_report_artifacts(design, construction, stage)

    assert semantics.badge == expected_badge
    assert expected_caption in semantics.caption
    assert "UNTRUSTED CLAIM STRING" not in "\n".join(artifacts.values())
    for payload in artifacts.values():
        assert expected_badge in payload


def test_generated_stage_uses_failed_construction_semantics(evidence):
    design, _, _ = evidence
    generated_design, construction, stage = _generated_evidence(design)
    artifacts = build_hydra_r3d_report_artifacts(generated_design, construction, stage)

    assert stage_semantics(generated_design, construction, stage).stage == "generated"
    assert "GENERATED - CONSTRUCTION NOT VALIDATED" in artifacts[REPORT_MARKDOWN]
    assert "construction validation did not pass" in artifacts[ARCHITECTURE_SVG]
    assert "CONSTRUCTION-VALIDATED GEOMETRY SEED" not in artifacts[CUTAWAY_SVG]


def test_untrusted_job_id_is_escaped_in_html_markdown_and_svg(evidence):
    design, construction, base_stage = evidence
    stage = _future_stage(
        base_stage,
        "fullwave_pending",
        job_id='job</text><script>alert("x")</script>',
    )
    artifacts = build_hydra_r3d_report_artifacts(design, construction, stage)

    for name, payload in artifacts.items():
        assert "<script>" not in payload, name
    assert "&lt;script&gt;" in artifacts[REPORT_HTML]
    assert "&lt;script&gt;" in artifacts[REPORT_MARKDOWN]
    ElementTree.fromstring(artifacts[VALIDATION_SVG])


def test_tampered_or_claim_inflating_evidence_is_rejected(evidence):
    design, construction, stage = evidence

    tampered_stage = copy.deepcopy(stage)
    tampered_stage["geometry_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="not bound"):
        stage_semantics(design, construction, tampered_stage)

    inflated_stage = copy.deepcopy(stage)
    inflated_stage["fullwave"]["scientific_spec_validated"] = True
    with pytest.raises(ValueError, match="cannot validate"):
        stage_semantics(design, construction, inflated_stage)

    fake_construction = copy.deepcopy(construction)
    fake_construction["checks"][0]["passed"] = False
    with pytest.raises(ValueError, match="does not exactly recompute"):
        stage_semantics(design, fake_construction, stage)


def test_report_generation_has_no_solver_launch_dependency(evidence, monkeypatch):
    design, construction, stage = evidence

    def forbidden(*_args, **_kwargs):
        raise AssertionError("solver lowering/launch must not occur in report generation")

    monkeypatch.setattr("filterlib.hydra_r3d.hydra_r3d_simir", forbidden)
    artifacts = build_hydra_r3d_report_artifacts(design, construction, stage)
    assert set(artifacts) == set(REPORT_FILES)
