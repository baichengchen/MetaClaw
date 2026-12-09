from __future__ import annotations

import json
from pathlib import Path

import pytest

from metaclaw_core.aedt_edit.model import ManifestError
from metaclaw_core.aedt_edit.profiles.polar_srr_flowform import (
    REQUEST_SCHEMA,
    PolarSrrFlowformRequest,
    PolarSrrFlowformParameters,
    verify_split_ring_geometry,
)
from metaclaw_core.aedt_edit.transaction import AedtEditRefusal


def _part(name: str, operations: str) -> str:
    return (
        "\t$begin 'GeometryPart'\n"
        "\t\t$begin 'Attributes'\n"
        f"\t\t\tName='{name}'\n"
        "\t\t$end 'Attributes'\n"
        "\t\t$begin 'Operations'\n"
        f"{operations}"
        "\t\t$end 'Operations'\n"
        "\t$end 'GeometryPart'\n"
    )


def _operation(operation_type: str, parameters: str) -> str:
    return (
        "\t\t\t$begin 'Operation'\n"
        f"\t\t\t\tOperationType='{operation_type}'\n"
        f"{parameters}"
        "\t\t\t$end 'Operation'\n"
    )


def _ring_fixture(inner_z: str = "ringZ") -> str:
    outer = _part(
        "SplitRing",
        _operation(
            "Cylinder",
            "\t\t\t\tZCenter='ringZ'\n\t\t\t\tRadius='ringOuterRadius'\n"
            "\t\t\t\tHeight='alThickness'\n",
        )
        + _operation("Substract", "\t\t\t\tBlankPart=62\n\t\t\t\tToolParts(71, 80)\n")
        + _operation("Rotate", "\t\t\t\tRotateAngle='ringAlpha'\n"),
    )
    inner = _part(
        "SRR_InnerCut",
        _operation(
            "Cylinder",
            f"\t\t\t\tZCenter='{inner_z}'\n\t\t\t\tRadius='ringInnerRadius'\n"
            "\t\t\t\tHeight='alThickness'\n",
        ),
    )
    gap = _part(
        "SRR_GapCut",
        _operation(
            "Box",
            "\t\t\t\tXPosition='0mm'\n\t\t\t\tYPosition='-ringGap/2'\n"
            "\t\t\t\tZPosition='ringZ'\n\t\t\t\tXSize='ringOuterRadius'\n"
            "\t\t\t\tYSize='ringGap'\n\t\t\t\tZSize='alThickness'\n",
        ),
    )
    return outer + inner + gap


def test_split_ring_requires_intersecting_inner_cut_and_radial_gap() -> None:
    evidence = verify_split_ring_geometry(_ring_fixture())
    assert evidence["boolean"]["tool_parts"] == [71, 80]
    assert evidence["inner_cutter_intersection_contract"]["inner_z"] == "ringZ"


def test_original_nonintersecting_inner_cutter_regression_is_refused() -> None:
    with pytest.raises(AedtEditRefusal, match="inner cutter postcondition failed"):
        verify_split_ring_geometry(_ring_fixture("cuboidPositionZ + cuboidSizeZ"))


def test_default_polar_srr_contract_is_71_point_sweep() -> None:
    parameters = PolarSrrFlowformParameters()
    assert parameters.validate() == 71
    assert parameters.ring_outer_radius_mm - parameters.ring_width_mm == pytest.approx(0.5)


def test_polar_parameters_reject_json_booleans_for_every_numeric_field() -> None:
    for field_name in PolarSrrFlowformParameters.__dataclass_fields__:
        with pytest.raises(ManifestError, match="finite numbers"):
            PolarSrrFlowformParameters.from_mapping({field_name: True})


def test_polar_request_file_rejects_duplicate_parameter_keys(tmp_path: Path) -> None:
    payload = {
        "schema": REQUEST_SCHEMA,
        "source": {"path": str(tmp_path / "source.aedt"), "sha256": "a" * 64},
        "floquet_template": {
            "path": str(tmp_path / "template.aedt"),
            "sha256": "b" * 64,
        },
        "target": {"path": str(tmp_path / "target.aedt")},
        "parameters": {"ring_width_mm": 0.4},
        "metadata": {},
    }
    raw = json.dumps(payload).replace(
        '"ring_width_mm": 0.4', '"ring_width_mm": 0.4, "ring_width_mm": 0.5'
    )
    request = tmp_path / "polar-request.json"
    request.write_text(raw, encoding="utf-8")

    with pytest.raises(ManifestError):
        PolarSrrFlowformRequest.from_json_file(request)
