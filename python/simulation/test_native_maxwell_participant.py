from __future__ import annotations

from scientific_compiler import native_maxwell_protocol as protocol
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import compile_native_maxwell_participant as participant


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "compile_native_maxwell_participant.py"


def _spec() -> dict[str, object]:
    common = {
        "width_m": 0.0107,
        "height_m": 0.0043,
        "length_m": 0.05,
        "mesh_resolution_m": 0.0004,
    }
    return {
        "schema": "metaclaw.native-maxwell-study-spec/2.0",
        "frequencies_hz": [20.0e9, 23.0e9, 26.0e9],
        "operating_points": [
            {
                **common,
                "operating_point_id": "length_00",
                "family": "guide_length",
                "parameter_name": "guide_length_m",
                "parameter_scale_m": 0.001,
            },
            {
                **common,
                "operating_point_id": "width_00",
                "family": "guide_width",
                "parameter_name": "guide_width_m",
                "parameter_scale_m": 0.0001,
            },
            {
                **common,
                "operating_point_id": "slab_00",
                "family": "dielectric_slab_permittivity",
                "parameter_name": "slab_relative_permittivity",
                "parameter_scale_eps_r": 0.02,
                "slab_eps_r": 1.05,
                "slab_thickness_m": 0.003,
            },
        ],
    }


def _decode(value: dict[str, object]) -> np.ndarray:
    return np.asarray(value["real"], dtype=float) + 1j * np.asarray(
        value["imag"], dtype=float
    )


def test_compiles_three_analytic_families_without_native_results() -> None:
    report = participant.compile_declarations(_spec())

    assert report["schema"] == participant.SCHEMA
    assert report["native_results_used_to_construct_declaration"] is False
    assert len(report["declarations"]) == 3
    body = dict(report)
    digest = body.pop("body_sha256")
    assert digest == participant._sha256_yaml(body)
    for declaration in report["declarations"]:
        tangent = _decode(declaration["tangent_d_s21_d_epsilon"])
        wrong = _decode(declaration["planted_wrong_sign_experimental_control"])
        assert np.all(np.isfinite(tangent))
        assert np.array_equal(wrong, -tangent)


def test_length_tangent_matches_closed_form_central_difference() -> None:
    spec = _spec()
    frequencies = np.asarray(spec["frequencies_hz"], dtype=float)
    point = spec["operating_points"][0]
    tangent = participant.analytic_tangent("guide_length", frequencies, point)
    beta = participant._te10_beta(frequencies, float(point["width_m"]))
    distance = float(point["length_m"]) - 30.0 * float(
        point["mesh_resolution_m"]
    )
    scale = float(point["parameter_scale_m"])
    step = 1.0e-5
    plus = np.exp(-1j * beta * (distance + step * scale))
    minus = np.exp(-1j * beta * (distance - step * scale))

    assert np.allclose(tangent, (plus - minus) / (2.0 * step), rtol=2e-10)


def test_width_tangent_matches_closed_form_central_difference() -> None:
    spec = _spec()
    frequencies = np.asarray(spec["frequencies_hz"], dtype=float)
    point = spec["operating_points"][1]
    tangent = participant.analytic_tangent("guide_width", frequencies, point)
    distance = float(point["length_m"]) - 30.0 * float(
        point["mesh_resolution_m"]
    )
    width = float(point["width_m"])
    scale = float(point["parameter_scale_m"])
    step = 1.0e-5

    def transfer(epsilon: float) -> np.ndarray:
        beta = participant._te10_beta(frequencies, width + epsilon * scale)
        return np.exp(-1j * beta * distance)

    finite_difference = (transfer(step) - transfer(-step)) / (2.0 * step)
    assert np.allclose(tangent, finite_difference, rtol=2e-9, atol=1e-10)


def test_slab_tangent_matches_total_transfer_central_difference() -> None:
    spec = _spec()
    frequencies = np.asarray(spec["frequencies_hz"], dtype=float)
    point = spec["operating_points"][2]
    tangent = participant.analytic_tangent(
        "dielectric_slab_permittivity", frequencies, point
    )
    width = float(point["width_m"])
    thickness = float(point["slab_thickness_m"])
    eps_r = float(point["slab_eps_r"])
    scale = float(point["parameter_scale_eps_r"])
    distance = float(point["length_m"]) - 30.0 * float(
        point["mesh_resolution_m"]
    )
    beta_air = participant._te10_beta(frequencies, width)
    outside_phase = np.exp(-1j * beta_air * (distance - thickness))
    step = 1.0e-5

    def transfer(epsilon: float) -> np.ndarray:
        return outside_phase * participant._slab_s21(
            frequencies,
            width_m=width,
            slab_thickness_m=thickness,
            eps_r=eps_r + epsilon * scale,
        )

    finite_difference = (transfer(step) - transfer(-step)) / (2.0 * step)
    assert np.allclose(tangent, finite_difference, rtol=2e-9, atol=1e-11)


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda value: value.update({"unexpected": True}), "study spec fields"),
        (
            lambda value: value["operating_points"].append(
                dict(value["operating_points"][0])
            ),
            "identifiers must be unique",
        ),
        (
            lambda value: value["operating_points"][0].update(
                {"parameter_name": "wrong"}
            ),
            "parameter name",
        ),
        (
            lambda value: value["operating_points"][0].update(
                {"native_result": [1, 2, 3]}
            ),
            "fields are invalid",
        ),
    ],
)
def test_rejects_ambiguous_or_native_informed_spec(mutation, message: str) -> None:
    spec = _spec()
    mutation(spec)

    with pytest.raises(ValueError, match=message):
        participant.compile_declarations(spec)


def test_cli_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    spec_path = tmp_path / "duplicate.yaml"
    spec_path.write_text(
        '{"schema":"metaclaw.native-maxwell-study-spec/2.0",'
        '"schema":"forged","frequencies_hz":[2e10,2.3e10,2.6e10],'
        '"operating_points":[]}',
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--spec",
            str(spec_path),
            "--output",
            str(tmp_path / "out.yaml"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "Duplicate mapping key" in completed.stderr
    assert not (tmp_path / "out.yaml").exists()


def test_cli_writes_once_and_refuses_to_clobber(tmp_path: Path) -> None:
    spec_path = tmp_path / "spec.yaml"
    output_path = tmp_path / "declarations.yaml"
    spec_path.write_text(protocol.canonical_text(_spec()), encoding="utf-8")
    command = [
        sys.executable,
        str(SCRIPT),
        "--spec",
        str(spec_path),
        "--output",
        str(output_path),
    ]

    first = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, check=False
    )
    original = output_path.read_bytes()
    second = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, check=False
    )

    assert first.returncode == 0
    assert second.returncode != 0
    assert output_path.read_bytes() == original
    assert "FileExistsError" in second.stderr


def test_rejects_multimode_slab_and_nonpositive_signed_epsilon() -> None:
    multimode = _spec()
    multimode["operating_points"][2]["slab_eps_r"] = 2.2
    multimode["operating_points"][2]["parameter_scale_eps_r"] = 0.2
    with pytest.raises(ValueError, match="TE10-only"):
        participant.compile_declarations(multimode)

    nonpositive = _spec()
    nonpositive["operating_points"][2]["slab_eps_r"] = 0.01
    nonpositive["operating_points"][2]["parameter_scale_eps_r"] = 0.02
    with pytest.raises(ValueError, match="nonpositive"):
        participant.compile_declarations(nonpositive)


@pytest.mark.parametrize("field", ["width_m", "height_m", "length_m"])
def test_rejects_boolean_physical_values(field: str) -> None:
    spec = _spec()
    spec["operating_points"][0][field] = True
    with pytest.raises(ValueError, match="must be numeric"):
        participant.compile_declarations(spec)


def test_rejects_boolean_frequencies_and_inventory_caps() -> None:
    boolean_frequency = _spec()
    boolean_frequency["frequencies_hz"][1] = True
    with pytest.raises(ValueError, match="frequency grid"):
        participant.compile_declarations(boolean_frequency)

    too_many_frequencies = _spec()
    too_many_frequencies["frequencies_hz"] = list(
        np.linspace(20.0e9, 26.0e9, participant.MAXIMUM_FREQUENCY_COUNT + 1)
    )
    with pytest.raises(ValueError, match="frequency grid"):
        participant.compile_declarations(too_many_frequencies)

    too_many_points = _spec()
    template = too_many_points["operating_points"][0]
    too_many_points["operating_points"] = [
        {**template, "operating_point_id": f"length_{index:03d}"}
        for index in range(participant.MAXIMUM_OPERATING_POINT_COUNT + 1)
    ]
    with pytest.raises(ValueError, match="operating_points"):
        participant.compile_declarations(too_many_points)


def test_rejects_reparse_spec_when_symlinks_are_available(tmp_path: Path) -> None:
    target = tmp_path / "target.yaml"
    link = tmp_path / "link.yaml"
    target.write_text(protocol.canonical_text(_spec()), encoding="utf-8")
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("host does not permit test symlinks")

    with pytest.raises(ValueError, match="non-reparse"):
        participant._load_yaml(link)
