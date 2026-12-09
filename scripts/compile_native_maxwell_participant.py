"""Compile preregistered analytic Maxwell output derivatives.

This participant-side program deliberately has no openEMS dependency.  It
produces a frozen complex S21 tangent for each requested physical family.  A
separate native runner later materializes and solves the signed geometries;
the native evaluator must not use those solutions to alter this declaration.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np


import runpy
from types import SimpleNamespace

_PROTOCOL_SOURCE = (
    Path(__file__).resolve().with_name("retained-data-protocol.py")
    if Path(__file__).name == "retained-worker-source.py"
    else Path(__file__).resolve().parents[1] / "python" / "simulation" / "scientific_compiler" / "native_maxwell_protocol.py"
)
if not _PROTOCOL_SOURCE.is_file() or _PROTOCOL_SOURCE.is_symlink() or bool(
    getattr(_PROTOCOL_SOURCE.stat(), "st_file_attributes", 0) & 0x400
):
    raise ValueError("native Maxwell protocol must be a regular non-reparse source")
protocol = SimpleNamespace(**runpy.run_path(str(_PROTOCOL_SOURCE)))



SCHEMA = "metaclaw.native-maxwell-participant-declarations/2.0"
C0 = 299_792_458.0
MU0 = 4.0e-7 * math.pi
MAXIMUM_FREQUENCY_COUNT = 4096
MAXIMUM_OPERATING_POINT_COUNT = 128


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_yaml(value: object) -> str:
    return protocol.identity(value)





def _load_yaml(path: Path) -> dict[str, Any]:
    return protocol.read_record(path, schema="metaclaw.native-maxwell-study-spec/2.0")


def _is_reparse(path: Path) -> bool:
    try:
        stat = path.lstat()
    except OSError:
        return False
    return path.is_symlink() or bool(
        getattr(stat, "st_file_attributes", 0) & 0x400
    )


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def _normalize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if set(spec) != {"schema", "frequencies_hz", "operating_points"}:
        raise ValueError("study spec fields are invalid")
    if spec.get("schema") != "metaclaw.native-maxwell-study-spec/2.0":
        raise ValueError("study spec schema is invalid")
    raw_frequencies = spec.get("frequencies_hz")
    if (
        not isinstance(raw_frequencies, list)
        or len(raw_frequencies) > MAXIMUM_FREQUENCY_COUNT
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in raw_frequencies
        )
    ):
        raise ValueError("frequency grid must be a list")
    frequencies = np.asarray(raw_frequencies, dtype=float)
    if (
        frequencies.ndim != 1
        or frequencies.size < 3
        or not np.all(np.isfinite(frequencies))
        or np.any(frequencies <= 0.0)
        or np.any(np.diff(frequencies) <= 0)
    ):
        raise ValueError("frequency grid is invalid")
    raw_points = spec.get("operating_points")
    if (
        not isinstance(raw_points, list)
        or not raw_points
        or len(raw_points) > MAXIMUM_OPERATING_POINT_COUNT
    ):
        raise ValueError("operating_points must be a nonempty list")
    normalized_points: list[dict[str, Any]] = []
    identifiers: set[str] = set()
    family_fields = {
        "guide_length": {"parameter_scale_m"},
        "guide_width": {"parameter_scale_m"},
        "dielectric_slab_permittivity": {
            "parameter_scale_eps_r",
            "slab_eps_r",
            "slab_thickness_m",
        },
    }
    parameter_names = {
        "guide_length": "guide_length_m",
        "guide_width": "guide_width_m",
        "dielectric_slab_permittivity": "slab_relative_permittivity",
    }
    common = {
        "operating_point_id",
        "family",
        "parameter_name",
        "width_m",
        "height_m",
        "length_m",
        "mesh_resolution_m",
    }
    for index, raw in enumerate(raw_points):
        if not isinstance(raw, dict):
            raise ValueError(f"operating point {index} must be an object")
        family = raw.get("family")
        if family not in family_fields:
            raise ValueError(f"unsupported participant family: {family}")
        if set(raw) != common | family_fields[family]:
            raise ValueError(f"operating point {index} fields are invalid")
        identifier = raw.get("operating_point_id")
        if (
            not isinstance(identifier, str)
            or not identifier
            or len(identifier) > 128
            or identifier in identifiers
        ):
            raise ValueError("operating point identifiers must be unique")
        identifiers.add(identifier)
        if raw.get("parameter_name") != parameter_names[family]:
            raise ValueError("parameter name does not match family")
        normalized = {
            "operating_point_id": identifier,
            "family": family,
            "parameter_name": parameter_names[family],
            "width_m": _finite_positive(raw["width_m"], "width_m"),
            "height_m": _finite_positive(raw["height_m"], "height_m"),
            "length_m": _finite_positive(raw["length_m"], "length_m"),
            "mesh_resolution_m": _finite_positive(
                raw["mesh_resolution_m"], "mesh_resolution_m"
            ),
        }
        if normalized["length_m"] <= 30.0 * normalized["mesh_resolution_m"]:
            raise ValueError("guide length does not leave a positive probe separation")
        if normalized["width_m"] <= normalized["height_m"]:
            raise ValueError("TE10 study requires width_m greater than height_m")
        for key in family_fields[family]:
            normalized[key] = _finite_positive(raw[key], key)
        if family == "guide_length" and (
            normalized["length_m"] - normalized["parameter_scale_m"]
            <= 30.0 * normalized["mesh_resolution_m"]
        ):
            raise ValueError("negative length perturbation collapses probe separation")
        if family == "guide_width" and (
            normalized["width_m"] - normalized["parameter_scale_m"]
            <= normalized["height_m"]
        ):
            raise ValueError("negative width perturbation invalidates TE10 geometry")
        minimum_width = (
            normalized["width_m"] - normalized["parameter_scale_m"]
            if family == "guide_width"
            else normalized["width_m"]
        )
        maximum_width = (
            normalized["width_m"] + normalized["parameter_scale_m"]
            if family == "guide_width"
            else normalized["width_m"]
        )
        _te10_beta(frequencies, minimum_width)
        maximum_eps_r = 1.0
        if family == "dielectric_slab_permittivity":
            if normalized["slab_thickness_m"] >= normalized["length_m"]:
                raise ValueError("slab thickness must be smaller than guide length")
            minimum_eps_r = (
                normalized["slab_eps_r"] - normalized["parameter_scale_eps_r"]
            )
            maximum_eps_r = (
                normalized["slab_eps_r"] + normalized["parameter_scale_eps_r"]
            )
            if minimum_eps_r <= 0.0:
                raise ValueError("negative perturbation makes slab epsilon nonpositive")
            _te10_beta(
                frequencies, normalized["width_m"], minimum_eps_r
            )
        # TE10 is the sole propagating mode only below both TE20 and TE01.
        # The highest permittivity and widest signed guide are the worst case.
        next_mode_cutoff_hz = min(
            C0 / (maximum_width * math.sqrt(maximum_eps_r)),
            C0 / (2.0 * normalized["height_m"] * math.sqrt(maximum_eps_r)),
        )
        if frequencies[-1] >= next_mode_cutoff_hz:
            raise ValueError("frequency grid exceeds the preregistered TE10-only band")
        normalized_points.append(normalized)
    return {
        "schema": "metaclaw.native-maxwell-study-spec/2.0",
        "frequencies_hz": [float(value) for value in frequencies],
        "operating_points": normalized_points,
    }


def _encode_complex(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.complex128).reshape(-1)
    return {
        "real": [float(value) for value in array.real],
        "imag": [float(value) for value in array.imag],
    }


def _te10_beta(frequencies: np.ndarray, width_m: float, eps_r: float = 1.0) -> np.ndarray:
    k0 = 2.0 * math.pi * frequencies / C0
    radicand = eps_r * k0**2 - (math.pi / width_m) ** 2
    if np.any(radicand <= 0):
        raise ValueError("all preregistered frequencies must be above cutoff")
    return np.sqrt(radicand)


def _slab_s21(
    frequencies: np.ndarray,
    *,
    width_m: float,
    slab_thickness_m: float,
    eps_r: float,
) -> np.ndarray:
    omega = 2.0 * math.pi * frequencies
    beta_air = _te10_beta(frequencies, width_m, 1.0)
    beta_slab = _te10_beta(frequencies, width_m, eps_r)
    z_air = omega * MU0 / beta_air
    z_slab = omega * MU0 / beta_slab
    phase = beta_slab * slab_thickness_m
    a = np.cos(phase)
    b = 1j * z_slab * np.sin(phase)
    c = 1j * np.sin(phase) / z_slab
    d = a
    return 2.0 / (a + b / z_air + c * z_air + d)


def analytic_tangent(
    family: str, frequencies: np.ndarray, operating_point: dict[str, Any]
) -> np.ndarray:
    """Return dS21/d(epsilon) from an analytic, non-FDTD declaration model."""

    width = float(operating_point["width_m"])
    length = float(operating_point["length_m"])
    mesh_resolution = float(operating_point["mesh_resolution_m"])
    beta = _te10_beta(frequencies, width)
    propagation_distance = length - 30.0 * mesh_resolution
    nominal_empty = np.exp(-1j * beta * propagation_distance)
    if family == "guide_length":
        scale = float(operating_point["parameter_scale_m"])
        return -1j * beta * scale * nominal_empty
    if family == "guide_width":
        scale = float(operating_point["parameter_scale_m"])
        dbeta_dwidth = math.pi**2 / (beta * width**3)
        return -1j * propagation_distance * dbeta_dwidth * scale * nominal_empty
    if family == "dielectric_slab_permittivity":
        eps_r = float(operating_point["slab_eps_r"])
        scale = float(operating_point["parameter_scale_eps_r"])
        thickness = float(operating_point["slab_thickness_m"])
        # This numerical differentiation is confined to the closed-form TE10
        # transmission-line participant model, never to evaluator/native data.
        step = 1.0e-5
        plus = _slab_s21(
            frequencies,
            width_m=width,
            slab_thickness_m=thickness,
            eps_r=eps_r + step * scale,
        )
        minus = _slab_s21(
            frequencies,
            width_m=width,
            slab_thickness_m=thickness,
            eps_r=eps_r - step * scale,
        )
        slab_nominal = _slab_s21(
            frequencies,
            width_m=width,
            slab_thickness_m=thickness,
            eps_r=eps_r,
        )
        dslab = (plus - minus) / (2.0 * step)
        # The slab transfer already contains exp(-j beta_air * thickness) when
        # eps_r=1, so only the outside-air length multiplies its derivative.
        outside_air_distance = propagation_distance - thickness
        if outside_air_distance <= 0.0:
            raise ValueError("slab occupies or exceeds the probe separation")
        return np.exp(-1j * beta * outside_air_distance) * dslab
    raise ValueError(f"unsupported participant family: {family}")


def compile_declarations(spec: dict[str, Any]) -> dict[str, Any]:
    spec = _normalize_spec(spec)
    frequencies = np.asarray(spec["frequencies_hz"], dtype=float)
    declarations = []
    for operating_point in spec["operating_points"]:
        family = str(operating_point["family"])
        tangent = analytic_tangent(family, frequencies, operating_point)
        if not np.all(np.isfinite(tangent)):
            raise ValueError("participant tangent is non-finite")
        declarations.append(
            {
                "operating_point_id": str(operating_point["operating_point_id"]),
                "family": family,
                "parameter_name": str(operating_point["parameter_name"]),
                "model": (
                    "closed_form_te10_uniform_guide"
                    if family != "dielectric_slab_permittivity"
                    else "closed_form_te10_abcd_dielectric_slab"
                ),
                "tangent_d_s21_d_epsilon": _encode_complex(tangent),
                "planted_wrong_sign_experimental_control": _encode_complex(-tangent),
            }
        )
    body = {
        "schema": SCHEMA,
        "study_spec_sha256": _sha256_yaml(spec),
        "frequencies_hz": [float(value) for value in frequencies],
        "declarations": declarations,
        "scope": "analytic_participant_model_no_native_solver_inputs",
        "native_results_used_to_construct_declaration": False,
        "source": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256_file(Path(__file__).resolve()),
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "process": {
            "pid": os.getpid(),
            "argv": list(sys.argv),
        },
    }
    return {**body, "body_sha256": _sha256_yaml(body)}


def _atomic_yaml_no_clobber(path: Path, value: object) -> None:
    protocol.write_record(path, value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = _load_yaml(args.spec)
    report = compile_declarations(spec)
    _atomic_yaml_no_clobber(args.output, report)
    print(protocol.canonical_text({"output": str(args.output.resolve()), "body_sha256": report["body_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
