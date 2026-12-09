"""Fail-closed broker and independent replay for native Maxwell output reassembly.

This module deliberately certifies only file-backed, output-level openEMS
executions.  openEMS does not export its assembled ``A``, ``b`` or ``C``
operators, so a verified run is not a native operator/B2 certificate and is
not evidence of an independent external evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from . import native_maxwell_protocol as protocol
from modules.bounded_streaming_process import (
    BoundedStreamingProcessError,
    run_bounded_streaming_process,
)


WORKER_SCHEMA = "metaclaw.native-maxwell-openems-evaluator/2.0"
BROKER_SCHEMA = "metaclaw.native-maxwell-reassembly-broker/2.0"
VERIFIED_SCHEMA = "metaclaw.native-maxwell-output-reassembly/2.0"
CASE_SCHEMA = "metaclaw.native-maxwell-openems-case/2.0"
RAW_NAMES = ("port_ut_0", "port_it_0", "port_ut_1", "port_it_1")
C0 = 299_792_458.0
MU0 = 4.0e-7 * math.pi
CSXCAD_UNIT_M = 1.0e-6
MAX_YAML_BYTES = 16 * 1024 * 1024
MAX_TRACE_BYTES = 512 * 1024 * 1024
# Native timestamps are decimal text, so a mathematically uniform clock can
# acquire sub-ULP step variation after serialization and subtraction.  Accept
# only a sub-ppm departure from one clock and independently cap the resulting
# per-step Fourier phase perturbation at the highest replayed frequency.
MAX_RELATIVE_TIME_STEP_JITTER = 1.0e-6
MAX_TIME_STEP_PHASE_PERTURBATION_RAD = 1.0e-6

ROLE_BINDINGS = {
    "evaluator_nominal_a": (
        "evaluator",
        0.0,
        0.0,
        "independent_evaluator_parameter_mapper/1.0",
    ),
    "evaluator_nominal_b": (
        "evaluator",
        0.0,
        0.0,
        "independent_evaluator_parameter_mapper/1.0",
    ),
    "evaluator_minus_coarse": (
        "evaluator",
        -1.0,
        -1.0,
        "independent_evaluator_parameter_mapper/1.0",
    ),
    "evaluator_plus_coarse": (
        "evaluator",
        1.0,
        1.0,
        "independent_evaluator_parameter_mapper/1.0",
    ),
    "evaluator_minus_fine": (
        "evaluator",
        -0.5,
        -0.5,
        "independent_evaluator_parameter_mapper/1.0",
    ),
    "evaluator_plus_fine": (
        "evaluator",
        0.5,
        0.5,
        "independent_evaluator_parameter_mapper/1.0",
    ),
    "sut_nominal": ("sut", 0.0, 0.0, "research_sut_parameter_mapper/1.0"),
    "sut_correct_plus": ("sut", 1.0, 1.0, "research_sut_parameter_mapper/1.0"),
    "sut_wrong_plus": ("sut", 1.0, -1.0, "research_sut_planted_wrong_sign_mapper/1.0"),
}

SAFE_SCOPE = {
    "local_native_separate_path_pilot": True,
    "external_evaluator_signed_native": False,
    "independent_evaluator_attestation": False,
    "publication_authorized": False,
    "physical_fault_models_executed_natively": True,
    "fault_arrays_derived_from_clean": False,
    "raw_sparameters_independently_recomputed": True,
    "sut_and_evaluator_assembly_sources_distinct": False,
    "operator_matrices_exported": False,
    "native_uniform_B2_certificate": False,
    "performance_claim_authorized": False,
}
WORKER_SCOPE = {
    "local_separate_path_only": True,
    "independent_evaluator_attestation": False,
    "publication_claim_authorized": False,
    "operator_claim_authorized": False,
    "b2_claim_authorized": False,
    "performance_claim_authorized": False,
}


class NativeReassemblyError(ValueError):
    """Native evidence is malformed, untrusted, or scientifically insufficient."""


@dataclass(frozen=True)
class NativeWorkerRequest:
    """Pinned inputs for one evaluator-owned native worker invocation."""

    case: Mapping[str, Any]
    evidence_dir: Path | str
    worker_interpreter: Path | str
    worker_source: Path | str
    openems_executable: Path | str
    expected_worker_source_sha256: str
    expected_assembly_source_sha256: str
    expected_openems_executable_sha256: str
    expected_protocol_source_sha256: str
    expected_codec_source_sha256: str
    timeout_seconds: float = 900.0
    threads: int = 1


def _canonical_bytes(value: object) -> bytes:
    return protocol.canonical_bytes(value)


def _sha256_yaml(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()





def _regular(path: Path | str, label: str, *, maximum: int | None = None) -> Path:
    candidate = Path(os.path.abspath(Path(path).expanduser()))
    if not candidate.is_file() or candidate.is_symlink():
        raise NativeReassemblyError(f"{label} must be a regular non-link file")
    if maximum is not None and candidate.stat().st_size > maximum:
        raise NativeReassemblyError(f"{label} exceeds its size bound")
    return candidate


def _load_yaml(path: Path | str) -> tuple[dict[str, Any], Path]:
    source = _regular(path, "report", maximum=MAX_YAML_BYTES)
    try:
        value = protocol.read_record(source, schema=WORKER_SCHEMA, max_bytes=MAX_YAML_BYTES)
    except ValueError as exc:
        raise NativeReassemblyError("report is not current YAML") from exc
    return value, source


def _artifact(root: Path, value: Any, expected_name: str | None = None) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"name", "sha256", "size_bytes"}:
        raise NativeReassemblyError("artifact receipt fields are invalid")
    name = value["name"]
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise NativeReassemblyError("artifact name is unsafe")
    if expected_name is not None and name != expected_name:
        raise NativeReassemblyError(f"expected artifact {expected_name}")
    path = _regular(root / name, f"artifact {name}")
    if path.parent != root or path.stat().st_size != value["size_bytes"]:
        raise NativeReassemblyError(f"artifact size/path mismatch: {name}")
    digest = value["sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or _sha256_file(path) != digest:
        raise NativeReassemblyError(f"artifact hash mismatch: {name}")
    return path


def _finite(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NativeReassemblyError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        raise NativeReassemblyError(f"{label} is invalid")
    return result


def _normalize_expected_case(case: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(case, Mapping) or case.get("schema") != CASE_SCHEMA:
        raise NativeReassemblyError("case schema is invalid")
    family = case.get("family")
    extra = {"slab_thickness_m"} if family == "dielectric_slab_permittivity" else set()
    expected_fields = {
        "schema",
        "operating_point_id",
        "role",
        "assembly_role",
        "assembly_variant_id",
        "family",
        "canonical_intent_epsilon",
        "base_parameter",
        "parameter_scale",
        "width_m",
        "height_m",
        "length_m",
        "mesh_resolution_m",
        "mesh_cells_per_wavelength",
        "frequencies_hz",
    } | extra
    if set(case) != expected_fields:
        raise NativeReassemblyError("case fields are invalid")
    role = case.get("role")
    if role not in ROLE_BINDINGS:
        raise NativeReassemblyError("case role is invalid")
    assembly, canonical, physical, variant = ROLE_BINDINGS[str(role)]
    if (
        case.get("assembly_role") != assembly
        or case.get("assembly_variant_id") != variant
        or _finite(case.get("canonical_intent_epsilon"), "canonical epsilon")
        != canonical
    ):
        raise NativeReassemblyError("case role binding is invalid")
    result = dict(case)
    base = _finite(case.get("base_parameter"), "base_parameter", positive=True)
    scale = _finite(case.get("parameter_scale"), "parameter_scale", positive=True)
    for field in ("width_m", "height_m", "length_m", "mesh_resolution_m"):
        _finite(case.get(field), field, positive=True)
    frequencies = case.get("frequencies_hz")
    if not isinstance(frequencies, list) or not 3 <= len(frequencies) <= 4096:
        raise NativeReassemblyError("frequency grid is invalid")
    freq = [_finite(item, "frequency", positive=True) for item in frequencies]
    if any(right <= left for left, right in zip(freq, freq[1:])):
        raise NativeReassemblyError("frequency grid is not strictly increasing")
    nominal_width = float(result["width_m"])
    nominal_height = float(result["height_m"])
    nominal_length = float(result["length_m"])
    result["nominal_width_m"] = nominal_width
    result["nominal_height_m"] = nominal_height
    result["nominal_length_m"] = nominal_length
    result["physical_epsilon"] = physical
    result["physical_parameter"] = base + physical * scale
    if result["family"] == "guide_length":
        if base != nominal_length:
            raise NativeReassemblyError(
                "guide-length base parameter must equal nominal length"
            )
        result["length_m"] = result["physical_parameter"]
    elif result["family"] == "guide_width":
        if base != nominal_width:
            raise NativeReassemblyError(
                "guide-width base parameter must equal nominal width"
            )
        result["width_m"] = result["physical_parameter"]
    elif result["family"] == "dielectric_slab_permittivity":
        result["slab_relative_permittivity"] = result["physical_parameter"]
    else:
        raise NativeReassemblyError("case family is invalid")
    if result["width_m"] <= result["height_m"]:
        raise NativeReassemblyError("TE10 geometry is invalid")
    if result["length_m"] <= 30.0 * result["mesh_resolution_m"]:
        raise NativeReassemblyError("ports are not mesh-separated")
    result["mesh_design_width_m"] = (
        base + scale if family == "guide_width" else nominal_width
    )
    result["mesh_design_height_m"] = nominal_height
    result["mesh_design_length_m"] = (
        base + scale if family == "guide_length" else nominal_length
    )
    result["mesh_design_relative_permittivity"] = (
        base + scale if family == "dielectric_slab_permittivity" else 1.0
    )
    physical_eps_r = float(result.get("slab_relative_permittivity", 1.0))
    design_eps_r = float(result["mesh_design_relative_permittivity"])
    cells_per_wavelength = case.get("mesh_cells_per_wavelength")
    if (
        isinstance(cells_per_wavelength, bool)
        or not isinstance(cells_per_wavelength, int)
        or cells_per_wavelength not in {20, 30, 40}
    ):
        raise NativeReassemblyError("mesh_cells_per_wavelength must be 20, 30, or 40")
    result["mesh_cells_per_wavelength"] = cells_per_wavelength
    result["mesh_max_cell_m"] = C0 / (
        freq[-1] * math.sqrt(design_eps_r) * cells_per_wavelength
    )
    te10_cutoff = C0 / (2.0 * result["width_m"] * math.sqrt(physical_eps_r))
    next_mode_cutoff = min(
        C0 / (result["width_m"] * math.sqrt(physical_eps_r)),
        C0 / (2.0 * result["height_m"] * math.sqrt(physical_eps_r)),
    )
    if freq[0] <= te10_cutoff:
        raise NativeReassemblyError("TE10 frequency is below cutoff")
    if freq[-1] >= next_mode_cutoff:
        raise NativeReassemblyError("frequency grid is not single-mode TE10")
    result["frequencies_hz"] = freq
    return result


def _mesh_lines(
    length: float, resolution: float, *, design_length: float | None = None
) -> np.ndarray:
    reference = length if design_length is None else design_length
    count = max(1, int(math.ceil(reference / resolution)))
    return np.linspace(0.0, length, count + 1)


def _anchored_z_mesh_contract(case: Mapping[str, Any]) -> dict[str, Any]:
    """Reassemble the worker's fixed-connectivity, feature-anchored z mesh."""

    length = float(case["length_m"])
    design_length = float(case["mesh_design_length_m"])
    increment = float(case["mesh_resolution_m"])
    resolution = float(case["mesh_max_cell_m"])
    actual_anchors = [
        0.0,
        10.0 * increment,
        15.0 * increment,
        length - 15.0 * increment,
        length - 10.0 * increment,
        length,
    ]
    design_anchors = [
        0.0,
        10.0 * increment,
        15.0 * increment,
        design_length - 15.0 * increment,
        design_length - 10.0 * increment,
        design_length,
    ]
    if case["family"] == "dielectric_slab_permittivity":
        thickness = float(case["slab_thickness_m"])
        actual_start = (length - thickness) / 2.0
        design_start = (design_length - thickness) / 2.0
        actual_anchors[3:3] = [actual_start, actual_start + thickness]
        design_anchors[3:3] = [design_start, design_start + thickness]
    if any(right <= left for left, right in zip(actual_anchors, actual_anchors[1:])):
        raise NativeReassemblyError(
            "physical z feature planes are not strictly ordered"
        )
    if any(right <= left for left, right in zip(design_anchors, design_anchors[1:])):
        raise NativeReassemblyError("design z feature planes are not strictly ordered")

    lines = [actual_anchors[0]]
    segment_cell_counts = []
    anchor_indices = [0]
    for actual_left, actual_right, design_left, design_right in zip(
        actual_anchors,
        actual_anchors[1:],
        design_anchors,
        design_anchors[1:],
    ):
        count = max(1, int(math.ceil((design_right - design_left) / resolution)))
        segment_cell_counts.append(count)
        lines.extend(
            actual_left + (actual_right - actual_left) * index / count
            for index in range(1, count)
        )
        lines.append(actual_right)
        anchor_indices.append(anchor_indices[-1] + count)
    values = np.asarray(lines, dtype=float)
    cell_sizes = np.diff(values)
    if (
        values.size < 2
        or np.any(~np.isfinite(values))
        or np.any(cell_sizes <= 0.0)
        or float(np.min(cell_sizes)) < 0.45 * float(np.max(cell_sizes))
    ):
        raise NativeReassemblyError("anchored z mesh contains a sliver cell")
    return {
        "lines": values,
        "design_anchors_m": design_anchors,
        "segment_cell_counts": segment_cell_counts,
        "anchor_indices": anchor_indices,
    }


def _xml_numbers(element: ET.Element | None, label: str) -> np.ndarray:
    if element is None or element.text is None:
        raise NativeReassemblyError(f"XML {label} is missing")
    try:
        values = np.asarray(
            [float(item) for item in element.text.split(",")], dtype=float
        )
    except ValueError as exc:
        raise NativeReassemblyError(f"XML {label} is invalid") from exc
    if values.size < 2 or not np.all(np.isfinite(values)):
        raise NativeReassemblyError(f"XML {label} is invalid")
    if int(element.attrib.get("Qty", -1)) != values.size:
        raise NativeReassemblyError(f"XML {label} quantity mismatch")
    return values


def _verify_xml_semantics(path: Path, case: Mapping[str, Any]) -> dict[str, Any]:
    """Independently bind the emitted CSXCAD XML to the normalized case."""

    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise NativeReassemblyError("openEMS XML is not parseable") from exc
    if root.tag != "openEMS":
        raise NativeReassemblyError("openEMS XML root is invalid")
    fdtd = root.find("./FDTD")
    excitation = root.find("./FDTD/Excitation")
    boundary = root.find("./FDTD/BoundaryCond")
    if fdtd is None or excitation is None or boundary is None:
        raise NativeReassemblyError("openEMS FDTD contract is incomplete")
    if fdtd.attrib.get("NumberOfTimesteps") != "2000000" or not math.isclose(
        float(fdtd.attrib.get("endCriteria", "nan")), 1.0e-6, rel_tol=0.0, abs_tol=1e-15
    ):
        raise NativeReassemblyError("openEMS timestep/end criterion mismatch")
    frequencies = np.asarray(case["frequencies_hz"], dtype=float)
    if not (
        math.isclose(
            float(excitation.attrib.get("f0", "nan")),
            float((frequencies[0] + frequencies[-1]) / 2.0),
            rel_tol=1e-12,
        )
        and math.isclose(
            float(excitation.attrib.get("fc", "nan")),
            float((frequencies[-1] - frequencies[0]) / 2.0),
            rel_tol=1e-12,
        )
    ):
        raise NativeReassemblyError("openEMS excitation band mismatch")
    expected_boundaries = {
        "xmin": "PEC",
        "xmax": "PEC",
        "ymin": "PEC",
        "ymax": "PEC",
        "zmin": "PML_8",
        "zmax": "PML_8",
    }
    if any(
        boundary.attrib.get(key) != value for key, value in expected_boundaries.items()
    ):
        raise NativeReassemblyError("openEMS boundary semantics mismatch")
    grid = root.find("./ContinuousStructure/RectilinearGrid")
    if grid is None or not math.isclose(
        float(grid.attrib.get("DeltaUnit", "nan")),
        CSXCAD_UNIT_M,
        rel_tol=0.0,
        abs_tol=1e-18,
    ):
        raise NativeReassemblyError("openEMS grid unit mismatch")
    axes: list[np.ndarray] = []
    port_increment = float(case["mesh_resolution_m"])
    mesh_max = float(case["mesh_max_cell_m"])
    for tag, dimension in zip(
        ("XLines", "YLines", "ZLines"),
        (case["width_m"], case["height_m"], case["length_m"]),
    ):
        observed = _xml_numbers(grid.find(tag), tag) * CSXCAD_UNIT_M
        design_axis = {"XLines": "width", "YLines": "height", "ZLines": "length"}[tag]
        if tag == "ZLines":
            expected = _anchored_z_mesh_contract(case)["lines"]
        else:
            expected = _mesh_lines(
                float(dimension),
                mesh_max,
                design_length=float(case[f"mesh_design_{design_axis}_m"]),
            )
        if observed.shape != expected.shape or not np.allclose(
            observed, expected, rtol=2e-12, atol=1e-15
        ):
            raise NativeReassemblyError(
                f"openEMS {tag} does not encode the physical case"
            )
        axes.append(observed)
    properties = root.find("./ContinuousStructure/Properties")
    if properties is None:
        raise NativeReassemblyError("openEMS property set is missing")
    property_nodes = list(properties)
    allowed_tags = {"Excitation", "ProbeBox"}
    expected_names = {"port_excite_0", *RAW_NAMES}
    if case["family"] == "dielectric_slab_permittivity":
        allowed_tags.add("Material")
        expected_names.add("dielectric_slab")
    observed_names = {str(item.attrib.get("Name")) for item in property_nodes}
    if (
        any(item.tag not in allowed_tags for item in property_nodes)
        or observed_names != expected_names
        or len(property_nodes) != len(expected_names)
    ):
        raise NativeReassemblyError("openEMS property inventory is not exact")
    port_excitation = next(
        (item for item in property_nodes if item.tag == "Excitation"), None
    )
    if (
        port_excitation is None
        or port_excitation.attrib.get("Name") != "port_excite_0"
        or port_excitation.attrib.get("Enabled") != "1"
        or port_excitation.attrib.get("Type") != "0"
    ):
        raise NativeReassemblyError("openEMS port excitation contract is invalid")
    try:
        excite = [
            float(item) for item in port_excitation.attrib.get("Excite", "").split(",")
        ]
    except ValueError as exc:
        raise NativeReassemblyError("openEMS excitation vector is invalid") from exc
    excitation_box = port_excitation.find("./Primitives/Box")
    excitation_p1, excitation_p2 = (
        excitation_box.find(name) if excitation_box is not None else None
        for name in ("P1", "P2")
    )
    if excitation_p1 is None or excitation_p2 is None or excite != [1.0, 1.0, 0.0]:
        raise NativeReassemblyError("openEMS excitation vector/geometry is missing")
    excitation_z = 10.0 * port_increment
    excitation_observed = [
        CSXCAD_UNIT_M * float(excitation_p1.attrib["X"]),
        CSXCAD_UNIT_M * float(excitation_p1.attrib["Y"]),
        CSXCAD_UNIT_M * float(excitation_p1.attrib["Z"]),
        CSXCAD_UNIT_M * float(excitation_p2.attrib["X"]),
        CSXCAD_UNIT_M * float(excitation_p2.attrib["Y"]),
        CSXCAD_UNIT_M * float(excitation_p2.attrib["Z"]),
    ]
    if not np.allclose(
        excitation_observed,
        [
            0.0,
            0.0,
            excitation_z,
            float(case["width_m"]),
            float(case["height_m"]),
            excitation_z,
        ],
        rtol=2e-6,
        atol=2e-10,
    ):
        raise NativeReassemblyError("openEMS excitation box does not match the case")
    probes: dict[str, ET.Element] = {
        str(item.attrib.get("Name")): item for item in properties.findall("ProbeBox")
    }
    if set(RAW_NAMES) - set(probes):
        raise NativeReassemblyError("openEMS port probes are incomplete")
    expected_z = {
        "port_ut_0": 15.0 * port_increment,
        "port_it_0": 15.0 * port_increment,
        "port_ut_1": float(case["length_m"]) - 15.0 * port_increment,
        "port_it_1": float(case["length_m"]) - 15.0 * port_increment,
    }
    for name, z in expected_z.items():
        p1 = probes[name].find("./Primitives/Box/P1")
        p2 = probes[name].find("./Primitives/Box/P2")
        if p1 is None or p2 is None:
            raise NativeReassemblyError(f"openEMS probe geometry is missing: {name}")
        observed = [
            CSXCAD_UNIT_M * float(p1.attrib["X"]),
            CSXCAD_UNIT_M * float(p1.attrib["Y"]),
            CSXCAD_UNIT_M * float(p1.attrib["Z"]),
            CSXCAD_UNIT_M * float(p2.attrib["X"]),
            CSXCAD_UNIT_M * float(p2.attrib["Y"]),
            CSXCAD_UNIT_M * float(p2.attrib["Z"]),
        ]
        expected_box = [0.0, 0.0, z, float(case["width_m"]), float(case["height_m"]), z]
        if not np.allclose(observed, expected_box, rtol=2e-6, atol=2e-10):
            raise NativeReassemblyError(
                f"openEMS probe reference plane mismatch: {name}"
            )
    if case["family"] == "dielectric_slab_permittivity":
        material = next(
            (
                item
                for item in properties.findall("Material")
                if item.attrib.get("Name") == "dielectric_slab"
            ),
            None,
        )
        if material is None:
            raise NativeReassemblyError("dielectric slab material is missing")
        material_property = material.find("./Property")
        try:
            epsilon = [
                float(item)
                for item in (
                    material_property.attrib.get("Epsilon", "")
                    if material_property is not None
                    else ""
                ).split(",")
            ]
            mue = [
                float(item)
                for item in (
                    material_property.attrib.get("Mue", "")
                    if material_property is not None
                    else ""
                ).split(",")
            ]
            kappa = [
                float(item)
                for item in (
                    material_property.attrib.get("Kappa", "")
                    if material_property is not None
                    else ""
                ).split(",")
            ]
            sigma = [
                float(item)
                for item in (
                    material_property.attrib.get("Sigma", "")
                    if material_property is not None
                    else ""
                ).split(",")
            ]
        except ValueError as exc:
            raise NativeReassemblyError(
                "dielectric slab material property is invalid"
            ) from exc
        box = material.find("./Primitives/Box")
        p1, p2 = (box.find(name) if box is not None else None for name in ("P1", "P2"))
        if (
            p1 is None
            or p2 is None
            or material.attrib.get("Isotropy") != "1"
            or len(epsilon) != 3
            or not math.isclose(
                epsilon[0],
                float(case["slab_relative_permittivity"]),
                rel_tol=2e-12,
            )
            or epsilon[1:] != [1.0, 1.0]
            or mue != [1.0, 1.0, 1.0]
            or kappa != [0.0, 0.0, 0.0]
            or sigma != [0.0, 0.0, 0.0]
        ):
            raise NativeReassemblyError("dielectric slab material semantics mismatch")
        start = (float(case["length_m"]) - float(case["slab_thickness_m"])) / 2.0
        expected_box = [
            0.0,
            0.0,
            start,
            float(case["width_m"]),
            float(case["height_m"]),
            start + float(case["slab_thickness_m"]),
        ]
        observed = [
            CSXCAD_UNIT_M * float(p1.attrib["X"]),
            CSXCAD_UNIT_M * float(p1.attrib["Y"]),
            CSXCAD_UNIT_M * float(p1.attrib["Z"]),
            CSXCAD_UNIT_M * float(p2.attrib["X"]),
            CSXCAD_UNIT_M * float(p2.attrib["Y"]),
            CSXCAD_UNIT_M * float(p2.attrib["Z"]),
        ]
        if not np.allclose(observed, expected_box, rtol=2e-6, atol=2e-10):
            raise NativeReassemblyError("dielectric slab geometry mismatch")
    maximum_cell = max(float(np.max(np.diff(axis))) for axis in axes)
    eps_r = float(case.get("slab_relative_permittivity", 1.0))
    ppw = C0 / (float(frequencies[-1]) * math.sqrt(eps_r) * maximum_cell)
    return {
        "grid_line_counts": [int(axis.size) for axis in axes],
        "actual_cells": int(np.prod([axis.size - 1 for axis in axes])),
        "maximum_cell_size_m": maximum_cell,
        "minimum_points_per_wavelength": ppw,
        "mesh_cells_per_wavelength": int(case["mesh_cells_per_wavelength"]),
        "port_plane_increment_m": port_increment,
        "port_reference_plane_offsets_m": [
            15.0 * port_increment,
            float(case["length_m"]) - 15.0 * port_increment,
        ],
    }


def _read_trace(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = _regular(path, path.name, maximum=MAX_TRACE_BYTES)
    rows: list[tuple[float, float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("%"):
            continue
        fields = line.split()
        if len(fields) != 3:
            raise NativeReassemblyError(f"{path.name} must have three columns")
        values = tuple(float(item) for item in fields)
        if not all(math.isfinite(item) for item in values):
            raise NativeReassemblyError(f"{path.name} contains non-finite data")
        rows.append(values)
    array = np.asarray(rows, dtype=float)
    if array.shape[0] < 16 or np.any(np.diff(array[:, 0]) <= 0.0):
        raise NativeReassemblyError(f"{path.name} has an invalid time grid")
    amplitude = np.abs(array[:, 1])
    qualified = amplitude >= 1.0e-3 * float(np.max(amplitude))
    if not np.any(qualified) or float(np.min(np.abs(array[qualified, 2]))) < 0.95:
        raise NativeReassemblyError(
            f"{path.name} fails the amplitude-qualified mode-purity gate"
        )
    return array[:, 0], array[:, 1], array[:, 2]


def _time_grid_diagnostics(
    times: np.ndarray, maximum_frequency_hz: float
) -> dict[str, float | int]:
    deltas = np.diff(times)
    spacing = float(np.mean(deltas))
    maximum_deviation = float(np.max(np.abs(deltas - spacing)))
    relative_jitter = maximum_deviation / spacing
    phase_perturbation = 2.0 * math.pi * maximum_frequency_hz * maximum_deviation
    diagnostics: dict[str, float | int] = {
        "sample_count": int(times.size),
        "maximum_frequency_hz": maximum_frequency_hz,
        "mean_time_step_s": spacing,
        "minimum_time_step_s": float(np.min(deltas)),
        "maximum_time_step_s": float(np.max(deltas)),
        "maximum_absolute_time_step_deviation_s": maximum_deviation,
        "maximum_relative_time_step_jitter": relative_jitter,
        "maximum_time_step_phase_perturbation_rad": phase_perturbation,
        "relative_time_step_jitter_limit": MAX_RELATIVE_TIME_STEP_JITTER,
        "time_step_phase_perturbation_limit_rad": (
            MAX_TIME_STEP_PHASE_PERTURBATION_RAD
        ),
    }
    if (
        not math.isfinite(spacing)
        or spacing <= 0.0
        or not math.isfinite(relative_jitter)
        or relative_jitter > MAX_RELATIVE_TIME_STEP_JITTER
        or not math.isfinite(phase_perturbation)
        or phase_perturbation > MAX_TIME_STEP_PHASE_PERTURBATION_RAD
    ):
        raise NativeReassemblyError("native trace timing jitter exceeds replay bounds")
    return diagnostics


def _dft(
    trace: tuple[np.ndarray, np.ndarray, np.ndarray], frequencies: np.ndarray
) -> tuple[np.ndarray, dict[str, float | int]]:
    times, samples, _purity = trace
    diagnostics = _time_grid_diagnostics(times, float(np.max(frequencies)))
    spacing = float(diagnostics["mean_time_step_s"])
    return (
        np.asarray(
            [
                2.0
                * spacing
                * np.sum(samples * np.exp(-2j * math.pi * frequency * times))
                for frequency in frequencies
            ]
        ),
        diagnostics,
    )


def _numeric_trace_bundle_sha256(root: Path) -> str:
    digest = hashlib.sha256(b"metaclaw.native-ui-numeric-bundle/1.0\0")
    for name in RAW_NAMES:
        arrays = _read_trace(root / name)
        digest.update(name.encode("ascii") + b"\0")
        for values in arrays:
            canonical = np.ascontiguousarray(values, dtype="<f8")
            digest.update(len(canonical).to_bytes(8, "big"))
            digest.update(canonical.tobytes())
    return digest.hexdigest()


def recompute_raw_sparameters(
    root: Path, case: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Recompute TE10 S11/S21 from retained raw U/I without openEMS imports."""

    frequencies = np.asarray(case["frequencies_hz"], dtype=float)
    traces = {name: _read_trace(root / name) for name in RAW_NAMES}
    transforms: dict[str, np.ndarray] = {}
    time_grid_diagnostics: dict[str, dict[str, float | int]] = {}
    for name, trace in traces.items():
        transforms[name], time_grid_diagnostics[name] = _dft(trace, frequencies)
    ut0 = transforms["port_ut_0"]
    it0 = transforms["port_it_0"]
    ut1 = transforms["port_ut_1"]
    it1 = transforms["port_it_1"]
    beta2 = (2.0 * math.pi * frequencies / C0) ** 2 - (
        math.pi / float(case["width_m"])
    ) ** 2
    if np.any(beta2 <= 0.0):
        raise NativeReassemblyError("TE10 impedance is evanescent")
    impedance = 2.0 * math.pi * frequencies * MU0 / np.sqrt(beta2)
    incident = (ut0 + impedance * it0) / 2.0
    if np.any(np.abs(incident) <= np.finfo(float).tiny):
        raise NativeReassemblyError("raw incident wave is zero")
    return {
        "frequencies_hz": frequencies,
        "s11": (ut0 - impedance * it0) / (2.0 * incident),
        "s21": (ut1 - impedance * it1) / (2.0 * incident),
        "time_grid_diagnostics": time_grid_diagnostics,
    }


def _decode_complex(value: Any, length: int, label: str) -> np.ndarray:
    if not isinstance(value, Mapping) or set(value) != {"real", "imag"}:
        raise NativeReassemblyError(f"{label} encoding is invalid")
    real = np.asarray(value["real"], dtype=float)
    imag = np.asarray(value["imag"], dtype=float)
    if (
        real.shape != (length,)
        or imag.shape != (length,)
        or not (np.all(np.isfinite(real)) and np.all(np.isfinite(imag)))
    ):
        raise NativeReassemblyError(f"{label} values are invalid")
    return real + 1j * imag


def verify_native_maxwell_run(
    report_path: Path | str,
    *,
    expected_case: Mapping[str, Any],
    trusted_worker_source_sha256: str,
    trusted_assembly_source_sha256: str,
    trusted_openems_executable_sha256: str,
    trusted_protocol_source_sha256: str,
    trusted_codec_source_sha256: str,
) -> dict[str, Any]:
    """Strictly replay one worker report and independently derive S from raw U/I."""

    report, path = _load_yaml(report_path)
    root = path.parent
    if report.get("schema") != WORKER_SCHEMA:
        raise NativeReassemblyError("worker report schema is invalid")
    claimed_hash = report.get("report_sha256")
    unsigned = dict(report)
    unsigned.pop("report_sha256", None)
    if claimed_hash != _sha256_yaml(unsigned):
        raise NativeReassemblyError("worker report self-hash mismatch")
    execution_id = report.get("execution_id")
    if not isinstance(execution_id, str) or len(execution_id) != 32:
        raise NativeReassemblyError("execution_id is invalid")
    expected = dict(expected_case)
    normalized = _normalize_expected_case(expected)
    if report.get("case") != expected or report.get("case_sha256") != _sha256_yaml(
        expected
    ):
        raise NativeReassemblyError("physical case binding mismatch")
    report_normalized = report.get("normalized_case")
    if (
        not isinstance(report_normalized, Mapping)
        or report.get("normalized_case_sha256") != _sha256_yaml(report_normalized)
        or any(report_normalized.get(key) != value for key, value in normalized.items())
        or set(report_normalized)
        != set(normalized) | {"assembly_source_path", "assembly_source_sha256"}
    ):
        raise NativeReassemblyError("normalized physical model mismatch")
    if (
        report.get("physical_epsilon") != normalized["physical_epsilon"]
        or report.get("physical_parameter") != normalized["physical_parameter"]
    ):
        raise NativeReassemblyError("signed physical parameter mismatch")
    expected_top = {
        "operating_point_id": normalized["operating_point_id"],
        "role": normalized["role"],
        "assembly_role": normalized["assembly_role"],
        "canonical_intent_epsilon": normalized["canonical_intent_epsilon"],
        "family": normalized["family"],
        "frequencies_hz": normalized["frequencies_hz"],
    }
    if any(report.get(key) != value for key, value in expected_top.items()):
        raise NativeReassemblyError("top-level physical case binding mismatch")

    generator = report.get("generator")
    if not isinstance(generator, Mapping):
        raise NativeReassemblyError("generator identity is missing")
    retained_sources = report.get("source_artifacts")
    if not isinstance(retained_sources, Mapping) or set(retained_sources) != {
        "worker",
        "assembly_mapper",
        "data_protocol",
        "yaml_codec",
    }:
        raise NativeReassemblyError("retained source inventory is missing")
    retained_worker = _artifact(
        root, retained_sources["worker"], "retained-worker-source.py"
    )
    retained_assembly = _artifact(
        root, retained_sources["assembly_mapper"], "retained-assembly-mapper-source.py"
    )
    if (
        generator.get("source_sha256") != trusted_worker_source_sha256
        or _sha256_file(retained_worker) != trusted_worker_source_sha256
    ):
        raise NativeReassemblyError("worker source authority mismatch")
    for key, filename, trusted in (
        ("data_protocol", "retained-data-protocol.py", trusted_protocol_source_sha256),
        ("yaml_codec", "retained-yaml-io.py", trusted_codec_source_sha256),
    ):
        retained = _artifact(root, retained_sources[key], filename)
        if _sha256_file(retained) != trusted:
            raise NativeReassemblyError("protocol/codec source authority mismatch")
    interpreter = generator.get("interpreter")
    if not isinstance(interpreter, Mapping):
        raise NativeReassemblyError("worker interpreter identity is missing")
    interpreter_path = _regular(interpreter.get("path", ""), "worker interpreter")
    if _sha256_file(interpreter_path) != interpreter.get("sha256"):
        raise NativeReassemblyError("worker interpreter identity mismatch")
    packages = generator.get("packages")
    if not isinstance(packages, list) or {
        item.get("module") for item in packages if isinstance(item, Mapping)
    } != {"openEMS", "CSXCAD", "numpy"}:
        raise NativeReassemblyError("worker package inventory is invalid")
    for package in packages:
        if not isinstance(package, Mapping) or package.get("available") is not True:
            raise NativeReassemblyError("worker package was unavailable")
        package_path = _regular(package.get("path", ""), "worker package source")
        if _sha256_file(package_path) != package.get("sha256"):
            raise NativeReassemblyError("worker package source identity mismatch")
        pyds = package.get("package_pyd_hashes")
        if not isinstance(pyds, list):
            raise NativeReassemblyError("worker package extension inventory is missing")
        for extension in pyds:
            if not isinstance(extension, Mapping) or set(extension) != {
                "path",
                "sha256",
                "size_bytes",
            }:
                raise NativeReassemblyError(
                    "worker package extension receipt is invalid"
                )
            extension_path = _regular(extension["path"], "worker package extension")
            if (
                extension_path.stat().st_size != extension["size_bytes"]
                or _sha256_file(extension_path) != extension["sha256"]
            ):
                raise NativeReassemblyError(
                    "worker package extension identity mismatch"
                )
    if (
        report.get("assembly_source_sha256") != trusted_assembly_source_sha256
        or report_normalized.get("assembly_source_sha256")
        != trusted_assembly_source_sha256
        or report_normalized.get("assembly_source_path")
        != report.get("assembly_source_path")
        or _sha256_file(retained_assembly) != trusted_assembly_source_sha256
        or trusted_assembly_source_sha256 == trusted_worker_source_sha256
    ):
        raise NativeReassemblyError("assembly mapper authority mismatch")
    runtime = report.get("runtime")
    if not isinstance(runtime, Mapping):
        raise NativeReassemblyError("runtime identity is missing")
    executable = _regular(runtime.get("executable_path", ""), "openEMS executable")
    if (
        runtime.get("executable_sha256") != trusted_openems_executable_sha256
        or _sha256_file(executable) != trusted_openems_executable_sha256
    ):
        raise NativeReassemblyError("openEMS executable authority mismatch")
    dlls = runtime.get("runtime_dll_manifest")
    if not isinstance(dlls, list) or not dlls:
        raise NativeReassemblyError("runtime DLL manifest is missing")
    seen_dlls: set[str] = set()
    for item in dlls:
        if not isinstance(item, Mapping) or set(item) != {
            "name",
            "sha256",
            "size_bytes",
        }:
            raise NativeReassemblyError("runtime DLL receipt is invalid")
        dll = _regular(executable.parent / str(item["name"]), "runtime DLL")
        if (
            dll.name in seen_dlls
            or dll.stat().st_size != item["size_bytes"]
            or _sha256_file(dll) != item["sha256"]
        ):
            raise NativeReassemblyError("runtime DLL manifest mismatch")
        seen_dlls.add(dll.name)
    actual_dlls = {
        item.name
        for item in executable.parent.iterdir()
        if item.is_file() and not item.is_symlink() and item.suffix.lower() == ".dll"
    }
    if seen_dlls != actual_dlls:
        raise NativeReassemblyError("runtime DLL inventory is not exact")

    model = _artifact(root, report.get("model_xml"), "openems-model.xml")
    xml_mesh = _verify_xml_semantics(model, report_normalized)
    reported_mesh = report.get("mesh")
    if not isinstance(reported_mesh, Mapping) or (
        reported_mesh.get("grid_line_counts") != xml_mesh["grid_line_counts"]
        or reported_mesh.get("actual_cells") != xml_mesh["actual_cells"]
        or not math.isclose(
            float(reported_mesh.get("maximum_cell_size_m", math.nan)),
            xml_mesh["maximum_cell_size_m"],
            rel_tol=2e-12,
        )
        or not math.isclose(
            float(reported_mesh.get("minimum_points_per_wavelength", math.nan)),
            xml_mesh["minimum_points_per_wavelength"],
            rel_tol=2e-12,
        )
    ):
        raise NativeReassemblyError("reported mesh metrics do not replay from XML")
    expected_project_digest = _sha256_yaml(
        {
            "case": report_normalized,
            "model_xml_sha256": _sha256_file(model),
            "mesh": reported_mesh,
        }
    )
    if report.get("project_model_semantics_sha256") != expected_project_digest:
        raise NativeReassemblyError("project/model semantics commitment mismatch")
    stdout = _artifact(root, report.get("stdout"), "openems-stdout.txt")
    stderr = _artifact(root, report.get("stderr"), "openems-stderr.txt")
    raw_entries = report.get("raw_artifacts")
    if not isinstance(raw_entries, list) or len(raw_entries) != len(RAW_NAMES):
        raise NativeReassemblyError("raw U/I inventory is incomplete")
    raw_paths = [
        _artifact(root, item, name) for item, name in zip(raw_entries, RAW_NAMES)
    ]
    if len({_sha256_file(item) for item in raw_paths}) != len(raw_paths):
        raise NativeReassemblyError("raw U/I artifacts are duplicated")
    npz_path = _artifact(root, report.get("npz"), "native-sparameters.npz")
    stats = report.get("stats_artifacts")
    if not isinstance(stats, list) or not stats:
        raise NativeReassemblyError("native statistics artifact is missing")
    for item in stats:
        _artifact(root, item)
    native_solver_artifacts = report.get("native_solver_artifacts")
    if not isinstance(native_solver_artifacts, list) or not native_solver_artifacts:
        raise NativeReassemblyError("native solver field artifacts are missing")
    for item in native_solver_artifacts:
        _artifact(root, item)
    receipts = [
        report["model_xml"],
        report["stdout"],
        report["stderr"],
        report["npz"],
        retained_sources["worker"],
        retained_sources["assembly_mapper"],
        retained_sources["data_protocol"],
        retained_sources["yaml_codec"],
        *raw_entries,
        *stats,
        *native_solver_artifacts,
    ]
    receipt_names = [str(item["name"]) for item in receipts]
    actual_names = sorted(
        item.name
        for item in root.iterdir()
        if item.is_file() and not item.is_symlink() and item.name != path.name
    )
    if (
        len(receipt_names) != len(set(receipt_names))
        or sorted(receipt_names) != actual_names
    ):
        raise NativeReassemblyError("native artifact inventory is not exact")

    process = report.get("process")
    if not isinstance(process, Mapping) or report.get(
        "process_receipt_sha256"
    ) != _sha256_yaml(process):
        raise NativeReassemblyError("native process receipt is invalid")
    argv = process.get("argv")
    if (
        not isinstance(argv, list)
        or len(argv) != 4
        or Path(argv[0]).resolve() != executable.resolve()
        or Path(argv[1]).resolve() != model.resolve()
        or not isinstance(argv[2], str)
        or not argv[2].startswith("--numThreads=")
        or argv[3] != "--dump-statistics"
        or process.get("exit_code") != 0
        or process.get("timed_out") is not False
        or not isinstance(process.get("pid"), int)
        or process["pid"] <= 0
    ):
        raise NativeReassemblyError("native subprocess execution is unverified")
    try:
        if int(argv[2].split("=", 1)[1]) < 1:
            raise ValueError
    except (IndexError, ValueError) as exc:
        raise NativeReassemblyError(
            "native subprocess thread receipt is invalid"
        ) from exc
    started = process.get("started_ns")
    ended = process.get("ended_ns")
    if not isinstance(started, int) or not isinstance(ended, int) or ended <= started:
        raise NativeReassemblyError("native process time receipt is invalid")

    output = (
        (stdout.read_bytes() + b"\n" + stderr.read_bytes())
        .decode("utf-8", errors="replace")
        .lower()
    )
    import re

    maximum_hit = any(
        token in output
        for token in (
            "maximum number of timesteps reached",
            "max. number of timesteps reached",
            "maximum timesteps reached",
        )
    )
    energy_db = [
        float(match.group(1))
        for match in re.finditer(
            r"energy\s*:\s*~?[0-9.ee+\-]+\s*\(\s*(-?\d+(?:\.\d+)?)\s*db\s*\)",
            output,
            flags=re.IGNORECASE,
        )
    ]
    minimum_energy_db = min(energy_db) if energy_db else None
    convergence_token = minimum_energy_db is not None and minimum_energy_db <= -60.0
    convergence = report.get("convergence")
    if (
        maximum_hit
        or not convergence_token
        or not isinstance(convergence, Mapping)
        or convergence.get("converged") is not True
        or convergence.get("maximum_timesteps_reached") is not False
        or convergence.get("minimum_native_energy_db") != minimum_energy_db
        or report.get("converged") is not True
        or report.get("native_execution_verified") is not True
        or report.get("raw_sparameters_independently_recomputed") is not True
    ):
        raise NativeReassemblyError("native convergence gate failed")

    recomputed = recompute_raw_sparameters(root, normalized)
    frequencies = recomputed["frequencies_hz"]
    claimed_s11 = _decode_complex(report.get("s11"), len(frequencies), "s11")
    claimed_s21 = _decode_complex(report.get("s21"), len(frequencies), "s21")
    with np.load(npz_path, allow_pickle=False) as archive:
        if set(archive.files) != {"frequencies_hz", "s11", "s21"}:
            raise NativeReassemblyError("native S-parameter NPZ fields are invalid")
        npz_frequency = np.asarray(archive["frequencies_hz"], dtype=float)
        npz_s11 = np.asarray(archive["s11"], dtype=np.complex128)
        npz_s21 = np.asarray(archive["s21"], dtype=np.complex128)
    for observed, reference, label in (
        (npz_frequency, frequencies, "frequency"),
        (npz_s11, recomputed["s11"], "npz s11"),
        (npz_s21, recomputed["s21"], "npz s21"),
        (claimed_s11, recomputed["s11"], "report s11"),
        (claimed_s21, recomputed["s21"], "report s21"),
    ):
        if observed.shape != reference.shape or not np.allclose(
            observed, reference, rtol=1e-10, atol=1e-12
        ):
            raise NativeReassemblyError(
                f"independent raw-to-S replay mismatch: {label}"
            )

    scope = report.get("scope")
    if scope != WORKER_SCOPE or any(
        report.get(key) is not value for key, value in WORKER_SCOPE.items()
    ):
        raise NativeReassemblyError("scope contains an unauthorized claim")
    forbidden = {
        "operator_a",
        "source_b",
        "observation_c",
        "delta_a",
        "delta_b",
        "delta_c",
    }
    if forbidden & set(report):
        raise NativeReassemblyError("output-level report contains operator claims")
    topology_contract = {
        "operating_point_id": report_normalized["operating_point_id"],
        "family": report_normalized["family"],
        "nominal_width_m": report_normalized["nominal_width_m"],
        "nominal_height_m": report_normalized["nominal_height_m"],
        "nominal_length_m": report_normalized["nominal_length_m"],
        "base_parameter": report_normalized["base_parameter"],
        "parameter_scale": report_normalized["parameter_scale"],
        "mesh_design_width_m": report_normalized["mesh_design_width_m"],
        "mesh_design_height_m": report_normalized["mesh_design_height_m"],
        "mesh_design_length_m": report_normalized["mesh_design_length_m"],
        "mesh_design_relative_permittivity": report_normalized[
            "mesh_design_relative_permittivity"
        ],
        "mesh_max_cell_m": report_normalized["mesh_max_cell_m"],
        "mesh_cells_per_wavelength": report_normalized["mesh_cells_per_wavelength"],
        "port_plane_increment_m": report_normalized["mesh_resolution_m"],
        "frequencies_hz": report_normalized["frequencies_hz"],
    }
    if report_normalized["family"] == "dielectric_slab_permittivity":
        topology_contract["slab_thickness_m"] = report_normalized["slab_thickness_m"]
    z_topology = _anchored_z_mesh_contract(report_normalized)
    topology_contract["z_design_anchors_m"] = z_topology["design_anchors_m"]
    topology_contract["z_segment_cell_counts"] = z_topology["segment_cell_counts"]
    topology_counts = [
        int(
            math.ceil(
                float(report_normalized[f"mesh_design_{axis}_m"])
                / float(report_normalized["mesh_max_cell_m"])
            )
        )
        for axis in ("width", "height")
    ]
    topology_counts.append(int(sum(z_topology["segment_cell_counts"])))
    return {
        "schema": VERIFIED_SCHEMA,
        "valid": True,
        "terminal": "verified_local_native_output_reassembly",
        "execution_id": execution_id,
        "operating_point_id": report["operating_point_id"],
        "role": report["role"],
        "assembly_role": report["assembly_role"],
        "canonical_intent_epsilon": report["canonical_intent_epsilon"],
        "physical_epsilon": report["physical_epsilon"],
        "physical_parameter": report["physical_parameter"],
        "family": report["family"],
        "frequencies_hz": frequencies.tolist(),
        "s11": claimed_s11,
        "s21": claimed_s21,
        "case_sha256": report["case_sha256"],
        "model_xml_sha256": report["model_xml"]["sha256"],
        "raw_bundle_sha256": _sha256_yaml([item["sha256"] for item in raw_entries]),
        "raw_numeric_bundle_sha256": _numeric_trace_bundle_sha256(root),
        "time_grid_diagnostics": recomputed["time_grid_diagnostics"],
        "report_sha256": claimed_hash,
        "worker_source_sha256": trusted_worker_source_sha256,
        "assembly_source_sha256": trusted_assembly_source_sha256,
        "assembly_variant_id": expected["assembly_variant_id"],
        "openems_executable_sha256": trusted_openems_executable_sha256,
        "mesh": xml_mesh,
        "mesh_cells_per_wavelength": int(
            report_normalized["mesh_cells_per_wavelength"]
        ),
        "minimum_transverse_cells": int(
            min(
                xml_mesh["grid_line_counts"][0] - 1, xml_mesh["grid_line_counts"][1] - 1
            )
        ),
        "topology_contract_sha256": _sha256_yaml(topology_contract),
        "topology_base_cell_counts": topology_counts,
        "topology_z_anchor_indices": z_topology["anchor_indices"],
        "topology_z_segment_cell_counts": z_topology["segment_cell_counts"],
        "artifact_manifest_sha256": _sha256_yaml(
            {
                "model": report["model_xml"],
                "stdout": report["stdout"],
                "stderr": report["stderr"],
                "raw": raw_entries,
                "stats": stats,
                "native_solver": native_solver_artifacts,
                "sources": retained_sources,
                "npz": report["npz"],
                "runtime": runtime,
                "process": process,
            }
        ),
        "process_receipt_sha256": report["process_receipt_sha256"],
        "scope": dict(SAFE_SCOPE),
    }


def verify_native_maxwell_run_set(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reject shared-output ancestry and incomplete evaluator +/-/pristine evidence."""

    if not isinstance(runs, Sequence) or isinstance(runs, (str, bytes)) or not runs:
        raise NativeReassemblyError("run set must be non-empty")
    for run in runs:
        if (
            not isinstance(run, Mapping)
            or run.get("schema") != VERIFIED_SCHEMA
            or run.get("valid") is not True
        ):
            raise NativeReassemblyError("run set contains unverified evidence")
    for field in (
        "execution_id",
        "report_sha256",
        "process_receipt_sha256",
        "artifact_manifest_sha256",
    ):
        values = [run.get(field) for run in runs]
        if len(values) != len(set(values)):
            raise NativeReassemblyError(f"run set reuses {field}")
    required = set(ROLE_BINDINGS)
    by_case: dict[str, list[Mapping[str, Any]]] = {}
    for run in runs:
        by_case.setdefault(str(run["operating_point_id"]), []).append(run)
    for case_runs in by_case.values():
        roles = [str(run["role"]) for run in case_runs]
        if len(roles) != len(required) or set(roles) != required:
            raise NativeReassemblyError(
                "each case requires the exact nine-role inventory"
            )
        for field in (
            "topology_contract_sha256",
            "topology_base_cell_counts",
            "topology_z_anchor_indices",
            "topology_z_segment_cell_counts",
        ):
            values = [_canonical_bytes(run.get(field)) for run in case_runs]
            if len(set(values)) != 1:
                raise NativeReassemblyError(
                    "signed roles do not share one fixed topology design"
                )
        mesh_signatures = {
            _canonical_bytes(
                {
                    "grid_line_counts": run["mesh"]["grid_line_counts"],
                    "actual_cells": run["mesh"]["actual_cells"],
                }
            )
            for run in case_runs
        }
        if len(mesh_signatures) != 1:
            raise NativeReassemblyError(
                "signed roles do not preserve the assembled mesh topology"
            )
    evaluator_sources = {
        run["assembly_source_sha256"]
        for run in runs
        if run["assembly_role"] == "evaluator"
    }
    sut_sources = {
        run["assembly_source_sha256"] for run in runs if run["assembly_role"] == "sut"
    }
    if (
        len(evaluator_sources) != 1
        or len(sut_sources) != 1
        or not evaluator_sources.isdisjoint(sut_sources)
    ):
        raise NativeReassemblyError(
            "SUT/evaluator assembly sources are not exactly distinct"
        )
    roles = {str(run["role"]) for run in runs}
    scope = dict(SAFE_SCOPE)
    scope["sut_and_evaluator_assembly_sources_distinct"] = True
    return {
        "schema": "metaclaw.native-maxwell-output-reassembly-set/2.0",
        "valid": True,
        "run_count": len(runs),
        "roles": sorted(roles),
        "scope": scope,
    }


def to_native_benchmark_run(
    verified: Mapping[str, Any], benchmark_request: Mapping[str, Any]
) -> dict[str, Any]:
    """Adapt one verified run to the benchmark's exact hash-bound RUN_SCHEMA."""

    if (
        not isinstance(verified, Mapping)
        or verified.get("schema") != VERIFIED_SCHEMA
        or verified.get("valid") is not True
    ):
        raise NativeReassemblyError(
            "only a verified native run can enter the benchmark"
        )
    if not isinstance(benchmark_request, Mapping):
        raise NativeReassemblyError("benchmark request is invalid")
    point = benchmark_request.get("operating_point")
    if not isinstance(point, Mapping) or (
        point.get("operating_point_id") != verified.get("operating_point_id")
        or benchmark_request.get("role") != verified.get("role")
        or benchmark_request.get("assembly_role") != verified.get("assembly_role")
        or benchmark_request.get("assembly_variant_id")
        != verified.get("assembly_variant_id")
        or benchmark_request.get("canonical_intent_epsilon")
        != verified.get("canonical_intent_epsilon")
    ):
        raise NativeReassemblyError(
            "benchmark request does not bind the verified physical run"
        )
    request_body = dict(benchmark_request)
    request_sha = request_body.pop("request_sha256", None)
    if request_sha != protocol.identity(request_body, max_bytes=32_000_000):
        raise NativeReassemblyError("benchmark request commitment mismatch")

    def encode(values: Any) -> dict[str, list[float]]:
        array = np.asarray(values, dtype=np.complex128)
        if array.ndim != 1 or not np.all(np.isfinite(array)):
            raise NativeReassemblyError("verified S-parameter vector is invalid")
        return {"real": array.real.tolist(), "imag": array.imag.tolist()}

    body = {
        "schema": "metaclaw.native-maxwell-openems-run/2.0",
        "operating_point_id": verified["operating_point_id"],
        "role": verified["role"],
        "assembly_role": verified["assembly_role"],
        "assembly_variant_id": verified["assembly_variant_id"],
        "canonical_intent_epsilon": verified["canonical_intent_epsilon"],
        "physical_epsilon": verified["physical_epsilon"],
        "frequencies_hz": list(verified["frequencies_hz"]),
        "s11": encode(verified["s11"]),
        "s21": encode(verified["s21"]),
        "assembly_source_sha256": verified["assembly_source_sha256"],
        "request_sha256": request_sha,
        "execution_id": verified["execution_id"],
        "artifact_manifest_sha256": verified["artifact_manifest_sha256"],
        "mesh_cells_per_wavelength": verified["mesh_cells_per_wavelength"],
        "minimum_transverse_cells": verified["minimum_transverse_cells"],
        "minimum_points_per_shortest_wavelength": verified["mesh"][
            "minimum_points_per_wavelength"
        ],
        "native_execution_verified": True,
        "raw_sparameters_independently_recomputed": True,
        "converged": True,
        "fault_arrays_derived_from_clean": False,
        "operator_matrices_exported": False,
        "native_uniform_B2_certificate": False,
        "performance_claim_authorized": False,
    }
    body["report_sha256"] = protocol.identity(body, max_bytes=32_000_000)
    return body


def run_native_maxwell_worker(request: NativeWorkerRequest) -> dict[str, Any]:
    """Launch the configured worker, retain broker evidence, then replay its report."""

    source = _regular(request.worker_source, "worker source")
    interpreter = _regular(request.worker_interpreter, "worker interpreter")
    executable = _regular(request.openems_executable, "openEMS executable")
    if _sha256_file(source) != request.expected_worker_source_sha256:
        raise NativeReassemblyError("worker source hash is not the preregistered hash")
    source_root = source.parents[1]
    protocol_source = _regular(source_root / "python" / "simulation" / "scientific_compiler" / "native_maxwell_protocol.py", "worker protocol")
    codec_source = _regular(source_root / "python" / "metaclaw_core" / "yaml_io.py", "worker codec")
    if (
        _sha256_file(protocol_source) != request.expected_protocol_source_sha256
        or _sha256_file(codec_source) != request.expected_codec_source_sha256
        or protocol_source.read_bytes() != protocol.SOURCE_PATH.read_bytes()
        or codec_source.read_bytes() != protocol.CODEC_PATH.read_bytes()
    ):
        raise NativeReassemblyError("worker protocol/codec is not preregistered")
    if _sha256_file(executable) != request.expected_openems_executable_sha256:
        raise NativeReassemblyError("openEMS hash is not the preregistered hash")
    if (
        isinstance(request.threads, bool)
        or not isinstance(request.threads, int)
        or request.threads < 1
    ):
        raise NativeReassemblyError("threads must be a positive integer")
    timeout = _finite(request.timeout_seconds, "timeout_seconds", positive=True)
    case = dict(request.case)
    _normalize_expected_case(case)
    root = Path(os.path.abspath(Path(request.evidence_dir).expanduser()))
    if not root.parent.is_dir() or root.exists() or root.is_symlink():
        raise NativeReassemblyError(
            "evidence_dir must be a new path under an existing parent"
        )
    root.mkdir()
    case_path = root / "case.yaml"
    protocol.write_record(case_path, case)
    solver_dir = root / "solver"
    command = [
        str(interpreter),
        str(source),
        "--case",
        str(case_path),
        "--output-dir",
        str(solver_dir),
        "--openems-executable",
        str(executable),
        "--expected-executable-sha256",
        request.expected_openems_executable_sha256,
        "--threads",
        str(request.threads),
        "--timeout-seconds",
        str(timeout),
    ]
    started_ns = time.time_ns()
    retained_lines: list[str] = []
    try:
        process = run_bounded_streaming_process(
            command,
            cwd=root,
            environment=os.environ,
            on_line=retained_lines.append,
            timeout_seconds=timeout + 30.0,
            max_output_bytes=16 * 1024 * 1024,
            max_output_lines=100_000,
            max_line_bytes=64 * 1024,
        )
    except (OSError, ValueError, BoundedStreamingProcessError) as exc:
        raise NativeReassemblyError(
            f"worker process failed: {type(exc).__name__}:{exc}"
        ) from exc
    ended_ns = time.time_ns()
    (root / "worker-stdout.txt").write_text(
        "\n".join(retained_lines) + ("\n" if retained_lines else ""), encoding="utf-8"
    )
    (root / "worker-stderr.txt").write_bytes(b"")
    if process.returncode != 0:
        raise NativeReassemblyError("worker process returned nonzero")
    report_path = solver_dir / "native-maxwell-report.yaml"
    verified = verify_native_maxwell_run(
        report_path,
        expected_case=case,
        trusted_worker_source_sha256=request.expected_worker_source_sha256,
        trusted_assembly_source_sha256=request.expected_assembly_source_sha256,
        trusted_openems_executable_sha256=request.expected_openems_executable_sha256,
        trusted_protocol_source_sha256=request.expected_protocol_source_sha256,
        trusted_codec_source_sha256=request.expected_codec_source_sha256,
    )
    receipt = {
        "schema": BROKER_SCHEMA,
        "case_sha256": _sha256_yaml(case),
        "command_sha256": _sha256_yaml(command),
        "worker_interpreter_sha256": _sha256_file(interpreter),
        "worker_source_sha256": _sha256_file(source),
        "openems_executable_sha256": _sha256_file(executable),
        "started_ns": started_ns,
        "ended_ns": ended_ns,
        "exit_code": process.returncode,
        "worker_stdout_sha256": _sha256_file(root / "worker-stdout.txt"),
        "worker_stderr_sha256": _sha256_file(root / "worker-stderr.txt"),
        "solver_report_sha256": verified["report_sha256"],
        "scope": dict(SAFE_SCOPE),
    }
    receipt["broker_report_sha256"] = _sha256_yaml(receipt)
    protocol.write_record(root / "native-maxwell-broker-report.yaml", receipt)
    return verified | {"broker": receipt, "report_path": str(report_path)}


def load_native_maxwell_run(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Compatibility spelling for strict semantic replay."""

    return verify_native_maxwell_run(*args, **kwargs)


__all__ = [
    "BROKER_SCHEMA",
    "CASE_SCHEMA",
    "NativeReassemblyError",
    "NativeWorkerRequest",
    "SAFE_SCOPE",
    "VERIFIED_SCHEMA",
    "load_native_maxwell_run",
    "recompute_raw_sparameters",
    "run_native_maxwell_worker",
    "verify_native_maxwell_run",
    "verify_native_maxwell_run_set",
    "to_native_benchmark_run",
]
