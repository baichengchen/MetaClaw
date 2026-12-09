"""Local, separate-path native openEMS evaluator for rectangular TE10 guides.

The Python openEMS and CSXCAD bindings are used *only* to serialize a model XML.
The standalone, explicitly configured ``openEMS.exe`` is the only solver
process.  Port post-processing is deliberately implemented below with NumPy,
not with ``openEMS.ports``.  This is local reproducibility evidence only; it
does not establish evaluator independence or authorize publication, operator,
B2, or performance claims.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import importlib
import importlib.util
import math
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Any, Mapping, Sequence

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


SCHEMA = "metaclaw.native-maxwell-openems-evaluator/2.0"
CASE_SCHEMA = "metaclaw.native-maxwell-openems-case/2.0"
C0 = 299_792_458.0
MU0 = 4.0e-7 * math.pi
CSXCAD_UNIT_M = 1.0e-6
EPSILONS = frozenset((-1.0, -0.5, 0.0, 0.5, 1.0))
FAMILIES = frozenset(("guide_length", "guide_width", "dielectric_slab_permittivity"))
ROLES = frozenset(
    (
        "evaluator_nominal_a",
        "evaluator_nominal_b",
        "evaluator_minus_coarse",
        "evaluator_plus_coarse",
        "evaluator_minus_fine",
        "evaluator_plus_fine",
        "sut_nominal",
        "sut_correct_plus",
        "sut_wrong_plus",
    )
)
MAX_FREQUENCIES = 4096
MESH_CELLS_PER_WAVELENGTH = frozenset((20, 30, 40))
RAW_NAMES = ("port_ut_0", "port_it_0", "port_ut_1", "port_it_1")
SCOPE = {
    "local_separate_path_only": True,
    "independent_evaluator_attestation": False,
    "publication_claim_authorized": False,
    "operator_claim_authorized": False,
    "b2_claim_authorized": False,
    "performance_claim_authorized": False,
}


class CaseError(ValueError):
    """The strict case protocol was not satisfied."""


def _load_mapper(assembly_role: str, source_override: Path | None = None):
    filename = {
        "evaluator": "native_maxwell_evaluator_mapper.py",
        "sut": "native_maxwell_sut_mapper.py",
    }.get(assembly_role)
    if filename is None:
        raise CaseError("assembly_role is invalid")
    source = (
        Path(source_override).resolve()
        if source_override is not None
        else Path(__file__).resolve().with_name(filename)
    )
    _require_regular_file(source, "assembly mapper")
    spec = importlib.util.spec_from_file_location(
        f"_metaclaw_{assembly_role}_mapper", source
    )
    if spec is None or spec.loader is None:
        raise CaseError("assembly mapper cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, source


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return protocol.canonical_bytes(value)


def _sha256_yaml(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()





def _is_reparse(path: Path) -> bool:
    try:
        stat = path.lstat()
    except OSError:
        return False
    return path.is_symlink() or bool(getattr(stat, "st_file_attributes", 0) & 0x400)


def _require_regular_file(path: Path, name: str) -> Path:
    path = Path(os.path.abspath(path))
    if not path.is_file() or _is_reparse(path):
        raise CaseError(f"{name} must be a regular non-link file")
    return path


def _load_case_yaml(path: Path) -> dict[str, Any]:
    path = _require_regular_file(path, "case")
    try:
        return protocol.read_record(path, schema=CASE_SCHEMA)
    except ValueError as error:
        raise CaseError(f"invalid case YAML: {error}") from error


def load_case(path: Path) -> dict[str, Any]:
    """Load a duplicate-key-free, regular-file YAML case and normalize it."""

    return normalize_case(_load_case_yaml(path))


def _finite(value: object, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CaseError(f"{field} must be a number")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        raise CaseError(f"{field} must be {'positive and ' if positive else ''}finite")
    return result


def normalize_case(
    raw: Mapping[str, Any], *, mapper_source_override: Path | None = None
) -> dict[str, Any]:
    """Strictly type and bind one signed physical TE10 case.

    The role table freezes both canonical intent and the compiled physical
    epsilon.  Callers cannot supply a physical epsilon.  This preserves the
    intentional ``sut_wrong_plus`` sign-inversion control without permitting
    arbitrary physical substitutions.
    """

    if not isinstance(raw, Mapping):
        raise CaseError("case must be an object")
    family = raw.get("family")
    extra = {"slab_thickness_m"} if family == "dielectric_slab_permittivity" else set()
    expected = {
        "schema",
        "operating_point_id",
        "role",
        "assembly_role",
        "family",
        "assembly_variant_id",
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
    if set(raw) != expected:
        raise CaseError("case fields are invalid")
    if raw.get("schema") != CASE_SCHEMA:
        raise CaseError("case schema is invalid")
    if family not in FAMILIES:
        raise CaseError("unsupported family")
    identifier = raw.get("operating_point_id")
    if not isinstance(identifier, str) or not identifier or len(identifier) > 128:
        raise CaseError("operating_point_id is invalid")
    role = raw.get("role")
    if role not in ROLES:
        raise CaseError("role is invalid")
    assembly_role = raw.get("assembly_role")
    if assembly_role not in {"evaluator", "sut"}:
        raise CaseError("assembly_role is invalid")
    canonical_epsilon = _finite(
        raw["canonical_intent_epsilon"], "canonical_intent_epsilon"
    )
    if canonical_epsilon not in EPSILONS:
        raise CaseError("canonical_intent_epsilon must be one of 0, +/-0.5, +/-1")
    mapper, mapper_source = _load_mapper(
        str(assembly_role), source_override=mapper_source_override
    )
    try:
        expected_variant = (
            mapper.variant_for_role(role)
            if assembly_role == "sut"
            else mapper.ASSEMBLY_VARIANT_ID
        )
        physical_epsilon, physical_parameter = mapper.map_parameter(
            role,
            canonical_epsilon,
            _finite(raw["base_parameter"], "base_parameter", positive=True),
            _finite(raw["parameter_scale"], "parameter_scale", positive=True),
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CaseError(f"role mapper rejected case: {error}") from error
    if raw.get("assembly_variant_id") != expected_variant:
        raise CaseError("role requires its exact assembly_variant_id")
    if physical_epsilon not in EPSILONS or not math.isfinite(physical_parameter):
        raise CaseError("mapper returned an invalid physical parameter")
    frequencies_raw = raw["frequencies_hz"]
    if not isinstance(frequencies_raw, list) or not (
        3 <= len(frequencies_raw) <= MAX_FREQUENCIES
    ):
        raise CaseError("frequencies_hz must contain 3..4096 values")
    frequencies = [
        _finite(value, "frequencies_hz", positive=True) for value in frequencies_raw
    ]
    if any(right <= left for left, right in zip(frequencies, frequencies[1:])):
        raise CaseError("frequencies_hz must be strictly increasing")
    nominal_width = _finite(raw["width_m"], "width_m", positive=True)
    nominal_height = _finite(raw["height_m"], "height_m", positive=True)
    nominal_length = _finite(raw["length_m"], "length_m", positive=True)
    normalized = {
        "schema": CASE_SCHEMA,
        "operating_point_id": identifier,
        "role": role,
        "assembly_role": assembly_role,
        "assembly_variant_id": expected_variant,
        "assembly_source_path": str(mapper_source),
        "assembly_source_sha256": _sha256_file(mapper_source),
        "family": family,
        "canonical_intent_epsilon": canonical_epsilon,
        "physical_epsilon": physical_epsilon,
        "base_parameter": _finite(
            raw["base_parameter"], "base_parameter", positive=True
        ),
        "parameter_scale": _finite(
            raw["parameter_scale"], "parameter_scale", positive=True
        ),
        "width_m": nominal_width,
        "height_m": nominal_height,
        "length_m": nominal_length,
        "nominal_width_m": nominal_width,
        "nominal_height_m": nominal_height,
        "nominal_length_m": nominal_length,
        "mesh_resolution_m": _finite(
            raw["mesh_resolution_m"], "mesh_resolution_m", positive=True
        ),
        "frequencies_hz": frequencies,
    }
    if family == "dielectric_slab_permittivity":
        normalized["slab_thickness_m"] = _finite(
            raw["slab_thickness_m"], "slab_thickness_m", positive=True
        )
    if (
        physical_parameter
        != normalized["base_parameter"]
        + physical_epsilon * normalized["parameter_scale"]
    ):
        raise CaseError("mapper did not implement base plus epsilon times scale")
    if not math.isfinite(physical_parameter) or physical_parameter <= 0.0:
        raise CaseError("signed physical parameter must be positive and finite")
    if family == "guide_length":
        if normalized["base_parameter"] != nominal_length:
            raise CaseError("guide-length base parameter must equal nominal length")
        normalized["length_m"] = physical_parameter
    elif family == "guide_width":
        if normalized["base_parameter"] != nominal_width:
            raise CaseError("guide-width base parameter must equal nominal width")
        normalized["width_m"] = physical_parameter
    else:
        normalized["slab_relative_permittivity"] = physical_parameter
        if normalized["slab_thickness_m"] >= normalized["length_m"]:
            raise CaseError("slab_thickness_m must be less than length_m")
    if normalized["width_m"] <= normalized["height_m"]:
        raise CaseError("TE10 guide requires width_m greater than height_m")
    if normalized["length_m"] <= 30.0 * normalized["mesh_resolution_m"]:
        raise CaseError("guide length does not leave separated ports")
    # Every signed role in a physical case uses one conservative mesh topology.
    # Counts are designed at the largest declared geometry and dielectric index,
    # then the grid is fitted to each independently assembled physical model.
    # This prevents a finite-difference signal from being dominated by a cell-
    # count discontinuity while retaining the requested minimum PPW everywhere.
    normalized["mesh_design_width_m"] = (
        normalized["base_parameter"] + normalized["parameter_scale"]
        if family == "guide_width"
        else nominal_width
    )
    normalized["mesh_design_height_m"] = nominal_height
    normalized["mesh_design_length_m"] = (
        normalized["base_parameter"] + normalized["parameter_scale"]
        if family == "guide_length"
        else nominal_length
    )
    normalized["mesh_design_relative_permittivity"] = (
        normalized["base_parameter"] + normalized["parameter_scale"]
        if family == "dielectric_slab_permittivity"
        else 1.0
    )
    eps_r = float(normalized["mesh_design_relative_permittivity"])
    cells_per_wavelength = raw["mesh_cells_per_wavelength"]
    if (
        isinstance(cells_per_wavelength, bool)
        or not isinstance(cells_per_wavelength, int)
        or cells_per_wavelength not in MESH_CELLS_PER_WAVELENGTH
    ):
        raise CaseError("mesh_cells_per_wavelength must be exactly 20, 30, or 40")
    normalized["mesh_cells_per_wavelength"] = cells_per_wavelength
    normalized["mesh_max_cell_m"] = C0 / (
        frequencies[-1] * math.sqrt(eps_r) * cells_per_wavelength
    )
    cutoff = C0 / (2.0 * normalized["width_m"] * math.sqrt(eps_r))
    if frequencies[0] <= cutoff:
        raise CaseError("all frequencies must be above the TE10 cutoff")
    return normalized | {"physical_parameter": physical_parameter}


def _module_identity(name: str) -> dict[str, object]:
    module = sys.modules.get(name)
    file_name = getattr(module, "__file__", None) if module is not None else None
    if file_name:
        path = _require_regular_file(Path(file_name), f"{name} source")
        return {
            "module": name,
            "path": str(path),
            "sha256": _sha256_file(path),
            "version": str(getattr(module, "__version__", "unreported")),
            "package_pyd_hashes": _pyd_hashes(path.parent),
            "available": True,
        }
    found = importlib.util.find_spec(name)
    origin = found.origin if found is not None else None
    if origin and Path(origin).is_file() and not _is_reparse(Path(origin)):
        path = Path(origin).resolve()
        return {
            "module": name,
            "path": str(path),
            "sha256": _sha256_file(path),
            "version": "unimported",
            "package_pyd_hashes": _pyd_hashes(path.parent),
            "available": True,
        }
    return {
        "module": name,
        "path": None,
        "sha256": None,
        "version": "unavailable",
        "package_pyd_hashes": [],
        "available": False,
    }


def _pyd_hashes(package_root: Path) -> list[dict[str, object]]:
    if not package_root.is_dir() or _is_reparse(package_root):
        return []
    records = []
    for candidate in sorted(
        package_root.rglob("*.pyd"), key=lambda item: str(item).lower()
    ):
        if candidate.is_file() and not _is_reparse(candidate):
            records.append(
                {
                    "path": str(candidate.resolve()),
                    "sha256": _sha256_file(candidate),
                    "size_bytes": candidate.stat().st_size,
                }
            )
    return records


def _runtime_manifest(executable: Path) -> dict[str, object]:
    executable = _require_regular_file(executable, "openEMS executable")
    if executable.suffix.lower() != ".exe":
        raise CaseError("configured openEMS executable must be openEMS.exe")
    dlls = []
    for candidate in sorted(
        executable.parent.glob("*.dll"), key=lambda item: item.name.lower()
    ):
        if candidate.is_file() and not _is_reparse(candidate):
            dlls.append(
                {
                    "name": candidate.name,
                    "sha256": _sha256_file(candidate),
                    "size_bytes": candidate.stat().st_size,
                }
            )
    return {
        "executable_path": str(executable),
        "executable_sha256": _sha256_file(executable),
        "runtime_dll_manifest": dlls,
    }


def _regular_empty_directory(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    if not path.parent.is_dir() or _is_reparse(path.parent):
        raise CaseError("output parent must be an existing non-link directory")
    path.mkdir(exist_ok=False)
    return path


def _atomic_bytes_no_clobber(path: Path, data: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_yaml_no_clobber(path: Path, value: object) -> None:
    protocol.write_record(path, value)


def _mesh_lines(
    length: float, resolution: float, *, design_length: float | None = None
) -> list[float]:
    """Fit a fixed, conservatively designed cell count to a physical extent."""

    reference = length if design_length is None else design_length
    count = max(1, int(math.ceil(reference / resolution)))
    return [length * index / count for index in range(count + 1)]


def _anchored_z_mesh_lines(case: Mapping[str, Any]) -> list[float]:
    """Build one fixed-connectivity mesh whose nodes include every feature plane."""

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
        raise ValueError("physical z feature planes are not strictly ordered")
    if any(right <= left for left, right in zip(design_anchors, design_anchors[1:])):
        raise ValueError("design z feature planes are not strictly ordered")
    lines = [actual_anchors[0]]
    for actual_left, actual_right, design_left, design_right in zip(
        actual_anchors,
        actual_anchors[1:],
        design_anchors,
        design_anchors[1:],
    ):
        count = max(1, int(math.ceil((design_right - design_left) / resolution)))
        lines.extend(
            actual_left + (actual_right - actual_left) * index / count
            for index in range(1, count)
        )
        # Preserve the exact declared feature coordinate instead of obtaining
        # it through floating arithmetic in the interpolation expression.
        lines.append(actual_right)
    return lines


def build_rectangular_te10_xml(case: Mapping[str, Any], model_path: Path) -> None:
    """Construct the XML only.  This function intentionally never runs FDTD."""

    from CSXCAD import ContinuousStructure  # imported solely for XML construction
    from openEMS import openEMS  # imported solely for XML construction

    width, height, length, port_increment = (
        float(case[key])
        for key in ("width_m", "height_m", "length_m", "mesh_resolution_m")
    )
    mesh_max_cell = float(case["mesh_max_cell_m"])
    frequencies = np.asarray(case["frequencies_hz"], dtype=float)
    fdtd = openEMS(NrTS=2_000_000, EndCriteria=1.0e-6)
    fdtd.SetGaussExcite(
        float((frequencies[0] + frequencies[-1]) / 2.0),
        float((frequencies[-1] - frequencies[0]) / 2.0),
    )
    fdtd.SetBoundaryCond([0, 0, 0, 0, 3, 3])
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(CSXCAD_UNIT_M)
    coordinate = lambda value: value / CSXCAD_UNIT_M
    mesh.AddLine(
        "x",
        [
            coordinate(value)
            for value in _mesh_lines(
                width,
                mesh_max_cell,
                design_length=float(case["mesh_design_width_m"]),
            )
        ],
    )
    mesh.AddLine(
        "y",
        [
            coordinate(value)
            for value in _mesh_lines(
                height,
                mesh_max_cell,
                design_length=float(case["mesh_design_height_m"]),
            )
        ],
    )
    z_lines = [coordinate(value) for value in _anchored_z_mesh_lines(case)]
    port_planes_m = [
        10.0 * port_increment,
        15.0 * port_increment,
        length - 10.0 * port_increment,
        length - 15.0 * port_increment,
    ]
    if min(port_planes_m) <= 0.0 or max(port_planes_m) >= length:
        raise ValueError("fixed port planes fall outside the guide")
    if case["family"] == "dielectric_slab_permittivity":
        slab = csx.AddMaterial("dielectric_slab")
        slab.SetMaterialProperty(epsilon=float(case["slab_relative_permittivity"]))
        centered_start = (length - float(case["slab_thickness_m"])) / 2.0
        slab.AddBox(
            [0.0, 0.0, coordinate(centered_start)],
            [
                coordinate(width),
                coordinate(height),
                coordinate(centered_start + float(case["slab_thickness_m"])),
            ],
        )
    mesh.AddLine("z", sorted(set(z_lines)))
    # The two port reference planes are 15 mesh intervals from their closest
    # ends, hence their declared separation is L - 30r, matching the frozen
    # participant declaration convention.
    fdtd.AddRectWaveGuidePort(
        0,
        [0.0, 0.0, coordinate(10.0 * port_increment)],
        [coordinate(width), coordinate(height), coordinate(15.0 * port_increment)],
        "z",
        width,
        height,
        "TE10",
        1,
    )
    fdtd.AddRectWaveGuidePort(
        1,
        [0.0, 0.0, coordinate(length - 10.0 * port_increment)],
        [
            coordinate(width),
            coordinate(height),
            coordinate(length - 15.0 * port_increment),
        ],
        "z",
        width,
        height,
        "TE10",
    )
    fdtd.Write2XML(str(model_path))
    if (
        not model_path.is_file()
        or _is_reparse(model_path)
        or model_path.stat().st_size <= 0
    ):
        raise RuntimeError("openEMS/CSXCAD did not emit a safe XML model")
    _assert_xml_plane_contract(model_path, case)


def _assert_xml_plane_contract(model_path: Path, case: Mapping[str, Any]) -> None:
    """Independently parse emitted XML and require every declared z plane."""

    xml = model_path.read_text(encoding="utf-8")
    root = ElementTree.fromstring(xml)  # rejects malformed or non-XML generator output
    z_text = root.findtext(".//RectilinearGrid/ZLines")
    if not z_text:
        raise RuntimeError("serialized XML lacks ZLines")
    try:
        z_lines = {Decimal(value) for value in z_text.split(",")}
    except InvalidOperation as error:
        raise RuntimeError("serialized XML ZLines are invalid") from error
    length, increment = float(case["length_m"]), float(case["mesh_resolution_m"])
    planes = [
        10.0 * increment,
        15.0 * increment,
        length - 10.0 * increment,
        length - 15.0 * increment,
    ]
    if case["family"] == "dielectric_slab_permittivity":
        start = (length - float(case["slab_thickness_m"])) / 2.0
        planes.extend((start, start + float(case["slab_thickness_m"])))
    for plane in planes:
        if not any(
            math.isclose(
                float(value) * CSXCAD_UNIT_M, plane, rel_tol=0.0, abs_tol=1.0e-12
            )
            for value in z_lines
        ):
            raise RuntimeError("serialized XML lacks a fixed port/slab grid plane")
    for property_node in root.findall(".//Properties/*"):
        if not str(property_node.get("Name", "")).startswith("port_"):
            continue
        for box in property_node.findall(".//Box"):
            for point in (box.find("P1"), box.find("P2")):
                if point is None or point.get("Z") is None:
                    raise RuntimeError("serialized port primitive has no Z coordinate")
                try:
                    if Decimal(str(point.get("Z"))) not in z_lines:
                        raise RuntimeError(
                            "serialized port primitive Z is not exactly a ZLine"
                        )
                except InvalidOperation as error:
                    raise RuntimeError(
                        "serialized port primitive Z is invalid"
                    ) from error


def _read_trace(path: Path) -> tuple[np.ndarray, np.ndarray]:
    path = _require_regular_file(path, path.name)
    rows: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("%"):
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"{path.name} must have exactly three columns")
        time_value, value, purity = (float(field) for field in fields)
        if not all(math.isfinite(item) for item in (time_value, value, purity)):
            raise ValueError(f"{path.name} has non-finite data")
        rows.append((time_value, value))
    if len(rows) < 16:
        raise ValueError(f"{path.name} has too few samples")
    values = np.asarray(rows, dtype=float)
    if np.any(np.diff(values[:, 0]) <= 0.0):
        raise ValueError(f"{path.name} times are not strictly increasing")
    return values[:, 0], values[:, 1]


def _dft(times: np.ndarray, samples: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    # This matches openEMS's uniform time-grid DFT convention and deliberately
    # transforms each voltage/current trace on its own native time grid.
    spacing = float(np.mean(np.diff(times)))
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("invalid DFT time spacing")
    return np.asarray(
        [
            np.sum(samples * np.exp(-2j * math.pi * frequency * times)) * spacing
            for frequency in frequencies
        ],
        dtype=np.complex128,
    )


def recompute_sparameters(
    raw_directory: Path, case: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Independent TE10 voltage/current DFT reconstruction of S11 and S21."""

    frequencies = np.asarray(case["frequencies_hz"], dtype=float)
    traces = {name: _read_trace(raw_directory / name) for name in RAW_NAMES}
    ut0, it0 = _dft(*traces["port_ut_0"], frequencies), _dft(
        *traces["port_it_0"], frequencies
    )
    ut1, it1 = _dft(*traces["port_ut_1"], frequencies), _dft(
        *traces["port_it_1"], frequencies
    )
    beta_squared = (2.0 * math.pi * frequencies / C0) ** 2 - (
        math.pi / float(case["width_m"])
    ) ** 2
    if np.any(beta_squared <= 0.0):
        raise ValueError("TE10 reference impedance is evanescent")
    impedance = 2.0 * math.pi * frequencies * MU0 / np.sqrt(beta_squared)
    incident = (ut0 + impedance * it0) / 2.0
    reflected_0 = (ut0 - impedance * it0) / 2.0
    reflected_1 = (ut1 - impedance * it1) / 2.0
    if np.any(np.abs(incident) <= np.finfo(float).tiny):
        raise ValueError("incident wave is zero")
    s11, s21 = reflected_0 / incident, reflected_1 / incident
    if not np.all(np.isfinite(s11)) or not np.all(np.isfinite(s21)):
        raise ValueError("recomputed S-parameters are non-finite")
    return {
        "frequencies_hz": frequencies,
        "s11": s11,
        "s21": s21,
        "te10_impedance_ohm": impedance,
    }


def _encode_complex(values: np.ndarray) -> dict[str, list[float]]:
    values = np.asarray(values, dtype=np.complex128)
    return {
        "real": [float(item) for item in values.real],
        "imag": [float(item) for item in values.imag],
    }


def _load_npz_sparameters(
    path: Path, frequencies: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    path = _require_regular_file(path, "native S-parameter NPZ")
    with np.load(path, allow_pickle=False) as data:
        if not {"frequencies_hz", "s11", "s21"}.issubset(data.files):
            raise ValueError("NPZ lacks frequencies_hz, s11, or s21")
        stored_frequencies = np.asarray(data["frequencies_hz"], dtype=float)
        s11 = np.asarray(data["s11"], dtype=np.complex128)
        s21 = np.asarray(data["s21"], dtype=np.complex128)
    if (
        not np.array_equal(stored_frequencies, frequencies)
        or s11.shape != frequencies.shape
        or s21.shape != frequencies.shape
    ):
        raise ValueError("NPZ S-parameter grid mismatch")
    if not np.all(np.isfinite(s11)) or not np.all(np.isfinite(s21)):
        raise ValueError("NPZ S-parameters are non-finite")
    return s11, s21


def _write_npz_no_clobber(path: Path, raw: Mapping[str, np.ndarray]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            np.savez_compressed(
                handle,
                frequencies_hz=np.asarray(raw["frequencies_hz"], dtype=float),
                s11=np.asarray(raw["s11"], dtype=np.complex128),
                s21=np.asarray(raw["s21"], dtype=np.complex128),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _convergence(
    raw: Mapping[str, np.ndarray], output: str, maximum_timesteps: int
) -> dict[str, object]:
    text = output.lower()
    maximum_hit = any(
        token in text
        for token in (
            "maximum number of timesteps reached",
            "max. number of timesteps reached",
            "maximum timesteps reached",
        )
    )
    decibel = 20.0 * math.log10(
        max(
            float(np.max(np.abs(raw["s11"]))),
            float(np.max(np.abs(raw["s21"]))),
            np.finfo(float).tiny,
        )
    )
    # The native statistics line is authoritative when present; retained raw
    # traces alone cannot prove residual energy convergence.
    energy_db = [
        float(match.group(1))
        for match in re.finditer(
            r"energy\s*:\s*~?[0-9.eE+\-]+\s*\(\s*(-?\d+(?:\.\d+)?)\s*dB\s*\)",
            output,
            flags=re.IGNORECASE,
        )
    ]
    residual_observed = bool(energy_db and min(energy_db) <= -60.0)
    converged = not maximum_hit and residual_observed
    return {
        "converged": converged,
        "maximum_timesteps_reached": maximum_hit,
        "minus_60db_or_endcriterion_observed": residual_observed,
        "minimum_native_energy_db": min(energy_db) if energy_db else None,
        "trace_peak_db": decibel,
        "maximum_timesteps": maximum_timesteps,
    }


def _artifact(path: Path) -> dict[str, object]:
    path = _require_regular_file(path, path.name)
    return {
        "name": path.name,
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _native_solver_artifacts(
    directory: Path, claimed_names: set[str]
) -> list[dict[str, object]]:
    """Receipt every extra regular native output (for example ``et``/``ht``)."""

    return [
        _artifact(path)
        for path in sorted(directory.iterdir(), key=lambda item: item.name.lower())
        if path.name not in claimed_names and path.is_file() and not _is_reparse(path)
    ]


def _mesh_metrics(case: Mapping[str, Any]) -> dict[str, object]:
    lines = [
        _mesh_lines(
            float(case[key]),
            float(case["mesh_max_cell_m"]),
            design_length=float(case[f"mesh_design_{axis}_m"]),
        )
        for key, axis in (
            ("width_m", "width"),
            ("height_m", "height"),
            ("length_m", "length"),
        )
    ]
    length, increment = float(case["length_m"]), float(case["mesh_resolution_m"])
    lines[2] = _anchored_z_mesh_lines(case)
    cells = math.prod(len(axis) - 1 for axis in lines)
    highest = max(float(value) for value in case["frequencies_hz"])
    eps_r = float(case.get("slab_relative_permittivity", 1.0))
    wavelength = C0 / (highest * math.sqrt(eps_r))
    maximum_cell = max(
        right - left for axis in lines for left, right in zip(axis, axis[1:])
    )
    return {
        "grid_line_counts": [len(axis) for axis in lines],
        "actual_cells": cells,
        "maximum_cell_size_m": maximum_cell,
        "minimum_points_per_wavelength": wavelength / maximum_cell,
        "mesh_cells_per_wavelength": case["mesh_cells_per_wavelength"],
        "port_plane_increment_m": case["mesh_resolution_m"],
        "port_reference_plane_offsets_m": [15.0 * increment, length - 15.0 * increment],
    }


def _run_process(
    argv: Sequence[str], directory: Path, timeout_seconds: float
) -> tuple[dict[str, object], bytes, bytes]:
    started_ns = time.time_ns()
    started_monotonic = time.monotonic()
    process = subprocess.Popen(
        list(argv),
        cwd=str(directory),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        ended_ns = time.time_ns()
        return (
            {
                "pid": process.pid,
                "started_ns": started_ns,
                "ended_ns": ended_ns,
                "wall_seconds": time.monotonic() - started_monotonic,
                "argv": list(argv),
                "exit_code": None,
                "timed_out": True,
            },
            stdout,
            stderr,
        )
    ended_ns = time.time_ns()
    return (
        {
            "pid": process.pid,
            "started_ns": started_ns,
            "ended_ns": ended_ns,
            "wall_seconds": time.monotonic() - started_monotonic,
            "argv": list(argv),
            "exit_code": process.returncode,
            "timed_out": False,
        },
        stdout,
        stderr,
    )


def evaluate_case(
    case: Mapping[str, Any],
    output_dir: Path,
    executable: Path,
    *,
    timeout_seconds: float = 900.0,
    threads: int = 1,
    expected_executable_sha256: str | None = None,
    generator=build_rectangular_te10_xml,
) -> dict[str, Any]:
    """Build, launch, retain, and independently replay exactly one case."""

    normalized = normalize_case(case)
    raw_case = dict(case)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise CaseError("threads must be a positive integer")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
        raise CaseError("timeout_seconds must be positive and finite")
    executable = _require_regular_file(executable, "openEMS executable")
    runtime = _runtime_manifest(executable)
    if (
        expected_executable_sha256 is not None
        and runtime["executable_sha256"] != expected_executable_sha256
    ):
        raise CaseError(
            "configured executable hash does not match expected_executable_sha256"
        )
    directory = _regular_empty_directory(output_dir)
    worker_source = _require_regular_file(Path(__file__).resolve(), "worker source")
    assembly_source = _require_regular_file(
        Path(normalized["assembly_source_path"]), "assembly mapper source"
    )
    retained_worker_source = directory / "retained-worker-source.py"
    retained_assembly_source = directory / "retained-assembly-mapper-source.py"
    retained_protocol = directory / "retained-data-protocol.py"
    retained_codec = directory / "retained-yaml-io.py"
    _atomic_bytes_no_clobber(retained_protocol, protocol.SOURCE_PATH.read_bytes())
    _atomic_bytes_no_clobber(retained_codec, protocol.CODEC_PATH.read_bytes())
    _atomic_bytes_no_clobber(retained_worker_source, worker_source.read_bytes())
    _atomic_bytes_no_clobber(retained_assembly_source, assembly_source.read_bytes())
    source_artifacts = {
        "worker": _artifact(retained_worker_source),
        "assembly_mapper": _artifact(retained_assembly_source),
        "data_protocol": _artifact(retained_protocol),
        "yaml_codec": _artifact(retained_codec),
    }
    if (
        source_artifacts["worker"]["sha256"] != _sha256_file(worker_source)
        or source_artifacts["assembly_mapper"]["sha256"]
        != normalized["assembly_source_sha256"]
        or source_artifacts["data_protocol"]["sha256"] != _sha256_file(protocol.SOURCE_PATH)
        or source_artifacts["yaml_codec"]["sha256"] != _sha256_file(protocol.CODEC_PATH)
    ):
        raise RuntimeError("source changed while its retained snapshot was created")
    model_path, stdout_path, stderr_path = (
        directory / "openems-model.xml",
        directory / "openems-stdout.txt",
        directory / "openems-stderr.txt",
    )
    dll_directory = None
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        # CPython 3.8+ does not reliably consult PATH for extension-module DLL
        # dependencies.  Bind the Python generator to this exact executable's
        # adjacent runtime before importing its bindings.
        dll_directory = os.add_dll_directory(str(executable.parent))
    try:
        staged_model = directory / f".openems-model.{os.getpid()}.tmp.xml"
        generator(normalized, staged_model)
        _require_regular_file(staged_model, "generated XML")
        os.link(staged_model, model_path)
        staged_model.unlink()
        _require_regular_file(model_path, "generated XML")
        argv = [
            str(executable),
            str(model_path),
            f"--numThreads={threads}",
            "--dump-statistics",
        ]
        process, stdout, stderr = _run_process(argv, directory, timeout_seconds)
        _atomic_bytes_no_clobber(stdout_path, stdout)
        _atomic_bytes_no_clobber(stderr_path, stderr)
        combined_output = (stdout + b"\n" + stderr).decode("utf-8", errors="replace")
        if _sha256_file(executable) != runtime["executable_sha256"]:
            raise RuntimeError("openEMS executable changed during run")
        if process["timed_out"] or process["exit_code"] != 0:
            raise RuntimeError("openEMS process did not exit successfully")
        raw = recompute_sparameters(directory, normalized)
        npz_path = directory / "native-sparameters.npz"
        _write_npz_no_clobber(npz_path, raw)
        npz_s11, npz_s21 = _load_npz_sparameters(npz_path, raw["frequencies_hz"])
        dft_match = bool(
            np.allclose(raw["s11"], npz_s11, rtol=1.0e-10, atol=1.0e-12)
            and np.allclose(raw["s21"], npz_s21, rtol=1.0e-10, atol=1.0e-12)
        )
        convergence = _convergence(raw, combined_output, 2_000_000)
        raw_artifacts = [_artifact(directory / name) for name in RAW_NAMES]
        stats_artifacts = [
            _artifact(path)
            for path in sorted(
                directory.glob("*stat*"), key=lambda item: item.name.lower()
            )
            if path.is_file() and not _is_reparse(path)
        ]
        claimed_names = {
            model_path.name,
            stdout_path.name,
            stderr_path.name,
            npz_path.name,
            retained_worker_source.name,
            retained_assembly_source.name,
            retained_protocol.name,
            retained_codec.name,
            *(item["name"] for item in raw_artifacts),
            *(item["name"] for item in stats_artifacts),
        }
        native_solver_artifacts = _native_solver_artifacts(directory, claimed_names)
        mesh = _mesh_metrics(normalized)
        if (
            _sha256_file(worker_source) != source_artifacts["worker"]["sha256"]
            or _sha256_file(assembly_source)
            != source_artifacts["assembly_mapper"]["sha256"]
            or _sha256_file(protocol.SOURCE_PATH) != source_artifacts["data_protocol"]["sha256"]
            or _sha256_file(protocol.CODEC_PATH) != source_artifacts["yaml_codec"]["sha256"]
        ):
            raise RuntimeError("source changed during native execution")
        report: dict[str, Any] = {
            "schema": SCHEMA,
            "execution_id": secrets.token_hex(16),
            "operating_point_id": normalized["operating_point_id"],
            "role": normalized["role"],
            "assembly_role": normalized["assembly_role"],
            "canonical_intent_epsilon": normalized["canonical_intent_epsilon"],
            "physical_epsilon": normalized["physical_epsilon"],
            "physical_parameter": normalized["physical_parameter"],
            "family": normalized["family"],
            "frequencies_hz": [float(value) for value in raw["frequencies_hz"]],
            "s11": _encode_complex(raw["s11"]),
            "s21": _encode_complex(raw["s21"]),
            "case": raw_case,
            "case_sha256": _sha256_yaml(raw_case),
            "normalized_case": normalized,
            "normalized_case_sha256": _sha256_yaml(normalized),
            "assembly_source_path": normalized["assembly_source_path"],
            "assembly_source_sha256": normalized["assembly_source_sha256"],
            "generator": {
                "source_path": str(Path(__file__).resolve()),
                "source_sha256": _sha256_file(Path(__file__).resolve()),
                "interpreter": {
                    "path": str(Path(sys.executable).resolve()),
                    "sha256": _sha256_file(Path(sys.executable).resolve()),
                    "version": platform.python_version(),
                },
                "packages": [
                    _module_identity("openEMS"),
                    _module_identity("CSXCAD"),
                    _module_identity("numpy"),
                ],
            },
            "source_artifacts": source_artifacts,
            "runtime": runtime,
            "process": process,
            "process_receipt_sha256": _sha256_yaml(process),
            "model_xml": _artifact(model_path),
            "project_model_semantics_sha256": _sha256_yaml(
                {
                    "case": normalized,
                    "model_xml_sha256": _sha256_file(model_path),
                    "mesh": mesh,
                }
            ),
            "mesh": mesh,
            "stdout": _artifact(stdout_path),
            "stderr": _artifact(stderr_path),
            "raw_artifacts": raw_artifacts,
            "stats_artifacts": stats_artifacts,
            "native_solver_artifacts": native_solver_artifacts,
            "npz": _artifact(npz_path),
            "raw_sparameters_independently_recomputed": dft_match,
            "convergence": convergence,
            "converged": convergence["converged"],
            "native_execution_verified": bool(dft_match and convergence["converged"]),
            "scope": dict(SCOPE),
            **SCOPE,
        }
        report["report_sha256"] = _sha256_yaml(report)
        _atomic_yaml_no_clobber(directory / "native-maxwell-report.yaml", report)
        return report
    except Exception:
        # The retained partial evidence is intentionally not deleted.
        raise
    finally:
        if dll_directory is not None:
            dll_directory.close()


def verify_run(report_path: Path) -> dict[str, object]:
    """Replay a retained run directory without trusting report booleans."""

    errors: list[str] = []
    try:
        report_path = _require_regular_file(report_path, "report")
        report = protocol.read_record(report_path, schema=SCHEMA)
        if not isinstance(report, dict) or report.get("schema") != SCHEMA:
            raise CaseError("report schema is invalid")
    except (OSError, UnicodeError, ValueError, CaseError) as error:
        return {
            "schema": SCHEMA,
            "valid": False,
            "errors": [f"report_load:{type(error).__name__}:{error}"],
        }
    body = dict(report)
    observed_self_hash = body.pop("report_sha256", None)
    if observed_self_hash != _sha256_yaml(body):
        errors.append("report_sha256_mismatch")
    directory = report_path.parent
    retained_sources = report.get("source_artifacts")
    retained_worker_source: Path | None = None
    retained_assembly_source: Path | None = None
    if not isinstance(retained_sources, dict) or set(retained_sources) != {
        "worker",
        "assembly_mapper",
        "data_protocol",
        "yaml_codec",
    }:
        errors.append("source_artifact_inventory_mismatch")
    else:
        try:
            retained_worker_source = _require_regular_file(
                directory / "retained-worker-source.py", "retained worker source"
            )
            retained_assembly_source = _require_regular_file(
                directory / "retained-assembly-mapper-source.py",
                "retained assembly mapper source",
            )
            if retained_sources["worker"] != _artifact(
                retained_worker_source
            ) or retained_sources["assembly_mapper"] != _artifact(
                retained_assembly_source
            ):
                raise CaseError("retained source receipt mismatch")
            for key, filename, trusted_source in (
                ("data_protocol", "retained-data-protocol.py", protocol.SOURCE_PATH),
                ("yaml_codec", "retained-yaml-io.py", protocol.CODEC_PATH),
            ):
                retained = _require_regular_file(directory / filename, key)
                if retained_sources[key] != _artifact(retained) or retained.read_bytes() != trusted_source.read_bytes():
                    raise CaseError("retained codec source mismatch")
            generator = report.get("generator")
            if (
                not isinstance(generator, dict)
                or generator.get("source_sha256")
                != retained_sources["worker"].get("sha256")
                or report.get("assembly_source_sha256")
                != retained_sources["assembly_mapper"].get("sha256")
            ):
                raise CaseError("retained source identity mismatch")
        except (OSError, CaseError):
            errors.append("source_artifact_mismatch")
    try:
        raw_case = report.get("case")
        if not isinstance(raw_case, dict) or report.get("case_sha256") != _sha256_yaml(
            raw_case
        ):
            raise CaseError("case binding mismatch")
        replay_normalized = normalize_case(
            raw_case, mapper_source_override=retained_assembly_source
        )
        reported_normalized = report.get("normalized_case")
        if not isinstance(reported_normalized, dict):
            raise CaseError("normalized case is missing")
        replay_comparable = dict(replay_normalized)
        reported_comparable = dict(reported_normalized)
        replay_comparable.pop("assembly_source_path", None)
        reported_comparable.pop("assembly_source_path", None)
        if replay_comparable != reported_comparable or report.get(
            "normalized_case_sha256"
        ) != _sha256_yaml(reported_normalized):
            raise CaseError("normalized case binding mismatch")
        normalized = reported_normalized
    except CaseError as error:
        errors.append(f"case_binding:{error}")
        normalized = None
    if normalized is not None and (
        report.get("assembly_source_path") != normalized["assembly_source_path"]
        or report.get("assembly_source_sha256")
        != replay_normalized["assembly_source_sha256"]
    ):
        errors.append("assembly_source_sha256_mismatch")
    for key in ("model_xml", "stdout", "stderr", "npz"):
        item = report.get(key)
        if not isinstance(item, dict):
            errors.append(f"missing_artifact:{key}")
            continue
        try:
            if _artifact(directory / str(item.get("name"))) != item:
                errors.append(f"artifact_mismatch:{key}")
        except (OSError, CaseError):
            errors.append(f"artifact_missing_or_unsafe:{key}")
    raw_items = report.get("raw_artifacts")
    if not isinstance(raw_items, list) or {
        item.get("name") for item in raw_items if isinstance(item, dict)
    } != set(RAW_NAMES):
        errors.append("raw_artifact_inventory_mismatch")
    else:
        for item in raw_items:
            try:
                if _artifact(directory / str(item.get("name"))) != item:
                    errors.append(f"raw_artifact_mismatch:{item.get('name')}")
            except (OSError, CaseError):
                errors.append(f"raw_artifact_missing_or_unsafe:{item.get('name')}")
    recorded_names: list[str] = []
    for item in [report.get(key) for key in ("model_xml", "stdout", "stderr", "npz")]:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            recorded_names.append(item["name"])
    for group in (
        report.get("raw_artifacts"),
        report.get("stats_artifacts"),
        report.get("native_solver_artifacts"),
    ):
        if not isinstance(group, list):
            errors.append("artifact_group_missing")
            continue
        for item in group:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                errors.append("artifact_group_invalid")
                continue
            recorded_names.append(item["name"])
            try:
                if _artifact(directory / item["name"]) != item:
                    errors.append(f"artifact_group_mismatch:{item['name']}")
            except (OSError, CaseError):
                errors.append(f"artifact_group_missing_or_unsafe:{item['name']}")
    if isinstance(retained_sources, dict):
        for item in retained_sources.values():
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                recorded_names.append(item["name"])
    actual_names = sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file() and not _is_reparse(path) and path.name != report_path.name
    )
    if (
        len(recorded_names) != len(set(recorded_names))
        or sorted(recorded_names) != actual_names
    ):
        errors.append("artifact_inventory_not_exact")
    runtime = report.get("runtime")
    if not isinstance(runtime, dict):
        errors.append("runtime_missing")
    else:
        executable = runtime.get("executable_path")
        try:
            if not isinstance(executable, str) or _sha256_file(
                _require_regular_file(Path(executable), "recorded executable")
            ) != runtime.get("executable_sha256"):
                errors.append("executable_manifest_mismatch")
            expected_dlls = runtime.get("runtime_dll_manifest")
            if isinstance(executable, str) and expected_dlls != _runtime_manifest(
                Path(executable)
            ).get("runtime_dll_manifest"):
                errors.append("runtime_dll_manifest_mismatch")
        except (OSError, CaseError):
            errors.append("recorded_executable_missing_or_unsafe")
    process = report.get("process")
    if not isinstance(process, dict) or report.get(
        "process_receipt_sha256"
    ) != _sha256_yaml(process):
        errors.append("process_receipt_mismatch")
    elif (
        not isinstance(runtime, dict)
        or process.get("argv", [None])[0] != runtime.get("executable_path")
        or process.get("argv", [None, None])[1] != str(directory / "openems-model.xml")
        or process.get("exit_code") != 0
        or process.get("timed_out") is not False
    ):
        errors.append("process_semantics_mismatch")
    if normalized is not None:
        try:
            recomputed = recompute_sparameters(directory, normalized)
            npz_s11, npz_s21 = _load_npz_sparameters(
                directory / "native-sparameters.npz", recomputed["frequencies_hz"]
            )
            if not (
                np.allclose(recomputed["s11"], npz_s11, rtol=1e-10, atol=1e-12)
                and np.allclose(recomputed["s21"], npz_s21, rtol=1e-10, atol=1e-12)
            ):
                errors.append("raw_to_npz_replay_mismatch")
            if report.get("s11") != _encode_complex(recomputed["s11"]) or report.get(
                "s21"
            ) != _encode_complex(recomputed["s21"]):
                errors.append("raw_to_report_sparameter_mismatch")
            stdout = (directory / "openems-stdout.txt").read_text(
                encoding="utf-8", errors="replace"
            )
            stderr = (directory / "openems-stderr.txt").read_text(
                encoding="utf-8", errors="replace"
            )
            expected_convergence = _convergence(
                recomputed, stdout + "\n" + stderr, 2_000_000
            )
            if (
                report.get("convergence") != expected_convergence
                or report.get("converged") is not expected_convergence["converged"]
            ):
                errors.append("convergence_replay_mismatch")
        except (OSError, ValueError, CaseError) as error:
            errors.append(f"raw_replay:{type(error).__name__}:{error}")
    if report.get("scope") != SCOPE or any(
        report.get(key) != value for key, value in SCOPE.items()
    ):
        errors.append("scope_flags_mismatch")
    return {
        "schema": SCHEMA,
        "valid": not errors,
        "errors": errors,
        "execution_id": report.get("execution_id"),
        "report_sha256": report.get("report_sha256"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--openems-executable", type=Path, required=True)
    parser.add_argument("--expected-executable-sha256")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    args = parser.parse_args(argv)
    try:
        report = evaluate_case(
            _load_case_yaml(args.case),
            args.output_dir,
            args.openems_executable,
            timeout_seconds=args.timeout_seconds,
            threads=args.threads,
            expected_executable_sha256=args.expected_executable_sha256,
        )
    except (
        CaseError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        print(
            protocol.canonical_text(
                {
                    "schema": SCHEMA,
                    "native_execution_verified": False,
                    "error": f"{type(error).__name__}:{error}",
                    "scope": SCOPE,
                },
            )
        )
        return 1
    print(
        protocol.canonical_text(
            {
                "schema": SCHEMA,
                "report_sha256": report["report_sha256"],
                "native_execution_verified": report["native_execution_verified"],
            },
        )
    )
    return 0 if report["native_execution_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
