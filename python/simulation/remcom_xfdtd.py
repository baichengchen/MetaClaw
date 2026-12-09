"""Read-only, fail-closed inspection for Remcom XFdtd projects.

XFdtd ``.xf`` projects are directory containers, not standalone XML files.
This module inventories and hashes a container, validates its two root XML
documents, and discovers a canonical local XFdtd installation without starting
any Remcom process or touching a license service.

The installed XFdtd reference material documents ``xfsolver`` as consuming an
already-created ``Simulations/NNNNNN`` or ``RunNNNN`` working directory.  It
does not document a non-interactive command that turns an arbitrary ``.xf``
project into that solver input.  Consequently this module deliberately exposes
no launch function.  A successful inspection proves only input and executable
identity; it never proves license checkout, solver execution, convergence, or
scientific result semantics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence
import xml.etree.ElementTree as ET


if __name__ == "__main__":
    # Preserve the standalone source CLI while locating the adjacent owned core.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


try:
    from . import remcom_xfdtd_data as data
except ImportError:
    import remcom_xfdtd_data as data


INSPECTION_SCHEMA = "metaclaw.remcom-xfdtd.inspection/v2"
PREFLIGHT_SCHEMA = "metaclaw.remcom-xfdtd.preflight/v2"

MAX_PROJECT_FILES = 4096
MAX_PROJECT_ENTRIES = 16_384
MAX_PROJECT_DEPTH = 24
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_PROJECT_BYTES = 2 * 1024 * 1024 * 1024
MAX_XML_BYTES = 32 * 1024 * 1024
MAX_XML_ELEMENTS = 250_000
MAX_XML_DEPTH = 256
MAX_INSTALL_ROOTS = 64
MAX_INSTALL_CHILDREN = 256
MAX_INSTALL_DEPENDENCY_FILES = 4096
MAX_INSTALL_DEPENDENCY_BYTES = 8 * 1024 * 1024 * 1024

_VERSION_RE = re.compile(r"XFdtd\s+([0-9]+(?:\.[0-9]+){2,3})", re.IGNORECASE)
_INSTALL_DIR_RE = re.compile(r"^XFdtd(?:\s+|$)", re.IGNORECASE)
_SIMULATION_DIR_RE = re.compile(r"^[0-9]{6}$")
_RUN_DIR_RE = re.compile(r"^Run[0-9]{4,}$", re.IGNORECASE)
_NATIVE_CODE_SUFFIXES = frozenset(
    {".bat", ".cmd", ".com", ".dll", ".exe", ".pyd"}
)
_XML_DECL_RE = rb"(?:<\?xml\s+[^?]*\?>\s*)?"


class XfdtdValidationError(ValueError):
    """Raised when an XFdtd path or document fails a fail-closed check."""


@dataclass(frozen=True)
class FileEvidence:
    relative_path: str
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class XfdtdInstallation:
    install_root: Path
    bin_dir: Path
    launcher: Path
    application: Path
    solver: Path
    solver_wrapper: Path | None
    version_hint: str | None
    executable_sha256: Mapping[str, str]
    suite_version: str | None = None
    dependency_manifest_sha256: str | None = None
    dependency_file_count: int = 0
    dependency_total_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "install_root": str(self.install_root),
            "bin_dir": str(self.bin_dir),
            "version_hint": self.version_hint,
            "suite_version": self.suite_version,
            "executables": {
                "launcher": str(self.launcher),
                "application": str(self.application),
                "solver": str(self.solver),
                "solver_wrapper": (
                    str(self.solver_wrapper) if self.solver_wrapper is not None else None
                ),
            },
            "sha256": dict(self.executable_sha256),
            "dependency_manifest": {
                "algorithm": "sha256(versioned-xfdtd-yaml/2(kind,sorted-relative-file-records))",
                "sha256": self.dependency_manifest_sha256,
                "file_count": self.dependency_file_count,
                "total_bytes": self.dependency_total_bytes,
                "included_suffixes": sorted(_NATIVE_CODE_SUFFIXES),
            },
            "claims": {
                "authenticode_verified_by_python_tool": False,
                "process_launched": False,
                "license_checkout_verified": False,
            },
        }


@dataclass(frozen=True)
class XfdtdProjectInspection:
    project_dir: Path
    project_name: str
    declared_version: str
    declared_revision: str
    manifest_sha256: str
    total_size_bytes: int
    files: tuple[FileEvidence, ...]
    solver_working_directory_candidates: tuple[str, ...]
    model_summary: Mapping[str, Any]
    diagnostics: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": INSPECTION_SCHEMA,
            "encoding": data.ENCODING,
            "status": "project_container_validated",
            "inspected_at": _utc_now(),
            "project_dir": str(self.project_dir),
            "container_format": "directory_with_xf_suffix",
            "project_name": self.project_name,
            "declared_version": self.declared_version,
            "declared_revision": self.declared_revision,
            "manifest_sha256": self.manifest_sha256,
            "manifest_algorithm": (
                "sha256(versioned-xfdtd-yaml/2(kind,sorted-relative-file-records))"
            ),
            "file_count": len(self.files),
            "total_size_bytes": self.total_size_bytes,
            "files": [item.to_dict() for item in self.files],
            "solver_working_directory_candidates": list(
                self.solver_working_directory_candidates
            ),
            "model_summary": dict(self.model_summary),
            "diagnostics": list(self.diagnostics),
            "claims": {
                "input_container_validated": True,
                "input_hash_bound": True,
                "project_modified": False,
                "process_launched": False,
                "license_checkout_verified": False,
                "solver_execution_verified": False,
                "result_semantics_verified": False,
            },
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_reparse_point(metadata: os.stat_result) -> bool:
    return bool(
        getattr(metadata, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _require_absolute(path: Path, label: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        raise XfdtdValidationError(f"{label} must be an absolute path")
    return candidate


def _require_unlinked_directory(path: Path, label: str) -> Path:
    candidate = _require_absolute(path, label)
    try:
        metadata = candidate.stat(follow_symlinks=False)
    except OSError as exc:
        raise XfdtdValidationError(f"{label} is unavailable") from exc
    if candidate.is_symlink() or _is_reparse_point(metadata):
        raise XfdtdValidationError(f"{label} must not be a symbolic link or reparse point")
    if not stat.S_ISDIR(metadata.st_mode):
        raise XfdtdValidationError(f"{label} must be a directory")
    return candidate.resolve(strict=True)


def _hash_regular_file(path: Path, *, max_bytes: int = MAX_FILE_BYTES) -> tuple[int, str]:
    if path.is_symlink():
        raise XfdtdValidationError(f"project contains a symbolic link: {path.name}")
    try:
        before = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise XfdtdValidationError(f"project file is unavailable: {path.name}") from exc
    if _is_reparse_point(before) or not stat.S_ISREG(before.st_mode):
        raise XfdtdValidationError(f"project entry is not a regular file: {path.name}")
    if before.st_size > max_bytes:
        raise XfdtdValidationError(
            f"project file exceeds the {max_bytes}-byte safety limit: {path.name}"
        )

    digest = hashlib.sha256()
    bytes_read = 0
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise XfdtdValidationError(f"project entry is not a regular file: {path.name}")
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            bytes_read += len(chunk)
            if bytes_read > max_bytes:
                raise XfdtdValidationError(
                    f"project file exceeds the {max_bytes}-byte safety limit: {path.name}"
                )
            digest.update(chunk)
        after = os.fstat(stream.fileno())

    stable = (
        before.st_size == opened.st_size == after.st_size == bytes_read
        and before.st_mtime_ns == opened.st_mtime_ns == after.st_mtime_ns
    )
    if not stable:
        raise XfdtdValidationError(f"project file changed during inspection: {path.name}")
    return bytes_read, digest.hexdigest()


def _read_hash_bound_file(path: Path, evidence: FileEvidence, max_bytes: int) -> bytes:
    if evidence.size_bytes > max_bytes:
        raise XfdtdValidationError(f"XML document exceeds the safety limit: {path.name}")
    payload = bytearray()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(min(1024 * 1024, max_bytes + 1 - len(payload)))
            if not chunk:
                break
            payload.extend(chunk)
            if len(payload) > max_bytes:
                raise XfdtdValidationError(
                    f"XML document exceeds the safety limit: {path.name}"
                )
    payload_bytes = bytes(payload)
    if (
        len(payload_bytes) != evidence.size_bytes
        or hashlib.sha256(payload_bytes).hexdigest() != evidence.sha256
    ):
        raise XfdtdValidationError(f"project file changed after inventory: {path.name}")
    return payload_bytes


def _enumerate_project(project_dir: Path) -> tuple[tuple[FileEvidence, ...], int]:
    evidence: list[FileEvidence] = []
    total_size = 0
    seen_casefolded_paths: set[str] = set()
    pending: list[tuple[Path, int]] = [(project_dir, 0)]
    entry_count = 0

    while pending:
        directory, depth = pending.pop()
        try:
            entries: list[os.DirEntry[str]] = []
            with os.scandir(directory) as scan:
                for entry in scan:
                    entry_count += 1
                    if entry_count > MAX_PROJECT_ENTRIES:
                        raise XfdtdValidationError(
                            f"project exceeds the maximum entry count ({MAX_PROJECT_ENTRIES})"
                        )
                    entries.append(entry)
            entries.sort(key=lambda item: item.name.casefold())
        except OSError as exc:
            raise XfdtdValidationError("project directory could not be enumerated") from exc
        child_dirs: list[tuple[Path, int]] = []
        for entry in entries:
            path = Path(entry.path)
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise XfdtdValidationError(f"project entry is unavailable: {entry.name}") from exc
            if entry.is_symlink() or _is_reparse_point(metadata):
                raise XfdtdValidationError(
                    f"project contains a symbolic link or reparse point: {entry.name}"
                )
            relative_path = path.relative_to(project_dir).as_posix()
            path_key = relative_path.casefold()
            if path_key in seen_casefolded_paths:
                raise XfdtdValidationError(
                    f"project contains an ambiguous case-insensitive path: {relative_path}"
                )
            seen_casefolded_paths.add(path_key)

            if stat.S_ISDIR(metadata.st_mode):
                if depth >= MAX_PROJECT_DEPTH:
                    raise XfdtdValidationError(
                        f"project exceeds the maximum directory depth ({MAX_PROJECT_DEPTH})"
                    )
                child_dirs.append((path, depth + 1))
                continue
            if not stat.S_ISREG(metadata.st_mode):
                raise XfdtdValidationError(
                    f"project contains an unsupported filesystem entry: {relative_path}"
                )
            if len(evidence) >= MAX_PROJECT_FILES:
                raise XfdtdValidationError(
                    f"project exceeds the maximum file count ({MAX_PROJECT_FILES})"
                )
            size_bytes, sha256 = _hash_regular_file(path)
            total_size += size_bytes
            if total_size > MAX_PROJECT_BYTES:
                raise XfdtdValidationError(
                    f"project exceeds the aggregate size limit ({MAX_PROJECT_BYTES} bytes)"
                )
            evidence.append(FileEvidence(relative_path, size_bytes, sha256))
        pending.extend(reversed(child_dirs))

    evidence.sort(key=lambda item: item.relative_path.casefold())
    return tuple(evidence), total_size


def _parse_xml_document(payload: bytes, *, expected_doctype: str, expected_root: str) -> ET.Element:
    upper = payload.upper()
    if b"<!ENTITY" in upper or b" SYSTEM " in upper or b" PUBLIC " in upper:
        raise XfdtdValidationError("XML entities and external DTD identifiers are forbidden")
    doctype_re = re.compile(
        rb"^\s*" + _XML_DECL_RE + rb"<!DOCTYPE\s+" + re.escape(expected_doctype.encode("ascii")) + rb"\s*>\s*",
        re.IGNORECASE,
    )
    if doctype_re.match(payload) is None:
        raise XfdtdValidationError(
            f"XML document must declare the exact {expected_doctype} DOCTYPE"
        )
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise XfdtdValidationError("XFdtd XML document is malformed") from exc
    if _local_name(root.tag) != expected_root:
        raise XfdtdValidationError(
            f"XFdtd XML root must be {expected_root}, not {_local_name(root.tag)}"
        )

    element_count = 0
    pending: list[tuple[ET.Element, int]] = [(root, 1)]
    while pending:
        element, depth = pending.pop()
        element_count += 1
        if element_count > MAX_XML_ELEMENTS:
            raise XfdtdValidationError("XFdtd XML exceeds the element-count safety limit")
        if depth > MAX_XML_DEPTH:
            raise XfdtdValidationError("XFdtd XML exceeds the depth safety limit")
        pending.extend((child, depth + 1) for child in list(element))
    return root


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _first_named(root: ET.Element, name: str) -> ET.Element | None:
    for element in root.iter():
        if _local_name(element.tag) == name:
            return element
    return None


def _children_named(element: ET.Element | None, name: str) -> list[ET.Element]:
    if element is None:
        return []
    return [child for child in list(element) if _local_name(child.tag) == name]


def _nested_list_count(root: ET.Element, wrapper_name: str, list_name: str) -> int:
    wrapper = _first_named(root, wrapper_name)
    nested = next(iter(_children_named(wrapper, list_name)), None)
    return len(list(nested)) if nested is not None else 0


def _safe_int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _formula_value(root: ET.Element, bound_name: str) -> float | None:
    range_element = _first_named(root, "FrequencyRangeOfInterest")
    if range_element is None:
        return None
    for element in range_element.iter():
        if _local_name(element.tag) != bound_name:
            continue
        formula = _first_named(element, "Formula")
        if formula is None:
            return None
        try:
            return float(formula.attrib.get("value", ""))
        except ValueError:
            return None
    return None


def _extract_version(written_with: ET.Element | None, source: str) -> tuple[str, str]:
    if written_with is None:
        raise XfdtdValidationError(f"{source} does not contain WrittenWith metadata")
    version = str(written_with.attrib.get("Version") or "").strip()
    revision = str(written_with.attrib.get("RevisionID") or "").strip()
    if not version or _VERSION_RE.search(version) is None:
        raise XfdtdValidationError(f"{source} contains invalid WrittenWith.Version metadata")
    if not revision or not revision.isdigit():
        raise XfdtdValidationError(f"{source} contains invalid WrittenWith.RevisionID metadata")
    return version, revision


def _solver_directory_candidates(files: Iterable[FileEvidence]) -> tuple[str, ...]:
    candidates: set[str] = set()
    for item in files:
        parts = Path(item.relative_path).parts
        if len(parts) < 3 or parts[0].casefold() != "simulations":
            continue
        if _SIMULATION_DIR_RE.fullmatch(parts[1]) is None:
            continue
        if len(parts) == 3 and parts[-1].casefold() == "project.xsim":
            candidates.add(Path(*parts[:-1]).as_posix())
        elif (
            len(parts) == 4
            and _RUN_DIR_RE.fullmatch(parts[2]) is not None
            and parts[-1].casefold() == "project.input"
        ):
            candidates.add(Path(*parts[:-1]).as_posix())
    return tuple(sorted(candidates, key=str.casefold))


def inspect_xfdtd_project(project_dir: Path) -> XfdtdProjectInspection:
    """Validate and hash one XFdtd ``.xf`` directory without modifying it."""

    resolved = _require_unlinked_directory(project_dir, "XFdtd project")
    if resolved.suffix.casefold() != ".xf":
        raise XfdtdValidationError("XFdtd project must be a directory with an .xf suffix")

    files, total_size = _enumerate_project(resolved)
    by_path = {item.relative_path.casefold(): item for item in files}
    required_names = ("Project.xml", "ProjectInfo.xml")
    for name in required_names:
        if name.casefold() not in by_path:
            raise XfdtdValidationError(f"XFdtd project is missing required root file {name}")
        if by_path[name.casefold()].relative_path != name:
            raise XfdtdValidationError(f"required XFdtd root file must use exact name {name}")

    project_payload = _read_hash_bound_file(
        resolved / "Project.xml", by_path["project.xml"], MAX_XML_BYTES
    )
    info_payload = _read_hash_bound_file(
        resolved / "ProjectInfo.xml", by_path["projectinfo.xml"], MAX_XML_BYTES
    )
    project_root = _parse_xml_document(
        project_payload,
        expected_doctype="XfProjectSpecification",
        expected_root="XfProjectSpecification",
    )
    info_root = _parse_xml_document(
        info_payload,
        expected_doctype="XFProjectInfo",
        expected_root="XFProjectInfo",
    )
    project_element = _first_named(project_root, "XfProject")
    if project_element is None:
        raise XfdtdValidationError("Project.xml does not contain XfProject")

    project_version, project_revision = _extract_version(
        _first_named(project_element, "WrittenWith"), "Project.xml"
    )
    info_version, info_revision = _extract_version(
        _first_named(info_root, "WrittenWith"), "ProjectInfo.xml"
    )
    if (project_version, project_revision) != (info_version, info_revision):
        raise XfdtdValidationError(
            "Project.xml and ProjectInfo.xml WrittenWith metadata do not match"
        )

    manifest_sha256 = data.identity([item.to_dict() for item in files], "project-inventory")
    solver_candidates = _solver_directory_candidates(files)

    simulation_data = _first_named(project_element, "NewSimulationData")
    active_port_references = sum(
        len(list(_first_named(simulation_data, name)))
        if simulation_data is not None and _first_named(simulation_data, name) is not None
        else 0
        for name in (
            "ActiveCircuitComponentPorts",
            "ActiveWaveguidePorts",
            "ActiveNodalWaveguides",
        )
    )
    declared_waveforms = _nested_list_count(project_element, "WaveformList", "WaveformList")
    declared_external_excitations = _nested_list_count(
        project_element, "ExternalExcitations", "ExternalExcitationList"
    )
    source_configuration_observed = bool(
        declared_waveforms or declared_external_excitations or active_port_references
    )
    simulation_list = _first_named(project_element, "SimulationList")
    model_summary: dict[str, Any] = {
        "part_count": _safe_int(project_element.attrib.get("PartCount")),
        "frequency_lower_hz": _formula_value(project_element, "lowerBound"),
        "frequency_upper_hz": _formula_value(project_element, "upperBound"),
        "declared_waveform_count": declared_waveforms,
        "declared_external_excitation_count": declared_external_excitations,
        "active_port_reference_count": active_port_references,
        "source_configuration_observed": source_configuration_observed,
        "project_xml_simulation_reference_count": (
            len(list(simulation_list)) if simulation_list is not None else 0
        ),
        "embedded_project_path": (
            simulation_list.attrib.get("ProjectPath") if simulation_list is not None else None
        ),
    }
    diagnostics: list[str] = []
    if not solver_candidates:
        diagnostics.append("no_created_simulation_directory")
    if not source_configuration_observed:
        diagnostics.append("no_active_excitation_detected")

    return XfdtdProjectInspection(
        project_dir=resolved,
        project_name=str(project_element.attrib.get("sname") or resolved.stem),
        declared_version=project_version,
        declared_revision=project_revision,
        manifest_sha256=manifest_sha256,
        total_size_bytes=total_size,
        files=files,
        solver_working_directory_candidates=solver_candidates,
        model_summary=model_summary,
        diagnostics=tuple(diagnostics),
    )


def _version_tuple(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    match = re.search(r"([0-9]+(?:\.[0-9]+)+)", value)
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()


def _windows_file_version(path: Path) -> str | None:
    """Read a PE fixed file version with the Windows version API; never execute it."""

    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        size = ctypes.windll.version.GetFileVersionInfoSizeW(str(path), None)
        if not size:
            return None
        buffer = ctypes.create_string_buffer(size)
        if not ctypes.windll.version.GetFileVersionInfoW(
            str(path), 0, size, buffer
        ):
            return None
        value_pointer = ctypes.c_void_p()
        value_length = wintypes.UINT()
        if not ctypes.windll.version.VerQueryValueW(
            buffer, "\\", ctypes.byref(value_pointer), ctypes.byref(value_length)
        ):
            return None

        class VS_FIXEDFILEINFO(ctypes.Structure):
            _fields_ = [
                ("dwSignature", wintypes.DWORD),
                ("dwStrucVersion", wintypes.DWORD),
                ("dwFileVersionMS", wintypes.DWORD),
                ("dwFileVersionLS", wintypes.DWORD),
                ("dwProductVersionMS", wintypes.DWORD),
                ("dwProductVersionLS", wintypes.DWORD),
                ("dwFileFlagsMask", wintypes.DWORD),
                ("dwFileFlags", wintypes.DWORD),
                ("dwFileOS", wintypes.DWORD),
                ("dwFileType", wintypes.DWORD),
                ("dwFileSubtype", wintypes.DWORD),
                ("dwFileDateMS", wintypes.DWORD),
                ("dwFileDateLS", wintypes.DWORD),
            ]

        info = ctypes.cast(value_pointer, ctypes.POINTER(VS_FIXEDFILEINFO)).contents
        if info.dwSignature != 0xFEEF04BD:
            return None
        return ".".join(
            str(part)
            for part in (
                info.dwFileVersionMS >> 16,
                info.dwFileVersionMS & 0xFFFF,
                info.dwFileVersionLS >> 16,
                info.dwFileVersionLS & 0xFFFF,
            )
        )
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _registry_install_roots() -> tuple[Path, ...]:
    if os.name != "nt":
        return ()
    try:
        import winreg  # type: ignore[attr-defined]
    except ImportError:
        return ()

    roots: list[Path] = []
    uninstall_key = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
    views = (getattr(winreg, "KEY_WOW64_64KEY", 0), getattr(winreg, "KEY_WOW64_32KEY", 0))
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in views:
            try:
                with winreg.OpenKey(hive, uninstall_key, 0, winreg.KEY_READ | view) as key:
                    child_count = min(winreg.QueryInfoKey(key)[0], 4096)
                    for index in range(child_count):
                        try:
                            with winreg.OpenKey(key, winreg.EnumKey(key, index)) as child:
                                display_name = str(winreg.QueryValueEx(child, "DisplayName")[0])
                                if _INSTALL_DIR_RE.match(display_name) is None:
                                    continue
                                install_location = str(
                                    winreg.QueryValueEx(child, "InstallLocation")[0]
                                ).strip()
                                if install_location:
                                    roots.append(Path(install_location))
                        except OSError:
                            continue
            except OSError:
                continue
    return tuple(roots)


def _default_install_roots(environ: Mapping[str, str]) -> tuple[Path, ...]:
    roots: list[Path] = []
    configured = str(environ.get("METACLAW_XFDTD_ROOT") or "").strip()
    if configured:
        roots.append(Path(configured))
    roots.extend(_registry_install_roots())
    for key in ("ProgramFiles", "ProgramW6432"):
        value = str(environ.get(key) or "").strip()
        if value:
            roots.append(Path(value) / "Remcom")
    if os.name == "nt" and not roots:
        roots.append(Path(r"C:\Program Files\Remcom"))
    return tuple(roots[:MAX_INSTALL_ROOTS])


def _candidate_install_dirs(search_root: Path) -> tuple[Path, ...]:
    root = _require_unlinked_directory(search_root, "XFdtd installation search root")
    if _INSTALL_DIR_RE.match(root.name):
        return (root,)
    candidates: list[Path] = []
    try:
        entries: list[os.DirEntry[str]] = []
        with os.scandir(root) as scan:
            for entry in scan:
                if len(entries) >= MAX_INSTALL_CHILDREN:
                    raise XfdtdValidationError(
                        "XFdtd installation search root exceeds the entry limit"
                    )
                entries.append(entry)
        entries.sort(key=lambda item: item.name.casefold())
    except OSError as exc:
        raise XfdtdValidationError("XFdtd installation search root could not be read") from exc
    for entry in entries:
        if _INSTALL_DIR_RE.match(entry.name) is None:
            continue
        metadata = entry.stat(follow_symlinks=False)
        if entry.is_symlink() or _is_reparse_point(metadata) or not stat.S_ISDIR(metadata.st_mode):
            continue
        candidates.append(Path(entry.path).resolve(strict=True))
    return tuple(candidates)


def inspect_xfdtd_installation_dependencies(
    bin_dir: Path,
) -> tuple[str, int, int]:
    """Hash every code-bearing file reachable through the solver's trusted PATH.

    ``xfsolver`` is launched with PATH restricted to ``bin_dir/intel``,
    ``bin_dir``, and Windows system directories.  Binding all executable and
    library files below the two vendor directories prevents a caller from
    approving only ``xfsolver.exe`` while silently replacing a vendor DLL.
    """

    root = _require_unlinked_directory(bin_dir, "XFdtd binary directory")
    records: list[dict[str, Any]] = []
    total_bytes = 0
    pending = [root]
    visited_directories = 0
    while pending:
        directory = pending.pop()
        visited_directories += 1
        if visited_directories > MAX_PROJECT_ENTRIES:
            raise XfdtdValidationError(
                "XFdtd dependency tree exceeds the directory-entry limit"
            )
        try:
            entries = sorted(os.scandir(directory), key=lambda item: item.name.casefold())
        except OSError as exc:
            raise XfdtdValidationError(
                "XFdtd dependency tree could not be enumerated"
            ) from exc
        for entry in entries:
            candidate = Path(entry.path)
            metadata = entry.stat(follow_symlinks=False)
            if entry.is_symlink() or _is_reparse_point(metadata):
                raise XfdtdValidationError(
                    f"XFdtd dependency tree contains a link or reparse point: {candidate}"
                )
            if stat.S_ISDIR(metadata.st_mode):
                pending.append(candidate)
                continue
            if not stat.S_ISREG(metadata.st_mode):
                raise XfdtdValidationError(
                    f"XFdtd dependency tree contains a special file: {candidate}"
                )
            if candidate.suffix.casefold() not in _NATIVE_CODE_SUFFIXES:
                continue
            if len(records) >= MAX_INSTALL_DEPENDENCY_FILES:
                raise XfdtdValidationError(
                    "XFdtd dependency tree exceeds the code-file limit"
                )
            size_bytes, file_hash = _hash_regular_file(
                candidate, max_bytes=MAX_INSTALL_DEPENDENCY_BYTES
            )
            total_bytes += size_bytes
            if total_bytes > MAX_INSTALL_DEPENDENCY_BYTES:
                raise XfdtdValidationError(
                    "XFdtd dependency tree exceeds the code-byte limit"
                )
            records.append(
                {
                    "relative_path": candidate.relative_to(root).as_posix(),
                    "size_bytes": size_bytes,
                    "sha256": file_hash,
                }
            )
    if not records:
        raise XfdtdValidationError("XFdtd dependency tree contains no code-bearing files")
    records.sort(key=lambda item: str(item["relative_path"]).casefold())
    casefolded = [str(item["relative_path"]).casefold() for item in records]
    if len(set(casefolded)) != len(casefolded):
        raise XfdtdValidationError(
            "XFdtd dependency tree contains case-insensitive path collisions"
        )
    return data.identity(records, "dependency-inventory"), len(records), total_bytes


def _inspect_install_dir(install_dir: Path) -> XfdtdInstallation | None:
    bin_root = install_dir / "bin"
    if not bin_root.is_dir() or bin_root.is_symlink():
        return None
    if _is_reparse_point(bin_root.stat(follow_symlinks=False)):
        return None
    platform_dirs: list[Path] = []
    for entry in sorted(os.scandir(bin_root), key=lambda item: item.name.casefold()):
        if not entry.name.casefold().startswith("win64.net"):
            continue
        metadata = entry.stat(follow_symlinks=False)
        if entry.is_symlink() or _is_reparse_point(metadata) or not stat.S_ISDIR(metadata.st_mode):
            continue
        platform_dirs.append(Path(entry.path).resolve(strict=True))
    platform_dirs.sort(key=lambda path: _version_tuple(path.name), reverse=True)
    for bin_dir in platform_dirs:
        launcher = bin_dir / "xfui.exe"
        application = bin_dir / "xfuimain.exe"
        solver = bin_dir / "xfsolver.exe"
        required = (launcher, application, solver)
        if not all(path.is_file() and not path.is_symlink() for path in required):
            continue
        hashes = {
            "xfui.exe": _hash_regular_file(launcher)[1],
            "xfuimain.exe": _hash_regular_file(application)[1],
            "xfsolver.exe": _hash_regular_file(solver)[1],
        }
        wrapper = bin_dir / "xfsolver.bat"
        solver_wrapper: Path | None = None
        if wrapper.is_file() and not wrapper.is_symlink():
            hashes["xfsolver.bat"] = _hash_regular_file(wrapper, max_bytes=1024 * 1024)[1]
            solver_wrapper = wrapper.resolve(strict=True)
        version_match = re.search(r"([0-9]+(?:\.[0-9]+)+)", install_dir.name)
        return XfdtdInstallation(
            install_root=install_dir,
            bin_dir=bin_dir,
            launcher=launcher.resolve(strict=True),
            application=application.resolve(strict=True),
            solver=solver.resolve(strict=True),
            solver_wrapper=solver_wrapper,
            version_hint=version_match.group(1) if version_match else None,
            executable_sha256=hashes,
            suite_version=_windows_file_version(launcher),
        )
    return None


def discover_xfdtd_installations(
    search_roots: Sequence[Path] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[XfdtdInstallation, ...]:
    """Discover and hash canonical XFdtd executables without executing them."""

    environment = os.environ if environ is None else environ
    roots = tuple(search_roots) if search_roots is not None else _default_install_roots(environment)
    if len(roots) > MAX_INSTALL_ROOTS:
        raise XfdtdValidationError(
            f"at most {MAX_INSTALL_ROOTS} XFdtd installation roots may be inspected"
        )
    installations: list[XfdtdInstallation] = []
    seen: set[str] = set()
    for raw_root in roots:
        try:
            candidates = _candidate_install_dirs(Path(raw_root))
        except XfdtdValidationError:
            if search_roots is not None:
                raise
            continue
        for candidate in candidates:
            key = os.path.normcase(str(candidate))
            if key in seen:
                continue
            seen.add(key)
            inspected = _inspect_install_dir(candidate)
            if inspected is not None:
                installations.append(inspected)
    installations.sort(
        key=lambda item: (_version_tuple(item.version_hint), str(item.install_root).casefold()),
        reverse=True,
    )
    return tuple(installations)


def _version_compatible(declared_version: str, installation_hint: str | None) -> bool:
    declared_match = _VERSION_RE.search(declared_version)
    if declared_match is None or installation_hint is None:
        return False
    declared = _version_tuple(declared_match.group(1))
    installed = _version_tuple(installation_hint)
    return bool(installed and declared[: len(installed)] == installed)


def preflight_xfdtd_project(
    project_dir: Path,
    *,
    install_search_roots: Sequence[Path] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return a combined project/install report that always fails closed for launch."""

    inspection = inspect_xfdtd_project(project_dir)
    installations = discover_xfdtd_installations(
        install_search_roots, environ=environ
    )
    compatible = next(
        (
            item
            for item in installations
            if _version_compatible(inspection.declared_version, item.version_hint)
        ),
        None,
    )
    blockers = list(inspection.diagnostics)
    if compatible is None:
        blockers.append("compatible_canonical_xfdtd_installation_not_discovered")
    blockers.extend(
        [
            "noninteractive_project_to_simulation_creation_contract_not_validated",
            "solver_input_bundle_contract_not_validated",
            "license_checkout_not_verified",
            "scientific_result_semantics_not_validated",
        ]
    )
    blockers = list(dict.fromkeys(blockers))
    return {
        "schema": PREFLIGHT_SCHEMA,
        "encoding": data.ENCODING,
        "status": "inspection_complete_launch_blocked",
        "project": inspection.to_dict(),
        "installation": compatible.to_dict() if compatible is not None else None,
        "other_installations": [
            item.to_dict() for item in installations if item is not compatible
        ],
        "documented_contract": {
            "project_format": "directory container with .xf suffix",
            "project_automation_language": "QtScript/ECMAScript macros (.xmacro)",
            "simulation_creation_api": "Project.createSimulation(...) inside XFdtd",
            "solver_entrypoint": "xfsolver.bat / xfsolver.exe",
            "solver_working_directory": (
                "pre-created Simulations/NNNNNN or RunNNNN directory"
            ),
            "xstream_role": "GPU acceleration; not an XFdtd scripting API",
        },
        "ready_for_native_execution": False,
        "launch_supported": False,
        "blocking_reasons": blockers,
        "claims": {
            "project_modified": False,
            "process_launched": False,
            "license_client_started": False,
            "license_checkout_verified": False,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
        },
    }


def write_preflight_report(report: Mapping[str, Any], output_path: Path) -> Path:
    """Atomically write a report outside the inspected project container."""

    target = _require_absolute(data.yaml_path(output_path), "XFdtd report output")
    if target.is_symlink():
        raise XfdtdValidationError("XFdtd report output must not be a symbolic link")
    target_parent = target.parent.resolve(strict=True)
    target = target_parent / target.name
    project_record = report.get("project")
    inspected_dir = (
        Path(str(project_record.get("project_dir"))).resolve(strict=True)
        if isinstance(project_record, Mapping) and project_record.get("project_dir")
        else None
    )
    if inspected_dir is not None and (target == inspected_dir or inspected_dir in target.parents):
        raise XfdtdValidationError("report output must be outside the inspected .xf container")
    payload = data.document_bytes(dict(report))
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target_parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect an XFdtd .xf directory without launching Remcom software."
    )
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument(
        "--install-root",
        action="append",
        type=Path,
        help="Absolute XFdtd install or Remcom parent directory; repeat as needed.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional absolute YAML output path outside the inspected .xf directory.",
    )
    args = parser.parse_args(argv)
    try:
        report = preflight_xfdtd_project(
            args.project,
            install_search_roots=args.install_root,
        )
        if args.output is not None:
            write_preflight_report(report, args.output)
        print(data.dumps(report, sort_keys=True), end="")
        return 0
    except (OSError, XfdtdValidationError) as exc:
        print(
            data.dumps(
                {
                    "schema": PREFLIGHT_SCHEMA,
                    "encoding": data.ENCODING,
                    "status": "inspection_rejected",
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                    "claims": {"process_launched": False, "project_modified": False},
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FileEvidence",
    "INSPECTION_SCHEMA",
    "PREFLIGHT_SCHEMA",
    "XfdtdInstallation",
    "XfdtdProjectInspection",
    "XfdtdValidationError",
    "discover_xfdtd_installations",
    "inspect_xfdtd_project",
    "preflight_xfdtd_project",
    "write_preflight_report",
]
