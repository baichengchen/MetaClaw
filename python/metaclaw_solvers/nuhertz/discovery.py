"""Read-only installation discovery. Never imports PyAEDT or loads its DLL."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import os
from pathlib import Path
import re
import struct
import sys

from .spec import ENGINE, MIN_VERSIONS, NuhertzError, validate_kind

INSTALLATION_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = INSTALLATION_ROOT / "python"
REVIEWED_PYAEDT_VERSION = "1.0.1"


@dataclass(frozen=True)
class Runtime:
    python: Path
    aedt_root: Path
    aedt_version: str
    pyaedt_version: str
    python_source: str


def _version(value):
    return tuple(int(part) for part in value.split("."))


def _python_runtime():
    # Reuse the existing installer registration boundary. An invalid existing
    # registration must not silently select another Python interpreter.
    from simulation.hfss_profile_discovery import discover_registered_hfss

    registered = discover_registered_hfss(INSTALLATION_ROOT)
    if registered is not None:
        if not registered.get("available"):
            raise NuhertzError("runtime_unavailable", registered.get("error") or "Managed Python registration is unavailable.", 503)
        interpreter = Path(registered["python_executable"])
        path_file = interpreter.parent / "python311._pth"
        if not path_file.is_file() or path_file.stat().st_size > 16 * 1024:
            raise NuhertzError("runtime_unavailable", "Update the MetaClaw runtime to enable the Nuhertz Python worker.", 503)
        import_roots = {line.strip().replace("\\", "/") for line in path_file.read_text(encoding="utf-8").splitlines()
                        if line.strip() and not line.strip().startswith("#")}
        if not {"../../python", "Lib/site-packages"} <= import_roots:
            raise NuhertzError("runtime_unavailable", "This installation uses the older isolated HFSS Python profile. Update the MetaClaw runtime to enable Nuhertz; its required package imports are unavailable.", 503)
        return (interpreter,
                registered["declared_versions"]["pyaedt"], "installer_registered_hfss_profile")
    # Developer checkouts use their already configured application interpreter.
    # This is server-owned context; no browser path, command, or override exists.
    if sys.version_info[:3] != (3, 11, 7) or struct.calcsize("P") != 8:
        raise NuhertzError("runtime_unavailable", "Nuhertz requires the configured 64-bit CPython 3.11.7 runtime.", 503)
    try:
        package = importlib.metadata.distribution("pyaedt")
    except importlib.metadata.PackageNotFoundError as exc:
        raise NuhertzError("runtime_unavailable", "PyAEDT is missing from the MetaClaw Python runtime.", 503) from exc
    if not Path(package.locate_file("ansys/aedt/core/filtersolutions.py")).is_file():
        raise NuhertzError("runtime_unavailable", "The installed PyAEDT package lacks FilterSolutions.", 503)
    return Path(sys.executable).resolve(), package.version, "current_application_python"


def _aedt_candidates():
    candidates = {}
    # Environment variables are Ansys installation registrations inherited by
    # the local runtime. Student/client-only products are outside this route.
    for name, value in os.environ.items():
        match = re.fullmatch(r"(ANSYSEM_ROOT|AWP_ROOT)(\d{2})([12])", name)
        if match and value and Path(value).is_absolute():
            root = Path(value)
            if match[1] == "AWP_ROOT":
                root /= "AnsysEM"
            version = f"20{match[2]}.{match[3]}"
            candidates[(version, str(root.resolve()))] = root.resolve()
    # Discover a newly installed R2 even when this long-lived process predates
    # the installer's environment update. Only known product layouts are read.
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    for base, tail in ((program_files / "AnsysEM", "Win64"),
                       (program_files / "ANSYS Inc", "AnsysEM")):
        if not base.is_dir():
            continue
        for entry in base.iterdir():
            match = re.fullmatch(r"v(\d{2})([12])", entry.name)
            if not match or not entry.is_dir():
                continue
            version = f"20{match[1]}.{match[2]}"
            for root in (entry / tail, entry / tail / "Win64"):
                if (root / "ansysedt.exe").is_file():
                    candidates[(version, str(root.resolve()))] = root.resolve()
    return sorted(((key[0], root) for key, root in candidates.items()),
                  key=lambda item: (_version(item[0]), str(item[1])), reverse=True)


def discover_runtime(design_kind="distributed"):
    kind = validate_kind(design_kind)
    if os.name != "nt":
        raise NuhertzError("platform_unavailable", "Nuhertz FilterSolutions requires a Windows runtime.", 503)
    minimum = MIN_VERSIONS[kind]
    candidates = _aedt_candidates()
    eligible = [(version, root) for version, root in candidates
                if _version(version) >= _version(minimum) and
                all((root / relative).is_file() and (root / relative).stat().st_size > 0 for relative in
                    ("ansysedt.exe", "nuhertz/filter_solutions.exe", "nuhertz/FilterSolutionsAPI.dll"))]
    if not eligible:
        installed = ", ".join(sorted({version for version, _ in candidates})) or "none discovered"
        raise NuhertzError("installation_unavailable",
                           f"Install AEDT {minimum} or later with Nuhertz FilterSolutions and FilterSolutionsAPI.dll "
                           f"for {kind} design. Discovered AEDT versions: {installed}. Downloading the installer alone is insufficient.", 503)
    python, package_version, source = _python_runtime()
    if package_version != REVIEWED_PYAEDT_VERSION:
        raise NuhertzError("runtime_unavailable",
                           f"This integration requires the reviewed PyAEDT {REVIEWED_PYAEDT_VERSION} runtime.", 503)
    version, root = eligible[0]
    return Runtime(python, root, version, package_version, source)


def capability_status(design_kind="distributed"):
    """Report discovery only; license availability is tested by a design request."""
    kind = validate_kind(design_kind)
    result = {"engine": ENGINE, "design_kind": kind, "available": False,
              "status": "unavailable", "aedt_version": None, "pyaedt_version": None,
              "minimum_aedt_version": MIN_VERSIONS[kind], "license_checked": False,
              "solver_execution_verified": False, "result_semantics_verified": False,
              "supported_filter_classes": ["band_pass"],
              "supported_filter_types": ["butterworth", "chebyshev_i"],
              "supported_orders": {"butterworth": list(range(2, 13)), "chebyshev_i": list(range(3, 12, 2))},
              "supported_topologies": ["ladder" if kind == "lumped" else "parallel_coupled"],
              "outputs": ["native_netlist", "ideal_response", "yaml"],
              "geometry_available": False}
    try:
        runtime = discover_runtime(kind)
        result.update(available=True, status="discovered", aedt_version=runtime.aedt_version,
                      pyaedt_version=runtime.pyaedt_version, python_source=runtime.python_source,
                      reason="Compatible Nuhertz installation discovered. A design request must still pass native initialization, licensing and synthesis.")
    except NuhertzError as exc:
        result.update(reason=str(exc), code=exc.code)
    except OSError:
        result.update(reason="Ansys installation files cannot be inspected by the local runtime.", code="installation_unavailable")
    return result
