"""Caller side of the geometry kernel.

`GeometryService().build(model, out_dir)` works from any interpreter.  When `usd_brep`
is importable here the kernel runs in-process; otherwise the request goes to
`python -m metaclaw_core.geometry.worker` in the geometry interpreter, found from
`METACLAW_GEOMETRY_PYTHON` or a sibling conda environment (`metaclawsim312`, `usdbrep312`).
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping

from .model import BrepModel

PYTHON_ENV = "METACLAW_GEOMETRY_PYTHON"
SIBLING_ENVIRONMENTS = ("metaclawsim312", "usdbrep312")
INSTALL_HINT = ("USD BRep needs CPython 3.12: `conda create -n metaclawsim312 python=3.12` then "
                "`pip install usd-brep numpy cadquery-ocp`, or set METACLAW_GEOMETRY_PYTHON")


class GeometryKernelUnavailable(RuntimeError):
    """No interpreter with `usd_brep` was found."""


class GeometryError(RuntimeError):
    """The kernel refused or failed the request."""


def kernel_in_process() -> bool:
    return importlib.util.find_spec("usd_brep") is not None


def geometry_python() -> Path | None:
    """Interpreter that has `usd_brep`, or None."""
    explicit = os.environ.get(PYTHON_ENV)
    if explicit:
        return Path(explicit) if Path(explicit).is_file() else None
    if kernel_in_process():
        return Path(sys.executable)
    here = Path(sys.executable).resolve()
    roots = [here.parent.parent, here.parent / "envs"]  # .../envs/<name>/python.exe, or a base install
    for root in roots:
        for name in SIBLING_ENVIRONMENTS:
            for candidate in (root / name / "python.exe", root / name / "bin" / "python"):
                if candidate.is_file() and _has_kernel(root / name):
                    return candidate
    return None


def _has_kernel(environment: Path) -> bool:
    """True when the environment folder holds an installed `usd_brep` package."""
    return any(environment.glob("Lib/site-packages/usd_brep/__init__.py")) or any(
        environment.glob("lib/python3*/site-packages/usd_brep/__init__.py"))


class BuiltGeometry:
    """Result of a build: manifest, files on disk and lazily loaded triangle meshes."""

    def __init__(self, out_dir: Path, manifest: dict, step: list | None = None) -> None:
        self.out_dir, self.manifest, self.step = Path(out_dir), manifest, step

    @property
    def parts(self) -> list[dict]:
        return self.manifest["parts"]

    @property
    def usd_path(self) -> Path:
        return self.out_dir / self.manifest["usd"]

    def meshes(self) -> list[tuple]:
        """[(points float64 [n,3], triangles int32 [m,3])] in part order (needs numpy)."""
        import numpy as np
        with np.load(str(self.out_dir / self.manifest["meshes"])) as data:
            return [(data[f"points_{p['index']}"], data[f"triangles_{p['index']}"]) for p in self.parts]

    @classmethod
    def load(cls, out_dir: Path) -> "BuiltGeometry":
        out_dir = Path(out_dir)
        step_file = out_dir / "step.json"
        return cls(out_dir, json.loads((out_dir / "manifest.json").read_text()),
                   json.loads(step_file.read_text()) if step_file.is_file() else None)


class GeometryService:
    def __init__(self, python: str | os.PathLike | None = None, timeout_s: float = 600.0) -> None:
        self._python = Path(python) if python else None
        self.timeout_s = timeout_s

    def available(self) -> bool:
        return (self._python or geometry_python()) is not None

    def _dispatch(self, request: dict) -> dict:
        out_dir = Path(request["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        if self._python is None and kernel_in_process():
            from .worker import handle
            try:
                return handle(request)
            except Exception as exc:
                raise GeometryError(f"{type(exc).__name__}: {exc}") from exc
        python = self._python or geometry_python()
        if python is None:
            raise GeometryKernelUnavailable(INSTALL_HINT)
        request_path, response_path = out_dir / "request.json", out_dir / "response.json"
        request_path.write_text(json.dumps(request))
        response_path.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in ("PXR_PLUGINPATH_NAME", "OMNISOLID_PLUGIN_PATH")}
        # `-m` resolves the package from the working directory, so the worker starts in the
        # folder that holds `metaclaw_core`; request and response paths are absolute.
        package_root = Path(__file__).resolve().parents[2]
        try:
            done = subprocess.run([str(python), "-m", "metaclaw_core.geometry.worker", str(request_path.resolve()),
                                   str(response_path.resolve())], capture_output=True, text=True, env=env,
                                  cwd=str(package_root), timeout=self.timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise GeometryError(f"geometry worker timed out after {self.timeout_s:g}s") from exc
        if not response_path.is_file():
            raise GeometryError(f"geometry worker exit {done.returncode}: {(done.stderr or done.stdout)[-800:]}")
        response = json.loads(response_path.read_text())
        if not response.get("ok"):
            raise GeometryError(response.get("error", "geometry worker failed"))
        return response

    def build(self, model: BrepModel | Mapping, out_dir: str | os.PathLike, *, chord_mm: float = 0.01,
              angle_deg: float = 10.0, step: bool = False, step_tools: str | None = None,
              step_volume_tolerance: float = 1e-6) -> BuiltGeometry:
        """Build the model: USD, meshes and manifest; with `step=True` one checked STEP file per part."""
        data = model.to_dict() if isinstance(model, BrepModel) else dict(model)
        BrepModel.from_dict(data)  # validate before starting a process
        request = {"schema": "metaclaw.brep-request/1", "out_dir": str(Path(out_dir).resolve()), "model": data,
                   "tessellation": {"chord_mm": chord_mm, "angle_deg": angle_deg},
                   "step": {"tools_dir": step_tools, "volume_tolerance": step_volume_tolerance} if step else None}
        response = self._dispatch(request)
        return BuiltGeometry(Path(out_dir), response["manifest"], response.get("step"))

    def import_step(self, step_path: str | os.PathLike, out_dir: str | os.PathLike, *, role: str = "conductor",
                    material: str = "pec", chord_mm: float = 0.01, angle_deg: float = 10.0,
                    step_tools: str | None = None) -> BuiltGeometry:
        """Read a STEP file into BRep solids and tessellate them."""
        request = {"schema": "metaclaw.brep-request/1", "out_dir": str(Path(out_dir).resolve()),
                   "import_step": {"path": str(Path(step_path).resolve()), "role": role, "material": material},
                   "tessellation": {"chord_mm": chord_mm, "angle_deg": angle_deg},
                   "step": {"tools_dir": step_tools}}
        return BuiltGeometry(Path(out_dir), self._dispatch(request)["manifest"])
