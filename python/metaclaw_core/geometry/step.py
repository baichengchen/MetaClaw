"""STEP out and in for USD BRep solids, through NVIDIA's OpenCASCADE converters.

USD BRep has no STEP.  The path is

    out:  BRep -> USD -> usd_to_occt -> OpenCASCADE .brep -> OpenCASCADE -> STEP
    in:   STEP -> OpenCASCADE -> .brep -> occt_to_usd -> USD -> BRep

and every outbound file is checked after OpenCASCADE re-reads it: it must pass
`BRepCheck_Analyzer`, keep the face count, and agree with the kernel's volume within
`volume_tolerance`.  The converter's `.brep` is not valid OpenCASCADE geometry until it
has been written to STEP and read back, so the raw `.brep` is never handed on and
OpenCASCADE's general healer is never applied (it damaged two of three test solids).

Runs in the geometry interpreter (needs `usd_brep` and `OCP`).  The converter
executables come from a source build of usd-brep; see `scripts/build_usd_brep_converters.py`.
"""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

TOOLS_ENV = "METACLAW_USD_BREP_TOOLS"
DEFAULT_VOLUME_TOLERANCE = 1e-6


class StepError(RuntimeError):
    """A STEP conversion failed or did not pass its check."""


def tools_directory(explicit: str | os.PathLike | None = None) -> Path:
    """Folder holding usd_to_occt.exe, occt_to_usd.exe, their DLLs and omniSolid/resources."""
    candidates = [explicit, os.environ.get(TOOLS_ENV),
                  Path(__file__).resolve().parents[3] / ".metaclaw" / "tools" / "usd-brep"]
    for candidate in candidates:
        if candidate and (Path(candidate) / "usd_to_occt.exe").is_file():
            return Path(candidate).resolve()
    raise StepError(
        "USD BRep OpenCASCADE converters not found; build them with "
        f"`python scripts/build_usd_brep_converters.py` or set {TOOLS_ENV}")


def _run_tool(tools: Path, name: str, arguments: list, *, timeout_s: float = 120.0) -> str:
    from .kernel import clean_child_environment
    env = clean_child_environment()
    env["OMNISOLID_PLUGIN_PATH"] = str(tools / "omniSolid" / "resources")
    env["PATH"] = os.pathsep.join([str(tools), env.get("PATH", "")])
    try:
        done = subprocess.run([str(tools / name), *map(str, arguments)], capture_output=True, text=True,
                              env=env, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise StepError(f"{name} timed out after {timeout_s:g}s") from exc
    if done.returncode != 0:
        raise StepError(f"{name} exit {done.returncode}: {(done.stdout + done.stderr).strip()[-400:]}")
    return done.stdout


def _occ_summary(shape) -> dict:
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    def count(kind):
        explorer, total = TopExp_Explorer(shape, kind), 0
        while explorer.More():
            total += 1
            explorer.Next()
        return total

    props = GProp_GProps()
    # Adaptive integration: OpenCASCADE's default accuracy is off by up to 9e-4 on these
    # faces, while 1e-9 reproduces the kernel's volume to better than 1e-12.
    BRepGProp.VolumeProperties_s(shape, props, 1e-9, False, False)
    return {"solids": count(TopAbs_SOLID), "faces": count(TopAbs_FACE), "volume_mm3": props.Mass(),
            "valid": bool(BRepCheck_Analyzer(shape).IsValid())}


def _read_brep(path: Path):
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape
    shape = TopoDS_Shape()
    if not BRepTools.Read_s(shape, str(path), BRep_Builder()):
        raise StepError(f"OpenCASCADE could not read {path}")
    return shape


def _write_step(shape, path: Path) -> None:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise StepError(f"STEP write failed: {path}")


def read_step_shape(path: Path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise StepError(f"STEP read failed: {path}")
    reader.TransferRoots()
    return reader.OneShape()


def export_part_step(brep, part: dict, out_dir: Path, tools: Path,
                     volume_tolerance: float = DEFAULT_VOLUME_TOLERANCE) -> dict:
    """Write `<id>.step` for one solid and return its checked record."""
    import usd_brep as sm

    part_id = part["id"]
    kernel_vol = part["volume_mm3"]
    if not math.isfinite(kernel_vol) or kernel_vol <= 0.0:
        raise StepError(f"{part_id}: kernel volume must be finite and positive, got {kernel_vol!r}")
    if not math.isfinite(volume_tolerance) or volume_tolerance < 0.0:
        raise StepError(f"{part_id}: volume tolerance must be finite and nonnegative, got {volume_tolerance!r}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_path = out_dir / f"{part_id}.step"
    with TemporaryDirectory(prefix="_step-", dir=out_dir) as scratch:
        work = Path(scratch)
        usd, brep_file = work / f"{part_id}.usda", work / f"{part_id}.brep"
        staged_step = work / step_path.name
        sm.usd.export_brep(brep.copy(), str(usd))
        _run_tool(tools, "usd_to_occt.exe", ["-q", usd, brep_file])
        _write_step(_read_brep(brep_file), staged_step)
        seen = _occ_summary(read_step_shape(staged_step))
        step_vol = seen["volume_mm3"]
        if not math.isfinite(step_vol) or step_vol <= 0.0:
            raise StepError(f"{part_id}: OpenCASCADE volume must be finite and positive, got {step_vol!r}")
        deviation = (step_vol - kernel_vol) / kernel_vol
        problems = []
        if not seen["valid"]:
            problems.append("BRepCheck_Analyzer reports an invalid shape")
        if seen["faces"] != part["faces"]:
            problems.append(f"face count {part['faces']} -> {seen['faces']}")
        if seen["solids"] < 1:
            problems.append("no solid in the STEP file")
        if abs(deviation) > volume_tolerance:
            problems.append(f"volume deviates by {deviation:+.3e}")
        if problems:
            raise StepError(f"part {part_id}: STEP check failed: {'; '.join(problems)}")
        record = {"id": part_id, "step": step_path.name, "role": part["role"], "material": part["material"],
                  "kernel_faces": part["faces"], "kernel_volume_mm3": kernel_vol,
                  "opencascade": seen, "volume_relative_deviation": deviation,
                  "volume_tolerance": volume_tolerance}
        staged_step.replace(step_path)
    return record


def import_step(step_path: Path, out_dir: Path, tools: Path) -> Path:
    """STEP -> `<out_dir>/imported.usda` (one or more BrepArray solids).  Returns the USD path."""
    from OCP.BRepTools import BRepTools
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    brep_file, usd = out_dir / "imported.brep", out_dir / "imported.usda"
    for stale in (brep_file, usd):
        if stale.exists():
            stale.unlink()
    shape = read_step_shape(Path(step_path))
    if not _occ_summary(shape)["valid"]:
        raise StepError(f"{step_path}: OpenCASCADE reports an invalid shape")
    BRepTools.Write_s(shape, str(brep_file))
    _run_tool(tools, "occt_to_usd.exe", [brep_file, usd])
    return usd
