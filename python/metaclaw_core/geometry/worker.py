"""Geometry worker: `python -m metaclaw_core.geometry.worker REQUEST.json RESPONSE.json`.

Runs in the interpreter that has `usd_brep`.  Request (`metaclaw.brep-request/1`):

    {"schema": "metaclaw.brep-request/1", "out_dir": "...",
     "model": {...metaclaw.brep-model/1...}            # build this model, or
     "import_step": {"path": "...", "role": "...", "material": "..."},   # read a STEP file
     "tessellation": {"chord_mm": 0.01, "angle_deg": 10.0},
     "step": {"tools_dir": null, "volume_tolerance": 1e-6} | null}

The response repeats the manifest and adds `"step"` records when STEP was requested.
A failure writes `{"ok": false, "error": "..."}` and exits 1.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

REQUEST_SCHEMA = "metaclaw.brep-request/1"


def handle(request: dict) -> dict:
    from . import kernel
    from .model import BrepModel

    if request.get("schema") != REQUEST_SCHEMA:
        raise ValueError(f"expected a {REQUEST_SCHEMA} request")
    out_dir = Path(request["out_dir"])
    tessellation = request.get("tessellation") or {}
    chord = float(tessellation.get("chord_mm", 0.01))
    angle = float(tessellation.get("angle_deg", 10.0))
    step_request = request.get("step")

    if request.get("import_step"):
        from . import step
        source = request["import_step"]
        tools = step.tools_directory((step_request or {}).get("tools_dir"))
        usd = step.import_step(Path(source["path"]), out_dir, tools)
        breps = kernel.read_usd_parts(usd)
        counts = kernel.write_meshes(breps, out_dir / "meshes.npz", chord, angle)
        stem = Path(source["path"]).stem
        parts = [{"index": i, "prim_path": None, "id": f"{stem}_{i}" if len(breps) > 1 else stem,
                  "role": source.get("role", "conductor"), "material": source.get("material", "pec"),
                  "triangles": counts[i], **kernel.measure(b)} for i, b in enumerate(breps)]
        manifest = {"schema": kernel.MANIFEST_SCHEMA, "name": stem, "units": "mm", "kernel": "usd-brep",
                    "kernel_version": kernel._kernel_version(), "usd": usd.name, "meshes": "meshes.npz",
                    "tessellation": {"chord_mm": chord, "angle_deg": angle},
                    "materials": {}, "parts": parts, "source_step": str(source["path"])}
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
        return {"ok": True, "manifest": manifest}

    model = BrepModel.from_dict(request["model"])
    breps = kernel.build_model(model)
    manifest = kernel.run_build(model, out_dir, chord_mm=chord, angle_deg=angle, breps=breps)
    response = {"ok": True, "manifest": manifest}
    if step_request is not None:
        from . import step
        tools = step.tools_directory(step_request.get("tools_dir"))
        tolerance = float(step_request.get("volume_tolerance", step.DEFAULT_VOLUME_TOLERANCE))
        response["step"] = [step.export_part_step(brep, part, out_dir, tools, tolerance)
                            for brep, part in zip(breps, manifest["parts"])]
        (out_dir / "step.json").write_text(json.dumps(response["step"], indent=1))
    return response


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m metaclaw_core.geometry.worker REQUEST.json RESPONSE.json", file=sys.stderr)
        return 2
    try:
        response = handle(json.loads(Path(argv[0]).read_text()))
        code = 0
    except Exception as exc:  # reported to the caller verbatim
        response = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]}
        code = 1
    Path(argv[1]).write_text(json.dumps(response, indent=1))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
