"""``python -m metaclaw_hfss inspect|diagnose|repair|create|set-var``. Nothing here starts AEDT.

Exit codes: 0 success, 1 the project still has errors, 2 the request failed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .adapter import HfssAdapter
from .aedt_doc import AedtDocument
from .create import cavity_filter_scene, emit_pyaedt_script, patch_antenna_scene, unit_cell_scene
from .diagnose import diagnose_project
from .repair import apply_text_repairs

_SCENES = {"patch": patch_antenna_scene, "cavity": cavity_filter_scene, "unitcell": unit_cell_scene}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m metaclaw_hfss", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, text: str) -> argparse.ArgumentParser:
        command = sub.add_parser(name, help=text)
        command.add_argument("--json", action="store_true", help="print one JSON object")
        return command

    inspect = add("inspect", "list designs, variables, materials, objects, boundaries, ports, setups and sweeps")
    inspect.add_argument("project")

    diagnose = add("diagnose", "report structural problems without opening AEDT")
    diagnose.add_argument("project")
    diagnose.add_argument("--stl", action="append", default=[], help="STL file to check against the facet budget")

    repair = add("repair", "apply deterministic text repairs to a copy")
    repair.add_argument("project")
    repair.add_argument("--output", required=True, help="path of the repaired .aedt (the source is not changed)")
    repair.add_argument("--freq-ghz", type=float, help="adaptive frequency for a missing setup")
    repair.add_argument("--force", action="store_true", help="replace an existing output file")

    create = add("create", "create a parametric project from a template or a scene file")
    create.add_argument("kind", choices=[*_SCENES, "scene"])
    create.add_argument("--output", required=True)
    create.add_argument("--freq-ghz", type=float)
    create.add_argument("--spec", help="scene JSON file (kind 'scene'), or template parameters as JSON")
    create.add_argument("--emit-script", help="also write a PyAEDT build script to this path")
    create.add_argument("--force", action="store_true")

    set_var = add("set-var", "set or add a design variable in a copy")
    set_var.add_argument("project")
    set_var.add_argument("name")
    set_var.add_argument("value")
    set_var.add_argument("--design")
    set_var.add_argument("--output", required=True)
    set_var.add_argument("--add", action="store_true", help="create the variable if it does not exist")
    set_var.add_argument("--force", action="store_true")
    return parser


def _text_inspect(info: dict[str, Any]) -> str:
    lines = [f"project: {info['project_name']}  AEDT {info['aedt_version']}",
             f"materials: {', '.join(m['name'] for m in info['materials']) or '-'}"]
    for design in info["designs"]:
        lines.append(f"design {design['name']} [{design['solution_type'] or design['solution_type_raw']}]")
        lines.append(f"  variables: {len(design['variables'])}  objects: {len(design['objects'])}")
        for obj in design["objects"]:
            lines.append(f"    {obj['name']}: {obj['material']} {'model' if obj['model'] else 'non-model'}"
                         f" solve_inside={obj['solve_inside']}")
        for bound in design["boundaries"] + design["excitations"]:
            lines.append(f"  {'port' if bound['excitation'] else 'boundary'} {bound['name']}: {bound['type']}")
        for setup in design["setups"]:
            lines.append(f"  setup {setup['name']}: {setup['frequency']} passes={setup['max_passes']}")
            for sweep in setup["sweeps"]:
                lines.append(f"    sweep {sweep['name']}: {sweep['start']}..{sweep['stop']} {sweep['type']}")
    return "\n".join(lines)


def _run(args: argparse.Namespace) -> tuple[int, dict[str, Any], str]:
    if args.command == "inspect":
        info = AedtDocument.load(args.project).inspect()
        return 0, info, _text_inspect(info)
    if args.command == "diagnose":
        report = diagnose_project(args.project, stl_paths=args.stl or None)
        text = "\n".join(f"{i.severity.upper():7} {i.code}: {i.message}" for i in report.issues) or "no issues"
        return (0 if report.ok else 1), report.to_dict(), text
    if args.command == "repair":
        source, output = Path(args.project), Path(args.output)
        if source.resolve() == output.resolve():
            raise ValueError("--output must differ from the source project")
        doc = AedtDocument.load(source)
        receipt = apply_text_repairs(doc, default_freq_ghz=args.freq_ghz)
        doc.save(output, overwrite=args.force)
        payload = {"output": str(output), **receipt.to_dict()}
        text = "\n".join([f"applied: {a['description']}" for a in receipt.applied]
                         + [f"needs AEDT: {i['code']}: {i['message']}" for i in receipt.requires_aedt_engine]
                         + [f"needs input: {i['code']}: {i['message']}" for i in receipt.requires_input]
                         + [f"errors {receipt.errors_before} -> {receipt.errors_after}; wrote {output}"])
        return (0 if receipt.errors_after == 0 else 1), payload, text
    if args.command == "create":
        parameters = json.loads(Path(args.spec).read_text(encoding="utf-8")) if args.spec else {}
        if args.kind == "scene":
            if not args.spec:
                raise ValueError("create scene needs --spec")
            scene = parameters
        else:
            if args.freq_ghz is not None:
                parameters["freq_ghz"] = args.freq_ghz
            scene = _SCENES[args.kind](**parameters)
        doc = HfssAdapter.create("scene", args.output, overwrite=args.force, scene=scene)
        payload = {"output": str(args.output), "design": doc.design_names()[0],
                   "diagnosis": diagnose_project(doc).to_dict()["counts"], "evidence_level": "structural"}
        if args.emit_script:
            script = Path(args.emit_script)
            if script.exists() and not args.force:
                raise ValueError(f"{script} exists; pass --force to replace it")
            script.write_text(emit_pyaedt_script(scene, Path(args.output).resolve()), encoding="utf-8")
            payload["script"] = str(script)
        return 0, payload, f"wrote {args.output} (structural evidence only; not opened in AEDT)"
    if args.command == "set-var":
        doc = AedtDocument.load(args.project)
        names = {v["name"] for v in doc.variables(args.design)} | {v["name"] for v in doc.project_variables()}
        if args.name in names:
            doc.set_variable(args.design, args.name, args.value)
            action = "updated"
        elif args.add:
            doc.add_variable(args.design, args.name, args.value)
            action = "added"
        else:
            raise ValueError(f"variable {args.name!r} is not defined; pass --add to create it")
        doc.save(args.output, overwrite=args.force)
        payload = {"output": str(args.output), "variable": args.name, "value": args.value, "action": action}
        return 0, payload, f"{action} {args.name}={args.value}; wrote {args.output}"
    raise ValueError(f"unknown command {args.command!r}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        code, payload, text = _run(args)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        if args.json:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2, default=str) if args.json else text)
    return code
