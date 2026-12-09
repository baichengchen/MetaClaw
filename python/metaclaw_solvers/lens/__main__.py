"""CLI for the same authoritative scene/evaluator used by Lens Studio."""
import argparse
from pathlib import Path
import uuid
from metaclaw_core import yaml_io
from metaclaw_core.lens_contract import default_scene, distant_focus_scene, validate_scene
from .worker import run, stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--defaults", action="store_true", help="Write an editable YAML scene without a solver run")
    parser.add_argument("--solver", choices=["analytical", "pngf", "hybrid"], default="analytical")
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--distant-focus", action="store_true", help="Use the explicit distant-focus demonstration protocol; with --defaults writes its additive preset")
    parser.add_argument("--search-mode", choices=["ga", "ado"], default="ga",
                        help="Inverse-design strategy; ADO uses the runtime's existing local model selection")
    args = parser.parse_args()
    if args.defaults:
        yaml_io.write_yaml(args.out, distant_focus_scene() if args.distant_focus else default_scene())
        return 0
    if not args.scene:
        parser.error("--scene is required unless --defaults is selected")
    if args.distant_focus and (args.optimize or args.solver != "analytical"):
        parser.error("--distant-focus is a deterministic analytical protocol, separate from inverse search/native validation")
    args.out.mkdir(parents=True, exist_ok=False)
    scene = validate_scene(yaml_io.read_yaml(args.scene, max_bytes=2*1024*1024))
    request = {"scene": scene, "solver": args.solver,
        "action": "distant_focus" if args.distant_focus else "optimize" if args.optimize else "evaluate", "search_mode": args.search_mode,
        "run_id": uuid.uuid4().hex[:12], "created_at": stamp()}
    if args.optimize and args.search_mode == "ado":
        from simulation.lens_service import LensService
        request["model_selection"] = LensService.model_selection()
    yaml_io.write_yaml(args.out / "request.yaml", request)
    result = run(args.out)
    print(f"Run {result['run_id']}: {result['fidelity']}; outputs {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
