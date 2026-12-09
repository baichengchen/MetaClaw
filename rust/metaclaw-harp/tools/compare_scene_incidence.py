"""CPU-only original incidence oracle for scene_incidence readbacks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from metaclaw_solvers import workspace_geometry as original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--rust-output", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    rust = json.loads((args.rust_output / "RESULT.json").read_text(encoding="utf-8"))
    scene = request["scene"]
    lowered = original.lower_scene(scene, enforce_worker_limits=False,
                                   port_convention="positive_to_negative")
    axes = lowered["axes_m"]
    conductors = {m["id"]: [list(e) for e in sorted(original.box_edges(axes, m["bounds_m"]))]
                  for m in scene["conductors"]}
    terminal_edges = [{i: conductors[i] for i in scene["ports"][0][side]}
                      for side in ("positive_conductor_ids", "negative_conductor_ids")]
    terminal_nodes = []
    for terminal in terminal_edges:
        nodes = set()
        for edges in terminal.values():
            for edge in edges:
                a = tuple(edge[1:])
                b = list(a)
                b[edge[0]] += 1
                nodes.update((a, tuple(b)))
        terminal_nodes.append([list(n) for n in sorted(nodes)])
    expected = {key: lowered[key] for key in
                ("design_edges", "fixed_pec_edges", "elements", "protected_conductor_ids")}
    expected.update(conductor_edges=conductors, terminal_edges=terminal_edges,
                    terminal_nodes=terminal_nodes, source_edges=lowered["port"]["source_edges"])
    checks = {key: rust[key] == value for key, value in expected.items()}
    masks = []
    for row in rust["masks"]:
        ids = row["conductor_ids"]
        try:
            mask = original.candidate_mask(lowered, {"id": "catalogue-oracle", "conductor_ids": ids})
            result = {"conductor_ids": ids, "admitted": True, "mask": mask}
        except ValueError as exc:
            result = {"conductor_ids": ids, "admitted": False, "error": str(exc)}
        result["passed"] = (row["admitted"] == result["admitted"]
                            and (not result["admitted"] or row["mask"] == result["mask"]))
        masks.append(result)
    passed = all(checks.values()) and all(row["passed"] for row in masks)
    receipt = {"status": "pass" if passed else "fail", "scope": "CPU incidence and candidate admission only",
               "request": str(args.request), "rust_output": str(args.rust_output),
               "checks_exact": checks, "masks": masks, "design_edges": len(expected["design_edges"]),
               "fixed_edges": len(expected["fixed_pec_edges"]), "conductors": len(conductors),
               "native_dispatches": 0, "limitations": "Not catalogue enumeration, solver execution or physical qualification"}
    (args.out / "original_incidence.json").write_text(json.dumps(expected, indent=2)+"\n", encoding="utf-8")
    (args.out / "RESULT.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    shutil.copyfile(original.__file__, args.out / "workspace_geometry.py")
    print(json.dumps({"status": receipt["status"], "checks_exact": checks,
                      "candidate_cases": len(masks), "output": str(args.out)}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
