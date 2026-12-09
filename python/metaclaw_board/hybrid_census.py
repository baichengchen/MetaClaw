"""CPU-only, source-local census for the hybrid PCB route."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from . import geom, harp_cost, harp_input, hybrid_plan, region
from .board import Board
from .checks import design_rules
from .solvers import harp

RF = "RF signal"
GROUND = "ground"
SUPPLY = "supply"
CONTROL = "control"
REASONS = (
    "ground", "port_count", "signal_layers", "unrouted", "no_reference",
    "port_raster", "raster_topology", "substrate_bounds", "unsupported_stack",
    "request_refused", "no_uniform_run", "mesh_refused", "removed_length", "cell_steps",
)
RF_NAME = re.compile(r"(?:^|[/_.-])(?:RF[A-Z0-9]*|ANT(?:ENNA)?[0-9]*|WILK[A-Z0-9]*)(?:$|[/_.+-])")
GROUND_NAME = re.compile(r"^(?:[ADPRS]?GND|GROUND|VSS)(?:$|[_0-9])")
SUPPLY_NAME = re.compile(r"^(?:V(?:DD|CC|BUS|BAT|IN|OUT|DDA|REF|REG)|[0-9]+V[0-9]*|POWER|SUPPLY|VIN|PWR)")
MEASURED_COST = 1.71e12
CALIBRATION_TOLERANCE = .20


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def classify(name, declared="Default", named_rf=()):
    """Use explicit PCB net classes and the final component of hierarchical names."""
    leaf = name.rsplit("/", 1)[-1].upper()
    cls = declared.upper()
    if GROUND_NAME.match(leaf) or cls in {"GND", "GROUND"}:
        return GROUND
    if name in named_rf or re.fullmatch(r"RF(?:$|[_ -].*|C)", cls) or RF_NAME.search(leaf):
        return RF
    if SUPPLY_NAME.match(leaf) or re.match(r"^(?:PWR|POWER|SUPPLY)(?:$|[_ -])", cls):
        return SUPPLY
    return CONTROL


def _board_rows(board, specification):
    project = specification.get("project")
    rules = design_rules(board.path, project_data=read_json(project) if project else None,
                         project_name=Path(project).name if project else None)
    named_rf = set(specification.get("rf_nets", ()))
    layers, parts = defaultdict(set), defaultdict(set)
    routed = {track.net for track in board.tracks} | {fill.net for fill in board.fills}
    order = dict.fromkeys(board._nets.values())
    for footprint in board.footprints:
        for pad in footprint.pads:
            order.setdefault(pad.net)
            layers[pad.net].update(pad.layers)
            if pad.layers:
                parts[pad.net].add(footprint.ref or footprint.uuid)
    for item in (*board.tracks, *board.fills):
        order.setdefault(item.net)
        layers[item.net].add(item.layer)
    for via in board.vias:
        order.setdefault(via.net)
        layers[via.net].update(geom.via_layers(board, via))
    return [{"net": name, "class": classify(name, rules.net_class(name), named_rf),
             "declared_class": rules.net_class(name), "port_count": len(parts[name]),
             "layers": [layer for layer in board.copper_layers if layer in layers[name]],
             "drawn_route": name in routed}
            for name in order if name]


def _read_board(specification):
    path = Path(specification["path"])
    if path.suffix.lower() == ".json":
        request = read_json(path)
        if request.get("schema") != "metaclaw.layout-em-request/1":
            raise ValueError("Board JSON must be a native layout-em request with one explicit net selection.")
        source = request["input"]
        name = specification.get("net", source["project_id"])
        row = {"net": name, "class": classify(name, named_rf=specification.get("rf_nets", ())),
               "declared_class": None, "port_count": len(source["ports"]),
               "layers": ["signal"], "drawn_route": True}
        return [row], request
    if path.suffix.lower() != ".kicad_pcb":
        raise ValueError("Unsupported board path. Expected .kicad_pcb or layout-em request JSON.")
    return _board_rows(Board(path), specification), None


def _refuse(row, code, detail=None):
    return {**row, "qualifies": False, "reason": code, "detail": detail}


def _screen(row):
    if row["class"] == GROUND:
        return "ground"
    if row["port_count"] != 2:
        return "port_count"
    if len(row["layers"]) != 1:
        return "signal_layers"
    if not row["drawn_route"]:
        return "unrouted"


def _map_request(board, name, template):
    cut = region.extract(board, name)
    if len(cut.sig_layers) != 1 or any(barrel["net"] == name for barrel in cut.barrels):
        return None, "signal_layers"
    if not cut.ref_of.get(cut.sig_layers[0], {}).get("layer"):
        return None, "no_reference"
    with TemporaryDirectory(prefix="net-", dir=template["scratch"]) as root:
        folder = Path(root)
        settings = template["settings"]
        harp.prepare(board, cut, template["frequencies_hz"], folder,
                     {"orthogonal_only": True}, settings)
        request = harp_input.map_job(read_json(folder / "job.json"),
                                     read_json(folder / "layers_ortho.json"),
                                     read_json(folder / "ports.json"), settings)
    return request, None


def _mapping_refusal(message):
    text = message.lower()
    if "port raster conflict" in text or "aperture" in text:
        return "port_raster"
    if "raster" in text and any(word in text for word in ("topology", "islands", "separation")):
        return "raster_topology"
    if "outside" in text and ("substrate" in text or "bounds" in text):
        return "substrate_bounds"
    if "with reference" in text or "reference layer" in text or "coverage" in text:
        return "no_reference"
    if "changes layers" in text:
        return "signal_layers"
    if any(word in text for word in ("layer", "height", "stackup", "dielectric")):
        return "unsupported_stack"
    return "request_refused"


def _probes(plan, box):
    result = [[], []]
    ports = {p["id"]: p for p in box["request"]["input"]["ports"]}
    for cut in plan["cuts"]:
        if cut["box"] == box["id"]:
            axis = 0 if cut["axis"] == "x" else 1
            center = cut["plane_at_mm"][axis]
            spacing = ports[cut["port"]]["line_mode"]["probe_spacing_mm"]
            result[axis].extend((center - spacing, center, center + spacing))
    return result


def _cost(request, duration, probes=((), ())):
    source = deepcopy(request["input"])
    settings = source["settings"]
    settings.update(device="cpu", duration_ns=duration)
    # Zero means automatic in retained worker requests. Use the estimator's
    # admitted host ceiling for arithmetic; the mesh is independent of memory.
    if settings.get("memory_limit_mb") == 0:
        settings["memory_limit_mb"] = harp_cost.MAX_MEMORY_MB
    value = harp_cost.estimate(source, strict=False, probe_planes=probes)
    return {"duration_ns": duration, "cell_steps": value["cell_steps"],
            "frequency_groups": value["frequency_groups"], "levels": [
                {key: row[key] for key in ("name", "cells", "cells_xyz", "time_steps")}
                for row in value["grids"]], "violations": value["violations"]}


def _ring_key(points):
    def rotate(sequence):
        i = sequence.index(min(sequence))
        return sequence[i:] + sequence[:i]
    return min(rotate(points), rotate(tuple(reversed(points))))


def _box_key(request):
    """Canonicalize the substrate, all copper, holes, vias and port declarations."""
    source = request["input"]
    substrate = source["substrate"]
    x0, x1, y0, y1 = substrate["bounds_mm"]
    orientations = []
    for swap in (False, True):
        order = (1, 0) if swap else (0, 1)
        spans = (y1 - y0, x1 - x0) if swap else (x1 - x0, y1 - y0)
        for flip_x in (False, True):
            for flip_y in (False, True):
                def transform(point):
                    relative = (point[0] - x0, point[1] - y0)
                    return tuple(round(spans[i] - relative[axis] if flip else relative[axis], 9)
                                 for i, (axis, flip) in enumerate(zip(order, (flip_x, flip_y))))

                def ring(points):
                    return _ring_key(tuple(transform(point) for point in points))

                copper = tuple(sorted((row["layer"], ring(row["points_mm"]),
                                       tuple(sorted(ring(h) for h in row["holes_mm"])))
                                      for row in source["polygons"]))
                vias = tuple(sorted((transform(v["at_mm"]), v["size_mm"]) for v in source["vias"]))
                ports = tuple(sorted((transform(p["at_mm"]), (p["axis"] == "y") ^ swap, p["width_mm"],
                                      p["kind"], p["reference_ohms"],
                                      tuple(sorted(p.get("line_mode", {}).items()))) for p in source["ports"]))
                orientations.append((tuple(round(span, 9) for span in spans), copper, vias, ports))
    stack = tuple((field, substrate[field]) for field in ("thickness_mm", "epsilon_r", "loss_tangent"))
    return (source["conductor_model"], stack, min(orientations))


def _measure(request, plan):
    full = _cost(request, .6)
    rows, groups = [], {}
    for box in plan["boxes"] if plan["runs"] else []:
        cuts = [cut for cut in plan["cuts"] if cut["box"] == box["id"]]
        bounds = box["request"]["input"]["substrate"]["bounds_mm"]
        axes = {0 if cut["axis"] == "x" else 2 for cut in cuts}
        record = {"id": box["id"], "length_mm": sum(bounds[i + 1] - bounds[i] for i in sorted(axes)),
                  "axis_lengths_mm": {"x" if i == 0 else "y": bounds[i + 1] - bounds[i] for i in sorted(axes)}}
        probes = _probes(plan, box)
        record.update(short=_cost(box["request"], .6, probes), long=_cost(box["request"], 2.4, probes))
        key = _box_key(box["request"])
        if key in groups:
            origin = groups[key]
            record["identical_to"] = origin["id"]
            for horizon in ("short", "long"):
                origin["charged"][horizon] = max(origin["charged"][horizon], record[horizon]["cell_steps"])
        else:
            record["identical_to"] = None
            record["charged"] = {horizon: record[horizon]["cell_steps"] for horizon in ("short", "long")}
            groups[key] = record
        rows.append(record)
    substrate = request["input"]["substrate"]
    runs = [{**{key: run[key] for key in ("id", "axis", "length_mm", "width_mm")},
             "launch_gap_mm": run["length_mm"] - 2 * run["d_mm"],
             "cross_section_key": {"model": "orthogonal-planar-pec", "width_mm": round(run["width_mm"], 9),
                                   "height_mm": substrate["thickness_mm"], "epsilon_r": substrate["epsilon_r"],
                                   "loss_tangent": substrate["loss_tangent"]}}
            for run in plan["runs"]]
    totals = {horizon: sum(row["charged"][horizon] for row in groups.values()) for horizon in ("short", "long")}
    return {
        "runs": runs, "boxes": rows, "unique_boxes": len(groups),
        "removed_run_length_mm": sum(run["length_mm"] for run in runs),
        "total_box_length_mm": sum(row["length_mm"] for row in rows), "full": full,
        "box_cell_steps_0_6_ns": totals["short"] if runs else None,
        "box_cell_steps_2_4_ns": totals["long"] if runs else None,
        "ratio_0_6_ns": totals["short"] / full["cell_steps"] if runs else None,
        "ratio_2_4_ns": totals["long"] / full["cell_steps"] if runs else None,
    }


def evaluate(row, request):
    try:
        plan = hybrid_plan.split(request)
    except ValueError as exc:
        return _refuse(row, _mapping_refusal(str(exc)), str(exc))
    try:
        row = {**row, **_measure(request, plan)}
    except ValueError as exc:
        return _refuse(row, "mesh_refused", str(exc))
    if not plan["runs"]:
        return _refuse({**row, "planner_reasons": plan["reasons"]}, "no_uniform_run",
                       "No corridor met the width, reference coverage, and cut clearance rules.")
    if row["removed_run_length_mm"] < 3 * row["total_box_length_mm"]:
        return _refuse(row, "removed_length")
    if row["ratio_0_6_ns"] > .5:
        return _refuse(row, "cell_steps")
    return {**row, "qualifies": True, "reason": None, "detail": None}


_BOARD_CACHE = {}


def _evaluate_kicad(path, row, template):
    if path not in _BOARD_CACHE:
        _BOARD_CACHE[path] = Board(path)
    try:
        request, refusal = _map_request(_BOARD_CACHE[path], row["net"], template)
    except (ValueError, KeyError, TypeError) as exc:
        return _refuse(row, _mapping_refusal(str(exc)), str(exc))
    if refusal:
        return _refuse(row, refusal)
    return evaluate(row, request)


def calibration(full_paths, plan_path, box_paths):
    plan = read_json(plan_path)
    results = []
    for label, paths, probes in [
        ("full", full_paths, ((), ())),
        *((box["id"], [path], _probes(plan, box))
          for box, path in zip(plan["boxes"], box_paths, strict=True)),
    ]:
        records = []
        for path in paths:
            request = read_json(path)
            duration = request["input"]["settings"]["duration_ns"]
            records.append({"path": str(path), **_cost(request, duration, probes)})
        predicted = sum(record["cell_steps"] for record in records)
        relative_error = abs(predicted / MEASURED_COST - 1)
        results.append({"case": label, "records": records, "predicted_cell_steps": predicted,
                        "measured_cell_steps": MEASURED_COST, "relative_error": relative_error,
                        "passed": relative_error <= CALIBRATION_TOLERANCE})
    return {"passed": all(row["passed"] for row in results), "rows": results}


def _write(path, body):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(body, encoding="utf-8", newline="\n")
    pending.replace(path)


def _save_board(out, board):
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "census.json", json.dumps(board, indent=2, allow_nan=False) + "\n")
    lines = [f"# {board['id']} census", "", f"Source {board['path']}", ""]
    if board.get("error"):
        lines.append(f"Unreadable board. {board['error']}")
    else:
        lines += ["Ratios use the full job at 0.6 ns in both columns. Base cell and step details are listed per box below.", "",
                  "| Net | Class | Ports | Layers | Removed mm | Box mm | 0.6 ns ratio | 2.4 ns ratio | Verdict |",
                  "|---|---|---:|---|---:|---:|---:|---:|---|"]
        for row in board["nets"]:
            numbers = [f"{row[k]:.6g}" if row.get(k) is not None else "—" for k in (
                "removed_run_length_mm", "total_box_length_mm", "ratio_0_6_ns", "ratio_2_4_ns")]
            cells = [row["net"], row["class"], str(row["port_count"]), ", ".join(row["layers"]),
                     *numbers, "qualifies" if row["qualifies"] else row["reason"]]
            lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
        lines += ["", "## Planned runs and box estimates", ""]
        for row in board["nets"]:
            if not row.get("runs"):
                continue
            lines += [f"### {row['net']}", ""]
            for run in row["runs"]:
                lines.append(f"- {run['id']} along {run['axis']}, {run['length_mm']:.6g} mm long, "
                             f'{run["width_mm"]:.6g} mm wide. Cross-section {json.dumps(run["cross_section_key"])}')
            for box in row["boxes"]:
                base = box["short"]["levels"][0]
                suffix = f' Reuses {box["identical_to"]}.' if box["identical_to"] else ""
                lines.append(f'- {box["id"]} {box["length_mm"]:.6g} mm, {base["cells"]:,} base cells, '
                             f'{base["time_steps"]:,} base steps at 0.6 ns.{suffix}')
            lines.append(f'- Cell-steps at 0.6 ns and 2.4 ns for unique boxes are '
                         f'{row["box_cell_steps_0_6_ns"]:,} and {row["box_cell_steps_2_4_ns"]:,}. '
                         f'The full job uses {row["full"]["cell_steps"]:,} at 0.6 ns.')
            lines.append("")
    _write(out / "census.md", "\n".join(lines) + "\n")


def count_results(boards):
    totals = []
    for board in boards:
        nets = board["nets"]
        denominator = sum(row["class"] == RF and row["port_count"] == 2 for row in nets)
        qualifying_rf = sum(row["qualifies"] and row["class"] == RF for row in nets)
        totals.append({"board": board["id"], "nets": len(nets), "qualifying_rf": qualifying_rf,
                       "two_port_rf": denominator, "qualifying": sum(row["qualifies"] for row in nets),
                       "refusals": dict(Counter(row["reason"] for row in nets if not row["qualifies"])),
                       "unreadable": bool(board.get("error"))})
    go = sum(row["qualifying_rf"] for row in totals) >= 5 or any(
        row["two_port_rf"] and 4 * row["qualifying_rf"] >= row["two_port_rf"] for row in totals)
    return totals, go


def _share_workers(workers):
    # Windows' ProcessPoolExecutor has a 61-child wait-handle limit per
    # pool. Shard one queue across two pools to use up to 96 workers.
    return (workers,) if sys.platform != "win32" or workers <= 61 else (workers // 2, workers - workers // 2)


def run_boards(specifications, template, out, workers):
    with ThreadPoolExecutor(max_workers=min(len(specifications), workers)) as readers:
        reads = {readers.submit(_read_board, spec): spec for spec in specifications}
        boards, jobs = {}, []
        for item in as_completed(reads):
            spec = reads[item]
            board = boards[spec["id"]] = {"id": spec["id"], "path": spec["path"], "nets": [],
                                          "source_specification": spec, "started_utc": timestamp()}
            try:
                rows, request = item.result()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                board["error"] = str(exc)
                _save_board(out / spec["id"], board)
                continue
            for index, row in enumerate(rows):
                row["index"] = index
                reason = _screen(row)
                board["nets"].append(_refuse(row, reason) if reason else None)
                if not reason:
                    jobs.append((board, row, request))
            print(f'{spec["id"]}: {len(rows)} nets, '
                  f'{sum(row is None for row in board["nets"])} queued for planning', flush=True)
            if None not in board["nets"]:
                _save_board(out / board["id"], board)

    if jobs:
        # Interleave boards so both large RX32 layouts enter the worker queues
        # alongside the shorter LMX2820 case.
        jobs.sort(key=lambda job: (job[1]["index"], job[0]["id"]))
        with ExitStack() as stack:
            pools = [stack.enter_context(ProcessPoolExecutor(max_workers=size))
                     for size in _share_workers(min(workers, len(jobs)))]
            futures = {}
            for index, (board, row, request) in enumerate(jobs):
                pool = pools[index % len(pools)]
                future = (pool.submit(_evaluate_kicad, board["path"], row, template) if request is None
                          else pool.submit(evaluate, row, request))
                futures[future] = (board, row["index"])
            remaining = Counter(board["id"] for board, _, _ in jobs)
            for index, future in enumerate(as_completed(futures), 1):
                board, position = futures[future]
                board["nets"][position] = future.result()
                remaining[board["id"]] -= 1
                if not remaining[board["id"]]:
                    _save_board(out / board["id"], board)
                if index % 32 == 0 or index == len(jobs):
                    print(f"Completed {index}/{len(jobs)} net plans", flush=True)
    return [boards[spec["id"]] for spec in specifications]


def summary(out, calibrated, boards=()):
    lines = ["# Hybrid board census", "", f"Recorded {timestamp()}. CPU geometry and mesh arithmetic only.", "",
             "## Calibration against retained fx_line cell-steps", "",
             "| Case | Duration ns | Predicted cell-steps | Measured | Relative error | Check |",
             "|---|---:|---:|---:|---:|---|"]
    for row in calibrated["rows"]:
        durations = " + ".join(str(r["duration_ns"]) for r in row["records"])
        lines.append(f'| {row["case"]} | {durations} | {row["predicted_cell_steps"]:,} | '
                     f'{row["measured_cell_steps"]:,.0f} | {row["relative_error"]:.2%} | '
                     f'{"pass" if row["passed"] else "fail"} |')
    lines += ["", "The retained full measurement includes two durations. The census ratios use one 0.6 ns full record.",
              "Cell-steps sum all three mesh levels, both excitations and each frequency group.",
              "Only the arithmetic is calibrated. Recorded resource warnings do not change the frozen census criteria."]
    if not calibrated["passed"]:
        lines += ["", "**STOP. Calibration exceeded 20%. Board nets were not evaluated.**"]
    if boards:
        totals, go = count_results(boards)
        lines += ["", "## Boards", "", "| Board | Nets | Two-port RF | Qualifying RF | Qualifying all | RF share |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in totals:
            share = (f'{row["qualifying_rf"] / row["two_port_rf"]:.1%}'
                     if row["two_port_rf"] else "—")
            lines.append(f'| {row["board"]} | {row["nets"]} | {row["two_port_rf"]} | '
                         f'{row["qualifying_rf"]} | {row["qualifying"]} | '
                         f'{share if not row["unreadable"] else "unreadable"} |')
        lines += ["", "## Qualifying nets", ""]
        qualifiers = [(board["id"], row) for board in boards for row in board["nets"] if row["qualifies"]]
        if qualifiers:
            lines += ["| Board | Net | Class | 0.6 ns ratio | 2.4 ns ratio |", "|---|---|---|---:|---:|"]
            for name, row in qualifiers:
                lines.append(f'| {name} | {row["net"]} | {row["class"]} | '
                             f'{row["ratio_0_6_ns"]:.4f} | {row["ratio_2_4_ns"]:.4f} |')
        else:
            lines.append("None.")
        lines += ["", "## Refusals by primary reason", "",
                  "| Reason | " + " | ".join(row["board"] for row in totals) + " |",
                  "|---|" + "---:|" * len(totals)]
        for reason in REASONS:
            lines.append(f"| {reason} | " + " | ".join(
                str(row["refusals"].get(reason, 0)) for row in totals) + " |")
        for board in boards:
            if board.get("error"):
                lines.append(f'- {board["id"]}, {board["path"]}. {board["error"]}')
        lines += ["", "**" + ("GO" if go else "NO-GO") + "** under the frozen RF count/share rule."]
    _write(out / "SUMMARY.md", "\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(96, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 96:
        parser.error("--workers must be between 1 and 96")
    manifest = read_json(args.manifest)
    specifications = manifest["boards"]
    ids = [spec["id"] for spec in specifications]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", key) for key in ids):
        parser.error("Manifest must contain distinct, safe board IDs")
    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "input-inventory.json", json.dumps({
        "recorded_utc": timestamp(), "worker_limit": args.workers, "boards": specifications,
        "classification": "Recognized KiCad classes and authored name prefixes. RF aliases are exact board net names. "
                          "Unclassified signals use control. Reference names take precedence over RF/supply.",
    }, indent=2) + "\n")
    config = manifest["calibration"]
    calibrated = calibration(config["full"], config["plan"], config["boxes"])
    _write(args.out / "calibration.json", json.dumps(calibrated, indent=2) + "\n")
    summary(args.out, calibrated)
    if not calibrated["passed"]:
        return 2
    template = read_json(config["full"][-1])["input"]
    template["settings"] = {**template["settings"], "device": "cpu", "duration_ns": .6}
    with TemporaryDirectory(prefix="prepare-", dir=args.out) as scratch:
        template["scratch"] = scratch
        boards = run_boards(specifications, template, args.out, args.workers)
    summary(args.out, calibrated, boards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
