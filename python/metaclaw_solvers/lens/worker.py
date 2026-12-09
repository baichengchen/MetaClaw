"""Known, cancellable Lens Designer subprocess; also used by the CLI."""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import platform
import time
import traceback

import numpy as np
from metaclaw_core import yaml_io


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _write_progress(directory, value):
    """Briefly retry only Windows progress-reader sharing contention.

    Progress is a replaceable status snapshot. Scientific result and candidate
    writes do not use this retry. Checkpoint publication has its own bounded
    retry and retains the prior checkpoint on sharing contention.
    """
    if not isinstance(value, dict):
        value = {"message": str(value)}
    path = directory / "progress.yaml"
    record = {**value, "updated_at": stamp()}
    deadline, delay = time.monotonic() + .2, .005
    while True:
        try:
            yaml_io.write_yaml(path, record, overwrite=path.exists(), max_bytes=65536)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, .04)


def _publish_checkpoint(path, record):
    """A sharing violation cannot turn a completed candidate into search failure.

    An earlier atomic checkpoint remains valid if the bounded retry expires.
    Other I/O failures are still surfaced to the worker.
    """
    deadline, delay = time.monotonic() + .2, .005
    while True:
        try:
            yaml_io.write_yaml(path, record, overwrite=path.exists(), max_bytes=8*1024*1024)
            return True
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, .04)


def checkpoint_best(directory, run_id, result, search):
    """Publish a bounded best-result checkpoint without claiming completion.

    The immutable NPZ generation is written first; an atomic YAML pointer then
    admits that exact candidate. At most the new and previous generations are
    present during publication. Interrupted writes never replace a valid pointer.
    """
    pointer = directory/"best-checkpoint.yaml"
    previous = yaml_io.read_yaml(pointer, max_bytes=8*1024*1024) if pointer.exists() else None
    unchanged = bool(previous and previous["candidate_id"] == result["candidate_id"])
    generation = previous["generation"] if unchanged else (previous["generation"] if previous else 0)+1
    if not unchanged:
        while (directory/f"checkpoint-fields-{generation:06d}.npz").exists():
            generation += 1
            if generation > 100000:
                raise RuntimeError("Checkpoint generation allowance exhausted")
    filename = f"checkpoint-fields-{generation:06d}.npz"
    arrays = {"schema": np.asarray("metahz.lens-best-fields/v1"), "run_id": np.asarray(run_id),
              "candidate_id": np.asarray(result["candidate_id"])}
    records = []
    for i, row in enumerate(result["records"]):
        arrays[f"r{i}_points_m"] = np.asarray(row["points_m"])
        arrays[f"r{i}_frequency_Hz"] = np.asarray(row["frequency_Hz"])
        arrays[f"r{i}_beam_id"] = np.asarray(row["beam_id"])
        for name, field in row["fields"].items():
            arrays[f"r{i}_{name}"] = np.asarray(field["real"])+1j*np.asarray(field["imag"])
        records.append({key: row[key] for key in ("beam_id", "frequency_Hz", "candidate_id", "metrics", "evidence", "weights")})
    if not unchanged:
        with (directory/filename).open("xb") as handle:
            np.savez_compressed(handle, **arrays)
    record = {"schema": "metahz.lens-best-checkpoint/v1", "run_id": run_id,
              "candidate_id": result["candidate_id"], "generation": generation,
              "fields_artifact": filename, "created_at": stamp(), "complete": False,
              "scene": result["scene"], "candidate": result["candidate"], "metrics": result["metrics"],
              "fidelity": result["fidelity"], "normalization": result["normalization"],
              "provenance": result["provenance"], "records": records, "search": search,
              "status": "Best feasible result at checkpoint; the search has not been admitted as completed"}
    published = _publish_checkpoint(pointer, record)
    if not published and not unchanged:
        try:
            (directory/filename).unlink()
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
    if published and previous and not unchanged:
        old = directory/f"checkpoint-fields-{previous['generation']:06d}.npz"
        if old != directory/filename and old.is_file() and not old.is_symlink():
            try:
                old.unlink()
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in {5, 32, 33}:
                    raise
                # A reader may hold the previous generation. Its pointer has
                # already advanced; retaining an unused copy is harmless.
    return published


def checkpoint_radome_best(directory, run_id, result, search):
    """Keep the latest complete scalar candidate after every finished evaluation.

    The compact YAML contains its sparse complex fields and sampled geometry.
    It is an intermediate candidate, never an admitted final ADO result.
    """
    request = yaml_io.read_yaml(directory/"request.yaml", max_bytes=2*1024*1024)
    if request.get("run_id") != run_id or result.get("source_scene") != request.get("scene"):
        raise ValueError("Radome checkpoint does not match its submitted run and scene")
    if (result.get("candidate", {}).get("control") != "design"
            or result.get("evaluation", {}).get("full_grid_evaluated") is not True
            or result.get("evaluation", {}).get("probe_count") != 1):
        raise ValueError("Only a complete one-probe radome design evaluation can be checkpointed")
    best = deepcopy(result)
    best["run_id"] = run_id
    best["artifacts"] = []
    record = {"schema": "metahz.lens-radome-checkpoint/v1", "run_id": run_id,
              "candidate_id": best["candidate_id"], "source_scene": request["scene"],
              "best_result": best, "search": search, "created_at": stamp(),
              "complete": False, "status": "Intermediate fully evaluated scalar candidate; no completed ADO result"}
    path = directory/"radome-checkpoint.yaml"
    return _publish_checkpoint(path, record)


def export_result(directory, result):
    """Store numerical evidence without regenerating geometry or fields."""
    if result.get("schema") == "metahz.lens-procedural-radome-result/v1":
        from .radome import export_result as export_radome
        return export_radome(directory, result)
    if result.get("schema") == "metahz.lens-hemisphere-result/v2":
        return export_hemisphere_result(directory, result)
    from .geometry import export_geometry
    detailed = result.pop("_distant_focus_arrays", None)
    if detailed is not None:
        if not isinstance(detailed, dict) or sum(np.asarray(value).nbytes for value in detailed.values()) > 48*1024*1024:
            raise ValueError("Detailed distant-focus evidence exceeds its 48 MiB expanded-array bound")
        if any(not isinstance(key, str) or not key.replace("_", "").isalnum()
               or np.asarray(value).dtype.hasobject for key, value in detailed.items()):
            raise ValueError("Invalid distant-focus numerical array manifest")
        np.savez_compressed(directory / "distant-focus.npz",
                            schema=np.asarray("metahz.lens-distant-focus-fields/v1"),
                            run_id=np.asarray(result["run_id"]), candidate_id=np.asarray(result["candidate_id"]),
                            **detailed)
        result.setdefault("distant_focus", {})["field_artifact"] = {
            "name": "distant-focus.npz", "run_id": result["run_id"], "candidate_id": result["candidate_id"],
            "arrays": [{"name": name, "shape": list(np.asarray(value).shape), "dtype": str(np.asarray(value).dtype)}
                       for name, value in detailed.items()]}
        del detailed
    yaml_io.write_yaml(directory / "scene.yaml", result["scene"], max_bytes=2*1024*1024)
    yaml_io.write_yaml(directory / "candidate.yaml", result["candidate"], max_bytes=8*1024*1024)
    yaml_io.write_yaml(directory / "metrics.yaml", result.get("metrics", {}))
    arrays = {"schema": np.asarray("metahz.lens-complex-fields/v1"), "run_id": np.asarray(result["run_id"]),
              "candidate_id": np.asarray(str(result["candidate"].get("id", "")))}
    with (directory / "fields.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["record", "frequency_Hz", "beam_id", "field", "sample", "real", "imag"])
        for i, record in enumerate(result.get("records", [])):
            arrays[f"r{i}_frequency_Hz"] = np.asarray(record["frequency_Hz"], dtype=float)
            arrays[f"r{i}_beam_id"] = np.asarray(record["beam_id"])
            observation = record.get("observation", record)
            if "points_m" in observation:
                arrays[f"r{i}_points_m"] = np.asarray(observation["points_m"])
            for name, field in record.get("fields", {}).items():
                if isinstance(field, dict) and "real" in field and "imag" in field:
                    values = np.asarray(field["real"]) + 1j*np.asarray(field["imag"])
                    arrays[f"r{i}_{name}"] = values
                    for j, value in enumerate(values.reshape(-1)):
                        writer.writerow([i, record.get("frequency_Hz"), record.get("beam_id"), name, j, value.real, value.imag])
    np.savez_compressed(directory / "fields.npz", **arrays)
    export_geometry(directory, result)
    result["artifacts"] = ["scene.yaml", "candidate.yaml", "result.yaml", "metrics.yaml", "fields.npz",
                           "fields.csv", "weights.csv", "geometry.csv"]
    if (directory / "lens.stl").exists():
        result["artifacts"].append("lens.stl")
    for name in ("geometry.npz", "distant-focus.npz", "pattern.yaml", "pattern.csv", "infill.csv",
                 "cell-states.csv", "unit-cell-table.yaml"):
        if (directory / name).exists():
            result["artifacts"].append(name)
    if result.get("search"):
        result["artifacts"].append("trace.yaml")
    yaml_io.write_yaml(directory / "result.yaml", result, max_bytes=48*1024*1024)
    if result.get("search"):
        yaml_io.write_yaml(directory / "trace.yaml", result["search"], max_bytes=8*1024*1024)


def export_hemisphere_result(directory, result):
    """Retain scalar fields and the compact shell; never expand all patch solids."""
    for name, value in (("scene", result["scene"]), ("candidate", result["candidate"]),
                        ("metrics", result["metrics"])):
        yaml_io.write_yaml(directory/f"{name}.yaml", value, max_bytes=2*1024*1024)
    observation = result["observation"]
    arrays = {"schema": np.asarray("metahz.lens-hemisphere-fields/v2"),
              "run_id": np.asarray(result["run_id"]),
              "candidate_id": np.asarray(result["candidate_id"]),
              "points_m": np.asarray(observation["points_m"], dtype=float)}
    for name in ("bare", "lens"):
        arrays[name] = (np.asarray(observation[name]["real"], dtype=float)
                        + 1j*np.asarray(observation[name]["imag"], dtype=float))
    np.savez_compressed(directory/"fields.npz", **arrays)
    with (directory/"fields.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x_m", "y_m", "z_m", "bare_real", "bare_imag", "lens_real", "lens_imag"])
        for point, bare, lens in zip(arrays["points_m"], arrays["bare"], arrays["lens"]):
            writer.writerow([*point, bare.real, bare.imag, lens.real, lens.imag])
    result["artifacts"] = ["scene.yaml", "candidate.yaml", "metrics.yaml", "fields.npz",
                           "fields.csv", "result.yaml"]
    yaml_io.write_yaml(directory/"result.yaml", result, max_bytes=8*1024*1024)


def run(directory):
    from . import evaluate
    from .search import optimize
    request = yaml_io.read_yaml(directory / "request.yaml", max_bytes=2*1024*1024)
    started = stamp()
    def progress(value):
        _write_progress(directory, value)
    deadline = time.monotonic()+float(request["scene"]["optimization"]["max_seconds"])
    stopped_by_user = lambda: (directory / "cancel.requested").exists()
    cancelled = lambda: stopped_by_user() or time.monotonic() >= deadline
    try:
        if request["scene"].get("schema") == "metahz.lens-procedural-radome/v1":
            from .radome import evaluate as evaluate_radome, optimize as optimize_radome
            if request["action"] == "optimize":
                result = optimize_radome(request["scene"], model_selection=request.get("model_selection"),
                                         progress=progress, cancelled=cancelled,
                                         stop_reason=lambda: "cancelled" if stopped_by_user() else ("timeout" if time.monotonic() >= deadline else None),
                                         checkpoint=lambda value, search: checkpoint_radome_best(directory, request["run_id"], value, search),
                                         trace_sink=lambda value: yaml_io.write_yaml(directory/"trace.yaml",
                                             {**value, "run_id": request["run_id"], "source_scene": request["scene"]},
                                             overwrite=(directory/"trace.yaml").exists(), max_bytes=8*1024*1024))
            else:
                result = evaluate_radome(request["scene"], progress=progress, cancelled=cancelled)
        elif request["scene"].get("schema") == "metahz.lens-hemisphere/v2":
            if (request["action"] != "evaluate" or request["solver"] != "analytical"
                    or request["search_mode"] != "ado"):
                raise ValueError("Hemispherical shell supports evaluate, analytical fidelity and ado protocol mode only")
            from .hemisphere import evaluate as evaluate_hemisphere
            result = evaluate_hemisphere(request["scene"], progress=progress, cancelled=cancelled)
        elif request["action"] == "distant_focus":
            if request["scene"]["distant_focus"]["operation"] == "collimation":
                from .distant_collimation import run as distant_focus_run
            else:
                from .distant_focus import run as distant_focus_run
            result = distant_focus_run(request["scene"], run_id=request["run_id"],
                                       progress=progress, cancelled=cancelled)
        elif request["action"] == "optimize":
            result = optimize(request["scene"], fidelity=request["solver"], mode=request["search_mode"],
                              model_selection=request.get("model_selection"), progress=progress, cancelled=cancelled,
                              stop_reason=lambda: "cancelled" if stopped_by_user() else ("timeout" if time.monotonic() >= deadline else None),
                              checkpoint=lambda value, search: checkpoint_best(directory, request["run_id"], value, search))
        else:
            result = evaluate(request["scene"], fidelity=request["solver"], progress=progress, cancelled=cancelled)
    except InterruptedError:
        if not stopped_by_user() and time.monotonic() >= deadline:
            raise TimeoutError("Lens numerical evaluation exceeded the explicit wall-time budget") from None
        raise
    if stopped_by_user():
        raise InterruptedError("Cancelled before artifact publication")
    if time.monotonic() >= deadline:
        raise TimeoutError("Lens numerical evaluation exceeded the explicit wall-time budget")
    result.update(run_id=request["run_id"], requested_solver=request["solver"], created_at=started,
                  completed_at=stamp(), action=request["action"], search_mode=request["search_mode"])
    result.setdefault("provenance", {}).update(python=platform.python_version(), numpy=np.__version__,
                                              worker="metaclaw_solvers.lens.worker")
    export_result(directory, result)
    progress({"phase": "completed", "run_id": request["run_id"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    try:
        run(directory)
        return 0
    except Exception as exc:
        path = directory / "failure.yaml"
        yaml_io.write_yaml(path, {"error": str(exc), "type": type(exc).__name__, "timestamp": stamp()}, overwrite=path.exists())
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
