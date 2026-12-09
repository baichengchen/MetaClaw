"""Owned, bounded CPU calculation worker for the RFIC equivalent-model demo."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import sys

import numpy as np

from metaclaw_core import yaml_io
from .contracts import RESULT_SCHEMA, input_digest, resolved_physics, validate_project
from .circuit import solve_circuit, unpack_complex
from .fields import compute_field


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_yaml(path: Path, value: object) -> None:
    staged = path.with_suffix(path.suffix + ".partial")
    staged.write_text(yaml_io.dumps(value), encoding="utf-8")
    os.replace(staged, path)


def execute(run_dir: Path) -> dict:
    request = yaml_io.loads((run_dir / "request.yaml").read_bytes(), max_bytes=128 * 1024)
    project = validate_project(request["project"])
    digest = input_digest(project)
    run_id = run_dir.name
    if request.get("run_id") != run_id or request.get("input_hash") != digest:
        raise ValueError("Submitted run/input binding mismatch")

    def cancelled() -> None:
        if (run_dir / "cancel.requested").exists():
            raise InterruptedError("Calculation cancelled by user")

    cancelled()
    print(f"{now()} MNA selected carrier and frequency sweep started", flush=True)
    circuit = solve_circuit(project, cancel_check=cancelled)
    current = unpack_complex(circuit["selected"]["feed_current_peak_A"])
    print(f"{now()} Solved VSENSE current; analytical field calculation started", flush=True)
    field = compute_field(project, current, cancel_check=cancelled)
    cancelled()
    write_yaml(run_dir / "input.yaml", project)
    write_yaml(run_dir / "compiled-model.yaml", {"run_id": run_id, "input_hash": digest,
        "resolved_physics": resolved_physics(project), "circuit": circuit["compiled_netlist"]})
    (run_dir / "circuit.cir").write_text(circuit.pop("spice"), encoding="utf-8")
    circuit.pop("compiled_netlist")
    circuit.update(run_id=run_id, input_hash=digest)
    with (run_dir / "circuit.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["frequency_Hz", "Ifeed_real_A_peak", "Ifeed_imag_A_peak", "accepted_power_W", "radiated_power_W", "loss_power_W", "normalized_residual"])
        for sample in circuit["sweep"]:
            writer.writerow([sample["frequency_Hz"], sample["feed_current_peak_A"]["re"], sample["feed_current_peak_A"]["im"], sample["accepted_power_W"], sample["radiated_power_W"], sample["loss_power_W"], sample["normalized_residual"]])
    # Complex arrays are binary scientific artifacts, never YAML metadata lists.
    np.savez_compressed(run_dir / "fields.npz", **field["arrays"], run_id=np.asarray(run_id),
        input_hash=np.asarray(digest), current_peak_A=np.asarray(current),
        carrier_Hz=np.asarray(project["analysis"]["carrier_Hz"]), tilt_deg=np.asarray(project["field"]["tilt_deg"]))
    metadata = {key: value for key, value in field["transport"].items() if key not in
        {"x_m", "z_m", "ez_real_V_m", "ez_imag_V_m", "e_rms_V_m", "h_rms_A_m", "valid_mask"}}
    metadata.update(run_id=run_id, input_hash=digest, project_revision=project["revision"],
        driver={"kind": "solved_circuit_feed_current", "branch": "VSENSE", "run_id": run_id,
                "input_hash": digest, "current_peak_A": circuit["selected"]["feed_current_peak_A"]})
    environment = {"python": platform.python_version(), "numpy": np.__version__,
                   "engine": "NumPy primitive MNA + analytical Hertzian free-space dipole"}
    artifacts = {}
    for name in ("input.yaml", "compiled-model.yaml", "circuit.cir", "circuit.csv", "fields.npz"):
        data = (run_dir / name).read_bytes()
        artifacts[name] = {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    result = {"schema": RESULT_SCHEMA, "run_id": run_id, "input_hash": digest,
              "project": project, "created_at": now(), "environment": environment,
              "circuit": circuit, "field": metadata, "artifacts": artifacts}
    cancelled()
    write_yaml(run_dir / "result.yaml", result)
    write_yaml(run_dir / "run.yaml", {"schema": "metahz.rfic-run/v1", "run_id": run_id,
        "input_hash": digest, "project_revision": project["revision"], "calculation_status": "completed",
        "created_at": request["created_at"], "completed_at": result["created_at"], "environment": environment,
        "artifacts": artifacts, "admission": "Parent runtime admits success only after cancellation and binding checks."})
    cancelled()
    print(f"{now()} Calculation artifacts completed; awaiting parent admission", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        execute(args.run_dir.resolve(strict=True))
        return 0
    except InterruptedError as exc:
        print(f"{now()} CANCELLED: {exc}", flush=True)
        return 2
    except Exception as exc:
        print(f"{now()} FAILED: {type(exc).__name__}: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
