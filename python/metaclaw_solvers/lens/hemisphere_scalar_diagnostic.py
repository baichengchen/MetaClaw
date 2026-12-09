"""Measure a complete seven-probe scalar evaluation of the v2 hemisphere.

This is a numerical approximation, not a whole-dome Maxwell solve. The timer
starts after Python imports; the caller can time process startup separately.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import threading
import time

import psutil

from metaclaw_core.hemisphere_contract import default_scene, patch_count
from metaclaw_solvers.lens.hemisphere import evaluate


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def main():
    from metaclaw_core import yaml_io

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    samples = output / "resource_samples.jsonl"
    result_path = output / "result.yaml"
    summary_path = output / "run_summary.json"
    scene = default_scene()
    process = psutil.Process(os.getpid())
    started_at = stamp()
    start_wall = time.perf_counter()
    start_cpu = process.cpu_times()
    baseline = process.memory_info().rss
    stop = threading.Event()
    maximum = [baseline]

    def sample():
        with samples.open("w", encoding="utf-8") as handle:
            while not stop.is_set():
                info = process.memory_info()
                maximum[0] = max(maximum[0], info.rss)
                handle.write(json.dumps({"utc": stamp(), "elapsed_s": time.perf_counter() - start_wall,
                                         "rss_bytes": info.rss, "cpu_user_s": process.cpu_times().user,
                                         "cpu_system_s": process.cpu_times().system}) + "\n")
                handle.flush()
                stop.wait(.05)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    latest = [0]

    def progress(row):
        latest[0] = row["patches_completed"]
        print(f"{stamp()} {latest[0]}/{row['total_patches']} patches", flush=True)

    status = "error"
    try:
        result = evaluate(scene, progress=progress)
        yaml_io.write_yaml(result_path, result, overwrite=result_path.exists(), max_bytes=8 * 1024 * 1024)
        status = "success"
    finally:
        stop.set()
        monitor.join(timeout=5)
        end_cpu = process.cpu_times()
        summary = {"started_at": started_at, "finished_at": stamp(), "status": status, "schema": scene["schema"],
                   "patch_count": patch_count(scene), "requested_probes": len(scene["observation"]["offsets_m"]),
                   "completed_patches": latest[0], "wall_s": time.perf_counter() - start_wall,
                   "cpu_seconds": end_cpu.user + end_cpu.system - start_cpu.user - start_cpu.system,
                   "baseline_rss_bytes": baseline, "observed_peak_rss_bytes": maximum[0],
                   "result_file": str(result_path) if status == "success" else None}
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
