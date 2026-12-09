"""Solve multiple HFSS designs in one AEDT session and score S11 near 60 GHz."""

from __future__ import annotations

import argparse
import csv
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import time
from pathlib import Path

try:
    import pythonnet  # noqa: F401
    from ansys.aedt.core.generic.settings import settings as pyaedt_settings

    pyaedt_settings.use_grpc_api = False
except Exception:
    pass

from ansys.aedt.core import Hfss

from solve_and_score import extract_sparameter, log, score


def solve_one(
    hfss: Hfss,
    *,
    design: str,
    project: Path,
    out_dir: Path,
    setup: str,
    sweep: str,
    expression: str,
    target_ghz: float,
    cores: int,
    run_log: Path,
) -> dict:
    design_slug = design.replace(" ", "_")
    log(run_log, f"activating {design}")
    hfss.set_active_design(design)
    log(run_log, f"validating {design}")
    validation = int(hfss.validate_simple(log_file=str(out_dir / f"{design_slug}_validate.log")))
    log(run_log, f"{design}: ValidateDesign returned {validation}")
    if validation != 1:
        raise RuntimeError(f"HFSS ValidateDesign failed for {design}")

    log(run_log, f"{design}: solving {setup} with {cores} cores")
    ok = bool(hfss.analyze_setup(setup, cores=cores, blocking=True))
    log(run_log, f"{design}: analyze_setup returned {ok}")
    if not ok:
        raise RuntimeError(f"HFSS analyze_setup failed for {design}")

    setup_sweep_name = f"{setup} : {sweep}"
    freqs, s_db = extract_sparameter(hfss, expression, setup_sweep_name)
    csv_path = out_dir / f"{design_slug}_sparameters.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Frequency_GHz", f"dB({expression})"])
        writer.writerows(zip(freqs, s_db))

    metrics = score(freqs, s_db, target_ghz)
    metrics.update(
        {
            "project": str(project),
            "design": design,
            "setup": setup,
            "sweep": sweep,
            "expression": expression,
            "csv": str(csv_path),
        }
    )
    metrics_path = out_dir / f"{design_slug}_metrics.yaml"
    data_protocol.write_record(metrics_path, metrics)
    log(run_log, f"{design}: metrics {data_protocol.document(metrics)}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--design", nargs="+", required=True)
    parser.add_argument("--setup", default="Setup60GHz")
    parser.add_argument("--sweep", default="Sweep55_70GHz")
    parser.add_argument("--expression", default="S(GapPort,GapPort)")
    parser.add_argument("--target-ghz", type=float, default=60.0)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    project = Path(args.project).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_log = out_dir / f"{project.stem}_solve_many.log"
    summary_path = out_dir / f"{project.stem}_solve_summary.yaml"
    data_protocol.require_new([run_log, summary_path])
    for name in args.design:
        slug = name.replace(" ", "_")
        data_protocol.require_new([out_dir / f"{slug}_sparameters.csv", out_dir / f"{slug}_metrics.yaml", out_dir / f"{slug}_validate.log"])
    log(run_log, f"opening project {project}")
    hfss = Hfss(
        project=str(project),
        design=args.design[0],
        solution_type="Modal",
        non_graphical=True,
        new_desktop=True,
        close_on_exit=False,
        remove_lock=True,
    )
    results = []
    try:
        for design in args.design:
            results.append(
                solve_one(
                    hfss,
                    design=design,
                    project=project,
                    out_dir=out_dir,
                    setup=args.setup,
                    sweep=args.sweep,
                    expression=args.expression,
                    target_ghz=args.target_ghz,
                    cores=args.cores,
                    run_log=run_log,
                )
            )
        data_protocol.write_progress(summary_path, results)
        log(run_log, f"summary written to {summary_path}")
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception as exc:
            log(run_log, f"release_desktop failed: {exc}")
        log(run_log, "done")


if __name__ == "__main__":
    main()
