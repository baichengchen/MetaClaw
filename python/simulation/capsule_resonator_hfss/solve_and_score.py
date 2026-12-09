"""Run an HFSS solve and score the 60 GHz resonator S-parameter response."""

from __future__ import annotations

import argparse
import csv
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import math
import time
from pathlib import Path

try:
    import pythonnet  # noqa: F401
    from ansys.aedt.core.generic.settings import settings as pyaedt_settings

    pyaedt_settings.use_grpc_api = False
except Exception:
    pass

from ansys.aedt.core import Hfss


def log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")


def coerce_ghz(values: list[float]) -> list[float]:
    if not values:
        return values
    peak = max(abs(v) for v in values)
    if peak > 1e8:
        return [v / 1e9 for v in values]
    if peak > 1e5:
        return [v / 1e6 for v in values]
    return values


def solution_complex_values(hfss: Hfss, solution, expression: str, setup_sweep_name: str) -> list[complex]:
    try:
        real = [float(v) for v in solution.data_real(expression)]
        imag = [float(v) for v in solution.data_imag(expression)]
        return [complex(r, i) for r, i in zip(real, imag)]
    except Exception:
        re_expr = f"re({expression})"
        im_expr = f"im({expression})"
        alt = hfss.post.get_solution_data(
            expressions=[re_expr, im_expr],
            setup_sweep_name=setup_sweep_name,
            domain="Sweep",
            primary_sweep_variable="Freq",
            report_category="Modal Solution Data",
        )
        real = [float(v) for v in alt.data_real(re_expr)]
        imag = [float(v) for v in alt.data_real(im_expr)]
        return [complex(r, i) for r, i in zip(real, imag)]


def extract_sparameter(hfss: Hfss, expression: str, setup_sweep_name: str) -> tuple[list[float], list[float]]:
    solution = hfss.post.get_solution_data(
        expressions=[expression],
        setup_sweep_name=setup_sweep_name,
        domain="Sweep",
        primary_sweep_variable="Freq",
        report_category="Modal Solution Data",
    )
    if solution in (None, False):
        raise RuntimeError(f"HFSS returned no solution data for {expression}")
    freqs = [float(v) for v in solution.primary_sweep_values]
    values = solution_complex_values(hfss, solution, expression, setup_sweep_name)
    freqs = coerce_ghz(freqs)
    s_db = [20.0 * math.log10(max(abs(v), 1e-15)) for v in values]
    return freqs, s_db


def score(freqs: list[float], s_db: list[float], target_ghz: float) -> dict:
    if not freqs or not s_db:
        raise RuntimeError("No S-parameter data was extracted")
    nearest_index = min(range(len(freqs)), key=lambda i: abs(freqs[i] - target_ghz))
    min_index = min(range(len(s_db)), key=lambda i: s_db[i])
    window = [i for i, f in enumerate(freqs) if abs(f - target_ghz) <= 0.5]
    if window:
        window_index = min(window, key=lambda i: s_db[i])
    else:
        window_index = nearest_index
    offband = [i for i, f in enumerate(freqs) if abs(f - target_ghz) >= 1.0]
    if offband:
        offband_min_index = min(offband, key=lambda i: s_db[i])
        offband_mean = sum(s_db[i] for i in offband) / len(offband)
        offband_below_10_count = sum(1 for i in offband if s_db[i] <= -10.0)
    else:
        offband_min_index = min_index
        offband_mean = s_db[min_index]
        offband_below_10_count = 0
    return {
        "target_ghz": target_ghz,
        "nearest_frequency_ghz": freqs[nearest_index],
        "s_db_at_nearest_target": s_db[nearest_index],
        "minimum_frequency_ghz": freqs[min_index],
        "minimum_s_db": s_db[min_index],
        "window_min_frequency_ghz": freqs[window_index],
        "window_min_s_db": s_db[window_index],
        "passes_10db_at_target_window": s_db[window_index] <= -10.0,
        "offband_exclusion_ghz": 1.0,
        "offband_min_frequency_ghz": freqs[offband_min_index],
        "offband_min_s_db": s_db[offband_min_index],
        "offband_mean_s_db": offband_mean,
        "offband_points_below_minus_10_db": offband_below_10_count,
        "offband_total_points": len(offband),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--design", required=True)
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
    design_slug = args.design.replace(" ", "_")
    log_path = out_dir / f"{design_slug}_solve.log"
    csv_path = out_dir / f"{design_slug}_sparameters.csv"
    metrics_path = out_dir / f"{design_slug}_metrics.yaml"
    setup_sweep_name = f"{args.setup} : {args.sweep}"

    data_protocol.require_new([log_path, csv_path, metrics_path, out_dir / f"{design_slug}_validate.log"])

    log(log_path, f"opening project {project}")
    hfss = Hfss(
        project=str(project),
        design=args.design,
        solution_type="Modal",
        non_graphical=True,
        new_desktop=True,
        close_on_exit=False,
        remove_lock=True,
    )
    try:
        log(log_path, "validating design")
        validation = int(hfss.validate_simple(log_file=str(out_dir / f"{design_slug}_validate.log")))
        log(log_path, f"ValidateDesign returned {validation}")
        if validation != 1:
            raise RuntimeError(f"HFSS ValidateDesign failed for {args.design}")

        log(log_path, f"solving {args.setup} with {args.cores} cores")
        ok = bool(hfss.analyze_setup(args.setup, cores=args.cores, blocking=True))
        log(log_path, f"analyze_setup returned {ok}")
        if not ok:
            raise RuntimeError(f"HFSS analyze_setup failed for {args.design}")

        log(log_path, f"extracting {args.expression} from {setup_sweep_name}")
        freqs, s_db = extract_sparameter(hfss, args.expression, setup_sweep_name)
        with csv_path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Frequency_GHz", f"dB({args.expression})"])
            writer.writerows(zip(freqs, s_db))

        metrics = score(freqs, s_db, args.target_ghz)
        metrics.update(
            {
                "project": str(project),
                "design": args.design,
                "setup": args.setup,
                "sweep": args.sweep,
                "expression": args.expression,
                "csv": str(csv_path),
            }
        )
        data_protocol.write_record(metrics_path, metrics)
        log(log_path, f"metrics written to {metrics_path}")
        log(log_path, data_protocol.document(metrics))
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception as exc:
            log(log_path, f"release_desktop failed: {exc}")


if __name__ == "__main__":
    main()
