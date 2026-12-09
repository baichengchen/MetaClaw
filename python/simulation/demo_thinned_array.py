"""Demo CLI for the agent-driven thinned-array synthesizer (thinned_array.py).

Runs synthesize() for a spec given on the command line and writes, under
<outdir>/<runid>/:

    positions.csv      element (x, y) in wavelengths
    pattern_uv.png     |F(u,v)| heatmap in dB (visible disk)
    cut_u.svg          u-cut in dB with SLL target line + full-array overlay
    cut_v.svg          v-cut, same annotations
    metrics.yaml       achieved numbers incl. vs-full-array deltas
    design_report.md   spec, metrics, honest framing, full design log

Example (the two report cases):

    python demo_thinned_array.py --runid ap50_fill050_seed0
    python demo_thinned_array.py --aperture-diameter 80 --n-elements 10000 \
        --runid ap80_n10000_seed0
"""

from __future__ import annotations

import argparse
from metaclaw_core import yaml_io
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thinned_array import FIDELITY_NOTE, PatternResult, synthesize

DEFAULT_OUTDIR = "output/thinned_array_demo"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _block_max_downsample(mag: np.ndarray, target: int = 1024) -> np.ndarray:
    """Max-pool the magnitude grid so sidelobe peaks survive decimation."""
    n = mag.shape[0]
    b = max(n // target, 1)
    nb = n // b
    return mag[:nb * b, :nb * b].reshape(nb, b, nb, b).max(axis=(1, 3))


def _plot_pattern_png(pat: PatternResult, metrics: Dict[str, Any],
                      path: Path) -> None:
    mag = _block_max_downsample(pat.mag)
    nb = mag.shape[0]
    step = pat.n_fft // nb
    u = pat.u[step // 2::step][:nb]
    v = pat.v[step // 2::step][:nb]
    db = 20.0 * np.log10(np.maximum(mag, 1e-12) / pat.peak_mag)
    rho2 = u[np.newaxis, :] ** 2 + v[:, np.newaxis] ** 2
    db = np.where(rho2 <= 1.0, db, np.nan)

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=130)
    im = ax.imshow(db, origin="lower", extent=[u[0], u[-1], v[0], v[-1]],
                   vmin=-60, vmax=0, cmap="inferno", interpolation="nearest")
    ax.set_xlabel("u = sin(theta) cos(phi)")
    ax.set_ylabel("v = sin(theta) sin(phi)")
    ax.set_title(
        f"Thinned array |F(u,v)| dB rel peak - n={metrics['n_elements']} "
        f"({metrics['fill_fraction_pct']:.1f}% fill)\n"
        f"peak SLL {metrics['peak_sll_db']:.2f} dB, "
        f"D {metrics['directivity_dbi']:.2f} dBi, "
        f"HPBW {metrics['hpbw_u_deg']:.3f} deg  [array-factor level]",
        fontsize=10)
    fig.colorbar(im, ax=ax, label="dB rel main-beam peak")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_cut_svg(pat: PatternResult, full_pat: PatternResult,
                  metrics: Dict[str, Any], axis_name: str, path: Path) -> None:
    if axis_name == "u":
        axis, cut = pat.u, pat.cut_u_db
        f_axis, f_cut = full_pat.u, full_pat.cut_u_db
    else:
        axis, cut = pat.v, pat.cut_v_db
        f_axis, f_cut = full_pat.v, full_pat.cut_v_db

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=110)
    ax.plot(f_axis, f_cut, color="0.65", lw=0.8,
            label=f"full array reference (n={full_pat.n_elements})")
    ax.plot(axis, cut, color="#b03030", lw=0.9,
            label=f"thinned (n={pat.n_elements})")
    tgt = metrics["max_sidelobe_target_db"]
    ax.axhline(tgt, color="#2060c0", ls="--", lw=1.0,
               label=f"SLL target {tgt:.0f} dB")
    ax.axhline(metrics["peak_sll_db"], color="#20a040", ls=":", lw=1.0,
               label=f"achieved SLL {metrics['peak_sll_db']:.2f} dB")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-70, 3)
    ax.set_xlabel(f"{axis_name} (direction cosine)")
    ax.set_ylabel("|F| dB rel peak")
    ax.set_title(f"{axis_name}-cut through main beam (array-factor level)",
                 fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _write_report(spec: Dict[str, Any], metrics: Dict[str, Any],
                  design_log: list, path: Path) -> None:
    lines = []
    lines.append("# Thinned-Array Design Report")
    lines.append("")
    lines.append("## Honest framing")
    lines.append("")
    lines.append(f"> {FIDELITY_NOTE}")
    lines.append("")
    lines.append("## Spec")
    lines.append("")
    lines.append("```yaml")
    lines.append(yaml_io.dumps(_json_safe(spec)))
    lines.append("```")
    lines.append("")
    lines.append("## Achieved metrics")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    for key in ("n_candidate_sites", "n_elements", "fill_fraction_pct",
                "peak_sll_db", "max_sidelobe_target_db", "target_met",
                "directivity_dbi", "hpbw_u_deg", "hpbw_v_deg",
                "sll_improvement_vs_random_db", "n_fft", "elapsed_seconds"):
        lines.append(f"| {key} | {metrics[key]} |")
    lines.append("")
    if "full_array_reference" in metrics:
        lines.append("## Full-array reference and deltas")
        lines.append("")
        lines.append("| metric | full array | thinned delta |")
        lines.append("|---|---|---|")
        ref = metrics["full_array_reference"]
        dlt = metrics["delta_vs_full_array"]
        lines.append(f"| n_elements | {ref['n_elements']} | {dlt['n_elements']} |")
        lines.append(f"| peak_sll_db | {ref['peak_sll_db']} | {dlt['peak_sll_db']} |")
        lines.append(f"| directivity_dbi | {ref['directivity_dbi']} | {dlt['directivity_db']} |")
        lines.append(f"| hpbw_u_deg | {ref['hpbw_u_deg']} | {dlt['hpbw_u_deg']} |")
        lines.append("")
    lines.append("## Optimizer summary")
    lines.append("")
    lines.append("```yaml")
    lines.append(yaml_io.dumps(_json_safe(metrics["optimizer"])))
    lines.append("```")
    lines.append("")
    lines.append("## Design log")
    lines.append("")
    accepts = [e for e in design_log if e.get("event") == "accept"]
    others = [e for e in design_log if e.get("event") != "accept"]
    lines.append("### Events")
    lines.append("")
    for e in others:
        lines.extend(["```yaml", yaml_io.dumps(_json_safe(e)).rstrip(), "```", ""])
    lines.append("")
    lines.append(f"### Accepted improvements ({len(accepts)})")
    lines.append("")
    if accepts:
        lines.append("| # | proposal | from (x,y) lambda | to (x,y) lambda | ctrl SLL before dB | ctrl SLL after dB |")
        lines.append("|---|---|---|---|---|---|")
        for i, e in enumerate(accepts, 1):
            lines.append(
                f"| {i} | {e['proposal']} | {tuple(e['from_xy'])} | "
                f"{tuple(e['to_xy'])} | {e['ctrl_sll_before_db']} | "
                f"{e['ctrl_sll_after_db']} |")
    else:
        lines.append("(none)")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_case(spec: Dict[str, Any], outdir: Path, runid: str) -> Dict[str, Any]:
    case_dir = outdir / runid
    case_dir.mkdir(parents=True, exist_ok=False)
    print(f"[{runid}] synthesizing: {spec}", flush=True)
    t0 = time.time()
    res = synthesize(spec)
    print(f"[{runid}] synthesis done in {time.time() - t0:.1f}s -> "
          f"n={res.metrics['n_elements']}, "
          f"peak SLL {res.metrics['peak_sll_db']} dB, "
          f"D {res.metrics['directivity_dbi']} dBi, "
          f"HPBW {res.metrics['hpbw_u_deg']} deg", flush=True)

    np.savetxt(case_dir / "positions.csv", res.positions_lambda,
               delimiter=",", header="x_lambda,y_lambda", comments="",
               fmt="%.4f")
    print(f"[{runid}] wrote positions.csv", flush=True)

    _plot_pattern_png(res.pattern, res.metrics, case_dir / "pattern_uv.png")
    print(f"[{runid}] wrote pattern_uv.png", flush=True)

    full_pat = res.full_reference_pattern or res.pattern
    _plot_cut_svg(res.pattern, full_pat, res.metrics, "u", case_dir / "cut_u.svg")
    _plot_cut_svg(res.pattern, full_pat, res.metrics, "v", case_dir / "cut_v.svg")
    print(f"[{runid}] wrote cut_u.svg / cut_v.svg", flush=True)

    yaml_io.write_yaml(case_dir / "metrics.yaml", {"schema":"metaclaw.thinned-array-metrics/2", **_json_safe(res.metrics)})
    _write_report(spec, res.metrics, res.design_log,
                  case_dir / "design_report.md")
    print(f"[{runid}] wrote metrics.yaml / design_report.md", flush=True)
    return res.metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--aperture-diameter", type=float, default=50.0,
                    help="aperture diameter in wavelengths (default 50)")
    ap.add_argument("--grid-spacing", type=float, default=0.5,
                    help="candidate lattice pitch in wavelengths (default 0.5)")
    ap.add_argument("--shape", choices=["circular", "rectangular"],
                    default="circular")
    ap.add_argument("--fill-fraction", type=float, default=None,
                    help="fraction of candidate sites to keep (default 0.5 "
                         "unless --n-elements is given)")
    ap.add_argument("--n-elements", type=int, default=None,
                    help="explicit element count (overrides --fill-fraction)")
    ap.add_argument("--sll-target", type=float, default=-20.0,
                    help="max sidelobe target in dB (default -20)")
    ap.add_argument("--steer-u", type=float, default=0.0)
    ap.add_argument("--steer-v", type=float, default=0.0)
    ap.add_argument("--element-pattern", choices=["isotropic", "cos^q"],
                    default="isotropic")
    ap.add_argument("--element-q", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--move-budget", type=int, default=4000)
    ap.add_argument("--max-seconds", type=float, default=150.0)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--runid", default=None,
                    help="output subdirectory name (default derived from spec)")
    args = ap.parse_args()

    spec: Dict[str, Any] = {
        "aperture_diameter_lambda": args.aperture_diameter,
        "grid_spacing_lambda": args.grid_spacing,
        "aperture_shape": args.shape,
        "max_sidelobe_db": args.sll_target,
        "steer": (args.steer_u, args.steer_v),
        "element_pattern": args.element_pattern,
        "element_q": args.element_q,
        "seed": args.seed,
        "move_budget": args.move_budget,
        "max_seconds": args.max_seconds,
    }
    if args.n_elements is not None:
        spec["n_elements"] = args.n_elements
    else:
        spec["fill_fraction"] = (args.fill_fraction
                                 if args.fill_fraction is not None else 0.5)

    if args.runid is not None:
        runid = args.runid
    else:
        n_tag = (f"n{args.n_elements}" if args.n_elements is not None
                 else f"fill{int(round(spec['fill_fraction'] * 100)):03d}")
        runid = f"ap{args.aperture_diameter:g}_{n_tag}_seed{args.seed}"

    metrics = run_case(spec, Path(args.outdir), runid)
    print(yaml_io.dumps(_json_safe({
        "runid": runid,
        "n_elements": metrics["n_elements"],
        "fill_fraction_pct": metrics["fill_fraction_pct"],
        "peak_sll_db": metrics["peak_sll_db"],
        "target_met": metrics["target_met"],
        "directivity_dbi": metrics["directivity_dbi"],
        "hpbw_u_deg": metrics["hpbw_u_deg"],
    })))


if __name__ == "__main__":
    main()
