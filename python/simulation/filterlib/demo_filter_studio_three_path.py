"""Experimental demonstration: three phased paths (2.4 GHz ISM band) versus negative controls.

For every optimizer seed this runs the Filter Studio headline preset (three phased two-resonator paths between
a designable quarter-wave divider and combiner, scored worst case over the nominal board and 14 substrate/etch
corners) through :func:`filterlib.branched_studio.run_search` with both negative controls, plus contrasts that use
the same wall-clock budget:

* the same spec with the old drawn cross coupling kept, and a design-level ablation that removes that line;
* the nominal-only preset (corners reported, not scored), with its controls;
* optionally a shorter-budget headline search (budget sensitivity).

Every retained design is re-checked on a 4x grid, by :func:`branched_studio.tolerance_monte_carlo` and by
:func:`branched_studio.condition_diagnostics` (binding mask row, path shares at every condition, loss sensitivity).  The
folder gets the spec, budget, best and control candidates of the first seed, Touchstone, geometry YAML/SVG, a
per-seed ``summary.yaml`` and a README whose numbers are all read from those YAML results.

Run from ``python/simulation``::

    python -m filterlib.demo_filter_studio_three_path --output <dir> --seeds 1,2,3,4,5,6 --workers 6

``--refresh-diagnostics`` adds the report-only condition diagnostics to an existing folder's headline designs and
controls (designs and searches unchanged), refreshes the stored story text and rewrites the README.

``--site-fixture <path>`` writes the Filter Studio page test fixture from an existing folder (the first seed's
headline and controls re-evaluated on a 101-point grid).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
from metaclaw_core import yaml_io
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

if __name__ == "__main__":
    # One BLAS thread per worker: the searches are wall-clock limited and run side by side.
    for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

from . import branched_studio as studio  # noqa: E402

PRESET_ID = studio.HEADLINE_PRESET_ID
NOMINAL_ONLY_ID = studio.NOMINAL_ONLY_PRESET_ID
DENSE_FACTOR = 4
FIXTURE_POINTS = 101
CROSS_COUPLING = {"a": {"path": 1, "resonator": 1}, "b": {"path": 2, "resonator": 1}}
KINDS = ("headline", "cross", "nominal_only", "short")


def _preset(preset_id: str = PRESET_ID) -> dict[str, Any]:
    for item in studio.presets()["presets"]:
        if item["id"] == preset_id:
            return item
    raise KeyError(preset_id)


def _dense(spec: dict[str, Any]) -> dict[str, Any]:
    dense = copy.deepcopy(spec)
    dense["points"] = min(1601, (spec["points"] - 1) * DENSE_FACTOR + 1)
    return studio.normalize_spec(dense)


def cross_variant_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """The headline spec with the drawn inter-path cross coupling (path 2 resonator 2 to path 3 resonator 2) kept."""
    variant = copy.deepcopy(spec)
    variant["topology"]["cross_couplings"] = [copy.deepcopy(CROSS_COUPLING)]
    return studio.normalize_spec(variant)


# ---------------------------------------------------------------------------
# Compact records
# ---------------------------------------------------------------------------

def corner_short(deltas: dict[str, float] | None) -> str:
    """Compact corner name from its deltas, e.g. ``er -0.05, h -5 %, etch -13 um``."""
    if not deltas or not any(deltas.get(k) for k in ("er_delta", "h_fraction", "etch_mm")):
        return "nominal"
    parts = []
    if deltas.get("er_delta"):
        parts.append(f"er {deltas['er_delta']:+g}")
    if deltas.get("h_fraction"):
        parts.append(f"h {100 * deltas['h_fraction']:+g} %")
    if deltas.get("etch_mm"):
        parts.append(f"etch {1000 * deltas['etch_mm']:+g} um")
    return ", ".join(parts)


def _violation_margin(item: dict[str, Any]) -> float:
    if "margin_db" in item:
        return float(item["margin_db"])
    if item["kind"] in ("passband_s21", "path_power"):
        return float(item["value_db"] - item["limit_db"])
    if item["kind"] == "geometry":
        return -float(item["value_db"])
    return float(item["limit_db"] - item["value_db"])


def verdict(candidate: dict[str, Any]) -> str:
    """``meets`` (strictly feasible), ``meets mask; ...`` (mask met everywhere scored, another limit missed) or ``fails``."""
    if candidate["feasible"]:
        return "meets"
    if candidate["mask_margin_db"] < 0:
        return "fails"
    reasons = []
    kinds = {item["kind"] for item in candidate["violations"]}
    if "path_power" in kinds:
        reasons.append(f"path floor missed by {candidate['objective'].get('path_power_deficit_percent', 0.0):.2f} "
                       "percentage points")
    if "geometry" in kinds:
        reasons.append("layout not drawable")
    return "meets mask; " + ("; ".join(reasons) if reasons else "infeasible")


def _bound_hits(spec: dict[str, Any], design: dict[str, Any]) -> list[str]:
    ctx = studio._context(spec)
    x = studio._row_from_design(ctx, design)
    span = ctx.hi - ctx.lo
    hits = []
    for i, param in enumerate(ctx.params):
        if param.name.endswith(".tap_fraction"):
            continue
        if abs(x[i] - ctx.lo[i]) <= 1e-6 * span[i] or abs(x[i] - ctx.hi[i]) <= 1e-6 * span[i]:
            hits.append(param.name)
    return hits


def compact(candidate: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Everything the README needs from one candidate, without response curves or copper polygons."""
    objective = candidate["objective"]
    report = candidate["robustness"]
    violations = sorted(candidate["violations"], key=_violation_margin)
    gaps = [float(v) for k, v in candidate["design"].items() if k.endswith("gap_mm")]
    return {
        "id": candidate["id"], "label": candidate["label"], "source": candidate["source"],
        "verdict": verdict(candidate), "feasible": candidate["feasible"], "fitness": candidate["fitness"],
        "mask_margin_db": candidate["mask_margin_db"],
        "objective": {k: objective.get(k) for k in ("mode", "nominal_margin_db", "worst_corner_margin_db", "worst_corner",
                                                    "worst_corner_deltas", "condition_margins_db", "min_path_power_fraction",
                                                    "min_path_power_share", "path_power_deficit_percent")},
        "conditions": objective["corners_evaluated"],
        "robustness": {"worst_margin_db": report["worst_margin_db"], "worst_corner": report.get("worst_corner"),
                       "worst_corner_deltas": report.get("worst_corner_deltas"),
                       "all_corners_meet_mask": report["all_corners_meet_mask"], "in_objective": report["in_objective"],
                       "corners": [{k: row.get(k) for k in ("corner", "er_delta", "h_fraction", "etch_mm", "mask_margin_db")}
                                   for row in report["corners"]]},
        "violations_count": len(violations),
        "violations_worst": [dict(item, margin=round(_violation_margin(item), 6)) for item in violations[:5]],
        "metrics": candidate["metrics"],
        "divider": {k: candidate["divider"].get(k) for k in ("split_percent", "nominal_split_percent_from_impedance",
                                                             "branch_impedance_ohm", "branch_length_mm")},
        "phase_deg": [p["phase_line_deg_at_center"] for p in candidate["paths"]],
        "phase_line_length_mm": [p["phase_line_length_mm"] for p in candidate["paths"]],
        "cross_couplings": candidate["cross_couplings"],
        "layout_feasible": candidate["geometry"]["layout_feasible"],
        "board_mm": candidate["geometry"]["board"],
        "min_gap_mm": min(gaps) if gaps else None,
        "gaps_below_0p2_mm": sorted(round(g, 4) for g in gaps if g < 0.2),
        "parameters_at_bounds": _bound_hits(spec, candidate["design"]),
        "budget_complete": candidate.get("budget_complete"),
        "design": candidate["design"],
    }


def _postcheck(candidate: dict[str, Any], spec: dict[str, Any], monte_carlo: bool = True) -> dict[str, Any]:
    record = compact(candidate, spec)
    dense = studio.evaluate(_dense(spec), candidate["design"])
    record["dense"] = {"points": len(dense["frequencies_hz"]), "nominal_margin_db": dense["objective"]["nominal_margin_db"],
                       "mask_margin_db": dense["mask_margin_db"], "feasible": dense["feasible"],
                       "robustness_worst_margin_db": dense["robustness"]["worst_margin_db"]}
    if monte_carlo:
        record["monte_carlo"] = studio.tolerance_monte_carlo(spec, candidate["design"])
        record["diagnostics"] = studio.condition_diagnostics(spec, candidate["design"])
    return record


def refresh_diagnostics(folder: str | Path) -> dict[str, Any]:
    """Add :func:`branched_studio.condition_diagnostics` to every retained headline design and control in ``folder``.

    Report only: the stored designs, searches and margins are not changed (the diagnostics' own worst margin is
    checked against the stored one).  The stored story is replaced by the current preset story and the README is
    rewritten.
    """
    folder = Path(folder)
    spec = studio.normalize_spec(_load(folder, "spec.yaml"))
    controls = [cspec for _, cspec in studio.control_specs(spec)]
    summary = _load(folder, "summary.yaml")
    for task in summary["headline"]:
        for record, rspec in [(task["best"], spec)] + list(zip(task["controls"], controls)):
            diag = studio.condition_diagnostics(rspec, record["design"])
            if abs(diag["worst_margin_db"] - record["mask_margin_db"]) > 1e-3:
                raise RuntimeError(f"seed {task['seed']} {record['label']}: diagnostics worst margin "
                                   f"{diag['worst_margin_db']} differs from the stored {record['mask_margin_db']}")
            record["diagnostics"] = diag
    summary["diagnostics_added_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")
    _write_yaml(folder / "summary.yaml", summary)
    search_doc = _load(folder, "search.yaml")
    search_doc["story"] = _preset().get("story")
    _write_yaml(folder / "search.yaml", search_doc)
    write_readme(folder)
    return summary


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def _search(tag: str, spec: dict[str, Any], search: dict[str, Any], quiet: bool) -> dict[str, Any]:
    last = {"t": -1e9}

    def progress(event: dict[str, Any]) -> None:
        now = time.monotonic()
        if quiet or now - last["t"] < 30.0:
            return
        last["t"] = now
        print(f"[{tag}] {event['phase']:8s} gen {event['generation']:5d} evals {event['evaluations']:7d} "
              f"job t {event.get('job_elapsed_s', event['elapsed_s']):7.1f}s best fitness {event['best_fitness']:.4g}",
              flush=True)

    return studio.run_search(spec, search, progress, threading.Event())


def run_task(kind: str, seed: int, *, max_seconds: float | None = None, short_seconds: float = 100.0,
             quiet: bool = False) -> dict[str, Any]:
    """One search job (with post-checks) of the demonstration; ``kind`` is one of ``KINDS``."""
    started = time.monotonic()
    headline = _preset()
    spec = studio.normalize_spec(headline["spec"])
    search = dict(headline["search"], seed=int(seed))
    if max_seconds:
        search["max_seconds"] = float(max_seconds)
    tag = f"{kind} seed {seed}"
    if kind == "headline":
        search["include_controls"] = True
        result = _search(tag, spec, search, quiet)
        out = {"best": _postcheck(result["best"], spec),
               "controls": [_postcheck(c, c["control_spec"]) for c in result["controls"]],
               "control_runs": result["control_runs"], "controls_budget_complete": result["controls_budget_complete"],
               "full_best": result["best"], "full_controls": result["controls"]}
    elif kind == "cross":
        spec = cross_variant_spec(spec)
        search["include_controls"] = False
        result = _search(tag, spec, search, quiet)
        ablation = studio.cross_coupling_ablation(spec, result["best"]["design"])
        out = {"best": _postcheck(result["best"], spec, monte_carlo=False),
               "ablation": {"conditions": ablation["conditions"], "max_abs_s21_change_db": ablation["max_abs_s21_change_db"],
                            **{key: {k: ablation[key][k] for k in ("mask_margin_db", "worst_corner_margin_db",
                                                                    "condition_margins_db")}
                               for key in ("with_cross", "without_cross")}}}
    elif kind == "nominal_only":
        nominal = _preset(NOMINAL_ONLY_ID)
        spec = studio.normalize_spec(nominal["spec"])
        search = dict(nominal["search"], seed=int(seed), include_controls=True)
        if max_seconds:
            search["max_seconds"] = float(max_seconds)
        result = _search(tag, spec, search, quiet)
        out = {"best": _postcheck(result["best"], spec),
               "controls": [_postcheck(c, c["control_spec"], monte_carlo=False) for c in result["controls"]],
               "control_runs": result["control_runs"], "controls_budget_complete": result["controls_budget_complete"]}
    elif kind == "short":
        search["include_controls"] = False
        search["max_seconds"] = float(short_seconds)
        result = _search(tag, spec, search, quiet)
        out = {"best": _postcheck(result["best"], spec, monte_carlo=False)}
    else:
        raise ValueError(f"unknown task kind {kind!r}")
    out.update(kind=kind, seed=int(seed), spec=spec, search=result["search"], status=result["status"],
               evaluations=result["evaluations"], objective=result["objective"], elapsed_s=result["elapsed_s"],
               wall_s=round(time.monotonic() - started, 3))
    print(f"[{tag}] done in {out['wall_s']:.0f} s: {out['best']['verdict']} (nominal "
          f"{out['best']['objective']['nominal_margin_db']:+.3f} dB, worst {out['best']['mask_margin_db']:+.3f} dB), "
          f"{result['evaluations']} evaluations", flush=True)
    return out


def _worker(args: tuple[str, int, float | None, float]) -> dict[str, Any]:
    kind, seed, max_seconds, short_seconds = args
    return run_task(kind, seed, max_seconds=max_seconds, short_seconds=short_seconds)


def run_demo(output: str | Path, seeds: tuple[int, ...] = (1,), workers: int = 1, max_seconds: float | None = None,
             contrast_seeds: tuple[int, ...] | None = None, short_seeds: tuple[int, ...] = (),
             short_seconds: float = 100.0) -> dict[str, Any]:
    """Run every task (headline with controls per seed, contrasts) and write the artifact folder."""
    contrast_seeds = tuple(seeds) if contrast_seeds is None else tuple(contrast_seeds)
    tasks = ([("headline", s, max_seconds, short_seconds) for s in seeds]
             + [("cross", s, max_seconds, short_seconds) for s in contrast_seeds]
             + [("nominal_only", s, max_seconds, short_seconds) for s in contrast_seeds]
             + [("short", s, max_seconds, short_seconds) for s in short_seeds])
    started = time.monotonic()
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            done = list(pool.map(_worker, tasks))
    else:
        done = [_worker(task) for task in tasks]
    runs = {"seeds": list(seeds), "contrast_seeds": list(contrast_seeds), "short_seeds": list(short_seeds),
            "short_seconds": short_seconds, "workers": workers, "wall_s": round(time.monotonic() - started, 1),
            "tasks": done}
    write_artifacts(runs, Path(output))
    return runs


# ---------------------------------------------------------------------------
# Artifact files
# ---------------------------------------------------------------------------

def _write_yaml(path: Path, value: Any) -> None:
    yaml_io.write_yaml(path, studio._artifact_data(value), overwrite=True)


def write_artifacts(runs: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    tasks = runs["tasks"]
    by = lambda kind: sorted((t for t in tasks if t["kind"] == kind), key=lambda t: t["seed"])
    headlines = by("headline")
    primary = headlines[0]
    spec = primary["spec"]
    preset = _preset()
    _write_yaml(output / "spec.yaml", spec)
    _write_yaml(output / "search.yaml", {
        "preset": PRESET_ID, "search": primary["search"], "seeds": runs["seeds"], "workers": runs["workers"],
        "controls": [c["label"] for c in primary["full_controls"]],
        "contrasts": {"cross_coupled_variant": {"seeds": runs["contrast_seeds"], "cross_couplings": [CROSS_COUPLING]},
                      "nominal_only_preset": {"preset": NOMINAL_ONLY_ID, "seeds": runs["contrast_seeds"]},
                      "short_budget": {"seeds": runs["short_seeds"], "max_seconds": runs["short_seconds"]}},
        "evaluations_warning_below": preset.get("evaluations_warning_below"),
        "story": preset.get("story"), "engine": studio.STUDIO_VERSION,
        "host": {"cpu_count": os.cpu_count(),
                 "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
        "wall_s": runs["wall_s"]})
    best = primary["full_best"]
    _write_yaml(output / "best_candidate.yaml", best)
    controls = []
    for control in primary["full_controls"]:
        item = dict(control)
        item.pop("control_spec", None)
        controls.append(item)
    _write_yaml(output / "control_candidates.yaml", {"controls": controls,
                                                    "control_specs": [c["control_spec"] for c in primary["full_controls"]]})
    (output / "best.s2p").write_bytes(studio.export_candidate(spec, best, "s2p")[0])
    for i, control in enumerate(primary["full_controls"]):
        (output / f"control{i + 1}.s2p").write_bytes(studio.export_candidate(control["control_spec"], control, "s2p")[0])
    _write_yaml(output / "best_geometry.yaml", best["geometry"])
    (output / "best_layout.svg").write_bytes(studio.export_candidate(spec, best, "svg")[0])
    slim = lambda t: {k: v for k, v in t.items() if k not in ("full_best", "full_controls", "spec")}
    summary = {"generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds"),
               "engine": studio.STUDIO_VERSION, "headline": [slim(t) for t in headlines],
               "cross_coupled_variant": [slim(t) for t in by("cross")],
               "nominal_only": [slim(t) for t in by("nominal_only")], "short_budget": [slim(t) for t in by("short")]}
    _write_yaml(output / "summary.yaml", summary)
    write_readme(output)


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------

def _record_path(folder: Path, name: str) -> Path:
    canonical = folder / name
    return canonical if canonical.exists() else canonical.with_suffix(".json")


def _load(folder: Path, name: str) -> Any:
    """Read canonical YAML or explicitly import a historical flow document.

    An existing canonical file is authoritative, including when invalid. The
    legacy original is read without modification; there is no JSON writer.
    """
    return yaml_io.read_yaml(_record_path(folder, name))


def _db(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:+.{digits}f}"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None, digits: int = 0) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f} %"


def _span(values: list[float], fmt=_db, unit: str = " dB") -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    lo, hi = min(values), max(values)
    return f"{fmt(lo)}{unit}" if fmt(lo) == fmt(hi) else f"{fmt(lo)} to {fmt(hi)}{unit}"


def _pct_span(values: list[float]) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    lo, hi = round(100 * min(values)), round(100 * max(values))
    return f"{lo} %" if lo == hi else f"{lo}-{hi} %"


def _nominal(record: dict[str, Any]) -> float:
    return record["objective"]["nominal_margin_db"]


def _worst(record: dict[str, Any]) -> float:
    """Worst margin over nominal and every reported corner (scored or not)."""
    reported = record["robustness"]["worst_margin_db"]
    return min(record["mask_margin_db"], reported) if reported is not None else record["mask_margin_db"]


def _worst_label(record: dict[str, Any]) -> str:
    if record["objective"]["mode"] == "worst_case":
        return corner_short(record["objective"]["worst_corner_deltas"])
    if record["robustness"]["worst_margin_db"] is not None and record["robustness"]["worst_margin_db"] < _nominal(record):
        return corner_short(record["robustness"]["worst_corner_deltas"])
    return "nominal"


def _mc(record: dict[str, Any], amplitude: float | None = None) -> float | None:
    mc = record.get("monte_carlo")
    if not mc:
        return None
    if amplitude is None:
        return mc["substrate_and_etch"]["pass_fraction"]
    return next((row["pass_fraction"] for row in mc["with_length_errors"] if abs(row["length_error_mm"] - amplitude) < 1e-9),
                None)


def _rows_text(heads: list[dict[str, Any]], control: int, which: str) -> str:
    """Distinct binding mask rows (by name) of one control over the retained seeds, e.g. ``passband S21 or ...``."""
    names = []
    for t in heads:
        binding = ((t["controls"][control].get("diagnostics") or {}).get("binding") or {}).get(which)
        if binding:
            name = ROW_NAMES.get(binding["row"], binding["row"])
            if name not in names:
                names.append(name)
    return " or ".join(names) if names else "an unreported mask row"


def headline_ranges(summary: dict[str, Any]) -> dict[str, Any]:
    """Measured ranges quoted by the README and by the preset story (checked by the studio tests)."""
    heads = summary["headline"]
    controls = lambda i: [t["controls"][i] for t in heads]
    nominal_only = [t["best"] for t in summary["nominal_only"]]
    return {
        "seeds": len(heads),
        "headline_mask_met": sum(t["best"]["mask_margin_db"] >= 0 for t in heads),
        "headline_strict": sum(bool(t["best"]["feasible"]) for t in heads),
        "headline_worst_db": [t["best"]["mask_margin_db"] for t in heads],
        "headline_nominal_db": [_nominal(t["best"]) for t in heads],
        "cascade_worst_db": [c["mask_margin_db"] for c in controls(0)],
        "cascade_nominal_db": [_nominal(c) for c in controls(0)],
        "ablation_worst_db": [c["mask_margin_db"] for c in controls(1)],
        "ablation_nominal_db": [_nominal(c) for c in controls(1)],
        "nominal_only_nominal_db": [_nominal(r) for r in nominal_only],
        "nominal_only_worst_db": [_worst(r) for r in nominal_only],
        "evaluations": [t["evaluations"] for t in heads],
        "strongest_path_over_limit_db": [t["best"]["metrics"]["stopband_strongest_path_over_limit_db"] for t in heads],
        "passband_min_path_share": [t["best"]["metrics"]["passband_min_path_power_share"] for t in heads],
        "all_conditions_min_path_share": [((t["best"].get("diagnostics") or {}).get("passband_min_path_share_all_conditions")
                                           or {}).get("share") for t in heads],
        "loss_worst_db": {case["case"]: [next(c["worst_margin_db"] for c in t["best"]["diagnostics"]["loss"]
                                              if c["case"] == case["case"]) for t in heads]
                          for case in (heads[0]["best"].get("diagnostics") or {}).get("loss", [])},
    }


ROW_NAMES = {"passband_s21": "passband S21", "passband_s11": "passband S11", "passband_dissipation": "passband dissipation",
             "passband_group_delay_ripple": "group-delay ripple", "stopband_s21": "stopband S21"}


def _row_name(binding: dict[str, Any] | None) -> str:
    if not binding:
        return "n/a"
    where = "" if binding.get("frequency_hz") is None else f" at {binding['frequency_hz'] / 1e9:.3f} GHz"
    return f"{ROW_NAMES.get(binding['row'], binding['row'])}{where}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def write_readme(folder: str | Path) -> str:
    """(Re)write README.md from the YAML results stored in ``folder``; returns the text."""
    folder = Path(folder)
    spec = _load(folder, "spec.yaml")
    search_doc = _load(folder, "search.yaml")
    best = _load(folder, "best_candidate.yaml")
    summary = _load(folder, "summary.yaml")
    search = search_doc["search"]
    heads = summary["headline"]
    cross = summary["cross_coupled_variant"]
    nominal_only = summary["nominal_only"]
    short = summary["short_budget"]
    ranges = headline_ranges(summary)
    warn_below = search_doc.get("evaluations_warning_below")
    mask, topo = spec["mask"], spec["topology"]
    pb = mask["passbands"][0]
    corners = spec["robustness"]["corners"]
    n_seeds = len(heads)
    control_labels = search_doc["controls"]
    all_designs = [t["best"] for t in heads] + [c for t in heads for c in t["controls"]]
    dense_same = all((r["mask_margin_db"] >= 0) == (r["dense"]["mask_margin_db"] >= 0) for r in all_designs)
    dense_gap = max(abs(r["mask_margin_db"] - r["dense"]["mask_margin_db"]) for r in all_designs)
    budgets_complete = all(t["controls_budget_complete"] for t in heads)
    controls_fail = all(c["mask_margin_db"] < 0 for t in heads for c in t["controls"])
    short_evals = [t["evaluations"] for t in heads if warn_below and t["evaluations"] < warn_below]
    lines = [
        "# Filter Studio demonstration: three phased paths vs. controls (2.4 GHz ISM band)",
        "",
        f"Generated {summary['generated_at']} by `python -m filterlib.demo_filter_studio_three_path` (run from "
        f"`python/simulation`, engine `{summary['engine']}`, {search_doc['workers']} worker processes with one BLAS thread "
        "each). Every value below is read from the saved results in this folder.",
        "",
        "## Story",
        "",
        search_doc.get("story") or "",
        "",
        "## Question",
        "",
        "Can three phased two-resonator paths between a designable divider and a combiner meet a 2.4 GHz ISM bandpass",
        "mask at the nominal board and at every laminate/etch tolerance corner, with bounded loss and every path",
        "carrying power at band centre, when the same six resonators in an in-line cascade, or the same three paths",
        "with a fixed equal divider and no phase lines, cannot under the same objective, optimizer and budget?",
        "",
        "## Exact specification (`spec.yaml`)",
        "",
        f"- Substrate: er {spec['substrate']['er']}, h {spec['substrate']['h_mm']} mm, tan_d {spec['substrate']['tan_d']}, "
        f"copper {spec['substrate']['t_um']} um, sigma {spec['substrate']['sigma_s_per_m']:.3g} S/m; ports {spec['z0_ohm']:g} ohm.",
        f"- Grid: {spec['f_start_hz'] / 1e9:.3f}-{spec['f_stop_hz'] / 1e9:.3f} GHz, {spec['points']} points plus the mask band edges.",
        f"- Passband {pb['start_hz'] / 1e9:.4f}-{pb['stop_hz'] / 1e9:.4f} GHz: S21 >= {pb['min_s21_db']:g} dB, "
        f"S11 <= {pb['max_s11_db']:g} dB and at most {100 * pb['max_dissipated_fraction']:g} % of the power dissipated "
        "(1 - |S11|^2 - |S21|^2) at every sample.",
    ]
    for band in mask["stopbands"]:
        lines.append(f"- Stopband {band['start_hz'] / 1e9:.3f}-{band['stop_hz'] / 1e9:.3f} GHz: S21 <= {band['max_s21_db']:g} dB.")
    edge_gaps = [pb["start_hz"] - b["stop_hz"] if b["stop_hz"] <= pb["start_hz"] else b["start_hz"] - pb["stop_hz"]
                 for b in mask["stopbands"]]
    lines.append(f"- The stopbands start {min(edge_gaps) / 1e6:.1f}-{max(edge_gaps) / 1e6:.1f} MHz from the passband edges. "
                 "This mask replaced the earlier headline mask (2.40-2.50 GHz with S21 >= -6 dB and S11 <= -10 dB, "
                 "S21 <= -45 dB below 2.34 and above 2.56 GHz), whose design met it only on the nominal board.")
    lines += [
        f"- Headline topology: {topo['paths']} paths with {topo['resonators_per_path']} resonators, divider "
        f"`{topo['divider']['mode']}`, phase `{topo['phase']['mode']}`, no cross coupling; every path must carry at least "
        f"{100 * topo['min_path_power_fraction']:g} % of the net real power at the divider at band centre.",
        f"- Objective `{spec['robustness']['mode']}`: the fitness is the worst of the nominal board and {len(corners)} corners "
        f"(er +-{studio.TOLERANCE_ER:g}, h +-{100 * studio.TOLERANCE_H_FRACTION:g} %, etch +-{1000 * studio.TOLERANCE_ETCH_MM:g} um "
        "on every strip width with the opposite change on every gap; each alone and all eight combinations; drawn lengths held).",
        f"- Bounds shared by every topology: strip widths {studio.WIDTH_MIN_MM}-{studio.WIDTH_MAX_MM} mm, gaps "
        f"{studio.GAP_MIN_MM}-{studio.GAP_MAX_MM} mm, coupled-section and branch lengths {studio.SECTION_LENGTH_SCALE[0]}-"
        f"{studio.SECTION_LENGTH_SCALE[1]} x the quarter guided wavelength at band centre, phase lines 0-360 deg; every design "
        f"must also be drawable (no overlaps, gaps >= {studio.GAP_MIN_MM} mm).",
        "",
        "## Budget, seeds and controls (`search.yaml`)",
        "",
        f"Each search used population {search['population']}, at most {search['generations']} generations and "
        f"{search['max_seconds']:g} s wall time, whichever ended first (seeded adaptive differential evolution with "
        "least-squares polishing, identical code for every topology). Seeds: "
        f"{', '.join(str(t['seed']) for t in heads)}. Controls come from `branched_studio.control_specs` with the same spec, "
        f"objective, bounds, budget and seed: {'; '.join(control_labels)}. The equal-split control fixes the divider at "
        f"{topo['paths']} quarter-wave branches of {spec['z0_ohm'] * math.sqrt(topo['paths']):.1f} ohm with no phase lines, so it "
        "loses the divider's impedance level and branch lengths as well as its split ratio. Evaluation counts depend on the host and its load; "
        f"a headline search below {warn_below:,} evaluations is flagged.",
        "",
        "## Verdict",
        "",
        ("Verdict (quasi-static circuit model; worst case over the nominal board and "
         f"{len(corners)} substrate/etch corners): " + "; ".join([
             (f"the headline met the mask at nominal and every corner for {ranges['headline_mask_met']} of {n_seeds} seeds "
              f"(worst-corner margin {_span(ranges['headline_worst_db'])}, nominal {_span(ranges['headline_nominal_db'])}), "
              f"and was strictly feasible (also the {100 * topo['min_path_power_fraction']:g} % path floor and a drawable "
              f"layout) for {ranges['headline_strict']} of {n_seeds}"),
             (f"the in-line cascade failed for every seed (worst corner {_span(ranges['cascade_worst_db'])}, nominal "
              f"{_span(ranges['cascade_nominal_db'])})" if all(v < 0 for v in ranges["cascade_worst_db"]) else
              "the in-line cascade met the mask for at least one seed"),
             (f"the equal-split, no-phase ablation failed for every seed (worst corner {_span(ranges['ablation_worst_db'])}, "
              f"nominal {_span(ranges['ablation_nominal_db'])})" if all(v < 0 for v in ranges["ablation_worst_db"]) else
              "the equal-split, no-phase ablation met the mask for at least one seed"),
             ("the 4x-grid re-check gave the same verdict for every design" if dense_same else
              "the 4x-grid re-check changed the verdict for at least one design"),
             "every control ran its full budget" if budgets_complete else "at least one control was stopped early",
             (f"every headline search used at least {warn_below:,} evaluations" if not short_evals else
              f"{len(short_evals)} headline searches used fewer than {warn_below:,} evaluations"),
         ]) + f". Sampled and 4x-grid worst margins differ by at most {dense_gap:.3f} dB."),
        "",
    ]
    lines += _table(
        ["seed", "headline verdict", "headline nominal dB", "headline worst dB", "headline worst corner",
         "cascade nominal dB", "cascade worst dB", "equal split, no phase nominal dB", "equal split, no phase worst dB",
         "headline evaluations"],
        [[str(t["seed"]), t["best"]["verdict"], _db(_nominal(t["best"])), _db(t["best"]["mask_margin_db"]),
          _worst_label(t["best"]), _db(_nominal(t["controls"][0])), _db(t["controls"][0]["mask_margin_db"]),
          _db(_nominal(t["controls"][1])), _db(t["controls"][1]["mask_margin_db"]), f"{t['evaluations']:,}"]
         for t in heads])
    lines += [
        "",
        "Margins are the minimum signed distance to the mask over all sampled points and mask rows (>= 0 meets); "
        "\"worst\" is the minimum over the nominal board and every corner. \"meets\" means strictly feasible; "
        "\"meets mask; ...\" names the other limit that was missed.",
        "",
        "## Per-seed metrics (nominal board)",
        "",
    ]
    rows = []
    for t in heads:
        for name, r in [("headline", t["best"])] + list(zip(("cascade", "equal split, no phase"), t["controls"])):
            m = r["metrics"]
            rows.append([str(t["seed"]), name, r["verdict"], _db(_nominal(r)), _db(r["mask_margin_db"]),
                         _num(m["min_passband_s21_db"]), _num(m["worst_passband_s11_db"], 1),
                         _pct(m["passband_max_dissipated_fraction"]), _num(m["passband_group_delay_ripple_ns"]),
                         _num(m["stopband_cancellation_depth_db"], 1), _db(m.get("stopband_strongest_path_over_limit_db"), 1),
                         ", ".join(f"{v:.1f}" for v in r["divider"]["split_percent"]),
                         _pct(m.get("passband_min_path_power_share"), 1),
                         f"{r['board_mm']['width_mm']:.0f} x {r['board_mm']['height_mm']:.0f}", _num(r["min_gap_mm"], 3)])
    lines += _table(["seed", "design", "verdict", "nominal dB", "worst dB", "min passband S21 dB", "worst passband S11 dB",
                     "max passband dissipated", "passband GD ripple ns", "stopband cancellation dB",
                     "strongest path over stopband limit dB", "solved split %", "min passband path share", "board mm",
                     "min gap mm"], rows)
    lines += [
        "",
        "Solved split: net real power entering each path at the divider junction at band centre (negative = the path "
        "returns power). Min passband path share: the smallest such share at any passband sample. Stopband cancellation: "
        "largest ratio, over stopband samples, of the strongest single path's contribution at the combiner to the total "
        "output. Strongest path over stopband limit: how far that single path alone would exceed the stopband limit "
        "(> 0 means the stopband relies on cancellation by at least that much). The solved split is not the divider's "
        "impedance ratio: path loading moves it, so the equal-split control can show unequal solved shares.",
        "",
        "## Monte Carlo post-check (not a yield estimate)",
        "",
    ]
    mc_head = heads[0]["best"].get("monte_carlo") or {}
    mc_samples, mc_seed = mc_head.get("samples", "n/a"), mc_head.get("seed", "n/a")
    lines.append(f"{mc_samples} boards per design, er, h and etch drawn independently and uniformly inside the corner box "
                 f"(random seed {mc_seed}); the length columns add independent uniform errors of that size to every drawn "
                 "length on top of the same draws. A board passes when every mask row is met at every sample.")
    lines.append("")
    rows = []
    for t in heads:
        for name, r in [("headline", t["best"])] + list(zip(("cascade", "equal split, no phase"), t["controls"])):
            rows.append([str(t["seed"]), name, _pct(_mc(r)), _pct(_mc(r, 0.05)), _pct(_mc(r, 0.10))])
    lines += _table(["seed", "design", "box only", "box + +-0.05 mm lengths", "box + +-0.10 mm lengths"], rows)
    diag_heads = [t for t in heads if t["best"].get("diagnostics")]
    if diag_heads:
        cases = [c["case"] for c in diag_heads[0]["best"]["diagnostics"]["loss"]]
        lines += ["", "## Binding mask rows, path shares at every condition and loss sensitivity (report only)", "",
                  "`branched_studio.condition_diagnostics` re-solves the nominal board and every corner of each retained "
                  "design. \"Binding row\" is the mask row and sample that set the margin at nominal and at the worst "
                  "condition. \"Min path share, all conditions\" is the smallest net real power share of any path at any "
                  "passband sample and any condition (the 10 % floor is enforced only at band centre on the nominal board). "
                  "The corners hold conductor and dielectric loss nominal and model copper as smooth; the loss columns give "
                  "the worst margin over nominal plus every corner with conductor loss scaled by a surface roughness factor "
                  "K (sigma / K^2) or with tan_d scaled. The Hammerstad roughness factor at 2.44 GHz (skin depth about "
                  "1.34 um) is about 1.12 for 0.5 um rms copper and about 1.8 for 2 um rms copper.", ""]
        rows = []
        for t in diag_heads:
            for name, r in [("headline", t["best"])] + list(zip(("cascade", "equal split, no phase"), t["controls"])):
                d = r.get("diagnostics") or {}
                share = d.get("passband_min_path_share_all_conditions")
                by_case = {c["case"]: c["worst_margin_db"] for c in d.get("loss", [])}
                rows.append([str(t["seed"]), name, _row_name((d.get("binding") or {}).get("nominal")),
                             _row_name((d.get("binding") or {}).get("worst")),
                             "n/a" if not share else _pct(share["share"], 1)] + [_db(by_case.get(c)) for c in cases])
        lines += _table(["seed", "design", "binding row, nominal", "binding row, worst condition",
                         "min path share, all conditions", *[f"worst dB, {c}" for c in cases]], rows)
    lines += ["", "## Cross-coupling ablation", "",
              "The headline has no cross coupling. To test whether the drawn inter-path cross coupling of the earlier headline "
              "(path 2 resonator 2 to path 3 resonator 2) helps under this objective, the same spec with that line kept was "
              "searched with the same budget and seed; the line was then removed from the best design with every other "
              "dimension (tap segments included) unchanged.", ""]
    rows = []
    for t in cross:
        r, ab = t["best"], t["ablation"]
        rows.append([str(t["seed"]), r["verdict"], _db(_nominal(r)), _db(r["mask_margin_db"]), f"{t['evaluations']:,}",
                     _db(ab["without_cross"]["mask_margin_db"]), _db(ab["without_cross"]["worst_corner_margin_db"]),
                     _num(ab["max_abs_s21_change_db"])])
    lines += _table(["seed", "cross-coupled variant verdict", "variant nominal dB", "variant worst dB", "variant evaluations",
                     "line removed: nominal dB", "line removed: worst dB", "max abs S21 change dB"], rows)
    if cross:
        variant_met = sum(t["best"]["mask_margin_db"] >= 0 for t in cross)
        changes = [t["ablation"]["without_cross"]["worst_corner_margin_db"] - t["best"]["mask_margin_db"] for t in cross]
        head_by_seed = {t["seed"]: t["best"]["mask_margin_db"] for t in heads}
        paired = [t for t in cross if t["seed"] in head_by_seed]
        better = sum(t["best"]["mask_margin_db"] > head_by_seed[t["seed"]] for t in paired)
        variant_evaluations = _span([float(t["evaluations"]) for t in cross], fmt=lambda v: f"{v:,.0f}", unit="")
        lines += ["", (f"The cross-coupled variant met the mask at every corner for {variant_met} of {len(cross)} seeds (worst-corner "
                       f"margin {_span([t['best']['mask_margin_db'] for t in cross])}, {variant_evaluations} evaluations) against "
                       f"{ranges['headline_mask_met']} of {n_seeds} for the headline ({_span(ranges['headline_worst_db'])}); its worst "
                       f"case beat the headline of the same seed for {better} of {len(paired)} seeds. Removing its line changed the "
                       f"worst-corner margin by {_span(changes)}.")]
    lines += ["", "## Nominal-only contrast", "",
              f"Preset `{NOMINAL_ONLY_ID}`: the same spec scored on the drawn board only (the {len(corners)} corners are "
              "reported, not scored), with its own controls under that objective.", ""]
    rows = []
    for t in nominal_only:
        r = t["best"]
        rows.append([str(t["seed"]), r["verdict"], _db(_nominal(r)), _db(_worst(r)), _worst_label(r), _pct(_mc(r)),
                     _db(_nominal(t["controls"][0])), _db(_worst(t["controls"][0])), _db(_nominal(t["controls"][1])),
                     f"{t['evaluations']:,}"])
    lines += _table(["seed", "verdict (nominal objective)", "nominal dB (scored)", "worst of nominal + corners dB (reported)",
                     "worst corner", "MC box pass", "cascade nominal dB", "cascade worst dB (reported)",
                     "equal split, no phase nominal dB", "evaluations"], rows)
    if short:
        lines += ["", "## Budget sensitivity", "", "Headline searches without controls and with a shorter time budget.", ""]
        lines += _table(["seed", "budget s", "evaluations", "verdict", "nominal dB", "worst dB"],
                        [[str(t["seed"]), f"{t['search']['max_seconds']:g}", f"{t['evaluations']:,}", t["best"]["verdict"],
                          _db(_nominal(t["best"])), _db(t["best"]["mask_margin_db"])] for t in short])
    met = best["metrics"]
    split = best["divider"]["split_percent"]
    tz = ", ".join(f"{z / 1e9:.3f}" for z in met["transmission_zeros_hz"]) or "none"
    phases = ", ".join(f"path {p['index'] + 1} {p['phase_line_deg_at_center']:.1f} deg" for p in best["paths"])
    lines += [
        "",
        "## What the headline design is",
        "",
        f"Seed {heads[0]['seed']} (`best_candidate.yaml`, `best.s2p`, `best_layout.svg`): solved split "
        f"{', '.join(f'{v:.1f} %' for v in split)} at band centre; branch lines of "
        f"{', '.join(f'{z:.1f}' for z in best['divider']['branch_impedance_ohm'])} ohm; phase lines {phases}; sampled "
        f"transmission zeros near {tz} GHz; board {best['geometry']['board']['width_mm']:.1f} x "
        f"{best['geometry']['board']['height_mm']:.1f} mm. Minimum passband S21 {met['min_passband_s21_db']:.2f} dB; "
        f"{_pct(met['center_dissipated_fraction'])} of the input power is dissipated at band centre (passband worst "
        f"{_pct(met['passband_max_dissipated_fraction'])}); the smallest path share anywhere in the passband is "
        f"{_pct(met['passband_min_path_power_share'], 1)}; the strongest single path is "
        f"{met['stopband_strongest_path_over_limit_db']:.1f} dB above the stopband limit at worst (cancellation depth up "
        f"to {met['stopband_cancellation_depth_db']:.1f} dB, reached at a notch).",
        "",
        "Design basis: a symmetric degree-6 generalized Chebyshev response splits exactly into three synchronously tuned",
        "two-resonator paths, one of them sign-inverted (`test_three_path_pairing_reproduces_generalized_chebyshev_exactly`).",
        "The search seeds start from that decomposition and then adjust only physical dimensions, so the retained designs are",
        "not that ideal response. An in-line cascade of coupled-line resonators has no finite transmission zeros near the band",
        "in this model, and paths with a fixed equal divider and no phase lines lose most of that freedom. The tables above are the",
        "actual test.",
        "",
        "## Corner tables",
        "",
        "Margin in dB of the same drawn dimensions at each condition (lengths held).",
    ]
    for t in heads:
        lines += ["", f"Seed {t['seed']}:", ""]
        designs = [t["best"]] + t["controls"]
        rows = [["nominal"] + [_db(_nominal(r)) for r in designs]]
        for i, corner in enumerate(t["best"]["robustness"]["corners"]):
            rows.append([corner_short(corner)] + [_db(r["robustness"]["corners"][i]["mask_margin_db"]) for r in designs])
        lines += _table(["condition", "headline", *control_labels], rows)
    gaps = [g for t in heads for g in t["best"]["gaps_below_0p2_mm"]]
    at_bounds = sorted({name for t in heads for name in t["best"]["parameters_at_bounds"]})
    path_misses = [t for t in heads if t["best"]["mask_margin_db"] >= 0 and not t["best"]["feasible"]]
    miss_points = ", ".join(f"{t['best']['objective']['path_power_deficit_percent']:.2f}" for t in path_misses)
    short_misses = [t for t in short if t["best"]["mask_margin_db"] < 0]
    mc_box = [_mc(t["best"]) for t in heads]
    count = lambda v: f"{v:,.0f}"
    head_evaluations = _span([float(v) for v in ranges["evaluations"]], fmt=count, unit="")
    short_evaluations = _span([float(t["evaluations"]) for t in short], fmt=count, unit="")
    lines += [
        "",
        "## Files",
        "",
        "- `spec.yaml`, `search.yaml`: exact inputs, budget, contrasts and host notes.",
        "- `best_candidate.yaml`: seed-1 headline candidate (response, path contributions, dimensions, drawn geometry, fidelity).",
        "- `control_candidates.yaml`: seed-1 control candidates and their exact control specs.",
        "- `best.s2p`, `control1.s2p`, `control2.s2p`: Touchstone recomputed from the returned dimensions.",
        "- `best_geometry.yaml`, `best_layout.svg`: drawn copper in mm (DXF is available through `export_candidate`).",
        "- `summary.yaml`: every seed, design, contrast and post-check behind the tables (designs included, curves omitted).",
        "",
        "## Claim limits",
        "",
        "Computed, not built or measured.",
        "",
        "- Model: every response comes from a quasi-static circuit model of the drawn strip widths, gaps and lengths. No",
        "  full-wave simulation or prototype exists.",
        "- Not modelled: three-way junctions, bends, width steps, radiation, dispersion and stray coupling between separate",
        "  traces. These shift path phases and could move the notches, so a full-wave check is required before fabrication.",
        "",
        "Tolerance check:",
        "",
        f"- \"Tolerance limits\" means laminate permittivity +-{studio.TOLERANCE_ER:g}, thickness "
        f"+-{100 * studio.TOLERANCE_H_FRACTION:g} % and etch +-{1000 * studio.TOLERANCE_ETCH_MM:g} um, each alone and in all eight "
        f"combinations ({len(corners)} corners).",
        (f"- Over {n_seeds} search seeds, the margin at the worst corner was only {_span(ranges['headline_worst_db'])}."
         if min(ranges["headline_worst_db"]) >= 0 else
         f"- Over {n_seeds} search seeds, the margin at the worst corner ranged {_span(ranges['headline_worst_db'])}."),
        f"- This is not a yield estimate. In {mc_head.get('samples', 'n/a')} random boards drawn uniformly inside that box, "
        f"{sum(v == 1.0 for v in mc_box if v is not None)} of {n_seeds} retained headline designs passed every board "
        f"(pass fractions {_pct_span(mc_box)}). Adding independent +-0.05 mm errors to every drawn length left "
        f"{_pct_span([_mc(t['best'], 0.05) for t in heads])} passing; +-0.10 mm left "
        f"{_pct_span([_mc(t['best'], 0.10) for t in heads])}.",
        "- Length, placement and discontinuity errors are not among the corners.",
    ]
    if ranges["loss_worst_db"]:
        lines.append("- Loss is not in the corners: conductor and dielectric loss stay nominal and copper is modelled as smooth. "
                     "Re-solving nominal plus every corner gives a worst margin of " + "; ".join(
                         f"{_span(values)} with {case} ({sum(v < 0 for v in values)} of {len(values)} retained headline "
                         "designs fail)" for case, values in ranges["loss_worst_db"].items()) + ".")
    shares_all = [v for v in ranges["all_conditions_min_path_share"] if v is not None]
    pct1 = lambda values: _span(values, fmt=lambda v: f"{100 * v:.1f}", unit=" %")
    if shares_all:
        lines.append(f"- The {100 * topo['min_path_power_fraction']:g} % path power floor is enforced at band centre on the nominal "
                     f"board only; across the passband the weakest path carries {pct1(ranges['passband_min_path_share'])} "
                     f"on the nominal board and {pct1(shares_all)} over all conditions.")
    over = [v for v in ranges["strongest_path_over_limit_db"] if v is not None]
    if over and max(over) > 0:
        lines.append(f"- Stopband rejection still relies on cancellation between paths: the strongest single path alone is "
                     f"{_span(over, fmt=lambda v: f'{v:.1f}')} above the stopband limit, and unmodelled junction and bend phase "
                     "errors directly reduce that cancellation.")
    lines += [
        (f"- Several coupled gaps are {min(gaps):.3f}-{max(gaps):.3f} mm, close to the {studio.GAP_MIN_MM:.2f} mm fabrication floor."
         if gaps else f"- No coupled gap of a retained headline design is below 0.2 mm (floor {studio.GAP_MIN_MM:.2f} mm)."),
        (f"- Parameters at a bound in a retained headline design: {', '.join(at_bounds)} (a phase line at 0 deg is "
         "simply absent)." if at_bounds else "- No parameter of a retained headline design sits at a bound."),
        "",
        "Search:",
        "",
        f"- The search is time-limited ({head_evaluations} evaluations per {search['max_seconds']:g} s headline search on "
        f"the test machine, {search_doc['workers']} searches running side by side).",
        (f"- {len(path_misses)} of {n_seeds} seeds met the mask at every corner but missed the "
         f"{100 * topo['min_path_power_fraction']:g} % per-path power floor (by {miss_points} percentage points)."
         if path_misses else
         f"- Every seed that met the mask also met the {100 * topo['min_path_power_fraction']:g} % per-path power floor "
         "(at band centre, nominal board)."),
    ]
    if short:
        lines.append(
            f"- With a {short[0]['search']['max_seconds']:g} s budget, {len(short_misses)} of {len(short)} seeds missed the mask "
            f"({short_evaluations} evaluations, worst-corner margins {_span([t['best']['mask_margin_db'] for t in short])}); "
            "a slower host gets fewer evaluations and may fail.")
    lines += [
        "",
        "Controls:",
        "",
        "- They show that these two alternatives failed under this optimizer and budget, not that no expert design could pass."
        if controls_fail else "- At least one control met the mask in these runs (see the verdict table).",
        f"- The in-line cascade misses by only {_span([-v for v in ranges['cascade_nominal_db']], fmt=_num)} for the board as "
        f"drawn, on {_rows_text(heads, 0, 'nominal')}, and at its worst corner on {_rows_text(heads, 0, 'worst')}; its separation "
        f"from the headline therefore depends on the {pb['min_s21_db']:g} dB and {100 * pb['max_dissipated_fraction']:g} % "
        "passband loss limits as well as the stopband limit." if all(v < 0 for v in ranges["cascade_nominal_db"]) else
        f"- The in-line cascade's nominal margin was {_span(ranges['cascade_nominal_db'])}; it fails at the corners.",
        f"- The equal-split control fails at nominal on {_rows_text(heads, 1, 'nominal')} and at its worst corner on "
        f"{_rows_text(heads, 1, 'worst')}; it fixes the divider's impedance level and branch lengths as well as its split, so "
        "it does not isolate the split ratio.",
        "- Cross-coupled in-line, hairpin and stepped-impedance filters were not tried.",
        "",
        (f"Contrast: with a nominal-only search, the same topology shows {_span(ranges['nominal_only_nominal_db'])} of margin "
         f"on paper but misses by {_span([-v for v in ranges['nominal_only_worst_db']], fmt=_num)} at the worst corner "
         f"({'seed' if len(nominal_only) == 1 else 'seeds'} {', '.join(str(t['seed']) for t in nominal_only)})."
         if nominal_only and all(v < 0 for v in ranges["nominal_only_worst_db"]) else
         "Contrast: see the nominal-only table above."),
    ]
    nominal_cascade = [_nominal(t["controls"][0]) for t in nominal_only]
    if nominal_cascade and all(v >= 0 for v in nominal_cascade):
        lines[-1] += (f" Under that nominal-only objective the in-line cascade also meets the mask on the drawn board "
                      f"({_span(nominal_cascade)}), so the separation between the topologies is a robustness result.")
    lines.append("")
    text = "\n".join(lines)
    for name in ("spec.yaml", "search.yaml", "best_candidate.yaml", "control_candidates.yaml",
                 "best_geometry.yaml", "summary.yaml"):
        text = text.replace(name, _record_path(folder, name).name)
    (folder / "README.md").write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
# Site test fixture
# ---------------------------------------------------------------------------

def write_site_fixture(folder: str | Path, output: str | Path, points: int = FIXTURE_POINTS) -> dict[str, Any]:
    """Filter Studio page test fixture: the first seed's retained headline and controls re-evaluated on ``points``."""
    if Path(output).suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("New Filter Studio site fixtures require a .yaml or .yml output")
    folder = Path(folder)
    spec = copy.deepcopy(_load(folder, "spec.yaml"))
    spec["points"] = points
    spec = studio.normalize_spec(spec)
    best = _load(folder, "best_candidate.yaml")
    retained = _load(folder, "control_candidates.yaml")
    candidate = studio.evaluate(spec, best["design"])
    candidate.update(id="search-1", source="search", label="Search best")
    controls = []
    for item, control_spec in zip(retained["controls"], retained["control_specs"]):
        cspec = copy.deepcopy(control_spec)
        cspec["points"] = points
        cspec = studio.normalize_spec(cspec)
        evaluated = studio.evaluate(cspec, item["design"])
        evaluated.update(id=item["id"], source="control", label=item["label"], control_spec=cspec, budget_complete=True)
        controls.append(evaluated)
    preset = _preset()
    doc = {"_comment": (f"REAL ENGINE OUTPUT for unit tests: the retained seed-1 headline design of {studio.HEADLINE_ARTIFACT} "
                        f"and its two negative controls, re-evaluated by filterlib.branched_studio.evaluate "
                        f"({studio.STUDIO_VERSION}) on a {points}-point grid, written by `python -m "
                        "filterlib.demo_filter_studio_three_path --output <artifact> --site-fixture <this file>`. The preset "
                        "entry is branched_studio.presets() for the headline. Quasi-static model; full-wave validation not run."),
           "preset": preset, "spec": spec, "candidate": candidate, "controls": controls}
    _write_yaml(Path(output), doc)
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--contrast-seeds", default=None, help="seeds for the cross-coupled and nominal-only contrasts "
                                                               "(default: --seeds; empty string for none)")
    parser.add_argument("--short-seeds", default="", help="seeds for the shorter-budget headline search")
    parser.add_argument("--short-seconds", type=float, default=100.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--readme-only", action="store_true",
                        help="rewrite README.md from the YAML results already in --output")
    parser.add_argument("--refresh-diagnostics", action="store_true",
                        help="add condition diagnostics to the results already in --output and rewrite README.md")
    parser.add_argument("--site-fixture", type=Path, default=None,
                        help="write a .yaml Filter Studio page test fixture from the results already in --output")
    args = parser.parse_args(argv)
    parse = lambda text: tuple(int(s) for s in text.split(",") if s.strip())
    if args.readme_only or args.site_fixture or args.refresh_diagnostics:
        if args.refresh_diagnostics:
            refresh_diagnostics(args.output)
        if args.readme_only:
            write_readme(args.output)
        if args.site_fixture:
            write_site_fixture(args.output, args.site_fixture)
        return 0
    seeds = parse(args.seeds)
    contrast = None if args.contrast_seeds is None else parse(args.contrast_seeds)
    runs = run_demo(args.output, seeds, args.workers, args.max_seconds, contrast, parse(args.short_seeds), args.short_seconds)
    for task in runs["tasks"]:
        best = task["best"]
        print(f"{task['kind']} seed {task['seed']}: {best['verdict']}, nominal {best['objective']['nominal_margin_db']:+.3f} dB, "
              f"worst {best['mask_margin_db']:+.3f} dB, {task['evaluations']} evaluations")
    print(f"wrote {args.output} in {runs['wall_s']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
