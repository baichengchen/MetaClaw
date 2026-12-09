"""Deterministic calibrated rerun of the MetaClaw flagship filter.

The default invocation is deliberately no-launch::

    python python/simulation/filterlib/demo_calibrated_rerun.py

It loads ``output/filter_demo/calib/calib_hfss.yaml``, applies the fitted
electric/magnetic/mixed coupling curves through
``calibrate_couplings.apply_calibration()``, and *regenerates* the layout via
``realization.design_open_loop_filter``.  It never scales existing polygons.

The public ``--hfss`` path currently fails closed until this demo is connected
to the canonical, hash-bound HFSS adapter.  An explicitly injected runner is
retained for no-launch contract tests; with that seam, a second and final
validation is run only when the first extracted center-frequency shift has
magnitude greater than one percent.  That correction is another complete
``design_open_loop_filter`` call using a frequency-precompensated design spec;
it is not geometric scaling.

Fidelity labels used in every machine-readable and human-readable artifact:

``circuit-exact``
    Exact response of the synthesized normalized coupling-matrix circuit.
``calibrated-empirical-geometry``
    Deterministic microstrip mapping using the loaded HFSS-derived gap fits.
``compatibility-HFSS``
    Driven full-wave compatibility check of the exported geometry.  It is not
    a measurement result and does not make the circuit model full-wave exact.
"""

from __future__ import annotations

import argparse
import hashlib
from metaclaw_core import yaml_io
from filterlib.artifact_io import write_artifact, read_artifact_bytes, calibration_path as resolve_calibration_path
import math
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from filterlib import calibrate_couplings  # noqa: E402
from filterlib import demo_branched_filter as flagship  # noqa: E402
from filterlib import export as fexport  # noqa: E402
from filterlib import realization  # noqa: E402
from filterlib import response as fresponse  # noqa: E402
from filterlib import synthesis as fsynth  # noqa: E402
from filterlib.spec import FilterSpec  # noqa: E402
from touchstone_utils import parse_touchstone  # noqa: E402


REPO_ROOT = SIM_ROOT.parents[1]
DEFAULT_CALIBRATION_PATH = (
    REPO_ROOT / "output" / "filter_demo" / "calib" / "calib_hfss.yaml"
)
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "filter_demo" / "flagship-calibrated"

DEFAULT_FSTART_HZ = 1.8e9
DEFAULT_FSTOP_HZ = 3.2e9
DEFAULT_CIRCUIT_NPTS = 801
DEFAULT_HFSS_NPTS = 401
REDESIGN_THRESHOLD_PCT = 1.0

# Retained first-pass full-wave baseline from
# output/filter_demo/flagship-hfss/hfss_metrics.json, iteration 1.
BASELINE_WORST_INBAND_S11_DB = -4.88
BASELINE_SOURCE = "output/filter_demo/flagship-hfss/hfss_metrics.json iteration 1"

CIRCUIT_FIDELITY = "circuit-exact"
GEOMETRY_FIDELITY = "calibrated-empirical-geometry"
HFSS_FIDELITY = "compatibility-HFSS"
REQUIRED_ORIENTATIONS: Tuple[str, ...] = ("electric", "magnetic", "mixed")
MIN_CALIBRATION_POINTS = 3
MIN_CALIBRATION_R2 = calibrate_couplings.MIN_CALIBRATION_R2
MAX_CALIBRATION_RELATIVE_RESIDUAL = (
    calibrate_couplings.MAX_CALIBRATION_RELATIVE_RESIDUAL
)

HfssRunner = Callable[..., Dict[str, Any]]


class CalibrationInputError(ValueError):
    """The calibration file or deterministic runner inputs are invalid."""


def _log(message: str) -> None:
    print(f"[calibrated-rerun] {message}", flush=True)


def _display_path(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _write_yaml(path: Path, value: Any) -> None:
    write_artifact(path, value)


def _load_calibration(path: Path) -> Tuple[dict, str]:
    path = resolve_calibration_path(path)
    if not path.is_file():
        raise CalibrationInputError(f"calibration file not found: {path}")
    try:
        calibration, raw = read_artifact_bytes(path)
    except (UnicodeDecodeError, ValueError) as exc:
        raise CalibrationInputError(
            f"calibration file is not valid UTF-8 YAML: {path}: {exc}"
        ) from exc
    if not isinstance(calibration, dict):
        raise CalibrationInputError("calibration root must be a data mapping")
    try:
        h_mm = float(calibration["provenance"]["substrate"]["h_mm"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationInputError(
            "calibration provenance requires numeric substrate.h_mm"
        ) from exc
    if not math.isfinite(h_mm) or h_mm <= 0:
        raise CalibrationInputError(
            "calibration provenance substrate.h_mm must be finite and positive"
        )

    missing: List[str] = []
    for orientation in REQUIRED_ORIENTATIONS:
        fit = calibration.get(orientation)
        if not isinstance(fit, dict) or "k0" not in fit or "alpha" not in fit:
            missing.append(orientation)
            continue
        try:
            k0 = float(fit["k0"])
            alpha = float(fit["alpha"])
        except (TypeError, ValueError) as exc:
            raise CalibrationInputError(
                f"calibration {orientation!r} k0/alpha must be numeric"
            ) from exc
        if not (math.isfinite(k0) and math.isfinite(alpha) and k0 > 0 and alpha > 0):
            raise CalibrationInputError(
                f"calibration {orientation!r} requires finite k0>0 and alpha>0"
            )
        try:
            r2 = float(fit["r2"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationInputError(
                f"calibration {orientation!r} requires a numeric r2 quality metric"
            ) from exc
        if not (
            math.isfinite(r2)
            and MIN_CALIBRATION_R2 <= r2 <= 1.0 + 1e-12
        ):
            raise CalibrationInputError(
                f"calibration {orientation!r} r2={r2:g} does not meet the "
                f"minimum {MIN_CALIBRATION_R2:.2f} fit-quality gate"
            )
        points = fit.get("points")
        if not isinstance(points, list) or len(points) < MIN_CALIBRATION_POINTS:
            raise CalibrationInputError(
                f"calibration {orientation!r} requires at least "
                f"{MIN_CALIBRATION_POINTS} measured points"
            )
        measured_gaps: List[float] = []
        for index, point in enumerate(points):
            if not isinstance(point, dict):
                raise CalibrationInputError(
                    f"calibration {orientation!r} point {index} must be an object"
                )
            try:
                gap_mm = float(point["gap_mm"])
                k_extracted = float(point["k_extracted"])
            except (KeyError, TypeError, ValueError) as exc:
                raise CalibrationInputError(
                    f"calibration {orientation!r} point {index} requires numeric "
                    "gap_mm and k_extracted"
                ) from exc
            if not (
                math.isfinite(gap_mm)
                and math.isfinite(k_extracted)
                and gap_mm > 0
                and k_extracted > 0
            ):
                raise CalibrationInputError(
                    f"calibration {orientation!r} point {index} requires finite "
                    "positive gap_mm and k_extracted"
                )
            measured_gaps.append(gap_mm)
        if len(set(measured_gaps)) < MIN_CALIBRATION_POINTS:
            raise CalibrationInputError(
                f"calibration {orientation!r} requires at least "
                f"{MIN_CALIBRATION_POINTS} distinct measured gaps"
            )
        try:
            assessment = calibrate_couplings.assess_k_fit(
                measured_gaps,
                [float(point["k_extracted"]) for point in points],
                h_mm,
            )
        except ValueError as exc:
            raise CalibrationInputError(
                f"calibration {orientation!r} could not be recomputed: {exc}"
            ) from exc
        if not assessment["accepted"]:
            raise CalibrationInputError(
                f"calibration {orientation!r} failed recomputed fit-quality "
                "gates: " + "; ".join(assessment["rejection_reasons"])
            )
        for field, stored in (("k0", k0), ("alpha", alpha), ("r2", r2)):
            recomputed = float(assessment[field])
            if not math.isclose(stored, recomputed, rel_tol=1e-10, abs_tol=1e-12):
                raise CalibrationInputError(
                    f"calibration {orientation!r} stored {field}={stored:.12g} "
                    f"does not match recomputed {recomputed:.12g}"
                )
    if missing:
        raise CalibrationInputError(
            "calibration is incomplete; fitted k0/alpha required for: "
            + ", ".join(missing)
        )
    return calibration, hashlib.sha256(raw).hexdigest()


def _spec_payload(spec: FilterSpec) -> dict:
    return {"schema": "metaclaw.filter-spec/1.0", **asdict(spec)}


def _synthesize(spec: FilterSpec) -> Tuple[Any, np.ndarray, np.ndarray]:
    synth = fsynth.generalized_chebyshev(
        spec.order, spec.return_loss_db, spec.tx_zeros
    )
    transversal = fsynth.transversal_matrix(synth)
    folded = fsynth.rotate_to_folded(transversal)
    return synth, transversal, folded


def _calibration_summary(calibration: dict) -> dict:
    summary: Dict[str, Any] = {}
    for orientation in REQUIRED_ORIENTATIONS:
        fit = calibration[orientation]
        summary[orientation] = {
            "k0": float(fit["k0"]),
            "alpha": float(fit["alpha"]),
            "r2": float(fit["r2"]) if fit.get("r2") is not None else None,
            "points": len(fit.get("points", [])),
        }
    return summary


def _annotate_geometry(
    geometry: dict,
    *,
    calibration_path: Path,
    calibration_sha256: str,
    calibration: dict,
    target_spec: FilterSpec,
    design_spec: FilterSpec,
    iteration: int,
    correction_ratio: Optional[float] = None,
) -> dict:
    """Attach provenance without changing any generated polygon coordinate."""
    fit_summary = _calibration_summary(calibration)
    geometry.setdefault("meta", {})
    geometry["meta"].update(
        {
            "fidelity": GEOMETRY_FIDELITY,
            "calibration_source": _display_path(calibration_path),
            "calibration_sha256": calibration_sha256,
            "target_f0_hz": float(target_spec.f0_hz),
            "target_bw_hz": float(target_spec.bw_hz),
            "design_f0_hz": float(design_spec.f0_hz),
            "design_bw_hz": float(design_spec.bw_hz),
            "regeneration_iteration": int(iteration),
            "notes": (
                "Square open-loop geometry regenerated by "
                "design_open_loop_filter using loaded fitted CALIB curves; "
                "dimensions are calibrated empirical realization output, "
                "not circuit-exact or measurement data."
            ),
        }
    )
    if correction_ratio is not None:
        geometry["meta"]["regeneration"] = {
            "method": "design_open_loop_filter",
            "frequency_precompensation_ratio": float(correction_ratio),
            "geometric_scaling_used": False,
        }
    geometry.setdefault("design_log", []).insert(
        0,
        "Applied fitted CALIB curves before complete layout regeneration: "
        + ", ".join(
            f"{name} k0={fit_summary[name]['k0']:.6g}, "
            f"alpha={fit_summary[name]['alpha']:.6g}"
            for name in REQUIRED_ORIENTATIONS
        )
        + ".",
    )
    if "qe" in calibration:
        geometry["design_log"].append(
            "Calibration artifact contains Qe probe evidence, but "
            "apply_calibration() patches only gap-curve k0/alpha values; the "
            "existing tapped-line Qe model remains in force."
        )
    return geometry


def _emit_geometry_bundle(
    out_dir: Path,
    geometry: dict,
    artifacts: Dict[str, str],
    *,
    suffix: str = "",
) -> Tuple[Path, Path, Path]:
    geometry_name = f"geometry{suffix}.yaml"
    svg_name = f"layout{suffix}.svg"
    dxf_name = f"layout{suffix}.dxf"
    geometry_path = out_dir / geometry_name
    svg_path = out_dir / svg_name
    dxf_path = out_dir / dxf_name
    fexport.write_geometry_yaml(str(geometry_path), geometry)
    svg_path.write_text(fexport.geometry_svg(geometry, annotate=True), encoding="utf-8")
    fexport.write_dxf(str(dxf_path), geometry)
    artifacts[geometry_name] = str(geometry_path)
    artifacts[svg_name] = str(svg_path)
    artifacts[dxf_name] = str(dxf_path)
    return geometry_path, svg_path, dxf_path


def _validate_sweep(fstart_hz: float, fstop_hz: float, npts: int) -> None:
    if not (math.isfinite(fstart_hz) and math.isfinite(fstop_hz)):
        raise CalibrationInputError("fstart/fstop must be finite")
    if fstart_hz <= 0 or fstop_hz <= fstart_hz:
        raise CalibrationInputError("require 0 < fstart < fstop")
    if int(npts) != npts or int(npts) < 3:
        raise CalibrationInputError("npts must be an integer >= 3")


def _metrics_from_hfss(
    result: dict,
    *,
    target_spec: FilterSpec,
    band_edges_hz: Sequence[float],
) -> dict:
    if not isinstance(result, dict):
        raise RuntimeError("HFSS runner returned a non-object result")
    arrays: Dict[str, np.ndarray] = {}
    for key in ("f_hz", "s11_db", "s21_db"):
        try:
            arrays[key] = np.asarray(result[key], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"HFSS result lacks numeric {key}") from exc
    lengths = {arr.size for arr in arrays.values()}
    if len(lengths) != 1 or next(iter(lengths), 0) < 3:
        raise RuntimeError("HFSS f_hz/s11_db/s21_db arrays must have equal length >= 3")
    if any(arr.ndim != 1 for arr in arrays.values()):
        raise RuntimeError("HFSS result arrays must be one-dimensional")
    if not all(np.all(np.isfinite(arr)) for arr in arrays.values()):
        raise RuntimeError("HFSS result arrays must contain only finite values")
    if not np.all(np.diff(arrays["f_hz"]) > 0):
        raise RuntimeError("HFSS frequencies must be strictly increasing")
    return flagship._extract_band_metrics(
        arrays["f_hz"],
        arrays["s11_db"],
        arrays["s21_db"],
        float(target_spec.f0_hz),
        float(band_edges_hz[0]),
        float(band_edges_hz[1]),
    )


def _baseline_comparison(metrics: Optional[dict]) -> dict:
    baseline_rl = -BASELINE_WORST_INBAND_S11_DB
    if not metrics or metrics.get("worst_inband_rl_db") is None:
        return {
            "baseline_source": BASELINE_SOURCE,
            "baseline_worst_inband_s11_db": BASELINE_WORST_INBAND_S11_DB,
            "baseline_achieved_return_loss_db": baseline_rl,
            "current_worst_inband_s11_db": None,
            "current_achieved_return_loss_db": None,
            "return_loss_change_db": None,
            "status": "not-evaluated",
            "note": (
                "No compatibility-HFSS metric is available; the circuit-exact "
                "curve cannot be used to claim full-wave improvement."
            ),
        }
    current_s11 = float(metrics["worst_inband_rl_db"])
    current_rl = -current_s11
    delta = current_rl - baseline_rl
    if delta > 0.05:
        status = "improved"
    elif delta < -0.05:
        status = "degraded"
    else:
        status = "unchanged-within-0.05-dB"
    return {
        "baseline_source": BASELINE_SOURCE,
        "baseline_worst_inband_s11_db": BASELINE_WORST_INBAND_S11_DB,
        "baseline_achieved_return_loss_db": baseline_rl,
        "current_worst_inband_s11_db": current_s11,
        "current_achieved_return_loss_db": current_rl,
        "return_loss_change_db": float(delta),
        "status": status,
        "note": (
            "Positive change means more achieved return loss than the retained "
            "4.88 dB compatibility-HFSS baseline; cross-run differences remain "
            "subject to mesh, port, and model compatibility."
        ),
    }


def _canonical_hfss_s2p(result: dict, requested_path: Path) -> Path:
    if requested_path.is_file():
        source = requested_path
    else:
        reported = result.get("s2p_path") if isinstance(result, dict) else None
        source = Path(reported) if reported else requested_path
        if not source.is_file():
            raise RuntimeError(
                "HFSS validation did not produce the requested Touchstone artifact"
            )
        if source.resolve() != requested_path.resolve():
            shutil.copyfile(source, requested_path)
            source = requested_path
    parsed = parse_touchstone(str(source))
    if parsed.get("n_ports") != 2 or parsed.get("parse_errors"):
        raise RuntimeError(
            "HFSS Touchstone artifact failed parser verification: "
            f"{parsed.get('parse_errors')}"
        )
    return source


def _run_hfss_iteration(
    *,
    runner: HfssRunner,
    iteration: int,
    geometry_path: Path,
    out_dir: Path,
    fstart_hz: float,
    fstop_hz: float,
    hfss_npts: int,
    version: str,
    target_spec: FilterSpec,
    band_edges_hz: Sequence[float],
    circuit_f_hz: np.ndarray,
    circuit_response: dict,
    artifacts: Dict[str, str],
) -> Tuple[dict, dict]:
    s2p_name = f"hfss_response_iteration{iteration}.s2p"
    overlay_name = f"hfss_overlay_iteration{iteration}.svg"
    s2p_path = out_dir / s2p_name
    result = runner(
        geometry_path,
        fstart_hz,
        fstop_hz,
        npts=int(hfss_npts),
        out_s2p=s2p_path,
        project_dir=out_dir / f"hfss_iteration{iteration}",
        version=version,
    )
    canonical_s2p = _canonical_hfss_s2p(result, s2p_path)
    metrics = _metrics_from_hfss(
        result, target_spec=target_spec, band_edges_hz=band_edges_hz
    )
    metrics.update(
        {
            "iteration": int(iteration),
            "fidelity": HFSS_FIDELITY,
            "geometry_file": geometry_path.name,
            "touchstone_file": canonical_s2p.name,
        }
    )
    overlay_path = out_dir / overlay_name
    overlay_path.write_text(
        flagship._hfss_overlay_svg(
            circuit_f_hz,
            circuit_response,
            result,
            f"{CIRCUIT_FIDELITY} vs {HFSS_FIDELITY} (iteration {iteration})",
        ),
        encoding="utf-8",
    )
    artifacts[s2p_name] = str(canonical_s2p)
    artifacts[overlay_name] = str(overlay_path)
    return result, metrics


def _corrected_design_spec(target_spec: FilterSpec, f0_est_hz: float) -> Tuple[FilterSpec, float]:
    if not math.isfinite(f0_est_hz) or f0_est_hz <= 0:
        raise RuntimeError("cannot regenerate from a nonpositive/nonfinite HFSS f0")
    ratio = float(target_spec.f0_hz) / float(f0_est_hz)
    # Preserve the target fractional bandwidth while precompensating resonator
    # design frequency.  The normalized coupling matrix is unchanged.
    corrected = replace(
        target_spec,
        f0_hz=float(target_spec.f0_hz) * ratio,
        bw_hz=float(target_spec.bw_hz) * ratio,
        substrate=dict(target_spec.substrate or realization.DEFAULT_SUBSTRATE),
        tx_zeros=list(target_spec.tx_zeros),
    )
    return corrected, ratio


def _format_optional(value: Optional[float], unit: str = "", digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{unit}"


def _build_report(
    *,
    spec: FilterSpec,
    calibration_path: Path,
    calibration_sha256: str,
    calibration: dict,
    geometry: dict,
    circuit_metrics: dict,
    validation: dict,
    artifacts: Dict[str, str],
    pipeline_log: Sequence[str],
) -> str:
    fits = _calibration_summary(calibration)
    calibration_rows = "\n".join(
        f"| {name} | {fits[name]['k0']:.7g} | {fits[name]['alpha']:.7g} | "
        f"{_format_optional(fits[name]['r2'], digits=5)} | {fits[name]['points']} |"
        for name in REQUIRED_ORIENTATIONS
    )
    gap_rows = "\n".join(
        f"| {pair} | {geometry['couplings']['orientations'].get(pair, 'n/a')} | "
        f"{gap:.4f} mm |"
        for pair, gap in sorted(geometry["couplings"]["gaps_mm"].items())
    )
    hfss_rows = []
    for item in validation["iterations"]:
        hfss_rows.append(
            "| {iteration} | {geometry} | {f0} | {shift} | {bw} | {rl} |".format(
                iteration=item["iteration"],
                geometry=item["geometry_file"],
                f0=_format_optional(
                    None if item.get("f0_est_hz") is None else item["f0_est_hz"] / 1e9,
                    " GHz",
                    4,
                ),
                shift=_format_optional(item.get("f0_shift_pct"), "%", 3),
                bw=_format_optional(
                    None if item.get("bw_3db_hz") is None else item["bw_3db_hz"] / 1e6,
                    " MHz",
                    2,
                ),
                rl=_format_optional(item.get("worst_inband_rl_db"), " dB", 3),
            )
        )
    hfss_table = "\n".join(hfss_rows) if hfss_rows else "| - | - | - | - | - | - |"
    comparison = validation["baseline_comparison"]
    if comparison["status"] == "not-evaluated":
        comparison_text = (
            "No compatibility-HFSS run was requested, so improvement over the "
            "retained -4.88 dB worst-in-band S11 baseline is **not evaluated**."
        )
    else:
        comparison_text = (
            f"Final compatibility-HFSS worst-in-band S11 is "
            f"{comparison['current_worst_inband_s11_db']:.3f} dB "
            f"(achieved return loss {comparison['current_achieved_return_loss_db']:.3f} dB), "
            f"a {comparison['return_loss_change_db']:+.3f} dB change versus the "
            f"retained 4.88 dB baseline: **{comparison['status']}**."
        )
    redesign = validation["redesign"]
    artifact_rows = "\n".join(
        f"| `{name}` |" for name in sorted(artifacts)
    )
    log_rows = "\n".join(
        f"{index}. {line}" for index, line in enumerate(pipeline_log, start=1)
    )

    return f"""# MetaClaw calibrated flagship rerun

This deterministic run loaded `{_display_path(calibration_path)}` (SHA-256
`{calibration_sha256}`), patched the mutable realization `CALIB` hook, and
regenerated every layout coordinate with `design_open_loop_filter`.

## Fidelity labels

| Label | Meaning |
|---|---|
| `{CIRCUIT_FIDELITY}` | Exact S-parameters of the synthesized normalized coupling-matrix circuit; not a physical-layout solve. |
| `{GEOMETRY_FIDELITY}` | Microstrip dimensions from the analytic realization using fitted HFSS gap curves; still a model-derived layout. |
| `{HFSS_FIDELITY}` | Driven full-wave compatibility validation of exported geometry; not measurement data and not circuit-exact. |

## Flagship target

| Parameter | Value |
|---|---|
| f0 | {spec.f0_hz / 1e9:.4f} GHz |
| Bandwidth | {spec.bw_hz / 1e6:.1f} MHz |
| Order | {spec.order} |
| Return loss | {spec.return_loss_db:g} dB |
| Prototype transmission zeros | {spec.tx_zeros} |
| Technology | {spec.technology} |

## Applied coupling calibration

| Orientation | k0 | alpha | R2 | Probe points recorded |
|---|---:|---:|---:|---:|
{calibration_rows}

`apply_calibration()` patches only orientation `k0`/`alpha`.  Any Qe probe
entry in the calibration file remains evidence; the current tapped-line Qe
model is not silently rewritten.

## Regenerated geometry gaps

| Pair | Orientation | Gap |
|---|---|---:|
{gap_rows}

## Circuit response

Fidelity: **`{CIRCUIT_FIDELITY}`**.  In-band maximum S11 is
{circuit_metrics['inband_max_s11_db']:.3f} dB and achieved return loss is
{circuit_metrics['achieved_return_loss_db']:.3f} dB.  These values must not be
substituted for compatibility-HFSS metrics.

## Compatibility-HFSS validation

| Iteration | Geometry | Estimated f0 | Shift | -3 dB BW | Worst in-band S11 |
|---:|---|---:|---:|---:|---:|
{hfss_table}

Redesign triggered: **{str(redesign['triggered']).lower()}**.  Reason:
{redesign['reason']}

The trigger is strict: one redesign is permitted only when the first
compatibility-HFSS `|f0 shift|` is greater than {REDESIGN_THRESHOLD_PCT:.1f}%.
When triggered, the runner precompensates the design frequency, preserves
fractional bandwidth, and calls `design_open_loop_filter` again.  It never
scales existing resonator polygons and never runs a third validation.

## Retained baseline comparison

Baseline source: `{BASELINE_SOURCE}`; retained worst-in-band S11
{BASELINE_WORST_INBAND_S11_DB:.2f} dB (4.88 dB achieved return loss).

{comparison_text}

This is a cross-run compatibility comparison.  Mesh, port, and solver setup
compatibility must be retained before interpreting a change as physical
improvement.

## Pipeline log

{log_rows}

## Artifacts

| File |
|---|
{artifact_rows}

## Honest limitations

- Calibration quality is limited by the supplied probe fits and their sampled
  gap range; extrapolated gaps need another compatibility-HFSS check.
- The coupling-matrix curve omits conductor, dielectric, radiation, launch,
  and layout-parasitic loss.
- `compatibility-HFSS` is full-wave solver evidence for this model setup, not
  measured hardware correlation.
"""


def run_calibrated_rerun(
    calibration_path: Path | str = DEFAULT_CALIBRATION_PATH,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    *,
    hfss: bool = False,
    fstart_hz: float = DEFAULT_FSTART_HZ,
    fstop_hz: float = DEFAULT_FSTOP_HZ,
    circuit_npts: int = DEFAULT_CIRCUIT_NPTS,
    hfss_npts: int = DEFAULT_HFSS_NPTS,
    version: str = "2024.2",
    hfss_runner: Optional[HfssRunner] = None,
) -> dict:
    """Generate calibrated flagship artifacts and optionally validate in HFSS.

    ``hfss_runner`` exists for no-launch tests.  Production requests fail
    closed until the canonical hash-bound HFSS runner is connected.
    """
    calibration_path = resolve_calibration_path(calibration_path)
    out_dir = Path(out_dir)
    _validate_sweep(float(fstart_hz), float(fstop_hz), circuit_npts)
    if int(hfss_npts) != hfss_npts or int(hfss_npts) < 3:
        raise CalibrationInputError("hfss_npts must be an integer >= 3")
    if hfss and hfss_runner is None:
        raise CalibrationInputError(
            "HFSS execution is not admitted for this demo: the legacy "
            "hfss_validate path lacks the canonical hash-bound SimIR, "
            "evidence gates, and verified release contract"
        )
    calibration, calibration_sha256 = _load_calibration(calibration_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_spec = flagship.default_spec()
    target_spec.substrate = dict(target_spec.substrate or realization.DEFAULT_SUBSTRATE)
    artifacts: Dict[str, str] = {}
    pipeline_log: List[str] = []
    previous_calib = {name: dict(values) for name, values in realization.CALIB.items()}
    calibration_applied = False

    try:
        calibrate_couplings.apply_calibration(calibration)
        calibration_applied = True
        pipeline_log.append(
            "Loaded and applied complete electric/magnetic/mixed coupling fits "
            f"from SHA-256 {calibration_sha256}."
        )

        synth, transversal, folded = _synthesize(target_spec)
        f_grid = np.linspace(float(fstart_hz), float(fstop_hz), int(circuit_npts))
        circuit_response = fresponse.cm_sparams_bandpass(
            folded,
            f_grid,
            float(target_spec.f0_hz),
            float(target_spec.bw_hz),
        )
        transversal_response = fresponse.cm_sparams_bandpass(
            transversal,
            f_grid,
            float(target_spec.f0_hz),
            float(target_spec.bw_hz),
        )
        circuit_metrics = flagship._ideal_metrics(
            target_spec,
            synth,
            transversal,
            folded,
            f_grid,
            transversal_response,
            circuit_response,
        )
        circuit_metrics["fidelity"] = CIRCUIT_FIDELITY
        pipeline_log.append(
            f"Synthesized the flagship circuit and evaluated {circuit_npts} "
            f"points with fidelity {CIRCUIT_FIDELITY}."
        )

        spec_path = out_dir / "spec.yaml"
        _write_yaml(spec_path, _spec_payload(target_spec))
        artifacts[spec_path.name] = str(spec_path)
        calibration_snapshot_path = out_dir / "calibration_snapshot.yaml"
        _write_yaml(
            calibration_snapshot_path,
            {
                "schema": "metaclaw.filter-calibration-snapshot/2.0",
                "source": _display_path(calibration_path),
                "sha256": calibration_sha256,
                "applied_orientations": list(REQUIRED_ORIENTATIONS),
                "calibration": calibration,
            },
        )
        artifacts[calibration_snapshot_path.name] = str(calibration_snapshot_path)

        geometry = realization.design_open_loop_filter(target_spec, folded)
        geometry = _annotate_geometry(
            geometry,
            calibration_path=calibration_path,
            calibration_sha256=calibration_sha256,
            calibration=calibration,
            target_spec=target_spec,
            design_spec=target_spec,
            iteration=1,
        )
        geometry_path, _, _ = _emit_geometry_bundle(
            out_dir, geometry, artifacts
        )
        pipeline_log.append(
            "Regenerated initial geometry through design_open_loop_filter; "
            "no prior geometry or polygon scaling was used."
        )

        circuit_s2p_path = out_dir / "circuit_response.s2p"
        fexport.write_touchstone(
            str(circuit_s2p_path), f_grid, circuit_response, z0=float(target_spec.z0)
        )
        parsed = parse_touchstone(str(circuit_s2p_path))
        if parsed.get("n_ports") != 2 or parsed.get("parse_errors"):
            raise RuntimeError(
                "circuit_response.s2p failed parser verification: "
                f"{parsed.get('parse_errors')}"
            )
        artifacts[circuit_s2p_path.name] = str(circuit_s2p_path)
        circuit_metrics_path = out_dir / "circuit_metrics.yaml"
        _write_yaml(circuit_metrics_path, circuit_metrics)
        artifacts[circuit_metrics_path.name] = str(circuit_metrics_path)

        validation: Dict[str, Any] = {
            "schema": "metaclaw.filter-validation/2.0",
            "fidelity": HFSS_FIDELITY,
            "requested": bool(hfss),
            "redesign_threshold_pct": REDESIGN_THRESHOLD_PCT,
            "iterations": [],
            "redesign": {
                "triggered": False,
                "reason": "HFSS validation was not requested.",
                "geometric_scaling_used": False,
            },
        }

        if hfss:
            runner = hfss_runner
            band_edges = circuit_metrics["band_edges_hz"]
            _, first_metrics = _run_hfss_iteration(
                runner=runner,
                iteration=1,
                geometry_path=geometry_path,
                out_dir=out_dir,
                fstart_hz=float(fstart_hz),
                fstop_hz=float(fstop_hz),
                hfss_npts=int(hfss_npts),
                version=version,
                target_spec=target_spec,
                band_edges_hz=band_edges,
                circuit_f_hz=f_grid,
                circuit_response=circuit_response,
                artifacts=artifacts,
            )
            first_metrics["baseline_comparison"] = _baseline_comparison(first_metrics)
            validation["iterations"].append(first_metrics)
            shift = first_metrics.get("f0_shift_pct")
            if shift is None:
                validation["redesign"]["reason"] = (
                    "Iteration 1 had no extractable -3 dB center frequency; "
                    "redesign skipped fail-closed."
                )
            elif abs(float(shift)) <= REDESIGN_THRESHOLD_PCT:
                validation["redesign"]["reason"] = (
                    f"Iteration 1 |f0 shift|={abs(float(shift)):.4f}% is not "
                    f"greater than the {REDESIGN_THRESHOLD_PCT:.1f}% trigger."
                )
            else:
                f0_est = first_metrics.get("f0_est_hz")
                if f0_est is None:
                    raise RuntimeError("HFSS shift exists without f0_est_hz")
                redesign_spec, correction_ratio = _corrected_design_spec(
                    target_spec, float(f0_est)
                )
                redesign_spec_path = out_dir / "spec_redesign.yaml"
                redesign_payload = _spec_payload(redesign_spec)
                redesign_payload["target_spec"] = _spec_payload(target_spec)
                redesign_payload["reason"] = (
                    f"iteration 1 f0 shift {float(shift):+.6f}% exceeded "
                    f"{REDESIGN_THRESHOLD_PCT:.1f}%"
                )
                redesign_payload["frequency_precompensation_ratio"] = correction_ratio
                redesign_payload["preserved_fractional_bandwidth"] = True
                _write_yaml(redesign_spec_path, redesign_payload)
                artifacts[redesign_spec_path.name] = str(redesign_spec_path)

                redesign_geometry = realization.design_open_loop_filter(
                    redesign_spec, folded
                )
                redesign_geometry = _annotate_geometry(
                    redesign_geometry,
                    calibration_path=calibration_path,
                    calibration_sha256=calibration_sha256,
                    calibration=calibration,
                    target_spec=target_spec,
                    design_spec=redesign_spec,
                    iteration=2,
                    correction_ratio=correction_ratio,
                )
                redesign_geometry_path, _, _ = _emit_geometry_bundle(
                    out_dir, redesign_geometry, artifacts, suffix="_redesign"
                )
                validation["redesign"] = {
                    "triggered": True,
                    "reason": redesign_payload["reason"],
                    "method": "design_open_loop_filter",
                    "frequency_precompensation_ratio": correction_ratio,
                    "geometric_scaling_used": False,
                    "design_f0_hz": float(redesign_spec.f0_hz),
                    "design_bw_hz": float(redesign_spec.bw_hz),
                }
                pipeline_log.append(
                    "Iteration 1 exceeded the strict 1% trigger; regenerated "
                    "a frequency-precompensated layout through "
                    "design_open_loop_filter (no geometric scaling)."
                )
                _, second_metrics = _run_hfss_iteration(
                    runner=runner,
                    iteration=2,
                    geometry_path=redesign_geometry_path,
                    out_dir=out_dir,
                    fstart_hz=float(fstart_hz),
                    fstop_hz=float(fstop_hz),
                    hfss_npts=int(hfss_npts),
                    version=version,
                    target_spec=target_spec,
                    band_edges_hz=band_edges,
                    circuit_f_hz=f_grid,
                    circuit_response=circuit_response,
                    artifacts=artifacts,
                )
                second_metrics["baseline_comparison"] = _baseline_comparison(
                    second_metrics
                )
                validation["iterations"].append(second_metrics)

        final_metrics = validation["iterations"][-1] if validation["iterations"] else None
        validation["baseline_comparison"] = _baseline_comparison(final_metrics)
        validation_metrics_path = out_dir / "validation_metrics.yaml"
        _write_yaml(validation_metrics_path, validation)
        artifacts[validation_metrics_path.name] = str(validation_metrics_path)

        report_path = out_dir / "design_report.md"
        manifest_path = out_dir / "run_manifest.yaml"
        artifacts[report_path.name] = str(report_path)
        artifacts[manifest_path.name] = str(manifest_path)
        report_path.write_text(
            _build_report(
                spec=target_spec,
                calibration_path=calibration_path,
                calibration_sha256=calibration_sha256,
                calibration=calibration,
                geometry=geometry,
                circuit_metrics=circuit_metrics,
                validation=validation,
                artifacts=artifacts,
                pipeline_log=pipeline_log,
            ),
            encoding="utf-8",
        )
        _write_yaml(
            manifest_path,
            {
                "schema": "metaclaw.calibrated-flagship-run/2.0",
                "calibration_sha256": calibration_sha256,
                "fidelity": {
                    "circuit": CIRCUIT_FIDELITY,
                    "geometry": GEOMETRY_FIDELITY,
                    "hfss": HFSS_FIDELITY,
                },
                "hfss_requested": bool(hfss),
                "hfss_iterations": len(validation["iterations"]),
                "redesign_triggered": validation["redesign"]["triggered"],
                "artifacts": sorted(artifacts),
            },
        )
        _log(f"wrote {len(artifacts)} artifacts under {out_dir}")
        return {
            "out_dir": str(out_dir),
            "artifacts": artifacts,
            "circuit_metrics": circuit_metrics,
            "validation": validation,
            "geometry": geometry,
        }
    finally:
        if calibration_applied:
            calibrate_couplings.apply_calibration(previous_calib)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="demo_calibrated_rerun",
        description=(
            "Regenerate the flagship filter with fitted coupling calibration; "
            "HFSS is opt-in and runs at most two validations."
        ),
    )
    parser.add_argument(
        "--calibration",
        default=str(DEFAULT_CALIBRATION_PATH),
        help=f"Calibration JSON (default {DEFAULT_CALIBRATION_PATH}).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help=f"Deterministic output directory (default {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--hfss",
        action="store_true",
        help=("Request HFSS validation (currently fails closed until the "
              "canonical hash-bound runner is connected)."),
    )
    parser.add_argument("--fstart", type=float, default=DEFAULT_FSTART_HZ)
    parser.add_argument("--fstop", type=float, default=DEFAULT_FSTOP_HZ)
    parser.add_argument("--circuit-npts", type=int, default=DEFAULT_CIRCUIT_NPTS)
    parser.add_argument("--hfss-npts", type=int, default=DEFAULT_HFSS_NPTS)
    parser.add_argument("--version", default="2024.2")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        result = run_calibrated_rerun(
            calibration_path=args.calibration,
            out_dir=args.out_dir,
            hfss=args.hfss,
            fstart_hz=args.fstart,
            fstop_hz=args.fstop,
            circuit_npts=args.circuit_npts,
            hfss_npts=args.hfss_npts,
            version=args.version,
        )
    except CalibrationInputError as exc:
        _log(f"INPUT ERROR: {exc}")
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI reports solver/export failures
        _log(f"ERROR: {exc}")
        return 1
    for name in sorted(result["artifacts"]):
        _log(f"{name}: {result['artifacts'][name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
