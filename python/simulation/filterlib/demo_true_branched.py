"""Reproducible N=4 true-branched filter demo and optional HFSS handoff.

Default case: four poles, 2.44 GHz center, 200 MHz bandwidth, 20 dB
return loss, and one low-pass prototype transmission zero at +1.8.  The
coupling matrix is synthesized on the prescribed ``extended_box_4`` graph.

The artifact bundle never conflates these evidence layers:

``circuit_exact``
    Dense-grid complex S-parameter closure against the synthesis polynomials.
``empirical_geometry_first_pass``
    A manufacturable-schema microstrip proposal based on uncalibrated gap
    magnitude curves.  This is not a full-wave claim.
``not_run`` / ``live_sparameter_exported`` / ``attempt_failed``
    Honest state of an explicitly injected compatibility runner.  The public
    CLI fails closed until this demo is connected to the canonical,
    hash-bound HFSS adapter.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from html import escape
from metaclaw_core import yaml_io
from filterlib.artifact_io import write_artifact, plain_data
import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

# Support both ``python -m filterlib.demo_true_branched`` and the repository's
# documented direct-script convention.
SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))
if __package__ in (None, ""):
    __package__ = "filterlib"

from .branched import synthesize_topology, scan_table
from .branched_realization import design_extended_box_filter
from .export import geometry_svg, write_dxf, write_geometry_yaml, write_touchstone
from .response import cm_sparams, cm_sparams_bandpass
from .spec import FilterSpec
from .synthesis import generalized_chebyshev
from touchstone_utils import parse_touchstone


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = REPO_ROOT / "output" / "branched_demo" / "n4-single-tz"
DEFAULT_SEED = 20260815
EXACT_TOLERANCE = 1e-6
HfssRunner = Callable[..., Dict[str, Any]]


def default_spec() -> FilterSpec:
    return FilterSpec(
        f0_hz=2.44e9,
        bw_hz=200e6,
        order=4,
        return_loss_db=20.0,
        tx_zeros=[1.8],
        topology="extended_box_4",
        technology="microstrip_open_loop",
        substrate=None,
        z0=50.0,
    )


def _write_yaml(path: Path, payload: Any) -> None:
    write_artifact(path, payload)


def _db(values: Sequence[complex]) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(np.asarray(values)), 1e-15))


def _bandpass_frequency(f0_hz: float, bw_hz: float, omega: float) -> float:
    x = float(omega) * float(bw_hz) / float(f0_hz)
    return float(f0_hz) * 0.5 * (x + math.sqrt(x * x + 4.0))


def _response_svg(f_hz: np.ndarray, traces: Sequence[dict], zero_hz: float) -> str:
    width, height = 900.0, 520.0
    left, right, top, bottom = 76.0, 24.0, 58.0, 62.0
    plot_w, plot_h = width - left - right, height - top - bottom
    x0, x1 = float(f_hz[0]) / 1e9, float(f_hz[-1]) / 1e9
    y0, y1 = -90.0, 2.0

    def sx(x):
        return left + (float(x) - x0) / (x1 - x0) * plot_w

    def sy(y):
        clipped = min(max(float(y), y0), y1)
        return top + (y1 - clipped) / (y1 - y0) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" '
        f'height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="450" y="28" text-anchor="middle" font-family="sans-serif" '
        'font-size="18" font-weight="bold" fill="#0f172a">N=4 extended-box response</text>',
    ]
    for y in range(-80, 1, 10):
        yy = sy(y)
        parts.append(
            f'<line x1="{left}" y1="{yy:.3f}" x2="{left + plot_w:.3f}" '
            f'y2="{yy:.3f}" stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{yy + 4:.3f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#475569">{y}</text>'
        )
    for x in np.linspace(x0, x1, 8):
        xx = sx(x)
        parts.append(
            f'<line x1="{xx:.3f}" y1="{top}" x2="{xx:.3f}" '
            f'y2="{top + plot_h:.3f}" stroke="#f1f5f9"/>'
        )
        parts.append(
            f'<text x="{xx:.3f}" y="{top + plot_h + 20:.3f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" fill="#475569">{x:.2f}</text>'
        )
    zx = sx(zero_hz / 1e9)
    parts.append(
        f'<line x1="{zx:.3f}" y1="{top}" x2="{zx:.3f}" y2="{top + plot_h:.3f}" '
        'stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="5 4"/>'
    )
    parts.append(
        f'<text x="{zx + 5:.3f}" y="{top + 15}" font-family="sans-serif" '
        'font-size="11" fill="#7c3aed">TZ +1.8</text>'
    )
    for trace in traces:
        x_values = np.asarray(trace["f_hz"], dtype=float) / 1e9
        y_values = np.asarray(trace["db"], dtype=float)
        points = " ".join(f"{sx(x):.3f},{sy(y):.3f}" for x, y in zip(x_values, y_values))
        dash = ' stroke-dasharray="8 5"' if trace.get("dashed") else ""
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{escape(trace["color"])}" '
            f'stroke-width="2"{dash}/>'
        )
    legend_x = left + 12.0
    for index, trace in enumerate(traces):
        yy = top + 22.0 + 20.0 * index
        dash = ' stroke-dasharray="8 5"' if trace.get("dashed") else ""
        parts.append(
            f'<line x1="{legend_x}" y1="{yy}" x2="{legend_x + 28}" y2="{yy}" '
            f'stroke="{escape(trace["color"])}" stroke-width="2"{dash}/>'
            f'<text x="{legend_x + 36}" y="{yy + 4}" font-family="sans-serif" '
            f'font-size="11" fill="#334155">{escape(trace["name"])}</text>'
        )
    parts.extend([
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" '
        'fill="none" stroke="#334155"/>',
        f'<text x="{left + plot_w / 2:.3f}" y="{height - 18}" text-anchor="middle" '
        'font-family="sans-serif" font-size="12" fill="#334155">Frequency (GHz)</text>',
        f'<text x="18" y="{top + plot_h / 2:.3f}" text-anchor="middle" '
        'transform="rotate(-90 18 258)" font-family="sans-serif" font-size="12" '
        'fill="#334155">Magnitude (dB)</text>',
        '</svg>',
    ])
    return "".join(parts)


def _topology_svg(M: np.ndarray) -> str:
    positions = {0: (55, 180), 1: (180, 180), 2: (330, 75),
                 3: (330, 285), 4: (480, 180), 5: (605, 180)}
    labels = {0: "S", 1: "1", 2: "2", 3: "3", 4: "4", 5: "L"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="660" height="360" '
        'viewBox="0 0 660 360">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="330" y="26" text-anchor="middle" font-family="sans-serif" '
        'font-size="17" font-weight="bold" fill="#0f172a">Extended-box: two true branches</text>',
    ]
    max_m = max(abs(float(M[i, j])) for i, j in ((0, 1), (1, 2), (1, 3),
                                                 (2, 4), (3, 4), (4, 5)))
    for i, j in ((0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5)):
        x1, y1 = positions[i]
        x2, y2 = positions[j]
        value = float(M[i, j])
        color = "#2563eb" if value >= 0 else "#dc2626"
        dash = "" if value >= 0 else ' stroke-dasharray="7 4"'
        stroke = 1.5 + 2.5 * abs(value) / max_m
        parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{stroke:.2f}"{dash}/>'
        )
        parts.append(
            f'<text x="{(x1 + x2) / 2:.1f}" y="{(y1 + y2) / 2 - 7:.1f}" '
            f'text-anchor="middle" font-family="sans-serif" font-size="10" '
            f'fill="{color}">{value:+.4f}</text>'
        )
    for index, (x, y) in positions.items():
        if index in (0, 5):
            parts.append(
                f'<rect x="{x - 20}" y="{y - 20}" width="40" height="40" rx="7" '
                'fill="#eef2ff" stroke="#3730a3" stroke-width="1.6"/>'
            )
        else:
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="21" fill="#f8fafc" '
                'stroke="#334155" stroke-width="1.6"/>'
            )
        parts.append(
            f'<text x="{x}" y="{y + 5}" text-anchor="middle" font-family="sans-serif" '
            f'font-size="14" font-weight="bold" fill="#0f172a">{labels[index]}</text>'
        )
    parts.extend([
        '<text x="330" y="335" text-anchor="middle" font-family="sans-serif" '
        'font-size="11" fill="#475569">Blue solid = positive; red dashed = negative; '
        'resonator self-couplings are retained in coupling_matrix.yaml.</text>',
        '</svg>',
    ])
    return "".join(parts)


def _circuit_metrics(spec: FilterSpec, synth, fitted, f_hz: np.ndarray,
                     response: dict) -> dict:
    zero_hz = _bandpass_frequency(spec.f0_hz, spec.bw_hz, spec.tx_zeros[0])
    zero_response = cm_sparams(fitted.M, np.asarray([spec.tx_zeros[0]]))["S21"][0]
    energy = np.abs(response["S11"]) ** 2 + np.abs(response["S21"]) ** 2
    band_lo = _bandpass_frequency(spec.f0_hz, spec.bw_hz, -1.0)
    band_hi = _bandpass_frequency(spec.f0_hz, spec.bw_hz, 1.0)
    in_band = (f_hz >= band_lo) & (f_hz <= band_hi)
    return {
        "circuit_exact": bool(fitted.exact),
        "exact_tolerance": EXACT_TOLERANCE,
        "dense_complex_response_residual": float(fitted.residual),
        "verification_grid_points": fitted.diagnostics["verification_grid_points"],
        "transmission_zero_prototype_omega": float(spec.tx_zeros[0]),
        "transmission_zero_frequency_hz": zero_hz,
        "s21_at_transmission_zero_db": float(20.0 * math.log10(max(abs(zero_response), 1e-300))),
        "max_lossless_energy_error": float(np.max(np.abs(energy - 1.0))),
        "band_edges_hz": [band_lo, band_hi],
        "worst_inband_s11_db": float(np.max(_db(response["S11"])[in_band])),
        "synthesis_eps": float(synth.eps),
        "synthesis_eps_r": float(synth.eps_r),
    }


def _reference_scan(primary_synth, primary_fitted, starts: int) -> list:
    if isinstance(starts, bool) or int(starts) != starts or int(starts) < 1:
        raise ValueError("scan starts must be an integer >= 1")
    starts = int(starts)
    cases = [
        # id, N, RL, zeros, template, expected_exact, starts, seed
        ("extended_single_tz", 4, 20.0, [1.8], "extended_box_4", True, None, DEFAULT_SEED),
        ("extended_over_bound", 4, 20.0, [1.8, -1.8], "extended_box_4", False,
         min(starts, 8), 0),
        ("folded_regression", 4, 22.0, [1.8, -1.8], "folded_4", True,
         min(starts, 16), 0),
        ("disconnected_negative_control", 4, 20.0, [1.8],
         "negative_disconnected_4", False, min(starts, 8), 0),
        ("parallel_all_pole", 6, 20.0, [], "parallel_3x2_6", True, starts, 0),
        ("parallel_two_tz", 6, 20.0, [1.6, -1.6], "parallel_3x2_6", True, starts, 0),
        ("parallel_four_tz", 6, 20.0, [1.6, -1.6, 2.5, -2.5],
         "parallel_3x2_6", True, starts, 0),
    ]
    rows = []
    for case_id, order, rl, zeros, template, expected, case_starts, seed in cases:
        if case_id == "extended_single_tz":
            synth, fitted = primary_synth, primary_fitted
        else:
            synth = generalized_chebyshev(order, rl, zeros)
            fitted = synthesize_topology(
                synth, template, n_starts=case_starts, seed=seed
            )
        row = {
            "case_id": case_id,
            "template": fitted.template_name,
            "order": order,
            "return_loss_db": rl,
            "tx_zeros": list(zeros),
            "expected_exact": expected,
            "exact": bool(fitted.exact),
            "expectation_met": bool(fitted.exact) is expected,
            "residual": float(fitted.residual),
            "n_converged": int(fitted.n_converged),
            "min_path_bound": fitted.diagnostics["finite_zero_bound"],
            "diagnostics": fitted.diagnostics,
            "design_log": fitted.design_log,
        }
        rows.append(row)
    return rows


def _extract_hfss_metrics(f_hz: Sequence[float], s11_db: Sequence[float],
                          s21_db: Sequence[float], spec: FilterSpec) -> dict:
    f = np.asarray(f_hz, dtype=float)
    s11 = np.asarray(s11_db, dtype=float)
    s21 = np.asarray(s21_db, dtype=float)
    if f.ndim != 1 or f.size < 3 or s11.shape != f.shape or s21.shape != f.shape:
        raise ValueError("HFSS result arrays must be equal-length 1-D arrays with >= 3 points")
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(s11)) and np.all(np.isfinite(s21))):
        raise ValueError("HFSS result arrays contain non-finite values")
    if np.any(np.diff(f) <= 0.0):
        raise ValueError("HFSS frequency array must be strictly increasing")
    peak_index = int(np.argmax(s21))
    threshold = float(s21[peak_index] - 3.0)

    def crossing(direction: int) -> Optional[float]:
        i = peak_index
        while 0 <= i + direction < f.size:
            j = i + direction
            if s21[j] < threshold:
                if s21[j] == s21[i]:
                    return float(f[j])
                return float(f[i] + (threshold - s21[i]) *
                             (f[j] - f[i]) / (s21[j] - s21[i]))
            i = j
        return None

    lo, hi = crossing(-1), crossing(1)
    f0_est = math.sqrt(lo * hi) if lo is not None and hi is not None else None
    band_lo = _bandpass_frequency(spec.f0_hz, spec.bw_hz, -1.0)
    band_hi = _bandpass_frequency(spec.f0_hz, spec.bw_hz, 1.0)
    in_band = (f >= band_lo) & (f <= band_hi)
    return {
        "point_count": int(f.size),
        "s21_peak_db": float(s21[peak_index]),
        "f0_est_hz": f0_est,
        "f0_target_hz": float(spec.f0_hz),
        "f0_shift_pct": None if f0_est is None else 100.0 * (f0_est - spec.f0_hz) / spec.f0_hz,
        "bw_3db_hz": None if lo is None or hi is None else hi - lo,
        "worst_spec_band_s11_db": float(np.max(s11[in_band])) if np.any(in_band) else None,
        "scientific_acceptance": "not_assessed_by_legacy_hfss_validate",
    }


def _verify_legacy_hfss_artifacts(result: dict, expected_s2p: Path,
                                  expected_project_dir: Path) -> dict:
    """Independently verify the limited artifacts returned by hfss_validate.

    This deliberately does *not* infer convergence, process ownership, release
    success, or scientific validation; the legacy helper does not expose the
    evidence needed for those gates.
    """
    if not isinstance(result, dict):
        raise ValueError("HFSS validator result must be an object")
    for key in ("s2p_path", "project_path", "f_hz", "s11_db", "s21_db"):
        if key not in result:
            raise ValueError(f"HFSS validator result is missing {key!r}")
    s2p_path = Path(result["s2p_path"]).resolve()
    expected_s2p = expected_s2p.resolve()
    if s2p_path != expected_s2p:
        raise ValueError(f"HFSS Touchstone path mismatch: {s2p_path} != {expected_s2p}")
    if not s2p_path.is_file() or s2p_path.stat().st_size <= 0:
        raise ValueError(f"HFSS Touchstone is missing or empty: {s2p_path}")
    project_path = Path(result["project_path"]).resolve()
    expected_project_dir = expected_project_dir.resolve()
    if project_path.parent != expected_project_dir or project_path.suffix.lower() != ".aedt":
        raise ValueError(
            f"HFSS project path is outside the requested project directory: {project_path}"
        )
    if not project_path.is_file() or project_path.stat().st_size <= 0:
        raise ValueError(f"HFSS native project is missing or empty: {project_path}")

    parsed = parse_touchstone(str(s2p_path))
    if parsed.get("n_ports") != 2 or parsed.get("parse_errors"):
        raise ValueError(f"HFSS Touchstone failed independent parse: {parsed.get('parse_errors')}")
    result_f = np.asarray(result["f_hz"], dtype=float)
    parsed_f = np.asarray(parsed["freq_hz"], dtype=float)
    result_s11 = np.asarray(result["s11_db"], dtype=float)
    result_s21 = np.asarray(result["s21_db"], dtype=float)
    parsed_s11 = np.asarray(parsed["S11_mag_db"], dtype=float)
    parsed_s21 = np.asarray(parsed["S21_mag_db"], dtype=float)
    if not (result_f.shape == parsed_f.shape == result_s11.shape == result_s21.shape
            == parsed_s11.shape == parsed_s21.shape):
        raise ValueError("HFSS result arrays do not match the exported Touchstone shape")
    if not np.allclose(result_f, parsed_f, rtol=1e-12, atol=1e-3):
        raise ValueError("HFSS result frequencies do not match the exported Touchstone")
    # touchstone_utils intentionally rounds reported dB arrays to 4 decimals.
    if not np.allclose(result_s11, parsed_s11, rtol=0.0, atol=5.1e-5):
        raise ValueError("HFSS result S11 does not match the exported Touchstone")
    if not np.allclose(result_s21, parsed_s21, rtol=0.0, atol=5.1e-5):
        raise ValueError("HFSS result S21 does not match the exported Touchstone")
    return {
        "touchstone_semantically_validated": True,
        "touchstone_path": str(s2p_path),
        "touchstone_bytes": s2p_path.stat().st_size,
        "touchstone_sha256": sha256(s2p_path.read_bytes()).hexdigest(),
        "native_project_present": True,
        "native_project_path": str(project_path),
        "native_project_bytes": project_path.stat().st_size,
        "native_project_sha256": sha256(project_path.read_bytes()).hexdigest(),
        "convergence_verified": False,
        "owned_process_release_verified": False,
    }


def _scaled_resonator_geometry(geometry: dict, factor: float) -> dict:
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("resonator correction factor must be finite and > 0")
    corrected = deepcopy(geometry)
    by_id = {shape["id"]: shape for shape in corrected["shapes"]}
    for index in range(1, 5):
        points = np.asarray(by_id[f"res{index}"]["points_mm"], dtype=float)
        center = points.mean(axis=0)
        points = center + factor * (points - center)
        by_id[f"res{index}"]["points_mm"] = [
            [round(float(x), 6), round(float(y), 6)] for x, y in points
        ]

    trace_width = float(corrected["ports"][0]["width_mm"])
    res1_x = min(point[0] for point in by_id["res1"]["points_mm"])
    res4_x = max(point[0] for point in by_id["res4"]["points_mm"])
    y1 = float(corrected["ports"][0]["y_mm"])
    y2 = float(corrected["ports"][1]["y_mm"])
    by_id["feed_in"]["points_mm"] = base_rect(
        0.0, y1 - trace_width / 2.0, res1_x, y1 + trace_width / 2.0
    )
    by_id["feed_out"]["points_mm"] = base_rect(
        res4_x, y2 - trace_width / 2.0, corrected["board"]["w_mm"],
        y2 + trace_width / 2.0,
    )
    corrected["meta"]["correction"] = {
        "method": "resonator_polygon_scale_about_vertex_centroid",
        "factor_f0_hfss_over_target": factor,
        "iteration": 1,
    }
    corrected["fidelity"]["geometry"] = {
        "label": "empirical_frequency_corrected_geometry",
        "fullwave_verified": False,
        "limitations": [
            "single_scalar_frequency_correction",
            "coupling_gaps_change_during_scaling",
            "signed_coupling_not_read_back",
        ],
    }
    corrected["fidelity"]["hfss"] = {"label": "not_run_for_corrected_geometry", "verified": False}
    corrected["design_log"].append(
        f"Correction proposal: scaled res1-res4 polygons by {factor:.8f} about each "
        "vertex centroid and reattached feeds; this is not validated until iteration 2 runs."
    )
    return corrected


def base_rect(x0: float, y0: float, x1: float, y1: float) -> list:
    return [[round(x0, 6), round(y0, 6)], [round(x1, 6), round(y0, 6)],
            [round(x1, 6), round(y1, 6)], [round(x0, 6), round(y1, 6)]]


def _write_manifest(out_dir: Path, artifact_names: Sequence[str], status: str) -> Path:
    entries = []
    for name in sorted(set(artifact_names)):
        path = out_dir / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        entries.append({"path": name.replace("\\", "/"), "bytes": len(data),
                        "sha256": sha256(data).hexdigest()})
    manifest = {
        "schema": "metaclaw.branched-demo-manifest/1.0",
        "status": status,
        "artifacts": entries,
    }
    path = out_dir / "manifest.yaml"
    _write_yaml(path, manifest)
    return path


def _report(spec: FilterSpec, circuit: dict, geometry: dict, fidelity: dict,
            scan_rows: Optional[list], status: str) -> str:
    diag = geometry["layout_diagnostics"]
    lines = [
        "# True-branched N=4 filter demo",
        "",
        f"Status: `{status}`",
        "",
        "## Specification",
        "",
        f"- Center frequency: {spec.f0_hz / 1e9:.4f} GHz",
        f"- Bandwidth: {spec.bw_hz / 1e6:.1f} MHz",
        f"- Return loss: {spec.return_loss_db:.1f} dB",
        f"- Order: {spec.order}",
        f"- Prescribed low-pass transmission zero: {spec.tx_zeros[0]:+.4g}",
        "- Topology: extended box, `S-1-(2 || 3)-4-L`",
        "",
        "## Evidence layers",
        "",
        f"1. Circuit: `{fidelity['circuit']['label']}`; dense complex response "
        f"residual `{circuit['dense_complex_response_residual']:.3e}` against "
        f"the polynomial target (threshold `{EXACT_TOLERANCE:.1e}`).",
        f"2. Geometry: `{fidelity['geometry']['label']}`; schema validation passed, "
        "but gaps are empirical and signed couplings/parasitics are not calibrated.",
        f"3. HFSS: `{fidelity['hfss']['label']}`. A circuit-exact result is not "
        "reported as full-wave validation.",
        "",
        "## 2 x 2 layout gate",
        "",
        f"Res2-res3 conservative outer-bounding-box diagonal clearance is "
        f"{diag['res2_res3_diagonal_separation_mm']:.6f} mm, versus a required "
        f"{diag['required_diagonal_separation_mm']:.6f} mm "
        f"({diag['required_diagonal_gap_ratio']:.2f} x the largest intended gap): "
        f"`{'PASS' if diag['diagonal_isolation_gate_passed'] else 'FAIL'}`.",
        f"The separately reported axis-aligned copper-box clearance lower bound is "
        f"{diag['res2_res3_bbox_clearance_mm']:.6f} mm.",
        "",
        "## Artifacts",
        "",
        "- `spec.yaml`, `coupling_matrix.yaml`, `circuit_metrics.yaml`",
        "- `circuit_response.s2p`, `circuit_response.svg`, `topology.svg`",
        "- `geometry.yaml`, `layout.svg`, `layout.dxf`",
        "- `fidelity.yaml`, `manifest.yaml`",
    ]
    if scan_rows is not None:
        lines.extend([
            "- `realizability_scan.yaml`, `realizability_scan.txt`",
            "",
            "## Realizability scan",
            "",
            f"All {len(scan_rows)} pinned expected outcomes met: "
            f"`{all(row['expectation_met'] for row in scan_rows)}`. The disconnected "
            "negative control is retained as a failure, not discarded.",
        ])
    lines.extend([
        "",
        "## Commercial-tool claim boundary",
        "",
        "This artifact demonstrates deterministic prescribed-graph synthesis in "
        "MetaClaw. It does not claim that no commercial product can ever synthesize "
        "the topology. The checked local Nuhertz 2024 R2 capability record only "
        "establishes that this machine has no supported headless synthesis/readback "
        "path (`skills/ansys-nuhertz-filtersolutions/references/capability-matrix.md`).",
        "",
    ])
    return "\n".join(lines)


def run_demo(
    *,
    spec: Optional[FilterSpec] = None,
    out_dir: Path | str = DEFAULT_OUTPUT,
    fstart_hz: float = 1.8e9,
    fstop_hz: float = 3.2e9,
    npts: int = 801,
    seed: int = DEFAULT_SEED,
    starts: int = 32,
    include_scan: bool = True,
    scan_starts: int = 48,
    hfss: bool = False,
    correct: bool = False,
    hfss_npts: int = 401,
    version: str = "2024.2",
    hfss_runner: Optional[HfssRunner] = None,
) -> dict:
    """Generate artifacts; live HFSS requires an admitted injected runner.

    ``hfss_runner`` is an injection seam for no-launch contract tests.  The
    public CLI deliberately supplies no runner and therefore refuses
    ``--hfss`` before creating the output directory.
    """
    if spec is None:
        spec = default_spec()
    if (spec.order, list(spec.tx_zeros)) != (4, [1.8]):
        raise ValueError("true-branched demo is pinned to N=4 with one TZ at +1.8")
    if not (fstart_hz > 0.0 and fstop_hz > fstart_hz):
        raise ValueError("need 0 < fstart_hz < fstop_hz")
    if isinstance(npts, bool) or int(npts) != npts or int(npts) < 3:
        raise ValueError("npts must be an integer >= 3")
    if correct and not hfss:
        raise ValueError("correct=True requires hfss=True")
    if hfss and hfss_runner is None:
        raise ValueError(
            "HFSS execution is not admitted for this demo: the legacy "
            "hfss_validate path lacks the canonical hash-bound SimIR, "
            "evidence gates, and verified release contract"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = []
    status = "circuit_and_geometry_complete_hfss_not_run"

    synth = generalized_chebyshev(4, spec.return_loss_db, [1.8])
    fitted = synthesize_topology(
        synth, "extended_box_4", n_starts=starts, seed=seed
    )
    if not fitted.exact:
        failure = {
            "schema": "metaclaw.branched-demo-failure/1.0",
            "stage": "circuit_synthesis",
            "reason": "prescribed_topology_not_circuit_exact",
            "residual": fitted.residual,
            "diagnostics": fitted.diagnostics,
        }
        _write_yaml(out_dir / "failure.yaml", failure)
        _write_manifest(out_dir, ["failure.yaml"], "circuit_synthesis_failed")
        raise RuntimeError(
            f"extended_box_4 did not reach circuit-exact tolerance: {fitted.residual:.3e}"
        )

    f_hz = np.linspace(float(fstart_hz), float(fstop_hz), int(npts))
    response = cm_sparams_bandpass(fitted.M, f_hz, spec.f0_hz, spec.bw_hz)
    circuit = _circuit_metrics(spec, synth, fitted, f_hz, response)
    zero_hz = circuit["transmission_zero_frequency_hz"]

    spec_payload = asdict(spec)
    spec_payload["substrate"] = spec.substrate
    _write_yaml(out_dir / "spec.yaml", spec_payload)
    artifacts.append("spec.yaml")
    matrix_payload = {
        "schema": "metaclaw.filter-coupling-matrix/1.0",
        "topology": "extended_box_4",
        "node_order": ["S", "1", "2", "3", "4", "L"],
        "matrix": fitted.M.tolist(),
        "diagnostics": fitted.diagnostics,
        "design_log": fitted.design_log,
    }
    _write_yaml(out_dir / "coupling_matrix.yaml", matrix_payload)
    artifacts.append("coupling_matrix.yaml")
    _write_yaml(out_dir / "circuit_metrics.yaml", circuit)
    artifacts.append("circuit_metrics.yaml")
    write_touchstone(str(out_dir / "circuit_response.s2p"), f_hz, response, z0=spec.z0)
    artifacts.append("circuit_response.s2p")
    traces = [
        {"name": "S21 circuit-exact", "f_hz": f_hz, "db": _db(response["S21"]),
         "color": "#2563eb"},
        {"name": "S11 circuit-exact", "f_hz": f_hz, "db": _db(response["S11"]),
         "color": "#d97706"},
    ]
    (out_dir / "circuit_response.svg").write_text(
        _response_svg(f_hz, traces, zero_hz), encoding="utf-8"
    )
    artifacts.append("circuit_response.svg")
    (out_dir / "topology.svg").write_text(_topology_svg(fitted.M), encoding="utf-8")
    artifacts.append("topology.svg")

    geometry = design_extended_box_filter(spec, fitted.M)
    # Reuse the existing validator's pure schema gate without launching AEDT.
    from .hfss_validate import validate_geometry_dict
    validate_geometry_dict(geometry)
    geometry["fidelity"]["circuit"] = {
        "label": "circuit_exact",
        "verified": True,
        "dense_complex_response_residual": fitted.residual,
        "threshold": EXACT_TOLERANCE,
    }
    geometry["fidelity"]["geometry"]["schema_validated_no_launch"] = True
    write_geometry_yaml(str(out_dir / "geometry.yaml"), geometry)
    artifacts.append("geometry.yaml")
    (out_dir / "layout.svg").write_text(geometry_svg(geometry, annotate=True), encoding="utf-8")
    artifacts.append("layout.svg")
    write_dxf(str(out_dir / "layout.dxf"), geometry)
    artifacts.append("layout.dxf")

    scan_rows = None
    if include_scan:
        scan_rows = _reference_scan(synth, fitted, scan_starts)
        scan_payload = {
            "schema": "metaclaw.branched-realizability-scan/1.0",
            "deterministic": True,
            "all_expected_outcomes_met": all(row["expectation_met"] for row in scan_rows),
            "cases": scan_rows,
        }
        _write_yaml(out_dir / "realizability_scan.yaml", scan_payload)
        artifacts.append("realizability_scan.yaml")
        table = scan_table(scan_rows)
        (out_dir / "realizability_scan.txt").write_text(table + "\n", encoding="utf-8")
        artifacts.append("realizability_scan.txt")
        if not scan_payload["all_expected_outcomes_met"]:
            status = "realizability_scan_regression"

    fidelity = {
        "schema": "metaclaw.branched-demo-fidelity/1.0",
        "circuit": {
            "label": "circuit_exact",
            "verified": True,
            "criterion": "dense max complex |S11/S21 error| < 1e-6",
            "residual": fitted.residual,
        },
        "geometry": {
            "label": "empirical_geometry_first_pass",
            "schema_validated_no_launch": True,
            "fullwave_verified": False,
            "source": "uncalibrated filterlib.realization.CALIB magnitude curves",
        },
        "hfss": {
            "label": "not_run",
            "solver_execution_verified": False,
            "scientific_spec_validated": False,
        },
    }

    hfss_payload = None
    if hfss:
        hfss_payload = {"iterations": []}
        try:
            first = hfss_runner(
                out_dir / "geometry.yaml", fstart_hz, fstop_hz,
                npts=hfss_npts, out_s2p=out_dir / "hfss_response.s2p",
                project_dir=out_dir / "hfss", version=version,
            )
            evidence1 = _verify_legacy_hfss_artifacts(
                first, out_dir / "hfss_response.s2p", out_dir / "hfss"
            )
            metrics1 = _extract_hfss_metrics(
                first["f_hz"], first["s11_db"], first["s21_db"], spec
            )
            metrics1.update({"iteration": 1, "s2p_path": first["s2p_path"],
                             "project_path": first["project_path"],
                             "artifact_evidence": evidence1})
            hfss_payload["iterations"].append(metrics1)
            artifacts.append("hfss_response.s2p")
            traces.extend([
                {"name": "S21 HFSS iteration 1", "f_hz": first["f_hz"],
                 "db": first["s21_db"], "color": "#0891b2", "dashed": True},
                {"name": "S11 HFSS iteration 1", "f_hz": first["f_hz"],
                 "db": first["s11_db"], "color": "#ef4444", "dashed": True},
            ])
            fidelity["hfss"] = {
                "label": "legacy_hfss_touchstone_exported_unverified",
                "legacy_validator_returned_success": True,
                "touchstone_semantically_validated": True,
                "solver_execution_verified": False,
                "scientific_spec_validated": False,
                "limitation": (
                    "legacy hfss_validate returned a Touchstone and native project; this "
                    "demo does not retain the hash-bound launch, adaptive convergence, "
                    "fresh-message, or owned-release evidence required by the HFSS skill"
                ),
            }
            fidelity["geometry"]["legacy_fullwave_path_completed"] = True
            fidelity["geometry"]["fullwave_verified"] = False
            fidelity["geometry"]["label"] = "legacy_hfss_response_obtained_unverified"
            status = "legacy_hfss_iteration_1_artifacts_complete"

            if correct:
                if metrics1["f0_est_hz"] is None:
                    hfss_payload["correction"] = {
                        "attempted": False,
                        "reason": "no_closed_3db_band_for_frequency_estimate",
                    }
                    status = "legacy_hfss_iteration_1_complete_correction_not_possible"
                else:
                    factor = float(metrics1["f0_est_hz"] / spec.f0_hz)
                    corrected = _scaled_resonator_geometry(geometry, factor)
                    validate_geometry_dict(corrected)
                    write_geometry_yaml(str(out_dir / "geometry_corrected.yaml"), corrected)
                    artifacts.append("geometry_corrected.yaml")
                    (out_dir / "layout_corrected.svg").write_text(
                        geometry_svg(corrected, annotate=True), encoding="utf-8"
                    )
                    artifacts.append("layout_corrected.svg")
                    second = hfss_runner(
                        out_dir / "geometry_corrected.yaml", fstart_hz, fstop_hz,
                        npts=hfss_npts,
                        out_s2p=out_dir / "hfss_response_corrected.s2p",
                        project_dir=out_dir / "hfss_corrected", version=version,
                    )
                    evidence2 = _verify_legacy_hfss_artifacts(
                        second, out_dir / "hfss_response_corrected.s2p",
                        out_dir / "hfss_corrected"
                    )
                    metrics2 = _extract_hfss_metrics(
                        second["f_hz"], second["s11_db"], second["s21_db"], spec
                    )
                    metrics2.update({
                        "iteration": 2,
                        "resonator_scale_factor": factor,
                        "s2p_path": second["s2p_path"],
                        "project_path": second["project_path"],
                        "artifact_evidence": evidence2,
                    })
                    hfss_payload["iterations"].append(metrics2)
                    hfss_payload["correction"] = {
                        "attempted": True,
                        "method": "resonator_polygon_scale_about_vertex_centroid",
                        "factor": factor,
                        "improvement_not_assumed": True,
                    }
                    artifacts.append("hfss_response_corrected.s2p")
                    status = "legacy_hfss_two_iteration_artifacts_complete"
        except Exception as exc:  # retain an honest failure record for a live request
            hfss_payload["failure"] = {
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "completed_iteration_count": len(hfss_payload["iterations"]),
            }
            fidelity["hfss"] = {
                "label": "attempt_failed",
                "solver_execution_verified": False,
                "scientific_spec_validated": False,
                "failure": hfss_payload["failure"],
            }
            fidelity["geometry"]["fullwave_verified"] = False
            fidelity["geometry"]["legacy_fullwave_path_completed"] = False
            status = "hfss_attempt_failed"

        _write_yaml(out_dir / "hfss_metrics.yaml", hfss_payload)
        artifacts.append("hfss_metrics.yaml")
        (out_dir / "hfss_overlay.svg").write_text(
            _response_svg(f_hz, traces, zero_hz), encoding="utf-8"
        )
        artifacts.append("hfss_overlay.svg")

    _write_yaml(out_dir / "fidelity.yaml", fidelity)
    artifacts.append("fidelity.yaml")
    report = _report(spec, circuit, geometry, fidelity, scan_rows, status)
    (out_dir / "design_report.md").write_text(report, encoding="utf-8")
    artifacts.append("design_report.md")
    manifest_path = _write_manifest(out_dir, artifacts, status)
    artifacts.append(manifest_path.name)

    return {
        "status": status,
        "out_dir": str(out_dir.resolve()),
        "artifacts": [str((out_dir / name).resolve()) for name in artifacts],
        "circuit": circuit,
        "fidelity": fidelity,
        "scan": scan_rows,
        "hfss": hfss_payload,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="demo_true_branched",
        description=(
            "N=4 extended-box filter with one TZ at +1.8: circuit-exact synthesis, "
            "2x2 geometry proposal; live HFSS is blocked until the canonical "
            "hash-bound runner is connected."
        ),
    )
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT),
                        help=f"Artifact directory (default: {DEFAULT_OUTPUT}).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Deterministic synthesis seed (default: {DEFAULT_SEED}).")
    parser.add_argument("--starts", type=int, default=32,
                        help="Multi-start attempts for the primary matrix (default: 32).")
    parser.add_argument("--skip-scan", action="store_true",
                        help="Skip the cross-template realizability scan.")
    parser.add_argument("--scan-starts", type=int, default=48,
                        help="Maximum multi-start attempts for positive scan cases (default: 48).")
    parser.add_argument("--fstart", type=float, default=1.8e9)
    parser.add_argument("--fstop", type=float, default=3.2e9)
    parser.add_argument("--npts", type=int, default=801)
    parser.add_argument("--hfss", action="store_true",
                        help=("Request HFSS validation (currently fails closed until the "
                              "canonical hash-bound runner is connected)."))
    parser.add_argument("--correct", action="store_true",
                        help="After --hfss iteration 1, run one scalar frequency correction.")
    parser.add_argument("--hfss-npts", type=int, default=401)
    parser.add_argument("--version", default="2024.2")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        result = run_demo(
            out_dir=args.out,
            fstart_hz=args.fstart,
            fstop_hz=args.fstop,
            npts=args.npts,
            seed=args.seed,
            starts=args.starts,
            include_scan=not args.skip_scan,
            scan_starts=args.scan_starts,
            hfss=args.hfss,
            correct=args.correct,
            hfss_npts=args.hfss_npts,
            version=args.version,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        print(f"[branched-demo] ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"[branched-demo] status: {result['status']}")
    print(f"[branched-demo] artifacts: {result['out_dir']}")
    return 1 if result["status"] in {"hfss_attempt_failed", "realizability_scan_regression"} else 0


if __name__ == "__main__":
    sys.exit(main())
