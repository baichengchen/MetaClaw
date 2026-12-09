"""Bounded same-model symmetry check; no new 100-million-patch reference solve."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import platform

import numpy as np

from metaclaw_core import yaml_io
from .hemisphere import compile_candidate, evaluate
from .hemisphere_symmetry import evaluate_axial


def _field(result):
    parts = result["observation"]["lens"]
    return np.asarray(parts["real"]) + 1j * np.asarray(parts["imag"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Fixed before comparison. This measures algebraic equivalence, not physics.
    relative_tolerance, absolute_tolerance = 1e-9, 1e-12
    reference = yaml_io.read_yaml(args.reference, max_bytes=8 * 1024**2)
    if reference.get("schema") != "metahz.lens-hemisphere-result/v2":
        raise ValueError("Expected retained v2 scalar hemisphere result")
    original = deepcopy(reference["scene"])
    axial = [i for i, offset in enumerate(original["observation"]["offsets_m"]) if offset[0] == 0 and offset[1] == 0]
    if not axial or axial[0] != 0:
        raise ValueError("Retained reference target must be axial")
    value = deepcopy(original)
    value["observation"]["offsets_m"] = [original["observation"]["offsets_m"][i] for i in axial]
    result = evaluate_axial(value, reference["candidate"])
    got, expected = _field(result), _field(reference)[axial]
    difference = np.abs(got - expected)
    reference_passed = bool(np.all(difference <= absolute_tolerance + relative_tolerance * abs(expected)))
    small = deepcopy(value)
    small["shell"]["inner_radius_m"] = 0.04
    small["shell"]["nominal_pitch_m"] = 0.004
    small["target_m"] = [0, 0, 3]
    small["observation"]["offsets_m"] = [[0, 0, 0], [0, 0, -1], [0, 0, 1]]
    cases = []
    for control in ("bare", "uniform", "design"):
        candidate = compile_candidate(small, control=control)
        full, reduced = evaluate(small, candidate, use_symmetry=False), evaluate_axial(small, candidate)
        error = np.abs(_field(reduced) - _field(full))
        passed = bool(np.all(error <= absolute_tolerance + relative_tolerance * abs(_field(full))))
        cases.append({"control": control, "passed": passed, "max_absolute_complex_error": float(max(error)),
                      "full_patch_count": full["evaluation"]["physical_patch_count"],
                      "rings": reduced["evaluation"]["polar_ring_count"]})
    report = {
        "schema": "metahz.dome-symmetry-diagnostic/1",
        "recordedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "python": platform.python_version(), "numpy": np.__version__,
        "scope": "Exact algebraic reduction of scalar midpoint model; no vector or continuum qualification",
        "tolerances": {"relative": relative_tolerance, "absolute": absolute_tolerance},
        "reference": args.reference.as_posix(),
        "retained_reference_axial_indices": axial,
        "omitted_reference_indices": [i for i in range(len(_field(reference))) if i not in axial],
        "original_scene": original, "reduced_request_scene": value,
        "large_case": {"passed": reference_passed, **result["evaluation"],
                       "max_absolute_complex_error": float(max(difference)),
                       "max_relative_complex_error": float(max(difference / abs(expected))),
                       "observation": result["observation"],
                       "note": "Only the three explicitly selected axial probes; no off-axis result is inferred. Timing is one post-import reduced call, not an end-to-end or seven-probe speedup."},
        "fresh_small_full_sum_cases": cases,
        "passed": reference_passed and all(c["passed"] for c in cases),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    yaml_io.write_yaml(args.output, report, overwrite=False)
    print({"passed": report["passed"], "represented_patches": result["evaluation"]["represented_patch_count"],
           "rings": result["evaluation"]["polar_ring_count"], "probes": len(axial),
           "relative_complex_error": report["large_case"]["max_relative_complex_error"],
           "elapsed_seconds": result["evaluation"]["elapsed_seconds"], "report": args.output.as_posix()})
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
