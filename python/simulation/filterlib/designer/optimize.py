"""Bounded geometry optimization; predictions never become qualified EM by rank.

RF metrics use Pozar, Microwave Engineering, chs. 4/8, equal-real-reference
power waves and exp(+j omega t). The sampled squared-hinge objective follows
handover ch. 09; it is an engineering decision rule, not a new physics model.
All geometry/model domains remain owned by layout, DRC and the evaluator.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
from numbers import Integral
import time
from typing import Mapping
import uuid

import numpy as np

from metaclaw_core.ado.contracts import (Candidate, ContractError as AdoError,
                                       SamplingProtocol, Stage)
from metaclaw_core.ado.genetics import ParameterGene, ParameterGenerator
from metaclaw_solvers.lens.lattice_ado import CompassRestartPolicy, LatticePlanner

from . import circuit, drc as artwork, layout
from .contracts import (ContractError, DesignRun, Evaluation, FIDELITIES,
                        FilterPhysicalDesign, FilterRequirement, ModelDomainError,
                        insertion_loss_db, return_loss_db, unpack_s_matrix)
from .networks import group_delay_s

FULL_WAVE = frozenset(("full_wave_harp", "external_pngf", "external_openems", "external_hfss"))
_TERMS = ("passband_il", "passband_variation", "return_loss", "stopband", "group_delay", "area", "length",
          "drc", "uncertainty", "cost")


def _requirement(requirement: FilterRequirement) -> None:
    if not isinstance(requirement, FilterRequirement):
        raise ContractError("requirement must be a FilterRequirement")
    # Match L1's meaningful zero-ripple Butterworth convention.
    (replace(requirement, ripple_db=.1) if requirement.prototype == "butterworth" and
     requirement.ripple_db == 0 else requirement).validate()
    delay = requirement.group_delay_variation_max_s
    if delay is not None and (not math.isfinite(delay) or delay <= 0):
        raise ContractError("group_delay_variation_max_s must be finite and positive")
    if any(a.get("severity") == "error" for a in requirement.ambiguities):
        raise ContractError("requirement has unresolved error ambiguities")


def _physical_ripple_limit(requirement: FilterRequirement) -> float | None:
    """Coordinator L12-05 rule: a default ripple record exempts acceptance.

    Ripple always seeds synthesis. It also limits physical passband IL
    variation unless any assumptions record has field='ripple_db' and
    source='default'. An absent provenance record therefore enforces ripple;
    unrelated defaults and other source labels do not grant an exemption.
    """
    if any(record.get("field") == "ripple_db" and record.get("source") == "default"
           for record in requirement.assumptions):
        return None
    return float(requirement.ripple_db)


def _passbands(requirement: FilterRequirement) -> list[tuple[float, float]]:
    lo, hi = requirement.passband_low_hz, requirement.passband_high_hz
    if requirement.filter_class == "bandpass":
        return [(lo, hi)]
    if requirement.filter_class == "lowpass":
        return [(hi * .05, hi)]
    if requirement.filter_class == "highpass":
        return [(lo, 2 * lo)]
    return [(lo * .5, lo), (hi, hi * 1.5)]


def frequency_grid(requirement: FilterRequirement) -> np.ndarray:
    """Fixed sampled mask: 201 points per passed interval, 81 per stopband.

    Include exact edges/point stops and 101 overview samples. LP starts at
    5% cutoff (DC finite-metal loss is unsupported); HP ends at twice cutoff;
    BS checks .5*f1..f1 and f2..1.5*f2. These finite windows are disclosed,
    not continuous-band or infinite-band compliance. No model bound is clipped.
    """
    _requirement(requirement)
    windows = _passbands(requirement)
    pieces = [np.linspace(a, b, 201) for a, b in windows]
    pieces += [np.linspace(b.f_low_hz, b.f_high_hz, 81) for b in requirement.stopbands]
    if requirement.filter_class in ("bandpass", "bandstop"):
        pieces.append(np.array([math.sqrt(requirement.passband_low_hz * requirement.passband_high_hz)]))
    low, high = min(float(a.min()) for a in pieces), max(float(a.max()) for a in pieces)
    pieces.append(np.linspace(low, high, 101))
    return np.unique(np.concatenate(pieces))


def metrics(requirement: FilterRequirement, evaluation: Evaluation,
            design: FilterPhysicalDesign) -> dict:
    """Actual worst sampled IL/RL/attenuation and drawn-board dimensions.

    IL=-20log10|S21|; RL=-20log10|S11|, in positive dB. Stops use minimum
    attenuation, never the deepest notch. Require covered interval endpoints
    and interior samples; do not interpolate missing evidence. Group delay is
    differentiated separately inside each passed interval, above |S21|=1e-3.
    Its variation scalar is the maximum per-window range, not the objective
    violation. The separate across-windows range also includes delay offsets.
    """
    _requirement(requirement)
    if not isinstance(evaluation, Evaluation):
        raise ContractError("evaluator must return Evaluation")
    evaluation.validate()
    if not design.revision or evaluation.design_revision != design.revision:
        raise ContractError("evaluation is not bound to this design revision")
    if evaluation.status not in ("completed", "unqualified") or evaluation.errors:
        raise ContractError("evaluation has no admissible response: " + "; ".join(evaluation.errors or (evaluation.status,)))
    if not math.isclose(evaluation.reference_impedance_ohm, requirement.port_z0_ohm, rel_tol=1e-12):
        raise ContractError("evaluation reference impedance differs from requirement")
    f = np.asarray(evaluation.frequencies_hz, dtype=float)
    try:
        s = unpack_s_matrix(evaluation.s_matrix)
    except (TypeError, ValueError, IndexError) as exc:
        raise ContractError("response requires a packed full [F,2,2] complex S matrix") from exc
    if (f.ndim != 1 or len(f) < 2 or not np.all(np.isfinite(f)) or np.any(f <= 0)
            or np.any(np.diff(f) <= 0) or s.shape != (len(f), 2, 2) or not np.all(np.isfinite(s))):
        raise ContractError("response requires finite increasing positive frequencies and full [F,2,2] S")
    if np.max(np.linalg.svd(s, compute_uv=False)) > 1 + 1e-6:
        raise ContractError("response violates power-wave passivity (tolerance 1e-6)")
    il, rl = insertion_loss_db(s[:, 1, 0]), return_loss_db(s[:, 0, 0])

    def mask(a, b):
        tol = max(a, b) * 1e-12
        selected = (f >= a - tol) & (f <= b + tol)
        samples = f[selected]
        count = 1 if a == b else 3
        if len(samples) < count or abs(samples[0]-a) > tol or abs(samples[-1]-b) > tol:
            raise ContractError(f"frequency evidence does not cover mask [{a:g}, {b:g}] Hz including endpoints")
        return selected

    passed, delay_samples, delay_ranges = np.zeros(len(f), bool), [], []
    delay_defined = True
    for a, b in _passbands(requirement):
        select = mask(a, b)
        passed |= select
        delay = group_delay_s(f[select], s[select, 1, 0])
        if np.all(np.isfinite(delay)):
            delay_samples.extend(float(value) for value in delay)
            delay_ranges.append(float(np.ptp(delay)))
        else:
            delay_defined = False
            delay_ranges.append(None)
    stopbands = []
    for band in requirement.stopbands:
        selected = mask(band.f_low_hz, band.f_high_hz)
        stopbands.append({"f_low_hz": band.f_low_hz, "f_high_hz": band.f_high_hz,
                          "min_attenuation_db": float(np.min(il[selected])),
                          "target_attenuation_db": band.min_attenuation_db})
    points = np.asarray(design.board_outline, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.all(np.isfinite(points)):
        raise ContractError("invalid board outline for footprint metrics")
    area = abs(float(np.dot(points[:, 0], np.roll(points[:, 1], -1)) -
                     np.dot(points[:, 1], np.roll(points[:, 0], -1)))) / 2
    if area <= 0:
        raise ContractError("board area must be positive")
    return {"fidelity": evaluation.fidelity, "max_passband_il_db": float(np.max(il[passed])),
            "min_passband_rl_db": float(np.min(rl[passed])),
            "passband_il_variation_db": float(np.ptp(il[passed])),
            "min_stopband_attenuation_db": min((b["min_attenuation_db"] for b in stopbands), default=None),
            "stopbands": stopbands, "group_delay_variation_s": max(delay_ranges) if delay_defined else None,
            "group_delay_variation_per_window_s": delay_ranges,
            "group_delay_range_across_windows_s": float(np.ptp(delay_samples)) if delay_defined else None,
            "area_m2": area, "length_m": float(np.max(np.ptp(points, axis=0))),
            "passband_windows_hz": _passbands(requirement), "frequency_points": len(f),
            "warnings": list(evaluation.warnings)}


def objective(requirement: FilterRequirement, evaluation: Evaluation | None,
              design: FilterPhysicalDesign, drc: list[dict]) -> tuple[float, dict]:
    """Return (lower-is-better J, explainable weighted squared-hinge terms).

    Normalize IL/RL/stop deficits by their positive dB targets (floor 1 dB),
    delay/area/length by their explicit positive limits. Stops sum, so no
    stopband is hidden by averaging. Missing optional limits disable terms;
    ripple is a separate physical variation limit unless marked as a default
    in requirement.assumptions; it is never substituted for the total IL cap.
    Variation is normalized by its requested ripple (0.01 dB scale only for
    an explicitly zero-ripple Butterworth request), with no acceptance waiver.
    All weights default to one except uncertainty/cost (zero). Those optional
    terms require evaluator.convergence['uncertainty_normalized'/'cost_normalized'].
    Any DRC error is an infinite hard constraint, irrespective of its weight.
    """
    _requirement(requirement)
    weights = {name: (0. if name in ("uncertainty", "cost") else 1.) for name in _TERMS}
    for name, value in requirement.priority_weights.items():
        if name not in weights or isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
            raise ContractError(f"invalid objective priority weight {name!r}")
        weights[name] = float(value)
    raw = {name: 0. for name in _TERMS}
    errors = [v for v in drc if v.get("severity") == "error"]
    if errors:
        raw["drc"] = float(len(errors))
        return math.inf, {"terms": raw, "weights": weights, "feasible": False,
                          "spec_satisfied": False, "errors": [v["message"] for v in errors]}
    m = metrics(requirement, evaluation, design)

    def excess(observed, limit, scale):
        return (max(0., observed-limit) / scale)**2

    if requirement.max_insertion_loss_db is not None:
        limit = requirement.max_insertion_loss_db
        raw["passband_il"] = excess(m["max_passband_il_db"], limit, max(limit, 1.))
    ripple = _physical_ripple_limit(requirement)
    if ripple is not None:
        raw["passband_variation"] = excess(m["passband_il_variation_db"], ripple, ripple if ripple > 0 else .01)
    limit = requirement.min_return_loss_db
    raw["return_loss"] = excess(limit, m["min_passband_rl_db"], max(limit, 1.))
    raw["stopband"] = sum(excess(b["target_attenuation_db"], b["min_attenuation_db"],
                                  max(b["target_attenuation_db"], 1.)) for b in m["stopbands"])
    if requirement.group_delay_variation_max_s is not None:
        if m["group_delay_variation_s"] is None:
            return math.inf, {"terms": raw, "weights": weights, "metrics": m, "feasible": False,
                              "spec_satisfied": False, "errors": ["passband group delay is undefined below |S21|=1e-3"]}
        limit = requirement.group_delay_variation_max_s
        raw["group_delay"] = excess(m["group_delay_variation_s"], limit, limit)
    for term, observed, limit in (("area", m["area_m2"], requirement.max_area_m2),
                                  ("length", m["length_m"], requirement.max_length_m)):
        if limit is not None:
            raw[term] = excess(observed, limit, limit)
    for name in ("uncertainty", "cost"):
        if weights[name]:
            value = evaluation.convergence.get(name + "_normalized")
            try:
                valid = value is not None and not isinstance(value, bool) and math.isfinite(float(value)) and float(value) >= 0
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                raise ContractError(f"positive {name} weight requires explicit nonnegative {name}_normalized evidence")
            raw[name] = float(value)**2
    terms = {name: weights[name] * value for name, value in raw.items()}
    return sum(terms.values()), {"terms": terms, "normalized_squared_violations": raw,
                                "weights": weights, "metrics": m, "feasible": True,
                                "spec_satisfied": not any(raw[name] > 0 for name in _TERMS[:-2])}


class _Coordinates:
    """Bounded [0,1] coordinates, logarithmic gaps, exact seed at 1/2.

    Piecewise affine coordinates on either side of the seed retain the full
    approved box even for asymmetric bounds. Gap interpolation is in log(m).
    This is a search coordinate transform, not an inverse coupling model.
    """
    def __init__(self, design):
        self.fixed, self.axes = {}, {}
        if set(design.parameters) != set(design.parameter_bounds):
            raise ContractError("design parameter names must match parameter_bounds")
        def priority(name):
            return (0 if name.startswith(("l_res_", "l_coupled_", "l_section_", "l_stub_")) else
                    1 if name.startswith("gap_") else 2 if name.startswith("tap_") else
                    3 if name == "span_m" else 4, name)
        for name in sorted(design.parameters, key=priority):
            lo, hi = design.parameter_bounds[name]
            value = design.parameters[name]
            if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in (lo, hi, value)) or not lo <= value <= hi:
                raise ContractError(f"invalid bounds/value for parameter {name}")
            if lo == hi:
                self.fixed[name] = value
                continue
            log = name.startswith("gap_")
            if log and lo <= 0:
                raise ContractError("gap bounds must be strictly positive for log coordinates")
            transform = math.log if log else float
            self.axes[name] = (transform(lo), transform(value), transform(hi), log)
        self.names = tuple(self.axes)

    def updates(self, values):
        if set(values) != set(self.names):
            raise ContractError("coordinate vector does not match active parameters")
        result = dict(self.fixed)
        for name, (lo, middle, hi, log) in self.axes.items():
            x = float(values[name])
            if not math.isfinite(x) or not 0 <= x <= 1:
                raise ContractError("search proposed an out-of-bounds coordinate")
            transformed = lo + 2*x*(middle-lo) if x <= .5 else middle + (2*x-1)*(hi-middle)
            result[name] = math.exp(transformed) if log else transformed
        return result


MAX_MARGIN_DB = 3.
DENSE_POINTS = 2001


def with_margin(requirement: FilterRequirement, margin_db: float) -> FilterRequirement:
    """The mask tightened by margin_db: RL and rejection floors raised, IL ceiling lowered.

    A sampled search stops once every violation reaches zero, so a passing
    design otherwise sits on its mask edge and can fail between samples.
    Ripple (a passband variation, not a level), delay and size limits are unchanged.
    """
    _requirement(requirement)
    margin_db = _margin(margin_db)
    if not margin_db:
        return requirement
    il = requirement.max_insertion_loss_db
    if il is not None and il <= margin_db:
        raise ContractError("margin_db must be smaller than max_insertion_loss_db")
    return replace(requirement, min_return_loss_db=requirement.min_return_loss_db + margin_db,
                   max_insertion_loss_db=None if il is None else il - margin_db,
                   stopbands=tuple(replace(b, min_attenuation_db=b.min_attenuation_db + margin_db)
                                   for b in requirement.stopbands))


def _margin(value) -> float:
    try:
        valid = not isinstance(value, bool) and math.isfinite(float(value)) and 0 <= float(value) <= MAX_MARGIN_DB
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ContractError(f"margin_db must be a number from 0 to {MAX_MARGIN_DB:g} dB")
    return float(value)


def dense_recheck(requirement: FilterRequirement, design: FilterPhysicalDesign,
                  frequencies_hz=None) -> dict:
    """Re-evaluate one drawn design's circuit on DENSE_POINTS samples per pass window.

    The given (or default) grid is kept, so every mask edge stays sampled. This
    guards against a pass that exists only between the search's samples; it is
    the same circuit model, not an independent or EM check.
    """
    base = frequency_grid(requirement) if frequencies_hz is None else np.asarray(frequencies_hz, float)
    f = np.unique(np.r_[base, *[np.linspace(a, b, DENSE_POINTS) for a, b in _passbands(requirement)]])
    evaluation = circuit.response(design, f)
    score, breakdown = objective(requirement, evaluation, design, artwork.check(design))
    return {"design_revision": design.revision, "fidelity": evaluation.fidelity, "frequency_points": len(f),
            "spec_satisfied": bool(math.isfinite(score) and breakdown["spec_satisfied"]),
            "objective_score": score if math.isfinite(score) else None,
            "metrics": breakdown.get("metrics")}


def _qualified(evaluation: Evaluation) -> bool:
    if evaluation.fidelity not in FULL_WAVE or evaluation.status != "completed" or evaluation.errors:
        return False
    c = evaluation.convergence
    if (c.get("study_design_revision") != evaluation.design_revision or c.get("refinement_passed") is not True
            or c.get("qualification_blocker")):
        return False
    if evaluation.fidelity == "full_wave_harp":
        return (evaluation.badge == "em_converged" and "HARP_QUALIFIED" in evaluation.qualifications
                and c.get("calibrated_microstrip_ports") is True)
    return evaluation.badge in ("em_converged", "externally_verified")


def _inert_evaluation(evaluation: Evaluation) -> dict | None:
    data = evaluation.to_dict()
    data["runtime_s"], data["memory_bytes"] = {}, {}
    try:
        json.dumps(data, allow_nan=False)
    except (ValueError, TypeError, OverflowError):
        # A failed call still has a lineage row and error, but malformed arrays
        # must not become a persistent Evaluation or substitute numerical zeros.
        return None
    return data


def _cancelled(cancel):
    return bool(cancel() if callable(cancel) else cancel.is_set()) if cancel is not None else False


def run(requirement, design, *, mode, budget, seed, evaluator=None,
        progress=None, cancel=None) -> DesignRun:
    """Optimize continuous geometry through seeded GA or reused lattice ADO.

    Budget keys: max_evaluations (legacy alias evaluations), max_full_em,
    max_seconds; optional fidelity declares the evaluator's producer before
    dispatch. Optional margin_db (default 0) makes the search score and stop
    rule use with_margin(requirement); each row's objective still reports the
    actual mask, and its margin_objective the tightened one. An undeclared evaluator conservatively reserves one EM slot;
    circuit results release it. Counts include failed calls; DRC rejections
    consume only proposal/time allowance. An evaluator's ModelDomainError
    rejects that candidate after a charged call and the search continues;
    any other evaluator exception stops it as evaluator_failed. Evaluators are synchronous and must
    enforce their own per-call deadlines: this loop cannot kill a callable.
    """
    _requirement(requirement)
    if not isinstance(design, FilterPhysicalDesign) or not design.revision:
        raise ContractError("optimization requires a finalized FilterPhysicalDesign")
    if requirement.topology is not None and requirement.topology != design.topology:
        raise ContractError("design topology differs from pinned requirement")
    if requirement.prototype is not None or requirement.order is not None:
        source = layout._metadata(design)["synthesis"]
        for key in ("prototype", "order"):
            pinned = getattr(requirement, key)
            if pinned is not None and source.get(key) != pinned:
                raise ContractError(f"design {key} differs from pinned requirement")
    if mode not in ("ga", "ado") or isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ContractError("mode must be ga|ado and seed a nonnegative integer")
    if not isinstance(budget, Mapping):
        raise ContractError("budget must be a mapping")
    if "evaluations" in budget and "max_evaluations" in budget and budget["evaluations"] != budget["max_evaluations"]:
        raise ContractError("conflicting evaluations and max_evaluations budgets")
    maximum = budget.get("max_evaluations", budget.get("evaluations", 100))
    full_cap, seconds = budget.get("max_full_em", maximum), budget.get("max_seconds", 60.)
    for name, value in (("max_evaluations", maximum), ("max_full_em", full_cap)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ContractError(f"{name} must be a nonnegative integer")
    try:
        valid_seconds = not isinstance(seconds, bool) and math.isfinite(float(seconds)) and float(seconds) >= 0
    except (TypeError, ValueError, OverflowError):
        valid_seconds = False
    if not valid_seconds:
        raise ContractError("max_seconds must be finite and nonnegative")
    seconds = float(seconds)
    margin = _margin(budget.get("margin_db", 0.))
    target = with_margin(requirement, margin)
    if evaluator is None:
        grid = frequency_grid(requirement)
        evaluator = lambda candidate: circuit.response(candidate, grid)
        declared = "circuit"
    else:
        if not callable(evaluator):
            raise ContractError("evaluator must be callable(design) -> Evaluation")
        declared = budget.get("fidelity", getattr(evaluator, "fidelity", None))
    if declared is not None and declared not in FIDELITIES:
        raise ContractError("unknown evaluator fidelity declaration")
    coordinates = _Coordinates(design)
    if mode == "ado" and len(coordinates.names) > 16:
        raise ContractError("reused lattice ADO supports at most 16 active parameters; use GA for this design")
    started = time.monotonic()
    lineage, telemetry, by_fidelity, records = [], [], {}, {}
    spent = {"evaluations": 0, "full_em": 0, "by_fidelity": by_fidelity}
    best = {"predicted": None, "verified": None}
    cache, stop_reason = {}, None
    attempt_limit = max(32, 20 * maximum)
    settings = {"mode": mode, "seed": int(seed), "budget": dict(budget), "model_calls": 0,
                "coordinate_names": list(coordinates.names), "gap_coordinates": "log_m",
                "max_proposals": attempt_limit, "margin_db": margin}

    def stop():
        if _cancelled(cancel):
            return "cancelled"
        if time.monotonic()-started >= seconds:
            return "max_seconds"
        if spent["evaluations"] >= maximum:
            return "max_evaluations"
        if len(lineage) >= attempt_limit:
            return "max_proposals"
        return None

    def assess(candidate, parents, action, values=None):
        nonlocal stop_reason
        entry = {"iteration": len(lineage), "parent": parents[0] if parents else None,
                 "parents": list(parents), "design_revision": candidate.revision,
                 "design": candidate.to_dict(), "parameters": dict(candidate.parameters),
                 "coordinates": values, "fidelity": None, "action": action,
                 "evaluation": None, "objective": None, "score": None, "evaluated": False}
        violations = artwork.check(candidate, requirement)
        if any(v.get("severity") == "error" for v in violations):
            _, breakdown = objective(requirement, None, candidate, violations)
            entry.update(objective=breakdown, status="drc_rejected", drc=violations)
            lineage.append(entry)
            return None
        if candidate.revision in cache:
            score, old = cache[candidate.revision]
            entry.update(status="cache_hit", score=score, objective=deepcopy(old["objective"]),
                         fidelity=old["fidelity"], cached_iteration=old["iteration"])
            lineage.append(entry)
            return score
        stop_reason = stop()
        if stop_reason:
            return None
        reserve = declared is None or declared in FULL_WAVE
        if reserve and spent["full_em"] >= full_cap:
            stop_reason = "max_full_em" if declared else "max_full_em_undeclared_evaluator"
            return None
        spent["evaluations"] += 1
        spent["full_em"] += int(reserve)
        fidelity, score, result = declared or "unknown", None, None
        before = time.monotonic()
        try:
            result = evaluator(candidate)
            if not isinstance(result, Evaluation):
                raise ContractError("evaluator must return Evaluation")
            if not isinstance(result.fidelity, str) or result.fidelity not in FIDELITIES:
                raise ContractError("evaluator returned an unknown fidelity")
            fidelity = result.fidelity
            if reserve and fidelity not in FULL_WAVE:
                spent["full_em"] -= 1
            elif not reserve and fidelity in FULL_WAVE:
                spent["full_em"] += 1
            if declared is not None and fidelity != declared:
                stop_reason = "evaluator_fidelity_mismatch"
                raise ContractError(f"evaluator declared {declared} but returned {fidelity}")
            try:
                json.dumps(result.to_dict(), allow_nan=False)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ContractError("evaluator evidence contains nonfinite or nonserializable data") from exc
            score, breakdown = objective(requirement, result, candidate, violations)
            entry.update(evaluation=_inert_evaluation(result), objective=breakdown, status=result.status)
            if margin:
                score, margined = objective(target, result, candidate, violations)
                entry["margin_objective"] = margined
            else:
                margined = breakdown
            entry["score"] = score if math.isfinite(score) else None
            if math.isfinite(score):
                kind = "verified" if _qualified(result) else "predicted"
                if best[kind] is None or score < best[kind][0]:
                    best[kind] = (score, candidate.revision)
                if margined["spec_satisfied"]:
                    stop_reason = "spec_satisfied_with_margin" if margin else "spec_satisfied"
            else:
                score = None
        except ModelDomainError as exc:
            # Outside the evaluator's model, like a DRC rejection but after a charged
            # call: this candidate gets no score and the search continues.
            entry.update(status="model_rejected", errors=[f"{type(exc).__name__}: {exc}"])
            score = None
        except Exception as exc:
            entry.update(status="evaluation_failed", errors=[f"{type(exc).__name__}: {exc}"])
            if result is not None and isinstance(result, Evaluation):
                entry["evaluation"] = _inert_evaluation(result)
                if result.status in ("cancelled", "rejected", "failed"):
                    entry["status"] = result.status
                    stop_reason = {"cancelled": "cancelled", "rejected": "evaluator_rejected",
                                   "failed": "evaluator_failed"}[result.status]
            stop_reason = stop_reason or "evaluator_failed"
        by_fidelity[fidelity] = by_fidelity.get(fidelity, 0) + 1
        entry.update(fidelity=fidelity, evaluated=True)
        lineage.append(entry)
        reported = {"runtime_s": {}, "memory_bytes": {}}
        if isinstance(result, Evaluation):
            try:
                reported = json.loads(json.dumps({"runtime_s": dict(result.runtime_s),
                                                   "memory_bytes": dict(result.memory_bytes)}, allow_nan=False))
            except (ValueError, TypeError, OverflowError):
                reported["report_error"] = "nonfinite or nonserializable evaluator telemetry omitted"
        telemetry.append({"iteration": entry["iteration"], "observed_seconds": time.monotonic()-before, **reported})
        cache[candidate.revision] = score, entry
        records[candidate.revision] = entry
        if progress is not None:
            progress({"iteration": entry["iteration"], "evaluations": spent["evaluations"],
                      "max_evaluations": maximum, "full_em": spent["full_em"], "fidelity": fidelity,
                      "design_revision": candidate.revision, "score": score,
                      "objective": deepcopy(entry["objective"]), "action": action,
                      "elapsed_s": time.monotonic()-started})
        if _cancelled(cancel):
            stop_reason = "cancelled"
        return score

    stop_reason = stop()
    baseline_score = None
    if not stop_reason:
        baseline_score = assess(design, (), "seed", {name: .5 for name in coordinates.names})
    if not coordinates.names:
        stop_reason = stop_reason or "no_active_parameters"
    elif not stop_reason and baseline_score is None:
        stop_reason = "seed_rejected"

    if mode == "ga" and not stop_reason:
        physical, parents_by_id = {}, {}
        def compiler(values, candidate_id, parents, action):
            vector = dict(values)
            try:
                built = layout.regenerate(design, coordinates.updates(vector))
            except ContractError as exc:
                # ParameterGenerator owns its own bounded proposal retries.
                raise AdoError(str(exc)) from exc
            physical[candidate_id], parents_by_id[candidate_id] = built, parents
            return Candidate(candidate_id, built.revision, built.revision, values, parents, action)
        genes = tuple(ParameterGene(name, "filter", "normalized", "continuous", .5, 0., 1.)
                      for name in coordinates.names)
        generator = ParameterGenerator(genes, compiler, seed=int(seed))
        # Protocol is only an operator deduplication namespace; the circuit grid
        # is not converted to antenna angular/frequency sampling.
        protocol = SamplingProtocol("filter-geometry-operators", (1,), (0,), False)
        initial = Candidate("filter-seed", design.revision, design.revision,
                            tuple((name, .5) for name in coordinates.names))
        physical[initial.candidate_id] = design
        pool = [(baseline_score, initial)]
        settings.update(reuse="metaclaw_core.ado.genetics.ParameterGenerator", population_size=16,
                        elite_count=1, crossover_probability=.8, mutation_sigma=.05,
                        mutation_probability="1/active_parameters", tournament_size=3)
        while not stop_reason:
            stop_reason = stop()
            if stop_reason:
                break
            pool.sort(key=lambda item: item[0])
            try:
                child = generator.next_batch(tuple(item[1] for item in pool[:16]), 1, None,
                                             Stage.PARAMETER_SEARCH, protocol)[0]
            except AdoError as exc:
                stop_reason = "proposal_exhausted"
                settings["proposal_failure"] = str(exc)
                break
            built = physical[child.candidate_id]
            parents = tuple(physical[p].revision for p in child.parent_ids)
            value = assess(built, parents, "ga_crossover_mutation", dict(child.parameters))
            if value is not None:
                pool.append((value, child))
                pool.sort(key=lambda item: item[0])
                pool = pool[:16]
        settings["operator_statistics"] = dict(generator.statistics)
    elif mode == "ado" and not stop_reason:
        bounds = [{"path": name, "lower": 0., "upper": 1., "step": 1/1024}
                  for name in coordinates.names]
        planner = LatticePlanner(bounds, seed=int(seed))
        policy = CompassRestartPolicy()
        planner.observe([.5]*len(bounds), -baseline_score, design.revision)
        rejections, recent, plans = 0, [], []
        settings.update(reuse="lens.lattice_ado.CompassRestartPolicy + LatticePlanner (core lattice_search)",
                        policy=policy.kind, lattice_intervals=1024, restart_size=8, min_gain=.01)
        while not stop_reason:
            stop_reason = stop()
            if stop_reason:
                break
            vector = planner.next_vector()
            if vector is None:
                schema = planner.schema()
                evidence = planner.evidence(remaining_evaluations=maximum-spent["evaluations"],
                                           recent_rejections=recent[-4:], last_evaluations=[],
                                           rejected_plans=rejections)
                proposal, receipt = policy.propose(schema=schema, evidence=evidence)
                reason = planner.accept(proposal)
                plans.append({"proposal": proposal, "policy": receipt, "rejected": reason})
                if reason:
                    rejections += 1
                    recent.append(reason)
                    if rejections > attempt_limit:
                        stop_reason = "proposal_exhausted"
                continue
            values = dict(zip(coordinates.names, vector))
            parent_ref = (planner.cache[planner.space.key(planner.state["incumbent"])]["ref"]
                          if planner.state is not None else best["predicted"][1] if best["predicted"] else design.revision)
            action = planner.plan["operation"]
            try:
                built = layout.regenerate(design, coordinates.updates(values))
            except ContractError as exc:
                lineage.append({"iteration": len(lineage), "parent": parent_ref, "parents": [parent_ref],
                                "design_revision": None, "coordinates": values, "action": action,
                                "fidelity": None, "evaluation": None, "objective": None, "score": None,
                                "evaluated": False, "status": "geometry_rejected", "errors": [str(exc)]})
                planner.observe(vector, None, f"geometry-rejected-{len(lineage)}")
                continue
            score = assess(built, (parent_ref,), action, values)
            planner.observe(vector, None if score is None else -score, built.revision)
        settings["plans"], settings["closed_plans"] = plans, planner.finish()

    settings["model_rejections"] = sum(row.get("status") == "model_rejected" for row in lineage)
    settings.update(spent={**spent, "seconds": time.monotonic()-started, "proposals": len(lineage)},
                    stop_reason=stop_reason or "search_exhausted", telemetry=telemetry,
                    state="CANCELLED" if stop_reason == "cancelled" else
                    "REJECTED" if stop_reason in ("seed_rejected", "evaluator_rejected", "max_full_em_undeclared_evaluator") else
                    "FAILED" if stop_reason in ("evaluator_failed", "evaluator_fidelity_mismatch") else "COMPLETED")
    return DesignRun(run_id=f"filter-{mode}-{uuid.uuid4().hex}", prompt="",
                     requirement=requirement.to_dict(), lineage=tuple(lineage), optimizer=settings,
                     candidates=tuple({"design_revision": key, "design": row["design"],
                                       "score": row["score"], "objective": row["objective"],
                                       "fidelity": row["fidelity"]} for key, row in records.items()),
                     best_predicted_revision=None if best["predicted"] is None else best["predicted"][1],
                     best_verified_revision=None if best["verified"] is None else best["verified"][1])


def select_for_full_wave(run: DesignRun, k: int) -> list[dict]:
    """Choose up to k predicted snapshots by Pareto fronts, then J and iteration.

    Dominance uses the normalized violation terms plus footprint area. Exclude
    every revision already attempted at full-wave fidelity, including failures;
    no solver is invoked and no fidelity or qualification is upgraded.
    """
    if not isinstance(run, DesignRun) or isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
        raise ContractError("select_for_full_wave requires DesignRun and nonnegative integer k")
    attempted = {row.get("design_revision") for row in run.lineage
                 if row.get("evaluated") and row.get("fidelity") in FULL_WAVE}
    rows = {}
    for row in run.lineage:
        if (not row.get("evaluated") or row.get("fidelity") not in ("analytic", "circuit", "reduced")
                or row.get("score") is None or row.get("design_revision") in attempted
                or not row.get("objective", {}).get("feasible") or not row.get("design")):
            continue
        rows.setdefault(row["design_revision"], row)
    remaining, selected = list(rows.values()), []
    def vector(row):
        obj = row["objective"]
        # Historical runs retain their recorded objective; absent later terms
        # do not rewrite old acceptance or prevent selection of their snapshots.
        return [obj["normalized_squared_violations"].get(name, 0.) for name in _TERMS[:-2]] + [obj["metrics"]["area_m2"]]
    while remaining and len(selected) < k:
        vectors = [vector(row) for row in remaining]
        front = [row for i, row in enumerate(remaining) if not any(
            all(a <= b for a, b in zip(other, vectors[i])) and any(a < b for a, b in zip(other, vectors[i]))
            for j, other in enumerate(vectors) if i != j)]
        front.sort(key=lambda row: (row["score"], row["iteration"]))
        selected.extend(front[:k-len(selected)])
        chosen = {row["design_revision"] for row in front}
        remaining = [row for row in remaining if row["design_revision"] not in chosen]
    return deepcopy(selected)
