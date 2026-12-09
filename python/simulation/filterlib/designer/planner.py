"""Deterministic Release-A topology planning from drawn circuit evidence.

Order bounds call the Matthaei/Pozar lowpass prototype relations through
``prototypes.minimum_order`` and the exact LP/BP/BS frequency transformations.
Those are ideal-network lower bounds, not promises about lossy copper. Layout,
DRC and circuit calls enforce their documented microstrip model domains. No EM
result or calibrated gap law is inferred here; see PHYSICS.md and LAYOUT.md.
"""
from __future__ import annotations

import math
from dataclasses import replace
from itertools import combinations
from typing import Mapping

import numpy as np

from . import circuit, drc, layout, optimize, prototypes, synthesis
from .contracts import ContractError, FilterRequirement, PROTOTYPES

MAX_ORDER = 15
_TOPOLOGIES = {
    "lowpass": ("stepped_impedance_lowpass",),
    "bandpass": ("parallel_coupled_bandpass", "hairpin_bandpass"),
    "bandstop": ("stub_bandstop",),
    "highpass": (),
}


def _reported(value):
    """Report planner numbers at 12 significant digits, retaining raw circuit S.

    LAPACK may differ in the last binary bits across repeated small solves.
    Stable summary precision is far finer than these first-order models'
    accuracy; it does not change the circuit kernel or objective definition.
    """
    if isinstance(value, float):
        return float(format(value, ".12g"))
    if isinstance(value, dict):
        # Mask coordinates, targets and user weights are inputs, not measured
        # summaries. Preserve their exact values for subsequent evidence joins.
        inputs = {"f_low_hz", "f_high_hz", "target_attenuation_db", "passband_windows_hz", "weights"}
        return {key: item if key in inputs else _reported(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_reported(item) for item in value)
    return value


def _minimum_order(requirement: FilterRequirement, prototype: str) -> tuple[int, list[str]]:
    """Take the strongest order bound over the closest point in every stopband.

    Bandstop's centre maps to infinity and imposes only N>=1 for an all-pole
    prototype. Butterworth synthesis retains its -3.0103 dB natural cutoff;
    an Ap-based minimum order does not silently rescale that physical seed.
    """
    order, reasons = 1, []
    for band in requirement.stopbands:
        frequencies = [band.f_low_hz, band.f_high_hz]
        if requirement.filter_class == "bandpass":
            centre = math.sqrt(requirement.passband_low_hz * requirement.passband_high_hz)
            if band.f_low_hz <= centre <= band.f_high_hz:
                frequencies.append(centre)
        omega = prototypes.lowpass_prototype_omega(
            requirement.filter_class, frequencies,
            f1_hz=requirement.passband_low_hz, f2_hz=requirement.passband_high_hz,
            fc_hz=(requirement.passband_high_hz if requirement.filter_class == "lowpass"
                   else requirement.passband_low_hz))
        ratio = float(np.min(np.abs(omega)))
        if ratio <= 1 or math.isclose(ratio, 1., rel_tol=1e-12) or math.isnan(ratio):
            raise ContractError("stopband maps inside or on the prototype passband; no finite separating order")
        bound = 1 if math.isinf(ratio) or band.min_attenuation_db <= requirement.ripple_db else prototypes.minimum_order(
            prototype, passband_ripple_db=requirement.ripple_db,
            stop_attenuation_db=band.min_attenuation_db, omega_ratio=ratio)
        order = max(order, bound)
        reasons.append(f"{band.min_attenuation_db:g} dB at [{band.f_low_hz:g}, {band.f_high_hz:g}] Hz: "
                       f"closest |Omega|={ratio:.6g}, ideal {prototype} order >= {bound}.")
    if not requirement.stopbands:
        reasons.append("No stopband requirement: order 1 is the unconstrained lower bound; compare order 2 as well.")
    if prototype == "butterworth":
        reasons.append("Butterworth seed uses its -3.0103 dB natural cutoff; the Ap-based order bound does not retune that cutoff.")
    return order, reasons


def _footprint(design) -> dict:
    points = design.board_outline
    area = abs(sum(x * b - y * a for (x, y), (a, b) in zip(points, (*points[1:], points[0])))) / 2
    spans = [max(p[i] for p in points) - min(p[i] for p in points) for i in (0, 1)]
    return {"area_m2": area, "length_m": max(spans)}


def _mask_reasons(requirement, predicted, breakdown) -> list[str]:
    reasons = []
    if requirement.max_insertion_loss_db is not None and predicted["max_passband_il_db"] > requirement.max_insertion_loss_db:
        reasons.append(f"Predicted maximum passband IL {predicted['max_passband_il_db']:.6g} dB exceeds "
                       f"{requirement.max_insertion_loss_db:g} dB; lossy microstrip seed requires tuning and the target may be infeasible.")
    ripple = optimize._physical_ripple_limit(requirement)
    if ripple is not None:
        variation = predicted.get("passband_il_variation_db")
        if variation is None or not math.isfinite(variation):
            reasons.append("Predicted passband IL variation is unavailable for the explicitly requested physical ripple limit.")
        elif variation > ripple:
            reasons.append(f"Predicted passband IL variation {variation:.6g} dB exceeds explicitly requested ripple "
                           f"{ripple:g} dB; geometry tuning is required.")
    if predicted["min_passband_rl_db"] < requirement.min_return_loss_db:
        reasons.append(f"Predicted minimum passband RL {predicted['min_passband_rl_db']:.6g} dB is below "
                       f"{requirement.min_return_loss_db:g} dB; geometry tuning is required.")
    for observed, band in zip(predicted.get("stopbands", ()), requirement.stopbands):
        if observed["min_attenuation_db"] < band.min_attenuation_db:
            reasons.append(f"Predicted rejection {observed['min_attenuation_db']:.6g} dB in "
                           f"[{band.f_low_hz:g}, {band.f_high_hz:g}] Hz is below {band.min_attenuation_db:g} dB.")
    if requirement.group_delay_variation_max_s is not None:
        delay = predicted.get("group_delay_variation_s")
        if delay is None or not math.isfinite(delay) or delay > requirement.group_delay_variation_max_s:
            reasons.append("Predicted group-delay variation is undefined or exceeds the requested bound.")
    if not breakdown.get("spec_satisfied", False) and not reasons:
        reasons.append("Circuit seed misses the shared sampled objective constraints; inspect the objective breakdown.")
    return reasons


def candidates(requirement: FilterRequirement) -> list[dict]:
    """Rank topology x prototype x minimum-order/+1 by the shared objective.

    A pinned choice is never replaced. Physically generated candidates retain
    their numerical circuit metrics even when their sampled RF mask fails;
    ``mask_failures`` explains needed tuning. Only build/evaluation failures
    carry ``rejected``. Undrawable or DRC-invalid candidates have
    ``score=None`` and no fabricated RF metrics. All declared approximation
    warnings remain visible. Only actual model-domain failures stop evaluation;
    an approximate electrical seed is not itself a full-wave qualification.
    Scores are minimised, with deterministic topology/prototype/order tie breaks.
    """
    if not isinstance(requirement, FilterRequirement):
        raise ContractError("requirement must be a FilterRequirement")
    validation = replace(requirement, ripple_db=.1) if requirement.prototype == "butterworth" and requirement.ripple_db == 0 else requirement
    validation.validate()
    if requirement.ripple_db <= 0:
        # minimum_order needs Ap>0 even when the pinned Butterworth seed itself
        # has no ripple parameter. A 3 dB bound states its actual edge convention.
        order_requirement = replace(requirement, ripple_db=10 * math.log10(2))
    else:
        order_requirement = requirement
    topologies = ((requirement.topology,) if requirement.topology else _TOPOLOGIES[requirement.filter_class])
    prototypes_ = (requirement.prototype,) if requirement.prototype else PROTOTYPES
    if not topologies:
        return [{"topology": None, "prototype": requirement.prototype, "order": requirement.order,
                 "predicted": {}, "score": None, "reasons": ["Release-A has no highpass physical topology."],
                 "rejected": "Release-A has no highpass physical topology.",
                 "status": "rejected", "mask_failures": []}]
    ranked = []
    for topology in topologies:
        for prototype in prototypes_:
            try:
                minimum, order_reasons = _minimum_order(order_requirement, prototype)
            except ContractError as exc:
                ranked.append({"topology": topology, "prototype": prototype, "order": requirement.order,
                               "predicted": {}, "score": None, "reasons": [str(exc)], "rejected": str(exc),
                               "status": "rejected", "mask_failures": []})
                continue
            orders = (requirement.order,) if requirement.order is not None else (minimum, minimum + 1)
            for order in orders:
                row = {"topology": topology, "prototype": prototype, "order": order,
                       "predicted": {}, "score": None, "reasons": list(order_reasons),
                       "mask_failures": []}
                failures = []
                if order < minimum:
                    row["reasons"].append(f"Pinned order {order} is below the ideal stopband lower bound {minimum}; inspect the actual circuit mask.")
                try:
                    if topology not in _TOPOLOGIES[requirement.filter_class]:
                        raise ContractError(f"pinned topology {topology} does not match {requirement.filter_class}")
                    if order > MAX_ORDER:
                        raise ContractError(f"required order {order} exceeds Release-A order limit {MAX_ORDER}")
                    seed = synthesis.synthesize(requirement, topology, prototype, order)
                    row["reasons"].extend(seed.validity_warnings)
                    design = layout.generate(requirement, seed)
                    row["predicted"] = _footprint(design)
                    row["design_revision"] = design.revision
                    violations = drc.check(design, requirement)
                    row["drc"] = violations
                    errors = [v for v in violations if v["severity"] == "error"]
                    if errors:
                        raise ContractError("DRC: " + "; ".join(v["rule"] + ": " + v["message"] for v in errors))
                    evaluation = circuit.response(design, optimize.frequency_grid(requirement))
                    predicted = optimize.metrics(requirement, evaluation, design)
                    predicted["fidelity"] = evaluation.fidelity
                    row["predicted"] = predicted
                    score, breakdown = optimize.objective(requirement, evaluation, design, violations)
                    row["score"] = score if math.isfinite(score) else None
                    row["objective"] = breakdown
                    row["reasons"].append("Shared normalised weighted objective; lower score is better. Circuit-only prediction, no EM qualification.")
                    row["reasons"].extend(evaluation.warnings)
                    row["reasons"].append(f"Drawn footprint: {predicted['area_m2'] * 1e6:.6g} mm^2; "
                                          f"longest board span {predicted['length_m'] * 1e3:.6g} mm.")
                    row["mask_failures"].extend(_mask_reasons(requirement, predicted, breakdown))
                except (ContractError, ValueError, np.linalg.LinAlgError) as exc:
                    failures.append(str(exc))
                if failures:
                    row["rejected"] = "; ".join(failures)
                    row["status"] = "rejected"
                    row["reasons"].extend(failures)
                else:
                    row["status"] = "needs_tuning" if row["mask_failures"] else "meets_mask_predicted"
                row["reasons"].extend(row["mask_failures"])
                ranked.append(row)
    ranked = [_reported(row) for row in ranked]
    ranked.sort(key=lambda row: (row["score"] is None, row["score"] if row["score"] is not None else math.inf,
                                 row["topology"] or "", row["prototype"] or "", row["order"] or 0))
    return ranked


def _prediction(row: Mapping, metric: str) -> float | None:
    predicted = row.get("predicted")
    value = predicted.get(metric) if isinstance(predicted, Mapping) else None
    try:
        return float(value) if value is not None and not isinstance(value, bool) and math.isfinite(float(value)) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _reference(row: Mapping) -> dict:
    return {key: row.get(key) for key in ("topology", "prototype", "order", "design_revision")}


def _comparison(first: Mapping, second: Mapping) -> dict:
    deltas, effects = {}, {}
    for metric in ("max_passband_il_db", "passband_il_variation_db", "min_passband_rl_db", "min_stopband_attenuation_db", "area_m2", "length_m"):
        a, b = _prediction(first, metric), _prediction(second, metric)
        if a is None or b is None:
            continue
        delta = b-a
        deltas[metric] = delta
        improvement = delta if metric in ("min_passband_rl_db", "min_stopband_attenuation_db") else -delta
        effects[metric] = "improved" if improvement > 0 else "worsened" if improvement < 0 else "unchanged"
    return {"from": _reference(first), "to": _reference(second), "delta": deltas, "effects": effects}


def tradeoffs(requirement: FilterRequirement, candidates: list[dict]) -> dict:
    """Summarize actual circuit predictions, without synthesis or evaluation.

    Best IL is the minimum of candidate worst-passband IL; best RL/rejection
    are maxima of candidate minima. Independent extrema may belong to different
    designs. A miss by every enumerated untuned seed is not a proof that tuning
    cannot meet the target. Hard-rejected candidates never establish RF bounds.
    Matched order/topology comparisons retain observed deltas, not an assumed
    monotonic loss/rejection/size law. Input rows are neither mutated nor ranked.
    """
    optimize._requirement(requirement)
    if not isinstance(candidates, list) or any(not isinstance(row, Mapping) for row in candidates):
        raise ContractError("candidates must be a list of candidate mappings")
    rows = [row for row in candidates if not row.get("rejected") and row.get("status") != "rejected"
            and isinstance(row.get("predicted"), Mapping) and row["predicted"].get("fidelity") == "circuit"
            and _prediction(row, "max_passband_il_db") is not None
            and _prediction(row, "min_passband_rl_db") is not None]

    def target(metric, requested, direction, *, observations=None, passing=None, constrained=None):
        values = [(row, _prediction(row, metric)) for row in rows] if observations is None else observations
        values = [(row, value) for row, value in values if value is not None]
        best = (min(values, key=lambda item: item[1]) if direction == "<=" else
                max(values, key=lambda item: item[1])) if values else None
        constrained = requested is not None if constrained is None else constrained
        if passing is None:
            passing = [row for row, value in values if requested is not None and
                       (value <= requested if direction == "<=" else value >= requested)]
        assessment = ("unspecified" if not constrained else "no_predictions" if not values else
                      "met_by_at_least_one" if passing else "unmet_by_all_predictions")
        return {"requested": requested, "comparison": direction,
                "best_predicted": None if best is None else best[1],
                "best_candidate": None if best is None else _reference(best[0]),
                "predicted_candidate_count": len(values),
                "meeting_candidate_count": len(passing) if constrained and values else None,
                "no_candidate_meets": not bool(passing) if constrained and values else None,
                "assessment": assessment}

    targets = {
        "max_passband_il_db": target("max_passband_il_db", requirement.max_insertion_loss_db, "<="),
        "passband_il_variation_db": target("passband_il_variation_db", optimize._physical_ripple_limit(requirement), "<="),
        "min_passband_rl_db": target("min_passband_rl_db", requirement.min_return_loss_db, ">="),
    }
    ripple = optimize._physical_ripple_limit(requirement)
    targets["passband_il_variation_db"].update(enforced=ripple is not None, synthesis_input_db=requirement.ripple_db,
                                              provenance="default" if ripple is None else "explicit_or_unmarked")
    for metric, limit in (("group_delay_variation_s", requirement.group_delay_variation_max_s),
                          ("area_m2", requirement.max_area_m2), ("length_m", requirement.max_length_m)):
        if limit is not None:
            targets[metric] = target(metric, limit, "<=")
    stopbands, rejection_passing, rejection_values = [], [], []
    for band in requirement.stopbands:
        observed = []
        for row in rows:
            evidence = next((b for b in row["predicted"].get("stopbands", ()) if
                             (b.get("f_low_hz"), b.get("f_high_hz")) == (band.f_low_hz, band.f_high_hz)), None)
            if evidence is None:
                continue
            value = _prediction({"predicted": evidence}, "min_attenuation_db")
            if value is not None:
                observed.append((row, value))
        report = target("min_attenuation_db", band.min_attenuation_db, ">=", observations=observed)
        stopbands.append({"f_low_hz": band.f_low_hz, "f_high_hz": band.f_high_hz, **report})
    for row in rows:
        observed = []
        for report in stopbands:
            evidence = next((b for b in row["predicted"].get("stopbands", ()) if
                             (b.get("f_low_hz"), b.get("f_high_hz")) == (report["f_low_hz"], report["f_high_hz"])), None)
            value = None if evidence is None else _prediction({"predicted": evidence}, "min_attenuation_db")
            if value is None:
                break
            observed.append(value)
        if observed and len(observed) == len(stopbands):
            rejection_values.append((row, min(observed)))
            if all(value >= band.min_attenuation_db for value, band in zip(observed, requirement.stopbands)):
                rejection_passing.append(row)
    attenuations = {band.min_attenuation_db for band in requirement.stopbands}
    targets["min_stopband_attenuation_db"] = target(
        "min_stopband_attenuation_db", next(iter(attenuations)) if len(attenuations) == 1 else None, ">=",
        observations=rejection_values, passing=rejection_passing, constrained=bool(stopbands))
    targets["min_stopband_attenuation_db"]["requested_by_band"] = [
        {"f_low_hz": b.f_low_hz, "f_high_hz": b.f_high_hz, "min_attenuation_db": b.min_attenuation_db}
        for b in requirement.stopbands]
    unmet = [name for name, report in targets.items() if report["no_candidate_meets"] is True]
    unassessed = [name for name, report in targets.items() if report["assessment"] == "no_predictions"]
    for i, report in enumerate(stopbands):
        if report["no_candidate_meets"] is True:
            unmet.append(f"stopbands[{i}]")
        elif report["assessment"] == "no_predictions":
            unassessed.append(f"stopbands[{i}]")

    order_pairs, topology_pairs = [], []
    for first, second in combinations(rows, 2):
        if first.get("prototype") != second.get("prototype"):
            continue
        a, b = first.get("order"), second.get("order")
        if first.get("topology") == second.get("topology") and isinstance(a, int) and isinstance(b, int) and a != b:
            order_pairs.append(_comparison(first, second) if a < b else _comparison(second, first))
        elif a == b and first.get("topology") != second.get("topology"):
            topology_pairs.append(_comparison(first, second))
    knobs = [
        {"knob": "order", "trades": ["max_passband_il_db", "passband_il_variation_db", "min_stopband_attenuation_db", "area_m2"],
         "status": "compared" if order_pairs else "not_compared", "comparisons": order_pairs,
         "message": "Compare order against predicted loss, rejection and footprint at fixed topology/prototype; observed deltas need not be monotonic."},
        {"knob": "topology", "trades": ["area_m2", "length_m", "max_passband_il_db", "passband_il_variation_db", "min_stopband_attenuation_db"],
         "status": "compared" if topology_pairs else "not_compared", "comparisons": topology_pairs,
         "message": "Compare topology against footprint and RF predictions at fixed prototype/order; unavailable matched pairs establish no numerical trend."},
    ]
    messages = []
    for name, report in targets.items():
        unit = {"group_delay_variation_s": "s", "area_m2": "m^2", "length_m": "m"}.get(name, "dB")
        report["unit"] = unit
        if report["assessment"] == "no_predictions":
            messages.append(f"{name}: no evaluable circuit predictions; requested target is unassessed.")
        elif report["requested"] is not None:
            verdict = "no candidate meets this target" if report["no_candidate_meets"] else "at least one candidate meets this target"
            messages.append(f"{name}: best across enumerated untuned circuit seeds {report['best_predicted']:.6g} {unit}; "
                            f"requested {report['comparison']} {report['requested']:g} {unit}; {verdict}.")
        elif report["assessment"] == "unspecified" and report["best_predicted"] is not None:
            messages.append(f"{name}: best across enumerated untuned circuit seeds {report['best_predicted']:.6g} {unit}; target unspecified.")
    if stopbands and len(attenuations) != 1:
        messages.append("Stopband attenuation targets differ; use the per-band comparisons and joint stopband count, not a single threshold.")
    if ripple is None:
        messages.append(f"Default ripple {requirement.ripple_db:g} dB is a synthesis input only; physical passband-variation acceptance is not enforced.")
    def meets(row):
        if requirement.max_insertion_loss_db is not None and _prediction(row, "max_passband_il_db") > requirement.max_insertion_loss_db:
            return False
        if _prediction(row, "min_passband_rl_db") < requirement.min_return_loss_db:
            return False
        if requirement.stopbands and not any(row is other for other in rejection_passing):
            return False
        for metric, limit in (("passband_il_variation_db", ripple),
                              ("group_delay_variation_s", requirement.group_delay_variation_max_s),
                              ("area_m2", requirement.max_area_m2), ("length_m", requirement.max_length_m)):
            value = _prediction(row, metric)
            if limit is not None and (value is None or value > limit):
                return False
        return True
    meets_all = any(meets(row) for row in rows)
    return {"fidelity": "circuit", "scope": "enumerated_untuned_seeds", "candidate_count": len(candidates),
            "predicted_candidate_count": len(rows),
            "rejected_candidate_count": sum(bool(row.get("rejected")) or row.get("status") == "rejected" for row in candidates),
            "status": "no_evaluable_candidates" if not rows else "meets_mask_predicted" if meets_all else "needs_tuning",
            "targets": targets, "stopbands": stopbands, "unmet_targets": unmet, "unassessed_targets": unassessed,
            "any_candidate_meets_all_targets": meets_all if rows else None,
            "knob_tradeoffs": knobs, "messages": messages,
            "limitations": ["Independent metric extrema may belong to different candidate designs.",
                            "Untuned circuit predictions are not optimized bounds, full-wave verification or proof of physical infeasibility."]}


def summarize(requirement: FilterRequirement) -> dict:
    """Return ranked candidates and their tradeoffs from one planning pass.

    ``candidates(requirement)`` retains its list return for L6 compatibility.
    Services wanting the additive top-level summary can explicitly use this API.
    """
    rows = candidates(requirement)
    return {"candidates": rows, "tradeoffs": tradeoffs(requirement, rows)}
