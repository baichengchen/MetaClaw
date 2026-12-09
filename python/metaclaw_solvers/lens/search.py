"""Bounded GA and local-model ADO proposals around the authoritative evaluator."""
from __future__ import annotations

from copy import deepcopy
import math
import re
import time
from urllib.parse import urlsplit

import numpy as np
from metaclaw_core.lens_contract import FAMILY_CELL_VARIABLE, MINIMIZED_METRICS, OBJECTIVE_METRICS, validate_scene
from metaclaw_core.ado.ollama import ModelIntervention, OllamaClient
from .analytical import compile_candidate, evaluate, goal_points, uniform_control
from .lattice_ado import CompassPolicy, CompassRestartPolicy, LatticePlanner

# Model replies that are rejected and fed back in ado_lattice mode; any other
# intervention (unavailable, time budget, changed model) still ends the search.
LATTICE_REJECTED_OUTPUT = {"MODEL_OUTPUT_INVALID", "MODEL_OUTPUT_INCOMPLETE"}

VARIABLE = re.compile(r"candidate\.lenses\.\d+\.(?:thickness_m\.\d+|phase_rad\.\d+|mask\.\d+|infill_fraction\.\d+|state_index\.\d+|transform\.(?:position_m|rotation_deg)\.[012])\Z|lenses\.\d+\.transform\.(?:position_m|rotation_deg)\.[012]\Z|(?:tx|rx)\.(?:pitch_m\.[01]|transform\.(?:position_m|rotation_deg)\.[012])\Z|beams\.\d+\.(?:tx|rx)\.weights\.\d+\.[01]\Z")
CELL_VARIABLE = re.compile(r"candidate\.lenses\.(\d+)\.(thickness_m|phase_rad|mask|infill_fraction|state_index)\.(\d+)\Z")
INTEGER_CELL_VARIABLES = {"mask", "state_index"}
METRICS = set(OBJECTIVE_METRICS)
MINIMIZE = set(MINIMIZED_METRICS)


def _get(root, path):
    for key in path.split("."):
        root = root[int(key)] if isinstance(root, list) else root[key]
    return root


def _set(root, path, value):
    keys = path.split(".")
    parent = _get(root, ".".join(keys[:-1]))
    if isinstance(parent, list):
        parent[int(keys[-1])] = value
    else:
        parent[keys[-1]] = value


def variables(scene, initial):
    result, paths = [], set()
    for entry in scene["optimization"].get("variables", []):
        if not isinstance(entry, dict) or set(entry) - {"path", "lower", "upper", "step", "locked"}:
            raise ValueError("Optimization variables need path, lower, upper, step and optional locked.")
        path = entry.get("path", "")
        if not isinstance(path, str) or not VARIABLE.fullmatch(path) or path in paths:
            raise ValueError("Only unique supported physical geometry, pose and explicit weight variables may be optimized.")
        paths.add(path)
        cell = CELL_VARIABLE.fullmatch(path)
        if cell:
            index, key = int(cell.group(1)), cell.group(2)
            if index >= len(initial["lenses"]):
                raise ValueError(f"Variable {path} refers to a lens the candidate does not contain.")
            family = initial["lenses"][index]["family"]
            expected = FAMILY_CELL_VARIABLE[family]
            if key != expected:
                raise ValueError(f"A {family} lens realizes its cells through {expected}; {key} is not a physical variable of that family "
                                 "(ideal phase sheets edit phase_rad, dielectric thickness edits thickness_m, zone plates edit mask, "
                                 "GRIN edits infill_fraction, transmitarrays edit state_index).")
        lo, hi, step = (entry.get(k) for k in ("lower", "upper", "step"))
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (lo, hi, step)) or not lo < hi or step <= 0:
            raise ValueError("Every variable requires finite increasing bounds and a positive fabrication step.")
        base = initial if path.startswith("candidate.") else scene
        actual = _get(base, path.removeprefix("candidate."))
        if type(actual) not in (int, float) or not lo <= actual <= hi:
            raise ValueError(f"Initial value of {path} is outside its explicit bounds.")
        if not entry.get("locked", False):
            result.append(dict(entry, initial=float(actual)))
    if len(result) > 256:
        raise ValueError("At most 256 physical variables may be optimized in one bounded search.")
    return result


def _objectives(scene):
    objectives = scene["optimization"].get("objectives", [])
    if not objectives:
        raise ValueError("At least one explicit optimization objective is required.")
    for obj in objectives:
        if not isinstance(obj, dict) or set(obj)-{"metric", "weight", "target", "sense", "scale"}:
            raise ValueError("Objectives use metric, weight, optional target, sense and scale.")
        if obj.get("metric") not in METRICS:
            raise ValueError(f"Unsupported objective {obj.get('metric')}: absolute efficiency/gain/power requires calibrated accounting.")
        for key in ("weight", "scale"):
            value = obj.get(key, 1.0)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Objective weights and scales must be finite and positive.")
        if obj.get("sense", "minimize" if obj["metric"] in MINIMIZE else "maximize") not in {"maximize", "minimize"}:
            raise ValueError("Objective sense must be maximize or minimize.")
        if "target" in obj and (type(obj["target"]) not in (int, float) or not math.isfinite(obj["target"])):
            raise ValueError("Objective target must be finite.")
    return objectives


def _metric(result, name, aggregation, minimize=False):
    if name in result["metrics"] and not all(name in r["metrics"] for r in result["records"]):
        return float(result["metrics"][name])
    values = [float(r["metrics"][name]) for r in result["records"]]
    if aggregation == "worst_case":
        return float(max(values) if minimize else min(values))
    weights = [next(b["weight"] for b in result["scene"]["beams"] if b["id"] == r["beam_id"]) for r in result["records"]]
    return float(np.average(values, weights=weights))


def _score(result, objectives, scales, aggregation):
    score, targets = 0., []
    for obj in objectives:
        minimize = obj.get("sense", "minimize" if obj["metric"] in MINIMIZE else "maximize") == "minimize"
        value = _metric(result, obj["metric"], aggregation, minimize)
        score += (-1 if minimize else 1)*value/obj.get("scale", scales[obj["metric"]])*obj.get("weight", 1)
        if "target" in obj:
            targets.append(value <= obj["target"] if minimize else value >= obj["target"])
    return score, bool(targets) and all(targets)


def _candidate(scene, initial, specs, vector, index):
    draft = deepcopy(scene)
    for v, value in zip(specs, vector):
        if not v["path"].startswith("candidate."):
            _set(draft, v["path"], float(value))
    if draft["shared_aperture"]:
        # A shared aperture has one physical geometry; either side edit updates it.
        changed_rx = any(v["path"].startswith("rx.") for v in specs)
        draft["tx" if changed_rx else "rx"] = deepcopy(draft["rx" if changed_rx else "tx"])
    # The physical lens stays fixed unless an explicit variable edits it.
    compiled = deepcopy(initial)
    for v, value in zip(specs, vector):
        if v["path"].startswith("lenses."):
            _set(compiled, v["path"], float(value))
    for v, value in zip(specs, vector):
        if v["path"].startswith("candidate."):
            cell = CELL_VARIABLE.fullmatch(v["path"])
            # Binary masks and state indices are integer lattices; every other
            # variable is a quantized physical length, angle or weight.
            realized = int(round(value)) if cell and cell.group(2) in INTEGER_CELL_VARIABLES else float(value)
            _set(compiled, v["path"].removeprefix("candidate."), realized)
    compiled["id"] = f"lens-search-{scene['optimization']['seed']}-{index:06d}"
    compiled["optimized_variables"] = [v["path"] for v in specs]
    compiled["locked_variables"] = [v["path"] for v in scene["optimization"].get("variables", []) if v.get("locked")]
    return draft, compile_candidate(draft, compiled)


def optimize(spec, *, fidelity="analytical", mode="ga", model_selection=None, progress=None, cancelled=None, advisor=None,
             checkpoint=None, stop_reason=None):
    scene = validate_scene(spec)
    scene = deepcopy(scene)
    opt = scene["optimization"]
    initial = compile_candidate(scene)
    bounds = variables(scene, initial)
    objectives = _objectives(scene)
    if fidelity != "analytical" and any(o["metric"] == "local_slab_transmission_fraction" for o in objectives):
        raise ValueError("Local slab transmission is an analytical diagnostic, not solved PNGF transmission efficiency.")
    if not bounds:
        raise ValueError("Inverse design needs at least one unlocked, explicitly bounded physical variable.")
    if mode not in {"ga", "ado", "ado_lattice"}:
        raise ValueError("Search mode must be ga, ado or ado_lattice.")
    # ado_lattice: the model picks a registered operation and its settings;
    # compass, CMA-ES, GA or Sobol pick every value and never relaunch a known point.
    planner = LatticePlanner(bounds, seed=opt["seed"]) if mode == "ado_lattice" else None
    if mode == "ado_lattice" and advisor is None and not model_selection:
        # Default: deterministic multi-start compass from the physics seed; the model is optional.
        advisor = CompassRestartPolicy()
    if mode in {"ado", "ado_lattice"} and advisor is None:
        if not model_selection:
            raise ValueError("ADO requires the runtime's explicitly selected model endpoint.")
        advisor = OllamaClient(model_selection["base_url"])
    if opt["max_evaluations"] < (7 if fidelity == "hybrid" else 5):
        raise ValueError("Search budget must include three baselines, at least one proposal and fresh final evaluation (plus two physical validations for Hybrid).")
    start = time.monotonic()
    deadline = start + opt["max_seconds"]
    rng = np.random.default_rng(opt["seed"])
    trace, baselines, pool, physical_finalists = [], {}, [], []
    count, decisions, stopped, best, best_score = 0, 0, "evaluation_limit", None, -math.inf
    search_fidelity = "analytical" if fidelity == "hybrid" else fidelity
    scales = {}
    seen = set()
    measured_evaluations = []
    def cancelled_or_timeout():
        return bool(cancelled and cancelled()) or time.monotonic() >= deadline
    def interruption():
        reason = stop_reason() if stop_reason else ("timeout" if time.monotonic() >= deadline else "cancelled")
        if reason == "cancelled":
            raise InterruptedError("Search cancelled by user; retained checkpoint is incomplete")
        if reason == "timeout":
            raise TimeoutError("Search wall-time budget exhausted; retained checkpoint is incomplete")
        raise InterruptedError("Lens evaluation interrupted without a cancellation or timeout reason")
    def final_reserve_seconds():
        # Measured full evaluations provide a case-specific reserve. A physical
        # hybrid finalist may cost more than analytical candidates; that route
        # remains subject to the hard worker deadline and explicit failure.
        samples = [duration for kind, duration in measured_evaluations if kind not in {"no_lens", "uniform_control"}]
        if not samples:
            samples = [duration for _, duration in measured_evaluations]
        return max(samples, default=0.) * 1.25 + 2.
    def compute(candidate_scene, candidate, kind, vector=None, selected_fidelity=search_fidelity):
        nonlocal count, best, best_score
        if cancelled_or_timeout():
            interruption()
        count += 1
        evaluation_started = time.monotonic()
        try:
            value = evaluate(candidate_scene, candidate, selected_fidelity, cancelled=cancelled_or_timeout)
        except InterruptedError:
            if cancelled_or_timeout():
                interruption()
            raise
        measured_evaluations.append((kind, time.monotonic()-evaluation_started))
        for obj in objectives:
            scales.setdefault(obj["metric"], max(abs(_metric(value, obj["metric"], opt["aggregation"])), 1e-20))
        score, targets = _score(value, objectives, scales, opt["aggregation"])
        trace.append({"evaluation": count, "kind": kind, "candidate_id": value["candidate"]["id"],
                      "score": score, "metrics": value["metrics"], "targets_met": targets,
                      "fidelity": selected_fidelity, "values": vector, "elapsed_seconds": time.monotonic()-start})
        if kind not in {"no_lens", "uniform_control"} and value["constraints"]["feasible"] and score > best_score:
            best, best_score = value, score
        if checkpoint and best is not None:
            checkpoint(best, {"mode": mode, "seed": opt["seed"], "evaluations": count,
                              "trace": deepcopy(trace), "complete": False})
        if kind not in {"no_lens", "uniform_control"} and value["constraints"]["feasible"]:
            physical_finalists.append((score, deepcopy(value["scene"]), deepcopy(value["candidate"]), deepcopy(value["metrics"])))
            physical_finalists.sort(key=lambda item: item[0], reverse=True)
            del physical_finalists[3:]
        if progress:
            progress({"phase": "inverse_design", "evaluations": count, "maximum": opt["max_evaluations"],
                      "best_score": best_score if math.isfinite(best_score) else None, "search_mode": mode})
        return value, score
    try:
        no_lens = deepcopy(scene)
        no_lens.pop("initial_candidate", None)
        for b in no_lens["beams"]:
            points, weights = goal_points(scene, b)
            b["goal"].update(points_m=points.tolist(), weights=weights.tolist(), reference="world")
        no_lens["lenses"] = []
        value, _ = compute(no_lens, compile_candidate(no_lens), "no_lens")
        baselines["no_lens"] = {"candidate": value["candidate"], "metrics": value["metrics"], "fidelity": search_fidelity}
        uniform = uniform_control(initial)
        value, _ = compute(scene, uniform, "uniform_control")
        baselines["uniform_control"] = {"candidate": value["candidate"], "metrics": value["metrics"], "fidelity": search_fidelity}
        vector = [v["initial"] for v in bounds]
        value, score = compute(scene, initial, "analytical_initialization", vector)
        baselines["initialization"] = {"candidate": value["candidate"], "metrics": value["metrics"], "fidelity": search_fidelity}
        pool.append((score, vector))
        seen.add(tuple(vector))
        if planner:
            planner.observe(vector, score if value["constraints"]["feasible"] else None, value["candidate"]["id"])
        reserve = 3 if fidelity == "hybrid" else 1
        rejected = 0
        while count < opt["max_evaluations"]-reserve:
            if cancelled_or_timeout():
                interruption()
            if measured_evaluations and deadline-time.monotonic() <= (4 if fidelity == "hybrid" else 2)*final_reserve_seconds():
                stopped = "time_reserve_for_fresh_final"
                break
            if mode == "ado":
                remaining = deadline-time.monotonic()
                if remaining <= final_reserve_seconds():
                    stopped = "time_reserve_for_fresh_final"
                    break
                decisions += 1
                proposal_evidence = {"operation": "lens bounded physical variable proposal", "variables": bounds,
                              "best_values": max(pool, key=lambda p: p[0])[1], "best_metrics": best["metrics"],
                              "evaluated_vectors": [list(vector) for vector in sorted(seen)],
                              "required_change": "Propose one untested bounded fabrication-lattice vector. Do not repeat the best vector or any evaluated/rejected vector.",
                              "recent_rejections": [row for row in trace if row["kind"] in {"duplicate_proposal", "invalid_proposal", "rejected_physical_candidate"}][-3:],
                              "last_evaluations": [row for row in trace if "evaluation" in row][-3:],
                              "forbidden": "No score, normalization, materials, targets or budget edits"}
                proposal, receipt = advisor.propose(role="geometry", model=model_selection["model"],
                    evidence=proposal_evidence,
                    schema={"type": "object", "additionalProperties": False, "required": ["values"],
                            "properties": {"values": {"type": "array", "minItems": len(bounds), "maxItems": len(bounds), "items": {"type": "number"}}}},
                    master_seed=opt["seed"], decision_index=decisions,
                    timeout_seconds=max(.1, min(120., remaining-final_reserve_seconds())),
                    response_envelope="optional_yaml_fence")
                if not isinstance(proposal, dict) or set(proposal) != {"values"} or not isinstance(proposal["values"], list) or len(proposal["values"]) != len(bounds):
                    raise ValueError("ADO proposal does not match the closed physical-variable schema.")
                vector = proposal["values"]
                trace.append({"kind": "ado_proposal", "receipt": receipt, "feedback": deepcopy(proposal_evidence)})
                invalid = [b["path"] for v, b in zip(vector, bounds)
                           if type(v) not in (int, float) or not math.isfinite(v) or not b["lower"] <= v <= b["upper"]
                           or abs((v-b["lower"])/b["step"]-round((v-b["lower"])/b["step"])) > 1e-6]
                if invalid:
                    # Fail closed per proposal: never evaluated, snapped or replaced;
                    # the model sees the rejection and the shared allowance bounds retries.
                    trace.append({"kind": "invalid_proposal", "decision": decisions, "values": vector,
                                  "reason": f"Outside declared bounds or fabrication steps for {', '.join(invalid)}; "
                                            "not evaluated. Propose lower + k*step values within [lower, upper]."})
                    rejected += 1
                    if rejected > max(30, opt["max_evaluations"]*5):
                        stopped = "proposal_allowance_exhausted"
                        break
                    continue
            elif mode == "ado_lattice":
                vector = planner.next_vector()
                if vector is None:
                    remaining = deadline-time.monotonic()
                    if remaining <= final_reserve_seconds():
                        stopped = "time_reserve_for_fresh_final"
                        break
                    decisions += 1
                    schema = planner.schema()
                    plan_evidence = planner.evidence(
                        remaining_evaluations=opt["max_evaluations"]-reserve-count,
                        recent_rejections=[{k: row.get(k) for k in ("kind", "plan", "values", "reason")} for row in trace
                                           if row["kind"] in {"invalid_proposal", "rejected_physical_candidate"}][-3:],
                        last_evaluations=[{k: row[k] for k in ("evaluation", "values", "score")} for row in trace
                                          if "evaluation" in row and row.get("values") is not None][-3:],
                        rejected_plans=sum(row["kind"] == "invalid_proposal" for row in trace))
                    try:
                        proposal, receipt = advisor.propose(role="geometry", model=(model_selection or {}).get("model"),
                            evidence=plan_evidence, schema=schema, master_seed=opt["seed"], decision_index=decisions,
                            timeout_seconds=max(.1, min(120., remaining-final_reserve_seconds())),
                            prompt_profile="lattice_ops_v1", response_envelope="optional_yaml_fence")
                        trace.append({"kind": "ado_proposal", "receipt": receipt, "feedback": deepcopy(plan_evidence)})
                        reason = planner.accept(proposal)
                    except ModelIntervention as exc:
                        if exc.code not in LATTICE_REJECTED_OUTPUT:
                            raise
                        proposal, reason = None, f"{exc.code}: {exc}"
                    if reason is not None:
                        # Rejected before any evaluation; the reason returns to the model.
                        trace.append({"kind": "invalid_proposal", "decision": decisions, "plan": proposal, "reason": reason})
                        rejected += 1
                        if rejected > max(30, opt["max_evaluations"]*5):
                            stopped = "proposal_allowance_exhausted"
                            break
                    else:
                        trace.append({"kind": "lattice_plan", "decision": decisions, "plan": deepcopy(planner.plan)})
                    continue
                if tuple(vector) in seen:
                    raise RuntimeError("Lattice search relaunched an evaluated point; its cache is inconsistent.")
            else:
                parents =[pool[int(rng.integers(len(pool)))][1] for _ in range(2)]
                vector = []
                for i, b in enumerate(bounds):
                    value = parents[int(rng.integers(2))][i]
                    if rng.random() < max(1/len(bounds), .3):
                        if rng.random() < .5:
                            value = b["lower"] + int(rng.integers(0, int((b["upper"]-b["lower"])/b["step"])+1))*b["step"]
                        else:
                            delta = rng.normal(0, .18)*(b["upper"]-b["lower"])
                            value += math.copysign(max(abs(delta), b["step"]), delta)
                    steps = round((value-b["lower"])/b["step"])
                    vector.append(float(np.clip(b["lower"]+steps*b["step"], b["lower"], b["upper"])))
            identity = tuple(vector)
            if identity in seen:
                if mode == "ado":
                    trace.append({"kind": "duplicate_proposal", "decision": decisions, "values": vector,
                                  "reason": "Already evaluated or rejected; propose a different feasible physical vector"})
                rejected += 1
                if rejected > max(30, opt["max_evaluations"]*5):
                    stopped = "design_space_exhausted"
                    break
                continue
            seen.add(identity)
            try:
                candidate_scene, candidate = _candidate(scene, initial, bounds, vector, count+1)
                value, score = compute(candidate_scene, candidate, "proposal", vector)
                pool.append((score, vector))
                pool.sort(key=lambda x: x[0], reverse=True)
                del pool[8:]
                if planner:
                    planner.observe(vector, score if value["constraints"]["feasible"] else None, value["candidate"]["id"])
            except ValueError as exc:
                if planner:
                    planner.observe(vector, None, "rejected_physical_candidate")
                trace.append({"kind": "rejected_physical_candidate", "reason": str(exc), "values": vector})
                rejected += 1
                if rejected > max(30, opt["max_evaluations"]*5):
                    stopped = "no_further_feasible_candidates"
                    break
    except InterruptedError:
        interruption()
    except TimeoutError:
        raise
    except Exception as exc:
        if best is None:
            raise
        stopped = "model_or_solver_failure"
        trace.append({"kind": "search_failure", "error": str(exc)})
    if cancelled_or_timeout():
        interruption()
    if best is None:
        raise RuntimeError("Budget expired before any feasible physical candidate was evaluated.")
    if fidelity == "hybrid":
        # Re-rank distinct actual physical candidates. No successful preview substitute.
        qualified = []
        for _, finalist_scene, finalist, analytical_metrics in physical_finalists[:2]:
            if cancelled_or_timeout():
                interruption()
            if deadline-time.monotonic() <= final_reserve_seconds():
                raise TimeoutError("Insufficient time for hybrid validation and fresh final evaluation; checkpoint retained")
            physical_started = time.monotonic()
            try:
                physical = evaluate(finalist_scene, finalist, "pngf", cancelled=cancelled_or_timeout)
            except InterruptedError:
                if cancelled_or_timeout():
                    interruption()
                raise
            measured_evaluations.append(("physical_validation", time.monotonic()-physical_started))
            count += 1
            physical["analytical_metrics"] = analytical_metrics
            physical["fidelity"] = "hybrid"
            score, _ = _score(physical, objectives, scales, opt["aggregation"])
            qualified.append((score, physical))
            trace.append({"kind": "physical_final_validation", "candidate_id": finalist["id"], "metrics": physical["metrics"],
                          "analytical_metrics": analytical_metrics, "score": score, "evaluation": count})
        if len(qualified) < 2:
            raise RuntimeError("Hybrid needs two distinct feasible physical finalists within the budget; no validated search claimed.")
        best = max(qualified, key=lambda item: item[0])[1]
    # Re-evaluate retained best rather than returning its earlier result object.
    # PNGF reuses compatible physical/background/observation operators but must
    # freshly factor and solve the source basis, avoiding solved-result reuse.
    prior_best = best
    if cancelled_or_timeout():
        interruption()
    if count >= opt["max_evaluations"]:
        raise RuntimeError("Evaluation allowance exhausted before required fresh final evaluation; retained checkpoint is incomplete")
    if deadline-time.monotonic() <= final_reserve_seconds():
        raise TimeoutError("Insufficient time for required fresh final evaluation; retained checkpoint is incomplete")
    count += 1
    try:
        best = evaluate(prior_best["scene"], prior_best["candidate"], "pngf" if fidelity == "hybrid" else fidelity,
                        cancelled=cancelled_or_timeout, fresh_evaluation=True)
    except InterruptedError:
        if cancelled_or_timeout():
            interruption()
        raise
    if fidelity == "hybrid":
        best["analytical_metrics"] = prior_best["analytical_metrics"]
        best["fidelity"] = "hybrid"
    relative_changes = []
    for before, after in zip(prior_best["records"], best["records"]):
        for name in ("tx_bare", "tx_lens", "rx_bare", "rx_lens"):
            old = np.asarray(before["fields"][name]["real"])+1j*np.asarray(before["fields"][name]["imag"])
            new = np.asarray(after["fields"][name]["real"])+1j*np.asarray(after["fields"][name]["imag"])
            relative_changes.append(float(np.linalg.norm(new-old)/max(np.linalg.norm(old), 1e-30)))
    maximum_change = max(relative_changes, default=0.)
    if not math.isfinite(maximum_change) or maximum_change > 1e-10:
        raise RuntimeError("Fresh final complex fields failed the fixed 1e-10 relative repeatability tolerance")
    final_score, _ = _score(best, objectives, scales, opt["aggregation"])
    final_receipt = {"performed": True, "candidate_id": best["candidate_id"],
                     "previous_evaluation_id": prior_best["run_id"], "fresh_evaluation_id": best["run_id"],
                     "candidate_result_cache_used": False, "fresh_pngf_source_solve": fidelity in ("pngf", "hybrid"),
                     "maximum_relative_complex_field_change": maximum_change,
                     "relative_repeatability_tolerance": 1e-10}
    trace.append({"kind": "fresh_final_evaluation", "evaluation": count, "candidate_id": best["candidate_id"],
                  "score": final_score, "metrics": best["metrics"], "fidelity": fidelity,
                  "receipt": final_receipt, "elapsed_seconds": time.monotonic()-start})
    _, targets_met = _score(best, objectives, scales, opt["aggregation"])
    summary = best.get("target_summary") or {"overall": "unspecified", "declared_targets": 0, "met": 0, "not_met": 0}
    best["evaluated_scene"] = deepcopy(best["scene"])
    best["source_scene"] = deepcopy(scene)
    best["baselines"] = baselines
    best["search"] = {"mode": mode, "seed": opt["seed"], "evaluations": count, "model_decisions": decisions, "stop_reason": stopped,
                      "elapsed_seconds": time.monotonic()-start, "targets_met": targets_met,
                      # Gate C: met only when every declared numeric target is met; no
                      # declared target means unspecified, which is never a pass.
                      "target_status": summary["overall"], "target_summary": summary,
                      "trace": trace, "optimized_variables": bounds,
                      "fresh_final_evaluation": final_receipt,
                      "claim": "Completed search is separate from satisfied targets; no unmeasured ADO improvement claim."}
    if planner:
        best["search"]["lattice_plans"] = planner.finish()
    if isinstance(advisor, (CompassPolicy, CompassRestartPolicy)):
        best["search"]["policy"] = advisor.kind
    elif mode in {"ado", "ado_lattice"}:
        selected = model_selection or {}
        address = urlsplit(selected.get("base_url", ""))
        host = address.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        origin = f"{address.scheme}://{host}" + (f":{address.port}" if address.port else "")
        best["search"]["model_selection"] = {
            "provider": selected.get("provider", "ollama"), "preset_id": selected.get("preset_id"),
            "model": selected.get("model"), "endpoint_origin": origin,
            "selection_source": "existing configured runtime model; no fallback or settings mutation"}
    return best
