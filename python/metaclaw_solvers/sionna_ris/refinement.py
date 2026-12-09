"""Numerical refinement protocol for coverage results (grid step, reflection depth).

The protocol is declared and written before any job runs: matched request pairs
that differ in exactly one refinement parameter, fixed controls, predeclared
metric definitions and tolerances. ``compare`` evaluates two admitted results
against those definitions; ``run`` submits the pairs through an injected client
(the runtime's coverage route) within a declared job budget. Nothing here
estimates coverage or fills a missing native result; an unavailable metric stays
``None`` and the pair verdict becomes ``unavailable``.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import math
import time

from metaclaw_core.yaml_io import write_yaml

from .scene import DEFAULT_REFLECTION_DEPTH, REFLECTION_DEPTHS, request_contract

PROTOCOL_SCHEMA = "metaclaw.ris-refinement-protocol/1"
REPORT_SCHEMA = "metaclaw.ris-refinement-report/1"
CONTROL_FIELDS = ("scenePreset", "frequencyHz", "risPlacement", "phaseDesign", "angleLimitDeg", "baselineModel", "maxCandidates")
REFINABLE = {"gridStepM": {"house_reference": (1., .5), "city_reference": (20., 10.)},
             "maxReflectionDepth": {"house_reference": REFLECTION_DEPTHS, "city_reference": REFLECTION_DEPTHS}}
METRICS = {
    "targetBaselineDbm": "baseline.receivedPowerDbm[targetReceiverIndex]; the no-RIS control at the declared UE",
    "targetBestDbm": "best.receivedPowerDbm[targetReceiverIndex]; the retained winner (the no-RIS control may win)",
    "targetImprovementDb": "result.improvementDb; null when either side has no resolved path",
    "zoneReachableMeanDbm": "best.zoneStatistics.(targetZone|bathroom).meanReachablePowerDbm; reachable samples only",
    "zoneReachableCount": "best.zoneStatistics.(targetZone|bathroom).reachableSampleCount",
    "fullGridReachableMeanDbm": "best.zoneStatistics.fullGrid.meanReachablePowerDbm; reachable samples only",
    "fullGridReachableCount": "best.zoneStatistics.fullGrid.reachableSampleCount",
    "fullGridWeakDecileMeanDbm": "best.zoneStatistics.fullGrid.weakDecileMeanDbm; null unless every sample has a path",
    "commonReceiverMeanAbsDifferenceDb": "mean |P_refined - P_reference| of best.receivedPowerDbm over receivers at identical positions (within 1e-9 m) reachable in both results",
    "commonReceiverMaxAbsDifferenceDb": "max |P_refined - P_reference| over the same common reachable receivers",
    "commonReceiverCount": "number of receivers at identical positions in both results",
}
DEFAULT_TOLERANCES = {"targetDb": .5, "zoneMeanDb": .5, "gridMeanDb": .5, "commonMeanAbsDb": .5}
DEFAULT_BUDGET = {"maxJobs": 8, "maxSecondsPerJob": 360, "maxTotalSeconds": 1800}


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _validate_limits(budget, tolerances):
    if not isinstance(budget, dict) or set(budget) != set(DEFAULT_BUDGET):
        raise ValueError("Refinement budget must declare maxJobs, maxSecondsPerJob and maxTotalSeconds")
    if type(budget["maxJobs"]) is not int or budget["maxJobs"] <= 0:
        raise ValueError("Refinement maxJobs must be a positive integer")
    for name in ("maxSecondsPerJob", "maxTotalSeconds"):
        value = budget[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Refinement {name} must be positive and finite")
    if not isinstance(tolerances, dict) or set(tolerances) != set(DEFAULT_TOLERANCES):
        raise ValueError("Refinement tolerances must declare every comparison metric")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in tolerances.values()):
        raise ValueError("Refinement tolerances must be finite and nonnegative")


def protocol(base_request, *, parameters=("gridStepM", "maxReflectionDepth"), refined_values=None,
             tolerances=None, budget=None, solver_id="sionna"):
    """Declare matched pairs; the reference is the base request, the refined copy changes one field."""
    reference = request_contract(base_request)
    preset = reference["scenePreset"]
    if preset not in REFINABLE["gridStepM"]:
        raise ValueError("Refinement protocol supports house_reference and city_reference")
    refined_values = refined_values or {}
    budget = dict(DEFAULT_BUDGET if budget is None else budget)
    tolerances = dict(DEFAULT_TOLERANCES if tolerances is None else tolerances)
    _validate_limits(budget, tolerances)
    pairs = []
    for parameter in parameters:
        if parameter not in REFINABLE:
            raise ValueError("Unsupported refinement parameter: " + str(parameter))
        admissible = REFINABLE[parameter][preset]
        current = reference.get(parameter, DEFAULT_REFLECTION_DEPTH if parameter == "maxReflectionDepth" else reference["gridStepM"])
        candidates = refined_values.get(parameter)
        if candidates is None:
            candidates = [value for value in admissible if value != current]
            if parameter == "gridStepM":
                candidates = [min(candidates)] if candidates else []
        for value in candidates:
            if value not in admissible or value == current:
                raise ValueError(f"Refined {parameter} value {value!r} is not an admissible change for {preset}")
            refined = request_contract({**reference, parameter: value})
            pairs.append({"id": f"{parameter}-{current!s}-to-{value!s}", "parameter": parameter,
                          "referenceValue": current, "refinedValue": value,
                          "reference": reference, "refined": refined})
    return {
        "schema": PROTOCOL_SCHEMA, "declaredAt": _timestamp(), "solverId": solver_id, "scenePreset": preset,
        "controls": {name: reference.get(name) for name in CONTROL_FIELDS},
        "metrics": dict(METRICS), "tolerances": tolerances,
        "budget": budget, "pairs": pairs,
        "verdictRule": "within: every available tolerance metric inside its bound; outside: any available metric beyond its bound; unavailable: a tolerance metric is null in either result",
        "provenance": "software protocol; a verdict is a numerical refinement comparison of two admitted native results, not measured-scene or device validation",
    }


def write_protocol(path, declared):
    if declared.get("schema") != PROTOCOL_SCHEMA:
        raise ValueError("Only a declared refinement protocol is written")
    write_yaml(path, declared)
    return path


def _zone(record):
    stats = record.get("zoneStatistics", {})
    return stats.get("targetZone") or stats.get("bathroom") or {}


def _target_power(result, key):
    record = result[key]
    return record["receivedPowerDbm"][result["scene"]["targetReceiverIndex"]]


def _matches(reference_request, refined_request, pair):
    for name in CONTROL_FIELDS:
        if reference_request.get(name) != refined_request.get(name):
            raise ValueError("Refinement pair changes a control field: " + name)
    varied = {k for k in set(reference_request) | set(refined_request) if reference_request.get(k) != refined_request.get(k)}
    if varied != {pair["parameter"]}:
        raise ValueError(f"Refinement pair must differ only in {pair['parameter']}, found {sorted(varied)}")


def compare(reference, refined, declared, pair=None):
    """Evaluate predeclared metrics for two admitted results of one protocol pair."""
    if declared.get("schema") != PROTOCOL_SCHEMA:
        raise ValueError("A declared protocol is required")
    _validate_limits(declared.get("budget"), declared.get("tolerances"))
    for result in (reference, refined):
        if result.get("status") != "completed" or "scene" not in result or "baseline" not in result or "best" not in result:
            raise ValueError("Refinement comparison requires two completed results")
        if result["scene"].get("scenePreset") != declared["scenePreset"]:
            raise ValueError("Result scene differs from the protocol scene")
    if pair is None:
        pair = next((p for p in declared["pairs"] if p["reference"] == reference["request"] and p["refined"] == refined["request"]), None)
        if pair is None:
            raise ValueError("Results do not match any declared protocol pair")
    _matches(reference["request"], refined["request"], pair)
    if pair not in declared["pairs"] or pair["reference"] != reference["request"] or pair["refined"] != refined["request"]:
        raise ValueError("Results must match the exact predeclared pair requests")

    def metrics(result):
        best, base = result["best"], result["baseline"]
        zone, grid = _zone(best), best["zoneStatistics"]["fullGrid"]
        return {"targetBaselineDbm": _target_power(result, "baseline"), "targetBestDbm": _target_power(result, "best"),
                "targetImprovementDb": result.get("improvementDb"), "zoneReachableMeanDbm": zone.get("meanReachablePowerDbm"),
                "zoneReachableCount": zone.get("reachableSampleCount"), "fullGridReachableMeanDbm": grid.get("meanReachablePowerDbm"),
                "fullGridReachableCount": grid.get("reachableSampleCount"), "fullGridWeakDecileMeanDbm": grid.get("weakDecileMeanDbm")}

    a, b = metrics(reference), metrics(refined)
    positions = {tuple(round(v, 9) for v in p): i for i, p in enumerate(reference["scene"]["receiversM"])}
    differences = []
    common = 0
    for j, point in enumerate(refined["scene"]["receiversM"]):
        i = positions.get(tuple(round(v, 9) for v in point))
        if i is None:
            continue
        common += 1
        x, y = reference["best"]["receivedPowerDbm"][i], refined["best"]["receivedPowerDbm"][j]
        if x is not None and y is not None:
            differences.append(abs(y - x))
    table = {}
    for name in a:
        x, y = a[name], b[name]
        table[name] = {"reference": x, "refined": y, "differenceDb": (y - x) if x is not None and y is not None else None}
    table["commonReceiverCount"] = {"reference": common, "refined": common, "differenceDb": None}
    table["commonReceiverMeanAbsDifferenceDb"] = {"reference": None, "refined": None, "differenceDb": sum(differences) / len(differences) if differences else None}
    table["commonReceiverMaxAbsDifferenceDb"] = {"reference": None, "refined": None, "differenceDb": max(differences) if differences else None}
    tolerances = declared["tolerances"]
    checks = {"targetDb": ("targetBestDbm", tolerances["targetDb"]), "zoneMeanDb": ("zoneReachableMeanDbm", tolerances["zoneMeanDb"]),
              "gridMeanDb": ("fullGridReachableMeanDbm", tolerances["gridMeanDb"]), "commonMeanAbsDb": ("commonReceiverMeanAbsDifferenceDb", tolerances["commonMeanAbsDb"])}
    within = {}
    for name, (metric, bound) in checks.items():
        value = table[metric]["differenceDb"]
        within[name] = None if value is None else abs(value) <= bound
    verdict = "unavailable" if any(v is None for v in within.values()) else ("within" if all(within.values()) else "outside")
    return {"schema": REPORT_SCHEMA, "pairId": pair["id"], "parameter": pair["parameter"],
            "referenceValue": pair["referenceValue"], "refinedValue": pair["refinedValue"],
            "referenceJobId": reference.get("jobId"), "refinedJobId": refined.get("jobId"),
            "metrics": table, "withinTolerance": within, "verdict": verdict,
            "meaning": "Agreement within tolerance across one refinement step is necessary but not sufficient for convergence; it is not measured-scene validation."}


def run(declared, client, *, sleep=time.sleep, clock=time.monotonic, poll_interval=1.5):
    """Execute declared pairs through ``client`` (submit/poll/result/cancel) inside the budget.

    Synchronous client calls must impose their own bounded transport timeouts:
    this function cannot interrupt a call, but refuses its response after the
    deadline. A terminal job is never cancelled merely because its reply is late.
    """
    if declared.get("schema") != PROTOCOL_SCHEMA:
        raise ValueError("A declared protocol is required")
    budget = declared["budget"]
    _validate_limits(budget, declared.get("tolerances"))
    if not callable(getattr(client, "cancel", None)):
        raise ValueError("Refinement client must support cancelling its submitted jobs")
    if type(poll_interval) not in (int, float) or not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("poll_interval must be positive and finite")
    started = clock()
    report = {"schema": REPORT_SCHEMA, "protocolDeclaredAt": declared["declaredAt"], "startedAt": _timestamp(),
              "solverId": declared["solverId"], "jobs": [], "comparisons": [], "status": "running", "errors": []}
    results = {}

    def execute(request):
        key = repr(sorted(request.items()))
        if key in results:
            return results[key]
        if len(report["jobs"]) >= budget["maxJobs"]:
            raise RuntimeError("Refinement job budget exhausted")
        if clock() - started >= budget["maxTotalSeconds"]:
            raise RuntimeError("Refinement wall budget exhausted")
        job_started = clock()
        job = client.submit(copy.deepcopy(request))
        entry = {"jobId": job["id"], "request": request, "submittedAt": _timestamp(), "status": job.get("status")}
        report["jobs"].append(entry)
        deadline = min(job_started + budget["maxSecondsPerJob"], started + budget["maxTotalSeconds"])

        def check_deadline():
            if clock() >= deadline:
                raise RuntimeError("Refinement job exceeded its declared budget: " + entry["jobId"])

        try:
            check_deadline()
            while job.get("status") in ("queued", "running"):
                remaining = deadline - clock()
                if remaining <= 0:
                    raise RuntimeError("Refinement job exceeded its declared budget: " + job["id"])
                sleep(min(poll_interval, remaining))
                if clock() >= deadline:
                    raise RuntimeError("Refinement job exceeded its declared budget: " + job["id"])
                job = client.poll(job["id"])
                entry["status"] = job.get("status")
                check_deadline()
        except Exception:
            # Only cancel the exact job this invocation submitted. A cancellation
            # request is retained as such unless the service confirms a terminal state.
            if job.get("status") in ("queued", "running"):
                entry["status"] = "cancel_requested"
                try:
                    cancelled = client.cancel(entry["jobId"])
                    entry["cancellation"] = cancelled
                    if isinstance(cancelled, dict) and cancelled.get("status") in ("cancelled", "completed", "failed"):
                        entry["status"] = cancelled["status"]
                except Exception as exc:  # noqa: BLE001 - retain cleanup failure separately
                    entry["cancellationError"] = str(exc)
            raise
        entry["status"] = job.get("status")
        entry["completedAt"] = _timestamp()
        if job.get("status") != "completed":
            raise RuntimeError(f"Refinement job {job['id']} ended {job.get('status')}: {job.get('error')}")
        result = client.result(job["id"])
        check_deadline()
        if result.get("request") != request:
            raise RuntimeError("Refinement result request differs from the submitted pair request")
        result = dict(result, jobId=job["id"])
        entry["totalSeconds"] = result.get("timing", {}).get("totalSeconds")
        results[key] = result
        return result

    for pair in declared["pairs"]:
        try:
            reference = execute(pair["reference"])
            refined = execute(pair["refined"])
            report["comparisons"].append(compare(reference, refined, declared, pair))
        except Exception as exc:  # noqa: BLE001 - recorded, never substituted
            report["errors"].append({"pairId": pair["id"], "error": str(exc)})
            break
    report["status"] = "completed" if not report["errors"] else "incomplete"
    report["finishedAt"] = _timestamp()
    report["verdicts"] = {c["pairId"]: c["verdict"] for c in report["comparisons"]}
    return report
