"""Stream every cell of a compact spherical cap using scalar Kirchhoff optics.

The scalar boundary field and local normal-incidence slab coefficient are
assumptions. Neither a small discrete sum residual nor 100 million cells makes
this a full-wave dielectric Maxwell solve. No dense geometry is materialized.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import math
import time
import uuid

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_core.ado.ollama import OllamaClient
from metaclaw_core.radome_contract import (
    C0, CANDIDATE_SCHEMA, COEFFICIENT_NAMES, RESULT_SCHEMA, validate_coefficients, validate_scene,
)
from .analytical import slab_transmission

LIMITATIONS = [
    "Scalar Kirchhoff surface correction with a prescribed local slab response; not a vector Maxwell solution or full-wave validation.",
    "Each logical fabrication cell contributes once at its midpoint. This does not establish within-cell quadrature or physical convergence.",
    "The cap covers a square upper aperture around the point source; it is not a closed spherical enclosure.",
    "Normal-incidence flat-slab coefficients omit lateral coupling, actual refraction through the shaped shell, vector polarization, multiple scattering and source back reaction.",
    "The radial dielectric columns are collapsed to the reference cap for propagation; finite-thickness exit displacement, outer-surface normals and stepped sidewall scattering are not solved.",
    "PLA permittivity and loss are user assumptions. No measured material dispersion, antenna calibration, manufacturing or mechanical qualification is supplied.",
    "Free-space propagation excludes atmospheric oxygen absorption near 60 GHz, weather, blockage and multipath; no received watts, gain, SNR or working-link range claim.",
    "The requested 3 km target is an objective location. Sparse diagnostic probes do not establish a unique three-dimensional focus or beamwidth.",
    "Preview samples are a display of the compact geometry. No STL or fabrication-qualified 100-million-cell mesh is exported.",
]


def compile_candidate(scene, values=None, control="design"):
    if control not in {"design", "bare", "uniform"}:
        raise ValueError("Unsupported cap control")
    values = validate_coefficients(scene, list(scene["design"]["coefficients_rad"] if values is None else values))
    return {"schema": CANDIDATE_SCHEMA, "id": "radome-candidate-"+uuid.uuid4().hex[:12],
            "representation": "quantized_spherical_cap_height_function", "control": control,
            "coefficients_rad": values}


def cell_geometry(scene, indices):
    """Return exact representative cell centres; integer indexing is row-major."""
    nx, ny = scene["grid_shape"]
    pitch, radius = scene["pitch_m"], scene["cap_radius_m"]
    indices = np.asarray(indices, dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= nx*ny):
        raise ValueError("Cell index outside the procedural grid")
    x = ((indices % nx)+.5-nx/2)*pitch
    y = ((indices // nx)+.5-ny/2)*pitch
    z = np.sqrt(radius*radius-x*x-y*y)
    return np.column_stack((x, y, z))


def heights(scene, candidate, local_points):
    real = scene["realization"]
    lo, hi, step = (real[key] for key in ("min_thickness_m", "max_thickness_m", "thickness_step_m"))
    if candidate["control"] == "bare":
        return np.zeros(len(local_points))
    if candidate["control"] == "uniform":
        return np.full(len(local_points), lo)
    target = np.asarray(scene["target_m"])-np.asarray(scene["source_m"])
    k = 2*math.pi*scene["frequency_Hz"]/C0
    distance = np.linalg.norm(target-local_points, axis=1)
    corner2 = sum((n*scene["pitch_m"]/2)**2 for n in scene["grid_shape"])
    x, y = local_points[:, 0], local_points[:, 1]
    rho2 = (x*x+y*y)/corner2
    c = candidate["coefficients_rad"]
    phase = k*(scene["cap_radius_m"]+distance-np.linalg.norm(target)) + c[0]+c[1]*rho2+c[2]*rho2*rho2+c[3]*(x*x-y*y)/corner2
    slope = k*(math.sqrt(scene["material"]["epsilon_r"])-1)
    raw = lo+np.remainder(-phase-slope*lo, 2*math.pi)/slope
    maximum_step = math.floor((hi-lo)/step+1e-10)
    return lo+np.clip(np.rint((raw-lo)/step), 0, maximum_step)*step


def geometry_preview(scene, candidate):
    nx, ny = scene["grid_shape"]
    xs = np.unique(np.rint(np.linspace(0, nx-1, min(nx, 33))).astype(np.int64))
    ys = np.unique(np.rint(np.linspace(0, ny-1, min(ny, 33))).astype(np.int64))
    indices = (ys[:, None]*nx+xs[None, :]).ravel()
    local = cell_geometry(scene, indices)
    h = heights(scene, candidate, local)
    return {"sample_grid_shape": [len(xs), len(ys)],
            "points_m": (local+np.asarray(scene["source_m"])).tolist(), "thickness_m": h.tolist(),
            "cell_indices": indices.tolist(), "semantics": "display samples of procedural geometry; not a reduced solver grid"}


def _complex(values):
    return {"real": np.asarray(values).real.tolist(), "imag": np.asarray(values).imag.tolist()}


def evaluate(scene, candidate=None, *, final_probes=True, cancelled=None, progress=None):
    """Sum all logical cells with bounded chunk storage, never a sampled shortcut."""
    scene = validate_scene(scene)
    candidate = deepcopy(candidate) if candidate is not None else compile_candidate(scene)
    if candidate.get("schema") != CANDIDATE_SCHEMA or candidate.get("control") not in {"design", "bare", "uniform"}:
        raise ValueError("Invalid compact candidate")
    validate_coefficients(scene, candidate["coefficients_rad"])
    started = time.monotonic()
    deadline = started+scene["optimization"]["max_seconds"]
    def stopped():
        return time.monotonic() >= deadline or bool(cancelled and cancelled())
    n = math.prod(scene["grid_shape"])
    chunk = scene["solver"]["cell_chunk_size"]
    offsets = scene["observation"]["offsets_m"] if final_probes else [[0., 0., 0.]]
    points = np.asarray(scene["target_m"])+np.asarray(offsets)
    local_observers = points-np.asarray(scene["source_m"])
    frequency, radius = scene["frequency_Hz"], scene["cap_radius_m"]
    k = 2*math.pi*frequency/C0
    direct_distance = np.linalg.norm(local_observers, axis=1)
    bare = np.exp(-1j*k*direct_distance)/direct_distance
    field = bare.copy()
    incident = np.exp(-1j*k*radius)/radius
    sums = np.zeros(len(points), dtype=np.complex128)
    # Neumaier compensation across chunk sums; within-chunk np.sum is pairwise.
    compensation = np.zeros(len(points), dtype=np.complex128)
    transmitted_area, area_total, evaluated = 0., 0., 0
    geometry_wall_seconds, probe_wall_seconds = 0., 0.
    last_progress = -math.inf
    if candidate["control"] != "bare":
        for start in range(0, n, chunk):
            if stopped():
                raise InterruptedError("Procedural radome cancelled or wall-time budget exhausted")
            stop = min(start+chunk, n)
            geometry_started = time.monotonic()
            q = cell_geometry(scene, np.arange(start, stop, dtype=np.int64))
            h = heights(scene, candidate, q)
            t = slab_transmission(h, frequency, scene["material"])
            area = scene["pitch_m"]**2*radius/q[:, 2]
            delta = (t-1)*incident*area
            transmitted_area += float(np.sum(np.abs(t)**2*area))
            area_total += float(np.sum(area))
            geometry_wall_seconds += time.monotonic()-geometry_started
            probe_started = time.monotonic()
            for j, observer in enumerate(local_observers):
                if stopped():
                    raise InterruptedError("Procedural radome cancelled or wall-time budget exhausted")
                v = observer-q
                d = np.linalg.norm(v, axis=1)
                cosine = np.einsum("ij,ij->i", v, q)/(d*radius)
                kernel = np.exp(-1j*k*d)/(4*math.pi*d)*((1/radius+1j*k)+(1/d+1j*k)*cosine)
                term = np.sum(kernel*delta, dtype=np.complex128)
                updated = sums[j]+term
                compensation[j] += (sums[j]-updated)+term if abs(sums[j]) >= abs(term) else (term-updated)+sums[j]
                sums[j] = updated
            probe_wall_seconds += time.monotonic()-probe_started
            evaluated = stop
            now = time.monotonic()
            if progress and (now-last_progress >= .5 or stop == n):
                progress({"phase": "radome_evaluate", "cells_completed": stop, "total_cells": n,
                          "probe_count": len(points), "elapsed_seconds": now-started})
                last_progress = now
        field += sums+compensation
    if not np.isfinite(field).all():
        raise ValueError("Nonfinite scalar field; candidate is not admitted")
    intensity, bare_intensity = float(abs(field[0])**2), float(abs(bare[0])**2)
    metrics = {"target_intensity": intensity, "bare_target_intensity": bare_intensity,
               "target_enhancement_dB": float(10*np.log10(max(intensity/bare_intensity, 1e-300))),
               "local_slab_transmission_fraction": transmitted_area/area_total if area_total else 1.}
    return {"schema": RESULT_SCHEMA, "scene": scene, "source_scene": deepcopy(scene),
            "candidate": candidate, "candidate_id": candidate["id"], "fidelity": "analytical",
            "metrics": metrics, "observation": {"points_m": points.tolist(), "bare": _complex(bare), "lens": _complex(field)},
            "evaluation": {"physical_cell_count": n, "evaluated_cell_count": evaluated, "probe_count": len(points),
                           "surface_rule": "one_midpoint_per_logical_cell", "full_grid_evaluated": evaluated == n,
                           "full_wave": False, "elapsed_seconds": time.monotonic()-started,
                           "geometry_wall_seconds": geometry_wall_seconds,
                           "probe_wall_seconds": probe_wall_seconds,
                           "baseline_shortcut": "exact bare point source; no lens integral" if candidate["control"] == "bare" else None,
                           "max_cell_chunk": min(chunk, n), "complex_dtype": "complex128"},
            "geometry_preview": geometry_preview(scene, candidate),
            "normalization": "Same unit scalar point-source amplitude exp(-ikR)/R for every candidate and control; no per-candidate scaling",
            "provenance": {"model": "source-centered-spherical-cap-kirchhoff-local-slab-v1",
                           "phasor": "exp(+j omega t), outgoing exp(-j k R)",
                           "scientific_validation": False, "calibrated": False,
                           "candidate_binding": "complete scene plus compact quantized height function coefficients"},
            "limitations": list(LIMITATIONS)}


def optimize(scene, *, model_selection, cancelled=None, progress=None, advisor=None, trace_sink=None,
             checkpoint=None, stop_reason=None):
    scene = validate_scene(scene)
    if not model_selection or not model_selection.get("model"):
        raise ValueError("ADO requires the saved runtime Ollama model; no fallback")
    advisor = advisor if advisor is not None else OllamaClient(model_selection["base_url"])
    opt = scene["optimization"]
    deadline = time.monotonic()+opt["max_seconds"]
    count, trace, proposals, seen = 0, [], [], set()
    observed_final_seconds, observed_single_seconds = [], []
    checkpoint_best = None
    maximum = opt["max_evaluations"]
    def retain(status="running"):
        if trace_sink:
            trace_sink({"mode": "ado", "status": status, "evaluations": count, "maximum": maximum,
                        "trace": deepcopy(trace), "proposals": deepcopy(proposals), "complete": False})
    def stop():
        return bool(cancelled and cancelled()) or time.monotonic() >= deadline
    def interruption():
        reason = stop_reason() if stop_reason else ("timeout" if time.monotonic() >= deadline else "cancelled")
        if reason == "cancelled":
            raise InterruptedError("ADO cancelled by user; completed candidate checkpoints remain available")
        raise TimeoutError("ADO wall-time budget exhausted; completed candidate checkpoints remain available")
    def final_reserve_seconds():
        # A single-target search evaluation is cheaper than the required
        # seven-probe final pass. Reserve the measured geometry cost once and
        # the measured per-probe cost for every declared final observation.
        return max(observed_final_seconds, default=0.) * 1.25 + 2.
    def compute(candidate, kind, final=False):
        nonlocal count, checkpoint_best
        if stop():
            interruption()
        if count >= maximum:
            raise ValueError("ADO evaluation allowance exhausted")
        count += 1
        def report(row):
            if progress:
                progress({**row, "evaluation": count, "evaluations": count, "maximum": maximum})
        try:
            result = evaluate(scene, candidate, final_probes=final, cancelled=stop, progress=report)
        except InterruptedError:
            if stop():
                interruption()
            raise
        if candidate["control"] != "bare":
            evidence = result["evaluation"]
            geometry = evidence["geometry_wall_seconds"]
            probes = evidence["probe_wall_seconds"]
            overhead = max(0., evidence["elapsed_seconds"]-geometry-probes)
            observed_final_seconds.append(geometry + probes / evidence["probe_count"] * len(scene["observation"]["offsets_m"]) + overhead)
            if evidence["probe_count"] == 1:
                observed_single_seconds.append(evidence["elapsed_seconds"])
        trace.append({"evaluation": count, "kind": kind, "candidate_id": candidate["id"],
                      "coefficients_rad": list(candidate["coefficients_rad"]), "metrics": result["metrics"],
                      "score": result["metrics"]["target_intensity"], "evaluation_evidence": result["evaluation"]})
        retain()
        if checkpoint is not None and not final and candidate["control"] == "design" and result["evaluation"]["full_grid_evaluated"]:
            if checkpoint_best is None or result["metrics"]["target_intensity"] > checkpoint_best["metrics"]["target_intensity"]:
                checkpoint_best = result
            checkpoint(checkpoint_best, {"mode": "ado", "status": "running", "evaluations": count,
                                         "maximum": maximum, "trace": deepcopy(trace),
                                         "proposals": deepcopy(proposals), "complete": False})
        return result
    bare = compute(compile_candidate(scene, control="bare"), "no_lens")
    uniform = compute(compile_candidate(scene, control="uniform"), "uniform_control")
    best = compute(compile_candidate(scene), "initialization")
    initial = deepcopy(best)
    seen.add(tuple(best["candidate"]["coefficients_rad"]))
    decision = 0
    stopped_reason = "evaluation_limit"
    while count < maximum-1:
        if stop():
            interruption()
        if observed_final_seconds and deadline-time.monotonic() <= final_reserve_seconds() + max(observed_single_seconds, default=0.):
            stopped_reason = "time_reserve_for_fresh_final"
            retain(stopped_reason)
            break
        decision += 1
        if decision > (maximum-4)*3:
            retain("proposal_allowance_exhausted")
            raise ValueError("ADO produced no new admissible vector within its bounded proposal allowance")
        if progress:
            progress({"phase": "ado_proposal", "evaluation": count, "evaluations": count, "maximum": maximum,
                      "best_score": best["metrics"]["target_intensity"]})
        feedback = {"operation": "Optimize four phase-basis coefficients of a fixed physical spherical-cap lens",
                    "coefficient_names": COEFFICIENT_NAMES, "bounds_rad": scene["design"]["bounds_rad"],
                    "step_rad": scene["design"]["coefficient_step_rad"],
                    "coefficient_meaning": ["global phase offset before physical thickness quantization", "radial quadratic phase", "radial quartic phase", "x/y astigmatic phase"],
                    "best_values": best["candidate"]["coefficients_rad"], "best_metrics": best["metrics"],
                    "objective": "maximize target_intensity at the exact fixed target with unchanged scalar point-source amplitude",
                    "target_m": scene["target_m"], "evaluated_vectors": [list(v) for v in sorted(seen)],
                    "last_evaluations": trace[-3:],
                    "required_change": "Change at least one coefficient by at least one declared step. The current best has already been evaluated and MUST NOT be returned.",
                    "recent_rejections": [{"values": row.get("values"), "reason": row.get("reason")} for row in proposals if row.get("status", "").endswith("rejected")][-3:],
                    "forbidden": "Do not change source, material, frequency, grid, pitch, target, score, budget or geometry representation. Return one untested values vector only."}
        proposal, receipt = advisor.propose(role="geometry", model=model_selection["model"], evidence=feedback,
            schema={"type": "object", "additionalProperties": False, "required": ["values"],
                    "properties": {"values": {"type": "array", "minItems": 4, "maxItems": 4,
                        "description": "A new four-coefficient experiment; all listed evaluated vectors are forbidden",
                        "prefixItems": [{"type": "number", "title": name, "minimum": bounds[0], "maximum": bounds[1],
                                         "description": f"Allowed lattice: {bounds[0]} + integer * {scene['design']['coefficient_step_rad']} radians"}
                                        for name, bounds in zip(COEFFICIENT_NAMES, scene["design"]["bounds_rad"])],
                        "items": False, "not": {"enum": [list(v) for v in sorted(seen)]}}}},
            master_seed=opt["seed"], decision_index=decision,
            timeout_seconds=max(.1, min(120., deadline-time.monotonic()-final_reserve_seconds()-max(observed_single_seconds, default=0.))),
            prompt_profile="radome_phase_v1", response_envelope="optional_yaml_fence")
        proposal_record = {"decision": decision, "proposal": deepcopy(proposal), "receipt": receipt, "feedback": feedback,
                           "status": "received", "values": proposal.get("values") if isinstance(proposal, dict) else None}
        proposals.append(proposal_record)
        retain()
        if not isinstance(proposal, dict) or set(proposal) != {"values"}:
            proposal_record.update(status="schema_rejected", reason="Expected only the four-value vector")
            retain("invalid_proposal")
            raise ValueError("ADO proposal must contain only the four bounded values")
        try:
            values = validate_coefficients(scene, proposal["values"])
        except ValueError as exc:
            proposal_record.update(status="bounds_rejected", reason=str(exc))
            retain("invalid_proposal")
            raise
        if tuple(values) in seen:
            proposal_record.update(status="duplicate_rejected", reason="Exact coefficient vector was already evaluated; at least one coefficient must change by an allowed step")
            retain()
            continue
        seen.add(tuple(values))
        result = compute(compile_candidate(scene, values), "ado_proposal")
        proposal_record["status"] = "evaluated"
        retain()
        if result["metrics"]["target_intensity"] > best["metrics"]["target_intensity"]:
            best = result
    if stop():
        interruption()
    if not any(row["kind"] == "ado_proposal" for row in trace):
        retain("insufficient_time_for_required_proposal_and_final")
        raise TimeoutError("ADO budget cannot fit a design proposal and seven-probe fresh final pass; design checkpoint retained")
    if observed_final_seconds and deadline-time.monotonic() <= final_reserve_seconds():
        retain("insufficient_time_for_fresh_final")
        raise TimeoutError("Insufficient time for a fresh final radome evaluation; checkpoint retained")
    final = compute(best["candidate"], "fresh_final", True)
    if not math.isclose(final["metrics"]["target_intensity"], best["metrics"]["target_intensity"], rel_tol=1e-12, abs_tol=1e-25):
        raise ValueError("Fresh final evaluation disagrees with retained candidate target field")
    final["search"] = {"mode": "ado", "evaluations": count, "maximum": maximum, "trace": trace,
                       "baselines": {key: {"metrics": result["metrics"], "candidate": result["candidate"]}
                                     for key, result in (("no_lens", bare), ("uniform_control", uniform), ("initialization", initial))},
                       "proposals": proposals, "stopped_reason": stopped_reason, "best_score": final["metrics"]["target_intensity"],
                       "final_fresh_evaluation": True, "optimization_scope": "four phase coefficients; every proposal evaluated over every logical cell"}
    return final


def export_result(directory, result):
    """Compact exports preserve the exact procedural design; no expanded mesh."""
    for name, value in (("scene", result["scene"]), ("candidate", result["candidate"]), ("metrics", result["metrics"])):
        yaml_io.write_yaml(directory/f"{name}.yaml", value, max_bytes=2*1024*1024)
    observation = result["observation"]
    arrays = {"schema": np.asarray("metahz.lens-procedural-radome-fields/v1"), "run_id": np.asarray(result["run_id"]),
              "candidate_id": np.asarray(result["candidate_id"]), "points_m": np.asarray(observation["points_m"])}
    for name in ("bare", "lens"):
        arrays[name] = np.asarray(observation[name]["real"])+1j*np.asarray(observation[name]["imag"])
    np.savez_compressed(directory/"fields.npz", **arrays)
    with (directory/"fields.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x_m", "y_m", "z_m", "bare_real", "bare_imag", "lens_real", "lens_imag"])
        for point, bare, lens in zip(arrays["points_m"], arrays["bare"], arrays["lens"]):
            writer.writerow([*point, bare.real, bare.imag, lens.real, lens.imag])
    result["artifacts"] = ["scene.yaml", "candidate.yaml", "metrics.yaml", "fields.npz", "fields.csv", "result.yaml"]
    if "search" in result:
        yaml_io.write_yaml(directory/"trace.yaml", result["search"], overwrite=(directory/"trace.yaml").exists(), max_bytes=8*1024*1024)
        result["artifacts"].append("trace.yaml")
    yaml_io.write_yaml(directory/"result.yaml", result, max_bytes=8*1024*1024)
