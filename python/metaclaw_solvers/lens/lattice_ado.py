"""Layered proposals over the lens fabrication lattice.

The local model (or a fixed policy) chooses only an *operation* and its
discrete settings; deterministic algorithms choose every numeric value:

- ``compass_segment``: ``metaclaw_core.ado.lattice_search`` first-improvement
  compass search from an offered start (local refinement).
- ``global_batch``: a batch from CMA-ES (persistent state, explicit restart)
  or a GA (crossover and mutation of the best evaluated points).
- ``space_filling_batch``: scrambled Sobol points (exploration).

Every proposed point lies on the fabrication lattice. Out-of-bounds draws are
discarded and redrawn, never clamped, and a known point is never relaunched.
Plans that are malformed, name unknown options or have no new point are
rejected before any evaluation and fed back; only evaluations spend budget.
The analytical initialization is the physics seed (closed-form synthesis).
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
from scipy.stats import qmc

from metaclaw_core.ado import lattice_search

OPERATIONS = ("compass_segment", "global_batch", "space_filling_batch")
PLAN_KEYS = {
    "compass_segment": {"operation", "controls", "start_id", "initial_step", "hypothesis"},
    "global_batch": {"operation", "engine", "size", "start_id", "sigma", "restart", "hypothesis"},
    "space_filling_batch": {"operation", "size", "hypothesis"},
}
OFFERED_STARTS = 4
STEP_CHOICES = (1, 2, 4, 8, 16, 32)
BATCH_SIZES = (4, 6, 8)
SIGMA_CHOICES = (0.05, 0.1, 0.2, 0.3)
PLAN_HISTORY = 6
DRAW_ATTEMPTS = 64


def _lattice_size(bound):
    span = (bound["upper"] - bound["lower"]) / bound["step"]
    if abs(span - round(span)) > 1e-6:
        raise ValueError(f"{bound['path']} bounds do not span a whole number of fabrication steps.")
    return int(round(span)) + 1


class _CMAES:
    """Minimal (mu/mu_w, lambda)-CMA-ES in normalized lattice coordinates [0, 1]^n."""

    def __init__(self, mean, sigma):
        n = len(mean)
        self.n, self.mean, self.sigma = n, np.asarray(mean, float), float(sigma)
        self.C, self.pc, self.ps = np.eye(n), np.zeros(n), np.zeros(n)
        self.chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.generations = 0

    def sample(self, rng, count):
        values, vectors = np.linalg.eigh(self.C)
        root = vectors @ np.diag(np.sqrt(np.maximum(values, 1e-20)))
        return [self.mean + self.sigma * root @ rng.standard_normal(self.n) for _ in range(count)]

    def update(self, samples, scores):
        """Rank-mu and rank-one update from evaluated samples (higher score is better)."""
        n, lam = self.n, len(samples)
        if lam < 2:
            return
        mu = lam // 2
        weights = np.log(mu + .5) - np.log(np.arange(1, mu + 1))
        weights /= weights.sum()
        mueff = 1 / np.sum(weights ** 2)
        cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
        c1 = 2 / ((n + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
        order = np.argsort(scores)[::-1][:mu]
        chosen = np.asarray([samples[i] for i in order])
        old = self.mean
        self.mean = weights @ chosen
        values, vectors = np.linalg.eigh(self.C)
        inv_root = vectors @ np.diag(1 / np.sqrt(np.maximum(values, 1e-20))) @ vectors.T
        step = (self.mean - old) / self.sigma
        self.ps = (1 - cs) * self.ps + math.sqrt(cs * (2 - cs) * mueff) * inv_root @ step
        hsig = np.linalg.norm(self.ps) / math.sqrt(1 - (1 - cs) ** (2 * (self.generations + 1))) < (1.4 + 2 / (n + 1)) * self.chi_n
        self.pc = (1 - cc) * self.pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * step
        spread = (chosen - old) / self.sigma
        self.C = ((1 - c1 - cmu) * self.C + c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * cc * (2 - cc) * self.C)
                  + cmu * spread.T @ np.diag(weights) @ spread)
        self.sigma *= math.exp((cs / damps) * (np.linalg.norm(self.ps) / self.chi_n - 1))
        self.sigma = float(min(max(self.sigma, 1e-4), 1.0))
        self.generations += 1

    def summary(self):
        return {"generations": self.generations, "sigma": round(self.sigma, 4)}


class LatticePlanner:
    """Search state for one lens optimization; the caller owns budget and evaluation."""

    def __init__(self, bounds, seed=0):
        self.bounds = bounds
        self.names = [f"v{i}" for i in range(len(bounds))]
        self.sizes = [_lattice_size(b) for b in bounds]
        if len(bounds) > 16:
            raise ValueError("Lattice ADO supports at most 16 optimized variables.")
        self.space = lattice_search.Space([{"name": n, "minimum": 0, "maximum": s - 1, "step": 1}
                                           for n, s in zip(self.names, self.sizes)])
        self.rng = np.random.default_rng(seed)
        self.sobol = qmc.Sobol(len(bounds), scramble=True, seed=seed)
        self.cache = {}        # lattice key -> {"rank": [-score] | None, "ref": str}
        self.points = {}       # lattice key -> {"indices", "values", "score"}
        self.state = None      # active compass segment, or None
        self.queue = []        # pending batch points (indices, normalized sample)
        self.cmaes = None
        self.plan = None
        self.offered = {}
        self.history = []      # the last PLAN_HISTORY plans, shown to the model
        self.closed = []       # every plan, retained in the search record
        self.restart_keys = None   # points evaluated since the last space-filling restart

    # ----- lattice <-> physical values -----------------------------------
    def indices(self, vector):
        """Exact lattice indices of a physical vector, or None when it is off the lattice."""
        result = {}
        for name, value, bound, size in zip(self.names, vector, self.bounds, self.sizes):
            k = (value - bound["lower"]) / bound["step"]
            if type(value) not in (int, float) or not math.isfinite(value) or abs(k - round(k)) > 1e-6 \
                    or not 0 <= round(k) < size:
                return None
            result[name] = int(round(k))
        return result

    def vector(self, indices):
        return [round(b["lower"] + indices[n] * b["step"], 12) for n, b in zip(self.names, self.bounds)]

    def _from_unit(self, x):
        """Nearest lattice point of a normalized sample, or None when it lies outside [0, 1]."""
        if any(not 0 <= v <= 1 for v in x):
            return None
        return {n: int(round(v * (s - 1))) for n, v, s in zip(self.names, x, self.sizes)}

    def _to_unit(self, indices):
        return np.asarray([indices[n] / max(s - 1, 1) for n, s in zip(self.names, self.sizes)])

    # ----- evaluation feedback -------------------------------------------
    def observe(self, vector, score, ref):
        """Record one evaluated (score) or physically rejected (score None) vector."""
        point = self.indices(vector)
        if point is None:
            return
        key = self.space.key(point)
        rank = None if score is None or not math.isfinite(score) else [-float(score)]
        self.cache[key] = {"rank": rank, "ref": ref}
        self.points[key] = {"indices": point, "values": list(vector), "score": score}
        if self.restart_keys is not None:
            self.restart_keys.add(key)
        if self.plan is None:
            return
        if self.state is not None:
            launch = lattice_search.candidate_point(self.state)
            if launch == point:
                self.state = lattice_search.step(self.space, self.state,
                                                 {"kind": "observe", "point": point, "outcome": {"rank": rank, "ref": ref}})
                self.plan["evaluations"] += 1
                self._plan_best(score)
        elif key in self.plan.get("launched", {}):
            self.plan["evaluations"] += 1
            self.plan["results"].append((self.plan["launched"][key], score))
            self._plan_best(score)

    def _plan_best(self, score):
        if score is not None and math.isfinite(score):
            self.plan["best_seen"] = max(self.plan.get("best_seen", -math.inf), score)

    def next_vector(self):
        """Next vector of the active plan, or None when a new plan is required."""
        if self.plan is None:
            return None
        if self.plan["operation"] == "compass_segment":
            if self.plan["evaluations"] >= self.plan["segment_limit"]:
                return self._close("segment_limit")
            self.state, events, action, _ = lattice_search.advance(self.space, self.state, self.cache)
            self.plan["free_events"] += len(events)
            if action is None:
                return self._close("converged")
            return self.vector(action["point"])
        while self.queue:
            point, sample = self.queue.pop(0)
            key = self.space.key(point)
            if key not in self.cache:
                self.plan["launched"][key] = sample
                return self.vector(point)
        return self._close("batch_complete")

    def _close(self, reason):
        if self.plan["operation"] == "global_batch" and self.plan["engine"] == "cmaes" and self.cmaes is not None:
            done = [(s, v) for s, v in self.plan["results"]]
            # Physically rejected points rank below every evaluated one.
            scores = [v if v is not None else -math.inf for _, v in done]
            if len(done) >= 2:
                self.cmaes.update([s for s, _ in done], np.asarray(scores, float))
        best = max((p["score"] for p in self.points.values() if p["score"] is not None), default=None)
        record = {k: self.plan[k] for k in self.plan if k in ("operation", "controls", "start_id", "start_score",
                                                              "initial_step", "engine", "size", "sigma", "restart")}
        # improved: a point evaluated in this plan beat the plan's own start score
        # (for batches, the global best when the batch began).
        seen, start = self.plan.get("best_seen"), self.plan["start_score"]
        record.update(evaluations=self.plan["evaluations"], best_score_after=best,
                      best_in_plan=seen, improved=seen is not None and start is not None and seen > start,
                      ended=reason)
        self.history.append(record)
        self.closed.append(record)
        del self.history[:-PLAN_HISTORY]
        self.state = self.plan = None
        self.queue = []
        return None

    def finish(self):
        """Close a plan still open when the search stops, so its record is retained."""
        if self.plan is not None:
            self._close("search_stopped")
        return deepcopy(self.closed)

    # ----- model interface ----------------------------------------------
    def _best_score(self):
        return max((p["score"] for p in self.points.values() if p["score"] is not None), default=None)

    def _starts(self):
        ranked = sorted((p for p in self.points.values() if p["score"] is not None),
                        key=lambda p: p["score"], reverse=True)[:OFFERED_STARTS]
        starts = {f"s{i + 1}": p for i, p in enumerate(ranked)}
        # r1: best point since the last restart, so local search can continue in
        # a new basin even while the old basin still holds the global best.
        recent = [self.points[k] for k in self.restart_keys or () if self.points[k]["score"] is not None]
        if recent:
            starts["r1"] = max(recent, key=lambda p: p["score"])
        return starts

    def steps(self):
        largest = max(self.sizes) - 1
        return [s for s in STEP_CHOICES if s <= max(1, largest // 2)]

    def schema(self):
        self.offered = self._starts()
        starts = sorted(self.offered)
        hypothesis = {"type": "string", "minLength": 1, "maxLength": 300}
        compass = {"type": "object", "additionalProperties": False, "required": sorted(PLAN_KEYS["compass_segment"]),
                   "properties": {"operation": {"const": "compass_segment"},
                                  "controls": {"type": "array", "minItems": 1, "maxItems": len(self.names),
                                               "uniqueItems": True, "items": {"enum": list(self.names)}},
                                  "start_id": {"enum": starts}, "initial_step": {"enum": self.steps()},
                                  "hypothesis": hypothesis}}
        global_batch = {"type": "object", "additionalProperties": False, "required": sorted(PLAN_KEYS["global_batch"]),
                        "properties": {"operation": {"const": "global_batch"}, "engine": {"enum": ["cmaes", "ga"]},
                                       "size": {"enum": list(BATCH_SIZES)}, "start_id": {"enum": starts},
                                       "sigma": {"enum": list(SIGMA_CHOICES)}, "restart": {"type": "boolean"},
                                       "hypothesis": hypothesis}}
        filling = {"type": "object", "additionalProperties": False, "required": sorted(PLAN_KEYS["space_filling_batch"]),
                   "properties": {"operation": {"const": "space_filling_batch"}, "size": {"enum": list(BATCH_SIZES)},
                                  "hypothesis": hypothesis}}
        return {"oneOf": [compass, global_batch, filling]}

    def evidence(self, *, remaining_evaluations, recent_rejections, last_evaluations, rejected_plans=0):
        return {"operation": "choose one registered search operation over the lens fabrication lattice",
                "values_rule": "Deterministic algorithms choose every value; you choose the operation and its listed settings only.",
                "operations": {
                    "compass_segment": "local refinement from a start: move the listed controls by initial_step "
                                       "fabrication steps, halving until no move improves (at most 2*controls+2 evaluations)",
                    "global_batch": "size evaluations from CMA-ES (persistent; restart=true re-centres on start_id with "
                                    "sigma as a fraction of each range; restart=false continues) or a GA (crossover and "
                                    "mutation of the best points; start_id, sigma and restart ignored)",
                    "space_filling_batch": "size scrambled Sobol points over the whole lattice (exploration)"},
                "variables": [{"name": n, "path": b["path"], "lower": b["lower"], "upper": b["upper"],
                               "fabrication_step": b["step"], "lattice_points": s}
                              for n, b, s in zip(self.names, self.bounds, self.sizes)],
                "offered_starts": [{"id": i, "values": dict(zip(self.names, p["values"])), "score": p["score"]}
                                   for i, p in sorted(self.offered.items())],
                "allowed_initial_steps": self.steps(), "allowed_batch_sizes": list(BATCH_SIZES),
                "allowed_sigmas": list(SIGMA_CHOICES),
                "cmaes_state": self.cmaes.summary() if self.cmaes else None,
                "evaluated_points": len(self.points),
                "remaining_evaluations": remaining_evaluations,
                "plan_history": deepcopy(self.history),
                "rejected_plans": rejected_plans,
                "recent_rejections": recent_rejections,
                "last_evaluations": last_evaluations}

    def accept(self, proposal):
        """Start the proposed plan, or return the reason it was rejected (nothing evaluated)."""
        if not isinstance(proposal, dict) or proposal.get("operation") not in OPERATIONS:
            return f"operation must be one of {list(OPERATIONS)}."
        operation = proposal["operation"]
        if set(proposal) != PLAN_KEYS[operation]:
            return f"{operation} requires exactly " + ", ".join(sorted(PLAN_KEYS[operation])) + "."
        if not isinstance(proposal["hypothesis"], str) or not 1 <= len(proposal["hypothesis"]) <= 300:
            return "hypothesis must be a string of 1 to 300 characters."
        reason = getattr(self, "_accept_" + operation)(proposal)
        if reason is None:
            self.plan.update(operation=operation, evaluations=0, start_score=self.plan.get("start_score", self._best_score()))
        return reason

    def _accept_compass_segment(self, proposal):
        controls, start_id, step = proposal["controls"], proposal["start_id"], proposal["initial_step"]
        if not isinstance(controls, list) or not controls or len(set(map(str, controls))) != len(controls) \
                or any(c not in self.names for c in controls):
            return f"controls must be a non-empty list of distinct names from {self.names}."
        if start_id not in self.offered:
            return f"start_id must be one of {sorted(self.offered)}."
        if type(step) is not int or step not in self.steps():
            return f"initial_step must be one of {self.steps()}."
        start = self.offered[start_id]
        state = lattice_search.initial_state(self.space, controls=controls, incumbent=start["indices"],
                                             incumbent_rank=[-float(start["score"])], step=step,
                                             incumbent_ref=start_id)
        if lattice_search.dry_run(self.space, state, self.cache) is None:
            return ("Plan exhausted: every reachable move from this start, control set and step is already evaluated; "
                    "choose another start, more controls or a larger step.")
        self.state = state
        self.plan = {"controls": [c for c in self.names if c in controls], "start_id": start_id,
                     "start_score": start["score"], "initial_step": step, "free_events": 0,
                     "segment_limit": 2 * len(controls) + 2}
        return None

    def _fill(self, draw, size):
        """Up to ``size`` distinct unknown lattice points from ``draw()``; out-of-bounds draws are discarded."""
        chosen, keys = [], set()
        for _ in range(size * DRAW_ATTEMPTS):
            if len(chosen) == size:
                break
            sample = draw()
            point = self._from_unit(sample)
            if point is None:
                continue
            key = self.space.key(point)
            if key in self.cache or key in keys:
                continue
            keys.add(key)
            chosen.append((point, sample))
        return chosen

    def _accept_global_batch(self, proposal):
        engine, size, start_id, sigma, restart = (proposal[k] for k in ("engine", "size", "start_id", "sigma", "restart"))
        if engine not in ("cmaes", "ga"):
            return "engine must be cmaes or ga."
        if type(size) is not int or size not in BATCH_SIZES:
            return f"size must be one of {list(BATCH_SIZES)}."
        if start_id not in self.offered:
            return f"start_id must be one of {sorted(self.offered)}."
        if type(sigma) not in (int, float) or sigma not in SIGMA_CHOICES or type(restart) is not bool:
            return f"sigma must be one of {list(SIGMA_CHOICES)} and restart a boolean."
        if engine == "cmaes":
            if restart or self.cmaes is None:
                self.cmaes = _CMAES(self._to_unit(self.offered[start_id]["indices"]), sigma)
            batch = self._fill(lambda: self.cmaes.sample(self.rng, 1)[0], size)
        else:
            parents = [p["indices"] for p in sorted((p for p in self.points.values() if p["score"] is not None),
                                                    key=lambda p: p["score"], reverse=True)[:8]]
            if not parents:
                return "GA needs at least one evaluated point."
            batch = self._fill(lambda: self._ga_child(parents), size)
        if not batch:
            return f"{engine} produced no new in-bounds lattice point; restart CMA-ES, change sigma or use another operation."
        self.queue = batch
        self.plan = {"engine": engine, "size": size, "sigma": sigma, "restart": restart, "start_id": start_id,
                     "launched": {}, "results": []}
        return None

    def _ga_child(self, parents):
        a, b = (parents[int(self.rng.integers(len(parents)))] for _ in range(2))
        child = []
        for name, size in zip(self.names, self.sizes):
            k = (a if self.rng.random() < .5 else b)[name]
            if self.rng.random() < max(1 / len(self.names), .3):
                if self.rng.random() < .5:
                    k = int(self.rng.integers(0, size))
                else:
                    k = k + int(round(math.copysign(max(abs(self.rng.normal(0, .18) * (size - 1)), 1), self.rng.normal())))
            child.append(k / max(size - 1, 1))
        return np.asarray(child)

    def _accept_space_filling_batch(self, proposal):
        size = proposal["size"]
        if type(size) is not int or size not in BATCH_SIZES:
            return f"size must be one of {list(BATCH_SIZES)}."
        batch = self._fill(lambda: self.sobol.random(1)[0], size)
        if not batch:
            return "No unevaluated lattice point remains for space filling."
        self.queue = batch
        self.plan = {"size": size, "launched": {}, "results": []}
        self.restart_keys = set()
        return None


class CompassPolicy:
    """Default no-model ado_lattice policy: compass from the best point, which is
    the physics seed until something beats it.

    Every plan moves all controls from ``s1``. The first step is the largest
    allowed one up to 8 fabrication steps, then the step halves each plan down
    to 1. An exhausted plan restarts at that largest step, then from the next
    offered start. It makes no model call.
    """
    kind = "deterministic_compass"

    def __init__(self):
        self.step, self.rejections, self.start = None, 0, 0

    def propose(self, *, schema, evidence, **_):
        compass = next(alt for alt in schema["oneOf"] if alt["properties"]["operation"]["const"] == "compass_segment")
        steps = sorted(s for s in compass["properties"]["initial_step"]["enum"] if s <= 8) or [1]
        starts = [s for s in compass["properties"]["start_id"]["enum"] if s.startswith("s")]
        rejected = evidence["rejected_plans"] > self.rejections
        self.rejections = evidence["rejected_plans"]
        if self.step is None:
            self.step = steps[-1]
        elif rejected:
            if self.step == steps[-1]:
                self.start = (self.start + 1) % len(starts)
            self.step = steps[-1]
        else:
            self.start, self.step = 0, max(1, self.step // 2)
        plan = {"operation": "compass_segment", "controls": compass["properties"]["controls"]["items"]["enum"],
                "start_id": starts[min(self.start, len(starts) - 1)], "initial_step": self.step,
                "hypothesis": "deterministic compass from the best point"}
        return plan, {"policy": self.kind, "model_calls": 0}


class CompassRestartPolicy:
    """Default no-model ado_lattice policy: multi-start compass search.

    Compass runs on every control from the best point (the physics seed until
    beaten), halving the step each plan. Once it converges (a step-1 plan
    with no improvement, or no new reachable move), one scrambled Sobol batch
    restarts the search. Compass then continues from ``r1``, the best point
    evaluated since that restart, so a new basin is refined even while the old
    one still holds the global best. The cycle repeats until the budget ends.
    It makes no model call.
    """
    kind = "compass_restart"

    def __init__(self, restart_size=8, min_gain=0.01):
        # min_gain (relative) was set after one M1 smoke run (2026-10-23) and then frozen
        # before the benchmark; it is a declared policy parameter, not a fitted constant.
        self.restart_size, self.min_gain = restart_size, min_gain
        self.step, self.start, self.rejections, self.exploring, self.restarts = None, "s1", 0, False, 0

    def _stagnant(self, last):
        seen, start = last.get("best_in_plan"), last.get("start_score")
        return (last.get("operation") == "compass_segment" and seen is not None and start is not None
                and seen - start < self.min_gain * abs(start))

    def propose(self, *, schema, evidence, **_):
        compass = next(alt for alt in schema["oneOf"] if alt["properties"]["operation"]["const"] == "compass_segment")
        steps = sorted(s for s in compass["properties"]["initial_step"]["enum"] if s <= 8) or [1]
        starts = compass["properties"]["start_id"]["enum"]
        rejected = evidence["rejected_plans"] > self.rejections
        self.rejections = evidence["rejected_plans"]
        last = evidence["plan_history"][-1] if evidence["plan_history"] else None
        if self.exploring:
            # The restart batch has run: refine its best point.
            self.exploring, self.step = False, steps[-1]
            self.start = "r1" if "r1" in starts else "s1"
        elif self.step is None:
            self.step = steps[-1]
        elif rejected or (last is not None and (last["ended"] == "converged" or self.step == 1 and not last["improved"]
                                                 or self._stagnant(last))):
            # lattice_search already halved to step 0 inside the plan ("converged"),
            # or the plan gained under min_gain: restart instead of re-walking the basin.
            self.exploring = True
            self.restarts += 1
            return ({"operation": "space_filling_batch", "size": self.restart_size,
                     "hypothesis": "compass converged; restart from a space-filling batch"},
                    {"policy": self.kind, "model_calls": 0, "restart": self.restarts})
        else:
            self.step = max(1, self.step // 2)
        if self.start not in starts:
            self.start = "s1"
        plan = {"operation": "compass_segment", "controls": compass["properties"]["controls"]["items"]["enum"],
                "start_id": self.start, "initial_step": self.step,
                "hypothesis": "multi-start compass from the current basin's best point"}
        return plan, {"policy": self.kind, "model_calls": 0}


class PortfolioPolicy:
    """No-model explore/exploit portfolio: UCB over compass, CMA-ES, GA and Sobol plans.

    Each closed plan is credited with the gain in the global best per
    evaluation it spent, relative to the best when it started. UCB1 picks the
    next arm: mean credit plus ``c * sqrt(ln(plans) / arm_plans)``. Every arm
    runs once first, compass first, so the physics seed is refined before
    anything else. In the final ``endgame`` fraction of the budget, only
    compass refinement from the best point is used. CMA-ES restarts from the
    best point after two CMA-ES plans without gain. A rejected plan earns
    zero credit. ``c``, ``endgame`` and the batch sizes were fixed before any
    benchmark run (2026-10-24), not fitted to results. It makes no model call.
    """
    kind = "portfolio"
    ARMS = ("compass", "cmaes", "ga", "sobol")

    def __init__(self, c=0.5, endgame=0.25, batch=6, sobol_batch=8):
        self.c, self.endgame, self.batch, self.sobol_batch = c, endgame, batch, sobol_batch
        self.credit = {arm: [] for arm in self.ARMS}
        self.pending = None            # (arm, best score when the plan was proposed)
        self.rejections = 0
        self.compass_step = None
        self.cmaes_started, self.cmaes_stall = False, 0
        self.budget = None

    def _settle(self, evidence):
        if self.pending is None:
            return
        arm, before = self.pending
        self.pending = None
        rejected = evidence["rejected_plans"] > self.rejections
        self.rejections = evidence["rejected_plans"]
        last = evidence["plan_history"][-1] if evidence["plan_history"] else None
        if rejected or last is None:
            gain = 0.
        else:
            after = last.get("best_score_after")
            gain = max(0., (after - before)) / max(abs(before), 1e-12) / max(last["evaluations"], 1) if after is not None else 0.
        self.credit[arm].append(gain)
        if arm == "cmaes":
            self.cmaes_stall = 0 if gain > 0 else self.cmaes_stall + 1
        if arm == "compass" and rejected:
            self.compass_step = None

    def _choose(self, evidence):
        if self.budget is None:
            self.budget = evidence["remaining_evaluations"]
        if evidence["remaining_evaluations"] <= self.endgame * self.budget:
            return "compass"
        for arm in self.ARMS:
            if not self.credit[arm]:
                return arm
        total = sum(len(v) for v in self.credit.values())
        return max(self.ARMS, key=lambda a: (sum(self.credit[a]) / len(self.credit[a])
                                             + self.c * math.sqrt(math.log(total) / len(self.credit[a]))))

    def propose(self, *, schema, evidence, **_):
        self._settle(evidence)
        arm = self._choose(evidence)
        ops = {alt["properties"]["operation"]["const"]: alt for alt in schema["oneOf"]}
        best = max((s["score"] for s in evidence["offered_starts"]), default=0.)
        if arm == "compass":
            steps = sorted(s for s in ops["compass_segment"]["properties"]["initial_step"]["enum"] if s <= 8) or [1]
            self.compass_step = steps[-1] if self.compass_step is None else max(1, self.compass_step // 2)
            if self.compass_step == 1 and self.credit["compass"] and self.credit["compass"][-1] == 0:
                self.compass_step = steps[-1]   # stalled at the finest step: re-widen
            plan = {"operation": "compass_segment", "controls": ops["compass_segment"]["properties"]["controls"]["items"]["enum"],
                    "start_id": "s1", "initial_step": self.compass_step, "hypothesis": "portfolio: compass refinement"}
        elif arm == "cmaes":
            restart = not self.cmaes_started or self.cmaes_stall >= 2
            if restart:
                self.cmaes_started, self.cmaes_stall = True, 0
            plan = {"operation": "global_batch", "engine": "cmaes", "size": self.batch, "start_id": "s1",
                    "sigma": 0.2, "restart": restart, "hypothesis": "portfolio: CMA-ES batch"}
        elif arm == "ga":
            plan = {"operation": "global_batch", "engine": "ga", "size": self.batch, "start_id": "s1",
                    "sigma": 0.2, "restart": False, "hypothesis": "portfolio: GA batch"}
        else:
            plan = {"operation": "space_filling_batch", "size": self.sobol_batch, "hypothesis": "portfolio: Sobol exploration"}
        self.pending = (arm, best)
        return plan, {"policy": self.kind, "model_calls": 0, "arm": arm,
                      "credit": {a: round(sum(v) / len(v), 6) if v else None for a, v in self.credit.items()}}
