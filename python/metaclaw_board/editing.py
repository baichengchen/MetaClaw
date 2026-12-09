"""Board edit pipeline: plan a candidate, check it, accept it as a revision.

plan   -> build the candidate on the lossless tree (optionally KiCad zone refill),
          measure every check on the candidate geometry and compare KiCad's DRC
          of the candidate with the base revision's; nothing is stored on disk.
check  -> the KiCad comparison of a candidate: the one its plan made, else a
          KiCad DRC run on the candidate now.
accept -> requires passing geometry checks and a passing (or explicitly waived)
          KiCad comparison; writes a new revision with its change record. A
          candidate whose base is no longer the head is refused (409) unless
          the caller asks for a branch from that base.

One KiCad pass per plan. With ``zones`` ``refill`` the plan's own
``kicad-cli pcb drc --refill-zones --save-board`` run reports on the board it
saves; when that saved text equals the candidate text, its report is the
candidate's DRC report. Otherwise (and with ``zones`` ``fixed``) one plain
``kicad-cli pcb drc`` runs on the candidate text. The base revision's DRC
report is kept per revision and computed in the background (``prewarm``) when a
board is opened and after every accept, restore and undo.

Per-revision values (parsed document, board, scene, silkscreen, baseline DRC,
net region, ground profiles) go through one single-flight memo
(:class:`prewarm.Flights`): revision texts never change, so the revision id is
the key, and a request that needs a value still being computed waits for it.

What the page asks for after Accept is prepared from the candidate, because
the revision an accept writes has exactly the candidate's text: its document
(only the top-level items that differ from the base are parsed), board, merged
copper per layer and comparison with the base are computed in the background
once the plan has answered, or by the first request that needs them, and are
the accepted revision's own. Drawings (``revision-layer``) and comparisons
(``revision-compare``) are kept per revision. Background steps wait for a
quiet moment between requests (``prewarm.Gate``); none of this changes a
result.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import secrets
from threading import RLock
import time

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from . import checks, coplanar, edit, geom, impedance, placement, ports as P, region as R
from .board import Board
from .objects import component as component_row
from .prewarm import Flights
from .revisions import ROOT_ID, RevisionError
from . import settings as S

# WEB-041: port objects (ports.py) are added, changed and removed through the same candidates and revisions.
PORT_OPERATIONS = ("add_port", "edit_port", "remove_port")
OPERATIONS = ("set_track_width", "add_mounting_hole", "remove_added", "impedance_target", "mounting_holes_per_edge",
              "set_via_drill_and_size", "add_stitching_via", "remove_net_vias", "move_component") + PORT_OPERATIONS
ZONES = ("fixed", "refill")
HOLE_OPERATIONS = ("add_mounting_hole", "mounting_holes_per_edge")
SCHEMA = "metaclaw.board-edit-candidate/1"
READBACK_Z0_OHM = 0.1          # candidate readback agrees with the plan within this Z0 ...
READBACK_GAP_MM = 0.02         # ... and this gap per side (KiCad pours 0.5 um beyond the clearance)
TIMING_SCHEMA = "metaclaw.board-timing/1"
PHASES = ("prepare", "solve", "edit", "kicad", "splice", "candidate_geometry", "checks", "drc_compare", "summary")
POOL_WORKERS = 8               # threads for the segments of a solve pass and the plan's own KiCad run
AHEAD_LIMIT = 64               # accepted revisions that remember the candidate they came from
# Via minimums of the board's project file (board.design_settings.rules), with KiCad 10's own
# values when the board has no project: {project key: (check name, default mm)}.
VIA_RULES = {"min_via_annular_width": ("annular_ring", 0.1), "min_via_diameter": ("via_diameter", 0.5),
             "min_through_hole_diameter": ("via_drill", 0.3)}
DEFAULT_VIA_MM = (0.6, 0.3)    # pad and drill of a stitching via on a board that has no via to copy
STITCH_LAYERS = 2              # a stitching via joins copper of its net on at least this many layers
_HOW = {"ready": 0, "waited": 1, "computed": 2}


class Timing:
    """Measured wall time of one plan or check (``time.perf_counter`` laps; nothing is estimated).

    ``lap(phase)`` gives the time since the previous lap to ``phase``. ``kicad``
    lists the kicad-cli processes that ran during the call with their own run
    time. ``caches`` says per cached value whether it was ``ready``, ``waited``
    for (being computed in the background) or ``computed`` in this call.
    """

    def __init__(self, holes=False):
        self.started = self._mark = time.perf_counter()
        self.names = tuple("placement" if holes and name == "solve" else name for name in PHASES)
        self.seconds = dict.fromkeys(self.names, 0.0)
        self.kicad, self.caches, self.baseline = [], {}, None

    def lap(self, phase):
        now = time.perf_counter()
        self.seconds["placement" if phase == "solve" and "placement" in self.seconds else phase] += now - self._mark
        self._mark = now

    def cache(self, label, how):
        if _HOW[how] >= _HOW.get(self.caches.get(label), -1):
            self.caches[label] = how

    def ran(self, purpose, seconds):
        self.kicad.append({"purpose": purpose, "seconds": round(seconds, 3)})

    def json(self):
        return {"schema": TIMING_SCHEMA, "total_seconds": round(time.perf_counter() - self.started, 3),
                "phases": [{"phase": name, "seconds": round(self.seconds[name], 3)} for name in self.names],
                "kicad": list(self.kicad), "baseline_drc": self.baseline, "caches": dict(self.caches)}


class EditRefused(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _num(args, key, low, high, default=None):
    value = args.get(key, default)
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise EditRefused(f"{key} must be a finite number in [{low}, {high}]")
    return float(value)


def _text(args, key, default=None):
    value = args.get(key, default)
    if not isinstance(value, str) or not value or len(value) > 4096:
        raise EditRefused(f"{key} must be a nonempty string")
    return value


def _choice(args, key, options, default):
    value = args.get(key, default)
    if value not in options:
        raise EditRefused(f"{key} must be one of {', '.join(options)}")
    return value


def _flag(args, key, default=False):
    value = args.get(key, default)
    if type(value) is not bool:
        raise EditRefused(f"{key} must be a boolean")
    return value


def _refusals(rows):
    out = []
    for r in rows:
        if not r["passed"]:
            near = (r.get("nearest") or {}).get("label") or (r.get("nearest") or {}).get("id") or "n/a"
            what = r["object"].get("id") or r["object"].get("position_mm")
            if r.get("counted"):                 # a check that counts, not one that measures
                out.append(f"{r['check']} for {r['object']['kind']} {what}: {r['note']}")
                continue
            out.append(f"{r['check']} for {r['object']['kind']} {what}: measured {r['measured_mm']} mm, "
                       f"rule {r['rule_mm']} mm ({r['rule_source']}); nearest {near}")
    return out


def _area(geometry):
    return round(geometry.area, 6) if geometry is not None else 0.0


def _shifted(report, ids, dx, dy):
    """A KiCad DRC report with the items in ``ids`` located (dx, dy) mm further.

    KiCad names a violation by its items and where they are. After a move, a
    violation the moved object already had (a library note, an unrouted pad) is
    reported at the new place: comparing against the base report read this way
    matches it, so only what the move itself causes counts as new.
    """
    def located(item):
        pos = item.get("pos")
        if item.get("uuid") not in ids or not isinstance(pos, dict):
            return item
        return {**item, "pos": {**pos, "x": float(pos.get("x", 0.0)) + dx, "y": float(pos.get("y", 0.0)) + dy}}
    out = dict(report)
    for key in ("violations", "unconnected_items"):
        if report.get(key):
            out[key] = [{**v, "items": [located(i) for i in v.get("items") or []]} for v in report[key]]
    return out


def _counted(name, obj, passed, source, note, nearest=None, **extra):
    """A check row that counts objects instead of measuring a distance (same keys as ``checks._check``)."""
    return {"check": name, "object": obj, "measured_mm": None, "rule_mm": None, "rule_source": source,
            "passed": bool(passed), "nearest": nearest, "note": note, "counted": True, **extra}


def _no_worse(rows, base_rows):
    """A violation the base revision already has may remain but must not get worse (as ``checks.track_checks``)."""
    for row, base in zip(rows, base_rows):
        if base["passed"] or row["check"] != base["check"]:
            continue
        if base["measured_mm"] is not None and row["measured_mm"] is not None:
            row["pre_existing_mm"] = base["measured_mm"]
            row["passed"] = row["measured_mm"] >= base["measured_mm"] - 1e-6
            row["rule_source"] += "; pre-existing violation must not get worse"
        elif row.get("counted") and base.get("counted") and not row["passed"]:
            row["passed"] = True
            row["rule_source"] += "; already so in the base revision"
    return rows


def _object_rows(scene, obj, copper, drills=(), keepout=None, skip=lambda item: False):
    """Clearance rows of one edited object on ``scene``.

    ``copper`` lists its copper as (net, layer, core, radius), the shape being the core
    grown by the radius; ``drills`` its drilled holes as (centre, radius). The rows are
    the worst case over all of them: other-net copper, other-net holes, the board edge,
    hole to hole and, with ``keepout`` (shape, layers, kinds), rule areas. The row set
    depends only on which arguments are given, so two calls for one object line up.
    """
    r = scene.rules
    best = hole = edge = None
    for net, layer, core, radius in copper:
        c, h, (e, _) = checks.track_gaps(scene, net, layer, core, radius, skip)
        if c is not None and (best is None or c[0] - c[1] < best[0] - best[1]):
            best = c
        if h is not None and (hole is None or h[0] < hole[0]):
            hole = h
        edge = e if edge is None else min(edge, e)
    rows = []
    if best is None:
        rows.append(checks._check("copper_clearance", obj, None, r["clearance_mm"], r.sources["clearance_mm"], None,
                                  note=f"no other-net copper within {checks.SEARCH_MM} mm"))
    else:
        rows.append(checks._check("copper_clearance", obj, best[0], best[1], best[2], best[3].json()))
    if hole is None:
        rows.append(checks._check("hole_clearance", obj, None, r["hole_clearance_mm"],
                                  r.sources["hole_clearance_mm"], None,
                                  note=f"no other-net hole within {checks.SEARCH_MM} mm"))
    else:
        rows.append(checks._check("hole_clearance", obj, hole[0], r["hole_clearance_mm"],
                                  r.sources["hole_clearance_mm"], hole[1].json()))
    rows.append(checks._check("edge_clearance", obj, edge, r["copper_edge_clearance_mm"],
                              r.sources["copper_edge_clearance_mm"], {"kind": "board_edge", "id": "Edge.Cuts"}))
    drilled = None
    for core, radius in drills:
        for i in scene.hole_tree.query(core, predicate="dwithin", distance=radius + checks.SEARCH_MM):
            item = scene.holes[i]
            if skip(item):
                continue
            gap = core.distance(item.core) - radius - item.radius
            if drilled is None or gap < drilled[0]:
                drilled = (gap, item)
    rows.append(checks._check("hole_to_hole", obj, drilled[0] if drilled else None, r["hole_to_hole_mm"],
                              r.sources["hole_to_hole_mm"], drilled[1].json() if drilled else None))
    if keepout is not None:
        shape, layers, kinds = keepout
        hits = scene.keepout_hits(shape, layers, kinds) if shape is not None else []
        rows.append(checks._check("keepout", obj, 0.0 if hits else None, 0.0,
                                  "rule areas that forbid " + " or ".join(sorted(kinds)) + " here",
                                  {"kind": "rule_area", "id": hits[0]["id"], "label": hits[0]["label"]} if hits
                                  else None, passed=not hits))
    return rows


class Editor:
    def __init__(self, store, scratch, kicad_cli=None, gate=None, *, opened=None):
        self.store, self.scratch, self.cli = store, scratch, kicad_cli
        self.gate = gate              # prewarm.Gate of the service: background steps wait for a quiet moment
        self.candidates = OrderedDict()
        self._ahead = OrderedDict()   # revision id -> id of the candidate it was accepted from
        self._flights = Flights()
        if opened is not None:
            document, board = opened
            self._flights.get(("doc", ROOT_ID), lambda: document)
            self._flights.get(("board", ROOT_ID), lambda: board)
        self._seconds = {}            # ("silk", revision) -> measured seconds of the run that produced it
        self._pool = None
        self._lock = RLock()

    # ---- caches -----------------------------------------------------------
    def _retain(self, cache, key, value):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > S.CACHE_SIZE:
            cache.popitem(last=False)
        return value

    def _fetch(self, label, key, make, note=None):
        value, how, _ = self._flights.fetch(key, make)
        if note is not None:
            note.cache(label, how)
        return value

    def _executor(self):
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=POOL_WORKERS, thread_name_prefix="board-plan")
            return self._pool

    def project(self):
        """``{"project": bytes}`` of the opened board's project file (``board.kicad_pro`` beside it),
        or ``{}`` when it has none: the keyword arguments of ``checks.run_drc``.

        Every revision is checked with the opened board's project: KiCad's DRC referee gets it
        beside the board it checks, as the checks here read it (checks.design_rules).
        """
        path = self.store.original.with_suffix(".kicad_pro")
        try:
            return {"project": path.read_bytes()} if path.is_file() else {}
        except OSError:
            return {}

    def text(self, revision):
        try:
            return self.store.text(revision)
        except RevisionError as exc:
            raise EditRefused(str(exc), 404) from exc

    def _parent(self, revision):
        """The parent revision id, or None for the opened board."""
        try:
            return self.store.record(revision).get("parent")
        except (RevisionError, OSError, ValueError):
            return None

    def _accepted(self, revision):
        """The retained candidate entry ``revision`` was accepted from in this process, or None."""
        entry = self.candidates.get(self._ahead.get(revision))
        return entry if entry is not None and entry["candidate"].get("accepted") == revision else None

    @staticmethod
    def _parse(text, base):
        """The frozen document of ``text``; with the ready document of the parent, only what changed is parsed."""
        doc = edit.Document.from_base(base, text) if base is not None else None
        return doc if doc is not None else edit.Document(text).freeze(text)

    def document(self, revision, note=None):
        """The parsed, read-only document of ``revision``; edit a ``fork()`` of it."""
        def make():
            entry = self._accepted(revision)
            if entry is not None:                  # the candidate's text is the revision's text
                return self._ahead_doc(entry)
            parent = self._parent(revision)
            return self._parse(self.text(revision), self._flights.peek(("doc", parent)) if parent else None)
        return self._fetch("document", ("doc", revision), make, note)

    def board(self, revision, note=None):
        def make():
            doc = self.document(revision)          # one parse per revision serves the document and the board
            entry = self._accepted(revision)
            if entry is not None:
                base = self._ahead_board(entry)
            else:
                # Items read from nodes the parent's ready board shares are taken over (Board.from_tree).
                parent = self._parent(revision)
                base = self._flights.peek(("board", parent)) if parent else None
            return Board.from_tree(self.store.path(revision), doc.root, doc.tail, base)
        return self._fetch("board", ("board", revision), make, note)

    def copper(self, revision):
        """``geom.CopperIndex`` of ``revision``: its merged copper per layer, computed layer by layer."""
        def make():
            entry = self._accepted(revision)
            if entry is not None:
                return self._ahead_copper(entry)
            board = self.board(revision)
            parent = self._parent(revision)
            return geom.CopperIndex(board, self._flights.peek(("copper", parent)) if parent else None)
        return self._flights.get(("copper", revision), make)

    # ---- a candidate's revision, ahead of its accept ----------------------------
    # The revision an accept writes has exactly the candidate's text, so its document, board, copper
    # and comparison with the base are computed from the candidate (in the background after the plan,
    # or by the first request that needs them) and become the revision's own on accept.
    def _ahead_doc(self, entry):
        cand = entry["candidate"]
        return self._flights.get(("ahead-doc", cand["id"]),
                                 lambda: self._parse(entry["text"], self.document(cand["base"])))

    def _ahead_board(self, entry):
        cand = entry["candidate"]

        def make():
            doc = self._ahead_doc(entry)
            return Board.from_tree(self.store.path(cand["base"]), doc.root, doc.tail, self.board(cand["base"]))
        return self._flights.get(("ahead-board", cand["id"]), make)

    def _ahead_copper(self, entry):
        cand = entry["candidate"]
        return self._flights.get(("ahead-copper", cand["id"]), lambda: geom.CopperIndex(
            self._ahead_board(entry), self.copper(cand["base"])))

    def _ahead_compare(self, entry):
        cand = entry["candidate"]
        return self._flights.get(("ahead-compare", cand["id"]), lambda: self._compare_docs(
            self.document(cand["base"]), self.board(cand["base"]), self._ahead_doc(entry), self._ahead_board(entry)))

    def _look_ahead(self, identity):
        """Compute in the background what the page asks for right after ``identity`` is accepted."""
        def chain():
            entry = self.candidates.get(identity)
            if entry is None:
                return
            cand = entry["candidate"]
            drc = cand["kicad_drc"]
            if not cand["admissible"] or (drc is not None and drc.get("run") and not drc.get("passed")):
                return                             # cannot be accepted as it is
            deadline = self._deadline()
            steps = [lambda: self._ahead_doc(entry), lambda: self._ahead_board(entry),
                     lambda: self._ahead_compare(entry)]
            layers = list(self.board(cand["base"]).copper_layers)
            # The base's unions first: the candidate takes over those of every net the edit left alone.
            steps += [lambda layer=layer: self.copper(cand["base"]).paths(layer) for layer in layers]
            steps += [lambda layer=layer: self._ahead_copper(entry).paths(layer) for layer in layers]
            for step in steps:
                self._quiet(deadline)
                if identity not in self.candidates or cand.get("accepted"):
                    return                         # dropped, or accepted: requests compute what they need
                step()
        self._flights.spawn(chain)

    def _deadline(self):
        return self.gate.deadline() if self.gate is not None else None

    def _quiet(self, deadline):
        """Background steps that only save time later wait until no request is being answered."""
        if self.gate is not None:
            self.gate.wait_quiet(deadline)
        if self._flights.closed:
            raise RuntimeError("The board service is closing")      # ends the background chain

    def silk(self, revision, note=None):
        """Silkscreen plotted by KiCad for ``revision``; None without kicad-cli."""
        if not self.cli:
            return None
        value, how, _ = self._flights.fetch(("silk", revision), lambda: self._silk_run(revision))
        if note is not None:
            note.cache("silk", how)
            if how != "ready":
                note.ran("silkscreen_svg", self._seconds.get(("silk", revision), 0.0))
        return value

    def _silk_run(self, revision):
        start = time.perf_counter()
        plot = checks.run_silkscreen(self.cli, self.text(revision), self.scratch)
        self._seconds[("silk", revision)] = time.perf_counter() - start
        return plot

    def _scene_key(self, revision, rules, ground, silk):
        return ("scene", revision, json.dumps(rules.to_json(), sort_keys=True), tuple(ground), bool(silk))

    def scene(self, revision, rules, ground, silk=False, note=None):
        """Measured scene; ``silk`` adds KiCad's silkscreen plot (needed only for holes)."""
        def make():
            plot = self.silk(revision, note) if silk else None
            board = self.board(revision)
            # The two scenes of a revision differ only in the silkscreen plot: take the items of the other one.
            other = self._flights.peek(self._scene_key(revision, rules, ground, not silk))
            if other is not None and other.board is board:
                return checks.Scene.derived(other, board, (), plot)
            # A ready scene of the parent revision: only the items of the nodes the edit replaced are
            # collected again (the revision's board shares every other node with the parent's board).
            parent = self._parent(revision)
            for with_plot in ((silk, not silk) if parent else ()):
                base = self._flights.peek(self._scene_key(parent, rules, ground, with_plot))
                if base is not None:
                    return checks.Scene.derived(base, board, (), plot)
            return checks.Scene(board, rules, ground, plot)
        return self._fetch("scene", self._scene_key(revision, rules, ground, silk), make, note)

    def region(self, revision, net, note=None):
        """``region.extract`` of ``net`` on ``revision`` (one per revision and net)."""
        return self._fetch("region", ("region", revision, net), lambda: R.extract(self.board(revision), net), note)

    def profiles(self, revision, rules, ground, net, layer, note=None):
        """{track uuid: same-layer ground profile} of ``net`` on ``layer``, measured on the revision's scene."""
        def make():
            tracks = [t for t in self.board(revision).tracks if t.net == net and t.layer == layer]
            return impedance.segment_profiles(self.scene(revision, rules, ground), self.region(revision, net),
                                              layer, tracks)
        key = ("profiles", revision, json.dumps(rules.to_json(), sort_keys=True), tuple(ground), net, layer)
        return self._fetch("profiles", key, make, note)

    def _baseline_run(self, revision):
        # A revision with zones KiCad never filled (a created board, WEB-041) is checked as KiCad's DRC dialog
        # checks it by default: after a refill. Otherwise the first refill's own findings (an isolated ground
        # pour of a board without parts) would count as new against every candidate that fills the zones.
        refill = bool(self.board(revision).unfilled_zones)
        run = checks.run_drc(self.cli, self.text(revision), self.scratch, refill, **self.project())
        run["cli"] = self.cli
        run["refilled"] = refill
        return run

    def base_drc(self, revision):
        """KiCad's DRC of the exact revision text (no refill, unless the revision has unfilled zones); one run
        per revision, shared by every caller."""
        return self._flights.get(("drc", revision), lambda: self._baseline_run(revision))

    def _baseline(self, revision, timing=None, before="ready"):
        """The baseline entry; ``before`` is the flight's state when the calling plan or check began."""
        entry, how, waited = self._flights.fetch(("drc", revision), lambda: self._baseline_run(revision))
        if timing is not None:
            source = "prewarmed" if before == "ready" else "waited" if before == "running" else "computed_in_plan"
            timing.baseline = {"revision": revision, "source": source, "seconds": round(entry["seconds"], 3),
                               "waited_seconds": round(waited, 3)}
            if source != "prewarmed" and not any(k["purpose"] == "baseline_drc" for k in timing.kicad):
                timing.ran("baseline_drc", entry["seconds"])
        return entry

    def _verdict(self, base, text, edited, run, timing=None, before="ready", moved=None):
        """KiCad comparison of a candidate: ``run`` is the DRC run whose report is on exactly ``text``.

        ``moved`` is (ids, dx, dy) of objects the edit translated: the base report is read with
        those items at their new place (:func:`_shifted`).
        """
        entry = self._baseline(base, timing, before)
        if entry.get("kicad_version") != run.get("kicad_version") or entry.get("cli") != self.cli:
            # A baseline from another KiCad could be stale: compute it again before comparing.
            self._flights.forget(("drc", base))
            entry = self._baseline(base, timing, "absent")
        if timing is not None:
            timing.lap("kicad")
        report = _shifted(entry["report"], *moved) if moved else entry["report"]
        result = checks.compare_drc(report, run["report"], edited)
        result.update(run=True, kicad_version=run["kicad_version"], command=run["command"])
        return result

    # ---- background precompute ------------------------------------------------
    def prewarm(self, revision=None, net=None, layer=None):
        """Start computing what a plan on ``revision`` (default: the head) needs; returns at once.

        KiCad's baseline DRC and silkscreen plot start first (processes), then
        document, board, scene and, with ``net`` and ``layer``, the net's
        region and ground profiles, one after another on one thread. Nothing
        is computed twice: a request that needs one of them waits for it.
        """
        try:
            head = revision or self.store.head()
            if not self.store.exists(head):
                return self.prewarm_state(head)
            if self.cli:
                self._flights.start(("drc", head), lambda: self._baseline_run(head))
                self._flights.start(("silk", head), lambda: self._silk_run(head))

            def chain():
                # Each step waits for a quiet moment: precompute beside a request slows that request.
                deadline = self._deadline()
                self._quiet(deadline)
                board = self.board(head)
                self.document(head)
                rules = checks.design_rules(self.store.original)
                ground = R.guess_reference(board)
                self._quiet(deadline)
                self.scene(head, rules, ground)
                if isinstance(net, str) and net and net not in ground:
                    self._quiet(deadline)
                    self.region(head, net)
                    if isinstance(layer, str) and layer:
                        for profile in self.profiles(head, rules, ground, net, layer).values():
                            if profile is not None:
                                profile.models_refill()      # builds the pour the width solve refills
                if self.cli:
                    self._quiet(deadline)
                    self.scene(head, rules, ground, silk=True)
                # Last: the head's copper, which the drawing of the next accepted revision starts from.
                for name in board.copper_layers:
                    self._quiet(deadline)
                    self.copper(head).paths(name)
            self._flights.spawn(chain)
            return self.prewarm_state(head)
        except Exception:                 # precompute is an optimisation; a request computes what it needs
            return None

    def prewarm_state(self, revision=None):
        head = revision or self.store.head()
        state = self._flights.state_of
        return {"revision": head, "items": {"drc": state("drc", head), "silk": state("silk", head),
                                            "board": state("board", head), "scene": state("scene", head),
                                            "document": state("doc", head)}}

    def prewarm_route(self, payload):
        """``edit-prewarm``: start the precompute for the head revision; optional page selection {kind, id, layer?}."""
        if set(payload) - {"selection"}:
            raise EditRefused("Unknown edit-prewarm fields")
        selection = payload.get("selection") or {}
        if not isinstance(selection, dict):
            raise EditRefused("selection must be an object {kind, id, layer?}")
        net, layer = None, selection.get("layer")
        if selection.get("kind") == "net" and isinstance(selection.get("id"), str):
            net = selection["id"]
        elif selection.get("kind") == "track" and isinstance(selection.get("id"), str):
            track = next((t for t in self.board(self.store.head()).tracks if t.uuid == selection["id"]), None)
            net, layer = (track.net, track.layer) if track is not None else (None, None)
        state = self.prewarm(net=net, layer=layer if isinstance(layer, str) else None)
        if state is None:
            state = self.prewarm_state()
        return {"ok": True, "revision": state["revision"], "state": state}

    def stop(self):
        """Accept no more background work and drop what has not started; returns at once."""
        self._flights.close(0.0)

    def close(self, timeout=0.2, terminate=True):
        """Stop background work.

        ``terminate`` is the service shutdown: it ends the kicad-cli processes running in
        this scratch folder (shared by the service's boards) and lets none start there again.
        """
        if terminate:
            checks.terminate_live(self.scratch, closing=True)
        self._flights.close(timeout)
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    # ---- plan ---------------------------------------------------------------
    def plan(self, payload):
        if set(payload) - {"operation", "arguments", "base", "rules", "ground_nets"}:
            raise EditRefused("Unknown edit-plan fields")
        operation = payload.get("operation")
        if operation not in OPERATIONS:
            raise EditRefused("operation must be one of " + ", ".join(OPERATIONS))
        timing = Timing(holes=operation in HOLE_OPERATIONS)
        args = payload.get("arguments", {})
        if not isinstance(args, dict):
            raise EditRefused("arguments must be an object")
        base = payload.get("base", self.store.head())
        if not isinstance(base, str) or not self.store.exists(base):
            raise EditRefused(f"Base revision {base!r} does not exist", 404)
        if "rules" in payload and not isinstance(payload["rules"], dict):
            raise EditRefused("rules must be an object of rule overrides in mm")
        try:
            rules = checks.design_rules(self.store.original, payload.get("rules"))
        except ValueError as exc:
            raise EditRefused(str(exc)) from exc
        baseline = "absent"
        if self.cli:
            # A baseline that is not ready runs beside the solve and the plan's KiCad pass, never after them.
            baseline = self._flights.state(("drc", base))
            self._flights.start(("drc", base), lambda: self._baseline_run(base))
        board = self.board(base, timing)
        ground = payload.get("ground_nets", R.guess_reference(board))
        if not isinstance(ground, list) or any(not isinstance(g, str) for g in ground):
            raise EditRefused("ground_nets must be a list of net names")
        doc = self.document(base, timing).fork()
        silk = operation in HOLE_OPERATIONS
        if not silk:
            timing.caches["silk"] = "not_needed"
        ctx = {"base": base, "board": board, "rules": rules, "ground": ground, "doc": doc, "timing": timing,
               "baseline": baseline, "scene": self.scene(base, rules, ground, silk=silk, note=timing)}
        for label in ("region", "profiles"):
            timing.caches.setdefault(label, "not_needed")
        # A scene with the plot that was ready had its plot ready too; without kicad-cli there is none.
        timing.caches.setdefault("silk", "ready" if self.cli else "not_needed")
        timing.lap("prepare")
        try:
            built = getattr(self, "_" + operation)(ctx, args)
        except (edit.EditError, ValueError) as exc:
            if isinstance(exc, EditRefused):
                raise
            raise EditRefused(str(exc)) from exc
        return self._finalize(ctx, operation, args, **built)

    def _set_track_width(self, ctx, args):
        if set(args) - {"net", "layer", "width_mm", "segments", "zones"}:
            raise EditRefused("Unknown set_track_width arguments")
        net, layer = _text(args, "net"), _text(args, "layer")
        width = _num(args, "width_mm", edit.MIN_WIDTH_MM, edit.MAX_WIDTH_MM)
        changes = edit.set_track_width(ctx["doc"], net, layer, width, args.get("segments"))
        if not changes:
            raise EditRefused("Every chosen segment already has that width")
        return {"changes": changes, "zones": _choice(args, "zones", ZONES, "fixed")}

    def _impedance_target(self, ctx, args):
        if set(args) - {"net", "layer", "target_ohm", "segments", "zones"}:
            raise EditRefused("Unknown impedance_target arguments")
        net, layer = _text(args, "net"), _text(args, "layer")
        target = _num(args, "target_ohm", 1, 500)
        zones = _choice(args, "zones", ZONES, "fixed")
        board, timing = ctx["board"], ctx["timing"]
        region = self.region(ctx["base"], net, timing)
        if layer not in region.ref_of:
            raise EditRefused(f"Net {net!r} has no copper on {layer}")
        ground = set(ctx["ground"])
        skip = (lambda item: item.kind == "zone_fill" and item.net in ground) if zones == "refill" else (
            lambda item: False)
        profiles = self.profiles(ctx["base"], ctx["rules"], ctx["ground"], net, layer, timing)
        changes = []

        def decided(widths):
            # The widths are final: write them, and let the plan's KiCad pass start while the
            # solver still writes its per-segment rows.
            table = edit.tracks(ctx["doc"])
            for identity, old, new in widths:
                if abs(new - old) > 1e-12:
                    changes.extend(edit.set_track_width(ctx["doc"], net, layer, new, [identity], table))
            if changes:                    # a plan that changes no width has no candidate to referee
                self._start_kicad(ctx, zones)
        result = impedance.solve(board, ctx["scene"], region, net, layer, target, args.get("segments"), skip,
                                 zones=zones, profiles=profiles, pool=self._executor(), on_widths=decided)
        timing.lap("solve")
        if not changes:
            raise EditRefused(self._nothing_to_change(net, layer, target, result))
        return {"changes": changes, "zones": zones, "results": result, "region": region}

    @staticmethod
    def _nothing_to_change(net, layer, target, result):
        """Why an impedance plan leaves every chosen segment at its present width."""
        rows = result["segments"]
        reached = [r for r in rows if r["outcome"] == "target reached"]
        held = [r for r in rows if r["outcome"] != "target reached"]
        parts = []
        if reached:
            parts.append(f"{len(reached)} already {'has' if len(reached) == 1 else 'have'} the width the line model "
                         f"needs for {target:g} ohm, to the {impedance.GRID_MM * 1000:g} um width grid")
        if held:
            def why(r):
                limit = (r.get("limited_by") or [None])[0]
                near = (limit or {}).get("nearest") or {}
                what = near.get("label") or " ".join(str(v) for v in (near.get("kind"), (near.get("id") or "")[:8]) if v)
                by = (f" by {what} (gap {limit['measured_mm_at_final_width']} mm, rule {limit['rule_mm']} mm)"
                      if limit else f" ({r['outcome']})")
                return f"{r['segment'][:8]} at {r['new_width_mm']} mm / {r['new_z0_ohm']} ohm{by}"
            parts.append(f"{len(held)} cannot move closer: " + "; ".join(why(r) for r in held[:4])
                         + (f"; and {len(held) - 4} more" if len(held) > 4 else ""))
        return (f"Nothing to change on {net} {layer} for {target:g} ohm: every chosen segment keeps its present "
                f"width ({len(rows)} segment{'' if len(rows) == 1 else 's'}; " + "; ".join(parts)
                + "). No candidate was planned")

    def _add_mounting_hole(self, ctx, args):
        if set(args) - {"x_mm", "y_mm", "plated", "net", "ground_copper", "zones", "reference", "library_link"}:
            raise EditRefused("Unknown add_mounting_hole arguments")
        spec, policy, zones = self._hole(ctx, args)
        x, y = _num(args, "x_mm", -1e5, 1e5), _num(args, "y_mm", -1e5, 1e5)
        reference = args.get("reference")
        if reference is not None:
            _text(args, "reference")
        change = edit.add_mounting_hole(ctx["doc"], x, y, spec, reference)
        change["ground_copper"], change["zones"] = policy, zones
        return {"changes": [change], "zones": zones, "holes": [(change, spec, policy)]}

    def _hole(self, ctx, args):
        plated = _flag(args, "plated", False)
        net = args.get("net", ctx["ground"][0] if plated and ctx["ground"] else None)
        if plated and (not isinstance(net, str) or not net):
            raise EditRefused("A plated mounting hole needs net (no ground net was found)")
        spec = edit.hole_spec(plated=plated, net=net, library_link=_flag(args, "library_link", False))
        default = "bond" if plated and net in ctx["ground"] else "clear"
        policy = _choice(args, "ground_copper", ("bond", "clear"), default)
        if policy == "bond" and not (plated and net in ctx["ground"]):
            raise EditRefused("ground_copper bond requires a plated pad on a ground net")
        return spec, policy, _choice(args, "zones", ZONES, "refill")

    def _mounting_holes_per_edge(self, ctx, args):
        allowed = {"plated", "net", "ground_copper", "zones", "step_mm", "inset_mm", "inset_search_mm",
                   "margin_mm", "edges", "library_link"}
        if set(args) - allowed:
            raise EditRefused("Unknown mounting_holes_per_edge arguments")
        spec, policy, zones = self._hole(ctx, args)
        edges = args.get("edges")
        if edges is not None and (not isinstance(edges, list) or any(type(e) is not int for e in edges)):
            raise EditRefused("edges must be a list of edge indices")
        result = placement.place(ctx["scene"], spec, policy, zones, step_mm=_num(args, "step_mm", 0.05, 5, 0.25),
                                 inset_mm=args.get("inset_mm"), edges=edges,
                                 inset_search_mm=_num(args, "inset_search_mm", 0, 50, 0.0),
                                 margin_mm=_num(args, "margin_mm", 0, 10, 0.0))
        ctx["timing"].lap("placement")
        changes, holes, taken = [], [], set()
        known = edit.references(ctx["doc"])          # read once; kept in step as holes are added
        for row in result["edges"]:
            if row["refused"]:
                continue
            ref = edit.next_reference(ctx["doc"], taken=taken, known=known)
            taken.add(ref)
            change = edit.add_mounting_hole(ctx["doc"], row["position_mm"][0], row["position_mm"][1], spec, ref,
                                            known=known)
            change["ground_copper"], change["zones"], change["edge"] = policy, zones, row["edge"]
            row["object_id"], row["reference"] = change["id"], ref
            changes.append(change)
            holes.append((change, spec, policy))
        if not changes:
            raise EditRefused("No edge has a legal mounting-hole position: " + "; ".join(
                f"edge {r['edge']}: {r.get('refusal')}" for r in result["edges"]))
        return {"changes": changes, "zones": zones, "results": result, "holes": holes}

    def _remove_added(self, ctx, args):
        if set(args) - {"object_id", "zones"}:
            raise EditRefused("Unknown remove_added arguments")
        identity = _text(args, "object_id")
        added = {}
        for rec in reversed(self.store.chain(ctx["base"])):
            for change in rec.get("objects_changed") or []:
                if change.get("change") == "added":
                    added[change["id"]] = change
                elif change.get("change") == "removed":
                    added.pop(change["id"], None)
        if identity not in added:
            raise EditRefused(f"Object {identity} was not added by an earlier edit of this revision chain")
        zones = _choice(args, "zones", ZONES, added[identity].get("zones", "fixed"))
        change = edit.remove_object(ctx["doc"], identity)
        change.update(kind=added[identity]["kind"], reference=added[identity].get("reference"),
                      before=added[identity].get("after"))
        return {"changes": [change], "zones": zones}

    # ---- vias and components (WEB-038) -------------------------------------------
    # Like every operation above, these only build a candidate: ``_finalize`` measures it with the
    # operation's ``measure`` and nothing is stored until the user's edit-accept.
    def via_rules(self):
        """{check name: (minimum mm, source)} for vias: the project's minimums, else KiCad 10's defaults."""
        try:
            data = json.loads(self.project().get("project", b"{}"))
            rules = ((data.get("board") or {}).get("design_settings") or {}).get("rules") or {}
        except (ValueError, AttributeError):
            rules = {}
        out = {}
        for key, (name, default) in VIA_RULES.items():
            value = rules.get(key) if isinstance(rules, dict) else None
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                out[name] = (float(value), f"board.kicad_pro board.design_settings.rules.{key}")
            else:
                out[name] = (default, checks.DEFAULT_SOURCE)
        return out

    @staticmethod
    def _via_obj(via):
        return {"kind": "via", "id": via.uuid, "net": via.net, "position_mm": [via.x, via.y],
                "size_mm": via.size, "drill_mm": via.drill}

    def _via_rows(self, scene, board, via, limits):
        """Checks of one via on ``scene``: clearances, drilled-hole spacing, rule areas and its own minimums."""
        centre = Point(via.x, via.y)
        layers = list(geom.via_layers(board, via))
        skip = (lambda item: item.id == via.uuid) if via.uuid else (lambda item: False)
        obj = self._via_obj(via)
        rows = _object_rows(scene, obj, [(via.net, layer, centre, via.size / 2) for layer in layers],
                            [(centre, via.drill / 2)], (centre.buffer(via.size / 2, 16), layers, {"vias"}), skip)
        measured = {"annular_ring": (via.size - via.drill) / 2, "via_diameter": via.size, "via_drill": via.drill}
        for name, value in measured.items():
            rows.append(checks._check(name, obj, value, limits[name][0], limits[name][1], None))
        return rows

    @staticmethod
    def _joined_layers(scene, board, via):
        """Copper layers on which other copper of the via's own net overlaps its pad."""
        centre, out = Point(via.x, via.y), []
        for layer in geom.via_layers(board, via):
            for item in scene.near(layer, centre, via.size / 2):
                if (item.net == via.net and item.id != via.uuid
                        and centre.distance(item.core) - item.radius - via.size / 2 <= checks.TOL):
                    out.append(layer)
                    break
        return out

    def _set_via_drill_and_size(self, ctx, args):
        if set(args) - {"vias", "net", "size_mm", "drill_mm", "zones"}:
            raise EditRefused("Unknown set_via_drill_and_size arguments")
        for key in ("size_mm", "drill_mm"):
            if key in args:
                _num(args, key, edit.MIN_VIA_MM, edit.MAX_VIA_MM)
        if "net" in args:
            _text(args, "net")
        zones = _choice(args, "zones", ZONES, "fixed")
        changes = edit.set_via_size(ctx["doc"], args.get("size_mm"), args.get("drill_mm"), args.get("vias"),
                                    args.get("net"))
        if not changes:
            raise EditRefused("Every chosen via already has that pad and drill")
        limits = self.via_rules()

        def measure(base_scene, scene, base_board, board, top):
            new, old = {v.uuid: v for v in board.vias}, {v.uuid: v for v in base_board.vias}
            rows = []
            for change in changes:
                rows += _no_worse(self._via_rows(scene, board, new[change["id"]], limits),
                                  self._via_rows(base_scene, base_board, old[change["id"]], limits))
            return rows, set()
        return {"changes": changes, "zones": zones, "measure": measure}

    def _add_stitching_via(self, ctx, args):
        if set(args) - {"x_mm", "y_mm", "net", "size_mm", "drill_mm", "zones"}:
            raise EditRefused("Unknown add_stitching_via arguments")
        x, y = _num(args, "x_mm", -1e5, 1e5), _num(args, "y_mm", -1e5, 1e5)
        net = args.get("net", ctx["ground"][0] if ctx["ground"] else None)
        if not isinstance(net, str) or not net:
            raise EditRefused("add_stitching_via needs net (no ground net was found)")
        zones = _choice(args, "zones", ZONES, "fixed")
        # The pad and drill of the net's own vias (the most common pair), else of the board's vias.
        present = [v for v in ctx["board"].vias if v.net == net] or list(ctx["board"].vias)
        pairs = {}
        for v in present:
            pairs[(v.size, v.drill)] = pairs.get((v.size, v.drill), 0) + 1
        size, drill = max(pairs, key=pairs.get) if pairs else DEFAULT_VIA_MM
        size = _num(args, "size_mm", edit.MIN_VIA_MM, edit.MAX_VIA_MM, size)
        drill = _num(args, "drill_mm", edit.MIN_VIA_MM, edit.MAX_VIA_MM, drill)
        change = edit.add_via(ctx["doc"], x, y, size, drill, net)
        change["zones"] = zones                  # what remove_added uses when this via is taken out again
        limits = self.via_rules()

        def measure(base_scene, scene, base_board, board, top):
            via = next(v for v in board.vias if v.uuid == change["id"])
            rows = self._via_rows(scene, board, via, limits)
            joined = self._joined_layers(scene, board, via)
            rows.append(_counted(
                "stitched_layers", self._via_obj(via), len(joined) >= STITCH_LAYERS,
                f"a stitching via joins copper of its net on at least {STITCH_LAYERS} layers",
                f"copper of {net} meets the via on {len(joined)} layer{'' if len(joined) == 1 else 's'}"
                + (f" ({', '.join(joined)})" if joined else "") + f"; {STITCH_LAYERS} are needed", layers=joined))
            return rows, set()
        return {"changes": [change], "zones": zones, "measure": measure}

    def _remove_net_vias(self, ctx, args):
        if set(args) - {"net", "vias", "zones"}:
            raise EditRefused("Unknown remove_net_vias arguments")
        net = _text(args, "net")
        zones = _choice(args, "zones", ZONES, "fixed")
        changes = edit.remove_vias(ctx["doc"], args.get("vias"), net)
        gone = {c["id"] for c in changes}

        def measure(base_scene, scene, base_board, board, top):
            rows = []
            for via in (v for v in base_board.vias if v.uuid in gone):
                layers = set(geom.via_layers(base_board, via))
                reach = via.size / 2 + checks.TOL
                ends = [t for t in base_board.tracks if t.net == via.net and t.layer in layers and min(
                    math.dist(t.start, (via.x, via.y)), math.dist(t.end, (via.x, via.y))) <= reach]
                rows.append(_counted(
                    "routed_tracks", self._via_obj(via), not ends,
                    "a via that a track ends on carries a route; removing it would open the net",
                    f"{len(ends)} track end{'' if len(ends) == 1 else 's'} of {via.net} on this via"
                    + ("; reroute or remove those tracks first" if ends else ""),
                    {"kind": "track", "id": ends[0].uuid, "label": f"track {ends[0].uuid[:8]} [{via.net}]",
                     "net": via.net, "layer": ends[0].layer} if ends else None, track_ends=len(ends)))
            return rows, set()
        return {"changes": changes, "zones": zones, "measure": measure}

    def _component_rows(self, scene, board, identity, own):
        """Checks of one footprint where it stands on ``scene``: pad clearances, drilled holes, courtyard, rule areas."""
        fp = next(f for f in board.footprints if f.uuid == identity)
        obj = {"kind": "component", "id": identity, "reference": fp.ref, "position_mm": [fp.x, fp.y]}
        copper, drills = [], []
        for pad in fp.pads:
            if pad.layers and (pad.kind != "np_thru_hole" or max(pad.w, pad.h) > pad.drill + 1e-9):
                core, radius = checks.pad_core(fp, pad)
                copper += [(pad.net, layer, core, radius) for layer in pad.layers if layer in scene.copper]
            if pad.drill > 0:
                drills.append((Point(geom.pad_center(fp.x, fp.y, fp.angle, pad.x, pad.y)), pad.drill / 2))
        outline = next((item.core for item in scene.components if item.id == identity), None)
        rows = _object_rows(scene, obj, copper, drills, (outline, list(board.copper_layers), {"footprints"}),
                            lambda item: item.id in own)
        worst, inside = None, True
        if outline is not None:
            for i in scene.component_tree.query(outline, predicate="intersects"):
                other = scene.components[i]
                area = 0.0 if other.id in own else outline.intersection(other.core).area
                if area > 1e-9 and (worst is None or area > worst[0]):
                    worst = (area, other)
            inside = bool(scene.outline.buffer(checks.TOL).covers(outline))
        rule = scene.rules
        rows.append(checks._check(
            "courtyard_overlap", obj, 0.0 if worst else None, rule["courtyard_clearance_mm"],
            rule.sources["courtyard_clearance_mm"] + "; component courtyard/body hulls must not overlap",
            worst[1].json() if worst else None, passed=not worst,
            overlap_mm2=round(worst[0], 6) if worst else 0.0))
        rows.append(_counted("inside_board", obj, inside, "the component outline stays inside the board outline",
                             "the component outline is inside the board" if inside
                             else "the component outline leaves the board outline",
                             None if inside else {"kind": "board_edge", "id": "Edge.Cuts"}))
        return rows

    def _move_component(self, ctx, args):
        if set(args) - {"component", "x_mm", "y_mm", "dx_mm", "dy_mm", "zones"}:
            raise EditRefused("Unknown move_component arguments")
        absolute, relative = {"x_mm", "y_mm"} & set(args), {"dx_mm", "dy_mm"} & set(args)
        if bool(absolute) == bool(relative) or (absolute and len(absolute) != 2):
            raise EditRefused("move_component needs x_mm and y_mm, or dx_mm and/or dy_mm")
        component = _text(args, "component")
        zones = _choice(args, "zones", ZONES, "fixed")
        if absolute:
            x, y = _num(args, "x_mm", -1e5, 1e5), _num(args, "y_mm", -1e5, 1e5)
        else:
            _, old_x, old_y = edit._position(edit.find_footprint(ctx["doc"], component))
            if old_x is None:
                raise EditRefused(f"Component {component} has no position in the file")
            x = old_x + _num(args, "dx_mm", -1e5, 1e5, 0.0)
            y = old_y + _num(args, "dy_mm", -1e5, 1e5, 0.0)
        change = edit.move_footprint(ctx["doc"], component, x, y)
        identity = change["id"]

        def measure(base_scene, scene, base_board, board, top):
            new = next(f for f in board.footprints if f.uuid == identity)
            old = next(f for f in base_board.footprints if f.uuid == identity)
            # The ids the scene gives this footprint and its pads (checks.Scene._footprint_ops).
            own = {identity} | {edit.node_uuid(node) or f"{identity}:{pad.number}:{k}" for k, (pad, node) in
                                enumerate(zip(new.pads, top[identity].find_all("pad")))}
            rows = _no_worse(self._component_rows(scene, board, identity, own),
                             self._component_rows(base_scene, base_board, identity, own))
            # Tracks and vias that end on its pads stay where they are: the move would open those nets.
            attached = {}
            for pad in old.pads:
                if not pad.net or not pad.layers:
                    continue
                core, radius = checks.pad_core(old, pad)
                for layer in pad.layers:
                    for item in base_scene.near(layer, core, radius):
                        if (item.kind in ("track", "via") and item.net == pad.net
                                and core.distance(item.core) - radius - item.radius <= checks.TOL):
                            attached.setdefault(item.id, item)
            first = next(iter(attached.values()), None)
            rows.append(_counted(
                "attached_routing", rows[0]["object"], not attached,
                "tracks and vias on the component's pads do not move with it",
                f"{len(attached)} track{'' if len(attached) == 1 else 's'} or via{'' if len(attached) == 1 else 's'} "
                "of its nets end on its pads" + ("; the move would leave them unconnected" if attached else ""),
                first.json() if first else None, attached=len(attached)))
            return rows, own
        (x0, y0), (x1, y1) = change["before"]["position_mm"], change["after"]["position_mm"]
        return {"changes": [change], "zones": zones, "measure": measure,
                "moved": (self._own_ids(ctx["doc"], identity), x1 - x0, y1 - y0)}

    # ---- port objects (WEB-041) -------------------------------------------------
    # A port is one text item of the board (ports.py); a plan adds, replaces or removes that item and the
    # candidate's checks are the service's port checks on the candidate board. The port adds no copper, so
    # zones stay as they are unless the board has unfilled zones: then a port edit refills them by default,
    # because a port's reference must be copper under it before HARP can use it.
    PORT_ARGUMENTS = ("name", "x_mm", "y_mm", "layer", "net", "width_mm", "reference_net", "reference_layer",
                      "z0_ohm", "axis")

    def _port_zones(self, ctx, args):
        default = "refill" if ctx["board"].unfilled_zones and self.cli else "fixed"
        return _choice(args, "zones", ZONES, default)

    @staticmethod
    def _find_port(board, args):
        key = _text(args, "port")
        hits = [p for p in board.ports if p.id == key] or [p for p in board.ports if p.name == key]
        if len(hits) != 1:
            known = ", ".join(sorted(p.name for p in board.ports)) or "none"
            if not hits:
                raise EditRefused(f"Port {key} is not on this revision (ports: {known})", 404)
            raise EditRefused(f"Port name {key} is used by {len(hits)} ports; name it by its id")
        return hits[0]

    def _port_spec(self, ctx, args, old=None):
        """The checked fields and position of a port: ``args`` over ``old`` (a PortObject), defaults found on the board."""
        board, base = ctx["board"], ctx["base"]
        layers = list(board.copper_layers)
        spec = {"name": old.name, "x": old.x, "y": old.y, "layer": old.layer, "net": old.net, "width": old.width,
                "reference_net": old.reference_net, "reference_layer": old.reference_layer, "z0": old.z0,
                "axis": old.axis} if old else {}
        moved = "x_mm" in args or "y_mm" in args
        if old is None or moved:
            spec["x"] = _num(args, "x_mm", -1e5, 1e5, spec.get("x"))
            spec["y"] = _num(args, "y_mm", -1e5, 1e5, spec.get("y"))
        where = f"({edit.fmt(spec['x'])}, {edit.fmt(spec['y'])}) mm"
        point = Point(spec["x"], spec["y"])
        copper = self.copper(base)
        layer = args.get("layer", spec.get("layer"))
        if layer is None:
            found = [l for l in layers if any(g.buffer(P.TOL).covers(point) for n, g in copper.merged(l).items()
                                              if n and n not in ctx["ground"])]
            if len(found) != 1:
                raise EditRefused(f"layer is needed: copper of a signal net is at {where} on "
                                  f"{', '.join(found) if found else 'no layer'}")
            layer = found[0]
        if layer not in layers:
            raise EditRefused(f"layer must be one of {', '.join(layers)}")
        spec["layer"] = layer
        net = args.get("net", None if old is None or moved or "layer" in args else spec.get("net"))
        if net is None:
            nets = sorted(n for n, g in copper.merged(layer).items() if n and g.buffer(P.TOL).covers(point))
            if len(nets) != 1:
                what = f"nets {', '.join(nets)} are" if nets else "no copper is"
                raise EditRefused(f"net is needed: {what} at {where} on {layer}")
            net = nets[0]
        spec["net"] = _text({"net": net}, "net")
        end = P.track_end(board, spec["net"], layer, spec["x"], spec["y"])
        if (old is None or moved) and _flag(args, "snap", True):
            # A pick near a track end of the net takes that end exactly (within the track width).
            near = [(math.dist(q, (spec["x"], spec["y"])), q, t) for t in board.tracks
                    if t.net == spec["net"] and t.layer == layer for q in (t.start, t.end)]
            near = [row for row in near if row[0] <= row[2].width]
            if near:
                _, (qx, qy), end = min(near, key=lambda row: row[0])
                if (qx, qy) != (spec["x"], spec["y"]):
                    spec["snapped_from_mm"] = [spec["x"], spec["y"]]
                spec["x"], spec["y"] = qx, qy
                where = f"({edit.fmt(qx)}, {edit.fmt(qy)}) mm"
        if "width_mm" in args:
            spec["width"] = _num(args, "width_mm", *P.WIDTH_RANGE)
        elif old is None or moved:
            if end is None:
                raise EditRefused(f"width_mm is needed: {where} is not at a track end of {spec['net']} on {layer}")
            spec["width"] = end.width
        spec["z0"] = _num(args, "z0_ohm", *P.Z0_RANGE, spec.get("z0", P.DEFAULT_Z0_OHM))
        spec["axis"] = args.get("axis", spec.get("axis"))
        if spec["axis"] not in (None, *P.AXES):
            raise EditRefused("axis must be x or y")
        reference_net = args.get("reference_net", spec.get("reference_net"))
        if reference_net is None:
            # The ground guess of the plan, else a ground-named net of a zone KiCad has not filled yet.
            unfilled = sorted({z.net for z in board.zone_outlines if z.net and R.REF_NAME.match(z.net)})
            reference_net = next((g for g in [*ctx["ground"], *unfilled] if g != spec["net"]), None)
            if reference_net is None:
                raise EditRefused("reference_net is needed: no ground net was found on this board")
        spec["reference_net"] = _text({"reference_net": reference_net}, "reference_net")
        reference_layer = args.get("reference_layer", None if old is None or moved or "layer" in args
                                   else spec.get("reference_layer"))
        if reference_layer is None:
            # The nearest other copper layer where the reference net has copper, or a zone outline, under the point.
            point = Point(spec["x"], spec["y"])

            def has_ground(l):
                metal = copper.merged(l).get(spec["reference_net"])
                outline = P.zone_outlines(board, spec["reference_net"], l)
                return any(g is not None and g.buffer(P.TOL).covers(point) for g in (metal, outline))
            candidates = sorted((l for l in layers if l != layer and has_ground(l)),
                                key=lambda l: board.between(layer, l)[0])
            if not candidates:
                raise EditRefused(f"reference_layer is needed: no copper or zone of {spec['reference_net']} is under "
                                  f"{where} on another layer")
            reference_layer = candidates[0]
        if reference_layer not in layers:
            raise EditRefused(f"reference_layer must be one of {', '.join(layers)}")
        spec["reference_layer"] = reference_layer
        name = args.get("name", spec.get("name"))
        if name is None:
            used = {p.name for p in board.ports}
            name = next(f"P{n}" for n in range(1, len(used) + 2) if f"P{n}" not in used)
        if not isinstance(name, str):
            raise EditRefused("name must be a text")
        spec["name"] = name
        try:
            spec["text"] = P.format_text(name, spec["net"], layer, spec["width"], spec["reference_net"],
                                         reference_layer, spec["z0"], spec["axis"])
        except P.PortTextError as exc:
            raise EditRefused(str(exc)) from exc
        return spec

    @staticmethod
    def _port_after(spec):
        return {"name": spec["name"], "net": spec["net"], "layer": spec["layer"],
                "position_mm": [float(edit.fmt(spec["x"])), float(edit.fmt(spec["y"]))], "width_mm": spec["width"],
                "z0_ohm": spec["z0"], "reference": {"net": spec["reference_net"], "layer": spec["reference_layer"]},
                "axis": spec["axis"]}

    @staticmethod
    def _port_measure(identity):
        """The candidate's checks of one port: the service's port checks on the candidate board (ports.check)."""
        def measure(base_scene, scene, base_board, board, top):
            port = next(p for p in board.ports if p.id == identity)
            problems, found = P.check(board, port, others=board.ports)
            obj = {"kind": "port", "id": identity, "label": port.name, "position_mm": [port.x, port.y]}
            source = ("a port lies on copper of its net, with copper or a zone of its reference net under its aperture, "
                      "and has a name of its own")
            note = ("usable" + (f"; on a track end ({found['track']})" if found["at_track_end"] else "")
                    + ("; the reference zone is not filled yet" if found["reference_found"] == "zone_outline" else ""))
            rows = [_counted("port_usable", obj, True, source, note)] if not problems else [
                _counted("port_usable", obj, False, source, problem) for problem in problems]
            return rows, {identity}
        return measure

    def _insert_port(self, doc, spec, identity):
        node = doc.parse_block(P.node_text(identity, spec["x"], spec["y"], spec["text"], edit._id_key(doc)))
        items = doc.root.items
        # KiCad writes drawings (gr_*) after the footprints and before tracks, vias and zones.
        drawings = [i for i, c in enumerate(items) if isinstance(c, edit.Node) and (c.head or "").startswith("gr_")]
        if drawings:
            index = drawings[-1] + 1
        else:
            index = next((i for i, c in enumerate(items) if isinstance(c, edit.Node)
                          and c.head in ("segment", "arc", "via", "zone", "group", "embedded_fonts")), len(items))
        doc.insert(node, index)

    def _add_port(self, ctx, args):
        if set(args) - {*self.PORT_ARGUMENTS, "snap", "zones"}:
            raise EditRefused("Unknown add_port arguments")
        if len(ctx["board"].ports) >= P.MAX_PORTS:
            raise EditRefused(f"A board holds at most {P.MAX_PORTS} ports")
        spec = self._port_spec(ctx, args)
        identity = edit._uuid()
        self._insert_port(ctx["doc"], spec, identity)
        zones = self._port_zones(ctx, args)
        change = {"change": "added", "kind": "port", "id": identity, "net": spec["net"], "layer": spec["layer"],
                  "before": None, "after": self._port_after(spec), "zones": zones}
        if "snapped_from_mm" in spec:
            change["snapped_from_mm"] = spec["snapped_from_mm"]
        return {"changes": [change], "zones": zones, "measure": self._port_measure(identity)}

    def _edit_port(self, ctx, args):
        if set(args) - {"port", *self.PORT_ARGUMENTS, "snap", "zones"}:
            raise EditRefused("Unknown edit_port arguments")
        old = self._find_port(ctx["board"], args)
        if old.error:
            raise EditRefused(f"Port {old.name} cannot be read ({old.error}); remove it and place it again")
        spec = self._port_spec(ctx, {k: v for k, v in args.items() if k not in ("port", "zones")}, old)
        before = self._port_after({"name": old.name, "net": old.net, "layer": old.layer, "x": old.x, "y": old.y,
                                   "width": old.width, "z0": old.z0, "reference_net": old.reference_net,
                                   "reference_layer": old.reference_layer, "axis": old.axis})
        after = self._port_after(spec)
        if after == before:
            raise EditRefused(f"Port {old.name} already has these values")
        doc = ctx["doc"]
        node = doc.parse_block(P.node_text(old.id, spec["x"], spec["y"], spec["text"], edit._id_key(doc)))
        doc.replace(old.id, node)
        zones = self._port_zones(ctx, args)
        return {"changes": [{"change": "modified", "kind": "port", "id": old.id, "net": spec["net"],
                             "layer": spec["layer"], "before": before, "after": after}],
                "zones": zones, "measure": self._port_measure(old.id)}

    def _remove_port(self, ctx, args):
        if set(args) - {"port", "zones"}:
            raise EditRefused("Unknown remove_port arguments")
        old = self._find_port(ctx["board"], args)
        ctx["doc"].remove(old.id)
        zones = _choice(args, "zones", ZONES, "fixed")
        return {"changes": [{"change": "removed", "kind": "port", "id": old.id, "net": old.net, "layer": old.layer,
                             "before": {"name": old.name, "position_mm": [old.x, old.y]}, "after": None}],
                "zones": zones}

    # ---- candidate ----------------------------------------------------------
    def _start_kicad(self, ctx, zones):
        """Start the plan's KiCad pass on the edited text (final from here on); ``_finalize`` collects it."""
        if self.cli and "kicad" not in ctx:
            text = ctx["doc"].text()
            ctx["kicad"] = (text, self._executor().submit(checks.run_drc, self.cli, text, self.scratch,
                                                          zones == "refill", **self.project()))

    def _finalize(self, ctx, operation, args, changes, zones, results=None, holes=(), region=None, measure=None,
                  moved=None):
        doc, base_board, base, timing = ctx["doc"], ctx["board"], ctx["base"], ctx["timing"]
        path, silk = self.store.path(base), ctx["scene"].silk
        timing.lap("edit")
        refill = {"mode": zones, "zones_changed": []}
        run, pending = None, None
        if zones == "refill":
            if not self.cli:
                raise EditRefused("zones refill requires kicad-cli, which was not found; use zones 'fixed'", 409)
            # The plan's only KiCad pass. While it runs, this thread reads the present zone geometry and
            # everything of the candidate that the refill cannot change (all but the zone fills).
            self._start_kicad(ctx, zones)
            future = ctx["kicad"][1]
            try:
                before = {edit.node_uuid(z): z for z in doc.root.find_all("zone")}
                before_geom = {k: self._zone_geom(base_board, v) for k, v in before.items()}
                early_board = Board.from_tree(path, doc.root, doc.tail, base_board)
                early_scene = checks.Scene.derived(ctx["scene"], early_board, (), silk)
            finally:
                run = future.result()
            timing.ran("refill_save_drc", run["seconds"])
            timing.lap("kicad")
            saved = run["saved_text"].replace("\r\n", "\n").replace("\n", doc.newline)
            theirs_v, refilled = edit.zones_from_text(saved)
            mine_v = doc.root.find("version")
            mine_v = mine_v.vals() if mine_v else None
            if mine_v != theirs_v:
                # KiCad reads zone fills of older file versions with legacy rules, so a
                # current-format zone spliced into an older file would change its meaning.
                raise EditRefused("zones refill needs the board in KiCad's current file format (file version "
                                  f"{mine_v}, kicad-cli writes {theirs_v}); upgrade it with kicad-cli pcb upgrade "
                                  "and open the upgraded board, or use zones 'fixed'", 409)
            changed = edit.splice_zones(doc, refilled)
            text = doc.text()
            refill.update(kicad_version=run["kicad_version"], command=run["command"],
                          identical_to_kicad_save=text == saved)
            if not refill["identical_to_kicad_save"]:
                # KiCad's report is on its own save, not on these bytes: referee the candidate text itself.
                run = None
                pending = self._executor().submit(checks.run_drc, self.cli, text, self.scratch,
                                                  **self.project())
            timing.lap("splice")
            cand_board = Board.from_tree(path, doc.root, doc.tail, early_board)
            top = self._top(doc)
            for identity in changed:
                node = top.get(identity)
                after = self._zone_geom(cand_board, node)
                layers = sorted(set(before_geom[identity]) | set(after))
                refill["zones_changed"].append({
                    "id": identity, "net": cand_board._net_of(node),
                    "layers": {l: {"area_before_mm2": _area(before_geom[identity].get(l)),
                                   "area_after_mm2": _area(after.get(l))} for l in layers}})
                changes.append({"change": "modified", "kind": "zone_fill", "id": identity,
                                "net": cand_board._net_of(node), "layer": ",".join(layers),
                                "before": {"area_mm2": sum(_area(g) for g in before_geom[identity].values())},
                                "after": {"area_mm2": sum(_area(g) for g in after.values())}})
            # Only the refilled zones are new since the early scene.
            cand_scene = checks.Scene.derived(early_scene, cand_board, (), silk)
        else:
            self._start_kicad(ctx, zones)         # the candidate's DRC runs beside its geometry and checks
            text = doc.text()
            pending = ctx["kicad"][1] if self.cli else None
            timing.lap("edit")
            cand_board = Board.from_tree(path, doc.root, doc.tail, base_board)
            top = self._top(doc)
            cand_scene = checks.Scene.derived(ctx["scene"], cand_board, (), silk)
        # Edits add no silkscreen (hole references are hidden), so the base plot applies. Items of
        # everything the edit left untouched are those of the base scene (checks.Scene.derived).
        timing.lap("candidate_geometry")
        rows = []
        tracks = {t.uuid: t for t in cand_board.tracks}
        old = {t.uuid: t for t in base_board.tracks}
        for change in changes:
            if change["kind"] == "track":
                t = tracks[change["id"]]
                core = LineString(geom.track_points(t))
                base_core = LineString(geom.track_points(old[t.uuid]))
                baseline = checks.track_checks(ctx["scene"], t.net, t.layer, t.uuid, base_core, old[t.uuid].width)
                rows += checks.track_checks(cand_scene, t.net, t.layer, t.uuid, core, t.width, baseline)
        edited = {c["id"] for c in changes}
        for change, spec, policy in holes:
            own = self._own_ids(doc, change["id"], top)
            edited |= own
            x, y = change["after"]["position_mm"]
            rows += checks.hole_checks(cand_scene, x, y, spec, policy, skip=lambda item, own=own: item.id in own)
        if measure is not None:
            # An operation's own checks: (rows, ids of the objects it changed), measured on the candidate.
            more, own = measure(ctx["scene"], cand_scene, base_board, cand_board, top)
            rows += more
            edited |= own
        refusals = _refusals(rows)
        if results is not None and operation == "impedance_target":
            for seg in results["segments"]:
                if seg["outcome"] != "target reached":
                    seg["final_checks_on_candidate"] = [r for r in rows if r["object"].get("id") == seg["segment"]]
            if zones == "refill" and region is not None:
                pool = self._executor()
                results["candidate_readback"] = self._readback(
                    cand_scene, cand_board, region, args["layer"], results,
                    lambda fn, items: list(pool.map(fn, items)))
        timing.lap("checks")
        kicad_drc, drc_source, drc_error = None, None, None
        if self.cli:
            try:
                if run is not None:
                    drc_source = "plan_refill_run"
                else:
                    run = pending.result()
                    timing.ran("candidate_drc", run["seconds"])
                    drc_source = "plan_drc_run"
                kicad_drc = self._verdict(base, text, edited, run, timing, ctx["baseline"], moved)
            except Exception as exc:
                # The verdict stays open, as it was before plans ran the DRC: check_candidate runs
                # KiCad again and reports the failure; accept still needs a verdict or a waiver.
                kicad_drc, drc_source, drc_error = None, None, str(exc)
        timing.lap("drc_compare")
        identity = secrets.token_hex(8)
        candidate = {"schema": SCHEMA, "id": identity, "base": ctx["base"], "operation": operation,
                     "arguments": args, "rules": ctx["rules"].to_json(), "ground_nets": list(ctx["ground"]),
                     "objects_changed": changes, "checks": rows, "admissible": not refusals,
                     "refusals": refusals, "results": results, "zones": refill, "kicad_drc": kicad_drc,
                     "accepted": False, "summary": self._summary(operation, changes, results)}
        with self._lock:
            self._retain(self.candidates, identity, {"text": text, "candidate": candidate, "edited": edited,
                                                     "drc_source": drc_source, "drc_error": drc_error,
                                                     "moved": moved})
        timing.lap("summary")
        self._look_ahead(identity)
        return {"ok": True, "candidate": candidate, "timing": timing.json()}

    @staticmethod
    def _readback(scene, board, region, layer, results, run=None):
        """Measure every planned segment on the KiCad-refilled candidate and compare it with the prediction.

        Each segment row gets ``line_candidate`` (the selection-details estimate
        of the candidate copper) and ``candidate_matches_prediction``: same line
        model, Z0 within ``READBACK_Z0_OHM`` and each side's gap within
        ``READBACK_GAP_MM`` (or absent on both). ``run(fn, items)`` may measure
        the segments side by side (each measurement is independent).
        """
        tracks = {t.uuid: t for t in board.tracks}
        mismatched = []
        present = [tracks[seg["segment"]] for seg in results["segments"] if seg["segment"] in tracks]
        measure = lambda t: coplanar.measure(scene, region, layer, t)
        measured = dict(zip((t.uuid for t in present),
                            run(measure, present) if run is not None else map(measure, present)))
        for seg in results["segments"]:
            t = tracks.get(seg["segment"])
            if t is None:
                continue
            profile = measured[t.uuid]
            line = impedance._summary_row(impedance.segment_estimate(region, layer, t.width, profile, "fixed"))
            pred = seg["line_after"]
            same = line["model"] == pred["model"] and abs(line["z0_ohm"] - pred["z0_ohm"]) <= READBACK_Z0_OHM
            for side in coplanar.SIDES:
                a, b = line["gap_mm"][side], pred["gap_mm"][side]
                same = same and ((a is None) == (b is None)) and (a is None or abs(a - b) <= READBACK_GAP_MM)
            seg["line_candidate"] = line
            seg["candidate_matches_prediction"] = bool(same)
            if not same:
                mismatched.append(seg["segment"])
        return {"source": "segments measured on the candidate after KiCad's zone refill",
                "z0_tolerance_ohm": READBACK_Z0_OHM, "gap_tolerance_mm": READBACK_GAP_MM,
                "segments": len(results["segments"]), "mismatched": mismatched}

    @staticmethod
    def _top(doc):
        """{uuid: the first top-level item with it}, as ``Document.find_top`` finds them one by one."""
        out = {}
        for node in doc.top():
            out.setdefault(edit.node_uuid(node), node)
        return out

    @staticmethod
    def _own_ids(doc, footprint_id, top=None):
        node = doc.find_top(footprint_id) if top is None else top.get(footprint_id)
        ids = {footprint_id}
        for pad in node.find_all("pad") if node is not None else []:
            ids.add(edit.node_uuid(pad))
        return ids

    @staticmethod
    def _zone_geom(board, node):
        out = {}
        for fill in node.find_all("filled_polygon"):
            pts = board._pts(fill)
            if len(pts) >= 3 and fill.find("layer") is not None:
                layer = fill.find("layer").vals()[0]
                out.setdefault(layer, []).append(Polygon(pts).buffer(0))
        return {l: unary_union(g) for l, g in out.items()}

    @staticmethod
    def _summary(operation, changes, results):
        if operation == "impedance_target" and results:
            reached = sum(s["outcome"] == "target reached" for s in results["segments"])
            return (f"Impedance target {results['target_ohm']} ohm: {len(results['segments'])} segments, "
                    f"{reached} reached, {sum(c['kind'] == 'track' for c in changes)} widened")
        if operation == "mounting_holes_per_edge" and results:
            return f"Mounting holes: {results['placed']} of {len(results['edges'])} edges placed"
        kinds = {}
        for c in changes:
            kinds[(c["change"], c["kind"])] = kinds.get((c["change"], c["kind"]), 0) + 1
        return f"{operation}: " + ", ".join(f"{n} {kind} {what}" for (what, kind), n in sorted(kinds.items()))

    def _candidate(self, payload):
        identity = payload.get("candidate")
        if not isinstance(identity, str) or identity not in self.candidates:
            raise EditRefused("Candidate is unknown or expired; plan the edit again", 404)
        self.candidates.move_to_end(identity)
        return self.candidates[identity]

    # ---- check / accept -------------------------------------------------------
    def check(self, payload):
        return self.check_timed(payload)[0]

    def check_timed(self, payload):
        """(edit-check reply, timing). A verdict the plan already made is returned without running KiCad."""
        if set(payload) - {"candidate"}:
            raise EditRefused("Unknown edit-check fields")
        entry = self._candidate(payload)
        if not self.cli:
            raise EditRefused("kicad-cli was not found; KiCad's DRC cannot referee this candidate", 409)
        cand = entry["candidate"]
        timing = Timing()
        timing.seconds = {}
        timing.names = ()
        if cand["kicad_drc"] is not None:
            reply = {"ok": True, "candidate": cand["id"], "kicad_drc": cand["kicad_drc"], "cached": True,
                     "source": entry.get("drc_source") or "check_run"}
            return reply, {**timing.json(), "total_seconds": 0.0}
        timing.names = ("kicad", "drc_compare")
        timing.seconds = dict.fromkeys(timing.names, 0.0)
        before = self._flights.state(("drc", cand["base"]))
        self._flights.start(("drc", cand["base"]), lambda: self._baseline_run(cand["base"]))
        run = checks.run_drc(self.cli, entry["text"], self.scratch, **self.project())
        timing.ran("candidate_drc", run["seconds"])
        result = self._verdict(cand["base"], entry["text"], entry["edited"], run, timing, before,
                               entry.get("moved"))
        timing.lap("drc_compare")
        cand["kicad_drc"] = result
        entry["drc_source"], entry["drc_error"] = "check_run", None
        return {"ok": True, "candidate": cand["id"], "kicad_drc": result, "cached": False,
                "source": "check_run"}, timing.json()

    def accept(self, payload):
        if set(payload) - {"candidate", "waive_kicad_drc", "branch"}:
            raise EditRefused("Unknown edit-accept fields")
        waive = _flag(payload, "waive_kicad_drc", False)
        branch = _flag(payload, "branch", False)
        entry = self._candidate(payload)
        cand = entry["candidate"]
        head = self.store.head()
        if cand["base"] != head and not branch:
            # The new revision's parent is the candidate's base: accepted as it is, the head would no
            # longer hold the edits accepted since that base.
            raise EditRefused(f"Candidate {cand['id']} was planned from revision {cand['base']}, but the head is now "
                              f"{head}: accepting it would leave the edits accepted since {cand['base']} out of the "
                              f"head. Plan the edit again from {head} (branch true accepts it as a revision that "
                              f"starts from {cand['base']} on purpose)", 409)
        if not cand["admissible"]:
            raise EditRefused("Candidate fails its checks: " + "; ".join(cand["refusals"]), 409)
        if cand["kicad_drc"] is None and not waive:
            self.check({"candidate": cand["id"]})
        drc = cand["kicad_drc"] or {"run": False, "waived_by": "caller", "passed": None,
                                    "note": "KiCad DRC was not run for this revision"}
        if drc.get("run") and not drc["passed"]:
            raise EditRefused(f"KiCad DRC reports {drc['new_count']} new violations: " + "; ".join(
                v["description"] for v in drc["new"][:5]), 409)
        record = {key: cand[key] for key in ("operation", "arguments", "objects_changed", "checks", "results",
                                             "zones", "rules", "ground_nets", "summary")}
        record["kicad_drc"] = drc
        record["candidate"] = cand["id"]
        with self._lock:
            saved = self.store.add(cand["base"], entry["text"], record)
            cand["accepted"] = saved["id"]
            self._ahead[saved["id"]] = cand["id"]
            while len(self._ahead) > AHEAD_LIMIT:
                self._ahead.popitem(last=False)
        self.prewarm()                       # the next plan starts from this revision
        return {"ok": True, "revision": saved, "head": self.store.head()}

    # ---- revisions --------------------------------------------------------
    def revisions(self):
        return {"ok": True, **self.store.listing()}

    def revision(self, payload):
        identity = _text(payload, "revision")
        if not self.store.exists(identity):
            raise EditRefused(f"Revision {identity} does not exist", 404)
        return {"ok": True, "revision": self.store.record(identity)}

    def restore(self, payload):
        identity = _text(payload, "revision")
        try:
            out = {"ok": True, **self.store.restore(identity)}
        except RevisionError as exc:
            raise EditRefused(str(exc), 404) from exc
        self.prewarm()
        return out

    def undo(self, payload):
        try:
            out = {"ok": True, **self.store.undo()}
        except RevisionError as exc:
            raise EditRefused(str(exc), 409) from exc
        self.prewarm()
        return out

    def layer(self, payload):
        identity, name = _text(payload, "revision"), _text(payload, "name")
        if not self.store.exists(identity):
            raise EditRefused(f"Revision {identity} does not exist", 404)
        board = self.board(identity)
        if name not in board.copper_layers:
            raise EditRefused(f"layer {name!r} is not on this board")
        ref = self._flights.get(("ref", identity), lambda: set(R.guess_reference(board)))
        # geom.copper(board)[name], kept per revision and taken over from the parent where nothing changed.
        return {"ok": True, "revision": identity, "name": name, "paths": [
            {"net": n, "d": d, "ref": n in ref} for n, d in self.copper(identity).paths(name)]}

    def compare(self, payload):
        a, b = _text(payload, "a"), _text(payload, "b")
        for identity in (a, b):
            if not self.store.exists(identity):
                raise EditRefused(f"Revision {identity} does not exist", 404)
        # Revisions never change, so a comparison is computed once; the one with a candidate's base is
        # ready from the plan's background work when the page asks for it after Accept.
        rows, anonymous = self._flights.get(("compare", a, b), lambda: self._compare(a, b))
        return {"ok": True, "a": a, "b": b, "changes": rows, "unidentified_items_differ": anonymous,
                "frame": "KiCad board frame, mm, y down"}

    def _compare(self, a, b):
        entry = self._accepted(b)
        if entry is not None and entry["candidate"]["base"] == a:
            return self._ahead_compare(entry)
        return self._compare_docs(self.document(a), self.board(a), self.document(b), self.board(b))

    def _compare_docs(self, da, ba, db, bb):
        """(change rows, whether the items without an id differ in number) between two documents and their boards."""
        na = {edit.node_uuid(n): n for n in da.top() if edit.node_uuid(n)}
        nb = {edit.node_uuid(n): n for n in db.top() if edit.node_uuid(n)}
        # An item both documents share as one object is unchanged; otherwise their exact texts decide.
        changed = [k for k in na if k in nb and na[k] is not nb[k]
                   and da.node_text(na[k]).lstrip() != db.node_text(nb[k]).lstrip()]
        added = [k for k in nb if k not in na]
        removed = [k for k in na if k not in nb]
        zones = {}

        def zone(board, node):
            key = (id(board), id(node))
            if key not in zones:
                zones[key] = self._zone_geom(board, node)
            return zones[key]
        rows = []
        for kind, keys in (("modified", changed), ("added", added), ("removed", removed)):
            for k in keys:
                node = nb.get(k) or na.get(k)
                row = {"change": kind, "kind": node.head, "id": k,
                       "before": self._describe(ba, na[k], zone) if k in na else None,
                       "after": self._describe(bb, nb[k], zone) if k in nb else None}
                if node.head == "zone" and k in na and k in nb:
                    row["difference"] = self._zone_difference(zone(ba, na[k]), zone(bb, nb[k]))
                rows.append(row)
        anonymous = sum(1 for n in da.top() if not edit.node_uuid(n)) != sum(1 for n in db.top() if not edit.node_uuid(n))
        return rows, anonymous

    def _describe(self, board, node, zone=None):
        head = node.head
        identity = edit.node_uuid(node)
        if head in ("segment", "arc"):
            t = next(t for t in board.tracks if t.uuid == identity)
            return {"net": t.net, "layer": t.layer, "width_mm": t.width,
                    "points_mm": [list(p) for p in geom.track_points(t)], "svg": geom.svg_path(geom.track_polygon(t))}
        if head == "via":
            v = next(v for v in board.vias if v.uuid == identity)
            return {"net": v.net, "position_mm": [v.x, v.y], "size_mm": v.size, "drill_mm": v.drill}
        if head == "footprint":
            row = component_row(board, identity)          # the row objects.components gives this footprint
            return row and {k: row[k] for k in ("reference", "value", "footprint_name", "layer", "position",
                                                 "rotation", "bbox", "outline", "pads")}
        if head == "zone":
            g = zone(board, node) if zone is not None else self._zone_geom(board, node)
            return {"net": board._net_of(node), "layers": {l: {"area_mm2": _area(v)} for l, v in g.items()}}
        return {"text_bytes": len(node.items)}

    @staticmethod
    def _zone_difference(ga, gb):
        out = {}
        for layer in sorted(set(ga) | set(gb)):
            a = ga.get(layer, Polygon())
            b = gb.get(layer, Polygon())
            removed, added = a.difference(b), b.difference(a)
            out[layer] = {"removed_svg": geom.svg_path(removed), "added_svg": geom.svg_path(added),
                          "removed_area_mm2": _area(removed), "added_area_mm2": _area(added)}
        return out
