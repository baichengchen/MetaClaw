"""Persistent, process-free board operations for the paired Rust host.

Storage and geometry belong here; JSON-lines framing belongs to worker.py.
No solver, network client, kit configuration or HTTP server is launched.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import time
from tempfile import TemporaryDirectory
from threading import RLock

import numpy as np
# The GCPW line estimate (stackup.k_ratio) needs SciPy. Importing it here makes a
# missing SciPy a failed worker handshake, like NumPy and Shapely, not a later ImportError.
import scipy.special  # noqa: F401
from shapely.errors import GEOSException

from . import assistant_tools, checks, geom, harp_cost, harp_input, harp_summary, impedance, nport, region as R
from . import brep, edit, materials as board_materials, models_store, ports as port_objects
from . import settings as S
from . import worker as board_worker
from .board import Board
from .board_json import board_json
from .editing import OPERATIONS as EDIT_OPERATIONS, Editor, EditRefused
from .prewarm import Gate
from .revisions import REVISION_ID, ROOT_ID, RevisionError, RevisionStore
from .objects import components, vias
from .solvers import harp, mock
from .parts import decode_part
from .s_parameters import display_components

PREFIX = "/api/board/"
BOARD_ID = re.compile(r"[a-f0-9]{24}\Z")


class RequestError(ValueError):
    def __init__(self, message, status=400, kind="ValueError"):
        super().__init__(message)
        self.status, self.kind = status, kind


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def number(value, name, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise RequestError(f"{name} must be finite and in [{low}, {high}]")
    return value


def integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise RequestError(f"{name} must be an integer in [{low}, {high}]")
    return value


def display_options(payload):
    options = {key: payload.get(key, False) for key in ("unwrap_phase", "include_group_delay")}
    for key, value in options.items():
        if type(value) is not bool:
            raise RequestError(f"{key} must be a boolean")
    return options


def name(payload, key):
    value = payload.get(key)
    if not isinstance(value, str) or not value or len(value) > 4096:
        raise RequestError(f"{key} must be a nonempty string of at most 4096 characters")
    return value


def logical_cpus():
    """Logical CPUs of this machine, or None when the system does not say."""
    return os.cpu_count()


def physical_memory_bytes():
    """Physical memory of this machine in bytes (GlobalMemoryStatusEx), or None where that call is unavailable."""
    try:
        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        *((field, ctypes.c_ulonglong) for field in (
                            "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                            "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual"))]

        status = Status(dwLength=ctypes.sizeof(Status))
        if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullTotalPhys) or None
    except (ImportError, AttributeError, OSError):
        return None


def machine_budgets():
    """What this machine offers a plan: {setting: (number, text)}.

    The number is None when the system did not report it; the text then names what is
    missing. Memory follows the layout worker's automatic rule (layout_em/resources.rs):
    physical memory less one tenth, the tenth rounded up, in whole MiB.
    """
    physical, cpus = physical_memory_bytes(), logical_cpus()
    if physical:
        memory = (physical - -(-physical // 10)) // (1 << 20)
        memory = memory, f"{memory} MiB (physical memory {physical // (1 << 20)} MiB less one tenth)"
    else:
        memory = None, "physical memory"
    threads = (cpus, f"{cpus} logical CPU{'s' * (cpus != 1)}") if cpus else (None, "logical CPU count")
    return {"memory_limit_mb": memory, "cpu_threads": threads}


def fit_machine(settings, supplied, notes):
    """Fit a plan's memory and thread budgets to this machine; the defaults themselves stay as they are.

    A budget the request does not name is the smaller of its default and the machine's
    number. A named budget above the machine's number is refused. A number the system
    does not report changes nothing and is noted.

    A named budget is compared with the machine only where the machine is the tighter of
    the two bounds. Where the machine offers the native ceiling or more, every value above
    the machine is above that ceiling too, and harp_cost refuses it with the sentence that
    names the bound which applies, as it did before this rule.
    """
    ceilings = {"memory_limit_mb": harp_cost.MAX_MEMORY_MB, "cpu_threads": harp_cost.MAX_THREADS}
    over = []
    for key, (machine, text) in machine_budgets().items():
        value = settings[key]
        if machine is None:
            notes.append(f"{key} {value} was not checked against this machine: the system did not report its {text}")
        elif key not in supplied:
            if machine < value:
                settings[key] = machine
                notes.append(f"{key} is {machine} instead of the default {value}: this machine offers {text}")
        elif type(value) is int and machine < value and machine < ceilings[key]:
            over.append(f"{key} {value} is above this machine's {text}")
    if over:
        raise RequestError("; ".join(over))


CAPTURE_KEYS = {"plane", "component", "frames", "every_steps", "mesh_level", "max_capture_bytes", "window_mm",
                "excitation"}
EXCITATION_KEYS = {"port", "waveform", "frequency_hz", "ramp_periods", "amplitude", "duration_periods", "duration_ns"}


def capture_block(value, ports):
    """Check the optional HARP field capture block (WBF1) and return it unchanged.

    The native worker owns the full rules (plane, window, byte budget, step ceiling); this refuses
    what can be refused without a mesh, so that a plan with a malformed block is not admissible.
    """
    if not isinstance(value, dict) or set(value) - CAPTURE_KEYS:
        raise RequestError("field_capture must be an object with keys from: " + ", ".join(sorted(CAPTURE_KEYS)))
    if value.get("component", "ez") not in ("ez", "ex", "ey", "hx", "hy"):
        raise RequestError("field_capture.component must be ez, ex, ey, hx or hy")
    if ("frames" in value) == ("every_steps" in value):
        raise RequestError("field_capture needs exactly one of frames or every_steps")
    for key in ("frames", "every_steps", "max_capture_bytes"):
        if key in value:
            integer(value[key], f"field_capture.{key}", 1, 2**53 - 1)
    if value.get("mesh_level", "half_step") not in ("base", "half_step", "boundary"):
        raise RequestError("field_capture.mesh_level must be base, half_step or boundary")
    excitation = value.get("excitation")
    if not isinstance(excitation, dict) or set(excitation) - EXCITATION_KEYS:
        raise RequestError("field_capture.excitation must be an object with keys from: "
                           + ", ".join(sorted(EXCITATION_KEYS)))
    if excitation.get("port") not in [f"P{i + 1}" for i in range(ports)]:
        raise RequestError(f"field_capture.excitation.port must be one of P1..P{ports}")
    if excitation.get("waveform") != "cw":
        raise RequestError("field_capture.excitation.waveform must be cw")
    number(excitation.get("frequency_hz"), "field_capture.excitation.frequency_hz", 1e6, 1e11)
    number(excitation.get("ramp_periods"), "field_capture.excitation.ramp_periods", 1e-9, 1e6)
    if ("duration_periods" in excitation) == ("duration_ns" in excitation):
        raise RequestError("field_capture.excitation needs exactly one of duration_periods or duration_ns")
    for key in ("duration_periods", "duration_ns"):
        if key in excitation:
            number(excitation[key], f"field_capture.excitation.{key}", 1e-9, 1e9)
    if "amplitude" in excitation:
        number(excitation["amplitude"], "field_capture.excitation.amplitude", 0, 1e9)
    return value


def complex_rows(matrix):
    return [[[[round(v.real, 6), round(v.imag, 6)] for v in row] for row in m] for m in matrix]


def port_json(port):
    return {"index": port.index, "name": port.name, "x": port.x, "y": port.y,
            "layer": port.layer, "connects": port.connects}


def rules_summary(rules):
    """Which design rules the checks and the KiCad referee use for this board.

    ``source`` is ``project`` when the board's project file (``.kicad_pro``, see the
    ``boards/<id>/project`` route) supplied any rule, else ``defaults`` (KiCad 10's).
    """
    from_project = any(source != checks.DEFAULT_SOURCE for source in rules.sources.values()) or bool(
        rules.classes or rules.patterns or rules.assignments)
    return {"source": "project" if from_project else "defaults", **rules.to_json()}


def _close_app_editor(app):
    editor = getattr(app, "editor", None)
    if editor is not None:
        editor.close(terminate=False)


def retain(cache, key, value):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > S.CACHE_SIZE:
        cache.popitem(last=False)
    return value


class _MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                *((name, ctypes.c_size_t) for name in (
                    "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                    "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile", "private"))]


def _private_bytes():
    """Windows private commit includes the editor, native allocations and allocator overhead."""
    if os.name != "nt":
        return None
    counters = _MemoryCounters(cb=ctypes.sizeof(_MemoryCounters))
    process = ctypes.c_void_p(-1)  # GetCurrentProcess pseudo-handle
    if ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
        return counters.private
    return None


class App:
    """One retained board and bounded lazy geometry/analytical-result caches.

    ``board`` is an already parsed board (a revision's board from the edit engine);
    ``home`` is the stored opened board, whose folder holds the project rules
    (``board.kicad_pro``) and models that every revision of it uses.
    """

    def __init__(self, board_path=None, cfg=None, *, board=None, home=None, revision="r0000"):
        self.board = board if board is not None else Board(board_path)
        self.home = Path(home) if home is not None else None
        self.revision = revision
        self.cfg = cfg or S.defaults()
        self.ref = R.guess_reference(self.board)
        self.results, self._regions, self._profiles = OrderedDict(), OrderedDict(), OrderedDict()
        self._board, self._copper, self._layers, self._scene = None, None, {}, None
        self._inventory, self._parts, self._full = None, None, None
        self._lock = RLock()

    @classmethod
    def open_stored(cls, path, text=None):
        # The viewer and the root revision share one lossless tree, including CRLF.
        # Editors change private forks, so the opened board stays immutable.
        if text is None:
            text = edit.load_text(path)
        document = edit.Document(text).freeze(text)
        app = cls(board=Board.from_tree(path, document.root, document.tail))
        app.source_size = path.stat().st_size
        app.root_document = document
        return app

    @property
    def rules_path(self):
        """The board file whose sibling ``.kicad_pro`` holds the design rules."""
        return self.home if self.home is not None else self.board.path

    def rules(self):
        return checks.design_rules(self.rules_path)

    def document(self):
        """The board document without the inventory and parts (``inventory()`` and ``parts()`` add them)."""
        with self._lock:
            if self._board is None:
                rows = components(self.board)
                document = board_json(self.board, self.cfg)
                document.update(components=rows, vias=vias(self.board))
                # Planning is available; actual HARP readiness is a host fact.
                document["defaults"].pop("harp_ready", None)
                document["defaults"]["harp_settings"] = S.defaults()["harp"]["settings"]
                document["design_rules"] = rules_summary(self.rules())
                # The outline with its cut-outs (``outline`` keeps the largest face for present readers).
                document.update(geom.outline_json(self.board))
                # WEB-041: the explicit port objects of this revision with the service's checks.
                document["ports"] = port_objects.rows(self.board)
                self._board = document
            return self._board

    def inventory(self):
        """blocks.inventory of this board, computed once (it reuses the document's components)."""
        with self._lock:
            if self._inventory is None:
                from .blocks import inventory
                self._inventory = inventory(self.board, components=self.document()["components"])
            return self._inventory

    def part_rows(self):
        with self._lock:
            if self._parts is None:
                from .parts import parts
                self._parts = parts(self.board)
            return self._parts

    def board_json(self):
        """The full board document: ``document()`` with ``inventory`` and ``parts`` (built once)."""
        with self._lock:
            if self._full is None:
                self._full = {**self.document(), "inventory": self.inventory(), "parts": self.part_rows()}
            return self._full

    def ports(self, payload):
        """WEB-041: the explicit port objects of this revision (``ports.rows``), checked against its board."""
        if set(payload):
            raise RequestError("ports takes only an optional revision")
        return {"ok": True, "schema": PORTS_SCHEMA, "ports": port_objects.rows(self.board)}

    def component(self, payload):
        key = "id" if "id" in payload else "reference"
        value = name(payload, key)
        matches = [c for c in self.document()["components"] if c[key] == value]
        if len(matches) != 1:
            raise RequestError("Component is missing or ambiguous; select its id", 404, "KeyError")
        return {"ok": True, "component": matches[0]}

    def via(self, payload):
        identity = name(payload, "id")
        match = next((v for v in self.document()["vias"] if v["id"] == identity), None)
        if match is None:
            raise RequestError("Via is not on this board", 404, "KeyError")
        return {"ok": True, "via": match}

    def blocks(self):
        return {"ok": True, "blocks": self.inventory()["blocks"]}

    def block(self, payload):
        identity = name(payload, "id")
        match = next((block for block in self.blocks()["blocks"] if block["id"] == identity), None)
        if match is None:
            raise RequestError("Block is not on this board", 404, "KeyError")
        return {"ok": True, "block": match}

    def coverage(self):
        return {"ok": True, "coverage": self.inventory()["coverage"]}

    def parts(self):
        return {"ok": True, "parts": self.part_rows()}

    def network_plan(self, payload):
        """Prepare a circuit request and a separately labelled Python oracle."""
        options = display_options(payload)
        from . import circuit_request, models, network, paths
        if set(payload) - {"start", "end", "frequencies_hz", "models", "report_ohms", *options}:
            raise RequestError("Unknown network-plan fields")
        if "models" in payload and not isinstance(payload["models"], dict):
            raise RequestError("models must be a JSON object; browser filesystem paths are refused")
        # The stored model choices: a /1 models.json as it is, or the /1 fields of a /2 document.
        stored = None
        if "models" not in payload:
            try:
                stored = models_store.ModelsStore(self.rules_path.parent).choices()
            except models_store.ModelsError as exc:
                raise RequestError(str(exc), exc.status, "ModelsRefused") from exc
        choices = models.load_models(payload.get("models", stored))
        frequencies = payload.get("frequencies_hz", choices.get("frequencies_hz"))
        if frequencies is None:
            raise RequestError("network-plan requires an explicit board frequency plan")
        freqs = models.frequency_grid(frequencies)
        report = number(payload.get("report_ohms", 50.), "report_ohms", 1e-9, 1e12)
        path = paths.find_path(self.inventory(), name(payload, "start"), payload.get("end"))
        prepared = models.build_network(self.board, self.inventory(), path, choices, freqs)
        oracle = network.assemble(prepared["blocks"], prepared["exposed"], report_ohms=report,
                                  terminations=prepared.get("terminations"), board_freqs=freqs)
        output = {"ok": True, "schema": "metaclaw.board-network-plan/1", "path": path,
                  "label": prepared["label"], "not_included": prepared["not_included"],
                  "blocks": [b.to_json(**options) for b in prepared["blocks"]], "oracle": oracle.to_json(**options),
                  "oracle_label": "Python reference assembler; not a circuit-engine result",
                  "request": None, "admissible": False, "violations": [], "handoff_copies": [],
                  "limitations": ["Not physically qualified", "Planning only; no solver process was launched"]}
        try:
            handoff = circuit_request.build_request(prepared["blocks"],
                                                    [p["node"] for p in oracle.ports], report_ohms=report,
                                                    terminations=prepared.get("terminations"), **options)
            handoff.pop("oracle", None)
            limitations = output["limitations"]
            output.update(handoff)
            output["limitations"] = list(dict.fromkeys(limitations + output.get("limitations", [])))
            if len(encode(output["request"])) > S.MAX_PLAN_BYTES:
                raise ValueError("Circuit request exceeds the host's 4 MiB input bound")
            output["admissible"] = True
        except ValueError as exc:
            output["request"] = None
            output["violations"].append(str(exc))
        return output

    BREP_FIELDS = ("layers", "nets", "include_dielectric", "include_vias", "max_parts")

    def brep_model(self, payload, identity=None):
        """The board as named solid parts (``brep.model_document``), built once per option set and kept.

        Read-only. A refused option set (too many parts, an unknown net or layer) is a 400 with
        the text saying how to narrow it; an installation without the material catalogue is a 503.
        """
        if set(payload) - set(self.BREP_FIELDS):
            raise RequestError("brep-model takes only: " + ", ".join(self.BREP_FIELDS))
        for key in ("include_dielectric", "include_vias"):
            if key in payload and type(payload[key]) is not bool:
                raise RequestError(f"{key} must be true or false")
        options = {key: payload[key] for key in self.BREP_FIELDS if key in payload}
        key = json.dumps(options, sort_keys=True)
        with self._lock:
            cache = self.__dict__.setdefault("_breps", OrderedDict())
            if key not in cache:
                try:
                    document = brep.model_document(self, board_id=identity, revision=self.revision, **options)
                except brep.BrepRefused as exc:
                    raise RequestError(str(exc), 400, "BrepRefused") from exc
                except board_materials.CatalogueUnavailable as exc:
                    raise RequestError(str(exc), 503, "CatalogueUnavailable") from exc
                retain(cache, key, document)
            cache.move_to_end(key)
            return {"ok": True, **cache[key], "board_id": identity}

    def layer_json(self, layer):
        if layer not in self.board.copper_layers:
            raise RequestError(f"layer {layer!r} is not on this board")
        with self._lock:
            if layer not in self._layers:
                if self._copper is None:
                    self._copper = geom.copper(self.board)
                self._layers[layer] = {"ok": True, "revision": self.revision, "name": layer, "paths": [
                    {"net": n, "d": geom.svg_path(g), "ref": n in self.ref}
                    for n, g in sorted(self._copper[layer].items()) if not g.is_empty]}
            return self._layers[layer]

    def selected_region(self, net, margin=None):
        """The net's solve region; ``margin`` (mm) replaces the default margin for a HARP plan."""
        key = net if margin is None else (net, float(margin))
        with self._lock:
            if key not in self._regions:
                # The default region is extracted exactly as before; only a named margin is passed on.
                region = R.extract(self.board, net) if margin is None else R.extract(self.board, net, margin=margin)
                retain(self._regions, key, region)
            self._regions.move_to_end(key)
            return self._regions[key]

    def scene(self):
        """Measured copper of the opened board (ground gaps beside tracks); built once."""
        with self._lock:
            if self._scene is None:
                self._scene = checks.Scene(self.board, self.rules(), self.ref)
            return self._scene

    def profiles(self, net):
        """{track uuid: same-layer ground profile} of every track of ``net`` (see metaclaw_board.coplanar)."""
        with self._lock:
            if net not in self._profiles:
                region, scene = self.selected_region(net), self.scene()
                rows = {}
                for t in self.board.tracks:
                    if t.net == net:
                        rows.update(impedance.segment_profiles(scene, region, t.layer, [t]))
                retain(self._profiles, net, rows)
            self._profiles.move_to_end(net)
            return self._profiles[net]

    def selection_json(self, net, revision=None):
        """Line details of ``net``: the opened board, or the board of ``revision`` when one is named.

        The reply says which revision it describes (``revision``), with the
        net's segment count and routed length there.
        """
        if revision is None:
            out = self.selection_rows(self.board, self.selected_region(net), self.profiles(net), net)
            return {**out, "revision": "r0000"}
        if not isinstance(revision, str) or not REVISION_ID.fullmatch(revision):
            raise RequestError("revision must be a revision id such as r0001")
        editor = self.editor
        if not editor.store.exists(revision):
            raise RequestError(f"Revision {revision} does not exist", 404, "KeyError")
        # The edit engine's board, region and ground profiles of that revision (shared with its plans).
        board = editor.board(revision)
        region = editor.region(revision, net)
        rules, ground = checks.design_rules(editor.store.original), R.guess_reference(board)
        profiles = {}
        for layer in dict.fromkeys(t.layer for t in board.tracks if t.net == net):
            profiles.update(editor.profiles(revision, rules, ground, net, layer))
        return {**self.selection_rows(board, region, profiles, net), "revision": revision}

    @staticmethod
    def selection_rows(board, region, profiles, net):
        tracks = [t for t in board.tracks if t.net == net]
        widths = sorted({(t.layer, t.width) for t in tracks})
        segments = []
        for t in tracks:
            # The edit engine's impedance solver uses this same per-segment estimate.
            row = impedance.segment_estimate(region, t.layer, t.width, profiles.get(t.uuid))
            segments.append({"segment": t.uuid, "layer": t.layer, "width": t.width,
                             "length_mm": round(geom.track_length(t), 6), "z0": round(row["z0_ohm"], 2),
                             "eps_eff": round(row["eps_eff"], 3), "model": row["model"], "gap_mm": row["gap_mm"],
                             "gap_used_mm": row["gap_used_mm"], "model_note": row["model_note"]})
        lines = []
        for layer, width in widths:
            rows = [r for r in segments if r["layer"] == layer and r["width"] == width]
            # One line per layer and width: the estimate shared by the most track length, and the range.
            z0 = impedance.representative(rows, "z0")
            first = next(r for r in rows if r["z0"] == z0)
            lines.append({"layer": layer, "width": width, "z0": z0, "eps_eff": first["eps_eff"],
                          "model": first["model"], "gap_used_mm": first["gap_used_mm"],
                          "z0_range": [min(r["z0"] for r in rows), max(r["z0"] for r in rows)],
                          "models": sorted({r["model"] for r in rows}), "segments": len(rows)})
        return {"ok": True, "net": net, "widths": sorted({w for _, w in widths}), "lines": lines,
                "segments": segments, "model": S.MODEL, "description": S.MODEL_DESCRIPTION,
                "line_model": impedance.MODEL_TEXT, "reference_of": region.ref_of, "warnings": region.warnings,
                "tracks": len(tracks), "length_mm": round(sum(geom.track_length(t) for t in tracks), 6)}

    @staticmethod
    def region_json(region):
        return {"ok": True, "net": region.net, "ports": [port_json(p) for p in region.ports],
            "extent": geom.svg_path(region.extent),
            "reference_of": region.ref_of, "warnings": region.warnings}

    def estimate(self, payload, scratch):
        options = display_options(payload)
        region = self.selected_region(name(payload, "net"))
        low = number(payload.get("f_min", S.VIEWER_DEFAULTS["f_min"]), "f_min", 1, 1e11)
        high = number(payload.get("f_max", S.VIEWER_DEFAULTS["f_max"]), "f_max", low, 1e11)
        count = integer(payload.get("n", S.VIEWER_DEFAULTS["n_points"]), "n", 1, 2001)
        if (count == 1) != (low == high):
            raise RequestError("One point requires equal band endpoints; multiple points require an increasing band")
        if not 1 <= len(region.ports) <= 32:
            raise RequestError("Analytical model requires 1..32 ports")
        # Each split point in mock.solve is unioned to an authored track end
        # or via. Two ends per track, one per via and all ports conservatively
        # bound graph nodes. Budget six simultaneous complex F*N*N arrays.
        nodes = (2 * sum(t.net == region.net for t in self.board.tracks)
                 + sum(v.net == region.net for v in self.board.vias) + len(region.ports))
        workspace = count * nodes * nodes * 16 * 6
        if workspace > S.MAX_ANALYTICAL_WORKSPACE_BYTES:
            raise RequestError("Analytical matrix workspace exceeds 256 MiB; reduce frequency points or select a smaller net", 413)
        freqs = np.linspace(low, high, count)
        matrix, meta = mock.solve(self.board, region, freqs, self.profiles(region.net))
        if not np.isfinite(matrix).all():
            raise RequestError("Analytical model returned nonfinite S parameters")
        key = secrets.token_hex(12)
        with TemporaryDirectory(prefix="estimate-", dir=scratch) as temporary:
            path = nport.write_touchstone(Path(temporary) / "estimate", freqs, matrix,
                                         comments=(S.MODEL, S.MODEL_DESCRIPTION))
            touchstone = path.read_text(encoding="utf-8")
        retain(self.results, key, (region, freqs, matrix))
        region_data = self.region_json(region)
        return {**region_data, "key": key, "model": S.MODEL,
                "description": S.MODEL_DESCRIPTION, "freqs": freqs.tolist(), "s": complex_rows(matrix),
                "display": display_components(freqs, matrix, region_data["ports"], **options),
                "meta": {**meta, "solver": S.MODEL}, "lines": meta.get("lines", [])[:40], "touchstone": touchstone}

    def reduce(self, payload):
        options = display_options(payload)
        key = name(payload, "key")
        if key not in self.results:
            raise RequestError("Analytical result is unavailable or expired; run the estimate again", 404, "KeyError")
        self.results.move_to_end(key)
        region, freqs, matrix = self.results[key]
        a = integer(payload.get("from"), "from", 1, len(region.ports)) - 1
        b = integer(payload.get("to"), "to", 1, len(region.ports)) - 1
        others = payload.get("others", "z0")
        if others not in ("z0", "open", "parts"):
            raise RequestError("others must be z0, open or parts")
        ext = [a] if a == b else [a, b]
        inn = [i for i in range(matrix.shape[1]) if i not in ext]
        not_included = []
        if others == "z0" or not inn:
            reduced = matrix[:, ext][:, :, ext]
        else:
            w = 2 * math.pi * freqs
            gamma = np.zeros((len(freqs), len(inn), len(inn)), dtype=complex)
            for k, i in enumerate(inn):
                reflection = np.ones(len(freqs), dtype=complex)
                connection = region.ports[i].connects
                if others == "parts" and connection.get("port"):
                    not_included.append({"port": connection["port"], "part": None, "value": None,
                                         "reason": "A placed port has no part; it is left open", "state": "unattached"})
                    gamma[:, k, k] = reflection
                    continue
                kind = (connection.get("part") or " ")[0].upper()
                val = decode_part(connection.get("value"), connection.get("part") or "")["value_si"]
                if others == "parts" and connection.get("other_net") in region.ref_nets and val is not None and kind in "RLC":
                    z = {"R": np.full(len(w), val, dtype=complex), "L": 1j * w * val,
                         "C": 1 / (1j * w * max(val, 1e-18))}[kind]
                    reflection = nport.load_gamma(z, region.ports[i].z0)
                elif others == "parts":
                    not_included.append({"part": connection.get("part"), "value": connection.get("value"),
                                         "reason": "Unknown nominal value or not a supported shunt to reference",
                                         "state": "unattached"})
                gamma[:, k, k] = reflection
            reduced = nport.terminate(matrix, ext, inn, gamma)
        if not np.isfinite(reduced).all():
            raise RequestError("Analytical termination returned nonfinite S parameters")
        ports = [port_json(region.ports[i]) for i in ext]
        return {"ok": True, "model": S.MODEL, "description": S.MODEL_DESCRIPTION,
                "freqs": freqs.tolist(), "s": complex_rows(reduced), "not_included": not_included,
                "ports": ports, "display": display_components(freqs, reduced, ports, **options)}

    def harp_plan(self, payload, scratch, *, layout_board_pg1=False):
        # These are advertised by the host, never inferred from kit defaults.
        wall = number(payload.get("maximum_wall_seconds"), "maximum_wall_seconds", 1, 604800)
        artifacts = integer(payload.get("maximum_artifact_bytes"), "maximum_artifact_bytes", 1, 2**63 - 1)
        attempt = integer(payload.get("attempt", 0), "attempt", 0, 2**53 - 1)
        # HARP-040: the caller may plan for the multilayer /4 input and may narrow or widen the solve
        # region. Both default to the earlier behaviour (/2, the region's own margin).
        schema = payload.get("input_schema", harp_input.BOARD_INPUT_SCHEMA)
        if schema not in harp_input.INPUT_SCHEMAS:
            raise RequestError("input_schema must be one of: " + ", ".join(harp_input.INPUT_SCHEMAS))
        margin = payload.get("region_margin_mm")
        if margin is not None:
            margin = number(margin, "region_margin_mm", *harp_input.REGION_MARGIN_MM)
        region = self.selected_region(name(payload, "net"), margin)
        result = {**self.region_json(region), "request": None, "client_request_id": None, "cost": None,
                  "notes": [], "admissible": False, "violations": [], "maximum_artifact_bytes": artifacts,
                  "input_schema": schema, "region_margin_mm": region.margin,
                  "region_margin_source": "default" if margin is None else "request", "diagnostics": None}
        if self.board.unfilled_zones and any(p.kind == "port" for p in region.ports):
            # WEB-041: a created board's ground zone is an outline until KiCad fills it.
            result["notes"].append(f"{self.board.unfilled_zones} zones of this revision are not filled, so they carry "
                                   "no reference copper; accept an edit with zones refill first (a port edit refills "
                                   "them by default when kicad-cli is available)")
        try:
            if len(region.ports) != 2:
                raise RequestError("HARP layout requires exactly two 50-ohm ports")
            fixture = payload.get("deembed")
            if "deembed" in payload and (not isinstance(fixture, dict) or fixture.get("schema") != "metaclaw.layout-em-deembed/1"):
                raise RequestError("deembed must be an object with schema metaclaw.layout-em-deembed/1")
            supplied = payload.get("settings", {})
            if not isinstance(supplied, dict):
                raise RequestError("settings must be an object")
            allowed = {*S.HARP_DEFAULTS, "max_wall_s", "parallel_runs", "field_capture"}
            if set(supplied) - allowed:
                raise RequestError("Unknown HARP settings: " + ", ".join(sorted(set(supplied) - allowed)))
            settings = {**S.defaults()["harp"]["settings"], **supplied}
            fit_machine(settings, supplied, result["notes"])
            # The capture block is part of the native input, not a native setting.
            capture = settings.pop("field_capture", None)
            if capture is not None:
                capture = capture_block(capture, len(region.ports))
            settings["max_wall_s"] = min(number(settings.get("max_wall_s", wall), "max_wall_s", 1, float("inf")), wall)
            if "parallel_runs" in settings:
                integer(settings["parallel_runs"], "parallel_runs", 0, 2**64 - 1)
            cells = number(settings["max_cell_mm"], "max_cell_mm (cells through substrate)", 1, 1000)
            heights = [self.board.between(p.layer, p.ref_layer)[0] for p in region.ports if p.ref_layer]
            if not heights:
                raise RequestError("No signal-to-reference substrate thickness is available")
            settings["max_cell_mm"] = min(heights) / cells
            band = payload.get("band", S.HARP_DEFAULTS["solve_band_hz"])
            if not isinstance(band, list) or len(band) != 2:
                raise RequestError("band must be [f_min, f_max] in Hz")
            low = number(band[0], "band minimum", 1e6, 1e11)
            high = number(band[1], "band maximum", low, 1e11)
            if high == low:
                raise RequestError("HARP band must be increasing")
            freqs = np.linspace(low, high, harp_input.MAX_NATIVE_FREQUENCIES)
            with TemporaryDirectory(prefix="plan-", dir=scratch) as temporary:
                caps = {"orthogonal_only": True}
                if schema != harp_input.BOARD_INPUT_SCHEMA:
                    caps["input_schema"] = schema
                folder = harp.prepare(self.board, region, freqs, temporary, caps, settings)
                read = lambda leaf: json.loads((folder / leaf).read_text(encoding="utf-8"))
                layers = read("layers_ortho.json")
                result["diagnostics"] = harp_input.plan_diagnostics(layers, schema)
                request = harp_input.map_job(read("job.json"), layers,
                                             read("ports.json"), settings, result["notes"], schema=schema)
            if capture is not None:
                request["input"]["field_capture"] = capture
                # harp_cost.estimate counts the capture run (HARP-040), so the note says so.
                result["notes"].append("Field capture adds one native run on one mesh level; the cost estimate includes it")
            if fixture is not None:
                # Preserve the requested postprocessing exactly. Layout EM owns the feed geometry and fit checks.
                request["input"]["deembed"] = fixture
                result["notes"].append("Reference-plane shifts use the supplied uniform feed fixtures and are checked by the layout worker")
            result["notes"] = [note.replace("HARP solved ", "HARP plan uses ").replace(
                "; the adapter interpolates to the requested points", "; display the native frequency points")
                for note in result["notes"]]
            if len(encode(request)) > S.MAX_PLAN_BYTES:
                raise RequestError("HARP request exceeds the host's 4 MiB input bound")
            result["request"] = request
            identity = json.dumps({"version": S.PLANNER_VERSION, "request": request, "attempt": attempt},
                                  sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
            result["client_request_id"] = "board-" + hashlib.sha256(identity).hexdigest()[:56]
            inventory = payload.get("device_inventory")
            if inventory is not None and (not isinstance(inventory, list)
                                          or any(not isinstance(row, dict) for row in inventory)):
                raise RequestError("device_inventory must be a list of device objects")
            host = None
            if layout_board_pg1 and settings["device"] == "cpu":
                host = harp_cost.local_host(group_placement=True)
            cost = harp_cost.estimate(request["input"], strict=False, host=host,
                cell_steps_per_s_at_16_threads=settings["cell_steps_per_s_at_16_threads"],
                cell_steps_per_s_cuda=settings["cell_steps_per_s_cuda"],
                device_inventory=inventory, maximum_wall_seconds=wall)
            result["cost"] = cost
            result["violations"].extend(cost["violations"])
            if cost["exceeds_wall_limit"]:
                result["violations"].append("Estimated HARP wall time exceeds the host-clamped max_wall_s")
            # Result-size admission belongs to the durable host. We carry its
            # budget explicitly, without pretending the mesh estimates bytes on disk.
            result["admissible"] = not result["violations"]
        except (ValueError, KeyError, TypeError, OverflowError, GEOSException) as exc:
            result["violations"].append(str(exc).strip("'\""))
        return result


ASSISTANT_ROUTES = ("assistant-tools", "assistant-call")
PORTS_SCHEMA = "metaclaw.board-ports/1"
# What a stored board folder may hold: the opened board, its record and, once sent, its project
# file and its models document (models_store).
STORED_FILES = ("board.kicad_pcb", "meta.json", "board.kicad_pro", models_store.FILE)
PROJECT_FILE = "board.kicad_pro"
VIEWS_PER_BOARD = 4                     # revisions of one board whose read view (App) is kept
# Read routes that answer for the head revision unless the body names one ({"revision": "r0003"}).
VIEW_OPERATIONS = ("component", "via", "reduce", "block", "network-plan", "blocks", "coverage", "parts",
                   "estimate", "harp-plan", "document", "inventory", "brep-model", "ports")


class FileReply:
    """A reply of exact bytes (not JSON); worker.py sends it with its own content type."""

    def __init__(self, data, content_type, filename):
        self.data, self.content_type, self.filename = data, content_type, filename


EDIT_ROUTES = {"edit-plan": "plan", "edit-check": "check", "edit-accept": "accept", "revisions": "revisions",
               "revision": "revision", "revision-restore": "restore", "revision-undo": "undo",
               "revision-compare": "compare", "revision-layer": "layer", "edit-prewarm": "prewarm_route"}


class BoardService:
    def __init__(self, root, kicad_cli=None, *, worker_memory=None):
        self.root = Path(root)
        if not self.root.is_absolute():
            raise ValueError("--root must be an absolute data directory")
        self.root.mkdir(parents=True, exist_ok=True)
        self.root = self.root.resolve()
        self.boards, self.scratch = self.root / "boards", self.root / "tmp"
        self.revision_root = self.root / "revisions"
        for folder in (self.boards, self.scratch, self.revision_root):
            if folder.is_symlink() or folder.resolve().parent != self.root:
                raise ValueError("Board storage must stay inside the data root")
            folder.mkdir(exist_ok=True)
        self._apps = OrderedDict()
        # A dedicated worker supplies its own private commit counter. A service
        # embedded in another process must not charge unrelated memory to its boards.
        self._worker_memory = worker_memory
        self.host_limits = {}              # the host's bounds, from its capabilities request
        self.layout_board_pg1 = False      # selected layout worker, from the private host handshake
        # Requests in flight: the boards' background precompute waits for a quiet moment (prewarm.Gate).
        self.gate = Gate()
        # KiCad's command line referees edits (DRC) and refills zones. Absent, those
        # steps refuse explicitly; other operations are unaffected.
        self.kicad_cli = None if kicad_cli is False else checks.find_kicad_cli(kicad_cli)
        # KiCad run folders a killed worker left behind (this data root has one owner).
        checks.sweep_scratch(self.scratch)
        checks.reopen(self.scratch)

    # The host sends its own bounds with the capabilities request (``host_limits``).
    # Each limit in force is the smaller of this worker's and the host's; a host
    # that sends none leaves this worker's limits (the host clamps them itself).
    HOST_LIMIT_KEYS = {"maximum_request_bytes": "MAX_REQUEST_BYTES",
                       "maximum_response_bytes": "MAX_RESPONSE_BYTES",
                       "request_timeout_seconds": "REQUEST_TIMEOUT_SECONDS"}

    def limit(self, key):
        """The limit in force: this worker's, lowered to the host's when the host sent one."""
        own = getattr(S, self.HOST_LIMIT_KEYS[key])
        host = self.host_limits.get(key)
        return own if host is None else min(own, host)

    def admit_host_limits(self, raw, content_type):
        """Read the private host bounds and selected layout-worker fact, when present."""
        if not raw:
            return
        body = self.payload(raw, content_type)
        limits = body.get("host_limits")
        if not isinstance(limits, dict) or set(limits) - set(self.HOST_LIMIT_KEYS):
            raise RequestError("host_limits must be an object with keys from: " + ", ".join(self.HOST_LIMIT_KEYS))
        for key, value in limits.items():
            integer(value, f"host_limits.{key}", 1, 2**63 - 1)
        self.host_limits = dict(limits)
        self.layout_board_pg1 = body.get("board_cpu_group_placement") == "windows_pg1_idle_group_v1"

    def capabilities(self):
        request, seconds = self.limit("maximum_request_bytes"), self.limit("request_timeout_seconds")
        return {"schema": S.SCHEMA, "ready": True, "dependencies": {"numpy": True, "shapely": True, "scipy": True},
                "limits": {"maximum_request_bytes": request,
                           "maximum_plan_bytes": S.MAX_PLAN_BYTES,
                           "maximum_response_bytes": self.limit("maximum_response_bytes"),
                           "maximum_analytical_workspace_bytes": S.MAX_ANALYTICAL_WORKSPACE_BYTES,
                           "maximum_board_cache_bytes": S.CACHE_MAX_BYTES,
                           "request_timeout_seconds": seconds,
                           "maximum_project_bytes": S.MAX_PROJECT_BYTES},
                "uploads": {"content_type": "application/octet-stream", "extension": ".kicad_pcb",
                            "maximum_bytes": request,
                            "deadline_seconds": seconds, "deadline_owner": "host",
                            # The board's project file, sent after the board (boards/<id>/project).
                            "project": {"route": "boards/<id>/project", "method": "POST",
                                        "content_type": "application/json", "extension": ".kicad_pro",
                                        "maximum_bytes": S.MAX_PROJECT_BYTES}},
                # One board of record (WEB-041): boards the service writes itself, stored like an upload.
                "creates": {"empty": {"route": "boards/create-empty", "schema": board_worker.EMPTY_SCHEMA},
                            "draft": {"route": "boards/create-from-draft", "schema": board_worker.DRAFT_SCHEMA},
                            "method": "POST", "content_type": "application/json",
                            "reply_schema": board_worker.CREATED_SCHEMA,
                            "maximum_bytes": min(request, board_worker.MAX_DRAFT_BYTES),
                            "copper_layers": sorted(board_worker.COPPER_LAYERS), "zones_filled": False},
                "reads": {"revision": "head unless the request names one", "document": "boards/<id>/document",
                          "inventory": "boards/<id>/inventory", "file": "boards/<id>/file",
                          "revision_file": "boards/<id>/revisions/<revision>/file"},
                "analytical": {"model": S.MODEL, "description": S.MODEL_DESCRIPTION},
                # WEB-041: explicit 50-ohm port objects. The planners use a net's port objects instead of its pads.
                "ports": {"route": "boards/<id>/ports", "schema": PORTS_SCHEMA, "row_schema": port_objects.ROW_SCHEMA,
                          "text_schema": port_objects.TEXT_SCHEMA, "layer": port_objects.LAYER,
                          "operations": ["add_port", "edit_port", "remove_port"],
                          "default_z0_ohm": port_objects.DEFAULT_Z0_OHM, "maximum_ports": port_objects.MAX_PORTS,
                          "draft_field": "ports"},
                # "input_schema" is the default of a plan; "input_schemas" lists what a plan may name.
                "harp": {"planning_only": True, "input_schema": harp_input.BOARD_INPUT_SCHEMA,
                         "input_schemas": list(harp_input.INPUT_SCHEMAS),
                         "region_margin_mm": {"field": "region_margin_mm",
                                              "minimum": harp_input.REGION_MARGIN_MM[0],
                                              "maximum": harp_input.REGION_MARGIN_MM[1],
                                              "default": "region"},
                         "diagnostics_schema": harp_input.PLAN_DIAGNOSTICS_SCHEMA,
                         "host_limits_required": ["maximum_wall_seconds", "maximum_artifact_bytes"],
                         # WEB-069: the summary of a completed native result (magnitude, phase, judged checks).
                         "result_route": "boards/<id>/harp-result", "result_schema": harp_summary.RESULT_SCHEMA},
                "edits": {"operations": list(EDIT_OPERATIONS),
                          "routes": sorted(EDIT_ROUTES), "kicad_drc": bool(self.kicad_cli),
                          "revision_schema": "metaclaw.board-revision/1",
                          # A plan carries KiCad's DRC comparison (one KiCad pass per plan); per-revision
                          # values are computed in the background when a board is opened and after accepts.
                          "plan_produces_drc": bool(self.kicad_cli), "prewarm": True},
                "assistant": {"routes": list(ASSISTANT_ROUTES), "tools_schema": assistant_tools.TOOLS_SCHEMA,
                              "result_schema": assistant_tools.RESULT_SCHEMA,
                              "summary_limit": assistant_tools.SUMMARY_LIMIT,
                              "plan_summary_limit": assistant_tools.PLAN_SUMMARY_LIMIT,
                              "features": list(assistant_tools.FEATURES), "accepts_edits": False,
                              "schema_text": "ordered"},
                # Device and IC models with pin maps, one document per stored board (WEB-039). PUT is the
                # route; POST carries the same body for a host that forwards only GET and POST.
                "models": {"route": "boards/<id>/models", "read": "GET", "write": ["PUT", "POST"],
                           "content_type": "application/json", "schema": models_store.SCHEMA,
                           "reads_schemas": list(models_store.READABLE_SCHEMAS),
                           "kinds": list(models_store.KINDS), "pin_roles": list(models_store.ROLES),
                           "limits": {"maximum_document_bytes": models_store.MAX_DOCUMENT_BYTES,
                                      "maximum_touchstone_bytes": models_store.MAX_TOUCHSTONE_BYTES,
                                      "maximum_devices": models_store.MAX_DEVICES,
                                      "maximum_pins": models_store.MAX_PINS,
                                      "maximum_ports": models_store.MAX_PORTS}},
                # The board as named solid parts (SOL-004); read-only, head revision unless the body names one.
                "brep": {"route": "boards/<id>/brep-model", "method": "POST", "schema": brep.SCHEMA,
                         "model_schema": brep.MODEL_SCHEMA, "units": "mm", "frame": dict(brep.FRAME),
                         "fields": list(App.BREP_FIELDS), "max_parts_default": brep.MAX_PARTS,
                         "max_parts_limit": brep.MAX_PARTS_LIMIT, "max_vertices": brep.MAX_VERTICES,
                         "material_catalogue": board_materials.available()}}

    def directory(self, identity):
        if not BOARD_ID.fullmatch(identity):
            raise RequestError("Invalid board id", 400)
        path = self.boards / identity
        if path.is_symlink() or path.resolve().parent != self.boards or not path.is_dir():
            raise RequestError("Board not found", 404, "KeyError")
        for leaf in STORED_FILES:
            if (path / leaf).is_symlink():
                raise RequestError("Linked board storage is refused", 400)
        return path

    def _make_app_room(self, incoming_bytes=0, *, keep_active=False):
        """Reserve space before parsing. Keep the active editor usable after a request."""
        minimum = 1 if keep_active else 0
        max_entries = S.CACHE_SIZE if keep_active else S.CACHE_SIZE - 1
        reserve = incoming_bytes * S.BOARD_MEMORY_MULTIPLIER
        estimated = sum(app.source_size for app in self._apps.values()) * S.BOARD_MEMORY_MULTIPLIER
        while len(self._apps) > minimum:
            private = self._worker_memory() if self._worker_memory is not None else None
            # JSON and base64 framing need room in addition to the next board.
            measured = (private + S.REPLY_WORKSPACE_BYTES) if private is not None else 0
            if len(self._apps) <= max_entries and max(estimated, measured) + reserve <= S.CACHE_MAX_BYTES:
                break
            _, evicted = self._apps.popitem(last=False)
            estimated -= evicted.source_size * S.BOARD_MEMORY_MULTIPLIER
            _close_app_editor(evicted)
            del evicted
            gc.collect()

    def app(self, identity):
        folder = self.directory(identity)
        if identity not in self._apps:
            path = folder / "board.kicad_pcb"
            self._make_app_room(path.stat().st_size)
            self._apps[identity] = App.open_stored(path)
        self._apps.move_to_end(identity)
        app = self._apps[identity]
        if getattr(app, "editor", None) is None:
            meta = json.loads((folder / "meta.json").read_bytes())
            app.editor = Editor(RevisionStore(self.revision_root / identity, folder / "board.kicad_pcb",
                                              meta.get("created_at")), self.scratch, self.kicad_cli, self.gate,
                                opened=(app.root_document, app.board))
            # What the first plan needs (baseline DRC, parsed board, scene) starts now, in the background.
            app.editor.prewarm()
        return app

    def resolve_revision(self, app, revision=None):
        """``revision`` when it names an existing revision of the board, else the head when it is None."""
        if revision is None:
            return app.editor.store.head()
        if not isinstance(revision, str) or not REVISION_ID.fullmatch(revision):
            raise RequestError("revision must be a revision id such as r0001")
        if not app.editor.store.exists(revision):
            raise RequestError(f"Revision {revision} does not exist", 404, "KeyError")
        return revision

    def view(self, identity, revision=None):
        """The read view (App) of one revision of a stored board: the head unless ``revision`` is named.

        r0000 is the opened board's own App. Any other revision gets an App over the edit
        engine's board of that revision (one parse, shared with its plans), with the opened
        board's project rules and models; the last few are kept per board.
        """
        app = self.app(identity)
        revision = self.resolve_revision(app, revision)
        if revision == ROOT_ID:
            return app
        views = app.__dict__.setdefault("views", OrderedDict())
        if revision not in views:
            view = App(board=app.editor.board(revision), home=app.rules_path, cfg=app.cfg, revision=revision)
            view.editor = app.editor
            views[revision] = view
            while len(views) > VIEWS_PER_BOARD:
                views.popitem(last=False)
        views.move_to_end(revision)
        return views[revision]

    def forget(self, identity):
        """Drop a board's retained App and editor (its background work stops; nothing on disk changes)."""
        gone = self._apps.pop(identity, None)
        if getattr(gone, "editor", None) is not None:
            gone.editor.close(terminate=False)

    def store_project(self, identity, raw, content_type):
        """Store the board's KiCad project file (``.kicad_pro``, JSON) beside the opened board.

        Its net classes and rule minimums then govern the checks, the edit engine and the KiCad
        DRC referee (kicad-cli reads the project beside the board). Sending it again replaces it.
        """
        folder = self.directory(identity)
        if content_type.split(";", 1)[0].strip().lower() != "application/json":
            raise RequestError("Project uploads require application/json (the .kicad_pro file)", 415)
        if not raw:
            raise RequestError("Empty project upload")
        if len(raw) > S.MAX_PROJECT_BYTES:
            raise RequestError(f"Project file must be at most {S.MAX_PROJECT_BYTES} bytes", 413)
        try:
            value = json.loads(raw.decode("utf-8"), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise RequestError("The project file is not KiCad project JSON", 400, "InvalidProject") from exc
        if not isinstance(value, dict) or not isinstance(value.get("meta"), dict) or not (
                isinstance(value.get("board"), dict) or isinstance(value.get("net_settings"), dict)):
            raise RequestError("The project file is not a KiCad project (.kicad_pro)", 400, "InvalidProject")
        try:
            rules = checks.design_rules(None, project_data=value, project_name=PROJECT_FILE)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise RequestError(f"The project's design rules cannot be read: {exc}", 400, "InvalidProject") from exc
        staging = folder / f".{PROJECT_FILE}-{secrets.token_hex(4)}.tmp"
        staging.write_bytes(raw)
        staging.replace(folder / PROJECT_FILE)
        meta_path = folder / "meta.json"
        meta = json.loads(meta_path.read_bytes())
        meta["project"] = {"size_bytes": len(raw),
                           "stored_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        staging = folder / f".meta-{secrets.token_hex(4)}.tmp"
        staging.write_bytes(encode(meta))
        staging.replace(meta_path)
        # Everything computed with the earlier rules (scene, profiles, plans, baseline DRC, the
        # document's design_rules, revision views) is dropped; the parsed board is kept.
        app = self._apps.get(identity)
        if app is not None:
            if getattr(app, "editor", None) is not None:
                app.editor.close(terminate=False)
            with app._lock:
                app.editor = app.assistant = None
                app._scene, app._board, app._full = None, None, None
                app._profiles.clear()
                app.results.clear()
                app.__dict__.pop("views", None)
        self.app(identity)                 # a new editor; its background precompute starts again
        return {"ok": True, "id": identity, "project": meta["project"], "design_rules": rules_summary(rules)}

    # ---- device and IC models (WEB-039) -----------------------------------------
    def _models(self, identity):
        return models_store.ModelsStore(self.directory(identity), self.scratch)

    @staticmethod
    def _models_reply(identity, store, document):
        return {"ok": True, "id": identity, "schema": models_store.SCHEMA, "stored_schema": store.stored_schema(),
                "kinds": list(models_store.KINDS), "devices": models_store.summary(document), "models": document}

    def models_read(self, identity):
        """The board's models document as schema /2 (a stored /1 file is read, never rewritten, by this)."""
        store = self._models(identity)
        try:
            return self._models_reply(identity, store, store.load())
        except models_store.ModelsError as exc:
            raise RequestError(str(exc), exc.status, "ModelsRefused") from exc

    def models_write(self, identity, raw, content_type):
        """Validate and store the board's models document; a device that names a component is bound to it.

        The binding is checked against the head revision's components (pads and their nets).
        Nothing is stored when anything is refused.
        """
        store = self._models(identity)
        if not raw:
            raise RequestError("Empty models document")
        if len(raw) > models_store.MAX_DOCUMENT_BYTES:
            raise RequestError(f"The models document must be at most {models_store.MAX_DOCUMENT_BYTES} bytes", 413)
        body = self.payload(raw, content_type)
        try:
            components = None
            devices = body.get("devices")
            stored = store.load()["devices"] if body.get("schema") == models_store.LEGACY_SCHEMA else {}
            if any(isinstance(d, dict) and "reference" in d
                   for d in (*(devices.values() if isinstance(devices, dict) else ()), *stored.values())):
                components = self.view(identity).document()["components"]
            document = store.save(body, components)
            return self._models_reply(identity, store, document)
        except models_store.ModelsError as exc:
            raise RequestError(str(exc), exc.status, "ModelsRefused") from exc

    def board_file(self, identity, revision=None):
        """The exact bytes of a revision's ``.kicad_pcb`` (the head unless ``revision`` is named)."""
        app = self.app(identity)
        revision = self.resolve_revision(app, revision)
        try:
            data = app.editor.store.path(revision).read_bytes()
        except RevisionError as exc:
            raise RequestError(str(exc), 404, "KeyError") from exc
        if len(data) > self.limit("maximum_response_bytes"):
            raise RequestError("Response body is too large", 413)
        return FileReply(data, "application/octet-stream", f"board-{identity}-{revision}.kicad_pcb")

    def close(self):
        """Stop every board's background work and end its running kicad-cli processes (worker shutdown)."""
        editors = [app.editor for app in list(self._apps.values()) if getattr(app, "editor", None) is not None]
        for editor in editors:
            editor.stop()                  # no background step starts once the gate below opens
        self.gate.close()
        for editor in editors:
            editor.close()
        # The runs that were ended leave their folders to their threads; remove what is still there.
        checks.sweep_scratch(self.scratch, older_than_seconds=-1.0)

    def store(self, raw, content_type):
        media, *parameters = [part.strip().lower() for part in content_type.split(";")]
        if media != "application/octet-stream":
            raise RequestError("Board uploads require application/octet-stream", 415)
        # "application/octet-stream; inventory=later": the reply is the board document without the
        # inventory and parts, which GET boards/<id>/inventory and parts give when they are needed.
        later = "inventory=later" in parameters
        if not raw:
            raise RequestError("Empty board upload")
        return self._store(raw, later)

    def store_created(self, raw, origin, title):
        """Store board text this service wrote (worker.create_empty_board / create_board_from_draft,
        WEB-041) exactly like an upload: the same parse, bounds, revisions and precompute. The
        board's meta.json also says where the board came from and what the request called it."""
        return self._store(raw, False, {"origin": origin, "title": title})

    def _store(self, raw, later, created=None):
        identity = secrets.token_hex(12)
        with TemporaryDirectory(prefix="upload-", dir=self.scratch) as temporary:
            folder = Path(temporary)
            source = folder / "board.kicad_pcb"
            source.write_bytes(raw)
            try:
                self._make_app_room(len(raw))
                app = App.open_stored(source, raw.decode("utf-8"))
                info = app.document() if later else app.board_json()
                reply = {"ok": True, "id": identity, "revision": ROOT_ID, "board": info}
                # Validate JSON/finite geometry before retaining any upload.
                reply_bytes = len(encode(reply))
            except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, OverflowError,
                    GEOSException) as exc:
                raise RequestError("Malformed KiCad board", 400, "InvalidBoard") from exc
            # The worker refuses a reply above its response bound; refuse such an upload here,
            # before anything is stored or retained, so a refused board is never listed.
            if reply_bytes > self.limit("maximum_response_bytes"):
                raise RequestError("Response body is too large", 413)
            metadata = {"id": identity, "name": source.name, "size_bytes": len(raw),
                        "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
            if created:
                metadata.update(created)
            (folder / "meta.json").write_bytes(encode(metadata))
            target = self.boards / identity
            # Publish the complete pair atomically; TemporaryDirectory tolerates
            # its original path no longer existing after the rename.
            folder.replace(target)
            app.board.path = target / source.name
            self._apps[identity] = app
        self.app(identity)                 # creates the board's editor, which starts its background precompute
        return reply

    @staticmethod
    def payload(raw, content_type):
        if raw and content_type.split(";", 1)[0].strip().lower() != "application/json":
            raise RequestError("Operations require application/json", 415)
        try:
            value = json.loads(raw or b"{}", parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise RequestError("Invalid JSON operation body") from exc
        if not isinstance(value, dict):
            raise RequestError("Operation body must be an object")
        return value

    def dispatch(self, method, path, raw, content_type):
        with self.gate:                    # background precompute stays out of the way of this request
            try:
                return self._dispatch(method, path, raw, content_type)
            finally:
                self._make_app_room(keep_active=True)

    def _dispatch(self, method, path, raw, content_type):
        if len(raw) > self.limit("maximum_request_bytes"):
            raise RequestError("Request body is too large", 413)
        if not path.startswith(PREFIX) or any(c in path for c in "?#%\\\x00"):
            raise RequestError("Unknown board service route", 404)
        route = path[len(PREFIX):]
        if method == "GET" and route == "capabilities":
            self.admit_host_limits(raw, content_type)
            return self.capabilities()
        if route == "boards":
            if method == "POST":
                return self.store(raw, content_type)
            if method == "GET":
                rows = []
                for folder in sorted(self.boards.iterdir()):
                    if BOARD_ID.fullmatch(folder.name):
                        directory = self.directory(folder.name)
                        rows.append(json.loads((directory / "meta.json").read_bytes()))
                return {"ok": True, "boards": rows}
        parts = route.split("/")
        if method == "POST" and len(parts) == 2 and parts[0] == "boards" and parts[1] in board_worker.CREATE_ROUTES:
            # One board of record (WEB-041): an empty board or a page's draft becomes a stored board.
            if len(raw) > board_worker.MAX_DRAFT_BYTES:
                raise RequestError("Board draft is too large", 413)
            if content_type.split(";", 1)[0].strip().lower() != "application/json":
                raise RequestError("Operations require application/json", 415)
            try:
                return getattr(board_worker, board_worker.CREATE_ROUTES[parts[1]])(self, self.payload(raw, content_type))
            except board_worker.DraftRefused as exc:
                raise RequestError(str(exc), 400, "DraftRefused") from exc
        if len(parts) in (2, 3, 4, 5) and parts[0] == "boards":
            identity = parts[1]
            folder = self.directory(identity)
            # Reads answer for the head revision (item 8 of board-service.md: an accepted edit
            # is what the page reads next); the POST forms take {"revision": ...} as well.
            if method == "GET" and len(parts) == 2:
                view = self.view(identity)
                return {"ok": True, "id": identity, "revision": view.revision, "board": view.board_json()}
            if method == "GET" and len(parts) == 3 and parts[2] in ("blocks", "coverage", "parts", "inventory",
                                                                    "document", "ports"):
                return self.read(self.view(identity), parts[2], {}, identity)
            if method == "GET" and len(parts) == 3 and parts[2] == "file":
                return self.board_file(identity)
            if method == "GET" and len(parts) == 5 and parts[2] == "revisions" and parts[4] == "file":
                return self.board_file(identity, parts[3])
            if method == "GET" and len(parts) == 3 and parts[2] == "revisions":
                return self.app(identity).editor.revisions()
            if method == "GET" and len(parts) == 4 and parts[2] == "block":
                return self.read(self.view(identity), "block", {"id": parts[3]}, identity)
            if method == "POST" and len(parts) == 3 and parts[2] == "project":
                return self.store_project(identity, raw, content_type)
            if len(parts) == 3 and parts[2] == "models":
                if method == "GET":
                    return self.models_read(identity)
                if method in ("PUT", "POST"):
                    return self.models_write(identity, raw, content_type)
            if method == "POST" and len(parts) == 3:
                payload = self.payload(raw, content_type)
                operation = parts[2]
                if operation == "remove":
                    # Only these files belong to storage. Do not recursively
                    # delete an unexpected tree or another owner's scratch.
                    present = {p.name for p in folder.iterdir()}
                    if not {"board.kicad_pcb", "meta.json"} <= present or present - set(STORED_FILES):
                        raise RequestError("Unexpected files in board storage", 409)
                    # Stop this board's background precompute first: it reads the stored board.
                    # Its KiCad runs work on private copies; other boards' runs share the scratch
                    # folder, so no process is ended here.
                    self.forget(identity)
                    try:
                        RevisionStore(self.revision_root / identity, folder / "board.kicad_pcb").remove_all()
                    except RevisionError as exc:
                        raise RequestError(str(exc), 409) from exc
                    for leaf in [leaf for leaf in STORED_FILES if leaf in present]:
                        for attempt in range(20):
                            try:
                                (folder / leaf).unlink()
                                break
                            except PermissionError:      # a background read still holds the file (Windows)
                                if attempt == 19:
                                    raise
                                time.sleep(0.025)
                    folder.rmdir()
                    return {"ok": True, "id": identity}
                if operation == "harp-result":
                    # WEB-069: summarises the completed native result the page sends. WEB-071: the native record
                    # names its ports only P1 and P2, so they are named here from the head revision's region when
                    # every port lies exactly on one of that net's ports; otherwise they stay unnamed.
                    summary = harp_summary.board_result(payload)
                    return self.name_harp_ports(identity, payload, summary)
                if operation in VIEW_OPERATIONS:
                    revision = payload.pop("revision", None)
                    return self.read(self.view(identity, revision), operation, payload, identity)
                app = self.app(identity)
                if operation in EDIT_ROUTES:
                    try:
                        method_name = EDIT_ROUTES[operation]
                        call = getattr(app.editor, method_name)
                        return call() if method_name == "revisions" else call(payload)
                    except EditRefused as exc:
                        raise RequestError(str(exc), exc.status, "EditRefused") from exc
                    except RevisionError as exc:
                        raise RequestError(str(exc), 404, "KeyError") from exc
                if operation in ASSISTANT_ROUTES:
                    if getattr(app, "assistant", None) is None:
                        app.assistant = assistant_tools.Toolbox(app)
                    try:
                        if operation == "assistant-tools":
                            return app.assistant.definitions(payload)
                        # Tool outcomes, including refusals and bad arguments, are results
                        # for the model; only a broken request is an HTTP error.
                        return app.assistant.call(payload)
                    except assistant_tools.ToolError as exc:
                        raise RequestError(str(exc)) from exc
                if operation == "layer":
                    revision = self.resolve_revision(app, payload.get("revision"))
                    if revision == ROOT_ID:
                        return app.layer_json(name(payload, "name"))
                    try:                   # the edit engine's drawing of that revision (as revision-layer)
                        return app.editor.layer({"revision": revision, "name": name(payload, "name")})
                    except EditRefused as exc:
                        raise RequestError(str(exc), exc.status, "EditRefused") from exc
                if operation == "selection":
                    # Like every other read route (RT-017): without "revision" this describes the head;
                    # the page's client always names the revision it shows and checks the echo.
                    revision = self.resolve_revision(app, payload.get("revision"))
                    return app.selection_json(name(payload, "net"), None if revision == ROOT_ID else revision)
        raise RequestError("Unknown board service route", 404)

    def name_harp_ports(self, identity, payload, summary):
        """Board port names for a HARP summary's ports, matched by exact native position (WEB-071).

        The native input records each port at ``at_mm`` = (x, -y) of the board point. A port is named only when
        all of them match distinct ports of the requested net at the head revision within 1e-4 mm.
        """
        dataset = payload["result"].get("dataset") or {}
        source = dataset.get("source_input") if isinstance(dataset.get("source_input"), dict) else {}
        native = source.get("ports") if isinstance(source.get("ports"), list) else []
        rows = summary.get("ports") or []
        if not rows or len(native) != len(rows) or any(isinstance(row, dict) and row.get("name") for row in rows):
            return summary
        try:
            region = self.view(identity, None).selected_region(payload["net"])
        except (RequestError, KeyError, ValueError):
            return summary
        names = []
        for port in native:
            at = port.get("at_mm") if isinstance(port, dict) else None
            if not (isinstance(at, list) and len(at) == 2 and all(type(v) in (int, float) for v in at)):
                return summary
            hits = [p.name for p in region.ports if abs(p.x - at[0]) <= 1e-4 and abs(p.y + at[1]) <= 1e-4]
            if len(hits) != 1:
                return summary
            names.append(hits[0])
        if len(set(names)) != len(names):
            return summary
        return {**summary, "ports": [{**row, "name": name} for row, name in zip(rows, names)]}

    def read(self, view, operation, payload, identity):
        """A read route on one revision's view; the reply says which revision it describes."""
        if operation == "document":
            if set(payload) - {"inventory"} or type(payload.get("inventory", True)) is not bool:
                raise RequestError("document takes an optional boolean inventory")
            board = view.board_json() if payload.get("inventory", True) else view.document()
            out = {"ok": True, "id": identity, "board": board}
        elif operation == "inventory":
            out = {"ok": True, "inventory": view.inventory(), "parts": view.part_rows()}
        elif operation in ("blocks", "coverage", "parts"):
            out = getattr(view, operation)()
        elif operation == "estimate":
            out = view.estimate(payload, self.scratch)
        elif operation == "harp-plan":
            out = view.harp_plan(payload, self.scratch, layout_board_pg1=self.layout_board_pg1)
        elif operation == "brep-model":
            out = view.brep_model(payload, identity)
        else:
            out = getattr(view, operation.replace("-", "_"))(payload)
        return {**out, "revision": view.revision}
