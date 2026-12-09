"""Isolated JSON-lines transport for the persistent Board Studio service."""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
from pathlib import Path
import re
import sys
import traceback

from . import settings as S

_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}\Z")

# ---- one board of record (WEB-041) --------------------------------------------------------------
# A project that starts without a KiCad file still gets a board the service holds: an empty board
# ("create empty board") or the board a page drafted. Both are written as KiCad board text and then
# stored exactly like an upload, so the same reads, edits, checks, solves and revisions apply.
# Nothing here estimates or solves anything; a created board is input geometry only.
EMPTY_SCHEMA = "metaclaw.board-empty/1"
DRAFT_SCHEMA = "metaclaw.board-draft/1"
CREATED_SCHEMA = "metaclaw.board-created/1"
CREATE_ROUTES = {"create-empty": "create_empty_board", "create-from-draft": "create_board_from_draft"}
MAX_DRAFT_BYTES = 4 << 20
MAX_OUTLINE_POINTS = 512
MAX_DRAFT_ITEMS = 20000          # tracks, vias, holes and zones, each
MAX_TRACK_POINTS = 4096
MAX_COORDINATE_MM = 2000.0
MIN_BOARD_MM, MAX_BOARD_MM = 1.0, 1000.0
COPPER_LAYERS = {2: ("F.Cu", "B.Cu"), 4: ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")}
_LAYER_NUMBERS = {"F.Cu": 0, "B.Cu": 2, "In1.Cu": 4, "In2.Cu": 6}
_NET = re.compile(r"[A-Za-z0-9_+\-./~]{1,64}\Z")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,63}\Z")
_EMPTY_KEYS = {"schema", "name", "width_mm", "height_mm", "copper_layers", "dielectric"}
_DRAFT_KEYS = {"schema", "name", "outline_mm", "copper_layers", "dielectric", "tracks", "vias", "holes", "zones",
               "ports"}
# WEB-041: a draft may place explicit 50-ohm port objects (ports.py); each is checked on the created board.
_PORT_KEYS = ("name", "net", "layer", "at_mm", "width_mm", "reference_net", "reference_layer", "z0_ohm", "axis")
DEFAULT_DIELECTRIC = {"material": "FR4", "thickness_mm": 1.5, "epsilon_r": 4.4, "loss_tangent": 0.02}
COPPER_THICKNESS_MM = 0.035


class DraftRefused(ValueError):
    """A create request this service does not turn into a board; the message names the field."""


def _fmt(value):
    text = format(round(float(value), 6), "f").rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _finite(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or not low <= value <= high:
        raise DraftRefused(f"{name} must be a number from {_fmt(low)} to {_fmt(high)}")
    return float(value)


def _point(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise DraftRefused(f"{name} must be [x, y] in mm")
    return (_finite(value[0], name, -MAX_COORDINATE_MM, MAX_COORDINATE_MM),
            _finite(value[1], name, -MAX_COORDINATE_MM, MAX_COORDINATE_MM))


def _rows(payload, key):
    rows = payload.get(key, [])
    if not isinstance(rows, list) or len(rows) > MAX_DRAFT_ITEMS or any(not isinstance(r, dict) for r in rows):
        raise DraftRefused(f"{key} must be a list of at most {MAX_DRAFT_ITEMS} objects")
    return rows


def _only(row, allowed, name):
    extra = sorted(set(row) - set(allowed))
    if extra:
        raise DraftRefused(f"{name} has unknown field {extra[0]}")


def _net(row, name):
    net = row.get("net")
    if not isinstance(net, str) or not _NET.fullmatch(net):
        raise DraftRefused(f"{name}.net must be 1 to 64 characters of letters, digits and _+-./~")
    return net


def _area(points):
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))


def _polygon(value, name):
    if not isinstance(value, list) or not 3 <= len(value) <= MAX_OUTLINE_POINTS:
        raise DraftRefused(f"{name} must be 3 to {MAX_OUTLINE_POINTS} points")
    points = [_point(p, name) for p in value]
    if points[0] == points[-1]:
        points.pop()                  # a closed ring repeats its first point; the board text does not
    if len(points) < 3 or len(set(points)) != len(points) or abs(_area(points)) < 1e-6:
        raise DraftRefused(f"{name} must enclose an area and repeat no point")
    return points


def _common(payload, allowed, schema):
    if not isinstance(payload, dict):
        raise DraftRefused("Create request must be an object")
    _only(payload, allowed, "request")
    if payload.get("schema") != schema:
        raise DraftRefused(f"schema must be {schema}")
    name = payload.get("name", "board")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise DraftRefused("name must be 1 to 64 characters of letters, digits, space and _.-")
    layers = payload.get("copper_layers", 2)
    if isinstance(layers, bool) or layers not in COPPER_LAYERS:
        raise DraftRefused("copper_layers must be 2 or 4")
    supplied = payload.get("dielectric", {})
    if not isinstance(supplied, dict):
        raise DraftRefused("dielectric must be an object")
    _only(supplied, DEFAULT_DIELECTRIC, "dielectric")
    dielectric = dict(DEFAULT_DIELECTRIC, **supplied)
    if not isinstance(dielectric["material"], str) or not _NAME.fullmatch(dielectric["material"]):
        raise DraftRefused("dielectric.material must be 1 to 64 characters of letters, digits, space and _.-")
    dielectric["thickness_mm"] = _finite(dielectric["thickness_mm"], "dielectric.thickness_mm", 0.01, 20.0)
    dielectric["epsilon_r"] = _finite(dielectric["epsilon_r"], "dielectric.epsilon_r", 1.0, 100.0)
    dielectric["loss_tangent"] = _finite(dielectric["loss_tangent"], "dielectric.loss_tangent", 0.0, 1.0)
    return name, COPPER_LAYERS[layers], dielectric


def empty_board_draft(payload):
    """The draft of a `metaclaw.board-empty/1` request: a rectangular outline at the origin, no copper."""
    name, layers, dielectric = _common(payload, _EMPTY_KEYS, EMPTY_SCHEMA)
    width = _finite(payload.get("width_mm"), "width_mm", MIN_BOARD_MM, MAX_BOARD_MM)
    height = _finite(payload.get("height_mm"), "height_mm", MIN_BOARD_MM, MAX_BOARD_MM)
    return {"schema": DRAFT_SCHEMA, "name": name, "copper_layers": len(layers), "dielectric": dielectric,
            "outline_mm": [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]]}


def normalise_draft(payload):
    """Validate a `metaclaw.board-draft/1` request and return its checked parts. Nothing is repaired:
    an item the board text cannot carry exactly is a refusal that names the field."""
    name, layers, dielectric = _common(payload, _DRAFT_KEYS, DRAFT_SCHEMA)
    outline = _polygon(payload.get("outline_mm"), "outline_mm")
    tracks, vias, holes, zones = [], [], [], []
    for index, row in enumerate(_rows(payload, "tracks")):
        label = f"tracks[{index}]"
        _only(row, ("net", "layer", "width_mm", "points_mm"), label)
        if row.get("layer") not in layers:
            raise DraftRefused(f"{label}.layer must be one of {', '.join(layers)}")
        points = row.get("points_mm")
        if not isinstance(points, list) or not 2 <= len(points) <= MAX_TRACK_POINTS:
            raise DraftRefused(f"{label}.points_mm must be 2 to {MAX_TRACK_POINTS} points")
        points = [_point(p, f"{label}.points_mm") for p in points]
        if any(a == b for a, b in zip(points, points[1:])):
            raise DraftRefused(f"{label}.points_mm repeats a point")
        tracks.append({"net": _net(row, label), "layer": row["layer"], "points": points,
                       "width": _finite(row.get("width_mm"), f"{label}.width_mm", 0.01, 50.0)})
    for index, row in enumerate(_rows(payload, "vias")):
        label = f"vias[{index}]"
        _only(row, ("net", "at_mm", "diameter_mm", "drill_mm"), label)
        diameter = _finite(row.get("diameter_mm"), f"{label}.diameter_mm", 0.05, 20.0)
        drill = _finite(row.get("drill_mm"), f"{label}.drill_mm", 0.02, 20.0)
        if drill >= diameter:
            raise DraftRefused(f"{label}.drill_mm must be below diameter_mm")
        vias.append({"net": _net(row, label), "at": _point(row.get("at_mm"), f"{label}.at_mm"),
                     "diameter": diameter, "drill": drill})
    for index, row in enumerate(_rows(payload, "holes")):
        label = f"holes[{index}]"
        _only(row, ("at_mm", "drill_mm"), label)
        holes.append({"at": _point(row.get("at_mm"), f"{label}.at_mm"),
                      "drill": _finite(row.get("drill_mm"), f"{label}.drill_mm", 0.1, 20.0)})
    for index, row in enumerate(_rows(payload, "zones")):
        label = f"zones[{index}]"
        _only(row, ("net", "layer", "points_mm"), label)
        if row.get("layer") not in layers:
            raise DraftRefused(f"{label}.layer must be one of {', '.join(layers)}")
        zones.append({"net": _net(row, label), "layer": row["layer"],
                      "points": _polygon(row.get("points_mm"), f"{label}.points_mm")})
    from . import ports as port_objects
    ports = []
    for index, row in enumerate(_rows(payload, "ports")):
        label = f"ports[{index}]"
        _only(row, _PORT_KEYS, label)
        for key in ("layer", "reference_layer"):
            if row.get(key) not in layers:
                raise DraftRefused(f"{label}.{key} must be one of {', '.join(layers)}")
        port = {"name": row.get("name", f"P{index + 1}"), "net": _net(row, label), "layer": row["layer"],
                "at": _point(row.get("at_mm"), f"{label}.at_mm"),
                "width": _finite(row.get("width_mm"), f"{label}.width_mm", *port_objects.WIDTH_RANGE),
                "reference_net": _net({"net": row.get("reference_net")}, f"{label}.reference"),
                "reference_layer": row["reference_layer"],
                "z0": _finite(row.get("z0_ohm", port_objects.DEFAULT_Z0_OHM), f"{label}.z0_ohm", *port_objects.Z0_RANGE),
                "axis": row.get("axis")}
        try:
            port["text"] = port_objects.format_text(port["name"], port["net"], port["layer"], port["width"],
                                                    port["reference_net"], port["reference_layer"], port["z0"],
                                                    port["axis"])
        except port_objects.PortTextError as exc:
            raise DraftRefused(f"{label}: {exc}") from None
        ports.append(port)
    if len(ports) > port_objects.MAX_PORTS:
        raise DraftRefused(f"ports must be at most {port_objects.MAX_PORTS}")
    nets = sorted({item["net"] for item in tracks + vias + zones})
    return {"name": name, "layers": layers, "dielectric": dielectric, "outline": outline, "nets": nets,
            "tracks": tracks, "vias": vias, "holes": holes, "zones": zones, "ports": ports}


def board_text_from_draft(payload):
    """KiCad board text of a draft, deterministic for the same draft: nets in name order, items in the
    draft's order, identifiers counted from 1. Zones are outlines only (no fill is invented); KiCad
    fills them on the first edit pass."""
    draft = normalise_draft(payload)
    layers, dielectric = draft["layers"], draft["dielectric"]
    gaps = len(layers) - 1
    slab = dielectric["thickness_mm"] / gaps
    total = dielectric["thickness_mm"] + COPPER_THICKNESS_MM * len(layers)
    serial = iter(range(1, 1 << 40))

    def uid():
        return f"00000000-0000-4000-8000-{next(serial):012x}"

    out = ["(kicad_pcb\n\t(version 20260206)\n\t(generator \"metaclaw-board\")\n\t(generator_version \"10.0\")\n"
           f"\t(general\n\t\t(thickness {_fmt(total)})\n\t)\n\t(paper \"A4\")\n\t(layers\n"]
    out += [f'\t\t({_LAYER_NUMBERS[layer]} "{layer}" signal)\n' for layer in layers]
    out.append('\t\t(5 "F.SilkS" user "F.Silkscreen")\n\t\t(7 "B.SilkS" user "B.Silkscreen")\n'
               '\t\t(1 "F.Mask" user)\n\t\t(3 "B.Mask" user)\n\t\t(25 "Edge.Cuts" user)\n'
               '\t\t(31 "F.CrtYd" user "F.Courtyard")\n\t\t(29 "B.CrtYd" user "B.Courtyard")\n'
               '\t\t(35 "F.Fab" user)\n\t\t(33 "B.Fab" user)\n\t)\n\t(setup\n\t\t(stackup\n')
    for index, layer in enumerate(layers):
        out.append(f'\t\t\t(layer "{layer}" (type "copper") (thickness {_fmt(COPPER_THICKNESS_MM)}))\n')
        if index < gaps:
            out.append(f'\t\t\t(layer "dielectric {index + 1}" (type "core") (thickness {_fmt(slab)}) '
                       f'(material "{dielectric["material"]}") (epsilon_r {_fmt(dielectric["epsilon_r"])}) '
                       f'(loss_tangent {_fmt(dielectric["loss_tangent"])}))\n')
    out.append('\t\t)\n\t\t(pad_to_mask_clearance 0)\n\t)\n\t(net 0 "")\n')
    out += [f'\t(net {number} "{net}")\n' for number, net in enumerate(draft["nets"], 1)]
    for index, hole in enumerate(draft["holes"], 1):
        x, y, drill = _fmt(hole["at"][0]), _fmt(hole["at"][1]), _fmt(hole["drill"])
        out.append(f'\t(footprint "MountingHole" (layer "F.Cu") (uuid "{uid()}") (at {x} {y})\n'
                   f'\t\t(property "Reference" "H{index}" (at 0 0 0) (layer "F.Fab") (uuid "{uid()}") '
                   '(effects (font (size 0.5 0.5) (thickness 0.1))))\n'
                   f'\t\t(property "Value" "MountingHole" (at 0 0 0) (layer "F.Fab") (hide yes) (uuid "{uid()}") '
                   '(effects (font (size 0.5 0.5) (thickness 0.1))))\n'
                   f'\t\t(pad "" np_thru_hole circle (at 0 0) (size {drill} {drill}) (drill {drill}) '
                   f'(layers "*.Cu" "*.Mask") (uuid "{uid()}"))\n\t)\n')
    for track in draft["tracks"]:
        for a, b in zip(track["points"], track["points"][1:]):
            out.append(f'\t(segment (start {_fmt(a[0])} {_fmt(a[1])}) (end {_fmt(b[0])} {_fmt(b[1])}) '
                       f'(width {_fmt(track["width"])}) (layer "{track["layer"]}") (net "{track["net"]}") '
                       f'(uuid "{uid()}"))\n')
    for via in draft["vias"]:
        out.append(f'\t(via (at {_fmt(via["at"][0])} {_fmt(via["at"][1])}) (size {_fmt(via["diameter"])}) '
                   f'(drill {_fmt(via["drill"])}) (layers "{layers[0]}" "{layers[-1]}") (net "{via["net"]}") '
                   f'(uuid "{uid()}"))\n')
    outline = draft["outline"]
    for a, b in zip(outline, outline[1:] + outline[:1]):
        out.append(f'\t(gr_line (start {_fmt(a[0])} {_fmt(a[1])}) (end {_fmt(b[0])} {_fmt(b[1])}) '
                   f'(stroke (width 0.05) (type solid)) (layer "Edge.Cuts") (uuid "{uid()}"))\n')
    for port in draft["ports"]:
        from . import ports as port_objects
        out.append("\t" + port_objects.node_text(uid(), port["at"][0], port["at"][1], port["text"]) + "\n")
    for zone in draft["zones"]:
        points = " ".join(f"(xy {_fmt(x)} {_fmt(y)})" for x, y in zone["points"])
        out.append(f'\t(zone (net "{zone["net"]}") (layer "{zone["layer"]}") (uuid "{uid()}") (hatch edge 0.5) '
                   '(priority 0)\n\t\t(connect_pads (clearance 0.3)) (min_thickness 0.2) '
                   '(filled_areas_thickness no)\n\t\t(fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))\n'
                   f'\t\t(polygon (pts {points}))\n\t)\n')
    out.append(")\n")
    counts = {"copper_layers": len(layers), "nets": len(draft["nets"]), "outline_points": len(outline),
              "segments": sum(len(t["points"]) - 1 for t in draft["tracks"]), "vias": len(draft["vias"]),
              "holes": len(draft["holes"]), "zones": len(draft["zones"]), "ports": len(draft["ports"])}
    return "".join(out), {"name": draft["name"], "counts": counts}


def _check_ports(text):
    """Refuse a draft whose port objects the planners could not use; the message names the port and why."""
    if "metaclaw.port/1" not in text:
        return
    from .board import Board
    from . import ports as port_objects
    for row in port_objects.rows(Board("draft.kicad_pcb", text=text)):
        if not row["usable"]:
            raise DraftRefused(f"port {row['name']}: " + "; ".join(row["problems"]))


def _create(service, payload, origin, draft):
    text, facts = board_text_from_draft(draft)
    _check_ports(text)
    reply = service.store_created(text.encode("utf-8"), origin, facts["name"])
    # What this board is: input geometry the service wrote from the request, never a solved result.
    reply["created"] = {"schema": CREATED_SCHEMA, "origin": origin, "name": facts["name"],
                        "counts": facts["counts"], "zones_filled": False,
                        "evidence": "input geometry written from the request; nothing was solved or checked by KiCad"}
    return reply


def create_empty_board(service, payload):
    """Store a new empty board (outline, layers and stackup only) as a board of record."""
    return _create(service, payload, "empty", empty_board_draft(payload))


def create_board_from_draft(service, payload):
    """Store the board a page drafted as a board of record: from here on the service's copy is the
    only one that is read, edited, solved and revised."""
    return _create(service, payload, "draft", payload)


class Worker:
    def __init__(self, root, kicad_cli=None):
        # Import dependencies only after stdout has been isolated. Missing
        # NumPy/Shapely/SciPy is a failed ready handshake, never a false capability.
        from .service import BoardService, _private_bytes
        self.service = BoardService(root, kicad_cli, worker_memory=_private_bytes)

    @staticmethod
    def response(identity, status, payload, limit=S.MAX_RESPONSE_BYTES):
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(body) > limit:
            return Worker.error(identity, 413, "Response body is too large")
        return {"id": identity, "status": status, "content_type": "application/json; charset=utf-8",
                "headers": {"Cache-Control": "no-store", "Vary": "Accept"},
                "body_b64": base64.b64encode(body).decode("ascii"), "occupied": False}

    @staticmethod
    def file_response(identity, reply, limit=S.MAX_RESPONSE_BYTES):
        """Exact bytes (a revision's board file) with their own content type, as an attachment."""
        if len(reply.data) > limit:
            return Worker.error(identity, 413, "Response body is too large")
        return {"id": identity, "status": 200, "content_type": reply.content_type,
                "headers": {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                            "Content-Disposition": f'attachment; filename="{reply.filename}"'},
                "body_b64": base64.b64encode(reply.data).decode("ascii"), "occupied": False}

    @staticmethod
    def error(identity, status, message, kind="ValueError"):
        return Worker.response(identity, status, {"error": message, "kind": kind})

    def handle(self, request):
        from .service import FileReply, RequestError
        if (isinstance(request, dict) and request.get("method") == "OCCUPANCY"
                and type(request.get("id")) is int):
            return {"id": request["id"], "status": 200, "content_type": "application/json",
                    "headers": {}, "body_b64": "", "occupied": False}
        required = ("method", "path", "query", "owner", "content_type", "body_b64")
        if (not isinstance(request, dict) or type(request.get("id")) is not int
                or not 0 <= request["id"] <= 2**64 - 1
                or any(not isinstance(request.get(key), str) for key in required)
                or request["method"] not in ("GET", "POST", "PUT")
                or not _OWNER.fullmatch(request["owner"])):
            return self.error(None, 400, "Invalid worker request")
        identity = request["id"]
        if request["query"]:
            return self.error(identity, 400, "Board service routes do not accept query strings")
        if len(request["path"]) > 8192 or len(request["content_type"]) > 1024:
            return self.error(identity, 400, "Request metadata is too large")
        try:
            raw = base64.b64decode(request["body_b64"], validate=True)
        except (ValueError, binascii.Error):
            return self.error(None, 400, "Invalid worker request body_b64")
        try:
            result = self.service.dispatch(request["method"], request["path"], raw, request["content_type"])
            # The host's response bound when it sent one (capabilities host_limits), else this worker's.
            limit = self.service.limit("maximum_response_bytes")
            if isinstance(result, FileReply):
                return self.file_response(identity, result, limit)
            return self.response(identity, 200, result, limit)
        except RequestError as exc:
            return self.error(identity, exc.status, str(exc), exc.kind)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            # Known input/geometry refusals are useful but contain no frames.
            return self.error(identity, 400, str(exc).strip("'\""), type(exc).__name__)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return self.error(identity, 503, "Board service worker request failed", "WorkerError")


def main():
    sys.dont_write_bytecode = True
    # Preserve a private binary protocol descriptor; Python and native stdout
    # thereafter go to stderr, matching Filter Designer's transport boundary.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def send(value):
        output.write((json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8"))
        output.flush()

    try:
        # A literal, not the module docstring: --help is text the worker writes (WEB-044).
        parser = argparse.ArgumentParser(
            description="Isolated JSON-lines transport for the persistent board service.")
        parser.add_argument("--root", required=True, type=Path)
        # Optional: KiCad's command line for edit DRC/zone refill. Without it the
        # service also tries METACLAW_KICAD_CLI, PATH and the standard install folders.
        parser.add_argument("--kicad-cli", type=Path, default=None)
        args = parser.parse_args()
        # Board reads and small network matrices do not need a BLAS thread pool.
        # Set this in the isolated worker before NumPy and SciPy load their DLLs.
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        worker = Worker(args.root, str(args.kicad_cli) if args.kicad_cli else None)
    except (Exception, SystemExit):
        traceback.print_exc(file=sys.stderr)
        send({"schema": S.SCHEMA, "ready": False, "error": "Board service initialization failed"})
        output.close()
        return 1
    send({"schema": S.SCHEMA, "ready": True, "pid": os.getpid()})
    try:
        while True:
            line = sys.stdin.buffer.readline(S.MAX_REQUEST_LINE_BYTES + 1)
            if not line:
                break
            if len(line) > S.MAX_REQUEST_LINE_BYTES:
                while not line.endswith(b"\n"):
                    line = sys.stdin.buffer.readline(S.MAX_REQUEST_LINE_BYTES + 1)
                    if not line:
                        break
                send(worker.error(None, 413, "Worker request line is too large"))
                continue
            try:
                request = json.loads(line.decode("utf-8"), parse_constant=lambda v: (
                    _ for _ in ()).throw(ValueError(v)))
            except (ValueError, UnicodeError, RecursionError):
                send(worker.error(None, 400, "Invalid worker JSON request"))
                continue
            send(worker.handle(request))
    finally:
        try:
            # Background precompute may have a kicad-cli child running: end it before the host's deadline.
            worker.service.close()
        except Exception:
            traceback.print_exc(file=sys.stderr)
        output.close()
    return 0


if __name__ == "__main__":
    code = main()
    # Leave at once: the host ends a worker that has not exited 250 ms after its input closed, and
    # taking the interpreter down object by object (parsed boards, scenes) can take longer than that.
    # The service is closed and the protocol stream flushed and closed by now.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(code)
