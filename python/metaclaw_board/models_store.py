"""Per-project device and IC models with pin maps (WEB-039).

One document per stored board, ``boards/<board-id>/models.json``, written under
schema ``metaclaw.board-models/2``::

    {"schema": "metaclaw.board-models/2", "generation": 3, "updated_at": "...",
     "defaults": {...}, "blocks": {...}, "frequencies_hz": [...],     # the /1 fields, unchanged
     "devices": {"<key>": {"kind": ..., "pins": [...], ...}}}

``defaults``, ``blocks`` and ``frequencies_hz`` are the model choices of schema
``/1`` (``models.load_models`` stays their one validator), so a ``/2`` document
is a superset: nothing a ``/1`` file says is lost or reinterpreted. A file
written under ``/1`` is read as it is (no device) and is rewritten only by the
first explicit write. A schema this module does not know is refused for reading
and for writing, so newer data is never overwritten.

A device has one of four kinds and always a pin map (``pins``):

``touchstone``    N-port Touchstone text with one pin per port (``port``).
``pin_table``     every pin with its role and, optionally, its name and net.
``circuit_link``  a circuit project (and subcircuit) with one pin per terminal.
``ports_only``    an explicit port list with reference resistances and one pin per port.

A device that names a component (``reference``) is bound to the board: its pins
must be pads of that component and a stated net must be that pad's net
(:func:`bind`). Nothing here solves, renormalizes or guesses a model.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import secrets
from tempfile import TemporaryDirectory
from threading import RLock

SCHEMA = "metaclaw.board-models/2"
LEGACY_SCHEMA = "metaclaw.board-models/1"
READABLE_SCHEMAS = (LEGACY_SCHEMA, SCHEMA)
FILE = "models.json"
KINDS = ("touchstone", "pin_table", "circuit_link", "ports_only")
ROLES = ("signal", "power", "ground", "bias", "control", "clock", "no_connect", "other")
CHOICE_FIELDS = ("defaults", "blocks", "frequencies_hz")
WRITE_FIELDS = ("schema", *CHOICE_FIELDS, "devices", "expect_generation")

MAX_DOCUMENT_BYTES = 16 * 1024 * 1024       # the stored document
MAX_TOUCHSTONE_BYTES = 8 * 1024 * 1024      # one device's Touchstone text, UTF-8
MAX_DEVICES = 256
MAX_PINS = 4096                             # per device
MAX_PORTS = 64                              # per device
MAX_TEXT = 256                              # labels, names, nets
MAX_PIN = 64
MAX_OHMS = 1e9
KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:+\-]{0,127}\Z")
FILENAME = re.compile(r"[^\\/:*?\"<>|\x00-\x1f]{1,255}\Z")
SNP = re.compile(r"\.s(\d+)p\Z", re.I)

_COMMON = {"kind", "label", "part", "reference", "pins"}
_DEVICE_FIELDS = {"touchstone": _COMMON | {"ports", "touchstone", "reference_ohms", "summary"},
                  "pin_table": _COMMON,
                  "circuit_link": _COMMON | {"circuit"},
                  "ports_only": _COMMON | {"ports", "reference_ohms"}}
_PIN_FIELDS = {"touchstone": {"pin", "name", "role", "net", "port"},
               "pin_table": {"pin", "name", "role", "net"},
               "circuit_link": {"pin", "name", "role", "net", "terminal"},
               "ports_only": {"pin", "name", "role", "net", "port"}}


class ModelsError(ValueError):
    """A models document that is refused; nothing was stored."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _string(value, label, limit=MAX_TEXT):
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > limit \
            or any(ord(c) < 32 for c in value):
        raise ModelsError(f"{label} must be a nonempty string of at most {limit} characters without "
                          "surrounding spaces or control characters")
    return value


def _integer(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ModelsError(f"{label} must be an integer in [{low}, {high}]")
    return value


def reference_ohms(value, ports, label):
    """``ports`` finite positive reference resistances from one number or a list of ``ports`` numbers."""
    values = [value] * ports if type(value) in (int, float) else value
    if not isinstance(values, list) or len(values) != ports:
        raise ModelsError(f"{label} must be one number or a list of {ports} numbers (one per port)")
    for index, ohms in enumerate(values):
        if type(ohms) not in (int, float) or not math.isfinite(ohms) or not 0 < ohms <= MAX_OHMS:
            raise ModelsError(f"{label}: the reference resistance of port {index + 1} must be finite and in "
                              f"(0, {MAX_OHMS:g}] ohm")
    return [float(ohms) for ohms in values]


def _pins(key, kind, rows):
    """The pin map of one device: every pin once, with only the fields its kind has."""
    if not isinstance(rows, list) or not rows:
        raise ModelsError(f"{key}.pins must be a nonempty list of pin rows")
    if len(rows) > MAX_PINS:
        raise ModelsError(f"{key}.pins has {len(rows)} rows; at most {MAX_PINS} are stored", 413)
    seen, out = {}, []
    for index, row in enumerate(rows):
        label = f"{key}.pins[{index}]"
        if not isinstance(row, dict):
            raise ModelsError(f"{label} must be an object")
        unknown = set(row) - _PIN_FIELDS[kind]
        if unknown:
            raise ModelsError(f"{label} has fields a {kind} pin does not take: " + ", ".join(sorted(unknown)))
        pin = _string(row.get("pin"), f"{label}.pin", MAX_PIN)
        if pin in seen:
            raise ModelsError(f"{key}: pin {pin!r} is listed twice (rows {seen[pin]} and {index})")
        seen[pin] = index
        entry = {"pin": pin}
        for field in ("name", "net"):
            if field in row:
                entry[field] = _string(row[field], f"{label}.{field}")
        if "role" in row:
            if row["role"] not in ROLES:
                raise ModelsError(f"{label}.role must be one of " + ", ".join(ROLES))
            entry["role"] = row["role"]
        if "port" in row:
            entry["port"] = _integer(row["port"], f"{label}.port", 1, MAX_PORTS)
        if "terminal" in row:
            entry["terminal"] = _string(row["terminal"], f"{label}.terminal")
        out.append(entry)
    return out


def _port_map(key, pins, ports):
    """Each port 1..``ports`` is carried by exactly one pin."""
    carried = {}
    for row in pins:
        port = row.get("port")
        if port is None:
            continue
        if port > ports:
            raise ModelsError(f"{key}: pin {row['pin']!r} names port {port}, but the model has {ports} "
                              f"port{'' if ports == 1 else 's'}")
        if port in carried:
            raise ModelsError(f"{key}: port {port} is mapped to pins {carried[port]!r} and {row['pin']!r}; "
                              "a port has one pin")
        carried[port] = row["pin"]
    missing = [str(port) for port in range(1, ports + 1) if port not in carried]
    if missing:
        raise ModelsError(f"{key}: no pin is mapped to port{'' if len(missing) == 1 else 's'} "
                          + ", ".join(missing))


def read_touchstone_text(text, ports=None, filename=None, scratch=None):
    """(ports, reference resistances, summary) of Touchstone ``text``, read by ``nport.read_touchstone``.

    The port count comes from ``ports``, else from the ``.sNp`` suffix of
    ``filename``, else from a version 2 file's own keyword.
    """
    from . import nport
    suffix = SNP.search(filename or "")
    declared = ports if ports is not None else int(suffix.group(1)) if suffix else None
    if ports is not None and suffix and int(suffix.group(1)) != ports:
        raise ModelsError(f"ports {ports} disagrees with the file name {filename!r}")
    with TemporaryDirectory(prefix="models-", dir=scratch) as folder:
        path = Path(folder) / ("model" + (f".s{declared}p" if declared is not None else ".ts"))
        path.write_bytes(text.encode("utf-8"))
        try:
            freqs, matrix, reference, meta = nport.read_touchstone(path, return_metadata=True)
        except (ValueError, IndexError, KeyError, OverflowError) as exc:
            raise ModelsError(f"The Touchstone data cannot be read: {exc}") from exc
    if meta.get("mixed_mode_order"):
        raise ModelsError("Mixed-mode Touchstone data has no single-ended pin map; supply single-ended data")
    count = int(matrix.shape[1])
    ohms = [float(reference)] * count if isinstance(reference, float) else [float(v) for v in reference]
    return count, ohms, {"points": int(len(freqs)), "f_min_hz": float(freqs[0]), "f_max_hz": float(freqs[-1]),
                         "touchstone_version": meta["version"]}


def validate_device(key, device, scratch=None):
    """The stored form of one device, or :class:`ModelsError` saying what is wrong with it."""
    if not isinstance(device, dict):
        raise ModelsError(f"Device {key} must be an object")
    kind = device.get("kind")
    if kind not in KINDS:
        raise ModelsError(f"{key}.kind must be one of " + ", ".join(KINDS))
    unknown = set(device) - _DEVICE_FIELDS[kind]
    if unknown:
        raise ModelsError(f"{key} has fields a {kind} model does not take: " + ", ".join(sorted(unknown)))
    out = {"kind": kind}
    for field in ("label", "part", "reference"):
        if field in device:
            out[field] = _string(device[field], f"{key}.{field}")
    pins = _pins(key, kind, device.get("pins"))
    if kind == "touchstone":
        data = device.get("touchstone")
        if not isinstance(data, dict) or set(data) - {"filename", "text"} or not isinstance(data.get("text"), str):
            raise ModelsError(f"{key}.touchstone must be an object with text and an optional filename")
        text = data["text"]
        try:
            size = len(text.encode("utf-8"))
        except UnicodeError as exc:
            raise ModelsError(f"{key}.touchstone.text is not valid text") from exc
        if not text.strip():
            raise ModelsError(f"{key}.touchstone.text is empty")
        if size > MAX_TOUCHSTONE_BYTES:
            raise ModelsError(f"{key}.touchstone.text is {size} bytes; at most {MAX_TOUCHSTONE_BYTES} are stored", 413)
        filename = data.get("filename")
        if filename is not None and (not isinstance(filename, str) or not FILENAME.fullmatch(filename)):
            raise ModelsError(f"{key}.touchstone.filename must be a plain file name")
        declared = _integer(device["ports"], f"{key}.ports", 1, MAX_PORTS) if "ports" in device else None
        try:
            count, ohms, summary = read_touchstone_text(text, declared, filename, scratch)
        except ModelsError as exc:
            raise ModelsError(f"{key}: {exc}", exc.status) from exc
        if count > MAX_PORTS:
            raise ModelsError(f"{key}: {count} ports; at most {MAX_PORTS} are stored", 413)
        if declared is not None and declared != count:
            raise ModelsError(f"{key}.ports is {declared}, but the Touchstone data has {count} ports")
        if "reference_ohms" in device:
            stated = reference_ohms(device["reference_ohms"], count, f"{key}.reference_ohms")
            if any(abs(a - b) > 1e-9 * max(abs(a), abs(b)) for a, b in zip(stated, ohms)):
                raise ModelsError(f"{key}.reference_ohms {stated} differs from the Touchstone data's {ohms}; "
                                  "the stored data is not renormalized")
        _port_map(key, pins, count)
        out.update(ports=count, reference_ohms=ohms, pins=pins,
                   touchstone={**({"filename": filename} if filename else {}), "text": text}, summary=summary)
    elif kind == "ports_only":
        rows = device.get("ports")
        if not isinstance(rows, list) or not rows or len(rows) > MAX_PORTS:
            raise ModelsError(f"{key}.ports must be a list of 1 to {MAX_PORTS} port rows")
        ports, names = [], set()
        for index, row in enumerate(rows):
            label = f"{key}.ports[{index}]"
            if not isinstance(row, dict) or set(row) - {"port", "name"}:
                raise ModelsError(f"{label} must be an object with port and an optional name")
            if type(row.get("port")) is not int or row["port"] != index + 1:
                raise ModelsError(f"{label}.port must be {index + 1}: ports are numbered 1 to {len(rows)} in order")
            entry = {"port": index + 1}
            if "name" in row:
                entry["name"] = _string(row["name"], f"{label}.name")
                if entry["name"] in names:
                    raise ModelsError(f"{key}: port name {entry['name']!r} is used twice")
                names.add(entry["name"])
            ports.append(entry)
        if "reference_ohms" not in device:
            raise ModelsError(f"{key}.reference_ohms is required for a ports_only model")
        ohms = reference_ohms(device["reference_ohms"], len(ports), f"{key}.reference_ohms")
        _port_map(key, pins, len(ports))
        out.update(ports=ports, reference_ohms=ohms, pins=pins)
    elif kind == "pin_table":
        missing = [row["pin"] for row in pins if "role" not in row]
        if missing:
            raise ModelsError(f"{key}: a pin_table gives every pin a role; missing for "
                              + ", ".join(repr(pin) for pin in missing[:8])
                              + (f" and {len(missing) - 8} more" if len(missing) > 8 else ""))
        out["pins"] = pins
    else:                                     # circuit_link
        circuit = device.get("circuit")
        if not isinstance(circuit, dict) or set(circuit) - {"project", "subcircuit"}:
            raise ModelsError(f"{key}.circuit must be an object with project and an optional subcircuit")
        link = {"project": _string(circuit.get("project"), f"{key}.circuit.project")}
        if "subcircuit" in circuit:
            link["subcircuit"] = _string(circuit["subcircuit"], f"{key}.circuit.subcircuit")
        terminals = {}
        for row in pins:
            terminal = row.get("terminal")
            if terminal is None:
                if "role" not in row:
                    raise ModelsError(f"{key}: pin {row['pin']!r} needs a circuit terminal, or a role saying "
                                      "why it has none")
                continue
            if terminal in terminals:
                raise ModelsError(f"{key}: circuit terminal {terminal!r} is mapped to pins "
                                  f"{terminals[terminal]!r} and {row['pin']!r}; a terminal has one pin")
            terminals[terminal] = row["pin"]
        if not terminals:
            raise ModelsError(f"{key}: a circuit_link maps at least one pin to a circuit terminal")
        out.update(circuit=link, pins=pins)
    return out


def validate_devices(devices, scratch=None):
    if not isinstance(devices, dict):
        raise ModelsError("devices must be an object of device models by key")
    if len(devices) > MAX_DEVICES:
        raise ModelsError(f"{len(devices)} devices; at most {MAX_DEVICES} are stored per project", 413)
    out, bound = {}, {}
    for key, device in devices.items():
        if not isinstance(key, str) or not KEY.fullmatch(key):
            raise ModelsError(f"Device key {key!r} must be 1 to 128 letters, digits or _ . : + - "
                              "and start with a letter or digit")
        out[key] = validate_device(key, device, scratch)
        reference = out[key].get("reference")
        if reference is not None:
            if reference in bound:
                raise ModelsError(f"Devices {bound[reference]} and {key} are both bound to component {reference}")
            bound[reference] = key
    return out


def validate_choices(body):
    """The ``/1`` fields of ``body`` (``defaults``, ``blocks``, ``frequencies_hz``), checked by ``models.load_models``."""
    from . import models
    source = {"schema": LEGACY_SCHEMA, **{field: body[field] for field in CHOICE_FIELDS if field in body}}
    try:
        checked = models.load_models(source)
    except (ValueError, TypeError) as exc:
        raise ModelsError(str(exc)) from exc
    out = {"defaults": checked["defaults"], "blocks": checked["blocks"]}
    if "frequencies_hz" in checked:
        out["frequencies_hz"] = [float(v) for v in checked["frequencies_hz"]]
    return out


def bind(devices, components):
    """Check every device that names a component against the board's components.

    ``components`` are rows with ``reference`` and ``pads`` (``number``, ``net``),
    as ``objects.components`` gives them. A bound device's pins must be pad
    numbers of its component, and a pin's stated net must be a net of that pad.
    """
    by_reference = {}
    for row in components:
        by_reference.setdefault(row.get("reference"), []).append(row)
    for key, device in devices.items():
        reference = device.get("reference")
        if reference is None:
            continue
        rows = by_reference.get(reference, [])
        if len(rows) != 1:
            raise ModelsError(f"{key}: component {reference} is " + ("not on this board" if not rows else
                              f"{len(rows)} components on this board; a model binds to one"))
        pads = {}
        for pad in rows[0].get("pads") or []:
            pads.setdefault(pad.get("number"), set()).add(pad.get("net") or "")
        missing = [row["pin"] for row in device["pins"] if row["pin"] not in pads]
        if missing:
            raise ModelsError(f"{key}: component {reference} has no pad " + ", ".join(repr(p) for p in missing[:8])
                              + (f" and {len(missing) - 8} more" if len(missing) > 8 else ""))
        for row in device["pins"]:
            if "net" in row and row["net"] not in pads[row["pin"]]:
                on_board = ", ".join(repr(net) for net in sorted(pads[row["pin"]]))
                raise ModelsError(f"{key}: pin {row['pin']!r} is stated on net {row['net']!r}, but pad "
                                  f"{reference}.{row['pin']} is on {on_board}")


def empty():
    return {"schema": SCHEMA, "generation": 0, "updated_at": None, "defaults": {}, "blocks": {}, "devices": {}}


class ModelsStore:
    """The models document of one stored board folder."""

    _locks, _guard = {}, RLock()

    def __init__(self, folder, scratch=None):
        self.folder, self.scratch = Path(folder), scratch
        self.path = self.folder / FILE
        with ModelsStore._guard:              # one writer per document in this process
            self._lock = ModelsStore._locks.setdefault(str(self.path), RLock())

    def _stored(self):
        """The decoded stored file, or None when the board has none."""
        if self.path.is_symlink():
            raise ModelsError("A linked models.json is refused", 409)
        if not self.path.is_file():
            return None
        if self.path.stat().st_size > MAX_DOCUMENT_BYTES:
            raise ModelsError(f"The stored models.json is larger than {MAX_DOCUMENT_BYTES} bytes; it is left "
                              "as it is", 409)
        try:
            value = json.loads(self.path.read_bytes().decode("utf-8"),
                               parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise ModelsError("The stored models.json is not readable JSON; it is left as it is", 409) from exc
        if not isinstance(value, dict):
            raise ModelsError("The stored models.json is not an object; it is left as it is", 409)
        schema = value.get("schema", LEGACY_SCHEMA)          # /1 files may leave the schema out
        if schema not in READABLE_SCHEMAS:
            raise ModelsError(f"The stored models.json has schema {schema!r}, which this board service does not "
                              f"read ({', '.join(READABLE_SCHEMAS)}); it is left as it is", 409)
        return value

    def stored_schema(self):
        value = self._stored()
        return None if value is None else value.get("schema", LEGACY_SCHEMA)

    def load(self):
        """The document as schema ``/2``; a ``/1`` file is read without being rewritten."""
        value = self._stored()
        if value is None:
            return empty()
        if value.get("schema", LEGACY_SCHEMA) == LEGACY_SCHEMA:
            try:
                unknown = set(value) - {"schema", *CHOICE_FIELDS}
                if unknown:
                    raise ModelsError("unknown fields " + ", ".join(sorted(unknown)))
                choices = validate_choices(value)
            except ModelsError as exc:
                raise ModelsError(f"The stored models.json (schema /1) is refused: {exc}", 409) from exc
            return {**empty(), **choices}
        if (type(value.get("generation")) is not int or not isinstance(value.get("devices"), dict)
                or not isinstance(value.get("defaults"), dict) or not isinstance(value.get("blocks"), dict)
                or any(not isinstance(d, dict) or d.get("kind") not in KINDS or not isinstance(d.get("pins"), list)
                       for d in value["devices"].values())):
            raise ModelsError("The stored models.json is not a complete /2 document; it is left as it is", 409)
        return value

    def choices(self):
        """The model choices for network planning (``models.load_models`` input), or None without a file."""
        if not self.path.exists() and not self.path.is_symlink():
            return None
        document = self.load()
        return {"schema": LEGACY_SCHEMA, **{f: document[f] for f in CHOICE_FIELDS if f in document}}

    def save(self, body, components=None):
        """Validate ``body`` and store it as the next generation; returns the stored document.

        A ``/2`` body replaces the whole document. A ``/1`` body (a client that
        knows only model choices) replaces the choices and keeps the stored
        devices, which it cannot express. ``expect_generation`` refuses the
        write (409) when the stored generation is another one. ``components``
        are the board's component rows for :func:`bind`.
        """
        if not isinstance(body, dict):
            raise ModelsError("The models document must be an object")
        unknown = set(body) - set(WRITE_FIELDS)
        if unknown:
            raise ModelsError("Unknown models fields: " + ", ".join(sorted(unknown)))
        schema = body.get("schema", SCHEMA)
        if schema not in READABLE_SCHEMAS:
            raise ModelsError(f"schema must be {SCHEMA} (or {LEGACY_SCHEMA} for model choices alone)")
        if schema == LEGACY_SCHEMA and "devices" in body:
            raise ModelsError(f"devices need schema {SCHEMA}")
        with self._lock:
            current = self.load()             # an unreadable or newer stored file refuses the write
            if "expect_generation" in body:
                expected = _integer(body["expect_generation"], "expect_generation", 0, 2**53 - 1)
                if expected != current["generation"]:
                    raise ModelsError(f"The stored models are generation {current['generation']}, not {expected}; "
                                      "read them again before writing", 409)
            choices = validate_choices(body)
            devices = current["devices"] if schema == LEGACY_SCHEMA else validate_devices(
                body.get("devices", {}), self.scratch)
            if components is not None:
                bind(devices, components)
            document = {"schema": SCHEMA, "generation": current["generation"] + 1, "updated_at": _now(),
                        **choices, "devices": devices}
            try:
                data = json.dumps(document, allow_nan=False, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
            except ValueError as exc:
                raise ModelsError("The models document holds a nonfinite number") from exc
            if len(data) > MAX_DOCUMENT_BYTES:
                raise ModelsError(f"The models document is {len(data)} bytes; at most {MAX_DOCUMENT_BYTES} are "
                                  "stored per project", 413)
            staging = self.folder / f".models-{secrets.token_hex(4)}.tmp"
            try:
                with open(staging, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                staging.replace(self.path)    # the old document stays whole until the new one is complete
            finally:
                if staging.exists():
                    staging.unlink()
            return document


def summary(document):
    """One row per device, without its data: key, kind, binding and counts."""
    rows = []
    for key, device in document["devices"].items():
        ports = device.get("ports")
        rows.append({"key": key, "kind": device["kind"], "reference": device.get("reference"),
                     "label": device.get("label"), "pins": len(device["pins"]),
                     "ports": len(ports) if isinstance(ports, list) else ports})
    return rows
