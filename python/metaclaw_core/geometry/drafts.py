"""Draft store for models built through tools (`metaclaw.geometry-draft/1`).

One JSON file per model under ``<root>/models/<id>.json``. A file holds the model's name,
its bounded revision history (the last ``HISTORY_LIMIT`` revisions) and which revision is
current. A draft part is a `BrepModel` part (id, role, material, shape) plus an optional
``source`` mapping: the parameters the part was made from (a trace's points, width, z0 and
thickness), kept so a tool can rebuild the shape from them. ``source`` belongs to the draft
file only; `export` writes plain `metaclaw.brep-model/1`.

A draft created from a document keeps the document's materials that are not in the catalogue
as ``local_materials`` (``origin: "document"``, at most ``LOCAL_MATERIAL_LIMIT``) with their own
numbers; tools cannot assign them to other parts, and `export` writes those in use.

A draft may have zero parts while it is being built (`BrepModel.from_dict` refuses an
empty model, so the store never relies on it for drafts). Every write replaces the file
atomically. Standard library only.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from .. import materials
from .model import SCHEMA as MODEL_SCHEMA, BrepModel, ModelError

SCHEMA = "metaclaw.geometry-draft/1"
HISTORY_LIMIT = 50
MODEL_ID = re.compile(r"[a-f0-9]{16}\Z")
NAME_LIMIT = 200
LOCAL_MATERIAL_LIMIT = 64
LOCAL_FIELDS = ("epsilon_r", "mu_r", "loss_tangent", "conductivity_s_m")


class DraftError(ValueError):
    """A draft id is unknown or malformed, or the draft file is not valid."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id() -> str:
    """A fresh model id: 16 lowercase hex characters."""
    return secrets.token_hex(8)


def _name(value) -> str:
    if value is None:
        return "model"
    if not isinstance(value, str) or not value.strip() or len(value) > NAME_LIMIT:
        raise DraftError(f"name must be a nonempty string of at most {NAME_LIMIT} characters")
    return value.strip()


def local_kind(record: Mapping) -> str:
    """The role a document-local material serves: conductor when it has a conductivity, else dielectric."""
    return "conductor" if record.get("conductivity_s_m") is not None else "dielectric"


def role_problem(role: str, material_id: str, local: Mapping | None = None) -> str | None:
    """Why `material_id` cannot be the material of a part of `role`, or None when it can.

    A conductor uses `pec`, a catalogue conductor or a document-local material with a
    conductivity; a dielectric uses any other material. `local` holds the draft's
    document-local materials.
    """
    if local and material_id in local:
        kind = local_kind(local[material_id])
        if kind != role:
            return (f"{material_id} is a document-local {kind} material "
                    f"({'it has a conductivity' if kind == 'conductor' else 'it has no conductivity'}); "
                    f"a {role} part cannot use it")
        return None
    try:
        category = materials.record(material_id)["category"]
    except materials.MaterialError as exc:
        return str(exc)
    if role == "conductor" and category != "conductor":
        return (f"a conductor needs a conductor material ({', '.join(materials.ids('conductor'))}); "
                f"{material_id} is a {category}")
    if role == "dielectric" and category == "conductor":
        return (f"a dielectric needs a material that is not a conductor; {material_id} is a conductor "
                f"(use role conductor for it)")
    return None


def export(draft: Mapping) -> dict:
    """The draft as a `metaclaw.brep-model/1` document.

    Catalogue materials come from the catalogue; document-local materials in use carry the
    numbers of the document they were imported from. Every part is checked as
    `BrepModel.add_part` checks it. An empty draft gives a document with no parts (which
    `BrepModel.from_dict` refuses, as for any empty model).
    """
    model = BrepModel(draft.get("name", "model"))
    local = draft.get("local_materials") or {}
    for material_id in dict.fromkeys(p["material"] for p in draft["parts"]):
        if material_id in local:
            numbers = {k: local[material_id][k] for k in LOCAL_FIELDS if local[material_id].get(k) is not None}
            model.add_material(material_id, **numbers)
        else:
            model.use_material(material_id)
    for part in draft["parts"]:
        model.add_part(part["id"], part["shape"], role=part["role"], material=part["material"])
    return model.to_dict()


def _local_record(material_id, given) -> dict:
    """A validated document-local material record (finite numbers, eps_r >= 1, mu_r > 0, one loss)."""
    if not isinstance(given, Mapping) or set(given) - set(LOCAL_FIELDS):
        raise DraftError(f"material {material_id!r} must hold only {', '.join(LOCAL_FIELDS)}")

    def finite(field, default=None):
        value = given.get(field, default)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise DraftError(f"material {material_id!r}: {field} must be a finite number")
        return float(value)
    out = {"epsilon_r": finite("epsilon_r", 1.0), "mu_r": finite("mu_r", 1.0)}
    tangent, sigma = finite("loss_tangent"), finite("conductivity_s_m")
    if out["epsilon_r"] < 1.0:
        raise DraftError(f"material {material_id!r}: epsilon_r must be at least 1")
    if out["mu_r"] <= 0:
        raise DraftError(f"material {material_id!r}: mu_r must be positive")
    if tangent is not None and sigma is not None:
        raise DraftError(f"material {material_id!r}: give a loss tangent or a conductivity, not both")
    if sigma is not None:
        if sigma <= 0:
            raise DraftError(f"material {material_id!r}: conductivity_s_m must be positive")
        out["conductivity_s_m"] = sigma
    else:
        if (tangent or 0.0) < 0:
            raise DraftError(f"material {material_id!r}: loss_tangent must be at least 0")
        out["loss_tangent"] = tangent or 0.0
    out["origin"] = "document"
    return out


def local_text(material_id: str, record: Mapping) -> str:
    """One model-readable line for a document-local material, with its numbers and units."""
    if record.get("conductivity_s_m") is not None:
        numbers = f"conductivity {record['conductivity_s_m']:.3g} S/m"
    else:
        numbers = f"eps_r {record['epsilon_r']:g}, loss tangent {record.get('loss_tangent', 0.0):g}"
    return f"{material_id} (from the imported document, not in the catalogue): {numbers}"


def from_document(document: Mapping, name: str | None = None) -> dict:
    """A draft (name, parts, local_materials) from a `metaclaw.brep-model/1` document.

    A material that resolves in the catalogue (id, label or alias) becomes the catalogue id,
    and a document that gives it other numbers than the catalogue's is refused: that is a
    conflict of names. A material that does not resolve is kept as a document-local material
    with the document's own validated numbers (at most `LOCAL_MATERIAL_LIMIT`), so a source's
    own numbers (a board file's dielectric) are never silently replaced.
    """
    if not isinstance(document, Mapping):
        raise DraftError(f"document must be a {MODEL_SCHEMA} object")
    try:
        BrepModel.from_dict(document)
    except (ModelError, KeyError, TypeError, AttributeError) as exc:
        raise DraftError(f"document is not a valid {MODEL_SCHEMA} model: {str(exc).strip(chr(39))}") from exc
    own = document.get("materials") or {}
    renamed, local = {}, {}
    for material_id in dict.fromkeys([p.get("material", "pec") for p in document["parts"]] + list(own)):
        ident = materials.resolve(material_id)
        if ident is None:
            if material_id not in own:
                raise DraftError(f"material {material_id!r} is not in the catalogue and the document gives no "
                                 "numbers for it; the catalogue has: " + ", ".join(materials.ids()))
            if len(local) >= LOCAL_MATERIAL_LIMIT:
                raise DraftError(f"the document has more than {LOCAL_MATERIAL_LIMIT} materials that are not in "
                                 "the catalogue")
            local[material_id] = _local_record(material_id, own[material_id])
            renamed[material_id] = material_id
            continue
        if material_id in own and ident != "pec":
            expected = materials.model_record(ident)
            given = own[material_id]
            for field in ("epsilon_r", "mu_r", "loss_tangent", "conductivity_s_m"):
                a, b = given.get(field), expected.get(field)
                if field == "loss_tangent" and "conductivity_s_m" not in given and a is None:
                    a = 0.0
                if (a is None) != (b is None) or (a is not None and abs(float(a) - float(b)) > 1e-12 * max(1.0, abs(b))):
                    raise DraftError(f"material {material_id!r} carries {field} {a} but the catalogue record "
                                     f"{ident} has {b}; use the catalogue id without your own numbers")
        renamed[material_id] = ident
    parts = [{"id": p["id"], "role": p["role"], "material": renamed[p.get("material", "pec")],
              "shape": copy.deepcopy(p["shape"])} for p in document["parts"]]
    for part in parts:
        problem = role_problem(part["role"], part["material"], local)
        if problem:
            raise DraftError(f"part {part['id']}: {problem}")
    return {"name": _name(name if name is not None else document.get("name", "model")), "parts": parts,
            "local_materials": local}


class DraftStore:
    """Drafts under ``root/models``: create, read, list, write a revision, undo."""

    def __init__(self, root, history_limit: int = HISTORY_LIMIT) -> None:
        self.root = Path(root)
        self.folder = self.root / "models"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.history_limit = int(history_limit)

    def path(self, model_id: str) -> Path:
        """The file of one model id (refused unless the id is 16 lowercase hex characters)."""
        if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id):
            raise DraftError("model id must be 16 lowercase hex characters")
        return self.folder / f"{model_id}.json"

    def _write(self, record: dict) -> None:
        path = self.path(record["id"])
        handle, temporary = tempfile.mkstemp(dir=self.folder, prefix=f".{record['id']}.", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(record, stream, indent=1, allow_nan=False)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def load(self, model_id: str) -> dict:
        """The whole stored record of one model (history included)."""
        path = self.path(model_id)
        if not path.is_file():
            raise DraftError(f"no model {model_id}")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != SCHEMA or record.get("id") != model_id or not record.get("history"):
            raise DraftError(f"model file {model_id} is not a {SCHEMA} record")
        return record

    @staticmethod
    def _head(record: dict) -> dict:
        return record["history"][record["head"]]

    def create(self, name: str | None = None, document: Mapping | None = None) -> dict:
        """A new draft, empty or from a `metaclaw.brep-model/1` document; returns its listing row."""
        draft = (from_document(document, name) if document is not None else
                 {"name": _name(name), "parts": [], "local_materials": {}})
        model_id = new_id()
        while self.path(model_id).exists():
            model_id = new_id()
        change = "created from a document" if document is not None else "created empty"
        record = {"schema": SCHEMA, "id": model_id, "name": draft["name"], "created_at": _now(), "head": 0,
                  "local_materials": draft["local_materials"],
                  "next_revision": 1, "history": [{"revision": 0, "at": _now(), "change": change,
                                                   "parts": draft["parts"]}]}
        self._write(record)
        return self.row(record)

    @staticmethod
    def row(record: dict) -> dict:
        """The listing row of a record: id, name, part count and current revision."""
        head = record["history"][record["head"]]
        return {"id": record["id"], "name": record["name"], "parts": len(head["parts"]), "revision": head["revision"]}

    def list(self) -> list[dict]:
        """Listing rows of every stored model, by id."""
        rows = []
        for path in sorted(self.folder.glob("*.json")):
            if MODEL_ID.fullmatch(path.stem):
                try:
                    rows.append(self.row(self.load(path.stem)))
                except (DraftError, ValueError, KeyError):
                    continue
        return rows

    def current(self, model_id: str) -> dict:
        """The current draft: {id, name, revision, parts} (a copy)."""
        record = self.load(model_id)
        head = self._head(record)
        return {"id": model_id, "name": record["name"], "revision": head["revision"],
                "parts": copy.deepcopy(head["parts"]),
                "local_materials": copy.deepcopy(record.get("local_materials") or {})}

    def commit(self, model_id: str, draft: Mapping, change: str) -> int:
        """Write `draft` (name and parts) as a new revision after the current one; returns its number.

        Revisions after the current one (left by an undo) are dropped; the history keeps
        the last `history_limit` revisions. Revision numbers are never reused.
        """
        record = self.load(model_id)
        number = record["next_revision"]
        history = record["history"][:record["head"] + 1]
        history.append({"revision": number, "at": _now(), "change": str(change)[:500],
                        "parts": copy.deepcopy(list(draft["parts"]))})
        history = history[-self.history_limit:]
        record.update(history=history, head=len(history) - 1, next_revision=number + 1,
                      name=_name(draft.get("name", record["name"])))
        self._write(record)
        return number

    def undo(self, model_id: str) -> dict:
        """Make the revision before the current one current again; returns {undone, revision, change}."""
        record = self.load(model_id)
        if record["head"] == 0:
            oldest = record["history"][0]["revision"]
            raise DraftError(f"nothing to undo: revision {oldest} is the oldest one kept")
        undone = self._head(record)
        record["head"] -= 1
        self._write(record)
        return {"undone": undone["revision"], "undone_change": undone["change"],
                "revision": self._head(record)["revision"]}

    def history(self, model_id: str) -> list[dict]:
        """[{revision, at, change, parts, current}] of the kept revisions, oldest first."""
        record = self.load(model_id)
        return [{"revision": h["revision"], "at": h["at"], "change": h["change"], "parts": len(h["parts"]),
                 "current": index == record["head"]} for index, h in enumerate(record["history"])]

    def document(self, model_id: str) -> dict:
        """The current draft exported as a `metaclaw.brep-model/1` document."""
        return export(self.current(model_id))
