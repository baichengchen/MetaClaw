"""Board revisions: the opened file is never overwritten.

Layout beneath the service data root::

    revisions/<board-id>/head.json             {"head": "r0003"}
    revisions/<board-id>/r0001/board.kicad_pcb exact candidate bytes
    revisions/<board-id>/r0001/record.json     parent, operation, arguments, changes, checks

``r0000`` is the opened board itself (``boards/<board-id>/board.kicad_pcb``) and has
no folder. Restoring or undoing moves only the head pointer; no revision is deleted.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import mkdtemp
from threading import RLock

ROOT_ID = "r0000"
REVISION_ID = re.compile(r"r\d{4,9}\Z")
SCHEMA = "metaclaw.board-revision/1"


class RevisionError(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RevisionStore:
    def __init__(self, folder, original, opened_at=None):
        self.folder, self.original = Path(folder), Path(original)
        self.opened_at = opened_at
        self._lock = RLock()

    # ---- reading -------------------------------------------------------------
    def _dir(self, identity):
        if not isinstance(identity, str) or not REVISION_ID.fullmatch(identity):
            raise RevisionError("Invalid revision id")
        return self.folder / identity

    def exists(self, identity):
        return identity == ROOT_ID or (self._dir(identity) / "record.json").is_file()

    def path(self, identity):
        if identity == ROOT_ID:
            return self.original
        folder = self._dir(identity)
        if folder.is_symlink() or not (folder / "record.json").is_file():
            raise RevisionError(f"Revision {identity} does not exist")
        return folder / "board.kicad_pcb"

    def text(self, identity):
        return self.path(identity).read_bytes().decode("utf-8")

    def record(self, identity):
        if identity == ROOT_ID:
            return {"schema": SCHEMA, "id": ROOT_ID, "parent": None, "operation": "open",
                    "created_at": self.opened_at, "arguments": {}, "objects_changed": [], "checks": [],
                    "summary": "Opened board (never modified)", "size_bytes": self.original.stat().st_size}
        self.path(identity)
        return json.loads((self._dir(identity) / "record.json").read_text(encoding="utf-8"))

    def ids(self):
        if not self.folder.is_dir():
            return [ROOT_ID]
        found = sorted((p.name for p in self.folder.iterdir()
                        if p.is_dir() and REVISION_ID.fullmatch(p.name) and (p / "record.json").is_file()),
                       key=lambda n: int(n[1:]))
        return [ROOT_ID] + found

    def head(self):
        leaf = self.folder / "head.json"
        if not leaf.is_file():
            return ROOT_ID
        value = json.loads(leaf.read_text(encoding="utf-8")).get("head")
        return value if isinstance(value, str) and self.exists(value) else ROOT_ID

    def chain(self, identity):
        """Records from ``identity`` back to the opened board."""
        out, seen = [], set()
        while identity is not None:
            if identity in seen:
                raise RevisionError("Revision parent chain is cyclic")
            seen.add(identity)
            rec = self.record(identity)
            out.append(rec)
            identity = rec.get("parent")
        return out

    def listing(self):
        head = self.head()
        rows = []
        for identity in self.ids():
            rec = self.record(identity)
            rows.append({"id": identity, "parent": rec.get("parent"), "created_at": rec.get("created_at"),
                         "operation": rec.get("operation"), "summary": rec.get("summary"),
                         "objects_changed": len(rec.get("objects_changed") or []), "head": identity == head,
                         "candidate": rec.get("candidate")})
        return {"head": head, "revisions": rows}

    # ---- writing -------------------------------------------------------------
    def _set_head(self, identity):
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = self.folder / f".head-{os.getpid()}.tmp"
        temporary.write_text(json.dumps({"head": identity, "updated_at": now()}), encoding="utf-8")
        temporary.replace(self.folder / "head.json")

    def add(self, parent, text, record):
        """Write a new revision whose parent is ``parent`` and make it the head."""
        with self._lock:
            if not self.exists(parent):
                raise RevisionError(f"Parent revision {parent} does not exist")
            self.folder.mkdir(parents=True, exist_ok=True)
            numbers = [int(i[1:]) for i in self.ids()]
            identity = f"r{max(numbers) + 1:04d}"
            staging = Path(mkdtemp(prefix=".rev-", dir=self.folder))
            data = text.encode("utf-8")
            (staging / "board.kicad_pcb").write_bytes(data)
            full = {**record, "schema": SCHEMA, "id": identity, "parent": parent, "created_at": now(),
                    "size_bytes": len(data)}
            (staging / "record.json").write_text(json.dumps(full, allow_nan=False, indent=1), encoding="utf-8")
            staging.replace(self.folder / identity)
            self._set_head(identity)
            return full

    def restore(self, identity):
        with self._lock:
            if not self.exists(identity):
                raise RevisionError(f"Revision {identity} does not exist")
            previous = self.head()
            self._set_head(identity)
            return {"head": identity, "previous_head": previous}

    def undo(self):
        with self._lock:
            head = self.head()
            parent = self.record(head).get("parent")
            if parent is None:
                raise RevisionError("The opened board has no parent revision to undo to")
            self._set_head(parent)
            return {"head": parent, "undone": head}

    def remove_all(self):
        """Delete this board's revisions; only folders and files this store writes are accepted."""
        with self._lock:
            if not self.folder.exists():
                return
            if self.folder.is_symlink():
                raise RevisionError("Linked revision storage is refused")
            for entry in self.folder.iterdir():
                if entry.is_dir() and REVISION_ID.fullmatch(entry.name) and not entry.is_symlink():
                    if {p.name for p in entry.iterdir()} - {"board.kicad_pcb", "record.json"}:
                        raise RevisionError(f"Unexpected files in revision {entry.name}")
                elif entry.is_dir() and entry.name.startswith(".rev-") and not entry.is_symlink():
                    continue                      # staging folder left by an interrupted add()
                elif not (entry.is_file() and (entry.name == "head.json" or entry.name.startswith(".head-"))):
                    raise RevisionError(f"Unexpected entry {entry.name} in revision storage")
            for entry in self.folder.iterdir():
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            self.folder.rmdir()
