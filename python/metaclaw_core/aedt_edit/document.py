"""Byte-preserving AEDT block scanner and scoped edit primitives."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


BEGIN_RE = re.compile(rb"^[ \t]*\$begin '((?:''|[^'])*)'[ \t]*$")
END_RE = re.compile(rb"^[ \t]*\$end '((?:''|[^'])*)'[ \t]*$")


class AedtDocumentError(RuntimeError):
    """The document is structurally ambiguous or an edit is not exact."""


@dataclass(frozen=True)
class BlockSpan:
    name: str
    path: tuple[str, ...]
    start: int
    end: int
    end_line_start: int
    parent_path: tuple[str, ...] | None


@dataclass(frozen=True)
class EditRecord:
    operation_id: str
    operation_type: str
    selector: tuple[str, ...]
    match_count: int
    before_byte_count: int
    after_byte_count: int


def _line_spans(payload: bytes) -> Iterable[tuple[int, int, int, bytes]]:
    offset = 0
    for raw in payload.splitlines(keepends=True):
        body = raw.rstrip(b"\r\n")
        yield offset, offset + len(raw), offset + len(body), body
        offset += len(raw)
    if offset < len(payload):
        yield offset, len(payload), len(payload), payload[offset:]


class AedtDocument:
    """Mutable payload with a fresh structural parse after every operation."""

    def __init__(self, payload: bytes):
        if not payload:
            raise AedtDocumentError("AEDT payload is empty")
        self.payload = payload
        self.records: list[EditRecord] = []
        self._blocks: tuple[BlockSpan, ...] = ()
        self._parse()

    def _parse(self) -> None:
        stack: list[dict[str, object]] = []
        blocks: list[BlockSpan] = []
        in_cdata = False
        project_closed = False
        for line_number, (line_start, line_end, body_end, body) in enumerate(
            _line_spans(self.payload), start=1
        ):
            if project_closed:
                # AEDT may append an opaque AllReferencedFilesForProject
                # container.  It is outside the editable project tree and is
                # retained byte-for-byte without interpreting it.
                break
            if line_number == 1 and body.startswith(b"\xef\xbb\xbf"):
                body = body[3:]
            if b"\x00" in body:
                if stack:
                    raise AedtDocumentError("opaque/binary bytes occur inside the AnsoftProject tree")
                continue
            try:
                body.decode("utf-8")
            except UnicodeDecodeError:
                if stack:
                    raise AedtDocumentError("non-UTF-8 bytes occur inside the AnsoftProject tree")
                continue
            begins_cdata = b"$begin_cdata$" in body
            ends_cdata = b"$end_cdata$" in body
            if in_cdata:
                if ends_cdata:
                    in_cdata = False
                continue
            if begins_cdata and not ends_cdata:
                in_cdata = True
                continue
            begin = BEGIN_RE.match(body)
            if begin:
                name = begin.group(1).replace(b"''", b"'").decode("utf-8")
                parent_path = tuple(item["name"] for item in stack) or None
                path = (*parent_path, name) if parent_path else (name,)
                stack.append(
                    {
                        "name": name,
                        "path": path,
                        "start": line_start,
                        "parent_path": parent_path,
                    }
                )
                continue
            end = END_RE.match(body)
            if end:
                name = end.group(1).replace(b"''", b"'").decode("utf-8")
                if not stack or stack[-1]["name"] != name:
                    expected = stack[-1]["name"] if stack else None
                    raise AedtDocumentError(
                        f"mismatched AEDT block end {name!r}; expected {expected!r}"
                    )
                opened = stack.pop()
                blocks.append(
                    BlockSpan(
                        name=name,
                        path=opened["path"],  # type: ignore[arg-type]
                        start=int(opened["start"]),
                        end=line_end,
                        end_line_start=line_start,
                        parent_path=opened["parent_path"],  # type: ignore[arg-type]
                    )
                )
                if not stack and name == "AnsoftProject":
                    project_closed = True
        if in_cdata:
            raise AedtDocumentError("unterminated AEDT cdata section")
        if stack:
            raise AedtDocumentError(f"unterminated AEDT block {stack[-1]['name']!r}")
        roots = [item for item in blocks if item.parent_path is None]
        projects = [item for item in roots if item.name == "AnsoftProject"]
        if len(projects) != 1 or len(roots) != 1:
            raise AedtDocumentError(
                f"expected one top-level AnsoftProject block; found roots={[item.name for item in roots]}"
            )
        self._blocks = tuple(blocks)

    def select(self, path: tuple[str, ...]) -> BlockSpan:
        matches = [item for item in self._blocks if item.path == path]
        if len(matches) != 1:
            raise AedtDocumentError(
                f"block selector {'/'.join(path)} resolved {len(matches)} times; expected exactly one"
            )
        return matches[0]

    def block_bytes(self, path: tuple[str, ...]) -> bytes:
        span = self.select(path)
        return self.payload[span.start : span.end]

    def replace_text(
        self,
        *,
        operation_id: str,
        path: tuple[str, ...],
        old: str,
        new: str,
        expected_count: int,
    ) -> None:
        span = self.select(path)
        old_bytes = old.encode("utf-8")
        new_bytes = new.encode("utf-8")
        scoped = self.payload[span.start : span.end]
        count = scoped.count(old_bytes)
        if count != expected_count:
            raise AedtDocumentError(
                f"operation {operation_id!r} matched {count} times; expected {expected_count}"
            )
        replacement = scoped.replace(old_bytes, new_bytes)
        before = len(self.payload)
        self.payload = self.payload[: span.start] + replacement + self.payload[span.end :]
        self.records.append(
            EditRecord(operation_id, "replace_text", path, count, before, len(self.payload))
        )
        self._parse()

    def replace_block(self, *, operation_id: str, path: tuple[str, ...], replacement: str) -> None:
        span = self.select(path)
        replacement_bytes = replacement.encode("utf-8")
        before = len(self.payload)
        self.payload = self.payload[: span.start] + replacement_bytes + self.payload[span.end :]
        self.records.append(
            EditRecord(operation_id, "replace_block", path, 1, before, len(self.payload))
        )
        self._parse()

    def insert_before_block_end(self, *, operation_id: str, path: tuple[str, ...], text: str) -> None:
        span = self.select(path)
        insertion = text.encode("utf-8")
        before = len(self.payload)
        self.payload = (
            self.payload[: span.end_line_start] + insertion + self.payload[span.end_line_start :]
        )
        self.records.append(
            EditRecord(
                operation_id,
                "insert_before_block_end",
                path,
                1,
                before,
                len(self.payload),
            )
        )
        self._parse()

    def assert_text_count(
        self, *, assertion_id: str, path: tuple[str, ...], text: str, expected_count: int
    ) -> dict[str, object]:
        count = self.block_bytes(path).count(text.encode("utf-8"))
        if count != expected_count:
            raise AedtDocumentError(
                f"assertion {assertion_id!r} observed {count}; expected {expected_count}"
            )
        return {"id": assertion_id, "accepted": True, "observed_count": count}

    def assert_text_absent(
        self, *, assertion_id: str, path: tuple[str, ...], text: str
    ) -> dict[str, object]:
        return self.assert_text_count(
            assertion_id=assertion_id, path=path, text=text, expected_count=0
        )
