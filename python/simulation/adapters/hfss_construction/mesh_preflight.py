"""Offline facet-budget admission before HFSS's serialized STL-to-B-rep import."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import stat
import struct


BREP_FACE_BUDGET = 20_000
# Preparation already bounds its source-topology reader to this many bytes.
MAX_ASCII_STL_BYTES = 256 * 1024 * 1024
_READ_SIZE = 64 * 1024
_WORD_OR_NEWLINE = re.compile(rb"\S+|[\r\n]")
_COORDINATE = re.compile(rb"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?")
_FACET_WORDS = (
    b"normal", None, None, None, b"outer", b"loop",
    b"vertex", None, None, None, b"vertex", None, None, None,
    b"vertex", None, None, None, b"endloop", b"endfacet",
)


def _identity(state):
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns


def _physical_path(path):
    logical = Path(path)
    physical = logical.resolve(strict=True)
    if (logical.suffix.casefold() == ".stl") != (physical.suffix.casefold() == ".stl"):
        raise ValueError(f"{logical}: STL format differs after resolving the source path")
    return physical


@dataclass(frozen=True)
class PreparedMesh:
    path: Path
    source_triangles: int | None
    _identity: tuple[int, int, int, int]

    def check_source(self, logical_path=None):
        """Return the checked physical path for dispatch; optionally recheck a caller's alias."""
        current = self.path if logical_path is None else _physical_path(logical_path)
        if current != self.path or _identity(self.path.stat()) != self._identity:
            raise ValueError(f"{self.path}: source changed after CAD preflight")
        return self.path


def _ascii_words(stream):
    """Tokenize bounded reads, including records spanning reads and CR-only files."""
    partial = b""
    skip_solid_name = False
    previous_name_word = b""
    named_facet = False
    while True:
        chunk = stream.read(_READ_SIZE)
        data = partial + chunk
        if not data.isascii() or b"\0" in data:
            raise ValueError("invalid ASCII STL or inconsistent binary STL header/length")
        partial = b""
        for match in _WORD_OR_NEWLINE.finditer(data):
            word = match.group()
            if word in (b"\r", b"\n"):
                skip_solid_name = False
                previous_name_word = b""
                named_facet = False
            elif chunk and match.end() == len(data):
                if skip_solid_name and len(word) > 8:
                    # Only complete grammar keywords matter in an arbitrary solid name.
                    partial = b"#"
                elif len(word) > _READ_SIZE:
                    raise ValueError("STL token exceeds the parser limit")
                else:
                    partial = word
            elif skip_solid_name:
                word = word.lower()
                if previous_name_word == b"facet" and word == b"normal":
                    named_facet = True
                if named_facet and previous_name_word == b"outer" and word == b"loop":
                    raise ValueError("ambiguous ASCII STL facet embedded in a solid name")
                previous_name_word = word
            else:
                word = word.lower()
                skip_solid_name = word in (b"solid", b"endsolid")
                yield word
        if not chunk:
            break


def _within_budget(count, *, lower_bound=False):
    if count > BREP_FACE_BUDGET:
        quantity = "at least " if lower_bound else ""
        raise ValueError(
            f"{quantity}{count} STL triangles exceed the {BREP_FACE_BUDGET} "
            "face budget for HFSS B-rep import"
        )
    if count == 0:
        raise ValueError("STL contains no triangles")
    return count


def _stl_count(stream, size):
    header = stream.read(84)
    if len(header) == 84:
        count, = struct.unpack_from("<I", header, 80)
        if size == 84 + count * 50:
            return _within_budget(count)

    if size > MAX_ASCII_STL_BYTES:
        raise ValueError(
            f"inconsistent binary STL length or ASCII STL exceeds the {MAX_ASCII_STL_BYTES}-byte source limit"
        )
    stream.seek(0)
    words = _ascii_words(stream)
    count = 0
    in_solid = False
    for word in words:
        if word == b"solid" and not in_solid:
            in_solid = True
        elif word == b"endsolid" and in_solid:
            in_solid = False
        elif word == b"facet" and in_solid:
            for expected in _FACET_WORDS:
                token = next(words, b"")
                if expected is None:
                    if not _COORDINATE.fullmatch(token) or not math.isfinite(float(token)):
                        raise ValueError("malformed ASCII STL numeric field")
                elif expected != token:
                    raise ValueError("malformed or incomplete ASCII STL facet")
            count += 1
            if count > BREP_FACE_BUDGET:
                _within_budget(count, lower_bound=True)
        else:
            raise ValueError("invalid ASCII STL structure or inconsistent binary STL header/length")
    if in_solid:
        raise ValueError("incomplete ASCII STL solid")
    return _within_budget(count)


def prepare_mesh(path):
    """Inspect one physical input. Small STL and native CAD keep their original path."""
    logical = Path(path)
    path = _physical_path(logical)
    state = path.stat()
    if not stat.S_ISREG(state.st_mode):
        raise ValueError(f"{path}: CAD input must be a regular file")
    identity = _identity(state)
    count = None
    if path.suffix.casefold() == ".stl":
        with path.open("rb") as stream:
            if _identity(os.fstat(stream.fileno())) != identity:
                raise ValueError(f"{path}: source changed during CAD preflight")
            try:
                count = _stl_count(stream, state.st_size)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
    result = PreparedMesh(path, count, identity)
    result.check_source(logical)
    return result


def check_stl_budget(path):
    """Return the admitted facet count before native dispatch, or raise."""
    result = prepare_mesh(path)
    if result.source_triangles is None:
        raise ValueError(f"{result.path}: expected an STL input")
    return result.source_triangles


def prepare_meshes(paths):
    """Preflight distinct source paths. Native work begins after all inputs pass."""
    unique = list(dict.fromkeys(_physical_path(path) for path in paths))
    if len(unique) < 2:
        return {path: prepare_mesh(path) for path in unique}
    with ThreadPoolExecutor(max_workers=min(4, len(unique)), thread_name_prefix="hfss-mesh") as pool:
        return dict(zip(unique, pool.map(prepare_mesh, unique)))


def prepare_stl_placements(paths_by_id):
    """Bind declared STL placements to their initially resolved physical STL files."""
    resolved = {key: _physical_path(path) for key, path in paths_by_id.items()}
    for path in resolved.values():
        if path.suffix.casefold() != ".stl":
            raise ValueError(f"{path}: a declared STL placement requires an STL file")
    admitted = prepare_meshes(resolved.values())
    placements = {}
    for key, path in resolved.items():
        mesh = admitted.get(path)
        if mesh is None or mesh.path != path:
            raise ValueError(f"{path}: source changed during placement preflight")
        mesh.check_source(paths_by_id[key])
        placements[key] = mesh
    return placements
