"""Launch the FEM worker and read its array exchange formats."""

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import BadZipFile, ZipFile

import numpy as np

SCHEMA_REQUEST = "metaclaw-fem-worker-request/1"
_SCHEMA_RESULT = "metaclaw-fem-worker-result/1"
_ERROR_CLASSES = {"Invalid", "Refused", "Numerical", "Geometry", "Io", "Cancelled"}


class FemWorkerError(RuntimeError):
    """A worker, transport, or artifact failure with its protocol class."""

    def __init__(self, error_class: str, message: str):
        super().__init__(message)
        self.error_class = error_class


def find_worker(explicit=None) -> Path:
    """Resolve the configured executable, giving the environment priority."""
    configured = os.environ.get("METACLAW_FEM_WORKER") or explicit
    if configured is None:
        raise FemWorkerError("Refused", "Set METACLAW_FEM_WORKER or pass worker")
    try:
        path = Path(configured).expanduser().resolve()
        if path.is_file() and os.access(path, os.X_OK):
            return path
    except (OSError, RuntimeError, ValueError) as error:
        raise FemWorkerError("Refused", f"Cannot resolve FEM worker {configured!r}") from error
    raise FemWorkerError("Refused", f"FEM worker is unavailable or not executable at {path}")


def run(request: dict, out_dir, *, worker=None, timeout_s: float, threads: int = 4) -> dict:
    """Send a JSON request to one process and return its successful receipt."""
    if type(threads) is not int or not 1 <= threads <= 64:
        raise FemWorkerError("Invalid", "threads must be an integer in 1..=64")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (float, int))
        or timeout_s <= 0
        or (isinstance(timeout_s, float) and not math.isfinite(timeout_s))
    ):
        raise FemWorkerError("Invalid", "timeout_s must be finite and positive")
    if not isinstance(request, dict) or not isinstance(request.get("operation"), str):
        raise FemWorkerError("Invalid", "request must be a dict with an operation string")
    if request.get("schema", SCHEMA_REQUEST) != SCHEMA_REQUEST:
        raise FemWorkerError("Invalid", f"Expected schema {SCHEMA_REQUEST}")
    payload = {**request, "schema": SCHEMA_REQUEST, "threads": threads}
    try:
        serialized = json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise FemWorkerError("Invalid", f"FEM request is not finite JSON: {error}") from error
    executable = find_worker(worker)
    try:
        destination = Path(out_dir).resolve()
        if destination.exists() and (
            not destination.is_dir() or next(destination.iterdir(), None) is not None
        ):
            raise FemWorkerError("Invalid", "Output directory must be empty")
        with tempfile.TemporaryDirectory(prefix="metaclaw-fem-") as temporary:
            request_path = Path(temporary) / "request.json"
            request_path.write_text(serialized, encoding="utf-8")
            completed = subprocess.run(
                [str(executable), str(request_path), str(destination)],
                timeout=timeout_s,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
    except subprocess.TimeoutExpired as error:
        raise FemWorkerError("Cancelled", f"FEM worker timed out after {timeout_s:g} s") from error
    except (OSError, ValueError, OverflowError) as error:
        raise FemWorkerError("Io", f"Cannot launch FEM worker: {error}") from error

    try:
        receipt = json.loads((destination / "result.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        diagnostic = (completed.stderr or "").strip()
        line = (completed.stdout or "").strip().split()
        if completed.returncode != 0 and len(line) == 2 and line[0] == "error":
            if line[1] in _ERROR_CLASSES:
                raise FemWorkerError(line[1], diagnostic or str(error)) from error
        message = f"Missing or unreadable worker receipt (exit {completed.returncode})"
        raise FemWorkerError("Io", f"{message}: {diagnostic or error}") from error

    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != _SCHEMA_RESULT
        or type(receipt.get("ok")) is not bool
    ):
        raise FemWorkerError("Io", "Malformed FEM worker receipt")
    if not receipt["ok"]:
        error_class = receipt.get("error_class")
        message = receipt.get("message")
        if not isinstance(error_class, str) or error_class not in _ERROR_CLASSES:
            raise FemWorkerError("Io", "Invalid error class in FEM worker receipt")
        if not isinstance(message, str):
            raise FemWorkerError("Io", "Missing error message in FEM worker receipt")
        raise FemWorkerError(error_class, message)
    if completed.returncode != 0:
        raise FemWorkerError("Io", f"FEM worker exited {completed.returncode} after reporting success")
    return receipt


def _array(archive, name, dtype, shape):
    array = archive[name]
    if array.dtype.str != dtype or array.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(array.shape, shape)
    ):
        raise ValueError(f"Unexpected shape or dtype for {name}: {array.shape}, {array.dtype}")
    if not array.flags.c_contiguous:
        raise ValueError(f"Expected C-order array for {name}")
    return array


def read_mesh_npz(path) -> dict:
    """Read a tetrahedron or triangle mesh and its schema metadata."""
    try:
        with open(path, "rb") as stream:
            with ZipFile(stream) as zip_file:
                meta = json.loads(zip_file.read("meta.json"))
            if not isinstance(meta, dict) or meta.get("schema") != "metaclaw-fem-mesh/1":
                raise ValueError("Expected metaclaw-fem-mesh/1 metadata")
            kind = meta.get("kind")
            if meta.get("length_unit") != "m" or kind not in ("tet", "tri"):
                raise ValueError("Expected a tet or tri mesh in metres")
            for key in ("region_names", "boundary_names"):
                if not isinstance(meta.get(key), list) or not all(
                    isinstance(name, str) for name in meta[key]
                ):
                    raise ValueError(f"Invalid mesh metadata field {key}")
            points_dim = 3 if kind == "tet" else 2
            cells, regions, faces = (
                ("tets", "tet_region", "boundary_tris")
                if kind == "tet"
                else ("tris", "tri_region", "boundary_edges")
            )
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                points = _array(archive, "points", "<f8", (None, points_dim))
                connectivity = _array(archive, cells, "<u4", (None, points_dim + 1))
                boundary = _array(archive, faces, "<u4", (None, points_dim))
                region_ids = _array(archive, regions, "<u4", (len(connectivity),))
                boundary_ids = _array(archive, "boundary_label", "<u4", (len(boundary),))
            if not np.isfinite(points).all():
                raise ValueError("Mesh coordinates must be finite")
            for array, limit in (
                (connectivity, len(points)),
                (boundary, len(points)),
                (region_ids, len(meta["region_names"])),
                (boundary_ids, len(meta["boundary_names"])),
            ):
                if array.size and array.max() >= limit:
                    raise ValueError("Mesh connectivity or label index is out of range")
    except OSError as error:
        raise FemWorkerError("Io", f"Cannot read mesh NPZ: {error}") from error
    except (BadZipFile, KeyError, TypeError, ValueError, EOFError) as error:
        raise FemWorkerError("Invalid", f"Invalid mesh NPZ: {error}") from error
    return {
        "meta": meta,
        "points": points,
        cells: connectivity,
        regions: region_ids,
        faces: boundary,
        "boundary_label": boundary_ids,
    }


class _OperatorArrays(dict):
    """CSR exchange arrays with an optional SciPy conversion."""

    def to_scipy(self):
        """Build a complex SciPy CSR matrix if SciPy is importable."""
        try:
            from scipy.sparse import csr_matrix
        except ImportError as error:
            raise FemWorkerError("Refused", "SciPy is required for to_scipy()") from error
        size = len(self["indptr"]) - 1
        data = self["data_re"] + 1j * self["data_im"]
        return csr_matrix((data, self["indices"], self["indptr"]), shape=(size, size))


def read_operator_npz(path) -> dict:
    """Read the full Maxwell CSR and DOF arrays without importing SciPy."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            indptr = _array(archive, "indptr", "<i8", (None,))
            indices = _array(archive, "indices", "<u4", (None,))
            size = len(indptr) - 1
            if (
                size < 0
                or indptr[0] != 0
                or indptr[-1] != len(indices)
                or (indptr[1:] < indptr[:-1]).any()
                or (indices.size and indices.max() >= size)
            ):
                raise ValueError("Invalid operator CSR offsets or indices")
            return _OperatorArrays(
                indptr=indptr,
                indices=indices,
                data_re=_array(archive, "data_re", "<f8", indices.shape),
                data_im=_array(archive, "data_im", "<f8", indices.shape),
                free=_array(archive, "free", "|b1", (size,)),
                dof_entity=_array(archive, "dof_entity", "<u4", (size, 2)),
                dof_order=_array(archive, "dof_order", "|u1", (size,)),
            )
    except OSError as error:
        raise FemWorkerError("Io", f"Cannot read operator NPZ: {error}") from error
    except (BadZipFile, KeyError, TypeError, ValueError, EOFError) as error:
        raise FemWorkerError("Invalid", f"Invalid operator NPZ: {error}") from error


def _operation(operation, inputs, out_dir, timeout_s, worker, threads):
    return run(
        {**inputs, "operation": operation},
        out_dir,
        worker=worker,
        timeout_s=timeout_s,
        threads=threads,
    )


def cavity_eigen(
    mesh_path, *, order, family="ned2", materials, pec, nev, sigma, out_dir,
    timeout_s, worker=None, threads=4,
) -> dict:
    """Solve the lossless cavity pencil for its lowest positive eigenvalues."""
    inputs = dict(
        mesh_path=os.fspath(mesh_path), order=order, family=family, materials=materials,
        pec=list(pec), nev=nev, sigma=sigma,
    )
    return _operation("cavity_eigen", inputs, out_dir, timeout_s, worker, threads)


def waveguide_modes(
    mesh_path, *, order, f, materials, walls, target, modes, out_dir, timeout_s,
    candidates=None, admit_evanescent=False, worker=None, threads=4,
) -> dict:
    """Solve a cross-section mode pencil at frequency f in hertz."""
    inputs = dict(
        mesh_path=os.fspath(mesh_path), order=order, f=f, materials=materials, walls=walls,
        target=target, modes=modes, candidates=candidates, admit_evanescent=admit_evanescent,
    )
    return _operation("waveguide_modes", inputs, out_dir, timeout_s, worker, threads)


def driven_ports(
    mesh_path, *, order, f, materials, boundaries, ports, out_dir, timeout_s,
    family="ned2", condense=False, fields=None, worker=None, threads=4,
) -> dict:
    """Solve all incident port modes and optionally sample the resulting fields."""
    sections = [{**port, "mesh_path": os.fspath(port["mesh_path"])} for port in ports]
    inputs = dict(
        mesh_path=os.fspath(mesh_path), order=order, f=f, family=family, materials=materials,
        boundaries=boundaries, ports=sections, condense=condense,
    )
    if fields is not None:
        inputs["fields"] = fields
    return _operation("driven_ports", inputs, out_dir, timeout_s, worker, threads)


def assemble_operator(
    mesh_path, *, order, f, materials, boundaries, out_dir, timeout_s,
    family="ned2", worker=None, threads=4,
) -> dict:
    """Assemble the full Maxwell matrix and its DOF metadata."""
    inputs = dict(
        mesh_path=os.fspath(mesh_path), order=order, f=f, family=family,
        materials=materials, boundaries=boundaries,
    )
    return _operation("assemble_operator", inputs, out_dir, timeout_s, worker, threads)


def mesh_structured(spec, *, out_dir, timeout_s, worker=None, threads=4) -> dict:
    """Generate a tetrahedral mesh from a JSON-ready StructuredSpec mapping."""
    return _operation("mesh_structured", spec, out_dir, timeout_s, worker, threads)
