"""Optional Windows native triangle-quadrature loader and explicit local build.

The Python implementation remains the independent numerical reference. Building
is explicit and needs the existing MSVC developer environment; importing never
installs a compiler, starts a process, or mutates the environment.
"""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import subprocess

import numpy as np

_LIBRARY = None
_LOOKED = False


def numerical_runtime_info():
    library = native_library()
    result = {"triangle_kernel": "native_cpp" if library is not None else "numpy_reference",
              "native_abi": 2 if library is not None else None,
              "quadrature_kernel_revision": "static_extraction_direct_far_64diam_v2",
              "fused_local_reaction": bool(library is not None and hasattr(library, "flexible_local_reaction")),
              "native_threads": int(os.environ.get("METACLAW_SURFACE_THREADS", "8")) if library is not None else 0,
              "numpy_version": np.__version__}
    try:
        from threadpoolctl import threadpool_info
        result["blas_libraries"] = [{key: value[key] for key in ("internal_api", "num_threads", "version")}
                                     for value in threadpool_info() if value["user_api"] == "blas"]
    except ImportError:
        result["blas_libraries"] = None
    return result


def native_library():
    global _LIBRARY, _LOOKED
    if _LOOKED:
        return _LIBRARY
    configured = os.environ.get("METACLAW_SURFACE_NATIVE_DLL")
    candidate = Path(configured) if configured else Path(__file__).with_name("surface_quadrature.dll")
    if not candidate.is_file():
        if configured:
            raise FileNotFoundError(f"configured surface quadrature library does not exist: {candidate}")
        _LOOKED = True
        return None
    library = ctypes.CDLL(str(candidate.resolve()))
    library.flexible_quadrature_abi.restype = ctypes.c_int
    if library.flexible_quadrature_abi() != 2:
        raise RuntimeError("incompatible native surface quadrature ABI")
    pointer = ctypes.POINTER(ctypes.c_double)
    library.flexible_triangle_integrals.argtypes = ([ctypes.c_int]*3+[pointer]*6
        +[ctypes.c_double]*2+[ctypes.c_int]+[pointer]*3)
    library.flexible_triangle_integrals.restype = ctypes.c_int
    if hasattr(library, "flexible_local_reaction"):
        library.flexible_local_reaction.argtypes = ([ctypes.c_int]*3+[pointer]*10
            +[ctypes.c_double]*7+[ctypes.c_int,pointer])
        library.flexible_local_reaction.restype = ctypes.c_int
    _LIBRARY = library
    _LOOKED = True
    return library


def integrate_native(points, triangles, areas, normals, samples, weights, k):
    library = native_library()
    if library is None:
        return None
    inputs = [np.ascontiguousarray(value, dtype=np.float64) for value in (points, triangles, areas, normals, samples, weights)]
    np_, nt, nq = len(inputs[0]), len(inputs[1]), inputs[4].shape[1]
    scalar = np.empty((np_, nt), complex)
    moment, gradient = np.empty((np_, nt, 3), complex), np.empty((np_, nt, 3), complex)
    pointer = ctypes.POINTER(ctypes.c_double)
    threads = int(os.environ.get("METACLAW_SURFACE_THREADS", "8"))
    if not 1 <= threads <= 64:
        raise ValueError("METACLAW_SURFACE_THREADS must be from 1 to 64")
    args = [value.ctypes.data_as(pointer) for value in inputs]
    outputs = [value.ctypes.data_as(pointer) for value in (scalar, moment, gradient)]
    error = library.flexible_triangle_integrals(np_, nt, nq, *args, float(np.real(k)), float(np.imag(k)), threads, *outputs)
    if error:
        raise ValueError("native quadrature observation on an ideal triangle edge requires exclusion or a limiting trace")
    return scalar, moment, gradient


def local_reaction_native(points, point_weights, test_triangle, test_signs, triangles, areas,
                          normals, samples, weights, source_signs, test_area, k, omega, epsilon, mu):
    library = native_library()
    if library is None or not hasattr(library, "flexible_local_reaction"):
        return None
    inputs = [np.ascontiguousarray(value, dtype=np.float64) for value in
        (points, point_weights, test_triangle, test_signs, triangles, areas, normals, samples, weights, source_signs)]
    count, sources, nodes = len(inputs[0]), len(inputs[4]), inputs[7].shape[1]
    result = np.empty((3, 3, sources, 3), complex)
    pointer = ctypes.POINTER(ctypes.c_double)
    threads = int(os.environ.get("METACLAW_SURFACE_THREADS", "8"))
    if not 1 <= threads <= 64:
        raise ValueError("METACLAW_SURFACE_THREADS must be from 1 to 64")
    error = library.flexible_local_reaction(count, sources, nodes,
        *[value.ctypes.data_as(pointer) for value in inputs], float(test_area), float(np.real(k)), float(np.imag(k)),
        float(omega), float(np.real(epsilon)), float(np.imag(epsilon)), float(mu), threads,
        result.ctypes.data_as(pointer))
    if error:
        raise ValueError("native local reaction requires exclusion or a limiting trace on ideal triangle edges")
    return tuple(result)


def build_native(output: Path, compiler: str = "cl.exe") -> Path:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("surface_quadrature.cpp").resolve()
    destination = output/"surface_quadrature.dll"
    completed = subprocess.run([compiler, "/nologo", "/O2", "/std:c++17", "/EHsc", "/openmp", "/LD",
                    str(source), "/Fe:"+str(destination), "/Fo:"+str(output/"surface_quadrature.obj")],
                   cwd=output, check=False, capture_output=True, text=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if completed.returncode:
        raise RuntimeError("surface native build failed:\n"+completed.stdout+completed.stderr)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compiler", default="cl.exe")
    args = parser.parse_args()
    print(build_native(args.output, args.compiler))
