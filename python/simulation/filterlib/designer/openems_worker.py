#!/usr/bin/env python
"""Independent openEMS two-port FDTD worker for planar RF filter simulation.

Executed by the separate openEMS Python interpreter (CPython 3.13 in the
'openems' conda environment). Only standard library, NumPy, CSXCAD, and
openEMS bindings are used; this module does NOT import filterlib or contracts.
Communication occurs exclusively via JSON job and result files.

Model physics & conventions:
  - FDTD numerical engine: openEMS 0.37.0rc1 (Liebig et al., 2010--2026).
  - Microstrip wave ports: openEMS MSLPort with 3 voltage probes and 2 current
    probes, local propagation constant beta(f) and characteristic impedance Z_ref(f)
    extraction, and transmission-line de-embedding back to the design reference planes.
  - PML / MUR boundaries with air padding above and around the substrate.
  - PEC or thin conducting sheet on top dielectric face at z = h; PEC ground at z = 0.
  - Two sequential excitations (P1 then P2) to observe the full 2x2 scattering
    matrix S(f), including observed reciprocity error max |S21 - S12| and passivity.
  - Energy decay stopping criterion (-50 dB default, 1e-5 energy ratio).
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

C0 = 299792458.0
EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6
LOSSLESS_EXTRACTION_REVISION = "shared-lossless-real/2"
# Per-excitation native wall-clock limit (FIL-027). The default keeps the
# historical fixed 1,200 s; requests may choose another finite value within
# these explicit bounds through settings["excitation_timeout_s"].
DEFAULT_EXCITATION_TIMEOUT_S = 1200.0
MIN_EXCITATION_TIMEOUT_S = 1.0
MAX_EXCITATION_TIMEOUT_S = 28800.0


def validate_excitation_timeout(value=None):
    """Return the admitted per-excitation timeout in seconds.

    ``None`` selects the 1,200 s default. Booleans, strings, non-finite,
    zero, negative and out-of-range values are refused with ValueError.
    """
    if value is None:
        return DEFAULT_EXCITATION_TIMEOUT_S
    if isinstance(value, (bool, str, bytes)):
        raise ValueError("excitation_timeout_s must be a number of seconds")
    try:
        seconds = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("excitation_timeout_s must be a number of seconds") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("excitation_timeout_s must be positive and finite")
    if not MIN_EXCITATION_TIMEOUT_S <= seconds <= MAX_EXCITATION_TIMEOUT_S:
        raise ValueError(
            f"excitation_timeout_s must be between {MIN_EXCITATION_TIMEOUT_S:g} "
            f"and {MAX_EXCITATION_TIMEOUT_S:g} s")
    return seconds


def _job_excitation_timeout(job_data):
    settings = job_data.get("settings") if isinstance(job_data, Mapping) else None
    if not isinstance(settings, Mapping):
        return DEFAULT_EXCITATION_TIMEOUT_S
    return validate_excitation_timeout(settings.get("excitation_timeout_s"))


def validate_explicit_grid(grid, design, settings):
    """Validate an optional fixed-domain grid without importing native bindings.

    Coordinates are SI. The outer eight cells on every face are the PML;
    callers may refine the ordinary interior while retaining those cells and
    the physical calibration launches. This is not a mesh-accuracy certificate.
    """
    if not isinstance(grid, Mapping) or set(grid) != {"lines_m", "launch_pml_extension_m"}:
        raise ValueError("explicit_grid requires only lines_m and launch_pml_extension_m")
    raw = grid["lines_m"]
    if not isinstance(raw, Mapping) or set(raw) != {"x", "y", "z"}:
        raise ValueError("explicit_grid lines_m must contain exactly x, y and z")
    axes = {}
    for axis in ("x", "y", "z"):
        values = raw[axis]
        if not isinstance(values, (list, tuple)) or not 19 <= len(values) <= 20000:
            raise ValueError(f"explicit_grid {axis} requires 19..20000 coordinates")
        try:
            if any(isinstance(value, (bool, str, bytes)) for value in values):
                raise ValueError("non-numeric coordinate")
            lines = [float(value) for value in values]
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"explicit_grid {axis} coordinates must be finite numbers") from exc
        if not all(math.isfinite(value) for value in lines):
            raise ValueError(f"explicit_grid {axis} coordinates must be finite numbers")
        gaps = [b-a for a, b in zip(lines, lines[1:])]
        if any(gap < 5e-6-1e-13 or gap > 2e-3+1e-13 for gap in gaps):
            raise ValueError(f"explicit_grid {axis} spacing must be increasing and within 5um..2mm")
        axes[axis] = lines
    extension = grid["launch_pml_extension_m"]
    try:
        if isinstance(extension, (bool, str, bytes)):
            raise ValueError("non-numeric extension")
        extension = float(extension)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("explicit_grid launch_pml_extension_m must be positive and finite") from exc
    if not math.isfinite(extension) or extension <= 0:
        raise ValueError("explicit_grid launch_pml_extension_m must be positive and finite")
    outline = design["board_outline"]
    bx_min, bx_max = min(point[0] for point in outline), max(point[0] for point in outline)
    by_min, by_max = min(point[1] for point in outline), max(point[1] for point in outline)
    layer = next(layer for layer in design["stackup"] if layer["kind"] == "dielectric")
    height = float(layer["z_top_m"])
    feed = float(settings.get("port_feed_length_m", .015))
    padding = float(settings.get("air_padding_m", .006))
    tol = 1e-10
    x, y, z = (axes[axis] for axis in ("x", "y", "z"))
    expected = ((x[0], bx_min-feed-extension), (x[-1], bx_max+feed+extension))
    if any(abs(actual-target) > tol for actual, target in expected):
        raise ValueError("explicit_grid x bounds must match the fixed calibration launch extent")
    # Smoothing the seed can add lines inside its reserved PML extent. Keep
    # those actual absorber planes; they must stay beyond the useful launch.
    if x[8] > bx_min-feed+tol or x[-9] < bx_max+feed-tol:
        raise ValueError("explicit_grid x PML intrudes into a useful calibration launch")
    if (y[8] > by_min-padding+tol or y[-9] < by_max+padding-tol
            or z[8] > -padding+tol or z[-9] < height+padding-tol):
        raise ValueError("explicit_grid PML intrudes into required ordinary-air clearance")
    anchors = [point[0] for polygon in design["conductors"] for point in polygon["points"]]
    anchors.extend([bx_min, bx_max])
    if any(min(abs(value-anchor) for value in x) > tol for anchor in anchors):
        raise ValueError("explicit_grid x lines must retain every conductor face and board edge")
    if any(min(abs(value-anchor) for value in z) > tol for anchor in (0., height)):
        raise ValueError("explicit_grid z lines must retain ground and dielectric interfaces")
    return {"lines_m": axes, "launch_pml_extension_m": extension}


def _apply_explicit_grid(mesh, grid):
    """Install the admitted SI axes exactly; never call mesh smoothing."""
    for axis in ("x", "y", "z"):
        for value in grid["lines_m"][axis]:
            mesh.AddLine(axis, value*1e3)


def _native_process_creationflags(priority):
    """Apply an explicit priority only to the launched native Windows solver."""
    if priority == "normal":
        return 0
    if priority != "above_normal":
        raise ValueError("process_priority must be normal or above_normal")
    if sys.platform != "win32":
        raise RuntimeError("above_normal process_priority requires Windows")
    return subprocess.ABOVE_NORMAL_PRIORITY_CLASS


@contextmanager
def _serial_native_run(wait_s=DEFAULT_EXCITATION_TIMEOUT_S):
    """Serialize Windows openEMS workers across tests and implementation lanes.

    A named kernel mutex is released by Windows even if its owner crashes.
    Probe-only processes do not acquire it. No shared scratch tree is removed.
    The wait for the mutex uses the job's admitted per-excitation timeout.
    """
    wait_s = validate_excitation_timeout(wait_s)
    if sys.platform != "win32":
        raise RuntimeError("This openEMS worker currently requires Windows")
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateMutexW(None, False, "Local\\MetaClawFilterDesignerOpenEMS")
    if not handle:
        raise OSError(ctypes.get_last_error(), "Cannot create serial openEMS mutex")
    acquired = False
    try:
        result = kernel.WaitForSingleObject(handle, int(math.ceil(wait_s*1000)))
        if result not in (0, 0x80):
            raise RuntimeError(f"Cannot acquire serial openEMS mutex within {wait_s:g} s (wait={result})")
        acquired = True
        yield
    finally:
        if acquired:
            kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)


def _setup_runtime_env(runtime_path: str | Path | None = None) -> Path:
    if runtime_path is None:
        runtime_path = os.environ.get("OPENEMS_INSTALL_PATH")
    if not runtime_path:
        raise ValueError("Explicit openEMS runtime path or OPENEMS_INSTALL_PATH is required")
    rt = Path(runtime_path).resolve()
    if not rt.is_dir() or not (rt / "openEMS.exe").is_file():
        raise ValueError("Configured openEMS runtime directory and executable are required")
    os.environ["CSXCAD_INSTALL_PATH"] = str(rt)
    os.environ["OPENEMS_INSTALL_PATH"] = str(rt)
    if str(rt) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(rt) + os.pathsep + os.environ.get("PATH", "")
    return rt


def _feature_mesh_lines(edges, strips, resolution, cells_per_feature):
    """Keep every metal edge; subdivide strip interiors without moving geometry.

    Exact-edge staircasing is used, not a claimed third-rule mesh. Qualification
    must establish its error. Unlike pruning coordinates, this cannot erase a
    narrow conductor or a shared step edge.
    """
    points = sorted(set(round(float(x), 9) for x in edges))
    out = [points[0]]
    for left, right in zip(points, points[1:]):
        middle = (left + right) / 2
        active = [b-a for a, b in strips if a <= middle <= b]
        target = min([resolution] + [w/cells_per_feature for w in active])
        count = max(1, math.ceil((right-left)/target - 1e-10))
        out.extend(left+(right-left)*k/count for k in range(1, count+1))
    return out


def _thirds_mesh_lines(forced, strips, resolution, cells_per_feature, grade_gap=None):
    """openEMS/Heinrich et al. (IEEE MTT 44, 1996) transverse edge cells.

    Metal occupies one third, exterior two thirds. Edge intervals are protected
    from interior filling and subsequent smoothing (their size is < resolution).
    This treats straight strip edges; x-directed step faces remain exact mesh
    anchors. Ambiguous forced coordinates inside an edge cell reject.
    """
    strips = sorted(set((float(a), float(b)) for a, b in strips))
    edges = sorted(set(x for strip in strips for x in strip))
    coordinates = sorted(set(edges+list(forced)))
    separations = [b-a for a, b in zip(coordinates, coordinates[1:]) if b-a > 1e-8]
    delta = min(resolution/1.5, min(b-a for a, b in strips)/cells_per_feature,
                min(separations, default=resolution)/2)
    if delta < .005:
        raise ValueError("Transverse edges require <5um edge cells; mesh not admitted")
    protected = []
    for a, b in strips:
        for edge, direction in ((a, 1), (b, -1)):
            pair = sorted((edge-direction*2*delta/3, edge+direction*delta/3))
            protected.append(pair)
    for point in forced:
        if any(left+1e-9 < point < right-1e-9 for left, right in protected):
            raise ValueError("Required probe/board mesh coordinate conflicts with a thirds edge cell")
    anchors = list(forced)+[x for pair in protected for x in pair]
    if grade_gap is None:
        filled = _feature_mesh_lines(anchors, strips, resolution, cells_per_feature)
    else:
        anchors = sorted(set(anchors))
        lower = max((x for x in forced if x < edges[0]), default=edges[0])
        upper = min((x for x in forced if x > edges[-1]), default=edges[-1])
        filled = [anchors[0]]
        for left, right in zip(anchors, anchors[1:]):
            if any(abs(left-a) < 1e-8 and abs(right-b) < 1e-8 for a, b in protected):
                filled.append(right)
                continue
            middle = (left+right)/2
            active = [b-a for a, b in strips if a <= middle <= b]
            target = min([resolution]+[width/cells_per_feature for width in active])
            start_res = delta if lower <= left <= upper else target
            stop_res = delta if lower <= right <= upper else target
            gap = grade_gap(left, right, start_res, stop_res, target, 1.3)
            filled.extend(float(x) for x in gap[1:])
    lines = [x for x in filled if not any(left+1e-8 < x < right-1e-8 for left, right in protected)]
    return lines, protected


def _scattering_from_vi(voltage, current, reference):
    """Pozar ch. 4 real-reference power waves, S=B A^-1, exp(+jwt).

    Arrays are [frequency, port, excitation]. Both incident columns are kept:
    an absorbing line's modal impedance need not equal the reporting reference.
    Port currents point into the DUT. Singular/ill-conditioned data reject.
    """
    import numpy as np

    voltage, current = np.asarray(voltage), np.asarray(current)
    a = (voltage + reference*current)/(2*math.sqrt(reference))
    b = (voltage - reference*current)/(2*math.sqrt(reference))
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Nonfinite port voltage/current data")
    if np.any(np.linalg.cond(a) > 1e8):
        raise ValueError("Incident-wave matrix is singular or ill-conditioned")
    return np.linalg.solve(a.transpose(0, 2, 1), b.transpose(0, 2, 1)).transpose(0, 2, 1)


def _translate_reference_planes(voltage, current, beta, impedance, shift_m):
    """Uniform TEM launch translation, Pozar ch. 2, exp(+jwt), SI units.

    V/I are [frequency, port, excitation]; beta and Z are [frequency, port]
    and MUST be shared across excitation columns. Currents point into the DUT.
    Positive real Z and real beta preserve 0.5*Re(V*conj(I)) exactly. Complex Z
    with real beta is a phase-only approximation and is not qualified for loss.
    Valid only for uniform fundamental-mode launches; no S projection is made.
    """
    import numpy as np

    v, i = np.asarray(voltage, complex), np.asarray(current, complex)
    propagation, z = np.asarray(beta), np.asarray(impedance, complex)
    shifts = np.asarray(shift_m, float)
    if v.ndim != 3 or v.shape != i.shape or not v.size:
        raise ValueError("Port V/I must have matching [frequency, port, excitation] axes")
    if propagation.shape != v.shape[:2] or z.shape != v.shape[:2] or shifts.shape != (v.shape[1],):
        raise ValueError("Translation requires one shared beta/Z per frequency and port")
    if np.iscomplexobj(propagation) or not all(np.all(np.isfinite(a)) for a in (v, i, propagation, z, shifts)):
        raise ValueError("Translation requires finite V/I, real beta, impedance and shifts")
    if np.any(propagation < 0) or np.any(z.real <= 0):
        raise ValueError("Translation requires nonnegative beta and positive real modal impedance")
    phase = propagation*shifts[None, :]
    cosine, sine = np.cos(-phase)[:, :, None], np.sin(-phase)[:, :, None]
    return (v*cosine+1j*i*z[:, :, None]*sine,
            i*cosine+1j*v/z[:, :, None]*sine)


def parse_openems_log(text: str) -> dict:
    """Parse openEMS solver stdout into structured numerical diagnostics."""
    out: dict = {
        "dimensions": None,
        "cells": None,
        "pec_edges": None,
        "dt_s": None,
        "excitation_length_ts": None,
        "excitation_length_s": None,
        "timesteps": None,
        "engine_seconds": None,
        "mcells_per_s": None,
        "final_energy_db": None,
        "end_criteria_reached": False,
        "completed_normally": False,
    }
    m = re.search(r"Dimensions\s*:\s*(\d+)x(\d+)x(\d+)\s*=\s*(\d+)\s*Cells", text)
    if m:
        out["dimensions"] = [int(m.group(i)) for i in (1, 2, 3)]
        out["cells"] = int(m.group(4))
    m_size = re.search(r"FDTD simulation size:\s*(\d+)x(\d+)x(\d+)\s*-->\s*([0-9.eE+-]+)\s*FDTD cells", text)
    if m_size:
        out["dimensions"] = [int(m_size.group(i)) for i in (1, 2, 3)]
        out["cells"] = math.prod(out["dimensions"])
    m = re.search(
        r"Number of PEC edges\s*:\s*(\d+)\s*in x direction\s*:\s*(\d+)\s*in y direction\s*:\s*(\d+)\s*in z direction\s*:\s*(\d+)",
        text,
    )
    if m:
        out["pec_edges"] = {
            "total": int(m.group(1)),
            "x": int(m.group(2)),
            "y": int(m.group(3)),
            "z": int(m.group(4)),
        }
    m = re.search(r"(?:Timestep \(s\)\s*:\s*|FDTD timestep is:\s*)([0-9.eE+-]+)", text)
    if m:
        out["dt_s"] = float(m.group(1))
    m = re.search(r"Excitation signal length is:\s*(\d+)\s*timesteps\s*\(([0-9.eE+-]+)s\)", text)
    if m:
        out["excitation_length_ts"] = int(m.group(1))
        out["excitation_length_s"] = float(m.group(2))
    m = re.search(
        r"Time for (\d+) iterations with ([0-9.]+) cells\s*:\s*([0-9.]+)\s*sec", text
    )
    if m:
        out["timesteps"] = int(m.group(1))
        if out["cells"] is None:
            out["cells"] = int(float(m.group(2)))
        out["engine_seconds"] = float(m.group(3))
        out["completed_normally"] = True
    m = re.search(r"Speed:\s*([0-9.]+)\s*MCells/s", text)
    if m:
        out["mcells_per_s"] = float(m.group(1))
    energies = re.findall(r"Energy:\s*~([0-9.eE+-]+)\s*\(([- 0-9.]+)dB\)", text)
    if energies:
        try:
            out["final_energy_db"] = float(energies[-1][1].replace(" ", ""))
        except ValueError:
            pass
    m_max = re.search(r"Max\. number of timesteps:\s*(\d+)", text)
    m_done = re.search(r"Time for (\d+) iterations", text)
    if m_done and m_max:
        out["end_criteria_reached"] = int(m_done.group(1)) < int(m_max.group(1))
    return out


def run_solve(job_data: dict) -> dict:
    """Execute openEMS simulation runs for the specified design and settings."""
    # Refuse an invalid per-excitation timeout before touching the runtime.
    excitation_timeout_s = _job_excitation_timeout(job_data)
    rt = _setup_runtime_env(job_data.get("runtime_path"))

    import numpy as np
    from CSXCAD import ContinuousStructure
    from CSXCAD.SmoothMeshLines import SmoothRange
    from openEMS import openEMS

    design = job_data["design"]
    settings = job_data["settings"]
    explicit_grid = None
    if "explicit_grid" in job_data:
        explicit_grid = validate_explicit_grid(job_data["explicit_grid"], design, settings)
    run_dir = Path(job_data["run_dir"]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # Unit in mm for CSXCAD grid to keep float coordinates clean
    UNIT_MM = 1e-3  # 1 mm
    m_to_mm = 1e3

    # Stackup and substrate properties
    stackup = design.get("stackup", [])
    sub_layer = next((L for L in stackup if L.get("kind") == "dielectric"), None)
    if sub_layer is None:
        raise ValueError("Design stackup has no dielectric substrate layer")

    h_m = float(sub_layer["z_top_m"]) - float(sub_layer["z_bottom_m"])
    h_mm = h_m * m_to_mm
    eps_r = float(sub_layer.get("eps_r", 3.66))
    tan_d = float(sub_layer.get("tan_delta", 0.0037))
    conductivity_s_per_m = design.get("conductivity_s_per_m")
    copper_t_m = float(design.get("copper_thickness_m", 35e-6))
    use_pec = bool(settings.get("use_pec", False) or conductivity_s_per_m is None)

    # Frequency grid
    freqs_hz = np.asarray(settings["frequencies_hz"], dtype=float)
    f_max = float(freqs_hz[-1])
    # Frequency excitation: broadband Gaussian covering DC to f_max
    # Standard openEMS rule: center = f_max / 2, bandwidth = f_max / 2
    f0 = f_max / 2.0
    fc = f_max / 2.0

    # Dielectric conductivity matched at center frequency
    kappa = 0.0
    if tan_d > 0 and not settings.get("lossless", False):
        kappa = 2.0 * math.pi * f0 * EPS0 * eps_r * tan_d

    # Board outline in mm
    board_outline_m = design.get("board_outline", [])
    if not board_outline_m:
        raise ValueError("Design has an empty board_outline")
    xs_b = [p[0] * m_to_mm for p in board_outline_m]
    ys_b = [p[1] * m_to_mm for p in board_outline_m]
    bx_min, bx_max = min(xs_b), max(xs_b)
    by_min, by_max = min(ys_b), max(ys_b)

    # Ports
    ports = design.get("ports", [])
    if len(ports) != 2:
        raise ValueError(f"openEMS 2-port crosscheck requires exactly 2 ports; got {len(ports)}")

    p1_cfg = ports[0]
    p2_cfg = ports[1]
    p1_xy = [p1_cfg["reference_plane_xy_m"][0] * m_to_mm, p1_cfg["reference_plane_xy_m"][1] * m_to_mm]
    p2_xy = [p2_cfg["reference_plane_xy_m"][0] * m_to_mm, p2_cfg["reference_plane_xy_m"][1] * m_to_mm]
    p1_n = list(p1_cfg["normal"])
    p2_n = list(p2_cfg["normal"])
    w1_mm = float(p1_cfg["trace_width_m"]) * m_to_mm
    w2_mm = float(p2_cfg["trace_width_m"]) * m_to_mm

    # Port feed line extension length
    feed_len_m = float(settings.get("port_feed_length_m", 15e-3))
    feed_len_mm = feed_len_m * m_to_mm
    meas_shift_mm = 2.0 * feed_len_mm / 3.0
    feed_shift_mm = feed_len_mm / 3.0

    # Bounding domain including feed extensions and air padding
    air_pad_m = float(settings.get("air_padding_m", 6e-3))
    air_pad_mm = air_pad_m * m_to_mm

    # Calculate overall substrate & ground bounding box
    sub_x_min = min(bx_min, p1_xy[0] - feed_len_mm if p1_n[0] > 0 else bx_min, p2_xy[0] - feed_len_mm if p2_n[0] > 0 else bx_min)
    sub_x_max = max(bx_max, p1_xy[0] + feed_len_mm if p1_n[0] < 0 else bx_max, p2_xy[0] + feed_len_mm if p2_n[0] < 0 else bx_max)
    sub_y_min = min(by_min, p1_xy[1] - feed_len_mm if p1_n[1] > 0 else by_min, p2_xy[1] - feed_len_mm if p2_n[1] > 0 else by_min)
    sub_y_max = max(by_max, p1_xy[1] + feed_len_mm if p1_n[1] < 0 else by_max, p2_xy[1] + feed_len_mm if p2_n[1] < 0 else by_max)

    # Settings and tolerances
    nr_ts = int(settings.get("max_timesteps", 30000))
    end_crit = float(settings.get("end_criteria", 1e-5))
    threads = int(settings.get("threads", 8))
    process_priority = settings.get("process_priority", "normal")
    creation_flags = _native_process_creationflags(process_priority)
    cell_size_m = settings.get("cell_size_m")
    if cell_size_m is not None:
        if isinstance(cell_size_m, (list, tuple)):
            res_mm = float(cell_size_m[0]) * m_to_mm
        else:
            res_mm = float(cell_size_m) * m_to_mm
    else:
        lambda_g_min_mm = (C0 / f_max / math.sqrt(eps_r)) * 1e3
        res_mm = min(lambda_g_min_mm / 20.0, min(w1_mm, w2_mm) / 3.0, 0.5)

    res_mm = min(res_mm, C0/f_max/math.sqrt(eps_r)*1e3/float(settings.get("cells_per_wavelength", 20)))
    if not 0.05 <= res_mm <= 2.0:
        raise ValueError("Required mesh resolution is outside the supported 0.05..2 mm range")
    # Reserve eight EXTRA cells for each PML beyond the requested air gap.
    # Uniform launches alone intentionally continue into the x-face absorbers.
    pml_mm = explicit_grid["launch_pml_extension_m"]*m_to_mm if explicit_grid is not None else 8*res_mm
    feed_len_mm += pml_mm
    meas_shift_mm += pml_mm
    feed_shift_mm += pml_mm
    sub_x_min -= pml_mm
    sub_x_max += pml_mm
    model_metadata = {}

    def build_openems_model(excite_port_idx: int) -> tuple[openEMS, list]:
        fdtd = openEMS(NrTS=nr_ts, EndCriteria=end_crit)
        fdtd.SetGaussExcite(f0, fc)
        fdtd.SetBoundaryCond(["PML_8"]*6)

        csx = ContinuousStructure()
        fdtd.SetCSX(csx)
        mesh = csx.GetGrid()
        mesh.SetDeltaUnit(UNIT_MM)

        if explicit_grid is not None:
            _apply_explicit_grid(mesh, explicit_grid)
            protected = []
            actual_z = mesh.GetLines("z")
            local_z_mm = float(np.min(np.diff(actual_z)))
            nz_sub = int(sum(0 <= value < h_mm-1e-8 for value in actual_z))
            for axis in ("x", "y", "z"):
                expected = np.asarray(explicit_grid["lines_m"][axis])*m_to_mm
                actual = np.asarray(mesh.GetLines(axis))
                if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-8, rtol=0):
                    raise ValueError("Native grid changed an explicit axis")
        else:
            # X lines
            x_mesh_pts = [sub_x_min, sub_x_max, bx_min, bx_max, p1_xy[0], p2_xy[0]]
            for poly in design.get("conductors", []):
                for pt in poly.get("points", []):
                    x_mesh_pts.append(pt[0] * m_to_mm)
            x_mesh_pts.extend(sub_x_min + k*res_mm for k in range(9))
            x_mesh_pts.extend(sub_x_max - k*res_mm for k in range(9))
            x_mesh_pts = sorted(set(round(float(x), 9) for x in x_mesh_pts))
            for x in x_mesh_pts:
                mesh.AddLine("x", float(x))
            mesh.SmoothMeshLines("x", res_mm, 1.3)

            # Y lines
            y_mesh_pts = [sub_y_min, sub_y_max, by_min, by_max]
            strips = []
            for poly in design.get("conductors", []):
                ys = [pt[1]*m_to_mm for pt in poly.get("points", [])]
                strips.append((min(ys), max(ys)))
                for pt in poly.get("points", []):
                    y_mesh_pts.append(pt[1] * m_to_mm)
            # Port trace edges
            for py, w in ((p1_xy[1], w1_mm), (p2_xy[1], w2_mm)):
                y_mesh_pts.extend([py - w / 2.0, py + w / 2.0, py])
                strips.append((py-w/2, py+w/2))
            y_mesh_pts.extend(sub_y_min-air_pad_mm-k*res_mm for k in range(9))
            y_mesh_pts.extend(sub_y_max+air_pad_mm+k*res_mm for k in range(9))
            protected = []
            if settings.get("edge_mesh", "thirds") == "thirds":
                metal_edges = {round(x, 9) for strip in strips for x in strip}
                forced = [x for x in y_mesh_pts if round(x, 9) not in metal_edges]
                y_mesh_pts, protected = _thirds_mesh_lines(forced, strips, res_mm, int(settings.get("cells_per_feature", 3)), grade_gap=SmoothRange)
            else:
                y_mesh_pts = _feature_mesh_lines(y_mesh_pts, strips, res_mm, int(settings.get("cells_per_feature", 3)))
            for y in y_mesh_pts:
                mesh.AddLine("y", float(y))
            mesh.SmoothMeshLines("y", res_mm, 1.3)
            if any(left+1e-8 < point < right-1e-8 for point in mesh.GetLines("y") for left, right in protected):
                raise ValueError("Smoothing subdivided a protected thirds edge cell")

            # Z lines: substrate 4-8 lines; air padding 3-5 lines
            local_z_mm = min(h_mm/6, min(b-a for a, b in strips)/int(settings.get("cells_per_feature", 3)))
            nz_sub = max(6, int(math.ceil(h_mm/local_z_mm)))
            z_sub = np.linspace(0.0, h_mm, nz_sub + 1)
            z_air = [-air_pad_mm-k*res_mm for k in range(9)]
            z_air += [h_mm+air_pad_mm+k*res_mm for k in range(9)]
            z_air += [-local_z_mm, h_mm+local_z_mm]
            for z in np.concatenate([z_sub, z_air]):
                mesh.AddLine("z", float(z))
            mesh.SmoothMeshLines("z", res_mm, 1.3)

        # Substrate dielectric
        sub = csx.AddMaterial("substrate_diel", epsilon=eps_r, kappa=kappa)
        sub.AddBox([sub_x_min, sub_y_min, 0.0], [sub_x_max, sub_y_max, h_mm], priority=1)

        ground = csx.AddMetal("finite_ground_pec")
        ground.AddBox([sub_x_min, sub_y_min, 0.0], [sub_x_max, sub_y_max, 0.0], priority=10)
        # The substrate and ground extend only beneath the calibration launches.
        model_metadata["mesh_lines_mm"] = {axis: mesh.GetLines(axis).tolist() for axis in ("x", "y", "z")}
        model_metadata["mesh_quality"] = {}
        for axis in ("x", "y", "z"):
            gaps = np.diff(mesh.GetLines(axis))
            model_metadata["mesh_quality"][axis] = {
                "minimum_spacing_mm": float(np.min(gaps)),
                "maximum_adjacent_ratio": float(np.max(np.maximum(gaps[1:]/gaps[:-1], gaps[:-1]/gaps[1:]))),
            }
        y_lines, z_lines = mesh.GetLines("y"), mesh.GetLines("z")
        if y_lines[8] > sub_y_min-air_pad_mm+1e-7 or y_lines[-9] < sub_y_max+air_pad_mm-1e-7 or z_lines[8] > -air_pad_mm+1e-7 or z_lines[-9] < h_mm+air_pad_mm-1e-7:
            raise ValueError("PML intrudes into required ordinary-air clearance")
        model_metadata["pml_inner_bounds_mm"] = {axis: [float(mesh.GetLines(axis)[8]), float(mesh.GetLines(axis)[-9])] for axis in ("x", "y", "z")}
        model_metadata["substrate_bounds_mm"] = [sub_x_min, sub_x_max, sub_y_min, sub_y_max, 0, h_mm]
        model_metadata["ground_model"] = "finite PEC sheet at z=0, board outline plus uniform launch extensions"
        model_metadata["air_clearance_m"] = air_pad_m
        model_metadata["pml_cells_per_face"] = 8
        model_metadata["edge_mesh"] = "explicit" if explicit_grid is not None else settings.get("edge_mesh", "thirds")
        model_metadata["protected_y_cells_mm"] = protected
        model_metadata["process_priority"] = process_priority
        model_metadata["local_z_target_mm"] = local_z_mm
        model_metadata["substrate_cells_z"] = nz_sub
        model_metadata["transverse_grading"] = ("Explicit fixed-domain axes; no smoothing or third-rule claim"
                                                  if explicit_grid is not None else
                                                  "SmoothRange complement gaps; protected thirds cells; ratio target1.3")
        if explicit_grid is not None:
            model_metadata["explicit_grid"] = True
            model_metadata["launch_pml_extension_m"] = explicit_grid["launch_pml_extension_m"]

        # Copper property (PEC sheet or conducting sheet)
        if use_pec:
            copper = csx.AddMetal("copper_metal")
        else:
            copper = csx.AddConductingSheet(
                "copper_sheet",
                conductivity=float(conductivity_s_per_m),
                thickness=copper_t_m,
            )

        # Draw conductor polygons
        for poly in design.get("conductors", []):
            pts = poly.get("points", [])
            if len(pts) < 3:
                continue
            pts_mm = np.array([[p[0] * m_to_mm, p[1] * m_to_mm] for p in pts])
            # Check if axis-aligned box
            xs = pts_mm[:, 0]
            ys = pts_mm[:, 1]
            if len(pts) == 4 and (
                (xs[0] == xs[1] and xs[2] == xs[3] and ys[1] == ys[2] and ys[3] == ys[0])
                or (ys[0] == ys[1] and ys[2] == ys[3] and xs[1] == xs[2] and xs[3] == xs[0])
            ):
                copper.AddBox([float(min(xs)), float(min(ys)), h_mm], [float(max(xs)), float(max(ys)), h_mm], priority=10)
            else:
                copper.AddPolygon(pts_mm.T, "z", h_mm, priority=10)

        # Port 1 setup
        excite1 = -1 if excite_port_idx == 1 else 0
        if p1_n[0] > 0:  # Propagation in +x towards p1_xy
            p1_start = [p1_xy[0] - feed_len_mm, p1_xy[1] - w1_mm / 2.0, h_mm]
            p1_stop = [p1_xy[0], p1_xy[1] + w1_mm / 2.0, 0.0]
            p1_prop = "x"
        elif p1_n[0] < 0:  # Propagation in -x towards p1_xy
            p1_start = [p1_xy[0] + feed_len_mm, p1_xy[1] - w1_mm / 2.0, h_mm]
            p1_stop = [p1_xy[0], p1_xy[1] + w1_mm / 2.0, 0.0]
            p1_prop = "x"
        elif p1_n[1] > 0:
            p1_start = [p1_xy[0] - w1_mm / 2.0, p1_xy[1] - feed_len_mm, h_mm]
            p1_stop = [p1_xy[0] + w1_mm / 2.0, p1_xy[1], 0.0]
            p1_prop = "y"
        else:
            p1_start = [p1_xy[0] - w1_mm / 2.0, p1_xy[1] + feed_len_mm, h_mm]
            p1_stop = [p1_xy[0] + w1_mm / 2.0, p1_xy[1], 0.0]
            p1_prop = "y"

        msl1 = fdtd.AddMSLPort(
            1,
            copper,
            p1_start,
            p1_stop,
            p1_prop,
            "z",
            excite=excite1,
            FeedShift=feed_shift_mm,
            MeasPlaneShift=meas_shift_mm,
            priority=10,
        )

        # Port 2 setup
        excite2 = -1 if excite_port_idx == 2 else 0
        if p2_n[0] > 0:
            p2_start = [p2_xy[0] - feed_len_mm, p2_xy[1] - w2_mm / 2.0, h_mm]
            p2_stop = [p2_xy[0], p2_xy[1] + w2_mm / 2.0, 0.0]
            p2_prop = "x"
        elif p2_n[0] < 0:
            p2_start = [p2_xy[0] + feed_len_mm, p2_xy[1] - w2_mm / 2.0, h_mm]
            p2_stop = [p2_xy[0], p2_xy[1] + w2_mm / 2.0, 0.0]
            p2_prop = "x"
        elif p2_n[1] > 0:
            p2_start = [p2_xy[0] - w2_mm / 2.0, p2_xy[1] - feed_len_mm, h_mm]
            p2_stop = [p2_xy[0] + w2_mm / 2.0, p2_xy[1], 0.0]
            p2_prop = "y"
        else:
            p2_start = [p2_xy[0] - w2_mm / 2.0, p2_xy[1] + feed_len_mm, h_mm]
            p2_stop = [p2_xy[0] + w2_mm / 2.0, p2_xy[1], 0.0]
            p2_prop = "y"

        msl2 = fdtd.AddMSLPort(
            2,
            copper,
            p2_start,
            p2_stop,
            p2_prop,
            "z",
            excite=excite2,
            FeedShift=feed_shift_mm,
            MeasPlaneShift=meas_shift_mm,
            priority=10,
        )

        # Expand excitation box in propagation direction by 1 um to prevent 7-digit XML rounding miss
        for msl, prop_axis in ((msl1, p1_prop), (msl2, p2_prop)):
            axis_idx = 0 if prop_axis == "x" else 1
            for prop in msl.port_props:
                if "excite" in prop.GetName():
                    for prim in prop.GetAllPrimitives():
                        st = list(prim.GetStart())
                        sp = list(prim.GetStop())
                        st[axis_idx] -= 1e-3
                        sp[axis_idx] += 1e-3
                        prim.SetStart(st)
                        prim.SetStop(sp)

        model_metadata["ports"] = [{"start_mm": msl.start.tolist(), "stop_mm": msl.stop.tolist(),
                                    "measurement_shift_mm": float(msl.measplane_shift),
                                    "reference_shift_mm": feed_len_mm,
                                    "voltage_probe_steps_mm": msl.U_delta.tolist()}
                                   for msl in (msl1, msl2)]
        return fdtd, [msl1, msl2]

    exe = rt / "openEMS.exe"
    if not exe.exists():
        raise RuntimeError(f"openEMS executable not found at {exe}")

    t_start = time.time()
    timings = {}

    # Run 1: Excite Port 1
    t0 = time.time()
    fdtd1, ports1 = build_openems_model(1)
    dir_p1 = run_dir / "sim_p1"
    dir_p1.mkdir(parents=True, exist_ok=True)
    xml_p1 = dir_p1 / "model.xml"
    fdtd1.Write2XML(str(xml_p1))
    timings["compile_p1"] = time.time() - t0

    t0 = time.time()
    cmd1 = [str(exe), str(xml_p1), "--engine=multithreaded", f"--numThreads={threads}"]
    log_file1 = dir_p1 / "openems.log"
    with open(log_file1, "w", encoding="utf-8") as fh:
        subprocess.run(cmd1, cwd=str(dir_p1), stdout=fh, stderr=subprocess.STDOUT, check=True, timeout=excitation_timeout_s, creationflags=creation_flags)
    timings["solve_p1"] = time.time() - t0
    log_text1 = log_file1.read_text(encoding="utf-8", errors="replace")
    diag_p1 = parse_openems_log(log_text1)

    t0 = time.time()
    for port in ports1:
        port.ReadUIData(str(dir_p1), freqs_hz)
    timings["post_p1"] = time.time() - t0

    # Run 2: Excite Port 2
    t0 = time.time()
    fdtd2, ports2 = build_openems_model(2)
    dir_p2 = run_dir / "sim_p2"
    dir_p2.mkdir(parents=True, exist_ok=True)
    xml_p2 = dir_p2 / "model.xml"
    fdtd2.Write2XML(str(xml_p2))
    timings["compile_p2"] = time.time() - t0

    t0 = time.time()
    cmd2 = [str(exe), str(xml_p2), "--engine=multithreaded", f"--numThreads={threads}"]
    log_file2 = dir_p2 / "openems.log"
    with open(log_file2, "w", encoding="utf-8") as fh:
        subprocess.run(cmd2, cwd=str(dir_p2), stdout=fh, stderr=subprocess.STDOUT, check=True, timeout=excitation_timeout_s, creationflags=creation_flags)
    timings["solve_p2"] = time.time() - t0
    log_text2 = log_file2.read_text(encoding="utf-8", errors="replace")
    diag_p2 = parse_openems_log(log_text2)

    t0 = time.time()
    for port in ports2:
        port.ReadUIData(str(dir_p2), freqs_hz)

    # Assemble 2x2 complex S-matrix: [N_freq, 2, 2]
    n_f = len(freqs_hz)
    reference = float(p1_cfg["z0_ohm"])
    voltage = np.stack([np.stack([p.uf_tot for p in run], axis=1) for run in (ports1, ports2)], axis=2)
    current = np.stack([np.stack([p.if_tot for p in run], axis=1) for run in (ports1, ports2)], axis=2)
    calibrations = (ports1[0], ports2[1])
    modal_beta = np.stack([p.beta for p in calibrations], axis=1)
    modal_z = np.stack([p.Z_ref for p in calibrations], axis=1)
    ideal_launch = use_pec and kappa == 0
    extraction_revision = LOSSLESS_EXTRACTION_REVISION if ideal_launch else "shared-complex-phase-unqualified/2"
    shifts_m = np.asarray([(feed_len_mm-p.measplane_shift)*UNIT_MM for p in calibrations])
    translated = _translate_reference_planes(voltage, current, np.real(modal_beta),
                                              np.real(modal_z) if ideal_launch else modal_z, shifts_m)
    s_matrix = _scattering_from_vi(*translated, reference)
    model_metadata["modal_impedance_ohm"] = [[[float(z.real), float(z.imag)] for z in p.Z_ref] for p in calibrations]
    model_metadata["modal_beta_per_m"] = [[[float(z.real), float(z.imag)] for z in p.beta] for p in calibrations]
    model_metadata["modal_calibration_source"] = ["P1 from P1-driven run", "P2 from P2-driven run"]
    model_metadata["extraction_revision"] = extraction_revision
    timings["post_p2"] = time.time() - t0
    timings["total_wall_s"] = time.time() - t_start
    s11, s12 = s_matrix[:, 0, 0], s_matrix[:, 0, 1]
    s21, s22 = s_matrix[:, 1, 0], s_matrix[:, 1, 1]

    # Reciprocity error: max |S21 - S12|
    reciprocity_err = float(np.max(np.abs(s21 - s12)))

    # Passivity: max singular value across frequencies
    svds = []
    for k in range(n_f):
        mat = s_matrix[k]
        if np.all(np.isfinite(mat)):
            try:
                s_val = float(np.linalg.svd(mat, compute_uv=False)[0])
                svds.append(s_val)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Cannot calculate S-matrix passivity") from exc
        else:
            raise ValueError("Nonfinite S-matrix")
    max_svd = float(np.max(svds))

    # Complex S serialisation: nested [re, im] pairs
    packed_s = [
        [
            [[float(s_matrix[f, r, c].real), float(s_matrix[f, r, c].imag)] for c in range(2)]
            for r in range(2)
        ]
        for f in range(n_f)
    ]

    warnings = [
        "Port model: openEMS MSLPort with 3 voltage probes and 2 current probes; TEM modal de-embedding.",
        "One excited-run modal operator per port is shared across both drive columns before S=B A^-1; no passivity projection.",
        f"Finite PEC ground; substrate and ground extended under calibration launches only. Transverse edge mesh: {model_metadata['edge_mesh']}.",
        "Constant dielectric conductivity matches tan(delta) only at Gaussian center; lossless=True disables dielectric loss only.",
    ]
    if use_pec:
        warnings.append("PEC idealisation: top conductors modelled as zero-thickness PEC sheet; physical conductor loss not evaluated.")
    if ideal_launch:
        warnings.append("Lossless TEM launch translation uses real beta and real modal Z to preserve real power; remaining numerical/radiation residuals are retained.")
    else:
        warnings.append("UNQUALIFIED lossy extraction: phase-only shared complex-Z translation does not establish power-preserving or fully complex-gamma de-embedding; physical insertion loss is not qualified.")

    result = {
        "engine": "openEMS 0.37.0rc1",
        "engine_version": "0.37.0rc1",
        "fidelity": "external_openems",
        "status": "completed" if ideal_launch else "unqualified",
        "extraction_revision": extraction_revision,
        "frequencies_hz": freqs_hz.tolist(),
        "s_matrix": packed_s,
        "reference_impedance_ohm": reference,
        "runtime_s": timings,
        "reciprocity_observed": reciprocity_err,
        "passivity_max_singular_value": max_svd,
        "convergence": {
            "extraction_revision": extraction_revision,
            "end_criteria_reached": bool(diag_p1["end_criteria_reached"] and diag_p2["end_criteria_reached"]),
            "final_energy_db_p1": diag_p1["final_energy_db"],
            "final_energy_db_p2": diag_p2["final_energy_db"],
            "timesteps_p1": diag_p1["timesteps"],
            "timesteps_p2": diag_p2["timesteps"],
            "mesh_cells": diag_p1["cells"],
            "mesh_dimensions": diag_p1["dimensions"],
            "pec_edges": diag_p1["pec_edges"],
            "mcells_per_s": diag_p1["mcells_per_s"],
            "power_deficit": (1-np.sum(np.abs(s_matrix)**2, axis=1)).tolist(),
            "model": model_metadata,
        },
        "warnings": warnings,
        "artifacts": {
            "run_dir": str(run_dir),
            "log_p1": str(log_file1),
            "log_p2": str(log_file2),
            "xml_p1": str(xml_p1),
            "xml_p2": str(xml_p2),
        },
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="openEMS independent 2-port FDTD worker")
    parser.add_argument("--job", help="Path to input job JSON file")
    parser.add_argument("--output", help="Path to output result JSON file")
    parser.add_argument("--probe", action="store_true", help="Probe availability only and exit")
    args = parser.parse_args()

    if args.probe:
        try:
            rt = _setup_runtime_env()
            import CSXCAD  # noqa: F401
            import openEMS  # noqa: F401
            v = getattr(openEMS, "__version__", "0.37.0rc1")
            print(json.dumps({"available": True, "version": v, "runtime": str(rt)}))
            return 0
        except Exception as exc:
            print(json.dumps({"available": False, "error": f"{type(exc).__name__}: {exc}"}))
            return 1

    job_path = Path(args.job).resolve()
    out_path = Path(args.output).resolve()
    if not job_path.exists():
        sys.stderr.write(f"Job file not found: {job_path}\n")
        return 2

    job_data = json.loads(job_path.read_text(encoding="utf-8"))
    try:
        with _serial_native_run(_job_excitation_timeout(job_data)):
            res = run_solve(job_data)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:
        err_res = {
            "status": "failed",
            "fidelity": "external_openems",
            "error": f"{type(exc).__name__}: {exc}",
        }
        out_path.write_text(json.dumps(err_res, indent=2), encoding="utf-8")
        sys.stderr.write(f"openEMS worker error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
