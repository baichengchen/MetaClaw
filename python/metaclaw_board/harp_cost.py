"""Cheap mesh and propagation-cost estimate for HARP's board-artwork route.

The mesh mirrors ``layout_em/board.rs::compile`` and ``layout_em/board_mesh.rs::axis``
of the pinned worker (rule ``per-interval-graded/1``), operation for operation, so
that its cell counts, cell sizes and time steps equal what the worker builds. This
does not replace the native compiler's geometry or source-admission checks.
"""
from __future__ import annotations

import math
import os
import sys

# Limits of metahz.layout-em-input/2 in layout_em/{board,board_mesh,solve}.rs and
# two_port/request.rs of the pinned worker (work/harp-bin/20261111-2012).
MAX_AXIS_CELLS = 1024          # per axis including air and PML, and per refined interval
MAX_CELLS = 32_000_000         # per mesh level (it was 8,000,000 before 2026-11-11 20:12)
MAX_WALL_S = 28800.0
MAX_MEMORY_MB = 65536          # it was 8192
MAX_THREADS = 56               # it was 16
# board.rs admits 1..41 frequencies but emits one scene target per frequency, and
# scene/parse.rs admits 1..32 targets; 33..41 frequencies are refused at native admission.
MAX_SCENE_TARGETS = 32
TOLERANCE_MM = 1e-9            # native coverage, deduplication and snapping tolerance
NEIGHBOR_RATIO = 1.5           # board_mesh.rs: largest interior neighbour cell ratio
ROUND_OFF = 32 * sys.float_info.epsilon
MESH_RULE = "per-interval-graded/1"
# Measured 16-thread throughput (two native runs, see docs/HARP_BRIDGE.md). It is the
# unit of the caller's ``cell_steps_per_s_at_16_threads`` setting and of the reported
# ``cell_steps_per_second`` (scaled linearly by threads, as before). It is no longer the
# CPU wall-time rate (HARP-042). Custom values scale the scalar fallback below.
CELL_STEPS_PER_S_AT_16_THREADS = 2.8e7
# Scalar fallback for CPU wall time, measured on the 112-CPU, two-group Windows 10
# workstation on 2026-11-14 while other sessions shared it:
#   CUDA-1 fx_line   80,572,177,032 cell-steps, parallel_runs 1, 16 threads: 4,494 s wall,
#                    1.80e7 cell-steps/s (per level 1.74e7, 1.71e7, 1.89e7). One run alone.
#   RS-5 NetC33_1   687,907,104,864 cell-steps, six 16-thread runs at once (parallel_runs
#                    resolved 112 // 16 = 7), all in processor group 0 (pre-PG-1 worker):
#                    run walls 6,423/6,449 (base), 30,669/30,702 (half step), 33,312/33,325 s.
# Model: one run alone with t threads on c free physical cores proceeds at t x r, with
# r = 1.80e7 / 16 per thread (the fx_line rate). Concurrent runs share their processor
# group's capacity S(T) thread-equivalents, T being the solver threads placed in the group:
#   S(T) = T                      while T <= c (the group's physical cores)
#   S(T) = c x (c / T) ** 0.5     beyond: SMT siblings share a core's load/store and FP
#                                 ports, so they add no stencil throughput, and the
#                                 barrier after every half-step waits for the slowest
#                                 descheduled thread of the run.
# Fitted to RS-5's six run walls with c fixed at the group's 28 physical cores, the
# exponent is 0.50 and every run end lands within 1.5 % (a processor-sharing replay of the
# worker's queue). Memory bandwidth is not a separate term: the solver's resident state
# (0.27 GB for 703,080 cells, about 384 bytes per cell) streamed once per step at the
# measured 2.06e7 aggregate is about 8 GB/s, an order below one NUMA node's DRAM
# bandwidth, so the measured contention is processor time, not bandwidth. Both jobs are
# the calibration itself, on a shared host. The quiet-host defaults below use separate
# scattering, capture and job-overhead terms for the placements measured in HARP-042.
CPU_JOB_CELL_STEPS_PER_S_AT_16_THREADS = 1.8e7
CPU_OVERSUBSCRIPTION_EXPONENT = 0.5
# Windows places at most 64 logical processors in one group and balances the groups.
WINDOWS_GROUP_LIMIT = 64
# Windows builds from 20348 on (Server 2022, Windows 11) let a process's threads span all
# processor groups by default; before them a process stays in one group unless the
# program places its threads (HARP-043's PG-1 placement in the layout worker binary).
SPANNING_WINDOWS_BUILD = 20348
# Reference FP64 rate of one CUDA context: measured on the RTX 5090 at 3,128,000 Cartesian
# cells with an earlier worker. It is the unit of the caller's ``cell_steps_per_s_cuda``
# setting and it alone bounds the 64-step fence below, so the calibration that follows
# never loosens that admission. It is no longer the wall-time rate.
CELL_STEPS_PER_S_CUDA = 1.46e8
# CUDA wall-time calibration (HARP-040). With the reference rate alone the planner said
# 29.7 min for a job that took 5.7 to 8.1 min and 78.5 min for one that took 16.9 min.
# Completed layout jobs on the idle RTX 5090 host, 2026-11-13 (demo 4 report), whole-job
# host time less the capture run, over the cell-steps of the six S-parameter runs:
#   NetC35_1  260,383,430,304 cell-steps  340.6 s - 13.5 s capture -> 7.96e8 cell-steps/s
#   NetC35_1  same request from the page  483.6 s - 15.3 s capture -> 5.56e8 (Chrome recording)
#   NetC33_1  687,907,104,864 cell-steps  1011.7 s - 40.8 s capture -> 7.09e8
# The geometric mean is 6.8e8; 6.9e8 puts all three within a factor 1.24 (the tests hold
# 1.5). It is a whole-job rate: worker start, mesh compilation, kernel load and the
# concurrent contexts of one job are inside it. A line through the two sizes has a negative
# intercept, so no separate fixed start-up term is supported by these runs. Two job sizes
# only (2.6e11 and 6.9e11 cell-steps): outside them, and on a loaded host (the same
# NetC33_1 job took 44.6 and 49.0 min beside other sessions' solvers), it is an
# extrapolation and never a deadline.
CUDA_JOB_CELL_STEPS_PER_S = 6.9e8
# The optional field-capture run is one more native run on one mesh level. Measured on the
# same jobs: 11,793 steps x 1,370,736 cells in 13.5 s and 17,158 steps x 2,838,980 cells in
# 40.8 s, both 1.19e9 cell-steps/s (8.1e8 on the loaded host).
CUDA_CAPTURE_CELL_STEPS_PER_S = 1.19e9
# The native names of the capture block's mesh levels; without one the worker captures on
# the half-step mesh.
CAPTURE_MESH_LEVELS = {"base": "base", "half_step": "fine", "boundary": "boundary"}
CUDA_CONTEXT_RESERVE_BYTES = 1024**3
CUDA_CHUNK_STEPS = 64
CUDA_FENCE_DEADLINE_S = 60.0
# The released FP64 kernel image (rust/metaclaw-cuda-driver/assets/harp_fp64_sm86.ptx,
# `.target sm_86`) loads only on a device of this compute capability or above.
CUDA_KERNEL_TARGET = (8, 6)    # (major, minor), compared as integers: 8.10 is above 8.6
C = 299792458.0
BOARD_INPUT_SCHEMA = "metahz.layout-em-input/2"
STACK_INPUT_SCHEMA = "metahz.layout-em-input/4"


def _number(value, name, low, high):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError(f"HARP {name} must be finite and in [{low}, {high}]")
    return float(value)


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"HARP {name} must be an integer in [{low}, {high}]")
    return value


def _distinct(points):
    """Sort and drop points within the native tolerance of the last kept one."""
    out = []
    for point in sorted(points):
        if not out or abs(point - out[-1]) >= TOLERANCE_MM:
            out.append(point)
    return out


def _snap(value, authored):
    """Arithmetic port/via bounds share the nearest authored line within tolerance."""
    near = [a for a in authored if abs(a - value) <= TOLERANCE_MM]
    return min(near, key=lambda a: abs(a - value)) if near else value


def _graded_counts(spans, step, refinement, problems):
    """Cells per authored interval: ceil(span / step), then simultaneous 1.5x grading passes.

    HARP refuses the axis at the first violated cap; here the first violation is
    recorded and grading continues, so that the whole mesh can still be reported.
    """
    counts = [max(1, math.ceil(span / step)) for span in spans]
    while True:
        if not problems:
            largest = max(counts)
            if largest > MAX_AXIS_CELLS // refinement:
                problems.append(f"feature interval needs {largest * refinement} cells; "
                                f"limit is {MAX_AXIS_CELLS}")
            elif sum(counts) * refinement > MAX_AXIS_CELLS:
                problems.append(f"interior needs {sum(counts) * refinement} cells; "
                                f"limit is {MAX_AXIS_CELLS}")
        widths = [span / n for span, n in zip(spans, counts)]
        following = list(counts)
        # Every update reads the same previous pass, as board_mesh.rs does.
        for i, width in enumerate(widths):
            limit = width
            if i > 0:
                limit = min(limit, NEIGHBOR_RATIO * widths[i - 1])
            if i + 1 < len(counts):
                limit = min(limit, NEIGHBOR_RATIO * widths[i + 1])
            if width > limit * (1 + ROUND_OFF):
                following[i] = max(math.ceil(spans[i] / limit), counts[i] + 1)
        if following == counts:
            return counts
        counts = following


def _axis(points, step, padding, pml, factor, air_cap, problems):
    """Reproduce board_mesh.rs::axis: graded interior in metres, then each side's air and PML.

    ``points`` are the sorted, deduplicated required coordinates in mm. A violated
    native limit is appended to ``problems``; the axis is still built so that the
    caller can report the whole mesh.
    """
    spans = [b - a for a, b in zip(points, points[1:])]
    refinement = 1 if factor == 1 else 2
    counts = _graded_counts(spans, step, refinement, problems)
    base = [points[0] * 1e-3]
    for a, b, n in zip(points, points[1:], counts):
        base.extend(b * 1e-3 if k == n else (a + (b - a) * k / n) * 1e-3 for k in range(1, n + 1))
    if refinement == 1:
        interior = base
    else:
        # Every base line is kept bit for bit; each base cell is split exactly in two.
        interior = [base[0]]
        for a, b in zip(base, base[1:]):
            interior.extend((a + (b - a) / 2, b))
    widths = [(b - a) * 1e3 for a, b in zip(interior, interior[1:])]
    ratio = 1.0
    for a, b in zip(widths, widths[1:]):
        ratio = max(ratio, max(a, b) / min(a, b))

    def extension(edge):
        out, distance, cell = [], 0.0, edge
        while distance < padding:
            cell = min(cell * 1.3, air_cap)
            distance += cell
            out.append(distance * 1e-3)
        for _ in range(pml):
            distance += cell
            out.append(distance * 1e-3)
        return out

    # Each side's air extension starts from that side's own end cell.
    lines = [interior[0] - d for d in reversed(extension(widths[0]))]
    lines.extend(interior)
    lines.extend(interior[-1] + d for d in extension(widths[-1]))
    if len(lines) > MAX_AXIS_CELLS + 1 and not problems:
        problems.append(f"mesh axis needs {len(lines) - 1} cells; limit is {MAX_AXIS_CELLS}")
    return {"lines": lines, "interval_cells": counts, "largest_interior_neighbor_ratio": ratio,
            "minimum_interior_cell_mm": min(widths), "maximum_interior_cell_mm": max(widths)}


def _barrel_size(barrel):
    """Largest authored planar diameter/width that contributes /4 mesh lines."""
    if "size_mm" in barrel:
        return _number(barrel["size_mm"], "barrel size", 0.01, 100)
    model = barrel.get("via_model")
    if not isinstance(model, dict):
        raise ValueError("HARP /4 barrel requires size_mm or via_model")
    kind = model.get("kind")
    if kind == "external_inductance_square_pec":
        return _number(model["outer_diameter_mm"], "barrel outer diameter", 0.01, 100)
    if kind in ("round_plated_v1", "staircase_reference_v1"):
        diameters = [_number(model["drill_diameter_mm"], "barrel drill diameter", 0.01, 100)]
        for group in ("pads", "antipads"):
            for row in model.get(group, []):
                diameters.append(_number(row["diameter_mm"], f"barrel {group} diameter", 0.01, 100))
        return max(diameters)
    raise ValueError("HARP /4 barrel via_model kind is unsupported by the cost estimate")


def _coordinates(inp):
    stack = inp.get("schema") == STACK_INPUT_SCHEMA
    bounds = inp["bounds_mm"] if stack else inp["substrate"]["bounds_mm"]
    x, y = [float(v) for v in bounds[:2]], [float(v) for v in bounds[2:]]
    for poly in inp["polygons"]:
        for ring in [poly["points_mm"], *poly["holes_mm"]]:
            for px, py in ring:
                x.append(_number(px, "x coordinate", -1000, 1000))
                y.append(_number(py, "y coordinate", -1000, 1000))
    authored = (list(x), list(y))
    for port in inp["ports"]:
        px, py = (float(v) for v in port["at_mm"])
        width = _number(port["width_mm"], "port width", 0.05, 100)
        x.append(_snap(px, authored[0]))
        y.append(_snap(py, authored[1]))
        if port["axis"] == "x":
            y.extend(_snap(v, authored[1]) for v in (py - width / 2, py + width / 2))
        elif port["axis"] == "y":
            x.extend(_snap(v, authored[0]) for v in (px - width / 2, px + width / 2))
        else:
            raise ValueError("HARP port axis must be x or y")
    for via in inp["barrels"] if stack else inp["vias"]:
        px, py = (float(v) for v in via["at_mm"])
        size = _barrel_size(via) if stack else _number(via["size_mm"], "via size", 0.01, 100)
        x.extend(_snap(v, authored[0]) for v in (px - size / 2, px + size / 2))
        y.extend(_snap(v, authored[1]) for v in (py - size / 2, py + size / 2))
    return x, y


def _stack_properties(inp):
    """Return /4 stack geometry used by the native mesh and work estimate."""
    rows = inp.get("stackup")
    if not isinstance(rows, list) or len(rows) < 3 or len(rows) % 2 != 1:
        raise ValueError("HARP /4 stackup must alternate copper and dielectric layers")
    layer_ids, layer_z, dielectrics = [], {}, []
    z = 0.0
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("HARP /4 stackup rows must be objects")
        if index % 2 == 0:
            identifier = row.get("id")
            if row.get("kind") != "copper" or not isinstance(identifier, str) or not identifier:
                raise ValueError("HARP /4 stackup must alternate copper and dielectric layers")
            if identifier in layer_z:
                raise ValueError(f"HARP /4 duplicate copper layer {identifier}")
            layer_ids.append(identifier)
            layer_z[identifier] = z
            continue
        if row.get("kind") != "dielectric":
            raise ValueError("HARP /4 stackup must alternate copper and dielectric layers")
        thickness = _number(row["thickness_mm"], "stack thickness_mm", 0.05, 20)
        er = _number(row["epsilon_r"], "stack epsilon_r", 1, 30)
        loss = _number(row["loss_tangent"], "stack loss_tangent", 0, 0.2)
        dielectrics.append({"low": z, "high": z + thickness, "thickness": thickness,
                            "epsilon_r": er, "loss_tangent": loss})
        z += thickness
        if z > 20:
            raise ValueError("HARP /4 total stack thickness must not exceed 20 mm")

    ports = inp.get("ports")
    if not isinstance(ports, list) or len(ports) < 2:
        raise ValueError("HARP /4 requires at least two ordered ports")
    port_thickness = math.inf
    for port in ports:
        try:
            low, high = sorted((layer_ids.index(port["layer_id"]),
                                layer_ids.index(port["reference_layer_id"])))
        except (KeyError, ValueError) as exc:
            raise ValueError("HARP /4 port names an unknown copper layer") from exc
        if low == high:
            raise ValueError("HARP /4 port requires distinct signal and reference layers")
        port_thickness = min(port_thickness,
                             *(row["thickness"] for row in dielectrics[low:high]))
    return {"bounds": inp["bounds_mm"], "height": z,
            "epsilon_r": max(row["epsilon_r"] for row in dielectrics),
            "loss_tangent": max(row["loss_tangent"] for row in dielectrics),
            "z_points": [layer_z[layer] for layer in layer_ids],
            "minimum_dielectric_mm": min(row["thickness"] for row in dielectrics),
            "port_thickness_mm": port_thickness}


def rate(threads, cell_steps_per_s_at_16_threads=CELL_STEPS_PER_S_AT_16_THREADS):
    """Assumed cell-steps per second: the measured 16-thread figure scaled linearly by threads."""
    return _number(cell_steps_per_s_at_16_threads, "cell_steps_per_s_at_16_threads", 1, 1e13) * threads / 16


def host_topology(processor_groups, threads_per_core=2, group_placement=False, *,
                  physical_cores=None, worker_logical_cpus=None):
    """A CPU host as the wall estimate sees it.

    ``processor_groups`` lists the logical CPUs of each active processor group (one entry
    on a host without groups). ``group_placement`` says whether the layout worker that will
    run places its native runs across groups (PG-1 on Windows builds before 20348, or the
    operating system itself from build 20348 on); without it every run of a multi-group
    host stays in the process's starting group, as RS-5's did.

    Two optional keys describe a worker confined to an affinity (HARP-042's 16-CPU
    configuration, see ``affinity_topology``): ``physical_cores`` gives each group's cores
    where they are not ``logical // threads_per_core``, and ``worker_logical_cpus`` is the
    count the worker resolves ``parallel_runs`` 0 from (resources.rs reads every logical
    processor of the machine, whatever the affinity). Both keys appear only when given.
    """
    if (not isinstance(processor_groups, (list, tuple)) or not processor_groups
            or any(type(n) is not int or not 1 <= n <= 4096 for n in processor_groups)):
        raise ValueError("HARP host processor_groups must list positive logical CPU counts")
    threads_per_core = _integer(threads_per_core, "host threads_per_core", 1, 8)
    if type(group_placement) is not bool:
        raise ValueError("HARP host group_placement must be a boolean")
    host = {"processor_groups": list(processor_groups), "logical_cpus": sum(processor_groups),
            "threads_per_core": threads_per_core,
            "group_placement": group_placement and len(processor_groups) > 1}
    if physical_cores is not None:
        if (not isinstance(physical_cores, (list, tuple)) or len(physical_cores) != len(processor_groups)
                or any(type(c) is not int or not 1 <= c <= n for c, n in zip(physical_cores, processor_groups))):
            raise ValueError("HARP host physical_cores must give 1..logical cores for every processor group")
        host["physical_cores"] = list(physical_cores)
    if worker_logical_cpus is not None:
        host["worker_logical_cpus"] = _integer(worker_logical_cpus, "host worker_logical_cpus",
                                               host["logical_cpus"], 1 << 20)
    return host


def affinity_topology(machine_groups, allowed_cpus, allowed_cores=None, threads_per_core=2):
    """The host a layout worker confined to an inherited CPU affinity runs on.

    ``machine_groups`` are the logical CPUs of every active processor group of the machine,
    ``allowed_cpus`` the logical CPUs of the affinity and ``allowed_cores`` the physical cores
    they belong to (``allowed_cpus // threads_per_core`` when unknown). The worker keeps every
    run inside the affinity (PG-1 places runs only when the process holds its whole starting
    group, metaclaw-layout-em-worker.rs ``processor_groups::discover``), yet it resolves
    ``parallel_runs`` 0 from all ``machine_groups``: the queue width is the machine's, the
    capacity the affinity's.
    """
    if (not isinstance(machine_groups, (list, tuple)) or not machine_groups
            or any(type(n) is not int or n < 1 for n in machine_groups)):
        raise ValueError("HARP machine_groups must list positive logical CPU counts")
    allowed_cpus = _integer(allowed_cpus, "affinity CPUs", 1, sum(machine_groups))
    threads_per_core = _integer(threads_per_core, "host threads_per_core", 1, 8)
    cores = (max(1, allowed_cpus // threads_per_core) if allowed_cores is None
             else _integer(allowed_cores, "affinity cores", 1, allowed_cpus))
    per_core = max(1, min(8, round(allowed_cpus / cores)))
    return host_topology([allowed_cpus], per_core, False, physical_cores=[cores],
                         worker_logical_cpus=sum(machine_groups))


def _windows_groups():
    """Logical CPUs per active processor group and the Windows build, or None."""
    try:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32")
        count = kernel32.GetActiveProcessorGroupCount()
        groups = [int(kernel32.GetActiveProcessorCount(ctypes.c_ushort(g))) for g in range(count)]
        build = sys.getwindowsversion().build
    except (ImportError, AttributeError, OSError):
        return None
    return (groups, build) if groups and all(groups) else None


def _windows_thread_affinity():
    """(group, mask) of the calling thread from GetThreadGroupAffinity, or None.

    The worker reads the same value on its main thread to decide whether an affinity was
    chosen for it; the planner and the worker are both children of the runtime and inherit
    the same process affinity.
    """
    try:
        import ctypes

        class GroupAffinity(ctypes.Structure):
            _fields_ = [("Mask", ctypes.c_size_t), ("Group", ctypes.c_ushort),
                        ("Reserved", ctypes.c_ushort * 3)]

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentThread.restype = ctypes.c_void_p
        kernel32.GetThreadGroupAffinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(GroupAffinity)]
        current = GroupAffinity()
        if not kernel32.GetThreadGroupAffinity(kernel32.GetCurrentThread(), ctypes.byref(current)):
            return None
    except (ImportError, AttributeError, OSError):
        return None
    return int(current.Group), int(current.Mask)


def _windows_core_masks():
    """(group, mask) of every processor core from RelationProcessorCore records, or None.

    PROCESSOR_RELATIONSHIP: Flags, EfficiencyClass, Reserved[20], GroupCount (offset 30 of
    the record), then GROUP_AFFINITY {KAFFINITY Mask; WORD Group; WORD Reserved[3]} at 32.
    A core belongs to one group, so its first GROUP_AFFINITY is the whole core.
    """
    try:
        import ctypes
        import struct

        kernel32 = ctypes.WinDLL("kernel32")
        size = ctypes.c_ulong(0)
        kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
        if not size.value:
            return None
        buffer = ctypes.create_string_buffer(size.value)
        if not kernel32.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(size)):
            return None
    except (ImportError, AttributeError, OSError):
        return None
    width = ctypes.sizeof(ctypes.c_size_t)
    cores, offset = [], 0
    while offset + 8 <= size.value:
        relationship, record = struct.unpack_from("<II", buffer, offset)
        if record < 8:
            return None
        if relationship == 0:
            if record < 32 + width + 2:
                return None
            mask = int.from_bytes(buffer.raw[offset + 32:offset + 32 + width], "little")
            (group,) = struct.unpack_from("<H", buffer, offset + 32 + width)
            cores.append((group, mask))
        offset += record
    return cores or None


def _windows_physical_cores():
    """Processor cores from GetLogicalProcessorInformationEx(RelationProcessorCore), or None.

    One SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX record per core across all groups; this is
    the physical-core count the common process libraries report on Windows.
    """
    try:
        import ctypes
        import struct

        kernel32 = ctypes.WinDLL("kernel32")
        size = ctypes.c_ulong(0)
        kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
        if not size.value:
            return None
        buffer = ctypes.create_string_buffer(size.value)
        if not kernel32.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(size)):
            return None
    except (ImportError, AttributeError, OSError):
        return None
    cores, offset = 0, 0
    while offset + 8 <= size.value:
        relationship, record = struct.unpack_from("<II", buffer, offset)
        if record < 8:
            return None
        cores += relationship == 0
        offset += record
    return cores or None


def _linux_physical_cores():
    """Distinct thread-sibling sets under /sys/devices/system/cpu, or None."""
    import glob

    siblings = set()
    for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"):
        try:
            with open(path, encoding="ascii") as handle:
                siblings.add(handle.read().strip())
        except OSError:
            return None
    return len(siblings) or None


def physical_cores():
    """This machine's physical processor cores from the operating system, or None.

    Standard library only: the board package ships to the installed runtime with numpy,
    scipy and shapely as its sole third-party dependencies (scripts/prepare-board-python.mjs).
    """
    if sys.platform == "win32":
        return _windows_physical_cores()
    if sys.platform.startswith("linux"):
        return _linux_physical_cores()
    return None


def local_host(group_placement=None):
    """This machine's topology, read at each call; the planner runs beside the worker.

    Without a stated ``group_placement`` a multi-group Windows host before build 20348 is
    planned without cross-group placement, as RS-5 ran, until a worker carrying PG-1 is
    the one that runs (HARP-043); from build 20348 on the system spans groups itself.
    Elsewhere the host is one group of ``os.cpu_count()`` CPUs, the count the worker's
    /proc/stat reader resolves ``parallel_runs`` from. A process confined to fewer CPUs
    by an inherited affinity is planned by ``affinity_topology`` (HARP-042's 16-CPU
    configuration), whatever ``group_placement`` says: the worker places no run then.
    """
    groups = _windows_groups() if sys.platform == "win32" else None
    if groups is not None:
        groups, build = groups
        spans = build >= SPANNING_WINDOWS_BUILD
    else:
        groups, spans = [os.cpu_count() or 1], False
    restricted = _restricted_affinity(groups)
    if restricted is not None:
        # The worker inherits this affinity: no cross-group placement, whatever the
        # caller says the worker carries, and only the allowed CPUs do the work.
        allowed, cores = restricted
        return affinity_topology(groups, allowed, cores)
    physical = physical_cores()
    logical = sum(groups)
    per_core = max(1, min(8, round(logical / physical))) if physical else 2
    placement = spans if group_placement is None else group_placement
    return host_topology(groups, per_core, placement)


def _restricted_affinity(groups):
    """(allowed logical CPUs, their physical cores or None) when this process is confined
    to fewer CPUs than the machine's ``groups``; None when it may use all of them.

    Windows applies the worker's own test: the calling thread's group mask against that
    group's full mask. Elsewhere ``os.sched_getaffinity`` against ``os.cpu_count()``.
    """
    if sys.platform == "win32":
        affinity = _windows_thread_affinity()
        if affinity is None:
            return None
        group, mask = affinity
        if not 0 <= group < len(groups):
            return None
        full = (1 << groups[group]) - 1
        mask &= full
        if not mask or mask == full:
            return None
        cores = _windows_core_masks()
        touched = sum(1 for g, m in cores if g == group and m & mask) if cores else 0
        return bin(mask).count("1"), touched or None
    getaffinity = getattr(os, "sched_getaffinity", None)
    if getaffinity is None:
        return None
    try:
        allowed = getaffinity(0)
    except OSError:
        return None
    total = os.cpu_count() or 0
    if not allowed or len(allowed) >= total:
        return None
    siblings = set()
    for cpu in allowed:
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list",
                      encoding="ascii") as handle:
                siblings.add(handle.read().strip())
        except OSError:
            siblings = set()
            break
    return len(allowed), len(siblings) or None


def _group_capacity(threads, cores):
    """Thread-equivalents of stencil work one processor group delivers to ``threads`` solver threads."""
    if threads <= cores:
        return float(threads)
    return cores * (cores / threads) ** CPU_OVERSUBSCRIPTION_EXPONENT


CPU_RATE_MODEL_SCHEMA = "metaclaw.board-harp-cpu-rate-model/1"

# HARP-042, 2026-12-06, frozen-forecasts.json. Scatter keys are (threads, concurrent
# runs). Each pair of coefficients is (seconds per step, seconds per cell-step).
# The four-thread single- and two-column fits differ; capture was timed at four threads.
_QUIET_UNRESTRICTED = {
    "scatter": {
        (1, 1): (5.5523520508941e-05, 3.5883801970574596e-07),
        (4, 1): (0.0004315117495100853, 9.586608831564375e-08),
        (4, 2): (0.00042423041022418014, 9.424844171429104e-08),
    },
    "capture": (0.00042392117339372555, 9.411382080940495e-08),
    "job_overhead_s": 0.8009135444874482,
}
_QUIET_AFFINITY16 = {
    "scatter": {
        (1, 1): (8.20252635112863e-05, 3.7106495524212867e-07),
        (4, 1): (0.0007175582975044631, 9.826790395643334e-08),
        (4, 2): (0.0007009935223785908, 9.599939736011877e-08),
    },
    "capture": (0.0, 1.0953389842027438e-07),
    "job_overhead_s": 1.0696656332820351,
}


def _quiet_cpu_rate_model(schedule, threads, has_capture):
    """Select the frozen fit for a measured placement and admitted queue width."""
    groups = schedule["processor_groups"]
    cores = schedule["physical_cores_per_group"]
    machine_cpus = schedule.get("worker_logical_cpus", sum(groups))
    if machine_cpus != 112 or (has_capture and threads != 4):
        return None
    if groups == [56, 56] and cores == [28, 28] and schedule["group_placement"]:
        fit = _QUIET_UNRESTRICTED
    elif groups == [16] and cores == [16]:
        fit = _QUIET_AFFINITY16
    else:
        return None
    scatter = fit["scatter"].get((threads, schedule["peak_concurrent_runs"]))
    if scatter is None:
        return None
    return {"schema": CPU_RATE_MODEL_SCHEMA,
            "scatter": [{"threads": threads, "seconds_per_step": scatter[0],
                         "seconds_per_cell_step": scatter[1]}],
            "capture": {"seconds_per_step": fit["capture"][0], "seconds_per_cell_step": fit["capture"][1]},
            "job_overhead_s": fit["job_overhead_s"]}


def _term(row, name):
    return _number(row.get(name) if isinstance(row, dict) else None, f"CPU rate model {name}", 0, 1e6)


def _affine_term(row, where):
    if not isinstance(row, dict):
        raise ValueError(f"HARP CPU rate model {where} must be an object")
    term = {"seconds_per_step": _term(row, "seconds_per_step"),
            "seconds_per_cell_step": _term(row, "seconds_per_cell_step")}
    if term["seconds_per_cell_step"] <= 0:
        raise ValueError(f"HARP CPU rate model {where} needs a positive seconds_per_cell_step")
    return term


def cpu_rate_model(model):
    """Validate and normalise a supplied CPU wall model (HARP-042's frozen protocol).

    ``{"schema": CPU_RATE_MODEL_SCHEMA,
       "scatter": [{"threads": t, "seconds_per_step": a, "seconds_per_cell_step": b}, ...],
       "capture": {"seconds_per_step": a, "seconds_per_cell_step": b} (optional),
       "job_overhead_s": s (optional, default 0)}``

    A scattering run of ``steps`` time steps on ``cells`` cells with ``t`` threads takes
    ``a + b * cells`` seconds per step alone, the protocol's per-step (launch, join,
    scheduler) and per-cell-step terms fitted separately for each calibrated thread count
    (``fit_cpu_rate_model``). A thread count the model was not fitted at is refused, never
    interpolated.
    """
    if not isinstance(model, dict) or model.get("schema") != CPU_RATE_MODEL_SCHEMA:
        raise ValueError(f"HARP CPU rate model must be an object with schema {CPU_RATE_MODEL_SCHEMA}")
    rows = model.get("scatter")
    if not isinstance(rows, list) or not rows:
        raise ValueError("HARP CPU rate model needs at least one scatter row")
    scatter = {}
    for row in rows:
        threads = _integer(row.get("threads") if isinstance(row, dict) else None,
                           "CPU rate model threads", 1, MAX_THREADS)
        if threads in scatter:
            raise ValueError(f"HARP CPU rate model lists {threads} threads twice")
        scatter[threads] = _affine_term(row, f"scatter row for {threads} threads")
    capture = model.get("capture")
    return {"schema": CPU_RATE_MODEL_SCHEMA,
            "scatter": [{"threads": t, **scatter[t]} for t in sorted(scatter)],
            "capture": None if capture is None else _affine_term(capture, "capture"),
            "job_overhead_s": _term(model, "job_overhead_s") if "job_overhead_s" in model else 0.0}


cpu_rate_model_checked = cpu_rate_model


def scatter_seconds(model, threads, time_steps, cell_steps):
    """Seconds one scattering run takes alone under ``model`` (already ``cpu_rate_model``-checked)."""
    row = next((r for r in model["scatter"] if r["threads"] == threads), None)
    if row is None:
        fitted = ", ".join(str(r["threads"]) for r in model["scatter"])
        raise ValueError(f"HARP CPU rate model is not calibrated at {threads} threads (fitted: {fitted})")
    return row["seconds_per_step"] * time_steps + row["seconds_per_cell_step"] * cell_steps


def fit_affine(records):
    """Least-squares ``(seconds_per_step, seconds_per_cell_step)`` through ``records``.

    Each record has ``time_steps``, ``cell_steps`` and ``seconds``. Both terms stay
    non-negative: a negative per-step term falls back to the line through the origin, so
    a calibration never yields a model that is faster for longer runs. Two records of
    different cells per step are the minimum.
    """
    rows = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("HARP calibration records must be objects")
        rows.append((_number(record.get("time_steps"), "calibration time_steps", 1, 1e12),
                     _number(record.get("cell_steps"), "calibration cell_steps", 1, 1e18),
                     _number(record.get("seconds"), "calibration seconds", 1e-6, 1e7)))
    if len({round(c / s, 6) for s, c, _ in rows}) < 2:
        raise ValueError("HARP calibration needs records of at least two different mesh sizes")
    # Normal equations of seconds = a * steps + b * cell_steps, scaled for conditioning.
    scale = max(c for _, c, _ in rows) / max(s for s, _, _ in rows)
    sxx = sum(s * s for s, _, _ in rows)
    syy = sum((c / scale) ** 2 for _, c, _ in rows)
    sxy = sum(s * c / scale for s, c, _ in rows)
    sx = sum(s * t for s, _, t in rows)
    sy = sum(c / scale * t for _, c, t in rows)
    det = sxx * syy - sxy * sxy
    if det <= 1e-12 * sxx * syy:
        raise ValueError("HARP calibration records do not separate the per-step and per-cell-step terms")
    a = (sx * syy - sy * sxy) / det
    b = (sxx * sy - sxy * sx) / det / scale
    if a < 0 or b <= 0:
        a, b = 0.0, sum(c * t for _, c, t in rows) / sum(c * c for _, c, _ in rows)
    return {"seconds_per_step": a, "seconds_per_cell_step": b}


def fit_cpu_rate_model(scatter_records, capture_records=(), job_overheads_s=()):
    """Fit a ``cpu_rate_model`` from calibration runs only (HARP-042 protocol).

    ``scatter_records``: one per native scattering run with ``threads``, ``time_steps``,
    ``cell_steps`` and its solve ``seconds``; each thread count is fitted on its own (the
    inline single-thread sweep and the threaded sweep are separate modes).
    ``capture_records``: field-capture runs timed by the capture header's own clock.
    ``job_overheads_s``: whole-process clock minus native dataset clock of calibration jobs;
    their mean is the model's fixed ``job_overhead_s``. Hold-out runs must never be passed.
    """
    by_threads = {}
    for record in scatter_records:
        if not isinstance(record, dict):
            raise ValueError("HARP calibration records must be objects")
        threads = _integer(record.get("threads"), "calibration threads", 1, MAX_THREADS)
        by_threads.setdefault(threads, []).append(record)
    if not by_threads:
        raise ValueError("HARP CPU calibration needs scattering records")
    overheads = [_number(s, "calibration job overhead", 0, 1e6) for s in job_overheads_s]
    model = {"schema": CPU_RATE_MODEL_SCHEMA,
             "scatter": [{"threads": t, **fit_affine(rows)} for t, rows in sorted(by_threads.items())],
             "job_overhead_s": sum(overheads) / len(overheads) if overheads else 0.0}
    capture_records = list(capture_records)
    if capture_records:
        model["capture"] = fit_affine(capture_records)
    return cpu_rate_model(model)


def _best_group(groups, runs):
    """layout-em-worker group_choice::best on a quiet host: most logical CPUs per
    (active runs + 1); ties keep the starting group (0), then the following ones."""
    best = 0
    for g in range(1, len(groups)):
        if groups[g] / (runs[g] + 1) > groups[best] / (runs[best] + 1):
            best = g
    return best


def cpu_schedule(runs, threads, parallel_runs, memory_bytes, host,
                 cell_steps_per_s_at_16_threads=CELL_STEPS_PER_S_AT_16_THREADS, *, rate_model=None):
    """Replay the layout worker's CPU queue (layout_em/parallel.rs) and return its wall time.

    ``runs`` are ``(cell_steps, native_memory_bytes)`` in the worker's admission order
    (frequency group, mesh level, excitation). The worker resolves ``parallel_runs`` 0 as
    host logical CPUs // threads (resources.rs) and admits the first pending run whose
    allocation fits the memory left. Each admitted run goes to a processor group (see
    ``host_topology``); the runs of a group share ``_group_capacity`` equally and a run
    never exceeds its own ``threads``. A single run keeps to one group.

    With a ``rate_model`` (``cpu_rate_model``) each run is ``(cell_steps, native_memory_bytes,
    time_steps)`` and takes the model's seconds alone at ``threads``; the groups share their
    capacity in proportion, as above. Without one the default calibrated rate applies.
    """
    threads = _integer(threads, "cpu_threads", 1, MAX_THREADS)
    requested = _integer(parallel_runs, "parallel_runs", 0, 2**64 - 1)
    groups = host["processor_groups"]
    resolved = requested or max(1, host.get("worker_logical_cpus", host["logical_cpus"]) // threads)
    per_thread = (CPU_JOB_CELL_STEPS_PER_S_AT_16_THREADS / 16
                  * _number(cell_steps_per_s_at_16_threads, "cell_steps_per_s_at_16_threads", 1, 1e13)
                  / CELL_STEPS_PER_S_AT_16_THREADS)
    cores = host.get("physical_cores") or [max(1, n // host["threads_per_core"]) for n in groups]
    placed = host["group_placement"]
    if rate_model is None:
        # Work in cell-steps at per_thread cell-steps/s per thread of capacity.
        remaining = [float(run[0]) for run in runs]
        unit = per_thread
    else:
        # Work in seconds alone at ``threads``; a run with all its threads goes at 1.
        if any(len(run) < 3 for run in runs):
            raise ValueError("HARP CPU rate model needs every run's time steps")
        remaining = [scatter_seconds(rate_model, threads, run[2], run[0]) for run in runs]
        unit = 1.0 / threads
    work = list(remaining)
    pending = list(range(len(runs)))
    active = {}                      # run index -> group
    reserved, now, peak = 0, 0.0, 0
    ended = [0.0] * len(runs)
    while pending or active:
        while len(active) < resolved:
            fit = next((i for i in pending if runs[i][1] <= memory_bytes - reserved), None)
            if fit is None and not active and pending:
                # The worker refuses such a run; ``estimate`` has listed the memory
                # violation already, and the survey still costs it, alone.
                fit = pending[0]
            if fit is None:
                break
            pending.remove(fit)
            counts = [0] * len(groups)
            for g in active.values():
                counts[g] += 1
            active[fit] = _best_group(groups, counts) if placed else 0
            reserved += runs[fit][1]
        peak = max(peak, len(active))
        members = [[i for i, g in active.items() if g == group] for group in range(len(groups))]
        speed = {}
        for group, ids in enumerate(members):
            if ids:
                share = _group_capacity(threads * len(ids), cores[group]) / len(ids)
                speed.update((i, unit * min(threads, share)) for i in ids)
        step = min(remaining[i] / speed[i] for i in active)
        now += step
        for i in list(active):
            remaining[i] -= speed[i] * step
            if remaining[i] <= 1e-9 * work[i]:
                reserved = max(0, reserved - runs[i][1])
                ended[i] = now
                del active[i]
    alone = per_thread * min(threads, _group_capacity(threads, max(cores)))
    extra = {}
    if "worker_logical_cpus" in host:
        extra["worker_logical_cpus"] = host["worker_logical_cpus"]
    if rate_model is not None:
        extra["rate_model"] = rate_model["schema"]
    return {**extra, "wall_s": now, "run_end_s": ended,
            "parallel_runs_requested": requested, "parallel_runs_resolved": resolved,
            "peak_concurrent_runs": peak, "single_run_cell_steps_per_second": alone,
            "processor_groups": list(groups), "threads_per_core": host["threads_per_core"],
            "group_placement": placed, "physical_cores_per_group": cores}


def cuda_wall_seconds(cell_steps, capture_cell_steps=0, cell_steps_per_s_cuda=CELL_STEPS_PER_S_CUDA):
    """Calibrated CUDA wall time of one layout job: its S-parameter runs and its capture run.

    ``cell_steps_per_s_cuda`` stays the caller's reference rate of one context; the two
    measured ratios to ``CELL_STEPS_PER_S_CUDA`` scale it, so a host that sets half the
    reference rate is planned at half of each calibrated rate.
    """
    reference = _number(cell_steps_per_s_cuda, "cell_steps_per_s_cuda", 1, 1e13) / CELL_STEPS_PER_S_CUDA
    return (cell_steps / (CUDA_JOB_CELL_STEPS_PER_S * reference)
            + capture_cell_steps / (CUDA_CAPTURE_CELL_STEPS_PER_S * reference))


def _capture_run(capture, grids, base_only):
    """Mesh level, time steps and cell-steps of the optional field-capture run.

    The run lasts the excitation's ``duration_periods`` of its frequency, or its
    ``duration_ns``, on the level's own time step: 8 periods of 20 GHz on the recorded
    half-step mesh of NetC35_1 are the worker's 11,793 steps, 9 periods on NetC33_1 its 17,158.
    """
    if not isinstance(capture, dict) or not isinstance(capture.get("excitation"), dict):
        raise ValueError("HARP field_capture must be an object with an excitation object")
    level = capture.get("mesh_level", "half_step")
    if level not in CAPTURE_MESH_LEVELS:
        raise ValueError("HARP field_capture.mesh_level must be base, half_step or boundary")
    grid = next((g for g in grids if g["name"] == CAPTURE_MESH_LEVELS[level]), None)
    if grid is None:
        raise ValueError(f"HARP field_capture.mesh_level {level} is not solved"
                         f"{' with base_mesh_only' if base_only else ''}")
    excitation = capture["excitation"]
    if ("duration_periods" in excitation) == ("duration_ns" in excitation):
        raise ValueError("HARP field_capture.excitation needs exactly one of duration_periods or duration_ns")
    if "duration_ns" in excitation:
        seconds = _number(excitation["duration_ns"], "field_capture.excitation.duration_ns", 1e-9, 1e9) * 1e-9
    else:
        seconds = (_number(excitation["duration_periods"], "field_capture.excitation.duration_periods", 1e-9, 1e9)
                   / _number(excitation.get("frequency_hz"), "field_capture.excitation.frequency_hz", 1e6, 1e11))
    steps = math.ceil(seconds / grid["dt_seconds"])
    return {"mesh_level": level, "grid": grid["name"], "cells": grid["cells"], "time_steps": steps,
            "cell_steps": grid["cells"] * steps}


def device_ordinal(device):
    """The native device syntax; None denotes CPU, CUDA defaults to ordinal zero."""
    if device == "cpu":
        return None
    if device == "cuda":
        return 0
    if isinstance(device, str) and device.startswith("cuda:"):
        ordinal = device[5:]
        if ordinal.isascii() and ordinal.isdigit() and int(ordinal) <= 2**31 - 1:
            return int(ordinal)
    raise ValueError("HARP device must be cpu, cuda or cuda:N (nonnegative device ordinal)")


def device_bytes(cells, steps):
    """Mirror two_port::cuda::estimated_device_bytes, including its 1 GiB reserve.

    The bound includes worst-case terminal support (about 291 bytes/cell),
    rather than treating the measured 243 bytes/cell payload as an allocation cap.
    """
    ne = sum(math.prod(n - (axis != component) for axis, n in enumerate(cells))
             for component in range(3))
    nh = sum(math.prod(n + (axis == component) for axis, n in enumerate(cells))
             for component in range(3))
    nw = sum(cells)
    np = 3 * sum(2 * n + 1 for n in cells)
    return 8 * (nw + np + 8 * ne + 4 * nh + 8 * steps) + ne + 4096 + CUDA_CONTEXT_RESERVE_BYTES


def _capability_part(text):
    """One unsigned integer as the host writes it: 1..4 ASCII digits, no leading zero."""
    return text.isascii() and text.isdigit() and len(text) <= 4 and (len(text) == 1 or text[0] != "0")


def compute_capability(row):
    """A device row's compute capability: ``((major, minor), None)``, or ``(None, reason)``.

    The host writes ``"compute_capability": "<major>.<minor>"`` or null with
    ``"compute_capability_error"`` (circuit_service/devices.rs of the runtime). A row
    without the key, null, and anything that is not that text are unknown; unknown is
    never zero and never a default. The reason is None when the row gives none. A number
    is not read: it cannot tell 8.1 from 8.10.
    """
    if "compute_capability" not in row:
        return None, "the device row has no compute_capability"
    value = row["compute_capability"]
    if value is None:
        reason = row.get("compute_capability_error")
        # The host's sentence is repeated as it is (it may quote the tool), never parsed.
        if isinstance(reason, str) and reason.strip():
            return None, reason.strip()[:1024]
        return None, None
    if isinstance(value, str):
        major, dot, minor = value.partition(".")
        if dot and _capability_part(major) and _capability_part(minor):
            return (int(major), int(minor)), None
        shown = repr(value[:64]) + ("..." if len(value) > 64 else "")
    else:
        shown = {bool: "a boolean", int: "a number", float: "a number",
                 list: "a list", dict: "an object"}.get(type(value), "a value")
    return None, f"the device row gives {shown} as compute_capability, not the text <major>.<minor>"


def _cuda_admission(grids, runs_per_mesh, memory, settings, inventory, speed, problems):
    """Refuse a device that cannot load the kernel; bound each context's chunk time
    while sharing the GPU with admitted siblings.

    Every reason found in the requested device's row is appended to ``problems``: its
    compute capability first, then a memory field that is not an integer in its range.
    """
    ordinal = device_ordinal(settings.get("device", "cpu"))
    found = next((d for d in inventory or [] if d.get("ordinal") == ordinal), None)
    if found is None:
        problems.append(f"HARP CUDA device {ordinal}: free device memory is unavailable; no CPU fallback")
        return {"ordinal": ordinal, "name": None, "free_bytes": None}
    # The worker would fail inside the job ("cannot load the existing sm86 FP64 image").
    # The plan is refused instead; the device is never replaced by the CPU here.
    capability, reason = compute_capability(found)
    target = "{}.{}".format(*CUDA_KERNEL_TARGET)
    if capability is None:
        problems.append(f"HARP CUDA device {ordinal}: compute capability is unknown"
                        f"{f' ({reason})' if reason else ''}; choose device cpu")
    elif capability < CUDA_KERNEL_TARGET:
        problems.append(f"HARP CUDA device {ordinal}: compute capability {found['compute_capability']} "
                        f"is below {target}, the target of the released FP64 kernel; choose device cpu")
    known = None if capability is None else found["compute_capability"]
    try:
        free = _integer(found.get("free_bytes"), "free device memory bytes", 0, 2**64 - 1)
        total = _integer(found.get("total_bytes"), "total device memory bytes", free, 2**64 - 1)
    except ValueError as error:
        # The host writes integers; such a row comes from elsewhere. Its sentence is listed
        # beside the capability sentence above instead of replacing it. Without a usable
        # free value no per-mesh device memory or fence check can be made.
        problems.append(str(error))
        return {"ordinal": ordinal, "name": found.get("name"), "free_bytes": None, "total_bytes": None,
                "compute_capability": known, "kernel_compute_capability": target}
    requested_parallel = _integer(settings.get("parallel_runs", 0), "parallel_runs", 0, 2**64 - 1)
    # With automatic host resolution, every work item is a conservative upper
    # bound on the run count. Host/device reservations still restrict it below.
    parallel = min(requested_parallel or len(grids) * runs_per_mesh,
                   len(grids) * runs_per_mesh)
    siblings = sorted((g["device_memory_estimate_bytes"], g["native_memory_estimate_bytes"])
                      for g in grids for _ in range(runs_per_mesh))
    for grid in grids:
        own_device = grid["device_memory_estimate_bytes"]
        own_host = grid["native_memory_estimate_bytes"]
        if own_device > free:
            problems.append(f"HARP {grid['name']} CUDA allocation estimate is {own_device} bytes "
                            f"including context reserve; free device memory is {free} bytes; no CPU fallback")
        concurrent, reserved_device, reserved_host = 1, own_device, own_host
        skipped = False
        for device_weight, host_weight in siblings:
            if not skipped and (device_weight, host_weight) == (own_device, own_host):
                skipped = True
                continue
            if concurrent >= parallel:
                break
            if reserved_device + device_weight <= free and reserved_host + host_weight <= memory:
                concurrent += 1
                reserved_device += device_weight
                reserved_host += host_weight
        fence = CUDA_CHUNK_STEPS * grid["cells"] * concurrent / speed
        grid.update(max_concurrent_contexts=concurrent, estimated_cuda_fence_s=fence)
        if fence >= CUDA_FENCE_DEADLINE_S:
            problems.append(f"HARP {grid['name']} estimated CUDA {CUDA_CHUNK_STEPS}-step fence "
                            f"is {fence:.6g} s with {concurrent} concurrent contexts; "
                            f"must be below {CUDA_FENCE_DEADLINE_S:g} s")
    return {"ordinal": ordinal, "name": found.get("name"), "free_bytes": free,
            "total_bytes": total,
            "compute_capability": known, "kernel_compute_capability": target,
            "context_reserve_bytes": CUDA_CONTEXT_RESERVE_BYTES,
            "chunk_steps": CUDA_CHUNK_STEPS, "fence_deadline_s": CUDA_FENCE_DEADLINE_S,
            "concurrency_assumption": "maximum fitting sibling count within host/device memory and parallel_runs"}


def estimate(inp, strict=True, cell_steps_per_s_at_16_threads=CELL_STEPS_PER_S_AT_16_THREADS,
             *, cell_steps_per_s_cuda=CELL_STEPS_PER_S_CUDA, device_inventory=None,
             maximum_wall_seconds=None, probe_planes=((), ()), host=None, cpu_rate_model=None):
    """Return all three meshes and estimated seconds; refuse hard mesh limits.

    The wall estimate includes both excitations, every lossy frequency
    group and, when the input carries a ``field_capture`` block, that one
    further native run (reported under ``capture``; ``cell_steps`` stays the
    S-parameter runs alone). On CUDA it is the calibrated whole-job time of
    ``cuda_wall_seconds``. It is returned even when it exceeds ``max_wall_s`` so the caller
    can retain the evidence before refusing to launch. With ``strict=False``
    the violated mesh, memory and horizon limits are listed under
    ``violations`` instead of raised, so that every mesh can be reported.
    A host may supply its admitted ``maximum_wall_seconds``; omission preserves
    the kit library's historical limit for existing callers.
    On CPU the wall is ``cpu_schedule``'s replay of the worker's concurrent runs on
    ``host`` (``host_topology``; this machine's ``local_host()`` when omitted).
    The default CPU reference setting selects the HARP-042 quiet fit on a measured
    placement, thread count and queue width. Other configurations and custom reference
    rates use the scalar schedule. An explicit ``cpu_rate_model`` takes precedence.
    """
    schema = inp.get("schema")
    if schema not in (BOARD_INPUT_SCHEMA, STACK_INPUT_SCHEMA):
        raise ValueError(f"HARP cost estimate requires {BOARD_INPUT_SCHEMA} or {STACK_INPUT_SCHEMA}")
    settings = inp["settings"]
    stack = schema == STACK_INPUT_SCHEMA
    device = settings.get("device", "cpu")
    cuda = device_ordinal(device) is not None
    target = _number(settings["max_cell_mm"], "max_cell_mm", 0.025, 5)
    duration = _number(settings["duration_ns"], "duration_ns", 0.1, 100)
    padding = _number(settings["air_padding_mm"], "air_padding_mm", 0.5, 100 if stack else 60)
    pml = _integer(settings["pml_cells"], "pml_cells", 4, 16 if stack else 14)
    threads = _integer(settings["cpu_threads"], "cpu_threads", 1, MAX_THREADS)
    wall_limit = (MAX_WALL_S if maximum_wall_seconds is None else
                  _number(maximum_wall_seconds, "maximum_wall_seconds", 1, 604800))
    wall = _number(settings["max_wall_s"], "max_wall_s", 1, wall_limit)
    memory = _integer(settings["memory_limit_mb"], "memory_limit_mb", 64, MAX_MEMORY_MB) * 1024**2
    if stack:
        properties = _stack_properties(inp)
        height, er, loss = (properties[key] for key in ("height", "epsilon_r", "loss_tangent"))
        z_points = properties["z_points"]
        feature = properties["minimum_dielectric_mm"]
        step_height = properties["port_thickness_mm"]
        ports = inp["ports"]
        if not isinstance(ports, list) or len(ports) < 2:
            raise ValueError("HARP /4 requires at least two ordered ports")
        base_only = settings.get("base_mesh_only", False)
        if type(base_only) is not bool:
            raise ValueError("HARP base_mesh_only must be a boolean")
        selected = settings.get("excitation_ports")
        if selected is not None and (not base_only or selected != ["P1"]):
            raise ValueError("HARP /4 excitation_ports requires base_mesh_only and [P1]")
        excitations = 1 if selected is not None else len(ports)
    else:
        substrate = inp["substrate"]
        height = _number(substrate["thickness_mm"], "thickness_mm", 0.05, 20)
        er = _number(substrate["epsilon_r"], "epsilon_r", 1, 30)
        loss = _number(substrate["loss_tangent"], "loss_tangent", 0, 0.2)
        z_points, feature, step_height = [0.0, height], height, height
        base_only, excitations = False, 2
    frequencies = inp["frequencies_hz"]
    if not 1 <= len(frequencies) <= 41:
        raise ValueError("HARP requires 1..41 frequencies")
    frequencies = [_number(f, "frequency", 1e6, 100e9) for f in frequencies]
    if any(a >= b for a, b in zip(frequencies, frequencies[1:])):
        raise ValueError("HARP frequencies must be strictly increasing")
    problems = []
    if len(frequencies) > MAX_SCENE_TARGETS:
        problems.append(f"HARP scene needs {len(frequencies)} frequency targets; limit is {MAX_SCENE_TARGETS}")
    # Only the layout planner knows which direction is inward for each cut.
    # It supplies the three longitudinal mesh coordinates per mode port.
    x, y = (_distinct([*points, *probes])
            for points, probes in zip(_coordinates(inp), probe_planes, strict=True))
    for ordered in (x, y):
        feature = min(feature, min(b - a for a, b in zip(ordered, ordered[1:])))
    if feature < 0.01:
        raise ValueError(f"HARP minimum planar feature/gap is {feature:g} mm; limit is 0.01 mm")
    # board.rs: no smallest-interval term; small features are handled by grading.
    wavelength = C * 1e3 / (frequencies[-1] * math.sqrt(er))
    step = min(min(target, step_height / 3), wavelength / 20)
    if stack and settings.get("z_layer_grading") == "copper_quarter_v1":
        graded_z = list(z_points)
        for layer in z_points:
            for offset in (step / 4, 5 * step / 8):
                below, above = layer - offset, layer + offset
                if -padding < below < height + padding and all(abs(below - z) >= 0.01 for z in z_points):
                    graded_z.append(below)
                if -padding < above < height + padding and all(abs(above - z) >= 0.01 for z in z_points):
                    graded_z.append(above)
        z_points = _distinct(graded_z)
    groups = len(frequencies) if loss > 0 else 1
    per_group_frequencies = 1 if loss > 0 else len(frequencies)
    grids = []
    mesh_levels = (("base", 1.0, padding, pml),) if base_only else (
        ("base", 1.0, padding, pml),
        ("fine", 0.5, padding, pml),
        ("boundary", 0.5, padding * 1.5, pml + 2))
    for name, factor, pad, cells_pml in mesh_levels:
        air_cap = C * 1e3 / frequencies[-1] / 20 * factor
        axes = []
        for axis_name, points in zip("xyz", (x, y, z_points)):
            found = []
            axes.append(_axis(points, step, pad, cells_pml, factor, air_cap, found))
            problems.extend(f"HARP {name} {axis_name}: {message}" for message in found)
        lines = [axis["lines"] for axis in axes]
        counts = [len(axis) - 1 for axis in lines]
        cells = math.prod(counts)
        if cells > MAX_CELLS:
            problems.append(f"HARP {name} mesh needs {cells} cells; limit is {MAX_CELLS}")
        if cells * 800 > memory:
            problems.append(f"HARP {name} mesh needs {cells * 800} bytes; memory budget is {memory}")
        minimums = []
        for axis in lines:
            smallest = math.inf
            for a, b in zip(axis, axis[1:]):
                smallest = min(smallest, b - a)
            minimums.append(smallest)
        dt = 0.8 / (C * math.sqrt(sum(1 / (v * v) for v in minimums)))
        steps = math.ceil(duration * 1e-9 / dt)
        step_limit = 2_000_000 if stack else 200_000
        if steps > step_limit:
            problems.append(f"HARP {name} horizon needs {steps} time steps; limit is {step_limit}")
        native_memory = 2048 * cells + 96 * steps + 1024 * per_group_frequencies
        if native_memory > memory:
            problems.append(f"HARP {name} native allocation estimate is {native_memory} bytes; "
                            f"memory budget is {memory}")
        if strict and problems:
            raise ValueError(problems[0])
        widths = [(b - a) * 1e3 for axis in lines for a, b in zip(axis, axis[1:])]
        grids.append({"name": name, "mesh_rule": MESH_RULE, "cells_xyz": counts, "cells": cells,
                      "interior_target_cell_mm": step * factor,
                      "minimum_cell_mm": min(widths), "maximum_cell_mm": max(widths),
                      "largest_interior_neighbor_ratio": max(a["largest_interior_neighbor_ratio"] for a in axes),
                      "minimum_interior_cell_mm": min(a["minimum_interior_cell_mm"] for a in axes),
                      "maximum_interior_cell_mm": max(a["maximum_interior_cell_mm"] for a in axes),
                      "refinement_factor": factor, "dt_seconds": dt, "time_steps": steps,
                      "native_memory_estimate_bytes": native_memory})
    runs_per_mesh = excitations * groups
    cell_steps = runs_per_mesh * sum(grid["cells"] * grid["time_steps"] for grid in grids)
    capture = None
    if inp.get("field_capture") is not None:
        capture = _capture_run(inp["field_capture"], grids, base_only)
    if cuda:
        reference = _number(cell_steps_per_s_cuda, "cell_steps_per_s_cuda", 1, 1e13)
        for grid in grids:
            grid["device_memory_estimate_bytes"] = device_bytes(grid["cells_xyz"], grid["time_steps"])
        # The fence keeps the uncalibrated reference rate of one context.
        device_info = _cuda_admission(grids, runs_per_mesh, memory, settings, device_inventory, reference, problems)
        scale = reference / CELL_STEPS_PER_S_CUDA
        speed, capture_speed = CUDA_JOB_CELL_STEPS_PER_S * scale, CUDA_CAPTURE_CELL_STEPS_PER_S * scale
        seconds = cuda_wall_seconds(cell_steps, 0, reference)
        method = ("HARP per-interval-graded/1 axis algorithm; whole-job RTX 5090 FP64 throughput "
                  f"{speed:g} cell-steps/s calibrated on completed layout jobs of 2.6e11 and 6.9e11 "
                  f"cell-steps on an idle host (HARP-040); reference context rate {reference:g} "
                  "cell-steps/s at 3,128,000 cells bounds the fence only")
    else:
        reference = rate(threads, cell_steps_per_s_at_16_threads)
        host = local_host() if host is None else host_topology(**{
            key: host[key] for key in ("processor_groups", "threads_per_core", "group_placement",
                                       "physical_cores", "worker_logical_cpus") if key in host})
        work = [(grid["cells"] * grid["time_steps"], grid["native_memory_estimate_bytes"], grid["time_steps"])
                for _ in range(groups) for grid in grids for _ in range(excitations)]
        queue = (work, threads, settings.get("parallel_runs", 0), memory, host, cell_steps_per_s_at_16_threads)
        schedule = cpu_schedule(*queue)
        model = None
        if cpu_rate_model is not None:
            model = cpu_rate_model_checked(cpu_rate_model)
        elif cell_steps_per_s_at_16_threads == CELL_STEPS_PER_S_AT_16_THREADS:
            model = _quiet_cpu_rate_model(schedule, threads, capture is not None)
        if model is not None:
            try:
                schedule = cpu_schedule(*queue, rate_model=model)
            except ValueError as exc:
                problems.append(str(exc))
        seconds = schedule["wall_s"]
        speed = cell_steps / seconds
        capture_speed = schedule["single_run_cell_steps_per_second"]
        device_info = None
        method = ("HARP per-interval-graded/1 axis algorithm; CPU wall replays the worker's "
                  f"{schedule['parallel_runs_resolved']} concurrent runs of {threads} threads on "
                  f"processor groups {schedule['processor_groups']} "
                  + (f"(an affinity of the machine's {schedule['worker_logical_cpus']} CPUs) "
                     if "worker_logical_cpus" in schedule else "") +
                  f"({'placed across groups' if schedule['group_placement'] else 'one group'})")
        if "rate_model" in schedule:
            source = "explicit" if cpu_rate_model is not None else "HARP-042 quiet-host default"
            method += f"; per-run seconds from the {source} {model['schema']} calibration"
        else:
            scalar_rate = (CPU_JOB_CELL_STEPS_PER_S_AT_16_THREADS * cell_steps_per_s_at_16_threads
                           / CELL_STEPS_PER_S_AT_16_THREADS)
            method += (f" at {scalar_rate:g} cell-steps/s per 16-thread run alone, sharing each group's physical cores "
                       "(calibrated on CUDA-1 fx_line and RS-5 NetC33_1, HARP-042)")
    if capture is not None and not cuda and model is not None and model["capture"] is not None:
        # The capture run under the model's own capture terms, alone after the scattering runs.
        term = model["capture"]
        capture_wall = term["seconds_per_step"] * capture["time_steps"] + term["seconds_per_cell_step"] * capture["cell_steps"]
        capture.update(cell_steps_per_second=capture["cell_steps"] / capture_wall, estimated_wall_s=capture_wall)
        seconds += capture_wall
        method += "; includes the field-capture run"
    elif capture is not None:
        # Without a fitted capture term, cost this final run at the single-run rate.
        capture.update(cell_steps_per_second=capture_speed,
                       estimated_wall_s=capture["cell_steps"] / capture_speed)
        seconds += capture["estimated_wall_s"]
        method += "; includes the field-capture run"
    if not cuda and model is not None and model["job_overhead_s"]:
        seconds += model["job_overhead_s"]
        method += f"; plus {model['job_overhead_s']:g} s fixed job overhead"
    if strict and problems:
        raise ValueError(problems[0])
    return {"method": method, "device": device, "device_inventory": device_info,
            "cpu_schedule": None if cuda else schedule,
            "grids": grids, "frequency_groups": groups,
            "number_of_runs": len(grids) * runs_per_mesh + (capture is not None),
            # On CUDA this stays the reference rate of one context (the fence's rate, which
            # callers compare with their setting); the wall time uses "wall_cell_steps_per_second".
            "cell_steps": cell_steps, "cell_steps_per_second": reference,
            "wall_cell_steps_per_second": speed,
            "cell_steps_per_second_at_16_threads": cell_steps_per_s_at_16_threads,
            "cell_steps_per_second_cuda": cell_steps_per_s_cuda,
            "throughput_measured_at_threads": None if cuda else 16, "cpu_threads": threads,
            "throughput_measured_at_cells": 3_128_000 if cuda else None,
            "capture": capture,
            "estimated_wall_s": seconds, "max_wall_s": wall,
            "exceeds_wall_limit": seconds > wall,
            "violations": problems, "admissible": not problems}
