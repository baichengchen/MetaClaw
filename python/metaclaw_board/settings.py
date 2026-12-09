"""Portable Board Studio defaults; no executable, machine path or host budget.

``max_cell_mm`` retains the kit setting's name but is a *count of cells through
the substrate* here. The service converts it to millimetres for the native
request. Wall time and artifact budgets must always come from the host.
"""
from copy import deepcopy

SCHEMA = "metaclaw.board-worker/1"
PLANNER_VERSION = "board-plan-1"
MAX_REQUEST_BYTES = 32 << 20     # UP-1; the RX32 board (rx32_board.kicad_pcb, 8 copper layers, 2,202 footprints) was 9.1 MB on 2026-11-17
MAX_REQUEST_LINE_BYTES = 48 << 20  # 32 MiB is 44,739,244 bytes of base64, plus bounded envelope
MAX_RESPONSE_BYTES = 64 << 20     # shared host pipe reader admits 96 MiB lines
MAX_PLAN_BYTES = 4 << 20
MAX_PROJECT_BYTES = 4 << 20       # a board's .kicad_pro (JSON); rx32_board.kicad_pro was 8.5 kB on 2026-11-17
REQUEST_TIMEOUT_SECONDS = 120
CACHE_SIZE = 16
CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024
# JSON body, base64 text, and outgoing encoded line can coexist during a reply.
REPLY_WORKSPACE_BYTES = 4 * MAX_RESPONSE_BYTES
# Used for pre-admission and as a fallback when private commit is unavailable.
BOARD_MEMORY_MULTIPLIER = 34
MAX_ANALYTICAL_WORKSPACE_BYTES = 256 << 20
MODEL = "analytical-line-estimate"
MODEL_DESCRIPTION = "An ideal transmission-line model, not a field solve."

VIEWER_DEFAULTS = {"f_min": 1.0e8, "f_max": 2.0e10, "n_points": 201}
HARP_DEFAULTS = {
    "device": "cuda:0",
    "max_cell_mm": 6,
    "duration_ns": 0.6,
    "decay_window_factor": 2.5,
    "air_padding_mm": 1.0,
    "pml_cells": 8,
    "cpu_threads": 16,
    "memory_limit_mb": 65536,
    "dielectric_loss": "lossless",
    "merge_below_mm": 0.02,
    "cell_steps_per_s_at_16_threads": 2.8e7,
    "cell_steps_per_s_cuda": 1.46e8,
    "solve_band_hz": [1.0e8, 2.0e10],
}


def defaults():
    """A fresh settings tree; callers cannot mutate later requests' defaults."""
    return {"viewer": deepcopy(VIEWER_DEFAULTS), "harp": {"settings": deepcopy(HARP_DEFAULTS)}}
