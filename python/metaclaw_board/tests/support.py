"""Fixed test inputs replacing the kit's machine-local configuration."""
import copy

HARP_SETTINGS = {
    "max_cell_mm": 0.5,
    "duration_ns": 1.0,
    "air_padding_mm": 0.5,
    "pml_cells": 4,
    "cpu_threads": 16,
    "max_wall_s": 3600,
    "memory_limit_mb": 4096,
    "device": "cpu",
    "dielectric_loss": "lossless",
    "solve_band_hz": [1e8, 2e10],
}


def settings():
    return copy.deepcopy(HARP_SETTINGS)


def capabilities():
    return {"orthogonal_only": True, "planar_only": True, "conductor": "pec"}
