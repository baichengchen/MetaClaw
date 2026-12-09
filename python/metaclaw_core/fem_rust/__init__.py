"""Public thin client for the Rust finite-element worker."""

from .client import (
    SCHEMA_REQUEST,
    FemWorkerError,
    assemble_operator,
    cavity_eigen,
    driven_ports,
    find_worker,
    mesh_structured,
    read_mesh_npz,
    read_operator_npz,
    run,
    waveguide_modes,
)

__all__ = [
    "SCHEMA_REQUEST",
    "FemWorkerError",
    "assemble_operator",
    "cavity_eigen",
    "driven_ports",
    "find_worker",
    "mesh_structured",
    "read_mesh_npz",
    "read_operator_npz",
    "run",
    "waveguide_modes",
]
