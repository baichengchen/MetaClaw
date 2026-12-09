"""Unit-cell label-factory contracts and critic (UC-002, proposal 2026-09-14).

Solver-neutral and dependency-free. Importing this package never launches a
solver, opens a project, probes a license or computes a digest. Records carry
the identities the canonical HFSS route already computes; plan approval is
voided by field-by-field comparison, not by a hash.
"""

__all__ = ["contracts", "critic"]
