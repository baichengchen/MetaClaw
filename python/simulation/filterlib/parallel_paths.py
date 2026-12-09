"""Strict three-path divider/combiner coupling-matrix networks.

This module composes the arbitrary-graph solver in :mod:`filterlib.branched`
with a production-facing data model for exactly three paths.  A path is an
ordered sequence of resonant modes between a common source divider and load
combiner.  Cross-couplings are undirected inter-path edges and may either be
free synthesis variables or pinned to an exact normalized coupling value.
"Arbitrary" describes which inter-path constraints a caller may request; it
does not imply that every numerical pin set realizes every transfer function.
Every requested case must pass the dense circuit-exact gate independently.

The retained Hydra-6 case groups six abstract resonant modes into three
two-mode paths.  It is a *circuit-exact* passive reciprocal network.  No
physical resonator assignment, geometry, or HFSS success is claimed here.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import math
from numbers import Integral, Real
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from . import response
from .artifact_io import ENCODING, artifact_identity
from .branched import BranchedResult, synthesize_topology
from .spec import FilterSpec
from .synthesis import SynthesisResult, generalized_chebyshev
from .response import polys_sparams


__all__ = [
    "CrossCoupling",
    "ThreePathTopology",
    "ThreePathResult",
    "ThreePathSynthesisError",
    "HYDRA6_TX_ZEROS",
    "HYDRA6_FIXED_CROSS_COUPLINGS",
    "make_three_path_topology",
    "hydra6_topology",
    "hydra6_initial_matrix",
    "hydra6_spec",
    "synthesize_three_path",
    "synthesize_hydra6",
    "three_path_sparameters",
    "strict_cascade_template",
    "cascade_negative_control",
]


TOPOLOGY_SCHEMA = "metaclaw.three-path-topology/2.0"
DESIGN_SCHEMA = "metaclaw.three-path-design/2.0"
_ACTIVE_EDGE_TOL = 1e-8
_EXACT_RESPONSE_TOL = 1e-6
_INTEGRITY_OMEGA = np.linspace(-3.0, 3.0, 1001)

HYDRA6_TX_ZEROS = (-2.4, -1.35, 1.55, 2.8)


def _strict_int(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer")
    return int(value)


def _finite_real(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite real number")
    return result


@dataclass(frozen=True, slots=True)
class CrossCoupling:
    """An undirected coupling between resonator nodes on different paths.

    ``value=None`` leaves the coupling free during topology synthesis.  A
    finite real value pins the normalized coupling exactly and excludes that
    edge from the optimizer.  ``required`` means the synthesized readback
    must remain nonzero above the module's active-edge tolerance.
    """

    nodes: tuple[int, int]
    value: Optional[float] = None
    required: bool = True

    def __post_init__(self) -> None:
        raw_nodes = self.nodes
        if not isinstance(raw_nodes, (tuple, list)) or len(raw_nodes) != 2:
            raise ValueError("CrossCoupling.nodes must contain exactly two integers")
        i = _strict_int(raw_nodes[0], "CrossCoupling.nodes[0]")
        j = _strict_int(raw_nodes[1], "CrossCoupling.nodes[1]")
        if i == j:
            raise ValueError("CrossCoupling cannot be a self-edge")
        object.__setattr__(self, "nodes", tuple(sorted((i, j))))
        if self.value is not None:
            object.__setattr__(
                self, "value", _finite_real(self.value, "CrossCoupling.value")
            )
        if not isinstance(self.required, (bool, np.bool_)):
            raise ValueError("CrossCoupling.required must be boolean")
        object.__setattr__(self, "required", bool(self.required))
        if self.required and self.value == 0.0:
            raise ValueError("a required fixed CrossCoupling cannot have value zero")


@dataclass(frozen=True, slots=True)
class ThreePathTopology:
    """Validated graph for a source divider, three paths, and load combiner."""

    path_lengths: tuple[int, int, int]
    source: int
    load: int
    paths: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    base_edges: frozenset[tuple[int, int]]
    cross_couplings: tuple[CrossCoupling, ...]
    node_labels: tuple[str, ...]

    def __post_init__(self) -> None:
        raw_lengths = self.path_lengths
        if not isinstance(raw_lengths, (tuple, list)) or len(raw_lengths) != 3:
            raise ValueError(
                "ThreePathTopology.path_lengths must contain exactly three integers"
            )
        lengths = tuple(
            _strict_int(value, f"ThreePathTopology.path_lengths[{index}]")
            for index, value in enumerate(raw_lengths)
        )
        if any(length < 1 for length in lengths):
            raise ValueError("every ThreePathTopology path length must be >= 1")
        source = _strict_int(self.source, "ThreePathTopology.source")
        load = _strict_int(self.load, "ThreePathTopology.load")
        order = sum(lengths)
        if source != 0 or load != order + 1:
            raise ValueError(
                "ThreePathTopology requires source=0 and load=order+1"
            )

        expected_paths = []
        next_node = 1
        for length in lengths:
            expected_paths.append(tuple(range(next_node, next_node + length)))
            next_node += length
        try:
            normalized_paths = tuple(
                tuple(
                    _strict_int(node, f"ThreePathTopology.paths[{path_index}]")
                    for node in path
                )
                for path_index, path in enumerate(self.paths)
            )
        except TypeError as exc:
            raise ValueError("ThreePathTopology.paths must contain three paths") from exc
        if normalized_paths != tuple(expected_paths):
            raise ValueError(
                "ThreePathTopology.paths must use the deterministic contiguous node allocation"
            )

        expected_base = set()
        for nodes in expected_paths:
            expected_base.add((source, nodes[0]))
            expected_base.update(
                (nodes[index], nodes[index + 1])
                for index in range(len(nodes) - 1)
            )
            expected_base.add((nodes[-1], load))
        try:
            raw_base_edges = tuple(self.base_edges)
        except TypeError as exc:
            raise ValueError("ThreePathTopology.base_edges must be an edge set") from exc
        normalized_base = set()
        for raw_edge in raw_base_edges:
            if not isinstance(raw_edge, (tuple, list)) or len(raw_edge) != 2:
                raise ValueError("ThreePathTopology.base_edges must contain two-node edges")
            i = _strict_int(raw_edge[0], "ThreePathTopology.base edge endpoint")
            j = _strict_int(raw_edge[1], "ThreePathTopology.base edge endpoint")
            if i == j:
                raise ValueError("ThreePathTopology base self-edge is not allowed")
            edge = tuple(sorted((i, j)))
            if edge in normalized_base:
                raise ValueError(f"ThreePathTopology repeats base edge {edge}")
            normalized_base.add(edge)
        if normalized_base != expected_base:
            raise ValueError(
                "ThreePathTopology.base_edges do not form the required divider/path/combiner graph"
            )

        try:
            normalized_cross = tuple(self.cross_couplings)
        except TypeError as exc:
            raise ValueError(
                "ThreePathTopology.cross_couplings must be an iterable"
            ) from exc
        node_to_path = {
            node: path_index
            for path_index, nodes in enumerate(expected_paths)
            for node in nodes
        }
        seen_cross = set()
        for index, coupling in enumerate(normalized_cross):
            if not isinstance(coupling, CrossCoupling):
                raise TypeError(
                    f"ThreePathTopology.cross_couplings[{index}] must be a CrossCoupling"
                )
            edge = coupling.nodes
            if edge in seen_cross:
                raise ValueError(f"duplicate undirected cross-coupling edge {edge}")
            seen_cross.add(edge)
            if edge[0] not in node_to_path or edge[1] not in node_to_path:
                raise ValueError(
                    f"cross-coupling edge {edge} must join resonator nodes 1..{order}"
                )
            if node_to_path[edge[0]] == node_to_path[edge[1]]:
                raise ValueError(
                    f"cross-coupling edge {edge} must join two different paths"
                )

        try:
            labels = tuple(self.node_labels)
        except TypeError as exc:
            raise ValueError("ThreePathTopology.node_labels must be a sequence") from exc
        if (
            len(labels) != order + 2
            or labels[0] != "S"
            or labels[-1] != "L"
            or any(not isinstance(label, str) or not label for label in labels)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError(
                "ThreePathTopology.node_labels must be unique nonempty labels from S to L"
            )

        object.__setattr__(self, "path_lengths", lengths)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "load", load)
        object.__setattr__(self, "paths", tuple(expected_paths))
        object.__setattr__(self, "base_edges", frozenset(expected_base))
        object.__setattr__(self, "cross_couplings", normalized_cross)
        object.__setattr__(self, "node_labels", labels)

    @property
    def order(self) -> int:
        return sum(self.path_lengths)

    @property
    def cross_edges(self) -> frozenset[tuple[int, int]]:
        return frozenset(coupling.nodes for coupling in self.cross_couplings)

    @property
    def edges(self) -> frozenset[tuple[int, int]]:
        return self.base_edges | self.cross_edges

    @property
    def fixed_couplings(self) -> dict[tuple[int, int], float]:
        return {
            coupling.nodes: float(coupling.value)
            for coupling in self.cross_couplings
            if coupling.value is not None
        }

    @property
    def required_edges(self) -> frozenset[tuple[int, int]]:
        required_cross = {
            coupling.nodes for coupling in self.cross_couplings if coupling.required
        }
        return self.base_edges | frozenset(required_cross)

    def to_payload(self) -> dict[str, Any]:
        path_payload = []
        for index, nodes in enumerate(self.paths):
            path_payload.append(
                {
                    "id": f"path_{index + 1}",
                    "nodes": list(nodes),
                    "mode_labels": [self.node_labels[node] for node in nodes],
                }
            )
        payload = {
            "schema": TOPOLOGY_SCHEMA,
            "encoding": ENCODING,
            "kind": "three_path_divider_combiner",
            "order": self.order,
            "node_count": self.order + 2,
            "source": self.source,
            "load": self.load,
            "path_lengths": list(self.path_lengths),
            "paths": path_payload,
            "node_labels": list(self.node_labels),
            "base_edges": [list(edge) for edge in sorted(self.base_edges)],
            "cross_couplings": [
                {
                    "nodes": list(coupling.nodes),
                    "value": coupling.value,
                    "fixed": coupling.value is not None,
                    "required": coupling.required,
                }
                for coupling in self.cross_couplings
            ],
            "edges": [list(edge) for edge in sorted(self.edges)],
            "fixed_couplings": [
                {"nodes": list(edge), "value": value}
                for edge, value in sorted(self.fixed_couplings.items())
            ],
            "graph_invariants": {
                "exactly_three_paths": True,
                "source_degree_from_base_graph": 3,
                "load_degree_from_base_graph": 3,
                "cross_edges_are_interpath": True,
                "direct_source_load_edge": False,
                "reciprocal_undirected_edges": True,
            },
        }
        payload["graph_sha256"] = artifact_identity(payload)
        return payload


def _readonly_float_array(value: Any) -> np.ndarray:
    """Return a bytes-backed float64 snapshot that cannot be made writable."""
    source = np.asarray(value)
    if np.iscomplexobj(source):
        raise ValueError("snapshot array must be real")
    canonical = np.ascontiguousarray(source, dtype="<f8")
    snapshot = np.frombuffer(canonical.tobytes(), dtype="<f8").reshape(canonical.shape)
    return snapshot


def _matrix_sha256(matrix: np.ndarray) -> str:
    canonical = np.ascontiguousarray(matrix, dtype="<f8")
    return sha256(canonical.tobytes()).hexdigest()


def _validate_topology_matrix(
    matrix: np.ndarray,
    topology: ThreePathTopology,
    *,
    enforce_claim: bool = True,
) -> dict[str, Any]:
    """Inspect topology, active edges, and fixed readback independently.

    Shape, numeric, symmetry, and port-diagonal errors are never admissible.
    ``enforce_claim=False`` retains a non-exact numerical candidate even when
    it violates graph-claim checks; the returned diagnostics record every
    such violation.  Response generation and evidence serialization always
    use the strict default.
    """
    expected = (topology.order + 2, topology.order + 2)
    if matrix.shape != expected:
        raise ValueError(
            f"coupling matrix shape {matrix.shape} does not match topology {expected}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("coupling matrix must contain finite real values")
    symmetric_error = float(np.max(np.abs(matrix - matrix.T)))
    if symmetric_error > 1e-12:
        raise ValueError("coupling matrix must be symmetric within 1e-12")
    if (
        abs(float(matrix[topology.source, topology.source])) > 1e-12
        or abs(float(matrix[topology.load, topology.load])) > 1e-12
    ):
        raise ValueError("source and load diagonal entries must be zero")
    direct_source_load_abs = abs(
        float(matrix[topology.source, topology.load])
    )

    allowed = np.zeros(expected, dtype=bool)
    for i, j in topology.edges:
        allowed[i, j] = allowed[j, i] = True
    resonators = np.arange(1, topology.order + 1)
    allowed[resonators, resonators] = True
    template_leakage = float(np.max(np.abs(matrix[~allowed])))

    inactive_required = [
        edge for edge in sorted(topology.required_edges)
        if abs(float(matrix[edge])) <= _ACTIVE_EDGE_TOL
    ]
    fixed_readback = []
    mismatched_pins = []
    for edge, requested in sorted(topology.fixed_couplings.items()):
        readback = float(matrix[edge])
        error = abs(readback - requested)
        fixed_readback.append(
            {
                "nodes": list(edge),
                "requested": float(requested),
                "readback": readback,
                "abs_error": float(error),
            }
        )
        if error > 1e-12:
            mismatched_pins.append((edge, requested, readback))

    claim_violations = []
    if direct_source_load_abs > 1e-12:
        claim_violations.append("direct_source_load_bypass")
    if template_leakage > 1e-12:
        claim_violations.append("off_template_leakage")
    if inactive_required:
        claim_violations.append("inactive_required_edges")
    if mismatched_pins:
        claim_violations.append("fixed_coupling_mismatch")
    checks = {
        "direct_source_load_abs": direct_source_load_abs,
        "template_leakage_max_abs": template_leakage,
        "symmetric_max_abs_error": symmetric_error,
        "inactive_required_edges": [list(edge) for edge in inactive_required],
        "all_required_edges_active": not inactive_required,
        "fixed_coupling_readback": fixed_readback,
        "fixed_coupling_max_abs_error": max(
            (item["abs_error"] for item in fixed_readback), default=0.0
        ),
        "fixed_couplings_preserved": not mismatched_pins,
        "topology_claim_valid": not claim_violations,
        "claim_violations": claim_violations,
    }
    if not enforce_claim:
        return checks
    if direct_source_load_abs > 1e-12:
        raise ValueError("direct source-load bypass is forbidden by this topology")
    if template_leakage > 1e-12:
        raise ValueError(
            f"coupling matrix has off-template leakage {template_leakage:.3e}"
        )
    if inactive_required:
        raise ValueError(
            f"coupling matrix collapses required topology edges {inactive_required}"
        )
    if mismatched_pins:
        edge, requested, readback = mismatched_pins[0]
        raise ValueError(
            f"coupling matrix fixed pin {edge} readback {readback:.16g} "
            f"does not match {requested:.16g}"
        )
    return checks


@dataclass(frozen=True, slots=True)
class ThreePathResult:
    """Composed graph, polynomial synthesis, and fitted coupling matrix."""

    topology: ThreePathTopology
    synthesis: SynthesisResult
    fit: BranchedResult
    graph: dict[str, Any]
    _matrix: np.ndarray = field(init=False, repr=False)
    _matrix_sha256: str = field(init=False, repr=False)
    _diagnostics_snapshot: dict[str, Any] = field(init=False, repr=False)
    _design_log_snapshot: tuple = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.topology, ThreePathTopology):
            raise TypeError("ThreePathResult.topology must be a ThreePathTopology")
        if not isinstance(self.synthesis, SynthesisResult):
            raise TypeError("ThreePathResult.synthesis must be a SynthesisResult")
        if not isinstance(self.fit, BranchedResult):
            raise TypeError("ThreePathResult.fit must be a BranchedResult")
        expected_graph = self.topology.to_payload()
        if self.graph != expected_graph:
            raise ValueError("ThreePathResult.graph does not match its topology")

        matrix = _readonly_float_array(self.fit.M)
        topology_checks = _validate_topology_matrix(
            matrix,
            self.topology,
            enforce_claim=False,
        )
        diagnostics_snapshot = deepcopy(self.fit.diagnostics)
        diagnostics_snapshot.setdefault("three_path_result_snapshot", {}).update(
            {
                "matrix_sha256": _matrix_sha256(matrix),
                "topology_checks": topology_checks,
                "circuit_exact": bool(self.fit.exact),
                "promoted_exact": bool(self.fit.exact)
                and bool(topology_checks["topology_claim_valid"]),
            }
        )
        frozen_fit = BranchedResult(
            M=matrix,
            residual=float(self.fit.residual),
            exact=bool(self.fit.exact),
            template_name=str(self.fit.template_name),
            n_converged=int(self.fit.n_converged),
            design_log=list(self.fit.design_log),
            diagnostics=deepcopy(diagnostics_snapshot),
        )
        object.__setattr__(self, "fit", frozen_fit)
        object.__setattr__(self, "graph", deepcopy(expected_graph))
        object.__setattr__(self, "_matrix", matrix)
        object.__setattr__(self, "_matrix_sha256", _matrix_sha256(matrix))
        object.__setattr__(self, "_diagnostics_snapshot", diagnostics_snapshot)
        object.__setattr__(self, "_design_log_snapshot", tuple(self.fit.design_log))

    @property
    def M(self) -> np.ndarray:
        return self._matrix

    @property
    def exact(self) -> bool:
        """Whether both the response fit and strict topology claim are exact."""
        return self.circuit_exact and self.topology_claim_valid

    @property
    def circuit_exact(self) -> bool:
        """Whether the numerical response fit meets the dense exactness gate."""
        return bool(self.fit.exact)

    @property
    def topology_claim_valid(self) -> bool:
        """Whether the snapshotted matrix satisfies every graph claim."""
        snapshot = self._diagnostics_snapshot["three_path_result_snapshot"]
        return bool(snapshot["topology_checks"]["topology_claim_valid"])

    @property
    def residual(self) -> float:
        return self.fit.residual

    @property
    def diagnostics(self) -> dict[str, Any]:
        return deepcopy(self._diagnostics_snapshot)

    @property
    def design_log(self) -> list:
        return list(self._design_log_snapshot)

    @property
    def fixed_couplings(self) -> dict[tuple[int, int], float]:
        return self.topology.fixed_couplings

    def validate_integrity(self) -> dict[str, Any]:
        """Recompute matrix, topology, pin, and target-response evidence."""
        if self.fit.M is not self._matrix:
            raise ValueError("ThreePathResult.fit.M no longer references its frozen snapshot")
        if self.graph != self.topology.to_payload():
            raise ValueError("ThreePathResult.graph was modified after construction")
        matrix_hash = _matrix_sha256(self._matrix)
        if matrix_hash != self._matrix_sha256:
            raise ValueError("ThreePathResult matrix snapshot hash mismatch")
        topology_checks = _validate_topology_matrix(self._matrix, self.topology)
        matrix_response = response.cm_sparams(self._matrix, _INTEGRITY_OMEGA)
        polynomial_response = polys_sparams(self.synthesis, _INTEGRITY_OMEGA)
        dense_residual = float(
            max(
                np.max(np.abs(matrix_response["S11"] + polynomial_response["S11"])),
                np.max(np.abs(matrix_response["S21"] + polynomial_response["S21"])),
            )
        )
        independently_exact = dense_residual < _EXACT_RESPONSE_TOL
        if bool(self.fit.exact) != independently_exact:
            raise ValueError(
                "ThreePathResult cached exact flag disagrees with independent response check"
            )
        cached_residual = float(self.fit.residual)
        if not math.isclose(
            cached_residual,
            dense_residual,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "ThreePathResult cached residual disagrees with independent response check"
            )
        return {
            "matrix_sha256": matrix_hash,
            "graph_sha256": self.graph["graph_sha256"],
            "dense_complex_response_residual": dense_residual,
            "circuit_exact": independently_exact,
            "exact_tolerance": _EXACT_RESPONSE_TOL,
            "topology": topology_checks,
        }

    def to_payload(self) -> dict[str, Any]:
        integrity = self.validate_integrity()
        coupling_records = []
        fixed = self.topology.fixed_couplings
        required = self.topology.required_edges
        for edge in sorted(self.topology.edges):
            i, j = edge
            coupling_records.append(
                {
                    "nodes": [i, j],
                    "kind": (
                        "cross" if edge in self.topology.cross_edges else "base"
                    ),
                    "value": float(self.M[i, j]),
                    "fixed": edge in fixed,
                    "requested_value": fixed.get(edge),
                    "required": edge in required,
                    "active": abs(float(self.M[i, j])) > _ACTIVE_EDGE_TOL,
                }
            )
        payload = {
            "schema": DESIGN_SCHEMA,
            "encoding": ENCODING,
            "graph": deepcopy(self.graph),
            "coupling_matrix": self.M.tolist(),
            "couplings": coupling_records,
            "fit": {
                "circuit_exact": integrity["circuit_exact"],
                "verification_residual": integrity["dense_complex_response_residual"],
                "template_name": self.fit.template_name,
                "n_converged": self.fit.n_converged,
                "diagnostics": self.diagnostics,
                "design_log": self.design_log,
            },
            "integrity": integrity,
            "fidelity": {
                "circuit_response": (
                    "circuit_exact" if integrity["circuit_exact"] else "not_exact"
                ),
                "physical_mapping": "not_provided",
                "full_wave_validation": "not_run",
                "geometry_performance_claim": False,
            },
        }
        payload["design_sha256"] = artifact_identity(payload)
        return payload


class ThreePathSynthesisError(RuntimeError):
    """Fail-closed error that retains the non-exact numerical evidence."""

    def __init__(self, message: str, result: ThreePathResult):
        super().__init__(message)
        self.result = result


def make_three_path_topology(
    path_lengths: Sequence[int] = (2, 2, 2),
    cross_couplings: Iterable[CrossCoupling] = (),
) -> ThreePathTopology:
    """Create a strict source-divider / three-path / load-combiner graph.

    Resonator nodes are allocated contiguously by path.  For ``(2,2,2)``:
    source=0, paths=(1,2)/(3,4)/(5,6), and load=7.  Cross-coupling node
    pairs must refer to different paths; source/load and same-path shortcuts
    are rejected.
    """
    if isinstance(path_lengths, (str, bytes)):
        raise ValueError("path_lengths must contain exactly three positive integers")
    try:
        raw_lengths = tuple(path_lengths)
    except TypeError as exc:
        raise ValueError(
            "path_lengths must contain exactly three positive integers"
        ) from exc
    if len(raw_lengths) != 3:
        raise ValueError("path_lengths must contain exactly three positive integers")
    lengths = tuple(
        _strict_int(value, f"path_lengths[{index}]")
        for index, value in enumerate(raw_lengths)
    )
    if any(length < 1 for length in lengths):
        raise ValueError("every path length must be >= 1")

    source = 0
    paths = []
    next_node = 1
    for length in lengths:
        nodes = tuple(range(next_node, next_node + length))
        paths.append(nodes)
        next_node += length
    load = next_node

    base_edges = set()
    for nodes in paths:
        base_edges.add((source, nodes[0]))
        base_edges.update((nodes[index], nodes[index + 1])
                          for index in range(len(nodes) - 1))
        base_edges.add((nodes[-1], load))

    node_to_path = {
        node: path_index
        for path_index, nodes in enumerate(paths)
        for node in nodes
    }
    try:
        supplied_cross = tuple(cross_couplings)
    except TypeError as exc:
        raise ValueError("cross_couplings must be an iterable") from exc
    normalized_cross = []
    seen = set()
    for index, coupling in enumerate(supplied_cross):
        if not isinstance(coupling, CrossCoupling):
            raise TypeError(
                f"cross_couplings[{index}] must be a CrossCoupling instance"
            )
        edge = coupling.nodes
        if edge in seen:
            raise ValueError(f"duplicate undirected cross-coupling edge {edge}")
        seen.add(edge)
        if edge[0] not in node_to_path or edge[1] not in node_to_path:
            raise ValueError(
                f"cross-coupling edge {edge} must join resonator nodes 1..{load - 1}"
            )
        if node_to_path[edge[0]] == node_to_path[edge[1]]:
            raise ValueError(
                f"cross-coupling edge {edge} must join two different paths"
            )
        normalized_cross.append(coupling)

    labels = ["S"]
    hydra_labels = (("Ax", "Ay"), ("Bx", "By"), ("Cx", "Cy"))
    for path_index, nodes in enumerate(paths):
        for mode_index, _ in enumerate(nodes):
            if lengths == (2, 2, 2):
                labels.append(hydra_labels[path_index][mode_index])
            else:
                labels.append(f"P{path_index + 1}.M{mode_index + 1}")
    labels.append("L")
    topology = ThreePathTopology(
        path_lengths=lengths,
        source=source,
        load=load,
        paths=tuple(paths),
        base_edges=frozenset(base_edges),
        cross_couplings=tuple(normalized_cross),
        node_labels=tuple(labels),
    )
    # Internal construction assertions are retained as runtime fail-closed
    # checks because this object crosses YAML/API boundaries.
    if len(topology.edges) != len(base_edges) + len(normalized_cross):
        raise RuntimeError("three-path topology edge accounting failed")
    if sum(edge[0] == source or edge[1] == source for edge in base_edges) != 3:
        raise RuntimeError("three-path source divider does not have degree three")
    if sum(edge[0] == load or edge[1] == load for edge in base_edges) != 3:
        raise RuntimeError("three-path load combiner does not have degree three")
    return topology


HYDRA6_FIXED_CROSS_COUPLINGS = (
    CrossCoupling((2, 4), +0.2838156675243346, required=True),
    CrossCoupling((2, 6), -0.2034286500669322, required=True),
    CrossCoupling((4, 6), -0.5720057886111216, required=True),
)

_HYDRA6_INITIAL_MATRIX = np.array(
    [
        [0.0, -0.21637168347192076, 0.0, -0.8250333417968564, 0.0,
         -0.5112211538148578, 0.0, 0.0],
        [-0.21637168347192076, -0.8213515567080615, 0.7555074280333827,
         0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.7555074280333827, 0.5738640856677514, 0.0,
         0.2838156675243346, 0.0, -0.2034286500669322,
         0.7744756943406302],
        [-0.8250333417968564, 0.0, 0.0, -0.35884988344756114,
         -0.5770551932060979, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.2838156675243346, -0.5770551932060979,
         -0.012824979059394753, 0.0, -0.5720057886111216,
         0.10453431330677794],
        [-0.5112211538148578, 0.0, 0.0, 0.0, 0.0,
         1.0657708987494379, -0.19274733556935167, 0.0],
        [0.0, 0.0, -0.2034286500669322, 0.0, -0.5720057886111216,
         -0.19274733556935167, -0.3356575511330644,
         0.6149014269050324],
        [0.0, 0.0, 0.7744756943406302, 0.0, 0.10453431330677794,
         0.0, 0.6149014269050324, 0.0],
    ],
    dtype=float,
)
_HYDRA6_INITIAL_MATRIX.setflags(write=False)


def hydra6_topology() -> ThreePathTopology:
    """Return the pinned three-two-mode-path Hydra-6 circuit graph."""
    return make_three_path_topology((2, 2, 2), HYDRA6_FIXED_CROSS_COUPLINGS)


def hydra6_initial_matrix() -> np.ndarray:
    """Return a writable copy of the deterministic circuit-exact seed."""
    return _HYDRA6_INITIAL_MATRIX.copy()


def hydra6_spec() -> FilterSpec:
    """Canonical blocker-rejection benchmark specification."""
    return FilterSpec(
        f0_hz=2.44e9,
        bw_hz=200e6,
        order=6,
        return_loss_db=20.0,
        tx_zeros=list(HYDRA6_TX_ZEROS),
        topology="parallel_3x2_6",
        technology="lumped",
        substrate=None,
        z0=50.0,
    )


def _validate_spec_for_topology(spec: Any, topology: ThreePathTopology) -> None:
    if not isinstance(topology, ThreePathTopology):
        raise TypeError("topology must be a ThreePathTopology")
    order = _strict_int(getattr(spec, "order", None), "spec.order")
    if order != topology.order:
        raise ValueError(
            f"spec.order={order} does not match topology order {topology.order}"
        )
    f0 = _finite_real(getattr(spec, "f0_hz", None), "spec.f0_hz")
    bw = _finite_real(getattr(spec, "bw_hz", None), "spec.bw_hz")
    rl = _finite_real(
        getattr(spec, "return_loss_db", None), "spec.return_loss_db"
    )
    if f0 <= 0.0 or bw <= 0.0 or bw >= f0:
        raise ValueError("spec must satisfy 0 < bw_hz < f0_hz")
    if rl <= 0.0:
        raise ValueError("spec.return_loss_db must be positive")
    zeros = getattr(spec, "tx_zeros", None)
    if isinstance(zeros, (str, bytes)) or zeros is None:
        raise ValueError("spec.tx_zeros must be a sequence")
    for index, value in enumerate(zeros):
        _finite_real(value, f"spec.tx_zeros[{index}]")


def synthesize_three_path(
    spec: Any,
    topology: Optional[ThreePathTopology] = None,
    *,
    n_starts: int = 64,
    seed: int = 0,
    initial_matrix=None,
    require_exact: bool = True,
) -> ThreePathResult:
    """Synthesize and verify a three-path topology.

    ``topology=None`` selects the pinned Hydra-6 graph.  Non-exact fits and
    required edges that collapse to zero raise :class:`ThreePathSynthesisError`
    by default, while retaining the numerical result on ``exc.result``.
    """
    using_default_hydra = topology is None
    chosen = hydra6_topology() if using_default_hydra else topology
    if using_default_hydra and initial_matrix is None:
        initial_matrix = hydra6_initial_matrix()
    _validate_spec_for_topology(spec, chosen)
    if not isinstance(require_exact, (bool, np.bool_)):
        raise ValueError("require_exact must be boolean")
    synth = generalized_chebyshev(
        int(spec.order), float(spec.return_loss_db), list(spec.tx_zeros)
    )
    fit = synthesize_topology(
        synth,
        chosen.edges,
        n_starts=n_starts,
        seed=seed,
        fixed_couplings=chosen.fixed_couplings,
        initial_matrix=initial_matrix,
    )
    inactive = [
        edge for edge in sorted(chosen.required_edges)
        if abs(float(fit.M[edge])) <= _ACTIVE_EDGE_TOL
    ]
    fit.diagnostics["three_path"] = {
        "graph_sha256": chosen.to_payload()["graph_sha256"],
        "required_edge_tolerance": _ACTIVE_EDGE_TOL,
        "required_edge_count": len(chosen.required_edges),
        "inactive_required_edges": [list(edge) for edge in inactive],
        "all_required_edges_active": not inactive,
        "three_paths_active": all(
            all(abs(float(fit.M[edge])) > _ACTIVE_EDGE_TOL
                for edge in chosen.base_edges
                if node in edge)
            for path in chosen.paths
            for node in path
        ),
    }
    result = ThreePathResult(
        topology=chosen,
        synthesis=synth,
        fit=fit,
        graph=chosen.to_payload(),
    )
    if bool(require_exact) and (not fit.exact or inactive):
        reasons = []
        if not fit.exact:
            reasons.append(
                f"dense response residual {fit.residual:.3e} exceeds 1e-6"
            )
        if inactive:
            reasons.append(f"inactive required edges: {inactive}")
        raise ThreePathSynthesisError(
            "three-path synthesis failed closed: " + "; ".join(reasons),
            result,
        )
    return result


def synthesize_hydra6(
    spec: Optional[Any] = None,
    *,
    n_starts: int = 8,
    seed: int = 0,
    require_exact: bool = True,
) -> ThreePathResult:
    """Synthesize the pinned Hydra-6 benchmark from its exact retained seed."""
    chosen_spec = hydra6_spec() if spec is None else spec
    return synthesize_three_path(
        chosen_spec,
        hydra6_topology(),
        n_starts=n_starts,
        seed=seed,
        initial_matrix=hydra6_initial_matrix(),
        require_exact=require_exact,
    )


def three_path_sparameters(
    matrix_or_result: Any,
    f_hz: Sequence[float],
    f0_hz: float,
    bw_hz: float,
    *,
    qu: Optional[float] = None,
    topology: Optional[ThreePathTopology] = None,
) -> dict[str, Any]:
    """Evaluate two-port response plus reciprocity/passivity diagnostics.

    A :class:`ThreePathResult` carries its topology automatically.  Callers
    supplying a raw matrix should also pass ``topology=`` when topology
    leakage, direct-bypass, and required-edge checks are part of the claim.
    """
    if isinstance(matrix_or_result, ThreePathResult):
        result_integrity = matrix_or_result.validate_integrity()
        matrix_value = matrix_or_result.M
        target_fit_exact = result_integrity["circuit_exact"]
        if topology is not None and topology != matrix_or_result.topology:
            raise ValueError("topology does not match the supplied ThreePathResult")
        validated_topology = matrix_or_result.topology
    else:
        result_integrity = None
        matrix_value = matrix_or_result
        target_fit_exact = None
        validated_topology = topology
    if validated_topology is not None and not isinstance(
        validated_topology, ThreePathTopology
    ):
        raise TypeError("topology must be a ThreePathTopology")
    raw_matrix = np.asarray(matrix_value)
    if np.iscomplexobj(raw_matrix):
        raise ValueError("coupling matrix must be real")
    try:
        matrix = np.asarray(matrix_value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("coupling matrix must contain finite real values") from exc
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 5:
        raise ValueError("coupling matrix must be a square three-path N+2 matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("coupling matrix must contain finite real values")
    symmetric_error = float(np.max(np.abs(matrix - matrix.T)))
    if symmetric_error > 1e-12:
        raise ValueError("coupling matrix must be symmetric within 1e-12")
    if abs(float(matrix[0, 0])) > 1e-12 or abs(float(matrix[-1, -1])) > 1e-12:
        raise ValueError("source and load diagonal entries must be zero")

    template_leakage = None
    inactive_required = []
    fixed_readback = []
    if validated_topology is not None:
        topology_checks = _validate_topology_matrix(matrix, validated_topology)
        template_leakage = topology_checks["template_leakage_max_abs"]
        inactive_required = topology_checks["inactive_required_edges"]
        fixed_readback = topology_checks["fixed_coupling_readback"]

    frequencies = np.asarray(f_hz, dtype=float)
    if frequencies.ndim != 1 or frequencies.size < 2:
        raise ValueError("f_hz must contain at least two frequencies")
    if not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0.0):
        raise ValueError("f_hz must contain finite positive frequencies")
    if np.any(np.diff(frequencies) <= 0.0):
        raise ValueError("f_hz must be strictly increasing")
    f0 = _finite_real(f0_hz, "f0_hz")
    bandwidth = _finite_real(bw_hz, "bw_hz")
    if f0 <= 0.0 or bandwidth <= 0.0 or bandwidth >= f0:
        raise ValueError("response must satisfy 0 < bw_hz < f0_hz")
    q_value = None
    if qu is not None:
        q_value = _finite_real(qu, "qu")
        if q_value <= 0.0:
            raise ValueError("qu must be positive")

    values = response.cm_sparams_bandpass(
        matrix, frequencies, f0, bandwidth, qu=q_value
    )
    values["S12"] = values["S21"].copy()
    scattering = np.empty((frequencies.size, 2, 2), dtype=complex)
    scattering[:, 0, 0] = values["S11"]
    scattering[:, 0, 1] = values["S12"]
    scattering[:, 1, 0] = values["S21"]
    scattering[:, 1, 1] = values["S22"]
    singular_values = np.linalg.svd(scattering, compute_uv=False)
    max_singular = float(np.max(singular_values))
    reciprocity_error = float(np.max(np.abs(values["S12"] - values["S21"])))
    identity = np.eye(2, dtype=complex)
    gram = np.swapaxes(scattering.conj(), 1, 2) @ scattering
    unitarity_error = float(np.max(np.abs(gram - identity))) if qu is None else None
    phase = np.unwrap(np.angle(values["S21"]))
    group_delay = -np.gradient(phase, 2.0 * np.pi * frequencies)
    values["group_delay_s"] = group_delay
    values["diagnostics"] = {
        "matrix_shape": list(matrix.shape),
        "matrix_symmetric_max_abs_error": symmetric_error,
        "target_fit_circuit_exact": target_fit_exact,
        "topology_validated": validated_topology is not None,
        "topology_template_leakage_max_abs": template_leakage,
        "inactive_required_edges": [list(edge) for edge in inactive_required],
        "fixed_coupling_readback": fixed_readback,
        "result_integrity": result_integrity,
        "reciprocity_max_abs_error": reciprocity_error,
        "max_scattering_singular_value": max_singular,
        "passive": max_singular <= 1.0 + 1e-10,
        "loss_model": "lossless" if qu is None else "uniform_unloaded_q",
        "qu": q_value,
        "lossless_unitarity_max_abs_error": unitarity_error,
        "group_delay_min_s": float(np.min(group_delay)),
        "group_delay_max_s": float(np.max(group_delay)),
    }
    values["evidence_scope"] = (
        "circuit_exact_target_verified"
        if target_fit_exact is True
        else "circuit_response_for_supplied_matrix"
    )
    values["full_wave_validated"] = False
    return values


def strict_cascade_template(order: int) -> frozenset[tuple[int, int]]:
    """Nearest-neighbor S-1-...-N-L control topology for an equal order."""
    normalized = _strict_int(order, "order")
    if normalized < 1:
        raise ValueError("order must be >= 1")
    return frozenset((node, node + 1) for node in range(normalized + 1))


def cascade_negative_control(
    spec: Any,
    *,
    n_starts: int = 8,
    seed: int = 0,
) -> BranchedResult:
    """Fit the same target on a strict equal-order nearest-neighbor cascade."""
    order = _strict_int(getattr(spec, "order", None), "spec.order")
    synth = generalized_chebyshev(
        order, float(spec.return_loss_db), list(spec.tx_zeros)
    )
    return synthesize_topology(
        synth,
        strict_cascade_template(order),
        n_starts=n_starts,
        seed=seed,
    )
