"""Arbitrary-topology coupling-matrix synthesis by constrained optimization.

This module synthesizes an N+2 coupling matrix confined to an *arbitrary*
prescribed topology (any graph over source, resonators, load) that reproduces
a generalized-Chebyshev characteristic, including truly branched networks
such as Cameron's extended-box section (two parallel 2-resonator paths) and
multi-branch divider/combiner structures.  This is a MetaClaw capability
claim, not a universal claim about every commercial tool or version; the
repository's Nuhertz capability matrix separately records what the locally
installed 2024 R2 route can and cannot automate.

Method: multi-start constrained least squares.  The free variables are the
off-diagonal couplings on the template edges plus the N resonator
self-couplings M_ii (needed for asymmetric responses; M_SS = M_LL = 0
always).  The residual is the concatenated real+imag parts of the S11 and
S21 differences between cm_sparams(M) and the polynomial ground truth on a
241-point grid over omega in [-3, 3], with an analytic Jacobian
(dA^-1 = -A^-1 dA A^-1).  Multi-start = projection of the folded canonical
matrix onto the template, perturbed copies of it, and random matrices --
deterministic for a given seed.

Sign/phase convention (pinned, see synthesis.py docstring): every N+2
coupling matrix under the pinned evaluation formulas satisfies
S_cm == -S_poly identically (exact 180-degree reference-plane rotation at
both ports), so the fit target is -polys_sparams(synth, omega).  Magnitudes
are unaffected.

Realizability physics: the *minimum path rule* (Cameron/Kudsia/Mansour
ch. 10) bounds the number of finite transmission zeros a topology can
realize: nfz_max = N - n_min, where n_min is the number of resonators on
the shortest source-to-load path through the graph.  synthesize_topology
logs this bound and realizability_scan maps out which (zero pattern,
template) pairs are exactly realizable -- the rule gives an upper bound
only; the scan gives the numerical ground truth.

Fidelity label: circuit-exact.  A result with exact=True reproduces the
synthesis polynomials' S-parameters to < 1e-6 (max abs complex error) on a
dense 1001-point verification grid, i.e. it is the same rational function
to within numerical optimization tolerance.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from numbers import Integral, Real

import numpy as np
from scipy.optimize import least_squares

from .synthesis import (SynthesisResult, generalized_chebyshev,
                        transversal_matrix, rotate_to_folded, folded_template)
from .response import polys_sparams


__all__ = [
    "TOPOLOGY_TEMPLATES",
    "BranchedResult",
    "transversal_template",
    "topology_diagnostics",
    "synthesize_topology",
    "realizability_scan",
    "scan_table",
]


def _edges_from_mask(T: np.ndarray) -> frozenset:
    """Strictly-upper-triangular edge set from a boolean allowed-nonzero mask."""
    n = T.shape[0]
    return frozenset((i, j) for i in range(n) for j in range(i + 1, n) if T[i, j])


def transversal_template(N: int, include_sl: bool = False) -> frozenset:
    """Transversal topology for any order N: source and load couple to every
    resonator; no inter-resonator couplings.  include_sl adds the direct
    source-load coupling needed for fully canonical (nfz == N) responses."""
    N = int(N)
    if N < 1:
        raise ValueError("N must be >= 1")
    edges = {(0, k) for k in range(1, N + 1)} | {(k, N + 1) for k in range(1, N + 1)}
    if include_sl:
        edges.add((0, N + 1))
    return frozenset(edges)


#: Named topology templates as frozensets of undirected edges (i, j), i < j,
#: over node indices 0 = source, 1..N = resonators, N+1 = load.
TOPOLOGY_TEMPLATES: dict = {
    # Cameron extended-box / box-section quadruplet: two parallel
    # 2-resonator paths 1-2-4 and 1-3-4 between the input resonator 1 and
    # output resonator 4.  A TRUE branched network (no main-line ladder).
    # Minimum path rule: shortest S-L path has 3 resonators -> at most one
    # finite TZ, realized asymmetrically via the resonator self-couplings.
    "extended_box_4": frozenset({(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5)}),
    # Source feeds three parallel 2-resonator branches (1-2, 3-4, 5-6)
    # that recombine at the load: a literal 3-to-1 divider feeding parallel
    # paths.  Shortest S-L path has 2 resonators -> at most 4 finite TZs.
    "parallel_3x2_6": frozenset({(0, 1), (0, 3), (0, 5), (1, 2), (3, 4), (5, 6),
                                 (2, 7), (4, 7), (6, 7)}),
    # Canonical folded form for N = 4 (regression against rotate_to_folded):
    # main line S-1-2-3-4-L plus cross-couplings (1,4) and (2,4).
    "folded_4": _edges_from_mask(folded_template(4)),
    # Transversal for common orders (transversal_template generates any N).
    "transversal_4": transversal_template(4),
    "transversal_6": transversal_template(6),
    # Deliberately impossible regression control: the source is isolated.
    # This is public so scans and demos can retain a named, reproducible
    # failure rather than silently dropping an inconvenient scan result.
    "negative_disconnected_4": frozenset({(1, 2), (1, 3), (2, 4),
                                            (3, 4), (4, 5)}),
}


@dataclass
class BranchedResult:
    M: np.ndarray            # (N+2)x(N+2) real symmetric coupling matrix
    residual: float          # max abs complex S-diff on the dense check grid
    exact: bool              # residual < 1e-6 (circuit-exact reproduction)
    template_name: str
    n_converged: int         # number of starts that reached exact
    design_log: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


_EXACT_TOL = 1e-6
_OMEGA_FIT = np.linspace(-3.0, 3.0, 241)
_OMEGA_CHECK = np.linspace(-3.0, 3.0, 1001)


def _resolve_template(template, N: int):
    """Return (edge list sorted, template_name) for a name or an edge set."""
    if isinstance(template, str):
        if template == "transversal":
            edges = transversal_template(N)
        elif template in TOPOLOGY_TEMPLATES:
            edges = TOPOLOGY_TEMPLATES[template]
        else:
            raise ValueError(f"unknown topology template: {template!r} "
                             f"(known: {sorted(TOPOLOGY_TEMPLATES)} or 'transversal')")
        name = template
    else:
        try:
            normalized = []
            for edge in template:
                if len(edge) != 2:
                    raise ValueError(f"template edge {edge!r} must contain two nodes")
                i, j = map(int, edge)
                if i == j:
                    raise ValueError(f"template self-edge {(i, j)} is not allowed")
                normalized.append(tuple(sorted((i, j))))
            edges = frozenset(normalized)
        except TypeError as exc:
            raise ValueError("template must be a name or an iterable of 2-node edges") from exc
        name = "custom"
    edges = sorted(edges)
    for (i, j) in edges:
        if not (0 <= i < j <= N + 1):
            raise ValueError(f"template edge {(i, j)} out of range for N={N} "
                             f"(nodes 0..{N + 1}, i < j required)")
    if not edges:
        raise ValueError("template has no edges")
    max_node = max(j for _, j in edges)
    if isinstance(template, str) and template in TOPOLOGY_TEMPLATES \
            and max_node != N + 1:
        raise ValueError(f"template {name!r} is for order {max_node - 1}, "
                         f"but synthesis has N={N}")
    return edges, name


def _graph_components(edges, N: int):
    """Return connected components over all S/resonator/L nodes."""
    adj = {k: set() for k in range(N + 2)}
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    unseen = set(adj)
    components = []
    while unseen:
        root = min(unseen)
        component = {root}
        queue = deque([root])
        unseen.remove(root)
        while queue:
            node = queue.popleft()
            for neighbor in sorted(adj[node]):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        components.append(sorted(component))
    return components, adj


def topology_diagnostics(template, N: int, requested_finite_zeros: int = 0) -> dict:
    """Return deterministic, JSON-serializable realizability diagnostics.

    The minimum-path result is a *necessary* graph-theoretic condition, not a
    proof that nonlinear fitting will succeed.  Numerical exactness is added
    by :func:`synthesize_topology` after the dense-grid response check.
    """
    N = int(N)
    requested_finite_zeros = int(requested_finite_zeros)
    if N < 1:
        raise ValueError("N must be >= 1")
    if requested_finite_zeros < 0:
        raise ValueError("requested_finite_zeros must be >= 0")
    edges, name = _resolve_template(template, N)
    components, adj = _graph_components(edges, N)
    n_min = _shortest_path_resonators(edges, N)
    bound = None if n_min is None else N - n_min
    source_load_connected = n_min is not None
    bound_satisfied = bool(source_load_connected and requested_finite_zeros <= bound)
    isolated = [node for node in range(N + 2) if not adj[node]]
    return {
        "template": name,
        "order": N,
        "node_count": N + 2,
        "edge_count": len(edges),
        "edges": [[int(i), int(j)] for i, j in edges],
        "component_count": len(components),
        "components": components,
        "isolated_nodes": isolated,
        "all_nodes_connected": len(components) == 1,
        "source_load_connected": source_load_connected,
        "shortest_path_resonators": n_min,
        "finite_zero_bound": bound,
        "requested_finite_zeros": requested_finite_zeros,
        "minimum_path_condition_satisfied": bound_satisfied,
        "minimum_path_rule_scope": "necessary_not_sufficient",
    }


def _shortest_path_resonators(edges, N: int):
    """Number of resonators on the shortest S->L path (BFS); None if S and L
    are disconnected."""
    adj = {k: [] for k in range(N + 2)}
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    dist = {0: 0}
    dq = deque([0])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                dq.append(v)
    if (N + 1) not in dist:
        return None
    return dist[N + 1] - 1   # hops minus one = intermediate resonators


def _solve_source_load_columns(A: np.ndarray) -> np.ndarray:
    """Columns 0 and n-1 of A^-1 for a batch of matrices, shape (Nw, n, 2).

    Batched Gaussian elimination with partial pivoting, vectorized over the
    frequency axis.  Avoids per-matrix LAPACK call overhead (np.linalg.inv
    on stacked small matrices is ~50x slower on older numpy/MKL builds).
    Because A = M + omega*W - jR is complex *symmetric*, A^-1 is symmetric
    too, so these two columns also provide rows 0 and n-1 -- everything the
    S-parameters and their coupling derivatives need.
    """
    Nw, n, _ = A.shape
    U = A.copy()
    B = np.zeros((Nw, n, 2), dtype=complex)
    B[:, 0, 0] = 1.0
    B[:, n - 1, 1] = 1.0
    idx = np.arange(Nw)
    for c in range(n - 1):
        piv = c + np.argmax(np.abs(U[:, c:, c]), axis=1)
        tmp = U[idx, piv, :].copy()
        U[idx, piv, :] = U[:, c, :].copy()
        U[:, c, :] = tmp
        tmp = B[idx, piv, :].copy()
        B[idx, piv, :] = B[:, c, :].copy()
        B[:, c, :] = tmp
        fac = U[:, c + 1:, c] / U[:, c, c][:, None]
        U[:, c + 1:, c:] -= fac[:, :, None] * U[:, c, c:][:, None, :]
        B[:, c + 1:, :] -= fac[:, :, None] * B[:, c, :][:, None, :]
    X = np.zeros_like(B)
    for c in range(n - 1, -1, -1):
        acc = B[:, c, :]
        if c < n - 1:
            acc = acc - np.sum(U[:, c, c + 1:, None] * X[:, c + 1:, :], axis=1)
        X[:, c, :] = acc / U[:, c, c][:, None]
    return X


def _normalize_fixed_couplings(fixed_couplings, edges, N: int) -> dict:
    """Validate and canonicalize fixed off-diagonal coupling values.

    The public topology API intentionally accepts only a mapping here.  This
    prevents an iterable of edge/value pairs from silently collapsing a
    repeated undirected edge.  Endpoint values must be actual integers (not
    booleans or lossy float-to-int coercions), and every pin must belong to
    the selected topology.
    """
    if fixed_couplings is None:
        return {}
    if not isinstance(fixed_couplings, Mapping):
        raise TypeError("fixed_couplings must be a mapping of edge -> real value")

    allowed = set(edges)
    normalized = {}
    original_keys = {}
    for raw_edge, raw_value in fixed_couplings.items():
        if not isinstance(raw_edge, (tuple, list)) or len(raw_edge) != 2:
            raise ValueError(
                f"fixed_couplings key {raw_edge!r} must be a two-integer edge"
            )
        endpoints = []
        for endpoint in raw_edge:
            if isinstance(endpoint, (bool, np.bool_)) or not isinstance(endpoint, Integral):
                raise ValueError(
                    f"fixed_couplings edge {raw_edge!r} endpoints must be integers"
                )
            endpoints.append(int(endpoint))
        i, j = endpoints
        if i == j:
            raise ValueError(f"fixed_couplings self-edge {(i, j)} is not allowed")
        edge = tuple(sorted((i, j)))
        if not (0 <= edge[0] < edge[1] <= N + 1):
            raise ValueError(
                f"fixed_couplings edge {edge} out of range for N={N}"
            )
        if edge not in allowed:
            raise ValueError(
                f"fixed_couplings edge {edge} is outside the selected topology"
            )
        if edge in normalized:
            raise ValueError(
                "fixed_couplings repeats undirected edge "
                f"{edge} as {original_keys[edge]!r} and {raw_edge!r}"
            )
        if isinstance(raw_value, (bool, np.bool_)) or not isinstance(raw_value, Real):
            raise ValueError(f"fixed coupling {edge} must be a finite real number")
        value = float(raw_value)
        if not np.isfinite(value):
            raise ValueError(f"fixed coupling {edge} must be a finite real number")
        normalized[edge] = value
        original_keys[edge] = raw_edge
    return dict(sorted(normalized.items()))


def _validate_initial_matrix(initial_matrix, edges, fixed_couplings, N: int):
    """Return a strict, topology-compliant initial matrix copy."""
    if initial_matrix is None:
        return None
    raw = np.asarray(initial_matrix)
    if np.iscomplexobj(raw):
        raise ValueError("initial_matrix must be real")
    try:
        matrix = np.asarray(initial_matrix, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("initial_matrix must contain finite real numbers") from exc
    expected = (N + 2, N + 2)
    if matrix.shape != expected:
        raise ValueError(f"initial_matrix must have shape {expected}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("initial_matrix must contain finite real numbers")
    symmetric_error = float(np.max(np.abs(matrix - matrix.T)))
    if symmetric_error > 1e-12:
        raise ValueError(
            "initial_matrix must be symmetric within 1e-12 "
            f"(max error {symmetric_error:.3e})"
        )

    allowed = np.zeros(expected, dtype=bool)
    for i, j in edges:
        allowed[i, j] = allowed[j, i] = True
    resonators = np.arange(1, N + 1)
    allowed[resonators, resonators] = True
    leakage = float(np.max(np.abs(matrix[~allowed])))
    if leakage > 1e-12:
        raise ValueError(
            "initial_matrix has nonzero entries outside the selected topology "
            f"(max leakage {leakage:.3e})"
        )
    for (i, j), value in fixed_couplings.items():
        if not np.isclose(matrix[i, j], value, rtol=0.0, atol=1e-12):
            raise ValueError(
                f"initial_matrix coupling {(i, j)}={matrix[i, j]:.16g} "
                f"does not match fixed value {value:.16g}"
            )
    return matrix.copy()


def _make_problem(N, free_edges, fixed_couplings, t11, t21, omega, w):
    """Build residual/Jacobian closures for least_squares.

    Variables x = [couplings on free_edges..., diagonal M_11..M_NN].
    ``fixed_couplings`` are written into every constructed matrix and have no
    optimization column, so their exact readback is an invariant rather than
    a soft penalty.
    Residual = [w*Re(S11-t11), w*Im(S11-t11), w*Re(S21-t21), w*Im(S21-t21)].
    """
    n = N + 2
    e_i = np.array([i for i, _ in free_edges], dtype=int)
    e_j = np.array([j for _, j in free_edges], dtype=int)
    d_i = np.arange(1, N + 1)
    n_edges = len(free_edges)
    fixed_matrix = np.zeros((n, n))
    for (i, j), value in fixed_couplings.items():
        fixed_matrix[i, j] = fixed_matrix[j, i] = value

    state = {"x": None}

    def _compute(x):
        if state["x"] is not None and np.array_equal(x, state["x"]):
            return
        M = fixed_matrix.copy()
        M[e_i, e_j] = x[:n_edges]
        M[e_j, e_i] = x[:n_edges]
        M[d_i, d_i] = x[n_edges:]
        A = np.broadcast_to(M.astype(complex), (omega.size, n, n)).copy()
        idx = np.arange(1, n - 1)
        A[:, idx, idx] += omega[:, None]
        A[:, 0, 0] -= 1j
        A[:, -1, -1] -= 1j
        X = _solve_source_load_columns(A)
        state["x"] = x.copy()
        state["X"] = X
        state["S11"] = 1.0 + 2j * X[:, 0, 0]
        state["S21"] = -2j * X[:, -1, 0]

    def fun(x):
        _compute(x)
        r11 = state["S11"] - t11
        r21 = state["S21"] - t21
        return np.concatenate([w * r11.real, w * r11.imag,
                               w * r21.real, w * r21.imag])

    def jac(x):
        _compute(x)
        X = state["X"]
        x0 = X[:, :, 0]      # Ainv[:, :, 0] == Ainv[:, 0, :]  (A symmetric)
        xl = X[:, :, 1]      # Ainv[:, :, -1] == Ainv[:, -1, :]
        # d(A^-1)/dM_ij = -A^-1 (E_ij + E_ji) A^-1  (i != j), -A^-1 E_ii A^-1
        dA00_e = -2.0 * x0[:, e_i] * x0[:, e_j]
        dAL0_e = -(xl[:, e_i] * x0[:, e_j] + xl[:, e_j] * x0[:, e_i])
        dA00_d = -(x0[:, d_i] ** 2)
        dAL0_d = -(xl[:, d_i] * x0[:, d_i])
        dS11 = 2j * np.concatenate([dA00_e, dA00_d], axis=1)
        dS21 = -2j * np.concatenate([dAL0_e, dAL0_d], axis=1)
        ww = w[:, None]
        return np.concatenate([ww * dS11.real, ww * dS11.imag,
                               ww * dS21.real, ww * dS21.imag], axis=0)

    def build_matrix(x):
        M = fixed_matrix.copy()
        M[e_i, e_j] = x[:n_edges]
        M[e_j, e_i] = x[:n_edges]
        M[d_i, d_i] = x[n_edges:]
        return M

    return fun, jac, build_matrix


def _max_sdiff(M, synth, omega):
    """Max abs complex S-parameter error vs the (antiphase) polynomial target."""
    from .response import cm_sparams
    rp = polys_sparams(synth, omega)
    try:
        rm = cm_sparams(M, omega)
    except np.linalg.LinAlgError:
        return float("inf")
    value = float(max(np.max(np.abs(rm["S11"] + rp["S11"])),
                      np.max(np.abs(rm["S21"] + rp["S21"]))))
    return value if np.isfinite(value) else float("inf")


def synthesize_topology(synth: SynthesisResult, template, n_starts: int = 64,
                        seed: int = 0, f_weight=None,
                        stop_on_exact: bool = True, fixed_couplings=None,
                        initial_matrix=None) -> BranchedResult:
    """Fit an N+2 coupling matrix confined to `template` to the synthesized
    generalized-Chebyshev response.

    template: a name in TOPOLOGY_TEMPLATES, 'transversal' (generated for
    synth.N), or an explicit set of (i, j) edges over nodes 0=S, 1..N,
    N+1=L.  Off-diagonal nonzeros are confined to the template edges; the
    resonator diagonal M_ii is always free (asymmetric responses);
    M_SS = M_LL = 0 by construction.

    f_weight: optional per-frequency weights on the 241-point fit grid --
    an array of length 241 or a callable omega -> weights.  Uniform if None.

    fixed_couplings: optional mapping ``{(i, j): value}`` for topology edges
    whose normalized coupling values must remain exact.  Fixed edges are
    excluded from the optimizer variables and their readback is recorded in
    diagnostics.  Repeated reverse edges, non-integral endpoints, non-finite
    values, and pins outside the topology are rejected.

    initial_matrix: optional real symmetric topology-compliant N+2 matrix.
    It supplies start zero only; fixed entries must already match their pins.
    Values outside the selected topology are rejected rather than discarded.

    Deterministic for a given seed.  stop_on_exact stops the multi-start
    loop at the first circuit-exact solution (residual < 1e-6 on the dense
    check grid); set False to count all converging starts in n_converged.
    """
    if not isinstance(synth, SynthesisResult):
        raise TypeError("synth must be a SynthesisResult")
    if isinstance(n_starts, bool) or int(n_starts) != n_starts or int(n_starts) < 1:
        raise ValueError("n_starts must be an integer >= 1")
    if isinstance(seed, bool) or int(seed) != seed:
        raise ValueError("seed must be an integer")
    n_starts = int(n_starts)
    seed = int(seed)
    N = synth.N
    edges, name = _resolve_template(template, N)
    fixed_couplings = _normalize_fixed_couplings(fixed_couplings, edges, N)
    free_edges = [edge for edge in edges if edge not in fixed_couplings]
    initial_matrix = _validate_initial_matrix(
        initial_matrix, edges, fixed_couplings, N
    )
    log = []

    n_min = _shortest_path_resonators(edges, N)
    nfz = len(synth.tx_zeros)
    diagnostics = topology_diagnostics(template, N, nfz)
    initial_matrix_sha256 = None
    if initial_matrix is not None:
        canonical_seed = np.ascontiguousarray(initial_matrix, dtype="<f8")
        initial_matrix_sha256 = sha256(canonical_seed.tobytes()).hexdigest()
    diagnostics.update({
        "seed": int(seed),
        "starts_requested": n_starts,
        "exact_tolerance": _EXACT_TOL,
        "fit_grid_points": int(_OMEGA_FIT.size),
        "verification_grid_points": int(_OMEGA_CHECK.size),
        "optimizer": "scipy.optimize.least_squares(method='lm', analytic_jacobian)",
        "fixed_coupling_count": len(fixed_couplings),
        "free_edge_count": len(free_edges),
        "free_parameter_count": len(free_edges) + N,
        "initial_matrix_provided": initial_matrix is not None,
        "initial_matrix_sha256": initial_matrix_sha256,
        "initial_matrix_sha256_encoding": (
            "float64le_c_contiguous" if initial_matrix is not None else None
        ),
        "fixed_couplings": [
            {"edge": [int(i), int(j)], "value": float(value)}
            for (i, j), value in fixed_couplings.items()
        ],
        "start_diagnostics": [],
    })
    log.append(
        f"template {name!r}: {len(edges)} edges "
        f"({len(fixed_couplings)} fixed, {len(free_edges)} free) + "
        f"{N} free diagonals = {len(free_edges) + N} free variables "
        f"(N={N}, nfz={nfz})"
    )
    if fixed_couplings:
        log.append(
            "fixed couplings excluded from optimizer variables: "
            + ", ".join(
                f"{i}-{j}={value:+.9g}"
                for (i, j), value in fixed_couplings.items()
            )
        )
    if initial_matrix is not None:
        log.append("validated topology-compliant initial_matrix supplied for start 0")
    log.append("fit target: -polys_sparams (pinned antiphase identity "
               "S_cm == -S_poly)")
    if n_min is None:
        log.append("WARNING: source and load are disconnected in this "
                   "template -- no coupling matrix on it can transmit; "
                   "expect failure")
    else:
        nfz_max = N - n_min
        log.append(f"minimum path rule: shortest S-L path crosses {n_min} "
                   f"resonators -> at most {nfz_max} finite TZs realizable")
        if nfz > nfz_max:
            log.append(f"WARNING: {nfz} prescribed zeros exceed the "
                       f"minimum-path bound {nfz_max} -- exact realization "
                       "is impossible")

    omega = _OMEGA_FIT
    if f_weight is None:
        w = np.ones(omega.size)
    elif callable(f_weight):
        w = np.asarray(f_weight(omega), dtype=float)
    else:
        w = np.asarray(f_weight, dtype=float)
    if w.shape != omega.shape or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("f_weight must give positive weights on the "
                         f"{omega.size}-point fit grid")

    rp = polys_sparams(synth, omega)
    t11, t21 = -rp["S11"], -rp["S21"]     # antiphase target

    fun, jac, build_matrix = _make_problem(
        N, free_edges, fixed_couplings, t11, t21, omega, w
    )
    n_par = len(free_edges) + N

    # --- starting points -----------------------------------------------------
    rng = np.random.default_rng(seed)
    Mt = transversal_matrix(synth)
    is_transversal_template = set(edges) == set(transversal_template(N))
    if is_transversal_template:
        # The canonical transversal matrix already lies exactly on this
        # topology. Rotating it to folded form and then projecting it back
        # discards its source/load branches and turns an exact closed-form
        # seed into a poor local optimum.
        default_seed_matrix = Mt
    else:
        try:
            default_seed_matrix = rotate_to_folded(Mt)
        except RuntimeError:
            default_seed_matrix = Mt
            log.append("folded reduction unavailable (degenerate); seeding from "
                       "the transversal matrix instead")
    seed_matrix = (
        initial_matrix if initial_matrix is not None else default_seed_matrix
    )
    x_proj = np.array([seed_matrix[i, j] for i, j in free_edges]
                      + [seed_matrix[k, k] for k in range(1, N + 1)])
    scale = max(0.5, float(np.mean(np.abs(x_proj[np.abs(x_proj) > 1e-12])))
                if np.any(np.abs(x_proj) > 1e-12) else 1.0)

    def _start(k):
        if k == 0:
            return x_proj.copy()
        if k % 2 == 1:                     # perturbed projection
            sig = scale * (0.1 + 0.5 * rng.random())
            return x_proj + rng.normal(0.0, sig, size=n_par)
        return rng.uniform(-1.5 * scale, 1.5 * scale, size=n_par)  # random

    def _initializer_name(k):
        if k == 0:
            if initial_matrix is not None:
                return "provided_initial_matrix"
            return (
                "transversal_closed_form"
                if is_transversal_template
                else "folded_projection"
            )
        return "perturbed_initial" if k % 2 and initial_matrix is not None else (
            "perturbed_projection" if k % 2 else "random_uniform"
        )

    nw = omega.size
    best_M, best_res, returned_fit = None, np.inf, np.inf
    best_fit, best_fit_M = np.inf, None
    n_converged = 0
    n_run = 0
    for k in range(n_starts):
        x0 = _start(k)
        try:
            sol = least_squares(fun, x0, jac=jac, method="lm",
                                ftol=1e-14, xtol=1e-14, gtol=1e-14,
                                max_nfev=200 * n_par)
        except (FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            diagnostics["start_diagnostics"].append({
                "start": k,
                "initializer": _initializer_name(k),
                "optimizer_success": False,
                "status": "numerical_failure",
                "message": f"{type(exc).__name__}: {exc}",
            })
            log.append(f"start {k}: numerical failure ({type(exc).__name__}: {exc})")
            continue
        n_run += 1
        # max abs complex S-diff on the fit grid, straight from the residual
        r11 = (sol.fun[:nw] + 1j * sol.fun[nw:2 * nw]) / w
        r21 = (sol.fun[2 * nw:3 * nw] + 1j * sol.fun[3 * nw:]) / w
        fit_k = float(max(np.max(np.abs(r11)), np.max(np.abs(r21))))
        candidate_M = build_matrix(sol.x)
        if fit_k < best_fit:
            best_fit, best_fit_M = fit_k, candidate_M
        # Select the returned candidate by the authoritative dense-grid
        # residual, not by its lower-resolution fit residual.  A later exact
        # candidate must never be discarded in favor of an earlier matrix
        # that only looked better on the 241-point optimizer grid.
        dense_k = _max_sdiff(candidate_M, synth, _OMEGA_CHECK)
        if dense_k < best_res:
            best_M, best_res, returned_fit = candidate_M, dense_k, fit_k
        if dense_k < _EXACT_TOL:
            n_converged += 1
            if stop_on_exact:
                log.append(f"start {k}: circuit-exact "
                           f"(max |S diff| = {dense_k:.3e}); stopping early")
                diagnostics["start_diagnostics"].append({
                    "start": k,
                    "initializer": _initializer_name(k),
                    "optimizer_success": bool(sol.success),
                    "status": int(sol.status),
                    "nfev": int(sol.nfev),
                    "fit_residual": fit_k,
                    "verification_residual": dense_k,
                    "circuit_exact": True,
                })
                break
        diagnostics["start_diagnostics"].append({
            "start": k,
            "initializer": _initializer_name(k),
            "optimizer_success": bool(sol.success),
            "status": int(sol.status),
            "nfev": int(sol.nfev),
            "fit_residual": fit_k,
            "verification_residual": dense_k,
            "circuit_exact": bool(dense_k < _EXACT_TOL),
        })

    # honest reported residual: always the dense 1001-point check grid,
    # evaluated with the pinned reference implementation (response.cm_sparams)
    if best_M is None and best_fit_M is not None:
        best_M = best_fit_M
        returned_fit = best_fit
    if best_M is None:
        # Preserve the template even if every start failed before producing a
        # residual.  Large out-of-band diagonal values keep isolated
        # resonators nonsingular on the verification grid; the result remains
        # an explicit failure with residual=inf if it cannot be evaluated.
        fallback = x_proj.copy()
        fallback[len(free_edges):] += 10.0 + np.arange(N)
        best_M = build_matrix(fallback)
        returned_fit = float("inf")
    best_res = _max_sdiff(best_M, synth, _OMEGA_CHECK)
    exact = best_res < _EXACT_TOL
    allowed = np.zeros(best_M.shape, dtype=bool)
    for i, j in edges:
        allowed[i, j] = allowed[j, i] = True
    allowed[np.arange(1, N + 1), np.arange(1, N + 1)] = True
    template_leakage = float(np.max(np.abs(best_M[~allowed])))
    fixed_readback = [
        {
            "edge": [int(i), int(j)],
            "requested": float(value),
            "readback": float(best_M[i, j]),
            "abs_error": float(abs(best_M[i, j] - value)),
        }
        for (i, j), value in fixed_couplings.items()
    ]
    fixed_max_error = max(
        (item["abs_error"] for item in fixed_readback), default=0.0
    )
    failure_reasons = []
    if not diagnostics["source_load_connected"]:
        failure_reasons.append("source_and_load_disconnected")
    if diagnostics["source_load_connected"] and not diagnostics["minimum_path_condition_satisfied"]:
        failure_reasons.append("requested_zeros_exceed_minimum_path_bound")
    if not exact:
        failure_reasons.append("dense_response_residual_above_exact_tolerance")
    diagnostics.update({
        "starts_run": n_run,
        "starts_circuit_exact": n_converged,
        "best_fit_residual": best_fit,
        "returned_candidate_fit_residual": returned_fit,
        "best_verification_residual": best_res,
        "circuit_exact": exact,
        "terminal": "circuit_exact" if exact else "not_circuit_exact",
        "failure_reasons": failure_reasons,
        "fixed_coupling_readback": fixed_readback,
        "matrix_checks": {
            "finite": bool(np.all(np.isfinite(best_M))),
            "symmetric_max_abs_error": float(np.max(np.abs(best_M - best_M.T))),
            "template_leakage_max_abs": template_leakage,
            "source_diagonal": float(best_M[0, 0]),
            "load_diagonal": float(best_M[-1, -1]),
            "maximum_abs_entry": float(np.max(np.abs(best_M))),
            "fixed_coupling_max_abs_error": float(fixed_max_error),
            "fixed_couplings_preserved": fixed_max_error == 0.0,
        },
    })
    log.append(f"{n_run}/{int(n_starts)} starts run, {n_converged} reached "
               f"exact; best max |S diff| on {_OMEGA_CHECK.size}-point check "
               f"grid = {best_res:.3e} -> "
               f"{'CIRCUIT-EXACT' if exact else 'NOT exact'}")
    return BranchedResult(M=best_M, residual=best_res, exact=exact,
                          template_name=name, n_converged=n_converged,
                          design_log=log, diagnostics=diagnostics)


def realizability_scan(N: int, RL: float, tz_options, templates,
                       n_starts: int = 48, seed: int = 0) -> list:
    """Map which (transmission-zero pattern, template) pairs are exactly
    realizable.  Returns a list of row dicts:
    {template, tx_zeros, exact, residual, n_converged, min_path_bound,
     design_log}.  Format with scan_table(rows)."""
    rows = []
    for tmpl in templates:
        for tz in tz_options:
            synth = generalized_chebyshev(N, RL, list(tz))
            res = synthesize_topology(synth, tmpl, n_starts=n_starts,
                                      seed=seed)
            edges, _ = _resolve_template(tmpl, N)
            n_min = _shortest_path_resonators(edges, N)
            rows.append({
                "template": res.template_name,
                "tx_zeros": list(tz),
                "exact": res.exact,
                "residual": res.residual,
                "n_converged": res.n_converged,
                "min_path_bound": None if n_min is None else N - n_min,
                "design_log": res.design_log,
                "diagnostics": res.diagnostics,
            })
    return rows


def scan_table(rows) -> str:
    """Plain-text table of realizability_scan results."""
    rows = list(rows)
    template_width = max([18, len("template")] +
                         [len(str(row["template"])) for row in rows])
    zero_strings = [",".join(f"{z:g}" for z in row["tx_zeros"]) or "(none)"
                    for row in rows]
    zeros_width = max([26, len("tx_zeros")] + [len(value) for value in zero_strings])
    lines = [f"{'template':<{template_width}} {'tx_zeros':<{zeros_width}} {'bound':>5} "
             f"{'exact':>5} {'residual':>10}"]
    for r, tz in zip(rows, zero_strings):
        bound = "-" if r["min_path_bound"] is None else str(r["min_path_bound"])
        lines.append(f"{r['template']:<{template_width}} {tz:<{zeros_width}} {bound:>5} "
                     f"{str(r['exact']):>5} {r['residual']:>10.3e}")
    return "\n".join(lines)
