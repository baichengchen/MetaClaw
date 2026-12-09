"""Cameron generalized Chebyshev synthesis and N+2 coupling matrices.

References:
  R. J. Cameron, "Advanced Coupling Matrix Synthesis Techniques for
  Microwave Filters", IEEE Trans. MTT, vol. 51, no. 1, 2003.
  Cameron, Kudsia, Mansour, "Microwave Filters for Communication
  Systems", ch. 6-8.

Conventions (pinned interface contract):
  * s = j*omega lowpass prototype domain; polynomials stored as complex
    numpy arrays, highest power first; F and E monic.
  * S11 = F/(eps_r*E), S21 = P/(eps*E).  P carries the j-normalization
    (multiplied by j when N - nfz is even) so the transversal residues
    come out real.

Phase note: under the pinned coupling-matrix evaluation convention
(A = M + omega*W - j*R, S11 = 1 + 2j*inv(A)[0,0], S21 = -2j*inv(A)[-1,0])
every N+2 coupling matrix satisfies S11 -> -1 as omega -> inf, whereas the
monic-polynomial model F/E -> +1.  The two conventions therefore differ by
an exact global factor of -1 (a 180-degree reference-plane rotation at
both ports):  S_cm(M_transversal) == -S_poly, identically in omega.
Magnitudes are identical; the closure tests verify the complex antiphase
identity to ~1e-13.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


__all__ = [
    "SynthesisResult",
    "generalized_chebyshev",
    "transversal_matrix",
    "rotate_to_folded",
    "coupling_matrix",
    "folded_template",
]


@dataclass
class SynthesisResult:
    N: int
    F: np.ndarray   # complex poly coeffs, highest power first, monic
    P: np.ndarray   # numerator (tx zeros), highest first (j-normalized)
    E: np.ndarray   # Hurwitz common denominator, monic, highest first
    eps: float
    eps_r: float
    tx_zeros: list


def _poly_from_roots(roots) -> np.ndarray:
    roots = np.asarray(list(roots), dtype=complex)
    if roots.size == 0:
        return np.array([1.0 + 0.0j])
    return np.atleast_1d(np.poly(roots)).astype(complex)


def _paraconjugate(p: np.ndarray) -> np.ndarray:
    """P*(s) -> conj-coefficients evaluated at -s (highest power first)."""
    p = np.asarray(p, dtype=complex)
    n = p.size - 1
    powers = n - np.arange(p.size)
    return np.conj(p) * ((-1.0 + 0.0j) ** powers)


def generalized_chebyshev(N: int, return_loss_db: float, tx_zeros: list) -> SynthesisResult:
    """Cameron's recursive generalized Chebyshev polynomial synthesis.

    tx_zeros: finite transmission zeros as real lowpass-prototype
    frequencies w (zero at s = j*w), |w| > 1.  Empty list -> all-pole
    Chebyshev.  Returns monic F, E and j-normalized P plus eps, eps_r.
    """
    N = int(N)
    tx_zeros = [float(w) for w in tx_zeros]
    nfz = len(tx_zeros)
    if N < 1:
        raise ValueError("order N must be >= 1")
    if nfz > N:
        raise ValueError("more transmission zeros than filter order")
    for w in tx_zeros:
        if abs(w) <= 1.0:
            raise ValueError(
                "prototype transmission zeros must lie outside the band (|w| > 1)")

    # --- Cameron recursion in the w domain (highest power first) -----------
    # C_N(w) = cosh(sum_n acosh(x_n)), x_n = (w - 1/w_n)/(1 - w/w_n).
    # Numerator built recursively:  A_n = (w - c_n) A_{n-1} + t_n (w^2-1) B_{n-1}
    #                               B_n = (w - c_n) B_{n-1} + t_n A_{n-1}
    # with c_n = 1/w_n, t_n = sqrt(1 - 1/w_n^2); w_n = inf for zeros at
    # infinity (c=0, t=1).  F(w) = A_N holds the reflection zeros.
    wz = tx_zeros + [np.inf] * (N - nfz)
    A = None
    B = None
    for wn in wz:
        c = 0.0 if np.isinf(wn) else 1.0 / wn
        t = 1.0 if np.isinf(wn) else np.sqrt(1.0 - 1.0 / wn ** 2)
        if A is None:
            A = np.array([1.0, -c])
            B = np.array([t])
        else:
            A_new = np.polyadd(np.polymul([1.0, -c], A),
                               t * np.polymul([1.0, 0.0, -1.0], B))
            B_new = np.polyadd(np.polymul([1.0, -c], B), t * A)
            A, B = A_new, B_new

    refl_w = np.roots(A)               # reflection zeros in w (real)
    F = _poly_from_roots(1j * refl_w)  # monic in s
    P0 = _poly_from_roots([1j * w for w in tx_zeros])  # monic in s

    RL = float(return_loss_db)
    Fj = np.polyval(F, 1j)
    Pj = np.polyval(P0, 1j)
    eps = float((1.0 / np.sqrt(10.0 ** (RL / 10.0) - 1.0)) * abs(Pj / Fj))
    eps_r = float(eps / np.sqrt(eps ** 2 - 1.0)) if nfz == N else 1.0

    # j-normalization: multiply P by j when N - nfz is even so the
    # unitarity phase (orthogonality) condition holds and the transversal
    # residues come out real.
    P = P0 * (1j if (N - nfz) % 2 == 0 else 1.0)

    # --- E(s): spectral factorization ---------------------------------------
    # |E(jw)|^2 = |F|^2/eps_r^2 + |P|^2/eps^2  (lossless unitarity), so
    # E(s)E*(s) = F F* / eps_r^2 + P P* / eps^2; keep left-half-plane roots.
    G = np.polyadd(np.polymul(F, _paraconjugate(F)) / eps_r ** 2,
                   np.polymul(P, _paraconjugate(P)) / eps ** 2)
    g_roots = np.roots(G)
    lhp = g_roots[g_roots.real < 0.0]
    if lhp.size != N:
        raise RuntimeError(
            f"spectral factorization failed: {lhp.size} LHP roots, expected {N}")
    E = _poly_from_roots(lhp)
    if np.any(np.roots(E).real >= 0.0):
        raise RuntimeError("E(s) is not strictly Hurwitz")

    return SynthesisResult(N=N, F=F, P=P, E=E, eps=eps, eps_r=eps_r,
                           tx_zeros=list(tx_zeros))


def _ascending(p: np.ndarray, length: int) -> np.ndarray:
    """Highest-first poly -> ascending coeff array padded to `length`."""
    asc = np.asarray(p, dtype=complex)[::-1]
    out = np.zeros(length, dtype=complex)
    out[:asc.size] = asc
    return out


def transversal_matrix(synth: SynthesisResult) -> np.ndarray:
    """N+2 transversal coupling matrix from (E, F, P, eps, eps_r).

    Cameron 2003: build y21 = y21n/yd, y22 = y22n/yd from the complex-even/
    complex-odd decomposition of E(s) + F(s)/eps_r; partial fractions give
    eigenvalues lambda_k and real residues r21k, r22k, from which
    M_kk = -lambda_k, M_Sk = sqrt(r22k), M_kL = r21k/M_Sk.
    """
    N = synth.N
    nfz = len(synth.tx_zeros)
    ef = _ascending(np.polyadd(synth.E, synth.F / synth.eps_r), N + 1)

    k = np.arange(N + 1)
    even = (k % 2 == 0)
    m1 = np.where(even, ef.real, 1j * ef.imag)   # ascending coeffs
    n1 = np.where(even, 1j * ef.imag, ef.real)

    if N % 2 == 0:
        yd_asc, y22n_asc = m1, n1
    else:
        yd_asc, y22n_asc = n1, m1

    yd = yd_asc[::-1]          # highest first
    y22n = y22n_asc[::-1]

    s_k = np.roots(yd)
    if np.max(np.abs(s_k.real)) > 1e-8 * max(1.0, np.max(np.abs(s_k))):
        raise RuntimeError("yd roots are not purely imaginary")
    lam = s_k.imag

    ydp = np.polyder(yd)
    denom = np.polyval(ydp, s_k)
    r22 = np.polyval(y22n, s_k) / denom
    r21 = (np.polyval(synth.P, s_k) / synth.eps) / denom

    tol = 1e-8 * max(1.0, float(np.max(np.abs(r22))))
    if np.max(np.abs(r22.imag)) > tol or np.max(np.abs(r21.imag)) > tol:
        raise RuntimeError("transversal residues are not real")
    r22 = r22.real
    r21 = r21.real
    if np.any(r22 <= 0):
        raise RuntimeError("y22 residues must be positive")

    order = np.argsort(lam)
    lam, r22, r21 = lam[order], r22[order], r21[order]

    M_S = np.sqrt(r22)
    M_L = r21 / M_S

    M = np.zeros((N + 2, N + 2), dtype=float)
    for i in range(N):
        M[1 + i, 1 + i] = -lam[i]
        M[0, 1 + i] = M[1 + i, 0] = M_S[i]
        M[1 + i, N + 1] = M[N + 1, 1 + i] = M_L[i]

    if nfz == N:  # fully canonical: direct source-load coupling
        # y21 -> j*K_inf as s -> inf;  K_inf = (p_N/eps)/yd_N ; M_SL = -K_inf
        k_inf = (synth.P[0] / synth.eps) / yd[0]
        M[0, N + 1] = M[N + 1, 0] = float(-(1j * k_inf).real)
    return M


def folded_template(N: int) -> np.ndarray:
    """Boolean (N+2)x(N+2) mask of allowed nonzeros in the folded form.

    Canonical folded form (Cameron-Kudsia-Mansour ch. 8): resonator
    diagonal, main line S-1-2-...-N-L, symmetric cross-couplings on the
    core anti-diagonal (i + j = N + 1) and asymmetric cross-couplings one
    step above it (i + j = N + 2).  The asymmetric wing is exercised by
    odd numbers of prescribed zeros (e.g. a single zero realized as a
    triplet); it stays numerically zero for symmetric characteristics.
    """
    n = N + 2
    T = np.zeros((n, n), dtype=bool)
    for i in range(1, N + 1):
        T[i, i] = True                       # resonator self-couplings
    for i in range(n - 1):
        T[i, i + 1] = T[i + 1, i] = True     # main line S-1-2-...-N-L
    for i in range(1, N + 1):
        for j in (N + 1 - i, N + 2 - i):     # folded cross-couplings
            if 1 <= j <= N and j - i >= 2:
                T[i, j] = T[j, i] = True
    return T


def rotate_to_folded(M: np.ndarray) -> np.ndarray:
    """Reduce a transversal N+2 matrix to the folded canonical form.

    Orthogonal core transform M -> Q^T M Q with Q built by the standard
    two-sided (source/load-ended) Lanczos-style recursion: q_1 = a/|a|
    (source couplings), q_N = b/|b| (load couplings), successive vectors
    generated alternately from each end by applying the core and
    orthogonalizing against all previously built vectors.  Q is a product
    of Givens rotations (any real orthogonal matrix is); the result
    annihilates every coupling outside the folded template.  Returns a copy.
    """
    M = np.array(M, dtype=float, copy=True)
    n = M.shape[0]
    N = n - 2
    if N < 1:
        return M
    a = M[0, 1:N + 1].copy()      # source couplings
    b = M[1:N + 1, N + 1].copy()  # load couplings
    core = M[1:N + 1, 1:N + 1].copy()

    if N == 1:
        return M

    q = [None] * N
    q[0] = a / np.linalg.norm(a)
    q[N - 1] = b / np.linalg.norm(b)
    built = [0, N - 1]

    lo, hi = 0, N - 1
    from_front = True
    while len(built) < N:
        src = lo if from_front else hi
        new = (lo + 1) if from_front else (hi - 1)
        if q[new] is not None:
            from_front = not from_front
            continue
        v = core @ q[src]
        for idx in built:
            v -= (q[idx] @ v) * q[idx]
        # re-orthogonalize (classical Gram-Schmidt twice for stability)
        for idx in built:
            v -= (q[idx] @ v) * q[idx]
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            raise RuntimeError("folded reduction breakdown (degenerate network)")
        q[new] = v / nv
        built.append(new)
        if from_front:
            lo += 1
        else:
            hi -= 1
        from_front = not from_front

    Q = np.column_stack(q)        # columns are the new resonator basis

    out = np.zeros_like(M)
    out[1:N + 1, 1:N + 1] = Q.T @ core @ Q
    out[0, 1:N + 1] = Q.T @ a
    out[1:N + 1, 0] = out[0, 1:N + 1]
    out[1:N + 1, N + 1] = Q.T @ b
    out[N + 1, 1:N + 1] = out[1:N + 1, N + 1]
    out[0, N + 1] = out[N + 1, 0] = M[0, N + 1]

    # sign normalization: make main-line couplings positive where free
    for kk in range(2, N):
        if out[kk - 1, kk] < 0.0:
            out[kk, :] *= -1.0
            out[:, kk] *= -1.0

    # snap numerically-zero off-template entries
    T = folded_template(N)
    out[~T & (np.abs(out) < 1e-9)] = 0.0
    return out


def coupling_matrix(spec) -> tuple:
    """Convenience: synthesize and return (SynthesisResult, M) in spec.topology."""
    synth = generalized_chebyshev(spec.order, spec.return_loss_db, spec.tx_zeros)
    M = transversal_matrix(synth)
    topology = getattr(spec, "topology", "folded")
    if topology == "folded":
        M = rotate_to_folded(M)
    elif topology != "transversal":
        raise ValueError(f"unknown topology: {topology!r}")
    return synth, M
