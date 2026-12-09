"""S-parameter evaluation for coupling matrices and synthesis polynomials.

Lowpass-prototype convention (pinned interface contract):
    A = M + omega*W - j*R,  W = diag(0,1,...,1,0),  R = diag(1,0,...,0,1)
    S21 = -2j * inv(A)[-1, 0]
    S11 = 1 + 2j * inv(A)[0, 0]
    S22 = 1 + 2j * inv(A)[-1, -1]
"""

from __future__ import annotations

import numpy as np


__all__ = ["cm_sparams", "cm_sparams_bandpass", "polys_sparams"]


def cm_sparams(M: np.ndarray, omega: np.ndarray, qu_norm: float = 0.0) -> dict:
    """S-parameters of an N+2 coupling matrix in the lowpass prototype domain.

    qu_norm: normalized loss f0/(bw*Qu), added as -1j*qu_norm on the
    resonator diagonal entries.
    """
    M = np.asarray(M, dtype=complex)
    n = M.shape[0]
    if M.shape != (n, n) or n < 3:
        raise ValueError("M must be a square (N+2)x(N+2) matrix with N >= 1")
    omega = np.atleast_1d(np.asarray(omega, dtype=float))

    W = np.zeros((n, n))
    W[1:-1, 1:-1] = np.eye(n - 2)
    R = np.zeros((n, n))
    R[0, 0] = R[-1, -1] = 1.0

    A = (M[None, :, :]
         + omega[:, None, None] * W[None, :, :]
         - 1j * R[None, :, :]
         - 1j * float(qu_norm) * W[None, :, :])
    Ainv = np.linalg.inv(A)
    return {
        "S11": 1.0 + 2j * Ainv[:, 0, 0],
        "S21": -2j * Ainv[:, -1, 0],
        "S22": 1.0 + 2j * Ainv[:, -1, -1],
    }


def cm_sparams_bandpass(M: np.ndarray, f_hz: np.ndarray, f0_hz: float,
                        bw_hz: float, qu: float | None = None) -> dict:
    """Bandpass S-parameters via the standard lowpass->bandpass mapping.

    omega = (f0/bw) * (f/f0 - f0/f);  optional resonator unloaded Q adds
    the normalized loss term qu_norm = (f0/bw)/qu.
    """
    f_hz = np.atleast_1d(np.asarray(f_hz, dtype=float))
    if np.any(f_hz <= 0.0):
        raise ValueError("f_hz must be positive")
    f0 = float(f0_hz)
    bw = float(bw_hz)
    omega = (f0 / bw) * (f_hz / f0 - f0 / f_hz)
    qu_norm = (f0 / bw) / float(qu) if qu else 0.0
    out = cm_sparams(M, omega, qu_norm=qu_norm)
    out["f_hz"] = f_hz
    return out


def polys_sparams(synth, omega: np.ndarray) -> dict:
    """Ground-truth S-parameters directly from the synthesis polynomials:
    S11 = F/(eps_r*E), S21 = P/(eps*E) evaluated at s = j*omega."""
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    s = 1j * omega
    E = np.polyval(synth.E, s)
    return {
        "S11": np.polyval(synth.F, s) / (synth.eps_r * E),
        "S21": np.polyval(synth.P, s) / (synth.eps * E),
    }
