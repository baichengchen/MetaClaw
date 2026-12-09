"""Fisher-information screening for agent-proposed sensing hardware.

Turns a complex-valued forward model S(theta) plus an instrument noise model
into a Fisher information matrix, Cramer-Rao bounds, and an identifiability
verdict. Solver-agnostic: the forward callable may wrap the analytic layered
model, an HFSS finite-difference runner, or a learned surrogate.

Noise model: additive circular complex Gaussian noise, independent across
samples, with per-sample variance ``noise_var`` (E|n_i|^2 = noise_var). Under
this model the FIM for real parameters theta is

    FIM = (2 / noise_var) * Re(J^H J),  J_ik = dS_i / dtheta_k.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def complex_jacobian(
    forward: Callable[[np.ndarray], np.ndarray],
    theta0: np.ndarray,
    delta: float = 1e-4,
) -> np.ndarray:
    """Central finite-difference Jacobian of a complex forward model.

    Returns an (n_samples, n_params) complex array. ``delta`` is the absolute
    half-step applied to each parameter in turn.
    """
    theta0 = np.asarray(theta0, dtype=float)
    columns = []
    for i in range(theta0.size):
        step = np.zeros_like(theta0)
        step[i] = delta
        high = np.asarray(forward(theta0 + step), dtype=complex)
        low = np.asarray(forward(theta0 - step), dtype=complex)
        columns.append((high - low) / (2.0 * delta))
    return np.stack(columns, axis=-1)


def fisher_information(jacobian: np.ndarray, noise_var: float) -> np.ndarray:
    """FIM for circular complex Gaussian noise with per-sample variance noise_var."""
    jac = np.asarray(jacobian, dtype=complex)
    if jac.ndim == 1:
        jac = jac.reshape(-1, 1)
    return (2.0 / noise_var) * np.real(np.conj(jac.T) @ jac)


def crb_stddev(fim: np.ndarray) -> np.ndarray:
    """Cramer-Rao standard deviations sqrt(diag(FIM^-1)).

    Raises ``numpy.linalg.LinAlgError`` for singular FIMs — run
    :func:`identifiability_screen` first when the design may be degenerate.
    """
    cov = np.linalg.inv(np.asarray(fim, dtype=float))
    return np.sqrt(np.diag(cov))


@dataclass(frozen=True)
class IdentifiabilityVerdict:
    identifiable: bool
    rank: int
    condition_number: float


def identifiability_screen(fim: np.ndarray, cond_threshold: float = 1e8) -> IdentifiabilityVerdict:
    """Rank/conditioning screen: can this design support its estimation task at all?"""
    fim = np.asarray(fim, dtype=float)
    singular_values = np.linalg.svd(fim, compute_uv=False)
    tol = singular_values.max(initial=0.0) * max(fim.shape) * np.finfo(float).eps
    rank = int(np.sum(singular_values > tol))
    if singular_values.size and singular_values[-1] > 0.0:
        condition_number = float(singular_values[0] / singular_values[-1])
    else:
        condition_number = float("inf")
    identifiable = rank == fim.shape[0] and condition_number < cond_threshold
    return IdentifiabilityVerdict(
        identifiable=identifiable,
        rank=rank,
        condition_number=condition_number,
    )
