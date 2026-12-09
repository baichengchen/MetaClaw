"""Finite flexible GMRES retaining both preconditioned basis components.

The caller supplies the original-equation check and bounded preconditioner.
Arnoldi receives the rounded result of a paired operator action; updates retain
both state components. Estimated Arnoldi residuals never admit a solution.
"""
from __future__ import annotations
import time
import numpy as np
from scipy import linalg
from .charge_correction60 import _pair
from .krylov_update60 import combine_krylov_states
from .maxwell_solve import add_twofold_state


class PairedFGMRESError(RuntimeError):
    def __init__(self, message, high, low, report):
        super().__init__(message)
        self.high, self.low, self.report = high.copy(), low.copy(), report


def solve_paired(rhs, apply_pair, precondition, original_check, *, restart,
                 maximum_iterations, memory_budget_bytes, checkpoint=None,
                 event=None, retain=None, forecast=None, project_state=None):
    """One zero-start source, with strict original residual <=1e-10.

    original_check(high,low,iteration) returns original_relative_residual and
    residual_high/residual_low in these numerical coordinates. It must verify
    the unchanged physical equation independently of apply_pair. Precondition
    and apply_pair return complete high/low column pairs. A caller-owned
    external process enforces blocking native time/memory limits.
    Optional project_state(high,low,iteration) supplies a declared paired
    particular/start or restart projection before the unchanged original check.
    Its result is never accepted without that check. The default remains a
    strictly zero-start unconstrained solve.
    """
    rhs, _ = _pair(rhs, np.zeros_like(rhs), rhs.shape[0])
    if (rhs.shape[1] != 1 or not callable(original_check)
            or (project_state is not None and not callable(project_state))):
        raise ValueError('One source and explicit original-equation checker required')
    if (type(restart) is not int or not 2 <= restart <= 24
            or type(maximum_iterations) is not int or not restart <= maximum_iterations <= 200
            or maximum_iterations % restart or type(memory_budget_bytes) is not int):
        raise ValueError('Explicit finite flexible-GMRES restart/iteration/memory policy required')
    n = len(rhs)
    estimate = n*(32*restart+16*(restart+1)+16*20)+2**20
    if estimate > memory_budget_bytes:
        raise MemoryError('Paired flexible basis exceeds prospective memory admission')
    rhs_norm = float(np.linalg.norm(rhs))
    if not np.isfinite(rhs_norm) or rhs_norm == 0:
        raise ValueError('Informative finite numerical source required')
    high = np.zeros_like(rhs); low = np.zeros_like(rhs)
    report = dict(original_residual_history=[], Arnoldi_estimates=[], iteration_seconds=[],
        iterations=0, restart_updates=[], accepted=False, preconditioned_low_parts_consumed=True,
        projected_starts_restarts=0, physical_qualification=False)
    iterations = stagnant = 0; last = np.inf
    def emit(kind, **values):
        if event: event(dict(kind=kind, iterations=iterations, **values))
    try:
        while True:
            if checkpoint: checkpoint()
            if project_state is not None:
                high, low = project_state(high.copy(), low.copy(), iterations)
                high, low = _pair(high, low, n)
                if high.shape != rhs.shape:
                    raise ValueError('State projection changed source count')
                report['projected_starts_restarts'] += 1
            checked = original_check(high, low, iterations)
            relative = float(checked['original_relative_residual'])
            rh, rl = _pair(checked['residual_high'], checked['residual_low'], n)
            if rh.shape != rhs.shape or not np.isfinite(relative) or relative < 0:
                raise ValueError('Original checker returned invalid source/residual')
            report['original_residual_history'].append(relative)
            emit('original_check', original_relative_residual=relative)
            if retain: retain(iterations, high, low, checked)
            if relative <= 1e-10:
                report['accepted'] = True
                return high, low, report
            if iterations >= maximum_iterations:
                raise RuntimeError('Original residual failed at frozen iteration ceiling')
            stagnant = stagnant+1 if relative >= last else 0; last = relative
            if stagnant >= 2:
                raise RuntimeError('Two consecutive noncontracting original restarts')
            if iterations and forecast:
                forecast(report, maximum_iterations-iterations)
            width = min(restart, maximum_iterations-iterations)
            v = np.zeros((n, width+1), complex)
            zh = np.zeros((n, width), complex); zl = np.zeros_like(zh)
            h = np.zeros((width+1, width), complex); target = np.zeros(width+1, complex)
            residual = (rh+rl)[:, 0]; beta = float(np.linalg.norm(residual))
            if not np.isfinite(beta) or beta == 0:
                raise ValueError('Uninformative numerical residual before original acceptance')
            v[:, 0] = residual/beta; target[0] = beta
            for k in range(width):
                if checkpoint: checkpoint()
                clock = time.monotonic()
                ph, pl = precondition(v[:, k:k+1].copy(), iterations+1)
                ph, pl = _pair(ph, pl, n)
                if ph.shape != rhs.shape: raise ValueError('Preconditioner changed source count')
                zh[:, k] = ph[:, 0]; zl[:, k] = pl[:, 0]
                wh, wl = apply_pair(ph, pl)
                wh, wl = _pair(wh, wl, n)
                if wh.shape != rhs.shape: raise ValueError('Operator changed source count')
                work = (wh+wl)[:, 0]
                for _ in range(2):
                    for j in range(k+1):
                        coefficient = np.vdot(v[:, j], work)
                        h[j, k] += coefficient; work -= coefficient*v[:, j]
                h[k+1, k] = np.linalg.norm(work)
                weights = linalg.lstsq(h[:k+2, :k+1], target[:k+2], lapack_driver='gelsy')[0]
                estimated = float(np.linalg.norm(target[:k+2]-h[:k+2, :k+1]@weights)/rhs_norm)
                if not np.isfinite(estimated): raise ValueError('Nonfinite Arnoldi estimate')
                iterations += 1; report['iterations'] = iterations
                report['iteration_seconds'].append(time.monotonic()-clock)
                report['Arnoldi_estimates'].append(estimated)
                emit('Arnoldi', estimate=estimated, seconds=report['iteration_seconds'][-1])
                breakdown = abs(h[k+1, k]) <= np.finfo(float).eps*max(1., float(np.linalg.norm(h[:k+1, k])))
                if estimated <= 1e-11 or breakdown or k+1 == width:
                    delta = combine_krylov_states(zh[:, :k+1], zl[:, :k+1],
                        np.asarray(weights[:, None], dtype=complex), memory_budget_bytes=memory_budget_bytes,
                        checkpoint=checkpoint)
                    high, low = add_twofold_state(high, low, delta['high'])
                    high, low = add_twofold_state(high, low, delta['low'])
                    report['restart_updates'].append(dict(iterations=iterations, columns=k+1,
                        maximum_real_error_bound=float(delta['absolute_error_bound_real'].max()),
                        maximum_imag_error_bound=float(delta['absolute_error_bound_imag'].max())))
                    break
                v[:, k+1] = work/h[k+1, k]
    except Exception as exc:
        raise PairedFGMRESError(str(exc), high, low, report) from exc
