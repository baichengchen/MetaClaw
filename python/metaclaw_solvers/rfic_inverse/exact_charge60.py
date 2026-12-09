"""Paired original-operator charge correction for an existing Maxwell action.

This is a preconditioner component, not a Maxwell solve.  A caller owns the
bounded factor, base action and process containment.  Rounded scalar factors
may supply corrections; only the original nested G.T L A R G action verifies
them.  The fixed one-step defect correction is never an adaptive retry.
"""
from __future__ import annotations

import time
import numpy as np
from .charge_correction60 import ChargeSpace, _pair
from .maxwell_solve import add_twofold_state


class ExactChargeError(ValueError):
    def __init__(self, message, receipt, arrays):
        super().__init__(message)
        self.receipt = receipt
        self.arrays = {name: value.copy() for name, value in arrays.items()}


class ExactChargeCorrection:
    """v + G K^-1 G.T (r - Fs v), with paired original defect correction.

    Fs=L A R and K=G.T Fs G use the explicitly anchored real incidence already
    checked by ChargeSpace.  solve_pair must map original scalar coordinates,
    including any declared permutation/equilibration in its owned factor.
    Each nonzero application always takes one original defect correction.
    """
    def __init__(self, space, solve_pair, *, retain=None):
        if not isinstance(space, ChargeSpace) or not callable(solve_pair):
            raise ValueError('Original ChargeSpace and bounded paired scalar action required')
        if retain is not None and not callable(retain):
            raise ValueError('Retained-array callback must be callable')
        self.space, self.solve_pair, self.retain = space, solve_pair, retain

    def edge_action(self, high, low):
        high, low = _pair(high, low, self.space.a.shape[0])
        for matrix in (self.space.r, self.space.a, self.space.left):
            high, low = self.space._apply(matrix, high, low)
        return high, low

    def _save(self, stage, **arrays):
        if self.retain:
            self.retain(stage, **{key: value.copy() for key, value in arrays.items()})

    @staticmethod
    def _relative(high, low, rhs_high, rhs_low):
        denominator = np.linalg.norm(rhs_high + rhs_low, axis=0)
        numerator = np.linalg.norm(high + low, axis=0)
        exact_zero = np.all((rhs_high == 0) & (rhs_low == 0), axis=0)
        if (not np.isfinite(denominator).all() or not np.isfinite(numerator).all()
                or np.any((denominator == 0) & ~exact_zero)):
            raise ValueError('Uninformative or nonfinite charge normalization; no denominator floor')
        relative = np.zeros_like(denominator)
        np.divide(numerator, denominator, out=relative, where=~exact_zero)
        relative[exact_zero & (numerator != 0)] = np.inf
        return relative, exact_zero

    def apply(self, rhs_high, rhs_low, base_high, base_low, *, context=None):
        n = self.space.a.shape[0]
        rhs_high, rhs_low = _pair(rhs_high, rhs_low, n)
        base_high, base_low = _pair(base_high, base_low, n)
        if rhs_high.shape != base_high.shape:
            raise ValueError('Complete same-column RHS and base action required')
        started = time.monotonic()
        self._save('input', rhs_high=rhs_high, rhs_low=rhs_low,
                   base_high=base_high, base_low=base_low)
        clock = time.monotonic()
        ah, al = self.edge_action(base_high, base_low)
        th, tl = add_twofold_state(-ah, -al, rhs_high)
        th, tl = add_twofold_state(th, tl, rhs_low)
        bh, bl = self.space._apply(self.space.gt, th, tl)
        self._save('base_residual', action_high=ah, action_low=al,
                   residual_high=th, residual_low=tl, charge_high=bh, charge_low=bl)
        projection_seconds = time.monotonic() - clock
        _, zero = self._relative(bh, bl, bh, bl)
        receipt = dict(context=context, original_charge_residual_tolerance=1e-10,
            zero_RHS_columns=zero.tolist(), original_edge_projection_seconds=projection_seconds,
            original_charge_actions=[], scalar_pair_solve_seconds=[], fixed_defect_corrections=1,
            outer_Maxwell_convergence=False, physical_qualification=False)
        if zero.all():
            receipt.update(fixed_defect_corrections=0, original_charge_relative_residuals=[0.] * len(zero),
                           elapsed_seconds=time.monotonic()-started)
            self._save('output', high=base_high, low=base_low)
            return base_high.copy(), base_low.copy(), receipt

        def solve(high, low):
            clock = time.monotonic()
            qh, ql = self.solve_pair(high.copy(), low.copy())
            qh, ql = _pair(qh, ql, self.space.g.shape[1])
            if qh.shape != high.shape:
                raise ValueError('Scalar action changed source roster')
            receipt['scalar_pair_solve_seconds'].append(time.monotonic()-clock)
            return qh, ql

        qh, ql = solve(bh, bl)
        for step in range(2):
            clock = time.monotonic()
            kh, kl = self.space.action(qh, ql)
            eh, el = add_twofold_state(-kh, -kl, bh)
            eh, el = add_twofold_state(eh, el, bl)
            relative, _ = self._relative(eh, el, bh, bl)
            receipt['original_charge_actions'].append(dict(step=step,
                seconds=time.monotonic()-clock, relative_residuals=relative.tolist()))
            self._save('charge_step_'+str(step), high=qh, low=ql,
                action_high=kh, action_low=kl, residual_high=eh, residual_low=el)
            if step == 0:
                dh, dl = solve(eh, el)
                self._save('defect_correction', high=dh, low=dl)
                qh, ql = add_twofold_state(qh, ql, dh)
                qh, ql = add_twofold_state(qh, ql, dl)
        receipt['original_charge_relative_residuals'] = relative.tolist()
        if not np.isfinite(relative).all() or np.any(relative > 1e-10):
            raise ExactChargeError('Original nested charge correction failed unchanged gate', receipt,
                dict(rhs_high=bh, rhs_low=bl, high=qh, low=ql,
                     residual_high=eh, residual_low=el))
        clock = time.monotonic()
        dh, dl = self.space._apply(self.space.g, qh, ql)
        high, low = add_twofold_state(base_high, base_low, dh)
        high, low = add_twofold_state(high, low, dl)
        self._save('lift', high=dh, low=dl)
        self._save('output', high=high, low=low)
        receipt.update(lift_seconds=time.monotonic()-clock, elapsed_seconds=time.monotonic()-started)
        return high, low, receipt
