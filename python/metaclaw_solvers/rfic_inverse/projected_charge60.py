"""Original paired charge-constrained start/restart and Krylov complement.

This is a numerical operator control, not continuum-port or amplifier evidence.
Fs=L A R, Q=G.T and K=Q Fs G are unchanged. A particular state is computed from
the actual source (no retained native warm state); a homogeneous projected base
action keeps each flexible basis column in ker(Q Fs). Original whole-system
acceptance remains with the caller's independent A/B/C checker.
"""
from __future__ import annotations
import numpy as np
from .charge_correction60 import _pair
from .exact_charge60 import ExactChargeCorrection, ExactChargeError
from .maxwell_solve import add_twofold_state


class ChargeComplement:
    """Affine state projection and homogeneous preconditioner using original Fs.

    Start/restart: u <- u + G K^-1 Q(b-Fs u).
    Flexible basis: z <- z - G K^-1 Q Fs z.
    Both use the existing fixed paired defect correction, then independently
    reapply original Fs/Q to the lifted output. No theoretical curl identity,
    rounded K authority, fitted coefficient or native solution is substituted.
    """
    def __init__(self, correction, rhs_high, rhs_low, base_precondition, *, retain=None):
        if not isinstance(correction, ExactChargeCorrection) or not callable(base_precondition):
            raise ValueError('Original charge correction and bounded base action required')
        if retain is not None and not callable(retain):
            raise ValueError('Retained-array callback must be callable')
        n=correction.space.a.shape[0]
        rhs_high,rhs_low=_pair(rhs_high,rhs_low,n)
        source_norm=float(np.linalg.norm(rhs_high+rhs_low))
        if rhs_high.shape[1]!=1 or not np.isfinite(source_norm) or source_norm==0:
            raise ValueError('One informative original paired numerical source required')
        self.correction=correction;self.space=correction.space
        self.rh,self.rl=rhs_high.copy(),rhs_low.copy()
        self.base=base_precondition;self.retain=retain;self.receipts=[]
        self.qh,self.ql=self.space._apply(self.space.gt,self.rh,self.rl)
        self.source_charge_norm=float(np.linalg.norm(self.qh+self.ql))
        if (not np.isfinite(self.source_charge_norm)
                or (self.source_charge_norm==0 and np.any((self.qh!=0)|(self.ql!=0)))):
            raise ValueError('Nonfinite or underflowed nonzero source-charge norm')
        # This Frobenius upper bound is an explicit backward-error scale for
        # a homogeneous target. It is not a physical residual tolerance floor.
        self.q_frobenius=float(np.linalg.norm(self.space.gt.data))
        self.zero_charge_source_scale=self.q_frobenius*source_norm
        if not np.isfinite(self.zero_charge_source_scale) or self.zero_charge_source_scale<=0:
            raise ValueError('Uninformative homogeneous charge normalization')

    def residual(self,high,low):
        ah,al=self.correction.edge_action(high,low)
        h,l=add_twofold_state(-ah,-al,self.rh)
        return add_twofold_state(h,l,self.rl)

    def _save(self,kind,iteration,receipt,**arrays):
        self.receipts.append(dict(kind=kind,iteration=iteration,**receipt))
        if self.retain:
            self.retain(kind,iteration,dict(receipt),**{k:v.copy() for k,v in arrays.items()})

    def project_state(self,high,low,iteration):
        if type(iteration) is not int or iteration<0:
            raise ValueError('Explicit nonnegative original iteration required')
        high,low=_pair(high,low,len(self.rh))
        if iteration==0 and (np.any(high) or np.any(low)):
            raise ValueError('Computed particular start requires exactly zero input state')
        ph,pl,local=self.correction.apply(self.rh,self.rl,high,low,
            context=dict(kind='particular_start' if iteration==0 else 'affine_restart',iteration=iteration))
        rh,rl=self.residual(ph,pl)
        qh,ql=self.space._apply(self.space.gt,rh,rl)
        denominator=self.source_charge_norm or self.zero_charge_source_scale
        relative=float(np.linalg.norm(qh+ql)/denominator)
        receipt=dict(local_correction=local,full_lift_charge_relative_residual=relative,
            denominator=denominator,normalization='original Qb norm' if self.source_charge_norm else 'Frobenius(Q)*norm(b) for exactly charge-free source',
            original_charge_gate=1e-10,whole_Maxwell_accepted=False,physical_qualification=False)
        arrays=dict(high=ph,low=pl,residual_high=rh,residual_low=rl,charge_high=qh,charge_low=ql)
        self._save('state',iteration,receipt,**arrays)
        if not np.isfinite(relative) or relative>1e-10:
            raise ExactChargeError('Full lifted state failed original charge constraint',receipt,arrays)
        return ph,pl

    def precondition(self,vector,iteration):
        vector,_=_pair(vector,np.zeros_like(vector),len(self.rh))
        if vector.shape!=self.rh.shape or type(iteration) is not int or iteration<1:
            raise ValueError('Same-column Arnoldi vector and positive iteration required')
        h,l=self.base(vector.copy(),iteration);h,l=_pair(h,l,len(self.rh))
        zero=np.zeros_like(self.rh)
        ph,pl,local=self.correction.apply(zero,zero,h,l,
            context=dict(kind='homogeneous_basis',iteration=iteration))
        ah,al=self.correction.edge_action(ph,pl)
        qh,ql=self.space._apply(self.space.gt,ah,al)
        numerator=float(np.linalg.norm(qh+ql))
        denominator=self.q_frobenius*float(np.linalg.norm(ah+al))
        relative=(numerator/denominator if denominator else (0. if numerator==0 else np.inf))
        receipt=dict(local_correction=local,full_lift_homogeneous_charge_backward_error=relative,
            denominator=denominator,normalization='Frobenius(Q)*norm(Fs z), explicit homogeneous backward-error scale',
            original_charge_gate=1e-10,whole_Maxwell_accepted=False,physical_qualification=False)
        arrays=dict(high=ph,low=pl,action_high=ah,action_low=al,charge_high=qh,charge_low=ql)
        self._save('basis',iteration,receipt,**arrays)
        if not np.isfinite(relative) or relative>1e-10:
            raise ExactChargeError('Full lifted basis failed homogeneous original charge constraint',receipt,arrays)
        return ph,pl
