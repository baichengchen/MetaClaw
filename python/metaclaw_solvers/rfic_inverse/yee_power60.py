"""Local discrete Poynting flux from a boundary-only curl commutator.

This independent observation uses E and H on their native staggered spaces.
It does not define flux as source work minus loss, change the fields, or admit
continuous-interface accuracy. Metrics/curl must be independently checked
against the original native operator. PML/material jumps need separate care.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import sparse
from .maxwell_solve import project_twofold


def _real(value, shape, name):
    if np.iscomplexobj(value):
        raise ValueError(f'Real {name} required')
    value=np.asarray(value, dtype=float)
    if value.shape!=shape or not np.isfinite(value).all():
        raise ValueError(f'Complete finite {name} required')
    return value


def boundary_operator(curl_e, magnetic_volumes_m3, electric_fraction,
                      magnetic_fraction, *, memory_budget_bytes):
    """Return K=(W_E DE.T-DE.T W_H) V_H, mapping H to electric work.

    DE is the real physical native curl before constitutive/PML scaling.
    W are explicitly frozen fractions of the native dual volumes in a region.
    Only entries joining different fractions survive; uniform interior entries
    cancel exactly before any field multiplication. Outward real flux is
    -Re(E* K H), for exp(+j omega t) and RMS fields.
    """
    if not sparse.issparse(curl_e) or curl_e.format!='csr':
        raise ValueError('Explicit physical curl CSR required')
    curl_e.check_format(full_check=True)
    if (np.iscomplexobj(curl_e.data) or not curl_e.has_canonical_format
            or not np.isfinite(curl_e.data).all() or min(curl_e.shape)<1):
        raise ValueError('Finite canonical real physical curl required')
    nh,ne=curl_e.shape
    vh=_real(magnetic_volumes_m3,(nh,),'magnetic volumes')
    we=_real(electric_fraction,(ne,),'electric volume fractions')
    wh=_real(magnetic_fraction,(nh,),'magnetic volume fractions')
    if np.any(vh<=0) or np.any(we<0) or np.any(we>1) or np.any(wh<0) or np.any(wh>1):
        raise ValueError('Positive metric and volume fractions in [0,1] required')
    estimate=96*curl_e.nnz+64*(nh+ne)
    if type(memory_budget_bytes) is not int or memory_budget_bytes<=0 or estimate>memory_budget_bytes:
        raise MemoryError('Boundary commutator allocation exceeds RAM ceiling')
    c=curl_e.tocoo()
    data=(we[c.col]-wh[c.row])*c.data*vh[c.row]
    keep=data!=0
    result=sparse.csr_matrix((data[keep],(c.col[keep],c.row[keep])),shape=(ne,nh))
    result.sort_indices()
    if not np.isfinite(result.data).all():
        raise ValueError('Nonfinite boundary metric product')
    return result


def outward_power(boundary, e_high, e_low, h_high, h_low, *, checkpoint=None):
    """RMS E/H bilinear boundary flux with explicit high/low field states.

    Keep the sign of the independently observed flux. No source, conductivity,
    material loss or native network is an input to this function.
    """
    if not sparse.issparse(boundary) or boundary.format!='csr':
        raise ValueError('Explicit boundary CSR required')
    boundary.check_format(full_check=True)
    if not boundary.has_canonical_format or not np.isfinite(boundary.data).all():
        raise ValueError('Finite canonical boundary CSR required')
    eh=np.asarray(e_high,complex);el=np.asarray(e_low,complex)
    hh=np.asarray(h_high,complex);hl=np.asarray(h_low,complex)
    if (eh.ndim!=2 or eh.shape[0]!=boundary.shape[0] or not eh.shape[1]
            or el.shape!=eh.shape or hh.shape!=(boundary.shape[1],eh.shape[1])
            or hl.shape!=hh.shape or not all(np.isfinite(v).all() for v in (eh,el,hh,hl))):
        raise ValueError('Complete finite same-source high/low E and H required')
    # Project before collapsing the potentially cancellation-sensitive H state.
    kh=project_twofold(boundary.astype(complex),hh,hl,checkpoint=checkpoint)
    result=[]
    for column in range(eh.shape[1]):
        if checkpoint:checkpoint()
        hi=np.conj(eh[:,column])*kh[:,column]
        lo=np.conj(el[:,column])*kh[:,column]
        real=math.fsum(hi.real)+math.fsum(lo.real)
        imag=math.fsum(hi.imag)+math.fsum(lo.imag)
        # The bilinear operator uses E* H; physical complex Poynting uses E H*.
        result.append(-complex(real,-imag))
    result=np.asarray(result)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite boundary power')
    return dict(complex_outward_VA=result,real_outward_W=result.real,
                boundary_entries=boundary.nnz,physical_eligibility=False,
                native_evidence_verified=False,
                scope='Discrete boundary observation; continuous surface accuracy unqualified')
