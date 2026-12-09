"""Original SI mixed stopping sidecar and reference ratios; no solver dispatch.

The producer must independently bind the original SI/scaled CSR pair. This
module binds the complete per-cell offsets and exact reciprocal row exponents;
an APF file alone does not establish the intended original physical units.
"""
from pathlib import Path
import struct
import numpy as np


def layout(electric_size,offsets,row_exponents,*,memory_budget_bytes):
    if type(electric_size)!=int or electric_size<1:raise ValueError('Positive electric size')
    for a,name in ((offsets,'offsets'),(row_exponents,'row exponents')):
        if not isinstance(a,np.ndarray) or a.ndim!=1 or a.dtype.kind!='i':raise ValueError('Integer ndarray '+name)
    if type(memory_budget_bytes)!=int or memory_budget_bytes<4096+offsets.size*64+row_exponents.nbytes:raise MemoryError('Mixed layout pre-scan memory admission')
    if len(offsets)<2 or offsets[0]!=0 or np.any(offsets<0):raise ValueError('Complete nonnegative offsets')
    differences=np.diff(offsets.astype(np.int64))
    if not np.isin(differences,[3,12]).all() or int(offsets[-1])+electric_size!=len(row_exponents):raise ValueError('Complete3/12 auxiliary layout')
    exponent=int(row_exponents[electric_size])
    if not -500<=exponent<=500 or np.any(row_exponents[:electric_size]!=-exponent) or np.any(row_exponents[electric_size:]!=exponent):raise ValueError('Exact reciprocal uniform block congruence required')
    result=offsets.astype('<i8',copy=True);result.flags.writeable=False
    return dict(electric_size=electric_size,offsets=result,auxiliary_exponent=exponent,
                original_SI_CSR_binding_required=True,physical_qualification=False)


def write(path,electric_size,offsets,row_exponents,*,memory_budget_bytes):
    p=layout(electric_size,offsets,row_exponents,memory_budget_bytes=memory_budget_bytes)
    with Path(path).open('xb') as f:
        f.write(b'MCMLOC01'+struct.pack('<QQq',electric_size,len(p['offsets']),p['auxiliary_exponent']))
        f.write(p['offsets'].tobytes())
    return p


def reference_ratios(original_residual,original_rhs,electric_part,auxiliary_part,offsets,*,memory_budget_bytes):
    """Use full ordered original row defect as numerator; block sums only scale.

    Both state components must already have entered the caller's original CSR
    products. This routine never substitutes D E minus a rounded W z product.
    """
    arrays=(original_residual,original_rhs,electric_part,auxiliary_part)
    if any(not isinstance(a,np.ndarray) or a.dtype!=np.complex128 or a.ndim!=2 for a in arrays):raise ValueError('Original complex128 matrix observations required')
    if not isinstance(offsets,np.ndarray) or offsets.dtype!=np.int64 or offsets.ndim!=1:raise ValueError('Exact original auxiliary offsets required')
    resident=sum(a.nbytes for a in arrays)+offsets.nbytes
    if type(memory_budget_bytes)!=int or memory_budget_bytes<4*resident+4096:raise MemoryError('Mixed reference pre-scan memory admission')
    if original_residual.shape!=original_rhs.shape or electric_part.shape!=auxiliary_part.shape or electric_part.shape[1]!=original_residual.shape[1] or not 1<=original_rhs.shape[1]<=64:raise ValueError('Complete source and product dimensions')
    naux=len(electric_part);ne=len(original_residual)-naux
    if ne<1 or len(offsets)<2 or offsets[0]!=0 or offsets[-1]!=naux or np.any(offsets<0) or np.any(offsets>naux) or not np.isin(np.diff(offsets),[3,12]).all():raise ValueError('Original complete3/12-cell partition')
    if any(not np.isfinite(a).all() for a in arrays) or np.any(original_rhs[ne:]!=0):raise ValueError('Finite homogeneous original lower equation required')
    def norm(a):
        out=np.zeros(a.shape[1])
        for column in range(a.shape[1]):
            parts=np.concatenate((a[:,column].real,a[:,column].imag));scale=np.max(abs(parts),initial=0.)
            out[column]=scale*np.sqrt(np.sum((parts/scale)**2)) if scale else 0.
        if not np.isfinite(out).all():raise ValueError('Derived norm overflow')
        return out
    numerator=[];scales=[]
    for begin,end in zip(offsets[:-1],offsets[1:]):
        numerator.append(norm(original_residual[ne+begin:ne+end]));scales.append(norm(electric_part[begin:end])+norm(auxiliary_part[begin:end]))
    numerator=np.asarray(numerator);scales=np.asarray(scales);rhs=norm(original_rhs)
    if np.any(rhs<=0) or not np.isfinite(scales).all():raise ValueError('Invalid original source/scale')
    local=numerator/np.maximum(scales,np.maximum(scales.max(axis=0)*1e-12,1e-300));global_=norm(original_residual)/rhs
    if not np.isfinite(local).all() or not np.isfinite(global_).all():raise ValueError('Nonfinite derived residual ratio')
    return dict(original_SI_global=global_,original_SI_local=local,all_cells=len(offsets)-1,
        original_SI_gates_passed=bool(np.all(global_<=1e-10) and np.all(local<=1e-10)))
