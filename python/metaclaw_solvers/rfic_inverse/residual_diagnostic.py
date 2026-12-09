"""Independent high-precision residual of an exact small native failed state.

This is a checker only. It never generates a field, bank or search result, and
never substitutes a CPU electromagnetic solve for the native PNGF operator.
"""
from pathlib import Path
from decimal import Decimal,localcontext
import struct
import time
import numpy as np
from metaclaw_core import yaml_io


def analyze_failed_column(prefix,out):
    started=time.perf_counter()
    prefix=Path(prefix);data=Path(str(prefix)+'.apf').read_bytes()
    if data[:8]!=b'MCAPF001':raise ValueError('Exact native CSR wire format required')
    n,nnz,s=struct.unpack_from('<QQQ',data,8)
    if not 1<s<n<=100000:raise ValueError('Independent diagnostic is restricted to a small coupon')
    expected=32+(n+1)*8+nnz*24+s*8
    if len(data)!=expected:raise ValueError('Exact CSR array lengths disagree')
    offsets=np.frombuffer(data,'<i8',n+1,32)
    columns=np.frombuffer(data,'<i8',nnz,32+(n+1)*8)
    values=np.frombuffer(data,'<c16',nnz,32+(n+1)*8+nnz*8)
    state=np.fromfile(str(prefix)+'.state.bin',dtype='<c16')
    source=np.fromfile(str(prefix)+'.rhs.bin',dtype='<c16')
    if state.shape!=(n,) or source.shape!=(n,) or not np.isfinite(state).all() or not np.isfinite(source).all():
        raise ValueError('Exact finite native state/source required')
    if offsets[0]!=0 or offsets[-1]!=nnz or np.any(np.diff(offsets)<0) or np.any(columns<0) or np.any(columns>=n):
        raise ValueError('Malformed native CSR')
    interior=n-s
    residual64=np.empty(interior,dtype=complex)
    decimal_error2=Decimal(0);decimal_source2=Decimal(0)
    row_errors=[]
    with localcontext() as context:
        context.prec=80
        for row in range(interior):
            real=Decimal(0);imag=Decimal(0)
            begin,end=int(offsets[row]),int(offsets[row+1])
            residual64[row]=values[begin:end]@state[columns[begin:end]]-source[row]
            for k in range(begin,end):
                a=values[k];x=state[columns[k]]
                ar,ai=Decimal.from_float(float(a.real)),Decimal.from_float(float(a.imag))
                xr,xi=Decimal.from_float(float(x.real)),Decimal.from_float(float(x.imag))
                real+=ar*xr-ai*xi;imag+=ar*xi+ai*xr
            br,bi=Decimal.from_float(float(source[row].real)),Decimal.from_float(float(source[row].imag))
            real-=br;imag-=bi
            norm=real*real+imag*imag
            decimal_error2+=norm;decimal_source2+=br*br+bi*bi
            row_errors.append((float(norm),row))
        if decimal_source2<=0:raise ValueError('Zero source norm')
        residual80=float((decimal_error2/decimal_source2).sqrt())
    residual64norm=float(np.linalg.norm(residual64)/np.linalg.norm(source[:interior]))
    result=dict(schema='metahz.rfic-independent-csr-residual/1',prefix=str(prefix),
        checker_only=True,native_operator_dtype='complex128',native_state_dtype='complex128',
        accumulation_decimal_digits=80,native_unknowns=n,interior_unknowns=interior,nnz=nnz,
        binary64_residual=residual64norm,decimal80_residual=residual80,maximum=1e-10,
        decimal80_passed=residual80<=1e-10,
        largest_squared_residual_rows=[dict(row=row,squared_error=value) for value,row in sorted(row_errors,reverse=True)[:10]],
        no_alternative_EM_solution_generated=True,
        validation_elapsed_seconds=time.perf_counter()-started,
        interpretation='Independent evaluation of the exact stored native state; failingthischeckalone doesnot establish why the native correction stagnated')
    yaml_io.write_yaml(out,result,overwrite=False)
    return result
