import struct
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.residual_diagnostic import analyze_failed_column


def test_checker_exposes_cancellation_in_binary64_without_changing_operator(tmp_path):
    # Exact binary64 inputs whose first row product is1 rather than float64sum0.
    prefix=tmp_path/'failed';n=5;s=2
    offsets=np.array([0,3,4,5,5,5],dtype='<i8');columns=np.array([0,1,2,1,2],dtype='<i8')
    values=np.array([1e16,1,-1e16,1,1],dtype='<c16')
    wire=b'MCAPF001'+struct.pack('<QQQ',n,len(values),s)+offsets.tobytes()+columns.tobytes()+values.tobytes()+np.array([3,4],dtype='<i8').tobytes()
    (tmp_path/'failed.apf').write_bytes(wire)
    np.array([1,1,1,0,0],dtype='<c16').tofile(str(prefix)+'.state.bin')
    np.array([1,1,1,0,0],dtype='<c16').tofile(str(prefix)+'.rhs.bin')
    result=analyze_failed_column(prefix,tmp_path/'result.yaml')
    assert result['decimal80_residual']==0 and result['decimal80_passed']
    assert result['checker_only'] and result['no_alternative_EM_solution_generated']


def test_failed_capture_shape_is_not_guessed(tmp_path):
    prefix=tmp_path/'bad';(tmp_path/'bad.apf').write_bytes(b'not an exact CSR')
    with pytest.raises(ValueError,match='wire format'):analyze_failed_column(prefix,tmp_path/'out.yaml')
