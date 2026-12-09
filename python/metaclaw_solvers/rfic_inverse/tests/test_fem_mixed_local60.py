import struct
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import fem_mixed_local60 as m

def test_complete3_12_sidecar_rebind(tmp_path):
    offsets=np.array([0,3,15],np.int64);exponents=np.r_[np.full(2,-19),np.full(15,19)]
    p=tmp_path/'layout.bin';d=m.write(p,2,offsets,exponents,memory_budget_bytes=2**20)
    assert struct.unpack('<QQq',p.read_bytes()[8:32])==(2,3,19)
    assert np.array_equal(np.frombuffer(p.read_bytes()[32:],'<i8'),offsets)
    assert not d['offsets'].flags.writeable
    with pytest.raises(FileExistsError):m.write(p,2,offsets,exponents,memory_budget_bytes=2**20)

@pytest.mark.parametrize('bad',[[1,4,16],[0,4,15],[0,3,14],[0,12,3]])
def test_malformed_offsets(bad):
    with pytest.raises(ValueError):m.layout(2,np.array(bad,np.int64),np.r_[[-10,-10],np.full(15,10)],memory_budget_bytes=2**20)

def test_wrong_scale_and_admission_before_scan(monkeypatch):
    o=np.array([0,3],np.int64);e=np.array([-10,10,10,9],np.int64)
    with pytest.raises(ValueError):m.layout(1,o,e,memory_budget_bytes=2**20)
    with monkeypatch.context() as c:
        c.setattr(np,'isfinite',lambda *a,**k:(_ for _ in ()).throw(AssertionError('scan')))
        a=np.ones((4,1),complex);z=np.ones((3,1),complex)
        with pytest.raises(MemoryError):m.reference_ratios(a,a,z,z,o,memory_budget_bytes=1)

@pytest.mark.parametrize('sources',[1,3,17])
def test_full_defect_authority_and_sourcewise_floor(sources):
    o=np.array([0,3,15],np.int64);r=np.zeros((17,sources),complex);b=r.copy();b[0]=1
    r[2]=1.5e-10;e=np.ones((15,sources),complex);h=-e
    d=m.reference_ratios(r,b,e,h,o,memory_budget_bytes=2**20)
    assert np.all(d['original_SI_global']==1.5e-10) and not d['original_SI_gates_passed']
    # The separately rounded block sums cancel, but cannot replace full defect.
    assert np.all(d['original_SI_local'][0]>0)
    r[2]=0;d=m.reference_ratios(r,b,e,h,o,memory_budget_bytes=2**20)
    assert d['original_SI_gates_passed']

def test_overflow_nonfinite_and_lower_source_refusals():
    o=np.array([0,3],np.int64);r=np.zeros((4,1),complex);b=r.copy();b[0]=1;e=np.ones((3,1),complex)
    for data in (np.full((3,1),complex(np.nan,0)),np.full((3,1),1.7e308+1.7e308j)):
        with pytest.raises(ValueError):m.reference_ratios(r,b,data,e,o,memory_budget_bytes=2**20)
    b[1]=1
    with pytest.raises(ValueError):m.reference_ratios(r,b,e,e,o,memory_budget_bytes=2**20)
