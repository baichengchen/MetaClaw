"""Actual v242 micrometre header with SI sample coordinates; no native launch."""
from pathlib import Path
import hashlib
import pytest
from simulation.adapters.hfss_construction.backend import load_backend

FIXTURE=Path(__file__).parent/'tests/fixtures/canonical-design/v242-rfic60-grid-um.fld'
GRID={'point_count':75,'samples_xyz':[5,5,3],'start_m':[0.,-5e-6,.5e-6],
    'stop_m':[40e-6,5e-6,1.5e-6],'step_m':[10e-6,2.5e-6,.5e-6],'tolerance_m':1e-12}

def parse(path):
    raw=path.read_bytes()
    record={'path':str(path),'size_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    return load_backend()._parse_bound_complex_vector_field_export(path,'Ex_real','MCV1_57cf8af0a099_Ex_real',record,GRID)

def test_actual_native_micrometre_header_agrees_with_independent_si_grid():
    result=parse(FIXTURE)
    assert result['point_count']==75
    assert result['undefined_point_count']==0

@pytest.mark.parametrize('mutation',['wrong_unit','unitless','wrong_extent','nan','row_order'])
def test_micrometre_support_does_not_weaken_bound_grid_or_finite_samples(tmp_path,mutation):
    rows=FIXTURE.read_text().splitlines()
    if mutation=='wrong_unit':rows[0]=rows[0].replace('um','mm')
    if mutation=='unitless':rows[0]=rows[0].replace('um','')
    if mutation=='wrong_extent':rows[0]=rows[0].replace('40um','41um')
    if mutation=='nan':rows[2]=rows[2].rsplit(maxsplit=1)[0]+' nan'
    if mutation=='row_order':rows[2],rows[3]=rows[3],rows[2]
    target=tmp_path/'bad.fld';target.write_text('\n'.join(rows)+'\n')
    with pytest.raises(RuntimeError):parse(target)
