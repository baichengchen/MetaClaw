"""Actual retained v242 point export: one header, bad original Unit=m input."""
from pathlib import Path
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import hfss60_native as native

FIXTURE=Path(__file__).parent/'fixtures/v242-point-export-wrong-input-unit.fld'
EXPRESSION='MCRFIC60_POINTS_Ex_real'


def actual_rows():return np.loadtxt(FIXTURE,skiprows=1,ndmin=2)


def test_actual_one_header_file_retains_all_six_samples():
    rows=actual_rows()
    actual=native._read_point_scalar(FIXTURE,rows[:,:3],EXPRESSION)
    assert actual.shape==(6,4)
    np.testing.assert_array_equal(actual,rows)


def test_point_file_uses_installed_native_meter_alias_without_scaling_si_coordinates(tmp_path):
    from ansys.aedt.core.generic.constants import AEDT_UNITS
    path=tmp_path/'points.pts';xyz=actual_rows()[:,:3]*1000
    native._write_point_file(path,xyz)
    header=path.read_text().splitlines()[0]
    assert header=='Unit=meter' and AEDT_UNITS['Length'][header.split('=')[1]]==1.
    np.testing.assert_allclose(np.loadtxt(path,skiprows=1),xyz,rtol=0,atol=0)


def test_actual_wrong_input_units_remain_rejected_not_relabelled():
    with pytest.raises(ValueError,match='coordinate'):
        native._read_point_scalar(FIXTURE,actual_rows()[:,:3]*1000,EXPRESSION)


@pytest.mark.parametrize('defect',['header','extra_header','drop_first','reorder','nan','extra_column'])
def test_point_scalar_rejects_wrong_header_roster_and_nonfinite_values(tmp_path,defect):
    lines=FIXTURE.read_text().splitlines();rows=actual_rows();header=lines[0]
    if defect=='header':header='Scalar data "other"'
    if defect=='extra_header':header+='\nX,Y,Z,Value'
    if defect=='drop_first':rows=rows[1:]
    if defect=='reorder':rows=rows[::-1]
    if defect=='nan':rows[2,3]=np.nan
    if defect=='extra_column':rows=np.c_[rows,np.ones(len(rows))]
    path=tmp_path/'bad.fld'
    with path.open('w') as out:
        out.write(header+'\n');np.savetxt(out,rows)
    with pytest.raises(ValueError):native._read_point_scalar(path,actual_rows()[:,:3],EXPRESSION)
