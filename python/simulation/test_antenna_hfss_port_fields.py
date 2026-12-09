"""Complex aperture voltage, SI units, orientation and missing sample checks."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import antenna_port_fields as fields
from metaclaw_core.antenna_coupon_contract import coupon_scene


@pytest.mark.parametrize('offset',[0.,25e-6,-25e-6])
def test_oriented_voltage_preserves_source_plane_and_finite_branch_variation(tmp_path,offset):
    scene = coupon_scene(); calls = []
    class Calculator:
        def CalcStack(self, operation): pass
        def EnterQty(self, quantity): assert quantity == 'E'
        def CalcOp(self, operation):
            if operation.startswith('Scalar'):self.component=operation
            else:self.part=operation
            calls.append(operation)
        def ExportToFile(self, output, points, solution, intrinsics, options):
            assert intrinsics == ['Freq:=','60000000000Hz','Phase:=','0deg']
            rows = Path(points).read_text().splitlines(); assert rows[0] == 'Unit=meter'
            values = []
            for row in rows[1:]:
                x,y,z = map(float,row.split()); assert z == .0002+offset
                value = (-100000 if self.part == 'Real' else -100000*y/.00015) if self.component=='ScalarX' else 0.
                values.append(row+' '+str(value))
            Path(output).write_text('Native XYZ scalar\n'+'\n'.join(values))
    calc = Calculator(); hfss = SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda _:calc))
    simir = {'metadata': {'canonical_design': {'request': {'scene': scene}}}}
    result = fields.export(hfss,simir,{'solution':'study_design : DesignSweep','s11':[[0,0]]},tmp_path/'observation',offset_m=offset)
    assert result['geometry_modified'] is False
    assert result['port_equivalence_qualified'] is False
    if offset==0:assert result['field_to_modal_voltage_relative_difference'] < 1e-14
    else:assert result['field_to_modal_voltage_relative_difference'] is None
    assert result['positive_normal_offset_m']==offset
    assert result['is_port_plane'] is (offset==0)
    assert result['quadrature_relative_change'] < 1e-14
    assert result['quadratures'][-1]['relative_branch_deviation_max'] == pytest.approx(31/32)
    assert result['quadratures'][-1]['relative_pointwise_field_deviation_max']==pytest.approx(31/32)
    assert result['quadratures'][-1]['relative_within_line_field_deviation_max']<1e-14
    assert result['quadratures'][-1]['electric_vector_component_profiles']['y']['max_absolute_magnitude_v_m']==0
    assert calls == [item for _ in range(4) for axis in ('ScalarX','ScalarY','ScalarZ') for part in ('Real','Imag') for item in (axis,part)]
    assert len(result['actual_integration_line_quadratures'])==2
    assert complex(*result['actual_integration_line_quadratures'][-1]['voltage_ri'])==pytest.approx(10+0j)
    assert all(Path(p).is_file() for p in result['native_files'])


@pytest.mark.parametrize('text', ['0 0 0 NaN', '0 0 0 1\n0 0 0 1', '0.001 0 0 1', '0 0 0 1 2'])
def test_missing_nonfinite_misaligned_or_vector_rows_fail(text,tmp_path):
    path=tmp_path/'bad.fld'; path.write_text(text)
    with pytest.raises(ValueError): fields.parse_scalar(path,[[0,0,0]])


def test_integration_line_off_plane_or_outside_width_rejects():
    import copy
    port=coupon_scene()['ports'][0]
    for axis in (1,2):
        changed=copy.deepcopy(port)
        for point in changed['integration_line_m']:point[axis]+=1
        with pytest.raises(ValueError,match='actual aperture plane'):
            fields.points(changed,16)
