"""Observed native v242 wrapper plus strict independent modal OO evidence."""
from pathlib import Path
from copy import deepcopy
import pytest
from metaclaw_core.aedt_edit.document import AedtDocument
from simulation.adapters.hfss_construction import pcb_line_readback as reader
from simulation.adapters.hfss_construction.coax_saved_fields import _direct
from simulation.test_hfss_pcb_line import NativeFixture,native_text
FIXTURE=Path(__file__).parent/'tests/fixtures/pcb-v242-native07-boundary-setup.aedt.txt'
BASE=('AnsoftProject','HFSSModel')

def actual():return b"$begin 'AnsoftProject'\n$begin 'HFSSModel'\n"+FIXTURE.read_bytes()+b"$end 'HFSSModel'\n$end 'AnsoftProject'\n"

def test_actual_native07_wrapper_has_exact_eight_source_bound_records():
 d=AedtDocument(actual());scope,names=reader._saved_boundary_scope(d,BASE)
 assert scope==BASE+('BoundarySetup','Boundaries')
 assert names==['open_radiation_yneg','open_radiation_ypos','open_radiation_top','open_radiation_bottom','open_radiation_xneg','open_radiation_xpos','P1','P2']
 from simulation.adapters.hfss_construction.coax_curvature import _scalars
 expected={'open_radiation_yneg':148,'open_radiation_ypos':161,'open_radiation_top':174,'open_radiation_bottom':187,'open_radiation_xneg':200,'open_radiation_xpos':213,'P1':122,'P2':135}
 for name,identity in expected.items():
  lines,_=_direct(d,scope+(name,));values=_scalars(d,scope+(name,))
  assert [x for x in lines if x.startswith('Objects(')]==[f'Objects({identity})']
  assert values['BoundType']==('Wave Port'if name.startswith('P')else'Radiation')
  if name.startswith('P'):
   assert 'RenormalizeAllTerminals'not in values
   _,modes=_direct(d,scope+(name,'Modes'));assert modes==['Mode1','Mode2','Mode3']
   for mode in modes:assert _scalars(d,scope+(name,'Modes',mode))['RenormImp']=='50ohm'

@pytest.mark.parametrize('change',['flat','duplicate_container','extra_framework','missing_container'])
def test_ambiguous_or_wrong_saved_wrapper_refuses(change):
 raw=actual()
 if change=='flat':raw=raw.replace(b"$begin 'Boundaries'",b'').replace(b"$end 'Boundaries'",b'')
 if change=='duplicate_container':raw=raw.replace(b"$end 'BoundarySetup'",b"$begin 'Boundaries'\n$end 'Boundaries'\n$end 'BoundarySetup'")
 if change=='extra_framework':raw=raw.replace(b"$end 'BoundarySetup'",b"$begin 'Foreign'\n$end 'Foreign'\n$end 'BoundarySetup'")
 if change=='missing_container':raw=raw.replace(b"'Boundaries'",b"'WrongBoundaries'")
 with pytest.raises((ValueError,RuntimeError)):reader._saved_boundary_scope(AedtDocument(raw),BASE)

@pytest.mark.parametrize('change',[None,False,1,'true',float('nan')])
def test_missing_or_wrong_uncached_native_renorm_flag_refuses(change):
 n=NativeFixture()
 if change is None:n.port_oo['P1'].pop('Renorm All Modes')
 else:n.port_oo['P1']['Renorm All Modes']=change
 with pytest.raises((ValueError,RuntimeError)):reader.observe(n,n.source,material_bindings=n.material_bindings())

@pytest.mark.parametrize('value',['75ohm','nanohm','1e-999ohm','50W',True,None])
def test_wrong_missing_nonfinite_underflow_or_wrong_unit_native_impedance_refuses(value):
 n=NativeFixture();n.port_oo['P2']['Renorm Imped']=value
 with pytest.raises((ValueError,RuntimeError)):reader.observe(n,n.source,material_bindings=n.material_bindings())

def test_uncached_both_ports_and_equivalent_units_saved_absent_flag_is_not_assumed():
 n=NativeFixture();n.port_oo['P1']['Renorm Imped']='5e1ohm';native=reader.observe(n,n.source,material_bindings=n.material_bindings())
 assert all((p,key)in n.port_oo_reads for p in('P1','P2')for key in('GetPropNames','Renorm All Modes','Renorm Imped'))
 raw=native_text(n).replace(b'RenormalizeAllTerminals=true\n',b'')
 assert reader.verify_saved(raw,n.source,native,phase='saved_before_reopen')['verified']
 assert all(v['uncached']and v['absent_saved_flag_not_assumed']for v in native['port_renormalization'].values())
 for p in('P1','P2'):
  missing=deepcopy(native);missing['port_renormalization'].pop(p)
  with pytest.raises(ValueError):reader.verify_saved(raw,n.source,missing,phase='saved_before_reopen')

@pytest.mark.parametrize('switch',[b'RenormalizeAllTerminals=false',b'DoRenorm=false',b'RenormalizeAllTerminals=1'])
def test_contradictory_saved_renorm_switch_refuses_despite_true_native(switch):
 n=NativeFixture();native=reader.observe(n,n.source,material_bindings=n.material_bindings())
 raw=native_text(n).replace(b'RenormalizeAllTerminals=true',switch)
 with pytest.raises(ValueError):reader.verify_saved(raw,n.source,native,phase='saved_before_reopen')

@pytest.mark.parametrize('change',['extra','missing','duplicate','type','assignment'])
def test_wrong_native_saved_boundary_roster_type_assignment_refuses(change):
 n=NativeFixture();native=reader.observe(n,n.source,material_bindings=n.material_bindings());raw=native_text(n)
 if change=='extra':raw=raw.replace(b"$end 'Boundaries'",b"$begin 'Foreign'\nBoundType='Radiation'\n$end 'Foreign'\n$end 'Boundaries'")
 if change=='missing':raw=raw.replace(b"'P2'",b"'WrongPort'")
 if change=='duplicate':raw=raw.replace(b"$end 'Boundaries'",b"$begin 'P1'\n$end 'P1'\n$end 'Boundaries'")
 if change=='type':raw=raw.replace(b"BoundType='Radiation'",b"BoundType='Perfect E'")
 if change=='assignment':raw=raw.replace(('Objects('+str(n.ids['port_in'])+')').encode(),b'Objects(999999)')
 with pytest.raises((ValueError,RuntimeError)):reader.verify_saved(raw,n.source,native,phase='saved_before_reopen')


def test_missing_flag_retains_actual_raw_roster_and_nonfinite_preserves_repr():
 n=NativeFixture();n.port_oo['P1'].pop('Renorm All Modes')
 with pytest.raises(ValueError)as caught:reader.observe(n,n.source,material_bindings=n.material_bindings())
 diagnostic=caught.value.native_material_diagnostic['native_port_renormalization']
 assert diagnostic['port']=='P1'and diagnostic['calls'][0]['raw']['value']==['Renorm Imped']
 assert diagnostic['verified']is False
 n=NativeFixture();n.port_oo['P1']['Renorm Imped']=float('nan')
 with pytest.raises(ValueError)as caught:reader.observe(n,n.source,material_bindings=n.material_bindings())
 calls=caught.value.native_material_diagnostic['native_port_renormalization']['calls']
 assert calls[-1]['arguments']==['Renorm Imped']and calls[-1]['primitive_repr']=='nan'
