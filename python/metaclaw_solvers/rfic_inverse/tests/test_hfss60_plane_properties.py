"""Actual retained native grammar; portable data only, no installed vendor API."""
import copy,json
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_inverse import hfss60_modal_native as m

def original():
    return json.loads((Path(__file__).parent/'fixtures/hfss-modal-cutplane-v242.json').read_text())

def test_actual_schema_old_predicate_fails_corrected_binding_passes():
    actual=original();props=actual['raw_properties']
    assert props.get('Orientation')!='Global'
    proof=m._plot_plane_properties(props,-2,actual['model_units'])
    assert proof['native_root_and_normal_readback_verified'] is True
    assert proof['root_point_mm']==['-2','0','0'] and proof['normal_vector']==['1','0','0']

def test_both_labels_must_agree_and_original_spelling_remains_valid():
    actual=original();props=actual['raw_properties'];props['Orientation']='Global'
    assert m._plot_plane_properties(props,-2,'mm')['coordinate_system']=='Global'
    props.pop('Coordinate System')
    assert m._plot_plane_properties(props,-2,'mm')['coordinate_system_property_names']==['Orientation']

@pytest.mark.parametrize('kind',['contradiction','missing','root','normal','nan','unit','short'])
def test_physical_or_coordinate_system_mismatch_refuses(kind):
    props=copy.deepcopy(original()['raw_properties']);units='mm'
    if kind=='contradiction':props['Orientation']='Local'
    if kind=='missing':props.pop('Coordinate System')
    if kind=='root':props['Root point']='-.25,0,0'
    if kind=='normal':props['Normal']='0,1,0'
    if kind=='nan':props['Normal']='NaN,0,0'
    if kind=='unit':units='m'
    if kind=='short':props['Root point']='-2,0'
    with pytest.raises(ValueError):m._plot_plane_properties(props,-2,units)
