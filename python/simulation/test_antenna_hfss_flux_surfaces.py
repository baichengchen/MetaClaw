"""Orientation and physical-domain checks for native nested-box diagnostics."""
from pathlib import Path
from types import SimpleNamespace
import json
import pytest

from simulation.adapters.hfss_construction import antenna_flux_surfaces as flux
from simulation.adapters.hfss_construction.data_protocol import require_yaml_path, document_bytes


def test_signed_closed_box_obeys_divergence_theorem_for_linear_field(tmp_path):
    class Calculator:
        def CalcStack(self,_):pass
        def EnterQty(self,value):assert value=='Poynting'
        def CalcOp(self,value):
            if value.startswith('Scalar'):self.axis=('ScalarX','ScalarY','ScalarZ').index(value)
        def ExportToFile(self,path,points,solution,intrinsics,options):
            rows=Path(points).read_text().splitlines()[1:]
            # P=(x,y,z) has divergence3, including nonzero signed inward faces.
            Path(path).write_text('\n'.join(row+' '+row.split()[self.axis] for row in rows))
    hfss=SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda _:Calculator()),
        modeler=SimpleNamespace(object_names=['Cu','PLA','Region']))
    boxes=[{'id':'shifted','bounds_m':[-2,3,-3,4,-4,5],'samples_per_axis':[4,8]}]
    backend=SimpleNamespace(write_json_create_once=lambda p,r:require_yaml_path(p).write_bytes(document_bytes(r)))
    result=flux.export(hfss,boxes,[-1,1,-1,1,-1,1],[-10,10,-10,10,-10,10],
        {'frequencies_hz':[60e9],'solution':'study : DesignSweep'},tmp_path/'out',backend)
    assert [q['outward_power_w'] for q in result['boxes'][0]['quadratures']]==pytest.approx([3*5*7*9]*2)
    assert all(Path(p).is_file() for p in result['native_files'])
    assert not result['geometry_modified'] and not result['qualified']


@pytest.mark.parametrize('bounds',[
    [-1,2,-2,2,-2,2],[-11,2,-2,2,-2,2],[-2,2,-2,2,.5,2],[-2,2,-2,float('nan'),-2,2]])
def test_touching_or_crossing_material_or_exterior_rejects(bounds):
    with pytest.raises(ValueError):flux.validate_boxes([{'id':'b','bounds_m':bounds,'samples_per_axis':[4,8]}],
        [-1,1,-1,1,-1,1],[-10,10,-10,10,-10,10])


def test_production_complex_eh_flux_retains_all_raw_components_and_final_declared_level(tmp_path,monkeypatch):
    def cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    class Calculator:
        def CalcStack(self,_):pass
        def EnterQty(self,value):self.quantity=value
        def CalcOp(self,value):
            if value.startswith('Scalar'):self.axis=('ScalarX','ScalarY','ScalarZ').index(value)
            else:self.part=value
        def ExportToFile(self,path,points,solution,intrinsics,options):
            assert solution=='study : DesignSweep'
            assert intrinsics==['Freq:=','60000000000Hz','Phase:=','0deg']
            assert options==['NAME:ExportOption','IncludePtInOutput:=',True,
                'RefCSName:=','Global','PtInSI:=',True,'FieldInRefCS:=',True]
            rows=[]
            for line in Path(points).read_text().splitlines()[1:]:
                p=[float(v) for v in line.split()];e=[-p[1],p[0],0.]
                h=[-v/(p[0]**2+p[1]**2) for v in cross(e,p)]
                # Both complex fields carry (1+j): only conjugated peak-phasor
                # Poynting with the factor1/2 gives exactly P=(x,y,z).
                value=(e if self.quantity=='E' else h)[self.axis]
                rows.append(line+' '+str(value))
            Path(path).write_text('\n'.join(rows))
    hfss=SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda _:Calculator()),
        modeler=SimpleNamespace(object_names=['Cu','PLA','Region']))
    box={'id':'frozen','bounds_m':[-2,2,-2,2,-2,2],'samples_per_axis':[4,8,16]}
    monkeypatch.setattr(flux,'physical_and_exterior',lambda *a:([-1,1]*3,[-10,10]*3))
    backend=SimpleNamespace(write_json_create_once=lambda p,r:require_yaml_path(p).write_bytes(document_bytes(r)))
    simir={'metadata':{'canonical_design':{'request':{'hfss_numerics':{'radiation_flux_box':box}}}}}
    result=flux.export_production(hfss,simir,{},
        {'frequencies_hz':[60e9],'solution':'study : DesignSweep'},tmp_path/'out',backend)
    assert [q['outward_power_w'] for q in result['quadratures']]==pytest.approx([192.]*3)
    assert result['radiated_power_w']==pytest.approx(192.) and result['production_samples_per_axis']==16
    assert len(result['native_files'])==3*6*9+1 and all(Path(p).is_file() for p in result['native_files'])
    assert result['component_units']=={'E':'V/m','H':'A/m'} and result['qualified'] is False
    assert result['unit_provenance']=={'basis':'documented_driven_hfss_mks_contract',
        'native_unit_getter_used':False,'reference':flux.UNIT_REFERENCE}
    for q in result['quadratures']:
        for face in q['faces']:
            u,v=(face['axis']+1)%3,(face['axis']+2)%3
            assert set(face['components'])=={'E'+str(u),'E'+str(v),'H'+str(u),'H'+str(v)}
            for component in face['components'].values():
                assert component['export_real']==component['export_imag']=={
                    'solution':'study : DesignSweep',
                    'intrinsics':['Freq:=','60000000000Hz','Phase:=','0deg'],
                    'options':['NAME:ExportOption','IncludePtInOutput:=',True,
                        'RefCSName:=','Global','PtInSI:=',True,'FieldInRefCS:=',True]}


def test_production_control_is_single_explicit_box_and_can_request_one_frozen_level():
    from simulation.simir.antenna_scene import validate_hfss_numerics
    box={'id':'half','bounds_m':[-2,2]*3,'samples_per_axis':[128]}
    assert validate_hfss_numerics({'radiation_flux_box':box})['radiation_flux_box']==box
    for change in ({'samples_per_axis':[]},{'samples_per_axis':[64,32]},{'samples_per_axis':[True]},
                   {'bounds_m':[-2,2,-2,2,2,-2]},{'derived_from_balance':True}):
        with pytest.raises(ValueError):validate_hfss_numerics({'radiation_flux_box':box|change})


def test_flux_scalar_bound_override_is_explicit_and_bounded(tmp_path):
    path=tmp_path/'sample.fld';path.write_text('0 0 0 1\n')
    assert flux.parse_scalar(path,[[0,0,0]],max_bytes=32*1024*1024)==[1.]
    for bound in (1,True,32*1024*1024+1):
        with pytest.raises(ValueError):flux.parse_scalar(path,[[0,0,0]],max_bytes=bound)
