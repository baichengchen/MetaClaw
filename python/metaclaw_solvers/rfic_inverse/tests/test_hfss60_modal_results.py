"""Manufactured source/field discrimination and real producer/reader controls."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse import hfss60_modal_results as reader,hfss60_modal_calibration as model
_EXPORT_CACHE={}


def manufactured(name):
    """Independent reciprocal lossless shunt3port completion for test data only."""
    points=model.quadrature_plan()['points_m'];e,h=reader.external_fields(name,points)
    s=reader.boundary_hypotheses()[name]
    if name=='transparent':return s,e,h
    g=1. if name.startswith('single') else 2.;beta=model.modal_parameters()['beta_per_m']
    z=model.modal_parameters()['voltage_current_impedance_ohm'];t=2*math.sqrt(g)/(2+g)
    full=np.zeros((5,5),complex);full[:4,:4]=s
    full[[0,2],4]=full[4,[0,2]]=t*np.exp(-1j*beta[0]*model.LENGTH)
    full[4,4]=(g-2)/(g+2)
    extra_e=np.empty((320,3),complex);extra_h=extra_e.copy()
    for left in (True,False):
        mask=points[:,0]<0 if left else points[:,0]>0
        coeff=np.zeros((2,2),complex);coeff[0,1 if left else 0]=-t*math.sqrt(z[0])
        extra_e[mask],extra_h[mask]=model.analytic_fields(points[mask],coeff)
    return full,np.dstack((e,extra_e)),np.dstack((h,extra_h))


def test_baseline_forward_phases_against_independent_tem_solution_at_actual_planes():
    q=model.quadrature_plan();e,h=reader.external_fields('transparent',q['points_m'])
    eta=math.sqrt(model.MU/model.EPSILON);beta=model.OMEGA*math.sqrt(model.MU*model.EPSILON)
    for column,sign in ((0,1),(2,-1)):
        phase=np.exp(-1j*beta*(sign*q['points_m'][:,0]+model.LENGTH))
        ez=math.sqrt(model.R)/model.H*phase
        np.testing.assert_allclose(e[:,2,column],ez,rtol=2e-15,atol=1e-13)
        np.testing.assert_allclose(h[:,1,column],-sign*ez/eta,rtol=2e-15,atol=1e-15)
        np.testing.assert_array_equal(e[:,:2,column],0.)
        np.testing.assert_array_equal(h[:,[0,2],column],0.)
    expected=np.exp(-2j*beta*model.LENGTH)
    assert abs(reader.boundary_hypotheses()['transparent'][2,0]-expected)<2e-15


@pytest.mark.parametrize('name',list(model.hypotheses()))
def test_all_fixed_hypotheses_are_uniquely_discriminated_with_actual_plane_phase(name):
    s,e,h=manufactured(name);design='A' if name=='transparent' else 'B'
    result=reader.compare(design,matrix=s,electric_rms=e,magnetic_rms=h)
    assert result['unique_matching_external_hypothesis']==name
    assert result['external_discrimination_passed'] and result['power_passed'] and result['quadrature_passed']
    assert result['scientific_qualification'] is False
    assert result['simultaneous_source_field_coherence_tested'] is False
    assert result['B_P_drive_field_accuracy_qualified'] is False


@pytest.mark.parametrize('defect',['phase','crossmode','peak_twice','H_missing','power_P','quadrature'])
def test_field_phase_normalization_crossmode_power_and_quadrature_are_not_fitted(defect):
    s,e,h=manufactured('single_shunt_natural')
    if defect=='phase':s*=np.exp(.2j)
    elif defect=='crossmode':s[1,0]=.04
    elif defect=='peak_twice':e*=math.sqrt(2);h*=math.sqrt(2)
    elif defect=='H_missing':h[:,:,1]=0
    elif defect=='power_P':s[4,4]=.9
    else:e[:32,:,0]*=1.1
    if defect=='H_missing':
        with pytest.raises(ValueError,match='Absent'):reader.compare('B',matrix=s,electric_rms=e,magnetic_rms=h)
    else:assert reader.compare('B',matrix=s,electric_rms=e,magnetic_rms=h)['external_discrimination_passed'] is False


def test_no_closest_or_ambiguous_hypothesis_is_promoted(monkeypatch):
    s,e,h=manufactured('transparent');s[0,0]=.2
    assert reader.compare('A',matrix=s,electric_rms=e,magnetic_rms=h)['unique_matching_external_hypothesis'] is None
    s,e,h=manufactured('transparent');old=reader.boundary_hypotheses();old['single_shunt_natural']=old['transparent']
    original=reader.external_fields
    monkeypatch.setattr(reader,'boundary_hypotheses',lambda:old)
    monkeypatch.setattr(reader,'external_fields',lambda name,p:original('transparent' if name=='single_shunt_natural' else name,p))
    result=reader.compare('A',matrix=s,electric_rms=e,magnetic_rms=h)
    assert result['unique_matching_external_hypothesis'] is None and not result['external_discrimination_passed']


def write_touchstone(path,s):
    row=[60.]+[v for value in s.flat for v in (value.real,value.imag)]
    path.write_text('# GHz S RI R 50\n'+' '.join(format(v,'.17g') for v in row)+'\n',encoding='ascii')


@pytest.fixture
def exports(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_modal_native import case,source_app
    from metaclaw_solvers.rfic_inverse import hfss60_native,hfss60_modal_native
    def make(design):
        key=(str(tmp_path.parent),design)
        if key in _EXPORT_CACHE:return _EXPORT_CACHE[key]
        s,e,h=manufactured('transparent' if design=='A' else 'single_shunt_natural')
        value=case(design);scene=model.fixture(design);app=source_app(scene,tmp_path/(design+'-project'));q=model.quadrature_plan();root=tmp_path/design
        e*=math.sqrt(2);h*=math.sqrt(2)
        def fields(hfss,roster,solution,freq,prefix,point_file,**kwargs):
            index=next(i for i,n in enumerate(scene['source_order']) if app.osolution.assignment[n][0]=='1W')
            complex_values=np.column_stack((e[:,:,index],h[:,:,index]));paths=[]
            for k,channel in enumerate(reader.CHANNELS):
                path=Path(str(prefix)+'_points_'+channel+'.fld')
                scalar=complex_values[:,k//2].real if k%2==0 else complex_values[:,k//2].imag
                with path.open('w',encoding='ascii') as stream:
                    stream.write('Scalar data "MCRFIC60_POINTS_'+channel+'"\n')
                    np.savetxt(stream,np.column_stack((q['points_m'],scalar)),fmt='%.17g')
                paths.append(str(path))
            return paths,q['points_m'],e[:,:,index],h[:,:,index]
        monkeypatch.setattr(hfss60_native,'_export_point_fields',fields)
        def component(expression,**kwargs):
            left,right=expression[2:-1].split(',');v=s[scene['source_order'].index(left),scene['source_order'].index(right)]
            return [60.],[v.real if kwargs['formula']=='real' else v.imag]
        app.post=SimpleNamespace(get_solution_data=lambda **kwargs:SimpleNamespace(units_sweeps={'Freq':'GHz'},get_expression_data=component))
        def touchstone(**kwargs):write_touchstone(Path(kwargs['output_file']),s);return kwargs['output_file']
        app.export_touchstone=touchstone
        hfss60_modal_native.export_case(app,value,output_dir=root,checkpoint=lambda:None,backend=None,byte_limit=8*2**20)
        _EXPORT_CACHE[key]=root
        return root
    return make


@pytest.mark.parametrize('design',['A','B'])
def test_complete_real_codec_producer_to_original_scalar_network_projection_reader(exports,design):
    root=exports(design);result=reader.read_exports(root,design)
    assert result['raw_replay']['scalar_files_replayed']==(48 if design=='A' else 60)
    assert reader.compare(design,matrix=result['S'],electric_rms=result['E_rms'],magnetic_rms=result['H_rms'])['external_discrimination_passed']


@pytest.mark.parametrize('defect',['missing','coordinate','header','value','phase','restore','frequency','nan','bool','projection','pointunit','touchstone'])
def test_raw_missing_corrupt_misbound_values_are_refused(exports,defect):
    root=exports('A');path=root/'basis_00_points_Ez_real.fld';record=yaml_io.read_yaml(root/'readback.yaml')
    originals={p:p.read_bytes() for p in (path,root/'readback.yaml',root/'modal-basis.npz',root/'quadrature.pts',root/'native-network.s4p')}
    if defect=='missing':path.unlink()
    elif defect in ('coordinate','header','value'):
        text=path.read_text()
        if defect=='header':text=text.replace('Ez_real','Ey_real')
        else:
            lines=text.splitlines();row=lines[1].split();row[0 if defect=='coordinate' else 3]='99';lines[1]=' '.join(row);text='\n'.join(lines)
        path.write_text(text)
    elif defect=='phase':record['source_states'][0]['before']['raw_phases'][0]='180deg'
    elif defect=='restore':record['restored_source']['raw_magnitudes'][0]='9W'
    elif defect=='frequency':record['network_components'][0]['frequency_raw']=61.
    elif defect=='nan':record['network_components'][0]['value']='NaN'
    elif defect=='bool':record['network_components'][0]['value']=True
    elif defect=='pointunit':(root/'quadrature.pts').write_text((root/'quadrature.pts').read_text().replace('meter','mm'))
    elif defect=='touchstone':write_touchstone(root/'native-network.s4p',np.eye(4,dtype=complex))
    else:
        packed=root/'modal-basis.npz'
        with np.load(packed) as p:data={k:p[k].copy() for k in p.files}
        data['section_V_rms_V'][0,0,0]+=1.;np.savez(packed,**data)
    yaml_io.write_yaml(root/'readback.yaml',record,overwrite=True)
    try:
        with pytest.raises((ValueError,KeyError,TypeError)):reader.read_exports(root,'A')
    finally:
        # Only this operation's manufactured fixture is reused; no previous
        # failed attempt or native record is modified. Each mutation is explicit.
        for p,data in originals.items():p.write_bytes(data)


def test_touchstone_row_order_and_no_inferred_renormalization(tmp_path):
    s=np.arange(16).reshape(4,4).astype(complex)+.2j;path=tmp_path/'n.s4p';write_touchstone(path,s)
    result,meta=reader.touchstone(path,4);np.testing.assert_array_equal(s,result)
    assert meta['header_reference_not_used_to_renormalize']
    path.write_text(path.read_text()+'60 1 0\n')
    with pytest.raises(ValueError,match='Complete single'):reader.touchstone(path,4)
