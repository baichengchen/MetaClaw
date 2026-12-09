"""Radiation persistence tests use prescribed currents or retained solves, never new EM solves."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_core.flexible_antenna_contract import validate_encoded_array
from metaclaw_core.flexible_antenna_far_field import validate_far_field
from metaclaw_solvers.flexible_antenna import far_field, surface
from metaclaw_solvers.flexible_antenna.wire import build_wire_mesh


ROOT=Path(__file__).resolve().parents[4]


def wire_source(q=0.):
    mesh=build_wire_mesh(q)
    current=.1*(1+.3j)*np.cos(np.pi*mesh.material_u_m[1:-1]/.058)
    return dict(nodes_m=mesh.nodes_m,material_u_m=mesh.material_u_m,
        source_segments=mesh.source_segments,radius_m=mesh.radius_m,curvature_m_inv=q,
        frequency_hz=2.4e9,current_coefficients_a=current)


def minimal_frame(result,model='wire'):
    count=len(result['current_coefficients_a']) if model=='wire' else (
        len(result.coefficients_c_a)+2*result.basis.count)
    q=result['curvature_m_inv'] if model=='wire' else result.diagnostics['curvature_m_inv']
    index=round(q*15/40+15)
    pattern,_=far_field.pattern_from_currents(result,model)
    return dict(run_id='abcdefabcdef',solution_id=f'abcdefabcdef:{index:02}',
        geometry_solution_id=f'abcdefabcdef:{index:02}',field_solution_id=f'abcdefabcdef:{index:02}',
        backend_id='wire_mom' if model=='wire' else 'surface_mom',model_id=model,state_index=index,
        curvature_m_inv=q,project=dict(model=model,frequency_hz=2.4e9),
        current_basis=dict(kind='continuous_piecewise_linear_hats' if model=='wire' else 'rwg',coefficient_count=count),
        port=dict(radiated_power_w=pattern['radiated_power_w']))


def test_retained_wire_pattern_reuses_full_radiation_and_checks_actual_current(monkeypatch):
    result=wire_source(); frame=minimal_frame(result)
    original=far_field._evaluate; sizes=[]
    def evaluate(*args):
        sizes.append(len(args[2])); return original(*args)
    monkeypatch.setattr(far_field,'_evaluate',evaluate)
    frame['far_field'],provenance=far_field.pack_far_field(frame,result)
    assert sizes==[17]  # 512 directions were already calculated by radiation.
    assert provenance['pattern_source']=='retained_radiation_evaluation'
    assert provenance['reconstruction_elapsed_s']==0
    assert frame['far_field']['quadrature']['point_count']==512
    far_field.validate_far_field_current_coherence(frame,result)
    result['current_coefficients_a']*=1.01
    with pytest.raises(ValueError,match='actual solved current'):
        far_field.validate_far_field_current_coherence(frame,result)


def test_wire_radiation_retains_the_exact_last_power_integral():
    from metaclaw_solvers.flexible_antenna.wire_fields import wire_radiation,sphere_quadrature,wire_far_field
    result=wire_source(40.); mesh=far_field._wire_mesh(result)
    actual=wire_radiation(mesh,result['current_coefficients_a'],frequency_hz=2.4e9)
    pattern=actual['far_field_data']; directions,weights=sphere_quadrature(16,32)
    expected=wire_far_field(mesh,result['current_coefficients_a'],directions,frequency_hz=2.4e9,order=16)
    np.testing.assert_array_equal(pattern['electric_far_v'],expected)
    np.testing.assert_array_equal(pattern['solid_angle_weights_sr'],weights)
    assert pattern['radiated_power_w']==actual['radiated_power_w']


def test_flat_pattern_substitution_even_with_bent_power_is_rejected():
    flat=wire_source(); bent=wire_source(40.)
    flat_frame=minimal_frame(flat); frame=minimal_frame(bent)
    copied=deepcopy(flat['far_field_data'])
    target=bent['far_field_data']['radiated_power_w']
    copied['electric_far_v']*=np.sqrt(target/copied['radiated_power_w'])
    copied['radiated_power_w']=target; bent['far_field_data']=copied
    assert target!=flat_frame['port']['radiated_power_w']
    with pytest.raises(ValueError,match='actual solved current'):
        far_field.pack_far_field(frame,bent)


def test_surface_pattern_preserves_previous_formula_without_an_operator_solve():
    vertices=np.array([[1,1,1],[-1,-1,1],[-1,1,-1],[1,-1,-1]],float)*.01
    triangles=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    basis=surface.build_rwg(vertices,triangles)
    electric=(np.arange(6)+1j*np.arange(6,12))*.001
    magnetic=(np.arange(6,12)-1j*np.arange(6))*.1
    pattern=surface.radiation_pattern(basis,electric,magnetic,angular_order=16,quadrature_order=4)
    z,weights=np.polynomial.legendre.leggauss(16)
    zz,pp=np.meshgrid(z,2*np.pi*np.arange(32)/32,indexing='ij')
    directions=np.stack((np.sqrt(1-zz*zz)*np.cos(pp),np.sqrt(1-zz*zz)*np.sin(pp),zz),axis=-1).reshape(-1,3)
    expected=surface.far_fields(basis,electric,magnetic,directions,quadrature_order=4)
    old_power=float(np.dot(np.repeat(weights,32)*np.pi/16,np.sum(abs(expected)**2,axis=1))/(2*surface.ETA0))
    np.testing.assert_array_equal(pattern['directions'],directions)
    np.testing.assert_array_equal(pattern['electric_far_v'],expected)
    assert pattern['radiated_power_w']==old_power
    assert surface.radiation_power(basis,electric,magnetic)==old_power


def test_actual_retained_surface_io_roundtrip_keeps_pattern_and_original_solution(tmp_path,monkeypatch):
    from metaclaw_solvers.flexible_antenna.surface_io import load_surface_solution
    from metaclaw_solvers.flexible_antenna.surface_validation import save_solution
    receipt=ROOT/'research/flexible-antenna/surface-spooled-residual-20261005/small-finite-laminate/spooled.json'
    if not receipt.exists(): pytest.skip('Retained native source evidence is unavailable in this checkout')
    original=load_surface_solution(receipt)
    assert original.far_field_data is None  # Historical receipt remains supported.
    frame=minimal_frame(original,'printed')
    manifest,provenance=far_field.pack_far_field(frame,original)
    assert provenance['pattern_source']=='retained_radiation_evaluation'
    save_solution(original,tmp_path,'with-far')
    recovered=load_surface_solution(tmp_path/'with-far.json')
    np.testing.assert_array_equal(recovered.coefficients_c_a,original.coefficients_c_a)
    np.testing.assert_array_equal(recovered.far_field_data['electric_far_v'],original.far_field_data['electric_far_v'])
    assert recovered.diagnostics['total_s']==original.diagnostics['total_s']
    def no_new_pattern(*args,**kwargs): raise AssertionError('Full far pattern was already retained')
    monkeypatch.setattr(surface,'radiation_pattern',no_new_pattern)
    repacked,_=far_field.pack_far_field(frame,recovered)
    assert repacked==manifest
    frame['far_field']=repacked
    recovered.coefficients_m_v[0]+=.1
    with pytest.raises(ValueError,match='actual solved current'):
        far_field.validate_far_field_current_coherence(frame,recovered)


def test_actual_wire_frame_augmentation_preserves_native_evidence_and_reopens(tmp_path,monkeypatch):
    from metaclaw_solvers.flexible_antenna import wire,wire_fields
    from metaclaw_core.flexible_antenna_contract import validate_frame
    path=ROOT/'research/flexible-antenna/wire-w08-cold-warm-20261005/run-01/cold/frame-15.yaml'
    if not path.exists(): pytest.skip('Retained native source evidence is unavailable in this checkout')
    def forbidden(*args,**kwargs): raise AssertionError('Persistence must not solve or reconstruct near fields')
    monkeypatch.setattr(wire,'solve_wire',forbidden)
    monkeypatch.setattr(wire_fields,'evaluate_wire_fields',forbidden)
    original=yaml_io.read_yaml(path,max_bytes=8*1024**2)
    amended=far_field.augment_frame(original)
    for key,value in original.items():
        if key!='diagnostics': assert amended[key]==value
    for key,value in original['diagnostics'].items(): assert amended['diagnostics'][key]==value
    yaml_io.write_yaml(tmp_path/'actual.yaml',amended,max_bytes=8*1024**2)
    reopened=yaml_io.read_yaml(tmp_path/'actual.yaml',max_bytes=8*1024**2)
    validate_frame(reopened,reopened['project'],15)
    assert far_field.augment_frame(reopened)==reopened


@pytest.mark.parametrize('mutation',[
    lambda x:x.update(far_field_data={'angular_order':1000000,'source_quadrature_order':4}),
    lambda x:x['far_field_data'].update(eta_ohm=0),
    lambda x:x['far_field_data'].update(electric_far_v=np.zeros((512,2))),
])
def test_bad_retained_raw_pattern_fails_bounded_validation(mutation):
    result=wire_source(); frame=minimal_frame(result); mutation(result)
    with pytest.raises(ValueError): far_field.pack_far_field(frame,result)


@pytest.mark.parametrize('existing_backup',[False,True])
def test_far_upgrade_retains_original_and_resumes_after_backup_only(tmp_path,existing_backup):
    from metaclaw_solvers.flexible_antenna.surface_postprocess import _persist_far_field_upgrade
    original={'actual_original':1}; augmented=dict(original,far_field={'added':True})
    output=tmp_path/'frame-15.yaml'; backup=tmp_path/'frame-15.before-far-field.yaml'
    yaml_io.write_yaml(output,original)
    if existing_backup: yaml_io.write_yaml(backup,original)
    _persist_far_field_upgrade(output,original,augmented)
    assert yaml_io.read_yaml(output)==augmented
    assert yaml_io.read_yaml(backup)==original
    assert list(tmp_path.glob('frame-??.yaml'))==[output]


def test_far_upgrade_conflicting_backup_never_overwrites_original(tmp_path):
    from metaclaw_solvers.flexible_antenna.surface_postprocess import _persist_far_field_upgrade
    output=tmp_path/'frame-15.yaml'; backup=tmp_path/'frame-15.before-far-field.yaml'
    yaml_io.write_yaml(output,{'original':1}); yaml_io.write_yaml(backup,{'other':2})
    with pytest.raises(ValueError,match='backup differs'):
        _persist_far_field_upgrade(output,{'original':1},{'augmented':3})
    assert yaml_io.read_yaml(output)=={'original':1}
