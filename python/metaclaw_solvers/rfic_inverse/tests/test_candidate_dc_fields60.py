import json
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import candidate_dc_fields60 as field
from metaclaw_solvers.rfic_inverse import candidate_static_basis60 as basis
from metaclaw_solvers.rfic_inverse.tests.test_candidate_static_basis60 import system
from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc60 import slab


def test_low_only_spatial_voltage_survives_large_common_mode():
    vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    gradient=np.array([[[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]])
    high=np.full(4,1e16);low=vertices[:,0]
    jh,jl,eh,el=field.cell_fields(high,low,np.arange(4).reshape(1,4),gradient,np.array([2.]),np.array([1/6]))
    np.testing.assert_array_equal(jh+jl,[[-2.,0.,0.]])
    np.testing.assert_allclose(eh+el,[1/3],rtol=1e-15)


@pytest.mark.parametrize('axis',[0,1,2])
def test_complete_cube_section_signed_and_absolute_flux_independent(axis):
    nodes,tets,_,_=slab();vertices=nodes[tets]
    high=np.zeros((len(tets),3));high[:,axis]=2.;low=np.zeros_like(high)
    row=field.section_observation(vertices,high,low,axis,.2718281828459045,checkpoint=lambda:None)
    assert row['area_m2']==pytest.approx(1.,rel=1e-14)
    assert row['signed_current_A']==pytest.approx(2.,rel=1e-14)
    assert row['absolute_current_A']==pytest.approx(2.,rel=1e-14)
    high[:len(tets)//2,axis]*=-1
    row=field.section_observation(vertices,high,low,axis,.2718281828459045,checkpoint=lambda:None)
    assert row['absolute_current_A']>=abs(row['signed_current_A'])


def test_coplanar_mesh_vertex_section_refused():
    n,t,_,_=slab()
    with pytest.raises(ValueError,match='vertex'):
        field.section_observation(n[t],np.ones((len(t),3)),np.zeros((len(t),3)),0,.5,checkpoint=lambda:None)


def fixture(tmp_path):
    s=system(13);directory=(tmp_path/'basis').resolve()
    r=basis.produce_basis(s,directory,factor_nnz_limit=2*s.interior_count**2,
        memory_budget_bytes=2**30,checkpoint=lambda:None,admit=lambda n:None)
    with np.load(directory/r['final_state_file']) as z:high=z['high'];low=z['low']
    with np.load(directory/'refined-reduction-arrays.npz') as z:reduction={k:z[k] for k in z.files}
    objects=[];fragments=[];tags=[]
    for i in range(13):
        for half in range(2):
            x=2*i+.5*half;name=f'part_{i}_{half}';tag=len(objects)+1
            objects.append(dict(object_id=name,layer_id='gds:8:0',outer_um=[[x,0.],[x+.5,0.],[x+.5,1.],[x,1.]],
                holes_um=[],z_min_um=0.,thickness_um=1.,conductivity_S_m=float((5 if half==0 else 10)+i),
                relative_permittivity=1.,net_id=f'net{i}'))
            fragments.append(dict(tag=tag,original_conductor_ids=[name]));tags.extend([tag]*6)
    scene=dict(candidate_id='manufactured26',numerical_geometry=dict(conductors=objects),
               layout=dict(layers=[dict(id='gds:8:0',name='Metal1')]))
    contract=dict(independently_supplied_descriptor=dict(numerical_electrodes=[]),
                  primitive_provenance=[dict(id=o['object_id'],original=o) for o in objects])
    raw=dict(nodes_um=s.nodes_m/1e-6,tetrahedra=s.tetrahedra,cell_cad_volume_tags=np.array(tags,np.int64))
    replay=dict(bound=dict(system=s,estimated_combined_workspace_bytes=s.estimated_workspace_bytes),
                high=high,low=low,numerical_reduction=reduction)
    voltages={name:(.2 if j%2==0 else .8) for j,name in enumerate(s.contact_ids)}
    return replay,voltages,scene,contract,raw,dict(validation=dict(fragments=fragments))


def test_all26_contact_actual_voltage_fields_and_both_metal_axes(tmp_path):
    args=fixture(tmp_path)
    # Use original nodes in micrometres chosen so unit replay is exact.
    s=args[0]['bound']['system']
    if not np.array_equal(args[4]['nodes_um']*1e-6,s.nodes_m):
        pytest.fail('Manufactured raw geometry must roundtrip exactly')
    out=field.observe_current_fields(*args,memory_budget_bytes=2**30,checkpoint=lambda:None)
    assert out['all_physical_objects_observed'] and out['all_requested_section_areas_verified']
    assert out['physical_objects']==26 and out['conducting_cells']==156
    assert out['Joule_relative_error']<1e-12
    assert all(len(row['sections'])==6 for row in out['objects'])
    assert all({sec['axis'] for sec in row['sections']}=={0,1} for row in out['objects'])
    assert not out['native_point_authenticated'] and not out['physical_qualification']
    assert not out['crowding_qualified'] and not out['temperature_conditions_qualified']


def test_missing_last_native_voltage_is_refused(tmp_path):
    args=fixture(tmp_path);args[1].pop(next(reversed(args[1])))
    with pytest.raises(ValueError,match='26 native'):field.observe_current_fields(*args,memory_budget_bytes=2**30,checkpoint=lambda:None)


def test_raw_mesh_change_refused_before_field_work(tmp_path):
    args=fixture(tmp_path);args[4]['nodes_um'][0,0]+=.1
    with pytest.raises(ValueError,match='geometry'):field.observe_current_fields(*args,memory_budget_bytes=2**30,checkpoint=lambda:None)


def test_reference_limits_include_each_cut_and_true_transverse_width():
    assert field._reference('Via1')==.0004
    assert field._reference('TopVia1')==.0014
    assert field._reference('TopVia2')==.01
    assert field._reference('Metal1',16.28)==pytest.approx(.01628)
    assert field._reference('Metal2',.61)==pytest.approx(.00122)
    assert field._reference('TopMetal1',3.86)==pytest.approx(.0579)
    with pytest.raises(ValueError):field._reference('unknown',2.)


def test_opposed_subdomain_flux_cannot_cancel_the_absolute_current_gate():
    nodes,tets,_,_=slab();high=np.zeros((len(tets),3));low=np.zeros_like(high)
    high[:6,1]=2.;high[6:,1]=-2.
    # y=constant cuts both x half-cubes. Their analytic areas are1/2 each.
    value=field.section_observation(nodes[tets],high,low,1,field.FRACTIONS[0],checkpoint=lambda:None)
    assert value['area_m2']==pytest.approx(1.,abs=2e-15)
    assert value['signed_current_A']==pytest.approx(0.,abs=2e-15)
    assert value['absolute_current_A']==pytest.approx(2.,abs=2e-15)


def test_shared_material_contributors_do_not_duplicate_complete_power_or_each_section(tmp_path):
    from copy import deepcopy
    args=fixture(tmp_path);scene=args[2];contract=args[3];cad=args[5]
    # Two same-layer objects exactly share one physical fragment. They each
    # describe its section; their inclusive loss bounds must never be added.
    original=scene['numerical_geometry']['conductors'][0]
    overlay=deepcopy(original);overlay['object_id']='same_material_overlap'
    scene['numerical_geometry']['conductors'].append(overlay)
    contract['primitive_provenance'].append(dict(id=overlay['object_id'],original=overlay))
    cad['validation']['fragments'][0]['original_conductor_ids'].append(overlay['object_id'])
    result=field.observe_current_fields(*args,memory_budget_bytes=2**30,checkpoint=lambda:None)
    rows={r['object_id']:r for r in result['objects']};left=rows[original['object_id']];right=rows[overlay['object_id']]
    assert left['cells']==right['cells']==6 and left['sections']==right['sections']
    assert left['exclusive_Joule_W']==right['exclusive_Joule_W']==0
    assert left['inclusive_Joule_upper_W']==right['inclusive_Joule_upper_W']>0
    assert sum(g['Joule_W'] for g in result['exclusive_fragment_groups'])==pytest.approx(result['complete_original_cell_Joule_W'],rel=1e-14)
    assert sum(r['inclusive_Joule_upper_W'] for r in result['objects'])>result['complete_original_cell_Joule_W']
    assert result['fragment_loss_counted_once'] and not result['inclusive_object_bounds_additive']
    # Asymmetric0.5x1um rectangle: current alongx crosses1um width; alongy
    # crosses0.5um width. Neither length nor the larger dimension substitutes.
    for section in left['sections']:
        width=1. if section['axis']==0 else .5
        assert section['transverse_width_um']==width
        assert section['PDK_reference_current_A']==pytest.approx(width*.001)
        assert section['area_m2']==pytest.approx(width*1e-12,rel=1e-13)
