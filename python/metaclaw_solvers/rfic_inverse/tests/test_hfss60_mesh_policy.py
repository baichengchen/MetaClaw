"""Pure numerical policy controls; no native runtime or solver imports."""
from copy import deepcopy
import pytest

from metaclaw_solvers.rfic_inverse import hfss60_mesh_policy as subject


def fixture():
    materials=[];nodes=[];bodies=[]
    classes=[('metal','conductor',1.,58000000.),('oxide','background',4.1,0.),
             ('passive','background',6.6,0.),('substrate','background',11.9,2.),
             ('epi','background',11.9,5.),('air','background',1.,0.),('physical_domain','domain',1.,0.)]
    for identity,role,eps,sigma in classes:
        values=dict(relative_permittivity=eps,relative_permeability=1.,conductivity=sigma,loss_tangent=0.)
        em={name:dict(kind='constant',value=value,source_ref='original') for name,value in values.items()}
        em['conductivity']['unit']='S/m'
        materials.append(dict(id='m_'+identity,domains={'em':em},provenance=['unchanged']))
        # A 5nm partition width must not become a volume length rule.
        nodes.append(dict(id=identity,geometry=dict(kind='box',parameters={'size':[.005,10.,10.]}),
                          material_slots=[dict(slot='body',material_id='m_'+identity)]))
        bodies.append(dict(node_id=identity,role=role,canonical_object_id=identity))
    excitations=[];caps=[];boundaries=[]
    for k in range(16):
        target='source_'+str(k)
        nodes.append(dict(id=target,geometry=dict(kind='plane',parameters={'size':[1.,.2]}),material_slots=[]))
        excitations.append(dict(id='P'+str(k+1),kind='lumped_port',target_node=target,waveform={'signed':'unchanged'}))
    for k in range(26):
        target='cap_'+str(k);name='pec_'+target
        nodes.append(dict(id=target,geometry=dict(kind='plane',parameters={'size':[.2,.2]}),material_slots=[]))
        caps.append(dict(contact_id='C'+str(k),node_id=target,boundary_id=name,grounded=False,voltage_fixed=False,added_material=False))
        boundaries.append(dict(id=name,kind='pec',target=target,properties={'floating':'unchanged'}))
    return dict(units={'length':'um'},nodes=nodes,materials=materials,excitations=excitations,boundaries=boundaries,
        frames=[{'unchanged':'frame'}],relations=[],
        studies=[dict(id='original',frequency={'value':60e9,'unit':'Hz'},
            solver_hints={'evidence_policy':{'max_delta_s':.01,'maximum_passes':12,'basis_order':1}},
            mesh=dict(resolution='adaptive',other_setting={'keep':True},local_refinements=[{'original':True}]),sweeps=['unchanged'])],
        metadata=dict(rfic60={'finite_volume_material_policy':dict(schema='metaclaw.rfic60-finite-volume-material-policy/1',solve_inside=True,objects=bodies)},
            rfic60_conditional=dict(member=subject.MEMBER,purpose='conditional_diagnostic',
                physical_qualification=False,production_admission=False,finite_volume_conductors=True,
                surface_impedance_substitution=False,cap_manifest=caps,original_source_incidence=['unchanged'])))


def test_region_volume_and_surface_mapping_preserves_every_other_input():
    source=fixture();prior=deepcopy(source);result=subject.apply_region_policy(source)
    assert source==prior and result is not source
    actual=result['studies'][0]['mesh']['local_refinements'];by={row['target']:row for row in actual}
    assert len(actual)==49
    for name,length in [('metal',.8),('oxide',5.),('passive',5.),('substrate',25.),('epi',25.),('air',subject.AIR_LENGTH_UM),('physical_domain',subject.AIR_LENGTH_UM)]:
        assert by[name]['max_cell_size']=={'value':length,'unit':'um'}
        assert by[name]['inside_selection'] is True and by[name]['maximum_elements'] is None
    for prefix,count,length in [('source_',16,.1),('cap_',26,.025)]:
        for k in range(count):
            assert by[prefix+str(k)]['max_cell_size']=={'value':length,'unit':'um'}
            assert by[prefix+str(k)]['inside_selection'] is False
    assert all(row['maximum_elements'] is None for row in actual)
    assert subject.apply_region_policy(result)==result
    receipt=result['metadata']['rfic60_conditional'].pop('numerical_mesh_policy')
    assert receipt['volume_operations']==7 and not receipt['native_mesh_generated'] and not receipt['physical_qualification']
    result['studies'][0]['mesh']['local_refinements']=prior['studies'][0]['mesh']['local_refinements']
    assert result==prior


@pytest.mark.parametrize('mutation',[
    lambda s:s['units'].update(length='mm'),
    lambda s:s['studies'][0]['frequency'].update(value=61e9),
    lambda s:s['metadata']['rfic60_conditional'].update(physical_qualification=True),
    lambda s:s['metadata']['rfic60_conditional'].update(surface_impedance_substitution=True),
    lambda s:s['metadata']['rfic60']['finite_volume_material_policy'].update(solve_inside=False),
    lambda s:s['metadata']['rfic60'].update(background_union={}),
    lambda s:s['materials'][1]['domains']['em']['relative_permittivity'].update(value=2.2),
    lambda s:s['materials'][0]['domains']['em']['conductivity'].update(unit='S/cm'),
    lambda s:s['materials'][0]['domains']['em']['conductivity'].update(value=True),
    lambda s:s['materials'][0]['domains']['em']['conductivity'].update(value=float('nan')),
    lambda s:s['materials'][0]['domains']['em']['conductivity'].update(kind='frequency_table'),
    lambda s:s['nodes'][0]['geometry']['parameters'].update(size=[0.,1.,1.]),
    lambda s:s['metadata']['rfic60']['finite_volume_material_policy']['objects'].pop(0),
    lambda s:s['excitations'].pop(),
    lambda s:s['excitations'][1].update(target_node='source_0'),
    lambda s:s['metadata']['rfic60_conditional']['cap_manifest'][0].update(grounded=True),
    lambda s:s['boundaries'][0].update(target='cap_1'),
])
def test_unknown_physics_incomplete_rosters_and_model_substitution_refuse(mutation):
    source=fixture();mutation(source)
    with pytest.raises(ValueError):subject.apply_region_policy(source)


def test_explicit_policy_identity_and_no_solver_imports():
    with pytest.raises(ValueError):subject.apply_region_policy(fixture(),policy_id='coarser_unreviewed')
    assert subject.AIR_LENGTH_UM==pytest.approx(499.65409666666665)
    assert 'ansys' not in subject.__dict__ and 'numpy' not in subject.__dict__
