"""Explicit synthetic source-mask contract; no PDK/native/physical claims."""
from copy import deepcopy
import json
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_circuit_diagnostic import supplied


def development(baseline):
    roster={'XS1_npn13G3':'npn13G3','XS2_npn13G3':'npn13G3','XS1_CQ':'CQ1','XS1_C13':'C13','XS2_C13':'C13','XC_INT':'C13','XS1_R1':'R1','XS2_R1':'R1','LS1_LQ':'LQ1','LS2_LQ':'LQ1'}
    pins={'npn13G3':['C','B','E'],'CQ1':['PLUS','MINUS'],'C13':['PLUS','MINUS'],'R1':['PLUS0','MINUS0'],'LQ1':['LA','LB']}
    params={'npn13G3':dict(model='npn13G2',Nx=10,Ny=1,trise=''),'CQ1':dict(model='cap_cmim',w='5u',l='5u'),
        'C13':dict(model='cap_cmim',w='8u',l='8u'),'R1':dict(model='res_rhigh',w='2u',l='7u',b='0',ps='1'),
        'LQ1':dict(model='inductor2',w='2u',s='2u',d='30u',nr_r=1)}
    masters={}
    for name,names in pins.items():
        masters[name]=dict(id=name,source_parameters=params[name],polygons=[dict(id=name+'_mask',layer=8,datatype=0,
            hull_dbu=[[0,0],[100,0],[100,100],[0,100]],holes_dbu=[[[20,20],[20,30],[30,30],[30,20]]])],
            texts=[dict(layer=8,datatype=2,text='SYNTHETIC '+name,point_dbu=[50,50])],
            pins=[dict(terminal=pin,layer='Metal1',gds_layer=8,datatype=2,polygon_dbu=[[0,0],[10,0],[10,10],[0,10]]) for pin in names])
    leaves={l['id']:l for l in baseline['topology']['leaves']}
    occurrences=[dict(id=id,master_id=name,translation_dbu=[i*200,0],source_leaf=deepcopy(leaves[id]),
        ownership='unextracted_inductor_candidate' if name=='LQ1' else 'compact_model',connections=dict(zip(pins[name],leaves[id]['terminals']))) for i,(id,name) in enumerate(roster.items())]
    return dict(schema=c.DEVELOPMENT_SCHEMA,version='retained-ten-primitive-placement-20261004-v1',artifact_id='synthetic_development',
        source_binding=deepcopy(baseline['source_binding']),source_geometry_artifact_id=baseline['source_geometry_artifact_id'],
        baseline_execution_id=baseline['execution_receipt']['ledger_receipt']['id'],baseline_topology=deepcopy(baseline['topology']),
        status='placed_unrouted',coordinate_frame='TWO_CE_BLOCK_LOCAL_DBU',dbu_um=.005,bounds_dbu=[0,0,1900,100],reservation_bounds_um=[-10,-10,490,490],parent_transform=None,
        masters=masters,occurrences=occurrences,source_layers=[dict(layer=8,datatype=0,name='Metal1',role='conductor'),dict(layer=8,datatype=2,name='GDS 8/2',role='source_mask_unmapped')],
        unimplemented_fixture_leaves=[deepcopy(l) for l in baseline['topology']['leaves'] if l['id'] not in roster],
        unresolved_body_terminals=[dict(device_id=id,terminal='bn',net=leaves[id]['terminals'][-1]) for id,name in roster.items() if name in ('npn13G3','R1')],
        placement_policy=dict(algorithm='deterministic_bottom_left_no_rotation_v1',gap_um=20.,gap_origin='retained _amplifier placement design choice; not a process rule',inter_device_process_rules_verified=False),
        verification=deepcopy(c.DEVELOPMENT_VERIFICATION),limitations=['SYNTHETIC portable contract; geometry unqualified'],physical_qualified=False,rf_qualified=False,adopted=False)


def supplied_development():
    project,entry=supplied();entry['physical_development']=development(entry['reports'][0]);return project,entry


def test_complete_development_roundtrip_does_not_replace_ancestor_or_schematic():
    project,entry=supplied_development();before=deepcopy(entry)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    reopened=rfdesign.reopen_bundle(json.dumps(bundle))
    assert not has_errors(reopened['issues']) and reopened['circuit_diagnostics'][entry['id']]==before
    assert bundle['project']==project and bundle['evaluations']==[]
    assert len(entry['physical_development']['occurrences'])==10
    assert sum(len(entry['physical_development']['masters'][o['master_id']]['pins']) for o in entry['physical_development']['occurrences'])==22


@pytest.mark.parametrize('name,mutate',[
 ('same artifact',lambda d:d.update(artifact_id=d['source_geometry_artifact_id'])),
 ('wrong ancestor',lambda d:d['source_binding'].update(design_revision_id='rev_9999')),
 ('wrong execution',lambda d:d.update(baseline_execution_id='other')),
 ('wrong topology',lambda d:d['baseline_topology'].update(case='feedback_1k')),
 ('adoption',lambda d:d.update(adopted=True)),('qualification',lambda d:d.update(physical_qualified=True)),
 ('parent position',lambda d:d.update(parent_transform=[0,0,0])),('RF qualification',lambda d:d.update(rf_qualified=True)),
 ('unknown scope',lambda d:d.update(coordinate_frame='DIE')),
 ('missing master',lambda d:d['masters'].pop('CQ1')),('missing occurrence',lambda d:d['occurrences'].pop()),
 ('duplicate occurrence',lambda d:d['occurrences'].__setitem__(1,deepcopy(d['occurrences'][0]))),
 ('fractional transform',lambda d:d['occurrences'][0]['translation_dbu'].__setitem__(0,.5)),
 ('nonfinite polygon',lambda d:d['masters']['CQ1']['polygons'][0]['hull_dbu'][0].__setitem__(0,float('nan'))),
 ('missing pin',lambda d:d['masters']['npn13G3']['pins'].pop()),
 ('wrong intended net',lambda d:d['occurrences'][0]['connections'].update(B='S2_BASE')),
 ('wrong bounds',lambda d:d['bounds_dbu'].__setitem__(2,1)),
 ('missing fixture obligation',lambda d:d['unimplemented_fixture_leaves'].pop()),
 ('missing body obligation',lambda d:d['unresolved_body_terminals'].pop()),
 ('physical parameter mismatch',lambda d:d['masters']['CQ1']['source_parameters'].update(w='6u')),
 ('nonfinite parameter',lambda d:d['masters']['CQ1']['source_parameters'].update(w='NaN')),
 ('unknown layer role',lambda d:d['source_layers'][0].update(role='verified_RF')),
 ('lost source layer',lambda d:d['source_layers'].pop()),
 ('pin off grid',lambda d:d['masters']['CQ1']['pins'][0]['polygon_dbu'][0].__setitem__(0,.5)),
])
def test_development_mutations_fail_closed(name,mutate):
    project,entry=supplied_development();mutate(entry['physical_development'])
    with pytest.raises(ValueError):rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})


def test_same_mask_may_retain_separate_source_electrode_and_dielectric_declarations():
    project,entry=supplied_development();d=entry['physical_development']
    d['source_layers'].extend([dict(layer=36,datatype=0,name='MIM',role='conductor'),dict(layer=36,datatype=0,name='MIM_dielectric',role='dielectric')])
    p=deepcopy(d['masters']['C13']['polygons'][0]);p.update(id='mim_mask',layer=36);d['masters']['C13']['polygons'].append(p)
    assert not has_errors(rfdesign.reopen_bundle(rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry}))['issues'])
