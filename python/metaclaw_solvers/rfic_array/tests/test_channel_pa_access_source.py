"""RF_IN adapter tests, using real _admit_access orchestration.

Lower source/native readers are explicit synthetic seams. The existing actual
integer polygon gap check and selected-rule/currentness boundary are exercised.
No synthetic row here is a claim about actual435 or a qualified PA.
"""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array.tests import test_amplifier_input_feedback as prior

from metaclaw_solvers.rfic_array import channel_pa_source as subject


def fixture(tmp_path, monkeypatch):
    upstream, source, saved, rules, actual, calls = prior.admission_fixture(tmp_path, monkeypatch)
    (source/'intended.sp').write_bytes(b'* synthetic unchanged eleven-device circuit\r\n')
    terminal=dict(id=subject.access.SOURCE,device_id='pa_ch_00.XS1_CQ',terminal='PLUS',
        polygon_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[],layer='TopMetal1',gds_layer=126,datatype=2,
        circuit_binding=dict(pin='PLUS',net='RF_IN'))
    face=dict(id='synthetic.output',polygon_um=[[2.,0.],[3.,0.],[3.,1.],[2.,1.]],holes_um=[],
        layer='Metal5',gds_layer=67,datatype=0,is_wave_port=False)
    emitter=dict(schema=subject.first.emitter.PAIR_SCHEMA,version=subject.first.emitter.PAIR_VERSION,
        plan=dict(schema=subject.first.emitter.PAIR_SCHEMA,version=subject.first.emitter.PAIR_VERSION,
            open_stage=None,conductor_open=False,parts=[dict(stage=i,conductor_open=False,
                status='screened_local_emitter_access',landing={'id':f'synthetic.emitter{i}'}) for i in (1,2)]))
    matching=dict(current_primitives={'terminals':[terminal]},capacitor={'terminals':[]},
        prior_routes=emitter,plan={'external_face':face},unimplemented_fixture_leaves=[{'id':'synthetic.unimplemented'}])
    for row in actual.values():
        row['source'].update(schema=subject.access.SCHEMA,version=subject.access.VERSION,
            expected_device_count=11,parent={'parent':{'parent':{'parent':{'parent':deepcopy(matching)}}}})
        plan=row['source']['plan'];plan['status']='screened_input_access'
        plan['source_terminal']=deepcopy(terminal)
        plan['landing'].update(id=subject.access.LANDING,device_id='pa_ch_00.input_access',terminal='external_input_face',
            layer='TopMetal1',gds_layer=126,datatype=0,circuit_binding=dict(pin='external',net='RF_IN'),**subject.access._claims())
        row['observation']['request_binding']['geometry_artifact_id']=row['source']['artifact_id']
        yaml_io.write_yaml(saved/(row['source']['case']+'.yaml'),row,overwrite=True)
    entered=[]
    @contextmanager
    def operation(root,readback,*,cancelled=None):
        assert root==source and readback==saved;entered.append((root,readback))
        witness=subject.access.base.reader._Witness();witness.tree(source)
        upstream._witness=witness;upstream.check=witness.current
        positive,records=subject.feedback._admit_access(upstream,root,readback)
        def check():
            if cancelled and cancelled():raise ValueError('cancelled')
            upstream.check()
        yield SimpleNamespace(_parent=positive['source'],_positive=positive,_cases=records,
            _witness=witness,_profile=upstream._profile,check=check)
        check()
    monkeypatch.setattr(subject.feedback,'_operation',operation)
    return source,saved,rules,actual,calls,entered,upstream._profile


def test_current_access_import_exposes_exact_landing_and_prior_faces_after_both_readers(tmp_path,monkeypatch):
    source,saved,_,actual,calls,entered,profile=fixture(tmp_path,monkeypatch)
    record=actual[str(tmp_path/'native_positive')]['source']
    with subject._input_access_source(source,saved,source_binding=record['source_binding'],profile=profile) as imported:
        value=imported.snapshot()
        assert value['source']==record
        assert value['gds_bytes']==(source/subject.access.GDS).read_bytes()
        assert value['intended_circuit_bytes']==(source/'intended.sp').read_bytes()
        assert set(value['native_readbacks'])=={'positive','wire_gap'}
        assert value['native_readbacks']['positive']['summary']['input_face_same_saved_net'] is True
        assert value['native_readbacks']['wire_gap']['summary']['input_face_same_saved_net'] is False
        assert value['interfaces']['rf_input_finite_face']==record['plan']['landing']
        assert value['interfaces']['rf_input_primitive_terminal']==record['plan']['source_terminal']
        assert [p for p in value['terminals'] if p['id']==subject.access.LANDING]==[record['plan']['landing']]
        matching=subject.feedback._matching(record)
        assert value['interfaces']['rf_output_finite_face']==matching['plan']['external_face']
        assert value['interfaces']['emitter_finite_faces']==[p['landing'] for p in matching['prior_routes']['plan']['parts']]
        assert value['interfaces']['wave_ports']==value['interfaces']['qualified_return_faces']==[]
        assert value['physical_qualified'] is value['rf_qualified'] is value['adopted'] is False
        assert value['external_source_connected'] is value['external_return_connected'] is False
        value['interfaces']['rf_input_finite_face']['polygon_um'][0][0]=999
        assert imported.snapshot()['interfaces']['rf_input_finite_face']==record['plan']['landing']
        assert len(calls)==2 and len(entered)==1
    with pytest.raises(ValueError,match='closed'):imported.snapshot()


@pytest.mark.parametrize('mutation',['binding','profile','missing_control','false_causal','same_nonce','identity',
    'cut','landing','same_wire','claim','rule','version','grid','count','source_bytes','source_member','cancel'])
def test_access_import_rejects_each_independent_admission_or_lifetime_mutation(tmp_path,monkeypatch,mutation):
    source,saved,rules,actual,_,_,profile=fixture(tmp_path,monkeypatch)
    binding=deepcopy(actual[str(tmp_path/'native_positive')]['source']['source_binding'])
    with subject._input_access_source(source,saved,source_binding=binding,profile=profile) as imported:
        assert imported.snapshot()['interfaces']['rf_input_finite_face']['id']==subject.access.LANDING
    if mutation=='binding':binding={'design_revision_id':'foreign'}
    elif mutation=='profile':profile={'foreign':True}
    elif mutation=='missing_control':(saved/'wire_gap.yaml').unlink()
    elif mutation=='rule':
        plan=yaml_io.read_yaml(rules/'process-rule-plan.yaml');plan['source_layout']=str(saved/'wire_gap.yaml')
        yaml_io.write_yaml(rules/'process-rule-plan.yaml',plan,overwrite=True)
    elif mutation in ('version','grid','count'):
        key,val={'version':('version','foreign'),'grid':('dbu_um',.001),'count':('expected_device_count',True)}[mutation]
        for row in actual.values():
            row['source'][key]=val
            yaml_io.write_yaml(saved/(row['source']['case']+'.yaml'),row,overwrite=True)
    elif mutation in ('false_causal','same_nonce','identity','cut','landing','same_wire','claim'):
        row=actual[str(tmp_path/'native_wire_gap')]
        if mutation=='false_causal':row['summary']['input_face_same_saved_net']=True
        elif mutation=='same_nonce':row['observation']['request_binding']['nonce']='positive_nonce'
        elif mutation=='identity':row['observation']['request_binding']['geometry_artifact_id']='foreign'
        elif mutation=='cut':row['source']['plan']['control_polygon'][0]['outer_um'][0][0]+=.005
        elif mutation=='landing':row['source']['plan']['landing']['polygon_um'][0][0]+=.005
        elif mutation=='same_wire':row['source']['plan']['new_polygons']=deepcopy(row['source']['plan']['positive_polygons'])
        else:row['summary']['is_wave_port']=True
        yaml_io.write_yaml(saved/'wire_gap.yaml',row,overwrite=True)
    cancelled=[False]
    with pytest.raises((ValueError,FileNotFoundError)):
        with subject._input_access_source(source,saved,source_binding=binding,profile=profile,
                cancelled=lambda:cancelled[0]) as imported:
            imported.snapshot()
            if mutation=='source_bytes':
                path=source/subject.access.GDS;path.write_bytes(b'x'*path.stat().st_size)
            elif mutation=='source_member':(source/'unexpected.txt').write_text('new member',encoding='utf-8')
            elif mutation=='cancel':cancelled[0]=True
            imported.snapshot()


def test_access_and_earlier_input_matching_versions_cannot_be_interchanged(tmp_path,monkeypatch):
    source,saved,_,actual,_,_,profile=fixture(tmp_path,monkeypatch)
    row=actual[str(tmp_path/'native_positive')]
    with subject._input_access_source(source,saved,source_binding=row['source']['source_binding'],profile=profile) as imported:
        assert imported.snapshot()['source']['version']==subject.access.VERSION
    with pytest.raises(ValueError,match='source version'):
        subject._Source(SimpleNamespace(_parent=row['source']),source,saved,
            source_binding=row['source']['source_binding'],profile=profile)
