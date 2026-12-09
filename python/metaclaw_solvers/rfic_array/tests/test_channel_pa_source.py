"""Synthetic reader seams do not establish physical results.

The actual _admit_input orchestration is reused: both lower native readers and
selected-rule recollection execute at the synthetic boundary. No planner needed.
"""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array.tests import test_amplifier_input_access as prior

from metaclaw_solvers.rfic_array import channel_pa_source as subject


def fixture(tmp_path, monkeypatch):
    (tmp_path/'positive').mkdir()
    (tmp_path/'positive'/'intended.sp').write_bytes(b'* synthetic circuit bytes, not an RF result\r\n')
    upstream, source, saved, rules, actual, calls = prior.admission_fixture(tmp_path, monkeypatch)
    source_binding = {'design_revision_id': 'r8'}
    terminal = dict(id=subject.access.SOURCE, polygon_um=[[0, 0], [1, 0], [1, 1], [0, 1]],
        holes_um=[], layer='TopMetal1', gds_layer=126, datatype=2)
    face = dict(id='synthetic.output', polygon_um=[[2, 0], [3, 0], [3, 1], [2, 1]],
        holes_um=[], layer='Metal5', gds_layer=67, datatype=0, is_wave_port=False)
    emitter = dict(schema=subject.first.emitter.PAIR_SCHEMA, version=subject.first.emitter.PAIR_VERSION,
        plan=dict(schema=subject.first.emitter.PAIR_SCHEMA, version=subject.first.emitter.PAIR_VERSION,
            open_stage=None, conductor_open=False, parts=[dict(stage=i, conductor_open=False,
            status='screened_local_emitter_access', landing={'id':f'synthetic.emitter{i}'}) for i in (1, 2)]))
    matching = dict(current_primitives={'terminals':[terminal]}, capacitor={'terminals':[]},
        prior_routes=emitter, plan={'external_face':face}, unimplemented_fixture_leaves=[{'id':'synthetic.unimplemented'}])
    for row in actual.values():
        row['source'].update(schema=subject.input_route.SCHEMA, version=subject.input_route.VERSION,
            expected_device_count=11, parent={'parent':{'parent':{'parent':deepcopy(matching)}}})
        row['source']['plan']['status'] = 'screened_input_matching_access'
        row['observation']['request_binding']['geometry_artifact_id'] = row['source']['artifact_id']
        yaml_io.write_yaml(saved/(row['source']['case']+'.yaml'), row, overwrite=True)
    entered=[]
    @contextmanager
    def operation(root, readback, *, cancelled=None):
        entered.append((root, readback))
        assert root == source and readback == saved
        witness=subject.access.base.reader._Witness();witness.tree(source)
        upstream._witness=witness;upstream.check=witness.current
        positive, records = subject.access._admit_input(upstream, root, readback)
        def check():
            if cancelled and cancelled(): raise ValueError('cancelled')
            upstream.check()
        owner=SimpleNamespace(_parent=positive['source'], _positive=positive, _cases=records,
            _witness=upstream._witness, _profile=upstream._profile, check=check)
        yield owner
        check()
    monkeypatch.setattr(subject.access, '_operation', operation)
    return source, saved, actual, calls, entered, source_binding, upstream._profile


def test_ready_source_import_consumes_both_existing_readers_without_canonical_alias(tmp_path, monkeypatch):
    source,saved,_,calls,entered,binding,profile=fixture(tmp_path,monkeypatch)
    with subject._input_matching_source(source,saved,source_binding=binding,profile=profile) as imported:
        one=imported.snapshot();two=imported.snapshot()
        assert one['gds_bytes']==(source/subject.input_route.GDS).read_bytes()
        assert one['intended_circuit_bytes']==(source/'intended.sp').read_bytes()
        assert one['source']['artifact_id']=='positive' and one['source']['expected_device_count']==11
        assert set(one['native_readbacks'])=={'positive','missing_via1'}
        assert one['interfaces']['wave_ports']==one['interfaces']['external_bias_supply_faces']==[]
        assert one['parent_transform'] is None and one['canonical_parent_fit'] is False
        assert one['physical_qualified'] is one['rf_qualified'] is one['adopted'] is False
        one['source']['artifact_id']='caller mutation'
        assert two['source']['artifact_id']==imported.snapshot()['source']['artifact_id']=='positive'
        assert len(calls)==2 and len(entered)==1
    with pytest.raises(ValueError,match='closed'): imported.snapshot()


@pytest.mark.parametrize('mutation',['binding','profile','missing_control','causal_control','identity',
    'version','native_source_count','grid','source_bytes','source_member','cancel'])
def test_ready_import_cannot_hide_foreign_missing_or_stale_admission(tmp_path,monkeypatch,mutation):
    source,saved,actual,_,_,binding,profile=fixture(tmp_path,monkeypatch)
    # Independently admit the baseline before changing any expected rejection.
    with subject._input_matching_source(source,saved,source_binding=binding,profile=profile) as imported:
        assert imported.snapshot()['source']['artifact_id']=='positive'
    if mutation=='binding': binding={'design_revision_id':'foreign'}
    elif mutation=='profile': profile={'profile_id':'foreign'}
    elif mutation=='missing_control': (saved/'missing_via1.yaml').unlink()
    elif mutation in ('causal_control','identity'):
        row=actual[str(tmp_path/'native_missing_via1')]
        if mutation=='causal_control': row['summary']['input_minus_resistor_plus_same_saved_net']=True
        else: row['observation']['request_binding']['geometry_artifact_id']='foreign'
        yaml_io.write_yaml(saved/'missing_via1.yaml',row,overwrite=True)
    elif mutation in ('version','native_source_count','grid'):
        for row in actual.values():
            key,value={'version':('version','unadmitted-future-version'),
                'native_source_count':('expected_device_count',True),'grid':('dbu_um',.001)}[mutation]
            row['source'][key]=value
            yaml_io.write_yaml(saved/(row['source']['case']+'.yaml'),row,overwrite=True)
    cancelled=[False]
    with pytest.raises((ValueError,FileNotFoundError)):
        with subject._input_matching_source(source,saved,source_binding=binding,profile=profile,
                cancelled=lambda:cancelled[0]) as imported:
            imported.snapshot()
            if mutation=='source_bytes':
                path=source/subject.input_route.GDS;path.write_bytes(b'x'*path.stat().st_size)
            elif mutation=='source_member': (source/'unexpected.txt').write_text('changed',encoding='utf-8')
            elif mutation=='cancel': cancelled[0]=True
            imported.snapshot()


def test_canonical_load_still_rejects_private_source_without_fabricated_projection(tmp_path):
    from metaclaw_solvers.rfic_array import channel_layout
    (tmp_path/subject.input_route.FILE).write_text('schema: private-source\n',encoding='utf-8')
    with pytest.raises(ValueError,match='Bounded retained source file'):
        channel_layout._load(tmp_path,'pa_ch_00')
