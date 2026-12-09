"""Operation-local selected parsing at the existing matching admission boundary.

Run against production only after the owner applies the reviewed patch. The
baseline count regression uses the old public/private operation API unchanged
and demonstrates three parses instead of one. All tests exercise production
capture/parse/request comparison and owner guards, then use the existing
independent synthetic geometry/native boundary. No fixture is RF evidence.
"""
from copy import deepcopy
from pathlib import Path

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_matching_layout as subject
from metaclaw_solvers.rfic_array import amplifier_bias_feed as bias
from metaclaw_solvers.rfic_array.tests.test_amplifier_matching_operation import boundary


def selected_boundary(tmp_path,monkeypatch):
    production_render=subject._render_inputs
    b=boundary(tmp_path,monkeypatch);synthetic_render=subject._render_inputs
    selected=b['common']['selected'];source=selected/'output_seed/source_diagnostic'
    source.mkdir(parents=True)
    original=tmp_path/'external-original.lib';original.write_bytes(b'original model source')
    executable=tmp_path/'native-executable.bin';executable.write_bytes(b'captured executable')
    request=dict(schema=subject.match.SCHEMA,version=subject.match.VERSION,
        pdk_source=str(b['common']['pdk']),development_artifact_id='selected_diagnostic')
    yaml_io.write_yaml(selected/'request.yaml',request)
    yaml_io.write_yaml(source/'request.yaml',dict(snapshots=[dict(original=str(original))],command=[str(executable)]))
    inputs=dict(request=selected/'request.yaml',raw=selected/'selected.raw',receipt=selected/'receipt.yaml',
        input_gds=selected/'input-matching.gds',output_gds=selected/'output_seed/output-block.gds',
        snapshot=original,executable=executable,pcell=b['common']['pdk']/'source.bin')
    for key in ('raw','receipt','input_gds','output_gds'):inputs[key].write_bytes(('retained-'+key).encode())
    b.update(selected_request=request,inputs=inputs,parse_calls=[],returned_diagnostics=[],captured=[])

    class ReachedCaseGeometry(Exception):pass

    def stop_at_geometry(*args):raise ReachedCaseGeometry()

    def parse(path):
        assert Path(path)==selected
        witness=b['captured'][-1]
        for captured in (selected/'request.yaml',source/'request.yaml',original,executable,inputs['pcell']):
            assert witness.files[captured]==captured.read_bytes()
        b['parse_calls'].append(Path(path))
        if 'parse' in b['during']:b['during']['parse'](witness)
        return deepcopy(dict(request=request,execution_receipt={'identity':'actual_selected_fixture'},samples=[{'value':1.}]))

    def render(*args,**kwargs):
        b['captured'].append(kwargs['source'][2]);prefix=dict(kwargs)
        reader=prefix.get('_selected_reader')
        if reader is not None:
            def observed(*reader_args):
                value=reader(*reader_args);b['returned_diagnostics'].append(value);return value
            prefix['_selected_reader']=observed
        try:production_render(*args,**prefix)
        except ReachedCaseGeometry:pass
        else:raise AssertionError('The real selected path did not reach case construction')
        # The pre-existing fixture owns complete persisted record/GDS equality
        # and independent native controls. Only geometry generation is synthetic.
        kwargs.pop('_selected_reader',None)
        return synthetic_render(*args,**kwargs)

    monkeypatch.setattr(subject,'selected_change',stop_at_geometry)
    monkeypatch.setattr(subject.match,'parse',parse)
    monkeypatch.setattr(subject,'_render_inputs',render)
    return b


def test_one_selected_parse_retains_three_case_reconstructions_and_both_native_reads(tmp_path,monkeypatch):
    b=selected_boundary(tmp_path,monkeypatch);seen=[];ordinary=subject._Operation.inspect_native
    def inspect(operation,job,root):
        seen.append((Path(job),Path(root)));return ordinary(operation,job,root)
    monkeypatch.setattr(subject._Operation,'inspect_native',inspect)
    parent,original,rows,witness,baseline=bias._admit_matching_pair(b['positive'],b['readback'])
    assert b['calls']==[('source',),('render',False),('render',False),('native',False),('render',True),('native',True)]
    assert seen==[(b['native_paths'][case],b['case_paths'][case]) for case in ('positive','missing_via1')]
    assert parent==b['expected'][False] and original['artifact_id']=='original_ten'
    assert set(rows)=={'positive','omitted_c_int'}
    assert baseline==b['actual'][str(b['native_paths']['positive'])]['observation']
    assert all(parent[field] is False for field in ('physical_qualified','rf_qualified','adopted'))
    witness.current()
    assert b['parse_calls']==[b['common']['selected']]


def test_new_owners_and_standalone_public_verification_each_parse_fresh(tmp_path,monkeypatch):
    b=selected_boundary(tmp_path,monkeypatch)
    for _ in range(2):
        with subject._operation(b['positive']) as operation:
            operation.verify(b['positive']);operation.verify(b['case_paths']['missing_via1'])
        assert operation._selected_diagnostic is None
    assert len(b['parse_calls'])==2
    assert subject.verify(b['positive'])==subject.verify(b['positive'])
    assert len(b['parse_calls'])==4
    monkeypatch.setattr(subject,'inspect_native',b['public_native'])
    assert subject.inspect_native(b['native_paths']['positive'],b['positive'])==subject.inspect_native(b['native_paths']['positive'],b['positive'])
    assert len(b['parse_calls'])==6


@pytest.mark.parametrize('field',['request','raw','receipt','input_gds','output_gds','snapshot','executable','pcell'])
@pytest.mark.parametrize('mutation',['bytes','remove'])
def test_captured_selected_and_external_inputs_cannot_change_between_cases(tmp_path,monkeypatch,field,mutation):
    b=selected_boundary(tmp_path,monkeypatch)
    with pytest.raises((ValueError,FileNotFoundError)):
        with subject._operation(b['positive']) as operation:
            operation.verify(b['positive']);path=b['inputs'][field]
            if mutation=='bytes':path.write_bytes(b'changed retained input')
            else:path.unlink()
            operation.verify(b['case_paths']['missing_via1'])
    assert len(b['parse_calls'])==1 and operation._closed and operation._selected_diagnostic is None


@pytest.mark.parametrize('mutation',['selected_member','pcell_member','pcell_roster'])
def test_membership_change_cannot_become_a_new_selected_baseline(tmp_path,monkeypatch,mutation):
    b=selected_boundary(tmp_path,monkeypatch)
    with pytest.raises(ValueError):
        with subject._operation(b['positive']) as operation:
            operation.verify(b['positive'])
            if mutation=='selected_member':(b['common']['selected']/'new.raw').write_bytes(b'new')
            elif mutation=='pcell_member':(b['common']['pdk']/'new.py').write_bytes(b'new')
            else:
                outside=tmp_path/'new-pcell.py';outside.write_bytes(b'new');b['roster'].append(('new',outside))
            operation.verify(b['case_paths']['missing_via1'])
    assert len(b['parse_calls'])==1 and operation._selected_diagnostic is None


@pytest.mark.parametrize('field',['raw','snapshot','executable','pcell'])
def test_parser_race_is_rejected_before_selected_result_can_be_retained(tmp_path,monkeypatch,field):
    b=selected_boundary(tmp_path,monkeypatch)
    b['during']['parse']=lambda witness:b['inputs'][field].write_bytes(b'changed while parsing')
    with pytest.raises(ValueError,match='bytes changed'):
        with subject._operation(b['positive']) as operation:operation.verify(b['positive'])
    assert len(b['parse_calls'])==1 and operation._closed and operation._selected_diagnostic is None


def test_parser_cannot_recapture_then_restore_transient_selected_membership(tmp_path,monkeypatch):
    b=selected_boundary(tmp_path,monkeypatch)
    def mutate(witness):
        path=b['common']['selected']/'transient.raw';path.write_bytes(b'new')
        try:witness.tree(path.parent)
        finally:path.unlink()
    b['during']['parse']=mutate
    with pytest.raises(ValueError,match='tree changed'):
        with subject._operation(b['positive']) as operation:operation.verify(b['positive'])
    assert operation._closed and operation._selected_diagnostic is None


def test_returned_diagnostic_copies_cannot_mutate_later_cases(tmp_path,monkeypatch):
    b=selected_boundary(tmp_path,monkeypatch)
    with subject._operation(b['positive']) as operation:
        operation.verify(b['positive']);first=b['returned_diagnostics'][-1]
        first['request']['development_artifact_id']='caller-mutated';first['samples'].clear()
        operation.verify(b['case_paths']['missing_via1']);second=b['returned_diagnostics'][-1]
        assert second['request']==b['selected_request'] and second['samples']==[{'value':1.}]
        assert first is not second and len(b['parse_calls'])==1
    assert operation._selected_diagnostic is None


@pytest.mark.parametrize('mismatch',['path','witness'])
def test_private_selected_reader_rejects_foreign_path_or_owner_and_closes(tmp_path,monkeypatch,mismatch):
    b=selected_boundary(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='exact live matching owner'):
        with subject._operation(b['positive']) as operation:
            operation.verify(b['positive'])
            selected=tmp_path if mismatch=='path' else b['common']['selected']
            witness=subject.base.reader._Witness() if mismatch=='witness' else operation._witness
            operation._read_selected(selected,witness)
    assert len(b['parse_calls'])==1 and operation._closed and operation._selected_diagnostic is None


@pytest.mark.parametrize('failure',['parse','copy','cancel'])
def test_parse_copy_or_cancellation_failure_disposes_private_selected_state(tmp_path,monkeypatch,failure):
    b=selected_boundary(tmp_path,monkeypatch);cancelled=[False]
    if failure=='parse':
        def fail(witness):raise OSError('selected parser failed')
        b['during']['parse']=fail;error=OSError
    elif failure=='copy':
        ordinary=subject.deepcopy
        def fail(value,*args,**kwargs):
            if isinstance(value,dict) and value.get('execution_receipt')=={'identity':'actual_selected_fixture'}:
                raise RuntimeError('selected copy failed')
            return ordinary(value,*args,**kwargs)
        monkeypatch.setattr(subject,'deepcopy',fail);error=RuntimeError
    else:
        b['during']['parse']=lambda witness:cancelled.__setitem__(0,True);error=KeyboardInterrupt
    with pytest.raises(error):
        with subject._operation(b['positive'],cancelled=lambda:cancelled[0]) as operation:operation.verify(b['positive'])
    assert len(b['parse_calls'])==1 and operation._closed and operation._selected_diagnostic is None
    with pytest.raises(ValueError,match='closed'):operation._read_selected(b['common']['selected'],operation._witness)


@pytest.mark.parametrize('mutation',['report','identity','native_member'])
@pytest.mark.parametrize('control',[False,True],ids=['positive','missing_via1'])
def test_selected_reuse_cannot_admit_failed_or_changed_native_case(tmp_path,monkeypatch,mutation,control):
    b=selected_boundary(tmp_path,monkeypatch)
    def damage(witness,value):
        if value['source']['omit_via1'] is not control:return
        if mutation=='report':value['summary']['expected_topology_observed']=False
        elif mutation=='identity':value['observation']['request_binding']['attempt_id']='foreign'
        else:(Path(value['observation']['native_root'])/'new.bin').write_bytes(b'changed membership')
    b['during']['native']=damage
    with pytest.raises(ValueError):bias._admit_matching_pair(b['positive'],b['readback'])
    assert len(b['parse_calls'])==1


def test_selected_file_symlink_replacement_cannot_reuse_diagnostic(tmp_path,monkeypatch):
    b=selected_boundary(tmp_path,monkeypatch);target=tmp_path/'same-output.raw'
    path=b['inputs']['raw'];raw=path.read_bytes();target.write_bytes(raw)
    with pytest.raises(ValueError,match='closed'):
        with subject._operation(b['positive']) as operation:
            operation.verify(b['positive']);path.unlink()
            try:path.symlink_to(target)
            except OSError as exc:
                path.write_bytes(raw);pytest.skip('Host cannot create the controlled test symlink: '+str(exc))
            with pytest.raises(ValueError):operation.verify(b['positive'])
            assert operation._closed and operation._selected_diagnostic is None
            # The required final check rejects the invalidated owner too.


def test_transient_selected_request_cannot_replace_captured_diagnostic(tmp_path,monkeypatch):
    b=selected_boundary(tmp_path,monkeypatch);path=b['inputs']['request'];raw=path.read_bytes()
    ordinary=subject.yaml_io.read_yaml
    def transient(value,*args,**kwargs):
        if Path(value)!=path:return ordinary(value,*args,**kwargs)
        changed=ordinary(value,*args,**kwargs);changed['development_artifact_id']='transient'
        yaml_io.write_yaml(path,changed,overwrite=True)
        try:return ordinary(path,*args,**kwargs)
        finally:path.write_bytes(raw)
    with pytest.raises(ValueError,match='Selected source/PDK changed'):
        with subject._operation(b['positive']) as operation:
            operation.verify(b['positive']);monkeypatch.setattr(subject.yaml_io,'read_yaml',transient)
            operation.verify(b['case_paths']['missing_via1'])
    assert path.read_bytes()==raw and len(b['parse_calls'])==1
    assert operation._closed and operation._selected_diagnostic is None
