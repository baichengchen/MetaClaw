"""Synthetic authoring boundary; native parser double explicitly never launches."""
from copy import deepcopy
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import delivery
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_process_evidence import supplied as geometry_bundle
from metaclaw_core.rfdesign.tests.test_circuit_diagnostic import supplied
from metaclaw_solvers.rfic_array import circuit_diagnostic_export as exporter


def fixture(tmp_path,monkeypatch):
    bundle=geometry_bundle();project=delivery.source_at_revision(bundle['project'],'rev_0008')
    _,entry=supplied(project);reports={r['case']:r for r in entry['reports']}
    (tmp_path/'readback').mkdir()
    executable=tmp_path/'SYNTHETIC_NOT_EXECUTABLE';executable.write_bytes(b'not an executable')
    for case,r in reports.items():
        path=tmp_path/case/'source_diagnostic/source';path.mkdir(parents=True)
        r['command'][0]=str(executable)
        receipt=r['execution_receipt'];receipt['ledger_receipt']['engine']=str(executable)
        models=path.parent/'models';models.mkdir();(models/'synthetic.lib').write_bytes(b'* synthetic model content; never executed')
        yaml_io.write_yaml(path.parent/'request.yaml',dict(command=r['command'],snapshots=[dict(path='models/synthetic.lib',original='SYNTHETIC')]))
        yaml_io.write_yaml(path/'project.yaml',project)
        yaml_io.write_yaml(tmp_path/'readback'/(case+'.yaml'),r)
    calls=[]
    def parser_double(directory):
        calls.append(directory.name);return deepcopy(reports[directory.name])
    monkeypatch.setattr(exporter.band,'parse',parser_double)
    return bundle,reports,calls


def test_actual_attachment_preserves_existing_geometry_evidence_and_every_other_field(tmp_path,monkeypatch):
    bundle,reports,calls=fixture(tmp_path,monkeypatch);before=deepcopy(bundle)
    result=exporter.attach(bundle,comparison_root=tmp_path)
    assert calls==list(exporter.contract.CASES)
    assert {k:v for k,v in result.items() if k!='circuit_diagnostics'}==before and bundle==before
    assert result['circuit_diagnostics']['two_stage_band_comparison']['reports']==list(reports.values())
    assert not has_errors(delivery.reopen_bundle(result)['issues'])
    with pytest.raises(ValueError,match='overwritten'):exporter.attach(result,comparison_root=tmp_path)


def test_retained_report_or_captured_project_change_rejected(tmp_path,monkeypatch):
    bundle,_,_=fixture(tmp_path,monkeypatch)
    file=tmp_path/'readback/baseline.yaml';report=yaml_io.read_yaml(file)
    file.write_text(yaml_io.dumps(dict(report,temperature_c=27)),encoding='utf-8')
    with pytest.raises(ValueError,match='readback differs'):exporter.attach(bundle,comparison_root=tmp_path)
    file.write_text(yaml_io.dumps(report),encoding='utf-8')
    path=tmp_path/'baseline/source_diagnostic/source/project.yaml';project=yaml_io.read_yaml(path)
    project['project_id']='wrong_project';path.write_text(yaml_io.dumps(project),encoding='utf-8')
    with pytest.raises(ValueError,match='Captured source project'):exporter.attach(bundle,comparison_root=tmp_path)


@pytest.mark.parametrize('change',['model_bytes','membership','executable'])
def test_author_rejects_different_actual_closure_or_executable(tmp_path,monkeypatch,change):
    bundle,reports,_=fixture(tmp_path,monkeypatch)
    prepared=tmp_path/'feedback_1k/source_diagnostic'
    request=yaml_io.read_yaml(prepared/'request.yaml')
    if change=='model_bytes':(prepared/'models/synthetic.lib').write_bytes(b'different actual bytes')
    elif change=='membership':
        (prepared/'models/extra.lib').write_bytes(b'extra model')
        request['snapshots'].append(dict(path='models/extra.lib',original='SYNTHETIC'))
    else:
        other=tmp_path/'OTHER_NOT_EXECUTABLE';other.write_bytes(b'different engine')
        report=reports['feedback_1k'];report['command'][0]=str(other)
        report['execution_receipt']['ledger_receipt']['engine']=str(other)
        request['command'][0]=str(other)
        (tmp_path/'readback/feedback_1k.yaml').write_text(yaml_io.dumps(report),encoding='utf-8')
    (prepared/'request.yaml').write_text(yaml_io.dumps(request),encoding='utf-8')
    with pytest.raises(ValueError,match='membership/bytes|Executable identity'):exporter.attach(bundle,comparison_root=tmp_path)


def test_optional_development_requires_verified_exact_baseline_and_preserves_masks(tmp_path,monkeypatch):
    import json
    from metaclaw_solvers.rfic_array import amplifier_two_stage_physical as physical
    from metaclaw_core.rfdesign.tests.test_circuit_development import development
    bundle,reports,_=fixture(tmp_path,monkeypatch);baseline=reports['baseline'];projection=development(baseline)
    folder=tmp_path/'development';folder.mkdir();record=folder/'physical.json'
    record.write_text(json.dumps(dict(source_report=baseline)),encoding='utf-8')
    calls=[]
    def verified_projection(root):
        calls.append(root);return deepcopy(projection)
    monkeypatch.setattr(physical,'projection',verified_projection)
    result=exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder)
    assert calls==[folder]
    assert result['circuit_diagnostics']['two_stage_band_comparison']['physical_development']==projection
    assert {k:v for k,v in result.items() if k!='circuit_diagnostics'}==bundle
    record.write_text(json.dumps(dict(source_report=reports['feedback_1k'])),encoding='utf-8')
    with pytest.raises(ValueError,match='baseline report/receipt'):exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder)


def native_fixture(tmp_path,monkeypatch,*,during_inspect=None,during_capture=None,serializer_aware=False):
    """Synthetic boundary with real bounded byte witness and strict signatures."""
    import json
    from unittest.mock import create_autospec
    from metaclaw_solvers.rfic_array import amplifier_two_stage_physical as physical
    from metaclaw_core.rfdesign.tests.test_circuit_development_native import supplied_native_development
    bundle,reports,_=fixture(tmp_path,monkeypatch)
    if serializer_aware:
        from metaclaw_core.rfdesign.tests.test_circuit_serializer_replay import supplied_serializer_development
        _,entry=supplied_serializer_development()
    else:_,entry=supplied_native_development()
    development=entry['physical_development'];pair=development.pop('native_readback')
    baseline=reports['baseline'];development.update(source_binding=deepcopy(baseline['source_binding']),source_geometry_artifact_id=baseline['source_geometry_artifact_id'],
        baseline_execution_id=baseline['execution_receipt']['ledger_receipt']['id'],baseline_topology=deepcopy(baseline['topology']))
    folder=tmp_path/'development';folder.mkdir();(folder/'physical.json').write_text(json.dumps(dict(source_report=baseline)),encoding='utf-8')
    retained=tmp_path/'native-readback';retained.mkdir();shared=tmp_path/'shared-profile';shared.mkdir();(shared/'source.lib').write_bytes(b'fixed synthetic source')
    roots={}
    for case,row in pair.items():
        root=tmp_path/'native'/case;root.mkdir(parents=True);(root/'input.txt').write_bytes(b'original native case')
        row['source_root']=str(folder);row['native_root']=str(root)
        row['expectation']['source_binding']=deepcopy(baseline['source_binding']);row['execution_receipt']['source_binding']=deepcopy(baseline['source_binding'])
        row['request_binding']['source_revision_id']=baseline['source_binding']['design_revision_id'];row['execution_receipt']['source_revision_id']=baseline['source_binding']['design_revision_id']
        yaml_io.write_yaml(retained/(case+'.yaml'),row);roots[case]=root
    calls=[];witness_ids=[]
    def capture(root,source,*,witness=None):
        assert witness is not None;witness_ids.append(id(witness));witness.tree(source);witness.tree(root);witness.tree(shared)
        if during_capture:during_capture(root,source,witness,shared,retained)
        witness.current();return witness
    expected_mode=serializer_aware
    def inspect(root,source,witness,*,serializer_aware=False):
        assert serializer_aware is expected_mode
        calls.append(root.name);witness_ids.append(id(witness));witness.current()
        if during_inspect:during_inspect(root,source,witness,roots,shared,retained)
        return deepcopy(pair[root.name])
    # Autospec the production contracts, not *args/**kwargs permissive fakes.
    monkeypatch.setattr(physical,'_readback_witness',create_autospec(physical._readback_witness,side_effect=capture))
    monkeypatch.setattr(physical,'_inspect_current',create_autospec(physical._inspect_current,side_effect=inspect))
    monkeypatch.setattr(physical,'projection',create_autospec(physical.projection,side_effect=lambda root:deepcopy(development)))
    return bundle,folder,retained,pair,calls,witness_ids,shared,roots


def test_native_pair_uses_one_complete_witness_and_preserves_full_reports(tmp_path,monkeypatch):
    bundle,folder,retained,pair,calls,ids,_,_=native_fixture(tmp_path,monkeypatch)
    before=deepcopy(bundle)
    result=exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder,physical_native_readback=retained)
    assert calls==['positive','omitted_c_int'] and len(ids)==4 and len(set(ids))==1
    assert result['circuit_diagnostics']['two_stage_band_comparison']['physical_development']['native_readback']==pair
    assert {k:v for k,v in result.items() if k!='circuit_diagnostics'}==before and bundle==before
    assert not has_errors(delivery.reopen_bundle(result)['issues'])


def test_optional_serializer_mode_is_requested_then_fully_recomputed(tmp_path,monkeypatch):
    bundle,folder,retained,pair,calls,*_=native_fixture(tmp_path,monkeypatch,serializer_aware=True)
    result=exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder,physical_native_readback=retained)
    assert calls==['positive','omitted_c_int']
    assert result['circuit_diagnostics']['two_stage_band_comparison']['physical_development']['native_readback']==pair
    changed=yaml_io.read_yaml(retained/'positive.yaml');changed['serializer_aware_replay']['net_name_mappings'][0]['raw_net_id']='c0.n999'
    yaml_io.write_yaml(retained/'positive.yaml',changed,overwrite=True)
    with pytest.raises(ValueError,match='differs from current'):exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder,physical_native_readback=retained)


@pytest.mark.parametrize('change',['earlier_native','shared_bytes','shared_membership','retained_report'])
def test_second_native_case_cannot_change_any_earlier_consumed_input(tmp_path,monkeypatch,change):
    def mutate(root,source,witness,roots,shared,retained):
        if root.name!='omitted_c_int':return
        if change=='earlier_native':(roots['positive']/'input.txt').write_bytes(b'changed native input')
        elif change=='shared_bytes':(shared/'source.lib').write_bytes(b'changed synthetic src')
        elif change=='shared_membership':(shared/'new.lib').write_bytes(b'new')
        else:(retained/'positive.yaml').write_bytes(b'changed retained report')
    bundle,folder,retained,*_=native_fixture(tmp_path,monkeypatch,during_inspect=mutate)
    with pytest.raises(ValueError,match='changed'):exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder,physical_native_readback=retained)


def test_retained_reports_are_captured_before_dependency_discovery(tmp_path,monkeypatch):
    def mutate(root,source,witness,shared,retained):
        if root.name=='positive':(retained/'positive.yaml').write_bytes(b'changed during discovery')
    bundle,folder,retained,*_=native_fixture(tmp_path,monkeypatch,during_capture=mutate)
    with pytest.raises(ValueError,match='changed'):exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder,physical_native_readback=retained)


def test_shared_capture_does_not_rebaseline_new_tree_members(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array import amplifier_two_stage_physical as physical
    bundle,folder,retained,*_=native_fixture(tmp_path,monkeypatch)
    original=physical._Witness.tree;count=[0]
    def concurrent_add(self,path):
        if Path(path).name=='shared-profile':
            count[0]+=1
            if count[0]==2:(Path(path)/'late.lib').write_bytes(b'late source')
        return original(self,path)
    from pathlib import Path
    monkeypatch.setattr(physical._Witness,'tree',concurrent_add)
    with pytest.raises(ValueError,match='Shared evidence tree changed'):exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder,physical_native_readback=retained)


def test_native_pair_refuses_wrong_source_or_retained_reader_mismatch(tmp_path,monkeypatch):
    bundle,folder,retained,pair,*_=native_fixture(tmp_path,monkeypatch)
    record=yaml_io.read_yaml(retained/'positive.yaml');record['assessment']['status']='NOT_ESTABLISHED'
    yaml_io.write_yaml(retained/'positive.yaml',record,overwrite=True)
    with pytest.raises(ValueError,match='differs from current'):exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder,physical_native_readback=retained)


def test_native_readback_without_development_refused_before_any_source_access():
    with pytest.raises(ValueError,match='requires its exact physical development'):exporter.attach({},comparison_root='ABSENT',physical_native_readback='ABSENT')
