"""Source-bound append-only authoring with synthetic saved-reader doubles."""
from copy import deepcopy
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import delivery,bundle_transport
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_solvers.rfic_array import circuit_diagnostic_export as exporter
from metaclaw_solvers.rfic_array.tests.test_circuit_diagnostic_export import native_fixture


def prepared(tmp_path,monkeypatch,**options):
    bundle,folder,retained,pair,calls,ids,shared,roots=native_fixture(
        tmp_path,monkeypatch,serializer_aware=True,**options)
    enriched=exporter.attach(bundle,comparison_root=tmp_path,physical_development=folder,
                             physical_native_readback=retained)
    legacy=deepcopy(enriched)
    for report in legacy['circuit_diagnostics']['two_stage_band_comparison']['physical_development']['native_readback'].values():
        del report['serializer_aware_replay']
    assert not has_errors(delivery.reopen_bundle(legacy)['issues'])
    calls.clear();ids.clear()
    return legacy,folder,retained,pair,calls,ids,shared,roots


def extend(bundle,folder,retained):
    return exporter.extend_serializer_readback(bundle,comparison_id='two_stage_band_comparison',
        physical_development=folder,physical_native_readback=retained)


def test_append_only_exact_fields_history_masks_and_evidence_with_compact_roundtrip(tmp_path,monkeypatch):
    legacy,folder,retained,pair,calls,ids,*_=prepared(tmp_path,monkeypatch);before=deepcopy(legacy)
    wire=delivery.serialize_bundle(legacy,compact=True)
    result=extend(bundle_transport.load_bundle_transport(wire),folder,retained)
    assert calls==['positive','omitted_c_int'] and len(set(ids))==1
    actual=result['circuit_diagnostics']['two_stage_band_comparison']['physical_development']['native_readback']
    assert actual==pair
    stripped=deepcopy(result)
    for case,row in stripped['circuit_diagnostics']['two_stage_band_comparison']['physical_development']['native_readback'].items():
        added=row.pop('serializer_aware_replay')
        assert added==pair[case]['serializer_aware_replay']
        assert row==before['circuit_diagnostics']['two_stage_band_comparison']['physical_development']['native_readback'][case]
    assert stripped==before==legacy
    assert result['process_geometry_artifacts']==before['process_geometry_artifacts']
    assert result['process_geometry_evidence']==before['process_geometry_evidence']
    encoded=delivery.serialize_bundle(result,compact=True)
    assert bundle_transport.load_bundle_transport(encoded)==result
    assert not has_errors(delivery.reopen_bundle(encoded)['issues'])
    with pytest.raises(ValueError,match='must not be overwritten'):extend(result,folder,retained)


@pytest.mark.parametrize('case',['positive','omitted_c_int'])
@pytest.mark.parametrize('change',['strict_replay','limitation','request','source_geometry','saved_name','old_parameters'])
def test_no_old_report_field_can_change_even_when_new_reader_agrees(tmp_path,monkeypatch,case,change):
    legacy,folder,retained,pair,calls,*_=prepared(tmp_path,monkeypatch)
    row=pair[case]
    if change=='strict_replay':row['strict_raw_saved_replay']['issues'].append('CHANGED')
    elif change=='limitation':row['limitations'].append('NEW SOURCE CLAIM')
    elif change=='request':row['request_binding']['nonce']='different_nonce'
    elif change=='source_geometry':row['request_binding']['geometry_artifact_id']='different_geometry'
    elif change=='saved_name':row['saved_inventory']['devices'][0]['name']='different'
    else:row['saved_inventory']['devices'][0]['parameters'][0]['value']+=1
    yaml_io.write_yaml(retained/(case+'.yaml'),row,overwrite=True)
    with pytest.raises(ValueError,match='change an existing native report'):extend(legacy,folder,retained)
    assert case not in calls  # Reject changed prior facts before querying that case.


@pytest.mark.parametrize('change',['missing_optional','forged_optional','promotion','wrong_comparison'])
def test_optional_comparison_is_required_and_freshly_recomputed(tmp_path,monkeypatch,change):
    legacy,folder,retained,pair,*_=prepared(tmp_path,monkeypatch)
    row=deepcopy(pair['positive'])
    if change=='missing_optional':del row['serializer_aware_replay']
    elif change=='forged_optional':row['serializer_aware_replay']['net_name_mappings'][0]['raw_net_id']='c0.n999'
    elif change=='promotion':row['serializer_aware_replay']['physical_qualified']=True
    else:
        with pytest.raises(ValueError,match='Existing exact comparison'):
            exporter.extend_serializer_readback(legacy,comparison_id='wrong',physical_development=folder,physical_native_readback=retained)
        return
    yaml_io.write_yaml(retained/'positive.yaml',row,overwrite=True)
    with pytest.raises(ValueError,match='explicit serializer|differs from current'):extend(legacy,folder,retained)


def test_actual_source_projection_mismatch_rejects_before_any_saved_query(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array import amplifier_two_stage_physical as physical
    legacy,folder,retained,_,calls,*_=prepared(tmp_path,monkeypatch)
    original=physical.projection
    def changed(root):
        value=original(root);value['bounds_dbu'][0]-=1;return value
    monkeypatch.setattr(physical,'projection',changed)
    with pytest.raises(ValueError,match='projection differs'):extend(legacy,folder,retained)
    assert calls==[]


def test_same_size_prior_case_change_during_second_readback_is_not_rebaselined(tmp_path,monkeypatch):
    armed=[False]
    def mutate(root,source,witness,roots,shared,retained):
        if armed[0] and root.name=='omitted_c_int':
            path=roots['positive']/'input.txt';data=path.read_bytes();path.write_bytes(b'X'+data[1:])
    legacy,folder,retained,*_=prepared(tmp_path,monkeypatch,during_inspect=mutate);armed[0]=True
    with pytest.raises(ValueError,match='changed'):extend(legacy,folder,retained)
