"""Existing bundle history retains separate source inspections, not RF proof."""
from copy import deepcopy
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import process_geometry
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_process_evidence import supplied


def rebound():
    old=supplied();geometry=deepcopy(old['process_geometry_artifacts']['test_geometry'])
    geometry['artifact_id']='second_inspection'
    source=rfdesign.delivery.source_at_revision(old['project'],'rev_0008')
    binding=process_geometry.make_binding(source,geometry['artifact_id'],['pa_ch_00'])
    changed=rfdesign.apply_transaction(old['project'],{'expected_revision_id':'rev_0009',
        'idempotency_key':'inspect_second','operations':[{'op':'bind_process_geometry','binding':binding}]})
    assert changed['status']=='applied'
    assets=dict(old['process_geometry_artifacts'],second_inspection=geometry)
    return old,changed['project'],assets


def test_rebinding_same_actual_inputs_preserves_old_geometry_and_evidence():
    old,project,assets=rebound()
    bundle=rfdesign.export_bundle(project,process_geometry_artifacts=assets,
        process_geometry_evidence=old['process_geometry_evidence'])
    assert set(bundle['process_geometry_artifacts'])=={'test_geometry','second_inspection'}
    assert bundle['process_geometry_evidence']==old['process_geometry_evidence']
    assert project['revision']['design_revision_id']=='rev_0010'
    assert project['process_geometry_binding']['source_revision_id']=='rev_0008'
    reopened=rfdesign.reopen_bundle(bundle)
    assert not has_errors(reopened['issues'])
    assert reopened['verification']['solver_executed'] is False
    assert reopened['process_geometry_artifacts']==assets


@pytest.mark.parametrize('mutation',['key','unbound','historical_source','over_limit'])
def test_retained_geometry_requires_its_exact_replayed_binding(mutation):
    old,project,assets=rebound()
    if mutation=='key':assets['other']=assets.pop('test_geometry')
    if mutation=='unbound':
        assets['other']=deepcopy(assets['test_geometry']);assets['other']['artifact_id']='other'
    if mutation=='historical_source':assets['test_geometry']['source_revision_id']='rev_0007'
    if mutation=='over_limit':assets.update({f'extra{i}':{} for i in range(7)})
    with pytest.raises(ValueError):rfdesign.export_bundle(project,process_geometry_artifacts=assets)


def test_same_current_values_cannot_invent_historical_source_inputs():
    old=supplied();binding=deepcopy(old['project']['process_geometry_binding'])
    binding['artifact_id']='wrong_history';binding['source_revision_id']='rev_0007'
    result=rfdesign.apply_transaction(old['project'],dict(expected_revision_id='rev_0009',
        idempotency_key='wrong_history',operations=[dict(op='bind_process_geometry',binding=binding)]))
    assert result['status']=='rejected'
    assert any(i['code']=='PROCESS_GEOMETRY_STALE' for i in result['issues'])


def test_unbound_geometry_is_rejected_on_reopen_not_silently_retained():
    bundle=supplied();extra=deepcopy(bundle['process_geometry_artifacts']['test_geometry'])
    extra['artifact_id']='unrecorded';bundle['process_geometry_artifacts']['unrecorded']=extra
    reopened=rfdesign.reopen_bundle(bundle)
    assert has_errors(reopened['issues']) and not reopened['process_geometry_evidence']
