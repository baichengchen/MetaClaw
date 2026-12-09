"""Production currency/adoption regressions; no physical solver is invoked."""
from copy import deepcopy

import pytest

from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import project as api
from metaclaw_core.rfdesign import whitebox_adoption


def fixture():
    project = rfdesign.create_project()
    record = rfdesign.evaluate_beam_analytical(project, {
        'target': {'theta_rad': 0., 'phi_rad': 0.},
        'grid': {'theta_count': 5, 'phi_count': 8}})
    return project, record


@pytest.mark.parametrize('mutation', [
    'empty', 'wrong_root', 'unknown_product', 'future_revision', 'bool_state',
    'unknown_technology', 'missing_upstream', 'null_inputs', 'extra_input_field',
    'missing_architecture',
])
def test_malformed_or_incomplete_provenance_never_current(mutation):
    project, record = fixture()
    provenance = record['provenance']
    if mutation == 'empty':
        provenance['product_inputs'] = {}
    elif mutation == 'wrong_root':
        provenance['product_inputs'] = deepcopy(api.provenance_for(project, ['system_binding'])['product_inputs'])
    elif mutation == 'unknown_product':
        provenance['product_inputs']['invented'] = deepcopy(project['product_inputs']['system_binding'])
    elif mutation == 'future_revision':
        provenance['revision']['design_revision_id'] = 'rev_9999'
    elif mutation == 'bool_state':
        provenance['state_revision'] = False
    elif mutation == 'unknown_technology':
        provenance['technology_id'] = 'other_process'
    elif mutation == 'missing_upstream':
        record = rfdesign.generate_physical(project)
        del record['provenance']['product_inputs']['physical_model']
    elif mutation == 'null_inputs':
        provenance['product_inputs']['analytical_beam_preview'] = None
    elif mutation == 'extra_input_field':
        provenance['product_inputs']['analytical_beam_preview']['ignored'] = True
    elif mutation == 'missing_architecture':
        del provenance['architecture']
    before = deepcopy(record)
    verdict = rfdesign.evidence_currency(project, record)
    assert verdict['current'] is False, mutation
    assert verdict['stale_reasons']
    assert record == before


def test_currency_preserves_unchanged_products_across_rename_and_word_change():
    project, record = fixture()
    physical = rfdesign.generate_physical(project)
    renamed = rfdesign.apply_transaction(project, {
        'expected_revision_id': 'rev_0001', 'idempotency_key': 'rename',
        'operations': [{'op': 'rename_entity', 'entity_id': 'ant_ch_00', 'name': 'Named radiator'}]})['project']
    assert rfdesign.evidence_currency(renamed, record)['current']
    changed = rfdesign.apply_transaction(renamed, {
        'expected_revision_id': 'rev_0002', 'expected_state_revision': 0,
        'idempotency_key': 'word', 'operations': [{'op': 'set_phase_word', 'word': 1}]})['project']
    assert not rfdesign.evidence_currency(changed, record)['current']
    assert rfdesign.evidence_currency(changed, physical)['current']


def test_empty_generation_and_invalid_dependency_graph_rejected(monkeypatch):
    project, _ = fixture()
    with pytest.raises(rfdesign.RfDesignError):
        api.provenance_for(project, [])
    monkeypatch.setitem(api.PRODUCTS, 'system_binding', (lambda p: p['system_spec'], ('missing',), False))
    with pytest.raises(rfdesign.RfDesignError):
        api.provenance_for(project, ['system_binding'])


def test_cycle_rejected_by_actual_transaction_invalidation(monkeypatch):
    project, _ = fixture()
    projection, _, state = api.PRODUCTS['physical_model']
    monkeypatch.setitem(api.PRODUCTS, 'physical_model', (projection, ('port_map',), state))
    result = rfdesign.apply_transaction(project, {
        'expected_revision_id': 'rev_0001', 'idempotency_key': 'bad_graph',
        'operations': [{'op': 'rename_entity', 'entity_id': 'ant_ch_00', 'name': 'Rename'}]})
    assert result['status'] == 'rejected'
    assert any(i['code'] == 'DEPENDENCY_CYCLE' for i in result['issues'])


def test_adoption_invalidation_does_not_depend_on_dictionary_order(monkeypatch):
    ordered = dict(reversed(list(api.PRODUCTS.items())))
    monkeypatch.setattr(whitebox_adoption, 'PRODUCTS', ordered)
    monkeypatch.setattr(api, 'PRODUCTS', ordered)
    affected = whitebox_adoption.transitive_products(['physical_model'])
    assert {'distribution_extraction', 'loaded_state_solution', 'requirements_evaluation'} <= set(affected)


def test_requirement_revision_stales_claim_but_preserves_raw_model_inputs():
    project, _ = fixture()
    historical = {'provenance': api.provenance_for(project, ['requirements_evaluation'])}
    raw = {'provenance': api.provenance_for(project, ['channel_state_models'])}
    before = deepcopy(project)
    result = rfdesign.apply_transaction(project, {
        'expected_revision_id': 'rev_0001', 'idempotency_key': 'changed_contract',
        'operations': [{'op': 'set_requirement_target', 'requirement_id': 'req_amplifier_gain',
                        'target': {'value': 21, 'unit': 'dB', 'quantity_kind': 'log_power_ratio'},
                        'rationale': 'Software regression only: explicitly stronger development allocation.'}]})
    assert result['status'] == 'applied', result
    assert result['new_revision_id'] == 'rev_0002'
    assert not rfdesign.evidence_currency(result['project'], historical)['current']
    assert rfdesign.evidence_currency(result['project'], raw)['current']
    assert project == before
