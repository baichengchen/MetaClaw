"""Tiny current/original source normalization contracts; no native execution."""
import copy
import hashlib
import json

import pytest

from simulation.adapters.hfss_construction import data_protocol as data
from simulation.adapters.hfss_construction import normalization as norm


def fixture():
    source = {'nodes': [{'id': 'sheet', 'geometry': {'parameters': {'orientation': 'XZ', 'size': [2, 3]}}}]}
    review = {'accepted': True, 'original_parameters': copy.deepcopy(source['nodes'][0]['geometry']['parameters']),
              'canonical_parameters': {'orientation': 'ZX', 'size': [3, 2]},
              'action': 'preserve source axis order', 'evidence': ['retained review note']}
    return source, review


def test_current_binding_selection_and_lowering_preserve_review_and_source():
    source, review = fixture()
    original = copy.deepcopy(source)
    mapping = norm.new_map({'case': norm.bind_design(source, 'a' * 64, {'sheet': review})})
    selected = norm.select_designs(data.loads(data.dumps(mapping)), ['case'])
    assert selected == mapping
    lowered, receipts = norm.apply_normalizations(source, 'case', 'a' * 64, selected)
    assert source == original
    assert mapping['designs']['case']['nodes']['sheet'] == review
    assert lowered['nodes'][0]['geometry']['parameters'] == review['canonical_parameters']
    assert receipts[0]['schema'] == 'metaclaw.source-normalization-receipt/2'
    assert receipts[0]['encoding'] == data.ENCODING
    assert receipts[0]['source_evidence'] == review['evidence']


def test_pending_or_changed_binding_and_unreviewed_alias_are_rejected():
    source, review = fixture()
    review['accepted'] = False
    mapping = norm.new_map({'case': norm.bind_design(source, 'a' * 64, {'sheet': review})})
    with pytest.raises(ValueError, match='Unaccepted'):
        norm.apply_normalizations(source, 'case', 'a' * 64, mapping)
    with pytest.raises(ValueError, match='binding mismatch'):
        norm.apply_normalizations(source, 'case', 'b' * 64, mapping)
    changed = copy.deepcopy(source)
    changed['nodes'][0]['geometry']['parameters']['size'][0] = 4
    with pytest.raises(ValueError, match='binding mismatch'):
        norm.apply_normalizations(changed, 'case', 'a' * 64, mapping)
    with pytest.raises(ValueError, match='explicit source-bound'):
        norm.apply_normalizations(source, 'case', 'a' * 64, norm.new_map())
    assert norm.apply_normalizations({'nodes': []}, 'case', 'a' * 64, norm.new_map()) == ({'nodes': []}, [])


def test_original_inspection_cannot_transfer_approval():
    source, review = fixture()
    original_digest = hashlib.sha256(json.dumps(source, sort_keys=True, separators=(',', ':'),
                                               ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    mapping = {'schema': norm.ORIGINAL_SCHEMA, 'designs': {'case': {'source_sha256': 'a' * 64,
               'source_semantic_sha256': original_digest, 'nodes': {'sheet': review}}}}
    before = copy.deepcopy((source, mapping))
    report = norm.inspect_original_map(source, 'case', 'a' * 64, mapping)
    assert report['correction_count'] == 1
    assert not any(report[k] for k in ('source_changes_applied', 'current_authorization_granted', 'native_calls_performed'))
    assert (source, mapping) == before
    for call in (lambda: norm.select_designs(mapping, ['case']),
                 lambda: norm.apply_normalizations(source, 'case', 'a' * 64, mapping)):
        with pytest.raises(ValueError, match='Current normalization'):
            call()
    mapping['encoding'] = data.ENCODING
    with pytest.raises(ValueError, match='Expected original'):
        norm.inspect_original_map(source, 'case', 'a' * 64, mapping)
