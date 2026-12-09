"""Identity repair controls compare physical inputs, never fabricate native proof."""
from copy import deepcopy

import pytest

from metaclaw_solvers.rfic_inverse.contract60 import validate_scene, validate_layout_identities
from metaclaw_solvers.rfic_inverse.design60 import (
    compile_candidate60, compile_unique_candidate60, verify_identity_revision,
)


@pytest.fixture(scope="module")
def pair():
    return compile_candidate60(), compile_unique_candidate60()


def test_identity_revision_preserves_every_physical_primitive_and_full_ownership(pair):
    old, new = pair
    assert len({s['id'] for s in old['layout']['flattened_shapes']}) == 190
    assert validate_layout_identities(new) == dict(layout_objects=2789, unique_layout_objects=2789, compact_devices=6)
    assert verify_identity_revision(old, new)['physical_inputs_equal'] is True
    assert new['numerical_geometry'] == old['numerical_geometry']
    assert new['layout']['physical_pins'] == old['layout']['physical_pins']
    assert new['ports'] == old['ports']
    assert new['netlist'] == old['netlist']
    validate_scene(new)
    assert new['qualification']['status'] == 'unqualified'
    assert new['identity_correspondence']['physical_checks_inherited'] is False


@pytest.mark.parametrize('edit', ['polygon', 'hole', 'layer', 'model', 'contact', 'proof', 'ownership'])
def test_binding_rejects_changes_hidden_behind_repaired_IDs(pair, edit):
    old, original = pair
    new = deepcopy(original)
    shape = new['layout']['flattened_shapes'][0]
    if edit == 'polygon': shape['outer_um'][0][0] += .005
    if edit == 'hole': shape['holes_um'].append([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    if edit == 'layer': shape['layer_id'] = 'gds:999:0'
    if edit == 'model': new['partition']['devices'][0]['parameters']['Nx'] = 8
    if edit == 'contact': new['layout']['physical_pins'][0]['center_um'][0] += .005
    if edit == 'proof': new['lineage']['evidence_inherited'] = True
    if edit == 'ownership': new['partition']['devices'][0]['object_ids'].pop()
    with pytest.raises(ValueError): verify_identity_revision(old, new)


def test_duplicate_ID_or_stale_device_reference_cannot_enter_revised_scene(pair):
    _, original = pair
    duplicate = deepcopy(original)
    duplicate['layout']['flattened_shapes'][1]['id'] = duplicate['layout']['flattened_shapes'][0]['id']
    with pytest.raises(ValueError, match='unique'): validate_scene(duplicate)
    stale = deepcopy(original)
    stale['partition']['devices'][0]['object_ids'][0] = 'Q1/region:0'
    with pytest.raises(ValueError, match='exact unique'): validate_scene(stale)


def test_revision_has_distinct_candidate_and_deterministic_full_source_correspondence(pair):
    _, revised = pair
    assert compile_unique_candidate60() == revised
    assert revised['parent_candidate_id'] == 'seed60'
    assert all(row['source_object_id'] and row['layer_id'] for row in revised['identity_correspondence']['shapes'])
    with pytest.raises(ValueError, match='new candidate ID'):
        compile_unique_candidate60(candidate_id='seed60')
