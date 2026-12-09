"""Synthetic source-parser controls, not native extraction qualification."""
import pytest

from metaclaw_solvers.rfic_array import extraction_profile as profile
from metaclaw_solvers.rfic_array.extraction_instrumentation import name_source_layers


@pytest.fixture
def source(tmp_path):
    deck=tmp_path/'rule_decks';deck.mkdir()
    (deck/'layers.lvs').write_text(
        'metal1_drw = get_polygons(8, 0)\n'
        'metal1_text = labels(8, 25)\n'
        'npn13G2_tc = npn13G2_dev.not(npn13G2_c).interacting(npn13G2_c_pin)\n'
        'npn13G2_c_pin = activ.and(npn_mk)\n'
        'rfnmos_mk = rfnmos_mk_gen.interacting(text_drw.texts(rfnmos_patt))\n'
        'npn13G2_tb = npn13G2_b\n'
        'npn13G2_tb = npn13G2_b.sized(1.nm)\n',encoding='utf-8')
    return tmp_path


def test_missing_policy_preserves_original_inventory(source):
    rows=profile.layer_declarations(source)
    assert [row['symbol'] for row in rows]==['metal1_drw']
    assert rows==profile.layer_declarations(source,policy=profile.LEGACY_LAYER_POLICY)


def test_new_policy_retains_exact_camel_case_and_label_source_locators(source):
    rows=profile.layer_declarations(source,policy=profile.LAYER_POLICY)
    from metaclaw_core.rfdesign.extraction_modes import SEMANTIC_ROLES
    assert all(row['semantic_role'] in SEMANTIC_ROLES for row in rows)
    collector=next(row for row in rows if row['symbol']=='npn13G2_tc')
    assert collector['source_locator']=={'path':'rule_decks/layers.lvs','line':3}
    assert collector['derived_expression']=='npn13G2_dev.not(npn13G2_c).interacting(npn13G2_c_pin)'
    assert collector['original_gds'] is None
    label=next(row for row in rows if row['symbol']=='metal1_text')
    assert label['original_gds']=={'layer':8,'datatype':25}
    assert label['semantic_role']=='terminal_annotation'
    script=name_source_layers({'layer_declarations':rows})
    assert "name(npn13G2_tc, 'npn13G2_tc')" in script
    assert "name(metal1_text, 'metal1_text', 8, 25)" in script
    assert 'connect(' not in script


def test_duplicate_assignments_remain_unbound_without_last_assignment_guess(source):
    rows=profile.layer_declarations(source,policy=profile.LAYER_POLICY)
    duplicates=[row for row in rows if row['symbol']=='npn13G2_tb']
    assert [row['source_locator']['line'] for row in duplicates]==[6,7]
    script=name_source_layers({'layer_declarations':rows})
    assert 'name(npn13G2_tb,' not in script


def test_unknown_policy_and_executable_identifier_are_rejected(source):
    with pytest.raises(ValueError,match='policy'):
        profile.layer_declarations(source,policy='invented')
    with pytest.raises(ValueError,match='variable'):
        name_source_layers({'layer_declarations':[{'symbol':'x); system(1)', 'original_gds':None}]})


def test_uppercase_ruby_constant_is_not_misread_as_local_layer(source):
    (source/'rule_decks/constants.lvs').write_text('NPN13G2 = get_polygons(8, 0)\n',encoding='utf-8')
    assert not any(row['symbol']=='NPN13G2' for row in profile.layer_declarations(source,policy=profile.LAYER_POLICY))
