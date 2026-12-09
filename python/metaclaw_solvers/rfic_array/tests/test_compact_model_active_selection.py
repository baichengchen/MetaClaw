"""Actual retained corner text; existing original/staged APIs, no model execution."""
import pytest

from metaclaw_solvers.rfic_array.tests.test_compact_model_closure import (
    closure_tree, owned_declaration, append,
)


def add_to_nominal(models, line):
    path = models/'cornerCAP.lib'
    text = path.read_text(encoding='latin1')
    assert text.count('.ENDL cap_typ\n') == 1
    path.write_text(text.replace('.ENDL cap_typ\n', line+'\n.ENDL cap_typ\n', 1), encoding='latin1')


def test_nominal_admits_inactive_mismatch_models_but_retains_their_files(closure_tree):
    root, models, api = closure_tree
    inactive = ['capacitors_mod_mismatch.lib', 'sg13g2_hbt_mod_mismatch.lib', 'resistors_mod_mismatch.lib']
    original = {name: (models/name).read_bytes() for name in inactive}
    result = api(root)
    assert set(inactive) <= set(result)
    assert all((models/name).read_bytes() == value for name, value in original.items())


def test_inactive_selected_elsewhere_duplicate_is_not_nominal_active(closure_tree):
    root, models, api = closure_tree
    before = api(root)
    append(models/'capacitors_mod_mismatch.lib', owned_declaration(models, 'npn13G2'))
    assert api(root) == before


def test_active_corner_include_still_rejects_competing_declaration(closure_tree):
    root, models, api = closure_tree
    api(root)
    (models/'active_duplicate.lib').write_text(owned_declaration(models, 'cmim_core'), encoding='latin1')
    add_to_nominal(models, '.include active_duplicate.lib')
    with pytest.raises(ValueError, match='protected compact model'):
        api(root)


@pytest.mark.parametrize('selected_duplicate', [False, True])
def test_explicit_transitive_library_section_only_activates_selected_body(closure_tree, selected_duplicate):
    root, models, api = closure_tree
    api(root)
    duplicate = owned_declaration(models, 'cmim_core')
    chosen = duplicate if selected_duplicate else '.param independent_nominal_fixture=1\n'
    (models/'extra_sections.lib').write_text('.lib kept\n'+chosen+'.endl kept\n.lib inactive\n'+duplicate+'.endl inactive\n', encoding='latin1')
    add_to_nominal(models, '.lib extra_sections.lib kept')
    if selected_duplicate:
        with pytest.raises(ValueError, match='protected compact model'):
            api(root)
    else:
        assert 'extra_sections.lib' in api(root)


@pytest.mark.parametrize('defect', ['missing', 'duplicate', 'nested', 'wrong_end', 'outside',
                                  'cycle', 'repeated', 'global_if', 'subckt_include', 'bare_library'])
def test_unsupported_active_selection_fails_closed(closure_tree, defect):
    root, models, api = closure_tree
    api(root)
    if defect in ('missing', 'duplicate', 'nested', 'wrong_end', 'outside'):
        path = models/'cornerCAP.lib'
        text = path.read_text(encoding='latin1')
        if defect == 'missing':
            text = text.replace('.LIB cap_typ\n', '.LIB cap_other\n', 1).replace('.ENDL cap_typ\n', '.ENDL cap_other\n', 1)
        elif defect == 'duplicate':
            text += '\n.lib cap_typ\n.endl cap_typ\n'
        elif defect == 'nested':
            text = text.replace('.LIB cap_typ\n', '.LIB cap_typ\n.lib nested\n.endl nested\n', 1)
        elif defect == 'wrong_end':
            text = text.replace('.ENDL cap_typ\n', '.ENDL wrong\n', 1)
        else:
            text += '\n.param outside_selection=1\n'
        path.write_text(text, encoding='latin1')
    elif defect == 'cycle':
        append(models/'cap_cmomi.lib', '.include cap_cmomi.lib\n')
    elif defect == 'repeated':
        add_to_nominal(models, '.include cap_cmomi.lib')
    elif defect == 'global_if':
        add_to_nominal(models, '.if(1)\n.param scoped_selection=1\n.endif')
    elif defect == 'subckt_include':
        append(models/'cap_cmomi.lib', '.subckt unrelated_fixture p n\n.include cap_cmomf.lib\n.ends unrelated_fixture\n')
    else:
        add_to_nominal(models, '.include cornerRES.lib')
    with pytest.raises(ValueError, match='active compact model selection|Actual nominal process corner missing'):
        api(root)
