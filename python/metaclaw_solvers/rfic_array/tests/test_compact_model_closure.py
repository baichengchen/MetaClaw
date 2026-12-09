"""Existing production closure boundaries; copied local text, no model execution.

These tests intentionally use only APIs that exist before the proposed repair.
OSDI/license presence markers satisfy file enumeration only and are never loaded.
"""
from pathlib import Path
import shutil

import pytest

from metaclaw_solvers.rfic_array import channel_circuit as cc


OWNERS = {
    'npn13G2': ('sg13g2_hbt_mod.lib', '.subckt', '.ends npn13G2'),
    'rhigh': ('resistors_mod.lib', '.subckt', '.ends rhigh'),
    'cap_cmim': ('capacitors_mod.lib', '.subckt', '.ends cap_cmim'),
    'cmim_core': ('capacitors_mod.lib', '.model', None),
}


@pytest.fixture(params=['original', 'staged'])
def closure_tree(tmp_path, request):
    actual = cc.MODEL_ROOT/'ngspice'
    required = {*cc.MODEL_SECTIONS, *(value[0] for value in OWNERS.values()),
                'cap_cmomi.lib', 'cap_cmomf.lib'}
    if not actual.is_dir() or any(not (actual/name).is_file() for name in required):
        pytest.skip('Explicit retained local model closure unavailable')
    root = tmp_path/request.param
    models = root/('ngspice' if request.param == 'original' else 'models')
    models.mkdir(parents=True)
    for path in actual.glob('*.lib'):
        shutil.copyfile(path, models/path.name)
    # _model_closure checks presence only. This suite never opens an OSDI loader,
    # dispatches SPICE, or presents these inert markers as actual model binaries.
    (models/'r3_cmc.osdi').write_bytes(b'INERT TEST FILE; NEVER EXECUTE')
    (root/'LICENSE').write_text('Inert closure-presence fixture only\n', encoding='utf-8')
    api = cc._model_closure if request.param == 'original' else cc._model_closure_staged
    return root, models, api


def owned_declaration(models, name):
    filename, directive, ending = OWNERS[name]
    text = (models/filename).read_text(encoding='latin1')
    if ending is None:
        rows = [line for line in text.splitlines() if line.startswith(directive+' '+name+' ')]
        assert len(rows) == 1
        return rows[0]+'\n'
    opening = directive+' '+name+' '
    assert text.count(opening) == 1
    start = text.index(opening)
    end = text.index(ending, start)+len(ending)
    return text[start:end]+'\n'


def append(path, text):
    with path.open('a', encoding='latin1', newline='\n') as stream:
        stream.write('\n'+text)


@pytest.mark.parametrize('name', list(OWNERS))
def test_existing_closure_rejects_protected_duplicate_in_consumed_include(closure_tree, name):
    root, models, api = closure_tree
    baseline = api(root)
    assert {'cap_cmomi.lib', 'cap_cmomf.lib', *(r[0] for r in OWNERS.values())} <= set(baseline)
    direct = {filename: (models/filename).read_bytes() for filename, _, _ in OWNERS.values()}
    copied = owned_declaration(models, name)
    include = models/'cap_cmomi.lib'
    before = include.read_bytes()
    append(include, copied)
    assert include.read_bytes() != before
    assert all((models/filename).read_bytes() == data for filename, data in direct.items())
    with pytest.raises(ValueError, match='protected compact model'):
        api(root)


@pytest.mark.parametrize('form', ['uppercase', 'continuation'])
def test_existing_closure_counts_case_and_continuation_declarations(closure_tree, form):
    root, models, api = closure_tree
    baseline = api(root)
    assert 'cap_cmomi.lib' in baseline
    core = owned_declaration(models, 'cmim_core')
    if form == 'uppercase':
        core = core.upper()
    else:
        core = core.replace('.model cmim_core ', '.model\n+ cmim_core ', 1)
    append(models/'cap_cmomi.lib', core)
    with pytest.raises(ValueError, match='protected compact model'):
        api(root)


def test_existing_closure_follows_added_include_before_counting(closure_tree):
    root, models, api = closure_tree
    before = api(root)
    assert 'additional_compact.lib' not in before
    (models/'additional_compact.lib').write_text(owned_declaration(models, 'rhigh'), encoding='latin1')
    append(models/'cap_cmomi.lib', '.include additional_compact.lib\n')
    with pytest.raises(ValueError, match='protected compact model'):
        api(root)


def test_comments_and_unconsumed_files_do_not_expand_closure(closure_tree):
    root, models, api = closure_tree
    baseline = api(root)
    copied = ''.join(owned_declaration(models, name) for name in OWNERS)
    (models/'not_in_consumed_closure.lib').write_text(copied, encoding='latin1')
    comments = '\n'.join('* '+line for line in copied.splitlines())+'\n'
    append(models/'cap_cmomi.lib', comments)
    append(models/'cap_cmomf.lib', '; .model cmim_core C (CJ=0)\n')
    assert api(root) == baseline


def test_existing_distinct_names_and_declaration_prefixes_remain_independent(closure_tree):
    root, models, api = closure_tree
    baseline = api(root)
    assert {'cap_cmomi.lib', 'cap_cmomf.lib'} <= set(baseline)
    for name in ('npn13G2_review_fixture', 'rhigh_review_fixture', 'cap_cmim_review_fixture'):
        append(models/'cap_cmomi.lib', '.subckt '+name+' p n\n.ends '+name+'\n')
    append(models/'cap_cmomf.lib', '.model cmim_core_review_fixture C (CJ=0)\n')
    assert api(root) == baseline
