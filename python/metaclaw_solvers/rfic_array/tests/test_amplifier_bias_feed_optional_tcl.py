"""Actual production imports without Tk; recipe dependency stays explicit."""
import builtins
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[4]
PDK = REPO / 'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
MODULES = (
    'amplifier_second_interstage_route', 'amplifier_interstage_feedback',
    'amplifier_input_matching_route', 'amplifier_input_access',
    'amplifier_input_feedback', 'amplifier_bias_access', 'whitebox_sources',
    'channel_circuit', 'amplifier_output_block', 'channel_pa_source',
    'channel_pa_assembly', 'channel_pa_native',
)



def _local_files(paths):
    missing = [path for path in paths if not path.exists()]
    if missing:
        message = 'Explicit local Tcl recipe fixture unavailable: ' + ', '.join(str(path) for path in missing)
        if os.environ.get('METACLAW_REQUIRE_LOCAL_TCL_FIXTURES') == '1':
            pytest.fail(message)
        pytest.skip(message)
    assert all(path.is_file() for path in paths), 'Local recipe fixture must be a regular file'


@pytest.fixture
def actual_recipe_inputs():
    _local_files([PDK / 'ihp/inductor2_code.py', PDK / 'ihp/inductors_code.py',
                  PDK / 'ihp/utility_functions.py', PDK / 'callbacks/inductor_cb.tcl'])


@pytest.fixture
def actual_recipe_golden(actual_recipe_inputs):
    pointer = REPO / 'tmp/rfic-codesign08/current-root.txt'
    _local_files([pointer])
    evidence = Path(pointer.read_text(encoding='utf-8').strip())
    golden = evidence / 'pa-bias-matching-native-positive-01/bias-feed.yaml'
    _local_files([golden])
    return golden

def test_actual_production_import_roster_does_not_require_tkinter():
    # A fresh isolated process reaches the real twelve installed-module import
    # boundaries. No production module or its dependencies are stubbed.
    code = r'''
import importlib
import importlib.abc
import json
import os
from pathlib import Path
import sys
repo = Path(sys.argv[1])
sys.path[:0] = [str(repo / 'python'),
    str(repo / 'tmp/rfic-amplifier-20260921/dependencies/python'),
    str(repo / 'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/pycell4klayout-api/source/python')]
attempts = []
class MissingTk(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == '_tkinter' or fullname == 'tkinter' or fullname.startswith('tkinter.'):
            attempts.append(fullname)
            raise ModuleNotFoundError('Embedded runtime has no Tk: ' + fullname, name=fullname)
sys.meta_path.insert(0, MissingTk())
assert not any(name == 'tkinter' or name == '_tkinter' for name in sys.modules)
seen = []
for name in json.loads(sys.argv[2]):
    module = importlib.import_module('metaclaw_solvers.rfic_array.' + name)
    expected = repo / 'python/metaclaw_solvers/rfic_array' / (name + '.py')
    assert Path(module.__file__).resolve() == expected.resolve()
    seen.append(name)
assert attempts == [], attempts
print(json.dumps({'modules': seen, 'tk_import_attempts': attempts}))
'''
    run = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(REPO), json.dumps(MODULES)],
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + '\n' + run.stderr
    value = json.loads(run.stdout.strip().splitlines()[-1])
    assert value == {'modules': list(MODULES), 'tk_import_attempts': []}


def test_actual_recipe_requires_missing_tkinter_explicitly(monkeypatch, actual_recipe_inputs):
    from metaclaw_solvers.rfic_array import amplifier_bias_feed as subject
    original = builtins.__import__
    missing = ModuleNotFoundError('test embedded runtime lacks tkinter', name='tkinter')

    def unavailable(name, *args, **kwargs):
        if name == 'tkinter':
            raise missing
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', unavailable)
    with pytest.raises(RuntimeError, match='BLOCKED_MISSING_TCL_ESTIMATOR') as caught:
        subject.recipe(PDK)
    assert caught.value.__cause__ is missing


def test_actual_recipe_requires_initializable_tcl_explicitly(monkeypatch, actual_recipe_inputs):
    import tkinter
    from metaclaw_solvers.rfic_array import amplifier_bias_feed as subject
    failure = tkinter.TclError('test Tcl initialization unavailable')

    def unavailable():
        raise failure

    monkeypatch.setattr(tkinter, 'Tcl', unavailable)
    with pytest.raises(RuntimeError, match='BLOCKED_MISSING_TCL_ESTIMATOR') as caught:
        subject.recipe(PDK)
    assert caught.value.__cause__ is failure


def test_available_actual_tcl_recipe_matches_retained_full_result(actual_recipe_golden):
    from metaclaw_core import yaml_io
    from metaclaw_solvers.rfic_array import amplifier_bias_feed as subject
    retained = yaml_io.read_yaml(actual_recipe_golden, max_bytes=32 * 1024**2)
    originals = [row['recipe'] for row in retained['primitives'] if row['id'] in subject.IDS]
    assert len(originals) == 2 and originals[0] == originals[1]
    actual = subject.recipe(PDK)
    assert actual == originals[0]
    assert actual['estimate_scope'].startswith('actual PDK inductor_L quasistatic estimate only;')
    assert actual['compact_model'] is None and actual['extracted_model'] is None
    assert actual['physical_qualified'] is False and actual['rf_qualified'] is False
