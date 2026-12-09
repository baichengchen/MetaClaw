import importlib.util
import json
from pathlib import Path

from metaclaw_core import remote_ssh


FIXTURE = Path(__file__).parent / 'fixtures' / 'remote_ssh'


def test_remote_ssh_matches_archived_reference_rows():
    spec = importlib.util.spec_from_file_location('make_reference', FIXTURE / 'make_reference.py')
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    expected = json.loads((FIXTURE / 'reference.json').read_text(encoding='utf-8'))['rows']
    actual = generator.build_rows(remote_ssh)
    assert len(actual) == len(expected)
    assert actual == expected


def test_reference_names_the_archived_module():
    reference = json.loads((FIXTURE / 'reference.json').read_text(encoding='utf-8'))
    assert reference['module'] == 'metaclaw_solvers.antenna_evaluation.remote_cpu_ssh'
