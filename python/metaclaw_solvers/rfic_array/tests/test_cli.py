"""Process boundary: exit codes, blocked records and the runtime import rule."""
from pathlib import Path
import re

import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import __main__ as cli

ROOT = Path(__file__).resolve().parents[4]


def test_retained_manifest_document_matches_the_generator(tmp_path):
    # Regenerate with the `manifest` command when the technology sources or the foundation stack change.
    document = ROOT / 'docs/rfic-studio/array4x4/execution/process-technology-manifest.yaml'
    if not document.is_file():
        pytest.skip('source documentation tree is not present in this runtime')
    assert cli.main(['manifest', '--output', str(tmp_path / 'm.yaml')]) == 0
    assert yaml_io.read_yaml(tmp_path / 'm.yaml') == yaml_io.read_yaml(document)


def test_describe_and_manifest_write_records_without_a_native_launch(monkeypatch, tmp_path):
    import subprocess

    def forbidden(*args, **kwargs):
        raise AssertionError('describe must not start a process')

    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    monkeypatch.setattr(subprocess, 'run', forbidden)
    assert cli.main(['describe', '--output', str(tmp_path / 'd.yaml')]) == 0
    description = yaml_io.read_yaml(tmp_path / 'd.yaml')
    assert description['components']['amplifier']['analyses']['nonlinear_power']['status'] == 'blocked'
    assert description['components']['phase_cell']['analyses']['native_small_signal']['status'] == 'blocked'
    assert description['technology']['fabrication_qualified'] is False
    assert cli.main(['manifest', '--output', str(tmp_path / 'm.yaml')]) == 0
    assert yaml_io.read_yaml(tmp_path / 'm.yaml')['technology_id'] == 'ihp_sg13g2_open_preview'


def test_phase_cell_command_returns_results_and_a_blocked_record_for_the_native_route(phase_request, tmp_path):
    yaml_io.write_yaml(tmp_path / 'request.yaml', phase_request)
    assert cli.main(['phase-cell', '--request', str(tmp_path / 'request.yaml'), '--output', str(tmp_path / 'r.yaml')]) == 0
    result = yaml_io.read_yaml(tmp_path / 'r.yaml')
    assert result['job_state'] == 'succeeded' and result['evidence']['domain'] == 'surrogate'
    native = dict(phase_request, analysis={'kind': 'native_small_signal', 'frequencies_hz': [60e9],
                                           'design_frequency_hz': 60e9})
    yaml_io.write_yaml(tmp_path / 'native.yaml', native)
    assert cli.main(['phase-cell', '--request', str(tmp_path / 'native.yaml'), '--output', str(tmp_path / 'b.yaml')]) == 2
    blocked = yaml_io.read_yaml(tmp_path / 'b.yaml')
    assert blocked['job_state'] == 'blocked' and blocked['metrics'] == []
    assert blocked['failure']['code'] == 'DEVICE_RF_ACCURACY_UNQUALIFIED' and blocked['failure']['repair_action']


def test_amplifier_evaluate_without_a_ledger_is_blocked_and_creates_no_campaign(amplifier_request, tmp_path):
    yaml_io.write_yaml(tmp_path / 'request.yaml', amplifier_request)
    run = tmp_path / 'run'
    assert cli.main(['amplifier-evaluate', '--request', str(tmp_path / 'request.yaml'), '--run-dir', str(run)]) == 2
    blocked = yaml_io.read_yaml(run / 'result.yaml')
    assert blocked['job_state'] == 'blocked' and blocked['failure']['code'] == 'FRESH_BUDGET_REQUIRED'
    assert sorted(path.name for path in run.iterdir()) == ['result.yaml']   # no deck, models or raw output
    # A campaign root that does not exist is an error; this boundary never initialises a ledger.
    missing = tmp_path / 'no-campaign'
    assert cli.main(['amplifier-evaluate', '--request', str(tmp_path / 'request.yaml'), '--run-dir',
                     str(tmp_path / 'run2'), '--campaign-root', str(missing)]) == 1
    assert not missing.exists()
    assert cli.main(['plan', '--request', str(tmp_path / 'request.yaml'), '--output', str(tmp_path / 'p.yaml')]) == 2
    assert yaml_io.read_yaml(tmp_path / 'p.yaml')['resource_estimate']['native_launches'] == 1


def test_usage_and_malformed_requests_exit_one_not_blocked(amplifier_request, tmp_path):
    yaml_io.write_yaml(tmp_path / 'bad.yaml', dict(amplifier_request, architecture='four_die_module'))
    assert cli.main(['plan', '--request', str(tmp_path / 'bad.yaml'), '--output', str(tmp_path / 'p.yaml')]) == 1
    assert cli.main(['describe']) == 1
    assert not (tmp_path / 'p.yaml').exists()


def test_runtime_package_does_not_import_this_solver_package():
    # Naming the module as a subprocess target is the intended boundary; an import statement is not.
    statement = re.compile(r'^\s*(from|import)\s+metaclaw_solvers\.rfic_array\b', re.MULTILINE)
    offenders = [path.name for path in sorted((ROOT / 'python' / 'simulation').glob('*.py'))
                 if statement.search(path.read_text(encoding='utf-8', errors='replace'))]
    assert offenders == []
