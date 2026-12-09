"""HARP discovery service: software-only lifecycle, admission and route tests.

Fake adapters (``simulation.harp_discovery_fakes``) stand in for the numerics and
model lanes. Nothing here is native solver evidence; a passing test shows that the
service composes the frozen core contracts correctly and fails closed.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from flask import Flask
import pytest

from metaclaw_core.ado.bounded_campaign.journal import CampaignJournal
from metaclaw_core.ado.bounded_campaign.runner import BoundedCampaign, DispatchInterrupted
from metaclaw_core.ado.bounded_campaign.spec import SpecError
from metaclaw_core import yaml_io

from simulation import harp_discovery_runtime as service
from simulation.harp_discovery_fakes import FakeCubeEvaluator, REGIONS, TOGGLES, fake_adapters
from simulation.harp_discovery_runtime import (DiscoveryError, HarpDiscoveryRuntime, admit_draft, admit_preparation, admit_request,
                                                allowed_path, core_command)
from simulation.harp_discovery_session import PreparationFailed, SessionLock, SubprocessLauncher, SubprocessPreparer, session_alive
from simulation import harp_discovery_worker as worker
from simulation.harp_discovery_worker import EXIT_COMPLETED, EXIT_PAUSED, EXIT_UNUSABLE
from simulation.ado_api import AdoRuntime
from simulation.antenna_proxy import CLIENT_VERSION_HEADER, allowed_path as proxy_path, install_antenna_proxy
from simulation.configurator_bridge import install_configurator_bridge
from simulation.control_auth import CONTROL_TOKEN_HEADER, ControlAuthenticator, install_control_authentication
from simulation.web_security import install_local_web_security

LIMITS = {'max_evaluations': 64, 'max_wall_seconds': 14400, 'max_model_calls': 160, 'evaluation_timeout_seconds': 600,
          'verification_timeout_seconds': 1200, 'verification_evaluations': 2, 'verification_reserve_seconds': 1200, 'max_rounds': 128}
ALLOWANCE = {'evaluations': 8, 'wall_seconds': 7200, 'model_calls': 20}
PYTHON_ROOT = Path(__file__).resolve().parents[1]


def config_document(**overrides):
    document = {'schema': service.CONFIG_SCHEMA, 'python_executable': sys.executable,
                'adapter_factory': 'simulation.harp_discovery_fakes:fake_adapters',
                'static_preparation': 'simulation.harp_discovery_fakes:fake_static_preparation',
                'model': {'model_name': 'fake-local-2b', 'model_path': 'K:/not-read/fake-2b', 'worker_script': 'python/simulation/ado_local_model_worker.py',
                          'expected_parameter_count': 2213241664},
                'numerics': {'device': 'cpu', 'precision': 'float32', 'mesh_level': 0, 'duration_ns': 20},
                'policy': {'min_improvement_db': 0.05, 'model_timeout_seconds': 30}, 'limits': dict(LIMITS)}
    document.update(overrides)
    return document


def write_config(tmp_path, **overrides):
    path = tmp_path / 'harp-discovery.yaml'
    yaml_io.write_yaml(path, config_document(**overrides), overwrite=True)
    return path


def draft(tiles=('front:4:1', 'front:5:1', 'top:0:0', 'top:1:0'), **overrides):
    value = {'schema': 'metaclaw.surface3d-draft/4', 'name': 'Compact cube', 'revision': 3, 'tile_ids': list(tiles),
             'support': {'kind': 'hollow', 'wall_thickness_mm': 1}, 'feed_profile': 'finite_strip_v1'}
    value.update(overrides)
    return value


def command(**overrides):
    value = {'preset_id': 'metamaterial-antenna', 'arm': 'model', 'goal_text': 'Meet the three sampled targets with copper edits only.',
             'draft': draft(), 'material_law': {'kind': 'conductivity_anchor', 'anchor_hz': 2_450_000_000}, 'allowance': dict(ALLOWANCE),
             'search': {'beam_width': 2, 'max_rounds': 16, 'stagnant_rounds': 4}}
    value.update(overrides)
    return value


class ThreadSession:
    """In-process stand-in for a worker child: same lock, same exit codes, controllable adapters."""

    def __init__(self, target, number):
        self.number, self.exit_code = number, None
        self.thread = threading.Thread(target=self._run, args=(target,), daemon=True)
        self.thread.start()

    def _run(self, target):
        try:
            self.exit_code = target()
        except BaseException as exc:  # noqa: BLE001 - tests must see every failure as an exit code
            self.exit_code = f'raised {type(exc).__name__}: {exc}'

    def poll(self):
        return None if self.thread.is_alive() else self.exit_code

    def alive(self):
        return self.thread.is_alive()

    def join(self, timeout=30):
        self.thread.join(timeout)
        assert not self.thread.is_alive(), 'session thread did not finish'
        return self.exit_code


class ThreadLauncher:
    def __init__(self, make_adapters):
        self.make_adapters = make_adapters
        self.launches = []
        self.adapters = []

    def launch(self, *, python_executable, run_root, spec_path, config_path, number):
        self.launches.append((str(python_executable), Path(run_root), number))
        run_root = Path(run_root)

        def session():
            lock = SessionLock(run_root)
            if not lock.acquire():
                return EXIT_UNUSABLE
            try:
                spec = yaml_io.read_yaml(spec_path)
                adapters = self.make_adapters(spec, run_root)
                self.adapters.append(adapters)
                try:
                    campaign = BoundedCampaign(run_root, spec, catalogue=adapters['catalogue'], evaluator=adapters['evaluator'],
                                               model=adapters.get('model'))
                except SpecError:
                    return EXIT_UNUSABLE
                try:
                    state = campaign.run()
                except DispatchInterrupted:
                    return 1
                except Exception:  # noqa: BLE001
                    return 1
                return EXIT_COMPLETED if state['status'] == 'completed' else EXIT_PAUSED if state['status'] == 'paused' else 2
            finally:
                lock.release()
        return ThreadSession(session, number)


class InProcessPreparer:
    """Runs the worker's preparation function in this process; records every request it was asked."""

    def __init__(self):
        self.requests = []

    def __call__(self, *, python_executable, config_path, request_path, output_path):
        request = yaml_io.read_yaml(request_path)
        self.requests.append(request)
        try:
            fragment = worker.prepare(yaml_io.read_yaml(config_path), request)
        except Exception as exc:  # noqa: BLE001 - mirrors the child's exit path
            raise PreparationFailed(f'static numerical preparation failed: {type(exc).__name__}: {exc}') from None
        yaml_io.write_yaml(output_path, fragment)


def runtime(tmp_path, launcher=None, preparer=None, **config_overrides):
    config_path = write_config(tmp_path, **config_overrides)
    return HarpDiscoveryRuntime(tmp_path / 'discovery', config_path=config_path, launcher=launcher or ThreadLauncher(make_fakes()),
                                preparer=preparer or InProcessPreparer())


def make_fakes(gate=None, crash_before=(), qualification_passed=True):
    def make(spec, root):
        adapters = fake_adapters(spec, root)
        adapters['evaluator'] = FakeCubeEvaluator(spec, root, gate=gate, crash_before=crash_before, qualification_passed=qualification_passed)
        return adapters
    return make


def wait_until(predicate, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def last_session(owner, run_id):
    return owner.sessions[run_id]


# --- route vocabulary -------------------------------------------------------------

@pytest.mark.parametrize('parts, method, expected', [
    (['status'], 'GET', True), (['status'], 'POST', False), (['compile'], 'POST', True), (['compile'], 'GET', False),
    (['runs'], 'GET', True), (['runs'], 'POST', True), (['runs', 'hd-1'], 'GET', True), (['runs', 'hd-1'], 'POST', False),
    (['runs', 'hd-1', 'pause'], 'POST', True), (['runs', 'hd-1', 'continue'], 'POST', True), (['runs', 'hd-1', 'cancel'], 'POST', True),
    (['runs', 'hd-1', 'pause'], 'GET', False), (['runs', 'hd-1', 'decisions'], 'GET', True), (['runs', 'hd-1', 'replay'], 'GET', True),
    (['runs', 'hd-1', 'export'], 'GET', True), (['runs', 'hd-1', 'export'], 'POST', False), (['runs', 'hd-1', 'candidates', 'c00001'], 'GET', True),
    (['runs', 'hd-1', 'candidates', 'c00001'], 'POST', False), (['runs', '..', 'export'], 'GET', False), (['runs', 'hd-1', 'shell'], 'POST', False),
    (['runs', 'hd-1', 'candidates', '../x'], 'GET', False), (['runs', '1bad'], 'GET', False), (['runs', 'hd-1', 'candidates'], 'GET', False),
    (['models'], 'GET', False), (['runs', 'hd-1', 'spec.yaml'], 'GET', False)])
def test_route_vocabulary_is_closed(parts, method, expected):
    assert allowed_path(parts, method) is expected
    assert proxy_path(['ado', 'discovery', *parts], method) is expected


# --- configuration and capability -------------------------------------------------

def test_missing_or_partial_configuration_blocks_start_and_reports_exact_problems(tmp_path):
    launcher = ThreadLauncher(make_fakes())
    owner = HarpDiscoveryRuntime(tmp_path / 'discovery', config_path=tmp_path / 'absent.yaml', launcher=launcher)
    status = owner.dispatch(['status'], 'GET', None)
    assert status['configured'] is False and 'missing' in status['problems'][0]
    assert status['presets']['metamaterial-antenna']['status'] == 'blocked'
    assert status['presets']['metarayban']['capability'] == 'pending_adapter' and status['presets']['metarayban']['status'] == 'blocked'
    assert 'pending adapter' in status['presets']['metarayban']['statement']
    assert status['model'] is None and status['runs'] == []
    with pytest.raises(DiscoveryError) as failure:
        owner.dispatch(['runs'], 'POST', command())
    assert failure.value.code == 'RUNTIME_NOT_CONFIGURED' and failure.value.status == 503 and not launcher.launches
    # Partial configuration: the exact missing fields are named; nothing launches.
    partial = config_document()
    del partial['adapter_factory']
    del partial['static_preparation']
    partial['python_executable'] = str(tmp_path / 'no-such-python.exe')
    yaml_io.write_yaml(tmp_path / 'absent.yaml', partial)
    status = owner.dispatch(['status'], 'GET', None)
    problems = ' | '.join(status['problems'])
    assert 'adapter_factory' in problems and 'static_preparation' in problems and 'interpreter does not exist' in problems
    assert status['configured'] is False
    with pytest.raises(DiscoveryError) as failure:
        owner.dispatch(['compile'], 'POST', command())
    assert failure.value.code == 'RUNTIME_NOT_CONFIGURED' and 'adapter_factory' in str(failure.value)
    assert not launcher.launches


def test_status_describes_configured_runtime_without_launching_anything(tmp_path):
    owner = runtime(tmp_path)
    status = owner.dispatch(['status'], 'GET', None)
    assert status['configured'] is True and status['problems'] == []
    metamaterial = status['presets']['metamaterial-antenna']
    assert metamaterial['status'] == 'configured' and metamaterial['capability'] == 'bounded_copper_search'
    assert metamaterial['evidence'] == {'runs_retained': 0, 'runs_with_completed_evaluations': 0, 'evaluator_engines': []}
    assert 'native execution is not demonstrated' in metamaterial['statement']
    assert [t['frequency_hz'] for t in metamaterial['targets']] == [2_450_000_000, 5_500_000_000, 6_500_000_000]
    assert status['model'] == {'configured_name': 'fake-local-2b', 'provider': 'local_resident_worker', 'expected_parameter_count': 2213241664,
                               'substitution': 'none: no larger model and no other engine is ever used'}
    assert status['native_confirmed'] is False and 'adapter_factory' not in status and 'model_path' not in yaml_io.dumps(status)
    assert {o['declared']['kind'] for o in status['material_law_options']} == {'conductivity_anchor', 'lossless'}
    assert all(o['hidden_conversion'] is False and o['copper'] == 'ideal_pec' for o in status['material_law_options'])
    assert not owner.launcher.launches and not owner.preparer.requests


# --- draft and command admission -----------------------------------------------------

def test_draft_admission_blocks_exactly_and_never_rewrites_the_draft():
    for preset in ('metarayban', 'custom', 'empty'):
        blocked = admit_draft(preset, draft())
        assert blocked['ok'] is False and blocked['blocks'][0]['code'] == 'PRESET_UNSUPPORTED'
    assert 'MetaRayBan' in admit_draft('metarayban', draft())['blocks'][0]['message']
    solid = admit_draft('metamaterial-antenna', draft(support={'kind': 'solid'}))
    assert [b['code'] for b in solid['blocks']] == ['SUPPORT_UNSUPPORTED'] and "{'kind': 'solid'}" in solid['blocks'][0]['message']
    wall = admit_draft('metamaterial-antenna', draft(support={'kind': 'hollow', 'wall_thickness_mm': 2}))
    assert [b['code'] for b in wall['blocks']] == ['SUPPORT_UNSUPPORTED']
    feed = admit_draft('metamaterial-antenna', draft(feed_profile='legacy_delta_gap'))
    assert [b['code'] for b in feed['blocks']] == ['FEED_UNSUPPORTED']
    gap = admit_draft('metamaterial-antenna', draft(tiles=['front:4:1', 'front:4:0', 'top:0:0']))
    assert [b['code'] for b in gap['blocks']] == ['COPPER_ON_ABSENT_FEED_TILE'] and 'front:4:0' in gap['blocks'][0]['message']
    invalid = admit_draft('metamaterial-antenna', draft(tiles=['bottom:0:0', 'top:10:0', 'top:0:0', 'top:0:0', 7]))
    assert all(b['code'] == 'TILE_INVALID' for b in invalid['blocks']) and len(invalid['blocks']) == 4
    original = draft(tiles=['top:1:0', 'front:5:1', 'top:0:0', 'front:4:1'])
    before = deepcopy(original)
    admitted = admit_draft('metamaterial-antenna', original)
    assert original == before
    assert admitted['ok'] and admitted['design_tile_ids'] == ['top:0:0', 'top:1:0'] and 'start_candidate' not in admitted
    assert admitted['removed_fixed_tiles'] == ['front:4:1', 'front:5:1'] and 'always present' in admitted['notes'][0]


def test_command_admission_bounds_targets_material_law_allowance_and_unknown_fields():
    config = config_document()
    for extra in ({'model': 'other-model'}, {'python_executable': 'C:/x/python.exe'}, {'adapter_factory': 'os:system'}, {'solver': 'pngf'}):
        with pytest.raises(DiscoveryError) as failure:
            admit_request(command(**extra), config)
        assert failure.value.code == 'COMMAND_INVALID' and next(iter(extra)) in str(failure.value)
    for bad_targets in [[{'frequency_hz': 2_400_000_000, 'threshold_db': -10}], [{'frequency_hz': 2_450_000_000, 'threshold_db': -10}],
                        [{'frequency_hz': 2_450_000_000, 'threshold_db': -6}, {'frequency_hz': 5_500_000_000, 'threshold_db': -10},
                         {'frequency_hz': 6_500_000_000, 'threshold_db': -10}], [], 'all']:
        with pytest.raises(DiscoveryError) as failure:
            admit_request(command(targets=bad_targets), config)
        assert failure.value.code == 'TARGETS_UNSUPPORTED'
    assert admit_request(command(targets=[{'id': 'a', 'frequency_hz': 2_450_000_000, 'threshold_db': -10},
                                          {'frequency_hz': 5_500_000_000, 'threshold_db': -10.0},
                                          {'frequency_hz': 6_500_000_000, 'threshold_db': -10}]), config)['targets'] == service.SUPPORTED_TARGETS
    for law in [None, {'kind': 'contract_loss_tangent'}, {'kind': 'conductivity_anchor'}, {'kind': 'conductivity_anchor', 'anchor_hz': 8_000_000_000},
                {'kind': 'lossless', 'anchor_hz': 1}]:
        with pytest.raises(DiscoveryError) as failure:
            admit_request(command(material_law=law), config)
        assert failure.value.code == 'MATERIAL_LAW_REQUIRED'
    floor_wall = LIMITS['evaluation_timeout_seconds'] + LIMITS['verification_reserve_seconds']
    for allowance in [{'evaluations': 3, 'wall_seconds': 7200, 'model_calls': 20}, {'evaluations': 8, 'wall_seconds': floor_wall - 1, 'model_calls': 20},
                      {'evaluations': 8, 'wall_seconds': 7200, 'model_calls': 0}, {'evaluations': 65, 'wall_seconds': 7200, 'model_calls': 20},
                      {'evaluations': 8, 'wall_seconds': 7200}, {'evaluations': 8.0, 'wall_seconds': 7200, 'model_calls': 20}]:
        with pytest.raises(DiscoveryError) as failure:
            admit_request(command(allowance=allowance), config)
        assert failure.value.code == 'ALLOWANCE_OUT_OF_BOUNDS'
    with pytest.raises(DiscoveryError) as failure:
        admit_request(command(arm='control', allowance={'evaluations': 8, 'wall_seconds': 7200, 'model_calls': 3}), config)
    assert failure.value.code == 'ALLOWANCE_OUT_OF_BOUNDS' and 'control arm' in str(failure.value)
    with pytest.raises(DiscoveryError) as failure:
        admit_request(command(search={'max_rounds': 129}), config)
    assert failure.value.code == 'SEARCH_INVALID'
    with pytest.raises(DiscoveryError) as failure:
        admit_request(command(goal_text='x' * 2001), config)
    assert failure.value.code == 'COMMAND_INVALID'
    with pytest.raises(DiscoveryError) as failure:
        admit_request(command(preset_id='metarayban'), config)
    assert failure.value.code == 'PRESET_UNSUPPORTED' and failure.value.detail['blocks'][0]['code'] == 'PRESET_UNSUPPORTED'
    request = admit_request(command(), config)
    assert request['design_tile_ids'] == ['top:0:0', 'top:1:0'] and request['targets'] is None
    statement = service.material_law_statement(request['material_law'])
    assert 'only at that anchor' in statement['correspondence'] and statement['hidden_conversion'] is False and statement['copper'] == 'ideal_pec'


def test_numerical_identities_come_only_from_the_static_preparation_and_are_bound_to_the_draft():
    config = config_document()
    request = admit_request(command(), config)
    fragment = worker.prepare(config, {'loss_model': request['material_law'], 'initial_tile_ids': request['design_tile_ids']})
    assert admit_preparation(fragment, request) is fragment
    core = core_command(request, fragment, config)
    # Every numerical identity is the preparation's own value; the service contributes budgets and the configured model name only.
    assert core['start_candidate'] == fragment['start_candidate'] and core['start_candidate']['mask_key'].startswith('fake1:')
    assert core['physical_numerical_spec'] == fragment['physical_numerical_spec']
    assert core['legal_edit_api_version'] == fragment['legal_edit_api_version'] and core['solver_route'] == 'harp_v1'
    assert core['field_evidence']['region_ids'] == REGIONS and core['field_evidence']['frequencies_hz'] == [2_450_000_000, 5_500_000_000, 6_500_000_000]
    assert core['field_evidence']['required_for_field_informed'] is True
    # Policy values are the server's frozen policy, not constants of the service and not client fields.
    assert core['model'] == {'name': 'fake-local-2b', 'digest': None, 'timeout_seconds': 30} and core['search']['max_experiments_per_parent'] == 4096
    assert core['min_improvement_db'] == 0.05
    other_policy = core_command(request, fragment, {**config, 'policy': {'min_improvement_db': 0.25, 'model_timeout_seconds': 45}})
    assert other_policy['min_improvement_db'] == 0.25 and other_policy['model']['timeout_seconds'] == 45
    assert core['budget'] == {'max_evaluations': 8, 'max_model_calls': 20, 'max_wall_seconds': 7200, 'evaluation_timeout_seconds': 600,
                              'verification_timeout_seconds': 1200, 'verification_reserve_seconds': 1200, 'verification_evaluations': 2}
    assert 'tiles/1' not in yaml_io.dumps(core)
    # Server-owned numerical settings reach the preparation; a client value cannot name one.
    assert fragment['physical_numerical_spec']['mesh_level'] == 0 and fragment['physical_numerical_spec']['duration_ns'] == 20.0
    with pytest.raises(ValueError):
        worker.prepare(config, {'loss_model': request['material_law'], 'initial_tile_ids': [], 'mesh_level': 2})
    # An answer for other tiles, another route or a malformed start candidate is refused.
    for mutate in (lambda f: f['start_candidate']['payload'].update(conductor_ids=['top:0:0']), lambda f: f.update(solver_route='pngf'),
                   lambda f: f['start_candidate'].update(mask_key=''), lambda f: f.pop('field_evidence'), lambda f: f.update(physical_numerical_spec={})):
        broken = deepcopy(fragment)
        mutate(broken)
        with pytest.raises(DiscoveryError) as failure:
            admit_preparation(broken, request)
        assert failure.value.code == 'PREPARATION_INVALID' and failure.value.status == 503
    stale = admit_request(command(reviewed={'start_mask_key': 'fake1:top:0:0', 'legal_edit_api_version': fragment['legal_edit_api_version']}), config)
    with pytest.raises(DiscoveryError) as failure:
        admit_preparation(deepcopy(fragment), stale)
    assert failure.value.code == 'REVIEW_BINDING_CHANGED' and failure.value.status == 409
    control = admit_request(command(arm='control', allowance={'evaluations': 8, 'wall_seconds': 7200, 'model_calls': 0}), config)
    assert 'model' not in core_command(control, fragment, config)


def test_compile_preview_is_reviewable_blocked_or_compiled_and_persists_nothing(tmp_path):
    owner = runtime(tmp_path)
    blocked = owner.dispatch(['compile'], 'POST', command(draft=draft(support={'kind': 'solid'})))
    assert blocked['status'] == 'blocked' and blocked['code'] == 'SUPPORT_UNSUPPORTED' and blocked['blocks'][0]['code'] == 'SUPPORT_UNSUPPORTED'
    assert not owner.preparer.requests  # a draft block is explained before the numerics is asked
    unconnected = owner.dispatch(['compile'], 'POST', command(draft=draft(tiles=['front:4:1', 'right:9:9'])))
    assert unconnected['status'] == 'blocked' and unconnected['code'] == 'PREPARATION_FAILED'
    assert 'not connected to the signal pad' in unconnected['message']
    compiled = owner.dispatch(['compile'], 'POST', command())
    assert compiled['status'] == 'compiled' and compiled['spec_identity']['model']['name'] == 'fake-local-2b'
    assert compiled['spec_identity']['budget']['max_evaluations'] == 8 and compiled['spec_identity']['template']['version'] >= 1
    # The frozen per-call model bound and seed are reviewable: the configured policy value, never a core default (120 s).
    assert compiled['spec_identity']['model']['timeout_seconds'] == 30 and type(compiled['spec_identity']['model']['master_seed']) is int
    assert compiled['spec_identity']['objective']['acceptance']['min_improvement_db'] == 0.05
    other = runtime(tmp_path / 'other-policy', policy={'min_improvement_db': 0.25, 'model_timeout_seconds': 45}).dispatch(['compile'], 'POST', command())
    assert other['spec_identity']['model']['timeout_seconds'] == 45 and other['spec_identity']['objective']['acceptance']['min_improvement_db'] == 0.25
    control = owner.dispatch(['compile'], 'POST', command(arm='control', allowance={**ALLOWANCE, 'model_calls': 0}))
    assert control['status'] == 'compiled' and control['spec_identity']['model'] is None
    assert compiled['start_candidate'] == {'candidate_id': 'start', 'mask_key': 'fake1:top:0:0,top:1:0', 'conductor_ids': ['top:0:0', 'top:1:0'],
                                           'removed_fixed_tiles': ['front:4:1', 'front:5:1']}
    assert compiled['reviewed'] == {'start_mask_key': 'fake1:top:0:0,top:1:0', 'legal_edit_api_version': 'fake-cube-edit-catalogue/2'}
    assert compiled['spec_identity']['start_mask_key'] == compiled['reviewed']['start_mask_key']
    assert compiled['spec_identity']['field_evidence']['region_ids'] == REGIONS
    assert [t['id'] for t in compiled['command']['targets']] == ['t1', 't2', 't3']
    assert compiled['static_preparation']['native_execution'] is False
    assert owner.preparer.requests[-1] == {'loss_model': {'kind': 'conductivity_anchor', 'anchor_hz': 2_450_000_000},
                                           'initial_tile_ids': ['top:0:0', 'top:1:0']}
    assert not list((tmp_path / 'discovery').iterdir()) and not owner.launcher.launches
    with pytest.raises(DiscoveryError) as failure:
        owner.dispatch(['compile'], 'POST', command(model='x'))
    assert failure.value.code == 'COMMAND_INVALID'
    # Start with a review binding that no longer matches the draft is refused before anything is created.
    with pytest.raises(DiscoveryError) as failure:
        owner.dispatch(['runs'], 'POST', command(draft=draft(tiles=['front:4:1', 'top:0:0']), reviewed=compiled['reviewed']))
    assert failure.value.code == 'REVIEW_BINDING_CHANGED' and not owner.launcher.launches
    assert not list((tmp_path / 'discovery').iterdir())


# --- lifecycle --------------------------------------------------------------------------

def test_start_pause_continue_completes_with_retained_budget_and_no_repeated_native_call(tmp_path):
    gate = threading.Event()
    launcher = ThreadLauncher(make_fakes(gate=gate))
    owner = runtime(tmp_path, launcher=launcher)
    reviewed = owner.dispatch(['compile'], 'POST', command())['reviewed']
    started = owner.dispatch(['runs'], 'POST', command(reviewed=reviewed))
    run_id = started['id']
    assert started['status'] in ('created', 'running') and started['retired'] is False
    assert started['start_candidate']['mask_key'] == reviewed['start_mask_key'] == started['spec_identity']['start_mask_key']
    assert started['spec_identity']['run_id'] == run_id and started['allowance'] == ALLOWANCE
    assert started['start_candidate']['conductor_ids'] == ['top:0:0', 'top:1:0']
    assert launcher.launches[0][0] == sys.executable and launcher.launches[0][1] == tmp_path / 'discovery' / run_id
    # The child is blocked inside its first native evaluation; the service only reads.
    def in_first_evaluation():
        core = owner.dispatch(['runs', run_id], 'GET', None)['core']
        return core is not None and (core['pending'] or {}).get('kind') == 'evaluation'
    assert wait_until(in_first_evaluation)
    live = owner.dispatch(['runs', run_id], 'GET', None)
    assert live['status'] == 'running' and live['core']['pending']['kind'] == 'evaluation' and live['session']['alive'] is True
    assert live['spent']['evaluations_charged'] == 1 and live['spent']['evaluations_completed'] == 0
    assert live['model_identity']['configured_name'] == 'fake-local-2b' and live['model_identity']['warmed'] is True
    assert live['model_identity']['reported']['reported_name'] == 'fake-local-2b' and live['model_identity']['reported']['evidence'] == 'name_and_structure'
    # A second start while a session is alive is refused; nothing else launches.
    with pytest.raises(DiscoveryError) as failure:
        owner.dispatch(['runs'], 'POST', command())
    assert failure.value.code == 'SESSION_ACTIVE' and len(launcher.launches) == 1
    paused = owner.dispatch(['runs', run_id, 'pause'], 'POST', {})
    assert paused['status'] in ('running', 'pausing') and (tmp_path / 'discovery' / run_id / 'STOP').read_text() == 'pause'
    gate.set()
    assert last_session(owner, run_id).join() == EXIT_PAUSED
    paused = owner.dispatch(['runs', run_id], 'GET', None)
    assert paused['status'] == 'paused' and paused['core']['status'] == 'paused' and paused['session']['exit_code'] == EXIT_PAUSED
    assert paused['session']['alive'] is False and paused['core']['counters']['pauses'] == 1
    evaluator = launcher.adapters[0]['evaluator']
    first_calls = list(evaluator.calls)
    assert paused['spent']['evaluations_completed'] >= 1
    # Polls and reloads never dispatch: the journal revision and the evaluator call list stay fixed.
    revision = paused['core_revision']
    for _ in range(3):
        again = owner.dispatch(['runs', run_id], 'GET', None)
        owner.dispatch(['runs', run_id, 'candidates', 'start'], 'GET', None)
        owner.dispatch(['runs', run_id, 'decisions'], 'GET', None)
    assert again['core_revision'] == revision and evaluator.calls == first_calls
    catalog = owner.dispatch(['runs'], 'GET', {'limit': '5'})
    assert catalog['runs'][0]['id'] == run_id and catalog['runs'][0]['status'] == 'paused' and catalog['active_run_id'] is None
    resumed = owner.dispatch(['runs', run_id, 'continue'], 'POST', {})
    assert resumed['session']['number'] == 2 and len(launcher.launches) == 2
    assert last_session(owner, run_id).join() == EXIT_COMPLETED
    done = owner.dispatch(['runs', run_id], 'GET', None)
    assert done['status'] == 'completed' and done['core']['sessions'] == 2
    assert done['report']['outcome'] in ('targets_met', 'improved_not_all_met', 'no_admitted_improvement')
    second = launcher.adapters[1]['evaluator']
    request_ids = [c[1] for c in evaluator.calls + second.calls]
    assert len(request_ids) == len(set(request_ids)), 'a request id was dispatched twice across sessions'
    assert done['spent']['evaluations_charged'] <= ALLOWANCE['evaluations']
    assert done['spent']['model_calls_charged'] <= ALLOWANCE['model_calls'] and done['spent']['warm_calls'] == 2
    assert done['selection_counts']['field_informed'] + done['selection_counts']['without_field_evidence'] == sum(
        done['selection_counts'][k] for k in ('model', 'model_repair', 'deterministic_fallback', 'control'))
    replayed = owner.dispatch(['runs', run_id, 'replay'], 'GET', None)
    assert replayed['replay'] == 'match' and replayed['revision'] == done['core_revision']
    # Completed runs are immutable.
    for operation in ('pause', 'continue', 'cancel'):
        with pytest.raises(DiscoveryError) as failure:
            owner.dispatch(['runs', run_id, operation], 'POST', {})
        assert failure.value.code == 'RUN_IMMUTABLE' and failure.value.status == 409
    # Candidate projection binds geometry, S11 samples, targets and field rows to one candidate id.
    incumbent = done['core']['incumbent']['candidate_id']
    record = owner.dispatch(['runs', run_id, 'candidates', incumbent], 'GET', None)
    assert record['candidate_id'] == incumbent and record['run_id'] == run_id
    assert record['geometry']['fixed_signal_tiles'] == ['front:4:1', 'front:5:1'] and set(record['geometry']['conductor_ids']) <= set(TOGGLES) | {'top:0:0', 'top:1:0'}
    assert record['samples'] and all(len(row) == 2 for row in record['samples']) and len(record['targets']) == 3
    assert record['field']['status'] == 'valid' and len(record['field']['rows']) == len(REGIONS) * 3
    assert {row['region_id'] for row in record['field']['rows']} == set(REGIONS)
    assert record['label'] in ('provisional_search_observation', 'qualified_by_evaluator_verification', 'start_design')
    if record['label'] == 'qualified_by_evaluator_verification':
        assert record['verification']['passed'] is True
    assert 'native_receipt' not in record and 'output_dir' not in yaml_io.dumps(record)
    # The exact native execution identity survives the sanitized projection, bound to request, candidate, mask and field rows.
    native = record['native_identity']
    assert native['status'] == 'bound' and native['field_bound'] is True and native['request_id'] == record['request_id']
    assert record['native_run_id'] == native['native_run_id'] == f'fake-native-{record["request_id"]}'
    assert {row['native_run_id'] for row in record['field']['rows']} == {record['native_run_id']}
    assert record['material_law']['copper'] == 'ideal_pec'
    start = owner.dispatch(['runs', run_id, 'candidates', 'start'], 'GET', None)
    assert start['role'] == 'start' and start['geometry']['conductor_ids'] == ['top:0:0', 'top:1:0'] and start['label'] == 'start_design'
    for candidate in done['candidates']:
        if candidate['parent_id'] is not None:
            assert candidate['parent_id'] in {c['candidate_id'] for c in done['candidates']}
    with pytest.raises(KeyError):
        owner.dispatch(['runs', run_id, 'candidates', 'c99999'], 'GET', None)
    decisions = owner.dispatch(['runs', run_id, 'decisions'], 'GET', None)
    assert decisions['rounds'] and all(r['selection']['explanation_kind'] == 'unverified_model_hypothesis' for r in decisions['rounds'] if r['selection'])
    assert all(r['acceptance']['kind'] == 'measured_by_fresh_evaluation' for r in decisions['rounds'] if r['acceptance'])
    sources = {r['selection']['source'] for r in decisions['rounds'] if r['selection']}
    assert sources <= {'model', 'model_repair', 'deterministic_fallback'} and 'model' in sources
    exported = owner.dispatch(['runs', run_id, 'export'], 'GET', None)
    text = yaml_io.dumps(exported)
    assert exported['schema'] == 'metaclaw.harp-discovery-public-record/1' and exported['scientific_status'] == 'UNVERIFIED'
    assert exported['spec_identity']['model']['timeout_seconds'] == 30 and owner.dispatch(['runs', run_id], 'GET', None)['spec_identity']['model']['timeout_seconds'] == 30
    assert 'fake selector hypothesis' in text  # the sanitized selector hypothesis is public
    assert 'prompt:' not in text and 'reply:' not in text and 'output_dir' not in text and 'session-' not in text and 'fake-cube-stub' not in text.replace('evaluator_engines', '')
    assert all(c['native_identity']['status'] == 'bound' and c['native_run_id'] for c in exported['candidates'] if c['samples'])
    assert len({c['native_run_id'] for c in exported['candidates'] if c['samples']}) == len([c for c in exported['candidates'] if c['samples']])
    assert [c['candidate_id'] for c in exported['candidates']] == [c['candidate_id'] for c in done['candidates']]
    status = owner.dispatch(['status'], 'GET', None)
    assert status['presets']['metamaterial-antenna']['evidence'] == {'runs_retained': 1, 'runs_with_completed_evaluations': 1,
                                                                     'evaluator_engines': ['fake-cube-stub']}
    assert 'fake-cube-stub' in status['presets']['metamaterial-antenna']['statement']
    assert done['selection_counts']['field_informed'] >= 1 and done['selection_counts']['field_use']


def test_frozen_spec_cannot_be_mutated_between_sessions(tmp_path):
    gate = threading.Event()
    launcher = ThreadLauncher(make_fakes(gate=gate))
    owner = runtime(tmp_path, launcher=launcher)
    run_id = owner.dispatch(['runs'], 'POST', command())['id']
    assert wait_until(lambda: owner.dispatch(['runs', run_id], 'GET', None)['core'] is not None)
    owner.dispatch(['runs', run_id, 'pause'], 'POST', {})
    gate.set()
    assert last_session(owner, run_id).join() == EXIT_PAUSED
    spec_path = tmp_path / 'discovery' / run_id / 'spec.yaml'
    spec = yaml_io.read_yaml(spec_path)
    spec['budget']['max_evaluations'] = 64
    yaml_io.write_yaml(spec_path, spec, overwrite=True, sort_keys=True)
    owner.dispatch(['runs', run_id, 'continue'], 'POST', {})
    assert last_session(owner, run_id).join() == EXIT_UNUSABLE
    after = owner.dispatch(['runs', run_id], 'GET', None)
    assert after['status'] == 'paused' and after['core']['counters']['evaluations_charged'] == 1
    assert yaml_io.read_yaml(spec_path)['budget']['max_evaluations'] == 64  # the file was edited; the journal copy prevailed
    assert CampaignJournal(tmp_path / 'discovery' / run_id).load_spec()['budget']['max_evaluations'] == 8


def test_cancel_retires_run_keeps_journal_and_refuses_continue(tmp_path):
    gate = threading.Event()
    launcher = ThreadLauncher(make_fakes(gate=gate))
    owner = runtime(tmp_path, launcher=launcher)
    run_id = owner.dispatch(['runs'], 'POST', command())['id']
    assert wait_until(lambda: owner.dispatch(['runs', run_id], 'GET', None)['core'] is not None)
    cancelled = owner.dispatch(['runs', run_id, 'cancel'], 'POST', {})
    assert cancelled['retired'] is True and cancelled['status'] in ('running', 'pausing')
    assert (tmp_path / 'discovery' / run_id / 'STOP').read_text() == 'cancel'
    gate.set()
    assert last_session(owner, run_id).join() == EXIT_PAUSED
    after = owner.dispatch(['runs', run_id], 'GET', None)
    assert after['status'] == 'cancelled' and after['core']['status'] == 'paused'
    for operation in ('continue', 'pause'):
        with pytest.raises(DiscoveryError) as failure:
            owner.dispatch(['runs', run_id, operation], 'POST', {})
        assert failure.value.code == 'RUN_RETIRED' and failure.value.status == 409
    assert len(launcher.launches) == 1
    assert owner.dispatch(['runs', run_id, 'replay'], 'GET', None)['replay'] == 'match'
    assert owner.dispatch(['runs'], 'GET', None)['runs'][0]['status'] == 'cancelled'
    # Another run may start now; the cancelled one stays readable.
    second = owner.dispatch(['runs'], 'POST', command())
    assert second['id'] != run_id and len(launcher.launches) == 2
    last_session(owner, second['id']).join()


def test_interrupted_session_is_reconciled_on_continue_without_a_second_dispatch(tmp_path):
    launcher = ThreadLauncher(make_fakes(crash_before=('eval-00001',)))

    class CrashingLauncher(ThreadLauncher):
        def __init__(self):
            super().__init__(None)

        def launch(self, **kwargs):
            run_root = Path(kwargs['run_root'])
            spec = yaml_io.read_yaml(kwargs['spec_path'])
            crash = (f"{spec['run_id']}-eval-00001",) if not self.launches else ()
            self.make_adapters = make_fakes(crash_before=crash)
            return super().launch(**kwargs)

    launcher = CrashingLauncher()
    owner = runtime(tmp_path, launcher=launcher)
    run_id = owner.dispatch(['runs'], 'POST', command())['id']
    assert last_session(owner, run_id).join() == 1
    interrupted = owner.dispatch(['runs', run_id], 'GET', None)
    assert interrupted['status'] == 'interrupted' and interrupted['core']['pending']['kind'] == 'evaluation'
    assert 'reconciles' in interrupted['status_detail']
    owner.dispatch(['runs', run_id, 'continue'], 'POST', {})
    assert last_session(owner, run_id).join() == EXIT_COMPLETED
    done = owner.dispatch(['runs', run_id], 'GET', None)
    assert done['status'] == 'completed' and done['core']['counters']['redispatches'] == 1
    assert 'evaluation_redispatched_after_never_started_reconcile' in done['report']['labels']
    request_ids = [c[1] for adapters in launcher.adapters for c in adapters['evaluator'].calls]
    # The first session raised before native work; the second dispatched eval-00001 exactly once more.
    assert request_ids.count(f'{run_id}-eval-00001') == 2 and len(set(request_ids[1:])) == len(request_ids[1:])


def test_runtime_restart_sees_retained_runs_and_cannot_double_write(tmp_path):
    gate = threading.Event()
    launcher = ThreadLauncher(make_fakes(gate=gate))
    owner = runtime(tmp_path, launcher=launcher)
    run_id = owner.dispatch(['runs'], 'POST', command())['id']
    assert wait_until(lambda: owner.dispatch(['runs', run_id], 'GET', None)['core'] is not None)
    # A new service instance (runtime restart) sees the live session through the lock only.
    reborn = HarpDiscoveryRuntime(tmp_path / 'discovery', config_path=owner.config_path, launcher=ThreadLauncher(make_fakes()),
                                  preparer=InProcessPreparer())
    seen = reborn.dispatch(['runs', run_id], 'GET', None)
    assert seen['status'] == 'running' and seen['session']['alive'] is True
    with pytest.raises(DiscoveryError) as failure:
        reborn.dispatch(['runs', run_id, 'continue'], 'POST', {})
    assert failure.value.code == 'SESSION_ACTIVE'
    with pytest.raises(DiscoveryError) as failure:
        reborn.dispatch(['runs'], 'POST', command())
    assert failure.value.code == 'SESSION_ACTIVE'
    reborn.dispatch(['runs', run_id, 'pause'], 'POST', {})
    gate.set()
    assert last_session(owner, run_id).join() == EXIT_PAUSED
    assert reborn.dispatch(['runs', run_id], 'GET', None)['status'] == 'paused'
    resumed = reborn.dispatch(['runs', run_id, 'continue'], 'POST', {})
    assert resumed['session']['number'] == 2
    assert last_session(reborn, run_id).join() == EXIT_COMPLETED
    assert reborn.dispatch(['runs', run_id], 'GET', None)['status'] == 'completed'


def test_failed_verification_leaves_result_provisional(tmp_path):
    launcher = ThreadLauncher(make_fakes(qualification_passed=False))
    owner = runtime(tmp_path, launcher=launcher)
    # Pad-only start: every fake toggle that adds copper can improve a target, so an incumbent change is expected.
    run_id = owner.dispatch(['runs'], 'POST', command(draft=draft(tiles=['front:4:1', 'front:5:1'])))['id']
    code = last_session(owner, run_id).join()
    done = owner.dispatch(['runs', run_id], 'GET', None)
    assert code == EXIT_COMPLETED, (done['status'], done['status_detail'], done['core'] and done['core']['blocked_reason'])
    assert done['report']['qualified_final'] is None and done['report']['claims']['optimization_success'] is False
    assert done['report']['claims']['numerical_qualification'] is False
    incumbent = done['core']['incumbent']['candidate_id']
    record = owner.dispatch(['runs', run_id, 'candidates', incumbent], 'GET', None)
    assert record['label'] != 'qualified_by_evaluator_verification'
    if incumbent != 'start':
        assert record['label'] == 'provisional_search_observation'
        assert record['verification'] is not None and record['verification']['passed'] is False
        assert done['core']['verification']['passed'] is False
    assert owner.dispatch(['runs'], 'GET', None)['runs'][0]['qualified'] is False


# --- worker child ----------------------------------------------------------------------------

def test_worker_child_runs_fake_campaign_holds_lock_and_refuses_a_second_writer(tmp_path):
    config_path = write_config(tmp_path, numerics={'device': 'cpu', 'precision': 'float32', 'mesh_level': 0, 'duration_ns': 20,
                                                   'fake_delay_seconds': 1.5})
    owner = HarpDiscoveryRuntime(tmp_path / 'discovery', config_path=config_path, launcher=SubprocessLauncher(PYTHON_ROOT),
                                 preparer=SubprocessPreparer(PYTHON_ROOT))
    started = owner.dispatch(['runs'], 'POST', command(allowance={'evaluations': 4, 'wall_seconds': 7200, 'model_calls': 10},
                                                       search={'max_rounds': 2, 'stagnant_rounds': 2}))
    run_id = started['id']
    root = tmp_path / 'discovery' / run_id
    session = owner.sessions[run_id]
    assert wait_until(lambda: owner.dispatch(['runs', run_id], 'GET', None)['core'] is not None, timeout=120)
    assert session_alive(root) is True and session.alive()
    # A second child for the same run refuses to write.
    second = subprocess.run(owner.launcher.argv(python_executable=sys.executable, run_root=root, spec_path=root / 'spec.yaml', config_path=config_path),
                            capture_output=True, text=True, timeout=120, cwd=str(PYTHON_ROOT))
    assert second.returncode == EXIT_UNUSABLE and 'another campaign session holds' in second.stderr
    assert wait_until(lambda: session.poll() is not None, timeout=240), owner.dispatch(['runs', run_id], 'GET', None)['session']['log_tail']
    assert session.poll() == EXIT_COMPLETED, (root / 'session-001.log').read_text(encoding='utf-8', errors='replace')
    assert session_alive(root) is False
    done = owner.dispatch(['runs', run_id], 'GET', None)
    assert done['status'] == 'completed' and done['session']['exit_code'] == EXIT_COMPLETED and done['session']['alive'] is False
    assert done['core']['counters']['evaluations_completed'] >= 1 and 'session finished with status completed' in done['session']['log_tail']
    assert owner.dispatch(['runs', run_id, 'replay'], 'GET', None)['replay'] == 'match'
    # The child used the configured interpreter and the worker module, never a client-supplied path.
    argv = owner.launcher.argv(python_executable=sys.executable, run_root=root, spec_path=root / 'spec.yaml', config_path=config_path)
    assert argv[:7] == [sys.executable, '-B', '-X', 'utf8', '-u', '-m', 'simulation.harp_discovery_worker']


def test_worker_rejects_unusable_configuration_without_writing_a_journal(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    spec_path = tmp_path / 'spec.yaml'
    yaml_io.write_yaml(spec_path, {'arm': 'model'})
    for reference in ['no_colon', 'simulation.harp_discovery_fakes:missing', 'simulation.harp_discovery_fakes:TOGGLES', 'os:system;x', 'bad..module:f']:
        config_path = tmp_path / 'config.yaml'
        yaml_io.write_yaml(config_path, {**config_document(), 'adapter_factory': reference}, overwrite=True)
        assert worker.main(['--root', str(root), '--spec', str(spec_path), '--config', str(config_path)]) == EXIT_UNUSABLE
    assert not (root / 'campaign.sqlite3').exists()
    assert session_alive(root) is False


# --- hosted route -----------------------------------------------------------------------------

def hosted_app(tmp_path, owner):
    app = Flask(__name__)
    app.config.update(TESTING=True, METACLAW_ALLOW_TEST_AUTH_BYPASS=False)
    install_local_web_security(app)
    auth = install_control_authentication(app, ControlAuthenticator(()), require=False)
    origin = 'https://metahz.ai'
    bridge = install_configurator_bridge(app, auth, contract='metaclaw.webui-runtime/1', fingerprint='test', origins=[origin])
    ado = AdoRuntime(root=tmp_path / 'ado')
    ado.discovery = owner

    def forbidden(*_args, **_kwargs):
        raise AssertionError('The discovery route must not use the generic solver proxy.')
    install_antenna_proxy(app, connection_factory=forbidden, ado_handler=ado.handle)
    return app.test_client(), bridge, origin


def test_hosted_discovery_route_requires_pairing_maps_errors_and_keeps_closed_operations_closed(tmp_path):
    launcher = ThreadLauncher(make_fakes())
    owner = runtime(tmp_path, launcher=launcher)
    client, bridge, origin = hosted_app(tmp_path, owner)
    headers = {'Host': 'localhost:8505', CLIENT_VERSION_HEADER: '2', 'Origin': origin}
    base = '/api/antenna/live/ado/discovery'
    status = client.get(base + '/status', headers={'Host': 'localhost:8505', CLIENT_VERSION_HEADER: '2'})
    assert status.status_code == 200 and status.mimetype == 'application/yaml'
    assert yaml_io.loads(status.data)['configured'] is True
    assert client.post(base + '/runs', data=yaml_io.dumps(command()), content_type='application/yaml', headers=headers).status_code == 403
    assert not launcher.launches
    paired = client.post('/api/configurator/pair', data=yaml_io.dumps({'code': bridge.pairing.current_code()[0]}),
                         content_type='application/yaml', headers=headers)
    headers[CONTROL_TOKEN_HEADER] = yaml_io.loads(paired.data)['token']
    blocked = client.post(base + '/runs', data=yaml_io.dumps(command(preset_id='metarayban')), content_type='application/yaml', headers=headers)
    assert blocked.status_code == 422 and yaml_io.loads(blocked.data)['code'] == 'PRESET_UNSUPPORTED' and not launcher.launches
    unknown_model = client.post(base + '/runs', data=yaml_io.dumps(command(model='gemma4:26b')), content_type='application/yaml', headers=headers)
    assert unknown_model.status_code == 422 and 'Unknown command fields' in yaml_io.loads(unknown_model.data)['error']
    started = client.post(base + '/runs', data=yaml_io.dumps(command()), content_type='application/yaml', headers=headers)
    assert started.status_code == 200 and started.mimetype == 'application/yaml'
    run_id = yaml_io.loads(started.data)['id']
    assert len(launcher.launches) == 1
    last_session(owner, run_id).join()
    assert client.get(f'{base}/runs/{run_id}', headers=headers).status_code == 200
    assert client.get(f'{base}/runs/{run_id}/candidates/start', headers=headers).status_code == 200
    assert client.get(f'{base}/runs/hd-missing-0000000', headers=headers).status_code == 404
    assert client.get(f'{base}/runs/{run_id}/candidates/c99999', headers=headers).status_code == 404
    assert client.post(f'{base}/runs/{run_id}/shell', data=yaml_io.dumps({}), content_type='application/yaml', headers=headers).status_code == 404
    assert client.post(f'{base}/runs/{run_id}/pause', data=yaml_io.dumps({}), content_type='application/yaml', headers=headers).status_code == 409
    assert client.get(f'{base}/runs/{run_id}/export?path=../spec', headers=headers).status_code == 400
    assert client.get(f'{base}/runs?limit=1', headers=headers).status_code == 200
    assert client.get(f'{base}/runs?limit=99', headers=headers).status_code == 400
    assert client.post(f'{base}/runs', data=yaml_io.dumps(command()), content_type='application/yaml',
                       headers={**headers, 'Origin': 'https://untrusted.example'}).status_code == 403
    assert client.get(f'{base}/runs/{run_id}', headers={**headers, 'Host': 'metahz.ai'}).status_code in (403, 421)  # untrusted host is refused before the route
    assert client.get(f'{base}/runs/{run_id}', headers={'Host': 'localhost:8505'}).status_code == 409
    exported = client.get(f'{base}/runs/{run_id}/export', headers=headers)
    assert exported.status_code == 200 and yaml_io.loads(exported.data)['scientific_status'] == 'UNVERIFIED'
    assert len(launcher.launches) == 1


def test_ado_runtime_builds_discovery_owner_from_server_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv('METACLAW_HARP_DISCOVERY_CONFIG', str(tmp_path / 'nowhere.yaml'))
    runtime_owner = AdoRuntime(root=tmp_path / 'ado')
    owner = runtime_owner.discovery_runtime()
    assert owner.config_path == tmp_path / 'nowhere.yaml' and owner.root == (tmp_path / 'ado' / 'discovery').resolve()
    response = runtime_owner.handle(['discovery', 'runs'], 'POST', command())
    assert response.status_code == 503 and yaml_io.loads(response.data)['code'] == 'RUNTIME_NOT_CONFIGURED'
    response = runtime_owner.handle(['discovery', 'runs', 'hd-none'], 'GET', None)
    assert response.status_code == 404
    response = runtime_owner.handle(['discovery', 'status'], 'GET', None)
    assert response.status_code == 200 and yaml_io.loads(response.data)['configured'] is False


def _tamper_attachment(root, key, mutate):
    """Rewrite one journal attachment in place (test only) to model a record whose native identity does not hold."""
    import sqlite3
    from metaclaw_core.ado.persistence import decode, encode
    with sqlite3.connect(root / 'campaign.sqlite3') as db:
        document = decode(db.execute('SELECT document FROM attachments WHERE key=?', (key,)).fetchone()[0])
        mutate(document)
        db.execute('UPDATE attachments SET document=? WHERE key=?', (encode(document), key))


def test_missing_or_mismatched_native_identity_is_reported_and_never_presented_as_bound(tmp_path):
    owner = runtime(tmp_path)
    run_id = owner.dispatch(['runs'], 'POST', command())['id']
    last_session(owner, run_id).join()
    root = tmp_path / 'discovery' / run_id
    done = owner.dispatch(['runs', run_id], 'GET', None)
    rows = [c for c in done['candidates'] if c['status'] == 'evaluated']
    assert len(rows) >= 3
    first, second, third = rows[0], rows[1], rows[2]
    assert owner.dispatch(['runs', run_id, 'candidates', first['candidate_id']], 'GET', None)['native_identity']['status'] == 'bound'
    # Receipt without a native run id: identity is missing, not guessed from request or file names.
    _tamper_attachment(root, f'receipt:{first["request_id"]}', lambda receipt: receipt.pop('native_run_id'))
    record = owner.dispatch(['runs', run_id, 'candidates', first['candidate_id']], 'GET', None)
    assert record['native_identity']['status'] == 'missing' and record['native_run_id'] is None
    assert all('native_run_id' not in row for row in record['field']['rows'])
    # Receipt bound to another candidate: mismatch.
    _tamper_attachment(root, f'receipt:{second["request_id"]}', lambda receipt: receipt['binding'].update(candidate_id='someone-else'))
    record = owner.dispatch(['runs', run_id, 'candidates', second['candidate_id']], 'GET', None)
    assert record['native_identity']['status'] == 'mismatch' and record['native_run_id'] is None and 'another request' in record['native_identity']['reason']
    # Field rows that reference another native run than the receipt: mismatch, and the rows carry no native id.
    _tamper_attachment(root, f'fields:{third["request_id"]}', lambda fields: fields['raw']['rows'][0].update(receipt_ref='other-native-run'))
    record = owner.dispatch(['runs', run_id, 'candidates', third['candidate_id']], 'GET', None)
    assert record['native_identity'] == {'native_run_id': f'fake-native-{third["request_id"]}', 'request_id': third['request_id'], 'status': 'mismatch',
                                         'reason': 'the field evidence references another native run than the receipt', 'field_bound': False}
    assert record['native_run_id'] is None
    exported = owner.dispatch(['runs', run_id, 'export'], 'GET', None)
    statuses = {c['candidate_id']: c['native_identity']['status'] for c in exported['candidates']}
    assert statuses[first['candidate_id']] == 'missing' and statuses[second['candidate_id']] == 'mismatch' and statuses[third['candidate_id']] == 'mismatch'


def test_configuration_requires_policy_and_for_the_product_factory_preflight_and_resource_ceilings():
    assert service.validate_config(config_document()) == []
    for policy, text in [(None, 'policy: exactly'), ({'min_improvement_db': 0.05}, 'policy: exactly'), ({'min_improvement_db': 0, 'model_timeout_seconds': 30}, 'policy.min_improvement_db'),
                         ({'min_improvement_db': 0.05, 'model_timeout_seconds': 0}, 'policy.model_timeout_seconds'), ({'min_improvement_db': 0.05, 'model_timeout_seconds': 30.5}, 'policy.model_timeout_seconds')]:
        document = config_document()
        if policy is None:
            del document['policy']
        else:
            document['policy'] = policy
        assert any(text in problem for problem in service.validate_config(document)), (policy, service.validate_config(document))
    # Mesh levels are the numerical lane's knowledge: any nonnegative level is passed to its preparation, none is listed here.
    for level in (0, 1, 2, 3, 4):
        assert service.validate_config(config_document(numerics={'device': 'cpu', 'precision': 'float32', 'mesh_level': level, 'duration_ns': 20})) == []
    for level in (-1, 1.5, '2', None, True):
        assert any('mesh_level' in p for p in service.validate_config(config_document(numerics={'device': 'cpu', 'precision': 'float32', 'mesh_level': level, 'duration_ns': 20})))
    # The product factory needs an explicit model GPU preflight and explicit resource ceilings; test fakes do not.
    product = lambda model=None, numerics=None: config_document(
        adapter_factory=service.PRODUCT_ADAPTER_FACTORY,
        model={**config_document()['model'], **({'preflight': {'max_used_mib': 4000, 'max_util_pct': 20}} if model is None else model)},
        numerics={'adapter_module': 'x.y', 'device': 'cuda:0', 'precision': 'float32', 'mesh_level': 0, 'duration_ns': 20,
                  **({'resource_limits': {'host_memory_limit_bytes': 16 * 1024 ** 3, 'device_memory_limit_bytes': 8 * 1024 ** 3}} if numerics is None else numerics)})
    assert service.validate_config(product()) == []
    assert any('model.preflight' in p for p in service.validate_config(product(model={})))
    assert any('model.preflight' in p for p in service.validate_config(product(model={'preflight': {'max_used_mib': 4000}})))
    both = {'host_memory_limit_bytes': 17179869184, 'device_memory_limit_bytes': 8589934592}
    for ceilings in ({}, {'resource_limits': {}}, {'resource_limits': {**both, 'host_memory_limit_bytes': 0}}, {'resource_limits': {**both, 'device_memory_limit_bytes': 1.5}},
                     {'resource_limits': {'host_memory_limit_bytes': both['host_memory_limit_bytes']}}, {'resource_limits': {'device_memory_limit_bytes': both['device_memory_limit_bytes']}},
                     # An unrelated numerical option is not a ceiling, alone or beside the real ones.
                     {'resource_limits': {'catalogue_max_items': 16384}}, {'resource_limits': {**both, 'catalogue_max_items': 16384}}, {'resource_limits': {**both, 'worker_startup_seconds': 900}}):
        assert any('numerics.resource_limits' in p for p in service.validate_config(product(numerics=ceilings))), ceilings
    missing_module = product()
    del missing_module['numerics']['adapter_module']
    assert any('numerics.adapter_module' in p for p in service.validate_config(missing_module))


def test_a_static_only_mesh_level_reported_by_the_preparation_cannot_start_discovery(tmp_path):
    owner = runtime(tmp_path)

    class StaticOnly(InProcessPreparer):
        def __call__(self, *, python_executable, config_path, request_path, output_path):
            super().__call__(python_executable=python_executable, config_path=config_path, request_path=request_path, output_path=output_path)
            fragment = yaml_io.read_yaml(output_path)
            fragment['static']['mesh_static_only'] = True
            yaml_io.write_yaml(output_path, fragment, overwrite=True)
    owner.preparer = StaticOnly()
    for operation in ('compile', 'runs'):
        with pytest.raises(DiscoveryError) as failure:
            owner.dispatch([operation], 'POST', command())
        assert failure.value.code == 'MESH_STATIC_ONLY' and failure.value.status == 503
    assert not owner.launcher.launches and not list((tmp_path / 'discovery').iterdir())
