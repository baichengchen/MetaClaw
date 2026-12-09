"""Closed T1 compact-circuit ADO contracts; solver-neutral and standard-library only.

T1 is a conditional screen: the unchanged IHP npn13G2 compact model inside the
60 GHz study fixture, with ideal bias tees, numerical return/substrate
fixtures and a declared Q=13 (60 GHz) fixed-ESR matching-loss assumption.
A feasible T1 point is not physical RF performance, all-frequency stability,
large-signal behaviour or fabrication evidence. The model chooses experiments
(controls, start trial, step); a deterministic compass search chooses every
numeric circuit value on integer lattices defined here.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import math
from pathlib import PurePosixPath, PureWindowsPath
import re

from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.ado.lattice_search import Space

CAMPAIGN_SCHEMA = 'metahz.rfic-circuit-t1-campaign/1'
PLAN_SCHEMA = 'metahz.rfic-circuit-t1-plan/1'
TRIAL_SCHEMA = 'metahz.rfic-circuit-t1-trial/1'
BATCH_SCHEMA = 'metahz.rfic-circuit-t1-batch-evaluation/1'
COMPARISON_SCHEMA = 'metahz.rfic-circuit-t1-comparison/1'
SEARCH_EVENT_SCHEMA = 'metahz.rfic-circuit-t1-search-event/1'
CONTRACT_REVISION = 'rfic-circuit-t1-v1'
FIDELITY_TIER = 'T1_compact_circuit'
TOPOLOGY_ID = 'ihp_academy_input_match_ce_fixture60_v1'
FIXTURE_BUILDER = 'study60.proposal_fixture'
MODEL_REVISION = 'ihp-vbic-academy-part2-20260921-v1'
CONVENTION = 'RMS_exp_positive_j_omega_t'
ARMS = ('ado', 'control')
ARM_PREFIX = {'ado': 't1ado', 'control': 't1ctl'}
# Journals also exist for the separate smoke stage; it never shares a store with an arm.
JOURNAL_PREFIX = {**ARM_PREFIX, 'smoke': 't1smk'}
CONTROL_SCHEDULE = 'compass4d_persistent_restart8_v1'
PROMPT_PROFILE = 'rfic_circuit_plan_v1'
DEFAULT_MODEL = 'gemma4:e4b'
DEFAULT_ENDPOINT = 'http://127.0.0.1:11434'

BAND_HZ = (58_000_000_000, 59_000_000_000, 60_000_000_000, 61_000_000_000, 62_000_000_000)
GUARD_HZ = (1_000_000_000, 5_000_000_000, 10_000_000_000, 20_000_000_000, 30_000_000_000,
            40_000_000_000, 50_000_000_000, 55_000_000_000, 65_000_000_000)
FREQUENCIES_HZ = tuple(sorted(BAND_HZ + GUARD_HZ))
DEVICE = {'model': 'npn13G2', 'Nx': 10, 'model_revision': MODEL_REVISION,
          'self_heating': True, 'temperature_C': 27}

# Integer units: value = units / scale. Bounds are experimental circuit-study
# search assumptions (study60.PROPOSAL_BOUNDS), not PDK geometry admission.
CONTROLS = (
    {'name': 'cq_ff', 'unit': 'fF', 'scale': 10, 'minimum': 250, 'maximum': 600, 'step': 5, 'baseline': 450},
    {'name': 'lq_ph', 'unit': 'pH', 'scale': 10, 'minimum': 500, 'maximum': 1300, 'step': 10, 'baseline': 960},
    {'name': 'vcc_v', 'unit': 'V', 'scale': 1000, 'minimum': 1200, 'maximum': 1500, 'step': 10, 'baseline': 1500},
    {'name': 'vbias_v', 'unit': 'V', 'scale': 1000, 'minimum': 1050, 'maximum': 1150, 'step': 5, 'baseline': 1100},
)
CONTROL_NAMES = tuple(item['name'] for item in CONTROLS)
STEP_CHOICES = (1, 2, 4, 8)
SPACE = Space([{key: item[key] for key in ('name', 'minimum', 'maximum', 'step')} for item in CONTROLS])
BASELINE_INDICES = {'cq_ff': 40, 'lq_ph': 46, 'vcc_v': 30, 'vbias_v': 10}
PERTURBATION_INDICES = {'cq_ff': 50, 'lq_ph': 46, 'vcc_v': 30, 'vbias_v': 10}
RETAINED_S1_INDICES = {'cq_ff': 30, 'lq_ph': 50, 'vcc_v': 20, 'vbias_v': 10}

SPEC_KEYS = ('gain_min_dB', 's11_max_dB', 's22_max_dB', 'mu_min', 'mu_prime_min', 'dc_power_max_W', 'normalization')
TARGETS = {
    'spec': {'gain_min_dB': 10.0, 's11_max_dB': -10.0, 's22_max_dB': -10.0, 'mu_min': 1.05,
             'mu_prime_min': 1.05, 'dc_power_max_W': 0.04,
             'normalization': {'gain_dB': 1.0, 'reflection_dB': 1.0, 'mu': 0.05, 'DC_power_W': 0.04}},
    'metadata': {'status': 'requested_not_admitted', 'guard_rule': 'fixture_conditional_screen'},
}
STABILITY_SCOPE = ('Sampled mu and mu-prime at 14 fixture-conditional frequencies. Every sample uses fixed '
                   'series resistance from Q=13 at 60 GHz, ideal bias tees and numerical return/substrate '
                   'fixtures. Not all-frequency, internal-mode, large-signal or physical stability evidence.')

TRIAL_STATUSES = ('reserved', 'not_launched', 'completed', 'model_limit_violation', 'stability_undefined',
                  'native_nonconvergence', 'interrupted', 'fatal')
KNOWN_OUTCOMES = frozenset({'completed', 'model_limit_violation', 'stability_undefined', 'native_nonconvergence'})
UNKNOWN_OUTCOMES = frozenset({'interrupted', 'not_launched'})
BATCH_STATUSES = ('completed_feasible', 'completed_infeasible', 'no_eligible_trial')

MiB = 1024 ** 2
ARM_NATIVE_ATTEMPTS = 38
ARM_MODEL_REQUESTS = 18
ROUNDS = 6
ATTEMPTS_PER_ROUND = 6
NATIVE_TIMEOUT_SECONDS = 120
MODEL_TIMEOUT_SECONDS = 90
LEGACY_QUALIFICATION_TIMEOUT_SECONDS = 180
STAGE_NATIVE_LIMITS = {'smoke': 3, 'control': ARM_NATIVE_ATTEMPTS, 'ado': ARM_NATIVE_ATTEMPTS, 'verify': 10}
VERIFY_FAMILIES = {'t1_verify': 2, 'qualification': 8}
VERIFY_TIMEOUTS = {'t1_verify': NATIVE_TIMEOUT_SECONDS, 'qualification': LEGACY_QUALIFICATION_TIMEOUT_SECONDS}
SMOKE_FAMILIES = {'t1_trial': 3}
LAUNCH_ARTIFACT_BYTES = 32 * MiB
ARM_STORAGE_BYTES = 2048 * MiB
LAUNCH_HEADROOM_BYTES = 64 * MiB
SNAPSHOT_MAX_BYTES = 64 * MiB
MODEL_RETENTION_BYTES = 18 * MiB
JOURNAL_RESERVE_BYTES = 64 * MiB
RAM_BYTES = 1024 * MiB
WALL_CLOCK_SECONDS = 10_800
COMMIT_MARGIN_SECONDS = 120
CONSECUTIVE_NONCONVERGENCE_LIMIT = 3
# The search uses the exact lexicographic rank order (lattice_search.improves).
# These tolerances only classify reported differences; they never steer search.
TOLERANCES = {'violation_tie': 0.02, 'feasible_gain_tie_dB': 0.05, 'pdc_tie_W': 1.0e-4,
              'replay': 'exact', 'fresh_rerun_relative_S': 1.0e-6, 'fresh_rerun_rank_relative': 1.0e-6,
              'smoke_reproduction_relative_S': 1.0e-6, 'baseline_determinism_relative_S': 1.0e-12}
COMPARISON_GATES = ('arms_completed', 'protocol_identical', 'snapshots_identical', 'no_cross_arm_leakage',
                    'determinism_baseline', 'determinism_perturbation', 'frozen_before_control_start',
                    'control_before_ado', 'replay_verification_ado', 'replay_verification_control',
                    'final_verification')

_ID = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,95}\Z')
_TIMESTAMP = re.compile(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}(?:Z|[+-]\d{2}:\d{2})\Z')
_MODEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z')
_ENDPOINT = re.compile(r'http://(?:127\.0\.0\.1|localhost):[1-9][0-9]{0,4}\Z')
_RELATIVE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}\Z')
_FIXED_ID = re.compile(r't1(?:ado|ctl|smk|ver)_(?:b00|p00|r\d{2}|s\d{2})(?:_.*)?\Z')


def _same(actual, expected, name):
    """Strict structural equality: booleans, ints and floats never substitute."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f'{name} requires exactly {sorted(expected)}')
        for key in expected:
            _same(actual[key], expected[key], f'{name}.{key}')
    elif isinstance(expected, (list, tuple)):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f'{name} requires {len(expected)} items')
        for index, (item, reference) in enumerate(zip(actual, expected)):
            _same(item, reference, f'{name}[{index}]')
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f'{name} differs from the frozen T1 protocol')


def _identifier(value, name):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f'{name} must be a safe identifier')
    return value


def _positive_int(value, name, *, maximum=None):
    if type(value) is not int or value <= 0 or maximum is not None and value > maximum:
        raise ValueError(f'{name} must be a positive integer')
    return value


def timestamp_ok(value, name='timestamp') -> str:
    if not isinstance(value, str) or not _TIMESTAMP.fullmatch(value):
        raise ValueError(f'{name} requires ISO 8601 milliseconds with an explicit timezone')
    datetime.fromisoformat(value.replace('Z', '+00:00'))
    return value


def controls() -> list[dict]:
    return [dict(item) for item in CONTROLS]


def validate_indices(indices) -> dict:
    return SPACE.validate(indices)


def point_from_indices(indices) -> dict:
    """Exact integer division: e.g. 1500/1000 lands on the 1.5 V bound."""
    units = SPACE.units(indices)
    return {item['name']: units[item['name']] / item['scale'] for item in CONTROLS}


def indices_from_point(point) -> dict:
    if not isinstance(point, dict) or set(point) != set(CONTROL_NAMES):
        raise ValueError('Point requires exactly the four T1 controls')
    units = {}
    for item in CONTROLS:
        value = point[item['name']]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{item["name"]} must be a finite number')
        scaled = value * item['scale']
        rounded = round(scaled)
        if abs(scaled - rounded) > 1e-9 * max(1.0, abs(scaled)):
            raise ValueError(f'{item["name"]} is not on its declared lattice')
        units[item['name']] = int(rounded)
    indices = SPACE.indices_from_units(units)
    if point_from_indices(indices) != {k: float(v) for k, v in point.items()}:
        raise ValueError('Point does not reproduce an exact lattice value')
    return indices


def point_key(indices) -> str:
    return SPACE.key(indices)


def candidate_id(arm, kind, round_index=None) -> str:
    prefix = ARM_PREFIX[arm]
    if kind == 'baseline':
        return prefix + '_b00'
    if kind == 'perturbation':
        return prefix + '_p00'
    if kind == 'round' and type(round_index) is int and 1 <= round_index <= 99:
        return f'{prefix}_r{round_index:02d}'
    raise ValueError('Unsupported T1 candidate identity')


def trial_id(candidate, sequence, attempt) -> str:
    _identifier(candidate, 'candidate id')
    _positive_int(sequence, 'sequence', maximum=99)
    _positive_int(attempt, 'attempt', maximum=99)
    return _identifier(f'{candidate}_t{sequence:02d}_a{attempt}', 'trial id')


def event_id(candidate, sequence) -> str:
    _positive_int(sequence, 'event sequence', maximum=9999)
    return _identifier(f'{candidate}_e{sequence:04d}', 'event id')


def arm_allocation(arm, campaign_id, created_at, *, native_timeout_seconds=NATIVE_TIMEOUT_SECONDS) -> dict:
    """Charged-attempt allocation: every native receipt is one of 38, no reserves."""
    families = {'t1_trial': ARM_NATIVE_ATTEMPTS}
    total = ARM_NATIVE_ATTEMPTS * native_timeout_seconds
    per_job = native_timeout_seconds
    if arm == 'ado':
        families['model'] = ARM_MODEL_REQUESTS
        total += ARM_MODEL_REQUESTS * MODEL_TIMEOUT_SECONDS
        per_job = max(per_job, MODEL_TIMEOUT_SECONDS)
    elif arm != 'control':
        raise ValueError('Arm must be ado or control')
    return {'schema': 'metahz.ado-campaign-allocation/1', 'campaign_id': campaign_id, 'created_at': created_at,
            'total_seconds': total, 'per_job_seconds': per_job, 'ram_bytes': RAM_BYTES, 'vram_bytes': 1,
            'bank_storage_bytes': LAUNCH_ARTIFACT_BYTES, 'families': families}


def stage_allocation(stage, campaign_id, created_at) -> dict:
    """Separate smoke and final-verification ledgers; never shared with search arms."""
    if stage == 'smoke':
        families, total, per_job = dict(SMOKE_FAMILIES), 3 * NATIVE_TIMEOUT_SECONDS, NATIVE_TIMEOUT_SECONDS
    elif stage == 'verify':
        families = dict(VERIFY_FAMILIES)
        total = sum(VERIFY_FAMILIES[f] * VERIFY_TIMEOUTS[f] for f in VERIFY_FAMILIES)
        per_job = max(VERIFY_TIMEOUTS.values())
    else:
        raise ValueError('Stage must be smoke or verify')
    return {'schema': 'metahz.ado-campaign-allocation/1', 'campaign_id': campaign_id, 'created_at': created_at,
            'total_seconds': total, 'per_job_seconds': per_job, 'ram_bytes': RAM_BYTES, 'vram_bytes': 1,
            'bank_storage_bytes': LAUNCH_ARTIFACT_BYTES, 'families': families}


def storage_arithmetic() -> dict:
    items = {'native_outputs_bytes': ARM_NATIVE_ATTEMPTS * LAUNCH_ARTIFACT_BYTES,
             'snapshot_bytes': SNAPSHOT_MAX_BYTES, 'model_retention_bytes': MODEL_RETENTION_BYTES,
             'journal_state_bytes': JOURNAL_RESERVE_BYTES}
    total = sum(items.values())
    if total > ARM_STORAGE_BYTES:
        raise ValueError('Declared per-arm storage arithmetic exceeds the aggregate cap')
    return {**items, 'total_bytes': total, 'aggregate_cap_bytes': ARM_STORAGE_BYTES,
            'per_launch_cap_bytes': LAUNCH_ARTIFACT_BYTES, 'launch_headroom_bytes': LAUNCH_HEADROOM_BYTES}


def launch_storage_admissible(used_bytes) -> bool:
    if type(used_bytes) is not int or used_bytes < 0:
        raise ValueError('Used bytes must be a nonnegative integer')
    return used_bytes + LAUNCH_ARTIFACT_BYTES + LAUNCH_HEADROOM_BYTES <= ARM_STORAGE_BYTES


def _frozen(arm, native_timeout_seconds) -> dict:
    return {
        'schema': CAMPAIGN_SCHEMA, 'contract_revision': CONTRACT_REVISION, 'fidelity_tier': FIDELITY_TIER,
        'study': {'topology_id': TOPOLOGY_ID, 'fixture_builder': FIXTURE_BUILDER, 'device': dict(DEVICE)},
        'model_boundary': {
            'electrical_basis': 'pdk_compact_transistor_with_ideal_rlc_fixtures',
            'passive_q': {'value': 13, 'reference_frequency_Hz': 60_000_000_000, 'source': 'declared_assumption'},
            'fixed_fixtures': {'R1_ohm': 5000.0, 'C13_F': 1.0e-13, 'L8_H': 1.0e-6, 'C12_F': 1.0e-6,
                               'RE_ohm': 0.2, 'LE_H': 2.0e-12, 'RSUB_ohm': 10.0},
            'passive_em': 'not_extracted', 'physical_layout': 'none', 'drive': 'small_signal_only'},
        'frequencies': {'band_Hz': list(BAND_HZ), 'guard_Hz': list(GUARD_HZ),
                        'reference_ohm': [50.0, 50.0], 'convention': CONVENTION},
        'controls': controls(), 'targets': deepcopy(TARGETS),
        'baseline_indices': dict(BASELINE_INDICES), 'perturbation_indices': dict(PERTURBATION_INDICES),
        'search': {'maximum_rounds': ROUNDS, 'minimum_live_rounds': ROUNDS, 'stagnation_rounds': ROUNDS,
                   'improvement_resolution': 0.01, 'maximum_finalists': 1,
                   'attempts_per_round': ATTEMPTS_PER_ROUND, 'step_choices': list(STEP_CHOICES),
                   'search_order': 'exact_lexicographic_rank'},
        'native': {'family': 't1_trial', 'attempt_limit': ARM_NATIVE_ATTEMPTS,
                   'per_trial_timeout_seconds': native_timeout_seconds,
                   'per_launch_artifact_bytes': LAUNCH_ARTIFACT_BYTES,
                   'aggregate_artifact_bytes': ARM_STORAGE_BYTES, 'launch_headroom_bytes': LAUNCH_HEADROOM_BYTES,
                   'consecutive_nonconvergence_limit': CONSECUTIVE_NONCONVERGENCE_LIMIT,
                   'ram_bytes': RAM_BYTES, 'threads': 2},
        'limits': {'wall_clock_seconds': WALL_CLOCK_SECONDS, 'commit_margin_seconds': COMMIT_MARGIN_SECONDS,
                   'model_minimum_remaining_seconds': MODEL_TIMEOUT_SECONDS,
                   'native_minimum_remaining_seconds': native_timeout_seconds},
        'tolerances': dict(TOLERANCES),
        'model_compute': ({'service': 'ollama', 'owner': 'external', 'governed_by_allocation': False}
                          if arm == 'ado' else
                          {'service': 'none', 'owner': 'none', 'governed_by_allocation': False}),
    }


def frozen_protocol(arm, native_timeout_seconds=NATIVE_TIMEOUT_SECONDS) -> dict:
    """Public copy of every frozen campaign section (for drafts and displays)."""
    return deepcopy(_frozen(arm, native_timeout_seconds))


def planner_config(arm, *, model=DEFAULT_MODEL, endpoint=DEFAULT_ENDPOINT) -> dict:
    if arm == 'control':
        return {'kind': 'deterministic_control', 'schedule': CONTROL_SCHEDULE, 'initial_step': 8, 'restart_step': 8}
    if arm != 'ado':
        raise ValueError('Arm must be ado or control')
    return {'kind': 'model', 'endpoint': endpoint, 'model': model, 'prompt_profile': PROMPT_PROFILE,
            'role': 'geometry', 'master_seed': 42, 'timeout_seconds': MODEL_TIMEOUT_SECONDS,
            'context_tokens': 8192, 'maximum_attempts': 3, 'offered_trials': 8, 'recent_plans': 6}


def new_campaign(*, arm, campaign_id, pair_id, created_at, source_identity, snapshot,
                 model=DEFAULT_MODEL, endpoint=DEFAULT_ENDPOINT,
                 native_timeout_seconds=NATIVE_TIMEOUT_SECONDS) -> dict:
    value = _frozen(arm, native_timeout_seconds)
    value.update(id=campaign_id, arm=arm, pair_id=pair_id, created_at=created_at,
                 planner=planner_config(arm, model=model, endpoint=endpoint),
                 allocation=arm_allocation(arm, campaign_id, created_at,
                                           native_timeout_seconds=native_timeout_seconds),
                 source_identity=deepcopy(source_identity), snapshot=deepcopy(snapshot))
    return validate_campaign(value)


CAMPAIGN_KEYS = ('schema', 'contract_revision', 'fidelity_tier', 'id', 'arm', 'pair_id', 'created_at', 'study',
                 'model_boundary', 'frequencies', 'controls', 'targets', 'baseline_indices',
                 'perturbation_indices', 'search', 'native', 'limits', 'tolerances', 'model_compute',
                 'planner', 'allocation', 'source_identity', 'snapshot')
SOURCE_IDENTITY_KEYS = ('contract_revision', 'model_revision', 'ngspice_version', 'ngspice_executable',
                        'study60_schema', 'proposal_bounds')


def _validate_snapshot(value):
    if not isinstance(value, dict) or set(value) != {'directory', 'comparison', 'maximum_bytes', 'sources', 'models'}:
        raise ValueError('Snapshot requires directory, comparison, maximum_bytes, sources and models')
    if value['directory'] != 'snapshot' or value['comparison'] != 'direct_byte_equality':
        raise ValueError('Snapshot binding must use the local snapshot and direct byte equality')
    _same(value['maximum_bytes'], SNAPSHOT_MAX_BYTES, 'snapshot.maximum_bytes')
    for key in ('sources', 'models'):
        items = value[key]
        if not isinstance(items, list) or not items or len(items) > 64 or len(set(items)) != len(items):
            raise ValueError(f'snapshot.{key} requires 1..64 unique relative paths')
        for item in items:
            if (not isinstance(item, str) or not _RELATIVE.fullmatch(item) or '..' in item.split('/')
                    or item.startswith('/')):
                raise ValueError(f'snapshot.{key} contains an unsafe path')


def validate_campaign(value) -> dict:
    """Reject anything outside the frozen T1 protocol before a ledger or arm exists."""
    if not isinstance(value, dict) or set(value) != set(CAMPAIGN_KEYS):
        raise ValueError('T1 campaign requires exactly ' + ', '.join(CAMPAIGN_KEYS))
    arm = value['arm']
    if arm not in ARMS or type(arm) is not str:
        raise ValueError('T1 campaign arm must be ado or control')
    campaign_id = _identifier(value['id'], 'campaign id')
    if not campaign_id.startswith(ARM_PREFIX[arm] + '_') or _FIXED_ID.fullmatch(campaign_id):
        raise ValueError(f'{arm} campaign id must start with {ARM_PREFIX[arm]}_ and not collide with trial ids')
    _identifier(value['pair_id'], 'pair id')
    timestamp_ok(value['created_at'], 'created_at')
    native = value['native']
    if not isinstance(native, dict):
        raise ValueError('native settings required')
    timeout = _positive_int(native.get('per_trial_timeout_seconds'), 'native.per_trial_timeout_seconds', maximum=600)
    allocation = value['allocation']
    CampaignLedger.validate_allocation(allocation)
    if allocation['campaign_id'] != campaign_id or allocation['created_at'] != value['created_at']:
        raise ValueError('Allocation must belong to this exact campaign')
    if timeout > allocation['per_job_seconds']:
        raise ValueError('Native trial timeout exceeds the allocation per-job limit')
    planner = value['planner']
    if not isinstance(planner, dict):
        raise ValueError('planner settings required')
    if arm == 'ado':
        model_timeout = planner.get('timeout_seconds')
        if type(model_timeout) is not int or model_timeout > allocation['per_job_seconds']:
            raise ValueError('Model timeout exceeds the allocation per-job limit')
        if not isinstance(planner.get('model'), str) or not _MODEL.fullmatch(planner['model']):
            raise ValueError('An explicit installed local model tag is required')
        if not isinstance(planner.get('endpoint'), str) or not _ENDPOINT.fullmatch(planner['endpoint']):
            raise ValueError('The model endpoint must be local HTTP without credentials')
        _same(planner, planner_config('ado', model=planner['model'], endpoint=planner['endpoint']), 'planner')
    else:
        _same(planner, planner_config('control'), 'planner')
    expected_allocation = arm_allocation(arm, campaign_id, value['created_at'], native_timeout_seconds=timeout)
    for key in ('total_seconds', 'per_job_seconds', 'ram_bytes', 'vram_bytes', 'bank_storage_bytes', 'families'):
        if allocation[key] != expected_allocation[key]:
            raise ValueError(f'Allocation {key} differs from the charged-attempt arithmetic')
    frozen = _frozen(arm, timeout)
    for key, expected in frozen.items():
        _same(value[key], expected, key)
    identity = value['source_identity']
    if not isinstance(identity, dict) or set(identity) != set(SOURCE_IDENTITY_KEYS):
        raise ValueError('source_identity requires exactly ' + ', '.join(SOURCE_IDENTITY_KEYS))
    if identity['contract_revision'] != CONTRACT_REVISION or identity['model_revision'] != MODEL_REVISION:
        raise ValueError('Source identity must bind the current contract and model revision')
    if not isinstance(identity['ngspice_version'], str) or not identity['ngspice_version'].startswith('ngspice-'):
        raise ValueError('An identified ngspice version is required')
    executable = identity['ngspice_executable']
    if (not isinstance(executable, str) or not executable
            or not (PurePosixPath(executable).is_absolute() or PureWindowsPath(executable).is_absolute())):
        raise ValueError('The selected ngspice executable must be an absolute path')
    if identity['study60_schema'] != 'metahz.rfic-60ghz-circuit-study/1':
        raise ValueError('Source identity must bind the 60 GHz circuit study schema')
    bounds = identity['proposal_bounds']
    expected_bounds = {item['name']: [item['minimum'] / item['scale'], item['maximum'] / item['scale']]
                       for item in CONTROLS}
    _same(bounds, expected_bounds, 'source_identity.proposal_bounds')
    _validate_snapshot(value['snapshot'])
    budget_arithmetic(value)
    return deepcopy(value)


def budget_arithmetic(campaign) -> dict:
    allocation, native = campaign['allocation'], campaign['native']
    native_seconds = allocation['families']['t1_trial'] * native['per_trial_timeout_seconds']
    model_seconds = allocation['families'].get('model', 0) * MODEL_TIMEOUT_SECONDS
    if native_seconds + model_seconds > allocation['total_seconds']:
        raise ValueError('Families times timeouts exceed the allocation total')
    if native_seconds + model_seconds + COMMIT_MARGIN_SECONDS > campaign['limits']['wall_clock_seconds']:
        raise ValueError('Reserved invocation time plus commit margin exceeds the wall-clock limit')
    return {'native_attempts': allocation['families']['t1_trial'], 'native_seconds': native_seconds,
            'model_requests': allocation['families'].get('model', 0), 'model_seconds': model_seconds,
            'total_seconds': allocation['total_seconds'], 'rounds': campaign['search']['maximum_rounds'],
            'attempts_per_round': campaign['search']['attempts_per_round'], 'free_retry_reserve': 0,
            'storage': storage_arithmetic()}


def program_arithmetic(native_timeout_seconds=NATIVE_TIMEOUT_SECONDS) -> dict:
    """Whole reviewed program: smoke 3 + control 38 + ADO 38 + verify 10 = 89."""
    native = {'smoke': 3 * NATIVE_TIMEOUT_SECONDS,
              'control': ARM_NATIVE_ATTEMPTS * native_timeout_seconds,
              'ado': ARM_NATIVE_ATTEMPTS * native_timeout_seconds,
              'verify': sum(VERIFY_FAMILIES[f] * VERIFY_TIMEOUTS[f] for f in VERIFY_FAMILIES)}
    return {'native_attempts': dict(STAGE_NATIVE_LIMITS), 'native_attempt_total': sum(STAGE_NATIVE_LIMITS.values()),
            'native_seconds': native, 'native_seconds_total': sum(native.values()),
            'model_requests': ARM_MODEL_REQUESTS, 'model_seconds': ARM_MODEL_REQUESTS * MODEL_TIMEOUT_SECONDS}


def plan_schema(parent_id, offered_trial_ids) -> dict:
    offered = list(offered_trial_ids)
    if not offered:
        raise ValueError('At least one eligible start trial must be offered')
    return {'type': 'object', 'additionalProperties': False,
            'required': ['schema', 'parent_candidate_id', 'start_trial_id', 'controls', 'initial_step', 'hypothesis'],
            'properties': {
                'schema': {'const': PLAN_SCHEMA}, 'parent_candidate_id': {'const': parent_id},
                'start_trial_id': {'enum': offered},
                'controls': {'type': 'array', 'minItems': 1, 'maxItems': len(CONTROL_NAMES), 'uniqueItems': True,
                             'items': {'enum': list(CONTROL_NAMES)}},
                'initial_step': {'enum': list(STEP_CHOICES)},
                'hypothesis': {'type': 'string', 'minLength': 1, 'maxLength': 300}}}


def parse_plan(value, *, parent_id, offered_trial_ids) -> dict:
    """Closed model plan. The model never supplies circuit values, only a step choice."""
    fields = ('schema', 'parent_candidate_id', 'start_trial_id', 'controls', 'initial_step', 'hypothesis')
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError('Plan requires exactly ' + ', '.join(fields))
    if value['schema'] != PLAN_SCHEMA:
        raise ValueError('Unsupported plan schema')
    if value['parent_candidate_id'] != parent_id:
        raise ValueError('Plan is bound to a stale or different parent candidate')
    if not isinstance(value['start_trial_id'], str) or value['start_trial_id'] not in set(offered_trial_ids):
        raise ValueError('Start trial was not among the offered own-arm eligible trials')
    names = value['controls']
    if not isinstance(names, list) or not 1 <= len(names) <= len(CONTROL_NAMES):
        raise ValueError('Plan requires one to four controls')
    if any(not isinstance(name, str) or name not in CONTROL_NAMES for name in names):
        raise ValueError('Plan names an unknown control')
    if len(set(names)) != len(names):
        raise ValueError('Plan repeats a control')
    step = value['initial_step']
    if type(step) is not int or step not in STEP_CHOICES:
        raise ValueError('Initial step must be one of 1, 2, 4 or 8 lattice increments')
    hypothesis = value['hypothesis']
    if not isinstance(hypothesis, str) or not 1 <= len(hypothesis) <= 300 or not hypothesis.strip():
        raise ValueError('Hypothesis must be a nonblank string of at most 300 characters')
    if any(ord(char) < 32 and char not in '\t' for char in hypothesis):
        raise ValueError('Hypothesis contains control characters')
    return {'schema': PLAN_SCHEMA, 'parent_candidate_id': parent_id, 'start_trial_id': value['start_trial_id'],
            'controls': [name for name in CONTROL_NAMES if name in names], 'initial_step': step,
            'hypothesis': hypothesis}


def _finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return float(value)


def _optional(value, name):
    return None if value is None else _finite(value, name)


def _rows(metrics, frequencies, name):
    if not isinstance(metrics, dict) or not isinstance(metrics.get('frequencies'), list):
        raise ValueError(f'{name} amplifier metrics required')
    rows = metrics['frequencies']
    if [row.get('frequency_Hz') for row in rows] != list(frequencies):
        raise ValueError(f'{name} metrics must cover exactly the declared frequencies')
    return rows


def _terms(band_rows, guard_rows, pdc, spec=None):
    """Frozen-spec violation terms recomputed from row values (never trusted from input).

    Band: gain, S11, S22, mu, mu-prime per sample; guard: mu and mu-prime per
    sample (a fixture-conditional screen); DC power exactly once.
    """
    spec = TARGETS['spec'] if spec is None else spec
    norms = spec['normalization']
    below = lambda value, limit, scale: max(0.0, limit - value) / scale
    above = lambda value, limit, scale: max(0.0, value - limit) / scale
    terms = []
    for row in band_rows:
        terms += [below(row['transducer_gain_dB'], spec['gain_min_dB'], norms['gain_dB']),
                  above(row['s11_dB'], spec['s11_max_dB'], norms['reflection_dB']),
                  above(row['s22_dB'], spec['s22_max_dB'], norms['reflection_dB'])]
        terms += [below(row[key], spec[limit], norms['mu']) for key, limit in (('mu', 'mu_min'), ('mu_prime', 'mu_prime_min'))
                  if row[key] is not None]
    for row in guard_rows:
        terms += [below(row[key], spec[limit], norms['mu']) for key, limit in (('mu', 'mu_min'), ('mu_prime', 'mu_prime_min'))
                  if row[key] is not None]
    terms.append(above(pdc, spec['dc_power_max_W'], norms['DC_power_W']))
    return terms


def _close(a, b):
    return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))


def _supplied_violations(row, name):
    """Caller violations must equal the frozen-spec recomputation; None exactly when undefined."""
    spec, norms = TARGETS['spec'], TARGETS['spec']['normalization']
    violations = row.get('violations')
    if not isinstance(violations, dict) or set(violations) != {'gain', 's11', 's22', 'mu', 'mu_prime', 'dc'}:
        raise ValueError(f'{name} violations require gain, s11, s22, mu, mu_prime and dc')
    expected = {'gain': max(0.0, spec['gain_min_dB'] - row['transducer_gain_dB']) / norms['gain_dB'],
                's11': max(0.0, row['s11_dB'] - spec['s11_max_dB']) / norms['reflection_dB'],
                's22': max(0.0, row['s22_dB'] - spec['s22_max_dB']) / norms['reflection_dB']}
    for key, limit in (('mu', 'mu_min'), ('mu_prime', 'mu_prime_min')):
        expected[key] = None if row[key] is None else max(0.0, spec[limit] - row[key]) / norms['mu']
    for key, value in expected.items():
        supplied = violations[key]
        if value is None:
            if supplied is not None:
                raise ValueError(f'{name} {key} violation supplied for an undefined stability value')
        elif (type(supplied) not in (int, float) or not math.isfinite(supplied) or supplied < 0
              or not _close(supplied, value)):
            raise ValueError(f'{name} {key} violation differs from the frozen specification')


def t1_metrics(band, guard, dc_power_W, spec) -> dict:
    """Combine two amplifier_metrics results under the frozen T1 constraint set.

    Every violation is recomputed from the row values under the frozen spec;
    supplied row violations must agree. Gain is never traded against violations.
    """
    _same(spec, TARGETS['spec'], 'targets.spec')
    pdc = _finite(dc_power_W, 'dc_power_W')
    if pdc < 0:
        raise ValueError('Total DC power must be nonnegative')
    band_rows, guard_rows = _rows(band, BAND_HZ, 'band'), _rows(guard, GUARD_HZ, 'guard')
    out_band, out_guard = [], []
    for row, out, name in [(row, out_band, 'band') for row in band_rows] + [(row, out_guard, 'guard') for row in guard_rows]:
        item = {'frequency_Hz': row['frequency_Hz'],
                'transducer_gain_dB': _finite(row['transducer_gain_dB'], 'gain'),
                's11_dB': _finite(row['s11_dB'], 's11'), 's22_dB': _finite(row['s22_dB'], 's22'),
                'mu': _optional(row['mu'], 'mu'), 'mu_prime': _optional(row['mu_prime'], 'mu_prime'),
                'K': _optional(row['K'], 'K'), 'delta_magnitude': _finite(row['delta_magnitude'], 'delta')}
        _supplied_violations(row, name)
        if name == 'guard':  # guard gain and reflection never enter the constraint set
            item = {key: item[key] for key in ('frequency_Hz', 'mu', 'mu_prime', 'K', 'delta_magnitude')}
        item['stability_defined'] = item['mu'] is not None and item['mu_prime'] is not None
        out.append(item)
    return _derived(out_band, out_guard, pdc)


def _derived(out_band, out_guard, pdc):
    terms = _terms(out_band, out_guard, pdc)
    defined = all(row['stability_defined'] for row in out_band + out_guard)
    worst = max(terms)
    band_mu = [row['mu'] for row in out_band]
    guard_mu = [row['mu'] for row in out_guard]
    return {
        'band': out_band, 'guard': out_guard, 'Pdc_W': pdc,
        'min_band_gain_dB': min(row['transducer_gain_dB'] for row in out_band),
        'worst_s11_dB': max(row['s11_dB'] for row in out_band),
        'worst_s22_dB': max(row['s22_dB'] for row in out_band),
        'min_mu_band': min(band_mu) if None not in band_mu else None,
        'min_mu_prime_band': (min(row['mu_prime'] for row in out_band)
                              if all(row['mu_prime'] is not None for row in out_band) else None),
        'min_mu_guard': min(guard_mu) if None not in guard_mu else None,
        'min_mu_prime_guard': (min(row['mu_prime'] for row in out_guard)
                               if all(row['mu_prime'] is not None for row in out_guard) else None),
        'stability_defined': defined, 'feasible': bool(defined and worst == 0.0),
        'worst_normalized_violation': worst,
        'mean_squared_normalized_violation': sum(term * term for term in terms) / len(terms),
        'violation_terms': len(terms), 'guard_rule': TARGETS['metadata']['guard_rule'],
        'stability_scope': STABILITY_SCOPE,
    }


BAND_ROW_KEYS = ('frequency_Hz', 'transducer_gain_dB', 's11_dB', 's22_dB', 'mu', 'mu_prime', 'K',
                 'delta_magnitude', 'stability_defined')
GUARD_ROW_KEYS = ('frequency_Hz', 'mu', 'mu_prime', 'K', 'delta_magnitude', 'stability_defined')


def recheck_metrics(metrics) -> dict:
    """Re-derive every summary, violation aggregate and feasibility flag from stored rows."""
    if not isinstance(metrics, dict):
        raise ValueError('Trial metrics must be a mapping')
    band, guard = metrics.get('band'), metrics.get('guard')
    if (not isinstance(band, list) or not isinstance(guard, list)
            or [row.get('frequency_Hz') if isinstance(row, dict) else None for row in band] != list(BAND_HZ)
            or [row.get('frequency_Hz') if isinstance(row, dict) else None for row in guard] != list(GUARD_HZ)):
        raise ValueError('Stored metrics must cover exactly the band and guard samples')
    for rows, keys in ((band, BAND_ROW_KEYS), (guard, GUARD_ROW_KEYS)):
        for row in rows:
            if set(row) != set(keys):
                raise ValueError('Stored metric rows have unexpected fields')
            for key in keys[1:-1]:
                if key in ('mu', 'mu_prime', 'K'):
                    _optional(row[key], key)
                else:
                    _finite(row[key], key)
            if row['stability_defined'] is not (row['mu'] is not None and row['mu_prime'] is not None):
                raise ValueError('Stored row stability flag disagrees with its mu values')
    expected = _derived(band, guard, _finite(metrics.get('Pdc_W'), 'Pdc_W'))
    if set(metrics) != set(expected):
        raise ValueError('Stored metrics fields differ from the frozen T1 metric set')
    for key, value in expected.items():
        stored = metrics[key]
        if isinstance(value, float) and not (type(stored) in (int, float) and _close(stored, value)):
            raise ValueError(f'Stored metric {key} differs from its re-derived value')
        if not isinstance(value, float) and stored != value:
            raise ValueError(f'Stored metric {key} differs from its re-derived value')
    return expected


def classify_outcome(dc_violations, metrics) -> str:
    """Invalid operating points and undefined stability never compete on gain."""
    if not isinstance(dc_violations, list) or any(not isinstance(item, str) for item in dc_violations):
        raise ValueError('Operating-point violations must be a list of strings')
    if dc_violations:
        return 'model_limit_violation'
    if not metrics['stability_defined']:
        return 'stability_undefined'
    return 'completed'


def rank(metrics) -> tuple:
    """Feasible first; infeasible by worst then mean-squared violation, gain ignored."""
    if not metrics.get('stability_defined'):
        raise ValueError('Undefined stability cannot be ranked')
    if metrics['feasible']:
        return (0, 0.0, 0.0, -float(metrics['min_band_gain_dB']), float(metrics['Pdc_W']))
    return (1, float(metrics['worst_normalized_violation']), float(metrics['mean_squared_normalized_violation']),
            0.0, float(metrics['Pdc_W']))


def comparison_verdict(first, second, tolerances=None) -> str:
    """Frozen tie tolerances for the paired endpoint; not a statistical test."""
    tol = TOLERANCES if tolerances is None else tolerances
    if first is None and second is None:
        return 'tie'
    if first is None or second is None:
        return 'second_better' if first is None else 'first_better'
    if first[0] != second[0]:
        return 'first_better' if first[0] < second[0] else 'second_better'
    if first[0] == 0:
        gain_first, gain_second = -first[3], -second[3]
        if abs(gain_first - gain_second) > tol['feasible_gain_tie_dB']:
            return 'first_better' if gain_first > gain_second else 'second_better'
    else:
        for index in (1, 2):
            if abs(first[index] - second[index]) > tol['violation_tie']:
                return 'first_better' if first[index] < second[index] else 'second_better'
    if abs(first[4] - second[4]) > tol['pdc_tie_W']:
        return 'first_better' if first[4] < second[4] else 'second_better'
    return 'tie'


TRIAL_BASE_KEYS = ('schema', 'id', 'campaign_id', 'arm', 'candidate_id', 'sequence', 'attempt', 'status',
                   'indices', 'point', 'point_key', 'run_directory', 'attribution', 'fidelity_tier',
                   'reserved_at', 'search_incumbent_trial_id', 'purpose')
TRIAL_TERMINAL_KEYS = ('finished_at', 'charged', 'native', 'dc', 'metrics', 'S', 'frequencies_Hz',
                       'eligible', 'feasible', 'rank', 'error', 'recovered_from_retained')


MEASURED_STATUSES = frozenset({'completed', 'model_limit_violation', 'stability_undefined'})
ATTRIBUTION_PLANS = ('model_proposal', 'deterministic_control', 'fixed_protocol')


def _complex_network(value, name):
    """Complete finite 14 x 2 x 2 {re, im} transport of a two-port S matrix."""
    if not isinstance(value, list) or len(value) != len(FREQUENCIES_HZ):
        raise ValueError(f'{name} requires one 2x2 matrix per T1 frequency')
    for matrix in value:
        if not isinstance(matrix, list) or len(matrix) != 2:
            raise ValueError(f'{name} requires 2x2 matrices')
        for row in matrix:
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError(f'{name} requires 2x2 matrices')
            for entry in row:
                if (not isinstance(entry, dict) or set(entry) != {'re', 'im'}
                        or any(type(entry[k]) is not float or not math.isfinite(entry[k]) for k in ('re', 'im'))):
                    raise ValueError(f'{name} entries must be finite re/im floats')


def validate_trial(value) -> dict:
    """Closed trial admission, applied to every write and every read."""
    if not isinstance(value, dict):
        raise ValueError('Trial record required')
    keys = set(value) - {'revision', 'updated_at'}
    status = value.get('status')
    if status not in TRIAL_STATUSES:
        raise ValueError('Unsupported trial status')
    expected = set(TRIAL_BASE_KEYS) | (set(TRIAL_TERMINAL_KEYS) if status != 'reserved' else set())
    if keys != expected:
        raise ValueError('Trial record fields differ from the closed T1 trial schema')
    if value['schema'] != TRIAL_SCHEMA or value['fidelity_tier'] != FIDELITY_TIER:
        raise ValueError('Trial schema or fidelity tier mismatch')
    arm = value['arm']
    if type(arm) is not str or arm not in JOURNAL_PREFIX:
        raise ValueError('Trial arm must be ado, control or smoke')
    prefix = JOURNAL_PREFIX[arm] + '_'
    for key in ('campaign_id', 'candidate_id'):
        if not _identifier(value[key], key).startswith(prefix):
            raise ValueError(f'Trial {key} does not belong to its {arm} journal')
    for key in ('sequence', 'attempt'):
        _positive_int(value[key], key, maximum=99)
    if value['id'] != trial_id(value['candidate_id'], value['sequence'], value['attempt']):
        raise ValueError('Trial id does not bind its candidate, sequence and attempt')
    if value['run_directory'] != 'trials/' + value['id']:
        raise ValueError('Trial run directory must be its own trials/<id> directory')
    indices = validate_indices(value['indices'])
    if value['point_key'] != point_key(indices) or value['point'] != point_from_indices(indices):
        raise ValueError('Trial point identity is inconsistent with its lattice indices')
    attribution = value['attribution']
    if (not isinstance(attribution, dict) or set(attribution) != {'plan', 'point', 'model_execution_id'}
            or attribution['plan'] not in ATTRIBUTION_PLANS
            or attribution['point'] not in ('optimizer_refinement', 'fixed_protocol')
            or (attribution['model_execution_id'] is not None) != (attribution['plan'] == 'model_proposal')
            or attribution['model_execution_id'] is not None and not isinstance(attribution['model_execution_id'], str)):
        raise ValueError('Trial attribution is not a closed plan/point record')
    if value['purpose'] not in ('fixed_point', 'search', 'smoke') or not isinstance(value['reserved_at'], str):
        raise ValueError('Trial purpose or reservation time is invalid')
    if value['search_incumbent_trial_id'] is not None and not str(value['search_incumbent_trial_id']).startswith(prefix):
        raise ValueError('Search incumbent must be a trial of the same journal')
    if status == 'reserved':
        return deepcopy(value)
    for key in ('charged', 'eligible', 'feasible', 'recovered_from_retained'):
        if type(value[key]) is not bool:
            raise ValueError(f'Trial {key} must be a boolean')
    if not isinstance(value['finished_at'], str):
        raise ValueError('A terminal trial records its finish time')
    if value['eligible'] != (status == 'completed'):
        raise ValueError('Only completed trials are eligible')
    if value['feasible'] and not value['eligible']:
        raise ValueError('An ineligible trial cannot be feasible')
    if (value['rank'] is None) == value['eligible']:
        raise ValueError('Exactly eligible trials carry a rank')
    if status in MEASURED_STATUSES:
        if not value['charged'] or not isinstance(value['dc'], dict) or not isinstance(value['native'], dict):
            raise ValueError('A measured native outcome requires its charge, DC point and native receipt')
        if value['error'] is not None:
            raise ValueError('A measured native outcome carries no error')
        _complex_network(value['S'], 'Trial S')
        if value['frequencies_Hz'] != list(FREQUENCIES_HZ):
            raise ValueError('Trial frequencies differ from the frozen T1 samples')
        metrics = recheck_metrics(value['metrics'])
        violations = value['dc'].get('model_limit_violations')
        if not isinstance(violations, list) or any(not isinstance(item, str) for item in violations):
            raise ValueError('Trial DC point must list its model-limit violations')
        if not _close(_finite(value['dc'].get('Pdc_total_W'), 'Pdc_total_W'), metrics['Pdc_W']):
            raise ValueError('Trial DC power differs from the power used by its metrics')
        if classify_outcome(violations, metrics) != status:
            raise ValueError('Trial status differs from its operating point and stability outcome')
        if value['eligible']:
            if value['rank'] != list(rank(metrics)) or value['feasible'] != metrics['feasible']:
                raise ValueError('Eligible trial rank or feasibility differs from its metrics')
    else:
        if any(value[key] is not None for key in ('dc', 'metrics', 'S', 'frequencies_Hz', 'rank')):
            raise ValueError('An unmeasured attempt carries no DC point, metrics, network or rank')
        if not isinstance(value['error'], dict) or set(value['error']) != {'type', 'message'}:
            raise ValueError('An unmeasured attempt records its error type and message')
        if status == 'not_launched' and value['charged']:
            raise ValueError('A trial without a ledger receipt is never charged')
        if status in ('interrupted', 'native_nonconvergence') and not value['charged']:
            raise ValueError('Interrupted and nonconvergent attempts hold a ledger charge')
        if value['charged'] != isinstance(value['native'], dict) or not value['charged'] and value['native'] is not None:
            raise ValueError('Exactly charged attempts carry a native ledger receipt')
    return deepcopy(value)


BATCH_KEYS = ('schema', 'id', 'candidate_id', 'campaign_id', 'arm', 'status', 'eligible', 'metrics', 'trial_ids',
              'charged_attempts', 'result_trials', 'cache_hits', 'skip_bounds', 'interrupted_attempts',
              'not_launched_attempts', 'nonconvergent_attempts', 'attempt_cap', 'unspent_attempts',
              'incumbent_before', 'incumbent_after', 'compass', 'attribution', 'fidelity_tier')


def validate_batch(value) -> dict:
    """Closed controller evaluation that binds its own trials, best result and counts."""
    if not isinstance(value, dict) or set(value) != set(BATCH_KEYS):
        raise ValueError('Batch evaluation fields differ from the closed T1 schema')
    if value['schema'] != BATCH_SCHEMA or value['status'] not in BATCH_STATUSES:
        raise ValueError('Unsupported batch schema or status')
    if value['arm'] not in ARMS or value['fidelity_tier'] != FIDELITY_TIER:
        raise ValueError('Batch arm or fidelity tier is invalid')
    prefix = ARM_PREFIX[value['arm']] + '_'
    candidate = _identifier(value['candidate_id'], 'candidate_id')
    if not candidate.startswith(prefix) or not _identifier(value['campaign_id'], 'campaign_id').startswith(prefix):
        raise ValueError('Batch candidate and campaign must belong to its arm')
    if value['id'] != candidate + '_batch':
        raise ValueError('Batch id must bind its candidate')
    trials = value['trial_ids']
    if (not isinstance(trials, list) or len(set(trials)) != len(trials)
            or any(not isinstance(t, str) or not t.startswith(candidate + '_t') for t in trials)):
        raise ValueError('Batch trial ids must be unique trials of this candidate')
    for key in ('charged_attempts', 'result_trials', 'cache_hits', 'skip_bounds', 'interrupted_attempts',
                'not_launched_attempts', 'nonconvergent_attempts', 'attempt_cap', 'unspent_attempts'):
        if type(value[key]) is not int or value[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    metrics = value['metrics']
    if not isinstance(metrics, dict) or set(metrics) != {'feasible', 'best_trial_id', 'rank', 'summary'}:
        raise ValueError('Batch metrics require feasible, best_trial_id, rank and summary')
    best = metrics['best_trial_id']
    if value['eligible'] != (value['status'] != 'no_eligible_trial') or value['eligible'] != (best is not None):
        raise ValueError('Batch eligibility must follow its explicitly bound best trial')
    if best is not None and best not in trials:
        raise ValueError('Batch best trial must be one of its own trials')
    if metrics['feasible'] is not (value['status'] == 'completed_feasible'):
        raise ValueError('Batch status must follow its best trial feasibility')
    if best is not None:
        rank_value = metrics['rank']
        if (not isinstance(rank_value, list) or len(rank_value) != 5
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in rank_value)
                or rank_value[0] != (0 if metrics['feasible'] else 1)):
            raise ValueError('Batch rank must be the finite rank of its best trial')
    elif metrics['rank'] is not None or metrics['summary'] is not None:
        raise ValueError('A batch without an eligible trial carries no rank')
    charged, unspent, cap = value['charged_attempts'], value['unspent_attempts'], value['attempt_cap']
    if value['nonconvergent_attempts'] > value['result_trials']:
        raise ValueError('Nonconvergent attempts are a subset of recorded results')
    if charged != value['result_trials'] + value['interrupted_attempts']:
        raise ValueError('Charged attempts must equal recorded results plus interrupted attempts')
    if len(trials) != charged + value['not_launched_attempts']:
        raise ValueError('Every batch trial is either charged or not launched')
    compass = value['compass']
    if compass is None:
        if cap != charged or unspent or charged < 1 or value['incumbent_before'] is not None:
            raise ValueError('A fixed-point batch spends exactly its charged attempts')
    else:
        termination = compass.get('termination') if isinstance(compass, dict) else None
        if not 1 <= cap <= ATTEMPTS_PER_ROUND or termination not in ('budget', 'converged', 'exhausted'):
            raise ValueError('A search batch has a cap of at most six attempts and a declared termination')
        if termination == 'budget' and (charged != cap or unspent):
            raise ValueError('A budget-terminated batch spends exactly its cap')
        if termination != 'budget' and charged + unspent != cap:
            raise ValueError('An early-terminated batch declares exactly its unspent attempts')
    attribution = value['attribution']
    if (not isinstance(attribution, dict) or attribution.get('plan') not in ATTRIBUTION_PLANS
            or attribution.get('point') != ('fixed_protocol' if compass is None else 'optimizer_refinement')):
        raise ValueError('Batch attribution must name its plan and point source')
    return deepcopy(value)


COMPARISON_KEYS = ('schema', 'status', 'pair_id', 'created_at', 'arms', 'protocol', 'curve', 'primary_endpoint',
                   'diagnostics', 'tolerances', 'replays', 'final_verification', 'claims', 'scope')


def validate_comparison(value) -> dict:
    """A verdict exists only when every fairness, replay and final-verification gate passed."""
    if not isinstance(value, dict) or set(value) != set(COMPARISON_KEYS):
        raise ValueError('Comparison fields differ from the closed T1 schema')
    if value['schema'] != COMPARISON_SCHEMA or value['status'] not in ('completed', 'partial'):
        raise ValueError('Unsupported comparison schema or status')
    claims = value['claims']
    if claims.get('physical_qualification') != 'not_started' or claims.get('agent_benefit') != 'not_claimed_single_pair':
        raise ValueError('A T1 comparison cannot claim physical qualification or agent benefit')
    endpoint = value['primary_endpoint']
    gates = endpoint.get('gates') if isinstance(endpoint, dict) else None
    if not isinstance(gates, dict) or set(gates) != set(COMPARISON_GATES) or any(type(g) is not bool for g in gates.values()):
        raise ValueError('The comparison must record every gate as a boolean')
    evaluable = all(gates.values())
    if endpoint.get('evaluable') is not evaluable or endpoint.get('failed_gates') != [g for g in COMPARISON_GATES if not gates[g]]:
        raise ValueError('Endpoint evaluability must equal the conjunction of its recorded gates')
    if (endpoint.get('verdict') == 'not_evaluable') == evaluable:
        raise ValueError('Only an evaluable endpoint carries a verdict')
    if (value['status'] == 'completed') != evaluable or claims.get('t1_conditional_result') != endpoint.get('verdict'):
        raise ValueError('Comparison status and claims must follow the gated endpoint')
    return deepcopy(value)
