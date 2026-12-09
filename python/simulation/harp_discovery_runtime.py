"""HARP Metamaterial discovery service behind the paired antenna API (``ado/discovery``).

The service admits a typed desktop command, asks the numerical lane's configured
STATIC preparation (a short child of the server-configured interpreter) for the
canonical physical/numerical specification, field protocol, legal-edit version,
targets and lowered start mask key of the exact submitted draft, and compiles
those through the bounded campaign core's ``compile_command`` into a frozen run
spec. It keeps one directory per run, launches campaign sessions as children of
the configured interpreter and projects the core's SQLite journal for the browser.

It never builds a numerical identity itself, never imports a solver or a model
runtime (the configured callables do that in the children), never reruns a native
call on a poll or a reload, and fails closed with an exact message whenever the
runtime, the preset, the draft or the allowance cannot be admitted. Model text in
the journal is shown as the selector's hypothesis; measurements come only from
evaluator results.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import secrets
import sqlite3
import tempfile
import threading
import time

from metaclaw_core.ado.bounded_campaign.journal import JournalCorrupt
from metaclaw_core.ado.bounded_campaign.runner import STOP_FILE, build_report, clear_stop_run, inspect_run
from metaclaw_core.ado.bounded_campaign.spec import compile_command
from metaclaw_core.ado.bounded_campaign.state import replay, summary
from metaclaw_core.ado.persistence import encode
from metaclaw_core.harp_contract import BACKEND_ID as HARP_ROUTE
from metaclaw_core.yaml_io import YamlError, read_yaml, write_yaml

from simulation.harp_discovery_session import (RUST_DISCOVERY_OWNER, PreparationFailed, SubprocessLauncher, SubprocessPreparer,
                                                default_python_root, retired_solver_module, session_alive)

CONFIG_SCHEMA = 'metaclaw.harp-discovery-runtime-config/1'
STATUS_SCHEMA = 'metaclaw.harp-discovery-status/1'
COMPILE_SCHEMA = 'metaclaw.harp-discovery-compile/1'
CATALOG_SCHEMA = 'metaclaw.harp-discovery-run-catalog/1'
RUN_SCHEMA = 'metaclaw.harp-discovery-run/1'
CANDIDATE_SCHEMA = 'metaclaw.harp-discovery-candidate/1'
DECISIONS_SCHEMA = 'metaclaw.harp-discovery-decisions/1'
PUBLIC_RECORD_SCHEMA = 'metaclaw.harp-discovery-public-record/1'
RECORD_SCHEMA = 'metaclaw.harp-discovery-run-record/1'
FIELD_EVIDENCE_SCHEMA = 'metaclaw.harp-field-evidence/1'
DRAFT_SCHEMA = 'metaclaw.surface3d-draft/4'

PRESET_METAMATERIAL = 'metamaterial-antenna'
PRESET_METARAYBAN = 'metarayban'
PRESET_CONTRACT_ID = 'metaclaw.pngf-surface3d-contract/2'
# Draft vocabulary of the website contract, used only to explain a block before the numerical
# preparation is asked. Every numerical identity (physical spec, legal-edit version, field
# declaration, start mask key, targets) comes from the configured STATIC preparation of the
# numerical lane; this module never builds one.
FIXED_SIGNAL_TILE_IDS = ('front:4:1', 'front:5:1')
ABSENT_FEED_TILE_IDS = ('front:3:0', 'front:4:0', 'front:5:0', 'front:6:0')
SUPPORT = {'kind': 'hollow', 'wall_thickness_mm': 1}
FEED_PROFILE = 'finite_strip_v1'
SWEEP = {'start_hz': 1_000_000_000, 'step_hz': 50_000_000, 'count': 121}
CONTRACT_MATERIALS = {'fr4': {'epsilon_r': 4.3, 'tan_delta': 0.02}, 'pla': {'epsilon_r': 2.65, 'tan_delta': 0.02}}
SUPPORTED_TARGETS = [{'frequency_hz': 2_450_000_000, 'threshold_db': -10.0}, {'frequency_hz': 5_500_000_000, 'threshold_db': -10.0},
                     {'frequency_hz': 6_500_000_000, 'threshold_db': -10.0}]
LIMIT_FIELDS = ('max_evaluations', 'max_wall_seconds', 'max_model_calls', 'evaluation_timeout_seconds',
                'verification_timeout_seconds', 'verification_evaluations', 'verification_reserve_seconds', 'max_rounds')
LIMIT_BOUNDS = {'max_evaluations': (2, 4096), 'max_wall_seconds': (60, 30 * 86400), 'max_model_calls': (0, 16384),
                'evaluation_timeout_seconds': (1, 86400), 'verification_timeout_seconds': (1, 86400),
                'verification_evaluations': (0, 64), 'verification_reserve_seconds': (0, 30 * 86400), 'max_rounds': (1, 4096)}
MODEL_REQUIRED = ('model_name', 'model_path', 'worker_script', 'expected_parameter_count')
# Search policy values are the coordinator's frozen policy, never constants of this module and never client fields.
POLICY_FIELDS = ('min_improvement_db', 'model_timeout_seconds')
PRODUCT_ADAPTER_FACTORY = 'simulation.harp_discovery_composition:product_adapters'
PREFLIGHT_FIELDS = ('max_used_mib', 'max_util_pct')
# The coordinator's canonical ceiling names (also the numerical write_config keywords). Exactly these two; any other
# key is not a resource ceiling and would admit a run without memory limits.
RESOURCE_LIMIT_FIELDS = ('host_memory_limit_bytes', 'device_memory_limit_bytes')
COMMAND_FIELDS = ('preset_id', 'arm', 'goal_text', 'draft', 'targets', 'material_law', 'allowance', 'search', 'reviewed')
FRAGMENT_FIELDS = ('physical_numerical_spec', 'legal_edit_api_version', 'solver_route', 'field_evidence', 'start_candidate', 'targets')
ALLOWANCE_FIELDS = ('evaluations', 'wall_seconds', 'model_calls')
SEARCH_FIELDS = {'beam_width': (1, 4), 'max_rounds': (1, 4096), 'stagnant_rounds': (1, 4096), 'max_prompt_experiments': (8, 64)}
SEARCH_DEFAULTS = {'beam_width': 2, 'max_rounds': 32, 'stagnant_rounds': 6, 'max_prompt_experiments': 24}
MAX_EXPERIMENTS_PER_PARENT = 4096
MAX_CONFIG_BYTES = 256 * 1024
MAX_RECORD_BYTES = 2 * 1024 * 1024
MAX_FRAGMENT_BYTES = 1024 * 1024
MAX_RUNS = 4096
MAX_LOG_TAIL = 2000
JOURNAL_READ_ATTEMPTS, JOURNAL_READ_PAUSE = 20, 0.05
_CALLABLE = r'[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*'
RUN_ID = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,63}\Z')
CANDIDATE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}\Z')
NATIVE_RUN_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z')
TILE_ID = re.compile(r'(top|front|back|left|right):([0-9]):([0-9])\Z')
CONTINUABLE_CORE = ('created', 'resumable', 'paused', 'blocked', 'failed', 'running')
EVIDENCE_BOUNDARY = [
    'Field rows are sparse air probes at declared standoffs around each face region: they are not volumetric fields, '
    'surface currents, far-field patterns, radiation efficiency or an adjoint sensitivity.',
    'The selector explanation is the local model’s unverified hypothesis for choosing an edit; the sampled S11 change after a '
    'fresh HARP propagation is the measurement. A rejected or fallback selection is a software event, never a physics annotation.',
    'Provisional search observations are not qualified results. Qualification comes only from the evaluator’s '
    'verification verdict on the final incumbent; no efficiency, gain, Q, bandwidth or fabrication claim is made.',
    'Copper is ideal PEC. Dielectric loss follows the declared material law, which equals the website contract’s '
    'constant loss tangent only at the anchor frequency; no hidden conversion is applied.',
]


class DiscoveryError(ValueError):
    """Fail-closed request or runtime error with a stable code."""

    def __init__(self, code: str, message: str, *, status: int = 422, detail=None):
        super().__init__(message)
        self.code, self.status, self.detail = code, status, detail


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def allowed_path(parts, method) -> bool:
    if parts == ['status']:
        return method == 'GET'
    if parts == ['compile']:
        return method == 'POST'
    if parts == ['runs']:
        return method in ('GET', 'POST')
    if len(parts) < 2 or parts[0] != 'runs' or not RUN_ID.fullmatch(parts[1]):
        return False
    if len(parts) == 2:
        return method == 'GET'
    if len(parts) == 3:
        if parts[2] in ('pause', 'continue', 'cancel'):
            return method == 'POST'
        return parts[2] in ('decisions', 'replay', 'export') and method == 'GET'
    return len(parts) == 4 and parts[2] == 'candidates' and CANDIDATE_ID.fullmatch(parts[3]) is not None and method == 'GET'


# --- configuration (server-owned) -----------------------------------------------

def validate_config(config) -> list[str]:
    """Return the exact problems with a runtime configuration mapping (empty when usable)."""
    problems = []
    if not isinstance(config, dict):
        return ['configuration must be a mapping']
    if config.get('schema') != CONFIG_SCHEMA:
        problems.append(f'schema must be {CONFIG_SCHEMA}')
    executable = config.get('python_executable')
    if not isinstance(executable, str) or not executable.strip():
        problems.append('python_executable: path of the configured CPython 3.11.7 interpreter is required')
    elif not Path(executable).is_file():
        problems.append('python_executable: the configured interpreter does not exist on this runtime')
    factory = config.get('adapter_factory')
    if not isinstance(factory, str) or not re.fullmatch(_CALLABLE, factory):
        problems.append('adapter_factory: module:callable of the HARP catalogue/evaluator/model adapter factory is required')
    preparation = config.get('static_preparation')
    if not isinstance(preparation, str) or not re.fullmatch(_CALLABLE, preparation):
        problems.append('static_preparation: module:callable of the numerical STATIC preparation (canonical physical spec, field '
                        'protocol and lowered start mask key for a draft) is required')
    model = config.get('model')
    if not isinstance(model, dict):
        problems.append('model: local model provider configuration mapping is required')
    else:
        for key in MODEL_REQUIRED:
            if model.get(key) in (None, ''):
                problems.append(f'model.{key}: required')
        if isinstance(model.get('model_name'), str) and len(model['model_name']) > 128:
            problems.append('model.model_name: at most 128 characters')
    numerics = config.get('numerics')
    if not isinstance(numerics, dict):
        problems.append('numerics: HARP execution configuration mapping (device, precision, mesh_level, duration_ns) is required')
    else:
        for key in ('device', 'precision'):
            if not isinstance(numerics.get(key), str) or not numerics[key]:
                problems.append(f'numerics.{key}: required text')
        # Which mesh levels exist, and which are static-only, is the numerical lane's canonical knowledge: the static
        # preparation admits or refuses the configured level. This module keeps no level list of its own.
        if type(numerics.get('mesh_level')) is not int or not 0 <= numerics['mesh_level'] <= 64:
            problems.append('numerics.mesh_level: nonnegative integer required (admitted by the numerical preparation)')
        duration = numerics.get('duration_ns')
        if type(duration) not in (int, float) or isinstance(duration, bool) or not 1 <= duration <= 1000:
            problems.append('numerics.duration_ns: number 1..1000 required')
    policy = config.get('policy')
    if not isinstance(policy, dict) or set(policy) != set(POLICY_FIELDS):
        problems.append('policy: exactly ' + ', '.join(POLICY_FIELDS) + ' required (the frozen search policy; no default is assumed)')
    else:
        improvement = policy['min_improvement_db']
        if type(improvement) not in (int, float) or isinstance(improvement, bool) or not 0 < improvement <= 100:
            problems.append('policy.min_improvement_db: number in (0, 100] required')
        if type(policy['model_timeout_seconds']) is not int or not 1 <= policy['model_timeout_seconds'] <= 600:
            problems.append('policy.model_timeout_seconds: integer 1..600 required')
    if factory == PRODUCT_ADAPTER_FACTORY:
        # Production composition: an explicit GPU preflight for the model and explicit host/device ceilings for the
        # numerical workers are required. Missing ceilings refuse search admission; nothing is assumed.
        preflight = model.get('preflight') if isinstance(model, dict) else None
        if not isinstance(preflight, dict) or set(preflight) != set(PREFLIGHT_FIELDS) or any(type(preflight[key]) not in (int, float) or isinstance(preflight[key], bool) or preflight[key] < 0 for key in PREFLIGHT_FIELDS):
            problems.append('model.preflight: explicit GPU preflight thresholds ' + ', '.join(PREFLIGHT_FIELDS) + ' are required for the product adapter factory')
        ceilings = numerics.get('resource_limits') if isinstance(numerics, dict) else None
        if not isinstance(ceilings, dict) or set(ceilings) != set(RESOURCE_LIMIT_FIELDS) or any(type(value) is not int or value < 1 for value in ceilings.values()):
            problems.append('numerics.resource_limits: exactly ' + ' and '.join(RESOURCE_LIMIT_FIELDS) + ' (positive integers) are required for the product adapter factory; no other key is a resource ceiling')
        if not isinstance(numerics, dict) or not isinstance(numerics.get('adapter_module'), str) or not numerics.get('adapter_module'):
            problems.append('numerics.adapter_module: required for the product adapter factory')
    limits = config.get('limits')
    if not isinstance(limits, dict) or set(limits) != set(LIMIT_FIELDS):
        problems.append('limits: exactly ' + ', '.join(LIMIT_FIELDS) + ' required')
    else:
        bad = False
        for key in LIMIT_FIELDS:
            low, high = LIMIT_BOUNDS[key]
            if type(limits[key]) is not int or not low <= limits[key] <= high:
                problems.append(f'limits.{key}: integer {low}..{high} required')
                bad = True
        if not bad:
            if limits['verification_evaluations'] >= limits['max_evaluations']:
                problems.append('limits.verification_evaluations must leave at least one discovery evaluation')
            if limits['evaluation_timeout_seconds'] + limits['verification_reserve_seconds'] > limits['max_wall_seconds']:
                problems.append('limits.max_wall_seconds must cover one evaluation timeout plus the verification reserve')
    for field, reference in (('adapter_factory', factory), ('static_preparation', preparation),
                             ('numerics.adapter_module', numerics.get('adapter_module') if isinstance(numerics, dict) else None)):
        module_name = reference.partition(':')[0] if isinstance(reference, str) else None
        if retired_solver_module(module_name):
            problems.append(f'{field}: {module_name}; {RUST_DISCOVERY_OWNER}')
    unknown = sorted(set(config) - {'schema', 'python_executable', 'adapter_factory', 'static_preparation', 'model', 'numerics', 'policy', 'limits'})
    if unknown:
        problems.append('unknown configuration fields: ' + ', '.join(unknown))
    return problems


def load_config(path) -> dict:
    """``{'configured': bool, 'path': str, 'config': dict | None, 'problems': [text]}``; never raises."""
    path = Path(path)
    if not path.is_file():
        return {'configured': False, 'path': str(path), 'config': None,
                'problems': [f'runtime configuration file is missing: {path.name} (set METACLAW_HARP_DISCOVERY_CONFIG or create it)']}
    try:
        config = read_yaml(path, max_bytes=MAX_CONFIG_BYTES)
    except (YamlError, ValueError, OSError) as exc:
        return {'configured': False, 'path': str(path), 'config': None, 'problems': [f'runtime configuration is unreadable: {exc}']}
    problems = validate_config(config)
    return {'configured': not problems, 'path': str(path), 'config': config if not problems else None, 'problems': problems}


# --- draft and command admission ------------------------------------------------

def material_law_statement(law: dict) -> dict:
    if law['kind'] == 'lossless':
        correspondence = 'Lossless dielectrics: the contract tanδ 0.02 of FR4 and PLA is not represented at any frequency.'
    else:
        correspondence = (f'Static conductivity σ = 2π·f₀·ε₀·εr·tanδ fixed at f₀ = {law["anchor_hz"] / 1e9:g} GHz: '
                          'equal to the contract loss tangent only at that anchor; the contract loss grows with frequency and this static σ does not.')
    return {'declared': deepcopy(law), 'copper': 'ideal_pec', 'contract_loss': deepcopy(CONTRACT_MATERIALS),
            'correspondence': correspondence, 'hidden_conversion': False}


def admit_draft(preset_id, draft) -> dict:
    """Exact block list or the admitted design tiles; the draft itself is never changed."""
    blocks, notes = [], []
    if preset_id == PRESET_METARAYBAN:
        return {'ok': False, 'notes': notes, 'blocks': [{'code': 'PRESET_UNSUPPORTED', 'message':
                'No HARP catalogue/evaluator adapter exists for the planar MetaRayBan preset; the bounded discovery route cannot '
                'start for it. The draft is unchanged.'}]}
    if preset_id != PRESET_METAMATERIAL:
        return {'ok': False, 'notes': notes, 'blocks': [{'code': 'PRESET_UNSUPPORTED', 'message':
                f'Preset {preset_id!r} has no HARP discovery adapter; only {PRESET_METAMATERIAL} is admitted.'}]}
    if not isinstance(draft, dict):
        return {'ok': False, 'notes': notes, 'blocks': [{'code': 'DRAFT_REQUIRED', 'message':
                'The Model & placement draft (metaclaw.surface3d-draft/4) is required.'}]}
    if draft.get('schema') != DRAFT_SCHEMA:
        blocks.append({'code': 'DRAFT_SCHEMA', 'message': f'Draft schema must be {DRAFT_SCHEMA}.'})
    support = draft.get('support')
    if support != SUPPORT:
        shown = support if isinstance(support, dict) else 'missing'
        blocks.append({'code': 'SUPPORT_UNSUPPORTED', 'message': f'The HARP cube scene is the {SUPPORT["wall_thickness_mm"]} mm hollow PLA shell; '
                                                                 f'the draft support {shown!r} has no HARP scene. Change the draft support in Model & '
                                                                 'placement to use this route. Nothing is converted.'})
    feed = draft.get('feed_profile')
    if feed != FEED_PROFILE:
        blocks.append({'code': 'FEED_UNSUPPORTED', 'message': f'The HARP cube scene uses the {FEED_PROFILE} 1 mm copper-strip feed; the draft '
                                                              f'feed {feed!r} has no HARP scene. Nothing is converted.'})
    tiles = draft.get('tile_ids')
    design, removed = [], []
    if not isinstance(tiles, list) or len(tiles) > 512:
        blocks.append({'code': 'TILE_INVALID', 'message': 'Draft tile_ids must be a list of at most 512 face:u:v identifiers.'})
    else:
        seen = set()
        for tile in tiles:
            if not isinstance(tile, str) or not TILE_ID.fullmatch(tile):
                blocks.append({'code': 'TILE_INVALID', 'message': f'Tile {tile!r} is not a (top|front|back|left|right):u:v identifier with u,v in 0..9.'})
                continue
            if tile in seen:
                blocks.append({'code': 'TILE_INVALID', 'message': f'Tile {tile} is listed twice.'})
                continue
            seen.add(tile)
            if tile in ABSENT_FEED_TILE_IDS:
                blocks.append({'code': 'COPPER_ON_ABSENT_FEED_TILE', 'message': f'Tile {tile} does not exist in the HARP cube scene (feed gap '
                                                                                'row front:3:0..front:6:0); remove that copper from the draft.'})
            elif tile in FIXED_SIGNAL_TILE_IDS:
                removed.append(tile)
            else:
                design.append(tile)
        if removed:
            notes.append('Fixed signal pad tiles ' + ', '.join(sorted(removed)) + ' are always present in the HARP scene and are not design '
                         'tiles; they are shown with the antenna but not listed as editable copper. No copper was changed.')
    if blocks:
        return {'ok': False, 'blocks': blocks, 'notes': notes}
    return {'ok': True, 'blocks': [], 'notes': notes, 'design_tile_ids': sorted(design), 'removed_fixed_tiles': sorted(removed)}


def admit_targets(targets):
    """Client targets are optional and, for this first native workflow, fixed by the numerical scene and observer."""
    if targets is None:
        return None
    if not isinstance(targets, list) or not 1 <= len(targets) <= 8:
        raise DiscoveryError('TARGETS_UNSUPPORTED', 'Between one and eight sampled S11 targets are required.')
    admitted = []
    for index, target in enumerate(targets):
        if not isinstance(target, dict) or set(target) - {'id', 'frequency_hz', 'threshold_db'} or not {'frequency_hz', 'threshold_db'} <= set(target):
            raise DiscoveryError('TARGETS_UNSUPPORTED', f'targets[{index}] must contain frequency_hz and threshold_db (id optional).')
        frequency, threshold = target['frequency_hz'], target['threshold_db']
        if type(frequency) is not int or type(threshold) not in (int, float):
            raise DiscoveryError('TARGETS_UNSUPPORTED', f'targets[{index}] needs an integer frequency_hz and a numeric threshold_db.')
        admitted.append({'frequency_hz': frequency, 'threshold_db': float(threshold)})
    if admitted != SUPPORTED_TARGETS:
        raise DiscoveryError('TARGETS_UNSUPPORTED', 'The HARP cube scene and its fixed field observer implement exactly the sampled targets '
                             '2.45, 5.5 and 6.5 GHz at -10 dB. Other target frequencies or thresholds are not supported by the '
                             'numerical builder yet and are not substituted.')
    return admitted


def admit_material_law(law) -> dict:
    if not isinstance(law, dict) or law.get('kind') not in ('lossless', 'conductivity_anchor'):
        raise DiscoveryError('MATERIAL_LAW_REQUIRED', 'Declare the dielectric law explicitly: {kind: lossless} or '
                                                     '{kind: conductivity_anchor, anchor_hz: f}. The website contract’s constant loss '
                                                     'tangent has no exact time-domain equivalent and is never converted silently.')
    if law['kind'] == 'lossless':
        if set(law) != {'kind'}:
            raise DiscoveryError('MATERIAL_LAW_REQUIRED', 'The lossless law takes no other keys.')
        return {'kind': 'lossless'}
    if set(law) != {'kind', 'anchor_hz'} or type(law['anchor_hz']) is not int \
            or not SWEEP['start_hz'] <= law['anchor_hz'] <= SWEEP['start_hz'] + SWEEP['step_hz'] * (SWEEP['count'] - 1):
        raise DiscoveryError('MATERIAL_LAW_REQUIRED', 'conductivity_anchor requires exactly an integer anchor_hz inside the 1–7 GHz sweep.')
    return {'kind': 'conductivity_anchor', 'anchor_hz': law['anchor_hz']}


def admit_allowance(allowance, limits: dict, arm: str) -> dict:
    if not isinstance(allowance, dict) or set(allowance) != set(ALLOWANCE_FIELDS):
        raise DiscoveryError('ALLOWANCE_OUT_OF_BOUNDS', 'allowance must contain exactly evaluations, wall_seconds and model_calls.')
    floors = {'evaluations': 2 + limits['verification_evaluations'],
              'wall_seconds': limits['evaluation_timeout_seconds'] + limits['verification_reserve_seconds'],
              'model_calls': 1 if arm == 'model' else 0}
    caps = {'evaluations': limits['max_evaluations'], 'wall_seconds': limits['max_wall_seconds'], 'model_calls': limits['max_model_calls']}
    admitted = {}
    for key in ALLOWANCE_FIELDS:
        value = allowance[key]
        if type(value) is not int or not floors[key] <= value <= caps[key]:
            raise DiscoveryError('ALLOWANCE_OUT_OF_BOUNDS', f'allowance.{key} must be an integer from {floors[key]} to {caps[key]} on this '
                                                            'runtime (the allowance covers model warm-up, repairs and the native verification reserve).')
        admitted[key] = value
    if arm == 'control' and admitted['model_calls'] != 0:
        raise DiscoveryError('ALLOWANCE_OUT_OF_BOUNDS', 'The control arm carries no model calls; set allowance.model_calls to 0.')
    return admitted


def admit_search(search, limits: dict) -> dict:
    admitted = dict(SEARCH_DEFAULTS)
    search = {} if search is None else search
    if not isinstance(search, dict) or set(search) - set(SEARCH_FIELDS):
        raise DiscoveryError('SEARCH_INVALID', 'search accepts only ' + ', '.join(SEARCH_FIELDS) + '.')
    for key, (low, high) in SEARCH_FIELDS.items():
        if key in search:
            if type(search[key]) is not int or not low <= search[key] <= high:
                raise DiscoveryError('SEARCH_INVALID', f'search.{key} must be an integer from {low} to {high}.')
            admitted[key] = search[key]
    if admitted['max_rounds'] > limits['max_rounds']:
        raise DiscoveryError('SEARCH_INVALID', f'search.max_rounds exceeds this runtime’s limit of {limits["max_rounds"]}.')
    return admitted


def admit_request(command, config: dict) -> dict:
    """Typed desktop command checked before any numerical preparation is asked."""
    if not isinstance(command, dict):
        raise DiscoveryError('COMMAND_INVALID', 'A command mapping is required.')
    unknown = sorted(set(command) - set(COMMAND_FIELDS))
    if unknown:
        raise DiscoveryError('COMMAND_INVALID', 'Unknown command fields: ' + ', '.join(unknown) + '. Free text belongs in goal_text; '
                                                'the model, interpreter, solver and paths are server-owned.')
    arm = command.get('arm', 'model')
    if arm not in ('model', 'control'):
        raise DiscoveryError('COMMAND_INVALID', 'arm must be model or control.')
    goal = command.get('goal_text')
    if goal is not None and (not isinstance(goal, str) or len(goal) > 2000):
        raise DiscoveryError('COMMAND_INVALID', 'goal_text must be text of at most 2000 characters.')
    if isinstance(goal, str) and not goal.strip():
        goal = None
    reviewed = command.get('reviewed')
    if reviewed is not None and (not isinstance(reviewed, dict) or set(reviewed) != {'start_mask_key', 'legal_edit_api_version'}
                                 or any(not isinstance(v, str) or not 1 <= len(v) <= 256 for v in reviewed.values())):
        raise DiscoveryError('COMMAND_INVALID', 'reviewed must contain exactly start_mask_key and legal_edit_api_version from the compile preview.')
    draft = admit_draft(command.get('preset_id'), command.get('draft'))
    if not draft['ok']:
        raise DiscoveryError(draft['blocks'][0]['code'], draft['blocks'][0]['message'], detail={'blocks': draft['blocks']})
    targets = admit_targets(command.get('targets'))
    law = admit_material_law(command.get('material_law'))
    limits = config['limits']
    allowance = admit_allowance(command.get('allowance'), limits, arm)
    search = admit_search(command.get('search'), limits)
    source = command['draft']
    revision = source.get('revision')
    return {'arm': arm, 'goal_text': goal, 'targets': targets, 'material_law': law, 'allowance': allowance, 'search': search,
            'reviewed': deepcopy(reviewed), 'design_tile_ids': draft['design_tile_ids'], 'removed_fixed_tiles': draft['removed_fixed_tiles'],
            'notes': draft['notes'],
            'draft': {'schema': DRAFT_SCHEMA, 'name': str(source.get('name', ''))[:200],
                      'revision': revision if type(revision) is int and revision >= 0 else None,
                      'tile_ids': sorted(source['tile_ids']), 'support': deepcopy(SUPPORT), 'feed_profile': FEED_PROFILE}}


def admit_preparation(fragment, request: dict) -> dict:
    """Bind the numerical preparation's answer to the submitted draft; nothing in it is rewritten."""
    def fail(message):
        raise DiscoveryError('PREPARATION_INVALID', 'The numerical static preparation returned an unusable answer: ' + message, status=503)
    if not isinstance(fragment, dict) or set(FRAGMENT_FIELDS) - set(fragment):
        fail('expected ' + ', '.join(FRAGMENT_FIELDS))
    physical, start, field = fragment['physical_numerical_spec'], fragment['start_candidate'], fragment['field_evidence']
    if not isinstance(physical, dict) or not physical:
        fail('physical_numerical_spec must be a nonempty mapping')
    static = fragment.get('static') if isinstance(fragment.get('static'), dict) else {}
    if physical.get('mesh_static_only') is True or static.get('mesh_static_only') is True or static.get('static_only') is True:
        raise DiscoveryError('MESH_STATIC_ONLY', 'The configured mesh level is admitted by the numerical lane for static preparation only; '
                                                 'no native discovery can run on it. The coordinator must configure a native mesh level.', status=503)
    if fragment['solver_route'] != HARP_ROUTE:
        fail(f'solver_route must be {HARP_ROUTE}; no other engine is admitted')
    if not isinstance(fragment['legal_edit_api_version'], str) or not 1 <= len(fragment['legal_edit_api_version']) <= 64:
        fail('legal_edit_api_version must be bounded text')
    if (not isinstance(start, dict) or set(start) != {'candidate_id', 'mask_key', 'payload'} or not isinstance(start['mask_key'], str)
            or not 1 <= len(start['mask_key']) <= 256 or not isinstance(start['candidate_id'], str)
            or not CANDIDATE_ID.fullmatch(start['candidate_id']) or not isinstance(start['payload'], dict)
            or not isinstance(start['payload'].get('conductor_ids'), list)):
        fail('start_candidate must be {candidate_id, mask_key, payload: {conductor_ids}}')
    if sorted(start['payload']['conductor_ids']) != request['design_tile_ids']:
        fail('the prepared start candidate does not carry exactly the submitted design tiles')
    if (not isinstance(field, dict) or not isinstance(field.get('region_ids'), list) or not 1 <= len(field['region_ids']) <= 64
            or not isinstance(field.get('normalization'), str)):
        fail('field_evidence must declare region_ids and normalization')
    targets = fragment['targets']
    if not isinstance(targets, list) or any(not isinstance(t, dict) or set(t) != {'id', 'frequency_hz', 'threshold_db'} for t in targets):
        fail('targets must be a list of {id, frequency_hz, threshold_db}')
    prepared = [{'frequency_hz': t['frequency_hz'], 'threshold_db': float(t['threshold_db'])} for t in targets]
    if request['targets'] is not None and prepared != request['targets']:
        raise DiscoveryError('TARGETS_UNSUPPORTED', 'The numerical preparation implements different sampled targets than requested; '
                                                    'nothing is substituted.')
    reviewed = request['reviewed']
    if reviewed is not None and (reviewed['start_mask_key'] != start['mask_key']
                                 or reviewed['legal_edit_api_version'] != fragment['legal_edit_api_version']):
        raise DiscoveryError('REVIEW_BINDING_CHANGED', 'The draft or the numerical preparation changed since this command was reviewed '
                                                       '(start mask or legal-edit version differs). Review the command again.', status=409)
    return fragment


def core_command(request: dict, fragment: dict, config: dict) -> dict:
    limits, allowance, search = config['limits'], request['allowance'], request['search']
    field = fragment['field_evidence']
    targets = [{'id': t['id'], 'frequency_hz': t['frequency_hz'], 'threshold_db': float(t['threshold_db'])} for t in fragment['targets']]
    command = {
        'preset_id': PRESET_METAMATERIAL, 'preset_contract_id': PRESET_CONTRACT_ID, 'targets': targets,
        'sample_tolerance_hz': 0, 'min_improvement_db': config['policy']['min_improvement_db'], 'start_candidate': deepcopy(fragment['start_candidate']),
        'legal_edit_api_version': fragment['legal_edit_api_version'],
        'physical_numerical_spec': deepcopy(fragment['physical_numerical_spec']), 'solver_route': fragment['solver_route'],
        'budget': {'max_evaluations': allowance['evaluations'], 'max_model_calls': allowance['model_calls'],
                   'max_wall_seconds': allowance['wall_seconds'], 'evaluation_timeout_seconds': limits['evaluation_timeout_seconds'],
                   'verification_timeout_seconds': limits['verification_timeout_seconds'],
                   'verification_reserve_seconds': limits['verification_reserve_seconds'],
                   'verification_evaluations': limits['verification_evaluations']},
        'search': {'beam_width': search['beam_width'], 'max_rounds': search['max_rounds'],
                   'max_experiments_per_parent': MAX_EXPERIMENTS_PER_PARENT, 'max_prompt_experiments': search['max_prompt_experiments']},
        'stopping': {'stagnant_rounds': search['stagnant_rounds'], 'stop_when_targets_met': True},
        'field_evidence': {'schema': FIELD_EVIDENCE_SCHEMA, 'region_ids': list(field['region_ids']),
                           'frequencies_hz': [t['frequency_hz'] for t in targets], 'normalization': field['normalization'],
                           'levels': ['En_db', 'Ht_db', 'Et_db'], 'required_for_field_informed': True},
        'goal_text': request['goal_text'],
    }
    if request['arm'] == 'model':
        command['model'] = {'name': config['model']['model_name'], 'digest': None, 'timeout_seconds': config['policy']['model_timeout_seconds']}
    return command


def compile_spec(request: dict, fragment: dict, config: dict, run_id: str) -> dict:
    result = compile_command(core_command(request, fragment, config), run_id=run_id, arm=request['arm'])
    if result['status'] != 'compiled':
        raise DiscoveryError('SPEC_NOT_COMPILED', 'The core refused the composed command: '
                             + '; '.join([m['field'] + ' (' + m['requirement'] + ')' for m in result.get('missing', [])]
                                         + list(result.get('errors', []))), detail=result)
    return result['spec']


def normalized_command(request: dict, fragment: dict) -> dict:
    return {'preset_id': PRESET_METAMATERIAL, 'arm': request['arm'], 'goal_text': request['goal_text'], 'draft': deepcopy(request['draft']),
            'targets': [{'id': t['id'], 'frequency_hz': t['frequency_hz'], 'threshold_db': float(t['threshold_db'])} for t in fragment['targets']],
            'material_law': deepcopy(request['material_law']), 'allowance': deepcopy(request['allowance']), 'search': deepcopy(request['search'])}


def start_view(request: dict, fragment: dict) -> dict:
    start = fragment['start_candidate']
    return {'candidate_id': start['candidate_id'], 'mask_key': start['mask_key'], 'conductor_ids': sorted(start['payload']['conductor_ids']),
            'removed_fixed_tiles': list(request['removed_fixed_tiles'])}


def spec_identity(spec: dict) -> dict:
    field = spec.get('field_evidence')
    model = spec['model']
    return {'run_id': spec['run_id'], 'schema': spec['schema'], 'arm': spec['arm'], 'created_at': spec['created_at'],
            'model': None if model is None else {'name': model['name'], 'context_tokens': model['context_tokens'],
                                                 'output_tokens': model['output_tokens'], 'repair_attempts': model['repair_attempts'],
                                                 'unavailable_policy': model['unavailable_policy'],
                                                 'timeout_seconds': model['timeout_seconds'], 'master_seed': model['master_seed']},
            'objective': deepcopy(spec['objective']), 'budget': deepcopy(spec['budget']), 'search': deepcopy(spec['search']),
            'stopping': deepcopy(spec['stopping']), 'legal_edit_api_version': spec['legal_edit_api_version'],
            'solver': deepcopy(spec['solver']), 'preset_contract_id': spec['command']['preset_contract_id'],
            'start_mask_key': spec['start_candidate']['mask_key'],
            'template': {'name': spec['template']['name'], 'version': spec['template']['version'], 'frozen_at': spec['template']['frozen_at']},
            'field_evidence': None if field is None else {'region_ids': list(field['region_ids']), 'normalization': field['normalization'],
                                                           'frequencies_hz': list(field['frequencies_hz']),
                                                           'required_for_field_informed': field['required_for_field_informed']},
            'physical_numerical_spec': deepcopy(spec['physical_numerical_spec'])}


# --- run storage ------------------------------------------------------------------

def _record_row(value, run_id) -> dict:
    if (not isinstance(value, dict) or value.get('schema') != RECORD_SCHEMA or value.get('id') != run_id
            or type(value.get('revision')) is not int or not isinstance(value.get('created_at'), str)
            or not isinstance(value.get('command'), dict) or not isinstance(value.get('sessions'), list)
            or type(value.get('retired')) is not bool):
        raise ValueError('Invalid HARP discovery run record')
    return value


def _catalog_page(query):
    query = {} if query is None else query
    if not isinstance(query, dict) or set(query) - {'limit', 'before'}:
        raise DiscoveryError('CATALOG_QUERY', 'Invalid retained-run catalog query', status=400)
    limit = query.get('limit', 20)
    if isinstance(limit, str) and re.fullmatch('[0-9]{1,2}', limit):
        limit = int(limit)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise DiscoveryError('CATALOG_QUERY', 'Retained-run limit must be between 1 and 50', status=400)
    before = query.get('before')
    if before is not None and (not isinstance(before, str) or not RUN_ID.fullmatch(before)):
        raise DiscoveryError('CATALOG_QUERY', 'Invalid retained-run catalog cursor', status=400)
    return limit, before


def _tail(path: Path, limit: int = MAX_LOG_TAIL) -> str:
    try:
        if not path.is_file() or path.is_symlink():
            return ''
        with path.open('rb') as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - limit))
            return stream.read().decode('utf-8', errors='replace')[-limit:]
    except OSError:
        return ''


class HarpDiscoveryRuntime:
    """Service owner: one directory per run under ``root``; children started by ``launcher``/``preparer``."""

    def __init__(self, root, *, config_path, launcher=None, preparer=None, python_root=None, clock=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_path = Path(config_path)
        python_root = python_root or default_python_root()
        self.launcher = launcher if launcher is not None else SubprocessLauncher(python_root)
        self.preparer = preparer if preparer is not None else SubprocessPreparer(python_root)
        self.clock = clock or stamp
        self.lock = threading.RLock()
        self.sessions: dict[str, object] = {}

    # --- configuration and status -----------------------------------------------
    def configuration(self) -> dict:
        return load_config(self.config_path)

    def _require_config(self) -> dict:
        report = self.configuration()
        if not report['configured']:
            raise DiscoveryError('RUNTIME_NOT_CONFIGURED', 'The HARP discovery runtime is not configured on this computer: '
                                 + ' | '.join(report['problems']), status=503, detail={'problems': report['problems']})
        return report['config']

    def _evidence_counts(self) -> dict:
        runs, completed, engines = 0, 0, set()
        for run_id in self._run_ids():
            runs += 1
            try:
                found = self._inspect(run_id)
            except DiscoveryError:
                continue
            if found is None:
                continue
            state = found[2]
            if state['counters']['evaluations_completed']:
                completed += 1
                engine = ((state.get('adapters') or {}).get('evaluator') or {}).get('engine')
                if isinstance(engine, str):
                    engines.add(engine[:128])
        return {'runs_retained': runs, 'runs_with_completed_evaluations': completed, 'evaluator_engines': sorted(engines)}

    def _preset_capabilities(self, report: dict) -> dict:
        evidence = self._evidence_counts()
        if report['configured']:
            statement = ('Bounded HARP copper search is configured on this runtime. '
                         + (f'{evidence["runs_with_completed_evaluations"]} retained run(s) hold completed evaluations (evaluator: '
                            + ', '.join(evidence['evaluator_engines']) + ').' if evidence['runs_with_completed_evaluations']
                            else 'No retained run holds a completed evaluation yet, so native execution is not demonstrated here.'))
        else:
            statement = 'Bounded HARP copper search cannot start on this runtime until the configuration problems are resolved.'
        return {
            PRESET_METAMATERIAL: {
                'capability': 'bounded_copper_search', 'route': HARP_ROUTE, 'status': 'configured' if report['configured'] else 'blocked',
                'blocks': list(report['problems']), 'support': deepcopy(SUPPORT), 'feed_profile': FEED_PROFILE,
                'targets': deepcopy(SUPPORTED_TARGETS), 'evidence': evidence, 'statement': statement},
            PRESET_METARAYBAN: {
                'capability': 'pending_adapter', 'route': HARP_ROUTE, 'status': 'blocked',
                'blocks': ['No HARP catalogue/evaluator adapter exists for the planar MetaRayBan preset; the bounded discovery route '
                           'cannot start for it. Its draft and earlier results are unchanged.'],
                'statement': 'MetaRayBan: pending adapter. Nothing is simulated or substituted.'},
        }

    def status(self) -> dict:
        report = self.configuration()
        config = report['config'] or {}
        catalog = self.catalog({'limit': 32})
        anchor = {'kind': 'conductivity_anchor', 'anchor_hz': 2_450_000_000}
        return {'schema': STATUS_SCHEMA, 'route': HARP_ROUTE, 'configured': report['configured'], 'problems': report['problems'],
                'presets': self._preset_capabilities(report), 'limits': deepcopy(config.get('limits')), 'policy': deepcopy(config.get('policy')),
                'model': None if not config else {'configured_name': config['model']['model_name'], 'provider': 'local_resident_worker',
                                                  'expected_parameter_count': config['model']['expected_parameter_count'],
                                                  'substitution': 'none: no larger model and no other engine is ever used'},
                'numerics': None if not config else {key: config['numerics'].get(key) for key in
                                                     ('device', 'precision', 'mesh_level', 'duration_ns', 'exterior_extra_cells', 'dt_scale')},
                'native_confirmed': None if not config else config['numerics'].get('confirm_native') is True,
                'defaults': {'targets': deepcopy(SUPPORTED_TARGETS), 'material_law': anchor, 'search': dict(SEARCH_DEFAULTS)},
                'material_law_options': [material_law_statement(anchor), material_law_statement({'kind': 'lossless'})],
                'evidence_boundary': list(EVIDENCE_BOUNDARY), 'runs': catalog['runs'], 'next_cursor': catalog['next_cursor'],
                'active_run_id': catalog['active_run_id'], 'latest_run_id': catalog['latest_run_id']}

    # --- static preparation and compile ------------------------------------------------
    def _prepare(self, request: dict, config: dict) -> dict:
        body = {'loss_model': deepcopy(request['material_law']), 'initial_tile_ids': list(request['design_tile_ids'])}
        if request['targets'] is not None:
            body['target_frequencies_hz'] = [t['frequency_hz'] for t in request['targets']]
        with tempfile.TemporaryDirectory(prefix='harp-prepare-', dir=self.root) as scratch:
            request_path, output_path = Path(scratch) / 'request.yaml', Path(scratch) / 'fragment.yaml'
            write_yaml(request_path, body)
            try:
                self.preparer(python_executable=config['python_executable'], config_path=self.config_path,
                              request_path=request_path, output_path=output_path)
                fragment = read_yaml(output_path, max_bytes=MAX_FRAGMENT_BYTES)
            except PreparationFailed as exc:
                raise DiscoveryError('PREPARATION_FAILED', str(exc), status=422)
            except (YamlError, OSError, ValueError) as exc:
                raise DiscoveryError('PREPARATION_INVALID', f'The numerical static preparation wrote no usable answer: {exc}', status=503)
        return admit_preparation(fragment, request)

    def _compose(self, body, config: dict, run_id: str):
        request = admit_request(body, config)
        fragment = self._prepare(request, config)
        return request, fragment, compile_spec(request, fragment, config, run_id)

    def compile(self, body) -> dict:
        config = self._require_config()
        try:
            request, fragment, spec = self._compose(body, config, 'hd-preview')
        except DiscoveryError as exc:
            if exc.code in ('COMMAND_INVALID', 'REVIEW_BINDING_CHANGED') or exc.status == 503:
                raise
            return {'schema': COMPILE_SCHEMA, 'status': 'blocked', 'code': exc.code, 'message': str(exc),
                    'blocks': (exc.detail or {}).get('blocks') if isinstance(exc.detail, dict) and exc.detail.get('blocks')
                    else [{'code': exc.code, 'message': str(exc)}]}
        static = fragment.get('static') if isinstance(fragment.get('static'), dict) else None
        return {'schema': COMPILE_SCHEMA, 'status': 'compiled', 'command': normalized_command(request, fragment),
                'start_candidate': start_view(request, fragment), 'notes': request['notes'],
                'material_law': material_law_statement(request['material_law']), 'spec_identity': spec_identity(spec),
                'allowance': deepcopy(request['allowance']),
                'reviewed': {'start_mask_key': fragment['start_candidate']['mask_key'], 'legal_edit_api_version': fragment['legal_edit_api_version']},
                'static_preparation': static, 'evidence_boundary': list(EVIDENCE_BOUNDARY)}

    # --- runs -----------------------------------------------------------------------
    def _run_ids(self) -> list[str]:
        ids = []
        try:
            for entry in self.root.iterdir():
                if entry.is_dir() and not entry.is_symlink() and RUN_ID.fullmatch(entry.name) and (entry / 'run.yaml').is_file():
                    ids.append(entry.name)
        except OSError:
            return []
        return sorted(ids)[:MAX_RUNS]

    def _run_root(self, run_id: str) -> Path:
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise KeyError('Unknown HARP discovery run')
        root = self.root / run_id
        if root.resolve().parent != self.root or root.is_symlink():
            raise KeyError('Unknown HARP discovery run')
        return root

    def _read_record(self, run_id: str) -> dict:
        path = self._run_root(run_id) / 'run.yaml'
        if not path.is_file():
            raise KeyError('Unknown HARP discovery run')
        return _record_row(read_yaml(path, max_bytes=MAX_RECORD_BYTES), run_id)

    def _write_record(self, record: dict, *, create=False) -> dict:
        record = deepcopy(record)
        record['revision'] = record['revision'] + (0 if create else 1)
        record['updated_at'] = self.clock()
        write_yaml(self._run_root(record['id']) / 'run.yaml', _record_row(record, record['id']), overwrite=not create)
        return record

    def _inspect(self, run_id: str):
        """``(journal, spec, state)`` or ``None`` before the first session created the journal.

        A concurrent writer can make one read look inconsistent (checkpoint and entry count are
        read in separate statements); such a read is retried briefly and reported as busy (503)
        while a session is alive, never as corruption.
        """
        root = self._run_root(run_id)
        if not (root / 'campaign.sqlite3').is_file():
            return None
        last = None
        for _ in range(JOURNAL_READ_ATTEMPTS):
            try:
                return inspect_run(root)
            except FileNotFoundError:
                return None
            except (sqlite3.OperationalError, JournalCorrupt, ValueError) as exc:
                last = exc
                time.sleep(JOURNAL_READ_PAUSE)
        if self._session_alive(run_id) or isinstance(last, sqlite3.OperationalError):
            raise DiscoveryError('JOURNAL_BUSY', f'The campaign journal is being written; retry: {last}', status=503)
        raise DiscoveryError('JOURNAL_CORRUPT', f'The campaign journal cannot be read: {last}', status=503)

    def _core(self, run_id: str):
        found = self._inspect(run_id)
        return (None, None) if found is None else (found[1], found[2])

    def _journal(self, run_id: str):
        found = self._inspect(run_id)
        if found is None:
            raise DiscoveryError('RUN_NOT_STARTED', 'This run has no campaign journal yet.', status=404)
        return found

    def _session_alive(self, run_id: str) -> bool:
        session = self.sessions.get(run_id)
        if session is not None and session.alive():
            return True
        return session_alive(self._run_root(run_id))

    def _session_view(self, record: dict, run_id: str) -> dict:
        rows = record['sessions']
        last = rows[-1] if rows else None
        session = self.sessions.get(run_id)
        exit_code = None
        if session is not None and last is not None and last.get('number') == getattr(session, 'number', None):
            exit_code = session.poll()
        return {'number': None if last is None else last['number'], 'alive': self._session_alive(run_id),
                'exit_code': exit_code if exit_code is not None else (None if last is None else last.get('exit_code')),
                'started_at': None if last is None else last['started_at'], 'ended_at': None if last is None else last.get('ended_at'),
                'log_tail': _tail(self._run_root(run_id) / f'session-{last["number"]:03d}.log') if last else ''}

    def _note_session_end(self, record: dict, run_id: str) -> dict:
        session = self.sessions.get(run_id)
        rows = record['sessions']
        if session is None or not rows or rows[-1].get('number') != session.number or rows[-1].get('ended_at'):
            return record
        code = session.poll()
        if code is None:
            return record
        rows[-1].update(ended_at=self.clock(), exit_code=code)
        return self._write_record(record)

    def _derive_status(self, record: dict, state, alive: bool) -> tuple[str, str]:
        if state is None:
            if alive:
                return 'running', 'The first campaign session is starting; the journal has not been created yet.'
            last = record['sessions'][-1] if record['sessions'] else None
            if record['retired']:
                return 'cancelled', 'Cancelled before any campaign journal was written.'
            if last and last.get('exit_code') not in (None, 0):
                return 'failed', f'The campaign session exited with code {last["exit_code"]} before creating the journal; see the session log.'
            return 'created', 'No campaign session has written the journal yet.'
        core = state['status']
        if core == 'completed':
            return 'completed', f'Run completed: {state["outcome"]} ({state.get("stop_reason") or "no stop reason"}).'
        if core == 'needs_manual_reconciliation':
            return 'needs_manual_reconciliation', state.get('blocked_reason') or 'An in-flight native charge could not be reconciled.'
        if record['retired'] and not alive:
            return 'cancelled', 'Cancelled: the journal is retained read-only and the run will not continue.'
        if core == 'running':
            if alive:
                return ('pausing', 'Stop requested; the session pauses after the in-flight operation.') if state['stop_requested'] \
                    else ('running', f'Session {state["sessions"]} is running: phase {state["phase"]}, round {state["round_index"]}.')
            return 'interrupted', 'The campaign session ended while the run was active; continue reconciles any pending charge first.'
        if core == 'blocked':
            return 'blocked', state.get('blocked_reason') or 'Blocked by the core.'
        if core == 'failed':
            return 'failed', state.get('error') or 'The last session failed; continue reconciles any pending charge first.'
        if core == 'paused':
            if alive:
                return 'pausing', 'Pause recorded; the session is finishing its exit.'
            return 'paused', f'Paused ({state["stop_requested"] or "stop"}). Continue resumes with the retained budget.'
        if core in ('created', 'resumable'):
            return ('running', 'A session is active.') if alive else ('paused', 'Ready to continue with the retained budget.')
        return 'failed', f'Unknown core status {core!r}.'

    def _candidate_index(self, state) -> list[dict]:
        if state is None:
            return []
        rows = []
        for cid in state['candidate_order']:
            c = state['candidates'][cid]
            rows.append({'candidate_id': cid, 'parent_id': c.get('parent_id'), 'experiment_id': c.get('experiment_id'),
                         'diversity_class': c.get('diversity_class'), 'round': c.get('round'), 'status': c['status'],
                         'objective': c.get('objective'), 'all_met': c.get('all_met'), 'targets': deepcopy(c.get('targets')),
                         'field_status': c.get('field_status'), 'field_complete_hz': list(c.get('field_complete_hz') or []),
                         'mask_key': c['mask_key'], 'error': c.get('error'), 'failure_class': c.get('failure_class'),
                         'native_execution': c.get('native_execution'), 'request_id': c.get('request_id')})
        return rows

    def run(self, run_id: str) -> dict:
        with self.lock:
            record = self._read_record(run_id)
            record = self._note_session_end(record, run_id)
            spec, state = self._core(run_id)
            alive = self._session_alive(run_id)
            status, detail = self._derive_status(record, state, alive)
            counters = state['counters'] if state else None
            model = state['model'] if state else {}
            return {
                'schema': RUN_SCHEMA, 'id': run_id, 'created_at': record['created_at'], 'updated_at': record.get('updated_at'),
                'revision': record['revision'], 'core_revision': None if state is None else state['revision'],
                'preset_id': PRESET_METAMATERIAL, 'preset_contract_id': PRESET_CONTRACT_ID, 'status': status, 'status_detail': detail,
                'retired': record['retired'], 'cancel_requested_at': record.get('cancel_requested_at'),
                'session': self._session_view(record, run_id), 'command': deepcopy(record['command']),
                'material_law': deepcopy(record['material_law']), 'start_candidate': deepcopy(record['start_candidate']),
                'notes': list(record.get('notes', [])), 'spec_identity': deepcopy(record['spec_identity']),
                'allowance': deepcopy(record['command']['allowance']),
                'spent': None if state is None else {
                    'evaluations_charged': counters['evaluations_charged'], 'evaluations_completed': counters['evaluations_completed'],
                    'evaluations_failed': counters['evaluations_failed'],
                    'evaluations_admission_failed': counters.get('evaluations_admission_failed', 0),
                    'model_calls_charged': counters['model_calls_charged'], 'model_calls_completed': counters['model_calls_completed'],
                    'warm_calls': counters['warm_calls'], 'verifications_charged': counters['verifications_charged'],
                    'charged_seconds': state['charged_seconds'], 'overhead_seconds': state.get('overhead_seconds', 0.0),
                    'active_seconds': state.get('active_seconds', state['charged_seconds']), 'cost': deepcopy(state['cost'])},
                'core': None if state is None else summary(state), 'report': build_report(spec, state) if state else None,
                'candidates': self._candidate_index(state),
                'selection_counts': None if state is None else {**deepcopy(counters['selections']),
                                                               'field_informed': counters['field_informed_selections'],
                                                               'without_field_evidence': counters['selections_without_field_evidence'],
                                                               'field_use': deepcopy(counters.get('field_use') or {}),
                                                               'fallbacks': counters['fallbacks'],
                                                               'rejections': deepcopy(counters['rejections'])},
                'model_identity': {'configured_name': record['spec_identity']['model']['name'] if record['spec_identity']['model'] else None,
                                   'discovered': model.get('discovered'), 'available': model.get('available'), 'warmed': model.get('warmed'),
                                   'reported': deepcopy(model.get('identity')),
                                   'note': 'The reported identity is what the local provider returned at warm-up, sanitized by the core '
                                           '(no host path). Missing identity evidence is not proof that the configured model ran.'},
                'evidence_boundary': list(EVIDENCE_BOUNDARY),
            }

    def catalog(self, query=None) -> dict:
        limit, before = _catalog_page(query)
        with self.lock:
            rows = []
            for run_id in self._run_ids():
                try:
                    rows.append(self._read_record(run_id))
                except (KeyError, ValueError, YamlError, OSError):
                    continue
            rows.sort(key=lambda r: (r['created_at'], r['id']), reverse=True)
            offset = 0
            if before is not None:
                offset = next((i + 1 for i, r in enumerate(rows) if r['id'] == before), None)
                if offset is None:
                    raise DiscoveryError('CATALOG_QUERY', 'Retained-run cursor is unavailable; refresh the catalog', status=400)
            summaries, active = [], None
            for record in rows:
                run_id = record['id']
                try:
                    _, state = self._core(run_id)
                    alive = self._session_alive(run_id)
                except DiscoveryError:
                    state, alive = None, False
                status, _ = self._derive_status(record, state, alive)
                if status in ('running', 'pausing') and active is None:
                    active = run_id
                verification = state['verification'] if state else None
                summaries.append({'id': run_id, 'created_at': record['created_at'], 'updated_at': record.get('updated_at'), 'status': status,
                                  'arm': record['command']['arm'], 'goal_text': record['command']['goal_text'],
                                  'draft_name': record['command']['draft']['name'], 'draft_revision': record['command']['draft']['revision'],
                                  'start_tile_count': len(record['start_candidate']['conductor_ids']),
                                  'allowance': deepcopy(record['command']['allowance']),
                                  'evaluations_completed': None if state is None else state['counters']['evaluations_completed'],
                                  'outcome': None if state is None else state['outcome'],
                                  'incumbent': None if state is None else summary(state)['incumbent'],
                                  'qualified': bool(verification and not verification.get('skipped') and verification.get('passed')
                                                    and verification.get('candidate_id') == state['incumbent_id'])})
            page = summaries[offset:offset + limit]
            return {'schema': CATALOG_SCHEMA, 'runs': page, 'next_cursor': page[-1]['id'] if offset + len(page) < len(summaries) and page else None,
                    'active_run_id': active, 'latest_run_id': summaries[0]['id'] if summaries else None}

    def _assert_no_other_session(self, run_id=None):
        for other in self._run_ids():
            if other != run_id and self._session_alive(other):
                raise DiscoveryError('SESSION_ACTIVE', f'Campaign run {other} still has a live session on this runtime; pause or let it '
                                                      'finish before starting or continuing another run.', status=409)

    def _launch(self, record: dict, run_id: str, config: dict) -> dict:
        root = self._run_root(run_id)
        if self._session_alive(run_id):
            raise DiscoveryError('SESSION_ACTIVE', 'A campaign session for this run is still alive (possibly from a previous runtime process); '
                                                  'wait for it to pause or finish.', status=409)
        self._assert_no_other_session(run_id)
        number = len(record['sessions']) + 1
        record['sessions'].append({'number': number, 'started_at': self.clock(), 'ended_at': None, 'exit_code': None,
                                   'interpreter': config['python_executable'], 'adapter_factory': config['adapter_factory']})
        try:
            session = self.launcher.launch(python_executable=config['python_executable'], run_root=root, spec_path=root / 'spec.yaml',
                                           config_path=self.config_path, number=number)
        except (OSError, ValueError) as exc:
            record['sessions'][-1].update(ended_at=self.clock(), exit_code=-1, error=str(exc)[:500])
            self._write_record(record)
            raise DiscoveryError('SESSION_LAUNCH_FAILED', f'The campaign session could not be started: {exc}', status=503)
        self.sessions[run_id] = session
        return self._write_record(record)

    def start(self, body) -> dict:
        config = self._require_config()
        with self.lock:
            self._assert_no_other_session()
            run_id = f'hd-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}-{secrets.token_hex(3)}'
            root = self._run_root(run_id)
            if root.exists():
                raise DiscoveryError('RUN_ID_COLLISION', 'Retry: the generated run identifier already exists.', status=409)
            request, fragment, spec = self._compose(body, config, run_id)
            command = normalized_command(request, fragment)
            root.mkdir(parents=False)
            write_yaml(root / 'command.yaml', {'schema': 'metaclaw.harp-discovery-command/1', 'admitted': command})
            write_yaml(root / 'spec.yaml', spec, sort_keys=True)
            record = {'schema': RECORD_SCHEMA, 'id': run_id, 'revision': 0, 'created_at': self.clock(), 'updated_at': None,
                      'command': command, 'material_law': material_law_statement(request['material_law']),
                      'start_candidate': start_view(request, fragment), 'notes': request['notes'], 'spec_identity': spec_identity(spec),
                      'sessions': [], 'retired': False, 'cancel_requested_at': None}
            record = self._write_record(record, create=True)
            self._launch(record, run_id, config)
            return self.run(run_id)

    def _write_stop(self, run_id: str, reason: str) -> None:
        (self._run_root(run_id) / STOP_FILE).write_text(reason, encoding='utf-8')

    def pause(self, run_id: str) -> dict:
        with self.lock:
            record = self._read_record(run_id)
            _, state = self._core(run_id)
            if state is not None and state['status'] in ('completed', 'needs_manual_reconciliation'):
                raise DiscoveryError('RUN_IMMUTABLE', 'A completed or unreconciled run cannot be paused.', status=409)
            if record['retired']:
                raise DiscoveryError('RUN_RETIRED', 'This run was cancelled; it cannot be paused or continued.', status=409)
            self._write_stop(run_id, 'pause')
            return self.run(run_id)

    def continue_(self, run_id: str) -> dict:
        config = self._require_config()
        with self.lock:
            record = self._note_session_end(self._read_record(run_id), run_id)
            if record['retired']:
                raise DiscoveryError('RUN_RETIRED', 'This run was cancelled; its journal is retained read-only and it will not continue.', status=409)
            _, state = self._core(run_id)
            if state is not None and state['status'] == 'completed':
                raise DiscoveryError('RUN_IMMUTABLE', 'This run completed; completed runs are immutable.', status=409)
            if state is not None and state['status'] == 'needs_manual_reconciliation':
                raise DiscoveryError('RUN_NEEDS_RECONCILIATION', state.get('blocked_reason') or 'This run needs manual reconciliation of an '
                                     'in-flight native charge; it cannot be continued automatically.', status=409)
            if state is not None and state['status'] not in CONTINUABLE_CORE:
                raise DiscoveryError('RUN_NOT_CONTINUABLE', f'Core status {state["status"]!r} cannot be continued.', status=409)
            if self._session_alive(run_id):
                raise DiscoveryError('SESSION_ACTIVE', 'A campaign session for this run is still alive; wait for it to pause or finish.', status=409)
            self._assert_no_other_session(run_id)
            stop_file = self._run_root(run_id) / STOP_FILE
            if stop_file.is_file():
                stop_file.unlink()
            if state is not None and state['stop_requested'] is not None:
                try:
                    clear_stop_run(self._run_root(run_id))
                except sqlite3.OperationalError as exc:
                    raise DiscoveryError('JOURNAL_BUSY', f'The campaign journal is busy: {exc}', status=503)
                except RuntimeError as exc:  # the core's RunnerActive: another runner owns the run root
                    raise DiscoveryError('SESSION_ACTIVE', f'The run root is owned by a live runner: {exc}', status=409)
            self._launch(record, run_id, config)
            return self.run(run_id)

    def cancel(self, run_id: str) -> dict:
        with self.lock:
            record = self._read_record(run_id)
            _, state = self._core(run_id)
            if state is not None and state['status'] == 'completed':
                raise DiscoveryError('RUN_IMMUTABLE', 'This run completed; completed runs are immutable.', status=409)
            if not record['retired']:
                record['retired'] = True
                record['cancel_requested_at'] = self.clock()
                self._write_record(record)
            if state is None or state['status'] != 'needs_manual_reconciliation':
                self._write_stop(run_id, 'cancel')
            return self.run(run_id)

    # --- projections --------------------------------------------------------------------
    @staticmethod
    def _native_identity(journal, candidate: dict, candidate_id: str, field_attachment) -> dict:
        """Exact native execution identity of one evaluated candidate, read from its admitted native receipt.

        Only the identifier and the outcome of the binding checks leave the runtime; the receipt itself never does.
        ``status`` is ``bound`` only when the receipt names a native run, its binding equals this request, candidate
        and mask, and (when field evidence was admitted) the field summary and every row reference that same native run.
        """
        identity = {'native_run_id': None, 'request_id': candidate.get('request_id'), 'status': 'missing', 'reason': None,
                    'field_bound': None}
        key = candidate.get('receipt_key')
        if not key:
            identity['reason'] = 'no native receipt is recorded for this candidate'
            return identity
        try:
            receipt = journal.attachment(key)
        except KeyError:
            identity['reason'] = 'the recorded native receipt is not in the journal'
            return identity
        native_run_id = receipt.get('native_run_id') if isinstance(receipt, dict) else None
        if not isinstance(native_run_id, str) or not NATIVE_RUN_ID.fullmatch(native_run_id):
            identity['reason'] = 'the native receipt names no usable native run identifier'
            return identity
        identity['native_run_id'] = native_run_id
        binding = receipt.get('binding')
        expected = {'request_id': candidate.get('request_id'), 'candidate_id': candidate_id, 'mask_key': candidate['mask_key']}
        if binding != expected:
            identity.update(status='mismatch', reason='the native receipt is bound to another request, candidate or mask')
            return identity
        if field_attachment is not None:
            raw = field_attachment.get('raw') if isinstance(field_attachment, dict) else None
            rows = raw.get('rows') if isinstance(raw, dict) else None
            bound = (isinstance(raw, dict) and raw.get('native_run_id') == native_run_id and isinstance(rows, list)
                     and all(isinstance(row, dict) and row.get('receipt_ref') == native_run_id for row in rows))
            identity['field_bound'] = bound
            if not bound:
                identity.update(status='mismatch', reason='the field evidence references another native run than the receipt')
                return identity
        identity['status'] = 'bound'
        return identity

    def candidate(self, run_id: str, candidate_id: str) -> dict:
        record = self._read_record(run_id)
        journal, spec, state = self._journal(run_id)
        candidate = state['candidates'].get(candidate_id)
        if candidate is None:
            raise KeyError('Unknown candidate in this run')
        is_start = candidate_id == spec['start_candidate']['candidate_id']
        payload = spec['start_candidate']['payload'] if is_start else journal.attachment(f'candidate:{candidate_id}')['payload']
        conductor_ids = payload.get('conductor_ids') if isinstance(payload, dict) else None
        if not isinstance(conductor_ids, list):
            raise DiscoveryError('CANDIDATE_PAYLOAD', 'The candidate payload does not carry the cube conductor list; the adapter contract '
                                                     'requires payload.conductor_ids.', status=503)
        samples = targets = objective = all_met = native_evaluations = None
        if candidate.get('result_key'):
            result = journal.attachment(candidate['result_key'])
            if result.get('admitted') and result.get('status') == 'completed':
                samples = [[int(f), float(db)] for f, db in result['samples']]
                score = result.get('score') or {}
                targets, objective, all_met = score.get('targets'), score.get('objective'), score.get('all_met')
            native_evaluations = result.get('native_evaluations')
        field = {'status': candidate.get('field_status') or 'absent', 'code': None, 'message': None,
                 'complete_hz': list(candidate.get('field_complete_hz') or []), 'no_evidence_hz': [], 'rows': [],
                 'evidence_class': 'sparse_air_probes_region_levels'}
        attached = None
        if candidate.get('field_key'):
            attached = journal.attachment(candidate['field_key'])
            admission = attached.get('admission') or {}
            field.update(code=admission.get('code'), message=admission.get('message'), no_evidence_hz=list(attached.get('no_evidence_hz') or []))
            rows = []
            for hz, regions in (attached.get('rows') or {}).items():
                for region_id, row in regions.items():
                    rows.append({'evidence_id': row['evidence_id'], 'region_id': region_id, 'frequency_hz': int(hz), 'En_db': row['En_db'],
                                 'Ht_db': row['Ht_db'], 'Et_db': row['Et_db'], 'spread_db': row['spread_db'], 'standoff_mm': row['standoff_mm']})
            field['rows'] = sorted(rows, key=lambda r: (r['frequency_hz'], r['region_id']))
        native = self._native_identity(journal, candidate, candidate_id, attached)
        if native['status'] == 'bound':
            for row in field['rows']:
                row['native_run_id'] = native['native_run_id']
        verification = state['verification']
        verified = verification if verification and verification.get('candidate_id') == candidate_id and not verification.get('skipped') else None
        if candidate['status'] == 'failed':
            label = 'failed'
        elif candidate['status'] != 'evaluated':
            label = 'in_flight'
        elif verified and verified.get('passed'):
            label = 'qualified_by_evaluator_verification'
        elif is_start:
            label = 'start_design'
        else:
            label = 'provisional_search_observation'
        return {'schema': CANDIDATE_SCHEMA, 'run_id': run_id, 'candidate_id': candidate_id, 'parent_id': candidate.get('parent_id'),
                'experiment_id': candidate.get('experiment_id'), 'diversity_class': candidate.get('diversity_class'), 'round': candidate.get('round'),
                'status': candidate['status'], 'role': 'start' if is_start else 'search', 'request_id': candidate.get('request_id'),
                'mask_key': candidate['mask_key'],
                'geometry': {'conductor_ids': sorted(str(t) for t in conductor_ids), 'fixed_signal_tiles': list(FIXED_SIGNAL_TILE_IDS),
                             'support': deepcopy(SUPPORT), 'feed_profile': FEED_PROFILE, 'tile_count': len(conductor_ids),
                             'preset_contract_id': PRESET_CONTRACT_ID, 'mask_key': candidate['mask_key']},
                'samples': samples, 'sample_count': None if samples is None else len(samples),
                'targets': deepcopy(targets), 'objective': objective, 'all_met': all_met, 'native_evaluations': native_evaluations,
                'native_identity': native, 'native_run_id': native['native_run_id'] if native['status'] == 'bound' else None,
                'error': candidate.get('error'), 'failure_class': candidate.get('failure_class'),
                'native_execution': candidate.get('native_execution'), 'field': field,
                'verification': None if verified is None else {'passed': verified['passed'], 'reason': verified['reason'],
                                                                 'objective': verified.get('objective'), 'all_met': verified.get('all_met'),
                                                                 'native_evaluations': verified.get('native_evaluations')},
                'label': label, 'material_law': deepcopy(record['material_law']), 'evidence_boundary': list(EVIDENCE_BOUNDARY)}

    def decisions(self, run_id: str) -> dict:
        journal, spec, state = self._journal(run_id)
        rounds: dict[int, dict] = {}
        for entry in journal.entries():
            kind = entry['kind']
            if kind not in ('round_started', 'selection_made', 'proposal_rejected', 'model_failed', 'acceptance_decided', 'model_replied'):
                continue
            index = entry.get('round', entry.get('index'))
            if type(index) is not int:
                continue
            row = rounds.setdefault(index, {'round': index, 'parent_id': None, 'legal_count': None, 'attempts': [], 'selection': None,
                                            'acceptance': None})
            if kind == 'round_started':
                row.update(parent_id=entry['parent_id'], legal_count=entry['legal_count'], excluded_duplicates=entry.get('excluded_duplicates'))
            elif kind in ('proposal_rejected', 'model_failed'):
                row['attempts'].append({'attempt': entry.get('attempt'), 'event': kind, 'code': entry['code'], 'message': entry['message'],
                                        'kind': 'software_event'})
            elif kind == 'model_replied':
                row['attempts'].append({'attempt': entry.get('attempt'), 'event': kind, 'done_reason': entry.get('done_reason'),
                                        'output_tokens': entry.get('output_tokens'), 'charged_seconds': entry.get('charged_seconds'),
                                        'kind': 'software_event'})
            elif kind == 'selection_made':
                row['selection'] = {'source': entry['source'], 'experiment_id': entry['experiment_id'],
                                    'explanation': entry.get('explanation'), 'explanation_kind': 'unverified_model_hypothesis',
                                    'evidence_refs': list(entry.get('evidence_refs') or []), 'fallback_reason': entry.get('fallback_reason'),
                                    'field_informed': bool(entry.get('field_informed')), 'field_use': entry.get('field_use'),
                                    'field_refs_cited': list(entry.get('field_refs_cited') or []), 'attempt': entry.get('attempt'),
                                    'rule': entry.get('rule'), 'detail': entry.get('detail')}
            elif kind == 'acceptance_decided':
                row['acceptance'] = {'candidate_id': entry['candidate_id'], 'parent_id': entry['parent_id'], 'experiment_id': entry['experiment_id'],
                                     'delta_objective': entry['delta_objective'], 'accepted': entry['accepted'],
                                     'per_target_delta_db': deepcopy(entry.get('per_target_delta_db') or {}),
                                     'region_ids': list(entry.get('region_ids') or []), 'kind': 'measured_by_fresh_evaluation'}
        return {'schema': DECISIONS_SCHEMA, 'run_id': run_id, 'arm': spec['arm'], 'rounds': [rounds[k] for k in sorted(rounds)],
                'statement': 'Explanations are the selector’s unverified hypotheses; acceptance deltas are measured sampled-S11 changes '
                             'from a fresh HARP propagation. Rejection and fallback codes are software events.'}

    def replay(self, run_id: str) -> dict:
        journal, spec, state = self._journal(run_id)
        match = encode(replay(journal.entries(), spec)) == encode(state)
        return {'schema': 'metaclaw.harp-discovery-replay/1', 'run_id': run_id, 'replay': 'match' if match else 'mismatch',
                'revision': state['revision'], 'entries': journal.count()}

    def export(self, run_id: str) -> dict:
        """Public copy: no model prompts or full replies, native receipts, local paths or session logs."""
        record = self._read_record(run_id)
        journal, spec, state = self._journal(run_id)
        run = self.run(run_id)
        candidates = []
        keys = ('candidate_id', 'parent_id', 'experiment_id', 'diversity_class', 'round', 'status', 'role', 'mask_key', 'geometry', 'samples',
                'targets', 'objective', 'all_met', 'native_evaluations', 'field', 'verification', 'label', 'error', 'failure_class',
                'native_execution', 'native_identity', 'native_run_id')
        for row in self._candidate_index(state):
            try:
                detail = self.candidate(run_id, row['candidate_id'])
            except (KeyError, DiscoveryError):
                continue
            candidates.append({key: detail[key] for key in keys})
        return {'schema': PUBLIC_RECORD_SCHEMA, 'run_id': run_id, 'exported_at': self.clock(), 'status': run['status'], 'outcome': state['outcome'],
                'preset_id': PRESET_METAMATERIAL, 'preset_contract_id': PRESET_CONTRACT_ID, 'command': deepcopy(record['command']),
                'material_law': deepcopy(record['material_law']), 'start_candidate': deepcopy(record['start_candidate']),
                'spec_identity': deepcopy(record['spec_identity']), 'report': build_report(spec, state), 'candidates': candidates,
                'decisions': self.decisions(run_id), 'spent': run['spent'], 'selection_counts': run['selection_counts'],
                'model_identity': run['model_identity'],
                'excluded': ['model prompts and full replies', 'native receipts', 'session logs', 'local paths'],
                'scientific_status': 'UNVERIFIED', 'evidence_boundary': list(EVIDENCE_BOUNDARY)}

    # --- dispatch ---------------------------------------------------------------------
    def dispatch(self, parts, method, body):
        if not allowed_path(parts, method):
            raise KeyError('Unknown HARP discovery operation')
        if parts == ['status']:
            return self.status()
        if parts == ['compile']:
            return self.compile(body)
        if parts == ['runs']:
            return self.catalog(body) if method == 'GET' else self.start(body)
        run_id = parts[1]
        if len(parts) == 2:
            return self.run(run_id)
        if len(parts) == 4:
            return self.candidate(run_id, parts[3])
        operation = {'pause': self.pause, 'continue': self.continue_, 'cancel': self.cancel, 'decisions': self.decisions,
                     'replay': self.replay, 'export': self.export}[parts[2]]
        return operation(run_id)
