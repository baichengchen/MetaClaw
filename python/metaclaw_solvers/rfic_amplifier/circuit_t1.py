"""T1 compact-circuit trials: native evaluation, journal, snapshot binding and replay.

One trial is one native ngspice process of the unchanged 60 GHz study fixture
(``study60.proposal_fixture``): a DC operating point plus both port excitations
at 14 frequencies. The unchanged IHP npn13G2 VBIC model is bound to a captured
campaign snapshot by direct byte comparison (no hash workflow). Results are a
conditional compact-circuit screen with ideal fixtures and a declared Q=13
matching-loss assumption, never physical RF, EM or measurement evidence.

Nothing here launches on import. Every native launch uses the caller's
explicitly allocated ``CampaignLedger`` through ``native_boundary``.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path
import re
import shutil

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_core import rfic_circuit_t1_contract as contract
from metaclaw_core.ado.persistence import ArtifactStore, timestamp
from metaclaw_solvers.rfic_inverse.objectives import amplifier_metrics
from .circuit import parse_raw
from .native_boundary import (compile_reference_deck, read_reference_response, run_reference_fixture,
                              snapshot_model_inputs)
from .source_model import MODEL_ROOT, admitted_models
from .study60 import proposal_fixture, validate_proposal
from .validation import model_limits

ROOT = Path(__file__).resolve().parents[3]
FREQUENCIES_HZ = np.array(contract.FREQUENCIES_HZ, dtype=float)
BAND_MASK = np.isin(FREQUENCIES_HZ, np.array(contract.BAND_HZ, dtype=float))
GUARD_MASK = np.isin(FREQUENCIES_HZ, np.array(contract.GUARD_HZ, dtype=float))
TRIAL_KIND = 'rfic_t1_trial'
SNAPSHOT_SCHEMA = 'metahz.rfic-circuit-t1-snapshot/1'
# Transitive sources that affect deck compilation, metrics, search and persistence.
SNAPSHOT_SOURCES = (
    'python/metaclaw_core/rfic_circuit_t1_contract.py',
    'python/metaclaw_core/rfic_inverse_contract.py',
    'python/metaclaw_core/yaml_io.py',
    'python/metaclaw_core/external_json.py',
    'python/metaclaw_core/ado/lattice_search.py',
    'python/metaclaw_core/ado/feedback.py',
    'python/metaclaw_core/ado/ollama.py',
    'python/metaclaw_core/ado/persistence.py',
    'python/metaclaw_core/ado/campaign.py',
    'python/metaclaw_core/ado/contracts.py',
    'python/metaclaw_solvers/rfic_amplifier/circuit_t1.py',
    'python/metaclaw_solvers/rfic_amplifier/circuit_t1_ado.py',
    'python/metaclaw_solvers/rfic_amplifier/native_boundary.py',
    'python/metaclaw_solvers/rfic_amplifier/study60.py',
    'python/metaclaw_solvers/rfic_amplifier/circuit.py',
    'python/metaclaw_solvers/rfic_amplifier/source_model.py',
    'python/metaclaw_solvers/rfic_amplifier/validation.py',
    'python/metaclaw_solvers/rfic_inverse/objectives.py',
    'python/metaclaw_solvers/rfic_inverse/coupling.py',
    'python/metaclaw_solvers/rfic_inverse/recovery.py',
)
# Static transitive imports of the T1 modules that cannot change this
# experiment's admission, numerical results or replay. They are intentionally
# not frozen; tests/test_circuit_t1.py recomputes the AST import closure and
# fails if any other uncaptured module appears.
SNAPSHOT_EXCLUDED_IMPORTS = {
    'python/metaclaw_core/rfic_amplifier_contract.py': '50 GHz project schema constants used by reference_profile only',
    'python/metaclaw_solvers/rfic_amplifier/layout.py': 'imported GDS layout used by source_model.reference_profile only',
    'python/metaclaw_solvers/rfic_amplifier/run_policy.py': 'legacy 50 GHz circuit.execute_deck ledger; T1 uses native_boundary',
    'python/metaclaw_solvers/rfic_amplifier/runtime_config.py': 'installed qualification-evidence paths for reference_profile only',
    'python/metaclaw_solvers/rfic_inverse/partition.py': 'physical-partition compact decks; never compiled by T1',
    'python/metaclaw_solvers/rfic_array/component_execution.py': 'alternate native execution context; T1 uses the default allocated ledger',
    'python/metaclaw_solvers/rfic_array/engineering_campaign.py': 'campaign execution behind NativeCompletionExecution only',
    'python/metaclaw_core/file_lock.py': 'engineering campaign lock behind NativeCompletionExecution only',
    'python/metaclaw_core/owned_process.py': 'engineering campaign subprocess ownership behind NativeCompletionExecution only',
    'python/metaclaw_core/rfdesign/records.py': 'engineering campaign record comparison behind NativeCompletionExecution only',
}
# The smoke's retained-S1 reference ships as a package asset (installed runtimes
# have no docs/ tree) and is frozen into the smoke snapshot before any launch.
SMOKE_REFERENCE = 'python/metaclaw_solvers/rfic_amplifier/assets/circuit-t1-retained-s1.yaml'
SMOKE_REFERENCE_SCHEMA = 'metahz.rfic-circuit-t1-retained-reference/1'
SMOKE_SOURCES = SNAPSHOT_SOURCES + (SMOKE_REFERENCE,)
MODEL_FILES = ('ngspice/cornerHBT.lib', 'ngspice/sg13g2_hbt_mod.lib', 'ngspice/sg13g2_hbt_mod_mismatch.lib',
               'ngspice/sg13g2_hbt_stat.lib', 'LICENSE', 'academy/input_matching.sch', 'academy/LICENSE')
# Pinned against ngspice-47 message text ("Dynamic/spice3/True gmin stepping
# failed", "source stepping failed", "iteration limit reached"). Any fatal token
# takes precedence; "doAnalyses:" alone is not a convergence signature.
CONVERGENCE_TOKENS = ('gmin stepping failed', 'source stepping failed', 'iteration limit reached')
FATAL_TOKENS = ('unknown model', 'unknown subckt', 'syntax error', 'error on line', 'could not find',
                'no such vector', 'singular matrix', 'fatal error', 'unknown parameter', 'unrecognized parameter',
                'unknown device', 'timestep too small', 'simulation interrupted')
_INCLUDE = re.compile(r'^\s*\.(lib|include|inc)\s+"?([^"\s]+)"?', re.IGNORECASE)


class ArmBlocked(RuntimeError):
    """Retained state cannot be reconciled without an explicit new campaign."""


class ReplayFailed(ValueError):
    """Retained native files do not reproduce the committed trial record."""


def point_proposal(indices) -> dict:
    return validate_proposal(contract.point_from_indices(contract.validate_indices(indices)))


def trial_fixture(indices) -> dict:
    return proposal_fixture(point_proposal(indices))


def trial_deck(indices) -> str:
    return compile_reference_deck(trial_fixture(indices), FREQUENCIES_HZ)


def complex_transport(value):
    array = np.asarray(value, dtype=complex)
    if not np.all(np.isfinite(array)):
        raise ValueError('Nonfinite complex network value')
    return [[[{'re': float(z.real), 'im': float(z.imag)} for z in row] for row in matrix] for matrix in array]


def complex_array(value):
    return np.array([[[complex(z['re'], z['im']) for z in row] for row in matrix] for matrix in value], dtype=complex)


def _finite(value, name):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'Nonfinite native {name}')
    return number


def operating_point(raw, fixture) -> dict:
    """Direct probe DC point: collector/base currents into the device and self-heating."""
    nodes = fixture['terminal_nodes']
    voltages = {name: _finite(raw[f'v({node.lower()})'][0].real, name) for name, node in nodes.items()}
    collector = _finite(raw['i(vt0)'][0].real, 'collector current')
    base = _finite(raw['i(vt1)'][0].real, 'base current')
    rise = _finite(raw['v(xq.t)'][0].real, 'thermal node')
    temperature = 27.0 + rise
    vbe, vce = voltages['b'] - voltages['e'], voltages['c'] - voltages['e']
    violations = model_limits(vbe, vce, collector)
    if not -40.0 <= temperature <= 125.0:
        violations.append('Junction temperature outside model-valid -40..125 C')
    return {'terminal_voltages_V': voltages, 'VBE_V': vbe, 'VCE_V': vce, 'collector_current_A': collector,
            'base_current_A': base, 'self_heating_rise_K': rise, 'junction_temperature_C': temperature,
            'model_limit_violations': violations,
            'current_probes': 'VT0 collector and VT1 base zero-volt probes into the device; emitter and '
                              'substrate currents are not probed in this deck and are not claimed'}


def metrics_from_network(s_matrix, pdc, targets) -> dict:
    s = np.asarray(s_matrix, dtype=complex)
    if s.shape != (len(FREQUENCIES_HZ), 2, 2) or not np.all(np.isfinite(s)):
        raise ValueError('Complete finite 14-frequency two-port S matrix required')
    spec = targets['spec']
    band = amplifier_metrics(FREQUENCIES_HZ[BAND_MASK], s[BAND_MASK], pdc, spec)
    guard = amplifier_metrics(FREQUENCIES_HZ[GUARD_MASK], s[GUARD_MASK], pdc, spec)
    return contract.t1_metrics(band, guard, pdc, spec)


def check_trial_record(trial) -> dict:
    """Contract admission plus re-derivation of the metrics from the stored complete S matrix."""
    contract.validate_trial(trial)
    if trial['status'] in contract.MEASURED_STATUSES:
        recomputed = metrics_from_network(complex_array(trial['S']), trial['dc']['Pdc_total_W'], contract.TARGETS)
        if recomputed != trial['metrics']:
            raise ValueError(f'{trial["id"]}: stored metrics differ from those re-derived from its stored S matrix')
    return trial


def finish_trial(indices, run_dir, response, targets) -> dict:
    """Pure post-processing shared by live evaluation and retained replay."""
    fixture = trial_fixture(indices)
    dc = operating_point(parse_raw(Path(run_dir) / 'op.raw'), fixture)
    supplies = {name: _finite(value, name) for name, value in response['supply_powers_delivered_W'].items()}
    pdc = _finite(response['Pdc_total_W'], 'DC power')
    dc.update(supply_powers_delivered_W=supplies, Pdc_total_W=pdc)
    s = np.asarray(response['S'], dtype=complex)
    metrics = metrics_from_network(s, pdc, targets)
    status = contract.classify_outcome(dc['model_limit_violations'], metrics)
    eligible = status == 'completed'
    return {'status': status, 'dc': dc, 'metrics': metrics, 'S': complex_transport(s),
            'frequencies_Hz': list(contract.FREQUENCIES_HZ), 'eligible': eligible,
            'feasible': bool(eligible and metrics['feasible']),
            'rank': list(contract.rank(metrics)) if eligible else None}


def verify_consumed_models(run_dir, model_snapshot) -> dict:
    """The deck may include only run-local copies that equal the captured snapshot bytes."""
    root, snapshot = Path(run_dir), Path(model_snapshot)
    libraries, license_path, _ = snapshot_model_inputs(snapshot)
    expected = {p.name: p for p in libraries}
    expected['LICENSE'] = license_path
    models = root / 'models'
    present = {p.name for p in models.iterdir() if p.is_file()} if models.is_dir() else set()
    if present != set(expected):
        raise ValueError('Run-local model directory differs from the captured model set')
    for name, source in expected.items():
        if (models / name).is_symlink() or (models / name).read_bytes() != source.read_bytes():
            raise ValueError(f'Consumed model input {name} differs from the campaign snapshot')
    includes = []
    for line in (root / 'circuit.cir').read_text(encoding='ascii').splitlines():
        match = _INCLUDE.match(line)
        if match:
            target = match.group(2)
            if not target.startswith('models/') or target[len('models/'):] not in expected:
                raise ValueError(f'Deck includes a model outside the campaign snapshot: {target}')
            includes.append(target)
    if not includes:
        raise ValueError('Deck does not include the snapshot compact model')
    return {'model_files': sorted(expected), 'deck_includes': includes, 'comparison': 'direct_byte_equality'}


def evaluate_point(indices, run_dir, *, ledger, case, model_snapshot, targets, cancel_check=None,
                   family='t1_trial', timeout_seconds=contract.NATIVE_TIMEOUT_SECONDS) -> dict:
    """One charged native launch; returns the outcome fragment (not persisted here)."""
    point = contract.validate_indices(indices)
    response = run_reference_fixture(trial_fixture(point), FREQUENCIES_HZ, run_dir, ledger=ledger,
                                     cancel_check=cancel_check, family=family, timeout_seconds=timeout_seconds,
                                     case=case, model_snapshot=model_snapshot)
    binding = verify_consumed_models(run_dir, model_snapshot)
    return dict(finish_trial(point, run_dir, response, targets), solver=response['solver'], model_binding=binding)


def retained_log_text(run_dir) -> str:
    root, parts = Path(run_dir), []
    for name in ('native.log', 'stdout.log', 'stderr.log'):
        path = root / name
        if path.is_file() and not path.is_symlink():
            parts.append(path.read_text(encoding='utf-8', errors='replace'))
    return '\n'.join(parts).lower()


def classify_retained_log(run_dir) -> str:
    text = retained_log_text(run_dir)
    if any(token in text for token in FATAL_TOKENS):
        return 'fatal'
    if any(token in text for token in CONVERGENCE_TOKENS):
        return 'native_nonconvergence'
    return 'fatal'


def classify_failure(exc, run_dir) -> str:
    """interrupted | native_nonconvergence | fatal; unknown exceptions are fatal."""
    if isinstance(exc, InterruptedError):
        return 'interrupted'
    if type(exc) is RuntimeError and str(exc).startswith('Native boundary failed'):
        return classify_retained_log(run_dir)
    return 'fatal'


def native_summary(receipt) -> dict | None:
    if receipt is None:
        return None
    keys = ('id', 'family', 'case', 'status', 'engine', 'engine_version', 'timeout_seconds', 'elapsed_seconds',
            'peak_rss_bytes', 'artifact_bytes', 'exit_code', 'started_at', 'finished_at', 'error', 'run_directory')
    result = {key: receipt.get(key) for key in keys}
    result['execution_id'] = result.pop('id')
    return result


def ledger_receipts(ledger, case, family=None) -> list[dict]:
    return [e for e in ledger.snapshot()['executions']
            if e.get('case') == case and (family is None or e.get('family') == family)]


def directory_bytes(root) -> int:
    """Regular-file bytes under ``root``; symbolic links are neither followed nor counted."""
    total, pending = 0, [os.fspath(root)]
    while pending:
        try:
            entries = os.scandir(pending.pop())
        except FileNotFoundError:
            continue
        with entries:
            for entry in entries:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    try:
                        total += entry.stat(follow_symlinks=False).st_size
                    except FileNotFoundError:
                        pass
    return total


def capture_snapshot(target, *, repo_root=ROOT, model_root=None, sources=SNAPSHOT_SOURCES,
                     model_files=MODEL_FILES, validate_live=True) -> dict:
    """Copy non-secret sources and consumed model inputs; binding is direct byte equality."""
    target = Path(target)
    if target.exists():
        raise FileExistsError('A campaign snapshot is immutable; use a new campaign directory')
    repo_root = Path(repo_root)
    model_root = Path(MODEL_ROOT if model_root is None else model_root)
    if validate_live:
        names = tuple(p.name for p in admitted_models())
        if names != tuple(Path(item).name for item in model_files if item.startswith('ngspice/')):
            raise ValueError('Snapshot model list differs from the admitted ngspice model set')
    entries, total = {'sources': [], 'models': []}, 0
    staging = target.with_name(target.name + '.partial')
    if staging.exists():
        raise FileExistsError('An interrupted snapshot capture exists; inspect it and use a new directory')
    try:
        for group, base, items, prefix in (('sources', repo_root, sources, 'source'),
                                           ('models', model_root, model_files, 'models')):
            for relative in items:
                source = base / relative
                if source.is_symlink() or not source.is_file():
                    raise FileNotFoundError(f'Snapshot input is not a regular file: {relative}')
                data = source.read_bytes()
                total += len(data)
                if total > contract.SNAPSHOT_MAX_BYTES:
                    raise ValueError('Snapshot exceeds its 64 MiB cap')
                destination = staging / prefix / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
                entries[group].append({'path': relative, 'bytes': len(data)})
        snapshot_model_inputs(staging / 'models')
        manifest = {'schema': SNAPSHOT_SCHEMA, 'captured_at': timestamp(), 'comparison': 'direct_byte_equality',
                    'hash_workflow': 'none', 'repository_root': str(repo_root), 'model_root': str(model_root),
                    'total_bytes': total, **entries}
        yaml_io.write_yaml(staging / 'manifest.yaml', manifest)
        staging.rename(target)
    except BaseException:
        if staging.exists() and staging.name.endswith('.partial') and not staging.is_symlink():
            shutil.rmtree(staging)
        raise
    return {'directory': 'snapshot', 'comparison': 'direct_byte_equality',
            'maximum_bytes': contract.SNAPSHOT_MAX_BYTES,
            'sources': [item['path'] for item in entries['sources']],
            'models': [item['path'] for item in entries['models']]}


def compare_snapshot(campaign_root, snapshot, *, repo_root=ROOT, model_root=None) -> list[str]:
    """Live bytes versus captured bytes; any difference requires a new campaign."""
    base = Path(campaign_root) / snapshot['directory']
    repo_root, model_root = Path(repo_root), Path(MODEL_ROOT if model_root is None else model_root)
    drift = []
    for group, live_base, prefix in (('sources', repo_root, 'source'), ('models', model_root, 'models')):
        for relative in snapshot[group]:
            live, captured = live_base / relative, base / prefix / relative
            if not captured.is_file() or captured.is_symlink():
                drift.append(f'{group}:{relative}: captured copy missing')
            elif live.is_symlink() or not live.is_file():
                drift.append(f'{group}:{relative}: live file missing')
            elif live.read_bytes() != captured.read_bytes():
                drift.append(f'{group}:{relative}: live bytes differ from the campaign snapshot')
    return drift


def compare_snapshot_trees(first_root, second_root, snapshot) -> list[str]:
    """Paired arms must have captured byte-identical sources and model inputs."""
    differences = []
    for group, prefix in (('sources', 'source'), ('models', 'models')):
        for relative in snapshot[group]:
            a = Path(first_root) / snapshot['directory'] / prefix / relative
            b = Path(second_root) / snapshot['directory'] / prefix / relative
            if not a.is_file() or not b.is_file() or a.read_bytes() != b.read_bytes():
                differences.append(f'{group}:{relative}')
    return differences


class TrialJournal:
    """ArtifactStore trial entities with deterministic ids and exact revisions."""

    def __init__(self, store: ArtifactStore, campaign_id, arm):
        self.store, self.campaign_id, self.arm = store, campaign_id, arm
        # Terminal trials are immutable once committed; reserved ones are always re-read.
        self._terminal = {}

    def get(self, identity):
        """Admitted read: every stored trial is re-validated before any use."""
        cached = self._terminal.get(identity)
        if cached is not None:
            return cached
        try:
            document = self.store.get(identity)
        except KeyError:
            return None
        if document.get('id') != identity or document.get('campaign_id') != self.campaign_id or document.get('arm') != self.arm:
            raise ValueError(f'{identity}: stored trial belongs to another journal')
        check_trial_record(document)
        if document.get('status') != 'reserved':
            self._terminal[identity] = document
        return document

    def trials_for(self, candidate_id) -> list[dict]:
        result = []
        for sequence in range(1, 100):
            attempt, found = 1, False
            while True:
                trial = self.get(contract.trial_id(candidate_id, sequence, attempt))
                if trial is None:
                    break
                result.append(trial)
                found, attempt = True, attempt + 1
            if not found:
                break
        return result

    def reserve(self, *, candidate_id, sequence, attempt, indices, attribution, purpose,
                search_incumbent_trial_id=None) -> dict:
        point = contract.validate_indices(indices)
        identity = contract.trial_id(candidate_id, sequence, attempt)
        document = {'schema': contract.TRIAL_SCHEMA, 'id': identity, 'campaign_id': self.campaign_id,
                    'arm': self.arm, 'candidate_id': candidate_id, 'sequence': sequence, 'attempt': attempt,
                    'status': 'reserved', 'indices': point, 'point': contract.point_from_indices(point),
                    'point_key': contract.point_key(point), 'run_directory': 'trials/' + identity,
                    'attribution': deepcopy(attribution), 'fidelity_tier': contract.FIDELITY_TIER,
                    'reserved_at': timestamp(), 'search_incumbent_trial_id': search_incumbent_trial_id,
                    'purpose': purpose}
        contract.validate_trial(document)
        # expected_revision=None: a second reservation of the same id fails.
        return self.store.save(TRIAL_KIND, document, None, 'trial_reserved')

    def finish(self, trial, *, status, charged, native, outcome=None, error=None, recovered=False) -> dict:
        if trial.get('status') != 'reserved':
            raise ValueError('Only a reserved trial can receive its terminal outcome')
        document = {key: deepcopy(value) for key, value in trial.items() if key not in ('revision', 'updated_at')}
        outcome = outcome or {}
        document.update(status=status, finished_at=timestamp(), charged=bool(charged), native=native,
                        dc=outcome.get('dc'), metrics=outcome.get('metrics'), S=outcome.get('S'),
                        frequencies_Hz=outcome.get('frequencies_Hz'), eligible=bool(outcome.get('eligible', False)),
                        feasible=bool(outcome.get('feasible', False)), rank=outcome.get('rank'),
                        error=error, recovered_from_retained=bool(recovered))
        check_trial_record(document)
        saved = self.store.save(TRIAL_KIND, document, trial['revision'], 'trial_' + status)
        self._terminal[saved['id']] = saved
        return saved


def _error(exc) -> dict:
    return {'type': type(exc).__name__, 'message': str(exc)[:2000]}


def load_retained_reference(path) -> dict:
    """Admit the packaged retained-S1 reference before any smoke launch is spent."""
    from .study60 import _transport
    reference = yaml_io.read_yaml(Path(path), max_bytes=256 * 1024)
    if not isinstance(reference, dict) or reference.get('schema') != SMOKE_REFERENCE_SCHEMA:
        raise ValueError('Retained S1 reference has an unsupported schema')
    cases = reference.get('cases')
    if not isinstance(cases, list) or len(cases) != 1 or cases[0].get('case_id') != 's1':
        raise ValueError('Retained S1 reference must contain exactly its s1 case')
    case = cases[0]
    if case.get('fixture') != _transport(trial_fixture(contract.RETAINED_S1_INDICES)):
        raise ValueError('Retained S1 fixture differs from the T1 retained lattice point')
    frequencies = [int(f) for f in reference.get('frequencies_Hz') or []]
    if not frequencies or any(f not in contract.BAND_HZ for f in frequencies):
        raise ValueError('Retained S1 frequencies must be T1 band samples')
    matrix = np.array([[[complex(z['re'], z['im']) for z in row] for row in m] for m in case['s_matrix']])
    if matrix.shape != (len(frequencies), 2, 2) or not np.all(np.isfinite(matrix)) or not np.any(matrix):
        raise ValueError('Retained S1 S matrix is incomplete or nonfinite')
    voltages = (case.get('dc_agreement') or {}).get('direct_terminal_voltages_V')
    if not isinstance(voltages, dict) or set(voltages) != {'c', 'b', 'e', 'bn'}:
        raise ValueError('Retained S1 DC terminal voltages are incomplete')
    power = case.get('Pdc_total_W')
    if type(power) is not float or not math.isfinite(power) or power <= 0:
        raise ValueError('Retained S1 DC power must be finite and positive')
    return {'reference': reference, 'case': case, 'frequencies_Hz': frequencies, 'S': matrix}


def replay_outcome(trial, campaign_root, targets, model_snapshot) -> dict:
    """Re-parse retained raw files for a completed native receipt; never launches."""
    run_dir = Path(campaign_root) / trial['run_directory']
    indices = contract.validate_indices(trial['indices'])
    if (run_dir / 'circuit.cir').read_text(encoding='ascii') != trial_deck(indices):
        raise ReplayFailed('Retained deck differs from the trial lattice point')
    binding = verify_consumed_models(run_dir, model_snapshot)
    response = read_reference_response(trial_fixture(indices), FREQUENCIES_HZ, run_dir)
    return dict(finish_trial(indices, run_dir, response, targets), model_binding=binding)


def replay_trial(trial, campaign_root, targets, model_snapshot) -> dict:
    """Exact equality of S, DC point, metrics, status and rank with the committed record."""
    if trial['status'] == 'native_nonconvergence':
        kind = classify_retained_log(Path(campaign_root) / trial['run_directory'])
        if kind != 'native_nonconvergence':
            raise ReplayFailed(f'{trial["id"]}: retained log no longer shows a pinned convergence signature')
        return {'trial_id': trial['id'], 'status': trial['status'], 'passed': True, 'native_launches': 0}
    if trial['status'] not in ('completed', 'model_limit_violation', 'stability_undefined'):
        raise ReplayFailed(f'{trial["id"]}: only terminal native outcomes can be replayed')
    try:
        outcome = replay_outcome(trial, campaign_root, targets, model_snapshot)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        raise ReplayFailed(f'{trial["id"]}: retained output cannot be re-parsed: {exc}') from exc
    for key in ('status', 'dc', 'metrics', 'S', 'rank', 'eligible', 'feasible', 'frequencies_Hz'):
        if outcome[key] != trial[key]:
            raise ReplayFailed(f'{trial["id"]}: retained {key} differs from the committed trial')
    receipt_path = Path(campaign_root) / trial['run_directory'] / 'native-receipt.yaml'
    if receipt_path.exists():
        receipt = yaml_io.read_yaml(receipt_path)
        if receipt.get('id') != (trial['native'] or {}).get('execution_id'):
            raise ReplayFailed(f'{trial["id"]}: retained native receipt belongs to another execution')
    return {'trial_id': trial['id'], 'status': trial['status'], 'passed': True, 'native_launches': 0}


def resolve_reserved(journal, trial, ledger, campaign_root, targets, model_snapshot, *, family='t1_trial') -> dict:
    """Crash-window resolution for one reservation (no launch, no ledger mutation).

    reserved+none: not_launched (uncharged); reserved+running: blocked;
    reserved+completed: re-parse retained output; reserved+failed with a
    cancel marker: interrupted (charged); reserved+failed otherwise: pinned
    convergence signature or blocked.
    """
    matches = ledger_receipts(ledger, trial['id'], family)
    if len([e for e in ledger_receipts(ledger, trial['id'])]) != len(matches):
        raise ArmBlocked(f'{trial["id"]}: ledger receipt belongs to an unexpected family')
    if len(matches) > 1:
        raise ArmBlocked(f'{trial["id"]}: multiple ledger receipts bind one attempt')
    run_dir = Path(campaign_root) / trial['run_directory']
    if not matches:
        return journal.finish(trial, status='not_launched', charged=False, native=None,
                              error={'type': 'NotLaunched', 'message': 'No ledger receipt; no native process was started'})
    receipt = matches[0]
    native = native_summary(receipt)
    if receipt['status'] == 'running':
        raise ArmBlocked(f'native_running_unclosed: {trial["id"]} holds a running ledger receipt')
    if receipt['status'] == 'process_completed':
        try:
            outcome = replay_outcome(trial, campaign_root, targets, model_snapshot)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            raise ArmBlocked(f'{trial["id"]}: completed receipt but retained output is missing or unparsable: {exc}') from exc
        return journal.finish(trial, status=outcome['status'], charged=True, native=native,
                              outcome=outcome, recovered=True)
    if receipt['status'] != 'failed_or_interrupted':
        raise ArmBlocked(f'{trial["id"]}: unsupported ledger receipt status {receipt["status"]}')
    if (run_dir / 'cancel.observed').is_file():
        return journal.finish(trial, status='interrupted', charged=True, native=native,
                              error={'type': 'InterruptedError', 'message': str(receipt.get('error'))[:2000]},
                              recovered=True)
    if classify_retained_log(run_dir) == 'native_nonconvergence':
        return journal.finish(trial, status='native_nonconvergence', charged=True, native=native,
                              error={'type': 'RuntimeError', 'message': str(receipt.get('error'))[:2000]},
                              recovered=True)
    raise ArmBlocked(f'{trial["id"]}: failed receipt without a cancellation marker or pinned convergence signature')
