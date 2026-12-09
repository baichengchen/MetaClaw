"""Software-only fake adapters for HARP discovery service tests (NEVER a product adapter).

These objects implement the bounded-campaign ``Catalogue`` / ``Evaluator`` /
``SelectionModel`` surfaces of ``CORE_FINAL_INTERFACE.md`` and a fake static
preparation over cube tile lists, so the service, the worker children and the
desktop route can be exercised without a solver, a GPU or a model. Every number
and every ``fake1:`` mask key here is fabricated; a run driven by this module
carries no antenna evidence. Tests reference it through the configured strings
``simulation.harp_discovery_fakes:fake_adapters`` and ``…:fake_static_preparation``.
"""
from __future__ import annotations

from pathlib import Path
import threading
import time

from metaclaw_core.ado.bounded_campaign.synthetic import ScriptedSelectionModel
from metaclaw_core.yaml_io import read_yaml, write_yaml

TOGGLES = ('top:0:0', 'top:1:0', 'front:0:2', 'back:5:5', 'left:2:2', 'right:7:3')
REGIONS = ['front_q00', 'front_q01', 'top', 'back_q00']
NORMALIZATION = 'field_peak_per_available_power_1w'
LEGAL_EDIT_API_VERSION = 'fake-cube-edit-catalogue/2'
TARGETS = [{'id': 't1', 'frequency_hz': 2_450_000_000, 'threshold_db': -10.0}, {'id': 't2', 'frequency_hz': 5_500_000_000, 'threshold_db': -10.0},
           {'id': 't3', 'frequency_hz': 6_500_000_000, 'threshold_db': -10.0}]


def mask_key(tiles) -> str:
    """Stand-in for the numerical lane's lowered-mask key; a pure function of the tile set."""
    return 'fake1:' + ','.join(sorted(tiles))


def region_of(tile: str) -> str:
    return REGIONS[TOGGLES.index(tile) % len(REGIONS)] if tile in TOGGLES else REGIONS[0]


def fake_static_preparation(request: dict) -> dict:
    """Same shape as the numerical ``static_preparation(request)`` answer; nothing here is physical."""
    allowed = {'loss_model', 'initial_tile_ids', 'target_frequencies_hz', 'mesh_level', 'exterior_extra_cells', 'duration_ns', 'dt_scale',
               'precision'}
    if not isinstance(request, dict) or set(request) - allowed or 'loss_model' not in request:
        raise ValueError('fake preparation request has unknown keys')
    tiles = sorted(request.get('initial_tile_ids') or [])
    if 'right:9:9' in tiles:
        raise ValueError('initial copper is not connected to the signal pad')
    targets = request.get('target_frequencies_hz')
    if targets is not None and list(targets) != [t['frequency_hz'] for t in TARGETS]:
        raise ValueError('this numerical scene implements exactly the sampled targets 2.45, 5.5 and 6.5 GHz')
    physical = {'schema': 'fake-physical-numerical-spec/1', 'solver_route': 'harp_v1', 'loss_model': dict(request['loss_model']),
                'initial_tile_ids': tiles, 'mesh_level': request.get('mesh_level', 0), 'duration_ns': float(request.get('duration_ns', 20)),
                'precision': request.get('precision', 'float32'), 'note': 'fabricated test fixture; not a physical specification'}
    return {'physical_numerical_spec': physical, 'legal_edit_api_version': LEGAL_EDIT_API_VERSION, 'solver_route': 'harp_v1',
            'field_evidence': {'region_ids': list(REGIONS), 'normalization': NORMALIZATION},
            'start_candidate': {'candidate_id': 'start', 'mask_key': mask_key(tiles), 'payload': {'conductor_ids': tiles}},
            'targets': [dict(t) for t in TARGETS],
            'static': {'native_execution': False, 'evidence': 'fake static preparation (software only)'}}


def experiments_for(parent_tiles):
    present = set(parent_tiles)
    items = []
    for index, tile in enumerate(TOGGLES):
        action = 'remove' if tile in present else 'add'
        items.append({'experiment_id': f'{action}:{tile}', 'diversity_class': 'run' if index % 2 else 'seam',
                      'summary': f'{action} copper tile {tile} (fake)', 'mask_key': mask_key(present ^ {tile}),
                      'region_ids': [region_of(tile)], 'heuristic_rank': None})
    return items


def fake_samples(tiles, frequencies):
    """Each of the first three toggles meets one target when present (fabricated numbers)."""
    present = set(tiles)
    return [[frequency, -4.0 - 8.0 * (TOGGLES[index] in present)] for index, frequency in enumerate(frequencies)]


class FakeCubeCatalogue:
    def __init__(self, spec):
        self.spec = spec

    def describe(self):
        return {'solver_route': self.spec['solver']['route'], 'legal_edit_api_version': self.spec['legal_edit_api_version'],
                'physical_numerical_spec': self.spec['physical_numerical_spec']}

    def mask_key_for(self, payload):
        return mask_key(payload['conductor_ids'])

    def legal_experiments(self, parent):
        return experiments_for(parent['payload']['conductor_ids'])

    def materialize(self, parent, experiment_id):
        tile = experiment_id.partition(':')[2]
        result = sorted(set(parent['payload']['conductor_ids']) ^ {tile})
        return {'mask_key': mask_key(result), 'payload': {'conductor_ids': result}}


class FakeCubeEvaluator:
    """Persists request markers under the run root so reconcile() answers honestly after a restart."""

    def __init__(self, spec, root, *, gate: threading.Event | None = None, crash_before=(), delay_seconds=0.0,
                 qualification_passed=True, window_suspect=()):
        self.spec, self.root = spec, Path(root) / 'fake-evaluator'
        self.gate, self.crash_before, self.delay_seconds = gate, set(crash_before), delay_seconds
        self.qualification_passed, self.window_suspect = qualification_passed, set(window_suspect)
        self.calls: list[tuple[str, str]] = []
        field = spec.get('field_evidence')
        self.frequencies = [t['frequency_hz'] for t in spec['objective']['targets']]
        self.declaration = None if field is None else {'schema': field['schema'], 'region_ids': list(field['region_ids']),
                                                       'frequencies_hz': list(field['frequencies_hz']), 'normalization': field['normalization']}

    def describe(self):
        value = {'solver_route': self.spec['solver']['route'], 'engine': 'fake-cube-stub', 'mode': 'direct'}
        if self.declaration is not None:
            value['field_evidence'] = dict(self.declaration)
        return value

    def _path(self, stage, request_id):
        return self.root / stage / (request_id + '.yaml')

    def _field(self, candidate_id, tiles, native_run_id):
        if self.declaration is None:
            return None
        rows = []
        for frequency in self.frequencies:
            for index, region in enumerate(self.declaration['region_ids']):
                level = 3 * (TOGGLES[index % len(TOGGLES)] in set(tiles)) - 1 + index
                rows.append({'evidence_id': f'fe:{candidate_id}:{region}:{frequency}', 'candidate_id': candidate_id, 'region_id': region,
                             'frequency_hz': frequency, 'En_db': level, 'Ht_db': level - 2, 'Et_db': -9, 'spread_db': 1,
                             'standoff_mm': 1.25, 'receipt_ref': native_run_id})
        return {'schema': self.declaration['schema'], 'candidate_id': candidate_id, 'native_run_id': native_run_id,
                'normalization': self.declaration['normalization'], 'source_valid_hz': list(self.frequencies), 'rows': rows}

    def _compute(self, request_id, candidate, *, verification, max_native_evaluations):
        self.calls.append(('verify' if verification else 'evaluate', request_id))
        if self._path('completed', request_id).is_file():
            return read_yaml(self._path('completed', request_id))
        if request_id in self.crash_before:
            self.crash_before.discard(request_id)
            raise RuntimeError('fake crash before any native work')
        write_yaml(self._path('started', request_id), {'request_id': request_id, 'candidate_id': candidate['candidate_id']})
        if self.gate is not None:
            self.gate.wait(timeout=60)
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        tiles = candidate['payload']['conductor_ids']
        native_run_id = f'fake-native-{request_id}'
        receipt = {'engine': 'fake-cube-stub', 'native_run_id': native_run_id, 'output_dir': str(self.root / native_run_id),
                   'binding': {'request_id': request_id, 'candidate_id': candidate['candidate_id'], 'mask_key': candidate['mask_key']},
                   'note': 'fabricated; not antenna evidence'}
        suspect = candidate.get('experiment_id') in self.window_suspect
        spent = min(2, max_native_evaluations) if verification else 1
        result = {'request_id': request_id, 'status': 'failed' if suspect else 'completed',
                  'samples': [] if suspect else fake_samples(tiles, self.frequencies), 'elapsed_seconds': 0.5, 'native_receipt': receipt,
                  'error': 'WINDOW_SUSPECT: fabricated tail indicator above the gate' if suspect else None,
                  'field_evidence': None if suspect else self._field(candidate['candidate_id'], tiles, native_run_id),
                  'native_evaluations': spent}
        if verification:
            result['qualification'] = {'passed': self.qualification_passed and not suspect, 'reason': 'fake verdict (software only)', 'variants': []}
        write_yaml(self._path('completed', request_id), result)
        return result

    def evaluate(self, request_id, candidate, *, timeout_seconds, max_native_evaluations=1):
        return self._compute(request_id, candidate, verification=False, max_native_evaluations=max_native_evaluations)

    def verify(self, request_id, candidate, *, timeout_seconds, max_native_evaluations):
        return self._compute(request_id, candidate, verification=True, max_native_evaluations=max_native_evaluations)

    def reconcile(self, request_id, candidate=None):
        if self._path('completed', request_id).is_file():
            return {'status': 'completed', 'result': read_yaml(self._path('completed', request_id))}
        if self._path('started', request_id).is_file():
            return {'status': 'unknown'}
        return {'status': 'never_started'}


class FieldCitingModel(ScriptedSelectionModel):
    """Deterministic selector that cites a current-parent ``fe:`` row of the chosen edit's region when one is offered."""

    def select(self, *, model, system, user, schema, seed, output_tokens, context_tokens, timeout_seconds, request_id=None):
        self.calls.append({'model': model, 'seed': seed, 'characters': len(user), 'request_id': request_id})
        experiment = schema['properties']['experiment_id']['enum'][0]
        refs = schema['properties']['evidence_refs']['items']['enum']
        region = region_of(experiment.partition(':')[2])
        cited = [ref for ref in refs if ref.startswith('fe:') and f':{region}:' in ref][:1] or refs[:1]
        content = '{"experiment_id": "%s", "evidence_refs": ["%s"], "explanation": "fake selector hypothesis"}' % (experiment, cited[0])
        return {'content': content, 'done_reason': 'stop', 'model': model, 'elapsed_seconds': 0.0, 'prompt_tokens': None, 'output_tokens': None}


def fake_adapters(spec, root, *, runtime=None):
    """Factory with the worker's ``factory(spec, root, runtime=…)`` signature (tests only).

    ``runtime['numerics']['fake_delay_seconds']`` keeps a child session alive long
    enough for lock and liveness checks.
    """
    numerics = (runtime or {}).get('numerics') or {}
    delay = float(numerics.get('fake_delay_seconds', 0) or 0)
    model = FieldCitingModel(spec['model']['name']) if spec['arm'] == 'model' else None
    return {'catalogue': FakeCubeCatalogue(spec), 'evaluator': FakeCubeEvaluator(spec, root, delay_seconds=delay), 'model': model}
