"""Configured Ollama drives bounded native Metamaterial experiments.

This explicit sampled-matching profile does not relax the general ADO protocol.
The worker owns physics, CUDA reservation, deadlines and final CPU verification.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import threading
import time

from metaclaw_core.ado.ollama import ModelIntervention
from metaclaw_core import yaml_io, yaml_wire

TERMINAL = {'complete', 'cancelled', 'failed', 'failed_model', 'interrupted'}
NATIVE_FIELDS = {'contract', 'tile_ids', 'allowed_faces', 'seconds', 'candidates_per_review', 'maximum_changed_tiles'}
SAVED_RUN_SCHEMA = 'metaclaw.surface3d-ado.saved-run/1'
MAX_SAVED_RUN_BYTES = 16 * 1024 * 1024


def _saved_row(value, run_id):
    """Structural recovery only; recorded native RF is not re-qualified here."""
    if (not isinstance(value, dict) or value.get('id') != run_id
            or type(value.get('revision')) is not int or value['revision'] < 0
            or not isinstance(value.get('status'), str) or not value['status']
            or not isinstance(value.get('request'), dict)
            or not (NATIVE_FIELDS | {'model', 'goal'}) <= value['request'].keys()
            or not isinstance(value.get('decisions'), list)
            or value.get('worker_job') is not None and not isinstance(value['worker_job'], dict)
            or value.get('result') is not None and not isinstance(value['result'], dict)):
        raise ValueError('Invalid saved Metamaterial ADO record')
    return value


def _read_saved_run(path):
    envelope = yaml_io.read_yaml(path, max_bytes=MAX_SAVED_RUN_BYTES)
    if (not isinstance(envelope, dict) or set(envelope) != {'schema', 'run'}
            or envelope['schema'] != SAVED_RUN_SCHEMA):
        raise ValueError('Unsupported saved Metamaterial ADO format')
    return _saved_row(envelope['run'], path.stem)


def _write_saved_run(path, row, *, overwrite=False):
    _saved_row(row, path.stem)
    yaml_io.write_yaml(path, {'schema': SAVED_RUN_SCHEMA, 'run': row},
                       overwrite=overwrite, max_bytes=MAX_SAVED_RUN_BYTES)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def _catalog_time(value):
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return (value, parsed.timestamp()) if parsed.tzinfo is not None else (None, 0)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None, 0


def _catalog_page(query):
    query = {} if query is None else query
    if not isinstance(query, dict) or set(query) - {'limit', 'before'}:
        raise ValueError('Invalid saved-run catalog query')
    limit = query.get('limit', 20)
    if isinstance(limit, str) and re.fullmatch('[0-9]{1,2}', limit):
        limit = int(limit)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError('Saved-run limit must be between 1 and 50')
    before = query.get('before')
    if before is not None and (not isinstance(before, str) or not re.fullmatch('[a-f0-9]{32}', before)):
        raise ValueError('Invalid saved-run catalog cursor')
    return limit, before


def allowed_path(parts, method):
    if parts == ['status']:
        return method == 'GET'
    if parts == ['runs']:
        return method in {'GET', 'POST'}
    if len(parts) not in (2, 3) or parts[0] != 'runs' or not re.fullmatch('[a-f0-9]{32}', parts[1]):
        return False
    return (len(parts) == 2 and method == 'GET' or len(parts) == 3 and parts[2] == 'cancel' and method == 'POST')


def worker_endpoint():
    from simulation.antenna_proxy import DEFAULT_ANTENNA_SOLVER_URL, _upstream_address
    endpoint = os.environ.get('ANTENNA_SOLVER_URL', DEFAULT_ANTENNA_SOLVER_URL)
    _upstream_address(endpoint)
    return endpoint


def worker_request(endpoint, path, body=None):
    from simulation.antenna_proxy import AntennaProxy, _upstream_address
    host, port = _upstream_address(endpoint)
    response = AntennaProxy(endpoint, timeout_seconds=10)._fetch(host, port, '/surface3d/ado/' + path,
        None if body is None else yaml_wire.encode_payload(body), method='GET' if body is None else 'POST')
    try:
        value = yaml_wire.decode_body(response.get_data(), content_type=response.content_type,
                                     max_bytes=yaml_wire.MAX_RESPONSE_BYTES)
    except (ValueError, UnicodeError) as exc:
        raise ValueError('PNGF ADO worker returned invalid data') from exc
    if response.status_code >= 400:
        raise ValueError(value.get('error') or value.get('message') or 'PNGF ADO worker is unavailable')
    return value


# Retained real tile reviews measured 7.8k-9.3k prompt tokens (2026-10-23), so
# 8192 could not hold prompt plus the 1024-token reply.
TILES_CONTEXT_TOKENS = 16384


def proposal_schema(batch, changed, *, addable=None, removable=None):
    tiles = {'type': 'array', 'maxItems': changed, 'uniqueItems': True,
             'items': {'type': 'string', 'pattern': '^(front|back|left|right|top):[0-9]+:[0-9]+$'}}
    added, removed = deepcopy(tiles), deepcopy(tiles)
    if addable is not None:
        added['items'] = {'enum': sorted(addable)} if addable else {'type': 'string'}
        added['maxItems'] = changed if addable else 0
    if removable is not None:
        removed['items'] = {'enum': sorted(removable)} if removable else {'type': 'string'}
        removed['maxItems'] = changed if removable else 0
    candidate = {'type': 'object', 'additionalProperties': False,
                 'required': ['add_tiles', 'remove_tiles'], 'properties': {'add_tiles': added, 'remove_tiles': removed}}
    if addable is not None and removable is not None:
        # Each edit direction is explicit. The model selects the actual tiles;
        # no controller-generated design or random fallback is introduced.
        choices = []
        if addable:
            choices.append({**candidate, 'properties': {'add_tiles': {**added, 'minItems': 1}, 'remove_tiles': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 0}}})
        if removable:
            choices.append({**candidate, 'properties': {'add_tiles': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 0}, 'remove_tiles': {**removed, 'minItems': 1}}})
        if not choices:
            raise ValueError('The selected design has no mutable copper tiles')
        candidate = {'oneOf': choices}
    return {'type': 'object', 'additionalProperties': False, 'required': ['candidates', 'reason'],
            'properties': {'reason': {'type': 'string', 'minLength': 1, 'maxLength': 256},
                'candidates': {'type': 'array', 'minItems': 1, 'maxItems': batch,
                    'items': candidate}}}


def validate_model_proposal(proposal, *, batch, changed, addable, removable):
    if set(proposal) != {'candidates', 'reason'}:
        raise ValueError('Model proposal must contain only candidates and reason')
    reason = proposal['reason']
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 256:
        raise ValueError('Model proposal reason must contain 1 to 256 characters')
    candidates = proposal['candidates']
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= batch:
        raise ValueError('Model proposal candidate count exceeds the authorized review size')
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate) != {'add_tiles', 'remove_tiles'}:
            raise ValueError('Each model candidate must contain only add_tiles and remove_tiles')
        added, removed = candidate['add_tiles'], candidate['remove_tiles']
        if not isinstance(added, list) or not isinstance(removed, list) or bool(added) == bool(removed):
            raise ValueError('Each model candidate must edit in exactly one direction')
        edits, allowed = (added, addable) if added else (removed, removable)
        if len(edits) > changed or any(not isinstance(tile, str) or tile not in allowed for tile in edits):
            raise ValueError('Model proposal contains an oversized or unauthorized copper edit')
        if len(set(edits)) != len(edits):
            raise ValueError('Model proposal contains a repeated copper edit')


def distinct_batch_contract(batch, changed, *, addable, removable, evaluated_edits=()):
    """Reply contract v4: a compact message schema and the exact provider format.

    Each candidate position has its own first_tile choices, so two positions of
    one reply cannot open with the same tile. While enough untouched tiles
    remain, first_tile is also a tile that no already evaluated edit of this
    incumbent used in that direction, so a reply inside the grammar cannot be
    one of those edits in any tile order. Every other tile of an edit keeps its
    complete domain. A grammar cannot compare whole sets within one reply or
    physical edge masks; CopperLayouts.classify decides those.
    """
    if not addable and not removable:
        raise ValueError('The selected design has no mutable copper tiles')
    used_add = {tile for edit in evaluated_edits for tile in edit['add_tiles']}
    used_remove = {tile for edit in evaluated_edits for tile in edit['remove_tiles']}
    opening = sorted(addable - used_add) + sorted(removable - used_remove)
    history_enforced = len(opening) >= batch
    if not history_enforced:
        opening = sorted(addable) + sorted(removable)
    slots = min(batch, len(opening))
    unused = {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 0}

    def others(domain):
        return deepcopy(unused) if changed == 1 else {
            'type': 'array', 'items': {'enum': sorted(domain)}, 'maxItems': changed - 1}

    def candidate(choices):
        def variant(first, kind):
            return {'type': 'object', 'additionalProperties': False,
                    'required': ['first_tile', 'add_tiles', 'remove_tiles'],
                    'properties': {'first_tile': {'enum': first},
                                   'add_tiles': {'$ref': '#/$defs/' + ('more_added' if kind == 'add' else 'unused')},
                                   'remove_tiles': {'$ref': '#/$defs/' + ('more_removed' if kind == 'remove' else 'unused')}}}
        added = [tile for tile in choices if tile in addable]
        removed = [tile for tile in choices if tile in removable]
        return {'oneOf': ([variant(added, 'add')] if added else []) + ([variant(removed, 'remove')] if removed else [])}

    names = [f'candidate_{number}' for number in range(1, slots + 1)]
    definitions = {'unused': unused}
    if addable:
        definitions['more_added'] = others(addable)
    if removable:
        definitions['more_removed'] = others(removable)

    def reply(members, shared):
        # Positions after the first stay optional: a shorter reply of real
        # designs fits the output budget better than a padded one.
        return {'type': 'object', 'additionalProperties': False, 'required': ['reason', 'candidates'],
                'properties': {'reason': {'type': 'string', 'minLength': 1, 'maxLength': 256},
                    'candidates': {'type': 'object', 'additionalProperties': False, 'required': names[:1],
                                   'properties': members}},
                '$defs': shared}

    tile = {'type': 'string', 'pattern': '^(front|back|left|right|top):[0-9]+:[0-9]+$'}
    rest = {'type': 'array', 'items': tile, 'maxItems': changed - 1, 'uniqueItems': True}
    message = reply({name: {'$ref': '#/$defs/candidate'} for name in names},
                    {'candidate': {'type': 'object', 'additionalProperties': False,
                                   'required': ['first_tile', 'add_tiles', 'remove_tiles'],
                                   'properties': {'first_tile': tile, 'add_tiles': rest, 'remove_tiles': rest}}})
    provider = reply({name: candidate(opening[position::slots]) for position, name in enumerate(names)}, definitions)
    return {'slots': slots, 'message': message, 'format': provider, 'history_enforced': history_enforced}


def normalize_distinct_batch(reply, *, slots, addable, removable):
    """Read the v4 reply as the unchanged add/remove candidates.

    first_tile is a member of its edit. Naming it again in the edit's array is
    the same set, which this contract defines; any other repetition is refused.
    """
    if not isinstance(reply, dict) or set(reply) != {'candidates', 'reason'}:
        raise ValueError('Model proposal must contain only candidates and reason')
    members = reply['candidates']
    names = [f'candidate_{number}' for number in range(1, slots + 1)]
    if not isinstance(members, dict) or not members or not set(members) <= set(names):
        raise ValueError('Model proposal candidate count exceeds the authorized review size')
    candidates = []
    for name in names:
        if name not in members:
            continue
        member = members[name]
        if not isinstance(member, dict) or set(member) != {'first_tile', 'add_tiles', 'remove_tiles'}:
            raise ValueError('Each model candidate must contain only first_tile, add_tiles and remove_tiles')
        first, added, removed = member['first_tile'], member['add_tiles'], member['remove_tiles']
        if (not isinstance(first, str) or not isinstance(added, list) or not isinstance(removed, list)
                or any(not isinstance(tile, str) for tile in added + removed)):
            raise ValueError('Model proposal contains an oversized or unauthorized copper edit')
        if added and removed or first in addable and removed or first in removable and added:
            raise ValueError('Each model candidate must edit in exactly one direction')
        listed = added or removed
        if len(set(listed)) != len(listed):
            raise ValueError('Model proposal contains a repeated copper edit')
        edits = [first] + [tile for tile in listed if tile != first]
        candidates.append({'add_tiles': [] if first in removable else edits,
                           'remove_tiles': edits if first in removable else []})
    return {'candidates': candidates, 'reason': reply['reason']}


def _mirror_permutations(contract):
    """Design-edge permutations for the mirror axes this exact contract proves.

    An axis counts only when the grid, design edges, fixed conductor, material
    boxes and distributed source all map onto themselves. A source directed
    along the axis is left unproven. The claim covers the single-port match.
    """
    try:
        axes, port = contract['axes_m'], contract['port']
        edges = [tuple(edge) for edge in contract['design_edges']]
        fixed = {tuple(edge) for edge in contract['fixed_pec_edges']}
        source = list(port['source_design_edges'])
        index = {edge: i for i, edge in enumerate(edges)}
        if len(axes) != 3 or not source or len(index) != len(edges):
            return {}
        weights = {i: tuple(port[key][position] for key in (
            'current_density_a_per_m2', 'source_current_fractions', 'source_dual_areas_m2', 'voltage_weights_m'))
            for position, i in enumerate(source)}
        boxes = [(tuple(round(float(x), 12) for x in box[:6]), tuple(box[6:])) for box in contract['material_boxes']]

        def overlap(a, b):
            return all(min(a[2*k+1], b[2*k+1]) - max(a[2*k], b[2*k]) > 1e-9 for k in range(3))

        if any(one[1] != other[1] and overlap(one[0], other[0])
               for position, one in enumerate(boxes) for other in boxes[:position]):
            return {}  # Painting order could matter, so no symmetry is claimed.
        proven = {}
        for axis, name in enumerate('xyz'):
            grid, total = axes[axis], axes[axis][0] + axes[axis][-1]
            if (any(abs(low + high - total) > 1e-12 for low, high in zip(grid, reversed(grid)))
                    or any(edges[i][0] == axis for i in source)):
                continue

            def flip(edge):
                value = list(edge)
                value[1 + axis] = len(grid) - 1 - edge[1 + axis] - (1 if edge[0] == axis else 0)
                return tuple(value)

            def flip_box(box):
                bounds = list(box[0])
                bounds[2*axis:2*axis+2] = [round(total - bounds[2*axis+1], 12), round(total - bounds[2*axis], 12)]
                return tuple(bounds), box[1]

            mapped = [index.get(flip(edge)) for edge in edges]
            if (None not in mapped and {flip(edge) for edge in fixed} == fixed
                    and {mapped[i]: weights[i] for i in source} == weights
                    and sorted(map(flip_box, boxes)) == sorted(boxes)):
                proven[name] = mapped
        return proven
    except (KeyError, TypeError, ValueError, IndexError):
        return {}


class CopperLayouts:
    """Physical identities already evaluated in one run, by conductor edge set.

    The native worker uses the same edge mask and stays the final authority.
    A contract without tile edge records is compared by exact tile set, and an
    unproven mirror axis is never treated as an equivalence.
    """
    def __init__(self, contract):
        tiles = contract['tiles']
        self.edges = ({tile['id']: frozenset(tile['edges']) for tile in tiles}
                      if all(isinstance(tile.get('edges'), list) and tile['edges'] for tile in tiles) else None)
        self.mirrors = _mirror_permutations(contract) if self.edges else {}
        self.labels, self.layouts = {}, {}

    def identity(self, tile_ids):
        if self.edges is None:
            return frozenset(tile_ids)
        return frozenset().union(*(self.edges[tile] for tile in tile_ids))

    def record(self, tile_ids, label):
        identity = self.identity(tile_ids)
        self.labels.setdefault(identity, label)
        self.layouts.setdefault(identity, frozenset(tile_ids))

    def record_batch(self, parent, candidates, sequence):
        for number, edit in enumerate(candidates, 1):
            self.record((parent | set(edit['add_tiles'])) - set(edit['remove_tiles']), f'review {sequence} candidate {number}')

    def edits_from(self, parent, changed):
        """Evaluated layouts that one legal edit of this parent would repeat."""
        edits = []
        for identity, layout in self.layouts.items():
            added, removed = sorted(layout - parent), sorted(parent - layout)
            if bool(added) != bool(removed) and len(added) + len(removed) <= changed:
                edits.append({'layout': self.labels[identity], 'add_tiles': added, 'remove_tiles': removed})
        return edits

    def classify(self, candidates, parent):
        base, batch, rows = self.identity(parent), {}, []
        for number, candidate in enumerate(candidates, 1):
            identity = self.identity((parent | set(candidate['add_tiles'])) - set(candidate['remove_tiles']))
            row = {'candidate': number, 'disposition': 'fresh', 'matches': None}
            if identity == base:
                row.update(disposition='unchanged_copper', matches='incumbent')
            elif identity in batch:
                row.update(disposition='repeats_batch_candidate', matches=batch[identity])
            elif identity in self.labels:
                row.update(disposition='already_evaluated', matches=self.labels[identity])
            else:
                for axis, mapped in self.mirrors.items():
                    image = frozenset(mapped[edge] for edge in identity)
                    if image in batch or image in self.labels:
                        row.update(disposition='mirror_image', matches=batch.get(image) or self.labels[image], axis=axis)
                        break
            if row['disposition'] == 'fresh':
                batch[identity] = f'candidate {number}'
            rows.append(row)
        return rows


# Listing every evaluated edit would outgrow the prompt; the provider format
# still uses all of them. last_review carries its own edits separately.
EVALUATED_EDIT_TILES_IN_PROMPT = 256


def bounded_edit_list(edits, *, omit=()):
    candidates = [edit for edit in reversed(edits) if (edit['add_tiles'], edit['remove_tiles']) not in omit]
    listed, tiles = [], 0
    for edit in candidates:
        tiles += len(edit['add_tiles']) + len(edit['remove_tiles'])
        if tiles > EVALUATED_EDIT_TILES_IN_PROMPT:
            break
        listed.append(edit)
    return listed, len(candidates) - len(listed)


class MetamaterialAdoRuntime:
    def __init__(self, root, *, model_factory, transport=worker_request, endpoint=worker_endpoint, poll_seconds=.5):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.model_factory, self.transport, self.endpoint = model_factory, transport, endpoint
        self.poll_seconds = poll_seconds
        self.lock = threading.RLock()
        self.runs, self.stops, self.threads = {}, {}, {}
        run_ids = {path.stem for extension in ('*.yaml', '*.json') for path in self.root.glob(extension)
                   if re.fullmatch('[a-f0-9]{32}', path.stem)}
        for run_id in sorted(run_ids):
            path = self.root / (run_id + '.yaml')
            try:
                if not path.exists():
                    # Import only when canonical state is absent. Original
                    # bytes and revisions remain untouched, even for active runs.
                    legacy = path.with_suffix('.json')
                    row = _saved_row(yaml_io.read_yaml(legacy, max_bytes=MAX_SAVED_RUN_BYTES), run_id)
                    try:
                        _write_saved_run(path, row)
                    except FileExistsError:
                        pass  # A concurrent creator won; read its canonical file.
                row = _read_saved_run(path)
                self.runs[row['id']] = row
                if row['status'] not in TERMINAL:
                    self._update(row['id'], status='interrupted', model_state='stopped',
                        error='Runtime restarted. No model work was resumed; the native worker remains bounded by its recorded deadline. Start a new run after it is idle.')
            except (ValueError, OSError, KeyError, TypeError):
                continue

    def _update(self, run_id, **changes):
        with self.lock:
            row = deepcopy(self.runs[run_id])
            row.update(deepcopy(changes))
            row['revision'] += 1
            row['updated_at'] = stamp()
            path = self.root / (run_id + '.yaml')
            _write_saved_run(path, row, overwrite=True)
            self.runs[run_id] = row
            return self.snapshot(run_id)

    def snapshot(self, run_id):
        with self.lock:
            row = deepcopy(self.runs[run_id])
            row.pop('_worker_endpoint', None)
            return row

    def status(self):
        value = self.transport(self.endpoint(), 'status')
        catalog = self.catalog({'limit': 32})
        return {**value, 'runs': catalog['runs'], 'run_catalog_supported': True,
                'next_cursor': catalog['next_cursor'], 'latestRunId': catalog['latestJobId']}

    def catalog(self, query=None):
        """Saved runtime metadata remains browsable without contacting a worker or model."""
        limit, before = _catalog_page(query)
        with self.lock:
            rows = sorted(self.runs.values(), key=lambda row: (_catalog_time(row.get('created_at'))[1], row['id']), reverse=True)
            if before is not None:
                offset = next((i + 1 for i, row in enumerate(rows) if row['id'] == before), None)
                if offset is None:
                    raise ValueError('Saved-run cursor is unavailable; refresh the catalog')
            else:
                offset = 0
            summaries, size = [], 0
            for row in rows[offset:offset + limit]:
                worker = row.get('worker_job') or {}
                request = row['request']
                summary = {'id': row['id'], 'jobId': row['id'], 'status': row['status'],
                    'created_at': _catalog_time(row.get('created_at'))[0],
                    'updated_at': _catalog_time(row.get('updated_at'))[0],
                    'result_available': isinstance(row.get('result'), dict),
                    'preview_available': isinstance(worker.get('preview'), dict),
                    'request': {key: deepcopy(request[key]) for key in ('contract', 'tile_ids', 'allowed_faces',
                        'seconds', 'candidates_per_review', 'maximum_changed_tiles', 'model', 'goal')}}
                entry_size = len(yaml_io.dumps(summary).encode('utf-8'))
                if size + entry_size > 6 * 1024 * 1024:
                    if not summaries:
                        raise ValueError('Saved-run metadata exceeds the catalog response budget')
                    break
                summaries.append(summary)
                size += entry_size
            more = offset + len(summaries) < len(rows)
            return {'schema': 'metaclaw.surface3d-run-catalog/1', 'mode': 'ado', 'runs': summaries,
                    'next_cursor': summaries[-1]['id'] if more and summaries else None,
                    'activeJobId': next((row['id'] for row in rows if row['status'] not in TERMINAL), None),
                    'latestJobId': rows[0]['id'] if rows else None}

    def start(self, request):
        if not isinstance(request, dict) or set(request) != NATIVE_FIELDS | {'model', 'goal'}:
            raise ValueError('Supply the selected matrix design, model and bounded ADO parameters')
        for key, maximum in [('model', 256), ('goal', 4000)]:
            if not isinstance(request[key], str) or not 1 <= len(request[key].strip()) <= maximum:
                raise ValueError('ADO ' + key + ' is required and must fit its limit')
        endpoint = self.endpoint()
        client, target = self.model_factory()
        if request['model'] not in {row['name'] for row in client.models()}:
            raise ValueError('The selected Ollama model is not installed on this execution target')
        native = {key: deepcopy(request[key]) for key in NATIVE_FIELDS}
        native['tile_ids'] = sorted(native['tile_ids'])
        face_order = list(dict.fromkeys(tile['face'] for tile in native['contract']['tiles']))
        if len(set(native['allowed_faces'])) != len(native['allowed_faces']) or not set(native['allowed_faces']) <= set(face_order):
            raise ValueError('Select distinct supported copper faces')
        native['allowed_faces'] = [face for face in face_order if face in native['allowed_faces']]
        request = {**deepcopy(request), **native}
        with self.lock:
            if any(row['status'] not in TERMINAL for row in self.runs.values()):
                raise ValueError('An ADO run is already active; stop it before starting another')
            worker = self.transport(endpoint, 'jobs', native)
            run_id = worker['jobId']
            if not re.fullmatch('[a-f0-9]{32}', run_id) or worker['request'] != native:
                if re.fullmatch('[a-f0-9]{32}', run_id):
                    try:
                        self.transport(endpoint, 'jobs/' + run_id + '/cancel', {})
                    except (ValueError, OSError):
                        pass
                raise ValueError('Native worker did not bind the exact submitted ADO design')
            self.runs[run_id] = {'id': run_id, 'revision': 0, 'created_at': stamp(),
                'status': 'queued', 'request': deepcopy(request), 'worker_job': worker,
                'result': None, 'model_state': 'waiting_for_native_feedback', 'error': None,
                'decisions': [], 'metric_limits': worker.get('metric_limits', []),
                'execution_target': target, '_worker_endpoint': endpoint}
            self.stops[run_id] = threading.Event()
            self._update(run_id)
            thread = threading.Thread(target=self._drive, args=(run_id, client), daemon=True)
            self.threads[run_id] = thread
            thread.start()
            return self.snapshot(run_id)

    def _drive(self, run_id, client):
        row = self.runs[run_id]
        endpoint, request = row['_worker_endpoint'], row['request']
        reviewed, model_error = 0, None
        rejected = {}
        rejection_feedback = last_batch = layouts = None
        totals = {'returned': 0, 'submitted': 0, 'repeated': 0, 'refused': 0}
        stop = self.stops[run_id]
        try:
            while True:
                worker = self.transport(endpoint, 'jobs/' + run_id)
                if worker.get('jobId') != run_id or worker.get('request') != {k: request[k] for k in NATIVE_FIELDS}:
                    raise ValueError('Native ADO job identity changed')
                status = worker['status']
                self._update(run_id, worker_job=worker, status='cancelling' if stop.is_set() and status not in TERMINAL else status)
                if status in {'complete', 'cancelled', 'failed'}:
                    result = self.transport(endpoint, 'jobs/' + run_id + '/result') if worker.get('result_available') else None
                    self._update(run_id, status='failed_model' if model_error else status, result=result,
                        model_state='stopped' if model_error or stop.is_set() or status == 'failed' else 'complete',
                        error=model_error or (worker.get('message') if status == 'failed' else None))
                    return
                if stop.is_set():
                    time.sleep(self.poll_seconds)
                    continue
                sequence = worker.get('review_sequence', 0)
                if status == 'awaiting_proposal' and sequence > reviewed:
                    remaining = worker.get('progress', {}).get('remaining_seconds', 0)
                    if remaining <= 1:
                        self.transport(endpoint, 'jobs/' + run_id + '/finish', {})
                        time.sleep(self.poll_seconds)
                        continue
                    contract = request['contract']
                    reserved = set(contract.get('blocked_tiles', [])) | set(contract.get('fixed_signal_tiles', []))
                    reserved.update(contract.get('feed_geometry', {}).get('reserved_surface_tiles', []))
                    mutable = {tile['id'] for tile in contract['tiles'] if tile['face'] in request['allowed_faces']} - reserved
                    copper = set(worker['incumbent']['tile_ids'])
                    addable, removable = mutable - copper, mutable & copper
                    if layouts is None:
                        layouts = CopperLayouts(contract)
                        layouts.record(request['tile_ids'], 'submitted baseline')
                        if copper == set(request['tile_ids']):
                            # An unchanged baseline incumbent was the parent of every earlier edit.
                            for earlier in row['decisions']:
                                if earlier.get('status') == 'accepted':
                                    layouts.record_batch(copper, earlier['proposal']['candidates'], earlier['review_sequence'])
                    layouts.record(copper, worker['incumbent'].get('candidate_id', 'incumbent'))
                    for measured in (worker.get('last_review') or {}).get('candidates', []):
                        if 'tile_ids' in measured:
                            layouts.record(measured['tile_ids'], measured['candidate_id'])
                    evaluated_edits = layouts.edits_from(copper, request['maximum_changed_tiles'])
                    reply_contract = distinct_batch_contract(request['candidates_per_review'], request['maximum_changed_tiles'],
                        addable=addable, removable=removable, evaluated_edits=evaluated_edits)
                    domains = {}
                    for face in request['allowed_faces']:
                        tiles = [tile for tile in contract['tiles'] if tile['face'] == face]
                        us, vs = sorted({t['u'] for t in tiles}), sorted({t['v'] for t in tiles})
                        domains[face] = {'u': us, 'v': vs} if len(tiles) == len(us)*len(vs) else {'ids': [t['id'] for t in tiles]}
                    def feedback(candidate):
                        if not candidate:
                            return None
                        return {k: candidate[k] for k in ('candidate_id', 'status', 'selection_score', 'error', 'add_tiles', 'remove_tiles') if k in candidate} | {
                            'targets': [{k: target[k] for k in ('target_hz', 'center_s11_db', 'sampled_matching_target_met', 'score') if k in target}
                                        for target in candidate.get('target_reports', [])]}
                    incumbent = feedback(worker.get('incumbent'))
                    if incumbent:
                        incumbent['tile_ids'] = worker['incumbent']['tile_ids']
                    last_review = worker.get('last_review')
                    prior_feedback = None if not last_review else {
                        'review_sequence': last_review['review_sequence'], 'parent_id': last_review['parent_id'],
                        'candidates': [feedback(candidate) for candidate in last_review['candidates']]}
                    shown = [] if not last_review or last_review['parent_id'] != worker['incumbent'].get('candidate_id') else [
                        (sorted(edit['add_tiles']), sorted(edit['remove_tiles'])) for edit in last_review['candidates']
                        if 'add_tiles' in edit and 'remove_tiles' in edit]
                    listed_edits, unlisted_edits = bounded_edit_list(evaluated_edits, omit=shown)
                    evidence = {'task': 'Propose bounded physical copper tile changes to the current incumbent. All candidates are independent edits of this same incumbent. Use neighboring tiles to keep one connected radiator. Never change feed, support, matrix or targets. No random GA fallback.',
                        'goal': request['goal'], 'profile': 'Metamaterial sampled matching only',
                        'tile_pitch_mm': .5, 'tile_id_format': 'face:u:v', 'allowed_tile_domains': domains,
                        'protected_tiles': sorted(reserved),
                        'incumbent': incumbent, 'last_review': prior_feedback, 'review_sequence': sequence,
                        'already_evaluated_edits': listed_edits, 'already_evaluated_edits_not_listed': unlisted_edits,
                        'mirror_axes': sorted(layouts.mirrors), 'previous_batch': last_batch,
                        'previous_proposal_rejection': rejection_feedback,
                        'maximum_add_plus_remove_per_candidate': request['maximum_changed_tiles'],
                        'maximum_candidates': reply_contract['slots'], 'metric_limits': worker.get('metric_limits', [])}
                    self._update(run_id, status='reviewing_model', model_state='proposing_copper')
                    try:
                        proposal, receipt = client.propose(role='geometry', model=request['model'], evidence=evidence,
                            schema=reply_contract['message'], format_schema=reply_contract['format'],
                            decision_index=sequence, timeout_seconds=min(120., remaining), context_tokens=TILES_CONTEXT_TOKENS,
                            prompt_profile='metamaterial_tiles_json_v2')
                        if stop.is_set():
                            continue
                        decisions = deepcopy(self.runs[run_id]['decisions'])
                        decision = {'review_sequence': sequence, 'proposal': proposal, 'receipt': receipt, 'at': stamp()}
                        try:
                            proposal = normalize_distinct_batch(proposal, slots=reply_contract['slots'],
                                                                addable=addable, removable=removable)
                            decision['proposal'] = proposal
                            validate_model_proposal(proposal, batch=request['candidates_per_review'],
                                changed=request['maximum_changed_tiles'], addable=addable, removable=removable)
                            dispositions = layouts.classify(proposal['candidates'], copper)
                            fresh = [edit for edit, judged in zip(proposal['candidates'], dispositions)
                                     if judged['disposition'] == 'fresh']
                            counts = {'returned': len(dispositions), 'submitted': 0,
                                      'repeated': len(dispositions) - len(fresh), 'refused': len(fresh)}
                            decision.update(candidate_dispositions=dispositions, candidate_counts=counts)
                            if not fresh:
                                raise ValueError('Repeated physical edge masks: no fresh candidate remains in this batch. ' + '; '.join(
                                    f"candidate {judged['candidate']}: {judged['disposition']} ({judged['matches']})" for judged in dispositions))
                            # Only distinct unevaluated layouts reach the worker, so a
                            # repeat is neither counted nor solved. Its own admission
                            # still checks every submitted edit and edge mask.
                            accepted = self.transport(endpoint, 'jobs/' + run_id + '/proposals',
                                {'review_sequence': sequence, 'candidates': fresh, 'reason': proposal['reason']})
                        except ValueError as exc:
                            rejected[sequence] = rejected.get(sequence, 0) + 1
                            rejection_feedback = {'proposal': proposal, 'reason': str(exc)}
                            for key, value in decision.get('candidate_counts', {}).items():
                                totals[key] += value
                            decisions.append({**decision, 'status': 'rejected', 'reason': str(exc)})
                            self._update(run_id, decisions=decisions[-256:], proposal_totals=totals,
                                         model_state='correcting_rejected_proposal')
                            if rejected[sequence] < 3:
                                continue
                            raise
                        reviewed = sequence
                        rejection_feedback = None
                        # The worker's own skip count stays visible if it knows a
                        # repeat this coordinator did not.
                        skipped = accepted.get('skipped_duplicate_count')
                        skipped = skipped if type(skipped) is int and 0 < skipped <= len(fresh) else 0
                        counts.update(submitted=len(fresh) - skipped, refused=0, repeated=counts['repeated'] + skipped)
                        for key in totals:
                            totals[key] += counts[key]
                        last_batch = {'review_sequence': sequence, **counts, 'skipped_by_worker': skipped,
                                      'repeats': [judged for judged in dispositions if judged['disposition'] != 'fresh']}
                        decision['skipped_by_worker'] = skipped
                        layouts.record_batch(copper, proposal['candidates'], sequence)
                        decisions.append({**decision, 'status': 'accepted'})
                        self._update(run_id, worker_job=accepted, decisions=decisions[-256:], proposal_totals=totals,
                                     model_state='waiting_for_native_feedback')
                    except (ModelIntervention, ValueError, OSError) as exc:
                        model_error = str(exc)
                        self._update(run_id, error=model_error, model_state='failed; finalizing recorded native work')
                        self.transport(endpoint, 'jobs/' + run_id + '/finish', {})
                        reviewed = sequence
                time.sleep(self.poll_seconds)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            try:
                self.transport(endpoint, 'jobs/' + run_id + '/cancel', {})
            except (ValueError, OSError):
                pass
            self._update(run_id, status='failed', error=str(exc), model_state='stopped')

    def cancel(self, run_id):
        with self.lock:
            row = self.runs[run_id]
            if row['status'] in TERMINAL:
                return self.snapshot(run_id)
            self.stops[run_id].set()
            worker = self.transport(row['_worker_endpoint'], 'jobs/' + run_id + '/cancel', {})
            return self._update(run_id, status='cancelling', worker_job=worker)

    def dispatch(self, parts, method, body):
        if not allowed_path(parts, method):
            raise KeyError('Unknown Metamaterial ADO operation')
        if parts == ['status']:
            return self.status()
        if parts == ['runs']:
            return self.catalog(body) if method == 'GET' else self.start(body)
        return self.cancel(parts[1]) if len(parts) == 3 else self.snapshot(parts[1])
