"""Deterministic first-improvement compass search on a named integer lattice.

This module is pure: no clocks, randomness, files, network, models or solvers.
A search state is a small inert mapping and every change is an explicit event,
so a persisted event list can be replayed and each stored ``state_after``
compared exactly. Callers own launching, charging and persistence.

Moves are tried in the declared control order, positive before negative, at
the current integer step. An out-of-bounds move is skipped, never clamped. A
move improves only when its rank tuple is strictly lexicographically smaller
than the incumbent's (an exact total order: no tolerance, so the incumbent rank
strictly decreases and no improvement cycle can exist). The incumbent then
moves, the cursor resets and rejected moves clear. When every move at a step is
rejected the step halves; step zero is convergence. Outcomes with ``rank`` None
(known but not rankable, such as an invalid operating point) never improve the
incumbent. Significance tolerances belong to reporting, never to this order.
"""
from __future__ import annotations

from copy import deepcopy
import math
import re
from typing import Iterable, Mapping, Sequence

EVENT_KINDS = ('start', 'cache_hit', 'skip_bound', 'observe', 'halve', 'converged', 'restart')
STATE_KEYS = ('controls', 'incumbent', 'incumbent_key', 'incumbent_rank', 'incumbent_ref',
              'step', 'cursor', 'rejected', 'converged', 'restarts')
_NAME = re.compile(r'[a-z][a-z0-9_]{0,31}\Z')
_MAX_STEP = 1 << 20


class ReplayMismatch(ValueError):
    """A persisted search event does not reproduce its recorded state."""


def _integer(value, name, *, low=None, high=None):
    if type(value) is not int:
        raise ValueError(f'{name} must be an integer')
    if low is not None and value < low or high is not None and value > high:
        raise ValueError(f'{name} is outside its admitted range')
    return value


class Space:
    """Named dimensions in integer units: ``minimum + index * step`` up to ``maximum``."""

    def __init__(self, dimensions: Sequence[Mapping]):
        if not isinstance(dimensions, (list, tuple)) or not 1 <= len(dimensions) <= 16:
            raise ValueError('One to 16 lattice dimensions required')
        names, spans = [], []
        for item in dimensions:
            if not isinstance(item, Mapping) or not {'name', 'minimum', 'maximum', 'step'} <= set(item):
                raise ValueError('Each dimension requires name, minimum, maximum and step')
            name = item['name']
            if not isinstance(name, str) or not _NAME.fullmatch(name) or name in names:
                raise ValueError('Dimension names must be unique lowercase identifiers')
            low = _integer(item['minimum'], name + '.minimum')
            high = _integer(item['maximum'], name + '.maximum')
            step = _integer(item['step'], name + '.step', low=1)
            if high <= low or (high - low) % step:
                raise ValueError(f'{name} bounds must span a whole number of steps')
            names.append(name)
            spans.append((low, step, (high - low) // step + 1))
        self.names = tuple(names)
        self._spans = dict(zip(names, spans))

    def size(self, name: str) -> int:
        return self._spans[name][2]

    def validate(self, indices) -> dict:
        """Exact in-bounds index mapping; booleans are not integers."""
        if not isinstance(indices, Mapping) or set(indices) != set(self.names):
            raise ValueError('Point requires exactly the lattice dimensions')
        return {name: _integer(indices[name], name, low=0, high=self.size(name) - 1) for name in self.names}

    def contains(self, indices) -> bool:
        return (isinstance(indices, Mapping) and set(indices) == set(self.names)
                and all(type(indices[n]) is int and 0 <= indices[n] < self.size(n) for n in self.names))

    def units(self, indices) -> dict:
        point = self.validate(indices)
        return {name: self._spans[name][0] + point[name] * self._spans[name][1] for name in self.names}

    def indices_from_units(self, units) -> dict:
        if not isinstance(units, Mapping) or set(units) != set(self.names):
            raise ValueError('Units require exactly the lattice dimensions')
        result = {}
        for name in self.names:
            low, step, count = self._spans[name]
            value = _integer(units[name], name)
            if (value - low) % step or not 0 <= (value - low) // step < count:
                raise ValueError(f'{name} is not an admitted lattice value')
            result[name] = (value - low) // step
        return result

    def key(self, indices) -> str:
        """Stable identity in integer units, e.g. ``cq_ff=450;lq_ph=960``."""
        units = self.units(indices)
        return ';'.join(f'{name}={units[name]}' for name in self.names)


def _rank(value, name='rank'):
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f'{name} must be a nonempty numeric sequence or None')
    result = []
    for item in value:
        if type(item) not in (int, float) or not math.isfinite(item):
            raise ValueError(f'{name} requires finite numbers')
        result.append(item)
    return result


def improves(candidate, incumbent) -> bool:
    """Strict lexicographic improvement: an exact, transitive total order on finite tuples."""
    candidate, incumbent = _rank(candidate, 'candidate rank'), _rank(incumbent, 'incumbent rank')
    if candidate is None:
        return False
    if incumbent is None:
        return True
    if len(candidate) != len(incumbent):
        raise ValueError('Rank tuples must have equal length')
    return candidate < incumbent


def moves(state: Mapping) -> list[list]:
    return [[name, direction] for name in state['controls'] for direction in (1, -1)]


def _cursor_index(state):
    cursor = state['cursor']
    return 2 * cursor['pos'] + (0 if cursor['dir'] == 1 else 1)


def _cursor(index):
    return {'pos': index // 2, 'dir': 1 if index % 2 == 0 else -1}


def validate_state(space: Space, state) -> dict:
    """Closed, internally consistent state; rejected moves equal the tried prefix."""
    if not isinstance(state, Mapping) or set(state) != set(STATE_KEYS):
        raise ValueError('Search state requires exactly ' + ', '.join(STATE_KEYS))
    controls = state['controls']
    if (not isinstance(controls, list) or not controls or len(set(controls)) != len(controls)
            or any(name not in space.names for name in controls)
            or controls != [name for name in space.names if name in controls]):
        raise ValueError('Search controls must be unique lattice names in declared order')
    incumbent = space.validate(state['incumbent'])
    if state['incumbent_key'] != space.key(incumbent):
        raise ValueError('Incumbent key does not identify the incumbent point')
    _rank(state['incumbent_rank'], 'incumbent_rank')
    if state['incumbent_ref'] is not None and not isinstance(state['incumbent_ref'], str):
        raise ValueError('Incumbent reference must be a string or None')
    _integer(state['step'], 'step', low=0, high=_MAX_STEP)
    _integer(state['restarts'], 'restarts', low=0, high=_MAX_STEP)
    if type(state['converged']) is not bool or state['converged'] and state['step'] != 0:
        raise ValueError('Only a zero-step search can be converged')
    cursor = state['cursor']
    if (not isinstance(cursor, Mapping) or set(cursor) != {'pos', 'dir'} or cursor['dir'] not in (1, -1)
            or type(cursor['dir']) is not int):
        raise ValueError('Cursor requires integer pos and dir +1/-1')
    index = _integer(cursor['pos'], 'cursor.pos', low=0, high=len(controls)) * 2 + (0 if cursor['dir'] == 1 else 1)
    if index > 2 * len(controls) or cursor['pos'] == len(controls) and cursor['dir'] != 1:
        raise ValueError('Cursor lies beyond the move list')
    expected = sorted(moves(state)[:index])
    if state['rejected'] != expected:
        raise ValueError('Rejected moves must equal the tried prefix of the current step')
    return deepcopy(dict(state))


def initial_state(space: Space, *, controls: Iterable[str], incumbent, incumbent_rank,
                  step: int, incumbent_ref: str | None = None) -> dict:
    names = list(controls)
    ordered = [name for name in space.names if name in names]
    if len(ordered) != len(names) or len(set(names)) != len(names):
        raise ValueError('Controls must be unique lattice dimension names')
    point = space.validate(incumbent)
    state = {'controls': ordered, 'incumbent': point, 'incumbent_key': space.key(point),
             'incumbent_rank': _rank(incumbent_rank, 'incumbent_rank'), 'incumbent_ref': incumbent_ref,
             'step': _integer(step, 'step', low=1, high=_MAX_STEP), 'cursor': _cursor(0),
             'rejected': [], 'converged': False, 'restarts': 0}
    return validate_state(space, state)


def candidate_point(state: Mapping) -> dict | None:
    """The next move's point; may lie out of bounds (callers skip, never clamp)."""
    index = _cursor_index(state)
    options = moves(state)
    if state['converged'] or state['step'] == 0 or index >= len(options):
        return None
    name, direction = options[index]
    point = dict(state['incumbent'])
    point[name] = point[name] + direction * state['step']
    return point


def next_action(space: Space, state: Mapping, cache: Mapping) -> dict | None:
    """Deterministic next event, or ``launch`` for an unknown in-bounds point.

    ``cache`` maps point keys to known outcomes ``{'rank': list|None, 'ref': str|None}``.
    Unknown outcomes (interrupted or not launched) must not be in the cache.
    """
    if state['converged']:
        return None
    if state['step'] == 0:
        return {'kind': 'converged'}
    point = candidate_point(state)
    if point is None:
        return {'kind': 'halve'}
    if not space.contains(point):
        return {'kind': 'skip_bound', 'point': point}
    key = space.key(point)
    if key in cache:
        outcome = cache[key]
        return {'kind': 'cache_hit', 'point': point, 'outcome': {'rank': _rank(outcome.get('rank')),
                                                                 'ref': outcome.get('ref')}}
    return {'kind': 'launch', 'point': point, 'key': key}


def step(space: Space, state: Mapping, event: Mapping) -> dict:
    """Apply one explicit event to a validated state and return the new state."""
    current = validate_state(space, state)
    kind = event.get('kind') if isinstance(event, Mapping) else None
    if kind not in EVENT_KINDS or kind == 'start':
        raise ValueError('Unsupported search transition')
    if kind == 'restart':
        if not current['converged']:
            raise ValueError('Only a converged search can restart')
        current.update(step=_integer(event.get('step'), 'restart step', low=1, high=_MAX_STEP),
                       converged=False, cursor=_cursor(0), rejected=[], restarts=current['restarts'] + 1)
        return validate_state(space, current)
    if kind == 'converged':
        if current['converged'] or current['step'] != 0:
            raise ValueError('Convergence requires an unconverged zero-step search')
        current['converged'] = True
        return validate_state(space, current)
    if current['converged'] or current['step'] == 0:
        raise ValueError('A converged or zero-step search has no further moves')
    index = _cursor_index(current)
    options = moves(current)
    if kind == 'halve':
        if index < len(options):
            raise ValueError('Step halving requires every move at this step to be rejected')
        current.update(step=current['step'] // 2, cursor=_cursor(0), rejected=[])
        return validate_state(space, current)
    expected = candidate_point(current)
    if expected is None or event.get('point') != expected:
        raise ValueError('Event point differs from the deterministic next move')
    move = options[index]
    if kind == 'skip_bound':
        if space.contains(expected):
            raise ValueError('An in-bounds move cannot be skipped')
        improved, outcome = False, None
    else:
        if not space.contains(expected):
            raise ValueError('An out-of-bounds move cannot be evaluated')
        outcome = event.get('outcome')
        if not isinstance(outcome, Mapping) or set(outcome) != {'rank', 'ref'}:
            raise ValueError('Observed outcome requires exactly rank and ref')
        improved = improves(outcome['rank'], current['incumbent_rank'])
    if improved:
        current.update(incumbent=dict(expected), incumbent_key=space.key(expected),
                       incumbent_rank=_rank(outcome['rank']), incumbent_ref=outcome['ref'],
                       cursor=_cursor(0), rejected=[])
    else:
        current.update(cursor=_cursor(index + 1), rejected=sorted(current['rejected'] + [move]))
    return validate_state(space, current)


def advance(space: Space, state: Mapping, cache: Mapping, *, restart_step: int | None = None,
            restart_used: bool = False, limit: int = 100_000):
    """Apply free events until a launch or termination.

    Returns ``(state, events, action, restart_used)`` where ``action`` is the
    ``launch`` action or None when the search terminated. A restart is admitted
    once per call segment; a second convergence without a new launch ends the
    search, so a restarted search can never loop over cached points forever.
    """
    current, events = validate_state(space, state), []
    for _ in range(limit):
        action = next_action(space, current, cache)
        if action is None:
            if restart_step is None or restart_used:
                return current, events, None, restart_used
            action, restart_used = {'kind': 'restart', 'step': restart_step}, True
        if action['kind'] == 'launch':
            return current, events, action, restart_used
        current = step(space, current, action)
        events.append(action)
    raise RuntimeError('Search event limit exceeded without a launch or termination')


def dry_run(space: Space, state: Mapping, cache: Mapping, *, restart_step: int | None = None) -> str | None:
    """Key of the first uncharged launch, or None when the plan is exhausted."""
    _, _, action, _ = advance(space, state, cache, restart_step=restart_step)
    return None if action is None else action['key']


def replay(space: Space, events: Sequence[Mapping]) -> dict:
    """Re-derive every state from ``start`` and require exact stored equality."""
    if not events:
        raise ReplayMismatch('A search history requires a start event')
    state = None
    for index, record in enumerate(events):
        kind = record.get('kind')
        if (kind == 'start') != (index == 0):
            raise ReplayMismatch('Exactly one leading start event is required')
        try:
            if kind == 'start':
                state = validate_state(space, record['start_state'])
            else:
                state = step(space, state, record)
        except (KeyError, ValueError) as exc:
            raise ReplayMismatch(f'Search event {index + 1} cannot be applied: {exc}') from exc
        if record.get('state_after') != state:
            raise ReplayMismatch(f'Search event {index + 1} does not reproduce its recorded state')
    return state
