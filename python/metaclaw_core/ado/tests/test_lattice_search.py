"""Pure compass transitions, cache semantics, exact replay and restart termination."""
from copy import deepcopy

import pytest

from metaclaw_core.ado import lattice_search as ls

SPACE = ls.Space([{'name': 'x', 'minimum': 0, 'maximum': 20, 'step': 1},
                  {'name': 'y', 'minimum': 100, 'maximum': 200, 'step': 10}])


def quadratic(point, target=(13, 3)):
    """Synthetic landscape: tier 1 with squared distance to a target point."""
    return [1, float((point['x'] - target[0]) ** 2 + (point['y'] - target[1]) ** 2)]


def record_history(start, cache, evaluate, *, restart_step=None, limit=200):
    """Persistable history: every event with its exact state_after."""
    history = [{'kind': 'start', 'start_state': deepcopy(start), 'state_after': deepcopy(start)}]
    state, used = start, False
    for _ in range(limit):
        action = ls.next_action(SPACE, state, cache)
        if action is None:
            if restart_step is None or used:
                break
            action, used = {'kind': 'restart', 'step': restart_step}, True
        if action['kind'] == 'launch':
            cache[action['key']] = {'rank': evaluate(action['point']), 'ref': action['key']}
            action = {'kind': 'observe', 'point': action['point'], 'outcome': cache[action['key']]}
            used = False
        state = ls.step(SPACE, state, action)
        history.append(dict(deepcopy(action), state_after=deepcopy(state)))
    return history


def start_state(x=10, y=5, step=4, controls=('x', 'y')):
    point = {'x': x, 'y': y}
    return ls.initial_state(SPACE, controls=controls, incumbent=point, incumbent_rank=quadratic(point),
                            step=step, incumbent_ref='seed')


def test_space_keys_bounds_and_strict_integers():
    assert SPACE.key({'x': 3, 'y': 2}) == 'x=3;y=120'
    assert SPACE.indices_from_units({'x': 20, 'y': 200}) == {'x': 20, 'y': 10}
    assert SPACE.contains({'x': 0, 'y': 10}) and not SPACE.contains({'x': 21, 'y': 0})
    for bad in ({'x': True, 'y': 0}, {'x': 1.0, 'y': 0}, {'x': 1}, {'x': 1, 'y': 0, 'z': 0}, {'x': -1, 'y': 0}):
        with pytest.raises(ValueError):
            SPACE.validate(bad)
    with pytest.raises(ValueError):
        SPACE.indices_from_units({'x': 3, 'y': 125})
    with pytest.raises(ValueError):
        ls.Space([{'name': 'x', 'minimum': 0, 'maximum': 5, 'step': 2}])


def test_improvement_is_a_strict_exact_lexicographic_order():
    assert ls.improves([0, 5.0], [1, 0.0])
    assert not ls.improves([1, 5.0], [1, 5.0])
    assert ls.improves([1, 4.9999999999], [1, 5.0])  # no tolerance inside the search order
    assert not ls.improves([1, 5.0000000001], [1, 5.0])
    assert not ls.improves(None, [1, 5.0]) and ls.improves([1, 5.0], None)
    with pytest.raises(ValueError):
        ls.improves([1, float('nan')], [1, 5.0])
    with pytest.raises(ValueError):
        ls.improves([1, 5.0], [1, 5.0, 0.0])


def test_reviewed_tolerance_cycle_cannot_loop_under_the_exact_order():
    """R-01 regression: A->B->C->D->A was a free cache-hit cycle under per-term tolerances."""
    space = ls.Space([{'name': 'cq_ff', 'minimum': 250, 'maximum': 600, 'step': 5},
                      {'name': 'lq_ph', 'minimum': 500, 'maximum': 1300, 'step': 10}])
    a = {'cq_ff': 40, 'lq_ph': 46}
    b, d = {'cq_ff': 41, 'lq_ph': 46}, {'cq_ff': 40, 'lq_ph': 47}
    c = {'cq_ff': 41, 'lq_ph': 47}
    table = {space.key(a): [1, 1.000, 1.00, 0.0, 0.02], space.key(b): [1, 1.009, 0.98, 0.0, 0.02],
             space.key(c): [1, 1.018, 0.96, 0.0, 0.02], space.key(d): [1, 1.027, 0.94, 0.0, 0.02]}
    bad = [1, 5.0, 25.0, 0.0, 0.02]
    state = ls.initial_state(space, controls=['cq_ff', 'lq_ph'], incumbent=a, incumbent_rank=table[space.key(a)],
                             step=1, incumbent_ref='a')
    cache, launches, incumbents = {}, 0, [table[space.key(a)]]
    while True:
        state, free, action, _ = ls.advance(space, state, cache)
        incumbents += [e['outcome']['rank'] for e in free if e['kind'] == 'cache_hit'
                       and ls.improves(e['outcome']['rank'], incumbents[-1])]
        if action is None:
            break
        launches += 1
        rank = table.get(action['key'], bad)
        cache[action['key']] = {'rank': rank, 'ref': action['key']}
        before = state['incumbent_rank']
        state = ls.step(space, state, {'kind': 'observe', 'point': action['point'], 'outcome': cache[action['key']]})
        if state['incumbent_rank'] != before:
            incumbents.append(state['incumbent_rank'])
    assert state['converged'] and launches <= 8 and state['incumbent'] == a
    assert all(ls.improves(later, earlier) for earlier, later in zip(incumbents, incumbents[1:]))
    assert ls.dry_run(space, state, cache) is None


def test_first_improvement_order_positive_first_and_no_clamping():
    state = start_state(x=18, y=5, step=4)
    action = ls.next_action(SPACE, state, {})
    assert action['kind'] == 'skip_bound' and action['point'] == {'x': 22, 'y': 5}
    state = ls.step(SPACE, state, action)
    assert state['rejected'] == [['x', 1]] and state['cursor'] == {'pos': 0, 'dir': -1}
    action = ls.next_action(SPACE, state, {})
    assert action['kind'] == 'launch' and action['point'] == {'x': 14, 'y': 5}
    improved = ls.step(SPACE, state, {'kind': 'observe', 'point': action['point'],
                                      'outcome': {'rank': quadratic(action['point']), 'ref': 't1'}})
    assert improved['incumbent'] == {'x': 14, 'y': 5} and improved['rejected'] == []
    assert improved['cursor'] == {'pos': 0, 'dir': 1} and improved['incumbent_ref'] == 't1'


def test_deterministic_trajectory_halves_to_convergence_at_the_optimum():
    first = record_history(start_state(), {}, quadratic)
    second = record_history(start_state(), {}, quadratic)
    assert first == second
    final = first[-1]['state_after']
    assert final['converged'] and final['incumbent'] == {'x': 13, 'y': 3}
    halvings = [e['state_after']['step'] for e in first if e['kind'] == 'halve']
    assert halvings == sorted(halvings, reverse=True) and halvings[-1] == 0
    assert [e['kind'] for e in first].count('converged') == 1


def test_known_cache_is_a_free_observation_and_unknown_points_are_launched():
    state = start_state()
    candidate = ls.candidate_point(state)
    key = SPACE.key(candidate)
    hit = ls.next_action(SPACE, state, {key: {'rank': None, 'ref': 'failed-known'}})
    assert hit['kind'] == 'cache_hit' and hit['outcome'] == {'rank': None, 'ref': 'failed-known'}
    after = ls.step(SPACE, state, hit)
    assert after['incumbent'] == state['incumbent'] and after['rejected'] == [['x', 1]]
    assert ls.next_action(SPACE, state, {})['kind'] == 'launch'


def test_replay_reproduces_every_state_and_rejects_tampering():
    history = record_history(start_state(), {}, quadratic)
    assert ls.replay(SPACE, history) == history[-1]['state_after']
    for index in (3, 7):
        tampered = deepcopy(history)
        tampered[index]['state_after']['step'] += 1
        with pytest.raises(ls.ReplayMismatch):
            ls.replay(SPACE, tampered)
    moved = deepcopy(history)
    observe = next(i for i, e in enumerate(moved) if e['kind'] == 'observe')
    moved[observe]['point'] = {'x': 0, 'y': 0}
    with pytest.raises(ls.ReplayMismatch):
        ls.replay(SPACE, moved)
    reordered = deepcopy(history)
    reordered[1], reordered[2] = reordered[2], reordered[1]
    with pytest.raises(ls.ReplayMismatch):
        ls.replay(SPACE, reordered)
    with pytest.raises(ls.ReplayMismatch):
        ls.replay(SPACE, history[1:])


def test_prefix_replay_restores_the_exact_cursor_and_next_action():
    cache = {}
    history = record_history(start_state(), cache, quadratic)
    for cut in range(1, len(history)):
        restored = ls.replay(SPACE, history[:cut])
        partial_cache = {}
        for event in history[1:cut]:
            if event['kind'] == 'observe':
                partial_cache[SPACE.key(event['point'])] = event['outcome']
        action = ls.next_action(SPACE, restored, partial_cache)
        following = history[cut]
        if following['kind'] == 'observe':
            assert action['kind'] == 'launch' and action['point'] == following['point']
        else:
            assert action['kind'] == following['kind']


def test_dry_run_returns_first_new_point_and_detects_exhaustion():
    state = start_state(step=1)
    key = ls.dry_run(SPACE, state, {})
    assert key == SPACE.key({'x': 11, 'y': 5})
    worse = {SPACE.key(p): {'rank': [1, 1e9], 'ref': 'k'} for p in
             ({'x': 11, 'y': 5}, {'x': 9, 'y': 5}, {'x': 10, 'y': 6}, {'x': 10, 'y': 4})}
    assert ls.dry_run(SPACE, state, worse) is None


def test_restart_is_admitted_once_without_a_new_point_so_search_terminates():
    cache = {}
    history = record_history(start_state(step=2), cache, quadratic, restart_step=8)
    kinds = [e['kind'] for e in history]
    assert kinds.count('restart') >= 1 and history[-1]['state_after']['converged']
    final = history[-1]['state_after']
    assert ls.dry_run(SPACE, final, cache, restart_step=8) is None
    state, free, action, used = ls.advance(SPACE, final, cache, restart_step=8)
    assert action is None and used and [e['kind'] for e in free][0] == 'restart'


def test_restart_from_a_moved_incumbent_finds_new_points():
    cache = {}
    converged = record_history(start_state(step=1), cache, quadratic)[-1]['state_after']
    assert converged['converged']
    key = ls.dry_run(SPACE, converged, cache, restart_step=8)
    assert key is not None and key not in cache


def test_invalid_transitions_and_states_fail_closed():
    state = start_state()
    with pytest.raises(ValueError, match='every move'):
        ls.step(SPACE, state, {'kind': 'halve'})
    with pytest.raises(ValueError, match='deterministic next move'):
        ls.step(SPACE, state, {'kind': 'observe', 'point': {'x': 0, 'y': 0},
                               'outcome': {'rank': None, 'ref': None}})
    with pytest.raises(ValueError, match='restart'):
        ls.step(SPACE, state, {'kind': 'restart', 'step': 8})
    with pytest.raises(ValueError, match='Convergence'):
        ls.step(SPACE, state, {'kind': 'converged'})
    edge = start_state(x=20, y=5, step=1)
    with pytest.raises(ValueError, match='out-of-bounds'):
        ls.step(SPACE, edge, {'kind': 'observe', 'point': {'x': 21, 'y': 5},
                              'outcome': {'rank': None, 'ref': None}})
    with pytest.raises(ValueError, match='in-bounds'):
        ls.step(SPACE, state, {'kind': 'skip_bound', 'point': ls.candidate_point(state)})
    broken = deepcopy(state)
    broken['rejected'] = [['y', 1]]
    with pytest.raises(ValueError, match='tried prefix'):
        ls.validate_state(SPACE, broken)
    broken = deepcopy(state)
    broken['controls'] = ['y', 'x']
    with pytest.raises(ValueError, match='declared order'):
        ls.validate_state(SPACE, broken)
    with pytest.raises(ValueError):
        ls.initial_state(SPACE, controls=['x', 'x'], incumbent={'x': 1, 'y': 1}, incumbent_rank=[1, 0.], step=1)
