"""candidate_mask's galvanic check (_joined) against a breadth-first reference on random conductor graphs."""
import numpy as np
import pytest

from metaclaw_solvers.workspace_geometry import _joined


def breadth_first(edges, first, second):
    graph = {}
    for c, *point in edges:
        a = tuple(point); b = list(a); b[c] += 1; b = tuple(b)
        graph.setdefault(a, set()).add(b); graph.setdefault(b, set()).add(a)
    nodes = lambda boxes: {(i, j, k) for box in boxes if box is not None
                           for i in range(box[0][0], box[0][1]+1) for j in range(box[1][0], box[1][1]+1)
                           for k in range(box[2][0], box[2][1]+1)}
    start, goal = nodes(first), nodes(second)
    pending, seen = list(start), set(start)
    while pending:
        for nxt in graph.get(pending.pop(), set()) - seen:
            seen.add(nxt); pending.append(nxt)
    return bool(goal & seen)


def random_box(rng, shape):
    box = []
    for n in shape:
        lo = int(rng.integers(0, n)); box.append((lo, min(n-1, lo+int(rng.integers(0, 3)))))
    return box


@pytest.mark.parametrize('seed', range(40))
def test_joined_matches_breadth_first_reachability(seed):
    rng = np.random.default_rng(seed)
    shape = tuple(int(v) for v in rng.integers(3, 9, 3))
    count = int(rng.integers(0, 2*np.prod(shape)))
    edges = []
    for _ in range(count):
        c = int(rng.integers(0, 3))
        point = [int(rng.integers(0, n-1 if a == c else n)) for a, n in enumerate(shape)]
        edges.append([c, *point])
    first = [random_box(rng, shape) for _ in range(int(rng.integers(1, 3)))]
    second = [random_box(rng, shape) for _ in range(int(rng.integers(1, 3)))]
    if seed % 5 == 0:
        second.append(None)
    assert _joined(edges, first, second, shape) == breadth_first(edges, first, second)


def test_joined_follows_a_long_path_and_refuses_a_gap():
    path = [[0, i, 0, 0] for i in range(30)]
    assert _joined(path, [[(0, 0), (0, 0), (0, 0)]], [[(30, 30), (0, 0), (0, 0)]], (31, 1, 1))
    assert not _joined(path[:15]+path[16:], [[(0, 0), (0, 0), (0, 0)]], [[(30, 30), (0, 0), (0, 0)]], (31, 1, 1))
    assert not _joined([], [None], [[(0, 0), (0, 0), (0, 0)]], (2, 2, 2))
