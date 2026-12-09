"""Pure original/Rust decisions. No model, native solver, clock or campaign run."""
import copy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
from metaclaw_core.ado import lattice_search as original

driver, output = Path(sys.argv[1]), Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=False)
requests, expected = [], []


def record(request, call):
    requests.append(copy.deepcopy(request))
    try:
        expected.append(dict(ok=True, value=copy.deepcopy(call())))
    except (ValueError, RuntimeError, KeyError) as error:
        expected.append(dict(ok=False, error=str(error)))


dimensions = [dict(name="x", minimum=-10, maximum=10, step=2),
              dict(name="y", minimum=0, maximum=8, step=1)]
space = original.Space(dimensions)
base = dict(dimensions=dimensions)
for point in [dict(x=0, y=0), dict(x=10, y=8), dict(x=5, y=4)]:
    record(dict(base, operation="key", point=point),
           lambda: dict(key=space.key(point), units=space.units(point)))
    units = space.units(point)
    record(dict(base, operation="indices", units=units), lambda: space.indices_from_units(units))

for start, step in [(dict(x=0, y=0), 8), (dict(x=10, y=8), 4), (dict(x=5, y=4), 1)]:
    state = original.initial_state(space, controls=["y", "x"], incumbent=start,
                                   incumbent_rank=[200, 0], step=step, incumbent_ref="baseline")
    record(dict(base, operation="initial", controls=["y", "x"], incumbent=start,
                rank=[200, 0], step=step, reference="baseline"), lambda: state)
    cache, history = {}, [dict(kind="start", start_state=copy.deepcopy(state), state_after=copy.deepcopy(state))]
    for i in range(400):
        action = original.next_action(space, state, cache)
        record(dict(base, operation="next", state=state, cache=cache), lambda: action)
        if action is None:
            break
        if action["kind"] == "launch":
            point = action["point"]
            rank = [float((point["x"]-3)**2+(point["y"]-5)**2), point["x"]+point["y"]]
            outcome = dict(rank=None if i % 7 == 0 else rank, ref=f"trial{i}")
            cache[action["key"]] = copy.deepcopy(outcome)
            action = dict(kind="observe", point=point, outcome=outcome)
        following = original.step(space, state, action)
        record(dict(base, operation="step", state=state, event=action), lambda: following)
        history.append(dict(action, state_after=copy.deepcopy(following)))
        state = following
    assert state["converged"]
    record(dict(base, operation="replay", events=history), lambda: original.replay(space, history))
    tampered = copy.deepcopy(history)
    tampered[-1]["state_after"]["incumbent_ref"] = "foreign"
    record(dict(base, operation="replay", events=tampered), lambda: original.replay(space, tampered))
    final, events, action, used = original.advance(space, state, cache, restart_step=8)
    record(dict(base, operation="advance", state=state, cache=cache, restart_step=8, restart_used=False, limit=100000),
           lambda: dict(state=final, events=events, action=action, restart_used=used))

for candidate, incumbent in [(None, [1]), ([1], None), ([1], [1, 2]),
                             ([9007199254740992], [9007199254740993]),
                             ([9007199254740992.], [9007199254740993]),
                             ([9007199254740993], [9007199254740992.]),
                             ([-1], [-0.5]), ([1.], [1.0000000000000002]),
                             ([18446744073709551615], [18446744073709551616.]),
                             ([-9223372036854775808], [-9223372036854775808.])]:
    record(dict(operation="improves", candidate=candidate, incumbent=incumbent),
           lambda: original.improves(candidate, incumbent))

initial = original.initial_state(space, controls=["x"], incumbent=dict(x=1, y=1),
                                 incumbent_rank=[1], step=1)
for change in [lambda s: s.update(step=1.0), lambda s: s.update(incumbent_key="foreign"),
               lambda s: s["cursor"].update(pos=999), lambda s: s.update(rejected=[["x", 1]]),
               lambda s: s.update(converged=True), lambda s: s.update(controls=["x", "x"])]:
    bad = copy.deepcopy(initial)
    change(bad)
    record(dict(base, operation="step", state=bad, event=dict(kind="halve")),
           lambda: original.step(space, bad, dict(kind="halve")))

(output / "REQUEST.json").write_text(json.dumps(requests), encoding="utf-8")
(output / "ORIGINAL.json").write_text(json.dumps(expected), encoding="utf-8")
process = subprocess.run([str(driver)], input=json.dumps(requests), capture_output=True, text=True, timeout=30)
(output / "STDERR.txt").write_text(process.stderr, encoding="utf-8")
assert process.returncode == 0, process.stderr[:2000]
actual = json.loads(process.stdout)
(output / "RUST.json").write_text(process.stdout, encoding="utf-8")
assert len(actual) == len(expected)
failures = [dict(index=i, request=requests[i], original=e, rust=a)
            for i, (e, a) in enumerate(zip(expected, actual))
            if e["ok"] != a["ok"] or e["ok"] and e["value"] != a["value"]]
result = dict(schema="metaclaw.lattice-original-parity/1", passed=not failures,
              cases=len(requests), refusals=sum(not e["ok"] for e in expected), failures=failures,
              native_calls=0, model_calls=0)
(output / "RESULT.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k != "failures"}))
if failures:
    raise SystemExit(1)
