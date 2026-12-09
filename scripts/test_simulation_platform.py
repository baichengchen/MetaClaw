"""Journal concurrency/recovery and evidence admission tests; no native claims."""
import copy
import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location("simulation_platform", Path(__file__).with_name("simulation_platform.py"))
platform = importlib.util.module_from_spec(spec)
spec.loader.exec_module(platform)


@pytest.fixture
def case(tmp_path):
    (tmp_path / "source.txt").write_text("retained source overlay")
    (tmp_path / "receipt.json").write_text('{"accepted": false}')
    state = dict(schema="metaclaw.simulation-platform/1", revision=0, publication="HELD_PRIVATE",
        objective="private API", constraints=["60GHz copper"], active_campaign="tmp/campaign",
        source_snapshot=dict(commit="baseline", overlay_record="source.txt"),
        tasks=[dict(id="A", title="task", owner="one", state="IN_PROGRESS", next_action="run", depends_on=[], write_scopes=["python/one"])],
        features=[], running_jobs=[])
    return tmp_path, tmp_path / "state", state


def test_stale_writer_and_journal_recovery(case):
    repo, folder, state = case
    first = platform.apply(state, folder, repo, -1, "initialize")
    assert first["revision"] == 0
    with pytest.raises(platform.StateError, match="Stale"):
        platform.apply(state, folder, repo, -1, "racing writer")
    (folder / "STATE.json").write_text("interrupted cache")
    with pytest.raises(platform.StateError, match="Stale view"):
        platform.check(folder, repo)
    assert platform.check(folder, repo, recover=True) == first
    assert platform.check(folder, repo) == first


def test_cycles_missing_dependencies_and_owner_conflict(case):
    repo, _, state = case
    state["tasks"][0]["depends_on"] = ["absent"]
    with pytest.raises(platform.StateError, match="Missing dependency"):
        platform.validate(state, repo)
    state["tasks"][0]["depends_on"] = ["A"]
    with pytest.raises(platform.StateError, match="cycle"):
        platform.validate(state, repo)
    state["tasks"][0]["depends_on"] = []
    second = copy.deepcopy(state["tasks"][0]); second.update(id="B", owner="two", write_scopes=["python/one/child"])
    state["tasks"].append(second)
    with pytest.raises(platform.StateError, match="ownership"):
        platform.validate(state, repo)


def test_completed_without_receipts_and_private_hold(case):
    repo, _, state = case
    state["tasks"][0]["state"] = "COMPLETE"
    with pytest.raises(platform.StateError, match="acceptance evidence"):
        platform.validate(state, repo)
    state["tasks"][0].update(evidence=["receipt.json"], acceptance=[dict(passed=True, evidence="receipt.json")])
    platform.validate(state, repo)
    state["publication"] = "PUBLISH"
    with pytest.raises(platform.StateError, match="publication"):
        platform.validate(state, repo)


def test_ranked_feature_requires_scope_bound_gate(case):
    repo, _, state = case
    feature = dict(id="HFSS", owner_module="hfss", **{d:"present" for d in platform.DIMENSIONS})
    feature.update(performance="RANKED",publication="HELD_PRIVATE", qualification_receipt="receipt.json",scope_id="a",source_identity="v1")
    state["features"]=[feature]
    with pytest.raises(platform.StateError, match="accepted pair gate"):
        platform.validate(state, repo)
    (repo / "receipt.json").write_text('{"accepted":true,"scope_id":"wrong","source_identity":"v1"}')
    with pytest.raises(platform.StateError, match="stale"):
        platform.validate(state, repo)


def test_lock_and_partial_event_preserved(case):
    repo, folder, state = case
    platform.apply(state, folder, repo, -1, "initialize")
    with platform.writer_lock(folder):
        with pytest.raises(platform.StateError, match="locked"):
            platform.check(folder, repo)
    with (folder / "EVENTS.jsonl").open("a") as f:
        f.write('{"partial":')
    with pytest.raises(platform.StateError, match="truncated"):
        platform.check(folder, repo, recover=True)
    assert (folder / "EVENTS.jsonl").read_text().endswith('{"partial":')


def _replace_error(code=None):
    error = PermissionError("injected atomic publication failure")
    if code is not None:
        error.winerror = code
    return error


def _fake_replace_clock(monkeypatch):
    clock = {"now": 10.0, "waits": []}
    monkeypatch.setattr(platform.time, "monotonic", lambda: clock["now"])

    def sleep(seconds):
        clock["waits"].append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(platform.time, "sleep", sleep)
    return clock


def test_atomic_windows_retry_reuses_prepared_file_and_single_event(case, monkeypatch):
    repo, folder, state = case
    clock = _fake_replace_clock(monkeypatch)
    monkeypatch.setattr(platform, "_WINDOWS_REPLACE_RETRY", True)
    original_replace = platform.os.replace
    original_encoded = platform.encoded
    attempts, encodings = [], []

    def encode(value):
        encodings.append(value)
        return original_encoded(value)

    def replace(source, target):
        if Path(target).name == "STATE.json":
            attempts.append((source, Path(source).read_bytes()))
            if len(attempts) <= 3:
                assert not Path(target).exists()
                raise _replace_error((5, 32, 33)[len(attempts) - 1])
        return original_replace(source, target)

    monkeypatch.setattr(platform, "encoded", encode)
    monkeypatch.setattr(platform.os, "replace", replace)
    result = platform.apply(state, folder, repo, -1, "one transient publication")
    assert len(attempts) == 4 and len({source for source, _ in attempts}) == 1
    assert all(payload == attempts[0][1] for _, payload in attempts)
    assert len(encodings) == 2  # proposal copy plus the one STATE preparation
    assert len(clock["waits"]) == 3 and sum(clock["waits"]) <= 2
    events = (folder / "EVENTS.jsonl").read_text(encoding="utf8").splitlines()
    assert len(events) == 1 and json.loads(events[0])["state"] == result
    assert json.loads((folder / "STATE.json").read_text(encoding="utf8")) == result
    assert not list(folder.glob(".STATE.json.*"))


def test_atomic_persistent_sharing_failure_is_bounded_and_preserves_target(tmp_path, monkeypatch):
    target = tmp_path / "STATE.json"
    target.write_bytes(b"existing state")
    clock = _fake_replace_clock(monkeypatch)
    monkeypatch.setattr(platform, "_WINDOWS_REPLACE_RETRY", True)
    attempts = []
    failure = _replace_error(32)

    def replace(source, destination):
        assert destination == target and target.read_bytes() == b"existing state"
        attempts.append(source)
        raise failure

    monkeypatch.setattr(platform.os, "replace", replace)
    with pytest.raises(PermissionError) as caught:
        platform.atomic_text(target, "replacement state")
    assert caught.value is failure and 1 < len(attempts) <= 41
    assert len(set(attempts)) == 1 and sum(clock["waits"]) <= 2
    assert clock["now"] <= 12 and len(clock["waits"]) <= 40
    assert target.read_bytes() == b"existing state"
    assert not list(tmp_path.glob(".STATE.json.*"))


def test_atomic_other_errors_and_other_platform_do_not_retry(tmp_path, monkeypatch):
    clock = _fake_replace_clock(monkeypatch)
    for windows, failure in [(True, _replace_error()), (True, _replace_error(87)),
                             (False, _replace_error(5)), (True, OSError("other error"))]:
        target = tmp_path / "STATE.json"
        target.write_bytes(b"existing state")
        attempts = []
        monkeypatch.setattr(platform, "_WINDOWS_REPLACE_RETRY", windows)

        def replace(source, destination):
            attempts.append(source)
            raise failure

        monkeypatch.setattr(platform.os, "replace", replace)
        with pytest.raises(OSError) as caught:
            platform.atomic_text(target, "replacement state")
        assert caught.value is failure and len(attempts) == 1
        assert target.read_bytes() == b"existing state"
        assert not list(tmp_path.glob(".STATE.json.*"))
    assert clock["waits"] == []


def test_atomic_cleanup_failure_preserves_primary_and_reports_own_temp(tmp_path, monkeypatch):
    target = tmp_path / "STATE.json"
    target.write_bytes(b"existing state")
    primary, cleanup = _replace_error(87), PermissionError("injected cleanup failure")
    removed = []

    def replace(source, destination):
        raise primary

    def unlink(path):
        removed.append(Path(path))
        assert Path(path) != target
        raise cleanup

    with monkeypatch.context() as patch:
        patch.setattr(platform, "_WINDOWS_REPLACE_RETRY", True)
        patch.setattr(platform.os, "replace", replace)
        patch.setattr(platform.os, "unlink", unlink)
        with pytest.raises(PermissionError) as caught:
            platform.atomic_text(target, "replacement state")
    assert caught.value is primary and len(removed) == 1
    assert any(str(removed[0]) in note and "injected cleanup failure" in note
               for note in primary.__notes__)
    assert target.read_bytes() == b"existing state" and removed[0].is_file()
    removed[0].unlink()  # release only this successful fixture's own temporary


def capsule_state(repo, state, facts, covered=None):
    """Legacy fixture plus gaps, next actions, owned/foreign jobs and a compact capsule anchored to small in-repo files."""
    (repo / "evidence").mkdir(exist_ok=True)
    (repo / "evidence" / "a.json").write_text("{}")
    (repo / "evidence" / "b.log").write_text("ok")
    new = copy.deepcopy(state)
    new.update(verified_facts=list(facts), gaps=["Both reference indicators remain unqualified; zero ranked A/B pairs."],
        next_actions=["Collect running controls; compare each with its retained baseline."],
        running_jobs=[dict(id="foreign-AEDT-preserve", host="local", pid=80000, creation_time="2026-10-08T15:17:55.655Z",
                ownership="FOREIGN; never attach, close or terminate", status_check="Get-CimInstance Win32_Process -Filter ProcessId=80000"),
            dict(id="owned-control", host="owned-PRO6000", pid=2264428, creation_time="2026-10-10T10:15:40.004+00:00",
                ownership="Owned fixed-source conductor control", status_check="control.py status")],
        resume_capsule=dict(schema="metaclaw.resume-capsule/1", covers_verified_facts=len(facts) if covered is None else covered,
            checkpoints=[dict(text="Completed native references must not be repeated.", evidence=["evidence/a.json"]),
                dict(text="Software orchestration is tested; no native job ran.", evidence=["evidence/b.log", "source.txt"])]))
    return new


def test_legacy_state_without_capsule_renders_every_fact_unchanged(case):
    repo, folder, state = case
    facts = [f"Fact {i}: " + "detail " * 12 for i in range(6)]
    state["verified_facts"] = facts
    views = platform.render(dict(state, updated_at="2026-10-10T00:00:00.000+00:00"))
    assert set(views) == {"ROADMAP.md", "FEATURES.md", "RESUME.md"}
    resume = views["RESUME.md"]
    assert [line for line in resume.splitlines() if line.startswith("## ")] == [
        "## Objective and frozen constraints", "## Source and current campaign", "## Verified facts; do not repeat completed diagnostics",
        "## Current gaps", "## Next executable actions", "## Running jobs and preservation", "## Navigation"]
    assert "\n".join("- " + fact for fact in facts) in resume
    assert "capsule" not in resume.lower()
    applied = platform.apply(state, folder, repo, -1, "legacy state")
    assert "resume_capsule" not in applied
    assert platform.check(folder, repo) == applied


def test_capsule_compacts_resume_but_keeps_complete_history(case):
    repo, folder, state = case
    facts = [f"Verified fact {i}: " + "measurement detail " * 15 for i in range(12)]
    legacy = platform.apply(dict(state, verified_facts=facts), folder, repo, -1, "legacy facts")
    legacy_resume = (folder / "RESUME.md").read_text(encoding="utf-8")
    proposal = capsule_state(repo, state, facts)
    applied = platform.apply(proposal, folder, repo, 0, "add compact capsule")
    resume = (folder / "RESUME.md").read_text(encoding="utf-8")
    assert applied["verified_facts"] == facts == platform.read_json(folder / "STATE.json")["verified_facts"]
    events = [json.loads(line) for line in (folder / "EVENTS.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["state"] for event in events] == [legacy, applied]
    assert "resume_capsule" not in events[0]["state"]
    assert platform.replay(folder) == applied
    assert not any(fact in resume for fact in facts)
    for item in proposal["resume_capsule"]["checkpoints"]:
        assert item["text"] in resume
        assert all(ref in resume for ref in item["evidence"])
    assert "STATE.json" in resume and "verified_facts" in resume and "12 verified facts" in resume
    assert len(resume.split()) < len(legacy_resume.split())


def test_capsule_surfaces_facts_appended_after_curation(case):
    repo, _, state = case
    facts = ["Curated fact " + "a" * 40, "Newer fact one " + "b" * 40, "Newer fact two " + "c" * 40]
    proposal = capsule_state(repo, state, facts, covered=1)
    resume = platform.render(dict(platform.validate(proposal, repo), updated_at="t"))["RESUME.md"]
    assert facts[0] not in resume
    assert "## Newer verified facts not yet curated\n\n- " + facts[1] + "\n- " + facts[2] + "\n" in resume
    proposal["resume_capsule"]["covers_verified_facts"] = len(facts)
    assert "not yet curated" not in platform.render(dict(proposal, updated_at="t"))["RESUME.md"]


def test_compact_views_are_deterministic_and_recoverable(case):
    repo, folder, state = case
    applied = platform.apply(capsule_state(repo, state, ["fact one", "fact two"]), folder, repo, -1, "capsule")
    views = platform.render(applied)
    assert views == platform.render(copy.deepcopy(applied))
    assert set(views) == {"ROADMAP.md", "FEATURES.md", "RESUME.md"}
    assert platform.check(folder, repo) == applied
    original = (folder / "RESUME.md").read_text(encoding="utf-8")
    (folder / "RESUME.md").write_text("interrupted compact view")
    with pytest.raises(platform.StateError, match="Stale view: RESUME.md"):
        platform.check(folder, repo)
    assert platform.check(folder, repo, recover=True) == applied
    assert (folder / "RESUME.md").read_text(encoding="utf-8") == original == views["RESUME.md"]


OK = dict(text="Anchored checkpoint.", evidence=["evidence/a.json"])


@pytest.mark.parametrize("mutate, message", [
    (lambda c: None, "Malformed resume capsule"),
    (lambda c: "metaclaw.resume-capsule/1", "Malformed resume capsule"),
    (lambda c: {**c, "notes": []}, "Malformed resume capsule"),
    (lambda c: {k: v for k, v in c.items() if k != "schema"}, "Malformed resume capsule"),
    (lambda c: {**c, "schema": "metaclaw.resume-capsule/2"}, "Unsupported resume capsule schema"),
    (lambda c: {**c, "covers_verified_facts": -1}, "covers_verified_facts"),
    (lambda c: {**c, "covers_verified_facts": 3}, "covers_verified_facts"),
    (lambda c: {**c, "covers_verified_facts": True}, "covers_verified_facts"),
    (lambda c: {**c, "covers_verified_facts": "2"}, "covers_verified_facts"),
    (lambda c: {**c, "checkpoints": []}, "1 to 8 checkpoints"),
    (lambda c: {**c, "checkpoints": [OK] * 9}, "1 to 8 checkpoints"),
    (lambda c: {**c, "checkpoints": OK}, "1 to 8 checkpoints"),
    (lambda c: {**c, "checkpoints": [dict(text="No anchor.")]}, "exactly text and evidence"),
    (lambda c: {**c, "checkpoints": [dict(OK, status="COMPLETE")]}, "exactly text and evidence"),
    (lambda c: {**c, "checkpoints": [dict(OK, text="")]}, "checkpoint text"),
    (lambda c: {**c, "checkpoints": [dict(OK, text="two\nlines")]}, "checkpoint text"),
    (lambda c: {**c, "checkpoints": [dict(OK, text=" padded ")]}, "checkpoint text"),
    (lambda c: {**c, "checkpoints": [dict(OK, text="x" * 501)]}, "checkpoint text"),
    (lambda c: {**c, "checkpoints": [dict(OK, text=["list"])]}, "checkpoint text"),
    (lambda c: {**c, "checkpoints": [dict(OK, evidence=[])]}, "1 to 8 evidence"),
    (lambda c: {**c, "checkpoints": [dict(OK, evidence="evidence/a.json")]}, "1 to 8 evidence"),
    (lambda c: {**c, "checkpoints": [dict(OK, evidence=["evidence/a.json"] * 9)]}, "1 to 8 evidence"),
    (lambda c: {**c, "checkpoints": [dict(OK, evidence=[""])]}, "Empty evidence reference"),
    (lambda c: {**c, "checkpoints": [dict(OK, evidence=[42])]}, "Empty evidence reference"),
    (lambda c: {**c, "checkpoints": [dict(OK, evidence=["evidence/missing.json"])]}, "Missing evidence"),
    (lambda c: {**c, "checkpoints": [dict(OK, evidence=["evidence"])]}, "Missing evidence"),
    (lambda c: {**c, "checkpoints": [dict(OK, evidence=["../outside.json"])]}, "within this repository"),
])
def test_malformed_capsule_rejected(case, mutate, message):
    repo, _, state = case
    proposal = capsule_state(repo, state, ["fact one", "fact two"])
    platform.validate(copy.deepcopy(proposal), repo)
    proposal["resume_capsule"] = mutate(proposal["resume_capsule"])
    with pytest.raises(platform.StateError, match=message):
        platform.validate(proposal, repo)


def test_compact_view_keeps_every_constraint_gap_action_and_job(case):
    repo, _, state = case
    proposal = capsule_state(repo, state, ["fact"])
    proposal["constraints"] = [f"Frozen constraint {i}: " + "rule " * 25 for i in range(7)]
    proposal["gaps"].append("Spatial/edge/exterior/conductor tightening unresolved.")
    proposal["next_actions"].append("Keep A/B unranked until both references qualify.")
    proposal["running_jobs"].append(dict(id="claude-implementation", host="local", pid=13732, creation_time="2026-10-10T10:51:59.791+00:00",
        ownership="Owned private implementation; file tools only", status_check="receipt.json or response.jsonl"))
    resume = platform.render(dict(platform.validate(proposal, repo), updated_at="t"))["RESUME.md"]
    for text in proposal["constraints"] + proposal["gaps"] + proposal["next_actions"]:
        assert "- " + text + "\n" in resume
    for job in proposal["running_jobs"]:
        line = next(l for l in resume.splitlines() if l.startswith(f"- {job['id']}:"))
        assert all(str(job[k]) in line for k in ("ownership", "host", "pid", "creation_time", "status_check"))
    assert resume.count("never attach, close or terminate") == 1
    assert proposal["active_campaign"] in resume and "baseline" in resume and "source.txt" in resume
    assert "Research publication held private" in resume
    assert "product delivery follows the current scoped authorization" in resume
    assert all(dimension in resume for dimension in platform.DIMENSIONS)
