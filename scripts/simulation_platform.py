"""Private simulation-platform state writer and deterministic resume views.

The product roadmap retains cross-project issues. This journal owns the scoped
implementation/evidence states for those issues, not scientific admission.
Only explicit receipts advance a task; nothing launches solvers or publishes.
An optional ``resume_capsule`` curates a compact RESUME view; the complete
``verified_facts`` history stays unchanged in STATE and the event journal.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = DEFAULT_ROOT / "docs/roadmap/simulation-platform"
DIMENSIONS = ("implementation", "native", "numerical", "performance", "integration", "publication")
CAPSULE_SCHEMA = "metaclaw.resume-capsule/1"
CAPSULE_KEYS = {"schema", "covers_verified_facts", "checkpoints"}
CHECKPOINT_KEYS = {"text", "evidence"}
MAX_CHECKPOINTS = 8
MAX_CHECKPOINT_CHARS = 500
MAX_CHECKPOINT_EVIDENCE = 8
_WINDOWS_REPLACE_RETRY = os.name == "nt"
_REPLACE_RETRY_SECONDS = 2.0
_REPLACE_RETRY_INTERVAL = 0.05
_REPLACE_MAX_WAITS = 40


class StateError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise StateError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _replace_prepared_text(source, target):
    """Retry only Windows access/sharing failures on the same prepared file."""
    end = time.monotonic() + _REPLACE_RETRY_SECONDS
    waits = 0
    while True:
        try:
            os.replace(source, target)
            return
        except OSError as exc:
            if not _WINDOWS_REPLACE_RETRY or getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            remaining = end - time.monotonic()
            if remaining <= 0 or waits >= _REPLACE_MAX_WAITS:
                raise
            time.sleep(min(_REPLACE_RETRY_INTERVAL, remaining))
            waits += 1
            if time.monotonic() >= end:
                raise


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    primary = None
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _replace_prepared_text(name, path)
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass
        except OSError as exc:
            if primary is None:
                raise
            primary.add_note(f"Atomic text temporary cleanup failed for {name}: {exc!r}")


@contextmanager
def writer_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".writer.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise StateError("State writer is already locked; reconcile the recorded owner before recovery") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}, f)
            f.flush()
            os.fsync(f.fileno())
        yield
    finally:
        path.unlink()


def artifact(repo, ref):
    require(isinstance(ref, str) and bool(ref), "Empty evidence reference")
    path = (repo / ref).resolve()
    require(path.is_relative_to(repo.resolve()), "Evidence must stay within this repository")
    require(path.is_file(), f"Missing evidence: {ref}")
    return path


def validate_capsule(state, repo):
    """Reject a malformed compact capsule; it curates verified_facts and never replaces them."""
    capsule = state["resume_capsule"]
    require(isinstance(capsule, dict) and set(capsule) == CAPSULE_KEYS, "Malformed resume capsule: expected exactly schema, covers_verified_facts and checkpoints")
    require(capsule["schema"] == CAPSULE_SCHEMA, "Unsupported resume capsule schema")
    covered = capsule["covers_verified_facts"]
    require(type(covered) is int and 0 <= covered <= len(state.get("verified_facts", [])), "Resume capsule covers_verified_facts must be an integer from 0 to the verified_facts count")
    checkpoints = capsule["checkpoints"]
    require(isinstance(checkpoints, list) and 1 <= len(checkpoints) <= MAX_CHECKPOINTS, f"Resume capsule requires 1 to {MAX_CHECKPOINTS} checkpoints")
    for item in checkpoints:
        require(isinstance(item, dict) and set(item) == CHECKPOINT_KEYS, "Resume capsule checkpoint must have exactly text and evidence")
        text = item["text"]
        require(isinstance(text, str) and text == text.strip() and len(text.splitlines()) == 1 and len(text) <= MAX_CHECKPOINT_CHARS, f"Resume capsule checkpoint text must be one trimmed line of 1 to {MAX_CHECKPOINT_CHARS} characters")
        evidence = item["evidence"]
        require(isinstance(evidence, list) and 1 <= len(evidence) <= MAX_CHECKPOINT_EVIDENCE, f"Resume capsule checkpoint needs 1 to {MAX_CHECKPOINT_EVIDENCE} evidence references")
        for ref in evidence:
            artifact(repo, ref)


def validate(state, repo=DEFAULT_ROOT):
    require(state.get("schema") == "metaclaw.simulation-platform/1", "Unsupported state schema")
    require(type(state.get("revision")) is int and state["revision"] >= 0, "Invalid revision")
    require(state.get("publication") == "HELD_PRIVATE", "This campaign cannot authorize publication")
    source = state.get("source_snapshot", {})
    require(bool(source.get("commit")) and bool(source.get("overlay_record")), "Current source identity is missing")
    artifact(repo, source["overlay_record"])
    tasks = state.get("tasks", [])
    ids = [t["id"] for t in tasks]
    require(len(ids) == len(set(ids)), "Duplicate task ID")
    by_id = {t["id"]: t for t in tasks}
    seen, visiting = set(), set()

    def visit(key):
        require(key in by_id, f"Missing dependency: {key}")
        require(key not in visiting, "Task dependency cycle")
        if key in seen:
            return
        visiting.add(key)
        for dep in by_id[key].get("depends_on", []):
            visit(dep)
        visiting.remove(key)
        seen.add(key)

    owners = {}
    for task in tasks:
        visit(task["id"])
        require(task.get("state") in {"PENDING", "IN_PROGRESS", "COMPLETE", "BLOCKED", "TOOL_BLOCKED"}, "Invalid task state")
        require(bool(task.get("owner")) and bool(task.get("next_action")), "Task requires owner and next action")
        for ref in task.get("evidence", []):
            artifact(repo, ref)
        if task["state"] == "COMPLETE":
            require(bool(task.get("evidence")) and bool(task.get("acceptance")), "Complete task lacks acceptance evidence")
            require(all(x.get("passed") is True and x.get("evidence") in task["evidence"] for x in task["acceptance"]), "Incomplete task acceptance")
            require(all(by_id[d]["state"] == "COMPLETE" for d in task.get("depends_on", [])), "Complete task has unfinished dependency")
        if task["state"] == "IN_PROGRESS":
            for scope in task.get("write_scopes", []):
                for old, owner in owners.items():
                    overlap = scope == old or scope.startswith(old.rstrip("/") + "/") or old.startswith(scope.rstrip("/") + "/")
                    require(not overlap or owner == task["owner"], f"Duplicate active write ownership: {scope}")
                owners[scope] = task["owner"]
    feature_ids = [f["id"] for f in state.get("features", [])]
    require(len(feature_ids) == len(set(feature_ids)), "Duplicate feature ID")
    for feature in state.get("features", []):
        require(all(feature.get(d) for d in DIMENSIONS), "Feature evidence dimensions are missing")
        require(feature["publication"] == "HELD_PRIVATE", "Feature publication must stay held")
        for ref in feature.get("evidence", []):
            artifact(repo, ref)
        if feature["numerical"] == "QUALIFIED" or feature["performance"] == "RANKED":
            receipt = read_json(artifact(repo, feature.get("qualification_receipt")))
            require(receipt.get("accepted") is True, "Ranking/qualification lacks an accepted pair gate")
            require(receipt.get("scope_id") == feature.get("scope_id") and receipt.get("source_identity") == feature.get("source_identity"), "Qualification is stale or belongs to a different scope")
    for job in state.get("running_jobs", []):
        require(all(job.get(k) for k in ("id", "host", "pid", "creation_time", "ownership", "status_check")), "Incomplete live-job ownership")
    if "resume_capsule" in state:
        validate_capsule(state, repo)
    return state


def replay(directory):
    events = directory / "EVENTS.jsonl"
    state = None
    if events.exists():
        for number, line in enumerate(events.read_text(encoding="utf-8").splitlines(), 1):
            try:
                event = json.loads(line)
            except ValueError as exc:
                raise StateError(f"Uncommitted/truncated event at line {number}; preserve journal and reconcile") from exc
            require(event["sequence"] == number, "Broken event sequence")
            require(event["previous_revision"] == (state["revision"] if state else -1), "Broken state revision chain")
            state = event["state"]
            require(state["revision"] == number - 1, "Event state revision mismatch")
    return state


def render(state):
    heading = f"Generated from STATE revision {state['revision']} at {state['updated_at']}. Research publication held private; product delivery follows the current scoped authorization.\n"
    features = "# Simulation platform features\n\n" + heading + "\n| Feature / owner | " + " | ".join(DIMENSIONS) + " |\n|---|" + "---|" * len(DIMENSIONS) + "\n"
    for f in state.get("features", []):
        features += "| " + f["id"] + " / " + f["owner_module"] + " | " + " | ".join(f[d] for d in DIMENSIONS) + " |\n"
    roadmap = "# Private simulation platform roadmap\n\n" + heading + "\nCross-project issue ownership remains in [the product roadmap](../product-roadmap.md).\n\n"
    roadmap += "| Task | State | Owner | Dependencies | Next action |\n|---|---|---|---|---|\n"
    for t in state["tasks"]:
        roadmap += f"| {t['id']} — {t['title']} | {t['state']} | {t['owner']} | {', '.join(t.get('depends_on', []))} | {t['next_action']} |\n"
    capsule = state.get("resume_capsule")
    facts = state.get("verified_facts", [])
    resume = "# MetaClaw simulation-platform resume\n\n" + heading
    if capsule:
        resume += f"\nCompact capsule view ({capsule['schema']}). All {len(facts)} verified facts stay complete and authoritative in [STATE.json](STATE.json) `verified_facts`; this view curates them and never shortens history. The " + ", ".join(DIMENSIONS) + " states remain separate ([FEATURES.md](FEATURES.md)).\n"
    resume += "\n## Objective and frozen constraints\n\n" + state["objective"] + "\n\n"
    resume += "\n".join("- " + x for x in state["constraints"]) + "\n"
    resume += "\n## Source and current campaign\n\n" + state["source_snapshot"]["commit"] + "; dirty source preserved in " + state["source_snapshot"]["overlay_record"] + ".\n\n" + state["active_campaign"] + "\n"
    if capsule:
        covered = capsule["covers_verified_facts"]
        resume += f"\n## Curated checkpoints; do not repeat completed diagnostics\n\nCovers {covered} of {len(facts)} verified facts recorded in STATE.json; every checkpoint lists its evidence.\n\n"
        for item in capsule["checkpoints"]:
            resume += "- " + item["text"] + " [evidence: " + ", ".join(item["evidence"]) + "]\n"
        sections = [("Newer verified facts not yet curated", facts[covered:])] if len(facts) > covered else []
    else:
        sections = [("Verified facts; do not repeat completed diagnostics", facts)]
    sections += [("Current gaps", state.get("gaps", [])), ("Next executable actions", state.get("next_actions", []))]
    for title, items in sections:
        resume += f"\n## {title}\n\n" + "\n".join("- " + x for x in items) + "\n"
    resume += "\n## Running jobs and preservation\n\n"
    if not state.get("running_jobs"):
        resume += "No owned running job recorded; reconcile live processes before launch.\n"
    for job in state.get("running_jobs", []):
        resume += f"- {job['id']}: {job['ownership']}; {job['host']} PID {job['pid']}, created {job['creation_time']}; check {job['status_check']}.\n"
    state_link = "[authoritative state and complete verified facts](STATE.json)" if capsule else "[authoritative state](STATE.json)"
    resume += "\n## Navigation\n\n[Tasks](ROADMAP.md), [feature dimensions](FEATURES.md), " + state_link + ", [events](EVENTS.jsonl).\nUpdate using `python scripts/simulation_platform.py apply --input <proposal.json> --expected-revision <n> --reason <text>`.\nDo not infer scientific completion from task labels. Raw evidence and actual gate receipts remain authoritative.\n"
    return {"ROADMAP.md": roadmap, "FEATURES.md": features, "RESUME.md": resume}


def apply(proposal, directory=DEFAULT_STATE, repo=DEFAULT_ROOT, expected=-1, reason=""):
    require(bool(reason.strip()), "An explicit state transition reason is required")
    with writer_lock(directory):
        current = replay(directory)
        actual = current["revision"] if current else -1
        require(actual == expected, f"Stale state writer: expected {expected}, actual {actual}")
        new = json.loads(encoded(proposal))
        new["revision"] = actual + 1
        new["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        validate(new, repo)
        event = {"sequence": new["revision"] + 1, "previous_revision": actual, "reason": reason, "state": new}
        with (directory / "EVENTS.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        atomic_text(directory / "STATE.json", encoded(new))
        for name, text in render(new).items():
            atomic_text(directory / name, text)
    return new


def check(directory=DEFAULT_STATE, repo=DEFAULT_ROOT, recover=False):
    with writer_lock(directory):
        state = replay(directory)
        require(state is not None, "No committed state events")
        validate(state, repo)
        expected = {"STATE.json": encoded(state), **render(state)}
        for name, text in expected.items():
            path = directory / name
            if recover:
                atomic_text(path, text)
            else:
                require(path.is_file() and path.read_text(encoding="utf-8") == text, f"Stale view: {name}; recover from committed events")
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("apply", "check", "recover"))
    p.add_argument("--directory", type=Path, default=DEFAULT_STATE)
    p.add_argument("--input", type=Path)
    p.add_argument("--expected-revision", type=int)
    p.add_argument("--reason", default="")
    args = p.parse_args()
    if args.action == "apply":
        require(args.input is not None and args.expected_revision is not None, "Apply requires input and expected revision")
        state = apply(read_json(args.input), args.directory, expected=args.expected_revision, reason=args.reason)
    else:
        state = check(args.directory, recover=args.action == "recover")
    print(json.dumps({"revision": state["revision"], "publication": state["publication"], "action": args.action}))


if __name__ == "__main__":
    main()
