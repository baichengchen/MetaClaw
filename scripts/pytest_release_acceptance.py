"""Report owner-accepted TEST-006 failures without weakening ordinary pytest.

Loaded only by ``verify_python_suites.py --release-acceptance``. All tests run,
and pytest's failure reports remain intact. Only the final release exit status
may accept the exact reviewed failure locations, messages, and subtests. New
failures, collection errors, missing policy nodes, and interruptions stay fatal.
"""
from __future__ import annotations

import ast
try:
    from scripts.yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
except ImportError:
    from yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
from pathlib import Path, PurePosixPath
import re

import pytest


SCHEMA = "metaclaw.release-test-acceptance/1"
POLICY_KEYS = {"schema", "issue", "decision", "evidence", "entries"}
ENTRY_KEYS = {"lane", "nodeid", "failure_path", "failure_statement", "message_pattern", "subtest", "reason"}


def normalized_statement(source):
    statements = ast.parse(source).body
    if len(statements) != 1 or not isinstance(statements[0], (ast.Assert, ast.Raise, ast.Expr)):
        raise ValueError("failure_statement must be one complete assertion, raise or expression")
    return ast.dump(statements[0], include_attributes=False)


def source_statement(path, lineno):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    candidates = [node for node in ast.walk(tree) if isinstance(node, ast.stmt)
                  and node.lineno <= lineno <= node.end_lineno]
    # Choose the complete innermost statement, including multiline conditions.
    # Multiple statements on one physical line are ambiguous: fail closed.
    innermost = [node for node in candidates if not any(
        other is not node and other in candidates for other in ast.walk(node)
    )]
    if len(innermost) != 1:
        raise ValueError("ambiguous failure statement")
    return ast.dump(innermost[0], include_attributes=False)


def _relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("policy paths must be repository-relative POSIX paths")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or any(p in {".", ".."} for p in value.split("/")):
        raise ValueError("policy path escapes the repository")
    return value


def load_policy(path, lane):
    policy = read_yaml(path)
    if set(policy) != POLICY_KEYS or policy["schema"] != SCHEMA or policy["issue"] != "TEST-006":
        raise ValueError("unsupported release acceptance policy")
    if not isinstance(policy["entries"], list):
        raise ValueError("release acceptance policy requires a list of reviewed entries")
    _relative_path(policy["evidence"])
    if not isinstance(policy["decision"], str) or not policy["decision"].strip():
        raise ValueError("release acceptance policy requires an owner decision")
    seen = set()
    for entry in policy["entries"]:
        if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
            raise ValueError("invalid release acceptance entry")
        nodeid = entry["nodeid"]
        if not isinstance(nodeid, str) or "::" not in nodeid or any(c in nodeid for c in "*?\n\r"):
            raise ValueError("release acceptance requires an exact pytest node id")
        _relative_path(nodeid.split("::", 1)[0])
        _relative_path(entry["failure_path"])
        for key in ("lane", "failure_statement", "message_pattern", "reason"):
            if not isinstance(entry[key], str) or not entry[key].strip():
                raise ValueError(f"release acceptance requires {key}")
        if not entry["message_pattern"].startswith("^"):
            raise ValueError("failure message patterns must be anchored")
        normalized_statement(entry["failure_statement"])
        re.compile(entry["message_pattern"])
        subtest = entry["subtest"]
        if subtest is not None and (
            not isinstance(subtest, dict) or set(subtest) != {"msg", "kwargs"}
            or not isinstance(subtest["kwargs"], dict)
        ):
            raise ValueError("subtest acceptance requires exact message and parameters")
        identity = (entry["lane"], nodeid, dumps(subtest, sort_keys=True))
        if identity in seen:
            raise ValueError("duplicate release acceptance entry")
        seen.add(identity)
    return policy, [entry for entry in policy["entries"] if entry["lane"] == lane]


def pytest_addoption(parser):
    group = parser.getgroup("metaclaw release acceptance")
    group.addoption("--metaclaw-release-policy")
    group.addoption("--metaclaw-release-lane")
    group.addoption("--metaclaw-release-report")


def pytest_configure(config):
    policy_path = config.getoption("--metaclaw-release-policy")
    lane = config.getoption("--metaclaw-release-lane")
    report_path = config.getoption("--metaclaw-release-report")
    if not all((policy_path, lane, report_path)):
        raise pytest.UsageError("release acceptance requires policy, lane and report paths")
    try:
        policy, entries = load_policy(policy_path, lane)
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, re.error) as exc:
        raise pytest.UsageError(f"invalid release acceptance policy: {exc}") from exc
    config.pluginmanager.register(ReleaseAcceptance(config, policy, entries, lane, report_path), "metaclaw-release-acceptance")


class ReleaseAcceptance:
    def __init__(self, config, policy, entries, lane, report_path):
        self.root = Path(config.rootpath).resolve()
        self.invocation_dir = Path(config.invocation_params.dir).resolve()
        self.policy = policy
        self.entries = entries
        self.lane = lane
        self.report_path = Path(report_path)
        self.reports = []
        self.collection_errors = []
        self.collected_nodes = set()
        self.deselected_nodes = set()
        self.summary = None

    def pytest_collection_modifyitems(self, items):
        collected = {item.nodeid for item in items}
        missing = sorted({entry["nodeid"] for entry in self.entries} - collected)
        if missing:
            raise pytest.UsageError("release acceptance policy nodes were not collected: " + ", ".join(missing))

    def pytest_collection_finish(self, session):
        self.collected_nodes = {item.nodeid for item in session.items}
        missing = sorted({entry["nodeid"] for entry in self.entries} - self.collected_nodes)
        if missing:
            raise pytest.UsageError("release acceptance policy nodes were deselected: " + ", ".join(missing))
        if self.deselected_nodes:
            raise pytest.UsageError("release acceptance cannot deselect tests from its lane")

    def pytest_deselected(self, items):
        self.deselected_nodes.update(item.nodeid for item in items)

    def pytest_collectreport(self, report):
        if report.failed:
            self.collection_errors.append(report.nodeid)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_logreport(self, report):
        result = yield
        # Store the report after pytest's own hooks: built-in subtests can turn
        # the parent report into a synthesized failure during status reporting.
        self.reports.append(report)
        return result

    def match(self, report):
        if report.when != "call" or not report.failed:
            return None
        context = getattr(report, "context", None)
        subtest = None if context is None else {"msg": context.msg, "kwargs": dict(context.kwargs)}
        crash = getattr(report.longrepr, "reprcrash", None)
        if crash is None:
            return None
        # unittest assertions originate inside the stdlib; pytest's visible
        # traceback retains the actual self.assert* call in the test instead.
        traceback = getattr(report.longrepr, "reprtraceback", None)
        locations = [crash, *(getattr(frame, "reprfileloc", None)
                              for frame in reversed(getattr(traceback, "reprentries", [])))]
        relative = statement = None
        for location in locations:
            if location is None:
                continue
            failure_path = Path(location.path)
            if not failure_path.is_absolute():
                failure_path = self.invocation_dir / failure_path
            try:
                relative = failure_path.resolve().relative_to(self.root).as_posix()
                statement = source_statement(failure_path, location.lineno)
                break
            except (OSError, ValueError, IndexError, SyntaxError):
                continue
        if relative is None or statement is None:
            return None
        for entry in self.entries:
            if (entry["nodeid"] == report.nodeid and entry["subtest"] == subtest
                    and entry["failure_path"] == relative and normalized_statement(entry["failure_statement"]) == statement
                    and re.search(entry["message_pattern"], crash.message)):
                return entry
        return None

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self, session, exitstatus):
        failed = [report for report in self.reports if report.failed]
        matched = [(report, self.match(report)) for report in failed]
        accepted_subtests = {}
        for report, entry in matched:
            if entry is not None and entry["subtest"] is not None:
                accepted_subtests[report.nodeid] = accepted_subtests.get(report.nodeid, 0) + 1
        accepted = []
        unexpected = []
        for report, entry in matched:
            if entry is not None:
                accepted.append({"nodeid": report.nodeid, "subtest": entry["subtest"], "reason": entry["reason"]})
                continue
            # Pytest 9 emits this aggregate parent failure in addition to the
            # individual subtest failures. Accept only the exact aggregate of
            # already matched subtests; an extra failing subtest fails closed.
            aggregate = re.fullmatch(r"contains (\d+) failed subtests?", str(report.longrepr))
            if (report.when == "call" and getattr(report, "context", None) is None
                    and aggregate and int(aggregate[1]) == accepted_subtests.get(report.nodeid, 0)):
                continue
            unexpected.append({"nodeid": report.nodeid, "when": report.when})
        incomplete = self.collected_nodes - {report.nodeid for report in self.reports if report.when == "teardown"}
        early_stop = str(session.shouldfail or session.shouldstop or "")
        if int(session.exitstatus) == 0 and (incomplete or early_stop or self.deselected_nodes):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        may_accept = (
            int(exitstatus) == int(pytest.ExitCode.TESTS_FAILED) and bool(accepted)
            and not unexpected and not self.collection_errors
            and not early_stop and not incomplete and not self.deselected_nodes
        )
        if may_accept:
            session.exitstatus = pytest.ExitCode.OK
        final_status = int(session.exitstatus)
        self.summary = {
            "schema": SCHEMA, "issue": self.policy["issue"], "lane": self.lane,
            "status": "accepted_with_known_failures" if may_accept else ("passed" if final_status == 0 else "failed"),
            "pytest_exit_code": int(exitstatus), "release_exit_code": final_status,
            "accepted_failures": accepted, "unexpected_failures": unexpected,
            "collection_errors": self.collection_errors,
            "incomplete_nodes": sorted(incomplete), "deselected_nodes": sorted(self.deselected_nodes),
            "early_stop": early_stop,
        }
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(self.report_path, self.summary, overwrite=True)

    def pytest_terminal_summary(self, terminalreporter):
        if self.summary is None:
            return
        terminalreporter.write_sep("=", "MetaClaw release acceptance (TEST-006 owner decision)")
        terminalreporter.write_line(
            f"{len(self.summary['accepted_failures'])} accepted known failures; "
            f"{len(self.summary['unexpected_failures'])} unexpected failures. "
            "Accepted failures remain failures in pytest's results."
        )
        for entry in self.summary["accepted_failures"]:
            terminalreporter.write_line(f"ACCEPTED {entry['nodeid']}: {entry['reason']}")
        if self.summary["incomplete_nodes"] or self.summary["deselected_nodes"] or self.summary["early_stop"]:
            terminalreporter.write_line(
                f"Incomplete tests: {len(self.summary['incomplete_nodes'])}; "
                f"deselected tests: {len(self.summary['deselected_nodes'])}; "
                f"early stop: {self.summary['early_stop'] or 'none'}"
            )
        terminalreporter.write_line(f"Release result: {self.summary['status']}; report: {self.report_path}")
