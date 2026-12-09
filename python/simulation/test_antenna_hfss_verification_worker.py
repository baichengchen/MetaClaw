import io
import json
import queue

from simulation.antenna_hfss import VERIFICATION_PROTOCOL, verification_worker


JOB_ID = "test-job"
RESULT = {"solver": "ansys_pyaedt", "s11": [[0.1, -0.2]]}


class FakeStdin:
    def __init__(self):
        self.lines = queue.Queue()

    def push(self, value):
        self.lines.put(value if isinstance(value, str) else json.dumps(value) + "\n")

    def readline(self):
        try:
            return self.lines.get(timeout=10)
        except queue.Empty:
            return ""


class FakeStdout(io.StringIO):
    def events(self):
        return [json.loads(line) for line in self.getvalue().splitlines()]


class FakeAdapter:
    def __init__(self, *, requirements=(), evaluate=None):
        self.requirements = requirements
        self.evaluate_action = evaluate
        self.evaluated = False

    def capabilities(self, scene, settings):
        return {"ready": not self.requirements, "requirements": self.requirements}

    def evaluate(self, scene, candidate, settings, output_dir, emit, cancellation):
        self.evaluated = True
        if self.evaluate_action is not None:
            return self.evaluate_action(emit, cancellation)
        emit({"phase": "Adaptive pass 1"})
        emit({"phase": "Discrete sweep"})
        return RESULT


def run_worker(adapter, *, protocol=VERIFICATION_PROTOCOL, trailing_lines=("",)):
    stdin, stdout = FakeStdin(), FakeStdout()
    stdin.push({"command": "evaluate", "protocol": protocol, "job_id": JOB_ID,
                "scene": {}, "candidate": {}, "settings": {}, "output_dir": "unused"})
    for line in trailing_lines:
        stdin.push(line)
    code = verification_worker(stdin, stdout, adapter)
    stdin.push("")
    return code, stdout.events()


def test_ready_then_phases_then_success():
    code, events = run_worker(FakeAdapter())
    assert code == 0
    assert events[0]["event"] == "ready"
    assert events[0]["protocol"] == VERIFICATION_PROTOCOL
    assert [event["phase"] for event in events if event["event"] == "phase"] == [
        "preflight_license", "construction", "adaptive_solve", "discrete_sweep",
        "result_verification",
    ]
    assert [event["value"] for event in events if event["event"] == "native_progress"] == [
        {"phase": "Adaptive pass 1"}, {"phase": "Discrete sweep"},
    ]
    assert events[-1] == {"event": "succeeded", "job_id": JOB_ID, "result": RESULT}


def test_not_ready_fails_without_evaluate():
    adapter = FakeAdapter(requirements=["requirement one", "requirement two"])
    code, events = run_worker(adapter)
    assert code == 0
    assert not adapter.evaluated
    assert events[-1] == {"event": "failed", "job_id": JOB_ID,
                          "error": "requirement one; requirement two",
                          "stage": "preflight_license"}


def interrupted_evaluation(emit, cancellation):
    assert cancellation.wait(timeout=5)
    raise InterruptedError


def test_cancel_command_interrupts_evaluation():
    code, events = run_worker(FakeAdapter(evaluate=interrupted_evaluation),
                              trailing_lines=({"command": "cancel", "job_id": JOB_ID},))
    assert code == 0
    assert events[-1] == {"event": "cancelled", "job_id": JOB_ID}


def test_stdin_eof_cancels():
    code, events = run_worker(FakeAdapter(evaluate=interrupted_evaluation))
    assert code == 0
    assert events[-1] == {"event": "cancelled", "job_id": JOB_ID}


def test_bad_first_line_is_refused():
    adapter = FakeAdapter()
    code, events = run_worker(adapter, protocol="invalid")
    assert code == 2
    assert events[-1]["event"] == "failed"
    assert events[-1]["job_id"] == JOB_ID
    assert events[-1]["error"].startswith("worker protocol refused:")
    assert not adapter.evaluated


def test_adapter_error_is_reported():
    def evaluate(emit, cancellation):
        raise ValueError("boom")

    code, events = run_worker(FakeAdapter(evaluate=evaluate))
    assert code == 0
    assert events[-1] == {"event": "failed", "job_id": JOB_ID, "error": "ValueError: boom"}


def test_library_prints_do_not_corrupt_protocol(capsys):
    def evaluate(emit, cancellation):
        print("noise")
        return RESULT

    code, events = run_worker(FakeAdapter(evaluate=evaluate))
    assert code == 0
    assert all(isinstance(event, dict) for event in events)
    assert events[-1]["event"] == "succeeded"
    assert capsys.readouterr().err == "noise\n"
