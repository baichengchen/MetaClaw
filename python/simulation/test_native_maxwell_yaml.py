"""Current storage/wire fixtures only; these tests launch no native solver."""
from __future__ import annotations

import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scientific_compiler import native_maxwell_protocol as protocol
from scientific_compiler import native_maxwell_reassembly as broker
from scientific_compiler import native_maxwell_reassembly_benchmark as benchmark


ROOT = Path(__file__).resolve().parents[2]


def test_strict_current_storage_and_isolated_retained_codec(tmp_path: Path) -> None:
    record = {"schema": broker.CASE_SCHEMA, "timestamp_ns": 1789868000123456789,
              "complex": {"real": [1.25, -0.0], "imag": [0.5, -2.0]}}
    current = tmp_path / "case.yaml"
    original = tmp_path / "case.json"
    original.write_bytes(b'{"schema":"metaclaw.native-maxwell-openems-case/1.0"}')
    protocol.write_record(current, record)
    assert protocol.read_record(current, schema=broker.CASE_SCHEMA) == record
    assert type(protocol.read_record(current)["timestamp_ns"]) is int
    with pytest.raises(FileExistsError):
        protocol.write_record(current, {})
    with pytest.raises(ValueError, match="require .yaml"):
        protocol.read_record(original)
    current.write_text("schema: first\nschema: second\n", encoding="utf-8")
    with pytest.raises(ValueError):
        protocol.read_record(current)
    with pytest.raises(ValueError):
        protocol.canonical_text({"bad": float("nan")})
    assert original.read_bytes() == b'{"schema":"metaclaw.native-maxwell-openems-case/1.0"}'

    projected = tmp_path / "retained-data-protocol.py"
    projected.write_bytes(protocol.SOURCE_PATH.read_bytes())
    (tmp_path / "retained-yaml-io.py").write_bytes(protocol.CODEC_PATH.read_bytes())
    code = "import runpy,sys; p=runpy.run_path(sys.argv[1]); print(p['canonical_text']({'timestamp_ns':1789868000123456789}),end='')"
    result = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", code, str(projected)],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout == protocol.canonical_text({"timestamp_ns": 1789868000123456789})


def test_actual_broker_case_wire_and_retained_worker_parser(tmp_path: Path, monkeypatch) -> None:
    spec = benchmark.build_native_maxwell_study_spec()
    request = benchmark.build_native_run_requests(spec)[0]
    case = benchmark.native_request_to_worker_case(request)
    worker_path = ROOT / "scripts" / "native_maxwell_openems_evaluator.py"
    interpreter = tmp_path / "python.exe"
    executable = tmp_path / "openEMS.exe"
    interpreter.write_bytes(b"fixture interpreter, never executed")
    executable.write_bytes(b"fixture executable, never executed")
    native_request = broker.NativeWorkerRequest(
        case=case, evidence_dir=tmp_path / "attempt", worker_interpreter=interpreter,
        worker_source=worker_path, openems_executable=executable,
        expected_worker_source_sha256=broker._sha256_file(worker_path),
        expected_assembly_source_sha256=broker._sha256_file(ROOT / "scripts" / "native_maxwell_evaluator_mapper.py"),
        expected_openems_executable_sha256=broker._sha256_file(executable),
        expected_protocol_source_sha256=broker._sha256_file(protocol.SOURCE_PATH),
        expected_codec_source_sha256=broker._sha256_file(protocol.CODEC_PATH),
    )
    observed = []

    def no_launch(command, **kwargs):
        assert "--case" in command
        path = Path(command[command.index("--case") + 1])
        assert path.name == "case.yaml"
        assert protocol.read_record(path, schema=broker.CASE_SCHEMA) == case
        observed.append(path)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(broker, "run_bounded_streaming_process", no_launch)
    with pytest.raises(broker.NativeReassemblyError, match="nonzero"):
        broker.run_native_maxwell_worker(native_request)
    assert len(observed) == 1

    retained = tmp_path / "retained-worker-source.py"
    retained.write_bytes(worker_path.read_bytes())
    (tmp_path / "retained-data-protocol.py").write_bytes(protocol.SOURCE_PATH.read_bytes())
    (tmp_path / "retained-yaml-io.py").write_bytes(protocol.CODEC_PATH.read_bytes())
    worker = runpy.run_path(str(retained))
    assert worker["_load_case_yaml"](observed[0]) == case
    old = dict(case, schema="metaclaw.native-maxwell-openems-case/1.0")
    old_path = tmp_path / "relabeled.yaml"
    protocol.write_record(old_path, old)
    with pytest.raises(worker["CaseError"], match="schema"):
        worker["_load_case_yaml"](old_path)
    # The retained protocol is an input verifier only in this fixture; no worker main is run.


def test_worker_current_report_retains_codec_with_synthetic_trace_fixture(tmp_path: Path, monkeypatch) -> None:
    from test_native_maxwell_reassembly import _make_report

    fixtures = tmp_path / "synthetic"
    fixtures.mkdir()
    source_report, case, *_ = _make_report(fixtures)
    fixture = protocol.read_record(source_report)
    worker = runpy.run_path(str(ROOT / "scripts" / "native_maxwell_openems_evaluator.py"))
    namespace = worker["evaluate_case"].__globals__

    def fake_process(argv, directory, timeout):
        for name in (*worker["RAW_NAMES"], "et", "ht"):
            shutil.copyfile(source_report.parent / name, directory / name)
        return ({"pid": 314, "started_ns": 1789868000123456789,
                 "ended_ns": 1789868000223456789, "wall_seconds": 0.1,
                 "argv": list(argv), "exit_code": 0, "timed_out": False},
                b"Energy: ~1e-7 (-65 dB)", b"")

    monkeypatch.setitem(namespace, "_run_process", fake_process)
    monkeypatch.setitem(namespace, "_module_identity", lambda name: next(
        row for row in fixture["generator"]["packages"] if row["module"] == name))
    output = tmp_path / "worker"
    report = worker["evaluate_case"](
        case, output, Path(fixture["runtime"]["executable_path"]),
        generator=lambda normalized, path: shutil.copyfile(source_report.parent / "openems-model.xml", path),
    )
    path = output / "native-maxwell-report.yaml"
    assert protocol.read_record(path, schema=broker.WORKER_SCHEMA) == report
    assert set(report["source_artifacts"]) == {"worker", "assembly_mapper", "data_protocol", "yaml_codec"}
    assert report["process"]["started_ns"] == 1789868000123456789
    assert not (output / "native-maxwell-report.json").exists()
    assert worker["verify_run"](path)["valid"] is True
    # This is mocked process evidence only; no native executable was run.
    (output / "retained-yaml-io.py").write_bytes(b"changed fixture")
    assert worker["verify_run"](path)["valid"] is False
