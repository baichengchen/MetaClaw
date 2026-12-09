from __future__ import annotations

import importlib.util
from metaclaw_core import yaml_io
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "run_operator_observability_benchmark.py"


def _load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "run_operator_observability_benchmark_cli", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _minimal_report(key_id: str = "test-evaluator") -> dict[str, object]:
    return {
        "evaluator_attestation": {"evaluator_key_id": key_id},
        "report_sha256": "a" * 64,
        "deterministic_results_sha256": "b" * 64,
        "claims": {"performance_claim_authorized": False},
    }


def test_named_presets_are_deterministic_and_smaller_than_full() -> None:
    cli = _load_cli()
    full = cli._configuration("full")
    quick = cli._configuration("quick")
    smoke = cli._configuration("smoke")

    assert full == cli.OperatorBenchmarkConfig()
    assert len(quick.evaluation_seeds) < len(full.evaluation_seeds)
    assert len(smoke.evaluation_seeds) < len(quick.evaluation_seeds)
    assert smoke.monte_carlo_repetitions == 16
    assert smoke.maximum_parallel_workers == 1


def test_generation_refuses_existing_output_before_compute(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    output = tmp_path / "retained.yaml"
    output.write_text("do not replace", encoding="utf-8")
    called = False

    def forbidden(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("benchmark must not run")

    monkeypatch.setattr(cli, "write_operator_observability_benchmark", forbidden)
    assert cli.main(["--smoke", "--output", str(output)]) == 2
    assert called is False
    assert output.read_text(encoding="utf-8") == "do not replace"
    assert "refusing to overwrite" in capsys.readouterr().err


def test_generation_routes_preset_workers_and_raw_key(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    output = tmp_path / "new.yaml"
    key_path = tmp_path / "evaluator.key"
    raw_key = b"0123456789abcdef0123456789abcdef\n"
    key_path.write_bytes(raw_key)
    captured = {}

    def fake_write(path, config):
        captured["path"] = path
        captured["config"] = config
        return _minimal_report("local-evaluator")

    monkeypatch.setattr(cli, "write_operator_observability_benchmark", fake_write)
    assert (
        cli.main(
            [
                "--preset",
                "quick",
                "--workers",
                "3",
                "--key-file",
                str(key_path),
                "--key-id",
                "local-evaluator",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    config = captured["config"]
    assert captured["path"] == output
    assert config.evaluation_seeds == (73, 89)
    assert config.maximum_parallel_workers == 3
    assert config.evaluator_key_id == "local-evaluator"
    assert config.evaluator_signing_key == raw_key
    result = yaml_io.loads(capsys.readouterr().out)
    assert result["mode"] == "generate"
    assert result["preset"] == "quick"
    assert result["performance_claim_authorized"] is False


def test_replay_uses_artifact_key_id_and_out_of_band_key(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    report_path = tmp_path / "report.yaml"
    report = _minimal_report()
    report_path.write_text(yaml_io.dumps(report), encoding="utf-8")
    key_path = tmp_path / "evaluator.key"
    raw_key = b"abcdefghijklmnopqrstuvwxyz-123456"
    key_path.write_bytes(raw_key)
    captured = {}

    def fake_replay(value, *, trusted_evaluator_keys):
        captured["report"] = value
        captured["keys"] = trusted_evaluator_keys
        return {
            "valid": True,
            "report_sha256": "a" * 64,
            "deterministic_results_sha256": "b" * 64,
            "source_manifest_verified": True,
            "semantic_replay_verified": True,
            "descriptive_wall_timings_replayed_exactly": False,
            "native_solver_evidence": False,
            "performance_claim_authorized": False,
        }

    monkeypatch.setattr(cli, "replay_operator_observability_benchmark", fake_replay)
    assert cli.main(["--replay", str(report_path), "--key-file", str(key_path)]) == 0
    assert captured["report"] == report
    assert captured["keys"] == {"test-evaluator": raw_key}
    result = yaml_io.loads(capsys.readouterr().out)
    assert result["mode"] == "replay"
    assert result["valid"] is True
    assert result["semantic_replay_verified"] is True


def test_replay_rejects_missing_key_and_generation_rejects_bare_key_id(
    tmp_path: Path, capsys
) -> None:
    cli = _load_cli()
    report_path = tmp_path / "report.yaml"
    report_path.write_text(yaml_io.dumps(_minimal_report()), encoding="utf-8")

    assert cli.main(["--replay", str(report_path)]) == 2
    assert "requires --key-file" in capsys.readouterr().err
    assert cli.main(["--key-id", "unbound-key-id"]) == 2
    assert "requires --key-file" in capsys.readouterr().err


def test_replay_rejects_key_id_mismatch_before_expensive_rerun(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    report_path = tmp_path / "report.yaml"
    report_path.write_text(yaml_io.dumps(_minimal_report()), encoding="utf-8")
    key_path = tmp_path / "evaluator.key"
    key_path.write_bytes(b"abcdefghijklmnopqrstuvwxyz-123456")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("replay must not run after a key-ID mismatch")

    monkeypatch.setattr(cli, "replay_operator_observability_benchmark", forbidden)
    assert (
        cli.main(
            [
                "--replay",
                str(report_path),
                "--key-file",
                str(key_path),
                "--key-id",
                "different-evaluator",
            ]
        )
        == 2
    )
    assert "does not match" in capsys.readouterr().err


def test_replay_rejects_duplicate_json_keys_before_verification(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    report_path = tmp_path / "duplicate-key-report.yaml"
    report_path.write_text(
        """
        {
          "evaluator_attestation": {
            "evaluator_key_id": "expected-evaluator",
            "evaluator_key_id": "shadow-evaluator"
          }
        }
        """,
        encoding="utf-8",
    )
    key_path = tmp_path / "integrity.key"
    key_path.write_bytes(b"abcdefghijklmnopqrstuvwxyz-123456")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("verification must not receive ambiguous JSON")

    monkeypatch.setattr(cli, "replay_operator_observability_benchmark", forbidden)
    assert cli.main(["--replay", str(report_path), "--key-file", str(key_path)]) == 2
    error = capsys.readouterr().err
    assert "not valid UTF-8 YAML" in error
    assert "shadow-evaluator" not in error


def test_replay_refuses_original_json_path_without_running(tmp_path: Path, monkeypatch, capsys) -> None:
    cli = _load_cli()
    report_path = tmp_path / "original.json"
    report_path.write_text("{}", encoding="utf-8")
    key_path = tmp_path / "synthetic.key"
    key_path.write_bytes(b"abcdefghijklmnopqrstuvwxyz-123456")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("original report must not reach current replay")

    monkeypatch.setattr(cli, "replay_operator_observability_benchmark", forbidden)
    assert cli.main(["--replay", str(report_path), "--key-file", str(key_path)]) == 2
    assert "retained originals are inspection-only" in capsys.readouterr().err
