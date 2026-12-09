from __future__ import annotations

import importlib.util
from metaclaw_core import yaml_io
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "run_uniform_remainder_benchmark.py"


def _load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "run_uniform_remainder_benchmark_cli", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _minimal_report(key_id: str = "test-evaluator") -> dict[str, object]:
    return {
        "benchmark_definition": {
            "evaluator_key_id": key_id,
            "hmac_key_scope": "public_default_reproducibility_key",
        },
        "integrity_envelope": {"evaluator_key_id": key_id},
        "report_sha256": "a" * 64,
        "deterministic_results_sha256": "b" * 64,
        "claims": {
            "hmac_authenticity_or_nonrepudiation": False,
            "third_party_attestation": False,
            "native_solver_evidence": False,
            "performance_claim_authorized": False,
        },
    }


def test_generation_requires_an_explicit_output_before_compute(
    monkeypatch, capsys
) -> None:
    cli = _load_cli()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("benchmark must not run")

    monkeypatch.setattr(cli, "write_uniform_remainder_benchmark", forbidden)
    assert cli.main([]) == 2
    assert "requires an explicit --output" in capsys.readouterr().err


def test_generation_refuses_existing_output_before_compute(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    output = tmp_path / "retained.yaml"
    output.write_text("do not replace", encoding="utf-8")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("benchmark must not run")

    monkeypatch.setattr(cli, "write_uniform_remainder_benchmark", forbidden)
    assert cli.main(["--output", str(output)]) == 2
    assert output.read_text(encoding="utf-8") == "do not replace"
    assert "refusing to overwrite" in capsys.readouterr().err


def test_generation_uses_the_fixed_full_configuration_and_discloses_public_key(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    output = tmp_path / "new.yaml"
    captured = {}

    def fake_write(path, config):
        captured["path"] = path
        captured["config"] = config
        return _minimal_report("metaclaw-uniform-remainder-evaluator-v1")

    monkeypatch.setattr(cli, "write_uniform_remainder_benchmark", fake_write)
    assert cli.main(["--output", str(output)]) == 0
    assert captured["path"] == output
    assert captured["config"] == cli.UniformRemainderBenchmarkConfig()
    result = yaml_io.loads(capsys.readouterr().out)
    assert result["mode"] == "generate"
    assert result["configuration"] == "fixed_full"
    assert result["hmac_key_scope"] == "public_default_reproducibility_key"
    assert result["hmac_authenticity_or_nonrepudiation"] is False
    assert result["third_party_attestation"] is False
    assert result["performance_claim_authorized"] is False


def test_generation_consumes_external_key_bytes_exactly(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    output = tmp_path / "new.yaml"
    key_path = tmp_path / "evaluator.key"
    raw_key = b"0123456789abcdef0123456789abcdef\n"
    key_path.write_bytes(raw_key)
    captured = {}

    def fake_write(path, config):
        captured["config"] = config
        report = _minimal_report("private-evaluator")
        report["benchmark_definition"][
            "hmac_key_scope"
        ] = "externally_supplied_shared_key"
        return report

    monkeypatch.setattr(cli, "write_uniform_remainder_benchmark", fake_write)
    assert (
        cli.main(
            [
                "--output",
                str(output),
                "--key-file",
                str(key_path),
                "--key-id",
                "private-evaluator",
            ]
        )
        == 0
    )
    config = captured["config"]
    assert config.evaluator_integrity_key == raw_key
    assert config.evaluator_key_id == "private-evaluator"
    result = yaml_io.loads(capsys.readouterr().out)
    assert result["hmac_key_scope"] == "externally_supplied_shared_key"
    assert result["hmac_authenticity_or_nonrepudiation"] is False


def test_externally_keyed_generation_requires_an_explicit_key_id(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    key_path = tmp_path / "evaluator.key"
    key_path.write_bytes(b"abcdefghijklmnopqrstuvwxyz-123456")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("benchmark must not run without an external key ID")

    monkeypatch.setattr(cli, "write_uniform_remainder_benchmark", forbidden)
    assert (
        cli.main(
            [
                "--output",
                str(tmp_path / "report.yaml"),
                "--key-file",
                str(key_path),
            ]
        )
        == 2
    )
    assert "requires an explicit --key-id" in capsys.readouterr().err


def test_replay_uses_report_key_id_and_out_of_band_key(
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

    def fake_replay(value, *, trusted_integrity_keys):
        captured["report"] = value
        captured["keys"] = trusted_integrity_keys
        return {
            "valid": True,
            "semantic_replay_verified": True,
            "native_solver_evidence": False,
            "maxwell_physics_certified": False,
            "performance_claim_authorized": False,
        }

    monkeypatch.setattr(cli, "replay_uniform_remainder_benchmark", fake_replay)
    assert cli.main(["--replay", str(report_path), "--key-file", str(key_path)]) == 0
    assert captured["report"] == report
    assert captured["keys"] == {"test-evaluator": raw_key}
    result = yaml_io.loads(capsys.readouterr().out)
    assert result["mode"] == "semantic_replay"
    assert result["semantic_replay_verified"] is True
    assert result["hmac_authenticity_or_nonrepudiation"] is False
    assert result["independent_scientific_validation"] is False


def test_replay_requires_key_and_rejects_key_id_mismatch_before_rerun(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    report_path = tmp_path / "report.yaml"
    report_path.write_text(yaml_io.dumps(_minimal_report()), encoding="utf-8")
    assert cli.main(["--replay", str(report_path)]) == 2
    assert "requires --key-file" in capsys.readouterr().err

    key_path = tmp_path / "evaluator.key"
    key_path.write_bytes(b"abcdefghijklmnopqrstuvwxyz-123456")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("replay must not run after key-ID mismatch")

    monkeypatch.setattr(cli, "replay_uniform_remainder_benchmark", forbidden)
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


def test_replay_rejects_ambiguous_or_nonfinite_json_before_verification(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli()
    key_path = tmp_path / "evaluator.key"
    key_path.write_bytes(b"abcdefghijklmnopqrstuvwxyz-123456")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("verification must not receive invalid JSON")

    monkeypatch.setattr(cli, "replay_uniform_remainder_benchmark", forbidden)

    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text(
        '{"integrity_envelope":{"evaluator_key_id":"a",' '"evaluator_key_id":"b"}}',
        encoding="utf-8",
    )
    assert cli.main(["--replay", str(duplicate), "--key-file", str(key_path)]) == 2
    assert "not valid UTF-8 YAML" in capsys.readouterr().err

    nonfinite = tmp_path / "nonfinite.yaml"
    nonfinite.write_text('metric: .nan\n', encoding="utf-8")
    assert cli.main(["--replay", str(nonfinite), "--key-file", str(key_path)]) == 2
    assert "not valid UTF-8 YAML" in capsys.readouterr().err


def test_replay_refuses_original_json_path_without_running(tmp_path: Path, monkeypatch, capsys) -> None:
    cli = _load_cli()
    report_path = tmp_path / "original.json"
    report_path.write_text("{}", encoding="utf-8")
    key_path = tmp_path / "synthetic.key"
    key_path.write_bytes(b"abcdefghijklmnopqrstuvwxyz-123456")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("original report must not reach current replay")

    monkeypatch.setattr(cli, "replay_uniform_remainder_benchmark", forbidden)
    assert cli.main(["--replay", str(report_path), "--key-file", str(key_path)]) == 2
    assert "retained originals are inspection-only" in capsys.readouterr().err
