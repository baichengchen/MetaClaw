from metaclaw_core.yaml_io import read_yaml
from simulation.terminology import export_training_data as exporter


def test_export_writes_atomic_yaml_without_changing_example_values(tmp_path, monkeypatch):
    examples = [{"input": "μ resonance", "canonical_id": "study.frequency.solve", "since": "2024.2", "until": None}]
    monkeypatch.setattr(exporter, "TerminologyRegistry", lambda: object())
    monkeypatch.setattr(exporter, "iter_examples", lambda _: iter(examples))
    target = tmp_path / "examples.yaml"
    assert exporter.main([str(target)]) == 0
    assert target.read_text(encoding="utf-8").startswith("- ")
    assert read_yaml(target) == examples
