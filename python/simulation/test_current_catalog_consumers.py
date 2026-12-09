"""Current catalog selection only; no real libraries, evaluations or solvers."""

from simulation import eval_efficiency
from simulation.materials import REMCOM_LIBRARY_PATH
from simulation.simir import material_grounding


def test_efficiency_inventory_selects_current_skill_files(tmp_path, monkeypatch):
    for name in ("zeta.yaml", "alpha.yaml", "retained.json", "note.txt"):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    (tmp_path / "directory.yaml").mkdir()
    monkeypatch.setattr(eval_efficiency, "SKILLS_DIR", tmp_path)
    assert eval_efficiency.get_all_skills() == ["alpha", "zeta"]


def test_grounding_uses_canonical_remcom_yaml_fallback(tmp_path, monkeypatch):
    assert material_grounding.REMCOM_LIBRARY_PATH == REMCOM_LIBRARY_PATH
    assert REMCOM_LIBRARY_PATH.suffix == ".yaml"
    fallback = tmp_path / REMCOM_LIBRARY_PATH.name
    fallback.write_text("fixture", encoding="utf-8")
    monkeypatch.delenv("METACLAW_MATERIAL_LIBRARY_PATH", raising=False)
    monkeypatch.setattr(material_grounding, "DEFAULT_LIBRARY_PATH", tmp_path / "absent.yaml")
    monkeypatch.setattr(material_grounding, "REMCOM_LIBRARY_PATH", fallback)
    captured = []
    expected = material_grounding.MaterialGroundingContext(store=None, library_path=str(fallback))

    def fake_load(path, *, explicit):
        captured.append((path, explicit))
        return expected

    monkeypatch.setattr(material_grounding, "_load_store_path", fake_load)
    assert material_grounding.load_material_grounding_context() is expected
    assert captured == [(fallback, False)]
