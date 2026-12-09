"""Port-verification tests for the witwin-maxwell backed witwin_integration.

These tests are designed to run in two tiers:

  * pure-logic tests always run, with or without witwin installed
    (gating logic, material DB fail-closed behavior, outcome labeling,
    three-step convention signatures);
  * tests marked ``skipif(not WITWIN_MAXWELL_AVAILABLE)`` exercise the real
    witwin.maxwell scene construction; a CUDA-only test prepares the native
    kernel and solver but launches no timesteps.
"""

from __future__ import annotations

import inspect
from importlib import metadata
import os
from metaclaw_core import yaml_io
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from modules import engine_registry
from modules import witwin_integration as witwin
from modules.simulation_outcome import outcome_contract_error


def test_pinned_witwin_models_a_volumetric_substrate(monkeypatch, tmp_path) -> None:
    try:
        installed = (metadata.version("witwin"), metadata.version("witwin-maxwell"))
    except metadata.PackageNotFoundError:
        pytest.skip("WiTwin distributions are absent from this environment")
    if installed != ("0.4.0", "0.5.1"):
        pytest.skip("This regression covers the Windows installer distribution pair")

    assert witwin.WITWIN_MAXWELL_AVAILABLE, witwin.WITWIN_IMPORT_ERRORS
    monkeypatch.setattr(witwin.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(witwin, "WITWIN_PROJECTS_DIR", tmp_path)
    for name in ("_global_scene", "_global_ref_scene", "_global_solve_result", "_global_project_tag"):
        monkeypatch.setattr(witwin, name, None)
    engine = witwin.WitwinEngineBackend()
    messages = []
    for thickness_mm in (1.0, 1.5):
        model = engine.model(
            "millimirror",
            {"substrate_material": "PLA", "substrate_thickness": thickness_mm},
            messages.append,
        )
        assert model["success"], model.get("error")
        assert model["engine_api"] == "witwin_maxwell"
        assert model["solver_execution_verified"] is False
        saved = yaml_io.read_yaml(Path(model["project_file"]))
        assert saved["schema"] == "metaclaw.witwin-scene-metadata/2"
        assert saved["metadata"]["substrate_thickness_mm"] == pytest.approx(thickness_mm)
        assert saved["metadata"]["substrate_material"] == "PLA"
        for scene in (witwin._global_scene, witwin._global_ref_scene):
            assert isinstance(scene, witwin._wmx.Scene)
            assert scene.boundary.face_kind("z", "high") == "pml"
        assert witwin._global_scene.boundary.face_kind("z", "low") == "pec"
        assert witwin._global_ref_scene.boundary.face_kind("z", "low") == "pml"
        (substrate,) = witwin._global_scene.structures
        assert not witwin._global_ref_scene.structures
        assert substrate.material.name == "PLA"
        assert substrate.material.geometry_mode == "volumetric"
        assert float(substrate.material.thickness_m) == pytest.approx(thickness_mm * 1e-3)
        assert float(substrate.material.eps_r) == pytest.approx(2.55)


def test_missing_witwin_does_not_eagerly_import_torch() -> None:
    code = """
import sys
from importlib.abc import MetaPathFinder

class MissingWitwin(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'witwin' or fullname.startswith('witwin.'):
            raise ModuleNotFoundError('Witwin deliberately absent in this test', name=fullname)

# Model an absent optional dependency, independently of the developer's
# installed Witwin version. An incompatible installed package may itself
# import Torch before its missing legacy API is detected.
sys.meta_path.insert(0, MissingWitwin())
from modules import witwin_integration as candidate
assert candidate.WITWIN_CORE_VERSION is None
assert not candidate.WITWIN_AVAILABLE
assert not candidate.WITWIN_MAXWELL_AVAILABLE
assert 'witwin.core' in candidate.WITWIN_IMPORT_ERRORS
if 'torch' in sys.modules:
    raise SystemExit('torch was imported even though Witwin is unavailable')
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parent,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout


def _write_bound_solve_evidence(tmp_path, result: dict) -> None:
    """Create the same hash-bound evidence shape required by report verification."""

    result["evidence_id"] = "1" * 32
    artifact = tmp_path / f"{result['project_tag']}_{result['evidence_id']}_maxwell_solve.yaml"
    payload = {
        "schema": witwin._SOLVE_EVIDENCE_SCHEMA,
        "engine": "witwin",
        "execution_mode": "witwin_maxwell_fdtd",
        "solver_execution_verified": True,
        "result_quantity": "S11_magnitude_from_flux_subtraction",
        "project_tag": result["project_tag"],
        "evidence_id": result["evidence_id"],
        "frequencies_ghz": np.asarray(result["freq_ghz"], dtype=float).tolist(),
        "s11_mag_db": np.asarray(result["s11_mag_db"], dtype=float).tolist(),
        "p_incident_w": np.asarray(result["p_incident_w"], dtype=float).tolist(),
        "p_reflected_w": np.asarray(result["p_reflected_w"], dtype=float).tolist(),
        "solver_stats_dut": {"steps_run": 20, "time_steps": 20, "dt": 1e-12},
        "solver_stats_reference": {
            "steps_run": 20,
            "time_steps": 20,
            "dt": 1e-12,
        },
    }
    artifact.write_text(yaml_io.dumps(payload), encoding="utf-8")
    result["solve_artifact"] = str(artifact)
    result["solve_artifact_sha256"] = witwin._sha256_file(artifact)


# ---------------------------------------------------------------------------
# Gating logic (always runs)
# ---------------------------------------------------------------------------

def test_gating_flags_are_booleans_and_consistent() -> None:
    assert isinstance(witwin.WITWIN_AVAILABLE, bool)
    assert isinstance(witwin.WITWIN_MAXWELL_AVAILABLE, bool)
    # WITWIN_AVAILABLE now means "legacy core API (SceneBase) present".
    if witwin.WITWIN_AVAILABLE:
        assert witwin.SceneBase is not None
    else:
        assert witwin.SceneBase is None
    if witwin.WITWIN_MAXWELL_AVAILABLE:
        assert witwin._wmx is not None
        assert hasattr(witwin._wmx, "Scene")
        assert hasattr(witwin._wmx, "Simulation")
    assert isinstance(witwin.WITWIN_IMPORT_ERRORS, dict)


def test_model_fails_closed_when_no_witwin_api_is_available(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "WITWIN_AVAILABLE", False)
    monkeypatch.setattr(witwin, "WITWIN_MAXWELL_AVAILABLE", False)

    result = witwin.model_unit_cell_witwin()

    assert result["success"] is False
    assert result["failure"]["category"] == "backend_unavailable"
    assert result["solver_execution_verified"] is False
    assert result["result_semantics_verified"] is False
    contract = result["outcome_contract"]
    assert contract["scientific_success"] is False
    assert contract["terminal"] is True
    assert "import_errors" in result["failure"]


def test_run_simulation_fails_closed_when_no_witwin_api_is_available(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "WITWIN_AVAILABLE", False)
    monkeypatch.setattr(witwin, "WITWIN_MAXWELL_AVAILABLE", False)
    monkeypatch.setattr(
        witwin, "_global_scene", SimpleNamespace(metadata={"frequency_ghz": 60.0})
    )

    result = witwin.run_simulation_witwin()

    assert result["success"] is False
    assert result["failure"]["category"] == "backend_unavailable"
    assert result["outcome_contract"]["scientific_success"] is False


def test_run_simulation_requires_a_scene() -> None:
    saved = witwin._global_scene
    try:
        witwin._global_scene = None
        result = witwin.run_simulation_witwin()
        assert result["success"] is False
        assert "No Witwin scene loaded" in result["error"]
        assert outcome_contract_error(result) is None
    finally:
        witwin._global_scene = saved


def test_maxwell_scene_predicate_rejects_plain_objects(monkeypatch) -> None:
    assert witwin._is_maxwell_scene(SimpleNamespace(metadata={})) is False
    assert witwin._is_maxwell_scene(None) is False
    monkeypatch.setattr(witwin, "WITWIN_MAXWELL_AVAILABLE", False)
    assert witwin._is_maxwell_scene(SimpleNamespace()) is False


def test_kernel_loader_fails_closed_without_maxwell(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "WITWIN_MAXWELL_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="witwin.maxwell is not importable"):
        witwin._ensure_native_fdtd_kernel()


def test_stable_abi_probe_covers_upstream_v3_operator_contract() -> None:
    assert set(witwin._FDTD_REQUIRED_STABLE_OPS) == {
        "update_magnetic_hx_standard_bounded",
        "update_magnetic_hy_standard_bounded",
        "update_magnetic_hz_standard_bounded",
        "update_electric_ex_standard_bounded",
        "update_electric_ey_standard_bounded",
        "update_electric_ez_standard_bounded",
        "sample_wire_emf",
        "update_wire_state",
        "deposit_wire_current",
    }


# ---------------------------------------------------------------------------
# Material DB mapping (always runs; object construction gated on witwin.core)
# ---------------------------------------------------------------------------

def test_unknown_material_never_becomes_vacuum() -> None:
    with pytest.raises(ValueError, match="Unknown Witwin material"):
        witwin._get_material("unreviewed-medium")


def test_material_db_covers_expected_media_classes() -> None:
    for name in ("PLA", "FR4_epoxy", "copper", "pec", "air", "vacuum"):
        assert name in witwin._MATERIAL_DB
    for props in witwin._MATERIAL_DB.values():
        assert set(props) == {"eps_r", "mu_r", "sigma_e"}
        assert props["eps_r"] >= 1.0
        assert props["sigma_e"] >= 0.0
    assert witwin._MATERIAL_DB["copper"]["sigma_e"] == pytest.approx(5.8e7)


@pytest.mark.skipif(witwin.Material is None, reason="witwin.core not installed")
def test_material_mapping_produces_witwin_materials() -> None:
    mat = witwin._get_material("PLA")
    assert float(mat.eps_r) == pytest.approx(2.55)
    assert float(mat.sigma_e) == 0.0
    assert mat.name == "PLA"

    explicit = witwin._get_material(
        "reviewed-custom", explicit_properties={"eps_r": 3.1, "mu_r": 1.0, "sigma_e": 0.02}
    )
    assert float(explicit.eps_r) == pytest.approx(3.1)
    assert float(explicit.sigma_e) == pytest.approx(0.02)


# ---------------------------------------------------------------------------
# Three-step convention / registry contract (always runs)
# ---------------------------------------------------------------------------

def test_three_step_convention_signatures() -> None:
    model_params = inspect.signature(witwin.model_unit_cell_witwin).parameters
    for expected in (
        "frequency_ghz",
        "substrate_material",
        "metal_material",
        "substrate_er",
        "substrate_thickness",
        "pattern_type",
        "cell_width_mm",
        "cell_height_mm",
        "skill_key",
    ):
        assert expected in model_params

    # Steps 2 and 3 take no required arguments (registry calls them bare).
    for fn in (witwin.run_simulation_witwin, witwin.generate_report_witwin):
        required = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (p.POSITIONAL_OR_KEYWORD, p.POSITIONAL_ONLY, p.KEYWORD_ONLY)
        ]
        assert required == []

    assert callable(witwin.simulate_skill_witwin)


def test_engine_backend_contract() -> None:
    backend = witwin.WitwinEngineBackend()
    assert isinstance(backend, engine_registry.EngineBackend)
    assert backend.engine_name == "witwin"
    for method in ("model", "solve", "report", "simulate_skill"):
        assert callable(getattr(backend, method))


def test_engine_backend_uses_reviewed_profile_and_phase_callback(monkeypatch) -> None:
    captured = {}
    phases = []

    def fake_model(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    monkeypatch.setattr(witwin, "model_unit_cell_witwin", fake_model)
    result = witwin.WitwinEngineBackend().model(
        "millimirror",
        {},
        log=lambda _message: None,
        phase=lambda *args: phases.append(args),
    )

    assert result["success"] is True
    assert captured["pattern_type"] == "passive_cuboid"
    assert captured["frequency_ghz"] == pytest.approx(60.0)
    assert captured["substrate_er"] == pytest.approx(2.55)
    assert phases and phases[0][0] == "Building Model"


def test_engine_backend_retains_analytical_pipeline_as_evidence_only(
    monkeypatch,
) -> None:
    backend = witwin.WitwinEngineBackend()
    monkeypatch.setattr(backend, "model", lambda *_args, **_kwargs: {"success": True})
    monkeypatch.setattr(
        backend,
        "solve",
        lambda *_args, **_kwargs: {
            "success": True,
            "execution_mode": "analytical_tlm",
            "solver_execution_verified": False,
        },
    )
    monkeypatch.setattr(
        backend,
        "report",
        lambda *_args, **_kwargs: {
            "success": True,
            "result_semantics_verified": False,
        },
    )

    result = backend.simulate_skill("millimirror", {}, log=lambda _message: None)

    assert result["success"] is False
    assert result["stage"] == "evidence_retained"
    assert result["outcome_contract"]["status"] == "evidence_only"
    assert result["solver_execution_verified"] is False
    assert outcome_contract_error(result) is None


# ---------------------------------------------------------------------------
# Outcome labeling (always runs, solver mocked)
# ---------------------------------------------------------------------------

def test_analytical_path_is_labeled_and_never_solver_verified(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "WITWIN_AVAILABLE", True)
    monkeypatch.setattr(witwin, "_is_legacy_scene", lambda _scene: True)
    monkeypatch.setattr(
        witwin,
        "_global_scene",
        SimpleNamespace(
            metadata={
                "frequency_ghz": 60.0,
                "substrate_eps_r": 2.55,
                "substrate_thickness_mm": 1.0,
                "cell_width_mm": 2.5,
            }
        ),
    )

    result = witwin.run_simulation_witwin()

    assert result["success"] is True
    assert result["execution_mode"] == "analytical_tlm"
    assert result["solver_execution_verified"] is False
    assert result["result_semantics_verified"] is False
    assert "no Witwin Maxwell solve" in result["message"]


def test_analytical_report_is_not_semantics_verified(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(witwin, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(witwin, "_global_project_tag", "unit_test_tag")
    monkeypatch.setattr(
        witwin,
        "_global_solve_result",
        {
            "execution_mode": "analytical_tlm",
            "freq_ghz": np.array([59.0, 60.0, 61.0]),
            "s11_mag_db": np.array([-0.1, -0.2, -0.1]),
            "s11_phase_deg": np.array([100.0, 90.0, 80.0]),
        },
    )

    result = witwin.generate_report_witwin()

    assert result["success"] is True
    assert result["execution_mode"] == "analytical_tlm"
    assert result["result_semantics_verified"] is False
    assert "not solver output" in result["message"]
    csv_text = (tmp_path / "unit_test_tag_S11.csv").read_text(encoding="utf-8")
    assert "S11 Phase [deg]" in csv_text


def test_fullwave_report_requires_solve_artifact(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(witwin, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(witwin, "WITWIN_PROJECTS_DIR", tmp_path)
    monkeypatch.setattr(witwin, "_global_project_tag", "unit_test_fw")

    base_result = {
        "execution_mode": "witwin_maxwell_fdtd",
        "project_tag": "unit_test_fw",
        "freq_ghz": np.array([59.0, 60.0, 61.0]),
        "s11_mag_db": np.array([-0.01, -0.02, -0.01]),
        "s11_phase_deg": None,
        "p_incident_w": np.array([1.0, 1.0, 1.0]),
        "p_reflected_w": np.array([0.9977, 0.9954, 0.9977]),
        "solver_execution_verified": True,
    }
    _write_bound_solve_evidence(tmp_path, base_result)
    monkeypatch.setattr(witwin, "_global_solve_result", dict(base_result))
    result = witwin.generate_report_witwin()
    assert result["success"] is True
    assert result["execution_mode"] == "witwin_maxwell_fdtd"
    assert result["result_semantics_verified"] is True
    assert result["s11_phase_available"] is False

    # Without a retained solver artifact the same data must NOT be verified.
    missing = dict(base_result)
    missing["solve_artifact"] = str(tmp_path / "missing.yaml")
    monkeypatch.setattr(witwin, "_global_solve_result", missing)
    result = witwin.generate_report_witwin()
    assert result["success"] is True
    assert result["result_semantics_verified"] is False


def test_fullwave_report_rejects_tampered_or_misaligned_evidence(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(witwin, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(witwin, "WITWIN_PROJECTS_DIR", tmp_path)
    monkeypatch.setattr(witwin, "_global_project_tag", "tamper_test")
    solve_result = {
        "execution_mode": "witwin_maxwell_fdtd",
        "project_tag": "tamper_test",
        "freq_ghz": np.array([59.0, 60.0]),
        "s11_mag_db": np.array([-1.0, -2.0]),
        "s11_phase_deg": None,
        "p_incident_w": np.ones(2),
        "p_reflected_w": np.array([0.8, 0.7]),
        "solver_execution_verified": True,
    }
    _write_bound_solve_evidence(tmp_path, solve_result)
    artifact = Path(solve_result["solve_artifact"])
    artifact.write_text(artifact.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    monkeypatch.setattr(witwin, "_global_solve_result", solve_result)

    result = witwin.generate_report_witwin()

    assert result["success"] is True
    assert result["result_semantics_verified"] is False
    assert "solve_artifact_digest_mismatch" in result["scientific_claim_blockers"]

    solve_result["s11_mag_db"] = np.array([-1.0])
    result = witwin.generate_report_witwin()
    assert result["success"] is False
    assert result["failure"]["category"] == "solve_result_invalid"


def test_failed_rerun_clears_previous_solve_result(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "_global_solve_result", {"stale": True})
    monkeypatch.setattr(witwin, "_global_scene", None)

    result = witwin.run_simulation_witwin()

    assert result["success"] is False
    assert witwin._global_solve_result is None


def test_non_scene_object_never_enters_analytical_fallback(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "WITWIN_AVAILABLE", False)
    monkeypatch.setattr(witwin, "WITWIN_MAXWELL_AVAILABLE", True)
    monkeypatch.setattr(witwin, "_is_maxwell_scene", lambda _scene: False)
    monkeypatch.setattr(witwin, "_is_legacy_scene", lambda _scene: False)
    monkeypatch.setattr(witwin, "_global_scene", SimpleNamespace(metadata={}))

    result = witwin.run_simulation_witwin()

    assert result["success"] is False
    assert result["failure"]["category"] == "scene_api_mismatch"
    assert witwin._global_solve_result is None


def test_simulate_skill_labels_analytical_as_evidence_only(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "model_unit_cell_witwin", lambda **_kwargs: {"success": True})
    monkeypatch.setattr(
        witwin,
        "run_simulation_witwin",
        lambda: {
            "success": True,
            "mode": "analytical_tlm",
            "solver_execution_verified": False,
        },
    )
    monkeypatch.setattr(
        witwin,
        "generate_report_witwin",
        lambda: {"success": True, "report_file": "estimate.csv"},
    )

    result = witwin.simulate_skill_witwin()

    assert result["success"] is False
    assert result["execution_mode"] == "analytical_tlm"
    assert result["solver_execution_verified"] is False
    assert result["result_semantics_verified"] is False
    assert result["outcome_contract"]["status"] == "evidence_only"
    assert outcome_contract_error(result) is None


def test_simulate_skill_promotes_only_verified_fullwave_solves(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "model_unit_cell_witwin", lambda **_kwargs: {"success": True})
    monkeypatch.setattr(
        witwin,
        "run_simulation_witwin",
        lambda: {
            "success": True,
            "execution_mode": "witwin_maxwell_fdtd",
            "solver_execution_verified": True,
            "solve_artifact": "evidence.yaml",
        },
    )
    monkeypatch.setattr(
        witwin,
        "generate_report_witwin",
        lambda: {
            "success": True,
            "report_file": "s11.csv",
            "result_semantics_verified": True,
        },
    )

    result = witwin.simulate_skill_witwin()

    assert result["success"] is True
    assert result["execution_mode"] == "witwin_maxwell_fdtd"
    assert result["solver_execution_verified"] is True
    assert result["result_semantics_verified"] is True
    assert result["outcome_contract"]["scientific_success"] is True
    assert outcome_contract_error(result) is None


def test_simulate_skill_never_promotes_unverified_fullwave_report(monkeypatch) -> None:
    monkeypatch.setattr(witwin, "model_unit_cell_witwin", lambda **_kwargs: {"success": True})
    monkeypatch.setattr(
        witwin,
        "run_simulation_witwin",
        lambda: {
            "success": True,
            "execution_mode": "witwin_maxwell_fdtd",
            "solver_execution_verified": True,
        },
    )
    # Report step could not verify semantics (e.g. missing solver artifact).
    monkeypatch.setattr(
        witwin,
        "generate_report_witwin",
        lambda: {"success": True, "report_file": "s11.csv", "result_semantics_verified": False},
    )

    result = witwin.simulate_skill_witwin()

    assert result["success"] is False
    assert result["stage"] == "evidence_retained"
    assert result["solver_execution_verified"] is True
    assert result["outcome_contract"]["status"] == "evidence_only"
    assert "analytical" not in result["message"].lower()
    assert outcome_contract_error(result) is None


def test_fullwave_solve_fails_closed_without_reference_scene(monkeypatch) -> None:
    class _FakeMaxwellScene:
        metadata = {"frequencies_hz": [60e9]}

    monkeypatch.setattr(witwin, "_is_maxwell_scene", lambda scene: True)
    monkeypatch.setattr(witwin, "_global_scene", _FakeMaxwellScene())
    monkeypatch.setattr(witwin, "_global_ref_scene", None)

    result = witwin.run_simulation_witwin()

    assert result["success"] is False
    assert result["failure"]["category"] == "missing_reference_scene"
    assert result["solver_execution_verified"] is False
    assert outcome_contract_error(result) is None


# ---------------------------------------------------------------------------
# Real witwin.maxwell scene construction (no solver launch)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not witwin.WITWIN_MAXWELL_AVAILABLE, reason="witwin.maxwell not installed"
)
def test_model_builds_maxwell_scene_pair(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(witwin, "WITWIN_PROJECTS_DIR", tmp_path)

    result = witwin.model_unit_cell_witwin(
        frequency_ghz=60.0,
        substrate_material="PLA",
        metal_material="copper",
        substrate_er=2.55,
        substrate_thickness=1.0,
        cell_width_mm=2.5,
        cell_height_mm=2.5,
        pattern_type="passive_cuboid",
        skill_key="millimirror",
    )

    assert result["success"] is True, result.get("error")
    assert result["engine_api"] == "witwin_maxwell"
    assert isinstance(witwin._global_scene, witwin._wmx.Scene)
    assert isinstance(witwin._global_ref_scene, witwin._wmx.Scene)

    meta = witwin._global_scene.metadata
    assert meta["engine_api"] == "witwin_maxwell_fdtd"
    assert meta["ground_model"] == "pec_boundary"
    assert len(meta["frequencies_hz"]) == witwin._FW_FREQ_POINTS
    assert witwin._global_scene.boundary.face_kind("z", "low") == "pec"
    assert witwin._global_scene.boundary.face_kind("z", "high") == "pml"
    assert witwin._global_scene.boundary.face_kind("x", "low") == "periodic"
    # Reference scene must be fully absorbing along z (no grounded reflection).
    assert witwin._global_ref_scene.boundary.face_kind("z", "low") == "pml"
    assert witwin._global_ref_scene.structures == []
    # Both scenes carry the same flux monitor for the normalization ratio.
    assert [m.name for m in witwin._global_scene.monitors] == [witwin._S11_FLUX_MONITOR]
    assert [m.name for m in witwin._global_ref_scene.monitors] == [witwin._S11_FLUX_MONITOR]

    meta_file = tmp_path / f"{result['project_name']}_meta.yaml"
    assert meta_file.is_file()
    assert yaml_io.loads(meta_file.read_text(encoding="utf-8"))["metadata"]["pattern"] == "passive_cuboid"


@pytest.mark.skipif(
    not witwin.WITWIN_MAXWELL_AVAILABLE, reason="witwin.maxwell not installed"
)
def test_model_sanitizes_artifact_tag_and_failed_rebuild_clears_state(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(witwin, "WITWIN_PROJECTS_DIR", tmp_path)
    built = witwin.model_unit_cell_witwin(skill_key="../../outside\\attempt")
    assert built["success"] is True
    project_file = Path(built["project_file"])
    assert project_file.parent == tmp_path
    assert project_file.is_file()
    assert ".." not in project_file.name

    rejected = witwin.model_unit_cell_witwin(frequency_ghz="not-a-number")
    assert rejected["success"] is False
    assert rejected["failure"]["category"] == "invalid_input"
    assert witwin._global_scene is None
    assert witwin._global_ref_scene is None
    assert witwin._global_solve_result is None
    assert witwin._global_project_tag is None


@pytest.mark.skipif(
    not (
        witwin.WITWIN_MAXWELL_AVAILABLE
        and witwin.torch is not None
        and witwin.torch.cuda.is_available()
    ),
    reason="native Witwin CUDA preparation is unavailable",
)
def test_native_cuda_scene_prepares_without_launching_timesteps(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(witwin, "WITWIN_PROJECTS_DIR", tmp_path)
    built = witwin.model_unit_cell_witwin(skill_key="prepare_only")
    assert built["success"] is True, built.get("error")

    kernel = witwin._ensure_native_fdtd_kernel()
    assert kernel["loaded"] is True
    simulation = witwin._wmx.Simulation.fdtd(
        witwin._global_scene,
        frequencies=witwin._global_scene.metadata["frequencies_hz"],
        cuda_graph=False,
    )
    prepared = simulation.prepare()
    assert prepared.solver.Nx > 2
    assert prepared.solver.Ny > 2
    assert prepared.solver.Nz > 2 * witwin._FW_PML_LAYERS
    assert prepared.solver.dt > 0.0
    assert prepared.solver.last_solve_elapsed_s is None

    del prepared, simulation
    witwin.torch.cuda.empty_cache()


@pytest.mark.skipif(
    not witwin.WITWIN_MAXWELL_AVAILABLE, reason="witwin.maxwell not installed"
)
def test_model_rejects_unknown_pattern_and_bad_inputs() -> None:
    result = witwin.model_unit_cell_witwin(pattern_type="not_a_pattern")
    assert result["success"] is False
    assert "not yet supported" in result["error"]

    result = witwin.model_unit_cell_witwin(frequency_ghz=-1.0)
    assert result["success"] is False
    assert "finite and positive" in result["error"]
    assert outcome_contract_error(result) is None

    result = witwin.model_unit_cell_witwin(substrate_material="   ")
    assert result["success"] is False

    result = witwin.model_unit_cell_witwin(frequency_ghz="not-a-number")
    assert result["success"] is False
    assert result["failure"]["category"] == "invalid_input"
