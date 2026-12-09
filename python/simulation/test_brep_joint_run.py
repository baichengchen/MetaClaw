"""Joint BRep preparation and volume gate tests with HFSS stand-ins."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adapters.hfss_construction import brep_joint_run as jr
from adapters.hfss_construction import brep_step_source
from metaclaw_core.geometry import geometry_python, scene_lowering
from metaclaw_core.geometry.harp_scene import LumpedPort
from metaclaw_core.geometry.model import box
from test_brep_geometry_consumers import Hfss, GuardedHfss, Modeler, source

TOOLS = Path(os.environ.get("METACLAW_USD_BREP_TOOLS") or Path(__file__).resolve().parents[2] / ".metaclaw/tools/usd-brep")
BOX_TRIANGLES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                          [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
GEOMETRY = {
    "ground": ((0, 0, -0.02), (2, 2, 0.0)),
    "slab": ((0, 0, 0), (2, 2, 0.5)),
    "patch": ((0.5, 0.5, 0.5), (1.5, 1.5, 0.52)),
}
VOLUMES = {"ground": 0.08, "slab": 2.0, "patch": 0.02}
PORT = LumpedPort("patch", "ground", (1.0, 1.0, 0.5), (1.0, 1.0, 0.0))
PREPARE_ARGS = {"scene_id": "s", "frequencies_hz": [1e9, 2e9], "port": PORT, "cell_mm": 0.1}
REQUEST_KEYS = {"scene", "candidate", "settings", "solver"}


def fake_pair():
    joint = {
        "schema": jr.JOINT_SCHEMA,
        "name": "t",
        "builds": 1,
        "kernel_parts": [
            {"id": "pin", "role": "conductor", "material": "pec", "volume_mm3": 10.0},
            {"id": "sleeve", "role": "dielectric", "material": "ptfe", "volume_mm3": 77.5},
        ],
        "hfss_volume_tolerance_relative": 1e-4,
        "harp_volume_tolerance_relative": 0.05,
    }
    lowered = {
        "schema": scene_lowering.LOWERING_SCHEMA,
        "status": "prepared_not_started",
        "request": {"scene": {"id": "s", "x": 1}, "candidate": {"id": "initial", "conductor_ids": []},
                    "settings": {"duration_ns": 2.0}},
        "voxel_report": [
            {"id": "pin", "kind": "solid", "voxel_volume_mm3": 10.1,
             "reference_volume_mm3": 10.0, "volume_relative_error": 0.01},
            {"id": "sleeve", "kind": "solid", "voxel_volume_mm3": 77.0,
             "reference_volume_mm3": 77.5, "volume_relative_error": -0.5 / 77.5},
        ],
    }
    return joint, lowered


@pytest.fixture
def passing_import(tmp_path):
    hfss = GuardedHfss(Modeler({"pin": [10.0], "sleeve": [77.5001]}))
    return jr.run_import_check(hfss, source(tmp_path))


def test_harp_evaluation_request_has_the_four_admitted_keys():
    _, lowered = fake_pair()
    before = deepcopy(lowered)
    request = jr.harp_evaluation_request(lowered)
    assert set(request) == REQUEST_KEYS
    assert request["solver"] == "harp_v1"
    request["scene"]["x"] = 2
    request["candidate"]["conductor_ids"].append("pin")
    request["settings"]["duration_ns"] = 3.0
    assert lowered == before

    with pytest.raises(brep_step_source.BrepStepSourceError):
        jr.harp_evaluation_request(dict(lowered, status="running"))
    lowered["request"]["extra"] = True
    with pytest.raises(brep_step_source.BrepStepSourceError):
        jr.harp_evaluation_request(lowered)


def test_run_import_check_imports_checks_and_never_analyzes(passing_import):
    assert passing_import["passed"] is True
    assert passing_import["analyze_called"] is False
    assert [row["id"] for row in passing_import["receipts"]] == ["pin", "sleeve"]
    assert passing_import["check"]["schema"] == "metaclaw.brep-hfss-import-check/1"


def test_run_import_check_refuses_a_design_that_is_not_empty(tmp_path):
    modeler = Modeler({"pin": [10.0]})
    src = source(tmp_path)
    assert modeler.import_3d_cad(src["parts"][0]["step_path"])
    with pytest.raises(brep_step_source.BrepStepSourceError, match="empty"):
        jr.run_import_check(Hfss(modeler), src)
    assert len(modeler.calls) == 1


def test_joint_gate_passes_with_matching_volumes_and_a_solved_scene(passing_import):
    joint, lowered = fake_pair()
    job = {"status": "succeeded", "solver": "harp_v1", "scene": lowered["request"]["scene"]}
    result = jr.joint_volume_check(joint, lowered, passing_import, job)
    assert result["passed"] is True
    assert result["volumes_match"] is True
    assert result["reasons"] == []

    result = jr.joint_volume_check(joint, lowered, dict(passing_import, analyze_called=True), job)
    assert result["passed"] is False
    assert result["analyze_called"] is True
    assert "the HFSS run called analyze" in result["reasons"]


def test_joint_gate_without_harp_job_reports_volumes_only(passing_import):
    result = jr.joint_volume_check(*fake_pair(), passing_import)
    assert result["volumes_match"] is True
    assert result["passed"] is False
    assert result["harp_job"]["supplied"] is False


def test_joint_gate_fails_on_hfss_volume_outside_tolerance(passing_import):
    import_run = deepcopy(passing_import)
    sleeve = import_run["check"]["parts"][1]
    sleeve["volume_relative_difference"] = 2e-4
    sleeve["passed"] = False
    import_run["check"]["passed"] = False
    result = jr.joint_volume_check(*fake_pair(), import_run)
    assert result["passed"] is False
    assert result["volumes_match"] is False
    assert "sleeve: HFSS volume does not match" in result["reasons"]


def test_joint_gate_fails_on_harp_voxel_volume_outside_tolerance(passing_import):
    joint, lowered = fake_pair()
    for error in (0.06, None, float("inf"), float("nan")):
        lowered["voxel_report"][1]["volume_relative_error"] = error
        result = jr.joint_volume_check(joint, lowered, passing_import)
        assert result["volumes_match"] is False
        assert "sleeve: HARP voxel volume does not match" in result["reasons"]


def test_joint_gate_fails_when_part_lists_differ(passing_import):
    joint, lowered = fake_pair()
    lowered["voxel_report"].pop()
    result = jr.joint_volume_check(joint, lowered, passing_import)
    assert "HARP scene parts differ from the build" in result["reasons"]


def test_joint_gate_fails_when_harp_job_solved_another_scene(passing_import):
    job = {"status": "succeeded", "solver": "harp_v1", "scene": {"id": "other"}}
    result = jr.joint_volume_check(*fake_pair(), passing_import, job)
    assert result["volumes_match"] is True
    assert result["passed"] is False
    assert "HARP job did not solve this scene" in result["reasons"]


def test_joint_gate_refuses_wrong_schemas(passing_import):
    joint, lowered = fake_pair()
    with pytest.raises(brep_step_source.BrepStepSourceError, match=jr.JOINT_SCHEMA):
        jr.joint_volume_check(dict(joint, schema="wrong"), lowered, passing_import)


def box_mesh(low, high):
    (x0, y0, z0), (x1, y1, z1) = low, high
    points = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                       [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    return points, BOX_TRIANGLES


def patch_draft():
    parts = []
    for part_id, role, material in (("ground", "conductor", "pec"),
                                   ("slab", "dielectric", "fr4_epoxy"),
                                   ("patch", "conductor", "pec")):
        low, high = GEOMETRY[part_id]
        parts.append({"id": part_id, "role": role, "material": material,
                      "shape": box(low, [hi - lo for lo, hi in zip(low, high)])})
    return {"name": "t", "parts": parts, "local_materials": {}}


class CountingService:
    def __init__(self):
        self.builds = 0

    def build(self, document, out_dir, *, chord_mm, step):
        self.builds += 1
        assert step is True
        out_dir.mkdir(parents=True, exist_ok=True)
        parts, steps, meshes = [], [], []
        for index, part in enumerate(document["parts"]):
            part_id = part["id"]
            volume = VOLUMES[part_id]
            bounds = GEOMETRY[part_id]
            parts.append({"id": part_id, "role": part["role"], "material": part["material"],
                          "volume_mm3": volume, "faces": 6, "bounds_mm": bounds, "index": index})
            step_path = out_dir / f"{part_id}.step"
            step_path.write_text("ISO-10303-21;", encoding="utf-8")
            steps.append({"id": part_id, "step": step_path.name,
                          "opencascade": {"solids": 1, "faces": 6, "volume_mm3": volume, "valid": True},
                          "volume_relative_deviation": 0.0})
            meshes.append(box_mesh(*bounds))
        manifest = {"name": "t", "kernel": "usd_brep", "kernel_version": "x", "parts": parts,
                    "materials": {"fr4_epoxy": {"epsilon_r": 4.4, "loss_tangent": 0.02}}}
        return SimpleNamespace(parts=parts, step=steps, manifest=manifest, meshes=lambda: meshes)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_prepare_joint_run_uses_one_build_for_both_consumers(tmp_path):
    draft = patch_draft()
    service = CountingService()
    joint = jr.prepare_joint_run(draft, tmp_path, service=service, **PREPARE_ARGS)
    assert service.builds == 1
    assert all((tmp_path / name).is_file() for name in jr.FILES.values())
    assert set(_json(tmp_path / "harp-request.json")) == REQUEST_KEYS
    parts = _json(tmp_path / "hfss-source.json")["parts"]
    assert {p["id"]: p["kernel_volume_mm3"] for p in parts} == VOLUMES
    assert joint["builds"] == 1
    with pytest.raises(brep_step_source.BrepStepSourceError, match="new or empty"):
        jr.prepare_joint_run(draft, tmp_path, service=service, **PREPARE_ARGS)
    assert service.builds == 1


@pytest.mark.skipif(geometry_python() is None or not (TOOLS / "usd_to_occt.exe").is_file(),
                    reason="USD BRep kernel or OpenCASCADE converters not installed")
def test_prepare_joint_run_with_the_real_kernel(tmp_path):
    joint = jr.prepare_joint_run(patch_draft(), tmp_path, **PREPARE_ARGS)
    assert all((tmp_path / name).is_file() for name in jr.FILES.values())
    parts = _json(tmp_path / "hfss-source.json")["parts"]
    assert all(p["opencascade"]["valid"] is True for p in parts)
    assert {p["id"]: p["kernel_volume_mm3"] for p in parts} == {
        p["id"]: p["volume_mm3"] for p in joint["kernel_parts"]
    }
    voxel_rows = _json(tmp_path / "lowered.json")["voxel_report"]
    assert all(abs(row["volume_relative_error"]) <= 0.05 for row in voxel_rows)


def test_cli_gate_writes_the_record(tmp_path, passing_import):
    joint, lowered = fake_pair()
    receipt = tmp_path / "receipt.json"
    out = tmp_path / "gate.json"
    for path, value in ((tmp_path / "joint.json", joint), (tmp_path / "lowered.json", lowered),
                        (receipt, {"import_run": passing_import})):
        path.write_text(json.dumps(value), encoding="utf-8")
    assert jr.main(["gate", "--dir", str(tmp_path), "--import-run", str(receipt), "--out", str(out)]) == 2
    assert _json(out)["schema"] == "metaclaw.brep-joint-volume-check/1"


def test_import_check_cli_records_failure_without_aedt(tmp_path, monkeypatch):
    class SavingHfss(GuardedHfss):
        saved = False

        def save_project(self):
            self.saved = True

    def run_cli(accept, out_name):
        hfss = SavingHfss(Modeler({"pin": [10.0], "sleeve": [77.5]}, accept=accept))

        @contextmanager
        def fake_session(project, *, session):
            assert project == tmp_path / "x.aedt"
            session.update({"hfss": hfss, "lease": {"pid": 1}, "release": None, "release_error": None})
            try:
                yield session
            finally:
                session["release"] = True

        monkeypatch.setattr(jr, "owned_hfss_session", fake_session)
        out = tmp_path / out_name
        status = jr.main(["import-check", "--source", str(src), "--project", str(tmp_path / "x.aedt"),
                          "--out", str(out)])
        assert hfss.saved is accept
        return status, _json(out)

    src = tmp_path / "source.json"
    src.write_text(json.dumps(source(tmp_path)), encoding="utf-8")
    status, receipt = run_cli(True, "passed.json")
    assert status == 0
    assert receipt["passed"] is True
    assert receipt["analyze_called"] is False
    assert receipt["lease"] == {"pid": 1} and receipt["release"] is True
    status, receipt = run_cli(False, "failed.json")
    assert status == 1
    assert receipt["error"] is not None
    assert receipt["release"] is True


def test_import_check_cli_keeps_release_when_the_session_fails_before_yield(tmp_path, monkeypatch):
    @contextmanager
    def failing_session(project, *, session):
        session.update({"hfss": None, "lease": {"pid": 7}, "release": None, "release_error": None})
        try:
            raise jr.BrepStepSourceError("HFSS desktop ownership mismatch")
            yield session  # pragma: no cover
        finally:
            session["release"] = True

    monkeypatch.setattr(jr, "owned_hfss_session", failing_session)
    src = tmp_path / "source.json"
    src.write_text(json.dumps(source(tmp_path)), encoding="utf-8")
    out = tmp_path / "receipt.json"
    assert jr.main(["import-check", "--source", str(src), "--project", str(tmp_path / "x.aedt"),
                    "--out", str(out)]) == 1
    receipt = _json(out)
    assert receipt["lease"] == {"pid": 7} and receipt["release"] is True
    assert "ownership mismatch" in receipt["error"] and receipt["import_run"] is None


def test_prepare_brep_step_parts_is_unchanged_by_the_extraction(tmp_path):
    document = patch_draft()
    fake_build = CountingService().build(document, tmp_path, chord_mm=0.02, step=True)
    expected = brep_step_source.step_source_from_build(fake_build, tmp_path)

    class FixedBuildService:
        def build(self, model, out_dir, *, chord_mm, step):
            assert model is document
            assert out_dir == tmp_path.resolve()
            assert chord_mm == 0.02 and step is True
            return fake_build

    assert brep_step_source.prepare_brep_step_parts(document, tmp_path, service=FixedBuildService()) == expected
