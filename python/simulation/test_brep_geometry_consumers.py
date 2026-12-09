"""Consumers of the shared USD BRep layer: HFSS STEP source and the Hydra-R3D model.

The HFSS import is exercised against a recording stand-in; no AEDT session is started.
Kernel-backed cases are skipped when no interpreter has `usd_brep` or the OpenCASCADE
converters are not installed.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from adapters.hfss_construction import brep_step_source
from metaclaw_core import geometry as g

TOOLS = Path(os.environ.get("METACLAW_USD_BREP_TOOLS") or Path(__file__).resolve().parents[2] / ".metaclaw/tools/usd-brep")
needs_kernel = pytest.mark.skipif(g.geometry_python() is None, reason="no interpreter with usd_brep")
needs_step = pytest.mark.skipif(g.geometry_python() is None or not (TOOLS / "usd_to_occt.exe").is_file(),
                                reason="USD BRep kernel or OpenCASCADE converters not installed")


class Body:
    def __init__(self, name: str, volume: float) -> None:
        self.name, self.volume, self.material_name, self.solve_inside = name, volume, "vacuum", True


class Material:
    permittivity = permeability = dielectric_loss_tangent = conductivity = None


class Materials:
    def __init__(self) -> None:
        self.created: dict[str, Material] = {}

    def exists_material(self, name: str) -> bool:
        return name in self.created

    def add_material(self, name: str) -> Material:
        self.created[name] = Material()
        return self.created[name]


class Modeler:
    """Stand-in: each import adds one body per expected solid, with a scripted volume."""

    model_units = "mm"

    def __init__(self, volumes: dict[str, list[float]], accept: bool = True) -> None:
        self.bodies: dict[str, Body] = {}
        self.volumes, self.accept, self.calls = volumes, accept, []

    @property
    def object_names(self) -> list[str]:
        return [body.name for body in self.bodies.values()]

    def __getitem__(self, name: str) -> Body:
        return next(body for body in self.bodies.values() if body.name == name)

    def import_3d_cad(self, path: str, healing: bool = True):
        self.calls.append((Path(path).name, healing))
        if not self.accept:
            return False
        stem = Path(path).stem
        for index, volume in enumerate(self.volumes[stem]):
            key = f"imported_{stem}_{index}"
            self.bodies[key] = Body(key, volume)
        return True


class Hfss:
    def __init__(self, modeler: Modeler) -> None:
        self.modeler, self.materials = modeler, Materials()


class GuardedHfss(Hfss):
    """Fails the test if anything tries to solve."""

    def analyze(self, *args, **kwargs):
        raise AssertionError("analyze called")

    analyze_setup = analyze_nominal = analyze


def source(tmp_path: Path) -> dict:
    parts = []
    for part_id, role, material, volume in (("pin", "conductor", "pec", 10.0), ("sleeve", "dielectric", "ptfe", 77.5)):
        (tmp_path / f"{part_id}.step").write_text("ISO-10303-21;")
        record = {"id": part_id, "role": role, "step_path": str(tmp_path / f"{part_id}.step"),
                  "hfss_material": material, "solve_inside": role == "dielectric", "kernel_volume_mm3": volume,
                  "opencascade": {"solids": 1}}
        if role == "dielectric":
            record["material_properties"] = {"epsilon_r": 2.1, "mu_r": 1.0, "loss_tangent": 0.0002}
        parts.append(record)
    return {"schema": brep_step_source.SCHEMA, "units": "mm", "parts": parts}


def test_import_names_bodies_assigns_materials_and_never_heals(tmp_path):
    hfss = Hfss(Modeler({"pin": [10.0], "sleeve": [77.5001]}))
    receipts = brep_step_source.import_brep_step_parts(hfss, source(tmp_path))
    assert hfss.modeler.calls == [("pin.step", False), ("sleeve.step", False)]
    assert sorted(hfss.modeler.object_names) == ["pin", "sleeve"]
    assert hfss.modeler["pin"].material_name == "pec" and hfss.modeler["pin"].solve_inside is False
    assert hfss.modeler["sleeve"].material_name == "ptfe" and hfss.modeler["sleeve"].solve_inside is True
    created = hfss.materials.created["ptfe"]
    assert created.permittivity == 2.1 and created.dielectric_loss_tangent == 0.0002
    assert all(r["solve_performed"] is False and r["native_healing"] is False for r in receipts)
    assert receipts[1]["volume_relative_deviation"] == pytest.approx(0.0001 / 77.5)


def test_import_refuses_wrong_volume_wrong_body_count_and_refused_import(tmp_path):
    with pytest.raises(brep_step_source.BrepStepSourceError, match="deviates"):
        brep_step_source.import_brep_step_parts(Hfss(Modeler({"pin": [10.5], "sleeve": [77.5]})), source(tmp_path))
    with pytest.raises(brep_step_source.BrepStepSourceError, match="expected 1 imported bodies, found 2"):
        brep_step_source.import_brep_step_parts(Hfss(Modeler({"pin": [5.0, 5.0], "sleeve": [77.5]})), source(tmp_path))
    with pytest.raises(brep_step_source.BrepStepSourceError, match="refused"):
        brep_step_source.import_brep_step_parts(Hfss(Modeler({}, accept=False)), source(tmp_path))


def test_import_refuses_other_units_and_unknown_source(tmp_path):
    modeler = Modeler({"pin": [10.0], "sleeve": [77.5]})
    modeler.model_units = "meter"
    with pytest.raises(brep_step_source.BrepStepSourceError, match="millimetre"):
        brep_step_source.import_brep_step_parts(Hfss(modeler), source(tmp_path))
    with pytest.raises(brep_step_source.BrepStepSourceError, match="unsupported"):
        brep_step_source.import_brep_step_parts(Hfss(Modeler({})), {"schema": "other", "units": "mm", "parts": []})


@needs_step
def test_prepare_writes_one_checked_step_per_part(tmp_path):
    model = g.BrepModel("launch")
    model.add_material("ptfe", epsilon_r=2.1, loss_tangent=0.0002)
    model.add_part("pin", g.cylinder((0, 0, -6), 0.635, 8.5), role="conductor")
    model.add_part("sleeve", g.difference(g.cylinder((0, 0, -6), 2.05, 6.5), g.cylinder((0, 0, -7), 0.635, 8.5)),
                   role="dielectric", material="ptfe")
    plan = brep_step_source.prepare_brep_step_parts(model, tmp_path)
    assert plan["schema"] == brep_step_source.SCHEMA and plan["solve_performed"] is False
    pin, sleeve = plan["parts"]
    assert Path(pin["step_path"]).is_file() and Path(sleeve["step_path"]).is_file()
    assert pin["hfss_material"] == "pec" and pin["solve_inside"] is False
    assert sleeve["solve_inside"] is True and sleeve["material_properties"]["epsilon_r"] == 2.1
    assert all(p["opencascade"]["valid"] and abs(p["step_volume_relative_deviation"]) < 1e-6 for p in plan["parts"])
    hfss = Hfss(Modeler({"pin": [pin["kernel_volume_mm3"]], "sleeve": [sleeve["kernel_volume_mm3"]]}))
    assert [r["id"] for r in brep_step_source.import_brep_step_parts(hfss, plan)] == ["pin", "sleeve"]


@needs_kernel
def test_hydra_r3d_parts_fill_the_envelope(tmp_path):
    from filterlib.hydra_r3d import generate_hydra_r3d_design
    from filterlib.hydra_r3d_brep import HOUSING_LAYERS_MM, export_hydra_r3d_brep

    design = generate_hydra_r3d_design()
    built = export_hydra_r3d_brep(design, tmp_path / "hydra", step=False)
    assert [p["id"] for p in built.parts] == ["air_void"] + [name for name, _, _ in HOUSING_LAYERS_MM]
    assert all(p["manifold_solid"] for p in built.parts)
    size = design.physical_spec["envelope"]["size_mm"]
    envelope = float(size[0]) * float(size[1]) * HOUSING_LAYERS_MM[-1][2]
    assert sum(p["volume_mm3"] for p in built.parts) == pytest.approx(envelope, rel=1e-8)
    assert (tmp_path / "hydra" / "model.gltf").stat().st_size > 1000


@pytest.fixture
def imported_brep_design(tmp_path):
    src = source(tmp_path)
    hfss = GuardedHfss(Modeler({"pin": [10.0], "sleeve": [77.5]}))
    brep_step_source.import_brep_step_parts(hfss, src)
    return hfss, src


def test_import_check_passes_after_import(imported_brep_design):
    hfss, src = imported_brep_design
    record = brep_step_source.check_brep_hfss_import(hfss, src)
    assert record["schema"] == brep_step_source.IMPORT_CHECK_SCHEMA
    assert record["passed"] is True
    assert record["extra_objects"] == []
    assert [part["id"] for part in record["parts"]] == ["pin", "sleeve"]
    for part in record["parts"]:
        assert part["passed"] is True
        assert part["volume_relative_difference"] == pytest.approx(0.0)
    assert record["volume_tolerance_relative"] == 1e-4
    assert record["read_only"] is True
    assert record["solve_performed"] is False
    assert record["analyze_called"] is False


def test_import_check_reports_missing_part(imported_brep_design):
    hfss, src = imported_brep_design
    sleeve_key = next(key for key, body in hfss.modeler.bodies.items() if body.name == "sleeve")
    del hfss.modeler.bodies[sleeve_key]
    record = brep_step_source.check_brep_hfss_import(hfss, src)
    pin, sleeve = record["parts"]
    assert record["passed"] is False
    assert sleeve["missing_objects"] == ["sleeve"]
    assert sleeve["hfss_volume_mm3"] is None
    assert sleeve["reasons"][0].startswith("missing: sleeve")
    assert pin["passed"] is True


def test_import_check_reports_extra_object(imported_brep_design):
    hfss, src = imported_brep_design
    hfss.modeler.bodies["stray"] = Body("stray", 1.0)
    record = brep_step_source.check_brep_hfss_import(hfss, src)
    assert record["extra_objects"] == ["stray"]
    assert all(part["passed"] for part in record["parts"])
    assert record["passed"] is False


def test_import_check_reports_volume_mismatch_at_frozen_tolerance(imported_brep_design):
    hfss, src = imported_brep_design
    body = hfss.modeler["sleeve"]
    body.volume = 77.5 * (1 + 2e-4)
    record = brep_step_source.check_brep_hfss_import(hfss, src)
    sleeve = record["parts"][1]
    assert sleeve["passed"] is False
    assert len(sleeve["reasons"]) == 1
    assert sleeve["reasons"][0].startswith("volume differs by +2.000e-04")
    assert sleeve["volume_relative_difference"] == pytest.approx(2e-4)

    body.volume = 77.5 * (1 + 0.5e-4)
    assert brep_step_source.check_brep_hfss_import(hfss, src)["passed"] is True


@pytest.mark.parametrize("volume", [float("nan"), float("inf"), 0.0, -1.0])
def test_import_check_reports_nonfinite_and_nonpositive_volume(imported_brep_design, volume):
    hfss, src = imported_brep_design
    hfss.modeler["pin"].volume = volume
    record = brep_step_source.check_brep_hfss_import(hfss, src)
    pin = record["parts"][0]
    assert pin["passed"] is False
    assert pin["hfss_volume_mm3"] is None
    assert pin["volume_relative_difference"] is None
    assert "no finite positive volume: pin" in pin["reasons"]


def test_import_check_reports_material_and_solve_inside_mismatch(imported_brep_design):
    hfss, src = imported_brep_design
    body = hfss.modeler["sleeve"]
    body.material_name = "vacuum"
    body.solve_inside = False
    record = brep_step_source.check_brep_hfss_import(hfss, src)
    sleeve = record["parts"][1]
    assert "material: sleeve is vacuum" in sleeve["reasons"]
    assert "solve_inside: sleeve is False" in sleeve["reasons"]
    assert record["passed"] is False


def test_import_check_multi_solid_part(tmp_path):
    src = source(tmp_path)
    src["parts"][0]["opencascade"] = {"solids": 2}
    hfss = GuardedHfss(Modeler({"pin": [4.0, 6.0], "sleeve": [77.5]}))
    brep_step_source.import_brep_step_parts(hfss, src)
    record = brep_step_source.check_brep_hfss_import(hfss, src)
    pin = record["parts"][0]
    assert pin["expected_objects"] == ["pin_0", "pin_1"]
    assert pin["hfss_volume_mm3"] == pytest.approx(10.0)
    assert record["passed"] is True


def test_import_check_is_read_only(imported_brep_design):
    hfss, src = imported_brep_design
    modeler = hfss.modeler

    def snapshot():
        return [(body.name, body.volume, body.material_name, body.solve_inside)
                for body in modeler.bodies.values()]

    calls = list(modeler.calls)
    bodies = snapshot()
    first = brep_step_source.check_brep_hfss_import(hfss, src)
    second = brep_step_source.check_brep_hfss_import(hfss, src)
    assert first == second
    assert modeler.calls == calls
    assert snapshot() == bodies


def test_import_check_refuses_malformed_input(tmp_path):
    hfss = GuardedHfss(Modeler({}))
    src = source(tmp_path)
    src["schema"] = "other"
    with pytest.raises(brep_step_source.BrepStepSourceError, match="unsupported"):
        brep_step_source.check_brep_hfss_import(hfss, src)

    wrong_units = GuardedHfss(Modeler({}))
    wrong_units.modeler.model_units = "meter"
    with pytest.raises(brep_step_source.BrepStepSourceError, match="millimetre"):
        brep_step_source.check_brep_hfss_import(wrong_units, source(tmp_path))

    for tolerance in (float("nan"), 0.0):
        src = source(tmp_path)
        with pytest.raises(brep_step_source.BrepStepSourceError, match="volume tolerance"):
            brep_step_source.check_brep_hfss_import(hfss, src, volume_tolerance=tolerance)

    for volume in (0.0, float("nan")):
        src = source(tmp_path)
        src["parts"][0]["kernel_volume_mm3"] = volume
        with pytest.raises(brep_step_source.BrepStepSourceError, match="non-positive kernel volume"):
            brep_step_source.check_brep_hfss_import(hfss, src)

    src = source(tmp_path)
    src["parts"][0]["opencascade"] = {"solids": 0}
    with pytest.raises(brep_step_source.BrepStepSourceError, match="no solids"):
        brep_step_source.check_brep_hfss_import(hfss, src)

    src = source(tmp_path)
    src["parts"][1]["id"] = "pin"
    with pytest.raises(brep_step_source.BrepStepSourceError, match="duplicate part id"):
        brep_step_source.check_brep_hfss_import(hfss, src)


def test_import_check_with_empty_parts_fails():
    hfss = GuardedHfss(Modeler({}))
    src = {"schema": brep_step_source.SCHEMA, "units": "mm", "parts": []}
    record = brep_step_source.check_brep_hfss_import(hfss, src)
    assert record["passed"] is False
    assert record["parts"] == []
